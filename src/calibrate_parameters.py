# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
import math

import numpy as np
import torch
from jaxtyping import Float

from flirt import calculate_reflectance


class GMM_Kdrymatter(torch.nn.Module):
    mu_min: torch.Tensor
    mu_max: torch.Tensor
    mu_last: torch.Tensor
    def __init__(self, device: torch.device):
        """
        Calibrate Kdrymatter as a Gaussian mixture where:
        the mean (µ), standard deviation (sigma) and amplitude (a) are optimized
        Inputs:
            device: CPU or GPU
        """
        super().__init__()

        # 4 groups, each one associated to C-O-C, C-H, C-O and CH2 vibrations
        # The first three groups absorb between [8.55,9.43]µm, [8.77, 8.84]µm and 
        # [9.29,9.95]µm, the last one at [13.16] µm
        # The first three groups are optimized freely between the min and max bounds 
        # except for the last group where it is fixed.
        self.register_buffer(
            "mu_min",
            torch.tensor([8.55, 8.77, 9.29], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "mu_max",
            torch.tensor([9.43, 8.84, 9.95], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "mu_last", torch.tensor([13.16], dtype=torch.float32, device=device)
        )

        # Nb groups
        n_components = 4
        self.mu_params = torch.nn.Parameter(
            torch.empty(3, device=device).uniform_(-3, 3)
        )  # Only 3 µ are optimized freely
        self.log_stds = torch.nn.Parameter(torch.rand(n_components, device=device) - 1)
        self.weights = torch.nn.Parameter(torch.rand(n_components, device=device))

        # Set the bounds for the standard deviation
        self.std_min_last = 0.01
        self.std_max_last = 0.10

    def forward(
        self,
        lambdas: Float[torch.Tensor, "n_lambdas"],
    ) -> Float[torch.Tensor, "n_lambdas"]:
        """
        Calibrate Kdrymatter as a Gaussian mixture where:
        the mean (µ), standard deviation (sigma) and amplitude (a) are optimized
        Inputs:
            lambdas: wavelengths [8-14]µm
        Output:
            Kdrymatter strictly positive in cm-1
        """
        means_free = self.mu_min + (self.mu_max - self.mu_min) * torch.sigmoid(
            self.mu_params
        )
        means = torch.cat([means_free, self.mu_last])
        # The limits for the standard deviations of the first 3 groups are permitted to 
        # be wider.
        stds_free = 0.01 + 0.2 * torch.sigmoid(self.log_stds[:-1])
        # The standard deviation of the last group must be narrower as µ is fixed to one
        # wavelength
        std_last = self.std_min_last + (
            self.std_max_last - self.std_min_last
        ) * torch.sigmoid(self.log_stds[-1])
        stds = torch.cat([stds_free, std_last.unsqueeze(0)])

        gaussian_sum = torch.zeros_like(lambdas)
        sqrt_2pi = torch.sqrt(torch.tensor(2 * math.pi, device=lambdas.device))
        # Calculate the gaussian mixture
        for k in range(len(means)):
            gaussian = (
                self.weights[k]
                * torch.exp(-0.5 * ((lambdas - means[k]) / stds[k]) ** 2)
                / (stds[k] * sqrt_2pi)
            )

            gaussian_sum += gaussian

        return torch.nn.functional.softplus(gaussian_sum)  # Kdrymatter must be positive


class CalibrateParameters(torch.nn.Module):
    def __init__(
        self,
        lambdas: Float[torch.Tensor, "n_lambdas"],
        device: torch.device,
        nb_leaf: int,
    ):
        """
        Calibrate n1, n2, alpha, beta, gamma, delta
        Inputs:
            lambdas : wavelength [8-14]µm
            device: CPU or GPU
            nb_leaf : Number of leaves in the batch
        Out : Total reflectance between 0 and 1
        """
        super().__init__()
        self.lambdas = lambdas.to(device)
        self.device = device
        # Optimize Kdrymatter as a Gaussian mixture
        self.K_drymatter = GMM_Kdrymatter(device=device)

        # Optimize refractive indices n1, n2 as vectors of 150 points
        self.n_points = 150
        self.n1_to_optimize = torch.nn.Parameter(
            torch.rand(self.n_points, device=device)
        )
        self.n2_to_optimize = torch.nn.Parameter(
            torch.rand(self.n_points, device=device)
        )

        # Optimize alpha, beta, gamma, delta the four abundances 
        # associated to endmembers of the NMF
        self.alpha = torch.nn.Parameter(torch.rand((nb_leaf, 1), device=device))
        self.beta = torch.nn.Parameter(torch.rand((nb_leaf, 1), device=device))
        self.gamma = torch.nn.Parameter(torch.rand((nb_leaf, 1), device=device))
        self.delta = torch.nn.Parameter(torch.rand((nb_leaf, 1), device=device))

    def forward(
        self,
        d1: Float[torch.Tensor, "nb_leaf 1"],
        C_water: Float[torch.Tensor, "nb_leaf 1"],
        C_drymatter: Float[torch.Tensor, "nb_leaf 1"],
        K_water: Float[torch.Tensor, "n_lambdas"],
        W: Float[torch.Tensor, "4 n_lambdas"],
    ) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
        """
        Calibrate n1, n2, alpha, beta, gamma, delta
        Inputs:
            d1: cuticle thickness in µm
            C_water: water concentration in g.cm-2
            C_drymatter: dry matter concentration in g.cm-2
            K_water: Specific absorption coefficient of water cm-1
            W: Endmembers calcualted with the NMF algorithm
        Out : Total reflectance between 0 and 1
        """
        Kdrymatter = self.K_drymatter(self.lambdas)

        # Interpolate the optimized n1 and n2 vectors of 150 points
        # to 600 points (nb of wavelengths)
        n1_interpolated = torch.nn.functional.interpolate(
            self.n1_to_optimize.unsqueeze(0).unsqueeze(0),
            size=self.lambdas.shape[0],
            mode="linear",
            align_corners=True,
        )[0, 0, :]

        n2_interpolated = torch.nn.functional.interpolate(
            self.n2_to_optimize.unsqueeze(0).unsqueeze(0),
            size=self.lambdas.shape[0],
            mode="linear",
            align_corners=True,
        )[0, 0, :]

        # Ensure that n1 and n2 are optimized between [1,2]
        n1 = 1 + torch.sigmoid(n1_interpolated.squeeze())
        n2 = 1 + torch.sigmoid(n2_interpolated.squeeze())

        # Calculate kappa1 as a linear combination of W and alpha, beta, gamma, delta
        kappa1 = (
            W[0, :].unsqueeze(0) * torch.sigmoid(self.alpha)
            + W[1, :].unsqueeze(0) * torch.sigmoid(self.beta)
            + W[2, :].unsqueeze(0) * torch.sigmoid(self.gamma)
            + W[3, :].unsqueeze(0) * torch.sigmoid(self.delta)
        ).T
        return calculate_reflectance(
            self.lambdas,
            K_water,
            Kdrymatter,
            kappa1,
            n1,
            n2,
            d1,
            C_water,
            C_drymatter,
            self.device,
        )


def optimize_parameters(
    lambdas: Float[torch.Tensor, "n_lambdas"],
    device: torch.device,
    nb_leaf: int,
    d1: Float[torch.Tensor, "nb_leaf 1"],
    C_water: Float[torch.Tensor, "nb_leaf 1"],
    C_drymatter: Float[torch.Tensor, "nb_leaf 1"],
    K_water: Float[torch.Tensor, "n_lambdas"],
    W: Float[torch.Tensor, "4 n_lambdas"],
    R_target: Float[torch.Tensor, "n_lambdas nb_leaf"],
) -> tuple[
    Float[torch.Tensor, "n_lambdas"],
    Float[torch.Tensor, "n_lambdas"],
    Float[torch.Tensor, "n_lambdas"],
]:
    """
    Optimize Kdrymatter, n1, n2, alpha, beta, gamma, delta using gradient descent
    Inputs:
        lambdas: wavelength [8-14]µm
        device: CPU or GPU
        nb_leaf: Number of leaves in the batch
        d1: cuticle thickness in µm
        C_water: water concentration in g.cm-2
        C_drymatter: dry matter concentration in g.cm-2
        K_water: Specific absorption coefficient of water cm-1
        W: Endmembers calcualted with the NMF algorithm
        R_target: target reflectance spectra between 0 and 1
    Out : Total reflectance between 0 and 1
    """

    list_K_drymatter = []
    list_n1 = []
    list_n2 = []

    mse_loss = torch.nn.MSELoss()
    # Optimize Kdrymatter using 100 different initialization
    for i in range(100):
        torch.manual_seed(i * 100)
        np.random.seed(i * 100)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(i * 100)
        model = CalibrateParameters(lambdas, device, nb_leaf).to(device)
        # L-BFGS to do the gradient descent with Strong wolfe to 
        # search the learning rate
        optimizer = torch.optim.LBFGS(
            model.parameters(), lr=1e-1, max_iter=2000, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            # Predict R_pred by optimizing n1, n2, Kdrymatter, alpha, beta, 
            # gamma and delta
            R_pred = model(d1, C_water, C_drymatter, K_water, W)
            # Optimize paramters by ensuring that the predicted reflectance spectra are
            # close to the reference
            loss = mse_loss(R_pred.squeeze(), R_target)
            # Backpropagate gradients
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            # Save optimized parameters for the selected seed
            Kdrymatter_optimized = model.K_drymatter(lambdas.to(device))
            list_K_drymatter.append(Kdrymatter_optimized.detach().cpu().numpy())
            # Interpolate to 600 wavelengths
            n1_interpolated = torch.nn.functional.interpolate(
                model.n1_to_optimize.unsqueeze(0).unsqueeze(0),
                size=model.lambdas.shape[0],
                mode="linear",
                align_corners=True,
            )[0, 0, :]

            n2_interpolated = torch.nn.functional.interpolate(
                model.n2_to_optimize.unsqueeze(0).unsqueeze(0),
                size=model.lambdas.shape[0],
                mode="linear",
                align_corners=True,
            )[0, 0, :]
            # Constraints [1,2]
            n1_optimized = 1 + torch.sigmoid(n1_interpolated.squeeze())
            n2_optimized = 1 + torch.sigmoid(n2_interpolated.squeeze())
            list_n1.append(n1_optimized.detach().cpu().numpy())
            list_n2.append(n2_optimized.detach().cpu().numpy())

    K_drymatter_list_numpy = np.array(list_K_drymatter)
    # Kdrymatter is the mean of the 100 different optimizations
    K_drymatter_mean = torch.from_numpy(np.mean(K_drymatter_list_numpy, axis=0))

    # The optimization of n1 and n2 is the same for several different initializations
    n1_list_numpy = np.array(list_n1)
    n1 = torch.from_numpy(n1_list_numpy[-1])

    n2_list_numpy = np.array(list_n2)
    n2 = torch.from_numpy(n2_list_numpy[-1])

    return K_drymatter_mean, n1, n2
