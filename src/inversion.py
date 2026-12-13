# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
"""
Inversion of input parameters alpha, beta, gamma, delta.
The inversion of C_water, C_drymatter and d_1 is possible with this code
by removing the #comments in the code
"""

import torch
from jaxtyping import Float

from flirt import calculate_reflectance


class CalibrateParameters(torch.nn.Module):
    """
    Optimize alpha, beta, gamma and delta.
    C_water, C_drymatter and d1 can also be optimized,
    but they are commented in this code.
    """

    def __init__(self, lambdas: Float[torch.Tensor, "n_lambdas"], device: torch.device):
        super().__init__()
        self.lambdas = lambdas.to(device)
        self.device = device
        # Define the minimum and maximum bounds of
        # each parameter to facilitate the optimization
        self.alpha_min, self.alpha_max = 0.0, 1.0
        self.beta_min, self.beta_max = 0.0, 1.0
        self.gamma_min, self.gamma_max = 0.0, 1.0
        self.delta_min, self.delta_max = 0.0, 1.0
        # self.d1_min, self.d1_max = 1.0, 10.8
        # self.C_water_min, self.C_water_max = 1e-6, 0.03
        # self.C_drymatter_min, self.C_drymatter_max = 0.001, 0.02

        self.alpha_norm = torch.nn.Parameter(torch.randn(1, device=device))
        self.beta_norm = torch.nn.Parameter(torch.randn(1, device=device))
        self.gamma_norm = torch.nn.Parameter(torch.randn(1, device=device))
        self.delta_norm = torch.nn.Parameter(torch.randn(1, device=device))
        # self.C_water_norm = torch.nn.Parameter(torch.randn(1, device=device))
        # self.C_drymatter_norm = torch.nn.Parameter(torch.randn(1, device=device))
        # self.d1_norm = torch.nn.Parameter(torch.randn(1, device=device))

    # Delete C_water, C_drymatter and d_1 if you want to invert them
    def forward(
        self,
        n1: Float[torch.Tensor, "n_lambdas"],
        n2: Float[torch.Tensor, "n_lambdas"],
        K_drymatter: Float[torch.Tensor, "n_lambdas"],
        K_water: Float[torch.Tensor, "n_lambdas"],
        W: Float[torch.Tensor, "4 n_lambdas"],
        C_water: Float[torch.Tensor, "nb_leaf 1"],
        C_drymatter: Float[torch.Tensor, "nb_leaf 1"],
        d1: Float[torch.Tensor, "nb_leaf 1"],
    ) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
        """
        Optimize alpha, beta, gamma, delta
        Inputs:
            n1: Real part of refractive index of the first layer (without unit)
            n2: Real part of refractive index of the second layer (without unit)
            Kdrymatter: Specific absorption coefficient of dry matter (cm-1)
            Kwater: Specific absorption coefficient of water (cm-1)
            W: endmembers obtained by the NMF
            C_water: Concentration of water in g.cm-2
            C_drymatter: Concentration of drymatter in g.cm-2
            d1: Cuticle thickness in µm
        Out : Total reflectance between 0 and 1
        """

        # Denormalize parameters
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(
            self.alpha_norm
        )
        beta = self.beta_min + (self.beta_max - self.beta_min) * torch.sigmoid(
            self.beta_norm
        )
        gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * torch.sigmoid(
            self.gamma_norm
        )
        delta = self.delta_min + (self.delta_max - self.delta_min) * torch.sigmoid(
            self.delta_norm
        )

        # Compute denormalize concentrations and cuticle thickness
        # d1 = self.d1_min + (self.d1_max - self.d1_min) * torch.sigmoid(self.d1_norm)
        # C_water = self.C_water_min + (self.C_water_max - self.C_water_min) 
        # * torch.sigmoid(self.C_water_norm)
        # C_drymatter = self.C_drymatter_min + (self.C_drymatter_max - 
        # self.C_drymatter_min) * torch.sigmoid(self.C_drymatter_norm)

        # Extinction coefficient of cuticle layer using endmembers obtained by the NMF
        kappa1 = (
            W[0, :].unsqueeze(0) * alpha
            + W[1, :].unsqueeze(0) * beta
            + W[2, :].unsqueeze(0) * gamma
            + W[3, :].unsqueeze(0) * delta
        ).T

        return calculate_reflectance(
            self.lambdas,
            K_water,
            K_drymatter,
            kappa1,
            n1,
            n2,
            d1,
            C_water,
            C_drymatter,
            self.device,
        )


def inversion_parameters(
    device: torch.device,
    lambdas: Float[torch.Tensor, "n_lambdas"],
    Kwater: Float[torch.Tensor, "n_lambdas"],
    Kdrymatter: Float[torch.Tensor, "n_lambdas"],
    n1: Float[torch.Tensor, "n_lambdas"],
    n2: Float[torch.Tensor, "n_lambdas"],
    W: Float[torch.Tensor, "4 n_lambdas"],
    d1: Float[torch.Tensor, "nb_leaf 1"],
    C_water: Float[torch.Tensor, "nb_leaf 1"],
    C_drymatter: Float[torch.Tensor, "nb_leaf 1"],
    R_target: Float[torch.Tensor, "n_lambdas nb_leaf"],
    nb_leaf: int,
) -> tuple[
    Float[torch.Tensor, "1 nb_leaf"],
    Float[torch.Tensor, "1 nb_leaf"],
    Float[torch.Tensor, "1 nb_leaf"],
    Float[torch.Tensor, "1 nb_leaf"],
]:
    """
    Optimize alpha, beta, gamma and delta
    (C_water, C_drymatter and d_1 can be inverted you have to uncomment the #)
    C_water, C_drymatter, R_target, and d_1 are assumed to contain the corresponding
    values for all leaves.
    All parameters are optimized leaf by leaf and not globally for all leaves
    Inputs:
        device: cpu or gpu
        lambdas: Wavelength in µm
        Kwater: Specific absorption coefficient of water (cm-1)
        Kdrymatter: Specific absorption coefficient of dry matter (cm-1)
        n1: Real part of refractive index of the first layer (without unit)
        n2: Real part of refractive index of the second layer (without unit)
        W: Endmembers obtained by the NMF
        d1: Cuticle thickness in µm
        C_water: Concentration of water in g.cm-2
        C_drymatter: Concentration of drymatter in g.cm-2
        R_target: Target reflectance spectra
        nb_leaf : number of leaves
    Out: alpha, beta, gamma, delta optimized
    """

    torch.manual_seed(42)
    torch.set_default_dtype(torch.float64)

    # C_water_list = []
    # C_drymatter_list = []
    # d1_list = []
    alpha_list = []
    beta_list = []
    gamma_list = []
    delta_list = []
    n_epochs = 500

    # Optimize leaf by leaf
    for i in range(nb_leaf):
        print("Optimizing leaf", i)

        # Initialize model and optimizer
        model = CalibrateParameters(lambdas, device).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-2)

        # The reflectance spectra must contain two dimensions
        if R_target.ndim == 1:
            R_leaf = R_target.unsqueeze(0)
        elif R_target.ndim == 2:
            R_leaf = R_target[i].unsqueeze(0)

        # Start the optimization over n_epochs using Adam optimizer
        for _ in range(n_epochs):
            optimizer.zero_grad()
            R_pred = model(
                n1,
                n2,
                Kdrymatter,
                Kwater,
                W,
                C_water[i, :],
                C_drymatter[i, :],
                d1[i, :],
            )

            # Calculate the loss
            loss_data = ((R_pred - R_leaf) ** 2).mean()
            loss = loss_data
            if torch.isnan(loss):
                print("NaN in the loss.")
                break
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            # Denormalize parameters
            # C_water_opt = model.C_water_min + (model.C_water_max - model.C_water_min) 
            # * torch.sigmoid(model.C_water_norm)
            # C_dry_opt = model.C_drymatter_min + (model.C_drymatter_max - 
            # model.C_drymatter_min) * torch.sigmoid(model.C_drymatter_norm)
            # d1_opt = model.d1_min + (model.d1_max - 
            # model.d1_min) * torch.sigmoid(model.d1_norm)
            alpha_opt = model.alpha_min + (
                model.alpha_max - model.alpha_min
            ) * torch.sigmoid(model.alpha_norm)
            beta_opt = model.beta_min + (
                model.beta_max - model.beta_min
            ) * torch.sigmoid(model.beta_norm)
            gamma_opt = model.gamma_min + (
                model.gamma_max - model.gamma_min
            ) * torch.sigmoid(model.gamma_norm)
            delta_opt = model.delta_min + (
                model.delta_max - model.delta_min
            ) * torch.sigmoid(model.delta_norm)

            # C_water_list.append(C_water_opt.unsqueeze(0))
            # C_drymatter_list.append(C_dry_opt.unsqueeze(0))
            # d1_list.append(d1_opt.unsqueeze(0))

            alpha_list.append(alpha_opt.unsqueeze(0))
            beta_list.append(beta_opt.unsqueeze(0))
            gamma_list.append(gamma_opt.unsqueeze(0))
            delta_list.append(delta_opt.unsqueeze(0))

    # C_water_optimized = torch.cat(C_water_list, dim=0)
    # C_drymatter_optimized = torch.cat(C_drymatter_list, dim=0)
    # d1_optimized = torch.cat(d1_list, dim=0)
    alpha_optimized = torch.cat(alpha_list, dim=1)
    beta_optimized = torch.cat(beta_list, dim=1)
    gamma_optimized = torch.cat(gamma_list, dim=1)
    delta_optimized = torch.cat(delta_list, dim=1)

    return alpha_optimized, beta_optimized, gamma_optimized, delta_optimized
