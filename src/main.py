# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from jaxtyping import Float
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

from calibrate_parameters import optimize_parameters
from flirt import calculate_reflectance
from inversion import inversion_parameters

def check_data_files(files):
    missing_files = [
        file for file in files
        if not os.path.isfile(os.path.join("./data", file))
    ]

    if missing_files:
        raise FileNotFoundError(
            "The following required data files are missing from './data/':\n"
            + "\n".join(f"  - {file}" for file in missing_files)
        )
    
def calculate_metrics(
    R_target: Float[torch.Tensor, "n_lambdas nb_leaf"],
    R_pred: Float[torch.Tensor, "n_lambdas nb_leaf"],
):
    """
    Calculate R², RMSE and Pearson metrics between simulated and target spectra
    Inputs:
        R_target: Target reflectance spectra
        R_pred: Predicted reflectance spectra from FLIRT
    """

    R_pred_np = R_pred.detach().cpu().numpy()
    R_target_np = R_target.detach().cpu().numpy()

    r2_per_leaf = [
        r2_score(R_target_np[i], R_pred_np[i]) for i in range(R_pred_np.shape[0])
    ]
    r2_mean = np.mean(r2_per_leaf)

    mse = torch.nn.MSELoss()
    rmse_per_leaf = torch.stack(
        [
            torch.sqrt(
                mse(torch.from_numpy(R_target_np[i]), torch.from_numpy(R_pred_np[i]))
            )
            for i in range(R_pred_np.shape[0])
        ]
    )
    rmse_mean = torch.mean(rmse_per_leaf)

    pearson_per_leaf = [
        pearsonr(R_target_np[i], R_pred_np[i])[0] for i in range(R_pred_np.shape[0])
    ]
    pearson_coeff_mean = np.mean(pearson_per_leaf)

    print(f"Mean R2: {r2_mean:.4f}")
    print(f"Mean RMSE: {rmse_mean:.4f}")
    print(f"Mean Pearson coefficient: {pearson_coeff_mean:4f}")


def plot_sensitivity_analysis(
    lambdas: Float[torch.Tensor, "n_lambdas"],
    device: torch.device,
    Kwater: Float[torch.Tensor, "n_lambdas"],
    Kdrymatter: Float[torch.Tensor, "n_lambdas"],
    kappa1: Float[torch.Tensor, "n_lambdas nb_leaf"],
    n1: Float[torch.Tensor, "n_lambdas"],
    n2: Float[torch.Tensor, "n_lambdas"],
    d1_base: Float[torch.Tensor, "nb_leaf 1"],
    C_water_base: Float[torch.Tensor, "nb_leaf 1"],
    C_drymatter_base: Float[torch.Tensor, "nb_leaf 1"],
    R_target: Float[torch.Tensor, "n_lambdas nb_leaf"],
):
    """
    Plot the sensitivity analysis for different values of C_water, C_drymatter and d1
    Inputs :
        lambdas: Wavelength in µm
        device: cpu or gpu
        Kwater: Specific absorption coefficient of water (cm-1)
        Kdrymatter: Specific absorption coefficient of dry matter (cm-1)
        kappa1: Extinction coefficient of cuticle layer (without unit)
        n1: Real part of refractive index of the first layer (without unit)
        n2: Real part of refractive index of the second layer (without unit)
        W: Endmembers obtained by the NMF
        d1_base: Cuticle thickness in µm
        C_water: Concentration of water in g.cm-2
        C_drymatter: Concentration of drymatter in g.cm-2
        R_target: Target reflectance spectra
    """
    # Define water and dry matter percentages
    percentages = torch.tensor(
        [5, 10, 20, 30, 50, 70, 80, 90],
        device=device,
    )

    parameters = {
        "C_water": percentages,
        "C_drymatter": percentages,
        "d1": torch.linspace(1.3, 10.8, 5, device=device),
    }
    # Choose 3 leaves with increasing cuticle thickness in R_target
    indices = [18, 8, 1]

    # Calculate the simulated reflectance spectra from FLIRT
    R_sim_base = calculate_reflectance(
        lambdas,
        Kwater,
        Kdrymatter,
        kappa1,
        n1,
        n2,
        d1_base,
        C_water_base,
        C_drymatter_base,
        device,
    )

    _, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(18, 12),
        sharex=False,
        sharey=False,
    )

    # Sensitivity for each parameter
    for row, (conc_type, conc_values) in enumerate(parameters.items()):
        for col, idx in enumerate(indices):
            ax = axes[row, col]
            d1_val = d1_base[idx].item()

            if conc_type == "C_water":
                ax.set_title(f"Water impact, d1 = {d1_val:.2f} µm")
            elif conc_type == "C_drymatter":
                ax.set_title(f"Dry matter impact, d1 = {d1_val:.2f} µm")
            else:
                ax.set_title(f"Thickness impact, d1 = {d1_val:.2f} µm")

            # Plot the reference and simulated spectra
            ax.plot(
                lambdas.cpu(),
                R_target[:, idx].cpu(),
                "--",
                color="0.5",
                lw=1.2,
                label="Reference",
            )

            ax.plot(
                lambdas.cpu(),
                R_sim_base[:, idx].cpu(),
                color="black",
                lw=2,
                label="Base sim",
            )

            # Change the value of C_water, C_drymatter or d_1
            for val in conc_values:
                if conc_type == "C_water":
                    p = val / 100
                    Cw = (p / (1 - p)) * C_drymatter_base
                    Cd = C_drymatter_base
                    d1 = d1_base
                    label = f"{val.item()}%"

                elif conc_type == "C_drymatter":
                    p = val / 100
                    Cd = (p / (1 - p)) * C_water_base
                    Cw = C_water_base
                    d1 = d1_base
                    label = f"{val.item()}%"

                else:
                    d1 = torch.ones_like(d1_base) * val
                    Cw = C_water_base
                    Cd = C_drymatter_base
                    label = f"{val.item():.1f} µm"

                # Calculate the reflectance spectra with the simulated parameters
                R_var = calculate_reflectance(
                    lambdas, Kwater, Kdrymatter, kappa1, n1, n2, d1, Cw, Cd, device
                )

                ax.plot(
                    lambdas.cpu(),
                    R_var[:, idx].cpu(),
                    lw=1,
                    alpha=0.7,
                    label=label,
                )
            ax.set_xlabel("Wavelength (µm)")
            ax.set_ylabel("Reflectance")

            ax.legend(
                fontsize=7,
                frameon=False,
                loc="upper right",
            )

            ax.grid(True, alpha=0.3)

    plt.savefig(
        os.path.join(
            "./output/",
            "sensitivity_parameters.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_calibrated_parameters(
    Kdrymatter: Float[torch.Tensor, "n_lambdas"],
    n1_optimized: Float[torch.Tensor, "n_lambdas"],
    n2_optimized: Float[torch.Tensor, "n_lambdas"],
):
    """
    Plot n1, n2, Kdrymatter
    Inputs :
        Kdrymatter: Specific absorption coefficient of dry matter (cm-1)
        n1_optimized: Real part of refractive index of the first layer (without unit)
        n2_optimized: Real part of refractive index of the second layer (without unit)
    """

    df_res = pd.DataFrame(
        {
            "Kdrymatter": Kdrymatter.squeeze().detach().cpu().numpy(),
            "n1": n1_optimized.squeeze().detach().cpu().numpy(),
            "n2": n2_optimized.squeeze().detach().cpu().numpy(),
        }
    )

    params = df_res.columns
    n = len(params)
    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(
        nrows=rows, ncols=cols, figsize=(5 * cols, 3 * rows), sharex=False, sharey=False
    )
    axes = axes.flatten()

    for i, param in enumerate(params):
        ax = axes[i]
        ax.plot(lambdas, df_res[param], label=param)

        ax.set_ylabel(param)
        ax.grid(True)
        ax.legend(loc="best")
    for j in range(n, len(axes)):
        fig.delaxes(axes[j])
    axes[-3].set_xlabel("Wavelength (µm)")
    axes[-2].set_xlabel("Wavelength (µm)")
    plt.savefig(os.path.join("./output", "calibrated_parameters.png"))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_default_dtype(torch.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Which mode to run
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        dest="mode",
        type=str,
        default="forward",
        choices=["forward", "calibration", "inversion"],
        help="Choose between forward, calibration, inversion",
    )

    args = parser.parse_args()
    mode = args.mode

    # Define the wavelengths
    wmin, wmax = 8.0, 14.0
    lambdas = torch.linspace(wmin, wmax, 600)

    # Load calibrated and known parameters
    W = torch.load("./calibrated_parameters/W.pt", weights_only=False).to(device)
    Kdrymatter = torch.load(
        "./calibrated_parameters/Kdrymatter.pt", weights_only=False
    ).to(device)
    Kwater = torch.load("./calibrated_parameters/Kwater.pt", weights_only=False).to(
        device
    )
    n1 = torch.load("./calibrated_parameters/n1.pt", weights_only=False).to(device)
    n2 = torch.load("./calibrated_parameters/n2.pt", weights_only=False).to(device)

    if mode == "inversion":
        check_data_files([
            "C_water.pt",
            "C_drymatter.pt",
            "d1.pt",
            "R_target.pt",
        ])
        # Load data
        C_water_val = torch.load("./data/C_water.pt", weights_only=False).to(device)
        C_drymatter_val = torch.load(
            "./data/C_drymatter.pt", weights_only=False
        ).to(device)
        d1_val = torch.load("./data/d1.pt", weights_only=False).to(device)
        R_target_val = torch.load("./data/R_target.pt", weights_only=False).to(
            device
        )
        nb_leaf = R_target_val.shape[1]
        
        alpha, beta, gamma, delta = inversion_parameters(
            device,
            lambdas,
            Kwater,
            Kdrymatter,
            n1,
            n2,
            W,
            d1_val,
            C_water_val,
            C_drymatter_val,
            R_target_val,
            nb_leaf,
        )
        torch.save(alpha, "./output/alpha.pt")
        torch.save(beta, "./output/beta.pt")
        torch.save(gamma, "./output/gamma.pt")
        torch.save(delta, "./output/delta.pt")

    elif mode == "calibration":
        check_data_files([
            "C_water.pt",
            "C_drymatter.pt",
            "d1.pt",
            "R_target.pt",
        ])
        C_water_calibration = torch.load(
            "./data/C_water.pt", weights_only=False
        ).to(device)
        C_drymatter_calibration = torch.load(
            "./data/C_drymatter.pt", weights_only=False
        ).to(device)
        d1_calibration = torch.load("./data/d1.pt", weights_only=False).to(
            device
        )
        R_target_calibration = torch.load(
            "./data/R_target.pt", weights_only=False
        ).to(device)
        nb_leaf = R_target_calibration.shape[1]

        K_drymatter_optimized, n1_optimized, n2_optimized = optimize_parameters(
            lambdas,
            device,
            nb_leaf,
            d1_calibration,
            C_water_calibration,
            C_drymatter_calibration,
            Kwater,
            W,
            R_target_calibration,
        )

        plot_calibrated_parameters(K_drymatter_optimized, n1_optimized, n2_optimized)
        torch.save(K_drymatter_optimized, "./output/Kdrymatter.pt")
        torch.save(n1_optimized, "./output/n1.pt")
        torch.save(n2_optimized, "./output/n2.pt")

    else:
        check_data_files([
            "C_water.pt",
            "C_drymatter.pt",
            "d1.pt",
            "R_target.pt",
            "alpha.pt",
            "beta.pt",
            "gamma.pt",
            "delta.pt"
        ])
        # Load data
        C_water_val = torch.load("./data/C_water.pt").to(device)
        C_drymatter_val = torch.load("./data/C_drymatter.pt").to(device)
        d1_val = torch.load("./data/d1.pt").to(device)
        alpha_val = torch.load("./data/alpha.pt").to(device)
        beta_val = torch.load("./data/beta.pt").to(device)
        gamma_val = torch.load("./data/gamma.pt").to(device)
        delta_val = torch.load("./data/delta.pt").to(device)
        R_target_val = torch.load("./data/R_target.pt").to(device)

        # Calculate extinction coefficient of cuticle layer using endmembers 
        # and abundances
        kappa1_val = (
            W[0, :].unsqueeze(0) * alpha_val
            + W[1, :].unsqueeze(0) * beta_val
            + W[2, :].unsqueeze(0) * gamma_val
            + W[3, :].unsqueeze(0) * delta_val
        ).T

        R_pred_val = calculate_reflectance(
            lambdas,
            Kwater,
            Kdrymatter,
            kappa1_val,
            n1,
            n2,
            d1_val,
            C_water_val,
            C_drymatter_val,
            device,
        )
        # Calculate R², RMSE and Pearson metrics
        calculate_metrics(R_target_val, R_pred_val)

        # Plot sensitivity analysis
        plot_sensitivity_analysis(
            lambdas,
            device,
            Kwater,
            Kdrymatter,
            kappa1_val,
            n1,
            n2,
            d1_val,
            C_water_val,
            C_drymatter_val,
            R_target_val,
        )
