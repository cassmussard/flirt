# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
"""
FLIRT :Foliar Layered Infrared Radiative Transfer model
containing 2 layers: cuticle and epidermis/mesophyll
"""

import math

import torch
from jaxtyping import Float
from typing import cast


from expi_torch import Expi


def interface_reflectance(
    n1: Float[torch.Tensor, "n_lambdas 1"],
    n2: Float[torch.Tensor, "n_lambdas 1"],
    kappa1: Float[torch.Tensor, "n_lambdas nb_leaf"],
    kappa2: Float[torch.Tensor, "n_lambdas nb_leaf"],
    cos_theta: Float[torch.Tensor, "n_theta"],
    sin_theta: Float[torch.Tensor, "n_theta"],
) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
    """
    Calculate the reflectance at the interface between two layers
    using Hapke equations from: https://books.google.fr/books?id=3FNzaFuoXY0C&
    printsec=frontcover&redir_esc=y#v=onepage&q&f=false
    Inputs:
        n1: Real part of refractive index of the first layer
        n2: Real part of refractive index of the second layer
        kappa1: Extinction coefficient of the first layer
        kappa2: Extinction coefficient of the second layer
        cos_theta: Cosinus for theta varying in [0, pi/2]
        sin_theta: Sinus for theta varying in [0, pi/2]
    Out: Interface reflectance R in [0,1]
    """
    # Broadcast refractive index and extinction coefficient
    # in order to take batches in input
    n1 = torch.unsqueeze(n1, -1)
    n2 = torch.unsqueeze(n2, -1)
    kappa1 = torch.unsqueeze(kappa1, -1)
    kappa2 = torch.unsqueeze(kappa2, -1)

    # Calculate the relative refractive index of real and imaginary parts
    nr = (n1 * n2 + kappa1 * kappa2) / (n1**2 + kappa1**2)
    ni = (n1 * kappa2 - n2 * kappa1) / (n1**2 + kappa1**2)

    # Hapke equations : Hapke B. Theory of Reflectance and Emittance Spectroscopy.
    # 2nd ed. Cambridge University Press; 2012.
    G1 = torch.sqrt(
        (1 / 2)
        * (
            (nr**2 - ni**2 - sin_theta**2)
            + torch.sqrt((nr**2 - ni**2 - sin_theta**2) ** 2 + 4 * nr**2 * ni**2)
        )
    )
    G2 = torch.sqrt(
        (1 / 2)
        * (
            -(nr**2 - ni**2 - sin_theta**2)
            + torch.sqrt((nr**2 - ni**2 - sin_theta**2) ** 2 + 4 * nr**2 * ni**2)
        )
    )
    R_perp = ((cos_theta - G1) ** 2 + G2**2) / ((cos_theta + G1) ** 2 + G2**2)
    R_par = (
        ((nr**2 - ni**2) * cos_theta - G1) ** 2 + (2 * nr * ni * cos_theta - G2) ** 2
    ) / (((nr**2 - ni**2) * cos_theta + G1) ** 2 + (2 * nr * ni * cos_theta + G2) ** 2)
    R = (1 / 2) * (R_perp + R_par)
    return R


def interface_reflectance_normal_incidence(
    n1: Float[torch.Tensor, "n_lambdas 1"],
    n2: Float[torch.Tensor, "n_lambdas 1"],
    kappa1: Float[torch.Tensor, "n_lambdas nb_leaf"],
    kappa2: Float[torch.Tensor, "n_lambdas nb_leaf"],
) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
    """
    Calculate the reflectance at the interface between two layers
    at normal incidence using Fresnel equations https://en.wikipedia.org/wiki/Fresnel_equations
    Inputs:
        n1: Real part of refractive index of the first layer
        n2: Real part of refractive index of the second layer
        kappa1: Extinction coefficient of the first layer
        kappa2: Extinction coefficient of the second layer
    Out: Interface reflectance R in [0,1]
    """
    # Reflectance at the interface (inchoherent multilayer film + normal incidence)
    R = ((n1 - n2) ** 2 + (kappa1 - kappa2) ** 2) / (
        (n1 + n2) ** 2 + (kappa1 + kappa2) ** 2
    )

    # Ensure that the calculated interface reflectance is between 0 and 1
    assert torch.all((R >= 0) & (R <= 1))
    return R


def calculate_hemispherical_reflectance(
    n1: Float[torch.Tensor, "n_lambdas 1"],
    n2: Float[torch.Tensor, "n_lambdas 1"],
    kappa1: Float[torch.Tensor, "n_lambdas nb_leaf"],
    kappa2: Float[torch.Tensor, "n_lambdas nb_leaf"],
    theta: Float[torch.Tensor, "n_theta"],
    cos_theta: Float[torch.Tensor, "n_theta"],
    sin_theta: Float[torch.Tensor, "n_theta"],
    sin_theta0: Float[torch.Tensor, "1"],
) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
    """
    Calculate the hemispherical reflectance by numerically approching
    the integral (R_par+R_per)cos(theta)sin(theta)dtheta
    The integral is calculated using the trapezoid method for
    different values of theta.
    Inputs:
        n1: Real part of refractive index of the first layer
        n2: Real part of refractive index of the second layer
        kappa1: Extinction coefficient of the first layer
        kappa2: Extinction coefficient of the second layer
        cos_theta: Cosinus for theta varying between [0, pi/2]
        sin_theta: Sinus for theta varying between [0, pi/2]
        sin_theta0: Sinus for theta0 equal to 0
    Out: Total reflectance in [0,1], integrated over the hemisphere
    """
    # Calculate the reflectance at the interface between layer i and j
    R = interface_reflectance(n1, n2, kappa1, kappa2, cos_theta, sin_theta)
    # Integrate over the hemisphere using the trapezoid method
    integrand = R * sin_theta * cos_theta
    integral = torch.trapezoid(integrand, theta, dim=-1)
    return (2 * integral) / sin_theta0**2


def calculate_internal_transmittance(
    d: Float[torch.Tensor, "1 nb_leaf"],
    alpha: Float[torch.Tensor, "n_lambdas nb_leaf"],
) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
    """
    Calculate the internal transmittance (tau) in the cuticle layer
    Inputs:
        d: Cuticle thickness in µm
        alpha: Absorption coefficient (cm-1)
    Out: internal transmittance inside the cuticle layer (without unit)
    """
    # Broadcast to take into account batches
    d = d.reshape(1, -1)
    k_all = alpha * d * 1e-4
    # Calculate the diffusive internal transmittance using Beer-Lambert law
    # The integral is calculated using the Expi function
    expi_result = cast(torch.Tensor, Expi.apply(-k_all))

    tau = (1 - k_all) * torch.exp(-k_all) + k_all**2 * (-expi_result)
    # Ensure that the calculated transmittance is between 0 and 1
    assert torch.all((tau >= 0) & (tau <= 1))
    return tau


def calculate_reflectance(
    lambdas: Float[torch.Tensor, "n_lambdas"],
    Kwater: Float[torch.Tensor, "n_lambdas"],
    Kdrymatter: Float[torch.Tensor, "n_lambdas"],
    kappa1: Float[torch.Tensor, "n_lambdas nb_leaf"],
    n1: Float[torch.Tensor, "n_lambdas"],
    n2: Float[torch.Tensor, "n_lambdas"],
    d1: Float[torch.Tensor, "nb_leaf 1"],
    C_water: Float[torch.Tensor, "nb_leaf 1"],
    C_drymatter: Float[torch.Tensor, "nb_leaf 1"],
    device: torch.device,
) -> Float[torch.Tensor, "n_lambdas nb_leaf"]:
    """
    Compute reflectance spectrum using 2 layers, chemical concentrations 
    and thicknesses.
    Inputs:
        lambdas: Wavelength in µm
        Kwater: Specific absorption coefficient of water (cm-1)
        Kdrymatter: Specific absorption coefficient of dry matter (cm-1)
        kappa1: Extinction coefficient of cuticle layer (without unit)
        n1: Real part of refractive index of the first layer (without unit)
        n2: Real part of refractive index of the second layer (without unit)
        d1: Cuticle thickness in µm
        C_water: Concentration of water in g.cm-2
        C_drymatter: Concentration of drymatter in g.cm-2
        device: cpu or gpu
    Out: Total reflectance between 0 and 1
    """
    if torch.any(lambdas <= 0):
        raise ValueError("lambdas must be strictly positive")
    if torch.any(Kwater < 0):
        raise ValueError("Kwater must be non-negative")
    if torch.any(Kdrymatter < 0):
        raise ValueError("Kdrymatter must be non-negative")
    if torch.any(kappa1 < 0):
        raise ValueError("kappa1 must be non-negative")
    if torch.any(n1 <= 0) or torch.any(n2 <= 0):
        raise ValueError("n1 and n2 must be strictly positive")
    if torch.any(d1 <= 0):
        raise ValueError("d1 must be strictly positive")
    if torch.any(C_water < 0) or torch.any(C_drymatter < 0):
        raise ValueError("Concentrations must be non-negative")
    if torch.any((C_water + C_drymatter) <= 0):
        raise ValueError("C_water + C_drymatter must be strictly positive")

    # Expand dimensions for broadcasting
    lambdas = lambdas[:, None]
    K_water = Kwater[:, None]
    Kdrymatter = Kdrymatter[:, None]
    n1 = n1[:, None]  # Refractive index of cuticle layer
    n0 = torch.ones_like(n1)  # Refractive index of air
    n2 = n2[:, None]  # Refractive index of epidermis/mesophyll layer

    # Transpose dimensions
    C_water = C_water.T
    C_drymatter = C_drymatter.T
    d1 = d1.T

    # Calculate cos(theta) and sin(theta)
    theta = torch.linspace(0, math.pi / 2, 100, dtype=torch.float64, device=device)
    theta0 = torch.tensor([math.pi / 2])
    sin_theta = torch.sin(theta).to(device)
    sin_theta0 = torch.sin(theta0).to(device)
    cos_theta = torch.cos(theta).to(device)

    # Calculate extinction coefficient of second layer
    kappa2 = ((lambdas * 1e-4) * (K_water * C_water + Kdrymatter * C_drymatter)) / (
        4 * math.pi * (C_water + C_drymatter)
    )  # Mesophyll/Epidermis
    kappa0 = torch.zeros_like(kappa2)  # Air

    # Calculate absorption coefficient of cuticle layer (cm-1)
    alpha = (4 * math.pi * kappa1) / (lambdas * 1e-4)
    # Calculate internal transmittance of cuticle layer
    tau1 = calculate_internal_transmittance(d1, alpha)

    # Calculate reflectance between (01 : air/cuticle, 12 : cuticle/mesophyll-epidermis)
    r01 = interface_reflectance_normal_incidence(
        n0, n1, kappa0, kappa1
    )  # Specular reflectance

    if r01.ndim == 1:  # Case of batch=1
        r01 = r01.unsqueeze(1)
    r10 = calculate_hemispherical_reflectance(
        n1, n0, kappa1, kappa0, theta, cos_theta, sin_theta, sin_theta0
    )  # Diffusive reflectance
    r12 = calculate_hemispherical_reflectance(
        n1, n2, kappa1, kappa2, theta, cos_theta, sin_theta, sin_theta0
    )  # Diffusive reflectance

    # Calculate the transmittance at the interface using Kirchoff's law
    t01 = 1 - r01
    t10 = 1 - r10

    # Total reflectance
    num = t01 * t10 * r12 * tau1**2
    den = 1 - r10 * r12 * tau1**2
    reflectance = r01 + (num / den)

    # Ensure that the calculated total reflectance is between 0 and 1
    assert torch.all((reflectance >= 0) & (reflectance <= 1))
    return reflectance
