# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
import math

import pytest
import torch

from flirt.src import(
    interface_reflectance,
    interface_reflectance_normal_incidence,
    calculate_hemispherical_reflectance,
    calculate_internal_transmittance,
    calculate_reflectance,
)


def test_interface_reflectance_normal_incidence_identical_parameters():
    """Test two identical media"""
    n = torch.full((3, 1), 1.4, dtype=torch.float64)
    kappa = torch.full((3, 2), 0.02, dtype=torch.float64)

    result = interface_reflectance_normal_incidence(n, n, kappa, kappa)

    assert result.shape == (3, 2)
    torch.testing.assert_close(result, torch.zeros_like(result), atol=1e-12, rtol=0)

def test_interface_reflectance_normal_incidence_physical_consitency():
    """
    Test that the Fresnel formula is respected and that the 
    result is bounded between [0,1]
    """
    n1 = torch.full((2, 1), 1.0, dtype=torch.float64)
    n2 = torch.full((2, 1), 1.5, dtype=torch.float64)
    k1 = torch.zeros((2, 3), dtype=torch.float64)
    k2 = torch.zeros((2, 3), dtype=torch.float64)

    result = interface_reflectance_normal_incidence(n1, n2, k1, k2)
    expected_value = ((1.0 - 1.5) ** 2) / ((1.0 + 1.5) ** 2)
    expected = torch.full((2, 3), expected_value, dtype=torch.float64)

    assert result.shape == (2, 3)
    torch.testing.assert_close(result, expected)
    assert torch.all((result >= 0) & (result <= 1))


def test_interface_reflectance_returns_physical_values_and_expected_shape():
    """
    Test the result is bounded between [0,1]
    """
    n1 = torch.full((2, 1), 1.0, dtype=torch.float64)
    n2 = torch.full((2, 1), 1.5, dtype=torch.float64)
    k1 = torch.full((2, 3), 0.01, dtype=torch.float64)
    k2 = torch.full((2, 3), 0.02, dtype=torch.float64)
    theta = torch.linspace(0, math.pi / 2, 20, dtype=torch.float64)

    result = interface_reflectance(
        n1, n2, k1, k2, torch.cos(theta), torch.sin(theta)
    )

    assert result.shape == (2, 3, 20)
    assert torch.isfinite(result).all()
    assert torch.all((result >= 0) & (result <= 1))


def test_calculate_hemispherical_reflectance_is_bounded():
    """
    Test the result is bounded between [0,1]
    """
    n1 = torch.full((2, 1), 1.0, dtype=torch.float64)
    n2 = torch.full((2, 1), 1.5, dtype=torch.float64)
    k1 = torch.full((2, 3), 0.01, dtype=torch.float64)
    k2 = torch.full((2, 3), 0.02, dtype=torch.float64)
    theta = torch.linspace(0, math.pi / 2, 100, dtype=torch.float64)
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    sin_theta0 = torch.ones((1,), dtype=torch.float64)

    result = calculate_hemispherical_reflectance(
        n1, n2, k1, k2, theta, cos_theta, sin_theta, sin_theta0
    )

    assert result.shape == (2, 3)
    assert torch.isfinite(result).all()
    assert torch.all((result >= 0) & (result <= 1))

def test_calculate_internal_transmittance_is_bounded_and_decreases():
    d = torch.tensor([[10.0, 20.0]], dtype=torch.float64)
    alpha = torch.tensor(
        [[100.0, 100.0], [500.0, 500.0], [1000.0, 1000.0]],
        dtype=torch.float64,
    )

    result = calculate_internal_transmittance(d, alpha)

    assert result.shape == (3, 2)
    assert torch.isfinite(result).all()
    assert torch.all((result >= 0) & (result <= 1))
    assert torch.all(result[1:] <= result[:-1] + 1e-12)


def test_internal_transmittance_decreases_when_d1_increases():
    """
    A higher d_1 -> a lower tau
    """
    alpha = torch.tensor([[0.5]], dtype=torch.float64)

    d1_small = torch.tensor([[1.0]], dtype=torch.float64)
    d1_large = torch.tensor([[10.0]], dtype=torch.float64)

    tau_small = calculate_internal_transmittance(d1_small, alpha)
    tau_large = calculate_internal_transmittance(d1_large, alpha)

    assert torch.all(tau_large < tau_small)
    assert torch.allclose(tau_small, torch.exp(torch.tensor(-0.5)))
    assert torch.allclose(tau_large, torch.exp(torch.tensor(-5.0)))


def test_calculate_reflectance_output():
    """
    Test the result is bounded between [0,1]
    """
    lambdas = torch.tensor([0.5, 0.6])
    Kwater = torch.tensor([10.0, 12.0])
    Kdrymatter = torch.tensor([5.0, 6.0])
    kappa1 = torch.tensor([[0.01], [0.01]])
    n1 = torch.tensor([1.4, 1.4])
    n2 = torch.tensor([1.5, 1.5])
    d1 = torch.tensor([[1.0]])
    C_water = torch.tensor([[0.5]])
    C_drymatter = torch.tensor([[0.3]])

    R = calculate_reflectance(
        lambdas, Kwater, Kdrymatter, kappa1,
        n1, n2, d1, C_water, C_drymatter,
        torch.device("cpu")
    )

    assert R.shape == (2, 1)
    assert torch.all(torch.isfinite(R))
    assert torch.all((R >= 0) & (R <= 1))


def test_calculate_reflectance_effect_of_thickness():
    """
    Test the impact of d_1 on the total reflectance 
    a higher d_1 -> a lower R
    """
    lambdas = torch.tensor([0.5, 0.6])
    Kwater = torch.tensor([10.0, 12.0])
    Kdrymatter = torch.tensor([5.0, 6.0])
    kappa1 = torch.tensor([[0.01], [0.01]])
    n1 = torch.tensor([1.4, 1.4])
    n2 = torch.tensor([1.5, 1.5])
    C_water = torch.tensor([[0.5]])
    C_drymatter = torch.tensor([[0.3]])

    R_small = calculate_reflectance(
        lambdas, Kwater, Kdrymatter, kappa1,
        n1, n2, torch.tensor([[1.0]]),
        C_water, C_drymatter, torch.device("cpu")
    )

    R_large = calculate_reflectance(
        lambdas, Kwater, Kdrymatter, kappa1,
        n1, n2, torch.tensor([[10.0]]),
        C_water, C_drymatter, torch.device("cpu")
    )

    assert torch.all(R_large < R_small)







