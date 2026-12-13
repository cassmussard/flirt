# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
import pytest
import torch

from flirt.src.inversion import CalibrateParameters, inversion_parameters


@pytest.fixture
def test_data():
    """
    Prepare data to test the functions
    """
    n_lambdas = 10

    device = torch.device("cpu")
    lambdas = torch.linspace(8, 14, n_lambdas, device=device)

    n1 = torch.ones(n_lambdas, device=device)
    n2 = 1.5 * torch.ones(n_lambdas, device=device)

    K_water = 2000 * torch.ones(n_lambdas, device=device)
    K_drymatter = 3.0 * torch.ones(n_lambdas, device=device)

    W = 0.01 * torch.ones((4, n_lambdas), device=device)

    C_water = torch.tensor([[0.005]], device=device)
    C_drymatter = torch.tensor([[0.001]], device=device)
    d1 = torch.tensor([[5.0]], device=device)

    return (
        device,
        lambdas,
        n1,
        n2,
        K_water,
        K_drymatter,
        W,
        C_water,
        C_drymatter,
        d1,
    )


def test_calibrate_parameters_initialization(test_data):
    """
    Test the initialization of the model
    """
    device, lambdas, *_ = test_data

    model = CalibrateParameters(lambdas, device)

    assert isinstance(model, torch.nn.Module)
    assert isinstance(model.alpha_norm, torch.nn.Parameter)
    assert isinstance(model.beta_norm, torch.nn.Parameter)
    assert isinstance(model.gamma_norm, torch.nn.Parameter)
    assert isinstance(model.delta_norm, torch.nn.Parameter)


def test_calibrate_parameters_forward(test_data):
    """
    Test that the forward function returns a bounded reflectance in [0,1]
    """
    (
        device,
        lambdas,
        n1,
        n2,
        K_water,
        K_drymatter,
        W,
        C_water,
        C_drymatter,
        d1,
    ) = test_data

    model = CalibrateParameters(lambdas, device)

    R = model(
        n1,
        n2,
        K_drymatter,
        K_water,
        W,
        C_water,
        C_drymatter,
        d1,
    )

    assert R.shape == (len(lambdas), 1)
    assert torch.isfinite(R).all()
    assert torch.all(R >= 0)
    assert torch.all(R <= 1)


def test_calibrate_parameters_gradient(test_data):

    """
    Test the differentiability of parameters
    """
    (
        device,
        lambdas,
        n1,
        n2,
        K_water,
        K_drymatter,
        W,
        C_water,
        C_drymatter,
        d1,
    ) = test_data

    model = CalibrateParameters(lambdas, device)

    R = model(
        n1,
        n2,
        K_drymatter,
        K_water,
        W,
        C_water,
        C_drymatter,
        d1,
    )

    loss = R.mean()
    loss.backward()

    assert model.alpha_norm.grad is not None
    assert model.beta_norm.grad is not None
    assert model.gamma_norm.grad is not None
    assert model.delta_norm.grad is not None


def test_inversion_parameters_output(test_data):
    """
    Test that the inverted parameters are bounded in [0,1]
    """
    (
        device,
        lambdas,
        n1,
        n2,
        K_water,
        K_drymatter,
        W,
        _,
        _,
        _,
    ) = test_data

    nb_leaf = 2

    d1 = torch.full((nb_leaf, 1), 5.0, device=device)
    C_water = torch.full((nb_leaf, 1), 0.005, device=device)
    C_drymatter = torch.full((nb_leaf, 1), 0.01, device=device)

    R_target = 0.1 * torch.ones(
        (nb_leaf, len(lambdas)),
        device=device,
    )

    alpha, beta, gamma, delta = inversion_parameters(
        device,
        lambdas,
        K_water,
        K_drymatter,
        n1,
        n2,
        W,
        d1,
        C_water,
        C_drymatter,
        R_target,
        nb_leaf,
    )

    for parameter in (alpha, beta, gamma, delta):
        assert parameter.shape == (1, nb_leaf)
        assert torch.isfinite(parameter).all()
        assert torch.all(parameter >= 0)
        assert torch.all(parameter <= 1)


def test_inversion_parameters_negative_W(test_data):
    """
    Test function with negative W returns an error
    """
    (
        device,
        lambdas,
        n1,
        n2,
        K_water,
        K_drymatter,
        _,
        _,
        _,
        _,
    ) = test_data

    nb_leaf = 1

    W = -0.01 * torch.ones((4, len(lambdas)), device=device)

    d1 = torch.tensor([[5.0]], device=device)
    C_water = torch.tensor([[0.005]], device=device)
    C_drymatter = torch.tensor([[0.01]], device=device)

    R_target = 0.1 * torch.ones(
        (nb_leaf, len(lambdas)),
        device=device,
    )

    with pytest.raises(ValueError):
        inversion_parameters(
            device,
            lambdas,
            K_water,
            K_drymatter,
            n1,
            n2,
            W,
            d1,
            C_water,
            C_drymatter,
            R_target,
            nb_leaf,
        )