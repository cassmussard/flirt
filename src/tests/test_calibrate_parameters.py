# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
import pytest
import torch

from calibrate_parameters import (
    GMM_Kdrymatter,
    CalibrateParameters,
    optimize_parameters,
)


@pytest.fixture
def test_data():
    """
    Prepare data to test functions
    """
    device = torch.device("cpu")
    n_lambdas = 20
    nb_leaf = 2

    lambdas = torch.linspace(8.0, 14.0, n_lambdas, device=device)

    K_water = torch.ones(n_lambdas, device=device) * 2000

    W = torch.ones((4, n_lambdas), device=device) * 0.01

    d1 = torch.ones((nb_leaf, 1), device=device) * 5.0
    C_water = torch.ones((nb_leaf, 1), device=device) * 0.005
    C_drymatter = torch.ones((nb_leaf, 1), device=device) * 0.001

    R_target = torch.ones(
        (n_lambdas, nb_leaf), device=device
    ) * 0.1

    return (
        device,
        lambdas,
        nb_leaf,
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
        R_target,
    )


def test_gmm_initialization():
    """
    Test the initialization of the model
    """
    device = torch.device("cpu")

    model = GMM_Kdrymatter(device)

    assert isinstance(model, torch.nn.Module)

    assert model.mu_params.shape == (3,)
    assert model.log_stds.shape == (4,)
    assert model.weights.shape == (4,)

    assert model.mu_min.shape == (3,)
    assert model.mu_max.shape == (3,)
    assert model.mu_last.shape == (1,)


def test_gmm_forward():
    """
    Check that the output is positive
    """
    device = torch.device("cpu")

    model = GMM_Kdrymatter(device)

    lambdas = torch.linspace(8.4, 13.5, 100, device=device)

    Kdrymatter = model(lambdas)

    assert Kdrymatter.shape == lambdas.shape
    assert torch.isfinite(Kdrymatter).all()
    assert torch.all(Kdrymatter > 0)


def test_gmm_means_bounds():
    """
    Check that the mus optimized respect the bounds
    """
    device = torch.device("cpu")

    model = GMM_Kdrymatter(device)

    means_free = model.mu_min + (
        model.mu_max - model.mu_min
    ) * torch.sigmoid(model.mu_params)

    assert torch.all(means_free >= model.mu_min)
    assert torch.all(means_free <= model.mu_max)

    assert model.mu_last.item() == pytest.approx(13.16)


def test_gmm_standard_deviation_bounds():
    """
    Check the bounds of logstds
    """
    device = torch.device("cpu")

    model = GMM_Kdrymatter(device)

    stds_free = 0.01 + 0.2 * torch.sigmoid(
        model.log_stds[:-1]
    )

    std_last = model.std_min_last + (
        model.std_max_last - model.std_min_last
    ) * torch.sigmoid(model.log_stds[-1])

    assert torch.all(stds_free >= 0.01)
    assert torch.all(stds_free <= 0.21)

    assert std_last >= model.std_min_last
    assert std_last <= model.std_max_last


def test_gmm_gradient():
    """
    Check the differentiability of parameters
    """
    device = torch.device("cpu")

    model = GMM_Kdrymatter(device)

    lambdas = torch.linspace(8.4, 13.5, 100, device=device)

    Kdrymatter = model(lambdas)

    loss = Kdrymatter.mean()
    loss.backward()

    assert model.mu_params.grad is not None
    assert model.log_stds.grad is not None
    assert model.weights.grad is not None

    assert torch.isfinite(model.mu_params.grad).all()
    assert torch.isfinite(model.log_stds.grad).all()
    assert torch.isfinite(model.weights.grad).all()



def test_calibrate_parameters_initialization(test_data):
    """
    Check the initialization
    """
    (
        device,
        lambdas,
        nb_leaf,
        *_
    ) = test_data

    model = CalibrateParameters(
        lambdas,
        device,
        nb_leaf,
    )

    assert isinstance(model, torch.nn.Module)

    assert model.n1_to_optimize.shape == (150,)
    assert model.n2_to_optimize.shape == (150,)

    assert model.alpha.shape == (nb_leaf, 1)
    assert model.beta.shape == (nb_leaf, 1)
    assert model.gamma.shape == (nb_leaf, 1)
    assert model.delta.shape == (nb_leaf, 1)

    assert isinstance(model.K_drymatter, GMM_Kdrymatter)


def test_calibrate_parameters_forward(test_data):
    """
    Check that the output is bounded in [0,1]
    """
    (
        device,
        lambdas,
        nb_leaf,
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
        _,
    ) = test_data

    model = CalibrateParameters(
        lambdas,
        device,
        nb_leaf,
    )

    R = model(
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
    )

    assert R.shape == (len(lambdas), nb_leaf)

    assert torch.isfinite(R).all()
    assert torch.all(R >= 0)
    assert torch.all(R <= 1)


def test_calibrate_parameters_gradient(test_data):
    """
    Check the gradients
    """
    (
        device,
        lambdas,
        nb_leaf,
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
        _,
    ) = test_data

    model = CalibrateParameters(
        lambdas,
        device,
        nb_leaf,
    )

    R = model(
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
    )

    loss = R.mean()
    loss.backward()

    parameters = [
        model.n1_to_optimize,
        model.n2_to_optimize,
        model.alpha,
        model.beta,
        model.gamma,
        model.delta,
        model.K_drymatter.mu_params,
        model.K_drymatter.log_stds,
        model.K_drymatter.weights,
    ]

    for parameter in parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_optimize_parameters_output(test_data, monkeypatch):
    """
    Check that the optimized parameters respect the physical constraints
    """
    class FakeLBFGS:
        def __init__(self, params, **kwargs):
            self.params = list(params)

        def zero_grad(self):
            for param in self.params:
                if param.grad is not None:
                    param.grad.zero_()

        def step(self, closure):
            return closure()

    monkeypatch.setattr(
        torch.optim,
        "LBFGS",
        FakeLBFGS,
    )

    (
        device,
        lambdas,
        nb_leaf,
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
        R_target,
    ) = test_data

    Kdrymatter, n1, n2 = optimize_parameters(
        lambdas,
        device,
        nb_leaf,
        d1,
        C_water,
        C_drymatter,
        K_water,
        W,
        R_target,
    )

    assert Kdrymatter.shape == lambdas.shape
    assert n1.shape == lambdas.shape
    assert n2.shape == lambdas.shape

    assert torch.isfinite(Kdrymatter).all()
    assert torch.isfinite(n1).all()
    assert torch.isfinite(n2).all()

    assert torch.all(Kdrymatter > 0)

    assert torch.all(n1 >= 1)
    assert torch.all(n1 <= 2)

    assert torch.all(n2 >= 1)
    assert torch.all(n2 <= 2)