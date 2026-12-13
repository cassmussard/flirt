# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2024 CESBIO / Centre National d'Etudes Spatiales
"""
Exponential integral Ei in Pytorch from:
https://src.koda.cnrs.fr/mmdc/prosailvae/-/blob/main/src/prosailvae/expi_torch.py?ref_type=heads
"""

import torch


def pos_expi(x):
    k = torch.arange(1, 75, dtype=x.dtype, device=x.device)
    r = torch.cumprod(x.unsqueeze(-1) * k / torch.square(k + 1), dim=-1)
    ga = torch.tensor([0.5772156649015328], dtype=x.dtype, device=x.device)
    y = ga + torch.log(x) + x * (1 + (r).sum(-1))
    return y


def ein(x):
    k = torch.arange(1, 75, dtype=x.dtype, device=x.device)
    r = torch.cumprod(-x.unsqueeze(-1) * k / torch.square(k + 1), dim=-1)
    return x * (1 + (r).sum(-1))


def torch_e1xg(x):
    t0 = torch.zeros_like(x)
    M = 20
    for k in range(M, 0, -1):
        t0 = k / (1 + k / (x + t0))
    e = torch.exp(-x) / (x + t0)
    return e


def torch_e1xl(x):
    ga = torch.tensor([0.5772156649015328], dtype=x.dtype, device=x.device)
    e = -ga - torch.log(x.clamp(min=1e-10)) + ein(x)
    return e


def e1(x, approx_switch=1):
    e = torch.zeros_like(x)
    x_l0 = x < 0
    x_la = x < approx_switch
    x_ga = x >= approx_switch
    e[x_l0] = torch.nan
    e[x_la] = torch_e1xl(x[x_la])
    e[x_ga] = torch_e1xg(x[x_ga])
    return e


def neg_expi(x):
    return -e1(-x)


def expi(x):
    ei = torch.zeros_like(x)
    x_l0 = x < 0
    x_g0 = x > 0
    ei[x_l0] = neg_expi(x[x_l0])
    ei[x_g0] = pos_expi(x[x_g0])
    return ei


class Expi(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i):
        result = expi(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (i,) = ctx.saved_tensors
        return grad_output * (i.exp() / i)
