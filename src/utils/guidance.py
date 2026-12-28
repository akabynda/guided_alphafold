"""Gradient normalization for standalone NMR guidance."""

import math

import torch


def validate_guidance_eps(value):
    message = "guidance_eps must be a finite positive scalar"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


def parse_guidance_eps(value):
    # PyYAML reads scientific notation without a decimal point as text.
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError as error:
            raise ValueError("guidance_eps must be numeric") from error
    return validate_guidance_eps(value)


def smooth_nmr_gradient(gradient, eps):
    eps = validate_guidance_eps(eps)
    # Avoid squaring tiny float32 components or eps in the input precision.
    g = gradient.double()
    norm = torch.linalg.vector_norm(g, dim=(-2, -1), keepdim=True)
    return (g / torch.hypot(norm, norm.new_tensor(eps))).to(gradient.dtype)
