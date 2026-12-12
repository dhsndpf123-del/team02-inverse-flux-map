import math

import torch


def sam_step(optimizer, scaler, closure, rho):
    """Run one L2 SAM update and return the unperturbed batch loss."""
    optimizer.zero_grad(set_to_none=True)
    loss = closure()
    scaler.scale(loss).backward()

    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.grad is not None
    ]
    if not parameters:
        raise RuntimeError("SAM requires at least one parameter gradient")

    gradients = [parameter.grad for parameter in parameters]
    # A common AMP loss scale cancels when normalizing the gradients.
    grad_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients))).item()
    if not math.isfinite(grad_norm):
        if not scaler.is_enabled():
            raise FloatingPointError("SAM received nonfinite gradients before perturbation")
        scaler.unscale_(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return loss.detach()

    norm_floor = torch.finfo(gradients[0].dtype).tiny
    perturbation_scale = rho / max(grad_norm, norm_floor)
    with torch.no_grad():
        original_weights = [parameter.clone() for parameter in parameters]
    try:
        with torch.no_grad():
            torch._foreach_add_(parameters, gradients, alpha=perturbation_scale)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(closure()).backward()
    finally:
        with torch.no_grad():
            torch._foreach_copy_(parameters, original_weights)

    scaler.step(optimizer)
    scaler.update()
    return loss.detach()
