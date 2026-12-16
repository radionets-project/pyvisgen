import torch

def fourier_kernel(
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    lm: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor: ...
def angular_distance(rd: torch.Tensor, dec: float | torch.Tensor) -> torch.Tensor: ...
def jinc(x: torch.Tensor) -> torch.Tensor: ...
def beam_pattern(
    theta: torch.Tensor, diameters: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor: ...
