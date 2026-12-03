from math import pi

import torch
from scipy.constants import c
from torch.special import bessel_j1

__all__ = [
    "angular_distance",
    "beam_pattern",
    "fourier_kernel",
    "jinc",
]


def fourier_kernel(
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    lm: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor:
    r"""Direct Fourier transform
    :math:`\exp(-2\pi i \nu (ul + vm + w(n - 1)) / c)` of every baseline
    towards every pixel.

    Parameters
    ----------
    u, v, w : :class:`~torch.Tensor`, shape ``(B,)``
        Baseline coordinates in metres.
    lm : :class:`~torch.Tensor`, shape ``(P, 2)``
        Direction cosines of the pixels.
    freqs : :class:`~torch.Tensor`, shape ``(F,)``
        Frequencies in Hz.

    Returns
    -------
    :class:`~torch.Tensor`
        Complex kernel of shape ``(F, B, P)``.
    """
    l = lm[..., 0]  # noqa: E741
    m = lm[..., 1]
    n = torch.sqrt(1 - l**2 - m**2)

    ul = u[..., None] * l
    vm = v[..., None] * m
    wn = w[..., None] * (n - 1)

    # New favourite function: torch.polar :)
    # Using torch polar gives us a small speed up and reduces the memory footprint
    # for the Fourier transform. This is because previously we would convert
    # the tensors to complex tensors (using * 1j), which creates a memory
    # overhead. torch.polar skips these intermediate tensors and creates the complex
    # tensor directly.
    phase = (ul + vm + wn)[None] * (freqs * (-2 * pi / c))[:, None, None]
    return torch.polar(torch.ones((), dtype=phase.dtype, device=phase.device), phase)


def angular_distance(rd: torch.Tensor, dec: float | torch.Tensor) -> torch.Tensor:
    r"""Calculates the angular distance of every pixel in the ``rd`` grid
    from the source position.

    Parameters
    ----------
    rd : :func:`~torch.tensor`
        Tensor of shape ``(..., 2)`` as created by
        :meth:`~pyvisgen.simulation.observation.Observation.create_rd_grid`.
        ``rd[..., 0]`` is the RA offset from the phase centre and
        ``rd[..., 1]`` the absolute Dec of each pixel, both in radian.
    dec : float or :class:`~torch.Tensor`
        Declination of the source position in degree.

    Returns
    -------
    theta : :func:`~torch.tensor`
        Tensor of shape ``rd.shape[:-1]`` containing the angular
        distance of every pixel from the source position in radian.

    Notes
    -----
    The RA offset in ``rd`` is a coordinate difference and not an angle
    on the sky, which is why it cannot be used directly in a Pythagorean
    distance. The angular distance is therefore calculated as the exact
    great-circle separation in its haversine form,

    .. math::

        \theta = 2 \arcsin\sqrt{\sin^2\frac{\Delta\delta}{2}
        + \cos\delta_0 \cos\delta \sin^2\frac{\Delta\alpha}{2}},

    where :math:`\Delta\alpha` is the RA offset, :math:`\delta` the Dec
    of the pixel, :math:`\delta_0` the Dec of the source position, and
    :math:`\Delta\delta = \delta - \delta_0`. This requires no small-angle
    approximation and remains well conditioned for
    :math:`\theta \rightarrow 0`.

    The source position is assumed to be the phase centre.
    """
    dec0 = torch.deg2rad(torch.as_tensor(dec, dtype=torch.float64).to(rd.device))
    # rd[..., 0] is the RA *offset* from the phase centre, not an absolute RA
    ra = rd[..., 0]
    dec_pix = rd[..., 1]
    sin_half = torch.sqrt(
        torch.sin(0.5 * (dec_pix - dec0)) ** 2
        + torch.cos(dec0) * torch.cos(dec_pix) * torch.sin(0.5 * ra) ** 2
    )
    return 2.0 * torch.arcsin(torch.clamp(sin_half, max=1.0))


def jinc(x: torch.Tensor) -> torch.Tensor:
    r"""Jinc function :math:`2 J_1(x) / x` with :math:`\mathrm{jinc}(0) = 1`.

    Implemented with :func:`torch.where` instead of boolean indexing, which
    avoids a device-host synchronisation and keeps the function
    differentiable.

    Parameters
    ----------
    x : :class:`~torch.Tensor`
        Input values.

    Returns
    -------
    :class:`~torch.Tensor`
        Jinc function evaluated at ``x``.
    """
    nonzero = x != 0
    safe_x = torch.where(nonzero, x, torch.ones_like(x))
    return torch.where(nonzero, 2 * bessel_j1(safe_x) / safe_x, torch.ones_like(x))


def beam_pattern(
    theta: torch.Tensor, diameters: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    r"""Voltage pattern of a uniformly illuminated circular aperture,
    :math:`E = \mathrm{jinc}(\pi D \theta \nu / c)`.

    Parameters
    ----------
    theta : :class:`~torch.Tensor`
        Angular distance of the pixels from the pointing centre in radian,
        shape ``(P,)``.
    diameters : :class:`~torch.Tensor`
        Dish diameters in metres, shape ``(N,)``.
    freqs : :class:`~torch.Tensor`
        Frequencies in Hz, shape ``(F,)``.

    Returns
    -------
    :class:`~torch.Tensor`
        Real voltage pattern of shape ``(F, N, P)``.
    """
    scale = pi / c * freqs.to(theta.dtype)[:, None, None]
    return jinc(scale * diameters.to(theta)[None, :, None] * theta[None, None, :])
