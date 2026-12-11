"""Built-in RIME effects.

Quick reference:

+-----------------------+-------------------+-----------+---------+----------------+
| JonesMatrix           | Registry name     | Structure | Antenna | Direction dep. |
+=======================+===================+===========+=========+================+
| :class:`Fourier`      | ``fourier``       | scalar    | no      | yes            |
+-----------------------+-------------------+-----------+---------+----------------+
| :class:`FourierNUFFT` | ``finufft``       | scalar    | no      | yes (NUFFT)    |
+-----------------------+-------------------+-----------+---------+----------------+
| :class:`Beam`         | ``beam``          | scalar    | yes     | yes            |
+-----------------------+-------------------+-----------+---------+----------------+
| :class:`FeedRotation` | ``feed_rotation`` | diag/full | yes     | no             |
+-----------------------+-------------------+-----------+---------+----------------+
| :class:`Gain`         | ``gain``          | diag/full | yes     | no             |
+-----------------------+-------------------+-----------+---------+----------------+
"""

from typing import Any, Literal, Self

import torch
from scipy.constants import c
from torch import nn

from .core import JonesMatrix, RIMEContext, register_matrix
from .kernels import angular_distance, beam_pattern, fourier_kernel

try:
    from radioft.finufft import CupyFinufft

    _FINUFFT_AVAIL = True
    _FINUFFT_ERROR = ""

except ImportError as e:
    _FINUFFT_AVAIL = False
    _FINUFFT_ERROR = str(e)


__all__ = [
    "Beam",
    "FeedRotation",
    "Fourier",
    "FourierNUFFT",
    "Gain",
]


@register_matrix("fourier")
class Fourier(JonesMatrix):
    r"""Basic direct Fourier transform (DFT) kernel
    :math:`K_{pq} = \exp(-2\pi i \nu (ul + vm + w(n - 1)) / c)`.

    Attributes
    ----------
    is_fourier : bool
        Marks the matrix as the Fourier term of the RIME. Default: ``True``.
    fused_integration : bool
        If ``True``, the matrix replaces multiplication and summation over
        all pixels with the :meth:`integrate` method in the
        :class:`~pyvisgen.simulation.rime.pipeline.RIME` pipeline.
    """

    structure = "scalar"
    antenna_based = False
    direction_dependent = True

    is_fourier = True

    fused_integration = False

    def forward(self, ctx: RIMEContext) -> torch.Tensor:
        bas = ctx.bas
        return fourier_kernel(bas.u_valid, bas.v_valid, bas.w_valid, ctx.lm, ctx.freqs)

    def extra_repr(self) -> str:
        return (
            f"is_fourier={self.is_fourier}, "
            f"fused_integration={self.fused_integration}, " + super().extra_repr()
        )


@torch.compile
@register_matrix("finufft")
class FourierNUFFT(Fourier):
    """Fourier term evaluated with the GPU non-uniform FFT of
    :mod:`radioft` (cuFINUFFT).

    The FINUFFT combines the Fourier kernel with the summation over all pixels.
    For this purpose, FourierNUFFT defines it's own :meth:`integrate` method.
    For this reason, all other terms of the ``lm`` chain have to be
    baseline-independent (e.g., :class:`Beam` of a homogeneous array);
    direction-independent terms such as :class:`FeedRotation` must be
    placed in the ``uv`` chain.

    Parameters
    ----------
    img_size : int
        Size of the sky image in pixels.
    fov : float
        Field of view in arcsec.
    eps : float, optional
        Requested precision of the FINUFFT. Default: ``1e-8``
    """

    fused_integration = True

    def __init__(self, img_size: int, fov: float, eps: float = 1e-8) -> None:
        super().__init__()
        self.img_size = img_size
        self.fov = fov
        self.eps = eps
        self._finufft = None

    @classmethod
    def from_observation(cls, obs: Any, **kwargs) -> Self:
        return cls(img_size=obs.img_size, fov=obs.fov, **kwargs)

    def forward(self, ctx: RIMEContext) -> torch.Tensor:
        raise RuntimeError(
            "FourierNUFFT combines the Fourier transform with the integration and "
            "cannot be evaluated as a standalone matrix."
        )

    def integrate(self, image: torch.Tensor, ctx: RIMEContext) -> torch.Tensor:
        """Computes the visibilities of an image with the NUFFT.

        Parameters
        ----------
        image : :class:`~torch.Tensor`, shape (F | 1, P, 2, 2)
            Image with all other ``lm`` terms applied.
        ctx : :class:`RIMEContext`

        Returns
        -------
        :class:`~torch.Tensor`
            Visibilities of shape (F, B, 2, 2).
        """
        if not _FINUFFT_AVAIL:
            raise RuntimeError(_FINUFFT_ERROR)

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Finufft backend requires a "
                "CUDA-enabled GPU to run."
            )

        if self._finufft is None:
            self._finufft = CupyFinufft(
                image_size=self.img_size, fov_arcsec=self.fov, eps=self.eps
            )

        l_coords = ctx.lm[..., 0]
        m_coords = ctx.lm[..., 1]
        n_coords = torch.sqrt(1 - l_coords**2 - m_coords**2)

        bas = ctx.bas
        # (F, P, 4): the four entries of the brightness matrices
        image = image.expand(ctx.num_freqs, *image.shape[1:]).flatten(-2)

        vis = []
        for f, img_f in zip(ctx.freqs, image):
            u = bas.u_valid / c * f
            v = bas.v_valid / c * f
            w = bas.w_valid / c * f
            vis.append(
                torch.stack(
                    [
                        self._finufft.nufft(
                            img_f[:, k], l_coords, m_coords, n_coords, u, v, w
                        )
                        for k in range(4)
                    ],
                    dim=-1,
                )
            )

        return torch.stack(vis).unflatten(-1, (2, 2))

    def extra_repr(self) -> str:
        return (
            f"img_size={self.img_size}, fov={self.fov}, eps={self.eps}, "
            + super().extra_repr()
        )


@torch.compile
@register_matrix("beam")
class Beam(JonesMatrix):
    r"""Primary beam of circular dishes,
    :math:`E_p = \mathrm{jinc}(\pi D_p \theta \nu / c)`, pointing at the
    phase centre.

    For arrays with identical dishes, the beam is evaluated once and is
    baseline-independent (shape ``(F, 1, P)``). For arrays with mixed
    dish diameters, the beam of every antenna is evaluated
    per baseline (shape ``(F, B, P)``).

    Parameters
    ----------
    diameters : array_like
        Dish diameter of every station in metres.
    dec : float or :class:`~torch.Tensor`
        Declination of the phase centre in degree.
    """

    structure = "scalar"
    antenna_based = True
    direction_dependent = True

    def __init__(self, diameters: torch.Tensor, dec: float | torch.Tensor) -> None:
        super().__init__()
        diameters = torch.as_tensor(diameters, dtype=torch.float64).flatten()

        # Move diameters and dec to module buffer, so that they get moved to
        # device automatically with the entire module. With this we don't have
        # to manage devices for every single tensor anymore.
        # Note, that persistent=False prevents storing the tensors in the module's
        # state_dict, which we don't need here (we only care about moving the tensors
        # to device). See https://stackoverflow.com/a/78326933
        self.register_buffer("diameters", diameters, persistent=False)
        self.register_buffer(
            "dec", torch.as_tensor(dec, dtype=torch.float64), persistent=False
        )

        # Check if all antenna diameters are the same. This is important
        # for arrays like the EHT, where telescopes may have different
        # diameters. In this case, we will have to return the
        # respective beams for each antenna using their IDs.
        # See method forward below.
        self.same_diameter = bool((diameters == diameters[0]).all())
        self.baseline_dependent = not self.same_diameter

    @classmethod
    def from_observation(cls, obs: Any, **kwargs) -> Self:
        return cls(diameters=obs.array.diam, dec=obs.dec, **kwargs)

    def forward(self, ctx: RIMEContext) -> tuple[torch.Tensor, torch.Tensor]:
        theta = angular_distance(ctx.rd, self.dec)  # ty: ignore[invalid-argument-type]

        if self.same_diameter:
            E = beam_pattern(theta, self.diameters[:1], ctx.freqs)  # ty: ignore[not-subscriptable]
            return E, E

        E = beam_pattern(theta, self.diameters, ctx.freqs)  # ty: ignore[invalid-argument-type]
        p, q = ctx.antenna_indices
        return E[:, p], E[:, q]

    def extra_repr(self) -> str:
        return f"same_diameter={self.same_diameter}, " + super().extra_repr()


@register_matrix("feed_rotation")
class FeedRotation(JonesMatrix):
    r"""Rotation of the feeds with the parallactic angle :math:`\chi`.

    .. math::

        P_\mathrm{lin} = \begin{pmatrix} \cos\chi & -\sin\chi \\
            \sin\chi & \cos\chi \end{pmatrix}, \qquad
        P_\mathrm{circ} = \begin{pmatrix} e^{-i\chi} & 0 \\
            0 & e^{i\chi} \end{pmatrix}

    The term is direction-independent and is applied as
    :math:`P_p X P_q^H` with the parallactic angles of both antennas of a
    baseline (``q1_valid`` and ``q2_valid``).

    Parameters
    ----------
    feed : {'linear', 'circular'}
        Feed type.
    """

    antenna_based = True
    direction_dependent = False

    def __init__(self, feed: str) -> None:
        super().__init__()
        if feed not in ("linear", "circular"):
            raise ValueError(
                f"FeedRotation expects feed 'linear' or 'circular', but got {feed!r}."
            )
        self.feed = feed
        self.structure = "diagonal" if feed == "circular" else "full"

    @classmethod
    def from_observation(cls, obs: Any, **kwargs) -> Self:
        return cls(feed=obs.polarization, **kwargs)

    def _matrix(self, chi: torch.Tensor) -> torch.Tensor:
        if self.feed == "circular":
            phase = torch.polar(torch.ones_like(chi), chi)
            return torch.stack((phase.conj(), phase), dim=-1)[None]

        s = torch.sin(chi)
        c = torch.cos(chi)
        return torch.stack(
            (torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)),
            dim=-2,
        )[None]

    def forward(self, ctx: RIMEContext) -> tuple[torch.Tensor, torch.Tensor]:
        return self._matrix(ctx.bas.q1_valid), self._matrix(ctx.bas.q2_valid)

    def extra_repr(self) -> str:
        return f"feed={self.feed}, " + super().extra_repr()


@register_matrix("gain")
class Gain(JonesMatrix):
    r"""Learnable, direction-independent complex gain :math:`G_p` per
    antenna (and optionally per frequency).

    The gains are stored as two :class:`torch.nn.Parameter`s (real
    and imaginary part), so a PyTorch optimizer can be used to fit them
    to measured visibilities, e.g., for calibration.

    Parameters
    ----------
    num_antennas : int
        Number of stations.
    structure : {'scalar', 'diagonal', 'full'}, optional
        Structure of the gain matrices. Default: ``'diagonal'``
    num_freqs : int, optional
        Number of frequencies with independent gains. ``1`` shares the
        gains across all frequencies of a :class:`RIMEContext`.
        Default: ``1``
    init : :class:`~torch.Tensor`, optional
        Complex initial values of shape ``(num_freqs, num_antennas)``
        + trailing dims. If ``None``, defaults to the identity.
        Default: ``None``
    requires_grad : bool, optional
        Default: ``True``
    """

    antenna_based = True
    direction_dependent = False

    def __init__(
        self,
        num_antennas: int,
        structure: Literal["scalar", "diagonal", "full"] = "diagonal",
        num_freqs: int = 1,
        init: torch.Tensor | None = None,
        requires_grad: bool = True,
    ) -> None:
        super().__init__()
        self.structure = structure

        shape = (num_freqs, num_antennas)
        if init is None:
            if structure == "scalar":
                init = torch.ones(shape, dtype=torch.complex128)
            elif structure == "diagonal":
                init = torch.ones((*shape, 2), dtype=torch.complex128)
            else:
                init = torch.eye(2, dtype=torch.complex128).expand(*shape, 2, 2)

        init = torch.as_tensor(init, dtype=torch.complex128)
        self.real = nn.Parameter(init.real.clone(), requires_grad=requires_grad)
        self.imag = nn.Parameter(init.imag.clone(), requires_grad=requires_grad)

    @classmethod
    def from_observation(cls, obs: Any, **kwargs) -> Self:
        return cls(num_antennas=len(obs.array.diam), **kwargs)

    @property
    def gains(self) -> torch.Tensor:
        """Complex gains of shape ``(num_freqs, num_antennas, ...)``."""
        return torch.complex(self.real, self.imag)

    def forward(self, ctx: RIMEContext) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gains.to(ctx.device)
        p, q = ctx.antenna_indices
        return g[:, p], g[:, q]
