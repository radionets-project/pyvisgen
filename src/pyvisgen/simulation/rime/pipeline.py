from typing import Self

import torch
from torch import nn

from .core import Chain, JonesMatrix, RIMEContext, build_matrix
from .effects import Beam, FeedRotation, Fourier, FourierNUFFT

__all__ = ["RIME", "apply_matrix", "parse_effects"]


def _as_scalar(term, value) -> torch.Tensor:
    """Converts an (antenna-based) scalar term into a scalar value."""
    if term.antenna_based:
        jp, jq = value
        return jp * jq.conj()
    return value


def apply_matrix(X, term, value) -> torch.Tensor:
    r"""Applies the value of a :class:`JonesMatrix` ``term``
    to the source coherencies ``X`` of shape ``(..., 2, 2)``.

    * antenna-based: :math:`J_p X J_q^H`
    * baseline-based: :math:`M_{pq} \odot X` (element-wise product)
    """
    if term.structure == "scalar":
        return X * _as_scalar(term, value)[..., None, None]

    if not term.antenna_based:
        if term.structure == "diagonal":
            raise ValueError(
                f"{type(term).__name__}: baseline-based terms must be "
                "'scalar' or 'full'."
            )
        return X * value

    jp, jq = value
    if term.structure == "diagonal":
        return X * jp[..., :, None] * jq.conj()[..., None, :]

    return jp.to(X.dtype) @ X @ jq.to(X.dtype).mH


def parse_effects(spec, obs) -> Chain:
    """Builds a :class:`Chain` from a string, a :class:`JonesMatrix`, a sequence,
    a :class:`Chain` or ``None``.

    Parameters
    ----------
    spec : str, sequence, :class:`JonesMatrix`, :class:`Chain`, or None
        Either a RIME-like string, e.g., ``'beam * fourier'``, a sequence of
        registry names / import paths / :class:`JonesMatrix` instances in RIME
        order (outer to inner), or already-built matrices.
    obs : :class:`~pyvisgen.simulation.Observation`
        Observation instance used to build the matrices.
    """
    if spec is None or isinstance(spec, (JonesMatrix, Chain)):
        return Chain.coerce(spec)  # Force create chain from None or JonesMatrix

    if isinstance(spec, str):
        spec = [s for s in spec.split("*") if s.strip()]
        if spec == ["1"]:
            spec = []

    return Chain(
        *[s if isinstance(s, JonesMatrix) else build_matrix(s, obs) for s in spec]
    )


class RIME(nn.Module):
    r"""Customizable Radio Interferometer Measurement Equation.

    This class computes visibilities :math:`V_{pq}` as

    .. math::

        V_{pq} = \left\langle \mathbf{G}_{p}\left[\sum_{lm}
            \mathbf{E}_{p}\mathbf{B}\mathbf{E}_{q}^\mathrm{H}\right]
            \mathbf{G}_{q}^\mathrm{H}\right\rangle_\nu

    where :math:`\mathbf{E}` is the ``lm`` chain (applied inside the sky
    integration), :math:`\mathbf{G}` the ``uv`` chain (applied after the
    integration), and :math:`\langle\cdot\rangle_\nu` the average over the
    frequencies of the :class:`RIMEContext`.

    Parameters
    ----------
    lm : :class:`Chain`, :class:`JonesMatrix`, iterable, optional
        Terms inside the integration in RIME order, e.g.,
        ``Beam(...) * Fourier()``.
    uv : :class:`Chain`, :class:`JonesMatrix`, iterable, optional
        Terms outside the integration in RIME order, e.g.,
        ``Gain(...) * FeedRotation(...)``.

    Notes
    -----
    The Fourier transform is a term of the ``lm`` chain:

    * :class:`Fourier` (direct Fourier transform) returns the kernel
      :math:`K_{fbp}` (Note: :math:`f = \mathrm{frequencies}`,
      :math:`b = \mathrm{baselines}`, and :math:`p = \mathrm{pixels}`).
      Like every other ``lm`` term it is applied to the
      sky/source coherencies, then the RIME sums over the pixels.
    * :class:`FourierNUFFT` performs the multiplication *and* the sum over
      the pixels with a non-uniform FFT. The other ``lm`` terms are applied
      to the sky first and must therefore be baseline-independent.

    The ``uv`` chain is applied per frequency of the :class:`RIMEContext`,
    then the visibilities are averaged over the frequencies.

    Examples
    --------
    >>> rime = RIME(lm=Beam(diam, dec) * Fourier(), uv=FeedRotation("linear"))
    >>> vis = rime(
    ...     B, ctx=RIMEContext.from_spw(bas, lm, rd, f_low, f_high)
    ... )  # call to RIME.forward()
    """

    def __init__(self, lm=None, uv=None) -> None:
        super().__init__()
        self.lm = Chain.coerce(lm)
        self.uv = Chain.coerce(uv)
        self._validate()

    def _validate(self) -> None:
        for term in self.uv:
            if term.direction_dependent:
                raise ValueError(
                    f"{type(term).__name__} is direction-dependent and can only "
                    "be used in the lm chain."
                )

        fourier = [t for t in self.lm if getattr(t, "is_fourier", False)]
        if len(fourier) > 1:
            raise ValueError("The lm chain may contain at most one Fourier term.")

        fused = self._fused
        if fused is not None and any(
            t.baseline_dependent for t in self.lm if t is not fused
        ):
            raise ValueError(
                f"{type(fused).__name__} requires all other lm terms to be "
                "baseline-independent. Move direction-independent terms into "
                "the uv chain. Hint: Print the terms to see the meta information"
                "for each term."
            )

    @property
    def fourier(self) -> JonesMatrix | None:
        """The Fourier term of the ``lm`` chain."""
        return next((t for t in self.lm if getattr(t, "is_fourier", False)), None)

    @property
    def _fused(self) -> JonesMatrix | None:
        """The Fourier term if it combines transform and integration."""
        fourier = self.fourier
        if fourier is not None and getattr(fourier, "fused_integration", False):
            return fourier
        return None

    @classmethod
    def from_observation(
        cls,
        obs,
        ft,
        mode,
        lm_effects=None,
        uv_effects=None,
        eps=1e-8,
    ) -> Self:
        """Builds the RIME for a given observation.

        Chains that are not given explicitly are derived from the
        observation.

        * ``lm``: Will be ``Beam * Fourier`` if ``obs.corrupted`` otherwise it will
            be ``Fourier``. Setting ``ft='reversed'`` puts the Fourier term as the
            outermost term, while ``ft='finufft'`` uses :class:`FourierNUFFT`.
        * ``uv``: Will use :class:`FeedRotation` if ``obs.polarization`` is set and
          ``mode != 'dense'``.

        Parameters
        ----------
        obs : :class:`~pyvisgen.simulation.Observation`
            Observation class instance.
        ft : {'default', 'reversed', 'finufft'}, optional
            Type of Fourier transform to use.
        mode : str, optional
            Simulation mode, see :func:`~pyvisgen.simulation.vis_loop`.
        lm_effects, uv_effects : str, sequence, :class:`JonesMatrix`, or None
            Explicit chains, see :func:`parse_effects`.
        eps : float, optional
            Precision of the FINUFFT. Default: ``1e-8``
        """
        if ft not in ("default", "reversed", "finufft"):
            raise ValueError(
                f"Unsupported ft {ft!r}. Choose 'default', 'reversed', or 'finufft'."
            )

        # NOTE: The following will need to be expanded, should we add more effects
        # as part of the default simulation chain
        if lm_effects is None:
            if ft == "finufft":
                fourier = FourierNUFFT.from_observation(obs, eps=eps)
            else:
                fourier = Fourier()

            terms: list[JonesMatrix] = [fourier]
            if obs.corrupted:
                beam = Beam.from_observation(obs)
                terms = [fourier, beam] if ft == "reversed" else [beam, fourier]
            lm = Chain(*terms)
        else:
            lm = parse_effects(lm_effects, obs)

        if uv_effects is None:
            uv = Chain()
            if obs.polarization and mode != "dense":
                uv = Chain(FeedRotation.from_observation(obs))
        else:
            uv = parse_effects(uv_effects, obs)

        return cls(lm=lm, uv=uv)

    def _apply_terms(
        self, sky: torch.Tensor, ctx: RIMEContext, terms: list[JonesMatrix]
    ) -> torch.Tensor:
        """Applies ``terms`` (inner to outer) to the sky of shape
        ``(P, 2, 2)`` without summing over the pixels.

        Returns
        -------
        :class:`~torch.Tensor`
            Coherencies of shape ``(F | 1, B | 1, P, 2, 2)``.

        Notes
        -----
        * F = frequencies
        * B = baselines
        * P = pixels
        """
        X = sky.to(torch.complex128)[None, None]

        for term in terms:
            value = term(ctx)
            term.check_value(value, "lm")

            if not term.direction_dependent:
                if term.antenna_based:
                    value = (value[0].unsqueeze(2), value[1].unsqueeze(2))
                else:
                    value = value.unsqueeze(2)

            X = apply_matrix(X, term, value)

        return X

    def integrate(self, sky: torch.Tensor, ctx: RIMEContext) -> torch.Tensor:
        """Applies the ``lm`` chain and sums over the pixels.

        Parameters
        ----------
        sky : :class:`~torch.Tensor`
            Brightness matrices of shape ``(P, 2, 2)``.
        ctx : :class:`RIMEContext`
            Context for any :class:`JonesMatrix` inside
            the Jones :class:`Chain` of the RIME.

        Returns
        -------
        :class:`~torch.Tensor`
            Coherencies of shape ``(F | 1, B | 1, 2, 2)``.

        Notes
        -----
        * F = frequencies
        * B = baselines
        * P = pixels
        """
        if sky.ndim != 3 or sky.shape[-2:] != (2, 2):
            raise ValueError(
                "Expected brightness matrices of shape (P, 2, 2), "
                f"got {tuple(sky.shape)}."
            )

        terms = self.lm.inner_to_outer()
        fused = self._fused

        if fused is None:
            return self._apply_terms(sky, ctx, terms).sum(dim=-3)

        others = [t for t in terms if t is not fused]
        image = self._apply_terms(sky, ctx, others)  # (F | 1, 1, P, 2, 2)
        return fused.integrate(image[:, 0], ctx)  # ty:ignore[call-non-callable]

    def forward(self, sky: torch.Tensor, ctx: RIMEContext) -> torch.Tensor:
        """Computes the visibilities for the complete chain.

        Parameters
        ----------
        sky : :class:`~torch.Tensor`
            Brightness matrices of shape ``(P, 2, 2)``.
        ctx : :class:`RIMEContext`
            Context for any :class:`JonesMatrix` inside
            the Jones :class:`Chain` of the RIME.

        Returns
        -------
        :class:`~torch.Tensor`
            ``complex128`` visibilities of shape ``(B, 2, 2)``, averaged
            over the frequencies of ``ctx``.
        """
        V = self.integrate(sky, ctx)

        for term in self.uv.inner_to_outer():
            value = term(ctx)
            term.check_value(value, "uv")
            V = apply_matrix(V, term, value)

        V = V.expand(ctx.num_freqs, ctx.num_baselines, 2, 2)

        return V.mean(dim=0)

    def extra_repr(self) -> str:
        return f"V = {self.uv} [ Σ_lm {self.lm} B ]"
