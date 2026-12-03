from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self

import torch
from torch import nn

if TYPE_CHECKING:
    from pyvisgen.simulation.observation import ValidBaselineSubset

__all__ = [
    "MATRIX_REGISTRY",
    "Chain",
    "JonesMatrix",
    "LambdaMatrix",
    "RIMEContext",
    "build_matrix",
    "register_matrix",
]

# Used below to print the correct shape for a given matrix
# structure when validating
_TRAILING_DIMS = {"scalar": 0, "diagonal": 1, "full": 2}


@dataclass
class RIMEContext:
    """Everything a :class:`JonesMatrix` may need to compute its Jones term
    for one batch of baselines.

    Attributes
    ----------
    bas : :class:`~pyvisgen.simulation.ValidBaselineSubset`
        Batch of baselines (``B`` baselines).
    lm : :class:`~torch.Tensor`
        Direction cosines of the ``P`` pixels, shape ``(P, 2)``.
    rd : :class:`~torch.Tensor`
        RA offset and Dec of the pixels in radian, shape ``(P, 2)``.
    freqs : :class:`~torch.Tensor`
        The ``F`` frequencies in Hz at which the RIME is evaluated. The
        :class:`~pyvisgen.simulation.rime.RIME` averages the visibilities
        over them.

    Notes
    -----
    RIMEContext will likely be updated in future releases once we
    add more effect Jones matrices, e.g., atmospheric effects.
    """

    bas: ValidBaselineSubset
    lm: torch.Tensor
    rd: torch.Tensor
    freqs: torch.Tensor
    _antenna_indices: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, init=False, repr=False
    )

    @classmethod
    def from_spw(
        cls,
        bas: ValidBaselineSubset,
        lm: torch.Tensor,
        rd: torch.Tensor,
        spw_low: float | torch.Tensor,
        spw_high: float | torch.Tensor,
    ) -> RIMEContext:
        """Creates a context for one spectral window, evaluated at its
        lower and upper edge (``F = 2``).
        """
        edges = [
            torch.as_tensor(f, dtype=torch.float64).to(lm.device)
            for f in (spw_low, spw_high)
        ]
        return cls(bas=bas, lm=lm, rd=rd, freqs=torch.stack(edges))

    @property
    def device(self) -> torch.device:
        return self.lm.device

    @property
    def num_baselines(self) -> int:
        return self.bas.u_valid.shape[0]

    @property
    def num_pixels(self) -> int:
        return self.lm.shape[0]

    @property
    def num_freqs(self) -> int:
        return self.freqs.shape[0]

    @property
    def antenna_indices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Indices ``(p, q)`` of the two antennas of every baseline,
        each of shape ``(B,)``.

        Falls back to antenna ``0`` if the baselines carry no station
        pairs (e.g., in dense mode).
        """
        if self._antenna_indices is None:
            pairs = self.bas.st_id_pairs
            if pairs.ndim == 2 and pairs.shape[0] == self.num_baselines:
                pairs = pairs.to(self.device).long()
                self._antenna_indices = (pairs[:, 0], pairs[:, 1])
            else:
                zeros = torch.zeros(
                    self.num_baselines, dtype=torch.long, device=self.device
                )
                self._antenna_indices = (zeros, zeros)

        return self._antenna_indices


class JonesMatrix(nn.Module):
    r"""Base class of all RIME effects.

    A matrix computes its Jones term for a :class:`RIMEContext` in
    :meth:`forward` and carries the meta information needed to apply it.

    Attributes
    ----------
    structure : {'scalar', 'diagonal', 'full'}
        Structure of the Jones term. ``'scalar'`` terms commute with
        everything, ``'diagonal'`` terms are given as the two
        diagonal entries ``(..., 2)``, ``'full'`` terms as
        ``(..., 2, 2)`` matrices.
    antenna_based : bool
        If ``True``, :meth:`forward` returns a tuple ``(J_p, J_q)``
        that is applied as :math:`J_p X J_q^H`. Otherwise a single
        baseline-based term :math:`M_{pq}` is returned and applied
        elementwise, :math:`M_{pq} \odot X`.
    direction_dependent : bool
        If ``True``, the term has a pixel axis and can only be used in the
        ``lm`` chain. Direction-independent terms can be used in both
        ``uv`` and ``lm`` chains.
    baseline_dependent : bool
        If ``False``, the value has a baseline axis of size ``1`` (e.g., the
        beam of an array of identical dishes). Fourier terms that combine the
        Fourier transform with the sum, i.e. integration, over the pixels
        (e.g., :class:`FourierNUFFT`) require all other ``lm`` terms to
        be baseline-independent. Default: ``True``

    Notes
    -----
    Shapes of the value(s) returned by :meth:`forward`:

    * direction-dependent: ``(F, B, P) + trailing``
    * direction-independent: ``(F, B) + trailing``

    where ``trailing`` is ``()``, ``(2,)``, or ``(2, 2)`` depending on
    :attr:`structure`. ``F``, ``B``, and ``P`` may be ``1`` to broadcast.
    Values must be on ``ctx.device``.

    Custom matrices can also be made available by name as a plugin through the
    ``pyvisgen.matrices`` entry point group, see also :func:`build_matrix`.
    """

    structure: Literal["scalar", "diagonal", "full"] = "scalar"
    antenna_based: bool = True
    direction_dependent: bool = False
    baseline_dependent: bool = True

    #: Name used to refer to the matrix.
    #: Should only be set by function register_matrix.
    registry_name: str | None = None

    def forward(
        self, ctx: RIMEContext
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def from_observation(cls, obs: Any, **kwargs) -> Self:
        """Creates the matrix from an
        :class:`~pyvisgen.simulation.Observation` object.
        This is used when, e.g., building the RIME from a
        configuration. The default calls the constructor with
        ``kwargs`` only.

        The behaviour of this method can be changed for every child
        class that inherits from JonesMatrix.
        """
        return cls(**kwargs)

    def __mul__(self, other: object) -> Chain:
        if not isinstance(other, (JonesMatrix, Chain)):
            return NotImplemented
        return Chain(self, other)

    def check_value(
        self,
        value: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        domain: str,
    ) -> None:
        """Validates the value returned by :meth:`forward`."""
        name = type(self).__name__

        if self.antenna_based:
            if not (isinstance(value, tuple) and len(value) == 2):
                raise TypeError(
                    f"{name} is antenna-based and must return a tuple (J_p, J_q)."
                )
            tensors = value
        else:
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"{name} is baseline-based and must return a single tensor."
                )
            tensors = (value,)

        axes = ["F", "B", "P"] if self.direction_dependent else ["F", "B"]
        axes += ["2"] * _TRAILING_DIMS[self.structure]
        expected = len(axes)
        direction = (
            "direction-dependent"
            if self.direction_dependent
            else "direction-independent"
        )
        for t in tensors:
            if t.ndim != expected:
                raise ValueError(
                    f"{name} returned a tensor with {t.ndim} dimensions, expected "
                    f"{expected} ({', '.join(axes)}) for a {self.structure}, "
                    f"{direction} term in the {domain} chain. See the allowed "
                    "shapes for pyvisgen.simulation.rime.JonesMatrix."
                )

    def extra_repr(self) -> str:
        return (
            f"structure={self.structure}, antenna_based={self.antenna_based}, "
            f"direction_dependent={self.direction_dependent}, "
            f"baseline_dependent={self.baseline_dependent}"
        )


class LambdaMatrix(JonesMatrix):
    """Wraps a callable ``fn(ctx) -> value`` into a :class:`JonesMatrix`.

    This class is only intended for quick custom effects without
    the need for writing a subclass.

    Parameters
    ----------
    fn : callable
        Function computing the Jones term from a :class:`RIMEContext`.
        Must follow the allowed shapes of :class:`JonesMatrix`.
    structure : {'scalar', 'diagonal', 'full'}, optional
        Default: ``'scalar'``
    antenna_based : bool, optional
        Default: ``True``
    direction_dependent : bool, optional
        Default: ``False``
    baseline_dependent : bool, optional
        Default: ``True``
    name : str, optional
        Name shown in the representation of the matrix.
    """

    def __init__(
        self,
        fn: Callable[[RIMEContext], torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        structure: Literal["scalar", "diagonal", "full"] = "scalar",
        antenna_based: bool = True,
        direction_dependent: bool = False,
        baseline_dependent: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self.fn = fn
        self.baseline_dependent = baseline_dependent
        self.structure = structure
        self.antenna_based = antenna_based
        self.direction_dependent = direction_dependent
        self.name = name or getattr(fn, "__name__", "lambda")

    def forward(
        self, ctx: RIMEContext
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.fn(ctx)

    def extra_repr(self) -> str:
        return f"name={self.name}, " + super().extra_repr()


class Chain(nn.Module):
    """Ordered product of :class:`JonesMatrix` terms.

    The terms are stored in the order they are written in the RIME,
    i.e. ``Chain(A, B, C)`` represents :math:`A B C X C^H B^H A^H` with
    ``C`` being applied first.

    Parameters
    ----------
    *terms : :class:`JonesMatrix` or :class:`Chain`
        Terms of the chain. Nested chains are flattened.
    """

    def __init__(self, *terms: JonesMatrix | Chain) -> None:
        super().__init__()
        flat: list[JonesMatrix] = []
        for term in terms:
            if isinstance(term, Chain):
                flat.extend(term.terms)  # ty: ignore[invalid-argument-type]
            elif isinstance(term, JonesMatrix):
                flat.append(term)
            else:
                raise TypeError(
                    "Chain terms must be JonesMatrix instances, but got "
                    f"{type(term).__name__}."
                )
        self.terms = nn.ModuleList(flat)

    @classmethod
    def coerce(cls, terms: JonesMatrix | Chain | Iterable[JonesMatrix] | None) -> Chain:
        """Manually convert ``None``, a single matrix, or an iterable to a chain."""
        if terms is None:
            return cls()
        if isinstance(terms, Chain):
            return terms
        if isinstance(terms, JonesMatrix):
            return cls(terms)
        return cls(*terms)

    def __mul__(self, other: object) -> Chain:
        if not isinstance(other, (JonesMatrix, Chain)):
            return NotImplemented
        return Chain(self, other)

    def __iter__(self) -> Iterator[JonesMatrix]:
        return iter(self.terms)  # ty: ignore[invalid-return-type]

    def __len__(self) -> int:
        return len(self.terms)

    def __getitem__(self, i: int) -> JonesMatrix:
        return self.terms[i]  # ty: ignore[invalid-return-type]

    def inner_to_outer(self) -> list[JonesMatrix]:
        """Terms in the order they are applied."""
        return list(reversed(self.terms))  # ty: ignore[invalid-return-type]

    def __str__(self) -> str:
        return " * ".join(type(t).__name__ for t in self.terms) or "1"


MATRIX_REGISTRY: dict[str, type[JonesMatrix]] = {}


def register_matrix(
    name: str, short: str | None = None
) -> Callable[[type[JonesMatrix]], type[JonesMatrix]]:
    """Class decorator registering a :class:`JonesMatrix` under ``name``,
    so that it can be used in configuration files.

    Parameters
    ----------
    name : str
        Name to register the Jones matrix under.
    short : str or None, optional
        Optional shorthand name for the matrix, e.g.,
        "R" instead of "rotation". Default: ``None``

    Examples
    --------
    >>> @register_matrix("my_effect")
    ... class MyEffect(JonesMatrix): ...

    Or, optionally register your effect with an additional shorthand name:
    >>> @register_matrix("my_effect", short="M")
    ... class MyEffect(JonesMatrix): ...
    """

    def decorator(cls: type[JonesMatrix]) -> type[JonesMatrix]:
        if not issubclass(cls, JonesMatrix):
            raise TypeError("Only JonesMatrix subclasses can be registered.")

        MATRIX_REGISTRY[name] = cls
        cls.registry_name = name

        if isinstance(short, str):
            MATRIX_REGISTRY[short] = cls

        return cls

    return decorator


def build_matrix(spec: str, obs: Any, **kwargs) -> JonesMatrix:
    """Builds a matrix from a registry name, a plugin name, or an
    import path.

    Names are resolved in the following order:

    1. Matrices registered with :func:`register_matrix`, including the
       built-in matrices (case-insensitive).
    2. Plugins of installed packages in the ``'pyvisgen.matrices'`` entry
       point group, see :meth:`~pyvisgen._plugin_manager.PluginManager.get_matrix`.
    3. Import paths ``'package.module:ClassName'``.

    Parameters
    ----------
    spec : str
        Registry name (e.g. ``'beam'``), plugin name, or import path
        of a :class:`JonesMatrix` subclass.
    obs : :class:`~pyvisgen.simulation.Observation`
        Observation passed to :meth:`JonesMatrix.from_observation`.
    **kwargs
        Passed to :meth:`JonesMatrix.from_observation`.
    """
    from pyvisgen._plugin_manager import PluginManager

    spec = spec.strip()

    if ":" in spec:
        module_name, cls_name = spec.split(":", 1)
        cls = getattr(importlib.import_module(module_name), cls_name)
        if not (isinstance(cls, type) and issubclass(cls, JonesMatrix)):
            raise TypeError(f"'{spec}' is not a JonesMatrix subclass.")
    elif spec in MATRIX_REGISTRY:
        cls = MATRIX_REGISTRY[spec]
        if spec in PluginManager.get_matrix_names():
            warnings.warn(
                f"The matrix plugin '{spec}' is colliding with the registered "
                f"matrix {cls.__name__}. Use its import path instead.",
                stacklevel=2,
            )
    elif spec in (plugins := PluginManager.get_matrix_names()):
        cls = PluginManager.get_matrix(spec)
    else:
        raise ValueError(
            f"Unknown RIME matrix '{spec}'. Registered matrices: "
            f"{sorted(MATRIX_REGISTRY)}, installed plugins: {plugins}. Custom "
            "matrices can be registered with register_matrix, provided as plugin "
            "via the 'pyvisgen.matrices' entry point, or given as "
            "'package.module:ClassName'."
        )

    return cls.from_observation(obs, **kwargs)  # ty:ignore[unresolved-attribute]
