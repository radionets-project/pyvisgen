from collections.abc import Iterable, Sequence
from typing import Any, Literal, Self, TypeAlias

import torch
from torch import nn

from .core import Chain, JonesMatrix, RIMEContext

EffectSpec: TypeAlias = str | JonesMatrix
EffectsSpec: TypeAlias = str | Sequence[EffectSpec] | JonesMatrix | Chain | None
MatrixValue: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]

def _as_scalar(term: JonesMatrix, value: MatrixValue) -> torch.Tensor: ...
def apply_matrix(
    X: torch.Tensor, term: JonesMatrix, value: MatrixValue
) -> torch.Tensor: ...
def parse_effects(spec: EffectsSpec, obs: Any) -> Chain: ...

class RIME(nn.Module):
    def __init__(
        self,
        lm: Chain | JonesMatrix | Iterable[JonesMatrix] | None = None,
        uv: Chain | JonesMatrix | Iterable[JonesMatrix] | None = None,
    ) -> None: ...
    @property
    def fourier(self) -> JonesMatrix | None: ...
    @property
    def _fused(self) -> JonesMatrix | None: ...
    @classmethod
    def from_observation(
        cls,
        obs: Any,
        ft: Literal["default", "reversed", "finufft"] = "default",
        mode: str = "full",
        lm_effects: EffectsSpec = None,
        uv_effects: EffectsSpec = None,
        eps: float = 1e-8,
    ) -> Self: ...
    def _apply_terms(
        self, sky: torch.Tensor, ctx: RIMEContext, terms: list[JonesMatrix]
    ) -> torch.Tensor: ...
    def integrate(self, sky: torch.Tensor, ctx: RIMEContext) -> torch.Tensor: ...
    def forward(self, sky: torch.Tensor, ctx: RIMEContext) -> torch.Tensor: ...
    def extra_repr(self) -> str: ...
