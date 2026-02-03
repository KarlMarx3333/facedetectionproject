"""Effect chain runner."""

from __future__ import annotations

from typing import Iterable, List

from .base import Effect
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket


class EffectChain:
    """Simple sequential effect chain."""

    def __init__(self, effects: Iterable[Effect]) -> None:
        self._effects: List[Effect] = list(effects)

    def apply(self, packet: FramePacket, ctx: FrameContext, state: PipelineState, controls) -> FramePacket:
        for effect in self._effects:
            packet = effect.apply(packet, ctx, state, controls)
        return packet
