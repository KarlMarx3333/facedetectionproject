"""Effect base classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket

if TYPE_CHECKING:
    from ..core.frame_pipeline import ControlsState


class Effect:
    """Base class for video effects."""

    name = "Effect"

    def apply(
        self,
        packet: FramePacket,
        ctx: FrameContext,
        state: PipelineState,
        controls: "ControlsState",
    ) -> FramePacket:
        return packet
