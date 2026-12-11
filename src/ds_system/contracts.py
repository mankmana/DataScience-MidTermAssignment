"""Shared contracts between data-science stages."""

from dataclasses import dataclass
from typing import Literal


Verdict = Literal["GO", "FIX-FIRST", "STOP"]


@dataclass(frozen=True)
class StageResult:
    """Machine-readable summary returned by a workflow stage."""

    stage: str
    status: Literal["success", "blocked"]
    artifact_paths: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
