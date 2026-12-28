"""How far a conversion is, for whoever wants to show it or stop it.

``convert(..., progress=report)`` calls ``report(fraction, stage)`` as the fit proceeds:
``fraction`` goes from 0 to 1 and never back, ``stage`` names what is being fitted
(``"shape"``, ``"pose"`` or ``"surface"``). An exception raised by ``report`` ends the
conversion and reaches the caller of ``convert``; that is how a conversion is stopped.

The fits do not know how many steps they will take, so the fraction is an estimate: each
part of a conversion has a share of the whole, and a fit moves through its share faster at
first (most fits end long before their last allowed step).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable

Report = Callable[[float, str], None]

#: Steps after which an iterative fit is taken to be half way through what is left.
_HALF_LIFE = 12.0


class _Progress:
    """The part of the whole (``low`` to ``high``) that the running code accounts for."""

    def __init__(self, report: Report) -> None:
        self.report = report
        self.low, self.high, self.stage, self.last = 0.0, 1.0, "", 0.0

    def at(self, fraction: float) -> None:
        fraction = min(max(float(fraction), 0.0), 1.0)
        self.last = max(self.last, self.low + (self.high - self.low) * fraction)
        self.report(self.last, self.stage)


_current: ContextVar[_Progress | None] = ContextVar("hand2hand_conversion_progress", default=None)


@contextmanager
def reporting(report: Report | None) -> Iterator[None]:
    """Send the progress of the conversions inside to ``report`` (None: to nobody)."""
    if report is None:
        yield
        return
    token = _current.set(_Progress(report))
    try:
        report(0.0, "")
        yield
    finally:
        _current.reset(token)


@contextmanager
def span(start: float, end: float, stage: str | None = None) -> Iterator[None]:
    """The code inside accounts for ``start`` to ``end`` of the current part (fractions of
    it), and is at ``end`` when it is over."""
    progress = _current.get()
    if progress is None:
        yield
        return
    low, high, name = progress.low, progress.high, progress.stage
    progress.low, progress.high = low + (high - low) * start, low + (high - low) * end
    if stage is not None:
        progress.stage = stage
    try:
        progress.at(0.0)
        yield
        progress.at(1.0)
    finally:
        progress.low, progress.high, progress.stage = low, high, name


def at(fraction: float) -> None:
    """The current part is this far (0 to 1)."""
    progress = _current.get()
    if progress is not None:
        progress.at(fraction)


def step(count: int) -> None:
    """An iterative fit of unknown length has taken ``count`` steps in the current part."""
    progress = _current.get()
    if progress is not None:
        progress.at(1.0 - 0.5 ** (count / _HALF_LIFE))
