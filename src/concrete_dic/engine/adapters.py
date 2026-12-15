"""Adapters to external DIC engines (stage 2).

Each adapter must implement ``Engine`` from ``base.py`` and convert the
external results to ``DisplacementField`` / ``PointTracks``. That keeps the rest
of the tool (post-processing, plots, GUI) independent of the engine.

Candidates
----------
* Pyvale   – MIT, Python API, fast multithreaded reliability-guided 2D DIC
             https://github.com/Computer-Aided-Validation-Laboratory/pyvale
* SUN-DIC  – MIT, Python API + GUI, IC-GN / IC-LM, absolute & relative updates
             https://pypi.org/project/SUN-DIC/

Install with ``pip install -e .[pyvale]`` or ``pip install -e .[sundic]``.
The exact calls depend on the library version, so they are left as TODO here
and should be written against the installed version.
"""

from __future__ import annotations

from .base import DisplacementField, Engine, PointTracks


class PyvaleEngine(Engine):
    def __init__(self, subset: int = 31, step: int = 10, **options):
        try:
            import pyvale  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install Pyvale: pip install -e .[pyvale]") from exc
        self.subset, self.step, self.options = subset, step, options

    def field(self, images, roi=None, mask=None) -> DisplacementField:  # pragma: no cover
        # TODO: call pyvale's 2D DIC on (images[0], images[k]) and map the
        # result grid to DisplacementField(x, y, u, v, quality).
        raise NotImplementedError("Pyvale adapter – stage 2")

    def track_points(self, images, points) -> PointTracks:  # pragma: no cover
        # Option: run field() on a small ROI around each point and interpolate.
        raise NotImplementedError("Pyvale adapter – stage 2")


class SunDicEngine(Engine):
    def __init__(self, subset: int = 31, step: int = 10, **options):
        try:
            import sundic  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install SUN-DIC: pip install -e .[sundic]") from exc
        self.subset, self.step, self.options = subset, step, options

    def field(self, images, roi=None, mask=None) -> DisplacementField:  # pragma: no cover
        raise NotImplementedError("SUN-DIC adapter – stage 2")

    def track_points(self, images, points) -> PointTracks:  # pragma: no cover
        raise NotImplementedError("SUN-DIC adapter – stage 2")
