"""concrete_dic – 2D Digital Image Correlation for concrete structures.

Stage 1 modules
---------------
io         image sequences and their timestamps
calib      pixel -> mm scale
engine     correlation engines (built-in reference engine, adapters for Pyvale / SUN-DIC)
post       strain fields, crack maps, virtual gauges (length, crack width, rotation)
sync       merging DIC results with external data (load cell, LVDT ...)
plots      strain maps and time-series diagrams
synthetic  speckle images with known deformation, for testing and validation
"""

from .io.images import ImageSequence, load_sequence
from .calib.scale import Scale, ScaleFit, fit_scale
from .engine.base import DisplacementField, PointTracks
from .engine.builtin import SubsetEngine
from .post.strain import StrainField, compute_strain, crack_classes, crack_map
from .post.autogauge import (AutoGauge, GaugeStation, auto_gauges, check_gauge, choose_gauge,
                             gauge_candidates)
from .post.cracks import CrackPath, find_branches, trace_crack
from .post.gauge_edit import (GaugeEditor, GaugeRecord, compare_branches, load_gauges, place_gauges,
                             save_gauges, station_opposite)
from .post.gauges import Gauge, gauge_series, gauges_to_frame
from .sync.external import load_external, merge_on_time
from .sync.offset import TimeOffset, fit_time_offset

__version__ = "0.1.0"

__all__ = [
    "ImageSequence", "load_sequence", "Scale", "ScaleFit", "fit_scale",
    "DisplacementField", "PointTracks", "SubsetEngine",
    "StrainField", "compute_strain", "crack_classes", "crack_map",
    "CrackPath", "find_branches", "trace_crack",
    "AutoGauge", "GaugeStation", "auto_gauges", "check_gauge", "choose_gauge", "gauge_candidates",
    "GaugeEditor", "GaugeRecord", "compare_branches", "load_gauges", "place_gauges", "save_gauges",
    "station_opposite",
    "Gauge", "gauge_series", "gauges_to_frame",
    "load_external", "merge_on_time", "TimeOffset", "fit_time_offset",
]
