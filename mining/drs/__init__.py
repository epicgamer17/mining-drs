import logging

__version__ = "0.1.4"

logging.getLogger(__name__).addHandler(logging.NullHandler())

from .module import Module
from .material import Flow, Entity, blend_flows, split_flow
from .components import Storage, Processor
from .engine import DRSEngine, SimResult
from .variables import Variable, Level, Timer
from .telemetry import Telemetry
from .plot import (
    Dashboard,
    plot_series,
    plot_time_series,
    plot_safety_margin,
    plot_dual_axis_step,
    apply_plot_style,
)

__all__ = [
    "DRSEngine",
    "SimResult",
    "Variable",
    "Level",
    "Timer",
    "Module",
    "Storage",
    "Processor",
    "Flow",
    "Entity",
    "blend_flows",
    "split_flow",
    "Telemetry",
    "Dashboard",
    "plot_series",
    "plot_time_series",
    "plot_safety_margin",
    "plot_dual_axis_step",
    "apply_plot_style",
]
