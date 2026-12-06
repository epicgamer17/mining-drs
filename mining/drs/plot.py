import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Optional, Union, Sequence, Any, List

# Visual styling constants
DEFAULT_FIGSIZE = (10, 6)
DEFAULT_STYLE = "seaborn-v0_8-whitegrid"
DEFAULT_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
]


def apply_plot_style() -> None:
    """
    Apply the default matplotlib stylesheet and seaborn configuration.
    
    Power User Note: Standardizes visual aesthetics across all plots.
    """
    try:
        plt.style.use(DEFAULT_STYLE)
    except OSError:
        pass


def _get_ax(ax: Optional[plt.Axes] = None, figsize: tuple = DEFAULT_FIGSIZE) -> plt.Axes:
    """
    Return the given axes or create a fresh one with default style applied.
    
    Always returns plt.Axes to guarantee a consistent contract across the plotting API.
    """
    apply_plot_style()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _resolve_data(item: Any, data: Optional[Any] = None) -> Any:
    """Extract a data column/key if a string key is passed with a dataset."""
    if data is not None and isinstance(item, str):
        return data[item]
    return item


def _normalize_y_list(y: Any) -> List[Any]:
    """Determine whether y is a single series/column or a collection of series/columns."""
    if isinstance(y, str):
        return [y]
    if isinstance(y, (list, tuple)):
        if len(y) == 0:
            return []
        first = y[0]
        if isinstance(first, (str, list, tuple, np.ndarray, pd.Series)):
            return list(y)
        return [y]
    return [y]


def plot_series(
    y: Union[str, Sequence[Any], List[Union[str, Sequence[Any]]]],
    x: Union[str, Sequence[Any]] = "time",
    *,
    data: Optional[Any] = None,
    label: Optional[Union[str, List[str]]] = None,
    ax: Optional[plt.Axes] = None,
    is_step: bool = False,
    colors: Optional[List[str]] = None,
    add_legend: bool = True,
    **line_kwargs,
) -> plt.Axes:
    """
    Plot single or multiple series against an x-axis. Always returns plt.Axes.

    Args:
        y: Column name(s), key(s), or raw sequence(s) to plot on y-axis.
        x: Column name, key, or sequence to plot on x-axis. Defaults to "time".
        data: Mapping or DataFrame containing named columns/keys.
        label: Custom label or list of labels for legend.
        ax: Existing matplotlib Axes to plot onto.
        is_step: If True, uses step line plotting.
        colors: List of hexadecimal or named colors.
        add_legend: If True, automatically adds a legend.
        **line_kwargs: Extra keyword args passed to plt.Axes.plot/step.

    Returns:
        plt.Axes: The populated Matplotlib Axes.
    """
    ax = _get_ax(ax)
    plot_colors = colors or DEFAULT_COLORS

    x_data = _resolve_data(x, data)
    y_list = _normalize_y_list(y)

    if isinstance(label, str):
        labels = [label]
    elif isinstance(label, (list, tuple)):
        labels = list(label)
    else:
        labels = []

    for i, y_item in enumerate(y_list):
        color = plot_colors[i % len(plot_colors)]
        y_data = _resolve_data(y_item, data)
        lbl = labels[i] if i < len(labels) else (str(y_item) if isinstance(y_item, str) else None)

        kwargs = dict(line_kwargs)
        kwargs.setdefault("linewidth", 2)

        if is_step:
            kwargs.setdefault("where", "post")
            ax.step(x_data, y_data, label=lbl, color=color, **kwargs)
        else:
            ax.plot(x_data, y_data, label=lbl, color=color, **kwargs)

    if add_legend and any(ax.get_legend_handles_labels()[1]):
        ax.legend(frameon=True)

    return ax


def plot_time_series(
    df: Optional[Any] = None,
    y_columns: Optional[Union[str, List[str]]] = None,
    time_col: str = "time",
    title: Optional[str] = None,
    y_label: Optional[str] = None,
    is_step: bool = False,
    ax: Optional[plt.Axes] = None,
    add_legend: bool = True,
    colors: Optional[List[str]] = None,
    *,
    data: Optional[Any] = None,
    **line_kwargs,
) -> plt.Axes:
    """Plot multiple time-series curves on a single axis. Always returns plt.Axes."""
    ax = _get_ax(ax, DEFAULT_FIGSIZE)
    dataset = df if df is not None else data

    cols = y_columns
    if cols is None and dataset is not None:
        cols = [c for c in dataset.columns if c != time_col]

    if cols is not None:
        plot_series(
            y=cols,
            x=time_col,
            data=dataset,
            ax=ax,
            is_step=is_step,
            colors=colors,
            add_legend=False,
            **line_kwargs,
        )

    if title:
        ax.set_title(title, fontsize=14, pad=15)
    if y_label:
        ax.set_ylabel(y_label, fontsize=12)

    if add_legend and any(ax.get_legend_handles_labels()[1]):
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc="upper right",
            bbox_to_anchor=(1, 1.1),
            ncol=max(1, len(labels)),
            frameon=True,
        )

    return ax


def plot_safety_margin(
    df: Optional[Any] = None,
    level_col: Optional[Union[str, Sequence[float]]] = None,
    constraint_value: float = 0.0,
    time_col: Union[str, Sequence[float]] = "time",
    constraint_type: str = "upper",
    title: str = "Safety Margin (Distance to Constraint)",
    danger_threshold: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
    *,
    data: Optional[Any] = None,
) -> plt.Axes:
    """Plot level safety margin relative to upper or lower constraints. Always returns plt.Axes."""
    ax = _get_ax(ax, (12, 6))
    dataset = df if df is not None else data

    time_data = _resolve_data(time_col, dataset)
    level_data = _resolve_data(level_col, dataset)

    if constraint_type == "upper":
        margin = constraint_value - level_data
    else:
        margin = level_data - constraint_value

    ax.plot(time_data, margin, label="Safety Margin", color="steelblue", linewidth=2)
    ax.axhline(
        y=0,
        color="red",
        linestyle="-",
        linewidth=1.5,
        alpha=0.8,
        label="Constraint Boundary",
    )

    if danger_threshold is not None:
        ax.axhline(
            y=danger_threshold,
            color="orange",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
            label=f"Danger Threshold ({danger_threshold})",
        )
        ax.fill_between(
            time_data,
            margin,
            0,
            where=(margin < danger_threshold),
            color="red",
            alpha=0.15,
            label="Danger Zone",
        )

    ax.fill_between(
        time_data,
        margin,
        0,
        where=(margin < 0),
        color="red",
        alpha=0.3,
        label="Constraint Violated",
    )

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("Simulation Time", fontsize=12)
    ax.set_ylabel("Margin (distance to constraint)", fontsize=12)
    ax.legend(loc="best", frameon=True)

    return ax


def plot_dual_axis_step(
    df: Optional[Any] = None,
    y1_col: Optional[Union[str, Sequence[float]]] = None,
    y2_col: Optional[Union[str, Sequence[float]]] = None,
    y1_label: str = "Axis 1",
    y2_label: str = "Axis 2",
    y1_color: str = "saddlebrown",
    y2_color: str = "darkorange",
    time_col: Union[str, Sequence[float]] = "time",
    title: str = "Dual Axis Step Plot",
    ax: Optional[plt.Axes] = None,
    *,
    data: Optional[Any] = None,
) -> plt.Axes:
    """Plot two steps on dual y-axes for scale-disparate variables. Always returns plt.Axes."""
    ax = _get_ax(ax, DEFAULT_FIGSIZE)
    dataset = df if df is not None else data

    time_data = _resolve_data(time_col, dataset)

    lines = []
    if y1_col is not None:
        y1_data = _resolve_data(y1_col, dataset)
        line1 = ax.step(
            time_data,
            y1_data,
            label=y1_label,
            color=y1_color,
            where="post",
            linewidth=2,
        )
        ax.set_ylabel(y1_label, color=y1_color, fontsize=12)
        ax.tick_params(axis="y", labelcolor=y1_color)
        lines.extend(line1)

    if y2_col is not None:
        y2_data = _resolve_data(y2_col, dataset)
        ax_twin = ax.twinx()
        line2 = ax_twin.step(
            time_data,
            y2_data,
            label=y2_label,
            color=y2_color,
            where="post",
            linewidth=2,
        )
        ax_twin.set_ylabel(y2_label, color=y2_color, fontsize=12)
        ax_twin.tick_params(axis="y", labelcolor=y2_color)
        lines.extend(line2)

    if lines:
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="upper right", bbox_to_anchor=(1.12, 1))

    ax.set_title(title, fontsize=14, pad=15)
    ax.grid(True)
    ax.set_xlabel("Simulation Time", fontsize=12)

    return ax


class Dashboard:
    """Grid layout manager for composing simulation diagnostics plots."""

    def __init__(
        self,
        nrows: int = 1,
        ncols: int = 1,
        figsize: tuple = (12, 8),
        sharex: bool = False,
        title: Optional[str] = None,
    ):
        apply_plot_style()
        self.fig, axes_raw = plt.subplots(nrows, ncols, figsize=figsize, sharex=sharex)
        if isinstance(axes_raw, np.ndarray):
            self.axes = list(axes_raw.flatten())
        elif isinstance(axes_raw, (list, tuple)):
            self.axes = list(axes_raw)
        else:
            self.axes = [axes_raw]

        for ax in self.axes:
            ax.tick_params(labelbottom=True)

        if title:
            self.fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)

    def link_xaxes(self, indices: Optional[Sequence[int]] = None):
        """Link x-axis limits across specified subplot indices (or all if None)."""
        if indices is None:
            indices = list(range(len(self.axes)))
        if len(indices) <= 1:
            return
        base_ax = self.axes[indices[0]]
        for idx in indices[1:]:
            self.axes[idx].sharex(base_ax)
            self.axes[idx].tick_params(labelbottom=True)

    def __getitem__(self, idx: int) -> plt.Axes:
        return self.axes[idx]

    def __len__(self) -> int:
        return len(self.axes)

    def __iter__(self):
        return iter(self.axes)

    def show(self):
        try:
            self.fig.tight_layout(rect=[0, 0, 1, 0.97])
        except (OSError, ValueError, UserWarning):
            pass
        plt.show()

    def save(self, path: str, **kwargs):
        try:
            self.fig.tight_layout(rect=[0, 0, 1, 0.97])
        except (OSError, ValueError, UserWarning):
            pass
        kwargs.setdefault("bbox_inches", "tight")
        self.fig.savefig(path, **kwargs)
