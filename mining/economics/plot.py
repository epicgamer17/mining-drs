"""Mining economics visualization routines."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_net_smelter_return_breakdown(
    nsr_results: pd.DataFrame,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (13, 5),
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Renders dual-panel NSR breakdown: revenue contributions and block model distribution.

    Parameters
    ----------
    nsr_results : pd.DataFrame
        DataFrame produced by calculate_net_smelter_return.
    title : str, optional
        Figure title.
    figsize : Tuple[float, float], default (13, 5)
        Figure size in inches.

    Returns
    -------
    Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]
        Matplotlib figure and axes pair (waterfall/bar ax, distribution ax).
    """
    if not isinstance(nsr_results, pd.DataFrame):
        raise TypeError(
            f"nsr_results must be a pandas DataFrame, got {type(nsr_results)}"
        )
    if "nsr" not in nsr_results.columns or "nsr_gross" not in nsr_results.columns:
        raise ValueError(
            "nsr_results must contain 'nsr' and 'nsr_gross' columns produced by calculate_net_smelter_return"
        )

    commodities = nsr_results.attrs.get("commodities", [])
    currency = nsr_results.attrs.get("currency", "$")
    mean_nsr = float(nsr_results["nsr"].mean())
    p50_nsr = float(nsr_results["nsr"].median())
    mean_gross = float(nsr_results["nsr_gross"].mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: Revenue contributions by commodity and net NSR
    comm_cols = [
        f"nsr_{c.lower()}"
        for c in commodities
        if f"nsr_{c.lower()}" in nsr_results.columns
    ]
    bar_labels = [
        c.upper() for c in commodities if f"nsr_{c.lower()}" in nsr_results.columns
    ]
    bar_vals = [float(nsr_results[col].mean()) for col in comm_cols]

    # Add Gross NSR and Net NSR bars
    bar_labels.extend(["Gross NSR", "Net NSR"])
    bar_vals.extend([mean_gross, mean_nsr])

    colors = ["#1976d2", "#ffb300", "#7cb342", "#8e24aa"][: len(comm_cols)] + [
        "#546e7a",
        "#2e7d32",
    ]

    bars = ax1.bar(
        bar_labels, bar_vals, color=colors, edgecolor="black", linewidth=0.8, alpha=0.9
    )
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(
            f"{currency}{h:.2f}/t",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax1.set_ylabel(f"Average Value ({currency}/t)", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Average Revenue Breakdown by Metal & Net NSR", fontsize=11, fontweight="bold"
    )
    ax1.grid(True, linestyle=":", alpha=0.5, axis="y")

    # Panel 2: Block Model NSR Distribution
    nsr_vals = nsr_results["nsr"].values
    ax2.hist(
        nsr_vals,
        bins=25,
        color="#1976d2",
        edgecolor="black",
        alpha=0.7,
        density=True,
        label="Block Frequency",
    )
    ax2.axvline(
        mean_nsr,
        color="#d32f2f",
        linestyle="--",
        linewidth=2.0,
        label=f"Mean NSR: {currency}{mean_nsr:.2f}/t",
    )
    ax2.axvline(
        p50_nsr,
        color="#2e7d32",
        linestyle="-.",
        linewidth=2.0,
        label=f"Median NSR: {currency}{p50_nsr:.2f}/t",
    )

    ax2.set_xlabel(f"Net Smelter Return ({currency}/t)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax2.set_title(
        f"Block Model NSR Distribution ({currency}/t)", fontsize=11, fontweight="bold"
    )
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", framealpha=0.95, fontsize=9)

    sup_title = (
        title
        or "Polymetallic Net Smelter Return (NSR) Valuation (CIM §7.2 / SME Ch. 6.1)"
    )
    fig.suptitle(sup_title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    return fig, (ax1, ax2)
