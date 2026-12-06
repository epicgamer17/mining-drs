from __future__ import annotations

import numpy as np


def round_significant_figures(value: float, sig_figs: int) -> float:
    """Rounds a numeric value to a specified number of significant figures.

    Parameters
    ----------
    value : float
        The number to round.
    sig_figs : int
        Number of significant figures (must be >= 1).

    Returns
    -------
    float
        The rounded value.
    """
    if value == 0.0 or np.isnan(value) or np.isinf(value):
        return 0.0
    return float(round(value, -int(np.floor(np.log10(abs(value)))) + (sig_figs - 1)))
