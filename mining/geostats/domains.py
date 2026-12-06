from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple
import numpy as np


def _resolve_domain_parameter(param: Any, domain: Any, default: Any = None) -> Any:
    """Resolves a parameter that may be a mapping per domain or a global scalar/sequence."""
    if isinstance(param, Mapping):
        if domain in param:
            return param[domain]
        return default if default is not None else param
    return param


def _validate_domain_pairing(
    sample_domains: Optional[Sequence[Any]],
    grid_domains: Optional[Sequence[Any]],
    n_samples: int,
    n_grid: int,
    sample_name: str = "samples_xy",
    grid_name: str = "grid_points",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Validates that sample and grid domain arrays are paired and match sample/grid lengths."""
    if (sample_domains is None) != (grid_domains is None):
        raise ValueError(
            "Both sample_domains and grid_domains must be provided together."
        )
    if sample_domains is not None and grid_domains is not None:
        s_dom = np.asarray(sample_domains)
        g_dom = np.asarray(grid_domains)
        if len(s_dom) != n_samples:
            raise ValueError(
                f"sample_domains length ({len(s_dom)}) must match {sample_name} ({n_samples})."
            )
        if len(g_dom) != n_grid:
            raise ValueError(
                f"grid_domains length ({len(g_dom)}) must match {grid_name} ({n_grid})."
            )
        return s_dom, g_dom
    return None, None
