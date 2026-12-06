"""Mining economics, cut-off grade calculations, and economic optimization."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd


def calculate_cut_off_grade(
    processing_cost: float,
    ga_cost: float,
    commodity_price: float,
    metallurgical_recovery: float,
    payable_metal_factor: float,
    mining_cost: Optional[float] = None,
    sustaining_capital: float = 0.0,
    selling_cost: float = 0.0,
    royalty_pct: float = 0.0,
    metal_conversion_factor: float = 1.0,
    mining_dilution_pct: float = 0.0,
    dilution_grade: float = 0.0,
) -> float:
    """Calculates engineering and regulatory compliant cut-off grades.

    In accordance with CIM MRMR Best Practice Guidelines (§7.2.2 & Table 7-1),
    Kenneth Lane (1988), and Taylor (1972) (TODO: Manually Verify):
    - Breakeven Cut-Off Grade: Covers total costs (mining + processing + G&A + realization).
      Used to delineate the ultimate economic pit limit / stope envelope.
    - Marginal / Internal Cut-Off Grade: Covers processing + G&A + realization (mining cost
      is treated as sunk because rock must be excavated anyway to access deeper ore).
    - Mineral Reserve Cut-Off Grade: Must include sustaining capital (tailings expansions,
      equipment replacement, ongoing development) directly associated with extraction and milling.
    - In-Situ Equivalent Cut-Off: Adjusted for planned mining dilution prior to processing.

    Parameters
    ----------
    processing_cost : float
        Processing / milling operating cost per tonne of ore ($/t ore). Required.
    ga_cost : float
        General & Administrative (G&A) overhead cost per tonne of ore ($/t ore). Required.
    commodity_price : float
        Base commodity price per unit metal ($/lb, $/oz, $/t). Required.
    metallurgical_recovery : float
        Plant metallurgical recovery percentage (0 < recovery <= 100.0) or fraction
        (0 < recovery <= 1.0). Required.
    payable_metal_factor : float
        Smelter / refiner payable metal fraction (e.g., 0.95 for 95%) or percentage (95.0).
        Required without default because off-take terms vary significantly across metals
        (e.g., copper concentrate ~95%, zinc concentrate ~85%, gold doré ~99.5%).
    mining_cost : float, optional
        Ore mining cost per tonne of rock ($/t rock).
        If provided: calculates Breakeven Cut-Off Grade.
        If None: calculates Marginal / Internal Cut-Off Grade.
    sustaining_capital : float, default 0.0
        Sustaining capital cost per tonne of ore ($/t ore). Under CIM MRMR Table 7-1 (TODO: Manually Verify),
        mandatory for Mineral Reserve cut-off grades; excluded from Mineral Resources.
    selling_cost : float, default 0.0
        Smelter refining charges, treatment deductions (TC/RCs), freight, and realization
        deduction per unit metal ($/unit metal).
    royalty_pct : float, default 0.0
        Net Smelter Return (NSR) or gross revenue royalty percentage (e.g., 2.0 for 2%).
    metal_conversion_factor : float, default 1.0
        Multiplier converting grade unit into pricing unit:
        - Copper (% Cu grade to $/lb price): 1% Cu = 22.0462 lbs Cu per metric tonne -> 22.0462
        - Gold (g/t Au grade to $/oz price): 1 g/t = 1/31.1035 oz/t -> 0.0321507
        - Base metals in $/tonne metal with % grade: 1% = 0.01 tonnes metal -> 0.01
    mining_dilution_pct : float, default 0.0
        Anticipated mining dilution percentage (e.g., 10.0 for 10% dilution).
        If > 0, returns the in-situ equivalent cut-off grade required to achieve
        the economic mill-feed cut-off grade after dilution.
    dilution_grade : float, default 0.0
        Average grade of diluting wall-rock / backfill material.

    Returns
    -------
    float
        Economic cut-off grade in the corresponding grade unit.
    """
    if processing_cost < 0 or ga_cost < 0:
        raise ValueError("Operating costs (processing, G&A) cannot be negative.")
    if commodity_price <= 0:
        raise ValueError("Commodity price must be strictly positive.")
    if sustaining_capital < 0:
        raise ValueError("Sustaining capital cannot be negative.")
    if selling_cost < 0:
        raise ValueError("Selling / realization cost cannot be negative.")
    if royalty_pct < 0 or royalty_pct >= 100.0:
        raise ValueError(f"Royalty percentage must be in [0, 100)%, got {royalty_pct}")
    if metal_conversion_factor <= 0:
        raise ValueError("metal_conversion_factor must be strictly positive.")
    if mining_dilution_pct < 0:
        raise ValueError("mining_dilution_pct cannot be negative.")
    if dilution_grade < 0:
        raise ValueError("dilution_grade cannot be negative.")

    # Normalize payable metal factor
    pay_factor = (
        payable_metal_factor / 100.0
        if payable_metal_factor > 1.0
        else payable_metal_factor
    )
    if pay_factor <= 0.0 or pay_factor > 1.0:
        raise ValueError(
            f"payable_metal_factor must be in (0, 100]% or (0, 1.0], got {payable_metal_factor}"
        )

    # Normalize metallurgical recovery
    rec = (
        metallurgical_recovery / 100.0
        if metallurgical_recovery > 1.0
        else metallurgical_recovery
    )
    if rec <= 0.0 or rec > 1.0:
        raise ValueError(
            f"Metallurgical recovery must be in (0, 100]%, got {metallurgical_recovery}"
        )

    # Net realized revenue per unit metal after payability, selling/refining costs, and royalties
    royalty_factor = max(0.0, 1.0 - (royalty_pct / 100.0))
    payable_price = commodity_price * pay_factor
    net_price = (payable_price - selling_cost) * royalty_factor
    if net_price <= 0:
        raise ValueError(
            f"Net price ({net_price:.4f}) is non-positive after payability, selling deductions, and royalties."
        )

    revenue_per_grade_unit = net_price * rec * metal_conversion_factor

    total_cost = processing_cost + ga_cost + sustaining_capital
    if mining_cost is not None:
        if mining_cost < 0:
            raise ValueError("Mining cost cannot be negative.")
        total_cost += mining_cost

    mill_feed_cog = total_cost / revenue_per_grade_unit

    if mining_dilution_pct > 0.0:
        d = (
            mining_dilution_pct / 100.0
            if mining_dilution_pct > 1.0
            else mining_dilution_pct
        )
        if d >= 1.0:
            raise ValueError("mining_dilution_pct cannot be 100% or greater.")
        in_situ_cog = max(0.0, (mill_feed_cog - d * dilution_grade) / (1.0 - d))
        return float(in_situ_cog)

    return float(mill_feed_cog)


def cut_off_grade_breakdown(
    processing_cost: float,
    ga_cost: float,
    commodity_price: float,
    metallurgical_recovery: float,
    payable_metal_factor: float,
    mining_cost: Optional[float] = None,
    sustaining_capital: float = 0.0,
    selling_cost: float = 0.0,
    royalty_pct: float = 0.0,
    metal_conversion_factor: float = 1.0,
    mining_dilution_pct: float = 0.0,
    dilution_grade: float = 0.0,
) -> dict[str, Any]:
    """Provides a detailed engineering and regulatory breakdown of cut-off grade economics.

    In accordance with CIM MRMR Best Practice Guidelines (§7.2.2 & Table 7-1) (TODO: Manually Verify),
    distinguishes Resource RPEEE operating parameters from Reserve LOM feasibility parameters.

    Returns
    -------
    dict[str, Any]
        Financial and engineering audit dictionary:
        - 'gross_price': Base commodity price.
        - 'payable_price': Commodity price after smelter payability.
        - 'net_realized_price': Net price per unit metal after TC/RCs and royalties.
        - 'revenue_per_grade_unit': Net realized revenue per 1.0 unit of grade per tonne.
        - 'operating_cost_per_tonne': Milling + G&A (+ mining) cash operating cost.
        - 'sustaining_capital_per_tonne': Capital required to sustain Life-of-Mine production.
        - 'total_cost_per_tonne': Total cost applied to cut-off grade calculation.
        - 'mill_feed_cutoff_grade': Cut-off grade at process plant feed / ROM.
        - 'in_situ_cutoff_grade': Dilution-adjusted in-situ resource cut-off grade.
        - 'cutoff_type': Classification category description.
    """
    # Validate via calculate_cut_off_grade
    _ = calculate_cut_off_grade(
        processing_cost=processing_cost,
        ga_cost=ga_cost,
        commodity_price=commodity_price,
        metallurgical_recovery=metallurgical_recovery,
        payable_metal_factor=payable_metal_factor,
        mining_cost=mining_cost,
        sustaining_capital=sustaining_capital,
        selling_cost=selling_cost,
        royalty_pct=royalty_pct,
        metal_conversion_factor=metal_conversion_factor,
        mining_dilution_pct=mining_dilution_pct,
        dilution_grade=dilution_grade,
    )

    pay_factor = (
        payable_metal_factor / 100.0
        if payable_metal_factor > 1.0
        else payable_metal_factor
    )
    rec = (
        metallurgical_recovery / 100.0
        if metallurgical_recovery > 1.0
        else metallurgical_recovery
    )
    royalty_factor = max(0.0, 1.0 - (royalty_pct / 100.0))
    payable_price = commodity_price * pay_factor
    net_price = (payable_price - selling_cost) * royalty_factor
    revenue_per_grade_unit = net_price * rec * metal_conversion_factor

    op_cost = (
        processing_cost + ga_cost + (mining_cost if mining_cost is not None else 0.0)
    )
    total_cost = op_cost + sustaining_capital
    mill_feed_cog = total_cost / revenue_per_grade_unit

    if mining_dilution_pct > 0.0:
        d = (
            mining_dilution_pct / 100.0
            if mining_dilution_pct > 1.0
            else mining_dilution_pct
        )
        in_situ_cog = max(0.0, (mill_feed_cog - d * dilution_grade) / (1.0 - d))
    else:
        in_situ_cog = mill_feed_cog

    if mining_cost is not None:
        c_type = (
            "Breakeven Reserve (LOM)"
            if sustaining_capital > 0.0
            else "Breakeven Resource (RPEEE)"
        )
    else:
        c_type = (
            "Marginal Reserve (Internal)"
            if sustaining_capital > 0.0
            else "Marginal Resource (Internal)"
        )

    return {
        "gross_price": float(commodity_price),
        "payable_price": float(payable_price),
        "net_realized_price": float(net_price),
        "revenue_per_grade_unit": float(revenue_per_grade_unit),
        "operating_cost_per_tonne": float(op_cost),
        "sustaining_capital_per_tonne": float(sustaining_capital),
        "total_cost_per_tonne": float(total_cost),
        "mill_feed_cutoff_grade": float(mill_feed_cog),
        "in_situ_cutoff_grade": float(in_situ_cog),
        "cutoff_type": c_type,
    }
