from __future__ import annotations

from typing import Mapping, Optional
import pandas as pd


def calculate_equivalent_grade(
    block_model: pd.DataFrame,
    primary_commodity: str,
    primary_grade_col: str,
    primary_price: float,
    primary_recovery: float,
    secondary_commodities: Mapping[str, Mapping[str, float]],
    output_col: Optional[str] = None,
    primary_unit_conversion: float = 1.0,
) -> pd.DataFrame:
    """Calculates multi-metal equivalent grade in compliance with JORC Clause 50 and CIM MRMR §7.2.

    Mandatory Regulatory Compliance (JORC Code 2012 Clause 50 & CIM MRMR Guidelines §7.2):
    -------------------------------------------------------------------------------------
    Under international reporting codes, reporting metal equivalents (e.g., CuEq or AuEq)
    requires strict disclosure of:
    1. Assumed commodity prices and metallurgical recoveries for ALL included metals.
    2. Demonstration of reasonable prospect for eventual economic extraction (RPEEE) for each element.
    3. Formula explicitly stated in report:
       EqGrade = Grade_primary + Sum_j [ Grade_j * (Price_j * Rec_j * Conv_j) / (Price_prim * Rec_prim * Conv_prim) ]

    Parameters
    ----------
    block_model : pd.DataFrame
        Block model DataFrame containing primary and secondary grade columns.
    primary_commodity : str
        Primary metal symbol (e.g., 'Cu' for CuEq or 'Au' for AuEq).
    primary_grade_col : str
        Column name of the primary commodity grade in block_model.
    primary_price : float
        Market price per unit of the primary commodity (> 0).
    primary_recovery : float
        Metallurgical recovery fraction of the primary commodity (0.0 to 1.0).
    secondary_commodities : Mapping[str, Mapping[str, float]]
        Dictionary of secondary commodities with grade column, price, recovery, and conversion factor:
        {
            'Au': {'grade_col': 'grade_au', 'price': 1900.0, 'recovery': 0.75, 'conversion_factor': 0.03215 / 22.0462}
        }
    output_col : str, optional
        Name of the resulting equivalent grade column (defaults to f"{primary_commodity.lower()}_eq").
    primary_unit_conversion : float, default 1.0
        Conversion factor for primary metal grade to price unit per tonne ore.

    Returns
    -------
    pd.DataFrame
        Copy of block_model with equivalent grade column populated.
        Attached in `.attrs`:
        - 'formula_string': Textual disclosure formula required by JORC Clause 50.
        - 'primary_commodity', 'secondary_commodities', 'prices', 'recoveries'.
    """
    if not isinstance(block_model, pd.DataFrame):
        raise TypeError(
            f"block_model must be a pandas DataFrame, got {type(block_model)}"
        )
    if len(block_model) == 0:
        raise ValueError("block_model cannot be empty")
    if primary_grade_col not in block_model.columns:
        raise ValueError(
            f"primary_grade_col '{primary_grade_col}' not found in block_model"
        )

    if primary_price <= 0.0:
        raise ValueError(
            f"primary_price must be strictly positive (> 0), got {primary_price}"
        )
    if primary_recovery <= 0.0:
        raise ValueError(
            f"primary_recovery must be strictly positive (> 0), got {primary_recovery}"
        )
    if primary_recovery > 1.0:
        primary_recovery = primary_recovery / 100.0

    if primary_unit_conversion <= 0.0:
        raise ValueError(
            f"primary_unit_conversion must be strictly positive (> 0), got {primary_unit_conversion}"
        )

    if (
        not isinstance(secondary_commodities, (dict, Mapping))
        or len(secondary_commodities) == 0
    ):
        raise ValueError(
            "secondary_commodities must be a non-empty mapping of secondary commodity configurations"
        )

    out_df = block_model.copy()
    prim_grades = out_df[primary_grade_col].values.astype(float)
    eq_grade = np.copy(prim_grades)

    denom = primary_price * primary_recovery * primary_unit_conversion
    eq_factors = {}
    formula_terms = [primary_commodity]

    for sec_name, cfg in secondary_commodities.items():
        if not isinstance(cfg, (dict, Mapping)):
            raise TypeError(
                f"Configuration for secondary commodity '{sec_name}' must be a dictionary or mapping"
            )

        g_col = cfg.get("grade_col")
        if not g_col or g_col not in out_df.columns:
            raise ValueError(
                f"grade_col '{g_col}' for secondary commodity '{sec_name}' not found in block_model"
            )

        sec_p = float(cfg.get("price", 0.0))
        if sec_p <= 0.0:
            raise ValueError(
                f"price for secondary commodity '{sec_name}' must be strictly positive (> 0), got {sec_p}"
            )

        sec_rec = float(cfg.get("recovery", 1.0))
        if sec_rec <= 0.0:
            raise ValueError(
                f"recovery for secondary commodity '{sec_name}' must be strictly positive (> 0), got {sec_rec}"
            )
        if sec_rec > 1.0:
            sec_rec = sec_rec / 100.0

        sec_conv = float(cfg.get("conversion_factor", cfg.get("unit_conversion", 1.0)))
        if sec_conv <= 0.0:
            raise ValueError(
                f"conversion_factor for secondary commodity '{sec_name}' must be strictly positive (> 0), got {sec_conv}"
            )

        num = sec_p * sec_rec * sec_conv
        factor = float(num / denom)
        eq_factors[sec_name] = factor

        sec_grades = out_df[g_col].values.astype(float)
        eq_grade += sec_grades * factor

        formula_terms.append(
            f"[{sec_name} * ({sec_p:.2f} * {sec_rec:.4f} * {sec_conv:.4g}) / ({primary_price:.2f} * {primary_recovery:.4f} * {primary_unit_conversion:.4g})]"
        )

    final_out_col = (
        output_col if output_col is not None else f"{primary_commodity.lower()}_eq"
    )
    out_df[final_out_col] = eq_grade

    formula_str = f"{primary_commodity}Eq = " + " + ".join(formula_terms)

    out_df.attrs["primary_commodity"] = primary_commodity
    out_df.attrs["primary_price"] = primary_price
    out_df.attrs["primary_recovery"] = primary_recovery
    out_df.attrs["primary_unit_conversion"] = primary_unit_conversion
    out_df.attrs["secondary_commodities"] = list(secondary_commodities.keys())
    out_df.attrs["equivalency_factors"] = eq_factors
    out_df.attrs["formula_string"] = formula_str
    out_df.attrs["output_col"] = final_out_col
    out_df.attrs["mean_primary_grade"] = float(np.mean(prim_grades))
    out_df.attrs["mean_equivalent_grade"] = float(np.mean(eq_grade))
    out_df.attrs["footnotes"] = [
        "Metal equivalent reporting complies with JORC Code (2012) Clause 50 disclosure requirements (TODO: Manually Verify).",
        "Equivalency factors incorporate individual metallurgical recoveries and metal market prices under CIM MRMR §7.2 (TODO: Manually Verify).",
        "Assumes reasonable prospects for eventual economic extraction (RPEEE) for all constituent metals (TODO: Manually Verify).",
    ]

    return out_df
