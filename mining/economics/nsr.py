from __future__ import annotations

from typing import Mapping, Optional
import pandas as pd


def calculate_net_smelter_return(
    block_model: pd.DataFrame,
    commodities_config: Mapping[str, Mapping[str, float]],
    royalty_pct: float = 0.0,
    offsite_costs_per_tonne: float = 0.0,
    currency: str = "$",
) -> pd.DataFrame:
    """Calculates block-by-block Net Smelter Return (NSR in $/t) for polymetallic deposits.

    In accordance with CIM MRMR Best Practice Guidelines (§7.2) (TODO: Manually Verify) and SME Mining
    Engineering Handbook (Ch. 6.1; Rossi & Deutsch 2014) (TODO: Manually Verify), in multi-element
    deposits (e.g., Cu-Au-Ag, Pb-Zn-Ag), economic cut-off evaluation cannot be conducted on a single
    metal grade. The Net Smelter Return (NSR, $/t) represents the net revenue realized at the mine gate
    after accounting for:
    - Base metal market price.
    - Concentrator / metallurgical recovery.
    - Smelter payable metal percentage.
    - Smelter Treatment Charges (TCs) and Refining Charges (RCs).
    - Penalty deductions for deleterious elements.
    - Concentrate freight, moisture, and offsite realization charges.
    - Gross and net smelter royalties (NSR royalties).

    Formula per Commodity i:
    ------------------------
    Revenue_i ($/t) = Grade_i * Unit_Conversion_i * Recovery_i * Payable_i * (Price_i - RC_i) - TC_i - Penalties_i
    Gross_NSR ($/t) = Sum_i Revenue_i
    NSR ($/t) = max(0, Gross_NSR - offsite_costs) * (1 - Royalty / 100)

    Parameters
    ----------
    block_model : pd.DataFrame
        Block model DataFrame containing estimated grade columns for all commodities.
    commodities_config : Mapping[str, Mapping[str, float]]
        Nested dictionary configuring each commodity:
        {
            'Cu': {
                'grade_col': 'grade_cu', 'price': 3.80, 'unit_conversion': 22.0462,  # $/lb from %
                'recovery': 0.88, 'payability': 0.95, 'refining_charge': 0.08, 'treatment_charge_per_metal_unit': 0.05
            },
            'Au': {
                'grade_col': 'grade_au', 'price': 1900.0, 'unit_conversion': 0.0321507,  # $/oz from g/t
                'recovery': 0.75, 'payability': 0.90, 'refining_charge': 5.0, 'treatment_charge_per_metal_unit': 0.0
            }
        }
    royalty_pct : float, default 0.0
        Overall Net Smelter Return royalty percentage (e.g., 2.0 for 2% NSR royalty).
    offsite_costs_per_tonne : float, default 0.0
        General off-site transportation, insurance, and representation charges per tonne ore.
    currency : str, default "$"
        Currency symbol for output column labeling.

    Returns
    -------
    pd.DataFrame
        Copy of block_model with added columns:
        - 'nsr_gross' : Gross realized revenue before royalties ($/t).
        - 'nsr' : Final Net Smelter Return ($/t) used for economic cut-off application.
        - Individual revenue contribution columns per commodity ('nsr_cu', 'nsr_au', etc.).
    """
    if not isinstance(block_model, pd.DataFrame):
        raise TypeError(
            f"block_model must be a pandas DataFrame, got {type(block_model)}"
        )
    if len(block_model) == 0:
        raise ValueError("block_model cannot be empty")
    if (
        not isinstance(commodities_config, (dict, Mapping))
        or len(commodities_config) == 0
    ):
        raise ValueError(
            "commodities_config must be a non-empty mapping of commodity configurations"
        )

    if not (0.0 <= royalty_pct < 100.0):
        raise ValueError(
            f"royalty_pct must be between 0.0 and 100.0, got {royalty_pct}"
        )
    if offsite_costs_per_tonne < 0.0:
        raise ValueError(
            f"offsite_costs_per_tonne must be non-negative (>= 0), got {offsite_costs_per_tonne}"
        )

    out_df = block_model.copy()
    gross_nsr = np.zeros(len(out_df), dtype=float)
    contributions = {}

    for comm_name, cfg in commodities_config.items():
        if not isinstance(cfg, (dict, Mapping)):
            raise TypeError(
                f"Configuration for commodity '{comm_name}' must be a dictionary or mapping"
            )

        grade_col = cfg.get("grade_col")
        if not grade_col or grade_col not in out_df.columns:
            raise ValueError(
                f"grade_col '{grade_col}' for commodity '{comm_name}' not found in block_model"
            )

        price = float(cfg.get("price", 0.0))
        if price <= 0.0:
            raise ValueError(
                f"price for commodity '{comm_name}' must be strictly positive (> 0), got {price}"
            )

        recovery = float(cfg.get("recovery", 1.0))
        if recovery <= 0.0:
            raise ValueError(
                f"recovery for commodity '{comm_name}' must be strictly positive (> 0), got {recovery}"
            )
        if recovery > 1.0:
            recovery = recovery / 100.0

        payability = float(cfg.get("payability", 1.0))
        if payability <= 0.0:
            raise ValueError(
                f"payability for commodity '{comm_name}' must be strictly positive (> 0), got {payability}"
            )
        if payability > 1.0:
            payability = payability / 100.0

        unit_conv = float(cfg.get("unit_conversion", 1.0))
        if unit_conv <= 0.0:
            raise ValueError(
                f"unit_conversion for commodity '{comm_name}' must be strictly positive (> 0), got {unit_conv}"
            )

        rc = float(cfg.get("refining_charge", 0.0))
        if rc < 0.0:
            raise ValueError(
                f"refining_charge for commodity '{comm_name}' must be non-negative (>= 0), got {rc}"
            )

        tc = float(
            cfg.get("treatment_charge_per_metal_unit", cfg.get("treatment_charge", 0.0))
        )
        if tc < 0.0:
            raise ValueError(
                f"treatment_charge for commodity '{comm_name}' must be non-negative (>= 0), got {tc}"
            )

        penalties = float(cfg.get("penalties_per_tonne", 0.0))
        if penalties < 0.0:
            raise ValueError(
                f"penalties_per_tonne for commodity '{comm_name}' must be non-negative (>= 0), got {penalties}"
            )

        # Vectorized revenue per tonne ore for this commodity
        grades = out_df[grade_col].values.astype(float)
        net_price = max(0.0, price - rc)
        payable_factor = recovery * payability
        metal_units_per_t = grades * unit_conv
        payable_metal = metal_units_per_t * payable_factor

        comm_gross = payable_metal * net_price - tc * payable_metal - penalties
        comm_gross = np.maximum(0.0, comm_gross)

        comm_col = f"nsr_{comm_name.lower()}"
        out_df[comm_col] = comm_gross
        gross_nsr += comm_gross
        contributions[comm_name] = float(np.mean(comm_gross))

    out_df["nsr_gross"] = gross_nsr
    royalty_factor = 1.0 - (royalty_pct / 100.0)
    net_nsr = np.maximum(0.0, (gross_nsr - offsite_costs_per_tonne) * royalty_factor)
    out_df["nsr"] = net_nsr

    mean_gross = float(np.mean(gross_nsr))
    mean_net = float(np.mean(net_nsr))

    denom_gross = max(1e-6, mean_gross)
    shares = {c: float((val / denom_gross) * 100.0) for c, val in contributions.items()}

    out_df.attrs["commodities"] = list(commodities_config.keys())
    out_df.attrs["royalty_pct"] = royalty_pct
    out_df.attrs["offsite_costs_per_tonne"] = offsite_costs_per_tonne
    out_df.attrs["currency"] = currency
    out_df.attrs["mean_gross_nsr"] = mean_gross
    out_df.attrs["mean_nsr"] = mean_net
    out_df.attrs["commodity_contributions"] = contributions
    out_df.attrs["commodity_percentage_shares"] = shares
    out_df.attrs["footnotes"] = [
        "Net Smelter Return (NSR) calculated under CIM MRMR Best Practice Guidelines (§7.2) for polymetallic deposits (TODO: Manually Verify).",
        "Smelter deductions include Treatment Charges (TC), Refining Charges (RC), and payable metal factors (SME Handbook Ch. 6.1) (TODO: Manually Verify).",
        "Royalty deductions applied on mine-gate realized net revenue (Rossi & Deutsch 2014) (TODO: Manually Verify).",
    ]

    return out_df
