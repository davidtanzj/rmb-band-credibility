"""Step 3 of the 12-step outline: test the delta conventions on the data.

The convention cannot be read off delta-indexed quotes alone (every convention turns the
same five quotes into a valid set of strikes), so this script asks two practical questions:
  1. Does each convention give a sensible, ordered set of strikes (10P < 25P < ATM < 25C < 10C)?
  2. How far do the strikes move between conventions, at 1M and 3M, overall and on days
     when spot is near the weak band edge?
Quotes are read as a smile strangle here (CFETS's own reading, checked on its published
curve). The market-strangle calibration and full surface are Step 4.

Reads   data/processed/panel_daily_union_clean.csv, data/processed/forwards_yields.csv
Writes  data/processed/step03_pillar_strikes.csv
        outputs/tables/step03_*.csv, outputs/figures/step03_*.png,
        outputs/step03_conventions_report.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fx_conventions import DEFAULTS, KINDS, delta, pillar_strikes
from qc_rules import HEADLINE_TENORS

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily_union_clean.csv"
FWD = ROOT / "data" / "processed" / "forwards_yields.csv"
OUT = ROOT / "data" / "processed" / "step03_pillar_strikes.csv"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
REPORT = ROOT / "outputs" / "step03_conventions_report.md"
HEADLINE_START = pd.Timestamp("2015-08-11")
NEAR_EDGE = 0.0025
PILLARS = ["10P", "25P", "ATM", "25C", "10C"]
BASE = {m: d["delta"] for m, d in DEFAULTS.items()}   # project defaults (fx_conventions.py)


def build() -> pd.DataFrame:
    panel = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    fy = pd.read_csv(FWD, parse_dates=["date"])
    fy = fy[(fy["tenor"].isin(HEADLINE_TENORS)) & (fy["date"] >= HEADLINE_START)]
    rows = []
    for _, r in fy.iterrows():
        m, t, d = r["market"], r["tenor"], r["date"]
        q = [panel.at[d, f"{m}_{t}_{x}"] for x in ["ATM", "RR25", "BF25", "RR10", "BF10"]]
        if any(pd.isna(x) for x in q) or pd.isna(r["fwd"]) or pd.isna(r["r_f_cc"]):
            continue
        T = r["days"] / 365
        df_f = np.exp(-r["r_f_cc"] / 100 * T)
        for kind in KINDS:
            ks, vols = pillar_strikes(r["fwd"], T, df_f, *q, kind=kind)
            rows.append({"date": d, "market": m, "tenor": t, "kind": kind, "F": r["fwd"],
                         "T": T, "df_f": df_f, **{f"K_{p}": ks[p] for p in PILLARS},
                         **{f"vol_{p}": vols[p] for p in PILLARS}})
    return pd.DataFrame(rows)


def main() -> None:
    res = build()
    res.to_csv(OUT, index=False, float_format="%.7g")
    panel = pd.read_csv(PANEL, index_col=0, parse_dates=True)

    # 1. ordering / existence
    K = res[[f"K_{p}" for p in PILLARS]].to_numpy()
    res["all_exist"] = ~np.isnan(K).any(axis=1)
    res["ordered"] = res["all_exist"] & (np.diff(K, axis=1) > 0).all(axis=1)
    order = res.groupby(["market", "tenor", "kind"]).agg(
        days=("ordered", "size"), strikes_exist=("all_exist", "mean"), ordered=("ordered", "mean")).round(4)

    # 2. strike shifts versus spot unadjusted (pips), per pillar
    piv = res.set_index(["date", "market", "tenor", "kind"])[[f"K_{p}" for p in PILLARS]]
    base = piv.xs("spot", level="kind")
    shifts = []
    for kind in KINDS:
        if kind == "spot":
            continue
        dif = (piv.xs(kind, level="kind") - base) * 1e4
        for p in PILLARS:
            g = dif[f"K_{p}"].groupby(level=["market", "tenor"])
            s = g.agg(lambda x: x.abs().median()).rename("median_abs_pips").to_frame()
            s["p95_abs_pips"] = g.agg(lambda x: x.abs().quantile(.95))
            s["max_abs_pips"] = g.agg(lambda x: x.abs().max())
            s["pillar"], s["vs_spot"] = p, kind
            shifts.append(s.reset_index())
    shifts = pd.concat(shifts).round(2)
    # in units of the forward-to-25C distance, to judge materiality
    width = ((base["K_25C"] - res[res["kind"] == "spot"].set_index(["date", "market", "tenor"])["F"]) * 1e4)
    width_tab = width.groupby(level=["market", "tenor"]).median().round(1).rename("median F-to-25C pips")

    # 3. near-edge days: where is the band edge U on the smile under each convention?
    cny = res[res["market"] == "CNY"].copy()
    cny["U"] = cny["date"].map(panel["CNY_FIX"] * 1.02)
    cny["S1630"] = cny["date"].map(panel["CNY_1630"])
    cny["d"] = np.log(cny["U"] / cny["S1630"])
    near = cny[cny["d"] < NEAR_EDGE].copy()
    # call delta of a strike at U, using the 25D-call vol as a first-pass vol for the edge
    near["delta_at_U"] = [float(delta(r.U, r.F, r.T, r.vol_25C, r.df_f, True, r.kind))
                          for r in near.itertuples()]
    near["U_minus_K25C_pips"] = (near["U"] - near["K_25C"]) * 1e4
    near["U_minus_K10C_pips"] = (near["U"] - near["K_10C"]) * 1e4
    ne = near.groupby(["tenor", "kind"]).agg(
        n_days=("date", "size"), median_delta_at_U=("delta_at_U", "median"),
        min_delta_at_U=("delta_at_U", "min"), max_delta_at_U=("delta_at_U", "max"),
        median_U_minus_K25C=("U_minus_K25C_pips", "median"),
        median_U_minus_K10C=("U_minus_K10C_pips", "median")).round(4)
    # how much the edge delta moves between conventions on the same day
    dpiv = near.pivot_table(index=["date", "tenor"], columns="kind", values="delta_at_U")
    spread = (dpiv.max(axis=1) - dpiv.min(axis=1)).groupby(level="tenor").agg(["median", "max"]).round(5)
    spread.columns = ["median_range_delta_at_U", "max_range_delta_at_U"]

    # all-days version: delta of U under CFETS convention (spot, unadjusted)
    cs = cny[cny["kind"] == "spot"].copy()
    cs["delta_at_U"] = [float(delta(r.U, r.F, r.T, r.vol_25C, r.df_f, True, "spot"))
                        for r in cs.itertuples()]
    du = cs.groupby([cs["tenor"], cs["date"].dt.year])["delta_at_U"].median().unstack(0).round(3)

    for name, tab in [("ordering", order), ("strike_shifts_vs_spot", shifts),
                      ("forward_to_25C_width", width_tab), ("near_edge_by_convention", ne),
                      ("near_edge_delta_range", spread), ("edge_delta_by_year_cfets", du)]:
        tab.to_csv(TAB / f"step03_{name}.csv")

    # figure: delta of the weak edge over time, 1M and 3M, CFETS convention
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for t, col in [("1M", "#d1495b"), ("3M", "#1f2a44")]:
        x = cs[cs["tenor"] == t].set_index("date")["delta_at_U"]
        ax.plot(x.index, x, lw=0.6, color=col, label=t)
    ax.axhline(0.25, color="grey", lw=0.6, ls="--")
    ax.axhline(0.10, color="grey", lw=0.6, ls=":")
    ax.set_ylabel("call delta of a strike at U")
    ax.set_title("Where the weak band edge sits on the onshore smile (CFETS spot delta; 25D and 10D marked)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "step03_edge_delta.png", dpi=150)
    plt.close(fig)

    def md(df):
        d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
        d = d.rename(columns=str)
        lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
        lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in d.values]
        return "\n".join(lines)

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Step 3: delta conventions (auto-generated by src/step03_delta_conventions.py)\n\n")
        f.write("Headline sample from 2015-08-11, tenors 1M and 3M, quotes read as smile strangle.\n\n")
        for name, tab in [("Strike existence and ordering", order),
                          ("Median forward-to-25D-call distance (pips)", width_tab.to_frame()),
                          ("Strike shifts versus spot unadjusted delta (pips)",
                           shifts[shifts["pillar"].isin(["25P", "ATM", "25C", "10C"])]),
                          ("Near-edge days (d < 25 bp): the weak edge on the smile", ne),
                          ("Near-edge days: same-day range of the edge's delta across conventions", spread),
                          ("Median call delta of the weak edge by year (CFETS convention)", du)]:
            f.write(f"## {name}\n\n{md(tab)}\n\n")
    print(f"rows {len(res)}; near-edge rows {len(near)}; report {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
