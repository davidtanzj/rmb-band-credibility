"""Step 4 of the 12-step outline: turn ATM / RR / BF quotes into five vol points and strikes.

For every day, market, and tenor (1M, 2M, 3M, 6M, 9M, 1Y; 1W is out by decision), and for
both butterfly readings:
  * smile strangle:  sigma_25C/P = ATM + BF25 +/- RR25/2 (and the same at 10D)
  * market strangle: BF is the broker market strangle; it is first converted to its
                     smile-strangle equivalent (fx_conventions.market_strangle_to_smile_bf)
then each pillar vol is turned into a strike with the market's delta convention, and a
Garman-Kohlhagen forward call value is stored at each strike.

Conventions come from fx_conventions.DEFAULTS (default reading) and ROBUSTNESS (the other
reading). No smile is fitted here; that is Step 5.

Reads   data/processed/panel_daily_union_clean.csv, data/processed/forwards_yields.csv
Writes  data/processed/step04_pillars.csv
        outputs/tables/step04_*.csv, outputs/figures/step04_*.png,
        outputs/step04_quotes_to_strikes_report.md
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from fx_conventions import DEFAULTS, pillar_points
from qc_rules import HEADLINE_TENORS, SMILE_TENORS

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily_union_clean.csv"
FWD = ROOT / "data" / "processed" / "forwards_yields.csv"
OUT = ROOT / "data" / "processed" / "step04_pillars.csv"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
REPORT = ROOT / "outputs" / "step04_quotes_to_strikes_report.md"
HEADLINE_START = pd.Timestamp("2015-08-11")
ROBUST_START = pd.Timestamp("2014-03-17")
PILLARS = ["10P", "25P", "ATM", "25C", "10C"]
QUOTES = ["ATM", "RR25", "BF25", "RR10", "BF10"]


def tasks() -> list[dict]:
    panel = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    fy = pd.read_csv(FWD, parse_dates=["date"])
    fy = fy[fy["tenor"].isin(SMILE_TENORS)]
    out = []
    for r in fy.itertuples():
        m = r.market
        q = {x: panel.at[r.date, f"{m}_{r.tenor}_{x}"] for x in QUOTES}
        base = {"date": r.date, "market": m, "tenor": r.tenor, "F": r.fwd, "T": r.days / 365,
                "r_f_cc": r.r_f_cc, "r_d_cc": r.r_d_cc, **q}
        if any(pd.isna(v) for v in [r.fwd, r.r_f_cc, *q.values()]):
            out.append({**base, "skip": "missing input"})
            continue
        for reading in ("smile", "market"):
            out.append({**base, "reading": reading,
                        "is_default": reading == DEFAULTS[m]["butterfly"]})
    return out


def solve(t: dict) -> dict:
    if "skip" in t:
        return {**t, "conv": False, "conv25": False}
    m = t["market"]
    df_f = np.exp(-t["r_f_cc"] / 100 * t["T"])
    res = pillar_points(t["F"], t["T"], df_f, t["ATM"], t["RR25"], t["BF25"], t["RR10"], t["BF10"],
                        kind=DEFAULTS[m]["delta"], atm_kind=DEFAULTS[m]["atm"],
                        butterfly=t["reading"])
    return {**t, "df_f": df_f, "df_d": np.exp(-t["r_d_cc"] / 100 * t["T"]), **res}


def md(df) -> str:
    d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in d.values]
    return "\n".join(lines)


def analyse(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res["skip"] = res.get("skip", pd.Series(index=res.index, dtype=object))
    solved = res[res["skip"].isna()].copy()
    K = solved[[f"K_{p}" for p in PILLARS]].to_numpy(dtype=float)
    solved["ordered"] = solved["conv"].astype(bool) & (np.diff(K, axis=1) > 0).all(axis=1)
    K3 = solved[["K_25P", "K_ATM", "K_25C"]].to_numpy(dtype=float)
    solved["ordered25"] = solved["conv25"].astype(bool) & (np.diff(K3, axis=1) > 0).all(axis=1)
    solved["sample"] = np.where(solved["date"] >= HEADLINE_START, "headline",
                                np.where(solved["date"] >= ROBUST_START, "robust_only", "pre_band"))

    # 1. convergence and ordering (conv: all five pillars; conv25: ATM and 25D pillars)
    conv = solved.groupby(["market", "tenor", "reading"]).agg(
        cases=("conv", "size"), converged=("conv", "mean"), ordered=("ordered", "mean"),
        converged25=("conv25", "mean"), ordered25=("ordered25", "mean")).round(4)
    hl = solved[solved["sample"] == "headline"]
    conv_hl = hl.groupby(["market", "tenor", "reading"]).agg(
        cases=("conv", "size"), fail_all5=("ordered", lambda x: int((~x).sum())),
        fail_25d=("ordered25", lambda x: int((~x).sum())))
    skipped = res[res["skip"].notna()].groupby(["market", "tenor"]).size().rename("days_missing_input")
    fails = solved[~solved["ordered"]][["date", "market", "tenor", "reading", "ATM", "RR25", "BF25",
                                        "RR10", "BF10", "conv", "conv25"]]

    # 2. reading comparison: smile BF implied by the market reading minus the quoted BF
    mk = solved[(solved["reading"] == "market") & solved["conv"].astype(bool)].copy()
    mk["d25"] = mk["bf25_smile"] - mk["BF25"]
    mk["d10"] = mk["bf10_smile"] - mk["BF10"]
    head = mk[mk["sample"] == "headline"]
    comp = head.groupby(["market", "tenor"]).agg(
        median_d25=("d25", "median"), p95_d25=("d25", lambda x: x.quantile(.95)), max_d25=("d25", "max"),
        median_d10=("d10", "median"), p95_d10=("d10", lambda x: x.quantile(.95)), max_d10=("d10", "max")).round(4)
    # how the gap scales with RR^2 (theory: roughly proportional)
    sc = []
    for (m, t), g in head.groupby(["market", "tenor"]):
        x = (g["RR25"] ** 2).to_numpy()
        y = g["d25"].to_numpy()
        b = float(np.dot(x, y) / np.dot(x, x))
        sc.append({"market": m, "tenor": t, "slope_d25_on_RR25sq": round(b, 4),
                   "r2": round(1 - np.sum((y - b * x) ** 2) / np.sum((y - y.mean()) ** 2), 3)})
    scale = pd.DataFrame(sc)

    # 3. pillar vol and strike differences between readings (headline, 1M and 3M)
    piv = solved[solved["conv"].astype(bool) & (solved["sample"] == "headline")].set_index(
        ["date", "market", "tenor", "reading"])
    dv = []
    for p in ["10P", "25P", "25C", "10C"]:
        v = (piv[f"vol_{p}"].xs("market", level="reading") - piv[f"vol_{p}"].xs("smile", level="reading"))
        k = (piv[f"K_{p}"].xs("market", level="reading") - piv[f"K_{p}"].xs("smile", level="reading")) * 1e4
        g = pd.DataFrame({"v": v, "k": k}).dropna().groupby(level=["market", "tenor"])
        s = g.agg(median_vol_diff=("v", "median"), max_vol_diff=("v", "max"),
                  median_strike_diff_pips=("k", "median"), max_abs_strike_diff_pips=("k", lambda x: x.abs().max()))
        s["pillar"] = p
        dv.append(s.reset_index())
    diffs = pd.concat(dv).round(3)
    diffs = diffs[diffs["tenor"].isin(HEADLINE_TENORS)]

    # 4. default panel summary: median pillar vols by year, 1M and 3M
    dflt = solved[solved["is_default"].astype(bool) & solved["conv"].astype(bool)]
    yr = dflt[dflt["tenor"].isin(HEADLINE_TENORS)].groupby(
        ["market", "tenor", dflt["date"].dt.year])[[f"vol_{p}" for p in PILLARS]].median().round(2)

    for n, t in [("convergence", conv), ("convergence_headline", conv_hl), ("missing_inputs", skipped), ("failures", fails),
                 ("bf_reading_gap", comp), ("bf_gap_vs_rr2", scale), ("reading_pillar_diffs", diffs),
                 ("default_pillar_vols_by_year", yr)]:
        t.to_csv(TAB / f"step04_{n}.csv")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i, t in enumerate(["1M", "3M"]):
        for m, col in [("CNY", "#d1495b"), ("CNH", "#1f2a44")]:
            g = mk[(mk["market"] == m) & (mk["tenor"] == t)].set_index("date")
            ax[i].plot(g.index, g["d25"], lw=0.6, color=col, label=m)
        ax[i].set_ylabel(f"{t}: smile BF - quoted BF\n(vol pts, 25D)")
    ax[0].legend(frameon=False)
    ax[0].set_title("How much the 25D butterfly grows when read as a market strangle")
    fig.tight_layout()
    fig.savefig(FIG / "step04_bf_reading_gap.png", dpi=150)
    plt.close(fig)

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Step 4: quotes to strikes (auto-generated by src/step04_quotes_to_strikes.py)\n\n")
        f.write(f"Defaults: {DEFAULTS}\n\n")
        for name, t in [("Convergence and strike order (conv: all five pillars; conv25: ATM and 25D only)", conv),
                        ("Headline sample (from 2015-08-11): failed or unordered cases", conv_hl),
                        ("Days with a missing input (not solved)", skipped.to_frame()),
                        ("Unordered or failed cases", fails if len(fails) else pd.DataFrame({"none": []})),
                        ("Market-strangle reading: smile BF minus quoted BF (vol pts, headline sample)", comp),
                        ("Gap versus RR25 squared (no-intercept fit, headline)", scale),
                        ("Pillar differences, market minus smile reading (headline, 1M and 3M)", diffs),
                        ("Default reading: median pillar vols by year, 1M and 3M", yr)]:
            f.write(f"## {name}\n\n{md(t)}\n\n")


def main() -> None:
    ts = tasks()
    with mp.Pool(max(1, mp.cpu_count() - 4)) as pool:
        rows = pool.map(solve, ts, chunksize=200)
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False, float_format="%.8g")
    analyse(res)
    print(f"cases {len(res)} -> {OUT.relative_to(ROOT)}; report {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
