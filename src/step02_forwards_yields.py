"""Step 2 of the 12-step outline: outright forwards and CIP-implied CNY and CNH yields.

Reads   data/processed/panel_daily_union_clean.csv   (step01, after the qc_rules drops)
Writes  data/processed/forwards_yields.csv     long: date x market x tenor
        outputs/tables/step02_*.csv
        outputs/figures/step02_*.png
        outputs/step02_forwards_report.md

Conventions (see the methods log for the reasons):
  * Outright forward  F = S + points / 10,000   (points are pips, checked in step 1).
  * Spot: CNY uses CNY_1630 (the logged decision); CNH uses CNH_SPOT. The implied yield
    depends on F/S = 1 + pts/(1e4 S), so the choice of spot barely moves it; the CNY_SPOT
    version is kept as a robustness column.
  * Dates: trade date t -> spot date t+2 business days -> maturity = spot date + tenor,
    rolled following for 1W and modified-following for month tenors. Business days for CNY are the onshore days in the data
    (cny_open); for dates past the data, and for CNH, weekdays only. Days d = maturity - spot date.
  * Day counts: USD money-market rate ACT/360, CNY and CNH ACT/365.
  * Compounding: simple (money-market) for tenors up to 1Y, so CIP reads
        F/S = (1 + r_dom * d/365) / (1 + r_usd * d/360)
    giving the simple implied yield r_dom = ((F/S)(1 + r_usd d/360) - 1) * 365/d.
    Continuous rates for Garman-Kohlhagen on a common ACT/365 clock:
        r_f = ln(1 + r_usd d/360) / tau,  r_d = r_f + ln(F/S) / tau,  tau = d/365.
  * Nothing is filled. Rows with missing spot, points, or USD rate stay NaN.

Run from the project root:  .venv\\Scripts\\python src\\step02_forwards_yields.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily_union_clean.csv"   # after qc_rules drops
OUT = ROOT / "data" / "processed" / "forwards_yields.csv"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
REPORT = ROOT / "outputs" / "step02_forwards_report.md"

TENORS = ["1W", "1M", "2M", "3M", "6M", "9M", "1Y"]
TENOR_OFFSET = {"1W": pd.DateOffset(weeks=1), "1M": pd.DateOffset(months=1),
                "2M": pd.DateOffset(months=2), "3M": pd.DateOffset(months=3),
                "6M": pd.DateOffset(months=6), "9M": pd.DateOffset(months=9),
                "1Y": pd.DateOffset(years=1)}
HEADLINE_START = pd.Timestamp("2015-08-11")
ROBUST_START = pd.Timestamp("2014-03-17")
SPOT_LAG = 2
JUMP_BP = 150      # flag a day-on-day implied-yield move above 150 bp (1M and longer)


# ----------------------------------------------------------------------------- calendars
class BizCal:
    """Business days from the data where we have them, weekdays beyond."""

    def __init__(self, open_days: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp):
        self.start, self.end = start, end
        self.open = set(open_days)

    def is_bd(self, d: pd.Timestamp) -> bool:
        if d.day_of_week >= 5:
            return False
        if self.start <= d <= self.end:
            return d in self.open
        return True

    def add_bd(self, d: pd.Timestamp, n: int) -> pd.Timestamp:
        while n > 0:
            d += pd.Timedelta(days=1)
            if self.is_bd(d):
                n -= 1
        return d

    def mod_following(self, d: pd.Timestamp) -> pd.Timestamp:
        x = d
        while not self.is_bd(x):
            x += pd.Timedelta(days=1)
        if x.month != d.month:              # rolled into next month: go back instead
            x = d
            while not self.is_bd(x):
                x -= pd.Timedelta(days=1)
        return x


def schedule(trade_dates: pd.DatetimeIndex, cal: BizCal) -> pd.DataFrame:
    rows = []
    for t in trade_dates:
        sd = cal.add_bd(t, SPOT_LAG)
        for ten in TENORS:
            raw = sd + TENOR_OFFSET[ten]
            # week tenors roll following; month tenors roll modified following
            mat = cal.add_bd(raw - pd.Timedelta(days=1), 1) if ten.endswith("W") else cal.mod_following(raw)
            rows.append((t, ten, sd, mat, (mat - sd).days))
    return pd.DataFrame(rows, columns=["date", "tenor", "spot_date", "maturity", "days"])


# ----------------------------------------------------------------------------- build
def build(panel: pd.DataFrame) -> pd.DataFrame:
    weekdays = panel.index[panel.index.day_of_week < 5]
    cal_cny = BizCal(panel.index[panel["cny_open"]], panel.index.min(), panel.index.max())
    cal_wd = BizCal(weekdays, pd.Timestamp("2100-01-01"), pd.Timestamp("2100-01-01"))  # weekdays only

    out = []
    for mkt, days_mask, cal, spot_col in [("CNY", panel["cny_open"], cal_cny, "CNY_1630"),
                                          ("CNH", panel["cnh_open"], cal_wd, "CNH_SPOT")]:
        dates = panel.index[days_mask]
        sch = schedule(dates, cal)
        p = panel.loc[dates]
        for ten in TENORS:
            s = sch[sch["tenor"] == ten].set_index("date")
            df = pd.DataFrame(index=dates)
            df["market"], df["tenor"] = mkt, ten
            df["spot_date"], df["maturity"], df["days"] = s["spot_date"], s["maturity"], s["days"]
            df["spot"] = p[spot_col]
            df["points"] = p[f"{mkt}_FWD_{ten}"]
            df["fwd"] = df["spot"] + df["points"] / 1e4
            df["r_usd"] = p[f"USD_{ten}"]
            d = df["days"]
            ratio = df["fwd"] / df["spot"]
            df["r_impl_simple"] = (ratio * (1 + df["r_usd"] / 100 * d / 360) - 1) * 365 / d * 100
            tau = d / 365
            df["r_f_cc"] = np.log(1 + df["r_usd"] / 100 * d / 360) / tau * 100
            df["r_d_cc"] = df["r_f_cc"] + np.log(ratio) / tau * 100
            df["fwd_premium_ann_pct"] = np.log(ratio) / tau * 100      # = r_d_cc - r_f_cc
            if mkt == "CNY":   # robustness: same points on CNY_SPOT
                r2 = (p["CNY_SPOT"] + df["points"] / 1e4) / p["CNY_SPOT"]
                df["r_impl_simple_spotalt"] = (r2 * (1 + df["r_usd"] / 100 * d / 360) - 1) * 365 / d * 100
            df["sample_headline"] = df.index >= HEADLINE_START
            df["sample_robust"] = df.index >= ROBUST_START
            out.append(df)
    res = pd.concat(out)
    res.index.name = "date"
    return res.reset_index()


# ----------------------------------------------------------------------------- checks
def wide(res: pd.DataFrame, col: str) -> pd.DataFrame:
    return res.pivot_table(index="date", columns=["market", "tenor"], values=col)


def checks(res: pd.DataFrame, panel: pd.DataFrame) -> dict:
    out = {}
    r = wide(res, "r_impl_simple")
    both = r.dropna(subset=[("CNY", "3M"), ("CNH", "3M")])
    head = both[both.index >= HEADLINE_START]

    # 1. level summary by year, headline tenors
    lv = []
    for m in ["CNY", "CNH"]:
        for t in ["1M", "3M", "1Y"]:
            s = r[(m, t)].dropna()
            g = s.groupby(s.index.year)
            lv.append(pd.DataFrame({"market": m, "tenor": t, "mean": g.mean(), "min": g.min(),
                                    "max": g.max()}))
    out["levels"] = pd.concat(lv).round(2).rename_axis("year").reset_index()

    # 2. CNY - CNH basis
    bas = pd.DataFrame({t: both[("CNY", t)] - both[("CNH", t)] for t in ["1W", "1M", "3M", "1Y"]})
    out["basis_by_year"] = bas.groupby(bas.index.year.astype(int)).agg(["mean", "std", "min", "max"]).round(2)
    out["basis_extremes_3M"] = pd.concat([bas["3M"].nsmallest(8), bas["3M"].nlargest(8)]).round(2)
    out["basis_headline_3M"] = bas.loc[bas.index >= HEADLINE_START, "3M"].describe().round(2)

    # 3. spikes: top CNH 1M and 1W implied yields, and CNY lows
    sp = []
    for (m, t), fn in [(("CNH", "1M"), "nlargest"), (("CNH", "1W"), "nlargest"),
                       (("CNY", "1M"), "nlargest"), (("CNY", "1M"), "nsmallest")]:
        s = getattr(r[(m, t)].dropna(), fn)(8)
        sp.append(pd.DataFrame({"series": f"{m} {t}", "kind": fn[1:], "value": s.round(2)}))
    out["spikes"] = pd.concat(sp)
    ev = {}
    for lbl, a, b in [("Jan 2016 squeeze", "2016-01-04", "2016-01-20"),
                      ("Jan 2017 squeeze", "2016-12-28", "2017-01-12"),
                      ("Mar 2020 USD squeeze", "2020-03-16", "2020-03-31")]:
        w = r.loc[a:b]
        ev[lbl] = {f"{m} {t} max": round(float(w[(m, t)].max()), 2) for m in ["CNY", "CNH"]
                   for t in ["1W", "1M", "3M", "1Y"]} | \
                  {f"{m} {t} min": round(float(w[(m, t)].min()), 2) for m in ["CNY", "CNH"]
                   for t in ["1M"]}
    out["episodes"] = pd.DataFrame(ev)

    # 4. term structure: slope 1Y - 1M and inversions
    ts = []
    for m in ["CNY", "CNH"]:
        s = (r[(m, "1Y")] - r[(m, "1M")]).dropna()
        hs = s[s.index >= HEADLINE_START]
        # monotone check across 1M..1Y
        cols = [(m, t) for t in ["1M", "2M", "3M", "6M", "9M", "1Y"]]
        x = r[cols].dropna()
        x = x[x.index >= HEADLINE_START]
        mono_up = (x.diff(axis=1).iloc[:, 1:] >= 0).all(axis=1).mean()
        mono_dn = (x.diff(axis=1).iloc[:, 1:] <= 0).all(axis=1).mean()
        ts.append({"market": m, "slope_1Y_1M_mean_pp": round(hs.mean(), 2),
                   "share_days_inverted (1Y<1M)": round((hs < 0).mean(), 3),
                   "share_monotone_up": round(mono_up, 3), "share_monotone_down": round(mono_dn, 3),
                   "share_humped_or_kinked": round(1 - mono_up - mono_dn, 3)})
    out["term_structure"] = pd.DataFrame(ts)
    slope = pd.DataFrame({m: r[(m, "1Y")] - r[(m, "1M")] for m in ["CNY", "CNH"]})
    out["slope_by_year"] = slope.groupby(slope.index.year.astype(int)).mean().round(2)

    # 5. day-on-day jumps (bad-print or genuine stress)
    fl = []
    for m in ["CNY", "CNH"]:
        for t in TENORS[1:]:
            s = r[(m, t)].dropna()
            d = s.diff() * 100
            j = d.abs() > JUMP_BP
            rev = j & (d.shift(-1).abs() > JUMP_BP) & (np.sign(d) != np.sign(d.shift(-1)))
            for dt in j[j].index:
                fl.append({"date": dt.date(), "series": f"{m} {t}", "change_bp": round(d[dt]),
                           "level": round(s[dt], 2), "reverses_next_day": bool(rev.get(dt, False))})
    out["jumps"] = pd.DataFrame(fl)

    # 6. 1W noise: implied-yield sensitivity to one pip of forward points
    sens = []
    for t in TENORS:
        d = res.loc[(res["market"] == "CNY") & (res["tenor"] == t), "days"].median()
        sens.append({"tenor": t, "median_days": d,
                     "bp per 1 pip of points (S=7)": round(1e-4 / 7 * 365 / d * 1e4, 2)})
    out["pip_sensitivity"] = pd.DataFrame(sens)

    # 7. spot choice robustness (CNY)
    c = res[res["market"] == "CNY"]
    dd = (c["r_impl_simple"] - c["r_impl_simple_spotalt"]).abs() * 100
    out["spot_choice_bp"] = dd.groupby(c["tenor"]).agg(["mean", "max"]).round(2).reindex(TENORS)

    # 8. day-count sensitivity: actual days vs crude tenor fractions, 1W
    w = res[(res["market"] == "CNY") & (res["tenor"] == "1W")]
    out["days_1W"] = w["days"].value_counts().sort_index()

    # 9. missingness
    miss = res.groupby(["market", "tenor"]).agg(
        n=("r_impl_simple", "size"), n_missing=("r_impl_simple", lambda s: int(s.isna().sum())))
    out["missing"] = miss
    return out


# ----------------------------------------------------------------------------- figures
def figures(res: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    r = wide(res, "r_impl_simple")
    usd = wide(res, "r_usd")

    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for i, t in enumerate(["1M", "3M", "1Y"]):
        ax[i].plot(r.index, r[("CNH", t)], lw=0.6, color="#1f2a44", label="CNH implied")
        ax[i].plot(r.index, r[("CNY", t)], lw=0.6, color="#d1495b", label="CNY implied")
        ax[i].plot(usd.index, usd[("CNY", t)], lw=0.8, color="#8a8a8a", ls="--", label="USD rate")
        ax[i].set_ylabel(f"{t}, % p.a.")
        ax[i].axvline(HEADLINE_START, color="grey", lw=0.6, ls=":")
    ax[0].legend(frameon=False, ncol=3, loc="upper left")
    ax[0].set_title("CIP-implied CNY and CNH yields (simple, ACT/365)")
    ax[0].set_ylim(-2, 20)
    fig.tight_layout()
    fig.savefig(FIG / "step02_implied_yields.png", dpi=150)
    plt.close(fig)

    both = r.dropna(subset=[("CNY", "3M"), ("CNH", "3M")])
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for t, col in [("1M", "#9db4c0"), ("3M", "#1f2a44")]:
        ax.plot(both.index, both[("CNY", t)] - both[("CNH", t)], lw=0.6, color=col, label=t)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-12, 4)
    ax.set_ylabel("CNY - CNH, pp")
    ax.legend(frameon=False)
    ax.set_title("Onshore minus offshore implied yield (negative = offshore funding dearer)")
    fig.tight_layout()
    fig.savefig(FIG / "step02_cny_cnh_basis.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x = [1 / 52, 1 / 12, 2 / 12, 3 / 12, 6 / 12, 9 / 12, 1]
    dates = ["2016-01-11", "2017-01-05", "2020-03-26", "2024-07-02", "2026-11-25"]
    for a, m in zip(axs, ["CNY", "CNH"]):
        for d in dates:
            ts = pd.Timestamp(d)
            if ts in r.index:
                a.plot(x, [r.loc[ts, (m, t)] for t in TENORS], marker="o", ms=3, lw=1, label=d)
        a.set_xticks(x, TENORS)
        a.set_title(f"{m} implied curve on selected days")
    axs[0].set_ylabel("% p.a.")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "step02_term_structure_snapshots.png", dpi=150)
    plt.close(fig)


def md(df) -> str:
    d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [" ".join(str(x) for x in c).strip() for c in d.columns]
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row.values) + " |")
    return "\n".join(lines)


def main() -> None:
    panel = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    res = build(panel)
    res.to_csv(OUT, index=False, float_format="%.6g")
    c = checks(res, panel)
    figures(res)
    for k, v in c.items():
        (v if isinstance(v, pd.DataFrame) else v.to_frame()).to_csv(TAB / f"step02_{k}.csv")
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Step 2: forwards and implied yields (auto-generated by src/step02_forwards_yields.py)\n\n")
        for k, v in c.items():
            f.write(f"## {k}\n\n{md(v if isinstance(v, pd.DataFrame) else v.to_frame())}\n\n")
    print(f"rows {len(res)} -> {OUT.relative_to(ROOT)}; report {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
