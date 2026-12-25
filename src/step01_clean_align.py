"""Step 1 of the 12-step outline: parse, clean, and align the Bloomberg pull.

Reads   data/raw/WBTF_VOLS_RAW.xlsx (22 sheets, newest-first, MM/DD/YYYY strings)
Writes  data/processed/panel_daily_union.csv   every date seen in any sheet, wide, with flags
        data/processed/panel_daily_cny.csv     onshore trading days only (CNY fix published)
        data/processed/vols_long.csv           date x market x tenor x quote, long format
        data/processed/qc_flags.csv            one row per (date, series, flag)
        outputs/tables/step01_*.csv            summary tables
        outputs/figures/step01_*.png           figures
        outputs/step01_data_quality_report.md  plain-text data-quality report

Rules followed here:
  * Nothing is filled. Gaps stay NaN and are flagged, not forward-filled or interpolated.
  * Nothing is converted. Vols stay in vol points (%), forward points stay in pips,
    rates stay in %. Conventions (delta type, ATM type, strangle type) are steps 2-5.
  * Suspect values are flagged in qc_flags.csv but left in the panel, so later steps
    choose what to drop and the choice is logged.

Run from the project root:  .venv\\Scripts\\python src\\step01_clean_align.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qc_rules import drop_isolated_reversals

warnings.simplefilter("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "WBTF_VOLS_RAW.xlsx"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
REPORT = ROOT / "outputs" / "step01_data_quality_report.md"

TENORS = ["1W", "1M", "2M", "3M", "6M", "9M", "1Y"]
TENOR_YEARS = {"1W": 7 / 365, "1M": 1 / 12, "2M": 2 / 12, "3M": 3 / 12,
               "6M": 6 / 12, "9M": 9 / 12, "1Y": 1.0}
QUOTES = ["ATM", "RR25", "BF25", "RR10", "BF10"]
MARKETS = ["CNY", "CNH"]

BAND_WIDEN_DATE = pd.Timestamp("2014-03-17")   # 1% -> 2% (PBoC Announcement No. 5, 2014)
REFORM_DATE = pd.Timestamp("2015-08-11")       # fix reform / devaluation
STALE_RUN = 3          # a quote unchanged for >= 3 consecutive onshore days is flagged stale
SPIKE_Z = 6.0          # robust z threshold for spike-and-revert ATM prints
NEAR_EDGE = 0.0025     # "near the weak edge": d_t = ln(U_t/S_t) below 25 bp


# ----------------------------------------------------------------------------- parse
def read_sheet(xl: pd.ExcelFile, name: str) -> tuple[pd.DataFrame, dict]:
    """Parse one sheet. Drops BDH separator rows (blank DATE, a single 0), sorts oldest-first."""
    raw = pd.read_excel(xl, sheet_name=name, dtype=str)
    info = {"sheet": name, "rows_raw": len(raw)}
    sep = raw["DATE"].isna()
    info["separator_rows_dropped"] = int(sep.sum())
    df = raw.loc[~sep].copy()
    df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y", errors="raise")
    val_cols = [c for c in df.columns if c != "DATE"]
    df[val_cols] = df[val_cols].apply(pd.to_numeric, errors="coerce")
    info["duplicate_dates"] = int(df["DATE"].duplicated().sum())
    df = df.drop_duplicates("DATE", keep="first").sort_values("DATE").set_index("DATE")
    # whole rows with no values at all carry no information
    empty = df.isna().all(axis=1)
    info["all_blank_rows"] = int(empty.sum())
    df = df.loc[~empty]
    info["rows_clean"] = len(df)
    info["first_date"] = df.index.min().date()
    info["last_date"] = df.index.max().date()
    return df, info


def load_all() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    xl = pd.ExcelFile(RAW)
    sheets, infos = {}, []
    for name in xl.sheet_names:
        df, info = read_sheet(xl, name)
        sheets[name] = df
        infos.append(info)
    return sheets, pd.DataFrame(infos)


def build_panel(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide panel on the union of all dates. Columns are prefixed by sheet where needed."""
    parts = []
    for name, df in sheets.items():
        d = df.copy()
        if name.startswith(("CNY_", "CNH_")) and name.split("_")[1] in TENORS:
            d.columns = [f"{name}_{c}" for c in d.columns]          # CNY_1M_ATM
        elif name == "CNY_FWD":
            d.columns = [f"CNY_{c}" for c in d.columns]              # CNY_FWD_1M
        elif name == "CNH_FWD":
            d.columns = [f"CNH_{c}" for c in d.columns]
        elif name == "HKD_3M":
            d.columns = [f"HKD_3M_{c}" if c in QUOTES else f"HKD_{c}" for c in d.columns]
        parts.append(d)
    panel = pd.concat(parts, axis=1, sort=True)
    panel.index.name = "date"

    # calendar flags (no filling)
    panel["weekday"] = panel.index.day_name().str[:3]
    panel["cny_open"] = panel["CNY_FIX"].notna()            # onshore trading day: a fix was published
    panel["cnh_open"] = panel["CNH_SPOT"].notna()
    panel["band_pct"] = np.where(panel.index < BAND_WIDEN_DATE, 1.0, 2.0)
    panel["post_reform"] = panel.index >= REFORM_DATE

    # derived band quantities (definitions from the project description, T2); no new data
    X, S = panel["CNY_FIX"], panel["CNY_SPOT"]
    hw = panel["band_pct"] / 100
    panel["band_U"] = X * (1 + hw)
    panel["band_L"] = X * (1 - hw)
    panel["dev_spot_fix_pct"] = (S / X - 1) * 100
    panel["d_weak_edge"] = np.log(panel["band_U"] / S)        # d_t = ln(U_t / S_t)
    panel["dev_1630_fix_pct"] = (panel["CNY_1630"] / X - 1) * 100
    panel["cnh_cny_gap_pips"] = (panel["CNH_SPOT"] - S) * 1e4
    return panel


# ----------------------------------------------------------------------------- checks
def vol_cols() -> list[str]:
    return [f"{m}_{t}_{q}" for m in MARKETS for t in TENORS for q in QUOTES]


def coverage_table(panel: pd.DataFrame) -> pd.DataFrame:
    on = panel[panel["cny_open"]]
    rows = []
    skip = {"weekday", "cny_open", "cnh_open", "band_pct", "post_reform"}
    for c in panel.columns:
        if c in skip:
            continue
        s = panel[c]
        nn = s.dropna()
        rows.append({
            "series": c,
            "first_date": nn.index.min().date() if len(nn) else None,
            "last_date": nn.index.max().date() if len(nn) else None,
            "n_obs": int(nn.size),
            "n_missing_on_cny_days": int(on[c].isna().sum()),
            "pct_missing_on_cny_days": round(100 * on[c].isna().mean(), 2),
            "n_obs_on_non_cny_days": int(panel.loc[~panel["cny_open"], c].notna().sum()),
        })
    return pd.DataFrame(rows)


def missing_by_year(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    on = panel[panel["cny_open"]]
    return (on[cols].isna().groupby(on.index.year).sum()).T


def run_lengths(s: pd.Series) -> pd.Series:
    """Length of the run of identical consecutive values each obs belongs to (NaN-skipping)."""
    x = s.dropna()
    grp = (x != x.shift()).cumsum()
    return x.groupby(grp).transform("size")


def stale_checks(panel: pd.DataFrame, flags: list) -> pd.DataFrame:
    on = panel[panel["cny_open"]]
    rows = []
    for c in vol_cols() + ["CNY_SPOT", "CNH_SPOT", "CNY_FIX"] + \
            [f"{m}_FWD_{t}" for m in MARKETS for t in TENORS]:
        x = on[c].dropna()
        if x.empty:
            continue
        unchanged = (x.diff() == 0)
        rl = run_lengths(on[c])
        stale = rl >= STALE_RUN
        for d in stale[stale].index:
            flags.append((d, c, "stale_run", x.loc[d], f"run_len={int(rl.loc[d])}"))
        by_year = unchanged.groupby(x.index.year).mean()
        rows.append({
            "series": c,
            "pct_days_unchanged": round(100 * unchanged.mean(), 2),
            "n_days_in_stale_runs": int(stale.sum()),
            "longest_run": int(rl.max()),
            "longest_run_ends": rl.idxmax().date() if rl.max() > 1 else None,
            "worst_year": int(by_year.idxmax()),
            "pct_unchanged_worst_year": round(100 * by_year.max(), 2),
        })
    return pd.DataFrame(rows)


def holiday_carry(panel: pd.DataFrame) -> pd.DataFrame:
    """On non-onshore days, are CNY vols just yesterday's numbers repeated?"""
    rows = []
    off = panel[~panel["cny_open"]]
    for m in MARKETS:
        cols = [f"{m}_{t}_{q}" for t in TENORS for q in QUOTES]
        prev = panel[cols].shift(1)
        has = off[cols].notna().any(axis=1)
        same = (off[cols] == prev.loc[off.index]).all(axis=1) & has
        rows.append({"market": m, "non_cny_days_with_quotes": int(has.sum()),
                     "identical_to_previous_row": int(same.sum())})
    return pd.DataFrame(rows)


def robust_z(dx: pd.Series, window: int = 250) -> pd.Series:
    med = dx.rolling(window, min_periods=60, center=True).median()
    mad = (dx - med).abs().rolling(window, min_periods=60, center=True).median() * 1.4826
    return (dx - med) / mad.replace(0, np.nan)


def bad_print_checks(panel: pd.DataFrame, flags: list) -> pd.DataFrame:
    on = panel[panel["cny_open"]]
    rows = []
    # robust z of daily ATM changes for every series, used to tell a bad print (one series
    # jumps alone) from a real move (neighbouring tenors and the other market move too)
    Z = {(m, t): robust_z(on[f"{m}_{t}_ATM"].dropna().diff()).reindex(on.index)
         for m in MARKETS for t in TENORS}
    for m in MARKETS:
        for t in TENORS:
            p = f"{m}_{t}_"
            atm, rr25, bf25, rr10, bf10 = (on[p + q] for q in QUOTES)
            checks = {
                "ATM<=0": atm <= 0,
                "BF25<0": bf25 < 0,
                "BF10<0": bf10 < 0,
                "BF10<BF25": bf10 < bf25,
                "RR10,RR25 opposite sign": (np.sign(rr10) * np.sign(rr25)) < 0,
                "|RR10|<|RR25| same sign": ((np.sign(rr10) == np.sign(rr25)) & (rr10.abs() < rr25.abs())
                                           & (rr25 != 0)),
                "25D put vol<=0 (smile strangle)": (atm + bf25 - rr25 / 2) <= 0,
                "10D put vol<=0 (smile strangle)": (atm + bf10 - rr10 / 2) <= 0,
            }
            # spike-and-revert in ATM: big move that undoes itself the next day
            a = atm.dropna()
            dz = robust_z(a.diff())
            spike = (dz.abs() > SPIKE_Z) & (dz.shift(-1).abs() > SPIKE_Z) & \
                    (np.sign(dz) != np.sign(dz.shift(-1)))
            checks["ATM spike-and-revert"] = spike.reindex(on.index, fill_value=False)
            i = TENORS.index(t)
            other = "CNH" if m == "CNY" else "CNY"
            peers = [Z[(m, TENORS[j])] for j in (i - 1, i + 1) if 0 <= j < len(TENORS)] + [Z[(other, t)]]
            peer_max = pd.concat(peers, axis=1).abs().max(axis=1).fillna(0)
            checks["ATM spike-and-revert, isolated (bad-print candidate)"] = (
                checks["ATM spike-and-revert"] & (peer_max < 3))
            big = dz.abs() > SPIKE_Z
            checks["ATM jump |z|>6 (any)"] = big.reindex(on.index, fill_value=False)
            # RR25 sign flips day-on-day
            r = rr25.dropna()
            flip = (np.sign(r) * np.sign(r.shift())) < 0
            checks["RR25 sign flip vs prev day"] = flip.reindex(on.index, fill_value=False)

            row = {"market": m, "tenor": t}
            for k, mask in checks.items():
                mask = mask.fillna(False).astype(bool)
                row[k] = int(mask.sum())
                for d in mask[mask].index:
                    val = atm.get(d) if "ATM" in k else rr25.get(d) if "RR" in k else bf25.get(d)
                    flags.append((d, p.rstrip("_"), k, val, ""))
            rows.append(row)
    return pd.DataFrame(rows)


def unit_checks(panel: pd.DataFrame) -> pd.DataFrame:
    on = panel[panel["cny_open"]]
    rows = []
    for c in ["CNY_1M_ATM", "CNH_1M_ATM", "CNY_1Y_ATM", "CNY_1M_RR25", "CNY_1M_BF25",
              "USD_3M", "CNY_FWD_3M", "CNH_FWD_3M", "CNY_SPOT", "CNH_SPOT", "CNY_FIX",
              "HKD_3M_ATM", "HKD_SPOT", "HKD_FWD_3M"]:
        s = on[c].dropna() if c in on else panel[c].dropna()
        rows.append({"series": c, "min": s.min(), "p01": s.quantile(.01), "median": s.median(),
                     "p99": s.quantile(.99), "max": s.max()})
    tab = pd.DataFrame(rows)

    # forward-point scale: implied CNY yield from CIP, r_cny = ((F/S)(1+r_usd T) - 1)/T
    # with F = S + pts/10000. If the scale were wrong the implied yields would be absurd.
    imp = []
    for m, spot in [("CNY", "CNY_SPOT"), ("CNH", "CNH_SPOT")]:
        for t in ["1M", "3M", "1Y"]:
            T = TENOR_YEARS[t]
            for scale in [1e4, 1e3]:
                F = on[spot] + on[f"{m}_FWD_{t}"] / scale
                r = ((F / on[spot]) * (1 + on[f"USD_{t}"] / 100 * T) - 1) / T * 100
                r = r.dropna()
                imp.append({"series": f"implied {m} yield {t} (pts/{int(scale)})", "min": r.min(),
                            "p01": r.quantile(.01), "median": r.median(), "p99": r.quantile(.99),
                            "max": r.max()})
    return pd.concat([tab, pd.DataFrame(imp)], ignore_index=True).round(4)


def band_checks(panel: pd.DataFrame, flags: list) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    on = panel[panel["cny_open"]].copy()
    hw = on["band_pct"]
    out = {}
    for spot, dev in [("CNY_SPOT", "dev_spot_fix_pct"), ("CNY_1630", "dev_1630_fix_pct")]:
        v = on[dev].abs() > hw
        out[f"{spot}: days outside band"] = int(v.sum())
        out[f"{spot}: days compared"] = int(on[dev].notna().sum())
        for d in v[v].index:
            flags.append((d, spot, "outside_band", on.loc[d, dev], f"band={hw.loc[d]}%"))
    viol = on.loc[(on["dev_spot_fix_pct"].abs() > hw) | (on["dev_1630_fix_pct"].abs() > hw),
                  ["CNY_FIX", "CNY_SPOT", "CNY_1630", "band_pct", "dev_spot_fix_pct",
                   "dev_1630_fix_pct"]]
    near = on.nsmallest(25, "d_weak_edge")[["CNY_FIX", "band_U", "CNY_SPOT", "CNY_1630",
                                            "dev_spot_fix_pct", "d_weak_edge", "band_pct"]].copy()
    near["gap_to_edge_pips"] = (near["band_U"] - near["CNY_SPOT"]) * 1e4
    # near-edge days by year (2% band only)
    two = on[on["band_pct"] == 2.0]
    ne = two["d_weak_edge"] < NEAR_EDGE
    out["near_edge_by_year"] = ne.groupby(two.index.year).sum().astype(int).to_dict()
    out["near_edge_total"] = int(ne.sum())
    out["min_d_by_year_bp"] = (two["d_weak_edge"].groupby(two.index.year).min() * 1e4).round(1).to_dict()
    return viol, near, out


def gap_checks(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    both = panel[panel["cny_open"] & panel["cnh_open"]]
    g = both["cnh_cny_gap_pips"].dropna()
    by_year = g.groupby(g.index.year).agg(["count", "mean", "std", "min", "max"]).round(1)
    by_year["mean_abs"] = g.abs().groupby(g.index.year).mean().round(1)
    ext = pd.concat([g.nlargest(10), g.nsmallest(10)]).to_frame("cnh_minus_cny_pips")
    ext["CNY_SPOT"] = both.loc[ext.index, "CNY_SPOT"]
    ext["CNH_SPOT"] = both.loc[ext.index, "CNH_SPOT"]
    return by_year, ext.sort_index()


def extra_checks(panel: pd.DataFrame) -> dict:
    """Checks that feed decisions in later steps: which spot, which vol source, fix surprise."""
    on = panel[panel["cny_open"]]
    out = {}
    d = (on["CNY_SPOT"] - on["CNY_1630"]) * 1e4
    out["CNY_SPOT minus CNY_1630, mean |pips| by year"] = d.abs().groupby(d.index.year).mean().round(1).to_dict()
    out["CNY_SPOT equal to CNY_1630, share of days"] = round(float((d == 0).mean()), 3)
    dl = np.log(on["CNY_SPOT"] / on["band_L"])
    out["min distance to strong edge by year, bp"] = (dl.groupby(dl.index.year).min() * 1e4).round(0).to_dict()
    out["mean spot-vs-fix deviation by year, %"] = on["dev_spot_fix_pct"].groupby(on.index.year).mean().round(2).to_dict()
    s = (on["CNY_FIX"] - on["FIX_SURVEY"]) * 1e4
    out["fix minus survey, mean pips by year"] = s.groupby(s.index.year).mean().dropna().round(0).to_dict()
    # do CNY vols move on onshore holidays? (if so, the source is not purely onshore prints)
    hol = ~panel["cny_open"]
    for t in ["1M", "3M"]:
        dc, dh = panel[f"CNY_{t}_ATM"].diff(), panel[f"CNH_{t}_ATM"].diff()
        out[f"{t} ATM mean |daily change| CNY, holidays vs onshore days"] = (
            round(float(dc[hol].abs().mean()), 4), round(float(dc[~hol].abs().mean()), 4))
        out[f"{t} ATM corr(dCNY, dCNH), holidays vs onshore days"] = (
            round(float(dc[hol].corr(dh[hol])), 2), round(float(dc[~hol].corr(dh[~hol])), 2))
    for m in MARKETS:
        r = on[f"{m}_1M_RR25"]
        flip = (np.sign(r) * np.sign(r.shift())) < 0
        out[f"{m} 1M RR25 sign flips: n, share with |RR25|<0.15"] = (
            int(flip.sum()), round(float((r[flip].abs() < 0.15).mean()), 2))
    return out


# ----------------------------------------------------------------------------- figures
def figures(panel: pd.DataFrame, miss_year: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    on = panel[panel["cny_open"]]

    # 1. missing share heatmap (onshore days), grouped series
    groups = {}
    for m in MARKETS:
        for q in QUOTES:
            groups[f"{m} {q} (7 tenors)"] = [f"{m}_{t}_{q}" for t in TENORS]
    for c in ["CNY_SPOT", "CNH_SPOT", "CNY_1630", "CNY_REF1600", "CFETS_IDX", "CFETS_TRK",
              "FIX_SURVEY"]:
        groups[c] = [c]
    groups["CNY_FWD (7)"] = [f"CNY_FWD_{t}" for t in TENORS]
    groups["CNH_FWD (7)"] = [f"CNH_FWD_{t}" for t in TENORS]
    groups["USD_RATES (7)"] = [f"USD_{t}" for t in TENORS]
    for c in ["DXY", "BBDXY", "VIX", "CVIX"]:
        groups[c] = [c]
    days = on.groupby(on.index.year).size()
    mat = pd.DataFrame({k: on[v].isna().groupby(on.index.year).sum().sum(axis=1)
                        / (days * len(v)) * 100 for k, v in groups.items()}).T
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(mat.values, aspect="auto", cmap="Reds", vmin=0, vmax=100)
    ax.set_xticks(range(mat.shape[1]), mat.columns)
    ax.set_yticks(range(mat.shape[0]), mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 60 else "black")
    ax.set_title("Missing share (%) on onshore trading days, by year")
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "step01_missing_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. spot, fix, and band edges
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(on.index, on["CNY_FIX"], lw=0.8, color="#1f2a44", label="Fix X")
    ax[0].plot(on.index, on["CNY_SPOT"], lw=0.8, color="#d1495b", label="CNY spot S")
    ax[0].fill_between(on.index, on["band_L"], on["band_U"], color="#9db4c0", alpha=0.35,
                       label="Band [L, U]")
    ax[0].set_ylabel("CNY per USD")
    ax[0].legend(loc="upper left", frameon=False)
    ax[0].set_title("USD/CNY spot inside the fix band")
    ax[1].plot(on.index, on["d_weak_edge"] * 100, lw=0.7, color="#1f2a44")
    ax[1].axhline(NEAR_EDGE * 100, color="#d1495b", lw=0.8, ls="--",
                  label=f"near edge (d < {NEAR_EDGE*1e4:.0f} bp)")
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_ylabel("d = ln(U/S), %")
    ax[1].legend(loc="upper right", frameon=False)
    for a in ax:
        a.axvline(REFORM_DATE, color="grey", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(FIG / "step01_spot_fix_band.png", dpi=150)
    plt.close(fig)

    # 3. CNH-CNY spot gap
    both = panel[panel["cny_open"] & panel["cnh_open"]]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(both.index, both["cnh_cny_gap_pips"], lw=0.6, color="#1f2a44")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("CNH - CNY, pips")
    ax.set_title("Offshore minus onshore spot (positive = CNH weaker)")
    fig.tight_layout()
    fig.savefig(FIG / "step01_cnh_cny_gap.png", dpi=150)
    plt.close(fig)

    # 4. 1M ATM and RR25, CNY vs CNH
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for m, col in [("CNY", "#d1495b"), ("CNH", "#1f2a44")]:
        ax[0].plot(on.index, on[f"{m}_1M_ATM"], lw=0.6, color=col, label=m)
        ax[1].plot(on.index, on[f"{m}_1M_RR25"], lw=0.6, color=col, label=m)
    ax[0].set_ylabel("1M ATM vol, %")
    ax[1].set_ylabel("1M 25D RR, vol pts")
    ax[1].axhline(0, color="black", lw=0.6)
    ax[0].legend(frameon=False)
    ax[0].set_title("Onshore vs offshore 1M smile level and skew (raw quotes)")
    fig.tight_layout()
    fig.savefig(FIG / "step01_atm_rr_1m_cny_cnh.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def md_table(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main() -> None:
    for p in (PROC, TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    sheets, sheet_info = load_all()
    panel = build_panel(sheets)
    flags: list = []

    cov = coverage_table(panel)
    miss_year = missing_by_year(panel, [c for c in panel.columns
                                        if c not in {"weekday", "cny_open", "cnh_open",
                                                     "band_pct", "post_reform"}])
    stale = stale_checks(panel, flags)
    carry = holiday_carry(panel)
    bad = bad_print_checks(panel, flags)
    units = unit_checks(panel)
    viol, near, band = band_checks(panel, flags)
    gap_year, gap_ext = gap_checks(panel)
    extra = extra_checks(panel)

    # calendar summary
    cal = {
        "union dates": len(panel),
        "onshore (CNY fix) days": int(panel["cny_open"].sum()),
        "CNH spot days": int(panel["cnh_open"].sum()),
        "CNH-only days (onshore holiday)": int((panel["cnh_open"] & ~panel["cny_open"]).sum()),
        "CNY-only days (offshore closed)": int((~panel["cnh_open"] & panel["cny_open"]).sum()),
        "weekend dates in union": int(panel.index.day_of_week.isin([5, 6]).sum()),
    }
    common_start = {}
    for m in MARKETS:
        for q in QUOTES:
            cols = [f"{m}_{t}_{q}" for t in TENORS]
            common_start[f"{m} {q}"] = panel[cols].dropna().index.min().date()

    # ---- save data
    panel.to_csv(PROC / "panel_daily_union.csv", float_format="%.6g")
    panel[panel["cny_open"]].to_csv(PROC / "panel_daily_cny.csv", float_format="%.6g")
    long = []
    for m in MARKETS:
        for t in TENORS:
            d = panel[[f"{m}_{t}_{q}" for q in QUOTES]].copy()
            d.columns = QUOTES
            d = d.dropna(how="all")
            d.insert(0, "tenor", t)
            d.insert(0, "market", m)
            long.append(d)
    pd.concat(long).reset_index().to_csv(PROC / "vols_long.csv", index=False, float_format="%.6g")
    fl = pd.DataFrame(flags, columns=["date", "series", "flag", "value", "detail"]).sort_values(["date", "series"])
    fl.to_csv(PROC / "qc_flags.csv", index=False)

    # rule 2 from src/qc_rules.py: drop isolated one-day reversals, log each drop.
    # Later steps read the *_clean files; the unclean files are kept for audit.
    clean, drops = drop_isolated_reversals(panel, panel["cny_open"] | panel["cnh_open"])
    clean.to_csv(PROC / "panel_daily_union_clean.csv", float_format="%.6g")
    clean[clean["cny_open"]].to_csv(PROC / "panel_daily_cny_clean.csv", float_format="%.6g")
    drops.to_csv(TAB / "qc_drops.csv", index=False)

    # ---- save tables
    sheet_info.to_csv(TAB / "step01_sheet_parse_log.csv", index=False)
    cov.to_csv(TAB / "step01_coverage.csv", index=False)
    miss_year.to_csv(TAB / "step01_missing_by_year.csv")
    stale.to_csv(TAB / "step01_stale_quotes.csv", index=False)
    carry.to_csv(TAB / "step01_holiday_carry.csv", index=False)
    bad.to_csv(TAB / "step01_bad_print_counts.csv", index=False)
    units.to_csv(TAB / "step01_unit_checks.csv", index=False)
    viol.to_csv(TAB / "step01_band_violations.csv")
    near.to_csv(TAB / "step01_closest_to_weak_edge.csv")
    gap_year.to_csv(TAB / "step01_cnh_cny_gap_by_year.csv")
    gap_ext.to_csv(TAB / "step01_cnh_cny_gap_extremes.csv")
    flag_summary = fl.groupby("flag").agg(n=("date", "size"), first=("date", "min"),
                                          last=("date", "max"))
    flag_summary.to_csv(TAB / "step01_flag_summary.csv")
    figures(panel, miss_year)

    # ---- report
    vc = cov.set_index("series")
    key = ["CNY_SPOT", "CNH_SPOT", "CNY_FIX", "CNY_1630", "CNY_REF1600", "CFETS_IDX",
           "CFETS_TRK", "FIX_SURVEY", "CNY_FWD_3M", "CNH_FWD_3M", "USD_3M", "DXY", "VIX",
           "CVIX", "CNY_1M_ATM", "CNY_1M_RR10", "CNH_1M_ATM", "HKD_3M_ATM"]
    stale_view = stale.set_index("series").loc[
        [f"{m}_{t}_{q}" for m in MARKETS for t in ["1W", "1M", "3M", "1Y"] for q in QUOTES]]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Step 1 data-quality report (auto-generated by src/step01_clean_align.py)\n\n")
        f.write(f"Source: `{RAW.relative_to(ROOT)}`. Every number below is recomputed on each run.\n\n")
        f.write("## Parse log\n\n" + md_table(sheet_info, index=False) + "\n\n")
        f.write("## Calendar\n\n" + "\n".join(f"- {k}: {v}" for k, v in cal.items()) + "\n\n")
        f.write("First date on which all 7 tenors are present:\n\n"
                + "\n".join(f"- {k}: {v}" for k, v in common_start.items()) + "\n\n")
        f.write("## Coverage (key series)\n\n" + md_table(vc.loc[key]) + "\n\n")
        f.write("## Holiday rows: are vols carried forward?\n\n" + md_table(carry, index=False) + "\n\n")
        f.write("## Stale quotes (onshore days)\n\n" + md_table(stale_view) + "\n\n")
        f.write("## Bad-print counts (onshore days)\n\n" + md_table(bad, index=False) + "\n\n")
        f.write("## Units\n\n" + md_table(units, index=False) + "\n\n")
        f.write("## Band rule\n\n" + "\n".join(f"- {k}: {v}" for k, v in band.items()) + "\n\n")
        f.write("## Other checks\n\n" + "\n".join(f"- {k}: {v}" for k, v in extra.items()) + "\n\n")
        f.write("Violations:\n\n" + (md_table(viol.round(4)) if len(viol) else "none") + "\n\n")
        f.write("25 closest days to the weak edge:\n\n" + md_table(near.round(5)) + "\n\n")
        f.write("## CNH minus CNY spot gap (pips)\n\n" + md_table(gap_year) + "\n\n")
        f.write("Extremes:\n\n" + md_table(gap_ext.round(4)) + "\n\n")
        f.write("## All flags\n\n" + md_table(flag_summary) + "\n")
        f.write("\n## Values dropped by the isolated-reversal rule (src/qc_rules.py)\n\n"
                + (md_table(drops, index=False) if len(drops) else "none") + "\n")
    print(f"panel {panel.shape}, onshore days {cal['onshore (CNY fix) days']}, flags {len(fl)}")
    print(f"report -> {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
