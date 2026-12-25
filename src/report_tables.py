"""Write the report's LaTeX tables (plain booktabs, pdfLaTeX) from the step outputs, so no number is retyped.

Writes report/latex/tables/tab_*.tex (booktabs; \input by the report).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T, OUT = ROOT / "outputs/tables", ROOT / "report/latex/tables"
OUT.mkdir(parents=True, exist_ok=True)


def tex(rows, cols, align, name, header_extra=None):
    """rows: list of lists of already-formatted cell strings."""
    head = " & ".join(cols) + r" \\"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    s = (rf"\begin{{tabularx}}{{\linewidth}}{{{align}}}" "\n" r"\toprule" "\n" + (header_extra + "\n" if header_extra else "")
         + head + "\n" r"\midrule" "\n" + body + "\n" r"\bottomrule" "\n" r"\end{tabularx}" "\n")
    (OUT / f"{name}.tex").write_text(s, encoding="utf-8")


def neg(x):
    """Typographic minus for a formatted number."""
    return x.replace("-", "$-$")


def ct(c, t, d=2):
    """Coefficient with its t-statistic; bold when |t| >= 1.96."""
    cs, ts = neg(f"{c:.{d}f}"), neg(f"{t:.1f}")
    body = rf"{cs} \,{{\footnotesize({ts})}}"
    return rf"\textbf{{{body}}}" if abs(t) >= 1.96 else body


# 1. break probabilities by distance, 1M
a = pd.read_csv(T / "step07_by_distance.csv"); a = a[a.tenor == "1M"]
b = pd.read_csv(T / "step08_by_distance.csv"); b = b[b.tenor == "1M"]
bins = ["$<$25", "25-50", "50-100", "100-200", "200-300"]
rows = []
for x in bins:
    r = [x.replace("-", "--"), f"{int(a[(a.dbin == x) & (a.market == 'CNY')].n.iloc[0]):,}"]
    for col, src, sc in (("frozen", a, 1), ("moving", a, 1), ("pi", b, 100)):
        for m in ("CNY", "CNH"):
            r.append(f"{sc * src[(src.dbin == x) & (src.market == m)][col].iloc[0]:.1f}")
    rows.append(r)
tex(rows, ["Distance (bp)", "Days", "CNY", "CNH", "CNY", "CNH", "CNY", "CNH"], "lr" + "C" * 6, "tab_break_by_distance",
    r" & & \multicolumn{2}{c}{Frozen fix} & \multicolumn{2}{c}{Moving fix} & \multicolumn{2}{c}{Break weight $\pi$} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}")

# 2. signature regressions, 1M, full spec
R = pd.read_csv(T / "step09_regressions.csv"); R = R[(R.tenor == "1M") & (R.spec == "near_edge_spotgap")]
lab = {"atm": "ATM vol (vol pts)", "rr": "25D risk reversal (vol pts)", "bowley": "Quantile skew", "tzfit": "Truncated-plus-jump fit error (vol pts)"}
rows = []
for y, l in lab.items():
    r = [l]
    for v in ("d", "near"):
        for m in ("CNY", "CNH", "GAP"):
            z = R[(R.y == y) & (R.market == m) & (R["var"] == v)].iloc[0]
            r.append(ct(z.coef, z.t, 3 if y in ("bowley", "tzfit") else 2))
    rows.append(r)
tex(rows, ["Outcome", "CNY", "CNH", "Gap", "CNY", "CNH", "Gap"], r">{\raggedright\arraybackslash}p{3.3cm}" + "C" * 6, "tab_signature",
    r" & \multicolumn{3}{c}{Per 1\% of distance, $b$} & \multicolumn{3}{c}{Within 0.5\% of the edge} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}")

# 3. onshore-offshore gaps, 1M
G = pd.read_csv(T / "step10_gap_regressions.csv"); G = G[G.tenor == "1M"]
lab = {"atm": "ATM vol, CNY $-$ CNH (vol pts)", "rr": "Risk reversal, CNY $-$ CNH (vol pts)", "p": "Break probability, CNY $-$ CNH (pp)",
       "p_shape": "Shape-only break gap (pp)", "tzfit": "Fit error, CNY $-$ CNH (vol pts)", "spot": "Spot, CNH $-$ CNY (bp)"}
rows = []
for y, l in lab.items():
    z1 = G[(G.gap == y) & (G.spec == "linear") & (G["var"] == "d")].iloc[0]
    z2 = G[(G.gap == y) & (G.spec == "near_edge") & (G["var"] == "near")].iloc[0]
    d = 3 if y == "tzfit" else 2
    rows.append([l, ct(z1.coef, z1.t, d), ct(z2.coef, z2.t, d), f"{int(z1.n):,}"])
tex(rows, ["Gap", "Per 1\% of distance", "Within 0.5\% of the edge", "Days"], r">{\raggedright\arraybackslash}p{5.2cm}CCr", "tab_gaps")

# 4. robustness matrix
S = pd.read_csv(T / "step11_robustness.csv")
res = {"tzfit_gap_near": "Fit gap near edge", "spot_gap_slope": "Spot gap per 1\%", "rr_slope_CNY": "RR slope, CNY",
       "vol_near_CNY": "Vol near edge, CNY", "vol_near_CNH": "Vol near edge, CNH"}
var = ["baseline (NW 21)", "NW 42", "NW 63", "block bootstrap 21d", "block bootstrap 63d", "year fixed effects", "drop 2015-16", "drop 2023-24", "live onshore spot"]
vlab = ["Baseline, NW 21", "NW 42", "NW 63", "Block bootstrap, 21d", "Block bootstrap, 63d", "Year fixed effects", "Drop 2015--16", "Drop 2023--24", "Live onshore spot"]
rows = []
for v, vl in zip(var, vlab):
    r = [vl]
    for k in res:
        z = S[(S.result == k) & (S.variant == v)].iloc[0]
        c = neg(f"{z.coef:.3f}" if k == "tzfit_gap_near" else f"{z.coef:.2f}")
        r.append(rf"\textbf{{{c}}}" if z.significant_5pct else c)
    rows.append(r)
rows.append([r"\textit{Significant at 5\%}"] + [rf"\textit{{{int(S[S.result == k].significant_5pct.sum())} of 9}}" for k in res])
tex(rows, ["Variant"] + list(res.values()), r"l" + "C" * 5, "tab_robustness")

# 5. HKD
H = pd.read_csv(T / "ext_hkd_summary.csv")
H = H[H["sample"] != "all days, median"]
slab = {"all days, mean": "All days", "spot at or above 7.845": "Spot at 7.845 or above", "spot at or below 7.76": "Spot at 7.76 or below",
        "2022-09-15 to 2022-11-15": "15 Sep to 15 Nov 2022"}
rows = [[slab[r["sample"]], f"{int(r.days):,}"] + [f"{r[c]:.1f}" for c in ("flat_touch", "flat_end", "svi_end", "tz_pi")] for _, r in H.iterrows()]
tex(rows, ["Sample", "Days", "Flat vol, touch", "Flat vol, end", "SVI, end", "Mixture $\pi$"], "lr" + "C" * 4, "tab_hkd")

# 6. fix surprise
F = pd.read_csv(T / "ext_fix_surprise_regressions.csv")
lab = {"pmove_CNY": "Moving-fix break prob., CNY (pp)", "pmove_CNH": "Moving-fix break prob., CNH (pp)", "pi_CNY": "Break weight $\pi$, CNY (pp)",
       "pi_CNH": "Break weight $\pi$, CNH (pp)", "spot_gap": "Spot, CNH $-$ CNY (\%)", "rr_CNY": "Risk reversal, CNY (vol pts)", "rr_CNH": "Risk reversal, CNH (vol pts)"}
rows = []
for y, l in lab.items():
    g = lambda test, term: F[(F.outcome == y) & (F.test == test) & (F.term == term)].iloc[0]
    d = 3 if y.startswith(("spot", "rr")) else 2
    z = [g("A levels", "lean (per 100 pips)"), g("A levels + year effects", "lean (per 100 pips)"), g("B daily change", "innovation (per 100 pips)")]
    rows.append([l] + [ct(q.coef, q.t, d) for q in z])
tex(rows, ["Outcome", "Lean", "Lean, year effects", "Daily innovation"], r">{\raggedright\arraybackslash}p{5.2cm}CCC", "tab_fix_surprise")
print(sorted(p.name for p in OUT.glob("*.tex")))
