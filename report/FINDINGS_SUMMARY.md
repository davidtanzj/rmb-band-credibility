# Findings summary

Renminbi Band Credibility from FX Options | Onshore vs Offshore Volatility Surfaces
David Tan Zhi Jian

Every number below comes from `outputs/tables/step12_headline_numbers.csv` or the step tables it points to. The sample runs from 11 August 2015 to 26 November 2026, the probabilities are risk-neutral, and the headline tenor is one month.

## The question

The PBoC fixes USD/CNY every morning and lets onshore spot trade no more than 2% either side of that fix. The project asks how much probability option prices put on the weak edge of that band breaking. It also asks whether the onshore market (CNY), which the band binds, prices the edge differently from the offshore market (CNH), which it does not.

## The short answer

On most days the band is irrelevant. The fix follows spot, so the edge moves away as spot approaches it. The band matters only when spot is pressed against it, which happened on about 180 days, three quarters of them in 2023 and 2024. On those days option prices put roughly a 30 to 40% chance on onshore spot ending above that day's edge one month later.

The PBoC's defence ran mainly through the fix, and option prices treated it as credible in both markets. The legal 2% band added two things that survive the robustness checks. First, CNH trades weaker than CNY as spot nears the edge. Second, near the edge the onshore smile looks like a wall with a trapdoor (a distribution cut off at the edge plus a small jump beyond it), and the offshore smile does not.

## Question 1. How much probability lies beyond the edge?

| 1M, onshore unless stated | Value |
|---|---|
| Break probability with today's edge held fixed, median day | 8.6% (CNH 10.2%) |
| Same, letting the fix follow spot (trailing-year tracking rule), average day | 3.2% (CNH 5.4%) |
| Edge held fixed, days within 25 bp of the edge (119 days) | 30% (CNH 47%) |
| Priced against realised, edge held fixed | 10.5% priced, 10.4% realised |
| Realignment model break weight, median day | 8.0% (CNH 8.7%) |
| Realignment model break weight, within 25 bp of the edge | 40% (CNH 55%) |

- The two methods, Breeden–Litzenberger on SVI smiles (Step 7) and a fitted "band holds or band breaks" mixture (Step 8), agree closely.
- On average, option prices matched outcomes for a frozen edge. The days priced highest broke less often than priced, which fits a defended edge, but those days overlap heavily in time.
- More than about 100 bp from the edge, the fix follows spot by about 0.86 over a month. A break then needs an enormous move, and the moving-fix probability is close to zero.
- Near the edge the moving-fix number is not lower, because in 2024 the fix tracked spot only about halfway. That number depends on how the fix's unexplained moves are modelled (Step 7, model risk).
- Campa–Chang, using no model: a band that surely holds at today's edges is ruled out on 80% of one-month days. That mostly says the edge is expected to move with the fix, not that the regime will break.

## Question 2. Does the onshore smile show the target-zone signature, and the offshore one not?

| Result (1M, Newey–West lag 21) | Estimate | t | Survives robustness checks |
|---|---|---|---|
| Wall-plus-jump fit gap near the edge, onshore minus offshore (vol points) | −0.080 | −3.9 | 8 of 9 |
| CNH minus CNY spot, per 1% closer to the edge (bp) | −6.5 | −3.6 | 8 of 9 |
| Onshore risk reversal per 1% of distance (vol points) | +0.25 | 5.5 | 7 of 9, but reverses within years |
| Onshore ATM vol within 0.5% of the edge (vol points) | −0.93 | −2.1 | 3 of 9 |
| Offshore ATM vol within 0.5% of the edge (vol points) | −1.18 | −2.7 | 6 of 9 |

- **The two robust results are band-specific.** The onshore smile fits a truncated-plus-jump shape better near the edge. CNH trades weaker as spot approaches the edge, and by 43 to 90 bp on the day of the stress episodes. Both weaken only when 2023 and 2024 are dropped, which leaves 47 near-edge days.
- **The honeymoon-style signatures appear in both markets equally.** Vol is compressed and risk reversals and quantile skew are lower near the edge. They are mostly between-year effects of the 2023–24 managed regime, not a pattern that repeats each time spot approaches the edge. One-month quantile skew turned negative in both markets in 2024 and 2025 (onshore −0.06 and −0.08).
- One prediction in the project description fails: vol does not rise steadily with distance from the edge.

## Question 3. What credibility does each market imply?

Read through the realignment mixture, one-month credibility (1 − π) is about 92% on a typical day in both markets. It falls to about 60% onshore and 45% offshore when spot sits within 25 bp of the edge. Most of the onshore–offshore difference there is CNH's weaker level rather than a different smile. Measured at the same distance from each market's own forward, the gap in break probability is 0.4 pp, not 15 pp. By year the break weight peaked in 2015 (16% onshore), was 12 to 15% in 2022 and 2024, and has been under 1% since 2025.

## What the project can and cannot claim

- **Risk-neutral, not real-world.** Every probability includes a risk premium. A higher number can mean a break looks likelier or that investors fear it more.
- **Few informative days.** About 180 days near the edge, 140 of them in 2023–24. The results describe that regime; they are not a general law of the band.
- **The edge moves.** The frozen-fix numbers are upper bounds on what the band alone could matter. The moving-fix rule is estimated on real-world data and applied under risk-neutral pricing.
- **Model risk near the edge.** Vanna–volga and SVI agree in the body of the smile but differ in the tails, by about 2 pp at the one-month 99th percentile. Near the edge, the moving-fix probability is sensitive to how the fix's noise is modelled.
- **Not done.** The Jermann–Wei–Yue regime-switching model (T16) was not built. The realignment model is a simplified mixture. The HKD check (below) compares against their published average, not their model.
- **Asynchronous closes.** CNH and the onshore 16:30 close are taken at different times. On 28 and 29 September 2022 this produced a gap of more than 100 bp. A live-spot variant is in the robustness checks.

## Extensions

**A. The Hong Kong dollar peg as a check on the pipeline.** I ran the same smile and density steps on USD/HKD three-month options (3,316 days, 2014 to 2026, every smile fitted). The weak-side limit of 7.85 is fixed, so no moving-edge question arises.

| 3M probability of breaking 7.85 | All days, mean | Spot at 7.845 or above (495 days) | Sep to Nov 2022 |
|---|---|---|---|
| Flat vol, touches 7.85 before expiry | 28% | 94% | 97% |
| Flat vol, ends above 7.85 | 9% | 27% | 40% |
| SVI smile, ends above 7.85 | 8% | 21% | 33% |
| Credible-band mixture, break weight | 10% | 18% | 33% |

- Jermann, Wei and Yue (2025, NBER WP 34300) report a 67% average from Black–Scholes and about 3% from their model, over 2007 to 2025. I could not reproduce their 67% exactly. Their exact definition was not available, and the flat-vol touch probability reaches 66 to 70% only in the years HKD sat at 7.85 (2018, 2019, 2022). The qualitative point holds: a flat-vol number says a break is near-certain whenever spot sits at the limit, yet the peg held.
- Smile-based methods cut the overstatement a lot, but they still average 8 to 10% against the structural model's 3%. That is roughly a factor of three. **The yuan's 30 to 40% near-edge numbers are likely overstated in the same way.** They are best read as upper bounds.

**B. The fix surprise as a daily signal (June 2018 to November 2026, about 2,000 days).** The fix minus the analysts' survey forecast measures how hard the PBoC leans.
- **Offshore reacts to fix news, onshore does not.** A fix 100 pips weaker than expected raises the CNH break weight by 0.30 pp (t 2.9) and widens CNH's discount by 1.1 bp (t 3.6) the same day. The onshore responses are not significant (t below 1). The effects are small: a 99th-percentile surprise (about 650 pips) moves the CNH break weight by about 2 pp.
- **Harder leaning comes with lower risk reversals, even within a year.** For a given distance to the edge, 100 pips more leaning lowers the 25-delta risk reversal by 0.04 vol points onshore and 0.05 offshore (t 4.2 and 5.3, with year effects). The market pays less for weak-yuan protection when the PBoC leans harder, which is a credibility signal.
- **Leaning and break probability rise together.** The PBoC leans hardest when pressure is highest (an average of 780 pips stronger than the model in 2024), so the level regressions show reverse causation, not a failed defence.
- **The lean flipped in 2026.** The fix has been set weaker than the model (an average of 343 pips), so the PBoC is now leaning against yuan strength.

## Where things are

- **Figures:** `report/figs/fig1` to `fig20`, as PDF and PNG (fig19 and fig20 are the extensions).
- **Full report:** `report/latex/main.tex` (pdfLaTeX).
- **Captions:** `report/figures.tex`.
- **Methods, decisions, and every number in context:** the full report, `report/RMB_Band_Credibility_Report.pdf`.
- **Code:** `src/step01` to `step12`, run in order, then `ext_hkd_peg.py`, `ext_fix_surprise.py` and `ext_figs.py`. The README lists the commands.
