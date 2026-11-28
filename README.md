# Can a watch tell when you're lying awake?

COGS 118D Final Project (Option 1: analyze a dataset) · Derrick Chen, Junior Castillo, Samson Wan

**Question.** When someone lies still, does adding Apple Watch heart rate to wrist motion help detect lab-confirmed wakefulness?

**Data.** Walch, Huang, Forger & Goldstein (2019), *Motion and heart rate from a wrist-worn wearable and labeled sleep from polysomnography*, PhysioNet v1.0.0 ([link](https://physionet.org/content/sleep-accel/1.0.0/), ODC-By 1.0 license). 31 adults, one lab night each; Apple Watch acceleration and heart rate, sleep scored by polysomnography.

## Repository layout

```
analysis.ipynb            main analysis (describe → GLM → mixed model → mediation → checks → compare)
src/preprocess.py         raw PhysioNet files → one row per 30-s interval (data/processed/epochs.csv)
src/helpers.py            plotting colors, participant-split CV, metrics, ICC, diagnostics, cluster bootstrap
src/slide_figures.py      slide-sized figures in the deck's colors (figures/slides/)
data/processed/epochs.csv cleaned per-interval table (27,211 rows, ~1.8 MB), committed so no download is needed
data/raw/                 raw download (~550 MB zip / 2.2 GB), git-ignored
figures/                  figures saved by the notebook; figures/slides/ holds the versions used in the deck
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb      # runs in ~30 s using data/processed/epochs.csv
```

To rebuild `epochs.csv` from the raw data (downloads ~550 MB from PhysioNet):

```bash
python src/preprocess.py --download
```

## Cleaning decisions

| Step | Rows |
|---|---|
| All 30-s intervals | 27,211 |
| PSG-scored (drop stage −1) | 26,773 |
| …with both motion and heart rate (analysis sample) | 25,508 |

* **Stage 4 is kept as asleep.** It is the older label for the deepest sleep (Walch's code merges it into N3). The checkpoint's 26,417 had dropped these 356 intervals.
* **Motion** = SD of acceleration magnitude in the interval (g), log₁₀-transformed. **Heart rate** = median in the interval (bpm), centered on each person's own nightly average for the GLMs.
* **Low motion ("lying still")** = motion ≤ the 75th percentile of motion during sleep (0.00216 g). 44% of wake intervals qualify.
* Every model adjusts for **time of night** (B-spline of hours since recording start): 28% of first-hour intervals are wake vs 2–8% later.

## Methods (mapped to the rubric)

| Rubric item | Where |
|---|---|
| GLM | §3: logistic regression, 5-fold **leave-participants-out** CV, wake sensitivity at 90% sleep specificity |
| Moderation | §3 motion × HR (GLM); §4 wake × low_motion (mixed model) |
| Mixed effects | §4: `HR ~ wake + motion + time`, random intercept + random wake slope; ICC, τ |
| Mediation (optional) | §5: wake → motion → HR, **cluster bootstrap** over participants |
| Assumption checks + fixes | §6: binned residuals → splines; heavy-tailed residuals → log-HR refit; autocorrelation → 4.5-min context and a thinned refit |
| Model comparison | §7: CV log loss / AIC, matched with-vs-without-HR pairs |
