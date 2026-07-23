# MixSignal: A Bayesian Marketing Mix Optimizer

Estimating true incremental ROI per advertising channel using Bayesian Media Mix Modeling, correcting for the tendency of platform-native attribution to overstate each channel's contribution.

## Problem

Advertisers running campaigns across multiple channels face a measurement problem: platform-reported attribution (last-click models, siloed reporting) systematically overstates each channel's individual contribution and can't isolate true incremental lift from organic growth.

*Originally developed as a team project for a graduate course at Drexel University.*

## Approach

**Data:** Meta's Robyn simulated MMM benchmark dataset, 208 weeks of multi-channel ad spend (TV, out-of-home, print, Facebook impressions and spend, search clicks and spend) alongside weekly revenue and competitor sales.

**Feature engineering:**
- Geometric adstock decay per channel (TV: 0.5, OOH/print: 0.3, digital: 0.1-0.2) to model spend carryover across weeks
- Revenue lag features (1, 2, 4 weeks) based on ACF/PACF analysis
- Fourier seasonality terms (3 harmonic pairs at a 52.18-week period)

**Model:** Bayesian linear model in PyMC with HalfNormal priors on media coefficients (enforcing non-negative ROI) and Normal priors on control/seasonality coefficients, sampled via NUTS (4 chains, 2000 draws, 1000 tuning steps).

**Validation:** Held out the last 10 weeks for out-of-sample testing, with scalers fit only on training data to avoid leakage. Checked full convergence via R-hat and bulk effective sample size before trusting any coefficient.

## Results

- Holdout R² of 0.84, in-sample R² of 0.91
- Full MCMC convergence: R-hat < 1.01 and bulk ESS > 800 across all parameters
- Corrected channel ROI estimates: Facebook 10.6x, Print 6.7x, Search 4.7x, TV 3.7x, OOH 0.3x

**The bug that mattered most:** the initial model implementation used a single scaler object for both media and control features, calling `fit_transform()` twice. The second call silently overwrote the first set of scale values, corrupting the ROI back-transformation for every channel. Print's estimated ROI, for example, showed as 432,993x in the buggy version versus the corrected 6.7x, a roughly 65,000x discrepancy. The fix was to use two dedicated scaler objects (one for media, one for controls) so neither overwrites the other. This changed which channels the model would have recommended funding, and is the single most important lesson from this project: always sanity-check coefficient magnitudes against domain intuition before trusting a model's output.

## Limitations

- Uses Meta's synthetically generated benchmark dataset, so findings may not generalize directly to production advertising data
- Fusion/weighting decisions (adstock decay rates) were set based on domain heuristics rather than learned from data

## Tech Stack

Python, PyMC, ArviZ, NumPy, pandas, scikit-learn, statsmodels, matplotlib

## Repository Structure

```
mixsignal/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── DataExtraction_Preprocessing.ipynb
│   ├── Preliminary_Model.ipynb
│   └── Updated_Model_Evaluation.ipynb
├── data/
│   └── (Robyn simulated dataset, pulled directly from Meta's open-source repo at runtime)
└── outputs/
    └── mixsignal_model_ready.csv
```

## Data Sources

[Meta Robyn](https://github.com/facebookexperimental/Robyn) simulated weekly marketing dataset, an open-source benchmark for MMM research.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/DataExtraction_Preprocessing.ipynb
```

Run notebooks in order: data extraction and preprocessing first, then the model notebooks. `Updated_Model_Evaluation.ipynb` contains the corrected, final model; `Preliminary_Model.ipynb` is kept for reference to show the scaler bug and its fix.
