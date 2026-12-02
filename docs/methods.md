# Methods, checks and limits

How the forecasts in the [README](../README.md) were built and tested: targets, inputs, data
splits, baselines, the treatment of missing data, sensitivity checks and limits.

## Set-up

**Target.** A cell is in vegetation drought when its Vegetation Condition Index is below 0.35
(Kogan's moderate-or-worse class). I compute VCI from MODIS NDVI per cell and calendar month,
after removing each cell's long-term NDVI trend; without that, the greening of the region since
2001 turns early years into droughts.

**Inputs at the issue month.** Current VCI and its last two months; SPEI at 1, 3, 6 and 12 months
(CHIRPS rainfall minus TerraClimate reference evapotranspiration); SPI-3; soil moisture, maximum
temperature and VPD anomalies; PDSI; and the calendar month.

**Two additions.**

* *Drought memory*: for each cell, the SPEI period that best tracks its vegetation (1, 3, 6 or 12
  months), how strongly, and how often the cell stays green through drought. All three are
  estimated on the training years only.
* *Storage*: the GRACE/GRACE-FO water-storage anomaly and its three-month change, lagged by two
  months because that is roughly how long the data take to appear.

**Splits.** Train 2002–2015, validation 2016–2018 (used to choose model size, whether to include
storage, and how to treat missing GRACE months), test 2019–2024. Standardisation, VCI ranges and
the per-cell traits are fitted on 2001–2015, so nothing from the validation or test years reaches
the inputs.

**Baselines.** Persistence ("next month looks like this month") and seasonal climatology (the
drought frequency for that cell and month in the training years). A forecast that cannot beat
persistence is not useful, however good its accuracy looks.


## Where the gains come from

I resampled whole cells 500 times to check which gains are real (`scripts/bootstrap_gains.py`).
Drought memory clearly helps: it adds 0.044 in Brier skill at six months (95% interval
0.028–0.062) and 0.017 at three. GRACE storage adds a little at three months (+0.013, 0.008–0.018)
and loses at six (−0.038, −0.048 to −0.026).

That last result is a correction. An earlier version of this repository reported a six-month gain
from storage. It came partly from interpolating short GRACE gaps, which quietly used a month of
storage data that a forecaster would not yet have had. With the look-ahead removed, the gain
disappears.

## Choosing the operational model

For each lead the operational model is the one with the lowest Brier score on the validation years
2016–2018, among boosted trees with drought memory, boosted trees with memory and storage, and a
random forest on the same inputs as the latter (missing storage values filled with training
medians inside the pipeline). A tuning check (`scripts/model_check.py`, `model_check.csv`) compared,
on the same validation years, 16 boosted-tree settings (learning rate, tree size, minimum leaf,
L2 penalty, with early stopping), a random forest, extra trees and a logistic regression on spline
features. At one month the settings in use were the best of all (Brier skill 0.525 on validation);
at three months every tree model was within 0.012. At six months the random forest was best on
validation and, scored once on the test years, also better than the boosted trees with storage
(Brier skill 0.28 against 0.24, AUC 0.81 against 0.78), so it is the six-month model. It is less
well calibrated than the boosted trees (calibration error 0.07 against 0.04), and its
probabilities are more cautious: the six-month forecast for the November 2021 onset in Syria and
Iraq fell from 55–57% to 44–46%.

## Further analyses

`scripts/insights.py` adds six analyses on top of the tested forecasts:

* **Outlook.** The operational model, refitted on all years with known outcomes (2002–2024), is
  run on the last month in the data (December 2024) for leads of 1, 3 and 6 months
  (`outputs/tables/outlook_cells.csv`, `outlook_by_country.csv`).
* **Case studies.** Country means of the test-year forecasts at each lead against the observed
  share of vegetated land in drought. An onset is a month with at least 40% of the land in drought
  after three months below that; the warning time is the longest lead whose forecast for that
  month was already 0.5 or more (`case_studies_onsets.csv`).
* **Calibration.** Reliability in ten probability bands on the test years, summarised by the
  expected calibration error (`calibration.csv`, `calibration_error.csv`).
* **Importance.** Permutation importance on the test years, scrambling groups of related inputs
  together and sharing the loss of Brier score between groups, for all land and for the thirds of
  cells that most and least often stayed green through drought (`importance.csv`).
* **Crop window.** For each cropland cell (cropland fraction at least 5%), the target is mean
  detrended VCI below 0.35 over March and April. One model per issue month (October to February)
  is trained with each harvest year 2003–2024 left out in turn. Country triggers fire when the
  mean probability over a country's cropland reaches 0.5; a drought season is one with at least
  40% of the cropland in drought. The harvest check uses official FAOSTAT wheat and barley yields,
  detrended per country, with a loss year defined as 15% or more below trend (`season_skill.csv`,
  `season_triggers.csv`, `season_vs_harvest.csv`). Per-cell traits are estimated on 2001–2015, so
  for harvest years up to 2015 they include the left-out year; the effect is small but makes those
  years slightly optimistic.
* **Transferability.** For each country with at least eight vegetated cells, the three-month model
  is retrained without that country and scored on its test years (`transferability.csv`).

## Fixes for the weak points

`scripts/improvements.py`:

* **Blend with persistence.** The operational model is retrained up to 2009, 2012 and 2015 and
  scored on the three years after each, giving out-of-sample forecasts for 2010–2018. For each
  country with at least 100 such cases and 20 of each outcome, a logistic regression on the
  model's log-odds and the current drought state (detrended VCI below 0.35) is fitted to them;
  other countries use the regional fit. The blend is applied to the test-year forecasts of the
  model trained on 2002–2018 (`outputs/tables/safeguard.csv`). The Brier skill scores in this
  analysis use climatology from 2002–2018, so they are not directly comparable with the main skill
  table, which uses 2002–2015.
* **Irrigation inputs.** The GFSAD1000 irrigated share (major and minor irrigation, 2010) and the
  ratio of mean NDVI in each cell's three driest months to its three wettest, 2001–2015, are added
  as fixed inputs; skill is compared with and without them for every country and with each country
  left out of training (`irrigation_inputs.csv`).
* **Cropland greenness at 250 m.** MODIS MOD13Q1 16-day NDVI, screened with its SummaryQA band and
  restricted to ESA WorldCover 2020 cropland, averaged over each 1° cell
  (`data/crop_ndvi_16day_2001_2024.csv`, with the share of good-quality cropland pixels). It is
  converted to a VCI per cell and 16-day period on 2001–2015, and to a departure from the
  2001–2015 mean for the same period.
* **Harvest model.** Targets are official FAOSTAT wheat and barley figures for the rain-fed
  producers, 2001–2023: yield per crop, and production as the sum of both crops when both are
  official. Estimates, imputations and figures from other organisations are dropped; a series needs
  15 official years; there are no duplicates or zero values. A loss year is at least 15% below the
  country's log-linear trend. Inputs are what is known by the end of January, February, March or
  April, averaged over cropland cells weighted by cropland share: rain since September, SPEI-6, soil
  moisture, mean 250 m cropland VCI since January and the latest 250 m departure. A 16-day
  composite counts for a month only if it ended within it, and the 2001 harvest is left out because
  its season began before the record. Each year is left out in turn, and within every fold the trend
  that defines a loss, the within-country scaling, the filling of missing inputs (with the country's
  training mean; 4% of storage values, nothing else) and the ridge penalty use the other years only.
  Intervals resample whole years (`harvest_model.csv`, `harvest_by_country.csv`). The share of
  production losses due to harvested area is the area departure divided by the production
  departure, averaged over loss years (`harvest_area_share.csv`).

## Checks

**The test is clean, but short.** Every score in the README comes from 2019–2024, years the models
never saw, with all inputs fitted on 2001–2015. Six years with a long Maghreb drought in the
middle is still a small sample. I report confidence intervals where I can.

**The drought threshold does not change the story.** With VCI thresholds of 0.25, 0.35 and 0.45,
the model beats persistence by 0.17–0.20 at one month, 0.25–0.29 at three months and 0.25–0.32 at
six months in Brier skill (`outputs/tables/sensitivity_threshold.csv`).

**Against real harvests the picture is more modest.** I compared the forecast issued in January
for April with FAOSTAT wheat and barley yields in rain-fed countries, 2019–2023, keeping only
figures FAO marks as official (29 country-years). A higher drought probability goes with lower
yields (Spearman ρ = −0.45). January's own vegetation condition does better (ρ = −0.57), so for
harvest losses the model adds nothing over current conditions in this sample. Twenty-nine
country-years cannot settle this either way. Until a longer test says otherwise, the forecasts are
best seen as early warning of vegetation stress, not yield forecasts
(`scripts/validate_yields.py`).

**A model built for harvests does much better.** Trained directly on harvests over 2001–2023, with
each year left out, the season-to-date model separates production losses from normal years with an
AUC of 0.79 at the end of January and 0.93 at the end of April (126 country-years, 37 losses).
Scored on yield the AUC is 0.69 and 0.80. The difference is harvested area: on average 43% of a
production loss is area that was never harvested, and in Tunisia and Iraq yield barely registers
the bad years (April AUC 0.63 and 0.35 for yield, 0.96 and 0.84 for production). Within-country
standardisation matters because the same VCI means different things in Morocco and in Iran.

**Choosing the model.** Ten families were compared on the same country-years: ridge, elastic net,
partial least squares and logistic regression, a support vector machine (RBF kernel), nearest
neighbours, random forest, extra trees, and gradient boosting with and without monotone
constraints. Each was given the five inputs above and a fuller set that adds SPEI-3, SPEI-12,
storage, February–April heat and humidity deficit, the 1° VCI and the 250 m seasonal peak. For
every left-out year, the hyperparameters of each family, the family and the input set were chosen
by five-fold cross-validation grouped by year on the remaining years, with labels, scaling and gap
filling refitted in each outer fold (`scripts/harvest_models.py`, `harvest_models.csv`).

By the end of April all twenty combinations score 0.87–0.93 on production losses, with 90%
intervals of about ±0.04; in January 0.75–0.81. The linear models are at the top, and the boosted
trees at the bottom, especially on yield (0.71 against 0.80 by April). The combination chosen on
the inner folds scores lower than any fixed linear model (0.87 in April, 0.74 in January) because
the choice is unstable: elastic net in nine of the 22 April folds, ridge in seven, others in the
rest. An equal-weight blend of ridge, support vector machine and random forest matches ridge alone.
The ridge regression on the five core inputs, fixed before this comparison, is therefore kept.

**Inputs are screened.** NDVI is masked with the MODIS quality band and single-month spikes are
removed (`src/mena_ew/quality.py`; details in the companion repository).

**Missing data.** A forecast cannot use what has not happened yet, and that rules out most
gap-filling methods. The companion repository benchmarks them for monitoring: a boosted model is
best for NDVI, linear interpolation for short GRACE gaps and EOFs with singular spectrum analysis
for long ones, but all three use later months. Here, NDVI gaps (0.24% of months) are filled from
the same month in neighbouring cells, and months that were filled are never scored as targets. For
GRACE I compared four treatments that a live system could use, and two that look ahead, through
the full model (`scripts/missing_data_options.py`, `outputs/tables/missing_data_options.csv`). The
live ones include the best long-gap method that uses no later months in the companion benchmark:
the storage field's leading EOFs regressed on the same month's climate, fitted on 2002–2015.

![Treating missing GRACE months](../outputs/figures/missing_data_options.png)

| GRACE gaps | Usable live? | Validation 2016–18 | Rolling check 2010–18 | Test, 6 months |
|---|---|---|---|---|
| repeat the last observed month | yes | 0.263 | 0.203 | 0.21 |
| leave empty (the trees handle it) | yes | 0.260 | 0.199 | 0.24 |
| EOFs regressed on climate | yes | 0.248 | 0.195 | 0.26 |
| boosted trees on climate | yes | 0.247 | 0.196 | 0.26 |
| interpolate gaps up to 2 months (earlier version) | no | 0.263 | | 0.27 |
| interpolate all gaps | no | 0.266 | | 0.25 |

Brier skill, mean of the 1-, 3- and 6-month leads, except the last column. The rolling check
trains up to 2009, 2012 and 2015 and scores the three years after each
(`outputs/tables/missing_data_cv.csv`). Both the validation years and the rolling check pick the
same treatment, so the forecasts repeat the last observed month. The margins are small: under 0.01
between the live options. On the test years the climate-based fills do better at six months (0.26
against 0.21), and the best test score belongs to a method that looks ahead. Nine years of checks
cannot separate the live options, so treat the storage features as unproven at six months.

One more lesson: my first attempt modelled the gaps with a quadratic trend fitted on 2002–2015.
Extrapolated to 2018, it ran away and cut six-month skill to 0.21. The trend is now linear
whenever a fit has to reach past its own data.

**Inputs were checked independently** in the companion repository. Drought indices were compared
with ERA5-Land, with an irrigation map, with FAOSTAT yields over 2001–2023, and across GRACE
solutions and their uncertainties. See its [validation
section](https://github.com/Inesgas/mena-drought-risk-mapping#how-far-the-results-can-be-trusted).

This is an open, reproducible analysis, not a peer-reviewed or operational system.

## Limits

* Six test years, with a long Maghreb drought in the middle, are a short record for judging rare
  events. The country results rest on a few dozen months each.
* The monthly drought target is a vegetation index, not crop yields. The harvest model is tested on
  six countries and 37 loss years; triggers tied to money would need a longer record and
  sub-national production data.
* The models use observed conditions only. Adding seasonal climate forecasts (ECMWF SEAS5, or the
  C3S multi-model ensemble) should extend the useful lead in rain-fed areas.
* In Syria after 2012, part of the vegetation loss reflects farmland abandoned during the
  conflict.

## Repository contents

The input tables in `data/` come from Google Earth Engine, exported with the notebooks in the
[risk-mapping repository](https://github.com/Inesgas/mena-drought-risk-mapping).

```
src/mena_ew/
    indices.py     SPEI, SPI and detrended VCI, standardised per cell and calendar month
    features.py    issue-month features, drought memory, GRACE storage with reporting latency
    evaluation.py  skill scores, relative economic value, trigger hit rate and false alarms
    grid_maps.py   cell maps
    quality.py     MODIS QA screening, spike removal, completeness
    gapfill.py     gap filling (shared with the risk-mapping repository)
    imputers.py    EOF, SSA, MICE and other imputers used by gapfill.py
scripts/run_forecasts.py
scripts/bootstrap_gains.py
scripts/sensitivity.py
scripts/validate_yields.py
scripts/missing_data_options.py
scripts/insights.py
scripts/improvements.py
scripts/harvest_models.py
scripts/model_check.py
```

## References

* Gallear, Valadares Galdos, Zeri and Hartley (2025). Evaluation of machine learning approaches
  for large-scale agricultural drought forecasts. *Natural Hazards and Earth System Sciences*, 25,
  1521. https://doi.org/10.5194/nhess-25-1521-2025
* Guimarães Nobre, G., Towner, J., Nhantumbo, B., et al. (2024). Ready, Set & Go! An anticipatory
  action system against droughts. *Natural Hazards and Earth System Sciences*, 24, 4661.
  https://doi.org/10.5194/nhess-24-4661-2024
* Kogan, F. N. (1995). Application of vegetation index and brightness temperature for drought
  detection. *Advances in Space Research*, 15(11).
* Richardson, D. S. (2000). Skill and relative economic value of the ECMWF ensemble prediction
  system. *Quarterly Journal of the Royal Meteorological Society*, 126.
* Vicente-Serrano, S. M., Beguería, S., López-Moreno, J. I. (2010). A multiscalar drought index
  sensitive to global warming: the SPEI. *Journal of Climate*, 23(7).

Data: MODIS, CHIRPS, TerraClimate and GRACE/GRACE-FO through Google Earth Engine; map outlines
from Natural Earth (public domain).

Ines Gasmi · [ines-gasmi.netlify.app](https://ines-gasmi.netlify.app)
