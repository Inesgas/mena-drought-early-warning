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
  months because that is roughly how long the data take to appear. Missing months are covered by
  an autoregressive forecast from the months already observed (see *Missing data* below).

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
0.028–0.062) and 0.017 at three. GRACE storage adds 0.014 at three months (0.009–0.019) and 0.019 at
six (0.014–0.025).

The storage result has a history. An early version reported a six-month gain that came partly from
interpolating short GRACE gaps, which quietly used a month of data a forecaster would not yet have.
With that look-ahead removed and gaps covered by repeating the last observed month, storage made
six-month forecasts worse. Covering the gaps instead with an autoregressive forecast from past
months, the technique that performs best for the GRACE mission gap in a recent comparison (Lecomte
et al., 2024), restores a real gain that uses no future data.

## Choosing the operational model

For each lead the operational model is the one with the lowest Brier score on the validation years
2016–2018, among boosted trees with drought memory, boosted trees with memory and storage, a random
forest on the same inputs as the latter (missing storage values filled with training medians inside
the pipeline), and a weighted average of those two, with the weight (0 to 1 in steps of 0.1) also
chosen on the validation years. A tuning check (`scripts/model_check.py`, `model_check.csv`) compared,
on the same validation years, 16 boosted-tree settings (learning rate, tree size, minimum leaf,
L2 penalty, with early stopping), a random forest, extra trees and a logistic regression on spline
features. At one month the settings in use were the best of all (Brier skill 0.529 on validation).
At three and six months the random forest and the boosted trees were within a few thousandths of
each other on validation, and the blend beat both: it is the operational model at those leads,
with 70% weight on the boosted trees at three months and 20% at six. On the test years the blend
is never worse than the model the validation years would otherwise have chosen (Brier skill 0.438
against 0.434 at three months, 0.287 against 0.281 at six). At six months the boosted trees alone
score slightly higher on the test years (0.295), a reminder that three validation years cannot
separate models this close. Six-month probabilities are less well calibrated than shorter ones
(calibration error 0.07); the forecast for the November 2021 onset in Syria and Iraq stood at
45–47%.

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
  `season_triggers.csv`, `season_vs_harvest.csv`). Against harvests, the crop-window forecast does
  no better than current conditions (January AUC 0.69 against 0.71), which is why a separate
  harvest model was built. Per-cell traits are estimated on 2001–2015, so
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
* **Harvest model.** Targets are USDA Production, Supply and Distribution estimates of wheat and
  barley for the rain-fed producers (Morocco, Algeria, Tunisia, Libya, Syria, Iraq, Iran),
  2001–2023, by marketing year: production as the sum of both crops, and yield as production over
  harvested area (`data/validation/usda_psd_wheat_barley.csv`). Jordan and Lebanon are left out
  because each has a single cropland cell. Unlike the official FAOSTAT series, which has gaps in
  Libya, Iran and Iraq, the USDA series is complete. As a check, the same model is rerun on FAOSTAT figures marked
  official (estimates and imputations dropped, at least 15 official years per series): the two
  sources agree on production (r = 0.90, same loss call in 91% of years) and give the same skill
  (`harvest_sources.csv`, `harvest_model_fao_check.csv`). A loss year is at least 15% below the
  country's log-linear trend. Inputs are what is known by the end of January, February, March or
  April, averaged over cropland cells weighted by cropland share: rain since September, SPEI-6, soil
  moisture, mean 250 m cropland VCI since January and the latest 250 m departure. A 16-day
  composite counts for a month only if it ended within it, and the 2001 harvest is left out because
  its season began before the record. Each year is left out in turn, and within every fold the trend
  that defines a loss, the within-country scaling, the filling of missing inputs (with the country's
  training mean) and the ridge penalty use the other years only. The five core inputs have no gaps;
  in the fuller set used for the model comparison below, 5–9% of storage values are missing.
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

**A model built for harvests does much better.** Trained directly on harvests over 2002–2023, with
each year left out, the season-to-date model separates production losses from normal years with an
AUC of 0.81 at the end of January and 0.94 at the end of April (154 USDA country-years, 37 losses;
0.79 and 0.93 on the 126 official FAO country-years). Scored on yield the AUC is 0.71 and 0.83. The
difference is harvested area: on average about half of a production loss is area that was never
harvested, and in Tunisia and Iraq yield registers the bad years much less clearly (April AUC 0.79
and 0.75 for yield, 0.96 and 0.99 for production). Within-country standardisation matters because
the same VCI means different things in Morocco and in Iran.

**Choosing the model.** Ten families were compared on the same country-years: ridge, elastic net,
partial least squares and logistic regression, a support vector machine (RBF kernel), nearest
neighbours, random forest, extra trees, and gradient boosting with and without monotone
constraints. Each was given the five inputs above and a fuller set that adds SPEI-3, SPEI-12,
storage, February–April heat and humidity deficit, the 1° VCI and the 250 m seasonal peak. For
every left-out year, the hyperparameters of each family, the family and the input set were chosen
by five-fold cross-validation grouped by year on the remaining years, with labels, scaling and gap
filling refitted in each outer fold (`scripts/harvest_models.py`, `harvest_models.csv`).

By the end of April all twenty combinations score 0.89–0.94 on production losses, with 90%
intervals of about ±0.03; in January 0.79–0.83. The linear models are at the top in April, ridge
first (0.94, interval 0.90–0.96). Tree ensembles edge ahead in January by about 0.02, well within
the intervals, and fall behind by April, most of all on yield (boosted trees 0.75–0.82 against
0.83–0.84 for the best linear models). The combination chosen on the inner folds scores lower than
the fixed ridge model (0.91 in April, 0.67 in January) because the choice is unstable: six families
and input sets share the 22 April folds. An equal-weight blend of ridge, support vector machine and
random forest comes close to ridge alone (0.93 and 0.81). The ridge regression on the five core
inputs, fixed before this comparison, is therefore kept.

**Inputs are screened.** NDVI is masked with the MODIS quality band and single-month spikes are
removed (`src/mena_ew/quality.py`; details in the companion repository).

**Missing data.** A forecast cannot use what has not happened yet, and that rules out most
gap-filling methods. The companion repository benchmarks them for monitoring: a boosted model is
best for NDVI, linear interpolation for short GRACE gaps and EOFs with singular spectrum analysis
for long ones, but all three use later months. Here, NDVI gaps (0.24% of months) are filled from
the same month in neighbouring cells, and months that were filled are never scored as targets. For
GRACE I compared six treatments that a live system could use, and two that look ahead, through the
full model (`scripts/missing_data_options.py`, `outputs/tables/missing_data_options.csv`).

![Treating missing GRACE months](../outputs/figures/missing_data_options.png)

| GRACE gaps | Usable live? | Validation 2016–18 | Rolling check 2010–18 | Test, 6 months |
|---|---|---|---|---|
| autoregressive forecast from past months | yes | 0.263 | 0.203 | 0.28 |
| water-balance bridge, forward only | yes | 0.264 | 0.201 | 0.23 |
| repeat the last observed month | yes | 0.263 | 0.203 | 0.21 |
| leave empty (the trees handle it) | yes | 0.260 | 0.199 | 0.24 |
| EOFs regressed on climate | yes | 0.248 | 0.195 | 0.26 |
| boosted trees on climate | yes | 0.247 | 0.196 | 0.26 |
| interpolate gaps up to 2 months (earlier version) | no | 0.263 | | 0.27 |
| interpolate all gaps | no | 0.266 | | 0.25 |

Brier skill, mean of the 1-, 3- and 6-month leads, except the last column. The boosted trees here
use fixed settings rather than the tuned number of trees of the main run, so the scores differ
slightly from the main table. The rolling check
trains up to 2009, 2012 and 2015 and scores the three years after each
(`outputs/tables/missing_data_cv.csv`). A treatment is chosen on the validation years and the
rolling check together. The water-balance bridge, which fills gaps best when both ends are
observed (see the companion repository), leads on the validation years when run forward only but
falls behind on the rolling check: with no observation to land on, its path drifts. The
autoregressive forecast and repeating the last month tie on both checks to the third decimal; the
autoregressive forecast is ahead on both by a few ten-thousandths and is the treatment used. It is the better-founded of the two: repeating the last
value is known to bias estimates when a series is trending, while autoregressive prediction is
the best-performing method for the GRACE mission gap in a recent comparison (Lecomte et al., 2024).
On the test years it is also the best treatment at six months (0.28), including the two that look
ahead.

One more lesson: my first attempt modelled the gaps with a quadratic trend fitted on 2002–2015.
Extrapolated to 2018, it ran away and cut six-month skill to 0.21. The trend is now linear
whenever a fit has to reach past its own data.

**Inputs were checked independently** in the companion repository. Drought indices were compared
with ERA5-Land, with an irrigation map, with USDA and FAOSTAT harvests over 2001–2023, and across GRACE
solutions and their uncertainties. See its [validation
section](https://github.com/Inesgas/mena-drought-risk-mapping#how-far-the-results-can-be-trusted).

This is an open, reproducible analysis, not a peer-reviewed or operational system.

## Seasonal climate forecasts

Most of the January skill comes from rain that has already fallen, so the obvious addition is a
forecast of the rain still to come. I took the ECMWF SEAS5 seasonal forecasts from the Copernicus
Climate Data Store (monthly ensemble means; system 51 for 2002–2016, system 5 for 2017–2020) and,
for each forecast month and cell, formed the rainfall anomaly expected over the next three and
five months and the temperature anomaly over the next three, standardised against 2002–2015
(`data/seas5_outlook_2002_2020.csv`, `scripts/seasonal_forecast_test.py`).

| Test | Without SEAS5 | With SEAS5 |
|---|---|---|
| Monthly forecast, validation 2016–18, 1 month | 0.529 | 0.524 |
| 3 months | 0.211 | 0.193 |
| 6 months | 0.049 | 0.036 |
| Harvest losses, January (AUC, 2002–2020) | 0.80 | 0.80 (rain) / 0.77 (rain and temperature) |
| Harvest losses, April | 0.92 | 0.91 / 0.90 |

The outlook makes the validation scores slightly worse at every lead, so it is not used. On its own,
the January outlook for February–April rainfall cannot separate harvest-loss years from normal ones
(AUC 0.50); the outlooks issued from February on carry some signal (0.71–0.76), but nothing the
observed season does not already provide. Winter rainfall over the region remains largely
unpredictable a season ahead.

## A finer grid

The monthly inputs were exported again from Google Earth Engine on a 0.25° grid: 4,325 land cells,
of which 3,405 have enough vegetation to score (`data/fine_grid/`). GRACE storage is far coarser
than either grid, so each fine cell takes the storage of the 1° cell that contains it. The test
compares two forecasts of the same fine-cell targets: the 1° model, whose probability for a 1° cell
is given to every fine cell inside it, and the same boosted trees (operational inputs, same
settings) trained on the fine grid. Both learn from 2002–2015 for the validation years and from
2002–2018 for the test years, and both are scored against each fine cell's own seasonal average
(`scripts/fine_grid.py`, `fine_grid_skill.csv`).

| Lead | Period | 1° model | 0.25° model | Average | AUC, 1° | AUC, 0.25° |
|---|---|---|---|---|---|---|
| 1 month | validation 2016–18 | 0.33 | **0.47** | 0.45 | 0.85 | 0.90 |
| | test 2019–24 | 0.39 | 0.54 | 0.52 | 0.90 | 0.94 |
| 3 months | validation | 0.14 | 0.18 | **0.18** | 0.75 | 0.76 |
| | test | 0.27 | 0.31 | 0.31 | 0.84 | 0.86 |
| 6 months | validation | 0.01 | 0.01 | **0.03** | 0.67 | 0.66 |
| | test | 0.13 | 0.15 | 0.16 | 0.77 | 0.78 |

The validation years choose the fine model one month ahead and the average of the two at three and
six months (in bold), and the test years confirm each choice. Scores are lower than in the main
table because a fine cell is a noisier target than the mean of sixteen. Six months ahead the fine
model alone gains little: the skill there rests on slow, large-scale signals that the 1° grid
already captures, and the average works as a form of smoothing.

## Other inputs and models tested

Each was added to the operational inputs and judged on the validation years and the rolling
three-fold check; none is used.

* **Climate modes.** NOAA's monthly NAO index at the issue month, and three-month means of the NAO,
  AO, Niño 3.4 and Indian Ocean Dipole indices. The rolling check preferred the current inputs at
  every lead.
* **Neighbours and local drought frequency.** The mean VCI, SPEI-6 and one-month VCI change of the
  eight surrounding cells, and how often each cell was in drought in the target calendar month over
  2002–2015. Gains of up to 0.02 on the validation years at six months were offset by losses at one
  and three months, and the rolling check again preferred the current inputs.
* **ERA5-Land soil moisture.** Root-zone soil water (0–100 cm) as a standardised anomaly per cell
  and calendar month, added to the TerraClimate soil moisture already used. Brier skill rose by
  0.003–0.007 in the rolling check and by up to 0.02 on validation at six months, but fell on the
  test years one and six months ahead (0.586 to 0.582 and 0.182 to 0.167), and the harvest model did
  not change (April AUC 0.940 and 0.939). The gain is too small and too unstable to justify another
  data dependency.
* **Other boosting libraries.** LightGBM, XGBoost and CatBoost, tuned in the same way, scored within
  0.015 of the current boosted trees on validation at every lead, with no consistent winner.

## How each choice stands against the literature

| Step | What is done here | Basis in the literature | Where it departs, and why |
|---|---|---|---|
| Drought target | Detrended VCI below 0.35 | VCI (Kogan, 1995); 0.35 is the operational drought threshold of Kenya's drought authority (Klisch and Atzberger, 2016) | The greening trend is removed per cell, otherwise early years read as drought |
| Missing GRACE months | Autoregressive forecast from past months, chosen among five live options on validation years | Autoregressive prediction scored best for the GRACE mission gap (Lecomte et al., 2024) | Forward-only, because a forecast cannot use later months |
| Missing inputs in the models | Boosted trees route missing values natively; the random forest fills them with training medians inside the pipeline | Sparsity-aware split finding (Chen and Guestrin, 2016) | — |
| Avoiding leakage | Every scaling, trend and trait fitted on 2001–2015; harvest folds refit everything without the year predicted | Kaufman et al. (2012); Kapoor and Narayanan (2023) | — |
| Data splits and model choice | Train, validation, test in time order; model chosen on validation, test scored once | Standard practice for forecast evaluation (Hastie et al., 2009) | Three validation years are few; the choice is checked with a rolling three-fold test |
| Combining models | Weighted average of boosted trees and random forest, weight set on validation years | Forecast combination (Bates and Granger, 1969; Clemen, 1989) | — |
| Verification | Brier skill against climatology and persistence, reliability, ROC and precision-recall | Wilks (2011) | — |
| Value for decisions | Relative economic value over cost-loss ratios | Richardson (2000) | — |
| Confidence intervals | Bootstrap over whole cells, or whole years for harvests | Resampling for spatially correlated fields (Wilks, 1997) | — |
| Blend with persistence | Logistic regression of the model's log-odds and current drought state, fitted out of sample | Logistic recalibration of probability forecasts (Wilks, 2011) | Fitted per country where data allow |
| Importance | Permutation importance of groups of related inputs | Breiman (2001); grouped importance (Gregorutti et al., 2017) | — |
| Transferability | Each country left out of training in turn | Spatial block cross-validation (Roberts et al., 2017) | — |
| Harvest losses | Production and yield departures from a log-linear trend; nested leave-one-year-out; ten model families | Lu et al. (2017) for detrending; Meroni et al. (2021) for nested leave-one-year-out on national grain yields and the strength of simple benchmarks | Production is preferred to yield because failed rain-fed fields are not harvested (JRC, 2021) |

## Limits

* Six test years, with a long Maghreb drought in the middle, are a short record for judging rare
  events. The country results rest on a few dozen months each.
* The monthly drought target is a vegetation index, not crop yields. The harvest model is tested on
  seven countries and 37 loss years; triggers tied to money would need a longer record and
  sub-national production data.
* The models use observed conditions only. Seasonal climate forecasts were tested and did not
  help (see *Seasonal climate forecasts* above).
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
scripts/seasonal_forecast_test.py
scripts/fine_grid.py
```

`data/fine_grid/` holds the 0.25° inputs used by `scripts/fine_grid.py`.

## References

* Bates, J. M., Granger, C. W. J. (1969). The combination of forecasts. *Operational Research
  Quarterly*, 20(4), 451–468.
* Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
* Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of the
  22nd ACM SIGKDD Conference*, 785–794.
* Clemen, R. T. (1989). Combining forecasts: a review and annotated bibliography. *International
  Journal of Forecasting*, 5(4), 559–583.
* Gallear, Valadares Galdos, Zeri and Hartley (2025). Evaluation of machine learning approaches
  for large-scale agricultural drought forecasts. *Natural Hazards and Earth System Sciences*, 25,
  1521. https://doi.org/10.5194/nhess-25-1521-2025
* Gregorutti, B., Michel, B., Saint-Pierre, P. (2017). Correlation and variable importance in random
  forests. *Statistics and Computing*, 27, 659–678.
* Guimarães Nobre, G., Towner, J., Nhantumbo, B., et al. (2024). Ready, Set & Go! An anticipatory
  action system against droughts. *Natural Hazards and Earth System Sciences*, 24, 4661.
  https://doi.org/10.5194/nhess-24-4661-2024
* Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed.
  Springer.
* JRC (2021). Failed winter crops in northern Syria and Iraq. ASAP Special Focus, European
  Commission Joint Research Centre, August 2021.
* Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based
  science. *Patterns*, 4(9), 100804.
* Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in data mining: formulation,
  detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4).
* Klisch, A., Atzberger, C. (2016). Operational drought monitoring in Kenya using MODIS NDVI time
  series. *Remote Sensing*, 8(4), 267.
* Kogan, F. N. (1995). Application of vegetation index and brightness temperature for drought
  detection. *Advances in Space Research*, 15(11).
* Lecomte, H., Rosat, S., Mandea, M. (2024). Gap filling between GRACE and GRACE-FO missions:
  assessment of interpolation techniques. *Journal of Geodesy*, 98, 107.
* Lu, J., Carbone, G. J., Gao, P. (2017). Detrending crop yield data for spatial visualization of
  drought impacts in the United States, 1895–2014. *Agricultural and Forest Meteorology*, 237–238,
  196–208.
* Meroni, M., Waldner, F., Seguini, L., Kerdiles, H., Rembold, F. (2021). Yield forecasting with
  machine learning and small data: what gains for grains? *Agricultural and Forest Meteorology*,
  308–309, 108555.
* Richardson, D. S. (2000). Skill and relative economic value of the ECMWF ensemble prediction
  system. *Quarterly Journal of the Royal Meteorological Society*, 126.
* Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with
  temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913–929.
* Vicente-Serrano, S. M., Beguería, S., López-Moreno, J. I. (2010). A multiscalar drought index
  sensitive to global warming: the SPEI. *Journal of Climate*, 23(7).
* Wilks, D. S. (1997). Resampling hypothesis tests for autocorrelated fields. *Journal of
  Climate*, 10, 65–82.
* Wilks, D. S. (2011). *Statistical Methods in the Atmospheric Sciences*, 3rd ed. Academic Press.

Data: MODIS, CHIRPS, TerraClimate and GRACE/GRACE-FO through Google Earth Engine; map outlines
from Natural Earth (public domain).

Ines Gasmi · [ines-gasmi.netlify.app](https://ines-gasmi.netlify.app)
