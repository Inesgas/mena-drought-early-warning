# Methods, checks and limits

How the forecasts in the [README](../README.md) were built and tested: targets, inputs, data
splits, baselines, the treatment of missing data, sensitivity checks and limits.

## Set-up

**Grid.** The region is divided into 0.25° cells (about 25 km). A cell's id is that of the 1° cell
containing it, times 100, plus its position inside it, so every value can be traced back to the
earlier 1° grid (kept in `data/grid_1deg/` for comparison). There are 5,183 cells with at least 10%
vegetation; the 4,040 of them with at least 200 months of valid VCI are forecast and scored. The
export is documented in `notebooks/earth_engine_export_025.ipynb`.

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
  an autoregressive forecast from the months already observed (see *Missing data* below). GRACE
  mascons are about 3° across, so each 0.25° cell takes the storage of the 1° cell that contains
  it; nothing finer is invented.

**Splits.** Train 2002–2015, validation 2016–2018 (used to choose model size, the blend weight and
how to treat missing GRACE months), test 2019–2024. Standardisation, VCI ranges and the per-cell
traits are fitted on 2001–2015, so nothing from the validation or test years reaches the inputs.
The outcomes are kept apart too: an issue month whose h-month target falls in the next period
(October–December 2015 for a three-month forecast, for example) is used neither for training nor
for validation, in every script that trains a model (`run_forecasts.crosses`). Without that purge,
the last months of each training period learn from outcomes in the period they are scored on.
With the purge, the boosted trees with memory and storage score 0.603, 0.399 and 0.286 on the test
years, against 0.602, 0.393 and 0.265 before it; the difference at six months also reflects the
refit, not only the purge.

**Baselines.** Persistence ("next month looks like this month") and seasonal climatology (the
drought frequency for that cell and month in the training years). A forecast that cannot beat
persistence is not useful, however good its accuracy looks.


## Where the gains come from

Neighbouring cells share their weather, and all cells share the same six test years, so resampling
single cells gives intervals that are far too narrow (an earlier version reported 0.023–0.026 for
the six-month storage gain). The test set is instead cut into 2° tiles and calendar years, and both
are resampled with replacement 1,000 times (`scripts/bootstrap_gains.py`,
`skill_gain_bootstrap.csv`, `skill_gain_by_year.csv`). Drought memory adds 0.014 in Brier skill at
three months (95% interval 0.007–0.022) and 0.018 at six (0.004–0.033). GRACE storage adds 0.022 at
three months (0.014–0.030), positive in all six test years, and 0.020 at six (−0.002 to 0.039),
positive in five. At one month neither matters (0.004 and 0.002).

The storage result has a history. An early version reported a six-month gain that came partly from
interpolating short GRACE gaps, which quietly used a month of data a forecaster would not yet have.
With that look-ahead removed and gaps covered by repeating the last observed month, storage made
six-month forecasts worse. Covering the gaps instead with an autoregressive forecast from past
months, the technique that performs best for the GRACE mission gap in a recent comparison (Lecomte
et al., 2024), restores a real gain that uses no future data.

## Choosing the operational model

The operational model at every lead is a weighted average of boosted trees and a random forest,
both on all inputs (drought memory and storage included), with the weight (0 to 1 in steps of 0.1)
chosen on the validation years 2016–2018: 0.6 for the boosted trees at one month, 0.1 at three, and
0 at six, where the forest is used alone. The forest fills missing storage values with training
medians inside its pipeline, and each of its trees is grown on a 15% bootstrap sample of the
training rows, about the size of the whole training set of the 1° grid, which keeps fitting time
manageable. Its probabilities are then recalibrated (next section). On the test years the blend
scores 0.603, 0.398 and 0.286 before recalibration and 0.602, 0.406 and 0.295 after it
(`forecast_skill.csv`; the validation Brier scores of every candidate are in
`operational_model.csv`).

An earlier rule picked whichever of four candidates (boosted trees with memory, with memory and
storage, the forest, the blend) did best on validation. After the purge of boundary rows it chose
the boosted trees without storage at six months, ahead of the forest by 0.0006 in Brier score, and
that model scores 0.266 on the test years. Three validation years cannot separate models this
close, and dropping storage on that basis would have overridden the evidence of the tile-and-year
bootstrap, so the choice was narrowed to the blend weight. This change was made after the test
scores of both rules had been seen; both are reported here.

A tuning check (`scripts/model_check.py`, `model_check.csv`) compared, on the same validation years,
16 boosted-tree settings (learning rate, tree size, minimum leaf, L2 penalty, with early stopping),
a random forest, extra trees and a logistic regression on spline features. Extra trees lead on
validation at three and six months (Brier skill 0.200 and 0.080, against 0.199 and 0.067 for the
forest and 0.183 and 0.031 for the boosted trees) and score 0.398 and 0.292 on the test years, level
with the operational blend; no boosted-tree setting beats the one in use.

## Recalibration

Before recalibration the blend is well calibrated one month ahead (expected calibration error
0.011 on the test years) but too cautious at three and six months (0.055 and 0.082): forecasts of 10–30%
were followed by drought less often than that, and forecasts of 70–90% more often. Two causes are
known. Random forests and averaged trees pull probabilities towards the middle (Niculescu-Mizil and
Caruana, 2005), and the test years were drier than any the model had learned from.

Three corrections were compared (`forecast_skill.csv`):

| Correction | Fitted on | Brier skill, 1 / 3 / 6 months | Calibration error, 3 / 6 months |
|---|---|---|---|
| none | — | 0.603 / 0.398 / 0.286 | 0.055 / 0.082 |
| Platt scaling | validation-year forecasts of the model trained on 2002–2015 | 0.599 / 0.374 / 0.224 | 0.085 / 0.136 |
| isotonic regression | the same | 0.599 / 0.373 / 0.225 | — |
| Platt scaling, rolling (used) | the deployed model's own forecasts of the previous three years | 0.602 / 0.406 / 0.295 | 0.013 / 0.030 |

Fitted on the validation years, both standard corrections shifted every probability upwards,
because 2016–2018 were drier than the model expected, and spread them very little; on the test years
that made things worse. The rolling version follows practice in weather forecasting, where
statistical post-processing is refitted on a sliding window of recent cases so that it keeps step
with a changing climate (Gneiting et al., 2005). Before each year, a logistic regression of the
outcome on the log-odds of the forecast is fitted on the deployed model's forecasts of the previous
three years whose outcomes are already known at the start of that year, and applied to the year's
forecasts (`run_forecasts.rolling_recalibration`). The model trained on 2002–2018 first issues
forecasts in 2019, so in 2019 it has no record and is used as it is. The fitted slopes after 2024 are
1.04, 1.33 and 1.84 at one, three and six months: the correction mostly spreads the forecasts out,
which is the known remedy for forests. The outlook issued from December 2024 uses those last
parameters. This choice was made after the validation-year corrections had been seen to fail on
the test years; the three-year window was not tuned.

## Further analyses

`scripts/insights.py` adds six analyses on top of the tested forecasts:

* **Outlook.** The operational model, refitted on all years with known outcomes (2002–2024), is
  run on the last month in the data (December 2024) for leads of 1, 3 and 6 months
  (`outputs/tables/outlook_cells.csv`, `outlook_by_country.csv`).
* **Case studies.** Country means of the test-year forecasts at each lead against the observed
  share of vegetated land in drought (`case_studies.csv`). Warnings for new droughts are covered
  by the onset model below.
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
  no better than current conditions (January AUC 0.71 against 0.71), which is why a separate
  harvest model was built. Per-cell traits are estimated on 2001–2015, so
  for harvest years up to 2015 they include the left-out year; the effect is small but makes those
  years slightly optimistic.
* **Transferability.** For each country with at least eight square degrees of vegetated land, the three-month model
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
  restricted to ESA WorldCover 2020 cropland, averaged over each 0.25° cell with more than 2%
  cropland (`data/crop_ndvi_16day_2001_2024.parquet`, with the share of good-quality cropland
  pixels). It is
  converted to a VCI per cell and 16-day period on 2001–2015, and to a departure from the
  2001–2015 mean for the same period.
* **Harvest model.** Targets are USDA Production, Supply and Distribution estimates of wheat and
  barley for the rain-fed producers (Morocco, Algeria, Tunisia, Libya, Jordan, Syria, Iraq, Iran),
  2001–2023, by marketing year: production as the sum of both crops, and yield as production over
  harvested area (`data/validation/usda_psd_wheat_barley.csv`). Jordan, a single cropland cell on
  the 1° grid, has enough cells at 0.25° to enter. Unlike the official FAOSTAT series, which has
  gaps in Libya, Iran and Iraq, the USDA series is complete. As a check, the same model is rerun on FAOSTAT figures marked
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
the model beats persistence by 0.18–0.21 at one month, 0.28–0.35 at three months and 0.33–0.39 at
six months in Brier skill (`outputs/tables/sensitivity_threshold.csv`).

**Against real harvests the picture is more modest.** I compared the forecast issued in January
for April with FAOSTAT wheat and barley yields in rain-fed countries, 2019–2023, keeping only
figures FAO marks as official (29 country-years). A higher drought probability goes with lower
yields (Spearman ρ = −0.43). January's own vegetation condition does slightly better (ρ = −0.49), so
for harvest losses the model adds nothing over current conditions in this sample. Twenty-nine
country-years cannot settle this either way. Until a longer test says otherwise, the forecasts are
best seen as early warning of vegetation stress, not yield forecasts
(`scripts/validate_yields.py`).

**A model built for harvests does much better.** Trained directly on harvests over 2002–2023, with
each year left out, the season-to-date model separates production losses from normal years with an
AUC of 0.78 at the end of January and 0.89 at the end of April (176 USDA country-years, 43 losses;
0.77 and 0.87 on the 148 official FAO country-years). Scored on yield the AUC is 0.68 and 0.81. The
difference is harvested area: on average about half of a production loss is area that was never
harvested, and in Tunisia and Iraq yield registers the bad years much less clearly (April AUC 0.82
and 0.71 for yield, 0.96 and 0.95 for production). Jordan is the weak point (0.62 for production):
its rain-fed barley is small and its losses erratic. Within-country standardisation matters because
the same VCI means different things in Morocco and in Iran.

**Choosing the model.** Ten families were compared on the same country-years: ridge, elastic net,
partial least squares and logistic regression, a support vector machine (RBF kernel), nearest
neighbours, random forest, extra trees, and gradient boosting with and without monotone
constraints. Each was given the five inputs above and a fuller set that adds SPEI-3, SPEI-12,
storage, February–April heat and humidity deficit, the 0.25° VCI and the 250 m seasonal peak. For
every left-out year, the hyperparameters of each family, the family and the input set were chosen
by five-fold cross-validation grouped by year on the remaining years, with labels, scaling and gap
filling refitted in each outer fold (`scripts/harvest_models.py`, `harvest_models.csv`).

By the end of April all twenty combinations score 0.82–0.90 on production losses, with 90%
intervals of about ±0.04; in January 0.73–0.81. The linear models are at the top in April (ridge,
logistic regression and partial least squares, 0.89–0.90). Gradient boosting edges ahead in
January (0.81), well within the intervals, and falls behind by April, most of all on yield. The
combination chosen on the inner folds scores lower than the fixed ridge model (0.85 in April, 0.68
in January) because the choice is unstable. An equal-weight blend of ridge, support vector machine
and random forest comes close to ridge alone (0.89 and 0.77). The ridge regression on the five core
inputs, fixed before this comparison, is therefore kept.

**Inputs are screened.** NDVI is masked with the MODIS quality band and single-month spikes are
removed (`src/mena_ew/quality.py`; details in the companion repository).

**Missing data.** A forecast cannot use what has not happened yet, and that rules out most
gap-filling methods. The companion repository benchmarks them for monitoring: a boosted model is
best for NDVI, linear interpolation for short GRACE gaps and EOFs with singular spectrum analysis
for long ones, but all three use later months. Here, NDVI gaps are filled from the same month in
neighbouring cells, and months that were filled are never scored as targets. For GRACE I compared
seven treatments that a live system could use, and two that look ahead, through the full model
(`scripts/missing_data_options.py`, `outputs/tables/missing_data_options.csv`).

![Treating missing GRACE months](../outputs/figures/missing_data_options.png)

| GRACE gaps | Usable live? | Validation 2016–18 | Test, 6 months |
|---|---|---|---|
| autoregressive forecast from past months (used) | yes | 0.234 | 0.28 |
| water-balance bridge, forward only | yes | 0.239 | 0.26 |
| repeat the last observed month | yes | 0.238 | 0.28 |
| leave empty (the trees handle it) | yes | 0.245 | 0.25 |
| EOFs regressed on climate | yes | 0.230 | 0.30 |
| boosted trees on climate | yes | 0.223 | 0.29 |
| interpolate gaps up to 2 months (earlier version) | no | 0.245 | 0.28 |
| interpolate all gaps | no | 0.242 | 0.29 |

Brier skill, mean of the 1-, 3- and 6-month leads, except the last column. The boosted trees here
use fixed settings rather than the tuned number of trees of the main run, so the scores differ
slightly from the main table. On the 0.25° grid the validation years prefer leaving the gaps empty
(0.245 against 0.234), while the test years rank that option last at six months (0.25 against
0.28): the treatments are too close for three years to decide. The choice was made on the 1° grid, on
the validation years and a rolling check that trained up to 2009, 2012 and 2015 and scored the three
years after each (`outputs/tables/missing_data_cv.csv`). There, the water-balance bridge led on
validation when run forward only but fell behind on the rolling check: with no observation to land
on, its path drifts. The autoregressive forecast was ahead of repeating the last month by a few
ten-thousandths on both checks, and it is the better-founded of the two: repeating the last value is
known to bias estimates when a series is trending, while autoregressive prediction is the
best-performing method for the GRACE mission gap in a recent comparison (Lecomte et al., 2024). On
the 0.25° test years it is again among the best treatments at six months.

One more lesson: my first attempt modelled the gaps with a quadratic trend fitted on 2002–2015.
Extrapolated to 2018, it ran away and cut six-month skill to 0.21. The trend is now linear
whenever a fit has to reach past its own data.

**Inputs were checked independently** in the companion repository. Drought indices were compared
with ERA5-Land, with an irrigation map, with USDA and FAOSTAT harvests over 2001–2023, and across GRACE
solutions and their uncertainties. See its [validation
section](https://github.com/Inesgas/mena-drought-risk-mapping#can-the-results-be-trusted).

This is an open, reproducible analysis, not a peer-reviewed or operational system.

## Seasonal climate forecasts

Most of the January skill comes from rain that has already fallen, so the obvious addition is a
forecast of the rain still to come. I took the ECMWF SEAS5 seasonal forecasts from the Copernicus
Climate Data Store (monthly ensemble means; system 51 for 2002–2016, system 5 for 2017–2020) and,
for each forecast month and cell, formed the rainfall anomaly expected over the next three and
five months and the temperature anomaly over the next three, standardised against 2002–2015
(`data/seas5_outlook_2002_2020.parquet`, given to each 0.25° cell from its 1° cell;
`scripts/seasonal_forecast_test.py`).

| Test | Without SEAS5 | With SEAS5 |
|---|---|---|
| Monthly forecast, validation 2016–18, 1 month | 0.488 | 0.489 |
| 3 months | 0.183 | 0.181 |
| 6 months | 0.031 | 0.027 |
| Harvest losses, January (AUC, 2002–2020) | 0.77 | 0.76 (rain) / 0.74 (rain and temperature) |
| Harvest losses, April | 0.88 | 0.87 / 0.87 |

The outlook leaves the validation scores unchanged at one and three months and worse at six, so it
is not used. On its own, the January outlook for February–April rainfall cannot separate
harvest-loss years from normal ones (AUC 0.41); the outlooks issued from February on carry some
signal (0.75–0.78), but nothing the observed season does not already provide. Winter rainfall over the region remains largely
unpredictable a season ahead.

## Why the grid is 0.25°

The system was first built on 1° cells. The test that moved it compares two forecasts of the same
0.25° targets: the 1° model, whose probability for a 1° cell is given to every 0.25° cell inside
it, and the same boosted trees (operational inputs, same settings) trained on the 0.25° grid. Both
learn from 2002–2015 for the validation years and from 2002–2018 for the test years, and both are
scored against each cell's own seasonal average (`scripts/fine_grid.py`, `fine_grid_skill.csv`).

| Lead | Period | 1° model | 0.25° model | Average | AUC, 1° | AUC, 0.25° |
|---|---|---|---|---|---|---|
| 1 month | validation 2016–18 | 0.32 | **0.50** | 0.46 | 0.83 | 0.90 |
| | test 2019–24 | 0.40 | 0.57 | 0.54 | 0.89 | 0.94 |
| 3 months | validation | 0.14 | **0.19** | 0.18 | 0.73 | 0.75 |
| | test | 0.30 | 0.33 | 0.34 | 0.84 | 0.86 |
| 6 months | validation | 0.00 | 0.03 | **0.03** | 0.63 | 0.62 |
| | test | 0.20 | 0.21 | 0.23 | 0.79 | 0.80 |

The validation years choose the 0.25° model at one and three months and the average of the two at
six (in bold). The test years confirm the choice at one and six months; at three months the average
edges ahead by 0.01. Scores are lower than those of the 1° system
on its own targets because a 25 km cell is a noisier target than the mean of sixteen. Six months
ahead the two grids are close: the skill there rests on slow, large-scale signals that the 1° grid
already captures.

## Onset warnings

`scripts/onset_warning.py`. The target, for a cell not in drought at the issue month, is drought in
any of the next one, three or six months (at least h−1 of those months observed). The models are
trained only on such cells. Their inputs are the operational ones plus signs that usually precede a
drought (`features.warning_signs`): distance of VCI above the drought line, its change and minimum
over three months, the share of the last twelve months in drought and the months since the last
one, one-month changes in soil moisture, SPEI-3 and storage, the share of the eight surrounding cells
already in drought and their VCI change, and the share of the year's rain that normally falls in
the window (2001–2015). Four variants (the operational inputs alone, with the warning signs, the same
with smaller and more regularised trees, and with climate modes added) were compared by the mean
Brier skill of three rolling folds and the validation years (`onset_model_choice.csv`); the one
with the warning signs and smaller trees was chosen at one and six months, the one with climate
modes at three. On every fold and window the chosen model beats the general forecast on cells out of
drought (`onset_skill.csv`; three-month window, test years: 0.31 against 0.28).

A country is in drought when 40% of its vegetated land is, and calm when it has been below that for
three months; only countries with at least five square degrees of vegetated land are scored. The
alert index for a calm country is the expected share of its vegetated land in drought within the
window: the onset model's probability for cells out of drought, the general forecast's for cells
already in it. For each window, the alert level and the model behind the alert (the general
forecast or the onset model) are set on 2016–2018 by maximising the Peirce skill score, the hit rate
minus the false-alarm rate (Peirce, 1884; Hanssen and Kuipers, 1965); the validation years chose
the onset model at one and six months and the general forecast at three (`onset_alerts.csv`). The
validation sample is small (87 calm country-months, with 21 onsets in the next month), so the alert
levels are uncertain, and only validation months whose window ends by December 2018 are used.
Maximising the Peirce score has a known side effect for rare events: it rewards hits and false alarms
symmetrically in rates, so for an event as uncommon as a national onset it settles on a low level and
accepts many false alarms (Ferro and Stephenson, 2011). That is the right trade for a first alert
that costs little, and the reason the confirmed warning below exists. For
each of the 34 onsets of 2019–2024, the warning time is the number of consecutive months before it
in which an alert covering it was on, using the shortest window that reaches it; the same count
before calm months that stayed calm for six more months measures how often the alert runs that long
without a drought to follow
(`onset_events.csv`, `onset_lead_summary.csv`). SEAS5 was tested inside the onset model on the
years it covers (2002–2020): it added 0.007–0.017 in Brier skill in the rolling folds of 2010–2015
but nothing on 2016–2020 (`onset_seas5_check.csv`).

## Confirmed warnings

`scripts/alert_tiers.py` applies one rule to the alerts already produced, with nothing refitted: a
*confirmed warning* is an alert that has been on for two issue months running, in the spirit of the
staged readiness and activation triggers of anticipatory-action systems (Guimarães Nobre et al.,
2024) (`alert_tiers.csv`,
`alert_tiers_lead.csv`).

| Window | Signal | Validation 2016–18: caught / calm with signal | Test 2019–24: caught / calm with signal / followed by drought |
|---|---|---|---|
| 1 month | alert | 86% / 15% | 77% / 19% / 35% |
| 1 month | confirmed | 14% / 0% | 44% / 8% / 44% |
| 3 months | alert | 82% / 16% | 91% / 25% / 62% |
| 3 months | confirmed | 43% / 3% | 61% / 15% / 65% |
| 6 months | alert | 83% / 17% | 89% / 42% / 67% |
| 6 months | confirmed | 53% / 0% | 68% / 28% / 70% |

Confirmation cuts the share of calm months with a signal by a third to a half, at the cost of
catching fewer onsets and catching them a month later. Before calm months that stayed calm for six
more months, a confirmed warning was on in under 1% of cases (against 8% for the alert), and it was
on at least two months before 26% of onsets. Requiring agreement between windows instead (an alert
in both the one- and three-month windows) changed nothing, because the windows rarely disagree.
For the national triggers of the monthly forecast, two months above the threshold lowers Tunisia's
false-alarm ratio from 6% to 2% but leaves Syria's near 50% (`country_triggers.csv`, column
`rule`).

## A false-alarm budget

Alert levels set on the validation years (the 1 − budget quantile of the onset index in months
with no onset ahead, which is split conformal prediction) are compared with levels updated online
by adaptive conformal inference in its quantile-tracking form (Gibbs and Candès, 2021;
Angelopoulos et al., 2023): after each month whose outcome is known,
the level moves by η × (false-alarm share − budget). Outcomes are known only once the warning
window has passed, so each update is applied with that delay. With T test months the long-run
false-alarm rate stays within (range + η)/(ηT) of the budget for any sequence of forecasts and
outcomes; the onset index lies in [0, 1], so the range is 1. η = 1/√T was fixed before looking at
the test results (T = 71 issue months for the national alerts, 60 for the cell forecasts). With
these values the bound is 0.13 for the national alerts and 0.14 for the cells: the guarantee is
real but loose over six years, and the close agreement in the tables is an empirical result, not a
consequence of the bound. The delay of one to six months adds to the bound in proportion to the
delay. The closest drought work, Foo and Chang (2026), calibrates a sequential warning statistic to
a target average run length on past climatology and gives no guarantee when seasons shift.

National onset alerts share one level across countries. Cell forecasts (blend, calibrated) get one
level per country with at least 200 calm cell-months in 2019 and 20 cells; the level starts from
2019 and is adapted over 2020–2024.

| Window | Budget | Fixed: false alarms / onsets caught | Adaptive: false alarms / onsets caught |
|---|---|---|---|
| 1 month | 5% | 8.0% / 58.8% | 4.4% / 50.0% |
| 1 month | 10% | 15.1% / 76.5% | 10.0% / 70.6% |
| 1 month | 20% | 19.9% / 79.4% | 19.1% / 79.4% |
| 3 months | 5% | 6.1% / 36.4% | 4.6% / 28.4% |
| 3 months | 10% | 11.7% / 59.1% | 8.1% / 55.7% |
| 3 months | 20% | 22.8% / 75.0% | 17.3% / 67.0% |
| 6 months | 5% | 9.7% / 52.9% | 6.2% / 30.0% |
| 6 months | 10% | 17.2% / 68.6% | 9.7% / 42.9% |
| 6 months | 20% | 45.5% / 91.4% | 19.3% / 48.6% |

Cell forecasts, 10% budget, mean (worst country) false-alarm rate: 1 month 18.6% (34.2%) fixed,
11.6% (16.8%) adaptive; 3 months 24.7% (54.4%) and 13.1% (20.4%); 6 months 21.8% (50.4%) and 12.1%
(19.3%). The adaptive level costs hits: 79% to 71% one month ahead, 59% to 41% three months ahead.

Script: `scripts/false_alarm_control.py`.

## Inputs a live system can use

TerraClimate, the source of reference evapotranspiration, soil moisture, maximum temperature, VPD
and PDSI in the main run, is published once a year. `scripts/live_inputs.py` rebuilds those inputs
from ERA5-Land (Muñoz-Sabater et al., 2021), available about five days after each month: Hargreaves reference evapotranspiration
from its temperatures (Hargreaves and Samani, 1985), soil moisture from its top two layers (0–28
cm, weighted by depth), its monthly maximum temperature; VPD and PDSI are dropped. Everything else,
including the splits and the purge, is unchanged, and both versions are fitted the same way
(`live_inputs_skill.csv`).

| Lead | TerraClimate | ERA5-Land | AUC, TerraClimate | AUC, ERA5-Land |
|---|---|---|---|---|
| 1 month | 0.603 | 0.606 | 0.934 | 0.935 |
| 3 months | 0.399 | 0.406 | 0.857 | 0.861 |
| 6 months | 0.286 | 0.291 | 0.796 | 0.803 |

*Boosted trees with memory and storage, test years 2019–2024.*

The forecast does not need TerraClimate. With ERA5-Land, CHIRPS (final product within about three
weeks), MODIS NDVI and GRACE lagged by two months, it can be issued about three weeks after each
month.

## The greening baseline

The VCI target removes each cell's linear NDVI trend fitted on 2001–2015 and extends that trend into
2016–2024. Where the land greened before 2015, the extended baseline keeps rising, so later years
read as drier than against a fixed baseline: in a random sample of 800 cells, 88% of Morocco's test
cell-months are in drought, against 80% with the baseline held at its 2015 level and 61% with no
detrending. Because seasonal
climatology from 2002–2015 then underestimates the test-year drought rate, scores measured against
it also benefit. `python scripts/live_inputs.py baseline` refits the model with the baseline held at
its 2015 level (`baseline_check_skill.csv`): the regional drought rate in the test years falls from
46% to 39%, the Brier skill score from 0.603, 0.399 and 0.286 to 0.588, 0.370 and 0.233, and the gain
over persistence from 0.19, 0.34 and 0.38 to 0.20, 0.32 and 0.35. The skill is real; about a fifth
of the six-month score depends on how the baseline is extended.

## Other inputs and models tested

Each was added to the operational inputs on the 1° grid and judged on the validation years and the
rolling three-fold check; none is used in the monthly forecast.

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
| Grid and GRACE scale | 0.25° cells; GRACE kept at its native scale and given to each cell from its 1° cell | GRACE mascons resolve about 3° (Save et al., 2016) | Finer storage would be invented, not measured |
| Onset alerts | Model trained only on cells out of drought; alert level and model set on validation by the Peirce skill score | Hit rate minus false-alarm rate (Peirce, 1884; Hanssen and Kuipers, 1965) | Alerts are judged against calm months, not only against hits |
| Missing inputs in the models | Boosted trees route missing values natively; the random forest fills them with training medians inside the pipeline | Sparsity-aware split finding (Chen and Guestrin, 2016) | — |
| Avoiding leakage | Every scaling, trend and trait fitted on 2001–2015; training rows whose outcome falls in a later period dropped; harvest folds refit everything without the year predicted | Kaufman et al. (2012); Kapoor and Narayanan (2023) | — |
| Data splits and model choice | Train, validation, test in time order; model chosen on validation, test scored once | Standard practice for forecast evaluation (Hastie et al., 2009), and for machine-learning forecasts of agricultural drought (Gallear et al., 2025) | Three validation years are few; secondary choices are checked with a rolling three-fold test |
| Combining models | Weighted average of boosted trees and random forest, weight set on validation years | Forecast combination (Bates and Granger, 1969; Clemen, 1989) | — |
| Verification | Brier skill against climatology and persistence, reliability, ROC and precision-recall | Wilks (2011) | — |
| Value for decisions | Relative economic value over cost-loss ratios | Richardson (2000) | — |
| Confidence intervals | Two-way bootstrap over 2° tiles and test years; whole years for harvests | Resampling for spatially correlated fields (Wilks, 1997) | Resampling single cells, as in an earlier version, gave intervals five to ten times too narrow |
| Recalibration | Platt scaling refitted each year on the deployed model's last three years | Sliding-window post-processing (Gneiting et al., 2005); forests need recalibration (Niculescu-Mizil and Caruana, 2005) | Corrections fitted once on the validation years failed on the drier test years |
| Alert levels and tiers | Peirce-optimal level for the first alert; two months running for a confirmed warning | Peirce (1884); behaviour of verification scores for rare events (Ferro and Stephenson, 2011); staged anticipatory triggers (Guimarães Nobre et al., 2024) | — |
| Live inputs | ERA5-Land in place of TerraClimate, Hargreaves reference evapotranspiration | Muñoz-Sabater et al. (2021); Hargreaves and Samani (1985) | VPD and PDSI dropped |
| Blend with persistence | Logistic regression of the model's log-odds and current drought state, fitted out of sample | Logistic recalibration of probability forecasts (Wilks, 2011) | Fitted per country where data allow |
| Importance | Permutation importance of groups of related inputs | Breiman (2001); grouped importance (Gregorutti et al., 2017) | — |
| Transferability | Each country left out of training in turn | Spatial block cross-validation (Roberts et al., 2017) | — |
| Harvest losses | Production and yield departures from a log-linear trend; nested leave-one-year-out; ten model families | Lu et al. (2017) for detrending; Meroni et al. (2021) for nested leave-one-year-out on national grain yields and the strength of simple benchmarks | Production is preferred to yield because failed rain-fed fields are not harvested (JRC, 2021) |

## Limits

* Six test years, with a long Maghreb drought in the middle, are a short record for judging rare
  events. The country results rest on a few dozen months each.
* The monthly drought target is a vegetation index, not crop yields. The harvest model is tested on
  eight countries and 43 loss years; triggers tied to money would need a longer record and
  sub-national production data.
* The onset alert rests on 34 national onsets in six test years. It raises alerts in about one
  calm month in five at the one-month level; the confirmed warning in about one in twelve.
* The models use observed conditions only. Seasonal climate forecasts were tested and did not
  help (see *Seasonal climate forecasts* above).
* The main run uses TerraClimate, which is published yearly; the near-real-time version with
  ERA5-Land scores the same (see *Inputs a live system can use*).
* Model choices between near-equal candidates rest on three validation years. The tile-and-year
  bootstrap shows how wide the uncertainty is; differences below about 0.01 in Brier skill should
  not be read as real.
* In Syria after 2012, part of the vegetation loss reflects farmland abandoned during the
  conflict.

## Repository contents

The input tables in `data/` come from Google Earth Engine, exported as in
`notebooks/earth_engine_export_025.ipynb`; the earlier 1° inputs in `data/grid_1deg/` come from the
notebooks in the [risk-mapping repository](https://github.com/Inesgas/mena-drought-risk-mapping).

```
src/mena_ew/
    indices.py     SPEI, SPI and detrended VCI, standardised per cell and calendar month
    features.py    issue-month features, drought memory, GRACE storage with reporting latency,
                   warning signs for the onset model
    grid.py        grid geometry (cell size, cell area)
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
scripts/onset_warning.py
scripts/live_inputs.py
scripts/alert_tiers.py
scripts/false_alarm_control.py
```

## References

* Angelopoulos, A. N., Candès, E. J., Tibshirani, R. J. (2023). Conformal PID control for time
  series prediction. *Advances in Neural Information Processing Systems*, 36.
* Bates, J. M., Granger, C. W. J. (1969). The combination of forecasts. *Operational Research
  Quarterly*, 20(4), 451–468.
* Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
* Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of the
  22nd ACM SIGKDD Conference*, 785–794.
* Clemen, R. T. (1989). Combining forecasts: a review and annotated bibliography. *International
  Journal of Forecasting*, 5(4), 559–583.
* Ferro, C. A. T., Stephenson, D. B. (2011). Extremal dependence indices: improved verification
  measures for deterministic forecasts of rare binary events. *Weather and Forecasting*, 26,
  699–713.
* Foo, H.-M., Chang, Y.-C. I. (2026). Small-area precipitation forecasting and drought–flood early
  warning with reverse-martingale regularized recurrent networks. arXiv:2605.26401.
* Gallear, Valadares Galdos, Zeri and Hartley (2025). Evaluation of machine learning approaches
  for large-scale agricultural drought forecasts. *Natural Hazards and Earth System Sciences*, 25,
  1521. https://doi.org/10.5194/nhess-25-1521-2025
* Gibbs, I., Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in
  Neural Information Processing Systems*, 34.
* Gneiting, T., Raftery, A. E., Westveld, A. H., Goldman, T. (2005). Calibrated probabilistic
  forecasting using ensemble model output statistics and minimum CRPS estimation. *Monthly Weather
  Review*, 133, 1098–1118.
* Gregorutti, B., Michel, B., Saint-Pierre, P. (2017). Correlation and variable importance in random
  forests. *Statistics and Computing*, 27, 659–678.
* Guimarães Nobre, G., Towner, J., Nhantumbo, B., et al. (2024). Ready, Set & Go! An anticipatory
  action system against droughts. *Natural Hazards and Earth System Sciences*, 24, 4661.
  https://doi.org/10.5194/nhess-24-4661-2024
* Hanssen, A. W., Kuipers, W. J. A. (1965). On the relationship between the frequency of rain and
  various meteorological parameters. *Mededelingen en Verhandelingen*, 81, Royal Netherlands
  Meteorological Institute.
* Hargreaves, G. H., Samani, Z. A. (1985). Reference crop evapotranspiration from temperature.
  *Applied Engineering in Agriculture*, 1(2), 96–99.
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
* Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., et al. (2021). ERA5-Land: a state-of-the-art
  global reanalysis dataset for land applications. *Earth System Science Data*, 13, 4349–4383.
* Niculescu-Mizil, A., Caruana, R. (2005). Predicting good probabilities with supervised learning.
  *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.
* Peirce, C. S. (1884). The numerical measure of the success of predictions. *Science*, 4(93),
  453–454.
* Richardson, D. S. (2000). Skill and relative economic value of the ECMWF ensemble prediction
  system. *Quarterly Journal of the Royal Meteorological Society*, 126.
* Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with
  temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913–929.
* Save, H., Bettadpur, S., Tapley, B. D. (2016). High-resolution CSR GRACE RL05 mascons. *Journal of
  Geophysical Research: Solid Earth*, 121, 7547–7569.
* Vicente-Serrano, S. M., Beguería, S., López-Moreno, J. I. (2010). A multiscalar drought index
  sensitive to global warming: the SPEI. *Journal of Climate*, 23(7).
* Wilks, D. S. (1997). Resampling hypothesis tests for autocorrelated fields. *Journal of
  Climate*, 10, 65–82.
* Wilks, D. S. (2011). *Statistical Methods in the Atmospheric Sciences*, 3rd ed. Academic Press.

Data: MODIS, CHIRPS, TerraClimate and GRACE/GRACE-FO through Google Earth Engine; map outlines
from Natural Earth (public domain).

Dr. Ines Gasmi · [ines-gasmi.netlify.app](https://ines-gasmi.netlify.app)
