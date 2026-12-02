# Forecasting agricultural drought in the Middle East and North Africa

Forecasts of vegetation drought one, three and six months ahead, and for the spring crop window a
season ahead, for the farmland and rangeland of the Middle East and North Africa. They are built
from satellite and climate data for 2001–2024, tested on years the models never saw, and judged by
what matters for early action: lead time, reliability, value for decisions, and whether they work
where data are scarce.

![Drought outlook issued from December 2024 data](outputs/figures/outlook.png)

## Key findings

* **The outlook issued from December 2024 data flagged Syria early.** It put 85% of Syria's
  vegetated land at likely drought by March 2025, along with nearly all of Algeria and Morocco.
  Syria went on to its worst drought in over four decades ([FAO,
  2025](https://www.fao.org/syria/news/details/fao-and-the-ministry-of-emergency-and-disaster-management-join-efforts-to-address-syria-s-worst-drought-in-over-four-decades/en)).
* **Some droughts were visible six months ahead.** The onsets in Tunisia in August 2020 and in
  Syria in October 2022 were both given better-than-even odds six months before they began.
* **The probabilities can be taken at face value.** When the forecast says 70%, drought follows
  about 70% of the time (calibration error 0.02–0.07, against 0.14–0.26 for persistence).
* **A season ahead for the crops.** Issued in January for March–April, the forecast caught 75% of
  Morocco's drought seasons since 2003, 70% of Tunisia's with no false alarm, and 88% of Syria's,
  with fewer false alarms than simply extrapolating current conditions.
* **Harvest losses are flagged a month or two before harvest.** By the end of April the season so
  far separates years of 15% or greater wheat and barley production losses from normal years with
  a ROC AUC of 0.93 (0.79 already in January). Measured on yield alone the same losses look much
  less predictable, because about 43% of the shortfall is fields that were never harvested.
* **It works in countries it has never seen.** Trained without a country, the model keeps almost
  all its skill there (Morocco 0.72 instead of 0.73, Tunisia 0.45 instead of 0.46), which matters
  for countries with little ground data.
* **Blending with current conditions helps where droughts last.** Learning country by country when
  to trust the model and when to trust "same as now" raises six-month skill from 0.19 to 0.24 in a
  like-for-like test, with the largest gains in Morocco, Algeria and Yemen.
* **Irrigation is the limit.** Six-month skill falls from 0.45 on mostly rain-fed land to 0.14
  where irrigation keeps vegetation green, and weather-based triggers should not be used for Egypt
  or Saudi Arabia.

## Seeing droughts coming

![Case studies](outputs/figures/case_studies.png)

Each line is a forecast made one, three or six months before the month on the axis. Morocco was in
drought almost continuously from 2020, and the forecasts stayed high throughout. In Syria and Iraq
the forecast for November 2021 made six months earlier stood at 44–46%, close to but below even
odds; the October 2022 onset in Syria and the August 2020 onset in Tunisia were both above it.
Short, isolated dry spells were mostly missed at long leads.

## Skill and lead time

Brier skill score against the seasonal average (1 = perfect, 0 = no better), test years 2019–2024:

| Lead | Persistence | Logistic | Boosted trees | + drought memory | + memory + GRACE storage | Random forest, same inputs |
|---|---|---|---|---|---|---|
| 1 month | 0.44 | 0.58 | 0.62 | 0.63 | **0.63** | 0.62 |
| 3 months | 0.13 | 0.35 | 0.40 | 0.42 | **0.43** | 0.43 |
| 6 months | −0.04 | 0.18 | 0.23 | 0.28 | 0.24 | **0.28** |

In bold, the model the validation years 2016–2018 chose for each lead, the one used everywhere
below. A tuning check over 16 boosted-tree settings, a random forest, extra trees and a spline
logistic regression confirmed the boosted trees at one and three months; at six months the random
forest did best on the validation years and also on the test years (AUC 0.81 against 0.78).

![How far ahead drought can be forecast](outputs/figures/skill_horizon_map.png)

Of the 216 cells that can be scored, 105 have useful skill six months ahead, most of them in Iran,
Sudan, Mauritania, Morocco and Algeria. Assuming that next month will look like this month is no
better than the seasonal average at six months; the best model keeps 28% of the possible
improvement over it.

## A season ahead for the crop window

![Spring crop window](outputs/figures/crop_season.png)

Wheat and barley in the rain-fed Maghreb and Fertile Crescent depend on March and April. Forecasts
for that window, issued from October to February and tested by leaving each year out in turn
(2003–2024), have skill from December onward (Brier skill 0.18 in December, 0.26 in January, 0.43
in February), when extrapolating current conditions does worse than the seasonal average. As
country triggers they catch most drought seasons in the Maghreb and Syria with few false alarms.

For harvests the season is followed month by month. Rain so far, the water balance and
cropland-only greenness at 250 m, each measured against the country's own record, separate years
when wheat and barley production fell 15% or more below trend from normal years with a ROC AUC of
0.79 by the end of January, 0.84 in February, 0.87 in March and 0.93 by the end of April, a month
or two before harvest (126 official country-years, harvests 2002–2023, each year left out in turn). By April it is 0.95
or higher in Morocco, Algeria, Tunisia and Syria, 0.84 in Iraq and 0.81 in Iran.

Production is the right measure here, not yield. In the years production fell that far, about 43%
of the shortfall on average was harvested area: fields sown and then grazed or abandoned, which a
yield figure never records. Scored on yield the same model reaches 0.80 by April.

The model is a ridge regression on five inputs, and a more flexible one does not beat it. Ten model
families (linear, kernel, nearest-neighbour and tree ensembles, including gradient boosting
constrained so that wetter or greener conditions can only lower the risk) were tuned and compared
in a nested test that never saw the year being predicted. All score within the uncertainty of one
another, 0.87–0.93 by April. Letting the training years pick the winner does worse (0.87), because
with 126 country-years the winner changes from year to year. The skill is in the inputs and in
measuring production, not in the algorithm.

![Ten model families](outputs/figures/harvest_models.png)

## Can the probabilities be trusted?

![Calibration](outputs/figures/calibration.png)

A forecast that says 30% should be followed by drought about three times in ten. The forecasts are
well calibrated at every lead, which means a threshold chosen for action means what it says.

## What the forecast relies on

![Importance](outputs/figures/importance.png)

Current vegetation condition carries most of the skill at short leads. At six months, what is
known about each place (how long its vegetation remembers a dry spell and whether it usually stays
green) and the time of year do about 30% of the work on irrigated land. Water storage from GRACE
carries about a tenth of the skill at three and six months.

## Countries the model has never seen

![Transferability](outputs/figures/transferability.png)

Each country with enough vegetated land was removed from training in turn. The loss of skill is
small almost everywhere, larger in Saudi Arabia, probably because its irrigated pivots behave like
nowhere else. The approach can be extended to countries with little ground data.

## Fixing the weak points

![Fixing the weak points](outputs/figures/improvements.png)

* **Blending with "same as now" where it is hard to beat.** In long, stable droughts such as the
  Maghreb's since 2020, or where vegetation barely changes, as in Yemen, simply assuming nothing
  changes is a strong forecast. Learning, country by country from nine out-of-sample years
  (2010–2018), how much to trust the model and how much to trust current conditions raises
  six-month skill across the region from 0.19 to 0.24 (scored against the 2002–2018 climatology,
  so not directly comparable with the main table). It lifts Morocco from 0.42 to 0.70, Algeria from
  0.57 to 0.76 and Yemen from 0.31 to 0.54; elsewhere it changes little.
* **Telling the model where land is irrigated.** Adding the mapped irrigated share and how green a
  place stays in its dry season helps most in countries the model has never seen: Yemen rises from
  0.42 to 0.55 and Saudi Arabia from 0.39 to 0.44 three months ahead. Sudan and Egypt lose a
  little, so the gain is real but uneven.
* **Following the season to harvest.** A harvest model that adds up the season so far (rain
  since September, water balance, soil moisture and cropland greenness at 250 m every 16 days,
  each against its own country's record) and is scored on production rather than yield lifts the
  harvest-loss AUC from 0.70 to 0.79 in January and from 0.78 to 0.93 by April.

## Value for decisions

![Economic value](outputs/figures/economic_value.png)

For an agency whose early action costs a fifth of the loss it avoids, the one-month forecast
delivers 55% of the value of a perfect forecast and the three-month forecast 34%. Acting on
persistence at three months loses money. Country triggers three months ahead (a country is in
drought when at least 40% of its vegetated land is; the trigger fires above 0.5):

| Country | Drought months caught | False alarms |
|---|---|---|
| Morocco | 100% | 0% |
| Algeria | 100% | 0% |
| Tunisia | 87% | 13% |
| Mauritania | 54% | 14% |
| Iraq | 50% | 33% |
| Libya | 39% | 17% |
| Syria | 38% | 58% |
| Iran | 33% | 40% |

## How far the results can be trusted

* **A clean test.** All scores come from years held out of training, with every input fitted on
  2001–2015. Six test years with a long Maghreb drought in the middle is a short record, so
  confidence intervals and the 22-season crop-window test are reported alongside.
* **Holds across drought definitions.** The gain over persistence holds for drought thresholds
  from mild to severe.
* **Harvest losses are flagged before harvest.** The AUC rises from 0.79 in January (90% interval
  0.73–0.86) to 0.93 in April (0.88–0.97), with whole years resampled. Six countries and 37 loss
  years are a small sample, and January skill rests mostly on rain already fallen; seasonal rainfall
  forecasts (ECMWF SEAS5) are the next addition.
* **Storage data are still unproven at long leads.** GRACE helps at three months but not at six
  once its gaps are handled without using future data.

Set-up, missing-data treatment, sensitivity tests and limits: [docs/methods.md](docs/methods.md).

## Data

Built from MODIS NDVI, CHIRPS rainfall, TerraClimate and GRACE/GRACE-FO, exported from Google
Earth Engine. Inputs, code and outputs are in this repository (`data/`, `src/`, `scripts/`,
`outputs/`).

The monitoring side, including the map of where irrigation hides drought and the water-storage
ledger, is in [mena-drought-risk-mapping](https://github.com/Inesgas/mena-drought-risk-mapping).

## References

* Kogan, F. N. (1995). Application of vegetation index and brightness temperature for drought
  detection. *Advances in Space Research*, 15(11).
* Richardson, D. S. (2000). Skill and relative economic value of the ECMWF ensemble prediction
  system. *Quarterly Journal of the Royal Meteorological Society*, 126.
* Vicente-Serrano, S. M., Beguería, S., López-Moreno, J. I. (2010). A multiscalar drought index
  sensitive to global warming: the SPEI. *Journal of Climate*, 23(7).

Further references are listed in [docs/methods.md](docs/methods.md).

Ines Gasmi · [ines-gasmi.netlify.app](https://ines-gasmi.netlify.app)
