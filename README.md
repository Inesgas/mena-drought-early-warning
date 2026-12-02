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
* **The 2021–22 droughts in Syria and Iraq were visible six months ahead.** The forecast made in
  May 2021 already gave better-than-even odds of the drought that set in that November.
* **The probabilities can be taken at face value.** When the forecast says 70%, drought follows
  about 70% of the time (calibration error 0.02–0.04, against 0.14–0.26 for persistence).
* **A season ahead for the crops.** Issued in January for March–April, the forecast caught 75% of
  Morocco's drought seasons since 2003, 70% of Tunisia's with no false alarm, and 88% of Syria's,
  with fewer false alarms than simply extrapolating current conditions.
* **It works in countries it has never seen.** Trained without a country, the model keeps almost
  all its skill there (Morocco 0.72 instead of 0.73, Tunisia 0.45 instead of 0.46), which matters
  for countries with little ground data.
* **Blending with current conditions doubles six-month skill.** Learning country by country when
  to trust the model and when to trust "same as now" nearly doubles six-month skill in a
  like-for-like test (0.11 to 0.21), with the largest gains in Morocco, Algeria and Yemen.
* **Irrigation is the limit.** Six-month skill falls from 0.44 on mostly rain-fed land to 0.13
  where irrigation keeps vegetation green, and weather-based triggers should not be used for Egypt
  or Saudi Arabia.

## Seeing droughts coming

![Case studies](outputs/figures/case_studies.png)

Each line is a forecast made one, three or six months before the month on the axis. Morocco was in
drought almost continuously from 2020, and the forecasts stayed high throughout. In Syria and Iraq
the onset of the 2021–22 drought was forecast six months ahead; in Tunisia the August 2020 onset
was too. Short, isolated dry spells were mostly missed at long leads.

## Skill and lead time

Brier skill score against the seasonal average (1 = perfect, 0 = no better), test years 2019–2024:

| Lead | Persistence | Logistic | Boosted trees | + drought memory | + memory + GRACE storage |
|---|---|---|---|---|---|
| 1 month | 0.44 | 0.58 | 0.62 | 0.63 | 0.63 |
| 3 months | 0.13 | 0.35 | 0.40 | 0.42 | 0.43 |
| 6 months | −0.04 | 0.18 | 0.23 | 0.28 | 0.24 |

![How far ahead drought can be forecast](outputs/figures/skill_horizon_map.png)

Of the 216 cells that can be scored, 95 have useful skill six months ahead, most of them in Iran,
Mauritania, Morocco, Algeria and Sudan. Assuming that next month will look like this month is no
better than the seasonal average at six months; the best model keeps 28% of the possible
improvement over it.

## A season ahead for the crop window

![Spring crop window](outputs/figures/crop_season.png)

Wheat and barley in the rain-fed Maghreb and Fertile Crescent depend on March and April. Forecasts
for that window, issued from October to February and tested by leaving each year out in turn
(2003–2024), have skill from December onward (Brier skill 0.18 in December, 0.26 in January, 0.43
in February), when extrapolating current conditions does worse than the seasonal average. As
country triggers they catch most drought seasons in the Maghreb and Syria with few false alarms.
For harvest losses themselves the forecast is no better than current conditions (ROC AUC 0.71 in
January for both), so it warns of crop stress rather than predicting yields.

## Can the probabilities be trusted?

![Calibration](outputs/figures/calibration.png)

A forecast that says 30% should be followed by drought about three times in ten. The forecasts are
well calibrated at every lead, which means a threshold chosen for action means what it says.

## What the forecast relies on

![Importance](outputs/figures/importance.png)

Current vegetation condition carries most of the skill at short leads. At six months, what is
known about each place (how long its vegetation remembers a dry spell and whether it usually stays
green) does about a quarter of the work on irrigated land. Water storage from GRACE matters at
three months and not at six.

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
  (2010–2018), how much to trust the model and how much to trust current conditions nearly doubles
six-month skill across the region (Brier skill 0.11 to 0.21, scored against the 2002–2018
climatology, so lower than in the main table). It lifts Morocco from 0.33 to 0.64, Algeria from
0.41 to 0.73 and Yemen from 0.22 to 0.53; elsewhere it changes little.
* **Telling the model where land is irrigated.** Adding the mapped irrigated share and how green a
  place stays in its dry season helps most in countries the model has never seen: Yemen rises from
  0.42 to 0.55 and Saudi Arabia from 0.39 to 0.44 three months ahead. Sudan and Egypt lose a
  little, so the gain is real but uneven.
* **Cropland only, at 250 m, every 16 days.** Greenness measured on cropland alone (ESA
  WorldCover) tracks harvests better than the 1° index from March onward (Spearman ρ 0.49 against
  0.43 at the end of March). By the end of March, two to three months before harvest, it separates
  loss years from normal years with an AUC of 0.76. In January it adds nothing: the rain that
  decides the harvest has not fallen yet, which is why seasonal rainfall forecasts are the next
  step.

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
* **Harvests are seen early, not predicted in January.** Harvest losses become visible from space
  by the end of March, two to three months before harvest. In January the forecast does no better
  than current conditions; seasonal rainfall forecasts (ECMWF SEAS5) are the next addition.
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
