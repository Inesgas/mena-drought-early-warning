# Seeing drought coming in the Middle East and North Africa

### Forecasts of agricultural drought one to six months ahead, tested on years the models never saw

In December 2024, the satellite record already showed that something was badly wrong in Syria.
Run on that month's data, the forecast in this repository put 85% of the country's vegetated land at
likely drought by March 2025. Over the following months, Syria went through what FAO called its
worst drought in more than four decades
([FAO, 2025](https://www.fao.org/syria/news/details/fao-and-the-ministry-of-emergency-and-disaster-management-join-efforts-to-address-syria-s-worst-drought-in-over-four-decades/en)).

That is the point of an early warning: to give governments, farmers and aid agencies a few months
to act before crops fail and herds have to be sold. This project builds such forecasts for the
farmland and rangeland of the Middle East and North Africa from 24 years of satellite and climate
data, and tests them as strictly as possible. Every score below comes from years the models never
saw during training, and every forecast uses only the data a forecaster would actually have had on
the day.

![Drought outlook issued from December 2024 data](outputs/figures/outlook.png)

## What the forecasts can do

**They track drought months ahead, and they know how sure they are.** One month ahead, the
forecast removes 63% of the error of a seasonal-average guess; three months ahead, 44%; six months ahead, 29%. Its probabilities can be taken at face value: when it says 70%, drought follows about
70% of the time.

**They work a season ahead for the crops.** Issued in January for the decisive March–April window,
the forecast caught 75% of Morocco's drought seasons since 2003 with one false alarm in ten, and
88% of Syria's.

**They flag harvest losses before the harvest.** By the end of April, a month or two before the
grain is in, the model picks out years of 15% or greater wheat and barley losses with a ROC AUC of
0.94 (0.81 already in January). The key was to measure losses as production, not yield: in a
drought, about half of the shortfall is fields that were sown but never harvested.

**They transfer to countries they have never seen.** A model trained without Morocco still scores 0.72 there, slightly more than one trained with it (0.71). That matters for countries with little ground data.

**Their limit is irrigation.** Six months ahead, skill is 0.46 on mostly rain-fed land and 0.14 where irrigation keeps vegetation green. Weather-based triggers are not a good idea for Egypt or
Saudi Arabia.

## How the forecasts work

A cell of the 1° grid is in *vegetation drought* when its Vegetation Condition Index falls below
0.35, the threshold used operationally in East Africa (Kogan, 1995; Klisch and Atzberger, 2016),
after removing the region's long-term greening. Each month, the model looks at what is known on the
ground (current vegetation, rainfall and evaporative demand over the past 1 to 12 months, soil
moisture, heat) and asks how likely drought is one, three and six months later.

Two additions give the models more to work with. The first is a *drought memory* for each place:
how long its vegetation takes to respond to a dry spell, and how often it stays green regardless.
The second is *water storage* from the GRACE satellites, which weigh the water held in soils,
aquifers and reservoirs.

The data are split strictly in time. Models learn from 2002–2015. The years 2016–2018 are used to
choose between models and settings. The years 2019–2024 are held back for the final test and
scored once. A forecast is only useful if it beats two simple rivals: the seasonal average, and
*persistence*, which assumes next month will look like this one.

## The forecasts in action

![Case studies](outputs/figures/case_studies.png)

Each line is a forecast made one, three or six months before the month on the axis. Morocco was in
drought almost continuously from 2020, and the forecasts stayed high throughout: once a drought is
under way, the model carries it forward well.

Onsets are the hard part. In 2019–2024 a country's drought share crossed 40% after three quieter
months 52 times, and the forecast issued a month before had reached even odds only three times. A
few onsets crossed 50% at a longer lead (Tunisia in August 2020 and Syria in October 2022, six
months ahead), but the shorter-lead forecasts for the same months stayed below it, so these are
near misses rather than clean warnings. Syria and Iraq's November 2021 onset sat at 42–49% at
every lead. The first month of a drought is mostly decided by rain that has not yet fallen, which
no input here can see.

## Skill, lead by lead

Brier skill score on the test years 2019–2024 (1 is perfect; 0 is no better than the seasonal
average):

| Lead | Persistence | Logistic regression | Boosted trees | + drought memory | + memory + storage | Random forest, same inputs | Blend of the two |
|---|---|---|---|---|---|---|---|
| 1 month | 0.44 | 0.58 | 0.62 | 0.63 | **0.63** | 0.62 | 0.63 |
| 3 months | 0.13 | 0.35 | 0.40 | 0.42 | 0.43 | 0.43 | **0.44** |
| 6 months | −0.04 | 0.18 | 0.23 | 0.28 | 0.30 | 0.28 | **0.29** |

The model in bold at each lead is the one the validation years chose, and the one used everywhere
below. At three and six months it is a weighted blend of the boosted trees and the random forest,
the weights also set on the validation years: averaging two models that make different mistakes
gives a steadier forecast than either alone. Each addition pays for itself. Drought memory adds most at six months; water storage adds
at three and six months, once its data gaps are covered by a forecast from past months rather than
interpolation. At six months, persistence is already worse than guessing the seasonal average,
while the best models keep more than a quarter of the possible improvement.

![Forecast skill](outputs/figures/forecast_skill.png)

![How far ahead drought can be forecast](outputs/figures/skill_horizon_map.png)

Of the 216 cells that can be scored, 103 have useful skill six months ahead, most of them in Iran,
Sudan, Mauritania, Morocco and Algeria.

## Sharper maps at 0.25°

A 1° cell is about 100 km across. It can hold a green irrigated valley, a dry plateau and a
mountain range, and the 1° forecast gives them all the same number. So I exported the same inputs
again on a 0.25° grid (4,325 land cells, sixteen to each 1° cell) and trained the same model on it.
The comparison is like for like: both models forecast the same fine cells, learn from the same years
and are scored against each fine cell's own seasonal average.

| Lead | 1° model | 0.25° model | Average of the two |
|---|---|---|---|
| 1 month | 0.39 | **0.54** | 0.52 |
| 3 months | 0.27 | 0.31 | **0.31** |
| 6 months | 0.13 | 0.15 | **0.16** |

*Brier skill score on the test years 2019–2024, at 0.25°. In bold: the choice made on the validation
years 2016–2018, which pointed the same way.*

The finer grid wins at every lead, and by a wide margin one month ahead, where the AUC rises from
0.90 to 0.94. Six months ahead most of the skill comes from slow, large-scale signals, so averaging
the two models does best. The map shows why the finer grid helps: in the deep drought of March 2022
it picks out the pockets of central Morocco and northern Tunisia that stayed green, which the 1°
forecast smears into the dry land around them.

![One forecast on both grids](outputs/figures/fine_grid.png)

## Can the probabilities be trusted?

![Calibration](outputs/figures/calibration.png)

A forecast that says 30% should be followed by drought about three times in ten. These forecasts
are close to that at every lead (calibration error 0.01–0.07, against 0.14–0.26 for persistence),
so a probability threshold chosen for action means what it says.

## A season ahead for the crops

![Spring crop window](outputs/figures/crop_season.png)

Wheat and barley in the rain-fed Maghreb and Fertile Crescent are made or lost in March and April.
Forecasts for that window, issued from October to February and tested by leaving each year out in
turn (2003–2024), become skilful in December (Brier skill 0.17), improve in January (0.26) and are
strong by February (0.44). Extrapolating current conditions does worse than the seasonal average
over the same period.

## From vegetation to harvests

Vegetation stress is not the same as a lost harvest, so I built a second model aimed squarely at
harvests. It follows the season month by month: rain since September, the water balance, soil
moisture and greenness measured on cropland alone at 250 m, each compared with that country's own
history. The harvests come from the USDA's country estimates, which cover seven rain-fed
producers from Morocco to Iran without gaps. On 154 country-years (2002–2023), the model separates
years when wheat and barley production fell 15% or more below trend from normal years with a ROC
AUC of 0.81 at the end of January, 0.85 in February, 0.88 in March and 0.94 at the end of April
(90% interval 0.91–0.97). By April it scores 0.94 or more in every country but Iran (0.93).

Is this an artefact of one data source? The official FAO figures, available for six of the
countries, tell the same story: they agree with the USDA on production (correlation 0.90, the same
loss call in nine years out of ten), and the model scored against them reaches 0.79, 0.85, 0.86 and
0.93 over the same four months.

The measure matters as much as the model. Scored against yield, the same model reaches only 0.83.
When rain fails, farmers in the region often do not harvest at all, grazing or abandoning the
field instead. A yield statistic, counted on harvested land only, never sees those fields.

![Fixing the weak points](outputs/figures/improvements.png)

The harvest model is a plain ridge regression on five inputs, and it holds its own. Ten model
families, from linear models to support vector machines, random forests and gradient boosting,
were tuned and compared in a nested test that never saw the year being predicted. All of them land
between 0.89 and 0.94 by April, with the ridge regression at the top. Letting the data pick the
winner year by year does worse (0.91 in April, and only 0.67 in January), because with 154
country-years the winner keeps changing. The skill lies in the inputs and
in measuring the right thing, not in a more complex algorithm.

![Ten model families](outputs/figures/harvest_models.png)

## What the forecast relies on

![Importance](outputs/figures/importance.png)

Current vegetation condition carries most of the skill, especially at short leads. Six months
ahead, what the model knows about each place becomes important: its drought memory, and on
irrigated land the time of year, together account for about a third of the skill there. Water storage
carries about a tenth of the skill at six months.

## Countries the model has never seen

![Transferability](outputs/figures/transferability.png)

Each country with enough vegetated land was removed from training in turn and then forecast. The
loss of skill is small almost everywhere, and larger in Saudi Arabia, whose irrigated pivot fields
behave like nowhere else in the region. The approach can therefore be extended to countries with
little ground data.

## Making the forecasts sharper where they struggle

* **Blending with "same as now".** In long, stable droughts such as the Maghreb's since 2020, or
  where vegetation barely changes, as in Yemen, assuming that nothing changes is hard to beat.
  Learning, country by country from nine out-of-sample years (2010–2018), how much to trust the
  model and how much to trust current conditions raises six-month skill across the region from
  0.20 to 0.25. Morocco rises from 0.44 to 0.70, Algeria from 0.58 to 0.77 and Yemen from 0.31 to
  0.55. (These scores use 2002–2018 as the reference period, so they are not directly comparable
  with the main table.)
* **Telling the model where land is irrigated.** Adding the mapped irrigated share, and how green
  each place stays in its dry season, helps most in countries left out of training: Yemen rises
  from 0.55 to 0.60 and Mauritania from 0.15 to 0.19 three months ahead. Saudi Arabia and Sudan lose
  a little, so the gain is real but uneven.

## Is it worth acting on?

![Economic value](outputs/figures/economic_value.png)

Take an agency whose early action costs a fifth of the loss it prevents. For that agency, the
one-month forecast delivers 55% of the value of a perfect forecast, and the three-month forecast
33%. Acting on persistence at three months loses money. At country level, a trigger three months
ahead (a country is in drought when 40% of its vegetated land is; the trigger fires above 50%)
performs as follows:

| Country | Drought months caught | False alarms |
|---|---|---|
| Morocco | 100% | 0% |
| Algeria | 100% | 0% |
| Tunisia | 85% | 8% |
| Iraq | 62% | 33% |
| Mauritania | 54% | 17% |
| Syria | 38% | 62% |
| Libya | 37% | 18% |
| Iran | 26% | 36% |

Most of the months caught in Morocco and Algeria lie inside the drought that began in 2020, so these
rates reward tracking a drought more than calling its start.

## What did not help

Not every idea earns its place, and the ones that failed are as informative as the ones that
worked. Seasonal rainfall and temperature forecasts from ECMWF SEAS5 did not improve either the
monthly forecasts or the harvest model. Nor did the large-scale climate modes (the North Atlantic
and Arctic Oscillations, El Niño and the Indian Ocean Dipole), or the state of neighbouring cells
and how often each place has been in drought: the rolling check preferred the current inputs at
every lead. Soil moisture from ERA5-Land, added to TerraClimate's, gained less than 0.01 in
validation and lost on the test years one and six months ahead; on harvests it changed nothing. Three
other boosting libraries (LightGBM, XGBoost and CatBoost) landed within 0.015 of the current
boosted trees on the validation years, with no consistent winner. Nor did predicting harvested area and yield separately,
splitting sowing rains from growing-season rains, or giving each country its own model shrunk
towards the regional one. With the data available, the forecasts are limited by what can be
known about the coming season, not by the choice of algorithm.

## How far the results can be trusted

* **A strict test.** All scores come from held-out years, and every input is built from data
  available at the time of the forecast. Missing satellite months are covered only from the past.
  The choices for missing data, model family and settings were made on the validation years and
  checked against the published literature ([docs/methods.md](docs/methods.md)).
* **Onsets are rarely called in advance.** The skill comes from carrying droughts forward and from
  the seasonal crop window; the month a drought begins was flagged a month ahead in only 3 of 52
  country onsets.
* **A short record.** Six test years, with a long Maghreb drought in the middle, is a small sample
  for rare events. Confidence intervals and the 22-season crop-window test are reported alongside.
* **Holds across definitions of drought.** The gain over persistence holds for drought thresholds
  from mild to severe.
* **Harvest losses rest on 37 loss years in seven countries.** The April AUC has a 90% interval of
  0.91–0.97; January skill rests mostly on the rain already fallen. Libya has a single loss year,
  so its own score means little.

## Recommendations

**For national drought and agriculture services in the Maghreb, Syria and Iraq.** The three-month
forecast is reliable enough to anchor drought declarations in Morocco, Algeria and Tunisia, where
it caught every or nearly every drought month with few false alarms. The harvest model gives a
usable estimate of production losses by the end of April, in time for import planning and support
to farmers.

**For humanitarian agencies and anticipatory-action programmes.** January forecasts for the
March–April crop window, combined with the April harvest model, offer two decision points in a
single season: one to prepare, one to act. Thresholds can be set from the calibrated probabilities
and the economic-value curve rather than by rule of thumb. In Syria and Iran, where false alarms
are frequent, the forecast is best used to prepare rather than to release funds.

**For irrigated countries.** In Egypt, Saudi Arabia and the irrigated parts of Iran and Iraq,
vegetation-based forecasts say little about water stress. Triggers there should be built on river
flows, reservoir levels and groundwater, which the companion study maps.

## Way forward

1. **Watch the next generation of seasonal forecasts.** I tested ECMWF's SEAS5 seasonal outlook
   for 2002–2020 as an extra input. It added nothing: the validation years scored slightly worse
   with it, and in January its rainfall outlook for February–April could not tell loss years from
   normal ones (AUC 0.50). Winter rainfall over North Africa and the Middle East is still largely
   unpredictable a season ahead. The test is ready to rerun as forecast systems improve.
2. **Move to provinces.** Sub-national production data would let the harvest model work at the
   scale where aid is targeted.
3. **Make 0.25° the operational grid.** The finer model already wins in every test. Moving the
   whole system to it, including the crop window and the trigger tables, is the next step.
4. **Run it live.** Every step updates as new satellite data arrive. A monthly operational run,
   with each forecast archived, would build the independent record needed to trust triggers tied
   to money.
5. **Co-design triggers with users,** setting action thresholds from each agency's own costs and
   losses.

## Data

Built from MODIS NDVI, CHIRPS rainfall, TerraClimate and GRACE/GRACE-FO, exported from Google
Earth Engine on a 1° and a 0.25° grid. Seasonal forecasts and soil moisture were tested using
Copernicus Climate Change Service information (ECMWF SEAS5 and ERA5-Land, 2026). Harvests are the
USDA Production, Supply and Distribution estimates, checked against FAOSTAT. Inputs, code and outputs are all in this repository. Methods, checks, limits and their
basis in the literature are in [docs/methods.md](docs/methods.md).

The companion study, [mena-drought-risk-mapping](https://github.com/Inesgas/mena-drought-risk-mapping),
maps where irrigation hides drought and measures how much stored water each drought has cost.

## References

* Klisch, A., Atzberger, C. (2016). Operational drought monitoring in Kenya using MODIS NDVI time
  series. *Remote Sensing*, 8(4), 267.
* Kogan, F. N. (1995). Application of vegetation index and brightness temperature for drought
  detection. *Advances in Space Research*, 15(11).
* Lecomte, H., Rosat, S., Mandea, M. (2024). Gap filling between GRACE and GRACE-FO missions:
  assessment of interpolation techniques. *Journal of Geodesy*, 98, 107.
* Meroni, M., Waldner, F., Seguini, L., Kerdiles, H., Rembold, F. (2021). Yield forecasting with
  machine learning and small data: what gains for grains? *Agricultural and Forest Meteorology*,
  308–309, 108555.
* Richardson, D. S. (2000). Skill and relative economic value of the ECMWF ensemble prediction
  system. *Quarterly Journal of the Royal Meteorological Society*, 126.

Further references are listed in [docs/methods.md](docs/methods.md).

Ines Gasmi · [ines-gasmi.netlify.app](https://ines-gasmi.netlify.app)
