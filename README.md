# Seeing drought coming in the Middle East and North Africa

### Forecasts of agricultural drought one to six months ahead, tested on years the models never saw

In December 2024, the satellite record already showed that something was badly wrong in Syria.
Run on that month's data, the forecast in this repository put 86% of the country's vegetated land at
likely drought by March 2025. The national alert for a new drought had been on since May.
Over the following months, Syria went through what FAO called its worst drought in more than four
decades
([FAO, 2025](https://www.fao.org/syria/news/details/fao-and-the-ministry-of-emergency-and-disaster-management-join-efforts-to-address-syria-s-worst-drought-in-over-four-decades/en)).

That is the point of an early warning: to give governments, farmers and aid agencies a few months
to act before crops fail and herds have to be sold. This project builds such warnings for the
farmland and rangeland of the Middle East and North Africa from 24 years of satellite and climate
data, on a grid of 0.25° (about 25 km), and tests them as strictly as possible. Every score below
comes from years the models never saw during training, no training example looks into those years,
and the same skill is reached with inputs published within days of each month's end.

![Drought outlook issued from December 2024 data](outputs/figures/outlook.png)

## What the forecasts can do

**They see droughts coming before they start.** In 2019–2024, the national alert was already on two
months or more before two out of three new droughts, and four months or more before two in five.
Before months that stayed calm, it ran that long only one time in thirty and one in sixty.

**They track drought months ahead, and they know how sure they are.** One month ahead, the
forecast removes 60% of the error of a seasonal-average guess; three months ahead, 40%; six months
ahead, 29%. Its probabilities can be taken at face value: when it says 70%, drought follows about
70% of the time.

**They work a season ahead for the crops.** Issued in February for the decisive March–April window,
the forecast caught 64% of Morocco's drought seasons since 2003, 78% of Tunisia's and 83% of
Syria's, with no false alarm in any of the three.

**They flag harvest losses before the harvest.** By the end of April, a month or two before the
grain is in, the model picks out years of 15% or greater wheat and barley losses with a ROC AUC of
0.89 (0.78 already in January). The key was to measure losses as production, not yield: in a
drought, about half of the shortfall is fields that were sown but never harvested.

**Their limit is irrigation.** Six months ahead, skill is 0.40 on mostly rain-fed land and 0.18 where
irrigation keeps vegetation green. Weather-based triggers are not a good idea for Egypt or Saudi
Arabia.

## How the forecasts work

A 0.25° cell is in *vegetation drought* when its Vegetation Condition Index falls below 0.35, the
threshold used operationally in East Africa (Kogan, 1995; Klisch and Atzberger, 2016), after
removing the region's long-term greening. Each month, the model looks at what is known on the
ground (current vegetation, rainfall and evaporative demand over the past 1 to 12 months, soil
moisture, heat) and asks how likely drought is one, three and six months later, in each of 4,040
vegetated cells.

Two additions give the models more to work with. The first is a *drought memory* for each place:
how long its vegetation takes to respond to a dry spell, and how often it stays green regardless.
The second is *water storage* from the GRACE satellites, which weigh the water held in soils,
aquifers and reservoirs. GRACE sees the Earth in blocks about 300 km across, so storage is kept at
that scale and not sharpened artificially.

The data are split strictly in time. Models learn from 2002–2015. The years 2016–2018 are used to
choose between models and settings. The years 2019–2024 are held back for the final test and
scored once. A six-month forecast issued in October 2015 is about April 2016, so it is not used for
training: no example the models learn from has its outcome in a later period. A forecast is only useful if it beats two simple rivals: the seasonal average, and
*persistence*, which assumes next month will look like this one.

## Seeing drought before it starts

Most of a forecast's skill comes from places already in drought, where next month tends to look
like this one. A warning service needs the opposite: to raise the flag while the land is still
green. So a second model learns only from places that are *not* in drought, and asks whether each
will enter drought within the next one, three or six months. It reads the signs that usually come
first: vegetation sliding towards the drought line, a rain deficit that keeps growing, soil and
groundwater falling, neighbouring land already in drought, and how much of the year's rain is still
to come.

At the level of single cells, this model beats the general forecast on every period tested. For national alerts, a
country is calm when less than 40% of its vegetated land is in drought, and the alert fires when the
expected share heading into drought crosses a level set on 2016–2018. For each window, the
validation years also decide which model sits behind the alert: the onset model one and six months
ahead, the general forecast three months ahead.

![Seeing drought before it starts](outputs/figures/onset_warning.png)

| Alert on, before the drought began | New droughts, 2019–2024 | Calm months that stayed calm |
|---|---|---|
| 1 month or more | 76% | 8% |
| 2 months or more | 65% | 3% |
| 4 months or more | 41% | 2% |
| 6 months | 21% | 2% |

*34 national onsets in countries with at least five square degrees of vegetated land. Right-hand
column: how often the alert had been on just as long before a calm month after which no drought
began for at least six months.*

The best warnings came where they mattered most. The alert was on for six months before Syria's
droughts of November 2021, 2023 and 2024 and Iraq's of October 2021, and for five months before
Iraq's of November 2023 and 2024. It missed the November 2019 onsets in Syria and Iraq, all three in
Mauritania, two short ones in Tunisia and the one in Yemen in 2022. A single month's alert is a
weak signal: only about one in three was followed by drought the next month. Alerts that stay on
for several months are the ones to act on.

## The forecasts in action

![Case studies](outputs/figures/case_studies.png)

Each line is a forecast made one, three or six months before the month on the axis. Morocco was in
drought almost continuously from 2020, and the forecasts stayed high throughout: once a drought is
under way, the model carries it forward well.

## Skill, lead by lead

Brier skill score on the test years 2019–2024 (1 is perfect; 0 is no better than the seasonal
average):

| Lead | Persistence | Logistic regression | Boosted trees | + drought memory | + memory + storage | Random forest, same inputs | Blend of the two |
|---|---|---|---|---|---|---|---|
| 1 month | 0.41 | 0.57 | 0.60 | 0.60 | 0.60 | 0.60 | **0.60** |
| 3 months | 0.06 | 0.32 | 0.36 | 0.38 | 0.40 | 0.40 | **0.40** |
| 6 months | −0.10 | 0.18 | 0.25 | 0.27 | 0.29 | 0.29 | **0.29** |

The forecast used everywhere below is the blend, its weight set on the validation years: 60% boosted
trees one month ahead, 10% three months ahead, and the random forest alone at six. Drought memory
and water storage add most at three and six months, where persistence is no better than guessing
the seasonal average. Both gains hold in every test year at three months. At six months each holds
in five years out of six, but the interval for storage just reaches zero (a gain of 0.02, 95%
interval −0.002 to 0.039, resampling regions and years).

![Forecast skill](outputs/figures/forecast_skill.png)

![How far ahead drought can be forecast](outputs/figures/skill_horizon_map.png)

Of the 3,400 cells that can be scored, 1,750 have useful skill six months ahead, most of them in
Iran, Morocco, Algeria, Sudan and Mauritania.

## Why 0.25°

The system first ran on 1° cells, about 100 km across. A cell that size can hold a green irrigated
valley, a dry plateau and a mountain range, and the forecast gives them all the same number. The
same inputs on a grid sixteen times finer settle the question. Both models forecast the same 0.25°
cells, learn from the same years and are scored against each cell's own seasonal average:

| Lead | 1° model | 0.25° model | Average of the two |
|---|---|---|---|
| 1 month | 0.40 | **0.57** | 0.54 |
| 3 months | 0.30 | **0.33** | 0.34 |
| 6 months | 0.20 | 0.21 | **0.23** |

*Brier skill score on the test years 2019–2024. In bold: the choice made on the validation years
2016–2018.*

The finer grid wins at every lead, by a wide margin one month ahead, where the AUC rises from 0.89
to 0.94. Six months ahead most of the skill comes from slow, large-scale signals, and the two grids
are close. The skill scores in the rest of this page are lower than those of the earlier 1° system
for the same reason: a 25 km cell is a harder target than the average of sixteen of them.

![One forecast on both grids](outputs/figures/fine_grid.png)

## Can the probabilities be trusted?

![Calibration](outputs/figures/calibration.png)

A forecast that says 30% should be followed by drought about three times in ten. These forecasts
are close to that at every lead (calibration error 0.01–0.08, against 0.15–0.29 for persistence),
so a probability threshold chosen for action means what it says.

## A season ahead for the crops

![Spring crop window](outputs/figures/crop_season.png)

Wheat and barley in the rain-fed Maghreb and Fertile Crescent are made or lost in March and April.
Forecasts for that window, issued from October to February and tested by leaving each year out in
turn (2003–2024), become skilful in December (Brier skill 0.14), improve in January (0.20) and are
strong by February (0.40). Extrapolating current conditions does worse than the seasonal average
until February. It catches more drought seasons than the forecast, but at the cost of many false
alarms: in Syria, half of its warnings in February were wrong; none of the forecast's were.

## From vegetation to harvests

Vegetation stress is not the same as a lost harvest, so I built a second model aimed squarely at
harvests. It follows the season month by month: rain since September, the water balance, soil
moisture and greenness measured on cropland alone at 250 m, each compared with that country's own
history. The harvests come from the USDA's country estimates for eight rain-fed producers from
Morocco to Iran. On 176 country-years (2002–2023), the model separates years when wheat and barley
production fell 15% or more below trend from normal years with a ROC AUC of 0.78 at the end of
January, 0.80 in February, 0.84 in March and 0.89 at the end of April (90% interval 0.85–0.92). By
April it scores 0.92 or more in Algeria, Syria, Tunisia, Iraq, Morocco and Iran. Jordan, newly
resolved on the finer grid, is the exception (0.62): its rain-fed barley is small and erratic.

Is this an artefact of one data source? The official FAO figures tell the same story: they agree
with the USDA on production (correlation 0.90, the same loss call in nine years out of ten), and
the model scored against them reaches 0.77, 0.80, 0.81 and 0.87 over the same four months.

The measure matters as much as the model. Scored against yield, the same model reaches only 0.81.
When rain fails, farmers in the region often do not harvest at all, grazing or abandoning the
field instead. A yield statistic, counted on harvested land only, never sees those fields.

![Fixing the weak points](outputs/figures/improvements.png)

The harvest model is a plain ridge regression on five inputs, and it holds its own. Ten model
families, from linear models to support vector machines, random forests and gradient boosting,
were tuned and compared in a nested test that never saw the year being predicted. By April all of
them land between 0.82 and 0.90, with the linear models at the top. Letting the data pick the
winner year by year does worse (0.85 in April, and only 0.68 in January), because with 176
country-years the winner keeps changing. The skill lies in the inputs and in measuring the right
thing, not in a more complex algorithm.

![Ten model families](outputs/figures/harvest_models.png)

## What the forecast relies on

![Importance](outputs/figures/importance.png)

Current vegetation condition carries most of the skill, especially at short leads. Six months
ahead, what the model knows about each place and its water becomes important: water storage accounts
for about a sixth of the skill and drought memory for an eighth.

## Countries the model has never seen

![Transferability](outputs/figures/transferability.png)

Each country with enough vegetated land was removed from training in turn and then forecast. The
loss of skill is small almost everywhere (Morocco 0.64 with its own data, 0.63 without). It is
larger in Algeria (0.67 to 0.57) and in Saudi Arabia (0.46 to 0.40), whose irrigated pivot fields
behave like nowhere else in the region. The approach can therefore be extended to countries with
little ground data.

## Making the forecasts sharper where they struggle

* **Blending with "same as now".** In long, stable droughts such as the Maghreb's since 2020, or
  where vegetation barely changes, as in Yemen, assuming that nothing changes is hard to beat.
  Learning, country by country from nine out-of-sample years (2010–2018), how much to trust the
  model and how much to trust current conditions raises six-month skill across the region from
  0.20 to 0.22. Morocco rises from 0.49 to 0.65, Algeria from 0.57 to 0.69 and Yemen from 0.23 to
  0.32. (These scores use 2002–2018 as the reference period, so they are not directly comparable
  with the main table.)
* **Telling the model where land is irrigated.** On the 1° grid, adding the mapped irrigated share
  helped in countries left out of training. On the 0.25° grid it barely matters (0.324 without,
  0.326 with, three months ahead): at 25 km, irrigated valleys and rain-fed plateaus already sit in
  different cells, and each cell's drought memory tells the model how it behaves.

## Is it worth acting on?

![Economic value](outputs/figures/economic_value.png)

Take an agency whose early action costs a fifth of the loss it prevents. For that agency, the
one-month forecast delivers 50% of the value of a perfect forecast, and the three-month forecast
24%. Acting on persistence at three months loses money. Once a drought is under way, a national
trigger three months ahead (a country is in drought when 40% of its vegetated land is; the trigger
fires above 50%) performs as follows:

| Country | Drought months caught | False alarms |
|---|---|---|
| Morocco | 99% | 0% |
| Algeria | 99% | 0% |
| Tunisia | 84% | 6% |
| Mauritania | 62% | 17% |
| Iran | 50% | 21% |
| Iraq | 45% | 18% |
| Syria | 41% | 50% |
| Libya | 39% | 30% |

Most of the months caught in Morocco and Algeria lie inside the drought that began in 2020. These
rates reward tracking a drought; calling its start is the job of the onset alert above.

## What did not help

Not every idea earns its place, and the ones that failed are as informative as the ones that
worked. Seasonal rainfall and temperature forecasts from ECMWF SEAS5 did not improve the monthly
forecasts on the validation years, and gave the harvest model no consistent gain. In the onset
model they added a little in 2010–2015 but not in 2016–2020. On the 1° grid, the large-scale climate
modes (the North Atlantic and Arctic Oscillations, El Niño and the Indian Ocean Dipole) did not
improve the monthly forecast, and the national alerts do not use them. On the 1° grid, soil moisture from ERA5-Land gained less than 0.01
in validation and changed nothing on harvests. Three other boosting libraries (LightGBM, XGBoost
and CatBoost) landed within 0.015 of the current boosted trees, with no consistent winner. Nor did
predicting harvested area and yield separately, splitting sowing rains from growing-season rains,
or giving each country its own model shrunk towards the regional one. With the data available, the
forecasts are limited by what can be known about the coming season, not by the choice of algorithm.

## How far the results can be trusted

* **A strict test.** All scores come from held-out years, and no training example has its outcome
  in a later period. Missing satellite months are covered only from the past. The choices for
  missing data, model family and settings, including the alert levels, were made on the validation
  years and checked against the published literature ([docs/methods.md](docs/methods.md)).
* **It can run live.** TerraClimate, used for evaporative demand, soil moisture and heat, is
  published once a year, too late for a monthly forecast. Rebuilt from ERA5-Land, which appears
  about five days after each month, the forecast scores the same or slightly better (0.61, 0.41 and
  0.29 one, three and six months ahead). With CHIRPS rainfall, MODIS NDVI and lagged GRACE, a
  forecast can be issued about three weeks after the month closes.
* **The baseline matters a little.** Drought is measured against each place's greening trend,
  fitted on 2001–2015 and extended into later years. Holding the baseline at its 2015 level instead
  makes drought rarer in the test years (39% of cell-months against 46%) and lowers the scores to
  0.59, 0.37 and 0.23; the gain over persistence is almost unchanged.
* **Warnings come with false alarms.** A one-month alert is followed by drought about one time in
  three. Alerts that persist for two months or more are far more reliable. They are a signal to
  prepare, not proof.
* **A short record.** Six test years, with a long Maghreb drought in the middle, and 34 national
  onsets, is a small sample for rare events. Confidence intervals and the 22-season crop-window test
  are reported alongside.
* **Holds across definitions of drought.** The gain over persistence holds for drought thresholds
  from mild to severe.
* **Harvest losses rest on 43 loss years in eight countries.** The April AUC has a 90% interval of
  0.85–0.92; January skill rests mostly on the rain already fallen. Libya has a single loss year,
  so its own score means little.

## Recommendations

**For national drought and agriculture services in the Maghreb, Syria and Iraq.** Use the onset
alert to start preparing, and the three-month forecast to manage a drought once it has begun: in
Morocco, Algeria and Tunisia it tracked nearly every drought month with few false alarms. The
harvest model gives a usable estimate of production losses by the end of April, in time for import
planning and support to farmers.

**For humanitarian agencies and anticipatory-action programmes.** The onset alert, the February
forecast for the March–April crop window and the April harvest model give three decision points in
one season: one to watch, one to prepare, one to act. Thresholds can be set from the calibrated
probabilities and the economic-value curve rather than by rule of thumb. In Syria and Iran, where
false alarms are frequent, the forecast is best used to prepare rather than to release funds.

**For irrigated countries.** In Egypt, Saudi Arabia and the irrigated parts of Iran and Iraq,
vegetation-based forecasts say little about water stress. Triggers there should be built on river
flows, reservoir levels and groundwater, which the companion study maps.

## Way forward

1. **Bring in seasonal forecasts for the onsets.** Winter rainfall over North Africa and the Middle
   East is still largely unpredictable a season ahead, and SEAS5 did not help the monthly forecast.
   For the onset model it helped in earlier years; extending its record to 2024 would settle whether
   that holds.
2. **Move to provinces.** Sub-national production data would let the harvest model work at the
   scale where aid is targeted.
3. **Run it live.** With ERA5-Land in place of TerraClimate, every input is available about three
   weeks after each month. A monthly operational run, with each forecast and alert archived, would
   build the independent record needed to trust triggers tied to money.
4. **Co-design triggers with users,** setting action thresholds from each agency's own costs and
   losses.

## Data

Built from MODIS NDVI (screened with its quality flags), CHIRPS rainfall, TerraClimate and
GRACE/GRACE-FO, exported from Google Earth Engine on a 0.25° grid; the earlier 1° inputs are kept
for comparison. Seasonal forecasts and soil moisture were tested using Copernicus Climate Change
Service information (ECMWF SEAS5 and ERA5-Land, 2026); ERA5-Land also provides the near-real-time
version of the inputs. Climate indices are from NOAA. Harvests are
the USDA Production, Supply and Distribution estimates, checked against FAOSTAT. Inputs, code and
outputs are all in this repository. Methods, checks, limits and their basis in the literature are
in [docs/methods.md](docs/methods.md).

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
