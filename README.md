# Seeing drought coming in the Middle East and North Africa

### Forecasts of agricultural drought one to six months ahead, and warnings before a drought begins, tested on years the models never saw

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25136041.svg)](https://doi.org/10.5281/zenodo.25136041)

**Live outlook, renewed every month:** [inesgas.github.io/mena-drought-early-warning](https://inesgas.github.io/mena-drought-early-warning/)

In December 2024, the satellite record already showed that something was badly wrong in Syria.
Run on the data available at the end of that month, the forecast in this repository puts 85% of the
country's vegetated land (cropland and rangeland) at likely drought by March 2025. Its national alert
for a new drought, looking six months ahead, comes on in April 2024 and stays on until Syria's
vegetation crosses into drought in November 2024. Over the following months, Syria went through what
FAO called its worst drought in more than four decades
([FAO, 2025](https://www.fao.org/syria/news/details/fao-and-the-ministry-of-emergency-and-disaster-management-join-efforts-to-address-syria-s-worst-drought-in-over-four-decades/en)).

These forecasts were not issued in real time. They were produced in 2026 by models frozen on
2002–2018 data and given only what would have been known at each issue month: vegetation, rainfall
and climate up to that month, and water storage two months behind. The November 2024 onset lies
inside the test record and is scored with it. The March 2025 outlook lies beyond the record: FAO's
report agrees with it, and its comparison with the satellite observations of 2025 is reported under
*The outlook against what happened*.

That is what an early warning is for. A few months of notice let governments, farmers and aid
agencies act before crops fail and herds are sold off, and acting early is expected to cost less
than responding late, although the evidence is still being gathered (Coughlan de Perez et al., 2015;
Guimarães Nobre et al., 2024). Systems such as FEWS NET have shown for
decades that satellite monitoring can give that notice for food crises (Funk et al., 2019). In the
Middle East and North Africa, the [MENAdrought](https://menadrought.iwmi.org/) project built a
composite drought indicator that government agencies in Jordan, Lebanon, Morocco and Tunisia now
produce every month (Bergaoui et al., 2024). What I could not find for the region is a system that forecasts drought on its farmland and rangeland across all countries,
warns before a drought begins, and tells a forecaster how far to trust it.

This project builds one from 24 years of satellite and climate data, on a grid of 0.25° (about
25 km), and tests it as strictly as I could. Every score below comes from years the models never
saw during training, no training example looks into those years, and the same skill is reached with
inputs published within about three weeks of each month's end.

![Drought outlook issued from December 2024 data](outputs/figures/outlook.png)

## What the forecasts can do

**They see droughts coming before they start.** In 2019–2024, the national alert was already on two
months or more before two out of three new droughts, and four months or more before two in five.
Before months that stayed calm, it ran that long only one time in thirty, and one in sixty.

**They track drought a month ahead with real skill, and three months ahead with some; their
probabilities can be taken at face value.** Measured against what a forecaster already knows at issue
time, each place's drought record in the same month of the past three years, the forecast removes 45%
of the error one month ahead and 18% three months ahead. Six months ahead it adds almost nothing to
that record (4%). Against the older seasonal average of 2002–2015 the same forecasts score 60%, 41%
and 30%, but the test years were drier than any before them, so that reference flatters every lead
beyond the first. Recalibrated each year on its own recent record, it was well calibrated on
the test years: when it said 70%, drought followed about 70% of the time.

**They work a season ahead for the crops.** Issued in February for the decisive March–April window,
the forecast caught 64% of Morocco's drought seasons since 2003, 78% of Tunisia's and 83% of
Syria's, with no false alarm in any of the three.

**They flag harvest losses before the harvest.** By the end of April, a month or two before the
grain is in, the model picks out years of 15% or greater wheat and barley losses with a ROC AUC of
0.89 (0.78 already in January). The key was to measure losses as production, not yield: in a
drought, about half of the shortfall is fields that were sown but never harvested.

**Their limit is irrigation.** Against the 2002–2015 seasonal average, six-month skill is 0.42 on
mostly rain-fed land and 0.17 where irrigation keeps vegetation green whatever the weather. Vegetation-based triggers are not the right
tool for Egypt or Saudi Arabia.

## What this adds

None of the statistical methods is new. I checked each part against the published literature,
including a title-and-abstract search in December 2026, and say where it builds on earlier work.

* **A false-alarm budget that holds when the climate shifts (not found in the drought literature I
  reviewed).** The user
  sets the false-alarm rate they can afford, and the alert level adjusts month by month to keep it,
  following adaptive conformal inference and its quantile-tracking form (Gibbs and Candès, 2021;
  Angelopoulos et al., 2023). The closest drought work calibrates a warning statistic to a target
  false-alarm rate on past climatology and notes that this fails when seasons shift (Foo and Chang,
  2026). A district forecast of vegetation health in Pakistan's Indus Basin recalibrates conformal
  intervals on the preceding years and sets its warning by the Peirce skill score (Hussain et al.,
  2026), but does not hold a chosen false-alarm rate. I found no drought early-warning system that
  keeps the rate under shift, although adaptive conformal methods are used to control false alarms in
  other kinds of monitoring. On 2019–2024 the
  adaptive level held the budget where alert levels set on earlier years overshot it by up to 2.3
  times.
* **A model for the start of a drought, not only its course.** Onset forecasting from vegetation
  condition has been shown in Kenya's pastoral areas (Barrett et al., 2020), and work on finer forecasts
  of onset across East Africa's pastoral regions is under way (Hopling et al., 2025). Here an onset model
  learns only from land that is still green, across a whole region at 25 km, and its national
  alerts are judged against calm months as well as against hits, with the alert level set by the
  Peirce skill score on years kept apart for that purpose.
* **Two tiers of warning.** A single month's alert is a cue to prepare; an alert that holds for two
  months running is a confirmed warning, with alerts in calm months cut by 40% to 60%.
* **Probabilities that stay honest when the climate shifts.** The deployed model is recalibrated each
  year on its own forecasts of the previous three years, as an operator would do. Standard
  recalibration on the validation years made the forecasts worse, because the test years were drier
  than anything before them; the rolling version cut the calibration error by more than half at
  three and six months.
* **Ready to run live.** TerraClimate is published once a year; rebuilt from ERA5-Land, released
  about five days after each month, the forecast scores the same.
* **What each place remembers.** Two additions give the model more than the weather: a *drought
  memory* for each cell (how long its vegetation takes to respond to a dry spell, and how often it
  stays green regardless), and water stored underground from the GRACE satellites, used with the
  two-month delay the data really have, and with the gaps covered only from past months.
* **A harvest model that counts abandoned fields.** Scored on production rather than yield, spring
  conditions pick out loss years far better.
* **A test with no leaks.** Inputs, standardisation and per-cell traits are fitted on the training
  years only, training rows whose outcome falls in a later period are dropped, and uncertainty is
  measured by resampling whole regions and years.

## How the forecasts work

A 0.25° cell is in *vegetation drought* when its Vegetation Condition Index falls below 0.35. The
index places this month's greenness between the driest and greenest the same month has been in that
cell (Kogan, 1995), and 0.35 is the threshold Kenya's drought authority uses to trigger action
(Klisch and Atzberger, 2016). Much of the region has greened since 2001 as irrigation spread, so the
index is computed after removing each cell's long-term trend; otherwise every early year would look
like a drought.

Each month, the model looks at what is known on the ground: current vegetation, rainfall and the
atmosphere's demand for water over the past 1 to 12 months, soil moisture and heat. It asks how
likely drought is one, three and six months later, in each of 4,040 vegetated cells, using a blend
of gradient-boosted trees and a random forest.

The data are split strictly in time. Models learn from 2002–2015. The years 2016–2018 are used to
choose between models and settings. The years 2019–2024 are held back for the final test and scored
once. A six-month forecast issued in October 2015 is about April 2016, so it is not used for
training: no example the models learn from has its outcome in a later period. A forecast is only
useful if it beats simple rivals: the seasonal average, each place's record of the past three years,
and *persistence*, which assumes next month will look like this one.

### How the scores are calculated

* **The event.** A cell is in drought in a month when its Vegetation Condition Index, measured
  against its own greening trend, is below 0.35. The forecast gives the probability of that event
  one, three or six months ahead. Months whose vegetation value was filled rather than observed are
  not scored.
* **Brier skill score.** 1 − BS<sub>forecast</sub> / BS<sub>reference</sub>, where BS is the mean
  squared difference between the forecast probability and the outcome (1 or 0). The reference is
  climatology: for each cell and each target calendar month, the share of 2002–2015 years in
  drought. Both are scored on exactly the same cell-months of 2019–2024. A score of 0 means no
  better than knowing the usual drought frequency of that place and season. Because the test years
  were drier than 2002–2015, every score is also given against a second climatology that follows such
  a shift: the share of the three previous years in which the same cell was in drought in the same
  calendar month, all of them known when the forecast is issued. Persistence is reported beside both
  as a third, harder reference at one month.
* **ROC AUC.** How well the probabilities rank drought months above non-drought months, on the same
  test cell-months (0.5 is chance, 1 is perfect).
* **The time split.** Training 2002–2015; choice of model, size and blend weight on 2016–2018;
  final test 2019–2024, scored once. A training example whose outcome month falls in 2016 or later is
  removed, and likewise for validation examples whose outcome falls in 2019 or later. Every
  standardisation (SPEI, VCI, greening trend, storage anomaly) is fitted on 2001–2015 only. The
  yearly recalibration uses only forecasts whose outcomes were known before the year it is applied
  to. Two choices were revisited after the test scores were seen; both are reported in
  [docs/methods.md](docs/methods.md).
* **False alarms of the cell forecasts.** Read as a yes/no warning at 50%, the forecast flags
  drought in 13% of the test cell-months that stay out of drought one month ahead, 18% three months
  ahead and 21% six months ahead (probability of false detection); among all its warnings, 15%, 23%
  and 27% are false (false-alarm ratio), against a drought base rate of 46%. It catches 84%, 73% and
  65% of drought cell-months. The national alerts and onset warnings have their own false-alarm
  rates, given with each of them below.

## Seeing drought before it starts

A warning service needs to raise the flag while the land is still green. So a second model learns
only from places that are *not* in drought and asks whether each will enter drought within the next
one, three or six months. It reads the signs that usually come first: vegetation sliding towards the
drought line, a rain deficit that keeps growing, soil moisture and water storage falling, neighbouring land
already in drought, and how much of the year's rain is still to come. At the level of single cells,
this model beats the general forecast on every period tested.

For national alerts, a country is calm when less than 40% of its vegetated land is in drought, and
the alert fires when the expected share heading into drought crosses a level set on 2016–2018. The
level maximises the hit rate minus the false-alarm rate, the Peirce skill score long used to judge
weather warnings (Peirce, 1884; Hanssen and Kuipers, 1965), so that an alert is rewarded for
catching droughts and penalised for crying wolf.

![Seeing drought before it starts](outputs/figures/onset_warning.png)

| Alert on, before the drought began | New droughts, 2019–2024 | Calm months with the alert on as long |
|---|---|---|
| 1 month or more | 77% | 8% |
| 2 months or more | 65% | 3% |
| 4 months or more | 41% | 2% |
| 6 months | 21% | 2% |

*34 national onsets in countries with at least five square degrees of vegetated land. Right-hand
column: how often the alert had been on just as long before a calm month after which no drought
began for at least six months.*

The best warnings came where they mattered most. The alert was on for six months before Syria's
droughts of November 2021, 2023 and 2024 and Iraq's of October 2021, and for five months before
Iraq's of November 2023 and 2024. It missed the November 2019 onsets in Syria and Iraq, all three in
Mauritania, two short ones in Tunisia and the one in Yemen in 2022.

### Fewer false alarms

A single month's alert is a weak signal: only about one in three was followed by drought the next
month. Operational systems deal with this by separating a first signal from a confirmed one, as
in the staged "ready, set, go" triggers of anticipatory action, where a first forecast starts
preparations and a later, firmer one releases funds (Guimarães Nobre et al., 2024). The same idea
applied here, with nothing refitted, asks for the alert to stay on for two issue months running:

| Window | Signal | Droughts caught | Calm months with a signal | Signals followed by drought |
|---|---|---|---|---|
| 1 month | alert | 77% | 19% | 35% |
| 1 month | confirmed warning | 44% | 8% | 44% |
| 3 months | alert | 91% | 25% | 62% |
| 3 months | confirmed warning | 61% | 15% | 65% |

*Test years 2019–2024 (`outputs/tables/alert_tiers.csv`).*

The confirmed warning raises the flag in far fewer calm months, but it also catches fewer droughts,
and it arrives a month later by construction. The two tiers are best used together: the first alert
to start preparing, the confirmed warning to commit money and people. Before months that stayed
calm for half a year, a confirmed warning was on less than 1% of the time.

### A false-alarm budget that holds

![False-alarm budget](outputs/figures/false_alarm_control.png)

An alert level chosen on past years promises a false-alarm rate only if the future resembles the
past. The test years did not: they were drier than anything in training. An alert level set on
2016–2018 to give 10% false alarms gave 15% at one month, 12% at three and 17% at six; set for 20%,
the six-month alert gave 46%. For an agency that has to justify every activation, that gap matters.

The alert level can instead be updated each month, once the outcome of earlier alerts is known:
raised a little after too many false alarms, lowered after too few. This is adaptive conformal
inference in its quantile-tracking form (Gibbs and Candès, 2021; Angelopoulos et al., 2023). Its
guarantee needs no assumption that the climate stays the same, but it is a worst-case bound that
tightens only with time: over the 71 test months it allows the false-alarm rate to stray up to 13
points from the budget, and over twenty years about 7. In practice it never exceeded the budget
by more than 1.2 points, and stayed at or below it in eight cases out of nine. The step size was fixed in advance at one over the square
root of the number of months, not tuned on the test years. The fixed level in the table is the one
set on 2016–2018 for the same budget, not the level used for the alerts above, which balances hits
against false alarms; and an onset counts as caught when the alert is on in any month before it
within the window.

| Window | Budget | False alarms, fixed level | False alarms, adaptive | Onsets caught, fixed | Onsets caught, adaptive |
|---|---|---|---|---|---|
| 1 month | 10% | 15% | 10% | 77% | 71% |
| 3 months | 10% | 12% | 8% | 59% | 56% |
| 6 months | 10% | 17% | 10% | 69% | 43% |
| 6 months | 20% | 46% | 19% | 91% | 49% |

*National onset alerts, test years 2019–2024 (`outputs/tables/false_alarm_control_onset.csv`).*

The guarantee has a price, and it is shown rather than hidden: keeping false alarms down in years
drier than expected means fewer onsets caught, especially six months ahead. Applied to the
cell-level forecasts with a separate budget for each country, the adaptive level brought the worst
country's false-alarm rate from 54% to 20% three months ahead, against a 10% budget; with only 60
monthly updates per country, the average still sits a few points above the budget
(`false_alarm_control_cells.csv`).

## The forecasts in action

![Case studies](outputs/figures/case_studies.png)

Each line is a forecast made one, three or six months before the month on the axis. Morocco was in
drought almost continuously from 2020, and the forecasts stayed high throughout: once a drought is
under way, the model carries it forward well. In Syria and Iraq the one-month forecast rises with
each new drought, while the six-month forecast moves less, as it should for a quantity that depends
on rain that has not yet fallen.

## The outlook against what happened

The test years end in December 2024. Vegetation, rainfall and climate for every month since then,
January 2025 to October 2026, were later computed for the same cells and in the same way as the
original record (a month recomputed from the archive, June 2024, matches the stored values exactly
for every variable). Water storage for the whole record, 2002 to September 2026, now comes from one
release of the JPL mascons at NASA PO.DAAC.

From 2025 one model serves everything published here: the monthly outlook, the dashboard and its
triggers. It is the boosted-tree model with drought memory and storage, on ERA5-Land in place of
TerraClimate (which is published only once a year), fitted on 2002–2018 exactly as above and never
refitted, and recalibrated each year on its own forecasts of the three previous years. On the test
years it scores the same as the blend reported above; on the months since, it is tested a second
time, on 22 months that played no part in any choice:

| Lead | Against 2002–2015: 2019–2024 | Against 2002–2015: 2025–26 | Against the previous three years: 2019–2024 | Against the previous three years: 2025–26 | ROC AUC 2025–26 |
|---|---|---|---|---|---|
| 1 month | 0.60 (0.59–0.62) | 0.56 (0.53–0.59) | 0.45 (0.43–0.48) | 0.34 (0.29–0.39) | 0.92 (0.91–0.93) |
| 3 months | 0.40 (0.39–0.42) | 0.30 (0.25–0.35) | 0.16 (0.12–0.20) | −0.05 (−0.12 to 0.02) | 0.81 (0.79–0.83) |
| 6 months | 0.29 (0.28–0.31) | 0.21 (0.15–0.27) | −0.01 (−0.05 to 0.03) | −0.18 (−0.24 to −0.13) | 0.76 (0.73–0.77) |

*Brier skill score. Targets in 2019–2024 and from January 2025 to the latest observed month
(`outputs/live/verification.csv`); same definitions as in the test. The first reference is each
cell's drought frequency in 2002–2015; the second, each cell's frequency in the same calendar month
over the three previous years. In brackets, 90% ranges from resampling whole target months, since
cells in the same month share the same weather; consecutive months are also alike, so the true ranges
are somewhat wider.*

One month ahead the forecast keeps clear skill under both references: in 2025–26 it still removes a
third of the error of each place's recent record. Three and six months ahead it beats the 2002–2015
odds, but not the recent record: in 2025–26 a forecaster who simply used each place's last three years
would have done as well three months ahead and better six months ahead. Twenty-two months is still a short record, dominated by one drought and one recovery.

**Was the baseline to blame?** Drought is measured against each place's greening trend, fitted on
2001–2015 and extended. By 2026 that line runs eleven years past its data, so two alternatives were
scored on both periods: the baseline held at its 2015 level, and the baseline refitted every year on
all the years before it. Neither does better. Held at 2015, the forecast scores 0.57, 0.31 and 0.16
on 2025–26; refitted each year, 0.52, 0.24 and 0.06, because the refitted line bends towards each
recent dry spell and moves the definition of drought itself
(`outputs/live/verification_baseline_*.csv`). The extended baseline stays.

**Syria.** From the data at the end of December 2024, the operational model puts 89% of Syria's
vegetated cells at likely drought in March 2025 (the published run, 85%). In March 2025, 82% of them
were in drought. The forecast then overshot: issued in January to March 2025, it expected drought to
stay as widespread into the summer, but by May and June only a third of the land was still in
drought. It caught the return of drought in the autumn (80% forecast for November 2025, 79%
observed). It did not foresee the recovery of spring 2026: issued in December 2025 for March 2026,
it gave 70% of the land likely in drought, and 18% was.

*`outputs/live/outlook_country.csv`.*

## Skill, lead by lead

Brier skill score on the test years 2019–2024 (1 is perfect; 0 is no better than the reference).
Against each cell's seasonal drought frequency in 2002–2015:

| Lead | Persistence | Logistic regression | Boosted trees | + drought memory | + memory + storage | Random forest | Blend | Blend, recalibrated |
|---|---|---|---|---|---|---|---|---|
| 1 month | 0.41 | 0.57 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.60** |
| 3 months | 0.06 | 0.32 | 0.36 | 0.38 | 0.40 | 0.40 | 0.40 | **0.41** |
| 6 months | −0.10 | 0.18 | 0.25 | 0.27 | 0.29 | 0.29 | 0.29 | **0.30** |

Against each cell's drought frequency in the same calendar month over the three previous years, a
reference that follows the drier climate of the test years and is known when each forecast is issued:

| Lead | Persistence | Logistic regression | Boosted trees | + drought memory | + memory + storage | Random forest | Blend | Blend, recalibrated |
|---|---|---|---|---|---|---|---|---|
| 1 month | 0.18 | 0.40 | 0.44 | 0.45 | 0.45 | 0.45 | 0.45 | **0.45** |
| 3 months | −0.29 | 0.07 | 0.12 | 0.14 | 0.17 | 0.17 | 0.17 | **0.18** |
| 6 months | −0.50 | −0.12 | −0.03 | −0.00 | 0.02 | 0.02 | 0.02 | **0.04** |

The second table is the fairer measure of what the forecast adds. The recent record alone already
scores 0.27 against the 2002–2015 frequency at every lead, so much of the apparent skill at three
and six months in the first table is the shift to a drier climate, which any recent record would
have caught. One month ahead the forecast is strong under both references; three months ahead it
adds a modest amount; six months ahead it adds almost nothing.

The forecast used everywhere below is the blend, its weight set on the validation years (60%
boosted trees one month ahead, 10% three months ahead, the random forest alone at six), then
recalibrated as described under *Can the probabilities be trusted?* Its ROC AUC is 0.93, 0.86 and
0.79. Drought memory and water storage add most at three and six months, under both references
(three months ahead, 0.12 to 0.17 against the recent record). That matches what is known about the region's vegetation,
which responds to six to twelve months of water balance rather than to last month's rain
(Vicente-Serrano et al., 2013). Both gains hold in every test year at three months; at six months
each holds in five years out of six, though the interval for storage just reaches zero (a gain of
0.02, 95% interval −0.002 to 0.039, resampling regions and years).

![Forecast skill](outputs/figures/forecast_skill.png)

![How far ahead drought can be forecast](outputs/figures/skill_horizon_map.png)

Of the 3,328 cells that can be scored, 1,651 beat the 2002–2015 seasonal average six months ahead, most of them in
Iran, Morocco, Sudan, Algeria and Mauritania.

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

A forecast that says 30% should be followed by drought about three times in ten; only then can an
agency set a threshold for action and know what it means. One month ahead the blend already does
this. At three and six months it came out too cautious on the test years: low probabilities were too
high and high ones too low. Random forests are known to pull their probabilities towards the middle
(Niculescu-Mizil and Caruana, 2005), and the test years were also drier than any the model had
learned from.

The textbook fix, fitting a correction on the validation years, made things worse: those years
called for a different correction from the one the test years needed, and six-month skill fell from
0.29 to 0.22. What worked is what weather services do with their own post-processing: recalibrate
on a sliding window of recent cases (Gneiting et al., 2005). Each year from 2020, the deployed model
is recalibrated on its own forecasts of the previous three years whose outcomes are already known.
The calibration error falls from 0.055 to 0.013 three months ahead and from 0.082 to 0.030 six months
ahead, and skill rises slightly. A probability threshold chosen for action now means what it says.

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
with the USDA on production (correlation 0.90, the same loss call in nine years out of ten), and the
model scored against them reaches 0.77, 0.80, 0.81 and 0.87 over the same four months.

Scored against yield, the same model reaches only 0.81.
When rain fails, farmers in the region often do not harvest at all, grazing or abandoning the field
instead. A yield statistic, counted on harvested land only, never sees those fields.

![Fixing the weak points](outputs/figures/improvements.png)

The harvest model is a plain ridge regression on five inputs, and it holds its own. Ten model
families, from linear models to support vector machines, random forests and gradient boosting, were
tuned and compared in a nested test that never saw the year being predicted. By April all of them
land between 0.82 and 0.90, with the linear models at the top. Letting the data pick the winner year
by year does worse (0.85 in April, and only 0.68 in January), because with 176 country-years the
winner keeps changing. This is the pattern found for national grain yields in Europe and Africa:
with small samples, simple models are hard to beat (Meroni et al., 2021). The skill lies in the
inputs and in measuring the right thing, not in a more complex algorithm.

![Ten model families](outputs/figures/harvest_models.png)

## What the forecast relies on

![Importance](outputs/figures/importance.png)

Current vegetation condition carries most of the skill, especially at short leads. Six months
ahead, what the model knows about each place and its water becomes important: water storage
accounts for about a sixth of the skill and drought memory for an eighth.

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
  model and how much to trust current conditions raises six-month skill across the region from 0.20
  to 0.22. Morocco rises from 0.49 to 0.65, Algeria from 0.57 to 0.69 and Yemen from 0.23 to 0.32.
  (These scores use 2002–2018 as the reference period, so they are not directly comparable with the
  main table.)
* **Telling the model where land is irrigated.** On the 1° grid, adding the mapped irrigated share
  helped in countries left out of training. On the 0.25° grid it barely matters (0.324 without,
  0.326 with, three months ahead): at 25 km, irrigated valleys and rain-fed plateaus already sit in
  different cells, and each cell's drought memory tells the model how it behaves.

## Is it worth acting on?

![Economic value](outputs/figures/economic_value.png)

The value of a forecast depends on who uses it. Take an agency whose early action costs a fifth of
the loss it prevents (Richardson, 2000). For that agency, the one-month forecast delivers 50% of the
value of a perfect forecast, and the three-month forecast 23%. Acting on persistence at three months
loses money. Once a drought is under way, a national trigger three months ahead (a country is in
drought when 40% of its vegetated land is; the trigger fires above 50%) performs as follows:

| Country | Drought months caught | False alarms |
|---|---|---|
| Morocco | 99% | 0% |
| Algeria | 99% | 0% |
| Tunisia | 84% | 6% |
| Mauritania | 65% | 21% |
| Iran | 57% | 26% |
| Iraq | 45% | 25% |
| Libya | 42% | 35% |
| Syria | 41% | 50% |

Most of the months caught in Morocco and Algeria lie inside the drought that began in 2020. These
rates reward tracking a drought; calling its start is the job of the onset alert above. Requiring
two months above the threshold cuts Tunisia's false alarms from 6% to 2% but does not help in Syria,
where about half of the trigger months stay false either way; there, the onset alert is the better
guide.

## What did not help

Not every idea earns its place, and the ones that failed are as informative as the ones that worked.
Seasonal rainfall and temperature forecasts from ECMWF SEAS5 did not improve the monthly forecasts
on the validation years, and gave the harvest model no consistent gain. That is in line with the
generally low skill of seasonal rainfall forecasts outside the tropics (Hao et al., 2018). In the onset
model they added a little in 2010–2015 but not in 2016–2020. On the 1° grid, the large-scale climate
modes (the North Atlantic and Arctic Oscillations, El Niño and the Indian Ocean Dipole) did not
improve the monthly forecast, and soil moisture from ERA5-Land gained less than 0.01 in validation.
Three other boosting libraries (LightGBM, XGBoost and CatBoost) landed within 0.015 of the current
boosted trees, with no consistent winner. Nor did predicting harvested area and yield separately,
splitting sowing rains from growing-season rains, or giving each country its own model shrunk
towards the regional one. With the data available, the forecasts are limited by what can be known
about the coming season, not by the choice of algorithm.

## How far the results can be trusted

* **A strict test.** All scores come from held-out years, and no training example has its outcome
  in a later period. Missing satellite months are covered only from the past. The choices for
  missing data, model family and settings, including the alert levels, were made on the validation
  years and checked against the published literature ([docs/methods.md](docs/methods.md)). Two
  choices were revisited after the test scores were seen, the operational model and the
  recalibration; the methods page reports both versions.
* **It can run live.** TerraClimate, used for evaporative demand, soil moisture and heat, is
  published once a year, too late for a monthly forecast. Rebuilt from ERA5-Land, which appears
  about five days after each month (Muñoz-Sabater et al., 2021), the forecast scores the same or
  slightly better (0.61, 0.41 and 0.29 one, three and six months ahead). With CHIRPS rainfall, MODIS
  NDVI and lagged GRACE, a forecast can be issued about three weeks after the month closes.
* **The baseline matters a little.** Drought is measured against each place's greening trend, fitted
  on 2001–2015 and extended into later years. Holding the baseline at its 2015 level instead makes
  drought rarer in the test years (39% of cell-months against 46%) and lowers the scores to 0.59,
  0.37 and 0.23; the gain over persistence is almost unchanged.
* **Warnings come with false alarms.** A one-month alert is followed by drought about one time in
  three; a confirmed warning, a little under one time in two. They are a signal to prepare, not
  proof.
* **The reference matters beyond one month.** The test years were drier than 2002–2015, so skill
  against that period's seasonal average overstates what the forecast adds at three and six months.
  Against each place's record of the previous three years, skill is 0.45, 0.18 and 0.04 at one,
  three and six months on the test years, and 0.34, −0.05 and −0.18 in 2025–26.
* **A short record.** Six test years, with a long Maghreb drought in the middle, and 34 national
  onsets, is a small sample for rare events. Confidence intervals and the 22-season crop-window test
  are reported alongside.
* **Holds across definitions of drought.** The gain over persistence holds for drought thresholds
  from mild to severe.
* **Harvest losses rest on 43 loss years in eight countries.** The April AUC has a 90% interval of
  0.85–0.92; January skill rests mostly on the rain already fallen. Libya has a single loss year, so
  its own score means little.

## Early warning in adaptation and drought governance

Integrated drought management rests on three pillars: monitoring and early warning, impact and risk
assessment, and mitigation, preparedness and response (WMO and GWP, Integrated Drought Management
Programme). This project sits in the first pillar and is built to feed the third. An alert is only
worth something if a plan already says what happens when it switches on, and who pays.

The commitments are in place. Under the Paris Agreement's global goal on adaptation, the UAE
Framework for Global Climate Resilience asks every Party to have established multi-hazard early
warning systems, climate information services for risk reduction and systematic observation by 2027
(decision 2/CMA.5), and the Belém Adaptation Indicators adopted in 2025 will track progress against
that framework (UNFCCC, 2025). Drought is the hardest hazard to bring into such a system, because
its warning has to come months before its damage, from signals that build slowly. A forecast with a
published hit rate, a false-alarm rate held to an agreed budget, and an archive of every outlook as
issued is the kind of evidence a country can bring to that target and to its national adaptation
plan.

The global route is slower. The drought framework that UNCCD Parties have negotiated since 2024 was
not agreed at COP17 in Ulaanbaatar in August 2026 (IISD, 2026). National drought plans therefore
remain the instrument that turns warning into action, and their triggers are where verified
performance matters most.

For farming the timing is what counts. In the rain-fed wheat and barley of the Maghreb, Syria and
northern Iraq, the season is decided by the rain of March and April. A forecast issued in February
arrives while the decisions that can still change the outcome are open: whether to top-dress
nitrogen on a crop that may fail, whether to graze it early, when to secure feed for the herds; and
for governments, the size of cereal import tenders, feed subsidies and the timing of support to
farmers. The April harvest model then puts a number on the loss, counting the fields that will
never be harvested, which yield statistics leave out.

## Recommendations

**For national drought and agriculture services in the Maghreb, Syria and Iraq.** Use the onset
alert to start preparing, the confirmed warning to act, and the three-month forecast to manage a
drought once it has begun: in Morocco, Algeria and Tunisia it tracked nearly every drought month
with few false alarms. The harvest model gives a usable estimate of production losses by the end of
April, in time for import planning and support to farmers.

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
3. **Build a real-time record.** The outlook now runs every month on ERA5-Land, MODIS, CHIRPS and
   GRACE-FO, and since the October 2026 edition each outlook is archived exactly as issued
   (`outputs/live/issued/`). Two to three years of these untouched forecasts will give the
   independent record needed to trust triggers tied to money.
4. **Co-design triggers with users,** setting action thresholds from each agency's own costs and
   losses.

## Data

Built from MODIS NDVI (screened with its quality flags), CHIRPS rainfall (Funk et al., 2015),
TerraClimate (Abatzoglou et al., 2018) and GRACE/GRACE-FO, exported from Google Earth Engine on a
0.25° grid; the earlier 1° inputs are kept for comparison. Seasonal forecasts and soil moisture were
tested using Copernicus Climate Change Service information (ECMWF SEAS5 and ERA5-Land, 2026);
ERA5-Land also provides the near-real-time version of the inputs. Climate indices are from NOAA.
MODIS products are cited as Didan (2021) and Friedl and Sulla-Menashe (2022); GRACE is the JPL mascon
release RL06.3Mv04 (Watkins et al., 2015; Wiese et al., 2023), and GRACE land data are available at
https://grace.jpl.nasa.gov, supported by the NASA MEaSUREs Program.
Harvests are the USDA Production, Supply and Distribution estimates, checked against FAOSTAT.
Inputs, code and outputs are all in this repository. Methods, checks, limits and their basis in the
literature are in [docs/methods.md](docs/methods.md).

The companion study, [mena-drought-risk-mapping](https://github.com/Inesgas/mena-drought-risk-mapping),
maps where irrigation hides drought and measures how much stored water each drought has cost.

## References

* Abatzoglou, J. T., Dobrowski, S. Z., Parks, S. A., Hegewisch, K. C. (2018). TerraClimate, a
  high-resolution global dataset of monthly climate and climatic water balance from 1958–2015.
  *Scientific Data*, 5, 170191.
* Angelopoulos, A. N., Candès, E. J., Tibshirani, R. J. (2023). Conformal PID control for time
  series prediction. *Advances in Neural Information Processing Systems*, 36.
* Barrett, A. B., Duivenvoorden, S., Salakpi, E. E., Muthoka, J. M., Mwangi, J., Oliver, S., Rowhani, P.
  (2020). Forecasting vegetation condition for drought early warning systems in pastoral communities
  in Kenya. *Remote Sensing of Environment*, 248, 111886.
* Bergaoui, K., Fraj, M. B., Fragaszy, S., et al. (2024). Development of a composite drought indicator
  for operational drought monitoring in the MENA region. *Scientific Reports*, 14, 5414.
* Coughlan de Perez, E., van den Hurk, B., van Aalst, M. K., et al. (2015). Forecast-based
  financing: an approach for catalyzing humanitarian action based on extreme weather and climate
  forecasts. *Natural Hazards and Earth System Sciences*, 15, 895–904.
* Didan, K. (2021). MODIS/Terra Vegetation Indices 16-Day L3 Global 250m SIN Grid V061 (MOD13Q1) and
  Monthly L3 Global 1km SIN Grid V061 (MOD13A3). NASA EOSDIS Land Processes DAAC.
* Foo, H.-M., Chang, Y.-C. I. (2026). Small-area precipitation forecasting and drought–flood early
  warning with reverse-martingale regularized recurrent networks. arXiv:2605.26401.
* Friedl, M., Sulla-Menashe, D. (2022). MODIS/Terra+Aqua Land Cover Type Yearly L3 Global 500m SIN Grid
  V061 (MCD12Q1). NASA EOSDIS Land Processes DAAC.
* Funk, C., Peterson, P., Landsfeld, M., et al. (2015). The climate hazards infrared precipitation
  with stations, a new environmental record for monitoring extremes. *Scientific Data*, 2, 150066.
* Funk, C., Shukla, S., Thiaw, W. M., et al. (2019). Recognizing the Famine Early Warning Systems
  Network: over 30 years of drought early warning science advances and partnerships promoting global
  food security. *Bulletin of the American Meteorological Society*, 100(6), 1011–1027.
* Gibbs, I., Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in
  Neural Information Processing Systems*, 34.
* Gneiting, T., Raftery, A. E., Westveld, A. H., Goldman, T. (2005). Calibrated probabilistic
  forecasting using ensemble model output statistics and minimum CRPS estimation. *Monthly Weather
  Review*, 133, 1098–1118.
* Guimarães Nobre, G., Towner, J., Nhantumbo, B., et al. (2024). Ready, Set & Go! An anticipatory
  action system against droughts. *Natural Hazards and Earth System Sciences*, 24, 4661.
  https://doi.org/10.5194/nhess-24-4661-2024
* Hanssen, A. W., Kuipers, W. J. A. (1965). On the relationship between the frequency of rain and
  various meteorological parameters. *Mededelingen en Verhandelingen*, 81, Royal Netherlands
  Meteorological Institute.
* Hao, Z., Singh, V. P., Xia, Y. (2018). Seasonal drought prediction: advances, challenges, and
  future prospects. *Reviews of Geophysics*, 56, 108–141.
* Hopling, C., Rowhani, P., Muthoka, J. M. et al. (2025). Improving vegetation condition forecasting
  for drought early warning in East Africa. EGU General Assembly 2025, EGU25-17325.
* Hussain, A., Zhang, Y., Saleem, M. et al. (2026). Lower agricultural drought predictability in
  canal-irrigated districts of Pakistan. *Agricultural Water Management*, 110904.
* IISD (2026). Summary report, 17–28 August 2026: UNCCD COP 17. *Earth Negotiations Bulletin*.
  https://enb.iisd.org/convention-combat-desertification-unccd-cop17-summary
* Klisch, A., Atzberger, C. (2016). Operational drought monitoring in Kenya using MODIS NDVI time
  series. *Remote Sensing*, 8(4), 267.
* Kogan, F. N. (1995). Application of vegetation index and brightness temperature for drought
  detection. *Advances in Space Research*, 15(11).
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
* UNFCCC (2023). Decision 2/CMA.5, Global goal on adaptation (UAE Framework for Global Climate
  Resilience). UNFCCC (2025). Belém Adaptation Indicators, adopted at CMA 7.
* Vicente-Serrano, S. M., Gouveia, C., Camarero, J. J., et al. (2013). Response of vegetation to
  drought time-scales across global land biomes. *Proceedings of the National Academy of Sciences*,
  110(1), 52–57.
* Watkins, M. M., Wiese, D. N., Yuan, D.-N., Boening, C., Landerer, F. W. (2015). Improved methods
  for observing Earth's time variable mass distribution with GRACE using spherical cap mascons.
  *Journal of Geophysical Research: Solid Earth*, 120, 2648–2671.
* Wiese, D. N., Yuan, D.-N., Boening, C., Landerer, F. W., Watkins, M. M. (2023). JPL GRACE and GRACE-FO
  Mascon CRI Filtered, RL06.3Mv04. PO.DAAC. https://doi.org/10.5067/TEMSC-3JC634
* WMO and GWP. Integrated Drought Management Programme.
  https://wmo.int/activities/integrated-drought-management-programme-idmp/integrated-drought-management-programme

Further references are listed in [docs/methods.md](docs/methods.md).

## Citation and reuse

This work, including its methods, results, figures and text, was designed and carried out by
Dr. Ines Gasmi. Reuse is welcome with credit; presenting it, or substantial parts of it, without
attribution is not permitted under the licences below.

Gasmi, I. (2026). *Drought early warning for the Middle East and North Africa: forecasts, onset alerts and decision value*. Zenodo. https://doi.org/10.5281/zenodo.25136041

The text, figures and derived results are licensed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) (see
[LICENSE-CONTENT.md](LICENSE-CONTENT.md)); the code is under the [MIT licence](LICENSE). Both
require the copyright notice to be kept. Citation metadata is in [CITATION.cff](CITATION.cff).

Dr. Ines Gasmi works on climate adaptation and resilience, drought management and agricultural
science, and on turning satellite and climate data into evidence for policy.

Dr. Ines Gasmi · [ines-gasmi.netlify.app](https://ines-gasmi.netlify.app)
