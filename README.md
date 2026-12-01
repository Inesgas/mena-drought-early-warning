# Forecasting agricultural drought in the Middle East and North Africa

Forecasts of vegetation drought one, three and six months ahead for the farmland and rangeland of
the Middle East and North Africa, built from satellite and climate data for 2001–2024 and tested
on 2019–2024, years the models never saw. The question is practical: where can drought be seen
coming early enough to act, and what is a forecast worth to the people who have to decide?

![How far ahead vegetation drought can be forecast](outputs/figures/skill_horizon_map.png)

## Key findings

* **Drought can be forecast six months ahead in much of the region.** 95 of the 216 grid cells
  that can be scored have useful skill at six months, most of them in Iran, Mauritania, Morocco,
  Algeria and Sudan.
* **The forecast beats the obvious alternative at every lead.** Assuming next month looks like
  this month is no better than the seasonal average at six months (−0.04). The best model keeps
  28% of the possible improvement over it.
* **Knowing how a place responds to drought matters most.** How long each place's vegetation
  remembers a dry spell, and whether it usually stays green, adds +0.044 in skill at six months,
  the largest single gain.
* **Irrigation is where weather-based forecasts stop working.** Six-month skill falls from 0.44 in
  mostly rain-fed areas to 0.13 where irrigation keeps vegetation green. Triggers based on weather
  should not be used for Egypt or Saudi Arabia.
* **The forecast has real value for early action.** For an agency whose early action costs a fifth
  of the loss it avoids, the one-month forecast delivers 55% of the value of a perfect forecast
  and the three-month forecast 34%. Acting on persistence at three months loses money.

## Skill

![Forecast skill](outputs/figures/forecast_skill.png)

Brier skill score against the seasonal average (1 = perfect, 0 = no better), test years 2019–2024:

| Lead | Persistence | Logistic | Boosted trees | + drought memory | + memory + GRACE storage |
|---|---|---|---|---|---|
| 1 month | 0.44 | 0.58 | 0.62 | 0.63 | 0.63 |
| 3 months | 0.13 | 0.35 | 0.40 | 0.42 | 0.43 |
| 6 months | −0.04 | 0.18 | 0.23 | 0.28 | 0.24 |

## Value for decisions

![Economic value](outputs/figures/economic_value.png)

The relative economic value (Richardson, 2000) measures how much of the benefit of a perfect
forecast a user captures, for any ratio between the cost of acting early and the loss avoided.

## Country triggers

A country is treated as in drought when at least 40% of its vegetated land is, and the trigger
fires when the mean forecast probability passes 0.5. Three months ahead:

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

Egypt and Saudi Arabia are left out of any weather-based trigger: their vegetation is almost
entirely irrigated.

## How far the results can be trusted

* **A clean test.** All scores come from 2019–2024, with every input fitted on 2001–2015. Six
  years with a long Maghreb drought in the middle is a short record, so confidence intervals are
  reported where possible.
* **Holds across drought definitions.** The gain over persistence holds for drought thresholds
  from mild to severe.
* **Not a yield forecast.** Against FAO wheat and barley yields, the January forecast for April
  does no better than January's own vegetation condition. The forecasts warn of vegetation stress;
  they do not predict harvests.
* **Storage data are still unproven.** GRACE storage helps slightly at three months but not at six
  once its gaps are handled without using future data. Several ways of treating the missing months
  were compared on 2010–2018 and give nearly the same result.

The set-up, the treatment of missing data, the sensitivity tests and the limits are documented in
[docs/methods.md](docs/methods.md).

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
