# Data

## Files in `processed/`

| File | Rows | Description |
|---|---|---|
| `Merged_Dataset_6States_6Crops.csv` | 20,249 | District × crop × season × year records (2000–2019): yield, area, soil pH, irrigation, seasonal climate, NDVI phenology, agronomic indices |
| `v2_climate_features.csv` | 8,288 | Season-specific climate rebuilt from daily/monthly ERA5: Tmax/Tmin/Tmean, VPD, GDD (base 5/10/15 °C), degree days, heat days, monthly profiles, pre-season rain, past-only SPI-3, past-only irrigation with an imputation flag |
| `dashboard_unit_profiles.csv` | 1,414 | Each production unit's 2015–2019 mean conditions plus yield history as of 2020 (used by the dashboard and the quickstart) |
| `dashboard_temperature_response.csv` | 5,888 | Change in heat days, degree days, GDD, VPD and monthly Tmax per district-season for warming of −2 to +5 °C, re-counted from daily ERA5 |

**Coverage:** Gujarat, Karnataka, Madhya Pradesh, Maharashtra, Punjab and Tamil Nadu; 185 districts; rice,
wheat, maize, jowar (sorghum), groundnut and cotton (lint); Kharif, Rabi, Summer and Whole Year.

Yield is in t/ha; cotton is reported as **lint**.

## Sources and licences

| Data | Provider | Use |
|---|---|---|
| District crop statistics (area, production, yield) | Directorate of Economics and Statistics, Govt. of India | Open Government Data |
| ERA5 / ERA5-Land reanalysis (daily temperature, monthly rainfall, dry days) | ECMWF / Copernicus Climate Change Service | Contains modified Copernicus Climate Change Service information (2026) |
| MODIS NDVI phenology | NASA | Open |
| District soil-health summaries (pH) | Soil Health Card programme, Govt. of India | Open |
| Irrigation coverage | DES land-use statistics | Open |

## Rebuilding from raw files

The raw ERA5 and irrigation files are **not shipped** (several GB). To rebuild
`v2_climate_features.csv`, place them in `data/raw/` and run `python src/v2_climate_build.py`.

## Known data limitations

- About 9.8% of yields are identical across ≥ 3 districts of a state–crop–season–year (likely copied state averages).
- 2–20% of yields are whole numbers (possible rounding at source).
- Maharashtra irrigation exists only for 2000–2002, so 85% of Maharashtra rows are imputed (flagged).
- Vijayapura has no daily ERA5 temperature series and keeps the original values.
