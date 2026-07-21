# Data inventory and provenance (manuscript Table T1)

All datasets are free and openly licensed. In synthetic mode the equivalents are
generated locally by `caucasus_cdhw.data.synthetic` with the same variable names,
units and grid, so no code changes between modes.

## ERA5-Land surface (native 0.1°, ~9 km, land only)

Source (default): hourly ERA5-Land streamed from the DestinE Earth Data Hub ARCO
Zarr store (`reanalysis-era5-land-no-antartica-v0.zarr`) and aggregated to the
daily statistic locally. The CDS `derived-era5-land-daily-statistics` application
is kept as a fallback (`era5_land_source: cds`). Variable names below are the CDS
long names; the DestinE store keys them by the equivalent ECMWF short names.

| Internal name | CDS variable | Daily statistic | Units | Role |
|---|---|---|---|---|
| `t2m_max` | `2m_temperature` | daily maximum | K | heat component / predictor |
| `t2m_mean` | `2m_temperature` | daily mean | K | predictor |
| `d2m_mean` | `2m_dewpoint_temperature` | daily mean | K | VPD predictor |
| `swvl1` | `volumetric_soil_water_layer_1` | daily mean | m³/m³ | predictor |
| `swvl2` | `volumetric_soil_water_layer_2` | daily mean | m³/m³ | dry component / predictor |
| `swvl3` | `volumetric_soil_water_layer_3` | daily mean | m³/m³ | predictor |
| `pev` | `potential_evaporation` | daily | m | PET for SPEI |
| `evap` | `total_evaporation` | daily | m | predictor |
| `tp` | `total_precipitation` | daily sum | m | P for SPEI / predictor |
| `ssr` | `surface_net_solar_radiation` | daily | J/m² | predictor |
| `slhf` | `surface_latent_heat_flux` | daily mean | W/m² | coupling predictor |
| `sshf` | `surface_sensible_heat_flux` | daily mean | W/m² | Bowen-ratio predictor |
| `skt_max` | `skin_temperature` | daily maximum | K | predictor |
| `u10`,`v10` | `10m_*_component_of_wind` | daily mean | m/s | predictor |

## ERA5 pressure levels (0.25°, ~31 km) — synoptic predictors

CDS dataset: `reanalysis-era5-pressure-levels` (12 UTC), regridded to 0.1°.

| Internal name | CDS variable | Level (hPa) | Role |
|---|---|---|---|
| `z500` | `geopotential` → height | 500 | ridging / blocking |
| `t850` | `temperature` | 850 | warm advection |
| `q700`,`q850` | `specific_humidity` | 700, 850 | moisture |
| `u250` | `u_component_of_wind` | 250 | jet proxy |
| `u850`,`v850` | `u/v_component_of_wind` | 850 | low-level flow |

## ERA5 single levels (0.25°) — synoptic context

CDS dataset: `reanalysis-era5-single-levels` (12 UTC).

| Internal name | CDS variable | Role |
|---|---|---|
| `msl` | `mean_sea_level_pressure` | predictor / anomaly |
| `viwve` | `vertical_integral_of_eastward_water_vapour_flux` | moisture flux |
| `viwvn` | `vertical_integral_of_northward_water_vapour_flux` | moisture flux |

## Static fields

| Internal name | Source | Role |
|---|---|---|
| `orography` | ERA5 surface `geopotential` / g | elevation, sub-regions |
| `land_sea_mask` | ERA5 `land_sea_mask` | masking |
| `slope` | derived from orography gradient | static predictor |
| `distance_to_coast` | derived from land–sea mask | positional predictor |

## Time range and baseline

* Analysis period: 1991–2024 daily (extendable to 1981 if event counts are low).
* Climatological baseline for all percentiles / standardized indices: **1991–2020** (WMO normal).
