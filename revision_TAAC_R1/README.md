# Revision material (TAAC resubmission R1)

This folder adds the data, results and code of the analyses made in response to the reviewers of

> Aprianto R, Tawaqqal A, Syaharuddin. *Machine-learning forecasts catch more drought-onset episodes than persistence at a 14-day lead in Nusa Tenggara, Indonesia, but most of their watches are false alarms.* Submitted to Theoretical and Applied Climatology (revised version).

The rest of this repository (code/, data/, results_rev6/, paper_analysis_rev6/) is unchanged from the previous version. It holds the original NASA POWER inputs, the REV6 pipeline and the archived daily forecasts used in the main analysis.

## Contents

| Folder | What it holds |
|---|---|
| `data_bilinear/` | NASA POWER inputs bilinearly interpolated to each site from the four surrounding MERRA-2 cells (0.5° × 0.625°). Daily, 1996–2025, same format as `data/`. Used in Section 2.11 / 3.10 of the paper. |
| `data_era5land/` | Daily inputs and target built from ERA5-Land hourly point series (nearest 0.1° land grid point; for C07 and C09 the neighbouring point 0.1° away, because the nearest is sea). Local days (UTC+8): precipitation and shortwave radiation summed, temperature, relative humidity (from 2-m dew point) and 2-m wind (FAO-56 reduction of 10-m wind) averaged. Column `GWETROOT` here is ERA5-Land root-zone volumetric soil water, the depth-weighted mean of layers 0–7, 7–28 and 28–100 cm (m³ m⁻³), not POWER soil wetness. The meteorological values of 1 January 1996 are back-filled from 2 January (first local day incomplete). |
| `results_sensitivity/` | Output of the sensitivity runs: the unchanged REV6 code, run in-domain for RF, TCN and LSTM at 7 and 14 days on `data_bilinear` and `data_era5land`, plus a control run of the RF on the original POWER inputs. Run on Kaggle (GPU); `environment.json` gives the software versions. The control run reproduces the archived REV6 RF forecasts to machine precision (largest difference 2 × 10⁻¹⁵). Same file layout as `results_rev6/parts/`. |
| `tables/` | Every table computed for the revision (CSV), including Tables 3b and 7–10 of the paper and Tables S11–S16 of Online Resource 1. See the list below. |
| `figures/` | Revised Fig. 1, showing the actual MERRA-2 cells. |
| `scripts/` | `download_revision_data.py` downloads the POWER neighbour cells, NOAA GSOD station records, ERA5-Land point series (Copernicus CDS account needed) and Natural Earth land polygons. `rev_taac_sensitivity_kaggle.ipynb` is the Kaggle notebook of the sensitivity runs. `revision_analyses_TAAC_R1.ipynb` holds all revision computations as they were run, with their recorded outputs; its paths refer to the analysis environment. `rhelp.py` holds the shared helpers (alert rule, scores, episode matching) loaded by those cells. `rf_lean.py` is a lower-memory RF retraining used for a preliminary check; it gives the same forecasts as the original RF with less memory. |

## Tables

| File | Content (paper location) |
|---|---|
| `T_rmse_absolute.csv` | Absolute RMSE by method, target and lead (Table 3b) |
| `T_pp_summary_D1_and_m1.csv` | Day, onset and episode scores for every method and correction, at D1 and at −1.0 (Table 7, Section 3.8) |
| `T_dCSI_vsPersSame_allpp.csv` | Differences from equally corrected persistence with bootstrap intervals, D1 and −1.0 (Section 3.8) |
| `T_thr_nesting.csv` | Nesting of alert levels after the threshold shift (Table S2) |
| `T_by_year_h14.csv`, `T_onset_events_h14.csv` | Episode results by test year and every observed onset (Section 3.8) |
| `T_episode_by_season_h14.csv` | Episode results by season of onset (Table 8) |
| `T_episode_by_cell_h14.csv`, `T_land_fraction_vs_skill.csv`, `T_grid_position.csv` | Episode results by cell, land fraction, distance to cell edge (Table S15, Section 2.1) |
| `T_alerts_by_phase_h14.csv` | Alerts by drought phase (Table S14) |
| `T_onset_issue_state_h14.csv` | Issue-day state of caught and missed onsets (Section 4.2) |
| `T_category_freq_by_season.csv` | Category frequencies by season and period (Table S13) |
| `T_pp_summary_D1_midrankSSI.csv`, `T_dCSI_midrankSSI.csv` | Results with mid-rank ties in the SSI (Table S12) |
| `T_station_vs_power.csv` | POWER against NOAA GSOD stations (Table S11) |
| `T_era5land_vs_power_inputs.csv` | ERA5-Land inputs compared with POWER (Section 2.11) |
| `T_data_sensitivity_all.csv` | Sensitivity runs, full results (Table 9, Table S16) |

## Sources and licences

- **NASA POWER:** public domain. Data were obtained from the NASA Langley Research Center POWER Project, funded through the NASA Earth Science Directorate Applied Science Program.
- **ERA5-Land:** Muñoz-Sabater et al. (2021), https://doi.org/10.5194/essd-13-4349-2021, retrieved from the Copernicus Climate Change Service Climate Data Store (dataset "ERA5-Land hourly time-series data from 1950 to present"). The daily series in `data_era5land/` contain modified Copernicus Climate Change Service information 2026; neither the European Commission nor ECMWF is responsible for any use of this information.
- **NOAA GSOD:** NOAA National Centers for Environmental Information. Only the derived comparison table is included; the station files can be downloaded with `download_revision_data.py gsod`.
- **Natural Earth:** 1:10m land polygons, public domain. Used for Fig. 1 and the land fractions.
- **Derived data and tables in this folder:** CC BY 4.0, like the rest of the data in this archive.
- **Code:** MIT licence.
