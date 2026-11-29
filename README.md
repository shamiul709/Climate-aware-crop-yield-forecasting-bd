# Climate-Aware Multi-Crop Yield Forecasting in Bangladesh

Code, data and results for:

- **Final Year Design Project (FYDP), Daffodil International University:** *Climate-Aware Multi-Crop Production Forecasting Across Bangladesh: A Machine Learning and Deep Learning Framework*
- **Journal manuscript (in preparation):** *Beyond Persistence: Climate-Aware Hybrid Learning for Multi-Crop Yield Forecasting in Bangladesh*

**Authors:** Md Rosafi AL Ashari, Md Shamiul Alim
**Supervisor:** Dr. Abdus Sattar · **Co-supervisor:** Mr. Shah Md Tanvir Siddiquee
Department of Computer Science and Engineering, Daffodil International University, Dhaka, Bangladesh

## Overview

We forecast next-season **yield (t/ha)** for **11 crops in all 64 districts** of Bangladesh. The crops are Aus, Aman and Boro rice, wheat, Kharif and Rabi maize, jute, lentil, rapeseed–mustard, onion and potato.

The data and test setup:

- **Yield panel:** 8,419 district–crop–year records for FY 2011-12 to 2024-25, read from 12 editions of the BBS *Yearbook of Agricultural Statistics*.
- **Weather:** daily NASA POWER weather for each district headquarters, turned into growth-stage, seasonal and extreme-weather features. The crop calendars come from AgriClimateBD.
- **Testing:** rolling-origin forecasts for FY 2021-22 to 2024-25 (2,602 records). Every forecast uses only earlier years.
- **Baseline:** persistence ("same as last year").

**Proposed hybrid model:** the average of a gradient-boosting ensemble (LightGBM + XGBoost + CatBoost) and the mean of three climate-sequence networks (LSTM, GRU, CNN-LSTM).

## Main results (test FY 2021-22 to 2024-25, log yield)

| Model | R² | R² anomaly | MAE | MSE | RMSE | Skill vs persistence | DM p |
|---|---|---|---|---|---|---|---|
| **Hybrid (proposed)** | **0.979** | **0.70** | **0.0760** | **0.0163** | **0.1278** | **17.4 %** | <0.001 |
| CNN-LSTM | 0.979 | 0.69 | 0.0770 | 0.0165 | 0.1284 | 16.6 % | <0.001 |
| LSTM | 0.978 | 0.69 | 0.0791 | 0.0170 | 0.1302 | 14.2 % | <0.001 |
| XGBoost | 0.978 | 0.68 | 0.0793 | 0.0173 | 0.1317 | 12.2 % | 0.006 |
| CatBoost | 0.977 | 0.67 | 0.0816 | 0.0177 | 0.1332 | 10.2 % | 0.050 |
| Random Forest | 0.977 | 0.67 | 0.0810 | 0.0180 | 0.1342 | 8.9 % | 0.051 |
| Linear Regression | 0.961 | 0.44 | 0.1261 | 0.0300 | 0.1731 | −51.7 % | – |
| Persistence (baseline) | 0.975 | 0.63 | 0.0762 | 0.0198 | 0.1406 | 0 | – |

Skill = 1 − MSE(model)/MSE(persistence). DM is a two-sided Diebold–Mariano test against persistence. Split-conformal 90 % prediction intervals reach about 90 % coverage. The full tables are in `results/`.

![Skill of the seven models](results/figures/fig_seven_model_skill.png)

## Repository structure

```
notebooks/
  01_build_panel.ipynb              BBS yearbook parsing, NASA POWER download, FAO-56 ET0, crop calendar, feature panel
  02b_final_models.ipynb            Persistence, Random Forest, XGBoost, CatBoost, LightGBM, GBM ensemble; ablation,
                                    unseen districts, conformal intervals, SHAP, year-by-year hindcast
  02c_linear_regression.ipynb       Linear Regression on the same data and test years
  03_deep_learning.ipynb            LSTM, GRU, CNN-LSTM on monthly climate sequences (GPU recommended)
  04_hybrid_and_final_results.ipynb Proposed hybrid model, final 7-model table, significance tests, intervals, figures
data/
  panel_features_v1.0.csv           Frozen district–crop–year panel with all climate features (output of notebook 01)
results/                            Saved test forecasts, final tables and figures
dashboard/
  app.py                            Streamlit "Crop Yield Forecaster" demo
  index.html                        Stand-alone offline version of the dashboard (open in a browser)
```

## How to reproduce

Run the notebooks in order: **01 → 02b → 02c → 03 → 04**.

**Google Colab (recommended)**

1. Create the folder `MyDrive/rosafi_thesis/` in Google Drive.
2. Put `panel_features_v1.0.csv` in it. To rebuild the panel from scratch with notebook 01, put the BBS yearbook PDFs (`Yearbook_YYYY.pdf`) and `AgriclimateBD.csv` there instead.
3. Open a notebook in Colab and choose **Runtime → Run all**. For notebook 03, choose **Runtime → Change runtime type → T4 GPU** first.

Each notebook writes its outputs to `MyDrive/rosafi_thesis/results/`.

Notebook 03 also needs `monthly_climate_2010_2025.csv`. Notebook 01 creates this file from NASA POWER.

**Local machine**

```bash
pip install -r requirements.txt
mkdir -p notebooks/rosafi_thesis/results
cp data/panel_features_v1.0.csv notebooks/rosafi_thesis/
cd notebooks && jupyter lab
```

Outside Colab, the notebooks read from `./rosafi_thesis/`.

To run only the final step, notebook 04, copy the three `results/rolling_predictions_*.csv` files into `notebooks/rosafi_thesis/results/` first.

**Dashboard**

```bash
streamlit run dashboard/app.py
```

## Data sources

- Bangladesh Bureau of Statistics, *Yearbook of Agricultural Statistics* (editions 2012–2025): district area and production.
- NASA POWER daily agro-climatology API (Jan 2010 – Sep 2025), https://power.larc.nasa.gov
- AgriClimateBD (2022): crop calendars.

## License

Code is released under the MIT License (see `LICENSE`). The data come from the public sources above; please cite them.

## Citation

If you use this code or dataset, please cite the FYDP report or the journal article, once it is published.
