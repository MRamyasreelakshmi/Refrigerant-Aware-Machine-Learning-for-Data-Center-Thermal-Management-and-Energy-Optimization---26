# Rack inlet temperature project - 9 notebooks

## What to upload to Colab (one folder, e.g. /content)
1. `ml_dataset.csv`
2. `common.py`
3. the 9 notebooks (`01_...` to `09_...`)

Run in order **01 to 09** (09 needs only 01; 05-08 need only 01; 04 needs 02 and 03). Use the **same `PROFILE`** in all notebooks.

| # | Notebook | Produces |
|---|---|---|
| 01 | EDA, preprocessing, **the one split** | `artifacts/split.csv`, `split_info.json` |
| 02 | Classification (assignment parts a-e): 18 models x 12 configurations, plots for every run | `results/clf_*`, `results/plots/` |
| 03 | Regression (parts a, c, e): 16 models x 6 configurations, plots for every run | `results/reg_*`, `results/plots/` |
| 04 | Statistical tests + learning-rate decay | `results/stat_*`, `lr_decay_results.csv` |
| 05 | Ablation: air vs +refrigerant vs +engineered, **repeated grouped CV (5x5) and the HGBP-valve check** | `results/ablation_*` |
| 06 | 15-minute-ahead forecast vs persistence | `results/forecast_*` |
| 07 | ASHRAE classifier with class weights + threshold | `results/class_weight_results.csv` |
| 08 | Setpoint headroom and energy (accepts your setpoint log / manufacturer curve / saving value / yearly outdoor file) | `results/headroom_*`, `energy_*` |
| 09 | Feature audit and feature policy (which columns to keep) | `results/feature_policy_*` |

## How the split problem is solved
* Notebook 01 creates the 80/20 split **once** (stratified by class) and the 5 CV folds inside the 80 %. Default `SPLIT_MODE = "day_block"`: a whole calendar day is either train or test (also inside CV), because 15-minute rows are almost identical (96 % of test rows have a train row within 15 minutes under a random split; about 2 % with day blocks).
* Notebooks 02-09 only **load** the split, re-check it (no shared rows or days, fingerprint `4391c35cba771623` for seed 42) and print the fingerprint.
* Imputer, scaler, SMOTE and feature selection are fitted inside each fold on the fold-train rows only. The test set is used only for final numbers. Extra repeated folds (notebooks 05 and 09) are generated **inside the training part only**.
* Re-running 01 keeps results if the split is unchanged and deletes them if it changed.
* If your instructor requires a plain random stratified split, change `SPLIT_MODE = "random"` in notebook 01 and re-run everything (scores will be inflated; each notebook warns).

## Feature policy (notebook 09)
`FEATURE_POLICY` in `common.py` (default `"no derived columns"`, 23 of 28 columns). PUE, Cooling_Power_W, EER, AC_Cooling_Capacity_W and Cooling_Demand_kW are computed from other columns and are dropped; the season columns and the downstream temperatures are kept because removing them hurts (see notebook 09). The EDA in notebook 01 still shows all 28 columns.

## Run profiles (first code cell of each notebook)
`"smoke"` = a few quick models only to check that the code runs | `"standard"` (default) | `"full"` = biggest search budget.
Rough time on one CPU core (Colab free has 2 cores): regression about 25 min, classification about 1.5 h, notebooks 05 and 09 about 5-7 min each, the rest a few minutes. Results are saved after every model, so after a disconnect just run the cell again: finished models are skipped. **Never run two copies of the same notebook at the same time** (they overwrite each other's result files).

## Plots
Notebooks 02 and 03 show every model's plots in the notebook and save them to `results/plots/` (PNG per run, PDF per configuration). Set `SHOW_ALL_PLOTS = False` to only save them.

## Things to say honestly in the report
* Five separate periods with different weather: models generalise to new days of seen conditions, not to new seasons.
* The data have no setpoint column and the supply-air temperature barely varies: the energy saving per degC cannot be estimated from them; notebook 08 uses it as a labelled assumption unless you supply real data.
* No row exceeds 22.35 degC: "Hotspot Warning" means 22-22.35 degC.
* The CV score is also the tuning score (slightly optimistic); the test score is the honest one. The test set is only about 21 days, so intervals are wide.
