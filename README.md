# Refrigerant-Aware Machine Learning for Early Thermal Hotspot Detection and Energy-Efficient Cooling in Data Centers

**Authors:** Muddisetty Ramya Sree Lakshmi, N Prashanth, Dr. Deepa Gupta  
**Affiliation:** Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Bengaluru, India  
**Course / Track:** 26DS601 Machine Learning Project  
**Dataset:** `DC-HVAC-DT23` Direct-Expansion (DX) CRAC Telemetry (`9,570` rows $\times$ `30` columns, 15-minute sampling)

---

## Repository Structure

```text
.
├── README.md                                  # Project overview and quick-start instructions
├── requirements.txt                           # Python package dependencies
├── .gitignore                                 # Excludes caches, checkpoints, and generated outputs
│
├── data/
│   └── ml_dataset.csv                         # Raw 15-minute CRAC telemetry dataset (9,570 x 30)
│
└── notebooks/                                 # Leakage-free 9-notebook experimental pipeline
    ├── README.md                              # Detailed execution guide (01 -> 09, profiles, split)
    ├── common.py                              # Shared split, fold, feature-policy & helper module
    ├── 01_EDA_Preprocessing_Split.ipynb       # EDA + single stratified day-block 80/20 split & 5-fold CV
    ├── 02_Classification.ipynb                # 18 classifiers across 12 setups (Plain/SMOTE/FS)
    ├── 03_Regression.ipynb                    # 16 regressors across 6 feature configurations
    ├── 04_Statistical_Testing_and_LR_Decay.ipynb # Friedman/Wilcoxon tests + LR decay schedules
    ├── 05_Ablation_Air_vs_Refrigerant_vs_Engineered.ipynb # 3-tier ablation & HGBP valve analysis
    ├── 06_Forecast_15min.ipynb                # 15-minute lookahead forecasting vs persistence
    ├── 07_ASHRAE_Classifier_Class_Weights.ipynb # Class-weighted & thresholded ASHRAE classification
    ├── 08_Setpoint_Headroom_and_Energy.ipynb  # Setpoint elevation headroom & energy audit
    ├── 09_Feature_Audit_and_Policy.ipynb      # Feature leakage audit & derived-column policy
    └── legacy_benchmark/                      # Earlier 4-notebook IEEE benchmark suite (output-stripped)
        ├── ASS_2_REGRESSION_PROJECT_STATISTICAL_TESTING_(INCLUDED).ipynb
        ├── PROJECT_Classification.ipynb
        ├── PROJECT_NOVELTY_EXTENSIONS.ipynb
        └── PROJECT_REGRESSION.ipynb
```

---

## Core Contributions

1. **Physics-Informed Thermodynamic Feature Engineering:**  
   Derives four Rankine vapor-compression cycle invariants ($r_p$, $\Delta T_{\text{sub}}$, $\Delta T_{\text{fd}}$, $\Delta T_{\text{exp}}$) from DX refrigeration telemetry alongside 8 air-side and 9 raw refrigerant sensors.
2. **Leakage-Safe Day-Block Evaluation (`notebooks/01`–`09`):**  
   Enforces a single calendar-day-blocked stratified 80/20 split (`fingerprint: 4391c35cba771623`) with in-fold imputation, scaling, SMOTE, and feature selection via `notebooks/common.py`.
3. **15-Minute Lookahead Thermal Forecasting & ASHRAE Classification:**  
   Evaluates 15-minute-ahead rack inlet temperature prediction ($\hat{T}_{t+15}$) against persistence baselines and multi-class ASHRAE thermal regime detection (`Overcooled < 18°C`, `Normal 18–22°C`, `Hotspot Warning > 22°C`).
4. **Prescriptive Setpoint Headroom & Energy Optimization:**  
   Quantifies safe supply-air setpoint elevation headroom and projected cooling energy savings while maintaining zero thermal violations.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Notebooks

Run the notebooks inside `notebooks/` in sequential order (`01` through `09`):

```bash
cd notebooks
jupyter notebook
```

- `common.py` automatically locates `data/ml_dataset.csv` and supports `"smoke"`, `"standard"` (default), and `"full"` run profiles.
- See [notebooks/README.md](notebooks/README.md) for detailed execution notes on each notebook.
