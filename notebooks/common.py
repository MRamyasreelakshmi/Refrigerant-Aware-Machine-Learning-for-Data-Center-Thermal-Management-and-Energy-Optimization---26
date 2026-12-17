"""
common.py  -  shared helpers for the rack-inlet-temperature project.

EVERY notebook imports this file.  Its main job is to make the data split
impossible to get wrong:

  * notebook 01 creates the split ONCE and saves it to artifacts/split.csv
  * every other notebook only LOADS that file (load_split) and checks a fingerprint
  * the 5 cross-validation folds live INSIDE the 80% train part and are saved too
  * scaler / imputer / feature selection / SMOTE are always fitted on the
    training part of ONE fold only, never on validation or test rows
"""
import os, json, time, hashlib, warnings, itertools
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# 0. Constants
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
K_FOLDS = 5
TEST_FRACTION = 0.20
DATA_FILE = "ml_dataset.csv"
ART = "artifacts"
RES = "results"
TIME_COL = "Time"
TARGET = "Rack_Inlet_Air_Temp_C"

# ASHRAE class H1 style bands used in the project
LOW, HIGH, ALLOWABLE = 18.0, 22.0, 25.0
CLASS_NAMES = ["Overcooled", "Normal", "Hotspot Warning"]   # <18, 18-22, >22 degC

AIR = ["Outdoor_Temperature_C", "IT_Load_W", "Hot_Aisle_Temp_C",
       "AC_Unit_Inlet_Air_Temp_C", "AC_Unit_Outlet_Air_Temp_C", "Air_Flow_Rate_Ls",
       "Evaporator_Fan_Speed_Avg_pct", "Air_Filter_Differential_Pressure_Pa"]
REF = ["Suction_Pressure_kPa", "Discharge_Pressure_kPa",
       "Suction_Line_Refrigerant_Temp_C", "Discharge_Line_Refrigerant_Temp_C",
       "Refrigerant_Temp_After_Receiver_C", "Filter_Drier_Inlet_Refrigerant_Temp_C",
       "Filter_Drier_Outlet_Refrigerant_Temp_C", "Evaporator_Superheat_Temp_C",
       "HGBP_Valve_Position_pct"]
ENG = ["Pressure_Ratio", "Condenser_Subcooling_DeltaT",
       "Filter_Drier_DeltaT", "Refrigerant_Expansion_DeltaT"]

# Feature policy used by notebooks 02, 03, 04 (decided in notebook 09): the 5 derived columns are dropped because they are
# computed from other columns and add no information.  Other policies: see POLICIES / policy_features().
FEATURE_POLICY = "no derived columns"

N_JOBS = max(1, (os.cpu_count() or 1))

# Run-time profiles: 'smoke' only checks that the code runs, 'standard' is the
# normal choice, 'full' uses the biggest search budgets.
PROFILES = {
    "smoke":    dict(n_iter=1,  tree_scale=0.08, grid_cap=1,  mlp_iter=40,  k_select=14, only=("Logistic Regression", "KNN", "Decision Tree", "LightGBM", "Ridge", "Baseline: majority class", "Baseline: train mean")),
    "standard": dict(n_iter=6,  tree_scale=0.5,  grid_cap=12, mlp_iter=300, k_select=14),
    "full":     dict(n_iter=10, tree_scale=1.0,  grid_cap=24, mlp_iter=500, k_select=14),
}
PROFILE_NAME = "standard"


def set_profile(name):
    global PROFILE_NAME
    assert name in PROFILES, f"profile must be one of {list(PROFILES)}"
    PROFILE_NAME = name
    print(f"[common] run profile = {name}  {PROFILES[name]}  | cpu cores = {N_JOBS}")


def P():
    return PROFILES[PROFILE_NAME]


def ne(n):
    """scale a tree count by the profile"""
    return max(5, int(round(n * P()["tree_scale"])))


def ensure_dirs():
    for d in (ART, RES, f"{RES}/preds"):
        os.makedirs(d, exist_ok=True)


# --------------------------------------------------------------------------- #
# 1. Data, labels, engineered features
# --------------------------------------------------------------------------- #
def to_class(y):
    """0 = Overcooled (<18), 1 = Normal (18-22), 2 = Hotspot Warning (>22)"""
    y = np.asarray(y, dtype=float)
    return np.where(y < LOW, 0, np.where(y <= HIGH, 1, 2)).astype(int)


def add_engineered(df):
    df = df.copy()
    df["Pressure_Ratio"] = df["Discharge_Pressure_kPa"] / df["Suction_Pressure_kPa"].replace(0, np.nan)
    df["Condenser_Subcooling_DeltaT"] = df["Discharge_Line_Refrigerant_Temp_C"] - df["Refrigerant_Temp_After_Receiver_C"]
    df["Filter_Drier_DeltaT"] = df["Filter_Drier_Inlet_Refrigerant_Temp_C"] - df["Filter_Drier_Outlet_Refrigerant_Temp_C"]
    df["Refrigerant_Expansion_DeltaT"] = df["Refrigerant_Temp_After_Receiver_C"] - df["Suction_Line_Refrigerant_Temp_C"]
    return df


def read_raw():
    candidates = [DATA_FILE, os.path.join("..", "data", "ml_dataset.csv"), os.path.join("data", "ml_dataset.csv")]
    path = next((p for p in candidates if os.path.exists(p)), DATA_FILE)
    df = pd.read_csv(path)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], dayfirst=True)
    return df


def fingerprint(row_ids_train, row_ids_test, mode, seed):
    h = hashlib.sha256()
    h.update(np.asarray(sorted(row_ids_train), dtype=np.int64).tobytes())
    h.update(b"|")
    h.update(np.asarray(sorted(row_ids_test), dtype=np.int64).tobytes())
    h.update(f"|{mode}|{seed}".encode())
    return h.hexdigest()[:16]


def leakage_audit(df, set_col="set", step_minutes=15, windows=(1, 4, 96)):
    """share of TEST rows that have a TRAIN row within +-w time steps"""
    t = df[TIME_COL].values.astype("datetime64[m]").astype(np.int64)
    is_tr = (df[set_col] == "train").values
    is_te = (df[set_col] == "test").values
    tr_t = np.sort(t[is_tr])
    out = {}
    for w in windows:
        lim = w * step_minutes
        pos = np.searchsorted(tr_t, t[is_te])
        left = np.where(pos > 0, np.abs(t[is_te] - tr_t[np.clip(pos - 1, 0, len(tr_t) - 1)]), 10**9)
        right = np.where(pos < len(tr_t), np.abs(tr_t[np.clip(pos, 0, len(tr_t) - 1)] - t[is_te]), 10**9)
        out[w * step_minutes] = float(np.mean(np.minimum(left, right) <= lim))
    return out


class Split:
    """Container returned by load_split()"""
    pass


def load_split(verbose=True):
    """Load the ONE saved split and verify it.  Never creates or changes a split."""
    for f in (DATA_FILE, f"{ART}/split.csv", f"{ART}/split_info.json"):
        if not os.path.exists(f):
            raise FileNotFoundError(f"'{f}' not found. Run notebook 01 first and keep all files in the same folder.")
    ensure_dirs()
    df = read_raw()
    sp = pd.read_csv(f"{ART}/split.csv")
    info = json.load(open(f"{ART}/split_info.json"))
    assert len(sp) == len(df), "split.csv does not match the dataset length"
    assert (pd.to_datetime(sp[TIME_COL]).values == df[TIME_COL].values).all(), "split.csv rows are not in the dataset order"
    df = pd.concat([df, sp[["row_id", "set", "cv_fold", "day_id", "segment"]]], axis=1)
    df = add_engineered(df)
    df["cls"] = to_class(df[TARGET])

    tr = df[df["set"] == "train"].reset_index(drop=True)
    te = df[df["set"] == "test"].reset_index(drop=True)
    fp = fingerprint(tr["row_id"], te["row_id"], info["mode"], info["seed"])
    assert fp == info["fingerprint"], "split fingerprint changed - split.csv was modified!"
    assert len(set(tr["row_id"]) & set(te["row_id"])) == 0, "row appears in train AND test"
    assert tr["cv_fold"].between(0, K_FOLDS - 1).all() and te["cv_fold"].isna().all()
    if info["mode"] == "day_block":
        assert len(set(tr["day_id"]) & set(te["day_id"])) == 0, "a calendar day appears in train AND test"
        for k in range(K_FOLDS):
            d_va = set(tr.loc[tr.cv_fold == k, "day_id"]); d_tr = set(tr.loc[tr.cv_fold != k, "day_id"])
            assert len(d_va & d_tr) == 0, f"day shared between CV train and validation (fold {k})"

    S = Split()
    S.df, S.train, S.test, S.info, S.fingerprint = df, tr, te, info, fp
    S.folds = [(np.where(tr["cv_fold"].values != k)[0], np.where(tr["cv_fold"].values == k)[0]) for k in range(K_FOLDS)]
    S.all_features = [c for c in df.columns if c not in
                      [TIME_COL, TARGET, "row_id", "set", "cv_fold", "day_id", "segment", "cls"] + ENG]      # the 28 raw columns
    S.features = policy_features(S, FEATURE_POLICY)                                                          # what notebooks 02/03/04 use
    S.feature_policy = FEATURE_POLICY
    S.groups = tr["day_id"].values
    if verbose:
        print("=" * 78)
        print(f"SPLIT OK | mode = {info['mode']} | fingerprint = {fp} | seed = {info['seed']}")
        print(f"train rows = {len(tr)} | test rows = {len(te)} | {K_FOLDS} CV folds inside train")
        print(f"feature policy = '{S.feature_policy}' -> {len(S.features)} of {len(S.all_features)} columns")
        print("class counts train:", np.bincount(tr['cls'], minlength=3).tolist(),
              "| test:", np.bincount(te['cls'], minlength=3).tolist())
        if info["mode"] != "day_block":
            print("WARNING: split mode is 'random'. Neighbouring 15-min rows can sit in train AND test, so scores are inflated.")
        print("=" * 78)
    return S


# --------------------------------------------------------------------------- #
# 2. Fold preparation (scaler / SMOTE fitted on the fold-train part only)
# --------------------------------------------------------------------------- #
def prepare_folds(S, features, task, balanced=False, seed=RANDOM_STATE):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    Xall = S.train[features].values.astype(float)
    Xte0 = S.test[features].values.astype(float)
    y = S.train[TARGET].values if task == "reg" else S.train["cls"].values
    out = []
    for k, (tr, va) in enumerate(S.folds):
        imp = SimpleImputer(strategy="median").fit(Xall[tr])
        sc = StandardScaler().fit(imp.transform(Xall[tr]))
        f = lambda A: sc.transform(imp.transform(A))
        d = dict(k=k, tr_idx=tr, va_idx=va, features=list(features),
                 Xtr=f(Xall[tr]), ytr=y[tr], Xva=f(Xall[va]), yva=y[va], Xte=f(Xte0))
        if balanced:
            from imblearn.over_sampling import SMOTE
            d["Xtr_b"], d["ytr_b"] = SMOTE(random_state=seed).fit_resample(d["Xtr"], d["ytr"])
        out.append(d)
    return out


# --------------------------------------------------------------------------- #
# 3. Feature selection (always inside a fold)
# --------------------------------------------------------------------------- #
FS_METHODS = ["F-test", "Mutual Info", "RFE", "L1", "RF importance"]


def fs_select(method, X, y, task, k, seed=RANDOM_STATE):
    """return the indices of the k best columns, fitted on (X,y) only"""
    from sklearn.feature_selection import (SelectKBest, f_regression, f_classif, mutual_info_regression,
                                           mutual_info_classif, RFE)
    from sklearn.linear_model import Ridge, LogisticRegression, LassoCV
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    k = min(k, X.shape[1])
    if method == "F-test":
        sel = SelectKBest(f_regression if task == "reg" else f_classif, k=k).fit(X, y)
        return np.sort(np.where(sel.get_support())[0])
    if method == "Mutual Info":
        fn = mutual_info_regression if task == "reg" else mutual_info_classif
        sc = fn(X, y, random_state=seed)
        return np.sort(np.argsort(sc)[::-1][:k])
    if method == "RFE":
        est = Ridge(alpha=1.0) if task == "reg" else LogisticRegression(max_iter=500)
        sel = RFE(est, n_features_to_select=k, step=2).fit(X, y)
        return np.sort(np.where(sel.get_support())[0])
    if method == "L1":
        if task == "reg":
            m = LassoCV(cv=3, random_state=seed, max_iter=5000).fit(X, y)
            imp = np.abs(m.coef_)
        else:
            m = LinearSVC(penalty="l1", dual=False, C=0.05, max_iter=3000, random_state=seed).fit(X, y)
            imp = np.abs(m.coef_).max(axis=0)
        return np.sort(np.argsort(imp)[::-1][:k])
    if method == "RF importance":
        RF = RandomForestRegressor if task == "reg" else RandomForestClassifier
        m = RF(n_estimators=ne(150), max_depth=12, random_state=seed, n_jobs=N_JOBS).fit(X, y)
        return np.sort(np.argsort(m.feature_importances_)[::-1][:k])
    raise ValueError(method)


def get_fs_cols(prepared, task, method, balanced):
    """per-fold column indices for one FS method (cached on disk, fitted per fold)"""
    ensure_dirs()
    path = f"{ART}/fs_cache_{task}_{PROFILE_NAME}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    out = []
    for d in prepared:
        fh = hashlib.md5(",".join(d["features"]).encode()).hexdigest()[:8]
        key = f"{method}|bal={balanced}|k={P()['k_select']}|feat={fh}|fold={d['k']}"
        if key not in cache:
            X = d["Xtr_b"] if balanced else d["Xtr"]
            y = d["ytr_b"] if balanced else d["ytr"]
            cache[key] = fs_select(method, X, y, task, P()["k_select"]).tolist()
            json.dump(cache, open(path, "w"))
        out.append(np.array(cache[key]))
    return out


# --------------------------------------------------------------------------- #
# 4. Metrics
# --------------------------------------------------------------------------- #
def clf_scores_to_auc(y, score):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(score.shape[1]):
        yb = (y == c).astype(int)
        if 0 < yb.sum() < len(yb):
            aucs.append(roc_auc_score(yb, score[:, c]))
    return float(np.mean(aucs)) if aucs else np.nan


def clf_metrics(y, pred, score=None):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, balanced_accuracy_score)
    lab = [0, 1, 2]
    m = dict(acc=accuracy_score(y, pred),
             macro_f1=f1_score(y, pred, average="macro", labels=lab, zero_division=0),
             macro_prec=precision_score(y, pred, average="macro", labels=lab, zero_division=0),
             macro_rec=recall_score(y, pred, average="macro", labels=lab, zero_division=0),
             bal_acc=balanced_accuracy_score(y, pred),
             hot_prec=precision_score(y == 2, pred == 2, zero_division=0),
             hot_rec=recall_score(y == 2, pred == 2, zero_division=0),
             hot_f1=f1_score(y == 2, pred == 2, zero_division=0))
    m["auc"] = clf_scores_to_auc(y, score) if score is not None else np.nan
    return m


def reg_metrics(y, pred):
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    m = dict(r2=r2_score(y, pred), rmse=float(np.sqrt(mean_squared_error(y, pred))),
             mae=mean_absolute_error(y, pred))
    hot = np.asarray(y) > HIGH
    m["rmse_hot"] = float(np.sqrt(np.mean((np.asarray(y)[hot] - np.asarray(pred)[hot]) ** 2))) if hot.sum() else np.nan
    return m


# --------------------------------------------------------------------------- #
# 5. Model zoo (profiles control search size)
# --------------------------------------------------------------------------- #
def _spec(factory, space, search):
    return dict(factory=factory, space=space, search=search)


def clf_specs():
    from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier,
                                  AdaBoostClassifier, HistGradientBoostingClassifier)
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    rs = RANDOM_STATE
    mi = P()["mlp_iter"]
    return {
        "Logistic Regression": _spec(lambda: LogisticRegression(max_iter=2000, random_state=rs), dict(C=[0.1, 1, 10]), "grid"),
        "KNN": _spec(lambda: KNeighborsClassifier(), dict(n_neighbors=[3, 5, 11, 21], weights=["uniform", "distance"]), "grid"),
        "Gaussian NB": _spec(lambda: GaussianNB(), dict(var_smoothing=[1e-9, 1e-8, 1e-6, 1e-4]), "grid"),
        "Decision Tree": _spec(lambda: DecisionTreeClassifier(random_state=rs),
                               dict(max_depth=[None, 5, 10, 20], min_samples_leaf=[1, 5, 20]), "grid"),
        "LDA": _spec(lambda: LinearDiscriminantAnalysis(), [dict(solver=["svd"]), dict(solver=["lsqr"], shrinkage=[None, "auto"])], "grid"),
        "QDA": _spec(lambda: QuadraticDiscriminantAnalysis(), dict(reg_param=[0.001, 0.01, 0.1, 0.5]), "grid"),
        "Ridge Classifier": _spec(lambda: RidgeClassifier(random_state=rs), dict(alpha=[0.1, 1, 10, 100]), "grid"),
        "Linear SVM": _spec(lambda: LinearSVC(dual=False, max_iter=5000, random_state=rs), dict(C=[0.01, 0.1, 1]), "grid"),
        "Random Forest": _spec(lambda: RandomForestClassifier(random_state=rs, n_jobs=1),
                               dict(n_estimators=[ne(100), ne(200), ne(300)], max_depth=[None, 10, 20],
                                    min_samples_leaf=[1, 3, 5], max_features=["sqrt", 0.5]), "random"),
        "Extra Trees": _spec(lambda: ExtraTreesClassifier(random_state=rs, n_jobs=1),
                             dict(n_estimators=[ne(100), ne(200), ne(300)], max_depth=[None, 10, 20],
                                  min_samples_leaf=[1, 3, 5], max_features=["sqrt", 0.5, 1.0]), "random"),
        "Bagging": _spec(lambda: BaggingClassifier(estimator=DecisionTreeClassifier(random_state=rs), random_state=rs, n_jobs=1),
                         dict(n_estimators=[ne(30), ne(60), ne(100)], max_samples=[0.6, 0.8, 1.0], max_features=[0.7, 1.0]), "random"),
        "AdaBoost": _spec(lambda: AdaBoostClassifier(random_state=rs),
                          dict(n_estimators=[ne(50), ne(100), ne(200)], learning_rate=[0.05, 0.1, 0.5, 1.0]), "random"),
        "SGD": _spec(lambda: SGDClassifier(random_state=rs, max_iter=2000, tol=1e-3),
                     dict(loss=["hinge", "log_loss", "modified_huber"], alpha=[1e-5, 1e-4, 1e-3, 1e-2]), "random"),
        "MLP": _spec(lambda: MLPClassifier(random_state=rs, max_iter=mi, early_stopping=True),
                     dict(hidden_layer_sizes=[(64,), (128, 64)], alpha=[1e-4, 1e-3, 1e-2], learning_rate_init=[1e-3, 3e-3]), "random"),
        "HistGradientBoosting": _spec(lambda: HistGradientBoostingClassifier(random_state=rs),
                                      dict(learning_rate=[0.03, 0.1, 0.2], max_leaf_nodes=[15, 31, 63],
                                           max_iter=[ne(200), ne(400)], l2_regularization=[0.0, 1.0]), "random"),
        "XGBoost": _spec(lambda: XGBClassifier(random_state=rs, n_jobs=1, tree_method="hist", verbosity=0),
                         dict(n_estimators=[ne(200), ne(400)], max_depth=[3, 5, 7], learning_rate=[0.03, 0.1, 0.2],
                              subsample=[0.7, 1.0], colsample_bytree=[0.7, 1.0]), "random"),
        "LightGBM": _spec(lambda: LGBMClassifier(random_state=rs, n_jobs=1, verbose=-1, subsample_freq=1),
                          dict(n_estimators=[ne(200), ne(400)], num_leaves=[15, 31, 63], learning_rate=[0.03, 0.1, 0.2],
                               subsample=[0.7, 1.0], colsample_bytree=[0.7, 1.0]), "random"),
        "CatBoost": _spec(lambda: CatBoostClassifier(random_seed=rs, thread_count=1, verbose=0, allow_writing_files=False),
                          dict(iterations=[ne(300), ne(600)], depth=[4, 6, 8], learning_rate=[0.03, 0.1, 0.2],
                               l2_leaf_reg=[1, 3, 9]), "random"),
    }


def reg_specs():
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor,
                                  AdaBoostRegressor, HistGradientBoostingRegressor)
    from sklearn.neural_network import MLPRegressor
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    from catboost import CatBoostRegressor
    rs = RANDOM_STATE
    mi = P()["mlp_iter"]
    return {
        "Linear Regression": _spec(lambda: LinearRegression(), dict(fit_intercept=[True]), "grid"),
        "Ridge": _spec(lambda: Ridge(random_state=rs), dict(alpha=[0.01, 0.1, 1, 10, 100]), "grid"),
        "Lasso": _spec(lambda: Lasso(random_state=rs, max_iter=10000), dict(alpha=[1e-4, 1e-3, 1e-2, 1e-1]), "grid"),
        "ElasticNet": _spec(lambda: ElasticNet(random_state=rs, max_iter=10000),
                            dict(alpha=[1e-3, 1e-2, 1e-1], l1_ratio=[0.2, 0.5, 0.8]), "grid"),
        "Bayesian Ridge": _spec(lambda: BayesianRidge(), dict(alpha_1=[1e-6, 1e-4], lambda_1=[1e-6, 1e-4]), "grid"),
        "KNN": _spec(lambda: KNeighborsRegressor(), dict(n_neighbors=[3, 5, 11, 21], weights=["uniform", "distance"], p=[1, 2]), "grid"),
        "Decision Tree": _spec(lambda: DecisionTreeRegressor(random_state=rs),
                               dict(max_depth=[None, 5, 10, 20], min_samples_leaf=[1, 5, 20]), "grid"),
        "Random Forest": _spec(lambda: RandomForestRegressor(random_state=rs, n_jobs=1),
                               dict(n_estimators=[ne(100), ne(200), ne(300)], max_depth=[None, 10, 20],
                                    min_samples_leaf=[1, 3, 5], max_features=[0.5, 1.0]), "random"),
        "Extra Trees": _spec(lambda: ExtraTreesRegressor(random_state=rs, n_jobs=1),
                             dict(n_estimators=[ne(100), ne(200), ne(300)], max_depth=[None, 10, 20],
                                  min_samples_leaf=[1, 3, 5], max_features=[0.5, 1.0]), "random"),
        "Bagging": _spec(lambda: BaggingRegressor(estimator=DecisionTreeRegressor(random_state=rs), random_state=rs, n_jobs=1),
                         dict(n_estimators=[ne(30), ne(60), ne(100)], max_samples=[0.6, 0.8, 1.0], max_features=[0.7, 1.0]), "random"),
        "AdaBoost": _spec(lambda: AdaBoostRegressor(random_state=rs),
                          dict(n_estimators=[ne(50), ne(100), ne(200)], learning_rate=[0.05, 0.1, 0.5, 1.0]), "random"),
        "MLP": _spec(lambda: TransformedTargetRegressor(regressor=MLPRegressor(random_state=rs, max_iter=mi, early_stopping=True), transformer=StandardScaler()),
                     dict(regressor__hidden_layer_sizes=[(64,), (128, 64)], regressor__alpha=[1e-4, 1e-3, 1e-2], regressor__learning_rate_init=[1e-3, 3e-3]), "random"),   # target is standardised so the network does not have to learn a +20 degC offset
        "HistGradientBoosting": _spec(lambda: HistGradientBoostingRegressor(random_state=rs),
                                      dict(learning_rate=[0.03, 0.1, 0.2], max_leaf_nodes=[15, 31, 63],
                                           max_iter=[ne(200), ne(400)], l2_regularization=[0.0, 1.0]), "random"),
        "XGBoost": _spec(lambda: XGBRegressor(random_state=rs, n_jobs=1, tree_method="hist", verbosity=0),
                         dict(n_estimators=[ne(200), ne(400)], max_depth=[3, 5, 7], learning_rate=[0.03, 0.1, 0.2],
                              subsample=[0.7, 1.0], colsample_bytree=[0.7, 1.0]), "random"),
        "LightGBM": _spec(lambda: LGBMRegressor(random_state=rs, n_jobs=1, verbose=-1, subsample_freq=1),
                          dict(n_estimators=[ne(200), ne(400)], num_leaves=[15, 31, 63], learning_rate=[0.03, 0.1, 0.2],
                               subsample=[0.7, 1.0], colsample_bytree=[0.7, 1.0]), "random"),
        "CatBoost": _spec(lambda: CatBoostRegressor(random_seed=rs, thread_count=1, verbose=0, allow_writing_files=False),
                          dict(iterations=[ne(300), ne(600)], depth=[4, 6, 8], learning_rate=[0.03, 0.1, 0.2],
                               l2_leaf_reg=[1, 3, 9]), "random"),
    }


def baseline_specs(task):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    if task == "clf":
        return {"Baseline: majority class": _spec(lambda: DummyClassifier(strategy="most_frequent"), dict(strategy=["most_frequent"]), "grid")}
    return {"Baseline: train mean": _spec(lambda: DummyRegressor(strategy="mean"), dict(strategy=["mean"]), "grid")}


def candidates(spec):
    from sklearn.model_selection import ParameterGrid, ParameterSampler
    cap = P()["grid_cap"]
    if spec["search"] == "grid":
        cands = list(ParameterGrid(spec["space"]))
        if len(cands) > cap:
            rng = np.random.RandomState(RANDOM_STATE)
            cands = [cands[i] for i in sorted(rng.choice(len(cands), cap, replace=False))]
        return cands
    space = {k: list(v) for k, v in spec["space"].items()}
    n_total = int(np.prod([len(v) for v in space.values()]))
    return list(ParameterSampler(space, n_iter=min(P()["n_iter"], n_total), random_state=RANDOM_STATE))


# --------------------------------------------------------------------------- #
# 6. Tuning + fold-wise evaluation (one pass: fit -> validation fold + test set)
# --------------------------------------------------------------------------- #
def _score_matrix(est, X):
    if hasattr(est, "predict_proba"):
        return np.asarray(est.predict_proba(X))
    if hasattr(est, "decision_function"):
        s = np.asarray(est.decision_function(X))
        return s if s.ndim == 2 else np.column_stack([-s, s])
    return None


def _fit_eval(factory, params, d, cols, task, balanced):
    est = factory()
    est.set_params(**params)
    Xtr, ytr = (d["Xtr_b"], d["ytr_b"]) if (balanced and task == "clf") else (d["Xtr"], d["ytr"])
    t0 = time.time()
    try:
        est.fit(Xtr[:, cols], ytr)
    except Exception as e:                 # e.g. a singular covariance matrix: this candidate is simply invalid
        return dict(error=f"{type(e).__name__}: {e}"[:200], t=time.time() - t0)
    fix = (lambda a: np.asarray(a).ravel().astype(int)) if task == "clf" else (lambda a: np.asarray(a, dtype=float).ravel())
    out = dict(pva=fix(est.predict(d["Xva"][:, cols])), pte=fix(est.predict(d["Xte"][:, cols])), t=time.time() - t0)
    if task == "clf":
        out["sva"] = _score_matrix(est, d["Xva"][:, cols])
        out["ste"] = _score_matrix(est, d["Xte"][:, cols])
    return out


def _vote(preds, scores):
    """majority vote of fold models; ties are broken with the mean score"""
    preds = np.vstack(preds)
    n = preds.shape[1]
    counts = np.zeros((n, 3), dtype=int)
    for p in preds:
        counts[np.arange(n), p] += 1
    best = counts.max(axis=1, keepdims=True)
    tied = counts == best
    if scores is None:
        return np.where(tied, counts, -1).argmax(axis=1)
    ms = np.mean(scores, axis=0)
    ms = np.where(tied, ms, -np.inf)
    return ms.argmax(axis=1)


def tune_and_evaluate(spec, prepared, task, S, cols_per_fold=None, balanced=False):
    """
    For every candidate hyper-parameter set: fit on each fold-train part, score on that
    fold's validation part and predict the fixed test set.  The candidate with the best mean
    validation score wins; its 5 fold models are then combined on the test set
    (majority vote for classification, mean for regression).
    """
    from joblib import Parallel, delayed
    cands = candidates(spec)
    nf = len(prepared)
    if cols_per_fold is None:
        cols_per_fold = [np.arange(prepared[0]["Xtr"].shape[1])] * nf
    jobs = [(ci, k) for ci in range(len(cands)) for k in range(nf)]
    res = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_fit_eval)(spec["factory"], cands[ci], prepared[k], cols_per_fold[k], task, balanced) for ci, k in jobs)
    R = {(ci, k): r for (ci, k), r in zip(jobs, res)}

    def val_score(ci):
        if any("error" in R[(ci, k)] for k in range(nf)):
            return -np.inf                 # candidate failed to fit on some fold
        s = []
        for k in range(nf):
            y, p = prepared[k]["yva"], R[(ci, k)]["pva"]
            if task == "clf":
                s.append(clf_metrics(y, p)["macro_f1"])
            else:
                s.append(-reg_metrics(y, p)["rmse"])
        return float(np.mean(s))

    scores = [val_score(ci) for ci in range(len(cands))]
    best = int(np.argmax(scores))
    if not np.isfinite(scores[best]):
        raise RuntimeError("every hyper-parameter candidate failed to fit: " + str([R[(0, k)].get("error") for k in range(nf)][:1]))
    fold_rows, oof = [], np.zeros(len(S.train), dtype=float if task == "reg" else int)
    oof_score = None
    for k in range(nf):
        d, r = prepared[k], R[(best, k)]
        m = clf_metrics(d["yva"], r["pva"], r["sva"]) if task == "clf" else reg_metrics(d["yva"], r["pva"])
        m["fold"] = k
        fold_rows.append(m)
        oof[d["va_idx"]] = r["pva"]
        if task == "clf" and r["sva"] is not None:
            if oof_score is None:
                oof_score = np.zeros((len(S.train), r["sva"].shape[1]))
            oof_score[d["va_idx"]] = r["sva"]
    yte = S.test["cls"].values if task == "clf" else S.test[TARGET].values
    if task == "clf":
        sc_list = [R[(best, k)]["ste"] for k in range(nf)]
        have = all(s is not None for s in sc_list)
        te_score = np.mean(sc_list, axis=0) if have else None
        te_pred = _vote([R[(best, k)]["pte"] for k in range(nf)], sc_list if have else None)
        te_metrics = clf_metrics(yte, te_pred, te_score)
    else:
        te_score = None
        te_pred = np.mean([R[(best, k)]["pte"] for k in range(nf)], axis=0)
        te_metrics = reg_metrics(yte, te_pred)
    return dict(best_params=cands[best], n_candidates=len(cands), fold_metrics=fold_rows, test_pred=te_pred,
                test_score=te_score, test_metrics=te_metrics, oof_pred=oof, oof_score=oof_score,
                fit_seconds=float(sum(r["t"] for (ci, k), r in R.items())))


# --------------------------------------------------------------------------- #
# 7. Result store (resume after a Colab disconnect)
# --------------------------------------------------------------------------- #
class ResultStore:
    def __init__(self, task, tag=""):
        ensure_dirs()
        self.task, self.tag = task, tag
        self.path = f"{RES}/{task}{tag}_results.csv"
        self.fpath = f"{RES}/{task}{tag}_fold_scores.csv"
        self.df = pd.read_csv(self.path) if os.path.exists(self.path) else pd.DataFrame()
        self.fdf = pd.read_csv(self.fpath) if os.path.exists(self.fpath) else pd.DataFrame()

    def done(self, config, model):
        return (not self.df.empty) and ((self.df["config"] == config) & (self.df["model"] == model)).any()

    def pred_path(self, config, model):
        safe = lambda s: "".join(c if c.isalnum() else "_" for c in s)
        return f"{RES}/preds/{self.task}{self.tag}__{safe(config)}__{safe(model)}.npz"

    def add(self, config, model, meta, out):
        row = dict(config=config, model=model, **meta, best_params=json.dumps(out["best_params"], default=str),
                   n_candidates=out["n_candidates"], fit_seconds=round(out["fit_seconds"], 1))
        fm = pd.DataFrame(out["fold_metrics"])
        for c in fm.columns:
            if c != "fold":
                row[f"cv_{c}_mean"], row[f"cv_{c}_std"] = fm[c].mean(), fm[c].std()
        for c, v in out["test_metrics"].items():
            row[f"test_{c}"] = v
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        fm.insert(0, "model", model); fm.insert(0, "config", config)
        self.fdf = pd.concat([self.fdf, fm], ignore_index=True)
        self.df.to_csv(self.path, index=False)
        self.fdf.to_csv(self.fpath, index=False)
        np.savez_compressed(self.pred_path(config, model), test_pred=out["test_pred"],
                            test_score=out["test_score"] if out["test_score"] is not None else np.array([]),
                            oof_pred=out["oof_pred"],
                            oof_score=out["oof_score"] if out["oof_score"] is not None else np.array([]))

    def load_preds(self, config, model):
        z = np.load(self.pred_path(config, model), allow_pickle=True)
        return {k: z[k] for k in z.files}


def run_block(S, task, config, specs, prepared, store, fs_method=None, balanced=False, models=None, verbose=True):
    """run all models of one configuration (one row of the comparison table)"""
    cols = get_fs_cols(prepared, task, fs_method, balanced) if fs_method else None
    nfeat = len(cols[0]) if cols else len(prepared[0]["features"])
    names = models or list(specs)
    if "only" in P():                      # 'smoke' profile: only a few quick models, just to check that the code runs
        names = [n for n in names if n in P()["only"]]
    for name in names:
        if store.done(config, name):
            if verbose: print(f"  [skip, already done] {config} | {name}")
            continue
        t0 = time.time()
        out = tune_and_evaluate(specs[name], prepared, task, S, cols_per_fold=cols, balanced=balanced)
        meta = dict(task=task, balanced=balanced, fs_method=fs_method or "all features", n_features=nfeat)
        store.add(config, name, meta, out)
        tm = out["test_metrics"]
        if task == "clf":
            print(f"  {config:<22}| {name:<22} cvF1={np.mean([m['macro_f1'] for m in out['fold_metrics']]):.4f} "
                  f"testF1={tm['macro_f1']:.4f} acc={tm['acc']:.4f} hotRec={tm['hot_rec']:.3f} ({time.time()-t0:.0f}s)")
        else:
            print(f"  {config:<22}| {name:<22} cvRMSE={np.mean([m['rmse'] for m in out['fold_metrics']]):.4f} "
                  f"testRMSE={tm['rmse']:.4f} R2={tm['r2']:.4f} MAE={tm['mae']:.4f} ({time.time()-t0:.0f}s)")


# --------------------------------------------------------------------------- #
# 8. Plot / report helpers
# --------------------------------------------------------------------------- #
def plot_confusion(y, pred, title):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, data, fmt, ttl in [(ax[0], cm, "d", "counts"), (ax[1], cm / cm.sum(1, keepdims=True), ".2f", "row-normalised")]:
        im = a.imshow(data, cmap="Blues")
        a.set_xticks(range(3)); a.set_yticks(range(3))
        a.set_xticklabels(CLASS_NAMES, rotation=20); a.set_yticklabels(CLASS_NAMES)
        for i, j in itertools.product(range(3), range(3)):
            a.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                   color="white" if data[i, j] > data.max() / 2 else "black")
        a.set_title(f"{title} ({ttl})", fontsize=9); a.set_xlabel("predicted"); a.set_ylabel("actual")
    plt.tight_layout(); plt.show()


def plot_roc(y, score, title):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    fig, ax = plt.subplots(figsize=(5, 4))
    for c in range(3):
        fpr, tpr, _ = roc_curve((y == c).astype(int), score[:, c])
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.set_title(title, fontsize=9); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()


def show_clf(S, store, config, model, plots=True):
    from sklearn.metrics import classification_report
    p = store.load_preds(config, model)
    y = S.test["cls"].values
    print(f"\n### {config} | {model}")
    print(classification_report(y, p["test_pred"], labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0))
    if plots:
        plot_confusion(y, p["test_pred"], f"{config} | {model}")
        if p["test_score"].size:
            plot_roc(y, p["test_score"], f"ROC one-vs-rest | {config} | {model}")


def show_reg(S, store, config, model):
    import matplotlib.pyplot as plt
    p = store.load_preds(config, model)
    y, yh = S.test[TARGET].values, p["test_pred"]
    r = y - yh
    m = reg_metrics(y, yh)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(y, yh, s=6, alpha=0.4); lo, hi = y.min(), y.max()
    ax[0].plot([lo, hi], [lo, hi], "r--"); ax[0].axvline(HIGH, color="orange", ls=":"); ax[0].axvline(LOW, color="orange", ls=":")
    ax[0].set_xlabel("actual (degC)"); ax[0].set_ylabel("predicted (degC)")
    ax[0].set_title(f"{model}\nR2={m['r2']:.4f} RMSE={m['rmse']:.4f} MAE={m['mae']:.4f}", fontsize=9)
    ax[1].scatter(yh, r, s=6, alpha=0.4); ax[1].axhline(0, color="r", ls="--")
    ax[1].set_xlabel("predicted"); ax[1].set_ylabel("residual"); ax[1].set_title("residuals vs predicted", fontsize=9)
    ax[2].hist(r, bins=50); ax[2].set_title("residual histogram", fontsize=9)
    plt.suptitle(config, fontsize=9); plt.tight_layout(); plt.show()


def master_table(df, value, higher_better=True, models_order=None):
    pv = df.pivot_table(index="model", columns="config", values=value, aggfunc="first")
    pv = pv[[c for c in df["config"].drop_duplicates() if c in pv.columns]]
    return pv


def heatmap(pv, title, fmt=".3f", cmap="viridis"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.0 * len(pv.columns) + 4, 0.38 * len(pv) + 2))
    im = ax.imshow(pv.values.astype(float), aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(pv.columns))); ax.set_xticklabels(pv.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index, fontsize=8)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if pd.notna(v):
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.5, color="white")
    plt.colorbar(im); ax.set_title(title); plt.tight_layout(); plt.show()


# --------------------------------------------------------------------------- #
# 9. Save the plots of EVERY run (one PNG per run + one multi-page PDF per configuration)
# --------------------------------------------------------------------------- #
def _safe(s):
    return "".join(c if c.isalnum() else "_" for c in s)


def _fig_clf(S, store, config, model):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
    p = store.load_preds(config, model)
    y = S.test["cls"].values
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    cm = confusion_matrix(y, p["test_pred"], labels=[0, 1, 2])
    cmn = cm / cm.sum(1, keepdims=True)
    ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i, j in itertools.product(range(3), range(3)):
        ax[0].text(j, i, f"{cm[i, j]}\n{cmn[i, j]*100:.1f}%", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax[0].set_xticks(range(3)); ax[0].set_yticks(range(3))
    ax[0].set_xticklabels(CLASS_NAMES, rotation=15); ax[0].set_yticklabels(CLASS_NAMES)
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("actual"); ax[0].set_title("Confusion matrix (test)")
    if p["test_score"].size:
        for c in range(3):
            fpr, tpr, _ = roc_curve((y == c).astype(int), p["test_score"][:, c])
            ax[1].plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC {auc(fpr, tpr):.3f})")
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8); ax[1].legend(fontsize=8)
    ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate"); ax[1].set_title("ROC one-vs-rest (test)")
    ax[2].axis("off")
    ax[2].text(0, 1, classification_report(y, p["test_pred"], labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0),
               family="monospace", fontsize=8.5, va="top")
    fig.suptitle(f"{config}  |  {model}", fontsize=11)
    fig.tight_layout()
    return fig


def _fig_reg(S, store, config, model):
    import matplotlib.pyplot as plt
    p = store.load_preds(config, model)
    y, yh = S.test[TARGET].values, p["test_pred"]
    r, m = y - yh, reg_metrics(y, yh)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].scatter(y, yh, s=6, alpha=0.4); lo, hi = y.min(), y.max()
    ax[0].plot([lo, hi], [lo, hi], "r--"); ax[0].axvline(HIGH, color="orange", ls=":"); ax[0].axvline(LOW, color="orange", ls=":")
    ax[0].set_xlabel("actual (degC)"); ax[0].set_ylabel("predicted (degC)")
    ax[0].set_title(f"R2={m['r2']:.4f}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}", fontsize=10)
    ax[1].scatter(yh, r, s=6, alpha=0.4); ax[1].axhline(0, color="r", ls="--"); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("residual"); ax[1].set_title("residuals vs predicted")
    ax[2].hist(r, bins=50); ax[2].set_title("residual histogram")
    fig.suptitle(f"{config}  |  {model}", fontsize=11)
    fig.tight_layout()
    return fig


def save_all_plots(S, store, task, outdir=None, show=True):
    """one PNG per run in results/plots/ and one multi-page PDF per configuration (all models of that configuration)"""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    outdir = outdir or f"{RES}/plots"
    os.makedirs(outdir, exist_ok=True)
    make = _fig_clf if task == "clf" else _fig_reg
    n = 0
    for config in store.df["config"].drop_duplicates():
        if show:
            print("\n" + "=" * 100 + f"\nCONFIGURATION: {config}\n" + "=" * 100)
        with PdfPages(f"{outdir}/{task}_{_safe(config)}.pdf") as pdf:
            for model in store.df.loc[store.df["config"] == config, "model"]:
                fig = make(S, store, config, model)
                fig.savefig(f"{outdir}/{task}__{_safe(config)}__{_safe(model)}.png", dpi=110)
                pdf.savefig(fig)
                if show:
                    plt.show()          # display inside the notebook as well
                plt.close(fig)
                n += 1
    print(f"saved {n} figures (PNG per run) and {store.df['config'].nunique()} PDFs (one per configuration) in {outdir}/")


# --------------------------------------------------------------------------- #
# 10. Repeated grouped CV (inside the TRAIN part only; the test set is never used here)
# --------------------------------------------------------------------------- #
COLUMN_ROLES = {   # how each of the 28 columns is used in the project
    "Outdoor_Temperature_C": "driver", "IT_Load_W": "driver", "hour_sin": "time", "hour_cos": "time",
    "month_sin": "season", "month_cos": "season",
    "Air_Flow_Rate_Ls": "operating state", "Evaporator_Fan_Speed_Avg_pct": "operating state", "Air_Filter_Differential_Pressure_Pa": "operating state",
    "AC_Unit_Outlet_Air_Temp_C": "supply air (controlled)",
    "Hot_Aisle_Temp_C": "downstream consequence", "AC_Unit_Inlet_Air_Temp_C": "downstream consequence",
    "Suction_Pressure_kPa": "refrigerant cycle", "Discharge_Pressure_kPa": "refrigerant cycle", "Suction_Line_Refrigerant_Temp_C": "refrigerant cycle",
    "Discharge_Line_Refrigerant_Temp_C": "refrigerant cycle", "Refrigerant_Temp_After_Receiver_C": "refrigerant cycle",
    "Filter_Drier_Inlet_Refrigerant_Temp_C": "refrigerant cycle", "Filter_Drier_Outlet_Refrigerant_Temp_C": "refrigerant cycle",
    "Evaporator_Superheat_Temp_C": "refrigerant cycle", "HGBP_Valve_Position_pct": "actuator (reacts to temperature)",
    "Compressor_Active_Power_W": "power draw", "Outdoor_Unit_Active_Power_W": "power draw",
    "Cooling_Power_W": "derived", "PUE": "derived", "EER": "derived", "AC_Cooling_Capacity_W": "derived", "Cooling_Demand_kW": "derived",
}
DERIVED = [c for c, r in COLUMN_ROLES.items() if r == "derived"]
SEASON = ["month_sin", "month_cos"]
DOWNSTREAM = ["Hot_Aisle_Temp_C", "AC_Unit_Inlet_Air_Temp_C"]


def policy_features(S, name):
    full = list(S.all_features)
    if name == "full (all 28)":
        return full
    nd = [c for c in full if c not in DERIVED]
    if name == "no derived columns":
        return nd
    nds = [c for c in nd if c not in SEASON]
    if name == "no derived, no season":
        return nds
    if name == "operating only (also no downstream temps)":
        return [c for c in nds if c not in DOWNSTREAM]
    raise ValueError(name)


POLICIES = ["full (all 28)", "no derived columns", "no derived, no season", "operating only (also no downstream temps)"]


def make_repeated_folds(S, n_rep=5, k=K_FOLDS):
    """n_rep different grouped+stratified k-fold partitions of the TRAIN rows (days never split). Saved for reproducibility."""
    from sklearn.model_selection import StratifiedGroupKFold
    tr = S.train
    y = tr["cls"].values
    g = tr["day_id"].values if S.info["mode"] == "day_block" else tr["row_id"].values
    out = pd.DataFrame({"row_id": tr["row_id"].values})
    parts = []
    for r in range(n_rep):
        f = np.full(len(tr), -1)
        for i, (_, va) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=1000 + r).split(np.zeros(len(tr)), y, g)):
            f[va] = i
        assert (f >= 0).all()
        for i in range(k):
            assert np.bincount(y[f == i], minlength=3).min() > 0, "a repeated fold misses a class"
            if S.info["mode"] == "day_block":
                assert set(g[f == i]).isdisjoint(set(g[f != i])), "a day is shared between a repeated-fold train and validation part"
        out[f"rep{r}"] = f
        parts.append([(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)])
    ensure_dirs()
    out.to_csv(f"{ART}/repeated_folds_{S.fingerprint}.csv", index=False)
    return parts


def _rep_fit(model_factory, X, y, tr_i, va_i, seed):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp = SimpleImputer(strategy="median").fit(X[tr_i])
    sc = StandardScaler().fit(imp.transform(X[tr_i]))
    m = model_factory()
    if "random_state" in m.get_params():
        m.set_params(random_state=seed)
    m.fit(sc.transform(imp.transform(X[tr_i])), y[tr_i])
    return m.predict(sc.transform(imp.transform(X[va_i])))


def rep_cv_regression(S, sets, models, reps, verbose=True):
    """returns {(model,set): dict(fold_rmse=array(R*K), oof=array(R, n_train))}"""
    from joblib import Parallel, delayed
    y = S.train[TARGET].values
    Xs = {n: S.train[f].values.astype(float) for n, f in sets.items()}
    jobs = [(m, s, r, k) for m in models for s in sets for r in range(len(reps)) for k in range(len(reps[0]))]
    t0 = time.time()
    preds = Parallel(n_jobs=N_JOBS)(delayed(_rep_fit)(models[m], Xs[s], y, reps[r][k][0], reps[r][k][1], RANDOM_STATE + r) for m, s, r, k in jobs)
    res = {}
    for (m, s, r, k), p in zip(jobs, preds):
        d = res.setdefault((m, s), dict(fold_rmse=[], oof=np.zeros((len(reps), len(y)))))
        va = reps[r][k][1]
        d["oof"][r, va] = p
        d["fold_rmse"].append(float(np.sqrt(np.mean((y[va] - p) ** 2))))
    for d in res.values():
        d["fold_rmse"] = np.array(d["fold_rmse"])
    if verbose:
        print(f"{len(jobs)} fits in {time.time()-t0:.0f}s  ({len(reps)} repeats x {len(reps[0])} folds, {len(sets)} sets, {len(models)} models)")
    return res


def rep_compare(S, res, model, base, new, n_boot=3000, seed=0):
    """positive reduction = `new` has lower RMSE than `base`.  CI: bootstrap over calendar days of the pooled out-of-fold errors.
    p: Nadeau-Bengio corrected resampled t-test on the J = repeats x folds validation RMSEs (n_val/n_train = 1/(k-1))."""
    from scipy import stats
    y = S.train[TARGET].values
    day = S.train["day_id"].values
    ud, di = np.unique(day, return_inverse=True)
    nd = len(ud)
    sse = lambda key: np.bincount(di, weights=((y[None, :] - res[key]["oof"]) ** 2).mean(0), minlength=nd)
    sb, sn = sse((model, base)), sse((model, new))
    cnt = np.bincount(di, minlength=nd).astype(float)
    W = np.random.default_rng(seed).integers(0, nd, (n_boot, nd))
    rb = np.sqrt(sb[W].sum(1) / cnt[W].sum(1)); rn = np.sqrt(sn[W].sum(1) / cnt[W].sum(1))
    red = 1 - rn / rb
    d = res[(model, base)]["fold_rmse"] - res[(model, new)]["fold_rmse"]
    J = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1.0 / J + 0.25) * var) if var > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), J - 1) if np.isfinite(t) else np.nan
    return dict(model=model, comparison=f"{new.split()[0]} vs {base.split()[0]}", rmse_base=np.sqrt(sb.sum() / cnt.sum()), rmse_new=np.sqrt(sn.sum() / cnt.sum()),
                reduction_pct=100 * (1 - np.sqrt(sn.sum() / cnt.sum()) / np.sqrt(sb.sum() / cnt.sum())), CI_low_pct=100 * np.percentile(red, 2.5),
                CI_high_pct=100 * np.percentile(red, 97.5), folds_improved=f"{int((d > 0).sum())}/{J}", p_NadeauBengio=p)
