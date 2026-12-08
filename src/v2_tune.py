"""
Phase G (v2.1) - Optuna tuning on rolling-origin CV (validation years 2011-2015).

Target: yield anomaly = yield - baseline (unit's past-only mean, else past-only State-Crop-Season
mean). Feature set / sample weights come from checkpoints_v2/design_selected.json. Study names
carry a hash of the config + v2_common source, so trials from older pipelines are never mixed in.

Usage: python v2_tune.py <model> <n_trials> <n_threads>
models: xgboost lightgbm catboost random_forest extra_trees mlp ridge
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
import optuna
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
CFG = load_cfg()
FEATURES = features_for(CFG)
TAG = cfg_hash(CFG)


def prepare_folds(df, feats=None, cfg=None):
    feats = FEATURES if feats is None else feats; cfg = CFG if cfg is None else cfg
    folds = []
    for v in CV_VAL_YEARS:
        trm = (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < v)
        tr, (va,) = add_target_encodings(df[trm], [df[df["Year"] == v]], pool=pool_for(df, trm))
        lin = fit_lin(tr) if cfg.get("lin_base") else None
        btr, bva = baseline(tr, lin=lin), baseline(va, lin=lin)
        folds.append(dict(Xtr=tr[feats].to_numpy(np.float32), ytr=tr[TARGET].to_numpy() - btr, wtr=sample_weights(tr, cfg),
                          Xva=va[feats].to_numpy(np.float32), bva=bva, yva=va[TARGET].to_numpy(), meta=va[["State", "District", "Crop", "Season", "Year"]]))
    return folds


def make_model(name, p, threads, seed=SEED):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(**p, random_state=seed, n_jobs=threads, tree_method="hist")
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**p, random_state=seed, n_jobs=threads, verbosity=-1)
    if name == "catboost":
        import catboost as cb
        return cb.CatBoostRegressor(**p, random_seed=seed, thread_count=threads, verbose=0, allow_writing_files=False)
    if name in ("random_forest", "extra_trees"):
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
        cls = RandomForestRegressor if name == "random_forest" else ExtraTreesRegressor
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), cls(**p, random_state=seed, n_jobs=threads))
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             MLPRegressor(**p, random_state=seed, early_stopping=True, max_iter=400))
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(**p))
    raise ValueError(name)


def fit_model(mdl, X, y, w=None):
    if w is None:
        return mdl.fit(X, y)
    if hasattr(mdl, "steps"):
        try:
            return mdl.fit(X, y, **{f"{mdl.steps[-1][0]}__sample_weight": w})
        except TypeError:
            return mdl.fit(X, y)
    return mdl.fit(X, y, sample_weight=w)


def suggest(name, t):
    if name == "xgboost":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 1500), max_depth=t.suggest_int("max_depth", 3, 10),
                    learning_rate=t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                    min_child_weight=t.suggest_int("min_child_weight", 1, 30), gamma=t.suggest_float("gamma", 0.0, 2.0),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-8, 10.0, log=True), reg_lambda=t.suggest_float("reg_lambda", 1e-8, 10.0, log=True))
    if name == "lightgbm":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 1500), num_leaves=t.suggest_int("num_leaves", 15, 255),
                    max_depth=t.suggest_int("max_depth", 3, 12), learning_rate=t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 5, 100), subsample=t.suggest_float("subsample", 0.5, 1.0),
                    subsample_freq=1, colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-8, 10.0, log=True), reg_lambda=t.suggest_float("reg_lambda", 1e-8, 10.0, log=True))
    if name == "catboost":
        return dict(iterations=t.suggest_int("iterations", 300, 1500), depth=t.suggest_int("depth", 4, 9),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
                    random_strength=t.suggest_float("random_strength", 0.0, 5.0),
                    bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 1.0))
    if name in ("random_forest", "extra_trees"):
        return dict(n_estimators=t.suggest_int("n_estimators", 150, 600), max_depth=t.suggest_int("max_depth", 6, 30),
                    min_samples_split=t.suggest_int("min_samples_split", 2, 25), min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 15),
                    max_features=t.suggest_float("max_features", 0.2, 1.0))
    if name == "mlp":
        w = t.suggest_categorical("width", [32, 64, 128, 256]); d = t.suggest_int("depth", 1, 3)
        return dict(hidden_layer_sizes=tuple([w] * d), alpha=t.suggest_float("alpha", 1e-6, 1e-1, log=True),
                    learning_rate_init=t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                    batch_size=t.suggest_categorical("batch_size", [64, 128, 256]))
    if name == "ridge":
        return dict(alpha=t.suggest_float("alpha", 1e-3, 1e3, log=True))


def params_from_trial(name, tp):
    tp = dict(tp)
    if name == "mlp":
        return dict(hidden_layer_sizes=tuple([tp.pop("width")] * tp.pop("depth")), **tp)
    if name == "lightgbm":
        tp["subsample_freq"] = 1
    return tp


def cv_predict(name, p, folds, threads, seeds=(SEED,)):
    preds = []
    for f in folds:
        ps = [fit_model(make_model(name, p, threads, s), f["Xtr"], f["ytr"], f["wtr"]).predict(f["Xva"]) for s in seeds]
        preds.append(np.maximum(np.mean(ps, 0) + f["bva"], 0))
    return preds


def cv_eval(name, p, folds, threads, seeds=(SEED,)):
    preds = cv_predict(name, p, folds, threads, seeds)
    return metrics(np.concatenate([f["yva"] for f in folds]), np.concatenate(preds))


if __name__ == "__main__":
    name, n_trials, threads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    df = load_base(); folds = prepare_folds(df)
    storage = "sqlite:///" + os.path.join(V2_DIR, "optuna_v2.db").replace("\\", "/")
    study = optuna.create_study(study_name=f"v21_{TAG}_{name}", storage=storage, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)
    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    print(f"[{name}] tag={TAG} features={len(FEATURES)} {done} trials complete; running {max(0, n_trials - done)} more", flush=True)

    def objective(t):
        t0 = time.time(); m = cv_eval(name, suggest(name, t), folds, threads)
        for k, v in m.items():
            t.set_user_attr(k, v)
        print(f"[{name}] trial {t.number}: CV R2={m['R2']:.4f} RMSE={m['RMSE']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        return m["RMSE"]

    if n_trials - done > 0:
        study.optimize(objective, n_trials=n_trials - done)
    b = study.best_trial
    out = dict(model=name, tag=TAG, best_trial=b.number, cv=b.user_attrs, params=params_from_trial(name, b.params),
               n_trials=len([t for t in study.trials if t.state.name == "COMPLETE"]))
    json.dump(out, open(os.path.join(V2_DIR, f"best21_{name}.json"), "w"), indent=2)
    print(f"[{name}] BEST trial {b.number}: CV R2={b.user_attrs['R2']:.4f} RMSE={b.user_attrs['RMSE']:.4f}", flush=True)
