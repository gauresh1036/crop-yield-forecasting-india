"""
Phase G (v2.1) - automatic design selection on rolling-origin CV only (no test data).

Fixed proxy model: the tuned v2.0 XGBoost parameters, averaged over 2 seeds.
1. Report v2.0-style features on v2.1 data (effect of the correctness fixes is documented).
2. Greedy forward selection of feature blocks (KDD, MONTHLY, DEV, REG): add the block that lowers
   pooled CV RMSE the most, only if the gain exceeds MIN_GAIN; repeat until nothing qualifies.
3. Then the same rule for training options: recency half-life (4 or 8 years), down-weighting
   copied state-average yields (0.5).
Writes checkpoints_v2/design_selected.json and results/v2/design_selection.csv.
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *
from v2_tune import prepare_folds, cv_eval

MIN_GAIN = 0.002   # RMSE (t/ha); about 0.25% - larger than 2-seed noise
SEEDS = (SEED, SEED + 1)
P = json.load(open(os.path.join(V2_DIR, "best_xgboost_v20.json")))["params"]
T0 = time.time(); rows = []


def evaluate(label, cfg):
    feats = features_for(cfg)
    m = cv_eval("xgboost", P, prepare_folds(df, feats, cfg), 16, SEEDS)
    rows.append({"step": label, "blocks": "+".join(cfg["blocks"]) or "core", "lin_base": cfg.get("lin_base"), "no_year": cfg.get("no_year"), "recency_h": cfg.get("recency_h"),
                 "dup_w": cfg.get("dup_w"), "n_features": len(feats), **{k: m[k] for k in ("R2", "RMSE", "MAE")}})
    pd.DataFrame(rows).round(5).to_csv(os.path.join(RESULTS_V2, "design_selection.csv"), index=False)
    print(f"[{time.time()-T0:5.0f}s] {label:40s} feats={len(feats):3d} CV R2={m['R2']:.4f} RMSE={m['RMSE']:.4f}", flush=True)
    return m["RMSE"]


df = load_base()
cfg = dict(DEFAULT_CFG)
best = evaluate("core (v2.1 corrected data + fixes)", cfg)
r = evaluate("try two-stage linear history baseline", {**cfg, "lin_base": True})
if best - r >= MIN_GAIN:
    cfg["lin_base"] = True; best = r
    print(f"   -> SET lin_base (RMSE {best:.4f})", flush=True)

remaining = ["HIST2", "NEM", "KDD", "MONTHLY", "DEV", "REG"]
while remaining:
    trials = {b: evaluate(f"try +{b} on [{'+'.join(cfg['blocks']) or 'core'}]", {**cfg, "blocks": cfg["blocks"] + [b]}) for b in remaining}
    b, r = min(trials.items(), key=lambda kv: kv[1])
    if best - r < MIN_GAIN:
        break
    cfg["blocks"] = cfg["blocks"] + [b]; remaining.remove(b); best = r
    print(f"   -> ADD {b} (RMSE {best:.4f})", flush=True)

for key, vals in [("no_year", [True]), ("recency_h", [8, 4]), ("dup_w", [0.5])]:
    trials = {v: evaluate(f"try {key}={v}", {**cfg, key: v}) for v in vals}
    v, r = min(trials.items(), key=lambda kv: kv[1])
    if best - r >= MIN_GAIN:
        cfg[key] = v; best = r
        print(f"   -> SET {key}={v} (RMSE {best:.4f})", flush=True)

cfg["selected_cv_rmse"] = best
cfg["tag"] = cfg_hash({k: cfg[k] for k in DEFAULT_CFG})
json.dump(cfg, open(DESIGN_PATH, "w"), indent=2)
print("SELECTED:", json.dumps(cfg), flush=True)
