"""
Phase G (v2.1) - deep-learning baseline (reviewer request), same honest protocol as the tree models.

Model: two-branch network
  * sequence branch: GRU over the crop-calendar monthly weather sequence (Rain_M1..M5, Tmax_M1..M5;
    Summer has 3 months -> masked steps)
  * tabular branch: MLP over the same v2.1 features as the tree models (median-imputed, standardised,
    with missing-value indicators) + learned embeddings for District, Crop, Season, State
Target: yield anomaly vs the two-stage linear history baseline (identical to the tree models).
Early stopping uses an INNER validation year (the last training year) only; the model is then refit on
all training years for the chosen number of epochs. Tuning: Optuna on rolling-origin CV 2011-2015.
Variant "MLP + embeddings" switches the GRU branch off, to isolate what the sequence adds.
Usage: python v2_deep_learning.py [n_trials]
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
import optuna, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *
from v2_tune import FEATURES, CFG, TAG

warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEQ = [(f"Rain_M{k}", f"Tmax_M{k}") for k in range(1, 6)]
EMB = ["District", "Crop", "Season", "State"]
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
df = load_base()
VOCAB = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].astype(str).unique()))} for c in EMB}


class Prep:
    """Fitted on training rows only: medians, means/sds for tabular and sequence inputs."""
    def __init__(self, tr):
        X = tr[FEATURES].astype(float)
        self.med = X.median(); Xf = X.fillna(self.med)
        self.mu, self.sd = Xf.mean(), Xf.std().replace(0, 1)
        self.miss = [c for c in FEATURES if X[c].isna().any()]
        r = np.log1p(np.stack([tr[a].to_numpy(float) for a, _ in SEQ], 1)); t = np.stack([tr[b].to_numpy(float) for _, b in SEQ], 1)
        self.rm, self.rs = np.nanmean(r), np.nanstd(r) or 1.0; self.tm, self.ts = np.nanmean(t), np.nanstd(t) or 1.0

    def __call__(self, f):
        X = f[FEATURES].astype(float)
        tab = ((X.fillna(self.med) - self.mu) / self.sd).to_numpy(np.float32)
        ind = X[self.miss].isna().to_numpy(np.float32) if self.miss else np.zeros((len(f), 0), np.float32)
        r = (np.log1p(np.stack([f[a].to_numpy(float) for a, _ in SEQ], 1)) - self.rm) / self.rs
        t = (np.stack([f[b].to_numpy(float) for _, b in SEQ], 1) - self.tm) / self.ts
        mask = (~np.isnan(r) & ~np.isnan(t)).astype(np.float32)
        seq = np.stack([np.nan_to_num(r), np.nan_to_num(t), mask], 2).astype(np.float32)
        emb = np.stack([f[c].astype(str).map(VOCAB[c]).fillna(0).to_numpy(int) for c in EMB], 1)
        return np.concatenate([tab, ind], 1), seq, emb


class Net(nn.Module):
    def __init__(self, n_tab, p, use_gru=True):
        super().__init__()
        self.use_gru = use_gru
        self.embs = nn.ModuleList([nn.Embedding(len(VOCAB[c]) + 1, p["emb"]) for c in EMB])
        self.gru = nn.GRU(3, p["gru"], batch_first=True) if use_gru else None
        d = n_tab + p["emb"] * len(EMB) + (p["gru"] if use_gru else 0)
        self.head = nn.Sequential(nn.Linear(d, p["hidden"]), nn.ReLU(), nn.Dropout(p["drop"]),
                                  nn.Linear(p["hidden"], p["hidden"] // 2), nn.ReLU(), nn.Dropout(p["drop"]), nn.Linear(p["hidden"] // 2, 1))

    def forward(self, tab, seq, emb):
        parts = [tab] + [e(emb[:, i]) for i, e in enumerate(self.embs)]
        if self.use_gru:
            _, h = self.gru(seq); parts.append(h[-1])
        return self.head(torch.cat(parts, 1)).squeeze(1)


def tensors(a):
    return [torch.tensor(x).to(DEV) for x in a]


def train(p, data_tr, y_tr, epochs, seed, use_gru, data_val=None, y_val=None):
    torch.manual_seed(seed); np.random.seed(seed)
    tab, seq, emb = tensors(data_tr); y = torch.tensor(y_tr, dtype=torch.float32, device=DEV)
    net = Net(tab.shape[1], p, use_gru).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
    best, best_ep, n = np.inf, 0, len(y)
    if data_val is not None:
        vt, vs, ve = tensors(data_val); yv = torch.tensor(y_val, dtype=torch.float32, device=DEV)
    for ep in range(1, epochs + 1):
        net.train(); perm = torch.randperm(n, device=DEV)
        for i in range(0, n, p["batch"]):
            b = perm[i:i + p["batch"]]
            loss = ((net(tab[b], seq[b], emb[b]) - y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if data_val is not None:
            net.eval()
            with torch.no_grad():
                v = float(((net(vt, vs, ve) - yv) ** 2).mean())
            if v < best - 1e-5:
                best, best_ep = v, ep
            elif ep - best_ep >= 15:
                break
    return net, best_ep


def predict(net, data):
    net.eval(); tab, seq, emb = tensors(data)
    with torch.no_grad():
        return net(tab, seq, emb).cpu().numpy()


def split_eval(p, tr_mask, te_rows, seeds, use_gru):
    """Inner early stopping on the last training year, refit on all training years, predict te_rows."""
    tr, (te,) = add_target_encodings(df[tr_mask], [te_rows], pool=pool_for(df, tr_mask))
    lin = fit_lin(tr) if CFG.get("lin_base") else None
    btr, bte = baseline(tr, lin=lin), baseline(te, lin=lin)
    last = tr["Year"].max(); inner = (tr["Year"] < last).to_numpy()
    prep_i = Prep(tr[inner]); y = tr[TARGET].to_numpy() - btr
    preds = []
    for s in seeds:
        _, ep = train(p, prep_i(tr[inner]), y[inner].astype(np.float32), 200, s, use_gru, prep_i(tr[~inner]), y[~inner].astype(np.float32))
        prep = Prep(tr); net, _ = train(p, prep(tr), y.astype(np.float32), max(ep, 5), s, use_gru)
        preds.append(predict(net, prep(te)))
    return np.maximum(np.mean(preds, 0) + bte, 0), te


def cv(p, seeds=(42,), use_gru=True):
    ys, ps, ms = [], [], []
    for v in CV_VAL_YEARS:
        pr, va = split_eval(p, (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < v), df[df["Year"] == v], seeds, use_gru)
        ys.append(va[TARGET].to_numpy()); ps.append(pr); ms.append(va)
    return np.concatenate(ys), np.concatenate(ps), pd.concat(ms)


log(f"device={DEV} {torch.cuda.get_device_name(0) if DEV.type == 'cuda' else ''} features={len(FEATURES)} tag={TAG}")
storage = "sqlite:///" + os.path.join(V2_DIR, "optuna_v2.db").replace("\\", "/")
study = optuna.create_study(study_name=f"v21_{TAG}_gru", storage=storage, direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)


def objective(t):
    p = dict(hidden=t.suggest_categorical("hidden", [64, 128, 256]), gru=t.suggest_categorical("gru", [16, 32, 64]),
             emb=t.suggest_categorical("emb", [4, 8, 16]), drop=t.suggest_float("drop", 0.0, 0.4),
             lr=t.suggest_float("lr", 1e-4, 3e-3, log=True), wd=t.suggest_float("wd", 1e-6, 1e-2, log=True),
             batch=t.suggest_categorical("batch", [128, 256, 512]))
    y, pr, _ = cv(p); m = metrics(y, pr)
    for k, v in m.items():
        t.set_user_attr(k, v)
    log(f"trial {t.number}: CV R2={m['R2']:.4f} RMSE={m['RMSE']:.4f}")
    return m["RMSE"]


done = len([t for t in study.trials if t.state.name == "COMPLETE"])
if N_TRIALS - done > 0:
    study.optimize(objective, n_trials=N_TRIALS - done)
P = dict(study.best_trial.params); log("best params", P, "CV R2", round(study.best_trial.user_attrs["R2"], 4))

rows = []
trm, tem = year_mask(df, *TRAIN_YEARS), year_mask(df, *TEST_YEARS)
for label, use_gru in [("Deep learning: GRU (monthly weather) + MLP + embeddings", True), ("Deep learning: MLP + embeddings (no GRU)", False)]:
    yc, pc, _ = cv(P, seeds=(42, 43, 44), use_gru=use_gru)
    pt, te = split_eval(P, trm, df[tem], (42, 43, 44), use_gru)
    y = te[TARGET].to_numpy(); hist = baseline(te)
    tn = ((te["State"] == "Tamil Nadu") & (te["Year"] == 2016)).to_numpy()
    an = lambda yy, pp, hh: 1 - np.sum(((yy - hh) - (pp - hh)) ** 2) / np.sum(((yy - hh) - (yy - hh).mean()) ** 2)
    mt, mx = metrics(y, pt), metrics(y[~tn], pt[~tn])
    rows.append({"Model": label, "CV_R2": metrics(yc, pc)["R2"], "CV_RMSE": metrics(yc, pc)["RMSE"], "Test_R2_all": mt["R2"], "Test_RMSE_all": mt["RMSE"],
                 "Test_MAE_all": mt["MAE"], "Test_R2_excl_TN2016": mx["R2"], "Anomaly_R2_all": an(y, pt, hist), "Anomaly_R2_excl_TN2016": an(y[~tn], pt[~tn], hist[~tn])})
    pd.DataFrame({"State": te["State"].to_numpy(), "District": te["District"].to_numpy(), "Crop": te["Crop"].to_numpy(), "Season": te["Season"].to_numpy(),
                  "Year": te["Year"].to_numpy(), "Actual": y, "Predicted": pt}).to_csv(os.path.join(RESULTS_V2, f"v21_dl_{'gru' if use_gru else 'mlp'}_test_predictions.csv"), index=False)
    log(rows[-1])
out = pd.DataFrame(rows).round(4); out.to_csv(os.path.join(RESULTS_V2, "v21_deep_learning.csv"), index=False)
json.dump({"params": P, "device": str(DEV), "trials": len(study.trials), "tag": TAG}, open(os.path.join(RESULTS_V2, "v21_deep_learning_meta.json"), "w"), indent=2)
log("DONE\n" + out.to_string(index=False))
