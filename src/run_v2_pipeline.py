"""
Phase G (v2.1) orchestrator - runs the whole pipeline unattended and resumably.

Stages (each skipped if its output already exists for the current config tag):
  1 climate_build   datasets/v2_climate_features.csv
  2 design_select   checkpoints_v2/design_selected.json
  3 tuning          checkpoints_v2/best21_<model>.json  (Optuna resumes from its SQLite DB)
                    wave A: catboost(8 thr) + xgboost(4) + lightgbm(4); wave B after xgb/lgbm:
                    random_forest(4) + extra_trees(4) + mlp(2) + ridge(1)
  4 experiments     results/v2/v21_summary.json
  5 projections     results/v2/v21_cmip6_summary.csv
Status (updated every 60 s): checkpoints_v2/pipeline_status.json ; logs: checkpoints_v2/logs/
"""
import os, sys, json, time, subprocess, re, traceback
from pathlib import Path

WORK = str(Path(__file__).resolve().parents[1])
V2 = os.path.join(WORK, "src")
CK = os.path.join(WORK, "configs"); LOGS = os.path.join(WORK, "logs"); os.makedirs(LOGS, exist_ok=True)
STATUS = os.path.join(LOGS, "pipeline_status.json")
RES = os.path.join(WORK, "results")
TRIALS = {"catboost": 100, "xgboost": 100, "lightgbm": 100, "random_forest": 100, "extra_trees": 100, "mlp": 30, "ridge": 20}
THREADS = {"catboost": 8, "xgboost": 4, "lightgbm": 4, "random_forest": 4, "extra_trees": 4, "mlp": 2, "ridge": 1}
WAVES = [["catboost", "xgboost", "lightgbm"], ["random_forest", "extra_trees", "mlp", "ridge"]]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
state = json.load(open(STATUS)) if os.path.exists(STATUS) else {}
state.update({"pid": os.getpid(), "started": state.get("started") or time.strftime("%Y-%m-%d %H:%M:%S"), "errors": state.get("errors", [])})


def save_status(**kw):
    state.update(kw); state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATUS + ".tmp"; json.dump(state, open(tmp, "w"), indent=1); os.replace(tmp, STATUS)


def run(script, log, args=()):
    with open(os.path.join(LOGS, log), "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%H:%M:%S')} start {script} {args}\n"); fh.flush()
        return subprocess.call([sys.executable, os.path.join(V2, script), *map(str, args)], cwd=WORK, stdout=fh, stderr=subprocess.STDOUT, env=ENV)


def current_tag():
    out = subprocess.check_output([sys.executable, "-c", "import sys; sys.path.insert(0, r'%s'); from v2_tune import TAG; print(TAG)" % V2], cwd=WORK, env=ENV)
    return out.decode().strip().splitlines()[-1]


def tuner_progress(m):
    p = os.path.join(LOGS, f"v21_{m}.log")
    if not os.path.exists(p):
        return {"trials": 0}
    txt = open(p, encoding="utf-8", errors="ignore").read()
    tag = state.get("tag", "")
    seg = txt.split(f"tag={tag}")[-1] if tag and f"tag={tag}" in txt else txt
    r2 = [float(x) for x in re.findall(r"trial \d+: CV R2=([0-9.]+)", seg)]
    done = re.findall(r"(\d+) trials complete", seg)
    base = int(done[-1]) if done else 0
    return {"trials": base + len(r2), "best_cv_r2": max(r2) if r2 else None, "last_line": seg.strip().splitlines()[-1][:120] if seg.strip() else ""}


def best_ok(m, tag):
    p = os.path.join(CK, f"best21_{m}.json")
    if not os.path.exists(p):
        return False
    b = json.load(open(p)); return b.get("tag") == tag and b.get("n_trials", 0) >= TRIALS[m]


def stage(name, fn):
    if name in state.get("done", []):
        return
    save_status(stage=name)
    for attempt in range(3):
        try:
            ok = fn()
            if ok:
                state.setdefault("done", []).append(name); save_status(stage=f"{name} complete"); return
            state["errors"].append(f"{time.strftime('%H:%M')} {name} attempt {attempt+1} returned failure")
        except Exception:
            state["errors"].append(f"{time.strftime('%H:%M')} {name}: {traceback.format_exc()[-400:]}")
        save_status()
        time.sleep(30)
    save_status(stage=f"FAILED at {name}"); sys.exit(1)


def climate():
    return os.path.exists(os.path.join(WORK, "data", "processed", "v2_climate_features.csv")) or run("v2_climate_build.py", "climate_build.log") == 0


def design():
    return os.path.exists(os.path.join(CK, "design_selected.json")) or run("v2_design_select.py", "design_select.log") == 0


def tuning():
    tag = current_tag(); save_status(tag=tag)
    for wave in WAVES:
        procs = {}
        for m in wave:
            if not best_ok(m, tag):
                fh = open(os.path.join(LOGS, f"v21_{m}.log"), "a", encoding="utf-8")
                procs[m] = (subprocess.Popen([sys.executable, os.path.join(V2, "v2_tune.py"), m, str(TRIALS[m]), str(THREADS[m])],
                                             cwd=WORK, stdout=fh, stderr=subprocess.STDOUT, env=ENV), fh, 0)
        while procs:
            time.sleep(60)
            save_status(models={m: tuner_progress(m) for m in TRIALS}, running=list(procs))
            for m, (p, fh, tries) in list(procs.items()):
                rc = p.poll()
                if rc is None:
                    continue
                fh.close()
                if rc == 0 and best_ok(m, tag):
                    del procs[m]
                elif tries < 2:
                    state["errors"].append(f"{time.strftime('%H:%M')} tuner {m} exited {rc}; restarting (resumes from DB)")
                    fh = open(os.path.join(LOGS, f"v21_{m}.log"), "a", encoding="utf-8")
                    procs[m] = (subprocess.Popen([sys.executable, os.path.join(V2, "v2_tune.py"), m, str(TRIALS[m]), str(THREADS[m])],
                                                 cwd=WORK, stdout=fh, stderr=subprocess.STDOUT, env=ENV), fh, tries + 1)
                else:
                    state["errors"].append(f"{time.strftime('%H:%M')} tuner {m} failed 3 times"); save_status(); return False
    save_status(models={m: tuner_progress(m) for m in TRIALS}, running=[])
    return all(best_ok(m, tag) for m in TRIALS)


def experiments():
    p = os.path.join(RES, "v21_summary.json")
    if os.path.exists(p) and json.load(open(p)).get("tag") == state.get("tag"):
        return True
    return run("v2_experiments.py", "experiments.log") == 0


def projections():
    return run("v2_projections.py", "projections.log") == 0


if __name__ == "__main__":
    save_status(stage="starting")
    stage("climate_build", climate)
    stage("design_select", design)
    stage("tuning", tuning)
    stage("experiments", experiments)
    stage("projections", projections)
    save_status(stage="ALL DONE")
