"""Compact pipeline health report for the 15-minute monitor (prints ~15 lines)."""
import os, json, time, re, glob
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[1]
CK = str(ROOT / "configs"); LOGS = str(ROOT / "logs")
s = json.load(open(os.path.join(LOGS, "pipeline_status.json"))) if os.path.exists(os.path.join(LOGS, "pipeline_status.json")) else {}
now = time.time()
upd = time.mktime(time.strptime(s["updated"], "%Y-%m-%d %H:%M:%S")) if s.get("updated") else 0
try:
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command",
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { $_.CommandLine }"], timeout=60).decode(errors="ignore")
    procs = [re.sub(r".*scripts[\\/]v2[\\/]", "", l).strip() for l in out.splitlines() if "scripts" in l and "v2" in l]
except Exception as e:
    procs = [f"(process check failed: {e})"]
print(f"stage: {s.get('stage')} | tag: {s.get('tag')} | status age: {int((now-upd)/60) if upd else '?'} min | started {s.get('started')}")
print("python procs:", procs or "NONE")
for m, v in (s.get("models") or {}).items():
    print(f"  {m:14s} trials {v.get('trials', 0):3d}  best CV R2 {v.get('best_cv_r2')}")
if os.path.exists(os.path.join(CK, "design_selected.json")):
    print("design:", json.dumps(json.load(open(os.path.join(CK, "design_selected.json")))))
for log in ["design_select.log", "experiments.log", "projections.log"]:
    p = os.path.join(LOGS, log)
    if os.path.exists(p):
        lines = [l for l in open(p, encoding="utf-8", errors="ignore").read().splitlines() if l.strip()]
        print(f"{log}: {lines[-1][:160] if lines else ''}")
err = s.get("errors") or []
print("errors:", err[-3:] if err else "none")
summ = str(ROOT / "results" / "v21_summary.json")
if os.path.exists(summ):
    j = json.load(open(summ)); print("RESULT:", j["champion_label"], "test R2 %.4f RMSE %.4f | CV R2 %.4f | old %.4f" % (j["test"]["R2"], j["test"]["RMSE"], j["cv"]["R2"], j["old_phase_e_test_R2"]))
