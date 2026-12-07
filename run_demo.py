import json, pathlib, numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from data import parts, machines, KINDS
from defect import DefectDetector
import predict, agent

OUT = pathlib.Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
# ---- QA
good, *_ = parts(300, 0, seed=1)
det = DefectDetector().fit(good)
imgs, masks, y, kinds = parts(150, 150, seed=2)
res = [det.score(i) for i in imgs]; s = np.array([r[0] for r in res]); pred = (s > det.thr).astype(int)
qa = {"auroc": round(roc_auc_score(y, s), 3), "recall": round(recall_score(y, pred), 3),
      "false_alarm_rate": round(float(((pred == 1) & (y == 0)).sum() / (y == 0).sum()), 3),
      "by_kind_recall": {k: round(float(pred[[j for j, kk in enumerate(kinds) if kk == k]].mean()), 3) for k in KINDS},
      "localisation_hit": round(float(np.mean([masks[j][np.unravel_index(res[j][1].argmax(), res[j][1].shape)] or
                                masks[j][max(0, np.unravel_index(res[j][1].argmax(), res[j][1].shape)[0]-3):np.unravel_index(res[j][1].argmax(), res[j][1].shape)[0]+4,
                                         max(0, np.unravel_index(res[j][1].argmax(), res[j][1].shape)[1]-3):np.unravel_index(res[j][1].argmax(), res[j][1].shape)[1]+4].any()
                                for j in range(len(y)) if y[j] and pred[j]])), 3)}
# ---- Failure prediction
model = predict.train(machines(40, seed=3))
Xt, yt, meta = predict.features(machines(30, seed=4))
p = model.predict_proba(Xt)[:, 1]; yp = (p >= 0.5).astype(int)
fp = {"auroc": round(roc_auc_score(yt, p), 3), "precision": round(precision_score(yt, yp), 3), "recall": round(recall_score(yt, yp), 3)}
# per-failure: was each real failure warned in advance, and how early?
rows = np.array(machines(30, seed=4), float); lead = []; missed = 0
for m in np.unique(rows[:, 0]):
    r = rows[rows[:, 0] == m]
    if r[0, 6] < 0: continue
    tf = r[0, 6]; w = [h for (mm, h), pp in zip(meta, p) if mm == m and pp >= 0.5 and h <= tf]
    if w: lead.append(tf - min(w))
    else: missed += 1
fp.update(failures_total=len(lead) + missed, failures_missed=missed, median_warning_hours=float(np.median(lead)) if lead else 0)
# false alarms per machine-week on healthy machines
healthy = [m for m in np.unique(rows[:, 0]) if rows[rows[:, 0] == m][0, 6] < 0]
ha = sum(((np.array([mm for mm, _ in meta]) == m) & (yp == 1)).sum() for m in healthy)
hh = sum(((np.array([mm for mm, _ in meta]) == m)).sum() * 6 for m in healthy)
fp["false_alarms_per_healthy_machine_week"] = round(float(ha / max(hh, 1) * 168), 2)
# ---- Agent
tk = []
for j in np.where((pred == 1) & (y == 1))[0][:2]:
    tk.append(agent.ticket("defect", f"Part #{j} anomaly ({kinds[j]})", f"score {s[j]:.2f} > threshold {det.thr:.2f}", min(1, s[j] / det.thr / 2)))
for (mm, h), pp in sorted(zip(meta, p), key=lambda z: -z[1])[:2]:
    tk.append(agent.ticket("failure", f"Machine {mm} at hour {h}", f"failure-in-48h probability {pp:.2f}", float(pp)))
agent.submit(tk)
# ---- Value, assumptions explicit
A = {"cost_per_unplanned_hour_inr": 50000, "hours_lost_per_breakdown": 6, "planned_fix_hours": 1.5}
saved = (fp["failures_total"] - fp["failures_missed"]) * (A["hours_lost_per_breakdown"] - A["planned_fix_hours"]) * A["cost_per_unplanned_hour_inr"]
report = {"DATA": "SIMULATED - replace with plant data in the feasibility study", "qa": qa, "failure": fp,
          "assumptions": A, "est_saving_in_test_window_inr": saved, "tickets": tk}
(OUT / "report.json").write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=2))
