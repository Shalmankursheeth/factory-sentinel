"""Turns alerts into maintenance/quality tickets. NOTHING is dispatched without human approval."""
import json, time, pathlib
import itertools
_n = itertools.count(1)
Q = pathlib.Path(__file__).parent / "out" / "approval_queue.json"

def ticket(kind, subject, evidence, risk):
    sev = "HIGH" if risk >= 0.8 else "MEDIUM"
    action = {"defect": "Pull the part and inspect station tooling; hold the batch until QA signs off.",
              "failure": "Schedule inspection of bearings/lubrication in the next shift; do not wait for breakdown."}[kind]
    return {"id": f"T-{next(_n):04d}", "type": kind, "severity": sev, "subject": subject,
            "evidence": evidence, "recommended_action": action, "status": "PENDING_HUMAN_APPROVAL"}

def submit(tickets):
    Q.parent.mkdir(exist_ok=True); Q.write_text(json.dumps(tickets, indent=2)); return Q

def approve(ticket_id, who):
    t = json.loads(Q.read_text())
    for x in t:
        if x["id"] == ticket_id: x["status"], x["approved_by"] = "APPROVED", who
    Q.write_text(json.dumps(t, indent=2))
