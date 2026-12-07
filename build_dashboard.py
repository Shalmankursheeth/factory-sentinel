import json, pathlib
H = pathlib.Path(__file__).parent
rep = json.loads((H / "out" / "report.json").read_text())
# Numbers below are copied from the bench_cwru*.py console output (real public CWRU data).
cwru = {"unseen_load": 0.992, "size_lo": 0.715, "size_mid": 0.797, "size_hi": 0.714, "miss_mid": 164/351}
html = """<!DOCTYPE html><html><head><meta charset=utf-8><title>Factory Sentinel</title>
<style>body{font:15px system-ui;margin:0;background:#f6f7f9;color:#1b1f24}main{max-width:980px;margin:auto;padding:24px}
h1{margin:0 0 4px}.sub{color:#59636e;margin-bottom:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.card{background:#fff;border:1px solid #dde1e6;border-radius:10px;padding:14px}.big{font-size:30px;font-weight:650}
.tag{font-size:11px;padding:2px 8px;border-radius:99px;display:inline-block;margin-bottom:6px}.sim{background:#fde8c8}.real{background:#cdeedb}
h2{margin:26px 0 8px;font-size:17px}table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dde1e6}
td,th{padding:8px;border-bottom:1px solid #eceef1;text-align:left}button{padding:5px 10px;border-radius:6px;border:1px solid #1b6;background:#fff;cursor:pointer}
.warn{background:#fff6e0;border:1px solid #f0d28a;border-radius:10px;padding:12px}input{width:90px}</style></head><body><main>
<h1>Factory Sentinel</h1><div class=sub>Defect detection &middot; failure prediction &middot; human-approved action</div>
<div class=warn><b>Read this first.</b> Orange = simulated data (proves the pipeline, not accuracy). Green = real public benchmark (CWRU bearings).
No plant data has been used yet; a pilot on your data is how real accuracy is measured.</div>
<h2>Results</h2><div class=grid>
<div class=card><span class="tag real">REAL &middot; CWRU</span><div class=big id=a></div>Fault type when the 0.014&quot; fault size is held out &mdash; <b>faults missed: <span id=h></span></b></div>
<div class=card><span class="tag real">REAL &middot; CWRU</span><div class=big id=b></div>Fault type on an unseen load (0 &rarr; 3 HP)</div>
<div class=card><span class="tag real">REAL &middot; CWRU</span><div class=big id=c></div>Fault type, 0.007&quot; or 0.021&quot; held out (3 size rotations: 71&ndash;80%) &mdash; <b>weak</b></div>
<div class=card><span class="tag sim">SIMULATED</span><div class=big id=d></div>Part-defect detection; false alarms <span id=e></span></div>
<div class=card><span class="tag sim">SIMULATED</span><div class=big id=f></div>Failures warned in advance, median <span id=g></span> h early</div></div>
<h2>Agent tickets <small>(nothing is dispatched until a person approves)</small></h2><table id=t><tr><th>ID<th>Type<th>Subject<th>Evidence<th>Status<th></table>
<h2>What would it be worth to you?</h2><div class=card>Cost of one unplanned downtime hour (&#8377;) <input id=c1 value=50000 type=number>
Hours lost per breakdown <input id=c2 value=6 type=number> Hours if planned <input id=c3 value=1.5 type=number>
Breakdowns caught per year <input id=c4 value=10 type=number><div class=big id=sv></div>
<small>Your inputs, not our claim. A pilot replaces these with your real figures.</small></div>
</main><script>
const R=@@R@@,C=@@C@@;const p=x=>(x*100).toFixed(1)+'%';
a.textContent=p(C.size_mid);h.textContent=p(C.miss_mid);b.textContent=p(C.unseen_load);c.textContent=p(C.size_lo)+' / '+p(C.size_hi);
d.textContent='recall '+p(R.qa.recall);e.textContent=p(R.qa.false_alarm_rate);
f.textContent=(R.failure.failures_total-R.failure.failures_missed)+'/'+R.failure.failures_total;g.textContent=R.failure.median_warning_hours;
R.tickets.forEach((k,i)=>{const r=t.insertRow();r.innerHTML=`<td>${k.id}<td>${k.type}<td>${k.subject}<td>${k.evidence}<td id=s${i}>${k.status}<td><button onclick="s${i}.textContent='APPROVED (demo)';this.remove()">Approve</button>`});
function calc(){sv.textContent='\u20b9'+((c2.value-c3.value)*c1.value*c4.value).toLocaleString('en-IN')+' / year'}
document.querySelectorAll('input').forEach(i=>i.oninput=calc);calc();
</script></body></html>""".replace("@@R@@", json.dumps(rep)).replace("@@C@@", json.dumps(cwru))
(H / "dashboard.html").write_text(html, encoding="utf-8")
