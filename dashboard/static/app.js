// AgriVision v2 — client logic
const $ = id => document.getElementById(id);
const fmt = (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? '—' : Number(v).toFixed(d);
const charts = {};
let META = null, UNIT = null, timer = null;
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = 'Inter';
Chart.defaults.borderColor = 'rgba(148,163,184,0.12)';

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function fill(sel, items, pick) {
  sel.innerHTML = items.map(v => `<option value="${v}">${v}</option>`).join('');
  if (pick && items.includes(pick)) sel.value = pick;
}

// ---------- cascading selectors ----------
function onState(pickDistrict) {
  const h = META.hierarchy[$('select-state').value];
  fill($('select-district'), Object.keys(h).sort(), pickDistrict);
  onDistrict();
}
function onDistrict(pickCrop) {
  const h = META.hierarchy[$('select-state').value][$('select-district').value];
  fill($('select-crop'), Object.keys(h).sort(), pickCrop || 'Wheat');
  onCrop();
}
function onCrop(pickSeason) {
  const s = META.hierarchy[$('select-state').value][$('select-district').value][$('select-crop').value];
  fill($('select-season'), s.slice().sort(), pickSeason);
  loadUnit();
}
const sel = () => ({ state: $('select-state').value, district: $('select-district').value, crop: $('select-crop').value, season: $('select-season').value });

async function loadUnit() {
  UNIT = await api(`/api/unit?${new URLSearchParams(sel())}`);
  $('slider-irrig').value = UNIT.irrigation;
  $('unit-facts').innerHTML = `
    <div>Observed yield <b>${fmt(UNIT.baseline_yield)} t/ha</b></div><div>Irrigation <b>${fmt(UNIT.irrigation, 0)}%</b></div>
    <div>Season Tmax <b>${fmt(UNIT.tmax, 1)} °C</b></div><div>Rainfall <b>${fmt(UNIT.rainfall, 0)} mm</b></div>
    <div>Heat days &gt;35 °C <b>${fmt(UNIT.heat35, 0)}</b></div><div>Dry days <b>${fmt(UNIT.dry_days, 0)}</b></div>`;
  drawLine('historyChart', Object.keys(UNIT.history), [{ label: 'Observed yield (t/ha)', data: Object.values(UNIT.history),
    borderColor: '#38bdf8', backgroundColor: 'rgba(56,189,248,.12)', fill: true, tension: .25, pointRadius: 2 }], false);
  updateLabels(); simulate();
}

// ---------- sliders ----------
function updateLabels() {
  const t = +$('slider-temp').value, r = +$('slider-rain').value, d = +$('slider-dry').value, i = +$('slider-irrig').value;
  $('val-temp').textContent = `${t > 0 ? '+' : ''}${t.toFixed(1)} °C`;
  $('val-rain').textContent = `${r > 0 ? '+' : ''}${r}%`;
  $('val-dry').textContent = `${d > 0 ? '+' : ''}${d}%`;
  $('val-irrig').textContent = `${i.toFixed(0)}%`;
}
function schedule() { updateLabels(); clearTimeout(timer); timer = setTimeout(simulate, 250); }

async function simulate() {
  if (!UNIT) return;
  const body = { ...sel(), temp_anomaly: +$('slider-temp').value, rain_pct: +$('slider-rain').value,
                 dry_days_pct: +$('slider-dry').value, irrigation: +$('slider-irrig').value };
  let d;
  try { d = await api('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); }
  catch (e) { console.error(e); return; }
  $('res-baseline').textContent = `${fmt(d.observed_baseline)} t/ha`;
  $('res-rf').textContent = fmt(d.champion.scenario);
  $('res-xgb').textContent = fmt(d.xgboost.scenario);
  setEffect('res-rf-effect', d.champion.effect, d.observed_baseline);
  setEffect('res-xgb-effect', d.xgboost.effect, d.observed_baseline);
  $('res-interval').textContent = `90% interval: [${fmt(d.interval90[0])}, ${fmt(d.interval90[1])}] t/ha`;
  const col = d.pct_change <= -5 ? '#f43f5e' : d.pct_change <= -2 ? '#f59e0b' : '#10b981';
  const b = $('res-risk-banner'); b.style.borderColor = col; b.style.background = col + '18'; b.style.color = col;
  $('res-risk-level').textContent = d.risk;
  $('res-projected').textContent = `Projected yield ${fmt(d.projected)} t/ha (${d.pct_change > 0 ? '+' : ''}${fmt(d.pct_change, 1)}% vs observed 2015–19)`;
  const max = Math.max(0.02, ...d.drivers.map(x => Math.abs(x.impact)));
  $('res-factors-list').innerHTML = d.drivers.length ? d.drivers.map(f => {
    const c = f.impact >= 0 ? '#10b981' : '#f43f5e';
    return `<div class="factor-row"><span>${f.name}</span><div style="display:flex;align-items:center;gap:8px">
      <div class="factor-bar-bg"><div class="factor-bar-fill" style="width:${Math.abs(f.impact) / max * 100}%;background:${c}"></div></div>
      <span style="font-family:monospace;font-size:11px;color:${c};width:58px;text-align:right">${f.impact >= 0 ? '+' : ''}${f.impact.toFixed(3)}</span></div></div>`;
  }).join('') : '<div class="muted">No change from today — move a slider or pick a preset.</div>';
  $('res-notes').innerHTML = d.notes.map(n => `<div class="advisory-item"><span>•</span><div>${n}</div></div>`).join('');
}

function setEffect(id, eff, base) {
  const el = $(id), pct = base > 0 ? eff / base * 100 : 0;
  el.className = 'delta-tag ' + (Math.abs(eff) < 0.005 ? 'neutral' : eff >= 0 ? 'positive' : 'negative');
  el.innerHTML = `${eff >= 0 ? '▲' : '▼'} climate effect ${eff >= 0 ? '+' : ''}${eff.toFixed(3)} t/ha (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%)`;
}

// ---------- charts ----------
function drawLine(id, labels, datasets, legend = true) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), { type: 'line', data: { labels, datasets },
    options: { responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: legend, labels: { boxWidth: 12 } } }, scales: { y: { title: { display: legend, text: 't/ha' } } } } });
}

async function loadScenarios(crop) {
  document.querySelectorAll('#crop-buttons .filter-btn').forEach(b => b.classList.toggle('active', b.dataset.crop === crop));
  const rows = await api(`/api/scenarios?crop=${encodeURIComponent(crop)}`);
  const s2 = rows.filter(r => r.Scenario.includes('SSP2')), s5 = rows.filter(r => r.Scenario.includes('SSP5'));
  const years = s2.map(r => r.Year), base = s2[0].Baseline_Yield;
  drawLine('scenarioChart', years, [
    { label: `2015–19 mean (${base.toFixed(2)} t/ha)`, data: years.map(() => base), borderColor: 'rgba(255,255,255,.4)', borderDash: [5, 5], pointRadius: 0 },
    { label: 'SSP2-4.5-like [Random Forest]', data: s2.map(r => r.Champion_Projected_Yield), borderColor: '#38bdf8', borderWidth: 2.5, tension: .2 },
    { label: 'SSP2-4.5-like [XGBoost]', data: s2.map(r => r.XGBoost_Projected_Yield), borderColor: '#0284c7', borderDash: [4, 4], pointRadius: 0 },
    { label: 'SSP5-8.5-like [Random Forest]', data: s5.map(r => r.Champion_Projected_Yield), borderColor: '#f43f5e', borderWidth: 2.5, tension: .2 },
    { label: 'SSP5-8.5-like [XGBoost]', data: s5.map(r => r.XGBoost_Projected_Yield), borderColor: '#be123c', borderDash: [4, 4], pointRadius: 0 }]);
}

async function loadLeaderboard() {
  const rows = await api('/api/leaderboard');
  $('leaderboard-body').innerHTML = rows.map((r, i) => {
    const cls = r.family.startsWith('Naive') ? 'naive' : r.family.startsWith('Deep') ? 'deep' : '';
    return `<tr class="${r.champion ? 'champion-row' : ''}"><td>${i + 1}</td><td style="font-weight:600">${r.champion ? '⭐ ' : ''}${r.model}</td>
      <td><span class="fam-pill ${cls}">${r.family}</span></td><td>${r.cv_r2 ?? '—'}</td><td style="font-weight:700;color:#38bdf8">${fmt(r.r2, 3)}</td>
      <td>${fmt(r.rmse, 3)}</td><td>${fmt(r.mae, 3)}</td><td>${r.skill > 0 ? '+' : ''}${fmt(r.skill, 1)}%</td></tr>`;
  }).join('');
}

async function loadFindings() {
  const f = await api('/api/findings');
  $('f-loyo').textContent = f.loyo_mean_r2.toFixed(3);
  const g = f.deep.find(r => r.Model.includes('GRU'));
  if (g) { $('f-deep').textContent = g.Test_R2_all.toFixed(3); $('f-excl').textContent = g.Test_R2_excl_TN2016.toFixed(3); }
  const labels = f.inflation.map(r => r.Protocol.replace(' (common in literature)', '').replace(', corrected (this study)', ' — corrected (ours)'));
  if (charts.inflation) charts.inflation.destroy();
  charts.inflation = new Chart($('inflationChart'), { type: 'bar',
    data: { labels, datasets: [{ data: f.inflation.map(r => r.R2), backgroundColor: ['#f43f5e', '#f59e0b', '#38bdf8', '#34d399'], borderRadius: 6 }] },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { x: { min: 0.6, max: 0.9, title: { display: true, text: 'R²' } } } } });
}

// ---------- init ----------
async function init() {
  META = await api('/api/metadata');
  fill($('select-state'), META.states, 'Punjab');
  $('select-state').onchange = () => onState();
  $('select-district').onchange = () => onDistrict();
  $('select-crop').onchange = () => onCrop();
  $('select-season').onchange = loadUnit;
  ['slider-temp', 'slider-rain', 'slider-dry', 'slider-irrig'].forEach(id => $(id).addEventListener('input', schedule));
  document.querySelectorAll('[data-preset]').forEach(b => b.onclick = () => {
    const [t, r, d] = b.dataset.preset.split(',').map(Number);
    $('slider-temp').value = t; $('slider-rain').value = r; $('slider-dry').value = d;
    if (UNIT) $('slider-irrig').value = UNIT.irrigation;
    schedule();
  });
  $('crop-buttons').innerHTML = '<span class="muted" style="margin-right:6px">Crop:</span>' +
    ['Wheat', 'Rice', 'Maize', 'Groundnut', 'Jowar', 'Cotton(lint)'].map(c => `<button class="filter-btn" data-crop="${c}">${c}</button>`).join('');
  document.querySelectorAll('#crop-buttons .filter-btn').forEach(b => b.onclick = () => loadScenarios(b.dataset.crop));
  // shareable links: ?state=..&district=..&crop=..&season=..&t=1.5&r=-20&d=30&scenario=Maize
  const q = new URLSearchParams(location.search);
  if (q.get('t')) $('slider-temp').value = q.get('t');
  if (q.get('r')) $('slider-rain').value = q.get('r');
  if (q.get('d')) $('slider-dry').value = q.get('d');
  if (q.get('state') && META.hierarchy[q.get('state')]) $('select-state').value = q.get('state');
  const h = META.hierarchy[$('select-state').value];
  fill($('select-district'), Object.keys(h).sort(), q.get('district') || 'LUDHIANA');
  const hc = h[$('select-district').value];
  fill($('select-crop'), Object.keys(hc).sort(), q.get('crop') || 'Wheat');
  fill($('select-season'), hc[$('select-crop').value].slice().sort(), q.get('season'));
  loadUnit();
  loadScenarios(q.get('scenario') || 'Wheat'); loadLeaderboard(); loadFindings();
}
init();
