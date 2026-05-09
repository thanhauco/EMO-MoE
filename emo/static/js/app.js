/* ============================================================
   EMO — Emergent Modularity in MoE  •  Frontend Application
   ============================================================ */

// ── Domain Colors ─────────────────────────────────────────────
const DOMAIN_COLORS = {
  CODE:      '#10b981',
  MATH:      '#3b82f6',
  SCIENCE:   '#f59e0b',
  LANGUAGE:  '#ec4899',
  KNOWLEDGE: '#8b5cf6',
};
const DOMAINS = Object.keys(DOMAIN_COLORS);
const CHART_GRID  = '#1e293b';
const CHART_TICKS = '#94a3b8';

// ── API Module ────────────────────────────────────────────────
const API = (() => {
  async function request(method, url, body) {
    const opts = { method, headers: { 'Content-Type': 'application/json' } };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(url, opts);
    if (!res.ok) throw new Error(`API ${url} → ${res.status}`);
    return res.json();
  }

  return {
    getStats:        ()              => request('GET',  '/api/stats'),
    getExperts:      ()              => request('GET',  '/api/experts'),
    getExperiments:  (limit = 10)    => request('GET',  `/api/experiments?limit=${limit}`),
    route:           (text, domain)  => request('POST', '/api/route',           { text, domain }),
    train:           (num_steps, docs_per_step) => request('POST', '/api/train', { num_steps, docs_per_step }),
    benchmark:       (retention_levels) => request('POST', '/api/benchmark',    { retention_levels }),
    compose:         (expert_ids)    => request('POST', '/api/compose',         { expert_ids }),
    findOptimal:     (domains, budget) => request('POST', '/api/find-optimal',  { domains, budget }),
    compareRouting:  ()              => request('POST', '/api/compare-routing'),
    reset:           ()              => request('POST', '/api/reset'),
  };
})();

// ── Loading Overlay ───────────────────────────────────────────
function showLoading() { document.getElementById('loading-overlay').classList.remove('hidden'); }
function hideLoading() { document.getElementById('loading-overlay').classList.add('hidden'); }

async function withLoading(fn) {
  showLoading();
  try { return await fn(); } finally { hideLoading(); }
}

// ── Charts Module ─────────────────────────────────────────────
const Charts = (() => {
  const instances = {};

  function destroy(id) {
    if (instances[id]) { instances[id].destroy(); delete instances[id]; }
  }

  function darkDefaults() {
    return {
      color: CHART_TICKS,
      borderColor: CHART_GRID,
      plugins: { legend: { labels: { color: CHART_TICKS } } },
      scales: {
        x: { ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID } },
        y: { ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID } },
      },
    };
  }

  function createExpertSpecChart(canvasId, data) {
    destroy(canvasId);
    const ctx = document.getElementById(canvasId).getContext('2d');
    const datasets = DOMAINS.map(d => ({
      label: d,
      data: [data[d] || 0],
      backgroundColor: DOMAIN_COLORS[d],
    }));
    instances[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: { labels: [`Expert ${data.id}`], datasets },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: CHART_TICKS, boxWidth: 12 } } },
        scales: {
          x: { stacked: true, ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID }, max: 1 },
          y: { stacked: true, ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID } },
        },
      },
    });
  }

  function createRetentionCurve(canvasId, emoData, stdData) {
    destroy(canvasId);
    const ctx = document.getElementById(canvasId).getContext('2d');
    instances[canvasId] = new Chart(ctx, {
      type: 'line',
      data: {
        labels: emoData.map(p => `${p.x}%`),
        datasets: [
          {
            label: 'EMO (Document-Level)',
            data: emoData.map(p => p.y),
            borderColor: '#f59e0b',
            backgroundColor: 'rgba(245,158,11,.15)',
            fill: true,
            tension: .3,
            pointRadius: 5,
            pointHoverRadius: 7,
          },
          {
            label: 'Standard (Token-Level)',
            data: stdData.map(p => p.y),
            borderColor: '#8b5cf6',
            backgroundColor: 'rgba(139,92,246,.1)',
            fill: true,
            tension: .3,
            pointRadius: 5,
            pointHoverRadius: 7,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: CHART_TICKS, usePointStyle: true } },
          tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}%` } },
        },
        scales: {
          x: { title: { display: true, text: 'Expert Retention %', color: CHART_TICKS },
               ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID } },
          y: { title: { display: true, text: 'Accuracy %', color: CHART_TICKS },
               ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID },
               min: 0, max: 100 },
        },
      },
    });
  }

  function createDomainBars(canvasId, domainData) {
    destroy(canvasId);
    const ctx = document.getElementById(canvasId).getContext('2d');
    const retentions = Object.keys(domainData);
    const datasets = DOMAINS.map(d => ({
      label: d,
      data: retentions.map(r => domainData[r][d] || 0),
      backgroundColor: DOMAIN_COLORS[d],
    }));
    instances[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: { labels: retentions.map(r => `${r}%`), datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: CHART_TICKS, boxWidth: 12 } } },
        scales: {
          x: { ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID } },
          y: { ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID }, min: 0, max: 100 },
        },
      },
    });
  }

  function createCompositionRadar(canvasId, perfData) {
    destroy(canvasId);
    const ctx = document.getElementById(canvasId).getContext('2d');
    instances[canvasId] = new Chart(ctx, {
      type: 'radar',
      data: {
        labels: DOMAINS,
        datasets: [{
          label: 'Sub-Model Accuracy',
          data: DOMAINS.map(d => perfData[d] || 0),
          borderColor: '#f59e0b',
          backgroundColor: 'rgba(245,158,11,.18)',
          pointBackgroundColor: '#f59e0b',
          pointRadius: 4,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: CHART_TICKS } } },
        scales: {
          r: {
            angleLines: { color: CHART_GRID },
            grid: { color: CHART_GRID },
            pointLabels: { color: CHART_TICKS, font: { size: 11 } },
            ticks: { color: CHART_TICKS, backdropColor: 'transparent' },
            min: 0, max: 100,
          },
        },
      },
    });
  }

  function createRoutingBars(canvasId, weights) {
    destroy(canvasId);
    const ctx = document.getElementById(canvasId).getContext('2d');
    const ids = weights.map(w => `E${w.id}`);
    const vals = weights.map(w => w.weight);
    const colors = weights.map(w => DOMAIN_COLORS[w.domain] || '#f59e0b');
    instances[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ids,
        datasets: [{
          label: 'Gating Weight',
          data: vals,
          backgroundColor: colors,
          borderRadius: 3,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: CHART_TICKS, font: { family: "'Cascadia Code', monospace", size: 10 } }, grid: { color: CHART_GRID } },
          y: { ticks: { color: CHART_TICKS }, grid: { color: CHART_GRID }, min: 0 },
        },
      },
    });
  }

  return { createExpertSpecChart, createRetentionCurve, createDomainBars, createCompositionRadar, createRoutingBars };
})();

// ── Expert Grid Module ────────────────────────────────────────
const ExpertGrid = (() => {
  function primaryDomain(expert) {
    let best = DOMAINS[0], max = -1;
    for (const d of DOMAINS) {
      const v = (expert.specialization && expert.specialization[d]) || 0;
      if (v > max) { max = v; best = d; }
    }
    return { domain: best, strength: max };
  }

  function renderGrid(container, experts, options = {}) {
    const { clickable = false, selectable = false, highlightIds = [], onClick, onSelectionChange } = options;
    container.innerHTML = '';
    const selected = new Set();

    experts.forEach((expert, idx) => {
      const { domain, strength } = primaryDomain(expert);
      const color = DOMAIN_COLORS[domain] || '#555';
      const opacity = 0.35 + strength * 0.65;

      const cell = document.createElement('div');
      cell.className = 'expert-cell';
      cell.dataset.id = expert.id;
      cell.style.backgroundColor = color;
      cell.style.opacity = opacity;
      cell.textContent = expert.id;

      if (highlightIds.includes(expert.id)) {
        cell.classList.add('highlighted');
      }

      if (selectable) {
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.title = `Select expert ${expert.id}`;
        cb.addEventListener('change', () => {
          if (cb.checked) { selected.add(expert.id); cell.classList.add('selected'); }
          else { selected.delete(expert.id); cell.classList.remove('selected'); }
          if (onSelectionChange) onSelectionChange([...selected]);
        });
        cell.appendChild(cb);
      }

      if (clickable) {
        cell.addEventListener('click', (e) => {
          if (e.target.tagName === 'INPUT') return;
          container.querySelectorAll('.expert-cell.active').forEach(c => c.classList.remove('active'));
          cell.classList.add('active');
          if (onClick) onClick(expert);
        });
      }

      container.appendChild(cell);
    });
  }

  function setHighlights(container, ids) {
    container.querySelectorAll('.expert-cell').forEach(cell => {
      const eid = parseInt(cell.dataset.id, 10);
      cell.classList.toggle('highlighted', ids.includes(eid));
    });
  }

  function setSelected(container, ids) {
    container.querySelectorAll('.expert-cell').forEach(cell => {
      const eid = parseInt(cell.dataset.id, 10);
      const cb = cell.querySelector('input[type="checkbox"]');
      const isIn = ids.includes(eid);
      cell.classList.toggle('selected', isIn);
      if (cb) cb.checked = isIn;
    });
  }

  return { renderGrid, setHighlights, setSelected };
})();

// ── Shared State ──────────────────────────────────────────────
let allExperts = [];

function generateDefaultExperts() {
  const experts = [];
  for (let i = 0; i < 64; i++) {
    const spec = {};
    const primary = DOMAINS[i % 5];
    DOMAINS.forEach(d => {
      spec[d] = d === primary ? 0.5 + Math.random() * 0.5 : Math.random() * 0.3;
    });
    experts.push({ id: i, specialization: spec });
  }
  return experts;
}

// ── Dashboard Module ──────────────────────────────────────────
const Dashboard = (() => {
  async function load() {
    try {
      const stats = await API.getStats();
      setText('metric-total-experts',   stats.total_experts ?? 64);
      setText('metric-active-experts',  stats.active_per_input ?? 8);
      setText('metric-domains',         stats.domains ?? 5);
      setText('metric-training-steps',  stats.training_steps ?? 0);

      if (stats.cluster_counts) {
        for (const d of DOMAINS) {
          setText(`cluster-${d.toLowerCase()}`, stats.cluster_counts[d] ?? '—');
        }
      }
    } catch {
      /* use defaults already in HTML */
    }

    try {
      const exps = await API.getExperiments(10);
      const tbody = document.getElementById('experiments-tbody');
      if (exps && exps.length) {
        tbody.innerHTML = exps.map(e =>
          `<tr><td>${e.time || '—'}</td><td>${e.type || '—'}</td><td>${e.result || '—'}</td></tr>`
        ).join('');
      }
    } catch { /* keep empty-msg */ }
  }

  return { load };
})();

// ── Expert Map Module ─────────────────────────────────────────
const ExpertMap = (() => {
  function init(experts) {
    const container = document.getElementById('expert-map-grid');
    ExpertGrid.renderGrid(container, experts, {
      clickable: true,
      onClick: showExpertDetail,
    });
  }

  function showExpertDetail(expert) {
    document.getElementById('expert-detail-label').textContent = `Expert ${expert.id} — Specialization Profile`;
    const info = document.getElementById('expert-detail-info');
    const { domain } = primaryDomainOf(expert);
    info.innerHTML = `<p style="margin-top:.6rem;font-size:.8rem;color:#94a3b8">
      Primary domain: <strong style="color:${DOMAIN_COLORS[domain]}">${domain}</strong></p>`;
    Charts.createExpertSpecChart('expert-spec-chart', { id: expert.id, ...expert.specialization });
  }

  function primaryDomainOf(expert) {
    let best = DOMAINS[0], max = -1;
    for (const d of DOMAINS) {
      const v = (expert.specialization && expert.specialization[d]) || 0;
      if (v > max) { max = v; best = d; }
    }
    return { domain: best, strength: max };
  }

  return { init };
})();

// ── Routing Module ────────────────────────────────────────────
const Routing = (() => {
  function init(experts) {
    const container = document.getElementById('routing-grid');
    ExpertGrid.renderGrid(container, experts, { clickable: false });

    // comparison grids
    ExpertGrid.renderGrid(document.getElementById('compare-doc-grid'), experts, {});
    ExpertGrid.renderGrid(document.getElementById('compare-tok-grid'), experts, {});

    document.getElementById('route-btn').addEventListener('click', routeDocument);
    document.getElementById('compare-btn').addEventListener('click', compareRouting);
  }

  async function routeDocument() {
    const text = document.getElementById('route-text').value.trim();
    const domain = document.getElementById('route-domain').value;
    if (!text) return;

    await withLoading(async () => {
      try {
        const res = await API.route(text, domain);
        const grid = document.getElementById('routing-grid');
        ExpertGrid.setHighlights(grid, res.activated_experts || []);
        if (res.gating_weights) Charts.createRoutingBars('routing-bars-chart', res.gating_weights);
        setText('routing-entropy', res.routing_entropy != null ? res.routing_entropy.toFixed(3) : '—');
        setText('routing-alignment', res.domain_alignment != null ? (res.domain_alignment * 100).toFixed(1) + '%' : '—');
      } catch (err) {
        console.error('Route error:', err);
      }
    });
  }

  async function compareRouting() {
    await withLoading(async () => {
      try {
        const res = await API.compareRouting();
        if (res.document_level) {
          ExpertGrid.setHighlights(document.getElementById('compare-doc-grid'), res.document_level.activated || []);
          setText('compare-doc-stat', `Entropy: ${res.document_level.entropy?.toFixed(3) ?? '—'}  |  Alignment: ${((res.document_level.alignment ?? 0) * 100).toFixed(1)}%`);
        }
        if (res.token_level) {
          ExpertGrid.setHighlights(document.getElementById('compare-tok-grid'), res.token_level.activated || []);
          setText('compare-tok-stat', `Entropy: ${res.token_level.entropy?.toFixed(3) ?? '—'}  |  Alignment: ${((res.token_level.alignment ?? 0) * 100).toFixed(1)}%`);
        }
      } catch (err) {
        console.error('Compare error:', err);
      }
    });
  }

  return { init };
})();

// ── Benchmark Module ──────────────────────────────────────────
const Benchmark = (() => {
  function init() {
    document.getElementById('benchmark-btn').addEventListener('click', runBenchmark);
  }

  async function runBenchmark() {
    const cbs = document.querySelectorAll('.retention-cb:checked');
    const levels = [...cbs].map(cb => parseFloat(cb.value));
    if (!levels.length) return;

    await withLoading(async () => {
      try {
        const res = await API.benchmark(levels);

        const emoData  = (res.emo  || []).map(p => ({ x: p.retention, y: p.accuracy }));
        const stdData  = (res.standard || []).map(p => ({ x: p.retention, y: p.accuracy }));
        Charts.createRetentionCurve('retention-curve-chart', emoData, stdData);

        if (res.domain_breakdown) Charts.createDomainBars('domain-bars-chart', res.domain_breakdown);

        if (res.memory_savings) {
          setText('memory-pct', `${res.memory_savings.pct}%`);
          setText('memory-desc', res.memory_savings.description || `Using ${res.memory_savings.retention}% experts saves ${res.memory_savings.gb_saved} GB`);
        }
      } catch (err) {
        console.error('Benchmark error:', err);
      }
    });
  }

  return { init };
})();

// ── Composition Module ────────────────────────────────────────
const Composition = (() => {
  let gridSelected = [];

  function init(experts) {
    const container = document.getElementById('composition-grid');
    ExpertGrid.renderGrid(container, experts, {
      selectable: true,
      clickable: false,
      onSelectionChange: (ids) => {
        gridSelected = ids;
        document.getElementById('comp-ids-input').value = ids.join(',');
      },
    });

    document.getElementById('compose-btn').addEventListener('click', testComposition);
    document.getElementById('find-optimal-btn').addEventListener('click', findOptimal);

    const slider = document.getElementById('budget-slider');
    slider.addEventListener('input', () => {
      setText('budget-value', slider.value);
    });
  }

  function getSelectedIds() {
    const input = document.getElementById('comp-ids-input').value.trim();
    if (input) {
      return input.split(',').map(s => parseInt(s.trim(), 10)).filter(n => !isNaN(n));
    }
    return gridSelected;
  }

  async function testComposition() {
    const ids = getSelectedIds();
    if (!ids.length) return;

    await withLoading(async () => {
      try {
        const res = await API.compose(ids);
        if (res.performance) Charts.createCompositionRadar('composition-radar-chart', res.performance);
        const resultEl = document.getElementById('composition-result');
        resultEl.innerHTML = `<strong>${ids.length}</strong> experts selected.
          Average accuracy: <strong>${(res.avg_accuracy ?? 0).toFixed(1)}%</strong>`;
      } catch (err) {
        console.error('Compose error:', err);
      }
    });
  }

  async function findOptimal() {
    const domCbs = document.querySelectorAll('.opt-domain-cb:checked');
    const domains = [...domCbs].map(cb => cb.value);
    const budget = parseInt(document.getElementById('budget-slider').value, 10);
    if (!domains.length) return;

    await withLoading(async () => {
      try {
        const res = await API.findOptimal(domains, budget);
        const resultEl = document.getElementById('optimal-result');

        if (res.expert_ids && res.expert_ids.length) {
          resultEl.innerHTML = `<p>Recommended <strong>${res.expert_ids.length}</strong> experts:
            <code style="color:#f59e0b">[${res.expert_ids.join(', ')}]</code></p>
            <p style="margin-top:.3rem">Predicted accuracy: <strong>${(res.predicted_accuracy ?? 0).toFixed(1)}%</strong></p>`;

          const container = document.getElementById('composition-grid');
          ExpertGrid.setSelected(container, res.expert_ids);
          document.getElementById('comp-ids-input').value = res.expert_ids.join(',');
        } else {
          resultEl.textContent = 'No optimal set found.';
        }
      } catch (err) {
        console.error('Find optimal error:', err);
      }
    });
  }

  return { init };
})();

// ── Utilities ─────────────────────────────────────────────────
function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

// ── App Module — Tab Switching & Init ─────────────────────────
const App = (() => {
  function initTabs() {
    const btns = document.querySelectorAll('.tab-btn');
    const panels = document.querySelectorAll('.tab-content');

    btns.forEach(btn => {
      btn.addEventListener('click', () => {
        btns.forEach(b => { b.classList.remove('active'); b.setAttribute('aria-selected', 'false'); });
        panels.forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        btn.setAttribute('aria-selected', 'true');
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
      });
    });
  }

  async function init() {
    initTabs();

    // Load experts — fall back to generated defaults if API unavailable
    try {
      allExperts = await API.getExperts();
      if (!Array.isArray(allExperts) || !allExperts.length) throw new Error('empty');
    } catch {
      allExperts = generateDefaultExperts();
    }

    Dashboard.load();
    ExpertMap.init(allExperts);
    Routing.init(allExperts);
    Benchmark.init();
    Composition.init(allExperts);
  }

  return { init };
})();

document.addEventListener('DOMContentLoaded', App.init);
