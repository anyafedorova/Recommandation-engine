/* evaluation.js — Page 2: Model Evaluation */

const BAR_COLORS = {
  magenta: "pr-dist-bar--magenta",
  coral:   "pr-dist-bar--coral",
  gold:    "pr-dist-bar--gold",
  teal:    "pr-dist-bar--teal",
};

async function loadEvaluation() {
  const res = await fetch("/api/evaluation");
  const data = await res.json();

  /* ── Metric cards ──────────────────────────────────────────────── */
  document.getElementById("metricRmse").textContent     = data.metrics.rmse.toFixed(4);
  document.getElementById("metricBaseline").textContent = data.metrics.rmse_baseline.toFixed(4);
  document.getElementById("metricMae").textContent      = data.metrics.mae.toFixed(4);

  /* ── RMSE comparison bars ──────────────────────────────────────── */
  const { baseline_label, baseline_value, model_label, model_value } = data.rmse_comparison;
  const maxVal = Math.max(baseline_value, model_value) * 1.1; // 10% breathing room

  document.getElementById("baselineLabel").textContent = baseline_label;
  document.getElementById("modelLabel").textContent    = model_label;
  document.getElementById("baselineVal").textContent   = baseline_value.toFixed(4);
  document.getElementById("modelVal").textContent      = model_value.toFixed(4);

  setTimeout(() => {
    document.getElementById("baselineBar").style.width = (baseline_value / maxVal * 100) + "%";
    document.getElementById("modelBar").style.width    = (model_value    / maxVal * 100) + "%";
  }, 80); // small delay for CSS transition

  /* ── Rating distribution ───────────────────────────────────────── */
  const maxPct = Math.max(...data.rating_distribution.map(d => d.pct));
  const chartEl = document.getElementById("distChart");

  chartEl.innerHTML = data.rating_distribution.map(d => {
    const heightPct = (d.pct / maxPct * 100).toFixed(1);
    const colorClass = BAR_COLORS[d.color] || "pr-dist-bar--teal";
    return `
      <div class="pr-dist-bar-wrap">
        <span class="pr-dist-pct">${d.pct}%</span>
        <div class="pr-dist-bar ${colorClass}" style="height:${heightPct}%"></div>
        <span class="pr-dist-star">${d.rating}★</span>
      </div>`;
  }).join("");

  /* ── KPI tiles ─────────────────────────────────────────────────── */
  const dm = data.dataset_metrics;
  document.getElementById("kpiClean").textContent    = dm.clean_ratings.toLocaleString();
  document.getElementById("kpiUsers").textContent    = dm.unique_users.toLocaleString();
  document.getElementById("kpiProducts").textContent = dm.products.toLocaleString();
  document.getElementById("kpiSparsity").textContent = dm.sparsity_pct.toFixed(2) + "%";

  /* ── Honest analysis ───────────────────────────────────────────── */
  document.getElementById("honestText").textContent = data.honest_analysis;
}

loadEvaluation();
