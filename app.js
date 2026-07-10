const tabButtons = document.querySelectorAll(".tab");
const heroButtons = document.querySelectorAll(".hero__cta .btn");
const panels = {
  forward: document.getElementById("panel-forward"),
  inverse: document.getElementById("panel-inverse"),
  insight: document.getElementById("panel-insight"),
};

const forwardForm = document.getElementById("forward-form");
const inverseForm = document.getElementById("inverse-form");

const metricEls = document.querySelectorAll("[data-metric]");
const structureEls = document.querySelectorAll("[data-structure]");
const inverseNote = document.getElementById("inverse-note");
const inverseProgress = document.getElementById("inverse-progress");
const progressText = document.getElementById("progress-text");
const progressFill = document.querySelector(".progress__fill");
const metricSelect = document.getElementById("metric-select");

let radarChart;
let scatterChart;
let pollTimer;

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

const toNumber = (value, fallback = 0) => {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
};

const apiRequest = async (path, payload) => {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Request failed");
  }

  return response.json();
};

const apiGet = async (path) => {
  const response = await fetch(path);
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Request failed");
  }
  return response.json();
};

const formatMetric = (key, value) => {
  if (value === undefined || value === null || Number.isNaN(value)) return "-";
  if (key === "ITRm" || key === "ITRf") {
    const num = Number(value);
    if (num === 0) return "0";
    if (Math.abs(num) < 0.001) return num.toExponential(2);
    return num.toFixed(4);
  }
  return Number(value).toFixed(2);
};

const formatStructure = (key, value) => {
  if (value === undefined || value === null || Number.isNaN(value)) return "-";
  if (key === "Phase") return String(value);
  if (key === "ER") {
    const num = Number(value);
    if (num === 0) return "0";
    if (Math.abs(num) < 0.001) return num.toExponential(2);
    return num.toFixed(6);
  }
  const digits = key === "Vf" ? 3 : 2;
  return Number(value).toFixed(digits);
};

const updateMetrics = (metrics) => {
  metricEls.forEach((el) => {
    const key = el.dataset.metric;
    const value = metrics[key];
    el.textContent = formatMetric(key, value);
  });
};

const updateStructures = (structures) => {
  structureEls.forEach((el) => {
    const key = el.dataset.structure;
    const value = structures[key];
    el.textContent = formatStructure(key, value);
  });
};

const setActiveTab = (tab) => {
  tabButtons.forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.tab === tab);
  });
  Object.entries(panels).forEach(([key, panel]) => {
    panel.classList.toggle("is-active", key === tab);
  });
};

const attachTabHandlers = () => {
  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  heroButtons.forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });
};

const initRadarChart = () => {
  const ctx = document.getElementById("forward-radar").getContext("2d");
  radarChart = new Chart(ctx, {
    type: "radar",
    data: {
      labels: ["ES", "TC", "EC"],
      datasets: [
        {
          label: "Prediction",
          data: [0, 0, 0],
          backgroundColor: "rgba(249, 115, 22, 0.25)",
          borderColor: "rgba(249, 115, 22, 0.9)",
          borderWidth: 2,
          pointBackgroundColor: "#f9b36a",
        },
      ],
    },
    options: {
      scales: {
        r: {
          angleLines: { color: "rgba(255, 255, 255, 0.08)" },
          grid: { color: "rgba(255, 255, 255, 0.08)" },
          pointLabels: { color: "#f4f4f6", font: { size: 12 } },
          ticks: { display: false },
        },
      },
      plugins: {
        legend: { display: false },
      },
    },
  });
};

const initScatterChart = () => {
  const ctx = document.getElementById("pred-scatter").getContext("2d");
  scatterChart = new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Prediction vs Actual",
          data: [],
          backgroundColor: "rgba(68, 211, 199, 0.7)",
        },
        {
          label: "Ideal y=x",
          data: [],
          type: "line",
          borderColor: "rgba(249, 115, 22, 0.6)",
          borderWidth: 2,
          pointRadius: 0,
        },
      ],
    },
    options: {
      scales: {
        x: {
          type: "linear",
          title: { display: true, text: "Actual" },
          grid: { color: "rgba(255, 255, 255, 0.08)" },
          ticks: { color: "#b5b7c6" },
        },
        y: {
          type: "linear",
          title: { display: true, text: "Predicted" },
          grid: { color: "rgba(255, 255, 255, 0.08)" },
          ticks: { color: "#b5b7c6" },
        },
      },
      plugins: {
        legend: { display: false },
      },
    },
  });
};

const refreshRadar = (metrics) => {
  if (!radarChart) return;
  const deltaH = clamp(metrics.deltaH || 0, 0, 320);
  const tc = clamp(metrics.TC || 0, 0, 14);
  const ec = clamp(Math.log10(Math.max(metrics.EC || 1e-12, 1e-12)), -6, 5) + 6;

  radarChart.data.datasets[0].data = [deltaH / 3.2, tc * 2.5, ec * 10];
  radarChart.update();
};

const setInverseLoading = (isLoading) => {
  if (!inverseProgress) return;
  inverseProgress.classList.toggle("is-active", isLoading);
  if (!isLoading) {
    if (progressText) progressText.textContent = "0%";
    if (progressFill) progressFill.style.width = "0%";
  }
};

const updateProgress = (gen, maxGen) => {
  if (!progressText || !progressFill) return;
  const percent = maxGen ? Math.min(100, Math.round((gen / maxGen) * 100)) : 0;
  progressText.textContent = `${percent}%`;
  progressFill.style.width = `${percent}%`;
};

const forwardSubmit = async (event) => {
  event.preventDefault();
  const data = new FormData(forwardForm);
  const payload = {
    n: toNumber(data.get("n"), 28),
    Vf: toNumber(data.get("Vf"), 0.08),
    t: toNumber(data.get("t"), 60),
    Phase: data.get("Phase") || "am",
    ER: toNumber(data.get("ER"), 1e-8),
  };

  try {
    const result = await apiRequest("/api/forward", payload);
    updateMetrics(result.predictions || {});
    refreshRadar(result.predictions || {});
  } catch (error) {
    updateMetrics({});
    inverseNote.textContent = "Forward prediction failed. Check server.";
    console.error(error);
  }
};

const stopPolling = () => {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
};

const startPolling = (jobId) => {
  stopPolling();
  pollTimer = setInterval(async () => {
    try {
      const status = await apiGet(`/api/inverse/status?id=${jobId}`);
      updateProgress(status.generation || 0, status.max_generations || 0);
      if (status.status === "done") {
        stopPolling();
        setInverseLoading(false);
        updateStructures(status.result?.structure || {});
        if (status.result?.predictions) {
          inverseNote.textContent =
            `Matched ES=${status.result.predictions.deltaH?.toFixed(1)} J/g, ` +
            `TC=${status.result.predictions.TC?.toFixed(2)} W/m·K, ` +
            `EC=${status.result.predictions.EC?.toExponential(2)} S/m`;
        } else {
          inverseNote.textContent = "No prediction returned.";
        }
      } else if (status.status === "error") {
        stopPolling();
        setInverseLoading(false);
        inverseNote.textContent = status.error || "Inverse search failed.";
      }
    } catch (error) {
      stopPolling();
      setInverseLoading(false);
      inverseNote.textContent = "Inverse search failed. Check server.";
      console.error(error);
    }
  }, 400);
};

const inverseSubmit = async (event) => {
  event.preventDefault();
  const data = new FormData(inverseForm);
  const payload = {
    targets: {
      deltaH: toNumber(data.get("target_deltaH"), 180),
      TC: toNumber(data.get("target_TC"), 4.2),
      EC: toNumber(data.get("target_EC"), 120),
    },
    phase_constraint: data.get("phase_constraint") || "any",
    search: toNumber(data.get("search"), 800),
  };

  try {
    setInverseLoading(true);
    const start = await apiRequest("/api/inverse/start", payload);
    updateProgress(0, start.max_generations || 0);
    startPolling(start.job_id);
  } catch (error) {
    setInverseLoading(false);
    updateStructures({});
    inverseNote.textContent = "Inverse search failed. Check server.";
    console.error(error);
  }
};

const displayNameMap = {
  deltaH: "ES",
};

const axisLabelMap = {
  TC: "TC (W/(m·K))",
  EC: "EC (S/m)",
  ITRm: "ITRm (m²·K/W)",
  ITRf: "ITRf (m²·K/W)",
  deltaH: "ES (J/g)",
};

const formatAxisTick = (value, isLog) => {
  if (!Number.isFinite(value)) return "";
  if (isLog) return Number(value).toExponential(1);
  if (Math.abs(value) >= 1000 || (Math.abs(value) > 0 && Math.abs(value) < 0.001)) {
    return Number(value).toExponential(1);
  }
  return Number(value).toFixed(2);
};
const loadScatter = async (metric) => {
  if (!scatterChart) return;
  try {
    const data = await apiGet(`/api/pred-vs-actual?metric=${metric}`);
    const points = data.points || [];
    scatterChart.data.datasets[0].data = points;

    let min = 0;
    let max = 1;
    if (points.length > 0) {
      const values = points.flatMap((p) => [p.x, p.y]).filter((v) => Number.isFinite(v));
      min = Math.min(...values);
      max = Math.max(...values);
    }
    const padding = (max - min) * 0.05 || 1;
    const minVal = min - padding;
    const maxVal = max + padding;

    const label = axisLabelMap[metric] || metric;
    const isLog = metric === "ITRm" || metric === "ITRf";
    const axisMin = isLog ? Math.max(min / 1.15, 1e-12) : minVal;
    const axisMax = isLog ? Math.max(max * 1.15, axisMin * 1.5) : maxVal;

    scatterChart.data.datasets[1].data = [
      { x: axisMin, y: axisMin },
      { x: axisMax, y: axisMax },
    ];

    scatterChart.options.scales.x.title.text = `Actual ${label}`;
    scatterChart.options.scales.y.title.text = `Predicted ${label}`;
    scatterChart.options.scales.x.type = isLog ? "logarithmic" : "linear";
    scatterChart.options.scales.y.type = isLog ? "logarithmic" : "linear";
    scatterChart.options.scales.x.min = axisMin;
    scatterChart.options.scales.x.max = axisMax;
    scatterChart.options.scales.y.min = axisMin;
    scatterChart.options.scales.y.max = axisMax;
    scatterChart.options.scales.x.ticks.callback = (value) => formatAxisTick(Number(value), isLog);
    scatterChart.options.scales.y.ticks.callback = (value) => formatAxisTick(Number(value), isLog);
    scatterChart.update();
  } catch (error) {
    console.error(error);
  }
};

const init = () => {
  attachTabHandlers();
  initRadarChart();
  initScatterChart();
  forwardForm.addEventListener("submit", forwardSubmit);
  inverseForm.addEventListener("submit", inverseSubmit);

  forwardForm.dispatchEvent(new Event("submit"));

  fetch("/api/metrics")
    .then((res) => (res.ok ? res.json() : null))
    .then((data) => {
      if (!data) return;
      const list = document.getElementById("metrics-list");
      if (!list) return;
      list.innerHTML = "";
      Object.entries(data).forEach(([name, metrics]) => {
        const item = document.createElement("div");
        item.className = "insight";
        const r2 = metrics?.test?.r2;
        const rmse = metrics?.test?.rmse;
        const mae = metrics?.test?.mae;
        item.innerHTML = `
          <span class="insight__title">${displayNameMap[name] || name}</span>
          <p>R2=${r2?.toFixed ? r2.toFixed(4) : r2}, RMSE=${rmse?.toFixed ? rmse.toFixed(4) : rmse}, MAE=${mae?.toFixed ? mae.toFixed(4) : mae}</p>
        `;
        list.appendChild(item);
      });
    })
    .catch(() => {});

  if (metricSelect) {
    metricSelect.addEventListener("change", () => loadScatter(metricSelect.value));
    loadScatter(metricSelect.value);
  }
};

window.addEventListener("DOMContentLoaded", init);











