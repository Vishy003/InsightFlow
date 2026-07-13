const $ = (selector) => document.querySelector(selector);

function toast(message) {
  const element = $("#toast");
  element.textContent = message;
  element.classList.remove("hidden");
  window.setTimeout(() => element.classList.add("hidden"), 3200);
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || "Request failed");
  return payload;
}

function percent(value) {
  return `${Math.round(Number(value) * 100)}%`;
}

async function refreshDashboard() {
  try {
    const [health, metrics, summary, history] = await Promise.all([
      request("/api/health"),
      request("/api/model/metrics"),
      request("/api/predictions/summary"),
      request("/api/predictions?limit=12"),
    ]);
    $("#system-status").textContent = "System healthy";
    $("#model-version").textContent = `Model ${health.model_version}`;
    $("#metric-accuracy").textContent = percent(metrics.accuracy);
    $("#metric-auc").textContent = Number(metrics.roc_auc).toFixed(2);
    $("#metric-total").textContent = summary.total;
    $("#metric-high-risk").textContent = summary.high_risk;
    renderHistory(history.predictions);
  } catch (error) {
    $("#system-status").textContent = "Connection error";
    toast(error.message);
  }
}

function renderHistory(predictions) {
  const body = $("#history-body");
  if (!predictions.length) {
    body.innerHTML = '<tr><td colspan="5">No predictions yet</td></tr>';
    return;
  }
  body.innerHTML = predictions.map((item) => `
    <tr>
      <td>${item.record_id}</td>
      <td>${percent(item.probability)}</td>
      <td class="risk-${item.risk_band.toLowerCase()}">${item.risk_band}</td>
      <td>${item.predicted_class}</td>
      <td>${new Date(item.created_at).toLocaleString()}</td>
    </tr>`).join("");
}

function formRecord(form) {
  const data = new FormData(form);
  return {
    record_id: data.get("record_id"),
    age: Number(data.get("age")),
    monthly_spend: Number(data.get("monthly_spend")),
    support_tickets: Number(data.get("support_tickets")),
    account_tenure_months: Number(data.get("account_tenure_months")),
    region: data.get("region"),
    device_type: data.get("device_type"),
    is_active: data.get("is_active") === "true",
  };
}

$("#prediction-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const result = await request("/api/predict", { method: "POST", body: JSON.stringify(formRecord(event.currentTarget)) });
    $("#prediction-result").classList.remove("hidden");
    $("#result-band").textContent = `${result.risk_band} risk`;
    $("#result-id").textContent = result.record_id;
    $("#result-probability").textContent = percent(result.probability);
    $("#gauge-fill").style.width = percent(result.probability);
    await refreshDashboard();
  } catch (error) { toast(error.message); }
});

function parseCsv(text) {
  const [headerLine, ...lines] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(",").map((value) => value.trim());
  return lines.filter(Boolean).map((line) => {
    const values = line.split(",").map((value) => value.trim());
    const row = Object.fromEntries(headers.map((header, index) => [header, values[index]]));
    return {
      ...row,
      age: Number(row.age), monthly_spend: Number(row.monthly_spend),
      support_tickets: Number(row.support_tickets), account_tenure_months: Number(row.account_tenure_months),
      is_active: ["true", "1", "yes"].includes(String(row.is_active).toLowerCase()),
    };
  });
}

$("#csv-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const status = $("#upload-status");
  try {
    status.textContent = `Validating ${file.name}`;
    const records = parseCsv(await file.text());
    if (records.length > 500) throw new Error("CSV is limited to 500 records");
    const quality = await request("/api/data/quality", { method: "POST", body: JSON.stringify(records) });
    if (quality.blocking_issues) throw new Error(`${quality.blocking_issues} blocking data issues found`);
    const result = await request("/api/predict/batch", { method: "POST", body: JSON.stringify({ records }) });
    status.textContent = `${result.processed} records validated and scored`;
    toast("Batch scoring complete");
    await refreshDashboard();
  } catch (error) { status.textContent = error.message; toast(error.message); }
});

$("#refresh-button").addEventListener("click", refreshDashboard);
refreshDashboard();
