/**
 * dashboard.js — Real-time dashboard via WebSocket
 *
 * Connects to ws://<host>/ws/frames and renders:
 *   • 4 live camera feeds (base64 JPEG → <img> src)
 *   • Signal state indicators & countdown timers
 *   • Vehicle counts + detected plates
 *   • Violation log table (newest row at top)
 */

const WS_URL = `ws://${location.host}/ws/frames`;
const MAX_VIOLATIONS = 50;   // keep only last N rows in table

let ws;
let violationCount = 0;
let totalCount = 0;

// ── Clock ─────────────────────────────────────────────────────────────────────
function updateClock() {
  const now = new Date();
  document.getElementById("clock").textContent =
    now.toLocaleTimeString("en-IN", { hour12: false });
}
setInterval(updateClock, 1000);
updateClock();

// ── WebSocket ─────────────────────────────────────────────────────────────────
function connect() {
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    document.getElementById("conn-badge").textContent = "● Connected";
    document.getElementById("conn-badge").className = "badge connected";
    console.info("WS connected.");
  };

  ws.onmessage = (evt) => {
    const data = JSON.parse(evt.data);
    renderLanes(data.lanes || []);
    renderSignals(data.signals || []);
  };

  ws.onclose = () => {
    document.getElementById("conn-badge").textContent = "● Disconnected";
    document.getElementById("conn-badge").className = "badge disconnected";
    setTimeout(connect, 3000);   // auto-reconnect
  };

  ws.onerror = (err) => {
    console.error("WS error", err);
    ws.close();
  };
}

// ── Lanes ─────────────────────────────────────────────────────────────────────
function renderLanes(lanes) {
  let total = 0;
  let anyEmergency = false;

  lanes.forEach(lane => {
    const { lane_id: id, frame_b64, count, signal, emergency, fps, violations, plates } = lane;

    // Frame
    const img = document.getElementById(`frame-${id}`);
    if (img && frame_b64) {
      img.src = `data:image/jpeg;base64,${frame_b64}`;
    }

    // Signal dot
    const dot = document.getElementById(`sig-${id}`);
    if (dot) {
      dot.className = `signal-dot ${signal}`;
    }
    const lbl = document.getElementById(`siglabel-${id}`);
    if (lbl) lbl.textContent = signal;

    // Card border
    const card = document.getElementById(`lane-${id}`);
    if (card) {
      card.className = `lane-card ${signal.toLowerCase()}${emergency ? " emergency" : ""}`;
    }

    // Count
    const cnt = document.getElementById(`cnt-${id}`);
    if (cnt) cnt.textContent = count;

    // FPS
    const fpsEl = document.getElementById(`fps-${id}`);
    if (fpsEl) fpsEl.textContent = fps.toFixed(1);

    // Latest plate
    const plateEl = document.getElementById(`plate-${id}`);
    if (plateEl) {
      const plateList = Object.values(plates || {});
      plateEl.textContent = plateList.length ? plateList[plateList.length - 1] : "";
    }

    total += count;
    if (emergency) anyEmergency = true;

    // Violations
    if (violations && violations.length > 0) {
      violations.forEach(v => addViolationRow(v, id));
    }
  });

  document.getElementById("total-count").textContent = total;
  document.getElementById("emergency-status").textContent = anyEmergency ? "⚠️ ACTIVE" : "None";
  if (anyEmergency) {
    document.getElementById("stat-emergency").style.borderColor = "var(--yellow)";
  } else {
    document.getElementById("stat-emergency").style.borderColor = "";
  }
}

// ── Signal Timers ─────────────────────────────────────────────────────────────
function renderSignals(signals) {
  const grid = document.getElementById("signal-grid");
  if (!grid) return;

  // Build or update cards
  signals.forEach(sig => {
    const { lane_id, state, green_time, time_remaining } = sig;
    let card = document.getElementById(`sigcard-${lane_id}`);
    if (!card) {
      card = document.createElement("div");
      card.id = `sigcard-${lane_id}`;
      card.className = "sig-card";
      card.innerHTML = `
        <div class="sig-name">Lane ${lane_id}</div>
        <div class="sig-state ${state}" id="sigstate-${lane_id}">${state}</div>
        <div class="sig-timer" id="sigtimer-${lane_id}"></div>
        <div class="sig-bar"><div class="sig-bar-fill" id="sigbar-${lane_id}"></div></div>
      `;
      grid.appendChild(card);
    }

    card.className = `sig-card ${state}`;

    const stateEl = document.getElementById(`sigstate-${lane_id}`);
    if (stateEl) {
      stateEl.textContent = state;
      stateEl.className = `sig-state ${state}`;
    }

    const timerEl = document.getElementById(`sigtimer-${lane_id}`);
    if (timerEl) {
      timerEl.textContent = state === "GREEN"
        ? `${time_remaining.toFixed(0)}s remaining`
        : state;
    }

    const barEl = document.getElementById(`sigbar-${lane_id}`);
    if (barEl && green_time > 0) {
      const pct = Math.min(100, (time_remaining / green_time) * 100);
      barEl.style.width = `${pct}%`;
    }
  });
}

// ── Violations Table ──────────────────────────────────────────────────────────
function addViolationRow(v, laneId) {
  const tbody = document.getElementById("violation-tbody");
  if (!tbody) return;

  violationCount++;
  document.getElementById("violation-count").textContent = violationCount;

  const ts = new Date(v.timestamp * 1000).toLocaleTimeString("en-IN", { hour12: false });
  const tr = document.createElement("tr");
  tr.className = "violation-new";
  tr.innerHTML = `
    <td>${ts}</td>
    <td>Lane ${laneId}</td>
    <td>#${v.vehicle_id}</td>
    <td><span style="font-family:monospace;color:var(--red)">${v.plate || "UNKNOWN"}</span></td>
    <td>🔴 Red Light</td>
  `;

  tbody.insertBefore(tr, tbody.firstChild);

  // Keep table from growing forever
  while (tbody.rows.length > MAX_VIOLATIONS) {
    tbody.deleteRow(tbody.rows.length - 1);
  }
}

// ── Fetch historical violations on load ───────────────────────────────────────
async function loadHistoricViolations() {
  try {
    const resp = await fetch("/api/violations?limit=20");
    const data = await resp.json();
    (data.violations || []).reverse().forEach(v => {
      addViolationRow({
        timestamp:  v.timestamp,
        vehicle_id: v.vehicle_id,
        plate:      v.number_plate,
      }, v.lane_id);
    });
  } catch (e) {
    console.warn("Could not load historic violations:", e);
  }
}

// ── Boot ──────────────────────────────────────────────────────────────────────
loadHistoricViolations();
connect();
