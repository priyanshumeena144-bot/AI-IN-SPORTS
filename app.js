const STORAGE_KEY = "fitai-dashboard-v1";

const initialState = {
  sleep: 7.4,
  recovery: 7,
  soreness: 3,
  feeling: "good",
  sessions: [
    { name: "Full body strength", type: "Strength", duration: 40, effort: 6, date: "Today", load: 240 },
    { name: "Easy run", type: "Cardio", duration: 35, effort: 5, date: "Yesterday", load: 175 },
    { name: "Mobility & stretch", type: "Mobility", duration: 25, effort: 3, date: "Mon, Nov 9", load: 75 },
    { name: "Upper body strength", type: "Strength", duration: 38, effort: 4, date: "Sat, Nov 7", load: 152 },
  ],
};

function readState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (!saved || typeof saved !== "object") return structuredClone(initialState);
    return {
      ...initialState,
      ...saved,
      sessions: Array.isArray(saved.sessions) ? saved.sessions : structuredClone(initialState.sessions),
    };
  } catch (error) {
    console.warn("FitAI could not load saved dashboard data.", error);
    return structuredClone(initialState);
  }
}

let state = readState();
let toastTimeout;

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (error) {
    console.error("FitAI could not save dashboard data.", error);
    showToast("Your browser couldn't save this update.");
  }
}

function getWeeklyLoad() {
  return state.sessions.reduce((total, session) => total + Number(session.load || 0), 0);
}

function getReadiness() {
  const load = getWeeklyLoad();
  const score = Math.round(Math.max(18, Math.min(98,
    42 + state.sleep * 3 + state.recovery * 3.1 - state.soreness * 2.7 - Math.max(0, load - 700) * 0.045
  )));
  return score;
}

function getScoreStatus(score) {
  if (score >= 75) return { label: "Good", message: "You’re in a good place to train today.", color: "#4b9b69", ring: "#4b9b69" };
  if (score >= 55) return { label: "Moderate", message: "A steady session could suit you today.", color: "#bc8a45", ring: "#d0a252" };
  return { label: "Take it easy", message: "Consider a lighter session or extra rest.", color: "#bd715c", ring: "#cc7965" };
}

function renderSummary() {
  const load = getWeeklyLoad();
  const score = getReadiness();
  const status = getScoreStatus(score);
  const ring = document.querySelector("#scoreRing");
  ring.style.background = `conic-gradient(${status.ring} 0deg ${score * 3.6}deg, #edf2eb ${score * 3.6}deg 360deg)`;
  ring.setAttribute("aria-label", `Recovery score ${score} out of 100`);
  document.querySelector("#scoreValue").textContent = score;
  const chip = document.querySelector("#statusChip");
  chip.innerHTML = `<i></i> ${status.label}`;
  chip.style.color = status.color;
  chip.style.backgroundColor = `${status.color}14`;
  document.querySelector("#recoveryMessage").textContent = status.message;
  document.querySelector("#artScore").textContent = `${score}%`;
  document.querySelector("#loadValue").textContent = load.toLocaleString();
  document.querySelector("#loadMarker").style.left = `${Math.min(96, Math.max(2, load / 1000 * 100))}%`;
  document.querySelector("#sleepValue").textContent = Number(state.sleep).toFixed(1);
  const sleepProgress = Math.min(100, Number(state.sleep) / 8 * 100);
  document.querySelector("#sleepBar").style.width = `${sleepProgress}%`;
  document.querySelector("#sleepBar").parentElement.setAttribute("aria-label", `Sleep: ${Number(state.sleep).toFixed(1)} hours, ${Math.round(sleepProgress)} percent of an 8-hour reference goal`);
  document.querySelector("#sleepCaption").textContent = `${Math.round(sleepProgress)}% of an 8-hour reference goal`;
  document.querySelector("#sessionCount").textContent = `${state.sessions.length} sessions`;
  document.querySelector("#sessionsCount").textContent = `${state.sessions.length} logged sessions`;
  const advice = score < 55
    ? "Your entered sleep, recovery, and soreness values produce a lower heuristic score. The prototype suggests a lighter session or rest; it cannot assess injury or diagnose fatigue."
    : load < 850
      ? "Your inputs produce a moderate-to-high heuristic score and the logged load is below the prototype's 850 AU guidance threshold. Treat this as a demo calculation, not a physiological assessment."
      : "The logged load exceeds the prototype's 850 AU guidance threshold. This simple demo suggests an easier day; it is not a validated measure of training strain.";
  document.querySelector("#insightCopy").textContent = advice;
  document.querySelector("#insightActionText").textContent = score < 55
    ? "Prioritize a light session or rest"
    : score < 75
      ? "An easy session could suit today"
      : "A moderate session could suit today";
}

function renderSessions() {
  const list = document.querySelector("#sessionList");
  if (!state.sessions.length) {
    list.innerHTML = '<div class="empty-sessions">No sessions yet. Log your first workout to get started.</div>';
    return;
  }
  const icons = { Strength: "↗", Cardio: "⌁", Mobility: "◌", Sports: "✳" };
  list.innerHTML = state.sessions.slice(0, 4).map((session) => {
    const type = ["Strength", "Cardio", "Mobility", "Sports"].includes(session.type) ? session.type : "Strength";
    return `<div class="session-row">
      <span class="session-icon ${type.toLowerCase()}">${icons[type]}</span>
      <span class="session-name">${escapeHtml(session.name)}<small class="session-meta">${type} · ${Number(session.duration)} min</small></span>
      <span class="session-load">${Number(session.load)} AU</span>
      <span class="session-date">${escapeHtml(session.date)}</span>
    </div>`;
  }).join("");
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

function renderChart(days = 7) {
  const svg = document.querySelector("#activityChart");
  const width = 720;
  const height = 230;
  const left = 37;
  const right = 9;
  const top = 12;
  const bottom = 28;
  const chartWidth = width - left - right;
  const chartHeight = height - top - bottom;
  const defaults = [48, 65, 34, 79, 45, 70, 53, 62, 37, 73, 52, 81, 46, 65, 42, 69, 57, 78, 44, 67, 55, 74, 39, 61, 48, 83, 54, 72, 43, 76];
  const visible = defaults.slice(0, days);
  const recent = state.sessions.slice(0, 4).reduce((sum, session) => sum + Number(session.load), 0);
  if (visible.length) visible[visible.length - 1] = Math.min(95, Math.max(28, Math.round(recent / 10)));
  const recovery = visible.map((_, index) => Math.min(94, Math.max(35, 44 + (index * 7 % 33) + (getReadiness() - 70) * 0.3)));
  const x = (index) => left + index * chartWidth / Math.max(visible.length - 1, 1);
  const y = (value) => top + chartHeight * (1 - value / 100);
  const line = (values) => values.map((value, index) => `${index ? "L" : "M"} ${x(index).toFixed(1)} ${y(value).toFixed(1)}`).join(" ");
  const area = `${line(visible)} L ${x(visible.length - 1).toFixed(1)} ${top + chartHeight} L ${left} ${top + chartHeight} Z`;
  const labels = days === 7 ? ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] : days === 14
    ? ["Wk 1", "2", "3", "4", "5", "6", "7", "Wk 2", "9", "10", "11", "12", "13", "14"]
    : ["1", "3", "5", "7", "9", "11", "13", "15", "17", "19", "21", "23", "25", "27", "30"];
  const ticks = [0, 25, 50, 75, 100];
  const xLabels = labels.map((label, index) => {
    const dataIndex = Math.round(index * (visible.length - 1) / Math.max(labels.length - 1, 1));
    return `<text class="chart-axis-label" x="${x(dataIndex)}" y="${height - 6}" text-anchor="middle">${label}</text>`;
  }).join("");
  svg.innerHTML = `<defs><linearGradient id="workloadGradient" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#65a676" stop-opacity=".2"/><stop offset="100%" stop-color="#65a676" stop-opacity=".015"/></linearGradient></defs>
    ${ticks.map((tick) => `<line class="chart-gridline" x1="${left}" y1="${y(tick)}" x2="${width - right}" y2="${y(tick)}"/><text class="chart-axis-label" x="0" y="${y(tick) + 3}">${tick}</text>`).join("")}
    <path class="chart-workload-area" d="${area}"/><path class="chart-workload-line" d="${line(visible)}"/><path class="chart-recovery-line" d="${line(recovery)}"/>
    ${visible.map((value, index) => `<circle class="chart-point" cx="${x(index)}" cy="${y(value)}" r="3"/>`).join("")}${xLabels}`;
  svg.setAttribute("aria-label", `Training load and recovery over the last ${days} days`);
}

function showToast(message) {
  const toast = document.querySelector("#toast");
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => toast.classList.remove("visible"), 2600);
}

function openModal(id) {
  const modal = document.querySelector(id);
  modal.returnFocusTo = document.activeElement;
  modal.classList.add("open");
  modal.setAttribute("aria-hidden", "false");
  modal.querySelector("input, select, button")?.focus();
}

function closeModal(modal) {
  const returnFocusTo = modal.returnFocusTo;
  returnFocusTo?.focus();
  modal.classList.remove("open");
  modal.setAttribute("aria-hidden", "true");
  delete modal.returnFocusTo;
}

function render() {
  renderSummary();
  renderSessions();
  renderChart(Number(document.querySelector("#rangeSelect").value));
}

function updateDate() {
  const now = new Date();
  document.querySelector("#dateLabel").textContent = now.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
}

document.querySelector("#logWorkoutButton").addEventListener("click", () => openModal("#workoutModal"));
document.querySelector("#editRecoveryButton").addEventListener("click", () => {
  const form = document.querySelector("#recoveryForm");
  form.elements.sleep.value = state.sleep;
  form.elements.recovery.value = state.recovery;
  form.elements.soreness.value = state.soreness;
  document.querySelector("#recoveryRangeValue").textContent = `${state.recovery} / 10`;
  document.querySelector("#sorenessRangeValue").textContent = `${state.soreness} / 10`;
  openModal("#recoveryModal");
});
document.querySelector("#rangeSelect").addEventListener("change", (event) => renderChart(Number(event.target.value)));
document.querySelector("#effortRange").addEventListener("input", (event) => {
  document.querySelector("#effortValue").textContent = `${event.target.value} / 10`;
});
document.querySelector("#recoveryRange").addEventListener("input", (event) => {
  document.querySelector("#recoveryRangeValue").textContent = `${event.target.value} / 10`;
});
document.querySelector("#sorenessRange").addEventListener("input", (event) => {
  document.querySelector("#sorenessRangeValue").textContent = `${event.target.value} / 10`;
});

document.querySelector("#workoutForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = new FormData(form);
  const duration = Number(data.get("duration"));
  const effort = Number(data.get("effort"));
  const name = String(data.get("name")).trim();
  if (!name || duration < 5 || duration > 300 || effort < 1 || effort > 10) return;
  state.sessions.unshift({
    name,
    type: String(data.get("type")),
    duration,
    effort,
    date: "Today",
    load: duration * effort,
  });
  state.sessions = state.sessions.slice(0, 20);
  saveState();
  render();
  closeModal(document.querySelector("#workoutModal"));
  form.reset();
  document.querySelector("#effortValue").textContent = "6 / 10";
  showToast(`“${name}” added to your training log.`);
});

document.querySelector("#recoveryForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const data = new FormData(event.currentTarget);
  const sleep = Number(data.get("sleep"));
  if (!Number.isFinite(sleep) || sleep < 0 || sleep > 16) return;
  state.sleep = sleep;
  state.recovery = Number(data.get("recovery"));
  state.soreness = Number(data.get("soreness"));
  saveState();
  render();
  closeModal(document.querySelector("#recoveryModal"));
  showToast("Your recovery stats have been updated.");
});

document.querySelectorAll(".feeling-option").forEach((button) => {
  button.addEventListener("click", () => {
    state.feeling = button.dataset.feeling;
    document.querySelectorAll(".feeling-option").forEach((option) => option.classList.toggle("selected", option === button));
    document.querySelector("#checkinStatus").textContent = `Feeling ${state.feeling} · saved for today`;
    saveState();
    showToast("Check-in saved. Thanks for sharing.");
  });
});

document.querySelector("#checkinButton").addEventListener("click", () => {
  document.querySelector(".feeling-options").scrollIntoView({ behavior: "smooth", block: "center" });
  document.querySelector(".feeling-option").focus();
});
document.querySelector("#profileButton").addEventListener("click", () => showToast("Profile settings are coming soon."));
document.querySelector("#menuButton").addEventListener("click", () => document.querySelector("#sidebar").classList.toggle("mobile-open"));
document.querySelector("#closeMenuButton").addEventListener("click", () => document.querySelector("#sidebar").classList.remove("mobile-open"));
document.querySelectorAll(".nav-item").forEach((link) => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item === link));
    document.querySelector("#sidebar").classList.remove("mobile-open");
  });
});
document.querySelectorAll("[data-close-modal]").forEach((button) => {
  button.addEventListener("click", () => closeModal(button.closest(".modal-backdrop")));
});
document.querySelectorAll(".modal-backdrop").forEach((modal) => {
  modal.addEventListener("click", (event) => {
    if (event.target === modal) closeModal(modal);
  });
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") document.querySelectorAll(".modal-backdrop.open").forEach(closeModal);
});

if (state.feeling) {
  document.querySelectorAll(".feeling-option").forEach((button) => {
    button.classList.toggle("selected", button.dataset.feeling === state.feeling);
  });
  document.querySelector("#checkinStatus").textContent = `Feeling ${state.feeling} · saved for today`;
}
updateDate();
render();
