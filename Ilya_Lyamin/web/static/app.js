// Шаги страницы: карта -> режим -> модель -> сид -> дообучение и отчёт или проход агента (инференс)

const STATES = {
  queued: "В очереди",
  running: "Идёт дообучение",
  report: "Собираем отчёт",
  done: "Готово",
  error: "Ошибка",
  cancelled: "Запуск отменён",
};

let maps = [];
// mode: "fine_tuning" или "inference"
let chosen = { map: null, mode: null, model: null };
let jobId = null;
let shownPass = 0;
let poller = null;
let previewTimer = null;

const $ = (id) => document.getElementById(id);

function show(viewId) {
  for (const view of document.querySelectorAll("main > section")) {
    view.hidden = view.id !== viewId;
  }
  for (const title of document.querySelectorAll(".map-title")) {
    title.textContent = chosen.map ? chosen.map.name : "";
  }
}

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

// 1. Карты
async function loadMaps() {
  maps = await api("/api/maps");
  const container = $("maps");
  container.innerHTML = "";
  for (const map of maps) {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<img loading="lazy" alt=""><div></div>`;
    card.querySelector("img").src = map.preview;
    card.querySelector("div").textContent = map.name.replace(/^MiniGrid-/, "");
    card.onclick = () => {
      chosen = { map, mode: null, model: null };
      $("inference-button").disabled = map.models.inference.length === 0;
      $("fine-tune-button").disabled = map.models.fine_tuning.length === 0;
      $("mode-note").hidden = !$("inference-button").disabled && !$("fine-tune-button").disabled;
      show("mode-view");
    };
    container.appendChild(card);
  }
}

// 2. Режим
function chooseMode(mode) {
  chosen.mode = mode;
  $("models-hint").textContent = mode === "inference" ? "Выберите модель для инференса" : "Выберите модель для дообучения";
  const list = $("models");
  list.innerHTML = "";
  chosen.map.models[mode].forEach((name, index) => {
    const button = document.createElement("button");
    button.textContent = name;
    button.onclick = () => chooseModel(index);
    list.appendChild(button);
  });
  show("models-view");
}

$("inference-button").onclick = () => chooseMode("inference");
$("fine-tune-button").onclick = () => chooseMode("fine_tuning");

// 3-4. Модель и сид
function modelName() {
  return chosen.map.models[chosen.mode][chosen.model];
}

function chooseModel(index) {
  chosen.model = index;
  $("model-title").textContent = "Модель: " + modelName();
  $("start-button").textContent = chosen.mode === "inference" ? "Запустить инференс" : "Запустить дообучение";
  $("start-error").hidden = true;
  show("seed-view");
  updatePreview();
}

function updatePreview() {
  const seed = $("seed").value;
  if (seed === "") return;
  $("seed-preview").src = `/api/preview?map=${encodeURIComponent(chosen.map.name)}&seed=${seed}`;
}

$("seed").oninput = () => {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(updatePreview, 300);
};

$("start-button").onclick = async () => {
  $("start-button").disabled = true;
  $("start-error").hidden = true;
  try {
    const url = chosen.mode === "inference" ? "/api/inference" : "/api/jobs";
    const data = await api(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ map: chosen.map.name, model: chosen.model, seed: $("seed").value }),
    });
    if (chosen.mode === "inference") showInference(data);
    else startRun(data.id);
  } catch (error) {
    $("start-error").textContent = error.message;
    $("start-error").hidden = false;
  } finally {
    $("start-button").disabled = false;
  }
};

// 5а. Инференс: сервер сразу возвращает проход агента
function showInference(data) {
  clearInterval(poller);
  poller = null;
  // Ответы опроса прошлого дообучения больше не показываются
  jobId = null;
  $("run-title").textContent = `${chosen.map.name}, ${modelName()}, сид ${data.seed}`;
  $("run-state").textContent = "Инференс";
  $("run-caption").textContent = `Награда ${data.reward.toFixed(3)}, шагов: ${data.steps}`;
  $("run-message").textContent = data.win ? "Агент дошёл до цели" : "Агент не дошёл до цели";
  $("run-message").className = data.win ? "message" : "error";
  $("run-message").hidden = false;
  $("run-pass").src = data.gif;
  $("run-pass").hidden = false;
  $("report").hidden = true;
  $("stop-button").hidden = true;
  $("new-button").hidden = false;
  show("run-view");
}

// 5б. Дообучение: опрос состояния раз в секунду
function startRun(id) {
  clearInterval(poller);
  jobId = id;
  shownPass = 0;
  $("run-title").textContent = `${chosen.map.name}, ${modelName()}, сид ${$("seed").value}`;
  $("run-caption").textContent = "";
  $("run-message").hidden = true;
  // Иначе до первого прохода нового запуска видна гифка прошлого
  $("run-pass").hidden = true;
  $("run-pass").removeAttribute("src");
  $("report").hidden = true;
  $("stop-button").hidden = false;
  $("stop-button").disabled = false;
  $("new-button").hidden = true;
  show("run-view");
  poll();
  poller = setInterval(poll, 1000);
}

async function poll() {
  const id = jobId;
  let status;
  try {
    status = await api(`/api/jobs/${id}`);
    // Ответ пришёл, когда уже запущено другое дообучение
    if (id !== jobId) return;
  } catch (error) {
    $("run-state").textContent = "Нет связи с сервером: " + error.message;
    return;
  }
  let state = STATES[status.state] || status.state;
  if (status.state === "queued") state += `: место ${status.position}`;
  if (status.state === "running") state += `, эпизодов: ${status.episodes}`;
  $("run-state").textContent = state;
  $("run-caption").textContent = status.caption || "";
  if (status.message) {
    $("run-message").textContent = status.message;
    $("run-message").className = status.state === "error" ? "error" : "message";
    $("run-message").hidden = false;
  }
  if (status.pass && status.pass !== shownPass) {
    shownPass = status.pass;
    showPass(id, `/runs/${id}/pass_${shownPass}.gif`);
  }
  if (["done", "error", "cancelled"].includes(status.state)) finishRun(status);
}

// Гифка показывается, только когда загрузилась и пока открыт тот же запуск
function showPass(id, url) {
  const image = new Image();
  image.onload = () => {
    if (id !== jobId) return;
    $("run-pass").src = url;
    $("run-pass").hidden = false;
  };
  image.src = url;
}

function finishRun(status) {
  clearInterval(poller);
  poller = null;
  $("stop-button").hidden = true;
  $("new-button").hidden = false;
  if (status.report) {
    $("report").innerHTML = status.report;
    $("report").hidden = false;
  }
}

$("stop-button").onclick = async () => {
  $("stop-button").disabled = true;
  await api(`/api/jobs/${jobId}/stop`, { method: "POST" });
};

$("new-button").onclick = () => {
  jobId = null;
  show("maps-view");
};

for (const button of document.querySelectorAll("button.back")) {
  button.onclick = () => show(button.dataset.back);
}

// Закрытие вкладки во время дообучения останавливает его
window.addEventListener("pagehide", () => {
  if (poller !== null) navigator.sendBeacon(`/api/jobs/${jobId}/stop`);
});

loadMaps().catch((error) => { $("maps").textContent = "Не удалось загрузить карты: " + error.message; });
