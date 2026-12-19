import { readTrack, splitRoute } from "./track.js";
import { framePenalty, scoreCoverage, summarizeRouteScore } from "./score.js";

const byId = id => document.getElementById(id);
const canvas = byId("route-canvas");
const context = canvas.getContext("2d");
const video = byId("video");
const videoPlayer = byId("video-player");
const videoFullscreen = byId("video-fullscreen");
const videoPosition = byId("video-position");
const upload = byId("upload");
const filter = byId("filter");
const osm = byId("osm");
const mapToggle = byId("map-toggle");
const mapLabel = byId("map-label");
const segmentNote = byId("segment-note");
const number = (value, digits = 0) => value.toLocaleString("ru-RU", {
  minimumFractionDigits: digits,
  maximumFractionDigits: digits,
});
const range = segment => `${number(segment.from)}-${number(segment.to)} м`;
function timecode(seconds) {
  const tenths = Math.round(seconds * 10);
  const minutes = Math.floor(tenths / 600);
  return `${minutes}:${String(Math.floor(tenths / 10) % 60).padStart(2, "0")},${tenths % 10}`;
}

const classes = {
  D00: { label: "Продольная трещина", color: "#526e81" },
  D10: { label: "Поперечная трещина", color: "#8662a2" },
  D20: { label: "Сетчатая трещина", color: "#ad751f" },
  D40: { label: "Выбоина", color: "#ac5042" },
};

const state = { segments: [], selected: 0, url: null, file: null, result: null, catalogPage: 1 };
const catalogPageSize = 10;
let map;
let mapTimeout;
let layers = [];
let plotted = [];
let uploadAttempt = 0;

function quality(score) {
  if (score === null) return { color: "#828b86", text: "Оценки пока нет" };
  if (score >= 80) return { color: "#33785d", text: "Хорошее состояние" };
  if (score >= 60) return { color: "#ad751f", text: "Удовлетворительное состояние" };
  return { color: "#ac5042", text: "Плохое состояние" };
}

function drawRoute() {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = width * pixelRatio;
  canvas.height = height * pixelRatio;
  context.scale(pixelRatio, pixelRatio);
  context.strokeStyle = "#d4dce4";
  context.lineWidth = 1;
  context.beginPath();
  for (let x = (width % 32) / 2; x < width; x += 32) {
    context.moveTo(x, 0);
    context.lineTo(x, height);
  }
  for (let y = (height % 32) / 2; y < height; y += 32) {
    context.moveTo(0, y);
    context.lineTo(width, y);
  }
  context.stroke();
  const points = state.segments.flatMap(segment => segment.geometry);
  plotted = [];
  if (!points.length) return;

  const xFactor = Math.max(.001, Math.cos(points[0][0] * Math.PI / 180));
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [lat, lon] of points) {
    minX = Math.min(minX, lon * xFactor);
    maxX = Math.max(maxX, lon * xFactor);
    minY = Math.min(minY, lat);
    maxY = Math.max(maxY, lat);
  }
  const scale = Math.min((width - 72) / Math.max(maxX - minX, 1e-8), (height - 72) / Math.max(maxY - minY, 1e-8));
  const project = ([lat, lon]) => [
    width / 2 + (lon * xFactor - (minX + maxX) / 2) * scale,
    height / 2 - (lat - (minY + maxY) / 2) * scale,
  ];

  function trace(path) {
    context.beginPath();
    context.moveTo(...path[0]);
    for (const point of path.slice(1)) context.lineTo(...point);
    context.stroke();
  }

  context.lineJoin = "round";
  context.lineCap = "round";
  plotted = state.segments.map(segment => segment.geometry.map(project));
  context.lineWidth = 15;
  context.strokeStyle = "#f8fafc";
  plotted.forEach(trace);
  for (const [index, path] of plotted.entries()) {
    context.lineWidth = index === state.selected ? 10 : 7;
    context.strokeStyle = quality(state.segments[index].score).color;
    trace(path);
  }
  const termini = [plotted[0][0], plotted.at(-1).at(-1)];
  for (const [index, [x, y]] of termini.entries()) {
    context.beginPath();
    context.arc(x, y, 5, 0, 2 * Math.PI);
    context.fillStyle = "#f8fafc";
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = "#344657";
    context.stroke();
    context.font = "600 12px Segoe UI, sans-serif";
    context.textAlign = "right";
    context.fillStyle = "#344657";
    context.fillText(index ? "Финиш" : "Старт", x + (index ? 0 : -5), y - 11);
  }
  context.textAlign = "center";
  context.fillText("С", width - 18, 19);
  context.beginPath();
  context.moveTo(width - 18, 24);
  context.lineTo(width - 22, 35);
  context.lineTo(width - 14, 35);
  context.closePath();
  context.fill();
}

function selectSection(index) {
  state.selected = index;
  const segment = state.segments[index];
  const status = segment.score === null ? quality(null).text : `${segment.score}/100 · ${quality(segment.score).text}`;
  segmentNote.textContent = `${range(segment)} · ${status}`;
  for (const [i, button] of [...byId("section-strip").children].entries()) {
    button.setAttribute("aria-pressed", String(i === index));
  }
  drawRoute();
  layers.forEach((layer, i) => layer.setStyle({ weight: index === i ? 9 : 6 }));
}

function closeMap(label = "Схема маршрута") {
  clearTimeout(mapTimeout);
  const previousMap = map;
  map = null;
  if (previousMap) previousMap.remove();
  layers = [];
  osm.hidden = true;
  canvas.hidden = false;
  mapToggle.textContent = "Показать карту";
  mapLabel.textContent = label;
  drawRoute();
}

function openMap() {
  const unavailable = "Подложка недоступна · схема маршрута";
  if (!window.L) {
    closeMap(unavailable);
    return;
  }
  const L = window.L;
  osm.hidden = false;
  canvas.hidden = true;
  mapToggle.textContent = "Показать схему";
  mapLabel.textContent = "Карта загружается…";
  map = L.map(osm, { maxZoom: 19, scrollWheelZoom: false });
  map.attributionControl.setPrefix(false);
  const activeMap = map;
  let hasTile = false;
  const tileLayer = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  });
  const showFallback = () => {
    if (map === activeMap && !hasTile) closeMap(unavailable);
  };
  tileLayer.on("tileload", () => {
    if (map !== activeMap || hasTile) return;
    hasTile = true;
    clearTimeout(mapTimeout);
    mapLabel.textContent = "Карта маршрута";
  });
  tileLayer.on("load", () => queueMicrotask(showFallback));
  layers = state.segments.map((segment, index) =>
    L.polyline(segment.geometry, { color: quality(segment.score).color, weight: state.selected === index ? 9 : 6 })
      .bindTooltip(range(segment))
      .on("click", () => selectSection(index))
      .addTo(map));
  map.fitBounds(L.featureGroup(layers).getBounds(), { padding: [28, 28], maxZoom: 17 });
  mapTimeout = setTimeout(showFallback, 10000);
  tileLayer.addTo(map);
}

function renderRoute() {
  closeMap();
  const strip = byId("section-strip");
  strip.replaceChildren();
  const showRoute = state.segments.length > 0;
  byId("map-empty").hidden = showRoute;
  mapLabel.hidden = !showRoute;
  mapToggle.disabled = !showRoute;
  canvas.hidden = !showRoute;
  segmentNote.textContent = "";
  if (!showRoute) return;
  const buttons = document.createDocumentFragment();
  state.segments.forEach((segment, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = segment.score === null ? `${index + 1}` : `${segment.score}`;
    button.title = range(segment);
    button.setAttribute("aria-label", `Участок ${index + 1}, ${range(segment)}`);
    button.style.setProperty("--segment-color", quality(segment.score).color);
    button.addEventListener("click", () => selectSection(index));
    buttons.append(button);
  });
  strip.append(buttons);
  selectSection(0);
  openMap();
}

function seek(seconds, index) {
  if (video.readyState >= 1) {
    video.pause();
    video.currentTime = seconds;
    video.scrollIntoView({ block: "nearest" });
    video.focus({ preventScroll: true });
  }
  if (index >= 0) selectSection(index);
}

function filteredDefects() {
  return (state.result?.defects ?? [])
    .filter(([type]) => !filter.value || filter.value === type);
}

function defectSection(index) {
  return index >= 0 ? range(state.segments[index]) : "-";
}

function downloadCatalog() {
  const defects = filteredDefects();
  if (!defects.length) return;
  const rows = [["Тип повреждения", "Время в видео", "Участок"],
    ...defects.map(([type, seconds, index]) => [classes[type].label, timecode(seconds), defectSection(index)])];
  const csv = rows.map(row => row.map(value => '"' + value.replaceAll('"', '""') + '"').join(";")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "road-damages.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderCatalog() {
  const defects = filteredDefects();
  const pages = Math.max(1, Math.ceil(defects.length / catalogPageSize));
  state.catalogPage = Math.max(1, Math.min(state.catalogPage, pages));
  const first = (state.catalogPage - 1) * catalogPageSize;
  const rows = defects.slice(first, first + catalogPageSize).map(([type, seconds, index, confidence]) => {
    const row = document.createElement("tr");
    const name = row.insertCell();
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.setProperty("--dot", classes[type].color);
    name.append(dot, classes[type].label);
    name.title = `Уверенность модели: ${Math.round(confidence * 100)}%`;
    const button = document.createElement("button");
    button.className = "text-btn time-link";
    button.type = "button";
    button.textContent = timecode(seconds);
    button.setAttribute("aria-label", `Перейти к моменту ${timecode(seconds)}`);
    button.addEventListener("click", () => seek(seconds, index));
    row.insertCell().append(button);
    row.insertCell().textContent = defectSection(index);
    return row;
  });
  byId("defects").replaceChildren(...rows);
  byId("catalog-empty").hidden = Boolean(rows.length);
  byId("catalog-empty").textContent = state.result ? "Модель не показала обнаружений в этой выборке." : "Каталог будет заполнен после анализа видео.";
  filter.disabled = !state.result;
  byId("catalog-download").disabled = defects.length === 0;
  byId("catalog-pages").hidden = defects.length === 0;
  byId("catalog-page").max = pages;
  byId("catalog-page").value = state.catalogPage;
  byId("catalog-total").textContent = `из ${pages}`;
  byId("catalog-range").textContent = rows.length ? `Записи ${first + 1}-${first + rows.length} из ${defects.length}` : "";
  byId("catalog-prev").disabled = state.catalogPage === 1;
  byId("catalog-next").disabled = state.catalogPage === pages;
  byId("catalog-page").disabled = pages === 1;
  byId("catalog-go").disabled = pages === 1;
}

function drawVideoBoxes() {
  const overlay = byId("video-boxes");
  overlay.replaceChildren();
  const frames = state.result?.observations;
  if (!frames?.length || !video.videoWidth || !video.videoHeight || video.seeking) return;
  let low = 0, high = frames.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (frames[middle].time < video.currentTime) low = middle + 1;
    else high = middle;
  }
  const previous = frames[Math.max(0, low - 1)];
  const next = frames[low];
  const frame = Math.abs(previous.time - video.currentTime) < Math.abs(next.time - video.currentTime) ? previous : next;
  if (Math.abs(frame.time - video.currentTime) > .2) return;
  const scale = Math.min(overlay.clientWidth / video.videoWidth, overlay.clientHeight / video.videoHeight);
  const width = video.videoWidth * scale, height = video.videoHeight * scale;
  for (const { type, box: [left, top, right, bottom] } of frame.boxes) {
    const box = document.createElement("div");
    box.className = "video-box";
    box.style.setProperty("--box-color", classes[type].color);
    box.style.left = `${(overlay.clientWidth - width) / 2 + left * width}px`;
    box.style.top = `${(overlay.clientHeight - height) / 2 + top * height}px`;
    box.style.width = `${(right - left) * width}px`;
    box.style.height = `${(bottom - top) * height}px`;
    const label = document.createElement("span");
    label.textContent = classes[type].label;
    box.append(label);
    overlay.append(box);
  }
}

function render(filename = null) {
  const { segments, url, result } = state;
  const isGeographic = Boolean(segments.length);
  const score = result?.score;
  byId("mode").textContent = result ? "Результат анализа" : url ? "Предпросмотр обследования" : "Новое обследование";
  byId("subtitle").textContent = filename ?? "Оценка дорожного покрытия по видеозаписи.";
  byId("notice").textContent = result ? `Проверено кадров: ${result.frames}. ${result.defects.length
      ? "Индекс предварительный и зависит от обнаружений модели."
      : "Модель не нашла повреждений. Часть дефектов могла остаться незамеченной."}`
    : url ? "Видео открыто локально. Нажмите «Анализировать видео»." : "Откройте видео. Для отображения маршрута добавьте GPS-трек той же поездки.";
  byId("analyze").disabled = !url;
  byId("score").textContent = score ?? "-";
  let scoreNote = "Ожидает анализа";
  if (result) {
    if (!isGeographic) scoreNote = "По кадрам видео · GPS-трек не приложен";
    else if (result.routeScore.scoredSegments === segments.length) scoreNote = "С учётом длины участков";
    else scoreNote = `Оценено участков: ${result.routeScore.scoredSegments} из ${segments.length}`;
  }
  byId("score-note").textContent = scoreNote;
  byId("score-meter").hidden = score == null;
  byId("score-meter").value = score ?? 0;
  const worst = result?.routeScore.worst;
  byId("worst-segment").hidden = !worst;
  byId("worst-segment").textContent = worst ? `Худший участок · ${range(worst)} · ${worst.score}/100` : "";
  byId("distance").textContent = isGeographic ? number(segments.at(-1).to / 1000, 2) : "-";
  byId("distance-note").textContent = isGeographic ? `Участков по GPS: ${segments.length}` : "GPS-трек не приложен";
  byId("count").textContent = result?.defects.length ?? "-";
  byId("count-note").textContent = result ? "Отслеженные обнаружения" : "Ожидает анализа";
  byId("video-label").textContent = url ? "Локальный файл" : "";
  byId("video-hint").textContent = result ? "Нажмите на время в каталоге, чтобы перейти к этому моменту записи." : "";
  byId("video-empty").hidden = Boolean(url);
  video.hidden = !url;
  byId("video-controls").hidden = !url;
  if (url && video.getAttribute("src") !== url) video.src = url;
  filter.value = "";
  renderRoute();
  renderCatalog();
  drawVideoBoxes();
}

async function previewVideo(url) {
  const probe = document.createElement("video");
  probe.preload = "metadata";
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("Браузер не смог открыть видео за 15 секунд.")), 15000);
      probe.onloadedmetadata = () => { clearTimeout(timer); resolve(); };
      probe.onerror = () => { clearTimeout(timer); reject(new Error("Браузер не может открыть видео. Попробуйте MP4 с кодеком H.264.")); };
      probe.src = url;
    });
  } finally {
    probe.removeAttribute("src");
    probe.load();
  }
}

byId("upload-form").addEventListener("submit", async event => {
  event.preventDefault();
  const attempt = ++uploadAttempt;
  const file = byId("video-file").files[0];
  const track = byId("track-file").files[0];
  const message = byId("form-error");
  const load = byId("load");
  let candidate;
  message.hidden = true;
  load.disabled = true;
  try {
    if (!file?.size) throw new Error("Выберите непустой видеофайл.");
    const segments = track ? splitRoute(await readTrack(track)) : [];
    candidate = URL.createObjectURL(file);
    await previewVideo(candidate);
    if (!upload.open || uploadAttempt !== attempt) return;
    if (state.url) URL.revokeObjectURL(state.url);
    Object.assign(state, { segments, url: candidate, file, result: null, catalogPage: 1 });
    candidate = null;
    render(file.name);
    upload.close();
  } catch (error) {
    if (uploadAttempt === attempt && upload.open) {
      message.textContent = error.message;
      message.hidden = false;
    }
  } finally {
    if (candidate) URL.revokeObjectURL(candidate);
    if (uploadAttempt === attempt) load.disabled = false;
  }
});

for (const id of ["close-upload", "cancel-upload"]) byId(id).addEventListener("click", () => upload.close());
byId("open-upload").addEventListener("click", () => {
  uploadAttempt += 1;
  byId("upload-form").reset();
  byId("form-error").hidden = true;
  byId("load").disabled = false;
  upload.showModal();
});
byId("analyze").addEventListener("click", async () => {
  if (!state.file) return;
  const controls = ["analyze", "open-upload"].map(byId);
  controls.forEach(button => { button.disabled = true; });
  byId("notice").textContent = "Анализирую видео на этом компьютере…";
  try {
    const response = await fetch("/api/analyze", { method: "POST", body: state.file });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    const penalties = state.segments.map(() => []);
    const defects = data.defects.map(({ type, time, confidence }) => [
      type, time, state.segments.findIndex(segment => time >= segment.startTime && time < segment.endTime), confidence,
    ]);
    let segmentIndex = 0;
    const allPenalties = data.frames.map(({ time, boxes }) => {
      while (segmentIndex < state.segments.length && time >= state.segments[segmentIndex].endTime) segmentIndex++;
      const segment = state.segments[segmentIndex];
      const index = segment && time >= segment.startTime ? segmentIndex : -1;
      const sample = { time, penalty: framePenalty(boxes) };
      if (index >= 0) penalties[index].push(sample);
      return sample;
    });
    state.segments.forEach((segment, i) => {
      segment.score = penalties[i].length >= 3 ? scoreCoverage(penalties[i]) : null;
    });
    const routeScore = summarizeRouteScore(state.segments);
    state.result = {
      defects,
      routeScore,
      score: state.segments.length ? routeScore.score : scoreCoverage(allPenalties),
      frames: data.frames.length,
      observations: data.frames,
    };
    state.catalogPage = 1;
    render(state.file.name);
  } catch (error) {
    byId("notice").textContent = `Анализ не завершился. ${error.message}`;
  } finally {
    controls.forEach(button => { button.disabled = false; });
  }
});
mapToggle.addEventListener("click", () => map ? closeMap() : openMap());
canvas.addEventListener("click", event => {
  const closeToPoint = ([x, y], from, to) => {
    const dx = to[0] - from[0], dy = to[1] - from[1];
    const norm = dx * dx + dy * dy;
    const t = norm ? Math.max(0, Math.min(1, ((x - from[0]) * dx + (y - from[1]) * dy) / norm)) : 0;
    return Math.hypot(x - from[0] - t * dx, y - from[1] - t * dy);
  };
  let nearest = 12;
  let selected = -1;
  plotted.forEach((path, index) => {
    path.slice(1).forEach((point, edge) => {
      const distance = closeToPoint([event.offsetX, event.offsetY], path[edge], point);
      if (distance < nearest) {
        nearest = distance;
        selected = index;
      }
    });
  });
  if (selected !== -1) selectSection(selected);
});

for (const [type, { label }] of Object.entries(classes)) filter.add(new Option(label, type));
filter.addEventListener("change", () => {
  state.catalogPage = 1;
  renderCatalog();
});
byId("catalog-download").addEventListener("click", downloadCatalog);
for (const [id, delta] of [["catalog-prev", -1], ["catalog-next", 1]]) {
  byId(id).addEventListener("click", () => {
    state.catalogPage += delta;
    renderCatalog();
  });
}
byId("catalog-pages").addEventListener("submit", event => {
  event.preventDefault();
  state.catalogPage = byId("catalog-page").valueAsNumber;
  renderCatalog();
});
function updateVideoFullscreen() {
  const active = document.fullscreenElement === videoPlayer || videoPlayer.classList.contains("video-expanded");
  videoFullscreen.textContent = active ? "Выйти из полноэкранного режима" : "На весь экран";
  videoFullscreen.setAttribute("aria-pressed", String(active));
  requestAnimationFrame(drawVideoBoxes);
}
function updateVideoControls() {
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  videoPosition.max = duration;
  videoPosition.value = video.currentTime;
  byId("video-clock").textContent = `${timecode(video.currentTime)} / ${timecode(duration)}`;
  byId("video-play").textContent = video.paused ? "Воспроизвести" : "Пауза";
  byId("video-mute").textContent = video.muted ? "Включить звук" : "Отключить звук";
  byId("video-mute").setAttribute("aria-pressed", String(video.muted));
}
byId("video-play").addEventListener("click", () => {
  if (!video.paused) video.pause();
  else video.play().catch(() => {
    byId("video-hint").textContent = "Не удалось запустить воспроизведение.";
  });
});
byId("video-mute").addEventListener("click", () => { video.muted = !video.muted; });
videoPosition.addEventListener("input", () => { video.currentTime = videoPosition.valueAsNumber; });
for (const event of ["play", "pause", "ended", "volumechange", "timeupdate", "loadedmetadata", "durationchange"]) {
  video.addEventListener(event, updateVideoControls);
}
videoFullscreen.addEventListener("click", async () => {
  if (document.fullscreenElement === videoPlayer) {
    await document.exitFullscreen();
    return;
  }
  if (videoPlayer.classList.contains("video-expanded")) {
    videoPlayer.classList.remove("video-expanded");
  } else {
    try {
      if (document.fullscreenEnabled) {
        await videoPlayer.requestFullscreen();
        return;
      }
    } catch {
      // Some browser windows disallow native fullscreen.
    }
    videoPlayer.classList.add("video-expanded");
  }
  updateVideoFullscreen();
});
document.addEventListener("fullscreenchange", updateVideoFullscreen);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && videoPlayer.classList.contains("video-expanded")) {
    videoPlayer.classList.remove("video-expanded");
    updateVideoFullscreen();
    videoFullscreen.focus();
  }
});
for (const event of ["seeking", "seeked", "timeupdate", "loadedmetadata"]) video.addEventListener(event, drawVideoBoxes);
new ResizeObserver(drawVideoBoxes).observe(byId("video-boxes"));
new ResizeObserver(() => map ? map.invalidateSize() : drawRoute()).observe(byId("map"));
render();
