function trackTime(raw) {
  const value = raw.trim();
  if (/^\d+(?:\.\d+)?$/.test(value)) return { seconds: Number(value), absolute: false };
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/i.test(value)) {
    throw new Error("Укажите время в секундах или в формате ISO 8601 с часовым поясом.");
  }
  return { seconds: Date.parse(value) / 1000, absolute: true };
}

function trackPoint(lat, lon, time) {
  if (!lat?.trim() || !lon?.trim() || !time?.trim()) {
    throw new Error("У каждой точки должны быть время, широта и долгота.");
  }
  const coordinate = [Number(lat), Number(lon)];
  const parsed = trackTime(time);
  if (!coordinate.every(Number.isFinite) || Math.abs(coordinate[0]) > 90 || Math.abs(coordinate[1]) > 180) {
    throw new Error("GPS-трек содержит некорректные координаты.");
  }
  if (!Number.isFinite(parsed.seconds)) throw new Error("GPS-трек содержит неверную дату.");
  return { coordinate, ...parsed };
}

function readGpx(text) {
  const doc = new DOMParser().parseFromString(text, "application/xml");
  if (doc.querySelector("parsererror") || doc.documentElement.localName !== "gpx") {
    throw new Error("Не удалось прочитать GPX.");
  }
  const segments = [...doc.getElementsByTagNameNS("*", "trkseg")];
  if (segments.length !== 1) throw new Error("Для просмотра выберите GPX с одним непрерывным треком.");
  return [...segments[0].getElementsByTagNameNS("*", "trkpt")].map(point =>
    trackPoint(point.getAttribute("lat"), point.getAttribute("lon"),
      point.getElementsByTagNameNS("*", "time")[0]?.textContent));
}

function readCsv(text) {
  const [header = "", ...lines] = text.trim().split(/\r?\n/);
  const separator = header.includes(";") ? ";" : ",";
  const columns = line => line.split(separator).map(cell => cell.trim().replace(/^"([^"]*)"$/, "$1"));
  const keys = columns(header.toLowerCase());
  const indexes = ["time", "lat", "lon"].map(key => keys.indexOf(key));
  if (indexes.includes(-1)) throw new Error("Добавьте в заголовок CSV колонки time, lat и lon.");
  return lines.filter(line => line.trim()).map(line => {
    const cells = columns(line);
    const [time, lat, lon] = indexes.map(index => cells[index]);
    return trackPoint(lat, lon, time);
  });
}

export async function readTrack(file) {
  const extension = file.name.split(".").at(-1).toLowerCase();
  if (!["gpx", "csv"].includes(extension)) throw new Error("Выберите файл GPX или CSV.");
  if (file.size > 10 * 1024 * 1024) throw new Error("Откройте GPS-трек размером до 10 МБ.");
  const text = await file.text();
  const points = extension === "gpx" ? readGpx(text) : readCsv(text);
  if (points.length < 2) throw new Error("Добавьте в GPS-трек хотя бы две точки.");
  const first = points[0];
  for (const [index, point] of points.entries()) {
    if (point.absolute !== first.absolute || (index && point.seconds <= points[index - 1].seconds)) {
      throw new Error("Используйте один формат времени и расположите точки в порядке возрастания времени.");
    }
  }
  return points.map(point => ({ ...point, seconds: point.seconds - (first.absolute ? first.seconds : 0) }));
}

function longitudeDelta(from, to) {
  return ((to - from + 540) % 360) - 180;
}

export function normalizeLongitudes(points) {
  const adjusted = [points[0]];
  for (const [lat, lon] of points.slice(1)) {
    const previousLon = adjusted.at(-1)[1];
    adjusted.push([lat, previousLon + longitudeDelta(previousLon % 360, lon)]);
  }
  return adjusted;
}

function meters(from, to) {
  const radians = Math.PI / 180;
  const latitudeTerm = Math.sin((to[0] - from[0]) * radians / 2) ** 2;
  const longitudeTerm = Math.sin((to[1] - from[1]) * radians / 2) ** 2;
  const term = latitudeTerm + longitudeTerm * Math.cos(from[0] * radians) * Math.cos(to[0] * radians);
  return 12742000 * Math.asin(Math.sqrt(Math.min(1, term)));
}

export function splitRoute(track, interval = 100) {
  const points = normalizeLongitudes(track.map(point => point.coordinate));
  const pieces = [];
  let total = 0;
  let start = 0;
  let startTime = track[0].seconds;
  let geometry = [points[0]];
  for (let index = 1; index < points.length; index += 1) {
    const from = points[index - 1];
    const to = points[index];
    const length = meters(from, to);
    if (!length) continue;
    const end = total + length;
    while (start + interval <= end) {
      if (pieces.length >= 10000) throw new Error("Трек длиннее 1000 км. Разделите его на несколько файлов.");
      const ratio = (start + interval - total) / length;
      const edge = from.map((value, axis) => value + ratio * (to[axis] - value));
      const endTime = track[index - 1].seconds + ratio * (track[index].seconds - track[index - 1].seconds);
      geometry.push(edge);
      pieces.push({ from: start, to: start + interval, geometry, score: null, startTime, endTime });
      startTime = endTime;
      start += interval;
      geometry = [edge];
    }
    if (end > start) geometry.push(to);
    total = end;
  }
  if (total - start > 1e-6) {
    if (pieces.length >= 10000) throw new Error("Трек длиннее 1000 км. Разделите его на несколько файлов.");
    pieces.push({ from: start, to: total, geometry, score: null, startTime, endTime: track.at(-1).seconds });
  }
  if (!pieces.length) throw new Error("В GPS-треке нет движения.");
  return pieces;
}
