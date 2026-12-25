// Runs the camera, draws the boxes and sends a report to the page. Video never leaves this browser.
const $ = id => document.getElementById(id);
const video = $("video"), view = $("view"), pen = view.getContext("2d");
const small = document.createElement("canvas"), smallPen = small.getContext("2d", { willReadFrequently: true });
const square = document.createElement("canvas"); square.width = square.height = 640;
const squarePen = square.getContext("2d", { willReadFrequently: true });
const COLOURS = { good: "#1e8e4e", warn: "#c77700", bad: "#c0392b", none: "#8a8f98" };
const CARD_MEMORY = 3; // seconds a student stays recognised when the card is hidden

let mode = "class", running = false, session = 0, mirrored = false, stream = null, fileUrl = null;
let colour = Engine.LIGHT_BLUE, students = [], count = 0, rows = [], alerts = [], startTime = 0, lastRow = 0, lastTime = -1;
let faces = [], mesh = null, worker = null, workerReady = false, workerBusy = false, workerAsked = 0, objects = [], objectsAt = -9;

let roster = [], seated = new Set();

const tell = (type, extra = {}) => parent.postMessage({ isStreamlitMessage: true, type: "streamlit:" + type, ...extra }, "*");
const resize = () => tell("setFrameHeight", { height: Math.ceil(document.body.getBoundingClientRect().height) + 8 });
const say = text => { $("status").textContent = text; resize(); };

function setMode(next) {
  mode = next;
  $("class").setAttribute("aria-pressed", mode === "class");
  $("exam").setAttribute("aria-pressed", mode === "exam");
}

// ---------- Student list ----------
const label = r => r.name ? `${r.id} ${r.name}` : r.id;
const named = s => s.person ? label(s.person) : `Student ${s.number}`;

function setRoster(list) {
  if (JSON.stringify(list) === JSON.stringify(roster)) return;
  roster = list; seated = new Set(); students.forEach(s => { s.person = null; });
  fillDesk();
}

// People still to check in come first. A student who left the picture can be checked in again.
function fillDesk() {
  $("desk").hidden = !(roster.length && running);
  const inView = new Set(students.filter(s => s.person && lastTime - s.seen < 3).map(s => s.person.id));
  const waiting = roster.filter(r => !seated.has(r.id)), back = roster.filter(r => seated.has(r.id) && !inView.has(r.id));
  const key = JSON.stringify([waiting, back]);
  if (key !== fillDesk.key) {
    fillDesk.key = key;
    const chosen = $("who").value;
    $("who").replaceChildren(...waiting.map(r => new Option(label(r), r.id)), ...back.map(r => new Option(label(r) + " (again)", r.id)));
    if ([...$("who").options].some(o => o.value === chosen)) $("who").value = chosen;
    $("progress").textContent = `${seated.size} of ${roster.length} checked in`;
  }
  resize();
}

const waitingNow = () => students.filter(s => s.number !== null && !s.person && lastTime - s.seen < 0.5 && lastTime - s.lastCard < CARD_MEMORY);

function checkIn(clicked) {
  const person = roster.find(r => r.id === $("who").value);
  const free = clicked ? [clicked] : waitingNow();
  if (!person) return;
  if (free.length !== 1) {
    notice(free.length ? "Several new students are in view. Click the face of the student selected in the list." : "Ask the student to face the camera with their ID card showing.");
    return;
  }
  students.forEach(s => { if (s.person?.id === person.id) s.person = null; });
  free[0].person = person; seated.add(person.id);
  notice(`${label(person)} is checked in.`);
  fillDesk();
}

let noticeUntil = 0;
const notice = text => { noticeUntil = performance.now() + 4000; say(text); };

async function loadMesh() {
  if (mesh) return;
  const loading = new FaceMesh({ locateFile: name => "lib/" + name });
  loading.setOptions({ maxNumFaces: 6, refineLandmarks: true, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  loading.onResults(r => { faces = r.multiFaceLandmarks || []; });
  await loading.initialize();
  mesh = loading;
}

function loadWorker() {
  if (worker) return;
  worker = new Worker("objects-worker.js");
  worker.onmessage = ({ data }) => {
    if (data.ready) { workerReady = true; return; }
    workerBusy = false;
    if (data.error) { workerReady = false; $("status").textContent = "Phone detection could not load. Everything else still works."; return; }
    objects = data.found; objectsAt = workerAsked;
  };
  worker.onerror = () => { workerReady = false; };
}

function cameraMessage(error) {
  if (error.name === "NotAllowedError") return "Camera access is blocked. Click the icon to the left of the web address, allow the camera, then try again.";
  if (error.name === "NotFoundError") return "No camera was found. You can use a video file instead.";
  if (error.name === "NotReadableError") return "Another app is using the camera. Close it, then try again.";
  return "The camera could not start: " + error.message;
}

async function begin(file) {
  const mine = ++session;
  $("start").disabled = true; $("pick").hidden = true; $("class").disabled = $("exam").disabled = true;
  say("Loading the face model. The first time can take up to a minute.");
  try {
    if (file) {
      mirrored = false; fileUrl = URL.createObjectURL(file); video.srcObject = null; video.src = fileUrl;
    } else {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
      mirrored = true; video.srcObject = stream;
    }
    await loadMesh();
    if (mode === "exam") loadWorker();
    await video.play();
  } catch (error) {
    release(); showIdle();
    say(file ? "This video could not be opened. Try an MP4 file." : cameraMessage(error));
    return;
  }
  students = []; count = 0; rows = []; alerts = []; objects = []; lastRow = 0; lastTime = -1; startTime = performance.now() / 1000;
  $("alerts").replaceChildren(); $("hint").hidden = true; $("start").hidden = true; $("stop").hidden = false;
  view.width = video.videoWidth; view.height = video.videoHeight; view.style.cursor = "crosshair";
  running = true; video.onended = finish; seated = new Set(); fillDesk.key = ""; fillDesk();
  say("");
  tell("setComponentValue", { dataType: "json", value: null }); // clears the last report
  loop(mine);
}

async function loop(mine) {
  if (!running || mine !== session) return;
  if (video.readyState >= 2 && !document.hidden) {
    try { await mesh.send({ image: video }); } catch (error) { console.error(error); }
    if (!running || mine !== session) return;
    draw(video.srcObject ? performance.now() / 1000 - startTime : video.currentTime);
  }
  requestAnimationFrame(() => loop(mine));
}

function askWorker(now) {
  if (mode !== "exam" || !workerReady || workerBusy) return;
  const scale = 640 / Math.max(video.videoWidth, video.videoHeight);
  squarePen.fillStyle = "#727272"; squarePen.fillRect(0, 0, 640, 640);
  squarePen.drawImage(video, 0, 0, video.videoWidth * scale, video.videoHeight * scale);
  const { data } = squarePen.getImageData(0, 0, 640, 640);
  workerBusy = true; workerAsked = now;
  worker.postMessage({ pixels: data, scale }, [data.buffer]);
}

// Search the chest area below a face for a card.
function lookForCard(m) {
  const [x1, y1, x2, y2] = m.box, w = x2 - x1, h = y2 - y1, middle = (x1 + x2) / 2;
  const left = Math.max(0, middle - 1.3 * w), right = Math.min(video.videoWidth, middle + 1.3 * w);
  const bottom = Math.min(video.videoHeight, y2 + 3 * h), scale = 40 / w; // 40 pixels for one face width
  small.width = Math.max(1, Math.round((right - left) * scale)); small.height = Math.max(1, Math.round((bottom - y2) * scale));
  if (bottom - y2 < 0.15 * h || small.width < 8 || small.height < 6) return null;
  smallPen.drawImage(video, left, y2, right - left, bottom - y2, 0, 0, small.width, small.height);
  const card = Engine.findCard(smallPen.getImageData(0, 0, small.width, small.height).data, small.width, small.height, 40, colour);
  return card && [left + card.x / scale, y2 + card.y / scale, card.w / scale, card.h / scale];
}

function near(object, m) {
  const [x1, y1, x2, y2] = m.box, w = x2 - x1, h = y2 - y1;
  return object.x > x1 - 1.5 * w && object.x < x2 + 1.5 * w && object.y > y1 - 0.3 * h && object.y < y2 + 4 * h;
}

function draw(now) {
  if (now === lastTime) return;
  lastTime = now;
  const W = view.width, H = view.height, size = Math.max(14, W / 48);
  pen.save();
  if (mirrored) { pen.translate(W, 0); pen.scale(-1, 1); }
  pen.drawImage(video, 0, 0, W, H);
  pen.restore();
  askWorker(now);
  const fresh = now - objectsAt < 4 ? objects : [];
  const flip = (x, w) => mirrored ? W - x - w : x;
  const box = (x, y, w, h, stroke, lines, dashed) => {
    x = flip(x, w);
    pen.strokeStyle = stroke; pen.lineWidth = Math.max(2, W / 350); pen.setLineDash(dashed ? [8, 6] : []);
    pen.strokeRect(x, y, w, h); pen.setLineDash([]);
    pen.font = `600 ${size}px system-ui, sans-serif`;
    const wide = Math.max(...lines.map(t => pen.measureText(t).width)) + 12, tall = lines.length * size * 1.3 + 6;
    const tx = Math.max(0, Math.min(W - wide, x)), ty = y - tall < 0 ? Math.min(H - tall, y + h) : y - tall;
    pen.fillStyle = stroke; pen.fillRect(tx, ty, wide, tall);
    pen.fillStyle = "#fff"; pen.textBaseline = "top";
    lines.forEach((t, i) => pen.fillText(t, tx + 6, ty + 4 + i * size * 1.3));
  };

  const taken = new Set(), shown = [];
  let ignored = 0, waiting = 0;
  const measured = faces.map(f => Engine.measure(f, W, H)).sort((a, b) => a.box[0] - b.box[0]);
  for (const m of measured) {
    const s = Engine.matchStudent(students, m, now, taken), [x1, y1, x2, y2] = m.box;
    s.box = m.box;
    if (s.checked === undefined || now - s.checked > 0.25) {
      s.checked = now; s.card = lookForCard(m);
      // Two sightings in a row are needed, so one flash of blue does not count.
      s.sightings = s.card ? (s.sightings || 0) + 1 : 0;
      if (s.sightings >= 2) s.lastCard = now;
    }
    if (now - s.lastCard > CARD_MEMORY) {
      ignored++;
      box(x1, y1, x2 - x1, y2 - y1, COLOURS.none, ["No ID card"], true);
      continue;
    }
    if (s.number === null) s.number = ++count;
    if (roster.length && !s.person) {
      waiting++;
      box(x1, y1, x2 - x1, y2 - y1, COLOURS.warn, ["Not checked in"], true);
      continue;
    }
    const mine = fresh.filter(o => near(o, m));
    s.update(m, now, mode, { phone: mine.some(o => o.label === "phone"), book: mine.some(o => o.label === "book") });
    shown.push(s);
    const score = Math.round(s.score);
    const tone = mode === "exam" ? (score >= 38 ? "bad" : s.behaviour === "Normal" ? "good" : "warn")
      : (score < 40 ? "bad" : s.behaviour === "Focused" ? "good" : "warn");
    box(x1, y1, x2 - x1, y2 - y1, COLOURS[tone], [`${named(s)}: ${mode === "exam" ? "Risk" : "Focus"} ${score}%`, s.behaviour]);
    if (s.card) { pen.strokeStyle = "#257de0"; pen.lineWidth = 2; pen.strokeRect(flip(s.card[0], s.card[2]), s.card[1], s.card[2], s.card[3]); }
    if (s.alerting >= 2 && now - (s.lastAlert ?? -99) > 10) { s.lastAlert = now; addAlert(now, s, score); }
  }
  for (const o of fresh) box(o.x - o.w / 2, o.y - o.h / 2, o.w, o.h, COLOURS.bad, [o.label === "phone" ? "Phone" : "Book"]);
  students = students.filter(s => s.number !== null || now - s.seen < 3);

  if (now - lastRow >= 1) {
    lastRow = now;
    for (const s of shown) rows.push({ time: Math.round(now), student: named(s), score: Math.round(s.score), behaviour: s.behaviour });
    fillDesk();
    const parts = [`Recognised: ${shown.length}`, `Without a card: ${ignored}`];
    if (roster.length) parts.push(`Waiting to check in: ${waiting}`);
    if (mode === "exam") parts.push(workerReady ? "Phone detection on" : "Loading phone detection...");
    if (performance.now() > noticeUntil) $("status").textContent = parts.join("  |  ");
  }
}

function addAlert(now, s, risk) {
  alerts.push({ time: Math.round(now), student: named(s), risk, reason: s.behaviour });
  const item = document.createElement("li");
  item.textContent = `${Math.round(now)} s: ${named(s)}, ${s.behaviour}. Please check.`;
  $("alerts").prepend(item);
  resize();
}

function release() {
  running = false; session++;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; video.onended = null; video.pause(); video.srcObject = null; video.removeAttribute("src");
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = null; $("file").value = "";
}

function showIdle() {
  $("start").disabled = $("class").disabled = $("exam").disabled = false;
  $("start").hidden = $("pick").hidden = false; $("stop").hidden = $("desk").hidden = true; view.style.cursor = "";
}

function finish() {
  if (!running) return;
  release(); showIdle();
  pen.clearRect(0, 0, view.width, view.height); $("hint").hidden = false;
  say(rows.length ? "Stopped. The report is below." : "Stopped. No student with a light blue ID card was seen.");
  tell("setComponentValue", { dataType: "json", value: { mode, rows, alerts, absent: roster.filter(r => !seated.has(r.id)).map(label), id: Date.now() } });
}

$("class").onclick = () => setMode("class");
$("exam").onclick = () => setMode("exam");
$("start").onclick = () => begin(null);
$("file").onchange = e => e.target.files[0] && begin(e.target.files[0]);
$("stop").onclick = finish;
$("checkin").onclick = () => checkIn();
$("reset").onclick = () => { colour = Engine.LIGHT_BLUE; $("reset").hidden = true; say("Looking for light blue cards."); };

// Click a card in the picture to use its exact shade.
view.onclick = e => {
  if (!running) return;
  const area = view.getBoundingClientRect();
  let x = (e.clientX - area.left) / area.width * view.width;
  const y = (e.clientY - area.top) / area.height * view.height;
  if (mirrored) x = view.width - x;
  // With a student list, clicking a waiting face checks that student in.
  const face = roster.length && waitingNow().find(s => x > s.box[0] && x < s.box[2] && y > s.box[1] && y < s.box[3]);
  if (face) { checkIn(face); return; }
  small.width = small.height = 5;
  smallPen.drawImage(video, x - 5, y - 5, 10, 10, 0, 0, 5, 5);
  const d = smallPen.getImageData(0, 0, 5, 5).data, sum = [0, 0, 0];
  for (let i = 0; i < d.length; i++) if (i % 4 < 3) sum[i % 4] += d[i] / 25;
  colour = Engine.colourFrom(...sum);
  $("reset").hidden = false; notice("Now looking for cards in the colour you clicked.");
};

window.addEventListener("message", e => { if (e.source === parent && e.data.type === "streamlit:render") { setRoster(e.data.args.roster || []); resize(); } });
window.addEventListener("resize", resize);
new ResizeObserver(resize).observe(document.body);
tell("componentReady", { apiVersion: 1 });
resize();
