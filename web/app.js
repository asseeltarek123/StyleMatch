"use strict";
/* The web interface of StyleMatch (Member 7). Plain JavaScript, no libraries.

   The flow: choose a photo -> draw a box around the garment -> Search -> cards.

   The one thing to be careful with is coordinates. The box is always stored in pixels of the
   PHOTO AFTER ROTATION, because the API expects that. Only drawBox() and photoPoint() convert
   between photo pixels and the smaller picture on the screen. */

// Empty: the API serves this page itself, on any port. checkServer() changes it if another local server does.
let API = "";
const MAX_BYTES = 10 * 1024 * 1024;
const TYPES = ["image/jpeg", "image/png", "image/webp"];
const MIN_BOX = 8;          // the API refuses smaller boxes (pixels of the photo)
const CANVAS_SIDE = 1200;   // the preview is never drawn larger than this

const $ = id => document.getElementById(id);
const stage = $("stage"), canvas = $("photo"), boxElement = $("box");

let file = null;            // the chosen file, sent to the API unchanged
let picture = null;         // the same photo as an <img>, for drawing
let rotation = 0;           // 0, 90, 180 or 270 degrees clockwise
let box = null;             // {x1, y1, x2, y2} in photo pixels after rotation, or null
let boxIsAutomatic = false; // true when the server chose the box and the user has not changed it
let answers = {};           // method -> answer for exactly this photo, rotation and box
let compared = null;        // the result in the open window, its box and its search number
let searchNumber = 0;       // to ignore an answer that arrives after the photo or box was changed

/* ---------- photo ---------- */

/** Width and height of the photo after rotation. The browser has already applied the EXIF orientation. */
function photoSize() {
  const { naturalWidth: w, naturalHeight: h } = picture;
  return rotation % 180 ? { width: h, height: w } : { width: w, height: h };
}

function choosePhoto(chosen) {
  if (!chosen) return;
  if (!TYPES.includes(chosen.type)) return showError("Please choose a JPEG, PNG or WebP photo. iPhone HEIC photos must be converted first.");
  if (chosen.size > MAX_BYTES) return showError("This photo is larger than 10 MB. Please choose a smaller one.");

  const image = new Image();
  image.onload = () => {
    if (picture) URL.revokeObjectURL(picture.src);
    [file, picture, rotation, box] = [chosen, image, 0, null];
    $("drop").hidden = true;
    $("editor").hidden = false;
    photoChanged();
    drawPhoto();
  };
  image.onerror = () => { URL.revokeObjectURL(image.src); showError("This photo cannot be opened. The file may be damaged."); };
  image.src = URL.createObjectURL(chosen);
}

function drawPhoto() {
  const { width, height } = photoSize();
  const scale = Math.min(1, CANVAS_SIDE / Math.max(width, height));
  // A small photo gets a larger canvas, otherwise it would be tiny on the screen.
  const zoom = Math.max(scale, Math.min(2, 420 / Math.max(width, height)));
  canvas.width = Math.round(width * zoom);
  canvas.height = Math.round(height * zoom);
  const pen = canvas.getContext("2d");
  pen.translate(canvas.width / 2, canvas.height / 2);
  pen.rotate(rotation * Math.PI / 180);
  const w = picture.naturalWidth * zoom, h = picture.naturalHeight * zoom;
  pen.drawImage(picture, -w / 2, -h / 2, w, h);
  drawBox();
}

/** The photo, its rotation or the box is different now: old answers no longer belong to it. */
function photoChanged() {
  answers = {};
  searchNumber++;
  setBusy(false);
  showError("");
  $("results").replaceChildren();
  $("summary").textContent = "The most similar items will appear here.";
}

/* ---------- garment box ---------- */

/** Mouse or finger position in photo pixels, kept inside the photo. */
function photoPoint(event) {
  const shown = canvas.getBoundingClientRect(), { width, height } = photoSize();
  return {
    x: clamp((event.clientX - shown.left) * width / shown.width, 0, width),
    y: clamp((event.clientY - shown.top) * height / shown.height, 0, height),
  };
}

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

function drawBox() {
  boxElement.hidden = !box;
  $("toggle-box").textContent = box ? "Remove box" : "Add a box";
  $("hint").textContent = !box ? "Drag a box around the garment you are looking for."
    : boxIsAutomatic ? "Is this the garment? If not, move the box and search again."
    : "Adjust the box with its corners.";
  if (!box) return;
  const { width, height } = photoSize();   // percentages, so the box follows when the window changes
  boxElement.style.left = 100 * box.x1 / width + "%";
  boxElement.style.top = 100 * box.y1 / height + "%";
  boxElement.style.width = 100 * (box.x2 - box.x1) / width + "%";
  boxElement.style.height = 100 * (box.y2 - box.y1) / height + "%";
}

function setBox(newBox) {
  box = newBox;
  boxIsAutomatic = false;
  if (Object.keys(answers).length || $("answer").classList.contains("busy")) photoChanged();
  drawBox();
}

/** Move the box without changing its size. */
function moved(start, dx, dy) {
  const { width, height } = photoSize();
  dx = clamp(dx, -start.x1, width - start.x2);
  dy = clamp(dy, -start.y1, height - start.y2);
  return { x1: start.x1 + dx, y1: start.y1 + dy, x2: start.x2 + dx, y2: start.y2 + dy };
}

/** The box between two opposite corners. */
const between = (a, b) => ({ x1: Math.min(a.x, b.x), y1: Math.min(a.y, b.y), x2: Math.max(a.x, b.x), y2: Math.max(a.y, b.y) });

// One handler for three actions: draw a new box, move it, or pull a corner.
stage.addEventListener("pointerdown", event => {
  if (event.button !== 0 || !picture) return;
  event.preventDefault();
  const start = photoPoint(event), before = box, wasAutomatic = boxIsAutomatic;
  const corner = event.target.dataset.corner;
  const moving = event.target === boxElement;
  // When a corner is pulled, the opposite corner stays where it is.
  const fixed = corner ? { x: corner.includes("w") ? box.x2 : box.x1, y: corner.includes("n") ? box.y2 : box.y1 } : start;
  let changed = false;
  if (moving || corner) boxElement.focus({ preventScroll: true });
  stage.setPointerCapture(event.pointerId);

  const move = e => {
    const now = photoPoint(e);
    if (!changed && Math.hypot(e.clientX - event.clientX, e.clientY - event.clientY) < 4) return;  // a click is not a drag
    changed = true;
    setBox(moving ? moved(before, now.x - start.x, now.y - start.y) : between(fixed, now));
  };
  const end = () => {
    stage.removeEventListener("pointermove", move);
    stage.removeEventListener("pointerup", end);
    stage.removeEventListener("pointercancel", end);
    if (changed && (box.x2 - box.x1 < MIN_BOX || box.y2 - box.y1 < MIN_BOX)) {  // too small: undo
      box = before;
      boxIsAutomatic = wasAutomatic;
      drawBox();
    }
  };
  stage.addEventListener("pointermove", move);
  stage.addEventListener("pointerup", end);
  stage.addEventListener("pointercancel", end);
});

boxElement.addEventListener("keydown", event => {
  if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    setBox(null);
    return $("toggle-box").focus();
  }
  const { width, height } = photoSize(), step = Math.max(width, height) / 100;
  const [dx, dy] = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key] || [];
  if (dx === undefined) return;
  event.preventDefault();
  setBox(!event.shiftKey ? moved(box, dx, dy) : {
    ...box,
    x2: clamp(box.x2 + dx, Math.min(width, box.x1 + MIN_BOX), width),
    y2: clamp(box.y2 + dy, Math.min(height, box.y1 + MIN_BOX), height),
  });
});

$("toggle-box").addEventListener("click", () => {
  if (box) return setBox(null);
  const { width, height } = photoSize();
  setBox({ x1: width * .25, y1: height * .15, x2: width * .75, y2: height * .85 });
  boxElement.focus();
});

$("rotate").addEventListener("click", () => {
  rotation = (rotation + 90) % 360;
  box = null;   // the old box belongs to the old orientation
  photoChanged();
  drawPhoto();
});

/* ---------- search ---------- */

const chosenMethod = () => document.querySelector("[name=method]:checked").value;

async function search() {
  const method = chosenMethod(), number = ++searchNumber;
  const form = new FormData();
  form.append("file", file);
  form.append("rotate", rotation);
  form.append("method", method);
  form.append("k", 12);
  // An automatic box is not sent back: then both methods get the same automatic crop.
  if (box && !boxIsAutomatic) for (const side in box) form.append(side, box[side]);

  showError("");
  setBusy(true);
  try {
    const response = await fetch(API + "/search", { method: "POST", body: form });
    const answer = await response.json().catch(() => ({}));
    if (number !== searchNumber) return;    // the user has changed something in the meantime
    if (!response.ok) throw new Error(answer.detail || "The search failed. Please try again.");
    answers[method] = answer;
    showAnswer(answer);
  } catch (error) {
    if (number !== searchNumber) return;
    $("results").replaceChildren();
    $("summary").textContent = "No results.";
    showError(error instanceof TypeError ? "The server does not answer. Is it still running?" : error.message);
  }
  setBusy(false);
}

function setBusy(busy) {
  $("answer").classList.toggle("busy", busy);
  $("search").disabled = busy;
  $("search").textContent = busy ? "Searching…" : "Search";
  if (busy) $("summary").textContent = "Searching the catalogue…";
}

function showError(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
}

/* ---------- results ---------- */

/** Create an element. Text is set with textContent, never as HTML. */
function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

const readable = category => category.replaceAll("_", " ");

const ROUTES = {
  "manual box": "Searched inside your box.",
  "plain background": "Searched the middle of the photo.",
  "person": "Found a person and searched there.",
  "no person": "Searched the middle of the photo.",
};

function showAnswer(answer) {
  if (answer.crop === "automatic") {
    box = answer.box;
    boxIsAutomatic = true;
    drawBox();
  }
  $("summary").textContent = `${ROUTES[answer.route] || ""} It looks like: ${readable(answer.garment_type)} (a guess). `
    + `${answer.method === "resnet" ? "ResNet" : "Classical"} search, ${answer.search_seconds.toFixed(2)} s.`;

  $("results").replaceChildren(...answer.results.map(result => {
    const card = make("button", "", "card"), photo = make("img"), text = make("div");
    card.type = "button";
    photo.src = API + result.photo_url;
    photo.alt = `Result ${result.rank}: ${readable(result.category)}`;
    text.append(make("b", `${result.rank}. ${readable(result.category)}`), make("small", result.item_id));
    // Only strong and medium are worth showing: most correct results have no matched points at all.
    if (["strong", "medium"].includes(result.match_strength))
      text.append(make("small", `${result.match_strength === "strong" ? "Strong" : "Medium"} visual match`, "match"));
    card.append(photo, text);
    card.addEventListener("click", () => compare(result, answer.box));
    const item = make("li");
    item.append(card);
    return item;
  }));
}

/** Show the searched garment next to one result. */
function compare(result, used) {
  compared = { result, used, number: searchNumber };
  hideLines();
  const scale = canvas.width / photoSize().width, target = $("compare-query");
  const [x, y, w, h] = [used.x1, used.y1, used.x2 - used.x1, used.y2 - used.y1].map(v => v * scale);
  target.width = Math.max(1, Math.round(w));
  target.height = Math.max(1, Math.round(h));
  target.getContext("2d").drawImage(canvas, x, y, w, h, 0, 0, target.width, target.height);
  $("compare-title").textContent = `Result ${result.rank}: ${readable(result.category)}`;
  $("compare-photo").src = API + result.photo_url;
  $("compare-photo").alt = readable(result.category);
  $("compare-caption").textContent = `${result.item_id}, score ${result.score.toFixed(2)}`
    + (result.inliers ? `, ${result.inliers} matched points` : "");
  $("compare").showModal();
}

/* ---------- matching points (SURF, Member 7) ---------- */

function hideLines() {
  $("lines").hidden = true;
  $("pair").hidden = false;
  $("lines-note").textContent = "";
  $("show-lines").disabled = false;
  $("show-lines").textContent = "Show matching points";
}

/** Ask the server which points SURF matches between both garments, and draw them. The ranking does not change. */
async function showLines() {
  if (!$("lines").hidden) return hideLines();
  const mine = compared;
  const outdated = () => mine !== compared || mine.number !== searchNumber || !$("compare").open;
  if (outdated()) return $("compare").close();   // another photo was dropped on the page
  const form = new FormData();
  form.append("file", file);
  form.append("rotate", rotation);
  form.append("photo", mine.result.photo_url);
  for (const side in mine.used) form.append(side, mine.used[side]);

  $("show-lines").disabled = true;
  $("lines-note").textContent = "Looking for matching points…";
  try {
    const response = await fetch(API + "/matches", { method: "POST", body: form });
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.detail || "The matching failed. Please try again.");
    await $("compare-photo").decode();
    if (outdated()) return;
    drawLines(answer);
    $("pair").hidden = true;
    $("lines").hidden = false;
    $("show-lines").textContent = "Hide matching points";
    $("lines-note").textContent = `SURF matched ${answer.matches} points. `
      + (answer.inliers ? `${answer.inliers} of them agree on one rotation, size and position (green). `
                        : "They do not agree on one rotation, size and position. ")
      + (answer.matches > answer.lines.length ? `The picture shows ${answer.lines.length}, chosen at random. ` : "")
      + "Another garment can also have green lines. The order of the results does not depend on them.";
    $("lines").setAttribute("aria-label", `Your garment and the result, joined by lines. ${answer.inliers} of ${answer.matches} matches agree.`);
  } catch (error) {
    if (outdated()) return;
    $("lines-note").textContent = error instanceof TypeError ? "The server does not answer. Is it still running?" : error.message;
  }
  $("show-lines").disabled = false;
}

/** Both garments side by side at the same height, with one line for each match. */
function drawLines({ query_crop: a, photo_crop: b, lines }) {
  const height = 600, gap = 30, target = $("lines"), pen = target.getContext("2d");
  const scaleA = height / (a.y2 - a.y1), scaleB = height / (b.y2 - b.y1);
  const widthA = (a.x2 - a.x1) * scaleA, widthB = (b.x2 - b.x1) * scaleB;
  target.width = Math.round(widthA + gap + widthB);
  target.height = height;
  const preview = canvas.width / photoSize().width;   // the preview can be smaller than the photo
  pen.drawImage(canvas, a.x1 * preview, a.y1 * preview, (a.x2 - a.x1) * preview, (a.y2 - a.y1) * preview, 0, 0, widthA, height);
  pen.drawImage($("compare-photo"), b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1, widthA + gap, 0, widthB, height);
  // Grey lines first, so that the green ones lie on top.
  for (const [xa, ya, xb, yb, good] of [...lines].sort((p, q) => p[4] - q[4])) {
    pen.strokeStyle = good ? "#1d9a4b" : "#9aa3ab";
    pen.lineWidth = good ? 2.5 : 1.2;
    pen.beginPath();
    pen.moveTo((xa - a.x1) * scaleA, (ya - a.y1) * scaleA);
    pen.lineTo(widthA + gap + (xb - b.x1) * scaleB, (yb - b.y1) * scaleB);
    pen.stroke();
  }
}

/* ---------- start ---------- */

$("search").addEventListener("click", search);
$("show-lines").addEventListener("click", showLines);
$("change").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", event => { choosePhoto(event.target.files[0]); event.target.value = ""; });

// Switching the method after a search shows the other answer for the same photo and the same box.
$("methods").addEventListener("change", () => {
  const known = answers[chosenMethod()];
  if (known) { searchNumber++; setBusy(false); showError(""); showAnswer(known); }
  else if (Object.keys(answers).length || $("search").disabled) search();
});

// Drop a photo anywhere on the page.
addEventListener("dragover", event => { event.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", event => { if (!event.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", event => {
  event.preventDefault();
  $("drop").classList.remove("over");
  choosePhoto(event.dataTransfer.files[0]);
});

(async function checkServer() {
  try {
    let answer = await fetch("/health");
    if (!answer.ok) {  // this page comes from another local server: use the default address of the API
      API = "http://127.0.0.1:8000";
      answer = await fetch(API + "/health");
    }
    const { catalogue, methods } = await answer.json();
    $("server").textContent = `Searching ${catalogue.photos.toLocaleString("en")} photos of ${catalogue.items.toLocaleString("en")} items`;
    const ready = methods.includes("resnet");
    document.querySelector("[value=resnet]").disabled = !ready;
    $("method-note").hidden = ready;
  } catch {
    $("server").textContent = "Server not reachable. Start it with: python -m api.main, then reload this page.";
    $("server").classList.add("down");
  }
})();
