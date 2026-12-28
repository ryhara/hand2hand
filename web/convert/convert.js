// Conversion viewer: one model on each side, and hand2hand.convert between them.
// It uses the model adapters of the main viewer (../js/models) and is otherwise
// self-contained, so this directory can be removed without touching the main viewer.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { baseMaterial, setSurface, syncLayers } from "../js/layers.js";
import { MODELS } from "../js/models/index.js";
import { UrlSource } from "../js/sources.js";
import { BRIDGES } from "./bridge.js";

const MODEL_DIR = "../models/"; // served next to the viewer
const API = "api/";
const GAP = 0.06; // metres between the two hands
const RESULT_OPACITY = 0.6; // of the converted hand in the overlay
const root = document.documentElement;
const cssVar = (name) => getComputedStyle(root).getPropertyValue(name).trim();
const $ = (id) => document.getElementById(id);

// --- Scene -------------------------------------------------------------------------------
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.001, 100);
camera.position.set(0, 0.05, 0.7);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(1, 2, 3);
const fill = new THREE.DirectionalLight(0xffffff, 0.5);
fill.position.set(-2, -1, -2);
scene.add(sun, fill);
let grid = new THREE.GridHelper(4, 80);

function resize() {
  const { clientWidth: w, clientHeight: h } = view;
  if (w === 0 || h === 0) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
resize();
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// --- The two sides -----------------------------------------------------------------------
function makeSide(key, color) {
  const group = new THREE.Group();
  const content = new THREE.Group(); // shifted so that the model's origin is at the group origin
  group.add(content);
  const mesh = new THREE.Mesh(
    new THREE.BufferGeometry(),
    new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0, side: THREE.DoubleSide }),
  );
  const lineMaterial = new THREE.LineBasicMaterial({ depthTest: false, transparent: true });
  const joints = new THREE.Points(
    new THREE.BufferGeometry(),
    new THREE.PointsMaterial({ size: 5, sizeAttenuation: false, depthTest: false }),
  );
  const bones = new THREE.LineSegments(new THREE.BufferGeometry(), lineMaterial);
  joints.renderOrder = bones.renderOrder = 1;
  content.add(mesh, joints, bones);
  group.visible = false;
  scene.add(group);
  const el = $(`side-${key}`);
  return {
    key, color, opacity: 1, group, content, mesh, joints, bones, lineMaterial, // colour and opacity: set in the panel
    select: el.querySelector("select"), body: el.querySelector(".side-body"), nameEl: $(`name-${key}`),
    instance: null, bridge: null, handSide: null, id: "", out: null, origin: null, card: null, sync: () => {},
    quat: new THREE.Quaternion(),
  };
}
const sides = { left: makeSide("left", "#4f8ad9"), right: makeSide("right", "#d9824f") };
const both = [sides.left, sides.right];
const other = (side) => (side === sides.left ? sides.right : sides.left);

const opts = { shape: $("opt-shape"), surface: $("opt-surface"), evaluate: $("opt-eval"), overlay: $("opt-overlay"), skel: $("opt-skel"), wire: $("opt-wire") };
const directionInput = $("direction");
const resultEl = $("result");
let currentView = "palm";

/** The side being converted from and the one that receives the result (null when off). */
function roles() {
  const d = Number(directionInput.value);
  if (d === 0) return { source: null, target: null };
  return d > 0 ? { source: sides.left, target: sides.right } : { source: sides.right, target: sides.left };
}

function update(side) {
  if (!side.instance) return;
  const out = side.instance.forward();
  side.out = out;
  setSurface(side.mesh, out);
  // Hands are shown with the wrist at the origin; other models where their translation
  // puts them (the viewer's models have none: a converted one is kept in params.transl).
  side.origin = out.origin ?? (side.instance.params.transl ?? [0, 0, 0]).map((t) => -t);
  placeContents();
  side.joints.geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(out.joints), 3));
  const seg = [];
  out.parents.forEach((p, j) => {
    if (p < 0) return;
    seg.push(...out.joints.subarray(p * 3, p * 3 + 3), ...out.joints.subarray(j * 3, j * 3 + 3));
  });
  side.bones.geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(seg), 3));
  // Culling uses the bounding spheres, which are not updated with the positions.
  side.joints.geometry.computeBoundingSphere();
  side.bones.geometry.computeBoundingSphere();
  const status = side.card?.querySelector(".status");
  if (status) {
    status.textContent = side.instance.status ?? "";
    status.hidden = !side.instance.status;
  }
}

/**
 * Shift each model so that its origin (the wrist of a hand) is at the origin of its group.
 * A converted hand is then moved by where its wrist is relative to the wrist of the source
 * (`offset`, from the server): the two models define the wrist at different places, and
 * surfaces that coincide would otherwise be drawn apart.
 */
function placeContents() {
  const { target } = roles();
  for (const side of both) {
    const o = side.origin;
    if (!o) continue;
    const shift = side === target && side.out?.origin && side.offset ? side.offset : [0, 0, 0];
    side.content.position.set(shift[0] - o[0], shift[1] - o[1], shift[2] - o[2]);
  }
}

function refreshDisplay() {
  const { target } = roles();
  for (const side of both) {
    const material = baseMaterial(side.mesh);
    material.wireframe = opts.wire.checked;
    const opacity = side.opacity * (opts.overlay.checked && side === target ? RESULT_OPACITY : 1);
    if (material.transparent !== opacity < 1) material.needsUpdate = true;
    material.transparent = opacity < 1;
    material.depthWrite = opacity === 1;
    material.opacity = opacity;
    syncLayers(side.mesh);
    side.joints.visible = side.bones.visible = opts.skel.checked;
    const skeleton = opts.overlay.checked ? side.color : cssVar("--skeleton");
    side.lineMaterial.color.set(skeleton);
    side.joints.material.color.set(skeleton);
  }
}

/** Rotation that turns the hand's palm (or back) to the camera, fingers up. */
function palmQuaternion(side) {
  const q = new THREE.Quaternion();
  const frame = currentView !== "original" && side.out && side.instance.palmFrame?.(side.out.joints);
  if (!frame) return q;
  const z = new THREE.Vector3(...frame.normal).normalize();
  if (currentView === "back") z.negate();
  const y = new THREE.Vector3(...frame.up);
  y.addScaledVector(z, -y.dot(z)).normalize();
  const x = new THREE.Vector3().crossVectors(y, z);
  return q.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z)).invert();
}

/**
 * Take the display rotation of each hand from its current pose. As in the main viewer
 * this is done when a model, the view or the direction is chosen, not while editing, so
 * that the sliders still turn the hand.
 */
function orientAll() {
  for (const side of both) if (side.instance) side.quat = palmQuaternion(side);
}

/**
 * Place the hands. While converting, both are turned by the rotation of the source, so
 * they are shown in the same frame and any difference between them is the conversion
 * error; in the overlay they are also drawn at the same place, wrists together.
 */
function arrange({ frame = false } = {}) {
  const shown = both.filter((s) => s.instance);
  const { source } = roles();
  placeContents();
  for (const side of shown) {
    side.group.quaternion.copy((source?.instance ? source : side).quat);
    side.group.position.set(0, 0, 0);
    side.group.updateMatrixWorld(true);
  }
  if (!opts.overlay.checked) {
    const extents = shown.map((s) => {
      const box = new THREE.Box3().setFromObject(s.mesh);
      return box.isEmpty() ? [0, 0.2] : [box.min.x, box.max.x];
    });
    // The gap between the hands is centred on x = 0, where the dividing line is drawn.
    shown.forEach((s, i) => {
      const [lo, hi] = extents[i];
      if (shown.length === 1) s.group.position.x = -(lo + hi) / 2;
      else s.group.position.x = s === sides.left ? -GAP / 2 - hi : GAP / 2 - lo;
    });
  }
  document.body.classList.toggle("overlay", opts.overlay.checked);
  const box = sceneBox();
  grid.position.y = box.isEmpty() ? -0.15 : box.min.y - 0.02;
  refreshDisplay();
  if (frame) frameAll();
}

function sceneBox() {
  const box = new THREE.Box3();
  for (const side of both) {
    if (!side.instance) continue;
    side.group.updateMatrixWorld(true);
    box.expandByObject(side.mesh);
  }
  return box;
}

function frameAll() {
  const box = sceneBox();
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  if (!opts.overlay.checked && both.every((s) => s.instance)) {
    // Keep x = 0 (the dividing line) in the middle of the view.
    size.x = 2 * Math.max(Math.abs(box.min.x), Math.abs(box.max.x));
    center.x = 0;
  }
  const dist = Math.max(size.x / camera.aspect, size.y, 0.15) / (2 * Math.tan((camera.fov * Math.PI) / 360));
  controls.target.copy(center);
  camera.position.set(center.x, center.y, center.z + dist * 1.25 + size.z / 2);
  controls.update();
}

// --- Conversion --------------------------------------------------------------------------
// A conversion starts with the Convert button, or by itself after every change when Auto
// is on. While one runs, the server is asked how far it is, and Stop ends it.
let running = false;
let pending = false;
let generation = 0; // bumped when the models or the direction change: older results are dropped
let changes = 0; // edits that a conversion would take in; the result is stale after one
let converted = -1; // the value of `changes` that the shown result is for
let job = null; // id of the conversion that is running, for its progress and for stopping it

const AUTO_KEY = "hand2hand-convert-auto";
// The pair that was open last ({ left, right, dir }) is opened again the next time.
const PAIR_KEY = "hand2hand-convert-pair";
let restored = false; // the page has opened its first pair: changes are remembered from here

function rememberPair() {
  if (!restored) return;
  const pair = { left: sides.left.id, right: sides.right.id, dir: Number(directionInput.value) };
  localStorage.setItem(PAIR_KEY, JSON.stringify(pair));
}

function rememberedPair() {
  try {
    return JSON.parse(localStorage.getItem(PAIR_KEY)) ?? {};
  } catch {
    return {};
  }
}
const autoInput = $("opt-auto");
const convertButton = $("convert");
const stopButton = $("stop");

// The indicator appears only when a fit takes longer than this, so that the quick fits
// while dragging a slider do not make it flicker.
const BUSY_DELAY = 150; // ms
const PROGRESS_INTERVAL = 400; // ms between two questions to the server
const STAGES = { waiting: "Waiting", loading: "Loading", method: "Official method", shape: "Shape", pose: "Pose", surface: "Surface" };
const busyEl = $("busy");
const busyText = $("busy-text");
const busyBar = $("busy-bar");
let busyTimer = 0;
let progressTimer = 0;
let busySince = 0;
let stopping = false;

function showProgress(fraction = null, stage = "") {
  const seconds = Math.round((performance.now() - busySince) / 1000);
  const known = typeof fraction === "number";
  const parts = [stopping ? "Stopping…" : "Fitting…"];
  if (known && !stopping) parts.push(`${Math.floor(fraction * 100)}%`);
  if (STAGES[stage] && !stopping) parts.push(STAGES[stage]);
  if (seconds >= 2) parts.push(`${seconds} s`);
  busyText.textContent = parts.join(" · ");
  busyBar.hidden = !known || stopping;
  if (known) busyBar.value = fraction;
}

async function askProgress(id) {
  try {
    const res = await fetch(`${API}progress`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job: id }),
    });
    const data = res.ok ? await res.json() : {};
    if (id === job) showProgress(data.fraction, data.stage);
  } catch {
    // the conversion itself reports a server that is gone
  }
}

function setBusy(on) {
  clearTimeout(busyTimer);
  clearInterval(progressTimer);
  if (on) {
    busySince = performance.now();
    stopping = false;
    showProgress();
    busyTimer = setTimeout(() => {
      busyEl.hidden = false;
      document.body.classList.add("fitting");
    }, BUSY_DELAY);
    const id = job;
    progressTimer = setInterval(() => askProgress(id), PROGRESS_INTERVAL);
  } else {
    busyEl.hidden = true;
    document.body.classList.remove("fitting");
  }
  refreshRun();
}

/** The buttons: Convert when a conversion is possible, Stop while one runs. */
function refreshRun() {
  const { source, target } = roles();
  const possible = Boolean(source) && !problem(source, target);
  convertButton.hidden = running;
  stopButton.hidden = !running;
  stopButton.disabled = stopping;
  convertButton.disabled = !possible;
  convertButton.classList.toggle("done", possible && converted === changes);
}

function tellServerToStop() {
  if (!job) return;
  const body = new Blob([JSON.stringify({ job })], { type: "application/json" });
  navigator.sendBeacon(`${API}cancel`, body);
}

function stopConversion() {
  if (!running || stopping) return;
  pending = false;
  stopping = true;
  generation++; // whatever still comes back is dropped
  tellServerToStop();
  showProgress();
  refreshRun();
}

function setResult(html, isError = false) {
  resultEl.innerHTML = html;
  resultEl.classList.toggle("error", isError);
}

function problem(source, target) {
  if (!source.instance || !target.instance) {
    return source.failure || target.failure || "Choose a model on both sides.";
  }
  if (source.part !== target.part) return `Cannot convert a ${source.part} to a ${target.part}.`;
  if (source.handSide !== target.handSide) {
    return `Cannot convert a ${source.handSide} hand to a ${target.handSide} hand.`;
  }
  return "";
}

/** A side as the server needs it: the Python model, what part of it, and its parameters. */
function pythonSpec(side) {
  return {
    model: side.bridge.python, part: side.part, side: side.handSide,
    options: { ...side.options, ...side.bridge.options?.(side.instance.params, side.instance) },
    params: side.bridge.toPython(side.instance.params),
  };
}

// --- Conversion methods ------------------------------------------------------------------
// The fit works for every pair; a model can offer other ways to convert to it (the server
// lists them). The menu is shown when one of the two models has any, and the ones that do
// not convert in this direction are disabled.
const methodField = $("method-field");
const methodSelect = $("method");
let wantedMethod = "fit"; // chosen by the user; used whenever the pair offers it
let methodsFor = null; // the pair that the menu was filled for
const currentMethod = () => (methodField.hidden ? "fit" : methodSelect.value || "fit");

function hideMethods() {
  methodsFor = null;
  methodField.hidden = true;
  refreshOptionState();
}

// --- Priors of the fit -------------------------------------------------------------------
// The server lists the priors of the fit to the target model with their default weights;
// the ones that were changed here are sent with the conversion.
const priorsEl = $("priors");
const priorList = $("prior-list");
const priorInputs = new Map(); // name -> { input, initial }
let priorsFor = null; // id of the model that the list is for
// "&priors=twist:0.05,spine:0.1": weights to start with.
const wantedPriors = Object.fromEntries(
  (new URLSearchParams(location.search).get("priors") ?? "").split(",").filter(Boolean).map((item) => item.split(":")),
);

function chosenPriors() {
  const out = {};
  for (const [name, { input, initial }] of priorInputs) {
    const value = Number(input.value);
    const changed = input.value.trim() !== "" && Number.isFinite(value) && value >= 0 && value !== initial;
    input.classList.toggle("changed", changed);
    if (changed) out[name] = value;
  }
  priorsEl.classList.toggle("changed", Object.keys(out).length > 0);
  return out;
}

async function refreshPriors(target) {
  if (target.id === priorsFor) return;
  priorsFor = target.id;
  priorInputs.clear();
  priorList.replaceChildren();
  refreshOptionState();
  let priors = {};
  try {
    const res = await fetch(`${API}priors`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dst: { ...pythonSpec(target), params: undefined } }),
    });
    if (res.ok) priors = (await res.json()).priors ?? {};
  } catch {
    // no server: the conversion itself reports it
  }
  if (target.id !== priorsFor) return;
  for (const [name, initial] of Object.entries(priors)) {
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.step = "any";
    input.id = `prior-${name}`;
    input.value = String(wantedPriors[name] ?? initial);
    input.title = `Default: ${initial}`;
    input.addEventListener("change", () => requestConversion());
    const label = document.createElement("label");
    label.htmlFor = input.id;
    label.textContent = name;
    priorList.append(label, input);
    priorInputs.set(name, { input, initial });
  }
  chosenPriors();
  refreshOptionState();
}

$("priors-reset").addEventListener("click", () => {
  for (const { input, initial } of priorInputs.values()) input.value = String(initial);
  requestConversion();
});

async function refreshMethods(source, target) {
  const pair = `${source.id}>${target.id}`;
  refreshPriors(target); // not awaited: the model may have to be loaded for them
  if (pair === methodsFor) return;
  let list = [];
  try {
    const res = await fetch(`${API}methods`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        src: { model: source.bridge.python, part: source.part },
        dst: { model: target.bridge.python, part: target.part },
      }),
    });
    if (res.ok) list = (await res.json()).methods ?? [];
  } catch {
    // no server: the conversion itself reports it
  }
  methodsFor = pair;
  const labels = { fit: "Fit", ...source.bridge.methodLabels, ...target.bridge.methodLabels };
  methodSelect.replaceChildren();
  for (const { name, available } of list) {
    const option = new Option(available ? labels[name] ?? name : `${labels[name] ?? name} (not in this direction)`, name);
    option.disabled = !available;
    methodSelect.add(option);
  }
  methodSelect.value = list.some((m) => m.name === wantedMethod && m.available) ? wantedMethod : "fit";
  methodField.hidden = list.length <= 1;
  refreshOptionState();
}

/** The shape switches belong to the fit: another method takes the shape over as it is. */
function refreshOptionState() {
  const fit = currentMethod() === "fit";
  opts.shape.disabled = !fit;
  opts.surface.disabled = !fit || !opts.shape.checked;
  priorsEl.hidden = !fit || !methodsFor || priorInputs.size === 0;
  for (const input of [opts.shape, opts.surface]) {
    input.closest("label").classList.toggle("disabled", input.disabled);
  }
}

function showCard(side) {
  const { card, sync } = buildCard(side);
  Object.assign(side, { card, sync });
  side.body.replaceChildren(card);
  lockCards();
}

function lockCards() {
  const { target } = roles();
  for (const side of both) {
    if (!side.card) continue;
    side.card.classList.toggle("locked", side === target);
    side.card.querySelector(".card-body").inert = side === target;
  }
}

/** Convert the source to the target. Called after every change (`asked` false: converts
    when Auto is on, and otherwise only marks the result as out of date) and by the Convert
    button (`asked` true). */
async function requestConversion(asked = false) {
  const { source, target } = roles();
  if (!asked) changes++;
  refreshRun();
  if (!source) {
    hideMethods();
    return;
  }
  const issue = problem(source, target);
  if (issue) {
    hideMethods();
    setResult(issue, true);
    return;
  }
  if (!asked && !autoInput.checked) {
    refreshMethods(source, target); // the menu is there before the first conversion
    return;
  }
  if (running) {
    pending = true;
    return;
  }
  running = true;
  const mine = generation;
  const taken = changes;
  job = crypto.randomUUID();
  setBusy(true);
  try {
    await refreshMethods(source, target);
    const method = currentMethod();
    // The target may have to change to receive the result (e.g. take the source's shape).
    const instance = target.instance;
    const sourceSpec = pythonSpec(source);
    const changed = await target.bridge.setMethod?.(instance, method, sourceSpec);
    if (mine !== generation || target.instance !== instance) return;
    if (changed) {
      showCard(target);
      update(target);
    }
    const res = await fetch(`${API}convert`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job,
        method,
        src: sourceSpec,
        dst: pythonSpec(target),
        fit_shape: opts.shape.checked,
        fit_surface: opts.shape.checked && opts.surface.checked,
        priors: method === "fit" ? chosenPriors() : {},
      }),
    });
    const isJson = (res.headers.get("Content-Type") ?? "").includes("json");
    if (!isJson) throw new Error("The conversion server is not running. Start this page with: python web/convert/serve.py");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error ?? `HTTP ${res.status}`);
    if (data.stopped) return;
    if (mine === generation) {
      converted = taken;
      target.bridge.fromPython(target.instance.params, data.params);
      target.offset = data.root_offset ?? null;
      target.sync();
      update(target);
      arrange();
      setResult(""); // the numbers are in the evaluation panel; this line is for problems
      scheduleEvaluation();
    }
  } catch (err) {
    if (mine === generation) setResult(err.message, true);
  } finally {
    running = false;
    job = null;
    setBusy(false);
    if (pending) {
      pending = false;
      requestConversion(true);
    }
  }
}

// --- Evaluation --------------------------------------------------------------------------
// Metrics between the two models, computed by hand2hand.evaluate on the server. The
// reference is the source of the conversion, or the left model when the direction is off.
const EVALUATION_DELAY = 300; // ms without changes before evaluating
const EVALUATION_SLOW = 400; // ms after which the old numbers make way for "Evaluating…"
const EVALUATION_ROWS = [
  ["Joints"],
  ["MPJPE", "mpjpe", "mm"],
  ["MPJPE, wrists aligned", "mpjpe_root_aligned", "mm"],
  ["MPJPE, Procrustes", "mpjpe_procrustes", "mm"],
  ["Largest joint error", "max_joint_error", "mm"],
  ["Surface"],
  ["Mean distance", "surface_distance", "mm"],
  ["95% distance", "surface_p95", "mm"],
  ["Thickness of the other model", "thickness_bias", "signed mm"],
  ["Volume"],
  ["Reference / other", "volume_source", "ml pair"],
  ["Overlap (IoU)", "volume_iou", "ratio"],
  ["Camera facing the model (hand: 0.5 m, body: 3 m; f = 600 px)"],
  ["Keypoint reprojection", "reprojection_error", "px"],
  ["Largest reprojection", "reprojection_max", "px"],
  ["Silhouette overlap (IoU)", "silhouette_iou", "ratio"],
];
const evaluationEl = $("evaluation");
let evaluationTimer = 0;
let evaluationRun = 0;

function formatMetric(metrics, key, unit) {
  const value = metrics[key];
  if (value == null) return "—";
  if (unit === "mm") return `${(value * 1e3).toFixed(2)} mm`;
  if (unit === "signed mm") return `${value >= 0 ? "+" : "−"}${Math.abs(value * 1e3).toFixed(2)} mm`;
  if (unit === "px") return `${value.toFixed(2)} px`;
  if (unit === "ml pair") return `${(value * 1e6).toFixed(0)} / ${(metrics.volume_target * 1e6).toFixed(0)} ml`;
  return value.toFixed(3);
}

function scheduleEvaluation() {
  clearTimeout(evaluationTimer);
  evaluationRun++;
  const reference = roles().source ?? sides.left;
  const compared = other(reference);
  const possible = opts.evaluate.checked && reference.instance && compared.instance
    && reference.handSide === compared.handSide;
  evaluationEl.hidden = !possible;
  if (!possible) return;
  evaluationEl.classList.add("stale");
  evaluationTimer = setTimeout(() => runEvaluation(reference, compared, evaluationRun), EVALUATION_DELAY);
}

async function runEvaluation(reference, compared, run) {
  const slow = setTimeout(() => {
    if (run === evaluationRun) $("evaluation-brief").textContent = "Evaluating…";
  }, EVALUATION_SLOW);
  try {
    const res = await fetch(`${API}evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ src: pythonSpec(reference), dst: pythonSpec(compared) }),
    });
    const data = (res.headers.get("Content-Type") ?? "").includes("json") ? await res.json() : {};
    if (run !== evaluationRun) return; // something changed meanwhile
    if (!res.ok || !data.metrics) throw new Error(data.error ?? "The conversion server is not running.");
    $("evaluation-ref").textContent = `· ${compared.instance.label} against ${reference.instance.label}`;
    evaluationEl.querySelector("tbody").innerHTML = EVALUATION_ROWS.map(([label, key, unit]) => (key
      ? `<tr><td>${label}</td><td>${formatMetric(data.metrics, key, unit)}</td></tr>`
      : `<tr><th colspan="2">${label}</th></tr>`)).join("");
    const m = data.metrics;
    const ratio = (v) => (v == null ? "—" : v.toFixed(2));
    // One line while the table is folded away (it would cover the hands).
    $("evaluation-brief").innerHTML = `MPJPE <b>${formatMetric(m, "mpjpe", "mm")}</b> · Surface `
      + `<b>${formatMetric(m, "surface_distance", "mm")}</b> · Volume IoU <b>${ratio(m.volume_iou)}</b>`
      + ` · Silhouette IoU <b>${ratio(m.silhouette_iou)}</b>`;
    evaluationEl.classList.remove("stale");
  } catch (err) {
    if (run !== evaluationRun) return;
    evaluationEl.querySelector("tbody").innerHTML = `<tr><td>${err.message}</td></tr>`;
    $("evaluation-brief").textContent = err.message;
    evaluationEl.classList.remove("stale");
  } finally {
    clearTimeout(slow);
  }
}

function applyDirection() {
  generation++;
  if (running) tellServerToStop(); // its result would be dropped
  for (const side of both) side.offset = null; // until the next result
  const d = Number(directionInput.value);
  const { source, target } = roles();
  directionInput.style.setProperty("--from", `${Math.min(50, 50 + d * 50)}%`);
  directionInput.style.setProperty("--to", `${Math.max(50, 50 + d * 50)}%`);
  for (const button of document.querySelectorAll(".arrow")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.dir) === d));
  }
  for (const side of both) {
    side.nameEl.classList.toggle("source", side === source);
    side.nameEl.classList.toggle("target", side === target);
  }
  lockCards();
  rememberPair();
  setResult(source ? "" : "Off: both models can be edited. Choose a direction to convert.");
  scheduleEvaluation();
  orientAll();
  arrange();
  requestConversion();
}

/** Called when the user edits a parameter of `side`. */
function edited(side) {
  update(side);
  if (side === roles().source) requestConversion();
  else scheduleEvaluation();
}

// --- Parameter panel (same controls as the main viewer) ----------------------------------
function buildCard(side) {
  const { instance } = side;
  const hex = side.color;
  const card = document.createElement("article");
  card.className = "card instance";
  card.innerHTML = `
    <header class="card-head">
      <span class="swatch" style="--swatch:${hex}"></span>
      <h3>${instance.label}</h3>
      <button class="icon-btn" data-act="reset" title="Reset parameters" aria-label="Reset parameters">↺</button>
    </header>
    <p class="meta">${instance.adapter.license}</p>
    <div class="appearance">
      <label class="color-field" title="Mesh color"><input type="color" value="${hex}" aria-label="Mesh color"></label>
      <span class="appearance-label">Opacity</span>
      <input type="range" class="opacity" min="0.1" max="1" step="0.05" value="${side.opacity}" aria-label="Opacity">
      <output class="opacity-out"></output>
    </div>
    <p class="lock-note">Showing the converted result. Set the direction to off to edit.</p>
    <p class="status" hidden></p>
    <div class="card-body"></div>`;
  // Colour and opacity of the mesh, as in the main viewer; kept when the model changes.
  const colorInput = card.querySelector('input[type="color"]');
  colorInput.addEventListener("input", () => {
    side.color = colorInput.value;
    baseMaterial(side.mesh).color.set(side.color);
    syncLayers(side.mesh);
    card.querySelector(".swatch").style.setProperty("--swatch", side.color);
    refreshDisplay();
  });
  const opacity = card.querySelector(".opacity");
  const setOpacity = () => {
    side.opacity = Number(opacity.value);
    opacity.style.setProperty("--from", "0%");
    opacity.style.setProperty("--to", `${((side.opacity - 0.1) / 0.9) * 100}%`);
    card.querySelector(".opacity-out").textContent = `${Math.round(side.opacity * 100)}%`;
    refreshDisplay();
  };
  opacity.addEventListener("input", setOpacity);
  opacity.addEventListener("dblclick", () => { opacity.value = "1"; setOpacity(); });
  setOpacity();

  const body = card.querySelector(".card-body");
  const defaults = structuredClone(instance.params);
  const syncs = [];
  const conditional = [];
  const refreshVisibility = () => {
    for (const [node, when] of conditional) node.hidden = !when(instance.params);
  };
  const changed = () => { refreshVisibility(); edited(side); };

  for (const spec of instance.paramSpec()) {
    let node;
    if (spec.type === "bool") {
      node = document.createElement("div");
      node.className = "bool-row";
      node.innerHTML = `<label class="switch"><input type="checkbox" role="switch"><span class="track"></span>
        <span>${spec.label}</span></label>${spec.note ? `<small class="switch-note">${spec.note}</small>` : ""}`;
      const cb = node.querySelector("input");
      syncs.push(() => { cb.checked = instance.params[spec.key]; });
      cb.addEventListener("change", () => { instance.params[spec.key] = cb.checked; changed(); });
    } else if (spec.type === "select") {
      node = document.createElement("label");
      node.className = "field";
      node.innerHTML = `<span>${spec.label}</span><select></select>`;
      const select = node.querySelector("select");
      for (const [value, text] of spec.options) select.add(new Option(text, value));
      const isNumber = typeof instance.params[spec.key] === "number";
      syncs.push(() => { select.value = instance.params[spec.key]; });
      select.addEventListener("change", () => {
        instance.params[spec.key] = isNumber ? Number(select.value) : select.value;
        changed();
      });
    } else {
      node = buildSliderGroup(spec, instance.params, defaults, syncs, conditional, () => edited(side));
    }
    if (spec.when) conditional.push([node, spec.when]);
    body.appendChild(node);
  }
  const sync = () => { syncs.forEach((fn) => fn()); refreshVisibility(); };
  sync();
  card.querySelector('[data-act="reset"]').addEventListener("click", () => {
    if (side === roles().target) return;
    for (const [key, value] of Object.entries(structuredClone(defaults))) {
      if (ArrayBuffer.isView(value)) instance.params[key].set(value);
      else instance.params[key] = value;
    }
    sync();
    changed();
  });
  return { card, sync };
}

function buildSliderGroup(spec, params, defaults, syncs, conditional, onChange) {
  const values = params[spec.key];
  const index = (i) => spec.indices?.[i] ?? i;
  const bound = (b, i) => (Array.isArray(b) ? b[i] : b);
  const details = document.createElement("details");
  details.className = "group";
  details.open = Boolean(spec.open);
  details.innerHTML = `<summary><span class="chev" aria-hidden="true"></span><span class="title">${spec.label}</span>
    <button type="button" class="text-btn" data-act="random">Random</button>
    <button type="button" class="text-btn" data-act="reset">Reset</button></summary><div class="rows"></div>`;
  const rows = details.querySelector(".rows");
  const rowVisible = (i) => !spec.rowWhen || spec.rowWhen(i, params);
  const groupSyncs = [];
  const groupAction = (fn) => (e) => {
    e.preventDefault(); // do not toggle the <details>
    for (let i = 0; i < spec.size; i++) if (rowVisible(i)) fn(i);
    groupSyncs.forEach((sync) => sync());
    onChange();
  };
  details.querySelector('[data-act="random"]').addEventListener("click", groupAction((i) => {
    const lo = bound(spec.min, i), hi = bound(spec.max, i);
    const mid = Math.min(Math.max(0, lo), hi);
    values[index(i)] = Math.min(Math.max(mid + (Math.random() - 0.5) * 0.5 * (hi - lo), lo), hi);
  }));
  details.querySelector('[data-act="reset"]').addEventListener("click", groupAction((i) => {
    values[index(i)] = defaults[spec.key][index(i)];
  }));
  for (let i = 0; i < spec.size; i++) {
    const section = spec.sections?.find((sec) => sec.start === i);
    if (section) {
      const head = document.createElement("div");
      head.className = "section-head";
      head.textContent = section.label;
      rows.appendChild(head);
    }
    const lo = bound(spec.min, i), hi = bound(spec.max, i);
    const row = document.createElement("div");
    row.className = "slider";
    const label = spec.labels?.[i] ?? String(i);
    row.innerHTML = `<span class="label" title="${label}">${label}</span>
      <input type="range" min="${lo}" max="${hi}" step="${spec.step}" aria-label="${label}"><output></output>
      <button type="button" class="row-reset" title="Reset ${label}" aria-label="Reset ${label}">↺</button>`;
    const range = row.querySelector("input");
    const output = row.querySelector("output");
    const resetBtn = row.querySelector(".row-reset");
    const k = index(i);
    const clamp = (v) => Math.min(Math.max(v, lo), hi);
    const zero = ((clamp(0) - lo) / (hi - lo)) * 100;
    const sync = () => {
      // A converted value can lie outside the slider's range: the number shows it as it is.
      range.value = values[k];
      output.textContent = Number(values[k]).toFixed(2).replace(/^-(0\.00)$/, "$1");
      const pos = ((clamp(values[k]) - lo) / (hi - lo)) * 100;
      range.style.setProperty("--from", `${Math.min(zero, pos)}%`);
      range.style.setProperty("--to", `${Math.max(zero, pos)}%`);
      resetBtn.disabled = values[k] === defaults[spec.key][k];
    };
    const reset = () => { values[k] = defaults[spec.key][k]; sync(); onChange(); };
    range.addEventListener("input", () => { values[k] = Number(range.value); sync(); onChange(); });
    range.addEventListener("dblclick", reset);
    resetBtn.addEventListener("click", reset);
    groupSyncs.push(sync);
    if (spec.rowWhen) conditional.push([row, () => rowVisible(i)]);
    rows.appendChild(row);
  }
  syncs.push(...groupSyncs);
  return details;
}

// --- Choosing the models -----------------------------------------------------------------
const openFile = (path) => new UrlSource(MODEL_DIR + path.split("/").map(encodeURIComponent).join("/"));
const choices = new Map(); // "adapter:variant" -> { adapter, variant, bridge, handSide, label }

async function listModelFiles() {
  try {
    const res = await fetch(`${MODEL_DIR}index.json`);
    return res.ok ? await res.json() : [];
  } catch {
    return [];
  }
}

async function choose(side, id) {
  generation++;
  if (running) tellServerToStop();
  side.select.value = id;
  side.select.disabled = true;
  const choice = choices.get(id);
  side.failure = ""; // why the chosen model could not be read
  if (choice) setResult(`Loading ${choice.label}…`);
  try {
    const instance = choice ? await choice.adapter.load(choice.variant, openFile) : null;
    side.body.replaceChildren();
    Object.assign(side, {
      instance, id: instance ? id : "", bridge: choice?.bridge ?? null, part: choice?.part ?? null,
      handSide: choice?.handSide ?? null, options: choice?.options ?? null, out: null, origin: null,
    });
    side.group.visible = Boolean(instance);
    side.nameEl.textContent = instance ? instance.label : "—";
    if (instance) {
      side.mesh.geometry.dispose();
      side.mesh.geometry = new THREE.BufferGeometry();
      instance.onChange = () => { update(side); };
      showCard(side);
      update(side);
    } else {
      side.card = null;
      side.body.innerHTML = '<p class="placeholder">No model selected.</p>';
    }
  } catch (err) {
    side.failure = `${choice.label}: ${err.message}`;
    side.select.value = side.id ?? ""; // the model that is still shown, if any
  } finally {
    side.select.disabled = false;
  }
  applyDirection();
  arrange({ frame: true });
  if (side.failure) setResult(side.failure, true);
}

async function start() {
  const paths = await listModelFiles();
  for (const adapter of MODELS) {
    const bridge = BRIDGES[adapter.id];
    if (!bridge) continue;
    for (const variant of adapter.variants(paths)) {
      const kind = bridge.variants[variant.key];
      if (!kind) continue;
      choices.set(`${adapter.id}:${variant.key}`, {
        adapter, variant, bridge, part: kind.part, handSide: kind.side ?? null, options: kind.options ?? null,
        label: `${adapter.name} · ${variant.label}`,
      });
    }
  }
  for (const side of both) {
    side.select.add(new Option("None", ""));
    for (const [id, choice] of choices) side.select.add(new Option(choice.label, id));
    side.select.addEventListener("change", () => choose(side, side.select.value));
  }
  if (choices.size === 0) {
    setResult("No convertible model files were found in <code>models/</code> (MANO, UmeTrack, SMPL, SMPL+H, SMPL-X, MHR, SOMA-X, Anny, GNM).", true);
  }
  // `?left=mano:right&right=mhr:right-hand&dir=right|left|off&view=palm|back|original&overlay=1`
  // and `&method=soma` (used when the pair offers it), `&auto=1|0` (convert after every change)
  const query = new URLSearchParams(location.search);
  autoInput.checked = (query.get("auto") ?? localStorage.getItem(AUTO_KEY)) === "1";
  wantedMethod = query.get("method") ?? "fit";
  const ids = [...choices.keys()];
  // The address says which pair to open; without it, the pair that was open last.
  const last = query.has("left") || query.has("right") ? {} : rememberedPair();
  const pick = (name, fallback) => [query.get(name), last[name]].find((id) => choices.has(id)) ?? fallback;
  const left = pick("left", ids.find((id) => choices.get(id).handSide === "right") ?? ids[0] ?? "");
  const same = (a, b) => a.part === b?.part && a.handSide === b?.handSide;
  const match = ids.find((id) => id !== left && same(choices.get(id), choices.get(left)));
  if (query.get("view")) setView(query.get("view"), false);
  opts.overlay.checked = query.get("overlay") === "1";
  await choose(sides.left, left);
  await choose(sides.right, pick("right", match ?? left));
  if (query.has("surface")) opts.surface.checked = query.get("surface") === "1";
  directionInput.value = { right: 1, left: -1, off: 0 }[query.get("dir")] ?? last.dir ?? 1;
  restored = true;
  applyDirection();
  arrange({ frame: true });
}

// --- Controls ----------------------------------------------------------------------------
function setView(kind, redraw = true) {
  currentView = kind;
  for (const button of document.querySelectorAll("[data-view]")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === kind));
  }
  if (redraw) {
    orientAll();
    arrange({ frame: true });
  }
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => setView(button.dataset.view));
}
directionInput.addEventListener("input", applyDirection);
for (const button of document.querySelectorAll(".arrow")) {
  button.addEventListener("click", () => {
    const d = button.dataset.dir;
    directionInput.value = directionInput.value === d ? 0 : d; // pressing the active arrow turns it off
    applyDirection();
  });
}
convertButton.addEventListener("click", () => requestConversion(true));
stopButton.addEventListener("click", stopConversion);
autoInput.addEventListener("change", () => {
  localStorage.setItem(AUTO_KEY, autoInput.checked ? "1" : "0");
  if (autoInput.checked && converted !== changes) requestConversion(true);
});
// A conversion that nobody waits for any more does not keep the server busy.
addEventListener("pagehide", tellServerToStop);
methodSelect.addEventListener("change", () => {
  wantedMethod = methodSelect.value;
  refreshOptionState();
  requestConversion();
});
function shapeOptionsChanged() {
  refreshOptionState();
  const { target } = roles();
  if (target?.instance && !(opts.shape.checked && opts.surface.checked)) {
    // Drop what only the surface fit sets, so that off shows the keypoint-only result.
    target.bridge.clearSurface?.(target.instance.params, target.part);
    target.sync();
    update(target);
  }
  requestConversion();
}
opts.shape.addEventListener("change", shapeOptionsChanged);
opts.surface.addEventListener("change", shapeOptionsChanged);
opts.overlay.addEventListener("change", () => arrange({ frame: true }));
opts.evaluate.addEventListener("change", scheduleEvaluation);
opts.skel.addEventListener("change", refreshDisplay);
opts.wire.addEventListener("change", refreshDisplay);

function applyTheme(theme) {
  root.dataset.theme = theme;
  localStorage.setItem("hand2hand-theme", theme);
  renderer.setClearColor(cssVar("--canvas"));
  const y = grid.position.y;
  scene.remove(grid);
  grid.geometry.dispose();
  grid = new THREE.GridHelper(4, 80, cssVar("--grid-major"), cssVar("--grid-minor"));
  grid.position.y = y;
  scene.add(grid);
  refreshDisplay();
}
applyTheme(new URLSearchParams(location.search).get("theme")
  ?? localStorage.getItem("hand2hand-theme")
  ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").addEventListener("click", () => applyTheme(root.dataset.theme === "dark" ? "light" : "dark"));

start();
