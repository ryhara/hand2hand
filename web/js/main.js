import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { baseMaterial, disposeMaterials, setSurface, syncLayers } from "./layers.js";
import { MODELS } from "./models/index.js";
import { UrlSource } from "./sources.js";

const COLORS = [0x4f8ad9, 0xd9824f, 0x5fae6e, 0xb06ad1, 0xd1b84f, 0x4fbdd1];
const GAP = 0.06; // metres between models
const MODEL_DIR = "models/"; // served by serve.py next to this page

// --- Theme -----------------------------------------------------------------------------
const root = document.documentElement;
const cssVar = (name) => getComputedStyle(root).getPropertyValue(name).trim();

function applyTheme(theme) {
  root.dataset.theme = theme;
  localStorage.setItem("hand2hand-theme", theme);
  document.getElementById("theme").setAttribute("aria-label", theme === "dark" ? "Light theme" : "Dark theme");
  renderer.setClearColor(cssVar("--canvas"));
  scene.remove(grid);
  grid.geometry.dispose();
  grid = new THREE.GridHelper(4, 80, cssVar("--grid-major"), cssVar("--grid-minor"));
  grid.position.y = gridY;
  grid.visible = opts.grid.checked;
  scene.add(grid);
  for (const e of entries) {
    e.lineMaterial.color.set(cssVar("--skeleton"));
    drawModelLabel(e);
  }
  applyKeypoints(); // their colour is the theme's until one is chosen
  // The joint numbers are drawn in the theme's colours.
  for (const material of numberMaterials.values()) {
    material.map.dispose();
    material.dispose();
  }
  numberMaterials.clear();
  entries.forEach(refreshDisplay);
}

const entries = []; // shown models
const numberMaterials = new Map(); // joint index -> sprite material, shared by all models
// The joints of every model are drawn with this one material (see "Keypoints" below).
const jointMaterial = new THREE.PointsMaterial({ size: 5, sizeAttenuation: false, depthTest: false, transparent: true });

// --- Scene -----------------------------------------------------------------------------
const view = document.getElementById("view");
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
scene.add(sun);
const fill = new THREE.DirectionalLight(0xffffff, 0.5);
fill.position.set(-2, -1, -2);
scene.add(fill);
let gridY = -0.15;
let grid = new THREE.GridHelper(4, 80);

// Text is drawn on canvases with more pixels than it takes on screen (also on a display
// with two device pixels per CSS pixel), and the mipmaps bring it down without jagged edges.
const TEXT_SCALE = 2;

// Labelled axes: x red, y green, z blue.
const AXIS_COLORS = ["#e5484d", "#30a46c", "#3e63dd"];

function makeLabel(text, color, size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64 * TEXT_SCALE;
  const ctx = canvas.getContext("2d");
  ctx.scale(TEXT_SCALE, TEXT_SCALE);
  ctx.font = "600 44px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(text, 32, 34);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map, depthTest: false, sizeAttenuation: false, transparent: true }),
  );
  sprite.scale.set(size, size, 1); // fraction of the viewport height
  sprite.renderOrder = 3;
  return sprite;
}

function makeAxes(length, names, { labelSize = 0.035, overlay = false } = {}) {
  const group = new THREE.Group();
  names.forEach((name, i) => {
    const dir = new THREE.Vector3().setComponent(i, 1);
    const color = new THREE.Color(AXIS_COLORS[i]);
    const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(), length, color, length * 0.2, length * 0.1);
    const label = makeLabel(name, AXIS_COLORS[i], labelSize);
    label.position.copy(dir).multiplyScalar(length * 1.18);
    if (overlay) {
      // Drawn on top of the mesh, so that a frame inside the hand stays visible.
      arrow.traverse((o) => {
        if (o.material) o.material.depthTest = false;
        o.renderOrder = 2;
      });
    }
    group.add(arrow, label);
  });
  return group;
}

// World axes (10 cm), on the floor at the origin.
const axes = makeAxes(0.1, ["X", "Y", "Z"]);
axes.visible = false; // off by default (Display > Axes)
scene.add(axes);

// Name tag under each model: a pill with the mesh colour and the model's label.
function drawModelLabel(entry) {
  const scale = 4; // canvas pixels per CSS pixel
  const font = `500 ${13 * scale}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  ctx.font = font;
  const text = entry.instance.label;
  const pad = 10 * scale, dot = 8 * scale, gap = 6 * scale, h = 24 * scale;
  canvas.width = Math.ceil(pad + dot + gap + ctx.measureText(text).width + pad);
  canvas.height = h;
  ctx.font = font;
  ctx.fillStyle = cssVar("--surface");
  ctx.strokeStyle = cssVar("--border");
  ctx.lineWidth = scale;
  ctx.beginPath();
  ctx.roundRect(scale / 2, scale / 2, canvas.width - scale, h - scale, h / 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = `#${baseMaterial(entry.mesh).color.getHexString()}`;
  ctx.beginPath();
  ctx.arc(pad + dot / 2, h / 2, dot / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = cssVar("--text");
  ctx.textBaseline = "middle";
  ctx.fillText(text, pad + dot + gap, h / 2 + scale);

  const material = entry.tag.material;
  material.map?.dispose();
  material.map = new THREE.CanvasTexture(canvas);
  material.map.colorSpace = THREE.SRGBColorSpace;
  material.needsUpdate = true;
  entry.tag.userData.aspect = canvas.width / canvas.height;
  sizeTag(entry.tag);
}

// Tags keep a constant on-screen size of 24 px. With sizeAttenuation: false a sprite of
// scale s spans s / tan(fov / 2) in normalised device coordinates.
function sizeTag(tag) {
  const height = (24 * 2 * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(view.clientHeight, 1);
  tag.scale.set(height * (tag.userData.aspect ?? 4), height, 1);
}

// Joint numbers: the index of each joint in the model's output, next to the joint.
const NUMBER_PX = 15; // on-screen height of a number sprite

function numberMaterial(index) {
  let material = numberMaterials.get(index);
  if (!material) {
    const canvas = document.createElement("canvas");
    canvas.width = 96 * TEXT_SCALE;
    canvas.height = 48 * TEXT_SCALE;
    const ctx = canvas.getContext("2d");
    ctx.scale(TEXT_SCALE, TEXT_SCALE);
    ctx.font = "600 34px ui-sans-serif, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.lineWidth = 8; // outline in the background colour, to stay readable on the mesh
    ctx.strokeStyle = cssVar("--canvas");
    ctx.strokeText(String(index), 6, 26);
    ctx.fillStyle = cssVar("--skeleton");
    ctx.fillText(String(index), 6, 26);
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    material = new THREE.SpriteMaterial({ map, depthTest: false, sizeAttenuation: false, transparent: true });
    numberMaterials.set(index, material);
  }
  return material;
}

function sizeNumbers(entry) {
  const height = (NUMBER_PX * 2 * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(view.clientHeight, 1);
  for (const sprite of entry.numbers.children) sprite.scale.set(height * 2, height, 1);
}

function updateNumbers(entry) {
  const { numbers, out } = entry;
  const count = out ? out.joints.length / 3 : 0;
  while (numbers.children.length > count) numbers.remove(numbers.children[numbers.children.length - 1]);
  while (numbers.children.length < count) {
    const sprite = new THREE.Sprite();
    sprite.center.set(-0.05, 0.5); // to the right of the joint
    sprite.renderOrder = 3;
    numbers.add(sprite);
  }
  numbers.children.forEach((sprite, j) => {
    sprite.material = numberMaterial(j);
    sprite.position.fromArray(out.joints, j * 3);
  });
  sizeNumbers(entry);
}

function resize() {
  const { clientWidth: w, clientHeight: h } = view;
  if (w === 0 || h === 0) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  for (const e of entries) {
    sizeTag(e.tag);
    sizeNumbers(e);
  }
}
new ResizeObserver(resize).observe(view);
resize();
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// --- Display options ---------------------------------------------------------------------
const opts = {
  wire: document.getElementById("opt-wire"),
  skel: document.getElementById("opt-skel"),
  numbers: document.getElementById("opt-numbers"),
  axes: document.getElementById("opt-axes"),
  frames: document.getElementById("opt-frames"),
  labels: document.getElementById("opt-labels"),
  flat: document.getElementById("opt-flat"),
  grid: document.getElementById("opt-grid"),
};
for (const el of Object.values(opts)) {
  el.addEventListener("change", () => {
    entries.forEach(refreshDisplay);
    axes.visible = opts.axes.checked;
    grid.visible = opts.grid.checked;
  });
}

// --- Keypoints ---------------------------------------------------------------------------
// One look for the joints of every model: the marker, its size (CSS pixels) and its colour
// (that of the skeleton in the theme, until one is chosen). Kept between visits.
const KEYPOINT_KEY = "hand2hand-keypoints";
const KEYPOINT_DEFAULTS = { shape: "square", size: 5, color: null };
// Each marker is drawn in white on a square canvas of side 1; the square needs no image.
const KEYPOINT_SHAPES = {
  square: null,
  circle(ctx) { ctx.arc(0.5, 0.5, 0.5, 0, Math.PI * 2); ctx.fill(); },
  diamond(ctx) { path(ctx, [[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]]); ctx.fill(); },
  triangle(ctx) { path(ctx, [[0.5, 0.04], [1, 0.92], [0, 0.92]]); ctx.fill(); },
  ring(ctx) { ctx.lineWidth = 0.2; ctx.arc(0.5, 0.5, 0.4, 0, Math.PI * 2); ctx.stroke(); },
  cross(ctx) { ctx.lineWidth = 0.22; lines(ctx, [[0.1, 0.1, 0.9, 0.9], [0.9, 0.1, 0.1, 0.9]]); },
  plus(ctx) { ctx.lineWidth = 0.22; lines(ctx, [[0.5, 0, 0.5, 1], [0, 0.5, 1, 0.5]]); },
};

function path(ctx, points) {
  points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}

function lines(ctx, segments) {
  for (const [x0, y0, x1, y1] of segments) {
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
  }
  ctx.stroke();
}

const keypointMaps = new Map(); // shape -> texture
function keypointMap(shape) {
  const draw = KEYPOINT_SHAPES[shape];
  if (!draw) return null;
  if (!keypointMaps.has(shape)) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext("2d");
    ctx.scale(canvas.width, canvas.height);
    ctx.fillStyle = ctx.strokeStyle = "#fff";
    ctx.beginPath();
    draw(ctx);
    keypointMaps.set(shape, new THREE.CanvasTexture(canvas));
  }
  return keypointMaps.get(shape);
}

const keypoints = { ...KEYPOINT_DEFAULTS };
try {
  const saved = JSON.parse(localStorage.getItem(KEYPOINT_KEY) ?? "{}");
  if (saved.shape in KEYPOINT_SHAPES) keypoints.shape = saved.shape;
  if (saved.size >= 2 && saved.size <= 20) keypoints.size = saved.size;
  if (/^#[0-9a-f]{6}$/i.test(saved.color ?? "")) keypoints.color = saved.color;
} catch {
  // not what this page wrote: the defaults
}
const keypointInputs = {
  shape: document.getElementById("kp-shape"),
  size: document.getElementById("kp-size"),
  sizeOut: document.getElementById("kp-size-out"),
  color: document.getElementById("kp-color"),
  reset: document.getElementById("kp-reset"),
};

/** Draw the joints, and the controls, as `keypoints` says. */
function applyKeypoints() {
  const { shape, size, color } = keypoints;
  const map = keypointMap(shape);
  if (jointMaterial.map !== map) {
    jointMaterial.map = map;
    jointMaterial.needsUpdate = true;
  }
  jointMaterial.size = size;
  jointMaterial.color.set(color ?? cssVar("--skeleton"));
  const inputs = keypointInputs;
  inputs.shape.value = shape;
  inputs.size.value = size;
  inputs.size.style.setProperty("--from", "0%");
  inputs.size.style.setProperty("--to", `${((size - 2) / 18) * 100}%`);
  inputs.sizeOut.textContent = `${size} px`;
  inputs.color.value = `#${jointMaterial.color.getHexString()}`;
  inputs.reset.disabled = Object.keys(KEYPOINT_DEFAULTS).every((k) => keypoints[k] === KEYPOINT_DEFAULTS[k]);
}

function setKeypoints(changes) {
  Object.assign(keypoints, changes);
  localStorage.setItem(KEYPOINT_KEY, JSON.stringify(keypoints));
  applyKeypoints();
}
keypointInputs.shape.addEventListener("change", () => setKeypoints({ shape: keypointInputs.shape.value }));
keypointInputs.size.addEventListener("input", () => setKeypoints({ size: Number(keypointInputs.size.value) }));
keypointInputs.color.addEventListener("input", () => setKeypoints({ color: keypointInputs.color.value }));
keypointInputs.reset.addEventListener("click", () => setKeypoints(KEYPOINT_DEFAULTS));

// --- Loaded models ---------------------------------------------------------------------
const instancesEl = document.getElementById("instances");
let colorIndex = 0;

function addInstance(instance, variantId) {
  const color = COLORS[colorIndex++ % COLORS.length];
  const group = new THREE.Group();
  const content = new THREE.Group(); // shifted so that the model's origin is at the group origin
  group.add(content);
  const mesh = new THREE.Mesh(
    new THREE.BufferGeometry(),
    new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.0, side: THREE.DoubleSide }),
  );
  const lineMaterial = new THREE.LineBasicMaterial({ color: cssVar("--skeleton"), depthTest: false, transparent: true });
  const joints = new THREE.Points(new THREE.BufferGeometry(), jointMaterial);
  const bones = new THREE.LineSegments(new THREE.BufferGeometry(), lineMaterial);
  joints.renderOrder = bones.renderOrder = 1;
  const numbers = new THREE.Group(); // one sprite per joint, filled by updateNumbers()
  content.add(mesh, joints, bones, numbers);
  // The model's own coordinate frame, drawn at the displayed origin (the wrist for
  // hands). It rotates with the model, so in the Palm/Back views it shows how the
  // model's axes are oriented.
  const frame = makeAxes(0.04, ["x", "y", "z"], { labelSize: 0.028, overlay: true });
  group.add(frame);
  scene.add(group);
  // Not part of the group: it stays upright and is placed under the model by layout().
  const tag = new THREE.Sprite(new THREE.SpriteMaterial({ depthTest: false, sizeAttenuation: false, transparent: true }));
  tag.center.set(0.5, 1);
  tag.renderOrder = 4;
  scene.add(tag);

  const entry = {
    instance, variantId, group, content, mesh, joints, bones, numbers, frame, tag, lineMaterial, color,
    el: null, sync: null, orientAs: null,
  };
  instance.onChange = () => update(entry);
  entries.push(entry);
  drawModelLabel(entry);
  entry.el = buildPanel(entry);
  instancesEl.appendChild(entry.el);
  update(entry);
  orient(entry);
  layout();
  emit("list");
  return entry;
}

function update(entry) {
  const out = entry.instance.forward();
  entry.out = out;
  const { mesh, joints, bones, content } = entry;
  setSurface(mesh, out);
  const o = out.origin ?? [0, 0, 0];
  content.position.set(-o[0], -o[1], -o[2]);

  joints.geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(out.joints), 3));
  const seg = [];
  out.parents.forEach((p, j) => {
    if (p < 0) return;
    seg.push(...out.joints.subarray(p * 3, p * 3 + 3), ...out.joints.subarray(j * 3, j * 3 + 3));
  });
  bones.geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(seg), 3));
  // Culling uses the bounding spheres, which are not updated with the positions.
  joints.geometry.computeBoundingSphere();
  bones.geometry.computeBoundingSphere();
  const status = entry.el?.querySelector(".status");
  if (status) {
    status.textContent = entry.instance.status ?? "";
    status.hidden = !entry.instance.status;
  }
  const info = entry.el?.querySelector(".mesh-info");
  if (info) {
    const n = (x) => x.toLocaleString("en-US");
    info.textContent = `${n(out.vertices.length / 3)} vertices · ${n(out.faces.length / 3)} faces · `
      + `${n(out.joints.length / 3)} joints`;
  }
  refreshDisplay(entry);
  placeTags();
  emit("update", entry);
}

function refreshDisplay(entry) {
  const material = baseMaterial(entry.mesh);
  material.wireframe = opts.wire.checked;
  // Flat: one normal per triangle, so the raw faces are visible; smooth: interpolated
  // vertex normals. The geometry is the same in both.
  if (material.flatShading !== opts.flat.checked) {
    material.flatShading = opts.flat.checked;
    material.needsUpdate = true;
  }
  syncLayers(entry.mesh);
  entry.joints.visible = entry.bones.visible = opts.skel.checked;
  entry.numbers.visible = opts.numbers.checked;
  if (entry.numbers.visible) updateNumbers(entry);
  entry.frame.visible = opts.frames.checked;
  entry.tag.visible = opts.labels.checked;
}

/** Place models side by side along x, using their current (rotated) extents. */
function layout() {
  const extents = entries.map((e) => {
    e.group.position.x = 0;
    e.group.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(e.mesh);
    return box.isEmpty() ? [0, 0.2] : [box.min.x, box.max.x];
  });
  const widths = extents.map(([lo, hi]) => hi - lo);
  const total = widths.reduce((a, b) => a + b, 0) + GAP * Math.max(entries.length - 1, 0);
  let x = -total / 2;
  entries.forEach((e, i) => {
    e.group.position.x = x - extents[i][0];
    x += widths[i] + GAP;
  });
  updateGrid();
}

function updateGrid() {
  const box = new THREE.Box3();
  for (const e of entries) {
    e.group.updateMatrixWorld(true);
    box.expandByObject(e.mesh);
  }
  gridY = box.isEmpty() ? -0.15 : box.min.y - 0.02;
  grid.position.y = gridY;
  axes.position.y = gridY;
  placeTags();
}

// Tags sit in one row under the lowest model, each centred under its model.
function placeTags() {
  const boxes = entries.map((e) => {
    e.group.updateMatrixWorld(true);
    return new THREE.Box3().setFromObject(e.mesh);
  });
  const y = Math.min(...boxes.filter((b) => !b.isEmpty()).map((b) => b.min.y)) - 0.012;
  entries.forEach((e, i) => {
    const b = boxes[i];
    if (!b.isEmpty()) e.tag.position.set((b.min.x + b.max.x) / 2, y, (b.min.z + b.max.z) / 2);
  });
}

function removeInstance(entry) {
  scene.remove(entry.group, entry.tag);
  entry.tag.material.map?.dispose();
  entry.tag.material.dispose();
  entry.numbers.clear(); // their materials are shared with the other models
  entry.group.traverse((o) => {
    o.geometry?.dispose();
    if (o === entry.mesh) disposeMaterials(o);
    else if (o !== entry.joints) o.material?.dispose(); // the joints share their material
  });
  entry.el.remove();
  entries.splice(entries.indexOf(entry), 1);
  document.querySelector(`[data-variant="${entry.variantId}"]`)?.setAttribute("aria-pressed", "false");
  for (const e of entries) if (e.orientAs === entry) e.orientAs = null;
  layout();
  emit("list");
}

// --- Views -----------------------------------------------------------------------------
// "palm" (default) / "back" rotate each hand so that its palm (or back) faces the camera
// with the fingers pointing up; "original" keeps each model's own orientation. The
// rotation is taken when the view is chosen (or the model is shown), so pose sliders
// still move the hand afterwards.
let currentView = "palm";

function orient(entry) {
  // A model that follows another one (see `viewer.orientAs`) is turned like it.
  if (entry.orientAs) {
    entry.group.quaternion.copy(entry.orientAs.group.quaternion);
    return;
  }
  const frame = currentView !== "original" && entry.out && entry.instance.palmFrame?.(entry.out.joints);
  if (!frame) {
    entry.group.quaternion.identity();
    return;
  }
  const z = new THREE.Vector3(...frame.normal).normalize();
  if (currentView === "back") z.negate();
  const y = new THREE.Vector3(...frame.up);
  y.addScaledVector(z, -y.dot(z)).normalize();
  const x = new THREE.Vector3().crossVectors(y, z);
  entry.group.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z)).invert();
}

function setView(kind) {
  currentView = kind;
  for (const button of document.querySelectorAll("[data-view]")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === kind));
  }
  entries.forEach(orient);
  layout();
  frameAll();
}

// --- Screenshot of the 3D view (canvas only, without the overlaid hint) -------------------
document.getElementById("screenshot").addEventListener("click", () => {
  renderer.render(scene, camera); // the drawing buffer is only valid right after a render
  const link = document.createElement("a");
  link.href = renderer.domElement.toDataURL("image/png");
  link.download = `hand2hand-${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}.png`;
  link.click();
});

// --- Resizable side panel ----------------------------------------------------------------
{
  const panel = document.getElementById("panel");
  const handle = document.getElementById("panel-resize");
  const saved = Number(localStorage.getItem("hand2hand-panel-width"));
  if (saved) panel.style.width = `${saved}px`;
  handle.addEventListener("pointerdown", (e) => {
    handle.setPointerCapture(e.pointerId);
    document.body.classList.add("resizing");
    const move = (ev) => {
      const w = Math.min(Math.max(ev.clientX, 300), window.innerWidth * 0.7);
      panel.style.width = `${w}px`;
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      document.body.classList.remove("resizing");
      localStorage.setItem("hand2hand-panel-width", String(parseInt(panel.style.width, 10)));
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up, { once: true });
  });
  handle.addEventListener("dblclick", () => {
    panel.style.width = "";
    localStorage.removeItem("hand2hand-panel-width");
  });
}

// --- Selecting a model in the 3D view shows its panel ------------------------------------
const raycaster = new THREE.Raycaster();
let pointerDown = null;
renderer.domElement.addEventListener("pointerdown", (e) => { pointerDown = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointerup", (e) => {
  if (!pointerDown || Math.hypot(e.clientX - pointerDown[0], e.clientY - pointerDown[1]) > 4) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1,
  );
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObjects(entries.map((x) => x.mesh), false)[0];
  const entry = hit && entries.find((x) => x.mesh === hit.object);
  if (entry) selectEntry(entry);
});

function selectEntry(entry) {
  for (const e of entries) e.el.classList.toggle("selected", e === entry);
  entry.el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function frameAll() {
  const box = new THREE.Box3();
  for (const e of entries) {
    e.group.updateMatrixWorld(true);
    box.expandByObject(e.mesh);
  }
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const dist = Math.max(size.x / camera.aspect, size.y, 0.15) / (2 * Math.tan((camera.fov * Math.PI) / 360));
  controls.target.copy(center);
  camera.position.set(center.x, center.y, center.z + dist * 1.25 + size.z / 2);
  controls.update();
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => setView(button.dataset.view));
}

// --- Parameter panel ---------------------------------------------------------------------
function buildPanel(entry) {
  const { instance } = entry;
  const { adapter } = instance;
  const el = document.createElement("article");
  el.className = "card instance";
  el.innerHTML = `
    <header class="card-head">
      <span class="swatch" style="--swatch:#${entry.color.toString(16).padStart(6, "0")}"></span>
      <h3>${instance.label}</h3>
      <button class="icon-btn" data-act="reset" title="Reset parameters" aria-label="Reset parameters">↺</button>
      <button class="icon-btn" data-act="remove" title="Hide" aria-label="Hide">✕</button>
    </header>
    <p class="meta">${adapter.license}</p>
    <p class="meta mesh-info"></p>
    <div class="appearance">
      <label class="color-field" title="Mesh color"><input type="color" value="#${entry.color.toString(16).padStart(6, "0")}" aria-label="Mesh color"></label>
      <span class="appearance-label">Opacity</span>
      <input type="range" class="opacity" min="0.1" max="1" step="0.05" value="1" aria-label="Opacity">
      <output class="opacity-out">100%</output>
    </div>
    <p class="status" hidden></p>
    <p class="meta locked-note" hidden></p>
    <div class="params"></div>`;
  const paramsEl = el.querySelector(".params");
  const colorInput = el.querySelector('input[type="color"]');
  colorInput.addEventListener("input", () => {
    baseMaterial(entry.mesh).color.set(colorInput.value);
    syncLayers(entry.mesh);
    drawModelLabel(entry);
    el.querySelector(".swatch").style.setProperty("--swatch", colorInput.value);
  });
  const opacity = el.querySelector(".opacity");
  const setOpacity = () => {
    const v = Number(opacity.value);
    const material = baseMaterial(entry.mesh);
    const transparent = v < 1;
    if (material.transparent !== transparent) material.needsUpdate = true;
    material.transparent = transparent;
    material.depthWrite = !transparent;
    material.opacity = v;
    syncLayers(entry.mesh);
    opacity.style.setProperty("--from", "0%");
    opacity.style.setProperty("--to", `${((v - 0.1) / 0.9) * 100}%`);
    el.querySelector(".opacity-out").textContent = `${Math.round(v * 100)}%`;
  };
  opacity.addEventListener("input", setOpacity);
  opacity.addEventListener("dblclick", () => { opacity.value = "1"; setOpacity(); });
  setOpacity();

  const defaults = structuredClone(instance.params);
  const syncs = [];
  const conditional = [];
  const refreshVisibility = () => {
    for (const [node, when] of conditional) node.hidden = !when(instance.params);
  };
  const changed = () => { refreshVisibility(); update(entry); };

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
      node = buildSliderGroup(spec, instance.params, defaults, syncs, conditional, () => update(entry));
    }
    if (spec.when) conditional.push([node, spec.when]);
    paramsEl.appendChild(node);
  }
  syncs.forEach((sync) => sync());
  refreshVisibility();
  // After the parameters were written from outside the panel.
  entry.sync = () => { syncs.forEach((sync) => sync()); refreshVisibility(); };

  el.querySelector('[data-act="reset"]').addEventListener("click", () => {
    for (const [key, value] of Object.entries(structuredClone(defaults))) {
      if (ArrayBuffer.isView(value)) instance.params[key].set(value);
      else instance.params[key] = value;
    }
    syncs.forEach((sync) => sync());
    changed();
  });
  el.querySelector('[data-act="remove"]').addEventListener("click", () => removeInstance(entry));
  // While something else sets the parameters (see `viewer.lock`), their controls are folded
  // away; the colour and the opacity stay.
  entry.lock = (reason) => {
    const locked = Boolean(reason);
    paramsEl.hidden = locked;
    paramsEl.inert = locked;
    el.querySelector('[data-act="reset"]').disabled = locked;
    const note = el.querySelector(".locked-note");
    note.textContent = reason ?? "";
    note.hidden = !locked;
  };
  return el;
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
    const zero = ((Math.min(Math.max(0, lo), hi) - lo) / (hi - lo)) * 100;
    const sync = () => {
      range.value = values[k];
      output.textContent = Number(values[k]).toFixed(2).replace(/^-(0\.00)$/, "$1");
      const pos = ((values[k] - lo) / (hi - lo)) * 100;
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

// --- Supported models and their files -------------------------------------------------------
// serve.py lists the files of the model directory in models/index.json. On a plain static
// host the list is missing and every model is shown as not found.
async function listModelFiles() {
  try {
    const res = await fetch(`${MODEL_DIR}index.json`);
    return res.ok ? await res.json() : [];
  } catch {
    return [];
  }
}

const openFile = (path) => new UrlSource(MODEL_DIR + path.split("/").map(encodeURIComponent).join("/"));
const variantButtons = new Map();

async function toggleVariant(adapter, variant, button) {
  const id = `${adapter.id}:${variant.key}`;
  const existing = entries.find((e) => e.variantId === id);
  if (existing) {
    removeInstance(existing);
    return;
  }
  button.disabled = true;
  button.classList.add("loading");
  try {
    const instance = await adapter.load(variant, openFile);
    addInstance(instance, id);
    button.setAttribute("aria-pressed", "true");
    frameAll();
  } catch (err) {
    showError(`${adapter.name} ${variant.label}: ${err.message}`);
  } finally {
    button.disabled = false;
    button.classList.remove("loading");
  }
}

// Headings of the list, by the `group` of the adapters. Models without files come last.
const MODEL_GROUPS = [["hand", "Hands"], ["body", "Bodies"], ["missing", "Not found"]];
const GROUPS_KEY = "hand2hand-model-groups"; // which groups are open

function buildModelGroup(key, title, count, saved) {
  const group = document.createElement("details");
  group.className = "model-group";
  group.open = saved[key] ?? key !== "missing";
  group.innerHTML = `<summary><span class="chev" aria-hidden="true"></span><span>${title}</span>
    <span class="count">${count}</span></summary><div class="model-rows"></div>`;
  group.addEventListener("toggle", () => {
    saved[key] = group.open;
    localStorage.setItem(GROUPS_KEY, JSON.stringify(saved));
  });
  return group;
}

function buildModelRow(adapter, variants) {
  const row = document.createElement("div");
  row.className = "model";
  row.innerHTML = `<a href="${adapter.url}" target="_blank" rel="noopener" title="Official page">${adapter.name}</a>`;
  if (!variants.length) {
    row.classList.add("missing");
    row.insertAdjacentHTML("beforeend",
      `<p class="hint">${adapter.hint ?? `Place ${adapter.requirements} in <code>models/</code>.`}</p>`);
    return row;
  }
  const chips = document.createElement("div");
  chips.className = "chips";
  for (const variant of variants) {
    const button = document.createElement("button");
    button.className = "chip";
    button.textContent = variant.label;
    button.dataset.variant = `${adapter.id}:${variant.key}`;
    button.setAttribute("aria-label", `${adapter.name} ${variant.label}`);
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => toggleVariant(adapter, variant, button));
    variantButtons.set(button.dataset.variant, button);
    chips.appendChild(button);
  }
  row.appendChild(chips);
  return row;
}

async function buildModelList() {
  const paths = await listModelFiles();
  const list = document.getElementById("models");
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(GROUPS_KEY)) ?? {};
  } catch { /* not ours: start again */ }
  const models = MODELS.map((adapter) => {
    const variants = adapter.variants(paths);
    return { adapter, variants, group: variants.length ? adapter.group : "missing" };
  });
  for (const [key, title] of MODEL_GROUPS) {
    const members = models.filter((m) => m.group === key);
    if (!members.length) continue;
    const group = buildModelGroup(key, title, members.length, saved);
    group.querySelector(".model-rows").append(...members.map((m) => buildModelRow(m.adapter, m.variants)));
    list.appendChild(group);
  }
}

function showError(message) {
  const p = document.createElement("p");
  p.className = "error";
  p.textContent = message;
  instancesEl.prepend(p);
  setTimeout(() => p.remove(), 8000);
}

// --- Plugins -----------------------------------------------------------------------------------
// Optional controls from the extensions of serve.py: /plugins.json lists modules, each
// exporting `install(viewer)`. On a plain static host there is no list and nothing is added.
const listeners = { update: [], list: [] };

function emit(event, ...args) {
  for (const fn of listeners[event]) fn(...args);
}

const viewer = {
  entries, // the shown models, in the order in which they were shown
  slot: document.getElementById("plugins"), // where a plugin puts its controls
  query: new URLSearchParams(location.search),
  /** "update": a model was evaluated again (entry); "list": a model was shown or hidden. */
  on(event, fn) { listeners[event].push(fn); },
  /** Redraw a model, and its sliders, after writing its `instance.params`. */
  refresh(entry) {
    entry.sync?.();
    update(entry);
  },
  /** Fold the parameters of a model away and say why (null: show them again). */
  lock(entry, reason) {
    entry.lock?.(reason);
  },
  /** Turn `entry` like `other` from now on (null: by itself again, at the next view). */
  orientAs(entry, other) {
    entry.orientAs = other;
    if (other) orient(entry);
  },
  layout,
};

async function loadPlugins() {
  let urls = [];
  try {
    const res = await fetch("plugins.json");
    if (res.ok) urls = await res.json();
  } catch {
    return; // not served by serve.py
  }
  for (const url of urls) {
    try {
      await (await import(url)).install(viewer);
    } catch (err) {
      console.warn(`Plugin ${url} was not loaded:`, err);
    }
  }
}

// --- Start -------------------------------------------------------------------------------------
applyTheme(new URLSearchParams(location.search).get("theme")
  ?? localStorage.getItem("hand2hand-theme")
  ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
document.getElementById("theme").addEventListener("click", () => {
  applyTheme(root.dataset.theme === "dark" ? "light" : "dark");
});

// The shown models are remembered, and shown again the next time (in the same order).
const SHOWN_KEY = "hand2hand-shown";
let restoring = true; // until the models of the start are shown: nothing is remembered yet
listeners.list.push(() => {
  if (!restoring) localStorage.setItem(SHOWN_KEY, entries.map((e) => e.variantId).join(","));
});

// `?show=mano:right,mhr:right-hand` opens variants on start (`?show=` none; without it, the
// models that were shown last); `?view=palm|back` sets the view;
// `?numbers=1` shows the joint numbers. Plugins read their own (e.g. `?match=1`).
const query = new URLSearchParams(location.search);
opts.numbers.checked = query.get("numbers") === "1";
Promise.all([buildModelList(), loadPlugins()]).then(async () => {
  const shown = query.get("show") ?? localStorage.getItem(SHOWN_KEY) ?? "";
  for (const id of shown.split(",").filter(Boolean)) {
    const button = variantButtons.get(id);
    if (!button) continue;
    button.click();
    await new Promise((resolve) => {
      const check = () => (!button.disabled ? resolve() : setTimeout(check, 50));
      check();
    });
  }
  restoring = false;
  emit("list"); // remember what is shown now
  if (query.get("view")) setView(query.get("view"));
});
