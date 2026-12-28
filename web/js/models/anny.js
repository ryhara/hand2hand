// Anny (NAVER LABS Europe): hand and body.
// https://github.com/naver/anny
//
// Like SOMA-X, Anny is not computed here: it is evaluated by the official `anny` package
// on the local server (web/anny/serve.py, which needs `hand2hand[anny]`). This adapter
// sends the parameters and shows the mesh that comes back, so the mesh follows the sliders
// with a short delay. Without that server extension the model is listed as not found.
//
// Every parameter of `anny` has a slider: the phenotypes (age, gender, height, ...), the
// local changes that act on the part and, for the body, the facial actions.
import { palmFrameFromJoints } from "../geometry.js";

const MARKER = "@anny/server"; // listed by the server among the model files
const API = "/anny/api/";
const AXES = ["x", "y", "z"];
const VARIANTS = [
  { key: "left-hand", label: "Left hand", part: "hand", side: "left" },
  { key: "right-hand", label: "Right hand", part: "hand", side: "right" },
  { key: "body", label: "Body", part: "body", side: null },
];
// Anny stands along +z and faces -y: the body is shown upright, turned about x.
const UPRIGHT = [-Math.PI / 2, 0, 0];

async function post(action, body) {
  const res = await fetch(API + action, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.error ?? `Anny server: ${res.status}`);
  }
  return res;
}

/** "l-hand-fingers-length-incr" -> "hand": the part of the body a local change acts on. */
function region(label) {
  return label.replace(/^[lr]-/, "").split("-")[0];
}

const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);

export const ANNY = {
  id: "anny",
  name: "Anny",
  group: "body",
  url: "https://github.com/naver/anny",
  license: "Apache-2.0 (code), CC0 (assets) · © NAVER",
  requirements: "nothing",
  // Shown instead of the files to place when the model is not available.
  hint: "Needs the <code>anny</code> package on the local server: <code>pip install \"hand2hand[anny]\"</code>.",

  variants(paths) {
    if (!paths.includes(MARKER)) return [];
    return VARIANTS.map((v) => ({ ...v, files: {} }));
  },

  // The first time, `anny` assembles the model from its assets: up to a few minutes.
  async load(variant) {
    const info = await (await post("model", { part: variant.part, side: variant.side })).json();
    const instance = new AnnyInstance(variant, info);
    await instance.refresh();
    return instance;
  },
};

class AnnyInstance {
  #shown = null; // key of the parameters that `out` was computed for
  #wanted = null; // key and request of the newest parameters
  #busy = false;

  constructor(variant, info) {
    this.adapter = ANNY;
    this.part = variant.part;
    this.side = variant.side;
    this.label = `Anny · ${variant.label}`;
    this.info = info;
    this.jointNames = info.joint_names;
    this.numJoints = info.joint_names.length;
    this.numVertices = info.num_vertices;
    this.faces = Uint32Array.from(info.faces);
    this.parents = Int32Array.from(info.parents);
    this.poseKey = this.part === "hand" ? "handPose" : "bodyPose";
    this.params = {
      phenotype: new Float64Array(info.phenotype_labels.length).fill(0.5),
      localChanges: new Float64Array(info.local_change_labels.length),
      facialActions: new Float64Array(info.facial_action_labels.length),
      globalOrient: Float64Array.from(this.part === "body" ? UPRIGHT : [0, 0, 0]),
      [this.poseKey]: new Float64Array(info.pose_size),
    };
    this.status = "";
    this.out = null;
    this.onChange = null;
  }

  paramSpec() {
    const { info } = this;
    const specs = [{
      key: "phenotype", label: "Shape (phenotype)", size: info.phenotype_labels.length,
      min: info.phenotype_ranges.map((r) => r[0]), max: info.phenotype_ranges.map((r) => r[1]),
      step: 0.01, labels: info.phenotype_labels.map(capitalize), open: true,
    }];

    // The local changes that move this part, grouped by where they act.
    const used = info.local_change_labels
      .map((label, i) => ({ label, i }))
      .filter(({ i }) => info.local_changes_in_use[i]);
    const regions = [...new Set(used.map(({ label }) => region(label)))];
    used.sort((a, b) => regions.indexOf(region(a.label)) - regions.indexOf(region(b.label)));
    if (used.length) {
      const sections = [];
      used.forEach(({ label }, k) => {
        const name = capitalize(region(label));
        if (sections.at(-1)?.label === name) sections.at(-1).end = k + 1;
        else sections.push({ label: name, start: k, end: k + 1 });
      });
      specs.push({
        key: "localChanges", label: "Shape (local changes)", size: used.length,
        indices: used.map(({ i }) => i), min: -1, max: 1, step: 0.01,
        labels: used.map(({ label }) => label.replace(/-/g, " ")), sections,
      });
    }
    if (info.facial_action_labels.length) {
      specs.push({
        key: "facialActions", label: "Facial actions", size: info.facial_action_labels.length,
        min: 0, max: 1, step: 0.01, labels: info.facial_action_labels,
      });
    }
    specs.push(
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
      {
        key: this.poseKey, label: `${this.part === "hand" ? "Hand" : "Body"} pose (axis-angle)`,
        size: info.pose_size, min: -Math.PI / 2, max: Math.PI / 2, step: 0.01,
        labels: this.jointNames.slice(1).flatMap((n) => AXES.map((a) => `${n} ${a}`)),
      },
    );
    return specs;
  }

  #request(params) {
    return {
      part: this.part, side: this.side, phenotype: Array.from(params.phenotype),
      local_changes: Array.from(params.localChanges), facial_actions: Array.from(params.facialActions),
      pose: Array.from(params[this.poseKey]), global_orient: Array.from(params.globalOrient),
    };
  }

  /** Ask the server for the mesh of `params` and wait for it. */
  async refresh(params = this.params) {
    const request = this.#request(params);
    await this.#fetch(JSON.stringify(request), request);
  }

  async #fetch(key, request) {
    const data = new Float32Array(await (await post("forward", request)).arrayBuffer());
    const split = this.numJoints * 3;
    const joints = Float64Array.from(data.subarray(0, split));
    const out = { vertices: Float64Array.from(data.subarray(split)), joints, faces: this.faces, parents: this.parents };
    if (this.part === "hand") out.origin = [joints[0], joints[1], joints[2]]; // the wrist
    this.out = out;
    this.#shown = key;
  }

  /** The newest mesh that the server has returned; a newer one is requested if needed. */
  forward(params = this.params) {
    const request = this.#request(params);
    const key = JSON.stringify(request);
    if (key !== this.#shown && key !== this.#wanted?.key) {
      this.#wanted = { key, request };
      if (!this.#busy) this.#run();
    }
    return this.out;
  }

  async #run() {
    this.#busy = true;
    try {
      while (this.#wanted && this.#wanted.key !== this.#shown) {
        const { key, request } = this.#wanted;
        try {
          await this.#fetch(key, request);
        } catch (err) {
          console.error(err);
          this.#shown = key; // do not ask again for the same parameters
        }
        this.onChange?.();
      }
    } finally {
      this.#busy = false;
    }
  }

  palmFrame(joints) {
    if (this.part !== "hand") return null;
    const letter = this.side === "right" ? "R" : "L";
    const at = (name) => this.jointNames.indexOf(`${name}.${letter}`);
    return palmFrameFromJoints(
      joints, { wrist: at("wrist"), index: at("finger2-1"), middle: at("finger3-1"), pinky: at("finger5-1") }, this.side,
    );
  }
}
