// SOMA-X (NVIDIA): hand and body.
// https://github.com/NVlabs/SOMA-X
//
// Unlike the other models, SOMA-X is not computed here: it is evaluated by the official
// `soma` package on the local server (web/soma/serve.py, which needs `hand2hand[soma]`).
// This adapter sends the parameters and shows the mesh that comes back, so the mesh
// follows the sliders with a short delay. Without that server extension the model is
// listed as not found.
import { palmFrameFromJoints } from "../geometry.js";

const MARKER = "@soma/server"; // listed by the server among the model files
const API = "/soma/api/";
const AXES = ["x", "y", "z"];
const FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"];
const BODY_BETAS = 16; // of 128: the others stay at zero
const VARIANTS = [
  { key: "left-hand", label: "Left hand", part: "hand", side: "left" },
  { key: "right-hand", label: "Right hand", part: "hand", side: "right" },
  { key: "body", label: "Body", part: "body", side: null },
];

async function post(action, body) {
  const res = await fetch(API + action, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.error ?? `SOMA-X server: ${res.status}`);
  }
  return res;
}

export const SOMAX = {
  id: "soma",
  name: "SOMA-X",
  group: "body",
  url: "https://github.com/NVlabs/SOMA-X",
  license: "Apache-2.0 · © NVIDIA",
  requirements: "nothing",
  // Shown instead of the files to place when the model is not available.
  hint: "Needs the <code>soma</code> package on the local server: <code>pip install \"hand2hand[soma]\"</code>.",

  variants(paths) {
    if (!paths.includes(MARKER)) return [];
    return VARIANTS.map((v) => ({ ...v, files: {} }));
  },

  async load(variant) {
    const info = await (await post("model", { part: variant.part, side: variant.side })).json();
    const instance = new SomaInstance(variant, info);
    await instance.refresh();
    return instance;
  },
};

class SomaInstance {
  #shown = null; // key of the parameters that `out` was computed for
  #wanted = null; // key and request of the newest parameters
  #busy = false;

  constructor(variant, info) {
    this.adapter = SOMAX;
    this.part = variant.part;
    this.side = variant.side;
    this.label = `SOMA-X · ${variant.label}`;
    this.jointNames = info.joint_names;
    this.numJoints = info.joint_names.length;
    this.numVertices = info.num_vertices;
    this.faces = Uint32Array.from(info.faces);
    this.parents = Int32Array.from(info.parents);
    this.poseKey = this.part === "hand" ? "handPose" : "bodyPose";
    this.params = {
      betas: new Float64Array(this.part === "hand" ? info.num_betas : BODY_BETAS),
      globalOrient: new Float64Array(3),
      [this.poseKey]: new Float64Array(info.pose_size),
    };
    this.identity = "soma"; // the model that the shape comes from
    this.gender = null; // of that model, for a body
    this.status = "";
    this.out = null;
    this.onChange = null;
  }

  /**
   * Take the shape from another model (`"mano"`, `"smpl"`, `"smplx"`), as the official
   * conversion does, or from SOMA-X itself (`"soma"`). The betas then are those of that
   * model and start at zero. Resolves to whether anything changed.
   */
  async setIdentity(identity = "soma", gender = null) {
    if (identity === "soma" || this.part === "hand") gender = null;
    if (identity === this.identity && gender === this.gender) return false;
    const info = await (await post("model", { part: this.part, side: this.side, identity, gender })).json();
    this.identity = identity;
    this.gender = gender;
    const own = identity === "soma";
    this.params.betas = new Float64Array(own && this.part === "body" ? BODY_BETAS : info.num_betas);
    this.status = own ? "" : `The shape is that of ${identity.toUpperCase()}: these are its betas.`;
    await this.refresh();
    return true;
  }

  paramSpec() {
    const joints = this.jointNames.slice(1);
    const pose = {
      key: this.poseKey, label: `${this.part === "hand" ? "Hand" : "Body"} pose (axis-angle)`,
      size: this.params[this.poseKey].length, min: -Math.PI / 2, max: Math.PI / 2, step: 0.01,
      labels: joints.flatMap((n) => AXES.map((a) => `${n.replace("_", " ")} ${a}`)),
    };
    if (this.part === "hand") {
      // The thumb has four joints (three and the tip), the other fingers five.
      let start = 0;
      pose.sections = FINGERS.map((label, f) => {
        const size = (f === 0 ? 4 : 5) * 3;
        start += size;
        return { label, start: start - size, end: start };
      });
    }
    return [
      { key: "betas", label: this.identity === "soma" ? "Shape (identity)" : "Shape (betas of the source model)", size: this.params.betas.length, min: -3, max: 3, step: 0.01, open: true },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
      pose,
    ];
  }

  #request(params) {
    return {
      part: this.part, side: this.side, identity: this.identity, gender: this.gender, betas: Array.from(params.betas),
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
    const at = (name) => this.jointNames.indexOf(name);
    return palmFrameFromJoints(
      joints, { wrist: 0, index: at("index2"), middle: at("middle2"), pinky: at("pinky2") }, this.side,
    );
  }
}
