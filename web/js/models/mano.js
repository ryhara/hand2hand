// MANO (Romero et al., SIGGRAPH Asia 2017). https://mano.is.tue.mpg.de/
import { axisAngleToMatrix, palmFrameFromJoints, skin } from "../geometry.js";
import { loadPickle, toValue } from "../pickle.js";

const JOINT_NAMES = [
  "wrist",
  "index1", "index2", "index3",
  "middle1", "middle2", "middle3",
  "pinky1", "pinky2", "pinky3",
  "ring1", "ring2", "ring3",
  "thumb1", "thumb2", "thumb3",
];

const NUM_BETAS = 10;
const NUM_PCA = 45;
const AXES = ["x", "y", "z"];
// Fingers in MANO joint order; each has 3 joints (9 pose values).
const FINGERS = ["Index", "Middle", "Pinky", "Ring", "Thumb"];
// Fingertips are appended after the 16 joints, as children of the last finger joints.
const FINGERTIP_PARENTS = [3, 6, 9, 12, 15];
// Fingertip vertices of the MANO mesh (778 vertices), as in the smplx package; same finger
// order as the joints (index, middle, pinky, ring, thumb).
const MANO_VERTICES = 778;
const FINGERTIP_VERTICES = [320, 443, 671, 554, 744];

const FILE_PATTERNS = {
  left: /(^|\/)MANO_LEFT\.pkl$/i,
  right: /(^|\/)MANO_RIGHT\.pkl$/i,
};

export const MANO = {
  id: "mano",
  name: "MANO",
  group: "hand",
  url: "https://mano.is.tue.mpg.de/",
  license: "MANO license (non-commercial research only)",
  requirements: "MANO_RIGHT.pkl / MANO_LEFT.pkl (official MANO download)",

  variants(paths) {
    const out = [];
    for (const [key, label] of [["left", "Left"], ["right", "Right"]]) {
      const path = paths.find((p) => FILE_PATTERNS[key].test(p));
      if (path) out.push({ key, label, files: { model: path } });
    }
    return out;
  },

  async load(variant, open) {
    return new MANOInstance(await readMano(variant.files.model, open), variant.key);
  },
};

/** The contents of a MANO file. */
export async function readMano(path, open) {
  const data = toValue(loadPickle(await open(path).readAll()));
  if (!isManoData(data)) throw new Error(`${path} is not a MANO model`);
  return data;
}

function isManoData(data) {
  return Boolean(data?.hands_components && data.v_template && data.kintree_table
    && data.v_template.shape[0] === 778);
}

export class MANOInstance {
  /**
   * @param data contents of the MANO file, or the same with vertices added after those of MANO
   * @param options.handVertices number of vertices without the added ones
   */
  constructor(data, side, { fixLeftShapedirs = true, handVertices = data.v_template.shape[0] } = {}) {
    this.handVertices = handVertices;
    this.adapter = MANO;
    this.side = side;
    this.label = `MANO · ${side === "left" ? "Left" : "Right"}`;
    this.vTemplate = data.v_template.data;
    this.V = data.v_template.shape[0];
    this.nBetas = Math.min(NUM_BETAS, data.shapedirs.shape[2]);
    this.shapedirs = Float64Array.from(data.shapedirs.data);
    const L = data.shapedirs.shape[2];
    if (side === "left" && fixLeftShapedirs) {
      // The official left model has the x-component of its shape blend shapes flipped.
      for (let v = 0; v < this.V; v++) for (let l = 0; l < L; l++) this.shapedirs[(v * 3) * L + l] *= -1;
    }
    this.L = L;
    this.posedirs = data.posedirs.data;
    this.P = data.posedirs.shape[2];
    this.jRegressor = data.J_regressor.data;
    this.weights = data.weights.data;
    this.faces = Uint32Array.from(data.f.data);
    this.components = data.hands_components.data;
    this.handsMean = data.hands_mean.data;
    const kin = data.kintree_table.data;
    const J = data.kintree_table.shape[1];
    const idToIndex = new Map();
    for (let k = 0; k < J; k++) idToIndex.set(kin[J + k], k);
    this.parents = Int32Array.from({ length: J }, (_, k) => (k === 0 ? -1 : idToIndex.get(kin[k]) ?? -1));
    this.jointNames = JOINT_NAMES;
    this.fingertipVertexIds = this.#findFingertips();
    this.parentsWithTips = Int32Array.from([...this.parents, ...FINGERTIP_PARENTS]);

    this.params = {
      betas: new Float64Array(this.nBetas),
      poseMode: "pca",
      numPca: 12,
      pca: new Float64Array(Math.min(NUM_PCA, data.hands_components.shape[0])),
      handPose: new Float64Array(45),
      globalOrient: new Float64Array(3),
      flatHandMean: true,
    };
  }

  /**
   * Parameter groups for building the UI.
   * Slider groups: { key, label, size, min, max, step, labels?, open?, when?, rowWhen?, sections?,
   *                  indices? }
   *   min / max: numbers, or arrays with one value per slider
   *   indices: slider i edits params[key][indices[i]] (default: i)
   *   rowWhen(i, params): hides slider i unless true
   *   sections: [{ label, start, end }] sub-headings over slider ranges
   * Others: { key, label, type: "bool", note? } and { key, label, type: "select", options: [[value, text]] }
   * `when(params)` hides the item unless it returns true.
   */
  paramSpec() {
    const fingers = this.jointNames.slice(1);
    return [
      { key: "betas", label: "Shape (betas)", size: this.nBetas, min: -3, max: 3, step: 0.01, open: true },
      {
        key: "poseMode", label: "Pose", type: "select",
        options: [["pca", "PCA coefficients"], ["full", "Full (15 joints x 3, axis-angle)"]],
      },
      {
        key: "numPca", label: "PCA components", type: "select",
        options: [6, 12, 24, 45].filter((n) => n <= this.params.pca.length).map((n) => [n, String(n)]),
        when: (p) => p.poseMode === "pca",
      },
      {
        key: "pca", label: "Pose (PCA)", size: this.params.pca.length, min: -3, max: 3, step: 0.01,
        open: true, when: (p) => p.poseMode === "pca", rowWhen: (i, p) => i < p.numPca,
      },
      {
        key: "handPose", label: "Pose (axis-angle)", size: 45, min: -Math.PI / 2, max: Math.PI / 2,
        step: 0.01, open: true, when: (p) => p.poseMode === "full",
        labels: fingers.flatMap((name) => AXES.map((a) => `${name.replace(/^\D+/, "")} ${a}`)),
        sections: FINGERS.map((finger, f) => ({ label: finger, start: f * 9, end: f * 9 + 9 })),
      },
      { key: "flatHandMean", label: "Flat hand mean (zero pose = flat hand)", type: "bool" },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
    ];
  }

  /**
   * Fingertip vertices (same rule as the Python MANO): the ones in common use for the
   * MANO mesh; for any other mesh, for each last finger joint, the vertex skinned mainly
   * to it that lies furthest along the last bone in the template.
   */
  #findFingertips() {
    const { V, vTemplate, jRegressor, weights, parents } = this;
    if (this.handVertices === MANO_VERTICES) return [...FINGERTIP_VERTICES];
    const J = parents.length;
    const rest = new Float64Array(J * 3);
    for (let j = 0; j < J; j++) {
      for (let v = 0; v < V; v++) {
        const w = jRegressor[j * V + v];
        for (let c = 0; c < 3; c++) rest[j * 3 + c] += w * vTemplate[v * 3 + c];
      }
    }
    const dominant = new Int32Array(V);
    for (let v = 0; v < V; v++) {
      let best = 0;
      for (let j = 1; j < J; j++) if (weights[v * J + j] > weights[v * J + best]) best = j;
      dominant[v] = best;
    }
    return FINGERTIP_PARENTS.map((j) => {
      const p = parents[j];
      const bone = [0, 1, 2].map((c) => rest[j * 3 + c] - rest[p * 3 + c]);
      let bestV = -1, bestReach = -Infinity;
      for (let v = 0; v < V; v++) {
        if (dominant[v] !== j) continue;
        const reach = [0, 1, 2].reduce((s, c) => s + (vTemplate[v * 3 + c] - rest[j * 3 + c]) * bone[c], 0);
        if (reach > bestReach) { bestReach = reach; bestV = v; }
      }
      if (bestV < 0) { // degenerate weights: the vertex most bound to j
        let bestW = -Infinity;
        for (let v = 0; v < V; v++) if (weights[v * J + j] > bestW) { bestW = weights[v * J + j]; bestV = v; }
      }
      return bestV;
    });
  }

  forward(params = this.params) {
    const { V, L, P } = this;
    const J = this.parents.length;

    // Finger pose (45): axis-angle directly, or from PCA coefficients. The mean pose is
    // added unless flatHandMean.
    const handPose = new Float64Array(45);
    if (params.poseMode === "full") {
      handPose.set(params.handPose);
    } else {
      const n = Math.min(params.numPca ?? params.pca.length, params.pca.length);
      for (let k = 0; k < n; k++) {
        const c = params.pca[k];
        if (c === 0) continue;
        for (let i = 0; i < 45; i++) handPose[i] += c * this.components[k * 45 + i];
      }
    }
    if (!params.flatHandMean) for (let i = 0; i < 45; i++) handPose[i] += this.handsMean[i];

    const vShaped = Float64Array.from(this.vTemplate);
    for (let i = 0; i < V * 3; i++) {
      let s = 0;
      for (let l = 0; l < this.nBetas; l++) s += this.shapedirs[i * L + l] * params.betas[l];
      vShaped[i] += s;
    }

    const restJoints = new Float64Array(J * 3);
    for (let j = 0; j < J; j++) {
      for (let v = 0; v < V; v++) {
        const w = this.jRegressor[j * V + v];
        if (w === 0) continue;
        restJoints[j * 3] += w * vShaped[v * 3];
        restJoints[j * 3 + 1] += w * vShaped[v * 3 + 1];
        restJoints[j * 3 + 2] += w * vShaped[v * 3 + 2];
      }
    }

    const rots = new Float64Array(J * 9);
    const go = params.globalOrient;
    axisAngleToMatrix(go[0], go[1], go[2], rots.subarray(0, 9));
    for (let j = 1; j < J; j++) {
      const o = (j - 1) * 3;
      axisAngleToMatrix(handPose[o], handPose[o + 1], handPose[o + 2], rots.subarray(j * 9, j * 9 + 9));
    }

    const shaped = Float64Array.from(vShaped);
    const poseFeature = new Float64Array(P);
    for (let j = 1; j < J; j++) {
      for (let k = 0; k < 9; k++) {
        poseFeature[(j - 1) * 9 + k] = rots[j * 9 + k] - (k % 4 === 0 ? 1 : 0);
      }
    }
    const vPosed = vShaped;
    for (let i = 0; i < V * 3; i++) {
      let s = 0;
      for (let p = 0; p < P; p++) s += this.posedirs[i * P + p] * poseFeature[p];
      vPosed[i] += s;
    }

    // Before the skinning: the vertices with the shape, and with the pose correctives too
    // (for what is worn on the hand).
    this.unposed = { shaped, corrected: vPosed, rots, restJoints };
    const { vertices, joints } = skin(rots, restJoints, this.parents, vPosed, this.weights);
    // 16 joints + 5 fingertips (posed vertices).
    const allJoints = new Float64Array((J + FINGERTIP_PARENTS.length) * 3);
    allJoints.set(joints);
    this.fingertipVertexIds.forEach((v, i) => allJoints.set(vertices.subarray(v * 3, v * 3 + 3), (J + i) * 3));
    // Display with the wrist at the origin, like other hand models.
    const origin = [joints[0], joints[1], joints[2]];
    return { vertices, joints: allJoints, faces: this.faces, parents: this.parentsWithTips, origin };
  }

  /**
   * Palm frame from posed joints: `normal` points out of the palm, `up` from the wrist
   * towards the middle finger. Used by the viewer's palm/back views.
   */
  palmFrame(joints) {
    return palmFrameFromJoints(joints, { wrist: 0, index: 1, middle: 4, pinky: 7 }, this.side);
  }
}
