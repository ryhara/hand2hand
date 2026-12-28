// SMPL (Loper et al., SIGGRAPH Asia 2015). https://smpl.is.tue.mpg.de/
// Also the SMPL-family forward pass (shape and pose blend shapes, then LBS), used by SMPL+H.
import { axisAngleToMatrix, skin } from "../geometry.js";
import { loadPickle, toValue } from "../pickle.js";

export const BODY_JOINTS = [
  "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
  "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
  "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
  "left_elbow", "right_elbow", "left_wrist", "right_wrist",
];
const JOINT_NAMES = [...BODY_JOINTS, "left_hand", "right_hand"];
const NUM_BETAS = 10;
const AXES = ["x", "y", "z"];

// Official file names (v1.0.0 / v1.1.0) and the commonly used renamed ones.
const FILE_PATTERNS = {
  neutral: /(^|\/)(basicmodel_neutral_lbs_10_207_0_v1\.\d\.\d|SMPL_NEUTRAL)\.pkl$/i,
  male: /(^|\/)(basicmodel_m_lbs_10_207_0_v1\.\d\.\d|SMPL_MALE)\.pkl$/i,
  female: /(^|\/)(basicmodel_f_lbs_10_207_0_v1\.\d\.\d|SMPL_FEMALE)\.pkl$/i,
};

const cap = (s) => s[0].toUpperCase() + s.slice(1);

/** Arrays of an SMPL-family pickle. */
export class SMPLData {
  // shapeSpace: number of shape components in shapedirs; the rest are expression
  // components (SMPL-X). Defaults to all of them.
  constructor(data, numJoints, name, shapeSpace = null) {
    if (!(data?.v_template && data.kintree_table?.shape[1] === numJoints)) {
      throw new Error(`Not an ${name} model (expected ${numJoints} joints)`);
    }
    this.vTemplate = data.v_template.data;
    this.V = data.v_template.shape[0];
    this.L = data.shapedirs.shape[2];
    this.shapeSpace = shapeSpace ?? this.L;
    this.nBetas = Math.min(NUM_BETAS, this.shapeSpace);
    this.nExpression = Math.min(NUM_BETAS, this.L - this.shapeSpace);
    this.shapedirs = data.shapedirs.data;
    this.posedirs = data.posedirs.data;
    this.P = data.posedirs.shape[2];
    this.jRegressor = data.J_regressor.data;
    this.weights = data.weights.data;
    this.faces = Uint32Array.from(data.f.data);
    const kin = data.kintree_table.data;
    const J = data.kintree_table.shape[1];
    const idToIndex = new Map();
    for (let k = 0; k < J; k++) idToIndex.set(kin[J + k], k);
    this.parents = Int32Array.from({ length: J }, (_, k) => (k === 0 ? -1 : idToIndex.get(kin[k]) ?? -1));
  }
}

/**
 * Posed vertices and joints. `pose`: axis-angle of every joint (J * 3); `expression`:
 * coefficients of the components after the shape space (SMPL-X), if any.
 */
export function smplForward(d, betas, pose, expression = null) {
  const { V, L, P, parents } = d;
  const J = parents.length;
  const vShaped = Float64Array.from(d.vTemplate);
  const coeffs = [];
  betas.forEach((c, l) => { if (c !== 0) coeffs.push([l, c]); });
  expression?.forEach((c, l) => { if (c !== 0) coeffs.push([d.shapeSpace + l, c]); });
  for (let i = 0; i < V * 3; i++) {
    let s = 0;
    for (const [l, c] of coeffs) s += d.shapedirs[i * L + l] * c;
    vShaped[i] += s;
  }
  const restJoints = new Float64Array(J * 3);
  for (let j = 0; j < J; j++) {
    for (let v = 0; v < V; v++) {
      const w = d.jRegressor[j * V + v];
      if (w === 0) continue;
      for (let c = 0; c < 3; c++) restJoints[j * 3 + c] += w * vShaped[v * 3 + c];
    }
  }
  const rots = new Float64Array(J * 9);
  for (let j = 0; j < J; j++) {
    axisAngleToMatrix(pose[j * 3], pose[j * 3 + 1], pose[j * 3 + 2], rots.subarray(j * 9, j * 9 + 9));
  }
  // Pose blend shapes; only the non-zero features (most joints are usually at rest).
  const active = [];
  for (let j = 1; j < J; j++) {
    for (let k = 0; k < 9; k++) {
      const f = rots[j * 9 + k] - (k % 4 === 0 ? 1 : 0);
      if (f !== 0) active.push([(j - 1) * 9 + k, f]);
    }
  }
  for (let i = 0; i < V * 3; i++) {
    let s = 0;
    for (const [p, f] of active) s += d.posedirs[i * P + p] * f;
    vShaped[i] += s;
  }
  return skin(rots, restJoints, parents, vShaped, d.weights);
}

export const SMPL = {
  id: "smpl",
  name: "SMPL",
  group: "body",
  url: "https://smpl.is.tue.mpg.de/",
  license: "SMPL license (non-commercial research only)",
  requirements: "basicmodel_{neutral,m,f}_lbs_10_207_0_v1.1.0.pkl (official 'SMPL for Python' download)",

  variants(paths) {
    const out = [];
    for (const gender of ["neutral", "male", "female"]) {
      const path = paths.find((p) => FILE_PATTERNS[gender].test(p));
      if (path) out.push({ key: gender, label: cap(gender), files: { model: path } });
    }
    return out;
  },

  async load(variant, open) {
    const bytes = await open(variant.files.model).readAll();
    return new SMPLInstance(new SMPLData(toValue(loadPickle(bytes)), JOINT_NAMES.length, "SMPL"), variant);
  },
};

class SMPLInstance {
  constructor(shared, variant) {
    this.adapter = SMPL;
    this.shared = shared;
    this.label = `SMPL · ${variant.label}`;
    this.params = {
      betas: new Float64Array(shared.nBetas),
      globalOrient: new Float64Array(3),
      bodyPose: new Float64Array(69),
    };
  }

  paramSpec() {
    return [
      { key: "betas", label: "Shape (betas)", size: this.shared.nBetas, min: -3, max: 3, step: 0.01, open: true },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
      {
        key: "bodyPose", label: "Body pose (axis-angle)", size: 69, min: -Math.PI / 2, max: Math.PI / 2,
        step: 0.01, labels: JOINT_NAMES.slice(1).flatMap((n) => AXES.map((a) => `${n.replace("_", " ")} ${a}`)),
      },
    ];
  }

  forward(params = this.params) {
    const pose = new Float64Array(JOINT_NAMES.length * 3);
    pose.set(params.globalOrient, 0);
    pose.set(params.bodyPose, 3);
    const { vertices, joints } = smplForward(this.shared, params.betas, pose);
    return { vertices, joints, faces: this.shared.faces, parents: this.shared.parents };
  }
}
