// PIANO model adapter for the viewer.
//
// PIANO is a parametric model of the bones of the hand (Li et al., IJCAI 2021): a mesh of
// the bones of a right hand on a skeleton of 25 joints, with a PCA shape space and linear
// blend skinning (no pose blend shapes). The file is in millimetres; the left hand is its
// mirror image.

import { axisAngleToMatrix, palmFrameFromJoints, skin } from "../geometry.js";
import { loadPickle, toValue } from "../pickle.js";

const JOINT_NAMES = [
  "carpal",
  "met1", "pro1", "dis1", "dis1_end",
  "met2", "pro2", "int2", "dis2", "dis2_end",
  "met3", "pro3", "int3", "dis3", "dis3_end",
  "met4", "pro4", "int4", "dis4", "dis4_end",
  "met5", "pro5", "int5", "dis5", "dis5_end",
];
const PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11, 12, 13, 0, 15, 16, 17, 18, 0, 20, 21, 22, 23];
const J = JOINT_NAMES.length;
// The finger joints that rotate, in the order of the pose.
const FINGER_JOINTS = JOINT_NAMES.map((_, j) => j).filter((j) => j > 0 && !JOINT_NAMES[j].endsWith("_end"));
const NUM_POSE = FINGER_JOINTS.length * 3; // 57
const FINGERS = [["Thumb", 3], ["Index", 4], ["Middle", 4], ["Ring", 4], ["Pinky", 4]];
const AXES = ["x", "y", "z"];
const MM_TO_M = 1e-3;
// The shape coefficients are raw PCA coefficients, in the hundreds.
const BETA_RANGE = 1000;
const REQUIRED = ["shape_mean", "shape_basis", "faces", "sw", "jreg"];

const FILE_PATTERN = /(^|\/)PIANO_RIGHT[^/]*\.pkl$/i;

export const PIANO = {
  id: "piano",
  name: "PIANO",
  group: "hand",
  url: "https://github.com/reyuwei/PIANO_model",
  license: "Unknown",
  requirements: "piano_model/PIANO_RIGHT_dict.pkl (from the official repository)",

  variants(paths) {
    const path = paths.find((p) => FILE_PATTERN.test(p));
    if (!path) return [];
    return [
      { key: "right", label: "Right", files: { model: path } },
      { key: "left", label: "Left (mirrored)", files: { model: path } },
    ];
  },

  async load(variant, open) {
    const data = toValue(loadPickle(await open(variant.files.model).readAll()));
    if (!REQUIRED.every((key) => data?.[key] != null)) {
      throw new Error(`${variant.files.model} is not a PIANO model`);
    }
    return new PIANOInstance(data, variant.key);
  },
};

class PIANOInstance {
  constructor(data, side) {
    this.adapter = PIANO;
    this.side = side;
    this.label = `PIANO · ${side === "left" ? "Left" : "Right"}`;
    this.jointNames = JOINT_NAMES;
    this.parents = Int32Array.from(PARENTS);

    this.vTemplate = data.shape_mean.data; // (V, 3), millimetres
    const V = this.V = data.shape_mean.shape[0];
    this.shapeBasis = data.shape_basis.data; // (L, 3V)
    this.L = data.shape_basis.shape[0];
    this.weights = data.sw.data; // (V, 25)
    if (data.sw.shape[1] !== J) throw new Error("Unexpected number of joints in the PIANO model");

    // Rest joints as a function of the shape: regressed from the vertices.
    const regressor = data.jreg.data; // (25, V)
    this.jointTemplate = new Float64Array(J * 3);
    this.jointShapedirs = new Float64Array(this.L * J * 3);
    for (let j = 0; j < J; j++) {
      for (let v = 0; v < V; v++) {
        const w = regressor[j * V + v];
        if (w === 0) continue;
        for (let c = 0; c < 3; c++) {
          this.jointTemplate[j * 3 + c] += w * this.vTemplate[v * 3 + c];
          for (let l = 0; l < this.L; l++) {
            this.jointShapedirs[(l * J + j) * 3 + c] += w * this.shapeBasis[l * V * 3 + v * 3 + c];
          }
        }
      }
    }

    // The mirrored hand has the opposite winding.
    this.faces = Uint32Array.from(data.faces.data);
    if (side === "left") {
      const f = this.faces;
      for (let i = 0; i < f.length; i += 3) [f[i], f[i + 2]] = [f[i + 2], f[i]];
    }

    this.params = {
      betas: new Float64Array(this.L),
      handPose: new Float64Array(NUM_POSE),
      globalOrient: new Float64Array(3),
    };
  }

  paramSpec() {
    const sections = [];
    let start = 0;
    for (const [label, joints] of FINGERS) {
      sections.push({ label, start, end: start + joints * 3 });
      start += joints * 3;
    }
    return [
      { key: "betas", label: "Shape (betas, raw coefficients)", size: this.L, min: -BETA_RANGE, max: BETA_RANGE, step: 1, open: true },
      {
        key: "handPose", label: "Pose (axis-angle)", size: NUM_POSE, min: -Math.PI / 2, max: Math.PI / 2,
        step: 0.01, open: true,
        labels: FINGER_JOINTS.flatMap((j) => AXES.map((a) => `${JOINT_NAMES[j].slice(0, 3)} ${a}`)),
        sections,
      },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
    ];
  }

  forward(params = this.params) {
    const { V, L } = this;
    const vertices = Float64Array.from(this.vTemplate);
    const restJoints = Float64Array.from(this.jointTemplate);
    for (let l = 0; l < L; l++) {
      const c = params.betas[l];
      if (!c) continue;
      const basis = this.shapeBasis.subarray(l * V * 3, (l + 1) * V * 3);
      for (let i = 0; i < V * 3; i++) vertices[i] += c * basis[i];
      for (let i = 0; i < J * 3; i++) restJoints[i] += c * this.jointShapedirs[l * J * 3 + i];
    }

    // Rotations; the fingertips do not rotate. The left hand is computed as the right one
    // and mirrored at the end, so its root rotation is mirrored here (M R M, M = diag(-1, 1, 1)).
    const rots = new Float64Array(J * 9);
    for (let j = 0; j < J; j++) rots[j * 9] = rots[j * 9 + 4] = rots[j * 9 + 8] = 1;
    const sx = this.side === "left" ? -1 : 1;
    const go = params.globalOrient;
    const root = axisAngleToMatrix(go[0], go[1], go[2], rots.subarray(0, 9));
    for (const i of [1, 2, 3, 6]) root[i] *= sx;
    FINGER_JOINTS.forEach((j, k) => {
      const p = params.handPose;
      axisAngleToMatrix(p[k * 3], p[k * 3 + 1], p[k * 3 + 2], rots.subarray(j * 9, j * 9 + 9));
    });

    const out = skin(rots, restJoints, this.parents, vertices, this.weights);
    // Mirror for the left hand and convert to metres.
    for (const points of [out.vertices, out.joints]) {
      for (let i = 0; i < points.length; i += 3) {
        points[i] *= sx * MM_TO_M;
        points[i + 1] *= MM_TO_M;
        points[i + 2] *= MM_TO_M;
      }
    }
    // Display with the carpal joint at the origin, like other hand models.
    const origin = [out.joints[0], out.joints[1], out.joints[2]];
    return { vertices: out.vertices, joints: out.joints, faces: this.faces, parents: this.parents, origin };
  }

  /** Palm frame from posed joints (see mano.js). */
  palmFrame(joints) {
    const at = (name) => JOINT_NAMES.indexOf(name);
    return palmFrameFromJoints(joints, { wrist: 0, index: at("pro2"), middle: at("pro3"), pinky: at("pro5") }, this.side);
  }
}
