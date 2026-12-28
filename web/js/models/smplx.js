// SMPL-X (Pavlakos et al., CVPR 2019): body, MANO-style hands and FLAME-style face.
// https://smpl-x.is.tue.mpg.de/
import { extractRegion, palmFrameFromJoints, subtreeMask } from "../geometry.js";
import { NpzFile } from "../npz.js";
import { BODY_JOINTS, SMPLData, smplForward } from "./smpl.js";

const FINGERS = ["index", "middle", "pinky", "ring", "thumb"];
const HAND_JOINTS = FINGERS.flatMap((f) => [1, 2, 3].map((k) => `${f}${k}`));
const JOINT_NAMES = [
  ...BODY_JOINTS, "jaw", "left_eye", "right_eye",
  ...HAND_JOINTS.map((n) => `left_${n}`),
  ...HAND_JOINTS.map((n) => `right_${n}`),
];
const SHAPE_SPACE = 300; // shapedirs: 300 shape + 100 expression components (v1.1)
const AXES = ["x", "y", "z"];
const HALF_PI = Math.PI / 2;
const ARRAYS = [
  "v_template", "shapedirs", "posedirs", "J_regressor", "weights", "f", "kintree_table",
  "hands_meanl", "hands_meanr",
];

const FILE_PATTERN = /(^|\/)SMPLX_(NEUTRAL|MALE|FEMALE)\.npz$/i;

const cap = (s) => s[0].toUpperCase() + s.slice(1);

export const SMPLX = {
  id: "smplx",
  name: "SMPL-X",
  group: "body",
  url: "https://smpl-x.is.tue.mpg.de/",
  license: "SMPL-X license (non-commercial research only)",
  requirements: "smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz (official SMPL-X v1.1 download)",

  variants(paths) {
    const files = {};
    for (const p of paths) {
      const m = FILE_PATTERN.exec(p);
      if (m) files[m[2].toLowerCase()] ??= p;
    }
    const out = [];
    for (const gender of ["neutral", "male", "female"]) {
      if (files[gender]) out.push({ key: gender, label: cap(gender), files: { model: files[gender] }, gender });
    }
    const handGender = ["neutral", "male", "female"].find((g) => files[g]);
    if (handGender) {
      for (const side of ["left", "right"]) {
        out.push({
          key: `${side}-hand`, label: `${cap(side)} hand`, files: { model: files[handGender] },
          gender: handGender, side,
        });
      }
    }
    return out;
  },

  async load(variant, open) {
    const path = variant.files.model;
    let shared = cache.get(path);
    if (!shared) {
      shared = (async () => {
        const npz = await NpzFile.open(open(path));
        const data = Object.fromEntries(await Promise.all(ARRAYS.map(async (n) => [n, await npz.get(n)])));
        const d = new SMPLData(data, JOINT_NAMES.length, "SMPL-X", SHAPE_SPACE);
        d.handsMean = { left: data.hands_meanl.data, right: data.hands_meanr.data };
        return d;
      })();
      cache.set(path, shared);
      shared.catch(() => cache.delete(path));
    }
    return new SMPLXInstance(await shared, variant);
  },
};

// Parsed model files, shared by the variants that use the same file.
const cache = new Map();

class SMPLXInstance {
  constructor(shared, variant) {
    this.adapter = SMPLX;
    this.shared = shared;
    this.side = variant.side ?? null;
    this.label = this.side ? `SMPL-X · ${cap(this.side)} hand` : `SMPL-X · ${cap(variant.gender)}`;
    this.params = {
      betas: new Float64Array(shared.nBetas),
      expression: new Float64Array(shared.nExpression),
      globalOrient: new Float64Array(3),
      bodyPose: new Float64Array(63),
      jawPose: new Float64Array(3),
      leftHandPose: new Float64Array(45),
      rightHandPose: new Float64Array(45),
      flatHandMean: true,
    };
    const J = shared.parents.length;
    const jointMask = this.side
      ? subtreeMask(shared.parents, JOINT_NAMES.indexOf(`${this.side}_wrist`))
      : new Uint8Array(J).fill(1);
    this.region = extractRegion({
      parents: shared.parents, jointMask, numVertices: shared.V, faces: shared.faces,
      regionWeight: (v) => {
        if (!this.side) return 1;
        let w = 0;
        for (let j = 0; j < J; j++) if (jointMask[j]) w += shared.weights[v * J + j];
        return w;
      },
    });
    if (this.side) {
      const local = (name) => this.region.jointMap.get(JOINT_NAMES.indexOf(`${this.side}_${name}`));
      this.palmJoints = { wrist: local("wrist"), index: local("index1"), middle: local("middle1"), pinky: local("pinky1") };
    }
  }

  paramSpec() {
    const handSpec = (side) => ({
      key: `${side}HandPose`, label: `${cap(side)} hand pose (axis-angle)`, size: 45,
      min: -HALF_PI, max: HALF_PI, step: 0.01, open: Boolean(this.side),
      labels: HAND_JOINTS.flatMap((n) => AXES.map((a) => `${n.replace(/^\D+/, "")} ${a}`)),
      sections: FINGERS.map((f, i) => ({ label: cap(f), start: i * 9, end: i * 9 + 9 })),
    });
    const shape = { key: "betas", label: "Shape (betas)", size: this.shared.nBetas, min: -3, max: 3, step: 0.01, open: true };
    const flat = { key: "flatHandMean", label: "Flat hand mean (zero pose = flat hand)", type: "bool" };
    if (this.side) return [shape, handSpec(this.side), flat];
    return [
      shape,
      { key: "expression", label: "Expression", size: this.shared.nExpression, min: -3, max: 3, step: 0.01 },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
      {
        key: "bodyPose", label: "Body pose (axis-angle)", size: 63, min: -HALF_PI, max: HALF_PI, step: 0.01,
        labels: BODY_JOINTS.slice(1).flatMap((n) => AXES.map((a) => `${n.replace("_", " ")} ${a}`)),
      },
      { key: "jawPose", label: "Jaw (axis-angle)", size: 3, min: -0.5, max: 0.5, step: 0.01, labels: AXES },
      handSpec("left"),
      handSpec("right"),
      flat,
    ];
  }

  forward(params = this.params) {
    const J = this.shared.parents.length;
    const pose = new Float64Array(J * 3);
    pose.set(params.globalOrient, 0);
    pose.set(params.bodyPose, 3);
    pose.set(params.jawPose, 66);
    // Eyes (69..74) stay at rest.
    for (const [side, offset] of [["left", 75], ["right", 120]]) {
      const hand = params[`${side}HandPose`];
      const mean = this.shared.handsMean[side];
      for (let i = 0; i < 45; i++) pose[offset + i] = hand[i] + (params.flatHandMean ? 0 : mean[i]);
    }
    const full = smplForward(this.shared, params.betas, pose, params.expression);

    const { region } = this;
    if (!this.side) return { vertices: full.vertices, joints: full.joints, faces: region.faces, parents: region.parents };
    const vertices = new Float64Array(region.vertexIndices.length * 3);
    region.vertexIndices.forEach((v, i) => vertices.set(full.vertices.subarray(v * 3, v * 3 + 3), i * 3));
    const joints = new Float64Array(region.joints.length * 3);
    region.joints.forEach((j, i) => joints.set(full.joints.subarray(j * 3, j * 3 + 3), i * 3));
    return {
      vertices, joints, faces: region.faces, parents: region.parents, origin: [joints[0], joints[1], joints[2]],
      vertexIndices: region.vertexIndices,
    };
  }

  palmFrame(joints) {
    return this.side ? palmFrameFromJoints(joints, this.palmJoints, this.side) : null;
  }
}
