// SMPL+H (Romero et al., SIGGRAPH Asia 2017): SMPL with MANO hands.
// https://mano.is.tue.mpg.de/ (the model files come with the MANO download)
import { extractRegion, palmFrameFromJoints, subtreeMask } from "../geometry.js";
import { loadPickle, toValue } from "../pickle.js";
import { BODY_JOINTS, SMPLData, smplForward } from "./smpl.js";

const FINGERS = ["index", "middle", "pinky", "ring", "thumb"];
const HAND_JOINTS = FINGERS.flatMap((f) => [1, 2, 3].map((k) => `${f}${k}`));
const JOINT_NAMES = [
  ...BODY_JOINTS,
  ...HAND_JOINTS.map((n) => `left_${n}`),
  ...HAND_JOINTS.map((n) => `right_${n}`),
];
const AXES = ["x", "y", "z"];
const HALF_PI = Math.PI / 2;

const FILE_PATTERNS = { male: /(^|\/)SMPLH_male\.pkl$/i, female: /(^|\/)SMPLH_female\.pkl$/i };

const cap = (s) => s[0].toUpperCase() + s.slice(1);

export const SMPLH = {
  id: "smplh",
  name: "SMPL+H",
  group: "body",
  url: "https://mano.is.tue.mpg.de/",
  license: "MANO license (non-commercial research only)",
  requirements: "SMPLH_male.pkl / SMPLH_female.pkl (official MANO download)",

  variants(paths) {
    const files = Object.fromEntries(
      Object.entries(FILE_PATTERNS).map(([g, re]) => [g, paths.find((p) => re.test(p))]),
    );
    const out = [];
    for (const gender of ["male", "female"]) {
      if (files[gender]) out.push({ key: gender, label: cap(gender), files: { model: files[gender] }, gender });
    }
    // Hands are the same in both genders up to shape: use the male model if present.
    const handGender = files.male ? "male" : files.female ? "female" : null;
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
    let shared = cache.get(variant.files.model);
    if (!shared) {
      shared = open(variant.files.model).readAll().then((bytes) => new SMPLData(toValue(loadPickle(bytes)), JOINT_NAMES.length, "SMPL+H"));
      cache.set(variant.files.model, shared);
      shared.catch(() => cache.delete(variant.files.model));
    }
    return new SMPLHInstance(await shared, variant);
  },
};

// Parsed model files, shared by the variants that use the same file.
const cache = new Map();

class SMPLHInstance {
  constructor(shared, variant) {
    this.adapter = SMPLH;
    this.shared = shared;
    this.side = variant.side ?? null;
    this.label = this.side
      ? `SMPL+H · ${cap(this.side)} hand`
      : `SMPL+H · ${cap(variant.gender)}`;
    this.params = {
      betas: new Float64Array(shared.nBetas),
      globalOrient: new Float64Array(3),
      bodyPose: new Float64Array(63),
      leftHandPose: new Float64Array(45),
      rightHandPose: new Float64Array(45),
    };
    const J = shared.parents.length;
    const jointMask = this.side
      ? subtreeMask(shared.parents, JOINT_NAMES.indexOf(`${this.side}_wrist`))
      : new Uint8Array(J).fill(1);
    const region = extractRegion({
      parents: shared.parents, jointMask, numVertices: shared.V, faces: shared.faces,
      regionWeight: (v) => {
        if (!this.side) return 1;
        let w = 0;
        for (let j = 0; j < J; j++) if (jointMask[j]) w += shared.weights[v * J + j];
        return w;
      },
    });
    this.region = region;
    if (this.side) {
      const local = (name) => region.jointMap.get(JOINT_NAMES.indexOf(`${this.side}_${name}`));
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
    if (this.side) return [shape, handSpec(this.side)];
    const body = BODY_JOINTS.slice(1);
    return [
      shape,
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
      {
        key: "bodyPose", label: "Body pose (axis-angle)", size: 63, min: -HALF_PI, max: HALF_PI, step: 0.01,
        labels: body.flatMap((n) => AXES.map((a) => `${n.replace("_", " ")} ${a}`)),
      },
      handSpec("left"),
      handSpec("right"),
    ];
  }

  forward(params = this.params) {
    const J = this.shared.parents.length;
    const pose = new Float64Array(J * 3);
    pose.set(params.globalOrient, 0);
    pose.set(params.bodyPose, 3);
    pose.set(params.leftHandPose, 66);
    pose.set(params.rightHandPose, 111);

    const full = smplForward(this.shared, params.betas, pose);

    const { region } = this;
    if (!this.side) return { vertices: full.vertices, joints: full.joints, faces: region.faces, parents: region.parents };
    const vertices = new Float64Array(region.vertexIndices.length * 3);
    region.vertexIndices.forEach((v, i) => vertices.set(full.vertices.subarray(v * 3, v * 3 + 3), i * 3));
    const joints = new Float64Array(region.joints.length * 3);
    region.joints.forEach((j, i) => joints.set(full.joints.subarray(j * 3, j * 3 + 3), i * 3));
    const origin = [joints[0], joints[1], joints[2]];
    return {
      vertices, joints, faces: region.faces, parents: region.parents, origin,
      vertexIndices: region.vertexIndices,
    };
  }

  palmFrame(joints) {
    return this.side ? palmFrameFromJoints(joints, this.palmJoints, this.side) : null;
  }
}
