// UmeTrack generic hand model (Han et al., SIGGRAPH Asia 2022).
// https://github.com/facebookresearch/UmeTrack
//
// The file (dataset/generic_hand_model.json) holds a left hand in millimetres; the right
// hand is its mirror image. 20 single-axis finger joints, each rotating about its axis
// through its rest position (all in the rest pose of the hand), skinned to 17 frames:
// root and wrist (the wrist transform), then three per finger. Same rules as the Python
// `hand2hand.models.umetrack`.
import { axisAngleToMatrix, palmFrameFromJoints } from "../geometry.js";

const MM_TO_M = 1e-3;
const NUM_JOINTS = 20;
const NUM_FRAMES = 17;
const NO_INDEX = 255;
const FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"];
// Skeleton over the 21 landmarks (file order): parent landmark of each landmark.
const LANDMARK_PARENTS = Int32Array.from(
  [7, 10, 13, 16, 19, -1, 5, 6, 5, 8, 9, 5, 11, 12, 5, 14, 15, 5, 17, 18, 5],
);
const WRIST = 5;
const FILE_PATTERN = /(^|\/)generic_hand_model\.json$/i;

export const UmeTrack = {
  id: "umetrack",
  name: "UmeTrack",
  group: "hand",
  url: "https://github.com/facebookresearch/UmeTrack",
  // Shown on the model card (CC BY-NC attribution).
  license: "CC BY-NC 4.0 (non-commercial) · © Meta Platforms, Inc.",
  requirements: "generic_hand_model.json (dataset/ of the official repository)",

  variants(paths) {
    const path = paths.find((p) => FILE_PATTERN.test(p));
    if (!path) return [];
    return [["left", "Left"], ["right", "Right"]].map(([key, label]) => ({ key, label, files: { model: path } }));
  },

  async load(variant, open) {
    const bytes = await open(variant.files.model).readAll();
    const data = JSON.parse(new TextDecoder().decode(bytes));
    if (!data?.joint_rotation_axes || !data.mesh_vertices || !data.dense_bone_weights) {
      throw new Error(`${variant.files.model} is not an UmeTrack hand model`);
    }
    return new UmeTrackInstance(data, variant.key);
  },
};

class UmeTrackInstance {
  constructor(data, side) {
    this.adapter = UmeTrack;
    this.side = side;
    this.label = `UmeTrack · ${side === "left" ? "Left" : "Right"}`;
    // The right hand mirrors x; rotation axes are pseudo-vectors: (x, y, z) -> (x, -y, -z).
    const m = side === "right" ? -1 : 1;
    const flat = (rows, scale, signs) => Float64Array.from(rows.flatMap((r) => r.map((v, c) => v * scale * signs[c])));
    this.axes = flat(data.joint_rotation_axes.slice(0, NUM_JOINTS), 1, [1, m, m]);
    this.restJoints = flat(data.joint_rest_positions.slice(0, NUM_JOINTS), MM_TO_M, [m, 1, 1]);
    this.restLandmarks = flat(data.landmark_rest_positions, MM_TO_M, [m, 1, 1]);
    this.vTemplate = flat(data.mesh_vertices, MM_TO_M, [m, 1, 1]);
    this.V = data.mesh_vertices.length;
    this.faces = Uint32Array.from(data.mesh_triangles.flatMap((t) => (side === "right" ? [t[2], t[1], t[0]] : t)));
    this.parents = data.joint_parent.slice(0, NUM_JOINTS).map((p) => (p === NO_INDEX ? -1 : p));
    this.jointFrames = data.joint_frame_index.slice(0, NUM_JOINTS).map((f) => (f === NO_INDEX ? -1 : f));
    this.weights = Float64Array.from(data.dense_bone_weights.flat());
    this.landmarkWeights = new Float64Array(data.landmark_rest_positions.length * NUM_FRAMES);
    data.landmark_rest_bone_indices.forEach((idx, l) => idx.forEach((f, k) => {
      this.landmarkWeights[l * NUM_FRAMES + f] += data.landmark_rest_bone_weights[l][k];
    }));
    this.limits = data.joint_limits.slice(0, NUM_JOINTS);
    this.params = {
      jointAngles: new Float64Array(NUM_JOINTS),
      globalOrient: new Float64Array(3),
      handScale: Float64Array.of(Number(data.hand_scale ?? 1)),
    };
  }

  paramSpec() {
    return [
      {
        key: "jointAngles", label: "Joint angles (rad)", size: NUM_JOINTS, step: 0.01, open: true,
        min: this.limits.map((l) => l[0]), max: this.limits.map((l) => l[1]),
        labels: FINGERS.flatMap(() => ["base", "1", "2", "3"]),
        sections: FINGERS.map((finger, f) => ({ label: finger, start: f * 4, end: f * 4 + 4 })),
      },
      { key: "handScale", label: "Hand scale", size: 1, min: 0.5, max: 1.5, step: 0.01, labels: ["scale"] },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: ["x", "y", "z"],
      },
    ];
  }

  /** 3x4 frame transforms (row-major, R | t), for rest points scaled by `scale`. */
  #frames(angles, wrist, scale) {
    const frames = new Float64Array(NUM_FRAMES * 12);
    frames.set(wrist, 0);
    frames.set(wrist, 12);
    const world = new Float64Array(NUM_JOINTS * 12);
    const R = new Float64Array(9);
    for (let j = 0; j < NUM_JOINTS; j++) {
      const a = angles[j];
      axisAngleToMatrix(this.axes[j * 3] * a, this.axes[j * 3 + 1] * a, this.axes[j * 3 + 2] * a, R);
      const c = [0, 1, 2].map((k) => scale * this.restJoints[j * 3 + k]);
      // Local transform: rotation R about the point c.
      const L = new Float64Array(12);
      for (let r = 0; r < 3; r++) {
        L[r * 4] = R[r * 3]; L[r * 4 + 1] = R[r * 3 + 1]; L[r * 4 + 2] = R[r * 3 + 2];
        L[r * 4 + 3] = c[r] - (R[r * 3] * c[0] + R[r * 3 + 1] * c[1] + R[r * 3 + 2] * c[2]);
      }
      const p = this.parents[j];
      const P = p < 0 ? wrist : world.subarray(p * 12, p * 12 + 12);
      const W = world.subarray(j * 12, j * 12 + 12);
      for (let r = 0; r < 3; r++) {
        for (let k = 0; k < 4; k++) {
          W[r * 4 + k] = P[r * 4] * L[k] + P[r * 4 + 1] * L[4 + k] + P[r * 4 + 2] * L[8 + k] + (k === 3 ? P[r * 4 + 3] : 0);
        }
      }
      if (this.jointFrames[j] >= 0) frames.set(W, this.jointFrames[j] * 12);
    }
    return frames;
  }

  forward(params = this.params) {
    const scale = params.handScale[0];
    const go = params.globalOrient;
    const R = axisAngleToMatrix(go[0], go[1], go[2]);
    const wrist = Float64Array.from([R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0]);
    const frames = this.#frames(params.jointAngles, wrist, scale);
    const vertices = skinPoints(this.vTemplate, this.weights, frames, scale);
    const joints = skinPoints(this.restLandmarks, this.landmarkWeights, frames, scale);
    const origin = [joints[WRIST * 3], joints[WRIST * 3 + 1], joints[WRIST * 3 + 2]];
    return { vertices, joints, faces: this.faces, parents: LANDMARK_PARENTS, origin };
  }

  palmFrame(joints) {
    return palmFrameFromJoints(joints, { wrist: WRIST, index: 8, middle: 11, pinky: 17 }, this.side);
  }
}

/** Linear blend skinning with frame transforms that act on (scaled) rest points directly. */
function skinPoints(points, weights, frames, scale) {
  const N = points.length / 3;
  const out = new Float64Array(N * 3);
  const M = new Float64Array(12);
  for (let v = 0; v < N; v++) {
    M.fill(0);
    for (let f = 0; f < NUM_FRAMES; f++) {
      const w = weights[v * NUM_FRAMES + f];
      if (w === 0) continue;
      for (let k = 0; k < 12; k++) M[k] += w * frames[f * 12 + k];
    }
    const x = scale * points[v * 3], y = scale * points[v * 3 + 1], z = scale * points[v * 3 + 2];
    out[v * 3] = M[0] * x + M[1] * y + M[2] * z + M[3];
    out[v * 3 + 1] = M[4] * x + M[5] * y + M[6] * z + M[7];
    out[v * 3 + 2] = M[8] * x + M[9] * y + M[10] * z + M[11];
  }
  return out;
}
