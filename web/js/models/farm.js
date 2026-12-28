// FARM, the forearm model of EgoForce (Millerdurai et al., SIGGRAPH 2026).
// https://github.com/dfki-av/EgoForce
//
// A surface of revolution about the line from the wrist to the elbow, given by 13 values
// (the radii of the two ends, the length, an offset of the radius at 10 rings) from a PCA
// space. Shown alone, or on the wrist of a hand of the MANO adapter (which then needs the
// MANO files). Same rules as the Python `hand2hand.models.farm`.
import { axisAngleToMatrix } from "../geometry.js";
import { loadPickle, toValue } from "../pickle.js";
import { MANO } from "./mano.js";

const FILE_PATTERN = /(^|\/)arm_model_param_data\.npy$/i;
const NUM_SHAPE = 5; // components used by the official code
const NUM_ARM_JOINTS = 3; // elbow, middle, wrist
// Distance between the wrist of the hand and that of the forearm, over the forearm's length.
const WRIST_GAP = 0.03;
// From the axis of the forearm (+z, towards the elbow) to the frame of a flat MANO hand.
const REST_ROTATION = { right: [0, 0, 1, 0, 1, 0, -1, 0, 0], left: [0, 0, -1, 0, 1, 0, 1, 0, 0] };
const AXES = ["x", "y", "z"];

export const FARM = {
  id: "farm",
  name: "FARM",
  group: "hand",
  url: "https://github.com/dfki-av/EgoForce",
  license: "CC BY-NC 4.0 (non-commercial)",
  requirements: "arm_model_param_data.npy (models/ of the official repository); the MANO files for a hand with it",

  variants(paths) {
    const arm = paths.find((p) => FILE_PATTERN.test(p));
    if (!arm) return [];
    return [
      { key: "arm", label: "Forearm", files: { arm } },
      ...MANO.variants(paths).map(({ key, label, files }) => (
        { key, label: `${label} hand`, files: { arm, model: files.model } })),
    ];
  },

  async load(variant, open) {
    const data = readObject(await open(variant.files.arm).readAll());
    if (!data?.pca_components || !data.scaler_mean) throw new Error(`${variant.files.arm} is not a FARM model`);
    const hand = variant.files.model
      ? await MANO.load({ key: variant.key, files: { model: variant.files.model } }, open) : null;
    return new FARMInstance(data, hand);
  },
};

/** The Python object saved in a .npy file (an object array without dimensions). */
function readObject(buffer) {
  const bytes = new Uint8Array(buffer.buffer ?? buffer, buffer.byteOffset ?? 0, buffer.byteLength);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.subarray(1, 6)) !== "NUMPY") throw new Error("Not a .npy file");
  const long = bytes[6] > 1;
  let size = bytes[8] | (bytes[9] << 8);
  if (long) size |= (bytes[10] << 16) | (bytes[11] << 24);
  const array = loadPickle(bytes.slice((long ? 12 : 10) + size));
  // The state of the array: (version, shape, dtype, is_fortran, [objects]).
  return toValue(array.state[4][0]);
}

class FARMInstance {
  /** @param hand the MANO instance that the forearm is put on, or null */
  constructor(data, hand) {
    this.adapter = FARM;
    this.hand = hand;
    this.side = hand?.side ?? null;
    this.label = `FARM · ${hand ? `${hand.side === "left" ? "Left" : "Right"} hand` : "Forearm"}`;
    this.nTheta = data.arm_n_theta;
    this.nZ = data.arm_n_z;
    const n = 3 + this.nZ;
    const { data: scale } = data.scaler_scale;
    if (scale.length !== n) throw new Error("Unexpected size of the FARM model");
    this.mean = Float64Array.from(scale, (s, i) => data.pca_mean.data[i] * s + data.scaler_mean.data[i]);
    this.basis = Float64Array.from(data.pca_components.data, (v, i) => v * scale[i % n]);
    this.armFaces = armFaces(this.nTheta, this.nZ);
    this.armVertices = this.nTheta * this.nZ + 2;

    if (hand) {
      const shifted = this.armFaces.map((i) => i + hand.V);
      this.faces = Uint32Array.from([...hand.faces, ...shifted]);
      const J = hand.parentsWithTips.length;
      // The forearm hangs on the wrist of the hand: wrist, middle, elbow.
      this.parents = Int32Array.from([...hand.parentsWithTips, J + 1, J + 2, 0]);
      this.jointNames = hand.jointNames;
    } else {
      this.faces = this.armFaces;
      this.parents = Int32Array.of(1, 2, -1);
    }
    this.params = Object.assign(hand?.params ?? { globalOrient: new Float64Array(3) }, {
      armShape: new Float64Array(NUM_SHAPE),
      ...(hand ? { wristPose: new Float64Array(3) } : {}),
    });
  }

  paramSpec() {
    const shape = {
      key: "armShape", label: "Forearm shape", size: NUM_SHAPE, min: -3, max: 3, step: 0.01, open: true,
    };
    if (this.hand) {
      return [
        shape,
        {
          key: "wristPose", label: "Wrist (axis-angle, forearm against the hand)", size: 3,
          min: -Math.PI / 2, max: Math.PI / 2, step: 0.01, labels: AXES, open: true,
        },
        ...this.hand.paramSpec(),
      ];
    }
    return [shape, {
      key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
      step: 0.01, labels: AXES,
    }];
  }

  /** The forearm for `shape`, rotated by `R` about its wrist, which is put at `at`, moved
   * towards the elbow by `gap` times its length. */
  #arm(shape, R, at, gap) {
    const { nTheta, nZ, mean, basis } = this;
    const n = mean.length;
    const values = Float64Array.from(mean);
    for (let k = 0; k < shape.length; k++) for (let i = 0; i < n; i++) values[i] += shape[k] * basis[k * n + i];
    const [r1, r2, length] = values;
    const place = (out, i, x, y, z) => {
      const h = z + gap * length;
      for (let c = 0; c < 3; c++) out[i * 3 + c] = R[c * 3] * x + R[c * 3 + 1] * y + R[c * 3 + 2] * h + at[c];
    };
    const vertices = new Float64Array(this.armVertices * 3);
    for (let t = 0; t < nTheta; t++) {
      const angle = (2 * Math.PI * t) / (nTheta - 1);
      const c = Math.cos(angle), s = Math.sin(angle);
      for (let j = 0; j < nZ; j++) {
        const u = j / (nZ - 1);
        const r = r1 + (r2 - r1) * u + values[3 + j];
        place(vertices, t * nZ + j, r * c, r * s, u * length);
      }
    }
    place(vertices, nTheta * nZ, 0, 0, length);
    place(vertices, nTheta * nZ + 1, 0, 0, 0);
    const joints = new Float64Array(NUM_ARM_JOINTS * 3);
    [1, 0.5, 0].forEach((u, i) => place(joints, i, 0, 0, u * length));
    return { vertices, joints };
  }

  forward(params = this.params) {
    const root = axisAngleToMatrix(...params.globalOrient);
    if (!this.hand) {
      const { vertices, joints } = this.#arm(params.armShape, root, [0, 0, 0], 0);
      return { vertices, joints, faces: this.faces, parents: this.parents, origin: [0, 0, 0] };
    }
    const hand = this.hand.forward(params);
    const R = multiply(multiply(root, axisAngleToMatrix(...params.wristPose)), REST_ROTATION[this.side]);
    const arm = this.#arm(params.armShape, R, hand.joints.subarray(0, 3), WRIST_GAP);
    return {
      vertices: join(hand.vertices, arm.vertices),
      joints: join(hand.joints, arm.joints),
      faces: this.faces, parents: this.parents, origin: hand.origin,
    };
  }

  palmFrame(joints) {
    if (this.hand) return this.hand.palmFrame(joints);
    // A forearm has no palm: the wrist up, seen from any side.
    const up = [0, 1, 2].map((c) => joints[6 + c] - joints[c]);
    const other = Math.abs(up[1]) < 0.9 * Math.hypot(...up) ? [0, 1, 0] : [1, 0, 0];
    const normal = [0, 1, 2].map((c) => {
      const a = (c + 1) % 3, b = (c + 2) % 3;
      return up[a] * other[b] - up[b] * other[a];
    });
    return { normal, up };
  }
}

function join(a, b) {
  const out = new Float64Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}

function multiply(a, b) {
  const out = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
  return out;
}

/** Triangles of the side (columns of rings), the elbow end and the wrist end. */
function armFaces(nTheta, nZ) {
  const faces = [];
  const elbow = nTheta * nZ, wrist = elbow + 1;
  for (let t = 0; t < nTheta - 1; t++) {
    for (let j = 0; j < nZ - 1; j++) {
      const p = t * nZ + j;
      faces.push(p, p + nZ, p + 1, p + nZ, p + nZ + 1, p + 1);
    }
  }
  for (let t = 0; t < nTheta - 1; t++) faces.push(t * nZ + nZ - 1, (t + 2) * nZ - 1, elbow);
  for (let t = 0; t < nTheta - 1; t++) faces.push(wrist, (t + 1) * nZ, t * nZ);
  return Uint32Array.from(faces);
}
