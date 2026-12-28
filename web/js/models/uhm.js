// UHM model adapter for the viewer.
//
// UHM, the Universal Hand Model (Moon et al., CVPR 2024): a mesh of a right hand and
// forearm on a skeleton of 24 joints. A network turns an identity code into a global
// scale, changes of the bone lengths and offsets of the vertices; a second one gives
// pose-dependent offsets of the vertices, one set for each joint; the result is posed
// with linear blend skinning. The left hand is the mirror image.
//
// The weights of the pose-dependent offsets are most of the weights file (1.1 GB). They
// are read once, joint by joint, and only the rows of the vertices that each joint moves
// are kept.

import { axisAngleToMatrix, palmFrameFromJoints } from "../geometry.js";
import { parseObj } from "../obj.js";
import { loadPickle, toValue } from "../pickle.js";
import { TorchFile } from "../torch.js";

const JOINT_NAMES = [
  "wrist",
  "thumb0", "thumb1", "thumb2", "thumb3", "thumb4",
  "index1", "index2", "index3", "index4",
  "middle1", "middle2", "middle3", "middle4",
  "ring1", "ring2", "ring3", "ring4",
  "pinky0", "pinky1", "pinky2", "pinky3", "pinky4",
  "forearm",
];
const PARENTS = [-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 0, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20, 21, 0];
const J = JOINT_NAMES.length;
const POSED = J - 1; // all joints but the wrist
const ID_DIM = 32;
const HIDDEN = 256;
const POSE_FEATURES = 18;
const CM_TO_M = 1e-2;
const MM_TO_M = 1e-3;
const AXES = ["x", "y", "z"];
const SECTIONS = [["Thumb", 5], ["Index", 4], ["Middle", 4], ["Ring", 4], ["Pinky", 5], ["Forearm", 1]];

// The pose correctives of a posed joint read the rotations of three joints (its parent,
// itself and its child; indices among the posed joints) wherever the flag is set.
const NEIGHBOURS = [
  [0, 0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 0],
  [0, 5, 6], [5, 6, 7], [6, 7, 8], [7, 8, 0],
  [0, 9, 10], [9, 10, 11], [10, 11, 12], [11, 12, 0],
  [0, 13, 14], [13, 14, 15], [14, 15, 16], [15, 16, 0],
  [0, 17, 18], [17, 18, 19], [18, 19, 20], [19, 20, 21], [20, 21, 0],
  [0, 22, 0],
];
const NEIGHBOUR_FLAGS = [
  [0, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0],
  [0, 1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0],
  [0, 1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0],
  [0, 1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0],
  [0, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0],
  [0, 0, 0],
];
// Posed joints whose correctives depend on the pose (the others read no rotation).
const ACTIVE = NEIGHBOUR_FLAGS.map((flags, j) => (flags.some(Boolean) ? j : -1)).filter((j) => j >= 0);
// The identity changes these components of the offsets of the joints from their parents
// (joint, axis), in the order of the output of the network after the scale.
const BONE_OUTPUTS = [[1, 0], [1, 2], [2, 0], [3, 0], [4, 0]].flatMap(([k, axis]) =>
  ["index", "middle", "ring", "pinky", "thumb"].map((finger) => [JOINT_NAMES.indexOf(`${finger}${k}`), axis]));

const dirname = (path) => path.slice(0, path.lastIndexOf("/") + 1);

function inverse3(m, out) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
  const det = a * A + b * B + c * C;
  out[0] = A / det; out[1] = (c * h - b * i) / det; out[2] = (b * f - c * e) / det;
  out[3] = B / det; out[4] = (a * i - c * g) / det; out[5] = (c * d - a * f) / det;
  out[6] = C / det; out[7] = (b * g - a * h) / det; out[8] = (a * e - b * d) / det;
  return out;
}

/** out = a @ b for row-major 3x3 matrices. */
function mul3(a, b, out) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
  return out;
}

/** relu(w @ x + b) for a row-major (rows, x.length) matrix. */
function layer(w, b, x, rows, wOffset = 0, bOffset = 0) {
  const n = x.length;
  const out = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let sum = b[bOffset + r];
    const base = wOffset + r * n;
    for (let k = 0; k < n; k++) sum += w[base + k] * x[k];
    out[r] = sum > 0 ? sum : 0;
  }
  return out;
}

export const UHM = {
  id: "uhm",
  name: "UHM",
  group: "hand",
  url: "https://github.com/facebookresearch/UHM",
  license: "CC BY-NC 4.0 (non-commercial)",
  requirements: "template.obj and template.pkl (the UHM folder of the official repository) with ckpt.pth (the link in its README)",

  variants(paths) {
    const rig = paths.find((p) => /(^|\/)template\.pkl$/.test(p)
      && paths.includes(`${dirname(p)}template.obj`) && paths.includes(`${dirname(p)}ckpt.pth`));
    if (!rig) return [];
    const files = { rig, mesh: `${dirname(rig)}template.obj`, weights: `${dirname(rig)}ckpt.pth` };
    return [
      { key: "right", label: "Right", files },
      { key: "left", label: "Left (mirrored)", files },
    ];
  },

  async load(variant, open) {
    const { files } = variant;
    const source = open(files.weights);
    const head = await source.read(0, 4);
    if (new TextDecoder().decode(head) === "%PDF") {
      throw new Error(`${files.weights} is a PDF, not the weights: the official link returns a notice with the new location of the file`);
    }
    const mesh = parseObj(new TextDecoder().decode(await open(files.mesh).readAll()));
    const rig = toValue(loadPickle(await open(files.rig).readAll()));
    if (!rig?.local_pose || !rig?.global_pose || !rig?.skinning_weight) {
      throw new Error(`${files.rig} is not the template of UHM`);
    }
    const file = await TorchFile.open(source);
    const state = file.value.state_dict ?? file.value;
    const small = {};
    for (const [name, ref] of Object.entries(state)) {
      const key = name.replace(/^module\./, "");
      if (key === "pose_decoder.vertex.2.weight") small[key] = ref; // read joint by joint
      else if (!key.startsWith("handposer_decoder.") && key !== "pose_decoder.vertex.2.bias") {
        small[key] = (await file.read(ref)).data;
      }
    }
    return new UHMInstance(mesh, rig, small, file, variant.key);
  },
};

class UHMInstance {
  constructor(mesh, rig, state, file, side) {
    this.adapter = UHM;
    this.side = side;
    this.label = `UHM · ${side === "left" ? "Left" : "Right"}`;
    this.jointNames = JOINT_NAMES;
    this.parents = Int32Array.from(PARENTS);
    this.status = "";
    this.onChange = null;
    this.file = file;

    const V = this.V = mesh.vertices.length / 3;
    this.vTemplate = Float64Array.from(mesh.vertices, (x) => x * CM_TO_M);
    // The mirrored hand has the opposite winding.
    this.faces = Uint32Array.from(mesh.faces);
    if (side === "left") {
      const f = this.faces;
      for (let i = 0; i < f.length; i += 3) [f[i], f[i + 2]] = [f[i + 2], f[i]];
    }

    if (rig.skinning_weight.shape[0] !== V || rig.skinning_weight.shape[1] !== J) {
      throw new Error("The UHM templates do not belong together");
    }
    // Skinning weights as lists: a vertex follows a few joints.
    const weights = rig.skinning_weight.data;
    const start = new Uint32Array(V + 1), joint = [], weight = [];
    for (let v = 0; v < V; v++) {
      for (let j = 0; j < J; j++) {
        const w = weights[v * J + j];
        if (w !== 0) { joint.push(j); weight.push(w); }
      }
      start[v + 1] = joint.length;
    }
    this.skin = { start, joint: Uint8Array.from(joint), weight: Float64Array.from(weight) };

    // The rest pose: each joint relative to its parent, and the inverse of its place in
    // the template (whose translation grows with the scale of the identity).
    const local = rig.local_pose.data, world = rig.global_pose.data;
    this.localRot = new Float64Array(J * 9);
    this.localOffset = new Float64Array(J * 3);
    this.restInvRot = new Float64Array(J * 9);
    this.restInvOffset = new Float64Array(J * 3);
    const rot = new Float64Array(9);
    for (let j = 0; j < J; j++) {
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          this.localRot[j * 9 + r * 3 + c] = local[j * 16 + r * 4 + c];
          rot[r * 3 + c] = world[j * 16 + r * 4 + c];
        }
        this.localOffset[j * 3 + r] = local[j * 16 + r * 4 + 3] * MM_TO_M;
      }
      const inv = inverse3(rot, this.restInvRot.subarray(j * 9, j * 9 + 9));
      for (let r = 0; r < 3; r++) {
        let sum = 0;
        for (let c = 0; c < 3; c++) sum += inv[r * 3 + c] * world[j * 16 + c * 4 + 3] * MM_TO_M;
        this.restInvOffset[j * 3 + r] = -sum;
      }
      if (j === 0) this.rootRest = Float64Array.from(rot);
    }

    const need = (key, length) => {
      const data = state[key];
      if (!data || (length !== undefined && data.length !== length)) {
        throw new Error(`The UHM weights have no '${key}' of the expected size`);
      }
      return data;
    };
    this.net = {
      scaleW0: need("id_decoder.scale.0.weight", HIDDEN * ID_DIM),
      scaleB0: need("id_decoder.scale.0.bias", HIDDEN),
      scaleW2: need("id_decoder.scale.2.weight", (1 + BONE_OUTPUTS.length) * HIDDEN),
      scaleB2: need("id_decoder.scale.2.bias", 1 + BONE_OUTPUTS.length),
      shapeW0: need("id_decoder.vertex.0.weight", HIDDEN * ID_DIM),
      shapeB0: need("id_decoder.vertex.0.bias", HIDDEN),
      shapeW2: need("id_decoder.vertex.2.weight", V * 3 * HIDDEN),
      shapeB2: need("id_decoder.vertex.2.bias", V * 3),
      poseW0: need("pose_decoder.vertex.0.weight", POSED * HIDDEN * (POSE_FEATURES + ID_DIM)),
      poseB0: need("pose_decoder.vertex.0.bias", POSED * HIDDEN),
      poseMask: need("pose_decoder.mask", POSED * V),
    };
    this.poseRef = state["pose_decoder.vertex.2.weight"];
    if (!this.poseRef || this.poseRef.size !== POSED * V * 3 * HIDDEN) {
      throw new Error("The UHM weights have no 'pose_decoder.vertex.2.weight' of the expected size");
    }
    this.correctives = null; // for each joint of ACTIVE: { vertices, mask, weights }
    this.loading = null;

    this.params = {
      idCode: new Float64Array(ID_DIM),
      handPose: new Float64Array(POSED * 3),
      globalOrient: new Float64Array(3),
      poseCorrectives: true,
    };
  }

  paramSpec() {
    const sections = [];
    let start = 0;
    for (const [label, joints] of SECTIONS) {
      sections.push({ label, start, end: start + joints * 3 });
      start += joints * 3;
    }
    return [
      { key: "idCode", label: "Identity (latent code)", size: ID_DIM, min: -3, max: 3, step: 0.01, open: true },
      {
        key: "handPose", label: "Pose (axis-angle)", size: POSED * 3, min: -Math.PI / 2, max: Math.PI / 2,
        step: 0.01, open: true,
        labels: JOINT_NAMES.slice(1).flatMap((name) => AXES.map((a) => `${name} ${a}`)),
        sections,
      },
      {
        key: "poseCorrectives", label: "Pose correctives", type: "bool",
        note: "The pose-dependent offsets of the vertices. Their weights (830 MB of the file) are read once.",
      },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
    ];
  }

  /** Read what the current parameters need (the viewer does it in the background). */
  async prepare() {
    if (this.params.poseCorrectives && !this.correctives) await this.#loadCorrectives();
  }

  #loadCorrectives() {
    this.loading ??= (async () => {
      const { V } = this;
      const block = V * 3 * HIDDEN;
      const loaded = [];
      for (const joint of ACTIVE) {
        const all = await this.file.read(this.poseRef, joint * block, (joint + 1) * block);
        const mask = this.net.poseMask.subarray(joint * V, (joint + 1) * V);
        const vertices = [];
        for (let v = 0; v < V; v++) if (mask[v] > 0) vertices.push(v);
        const weights = new Float32Array(vertices.length * 3 * HIDDEN);
        vertices.forEach((v, n) => {
          weights.set(all.subarray(v * 3 * HIDDEN, (v + 1) * 3 * HIDDEN), n * 3 * HIDDEN);
        });
        loaded.push({
          vertices: Uint32Array.from(vertices),
          mask: Float64Array.from(vertices, (v) => mask[v] * MM_TO_M),
          weights,
        });
      }
      this.correctives = loaded;
    })();
    return this.loading;
  }

  /** Adds the pose-dependent offsets of the vertices to `rest` (metres). */
  #addPoseOffsets(rest, code, rots) {
    const { poseW0, poseB0 } = this.net;
    const features = POSE_FEATURES + ID_DIM;
    // The first two rows of each rotation, minus those of the identity; the fingertips
    // count as not rotated.
    const rows = new Float64Array(POSED * 6);
    for (let j = 0; j < POSED; j++) {
      if (JOINT_NAMES[j + 1].endsWith("4")) continue;
      for (let k = 0; k < 6; k++) rows[j * 6 + k] = rots[(j + 1) * 9 + k];
      rows[j * 6] -= 1;
      rows[j * 6 + 4] -= 1;
    }
    const x = new Float64Array(features), x0 = new Float64Array(features);
    x.set(code, POSE_FEATURES);
    x0.set(code, POSE_FEATURES);
    ACTIVE.forEach((joint, k) => {
      for (let n = 0; n < 3; n++) {
        const from = NEIGHBOURS[joint][n] * 6, flag = NEIGHBOUR_FLAGS[joint][n];
        for (let i = 0; i < 6; i++) x[n * 6 + i] = rows[from + i] * flag;
      }
      const posed = layer(poseW0, poseB0, x, HIDDEN, joint * HIDDEN * features, joint * HIDDEN);
      const rested = layer(poseW0, poseB0, x0, HIDDEN, joint * HIDDEN * features, joint * HIDDEN);
      // What the network gives for the rest pose is subtracted: only the units that
      // change count, and the bias of the last layer cancels.
      const units = [], change = [];
      for (let h = 0; h < HIDDEN; h++) {
        if (posed[h] !== rested[h]) { units.push(h); change.push(posed[h] - rested[h]); }
      }
      if (!units.length) return;
      const { vertices, mask, weights } = this.correctives[k];
      for (let n = 0; n < vertices.length; n++) {
        const v = vertices[n] * 3;
        for (let c = 0; c < 3; c++) {
          const base = (n * 3 + c) * HIDDEN;
          let sum = 0;
          for (let u = 0; u < units.length; u++) sum += weights[base + units[u]] * change[u];
          rest[v + c] += sum * mask[n];
        }
      }
    });
  }

  forward(params = this.params) {
    const { V, net } = this;
    const code = params.idCode;

    // Identity: the global scale, the offsets of the joints and those of the vertices.
    const hidden = layer(net.scaleW0, net.scaleB0, code, HIDDEN);
    const outputs = new Float64Array(1 + BONE_OUTPUTS.length);
    for (let r = 0; r < outputs.length; r++) {
      let sum = net.scaleB2[r];
      for (let h = 0; h < HIDDEN; h++) sum += net.scaleW2[r * HIDDEN + h] * hidden[h];
      outputs[r] = sum;
    }
    const scale = 2 ** outputs[0];
    const offsets = Float64Array.from(this.localOffset);
    BONE_OUTPUTS.forEach(([joint, axis], k) => { offsets[joint * 3 + axis] += outputs[1 + k] * CM_TO_M; });
    for (let i = 0; i < offsets.length; i++) offsets[i] *= scale;

    const shape = layer(net.shapeW0, net.shapeB0, code, HIDDEN);
    const units = [];
    for (let h = 0; h < HIDDEN; h++) if (shape[h] !== 0) units.push(h);
    const rest = new Float64Array(V * 3);
    for (let i = 0; i < V * 3; i++) {
      let sum = net.shapeB2[i];
      const base = i * HIDDEN;
      for (let u = 0; u < units.length; u++) sum += net.shapeW2[base + units[u]] * shape[units[u]];
      rest[i] = this.vTemplate[i] + sum * MM_TO_M;
    }

    // Rotations. The left hand is computed as the right one and mirrored at the end, so
    // its root rotation is mirrored here (M R M, M = diag(-1, 1, 1)).
    const rots = new Float64Array(J * 9);
    const sx = this.side === "left" ? -1 : 1;
    const go = params.globalOrient;
    const root = axisAngleToMatrix(go[0], go[1], go[2], rots.subarray(0, 9));
    for (const i of [1, 2, 3, 6]) root[i] *= sx;
    for (let j = 1; j < J; j++) {
      const p = params.handPose, k = (j - 1) * 3;
      axisAngleToMatrix(p[k], p[k + 1], p[k + 2], rots.subarray(j * 9, j * 9 + 9));
    }

    let status = "";
    if (params.poseCorrectives) {
      if (this.correctives) this.#addPoseOffsets(rest, code, rots);
      else {
        status = "Reading the pose correctives…";
        this.#loadCorrectives().then(() => this.onChange?.(), (err) => {
          this.status = err.message;
          this.onChange?.();
        });
      }
    }
    if (!this.loading || this.correctives || status) this.status = status;
    for (let i = 0; i < V * 3; i++) rest[i] *= scale;

    // Forward kinematics, then for each joint the transform from the template to the pose.
    const worldRot = new Float64Array(J * 9), worldPos = new Float64Array(J * 3);
    const skinRot = new Float64Array(J * 9), skinPos = new Float64Array(J * 3);
    const localRot = new Float64Array(9);
    mul3(root, this.rootRest, worldRot.subarray(0, 9));
    for (let j = 1; j < J; j++) {
      const p = PARENTS[j] * 9, q = PARENTS[j] * 3;
      mul3(this.localRot.subarray(j * 9, j * 9 + 9), rots.subarray(j * 9, j * 9 + 9), localRot);
      mul3(worldRot.subarray(p, p + 9), localRot, worldRot.subarray(j * 9, j * 9 + 9));
      for (let r = 0; r < 3; r++) {
        worldPos[j * 3 + r] = worldPos[q + r] + worldRot[p + r * 3] * offsets[j * 3]
          + worldRot[p + r * 3 + 1] * offsets[j * 3 + 1] + worldRot[p + r * 3 + 2] * offsets[j * 3 + 2];
      }
    }
    for (let j = 0; j < J; j++) {
      const w = worldRot.subarray(j * 9, j * 9 + 9);
      mul3(w, this.restInvRot.subarray(j * 9, j * 9 + 9), skinRot.subarray(j * 9, j * 9 + 9));
      for (let r = 0; r < 3; r++) {
        skinPos[j * 3 + r] = worldPos[j * 3 + r] + scale * (w[r * 3] * this.restInvOffset[j * 3]
          + w[r * 3 + 1] * this.restInvOffset[j * 3 + 1] + w[r * 3 + 2] * this.restInvOffset[j * 3 + 2]);
      }
    }

    // Linear blend skinning; the left hand is mirrored.
    const vertices = new Float64Array(V * 3);
    const { start, joint, weight } = this.skin;
    for (let v = 0; v < V; v++) {
      const x = rest[v * 3], y = rest[v * 3 + 1], z = rest[v * 3 + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let i = start[v]; i < start[v + 1]; i++) {
        const r = joint[i] * 9, t = joint[i] * 3, w = weight[i];
        ox += w * (skinRot[r] * x + skinRot[r + 1] * y + skinRot[r + 2] * z + skinPos[t]);
        oy += w * (skinRot[r + 3] * x + skinRot[r + 4] * y + skinRot[r + 5] * z + skinPos[t + 1]);
        oz += w * (skinRot[r + 6] * x + skinRot[r + 7] * y + skinRot[r + 8] * z + skinPos[t + 2]);
      }
      vertices[v * 3] = sx * ox;
      vertices[v * 3 + 1] = oy;
      vertices[v * 3 + 2] = oz;
    }
    const joints = worldPos;
    for (let j = 0; j < J; j++) joints[j * 3] *= sx;
    // Display with the wrist at the origin, like other hand models.
    const origin = [joints[0], joints[1], joints[2]];
    return { vertices, joints, faces: this.faces, parents: this.parents, origin };
  }

  /** Palm frame from posed joints (see mano.js). */
  palmFrame(joints) {
    const at = (name) => JOINT_NAMES.indexOf(name);
    return palmFrameFromJoints(joints, { wrist: 0, index: at("index1"), middle: at("middle1"), pinky: at("pinky1") }, this.side);
  }
}
