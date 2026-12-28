// MHR: Momentum Human Rig (Meta, 2025). https://github.com/facebookresearch/MHR
// Evaluated from the converted assets (rig.npz + lod<N>.npz). Positions are converted
// from centimetres to metres.
import { extractRegion, palmFrameFromJoints, subtreeMask } from "../geometry.js";
import { NpzFile } from "../npz.js";

const NUM_IDENTITY = 45;
const NUM_EXPRESSION = 72;
const NUM_MODEL_PARAMS = 204;
const PPJ = 7; // parameters per joint: tx ty tz rx ry rz scale
const CM_TO_M = 0.01;
const LN2 = Math.LN2;
const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const REGIONS = [
  ["left-hand", "Left hand"],
  ["right-hand", "Right hand"],
  ["body", "Body"],
];
const PREFERRED_LODS = [1, 2, 3, 0, 4, 5, 6];

export const MHR = {
  id: "mhr",
  name: "MHR",
  group: "body",
  url: "https://github.com/facebookresearch/MHR",
  license: "Apache-2.0",
  requirements: "rig.npz and lod<N>.npz (mhr-download-assets --lod 1)",

  variants(paths) {
    for (const rig of paths.filter((p) => /(^|\/)rig\.npz$/.test(p))) {
      const dir = rig.slice(0, rig.length - "rig.npz".length);
      for (const lod of PREFERRED_LODS) {
        const lodPath = `${dir}lod${lod}.npz`;
        if (!paths.includes(lodPath)) continue;
        return REGIONS.map(([key, label]) => ({ key, label, files: { rig, lod: lodPath } }));
      }
    }
    return [];
  },

  async load(variant, open) {
    const shared = await loadShared(variant.files, open);
    return new MHRInstance(shared, variant.key);
  },
};

// Rig and LOD data are shared by the instances (body, left hand, right hand) of a file pair.
const sharedCache = new Map();

function loadShared(files, open) {
  const key = `${files.rig}|${files.lod}`;
  if (!sharedCache.has(key)) {
    const promise = (async () => {
      const [rig, lod] = await Promise.all([NpzFile.open(open(files.rig)), NpzFile.open(open(files.lod))]);
      const get = async (npz, names) =>
        Object.fromEntries(await Promise.all(names.map(async (n) => [n, await npz.get(n)])));
      const r = await get(rig, [
        "joint_names", "parameter_names", "joint_parents", "joint_offsets", "joint_prerotations",
        "parameter_transform", "inverse_bind_pose", "limit_min", "limit_max",
        "limit_parameter_index", "0.sparse_indices", "0.sparse_weight",
      ]);
      const l = await get(lod, ["base_shape", "shape_vectors", "faces", "skin_indices", "skin_weights"]);
      const shared = {
        jointNames: r.joint_names.data,
        parameterNames: r.parameter_names.data.slice(0, NUM_MODEL_PARAMS),
        parents: Int32Array.from(r.joint_parents.data),
        offsets: r.joint_offsets.data,
        prerotations: r.joint_prerotations.data,
        transform: r.parameter_transform.data, // (J*7, P) row-major
        transformCols: r.parameter_transform.shape[1],
        inverseBindPose: r.inverse_bind_pose.data,
        limits: new Map(),
        sparseRows: r["0.sparse_indices"].data.subarray(0, r["0.sparse_indices"].shape[1]),
        sparseCols: r["0.sparse_indices"].data.subarray(r["0.sparse_indices"].shape[1]),
        sparseWeights: r["0.sparse_weight"].data,
        base: l.base_shape.data,
        V: l.base_shape.shape[0],
        shapeVectors: l.shape_vectors.data, // (N, V, 3)
        numShapes: l.shape_vectors.shape[0],
        faces: l.faces.data,
        skinIndices: l.skin_indices.data,
        skinWeights: l.skin_weights.data,
        K: l.skin_indices.shape[1],
        correctives: null, // (H, V, 3), loaded on demand
        numHidden: 0,
        correctivesPromise: null,
        loadCorrectives() {
          this.correctivesPromise ??= lod.get("corrective_blendshapes").then((arr) => {
            this.correctives = arr.data;
            this.numHidden = arr.shape[0];
          });
          return this.correctivesPromise;
        },
      };
      for (let k = 0; k < r.limit_parameter_index.data.length; k++) {
        shared.limits.set(r.limit_parameter_index.data[k], [r.limit_min.data[k], r.limit_max.data[k]]);
      }
      const J = shared.parents.length;
      for (let j = 1; j < J; j++) {
        if (shared.parents[j] >= j) throw new Error("MHR joints must be topologically sorted");
      }
      return shared;
    })();
    sharedCache.set(key, promise);
    promise.catch(() => sharedCache.delete(key));
  }
  return sharedCache.get(key);
}

// --- quaternion / similarity transform helpers ([t(3), q(4: x y z w), s(1)]) -----------

function quatMul(a, ao, b, bo, out, oo) {
  const ax = a[ao], ay = a[ao + 1], az = a[ao + 2], aw = a[ao + 3];
  const bx = b[bo], by = b[bo + 1], bz = b[bo + 2], bw = b[bo + 3];
  out[oo] = aw * bx + ax * bw + ay * bz - az * by;
  out[oo + 1] = aw * by - ax * bz + ay * bw + az * bx;
  out[oo + 2] = aw * bz + ax * by - ay * bx + az * bw;
  out[oo + 3] = aw * bw - ax * bx - ay * by - az * bz;
}

/** Rotate (vx, vy, vz) by the normalized quaternion at q[o..o+4]; writes to out[oo..oo+3]. */
function rotate(q, o, vx, vy, vz, out, oo) {
  const ux = q[o], uy = q[o + 1], uz = q[o + 2], w = q[o + 3];
  const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
  const ccx = uy * cz - uz * cy, ccy = uz * cx - ux * cz, ccz = ux * cy - uy * cx;
  out[oo] = vx + 2 * (w * cx + ccx);
  out[oo + 1] = vy + 2 * (w * cy + ccy);
  out[oo + 2] = vz + 2 * (w * cz + ccz);
}

function normalizeQuat(s, o) {
  const n = Math.hypot(s[o], s[o + 1], s[o + 2], s[o + 3]);
  s[o] /= n; s[o + 1] /= n; s[o + 2] /= n; s[o + 3] /= n;
}

const tmp = new Float64Array(8);

/** out[oo..oo+8] = a ∘ b (states with normalized quaternions). */
function stateMul(a, ao, b, bo, out, oo) {
  rotate(a, ao + 3, b[bo], b[bo + 1], b[bo + 2], tmp, 0);
  const as = a[ao + 7];
  const t0 = a[ao] + as * tmp[0], t1 = a[ao + 1] + as * tmp[1], t2 = a[ao + 2] + as * tmp[2];
  quatMul(a, ao + 3, b, bo + 3, tmp, 3);
  out[oo] = t0; out[oo + 1] = t1; out[oo + 2] = t2;
  out[oo + 3] = tmp[3]; out[oo + 4] = tmp[4]; out[oo + 5] = tmp[5]; out[oo + 6] = tmp[6];
  normalizeQuat(out, oo + 3);
  out[oo + 7] = as * b[bo + 7];
}

/** Euler XYZ (R = Rz Ry Rx) to quaternion. */
function eulerQuat(x, y, z, out, oo) {
  const cx = Math.cos(x / 2), sx = Math.sin(x / 2);
  const cy = Math.cos(y / 2), sy = Math.sin(y / 2);
  const cz = Math.cos(z / 2), sz = Math.sin(z / 2);
  out[oo] = sx * cy * cz - cx * sy * sz;
  out[oo + 1] = cx * sy * cz + sx * cy * sz;
  out[oo + 2] = cx * cy * sz - sx * sy * cz;
  out[oo + 3] = cx * cy * cz + sx * sy * sz;
}

// --- instance -------------------------------------------------------------------------

class MHRInstance {
  constructor(shared, region) {
    this.adapter = MHR;
    this.shared = shared;
    this.region = region;
    this.side = region === "left-hand" ? "left" : region === "right-hand" ? "right" : null;
    this.label = `MHR · ${REGIONS.find(([k]) => k === region)[1]}`;
    this.status = "";
    this.params = {
      identity: new Float64Array(NUM_IDENTITY),
      expression: new Float64Array(NUM_EXPRESSION),
      model: new Float64Array(NUM_MODEL_PARAMS),
      poseCorrectives: false,
    };
    this.#buildRegion();
  }

  #buildRegion() {
    const { parents, jointNames, V, K, skinIndices, skinWeights, faces } = this.shared;
    const J = parents.length;
    let inRegion;
    if (this.side) {
      inRegion = subtreeMask(parents, jointNames.indexOf(`${this.side[0]}_wrist`));
    } else {
      inRegion = new Uint8Array(J).fill(1);
      // "body_world" is a placement joint at the world origin (on the floor), not an
      // anatomical one: leave it out so that no bone is drawn from the pelvis to it.
      const world = jointNames.indexOf("body_world");
      if (world >= 0) inRegion[world] = 0;
    }
    const region = extractRegion({
      parents, jointMask: inRegion, numVertices: V, faces,
      regionWeight: (v) => {
        let w = 0;
        for (let k = 0; k < K; k++) if (inRegion[skinIndices[v * K + k]]) w += skinWeights[v * K + k];
        return this.side ? w : 1;
      },
    });
    const { jointMap } = region;
    this.regionJoints = region.joints;
    this.regionParents = region.parents;
    this.vertexIndices = region.vertexIndices;
    this.faces = region.faces;

    if (this.side) {
      const s = this.side[0];
      const local = (name) => jointMap.get(jointNames.indexOf(`${s}_${name}`));
      this.palmJoints = { wrist: local("wrist"), index: local("index1"), middle: local("middle1"), pinky: local("pinky1") };
    }
  }

  /** Load what `params` needs before forward() (used by scripts; the UI loads lazily). */
  async prepare(params = this.params) {
    if (params.poseCorrectives) await this.shared.loadCorrectives();
  }

  // --- UI -------------------------------------------------------------------------------

  #range(i) {
    const lim = this.shared.limits.get(i);
    if (lim && lim[1] - lim[0] > 1e-6) return lim;
    const name = this.shared.parameterNames[i];
    if (/_t[xyz]$/.test(name)) return [-100, 100]; // centimetres
    if (/^scale_|_flexible$/.test(name)) return [-1, 1];
    return [-Math.PI, Math.PI];
  }

  #group(key, label, names, { open = false, labelOf = (n) => n, sections } = {}) {
    const indices = names
      .map((n) => this.shared.parameterNames.indexOf(n))
      .filter((i) => i >= 0 && !this.#locked(i));
    return {
      key, label, size: indices.length, indices, open, step: 0.01,
      min: indices.map((i) => this.#range(i)[0]),
      max: indices.map((i) => this.#range(i)[1]),
      labels: indices.map((i) => labelOf(this.shared.parameterNames[i])),
      sections: sections?.(indices.map((i) => this.shared.parameterNames[i])),
    };
  }

  #locked(i) {
    const lim = this.shared.limits.get(i);
    return lim !== undefined && lim[1] - lim[0] <= 1e-6;
  }

  #fingerNames(s) {
    const names = this.shared.parameterNames;
    const out = [];
    for (const finger of FINGERS) {
      const re = new RegExp(`^${s}_${finger}(\\d)_r([xyz])$`);
      out.push(...names.filter((n) => re.test(n)).sort((a, b) => {
        const [, ja, aa] = re.exec(a);
        const [, jb, ab] = re.exec(b);
        return ja - jb || aa.localeCompare(ab);
      }));
    }
    return out;
  }

  paramSpec() {
    const names = this.shared.parameterNames;
    const corrective = {
      key: "poseCorrectives", type: "bool",
      label: "Pose correctives",
      note: "Corrects skinning artifacts at bent joints (e.g. knuckles), as in the official model. "
        + "Loads ~660 MB at LOD 1 when first enabled.",
    };
    const fingerSections = (list) => FINGERS.map((finger) => {
      const start = list.findIndex((n) => n.includes(`_${finger}`));
      const end = list.length - [...list].reverse().findIndex((n) => n.includes(`_${finger}`));
      return { label: finger[0].toUpperCase() + finger.slice(1), start, end };
    }).filter((sec) => sec.start >= 0);

    if (this.side) {
      const s = this.side[0];
      const strip = (n) => n.replace(new RegExp(`^(scale_)?${s}_`), "").replace(/_r([xyz])$/, " r$1");
      return [
        {
          key: "identity", label: "Hand shape (identity)", size: 5, indices: [40, 41, 42, 43, 44],
          min: -3, max: 3, step: 0.01, open: true,
        },
        this.#group("model", "Finger pose", this.#fingerNames(s), {
          open: true, labelOf: strip, sections: fingerSections,
        }),
        this.#group("model", "Wrist", [`${s}_wrist_ry`, `${s}_wrist_rz`, `${s}_lowarm_twist`], { labelOf: strip }),
        this.#group("model", "Hand proportions",
          names.filter((n) => n.startsWith(`scale_${s}_`)), { labelOf: strip }),
        corrective,
      ];
    }

    const is = (re) => names.filter((n) => re.test(n));
    const handRe = /^[rl]_(thumb|index|middle|ring|pinky)\d_r[xyz]$/;
    return [
      {
        key: "identity", label: "Identity", size: NUM_IDENTITY, min: -3, max: 3, step: 0.01, open: true,
        sections: [{ label: "Body", start: 0, end: 20 }, { label: "Head", start: 20, end: 40 },
          { label: "Hands", start: 40, end: 45 }],
      },
      { key: "expression", label: "Expression", size: NUM_EXPRESSION, min: -1, max: 1, step: 0.01 },
      this.#group("model", "Root", is(/^root_/)),
      this.#group("model", "Torso and head", is(/^(spine|neck|head)/)),
      this.#group("model", "Arms", is(/^[rl]_(clavicle|uparm|elbow|lowarm|wrist)/)),
      this.#group("model", "Legs", is(/^[rl]_(upleg|knee|lowleg|foot|ball|subtalar|talocrural)/)),
      this.#group("model", "Hands", is(handRe)),
      this.#group("model", "Proportions", is(/^scale_|_flexible$/).filter((n) => !/_(foot|subtalar|talocrural|ball)_r[xyz]_flexible$/.test(n))),
      corrective,
    ];
  }

  // --- evaluation -------------------------------------------------------------------------

  forward(params = this.params) {
    const sh = this.shared;
    const J = sh.parents.length;
    const P = sh.transformCols;

    // Joint parameters from model parameters (linear).
    const jp = new Float64Array(J * PPJ);
    const mp = params.model;
    for (let n = 0; n < NUM_MODEL_PARAMS; n++) {
      const value = mp[n];
      if (value === 0) continue;
      for (let d = 0; d < J * PPJ; d++) {
        const w = sh.transform[d * P + n];
        if (w !== 0) jp[d] += w * value;
      }
    }

    // Forward kinematics.
    const state = new Float64Array(J * 8);
    const local = new Float64Array(8);
    const eq = new Float64Array(4);
    for (let j = 0; j < J; j++) {
      const o = j * PPJ;
      local[0] = jp[o] + sh.offsets[j * 3];
      local[1] = jp[o + 1] + sh.offsets[j * 3 + 1];
      local[2] = jp[o + 2] + sh.offsets[j * 3 + 2];
      eulerQuat(jp[o + 3], jp[o + 4], jp[o + 5], eq, 0);
      quatMul(sh.prerotations, j * 4, eq, 0, local, 3);
      normalizeQuat(local, 3);
      local[7] = Math.exp(LN2 * jp[o + 6]);
      const p = sh.parents[j];
      if (p < 0) state.set(local, j * 8);
      else stateMul(state, p * 8, local, 0, state, j * 8);
    }

    // Rest vertices of the region: base shape + identity / expression blend shapes.
    const idx = this.vertexIndices;
    const n = idx.length;
    const V = sh.V;
    const rest = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const v = idx[i] * 3;
      rest[i * 3] = sh.base[v]; rest[i * 3 + 1] = sh.base[v + 1]; rest[i * 3 + 2] = sh.base[v + 2];
    }
    const coeffs = [...params.identity, ...params.expression];
    for (let c = 0; c < Math.min(coeffs.length, sh.numShapes); c++) {
      const w = coeffs[c];
      if (w === 0) continue;
      const base = c * V * 3;
      for (let i = 0; i < n; i++) {
        const v = base + idx[i] * 3;
        rest[i * 3] += w * sh.shapeVectors[v];
        rest[i * 3 + 1] += w * sh.shapeVectors[v + 1];
        rest[i * 3 + 2] += w * sh.shapeVectors[v + 2];
      }
    }

    // Pose correctives.
    this.status = "";
    if (params.poseCorrectives) {
      if (sh.correctives) {
        this.#addCorrectives(jp, rest);
      } else {
        this.status = "Loading pose correctives…";
        sh.loadCorrectives().then(
          () => this.onChange?.(),
          (err) => { this.status = `Could not load pose correctives: ${err.message}`; this.onChange?.(); },
        );
      }
    }

    // Linear blend skinning.
    const js = new Float64Array(J * 8);
    for (let j = 0; j < J; j++) stateMul(state, j * 8, sh.inverseBindPose, j * 8, js, j * 8);
    const vertices = new Float64Array(n * 3);
    const moved = new Float64Array(3);
    const K = sh.K;
    for (let i = 0; i < n; i++) {
      const v = idx[i];
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < K; k++) {
        const w = sh.skinWeights[v * K + k];
        if (w <= 1e-5) continue;
        const o = sh.skinIndices[v * K + k] * 8;
        const s = js[o + 7];
        rotate(js, o + 3, s * rest[i * 3], s * rest[i * 3 + 1], s * rest[i * 3 + 2], moved, 0);
        x += w * (js[o] + moved[0]);
        y += w * (js[o + 1] + moved[1]);
        z += w * (js[o + 2] + moved[2]);
      }
      vertices[i * 3] = x * CM_TO_M;
      vertices[i * 3 + 1] = y * CM_TO_M;
      vertices[i * 3 + 2] = z * CM_TO_M;
    }

    const joints = new Float64Array(this.regionJoints.length * 3);
    this.regionJoints.forEach((j, i) => {
      joints[i * 3] = state[j * 8] * CM_TO_M;
      joints[i * 3 + 1] = state[j * 8 + 1] * CM_TO_M;
      joints[i * 3 + 2] = state[j * 8 + 2] * CM_TO_M;
    });
    const origin = this.side ? [joints[0], joints[1], joints[2]] : null;
    return { vertices, joints, faces: this.faces, parents: this.regionParents, origin, vertexIndices: idx };
  }

  #addCorrectives(jp, rest) {
    const sh = this.shared;
    const J = sh.parents.length;
    // 6D rotation features of the joints that define the local pose (all but the first two).
    const feat = new Float64Array((J - 2) * 6);
    for (let j = 2; j < J; j++) {
      const o = j * PPJ;
      const cx = Math.cos(jp[o + 3]), sx = Math.sin(jp[o + 3]);
      const cy = Math.cos(jp[o + 4]), sy = Math.sin(jp[o + 4]);
      const cz = Math.cos(jp[o + 5]), sz = Math.sin(jp[o + 5]);
      const f = (j - 2) * 6;
      // Columns 0 and 1 of Rz Ry Rx, minus the identity.
      feat[f] = cy * cz - 1;
      feat[f + 1] = cy * sz;
      feat[f + 2] = -sy;
      feat[f + 3] = sx * sy * cz - cx * sz;
      feat[f + 4] = sx * sy * sz + cx * cz - 1;
      feat[f + 5] = sx * cy;
    }
    const hidden = new Float64Array(sh.numHidden);
    for (let k = 0; k < sh.sparseWeights.length; k++) {
      hidden[sh.sparseRows[k]] += sh.sparseWeights[k] * feat[sh.sparseCols[k]];
    }
    const idx = this.vertexIndices;
    const V3 = sh.V * 3;
    for (let h = 0; h < hidden.length; h++) {
      const a = hidden[h];
      if (a <= 0) continue; // ReLU
      const base = h * V3;
      for (let i = 0; i < idx.length; i++) {
        const v = base + idx[i] * 3;
        rest[i * 3] += a * sh.correctives[v];
        rest[i * 3 + 1] += a * sh.correctives[v + 1];
        rest[i * 3 + 2] += a * sh.correctives[v + 2];
      }
    }
  }

  palmFrame(joints) {
    return this.side ? palmFrameFromJoints(joints, this.palmJoints, this.side) : null;
  }
}
