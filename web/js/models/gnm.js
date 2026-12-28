// GNM (Google, 2026): body, hands and face. https://github.com/google/GNM
// Evaluated from the official file of GNM Body v4.0 (gnm_body.npz). The hands are the parts
// of the body from the wrists on, as in hand2hand.models.gnm.
import { axisAngleToMatrix, extractRegion, palmFrameFromJoints, subtreeMask } from "../geometry.js";
import { NpzFile } from "../npz.js";

const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const AXES = ["x", "y", "z"];
const HALF_PI = Math.PI / 2;
const RIG = "deformation_rig/";
const REGIONS = [
  ["left-hand", "Left hand"],
  ["right-hand", "Right hand"],
  ["body", "Body"],
];
const ARRAYS = [
  "variant", "rotation_frame", "template_vertex_positions", "template_joint_positions",
  "vertex_identity_basis", "joint_identity_basis", "identity_names", "joint_names",
  "joint_parent_indices", "triangles", "bone_aligned_template_joint_orientations",
  "skeletal_pca_mapping", `${RIG}skinning_weights`, `${RIG}control_joint_indices`,
  `${RIG}twist_driver_indices`, `${RIG}twist_fractions`,
];

const cap = (s) => s[0].toUpperCase() + s.slice(1);
const words = (s) => cap(s.replaceAll("_", " "));

export const GNM = {
  id: "gnm",
  name: "GNM",
  group: "body",
  url: "https://github.com/google/GNM",
  license: "Apache-2.0",
  requirements: "gnm/v4_0/gnm_body.npz (google/gnm-v4 on Hugging Face)",

  variants(paths) {
    const model = paths.find((p) => /(^|\/)gnm_body\.npz$/.test(p));
    return model ? REGIONS.map(([key, label]) => ({ key, label, files: { model } })) : [];
  },

  async load(variant, open) {
    const shared = await loadShared(variant.files.model, open);
    if (variant.key === "body") await shared.loadExpression();
    return new GNMInstance(shared, variant.key);
  },
};

// The model file is shared by the body and the two hands.
const sharedCache = new Map();

function loadShared(path, open) {
  if (!sharedCache.has(path)) {
    const promise = (async () => {
      const npz = await NpzFile.open(open(path));
      const d = Object.fromEntries(await Promise.all(ARRAYS.map(async (n) => [n, await npz.get(n)])));
      const [variant, frame] = [d.variant.data[0], d.rotation_frame.data[0]];
      if (variant !== "body" || frame !== "bone_aligned") {
        throw new Error(`${path} is not GNM Body with bone-aligned rotations (${variant}, ${frame})`);
      }
      const shared = {
        template: d.template_vertex_positions.data,
        V: d.template_vertex_positions.shape[0],
        joints: d.template_joint_positions.data,
        identityBasis: d.vertex_identity_basis.data, // (I, V, 3)
        jointBasis: d.joint_identity_basis.data, // (I, J, 3)
        identityNames: d.identity_names.data,
        identityStd: identityStd(d.identity_names.data.length, d.skeletal_pca_mapping),
        jointNames: d.joint_names.data,
        parents: Int32Array.from(d.joint_parent_indices.data),
        faces: d.triangles.data,
        axes: d.bone_aligned_template_joint_orientations.data, // (J, 3, 3), row-major
        rigWeights: d[`${RIG}skinning_weights`].data, // (D, V)
        followed: d[`${RIG}control_joint_indices`].data,
        drivers: d[`${RIG}twist_driver_indices`].data,
        fractions: d[`${RIG}twist_fractions`].data,
        expressionBasis: null, // (E, V, 3), for the body only
        expressionNames: [],
        expressionPromise: null,
        loadExpression() {
          this.expressionPromise ??= Promise.all([npz.get("expression_basis"), npz.get("expression_names")])
            .then(([basis, names]) => {
              this.expressionBasis = basis.data;
              this.expressionNames = names.data;
            });
          return this.expressionPromise;
        },
      };
      shared.parents.forEach((p, j) => {
        if (p >= j) throw new Error("GNM joints must be topologically sorted");
      });
      return shared;
    })();
    sharedCache.set(path, promise);
    promise.catch(() => sharedCache.delete(path));
  }
  return sharedCache.get(path);
}

/** Standard deviation of each identity coefficient: the lengths of the bones come first. */
function identityStd(count, mapping) {
  const std = new Float64Array(count).fill(1);
  const [rows, cols] = mapping.shape;
  for (let c = 0; c < cols; c++) {
    let sum = 0;
    for (let r = 0; r < rows; r++) sum += mapping.data[r * cols + c] ** 2;
    std[c] = Math.sqrt(sum);
  }
  return std;
}

/**
 * Angle of the twist of an axis-angle rotation about a unit axis (swing-twist), not wrapped
 * to half a turn.
 */
function twistAngle(x, y, z, ax, ay, az) {
  const angle = Math.hypot(x, y, z);
  const scale = angle < 1e-6 ? 0.5 : Math.sin(angle / 2) / angle;
  return 2 * Math.atan2(scale * (x * ax + y * ay + z * az), Math.cos(angle / 2));
}

/** out = a * b for row-major 3x3 matrices. */
function mul3(a, b, out) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
  return out;
}

class GNMInstance {
  constructor(shared, region) {
    this.adapter = GNM;
    this.shared = shared;
    this.side = region === "body" ? null : region.split("-")[0];
    this.label = `GNM · ${REGIONS.find(([k]) => k === region)[1]}`;
    this.#build();
    this.params = {
      identity: new Float64Array(this.identityIndex.length),
      expression: new Float64Array(this.side ? 0 : shared.expressionNames.length),
      globalOrient: new Float64Array(3),
      [this.poseKey]: new Float64Array((this.joints.length - 1) * 3),
    };
  }

  #build() {
    const sh = this.shared;
    const J = sh.parents.length;
    const D = sh.followed.length;
    const jointMask = this.side
      ? subtreeMask(sh.parents, sh.jointNames.indexOf(`${this.side}_hand`))
      : new Uint8Array(J).fill(1);
    const region = extractRegion({
      parents: sh.parents, jointMask, numVertices: sh.V, faces: sh.faces,
      regionWeight: (v) => {
        if (!this.side) return 1;
        let w = 0;
        for (let d = 0; d < D; d++) if (jointMask[sh.followed[d]]) w += sh.rigWeights[d * sh.V + v];
        return w;
      },
    });
    this.poseKey = this.side ? "handPose" : "bodyPose";
    this.joints = region.joints;
    this.parents = region.parents;
    this.vertexIndices = region.vertexIndices;
    this.faces = region.faces;
    this.jointNames = [...region.joints].map((j) => sh.jointNames[j]);

    // Identity coefficients that act on this part.
    const prefixes = this.side ? [`skel_${this.side}_hand`, "body_", "hand_"] : [""];
    this.identityIndex = [...sh.identityNames.keys()]
      .filter((i) => prefixes.some((p) => sh.identityNames[i].startsWith(p)));

    // Joints of the skinning: the one of the skeleton that each follows and, for those that
    // twist about the bone at their joint, whose twist and how much of it. In a hand there
    // are only the joints of the skeleton: what is on the forearm goes to the wrist.
    this.rig = [];
    for (let d = 0; d < D; d++) {
      const joint = region.jointMap.get(sh.followed[d]);
      if (joint === undefined) continue;
      const driver = this.side ? -1 : sh.drivers[d];
      this.rig.push({ row: d, joint, driver, scale: sh.fractions[d] - (driver === joint ? 1 : 0) });
    }

    // Skinning weights that are not zero, vertex after vertex.
    const starts = [0], ids = [], weights = [];
    for (const v of this.vertexIndices) {
      let sum = 0;
      this.rig.forEach(({ row }, k) => {
        const w = sh.rigWeights[row * sh.V + v];
        if (w === 0) return;
        ids.push(k);
        weights.push(w);
        sum += w;
      });
      if (this.side) { // the rig starts with the wrist
        ids.push(0);
        weights.push(1 - sum);
      } else { // one in single precision only
        for (let k = starts.at(-1); k < weights.length; k++) weights[k] /= sum;
      }
      starts.push(ids.length);
    }
    this.skinStarts = Int32Array.from(starts);
    this.skinIds = Int32Array.from(ids);
    this.skinWeights = Float64Array.from(weights);

    if (this.side) {
      const local = (name) => this.jointNames.indexOf(`${this.side}_hand${name}`);
      this.palmJoints = {
        wrist: 0, index: local("_index_1"), middle: local("_middle_1"), pinky: local("_pinky_1"),
      };
    }
  }

  // --- UI -------------------------------------------------------------------------------

  /** Sliders for the identity coefficients whose names start with one of `prefixes`. */
  #identityGroup(label, prefixes, open = false) {
    const names = this.identityIndex.map((i) => this.shared.identityNames[i]);
    const indices = [...names.keys()].filter((i) => prefixes.some((p) => names[i].startsWith(p)));
    const range = indices.map((i) => 3 * this.shared.identityStd[this.identityIndex[i]]);
    return {
      key: "identity", label, size: indices.length, indices, open,
      min: range.map((r) => -r), max: range, step: range[0] < 1 ? 0.001 : 0.01,
      labels: indices.map((i) => names[i].replace(/^skel_/, "").replaceAll("_", " ")),
    };
  }

  /** Sliders for the rotations of the joints that `test` accepts. */
  #poseGroup(label, test, { open = false, strip = "", sections } = {}) {
    const joints = this.jointNames
      .map((name, j) => ({ name, j }))
      // The joints at the fingertips do not move anything.
      .filter(({ name, j }) => j > 0 && test(name) && !name.endsWith("_4"));
    return {
      key: this.poseKey, label, size: joints.length * 3, open,
      indices: joints.flatMap(({ j }) => AXES.map((_, k) => (j - 1) * 3 + k)),
      min: -HALF_PI, max: HALF_PI, step: 0.01, sections,
      labels: joints.flatMap(({ name }) => AXES.map((a) => `${name.replace(strip, "").replaceAll("_", " ")} ${a}`)),
    };
  }

  #handGroup(side, options) {
    const prefix = `${side}_hand_`;
    return this.#poseGroup(`${cap(side)} hand pose (axis-angle, z: twist)`, (n) => n.startsWith(prefix), {
      strip: prefix, sections: FINGERS.map((f, i) => ({ label: cap(f), start: i * 9, end: i * 9 + 9 })), ...options,
    });
  }

  paramSpec() {
    const orient = {
      key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
      step: 0.01, labels: AXES,
    };
    if (this.side) {
      return [
        this.#identityGroup("Hand shape", ["hand_"], true),
        this.#identityGroup("Bone lengths (change relative to the template)", ["skel_"]),
        this.#identityGroup("Body build", ["body_"]),
        this.#handGroup(this.side, { open: true }),
        orient,
      ];
    }
    const names = this.shared.expressionNames;
    const regions = [...new Set(names.map((n) => n.replace(/_(\d+|mean)$/, "")))];
    const isFinger = (n) => /_hand_/.test(n);
    const isLeg = (n) => /_(leg|knee|foot|toe_base)$/.test(n);
    const isArm = (n) => /_(shoulder|arm|elbow|hand)$/.test(n);
    return [
      this.#identityGroup("Body build", ["body_"], true),
      this.#identityGroup("Bone lengths (change relative to the template)", ["skel_"]),
      this.#identityGroup("Face shape", ["face_"]),
      this.#identityGroup("Hand shape", ["hand_"]),
      this.#identityGroup("Teeth and eyes", ["teeth_", "eyes_"]),
      {
        key: "expression", label: "Expression", size: names.length, min: -3, max: 3, step: 0.01,
        labels: names.map((n) => n.replaceAll("_", " ")),
        sections: regions.map((r) => {
          const at = [...names.keys()].filter((i) => names[i].startsWith(r));
          return { label: words(r), start: at[0], end: at.at(-1) + 1 };
        }),
      },
      orient,
      this.#poseGroup("Torso, head and eyes (axis-angle, z: twist)", (n) => !isFinger(n) && !isLeg(n) && !isArm(n)),
      this.#poseGroup("Arms (axis-angle, z: twist)", isArm),
      this.#poseGroup("Legs (axis-angle, z: twist)", isLeg),
      this.#handGroup("left"),
      this.#handGroup("right"),
    ];
  }

  // --- evaluation -------------------------------------------------------------------------

  forward(params = this.params) {
    const sh = this.shared;
    const J = this.joints.length;
    const n = this.vertexIndices.length;

    // Rest joints and vertices. Those of a hand are relative to its wrist.
    const restJoints = new Float64Array(J * 3);
    const root = [0, 0, 0];
    const addJoints = (source, offset, w) => {
      for (let j = 0; j < J; j++) {
        for (let k = 0; k < 3; k++) restJoints[j * 3 + k] += w * source[offset + this.joints[j] * 3 + k];
      }
    };
    const rest = new Float64Array(n * 3);
    const addVertices = (source, offset, w) => {
      for (let i = 0; i < n; i++) {
        const v = offset + this.vertexIndices[i] * 3;
        rest[i * 3] += w * source[v];
        rest[i * 3 + 1] += w * source[v + 1];
        rest[i * 3 + 2] += w * source[v + 2];
      }
    };
    addJoints(sh.joints, 0, 1);
    addVertices(sh.template, 0, 1);
    this.identityIndex.forEach((component, i) => {
      const w = params.identity[i];
      if (w === 0) return;
      addJoints(sh.jointBasis, component * sh.parents.length * 3, w);
      addVertices(sh.identityBasis, component * sh.V * 3, w);
    });
    params.expression.forEach((w, i) => {
      if (w !== 0) addVertices(sh.expressionBasis, i * sh.V * 3, w);
    });
    if (this.side) {
      for (let k = 0; k < 3; k++) root[k] = restJoints[k];
      for (let i = 0; i < restJoints.length; i++) restJoints[i] -= root[i % 3];
      for (let i = 0; i < rest.length; i++) rest[i] -= root[i % 3];
    }

    // Rotations about the world axes: those of the joints are given about the bone's.
    const rotations = new Float64Array(J * 3);
    rotations.set(params.globalOrient, 0);
    const pose = params[this.poseKey];
    for (let j = 1; j < J; j++) {
      const B = this.joints[j] * 9;
      const o = (j - 1) * 3;
      for (let k = 0; k < 3; k++) {
        rotations[j * 3 + k] = sh.axes[B + k * 3] * pose[o]
          + sh.axes[B + k * 3 + 1] * pose[o + 1] + sh.axes[B + k * 3 + 2] * pose[o + 2];
      }
    }

    // Forward kinematics.
    const world = Array.from({ length: J }, () => new Float64Array(9));
    const joints = new Float64Array(J * 3);
    const local = new Float64Array(9);
    for (let j = 0; j < J; j++) {
      axisAngleToMatrix(rotations[j * 3], rotations[j * 3 + 1], rotations[j * 3 + 2], local);
      const p = this.parents[j];
      if (p < 0) {
        world[j].set(local);
        for (let k = 0; k < 3; k++) joints[j * 3 + k] = restJoints[j * 3 + k];
        continue;
      }
      mul3(world[p], local, world[j]);
      const R = world[p];
      const x = restJoints[j * 3] - restJoints[p * 3];
      const y = restJoints[j * 3 + 1] - restJoints[p * 3 + 1];
      const z = restJoints[j * 3 + 2] - restJoints[p * 3 + 2];
      for (let k = 0; k < 3; k++) {
        joints[j * 3 + k] = joints[p * 3 + k] + R[k * 3] * x + R[k * 3 + 1] * y + R[k * 3 + 2] * z;
      }
    }

    // Transforms (3x4) of the joints of the skinning, from the rest pose.
    const skin = new Float64Array(this.rig.length * 12);
    const twist = new Float64Array(9);
    const turned = new Float64Array(9);
    this.rig.forEach(({ joint, driver, scale }, r) => {
      let R = world[joint];
      if (driver >= 0) {
        const B = this.joints[joint] * 9;
        const ax = sh.axes[B + 2], ay = sh.axes[B + 5], az = sh.axes[B + 8]; // along the bone
        const angle = scale * twistAngle(
          rotations[driver * 3], rotations[driver * 3 + 1], rotations[driver * 3 + 2], ax, ay, az,
        );
        axisAngleToMatrix(ax * angle, ay * angle, az * angle, twist);
        R = mul3(R, twist, turned);
      }
      const x = restJoints[joint * 3], y = restJoints[joint * 3 + 1], z = restJoints[joint * 3 + 2];
      for (let k = 0; k < 3; k++) {
        const o = r * 12 + k * 4;
        skin[o] = R[k * 3];
        skin[o + 1] = R[k * 3 + 1];
        skin[o + 2] = R[k * 3 + 2];
        skin[o + 3] = joints[joint * 3 + k] - (R[k * 3] * x + R[k * 3 + 1] * y + R[k * 3 + 2] * z);
      }
    });

    const vertices = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2];
      for (let s = this.skinStarts[i]; s < this.skinStarts[i + 1]; s++) {
        const w = this.skinWeights[s];
        const o = this.skinIds[s] * 12;
        vertices[i * 3] += w * (skin[o] * x + skin[o + 1] * y + skin[o + 2] * z + skin[o + 3]);
        vertices[i * 3 + 1] += w * (skin[o + 4] * x + skin[o + 5] * y + skin[o + 6] * z + skin[o + 7]);
        vertices[i * 3 + 2] += w * (skin[o + 8] * x + skin[o + 9] * y + skin[o + 10] * z + skin[o + 11]);
      }
    }
    return {
      vertices, joints, faces: this.faces, parents: this.parents, vertexIndices: this.vertexIndices,
      origin: this.side ? [joints[0], joints[1], joints[2]] : null,
    };
  }

  palmFrame(joints) {
    return this.side ? palmFrameFromJoints(joints, this.palmJoints, this.side) : null;
  }
}
