// NIMBLE (Li et al., SIGGRAPH 2022). https://github.com/reyuwei/NIMBLE_model
//
// One set of vertices in three layers (bones, muscles, skin) on a skeleton of 25 joints:
// the carpal joint, then five joints per finger, of which the last is the fingertip and
// does not rotate. Shape blend shapes, joints regressed from the bone vertices, pose
// blend shapes, linear blend skinning and, on request, the official step that pushes the
// skin out of the muscles, and the texture maps of the skin. The file holds a right hand in
// millimetres; the left hand is its mirror image.
import { TriangleBVH } from "../bvh.js";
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
const NUM_FEATURE = FINGER_JOINTS.length * 9; // 171
const FINGERS = [["Thumb", 3], ["Index", 4], ["Middle", 4], ["Ring", 4], ["Pinky", 4]];
const AXES = ["x", "y", "z"];
const MM_TO_M = 1e-3;
const MESHES = [["skin", "Skin"], ["muscle", "Muscles"], ["bone", "Bones"], ["all", "All layers"]];
const FACE_KEYS = { skin: "skin_f", muscle: "muscle_f", bone: "bone_f", all: "face" };
// The layers shown together: each one lets the ones inside it show through. The bones
// and the muscles have colours of their own; the skin has the colour of the model.
const BONE_COLOR = "#efe6cc";
const MUSCLE_COLOR = "#c0392b";
// The opacity of the bones, the muscles and the skin to start with (a parameter).
const LAYER_OPACITY = [1, 0.5, 0.2];
const REQUIRED = [
  "all_sw", "all_pbs", "jreg_bone", "shape_basis", "shape_pm_std", "shape_pm_mean", "vert", "face",
  "pose_basis", "pose_mean", "pose_pm_std", "pose_pm_mean", "bone_v_sep", "skin_v_sep",
  "skin_f", "muscle_f", "bone_f",
];
// The last entry of the file (distances between the skin vertices, most of its 330 MB) is
// only used by the collision step: the file is read up to it.
const FIRST_READ = 64 * 1024 * 1024;
// The collision step (millimetres): a skin vertex inside the muscles is moved along its
// normal to MARGIN beyond them, and its neighbours on the skin (within RADIUS, by
// geodesic distance) follow by weights that fall off with the distance.
const COLLISION = { margin: 2, radius: 30, falloff: 50, hard: 0.7 };

const FILE_PATTERN = /(^|\/)NIMBLE_DICT[^/]*\.pkl$/i;
// The texture files of the official download, next to the model file.
const TEXTURE_FILE = "NIMBLE_TEX_DICT.pkl";
const UV_FILE = "NIMBLE_TEX_FUV.pkl";
// The maps of the texture: [value of the parameter, label, key in the file]. They follow
// one another in the file (140 MB each), which is read as far as the chosen one.
const TEXTURE_MAPS = [["diffuse", "Diffuse", "diffuse"], ["normal", "Normal map", "normal"], ["specular", "Specular", "spec"]];
const TEXTURE_FIRST_READ = 160 * 1024 * 1024;
const NUM_TEXTURE = 10;

export const NIMBLE = {
  id: "nimble",
  name: "NIMBLE",
  group: "hand",
  url: "https://github.com/reyuwei/NIMBLE_model",
  license: "Unknown",
  requirements: "NIMBLE_DICT_9137.pkl (from the link in the official repository)",

  variants(paths) {
    const path = paths.find((p) => FILE_PATTERN.test(p));
    if (!path) return [];
    const files = { model: path };
    const dir = path.slice(0, path.lastIndexOf("/") + 1);
    if (paths.includes(dir + TEXTURE_FILE) && paths.includes(dir + UV_FILE)) {
      files.texture = dir + TEXTURE_FILE;
      files.uv = dir + UV_FILE;
    }
    return [
      { key: "right", label: "Right", files },
      { key: "left", label: "Left (mirrored)", files },
    ];
  },

  async load(variant, open) {
    const source = open(variant.files.model);
    const size = await source.size;
    for (let n = FIRST_READ; ; n *= 2) {
      const bytes = await source.read(0, Math.min(n, size));
      const data = toValue(loadPickle(bytes, { partial: n < size }));
      if (REQUIRED.every((key) => data?.[key] != null)) {
        // The rest of the file is read when the collision step is first asked for.
        const readAll = async () => toValue(loadPickle(await source.read(0, size)));
        const instance = new NIMBLEInstance(data, variant.key, readAll);
        if (variant.files.texture) {
          instance.textureSource = open(variant.files.texture);
          instance.uvSource = open(variant.files.uv);
        }
        return instance;
      }
      if (n >= size) throw new Error(`${variant.files.model} is not a NIMBLE model`);
    }
  },
};

class NIMBLEInstance {
  constructor(data, side, readAll = null) {
    this.adapter = NIMBLE;
    this.readAll = readAll;
    // The texture: where to read it from (set by the adapter when the files are there),
    // the maps and UV coordinates read so far, and the image that was last computed.
    this.textureSource = this.uvSource = null;
    this.textureMaps = {};
    this.textureLoading = {};
    this.uv = null;
    this.image = null;
    this.status = "";
    this.onChange = null;
    this.side = side;
    this.label = `NIMBLE · ${side === "left" ? "Left" : "Right"}`;
    this.jointNames = JOINT_NAMES;
    this.parents = Int32Array.from(PARENTS);

    this.vTemplate = data.vert.data; // (V, 3), millimetres
    const V = this.V = data.vert.shape[0];
    // The vertices are the bones, then the muscles, then the skin.
    // (Counts from the start or, if negative, from the end; plain numbers or 0-d arrays.)
    const index = (v) => (((typeof v === "number" ? v : v.data[0]) % V) + V) % V;
    const boneEnd = index(data.bone_v_sep);
    const skinStart = index(data.skin_v_sep);
    this.ranges = { bone: [0, boneEnd], muscle: [boneEnd, skinStart], skin: [skinStart, V], all: [0, V] };
    this.shapeBasis = data.shape_basis.data; // (L, 3V)
    this.L = data.shape_basis.shape[0];
    this.shapeStd = data.shape_pm_std.data;
    this.shapeMean = data.shape_pm_mean.data;
    this.posedirs = data.all_pbs.data; // (V, 3, 171)
    this.weights = data.all_sw.data; // (V, 25)
    this.poseBasis = data.pose_basis.data; // (57, 57), one component per row
    this.poseMean = data.pose_mean.data;
    this.poseStd = data.pose_pm_std.data;
    this.posePcaMean = data.pose_pm_mean.data;
    if (data.all_pbs.shape[2] !== NUM_FEATURE || this.poseMean.length !== NUM_POSE) {
      throw new Error("Unexpected pose size in the NIMBLE model");
    }

    // Rest joints as a function of the shape: regressed from the bone vertices.
    const regressor = data.jreg_bone.data; // (25, boneEnd)
    this.jointTemplate = new Float64Array(J * 3);
    this.jointShapedirs = new Float64Array(this.L * J * 3);
    for (let j = 0; j < J; j++) {
      for (let v = 0; v < boneEnd; v++) {
        const w = regressor[j * boneEnd + v];
        if (w === 0) continue;
        for (let c = 0; c < 3; c++) {
          this.jointTemplate[j * 3 + c] += w * this.vTemplate[v * 3 + c];
          for (let l = 0; l < this.L; l++) {
            this.jointShapedirs[(l * J + j) * 3 + c] += w * this.shapeBasis[l * V * 3 + v * 3 + c];
          }
        }
      }
    }

    // Faces of each mesh; the mirrored hand has the opposite winding.
    this.faces = {};
    this.modelFaces = {}; // as in the file (the hand is computed as a right hand)
    for (const [mesh, key] of Object.entries(FACE_KEYS)) {
      const f = Uint32Array.from(data[key].data);
      this.modelFaces[mesh] = Uint32Array.from(f);
      if (side === "left") for (let i = 0; i < f.length; i += 3) [f[i], f[i + 2]] = [f[i + 2], f[i]];
      this.faces[mesh] = f;
    }

    // All layers: the faces are those of the bones, then the muscles, then the skin.
    this.layerFaces = [this.faces.bone.length, this.faces.muscle.length, this.faces.skin.length];

    // For the collision step; set by #prepareCollision.
    this.collision = null;
    this.collisionLoading = null;
    if (data.skin_v_gd) this.#prepareCollision(data);

    this.params = {
      betas: new Float64Array(this.L),
      poseMode: "pca",
      numPca: 12,
      pca: new Float64Array(NUM_POSE),
      handPose: new Float64Array(NUM_POSE),
      globalOrient: new Float64Array(3),
      flatHandMean: true,
      mesh: "all", // the layers together; the skin alone is one of the options
      handleCollision: false,
      layerOpacity: Float64Array.from(LAYER_OPACITY),
      texture: "off",
      textureCoeffs: new Float64Array(NUM_TEXTURE),
    };
  }

  /** Read the UV coordinates and the texture file as far as the map `name`. */
  #loadTexture(name) {
    const key = TEXTURE_MAPS.find(([value]) => value === name)[2];
    this.textureLoading[name] ??= (async () => {
      if (!this.uv) this.#setUv(loadPickle(await this.uvSource.readAll()));
      const size = await this.textureSource.size;
      for (let n = TEXTURE_FIRST_READ; ; n *= 2) {
        const bytes = await this.textureSource.read(0, Math.min(n, size));
        const part = toValue(loadPickle(bytes, { partial: n < size }))?.[key];
        if (part?.basis && part?.mean && part?.std) {
          const count = part.basis.shape[1];
          const side = Math.round(Math.sqrt(part.mean.data.length / 3));
          if (side * side * 3 !== part.mean.data.length || part.basis.data.length !== side * side * 3 * count) {
            throw new Error("Unexpected size of the NIMBLE texture");
          }
          this.textureMaps[name] = { basis: part.basis.data, mean: part.mean.data, std: part.std.data, count, side };
          return;
        }
        if (n >= size) throw new Error(`No '${key}' map in the NIMBLE texture file`);
      }
    })();
    return this.textureLoading[name];
  }

  /** UV coordinates from the lines of the UV file: `vt u v` and `f v/vt/vn v/vt/vn v/vt/vn`. */
  #setUv(lines) {
    const coords = [], faces = [];
    for (const line of lines) {
      const [kind, ...values] = line.trim().split(/\s+/);
      if (kind === "vt") coords.push(Number(values[0]), Number(values[1]));
      else if (kind === "f") for (const corner of values) faces.push(Number(corner.split("/")[1]) - 1);
    }
    if (faces.length !== this.faces.skin.length || faces.some((i) => !(i >= 0 && i < coords.length / 2))) {
      throw new Error("The UV file does not fit the skin of the NIMBLE model");
    }
    const uvFaces = Uint32Array.from(faces);
    // As for the faces, the mirrored hand has the opposite winding.
    if (this.side === "left") {
      for (let i = 0; i < uvFaces.length; i += 3) [uvFaces[i], uvFaces[i + 2]] = [uvFaces[i + 2], uvFaces[i]];
    }
    this.uv = { coords: Float32Array.from(coords), faces: uvFaces };
    // With all layers, the faces of the skin come last; the others have no UV coordinates
    // of their own (they are not textured) and point at the first ones.
    const all = new Uint32Array(this.faces.all.length);
    all.set(uvFaces, all.length - uvFaces.length);
    this.uvAll = { coords: this.uv.coords, faces: all };
  }

  /**
   * The image of a texture map for coefficients scaled as in the official code
   * (`generate_texture`): RGBA, the first row at the top. The file has the channels in
   * the order of OpenCV (blue first).
   */
  #textureImage(name, coefficients) {
    const key = `${name}:${Array.from(coefficients).join(",")}`;
    if (this.image?.key === key) return this.image;
    const { basis, mean, std, count, side } = this.textureMaps[name];
    const active = [];
    for (let k = 0; k < Math.min(count, coefficients.length); k++) {
      if (coefficients[k] !== 0) active.push([k, coefficients[k] * std[k]]);
    }
    const pixels = side * side;
    // The array is kept while the size is the same: the page uploads it again when the version changes.
    const data = this.image?.width === side ? this.image.data : new Uint8ClampedArray(pixels * 4).fill(255);
    for (let i = 0; i < pixels; i++) {
      for (let c = 0; c < 3; c++) {
        const j = i * 3 + c;
        let value = mean[j];
        for (const [k, scale] of active) value += scale * basis[j * count + k];
        data[i * 4 + 2 - c] = value * 255; // clamped to [0, 255] and rounded
      }
    }
    this.image = { key, data, width: side, height: side, version: (this.image?.version ?? 0) + 1 };
    return this.image;
  }

  /**
   * What the collision step needs, from the whole file: the skin vertices on the outside
   * and how far a move of one vertex carries its neighbours (each column of the weights
   * is scaled to unit length, as in the official code).
   */
  #prepareCollision(data) {
    const [skinStart, V] = this.ranges.skin;
    const S = V - skinStart;
    const distance = data.skin_v_gd.data; // (S, S) geodesic distances, millimetres
    const surface = data.skin_v_surface_mask ? data.skin_v_surface_mask.data : new Uint8Array(S).fill(1);
    const near = (d) => d > 0 && d <= COLLISION.radius;
    const start = new Uint32Array(S + 1);
    for (let i = 0; i < S; i++) {
      let count = 0;
      for (let j = 0; j < S; j++) if (near(distance[i * S + j])) count++;
      start[i + 1] = start[i] + count;
    }
    const index = new Uint32Array(start[S]);
    const weight = new Float64Array(start[S]);
    const norm = new Float64Array(S);
    for (let i = 0, k = 0; i < S; i++) {
      for (let j = 0; j < S; j++) {
        const d = distance[i * S + j];
        if (!near(d)) continue;
        index[k] = j;
        weight[k] = Math.exp(-d / COLLISION.falloff);
        norm[i] += weight[k] * weight[k];
        k++;
      }
    }
    for (let k = 0; k < weight.length; k++) weight[k] /= Math.sqrt(norm[index[k]]) + 1e-6;
    this.collision = { surface, start, index, weight, bvh: null };
  }

  /** Resolves when everything that the current parameters need has been read. */
  async prepare() {
    if (this.params.handleCollision && !this.collision) await this.#loadCollision();
    if (this.#wantsTexture(this.params)) await this.#loadTexture(this.params.texture);
  }

  /** All layers: the faces are those of the bones, then the muscles, then the skin. */
  #layers(params) {
    const opacity = params.layerOpacity ?? LAYER_OPACITY;
    return [
      { count: this.layerFaces[0], color: BONE_COLOR, opacity: opacity[0] },
      { count: this.layerFaces[1], color: MUSCLE_COLOR, opacity: opacity[1] },
      { count: this.layerFaces[2], opacity: opacity[2] }, // the colour of the model, or the texture
    ];
  }

  #wantsTexture(params) {
    return Boolean(this.textureSource) && TEXTURE_MAPS.some(([value]) => value === params.texture);
  }

  #loadCollision() {
    if (!this.readAll) return Promise.reject(new Error("The model file has no data for the collision step"));
    this.collisionLoading ??= this.readAll().then((data) => {
      if (!data.skin_v_gd) throw new Error("The model file has no data for the collision step");
      this.#prepareCollision(data);
      this.status = "";
    });
    return this.collisionLoading;
  }

  /**
   * The collision step of the official code: skin vertices on the outside of the hand
   * that lie inside the muscles are moved along their normals to beyond where they leave
   * the muscles, and the skin around them follows. Nothing changes unless at least two
   * vertices are inside. `skin` (S*3, changed in place) and `muscle` are in millimetres.
   */
  #pushSkinOut(skin, muscle) {
    const { surface, start, index, weight } = this.collision;
    const S = skin.length / 3;
    const faces = this.modelFaces.skin;
    // Vertex normals: those of the faces, weighted by their areas.
    const normals = new Float64Array(S * 3);
    for (let f = 0; f < faces.length; f += 3) {
      const a = faces[f] * 3, b = faces[f + 1] * 3, c = faces[f + 2] * 3;
      const ux = skin[b] - skin[a], uy = skin[b + 1] - skin[a + 1], uz = skin[b + 2] - skin[a + 2];
      const vx = skin[c] - skin[a], vy = skin[c + 1] - skin[a + 1], vz = skin[c + 2] - skin[a + 2];
      const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      for (const v of [a, b, c]) for (let k = 0; k < 3; k++) normals[v + k] += n[k];
    }
    for (let v = 0; v < S * 3; v += 3) {
      const length = Math.max(Math.hypot(normals[v], normals[v + 1], normals[v + 2]), 1e-12);
      for (let k = 0; k < 3; k++) normals[v + k] /= length;
    }
    // A vertex is inside if the ray along its normal leaves the muscles an odd number of
    // times; only vertices within their bounding box can be.
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < muscle.length; i++) {
      if (muscle[i] < lo[i % 3]) lo[i % 3] = muscle[i];
      if (muscle[i] > hi[i % 3]) hi[i % 3] = muscle[i];
    }
    const bvh = this.collision.bvh;
    if (bvh) bvh.refit(muscle);
    else this.collision.bvh = new TriangleBVH(this.modelFaces.muscle, muscle);
    const offset = new Float64Array(S * 3);
    let inside = 0;
    for (let v = 0; v < S; v++) {
      const x = skin[v * 3], y = skin[v * 3 + 1], z = skin[v * 3 + 2];
      if (!surface[v] || x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
      const nx = normals[v * 3], ny = normals[v * 3 + 1], nz = normals[v * 3 + 2];
      const hits = this.collision.bvh.crossings(x, y, z, nx, ny, nz, { minDistance: 1e-6, sameCrossing: 1e-7 });
      if (hits.length % 2 === 0) continue;
      inside++;
      // Out of the muscles altogether: beyond the last crossing.
      const move = hits[hits.length - 1] + COLLISION.margin;
      offset[v * 3] = move * nx;
      offset[v * 3 + 1] = move * ny;
      offset[v * 3 + 2] = move * nz;
    }
    if (inside <= 1) return;
    for (let i = 0; i < S; i++) {
      let sx = 0, sy = 0, sz = 0;
      for (let k = start[i]; k < start[i + 1]; k++) {
        const j = index[k] * 3;
        sx += weight[k] * offset[j];
        sy += weight[k] * offset[j + 1];
        sz += weight[k] * offset[j + 2];
      }
      skin[i * 3] += COLLISION.hard * offset[i * 3] + (1 - COLLISION.hard) * sx;
      skin[i * 3 + 1] += COLLISION.hard * offset[i * 3 + 1] + (1 - COLLISION.hard) * sy;
      skin[i * 3 + 2] += COLLISION.hard * offset[i * 3 + 2] + (1 - COLLISION.hard) * sz;
    }
  }

  paramSpec() {
    const sections = [];
    let start = 0;
    for (const [label, joints] of FINGERS) {
      sections.push({ label, start, end: start + joints * 3 });
      start += joints * 3;
    }
    const texture = !this.textureSource ? [] : [
      {
        key: "texture", label: "Texture (on the skin)", type: "select",
        options: [["off", "Off"], ...TEXTURE_MAPS.map(([value, label]) => [value, label])],
        when: (p) => p.mesh === "skin" || p.mesh === "all",
      },
      {
        // The official demo draws the coefficients from [-0.5, 0.5]; beyond 1 the image saturates.
        key: "textureCoeffs", label: "Texture (coefficients)", size: NUM_TEXTURE, min: -1, max: 1,
        step: 0.01, when: (p) => (p.mesh === "skin" || p.mesh === "all") && p.texture !== "off",
      },
    ];
    return [
      { key: "mesh", label: "Mesh", type: "select", options: MESHES },
      {
        key: "layerOpacity", label: "Layers (opacity)", size: 3, min: 0, max: 1, step: 0.01, open: true,
        labels: ["Bones", "Muscles", "Skin"], when: (p) => p.mesh === "all",
      },
      ...texture,
      { key: "betas", label: "Shape (betas, in standard deviations)", size: this.L, min: -3, max: 3, step: 0.01, open: true },
      {
        key: "poseMode", label: "Pose", type: "select",
        options: [["pca", "PCA coefficients"], ["full", "Full (19 joints x 3, axis-angle)"]],
      },
      {
        key: "numPca", label: "PCA components", type: "select",
        options: [6, 12, 30, NUM_POSE].map((n) => [n, String(n)]),
        when: (p) => p.poseMode === "pca",
      },
      {
        key: "pca", label: "Pose (PCA, in standard deviations)", size: NUM_POSE, min: -3, max: 3, step: 0.01,
        open: true, when: (p) => p.poseMode === "pca", rowWhen: (i, p) => i < p.numPca,
      },
      {
        key: "handPose", label: "Pose (axis-angle)", size: NUM_POSE, min: -Math.PI / 2, max: Math.PI / 2,
        step: 0.01, open: true, when: (p) => p.poseMode === "full",
        labels: FINGER_JOINTS.flatMap((j) => AXES.map((a) => `${JOINT_NAMES[j].slice(0, 3)} ${a}`)),
        sections,
      },
      { key: "flatHandMean", label: "Flat hand mean (zero pose = template)", type: "bool" },
      {
        key: "handleCollision", label: "Push the skin out of the muscles", type: "bool",
        note: "The collision step of the official code. Reads the whole model file (330 MB) the first time.",
      },
      {
        key: "globalOrient", label: "Global orient (axis-angle)", size: 3, min: -Math.PI, max: Math.PI,
        step: 0.01, labels: AXES,
      },
    ];
  }

  forward(params = this.params) {
    const { V, L } = this;
    const mesh = params.mesh in this.ranges ? params.mesh : "skin";
    const [muscleStart, skinStart] = this.ranges.muscle;
    // The collision step moves the skin and needs the muscles of the same pose. Its data
    // are read on first use; the output is redrawn when they are there.
    let collide = Boolean(params.handleCollision) && (mesh === "skin" || mesh === "all");
    if (collide && !this.collision) {
      collide = false;
      if (!this.collisionLoading) {
        this.status = "Reading the data for the collision step…";
        this.#loadCollision().then(() => this.onChange?.(), (err) => {
          this.status = err.message;
          this.onChange?.();
        });
      }
    }
    let [lo, hi] = this.ranges[mesh];
    if (collide) lo = Math.min(lo, muscleStart);
    const n = (hi - lo) * 3;

    // Finger pose (57): axis-angle directly, or from PCA coefficients in standard
    // deviations. The mean pose is added unless flatHandMean.
    const pose = new Float64Array(NUM_POSE);
    if (params.poseMode === "full") {
      pose.set(params.handPose);
    } else {
      const count = Math.min(params.numPca ?? NUM_POSE, NUM_POSE);
      for (let k = 0; k < count; k++) {
        const c = params.pca[k] * this.poseStd[k] + this.posePcaMean[k];
        for (let i = 0; i < NUM_POSE; i++) pose[i] += c * this.poseBasis[k * NUM_POSE + i];
      }
    }
    if (!params.flatHandMean) for (let i = 0; i < NUM_POSE; i++) pose[i] += this.poseMean[i];

    // Shape: betas in standard deviations.
    const vertices = Float64Array.from(this.vTemplate.subarray(lo * 3, hi * 3));
    const restJoints = Float64Array.from(this.jointTemplate);
    for (let l = 0; l < L; l++) {
      const c = params.betas[l] * this.shapeStd[l] + this.shapeMean[l];
      if (c === 0) continue;
      const basis = this.shapeBasis.subarray(l * V * 3 + lo * 3, l * V * 3 + hi * 3);
      for (let i = 0; i < n; i++) vertices[i] += c * basis[i];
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
    const feature = new Float64Array(NUM_FEATURE);
    FINGER_JOINTS.forEach((j, k) => {
      const R = rots.subarray(j * 9, j * 9 + 9);
      axisAngleToMatrix(pose[k * 3], pose[k * 3 + 1], pose[k * 3 + 2], R);
      for (let i = 0; i < 9; i++) feature[k * 9 + i] = R[i] - (i % 4 === 0 ? 1 : 0);
    });
    for (let i = 0; i < n; i++) {
      const row = this.posedirs.subarray((lo * 3 + i) * NUM_FEATURE, (lo * 3 + i + 1) * NUM_FEATURE);
      let s = 0;
      for (let p = 0; p < NUM_FEATURE; p++) s += row[p] * feature[p];
      vertices[i] += s;
    }

    const out = skin(rots, restJoints, this.parents, vertices, this.weights.subarray(lo * J, hi * J));
    if (collide) {
      this.#pushSkinOut(
        out.vertices.subarray((skinStart - lo) * 3),
        out.vertices.subarray((muscleStart - lo) * 3, (skinStart - lo) * 3),
      );
      // The muscles were only computed for this step.
      const first = this.ranges[mesh][0];
      if (first > lo) out.vertices = out.vertices.subarray((first - lo) * 3);
    }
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
    // The texture, on the skin alone. Its files are read on first use; the output is
    // redrawn when they are there.
    let uv = null, texture = null;
    if ((mesh === "skin" || mesh === "all") && this.#wantsTexture(params)) {
      if (this.textureMaps[params.texture]) {
        uv = mesh === "all" ? this.uvAll : this.uv;
        texture = this.#textureImage(params.texture, params.textureCoeffs);
      } else if (!this.textureLoading[params.texture]) {
        this.status = "Reading the texture…";
        this.#loadTexture(params.texture).then(() => { this.status = ""; }, (err) => { this.status = err.message; })
          .then(() => this.onChange?.());
      }
    }
    return {
      vertices: out.vertices, joints: out.joints, faces: this.faces[mesh], parents: this.parents, origin,
      layers: mesh === "all" ? this.#layers(params) : null, uv, texture,
    };
  }

  /** Palm frame from posed joints (see mano.js). */
  palmFrame(joints) {
    const at = (name) => JOINT_NAMES.indexOf(name);
    return palmFrameFromJoints(joints, { wrist: 0, index: at("pro2"), middle: at("pro3"), pinky: at("pro5") }, this.side);
  }
}
