// DART (Gao et al., NeurIPS 2022 Datasets and Benchmarks). https://dart2022.github.io/
//
// The MANO hand with a longer wrist (842 vertices), painted textures for that mesh, and
// accessories to wear on it. The pose and shape are those of MANO, so the MANO files are
// needed as well as the DART download. Same rules as the Python `hand2hand.models.dart`.
import { nearestRotation, skin } from "../geometry.js";
import { parseObj } from "../obj.js";
import { MANO, MANOInstance, readMano } from "./mano.js";

const MESH_PATTERN = /(^|\/)mano\+\+ template\/hand_01\.obj$/i;
const TEXTURE_PATTERN = /(?:^|\/)texture&accessories\/(?:basic\/([^/]+\/[^/]+)|(bandage)|(glove)\/basic)\/([^/]+)\.png$/;
const ACCESSORY_PATTERN = new RegExp("(?:^|/)texture&accessories/"
  + "(?:(bracelet|rings|watch|wristband)/[^/]+/((?:man|women)\\d+)"
  + "|(glove)/(?:lace/lace\\d+/(lace\\d+_\\d+)|motor/motor\\d+/(motor\\d+)))\\.png$");
const ACCESSORY_LABELS = { watch: "Watch", bracelet: "Bracelet", wristband: "Wristband", rings: "Ring", glove: "Glove" };
// An accessory is rigid if it is a ring or if the skin around it belongs to the wrist by at
// least this share (one of the bracelets has a chain to a ring on the little finger).
const WRIST_SHARE = 0.95;
const NEIGHBOURS = 4; // skin vertices that a vertex of a soft accessory follows
const byName = new Intl.Collator("en", { numeric: true }).compare;

/** The textures of the hand among `paths`: Map of set -> [{ name, path }]. */
function findTextures(paths) {
  const sets = new Map();
  for (const path of paths) {
    const match = TEXTURE_PATTERN.exec(path);
    if (!match) continue;
    const [, skin, bandage, glove, name] = match;
    // Among these, two of every three images are pictures of the rendered hand.
    const number = /^yellow2_(\d+)$/.exec(name);
    if (number && Number(number[1]) % 3) continue;
    const set = skin ?? bandage ?? glove;
    if (!sets.has(set)) sets.set(set, []);
    sets.get(set).push({ name, path });
  }
  for (const list of sets.values()) list.sort((a, b) => byName(a.name, b.name));
  return new Map([...sets].sort(([a], [b]) => (a < b ? -1 : 1)));
}

/** The accessories among `paths`: Map of kind -> [{ name, image, mesh }]. */
function findAccessories(paths) {
  const kinds = new Map(Object.keys(ACCESSORY_LABELS).map((kind) => [kind, []]));
  const all = new Set(paths);
  for (const image of paths) {
    const match = ACCESSORY_PATTERN.exec(image);
    if (!match) continue;
    const name = match[2] ?? match[4] ?? match[5];
    // The lace gloves are one mesh with several images.
    const mesh = match[4] ? `${image.split("/").slice(0, -2).join("/")}/lace.obj` : image.replace(/png$/, "obj");
    if (all.has(mesh)) kinds.get(match[1] ?? match[3]).push({ name, image, mesh });
  }
  for (const [kind, list] of kinds) {
    if (list.length) list.sort((a, b) => byName(a.name, b.name));
    else kinds.delete(kind);
  }
  return kinds;
}

const setLabel = (set) => (set.charAt(0).toUpperCase() + set.slice(1)).replace("/", " · ");

export const DART = {
  id: "dart",
  name: "DART",
  group: "hand",
  url: "https://dart2022.github.io/",
  license: "Unknown; the mesh is based on MANO (non-commercial research only)",
  requirements: "the extracted DART download (template mesh/ and texture&accessories/) and the MANO files",

  variants(paths) {
    const mesh = paths.find((p) => MESH_PATTERN.test(p));
    if (!mesh) return [];
    const textures = findTextures(paths), accessories = findAccessories(paths);
    return MANO.variants(paths).map(({ key, label, files }) => (
      { key, label, files: { model: files.model, mesh }, textures, accessories }));
  },

  async load(variant, open) {
    const [data, bytes] = await Promise.all([
      readMano(variant.files.model, open), open(variant.files.mesh).readAll()]);
    const mesh = parseObj(new TextDecoder().decode(bytes));
    return new DARTInstance(data, mesh, variant, open);
  },
};

/** For each vertex after the first `count`, the one among these that it continues: going
 * from the edge of the hand outwards, that of its nearest neighbour. */
function edgeVertices({ vertices, faces }, count) {
  const total = vertices.length / 3;
  const neighbours = Array.from({ length: total }, () => new Set());
  for (let f = 0; f < faces.length; f += 3) {
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) neighbours[faces[f + a]].add(faces[f + b]);
  }
  const source = new Int32Array(total).fill(-1);
  for (let v = 0; v < count; v++) source[v] = v;
  const distance = (a, b) => Math.hypot(...[0, 1, 2].map((c) => vertices[a * 3 + c] - vertices[b * 3 + c]));
  let left = Array.from({ length: total - count }, (_, i) => count + i);
  while (left.length) {
    const reached = [];
    for (const v of left) {
      const near = [...neighbours[v]].filter((n) => source[n] >= 0).sort((a, b) => a - b);
      if (!near.length) continue;
      const nearest = near.reduce((best, n) => (distance(n, v) < distance(best, v) ? n : best));
      reached.push([v, source[nearest]]);
    }
    if (!reached.length) throw new Error("The template of DART has vertices that are not joined to the hand");
    for (const [v, s] of reached) source[v] = s;
    left = left.filter((v) => source[v] < 0);
  }
  return source.subarray(count);
}

/** The MANO data with the vertices that DART adds: they follow the wrist, without pose
 * correctives, and take the shape changes of the edge of the hand. */
function extend(data, mesh, side) {
  const count = data.v_template.shape[0];
  const total = mesh.vertices.length / 3;
  if (total <= count || !mesh.uvs) throw new Error("Not the template of DART");
  const grow = ({ data: values, shape }) => {
    const out = new Float64Array(total * (values.length / shape[0]));
    out.set(values);
    return { data: out, shape: [total, ...shape.slice(1)] };
  };
  const [shapedirs, posedirs, weights] = [data.shapedirs, data.posedirs, data.weights].map(grow);
  const row = shapedirs.data.length / total;
  edgeVertices(mesh, count).forEach((from, i) => {
    shapedirs.data.copyWithin((count + i) * row, from * row, (from + 1) * row);
    weights.data[(count + i) * weights.shape[1]] = 1;
  });
  const [J] = data.J_regressor.shape;
  const regressor = new Float64Array(J * total);
  for (let j = 0; j < J; j++) regressor.set(data.J_regressor.data.subarray(j * count, (j + 1) * count), j * total);
  const vertices = placed(mesh.vertices, side);
  return {
    ...data, shapedirs, posedirs, weights,
    v_template: { data: vertices, shape: [total, 3] },
    J_regressor: { data: regressor, shape: [J, total] },
    f: { data: oriented(mesh.faces, side), shape: [mesh.faces.length / 3, 3] },
  };
}

/** The vertices of the files, which are for the right hand; mirrored for the left one. */
function placed(vertices, side) {
  return side === "left" ? vertices.map((x, i) => (i % 3 ? x : -x)) : vertices;
}

/** The corners of the faces; in reverse order for the left hand, the mirror image. */
function oriented(faces, side) {
  return side === "left" ? faces.map((_, i) => faces[i - (i % 3) + 2 - (i % 3)]) : faces;
}

/** The pixels of an image file: RGBA, the first row at the top. */
async function decodeImage(bytes) {
  const bitmap = await createImageBitmap(new Blob([bytes]), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const { width, height } = bitmap;
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return { data: context.getImageData(0, 0, width, height).data, width, height, version: 1 };
}

/** An accessory on the hand: a mesh that moves with it. */
class Accessory {
  /**
   * @param hand the DART instance that wears it
   * @param rigid true for a ring; else found from where it is worn
   */
  constructor(hand, mesh, rigid) {
    if (!mesh.uvs) throw new Error("The mesh of the accessory has no UV coordinates");
    this.hand = hand;
    this.vertices = placed(mesh.vertices, hand.side);
    this.faces = oriented(mesh.faces, hand.side);
    this.uvs = mesh.uvs;
    this.uvFaces = oriented(mesh.uvFaces, hand.side);
    this.count = this.vertices.length / 3;
    this.#findSkin();
    const J = hand.parents.length;
    const worn = [...new Set(this.index.filter((_, i) => i % NEIGHBOURS === 0))];
    const wrist = worn.reduce((sum, v) => sum + hand.weights[v * J], 0) / worn.length;
    this.rigid = rigid || wrist >= WRIST_SHARE;
    this.worn = worn; // the skin that it is worn on
    if (!this.rigid) this.weights = this.#follow(hand.weights, J);
  }

  /** The skin vertices next to each vertex, the nearest first, and how much each counts. */
  #findSkin() {
    const { vertices, count, hand } = this;
    const skinVertices = hand.vTemplate;
    this.index = new Uint32Array(count * NEIGHBOURS);
    this.share = new Float64Array(count * NEIGHBOURS);
    const near = new Float64Array(NEIGHBOURS), ids = new Uint32Array(NEIGHBOURS);
    for (let v = 0; v < count; v++) {
      const x = vertices[v * 3], y = vertices[v * 3 + 1], z = vertices[v * 3 + 2];
      near.fill(Infinity);
      for (let s = 0; s < hand.V; s++) {
        const dx = skinVertices[s * 3] - x, dy = skinVertices[s * 3 + 1] - y, dz = skinVertices[s * 3 + 2] - z;
        const d = dx * dx + dy * dy + dz * dz;
        if (d >= near[NEIGHBOURS - 1]) continue;
        let k = NEIGHBOURS - 1;
        for (; k > 0 && near[k - 1] > d; k--) { near[k] = near[k - 1]; ids[k] = ids[k - 1]; }
        near[k] = d;
        ids[k] = s;
      }
      let total = 0;
      for (let k = 0; k < NEIGHBOURS; k++) total += 1 / Math.max(near[k], 1e-12);
      for (let k = 0; k < NEIGHBOURS; k++) {
        this.index[v * NEIGHBOURS + k] = ids[k];
        this.share[v * NEIGHBOURS + k] = 1 / Math.max(near[k], 1e-12) / total;
      }
    }
  }

  /** Values of the skin (`size` for each vertex) carried over to the accessory. */
  #follow(values, size) {
    const out = new Float64Array(this.count * size);
    for (let i = 0; i < this.index.length; i++) {
      const to = Math.floor(i / NEIGHBOURS) * size, from = this.index[i] * size;
      for (let c = 0; c < size; c++) out[to + c] += this.share[i] * values[from + c];
    }
    return out;
  }

  /** The vertices for the pose and shape that the hand was last computed for, which gave
   * `skinVertices`. */
  posed(skinVertices) {
    const { hand, vertices, count } = this;
    const { shaped, corrected, rots, restJoints } = hand.unposed;
    if (!this.rigid) {
      const moved = this.#follow(corrected.map((x, i) => x - hand.vTemplate[i]), 3);
      for (let i = 0; i < moved.length; i++) moved[i] += vertices[i];
      return skin(rots, restJoints, hand.parents, moved, this.weights).vertices;
    }
    // The rigid motion that brings the skin around it closest to where it is now, and the
    // scale that the shape gives to this skin.
    const { worn } = this;
    const rest = hand.vTemplate;
    const from = [0, 0, 0], to = [0, 0, 0];
    for (const v of worn) {
      for (let c = 0; c < 3; c++) {
        from[c] += rest[v * 3 + c] / worn.length;
        to[c] += skinVertices[v * 3 + c] / worn.length;
      }
    }
    const M = new Float64Array(9);
    let above = 0, below = 0;
    for (const v of worn) {
      for (let c = 0; c < 3; c++) {
        const x = rest[v * 3 + c] - from[c];
        above += x * (shaped[v * 3 + c] - rest[v * 3 + c]);
        below += x * x;
        for (let r = 0; r < 3; r++) M[r * 3 + c] += (skinVertices[v * 3 + r] - to[r]) * x;
      }
    }
    const scale = 1 + above / below;
    const R = nearestRotation(M).map((x) => x * scale);
    const out = new Float64Array(count * 3);
    for (let v = 0; v < count; v++) {
      const x = vertices[v * 3] - from[0], y = vertices[v * 3 + 1] - from[1], z = vertices[v * 3 + 2] - from[2];
      for (let c = 0; c < 3; c++) out[v * 3 + c] = to[c] + R[c * 3] * x + R[c * 3 + 1] * y + R[c * 3 + 2] * z;
    }
    return out;
  }
}

/** Several typed arrays in one; `offsets[i]` is added to the values of the i-th. */
function joined(Type, arrays, offsets = null) {
  const out = new Type(arrays.reduce((sum, a) => sum + a.length, 0));
  let start = 0;
  arrays.forEach((a, i) => {
    out.set(offsets?.[i] ? a.map((x) => x + offsets[i]) : a, start);
    start += a.length;
  });
  return out;
}

class DARTInstance extends MANOInstance {
  constructor(data, mesh, { key: side, textures, accessories }, open) {
    super(extend(data, mesh, side), side, { handVertices: data.v_template.shape[0] });
    this.adapter = DART;
    this.label = `DART · ${side === "left" ? "Left" : "Right"}`;
    this.uv = { coords: Float32Array.from(mesh.uvs), faces: oriented(mesh.uvFaces, side) };
    this.textures = textures;
    this.accessories = accessories;
    this.open = open;
    this.status = "";
    this.onChange = null;
    this.files = new Map(); // what was read, by path: { promise, value?, error? }
    this.image = null; // the last texture of the hand: stays until the next one is there
    this.worn = null; // the mesh of the hand with its accessories
    // The set of textures in use, and the one chosen in each set; an accessory of each kind.
    this.params.textureSet = [...textures.keys()].find((set) => set.includes("/")) ?? [...textures.keys()][0] ?? "off";
    for (const [set, list] of textures) this.params[`texture:${set}`] = list[0].name;
    for (const kind of accessories.keys()) this.params[`accessory:${kind}`] = "";
  }

  paramSpec() {
    const sets = [...this.textures];
    return [
      {
        key: "textureSet", label: "Texture", type: "select",
        options: [...sets.map(([set, list]) => [set, `${setLabel(set)} (${list.length})`]), ["off", "Off"]],
      },
      ...sets.map(([set, list]) => ({
        key: `texture:${set}`, label: "Image", type: "select",
        options: list.map(({ name }) => [name, name]), when: (p) => p.textureSet === set,
      })),
      ...[...this.accessories].map(([kind, list]) => ({
        key: `accessory:${kind}`, label: ACCESSORY_LABELS[kind], type: "select",
        options: [["", "None"], ...list.map(({ name }) => [name, name])],
      })),
      ...super.paramSpec(),
    ];
  }

  #texturePath(params) {
    const name = params[`texture:${params.textureSet}`];
    return this.textures.get(params.textureSet)?.find((t) => t.name === name)?.path ?? null;
  }

  /** The accessories that are chosen: [{ kind, name, image, mesh }]. */
  #chosen(params) {
    return [...this.accessories].flatMap(([kind, list]) => (
      list.filter(({ name }) => name === params[`accessory:${kind}`]).map((item) => ({ kind, ...item }))));
  }

  /** Read a file once; `read` turns its bytes into the value that is kept. */
  #read(path, read) {
    let file = this.files.get(path);
    if (!file) {
      file = {};
      file.promise = (async () => {
        try {
          file.value = await read(await this.open(path).readAll());
        } catch (err) {
          file.error = `${path.split("/").pop()} could not be read: ${err.message}`;
        }
      })();
      this.files.set(path, file);
    }
    return file;
  }

  /** Everything that `params` need: the files, being read or there already. */
  #need(params) {
    const texturePath = this.#texturePath(params);
    const texture = texturePath && this.#read(texturePath, decodeImage);
    const accessories = this.#chosen(params).map(({ kind, image, mesh }) => ({
      image: this.#read(image, decodeImage),
      mesh: this.#read(mesh, (bytes) => (
        new Accessory(this, parseObj(new TextDecoder().decode(bytes), { fillUvs: true }), kind === "rings"))),
      transparent: kind === "glove",
      paths: [image, mesh],
    }));
    const files = [...(texture ? [texture] : []), ...accessories.flatMap((a) => [a.image, a.mesh])];
    const paths = new Set([texturePath, ...accessories.flatMap((a) => a.paths)]);
    return { texture, accessories, files, paths };
  }

  /** Resolves when everything that the current parameters need has been read. */
  async prepare() {
    await Promise.all(this.#need(this.params).files.map((f) => f.promise));
  }

  forward(params = this.params) {
    const out = super.forward(params);
    const { texture, accessories, files, paths } = this.#need(params);
    const waiting = files.filter((f) => !f.value && !f.error);
    this.status = waiting.length ? "Reading the files…" : files.find((f) => f.error)?.error ?? "";
    if (waiting.length) {
      const last = Promise.all(waiting.map((f) => f.promise));
      this.waitingFor = last;
      last.then(() => { if (this.waitingFor === last) this.onChange?.(); });
    } else {
      this.waitingFor = null;
      for (const path of this.files.keys()) if (!paths.has(path)) this.files.delete(path);
    }

    this.image = texture ? texture.value ?? (texture.error ? null : this.image) : null;
    out.texture = this.image;
    const worn = accessories.filter((a) => a.mesh.value);
    if (!worn.length) {
      out.uv = this.uv;
      return out;
    }
    const pieces = worn.map((a) => a.mesh.value);
    const mesh = this.#join(pieces);
    out.vertices = joined(Float64Array, [out.vertices, ...pieces.map((p) => p.posed(out.vertices))]);
    out.faces = mesh.faces;
    out.uv = mesh.uv;
    out.layers = [
      { count: this.faces.length },
      ...worn.map((a) => ({
        count: a.mesh.value.faces.length, texture: a.image.value ?? null, transparent: a.transparent,
      })),
    ];
    return out;
  }

  /** The faces and UV coordinates of the hand and `pieces`; the same arrays while these are
   * the same ones. */
  #join(pieces) {
    if (this.worn?.pieces.length === pieces.length && pieces.every((p, i) => p === this.worn.pieces[i])) return this.worn;
    const vertexStart = [0], uvStart = [0];
    let vertices = this.V, uvs = this.uv.coords.length / 2;
    for (const p of pieces) {
      vertexStart.push(vertices);
      uvStart.push(uvs);
      vertices += p.count;
      uvs += p.uvs.length / 2;
    }
    this.worn = {
      pieces,
      faces: joined(Uint32Array, [this.faces, ...pieces.map((p) => p.faces)], vertexStart),
      uv: {
        coords: joined(Float32Array, [this.uv.coords, ...pieces.map((p) => p.uvs)]),
        faces: joined(Uint32Array, [this.uv.faces, ...pieces.map((p) => p.uvFaces)], uvStart),
      },
    };
    return this.worn;
  }
}
