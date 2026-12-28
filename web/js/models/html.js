// HTML hand texture model (Qian et al., ECCV 2020).
// https://handtracker.mpi-inf.mpg.de/projects/HandTextureModel/
//
// A texture for the mesh of MANO: a linear space of texture images and UV coordinates for
// the MANO faces. The geometry is that of the MANO adapter, so the MANO files are needed
// as well as the HTML download.
import { loadPickle, toValue } from "../pickle.js";
import { MANO } from "./mano.js";

// The texture images are square, of this many pixels a side.
const SIZE = 1024;
// The texture spaces: [value of the parameter, label, directory in TextureBasis].
const TEXTURES = [
  ["sr", "Shading removed (albedo)", "model_sr"],
  ["wosr", "With shading", "model_wosr"],
];
const NUM_TEXTURE = 101;
const UV_PATTERNS = {
  left: /(^|\/)TextureBasis\/uvs_left\.pkl$/i,
  right: /(^|\/)TextureBasis\/uvs_right\.pkl$/i,
};

export const HTML = {
  id: "html",
  name: "HTML",
  group: "hand",
  url: "https://handtracker.mpi-inf.mpg.de/projects/HandTextureModel/",
  license: "HTML model license (non-commercial scientific research only)",
  requirements: "TextureBasis/ of the official HTML download (uvs_right.pkl / uvs_left.pkl, "
    + "model_sr/model.pkl, model_wosr/model.pkl) and the MANO files",

  variants(paths) {
    const out = [];
    for (const mano of MANO.variants(paths)) {
      const uv = paths.find((p) => UV_PATTERNS[mano.key]?.test(p));
      if (!uv) continue;
      const dir = uv.slice(0, uv.lastIndexOf("/") + 1);
      const files = { model: mano.files.model, uv };
      for (const [value, , name] of TEXTURES) {
        if (paths.includes(`${dir}${name}/model.pkl`)) files[value] = `${dir}${name}/model.pkl`;
      }
      if (TEXTURES.some(([value]) => files[value])) out.push({ key: mano.key, label: mano.label, files });
    }
    return out;
  },

  async load(variant, open) {
    const hand = await MANO.load({ key: variant.key, files: { model: variant.files.model } }, open);
    const uv = toValue(loadPickle(await open(variant.files.uv).readAll()));
    if (!uv?.verts_uvs || !uv.faces_uvs) throw new Error(`${variant.files.uv} is not a UV file of HTML`);
    const sources = {};
    for (const [value] of TEXTURES) if (variant.files[value]) sources[value] = open(variant.files[value]);
    return new HTMLInstance(hand, uv, sources);
  },
};

class HTMLInstance {
  /**
   * @param hand the MANO instance that gives the geometry
   * @param uv contents of the UV file
   * @param sources byte sources of the texture spaces that are there, by parameter value
   */
  constructor(hand, uv, sources) {
    this.adapter = HTML;
    this.hand = hand;
    this.side = hand.side;
    this.label = `HTML · ${hand.side === "left" ? "Left" : "Right"}`;
    this.jointNames = hand.jointNames;
    this.sources = sources;
    this.status = "";
    this.onChange = null;

    const faces = Uint32Array.from(uv.faces_uvs.data);
    const count = uv.verts_uvs.shape[0];
    if (faces.length !== hand.faces.length || faces.some((i) => !(i < count))) {
      throw new Error("The UV file does not fit the MANO mesh");
    }
    this.uv = { coords: Float32Array.from(uv.verts_uvs.data), faces };

    // The texture space in use (one at a time: they are 258 MB each), the one being read,
    // and the image that was last computed.
    this.space = null;
    this.loading = null;
    this.image = null;

    // The parameters of the hand, and those of the texture.
    this.params = Object.assign(hand.params, {
      texture: TEXTURES.find(([value]) => sources[value])[0],
      numTexture: 10,
      textureCoeffs: new Float64Array(NUM_TEXTURE),
    });
  }

  paramSpec() {
    return [
      {
        key: "texture", label: "Texture", type: "select",
        options: [...TEXTURES.filter(([value]) => this.sources[value]).map(([value, label]) => [value, label]), ["off", "Off"]],
      },
      {
        key: "numTexture", label: "Texture components", type: "select",
        options: [10, 25, 50, NUM_TEXTURE].map((n) => [n, String(n)]),
        when: (p) => p.texture !== "off",
      },
      {
        key: "textureCoeffs", label: "Texture (coefficients, in standard deviations)", size: NUM_TEXTURE,
        min: -3, max: 3, step: 0.01, open: true,
        when: (p) => p.texture !== "off", rowWhen: (i, p) => i < p.numTexture,
      },
      ...this.hand.paramSpec(),
    ];
  }

  #wantsTexture(params) {
    return Boolean(this.sources[params.texture]);
  }

  /** Read the texture space `name` (the whole file). */
  #load(name) {
    if (this.loading?.name !== name) {
      const promise = (async () => {
        const data = toValue(loadPickle(await this.sources[name].readAll()));
        const { basis, mean, index_map: indexMap } = data ?? {};
        if (!basis || !mean || !indexMap) throw new Error("Not a texture space of HTML");
        const n = mean.data.length;
        const count = basis.shape[1];
        if (indexMap.data.length !== n || basis.data.length !== n * count) {
          throw new Error("Unexpected size of the HTML texture");
        }
        // The file lists the values channel by channel and, within a channel, column by
        // column; here they go to RGBA pixels, row by row from the top.
        const target = new Uint32Array(n);
        for (let i = 0; i < n; i++) {
          const index = indexMap.data[i];
          if (!(index >= 0 && index < 3 * SIZE * SIZE)) throw new Error("Unexpected pixel in the HTML texture");
          const channel = Math.floor(index / (SIZE * SIZE));
          const column = Math.floor((index % (SIZE * SIZE)) / SIZE);
          const row = index % SIZE;
          target[i] = (row * SIZE + column) * 4 + channel;
        }
        if (this.loading?.promise !== promise) return; // another one was asked for meanwhile
        this.space = { name, basis: basis.data, mean: mean.data, count, target };
        this.image = null;
      })();
      this.loading = { name, promise };
    }
    return this.loading.promise;
  }

  /**
   * The image for the first `numTexture` coefficients: RGBA, the first row at the top.
   * Pixels outside the UV layout are black.
   */
  #textureImage(params) {
    const { name, basis, mean, count, target } = this.space;
    const used = Math.min(count, params.numTexture ?? NUM_TEXTURE, params.textureCoeffs.length);
    const active = [];
    for (let k = 0; k < used; k++) if (params.textureCoeffs[k] !== 0) active.push([k, params.textureCoeffs[k]]);
    const key = `${name}:${active.join(";")}`;
    if (this.image?.key === key) return this.image;
    // The array is kept: the page uploads it again when the version changes.
    const data = this.image?.data ?? new Uint8ClampedArray(SIZE * SIZE * 4);
    if (!this.image) for (let i = 3; i < data.length; i += 4) data[i] = 255;
    for (let i = 0; i < target.length; i++) {
      let value = mean[i];
      for (const [k, c] of active) value += c * basis[i * count + k];
      data[target[i]] = value; // clamped to [0, 255] and rounded
    }
    this.image = { key, data, width: SIZE, height: SIZE, version: (this.image?.version ?? 0) + 1 };
    return this.image;
  }

  /** Resolves when everything that the current parameters need has been read. */
  async prepare() {
    if (this.#wantsTexture(this.params)) await this.#load(this.params.texture);
  }

  forward(params = this.params) {
    const out = this.hand.forward(params);
    // The texture space is read on first use; the output is redrawn when it is there.
    if (this.#wantsTexture(params)) {
      if (this.space?.name === params.texture) {
        out.uv = this.uv;
        out.texture = this.#textureImage(params);
      } else if (this.loading?.name !== params.texture) {
        this.status = "Reading the texture (258 MB)…";
        const { promise } = (this.#load(params.texture), this.loading);
        promise.then(() => { if (this.loading?.promise === promise) this.status = ""; }, (err) => { this.status = err.message; })
          .then(() => this.onChange?.());
      }
    }
    return out;
  }

  palmFrame(joints) {
    return this.hand.palmFrame(joints);
  }
}
