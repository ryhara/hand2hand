// Reader for files written by `torch.save` (the zip layout) on top of a byte source.
// The archive holds a pickle of the object and one member with the values of each
// storage, uncompressed: the object is read first, and tensors where they are needed.

import { NpzFile } from "./npz.js";
import { loadTorchIndex, NDArray, TorchTensorRef, toValue } from "./pickle.js";

export class TorchFile {
  /** @param source {import("./sources.js").UrlSource} */
  static async open(source) {
    const head = await source.read(0, 4);
    if (head[0] !== 0x50 || head[1] !== 0x4b) throw new Error("Not a file of torch.save (zip layout)");
    const zip = await NpzFile.open(source);
    const pickles = zip.names.filter((n) => n === "data.pkl" || n.endsWith("/data.pkl"));
    if (pickles.length !== 1) throw new Error("Not a file of torch.save (no data.pkl)");
    const root = pickles[0].slice(0, -"data.pkl".length);
    if (zip.has(`${root}byteorder`)) {
      const order = new TextDecoder().decode(await zip.bytes(`${root}byteorder`)).trim();
      if (order !== "little") throw new Error("Only little-endian files are supported");
    }
    const value = toValue(loadTorchIndex(await zip.bytes(pickles[0])));
    return new TorchFile(zip, root, value);
  }

  constructor(zip, root, value) {
    this.zip = zip;
    this.root = root;
    /** The saved object: Map -> object, tensors as TorchTensorRef. */
    this.value = value;
  }

  /**
   * The values of a tensor as an NDArray; with `start` and `end`, those elements of it
   * (in C order) as a typed array.
   */
  async read(ref, start = undefined, end = undefined) {
    if (!(ref instanceof TorchTensorRef)) throw new Error("Not a tensor of the file");
    const part = start !== undefined;
    const from = ref.offset + (part ? start : 0);
    const to = ref.offset + (part ? end : ref.size);
    if (from < ref.offset || to > ref.offset + ref.size || to < from) throw new Error("Outside the tensor");
    const bytes = await this.zip.bytes(`${this.root}data/${ref.key}`, from * ref.itemSize, to * ref.itemSize);
    if (bytes.length !== (to - from) * ref.itemSize) throw new Error("A torch tensor extends past its storage");
    const data = ref.array(bytes);
    return part ? data : new NDArray(data, ref.shape);
  }
}
