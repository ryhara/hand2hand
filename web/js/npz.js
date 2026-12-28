// Reader for NumPy .npz archives (zip of .npy files) on top of a byte source.
// Only the requested members are read. Stored and deflated members are supported.

export class NpzArray {
  constructor(data, shape, dtype) {
    this.data = data; // TypedArray, or string[] for unicode arrays
    this.shape = shape;
    this.dtype = dtype;
  }
}

export class NpzFile {
  /** @param source {import("./sources.js").UrlSource} */
  static async open(source) {
    const size = await source.size;
    const tailLen = Math.min(size, 65557);
    const tail = await source.read(size - tailLen, size);
    const view = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
    let eocd = -1;
    for (let i = tail.length - 22; i >= 0; i--) {
      if (view.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
    }
    if (eocd < 0) throw new Error("Not a zip/npz file");
    let count = view.getUint16(eocd + 10, true);
    let cdSize = view.getUint32(eocd + 12, true);
    let cdOffset = view.getUint32(eocd + 16, true);
    if (cdOffset === 0xffffffff || count === 0xffff) {
      // ZIP64 end of central directory locator precedes the EOCD record.
      const loc = eocd - 20;
      const z64Offset = Number(view.getBigUint64(loc + 8, true));
      const z64 = await source.read(z64Offset, z64Offset + 56);
      const zv = new DataView(z64.buffer, z64.byteOffset, z64.byteLength);
      count = Number(zv.getBigUint64(32, true));
      cdSize = Number(zv.getBigUint64(40, true));
      cdOffset = Number(zv.getBigUint64(48, true));
    }
    const cd = await source.read(cdOffset, cdOffset + cdSize);
    const cv = new DataView(cd.buffer, cd.byteOffset, cd.byteLength);
    const entries = new Map();
    let p = 0;
    for (let i = 0; i < count; i++) {
      if (cv.getUint32(p, true) !== 0x02014b50) throw new Error("Corrupt zip central directory");
      const method = cv.getUint16(p + 10, true);
      let compSize = cv.getUint32(p + 20, true);
      let uncompSize = cv.getUint32(p + 24, true);
      const nameLen = cv.getUint16(p + 28, true);
      const extraLen = cv.getUint16(p + 30, true);
      const commentLen = cv.getUint16(p + 32, true);
      let localOffset = cv.getUint32(p + 42, true);
      const name = new TextDecoder().decode(cd.subarray(p + 46, p + 46 + nameLen));
      // ZIP64 extended information.
      let e = p + 46 + nameLen;
      const eEnd = e + extraLen;
      while (e + 4 <= eEnd) {
        const id = cv.getUint16(e, true);
        const len = cv.getUint16(e + 2, true);
        if (id === 0x0001) {
          let q = e + 4;
          if (uncompSize === 0xffffffff) { uncompSize = Number(cv.getBigUint64(q, true)); q += 8; }
          if (compSize === 0xffffffff) { compSize = Number(cv.getBigUint64(q, true)); q += 8; }
          if (localOffset === 0xffffffff) { localOffset = Number(cv.getBigUint64(q, true)); }
        }
        e += 4 + len;
      }
      entries.set(name.replace(/\.npy$/, ""), { method, compSize, uncompSize, localOffset });
      p += 46 + nameLen + extraLen + commentLen;
    }
    return new NpzFile(source, entries);
  }

  constructor(source, entries) {
    this.source = source;
    this.entries = entries;
  }

  get names() {
    return [...this.entries.keys()];
  }

  has(name) {
    return this.entries.has(name);
  }

  async get(name) {
    return parseNpy(await this.bytes(name));
  }

  /**
   * The bytes of a member (as it is named in the archive, without `.npy`), or the part of
   * them from `start` to `end`. Of a member that is stored, only that part is read.
   */
  async bytes(name, start = 0, end = undefined) {
    const entry = this.entries.get(name);
    if (!entry) throw new Error(`The archive has no member '${name}'`);
    if (entry.dataOffset === undefined) {
      const header = await this.source.read(entry.localOffset, entry.localOffset + 30);
      const hv = new DataView(header.buffer, header.byteOffset, header.byteLength);
      entry.dataOffset = entry.localOffset + 30 + hv.getUint16(26, true) + hv.getUint16(28, true);
    }
    const stop = Math.min(end ?? entry.uncompSize, entry.uncompSize);
    if (entry.method === 0) return this.source.read(entry.dataOffset + start, entry.dataOffset + stop);
    if (entry.method !== 8) throw new Error(`Unsupported zip compression method ${entry.method}`);
    const packed = await this.source.read(entry.dataOffset, entry.dataOffset + entry.compSize);
    const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    return start === 0 && stop === bytes.length ? bytes : bytes.subarray(start, stop);
  }
}

const TYPED = {
  f4: Float32Array, f8: Float64Array, i1: Int8Array, u1: Uint8Array, b1: Uint8Array,
  i2: Int16Array, u2: Uint16Array, i4: Int32Array, u4: Uint32Array,
  i8: BigInt64Array, u8: BigUint64Array,
};

export function parseNpy(bytes) {
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.subarray(1, 6)) !== "NUMPY") {
    throw new Error("Not an .npy array");
  }
  const major = bytes[6];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const offset = major === 1 ? 10 : 12;
  const header = new TextDecoder("latin1").decode(bytes.subarray(offset, offset + headerLen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shape = (/'shape':\s*\(([^)]*)\)/.exec(header)[1].match(/\d+/g) ?? []).map(Number);
  const order = descr[0];
  if (order === ">") throw new Error("Big-endian arrays are not supported");
  const code = descr.slice(1);
  const dataStart = offset + headerLen;
  const count = shape.reduce((a, b) => a * b, 1);

  if (code[0] === "U") {
    const width = Number(code.slice(1));
    const strings = [];
    for (let i = 0; i < count; i++) {
      let s = "";
      for (let k = 0; k < width; k++) {
        const c = view.getUint32(dataStart + (i * width + k) * 4, true);
        if (c === 0) break;
        s += String.fromCodePoint(c);
      }
      strings.push(s);
    }
    return new NpzArray(strings, shape, descr);
  }
  const Typed = TYPED[code];
  if (!Typed) throw new Error(`Unsupported dtype '${descr}'`);
  const byteLen = count * Typed.BYTES_PER_ELEMENT;
  const absolute = bytes.byteOffset + dataStart;
  // View the bytes in place when aligned (large arrays); copy otherwise.
  let data = absolute % Typed.BYTES_PER_ELEMENT === 0
    ? new Typed(bytes.buffer, absolute, count)
    : new Typed(Uint8Array.prototype.slice.call(bytes, dataStart, dataStart + byteLen).buffer);
  if (code === "i8" || code === "u8") data = Float64Array.from(data, Number);
  if (fortran && shape.length > 1) data = toRowMajor(data, shape);
  return new NpzArray(data, shape, descr);
}

/** Reorder a column-major (Fortran) array to row-major. */
function toRowMajor(data, shape) {
  const out = new data.constructor(data.length);
  const n = shape.length;
  const fStride = [1]; // column-major strides
  for (let d = 1; d < n; d++) fStride[d] = fStride[d - 1] * shape[d - 1];
  const index = new Array(n).fill(0);
  for (let i = 0; i < data.length; i++) {
    let src = 0;
    for (let d = 0; d < n; d++) src += index[d] * fStride[d];
    out[i] = data[src];
    for (let d = n - 1; d >= 0; d--) { // advance the row-major index
      if (++index[d] < shape[d]) break;
      index[d] = 0;
    }
  }
  return out;
}
