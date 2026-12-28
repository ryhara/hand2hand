// Minimal pickle reader for legacy model files (protocols 0-5).
// Only a fixed set of globals is understood (numpy arrays, scipy sparse matrices,
// chumpy objects, set, pickled torch tensors); nothing is ever executed.

export class PyObject {
  constructor(module, name, args = []) {
    this.module = module;
    this.name = name;
    this.args = args;
    this.state = null;
  }
  get fullName() {
    return `${this.module}.${this.name}`;
  }
}

class PyGlobal {
  constructor(module, name) {
    this.module = module;
    this.name = name;
  }
}

const MARK = Symbol("mark");
const utf8 = new TextDecoder("utf-8");
// Python 2 `str` values longer than this are kept as raw bytes (array buffers);
// shorter ones become JS strings (dict keys, dtype codes, ...).
const MAX_STR_LEN = 1024;

/** Byte-exact latin1 decoding. (TextDecoder("latin1") is windows-1252 in browsers.) */
function bytesToLatin1(b) {
  let s = "";
  for (let i = 0; i < b.length; i += 0x2000) s += String.fromCharCode(...b.subarray(i, i + 0x2000));
  return s;
}

/** Thrown where the data end before the pickle does. */
class Truncated extends Error {}

/**
 * Read a pickle.
 * `partial`: for the first part of a file whose top-level object is a dict, return the
 * entries that are complete instead of failing where the data end.
 */
export function loadPickle(buffer, { partial = false } = {}) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  return readPickle(bytes, 0, { partial }).value;
}

/** Read the pickle that starts at `start`: `{ value, end }` (`end`: the byte after it). */
function readPickle(bytes, start, { partial = false, persistentLoad = null } = {}) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = start;
  const stack = [];
  const memo = new Map();
  try {
    return { value: run(), end: pos };
  } catch (err) {
    if (!partial || !(err instanceof Truncated || err instanceof RangeError)) throw err;
    // The entries of a dict wait on the stack, above a mark, until the dict is complete.
    // The last one was being read when the data ended.
    const [dict, mark, ...items] = stack;
    if (!(dict instanceof Map) || mark !== MARK) throw err;
    const end = items.indexOf(MARK);
    const complete = Math.floor(((end < 0 ? items.length : end) - 1) / 2);
    for (let i = 0; i < complete; i++) dict.set(items[2 * i], items[2 * i + 1]);
    return { value: dict, end: pos };
  }

  function run() {
    const u8 = () => {
      if (pos >= bytes.length) throw new Truncated("The pickle is cut short");
      return bytes[pos++];
    };
    const u16 = () => { const v = view.getUint16(pos, true); pos += 2; return v; };
    const i32 = () => { const v = view.getInt32(pos, true); pos += 4; return v; };
    const u32 = () => { const v = view.getUint32(pos, true); pos += 4; return v; };
    const take = (n) => {
      if (pos + n > bytes.length) throw new Truncated("The pickle is cut short");
      const b = bytes.subarray(pos, pos + n);
      pos += n;
      return b;
    };
    const line = () => {
      const start = pos;
      while (bytes[pos] !== 0x0a) pos++;
      return bytesToLatin1(bytes.subarray(start, pos++));
    };
    const popMark = () => {
      const i = stack.lastIndexOf(MARK);
      const items = stack.splice(i);
      items.shift();
      return items;
    };
    const top = () => stack[stack.length - 1];
    // Python 2 `str` / `bytes`: short values become strings, long ones stay bytes.
    const pyStr = (n) => (n <= MAX_STR_LEN ? bytesToLatin1(take(n)) : take(n).slice());
    // Protocol 0 STRING: a quoted Python 2 repr on one line, decoded to bytes.
    const quotedString = () => {
      const start = pos;
      const end = bytes.indexOf(0x0a, pos);
      pos = end + 1;
      const raw = unescapeBytes(bytes.subarray(start + 1, end - 1)); // without the quotes
      return raw.length <= MAX_STR_LEN ? bytesToLatin1(raw) : raw;
    };

    for (;;) {
      const op = u8();
      switch (op) {
        case 0x80: u8(); break; // PROTO
        case 0x95: pos += 8; break; // FRAME
        case 0x2e: return stack.pop(); // STOP
        case 0x28: stack.push(MARK); break; // MARK
        case 0x7d: stack.push(new Map()); break; // EMPTY_DICT
        case 0x5d: stack.push([]); break; // EMPTY_LIST
        case 0x29: stack.push([]); break; // EMPTY_TUPLE
        case 0x8f: stack.push(new Set()); break; // EMPTY_SET
        case 0x4e: stack.push(null); break; // NONE
        case 0x88: stack.push(true); break; // NEWTRUE
        case 0x89: stack.push(false); break; // NEWFALSE
        case 0x4b: stack.push(u8()); break; // BININT1
        case 0x4d: stack.push(u16()); break; // BININT2
        case 0x4a: stack.push(i32()); break; // BININT
        case 0x8a: { // LONG1
          const n = u8();
          let v = 0n;
          for (let i = n - 1; i >= 0; i--) v = (v << 8n) | BigInt(bytes[pos + i]);
          if (n > 0 && bytes[pos + n - 1] & 0x80) v -= 1n << BigInt(8 * n);
          pos += n;
          stack.push(Number(v));
          break;
        }
        case 0x47: { const v = view.getFloat64(pos, false); pos += 8; stack.push(v); break; } // BINFLOAT
        case 0x49: { // INT (protocol 0)
          const s = line();
          stack.push(s === "01" ? true : s === "00" ? false : parseInt(s, 10));
          break;
        }
        case 0x53: stack.push(quotedString()); break; // STRING (protocol 0)
        case 0x46: stack.push(parseFloat(line())); break; // FLOAT (protocol 0)
        case 0x4c: stack.push(Number(line().replace(/L$/, ""))); break; // LONG (protocol 0)
        case 0x56: stack.push(line().replace(/\\u([0-9a-fA-F]{4})/g, (_, h) => String.fromCharCode(parseInt(h, 16)))); break; // UNICODE
        case 0x30: stack.pop(); break; // POP
        case 0x55: stack.push(pyStr(u8())); break; // SHORT_BINSTRING
        case 0x54: stack.push(pyStr(i32())); break; // BINSTRING
        case 0x43: stack.push(pyStr(u8())); break; // SHORT_BINBYTES
        case 0x42: stack.push(pyStr(u32())); break; // BINBYTES
        case 0x8e: case 0x96: { // BINBYTES8, BYTEARRAY8
          const n = Number(view.getBigUint64(pos, true));
          pos += 8;
          stack.push(take(n).slice());
          break;
        }
        case 0x8c: stack.push(utf8.decode(take(u8()))); break; // SHORT_BINUNICODE
        case 0x58: stack.push(utf8.decode(take(u32()))); break; // BINUNICODE
        case 0x71: memo.set(u8(), top()); break; // BINPUT
        case 0x72: memo.set(u32(), top()); break; // LONG_BINPUT
        case 0x94: memo.set(memo.size, top()); break; // MEMOIZE
        case 0x70: memo.set(parseInt(line(), 10), top()); break; // PUT
        case 0x68: stack.push(memo.get(u8())); break; // BINGET
        case 0x6a: stack.push(memo.get(u32())); break; // LONG_BINGET
        case 0x67: stack.push(memo.get(parseInt(line(), 10))); break; // GET
        case 0x74: stack.push(popMark()); break; // TUPLE
        case 0x85: stack.push([stack.pop()]); break; // TUPLE1
        case 0x86: { const b = stack.pop(); const a = stack.pop(); stack.push([a, b]); break; } // TUPLE2
        case 0x87: { // TUPLE3
          const c = stack.pop(); const b = stack.pop(); const a = stack.pop();
          stack.push([a, b, c]);
          break;
        }
        case 0x6c: stack.push(popMark()); break; // LIST
        case 0x61: { const v = stack.pop(); top().push(v); break; } // APPEND
        case 0x65: { const items = popMark(); top().push(...items); break; } // APPENDS
        case 0x64: { // DICT
          const items = popMark();
          const d = new Map();
          for (let i = 0; i < items.length; i += 2) d.set(items[i], items[i + 1]);
          stack.push(d);
          break;
        }
        case 0x73: { const v = stack.pop(); const k = stack.pop(); top().set(k, v); break; } // SETITEM
        case 0x75: { // SETITEMS
          const items = popMark();
          const d = top();
          for (let i = 0; i < items.length; i += 2) d.set(items[i], items[i + 1]);
          break;
        }
        case 0x90: { const items = popMark(); for (const v of items) top().add(v); break; } // ADDITEMS
        case 0x63: { const module = line(); const name = line(); stack.push(new PyGlobal(module, name)); break; } // GLOBAL
        case 0x93: { const name = stack.pop(); const module = stack.pop(); stack.push(new PyGlobal(module, name)); break; } // STACK_GLOBAL
        case 0x52: { const args = stack.pop(); const fn = stack.pop(); stack.push(callGlobal(fn, args)); break; } // REDUCE
        case 0x81: { const args = stack.pop(); const cls = stack.pop(); stack.push(callGlobal(cls, args)); break; } // NEWOBJ
        case 0x62: { const state = stack.pop(); build(top(), state); break; } // BUILD
        case 0x51: { // BINPERSID
          if (!persistentLoad) throw new Error("Unsupported persistent id in a pickle");
          stack.push(persistentLoad(stack.pop()));
          break;
        }
        default:
          throw new Error(`Unsupported pickle opcode 0x${op.toString(16)} at byte ${pos - 1}`);
      }
    }
  }
}

// Byte values of the single-character escapes (\n, \t, \\, ...); 0 = not one.
const SIMPLE_ESCAPES = new Uint8Array(256);
for (const [c, v] of [["n", 10], ["r", 13], ["t", 9], ["\\", 0x5c], ["'", 0x27], ['"', 0x22], ["a", 7], ["b", 8], ["f", 12], ["v", 11]]) {
  SIMPLE_ESCAPES[c.charCodeAt(0)] = v;
}
// Hex digit values; 255 = not a hex digit.
const HEX = new Uint8Array(256).fill(255);
for (let i = 0; i < 16; i++) HEX["0123456789abcdef".charCodeAt(i)] = HEX["0123456789ABCDEF".charCodeAt(i)] = i;

/** Decode the backslash escapes of a Python 2 string repr. */
function unescapeBytes(b) {
  const out = new Uint8Array(b.length);
  const len = b.length;
  let n = 0;
  for (let i = 0; i < len; i++) {
    const c = b[i];
    if (c !== 0x5c) { out[n++] = c; continue; }
    const e = b[++i];
    if (e === 0x78) { // \xhh
      out[n++] = (HEX[b[i + 1]] << 4) | HEX[b[i + 2]];
      i += 2;
    } else if (SIMPLE_ESCAPES[e]) {
      out[n++] = SIMPLE_ESCAPES[e];
    } else if (e >= 0x30 && e <= 0x37) { // \ooo
      let v = e - 0x30, k = 0;
      while (k < 2 && b[i + 1] >= 0x30 && b[i + 1] <= 0x37) { v = v * 8 + (b[++i] - 0x30); k++; }
      out[n++] = v & 0xff;
    } else {
      out[n++] = 0x5c;
      out[n++] = e;
    }
  }
  return n === len ? out : out.slice(0, n);
}

function callGlobal(g, args) {
  if (!(g instanceof PyGlobal)) throw new Error("REDUCE on a non-global");
  const key = `${g.module}.${g.name}`;
  if (key === "copy_reg._reconstructor" || key === "copyreg._reconstructor") {
    // Protocol 0 objects: _reconstructor(cls, object, None), limited to the known classes.
    const [cls, base, state] = args;
    const ok = cls instanceof PyGlobal && (cls.module.startsWith("chumpy") || cls.module.startsWith("scipy.sparse"));
    const baseOk = base instanceof PyGlobal && base.name === "object";
    if (!ok || !baseOk || state != null) throw new Error("Refusing to reconstruct an unknown class");
    return new PyObject(cls.module, cls.name);
  }
  if (key === "__builtin__.set" || key === "builtins.set") return new Set(args[0] ?? []);
  if (key === "_codecs.encode") {
    // Python 3 writes `bytes` as _codecs.encode(<latin1 text>, "latin1") in protocol <= 2.
    if (args[1] !== "latin1" && args[1] !== "latin-1") throw new Error(`Unsupported encoding ${args[1]}`);
    return toBytes(args[0]);
  }
  if (key.endsWith("numeric._frombuffer")) {
    // Protocol 5: _frombuffer(buffer, dtype, shape, order)
    const [buf, dtype, shape, order] = args;
    return ndarrayFromState([1, shape, dtype, order === "F", buf]);
  }
  if (key.endsWith("multiarray._reconstruct")) return new PyObject("numpy", "ndarray");
  if (key === "numpy.dtype") return new PyObject("numpy", "dtype", args);
  if (key === "collections.OrderedDict") return new Map(args[0] ?? []);
  if (key === "torch.storage._load_from_bytes") return loadTorchStorage(toBytes(args[0]));
  if (key === "torch._utils._rebuild_tensor_v2") return tensorFromStorage(...args);
  if (g.module.startsWith("chumpy") || g.module.startsWith("scipy.sparse")) {
    return new PyObject(g.module, g.name, args);
  }
  throw new Error(`Refusing to load global '${key}'`);
}

function build(obj, state) {
  if (!(obj instanceof PyObject)) throw new Error("BUILD on an unsupported object");
  obj.state = state;
}

// ---------------------------------------------------------------------------
// Conversion of unpickled objects to plain JS values.

export class NDArray {
  constructor(data, shape) {
    this.data = data; // Float64Array | Int32Array | ...
    this.shape = shape;
  }
}

const DTYPES = {
  f8: [Float64Array, 8], f4: [Float32Array, 4],
  i8: ["int64", 8], u8: ["uint64", 8],
  i4: [Int32Array, 4], u4: [Uint32Array, 4],
  i2: [Int16Array, 2], u2: [Uint16Array, 2],
  i1: [Int8Array, 1], u1: [Uint8Array, 1], b1: [Uint8Array, 1],
};

function toBytes(s) {
  if (s instanceof Uint8Array) return s;
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/** Little-endian bytes as a typed array of the dtype `code` (64-bit integers as numbers). */
function typedArray(code, bytes) {
  const spec = DTYPES[code];
  if (!spec) throw new Error(`Unsupported dtype '${code}'`);
  // Bytes that fill a buffer of their own (long byte strings are copied out of the file
  // when they are read) are used as they are; others are copied, which also aligns them.
  const own = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength;
  const buf = own ? bytes.buffer : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  if (spec[0] === "int64" || spec[0] === "uint64") {
    const big = spec[0] === "int64" ? new BigInt64Array(buf) : new BigUint64Array(buf);
    return Float64Array.from(big, (v) => Number(v));
  }
  return new spec[0](buf);
}

function ndarrayFromState(state) {
  // state = (version, shape, dtype, is_fortran, rawdata)
  const [, shape, dtype, isFortran, raw] = state;
  const code = dtype.args[0];
  const endian = dtype.state?.[1] ?? "<";
  if (endian === ">") throw new Error("Big-endian arrays are not supported");
  let data = typedArray(code, toBytes(raw));
  if (isFortran && shape.length > 1) data = fortranToC(data, shape);
  return new NDArray(data, shape);
}

// ---------------------------------------------------------------------------
// Pickled torch tensors. A tensor pickled on its own (not with torch.save) holds its
// storage as the bytes of a nested torch.save in the layout used before the zip
// archives: three header pickles, the pickle of the object (the storage, as a persistent
// id), the pickle of the storage keys, then per storage a 64-bit count and the data.

const TORCH_MAGIC = Number(0x1950a86a20f9469cfc6cn);
const TORCH_STORAGES = {
  DoubleStorage: "f8", FloatStorage: "f4", LongStorage: "i8", IntStorage: "i4",
  ShortStorage: "i2", CharStorage: "i1", ByteStorage: "u1", BoolStorage: "b1",
};

class TorchStorage {
  constructor(code, size, key = null) {
    this.code = code;
    this.size = size;
    this.data = null;
    this.key = key; // of a storage that stays in its file (see loadTorchIndex)
  }
}

/** A tensor whose values are still in the file: the elements `offset` to `offset + size`
 * of the storage `key`, of dtype `code`, in C order. */
export class TorchTensorRef {
  constructor(key, code, offset, shape) {
    this.key = key;
    this.code = code;
    this.offset = offset;
    this.shape = shape;
    this.size = shape.reduce((a, b) => a * b, 1);
    this.itemSize = DTYPES[code][1];
  }

  /** The values in `bytes`, the little-endian bytes of the tensor or of a part of it. */
  array(bytes) {
    return typedArray(this.code, bytes);
  }
}

/**
 * The object in the `data.pkl` of a `torch.save` archive, with a TorchTensorRef in the
 * place of each tensor (the values are separate members of the archive: see torch.js).
 */
export function loadTorchIndex(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const storages = new Map();
  const persistentLoad = (pid) => {
    const [tag, type, key, , size] = pid;
    const code = type instanceof PyGlobal && type.module === "torch" ? TORCH_STORAGES[type.name] : null;
    if (tag !== "storage" || !code) throw new Error("Unsupported torch storage");
    if (!storages.has(key)) storages.set(key, new TorchStorage(code, size, String(key)));
    return storages.get(key);
  };
  return readPickle(bytes, 0, { persistentLoad }).value;
}

function loadTorchStorage(bytes) {
  let pos = 0;
  const next = (options) => {
    const { value, end } = readPickle(bytes, pos, options);
    pos = end;
    return value;
  };
  if (next() !== TORCH_MAGIC) throw new Error("Not the bytes of a torch.save");
  next(); // protocol version
  if (next().get("little_endian") === false) throw new Error("Big-endian tensors are not supported");
  const storages = new Map();
  const persistentLoad = (pid) => {
    const [tag, type, key, , size, viewOf] = pid;
    const code = type instanceof PyGlobal && type.module === "torch" ? TORCH_STORAGES[type.name] : null;
    if (tag !== "storage" || !code || viewOf != null) throw new Error("Unsupported torch storage");
    if (!storages.has(key)) storages.set(key, new TorchStorage(code, size));
    return storages.get(key);
  };
  const value = next({ persistentLoad });
  if (!(value instanceof TorchStorage)) throw new Error("Expected a torch storage");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (const key of next()) {
    const storage = storages.get(key);
    const size = Number(view.getBigInt64(pos, true));
    pos += 8;
    const length = size * DTYPES[storage?.code]?.[1];
    if (!storage || size !== storage.size || pos + length > bytes.length) {
      throw new Error("A torch storage does not match its declaration");
    }
    storage.data = typedArray(storage.code, bytes.subarray(pos, pos + length));
    pos += length;
  }
  return value;
}

/** torch._utils._rebuild_tensor_v2(storage, offset, size, stride, ...) as a C-ordered array. */
function tensorFromStorage(storage, offset, shape, strides) {
  if (!(storage instanceof TorchStorage)) throw new Error("Unsupported torch tensor");
  const n = shape.length;
  const total = shape.reduce((a, b) => a * b, 1);
  if (storage.key !== null) {
    let step = 1;
    for (let i = n - 1; i >= 0; step *= shape[i--]) {
      if (strides[i] !== step) throw new Error("Only contiguous tensors can stay in the file");
    }
    if (strides.length !== n || offset < 0 || offset + total > storage.size) {
      throw new Error("A torch tensor extends past its storage");
    }
    return new TorchTensorRef(storage.key, storage.code, offset, shape);
  }
  if (!storage.data) throw new Error("Unsupported torch tensor");
  const { data } = storage;
  if (total === 0) return new NDArray(new data.constructor(0), shape);
  const last = offset + shape.reduce((sum, size, i) => sum + (size - 1) * strides[i], 0);
  if (strides.length !== n || offset < 0 || strides.some((v) => v < 0) || last >= data.length) {
    throw new Error("A torch tensor extends past its storage");
  }
  let contiguous = true;
  for (let i = n - 1, step = 1; i >= 0; step *= shape[i--]) if (strides[i] !== step) contiguous = false;
  if (contiguous) {
    const whole = offset === 0 && total === data.length;
    return new NDArray(whole ? data : data.slice(offset, offset + total), shape);
  }
  // A view (e.g. a transposed tensor): copy its elements in C order.
  const out = new data.constructor(total);
  const idx = new Array(n).fill(0);
  let src = offset;
  for (let c = 0; c < total; c++) {
    out[c] = data[src];
    for (let i = n - 1; i >= 0; i--) {
      src += strides[i];
      if (++idx[i] < shape[i]) break;
      src -= strides[i] * shape[i];
      idx[i] = 0;
    }
  }
  return new NDArray(out, shape);
}

function fortranToC(data, shape) {
  const out = new data.constructor(data.length);
  const n = shape.length;
  const fStride = new Array(n);
  fStride[0] = 1;
  for (let i = 1; i < n; i++) fStride[i] = fStride[i - 1] * shape[i - 1];
  const idx = new Array(n).fill(0);
  for (let c = 0; c < data.length; c++) {
    let f = 0;
    for (let i = 0; i < n; i++) f += idx[i] * fStride[i];
    out[c] = data[f];
    for (let i = n - 1; i >= 0; i--) {
      if (++idx[i] < shape[i]) break;
      idx[i] = 0;
    }
  }
  return out;
}

function sparseToDense(obj) {
  const st = obj.state;
  const get = (k) => toValue(st.get(k));
  const [rows, cols] = st.get("_shape");
  const data = get("data").data;
  if (obj.name.startsWith("coo")) {
    const r = get("row").data, c = get("col").data;
    const dense = new Float64Array(rows * cols);
    for (let k = 0; k < data.length; k++) dense[r[k] * cols + c[k]] += data[k];
    return new NDArray(dense, [rows, cols]);
  }
  const indices = get("indices").data;
  const indptr = get("indptr").data;
  const dense = new Float64Array(rows * cols);
  const isCsc = obj.name.startsWith("csc");
  const outer = isCsc ? cols : rows;
  for (let o = 0; o < outer; o++) {
    for (let k = indptr[o]; k < indptr[o + 1]; k++) {
      const inner = indices[k];
      const [r, c] = isCsc ? [inner, o] : [o, inner];
      dense[r * cols + c] = data[k];
    }
  }
  return new NDArray(dense, [rows, cols]);
}

function chumpyToArray(obj) {
  const st = obj.state;
  if (obj.name === "Select") {
    const base = toValue(st.get("a"));
    const idxs = toValue(st.get("idxs"));
    const ids = idxs instanceof NDArray ? idxs.data : idxs;
    const out = new Float64Array(ids.length);
    for (let i = 0; i < ids.length; i++) out[i] = base.data[ids[i]];
    const shape = st.get("preferred_shape") ?? [ids.length];
    return new NDArray(out, shape);
  }
  if (st.has("x")) return toValue(st.get("x"));
  throw new Error(`Unsupported chumpy object '${obj.name}'`);
}

/** Convert unpickled values to plain JS: NDArray, Map -> object, arrays, primitives. */
export function toValue(v) {
  if (v instanceof PyObject) {
    if (v.module === "numpy" && v.name === "ndarray") return ndarrayFromState(v.state);
    if (v.module.startsWith("scipy.sparse")) return sparseToDense(v);
    if (v.module.startsWith("chumpy")) return chumpyToArray(v);
    return v;
  }
  if (v instanceof Map) {
    const o = {};
    for (const [k, val] of v) o[k] = toValue(val);
    return o;
  }
  return v;
}
