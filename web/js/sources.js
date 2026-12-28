// Byte sources for model files. A source reads byte ranges lazily, so large archives
// (e.g. MHR's lod<N>.npz) are only read where needed.
//   source.size: Promise<number>
//   source.read(start, end): Promise<Uint8Array>   (end exclusive)

/** File served over HTTP; uses Range requests (serve.py supports them). */
export class UrlSource {
  constructor(url) {
    this.url = url;
    this.size = fetch(url, { method: "HEAD" }).then((res) => {
      if (!res.ok) throw new Error(`${url}: ${res.status} ${res.statusText}`);
      return Number(res.headers.get("Content-Length"));
    });
  }

  async read(start, end) {
    if (end <= start) return new Uint8Array(0);
    const res = await fetch(this.url, { headers: { Range: `bytes=${start}-${end - 1}` } });
    if (!res.ok) throw new Error(`${this.url}: ${res.status} ${res.statusText}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    // A server without Range support returns the whole file.
    return res.status === 206 ? buf : buf.subarray(start, end);
  }

  async readAll() {
    return this.read(0, await this.size);
  }
}

/** In-memory bytes (tests, or files read by other means). */
export class BytesSource {
  constructor(bytes) {
    this.bytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    this.size = Promise.resolve(this.bytes.length);
  }

  async read(start, end) {
    return this.bytes.subarray(start, end);
  }

  async readAll() {
    return this.bytes;
  }
}
