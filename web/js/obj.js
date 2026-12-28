// Reader for Wavefront .obj meshes: vertices, faces, and texture coordinates and normals
// with their own indices. Materials, groups and curves are ignored.

/**
 * Parse the text of an .obj file. Faces with more than three corners are split into
 * triangles around their first corner. Indices start at zero.
 *
 * A corner of a face has a vertex and, independently, a texture coordinate and a normal:
 * `uvFaces` and `normalFaces` index `uvs` and `normals` for the same corners as `faces`.
 * They are null unless every face has them.
 * @param options.fillUvs if only some of the faces have texture coordinates, give the others
 *   the point (0, 0), added after the coordinates of the file, instead of leaving out all
 * @returns {{ vertices: Float64Array, faces: Uint32Array, uvs: Float64Array | null,
 *   uvFaces: Uint32Array | null, normals: Float64Array | null, normalFaces: Uint32Array | null }}
 */
export function parseObj(text, { fillUvs = false } = {}) {
  const vertices = [], uvs = [], normals = [];
  const faces = [], uvFaces = [], normalFaces = [];
  const lines = text.split(/\r\n|\r|\n/);
  const number = (token, line) => {
    const value = Number(token);
    if (token === undefined || token === "" || Number.isNaN(value)) {
      throw new Error(`OBJ line ${line}: '${token}' is not a number`);
    }
    return value;
  };
  // A one-based index, or a negative one counted from the last element read so far.
  const index = (token, count, line) => {
    const value = number(token, line);
    const i = value > 0 ? value - 1 : count + value;
    if (!Number.isInteger(value) || value === 0 || i < 0 || i >= count) {
      throw new Error(`OBJ line ${line}: index ${token} is out of range`);
    }
    return i;
  };
  lines.forEach((raw, k) => {
    const line = k + 1;
    const hash = raw.indexOf("#");
    const parts = (hash < 0 ? raw : raw.slice(0, hash)).trim().split(/\s+/);
    const kind = parts[0];
    if (kind === "v" || kind === "vn") { // x y z (a vertex may be followed by w or a colour)
      if (parts.length < 4) throw new Error(`OBJ line ${line}: three coordinates are needed`);
      const out = kind === "v" ? vertices : normals;
      for (let i = 1; i <= 3; i++) out.push(number(parts[i], line));
    } else if (kind === "vt") { // u v, possibly followed by w
      uvs.push(number(parts[1], line), parts.length > 2 ? number(parts[2], line) : 0);
    } else if (kind === "f") {
      const corners = parts.slice(1).map((c) => c.split("/"));
      if (corners.length < 3) throw new Error(`OBJ line ${line}: a face needs three corners`);
      const v = corners.map((c) => index(c[0], vertices.length / 3, line));
      const t = corners.filter((c) => c[1]).map((c) => index(c[1], uvs.length / 2, line));
      const n = corners.filter((c) => c[2]).map((c) => index(c[2], normals.length / 3, line));
      for (let i = 1; i < corners.length - 1; i++) {
        faces.push(v[0], v[i], v[i + 1]);
        if (t.length === corners.length) uvFaces.push(t[0], t[i], t[i + 1]);
        else if (fillUvs) uvFaces.push(-1, -1, -1);
        if (n.length === corners.length) normalFaces.push(n[0], n[i], n[i + 1]);
      }
    }
  });
  if (fillUvs && uvFaces.includes(-1)) {
    if (uvFaces.every((i) => i < 0)) uvFaces.length = 0;
    else {
      const added = uvs.length / 2;
      uvs.push(0, 0);
      uvFaces.forEach((v, i) => { if (v < 0) uvFaces[i] = added; });
    }
  }
  const hasUv = faces.length > 0 && uvFaces.length === faces.length;
  const hasNormal = faces.length > 0 && normalFaces.length === faces.length;
  return {
    vertices: Float64Array.from(vertices),
    faces: Uint32Array.from(faces),
    uvs: hasUv ? Float64Array.from(uvs) : null,
    uvFaces: hasUv ? Uint32Array.from(uvFaces) : null,
    normals: hasNormal ? Float64Array.from(normals) : null,
    normalFaces: hasNormal ? Uint32Array.from(normalFaces) : null,
  };
}
