// A surface with UV coordinates, prepared for drawing: where a vertex has several UV
// coordinates (along the seams of the texture) it is drawn once for each.

/**
 * @param faces Uint32Array(F*3) vertex indices
 * @param uvFaces Uint32Array(F*3) index of the UV coordinates of each corner
 * @param uvs Float32Array(T*2) UV coordinates, v = 0 at the bottom of the image
 * @returns {{ source: Uint32Array, uvs: Float32Array, faces: Uint32Array }}
 *   `source`: the vertex that each drawn vertex is a copy of; `uvs`: their coordinates,
 *   for an image whose first row is at the top (v flipped); `faces`: over the drawn vertices
 */
export function splitAtSeams(faces, uvFaces, uvs) {
  if (uvFaces.length !== faces.length) throw new Error("uv.faces must have one index for each corner of faces");
  const ids = new Map(); // "vertex/uv" -> drawn vertex
  const source = [], coords = [];
  const out = new Uint32Array(faces.length);
  for (let i = 0; i < faces.length; i++) {
    const key = faces[i] * 4294967296 + uvFaces[i];
    let id = ids.get(key);
    if (id === undefined) {
      id = source.length;
      ids.set(key, id);
      source.push(faces[i]);
      coords.push(uvs[uvFaces[i] * 2], 1 - uvs[uvFaces[i] * 2 + 1]);
    }
    out[i] = id;
  }
  return { source: Uint32Array.from(source), uvs: Float32Array.from(coords), faces: out };
}

/** Unit normals of the vertices: those of their faces, weighted by the areas. */
export function vertexNormals(vertices, faces) {
  const normals = new Float64Array(vertices.length);
  for (let f = 0; f < faces.length; f += 3) {
    const a = faces[f] * 3, b = faces[f + 1] * 3, c = faces[f + 2] * 3;
    const ux = vertices[b] - vertices[a], uy = vertices[b + 1] - vertices[a + 1], uz = vertices[b + 2] - vertices[a + 2];
    const vx = vertices[c] - vertices[a], vy = vertices[c + 1] - vertices[a + 1], vz = vertices[c + 2] - vertices[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) {
      normals[v] += nx;
      normals[v + 1] += ny;
      normals[v + 2] += nz;
    }
  }
  for (let v = 0; v < normals.length; v += 3) {
    const length = Math.max(Math.hypot(normals[v], normals[v + 1], normals[v + 2]), 1e-12);
    normals[v] /= length;
    normals[v + 1] /= length;
    normals[v + 2] /= length;
  }
  return normals;
}
