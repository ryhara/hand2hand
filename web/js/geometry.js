// Small linear-algebra helpers shared by model adapters (row-major, Float64Array).

/** Rodrigues' formula: axis-angle [x, y, z] -> 3x3 rotation (row-major, length 9). */
export function axisAngleToMatrix(x, y, z, out = new Float64Array(9)) {
  const angle = Math.hypot(x, y, z);
  if (angle < 1e-12) {
    out.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    return out;
  }
  const kx = x / angle, ky = y / angle, kz = z / angle;
  const s = Math.sin(angle), c = Math.cos(angle), t = 1 - c;
  out[0] = c + kx * kx * t;      out[1] = kx * ky * t - kz * s; out[2] = kx * kz * t + ky * s;
  out[3] = ky * kx * t + kz * s; out[4] = c + ky * ky * t;      out[5] = ky * kz * t - kx * s;
  out[6] = kz * kx * t - ky * s; out[7] = kz * ky * t + kx * s; out[8] = c + kz * kz * t;
  return out;
}

/**
 * Forward kinematics + linear blend skinning.
 * @param rots Float64Array(J*9) local rotations
 * @param restJoints Float64Array(J*3)
 * @param parents Int32Array(J), -1 for root, topologically sorted
 * @param vertices Float64Array(V*3) rest-pose (shaped + posed blend shapes) vertices
 * @param weights Float64Array(V*J)
 * @returns {{vertices: Float64Array, joints: Float64Array}}
 */
export function skin(rots, restJoints, parents, vertices, weights) {
  const J = parents.length;
  const V = vertices.length / 3;
  // World transforms as 3x4 (R | t).
  const world = new Float64Array(J * 12);
  for (let j = 0; j < J; j++) {
    const p = parents[j];
    const R = rots.subarray(j * 9, j * 9 + 9);
    const tx = restJoints[j * 3] - (p >= 0 ? restJoints[p * 3] : 0);
    const ty = restJoints[j * 3 + 1] - (p >= 0 ? restJoints[p * 3 + 1] : 0);
    const tz = restJoints[j * 3 + 2] - (p >= 0 ? restJoints[p * 3 + 2] : 0);
    const W = world.subarray(j * 12, j * 12 + 12);
    if (p < 0) {
      for (let r = 0; r < 3; r++) {
        W[r * 4] = R[r * 3]; W[r * 4 + 1] = R[r * 3 + 1]; W[r * 4 + 2] = R[r * 3 + 2];
      }
      W[3] = tx; W[7] = ty; W[11] = tz;
    } else {
      const P = world.subarray(p * 12, p * 12 + 12);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          W[r * 4 + c] = P[r * 4] * R[c] + P[r * 4 + 1] * R[3 + c] + P[r * 4 + 2] * R[6 + c];
        }
        W[r * 4 + 3] = P[r * 4] * tx + P[r * 4 + 1] * ty + P[r * 4 + 2] * tz + P[r * 4 + 3];
      }
    }
  }
  const joints = new Float64Array(J * 3);
  const A = new Float64Array(J * 12); // skinning transforms: world * inverse(rest)
  for (let j = 0; j < J; j++) {
    const W = world.subarray(j * 12, j * 12 + 12);
    joints[j * 3] = W[3]; joints[j * 3 + 1] = W[7]; joints[j * 3 + 2] = W[11];
    const jx = restJoints[j * 3], jy = restJoints[j * 3 + 1], jz = restJoints[j * 3 + 2];
    for (let r = 0; r < 3; r++) {
      A[j * 12 + r * 4] = W[r * 4];
      A[j * 12 + r * 4 + 1] = W[r * 4 + 1];
      A[j * 12 + r * 4 + 2] = W[r * 4 + 2];
      A[j * 12 + r * 4 + 3] = W[r * 4 + 3] - (W[r * 4] * jx + W[r * 4 + 1] * jy + W[r * 4 + 2] * jz);
    }
  }
  const out = new Float64Array(V * 3);
  const M = new Float64Array(12);
  for (let v = 0; v < V; v++) {
    M.fill(0);
    for (let j = 0; j < J; j++) {
      const w = weights[v * J + j];
      if (w === 0) continue;
      for (let k = 0; k < 12; k++) M[k] += w * A[j * 12 + k];
    }
    const x = vertices[v * 3], y = vertices[v * 3 + 1], z = vertices[v * 3 + 2];
    out[v * 3] = M[0] * x + M[1] * y + M[2] * z + M[3];
    out[v * 3 + 1] = M[4] * x + M[5] * y + M[6] * z + M[7];
    out[v * 3 + 2] = M[8] * x + M[9] * y + M[10] * z + M[11];
  }
  return { vertices: out, joints };
}

/**
 * Palm frame from four joints (flat xyz array). `normal` points out of the palm for
 * either hand; `up` points from the wrist towards the middle finger.
 */
export function palmFrameFromJoints(joints, { wrist, index, middle, pinky }, side) {
  const at = (j) => [joints[j * 3], joints[j * 3 + 1], joints[j * 3 + 2]];
  const w = at(wrist);
  const a = at(index).map((v, i) => v - w[i]);
  const b = at(pinky).map((v, i) => v - w[i]);
  const sign = side === "left" ? -1 : 1;
  const normal = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    .map((v) => v * sign);
  const up = at(middle).map((v, i) => v - w[i]);
  return { normal, up };
}

/** Mask of `root` and all its descendants (joints must be topologically sorted). */
export function subtreeMask(parents, root) {
  const mask = new Uint8Array(parents.length);
  mask[root] = 1;
  for (let j = root + 1; j < parents.length; j++) if (parents[j] >= 0 && mask[parents[j]]) mask[j] = 1;
  return mask;
}

/**
 * Part of a skinned mesh: the joints in `jointMask` and the vertices whose skinning
 * weight on those joints is at least 0.5 (`regionWeight(v)` gives that weight).
 * Returns the kept joint / vertex indices, re-indexed parents and faces, and a map
 * from original to new joint indices.
 */
export function extractRegion({ parents, jointMask, numVertices, faces, regionWeight }) {
  const joints = Int32Array.from([...jointMask.keys()].filter((j) => jointMask[j]));
  const jointMap = new Map([...joints].map((j, i) => [j, i]));
  const regionParents = Int32Array.from(joints, (j) => jointMap.get(parents[j]) ?? -1);
  const vertexIndices = [];
  const vertexMap = new Int32Array(numVertices).fill(-1);
  for (let v = 0; v < numVertices; v++) {
    if (regionWeight(v) >= 0.5) {
      vertexMap[v] = vertexIndices.length;
      vertexIndices.push(v);
    }
  }
  const tris = [];
  for (let f = 0; f < faces.length; f += 3) {
    const a = vertexMap[faces[f]], b = vertexMap[faces[f + 1]], c = vertexMap[faces[f + 2]];
    if (a >= 0 && b >= 0 && c >= 0) tris.push(a, b, c);
  }
  return {
    joints, jointMap, parents: regionParents,
    vertexIndices: Int32Array.from(vertexIndices), faces: Uint32Array.from(tris),
  };
}

/**
 * The rotation closest to a 3x3 matrix (row by row) of positive determinant: the orthogonal
 * factor of its polar decomposition, by Newton's iteration.
 */
export function nearestRotation(matrix, iterations = 20) {
  const size = (m) => Math.sqrt(m.reduce((sum, v) => sum + v * v, 0));
  let x = Float64Array.from(matrix);
  for (let n = 0; n < iterations; n++) {
    const cofactors = Float64Array.of(
      x[4] * x[8] - x[5] * x[7], x[5] * x[6] - x[3] * x[8], x[3] * x[7] - x[4] * x[6],
      x[7] * x[2] - x[8] * x[1], x[8] * x[0] - x[6] * x[2], x[6] * x[1] - x[7] * x[0],
      x[1] * x[5] - x[2] * x[4], x[2] * x[3] - x[0] * x[5], x[0] * x[4] - x[1] * x[3]);
    const det = x[0] * cofactors[0] + x[1] * cofactors[1] + x[2] * cofactors[2];
    const inverse = cofactors.map((v) => v / det);
    const scale = Math.sqrt(size(inverse) / size(x));
    x = x.map((v, i) => 0.5 * (scale * v + inverse[i] / scale));
  }
  return x;
}
