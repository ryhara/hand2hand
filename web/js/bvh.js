// Rays against a triangle mesh that keeps its topology while its vertices move: a
// bounding volume hierarchy built once and refitted to the current positions.

const LEAF_SIZE = 4;

export class TriangleBVH {
  /**
   * @param faces Uint32Array(F*3) vertex indices
   * @param positions Float64Array(V*3) positions to build the hierarchy from
   */
  constructor(faces, positions) {
    this.faces = faces;
    const count = faces.length / 3;
    const centroids = new Float64Array(count * 3);
    for (let f = 0; f < count; f++) {
      for (let c = 0; c < 3; c++) {
        centroids[f * 3 + c] = (positions[faces[f * 3] * 3 + c] + positions[faces[f * 3 + 1] * 3 + c]
          + positions[faces[f * 3 + 2] * 3 + c]) / 3;
      }
    }
    this.order = Uint32Array.from({ length: count }, (_, i) => i); // triangles, grouped by leaf
    // Nodes in the order they are created, so that children come after their parent.
    const start = [], end = [], left = [], right = [];
    const split = (lo, hi) => {
      const node = start.length;
      start.push(lo); end.push(hi); left.push(-1); right.push(-1);
      if (hi - lo <= LEAF_SIZE) return node;
      // Halve along the axis on which the centroids spread most.
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (let i = lo; i < hi; i++) {
        for (let c = 0; c < 3; c++) {
          const v = centroids[this.order[i] * 3 + c];
          if (v < min[c]) min[c] = v;
          if (v > max[c]) max[c] = v;
        }
      }
      let axis = 0;
      for (let c = 1; c < 3; c++) if (max[c] - min[c] > max[axis] - min[axis]) axis = c;
      this.order.subarray(lo, hi).sort((a, b) => centroids[a * 3 + axis] - centroids[b * 3 + axis]);
      const mid = (lo + hi) >> 1;
      left[node] = split(lo, mid);
      right[node] = split(mid, hi);
      return node;
    };
    split(0, count);
    this.start = Int32Array.from(start);
    this.end = Int32Array.from(end);
    this.left = Int32Array.from(left);
    this.right = Int32Array.from(right);
    this.boxes = new Float64Array(start.length * 6); // min xyz, max xyz
    this.refit(positions);
  }

  /** Fit the boxes to new vertex positions. */
  refit(positions) {
    this.positions = positions;
    const { boxes, faces, order } = this;
    for (let node = this.start.length - 1; node >= 0; node--) {
      const box = boxes.subarray(node * 6, node * 6 + 6);
      if (this.left[node] < 0) {
        box.fill(Infinity, 0, 3);
        box.fill(-Infinity, 3, 6);
        for (let i = this.start[node]; i < this.end[node]; i++) {
          for (let k = 0; k < 3; k++) {
            const v = faces[order[i] * 3 + k] * 3;
            for (let c = 0; c < 3; c++) {
              const x = positions[v + c];
              if (x < box[c]) box[c] = x;
              if (x > box[3 + c]) box[3 + c] = x;
            }
          }
        }
      } else {
        const a = this.left[node] * 6, b = this.right[node] * 6;
        for (let c = 0; c < 3; c++) {
          box[c] = Math.min(boxes[a + c], boxes[b + c]);
          box[3 + c] = Math.max(boxes[a + 3 + c], boxes[b + 3 + c]);
        }
      }
    }
  }

  /**
   * Distances along the ray `origin + t * direction` (t > minDistance) at which it
   * crosses the mesh, in increasing order. A ray through an edge crosses both of its
   * triangles at the same place: crossings closer than `sameCrossing` count once.
   */
  crossings(ox, oy, oz, dx, dy, dz, { minDistance = 1e-9, sameCrossing = 1e-10 } = {}) {
    const { boxes, faces, order, positions: p } = this;
    const o = [ox, oy, oz], d = [dx, dy, dz];
    const hits = [];
    const stack = [0];
    while (stack.length) {
      const node = stack.pop();
      // Slab test of the ray against the box.
      let near = 0, far = Infinity;
      for (let c = 0; c < 3 && near <= far; c++) {
        const lo = boxes[node * 6 + c], hi = boxes[node * 6 + 3 + c];
        if (d[c] === 0) {
          if (o[c] < lo || o[c] > hi) far = -1;
        } else {
          let t0 = (lo - o[c]) / d[c], t1 = (hi - o[c]) / d[c];
          if (t0 > t1) [t0, t1] = [t1, t0];
          if (t0 > near) near = t0;
          if (t1 < far) far = t1;
        }
      }
      if (near > far) continue;
      if (this.left[node] >= 0) {
        stack.push(this.left[node], this.right[node]);
        continue;
      }
      for (let i = this.start[node]; i < this.end[node]; i++) {
        // Möller-Trumbore.
        const f = order[i] * 3;
        const a = faces[f] * 3, b = faces[f + 1] * 3, c = faces[f + 2] * 3;
        const e1x = p[b] - p[a], e1y = p[b + 1] - p[a + 1], e1z = p[b + 2] - p[a + 2];
        const e2x = p[c] - p[a], e2y = p[c + 1] - p[a + 1], e2z = p[c + 2] - p[a + 2];
        const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
        const det = e1x * hx + e1y * hy + e1z * hz;
        if (Math.abs(det) <= 1e-14) continue;
        const inv = 1 / det;
        const sx = ox - p[a], sy = oy - p[a + 1], sz = oz - p[a + 2];
        const u = inv * (sx * hx + sy * hy + sz * hz);
        if (u < 0) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const v = inv * (dx * qx + dy * qy + dz * qz);
        if (v < 0 || u + v > 1) continue;
        const t = inv * (e2x * qx + e2y * qy + e2z * qz);
        if (t > minDistance) hits.push(t);
      }
    }
    hits.sort((x, y) => x - y);
    return hits.filter((t, i) => i === 0 || t - hits[i - 1] >= sameCrossing);
  }
}
