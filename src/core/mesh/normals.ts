/**
 * Area-weighted smooth vertex normals for packed positions and outward surface
 * triangles. Writes into an existing buffer, matching renderExport.wgsl's
 * winding and +Y fallback for vertices without a usable surface normal.
 */
export function writeSmoothVertexNormals(
  positions: Float32Array,
  triangles: Uint32Array,
  out: Float32Array,
): void {
  out.fill(0);
  for (let t = 0; t < triangles.length; t += 3) {
    const a = 3 * triangles[t];
    const b = 3 * triangles[t + 1];
    const c = 3 * triangles[t + 2];
    const ux = positions[b] - positions[a];
    const uy = positions[b + 1] - positions[a + 1];
    const uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a];
    const vy = positions[c + 1] - positions[a + 1];
    const vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let i = 0; i < out.length; i += 3) {
    const len = Math.hypot(out[i], out[i + 1], out[i + 2]);
    if (len <= 1e-12) {
      out[i] = 0;
      out[i + 1] = 1;
      out[i + 2] = 0;
    } else {
      out[i] /= len;
      out[i + 1] /= len;
      out[i + 2] /= len;
    }
  }
}
