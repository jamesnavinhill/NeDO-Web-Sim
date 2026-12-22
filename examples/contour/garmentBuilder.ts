/**
 * Exact ray-fitted procedural garments tailored directly onto the live GLB figure's
 * deformable torso silhouette.
 *
 * Supports two sculptural silhouettes:
 *  - `'bodice'` (default): Full tailored architectural ribbed-knit bodice spanning
 *    upper hips -> natural waist -> sculpted scoop neckline across the bust.
 *  - `'corset'`: High-compression sculpted waist cincher band for concentrated
 *    midriff indentation studies.
 *
 * Uses exact horizontal ray-triangle intersection outward from the torso centerline
 * at every `(row, angle)` sample so step 0 starts 100% penetration-free even in
 * concave anatomical hollows (small of the back, under-bust crease), with gentle
 * rest pre-fit (`cinch`) and light top-seam stabilizer attachments so the user can
 * grab & pull ANY part of the garment to visibly reshape the figure's body mesh.
 */
import * as THREE from 'three/webgpu';
import type { FittingFigure } from './figureMesh.ts';

const TAU = Math.PI * 2;

export type GarmentStyle = 'bodice' | 'corset';

export interface GarmentAttachmentSpec {
  readonly clothVertexIndex: number;
  readonly triangleIndex: number;
  readonly barycentric: [number, number, number];
  readonly localOffset: [number, number, number];
}

export interface FittedGarmentData {
  readonly style: GarmentStyle;
  /** Tailored rest positions passed to `world.addCloth({ positions })` (creates natural snug fit). */
  readonly restPositions: Float32Array;
  /** Penetration-free initial world positions (+5.5 mm clearance) passed to `cloth.reset(...)`. */
  readonly initialPositions: Float32Array;
  /** Cloth triangle indices [T * 3]. */
  readonly triangles: Uint32Array;
  /** Subtle upper-seam surface attachments keeping the garment seated vertically while allowing free grabs. */
  readonly attachments: readonly GarmentAttachmentSpec[];
  /** Vertex adjacency for smooth handful-patch pointer grabbing. */
  readonly neighbors: readonly (readonly number[])[];
  /** Representative front-right waist vertex index for the automated pull demo & Playwright grab test. */
  readonly demoGrabVertex: number;
  /** Render mesh bound directly to the `ClothBody`. */
  readonly mesh: THREE.Mesh;
  setSheer(enabled: boolean): void;
  dispose(): void;
}

/** Exact Möller–Trumbore ray-triangle hit distance (returns -1 on miss). */
function rayTriangleHit(
  ox: number, oy: number, oz: number,
  dx: number, dy: number, dz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): number {
  const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
  const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
  const px = dy * e2z - dz * e2y;
  const py = dz * e2x - dx * e2z;
  const pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-10) return -1;
  const invDet = 1 / det;
  const tx = ox - ax, ty = oy - ay, tz = oz - az;
  const u = (tx * px + ty * py + tz * pz) * invDet;
  if (u < -1e-4 || u > 1 + 1e-4) return -1;
  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * invDet;
  if (v < -1e-4 || u + v > 1 + 2e-4) return -1;
  const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
  return t > 0 ? t : -1;
}

function closestPointOnTriangleBary(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): { distSq: number; u: number; v: number; w: number } {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    const dx = px - ax, dy = py - ay, dz = pz - az;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 1, v: 0, w: 0 };
  }

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    const dx = px - bx, dy = py - by, dz = pz - bz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 0, v: 1, w: 0 };
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const dx = px - (ax + v * abx), dy = py - (ay + v * aby), dz = pz - (az + v * abz);
    return { distSq: dx * dx + dy * dy + dz * dz, u: 1 - v, v, w: 0 };
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    const dx = px - cx, dy = py - cy, dz = pz - cz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 0, v: 0, w: 1 };
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const dx = px - (ax + w * acx), dy = py - (ay + w * acy), dz = pz - (az + w * acz);
    return { distSq: dx * dx + dy * dy + dz * dz, u: 1 - w, v: 0, w };
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    const dx = px - (bx + w * (cx - bx)), dy = py - (by + w * (cy - by)), dz = pz - (bz + w * (cz - bz));
    return { distSq: dx * dx + dy * dy + dz * dz, u: 0, v: 1 - w, w };
  }

  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  const u = 1 - v - w;
  const dx = px - (ax + abx * v + acx * w);
  const dy = py - (ay + aby * v + acy * w);
  const dz = pz - (az + abz * v + acz * w);
  return { distSq: dx * dx + dy * dy + dz * dz, u, v, w };
}

function createRibbedKnitMaterial(style: GarmentStyle): THREE.MeshPhysicalNodeMaterial {
  const size = 256;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const colCtx = colCanvas.getContext('2d')!;

  const normCanvas = document.createElement('canvas');
  normCanvas.width = size;
  normCanvas.height = size;
  const normCtx = normCanvas.getContext('2d')!;

  const colImg = colCtx.createImageData(size, size);
  const normImg = normCtx.createImageData(size, size);

  // Bodice: architectural Prussian slate-indigo ribbed knit; Corset: deep smoked terracotta twill
  const baseRgb = style === 'bodice' ? [43, 64, 86] : [132, 54, 42];
  const sheenHex = style === 'bodice' ? 0x9ab5ce : 0xe8a890;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const rib = Math.sin((x / size) * TAU * 32);
      const wale = Math.cos((y / size) * TAU * 48 + rib * 0.35);
      const shade = 1.0 + rib * 0.08 + wale * 0.04;
      const o = (y * size + x) * 4;
      colImg.data[o] = Math.min(255, Math.max(0, Math.round(baseRgb[0] * shade)));
      colImg.data[o + 1] = Math.min(255, Math.max(0, Math.round(baseRgb[1] * shade)));
      colImg.data[o + 2] = Math.min(255, Math.max(0, Math.round(baseRgb[2] * shade)));
      colImg.data[o + 3] = 255;

      const dx = Math.cos((x / size) * TAU * 32) * 0.55;
      const dy = -Math.sin((y / size) * TAU * 48) * 0.24;
      const inv = 1 / Math.hypot(dx, dy, 1);
      normImg.data[o] = Math.round((-dx * inv * 0.5 + 0.5) * 255);
      normImg.data[o + 1] = Math.round((-dy * inv * 0.5 + 0.5) * 255);
      normImg.data[o + 2] = Math.round((inv * 0.5 + 0.5) * 255);
      normImg.data[o + 3] = 255;
    }
  }
  colCtx.putImageData(colImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(style === 'bodice' ? 6 : 5, style === 'bodice' ? 3.2 : 1.6);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(style === 'bodice' ? 6 : 5, style === 'bodice' ? 3.2 : 1.6);
  normalMap.colorSpace = THREE.NoColorSpace;
  normalMap.anisotropy = 8;

  return new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color(0xffffff),
    map,
    normalMap,
    normalScale: new THREE.Vector2(0.45, 0.45),
    metalness: 0.02,
    roughness: 0.62,
    sheen: 0.78,
    sheenRoughness: 0.48,
    sheenColor: new THREE.Color(sheenHex),
    side: THREE.DoubleSide,
  });
}

export function buildFittedGarment(
  figure: FittingFigure,
  style: GarmentStyle,
  scene: THREE.Scene,
): FittedGarmentData {
  const tPos = figure.initialPositions;
  const tTris = figure.triangles;
  const tVertCount = tPos.length / 3;
  const tTriCount = tTris.length / 3;

  // Measure vertical extent of the extracted deformable torso in world space
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < tVertCount; i++) {
    const y = tPos[i * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const spanY = maxY - minY;

  // Both silhouettes provide complete, modest, architectural coverage over the bust through hips:
  // - 'bodice' (default): full tailored strapless sheath bodice spanning hips -> waist -> upper bust.
  // - 'corset': high-compression couture bustier corset with stronger waist contouring.
  const isBodice = style === 'bodice';
  const yLoFrac = isBodice ? 0.14 : 0.19;
  const yHiFrac = isBodice ? 0.94 : 0.91;
  const N_RING = 56;
  const N_ROWS = isBodice ? 22 : 18;
  const CLEARANCE = 0.0062; // 6.2 mm penetration-free clearance (> 4.5 mm body contact radius)
  const MAX_CINCH = isBodice ? 0.87 : 0.82; // 13% bodice waist contour / 18% high-compression bustier

  // Precompute triangle Y bounds for fast horizontal ray-triangle sampling
  const triMinY = new Float32Array(tTriCount);
  const triMaxY = new Float32Array(tTriCount);
  for (let t = 0; t < tTriCount; t++) {
    const y0 = tPos[tTris[t * 3] * 3 + 1];
    const y1 = tPos[tTris[t * 3 + 1] * 3 + 1];
    const y2 = tPos[tTris[t * 3 + 2] * 3 + 1];
    triMinY[t] = Math.min(y0, y1, y2);
    triMaxY[t] = Math.max(y0, y1, y2);
  }

  // Compute smooth horizontal centerline (cx, cz) across the torso height
  const centerAtY = (y: number): [number, number] => {
    let sx = 0;
    let sz = 0;
    let cnt = 0;
    for (let i = 0; i < tVertCount; i++) {
      if (Math.abs(tPos[i * 3 + 1] - y) <= 0.020) {
        sx += tPos[i * 3];
        sz += tPos[i * 3 + 2];
        cnt++;
      }
    }
    return cnt > 0 ? [sx / cnt, sz / cnt] : [0, 0];
  };

  // Sample exact raycast radius on the torso surface at (y, theta)
  const sampleRadius = (cx: number, y: number, cz: number, dx: number, dz: number): number => {
    let maxR = -1;
    for (let t = 0; t < tTriCount; t++) {
      if (y < triMinY[t] - 1e-4 || y > triMaxY[t] + 1e-4) continue;
      const i0 = tTris[t * 3] * 3;
      const i1 = tTris[t * 3 + 1] * 3;
      const i2 = tTris[t * 3 + 2] * 3;
      const hit = rayTriangleHit(
        cx, y, cz,
        dx, 0, dz,
        tPos[i0], tPos[i0 + 1], tPos[i0 + 2],
        tPos[i1], tPos[i1 + 1], tPos[i1 + 2],
        tPos[i2], tPos[i2 + 1], tPos[i2 + 2],
      );
      if (hit > maxR) maxR = hit;
    }
    return maxR;
  };

  const totalVerts = N_ROWS * N_RING;
  const restPositions = new Float32Array(totalVerts * 3);
  const initialPositions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);

  for (let r = 0; r < N_ROWS; r++) {
    const fy = r / (N_ROWS - 1);
    const yBase = minY + spanY * (yLoFrac + fy * (yHiFrac - yLoFrac));

    // Measure exact surface radius around the ring for this row
    const rawR = new Float32Array(N_RING);
    const rowY = new Float32Array(N_RING);
    const rowCx = new Float32Array(N_RING);
    const rowCz = new Float32Array(N_RING);

    for (let k = 0; k < N_RING; k++) {
      const th = (k / N_RING) * TAU; // th = 0 -> +Z (front center), th = PI -> -Z (spine)
      const frontCos = Math.cos(th); // +1 front center, -1 back center

      // Tailored couture neckline & clean level architectural hip hem (never dips into inner-thigh crease)
      let yOffset = 0;
      const topWeight = Math.pow(fy, 2.5);
      const frontMask = Math.max(0, frontCos);
      // Slight architectural sweetheart softening at front neckline (~0.8 cm) while staying cleanly over bust
      yOffset -= (isBodice ? 0.007 : 0.010) * topWeight * frontMask * frontMask;

      const y = Math.min(maxY - 0.008, Math.max(minY + 0.014, yBase + yOffset));
      rowY[k] = y;
      const [cx, cz] = centerAtY(y);
      rowCx[k] = cx;
      rowCz[k] = cz;

      const sx = Math.sin(th);
      const sz = Math.cos(th);
      // Sample at y and ±4 mm vertically and take max radius to guarantee zero penetration across slopes
      const r0 = sampleRadius(cx, y, cz, sx, sz);
      const rUp = sampleRadius(cx, Math.min(maxY - 0.004, y + 0.004), cz, sx, sz);
      const rDn = sampleRadius(cx, Math.max(minY + 0.004, y - 0.004), cz, sx, sz);
      rawR[k] = Math.max(r0, rUp, rDn);
    }

    // Fill any rare ray miss via circular neighbor interpolation + gentle outer-envelope smoothing
    for (let k = 0; k < N_RING; k++) {
      if (rawR[k] <= 0.02) {
        const prev = rawR[(k - 1 + N_RING) % N_RING];
        const next = rawR[(k + 1) % N_RING];
        rawR[k] = prev > 0.02 && next > 0.02 ? 0.5 * (prev + next) : Math.max(prev, next, 0.11);
      }
    }
    const smoothR = new Float32Array(rawR);
    for (let k = 0; k < N_RING; k++) {
      const l = rawR[(k - 1 + N_RING) % N_RING];
      const c = rawR[k];
      const n = rawR[(k + 1) % N_RING];
      // Never shrink below exact surface radius so initial clearance stays conservative everywhere
      smoothR[k] = Math.max(c, 0.25 * l + 0.5 * c + 0.25 * n);
    }

    // Graduated waist-focused tailoring cinch:
    // Hugs smoothly over bust & hips (96% ease) and cinches cleanly across the natural waist (87% / 82%),
    // visibly sculpting the soft alabaster figure at rest and amplifying dramatically when pulled!
    const waistBell = Math.exp(-Math.pow((fy - 0.50) / 0.28, 2));
    const rowCinch = 0.96 - (0.96 - MAX_CINCH) * waistBell;

    for (let k = 0; k < N_RING; k++) {
      const idx = r * N_RING + k;
      const th = (k / N_RING) * TAU;
      const sx = Math.sin(th);
      const sz = Math.cos(th);
      const rad = smoothR[k];
      const initR = rad + CLEARANCE;
      const restR = rad * rowCinch;

      initialPositions[idx * 3] = rowCx[k] + sx * initR;
      initialPositions[idx * 3 + 1] = rowY[k];
      initialPositions[idx * 3 + 2] = rowCz[k] + sz * initR;

      restPositions[idx * 3] = rowCx[k] + sx * restR;
      restPositions[idx * 3 + 1] = rowY[k];
      restPositions[idx * 3 + 2] = rowCz[k] + sz * restR;

      uvs[idx * 2] = k / N_RING;
      uvs[idx * 2 + 1] = fy;
    }
  }

  // Triangulate closed fitted cylinder (alternating quad diagonals for isotropic stretch folds)
  const tris: number[] = [];
  const adjSets: Set<number>[] = Array.from({ length: totalVerts }, () => new Set<number>());
  for (let r = 0; r < N_ROWS - 1; r++) {
    for (let k = 0; k < N_RING; k++) {
      const kn = (k + 1) % N_RING;
      const a = r * N_RING + k;
      const b = r * N_RING + kn;
      const c = (r + 1) * N_RING + kn;
      const d = (r + 1) * N_RING + k;
      if (((r + k) & 1) === 0) {
        tris.push(a, b, c, a, c, d);
      } else {
        tris.push(a, b, d, b, c, d);
      }
      adjSets[a].add(b); adjSets[b].add(a);
      adjSets[b].add(c); adjSets[c].add(b);
      adjSets[c].add(d); adjSets[d].add(c);
      adjSets[d].add(a); adjSets[a].add(d);
    }
  }
  const triangles = Uint32Array.from(tris);
  const neighbors = adjSets.map((s) => Array.from(s));

  // Discreet upper-seam surface attachments (6 light stays near the upper bust seam):
  // keeps strapless garment seated cleanly without impeding grabs across the waist, flanks & hips!
  const attachments: GarmentAttachmentSpec[] = [];
  const anchorRow = N_ROWS - 2;
  const numAnchors = 6;
  for (let a = 0; a < numAnchors; a++) {
    const bin = Math.round(((a + 0.5) / numAnchors) * N_RING) % N_RING;
    const clothVert = anchorRow * N_RING + bin;
    const px = initialPositions[clothVert * 3];
    const py = initialPositions[clothVert * 3 + 1];
    const pz = initialPositions[clothVert * 3 + 2];

    let bestTri = 0;
    let bestDistSq = Infinity;
    let bestBary: [number, number, number] = [1 / 3, 1 / 3, 1 / 3];
    for (let t = 0; t < tTriCount; t++) {
      const i0 = tTris[t * 3] * 3;
      const i1 = tTris[t * 3 + 1] * 3;
      const i2 = tTris[t * 3 + 2] * 3;
      const res = closestPointOnTriangleBary(
        px, py, pz,
        tPos[i0], tPos[i0 + 1], tPos[i0 + 2],
        tPos[i1], tPos[i1 + 1], tPos[i1 + 2],
        tPos[i2], tPos[i2 + 1], tPos[i2 + 2],
      );
      if (res.distSq < bestDistSq) {
        bestDistSq = res.distSq;
        bestTri = t;
        bestBary = [res.u, res.v, res.w];
      }
    }

    attachments.push({
      clothVertexIndex: clothVert,
      triangleIndex: bestTri,
      barycentric: bestBary,
      localOffset: [0, 0, 0.0045],
    });
  }

  // Front-right waist grab target (visible right in the hero 3/4 view at theta ~ +38 deg)
  const demoRow = Math.round((N_ROWS - 1) * 0.50);
  const demoBin = Math.round(N_RING * 0.11) % N_RING;
  const demoGrabVertex = demoRow * N_RING + demoBin;

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(initialPositions), 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(triangles), 1));
  geo.computeVertexNormals();

  const mat = createRibbedKnitMaterial(style);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = style === 'bodice' ? 'FittedBodice' : 'WaistCorset';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  scene.add(mesh);

  return {
    style,
    restPositions,
    initialPositions,
    triangles,
    attachments,
    neighbors,
    demoGrabVertex,
    mesh,
    setSheer(enabled: boolean) {
      mat.transparent = enabled;
      mat.opacity = enabled ? 0.34 : 1.0;
      mat.depthWrite = !enabled;
      mat.needsUpdate = true;
    },
    dispose() {
      mesh.removeFromParent();
      geo.dispose();
      mat.map?.dispose();
      mat.normalMap?.dispose();
      mat.dispose();
    },
  };
}
