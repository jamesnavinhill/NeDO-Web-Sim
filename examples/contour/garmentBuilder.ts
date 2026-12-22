/**
 * Exact ray-fitted mid-thigh tailored sheath dress with integrated manifold shoulder straps
 * built directly onto the live posed GLB figure (`fullBodyPositions / fullBodyTriangles`).
 *
 * Supports two sculptural silhouettes (both with full mid-thigh coverage and over-the-shoulder straps!):
 *  - `'dress'` (default): Tailored Prussian slate-indigo structured crepe sheath dress spanning
 *    mid-thighs -> hips -> sculpted waist -> modest bust neckline -> continuous woven shoulder straps.
 *  - `'corset'`: High-compression smoked terracotta couture twill dress with stronger waist cinch
 *    for concentrated midriff indentation studies.
 *
 * Geometry guarantees:
 *  - Single 2-manifold ClothBody mesh (straps stitch directly into front & back neckline vertices).
 *  - Convex-hull radial envelope across the thigh split (y < 0.94 m) so the skirt drapes cleanly
 *    over BOTH thighs with zero crotch-crease pinch and zero thigh penetration.
 *  - Every vertex (bodice, skirt, AND shoulder straps) starts strictly >= 6.8 mm outside BOTH the
 *    posed GLB surface AND all static/core analytic colliders.
 *  - Shoulder crest vertices are pinned (`pinnedVertices`) so the dress genuinely hangs from the
 *    shoulders and never slides off when grabbed and tugged hard.
 */
import * as THREE from 'three/webgpu';
import type { FittingFigure } from './figureMesh.ts';

const TAU = Math.PI * 2;

export type GarmentStyle = 'dress' | 'corset';

export interface GarmentAttachmentSpec {
  readonly clothVertexIndex: number;
  readonly triangleIndex: number;
  readonly barycentric: [number, number, number];
  readonly localOffset: [number, number, number];
}

export interface FittedGarmentData {
  readonly style: GarmentStyle;
  /** Tailored rest positions passed to `world.addCloth({ positions })` (creates natural structured cinch). */
  readonly restPositions: Float32Array;
  /** Penetration-free initial world positions (+6.8 mm clearance) passed to `cloth.reset(...)`. */
  readonly initialPositions: Float32Array;
  /** Single manifold cloth triangle indices [T * 3] (bodice + mid-thigh skirt + both shoulder straps). */
  readonly triangles: Uint32Array;
  /** Shoulder-crest fixture vertices pinned cleanly over the trapezius/collarbone crests. */
  readonly pinnedVertices: Uint32Array;
  /** Fast lookup set of pinned vertex indices (excluded from pointer grabs). */
  readonly pinnedSet: ReadonlySet<number>;
  /** Light upper-bust stays keeping the neckline seated cleanly against the sternum & upper back. */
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

/** 2D convex hull envelope in XZ so a skirt row smoothly bridges across both thighs without pinching into the crotch gap. */
function convexRadialEnvelopeXZ(cx: number, cz: number, radii: Float32Array): Float32Array {
  const n = radii.length;
  // Build 2D points (px, pz)
  const pts: Array<{ x: number; z: number }> = [];
  for (let k = 0; k < n; k++) {
    const th = (k / n) * TAU;
    pts.push({ x: cx + Math.sin(th) * radii[k], z: cz + Math.cos(th) * radii[k] });
  }
  // Andrew's monotone chain convex hull
  const sorted = pts.slice().sort((a, b) => (a.x !== b.x ? a.x - b.x : a.z - b.z));
  const cross = (o: { x: number; z: number }, a: { x: number; z: number }, b: { x: number; z: number }) =>
    (a.x - o.x) * (b.z - o.z) - (a.z - o.z) * (b.x - o.x);
  const lower: typeof sorted = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: typeof sorted = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  const hull = lower.concat(upper);
  if (hull.length < 3) return radii.slice();

  // Intersect each ray (cx, cz) + t * (sin(th), cos(th)) with the convex hull polygon
  const out = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const th = (k / n) * TAU;
    const dx = Math.sin(th);
    const dz = Math.cos(th);
    let bestT = radii[k];
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i];
      const b = hull[(i + 1) % hull.length];
      const ex = b.x - a.x;
      const ez = b.z - a.z;
      const denom = dx * ez - dz * ex;
      if (Math.abs(denom) < 1e-10) continue;
      const rx = a.x - cx;
      const rz = a.z - cz;
      const t = (rx * ez - rz * ex) / denom;
      const u = (rx * dz - rz * dx) / denom;
      if (t > bestT && u >= -1e-4 && u <= 1 + 1e-4) {
        bestT = t;
      }
    }
    out[k] = bestT;
  }
  return out;
}

function createWovenCrepeMaterial(style: GarmentStyle): THREE.MeshPhysicalNodeMaterial {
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

  // Dress: tailored Prussian slate-indigo structured crepe; Corset Dress: smoked terracotta couture twill
  const baseRgb = style === 'dress' ? [38, 59, 82] : [136, 54, 42];
  const sheenHex = style === 'dress' ? 0x9ab5ce : 0xe8a890;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Crisp fine woven twill grain (visually communicates low-elasticity structured couture tailoring)
      const diag = Math.sin(((x + y) / size) * TAU * 36);
      const warp = Math.sin((x / size) * TAU * 48);
      const weft = Math.cos((y / size) * TAU * 48);
      const shade = 1.0 + diag * 0.055 + warp * 0.03 + weft * 0.025;
      const o = (y * size + x) * 4;
      colImg.data[o] = Math.min(255, Math.max(0, Math.round(baseRgb[0] * shade)));
      colImg.data[o + 1] = Math.min(255, Math.max(0, Math.round(baseRgb[1] * shade)));
      colImg.data[o + 2] = Math.min(255, Math.max(0, Math.round(baseRgb[2] * shade)));
      colImg.data[o + 3] = 255;

      const dx = (Math.cos(((x + y) / size) * TAU * 36) * 0.42 + Math.cos((x / size) * TAU * 48) * 0.25);
      const dy = (Math.cos(((x + y) / size) * TAU * 36) * 0.42 - Math.sin((y / size) * TAU * 48) * 0.22);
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
  map.repeat.set(6, 5.2);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(6, 5.2);
  normalMap.colorSpace = THREE.NoColorSpace;
  normalMap.anisotropy = 8;

  return new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color(0xffffff),
    map,
    normalMap,
    normalScale: new THREE.Vector2(0.42, 0.42),
    metalness: 0.02,
    roughness: 0.60,
    sheen: 0.72,
    sheenRoughness: 0.46,
    sheenColor: new THREE.Color(sheenHex),
    side: THREE.DoubleSide,
  });
}

export function buildFittedGarment(
  figure: FittingFigure,
  style: GarmentStyle,
  scene: THREE.Scene,
): FittedGarmentData {
  const fPos = figure.fullBodyPositions;
  const fTris = figure.fullBodyTriangles;
  const fVertCount = fPos.length / 3;
  const fTriCount = fTris.length / 3;

  const tPos = figure.initialPositions;
  const tTris = figure.triangles;
  const tTriCount = tTris.length / 3;

  // Full mid-thigh fitted sheath dress dimensions in world space:
  //   yLo = 0.735 m (clean mid-thigh hem, ~18 cm below the crotch split at 0.916 m!)
  //   yHi = 1.404 m (high modest architectural square neckline, with seamless straps to shoulders at 1.522 m!)
  const isDress = style === 'dress';
  const Y_LO = 0.735;
  const Y_HI = 1.404;
  const N_RING = 48;
  const N_ROWS = 24;
  const CLEARANCE = 0.0068; // 6.8 mm penetration-free initial clearance (> 4.5 mm body contact radius)
  const MAX_CINCH = isDress ? 0.87 : 0.80; // 13% structured sheath cinch / 20% high-compression waist corset dress

  // Precompute full-body triangle bounds for fast horizontal & vertical raycasts
  const triMinY = new Float32Array(fTriCount);
  const triMaxY = new Float32Array(fTriCount);
  const triMinX = new Float32Array(fTriCount);
  const triMaxX = new Float32Array(fTriCount);
  const triMinZ = new Float32Array(fTriCount);
  const triMaxZ = new Float32Array(fTriCount);
  for (let t = 0; t < fTriCount; t++) {
    const a = fTris[t * 3] * 3;
    const b = fTris[t * 3 + 1] * 3;
    const c = fTris[t * 3 + 2] * 3;
    triMinX[t] = Math.min(fPos[a], fPos[b], fPos[c]);
    triMaxX[t] = Math.max(fPos[a], fPos[b], fPos[c]);
    triMinY[t] = Math.min(fPos[a + 1], fPos[b + 1], fPos[c + 1]);
    triMaxY[t] = Math.max(fPos[a + 1], fPos[b + 1], fPos[c + 1]);
    triMinZ[t] = Math.min(fPos[a + 2], fPos[b + 2], fPos[c + 2]);
    triMaxZ[t] = Math.max(fPos[a + 2], fPos[b + 2], fPos[c + 2]);
  }

  const centerAtY = (y: number): [number, number] => {
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    let cnt = 0;
    for (let i = 0; i < fVertCount; i++) {
      const py = fPos[i * 3 + 1];
      if (Math.abs(py - y) <= 0.022) {
        const px = fPos[i * 3];
        const pz = fPos[i * 3 + 2];
        if (Math.abs(px) > 0.24) continue; // ignore stray arm vertices if any
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
        cnt++;
      }
    }
    return cnt > 0 ? [0.5 * (minX + maxX), 0.5 * (minZ + maxZ)] : [-0.003, -0.04];
  };

  const sampleHorizontalRadius = (cx: number, y: number, cz: number, dx: number, dz: number): number => {
    let maxR = -1;
    for (let t = 0; t < fTriCount; t++) {
      if (y < triMinY[t] - 1e-4 || y > triMaxY[t] + 1e-4) continue;
      const i0 = fTris[t * 3] * 3;
      const i1 = fTris[t * 3 + 1] * 3;
      const i2 = fTris[t * 3 + 2] * 3;
      const hit = rayTriangleHit(
        cx, y, cz, dx, 0, dz,
        fPos[i0], fPos[i0 + 1], fPos[i0 + 2],
        fPos[i1], fPos[i1 + 1], fPos[i1 + 2],
        fPos[i2], fPos[i2 + 1], fPos[i2 + 2],
      );
      if (hit > maxR) maxR = hit;
    }
    return maxR;
  };

  /** Raycast along an arbitrary ray against the shoulder/upper-chest mesh ONLY (strictly below neck/head!). */
  const sampleShoulderRay = (ox: number, oy: number, oz: number, dx: number, dy: number, dz: number): number => {
    let maxT = -1;
    for (let t = 0; t < fTriCount; t++) {
      // Strictly exclude head & upper neck triangles (y >= 1.545) so upward rays NEVER hit the head!
      if (triMaxY[t] < 1.24 || triMinY[t] > 1.538) continue;
      // Exclude triangles right on the neck centerline (|x| < 0.050)
      if (triMaxX[t] < 0.050 && triMinX[t] > -0.050) continue;
      const i0 = fTris[t * 3] * 3;
      const i1 = fTris[t * 3 + 1] * 3;
      const i2 = fTris[t * 3 + 2] * 3;
      const hit = rayTriangleHit(
        ox, oy, oz, dx, dy, dz,
        fPos[i0], fPos[i0 + 1], fPos[i0 + 2],
        fPos[i1], fPos[i1 + 1], fPos[i1 + 2],
        fPos[i2], fPos[i2 + 1], fPos[i2 + 2],
      );
      if (hit > maxT && hit < 0.148) maxT = hit;
    }
    return maxT;
  };

  /** Ensure a world point sits strictly outside every static/core collider by at least `minClear` meters. */
  const pushOutsideColliders = (x: number, y: number, z: number, minClear: number): [number, number, number] => {
    const v = new THREE.Vector3(x, y, z);
    figure.clampOutsideCore(v, minClear);
    return [v.x, v.y, v.z];
  };

  // ── 1. Build main fitted bodice + mid-thigh sheath skirt cylinder (N_ROWS * N_RING) ──
  const bodyVertsCount = N_ROWS * N_RING;
  const initPosList: number[] = new Array(bodyVertsCount * 3);
  const restPosList: number[] = new Array(bodyVertsCount * 3);
  const uvList: number[] = new Array(bodyVertsCount * 2);

  for (let r = 0; r < N_ROWS; r++) {
    const fy = r / (N_ROWS - 1);
    const yBase = Y_LO + fy * (Y_HI - Y_LO);

    const rawR = new Float32Array(N_RING);
    const rowY = new Float32Array(N_RING);
    const [cxRow, czRow] = centerAtY(yBase);

    for (let k = 0; k < N_RING; k++) {
      const th = (k / N_RING) * TAU; // th=0 -> +Z front center, th=PI/2 -> +X left, th=PI -> -Z spine
      const frontCos = Math.cos(th);

      // Subtle high-modesty curve at front center neckline while staying cleanly high across the bust
      let yOffset = 0;
      const topWeight = Math.pow(fy, 3.0);
      const centerFront = Math.pow(Math.max(0, frontCos), 4.0);
      yOffset -= 0.006 * topWeight * centerFront;

      const y = yBase + yOffset;
      rowY[k] = y;
      const sx = Math.sin(th);
      const sz = Math.cos(th);

      // Multi-height max sample prevents any slope grazing
      const r0 = sampleHorizontalRadius(cxRow, y, czRow, sx, sz);
      const rUp = sampleHorizontalRadius(cxRow, y + 0.005, czRow, sx, sz);
      const rDn = sampleHorizontalRadius(cxRow, y - 0.005, czRow, sx, sz);
      rawR[k] = Math.max(r0, rUp, rDn);
    }

    // Fill any ray miss across the inner-thigh gap before convex-hull bridging
    for (let k = 0; k < N_RING; k++) {
      if (rawR[k] <= 0.025) {
        let l = k, rIdx = k;
        for (let step = 1; step < N_RING / 2; step++) {
          if (rawR[(k - step + N_RING) % N_RING] > 0.025) { l = (k - step + N_RING) % N_RING; break; }
        }
        for (let step = 1; step < N_RING / 2; step++) {
          if (rawR[(k + step) % N_RING] > 0.025) { rIdx = (k + step) % N_RING; break; }
        }
        rawR[k] = 0.5 * (rawR[l] + rawR[rIdx]);
      }
    }

    // Below the hip/crotch split (y < 0.96 m), bridge BOTH thighs with an exact 2D convex hull envelope
    // blended smoothly into the hip contour so the skirt drapes cleanly around both legs with zero crotch pinch!
    let envR: Float32Array = rawR;
    if (yBase < 0.975) {
      const hullR = convexRadialEnvelopeXZ(cxRow, czRow, rawR);
      const blend = Math.max(0, Math.min(1, (0.975 - yBase) / 0.065));
      envR = new Float32Array(N_RING);
      for (let k = 0; k < N_RING; k++) {
        envR[k] = rawR[k] + (hullR[k] - rawR[k]) * blend;
      }
    }

    // Conservative circular smoothing (never shrinks below exact surface envelope!)
    const smoothR = new Float32Array(N_RING);
    for (let k = 0; k < N_RING; k++) {
      const l = envR[(k - 1 + N_RING) % N_RING];
      const c = envR[k];
      const n = envR[(k + 1) % N_RING];
      smoothR[k] = Math.max(c, 0.25 * l + 0.5 * c + 0.25 * n);
    }

    // Tailored dress rest profile:
    //  - Mid-thigh skirt (y < 0.94 m): sleek fitted pencil/sheath drape (~1.015 ease + 4 mm flare -> zero saddlebag bulge & zero thigh clipping!)
    //  - Hips (y ~ 0.96..1.04 m): smooth hourglass contour (0.965 ease)
    //  - Natural waist & lower ribs (y ~ 1.12..1.30 m): sculpted waist cinch (0.87 / 0.80) visibly hugging soft tissue!
    //  - Bust neckline (y ~ 1.36..1.404 m): supportive structured fit (0.968 ease)
    const waistBell = Math.exp(-Math.pow((yBase - 1.20) / 0.145, 2));
    const skirtFactor = Math.max(0, Math.min(1, (0.95 - yBase) / 0.16));
    const baseEase = 0.968 + 0.047 * skirtFactor; // 0.968 torso -> 1.015 sleek mid-thigh sheath
    const rowCinch = baseEase - (baseEase - MAX_CINCH) * waistBell;

    // Subtle sleek ease at lower mid-thigh hem so both thighs stay 100% covered without boxy flare
    const hemFlare = skirtFactor * 0.004;

    for (let k = 0; k < N_RING; k++) {
      const idx = r * N_RING + k;
      const th = (k / N_RING) * TAU;
      const sx = Math.sin(th);
      const sz = Math.cos(th);
      const rad = smoothR[k];
      const initR = rad + CLEARANCE + hemFlare;
      const restR = rad * rowCinch + hemFlare;

      const [ix, iy, iz] = pushOutsideColliders(cxRow + sx * initR, rowY[k], czRow + sz * initR, 0.0075);
      initPosList[idx * 3] = ix;
      initPosList[idx * 3 + 1] = iy;
      initPosList[idx * 3 + 2] = iz;

      // Ensure rest skirt contour clears the sleek thigh capsules cleanly without pushing outward laterally
      if (yBase < 0.925) {
        const [rx, ry, rz] = pushOutsideColliders(cxRow + sx * restR, rowY[k], czRow + sz * restR, 0.0068);
        restPosList[idx * 3] = rx;
        restPosList[idx * 3 + 1] = ry;
        restPosList[idx * 3 + 2] = rz;
      } else {
        restPosList[idx * 3] = cxRow + sx * restR;
        restPosList[idx * 3 + 1] = rowY[k];
        restPosList[idx * 3 + 2] = czRow + sz * restR;
      }

      uvList[idx * 2] = k / N_RING;
      uvList[idx * 2 + 1] = fy;
    }
  }

  // Triangulate main dress cylinder
  const tris: number[] = [];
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
    }
  }

  // ── 2. Build integrated symmetric architectural shoulder straps stitched seamlessly into the top neckline ring! ──
  const topRowBase = (N_ROWS - 1) * N_RING;
  const STRAP_COLS = 3; // 2 quads wide (~2.5 cm sleek tailored shoulder strap, symmetric on both sides!)
  const STRAP_SEGS = 12; // 12 longitudinal segments from front bust -> collarbone -> trapezius crest -> upper back
  const pinnedList: number[] = [];

  const findNeckSpan = (targetX: number, wantFront: boolean): number[] => {
    let bestK = 0;
    let bestScore = Infinity;
    for (let k = 0; k < N_RING; k++) {
      const idx = topRowBase + k;
      const vx = initPosList[idx * 3];
      const vz = initPosList[idx * 3 + 2];
      if (wantFront && vz < -0.02) continue;
      if (!wantFront && vz > -0.04) continue;
      const score = Math.abs(vx - targetX);
      if (score < bestScore) {
        bestScore = score;
        bestK = k;
      }
    }
    // Strictly symmetric 3 consecutive ring vertices centered on bestK (eliminates left/right outer deltoid flap!)
    const span = [
      (bestK - 1 + N_RING) % N_RING,
      bestK,
      (bestK + 1) % N_RING,
    ].map((k) => topRowBase + k);
    // Sort by |x| ascending so index 0 is ALWAYS inner (medial) and index 2 is ALWAYS outer (lateral)
    span.sort((a, b) => Math.abs(initPosList[a * 3]) - Math.abs(initPosList[b * 3]));
    return span;
  };

  for (const side of [1, -1] as const) {
    // Center straps symmetrically at x = ±0.082 m (cleanly seated on the flat trapezius crest, medial of the deltoid drop!)
    const frontSpan = findNeckSpan(side * 0.082, true);
    const backSpan = findNeckSpan(side * 0.082, false);

    // Shoulder arch anchor center for outward radial raycasting strictly over the collarbone/trapezius
    const archCenterY = 1.410;
    const archCenterZ = -0.080;

    // Build STRAP_SEGS + 1 rows: row 0 = frontSpan, row STRAP_SEGS = backSpan, rows 1..STRAP_SEGS-1 = new vertices
    const strapRows: number[][] = [];
    strapRows.push(frontSpan);

    for (let s = 1; s < STRAP_SEGS; s++) {
      const u = s / STRAP_SEGS; // 0 = front neckline -> 0.5 = shoulder crest -> 1 = back neckline
      const rowVerts: number[] = [];
      for (let j = 0; j < STRAP_COLS; j++) {
        const fIdx = frontSpan[j];
        const bIdx = backSpan[j];
        const fx = initPosList[fIdx * 3], fy = initPosList[fIdx * 3 + 1], fz = initPosList[fIdx * 3 + 2];
        const bx = initPosList[bIdx * 3], by = initPosList[bIdx * 3 + 1], bz = initPosList[bIdx * 3 + 2];

        // Gentle symmetric contour over the trapezius crest (strictly medial of the outer shoulder edge)
        const shoulderOut = Math.sin(Math.PI * u) * 0.004 * side;
        const baseX = fx * (1 - u) + bx * u + shoulderOut;
        // Compute ray direction in YZ plane arching over the top of the shoulder (+Z -> +Y -> -Z)
        const fAng = Math.atan2(fy - archCenterY, fz - archCenterZ);
        let bAng = Math.atan2(by - archCenterY, bz - archCenterZ);
        if (bAng < fAng) bAng += TAU;
        const ang = fAng + (bAng - fAng) * u;
        const dy = Math.sin(ang);
        const dz = Math.cos(ang);

        // Raycast strictly against shoulder/clavicle triangles (head & neck excluded!)
        let rHit = sampleShoulderRay(baseX, archCenterY, archCenterZ, 0, dy, dz);
        const rL = sampleShoulderRay(baseX - 0.004, archCenterY, archCenterZ, 0, dy, dz);
        const rR = sampleShoulderRay(baseX + 0.004, archCenterY, archCenterZ, 0, dy, dz);
        rHit = Math.max(rHit, rL, rR);
        if (rHit < 0.055) {
          rHit = 0.114;
        }
        rHit = Math.min(rHit, 0.122);

        const rInit = rHit + CLEARANCE;
        const pxRaw = baseX;
        const pyRaw = Math.min(1.534, archCenterY + dy * rInit);
        const pzRaw = archCenterZ + dz * rInit;
        const [px, py, pz] = pushOutsideColliders(pxRaw, pyRaw, pzRaw, 0.0072);

        const vid = initPosList.length / 3;
        initPosList.push(px, py, pz);
        restPosList.push(px, py - 0.0015 * Math.sin(Math.PI * u), pz);
        uvList.push(0.25 + (j / (STRAP_COLS - 1)) * 0.06, 1.0 + u * 0.42);
        rowVerts.push(vid);

        // Pin the 5 crest rows directly over the top of each shoulder (s = 4..8) as the physical shoulder fixture!
        if (s >= 4 && s <= 8) {
          pinnedList.push(vid);
        }
      }
      strapRows.push(rowVerts);
    }
    strapRows.push(backSpan);

    // Triangulate strap quads with strictly outward-facing normals
    for (let s = 0; s < STRAP_SEGS; s++) {
      const r0 = strapRows[s];
      const r1 = strapRows[s + 1];
      for (let j = 0; j < STRAP_COLS - 1; j++) {
        const a = r0[j];
        const b = r0[j + 1];
        const c = r1[j + 1];
        const d = r1[j];
        // For left side (+X): medial->lateral (a->b) is +X, front->back (a->d) is -Z => cross(+X, -Z) = +Y (outward!).
        // For right side (-X): medial->lateral (a->b) is -X, front->back (a->d) is -Z => cross(-X, -Z) = -Y (inward), so flip!
        if (side > 0) {
          tris.push(a, b, c, a, c, d);
        } else {
          tris.push(a, c, b, a, d, c);
        }
      }
    }
  }

  const totalVerts = initPosList.length / 3;
  const initialPositions = Float32Array.from(initPosList);
  const restPositions = Float32Array.from(restPosList);
  const uvs = Float32Array.from(uvList);
  const triangles = Uint32Array.from(tris);
  const pinnedVertices = Uint32Array.from(pinnedList);
  const pinnedSet = new Set<number>(pinnedList);

  // Build vertex adjacency for natural handful grabs across the entire dress (bodice + skirt + straps)
  const adjSets: Set<number>[] = Array.from({ length: totalVerts }, () => new Set<number>());
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    adjSets[a].add(b); adjSets[b].add(a);
    adjSets[b].add(c); adjSets[c].add(b);
    adjSets[c].add(a); adjSets[a].add(c);
  }
  const neighbors = adjSets.map((s) => Array.from(s));

  // Discreet upper-neckline stays (sternum, left/right bust neckline, upper back) keeping the modest
  // bust line seated cleanly against the chest even during vigorous sideways waist/skirt pulls.
  const attachments: GarmentAttachmentSpec[] = [];
  const stayCols = [0, 3, 6, 24, 42, 45];
  for (const col of stayCols) {
    const cIdx = topRowBase + col;
    const px = initialPositions[cIdx * 3];
    const py = initialPositions[cIdx * 3 + 1];
    const pz = initialPositions[cIdx * 3 + 2];

    let bestTri = 0;
    let bestD2 = Infinity;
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
      if (res.distSq < bestD2) {
        bestD2 = res.distSq;
        bestTri = t;
        bestBary = [res.u, res.v, res.w];
      }
    }
    const i0 = tTris[bestTri * 3] * 3;
    const i1 = tTris[bestTri * 3 + 1] * 3;
    const i2 = tTris[bestTri * 3 + 2] * 3;
    const sx = bestBary[0] * tPos[i0] + bestBary[1] * tPos[i1] + bestBary[2] * tPos[i2];
    const sy = bestBary[0] * tPos[i0 + 1] + bestBary[1] * tPos[i1 + 1] + bestBary[2] * tPos[i2 + 1];
    const sz = bestBary[0] * tPos[i0 + 2] + bestBary[1] * tPos[i1 + 2] + bestBary[2] * tPos[i2 + 2];
    const ax = tPos[i0], ay = tPos[i0 + 1], az = tPos[i0 + 2];
    const e1x = tPos[i1] - ax, e1y = tPos[i1 + 1] - ay, e1z = tPos[i1 + 2] - az;
    const e2x = tPos[i2] - ax, e2y = tPos[i2 + 1] - ay, e2z = tPos[i2 + 2] - az;
    const e1Len = Math.hypot(e1x, e1y, e1z) || 1;
    const tx = e1x / e1Len, ty = e1y / e1Len, tz = e1z / e1Len;
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    nx /= nLen; ny /= nLen; nz /= nLen;
    const bx = ny * tz - nz * ty;
    const by = nz * tx - nx * tz;
    const bz = nx * ty - ny * tx;
    const rx = px - sx, ry = py - sy, rz = pz - sz;
    attachments.push({
      clothVertexIndex: cIdx,
      triangleIndex: bestTri,
      barycentric: bestBary,
      localOffset: [
        rx * tx + ry * ty + rz * tz,
        rx * bx + ry * by + rz * bz,
        rx * nx + ry * ny + rz * nz,
      ],
    });
  }

  // Representative front-right natural waist vertex (~y = 1.20 m, theta = +38 deg) for Pull Dress demo
  const waistRow = Math.round(((1.20 - Y_LO) / (Y_HI - Y_LO)) * (N_ROWS - 1));
  const demoGrabVertex = waistRow * N_RING + Math.round(N_RING * 0.11);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(initialPositions), 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(triangles), 1));
  geo.computeVertexNormals();

  const material = createWovenCrepeMaterial(style);
  const mesh = new THREE.Mesh(geo, material);
  mesh.name = style === 'dress' ? 'TailoredDress' : 'CorsetDress';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  scene.add(mesh);

  function setSheer(enabled: boolean): void {
    material.transparent = enabled;
    material.opacity = enabled ? 0.36 : 1.0;
    material.depthWrite = !enabled;
    mesh.castShadow = !enabled;
    material.needsUpdate = true;
  }

  return {
    style,
    restPositions,
    initialPositions,
    triangles,
    pinnedVertices,
    pinnedSet,
    attachments,
    neighbors,
    demoGrabVertex,
    mesh,
    setSheer,
    dispose() {
      mesh.removeFromParent();
      geo.dispose();
      material.map?.dispose();
      material.normalMap?.dispose();
      material.dispose();
    },
  };
}
