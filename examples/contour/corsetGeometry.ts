/**
 * Procedural cinched couture obi-corset belt + flowing asymmetrical silk sash tails
 * fitted directly to the dancer's live deformable torso surface.
 *
 * - `restPositions` are radially pre-cinched (default 87% of undeformed waist radius) so
 *   NeDO's stretching elasticity genuinely cinches inward and indents the yielding character skin.
 * - `initialPositions` sit cleanly at +6 mm clearance outside the torso so step 0 starts
 *   100% penetration-free.
 * - Computes exact `SurfaceAttachmentSpec` entries (triangle index + barycentric coordinates on
 *   the deformable torso) along the belt's back/side waist seams so the corset tracks all dance
 *   choreographies organically with the deforming skin surface.
 */
import * as THREE from 'three/webgpu';
import type { DeformableTorsoRig } from './torsoExtractor.ts';

const TAU = Math.PI * 2;

export interface SurfaceAttachmentSpec {
  readonly clothVertexIndex: number;
  readonly triangleIndex: number;
  readonly barycentric: [number, number, number];
  readonly localOffset: [number, number, number];
}

export interface CoutureCorsetData {
  /** Pre-cinched rest positions passed to `world.addCloth({ positions })` (creates radial tension). */
  readonly restPositions: Float32Array;
  /** Penetration-free initial world positions (+6 mm clearance) passed to `belt.reset(...)`. */
  readonly initialPositions: Float32Array;
  /** Cloth triangle indices [T * 3]. */
  readonly triangles: Uint32Array;
  /** Surface attachment specs anchoring back/side belt vertices to the deformable torso. */
  readonly attachments: readonly SurfaceAttachmentSpec[];
  /** Render mesh bound directly to the `ClothBody`. */
  readonly mesh: THREE.Mesh;
  /** Switches corset between solid silk satin and translucent organza (for inspecting indent map underneath). */
  setTranslucent(enabled: boolean): void;
  dispose(): void;
}

function closestPointOnTriangleBary(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): { distSq: number; u: number; v: number; w: number; qx: number; qy: number; qz: number } {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    const dx = px - ax, dy = py - ay, dz = pz - az;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 1, v: 0, w: 0, qx: ax, qy: ay, qz: az };
  }

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    const dx = px - bx, dy = py - by, dz = pz - bz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 0, v: 1, w: 0, qx: bx, qy: by, qz: bz };
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const qx = ax + v * abx, qy = ay + v * aby, qz = az + v * abz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 1 - v, v, w: 0, qx, qy, qz };
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    const dx = px - cx, dy = py - cy, dz = pz - cz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 0, v: 0, w: 1, qx: cx, qy: cy, qz: cz };
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const qx = ax + w * acx, qy = ay + w * acy, qz = az + w * acz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 1 - w, v: 0, w, qx, qy, qz };
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    const qx = bx + w * (cx - bx), qy = by + w * (cy - by), qz = bz + w * (cz - bz);
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    return { distSq: dx * dx + dy * dy + dz * dz, u: 0, v: 1 - w, w, qx, qy, qz };
  }

  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  const u = 1 - v - w;
  const qx = ax + abx * v + acx * w;
  const qy = ay + aby * v + acy * w;
  const qz = az + abz * v + acz * w;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  return { distSq: dx * dx + dy * dy + dz * dz, u, v, w, qx, qy, qz };
}

function createCorsetSilkMaterial(): THREE.MeshPhysicalNodeMaterial {
  // Procedural micro-twill weave normal texture (pure JS Canvas, zero external assets)
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const diag = Math.sin(((x + y * 2) / size) * TAU * 16) * 0.5;
      const rib = Math.sin((y / size) * TAU * 32) * 0.35;
      const dx = diag * 0.28;
      const dy = (diag + rib) * 0.28;
      const inv = 1 / Math.hypot(dx, dy, 1);
      const o = (y * size + x) * 4;
      img.data[o] = Math.round((-dx * inv * 0.5 + 0.5) * 255);
      img.data[o + 1] = Math.round((-dy * inv * 0.5 + 0.5) * 255);
      img.data[o + 2] = Math.round((inv * 0.5 + 0.5) * 255);
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const normalMap = new THREE.CanvasTexture(canvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(8, 2);
  normalMap.anisotropy = 8;
  normalMap.colorSpace = THREE.NoColorSpace;

  return new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x6e1d28), // Deep couture burgundy-crimson silk satin
    metalness: 0.04,
    roughness: 0.36,
    sheen: 0.85,
    sheenRoughness: 0.38,
    sheenColor: new THREE.Color(0xe88a78),
    clearcoat: 0.14,
    clearcoatRoughness: 0.42,
    normalMap,
    normalScale: new THREE.Vector2(0.32, 0.32),
    side: THREE.DoubleSide,
  });
}

export function createCoutureCorset(torso: DeformableTorsoRig, scene: THREE.Scene): CoutureCorsetData {
  const tPos = torso.initialPositions;
  const tTris = torso.triangles;
  const tVertCount = tPos.length / 3;
  const tTriCount = tTris.length / 3;

  // Measure vertical bounds of the extracted deformable torso in world space
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < tVertCount; i++) {
    const y = tPos[i * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const spanY = maxY - minY;
  // Sleek 9.5 cm sculpted obi-corset belt centered cleanly in the natural waist (~36%..62% of torso patch)
  // so both the indented ribcage crease above and hip swell below read clearly.
  const beltYLo = minY + spanY * 0.36;
  const beltYHi = minY + spanY * 0.62;

  const N_RING = 48;
  const N_ROWS = 8;
  const CLEARANCE = 0.007; // 7 mm penetration-free initial clearance
  const CINCH_RATIO = 0.86; // 14% circumferential pre-tension in rest pose

  // Sample exact cross-sectional center and max outer radius on each horizontal slice of the torso
  const sliceCx = new Float32Array(N_ROWS);
  const sliceCz = new Float32Array(N_ROWS);
  const sliceRad = new Float32Array(N_ROWS * N_RING);

  for (let r = 0; r < N_ROWS; r++) {
    const fy = r / (N_ROWS - 1);
    const y = beltYLo + fy * (beltYHi - beltYLo);
    let sx = 0, sz = 0, cnt = 0;
    for (let i = 0; i < tVertCount; i++) {
      if (Math.abs(tPos[i * 3 + 1] - y) <= 0.018) {
        sx += tPos[i * 3];
        sz += tPos[i * 3 + 2];
        cnt++;
      }
    }
    const cx = cnt > 0 ? sx / cnt : 0;
    const cz = cnt > 0 ? sz / cnt : 0;
    sliceCx[r] = cx;
    sliceCz[r] = cz;

    const rawR = new Float32Array(N_RING);
    for (let i = 0; i < tVertCount; i++) {
      if (Math.abs(tPos[i * 3 + 1] - y) > 0.022) continue;
      const dx = tPos[i * 3] - cx;
      const dz = tPos[i * 3 + 2] - cz;
      const dist = Math.hypot(dx, dz);
      let ang = Math.atan2(dx, dz);
      if (ang < 0) ang += TAU;
      const bin = Math.floor((ang / TAU) * N_RING) % N_RING;
      if (dist > rawR[bin]) rawR[bin] = dist;
    }

    // Fill any empty angular bins and gently smooth circumferentially (3-tap circular filter)
    for (let k = 0; k < N_RING; k++) {
      if (rawR[k] <= 1e-4) {
        const prev = rawR[(k - 1 + N_RING) % N_RING];
        const next = rawR[(k + 1) % N_RING];
        rawR[k] = prev > 0 && next > 0 ? 0.5 * (prev + next) : Math.max(prev, next, 0.11);
      }
    }
    for (let pass = 0; pass < 2; pass++) {
      const tmp = new Float32Array(rawR);
      for (let k = 0; k < N_RING; k++) {
        const l = tmp[(k - 1 + N_RING) % N_RING];
        const c = tmp[k];
        const n = tmp[(k + 1) % N_RING];
        rawR[k] = Math.max(c, 0.25 * l + 0.5 * c + 0.25 * n);
      }
    }
    for (let k = 0; k < N_RING; k++) {
      sliceRad[r * N_RING + k] = rawR[k];
    }
  }

  // Build vertices:
  //   1. Closed cylindrical corset belt: N_ROWS * N_RING vertices
  //   2. Sculptural side-left trailing satin sash ribbon attached seamlessly to the lower-left belt edge
  const SASH_W_SEGS = 6; // 7 columns wide across the front-left hip
  const SASH_H_SEGS = 12; // 12 hanging rows draping down ~18 cm over the yielding hip
  const SASH_START_BIN = Math.round(N_RING * 0.07); // front-left hip accent (visible in hero 3/4 camera!)

  const beltVertCount = N_ROWS * N_RING;
  const sashVertCount = SASH_H_SEGS * (SASH_W_SEGS + 1);
  const totalVerts = beltVertCount + sashVertCount;

  const restPositions = new Float32Array(totalVerts * 3);
  const initialPositions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const tris: number[] = [];

  for (let r = 0; r < N_ROWS; r++) {
    const fy = r / (N_ROWS - 1);
    const y = beltYLo + fy * (beltYHi - beltYLo);
    const cx = sliceCx[r];
    const cz = sliceCz[r];
    // Slightly stronger cinch in the center of the corset, gentler taper at upper/lower edges
    // for authentic hourglass compression profile!
    const bell = Math.sin(fy * Math.PI);
    const rowCinch = 1.0 - (1.0 - CINCH_RATIO) * (0.65 + 0.35 * bell);
    for (let k = 0; k < N_RING; k++) {
      const idx = r * N_RING + k;
      const th = (k / N_RING) * TAU;
      const sx = Math.sin(th);
      const sz = Math.cos(th);
      const rad = sliceRad[r * N_RING + k];
      const initR = rad + CLEARANCE;
      const restR = rad * rowCinch;

      initialPositions[idx * 3 + 0] = cx + sx * initR;
      initialPositions[idx * 3 + 1] = y;
      initialPositions[idx * 3 + 2] = cz + sz * initR;

      restPositions[idx * 3 + 0] = cx + sx * restR;
      restPositions[idx * 3 + 1] = y;
      restPositions[idx * 3 + 2] = cz + sz * restR;

      uvs[idx * 2 + 0] = k / N_RING;
      uvs[idx * 2 + 1] = fy;
    }
  }

  // Belt quad triangulation (closed cylinder)
  for (let r = 0; r < N_ROWS - 1; r++) {
    for (let k = 0; k < N_RING; k++) {
      const kn = (k + 1) % N_RING;
      const a = r * N_RING + k;
      const b = r * N_RING + kn;
      const c = (r + 1) * N_RING + kn;
      const d = (r + 1) * N_RING + k;
      tris.push(a, b, c, a, c, d);
    }
  }

  // Trailing sash ribbon stitched directly onto row 0 (lower edge) of the belt on the front-left hip
  const SASH_LEN = 0.16;
  const sashCols = SASH_W_SEGS + 1;
  const sashIndex = (hr: number, wc: number): number => {
    if (hr === 0) {
      const bin = (SASH_START_BIN + wc) % N_RING;
      return bin; // shares vertex directly with belt row 0!
    }
    return beltVertCount + (hr - 1) * sashCols + wc;
  };

  const cx0 = sliceCx[0];
  const cz0 = sliceCz[0];
  for (let hr = 1; hr <= SASH_H_SEGS; hr++) {
    const vFrac = hr / SASH_H_SEGS;
    // Slight diagonal bias-cut hem + flare outward over the hip curve so initial sash never intersects hip
    for (let wc = 0; wc < sashCols; wc++) {
      const uFrac = wc / SASH_W_SEGS;
      const bin = (SASH_START_BIN + wc) % N_RING;
      const th = (bin / N_RING) * TAU;
      const sx = Math.sin(th);
      const sz = Math.cos(th);
      const baseR = sliceRad[bin] + CLEARANCE;
      const hipFlare = 0.036 * vFrac + 0.012 * vFrac * vFrac;
      const dropY = (SASH_LEN * (0.78 + 0.28 * uFrac)) * vFrac;

      const idx = sashIndex(hr, wc);
      const px = cx0 + sx * (baseR + hipFlare);
      const py = beltYLo - dropY;
      const pz = cz0 + sz * (baseR + hipFlare);

      initialPositions[idx * 3 + 0] = px;
      initialPositions[idx * 3 + 1] = py;
      initialPositions[idx * 3 + 2] = pz;

      // Sash tail itself is un-cinched (rest length == natural draped length)
      restPositions[idx * 3 + 0] = px;
      restPositions[idx * 3 + 1] = py;
      restPositions[idx * 3 + 2] = pz;

      uvs[idx * 2 + 0] = uFrac * 0.25;
      uvs[idx * 2 + 1] = -vFrac;
    }
  }

  for (let hr = 0; hr < SASH_H_SEGS; hr++) {
    for (let wc = 0; wc < SASH_W_SEGS; wc++) {
      const a = sashIndex(hr, wc);
      const b = sashIndex(hr, wc + 1);
      const c = sashIndex(hr + 1, wc + 1);
      const d = sashIndex(hr + 1, wc);
      tris.push(a, d, c, a, c, b);
    }
  }

  // Compute exact torso surface attachments along the middle seam of the corset belt
  // (8 evenly spaced anchors so the belt stays vertically seated on the waist during dances
  //  while remaining free to contract radially inward and deform the character's skin!)
  const attachments: SurfaceAttachmentSpec[] = [];
  const midRow = Math.floor(N_ROWS / 2);
  const numAnchors = 8;
  for (let a = 0; a < numAnchors; a++) {
    const bin = Math.round((a / numAnchors) * N_RING) % N_RING;
    const clothVert = midRow * N_RING + bin;
    const px = initialPositions[clothVert * 3 + 0];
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

    // Offset slightly outward (+3 mm along triangle normal) so the attachment stabilizes vertical
    // placement cleanly on the outer face of the deforming skin without pulling through it.
    attachments.push({
      clothVertexIndex: clothVert,
      triangleIndex: bestTri,
      barycentric: bestBary,
      localOffset: [0, 0, 0.003],
    });
  }

  const triangles = Uint32Array.from(tris);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(initialPositions), 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(triangles), 1));
  geo.computeVertexNormals();

  const mat = createCorsetSilkMaterial();
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'CoutureCorset';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  scene.add(mesh);

  return {
    restPositions,
    initialPositions,
    triangles,
    attachments,
    mesh,
    setTranslucent(enabled: boolean) {
      mat.transparent = enabled;
      mat.opacity = enabled ? 0.38 : 1.0;
      mat.depthWrite = !enabled;
      mat.needsUpdate = true;
    },
    dispose() {
      mesh.removeFromParent();
      geo.dispose();
      mat.normalMap?.dispose();
      mat.dispose();
    },
  };
}
