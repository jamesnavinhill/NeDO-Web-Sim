/**
 * Extracts a seamless, watertight deformable torso/waist/hips sub-mesh from `dancer-model.glb`:
 *   - Removes extracted triangles from the static `SkinnedMesh` index buffer (zero z-fighting).
 *   - Welds duplicate UV-seam vertices via `weldSurfaceMesh` for clean NeDO graph connectivity.
 *   - Computes a smooth 3-ring topological boundary stiffness ramp (`vertexStiffnessScale`) so
 *     the top chest and lower hip borders stitch seamlessly onto the adjacent skinned mannequin.
 *   - Evaluates exact world-space animated targets each frame with zero per-frame allocations.
 *   - Provides a TSL `MeshPhysicalNodeMaterial` with a live GPU mm Indentation Heatmap overlay.
 */
import * as THREE from 'three/webgpu';
import { attribute, color, float, length, mix, positionLocal, smoothstep, uniform } from 'three/tsl';
import { weldSurfaceMesh } from '../../src/index.ts';
import type { DancerRig } from '../dancer/dancer.ts';

export interface DeformableTorsoRig {
  /** Welded initial world-space vertex positions [V * 3]. */
  readonly initialPositions: Float32Array;
  /** Welded triangle indices [T * 3]. */
  readonly triangles: Uint32Array;
  /** Per-vertex stiffness multiplier (high on seam rings, 1.0 in yielding waist/midriff). */
  readonly vertexStiffnessScale: Float32Array;
  /** Render mesh bound directly to the `AnimatedBody` via `createThreeBodyBinding`. */
  readonly mesh: THREE.Mesh;
  /** Uniform controlling heatmap blend (0 = studio skin, 1 = mm indentation map). */
  readonly heatmapMixUniform: { value: number };
  /** Evaluates current animated world-space target positions into `out` and updates `aTargetPos`. */
  evaluateTargets(out: Float32Array): void;
  dispose(): void;
}

/**
 * Bind-pose normalized Y range on `dancer-model.glb` (height 0..1 -> scaled by 1.70 m).
 * [0.50, 0.72] spans the clean cylindrical pelvis/hip-to-lower-ribcage zone (~0.85 m to 1.22 m
 * above dais), completely clear of the underarm crease for a seamless, watertight mannequin join.
 */
const TORSO_BIND_Y_MIN = 0.50;
const TORSO_BIND_Y_MAX = 0.72;

export function extractDeformableTorso(dancer: DancerRig, scene: THREE.Scene): DeformableTorsoRig {
  const skinned = dancer.skinnedMesh;
  const geom = skinned.geometry;
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const idxAttr = geom.getIndex();
  const skinIdxAttr = geom.attributes.skinIndex as THREE.BufferAttribute;
  const skinWgtAttr = geom.attributes.skinWeight as THREE.BufferAttribute;

  if (!idxAttr) {
    throw new Error('Expected indexed geometry on dancer SkinnedMesh.');
  }

  // Sculptural graphite-stone studio mannequin material (matching Showcase 05 Dancer's tasteful
  // gallery-mannequin aesthetic, with strong tonal contrast against both crimson silk & amber heatmap).
  const skinBaseColor = new THREE.Color(0x6d727c);
  const skinSheenColor = new THREE.Color(0xc8d0dc);
  const staticSkinMat = new THREE.MeshPhysicalNodeMaterial({
    color: skinBaseColor,
    metalness: 0.06,
    roughness: 0.42,
    clearcoat: 0.12,
    clearcoatRoughness: 0.50,
    sheen: 0.22,
    sheenRoughness: 0.58,
    sheenColor: skinSheenColor,
    side: THREE.FrontSide,
  });
  const oldMat = skinned.material;
  skinned.material = staticSkinMat;
  if (oldMat && !Array.isArray(oldMat)) oldMat.dispose();

  // Identify arm bones so sleeves/forearms passing near the torso Y band are excluded cleanly.
  const armBones = new Set<number>();
  skinned.skeleton.bones.forEach((b, bi) => {
    const name = b.name.replace(/^mixamorig[:_]?/i, '');
    if (/^(Left|Right)(Arm|ForeArm|Hand)/.test(name)) {
      armBones.add(bi);
    }
  });

  const srcVertCount = posAttr.count;
  const inTorsoVert = new Uint8Array(srcVertCount);
  for (let i = 0; i < srcVertCount; i++) {
    const by = posAttr.getY(i);
    if (by < TORSO_BIND_Y_MIN || by > TORSO_BIND_Y_MAX) continue;
    let armW = 0;
    if (armBones.has(skinIdxAttr.getX(i))) armW += skinWgtAttr.getX(i);
    if (armBones.has(skinIdxAttr.getY(i))) armW += skinWgtAttr.getY(i);
    if (armBones.has(skinIdxAttr.getZ(i))) armW += skinWgtAttr.getZ(i);
    if (armBones.has(skinIdxAttr.getW(i))) armW += skinWgtAttr.getW(i);
    if (armW < 0.32) inTorsoVert[i] = 1;
  }

  const srcIdx = idxAttr.array;
  const triCount = srcIdx.length / 3;
  const candTri = new Uint8Array(triCount);
  const vertAdj: number[][] = Array.from({ length: srcVertCount }, () => []);

  for (let t = 0; t < triCount; t++) {
    const a = srcIdx[t * 3];
    const b = srcIdx[t * 3 + 1];
    const c = srcIdx[t * 3 + 2];
    if (inTorsoVert[a] && inTorsoVert[b] && inTorsoVert[c]) {
      candTri[t] = 1;
      vertAdj[a].push(t);
      vertAdj[b].push(t);
      vertAdj[c].push(t);
    }
  }

  // Keep only the single largest connected component of candidate triangles (eliminates stray bits).
  const triVisited = new Uint8Array(triCount);
  let bestComp: number[] = [];
  const queue: number[] = [];
  for (let t = 0; t < triCount; t++) {
    if (!candTri[t] || triVisited[t]) continue;
    const comp: number[] = [];
    triVisited[t] = 1;
    queue.length = 0;
    queue.push(t);
    for (let head = 0; head < queue.length; head++) {
      const cur = queue[head];
      comp.push(cur);
      const va = srcIdx[cur * 3];
      const vb = srcIdx[cur * 3 + 1];
      const vc = srcIdx[cur * 3 + 2];
      for (const v of [va, vb, vc]) {
        const list = vertAdj[v];
        for (let k = 0; k < list.length; k++) {
          const nb = list[k];
          if (!triVisited[nb]) {
            triVisited[nb] = 1;
            queue.push(nb);
          }
        }
      }
    }
    if (comp.length > bestComp.length) {
      bestComp = comp;
    }
  }

  const keepAsDeformable = new Uint8Array(triCount);
  for (let i = 0; i < bestComp.length; i++) keepAsDeformable[bestComp[i]] = 1;

  // Split index buffer: static mannequin renders everything EXCEPT the deformable torso patch.
  const staticTris: number[] = [];
  const rawTorsoVertMap = new Map<number, number>();
  const rawTorsoSrcIds: number[] = [];
  const rawTorsoTris: number[] = [];

  for (let t = 0; t < triCount; t++) {
    const a = srcIdx[t * 3];
    const b = srcIdx[t * 3 + 1];
    const c = srcIdx[t * 3 + 2];
    if (keepAsDeformable[t]) {
      for (const v of [a, b, c]) {
        let local = rawTorsoVertMap.get(v);
        if (local === undefined) {
          local = rawTorsoSrcIds.length;
          rawTorsoVertMap.set(v, local);
          rawTorsoSrcIds.push(v);
        }
        rawTorsoTris.push(local);
      }
    } else {
      staticTris.push(a, b, c);
    }
  }

  geom.setIndex(staticTris);

  // Evaluate initial posed world positions for raw torso vertices, then weld UV seams cleanly.
  dancer.root.updateMatrixWorld(true);
  skinned.skeleton.update();
  skinned.updateMatrixWorld(true);

  const rawPos = new Float32Array(rawTorsoSrcIds.length * 3);
  const tmpV = new THREE.Vector3();
  for (let i = 0; i < rawTorsoSrcIds.length; i++) {
    const si = rawTorsoSrcIds[i];
    tmpV.fromBufferAttribute(posAttr, si);
    skinned.applyBoneTransform(si, tmpV);
    tmpV.applyMatrix4(skinned.matrixWorld);
    rawPos[i * 3 + 0] = tmpV.x;
    rawPos[i * 3 + 1] = tmpV.y;
    rawPos[i * 3 + 2] = tmpV.z;
  }

  const welded = weldSurfaceMesh(rawPos, Uint32Array.from(rawTorsoTris), 1e-6);
  const numVerts = welded.simPositions.length / 3;

  // Enforce strict 2-manifold edge topology (drops any duplicate/sliver 3rd face on a GLB seam edge)
  const manifoldEdgeCnt = new Map<string, number>();
  const cleanTris: number[] = [];
  const rawTriN = welded.simTriangles.length / 3;
  for (let t = 0; t < rawTriN; t++) {
    const a = welded.simTriangles[t * 3];
    const b = welded.simTriangles[t * 3 + 1];
    const c = welded.simTriangles[t * 3 + 2];
    if (a === b || b === c || c === a) continue;
    const k0 = a < b ? `${a}:${b}` : `${b}:${a}`;
    const k1 = b < c ? `${b}:${c}` : `${c}:${b}`;
    const k2 = c < a ? `${c}:${a}` : `${a}:${c}`;
    if (
      (manifoldEdgeCnt.get(k0) ?? 0) >= 2 ||
      (manifoldEdgeCnt.get(k1) ?? 0) >= 2 ||
      (manifoldEdgeCnt.get(k2) ?? 0) >= 2
    ) {
      continue;
    }
    manifoldEdgeCnt.set(k0, (manifoldEdgeCnt.get(k0) ?? 0) + 1);
    manifoldEdgeCnt.set(k1, (manifoldEdgeCnt.get(k1) ?? 0) + 1);
    manifoldEdgeCnt.set(k2, (manifoldEdgeCnt.get(k2) ?? 0) + 1);
    cleanTris.push(a, b, c);
  }
  const triangles = Uint32Array.from(cleanTris);

  // Map each welded simulation vertex back to one representative source vertex index on the GLB
  const simToSrcVert = new Uint32Array(numVerts);
  simToSrcVert.fill(0xffffffff);
  for (let r = 0; r < rawTorsoSrcIds.length; r++) {
    const sv = welded.renderToSim[r];
    if (simToSrcVert[sv] === 0xffffffff) {
      simToSrcVert[sv] = rawTorsoSrcIds[r];
    }
  }

  // Detect open boundary rings topologically (edges incident to 1 triangle) and compute BFS distance
  // so seam borders have very high target stiffness (watertight junction with static mannequin).
  const edgeCount = new Map<string, number>();
  const adj: number[][] = Array.from({ length: numVerts }, () => []);
  const numTris = triangles.length / 3;
  for (let t = 0; t < numTris; t++) {
    const i0 = triangles[t * 3];
    const i1 = triangles[t * 3 + 1];
    const i2 = triangles[t * 3 + 2];
    const pairs: [number, number][] = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (const [u, v] of pairs) {
      const lo = u < v ? u : v;
      const hi = u < v ? v : u;
      const key = `${lo}:${hi}`;
      edgeCount.set(key, (edgeCount.get(key) ?? 0) + 1);
      adj[u].push(v);
      adj[v].push(u);
    }
  }

  const borderDist = new Int16Array(numVerts).fill(-1);
  const bfs: number[] = [];
  for (const [key, count] of edgeCount) {
    if (count === 1) {
      const sep = key.indexOf(':');
      const u = Number(key.slice(0, sep));
      const v = Number(key.slice(sep + 1));
      if (borderDist[u] < 0) {
        borderDist[u] = 0;
        bfs.push(u);
      }
      if (borderDist[v] < 0) {
        borderDist[v] = 0;
        bfs.push(v);
      }
    }
  }
  for (let head = 0; head < bfs.length; head++) {
    const u = bfs[head];
    const d = borderDist[u];
    if (d >= 4) continue;
    const nbs = adj[u];
    for (let k = 0; k < nbs.length; k++) {
      const v = nbs[k];
      if (borderDist[v] < 0) {
        borderDist[v] = d + 1;
        bfs.push(v);
      }
    }
  }

  // Smooth stiffness ramp: ring 0 (exact seam) = 120x, ring 1 = 28x, ring 2 = 8x, ring 3 = 2.5x, interior = 1.0x
  const vertexStiffnessScale = new Float32Array(numVerts);
  for (let i = 0; i < numVerts; i++) {
    const d = borderDist[i];
    if (d === 0) vertexStiffnessScale[i] = 120.0;
    else if (d === 1) vertexStiffnessScale[i] = 28.0;
    else if (d === 2) vertexStiffnessScale[i] = 8.0;
    else if (d === 3) vertexStiffnessScale[i] = 2.5;
    else vertexStiffnessScale[i] = 1.0;
  }

  // Build Three.js BufferGeometry for the live deformable torso mesh (world-space)
  const torsoGeo = new THREE.BufferGeometry();
  const torsoPosAttr = new THREE.BufferAttribute(new Float32Array(welded.simPositions), 3);
  const torsoNormAttr = new THREE.BufferAttribute(new Float32Array(numVerts * 3), 3);
  const targetPosArr = new Float32Array(welded.simPositions);
  const targetPosAttr = new THREE.BufferAttribute(targetPosArr, 3);
  targetPosAttr.setUsage(THREE.DynamicDrawUsage);

  torsoGeo.setAttribute('position', torsoPosAttr);
  torsoGeo.setAttribute('normal', torsoNormAttr);
  torsoGeo.setAttribute('aTargetPos', targetPosAttr);
  torsoGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(triangles), 1));
  torsoGeo.computeVertexNormals();

  // TSL Material: matches static graphite-stone mannequin seamlessly when uHeatmapMix = 0,
  // and visualizes real-time mm skin indentation (warm amber -> vermilion -> crimson) when > 0.
  const uHeatmapMix = uniform(0.0);
  const dispMeters = length(positionLocal.sub(attribute('aTargetPos', 'vec3')));
  const tLow = smoothstep(float(0.0008), float(0.0045), dispMeters);
  const tHigh = smoothstep(float(0.0045), float(0.0110), dispMeters);
  const baseCol = color(0x6d727c);
  const midCol = color(0xf4a84b);
  const highCol = color(0xe0323c);
  const heatCol = mix(mix(baseCol, midCol, tLow), highCol, tHigh);

  const torsoMat = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.06,
    roughness: 0.42,
    clearcoat: 0.12,
    clearcoatRoughness: 0.50,
    sheen: 0.22,
    sheenRoughness: 0.58,
    sheenColor: skinSheenColor,
    side: THREE.FrontSide,
  });
  torsoMat.colorNode = mix(baseCol, heatCol, uHeatmapMix);
  torsoMat.emissiveNode = heatCol.mul(tLow.mul(0.36)).mul(uHeatmapMix);

  const torsoMesh = new THREE.Mesh(torsoGeo, torsoMat);
  torsoMesh.name = 'DeformableTorso';
  torsoMesh.castShadow = true;
  torsoMesh.receiveShadow = true;
  torsoMesh.frustumCulled = false;
  scene.add(torsoMesh);

  const evalV = new THREE.Vector3();
  function evaluateTargets(out: Float32Array): void {
    dancer.root.updateMatrixWorld(true);
    skinned.skeleton.update();
    skinned.updateMatrixWorld(true);
    const mw = skinned.matrixWorld;
    for (let i = 0; i < numVerts; i++) {
      const si = simToSrcVert[i];
      evalV.fromBufferAttribute(posAttr, si);
      skinned.applyBoneTransform(si, evalV);
      evalV.applyMatrix4(mw);
      const o = i * 3;
      out[o] = evalV.x;
      out[o + 1] = evalV.y;
      out[o + 2] = evalV.z;
    }
    targetPosArr.set(out.subarray(0, numVerts * 3));
    targetPosAttr.needsUpdate = true;
  }

  return {
    initialPositions: new Float32Array(welded.simPositions),
    triangles,
    vertexStiffnessScale,
    mesh: torsoMesh,
    heatmapMixUniform: uHeatmapMix,
    evaluateTargets,
    dispose() {
      torsoMesh.removeFromParent();
      torsoGeo.dispose();
      torsoMat.dispose();
      staticSkinMat.dispose();
    },
  };
}
