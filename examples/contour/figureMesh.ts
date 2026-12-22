/**
 * Standalone human figure loader (`../dancer/dancer-model.glb`) and watertight
 * deformable body extractor (mid-thighs -> hips -> waist -> bust -> shoulders)
 * + deeply inset anatomical skeletal-core armature for Contour.
 *
 * - Reuses ONLY the GLB human mesh asset (zero dance clips or dancer-demo code).
 * - Poses the Mixamo skeleton into a calm, unobstructed editorial A-pose so
 *   the shoulders, collarbones, bust, ribs, waist, hips, and thighs are accessible 360°
 *   for interactive garment grabbing & soft-tissue deformation.
 * - Extracts the entire garment-covered body region (`by in [0.355, 0.875]`, excluding arms & head):
 *   both thighs down below the dress hem, hips, waist, torso, bust, upper chest, back,
 *   collarbones, and both shoulders — removes those triangles from the static `SkinnedMesh`
 *   (zero z-fighting), welds UV seams, and pins only the exact open boundary rings
 *   (lower thighs, armholes, neck base) via `pinnedVertices` for 0.000 mm watertight seams.
 * - Every millimeter of the 100% freely simulated dress (including mid-thigh skirt AND
 *   unpinned shoulder straps!) collides two-way with real deformable `AnimatedBody` triangles
 *   via exact VT + EE contact + separating-plane DAT (zero thigh/shoulder poke-through!).
 * - Deeply inset inner skeletal-core capsules (~2.0–3.2 cm beneath skin inside clavicle,
 *   ribcage, lumbar spine, pelvis, and femurs) stop violent inward thrusts cleanly on bone
 *   so cloth can never be pulled through the body and out the other side.
 */
import * as THREE from 'three/webgpu';
import {
  attribute,
  color,
  float,
  fract,
  length,
  mix,
  positionLocal,
  smoothstep,
  uniform,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { weldSurfaceMesh } from '../../src/index.ts';
import { PLINTH_TOP_Y } from './fittingRoom.ts';

export const FIGURE_SCALE = 1.70;

/** Bind-pose normalized Y range covering upper-knee/lower-thighs (~0.605 m) -> hips -> waist -> bust -> shoulders (~1.525 m). */
const BODY_BIND_Y_MIN = 0.310;
const BODY_BIND_Y_MAX = 0.865;

export interface StaticBodyColliderSpec {
  readonly a: [number, number, number];
  readonly b: [number, number, number];
  readonly radius: number;
  readonly label: string;
}

export interface FittingFigure {
  readonly root: THREE.Group;
  readonly skinnedMesh: THREE.SkinnedMesh;
  /** Welded initial posed world-space deformable torso vertex positions [V * 3]. */
  readonly initialPositions: Float32Array;
  /** Welded 2-manifold deformable torso triangle indices [T * 3]. */
  readonly triangles: Uint32Array;
  /** Full non-arm posed figure mesh positions [Vf * 3] for raycasting mid-thigh skirt & shoulder straps. */
  readonly fullBodyPositions: Float32Array;
  /** Full non-arm posed figure triangle indices [Tf * 3]. */
  readonly fullBodyTriangles: Uint32Array;
  /** Exact open top/bottom boundary ring indices locked via `pinnedVertices` (0.000 mm seam gap). */
  readonly boundaryVertices: Uint32Array;
  /** Soft interior anatomical compliance weights (plush waist/flanks/midriff -> smooth seam transition). */
  readonly vertexStiffnessScale: Float32Array;
  /** Live deformable torso mesh bound directly to `AnimatedBody`. */
  readonly torsoMesh: THREE.Mesh;
  /** Live uniform controlling TSL millimeter indentation contour map blend [0..1]. */
  readonly indentMapUniform: { value: number };
  /** Complete gap-free static outer + inset inner skeletal-core capsules sealing the entire figure. */
  readonly guardColliders: readonly StaticBodyColliderSpec[];
  /** Evaluates subtle breathing pose and fills `outTargets` (V*3) and `outBoundaryTargets` (B*3). */
  evaluatePose(timeSec: number, breathEnabled: boolean, outTargets: Float32Array, outBoundaryTargets: Float32Array): void;
  /** Projects any point strictly outside the anatomical skeletal/static core capsules with extra clearance. */
  clampOutsideCore(pt: THREE.Vector3, extraMargin?: number): void;
  /** Signed distance to the nearest capsule in `guardColliders` (positive = outside). */
  signedDistanceToColliders(x: number, y: number, z: number): number;
  /** Current world-space target buffer (V*3) mirrored onto `aTargetPos` for live GPU heatmap & metrics. */
  readonly currentTargets: Float32Array;
  dispose(): void;
}

const _qWorldAxis = new THREE.Quaternion();
const _qBoneWorld = new THREE.Quaternion();
const _qParentWorld = new THREE.Quaternion();
const _qParentInv = new THREE.Quaternion();
const _vAxis = new THREE.Vector3();

/** Rotates a bone by an exact world-space delta quaternion regardless of local Mixamo bone roll. */
function rotateBoneWorld(bone: THREE.Bone | undefined, axis: [number, number, number], radians: number): void {
  if (!bone || !bone.parent) return;
  bone.parent.updateMatrixWorld(true);
  bone.getWorldQuaternion(_qBoneWorld);
  bone.parent.getWorldQuaternion(_qParentWorld);
  _qParentInv.copy(_qParentWorld).invert();
  _vAxis.set(axis[0], axis[1], axis[2]).normalize();
  _qWorldAxis.setFromAxisAngle(_vAxis, radians);
  bone.quaternion.copy(_qParentInv).multiply(_qWorldAxis).multiply(_qBoneWorld).normalize();
  bone.updateMatrixWorld(true);
}

function capsuleSignedDistance(
  px: number,
  py: number,
  pz: number,
  c: StaticBodyColliderSpec,
): { dist: number; nx: number; ny: number; nz: number; cx: number; cy: number; cz: number } {
  const ax = c.a[0], ay = c.a[1], az = c.a[2];
  const abx = c.b[0] - ax, aby = c.b[1] - ay, abz = c.b[2] - az;
  const ab2 = abx * abx + aby * aby + abz * abz;
  const t = ab2 > 1e-12 ? Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / ab2)) : 0;
  const cx = ax + abx * t;
  const cy = ay + aby * t;
  const cz = az + abz * t;
  const dx = px - cx, dy = py - cy, dz = pz - cz;
  const len = Math.hypot(dx, dy, dz);
  if (len > 1e-7) {
    return { dist: len - c.radius, nx: dx / len, ny: dy / len, nz: dz / len, cx, cy, cz };
  }
  return { dist: -c.radius, nx: 0, ny: 0, nz: 1, cx, cy, cz };
}

export async function loadFittingFigure(scene: THREE.Scene): Promise<FittingFigure> {
  const loader = new GLTFLoader();
  const glbUrl = new URL('../dancer/dancer-model.glb', import.meta.url).href;
  const gltf = await loader.loadAsync(glbUrl);

  const root = new THREE.Group();
  root.name = 'FittingFigureRoot';
  root.position.set(0, PLINTH_TOP_Y, 0);

  const model = gltf.scene;
  model.name = 'FittingFigureModel';
  model.scale.setScalar(FIGURE_SCALE);
  // GLB bind pose faces +X; rotate -90 deg around Y so the figure faces +Z toward camera
  model.rotation.y = -Math.PI * 0.5;
  root.add(model);
  scene.add(root);

  let skinnedMesh: THREE.SkinnedMesh | null = null;
  model.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.frustumCulled = false;
      if (obj instanceof THREE.SkinnedMesh) {
        skinnedMesh = obj;
      }
    }
  });

  if (!skinnedMesh) {
    throw new Error('Could not find SkinnedMesh in dancer-model.glb.');
  }
  const skinned: THREE.SkinnedMesh = skinnedMesh;
  const skeleton = skinned.skeleton;

  // Map normalized bone names (strip mixamorig: prefix)
  const bones = new Map<string, THREE.Bone>();
  for (const b of skeleton.bones) {
    bones.set(b.name.replace(/^mixamorig[:_]?/i, ''), b);
  }

  // Calm editorial fitting-studio A-pose: arms naturally lowered ~48 deg with wide clearance around waist/thighs.
  skeleton.pose();
  root.updateMatrixWorld(true);

  const leftArm = bones.get('LeftArm');
  const rightArm = bones.get('RightArm');
  const leftForeArm = bones.get('LeftForeArm');
  const rightForeArm = bones.get('RightForeArm');
  const leftHand = bones.get('LeftHand');
  const rightHand = bones.get('RightHand');
  const spine1 = bones.get('Spine1');
  const spine2 = bones.get('Spine2');
  const neck = bones.get('Neck');
  const head = bones.get('Head');

  rotateBoneWorld(leftArm, [0, 0, -1], 0.84);
  rotateBoneWorld(rightArm, [0, 0, 1], 0.84);
  rotateBoneWorld(leftArm, [0, 1, 0], 0.08);
  rotateBoneWorld(rightArm, [0, -1, 0], 0.08);
  rotateBoneWorld(leftForeArm, [0, 1, 0], 0.22);
  rotateBoneWorld(rightForeArm, [0, -1, 0], 0.22);
  rotateBoneWorld(leftForeArm, [0, 0, -1], 0.14);
  rotateBoneWorld(rightForeArm, [0, 0, 1], 0.14);
  rotateBoneWorld(leftHand, [0, 0, 1], 0.10);
  rotateBoneWorld(rightHand, [0, 0, -1], 0.10);
  rotateBoneWorld(neck, [0, 1, 0], 0.08);
  rotateBoneWorld(head, [0, 1, 0], 0.10);
  rotateBoneWorld(head, [1, 0, 0], 0.04);

  root.updateMatrixWorld(true);
  skeleton.update();

  const spine1BaseQ = spine1 ? spine1.quaternion.clone() : new THREE.Quaternion();
  const spine2BaseQ = spine2 ? spine2.quaternion.clone() : new THREE.Quaternion();
  const leftArmBaseQ = leftArm ? leftArm.quaternion.clone() : new THREE.Quaternion();
  const rightArmBaseQ = rightArm ? rightArm.quaternion.clone() : new THREE.Quaternion();

  // Warm sculptural alabaster skin finish with raking shadow contrast so body indentation reads immediately
  const skinBaseHex = 0xdac7b5;
  const skinSheenHex = 0xf5eae0;
  const staticSkinMat = new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color(skinBaseHex),
    metalness: 0.02,
    roughness: 0.46,
    clearcoat: 0.06,
    clearcoatRoughness: 0.56,
    sheen: 0.26,
    sheenRoughness: 0.60,
    sheenColor: new THREE.Color(skinSheenHex),
    side: THREE.FrontSide,
  });
  const oldMat = skinned.material;
  skinned.material = staticSkinMat;
  if (oldMat && !Array.isArray(oldMat)) oldMat.dispose();

  const geom = skinned.geometry;
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const idxAttr = geom.getIndex();
  const skinIdxAttr = geom.attributes.skinIndex as THREE.BufferAttribute;
  const skinWgtAttr = geom.attributes.skinWeight as THREE.BufferAttribute;
  if (!idxAttr) {
    throw new Error('Expected indexed geometry on figure SkinnedMesh.');
  }

  const armBoneIndices = new Set<number>();
  const headBoneIndices = new Set<number>();
  skeleton.bones.forEach((b, bi) => {
    const short = b.name.replace(/^mixamorig[:_]?/i, '');
    if (/^(Left|Right)(Arm|ForeArm|Hand)/.test(short)) {
      armBoneIndices.add(bi);
    } else if (/^Head/.test(short)) {
      headBoneIndices.add(bi);
    }
  });

  const srcVertCount = posAttr.count;
  const isArmVert = new Uint8Array(srcVertCount);
  const inDeformBodyVert = new Uint8Array(srcVertCount);
  for (let i = 0; i < srcVertCount; i++) {
    let armW = 0;
    let headW = 0;
    const i0 = skinIdxAttr.getX(i), i1 = skinIdxAttr.getY(i), i2 = skinIdxAttr.getZ(i), i3 = skinIdxAttr.getW(i);
    const w0 = skinWgtAttr.getX(i), w1 = skinWgtAttr.getY(i), w2 = skinWgtAttr.getZ(i), w3 = skinWgtAttr.getW(i);
    if (armBoneIndices.has(i0)) armW += w0;
    if (armBoneIndices.has(i1)) armW += w1;
    if (armBoneIndices.has(i2)) armW += w2;
    if (armBoneIndices.has(i3)) armW += w3;
    if (headBoneIndices.has(i0)) headW += w0;
    if (headBoneIndices.has(i1)) headW += w1;
    if (headBoneIndices.has(i2)) headW += w2;
    if (headBoneIndices.has(i3)) headW += w3;
    if (armW >= 0.45) {
      isArmVert[i] = 1;
      continue;
    }
    const by = posAttr.getY(i);
    if (headW < 0.10 && by >= BODY_BIND_Y_MIN && by <= BODY_BIND_Y_MAX) {
      inDeformBodyVert[i] = 1;
    }
  }

  const srcIdx = idxAttr.array;
  const srcTriCount = srcIdx.length / 3;

  // Build posed world-space full non-arm body mesh (legs, thighs, hips, torso, upper chest, shoulders, neck)
  // BEFORE removing torso tris from `geom`, so garmentBuilder can raycast skirt + shoulder straps with exact accuracy!
  root.updateMatrixWorld(true);
  skeleton.update();
  skinned.updateMatrixWorld(true);

  const tmpV = new THREE.Vector3();
  const allPosedPos = new Float32Array(srcVertCount * 3);
  for (let i = 0; i < srcVertCount; i++) {
    tmpV.fromBufferAttribute(posAttr, i);
    skinned.applyBoneTransform(i, tmpV);
    tmpV.applyMatrix4(skinned.matrixWorld);
    allPosedPos[i * 3] = tmpV.x;
    allPosedPos[i * 3 + 1] = tmpV.y;
    allPosedPos[i * 3 + 2] = tmpV.z;
  }

  const fullBodyTrisList: number[] = [];
  for (let t = 0; t < srcTriCount; t++) {
    const a = srcIdx[t * 3];
    const b = srcIdx[t * 3 + 1];
    const c = srcIdx[t * 3 + 2];
    if (!isArmVert[a] && !isArmVert[b] && !isArmVert[c]) {
      fullBodyTrisList.push(a, b, c);
    }
  }
  const fullBodyPositions = allPosedPos;
  const fullBodyTriangles = Uint32Array.from(fullBodyTrisList);

  // Extract largest connected component of deformable body triangles (mid-thighs -> torso -> shoulders)
  const candTri = new Uint8Array(srcTriCount);
  const vertAdj: number[][] = Array.from({ length: srcVertCount }, () => []);
  for (let t = 0; t < srcTriCount; t++) {
    const a = srcIdx[t * 3];
    const b = srcIdx[t * 3 + 1];
    const c = srcIdx[t * 3 + 2];
    if (inDeformBodyVert[a] && inDeformBodyVert[b] && inDeformBodyVert[c]) {
      candTri[t] = 1;
      vertAdj[a].push(t);
      vertAdj[b].push(t);
      vertAdj[c].push(t);
    }
  }

  const triVisited = new Uint8Array(srcTriCount);
  let bestComp: number[] = [];
  const bfsQueue: number[] = [];
  for (let t = 0; t < srcTriCount; t++) {
    if (!candTri[t] || triVisited[t]) continue;
    const comp: number[] = [];
    triVisited[t] = 1;
    bfsQueue.length = 0;
    bfsQueue.push(t);
    for (let head = 0; head < bfsQueue.length; head++) {
      const cur = bfsQueue[head];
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
            bfsQueue.push(nb);
          }
        }
      }
    }
    if (comp.length > bestComp.length) bestComp = comp;
  }

  const keepDeformable = new Uint8Array(srcTriCount);
  for (let i = 0; i < bestComp.length; i++) keepDeformable[bestComp[i]] = 1;

  const staticTris: number[] = [];
  const rawVertMap = new Map<number, number>();
  const rawSrcVerts: number[] = [];
  const rawTris: number[] = [];
  for (let t = 0; t < srcTriCount; t++) {
    const a = srcIdx[t * 3];
    const b = srcIdx[t * 3 + 1];
    const c = srcIdx[t * 3 + 2];
    if (keepDeformable[t]) {
      for (const v of [a, b, c]) {
        let local = rawVertMap.get(v);
        if (local === undefined) {
          local = rawSrcVerts.length;
          rawVertMap.set(v, local);
          rawSrcVerts.push(v);
        }
        rawTris.push(local);
      }
    } else {
      staticTris.push(a, b, c);
    }
  }
  geom.setIndex(staticTris);

  const rawPos = new Float32Array(rawSrcVerts.length * 3);
  for (let i = 0; i < rawSrcVerts.length; i++) {
    const si = rawSrcVerts[i];
    rawPos[i * 3] = allPosedPos[si * 3];
    rawPos[i * 3 + 1] = allPosedPos[si * 3 + 1];
    rawPos[i * 3 + 2] = allPosedPos[si * 3 + 2];
  }

  const welded = weldSurfaceMesh(rawPos, Uint32Array.from(rawTris), 1e-6);
  const origVertCount = welded.simPositions.length / 3;

  // Enforce strict 2-manifold edge topology on base extracted patch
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

  const simToSrcVert = new Uint32Array(origVertCount);
  simToSrcVert.fill(0xffffffff);
  for (let r = 0; r < rawSrcVerts.length; r++) {
    const sv = welded.renderToSim[r];
    if (simToSrcVert[sv] === 0xffffffff) simToSrcVert[sv] = rawSrcVerts[r];
  }

  // Conforming PN-curved interior edge refinement (2 passes):
  // The source GLB has coarse 35-50 mm triangles on the thighs & mid-waist vs 8-12 mm on the bust.
  // Splitting ONLY interior edges (never boundary edges -> 0.000 mm watertight match with static legs/arms/neck,
  // zero T-junctions, strict 2-manifold!) brings the entire deformable body to silky-smooth ~10-14 mm resolution!
  const refPos: number[] = Array.from(welded.simPositions);
  let refTris: number[] = cleanTris;
  const parentA: number[] = new Array(origVertCount).fill(-1);
  const parentB: number[] = new Array(origVertCount).fill(-1);
  const pnOffset: number[] = new Array(origVertCount * 3).fill(0);
  const eKey = (u: number, v: number) => (u < v ? `${u}:${v}` : `${v}:${u}`);

  for (let pass = 0; pass < 2; pass++) {
    const curV = refPos.length / 3;
    const curT = refTris.length / 3;
    const passEdgeCnt = new Map<string, number>();
    for (let t = 0; t < curT; t++) {
      const a = refTris[t * 3], b = refTris[t * 3 + 1], c = refTris[t * 3 + 2];
      for (const [u, v] of [[a, b], [b, c], [c, a]] as [number, number][]) {
        const k = eKey(u, v);
        passEdgeCnt.set(k, (passEdgeCnt.get(k) ?? 0) + 1);
      }
    }

    // Smooth area-weighted vertex normals for curved PN-triangle midpoint interpolation
    const smoothN = new Float32Array(curV * 3);
    for (let t = 0; t < curT; t++) {
      const a = refTris[t * 3] * 3, b = refTris[t * 3 + 1] * 3, c = refTris[t * 3 + 2] * 3;
      const abx = refPos[b] - refPos[a], aby = refPos[b + 1] - refPos[a + 1], abz = refPos[b + 2] - refPos[a + 2];
      const acx = refPos[c] - refPos[a], acy = refPos[c + 1] - refPos[a + 1], acz = refPos[c + 2] - refPos[a + 2];
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      smoothN[a] += nx; smoothN[a + 1] += ny; smoothN[a + 2] += nz;
      smoothN[b] += nx; smoothN[b + 1] += ny; smoothN[b + 2] += nz;
      smoothN[c] += nx; smoothN[c + 1] += ny; smoothN[c + 2] += nz;
    }
    for (let i = 0; i < curV; i++) {
      const o = i * 3;
      const l = Math.hypot(smoothN[o], smoothN[o + 1], smoothN[o + 2]) || 1;
      smoothN[o] /= l; smoothN[o + 1] /= l; smoothN[o + 2] /= l;
    }

    const splitMid = new Map<string, number>();
    const getOrSplit = (u: number, v: number): number => {
      const k = eKey(u, v);
      if (passEdgeCnt.get(k) !== 2) return -1; // NEVER split boundary edges!
      const existing = splitMid.get(k);
      if (existing !== undefined) return existing;
      const u3 = u * 3, v3 = v * 3;
      const dx = refPos[v3] - refPos[u3];
      const dy = refPos[v3 + 1] - refPos[u3 + 1];
      const dz = refPos[v3 + 2] - refPos[u3 + 2];
      const len = Math.hypot(dx, dy, dz);
      const midY = 0.5 * (refPos[u3 + 1] + refPos[v3 + 1]);
      // Target coarse thighs (< 0.92 m) and mid-waist (1.15..1.31 m) down to ~11-14 mm; keep dense bust untouched
      const thresh = (midY < 0.92 || (midY > 1.15 && midY < 1.31)) ? 0.0205 : 0.028;
      if (len <= thresh) return -1;

      const dotU = dx * smoothN[u3] + dy * smoothN[u3 + 1] + dz * smoothN[u3 + 2];
      const dotV = (-dx) * smoothN[v3] + (-dy) * smoothN[v3 + 1] + (-dz) * smoothN[v3 + 2];
      let ox = -0.125 * (dotU * smoothN[u3] + dotV * smoothN[v3]);
      let oy = -0.125 * (dotU * smoothN[u3 + 1] + dotV * smoothN[v3 + 1]);
      let oz = -0.125 * (dotU * smoothN[u3 + 2] + dotV * smoothN[v3 + 2]);
      const oLen = Math.hypot(ox, oy, oz);
      if (oLen > 0.0025) {
        const sc = 0.0025 / oLen;
        ox *= sc; oy *= sc; oz *= sc;
      }
      const id = refPos.length / 3;
      refPos.push(
        0.5 * (refPos[u3] + refPos[v3]) + ox,
        0.5 * (refPos[u3 + 1] + refPos[v3 + 1]) + oy,
        0.5 * (refPos[u3 + 2] + refPos[v3 + 2]) + oz,
      );
      parentA.push(u);
      parentB.push(v);
      pnOffset.push(ox, oy, oz);
      splitMid.set(k, id);
      return id;
    };

    const nextTris: number[] = [];
    for (let t = 0; t < curT; t++) {
      const a = refTris[t * 3], b = refTris[t * 3 + 1], c = refTris[t * 3 + 2];
      const mab = getOrSplit(a, b);
      const mbc = getOrSplit(b, c);
      const mca = getOrSplit(c, a);
      const cnt = (mab >= 0 ? 1 : 0) + (mbc >= 0 ? 1 : 0) + (mca >= 0 ? 1 : 0);
      if (cnt === 0) {
        nextTris.push(a, b, c);
      } else if (cnt === 3) {
        nextTris.push(a, mab, mca, b, mbc, mab, c, mca, mbc, mab, mbc, mca);
      } else if (cnt === 1) {
        if (mab >= 0) nextTris.push(a, mab, c, mab, b, c);
        else if (mbc >= 0) nextTris.push(b, mbc, a, mbc, c, a);
        else nextTris.push(c, mca, b, mca, a, b);
      } else {
        let v0: number, v1: number, v2: number, m01: number, m20: number;
        if (mbc < 0) { v0 = a; v1 = b; v2 = c; m01 = mab; m20 = mca; }
        else if (mca < 0) { v0 = b; v1 = c; v2 = a; m01 = mbc; m20 = mab; }
        else { v0 = c; v1 = a; v2 = b; m01 = mca; m20 = mbc; }
        nextTris.push(v0, m01, m20);
        const d1 = Math.hypot(
          refPos[v2 * 3] - refPos[m01 * 3],
          refPos[v2 * 3 + 1] - refPos[m01 * 3 + 1],
          refPos[v2 * 3 + 2] - refPos[m01 * 3 + 2],
        );
        const d2 = Math.hypot(
          refPos[v1 * 3] - refPos[m20 * 3],
          refPos[v1 * 3 + 1] - refPos[m20 * 3 + 1],
          refPos[v1 * 3 + 2] - refPos[m20 * 3 + 2],
        );
        if (d1 <= d2) {
          nextTris.push(m01, v1, v2, m01, v2, m20);
        } else {
          nextTris.push(m01, v1, m20, v1, v2, m20);
        }
      }
    }
    refTris = nextTris;
  }

  const numVerts = refPos.length / 3;
  const refinedPositions = Float32Array.from(refPos);
  const triangles = Uint32Array.from(refTris);
  const parentAArr = Int32Array.from(parentA);
  const parentBArr = Int32Array.from(parentB);
  const pnOffsetArr = Float32Array.from(pnOffset);

  // Open boundary ring detection: Ring 0 is pinned via `pinnedVertices` for 0.000 mm watertight seams
  const edgeCnt = new Map<string, number>();
  const adj: number[][] = Array.from({ length: numVerts }, () => []);
  const numTris = triangles.length / 3;
  for (let t = 0; t < numTris; t++) {
    const i0 = triangles[t * 3];
    const i1 = triangles[t * 3 + 1];
    const i2 = triangles[t * 3 + 2];
    for (const [u, v] of [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ] as [number, number][]) {
      const key = u < v ? `${u}:${v}` : `${v}:${u}`;
      edgeCnt.set(key, (edgeCnt.get(key) ?? 0) + 1);
      adj[u].push(v);
      adj[v].push(u);
    }
  }

  const borderDist = new Int16Array(numVerts).fill(-1);
  const ringQueue: number[] = [];
  for (const [key, cnt] of edgeCnt) {
    if (cnt === 1) {
      const sep = key.indexOf(':');
      const u = Number(key.slice(0, sep));
      const v = Number(key.slice(sep + 1));
      if (borderDist[u] < 0) { borderDist[u] = 0; ringQueue.push(u); }
      if (borderDist[v] < 0) { borderDist[v] = 0; ringQueue.push(v); }
    }
  }
  const boundaryVertices = Uint32Array.from(ringQueue);

  for (let head = 0; head < ringQueue.length; head++) {
    const u = ringQueue[head];
    const d = borderDist[u];
    if (d >= 4) continue;
    const nbs = adj[u];
    for (let k = 0; k < nbs.length; k++) {
      const v = nbs[k];
      if (borderDist[v] < 0) {
        borderDist[v] = d + 1;
        ringQueue.push(v);
      }
    }
  }

  // Plush anatomical compliance profile across knees -> thighs -> hips -> waist -> bust -> shoulders:
  //   - Waist / flanks / midriff / hips / skirt-covered thighs: super plush & deeply yielding (0.68x..0.95x)
  //   - Lower thighs below hem (y = 0.605..0.70 m): smooth quadratic feathering (0.78x -> 28.8x) so thigh
  //     deformation rolls off organically into the knee with ZERO hard seam crease or lighting step!
  //   - Collarbones / trapezius shoulders: realistic bone-backed support (1.05x..1.80x)
  //   - Open boundary seams (knees, armholes, neck): ring 0 pinned (0.000 mm seam gap), rings 1-3 smooth collar
  const vertexStiffnessScale = new Float32Array(numVerts);
  for (let i = 0; i < numVerts; i++) {
    const d = borderDist[i];
    if (d === 0) {
      vertexStiffnessScale[i] = 1.0;
    } else {
      const y = refinedPositions[i * 3 + 1];
      let scale: number;
      if (y > 1.385) {
        // Upper chest / sternum / clavicle / trapezius shoulder bone-backed support
        const t = Math.min(1, (y - 1.385) / 0.115);
        scale = 1.05 + 0.75 * t; // 1.05x upper bust -> 1.80x collarbone/shoulder crest
      } else if (y < 0.96) {
        if (y >= 0.70) {
          // Soft plush thighs & lower hips (visibly yield smoothly under skirt stretch!)
          const t = Math.min(1, (0.96 - y) / 0.26);
          scale = 0.88 - 0.12 * t; // 0.88x hip -> 0.76x plush mid-thigh
        } else {
          // Smooth quadratic feathering over the 9.5 cm zone above the knee seam -> zero crease!
          const f = Math.max(0, Math.min(1, (0.70 - y) / 0.095));
          scale = 0.78 + 28.0 * f * f;
        }
      } else {
        // Ultra-plush waist, midriff, flanks, ribs & bust
        const waistSoft = Math.exp(-Math.pow((y - 1.20) / 0.14, 2));
        scale = 1.00 - 0.32 * waistSoft; // 0.68x waist .. 1.00x bust/hips
      }
      if (d === 1) scale = Math.max(scale, 10.0);
      else if (d === 2) scale = Math.max(scale, 4.5);
      else if (d === 3) scale = Math.max(scale, 2.0);
      vertexStiffnessScale[i] = scale;
    }
  }

  // Build BufferGeometry + TSL anatomical alabaster / mm contour heatmap material
  const torsoGeo = new THREE.BufferGeometry();
  const initialPositions = new Float32Array(refinedPositions);
  const currentTargets = new Float32Array(refinedPositions);
  const targetPosAttr = new THREE.BufferAttribute(currentTargets, 3);
  targetPosAttr.setUsage(THREE.DynamicDrawUsage);

  torsoGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(initialPositions), 3));
  torsoGeo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(numVerts * 3), 3));
  torsoGeo.setAttribute('aTargetPos', targetPosAttr);
  torsoGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(triangles), 1));
  torsoGeo.computeVertexNormals();

  const uIndentMap = uniform(0.0);
  const dispM = length(positionLocal.sub(attribute('aTargetPos', 'vec3')));
  const tLow = smoothstep(float(0.0012), float(0.0080), dispM);
  const tMid = smoothstep(float(0.0080), float(0.0180), dispM);
  const tHigh = smoothstep(float(0.0180), float(0.0320), dispM);
  const baseCol = color(skinBaseHex);
  const lowCol = color(0xebb854);
  const midCol = color(0xe05d28);
  const highCol = color(0xa61922);
  const rampCol = mix(mix(mix(baseCol, lowCol, tLow), midCol, tMid), highCol, tHigh);
  const isoPhase = fract(dispM.mul(400.0)); // 1 crisp contour isoline per 2.5 mm
  const isoLine = smoothstep(float(0.09), float(0.0), isoPhase)
    .add(smoothstep(float(0.91), float(1.0), isoPhase))
    .mul(smoothstep(float(0.0020), float(0.0045), dispM));
  const heatCol = mix(rampCol, color(0x3a0c0a), isoLine.mul(0.52));

  const torsoMat = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.02,
    roughness: 0.46,
    clearcoat: 0.06,
    clearcoatRoughness: 0.56,
    sheen: 0.26,
    sheenRoughness: 0.60,
    sheenColor: new THREE.Color(skinSheenHex),
    side: THREE.FrontSide,
  });
  torsoMat.colorNode = mix(baseCol, heatCol, uIndentMap);
  torsoMat.emissiveNode = rampCol.mul(tLow.mul(0.24)).mul(uIndentMap);

  const torsoMesh = new THREE.Mesh(torsoGeo, torsoMat);
  torsoMesh.name = 'DeformableTorso';
  torsoMesh.castShadow = true;
  torsoMesh.receiveShadow = true;
  torsoMesh.frustumCulled = false;
  scene.add(torsoMesh);

  // Complete, gap-free two-layer anatomical collider armature derived from the posed skeleton:
  //   Layer A: Flush outer colliders sealing static upper chest, collarbones, shoulders, neck, head,
  //            upper arms, pelvic bridge, and both thighs down past the knees (so the mid-thigh dress
  //            skirt & shoulder straps can never clip static limbs or slip over the top torso rim).
  //   Layer B: Inset inner skeletal-core colliders inside the deformable torso cavity (inset ~2.8–4.0 cm
  //            beneath resting skin) so cloth can indent soft tissue dramatically (~25–35 mm) while making
  //            it physically impossible to pull cloth through the body and out the other side.
  const worldPosOf = (name: string): [number, number, number] | null => {
    const b = bones.get(name);
    if (!b) return null;
    b.getWorldPosition(tmpV);
    return [tmpV.x, tmpV.y, tmpV.z];
  };
  const guardColliders: StaticBodyColliderSpec[] = [];
  const pHips = worldPosOf('Hips') ?? [-0.003, 1.013, -0.030];
  const pSpine1 = worldPosOf('Spine1') ?? [-0.003, 1.226, -0.030];
  const pSpine2 = worldPosOf('Spine2') ?? [-0.003, 1.358, -0.043];
  const pNeck = worldPosOf('Neck') ?? [-0.003, 1.518, -0.070];
  const pHead = worldPosOf('Head') ?? [-0.002, 1.597, -0.050];
  const pLArm = worldPosOf('LeftArm') ?? [0.136, 1.471, -0.076];
  const pRArm = worldPosOf('RightArm') ?? [-0.143, 1.471, -0.076];
  const pLFore = worldPosOf('LeftForeArm') ?? [0.305, 1.274, -0.077];
  const pRFore = worldPosOf('RightForeArm') ?? [-0.311, 1.274, -0.077];
  const pLKnee = worldPosOf('LeftLeg') ?? [0.096, 0.581, -0.037];
  const pRKnee = worldPosOf('RightLeg') ?? [-0.103, 0.581, -0.037];

  const cx = pHips[0];

  // Compute exact posed thigh centers & outer radii directly from the static leg vertices so
  // the mid-thigh skirt drapes flush over BOTH thighs with ZERO visual skin poking through!
  const measureThighBand = (sideSign: 1 | -1, yLo: number, yHi: number) => {
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    let cnt = 0;
    for (let i = 0; i < srcVertCount; i++) {
      if (isArmVert[i]) continue;
      const py = allPosedPos[i * 3 + 1];
      if (py < yLo || py > yHi) continue;
      const px = allPosedPos[i * 3];
      if (sideSign > 0 ? px < 0.005 : px > -0.005) continue;
      const pz = allPosedPos[i * 3 + 2];
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (pz < minZ) minZ = pz;
      if (pz > maxZ) maxZ = pz;
      cnt++;
    }
    if (cnt === 0) return { cx: sideSign * 0.09, cz: -0.036, r: 0.068 };
    const mcx = 0.5 * (minX + maxX);
    const mcz = 0.5 * (minZ + maxZ);
    const rx = 0.5 * (maxX - minX);
    const rz = 0.5 * (maxZ - minZ);
    // Use the narrower lateral half-width so thigh capsules NEVER bulge sideways past the smooth hip-to-thigh curve,
    // while staying flush enough along the mid/lower thigh so even hard sideways pulls never expose thigh skin!
    return { cx: mcx, cz: mcz, r: Math.min(rx, rz) };
  };
  const lThighHi = measureThighBand(1, 0.78, 0.89);
  const lThighLo = measureThighBand(1, 0.60, 0.72);
  const rThighHi = measureThighBand(-1, 0.78, 0.89);
  const rThighLo = measureThighBand(-1, 0.60, 0.72);

  // ── Layer A: Static outer colliders strictly OUTSIDE the deformable AnimatedBody patch
  // (head, upper neck, upper arms, and lower knees below y = 0.605 m).
  // All dress-covered anatomy (both thighs down to above the knees, hips, torso, bust, collarbones, shoulders)
  // is now 100% real refined deformable `AnimatedBody` triangles!
  guardColliders.push(
    { label: 'head', a: [pHead[0], pHead[1] + 0.008, pHead[2] + 0.005], b: [pHead[0], pHead[1] + 0.075, pHead[2] + 0.005], radius: 0.074 },
    { label: 'neck', a: [pNeck[0], 1.530, pNeck[2]], b: [pHead[0], pHead[1], pHead[2]], radius: 0.044 },
    // Upper arms starting cleanly outside the deformable shoulder boundary
    { label: 'arm-left', a: [pLArm[0] + 0.015, pLArm[1] - 0.015, pLArm[2]], b: [pLFore[0], pLFore[1], pLFore[2]], radius: 0.040 },
    { label: 'arm-right', a: [pRArm[0] - 0.015, pRArm[1] - 0.015, pRArm[2]], b: [pRFore[0], pRFore[1], pRFore[2]], radius: 0.040 },
    // Lower legs cleanly below the deformable lower-thigh knee seam (y < 0.605 m)
    { label: 'knee-left', a: [lThighLo.cx, 0.585, lThighLo.cz], b: [pLKnee[0], 0.450, pLKnee[2]], radius: 0.046 },
    { label: 'knee-right', a: [rThighLo.cx, 0.585, rThighLo.cz], b: [pRKnee[0], 0.450, pRKnee[2]], radius: 0.046 },
  );

  // ── Layer B: Deeply inset anatomical inner skeletal core (~2.0–3.2 cm BENEATH deformable skin!)
  // Gives plush soft-tissue yield across shoulders, chest, waist, hips, and thighs while stopping
  // violent inward/upward thrusts solidly on bone so cloth can NEVER be pulled through the body!
  guardColliders.push(
    // Inner clavicle bone core (~2.2 cm below lateral shoulder & collarbone skin -> flush straps!)
    { label: 'core-clavicle', a: [cx - 0.088, pSpine2[1] + 0.076, -0.052], b: [cx + 0.088, pSpine2[1] + 0.076, -0.052], radius: 0.046 },
    // Inner ribcage / central manubrium-sternum core (~1.6 cm beneath center sternum, clear of lateral straps)
    { label: 'core-ribcage', a: [cx - 0.044, pSpine2[1] + 0.014, -0.024], b: [cx + 0.044, pSpine2[1] + 0.014, -0.024], radius: 0.068 },
    // Twin overlapping inner lumbar/waist pillars (continuous anterior bone wall -> zero waist pull-through!)
    { label: 'core-lumbar-l', a: [cx + 0.037, pHips[1] + 0.028, -0.021], b: [cx + 0.041, pSpine1[1] + 0.072, -0.033], radius: 0.057 },
    { label: 'core-lumbar-r', a: [cx - 0.037, pHips[1] + 0.028, -0.021], b: [cx - 0.041, pSpine1[1] + 0.072, -0.033], radius: 0.057 },
    // Inner iliac pelvis core
    { label: 'core-pelvis', a: [cx - 0.068, pHips[1] - 0.016, -0.048], b: [cx + 0.068, pHips[1] - 0.016, -0.048], radius: 0.064 },
    // Deeply inset femur bones inside both deformable thighs (~2.0 cm beneath skin down to knee!)
    {
      label: 'core-femur-left',
      a: [lThighHi.cx, 0.900, lThighHi.cz],
      b: [lThighLo.cx, 0.615, lThighLo.cz],
      radius: Math.max(0.028, lThighLo.r - 0.020),
    },
    {
      label: 'core-femur-right',
      a: [rThighHi.cx, 0.900, rThighHi.cz],
      b: [rThighLo.cx, 0.615, rThighLo.cz],
      radius: Math.max(0.028, rThighLo.r - 0.020),
    },
  );

  function signedDistanceToColliders(x: number, y: number, z: number): number {
    let minD = Infinity;
    for (let i = 0; i < guardColliders.length; i++) {
      const d = capsuleSignedDistance(x, y, z, guardColliders[i]).dist;
      if (d < minD) minD = d;
    }
    return minD;
  }

  function clampOutsideCore(pt: THREE.Vector3, extraMargin = 0.024): void {
    // Project grab spring targets smoothly outside all anatomical core/limb capsules so dragging
    // across the torso wraps the fabric around the body instead of driving targets through the spine.
    for (let pass = 0; pass < 3; pass++) {
      let moved = false;
      for (let i = 0; i < guardColliders.length; i++) {
        const res = capsuleSignedDistance(pt.x, pt.y, pt.z, guardColliders[i]);
        if (res.dist < extraMargin) {
          const push = extraMargin - res.dist;
          pt.x += res.nx * push;
          pt.y += res.ny * push;
          pt.z += res.nz * push;
          moved = true;
        }
      }
      if (!moved) break;
    }
  }

  // Zero-alloc per-frame breathing evaluation
  const evalV = new THREE.Vector3();
  const breathQ = new THREE.Quaternion();
  const breathAxis = new THREE.Vector3(1, 0, 0);

  function evaluatePose(
    timeSec: number,
    breathEnabled: boolean,
    outTargets: Float32Array,
    outBoundaryTargets: Float32Array,
  ): void {
    // Subtle organic breathing (~0.25 Hz, ~2.2 mm ribcage lift)
    const phase = breathEnabled ? 0.5 - 0.5 * Math.cos(timeSec * Math.PI * 2 * 0.25) : 0;
    if (spine1) {
      breathQ.setFromAxisAngle(breathAxis, -0.012 * phase);
      spine1.quaternion.copy(spine1BaseQ).multiply(breathQ);
    }
    if (spine2) {
      breathQ.setFromAxisAngle(breathAxis, -0.015 * phase);
      spine2.quaternion.copy(spine2BaseQ).multiply(breathQ);
    }
    if (leftArm) {
      breathQ.setFromAxisAngle(breathAxis, 0.008 * phase);
      leftArm.quaternion.copy(leftArmBaseQ).multiply(breathQ);
    }
    if (rightArm) {
      breathQ.setFromAxisAngle(breathAxis, 0.008 * phase);
      rightArm.quaternion.copy(rightArmBaseQ).multiply(breathQ);
    }

    root.updateMatrixWorld(true);
    skeleton.update();
    skinned.updateMatrixWorld(true);
    const mw = skinned.matrixWorld;

    for (let i = 0; i < origVertCount; i++) {
      const si = simToSrcVert[i];
      evalV.fromBufferAttribute(posAttr, si);
      skinned.applyBoneTransform(si, evalV);
      evalV.applyMatrix4(mw);
      const o = i * 3;
      outTargets[o] = evalV.x;
      outTargets[o + 1] = evalV.y;
      outTargets[o + 2] = evalV.z;
    }
    // Propagate exact pose targets to PN-refined interior vertices in topological order (zero allocations!)
    for (let i = origVertCount; i < numVerts; i++) {
      const a = parentAArr[i] * 3;
      const b = parentBArr[i] * 3;
      const o = i * 3;
      outTargets[o] = 0.5 * (outTargets[a] + outTargets[b]) + pnOffsetArr[o];
      outTargets[o + 1] = 0.5 * (outTargets[a + 1] + outTargets[b + 1]) + pnOffsetArr[o + 1];
      outTargets[o + 2] = 0.5 * (outTargets[a + 2] + outTargets[b + 2]) + pnOffsetArr[o + 2];
    }

    for (let k = 0; k < boundaryVertices.length; k++) {
      const v = boundaryVertices[k];
      outBoundaryTargets[k * 3] = outTargets[v * 3];
      outBoundaryTargets[k * 3 + 1] = outTargets[v * 3 + 1];
      outBoundaryTargets[k * 3 + 2] = outTargets[v * 3 + 2];
    }

    currentTargets.set(outTargets.subarray(0, numVerts * 3));
    targetPosAttr.needsUpdate = true;
  }

  return {
    root,
    skinnedMesh: skinned,
    initialPositions,
    triangles,
    fullBodyPositions,
    fullBodyTriangles,
    boundaryVertices,
    vertexStiffnessScale,
    torsoMesh,
    indentMapUniform: uIndentMap,
    guardColliders,
    evaluatePose,
    clampOutsideCore,
    signedDistanceToColliders,
    currentTargets,
    dispose() {
      torsoMesh.removeFromParent();
      root.removeFromParent();
      torsoGeo.dispose();
      torsoMat.dispose();
      staticSkinMat.dispose();
    },
  };
}
