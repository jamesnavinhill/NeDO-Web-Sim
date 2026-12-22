/**
 * Standalone human figure loader (`../dancer/dancer-model.glb`) and watertight
 * deformable torso extractor for Contour.
 *
 * - Reuses ONLY the GLB human mesh asset (zero dance clips or dancer-demo code).
 * - Poses the Mixamo skeleton into a calm, unobstructed editorial A-pose so
 *   the entire bust, ribs, waist, flanks, and upper hips are accessible 360°
 *   for interactive garment grabbing & soft-tissue deformation.
 * - Extracts the torso/waist/pelvis patch (`by in [0.49, 0.765]`), removes those
 *   triangles from the static `SkinnedMesh` (zero z-fighting), welds UV seams,
 *   and pins the exact top & bottom open boundary rings (`pinnedVertices`) so
 *   `nnReduce` `group_rms` stays completely clean while seams stay 0.000 mm watertight.
 * - Evaluates subtle optional breathing targets + boundary pin targets with zero
 *   per-frame allocations, and renders sculptural warm alabaster skin with a live
 *   TSL millimeter indentation contour map.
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

/** Bind-pose normalized Y range covering full hips -> waist -> upper bust, cleanly clear of armpits. */
const TORSO_BIND_Y_MIN = 0.475;
const TORSO_BIND_Y_MAX = 0.785;

export interface StaticBodyColliderSpec {
  readonly a: [number, number, number];
  readonly b: [number, number, number];
  readonly radius: number;
}

export interface FittingFigure {
  readonly root: THREE.Group;
  readonly skinnedMesh: THREE.SkinnedMesh;
  /** Welded initial posed world-space vertex positions [V * 3]. */
  readonly initialPositions: Float32Array;
  /** Welded 2-manifold triangle indices [T * 3]. */
  readonly triangles: Uint32Array;
  /** Exact open top/bottom boundary ring indices locked via `pinnedVertices` (0.000 mm seam gap). */
  readonly boundaryVertices: Uint32Array;
  /** Gentle interior anatomical compliance weights (ring 1-2 transition -> soft waist/flanks). */
  readonly vertexStiffnessScale: Float32Array;
  /** Live deformable torso mesh bound directly to `AnimatedBody`. */
  readonly torsoMesh: THREE.Mesh;
  /** Live uniform controlling TSL millimeter indentation contour map blend [0..1]. */
  readonly indentMapUniform: { value: number };
  /** Protective static capsules on upper thighs & chest/shoulders outside the deformable patch. */
  readonly guardColliders: readonly StaticBodyColliderSpec[];
  /** Evaluates subtle breathing pose and fills `outTargets` (V*3) and `outBoundaryTargets` (B*3). */
  evaluatePose(timeSec: number, breathEnabled: boolean, outTargets: Float32Array, outBoundaryTargets: Float32Array): void;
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

  // Start cleanly in bind pose, then apply a poised editorial fitting-studio A-pose:
  // arms naturally lowered ~48 deg away from horizontal, gently bent elbows, hands clear of hips!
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

  // Lower arms naturally to a relaxed fitting-studio A-pose (~50 deg down from T-pose),
  // leaving generous ~25 cm clearance around the waist & hips so grabbing is completely unobstructed.
  rotateBoneWorld(leftArm, [0, 0, -1], 0.84);
  rotateBoneWorld(rightArm, [0, 0, 1], 0.84);
  // Slight organic outward elbow relaxation + slight forward poise
  rotateBoneWorld(leftArm, [0, 1, 0], 0.08);
  rotateBoneWorld(rightArm, [0, -1, 0], 0.08);
  rotateBoneWorld(leftForeArm, [0, 1, 0], 0.22);
  rotateBoneWorld(rightForeArm, [0, -1, 0], 0.22);
  rotateBoneWorld(leftForeArm, [0, 0, -1], 0.14);
  rotateBoneWorld(rightForeArm, [0, 0, 1], 0.14);
  rotateBoneWorld(leftHand, [0, 0, 1], 0.10);
  rotateBoneWorld(rightHand, [0, 0, -1], 0.10);
  // Subtle poised head & neck turn toward the 3/4 portrait camera
  rotateBoneWorld(neck, [0, 1, 0], 0.08);
  rotateBoneWorld(head, [0, 1, 0], 0.10);
  rotateBoneWorld(head, [1, 0, 0], 0.04);

  root.updateMatrixWorld(true);
  skeleton.update();

  // Save base quaternions of spine1/spine2 for subtle breathing oscillation
  const spine1BaseQ = spine1 ? spine1.quaternion.clone() : new THREE.Quaternion();
  const spine2BaseQ = spine2 ? spine2.quaternion.clone() : new THREE.Quaternion();
  const leftArmBaseQ = leftArm ? leftArm.quaternion.clone() : new THREE.Quaternion();
  const rightArmBaseQ = rightArm ? rightArm.quaternion.clone() : new THREE.Quaternion();

  // Sculptural warm bisque / alabaster skin finish: high shadow contrast for indentation relief
  const skinBaseHex = 0xd9c6b4;
  const skinSheenHex = 0xf4e8dc;
  const staticSkinMat = new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color(skinBaseHex),
    metalness: 0.02,
    roughness: 0.48,
    clearcoat: 0.06,
    clearcoatRoughness: 0.58,
    sheen: 0.26,
    sheenRoughness: 0.62,
    sheenColor: new THREE.Color(skinSheenHex),
    side: THREE.FrontSide,
  });
  const oldMat = skinned.material;
  skinned.material = staticSkinMat;
  if (oldMat && !Array.isArray(oldMat)) oldMat.dispose();

  // Extract deformable torso triangles (hips -> waist -> bust, excluding arms cleanly via skin weights)
  const geom = skinned.geometry;
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const idxAttr = geom.getIndex();
  const skinIdxAttr = geom.attributes.skinIndex as THREE.BufferAttribute;
  const skinWgtAttr = geom.attributes.skinWeight as THREE.BufferAttribute;
  if (!idxAttr) {
    throw new Error('Expected indexed geometry on figure SkinnedMesh.');
  }

  const armBoneIndices = new Set<number>();
  skeleton.bones.forEach((b, bi) => {
    const short = b.name.replace(/^mixamorig[:_]?/i, '');
    if (/^(Left|Right)(Arm|ForeArm|Hand)/.test(short)) {
      armBoneIndices.add(bi);
    }
  });

  const srcVertCount = posAttr.count;
  const inTorsoVert = new Uint8Array(srcVertCount);
  for (let i = 0; i < srcVertCount; i++) {
    const by = posAttr.getY(i);
    if (by < TORSO_BIND_Y_MIN || by > TORSO_BIND_Y_MAX) continue;
    let armW = 0;
    if (armBoneIndices.has(skinIdxAttr.getX(i))) armW += skinWgtAttr.getX(i);
    if (armBoneIndices.has(skinIdxAttr.getY(i))) armW += skinWgtAttr.getY(i);
    if (armBoneIndices.has(skinIdxAttr.getZ(i))) armW += skinWgtAttr.getZ(i);
    if (armBoneIndices.has(skinIdxAttr.getW(i))) armW += skinWgtAttr.getW(i);
    if (armW < 0.25) inTorsoVert[i] = 1;
  }

  const srcIdx = idxAttr.array;
  const srcTriCount = srcIdx.length / 3;
  const candTri = new Uint8Array(srcTriCount);
  const vertAdj: number[][] = Array.from({ length: srcVertCount }, () => []);
  for (let t = 0; t < srcTriCount; t++) {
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

  // Keep only the single largest connected component of candidate triangles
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

  // Evaluate initial posed world positions and weld UV seams cleanly
  root.updateMatrixWorld(true);
  skeleton.update();
  skinned.updateMatrixWorld(true);

  const tmpV = new THREE.Vector3();
  const rawPos = new Float32Array(rawSrcVerts.length * 3);
  for (let i = 0; i < rawSrcVerts.length; i++) {
    const si = rawSrcVerts[i];
    tmpV.fromBufferAttribute(posAttr, si);
    skinned.applyBoneTransform(si, tmpV);
    tmpV.applyMatrix4(skinned.matrixWorld);
    rawPos[i * 3] = tmpV.x;
    rawPos[i * 3 + 1] = tmpV.y;
    rawPos[i * 3 + 2] = tmpV.z;
  }

  const welded = weldSurfaceMesh(rawPos, Uint32Array.from(rawTris), 1e-6);
  const numVerts = welded.simPositions.length / 3;

  // Enforce strict 2-manifold edge topology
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

  const simToSrcVert = new Uint32Array(numVerts);
  simToSrcVert.fill(0xffffffff);
  for (let r = 0; r < rawSrcVerts.length; r++) {
    const sv = welded.renderToSim[r];
    if (simToSrcVert[sv] === 0xffffffff) simToSrcVert[sv] = rawSrcVerts[r];
  }

  // Topological open-boundary detection (incident to exactly 1 triangle):
  // Ring 0 vertices are pinned via `pinnedVertices` (excluded from nnReduce group_rms!)
  // for guaranteed 0.000 mm watertight mannequin seams without crushing interior compliance.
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
      if (borderDist[u] < 0) {
        borderDist[u] = 0;
        ringQueue.push(u);
      }
      if (borderDist[v] < 0) {
        borderDist[v] = 0;
        ringQueue.push(v);
      }
    }
  }
  const boundaryVertices = Uint32Array.from(ringQueue);

  for (let head = 0; head < ringQueue.length; head++) {
    const u = ringQueue[head];
    const d = borderDist[u];
    if (d >= 3) continue;
    const nbs = adj[u];
    for (let k = 0; k < nbs.length; k++) {
      const v = nbs[k];
      if (borderDist[v] < 0) {
        borderDist[v] = d + 1;
        ringQueue.push(v);
      }
    }
  }

  // Gentle anatomical compliance profile (max ratio <= 2.6x so NeDO group_rms stays well-conditioned!)
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < numVerts; i++) {
    const y = welded.simPositions[i * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const spanY = Math.max(maxY - minY, 1e-4);

  const vertexStiffnessScale = new Float32Array(numVerts);
  for (let i = 0; i < numVerts; i++) {
    const d = borderDist[i];
    if (d === 0) {
      vertexStiffnessScale[i] = 1.0; // Pinned cleanly via pinnedVertices
    } else if (d === 1) {
      vertexStiffnessScale[i] = 2.2;
    } else if (d === 2) {
      vertexStiffnessScale[i] = 1.4;
    } else {
      // Yielding soft tissue across waist, flanks, lower abdomen & ribcage
      const fy = (welded.simPositions[i * 3 + 1] - minY) / spanY;
      const waistSoft = Math.exp(-Math.pow((fy - 0.52) / 0.30, 2));
      vertexStiffnessScale[i] = 1.2 - 0.42 * waistSoft; // 0.78x waist .. 1.2x upper bust/pelvis
    }
  }

  // Build BufferGeometry + TSL anatomical alabaster / mm contour heatmap material
  const torsoGeo = new THREE.BufferGeometry();
  const initialPositions = new Float32Array(welded.simPositions);
  const currentTargets = new Float32Array(welded.simPositions);
  const targetPosAttr = new THREE.BufferAttribute(currentTargets, 3);
  targetPosAttr.setUsage(THREE.DynamicDrawUsage);

  torsoGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(initialPositions), 3));
  torsoGeo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(numVerts * 3), 3));
  torsoGeo.setAttribute('aTargetPos', targetPosAttr);
  torsoGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(triangles), 1));
  torsoGeo.computeVertexNormals();

  const uIndentMap = uniform(0.0);
  const dispM = length(positionLocal.sub(attribute('aTargetPos', 'vec3')));
  // High-readability mm contour ramp: alabaster -> warm amber -> vermilion -> deep crimson + 2.5 mm contour lines
  const tLow = smoothstep(float(0.0010), float(0.0065), dispM);
  const tMid = smoothstep(float(0.0065), float(0.0150), dispM);
  const tHigh = smoothstep(float(0.0150), float(0.0280), dispM);
  const baseCol = color(skinBaseHex);
  const lowCol = color(0xebb854);
  const midCol = color(0xe05d28);
  const highCol = color(0xa61922);
  const rampCol = mix(mix(mix(baseCol, lowCol, tLow), midCol, tMid), highCol, tHigh);
  const isoPhase = fract(dispM.mul(400.0)); // 1 crisp contour isoline per 2.5 mm
  const isoLine = smoothstep(float(0.09), float(0.0), isoPhase)
    .add(smoothstep(float(0.91), float(1.0), isoPhase))
    .mul(smoothstep(float(0.0018), float(0.0040), dispM));
  const heatCol = mix(rampCol, color(0x3a0c0a), isoLine.mul(0.5));

  const torsoMat = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.02,
    roughness: 0.48,
    clearcoat: 0.06,
    clearcoatRoughness: 0.58,
    sheen: 0.26,
    sheenRoughness: 0.62,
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

  // Protective static capsules on upper thighs & neck/shoulders so aggressive pulls
  // never clip the cloth into the static limbs outside the deformable torso patch.
  const worldPosOf = (name: string): [number, number, number] | null => {
    const b = bones.get(name);
    if (!b) return null;
    b.getWorldPosition(tmpV);
    return [tmpV.x, tmpV.y, tmpV.z];
  };
  const guardColliders: StaticBodyColliderSpec[] = [];
  const pLThigh = worldPosOf('LeftUpLeg');
  const pLKnee = worldPosOf('LeftLeg');
  const pRThigh = worldPosOf('RightUpLeg');
  const pRKnee = worldPosOf('RightLeg');
  const pNeck = worldPosOf('Neck');
  const pHead = worldPosOf('Head');
  if (pLThigh && pLKnee) {
    guardColliders.push({
      a: [pLThigh[0], pLThigh[1] - 0.04, pLThigh[2]],
      b: [
        pLThigh[0] * 0.5 + pLKnee[0] * 0.5,
        pLThigh[1] * 0.5 + pLKnee[1] * 0.5,
        pLThigh[2] * 0.5 + pLKnee[2] * 0.5,
      ],
      radius: 0.072,
    });
  }
  if (pRThigh && pRKnee) {
    guardColliders.push({
      a: [pRThigh[0], pRThigh[1] - 0.04, pRThigh[2]],
      b: [
        pRThigh[0] * 0.5 + pRKnee[0] * 0.5,
        pRThigh[1] * 0.5 + pRKnee[1] * 0.5,
        pRThigh[2] * 0.5 + pRKnee[2] * 0.5,
      ],
      radius: 0.072,
    });
  }
  if (pNeck && pHead) {
    guardColliders.push({
      a: [pNeck[0], pNeck[1] - 0.02, pNeck[2]],
      b: [pHead[0], pHead[1], pHead[2]],
      radius: 0.056,
    });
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
    // Gentle organic breathing (~0.25 Hz, ~2.5 mm ribcage lift) — keeps torso alive & calm to grab
    const phase = breathEnabled ? 0.5 - 0.5 * Math.cos(timeSec * Math.PI * 2 * 0.25) : 0;
    if (spine1) {
      breathQ.setFromAxisAngle(breathAxis, -0.014 * phase);
      spine1.quaternion.copy(spine1BaseQ).multiply(breathQ);
    }
    if (spine2) {
      breathQ.setFromAxisAngle(breathAxis, -0.018 * phase);
      spine2.quaternion.copy(spine2BaseQ).multiply(breathQ);
    }
    if (leftArm) {
      breathQ.setFromAxisAngle(breathAxis, 0.010 * phase);
      leftArm.quaternion.copy(leftArmBaseQ).multiply(breathQ);
    }
    if (rightArm) {
      breathQ.setFromAxisAngle(breathAxis, 0.010 * phase);
      rightArm.quaternion.copy(rightArmBaseQ).multiply(breathQ);
    }

    root.updateMatrixWorld(true);
    skeleton.update();
    skinned.updateMatrixWorld(true);
    const mw = skinned.matrixWorld;

    for (let i = 0; i < numVerts; i++) {
      const si = simToSrcVert[i];
      evalV.fromBufferAttribute(posAttr, si);
      skinned.applyBoneTransform(si, evalV);
      evalV.applyMatrix4(mw);
      const o = i * 3;
      outTargets[o] = evalV.x;
      outTargets[o + 1] = evalV.y;
      outTargets[o + 2] = evalV.z;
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
    boundaryVertices,
    vertexStiffnessScale,
    torsoMesh,
    indentMapUniform: uIndentMap,
    guardColliders,
    evaluatePose,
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
