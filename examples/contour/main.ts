/**
 * Contour — Interactive Fitted Garment & Soft-Tissue Body Deformation Studio.
 *
 * Showcases `nedo-web-sim` v0.7.0's deformable character body (`addAnimatedBody`),
 * O(1) GPU stiffness updates (`setTargetStiffness`), and two-way cloth ↔ body contact + DAT:
 *
 *   - Reuses ONLY `dancer-model.glb` as the sculpted human figure, posed calmly in
 *     a sunlit architectural fitting studio with deformable `AnimatedBody` coverage
 *     from mid-lower thighs through hips, waist, bust, and shoulders.
 *   - Exact ray-fitted 100% freely simulated mid-thigh sheath dress (plus optional
 *     high-compression cinched dress) with unpinned woven shoulder straps built
 *     directly onto the figure's live deformable body contour.
 *   - Direct pointer grabbing & pulling of a natural handful of fitted cloth
 *     visibly wraps, cinches, and indents the character's soft-tissue waist, hips,
 *     and thighs in real time with zero body penetration, rebounding elastically on release.
 */
import * as THREE from 'three/webgpu';
import {
  createWorld,
  type AnimatedBody,
  type AnimatedBodyMetrics,
  type AnimatedBodyRegularization,
  type BodyReadbackStream,
  type ClothBody,
  type GrabHandle,
  type SurfaceAttachmentHandle,
  type World,
} from '../../src/index.ts';
import {
  createThreeBinding,
  createThreeSyncGroup,
  type ThreeBinding,
} from '../../src/three/index.ts';
import { createFittingRoom } from './fittingRoom.ts';
import { loadFittingFigure, type FittingFigure } from './figureMesh.ts';
import {
  buildFittedGarment,
  type FittedGarmentData,
  type GarmentStyle,
} from './garmentBuilder.ts';

type InspectionView = 'studio' | 'sheer' | 'indent';

const FIXED_DT = 1 / 120;
const RIGID_STIFFNESS = 18000;
const DEFORMABLE_MEMBRANE_STIFFNESS = 18;
const ATTACHMENT_STIFFNESS = 95;
const ATTACHMENT_DAMPING = 1.5;

const GRAB_STIFFNESS = 300;
const GRAB_MAX_FORCE = 22;
const GRAB_DAMPING = 2.4;
const GRAB_RADIUS_M = 0.076;
const GRAB_MAX_PULL_M = 0.28;

const panelMsg = document.getElementById('panel-msg') as HTMLParagraphElement;
const statsEl = document.getElementById('stats') as HTMLDivElement;
const statusEl = document.getElementById('status') as HTMLSpanElement;
const veilEl = document.getElementById('veil') as HTMLDivElement;
const hintEl = document.getElementById('hint') as HTMLDivElement;
const mMaxEl = document.getElementById('m-max') as HTMLElement;
const mVertsEl = document.getElementById('m-verts') as HTMLElement;

const modeDeformBtn = document.getElementById('mode-deform') as HTMLButtonElement;
const modeRigidBtn = document.getElementById('mode-rigid') as HTMLButtonElement;
const viewBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.view-btn'));
const styleBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.style-btn'));
const regBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.reg-btn'));
const skinStiffInput = document.getElementById('skin-stiff') as HTMLInputElement;
const stiffOut = document.getElementById('stiff-out') as HTMLOutputElement;
const clothTensionInput = document.getElementById('cloth-tension') as HTMLInputElement;
const tensionOut = document.getElementById('tension-out') as HTMLOutputElement;
const pullBtn = document.getElementById('pull-btn') as HTMLButtonElement;
const pauseBtn = document.getElementById('pause-btn') as HTMLButtonElement;
const resetBtn = document.getElementById('reset-btn') as HTMLButtonElement;

let statusTimer = 0;
function flashStatus(msg: string): void {
  statusEl.textContent = msg;
  statusEl.classList.add('show');
  window.clearTimeout(statusTimer);
  statusTimer = window.setTimeout(() => statusEl.classList.remove('show'), 2200);
}

function showFatalError(message: string): void {
  panelMsg.hidden = false;
  panelMsg.textContent = message;
  veilEl.classList.add('gone');
}

interface ActiveHandfulGrab {
  readonly centerVertex: number;
  readonly handles: GrabHandle[];
  readonly offsets: Float32Array; // [count * 3]
  readonly originWorld: THREE.Vector3;
  readonly targetWorld: THREE.Vector3;
  readonly dragPlane: THREE.Plane;
  readonly isAutoDemo: boolean;
}

/** Fast ray-triangle test against live garment positions (zero allocations per triangle). */
function pickGarmentTriangle(
  rayOrigin: THREE.Vector3,
  rayDir: THREE.Vector3,
  positions: Float32Array,
  triangles: Uint32Array,
  outHit: THREE.Vector3,
): { vertexIndex: number; t: number } | null {
  const ox = rayOrigin.x, oy = rayOrigin.y, oz = rayOrigin.z;
  const dx = rayDir.x, dy = rayDir.y, dz = rayDir.z;
  const triCount = triangles.length / 3;

  let bestT = Infinity;
  let bestA = -1, bestB = -1, bestC = -1;

  for (let t = 0; t < triCount; t++) {
    const a = triangles[t * 3];
    const b = triangles[t * 3 + 1];
    const c = triangles[t * 3 + 2];
    const a3 = a * 3, b3 = b * 3, c3 = c * 3;
    const ax = positions[a3], ay = positions[a3 + 1], az = positions[a3 + 2];
    const e1x = positions[b3] - ax, e1y = positions[b3 + 1] - ay, e1z = positions[b3 + 2] - az;
    const e2x = positions[c3] - ax, e2y = positions[c3 + 1] - ay, e2z = positions[c3 + 2] - az;
    const px = dy * e2z - dz * e2y;
    const py = dz * e2x - dx * e2z;
    const pz = dx * e2y - dy * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-10) continue;
    const invDet = 1 / det;
    const tx = ox - ax, ty = oy - ay, tz = oz - az;
    const u = (tx * px + ty * py + tz * pz) * invDet;
    if (u < 0 || u > 1) continue;
    const qx = ty * e1z - tz * e1y;
    const qy = tz * e1x - tx * e1z;
    const qz = tx * e1y - ty * e1x;
    const v = (dx * qx + dy * qy + dz * qz) * invDet;
    if (v < 0 || u + v > 1) continue;
    const hitT = (e2x * qx + e2y * qy + e2z * qz) * invDet;
    if (hitT > 0.02 && hitT < bestT) {
      bestT = hitT;
      bestA = a;
      bestB = b;
      bestC = c;
    }
  }

  if (bestA < 0) return null;
  const hx = ox + dx * bestT;
  const hy = oy + dy * bestT;
  const hz = oz + dz * bestT;
  outHit.set(hx, hy, hz);

  let bestV = bestA;
  let bestD2 = Infinity;
  for (const v of [bestA, bestB, bestC]) {
    const vx = positions[v * 3] - hx;
    const vy = positions[v * 3 + 1] - hy;
    const vz = positions[v * 3 + 2] - hz;
    const d2 = vx * vx + vy * vy + vz * vz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestV = v;
    }
  }
  return { vertexIndex: bestV, t: bestT };
}

async function boot(): Promise<void> {
  if (!('gpu' in navigator)) {
    showFatalError('WebGPU is required for this showcase. Try Chrome or Edge with WebGPU enabled.');
    return;
  }

  const room = await createFittingRoom();
  const { renderer, scene, camera, controls, device } = room;

  const gpuErrors: string[] = [];
  device.onuncapturederror = (ev) => {
    gpuErrors.push(ev.error.message);
  };

  let figure: FittingFigure;
  let world: World;
  try {
    // Load the GLB figure AND asynchronously compile WebGPU compute pipelines in parallel!
    const [loadedFigure, createdWorld] = await Promise.all([
      loadFittingFigure(scene),
      createWorld({
        backend: 'webgpu',
        device,
        precision: 'auto',
        gravity: [0, -9.81, 0],
        fixedDt: FIXED_DT,
        maxSubsteps: 3,
        kinematicInterpolation: true,
        solverIterations: 5,
        initialization: 'inertial',
        contact: {
          selfContact: true,
          dat: true,
          analyticSurfaceContact: true,
          clothContactRadius: 0.0016,
          clothContactStiffness: 2400,
          bodyContactRadius: 0.0020,
          bodyContactStiffness: 6000,
          queryRadius: 0.0110,
          vtPairCapacity: 327_680,
          eePairCapacity: 655_360,
        },
        preloadPipelines: ['cloth', 'selfContact', 'animatedBody', 'analyticSurface'],
      }),
    ]);
    figure = loadedFigure;
    world = createdWorld;
  } catch (err) {
    showFatalError(`Failed to initialize Contour studio: ${(err as Error).message}`);
    return;
  }

  let nanEvents = 0;
  world.on('nanDetected', () => {
    nanEvents++;
  });

  // Full two-layer anatomical collider armature:
  //   - Flush outer static capsules sealing head, neck, clavicles, shoulders, arms, pelvic bridge & both thighs
  //   - Inset inner skeletal-core capsules (~3 cm beneath deformable skin) preventing pull-through & spikes
  for (const g of figure.guardColliders) {
    world.addCollider({
      type: 'capsule',
      a: g.a,
      b: g.b,
      radius: g.radius,
      friction: 0.42,
      label: g.label,
    });
  }

  // State
  let deformableEnabled = true;
  let currentView: InspectionView = 'studio';
  let currentStyle: GarmentStyle = 'dress';
  let currentReg: AnimatedBodyRegularization = 'membrane';
  let userTissueFirmness = Number(skinStiffInput.value);
  let userFabricTension = Number(clothTensionInput.value);
  let paused = false;
  let breathTime = 0;
  const breathEnabled = true;

  // Deformable character body (mid-thighs -> hips -> waist -> bust -> shoulders, group 0, open seams pinned!)
  const torsoBody: AnimatedBody = world.addAnimatedBody({
    positions: figure.initialPositions,
    triangles: figure.triangles,
    targetStiffness: userTissueFirmness,
    membraneStiffness: DEFORMABLE_MEMBRANE_STIFFNESS,
    regularization: currentReg,
    vertexStiffnessScale: figure.vertexStiffnessScale,
    pinnedVertices: figure.boundaryVertices,
    friction: 0.72,
    contactRadius: 0.0020,
    selfContact: false,
    solverGroup: 0,
    label: 'deformable-body',
  });

  const torsoBinding = createThreeBinding({
    world,
    body: torsoBody,
    mesh: figure.torsoMesh,
    renderer,
    syncNormals: true,
  });

  const torsoStream = torsoBody.createReadbackStream({ ringSize: 3 });
  const liveTorsoPos = new Float32Array(figure.initialPositions);
  const torsoTargetScratch = new Float32Array(figure.initialPositions);
  const boundaryTargetScratch = new Float32Array(figure.boundaryVertices.length * 3);

  // Active garment state (swappable cleanly between Fitted Bodice and Waist Corset)
  let garmentData: FittedGarmentData | null = null;
  let garmentBody: ClothBody | null = null;
  let garmentBinding: ThreeBinding | null = null;
  let garmentStream: BodyReadbackStream | null = null;
  let liveGarmentPos = new Float32Array(0);
  let attachments: SurfaceAttachmentHandle[] = [];
  let syncGroup = createThreeSyncGroup({ world, renderer, bindings: [torsoBinding] });

  // 3D tactile grab indicator (hover ring + active anchor dot + tether line)
  const hoverRingGeo = new THREE.RingGeometry(0.011, 0.0155, 28);
  const hoverRingMat = new THREE.MeshBasicMaterial({
    color: 0xd47a32,
    transparent: true,
    opacity: 0.72,
    side: THREE.DoubleSide,
    depthTest: false,
  });
  const hoverRing = new THREE.Mesh(hoverRingGeo, hoverRingMat);
  hoverRing.visible = false;
  hoverRing.renderOrder = 10;
  scene.add(hoverRing);

  const anchorDotGeo = new THREE.RingGeometry(0.011, 0.016, 28);
  const anchorDotMat = new THREE.MeshBasicMaterial({
    color: 0xc95d28,
    side: THREE.DoubleSide,
    depthTest: false,
  });
  const anchorDot = new THREE.Mesh(anchorDotGeo, anchorDotMat);
  anchorDot.visible = false;
  anchorDot.renderOrder = 11;
  scene.add(anchorDot);

  const targetDotGeo = new THREE.RingGeometry(0.008, 0.0115, 24);
  const targetDotMat = new THREE.MeshBasicMaterial({
    color: 0x27445d,
    transparent: true,
    opacity: 0.72,
    side: THREE.DoubleSide,
    depthTest: false,
  });
  const targetDot = new THREE.Mesh(targetDotGeo, targetDotMat);
  targetDot.visible = false;
  targetDot.renderOrder = 11;
  scene.add(targetDot);

  const tetherPositions = new Float32Array(6);
  const tetherGeo = new THREE.BufferGeometry();
  tetherGeo.setAttribute('position', new THREE.BufferAttribute(tetherPositions, 3));
  const tetherMat = new THREE.LineBasicMaterial({
    color: 0xc95d28,
    transparent: true,
    opacity: 0.85,
    depthTest: false,
  });
  const tetherLine = new THREE.Line(tetherGeo, tetherMat);
  tetherLine.visible = false;
  tetherLine.renderOrder = 10;
  scene.add(tetherLine);

  let activeGrab: ActiveHandfulGrab | null = null;
  let autoDemoActive = false;
  let autoDemoElapsed = 0;
  const autoDemoDuration = 2.85;
  const autoDemoDir = new THREE.Vector3(0.96, -0.03, 0.28).normalize();

  function releaseGrab(): void {
    if (activeGrab) {
      for (let i = 0; i < activeGrab.handles.length; i++) {
        activeGrab.handles[i].release();
      }
      activeGrab = null;
    }
    autoDemoActive = false;
    document.body.classList.remove('grabbing');
    anchorDot.visible = false;
    targetDot.visible = false;
    tetherLine.visible = false;
    controls.enabled = true;
  }

  function startHandfulGrab(
    centerVertex: number,
    hitWorld: THREE.Vector3,
    isAutoDemo: boolean,
  ): void {
    if (!garmentBody || !garmentData) return;
    releaseGrab();

    // Collect a wide, natural palm-sized handful (up to 16 vertices within GRAB_RADIUS_M)
    // with smooth radial falloff so pulling wraps tension across the torso with zero pointy tenting!
    const cx = liveGarmentPos[centerVertex * 3];
    const cy = liveGarmentPos[centerVertex * 3 + 1];
    const cz = liveGarmentPos[centerVertex * 3 + 2];
    const r2Max = GRAB_RADIUS_M * GRAB_RADIUS_M;

    const visited = new Set<number>([centerVertex]);
    const queue = [centerVertex];
    const picked: Array<{ v: number; d2: number }> = [];
    if (!garmentData.pinnedSet.has(centerVertex)) {
      picked.push({ v: centerVertex, d2: 0 });
    }
    for (let head = 0; head < queue.length && picked.length < 48; head++) {
      const u = queue[head];
      const nbs = garmentData.neighbors[u];
      for (let k = 0; k < nbs.length; k++) {
        const nb = nbs[k];
        if (visited.has(nb)) continue;
        visited.add(nb);
        const dx = liveGarmentPos[nb * 3] - cx;
        const dy = liveGarmentPos[nb * 3 + 1] - cy;
        const dz = liveGarmentPos[nb * 3 + 2] - cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= r2Max) {
          if (!garmentData.pinnedSet.has(nb)) {
            picked.push({ v: nb, d2 });
          }
          queue.push(nb);
        }
      }
    }
    if (picked.length === 0) return;
    picked.sort((a, b) => a.d2 - b.d2);
    if (picked.length > 16) picked.length = 16;

    const offsets = new Float32Array(picked.length * 3);
    const handles: GrabHandle[] = [];
    for (let i = 0; i < picked.length; i++) {
      const v = picked[i].v;
      const dist = Math.sqrt(picked[i].d2);
      const w = Math.max(0.28, Math.pow(1 - dist / (GRAB_RADIUS_M * 1.05), 1.35));
      const vx = liveGarmentPos[v * 3];
      const vy = liveGarmentPos[v * 3 + 1];
      const vz = liveGarmentPos[v * 3 + 2];
      offsets[i * 3] = vx - hitWorld.x;
      offsets[i * 3 + 1] = vy - hitWorld.y;
      offsets[i * 3 + 2] = vz - hitWorld.z;
      handles.push(
        garmentBody.grab(v, [vx, vy, vz], {
          stiffness: GRAB_STIFFNESS * w,
          maxForce: GRAB_MAX_FORCE * w,
          damping: GRAB_DAMPING * w,
        }),
      );
    }

    const camDir = new THREE.Vector3();
    camera.getWorldDirection(camDir);
    const dragPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir.negate(), hitWorld);

    activeGrab = {
      centerVertex,
      handles,
      offsets,
      originWorld: hitWorld.clone(),
      targetWorld: hitWorld.clone(),
      dragPlane,
      isAutoDemo,
    };
    if (!isAutoDemo) {
      controls.enabled = false;
      document.body.classList.add('grabbing');
      hintEl.classList.add('faded');
    }
    hoverRing.visible = false;
    anchorDot.visible = true;
    targetDot.visible = true;
    tetherLine.visible = true;
    updateGrabVisuals();
  }

  const _grabSubScratch = new THREE.Vector3();
  function setGrabWorldTarget(worldPt: THREE.Vector3): void {
    if (!activeGrab) return;
    const dx = worldPt.x - activeGrab.originWorld.x;
    const dy = worldPt.y - activeGrab.originWorld.y;
    const dz = worldPt.z - activeGrab.originWorld.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist > GRAB_MAX_PULL_M) {
      const s = GRAB_MAX_PULL_M / dist;
      activeGrab.targetWorld.set(
        activeGrab.originWorld.x + dx * s,
        activeGrab.originWorld.y + dy * s,
        activeGrab.originWorld.z + dz * s,
      );
    } else {
      activeGrab.targetWorld.copy(worldPt);
    }
    // Keep cursor drag targets outside the inner skeletal/limb core so dragging across the figure
    // wraps the dress tightly AROUND the soft body rather than driving springs through the spine!
    figure.clampOutsideCore(activeGrab.targetWorld, 0.026);

    const tx = activeGrab.targetWorld.x;
    const ty = activeGrab.targetWorld.y;
    const tz = activeGrab.targetWorld.z;
    for (let i = 0; i < activeGrab.handles.length; i++) {
      _grabSubScratch.set(
        tx + activeGrab.offsets[i * 3],
        ty + activeGrab.offsets[i * 3 + 1],
        tz + activeGrab.offsets[i * 3 + 2],
      );
      figure.clampOutsideCore(_grabSubScratch, 0.016);
      activeGrab.handles[i].setTarget([_grabSubScratch.x, _grabSubScratch.y, _grabSubScratch.z]);
    }
    updateGrabVisuals();
  }

  function updateGrabVisuals(): void {
    if (!activeGrab || liveGarmentPos.length === 0) return;
    const v = activeGrab.centerVertex;
    const ax = liveGarmentPos[v * 3];
    const ay = liveGarmentPos[v * 3 + 1];
    const az = liveGarmentPos[v * 3 + 2];
    anchorDot.position.set(ax, ay, az);
    anchorDot.lookAt(camera.position);
    targetDot.position.copy(activeGrab.targetWorld);
    targetDot.lookAt(camera.position);
    const sep = Math.hypot(
      activeGrab.targetWorld.x - ax,
      activeGrab.targetWorld.y - ay,
      activeGrab.targetWorld.z - az,
    );
    targetDot.visible = sep > 0.008;
    tetherLine.visible = sep > 0.008;
    tetherPositions[0] = ax;
    tetherPositions[1] = ay;
    tetherPositions[2] = az;
    tetherPositions[3] = activeGrab.targetWorld.x;
    tetherPositions[4] = activeGrab.targetWorld.y;
    tetherPositions[5] = activeGrab.targetWorld.z;
    (tetherGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
  }

  function startPullDemo(): void {
    if (!garmentData || !garmentBody || liveGarmentPos.length === 0) return;
    const v = garmentData.demoGrabVertex;
    const origin = new THREE.Vector3(
      liveGarmentPos[v * 3],
      liveGarmentPos[v * 3 + 1],
      liveGarmentPos[v * 3 + 2],
    );
    startHandfulGrab(v, origin, true);
    autoDemoActive = true;
    autoDemoElapsed = 0;
    hintEl.classList.add('faded');
    flashStatus('Pulling fitted garment across soft torso…');
  }

  const _demoTarget = new THREE.Vector3();
  function advanceAutoDemo(dt: number): void {
    if (!autoDemoActive || !activeGrab || !activeGrab.isAutoDemo) return;
    autoDemoElapsed += dt;
    if (autoDemoElapsed >= autoDemoDuration) {
      releaseGrab();
      return;
    }
    // Smooth pull-out (0..0.95s), taut hold (0.95..2.05s), gentle ease-release (2.05..2.75s)
    let pull = 0;
    if (autoDemoElapsed < 0.95) {
      const u = autoDemoElapsed / 0.95;
      pull = u * u * (3 - 2 * u);
    } else if (autoDemoElapsed < 2.05) {
      pull = 1.0;
    } else {
      const u = (autoDemoElapsed - 2.05) / (autoDemoDuration - 2.05);
      pull = 1 - u * u * (3 - 2 * u);
    }
    const dist = 0.26 * pull;
    _demoTarget.copy(activeGrab.originWorld).addScaledVector(autoDemoDir, dist);
    setGrabWorldTarget(_demoTarget);
  }

  function applyInspectionView(view: InspectionView): void {
    currentView = view;
    figure.indentMapUniform.value = view === 'indent' ? 1.0 : 0.0;
    garmentData?.setSheer(view === 'sheer' || view === 'indent');
    for (const btn of viewBtns) {
      btn.classList.toggle('on', btn.dataset.view === view);
    }
  }

  function applyDeformableMode(on: boolean): void {
    deformableEnabled = on;
    torsoBody.setTargetStiffness(on ? userTissueFirmness : RIGID_STIFFNESS);
    modeDeformBtn.classList.toggle('on', on);
    modeRigidBtn.classList.toggle('on', !on);
  }

  function mountGarment(style: GarmentStyle): void {
    releaseGrab();
    for (const att of attachments) att.dispose();
    attachments = [];
    garmentStream?.dispose();
    garmentStream = null;
    garmentBinding?.dispose();
    garmentBinding = null;
    if (garmentBody) {
      world.removeBody(garmentBody);
      garmentBody = null;
    }
    garmentData?.dispose();
    garmentData = null;

    currentStyle = style;
    for (const btn of styleBtns) {
      btn.classList.toggle('on', btn.dataset.style === style);
    }

    // Reset torso cleanly to base A-pose before fitting new garment
    breathTime = 0;
    figure.evaluatePose(0, false, torsoTargetScratch, boundaryTargetScratch);
    torsoBody.reset(torsoTargetScratch);
    torsoBody.setTargetPositions(torsoTargetScratch, { teleport: true });
    torsoBody.setPinTargets(figure.boundaryVertices, boundaryTargetScratch, { teleport: true });

    const data = buildFittedGarment(figure, style, scene);
    garmentData = data;
    data.setSheer(currentView === 'sheer' || currentView === 'indent');

    const body = world.addCloth({
      positions: data.restPositions,
      triangles: data.triangles,
      pinnedVertices: data.pinnedVertices,
      material: {
        triKe: userFabricTension,
        triKa: userFabricTension * 2.2,
        edgeKe: 0.0028,
        density: 0.24,
        dampingRate: 1.5,
        strainDamping: 0.0024,
        friction: 0.72,
        clothFriction: 0.36,
      },
      selfContact: true,
      solverGroup: 1,
      label: style === 'dress' ? 'sheath-dress' : 'cinched-dress',
    });
    // Start cleanly at +7.4 mm penetration-free clearance outside the entire deformable body & colliders
    body.reset(data.initialPositions);
    if (data.pinnedVertices.length > 0) {
      const pinTargetsInit = new Float32Array(data.pinnedVertices.length * 3);
      for (let k = 0; k < data.pinnedVertices.length; k++) {
        const v = data.pinnedVertices[k];
        pinTargetsInit[k * 3] = data.initialPositions[v * 3];
        pinTargetsInit[k * 3 + 1] = data.initialPositions[v * 3 + 1];
        pinTargetsInit[k * 3 + 2] = data.initialPositions[v * 3 + 2];
      }
      body.setPinTargets(data.pinnedVertices, pinTargetsInit, { teleport: true });
    }
    garmentBody = body;

    for (const spec of data.attachments) {
      attachments.push(
        world.addSurfaceAttachment({
          body,
          vertexIndex: spec.clothVertexIndex,
          surfaceBody: torsoBody,
          triangleIndex: spec.triangleIndex,
          barycentric: spec.barycentric,
          localOffset: spec.localOffset,
          stiffness: ATTACHMENT_STIFFNESS,
          damping: ATTACHMENT_DAMPING,
        }),
      );
    }

    garmentBinding = createThreeBinding({
      world,
      body,
      mesh: data.mesh,
      renderer,
      syncNormals: true,
    });
    garmentStream = body.createReadbackStream({ ringSize: 3 });
    liveGarmentPos = new Float32Array(data.initialPositions);

    syncGroup.dispose();
    syncGroup = createThreeSyncGroup({ world, renderer, bindings: [torsoBinding, garmentBinding] });

    // Warm settle so fitted rest contour hugs the waist cleanly before first displayed frame
    syncGroup.stepAndSync(28);
    garmentStream.scheduleReadback();
    torsoStream.scheduleReadback();
  }

  mountGarment('dress');

  // Pointer interaction: hover highlight + handful cloth grab vs backdrop orbit
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const hitScratch = new THREE.Vector3();
  const dragWorldScratch = new THREE.Vector3();

  function setPointerNdc(e: PointerEvent): void {
    const rect = renderer.domElement.getBoundingClientRect();
    ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
  }

  let activePointerId = -1;

  renderer.domElement.addEventListener('pointerdown', (e: PointerEvent) => {
    if (e.button !== 0 || !garmentData || liveGarmentPos.length === 0) return;
    setPointerNdc(e);
    const hit = pickGarmentTriangle(
      raycaster.ray.origin,
      raycaster.ray.direction,
      liveGarmentPos,
      garmentData.triangles,
      hitScratch,
    );
    if (!hit) return;
    activePointerId = e.pointerId;
    renderer.domElement.setPointerCapture(e.pointerId);
    startHandfulGrab(hit.vertexIndex, hitScratch, false);
  });

  renderer.domElement.addEventListener('pointermove', (e: PointerEvent) => {
    setPointerNdc(e);
    if (activeGrab && !activeGrab.isAutoDemo && e.pointerId === activePointerId) {
      if (raycaster.ray.intersectPlane(activeGrab.dragPlane, dragWorldScratch)) {
        setGrabWorldTarget(dragWorldScratch);
      }
      return;
    }
    if (activeGrab || !garmentData || liveGarmentPos.length === 0) return;
    const hit = pickGarmentTriangle(
      raycaster.ray.origin,
      raycaster.ray.direction,
      liveGarmentPos,
      garmentData.triangles,
      hitScratch,
    );
    if (hit) {
      document.body.classList.add('hover-garment');
      hoverRing.visible = true;
      hoverRing.position.copy(hitScratch);
      hoverRing.lookAt(camera.position);
    } else {
      document.body.classList.remove('hover-garment');
      hoverRing.visible = false;
    }
  });

  const onPointerUp = (e: PointerEvent) => {
    if (activeGrab && !activeGrab.isAutoDemo && e.pointerId === activePointerId) {
      if (renderer.domElement.hasPointerCapture(e.pointerId)) {
        renderer.domElement.releasePointerCapture(e.pointerId);
      }
      activePointerId = -1;
      releaseGrab();
    }
  };
  renderer.domElement.addEventListener('pointerup', onPointerUp);
  renderer.domElement.addEventListener('pointercancel', onPointerUp);

  // HUD wiring
  modeDeformBtn.addEventListener('click', () => {
    applyDeformableMode(true);
    flashStatus('Soft-tissue body deformation active');
  });
  modeRigidBtn.addEventListener('click', () => {
    applyDeformableMode(false);
    flashStatus('Rigid body baseline (18,000 N/m)');
  });
  for (const btn of viewBtns) {
    btn.addEventListener('click', () => {
      const v = btn.dataset.view as InspectionView;
      applyInspectionView(v);
    });
  }
  for (const btn of styleBtns) {
    btn.addEventListener('click', () => {
      const s = btn.dataset.style as GarmentStyle;
      if (s !== currentStyle) {
        mountGarment(s);
        flashStatus(s === 'dress' ? 'Tailored sheath dress mounted' : 'Cinched couture dress mounted');
      }
    });
  }
  skinStiffInput.addEventListener('input', () => {
    userTissueFirmness = Number(skinStiffInput.value);
    stiffOut.textContent = `${userTissueFirmness} N/m`;
    if (deformableEnabled) {
      torsoBody.setTargetStiffness(userTissueFirmness);
    }
  });
  clothTensionInput.addEventListener('input', () => {
    userFabricTension = Number(clothTensionInput.value);
    tensionOut.textContent = `${userFabricTension} N/m`;
    garmentBody?.setMaterial({ triKe: userFabricTension, triKa: userFabricTension * 2.1 });
  });
  for (const btn of regBtns) {
    btn.addEventListener('click', () => {
      const reg = btn.dataset.reg as AnimatedBodyRegularization;
      currentReg = reg;
      torsoBody.setRegularization(reg);
      for (const b of regBtns) b.classList.toggle('on', b === btn);
      flashStatus(`Surface regularization: ${reg}`);
    });
  }
  pullBtn.addEventListener('click', () => {
    if (paused) {
      paused = false;
      pauseBtn.textContent = 'Pause';
    }
    startPullDemo();
  });
  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
  });
  resetBtn.addEventListener('click', () => {
    mountGarment(currentStyle);
    flashStatus('Fitting reset');
  });

  window.addEventListener('resize', () => room.resize());

  // Live metrics from non-blocking GPU readback stream (zero main-thread stalls!)
  function computeLiveMetricsFromArrays(): { maxMm: number; meanMm: number; indentedVerts: number } {
    const tgt = figure.currentTargets;
    const n = torsoBody.vertexCount;
    let maxD = 0;
    let sumD = 0;
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const d = Math.hypot(
        liveTorsoPos[o] - tgt[o],
        liveTorsoPos[o + 1] - tgt[o + 1],
        liveTorsoPos[o + 2] - tgt[o + 2],
      );
      if (d > maxD) maxD = d;
      sumD += d;
      if (d > 0.001) cnt++; // >= 1.0 mm visible indentation
    }
    return {
      maxMm: maxD * 1000,
      meanMm: n > 0 ? (sumD / n) * 1000 : 0,
      indentedVerts: cnt,
    };
  }

  // Exact FULL-GARMENT cloth-vs-body penetration check across 100% of bodice, mid-thigh skirt, AND shoulder straps!
  async function checkPenetration(): Promise<{
    minClearanceMm: number;
    penetratedClothVerts: number;
    minColliderClearanceMm: number;
    maxBoundaryGapMm: number;
    maxStrapGapMm: number;
    intersectingTriPairs: number;
    worstClothVert: number;
    worstClothPos: [number, number, number];
    worstClothDistMm: number;
  }> {
    if (!garmentBody || !garmentData) {
      return {
        minClearanceMm: 0,
        penetratedClothVerts: 0,
        minColliderClearanceMm: 0,
        maxBoundaryGapMm: 0,
        maxStrapGapMm: 0,
        intersectingTriPairs: 0,
        worstClothVert: -1,
        worstClothPos: [0, 0, 0],
        worstClothDistMm: 0,
      };
    }
    const [gPos, tPos] = await Promise.all([garmentBody.readPositions(), torsoBody.readPositions()]);
    const tTris = figure.triangles;
    const tTriCount = tTris.length / 3;
    const gVerts = garmentBody.vertexCount;

    // Precompute deformable body triangle centroids & outward unit normals (covers thighs, torso, bust, AND shoulders!)
    const cX = new Float32Array(tTriCount);
    const cY = new Float32Array(tTriCount);
    const cZ = new Float32Array(tTriCount);
    const nX = new Float32Array(tTriCount);
    const nY = new Float32Array(tTriCount);
    const nZ = new Float32Array(tTriCount);
    for (let t = 0; t < tTriCount; t++) {
      const a = tTris[t * 3] * 3;
      const b = tTris[t * 3 + 1] * 3;
      const c = tTris[t * 3 + 2] * 3;
      cX[t] = (tPos[a] + tPos[b] + tPos[c]) / 3;
      cY[t] = (tPos[a + 1] + tPos[b + 1] + tPos[c + 1]) / 3;
      cZ[t] = (tPos[a + 2] + tPos[b + 2] + tPos[c + 2]) / 3;
      const abx = tPos[b] - tPos[a], aby = tPos[b + 1] - tPos[a + 1], abz = tPos[b + 2] - tPos[a + 2];
      const acx = tPos[c] - tPos[a], acy = tPos[c + 1] - tPos[a + 1], acz = tPos[c + 2] - tPos[a + 2];
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const inv = 1 / Math.max(Math.hypot(nx, ny, nz), 1e-12);
      nX[t] = nx * inv;
      nY[t] = ny * inv;
      nZ[t] = nz * inv;
    }

    let minGap = Infinity;
    let penVerts = 0;
    let worstClothVert = -1;
    let worstClothPos: [number, number, number] = [0, 0, 0];
    let worstClothDist = 0;
    let minColliderGap = Infinity;
    let colliderPenVerts = 0;
    let maxStrapDist = 0;
    const bodyRingCount = garmentData.strapStartVertex;
    for (let i = 0; i < gVerts; i++) {
      const px = gPos[i * 3];
      const py = gPos[i * 3 + 1];
      const pz = gPos[i * 3 + 2];
      // Check against all inset core + static arm/neck/head colliders
      const cDist = figure.signedDistanceToColliders(px, py, pz);
      if (cDist < minColliderGap) minColliderGap = cDist;
      if (cDist < -0.003) colliderPenVerts++;

      // Check EVERY single cloth vertex (skirt thighs, waist, bust, AND shoulder straps!) against live AnimatedBody!
      let bestD2 = Infinity;
      let bestT = 0;
      for (let t = 0; t < tTriCount; t++) {
        const dx = px - cX[t];
        const dy = py - cY[t];
        const dz = pz - cZ[t];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestT = t;
        }
      }
      const signed =
        (px - cX[bestT]) * nX[bestT] +
        (py - cY[bestT]) * nY[bestT] +
        (pz - cZ[bestT]) * nZ[bestT];
      if (signed < minGap) {
        minGap = signed;
        worstClothVert = i;
        worstClothPos = [px, py, pz];
        worstClothDist = Math.sqrt(bestD2);
      }
      if (signed < -0.0025) penVerts++;
      if (i >= bodyRingCount) {
        const d = Math.sqrt(bestD2);
        if (d > maxStrapDist) maxStrapDist = d;
      }
    }

    // Verify all open body seams stay 0.000 mm watertight against target pose
    let maxGap = 0;
    const tgt = figure.currentTargets;
    for (let k = 0; k < figure.boundaryVertices.length; k++) {
      const v = figure.boundaryVertices[k];
      const d = Math.hypot(
        tPos[v * 3] - tgt[v * 3],
        tPos[v * 3 + 1] - tgt[v * 3 + 1],
        tPos[v * 3 + 2] - tgt[v * 3 + 2],
      );
      if (d > maxGap) maxGap = d;
    }

    // Also count exact body-vs-cloth piercing triangles (catches ANY thigh/waist/bust/shoulder poke-through!)
    const gTris = garmentData.triangles;
    const gTriCount = gTris.length / 3;
    const gMinX = new Float32Array(gTriCount), gMaxX = new Float32Array(gTriCount);
    const gMinY = new Float32Array(gTriCount), gMaxY = new Float32Array(gTriCount);
    const gMinZ = new Float32Array(gTriCount), gMaxZ = new Float32Array(gTriCount);
    for (let gt = 0; gt < gTriCount; gt++) {
      const a = gTris[gt * 3] * 3, b = gTris[gt * 3 + 1] * 3, c = gTris[gt * 3 + 2] * 3;
      gMinX[gt] = Math.min(gPos[a], gPos[b], gPos[c]); gMaxX[gt] = Math.max(gPos[a], gPos[b], gPos[c]);
      gMinY[gt] = Math.min(gPos[a + 1], gPos[b + 1], gPos[c + 1]); gMaxY[gt] = Math.max(gPos[a + 1], gPos[b + 1], gPos[c + 1]);
      gMinZ[gt] = Math.min(gPos[a + 2], gPos[b + 2], gPos[c + 2]); gMaxZ[gt] = Math.max(gPos[a + 2], gPos[b + 2], gPos[c + 2]);
    }
    const segHitsTri = (
      ox: number, oy: number, oz: number,
      ex: number, ey: number, ez: number,
      ax: number, ay: number, az: number,
      bx: number, by: number, bz: number,
      cx: number, cy: number, cz: number,
    ): boolean => {
      const dx = ex - ox, dy = ey - oy, dz = ez - oz;
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (Math.abs(det) < 1e-12) return false;
      const inv = 1 / det;
      const tx = ox - ax, ty = oy - ay, tz = oz - az;
      const u = (tx * px + ty * py + tz * pz) * inv;
      if (u < 1e-4 || u > 1 - 1e-4) return false;
      const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
      const v = (dx * qx + dy * qy + dz * qz) * inv;
      if (v < 1e-4 || u + v > 1 - 1e-4) return false;
      const tHit = (e2x * qx + e2y * qy + e2z * qz) * inv;
      return tHit > 1e-4 && tHit < 1 - 1e-4;
    };
    let intersectingPairs = 0;
    for (let bt = 0; bt < tTriCount; bt++) {
      const ba = tTris[bt * 3] * 3, bb = tTris[bt * 3 + 1] * 3, bc = tTris[bt * 3 + 2] * 3;
      const bMinX = Math.min(tPos[ba], tPos[bb], tPos[bc]), bMaxX = Math.max(tPos[ba], tPos[bb], tPos[bc]);
      const bMinY = Math.min(tPos[ba + 1], tPos[bb + 1], tPos[bc + 1]), bMaxY = Math.max(tPos[ba + 1], tPos[bb + 1], tPos[bc + 1]);
      const bMinZ = Math.min(tPos[ba + 2], tPos[bb + 2], tPos[bc + 2]), bMaxZ = Math.max(tPos[ba + 2], tPos[bb + 2], tPos[bc + 2]);
      for (let gt = 0; gt < gTriCount; gt++) {
        if (bMaxX < gMinX[gt] || bMinX > gMaxX[gt] || bMaxY < gMinY[gt] || bMinY > gMaxY[gt] || bMaxZ < gMinZ[gt] || bMinZ > gMaxZ[gt]) continue;
        const ga = gTris[gt * 3] * 3, gb = gTris[gt * 3 + 1] * 3, gc = gTris[gt * 3 + 2] * 3;
        const hit =
          segHitsTri(tPos[ba], tPos[ba + 1], tPos[ba + 2], tPos[bb], tPos[bb + 1], tPos[bb + 2], gPos[ga], gPos[ga + 1], gPos[ga + 2], gPos[gb], gPos[gb + 1], gPos[gb + 2], gPos[gc], gPos[gc + 1], gPos[gc + 2]) ||
          segHitsTri(tPos[bb], tPos[bb + 1], tPos[bb + 2], tPos[bc], tPos[bc + 1], tPos[bc + 2], gPos[ga], gPos[ga + 1], gPos[ga + 2], gPos[gb], gPos[gb + 1], gPos[gb + 2], gPos[gc], gPos[gc + 1], gPos[gc + 2]) ||
          segHitsTri(tPos[bc], tPos[bc + 1], tPos[bc + 2], tPos[ba], tPos[ba + 1], tPos[ba + 2], gPos[ga], gPos[ga + 1], gPos[ga + 2], gPos[gb], gPos[gb + 1], gPos[gb + 2], gPos[gc], gPos[gc + 1], gPos[gc + 2]) ||
          segHitsTri(gPos[ga], gPos[ga + 1], gPos[ga + 2], gPos[gb], gPos[gb + 1], gPos[gb + 2], tPos[ba], tPos[ba + 1], tPos[ba + 2], tPos[bb], tPos[bb + 1], tPos[bb + 2], tPos[bc], tPos[bc + 1], tPos[bc + 2]) ||
          segHitsTri(gPos[gb], gPos[gb + 1], gPos[gb + 2], gPos[gc], gPos[gc + 1], gPos[gc + 2], tPos[ba], tPos[ba + 1], tPos[ba + 2], tPos[bb], tPos[bb + 1], tPos[bb + 2], tPos[bc], tPos[bc + 1], tPos[bc + 2]) ||
          segHitsTri(gPos[gc], gPos[gc + 1], gPos[gc + 2], gPos[ga], gPos[ga + 1], gPos[ga + 2], tPos[ba], tPos[ba + 1], tPos[ba + 2], tPos[bb], tPos[bb + 1], tPos[bb + 2], tPos[bc], tPos[bc + 1], tPos[bc + 2]);
        if (hit) intersectingPairs++;
      }
    }

    return {
      minClearanceMm: (minGap === Infinity ? 0 : minGap) * 1000,
      penetratedClothVerts: penVerts + colliderPenVerts,
      minColliderClearanceMm: (minColliderGap === Infinity ? 0 : minColliderGap) * 1000,
      maxBoundaryGapMm: maxGap * 1000,
      maxStrapGapMm: maxStrapDist * 1000,
      intersectingTriPairs: intersectingPairs,
      worstClothVert,
      worstClothPos,
      worstClothDistMm: worstClothDist * 1000,
    };
  }

  // Deterministic fixed-step helper for Playwright verification
  async function stepFixed(substeps: number): Promise<void> {
    for (let i = 0; i < substeps; i++) {
      breathTime += FIXED_DT;
      figure.evaluatePose(breathTime, breathEnabled, torsoTargetScratch, boundaryTargetScratch);
      torsoBody.setTargetPositions(torsoTargetScratch);
      torsoBody.setPinTargets(figure.boundaryVertices, boundaryTargetScratch);
      advanceAutoDemo(FIXED_DT);
      syncGroup.stepAndSync(1);
    }
    if (garmentBody) {
      const pos = await garmentBody.readPositions();
      liveGarmentPos.set(pos);
    }
    const tPos = await torsoBody.readPositions();
    liveTorsoPos.set(tPos);
    updateGrabVisuals();
  }

  function getGarmentScreenPoint(): { x: number; y: number } | null {
    if (!garmentData || liveGarmentPos.length === 0) return null;
    const v = garmentData.demoGrabVertex;
    const p = new THREE.Vector3(
      liveGarmentPos[v * 3],
      liveGarmentPos[v * 3 + 1],
      liveGarmentPos[v * 3 + 2],
    );
    p.project(camera);
    const rect = renderer.domElement.getBoundingClientRect();
    return {
      x: rect.left + (p.x * 0.5 + 0.5) * rect.width,
      y: rect.top + (-p.y * 0.5 + 0.5) * rect.height,
    };
  }

  // Main render & physics loop (zero per-frame heap allocations)
  let lastFrameMs = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let hudTick = 0;

  function frame(now: number): void {
    requestAnimationFrame(frame);
    const dt = Math.min((now - lastFrameMs) / 1000, 0.05);
    lastFrameMs = now;

    if (!paused) {
      breathTime += dt;
      figure.evaluatePose(breathTime, breathEnabled, torsoTargetScratch, boundaryTargetScratch);
      torsoBody.setTargetPositions(torsoTargetScratch);
      torsoBody.setPinTargets(figure.boundaryVertices, boundaryTargetScratch);
      advanceAutoDemo(dt);
      syncGroup.advanceAndSync(dt);

      garmentStream?.scheduleReadback();
      torsoStream.scheduleReadback();
    }

    garmentStream?.consumeLatest(liveGarmentPos);
    const torsoUpdated = torsoStream.consumeLatest(liveTorsoPos);
    if (activeGrab) updateGrabVisuals();

    controls.update();
    renderer.render(scene, camera);

    fpsAccum += dt;
    fpsFrames++;
    hudTick++;
    if (fpsAccum >= 0.4) {
      const fps = Math.round(fpsFrames / fpsAccum);
      const stats = world.getStats();
      statsEl.textContent = `${fps} fps · ${stats.vertexCount.toLocaleString()} verts · WebGPU`;
      fpsAccum = 0;
      fpsFrames = 0;
    }
    if (torsoUpdated || hudTick % 12 === 0) {
      const m = computeLiveMetricsFromArrays();
      mMaxEl.textContent = `${m.maxMm.toFixed(1)} mm`;
      mVertsEl.textContent = `${m.indentedVerts} verts`;
    }
  }

  // Expose clean inspection & Playwright verification hook
  (window as unknown as Record<string, unknown>).__contour = {
    ready: true,
    get simTime() { return world.getStats().simTime; },
    get stepCount() { return world.getStats().stepCount; },
    get torsoVertCount() { return torsoBody.vertexCount; },
    get garmentVertCount() { return garmentBody?.vertexCount ?? 0; },
    get garmentPinnedCount() { return garmentData?.pinnedVertices.length ?? 0; },
    get garmentAttachmentCount() { return attachments.length; },
    get style() { return currentStyle; },
    setCameraView: (pos: [number, number, number], target: [number, number, number]) => {
      camera.position.set(pos[0], pos[1], pos[2]);
      controls.target.set(target[0], target[1], target[2]);
      controls.update();
      renderer.render(scene, camera);
    },
    get grabbing() { return activeGrab !== null; },
    gpuErrors,
    get nanEvents() { return nanEvents; },
    bindingModes: () => [torsoBinding.mode, garmentBinding?.mode ?? 'none'],
    setDeformable: (on: boolean) => applyDeformableMode(on),
    setView: (view: InspectionView) => applyInspectionView(view),
    setGarment: (style: GarmentStyle) => mountGarment(style),
    setRegularization: (mode: AnimatedBodyRegularization) => {
      currentReg = mode;
      torsoBody.setRegularization(mode);
      for (const b of regBtns) b.classList.toggle('on', b.dataset.reg === mode);
    },
    setFirmness: (k: number) => {
      userTissueFirmness = k;
      skinStiffInput.value = String(k);
      stiffOut.textContent = `${k} N/m`;
      if (deformableEnabled) torsoBody.setTargetStiffness(k);
    },
    setPaused: (p: boolean) => {
      paused = p;
      pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    },
    startPullDemo,
    releaseGrab,
    pullAtWorldDelta: async (
      startY: number,
      delta: [number, number, number],
      substeps = 120,
      bypassTargetClamp = false,
      startX = 0.04,
      frontOnly = true,
    ) => {
      if (!garmentBody || !garmentData) return null;
      const gPos = await garmentBody.readPositions();
      liveGarmentPos.set(gPos);
      // Pick closest non-pinned vertex near (startX, startY)
      let bestV = garmentData.demoGrabVertex;
      let bestScore = Infinity;
      for (let v = 0; v < garmentBody.vertexCount; v++) {
        if (garmentData.pinnedSet.has(v)) continue;
        const vx = gPos[v * 3], vy = gPos[v * 3 + 1], vz = gPos[v * 3 + 2];
        if (frontOnly && vz < 0.01) continue;
        const sc = Math.abs(vy - startY) * 2.0 + Math.abs(vx - startX);
        if (sc < bestScore) { bestScore = sc; bestV = v; }
      }
      const orig = new THREE.Vector3(gPos[bestV * 3], gPos[bestV * 3 + 1], gPos[bestV * 3 + 2]);
      startHandfulGrab(bestV, orig, false);
      const tgt = new THREE.Vector3(orig.x + delta[0], orig.y + delta[1], orig.z + delta[2]);
      if (bypassTargetClamp && activeGrab) {
        for (let i = 0; i < activeGrab.handles.length; i++) {
          activeGrab.handles[i].setTarget([
            tgt.x + activeGrab.offsets[i * 3],
            tgt.y + activeGrab.offsets[i * 3 + 1],
            tgt.z + activeGrab.offsets[i * 3 + 2],
          ]);
        }
      } else {
        setGrabWorldTarget(tgt);
      }
      await stepFixed(substeps);
      const grabbedVertexMoveMm = Math.hypot(
        liveGarmentPos[bestV * 3] - orig.x,
        liveGarmentPos[bestV * 3 + 1] - orig.y,
        liveGarmentPos[bestV * 3 + 2] - orig.z,
      ) * 1000;
      // Locate peak body deformation vertex for exact spatial diagnostics
      const bodyTgt = figure.currentTargets;
      let worstBodyIdx = 0;
      let worstBodyD = 0;
      for (let i = 0; i < torsoBody.vertexCount; i++) {
        const o = i * 3;
        const d = Math.hypot(liveTorsoPos[o] - bodyTgt[o], liveTorsoPos[o + 1] - bodyTgt[o + 1], liveTorsoPos[o + 2] - bodyTgt[o + 2]);
        if (d > worstBodyD) { worstBodyD = d; worstBodyIdx = i; }
      }
      const wo = worstBodyIdx * 3;
      const worstBody = {
        idx: worstBodyIdx,
        devMm: worstBodyD * 1000,
        pos: [liveTorsoPos[wo], liveTorsoPos[wo + 1], liveTorsoPos[wo + 2]] as [number, number, number],
        tgt: [bodyTgt[wo], bodyTgt[wo + 1], bodyTgt[wo + 2]] as [number, number, number],
      };
      const [pen, metrics, diag] = await Promise.all([
        checkPenetration(),
        torsoBody.readDeformationMetrics(),
        world.readDiagnostics(),
      ]);
      return { pen, metrics, diag, grabbedVertex: bestV, grabbedVertexMoveMm, worstBody };
    },
    getGarmentScreenPoint,
    stepFixed,
    readMetrics: (): Promise<AnimatedBodyMetrics> => torsoBody.readDeformationMetrics(),
    checkPenetration,
    diagnostics: () => world.readDiagnostics(),
    reset: () => mountGarment(currentStyle),
    renderNow: () => {
      const m = computeLiveMetricsFromArrays();
      mMaxEl.textContent = `${m.maxMm.toFixed(1)} mm`;
      mVertsEl.textContent = `${m.indentedVerts} verts`;
      controls.update();
      renderer.render(scene, camera);
    },
  };

  // Fade out loading veil once first frame renders
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(() => veilEl.classList.add('gone'));
  requestAnimationFrame(frame);
}

boot().catch((err) => {
  showFatalError(`Unexpected error: ${(err as Error).message}`);
});
