/**
 * Contour — Deformable Animated Character Body showcase (`v0.7.0` headline feature).
 *
 * A pre-cinched burgundy couture obi-corset & flowing hip sash co-simulated with a
 * yielding animated dancer torso (`world.addAnimatedBody` + `world.addSurfaceAttachment`).
 * Clothing genuinely deforms the character's animated surface in return, with live A/B
 * Deformable vs Rigid toggle, real-time GPU TSL indentation heatmap, and interactive grab.
 */
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  createWorld,
  type AnimatedBodyRegularization,
  type GrabHandle,
} from '../../src/index.ts';
import {
  createThreeBinding,
  createThreeSyncGroup,
  getWebGPUDevice,
} from '../../src/three/index.ts';
import { createStudioEnvironment, PLATFORM_TOP_Y } from '../dancer/studio.ts';
import { DANCE_CLIPS, loadDancer } from '../dancer/dancer.ts';
import { extractDeformableTorso } from './torsoExtractor.ts';
import { createCoutureCorset } from './corsetGeometry.ts';

const HERO_FOV = 34;
const MAX_PIXEL_BUDGET = 3_800_000;
const FIXED_DT = 1 / 180;
const RIGID_STIFFNESS = 1_000_000;

function computeSafeDPR(width: number, height: number): number {
  const baseDpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const pixels = width * height * baseDpr * baseDpr;
  if (pixels <= MAX_PIXEL_BUDGET || width <= 0 || height <= 0) return baseDpr;
  return Math.max(1.0, Math.sqrt(MAX_PIXEL_BUDGET / (width * height)));
}

async function init(): Promise<void> {
  const veil = document.getElementById('veil') as HTMLDivElement;
  const panelMsg = document.getElementById('panel-msg') as HTMLParagraphElement;
  const statusEl = document.getElementById('status') as HTMLSpanElement;
  const statsEl = document.getElementById('stats') as HTMLDivElement;
  const maxIndentEl = document.getElementById('m-max') as HTMLElement;
  const meanIndentEl = document.getElementById('m-mean') as HTMLElement;

  const modeDeformBtn = document.getElementById('mode-deform') as HTMLButtonElement;
  const modeRigidBtn = document.getElementById('mode-rigid') as HTMLButtonElement;
  const viewStudioBtn = document.getElementById('view-studio') as HTMLButtonElement;
  const viewHeatBtn = document.getElementById('view-heat') as HTMLButtonElement;
  const skinStiffInput = document.getElementById('skin-stiff') as HTMLInputElement;
  const stiffOut = document.getElementById('stiff-out') as HTMLOutputElement;
  const beltTensionInput = document.getElementById('belt-tension') as HTMLInputElement;
  const tensionOut = document.getElementById('tension-out') as HTMLOutputElement;
  const regButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.reg-btn'));
  const danceButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.dance-btn'));
  const camWaistBtn = document.getElementById('cam-waist') as HTMLButtonElement;
  const camFullBtn = document.getElementById('cam-full') as HTMLButtonElement;
  const resetBtn = document.getElementById('reset') as HTMLButtonElement;
  const pauseBtn = document.getElementById('pause') as HTMLButtonElement;

  const setStatus = (text: string) => {
    statusEl.textContent = text;
    statusEl.classList.toggle('show', text.length > 0);
  };

  if (!navigator.gpu) {
    veil.classList.add('gone');
    panelMsg.hidden = false;
    panelMsg.textContent = 'WebGPU is unavailable in this browser (try Chrome, Edge, or Safari 26+).';
    return;
  }

  const renderer = new THREE.WebGPURenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const initW = window.innerWidth;
  const initH = window.innerHeight;
  renderer.setPixelRatio(computeSafeDPR(initW, initH));
  renderer.setSize(initW, initH);
  document.body.appendChild(renderer.domElement);
  await renderer.init();

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(HERO_FOV, initW / Math.max(1, initH), 0.08, 45);

  const WAIST_CAM_POS = new THREE.Vector3(0.56, PLATFORM_TOP_Y + 1.24, 2.04);
  const WAIST_CAM_TGT = new THREE.Vector3(0.0, PLATFORM_TOP_Y + 1.10, 0.0);
  const FULL_CAM_POS = new THREE.Vector3(0.75, PLATFORM_TOP_Y + 1.24, 4.45);
  const FULL_CAM_TGT = new THREE.Vector3(0.0, PLATFORM_TOP_Y + 0.88, 0.0);

  camera.position.copy(WAIST_CAM_POS);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(WAIST_CAM_TGT);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = true;
  controls.minDistance = 0.72;
  controls.maxDistance = 6.8;
  controls.minPolarAngle = 0.14;
  controls.maxPolarAngle = Math.PI * 0.492;
  controls.update();

  setStatus('Loading dancer & studio…');
  const studio = createStudioEnvironment(scene, renderer);
  const dancer = await loadDancer(scene);
  const torsoRig = extractDeformableTorso(dancer, scene);
  const corset = createCoutureCorset(torsoRig, scene);

  setStatus('Initializing NeDO WebGPU solver…');
  const sharedDevice = getWebGPUDevice(renderer);
  const gpuErrors: string[] = [];
  const onUncapturedError = (e: Event) => {
    const err = (e as GPUUncapturedErrorEvent).error;
    gpuErrors.push(err?.message ?? String(err));
  };
  if (sharedDevice) {
    sharedDevice.addEventListener('uncapturederror', onUncapturedError);
  }

  let skinStiffness = 180;
  let beltTriKe = 5500;
  let deformableMode = true;
  let regMode: AnimatedBodyRegularization = 'membrane';
  let heatmapOn = false;
  let stillPose = false;

  const world = await createWorld({
    device: sharedDevice ?? undefined,
    backend: 'webgpu',
    precision: 'auto',
    gravity: [0, -9.81, 0],
    fixedDt: FIXED_DT,
    solverIterations: 6,
    kinematicInterpolation: true,
    preloadPipelines: ['cloth', 'selfContact', 'animatedBody'],
    contact: {
      dat: true,
      datGamma: 0.85,
      selfContact: true,
      refreshMode: 'dat-exact',
      queryRadius: 0.014,
      clothContactRadius: 0.0025,
      clothContactStiffness: 1800,
      bodyContactRadius: 0.004,
      bodyContactStiffness: 6000,
      frictionEps: 0.015,
      filterRings: 1,
    },
  });

  let nanEvents = 0;
  world.on('nanDetected', () => {
    nanEvents++;
  });

  // 1. Deformable animated character torso (yielding skin!)
  const animBody = world.addAnimatedBody({
    positions: torsoRig.initialPositions,
    triangles: torsoRig.triangles,
    targetStiffness: skinStiffness,
    vertexStiffnessScale: torsoRig.vertexStiffnessScale,
    membraneStiffness: 650,
    regularization: regMode,
    friction: 0.65,
    contactRadius: 0.004,
    selfContact: false,
    label: 'dancer-torso',
  });

  // 2. Pre-cinched couture corset belt + trailing sash (cloth co-simulated with deformable torso!)
  const corsetBody = world.addCloth({
    positions: corset.restPositions,
    triangles: corset.triangles,
    material: {
      density: 0.24,
      triKe: beltTriKe,
      triKa: beltTriKe * 1.4,
      edgeKe: 6e-4,
      dampingRate: 2.8,
      strainDamping: 0.003,
      friction: 0.65,
      clothFriction: 0.45,
      contactRadius: 0.0025,
    },
    selfContact: true,
    label: 'couture-corset',
  });
  // Place corset at penetration-free +7 mm initial clearance while retaining pre-cinched rest shape
  corsetBody.reset(corset.initialPositions);

  // 3. Live surface attachments anchoring the corset waist seam onto the deformable torso
  for (const att of corset.attachments) {
    world.addSurfaceAttachment({
      body: corsetBody,
      vertexIndex: att.clothVertexIndex,
      surfaceBody: animBody,
      triangleIndex: att.triangleIndex,
      barycentric: att.barycentric,
      localOffset: att.localOffset,
      stiffness: 900,
      damping: 8,
    });
  }

  const torsoBinding = createThreeBinding({
    renderer,
    world,
    body: animBody,
    mesh: torsoRig.mesh,
    syncNormals: true,
    disableFrustumCulling: true,
  });
  const corsetBinding = createThreeBinding({
    renderer,
    world,
    body: corsetBody,
    mesh: corset.mesh,
    syncNormals: true,
    disableFrustumCulling: true,
  });
  const syncGroup = createThreeSyncGroup({
    renderer,
    world,
    bindings: [torsoBinding, corsetBinding],
  });

  // Compile Three.js WebGPU render pipelines before preroll so vertex GPUBuffers exist
  setStatus('Compiling WebGPU pipelines…');
  await renderer.compileAsync(scene, camera);
  renderer.render(scene, camera);

  // Reusable zero-alloc target position buffer for per-frame LBS skin evaluation
  const liveTargets = new Float32Array(torsoRig.initialPositions.length);
  torsoRig.evaluateTargets(liveTargets);

  const runPreroll = async (substeps = 60): Promise<void> => {
    setStatus('Cinching corset onto yielding torso…');
    torsoRig.evaluateTargets(liveTargets);
    animBody.setTargetPositions(liveTargets, { teleport: true });
    for (let s = 0; s < substeps; s += 6) {
      syncGroup.stepAndSync(Math.min(6, substeps - s));
    }
    if (sharedDevice) await sharedDevice.queue.onSubmittedWorkDone();
    setStatus('');
  };

  // Optional query params (?heatmap=1, ?mode=rigid, ?dance=still, ?cam=full)
  const params = new URLSearchParams(window.location.search);
  if (params.get('heatmap') === '1') {
    heatmapOn = true;
    torsoRig.heatmapMixUniform.value = 1.0;
    corset.setTranslucent(true);
    viewHeatBtn.classList.add('on');
    viewStudioBtn.classList.remove('on');
  }
  if (params.get('mode') === 'rigid') {
    deformableMode = false;
    animBody.setTargetStiffness(RIGID_STIFFNESS);
    modeRigidBtn.classList.add('on');
    modeDeformBtn.classList.remove('on');
  }
  if (params.get('cam') === 'full') {
    camera.position.copy(FULL_CAM_POS);
    controls.target.copy(FULL_CAM_TGT);
    controls.update();
    camFullBtn.classList.add('on');
    camWaistBtn.classList.remove('on');
  }
  const reqDance = params.get('dance');
  if (reqDance === 'still') {
    stillPose = true;
    for (const btn of danceButtons) btn.classList.toggle('on', btn.dataset.dance === 'still');
  } else if (reqDance && DANCE_CLIPS.some((c) => c.id === reqDance) && reqDance !== dancer.activeDanceId) {
    dancer.switchDance(reqDance, 0.0);
    for (const btn of danceButtons) btn.classList.toggle('on', btn.dataset.dance === reqDance);
  }

  await runPreroll(60);
  renderer.render(scene, camera);
  veil.classList.add('gone');

  // ── Interactive Controls ──────────────────────────────────────────────────

  let paused = false;
  let resetting = false;
  let disposed = false;

  const setDeformable = (enabled: boolean) => {
    deformableMode = enabled;
    modeDeformBtn.classList.toggle('on', enabled);
    modeRigidBtn.classList.toggle('on', !enabled);
    animBody.setTargetStiffness(enabled ? skinStiffness : RIGID_STIFFNESS);
  };
  modeDeformBtn.addEventListener('click', () => setDeformable(true));
  modeRigidBtn.addEventListener('click', () => setDeformable(false));

  const setHeatmap = (enabled: boolean) => {
    heatmapOn = enabled;
    torsoRig.heatmapMixUniform.value = enabled ? 1.0 : 0.0;
    corset.setTranslucent(enabled);
    viewHeatBtn.classList.toggle('on', enabled);
    viewStudioBtn.classList.toggle('on', !enabled);
  };
  viewStudioBtn.addEventListener('click', () => setHeatmap(false));
  viewHeatBtn.addEventListener('click', () => setHeatmap(true));

  skinStiffInput.addEventListener('input', () => {
    skinStiffness = Number(skinStiffInput.value);
    stiffOut.textContent = `${skinStiffness} N/m`;
    if (deformableMode) {
      animBody.setTargetStiffness(skinStiffness);
    }
  });

  beltTensionInput.addEventListener('input', () => {
    beltTriKe = Number(beltTensionInput.value);
    tensionOut.textContent = `${beltTriKe} N/m`;
    corsetBody.setMaterial({ triKe: beltTriKe, triKa: beltTriKe * 1.4 });
  });

  const setRegularization = (mode: AnimatedBodyRegularization) => {
    regMode = mode;
    animBody.setRegularization(mode);
    for (const btn of regButtons) {
      btn.classList.toggle('on', btn.dataset.reg === mode);
    }
  };
  for (const btn of regButtons) {
    btn.addEventListener('click', () => {
      const m = btn.dataset.reg as AnimatedBodyRegularization | undefined;
      if (m) setRegularization(m);
    });
  }

  const selectDance = (id: string) => {
    if (resetting) return;
    if (id === 'still') {
      stillPose = true;
    } else {
      stillPose = false;
      dancer.switchDance(id, 0.85);
    }
    for (const btn of danceButtons) {
      btn.classList.toggle('on', btn.dataset.dance === id);
    }
  };
  for (const btn of danceButtons) {
    btn.addEventListener('click', () => {
      const id = btn.dataset.dance;
      if (id) selectDance(id);
    });
  }

  // Smooth camera preset transitions
  let camAnimT = 1;
  const camFromPos = new THREE.Vector3();
  const camToPos = new THREE.Vector3();
  const camFromTgt = new THREE.Vector3();
  const camToTgt = new THREE.Vector3();

  const moveCameraTo = (pos: THREE.Vector3, tgt: THREE.Vector3, preset: 'waist' | 'full') => {
    camFromPos.copy(camera.position);
    camToPos.copy(pos);
    camFromTgt.copy(controls.target);
    camToTgt.copy(tgt);
    camAnimT = 0;
    camWaistBtn.classList.toggle('on', preset === 'waist');
    camFullBtn.classList.toggle('on', preset === 'full');
  };
  camWaistBtn.addEventListener('click', () => moveCameraTo(WAIST_CAM_POS, WAIST_CAM_TGT, 'waist'));
  camFullBtn.addEventListener('click', () => moveCameraTo(FULL_CAM_POS, FULL_CAM_TGT, 'full'));

  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.classList.toggle('on', paused);
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
  });

  const performReset = async (): Promise<void> => {
    if (resetting || disposed) return;
    resetting = true;
    try {
      releaseGrab();
      dancer.resetActiveDanceToStart();
      torsoRig.evaluateTargets(liveTargets);
      animBody.reset(liveTargets);
      animBody.setTargetPositions(liveTargets, { teleport: true });
      corsetBody.reset(corset.initialPositions);
      await runPreroll(60);
      if (!disposed) renderer.render(scene, camera);
    } finally {
      resetting = false;
    }
  };
  resetBtn.addEventListener('click', () => {
    void performReset();
  });

  // ── Interactive Pointer Grab on Corset & Sash ──────────────────────────────
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const grabPlane = new THREE.Plane();
  const grabHit = new THREE.Vector3();
  const camDir = new THREE.Vector3();
  let activeGrab: GrabHandle | null = null;
  let cachedCorsetPos = new Float32Array(corset.initialPositions);

  const releaseGrab = () => {
    if (activeGrab) {
      activeGrab.release();
      activeGrab = null;
    }
    controls.enabled = true;
    document.body.classList.remove('grabbing');
  };

  const dom = renderer.domElement;
  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0 || disposed || resetting) return;
    const rect = dom.getBoundingClientRect();
    ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);

    // Quick CPU nearest-ray-vertex pick against cached corset snapshot
    const orig = raycaster.ray.origin;
    const dir = raycaster.ray.direction;
    let bestV = -1;
    let bestRayDistSq = 0.045 * 0.045;
    let bestT = Infinity;
    const nV = cachedCorsetPos.length / 3;
    for (let i = 0; i < nV; i++) {
      const vx = cachedCorsetPos[i * 3];
      const vy = cachedCorsetPos[i * 3 + 1];
      const vz = cachedCorsetPos[i * 3 + 2];
      const dx = vx - orig.x;
      const dy = vy - orig.y;
      const dz = vz - orig.z;
      const t = dx * dir.x + dy * dir.y + dz * dir.z;
      if (t <= 0) continue;
      const px = orig.x + dir.x * t - vx;
      const py = orig.y + dir.y * t - vy;
      const pz = orig.z + dir.z * t - vz;
      const dSq = px * px + py * py + pz * pz;
      if (dSq < bestRayDistSq && t < bestT) {
        bestRayDistSq = dSq;
        bestT = t;
        bestV = i;
      }
    }
    if (bestV < 0) return;

    const gx = cachedCorsetPos[bestV * 3];
    const gy = cachedCorsetPos[bestV * 3 + 1];
    const gz = cachedCorsetPos[bestV * 3 + 2];
    camera.getWorldDirection(camDir);
    grabPlane.setFromNormalAndCoplanarPoint(camDir, grabHit.set(gx, gy, gz));
    activeGrab = corsetBody.grab(bestV, [gx, gy, gz], {
      radius: 0.055,
      stiffness: 420,
      maxForce: 35,
      damping: 6,
    });
    controls.enabled = false;
    document.body.classList.add('grabbing');
    dom.setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: PointerEvent) => {
    if (!activeGrab) return;
    const rect = dom.getBoundingClientRect();
    ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    if (raycaster.ray.intersectPlane(grabPlane, grabHit)) {
      activeGrab.setTarget([grabHit.x, grabHit.y, grabHit.z]);
    }
  };

  dom.addEventListener('pointerdown', onPointerDown);
  dom.addEventListener('pointermove', onPointerMove);
  dom.addEventListener('pointerup', releaseGrab);
  dom.addEventListener('pointercancel', releaseGrab);

  // ── Resize & Dispose Lifecycle ────────────────────────────────────────────
  const onResize = () => {
    if (disposed) return;
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (w <= 0 || h <= 0) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(computeSafeDPR(w, h));
    renderer.setSize(w, h);
  };
  window.addEventListener('resize', onResize);

  const disposeAll = () => {
    if (disposed) return;
    disposed = true;
    releaseGrab();
    window.removeEventListener('resize', onResize);
    window.removeEventListener('pagehide', disposeAll);
    sharedDevice?.removeEventListener('uncapturederror', onUncapturedError);
    dom.removeEventListener('pointerdown', onPointerDown);
    dom.removeEventListener('pointermove', onPointerMove);
    dom.removeEventListener('pointerup', releaseGrab);
    dom.removeEventListener('pointercancel', releaseGrab);
    renderer.setAnimationLoop(null);
    syncGroup.dispose();
    world.dispose();
    corset.dispose();
    torsoRig.dispose();
    dancer.dispose();
    controls.dispose();
    studio.dispose();
    renderer.dispose();
  };

  // ── Simulation Step Helper ────────────────────────────────────────────────
  let accumSec = 0;
  const stepFrame = (frameDt: number) => {
    if (!stillPose) {
      dancer.stepAnimation(frameDt);
    }
    torsoRig.evaluateTargets(liveTargets);
    animBody.setTargetPositions(liveTargets);
    accumSec += frameDt;
    const maxStep = 6 * FIXED_DT;
    if (accumSec > maxStep) accumSec = maxStep;
    const nSub = Math.floor(accumSec / FIXED_DT);
    if (nSub > 0) {
      accumSec -= nSub * FIXED_DT;
      syncGroup.stepAndSync(nSub);
    }
  };

  // ── Structured Test & Inspection Hook ────────────────────────────────────
  (window as unknown as { __contour: unknown }).__contour = {
    ready: true,
    get simTime() { return world.simTime; },
    get stepCount() { return world.stepCount; },
    get gpuErrors() { return gpuErrors.slice(); },
    get nanEvents() { return nanEvents; },
    get deformableMode() { return deformableMode; },
    get heatmapOn() { return heatmapOn; },
    get torsoVertCount() { return animBody.vertexCount; },
    get corsetVertCount() { return corsetBody.vertexCount; },
    bindingModes: () => [torsoBinding.mode, corsetBinding.mode],
    setDeformable,
    setHeatmap,
    setRegularization,
    setSkinStiffness: (k: number) => {
      skinStiffness = k;
      skinStiffInput.value = String(k);
      stiffOut.textContent = `${k} N/m`;
      if (deformableMode) animBody.setTargetStiffness(k);
    },
    setBeltTension: (k: number) => {
      beltTriKe = k;
      beltTensionInput.value = String(k);
      tensionOut.textContent = `${k} N/m`;
      corsetBody.setMaterial({ triKe: k, triKa: k * 1.4 });
    },
    selectDance,
    setPaused: (p: boolean) => {
      paused = p;
      pauseBtn.classList.toggle('on', paused);
      pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    },
    stepFixed: async (substeps: number) => {
      for (let s = 0; s < substeps; s += 3) {
        const batch = Math.min(3, substeps - s);
        if (!stillPose) dancer.stepAnimation(batch * FIXED_DT);
        torsoRig.evaluateTargets(liveTargets);
        animBody.setTargetPositions(liveTargets);
        syncGroup.stepAndSync(batch);
      }
      if (sharedDevice) await sharedDevice.queue.onSubmittedWorkDone();
    },
    readMetrics: () => animBody.readDeformationMetrics(),
    diagnostics: () => world.readDiagnostics(),
    reset: () => performReset(),
    renderNow: () => renderer.render(scene, camera),
    cleanup: () => disposeAll(),
  };

  // ── Animation Loop + Low-Rate Non-Blocking Metrics Poll ───────────────────
  const frameTimestamps: number[] = [];
  let lastFpsPaint = 0;
  let lastMetricsPoll = 0;
  let metricsPollBusy = false;
  let lastNow = performance.now();

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const frameDt = Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
    lastNow = now;

    if (!paused && !resetting && frameDt > 0) {
      stepFrame(frameDt);
    }

    if (camAnimT < 1) {
      camAnimT = Math.min(1, camAnimT + frameDt * 2.4);
      const ease = 1 - Math.pow(1 - camAnimT, 3);
      camera.position.lerpVectors(camFromPos, camToPos, ease);
      controls.target.lerpVectors(camFromTgt, camToTgt, ease);
    }

    controls.update();
    renderer.render(scene, camera);

    frameTimestamps.push(now);
    const cutoff = now - 500;
    while (frameTimestamps.length > 0 && frameTimestamps[0] < cutoff) frameTimestamps.shift();
    if (now - lastFpsPaint >= 250 && frameTimestamps.length >= 2) {
      lastFpsPaint = now;
      const spanMs = frameTimestamps[frameTimestamps.length - 1] - frameTimestamps[0];
      const fps = spanMs > 0 ? Math.round(((frameTimestamps.length - 1) * 1000) / spanMs) : 0;
      const totalV = animBody.vertexCount + corsetBody.vertexCount;
      statsEl.textContent = `${fps} fps · ${totalV.toLocaleString()} verts · ${deformableMode ? 'deformable' : 'rigid'} body`;
    }

    if (!metricsPollBusy && !disposed && now - lastMetricsPoll >= 320) {
      lastMetricsPoll = now;
      metricsPollBusy = true;
      void Promise.all([animBody.readDeformationMetrics(), corsetBody.readPositions(cachedCorsetPos)])
        .then(([m]) => {
          if (!disposed) {
            maxIndentEl.textContent = `${(m.maxDeviationM * 1000).toFixed(1)} mm`;
            meanIndentEl.textContent = `${(m.meanDeviationM * 1000).toFixed(2)} mm`;
          }
        })
        .catch(() => {})
        .finally(() => {
          metricsPollBusy = false;
        });
    }
  });

  window.addEventListener('pagehide', disposeAll);
}

init().catch((err) => {
  const veil = document.getElementById('veil');
  veil?.classList.add('gone');
  const msg = document.getElementById('panel-msg');
  if (msg) {
    msg.hidden = false;
    msg.textContent = err instanceof Error ? err.message : String(err);
  }
  console.error('[contour]', err);
});
