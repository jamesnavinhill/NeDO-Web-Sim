/**
 * Bright sunlit architectural fitting studio for Contour.
 *
 * Designed specifically for anatomical soft-tissue relief readability:
 * warm limestone plaster cyclorama, fluted travertine fitting plinth,
 * procedural sunlit studio skylight PMREM, and raking 3-point key/fill/rim
 * lighting so every millimeter of garment-induced body indentation casts
 * crisp, natural sculptural shadows.
 */
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const PLINTH_TOP_Y = 0.08;

export interface FittingRoom {
  readonly renderer: THREE.WebGPURenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  readonly device: GPUDevice;
  resize(): void;
  dispose(): void;
}

function createTravertineTexture(): { map: THREE.CanvasTexture; roughnessMap: THREE.CanvasTexture } {
  const size = 512;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const colCtx = colCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const roughCtx = roughCanvas.getContext('2d')!;

  // Base warm limestone-travertine tone
  colCtx.fillStyle = '#ddd4c7';
  colCtx.fillRect(0, 0, size, size);
  roughCtx.fillStyle = '#b4b4b4';
  roughCtx.fillRect(0, 0, size, size);

  // Subtle horizontal geological bands + porous flecks
  let seed = 4219;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let y = 0; y < size; y++) {
    const band =
      Math.sin((y / size) * Math.PI * 10) * 4 +
      Math.sin((y / size) * Math.PI * 26 + 1.4) * 2.5 +
      (rand() - 0.5) * 3;
    const r = Math.min(255, Math.max(0, Math.round(221 + band)));
    const g = Math.min(255, Math.max(0, Math.round(212 + band * 0.95)));
    const b = Math.min(255, Math.max(0, Math.round(199 + band * 0.88)));
    colCtx.fillStyle = `rgb(${r},${g},${b})`;
    colCtx.fillRect(0, y, size, 1);

    const rv = Math.min(255, Math.max(120, Math.round(178 - band * 3)));
    roughCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
    roughCtx.fillRect(0, y, size, 1);
  }

  for (let i = 0; i < 420; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const w = 6 + rand() * 34;
    const h = 1 + rand() * 2.4;
    const dark = rand() > 0.35;
    colCtx.fillStyle = dark ? 'rgba(176, 165, 150, 0.22)' : 'rgba(244, 239, 231, 0.26)';
    colCtx.fillRect(x, y, w, h);
    roughCtx.fillStyle = dark ? 'rgba(225, 225, 225, 0.3)' : 'rgba(135, 135, 135, 0.25)';
    roughCtx.fillRect(x, y, w, h);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(4, 4);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(4, 4);
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.anisotropy = 8;

  return { map, roughnessMap };
}

function buildAtelierEnvironment(renderer: THREE.WebGPURenderer): THREE.Texture {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0xe6dfd5);

  const mkPanel = (
    w: number,
    h: number,
    colorHex: number,
    intensity: number,
    pos: [number, number, number],
    lookAt: [number, number, number],
  ) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorHex).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(pos[0], pos[1], pos[2]);
    m.lookAt(lookAt[0], lookAt[1], lookAt[2]);
    envScene.add(m);
    return { geo, mat };
  };

  const parts = [
    // Warm sunlit gallery skylight
    mkPanel(6.5, 6.5, 0xfff6ea, 2.2, [0.4, 5.5, 0.8], [0, 1.0, 0]),
    // Tall north-east atelier softbox window (raking highlight)
    mkPanel(3.4, 5.2, 0xfff1dc, 2.8, [4.6, 2.4, 3.2], [0, 1.1, 0]),
    // Cool sky window opposite side for sculptural depth
    mkPanel(3.8, 4.6, 0xc8dff4, 1.5, [-5.0, 2.1, 2.0], [0, 1.1, 0]),
    // Crisp rear rim strip separating figure silhouette
    mkPanel(4.2, 3.2, 0xfff5e8, 2.1, [-1.5, 2.8, -4.8], [0, 1.1, 0]),
    // Warm stone floor bounce
    mkPanel(10, 10, 0xd4c8b8, 0.85, [0, -2.5, 0], [0, 1.0, 0]),
  ];

  const pmrem = new THREE.PMREMGenerator(renderer);
  const rt = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  for (const p of parts) {
    p.geo.dispose();
    p.mat.dispose();
  }
  return rt.texture;
}

export async function createFittingRoom(): Promise<FittingRoom> {
  const renderer = new THREE.WebGPURenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  document.body.appendChild(renderer.domElement);

  await renderer.init();

  const backend = (renderer as unknown as { backend?: { device?: GPUDevice } }).backend;
  const device = backend?.device;
  if (!device) {
    renderer.dispose();
    renderer.domElement.remove();
    throw new Error('WebGPU device unavailable on Three.js WebGPURenderer.');
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe6dfd6);
  scene.fog = new THREE.Fog(0xe6dfd6, 6.2, 16.0);

  const envMap = buildAtelierEnvironment(renderer);
  scene.environment = envMap;
  scene.environmentIntensity = 0.72;

  // Editorial 3/4 portrait camera: frames full head with clean headroom, shoulders, fitted bodice,
  // waist & upper thighs shifted slightly left of center for clean HUD breathing room.
  const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.05, 40);
  camera.position.set(0.42, 1.26, 2.12);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.target.set(0.12, 1.16, 0.0);
  controls.minDistance = 0.65;
  controls.maxDistance = 3.6;
  controls.minPolarAngle = 0.22;
  controls.maxPolarAngle = Math.PI * 0.56;
  controls.update();

  // Lighting: raking warm side-key + cool fill + clean rim for anatomical shadow relief
  const hemi = new THREE.HemisphereLight(0xfaf4ec, 0xc4b7a7, 0.48);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xfff0da, 2.75);
  keyLight.position.set(2.75, 2.65, 1.85);
  keyLight.target.position.set(0, 1.05, 0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.8;
  keyLight.shadow.camera.far = 8.5;
  keyLight.shadow.camera.left = -1.15;
  keyLight.shadow.camera.right = 1.15;
  keyLight.shadow.camera.top = 1.35;
  keyLight.shadow.camera.bottom = -1.15;
  keyLight.shadow.bias = -0.00035;
  keyLight.shadow.normalBias = 0.008;
  scene.add(keyLight);
  scene.add(keyLight.target);

  const fillLight = new THREE.DirectionalLight(0xc9def5, 0.88);
  fillLight.position.set(-2.8, 1.85, 1.4);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xfff6ea, 1.25);
  rimLight.position.set(-1.3, 2.35, -2.6);
  scene.add(rimLight);

  // Subtle architectural gallery floor + curved plaster backdrop + travertine plinth
  const trav = createTravertineTexture();
  const disposables: Array<{ dispose(): void }> = [trav.map, trav.roughnessMap, envMap];

  const floorGeo = new THREE.CircleGeometry(14, 72);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0xe3dcd1,
    map: trav.map,
    roughnessMap: trav.roughnessMap,
    roughness: 0.86,
    metalness: 0.02,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI * 0.5;
  floor.receiveShadow = true;
  scene.add(floor);
  disposables.push(floorGeo, floorMat);

  // Fluted circular travertine fitting plinth
  const plinthGeo = new THREE.CylinderGeometry(0.58, 0.61, PLINTH_TOP_Y, 72);
  const plinthMat = new THREE.MeshStandardMaterial({
    color: 0xe7dfd4,
    map: trav.map,
    roughnessMap: trav.roughnessMap,
    roughness: 0.78,
    metalness: 0.03,
  });
  const plinth = new THREE.Mesh(plinthGeo, plinthMat);
  plinth.position.y = PLINTH_TOP_Y * 0.5;
  plinth.castShadow = true;
  plinth.receiveShadow = true;
  scene.add(plinth);
  disposables.push(plinthGeo, plinthMat);

  // Hairline brushed-bronze inlay ring around plinth edge
  const ringGeo = new THREE.TorusGeometry(0.578, 0.0042, 12, 96);
  const ringMat = new THREE.MeshStandardMaterial({
    color: 0x9b7f5e,
    roughness: 0.34,
    metalness: 0.82,
  });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.rotation.x = Math.PI * 0.5;
  ring.position.y = PLINTH_TOP_Y + 0.001;
  scene.add(ring);
  disposables.push(ringGeo, ringMat);

  // Architectural fluted plaster gallery column softly framed in far background left
  const archGeo = new THREE.CylinderGeometry(0.32, 0.32, 4.6, 24);
  const archMat = new THREE.MeshStandardMaterial({
    color: 0xdfd7cb,
    roughness: 0.92,
    metalness: 0.0,
  });
  const colBack = new THREE.Mesh(archGeo, archMat);
  colBack.position.set(-2.65, 2.3, -3.1);
  colBack.receiveShadow = true;
  scene.add(colBack);
  disposables.push(archGeo, archMat);

  function resize(): void {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }

  return {
    renderer,
    scene,
    camera,
    controls,
    device,
    resize,
    dispose() {
      controls.dispose();
      for (const d of disposables) d.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
