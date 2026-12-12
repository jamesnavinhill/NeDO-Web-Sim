import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim Three.js, WebGL & dynamic lifecycle integration', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('syncs interleaved meshes through GPU-direct and WebGL readback without touching UVs', async ({ page }) => {
    const result = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;
      const gpu = new THREE_GPU.WebGPURenderer({ canvas: document.querySelector<HTMLCanvasElement>('#canvas-webgpu')! });
      await gpu.init();
      const gl = new THREE.WebGLRenderer({ canvas: document.querySelector<HTMLCanvasElement>('#canvas-webgl')! });
      const world = await Nedo.createWorld({ device: NedoThree.getWebGPUDevice(gpu)!, gravity: [0, 0, 0] });
      const device = world.device!;
      const gpuErrors: string[] = [];
      device.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      try {
        const grid = Nedo.createClothGrid({ segmentsX: 1, segmentsY: 1 });
        const cloth = world.addCloth({ positions: grid.positions, triangles: grid.triangles });
        const moved = grid.positions.map((v, i) => v + (i % 3 === 0 ? 2 : 0));
        const samples: Array<{ mode: string; positions: number[]; normals: number[]; uvIntact: boolean }> = [];
        for (const renderer of [gpu, gl]) {
          const data = new THREE.InterleavedBuffer(new Float32Array(grid.vertexCount * 8), 8);
          const p = new THREE.InterleavedBufferAttribute(data, 3, 0);
          const n = new THREE.InterleavedBufferAttribute(data, 3, 3);
          const uv = new THREE.InterleavedBufferAttribute(data, 2, 6);
          for (let i = 0; i < grid.vertexCount; i++) {
            p.setXYZ(i, grid.positions[i * 3], grid.positions[i * 3 + 1], grid.positions[i * 3 + 2]);
            n.setXYZ(i, 0, 1, 0);
            uv.setXY(i, grid.uvs[i * 2], grid.uvs[i * 2 + 1]);
          }
          const original = data.array.slice();
          const geometry = new THREE.BufferGeometry();
          geometry.setIndex(new THREE.BufferAttribute(grid.triangles, 1));
          geometry.setAttribute('position', p);
          geometry.setAttribute('normal', n);
          geometry.setAttribute('uv', uv);
          const material = new THREE.MeshBasicMaterial();
          const binding = NedoThree.createThreeBinding({ renderer, world, body: cloth, mesh: new THREE.Mesh(geometry, material) });
          try {
            cloth.reset(moved);
            binding.update();
            let positions: number[], normals: number[];
            if (renderer === gpu) {
              const buffers = binding.getGpuBuffers();
              if (!buffers?.normal) throw new Error('Expected packed GPU position/normal buffers');
              const bytes = moved.byteLength;
              const staging = device.createBuffer({ size: 2 * bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
              try {
                const encoder = device.createCommandEncoder();
                encoder.copyBufferToBuffer(buffers.position, 0, staging, 0, bytes);
                encoder.copyBufferToBuffer(buffers.normal, 0, staging, bytes, bytes);
                device.queue.submit([encoder.finish()]);
                await staging.mapAsync(GPUMapMode.READ);
                const values = new Float32Array(staging.getMappedRange());
                positions = Array.from(values.subarray(0, moved.length));
                normals = Array.from(values.subarray(moved.length));
              } finally {
                staging.destroy();
              }
            } else {
              const dst = geometry.getAttribute('position');
              const deadline = performance.now() + 5000;
              while (dst.getX(0) !== moved[0] && performance.now() < deadline) {
                await new Promise<void>(resolve => setTimeout(resolve, 5));
                binding.update();
              }
              positions = [];
              normals = [];
              const norm = geometry.getAttribute('normal');
              for (let i = 0; i < grid.vertexCount; i++) {
                positions.push(dst.getX(i), dst.getY(i), dst.getZ(i));
                normals.push(norm.getX(i), norm.getY(i), norm.getZ(i));
              }
            }
            samples.push({
              mode: binding.mode, positions, normals,
              uvIntact: geometry.getAttribute('uv') === uv && data.array.every((v, i) => v === original[i]),
            });
          } finally {
            binding.dispose();
            geometry.dispose();
            material.dispose();
          }
        }
        return { samples, expected: Array.from(moved), gpuErrors };
      } finally {
        world.dispose();
        gpu.dispose();
        gl.dispose();
      }
    });
    expect(result.gpuErrors).toEqual([]);
    expect(result.samples.map(s => s.mode)).toEqual(['webgpu-direct', 'webgl-async-ring']);
    for (const s of result.samples) {
      expect(s.uvIntact).toBe(true);
      expect(s.positions).toEqual(result.expected);
      for (let i = 0; i < s.normals.length; i++) expect(s.normals[i]).toBeCloseTo(i % 3 === 1 ? 1 : 0, 6);
    }
  });

  test('welded seam normals agree between CPU and WebGL readback bindings', async ({ page }) => {
    const result = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE } = window.__nedoHarness;
      const cpu = await Nedo.createWorld({ backend: 'cpu-ref' });
      const gpu = await Nedo.createWorld({ backend: 'webgpu' });
      const renderer = new THREE.WebGLRenderer({ canvas: document.querySelector<HTMLCanvasElement>('#canvas-webgl')! });
      try {
        const sample = async (world: typeof cpu) => {
          const corners = new Float32Array([0, 0, 0, 2, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0.5]);
          const triangles = new Uint32Array([0, 1, 2, 3, 4, 5]);
          const { simPositions, simTriangles, renderToSim } = Nedo.weldSurfaceMesh(corners, triangles);
          const body = world.addCloth({ positions: simPositions, triangles: simTriangles });
          const geometry = NedoThree.createGeometryFromCloth(corners, triangles);
          const material = new THREE.MeshBasicMaterial();
          const mesh = new THREE.Mesh(geometry, material);
          const b = NedoThree.createThreeBinding({ renderer, world, body, mesh, renderToSim });
          try {
            // A sentinel in the visual buffer distinguishes a pending snapshot from an applied one.
            geometry.getAttribute('position').setX(0, -100);
            const deadline = performance.now() + 5000;
            do {
              b.update();
              if (geometry.getAttribute('position').getX(0) === 0) {
                return Array.from(geometry.getAttribute('normal').array);
              }
              await new Promise<void>(resolve => setTimeout(resolve, 5));
            } while (performance.now() < deadline);
            throw new Error('Binding did not apply the snapshot');
          } finally {
            b.dispose();
            geometry.dispose();
            material.dispose();
          }
        };
        return { cpu: await sample(cpu), webgl: await sample(gpu) };
      } finally {
        renderer.dispose();
        cpu.dispose();
        gpu.dispose();
      }
    });
    expect(result.webgl[1]).toBeCloseTo(1 / Math.sqrt(5), 6);
    expect(result.webgl[2]).toBeCloseTo(2 / Math.sqrt(5), 6);
    expect(result.cpu).toHaveLength(result.webgl.length);
    for (let i = 0; i < result.cpu.length; i++) expect(result.cpu[i]).toBeCloseTo(result.webgl[i], 6);
  });

  test('rejects fractional counts consistently in WebGPU step, encode and Three sync', async ({ page }) => {
    const result = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE_GPU } = window.__nedoHarness;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas: document.querySelector<HTMLCanvasElement>('#canvas-webgpu')! });
      await renderer.init();
      const device = NedoThree.getWebGPUDevice(renderer)!;
      const world = await Nedo.createWorld({ device, fixedDt: 1 / 120 });
      const group = NedoThree.createThreeSyncGroup({ world, renderer });
      try {
        const grid = Nedo.createClothGrid({ segmentsX: 1, segmentsY: 1 });
        world.addCloth({ positions: grid.positions, triangles: grid.triangles });
        const before = [world.stepCount, world.simTime];
        const attempts = [
          () => world.step(1.5),
          () => world.encodeStep(device.createCommandEncoder(), 1.5),
          () => group.stepAndSync(1.5),
        ];
        const rejected = attempts.map(call => {
          try { call(); return false; }
          catch (error) {
            if (!(error instanceof Nedo.ConfigValidationError)) throw error;
            return true;
          }
        });
        const afterInvalid = [world.stepCount, world.simTime];
        group.stepAndSync(0);
        const afterZero = world.stepCount;
        group.stepAndSync(2);
        await device.queue.onSubmittedWorkDone();
        return { rejected, before, afterInvalid, afterZero, count: world.stepCount, time: world.simTime };
      } finally {
        group.dispose();
        world.dispose();
        renderer.dispose();
      }
    });
    expect(result.rejected).toEqual([true, true, true]);
    expect(result.afterInvalid).toEqual(result.before);
    expect(result.afterZero).toBe(0);
    expect(result.count).toBe(2);
    expect(result.time).toBeCloseTo(1 / 60, 12);
  });

  test('advanceAndSync does not accumulate pre-spawn time in an empty WebGPU world', async ({ page }) => {
    const steps = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE_GPU } = window.__nedoHarness;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas: document.querySelector<HTMLCanvasElement>('#canvas-webgpu')! });
      await renderer.init();
      const device = NedoThree.getWebGPUDevice(renderer)!;
      const fixedDt = 1 / 120;
      const world = await Nedo.createWorld({ device, fixedDt, maxSubsteps: 2, overloadPolicy: 'slowdown' });
      const group = NedoThree.createThreeSyncGroup({ world, renderer });
      try {
        const idle = group.advanceAndSync(0.1);
        const grid = Nedo.createClothGrid({ segmentsX: 1, segmentsY: 1 });
        world.addCloth({ positions: grid.positions, triangles: grid.triangles });
        const firstHalf = group.advanceAndSync(fixedDt / 2);
        const secondHalf = group.advanceAndSync(fixedDt / 2);
        await device.queue.onSubmittedWorkDone();
        return [idle, firstHalf, secondHalf, world.stepCount];
      } finally {
        group.dispose();
        world.dispose();
        renderer.dispose();
      }
    });
    expect(steps).toEqual([0, 0, 1, 1]);
  });

  test('verifies Three.js WebGPURenderer (webgpu-direct), Three.js WebGLRenderer (webgl-async-ring), and lifecycle', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;

      // 1. Three.js WebGPURenderer shared-device GPU-to-GPU binding
      const gpuCanvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const gpuRenderer = new THREE_GPU.WebGPURenderer({ canvas: gpuCanvas, antialias: false });
      await gpuRenderer.init();
      const sharedDev = NedoThree.getWebGPUDevice(gpuRenderer);

      const worldGpu = await Nedo.createWorld({ device: sharedDev, solverIterations: 3 });
      const clothData = Nedo.createClothGrid({ width: 0.6, height: 0.6, segmentsX: 6, segmentsY: 6, center: [0, 0.3, 0] });
      const clothBody = worldGpu.addCloth({
        positions: clothData.positions,
        triangles: clothData.triangles,
        pinnedVertices: [0, 6],
      });

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(45, 400 / 300, 0.1, 20);
      camera.position.set(0, 0.6, 1.5);
      camera.lookAt(0, 0.2, 0);
      scene.add(new THREE.DirectionalLight(0xffffff, 2));
      scene.add(new THREE.AmbientLight(0x8888aa, 1));

      const geom = NedoThree.createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs);
      const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: 0x44aaff, side: THREE.DoubleSide }));
      scene.add(mesh);

      const bindingGpu = NedoThree.createThreeBinding({
        renderer: gpuRenderer,
        world: worldGpu,
        body: clothBody,
        mesh,
      });

      // Render once to allocate Three.js attributes, then step + direct GPU sync
      gpuRenderer.render(scene, camera);
      worldGpu.advance(1 / 60);
      bindingGpu.update();
      gpuRenderer.render(scene, camera);
      await sharedDev!.queue.onSubmittedWorkDone();

      const gpuMode = bindingGpu.mode;
      bindingGpu.dispose();
      worldGpu.dispose();
      // Caller-owned device must remain alive after worldGpu.dispose()!
      const callerDeviceStillAlive = (() => {
        try {
          const b = sharedDev!.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
          b.destroy();
          return true;
        } catch {
          return false;
        }
      })();
      gpuRenderer.dispose();

      // 2. Three.js WebGLRenderer with headless WebGPU + async staging ring
      const glCanvas = document.getElementById('canvas-webgl') as HTMLCanvasElement;
      const glRenderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: false });
      const worldGl = await Nedo.createWorld({ solverIterations: 3 });
      const glBody = worldGl.addCloth({
        positions: clothData.positions,
        triangles: clothData.triangles,
        pinnedVertices: [0, 6],
      });
      const glGeom = NedoThree.createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs);
      const glMesh = new THREE.Mesh(glGeom, new THREE.MeshStandardMaterial({ color: 0xff6644 }));
      const glScene = new THREE.Scene();
      glScene.add(glMesh);
      glScene.add(new THREE.DirectionalLight(0xffffff, 2));

      const bindingGl = NedoThree.createThreeBinding({
        renderer: glRenderer,
        world: worldGl,
        body: glBody,
        mesh: glMesh,
      });
      const glMode = bindingGl.mode;

      const initialY = (glGeom.getAttribute('position').array as Float32Array)[24 * 3 + 1];
      for (let f = 0; f < 8; f++) {
        worldGl.advance(1 / 60);
        bindingGl.update();
        glRenderer.render(glScene, camera);
        await new Promise((r) => setTimeout(r, 15));
      }
      bindingGl.update();
      const updatedY = (glGeom.getAttribute('position').array as Float32Array)[24 * 3 + 1];

      bindingGl.dispose();
      worldGl.dispose();
      glRenderer.dispose();

      return { gpuMode, callerDeviceStillAlive, glMode, glDropped: updatedY < initialY - 0.005 };
    });

    expect(res.gpuMode).toBe('webgpu-direct');
    expect(res.callerDeviceStillAlive).toBe(true);
    expect(res.glMode).toBe('webgl-async-ring');
    expect(res.glDropped).toBe(true);
  });

  test('verifies dynamic mutations, grab/stitch, kinematic box/capsule, encodeStep, and GPU barycentric skinning', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE, THREE_GPU } = window.__nedoHarness;
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      await renderer.init();
      const device = NedoThree.getWebGPUDevice(renderer)!;

      const world = await Nedo.createWorld({
        device,
        solverIterations: 4,
        contact: { dat: true, selfContact: false },
      });
      const gpuErrors: string[] = [];
      device.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // 1. Add cloth + grab + stitch + kinematic box & capsule colliders
      const cA = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [-0.2, 0.5, 0] });
      const cB = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [0.2, 0.5, 0] });
      const bodyA = world.addCloth({ positions: cA.positions, triangles: cA.triangles, pinnedVertices: [0] });
      const bodyB = world.addCloth({ positions: cB.positions, triangles: cB.triangles, pinnedVertices: [3] });

      const grab = bodyA.grab(15, [-0.2, 0.7, 0], 400);
      const stitch = world.addStitch({ bodyA, vertexA: 3, bodyB, edgeVertexB0: 0, edgeVertexB1: 4, ratio: 0.5, stiffness: 600 });
      const boxCol = world.addCollider({ type: 'box', center: [0, 0.1, 0], halfExtents: [0.4, 0.05, 0.4] });
      const capCol = world.addCollider({ type: 'capsule', a: [-0.3, 0.25, 0], b: [0.3, 0.25, 0], radius: 0.04 });

      // Explicit bare-WebGPU encodeStep()
      const enc = device.createCommandEncoder();
      world.encodeStep(enc, 5);
      device.queue.submit([enc.finish()]);

      // Kinematic collider updates + dynamic grab target move
      grab.setTarget([-0.15, 0.72, 0]);
      boxCol.setTransform([0, 0.12, 0], [0, 0.05, 0, 0.9987]);
      capCol.setTransform([0, 0.27, 0]);
      world.step(5);

      // Dynamic removeBody + addSoftBody with GPU barycentric skinning of a higher-res visual sphere
      grab.release();
      stitch.dispose();
      world.removeBody(bodyB);

      const tetSphere = Nedo.createTetSphere({ radius: 0.12, resolution: 3, center: [0.4, 0.4, 0] });
      const soft = world.addSoftBody({ positions: tetSphere.positions, tetrahedra: tetSphere.tetrahedra, material: Nedo.SoftBodyPresets.jelly });
      const visGeom = new THREE.SphereGeometry(0.115, 16, 12);
      visGeom.translate(0.4, 0.4, 0);
      const visPos = new Float32Array(visGeom.getAttribute('position').array);
      const embedding = Nedo.computeBarycentricEmbedding(visPos, tetSphere.positions, tetSphere.tetrahedra);
      const visMesh = new THREE.Mesh(visGeom, new THREE.MeshStandardMaterial({ color: 0x44ccaa }));

      const scene = new THREE.Scene();
      scene.add(visMesh);
      const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
      camera.position.set(0, 0.5, 2);

      const skinBinding = NedoThree.createThreeBinding({
        renderer,
        world,
        body: soft,
        mesh: visMesh,
        embedding,
      });

      world.step(8);
      skinBinding.update();
      renderer.render(scene, camera);
      await device.queue.onSubmittedWorkDone();

      // Verify reset restores initial state cleanly
      bodyA.reset();
      const posAfterReset = await bodyA.readPositions();
      let resetErr = 0;
      for (let i = 0; i < cA.positions.length; i++) {
        resetErr = Math.max(resetErr, Math.abs(posAfterReset[i] - cA.positions[i]));
      }

      const diag = await world.readDiagnostics();
      skinBinding.dispose();
      world.dispose();
      renderer.dispose();

      return {
        gpuErrors,
        skinMode: skinBinding.mode,
        resetErr,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
        bodyCount: diag.bodyCount,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.skinMode).toBe('webgpu-direct');
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    expect(res.resetErr).toBeLessThan(1e-5);
    expect(res.bodyCount).toBe(2);
  });
});
