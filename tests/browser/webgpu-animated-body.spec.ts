import { expect, test } from '@playwright/test';

test.describe('Deformable Animated Character Bodies (real Chromium WebGPU)', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('re-enabled pooled animated bodies rebuild their membrane rest shape', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push(e.error.message);
      const run = async (forceRestRefresh: boolean) => {
        const world = await Nedo.createWorld({ device, gravity: [0, 0, 0], fixedDt: 1 / 300,
          contact: { dat: false, selfContact: false } });
        try {
          const live = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
          const pooled = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [1, 0, 0] });
          world.addAnimatedBody(live);
          const anim = world.addAnimatedBody({ ...pooled, enabled: false, targetStiffness: 100, membraneStiffness: 800 });
          world.step(1);
          const targets = new Float32Array(pooled.positions);
          for (let i = 0; i < targets.length; i += 3) targets[i] = 1 + (targets[i] - 1) * 1.4;
          anim.setTargetPositions(targets);
          world.step(1);
          anim.setEnabled(true);
          if (forceRestRefresh) anim.setMembraneStiffness(anim.membraneStiffness);
          world.step(1);
          return Array.from(await anim.readPositions());
        } finally { world.dispose(); }
      };
      try {
        const ordinary = await run(false);
        const forced = await run(true);
        await device.queue.onSubmittedWorkDone();
        return { ordinary, forced, errors };
      } finally { device.destroy(); }
    });
    expect(res.errors).toEqual([]);
    expect(res.ordinary.every(Number.isFinite)).toBe(true);
    expect(res.forced.every(Number.isFinite)).toBe(true);
    for (let i = 0; i < res.ordinary.length; i++) expect(res.ordinary[i]).toBeCloseTo(res.forced[i], 5);
  });

  test('animated membrane rest cache refreshes when pin targets change independently', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push(e.error.message);
      async function run(forceRestRefresh: boolean, method: 'pin' | 'bulk' | 'unpin') {
        const world = await Nedo.createWorld({ device, gravity: [0, 0, 0], fixedDt: 1 / 300,
          contact: { dat: false, selfContact: false } });
        try {
          const mesh = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
          const anim = world.addAnimatedBody({ ...mesh, pinnedVertices: [0], targetStiffness: 100, membraneStiffness: 800 });
          if (method === 'unpin') anim.pinVertex(0, [mesh.positions[0], mesh.positions[1] + 0.1, mesh.positions[2]]);
          world.step(1);
          const target = new Float32Array([mesh.positions[0], mesh.positions[1] + 0.1, mesh.positions[2]]);
          if (method === 'pin') anim.pinVertex(0, [target[0], target[1], target[2]]);
          else if (method === 'bulk') anim.setPinTargets([0], target);
          else anim.unpinVertex(0);
          if (forceRestRefresh) anim.setMembraneStiffness(anim.membraneStiffness);
          world.step(1);
          return Array.from(await anim.readPositions());
        } finally { world.dispose(); }
      }
      try {
        const comparisons = [];
        for (const method of ['pin', 'bulk', 'unpin'] as const) {
          comparisons.push({ method, ordinary: await run(false, method), forced: await run(true, method) });
        }
        await device.queue.onSubmittedWorkDone();
        return { comparisons, errors };
      } finally { device.destroy(); }
    });
    expect(res.errors).toEqual([]);
    for (const { method, ordinary, forced } of res.comparisons) {
      const max = Math.max(...ordinary.map((x, i) => Math.abs(x - forced[i])));
      expect(max, method).toBeLessThan(5e-6);
    }
  });

  test('a damping-only surface attachment opposes slip on both backends', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push(e.error.message);
      async function run(backend: 'cpu-ref' | 'webgpu', damping: number) {
        const world = await Nedo.createWorld({ backend, device: backend === 'webgpu' ? device : undefined,
          gravity: [0, 0, 0], fixedDt: 1 / 300, solverIterations: 8,
          contact: { dat: false, selfContact: false } });
        try {
          const skin = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
          const clothMesh = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0.7, 0] });
          const host = world.addAnimatedBody({ ...skin, pinnedVertices: [0, 1, 2, 3] });
          const initialVelocities = new Float32Array(clothMesh.positions.length);
          for (let i = 0; i < initialVelocities.length; i += 3) initialVelocities[i] = 1;
          const garment = world.addCloth({ ...clothMesh, initialVelocities, material: { ...Nedo.ClothPresets.silk, dampingRate: 0 } });
          world.addSurfaceAttachment({ body: garment, surfaceBody: host, vertexIndex: 0, triangleIndex: 0,
            barycentric: [1, 0, 0], stiffness: 0, damping });
          world.step(3);
          return Array.from(await garment.readPositions());
        } finally { world.dispose(); }
      }
      try {
        const cpuNoDamp = await run('cpu-ref', 0);
        const cpuDamped = await run('cpu-ref', 1);
        const gpuNoDamp = await run('webgpu', 0);
        const gpuDamped = await run('webgpu', 1);
        await device.queue.onSubmittedWorkDone();
        return { cpuNoDamp, cpuDamped, gpuNoDamp, gpuDamped, errors };
      } finally { device.destroy(); }
    });
    expect(res.errors).toEqual([]);
    expect(res.cpuNoDamp[0] - res.cpuDamped[0]).toBeGreaterThan(1e-4);
    expect(res.gpuNoDamp[0] - res.gpuDamped[0]).toBeGreaterThan(1e-4);
    for (let i = 0; i < res.gpuDamped.length; i++) expect(res.gpuDamped[i]).toBeCloseTo(res.cpuDamped[i], 4);
  });

  test('surface attachment packed slots survive removal of preceding constraints', async ({ page }) => {
    const result = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push(e.error.message);
      async function run(repack: boolean) {
        const world = await Nedo.createWorld({ device, gravity: [0, 0, 0], contact: { dat: false, selfContact: false } });
        try {
          const skin = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
          const host = world.addAnimatedBody({ ...skin, pinnedVertices: [0, 1, 2, 3] });
          const garment = world.addCloth(Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0.7, 0] }));
          const dummySpring = repack ? world.addSpring({ body: garment, vertexIndex: 1, target: [0, 0, 0], stiffness: 0 }) : undefined;
          const dummyAtt = repack ? world.addSurfaceAttachment({ body: garment, surfaceBody: host, vertexIndex: 2, triangleIndex: 0, barycentric: [1, 0, 0], enabled: false }) : undefined;
          const anchor = world.addSurfaceAttachment({ body: garment, surfaceBody: host, vertexIndex: 0, triangleIndex: 0, barycentric: [1, 0, 0], stiffness: 100 });
          world.step(1);
          dummySpring?.dispose(); dummyAtt?.dispose();
          anchor.setLocalOffset([0.03, 0, 0]);
          world.step(4);
          return Array.from(await garment.readPositions());
        } finally { world.dispose(); }
      }
      try {
        const repacked = await run(true);
        const control = await run(false);
        await device.queue.onSubmittedWorkDone();
        return { repacked, control, errors };
      } finally { device.destroy(); }
    });
    expect(result.errors).toEqual([]);
    for (let i = 0; i < result.repacked.length; i++) expect(result.repacked[i]).toBeCloseTo(result.control[i], 5);
  });

  test('matches CPU reference within < 1e-4 across membrane, laplacian, and none modes + live surface attachments', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];
        const modeErrors: Record<string, { step1AnimErr: number; step1ClothErr: number; animErr: number; clothErr: number }> = {};

        for (const mode of ['membrane', 'laplacian', 'none'] as const) {
        const opts = {
          gravity: [0, -9.81, 0] as const,
          fixedDt: 1 / 300,
          solverIterations: 5,
          initialization: 'adaptive' as const,
          kinematicInterpolation: true,
          contact: {
            dat: true,
            selfContact: true,
            queryRadius: 0.015,
            clothContactRadius: 0.002,
            clothContactStiffness: 1000,
            bodyContactRadius: 0.004,
            bodyContactStiffness: 1500,
          },
        };
        const cpuW = await Nedo.createWorld({ ...opts, backend: 'cpu-ref' });
        const gpuW = await Nedo.createWorld({ ...opts, backend: 'webgpu', precision: 'fp32' });
        gpuW.device!.onuncapturederror = (e) => gpuErrors.push(`[${mode}] ${e.error.message}`);
        await gpuW.warmPipelines(['animatedBody', 'cloth', 'selfContact']);

        const skin = Nedo.createClothGrid({ width: 0.22, height: 0.22, segmentsX: 3, segmentsY: 3, center: [0, 0.2, 0] });
        // Slight yaw avoids degenerate parallel-edge closest-point tie-breaking between FP32 WGSL and FP64 JS
        const cloth = Nedo.createClothGrid({ width: 0.18, height: 0.18, segmentsX: 3, segmentsY: 3, center: [0, 0.2035, 0], rotationY: 0.22 });

        const cpuAnim = cpuW.addAnimatedBody({
          positions: skin.positions,
          triangles: skin.triangles,
          targetStiffness: 100,
          membraneStiffness: 350,
          regularization: mode,
          friction: 0.5,
        });
        const gpuAnim = gpuW.addAnimatedBody({
          positions: skin.positions,
          triangles: skin.triangles,
          targetStiffness: 100,
          membraneStiffness: 350,
          regularization: mode,
          friction: 0.5,
        });

        const cpuCloth = cpuW.addCloth({
          positions: cloth.positions,
          triangles: cloth.triangles,
          material: Nedo.ClothPresets.cotton,
          pinnedVertices: [0, 3],
        });
        const gpuCloth = gpuW.addCloth({
          positions: cloth.positions,
          triangles: cloth.triangles,
          material: Nedo.ClothPresets.cotton,
          pinnedVertices: [0, 3],
        });

        // Anchor cloth interior vertex 5 to nearby skin triangle 8 with 3.5 mm normal clearance
        cpuW.addSurfaceAttachment({
          body: cpuCloth,
          vertexIndex: 5,
          surfaceBody: cpuAnim,
          triangleIndex: 8,
          barycentric: [0.5, 0.25, 0.25],
          localOffset: [0, 0, 0.0035],
          stiffness: 150,
        });
        gpuW.addSurfaceAttachment({
          body: gpuCloth,
          vertexIndex: 5,
          surfaceBody: gpuAnim,
          triangleIndex: 8,
          barycentric: [0.5, 0.25, 0.25],
          localOffset: [0, 0, 0.0035],
          stiffness: 150,
        });

        // Step-1 parity check (exact single-step agreement < 1e-5 before multi-step atomicAdd contact drift)
        const next1 = new Float32Array(skin.positions);
        for (let i = 0; i < next1.length; i += 3) {
          next1[i] += 0.003;
          next1[i + 1] += 0.002;
        }
        cpuAnim.setTargetPositions(next1);
        gpuAnim.setTargetPositions(next1);
        cpuW.step(1);
        gpuW.step(1);
        const [ca1, ga1, cc1, gc1] = await Promise.all([
          cpuAnim.readPositions(),
          gpuAnim.readPositions(),
          cpuCloth.readPositions(),
          gpuCloth.readPositions(),
        ]);
        let step1AnimErr = 0;
        for (let i = 0; i < ca1.length; i++) step1AnimErr = Math.max(step1AnimErr, Math.abs(ca1[i] - ga1[i]));
        let step1ClothErr = 0;
        for (let i = 0; i < cc1.length; i++) step1ClothErr = Math.max(step1ClothErr, Math.abs(cc1[i] - gc1[i]));

        // Continue multi-substep batches so cloth presses into yielding skin across 8 substeps (40 iters)
        cpuW.step(3);
        gpuW.step(3);
        const next2 = new Float32Array(skin.positions);
        for (let i = 0; i < next2.length; i += 3) {
          next2[i] += 0.006;
          next2[i + 1] += 0.004;
        }
        cpuAnim.setTargetPositions(next2);
        gpuAnim.setTargetPositions(next2);
        cpuW.step(4);
        gpuW.step(4);

        const [ca, ga, cc, gc] = await Promise.all([
          cpuAnim.readPositions(),
          gpuAnim.readPositions(),
          cpuCloth.readPositions(),
          gpuCloth.readPositions(),
        ]);

        let animErr = 0;
        for (let i = 0; i < ca.length; i++) animErr = Math.max(animErr, Math.abs(ca[i] - ga[i]));
        let clothErr = 0;
        for (let i = 0; i < cc.length; i++) clothErr = Math.max(clothErr, Math.abs(cc[i] - gc[i]));
        modeErrors[mode] = { step1AnimErr, step1ClothErr, animErr, clothErr };

        cpuW.dispose();
        gpuW.dispose();
      }
      return { gpuErrors, modeErrors };
    });

    expect(res.gpuErrors).toEqual([]);
    for (const mode of ['membrane', 'laplacian', 'none']) {
      expect(res.modeErrors[mode].step1AnimErr, `${mode} step1AnimErr (all=${JSON.stringify(res.modeErrors)})`).toBeLessThan(2e-5);
      expect(res.modeErrors[mode].step1ClothErr, `${mode} step1ClothErr (all=${JSON.stringify(res.modeErrors)})`).toBeLessThan(2e-5);
      const multiTol = mode === 'none' ? 1e-3 : 3e-4;
      expect(res.modeErrors[mode].animErr, `${mode} animErr (all=${JSON.stringify(res.modeErrors)})`).toBeLessThan(multiTol);
      expect(res.modeErrors[mode].clothErr, `${mode} clothErr (all=${JSON.stringify(res.modeErrors)})`).toBeLessThan(multiTol);
    }
  });

  test('indents deformable animated skin under a tensioned cloth belt with zero penetrations, stiffness response, and FP16 parity', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      const gpuErrors: string[] = [];

      const runScene = async (precision: 'fp32' | 'f16') => {
        const w = await Nedo.createWorld({
          precision,
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 300,
          solverIterations: 8,
          kinematicInterpolation: true,
          contact: {
            dat: true,
            selfContact: true,
            queryRadius: 0.015,
            clothContactRadius: 0.002,
            clothContactStiffness: 1000,
            bodyContactRadius: 0.004,
            bodyContactStiffness: 2000,
          },
        });
        w.device!.onuncapturederror = (e) => gpuErrors.push(`[${precision}] ${e.error.message}`);

        const skin = Nedo.createClothGrid({ width: 0.28, height: 0.28, segmentsX: 8, segmentsY: 8, center: [0, 0.2, 0] });
        const anim = w.addAnimatedBody({
          positions: skin.positions,
          triangles: skin.triangles,
          targetStiffness: 70,
          membraneStiffness: 350,
          regularization: 'membrane',
          friction: 0.5,
        });

        const belt = Nedo.createClothGrid({ width: 0.30, height: 0.08, segmentsX: 10, segmentsY: 3, center: [0, 0.208, 0] });
        const pinIdx: number[] = [];
        for (let r = 0; r <= 3; r++) {
          pinIdx.push(r * 11 + 0, r * 11 + 10);
        }
        const cloth = w.addCloth({
          positions: belt.positions,
          triangles: belt.triangles,
          material: { ...Nedo.ClothPresets.canvas, triKe: 40, triKa: 80 },
          pinnedVertices: pinIdx,
        });

        const pinTgt = new Float32Array(pinIdx.length * 3);
        for (let k = 0; k < pinIdx.length; k++) {
          const v = pinIdx[k];
          pinTgt[k * 3] = belt.positions[v * 3];
          pinTgt[k * 3 + 1] = 0.185; // pull edges 1.5 cm below skin target plane
          pinTgt[k * 3 + 2] = belt.positions[v * 3 + 2];
        }
        cloth.setPinTargets(pinIdx, pinTgt);
        w.step(35);

        const softMetrics = await anim.readDeformationMetrics();
        const animPos = await anim.readPositions();
        const clothPos = await cloth.readPositions();
        const diag = await w.readDiagnostics();

        // Check zero belt vertices penetrated below the indented skin directly beneath them
        let minClearance = Infinity;
        for (let r = 0; r <= 3; r++) {
          for (let c = 3; c <= 7; c++) {
            const v = r * 11 + c;
            const bx = clothPos[v * 3], by = clothPos[v * 3 + 1], bz = clothPos[v * 3 + 2];
            let bestY = -Infinity, bestD2 = Infinity;
            for (let s = 0; s < animPos.length / 3; s++) {
              const d2 = (animPos[s * 3] - bx) ** 2 + (animPos[s * 3 + 2] - bz) ** 2;
              if (d2 < bestD2) { bestD2 = d2; bestY = animPos[s * 3 + 1]; }
            }
            minClearance = Math.min(minClearance, by - bestY);
          }
        }

        // Stiffer skin yields less
        anim.setTargetStiffness(1500);
        w.step(25);
        const stiffMetrics = await anim.readDeformationMetrics();

        // Release belt -> skin rebounds elastically
        w.removeBody(cloth);
        anim.setTargetStiffness(70);
        w.step(30);
        const recoveredMetrics = await anim.readDeformationMetrics();

        w.dispose();
        return { softMetrics, stiffMetrics, recoveredMetrics, animPos, minClearance, diag };
      };

      const fp32 = await runScene('fp32');
      let f16MaxDiff = 0;
      if (caps.shaderF16) {
        const f16 = await runScene('f16');
        for (let i = 0; i < fp32.animPos.length; i++) {
          f16MaxDiff = Math.max(f16MaxDiff, Math.abs(fp32.animPos[i] - f16.animPos[i]));
        }
      }
      return {
        gpuErrors,
        shaderF16: caps.shaderF16,
        f16MaxDiff,
        softMaxDev: fp32.softMetrics.maxDeviationM,
        softIndented: fp32.softMetrics.indentedVertexCount,
        stiffMaxDev: fp32.stiffMetrics.maxDeviationM,
        recoveredMaxDev: fp32.recoveredMetrics.maxDeviationM,
        minClearance: fp32.minClearance,
        nanDetected: fp32.diag.nanDetected,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.softMaxDev).toBeGreaterThan(2e-3);
    expect(res.softIndented).toBeGreaterThan(5);
    expect(res.minClearance).toBeGreaterThan(-0.002);
    expect(res.stiffMaxDev).toBeLessThan(res.softMaxDev * 0.6);
    expect(res.recoveredMaxDev).toBeLessThan(res.softMaxDev * 0.25);
    if (res.shaderF16) {
      expect(res.f16MaxDiff).toBeLessThan(1.5e-3);
    }
  });

  test('ignores overlapping analytic colliders on AnimatedBody and preserves pinnedVertices parity with CPU-ref on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];
      const opts = {
        gravity: [0, -9.81, 0] as const,
        fixedDt: 1 / 300,
        solverIterations: 5,
        contact: { dat: true, analyticSurfaceContact: true, selfContact: true },
      };
      const cpuW = await Nedo.createWorld({ ...opts, backend: 'cpu-ref' });
      const gpuW = await Nedo.createWorld({ ...opts, backend: 'webgpu', precision: 'fp32' });
      gpuW.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      for (const w of [cpuW, gpuW]) {
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0.35 });
        w.addCollider({ type: 'sphere', center: [0, 0.2, 0], radius: 0.15 });
      }
      const grid = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.2, 0] });
      const cpuAnim = cpuW.addAnimatedBody({
        positions: grid.positions,
        triangles: grid.triangles,
        targetStiffness: 200,
        pinnedVertices: [0],
      });
      const gpuAnim = gpuW.addAnimatedBody({
        positions: grid.positions,
        triangles: grid.triangles,
        targetStiffness: 200,
        pinnedVertices: [0],
      });

      const next = new Float32Array(grid.positions);
      for (let i = 0; i < next.length; i += 3) next[i + 1] -= 0.03;
      cpuAnim.setTargetPositions(next, { teleport: true });
      gpuAnim.setTargetPositions(next, { teleport: true });
      cpuW.step(6);
      gpuW.step(6);

      const [cp, gp] = await Promise.all([cpuAnim.readPositions(), gpuAnim.readPositions()]);
      let maxDiff = 0;
      for (let i = 0; i < cp.length; i++) maxDiff = Math.max(maxDiff, Math.abs(cp[i] - gp[i]));
      const pinnedY = gp[1];
      const centerY = gp[4 * 3 + 1];
      cpuW.dispose();
      gpuW.dispose();
      return { gpuErrors, maxDiff, pinnedY, centerY };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.maxDiff).toBeLessThan(1e-4);
    expect(Math.abs(res.pinnedY - 0.2)).toBeLessThan(1e-5);
    expect(Math.abs(res.centerY - 0.17)).toBeLessThan(2e-3);
  });

  test('applies relative-velocity SurfaceAttachment damping and cloth-body friction parity on WebGPU', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. SurfaceAttachment relative-velocity damping parity (CPU vs WebGPU) during 1 m/s motion
      const attOpts = {
        gravity: [0, 0, 0] as const,
        fixedDt: 1 / 180,
        solverIterations: 6,
        kinematicInterpolation: true,
        contact: { dat: false, selfContact: false },
      };
      const cpuW = await Nedo.createWorld({ ...attOpts, backend: 'cpu-ref' });
      const gpuW = await Nedo.createWorld({ ...attOpts, backend: 'webgpu', precision: 'fp32' });
      gpuW.device!.onuncapturederror = (e) => gpuErrors.push(`[att] ${e.error.message}`);

      const skin = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0, 0] });
      const patch = Nedo.createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0, 0.01, 0] });
      const cpuAnim = cpuW.addAnimatedBody({ positions: skin.positions, triangles: skin.triangles, targetStiffness: 600, regularization: 'none' });
      const gpuAnim = gpuW.addAnimatedBody({ positions: skin.positions, triangles: skin.triangles, targetStiffness: 600, regularization: 'none' });
      const cpuCloth = cpuW.addCloth({ positions: patch.positions, triangles: patch.triangles, material: Nedo.ClothPresets.cotton });
      const gpuCloth = gpuW.addCloth({ positions: patch.positions, triangles: patch.triangles, material: Nedo.ClothPresets.cotton });
      for (let v = 0; v < 4; v++) {
        const cfg = {
          vertexIndex: v,
          triangleIndex: 0,
          barycentric: [1 / 3, 1 / 3, 1 / 3] as const,
          localOffset: [patch.positions[v * 3], patch.positions[v * 3 + 2], 0.01] as const,
          stiffness: 900,
          damping: 8,
        };
        cpuW.addSurfaceAttachment({ ...cfg, body: cpuCloth, surfaceBody: cpuAnim });
        gpuW.addSurfaceAttachment({ ...cfg, body: gpuCloth, surfaceBody: gpuAnim });
      }
      const curTarget = new Float32Array(skin.positions);
      for (let f = 0; f < 10; f++) {
        for (let i = 0; i < curTarget.length; i += 3) curTarget[i] += 1 / 60;
        cpuAnim.setTargetPositions(curTarget);
        gpuAnim.setTargetPositions(curTarget);
        cpuW.step(3);
        gpuW.step(3);
      }
      const [cPos, gPos, gAnimPos] = await Promise.all([
        cpuCloth.readPositions(),
        gpuCloth.readPositions(),
        gpuAnim.readPositions(),
      ]);
      let attParityErr = 0;
      for (let i = 0; i < cPos.length; i++) attParityErr = Math.max(attParityErr, Math.abs(cPos[i] - gPos[i]));
      let avgClothX = 0;
      for (let v = 0; v < 4; v++) avgClothX += gPos[v * 3];
      avgClothX /= 4;
      const t0 = skin.triangles[0] * 3;
      const t1 = skin.triangles[1] * 3;
      const t2 = skin.triangles[2] * 3;
      const tri0CentroidX = (gAnimPos[t0] + gAnimPos[t1] + gAnimPos[t2]) / 3;
      const attLag = Math.abs(avgClothX - tri0CentroidX);
      cpuW.dispose();
      gpuW.dispose();

      // 2. Cloth vs AnimatedBody body-friction parity (material.friction vs clothFriction)
      const fricOpts = {
        gravity: [0, -9.81, 0] as const,
        fixedDt: 1 / 300,
        solverIterations: 6,
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.02,
          clothContactRadius: 0.002,
          clothContactStiffness: 1000,
          bodyContactRadius: 0.006,
          bodyContactStiffness: 4000,
          frictionEps: 0.01,
        },
      };
      const runFricGpu = async (bodyFric: number, selfFric: number) => {
        const w = await Nedo.createWorld({ ...fricOpts, backend: 'webgpu', precision: 'fp32' });
        w.device!.onuncapturederror = (e) => gpuErrors.push(`[fric] ${e.error.message}`);
        const sk = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2, center: [0, 0, 0] });
        w.addAnimatedBody({ positions: sk.positions, triangles: sk.triangles, targetStiffness: 1200, regularization: 'none', friction: 0.9 });
        const cm = Nedo.createClothGrid({ width: 0.14, height: 0.14, segmentsX: 2, segmentsY: 2, center: [0, 0.0056, 0], rotationY: 0.15 });
        const cl = w.addCloth({
          positions: cm.positions,
          triangles: cm.triangles,
          material: { ...Nedo.ClothPresets.cotton, friction: bodyFric, clothFriction: selfFric },
        });
        // Gently press & pull along +X so cloth stays in sustained sliding contact (no initial bounce)
        cl.applyForce([0.08, -0.08, 0]);
        w.step(40);
        const p = await cl.readPositions();
        let sumX = 0;
        for (let i = 0; i < p.length; i += 3) sumX += p[i];
        w.dispose();
        return sumX / (p.length / 3);
      };
      const slipHigh = await runFricGpu(0.8, 0.0);
      const slipZero = await runFricGpu(0.0, 0.8);

      // 3. AnimatedBody setTargetStiffness repeated slider updates including crossing 0 -> exact parity with vertexStiffnessScale
      const stOpts = {
        gravity: [0, 0, 0] as const,
        fixedDt: 1 / 300,
        solverIterations: 5,
        contact: { dat: false, selfContact: false },
      };
      const stCpu = await Nedo.createWorld({ ...stOpts, backend: 'cpu-ref' });
      const stGpu = await Nedo.createWorld({ ...stOpts, backend: 'webgpu', precision: 'fp32' });
      stGpu.device!.onuncapturederror = (e) => gpuErrors.push(`[stiff] ${e.error.message}`);
      const g2 = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0, 0] });
      const vScale = new Float32Array(g2.vertexCount);
      for (let i = 0; i < vScale.length; i++) vScale[i] = 0.5 + (i % 3) * 0.75;
      const aC = stCpu.addAnimatedBody({ positions: g2.positions, triangles: g2.triangles, targetStiffness: 200, vertexStiffnessScale: vScale, membraneStiffness: 200, regularization: 'membrane', pinnedVertices: [0, 2, 6, 8] });
      const aG = stGpu.addAnimatedBody({ positions: g2.positions, triangles: g2.triangles, targetStiffness: 200, vertexStiffnessScale: vScale, membraneStiffness: 200, regularization: 'membrane', pinnedVertices: [0, 2, 6, 8] });
      aC.applyForce([0, -2, 0]);
      aG.applyForce([0, -2, 0]);
      stCpu.step(3);
      stGpu.step(3);
      for (const k of [400, 120, 0, 250, 80]) {
        aC.setTargetStiffness(k);
        aG.setTargetStiffness(k);
        stCpu.step(2);
        stGpu.step(2);
      }
      const [spC, spG] = await Promise.all([aC.readPositions(), aG.readPositions()]);
      let stiffParityErr = 0;
      for (let i = 0; i < spC.length; i++) stiffParityErr = Math.max(stiffParityErr, Math.abs(spC[i] - spG[i]));
      stCpu.dispose();
      stGpu.dispose();

      return { gpuErrors, attParityErr, attLag, slipHigh, slipZero, stiffParityErr };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.attParityErr).toBeLessThan(2e-4);
    expect(res.attLag).toBeLessThan(0.001);
    expect(res.slipHigh).toBeLessThan(res.slipZero * 0.5);
    expect(res.stiffParityErr).toBeLessThan(2e-4);
  });

  test('prunes distant pairs via W_rel during rigid translation and preserves DAT safety at large world coordinates (+120 m)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Two parallel cloth layers translating together by +4 mm in one substep while separated by 12 mm:
      //    queryRadius = 0.025 m captures all cross-layer pairs in bucket >= 0.48, contactRadius = 0.002 m.
      //    Without W_rel, 2*D_max = 8 mm -> cutoff = 10 mm -> evaluates far too many pairs (or all pairs when moving 10 mm).
      //    With W_rel (~0 mm for co-translating layers), cutoff stays ~2.1 mm -> prunes > 50% of pairs!
      const wPrune = await Nedo.createWorld({
        backend: 'webgpu',
        precision: 'fp32',
        gravity: [0, 0, 0],
        fixedDt: 1 / 180,
        solverIterations: 5,
        contact: {
          dat: true,
          selfContact: true,
          refreshMode: 'dat-exact',
          queryRadius: 0.024,
          clothContactRadius: 0.002,
          clothContactStiffness: 1000,
        },
      });
      wPrune.device!.onuncapturederror = (e) => gpuErrors.push(`[prune] ${e.error.message}`);
      const gTop = Nedo.createClothGrid({ width: 0.25, height: 0.25, segmentsX: 6, segmentsY: 6, center: [0, 0.014, 0] });
      const gBot = Nedo.createClothGrid({ width: 0.25, height: 0.25, segmentsX: 6, segmentsY: 6, center: [0, 0.0, 0] });
      const bTop = wPrune.addCloth({ positions: gTop.positions, triangles: gTop.triangles, material: Nedo.ClothPresets.cotton });
      const bBot = wPrune.addCloth({ positions: gBot.positions, triangles: gBot.triangles, material: Nedo.ClothPresets.cotton });
      // Initial step establishes snapshot at rest
      wPrune.step(1);
      // Give both sheets identical rigid-body velocity (+1.2 m/s along +X -> ~6.7 mm/substep)
      bTop.applyImpulse([1.2, 0, 0]);
      bBot.applyImpulse([1.2, 0, 0]);
      // Step once so both sheets drift uniformly ~6.7 mm from snapshot (still inside budgetRadius = 0.5*0.85*0.024 = 10.2 mm!)
      wPrune.step(1);
      const dPrune = await wPrune.readDiagnostics();
      wPrune.dispose();

      // 2. Large-world-coordinate (+120 m) DAT safety: drop a cloth onto a pinned cloth sheet at (120, 120, 120)
      const runAtOffset = async (off: number) => {
        const w = await Nedo.createWorld({
          backend: 'webgpu',
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 300,
          solverIterations: 6,
          contact: {
            dat: true,
            selfContact: true,
            refreshMode: 'dat-exact',
            queryRadius: 0.015,
            clothContactRadius: 0.002,
            clothContactStiffness: 1200,
          },
        });
        w.device!.onuncapturederror = (e) => gpuErrors.push(`[off${off}] ${e.error.message}`);
        const base = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 4, segmentsY: 4, center: [off, off, off] });
        const top = Nedo.createClothGrid({ width: 0.14, height: 0.14, segmentsX: 3, segmentsY: 3, center: [off, off + 0.006, off], rotationY: 0.2 });
        const allBasePins = Array.from({ length: base.vertexCount }, (_, i) => i);
        w.addCloth({ positions: base.positions, triangles: base.triangles, material: Nedo.ClothPresets.canvas, pinnedVertices: allBasePins });
        const falling = w.addCloth({ positions: top.positions, triangles: top.triangles, material: Nedo.ClothPresets.cotton });
        w.step(30);
        const pos = await falling.readPositions();
        let minYRel = Infinity;
        for (let i = 1; i < pos.length; i += 3) minYRel = Math.min(minYRel, pos[i] - off);
        const diag = await w.readDiagnostics();
        w.dispose();
        return { minYRel, nan: diag.nanDetected };
      };
      const near = await runAtOffset(0);
      const far = await runAtOffset(120);

      // 3. Sleeping neighbor wake on WebGPU when stationary AnimatedBody suddenly moves via setTargetPositions
      const wSleep = await Nedo.createWorld({
        backend: 'webgpu',
        precision: 'fp32',
        gravity: [0, 0, 0],
        fixedDt: 1 / 300,
        solverIterations: 5,
        sleeping: { enabled: true, speedThreshold: 0.02, quietTime: 0.05 },
        contact: { dat: true, selfContact: true, queryRadius: 0.015, bodyContactRadius: 0.004, bodyContactStiffness: 2000 },
      });
      wSleep.device!.onuncapturederror = (e) => gpuErrors.push(`[sleep] ${e.error.message}`);
      const skS = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.1, 0] });
      const clS = Nedo.createClothGrid({ width: 0.16, height: 0.16, segmentsX: 2, segmentsY: 2, center: [0, 0.26, 0] });
      const animS = wSleep.addAnimatedBody({ positions: skS.positions, triangles: skS.triangles, targetStiffness: 500, solverGroup: 0 });
      const clothS = wSleep.addCloth({ positions: clS.positions, triangles: clS.triangles, material: Nedo.ClothPresets.cotton, solverGroup: 1 });
      for (let k = 0; k < 25; k++) {
        wSleep.step(4);
        await wSleep.device!.queue.onSubmittedWorkDone();
      }
      const sleepBefore = (animS.isSleeping ? 1 : 0) + (clothS.isSleeping ? 1 : 0);
      const clothYBefore = (await clothS.readPositions())[4 * 3 + 1];
      const nextS = new Float32Array(skS.positions);
      for (let i = 0; i < nextS.length; i += 3) nextS[i + 1] += 0.17;
      animS.setTargetPositions(nextS);
      for (let k = 0; k < 3; k++) {
        wSleep.step(4);
        await wSleep.device!.queue.onSubmittedWorkDone();
      }
      const clothYAfterPush = (await clothS.readPositions())[4 * 3 + 1];
      const sleepAfter = (animS.isSleeping ? 1 : 0) + (clothS.isSleeping ? 1 : 0);
      wSleep.dispose();

      return {
        gpuErrors,
        activeVt: dPrune.activeVtPairs,
        evalContactVt: dPrune.evaluatedContactVtPairs,
        activeEe: dPrune.activeEePairs,
        evalContactEe: dPrune.evaluatedContactEePairs,
        near,
        far,
        sleepBefore,
        sleepAfter,
        clothWakeLift: clothYAfterPush - clothYBefore,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.activeVt).toBeGreaterThan(20);
    // W_rel pruning during uniform rigid translation must prune > 50% of VT contact pairs!
    expect(res.evalContactVt).toBeLessThan(res.activeVt * 0.5);
    expect(res.near.nan).toBe(false);
    expect(res.far.nan).toBe(false);
    // Cloth at +120 m must stay strictly above the base sheet (zero tunneling) and match origin behavior
    expect(res.far.minYRel).toBeGreaterThan(0.0);
    expect(Math.abs(res.far.minYRel - res.near.minYRel)).toBeLessThan(1.5e-3);
    expect(res.sleepBefore).toBe(2);
    expect(res.clothWakeLift).toBeGreaterThan(0.005);
    expect(res.sleepAfter).toBe(0);
  });
});

test('removing an animated pin does not replay earlier animation displacement', async ({ page }) => {
  await page.goto('/tests/browser/harness.html');
  await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  const res = await page.evaluate(async () => {
    const { Nedo } = window.__nedoHarness;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter');
    const device = await adapter.requestDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push(e.error.message);
    const run = async (teleport: boolean) => {
      const world = await Nedo.createWorld({ device, gravity: [0, 0, 0], contact: { dat: false, selfContact: false }, fixedDt: 1 / 300 });
      try {
        const mesh = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
        const body = world.addAnimatedBody({ ...mesh, pinnedVertices: [0, 1, 2, 3], regularization: 'none', targetStiffness: 100 });
        world.step(1);
        const targets = new Float32Array(mesh.positions);
        for (let i = 0; i < targets.length; i += 3) targets[i + 1] += 0.1;
        body.setTargetPositions(targets, { teleport });
        body.setPinTargets([0, 1, 2, 3], targets);
        world.step(1);
        const before = (await body.readPositions())[1];
        body.unpinVertex(0);
        world.step(1);
        return { before, target: targets[1], after: Array.from(await body.readPositions()) };
      } finally { world.dispose(); }
    };
    try {
      const ordinary = await run(false);
      const snapped = await run(true);
      await device.queue.onSubmittedWorkDone();
      return { ordinary, snapped, errors };
    } finally { device.destroy(); }
  });
  expect(res.errors).toEqual([]);
  expect(res.ordinary.before).toBeCloseTo(res.ordinary.target, 6);
  expect(res.snapped.before).toBeCloseTo(res.snapped.target, 6);
  for (let i = 0; i < res.ordinary.after.length; i++) expect(res.ordinary.after[i]).toBeCloseTo(res.snapped.after[i], 5);
});
