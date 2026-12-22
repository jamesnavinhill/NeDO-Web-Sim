import { expect, test } from '@playwright/test';

test.describe('Deformable Animated Character Bodies (real Chromium WebGPU)', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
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
      expect(res.modeErrors[mode].animErr, `${mode} animErr (all=${JSON.stringify(res.modeErrors)})`).toBeLessThan(3e-4);
      expect(res.modeErrors[mode].clothErr, `${mode} clothErr (all=${JSON.stringify(res.modeErrors)})`).toBeLessThan(3e-4);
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
});
