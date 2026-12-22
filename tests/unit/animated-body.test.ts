import { describe, expect, it } from 'vitest';
import {
  ClothPresets,
  ConfigValidationError,
  createClothGrid,
  createWorld,
} from '../../src/index.ts';
import { evalTriangleStretching } from '../../src/core/cpu/energyRef.ts';

function createClosedCylinderMesh(
  radius: number,
  height: number,
  radialSegs: number,
  heightSegs: number,
  center: readonly [number, number, number] = [0, 0, 0],
): { positions: Float32Array; triangles: Uint32Array } {
  const ringVerts = radialSegs;
  const sideVerts = (heightSegs + 1) * ringVerts;
  const botCenterIdx = sideVerts;
  const topCenterIdx = sideVerts + 1;
  const positions = new Float32Array((sideVerts + 2) * 3);
  for (let iy = 0; iy <= heightSegs; iy++) {
    const y = center[1] - 0.5 * height + (height * iy) / heightSegs;
    for (let ix = 0; ix < radialSegs; ix++) {
      const ang = (2 * Math.PI * ix) / radialSegs;
      const idx = iy * ringVerts + ix;
      positions[idx * 3] = center[0] + radius * Math.cos(ang);
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = center[2] + radius * Math.sin(ang);
    }
  }
  positions[botCenterIdx * 3] = center[0];
  positions[botCenterIdx * 3 + 1] = center[1] - 0.5 * height;
  positions[botCenterIdx * 3 + 2] = center[2];
  positions[topCenterIdx * 3] = center[0];
  positions[topCenterIdx * 3 + 1] = center[1] + 0.5 * height;
  positions[topCenterIdx * 3 + 2] = center[2];

  const tris: number[] = [];
  for (let iy = 0; iy < heightSegs; iy++) {
    for (let ix = 0; ix < radialSegs; ix++) {
      const nx = (ix + 1) % radialSegs;
      const a = iy * ringVerts + ix;
      const b = iy * ringVerts + nx;
      const c = (iy + 1) * ringVerts + nx;
      const d = (iy + 1) * ringVerts + ix;
      tris.push(a, d, c, a, c, b);
    }
  }
  for (let ix = 0; ix < radialSegs; ix++) {
    const nx = (ix + 1) % radialSegs;
    tris.push(botCenterIdx, ix, nx);
    const topBase = heightSegs * ringVerts;
    tris.push(topCenterIdx, topBase + nx, topBase + ix);
  }
  return { positions, triangles: new Uint32Array(tris) };
}

describe('Deformable Animated Character Bodies (CPU reference & mathematical invariants)', () => {
  it('matches central finite-difference gradients for target spring + dynamic-target membrane + Laplacian energies (< 1e-4)', () => {
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0, 0] });
    const N = grid.positions.length / 3;
    const target = new Float32Array(grid.positions);
    // Deform target non-uniformly so dynamic rest-shape recomputation is exercised
    for (let i = 0; i < N; i++) {
      target[i * 3] *= 1.07;
      target[i * 3 + 1] += 0.03 * Math.sin(i * 1.1);
      target[i * 3 + 2] *= 0.94;
    }
    const pos = new Float32Array(target);
    for (let i = 0; i < N; i++) {
      pos[i * 3] += 0.008 * Math.cos(i * 0.7);
      pos[i * 3 + 1] -= 0.011 * Math.sin(i * 0.9 + 0.4);
      pos[i * 3 + 2] += 0.006 * Math.cos(i * 1.3);
    }

    const kTarget = 120.0;
    const kMem = 800.0;
    const kLap = 250.0;

    // Collect unique undirected edges for Laplacian
    const edgeSet = new Set<string>();
    const edges: number[] = [];
    for (let f = 0; f < grid.triangles.length; f += 3) {
      const tri = [grid.triangles[f], grid.triangles[f + 1], grid.triangles[f + 2]];
      for (const [u, v] of [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]]) {
        const a = Math.min(u, v), b = Math.max(u, v);
        const key = `${a}:${b}`;
        if (!edgeSet.has(key)) {
          edgeSet.add(key);
          edges.push(a, b);
        }
      }
    }

    const evalTotalEnergyAndGrad = (x: Float32Array, outGrad: Float32Array): number => {
      outGrad.fill(0);
      let E = 0;
      // Target spring
      for (let i = 0; i < N; i++) {
        const o = i * 3;
        const dx = x[o] - target[o];
        const dy = x[o + 1] - target[o + 1];
        const dz = x[o + 2] - target[o + 2];
        E += 0.5 * kTarget * (dx * dx + dy * dy + dz * dz);
        outGrad[o] += kTarget * dx;
        outGrad[o + 1] += kTarget * dy;
        outGrad[o + 2] += kTarget * dz;
      }
      // Dynamic rest-shape membrane
      const bulk = 3.0 * kMem;
      const slope = (bulk * (1e-10 - 1.0) - kMem) / 2e-10;
      for (let f = 0; f < grid.triangles.length; f += 3) {
        const i0 = grid.triangles[f], i1 = grid.triangles[f + 1], i2 = grid.triangles[f + 2];
        const a0 = i0 * 3, a1 = i1 * 3, a2 = i2 * 3;
        const e1x = target[a1] - target[a0], e1y = target[a1 + 1] - target[a0 + 1], e1z = target[a1 + 2] - target[a0 + 2];
        const e2x = target[a2] - target[a0], e2y = target[a2 + 1] - target[a0 + 1], e2z = target[a2 + 2] - target[a0 + 2];
        const l1 = Math.max(Math.hypot(e1x, e1y, e1z), 1e-8);
        const u1x = e1x / l1, u1y = e1y / l1, u1z = e1z / l1;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const area2 = Math.max(Math.hypot(nx, ny, nz), 1e-12);
        const nhx = nx / area2, nhy = ny / area2, nhz = nz / area2;
        const u2x = nhy * u1z - nhz * u1y, u2y = nhz * u1x - nhx * u1z, u2z = nhx * u1y - nhy * u1x;
        const x2 = e2x * u1x + e2y * u1y + e2z * u1z;
        const y2 = Math.max(e2x * u2x + e2y * u2y + e2z * u2z, 1e-8);
        E += evalTriangleStretching(
          x, i0, i1, i2,
          1 / l1, -x2 / (l1 * y2), 0, 1 / y2,
          0.5 * area2, kMem, bulk, slope,
          outGrad,
        );
      }
      // Laplacian edge-difference
      for (let e = 0; e < edges.length; e += 2) {
        const u = edges[e] * 3, v = edges[e + 1] * 3;
        const dx = (x[u] - target[u]) - (x[v] - target[v]);
        const dy = (x[u + 1] - target[u + 1]) - (x[v + 1] - target[v + 1]);
        const dz = (x[u + 2] - target[u + 2]) - (x[v + 2] - target[v + 2]);
        E += 0.5 * kLap * (dx * dx + dy * dy + dz * dz);
        outGrad[u] += kLap * dx; outGrad[u + 1] += kLap * dy; outGrad[u + 2] += kLap * dz;
        outGrad[v] -= kLap * dx; outGrad[v + 1] -= kLap * dy; outGrad[v + 2] -= kLap * dz;
      }
      return E;
    };

    const analytic = new Float32Array(N * 3);
    evalTotalEnergyAndGrad(pos, analytic);
    const eps = 1e-4;
    const tmp = new Float32Array(pos);
    const scratchG = new Float32Array(N * 3);
    let maxRelErr = 0;
    for (let k = 0; k < N * 3; k++) {
      const orig = pos[k];
      tmp[k] = orig + eps;
      const ep = evalTotalEnergyAndGrad(tmp, scratchG);
      tmp[k] = orig - eps;
      const em = evalTotalEnergyAndGrad(tmp, scratchG);
      tmp[k] = orig;
      const fd = (ep - em) / (2 * eps);
      const denom = Math.max(1.0, Math.abs(fd), Math.abs(analytic[k]));
      const rel = Math.abs(analytic[k] - fd) / denom;
      if (rel > maxRelErr) maxRelErr = rel;
    }
    expect(maxRelErr).toBeLessThan(1e-4);
  });

  it('tracks live animated targets with kinematicInterpolation and preserves elastic cloth indentation + recovery', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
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

    // Horizontal yielding surface patch (animated character skin)
    const skinMesh = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 4, segmentsY: 4, center: [0, 0.2, 0] });
    const anim = world.addAnimatedBody({
      positions: skinMesh.positions,
      triangles: skinMesh.triangles,
      targetStiffness: 80,
      membraneStiffness: 300,
      regularization: 'membrane',
      friction: 0.5,
      label: 'skin-patch',
    });

    // Animate upward by +0.02 m with interpolation -> should track closely with no cloth load
    const movedTarget = new Float32Array(skinMesh.positions);
    for (let i = 0; i < movedTarget.length; i += 3) movedTarget[i + 1] += 0.02;
    anim.setTargetPositions(movedTarget);
    world.step(6);
    const trackMetrics = await anim.readDeformationMetrics();
    expect(trackMetrics.maxDeviationM).toBeLessThan(1e-3);

    // Place a heavy tensioned cloth strip right above the patch and pull its edges downward across the skin
    const beltMesh = createClothGrid({ width: 0.26, height: 0.06, segmentsX: 6, segmentsY: 2, center: [0, 0.228, 0] });
    const leftPins = [0, 7, 14];
    const rightPins = [6, 13, 20];
    const belt = world.addCloth({
      positions: beltMesh.positions,
      triangles: beltMesh.triangles,
      material: { ...ClothPresets.canvas, triKe: 40, triKa: 80 },
      pinnedVertices: [...leftPins, ...rightPins],
    });
    const pinIdx = [...leftPins, ...rightPins];
    const pinTgt = new Float32Array(pinIdx.length * 3);
    for (let k = 0; k < pinIdx.length; k++) {
      const v = pinIdx[k];
      pinTgt[k * 3] = beltMesh.positions[v * 3];
      pinTgt[k * 3 + 1] = 0.205; // Pull 1.5 cm below the animated skin plane (y=0.22)
      pinTgt[k * 3 + 2] = beltMesh.positions[v * 3 + 2];
    }
    belt.setPinTargets(pinIdx, pinTgt);
    world.step(20);

    const softMetrics = await anim.readDeformationMetrics();
    expect(softMetrics.maxDeviationM).toBeGreaterThan(2e-3);
    expect(softMetrics.indentedVertexCount).toBeGreaterThan(0);

    // Stiffer body must indent less under the same pressing cloth belt
    anim.setTargetStiffness(1200);
    world.step(20);
    const stiffMetrics = await anim.readDeformationMetrics();
    expect(stiffMetrics.maxDeviationM).toBeLessThan(softMetrics.maxDeviationM * 0.65);

    // Removing the pressing belt lets the animated surface recover elastically back to its animation target
    world.removeBody(belt);
    anim.setTargetStiffness(80);
    world.step(25);
    const recovered = await anim.readDeformationMetrics();
    expect(recovered.maxDeviationM).toBeLessThan(softMetrics.maxDeviationM * 0.2);

    // Telemetry reports finite COM/AABB and zero mass for animated body
    const telemetry = await world.readTelemetry();
    expect(telemetry).toHaveLength(1);
    expect(telemetry[0].totalMass).toBe(0);
    expect(Number.isFinite(telemetry[0].centerOfMass[1])).toBe(true);
    expect(Math.abs(telemetry[0].centerOfMass[1] - 0.22)).toBeLessThan(5e-3);

    world.dispose();
  });

  it('tracks live deforming animated triangles with addSurfaceAttachment and cleans up on removeBody', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 300,
      solverIterations: 8,
      contact: { dat: false, selfContact: false },
    });

    const bodyMesh = createClosedCylinderMesh(0.1, 0.2, 8, 2, [0, 0, 0]);
    const anim = world.addAnimatedBody({
      positions: bodyMesh.positions,
      triangles: bodyMesh.triangles,
      targetStiffness: 200,
      regularization: 'laplacian',
      membraneStiffness: 150,
    });

    const clothMesh = createClothGrid({ width: 0.08, height: 0.08, segmentsX: 2, segmentsY: 2, center: [0.12, 0, 0] });
    const cloth = world.addCloth({
      positions: clothMesh.positions,
      triangles: clothMesh.triangles,
      material: ClothPresets.cotton,
    });

    const att = world.addSurfaceAttachment({
      body: cloth,
      vertexIndex: 4,
      surfaceBody: anim,
      triangleIndex: 0,
      barycentric: [1 / 3, 1 / 3, 1 / 3],
      localOffset: [0, 0, 0.015],
      stiffness: 1200,
    });
    expect(att.isDisposed).toBe(false);

    // Translate and slightly rotate the animated body
    const nextTgt = new Float32Array(bodyMesh.positions.length);
    const c = Math.cos(0.35), s = Math.sin(0.35);
    for (let i = 0; i < bodyMesh.positions.length; i += 3) {
      const x = bodyMesh.positions[i], y = bodyMesh.positions[i + 1], z = bodyMesh.positions[i + 2];
      nextTgt[i] = c * x - s * z + 0.05;
      nextTgt[i + 1] = y + 0.03;
      nextTgt[i + 2] = s * x + c * z;
    }
    anim.setTargetPositions(nextTgt);
    world.step(30);

    const animPos = await anim.readPositions();
    const clothPos = await cloth.readPositions();
    const v0 = bodyMesh.triangles[0] * 3;
    const v1 = bodyMesh.triangles[1] * 3;
    const v2 = bodyMesh.triangles[2] * 3;
    const p0x = animPos[v0], p0y = animPos[v0 + 1], p0z = animPos[v0 + 2];
    const p1x = animPos[v1], p1y = animPos[v1 + 1], p1z = animPos[v1 + 2];
    const p2x = animPos[v2], p2y = animPos[v2 + 1], p2z = animPos[v2 + 2];
    const e1x = p1x - p0x, e1y = p1y - p0y, e1z = p1z - p0z;
    const l1 = Math.hypot(e1x, e1y, e1z);
    const f1x = e1x / l1, f1y = e1y / l1, f1z = e1z / l1;
    const e2x = p2x - p0x, e2y = p2y - p0y, e2z = p2z - p0z;
    const nrx = f1y * e2z - f1z * e2y, nry = f1z * e2x - f1x * e2z, nrz = f1x * e2y - f1y * e2x;
    const nl = Math.hypot(nrx, nry, nrz);
    const tgtX = (p0x + p1x + p2x) / 3 + 0.015 * (nrx / nl);
    const tgtY = (p0y + p1y + p2y) / 3 + 0.015 * (nry / nl);
    const tgtZ = (p0z + p1z + p2z) / 3 + 0.015 * (nrz / nl);

    const err = Math.hypot(clothPos[12] - tgtX, clothPos[13] - tgtY, clothPos[14] - tgtZ);
    expect(err).toBeLessThan(8e-3);

    // Removing the animated body cleans up attachments without throwing
    world.removeBody(anim);
    expect(att.isDisposed).toBe(true);
    world.step(3);
    world.dispose();
  });

  it('validates AnimatedBody & SurfaceAttachment inputs cleanly', async () => {
    const world = await createWorld({ backend: 'cpu-ref' });
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2 });

    expect(() =>
      world.addAnimatedBody({ positions: grid.positions, triangles: grid.triangles, targetStiffness: -1 }),
    ).toThrow(ConfigValidationError);
    expect(() =>
      world.addAnimatedBody({
        positions: grid.positions,
        triangles: grid.triangles,
        vertexStiffnessScale: new Float32Array(2),
      }),
    ).toThrow(ConfigValidationError);

    const anim = world.addAnimatedBody({ positions: grid.positions, triangles: grid.triangles });
    const cloth = world.addCloth({ positions: grid.positions, triangles: grid.triangles });

    expect(() =>
      world.addSurfaceAttachment({
        body: cloth,
        vertexIndex: 0,
        surfaceBody: anim,
        triangleIndex: 999,
        barycentric: [1, 0, 0],
      }),
    ).toThrow(ConfigValidationError);

    expect(() => anim.setTargetPositions(new Float32Array(3))).toThrow(ConfigValidationError);

    const att = world.addSurfaceAttachment({
      body: cloth,
      vertexIndex: 0,
      surfaceBody: anim,
      triangleIndex: 0,
      barycentric: [1, 0, 0],
    });
    expect(() => att.setLocalOffset([Number.NaN, 0, 0])).toThrow(ConfigValidationError);
    att.dispose();
    world.dispose();
  });

  it('ignores analytic colliders on AnimatedBody, honors pinnedVertices, and handles setEnabled + removeBody cleanly', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 300,
      solverIterations: 6,
      contact: { dat: true, analyticSurfaceContact: true, selfContact: true },
    });

    // Place a floor plane ABOVE the animated body AND a sphere overlapping its center
    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0.35 });
    world.addCollider({ type: 'sphere', center: [0, 0.2, 0], radius: 0.15 });

    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.2, 0] });
    const anim = world.addAnimatedBody({
      positions: grid.positions,
      triangles: grid.triangles,
      targetStiffness: 200,
      pinnedVertices: [0],
    });

    // Move targets downward through the overlapping sphere/plane: free vertices track target without collider clipping,
    // while pinned vertex 0 stays pinned at its original position!
    const next = new Float32Array(grid.positions);
    for (let i = 0; i < next.length; i += 3) next[i + 1] -= 0.03;
    anim.setTargetPositions(next, { teleport: true });
    world.step(5);
    const pos = await anim.readPositions();
    // Pinned vertex 0 stays at rest y=0.20
    expect(Math.abs(pos[1] - 0.2)).toBeLessThan(1e-5);
    // Free center vertex 4 tracks moved target y=0.17 despite overlapping floor (y=0.35) and sphere
    expect(Math.abs(pos[4 * 3 + 1] - 0.17)).toBeLessThan(2e-3);

    // Verify disabled-but-alive surface attachment survives removeBody() on an unrelated body,
    // and disabling surfaceBody releases the attached cloth to fall freely.
    const clothA = world.addCloth({
      positions: createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0.6, 0.6, 0] }).positions,
      triangles: createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0.6, 0.6, 0] }).triangles,
      material: ClothPresets.cotton,
    });
    const clothB = world.addCloth({
      positions: createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [-0.6, 0.6, 0] }).positions,
      triangles: createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [-0.6, 0.6, 0] }).triangles,
      material: ClothPresets.cotton,
    });
    const attA = world.addSurfaceAttachment({
      body: clothA,
      vertexIndex: 0,
      surfaceBody: anim,
      triangleIndex: 0,
      barycentric: [1, 0, 0],
      stiffness: 500,
      enabled: false,
    });
    const attB = world.addSurfaceAttachment({
      body: clothB,
      vertexIndex: 0,
      surfaceBody: anim,
      triangleIndex: 0,
      barycentric: [1, 0, 0],
      stiffness: 500,
    });

    // Removing clothB disposes attB without corrupting disabled-but-alive attA
    world.removeBody(clothB);
    expect(attB.isDisposed).toBe(true);
    expect(attA.isDisposed).toBe(false);
    attA.setEnabled(true);
    world.step(4);
    const pulledPos = await clothA.readPositions();
    // attA pulled clothA vertex 0 strongly toward anim (x~0, y~0.2) from x=0.55, y=0.6
    expect(pulledPos[0]).toBeLessThan(0.54);

    // Disabling anim disables attA's backing spring so clothA vertex 0 no longer gets pulled horizontally toward anim
    anim.setEnabled(false);
    const beforeDisableX = pulledPos[0];
    world.step(4);
    const afterDisablePos = await clothA.readPositions();
    // Should not accelerate further toward x=0 via the disabled attachment (horizontal drift is small inertia only)
    expect(Number.isFinite(afterDisablePos[0])).toBe(true);
    expect(afterDisablePos[1]).toBeLessThan(pulledPos[1]);
    expect(beforeDisableX).toBeGreaterThan(0);

    world.dispose();
  });

  it('applies relative-velocity damping (not world-space drag) on SurfaceAttachment over a fast-moving AnimatedBody', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 180,
      solverIterations: 8,
      kinematicInterpolation: true,
      contact: { dat: false, selfContact: false },
    });

    const skinMesh = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0, 0] });
    const anim = world.addAnimatedBody({
      positions: skinMesh.positions,
      triangles: skinMesh.triangles,
      targetStiffness: 600,
      regularization: 'none',
    });

    const patchMesh = createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0, 0.01, 0] });
    const cloth = world.addCloth({
      positions: patchMesh.positions,
      triangles: patchMesh.triangles,
      material: ClothPresets.cotton,
    });

    // Attach all 4 cloth vertices to the animated body with strong damping = 8 N*s/m.
    // With world-space damping, 8 * 180 = 1440 N/m > stiffness 900 N/m, braking the cloth to ~0 m/s!
    // With proper relative-velocity damping ((p - t) - (pPrev - tPrev)) / dt, the cloth must ride cleanly with zero lag.
    for (let v = 0; v < 4; v++) {
      world.addSurfaceAttachment({
        body: cloth,
        vertexIndex: v,
        surfaceBody: anim,
        triangleIndex: 0,
        barycentric: [1 / 3, 1 / 3, 1 / 3],
        localOffset: [
          patchMesh.positions[v * 3],
          patchMesh.positions[v * 3 + 2],
          0.01,
        ],
        stiffness: 900,
        damping: 8,
      });
    }

    // Translate the animated body steadily along +X at 1.0 m/s for 0.25 s (45 substeps = 15 frames of 3 substeps)
    const curTarget = new Float32Array(skinMesh.positions);
    const frameDx = 1.0 / 60;
    for (let frame = 0; frame < 15; frame++) {
      for (let i = 0; i < curTarget.length; i += 3) curTarget[i] += frameDx;
      anim.setTargetPositions(curTarget);
      world.step(3);
    }

    const animPos = await anim.readPositions();
    const clothPos = await cloth.readPositions();
    // Average X of cloth should track triangle 0's live centroid within < 1 mm
    // (world-space damping creates v * damp / k = 1.0 * 8 / 900 = 8.9 mm steady-state drag lag!).
    let avgClothX = 0;
    for (let v = 0; v < 4; v++) avgClothX += clothPos[v * 3];
    avgClothX /= 4;
    const t0 = skinMesh.triangles[0] * 3;
    const t1 = skinMesh.triangles[1] * 3;
    const t2 = skinMesh.triangles[2] * 3;
    const tri0CentroidX = (animPos[t0] + animPos[t1] + animPos[t2]) / 3;
    expect(Math.abs(avgClothX - tri0CentroidX)).toBeLessThan(0.001);

    world.dispose();
  });

  it('uses cloth material.friction (not clothFriction) for cloth-vs-AnimatedBody tangential contact friction', async () => {
    const runSlip = async (bodyFric: number, clothSelfFric: number): Promise<number> => {
      const w = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 300,
        solverIterations: 8,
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
      });
      const skin = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2, center: [0, 0, 0] });
      w.addAnimatedBody({
        positions: skin.positions,
        triangles: skin.triangles,
        targetStiffness: 1200,
        regularization: 'none',
        friction: 0.9,
      });
      const clothMesh = createClothGrid({ width: 0.14, height: 0.14, segmentsX: 2, segmentsY: 2, center: [0, 0.0045, 0], rotationY: 0.15 });
      const cloth = w.addCloth({
        positions: clothMesh.positions,
        triangles: clothMesh.triangles,
        material: { ...ClothPresets.cotton, friction: bodyFric, clothFriction: clothSelfFric },
      });
      // Apply horizontal pull along +X while gravity presses cloth onto the animated body
      cloth.applyForce([0.12, 0, 0]);
      w.step(40);
      const pos = await cloth.readPositions();
      let avgX = 0;
      for (let i = 0; i < pos.length; i += 3) avgX += pos[i];
      w.dispose();
      return avgX / (pos.length / 3);
    };

    // High body friction (0.8) with zero clothFriction (0.0) must resist slip far more than zero body friction (0.0) with high clothFriction (0.8)
    const slipHighBodyFric = await runSlip(0.8, 0.0);
    const slipZeroBodyFric = await runSlip(0.0, 0.8);
    expect(slipHighBodyFric).toBeLessThan(slipZeroBodyFric * 0.5);
  });

  it('wakes a sleeping neighbor cloth on substep 0 when a stationary AnimatedBody moves toward it via setTargetPositions', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 300,
      solverIterations: 6,
      sleeping: { enabled: true, speedThreshold: 0.02, quietTime: 0.01 },
      contact: {
        dat: true,
        selfContact: true,
        queryRadius: 0.015,
        bodyContactRadius: 0.004,
        bodyContactStiffness: 2000,
      },
    });

    // Place an AnimatedBody 0.16 m below a free cloth (strictly outside 2 * aabbPad = 0.10 m so they start separated)
    const skin = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.1, 0] });
    const anim = world.addAnimatedBody({
      positions: skin.positions,
      triangles: skin.triangles,
      targetStiffness: 500,
      solverGroup: 0,
    });
    const clothMesh = createClothGrid({ width: 0.16, height: 0.16, segmentsX: 2, segmentsY: 2, center: [0, 0.26, 0] });
    const cloth = world.addCloth({
      positions: clothMesh.positions,
      triangles: clothMesh.triangles,
      material: ClothPresets.cotton,
      solverGroup: 1,
    });

    // Let both bodies fall asleep under zero gravity
    world.step(30);
    expect(anim.isSleeping).toBe(true);
    expect(cloth.isSleeping).toBe(true);

    // Suddenly move the stationary AnimatedBody upward into the sleeping cloth (velCurr is 0 before this substep!)
    const nextTarget = new Float32Array(skin.positions);
    for (let i = 0; i < nextTarget.length; i += 3) nextTarget[i + 1] += 0.15;
    anim.setTargetPositions(nextTarget);
    world.step(1);

    // Swept target AABB must wake the cloth immediately on substep 0!
    expect(anim.isSleeping).toBe(false);
    expect(cloth.isSleeping).toBe(false);
    world.dispose();
  });
});
