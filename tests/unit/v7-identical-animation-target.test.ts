import { expect, it } from 'vitest';
import { createClothGrid, createWorld } from '../../src/index.ts';

it('keeps an idle animated body asleep when the same animation pose is submitted every frame', async () => {
  const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0], fixedDt: 1 / 300,
    sleeping: { enabled: true, speedThreshold: 0.02, quietTime: 0.01 },
    contact: { dat: false, selfContact: false } });
  try {
    const mesh = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2 });
    const body = world.addAnimatedBody({ ...mesh, targetStiffness: 500 });
    world.step(30);
    expect(body.isSleeping).toBe(true);
    for (let frame = 0; frame < 5; frame++) {
      body.setTargetPositions(mesh.positions);
      world.step(1);
      expect(body.isSleeping).toBe(true);
      expect(world.getStats().lastSubstepCount).toBe(0);
    }
    const moved = new Float32Array(mesh.positions);
    for (let i = 0; i < moved.length; i += 3) moved[i + 1] += 0.05;
    body.setTargetPositions(moved);
    expect(body.isSleeping).toBe(false);
    world.step(1);
    expect(world.getStats().lastSubstepCount).toBe(1);
  } finally { world.dispose(); }
});
