import { expect, it } from 'vitest';
import { createClothGrid, createWorld } from '../../src/index.ts';

it('does not reapply animation displacement accrued while a vertex was pinned', async () => {
  const run = async (teleport: boolean) => {
    const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0],
      contact: { dat: false, selfContact: false }, fixedDt: 1 / 300 });
    try {
      const mesh = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
      // All vertices are pinned while the target moves. The physical scene is
      // identical whether the animation target is snapped or advanced normally.
      const body = world.addAnimatedBody({ ...mesh, pinnedVertices: [0, 1, 2, 3], regularization: 'none', targetStiffness: 100 });
      world.step(1);
      const targets = new Float32Array(mesh.positions);
      for (let i = 0; i < targets.length; i += 3) targets[i + 1] += 0.1;
      body.setTargetPositions(targets, { teleport });
      body.setPinTargets([0, 1, 2, 3], targets);
      world.step(1);
      const before = await body.readPositions();
      expect(before[1]).toBeCloseTo(targets[1], 6);
      body.unpinVertex(0);
      world.step(1);
      return await body.readPositions();
    } finally { world.dispose(); }
  };
  const ordinary = await run(false);
  const snapped = await run(true);
  for (let i = 0; i < ordinary.length; i++) expect(ordinary[i]).toBeCloseTo(snapped[i], 6);
});
