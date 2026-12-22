import { describe, expect, it } from 'vitest';
import { createClothGrid, createWorld } from '../../src/index.ts';

describe('Surface attachment sleep lifecycle', () => {
  it('lets a cloth sleep while its host is disabled, then wakes it when the host re-enables', async () => {
    const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0], fixedDt: 1 / 300,
      sleeping: { enabled: true, speedThreshold: 0.02, quietTime: 0.01 },
      contact: { selfContact: false, dat: false } });
    try {
      const skin = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0, 0] });
      const garment = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0.5, 0] });
      const host = world.addAnimatedBody({ ...skin, enabled: false });
      const cloth = world.addCloth(garment);
      world.addSurfaceAttachment({ body: cloth, vertexIndex: 0, surfaceBody: host, triangleIndex: 0,
        barycentric: [1, 0, 0], stiffness: 1000 });
      world.step(30);
      const settled = await cloth.readPositions();
      expect(cloth.isSleeping).toBe(true);
      world.step(1);
      expect(world.getStats().lastSubstepCount).toBe(0);
      host.setEnabled(true);
      expect(cloth.isSleeping).toBe(false);
      world.step(10);
      const pulled = await cloth.readPositions();
      expect(pulled[1]).toBeLessThan(settled[1] - 1e-5);
    } finally { world.dispose(); }
  });
});
