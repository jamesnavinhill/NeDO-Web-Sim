import { expect, it } from 'vitest';
import { ConfigValidationError, createClothGrid, createWorld } from '../../src/index.ts';

it('rejects invalid surface attachment force caps and velocity damping without creating a constraint', async () => {
  const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0] });
  try {
    const mesh = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
    const host = world.addAnimatedBody(mesh);
    const garment = world.addCloth(mesh);
    const desc = { body: garment, surfaceBody: host, vertexIndex: 0, triangleIndex: 0, barycentric: [1, 0, 0] as const };
    for (const field of ['damping', 'maxForce'] as const) {
      for (const value of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -1]) {
        expect(() => world.addSurfaceAttachment({ ...desc, [field]: value }), `${field}=${value}`).toThrow(ConfigValidationError);
      }
    }
    const valid = world.addSurfaceAttachment({ ...desc, maxForce: 0, damping: 0 });
    expect(valid.isDisposed).toBe(false);
    valid.dispose();
  } finally { world.dispose(); }
});
