import { expect, it } from 'vitest';
import { createClothGrid, createWorld } from '../../src/index.ts';

it('syncs large attachment batches without scanning the springs array per attachment', async () => {
  const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0], contact: { dat: false, selfContact: false } });
  try {
    const mesh = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 16, segmentsY: 16 });
    const host = world.addAnimatedBody(mesh);
    const garment = world.addCloth(mesh);
    const anchors = Array.from({ length: garment.vertexCount }, (_, vertexIndex) => world.addSurfaceAttachment({
      body: garment, surfaceBody: host, vertexIndex, triangleIndex: Math.min(vertexIndex, host.triangleCount - 1), barycentric: [1, 0, 0], stiffness: 100,
    }));
    await world.readTelemetry();
    const springs = (world as unknown as { springs: unknown[] }).springs;
    const original = springs.indexOf;
    let linearSearches = 0;
    springs.indexOf = function (...args) { linearSearches++; return original.apply(this, args); };
    try {
      anchors[0].setLocalOffset([0, 0, 0.003]);
      await world.readTelemetry();
    } finally { springs.indexOf = original; }
    expect(linearSearches).toBe(0);
  } finally { world.dispose(); }
});

it('keeps live surface target slots correct after preceding constraints are disposed', async () => {
  const run = async (repack: boolean) => {
    const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0], contact: { dat: false, selfContact: false } });
    try {
      const skin = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
      const host = world.addAnimatedBody({ ...skin, pinnedVertices: [0, 1, 2, 3] });
      const garment = world.addCloth(createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0.7, 0] }));
      const dummySpring = repack ? world.addSpring({ body: garment, vertexIndex: 1, target: [0, 0, 0], stiffness: 0 }) : undefined;
      const dummyAtt = repack ? world.addSurfaceAttachment({ body: garment, surfaceBody: host, vertexIndex: 2, triangleIndex: 0, barycentric: [1, 0, 0], enabled: false }) : undefined;
      const anchor = world.addSurfaceAttachment({ body: garment, surfaceBody: host, vertexIndex: 0, triangleIndex: 0, barycentric: [1, 0, 0], stiffness: 100 });
      await world.readTelemetry();
      dummySpring?.dispose(); dummyAtt?.dispose();
      anchor.setLocalOffset([0.03, 0, 0]);
      world.step(4);
      return await garment.readPositions();
    } finally { world.dispose(); }
  };
  expect(await run(true)).toEqual(await run(false));
});
