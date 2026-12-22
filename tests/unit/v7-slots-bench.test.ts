import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { createClothGrid, createWorld, type SurfaceAttachmentHandle } from '../../src/index.ts';

// Optional CPU-side packing/telemetry measurement, not a physics FPS benchmark.
// NEDO_BENCH_OUT=/tmp/slots.json npx vitest run tests/unit/v7-slots-bench.test.ts
it.skipIf(!process.env.NEDO_BENCH_OUT)('bench surface attachment synchronization', async () => {
  const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0], contact: { dat: false, selfContact: false } });
  try {
    const anchors: SurfaceAttachmentHandle[] = [];
    for (let n = 0; n < 40; n++) {
      const mesh = createClothGrid({ width: 0.5, height: 0.5, segmentsX: 9, segmentsY: 9, center: [n * 2, 0.5, 0] });
      const host = world.addAnimatedBody(mesh);
      const garment = world.addCloth({ ...mesh, solverGroup: 2 * n + 1 });
      for (let v = 0; v < garment.vertexCount; v++) {
        anchors.push(world.addSurfaceAttachment({ body: garment, surfaceBody: host, vertexIndex: v,
          triangleIndex: v, barycentric: [1, 0, 0], stiffness: 10 }));
      }
    }
    await world.readTelemetry();
    const times: number[] = [];
    for (let i = 0; i < 55; i++) {
      anchors[0].setLocalOffset([0, 0, 0.001 * (i % 2)]);
      const start = performance.now();
      await world.readTelemetry();
      if (i >= 5) times.push(performance.now() - start);
    }
    times.sort((a, b) => a - b);
    writeFileSync(process.env.NEDO_BENCH_OUT!, JSON.stringify({ n: anchors.length, p50: times[25], p95: times[47] }));
  } finally { world.dispose(); }
});
