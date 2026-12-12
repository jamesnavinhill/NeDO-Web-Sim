import { describe, expect, it } from 'vitest';
import { buildFlatBvh } from '../../src/core/gpu/bvhBuilder.ts';
import { ConfigValidationError } from '../../src/core/types.ts';

describe('triangle-mesh collider BVH input', () => {
  const valid = new Float32Array([0, 0, 0, 0, 0, 1, 1, 0, 0]);
  const triangle = new Uint32Array([0, 1, 2]);

  it('rejects broken position and index buffers rather than returning invalid bounds', () => {
    expect(() => buildFlatBvh(valid, new Uint32Array([0, 1, 3]))).toThrow(ConfigValidationError);
    expect(() => buildFlatBvh(valid, new Uint32Array([]))).toThrow(ConfigValidationError);
    expect(() => buildFlatBvh(valid, new Uint16Array([0, 1]))).toThrow(ConfigValidationError);
    expect(() => buildFlatBvh(valid.subarray(0, 8), triangle)).toThrow(ConfigValidationError);
    const bad = valid.slice();
    bad[8] = NaN;
    expect(() => buildFlatBvh(bad, triangle)).toThrow(ConfigValidationError);

    const root = buildFlatBvh(valid, triangle);
    expect(root.triCount).toBe(1);
    expect(Array.from(root.nodes.subarray(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(root.nodes.subarray(4, 7))).toEqual([1, 0, 1]);
  });
});
