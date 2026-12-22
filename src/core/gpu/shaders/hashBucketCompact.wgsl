// 16-bucket distance-sorted pair scatter compaction (VT + EE).
// Adapted from zhojyu/nedo/nedo/collision/counting.py onto our adaptive 2-tier WGSL spatial hash.
// Dispatched indirectly via refreshVtPairWg / refreshEePairWg ONLY when a spatial-hash refresh ran.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct BucketCompactParams {
  vtCap: u32,
  eeCap: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: BucketCompactParams;
@group(0) @binding(1) var<storage, read> vtPairsRaw: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> eePairsRaw: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> vtPairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> eePairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> counters: array<atomic<u32>>; // [0]=vtCount, [1]=eeCount, [4..19]=vtCursors, [20..35]=eeCursors

@compute @workgroup_size(64)
fn bucket_scatter_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = min(atomicLoad(&counters[0u]), params.vtCap);
  if (idx >= total) { return; }
  let raw = vtPairsRaw[idx];
  let bucket = raw.y >> 28u;
  let fId = raw.y & 0x0fffffffu;
  let dst = atomicAdd(&counters[4u + bucket], 1u);
  if (dst < params.vtCap) {
    vtPairs[dst] = vec2<u32>(raw.x, fId);
  }
}

@compute @workgroup_size(64)
fn bucket_scatter_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = min(atomicLoad(&counters[1u]), params.eeCap);
  if (idx >= total) { return; }
  let raw = eePairsRaw[idx];
  let bucket = raw.y >> 28u;
  let e1 = raw.y & 0x0fffffffu;
  let dst = atomicAdd(&counters[20u + bucket], 1u);
  if (dst < params.eeCap) {
    eePairs[dst] = vec2<u32>(raw.x, e1);
  }
}
