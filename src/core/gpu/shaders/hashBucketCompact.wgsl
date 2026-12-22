// 16-bucket distance-sorted pair scatter compaction (VT + EE) with workgroup-local 16-bin histogram.
// Reduces global atomic contention by up to 64x (at most 1 global atomic per active bucket per workgroup).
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

var<workgroup> smCounts: array<atomic<u32>, 16>;
var<workgroup> smBases: array<u32, 16>;

@compute @workgroup_size(64)
fn bucket_scatter_vt(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lane = lid.x;
  if (lane < 16u) {
    atomicStore(&smCounts[lane], 0u);
  }
  workgroupBarrier();

  let idx = gid.x;
  let total = min(atomicLoad(&counters[0u]), params.vtCap);
  let valid = idx < total;
  var raw = vec2<u32>(0u, 0u);
  var bucket = 0u;
  var localOff = 0u;
  if (valid) {
    raw = vtPairsRaw[idx];
    bucket = raw.y >> 28u;
    localOff = atomicAdd(&smCounts[bucket], 1u);
  }
  workgroupBarrier();

  if (lane < 16u) {
    let c = atomicLoad(&smCounts[lane]);
    if (c > 0u) {
      smBases[lane] = atomicAdd(&counters[4u + lane], c);
    }
  }
  workgroupBarrier();

  if (valid) {
    let dst = smBases[bucket] + localOff;
    if (dst < params.vtCap) {
      vtPairs[dst] = vec2<u32>(raw.x, raw.y & 0x0fffffffu);
    }
  }
}

@compute @workgroup_size(64)
fn bucket_scatter_ee(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lane = lid.x;
  if (lane < 16u) {
    atomicStore(&smCounts[lane], 0u);
  }
  workgroupBarrier();

  let idx = gid.x;
  let total = min(atomicLoad(&counters[1u]), params.eeCap);
  let valid = idx < total;
  var raw = vec2<u32>(0u, 0u);
  var bucket = 0u;
  var localOff = 0u;
  if (valid) {
    raw = eePairsRaw[idx];
    bucket = raw.y >> 28u;
    localOff = atomicAdd(&smCounts[bucket], 1u);
  }
  workgroupBarrier();

  if (lane < 16u) {
    let c = atomicLoad(&smCounts[lane]);
    if (c > 0u) {
      smBases[lane] = atomicAdd(&counters[20u + lane], c);
    }
  }
  workgroupBarrier();

  if (valid) {
    let dst = smBases[bucket] + localOff;
    if (dst < params.eeCap) {
      eePairs[dst] = vec2<u32>(raw.x, raw.y & 0x0fffffffu);
    }
  }
}
