// Per-iteration vertex drift & displacement reduction + exact 16-bucket cutoff indirect dispatch.
// Adapted from zhojyu/nedo/nedo/collision/dat.py and nedo/energy/kernels.py.
// Split into two bind groups so reduce passes (which may be dispatched via indirectArgs) never
// bind indirectArgs as writable storage in the same synchronization scope!
// Storage buffers: <= 4 per entry point (<= 8 WebGPU baseline limit).

struct DriftCutoffParams {
  numVerts: u32,
  queryRadius: f32,
  contactRadius: f32,
  vtCap: u32,
  eeCap: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

var<private> BUCKET_FRACS: array<f32, 16> = array<f32, 16>(
  0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.36, 0.42,
  0.48, 0.54, 0.60, 0.66, 0.72, 0.78, 0.85, 0.92,
);

@group(0) @binding(0) var<uniform> params: DriftCutoffParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> refPos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

var<workgroup> smMaxDriftSq: array<f32, 64>;
var<workgroup> smMaxDispSq: array<f32, 64>;

fn is_finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 1e30);
}

@compute @workgroup_size(1)
fn reset_drift_contact() {
  atomicStore(&counters[68u], 0u);
}

@compute @workgroup_size(64)
fn reduce_drift_contact(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = gid.x;
  let lane = lid.x;
  var d2 = 0.0;
  if (i < params.numVerts) {
    let cur = candPin[i];
    let flags = bitcast<u32>(cur.w);
    if ((flags & 0x80000000u) != 0u && (flags & 0x20000000u) == 0u) {
      let diff = cur.xyz - refPos[i].xyz;
      let val = dot(diff, diff);
      d2 = select(1e20, val, is_finite_f32(val));
    }
  }
  smMaxDriftSq[lane] = d2;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smMaxDriftSq[lane] = max(smMaxDriftSq[lane], smMaxDriftSq[lane + s]);
    }
    workgroupBarrier();
  }
  if (lane == 0u && smMaxDriftSq[0] > 0.0) {
    atomicMax(&counters[68u], bitcast<u32>(smMaxDriftSq[0]));
  }
}

@compute @workgroup_size(1)
fn reset_drift_disp_dat() {
  atomicStore(&counters[68u], 0u);
  atomicStore(&counters[69u], 0u);
}

@compute @workgroup_size(64)
fn reduce_drift_disp_dat(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = gid.x;
  let lane = lid.x;
  var drift2 = 0.0;
  var disp2 = 0.0;
  if (i < params.numVerts) {
    let cur = candPin[i];
    let flags = bitcast<u32>(cur.w);
    if ((flags & 0x80000000u) != 0u && (flags & 0x20000000u) == 0u) {
      let diff = cur.xyz - refPos[i].xyz;
      let vDrift = dot(diff, diff);
      drift2 = select(1e20, vDrift, is_finite_f32(vDrift));
      let d = dispBuf[i].xyz;
      let vDisp = dot(d, d);
      disp2 = select(1e20, vDisp, is_finite_f32(vDisp));
    }
  }
  smMaxDriftSq[lane] = drift2;
  smMaxDispSq[lane] = disp2;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smMaxDriftSq[lane] = max(smMaxDriftSq[lane], smMaxDriftSq[lane + s]);
      smMaxDispSq[lane] = max(smMaxDispSq[lane], smMaxDispSq[lane + s]);
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    if (smMaxDriftSq[0] > 0.0) {
      atomicMax(&counters[68u], bitcast<u32>(smMaxDriftSq[0]));
    }
    if (smMaxDispSq[0] > 0.0) {
      atomicMax(&counters[69u], bitcast<u32>(smMaxDispSq[0]));
    }
  }
}
