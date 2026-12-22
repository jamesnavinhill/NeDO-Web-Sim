// Per-iteration vertex drift & displacement reduction with relative-drift bounding box (W_rel)
// and world-coordinate scale (sc) for exact 16-bucket distance-cutoff indirect dispatch.
// Adapted from zhojyu/nedo/nedo/collision/dat.py and nedo/energy/kernels.py.
// Split into two bind groups so reduce passes (dispatched via indirectArgs) never bind
// indirectArgs as writable storage in the same synchronization scope!
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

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

@group(0) @binding(0) var<uniform> params: DriftCutoffParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> refPos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dispBuf: array<vec4<f32>>;
// counters layout (96 u32s):
//   [68]=maxDriftSq, [69]=maxDispSq, [78]=maxCoordAbs (>=1.0), [79]=hasSamples,
//   [80..82]=minDrift.xyz (ord_u32), [83..85]=maxDrift.xyz (ord_u32)
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

var<workgroup> smMaxDriftSq: array<f32, 64>;
var<workgroup> smMaxDispSq: array<f32, 64>;
var<workgroup> smMaxCoord: array<f32, 64>;
var<workgroup> smMinD: array<vec3<f32>, 64>;
var<workgroup> smMaxD: array<vec3<f32>, 64>;
var<workgroup> smHas: array<u32, 64>;

fn is_finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 1e30);
}

fn f32_to_ord_u32(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  let mask = select(0x80000000u, 0xffffffffu, (b & 0x80000000u) != 0u);
  return b ^ mask;
}

@compute @workgroup_size(1)
fn reset_drift_contact() {
  atomicStore(&counters[68u], 0u);
  atomicStore(&counters[78u], 0x3f800000u); // 1.0
  atomicStore(&counters[79u], 0u);
  atomicStore(&counters[80u], 0xffffffffu);
  atomicStore(&counters[81u], 0xffffffffu);
  atomicStore(&counters[82u], 0xffffffffu);
  atomicStore(&counters[83u], 0u);
  atomicStore(&counters[84u], 0u);
  atomicStore(&counters[85u], 0u);
}

@compute @workgroup_size(64)
fn reduce_drift_contact(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = gid.x;
  let lane = lid.x;
  var d2 = 0.0;
  var sc = 1.0;
  var lo = vec3<f32>(1e30);
  var hi = vec3<f32>(-1e30);
  var has = 0u;
  if (i < params.numVerts) {
    let cur = candPin[i];
    let flags = bitcast<u32>(cur.w);
    if ((flags & 0x80000000u) != 0u && (flags & 0x20000000u) == 0u) {
      has = 1u;
      let diff = cur.xyz - refPos[i].xyz;
      let val = dot(diff, diff);
      let ok = is_finite_f32(val) && is_finite_f32(cur.x) && is_finite_f32(cur.y) && is_finite_f32(cur.z);
      if (ok) {
        d2 = val;
        lo = diff;
        hi = diff;
        let a = abs(cur.xyz);
        sc = max(1.0, max(a.x, max(a.y, a.z)));
      } else {
        d2 = 1e20;
        lo = vec3<f32>(-1e10);
        hi = vec3<f32>(1e10);
        sc = 1e10;
      }
    }
  }
  smMaxDriftSq[lane] = d2;
  smMaxCoord[lane] = sc;
  smMinD[lane] = lo;
  smMaxD[lane] = hi;
  smHas[lane] = has;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smMaxDriftSq[lane] = max(smMaxDriftSq[lane], smMaxDriftSq[lane + s]);
      smMaxCoord[lane] = max(smMaxCoord[lane], smMaxCoord[lane + s]);
      smMinD[lane] = min(smMinD[lane], smMinD[lane + s]);
      smMaxD[lane] = max(smMaxD[lane], smMaxD[lane + s]);
      smHas[lane] = smHas[lane] | smHas[lane + s];
    }
    workgroupBarrier();
  }
  if (lane == 0u && smHas[0] != 0u) {
    atomicStore(&counters[79u], 1u);
    if (smMaxDriftSq[0] > 0.0) {
      atomicMax(&counters[68u], bitcast<u32>(smMaxDriftSq[0]));
    }
    atomicMax(&counters[78u], bitcast<u32>(smMaxCoord[0]));
    atomicMin(&counters[80u], f32_to_ord_u32(smMinD[0].x));
    atomicMin(&counters[81u], f32_to_ord_u32(smMinD[0].y));
    atomicMin(&counters[82u], f32_to_ord_u32(smMinD[0].z));
    atomicMax(&counters[83u], f32_to_ord_u32(smMaxD[0].x));
    atomicMax(&counters[84u], f32_to_ord_u32(smMaxD[0].y));
    atomicMax(&counters[85u], f32_to_ord_u32(smMaxD[0].z));
  }
}

@compute @workgroup_size(1)
fn reset_drift_disp_dat() {
  atomicStore(&counters[68u], 0u);
  atomicStore(&counters[69u], 0u);
  atomicStore(&counters[78u], 0x3f800000u); // 1.0
  atomicStore(&counters[79u], 0u);
  atomicStore(&counters[80u], 0xffffffffu);
  atomicStore(&counters[81u], 0xffffffffu);
  atomicStore(&counters[82u], 0xffffffffu);
  atomicStore(&counters[83u], 0u);
  atomicStore(&counters[84u], 0u);
  atomicStore(&counters[85u], 0u);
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
  var sc = 1.0;
  var lo = vec3<f32>(1e30);
  var hi = vec3<f32>(-1e30);
  var has = 0u;
  if (i < params.numVerts) {
    let cur = candPin[i];
    let flags = bitcast<u32>(cur.w);
    if ((flags & 0x80000000u) != 0u && (flags & 0x20000000u) == 0u) {
      has = 1u;
      let diff = cur.xyz - refPos[i].xyz;
      let vDrift = dot(diff, diff);
      let d = dispBuf[i].xyz;
      let vDisp = dot(d, d);
      let ok = is_finite_f32(vDrift) && is_finite_f32(vDisp) &&
               is_finite_f32(cur.x) && is_finite_f32(cur.y) && is_finite_f32(cur.z);
      if (ok) {
        drift2 = vDrift;
        disp2 = vDisp;
        lo = diff;
        hi = diff;
        let a = max(abs(cur.xyz), abs(cur.xyz + d));
        sc = max(1.0, max(a.x, max(a.y, a.z)));
      } else {
        drift2 = 1e20;
        disp2 = 1e20;
        lo = vec3<f32>(-1e10);
        hi = vec3<f32>(1e10);
        sc = 1e10;
      }
    }
  }
  smMaxDriftSq[lane] = drift2;
  smMaxDispSq[lane] = disp2;
  smMaxCoord[lane] = sc;
  smMinD[lane] = lo;
  smMaxD[lane] = hi;
  smHas[lane] = has;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smMaxDriftSq[lane] = max(smMaxDriftSq[lane], smMaxDriftSq[lane + s]);
      smMaxDispSq[lane] = max(smMaxDispSq[lane], smMaxDispSq[lane + s]);
      smMaxCoord[lane] = max(smMaxCoord[lane], smMaxCoord[lane + s]);
      smMinD[lane] = min(smMinD[lane], smMinD[lane + s]);
      smMaxD[lane] = max(smMaxD[lane], smMaxD[lane + s]);
      smHas[lane] = smHas[lane] | smHas[lane + s];
    }
    workgroupBarrier();
  }
  if (lane == 0u && smHas[0] != 0u) {
    atomicStore(&counters[79u], 1u);
    if (smMaxDriftSq[0] > 0.0) {
      atomicMax(&counters[68u], bitcast<u32>(smMaxDriftSq[0]));
    }
    if (smMaxDispSq[0] > 0.0) {
      atomicMax(&counters[69u], bitcast<u32>(smMaxDispSq[0]));
    }
    atomicMax(&counters[78u], bitcast<u32>(smMaxCoord[0]));
    atomicMin(&counters[80u], f32_to_ord_u32(smMinD[0].x));
    atomicMin(&counters[81u], f32_to_ord_u32(smMinD[0].y));
    atomicMin(&counters[82u], f32_to_ord_u32(smMinD[0].z));
    atomicMax(&counters[83u], f32_to_ord_u32(smMaxD[0].x));
    atomicMax(&counters[84u], f32_to_ord_u32(smMaxD[0].y));
    atomicMax(&counters[85u], f32_to_ord_u32(smMaxD[0].z));
  }
}
