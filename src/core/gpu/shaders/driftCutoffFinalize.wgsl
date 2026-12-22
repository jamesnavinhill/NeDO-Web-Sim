// 1-thread distance-bucket cutoff finalizer writing active pair counts and indirect workgroup args
// using exact min(2 * D_max, W_rel) relative-drift bound + world-scale separation slack.
// Separate bind group from driftCutoff.wgsl so indirectArgs is never writable in indirect-dispatched passes.
// Storage buffers: 2 (<= 8 WebGPU baseline limit).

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
@group(0) @binding(1) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> indirectArgs: array<u32>;

fn is_finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 1e30);
}

fn ord_u32_to_f32(o: u32) -> f32 {
  let mask = select(0xffffffffu, 0x80000000u, (o & 0x80000000u) != 0u);
  return bitcast<f32>(o ^ mask);
}

fn reset_drift_slots() {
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

fn compute_drift_bound() -> vec2<f32> {
  // Returns (dBound, worldScale)
  let dMax = sqrt(max(bitcast<f32>(atomicLoad(&counters[68u])), 0.0));
  var dBound = 2.0 * dMax;
  let sc = max(1.0, bitcast<f32>(atomicLoad(&counters[78u])));
  if (atomicLoad(&counters[79u]) != 0u) {
    let lx = atomicLoad(&counters[80u]);
    let ly = atomicLoad(&counters[81u]);
    let lz = atomicLoad(&counters[82u]);
    let hx = atomicLoad(&counters[83u]);
    let hy = atomicLoad(&counters[84u]);
    let hz = atomicLoad(&counters[85u]);
    if (hx >= lx && hy >= ly && hz >= lz) {
      let wx = ord_u32_to_f32(hx) - ord_u32_to_f32(lx);
      let wy = ord_u32_to_f32(hy) - ord_u32_to_f32(ly);
      let wz = ord_u32_to_f32(hz) - ord_u32_to_f32(lz);
      let wRel = sqrt(max(0.0, wx * wx + wy * wy + wz * wz));
      if (is_finite_f32(wRel) && wRel < dBound) {
        dBound = wRel;
      }
    }
  }
  return vec2<f32>(dBound, sc);
}

fn bucket_cutoff_idx(cutoff: f32, queryRadius: f32) -> u32 {
  if (!(queryRadius > 0.0) || !is_finite_f32(cutoff)) {
    return 15u;
  }
  var k = 0u;
  if (BUCKET_FRACS[k + 8u] * queryRadius <= cutoff) { k = k + 8u; }
  if (BUCKET_FRACS[k + 4u] * queryRadius <= cutoff) { k = k + 4u; }
  if (BUCKET_FRACS[k + 2u] * queryRadius <= cutoff) { k = k + 2u; }
  if (BUCKET_FRACS[k + 1u] * queryRadius <= cutoff) { k = k + 1u; }
  return k;
}

@compute @workgroup_size(1)
fn finalize_contact_cutoff() {
  let vtTotal = min(atomicLoad(&counters[0u]), params.vtCap);
  let eeTotal = min(atomicLoad(&counters[1u]), params.eeCap);
  if (vtTotal == 0u && eeTotal == 0u) {
    reset_drift_slots();
    atomicStore(&counters[70u], 0u);
    atomicStore(&counters[71u], 0u);
    atomicStore(&counters[74u], 0u);
    atomicStore(&counters[75u], 0u);
    indirectArgs[33u] = 0u; indirectArgs[34u] = 1u; indirectArgs[35u] = 1u;
    indirectArgs[36u] = 0u; indirectArgs[37u] = 1u; indirectArgs[38u] = 1u;
    return;
  }

  let ds = compute_drift_bound();
  let dBound = ds.x;
  let sc = ds.y;
  reset_drift_slots();
  let eps = max(1e-6, 4.0 * 1.1920929e-7 * sc);
  let cutoff = (params.contactRadius + dBound) * 1.002 + max(1e-4, 68.0 * eps + 1e-5 * sc);
  let k = bucket_cutoff_idx(cutoff, params.queryRadius);
  let vtActive = min(atomicLoad(&counters[36u + k]), vtTotal);
  let eeActive = min(atomicLoad(&counters[52u + k]), eeTotal);

  atomicStore(&counters[70u], vtActive);
  atomicStore(&counters[71u], eeActive);
  atomicStore(&counters[74u], k);
  atomicStore(&counters[75u], k);

  indirectArgs[33u] = select(0u, (vtActive + 63u) / 64u, vtActive > 0u);
  indirectArgs[34u] = 1u;
  indirectArgs[35u] = 1u;
  indirectArgs[36u] = select(0u, (eeActive + 63u) / 64u, eeActive > 0u);
  indirectArgs[37u] = 1u;
  indirectArgs[38u] = 1u;
}

@compute @workgroup_size(1)
fn finalize_dat_cutoff() {
  let vtTotal = min(atomicLoad(&counters[0u]), params.vtCap);
  let eeTotal = min(atomicLoad(&counters[1u]), params.eeCap);
  if (vtTotal == 0u && eeTotal == 0u) {
    reset_drift_slots();
    atomicStore(&counters[72u], 0u);
    atomicStore(&counters[73u], 0u);
    atomicStore(&counters[76u], 0u);
    atomicStore(&counters[77u], 0u);
    for (var s = 39u; s < 51u; s = s + 3u) {
      indirectArgs[s] = 0u;
      indirectArgs[s + 1u] = 1u;
      indirectArgs[s + 2u] = 1u;
    }
    return;
  }

  let s2Bits = atomicLoad(&counters[69u]);
  let ds = compute_drift_bound();
  let dBound = ds.x;
  let sc = ds.y;
  let sMax = sqrt(max(bitcast<f32>(s2Bits), 0.0));
  reset_drift_slots();

  var vtActive = 0u;
  var eeActive = 0u;
  var k = 0u;
  // Exact zero-motion skip: if maxDispSq == 0 across all active surface vertices, DAT fractions stay 1.0 identically!
  if (s2Bits != 0u) {
    let eps = max(1e-6, 4.0 * 1.1920929e-7 * sc);
    let cutoff = (dBound + 2.0 * sMax) * 1.002 + max(2e-4, 68.0 * eps + 1e-5 * sc);
    k = bucket_cutoff_idx(cutoff, params.queryRadius);
    vtActive = min(atomicLoad(&counters[36u + k]), vtTotal);
    eeActive = min(atomicLoad(&counters[52u + k]), eeTotal);
  }

  atomicStore(&counters[72u], vtActive);
  atomicStore(&counters[73u], eeActive);
  atomicStore(&counters[76u], k);
  atomicStore(&counters[77u], k);

  let vtWg = select(0u, (vtActive + 63u) / 64u, vtActive > 0u);
  let eeWg = select(0u, (eeActive + 63u) / 64u, eeActive > 0u);
  indirectArgs[39u] = vtWg; indirectArgs[40u] = 1u; indirectArgs[41u] = 1u;
  indirectArgs[42u] = eeWg; indirectArgs[43u] = 1u; indirectArgs[44u] = 1u;

  let didRefresh = indirectArgs[12u] != 0u;
  indirectArgs[45u] = select(0u, vtWg, didRefresh); indirectArgs[46u] = 1u; indirectArgs[47u] = 1u;
  indirectArgs[48u] = select(0u, eeWg, didRefresh); indirectArgs[49u] = 1u; indirectArgs[50u] = 1u;
}
