// 1-thread distance-bucket cutoff finalizer writing active pair counts and indirect workgroup args.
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
    atomicStore(&counters[68u], 0u);
    atomicStore(&counters[70u], 0u);
    atomicStore(&counters[71u], 0u);
    atomicStore(&counters[74u], 0u);
    atomicStore(&counters[75u], 0u);
    indirectArgs[33u] = 0u; indirectArgs[34u] = 1u; indirectArgs[35u] = 1u;
    indirectArgs[36u] = 0u; indirectArgs[37u] = 1u; indirectArgs[38u] = 1u;
    return;
  }

  let dMax = sqrt(max(bitcast<f32>(atomicLoad(&counters[68u])), 0.0));
  atomicStore(&counters[68u], 0u);
  let cutoff = (params.contactRadius + 2.0 * dMax) * 1.002 + 1e-4;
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
    atomicStore(&counters[68u], 0u);
    atomicStore(&counters[69u], 0u);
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

  let dMax = sqrt(max(bitcast<f32>(atomicLoad(&counters[68u])), 0.0));
  let sMax = sqrt(max(bitcast<f32>(atomicLoad(&counters[69u])), 0.0));
  atomicStore(&counters[68u], 0u);
  atomicStore(&counters[69u], 0u);
  let cutoff = (2.0 * dMax + 2.0 * sMax) * 1.005 + 2e-4;
  let k = bucket_cutoff_idx(cutoff, params.queryRadius);
  let vtActive = min(atomicLoad(&counters[36u + k]), vtTotal);
  let eeActive = min(atomicLoad(&counters[52u + k]), eeTotal);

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
