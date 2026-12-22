// GPU-resident indirect dispatch control for zero-stall conditional spatial-hash refresh,
// 16-bucket distance partitioning with exact W_rel relative-drift cutoffs, and pair-count-driven
// contact, DAT & drift-reduction passes (supports adaptive 2048 / 32768 hash tiers).
// Uses separate `finalizeGateArgs` and `ctrlIndirectArgs` DAG buffers so 1-thread control passes
// skip completely (0 workgroups) whenever no refresh/drift update or no active pairs exist.
// Storage buffers: <= 7 per entry point (<= 8 WebGPU baseline limit).

struct IndirectParams {
  numVerts: u32,
  numFaces: u32,
  numEdges: u32,
  vtCap: u32,
  eeCap: u32,
  forceRefresh: u32,
  hashCells: u32,     // 2048 (small tier) or 32768 (large tier)
  smallScan: u32,     // 1 = 1-pass 2048 scan, 0 = fused 3-level 32768 scan
  numTets: u32,
  queryRadius: f32,
  contactRadius: f32,
  _p2: u32,
}

var<private> BUCKET_FRACS: array<f32, 16> = array<f32, 16>(
  0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.36, 0.42,
  0.48, 0.54, 0.60, 0.66, 0.72, 0.78, 0.85, 0.92,
);

fn is_finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 1e30);
}

fn ord_u32_to_f32(o: u32) -> f32 {
  let mask = select(0xffffffffu, 0x80000000u, (o & 0x80000000u) != 0u);
  return bitcast<f32>(o ^ mask);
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

// indirectArgs layout (54 u32s used / 64 allocated):
//   [0..2]   = vtPairWg           (ceil(min(vtCount, vtCap) / 64), 1, 1)
//   [3..5]   = eePairWg           (ceil(min(eeCount, eeCap) / 64), 1, 1)
//   [6..8]   = refreshFaceWg      (ceil(numFaces / 64) if refresh else 0)
//   [9..11]  = refreshEdgeWg      (ceil(numEdges / 64) if refresh else 0)
//   [12..14] = refreshVertWg      (ceil(numVerts / 64) if refresh else 0)
//   [15..17] = refreshScanWg      (small: (2,1,1), large: (128,2,1) if refresh else (0,1,1))
//   [18..20] = refreshScan1Wg     ((1,2,1) if refresh else (0,1,1))
//   [21..23] = refreshClearWg     ((2*hashCells/128, 1, 1) if refresh else (0,1,1))
//   [24..26] = refreshVtPairWg    (vtPairWg if refresh just ran else 0 -> gates scatter & pinSweep retries)
//   [27..29] = refreshEePairWg    (eePairWg if refresh just ran else 0 -> gates scatter & pinSweep retries)
//   [30..32] = refreshTetWg       (ceil(numTets / 64) if refresh else 0 -> gates inactive tet DAT retries)
//   [33..35] = activeContactVtWg  (distance-bucket-pruned VT workgroups for energyContactVt)
//   [36..38] = activeContactEeWg  (distance-bucket-pruned EE workgroups for energyContactEe)
//   [39..41] = activeDatVtWg      (distance-bucket-pruned VT workgroups for datTruncateVt)
//   [42..44] = activeDatEeWg      (distance-bucket-pruned EE workgroups for datTruncateEe)
//   [45..47] = condActiveDatVtWg  (refresh-gated pruned VT workgroups for conditional datTruncateVt)
//   [48..50] = condActiveDatEeWg  (refresh-gated pruned EE workgroups for conditional datTruncateEe)
//   [51..53] = activeDriftVertWg  (ceil(numVerts / 64) iff vtCount + eeCount > 0 else 0 -> gates driftCutoff!)

@group(0) @binding(0) var<uniform> params: IndirectParams;
@group(0) @binding(1) var<storage, read_write> refreshFlag: array<u32>;      // length 16 u32s
@group(0) @binding(2) var<storage, read_write> counters: array<u32>;         // length 96 u32s ([86]=savedDBound, [87]=savedSc)
@group(0) @binding(3) var<storage, read_write> indirectArgs: array<u32>;     // length 64 u32s
@group(0) @binding(4) var<storage, read_write> faceHashMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> edgeHashMeta: array<u32>;
@group(0) @binding(6) var<storage, read_write> finalizeGateArgs: array<u32>; // 4 u32s: gates finalize_pair_indirect (never bound by it!)
@group(0) @binding(7) var<storage, read_write> ctrlIndirectArgs: array<u32>; // 4 u32s: gates pDriftFinalizeDat/Contact (never bound by them!)

fn reset_refresh_drift() {
  refreshFlag[3u] = 0u;
  refreshFlag[4u] = 0xffffffffu;
  refreshFlag[5u] = 0xffffffffu;
  refreshFlag[6u] = 0xffffffffu;
  refreshFlag[7u] = 0u;
  refreshFlag[8u] = 0u;
  refreshFlag[9u] = 0u;
  refreshFlag[10u] = 0x3f800000u; // 1.0
  refreshFlag[11u] = 0u;
}

fn reset_counter_drift() {
  counters[68u] = 0u;
  counters[69u] = 0u;
  counters[78u] = 0x3f800000u; // 1.0
  counters[79u] = 0u;
  counters[80u] = 0xffffffffu;
  counters[81u] = 0xffffffffu;
  counters[82u] = 0xffffffffu;
  counters[83u] = 0u;
  counters[84u] = 0u;
  counters[85u] = 0u;
  counters[86u] = 0u;          // saved dBound = 0.0
  counters[87u] = 0x3f800000u; // saved sc = 1.0
}

@compute @workgroup_size(1)
fn prepare_refresh_indirect() {
  let anyHash = refreshFlag[1u] != 0u;
  let doRefresh = anyHash && ((params.forceRefresh != 0u) || (refreshFlag[0u] != 0u));
  refreshFlag[0u] = 0u;
  if (!anyHash) {
    reset_refresh_drift();
    refreshFlag[12u] = 0u;
    counters[0u] = 0u;
    counters[1u] = 0u;
    for (var b = 4u; b < 78u; b = b + 1u) {
      counters[b] = 0u;
    }
    reset_counter_drift();
    for (var s = 0u; s < 54u; s = s + 3u) {
      indirectArgs[s] = 0u;
      indirectArgs[s + 1u] = 1u;
      indirectArgs[s + 2u] = 1u;
    }
    finalizeGateArgs[0u] = 0u; finalizeGateArgs[1u] = 1u; finalizeGateArgs[2u] = 1u;
    ctrlIndirectArgs[0u] = 0u; ctrlIndirectArgs[1u] = 1u; ctrlIndirectArgs[2u] = 1u;
    return;
  }
  if (doRefresh) {
    let faceWg = select(0u, (params.numFaces + 63u) / 64u, params.numFaces > 0u);
    let edgeWg = select(0u, (params.numEdges + 63u) / 64u, params.numEdges > 0u);
    let vertWg = (params.numVerts + 63u) / 64u;
    let tetWg = select(0u, (params.numTets + 63u) / 64u, params.numTets > 0u);
    let clearWg = (params.hashCells * 2u + 127u) / 128u;

    indirectArgs[6u] = faceWg; indirectArgs[7u] = 1u; indirectArgs[8u] = 1u;
    indirectArgs[9u] = edgeWg; indirectArgs[10u] = 1u; indirectArgs[11u] = 1u;
    indirectArgs[12u] = vertWg; indirectArgs[13u] = 1u; indirectArgs[14u] = 1u;
    if (params.smallScan != 0u) {
      indirectArgs[15u] = 2u; indirectArgs[16u] = 1u; indirectArgs[17u] = 1u;
      indirectArgs[18u] = 0u; indirectArgs[19u] = 1u; indirectArgs[20u] = 1u;
    } else {
      indirectArgs[15u] = 128u; indirectArgs[16u] = 2u; indirectArgs[17u] = 1u;
      indirectArgs[18u] = 1u; indirectArgs[19u] = 2u; indirectArgs[20u] = 1u;
    }
    indirectArgs[21u] = clearWg; indirectArgs[22u] = 1u; indirectArgs[23u] = 1u;
    indirectArgs[30u] = tetWg; indirectArgs[31u] = 1u; indirectArgs[32u] = 1u;
    finalizeGateArgs[0u] = 1u; finalizeGateArgs[1u] = 1u; finalizeGateArgs[2u] = 1u;

    reset_refresh_drift();
    counters[0u] = 0u;
    counters[1u] = 0u;
    for (var b = 4u; b < 36u; b = b + 1u) {
      counters[b] = 0u;
    }
    reset_counter_drift();
    for (var m = 0u; m < 68u; m = m + 1u) {
      faceHashMeta[m] = 0u;
      edgeHashMeta[m] = 0u;
    }
  } else {
    indirectArgs[6u] = 0u;
    indirectArgs[9u] = 0u;
    indirectArgs[12u] = 0u;
    indirectArgs[15u] = 0u;
    indirectArgs[18u] = 0u;
    indirectArgs[21u] = 0u;
    indirectArgs[24u] = 0u;
    indirectArgs[27u] = 0u;
    indirectArgs[30u] = 0u;
    // Also clear conditional DAT retry slots directly so skipping finalize_pair_indirect stays exact!
    indirectArgs[45u] = 0u;
    indirectArgs[48u] = 0u;

    let anyPairs = (counters[0u] > 0u) || (counters[1u] > 0u);
    let needFinalize = anyPairs && (refreshFlag[11u] != 0u);
    finalizeGateArgs[0u] = select(0u, 1u, needFinalize);
  }
}

@compute @workgroup_size(1)
fn finalize_pair_indirect() {
  let vtN = min(counters[0u], params.vtCap);
  let eeN = min(counters[1u], params.eeCap);
  let vtWg = select(0u, (vtN + 63u) / 64u, vtN > 0u);
  let eeWg = select(0u, (eeN + 63u) / 64u, eeN > 0u);
  let anyPairs = (vtN > 0u) || (eeN > 0u);
  let vertWg = (params.numVerts + 63u) / 64u;

  indirectArgs[0u] = vtWg;
  indirectArgs[1u] = 1u;
  indirectArgs[2u] = 1u;
  indirectArgs[3u] = eeWg;
  indirectArgs[4u] = 1u;
  indirectArgs[5u] = 1u;
  indirectArgs[51u] = select(0u, vertWg, anyPairs);
  indirectArgs[52u] = 1u;
  indirectArgs[53u] = 1u;
  ctrlIndirectArgs[0u] = select(0u, 1u, anyPairs);
  ctrlIndirectArgs[1u] = 1u;
  ctrlIndirectArgs[2u] = 1u;
  refreshFlag[12u] = select(0u, 1u, anyPairs);

  let didRefresh = indirectArgs[12u] != 0u;
  if (didRefresh) {
    // Exclusive prefix sum over 16 VT buckets -> write cursors to [4..19] and inclusive ends to [36..51]
    var vtAcc = 0u;
    for (var b = 0u; b < 16u; b = b + 1u) {
      let c = counters[4u + b];
      counters[4u + b] = vtAcc;
      vtAcc = vtAcc + c;
      counters[36u + b] = vtAcc;
    }
    // Exclusive prefix sum over 16 EE buckets -> write cursors to [20..35] and inclusive ends to [52..67]
    var eeAcc = 0u;
    for (var b = 0u; b < 16u; b = b + 1u) {
      let c = counters[20u + b];
      counters[20u + b] = eeAcc;
      eeAcc = eeAcc + c;
      counters[52u + b] = eeAcc;
    }
    reset_counter_drift();
    counters[72u] = vtN;
    counters[73u] = eeN;
    indirectArgs[39u] = vtWg; indirectArgs[40u] = 1u; indirectArgs[41u] = 1u;
    indirectArgs[42u] = eeWg; indirectArgs[43u] = 1u; indirectArgs[44u] = 1u;
  }

  // Update distance-bucket contact cutoff directly from datCommit's tracked per-iteration
  // (D_max, W_rel, sc) in refreshFlag[3..11] and cache (dBound, sc) in counters[86..87]
  // so subsequent pDriftReduceDat only needs maxDispSq (1 float, 1 atomic)!
  if (!anyPairs) {
    counters[70u] = 0u;
    counters[71u] = 0u;
    counters[74u] = 0u;
    counters[75u] = 0u;
    counters[86u] = 0u;
    counters[87u] = 0x3f800000u;
    indirectArgs[33u] = 0u; indirectArgs[34u] = 1u; indirectArgs[35u] = 1u;
    indirectArgs[36u] = 0u; indirectArgs[37u] = 1u; indirectArgs[38u] = 1u;
    reset_refresh_drift();
  } else if (didRefresh || refreshFlag[11u] != 0u) {
    var dBound = 0.0;
    var sc = 1.0;
    if (!didRefresh) {
      let dMax = sqrt(max(bitcast<f32>(refreshFlag[3u]), 0.0));
      dBound = 2.0 * dMax;
      sc = max(1.0, bitcast<f32>(refreshFlag[10u]));
      let lx = refreshFlag[4u];
      let ly = refreshFlag[5u];
      let lz = refreshFlag[6u];
      let hx = refreshFlag[7u];
      let hy = refreshFlag[8u];
      let hz = refreshFlag[9u];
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
    counters[86u] = bitcast<u32>(dBound);
    counters[87u] = bitcast<u32>(sc);
    reset_refresh_drift();
    let eps = max(1e-6, 4.0 * 1.1920929e-7 * sc);
    let cutoff = (params.contactRadius + dBound) * 1.002 + max(1e-4, 68.0 * eps + 1e-5 * sc);
    let kc = bucket_cutoff_idx(cutoff, params.queryRadius);
    let vtActive = min(counters[36u + kc], vtN);
    let eeActive = min(counters[52u + kc], eeN);
    counters[70u] = vtActive;
    counters[71u] = eeActive;
    counters[74u] = kc;
    counters[75u] = kc;
    indirectArgs[33u] = select(0u, (vtActive + 63u) / 64u, vtActive > 0u);
    indirectArgs[34u] = 1u;
    indirectArgs[35u] = 1u;
    indirectArgs[36u] = select(0u, (eeActive + 63u) / 64u, eeActive > 0u);
    indirectArgs[37u] = 1u;
    indirectArgs[38u] = 1u;
  }

  indirectArgs[24u] = select(0u, vtWg, didRefresh);
  indirectArgs[25u] = 1u;
  indirectArgs[26u] = 1u;
  indirectArgs[27u] = select(0u, eeWg, didRefresh);
  indirectArgs[28u] = 1u;
  indirectArgs[29u] = 1u;
  indirectArgs[45u] = select(0u, vtWg, didRefresh); indirectArgs[46u] = 1u; indirectArgs[47u] = 1u;
  indirectArgs[48u] = select(0u, eeWg, didRefresh); indirectArgs[49u] = 1u; indirectArgs[50u] = 1u;
}
