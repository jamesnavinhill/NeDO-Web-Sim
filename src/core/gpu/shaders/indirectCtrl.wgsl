// GPU-resident indirect dispatch control for zero-stall conditional spatial-hash refresh,
// 16-bucket distance partitioning, and pair-count-driven contact & DAT passes
// (supports adaptive 2048 / 32768 hash tiers).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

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

fn bucket_cutoff_idx(cutoff: f32, queryRadius: f32) -> u32 {
  if (!(queryRadius > 0.0) || !((cutoff == cutoff) && (abs(cutoff) < 1e30))) {
    return 15u;
  }
  var k = 0u;
  if (BUCKET_FRACS[k + 8u] * queryRadius <= cutoff) { k = k + 8u; }
  if (BUCKET_FRACS[k + 4u] * queryRadius <= cutoff) { k = k + 4u; }
  if (BUCKET_FRACS[k + 2u] * queryRadius <= cutoff) { k = k + 2u; }
  if (BUCKET_FRACS[k + 1u] * queryRadius <= cutoff) { k = k + 1u; }
  return k;
}

// indirectArgs layout (each entry = 3 u32s = (x, y, z) for dispatchWorkgroupsIndirect, 51 u32s total):
//   [0..2]   = vtPairWg           (ceil(min(vtCount, vtCap) / 64), 1, 1)
//   [3..5]   = eePairWg           (ceil(min(eeCount, eeCap) / 64), 1, 1)
//   [6..8]   = refreshFaceWg      (ceil(numFaces / 64) if refresh else 0)
//   [9..11]  = refreshEdgeWg      (ceil(numEdges / 64) if refresh else 0)
//   [12..14] = refreshVertWg      (ceil(numVerts / 64) if refresh else 0)
//   [15..17] = refreshScanWg      (small: (2,1,1), large: (128,2,1) if refresh else (0,1,1))
//   [18..20] = refreshScan1Wg     ((1,2,1) if refresh else (0,1,1))
//   [21..23] = refreshClearWg     ((2*hashCells/128, 1, 1) if refresh else (0,1,1))
//   [24..26] = refreshVtPairWg    (vtPairWg if refresh just ran else 0 -> gates scatter & DAT retries!)
//   [27..29] = refreshEePairWg    (eePairWg if refresh just ran else 0 -> gates scatter & DAT retries!)
//   [30..32] = refreshTetWg       (ceil(numTets / 64) if refresh else 0 -> gates inactive tet DAT retries!)
//   [33..35] = activeContactVtWg  (distance-bucket-pruned VT workgroups for energyContactVt)
//   [36..38] = activeContactEeWg  (distance-bucket-pruned EE workgroups for energyContactEe)
//   [39..41] = activeDatVtWg      (distance-bucket-pruned VT workgroups for datTruncateVt)
//   [42..44] = activeDatEeWg      (distance-bucket-pruned EE workgroups for datTruncateEe)
//   [45..47] = condActiveDatVtWg  (refresh-gated pruned VT workgroups for conditional datTruncateVt)
//   [48..50] = condActiveDatEeWg  (refresh-gated pruned EE workgroups for conditional datTruncateEe)

@group(0) @binding(0) var<uniform> params: IndirectParams;
@group(0) @binding(1) var<storage, read_write> refreshFlag: array<u32>;
@group(0) @binding(2) var<storage, read_write> counters: array<u32>;      // length 80 u32s
@group(0) @binding(3) var<storage, read_write> indirectArgs: array<u32>;  // length 56 u32s
@group(0) @binding(4) var<storage, read_write> faceHashMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> edgeHashMeta: array<u32>;

@compute @workgroup_size(1)
fn prepare_refresh_indirect() {
  let anyHash = refreshFlag[1u] != 0u;
  let doRefresh = anyHash && ((params.forceRefresh != 0u) || (refreshFlag[0u] != 0u));
  refreshFlag[0u] = 0u;
  if (!anyHash) {
    refreshFlag[3u] = 0u;
    counters[0u] = 0u;
    counters[1u] = 0u;
    for (var b = 4u; b < 78u; b = b + 1u) {
      counters[b] = 0u;
    }
    for (var s = 0u; s < 51u; s = s + 3u) {
      indirectArgs[s] = 0u;
      indirectArgs[s + 1u] = 1u;
      indirectArgs[s + 2u] = 1u;
    }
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

    refreshFlag[3u] = 0u;
    counters[0u] = 0u;
    counters[1u] = 0u;
    for (var b = 4u; b < 36u; b = b + 1u) {
      counters[b] = 0u;
    }
    counters[68u] = 0u;
    counters[69u] = 0u;
    for (var m = 0u; m < 68u; m = m + 1u) {
      faceHashMeta[m] = 0u;
      edgeHashMeta[m] = 0u;
    }
  } else {
    for (var s = 6u; s < 33u; s = s + 3u) {
      indirectArgs[s] = 0u;
      indirectArgs[s + 1u] = 1u;
      indirectArgs[s + 2u] = 1u;
    }
  }
}

@compute @workgroup_size(1)
fn finalize_pair_indirect() {
  let vtN = min(counters[0u], params.vtCap);
  let eeN = min(counters[1u], params.eeCap);
  let vtWg = select(0u, (vtN + 63u) / 64u, vtN > 0u);
  let eeWg = select(0u, (eeN + 63u) / 64u, eeN > 0u);
  indirectArgs[0u] = vtWg;
  indirectArgs[1u] = 1u;
  indirectArgs[2u] = 1u;
  indirectArgs[3u] = eeWg;
  indirectArgs[4u] = 1u;
  indirectArgs[5u] = 1u;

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
    counters[68u] = 0u;
    counters[69u] = 0u;
    counters[72u] = vtN;
    counters[73u] = eeN;
    indirectArgs[39u] = vtWg; indirectArgs[40u] = 1u; indirectArgs[41u] = 1u;
    indirectArgs[42u] = eeWg; indirectArgs[43u] = 1u; indirectArgs[44u] = 1u;
  }

  // Update distance-bucket contact cutoff directly from datCommit's tracked max drift (refreshFlag[3]):
  // zero extra contact drift-reduction dispatches in dat-exact mode!
  if (vtN == 0u && eeN == 0u) {
    counters[70u] = 0u;
    counters[71u] = 0u;
    counters[74u] = 0u;
    counters[75u] = 0u;
    indirectArgs[33u] = 0u; indirectArgs[34u] = 1u; indirectArgs[35u] = 1u;
    indirectArgs[36u] = 0u; indirectArgs[37u] = 1u; indirectArgs[38u] = 1u;
  } else {
    let dMax = select(sqrt(max(bitcast<f32>(refreshFlag[3u]), 0.0)), 0.0, didRefresh);
    let cutoff = (params.contactRadius + 2.0 * dMax) * 1.002 + 1e-4;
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
