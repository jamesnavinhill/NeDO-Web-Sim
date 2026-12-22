// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Applies DAT truncation fractions + snapshot displacement-sphere budget, commits candPin
// and optimizer history (post-DAT accepted displacement), flags GPU-resident refresh, and
// (in `dat_apply_commit`) reduces exact per-iteration drift stats (D_max, W_rel bounding box,
// maxCoordAbs) across ALL enabled surface vertices into refreshFlag[3..11] whenever pairs exist.
// `dat_apply_commit_fast` omits threadgroup memory and barriers entirely when self-contact is off.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct DatCommitParams {
  numVerts: u32,
  budgetRadius: f32,    // 0.5 * gamma * queryRadius
  refreshRadius: f32,   // budgetRadius * (1 - 1e-6)
  writeHistory: u32,    // 1 = solver iter (write history), 0 = predict final sweep, 2 = predict retry sweep (clamp pinned to 0.75 * budgetRadius)
}

@group(0) @binding(0) var<uniform> params: DatCommitParams;
@group(0) @binding(1) var<storage, read> refPos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> fractionsU32: array<u32>;
@group(0) @binding(5) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> histGrad: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> histUpd: array<vec4<f32>>;
// refreshFlag (16 u32s):
//   [0]=needsRefresh, [1]=anyNeedsHash, [2]=cullOverflow,
//   [3]=maxDriftSq, [4..6]=minDrift.xyz (ord_u32), [7..9]=maxDrift.xyz (ord_u32),
//   [10]=maxCoordAbs (>=1.0), [11]=hasNewDriftStats, [12]=trackDrift (1 iff anyPairs > 0)
@group(0) @binding(8) var<storage, read_write> refreshFlag: array<atomic<u32>>;

var<workgroup> smTrack: u32;
var<workgroup> smDriftSq: array<f32, 64>;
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

fn apply_commit_vertex(i: u32) -> vec4<f32> {
  let cur = candPin[i];
  let flags = bitcast<u32>(cur.w);
  let isActive = (flags & 0x8000u) == 0u;
  var finalPos = cur.xyz;

  if (isActive) {
    let isPinned = (flags & 1u) != 0u;
    let point = cur.xyz;
    let refP = refPos[i].xyz;
    // Pinned vertices are kinematic Dirichlet boundary conditions: never let cloth/rigid DAT
    // truncation detach a pinned collar/cuff/anchor from its pinTarget.
    let frac = select(bitcast<f32>(fractionsU32[i]), 1.0, isPinned);
    let direction = dispBuf[i].xyz * frac;

    let offset = point - refP;
    let hashActive = atomicLoad(&refreshFlag[1]) != 0u;
    let radius = select(0.0, params.budgetRadius, hashActive);
    let clampPinBudget = (params.writeHistory == 2u);
    let effRadius = select(radius, radius * 0.75, isPinned);
    let a = dot(direction, direction);
    let b = 2.0 * dot(offset, direction);
    let c = dot(offset, offset) - effRadius * effRadius;

    var budget = 1.0;
    if ((!isPinned || clampPinBudget) && effRadius > 0.0 && length(offset + direction) > effRadius && a > 0.0) {
      let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
      var root = 0.0;
      if (b >= 0.0) {
        root = (-2.0 * c) / max(b + disc, 1e-30);
      } else {
        root = (-b + disc) / max(2.0 * a, 1e-30);
      }
      budget = clamp(root, 0.0, 1.0);
    }

    finalPos = point + direction * budget;
    candPin[i] = vec4<f32>(finalPos, cur.w);

    if (params.writeHistory == 1u) {
      histGrad[i] = vec4<f32>(rawGrad[i].xyz, 0.0);
      histUpd[i] = vec4<f32>(finalPos - point, 0.0);
    }

    if (radius > 0.0) {
      let dRef = finalPos - refP;
      let dRefSq = dot(dRef, dRef);
      if (budget < 1.0 || sqrt(max(dRefSq, 0.0)) >= params.refreshRadius) {
        atomicMax(&refreshFlag[0], 1u);
      }
    }
  }
  return vec4<f32>(finalPos, cur.w);
}

// Fast register-only commit (zero workgroup memory, zero barriers) used when self-contact is inactive.
@compute @workgroup_size(64)
fn dat_apply_commit_fast(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }
  _ = apply_commit_vertex(i);
}

// Self-contact commit with uniform zero-pair skip for exact per-iteration W_rel drift tracking.
@compute @workgroup_size(64)
fn dat_apply_commit(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = gid.x;
  let lane = lid.x;
  if (lane == 0u) {
    smTrack = atomicLoad(&refreshFlag[12u]);
  }

  var finalVec = vec4<f32>(0.0);
  if (i < params.numVerts) {
    finalVec = apply_commit_vertex(i);
  }

  // Uniform early return: when there are zero active VT/EE pairs, skip all drift barriers & global atomics!
  if (workgroupUniformLoad(&smTrack) == 0u) {
    return;
  }

  var driftSq = 0.0;
  var sc = 1.0;
  var lo = vec3<f32>(1e30);
  var hi = vec3<f32>(-1e30);
  var has = 0u;

  if (i < params.numVerts) {
    let flags = bitcast<u32>(finalVec.w);
    let isSurfEnabled = (flags & 0x80000000u) != 0u && (flags & 0x20000000u) == 0u;
    // Include ALL enabled surface vertices (including sleeping ones!) in W_rel so relative drift
    // between a moving body and a stationary sleeping body is never underestimated.
    if (isSurfEnabled) {
      has = 1u;
      let finalPos = finalVec.xyz;
      let dRef = finalPos - refPos[i].xyz;
      let dRefSq = dot(dRef, dRef);
      let ok = is_finite_f32(dRefSq) && is_finite_f32(finalPos.x) && is_finite_f32(finalPos.y) && is_finite_f32(finalPos.z);
      if (ok) {
        driftSq = dRefSq;
        lo = dRef;
        hi = dRef;
        let a = abs(finalPos);
        sc = max(1.0, max(a.x, max(a.y, a.z)));
      } else {
        driftSq = 1e20;
        lo = vec3<f32>(-1e10);
        hi = vec3<f32>(1e10);
        sc = 1e10;
      }
    }
  }

  smDriftSq[lane] = driftSq;
  smMaxCoord[lane] = sc;
  smMinD[lane] = lo;
  smMaxD[lane] = hi;
  smHas[lane] = has;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smDriftSq[lane] = max(smDriftSq[lane], smDriftSq[lane + s]);
      smMaxCoord[lane] = max(smMaxCoord[lane], smMaxCoord[lane + s]);
      smMinD[lane] = min(smMinD[lane], smMinD[lane + s]);
      smMaxD[lane] = max(smMaxD[lane], smMaxD[lane + s]);
      smHas[lane] = smHas[lane] | smHas[lane + s];
    }
    workgroupBarrier();
  }
  if (lane == 0u && smHas[0] != 0u) {
    atomicStore(&refreshFlag[11u], 1u);
    if (smDriftSq[0] > 0.0) {
      atomicMax(&refreshFlag[3u], bitcast<u32>(smDriftSq[0]));
    }
    atomicMin(&refreshFlag[4u], f32_to_ord_u32(smMinD[0].x));
    atomicMin(&refreshFlag[5u], f32_to_ord_u32(smMinD[0].y));
    atomicMin(&refreshFlag[6u], f32_to_ord_u32(smMinD[0].z));
    atomicMax(&refreshFlag[7u], f32_to_ord_u32(smMaxD[0].x));
    atomicMax(&refreshFlag[8u], f32_to_ord_u32(smMaxD[0].y));
    atomicMax(&refreshFlag[9u], f32_to_ord_u32(smMaxD[0].z));
    atomicMax(&refreshFlag[10u], bitcast<u32>(smMaxCoord[0]));
  }
}
