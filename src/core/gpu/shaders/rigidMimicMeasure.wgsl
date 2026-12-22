// Post-projection pose snapshot and applied-motion measurement for NeDORigid history commit.
// Measures exact (dx, w) using relative_rotation so pure translations record exact zero rotation,
// and preserves bit-exact proposed direction on bodies untouched by projection.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidMeasureParams {
  numBodies: u32,
  numGroups: u32,
  numObjects: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidMeasureParams;
@group(0) @binding(1) var<storage, read_write> bodyPoseBefore: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bodyPoseProposed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rigidHistRot: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> rigidGroupState: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> rigidDirProp: array<f32>;

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v - q.w * t + cross(q.xyz, t);
}

fn relative_rotation(a: vec4<f32>, bIn: vec4<f32>) -> vec4<f32> {
  let d = dot(a, bIn);
  let b = select(bIn, -bIn, d < 0.0);
  let diff = b - a;
  let ax = -a.x;
  let ay = -a.y;
  let az = -a.z;
  let aw = a.w;
  return vec4<f32>(
    aw * diff.x + ax * diff.w + ay * diff.z - az * diff.y,
    aw * diff.y - ax * diff.z + ay * diff.w + az * diff.x,
    aw * diff.z + ax * diff.y - ay * diff.x + az * diff.w,
    dot(a, b),
  );
}

fn quat_to_rot_vec(qIn: vec4<f32>) -> vec3<f32> {
  let q = select(qIn, -qIn, qIn.w < 0.0);
  let vLen = length(q.xyz);
  if (vLen > 1e-12) {
    let angle = 2.0 * atan2(vLen, q.w);
    return (q.xyz / vLen) * angle;
  }
  return vec3<f32>(0.0);
}

@compute @workgroup_size(64)
fn rigid_snapshot_before(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }
  bodyPoseBefore[b * 2u] = bodyPose[b * 2u];
  bodyPoseBefore[b * 2u + 1u] = bodyPose[b * 2u + 1u];
}

@compute @workgroup_size(64)
fn rigid_snapshot_proposed(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }
  bodyPoseProposed[b * 2u] = bodyPose[b * 2u];
  bodyPoseProposed[b * 2u + 1u] = bodyPose[b * 2u + 1u];
}

@compute @workgroup_size(64)
fn rigid_measure_applied(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  if ((flags & 1u) != 0u) { return; }
  let g = (flags >> 16u) & 0x7fffu;
  let gs1 = rigidGroupState[g * 2u + 1u];
  if (bitcast<u32>(gs1.w) != 0u) { return; }

  let pProp = bodyPoseProposed[b * 2u];
  let rProp = bodyPoseProposed[b * 2u + 1u];
  let pNow = bodyPose[b * 2u];
  let rNow = bodyPose[b * 2u + 1u];

  // Fast path: untouched body preserves bit-exact proposed direction
  if (all(pProp == pNow) && all(rProp == rNow)) {
    return;
  }

  let pBef = bodyPoseBefore[b * 2u].xyz;
  let rBef = bodyPoseBefore[b * 2u + 1u];
  let com = bodyMassProps[b * 7u].xyz;
  let com0 = pBef + quat_rot(rBef, com);
  let com1 = pNow.xyz + quat_rot(rNow, com);
  let dxW = com1 - com0;
  // Pure translations keep exact zero rotation via relative_rotation
  let dwW = quat_rot(rBef, quat_to_rot_vec(relative_rotation(rBef, rNow)));

  let sLin = exp(gs1.x);
  let sAng = exp(gs1.y);
  let qHist = rigidHistRot[b];
  let invLin = select(0.0, 1.0 / sLin, sLin > 1e-30);
  let invAng = select(0.0, 1.0 / sAng, sAng > 1e-30);
  let dirT = quat_rot_inv(qHist, dxW) * invLin;
  let dirR = quat_rot_inv(qHist, dwW) * invAng;

  let dpBase = b * 12u;
  rigidDirProp[dpBase + 0u] = dirT.x;
  rigidDirProp[dpBase + 1u] = dirT.y;
  rigidDirProp[dpBase + 2u] = dirT.z;
  rigidDirProp[dpBase + 3u] = dirR.x;
  rigidDirProp[dpBase + 4u] = dirR.y;
  rigidDirProp[dpBase + 5u] = dirR.z;
  rigidDirProp[dpBase + 6u] = dxW.x;
  rigidDirProp[dpBase + 7u] = dxW.y;
  rigidDirProp[dpBase + 8u] = dxW.z;
  rigidDirProp[dpBase + 9u] = dwW.x;
  rigidDirProp[dpBase + 10u] = dwW.y;
  rigidDirProp[dpBase + 11u] = dwW.z;

  let ok = is_finite_f32(dirT.x) && is_finite_f32(dirT.y) && is_finite_f32(dirT.z) &&
           is_finite_f32(dirR.x) && is_finite_f32(dirR.y) && is_finite_f32(dirR.z) &&
           is_finite_f32(dxW.x) && is_finite_f32(dxW.y) && is_finite_f32(dxW.z) &&
           is_finite_f32(dwW.x) && is_finite_f32(dwW.y) && is_finite_f32(dwW.z);
  if (!ok) {
    rigidGroupState[g * 2u + 1u].w = bitcast<f32>(1u);
  }
}
