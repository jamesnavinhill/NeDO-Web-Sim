// Post-update Gauss-Seidel mimic joint projection for REVOLUTE and PRISMATIC joints.
// Enforces q_follower = multiplier * q_leader + offset using exact mass/inertia-weighted projection,
// skipping any mimic coupled to a non-finite/rejected optimizer group.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct MimicParams {
  numMimics: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> mParams: MimicParams;
@group(0) @binding(1) var<storage, read> mimicMeta: array<vec4<f32>>; // M * 1: (u32 fIdx, u32 lIdx, mult, off)
@group(0) @binding(2) var<storage, read> jointMeta: array<vec4<f32>>; // J * 8
@group(0) @binding(3) var<storage, read> jointControl: array<vec4<f32>>; // J * 1 (z = anglePrev)
@group(0) @binding(4) var<storage, read> bodyPoseRest: array<vec4<f32>>; // B * 2
@group(0) @binding(5) var<storage, read> bodyMassProps: array<vec4<f32>>; // B * 7
@group(0) @binding(6) var<storage, read_write> bodyPose: array<vec4<f32>>; // B * 2
@group(0) @binding(7) var<storage, read> rigidGroupState: array<vec4<f32>>; // G * 2

const TWO_PI: f32 = 6.283185307179586;

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_bad_group(idx: i32) -> bool {
  if (idx < 0) { return false; }
  let flags = bitcast<u32>(bodyMassProps[u32(idx) * 7u + 2u].w);
  let g = (flags >> 16u) & 0x7fffu;
  return bitcast<u32>(rigidGroupState[g * 2u + 1u].w) != 0u;
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
}

fn quat_norm(q: vec4<f32>) -> vec4<f32> {
  let l = length(q);
  if (l <= 1e-12) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  return q / l;
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v - q.w * t + cross(q.xyz, t);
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

fn get_body_pos(idx: i32) -> vec3<f32> {
  if (idx < 0) { return vec3<f32>(0.0); }
  return bodyPose[u32(idx) * 2u].xyz;
}

fn get_body_rot(idx: i32) -> vec4<f32> {
  if (idx < 0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  return bodyPose[u32(idx) * 2u + 1u];
}

fn get_body_rot_rest(idx: i32) -> vec4<f32> {
  if (idx < 0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  return bodyPoseRest[u32(idx) * 2u + 1u];
}

fn is_dynamic(idx: i32) -> bool {
  if (idx < 0) { return false; }
  let mBase = u32(idx) * 7u;
  let invMass = bodyMassProps[mBase + 1u].w;
  let flags = bitcast<u32>(bodyMassProps[mBase + 2u].w);
  return ((flags & 1u) == 0u) && (invMass > 0.0);
}

fn compute_revolute_angle(j: u32) -> vec4<f32> {
  // Returns (angle, axisW.x, axisW.y, axisW.z)
  let m0 = jointMeta[j * 8u];
  let pIdx = bitcast<i32>(m0.z);
  let cIdx = bitcast<i32>(m0.w);
  let restAngle = jointMeta[j * 8u + 1u].w;
  let pJointRot = jointMeta[j * 8u + 2u];
  let cJointRot = jointMeta[j * 8u + 4u];
  let axis = jointMeta[j * 8u + 5u].xyz;
  let anglePrev = jointControl[j].z;

  let qWp = quat_mul(get_body_rot(pIdx), pJointRot);
  let qWc = quat_mul(get_body_rot(cIdx), cJointRot);
  let qWpRest = quat_mul(get_body_rot_rest(pIdx), pJointRot);
  let qWcRest = quat_mul(get_body_rot_rest(cIdx), cJointRot);

  let qRel = quat_mul(quat_conj(qWp), qWc);
  let qRelRest = quat_mul(quat_conj(qWpRest), qWcRest);
  var qAlign = quat_mul(qRel, quat_conj(qRelRest));
  if (qAlign.w < 0.0) { qAlign = -qAlign; }
  let kappa = quat_to_rot_vec(qAlign);
  let raw = dot(kappa, axis) + restAngle;
  let unwrapped = raw + TWO_PI * round((anglePrev - raw) / TWO_PI);
  let axisW = quat_rot(qWp, axis);
  return vec4<f32>(unwrapped, axisW.x, axisW.y, axisW.z);
}

fn compute_prismatic_coord(j: u32) -> vec4<f32> {
  // Returns (coord, axisW.x, axisW.y, axisW.z)
  let m0 = jointMeta[j * 8u];
  let pIdx = bitcast<i32>(m0.z);
  let cIdx = bitcast<i32>(m0.w);
  let pAnchor = jointMeta[j * 8u + 1u].xyz;
  let pJointRot = jointMeta[j * 8u + 2u];
  let cAnchor = jointMeta[j * 8u + 3u].xyz;
  let axis = jointMeta[j * 8u + 5u].xyz;

  let pPos = get_body_pos(pIdx);
  let pRot = get_body_rot(pIdx);
  let cPos = get_body_pos(cIdx);
  let cRot = get_body_rot(cIdx);
  let xWp = pPos + quat_rot(pRot, pAnchor);
  let qWp = quat_mul(pRot, pJointRot);
  let xWc = cPos + quat_rot(cRot, cAnchor);
  let axisW = quat_rot(qWp, axis);
  let qVal = dot(xWc - xWp, axisW);
  return vec4<f32>(qVal, axisW.x, axisW.y, axisW.z);
}

@compute @workgroup_size(1)
fn rigid_project_mimics() {
  for (var m = 0u; m < mParams.numMimics; m = m + 1u) {
    let mm = mimicMeta[m];
    let fIdx = bitcast<u32>(mm.x);
    let lIdx = bitcast<u32>(mm.y);
    let mult = mm.z;
    let off = mm.w;

    let fm0 = jointMeta[fIdx * 8u];
    let lm0 = jointMeta[lIdx * 8u];
    let fType = bitcast<u32>(fm0.x);
    let lType = bitcast<u32>(lm0.x);
    if (fType != lType) { continue; }
    let fParent = bitcast<i32>(fm0.z);
    let fChild = bitcast<i32>(fm0.w);
    let lParent = bitcast<i32>(lm0.z);
    let lChild = bitcast<i32>(lm0.w);
    if (is_bad_group(fParent) || is_bad_group(fChild) || is_bad_group(lParent) || is_bad_group(lChild)) {
      continue;
    }

    // Accumulate up to 4 unique dynamic body Jacobians
    var bIds = array<i32, 4>(-1, -1, -1, -1);
    var jVec = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var nUniq = 0u;

    var C = 0.0;
    var aF = vec3<f32>(0.0);
    var aL = vec3<f32>(0.0);
    if (fType == 3u) {
      // PRISMATIC
      let rF = compute_prismatic_coord(fIdx);
      let rL = compute_prismatic_coord(lIdx);
      C = rF.x - (mult * rL.x + off);
      aF = rF.yzw;
      aL = rL.yzw;
    } else if (fType == 2u) {
      // REVOLUTE
      let rF = compute_revolute_angle(fIdx);
      let rL = compute_revolute_angle(lIdx);
      C = rF.x - (mult * rL.x + off);
      aF = rF.yzw;
      aL = rL.yzw;
    } else {
      continue;
    }

    if (!is_finite_f32(C) || abs(C) <= 1e-12) { continue; }

    let candBodies = array<i32, 4>(fChild, fParent, lChild, lParent);
    let candVecs = array<vec3<f32>, 4>(aF, -aF, -mult * aL, mult * aL);
    for (var s = 0u; s < 4u; s = s + 1u) {
      let bi = candBodies[s];
      if (!is_dynamic(bi)) { continue; }
      var found = false;
      for (var k = 0u; k < nUniq; k = k + 1u) {
        if (bIds[k] == bi) {
          jVec[k] = jVec[k] + candVecs[s];
          found = true;
          break;
        }
      }
      if (!found && nUniq < 4u) {
        bIds[nUniq] = bi;
        jVec[nUniq] = candVecs[s];
        nUniq = nUniq + 1u;
      }
    }

    if (nUniq == 0u) { continue; }

    if (fType == 3u) {
      // Linear mass-weighted projection (pure translation, zero phantom rotation)
      var W = 0.0;
      for (var k = 0u; k < nUniq; k = k + 1u) {
        let invM = bodyMassProps[u32(bIds[k]) * 7u + 1u].w;
        W = W + invM * dot(jVec[k], jVec[k]);
      }
      if (W <= 1e-12) { continue; }
      let lam = -C / W;
      for (var k = 0u; k < nUniq; k = k + 1u) {
        let bu = u32(bIds[k]);
        let invM = bodyMassProps[bu * 7u + 1u].w;
        let dx = jVec[k] * (lam * invM);
        let p = bodyPose[bu * 2u];
        bodyPose[bu * 2u] = vec4<f32>(p.xyz + dx, p.w);
      }
    } else {
      // Angular inertia-weighted projection around COM
      var uWorld = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
      var W = 0.0;
      for (var k = 0u; k < nUniq; k = k + 1u) {
        let bu = u32(bIds[k]);
        let rot = bodyPose[bu * 2u + 1u];
        let mBase = bu * 7u;
        let invI0 = bodyMassProps[mBase + 4u].xyz;
        let invI1 = bodyMassProps[mBase + 5u].xyz;
        let invI2 = bodyMassProps[mBase + 6u].xyz;
        let jb = quat_rot_inv(rot, jVec[k]);
        let ub = vec3<f32>(dot(invI0, jb), dot(invI1, jb), dot(invI2, jb));
        let uw = quat_rot(rot, ub);
        uWorld[k] = uw;
        W = W + dot(jVec[k], uw);
      }
      if (W <= 1e-12) { continue; }
      let lam = -C / W;
      for (var k = 0u; k < nUniq; k = k + 1u) {
        let bu = u32(bIds[k]);
        let dw = uWorld[k] * lam;
        let p4 = bodyPose[bu * 2u];
        let pos = p4.xyz;
        let rot = bodyPose[bu * 2u + 1u];
        let com = bodyMassProps[bu * 7u].xyz;
        let comW = pos + quat_rot(rot, com);
        let angle = length(dw);
        var dq = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if (angle > 1e-7) {
          let halfA = 0.5 * angle;
          dq = vec4<f32>((dw / angle) * sin(halfA), cos(halfA));
        } else {
          dq = quat_norm(vec4<f32>(0.5 * dw, 1.0));
        }
        let rotNew = quat_norm(quat_mul(dq, rot));
        let posNew = comW - quat_rot(rotNew, com);
        bodyPose[bu * 2u] = vec4<f32>(posNew, p4.w);
        bodyPose[bu * 2u + 1u] = rotNew;
      }
    }
  }
}
