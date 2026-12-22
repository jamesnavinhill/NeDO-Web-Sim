// Rigid-body inertial force/torque evaluation + shape world-pose sync + rigid-vs-plane contact forces.
// Storage buffers: <= 5 per entry point (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidForceParams {
  dt: f32,
  invDt: f32,
  invDt2: f32,
  frictionSmooth: f32,
  numBodies: u32,
  numShapes: u32,
  numColliders: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> fParams: RigidForceParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyInertiaPose: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> bodyForceTorque: array<vec4<f32>>;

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

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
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
fn rigid_inertia_force(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= fParams.numBodies) { return; }

  let mBase = b * 7u;
  let com = bodyMassProps[mBase].xyz;
  let mass = bodyMassProps[mBase].w;
  let i0 = bodyMassProps[mBase + 1u].xyz;
  let invMass = bodyMassProps[mBase + 1u].w;
  let i1 = bodyMassProps[mBase + 2u].xyz;
  let flags = bitcast<u32>(bodyMassProps[mBase + 2u].w);
  let i2 = bodyMassProps[mBase + 3u].xyz;

  if ((flags & 1u) != 0u || invMass == 0.0) {
    bodyForceTorque[b * 2u] = vec4<f32>(0.0);
    bodyForceTorque[b * 2u + 1u] = vec4<f32>(0.0);
    return;
  }

  let pos = bodyPose[b * 2u].xyz;
  let rot = bodyPose[b * 2u + 1u];
  let posStar = bodyInertiaPose[b * 2u].xyz;
  let rotStar = bodyInertiaPose[b * 2u + 1u];

  let comW = pos + quat_rot(rot, com);
  let comStar = posStar + quat_rot(rotStar, com);
  let f = (comStar - comW) * (mass * fParams.invDt2);

  // Differentiate 0.5 / dt^2 * ||log(R^T R_star)||_I^2 via inverse-transpose of SO(3) left Jacobian.
  let theta = quat_to_rot_vec(relative_rotation(rot, rotStar));
  let angle = length(theta);
  var coeff = 1.0 / 12.0 + (angle * angle) / 720.0;
  if (angle > 0.1) {
    let half = 0.5 * angle;
    coeff = (1.0 - half * cos(half) / sin(half)) / (angle * angle);
  }
  let iTheta = vec3<f32>(dot(i0, theta), dot(i1, theta), dot(i2, theta));
  let turn = cross(theta, iTheta);
  let tauBody = (iTheta + 0.5 * turn + coeff * cross(theta, turn)) * fParams.invDt2;
  let tau = quat_rot(rot, tauBody);

  bodyForceTorque[b * 2u] = vec4<f32>(f, 0.0);
  bodyForceTorque[b * 2u + 1u] = vec4<f32>(tau, 0.0);
}
