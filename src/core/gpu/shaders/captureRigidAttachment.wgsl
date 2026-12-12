// Take a one-time body-local anchor snapshot in GPU queue order when an
// attachment is added. No synchronous readback or per-step work.
struct CaptureParams {
  indices: vec4<u32>, // vertex, rigid body, live-field mask, pad
  particle: vec4<f32>,
  bodyPos: vec4<f32>,
  bodyRot: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: CaptureParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> anchor: vec4<f32>;

@compute @workgroup_size(1)
fn capture_rigid_attachment() {
  let mask = params.indices.z;
  let body = params.indices.y * 2u;
  var particle = params.particle.xyz;
  var pos = params.bodyPos.xyz;
  var rotation = params.bodyRot;
  if ((mask & 1u) != 0u) { particle = posMass[params.indices.x].xyz; }
  if ((mask & 2u) != 0u) { pos = bodyPose[body].xyz; }
  if ((mask & 4u) != 0u) { rotation = bodyPose[body + 1u]; }

  let delta = particle - pos;
  let conjugate = -rotation.xyz;
  let t = 2.0 * cross(conjugate, delta);
  anchor = vec4<f32>(delta + rotation.w * t + cross(conjugate, t), 0.0);
}
