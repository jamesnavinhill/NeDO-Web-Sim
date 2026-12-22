// Deformable Animated Character Body prediction pass.
// Ported from zhojyu/nedo/nedo/solver/deformable_body.py::_body_anim_delta.
// For animated-body vertices (identified by posMass[i].w < 0.0), interpolates target pose
// from animPrevTarget -> animNextTarget, advances prediction by the animation delta
// (preserving cloth-induced indentation across substeps), and stores the substep target in inertial[i].
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct AnimPredictParams {
  numVerts: u32,
  datEnabled: u32,
  interpAlpha: f32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: AnimPredictParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> inertial: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> proposed: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> animPrevTarget: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> animNextTarget: array<vec4<f32>>;

@compute @workgroup_size(64)
fn anim_body_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let pm = posMass[i];
  if (pm.w >= 0.0) { return; }

  let curFlags = candPin[i].w;
  let flags = bitcast<u32>(curFlags);
  if ((flags & 0x8000u) != 0u) { return; }

  let prevT = animPrevTarget[i].xyz;
  let nextT = animNextTarget[i].xyz;
  let tSub = mix(prevT, nextT, params.interpAlpha);
  animPrevTarget[i] = vec4<f32>(tSub, 0.0);
  // Pins override the predicted pose, not the animation timeline.
  if ((flags & 1u) != 0u) { return; }
  let delta = tSub - prevT;
  let predPos = pm.xyz + delta;

  inertial[i] = vec4<f32>(tSub, 0.0);
  proposed[i] = vec4<f32>(predPos, 0.0);
  if (params.datEnabled != 0u) {
    candPin[i] = vec4<f32>(pm.xyz, curFlags);
  } else {
    candPin[i] = vec4<f32>(predPos, curFlags);
  }
}
