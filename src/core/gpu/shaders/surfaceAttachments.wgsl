// Live surface-triangle barycentric + local-frame attachment targets for garments on deforming bodies.
// Ported from zhojyu/nedo/nedo/solver/deformable_body.py::_attachment_targets_surf.
// Writes live world-space targets and substep target deltas directly into springsBuf right before
// energyConstraints.wgsl so damping opposes relative slip rather than world-space character motion.
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct SurfAttachParams {
  numAttachments: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

// 48 bytes per attachment record (3 vec4s)
struct SurfAttachRecord {
  ids: vec4<u32>,     // x = v0, y = v1, z = v2, w = springSlot
  bary: vec4<f32>,    // x = w0, y = w1, z = w2, w = enabled (> 0.5)
  offset: vec4<f32>,  // x = tangentOff, y = bitangentOff, z = normalOff, w = pad
}

// Mirrors energyConstraints.wgsl SpringRecord (80 bytes)
struct SpringRecord {
  targetAndK: vec4<f32>,
  verts: vec4<u32>,
  weights: vec4<f32>,
  extra: vec4<f32>,
  targetDelta: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SurfAttachParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> attachments: array<SurfAttachRecord>;
@group(0) @binding(3) var<storage, read_write> springs: array<SpringRecord>;
@group(0) @binding(4) var<storage, read> posMass: array<vec4<f32>>;

fn eval_tri_target(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, bary: vec3<f32>, off: vec3<f32>) -> vec3<f32> {
  let e1 = p1 - p0;
  let first = e1 / max(length(e1), 1e-12);
  let nRaw = cross(first, p2 - p0);
  let normal = nRaw / max(length(nRaw), 1e-12);
  let second = cross(normal, first);
  return bary.x * p0 + bary.y * p1 + bary.z * p2 +
    off.x * first + off.y * second + off.z * normal;
}

@compute @workgroup_size(64)
fn eval_surface_attachments(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.numAttachments) { return; }

  let rec = attachments[idx];
  if (rec.bary.w < 0.5) { return; }

  let v0 = rec.ids.x;
  let v1 = rec.ids.y;
  let v2 = rec.ids.z;
  let bary = rec.bary.xyz;
  let off = rec.offset.xyz;

  let tgtCurr = eval_tri_target(candPin[v0].xyz, candPin[v1].xyz, candPin[v2].xyz, bary, off);
  let tgtPrev = eval_tri_target(posMass[v0].xyz, posMass[v1].xyz, posMass[v2].xyz, bary, off);

  let slot = rec.ids.w;
  let oldK = springs[slot].targetAndK.w;
  springs[slot].targetAndK = vec4<f32>(tgtCurr, oldK);
  springs[slot].targetDelta = vec4<f32>(tgtCurr - tgtPrev, 0.0);
}
