// Live surface-triangle barycentric + local-frame attachment targets for garments on deforming bodies.
// Ported from zhojyu/nedo/nedo/solver/deformable_body.py::_attachment_targets_surf.
// Writes live world-space targets directly into springsBuf right before energyConstraints.wgsl.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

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

// Mirrors energyConstraints.wgsl SpringRecord (64 bytes)
struct SpringRecord {
  targetAndK: vec4<f32>,
  verts: vec4<u32>,
  weights: vec4<f32>,
  extra: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SurfAttachParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> attachments: array<SurfAttachRecord>;
@group(0) @binding(3) var<storage, read_write> springs: array<SpringRecord>;

@compute @workgroup_size(64)
fn eval_surface_attachments(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.numAttachments) { return; }

  let rec = attachments[idx];
  if (rec.bary.w < 0.5) { return; }

  let p0 = candPin[rec.ids.x].xyz;
  let p1 = candPin[rec.ids.y].xyz;
  let p2 = candPin[rec.ids.z].xyz;

  let e1 = p1 - p0;
  let first = e1 / max(length(e1), 1e-12);
  let nRaw = cross(first, p2 - p0);
  let normal = nRaw / max(length(nRaw), 1e-12);
  let second = cross(normal, first);

  let off = rec.offset.xyz;
  let tgtPos =
    rec.bary.x * p0 + rec.bary.y * p1 + rec.bary.z * p2 +
    off.x * first + off.y * second + off.z * normal;

  let slot = rec.ids.w;
  let oldK = springs[slot].targetAndK.w;
  springs[slot].targetAndK = vec4<f32>(tgtPos, oldK);
}
