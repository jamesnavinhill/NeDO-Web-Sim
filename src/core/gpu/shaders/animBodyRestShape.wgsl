// Dynamic rest-shape recomputation for deformable animated character bodies ('membrane' mode).
// Ported from zhojyu/nedo/nedo/solver/deformable_body.py::_body_rest_shape.
// Runs once per substep after anim_body_predict so existing deterministic energyCloth.wgsl
// evaluates exact 2D membrane regularization against the live animated target surface (zero atomics).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct AnimRestParams {
  numClothFaces: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: AnimRestParams;
@group(0) @binding(1) var<storage, read> inertial: array<vec4<f32>>;     // holds tSub for animated bodies
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;        // w = bodyIdx
@group(0) @binding(3) var<storage, read> bodyParams: array<vec4<f32>>;   // y = bodyKind (1=animated), z = kMem, w = regMode (0=none,1=membrane,2=laplacian)
@group(0) @binding(4) var<storage, read_write> faceDmInv: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> faceMat: array<vec4<f32>>;

@compute @workgroup_size(64)
fn anim_body_rest_shape(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= params.numClothFaces) { return; }

  let tri = faces[f];
  let bp = bodyParams[tri.w];
  if (bp.y < 0.5) { return; }

  let kMem = bp.z;
  let isMembrane = (bp.w > 0.5) && (bp.w < 1.5) && (kMem > 0.0);
  if (!isMembrane) {
    faceMat[f] = vec4<f32>(0.0);
    return;
  }

  let a = inertial[tri.x].xyz;
  let b = inertial[tri.y].xyz;
  let c = inertial[tri.z].xyz;
  let e1 = b - a;
  let e2 = c - a;
  let l1 = max(length(e1), 1e-8);
  let u1 = e1 / l1;
  let n = cross(e1, e2);
  let area2 = max(length(n), 1e-12);
  let u2 = cross(n / area2, u1);
  let x2 = dot(e2, u1);
  let y2 = max(dot(e2, u2), 1e-8);

  faceDmInv[f] = vec4<f32>(1.0 / l1, -x2 / (l1 * y2), 0.0, 1.0 / y2);
  let bulk = 3.0 * kMem;
  let slope = (bulk * (1e-10 - 1.0) - kMem) / 2e-10;
  faceMat[f] = vec4<f32>(0.5 * area2, kMem, bulk, slope);
}
