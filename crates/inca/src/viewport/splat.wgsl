// Gaussian splats: one instanced, screen-aligned quad per splat, drawn back-to-front with
// premultiplied alpha. Each 3D covariance is projected to a 2D ellipse through the
// projection's Jacobian at the splat centre (EWA splatting); the colour comes from the
// splat's spherical harmonics, evaluated for the direction from the camera.

struct Light {
    pos: vec4<f32>,
    dir: vec4<f32>,
    color: vec4<f32>,
    params: vec4<f32>,
    half_u: vec4<f32>,
    half_v: vec4<f32>,
};

// must match `Frame` in shader.wgsl (and `FrameUniform` in gpu.rs)
struct Frame {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cam_pos: vec4<f32>,  // w = 1 for ortho
    cam_dir: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    mode: vec4<f32>,
    post: vec4<f32>,     // x exposure (stops), y gamma
    render: vec4<f32>,
    sky: vec4<f32>,
    sky_col: vec4<f32>,
    lights: array<Light, 32>,
    shadow_mats: array<mat4x4<f32>, 32>,
    shadow_info: array<vec4<f32>, 32>,
};

// `Draw` in shader.wgsl, with the fields a splat draw fills (see `Gpu::draw_pass`)
struct Draw {
    model: mat4x4<f32>,
    proj: mat4x4<f32>,   // the frame's projection (view_proj * inverse(view))
    mvp: mat4x4<f32>,
    tint: vec4<f32>,
    params: vec4<f32>,   // x splat scale, y opacity scale, z SH degree to draw, w SH coefficients per splat
    params2: vec4<f32>,  // xy target size in pixels
    shadow: vec4<f32>,
    spec: vec4<f32>,
    sheen: vec4<f32>,
    trans: vec4<f32>,
};

struct Splat {
    pos_op: vec4<f32>,   // xyz centre, w opacity
    cov_a: vec4<f32>,    // covariance xx, xy, xz, yy
    cov_b: vec4<f32>,    // covariance yz, zz
    col: vec4<f32>,      // degree-0 colour (0.5 + SH_C0 * dc)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> draw: Draw;
@group(2) @binding(0) var<storage, read> splats: array<Splat>;
@group(2) @binding(1) var<storage, read> sh: array<f32>;
@group(2) @binding(2) var<storage, read> order: array<u32>;

struct SplatOut {
    @builtin(position) pos: vec4<f32>,
    // position inside the ellipse in standard deviations along its axes
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
};

const SH_C1: f32 = 0.4886025119029199;

fn sh_coef(base: u32, k: u32) -> vec3<f32> {
    let o = (base + k - 1u) * 3u;
    return vec3<f32>(sh[o], sh[o + 1u], sh[o + 2u]);
}

// Real spherical harmonics up to degree 3, in the 3DGS convention.
fn sh_color(idx: u32, base_col: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    var c = base_col;
    let degree = u32(draw.params.z + 0.5);
    let stride = u32(draw.params.w + 0.5);
    if (degree == 0u || stride == 0u) {
        return c;
    }
    let b = idx * stride;
    let x = d.x;
    let y = d.y;
    let z = d.z;
    c += SH_C1 * (-y * sh_coef(b, 1u) + z * sh_coef(b, 2u) - x * sh_coef(b, 3u));
    if (degree < 2u) {
        return c;
    }
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    c += 1.0925484305920792 * x * y * sh_coef(b, 4u)
        - 1.0925484305920792 * y * z * sh_coef(b, 5u)
        + 0.31539156525252005 * (2.0 * zz - xx - yy) * sh_coef(b, 6u)
        - 1.0925484305920792 * x * z * sh_coef(b, 7u)
        + 0.5462742152960396 * (xx - yy) * sh_coef(b, 8u);
    if (degree < 3u) {
        return c;
    }
    c += -0.5900435899266435 * y * (3.0 * xx - yy) * sh_coef(b, 9u)
        + 2.890611442640554 * x * y * z * sh_coef(b, 10u)
        - 0.4570457994644658 * y * (4.0 * zz - xx - yy) * sh_coef(b, 11u)
        + 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_coef(b, 12u)
        - 0.4570457994644658 * x * (4.0 * zz - xx - yy) * sh_coef(b, 13u)
        + 1.445305721320277 * z * (xx - yy) * sh_coef(b, 14u)
        - 0.5900435899266435 * x * (xx - 3.0 * yy) * sh_coef(b, 15u);
    return c;
}

fn culled() -> SplatOut {
    var o: SplatOut;
    o.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    o.uv = vec2<f32>(0.0);
    o.color = vec4<f32>(0.0);
    return o;
}

fn row(m: mat4x4<f32>, r: u32) -> vec4<f32> {
    return vec4<f32>(m[0][r], m[1][r], m[2][r], m[3][r]);
}

@vertex
fn vs_splat(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SplatOut {
    var corners = array<vec2<f32>, 6>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    let idx = order[ii];
    let s = splats[idx];
    let opacity = clamp(s.pos_op.w * draw.params.y, 0.0, 1.0);
    if (opacity < 1.0 / 255.0) {
        return culled();
    }
    let p = vec4<f32>(s.pos_op.xyz, 1.0);
    let mv = frame.view * draw.model;
    let v = mv * p;
    let clip = draw.mvp * p;
    if (clip.w <= 1e-6) {
        return culled();
    }
    let ndc = clip.xy / clip.w;
    if (any(abs(ndc) > vec2<f32>(1.3)) || clip.z / clip.w < 0.0 || clip.z / clip.w > 1.0) {
        return culled();
    }
    // object-space covariance, scaled by splatScale
    let k2 = draw.params.x * draw.params.x;
    let sig = mat3x3<f32>(
        vec3<f32>(s.cov_a.x, s.cov_a.y, s.cov_a.z),
        vec3<f32>(s.cov_a.y, s.cov_a.w, s.cov_b.x),
        vec3<f32>(s.cov_a.z, s.cov_b.x, s.cov_b.y),
    ) * k2;
    let w3 = mat3x3<f32>(mv[0].xyz, mv[1].xyz, mv[2].xyz);
    let sig_v = w3 * sig * transpose(w3);
    // Jacobian of the NDC position w.r.t. the view-space position, scaled to pixels. It is
    // exact for perspective and orthographic projections alike.
    let half = draw.params2.xy * 0.5;
    let r0 = row(draw.proj, 0u).xyz;
    let r1 = row(draw.proj, 1u).xyz;
    let r3 = row(draw.proj, 3u).xyz;
    let j0 = (r0 - ndc.x * r3) / clip.w * half.x;
    let j1 = (r1 - ndc.y * r3) / clip.w * half.y;
    // 2D covariance, with the usual 0.3 px² low-pass so sub-pixel splats stay visible
    let a = dot(j0, sig_v * j0) + 0.3;
    let b = dot(j0, sig_v * j1);
    let c = dot(j1, sig_v * j1) + 0.3;
    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - (a * c - b * b), 0.0));
    let l1 = mid + disc;
    let l2 = max(mid - disc, 0.0);
    var e1 = vec2<f32>(1.0, 0.0);
    if (abs(b) > 1e-9) {
        e1 = normalize(vec2<f32>(b, l1 - a));
    } else if (c > a) {
        e1 = vec2<f32>(0.0, 1.0);
    }
    let e2 = vec2<f32>(-e1.y, e1.x);
    // 3 sigma, capped so a splat right in front of the camera can't flood the GPU; the cap
    // crops the Gaussian (uv stays in sigma units) rather than squeezing it
    let s1 = sqrt(l1);
    let s2 = max(sqrt(l2), 1e-6);
    let h1 = min(3.0 * s1, 2048.0);
    let h2 = min(3.0 * s2, 2048.0);
    let corner = corners[vi];
    let off_px = corner.x * h1 * e1 + corner.y * h2 * e2;
    var o: SplatOut;
    o.pos = vec4<f32>(clip.xy + off_px / half * clip.w, clip.z, clip.w);
    o.uv = corner * vec2<f32>(h1 / s1, h2 / s2);
    // view direction in object space (SH are stored in the splat file's frame)
    let wp = (draw.model * p).xyz;
    var dir_w = frame.cam_dir.xyz;
    if (frame.cam_pos.w < 0.5) {
        dir_w = wp - frame.cam_pos.xyz;
    }
    let m0 = draw.model[0].xyz;
    let m1 = draw.model[1].xyz;
    let m2 = draw.model[2].xyz;
    let det = dot(m0, cross(m1, m2));
    let dir_o = vec3<f32>(dot(cross(m1, m2), dir_w), dot(cross(m2, m0), dir_w), dot(cross(m0, m1), dir_w)) * sign(det);
    let len = length(dir_o);
    var dir = vec3<f32>(0.0, 0.0, 1.0);
    if (len > 1e-12) {
        dir = dir_o / len;
    }
    var col = max(sh_color(idx, s.col.rgb, dir), vec3<f32>(0.0));
    // same display transform as unlit surfaces in fs_mesh
    col = pow(max(col * exp2(frame.post.x), vec3<f32>(0.0)), vec3<f32>(1.0 / frame.post.y));
    o.color = vec4<f32>(col, opacity);
    return o;
}

@fragment
fn fs_splat(i: SplatOut) -> @location(0) vec4<f32> {
    let r2 = dot(i.uv, i.uv);
    if (r2 > 9.0) {
        discard;
    }
    let alpha = i.color.a * exp(-0.5 * r2);
    if (alpha < 1.0 / 255.0) {
        discard;
    }
    return vec4<f32>(i.color.rgb * alpha, alpha);
}
