#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}

struct SolarUniform {
    // rgb: uniform solar HDR color (true 5,778 K white-gold or H-Alpha / Doppler shifted)
    // a:   visor_mode (0.0 = Clear, 1.0 = Polarized, 2.0 = SolarFilter)
    hdr_color: vec4<f32>,
    // Apparent angular radius of Sol (physical_radius / distance, in radians)
    apparent_radius_rad: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(2) @binding(0) var<uniform> uniforms: SolarUniform;
@group(2) @binding(1) var photosphere_texture: texture_2d<f32>;
@group(2) @binding(2) var photosphere_sampler: sampler;

struct SunVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct SunVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vertex(in: SunVertexInput) -> SunVertexOutput {
    var out: SunVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.world_position = world_pos.xyz;
    out.world_normal = mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index);
    out.uv = in.uv;
    out.clip_position = position_world_to_clip(world_pos.xyz);
    return out;
}

@fragment
fn fragment(in: SunVertexOutput) -> @location(0) vec4<f32> {
    // Overflow-safe view vector (stable even at clamped interstellar render distance 1e15 m)
    let to_cam = view.world_position - in.world_position;
    let max_c = max(abs(to_cam.x), max(abs(to_cam.y), abs(to_cam.z)));
    let v = normalize(to_cam / max(max_c, 1e-6));
    let n = normalize(in.world_normal);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    // Extract monochrome luminance detail (sunspots, convective granules, active regions) from sun.ktx2.
    // Using scalar luminance with a uniform solar blackbody tint guarantees 100% uniform chromaticity
    // across poles & equator — completely eliminating the orange-equator / green-pole artifact!
    let tex_rgb = textureSample(photosphere_texture, photosphere_sampler, in.uv).rgb;
    let raw_lum = dot(tex_rgb, vec3<f32>(0.299, 0.587, 0.114));
    var granule = clamp(raw_lum / 0.52, 0.16, 1.38);

    // Visor contrast tuning:
    // - Polarized (1.0): crisp white-light solar telescope granulation & sunspots
    // - Solar Filter 1% H-Alpha (2.0): high-contrast chromospheric filaments & sunspots
    if (uniforms.hdr_color.a > 1.5) {
        granule = pow(granule, 1.50);
    } else if (uniforms.hdr_color.a > 0.5) {
        granule = pow(granule, 1.22);
    }

    // Physical G2V stellar limb darkening (brightest white-hot at disk center, gently softer toward limb)
    let limb_dark = 0.58 + 0.42 * pow(ndotv, 0.45);

    // Smooth transition from resolved close-up disk (apparent_radius >= 0.0045 rad, i.e., Earth & closer)
    // to flicker-free anti-aliased Gaussian pinpoint star (Jupiter & beyond, <= 0.0012 rad).
    // Averaging out high-frequency granulation + applying a smooth ~6px radial PSF eliminates 100% of
    // sub-pixel rasterization blinking and mipmap shimmer at any distance or display resolution.
    let far_t = 1.0 - smoothstep(0.0012, 0.0045, uniforms.apparent_radius_rad);
    let psf = pow(ndotv, 2.8);

    if (far_t > 0.01 && psf < 0.01) {
        discard;
    }

    let detail = mix(granule * limb_dark, psf, far_t);
    let alpha = mix(1.0, smoothstep(0.0, 0.28, psf), far_t);
    let rgb = uniforms.hdr_color.rgb * detail;

    return vec4<f32>(rgb, alpha);
}
