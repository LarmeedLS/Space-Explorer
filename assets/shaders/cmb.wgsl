#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}
#import space_explorer::relativity_ray::{
    doppler_from_obs_dir,
    unaberrate_ray_from_rapidity,
}
#import space_explorer::cosmic_sky::eval_cosmic_continuum

struct CmbUniform {
    flight_dir: vec3<f32>,
    beta: f32,
    gamma: f32,
    d_apex: f32,
    visor_scale: f32,
    aberration_enabled: u32,
};

@group(2) @binding(0) var<uniform> uniforms: CmbUniform;

struct CmbVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct CmbVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_dir: vec3<f32>,
};

@vertex
fn vertex(in: CmbVertexInput) -> CmbVertexOutput {
    var out: CmbVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    // Pin cosmic background to absolute infinite far plane (Z = 0.0 in Reversed-Z depth buffer)
    // so planets, moons, stars, and the spacecraft naturally occlude the cosmic sky continuum.
    out.clip_position.z = 0.0;
    out.local_dir = normalize(in.position);
    return out;
}

@fragment
fn fragment(in: CmbVertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.local_dir);
    let flight_dir = normalize(uniforms.flight_dir);
    let cos_theta = clamp(dot(dir, flight_dir), -1.0, 1.0);

    // Angular footprint of one screen pixel in radians (uniform control flow, for sub-pixel anti-aliasing)
    let px_rad = max(0.5 * (length(dpdx(dir)) + length(dpdy(dir))), 1e-5);

    var hdr_rgb = vec3<f32>(0.0);

    if (uniforms.aberration_enabled != 0u) {
        // 100% EXACT cancellation-free Einstein Doppler under light aberration via space_explorer::relativity_ray
        let d_local = doppler_from_obs_dir(dir, flight_dir, uniforms.beta, uniforms.gamma, uniforms.d_apex);
        // Un-aberrate sky direction into cosmic rest frame for authentic Milky Way dust/synchrotron alignment
        let zeta = log(max(uniforms.d_apex, 1.0));
        let rest_dir = unaberrate_ray_from_rapidity(dir, flight_dir * zeta);
        hdr_rgb = eval_cosmic_continuum(rest_dir, d_local, uniforms.visor_scale);

        // Sub-pixel Airy diffraction anti-aliasing ONLY when the true physical visible spot
        // shrinks smaller than ~1.5 screen pixels (at gamma > ~1,500): smoothly tightens as
        // angular size shrinks so extreme-gamma pinpoints don't stay stuck at one bloom radius.
        let diff = dir - flight_dir;
        let dist_chord = length(diff);
        let psf_sigma = 1.10 * px_rad;
        if (dist_chord < 4.0 * px_rad) {
            let theta_half_phys = 1.0 / max(uniforms.gamma, 1.0);
            if (theta_half_phys < 1.5 * px_rad) {
                let subpixel_blend = clamp(1.0 - theta_half_phys / (1.5 * px_rad), 0.0, 1.0);
                let u_psf = dist_chord / psf_sigma;
                let psf = exp(-0.5 * u_psf * u_psf);
                // Smoothly tighten intensity as the true physical CMB cone shrinks below 1 pixel
                let angular_fill = clamp(sqrt(theta_half_phys / max(px_rad, 1e-5)), 0.18, 1.0);
                let apex_hdr = eval_cosmic_continuum(flight_dir, uniforms.d_apex, uniforms.visor_scale);
                hdr_rgb = max(hdr_rgb, apex_hdr * (psf * subpixel_blend * angular_fill));
            }
        }
    } else {
        // Un-aberrated sky distribution: D(theta_0) = gamma * (1 + beta * cos(theta_0))
        let d_min = 1.0 / max(uniforms.d_apex, 1.0);
        let d_local = max(uniforms.gamma * (1.0 + uniforms.beta * cos_theta), d_min);
        hdr_rgb = eval_cosmic_continuum(dir, d_local, uniforms.visor_scale);
    }

    if (max(hdr_rgb.r, max(hdr_rgb.g, hdr_rgb.b)) <= 1e-5) {
        discard;
    }

    return vec4<f32>(hdr_rgb, 1.0);
}
