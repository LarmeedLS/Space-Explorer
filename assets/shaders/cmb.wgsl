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
        let safe_gamma = min(max(uniforms.gamma, 1.0), 1.0e12);
        let safe_d_apex = min(max(uniforms.d_apex, 1.0), 2.0e12);
        // 100% EXACT cancellation-free Einstein Doppler under light aberration via space_explorer::relativity_ray
        let d_local = doppler_from_obs_dir(dir, flight_dir, uniforms.beta, safe_gamma, safe_d_apex);
        // Un-aberrate sky direction into cosmic rest frame for authentic Milky Way dust/synchrotron alignment
        let zeta = min(log(safe_d_apex), 70.0);
        let rest_dir = unaberrate_ray_from_rapidity(dir, flight_dir * zeta);
        hdr_rgb = eval_cosmic_continuum(rest_dir, d_local, uniforms.visor_scale);

        // Integrated Forward-Cone Optical Diffraction & Lens-Scatter Glare (gamma > ~150..10^10):
        // At ultra-relativistic gamma (10^4..10^9), relativistic aberration compresses the entire
        // visible universe (flat power-law Synchrotron Radio + CMB Rayleigh-Jeans tail + 100B stars)
        // into a tiny < 1/gamma cone dead ahead delivering thousands of lux into the viewport lens!
        // Real camera/eye diffraction (Airy core + optical scatter halo) renders this immense flux
        // as a blazing incandescent white star-orb with a cool sapphire diffraction corona (never
        // vanishing into a sub-pixel black void at gamma = 10^5..10^9!).
        let diff = dir - flight_dir;
        let theta = length(diff);
        if (safe_gamma > 120.0 && theta < 0.28) {
            let comp_t = smoothstep(log(120.0), log(3000.0), log(safe_gamma));
            if (comp_t > 1e-4) {
                let apex_hdr = eval_cosmic_continuum(flight_dir, safe_d_apex, uniforms.visor_scale);
                let apex_lum = max(apex_hdr.r, max(apex_hdr.g, apex_hdr.b));
                if (apex_lum > 1e-4) {
                    // Tight blazing white-hot optical Airy core + smooth radial lens-scatter corona
                    let core_rad = max(0.014, 2.5 * px_rad);
                    let core = exp(-pow(theta / core_rad, 2.0)) * 2.4;
                    let inner_glare = exp(-pow(theta / 0.036, 2.0)) * 0.55;
                    let outer_scatter = exp(-theta / 0.052) * 0.14 * smoothstep(0.28, 0.04, theta);

                    // Broadband synchrotron white core + cool sapphire CMB Rayleigh-Jeans outer scatter
                    let white_core = vec3<f32>(1.0, 0.98, 0.96) * apex_lum;
                    let blue_rim = mix(apex_hdr, vec3<f32>(0.42, 0.70, 1.0) * apex_lum, 0.55);
                    let glare_rgb = (white_core * core + mix(white_core, blue_rim, 0.45) * inner_glare + blue_rim * outer_scatter) * comp_t;
                    hdr_rgb = max(hdr_rgb, glare_rgb);
                }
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
