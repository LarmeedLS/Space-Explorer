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
    // XYZ = precomputed forward-apex cosmic continuum HDR, W = glare blend comp_t (0 if gamma <= 120)
    apex_hdr_and_comp_t: vec4<f32>,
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

    // Angular footprint of one screen pixel in radians (uniform branch: only needed for gamma > 120 glare!)
    var px_rad = 1e-5;
    let comp_t = uniforms.apex_hdr_and_comp_t.w;
    if (uniforms.aberration_enabled != 0u && comp_t > 1e-4) {
        px_rad = max(0.5 * (length(dpdx(dir)) + length(dpdy(dir))), 1e-5);
    }

    var hdr_rgb = vec3<f32>(0.0);

    if (uniforms.aberration_enabled != 0u) {
        let safe_gamma = min(max(uniforms.gamma, 1.0), 1.0e12);
        let safe_d_apex = min(max(uniforms.d_apex, 1.0), 2.0e12);
        // 100% EXACT cancellation-free Einstein Doppler under light aberration via space_explorer::relativity_ray
        let d_local = doppler_from_obs_dir(dir, flight_dir, uniforms.beta, safe_gamma, safe_d_apex);

        let diff = dir - flight_dir;
        let theta = length(diff);
        let in_glare_cone = comp_t > 1e-4 && theta < 0.28;

        // Early-out aft & lateral pixels BEFORE unaberrate_ray_from_rapidity + eval_cosmic_continuum!
        // All 3 cosmic continuum bands (20 K dust CIB, 2.7255 K CMB, synchrotron radio) are identically 0 for d_local <= 24.0.
        if (d_local <= 24.0 && !in_glare_cone) {
            discard;
        }

        if (d_local > 24.0) {
            // Un-aberrate sky direction into cosmic rest frame for authentic Milky Way dust/synchrotron alignment
            let zeta = min(log(safe_d_apex), 70.0);
            let rest_dir = unaberrate_ray_from_rapidity(dir, flight_dir * zeta);
            hdr_rgb = eval_cosmic_continuum(rest_dir, d_local, uniforms.visor_scale);
        }

        // Integrated Forward-Cone Optical Diffraction & Lens-Scatter Glare (gamma > ~120..10^10):
        // Uses CPU-precomputed `apex_hdr` (zero per-pixel 16-band Planck integration on glare pixels!).
        if (in_glare_cone) {
            let apex_hdr = uniforms.apex_hdr_and_comp_t.xyz;
            let apex_lum = max(apex_hdr.r, max(apex_hdr.g, apex_hdr.b));
            if (apex_lum > 1e-4) {
                // Tight blazing white-hot optical Airy core + smooth radial lens-scatter corona
                let core_rad = max(0.014, 2.5 * px_rad);
                let core = exp(-pow(theta / core_rad, 2.0)) * 2.4;
                let inner_glare = exp(-pow(theta / 0.036, 2.0)) * 0.55;
                let outer_scatter = exp(-theta / 0.052) * 0.14 * smoothstep(0.28, 0.04, theta);

                // Diffraction glare inherits the TRUE spectral color of the forward apex (`apex_hdr`),
                // with only subtle overexposed-center highlight desaturation — never painting fake blue
                // over a 1,500..4,500 K crimson/golden-orange CMB orb!
                let core_col = mix(apex_hdr, vec3<f32>(1.0, 0.99, 0.97) * apex_lum, 0.25);
                let glare_rgb = (core_col * core + apex_hdr * (inner_glare + outer_scatter)) * comp_t;
                hdr_rgb = max(hdr_rgb, glare_rgb);
            }
        }
    } else {
        // Un-aberrated sky distribution: D(theta_0) = gamma * (1 + beta * cos(theta_0))
        let cos_theta = clamp(dot(dir, flight_dir), -1.0, 1.0);
        let d_min = 1.0 / max(uniforms.d_apex, 1.0);
        let d_local = max(uniforms.gamma * (1.0 + uniforms.beta * cos_theta), d_min);
        if (d_local <= 24.0) {
            discard;
        }
        hdr_rgb = eval_cosmic_continuum(dir, d_local, uniforms.visor_scale);
    }

    if (max(hdr_rgb.r, max(hdr_rgb.g, hdr_rgb.b)) <= 1e-5) {
        discard;
    }

    return vec4<f32>(hdr_rgb, 1.0);
}
