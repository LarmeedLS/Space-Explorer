#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}
#import space_explorer::relativity_ray::{
    doppler_from_obs_dir,
    unaberrate_ray_from_rapidity,
}
#import space_explorer::cosmic_sky::{
    eval_cosmic_continuum,
    eval_diffuse_milky_way,
}

struct CmbUniform {
    flight_dir: vec3<f32>,
    beta: f32,
    gamma: f32,
    d_apex: f32,
    visor_scale: f32,
    aberration_enabled: u32,
    // XYZ = precomputed forward-apex cosmic continuum HDR, W = glare blend comp_t (0 if gamma <= 120)
    apex_hdr_and_comp_t: vec4<f32>,
    // XYZ = unit direction from ship to Galactic Center (Sgr A*), W = 3D bulge wrap factor [0, 1]
    mw_center_and_bulge: vec4<f32>,
    // X = Milky Way visibility (star_vis * visor_tint * height_atten), Y = grav sky blueshift (>= 1.0),
    // Z = vertical galactic plane tilt sin(b_offset), W = doppler_enabled (1.0 / 0.0)
    mw_exposure_and_flags: vec4<f32>,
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
    // so planets, moons, stars, and the spacecraft naturally occlude the Milky Way & cosmic continuum.
    out.clip_position.z = 0.0;
    out.local_dir = normalize(in.position);
    return out;
}

@fragment
fn fragment(in: CmbVertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.local_dir);
    let flight_dir = normalize(uniforms.flight_dir);

    // Angular footprint of one screen pixel in radians (uniform branch BEFORE any per-pixel discard!)
    var px_rad = 1e-5;
    let comp_t = uniforms.apex_hdr_and_comp_t.w;
    if (uniforms.aberration_enabled != 0u && comp_t > 1e-4) {
        px_rad = max(0.5 * (length(dpdx(dir)) + length(dpdy(dir))), 1e-5);
    }

    let mw_vis = uniforms.mw_exposure_and_flags.x;
    let grav_blueshift = max(uniforms.mw_exposure_and_flags.y, 1.0);
    let plane_tilt_sin = uniforms.mw_exposure_and_flags.z;
    let doppler_on = uniforms.mw_exposure_and_flags.w > 0.5;
    let has_vel = uniforms.beta > 1e-5;
    let has_aber = uniforms.aberration_enabled != 0u && has_vel;

    let safe_gamma = min(max(uniforms.gamma, 1.0), 1.0e12);
    let safe_d_apex = min(max(uniforms.d_apex, 1.0), 2.0e12);

    var rest_dir = dir;
    var d_sr = 1.0;
    if (has_aber) {
        d_sr = doppler_from_obs_dir(dir, flight_dir, uniforms.beta, safe_gamma, safe_d_apex);
        let zeta = min(log(safe_d_apex), 70.0);
        rest_dir = unaberrate_ray_from_rapidity(dir, flight_dir * zeta);
    } else if (has_vel) {
        let cos_theta = clamp(dot(dir, flight_dir), -1.0, 1.0);
        let d_min = 1.0 / max(safe_d_apex, 1.0);
        d_sr = max(safe_gamma * (1.0 + uniforms.beta * cos_theta), d_min);
    }
    let d_local = d_sr * grav_blueshift;

    var hdr_rgb = vec3<f32>(0.0);

    // 1. Subtle 3D-aware diffuse Milky Way stellar band & dark Great Rift dust lane (Step 2.3)
    if (mw_vis > 1e-4) {
        hdr_rgb += eval_diffuse_milky_way(
            rest_dir,
            d_local,
            doppler_on,
            mw_vis,
            uniforms.mw_center_and_bulge.xyz,
            uniforms.mw_center_and_bulge.w,
            plane_tilt_sin,
        );
    }

    // 2. Relativistic Cosmic Electromagnetic Continuum (20 K CIB Dust + 2.7255 K CMB + Synchrotron Radio)
    if (doppler_on && d_local > 24.0) {
        hdr_rgb += eval_cosmic_continuum(rest_dir, d_local, uniforms.visor_scale);
    }

    // 3. Integrated Forward-Cone Optical Diffraction & Lens-Scatter Glare (gamma > ~120..10^10)
    if (doppler_on && has_aber && comp_t > 1e-4) {
        let theta = length(dir - flight_dir);
        if (theta < 0.28) {
            let apex_hdr = uniforms.apex_hdr_and_comp_t.xyz;
            let apex_lum = max(apex_hdr.r, max(apex_hdr.g, apex_hdr.b));
            if (apex_lum > 1e-4) {
                let core_rad = max(0.014, 2.5 * px_rad);
                let core = exp(-pow(theta / core_rad, 2.0)) * 2.4;
                let inner_glare = exp(-pow(theta / 0.036, 2.0)) * 0.55;
                let outer_scatter = exp(-theta / 0.052) * 0.14 * smoothstep(0.28, 0.04, theta);

                let core_col = mix(apex_hdr, vec3<f32>(1.0, 0.99, 0.97) * apex_lum, 0.25);
                let glare_rgb = (core_col * core + apex_hdr * (inner_glare + outer_scatter)) * comp_t;
                hdr_rgb = max(hdr_rgb, glare_rgb);
            }
        }
    }

    if (max(hdr_rgb.r, max(hdr_rgb.g, hdr_rgb.b)) <= 1e-5) {
        discard;
    }

    return vec4<f32>(hdr_rgb, 1.0);
}
