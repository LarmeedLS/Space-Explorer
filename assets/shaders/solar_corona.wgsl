#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
    project_obs_depth,
    apply_wigner_quat,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::spectral_solar_blackbody_chroma
#import space_explorer::atmosphere_common::eval_ray_atmosphere_transmittance

struct SolarCoronaUniform {
    // rgb: rest-frame HDR corona color, a: overall corona strength (0.0 in SolarFilter mode)
    hdr_color: vec4<f32>,
    // x: physical radius R_sol (m), y: outer corona radius (1.35 * R_sol), z: exact f64 h_corona, w: rest_temp_k (5778 K)
    corona_radii_and_temp: vec4<f32>,
    // xyz: camera offset from true Sol center (`ro`), w: exact f64 `|ro| - R_sol` (m)
    cam_rel_center_and_h: vec4<f32>,
    // xyz: exact f64 unit vector from camera toward Sol (`-ro / |ro|`), w: exact f64 `|ro|` (m)
    center_unit_and_dist: vec4<f32>,
    // xyz: relative rapidity for per-pixel ray un-aberration, w: 1.0 if camera inside proxy
    aber_rapidity_and_inside: vec4<f32>,
    // xyz: unit flight direction, w: beta (0.0 when F5 Doppler OFF)
    flight_dir_and_beta: vec4<f32>,
    // x: gamma (>= 1.0), y: visor_mode, z: grav_freq_ratio (`g_emit * g_obs`, <= 0 defaults to 1.0), w: reserved
    doppler_params: vec4<f32>,
    // Foreground atmospheric planet: xyz = cam offset from planet center (m), w = exact f64 h_planet (m)
    atmo_cam_rel_and_h: vec4<f32>,
    // Foreground atmospheric planet: xyz = exact f64 unit dir from cam toward planet, w = exact f64 dist (m)
    atmo_unit_and_dist: vec4<f32>,
    // Foreground atmospheric planet: x = R_planet (m), y = R_atmo (m), z = 1.0 if active else 0.0, w = pad
    atmo_radii_and_active: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> star rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective star boost for universal retarded depth: xyz = beta_body, w = gamma_body
    body_beta_and_gamma: vec4<f32>,
    // Foreground Black Hole shadow eclipse cone: xyz = unit obs dir toward BH (0 if none), w = cos(alpha_shadow)
    bh_shadow_dir_and_cos: vec4<f32>,
};

struct CoronaFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0) var<uniform> uniforms: SolarCoronaUniform;
@group(2) @binding(1) var atmo_transmittance_tex: texture_2d<f32>;
@group(2) @binding(2) var atmo_transmittance_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
) -> CoronaFragOut {
    if uniforms.hdr_color.a <= 0.001 || uniforms.doppler_params.w > 0.5 {
        discard;
    }

    let r_sol = uniforms.corona_radii_and_temp.x;
    let r_corona = uniforms.corona_radii_and_temp.y;
    let h_corona = uniforms.corona_radii_and_temp.z;
    let rest_temp_k = uniforms.corona_radii_and_temp.w;
    let ro = uniforms.cam_rel_center_and_h.xyz;
    let h_sol = uniforms.cam_rel_center_and_h.w;
    let c_unit = uniforms.center_unit_and_dist.xyz;
    let dist_m = uniforms.center_unit_and_dist.w;

    // 1. Per-pixel camera ray un-aberration + Thomas-Wigner rotation into star's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    if dot(uniforms.bh_shadow_dir_and_cos.xyz, uniforms.bh_shadow_dir_and_cos.xyz) > 0.5
        && dot(obs_dir, uniforms.bh_shadow_dir_and_cos.xyz) > uniforms.bh_shadow_dir_and_cos.w
    {
        discard;
    }
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, uniforms.aber_rapidity_and_inside.xyz);
    let rd = apply_wigner_quat(rest_dir, uniforms.wigner_quat);

    // 2. Cancellation-free analytical intersections with outer corona and solid photosphere
    let hit_corona = intersect_ray_planet_exact(ro, rd, r_corona, h_corona, c_unit, dist_m);
    if hit_corona.t_range.y <= 0.0 {
        discard;
    }

    let t_start = max(hit_corona.t_range.x, 0.0);
    var t_end = hit_corona.t_range.y;

    let hit_sol = intersect_ray_planet_exact(ro, rd, r_sol, h_sol, c_unit, dist_m);
    if hit_sol.t_range.y > 0.0 && hit_sol.t_range.x > 0.0 {
        t_end = min(t_end, hit_sol.t_range.x);
    }

    let path_len = t_end - t_start;
    if path_len <= 1.0 {
        discard;
    }

    // Cancellation-free planet-centered ray anchor for far-field (>= 50 R_corona)
    let is_far_field = dist_m >= 50.0 * r_corona;
    let t_ca_u = dot(c_unit, rd);
    let t_ca_m = t_ca_u * dist_m;
    let p_ca = (rd * t_ca_u - c_unit) * dist_m;

    let corona_scale = max(r_corona / max(r_sol, 1.0), 1.05);
    let max_span = max(corona_scale - 1.0, 0.05);
    let step_t = path_len * 0.25;
    let ds_norm = step_t / max(r_sol, 1.0);

    var optical_depth = 0.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let t = t_start + (f32(i) + 0.5) * step_t;
        let sample_p = select(ro + rd * t, p_ca + rd * (t - t_ca_m), is_far_field);
        let r_norm = length(sample_p) / max(r_sol, 1.0);
        let d_limb = max(0.0, r_norm - 1.0);
        let edge_fade = smoothstep(max_span, max_span * 0.15, d_limb);
        optical_depth += exp(-9.5 * d_limb) * edge_fade * ds_norm;
    }

    let radial_glow = min(optical_depth * 1.15, 1.35);
    if radial_glow <= 0.0005 {
        discard;
    }

    // 3. Per-pixel CIE 1931 Planck blackbody Doppler (exact SR * GR `g_emit * g_obs`) matching photosphere
    let d_sr = doppler_from_rest_dir(
        rest_dir,
        uniforms.flight_dir_and_beta.xyz,
        uniforms.flight_dir_and_beta.w,
        uniforms.doppler_params.x,
    );
    let g_grav = select(1.0, max(uniforms.doppler_params.z, 1e-4), uniforms.doppler_params.z > 0.0);
    let d_pixel = d_sr * g_grav;
    var corona_hdr = uniforms.hdr_color.rgb;
    {
        let t_eff = d_pixel * rest_temp_k;
        if t_eff < 300.0 {
            discard;
        }
        let base_peak = max(corona_hdr.r, max(corona_hdr.g, max(corona_hdr.b, 1e-5)));
        let chroma = spectral_solar_blackbody_chroma(corona_hdr / base_peak, t_eff, d_pixel, 0.0);
        var beaming = 1.0;
        if d_pixel < 1.0 {
            beaming = clamp(d_pixel * d_pixel * d_pixel * smoothstep(300.0, 1600.0, t_eff), 0.0, 1.0);
        } else {
            beaming = clamp(pow(d_pixel, 1.25), 1.0, 3.5);
        }
        // Mirror `sun.wgsl`: gate sapphire-blue saturation ramp on actual relativistic blueshift (`d_pixel > 1.0`)
        // with C1-smooth `shift_t` so hot B0V stars like Star S2 (28,500 K) NEVER snap dim/blue at 30 km/s!
        var final_chroma = chroma;
        var final_peak = base_peak * beaming;
        if d_pixel > 1.0 && t_eff > 6500.0 {
            let shift_t = clamp(log(d_pixel) / log(3.5), 0.0, 1.0);
            let log_t = clamp((log(t_eff) - log(6500.0)) / (log(22000.0) - log(6500.0)), 0.0, 1.0);
            let blue_t = shift_t * shift_t * (3.0 - 2.0 * shift_t) * log_t * log_t * (3.0 - 2.0 * log_t);
            final_chroma = mix(final_chroma, vec3<f32>(0.14, 0.42, 1.0), blue_t);
            final_peak = mix(final_peak, min(final_peak, max(base_peak * 2.2, 32.0)), blue_t);
        }
        corona_hdr = final_chroma * final_peak;
    }

    // 3b. Exact per-pixel Bruneton/Hillaire RGB atmospheric reddening for Sol's corona
    if uniforms.atmo_radii_and_active.z > 0.5 {
        let atmo_t = eval_ray_atmosphere_transmittance(
            atmo_transmittance_tex,
            atmo_transmittance_sampler,
            uniforms.atmo_cam_rel_and_h.xyz,
            rd,
            uniforms.atmo_radii_and_active.x,
            uniforms.atmo_radii_and_active.y,
            uniforms.atmo_cam_rel_and_h.w,
            uniforms.atmo_unit_and_dist.xyz,
            uniforms.atmo_unit_and_dist.w,
            dist_m,
        );
        if atmo_t.w <= 0.001 {
            discard;
        }
        let t_lum = dot(atmo_t.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let chroma_t = (atmo_t.rgb / max(t_lum, 1e-4)) * smoothstep(0.0, 1e-4, t_lum);
        corona_hdr = corona_hdr * (chroma_t * atmo_t.w);
    }

    // 4. Read-only Reversed-Z depth test so foreground planets/moons cleanly eclipse Sol's corona!
    let t_depth_raw = select(t_end * 0.995, t_start, h_corona >= 0.0);
    let t_depth_univ = body_rest_t_to_univ_depth(t_depth_raw, rd, uniforms.body_beta_and_gamma);
    var out: CoronaFragOut;
    out.color = vec4<f32>(corona_hdr * (radial_glow * uniforms.hdr_color.a), 1.0);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
