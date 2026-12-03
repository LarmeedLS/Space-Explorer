#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
}
#import space_explorer::spectral::spectral_blackbody_rgb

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
    // x: gamma (>= 1.0), y: visor_mode, z: reserved, w: reserved
    doppler_params: vec4<f32>,
};

struct CoronaFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0) var<uniform> uniforms: SolarCoronaUniform;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> CoronaFragOut {
    if uniforms.hdr_color.a <= 0.001 {
        discard;
    }

    let expect_front = uniforms.aber_rapidity_and_inside.w < 0.5;
    if is_front != expect_front {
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

    // 1. Per-pixel camera ray un-aberration into Sol's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rd = unaberrate_ray_from_rapidity(obs_dir, uniforms.aber_rapidity_and_inside.xyz);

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

    // 3. Per-pixel CIE 1931 Planck blackbody Doppler matching Sol's photosphere
    let d_pixel = doppler_from_rest_dir(
        rd,
        uniforms.flight_dir_and_beta.xyz,
        uniforms.flight_dir_and_beta.w,
        uniforms.doppler_params.x,
    );
    var corona_hdr = uniforms.hdr_color.rgb;
    if abs(d_pixel - 1.0) >= 1e-4 {
        let t_eff = d_pixel * rest_temp_k;
        if t_eff < 300.0 {
            discard;
        }
        let bb = spectral_blackbody_rgb(t_eff);
        let base_peak = max(corona_hdr.r, max(corona_hdr.g, max(corona_hdr.b, 1e-5)));
        let bb_peak = max(bb.r, max(bb.g, max(bb.b, 1e-4)));
        let shift_blend = clamp(abs(log(max(d_pixel, 1e-4))) * 3.5, 0.0, 1.0);
        let chroma = mix(corona_hdr / base_peak, bb / bb_peak, shift_blend);
        var beaming = 1.0;
        if d_pixel < 1.0 {
            beaming = clamp(d_pixel * d_pixel * d_pixel * smoothstep(300.0, 1600.0, t_eff), 0.0, 1.0);
        } else {
            beaming = clamp(pow(d_pixel, 1.25), 1.0, 3.5);
        }
        corona_hdr = chroma * (base_peak * beaming);
    }

    // 4. Read-only Reversed-Z depth test so foreground planets/moons cleanly eclipse Sol's corona!
    let t_depth_raw = select(t_end * 0.995, t_start, h_corona >= 0.0);
    let t_depth = clamp(t_depth_raw, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: CoronaFragOut;
    out.color = vec4<f32>(corona_hdr * (radial_glow * uniforms.hdr_color.a), 1.0);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
