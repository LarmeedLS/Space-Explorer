#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
}
#import space_explorer::spectral::spectral_reflected_sunlight_rgb

struct AtmosphereUniformData {
    // RGB = rest-frame linear atmospheric scatter tint (visor-scaled), A = peak limb opacity
    color_and_alpha: vec4<f32>,
    // XYZ = unit direction FROM planet TOWARDS Sol, W = twilight sunset scatter intensity (0..1)
    sun_dir_and_twilight: vec4<f32>,
    // X = inner planet radius (m), Y = outer atmosphere radius (m), Z = exact f64 h_planet, W = exact f64 h_atmo
    radii_and_heights: vec4<f32>,
    // XYZ = camera offset from true planet center (`ro`), W = exact f64 `|ro|` (m)
    cam_rel_center_and_dist: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward planet center (`-ro / |ro|`), W = 1.0 if camera inside proxy
    center_unit_and_inside: vec4<f32>,
    // XYZ = relative rapidity for per-pixel ray un-aberration, W = relative beta (0 if F5 OFF)
    aber_rapidity_and_beta: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // Ship bow spotlight for realistic atmospheric scatter on dark hemispheres (Venus, Mars, Titan, Uranus, Neptune)
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
}

struct AtmoShellFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> atmo: AtmosphereUniformData;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> AtmoShellFragOut {
    let expect_front = atmo.center_unit_and_inside.w < 0.5;
    if is_front != expect_front {
        discard;
    }

    let r_planet = atmo.radii_and_heights.x;
    let r_atmo = atmo.radii_and_heights.y;
    let h_planet = atmo.radii_and_heights.z;
    let h_atmo = atmo.radii_and_heights.w;
    let ro = atmo.cam_rel_center_and_dist.xyz;
    let dist_m = atmo.cam_rel_center_and_dist.w;
    let c_unit = atmo.center_unit_and_inside.xyz;

    // 1. Per-pixel camera ray un-aberration into the planet's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rd = unaberrate_ray_from_rapidity(obs_dir, atmo.aber_rapidity_and_beta.xyz);

    // 2. Millimeter-exact analytical intersections with outer atmosphere and inner solid planet
    let hit_atmo = intersect_ray_planet_exact(ro, rd, r_atmo, h_atmo, c_unit, dist_m);
    if hit_atmo.t_range.y <= 0.0 {
        discard;
    }

    let t_start = max(hit_atmo.t_range.x, 0.0);
    var t_end = hit_atmo.t_range.y;
    let hit_planet = intersect_ray_planet_exact(ro, rd, r_planet, h_planet, c_unit, dist_m);
    let hits_ground = hit_planet.t_range.y > 0.0 && hit_planet.t_range.x > 0.0;
    if hits_ground {
        t_end = min(t_end, hit_planet.t_range.x);
    }
    if t_end <= t_start {
        discard;
    }

    // Representative shell normal & Fresnel limb rim (works from space AND from inside the atmosphere!)
    let outside_atmo = h_atmo >= 0.0;
    let N = select(hit_atmo.normal_far, hit_atmo.normal_near, outside_atmo);
    let V = -rd;
    let sun_dir = normalize(atmo.sun_dir_and_twilight.xyz);

    let ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
    let rim = pow(1.0 - ndotv, 2.4);
    let path_norm = clamp((t_end - t_start) / max((r_atmo - r_planet) * 4.0, 1.0), 0.0, 1.5);
    let density = select(clamp(path_norm * 0.75, 0.12, 1.0), mix(0.14, 1.0, rim), outside_atmo);

    // Observer-independent solar day / twilight / night terminator
    let ndotl = dot(N, sun_dir);
    let day_factor = smoothstep(-0.18, 0.45, ndotl);
    let twilight_band = exp(-pow((ndotl + 0.02) / 0.16, 2.0)) * atmo.sun_dir_and_twilight.w;

    let base_col = atmo.color_and_alpha.rgb;
    let sunset_col = vec3<f32>(1.0, 0.42, 0.14);
    let raw_scatter = base_col * day_factor + sunset_col * twilight_band * (0.40 + 0.60 * rim);

    // 3. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler
    let d_pixel = doppler_from_rest_dir(
        rd,
        atmo.flight_dir_and_gamma.xyz,
        atmo.aber_rapidity_and_beta.w,
        atmo.flight_dir_and_gamma.w,
    );
    let peak = max(raw_scatter.r, max(raw_scatter.g, raw_scatter.b));
    var scatter_col = vec3<f32>(0.0);
    if peak > 1e-6 {
        scatter_col = spectral_reflected_sunlight_rgb(raw_scatter / peak, d_pixel) * peak;
    }

    // Ship bow spotlight scattering across dark planetary atmospheres (with exact round-trip D^2 Doppler)
    var spot_alpha_boost = 0.0;
    if dot(atmo.bow_spot_power_cos_inner.rgb, atmo.bow_spot_power_cos_inner.rgb) > 1e-8 {
        let t_mid = 0.5 * (t_start + t_end);
        let P_w = view.world_position.xyz + rd * t_mid;
        let to_light = atmo.bow_spot_pos_inv_range_sq.xyz - P_w;
        let dist_sq = dot(to_light, to_light);
        let factor = dist_sq * atmo.bow_spot_pos_inv_range_sq.w;
        if dist_sq > 1e-4 && factor < 1.0 {
            let L = to_light * inverseSqrt(dist_sq);
            let ndotl_s = smoothstep(-0.15, 0.45, dot(N, L));
            let cd = dot(-atmo.bow_spot_dir_cos_outer.xyz, L);
            let cos_outer = atmo.bow_spot_dir_cos_outer.w;
            let cos_inner = atmo.bow_spot_power_cos_inner.w;
            let cone_t = clamp((cd - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
            if ndotl_s > 0.0 && cone_t > 0.0 {
                let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
                let range_atten = (smooth_f * smooth_f) / max(dist_sq, 0.0001);
                let irrad = (atmo.bow_spot_power_cos_inner.rgb * (range_atten * cone_t * cone_t)) / 2800.0;
                let spot_raw = base_col * irrad * ndotl_s;
                let sp = max(spot_raw.r, max(spot_raw.g, spot_raw.b));
                if sp > 1e-6 {
                    let d_spot = d_pixel * d_pixel;
                    scatter_col += spectral_reflected_sunlight_rgb(spot_raw / sp, d_spot) * sp;
                    spot_alpha_boost = clamp(sp * 1.4, 0.0, 1.0);
                }
            }
        }
    }

    let alpha = clamp(
        atmo.color_and_alpha.a * density * max(max(day_factor, twilight_band * 0.65), spot_alpha_boost),
        0.0,
        0.85,
    );
    if alpha < 0.002 {
        discard;
    }

    // 4. Read-only Reversed-Z depth test so moons cleanly occlude/pass behind planetary atmospheres
    let t_depth_raw = select(t_end * 0.995, t_start, outside_atmo);
    let t_depth = clamp(t_depth_raw, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: AtmoShellFragOut;
    out.color = vec4<f32>(scatter_col, alpha);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
