#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
}
#import space_explorer::spectral::spectral_reflected_sunlight_rgb

struct EarthAtmosphereUniformData {
    // XYZ = true un-aberrated Earth center (floating origin space), W = Earth inner solid radius (m)
    planet_center_and_radius: vec4<f32>,
    // XYZ = unit direction from Earth toward Sol (world space), W = outer atmosphere radius (m)
    sun_dir_and_atmo_radius: vec4<f32>,
    // RGB = fallback Doppler + visor tint, A = solar intensity scale
    doppler_tint_and_intensity: vec4<f32>,
    // XYZ = camera offset from true Earth center (`ro`), W = exact f64 altitude `|ro| - R_earth` (m)
    cam_rel_center_and_h: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward true Earth center, W = exact f64 `|ro|` (m)
    center_unit_and_dist: vec4<f32>,
    // XYZ = relative rapidity for per-pixel ray un-aberration, W = 1.0 if camera inside atmo proxy
    aber_rapidity_and_inside: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative beta (0 if F5 OFF)
    flight_dir_and_beta: vec4<f32>,
    // X = relative gamma (>= 1.0), Y = exact f64 `|ro| - R_atmo`, Z = canopy visor tint, W = reserved
    doppler_gamma_h_atmo: vec4<f32>,
    // Ship bow spotlight for realistic Rayleigh blue atmospheric scatter & limb glow under High Beam
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
}

struct AtmoFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> atmo: EarthAtmosphereUniformData;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> AtmoFragOut {
    // Shade proxy ONCE per pixel: front faces when outside proxy, back faces when inside proxy
    let expect_front = atmo.aber_rapidity_and_inside.w < 0.5;
    if is_front != expect_front {
        discard;
    }

    let r_earth = atmo.planet_center_and_radius.w;
    let r_atmo = atmo.sun_dir_and_atmo_radius.w;
    let atmo_thickness = max(r_atmo - r_earth, 1.0);
    let sun_dir = normalize(atmo.sun_dir_and_atmo_radius.xyz);
    let intensity = atmo.doppler_tint_and_intensity.a;
    let visor_tint = atmo.doppler_gamma_h_atmo.z;

    let ro = atmo.cam_rel_center_and_h.xyz;
    let h_cam = atmo.cam_rel_center_and_h.w;
    let h_atmo = atmo.doppler_gamma_h_atmo.y;
    let c_unit = atmo.center_unit_and_dist.xyz;
    let dist_m = atmo.center_unit_and_dist.w;

    // 1. Per-pixel camera ray un-aberration into Terra's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rd = unaberrate_ray_from_rapidity(obs_dir, atmo.aber_rapidity_and_inside.xyz);

    // 2. Millimeter-exact analytical intersections with outer atmosphere and solid Earth
    let hit_atmo = intersect_ray_planet_exact(ro, rd, r_atmo, h_atmo, c_unit, dist_m);
    if hit_atmo.t_range.y <= 0.0 {
        discard;
    }

    let t_start = max(hit_atmo.t_range.x, 0.0);
    var t_end = hit_atmo.t_range.y;

    let hit_earth = intersect_ray_planet_exact(ro, rd, r_earth, h_cam, c_unit, dist_m);
    let hits_ground = hit_earth.t_range.y > 0.0 && hit_earth.t_range.x > 0.0;
    if hits_ground {
        t_end = min(t_end, hit_earth.t_range.x);
    }

    let path_len = t_end - t_start;
    if path_len <= 0.0 {
        discard;
    }

    // Cancellation-free planet-centered ray anchor for far-field (>= 50 R_atmo)
    let is_far_field = dist_m >= 50.0 * r_atmo;
    let t_ca_u = dot(c_unit, rd);
    let t_ca_m = t_ca_u * dist_m;
    let p_ca = (rd * t_ca_u - c_unit) * dist_m;

    // Normalized step length in units of atmosphere thickness (scale-invariant across 1:1 & interstellar)
    let step_t = path_len / 6.0;
    let step_norm = step_t / atmo_thickness;

    // Rayleigh & Mie scattering wavelengths (blue scatters ~5x more strongly than red!)
    let beta_r = vec3<f32>(0.22, 0.56, 1.35);
    let beta_m = vec3<f32>(0.30, 0.34, 0.42);

    // Phase functions in Terra's rest frame (clamped forward Mie lobe & attenuated over ground so
    // looking across Earth's terminator toward Sol never washes the ocean in an opaque white veil)
    let mu = dot(rd, sun_dir);
    let phase_r = 0.75 * (1.0 + mu * mu);
    let g = 0.72;
    let g2 = g * g;
    let phase_m = min(0.55 * (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * mu, 0.02), 1.5), 4.5);
    let mie_ground_atten = select(1.0, 0.20, hits_ground && h_atmo >= 0.0);

    var accum_r = vec3<f32>(0.0);
    var accum_m = vec3<f32>(0.0);
    var spot_accum_r = vec3<f32>(0.0);
    var spot_accum_m = vec3<f32>(0.0);
    var view_opt_r = 0.0;
    var view_opt_m = 0.0;

    let has_bow_spot = dot(atmo.bow_spot_power_cos_inner.rgb, atmo.bow_spot_power_cos_inner.rgb) > 1e-8;

    for (var i = 0; i < 6; i = i + 1) {
        let t = t_start + (f32(i) + 0.5) * step_t;
        let sample_p = select(ro + rd * t, p_ca + rd * (t - t_ca_m), is_far_field);
        let sample_r = length(sample_p);
        let h = clamp((sample_r - r_earth) / atmo_thickness, 0.0, 1.0);

        let dens_r = exp(-h * 5.2) * smoothstep(1.0, 0.72, h) * step_norm;
        let dens_m = exp(-h * 13.5) * smoothstep(1.0, 0.78, h) * step_norm;
        view_opt_r += dens_r;
        view_opt_m += dens_m;

        // Solar grazing angle at this altitude sample
        let up = sample_p / max(sample_r, 1.0);
        let sun_dot = dot(up, sun_dir);

        // Smooth shadow cutoff below the horizon (tightened so tenuous night-side exosphere
        // doesn't inflate into a thick white fog ring under 6x relativistic beaming!)
        let horizon_cos = -sqrt(max(1.0 - (r_earth * r_earth) / max(sample_r * sample_r, r_earth * r_earth), 0.0));
        let sun_vis = smoothstep(horizon_cos - 0.04, horizon_cos + 0.16, sun_dot);

        // Approximate solar airmass through the spherical atmosphere (Chapman-like curve)
        let airmass = 1.0 / max(sun_dot + 0.22, 0.075);
        let sun_opt_r = exp(-h * 4.5) * min(airmass * 0.48, 8.5);
        let sun_opt_m = exp(-h * 11.0) * min(airmass * 0.35, 6.0);

        let trans = exp(-(beta_r * (view_opt_r * 0.32 + sun_opt_r) + beta_m * (view_opt_m * 0.18 + sun_opt_m)));
        accum_r += trans * dens_r * sun_vis;
        accum_m += trans * dens_m * sun_vis;

        // Ship bow spotlight Rayleigh/Mie atmospheric scattering (lights up dark-side sky haze & limb!)
        if has_bow_spot {
            let P_w = view.world_position.xyz + rd * t;
            let to_light = atmo.bow_spot_pos_inv_range_sq.xyz - P_w;
            let dist_sq = dot(to_light, to_light);
            let factor = dist_sq * atmo.bow_spot_pos_inv_range_sq.w;
            if dist_sq > 1e-4 && factor < 1.0 {
                let L = to_light * inverseSqrt(dist_sq);
                let cd = dot(-atmo.bow_spot_dir_cos_outer.xyz, L);
                let cos_outer = atmo.bow_spot_dir_cos_outer.w;
                let cos_inner = atmo.bow_spot_power_cos_inner.w;
                let cone_t = clamp((cd - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
                if cone_t > 0.0 {
                    let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
                    let range_atten = (smooth_f * smooth_f) / max(dist_sq, 0.0001);
                    let spot_irrad = (atmo.bow_spot_power_cos_inner.rgb * (range_atten * cone_t * cone_t)) / 2800.0;
                    // Atmospheric attenuation along view ray + gentle back-scatter Rayleigh phase
                    let view_trans = exp(-(beta_r * (view_opt_r * 0.45) + beta_m * (view_opt_m * 0.25)));
                    let spot_vis = smoothstep(horizon_cos - 0.08, horizon_cos + 0.18, dot(up, L));
                    spot_accum_r += view_trans * spot_irrad * (dens_r * spot_vis);
                    spot_accum_m += view_trans * spot_irrad * (dens_m * spot_vis);
                }
            }
        }
    }

    let scatter_r = accum_r * beta_r * phase_r;
    let scatter_m = accum_m * beta_m * (phase_m * 0.45 * mie_ground_atten);
    let raw_scatter = (scatter_r + scatter_m) * (1.25 * intensity);

    // 3. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler (preserves HDR peak!)
    let d_pixel = doppler_from_rest_dir(
        rd,
        atmo.flight_dir_and_beta.xyz,
        atmo.flight_dir_and_beta.w,
        atmo.doppler_gamma_h_atmo.x,
    );
    let scatter_peak = max(raw_scatter.r, max(raw_scatter.g, raw_scatter.b));
    var color = vec3<f32>(0.0);
    if scatter_peak > 1e-6 {
        let shifted_chroma = spectral_reflected_sunlight_rgb(raw_scatter / scatter_peak, d_pixel);
        // Cap thin-atmosphere relativistic beaming over Earth's disk so blueshifted twilight air
        // stays translucent & colorful instead of turning into an opaque white fog veil
        let shifted_peak = max(shifted_chroma.r, max(shifted_chroma.g, shifted_chroma.b));
        let disk_beam_cap = select(3.0, 1.55, hits_ground && h_atmo >= 0.0);
        let beam_scale = min(shifted_peak, disk_beam_cap) / max(shifted_peak, 1e-5);
        color = shifted_chroma * (beam_scale * scatter_peak * visor_tint);
    }

    // Add ship spotlight Rayleigh + Mie scatter shifted by exact round-trip double-Doppler (D^2)
    if has_bow_spot {
        let spot_raw = (spot_accum_r * beta_r * 1.15 + spot_accum_m * beta_m * 0.22) * 0.95;
        let spot_peak = max(spot_raw.r, max(spot_raw.g, spot_raw.b));
        if spot_peak > 1e-6 {
            let d_spot = d_pixel * d_pixel;
            let spot_shifted = spectral_reflected_sunlight_rgb(spot_raw / spot_peak, d_spot);
            color += spot_shifted * (spot_peak * visor_tint);
        }
    }

    // Soft Reinhard-like highlight rolloff before additive composite
    color = color / (vec3<f32>(1.0) + color * 0.45);

    // Subtle visibility boost when looking out from inside the atmosphere (daytime blue sky on Earth!)
    let cam_alt_frac = clamp(h_cam / atmo_thickness, 0.0, 1.0);
    let inside_sky_boost = mix(1.55, 1.0, smoothstep(0.0, 0.85, cam_alt_frac));
    color *= inside_sky_boost;

    let alpha = clamp(max(color.r, max(color.g, color.b)), 0.0, 1.0);
    if alpha < 0.001 {
        discard;
    }

    // 4. Depth-test (read-only, depth_write_enabled = false) against Earth surface, Station Alpha & Luna:
    // - Outside atmosphere: test at entry `t_start` (foreground moons/stations occlude limb cleanly)
    // - Inside atmosphere: test just in front of `t_end` (renders over ground AND over daytime sky/Moon!)
    let t_depth_raw = select(t_end * 0.995, t_start, h_atmo >= 0.0);
    let t_depth = clamp(t_depth_raw, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: AtmoFragOut;
    out.color = vec4<f32>(color, alpha);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
