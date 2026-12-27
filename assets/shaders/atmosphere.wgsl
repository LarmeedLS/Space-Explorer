#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_with_pole_delta,
    perp_from_unit_delta,
    doppler_from_rest_dir,
    intersect_ray_planet_exact_ex,
    project_obs_depth,
    apply_wigner_quat,
    apply_wigner_quat_vec,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::spectral_reflected_sunlight_rgb
#import space_explorer::atmosphere_common::{
    PhysicalAtmoParams,
    integrate_physical_atmosphere,
}

struct AtmosphereUniformData {
    // RGB = rest-frame visor-scaled reference tint, A = solar intensity scale
    color_and_alpha: vec4<f32>,
    // XYZ = unit direction FROM planet TOWARDS Sol, W = canopy visor tint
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
    // Ship bow spotlight for realistic dark-side volumetric atmospheric scattering
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    // Physical SI Bruneton/Hillaire atmosphere profile (Mars, Venus, Titan, Uranus, Neptune)
    rayleigh_beta_and_h: vec4<f32>,
    mie_scatter_and_h: vec4<f32>,
    mie_ext_and_g: vec4<f32>,
    abs_beta_and_center: vec4<f32>,
    abs_width_sun_rad_scale: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> planet rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective planet velocity boost for universal retarded depth: xyz = beta, w = gamma
    body_beta_and_gamma: vec4<f32>,
    // Cancellation-free high-gamma center offset from nearest boost pole: xyz = c_pre - pole, w = +-1 (0 = off)
    center_delta_and_pole: vec4<f32>,
}

struct AtmoShellFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> atmo: AtmosphereUniformData;
@group(2) @binding(1)
var transmittance_tex: texture_2d<f32>;
@group(2) @binding(2)
var transmittance_sampler: sampler;
@group(2) @binding(3)
var multiscatter_tex: texture_2d<f32>;
@group(2) @binding(4)
var multiscatter_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
) -> AtmoShellFragOut {

    let r_planet = atmo.radii_and_heights.x;
    let r_atmo = atmo.radii_and_heights.y;
    let h_planet = atmo.radii_and_heights.z;
    let h_atmo = atmo.radii_and_heights.w;
    let ro = atmo.cam_rel_center_and_dist.xyz;
    let dist_m = atmo.cam_rel_center_and_dist.w;
    let c_unit = atmo.center_unit_and_inside.xyz;
    let sun_dir = normalize(atmo.sun_dir_and_twilight.xyz);
    let visor_tint = atmo.sun_dir_and_twilight.w;
    let sun_intensity = atmo.color_and_alpha.a;

    // 1. Per-pixel camera ray un-aberration + exact Thomas-Wigner rotation into the planet's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let pole_sign = atmo.center_delta_and_pole.w;
    let use_pole_delta = abs(pole_sign) > 0.5;
    let unab = unaberrate_ray_with_pole_delta(obs_dir, atmo.aber_rapidity_and_beta.xyz, pole_sign);
    let rest_dir = unab.dir;
    let rd = apply_wigner_quat(rest_dir, atmo.wigner_quat);
    let delta_world = apply_wigner_quat_vec(unab.delta_pole - atmo.center_delta_and_pole.xyz, atmo.wigner_quat);
    let perp_u_exact = perp_from_unit_delta(rd, delta_world);

    // 2. Millimeter-exact analytical intersections with outer atmosphere and inner solid planet
    let hit_atmo = intersect_ray_planet_exact_ex(
        ro,
        rd,
        r_atmo,
        h_atmo,
        c_unit,
        dist_m,
        perp_u_exact,
        use_pole_delta,
    );
    if hit_atmo.t_range.y <= 0.0 {
        discard;
    }

    let is_far_field = (dist_m >= 50.0 * r_atmo) || (use_pole_delta && dist_m >= 5.0 * r_atmo);
    let t_ca_u = dot(c_unit, rd);
    let t_ca_m = t_ca_u * dist_m;
    let p_ca = select(rd * t_ca_u - c_unit, perp_u_exact, use_pole_delta) * dist_m;
    let outside_atmo = h_atmo >= 0.0;

    let t_start = max(hit_atmo.t_range.x, 0.0);
    var t_end = hit_atmo.t_range.y;
    var hits_ground = false;
    var march_t_start = t_start;
    var march_t_end = t_end;
    var march_t_ca_m = t_ca_m;

    if is_far_field {
        // In far-field (e.g. 0.1–100 AU receding at high gamma or under telephoto zoom), evaluate
        // ground hit and ray-march bounds directly in closest-approach-centered meters
        // (`s = t - t_ca_m ∈ [-r_atmo, +r_atmo]`). Never compare `hit_atmo.t_range.x` against
        // `hit_planet.t_range.x` in `f32`, which otherwise quantizes to identical values across
        // concentric multi-AU ULP rings and falsely discards the atmosphere shell.
        let p_ca_len2 = dot(p_ca, p_ca);
        let r_atmo2 = r_atmo * r_atmo;
        if p_ca_len2 >= r_atmo2 {
            discard;
        }
        let s_hc_atmo = sqrt(max(r_atmo2 - p_ca_len2, 0.0));
        let r_planet2 = r_planet * r_planet;
        hits_ground = p_ca_len2 < r_planet2;
        march_t_start = -s_hc_atmo;
        if hits_ground {
            let s_hc_planet = sqrt(max(r_planet2 - p_ca_len2, 0.0));
            march_t_end = -s_hc_planet;
        } else {
            march_t_end = s_hc_atmo;
        }
        march_t_ca_m = 0.0;
        if march_t_end <= march_t_start {
            discard;
        }
    } else {
        let hit_planet = intersect_ray_planet_exact_ex(
            ro,
            rd,
            r_planet,
            h_planet,
            c_unit,
            dist_m,
            perp_u_exact,
            use_pole_delta,
        );
        hits_ground = hit_planet.t_range.y > 0.0 && hit_planet.t_range.x > 0.0;
        if hits_ground {
            t_end = min(t_end, hit_planet.t_range.x);
        }
        if t_end <= t_start {
            discard;
        }
        march_t_start = t_start;
        march_t_end = t_end;
    }

    // 3. Exact physical Bruneton/Hillaire Rayleigh + Mie + Absorption + Multi-Scattering integration
    var params: PhysicalAtmoParams;
    params.r_planet = r_planet;
    params.r_atmo = r_atmo;
    params.rayleigh_beta = atmo.rayleigh_beta_and_h.xyz;
    params.rayleigh_h = atmo.rayleigh_beta_and_h.w;
    params.mie_scatter = atmo.mie_scatter_and_h.xyz;
    params.mie_h = atmo.mie_scatter_and_h.w;
    params.mie_extinction = atmo.mie_ext_and_g.xyz;
    params.mie_g = atmo.mie_ext_and_g.w;
    params.abs_beta = atmo.abs_beta_and_center.xyz;
    params.abs_center = atmo.abs_beta_and_center.w;
    params.abs_half_width = atmo.abs_width_sun_rad_scale.x;
    params.sun_angular_radius = atmo.abs_width_sun_rad_scale.y;
    params.solar_irradiance_scale = atmo.abs_width_sun_rad_scale.z;

    // Distance-adaptive ray-march step count:
    // - High-detail profile (`abs_width_sun_rad_scale.w > 14.0`, e.g. Terra): 16 steps inside/low orbit
    //   (< 500 km), 10–12 medium (500..25,000 km), 8–10 high (25,000..300,000 km), 6–10 far.
    // - Standard planetary profiles (Mars, Venus, Titan, Uranus, Neptune): 12 inside/low, 8–10 medium, 6–8 far.
    var num_steps: i32 = 12;
    if atmo.abs_width_sun_rad_scale.w > 14.0 {
        num_steps = 16;
        if outside_atmo {
            if h_planet >= 300000000.0 {
                num_steps = select(10, 6, hits_ground);
            } else if h_planet >= 25000000.0 {
                num_steps = select(10, 8, hits_ground);
            } else if h_planet >= 500000.0 {
                num_steps = select(12, 10, hits_ground);
            }
        }
    } else if outside_atmo {
        if dist_m >= r_planet * 6.0 {
            num_steps = select(8, 6, hits_ground);
        } else if dist_m >= r_planet * 1.15 {
            num_steps = select(10, 8, hits_ground);
        }
    }

    let phys = integrate_physical_atmosphere(
        params,
        transmittance_tex,
        transmittance_sampler,
        multiscatter_tex,
        multiscatter_sampler,
        ro,
        rd,
        sun_dir,
        march_t_start,
        march_t_end,
        is_far_field,
        p_ca,
        march_t_ca_m,
        outside_atmo,
        hits_ground,
        sun_intensity,
        num_steps,
        view.world_position.xyz,
        atmo.bow_spot_pos_inv_range_sq,
        atmo.bow_spot_dir_cos_outer,
        atmo.bow_spot_power_cos_inner,
    );

    // 4. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler (fast identity below 450 km/s)
    var color = vec3<f32>(0.0);
    if atmo.aber_rapidity_and_beta.w <= 1.5e-3 {
        color = (phys.inscatter + phys.spot_inscatter) * visor_tint;
    } else {
        let d_pixel = doppler_from_rest_dir(
            rest_dir,
            atmo.flight_dir_and_gamma.xyz,
            atmo.aber_rapidity_and_beta.w,
            atmo.flight_dir_and_gamma.w,
        );
        let peak = max(phys.inscatter.r, max(phys.inscatter.g, phys.inscatter.b));
        if peak > 1e-6 {
            color = spectral_reflected_sunlight_rgb(phys.inscatter / peak, d_pixel) * (peak * visor_tint);
        }

        // Ship bow spotlight volumetric scatter shifted by exact round-trip double-Doppler (D^2)
        let spot_peak = max(phys.spot_inscatter.r, max(phys.spot_inscatter.g, phys.spot_inscatter.b));
        if spot_peak > 1e-6 {
            let d_spot = d_pixel * d_pixel;
            color += spectral_reflected_sunlight_rgb(phys.spot_inscatter / spot_peak, d_spot) * (spot_peak * visor_tint);
        }
    }

    // 5. Premultiplied physical transmittance compositing: `dst_new = color + dst_old * T_view`
    let t_view_lum = dot(phys.transmittance, vec3<f32>(0.2126, 0.7152, 0.0722));
    let opacity = clamp(1.0 - t_view_lum, 0.0, 1.0);
    let out_peak = max(color.r, max(color.g, color.b));
    if opacity < 0.0005 && out_peak < 0.0005 {
        discard;
    }

    // 6. Read-only Reversed-Z depth test so moons cleanly occlude/pass behind planetary atmospheres.
    // Bias `t_start` by 0.9995 (strictly in front of clouds `0.9999` and surface `1.0000`) so
    // `f32` `t_near_u` quantization at multi-AU distances never causes concentric depth-test rings
    // between the outer 100 km atmosphere shell and the solid planet surface.
    let t_depth_raw = select(t_end * 0.995, t_start * 0.9995, outside_atmo);
    let t_depth_univ = body_rest_t_to_univ_depth(t_depth_raw, rd, atmo.body_beta_and_gamma);
    var out: AtmoShellFragOut;
    out.color = vec4<f32>(color, opacity);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
