#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_with_pole_delta,
    perp_from_unit_delta,
    doppler_from_rest_dir,
    intersect_ray_planet_exact_ex,
    quat_rotate,
    sphere_uv_and_grads,
    eval_ship_spotlight_geom,
    eval_celestial_eclipse_rgb,
    project_obs_depth,
    apply_wigner_quat,
    apply_wigner_quat_vec,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::{
    spectral_reflected_sunlight_rgb,
    spectral_planet_thermal_rgb,
}

struct EarthCloudsUniformData {
    // XYZ = unit direction from Earth toward Sol (world space), W = solar illuminance scale
    sun_dir_and_intensity: vec4<f32>,
    // RGB = fallback Doppler + beaming tint, A = cloud longitude UV drift offset
    doppler_tint_and_cloud_offset: vec4<f32>,
    // RGB = fallback thermal emission, A = canopy visor tint / night under-glow scale
    thermal_and_night_scale: vec4<f32>,
    // X = R_earth, Y = R_clouds (1.0022 * R_earth), Z = exact f64 h_earth, W = exact f64 h_clouds
    planet_radii_and_heights: vec4<f32>,
    // XYZ = camera offset from true Earth center (`ro`), W = exact f64 `|ro|` (m)
    cam_rel_center_and_dist: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward true Earth center, W = 1.0 if camera inside clouds proxy
    center_unit_and_inside: vec4<f32>,
    // Terra inverse rotation quaternion (x, y, z, w)
    inv_rot_quat: vec4<f32>,
    // XYZ = relative rapidity vector for ray un-aberration, W = relative beta (0 if F5 OFF)
    aber_rapidity_and_beta: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // Ship bow spotlight for realistic night-side cloud illumination (with round-trip D^2 Doppler)
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    // Primary & secondary analytical celestial eclipse occluders
    eclipse_occ0_rel_and_r: vec4<f32>,
    eclipse_occ0_params: vec4<f32>,
    eclipse_occ1_rel_and_r: vec4<f32>,
    eclipse_occ1_params: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> Terra rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective Terra velocity boost for universal retarded depth: xyz = beta, w = gamma
    body_beta_and_gamma: vec4<f32>,
    // Cancellation-free high-gamma center offset from nearest boost pole: xyz = c_pre - pole, w = +-1 (0 = off)
    center_delta_and_pole: vec4<f32>,
}

struct CloudFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> clouds: EarthCloudsUniformData;
@group(2) @binding(1)
var clouds_tex: texture_2d<f32>;
@group(2) @binding(2)
var clouds_sampler: sampler;
@group(2) @binding(3)
var night_tex: texture_2d<f32>;
@group(2) @binding(4)
var night_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
) -> CloudFragOut {
    // 1. Per-pixel ray un-aberration + exact Thomas-Wigner rotation in uniform control flow
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let pole_sign = clouds.center_delta_and_pole.w;
    let use_pole_delta = abs(pole_sign) > 0.5;
    let unab = unaberrate_ray_with_pole_delta(obs_dir, clouds.aber_rapidity_and_beta.xyz, pole_sign);
    let rest_dir = unab.dir;
    let body_world_dir = apply_wigner_quat(rest_dir, clouds.wigner_quat);
    let delta_world = apply_wigner_quat_vec(unab.delta_pole - clouds.center_delta_and_pole.xyz, clouds.wigner_quat);
    let perp_u_exact = perp_from_unit_delta(body_world_dir, delta_world);

    let r_earth = clouds.planet_radii_and_heights.x;
    let r_clouds = clouds.planet_radii_and_heights.y;
    let h_earth = clouds.planet_radii_and_heights.z;
    let h_clouds = clouds.planet_radii_and_heights.w;
    let ro = clouds.cam_rel_center_and_dist.xyz;
    let dist_m = clouds.cam_rel_center_and_dist.w;
    let c_unit = clouds.center_unit_and_inside.xyz;

    let hit_clouds = intersect_ray_planet_exact_ex(
        ro,
        body_world_dir,
        r_clouds,
        h_clouds,
        c_unit,
        dist_m,
        perp_u_exact,
        use_pole_delta,
    );
    let hit_earth = intersect_ray_planet_exact_ex(
        ro,
        body_world_dir,
        r_earth,
        h_earth,
        c_unit,
        dist_m,
        perp_u_exact,
        use_pole_delta,
    );

    let above_clouds = h_clouds >= 0.0;
    let t_cloud = select(hit_clouds.t_range.y, hit_clouds.t_range.x, above_clouds);
    let N = select(hit_clouds.normal_far, hit_clouds.normal_near, above_clouds);

    // When below the cloud deck (< 14 km altitude or landed), only render overhead clouds (not beneath ground)
    let occluded_by_ground = (!above_clouds)
        && (hit_earth.t_range.y > 0.0)
        && (hit_earth.t_range.x >= 0.0)
        && (hit_earth.t_range.x < t_cloud);
    let hit_valid = (hit_clouds.t_range.y > 0.0)
        && (t_cloud >= 0.0)
        && (!occluded_by_ground);

    // Compute exact body-local equirectangular UV & seam-free derivatives in uniform control flow
    let n_local = normalize(quat_rotate(clouds.inv_rot_quat, N));
    let uvg = sphere_uv_and_grads(n_local);
    let uv = uvg.uv;
    let grad_x = uvg.grad_x;
    let grad_y = uvg.grad_y;

    if !hit_valid {
        discard;
    }

    let sun_dir = normalize(clouds.sun_dir_and_intensity.xyz);
    let sun_scale = clouds.sun_dir_and_intensity.w;
    let cloud_offset = clouds.doppler_tint_and_cloud_offset.a;
    let visor_tint = clouds.thermal_and_night_scale.a;

    // clouds_sampler uses Repeat on U, so explicit seam-free grad avoids any antimeridian mip line
    let cloud_uv = vec2<f32>(uv.x + cloud_offset, uv.y);
    let density = textureSampleGrad(clouds_tex, clouds_sampler, cloud_uv, grad_x, grad_y).r;
    if density < 0.015 {
        discard;
    }

    // Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler
    let d_pixel = doppler_from_rest_dir(
        rest_dir,
        clouds.flight_dir_and_gamma.xyz,
        clouds.aber_rapidity_and_beta.w,
        clouds.flight_dir_and_gamma.w,
    );
    let white_doppler = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_pixel);
    let doppler_visor = white_doppler * visor_tint;

    // Smooth solar terminator across cloud tops with soft sunset/sunrise warmth
    let ndotl = dot(N, sun_dir);
    // Per-pixel cloud-top thermal temperature (cooler high-altitude & polar cloud tops: 214..264 K)
    var thermal_pixel = vec3<f32>(0.0);
    if d_pixel * 275.0 > 800.0 {
        let sun_local = normalize(quat_rotate(clouds.inv_rot_quat, sun_dir));
        let lat_eff = clamp(abs(n_local.y - 0.55 * sun_local.y), 1e-5, 1.0);
        let t_cloud = mix(264.0, 214.0, pow(lat_eff, 1.35)) - 18.0 * density + 6.0 * max(ndotl, 0.0);
        thermal_pixel = spectral_planet_thermal_rgb(t_cloud, d_pixel) * visor_tint;
    }
    let day_lit = smoothstep(-0.14, 0.22, ndotl) * (0.20 + 0.80 * max(ndotl, 0.0));
    let twilight = exp(-pow((ndotl + 0.01) / 0.14, 2.0));
    let cloud_sun_col = mix(vec3<f32>(1.0, 0.99, 0.98), vec3<f32>(1.0, 0.46, 0.20), twilight * 0.72);
    var eclipse_rgb = vec3<f32>(1.0);
    if ndotl > -0.14 {
        let p_rel_earth = N * r_clouds;
        eclipse_rgb = eval_celestial_eclipse_rgb(p_rel_earth, sun_dir, clouds.eclipse_occ0_rel_and_r, clouds.eclipse_occ0_params)
            * eval_celestial_eclipse_rgb(p_rel_earth, sun_dir, clouds.eclipse_occ1_rel_and_r, clouds.eclipse_occ1_params);
    }

    let day_rgb = cloud_sun_col * eclipse_rgb * (day_lit * sun_scale * 1.12) * doppler_visor;

    // Subtle night-side city light diffusion glowing softly through clouds (16K night_tex gated to night side)
    let night_mask = smoothstep(0.05, -0.18, ndotl);
    var city_glow = vec3<f32>(0.0);
    if night_mask > 0.0 {
        let city_under = textureSampleGrad(night_tex, night_sampler, uv, grad_x, grad_y).rgb;
        city_glow = city_under * vec3<f32>(1.0, 0.70, 0.35)
            * (0.28 * visor_tint * night_mask) * white_doppler;
    }

    // Ship bow spotlight illumination on Earth's dark-side cloud banks (spectral math gated inside cone)
    var spot_cloud_rgb = vec3<f32>(0.0);
    var spot_boost = 0.0;
    if dot(clouds.bow_spot_power_cos_inner.rgb, clouds.bow_spot_power_cos_inner.rgb) > 1e-8 {
        let P_cloud = view.world_position.xyz + body_world_dir * t_cloud;
        let spot_geom = eval_ship_spotlight_geom(
            P_cloud, N,
            clouds.bow_spot_pos_inv_range_sq,
            clouds.bow_spot_dir_cos_outer,
            clouds.bow_spot_power_cos_inner,
            2800.0,
        );
        let irrad = spot_geom.rgb;
        let ndotl_spot = spot_geom.w;
        if ndotl_spot > 0.0 && max(irrad.r, max(irrad.g, irrad.b)) > 1e-6 {
            let d_spot = d_pixel * d_pixel;
            let spot_white = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_spot);
            let lit_c = irrad * spot_white * (0.25 + 0.75 * ndotl_spot) * visor_tint;
            spot_cloud_rgb = lit_c;
            spot_boost = clamp(max(lit_c.r, max(lit_c.g, lit_c.b)) * 1.8, 0.0, 1.0);
        }
    }

    // Night clouds remain softly translucent dark silhouettes so bright cities shine through,
    // and become opaque white banks wherever sunlight OR the ship's High Beam hits them.
    // Smooth vertical cloud-deck thickness fade (±2.5 km around 14 km) & horizon grazing taper
    // eliminates any sudden pop when descending through the cloud layer.
    let alt_clear = smoothstep(0.0, 2500.0, abs(h_clouds));
    let view_grazing = abs(dot(N, body_world_dir));
    let grazing_fade = mix(smoothstep(0.0, 0.16, view_grazing), 1.0, smoothstep(2500.0, 15000.0, abs(h_clouds)));
    let lit_presence = max(smoothstep(-0.20, 0.15, ndotl), spot_boost);
    let night_alpha_scale = mix(0.45, 0.92, lit_presence);
    let alpha = clamp(pow(density, 0.82) * night_alpha_scale * alt_clear * grazing_fade, 0.0, 0.94);

    let final_rgb = day_rgb + spot_cloud_rgb + city_glow + thermal_pixel;

    // Depth-test (read-only, depth_write_enabled = false) at exact cloud shell distance along obs_dir
    let t_depth_univ = body_rest_t_to_univ_depth(t_cloud * 0.9999, body_world_dir, clouds.body_beta_and_gamma);
    var out: CloudFragOut;
    out.color = vec4<f32>(final_rgb, alpha);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
