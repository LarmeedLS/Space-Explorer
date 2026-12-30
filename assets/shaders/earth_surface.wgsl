#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_with_pole_delta,
    perp_from_unit_delta,
    doppler_from_rest_dir,
    intersect_ray_planet_exact_ex,
    quat_rotate,
    sphere_uv_and_grads,
    apply_retarded_spin_twist,
    eval_ship_spotlight_geom,
    eval_single_engine_tube_light,
    EngineTubeSample,
    eval_celestial_eclipse_rgb,
    project_obs_depth,
    apply_wigner_quat,
    apply_wigner_quat_vec,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::{
    spectral_reflected_sunlight_rgb,
    spectral_planet_thermal_rgb,
    eval_terra_local_temperature,
}
#import space_explorer::atmosphere_common::{
    sample_transmittance_lut,
    solar_horizon_visibility,
}

struct EarthSurfaceUniformData {
    // XYZ = unit direction from Earth toward Sol (world space), W = solar illuminance scale
    sun_dir_and_intensity: vec4<f32>,
    // RGB = fallback Doppler + visor tint, A = cloud longitude UV offset
    doppler_tint_and_cloud_offset: vec4<f32>,
    // RGB = fallback thermal emission, A = night city lights visor scale
    thermal_and_night_scale: vec4<f32>,
    // Ship bow spotlights (combined) for night-side illumination
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    // Ship ventral belly landing floodlight for night-side touchdown
    belly_spot_pos_inv_range_sq: vec4<f32>,
    belly_spot_dir_cos_outer: vec4<f32>,
    belly_spot_power_cos_inner: vec4<f32>,
    // XYZ = true un-aberrated Earth center relative to shuttle (m), W = true physical radius (6,371,000 m)
    planet_center_and_radius: vec4<f32>,
    // XYZ = unit world-space North Pole axis of Terra (exact analytical tangent frame), W = rest temp (K)
    planet_north_and_pad: vec4<f32>,
    // XYZ = camera offset from true Earth center (`ro`), W = exact f64 altitude `|ro| - R_earth` (m)
    cam_rel_center_and_h: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward true Earth center, W = exact f64 `|ro|` (m)
    center_unit_and_dist: vec4<f32>,
    // Terra inverse rotation quaternion (x, y, z, w) for body-local equirectangular UV lookup
    inv_rot_quat: vec4<f32>,
    // XYZ = relative rapidity for per-pixel ray un-aberration (0 when landed / F4 OFF),
    // W = 1.0 when camera is inside surface proxy sphere (shade back faces), 0.0 when outside
    aber_rapidity_and_inside: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative beta (0.0 when landed / F5 OFF)
    flight_dir_and_beta: vec4<f32>,
    // X = relative gamma (>= 1.0), Y = rest temperature (K), Z = canopy visor tint, W = omega/c
    doppler_params: vec4<f32>,
    // XYZ = precomputed Terra noon solar transmittance T(r_earth, mu=1), W = pad
    t_noon_and_pad: vec4<f32>,
    // Primary & secondary analytical celestial eclipse occluders (e.g. Luna's real solar eclipse on Terra)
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
    // Ship main-engine twin line-segment firelights
    engine_light_pos_inv_range_sq: vec4<f32>,
    engine_light_axis_and_len: vec4<f32>,
    engine_light_right_and_sep: vec4<f32>,
    engine_light_power_and_pad: vec4<f32>,
}

struct EarthFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> earth: EarthSurfaceUniformData;
@group(2) @binding(1)
var day_tex: texture_2d<f32>;
@group(2) @binding(2)
var day_sampler: sampler;
@group(2) @binding(3)
var night_tex: texture_2d<f32>;
@group(2) @binding(4)
var night_sampler: sampler;
@group(2) @binding(5)
var surface_tex: texture_2d<f32>;
@group(2) @binding(6)
var surface_sampler: sampler;
@group(2) @binding(7)
var clouds_tex: texture_2d<f32>;
@group(2) @binding(8)
var clouds_sampler: sampler;
@group(2) @binding(9)
var transmittance_tex: texture_2d<f32>;
@group(2) @binding(10)
var transmittance_sampler: sampler;

fn finish_spotlight_lit(
    P: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    albedo: vec3<f32>,
    ocean_mask: f32,
    light_pos: vec3<f32>,
    geom: vec4<f32>,
) -> vec3<f32> {
    let irradiance = geom.rgb;
    let ndotl = geom.w;
    var spec = 0.0;
    if ocean_mask > 0.0 {
        let L = normalize(light_pos - P);
        let H = normalize(L + V);
        spec = pow(max(dot(N, H), 0.0), 40.0) * ocean_mask * 0.35;
    }
    return irradiance * (albedo * ndotl + vec3<f32>(spec) * ndotl);
}

fn finish_engine_earth_lit(
    albedo: vec3<f32>,
    ocean_mask: f32,
    eng: EngineTubeSample,
) -> vec3<f32> {
    // Balanced firelight across matte terrain and night oceans: gentle lower-troposphere scatter
    // lifts dark forests & water evenly, with a whisper-subtle per-tap water shimmer along the
    // flame line (zero protruding single-point specular bump following the camera).
    let atmo_floor = vec3<f32>(0.032, 0.034, 0.038);
    let ocean_spray = vec3<f32>(0.022, 0.028, 0.036) * ocean_mask;
    let surf_resp = albedo + atmo_floor + ocean_spray;
    let ocean_glint = eng.spec_irr * (0.005 * ocean_mask);
    return eng.geom.rgb * surf_resp + ocean_glint;
}

fn perturb_normal(N: vec3<f32>, north_axis_raw: vec3<f32>, map_xy: vec2<f32>) -> vec3<f32> {
    // Exact analytical spherical tangent basis (East = +U, South = +V).
    let north_len_sq = dot(north_axis_raw, north_axis_raw);
    let north_axis = select(
        vec3<f32>(0.0, 1.0, 0.0),
        north_axis_raw * inverseSqrt(max(north_len_sq, 1e-12)),
        north_len_sq > 1e-6,
    );

    let east_raw = cross(north_axis, N);
    let east_len_sq = dot(east_raw, east_raw);
    if east_len_sq < 1e-6 {
        return N;
    }
    // Smoothly fade relief right at the exact polar singularity
    let pole_fade = smoothstep(1e-6, 1e-3, east_len_sq);
    let T = east_raw * inverseSqrt(east_len_sq);
    let B = normalize(cross(T, N));

    let n_xy = (map_xy * 2.0 - 1.0) * pole_fade;
    let n_z = sqrt(max(0.0, 1.0 - dot(n_xy, n_xy)));
    return normalize(T * n_xy.x + B * n_xy.y + N * n_z);
}

@fragment
fn fragment(
    in: VertexOutput,
) -> EarthFragOut {
    // 1. Per-pixel camera ray un-aberration + exact Thomas-Wigner rotation into Terra's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let pole_sign = earth.center_delta_and_pole.w;
    let use_pole_delta = abs(pole_sign) > 0.5;
    let unab = unaberrate_ray_with_pole_delta(obs_dir, earth.aber_rapidity_and_inside.xyz, pole_sign);
    let rest_dir = unab.dir;
    let body_world_dir = apply_wigner_quat(rest_dir, earth.wigner_quat);
    let delta_world = apply_wigner_quat_vec(unab.delta_pole - earth.center_delta_and_pole.xyz, earth.wigner_quat);
    let perp_u_exact = perp_from_unit_delta(body_world_dir, delta_world);

    let r_earth = earth.planet_center_and_radius.w;
    let ro = earth.cam_rel_center_and_h.xyz;
    let h_cam = earth.cam_rel_center_and_h.w;
    let c_unit = earth.center_unit_and_dist.xyz;
    let dist_m = earth.center_unit_and_dist.w;

    // 2. Millimeter-exact analytical ray-sphere intersection at true 1:1 6,371 km radius
    let hit = intersect_ray_planet_exact_ex(
        ro,
        body_world_dir,
        r_earth,
        h_cam,
        c_unit,
        dist_m,
        perp_u_exact,
        use_pole_delta,
    );
    let hit_valid = (hit.t_range.y > 0.0) && (hit.t_range.x >= 0.0);

    // Compute exact body-local equirectangular UV & seam-free derivatives in uniform control flow
    // BEFORE discarding so Naga validates cleanly and antimeridian/limb mipmaps stay artifact-free.
    // Includes exact Terrell-Penrose differential retarded-time spin lag `d_phi = -(omega/c) * (t_hit - t_ref)`
    let N_geom = hit.normal_near;
    let n_local_raw = normalize(quat_rotate(earth.inv_rot_quat, N_geom));
    let n_local = apply_retarded_spin_twist(
        n_local_raw,
        earth.doppler_params.w,
        max(hit.t_range.x, 0.0) - max(h_cam, 0.0),
    );
    let uvg = sphere_uv_and_grads(n_local);
    let uv = uvg.uv;
    let grad_x = uvg.grad_x;
    let grad_y = uvg.grad_y;

    if !hit_valid {
        discard;
    }

    let t_hit = hit.t_range.x;
    // Exact world-space rest-frame hit point for ship floodlights (exact to < 1 mm on landing)
    let P = view.world_position.xyz + body_world_dir * t_hit;
    let V = -body_world_dir;
    let sun_dir = normalize(earth.sun_dir_and_intensity.xyz);
    let sun_scale = earth.sun_dir_and_intensity.w;
    let cloud_offset = earth.doppler_tint_and_cloud_offset.a;
    let visor_tint = earth.doppler_params.z;

    // 3. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler
    let d_pixel = doppler_from_rest_dir(
        rest_dir,
        earth.flight_dir_and_beta.xyz,
        earth.flight_dir_and_beta.w,
        earth.doppler_params.x,
    );

    // Sample core day/surface textures with explicit seam-free mipmap gradients
    let day_albedo = textureSampleGrad(day_tex, day_sampler, uv, grad_x, grad_y).rgb;
    let surf_data = textureSampleGrad(surface_tex, surface_sampler, uv, grad_x, grad_y);
    let ocean_mask = smoothstep(0.35, 0.65, surf_data.b);

    // Apply topographic mountain normal relief strictly on continents (oceans stay smooth)
    let flat_n = vec2<f32>(0.5, 0.5);
    let normal_xy = mix(surf_data.rg, flat_n, ocean_mask);
    let N_surf = perturb_normal(N_geom, earth.planet_north_and_pad.xyz, normal_xy);

    // 4. Physical Solar Day Geometry & Gated Texture Fetches (skip 16K night_tex on day side & 8K cloud shadow on night side)
    let r_atmo = r_earth + 100000.0;
    let ndotl_geom = dot(N_geom, sun_dir);
    // City lights ramp in smoothly through late golden hour / civil dusk (+3.7 deg -> -6.6 deg solar
    // elevation) and linger past sunrise, without altering the physical solar terminator itself.
    let night_mask = smoothstep(0.065, -0.115, ndotl_geom);
    let day_sky_vis = smoothstep(-0.08, 0.20, ndotl_geom);

    // Evaluate cheap spotlight cone/range geometry BEFORE cloud shadow & expensive D^2 spectral math
    let has_bow = dot(earth.bow_spot_power_cos_inner.rgb, earth.bow_spot_power_cos_inner.rgb) > 1e-8;
    let has_belly = dot(earth.belly_spot_power_cos_inner.rgb, earth.belly_spot_power_cos_inner.rgb) > 1e-8;
    let has_engine = dot(earth.engine_light_power_and_pad.rgb, earth.engine_light_power_and_pad.rgb) > 1e-8;
    var bow_geom = vec4<f32>(0.0);
    var belly_geom = vec4<f32>(0.0);
    var eng_l: EngineTubeSample;
    eng_l.geom = vec4<f32>(0.0);
    eng_l.spec_irr = vec3<f32>(0.0);
    var eng_r: EngineTubeSample;
    eng_r.geom = vec4<f32>(0.0);
    eng_r.spec_irr = vec3<f32>(0.0);
    if has_bow {
        bow_geom = eval_ship_spotlight_geom(
            P, N_surf,
            earth.bow_spot_pos_inv_range_sq,
            earth.bow_spot_dir_cos_outer,
            earth.bow_spot_power_cos_inner,
            2800.0,
        );
    }
    if has_belly {
        belly_geom = eval_ship_spotlight_geom(
            P, N_surf,
            earth.belly_spot_pos_inv_range_sq,
            earth.belly_spot_dir_cos_outer,
            earth.belly_spot_power_cos_inner,
            2800.0,
        );
    }
    if has_engine {
        let eng_mid = earth.engine_light_pos_inv_range_sq.xyz;
        let eng_inv_r2 = earth.engine_light_pos_inv_range_sq.w;
        let eng_dir = earth.engine_light_axis_and_len.xyz;
        let eng_len = earth.engine_light_axis_and_len.w;
        let eng_off = earth.engine_light_right_and_sep.xyz * earth.engine_light_right_and_sep.w;
        let eng_pow = earth.engine_light_power_and_pad.rgb;
        eng_l = eval_single_engine_tube_light(P, N_surf, V, eng_mid - eng_off, eng_dir, eng_len, eng_inv_r2, eng_pow, 2800.0, 160.0);
        eng_r = eval_single_engine_tube_light(P, N_surf, V, eng_mid + eng_off, eng_dir, eng_len, eng_inv_r2, eng_pow, 2800.0, 160.0);
    }
    let bow_active = bow_geom.w > 0.0 && max(bow_geom.r, max(bow_geom.g, bow_geom.b)) > 1e-6;
    let belly_active = belly_geom.w > 0.0 && max(belly_geom.r, max(belly_geom.g, belly_geom.b)) > 1e-6;
    let eng_l_active = eng_l.geom.w > 0.0 && max(eng_l.geom.r, max(eng_l.geom.g, eng_l.geom.b)) > 1e-6;
    let eng_r_active = eng_r.geom.w > 0.0 && max(eng_r.geom.r, max(eng_r.geom.g, eng_r.geom.b)) > 1e-6;
    let engine_active = eng_l_active || eng_r_active;

    // Spectral Doppler on reflected planetary surface albedo & (when needed) white sunlight
    let day_albedo_shifted = spectral_reflected_sunlight_rgb(day_albedo, d_pixel);
    let need_white_doppler = (ocean_mask > 0.0 && ndotl_geom > -0.08) || night_mask > 0.0;
    var white_doppler = vec3<f32>(1.0);
    if need_white_doppler {
        white_doppler = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_pixel);
    }
    let doppler_visor = white_doppler * visor_tint;
    // Per-pixel Terra thermal model (real seasonal tilt, oceans vs land, hot deserts, polar ice, afternoon lag)
    var thermal_pixel = vec3<f32>(0.0);
    if d_pixel * 345.0 > 800.0 {
        let sun_local = normalize(quat_rotate(earth.inv_rot_quat, sun_dir));
        let t_local = eval_terra_local_temperature(n_local, sun_local, ocean_mask, day_albedo);
        thermal_pixel = spectral_planet_thermal_rgb(t_local, d_pixel) * visor_tint;
    }

    // Cloud density directly overhead & slightly parallax-shifted opposite Sol (gated to pixels that use them)
    let cloud_uv = vec2<f32>(uv.x + cloud_offset, uv.y);
    var cloud_here = 0.0;
    if (ocean_mask > 0.0 && ndotl_geom > -0.08) || night_mask > 0.0 {
        cloud_here = textureSampleGrad(clouds_tex, clouds_sampler, cloud_uv, grad_x, grad_y).r;
    }
    var cloud_shadow_density = 0.0;
    if ndotl_geom > -0.02 || bow_active {
        let shadow_uv = vec2<f32>(cloud_uv.x - 0.0012, clamp(cloud_uv.y + 0.0004, 0.001, 0.999));
        cloud_shadow_density = textureSampleGrad(clouds_tex, clouds_sampler, shadow_uv, grad_x, grad_y).r;
    }

    let ndotl_relief = max(dot(N_surf, sun_dir), 0.0);
    let sun_vis = solar_horizon_visibility(r_earth, ndotl_geom, r_earth, 0.00465);
    let solar_grazing = max(ndotl_geom, 0.0);
    // Subtle civil-twilight diffuse sky illumination from the sunlit stratosphere above the terminator
    let twilight_sky_bounce = smoothstep(-0.10, 0.04, ndotl_geom) * smoothstep(0.20, -0.02, ndotl_geom) * 0.065;
    let diffuse_lit = sun_vis * mix(solar_grazing, max(ndotl_relief, solar_grazing * 0.65), 0.80);

    // Cloud shadow dims sunlight hitting oceans & continents beneath thick cloud banks
    let cloud_shadow_floor = mix(0.38, 0.56, ocean_mask);
    let cloud_shadow = mix(1.0, cloud_shadow_floor, cloud_shadow_density * smoothstep(-0.02, 0.25, ndotl_geom));

    // Precomputed noon solar transmittance (zero per-pixel LUT fetch) + night-gated solar transmittance LUT
    let t_noon = max(earth.t_noon_and_pad.xyz, vec3<f32>(0.05));
    var t_sun_raw = vec3<f32>(0.0);
    var sun_trans_col = vec3<f32>(0.0);
    var eclipse_rgb = vec3<f32>(1.0);
    if ndotl_geom > -0.08 {
        t_sun_raw = sample_transmittance_lut(transmittance_tex, transmittance_sampler, r_earth, max(ndotl_geom, 0.0), r_earth, r_atmo);
        sun_trans_col = clamp(t_sun_raw / t_noon, vec3<f32>(0.0), vec3<f32>(1.15));
        let p_rel_earth = N_geom * r_earth;
        eclipse_rgb = eval_celestial_eclipse_rgb(p_rel_earth, sun_dir, earth.eclipse_occ0_rel_and_r, earth.eclipse_occ0_params)
            * eval_celestial_eclipse_rgb(p_rel_earth, sun_dir, earth.eclipse_occ1_rel_and_r, earth.eclipse_occ1_params);
        sun_trans_col *= eclipse_rgb;
    }

    // 5. Physical Ocean Lighting: Sun-Glint + Subsurface Marine Scatter + Fresnel Daytime Sky Reflection
    var ocean_spec = 0.0;
    if ocean_mask > 0.0 && ndotl_geom > 0.0 {
        let H = normalize(sun_dir + V);
        let ndoth = max(dot(N_surf, H), 0.0);
        let glint_core = pow(ndoth, 72.0) * 0.90;
        let glint_sheen = pow(ndoth, 14.0) * 0.14;
        ocean_spec = (glint_core + glint_sheen) * ocean_mask * cloud_shadow * sun_vis * smoothstep(0.0, 0.15, ndotl_geom);
    }

    let ndotv = clamp(dot(N_geom, V), 0.0, 1.0);
    let ocean_sun_level = day_sky_vis * mix(0.35, 1.0, solar_grazing);
    let ocean_subsurface = vec3<f32>(0.026, 0.105, 0.245)
        * (ocean_mask * ocean_sun_level * cloud_shadow)
        * eclipse_rgb * doppler_visor * sun_scale;

    // Physical Fresnel ocean sky reflection tinted by real solar transmittance (aerial perspective is now
    // computed purely in `earth_atmosphere.wgsl` via physical optical depth — zero duplicate fake haze)
    var ocean_sky_reflect = vec3<f32>(0.0);
    if ocean_mask > 0.0 && day_sky_vis > 0.0 {
        let one_minus_ndotv = max(1.0 - ndotv, 0.0);
        let om2 = one_minus_ndotv * one_minus_ndotv;
        let fresnel_water = 0.045 + 0.955 * (om2 * om2);
        let sky_reflect_col = mix(vec3<f32>(0.18, 0.44, 0.90), sun_trans_col * vec3<f32>(0.85, 0.48, 0.26), 1.0 - clamp(t_sun_raw.b / max(t_noon.b, 0.05), 0.0, 1.0));
        ocean_sky_reflect = sky_reflect_col
            * (fresnel_water * 0.56 * ocean_mask * day_sky_vis * mix(1.0, 0.65, cloud_here))
            * eclipse_rgb * doppler_visor * sun_scale;
    }

    // Tiny isotropic starlight ambient + soft blue-violet civil-twilight sky bounce
    let ambient = day_albedo_shifted * (vec3<f32>(0.0025, 0.0032, 0.0048) + vec3<f32>(0.18, 0.28, 0.55) * twilight_sky_bounce * sun_scale) * visor_tint;
    let land_lit = sun_trans_col * day_albedo_shifted * (diffuse_lit * cloud_shadow * 1.32 * sun_scale * visor_tint);
    let spec_lit = sun_trans_col * doppler_visor * (ocean_spec * sun_scale);
    let day_contrib = land_lit + spec_lit + ocean_subsurface + ocean_sky_reflect + ambient;

    // 7. Night-Side City Lights (16K night_tex strictly gated to night/terminator pixels)
    var city_contrib = vec3<f32>(0.0);
    if night_mask > 0.0 {
        let night_raw = textureSampleGrad(night_tex, night_sampler, uv, grad_x, grad_y).rgb;
        let cloud_city_atten = mix(1.0, 0.38, cloud_here);
        let city_lum = max(night_raw.r, max(night_raw.g, night_raw.b));
        let city_color = mix(vec3<f32>(1.0, 0.64, 0.28), vec3<f32>(1.0, 0.88, 0.68), smoothstep(0.15, 0.85, city_lum));
        city_contrib = night_raw * city_color * (2.3 * earth.thermal_and_night_scale.a * night_mask * cloud_city_atten)
            * white_doppler;
    }

    // 8. Ship Bow, Belly & Main-Engine Lights with exact round-trip double-Doppler (D^2)
    var bow_lit = vec3<f32>(0.0);
    var belly_lit = vec3<f32>(0.0);
    var engine_lit = vec3<f32>(0.0);
    if bow_active || belly_active || engine_active {
        let d_spot = d_pixel * d_pixel;
        let spot_albedo = spectral_reflected_sunlight_rgb(day_albedo, d_spot);
        if bow_active {
            let spot_white = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_spot);
            let spot_cloud_shadow = mix(1.0, cloud_shadow_floor, cloud_shadow_density);
            let raw_bow = finish_spotlight_lit(
                P, N_surf, V, spot_albedo, ocean_mask,
                earth.bow_spot_pos_inv_range_sq.xyz,
                bow_geom,
            );
            // Measure beam irradiance scale for marine blue subsurface & Rayleigh aerial perspective
            let bow_scale = clamp(max(raw_bow.r, max(raw_bow.g, raw_bow.b)) * 1.8, 0.0, 1.4);
            let spot_marine = vec3<f32>(0.016, 0.072, 0.175) * (ocean_mask * bow_scale * spot_cloud_shadow) * spot_white;
            let spot_aerial = vec3<f32>(0.14, 0.38, 0.90) * (pow(1.0 - ndotv, 2.5) * 0.34 * bow_scale) * spot_white;
            bow_lit = raw_bow * spot_cloud_shadow + spot_marine + spot_aerial;
        }
        if belly_active {
            belly_lit = finish_spotlight_lit(
                P, N_surf, V, spot_albedo, ocean_mask,
                earth.belly_spot_pos_inv_range_sq.xyz,
                belly_geom,
            );
        }
        if eng_l_active {
            engine_lit += finish_engine_earth_lit(spot_albedo, ocean_mask, eng_l);
        }
        if eng_r_active {
            engine_lit += finish_engine_earth_lit(spot_albedo, ocean_mask, eng_r);
        }
    }

    let final_rgb = day_contrib + city_contrib + bow_lit + belly_lit + engine_lit + thermal_pixel;

    // 9. Write exact Reversed-Z depth along the observed camera ray so Luna, Station Alpha,
    // clouds, and atmosphere occlude pixel-accurately against Terra at every speed & altitude
    let t_depth_univ = body_rest_t_to_univ_depth(t_hit, body_world_dir, earth.body_beta_and_gamma);
    var out: EarthFragOut;
    out.color = vec4<f32>(final_rgb, 1.0);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
