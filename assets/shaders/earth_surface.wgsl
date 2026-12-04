#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
    quat_rotate,
    sphere_dir_to_uv,
    apply_retarded_spin_twist,
}
#import space_explorer::spectral::{
    spectral_reflected_sunlight_rgb,
    spectral_planet_thermal_rgb,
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
    // X = relative gamma (>= 1.0), Y = rest temperature (K), Z = canopy visor tint, W = reserved
    doppler_params: vec4<f32>,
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

fn eval_spotlight(
    P: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    albedo: vec3<f32>,
    ocean_mask: f32,
    pos_inv_range_sq: vec4<f32>,
    dir_cos_outer: vec4<f32>,
    power_cos_inner: vec4<f32>,
) -> vec3<f32> {
    if dot(power_cos_inner.rgb, power_cos_inner.rgb) <= 1e-8 {
        return vec3<f32>(0.0);
    }
    let to_light = pos_inv_range_sq.xyz - P;
    let dist_sq = dot(to_light, to_light);
    if dist_sq < 1e-4 {
        return vec3<f32>(0.0);
    }
    let L = to_light * inverseSqrt(dist_sq);
    let ndotl = max(dot(N, L), 0.0);
    if ndotl <= 0.0 {
        return vec3<f32>(0.0);
    }

    // Filament distance & range attenuation (matching Bevy PBR)
    let factor = dist_sq * pos_inv_range_sq.w;
    if factor >= 1.0 {
        return vec3<f32>(0.0);
    }
    let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
    let range_atten = (smooth_f * smooth_f) / max(dist_sq, 0.0001);

    // Spot cone falloff
    let cd = dot(-dir_cos_outer.xyz, L);
    let cos_outer = dir_cos_outer.w;
    let cos_inner = power_cos_inner.w;
    let cone_t = clamp((cd - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
    let spot_atten = cone_t * cone_t;

    // Convert Bevy candela-equivalent lux into ACES display radiance (calibrated to Bevy PBR EV100 exposure)
    let irradiance = (power_cos_inner.rgb * (range_atten * spot_atten)) / 2800.0;

    let H = normalize(L + V);
    let spec = pow(max(dot(N, H), 0.0), 40.0) * ocean_mask * 0.35;
    return irradiance * (albedo * ndotl + vec3<f32>(spec) * ndotl);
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
    @builtin(front_facing) is_front: bool,
) -> EarthFragOut {
    // 1. Per-pixel camera ray un-aberration into Terra's rest frame (100% uniform control flow!)
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, earth.aber_rapidity_and_inside.xyz);

    let r_earth = earth.planet_center_and_radius.w;
    let ro = earth.cam_rel_center_and_h.xyz;
    let h_cam = earth.cam_rel_center_and_h.w;
    let c_unit = earth.center_unit_and_dist.xyz;
    let dist_m = earth.center_unit_and_dist.w;

    // 2. Millimeter-exact analytical ray-sphere intersection at true 1:1 6,371 km radius
    let hit = intersect_ray_planet_exact(ro, rest_dir, r_earth, h_cam, c_unit, dist_m);
    let expect_front = earth.aber_rapidity_and_inside.w < 0.5;
    let hit_valid = (is_front == expect_front) && (hit.t_range.y > 0.0) && (hit.t_range.x >= 0.0);

    // Compute exact body-local equirectangular UV & seam-free derivatives in uniform control flow
    // BEFORE discarding so Naga validates cleanly and antimeridian/limb mipmaps stay artifact-free!
    // Includes exact Terrell-Penrose differential retarded-time spin lag `d_phi = -(omega/c) * (t_hit - t_ref)`
    let N_geom = hit.normal_near;
    let n_local_raw = normalize(quat_rotate(earth.inv_rot_quat, N_geom));
    let n_local = apply_retarded_spin_twist(
        n_local_raw,
        earth.doppler_params.w,
        max(hit.t_range.x, 0.0) - max(h_cam, 0.0),
    );
    let uv = sphere_dir_to_uv(n_local);
    let u_shifted = fract(uv.x + 0.5);

    let du_x_raw = dpdx(uv.x);
    let du_y_raw = dpdy(uv.x);
    let du_x_shift = dpdx(u_shifted);
    let du_y_shift = dpdy(u_shifted);
    let du_x = select(du_x_raw, du_x_shift, abs(du_x_shift) < abs(du_x_raw));
    let du_y = select(du_y_raw, du_y_shift, abs(du_y_shift) < abs(du_y_raw));
    let dv_x = dpdx(uv.y);
    let dv_y = dpdy(uv.y);
    let grad_x = vec2<f32>(du_x, dv_x);
    let grad_y = vec2<f32>(du_y, dv_y);

    if !hit_valid {
        discard;
    }

    let t_hit = hit.t_range.x;
    // Exact world-space rest-frame hit point for ship floodlights (exact to < 1 mm on landing)
    let P = view.world_position.xyz + rest_dir * t_hit;
    let V = -rest_dir;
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

    // Sample all surface textures with explicit seam-free mipmap gradients
    let day_albedo = textureSampleGrad(day_tex, day_sampler, uv, grad_x, grad_y).rgb;
    let night_raw = textureSampleGrad(night_tex, night_sampler, uv, grad_x, grad_y).rgb;
    let surf_data = textureSampleGrad(surface_tex, surface_sampler, uv, grad_x, grad_y);
    let ocean_mask = smoothstep(0.35, 0.65, surf_data.b);

    // Spectral Doppler on reflected planetary surface albedo & white sunlight
    let day_albedo_shifted = spectral_reflected_sunlight_rgb(day_albedo, d_pixel);
    let white_doppler = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_pixel);
    let doppler_visor = white_doppler * visor_tint;
    let thermal_pixel = spectral_planet_thermal_rgb(earth.doppler_params.y, d_pixel) * visor_tint;

    // Apply topographic mountain normal relief strictly on continents (oceans stay smooth)
    let flat_n = vec2<f32>(0.5, 0.5);
    let normal_xy = mix(surf_data.rg, flat_n, ocean_mask);
    let N_surf = perturb_normal(N_geom, earth.planet_north_and_pad.xyz, normal_xy);

    // Cloud density directly overhead & slightly parallax-shifted opposite Sol for 3D cloud shadows
    let cloud_uv = vec2<f32>(uv.x + cloud_offset, uv.y);
    let cloud_here = textureSampleGrad(clouds_tex, clouds_sampler, cloud_uv, grad_x, grad_y).r;
    let shadow_uv = vec2<f32>(cloud_uv.x - 0.0012, clamp(cloud_uv.y + 0.0004, 0.001, 0.999));
    let cloud_shadow_density = textureSampleGrad(clouds_tex, clouds_sampler, shadow_uv, grad_x, grad_y).r;

    // 4. Physical Solar Day Illumination & Precomputed Bruneton Atmospheric Transmittance
    let r_atmo = r_earth + 100000.0;
    let ndotl_geom = dot(N_geom, sun_dir);
    let ndotl_relief = max(dot(N_surf, sun_dir), 0.0);
    let sun_vis = solar_horizon_visibility(r_earth, ndotl_geom, r_earth, 0.00465);
    let solar_grazing = max(ndotl_geom, 0.0);
    // Subtle civil-twilight diffuse sky illumination from the sunlit stratosphere above the terminator
    let twilight_sky_bounce = smoothstep(-0.10, 0.04, ndotl_geom) * smoothstep(0.20, -0.02, ndotl_geom) * 0.065;
    let diffuse_lit = sun_vis * mix(solar_grazing, max(ndotl_relief, solar_grazing * 0.65), 0.80);

    // Cloud shadow dims sunlight hitting oceans & continents beneath thick cloud banks
    let cloud_shadow_floor = mix(0.38, 0.56, ocean_mask);
    let cloud_shadow = mix(1.0, cloud_shadow_floor, cloud_shadow_density * smoothstep(-0.02, 0.25, ndotl_geom));

    // Exact physical Rayleigh + Mie + Ozone solar transmittance normalized to noon white-balance:
    // preserves vivid Blue Marble colors at midday and naturally turns sunlight gold -> crimson at sunset!
    let t_noon = max(sample_transmittance_lut(transmittance_tex, transmittance_sampler, r_earth, 1.0, r_earth, r_atmo), vec3<f32>(0.05));
    let t_sun_raw = sample_transmittance_lut(transmittance_tex, transmittance_sampler, r_earth, max(ndotl_geom, 0.0), r_earth, r_atmo);
    let sun_trans_col = clamp(t_sun_raw / t_noon, vec3<f32>(0.0), vec3<f32>(1.15));

    // 5. Physical Ocean Lighting: Sun-Glint + Subsurface Marine Scatter + Fresnel Daytime Sky Reflection
    let H = normalize(sun_dir + V);
    let ndoth = max(dot(N_surf, H), 0.0);
    let glint_core = pow(ndoth, 72.0) * 0.90;
    let glint_sheen = pow(ndoth, 14.0) * 0.14;
    let ocean_spec = (glint_core + glint_sheen) * ocean_mask * cloud_shadow * sun_vis * smoothstep(0.0, 0.15, ndotl_geom);

    let ndotv = clamp(dot(N_geom, V), 0.0, 1.0);
    let day_sky_vis = smoothstep(-0.08, 0.20, ndotl_geom);
    let ocean_sun_level = day_sky_vis * mix(0.35, 1.0, solar_grazing);
    let ocean_subsurface = vec3<f32>(0.026, 0.105, 0.245)
        * (ocean_mask * ocean_sun_level * cloud_shadow)
        * doppler_visor * sun_scale;

    // Physical Fresnel ocean sky reflection tinted by real solar transmittance (aerial perspective is now
    // computed purely in `earth_atmosphere.wgsl` via physical optical depth — zero duplicate fake haze!)
    let one_minus_ndotv = max(1.0 - ndotv, 0.0);
    let om2 = one_minus_ndotv * one_minus_ndotv;
    let fresnel_water = 0.045 + 0.955 * (om2 * om2);
    let sky_reflect_col = mix(vec3<f32>(0.18, 0.44, 0.90), sun_trans_col * vec3<f32>(0.85, 0.48, 0.26), 1.0 - clamp(t_sun_raw.b / max(t_noon.b, 0.05), 0.0, 1.0));
    let ocean_sky_reflect = sky_reflect_col
        * (fresnel_water * 0.56 * ocean_mask * day_sky_vis * mix(1.0, 0.65, cloud_here))
        * doppler_visor * sun_scale;

    // Tiny isotropic starlight ambient + soft blue-violet civil-twilight sky bounce
    let ambient = day_albedo_shifted * (vec3<f32>(0.0025, 0.0032, 0.0048) + vec3<f32>(0.18, 0.28, 0.55) * twilight_sky_bounce * sun_scale) * visor_tint;
    let land_lit = sun_trans_col * day_albedo_shifted * (diffuse_lit * cloud_shadow * 1.32 * sun_scale * visor_tint);
    let spec_lit = sun_trans_col * doppler_visor * (ocean_spec * sun_scale);
    let day_contrib = land_lit + spec_lit + ocean_subsurface + ocean_sky_reflect + ambient;

    // 7. Night-Side City Lights
    let night_mask = smoothstep(-0.025, -0.20, ndotl_geom);
    let cloud_city_atten = mix(1.0, 0.38, cloud_here);
    let city_lum = max(night_raw.r, max(night_raw.g, night_raw.b));
    let city_color = mix(vec3<f32>(1.0, 0.64, 0.28), vec3<f32>(1.0, 0.88, 0.68), smoothstep(0.15, 0.85, city_lum));
    let city_contrib = night_raw * city_color * (2.3 * earth.thermal_and_night_scale.a * night_mask * cloud_city_atten)
        * white_doppler;

    // 8. Ship Bow & Belly Floodlights with exact round-trip double-Doppler (D^2), cloud shadows,
    //    ocean marine subsurface blue, and atmospheric Rayleigh aerial haze matching sunlight!
    var bow_lit = vec3<f32>(0.0);
    var belly_lit = vec3<f32>(0.0);
    let has_bow = dot(earth.bow_spot_power_cos_inner.rgb, earth.bow_spot_power_cos_inner.rgb) > 1e-8;
    let has_belly = dot(earth.belly_spot_power_cos_inner.rgb, earth.belly_spot_power_cos_inner.rgb) > 1e-8;
    if has_bow || has_belly {
        let d_spot = d_pixel * d_pixel;
        let spot_albedo = spectral_reflected_sunlight_rgb(day_albedo, d_spot);
        let spot_white = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_spot);
        let spot_cloud_shadow = mix(1.0, cloud_shadow_floor, cloud_shadow_density);
        if has_bow {
            let raw_bow = eval_spotlight(
                P, N_surf, V, spot_albedo, ocean_mask,
                earth.bow_spot_pos_inv_range_sq,
                earth.bow_spot_dir_cos_outer,
                earth.bow_spot_power_cos_inner,
            );
            // Measure beam irradiance scale for marine blue subsurface & Rayleigh aerial perspective
            let bow_scale = clamp(max(raw_bow.r, max(raw_bow.g, raw_bow.b)) * 1.8, 0.0, 1.4);
            let spot_marine = vec3<f32>(0.016, 0.072, 0.175) * (ocean_mask * bow_scale * spot_cloud_shadow) * spot_white;
            let spot_aerial = vec3<f32>(0.14, 0.38, 0.90) * (pow(1.0 - ndotv, 2.5) * 0.34 * bow_scale) * spot_white;
            bow_lit = raw_bow * spot_cloud_shadow + spot_marine + spot_aerial;
        }
        if has_belly {
            belly_lit = eval_spotlight(
                P, N_surf, V, spot_albedo, ocean_mask,
                earth.belly_spot_pos_inv_range_sq,
                earth.belly_spot_dir_cos_outer,
                earth.belly_spot_power_cos_inner,
            );
        }
    }

    let final_rgb = day_contrib + city_contrib + bow_lit + belly_lit + thermal_pixel;

    // 9. Write exact Reversed-Z depth along the observed camera ray so Luna, Station Alpha,
    // clouds, and atmosphere occlude pixel-accurately against Terra at every speed & altitude
    let t_depth = clamp(t_hit, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: EarthFragOut;
    out.color = vec4<f32>(final_rgb, 1.0);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
