#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct EarthSurfaceUniformData {
    // XYZ = unit direction from Earth toward Sol (world space), W = solar illuminance scale
    sun_dir_and_intensity: vec4<f32>,
    // RGB = relativistic Doppler + beaming tint on reflected sunlight, A = cloud longitude UV offset
    doppler_tint_and_cloud_offset: vec4<f32>,
    // RGB = relativistic blueshifted thermal IR emission, A = night city lights intensity scale
    thermal_and_night_scale: vec4<f32>,
    // Ship bow spotlights (combined) for night-side illumination
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    // Ship ventral belly landing floodlight for night-side touchdown
    belly_spot_pos_inv_range_sq: vec4<f32>,
    belly_spot_dir_cos_outer: vec4<f32>,
    belly_spot_power_cos_inner: vec4<f32>,
    // XYZ = Earth world center (floating origin space), W = Earth render radius (m)
    planet_center_and_radius: vec4<f32>,
    // XYZ = unit world-space North Pole axis of Terra (exact analytical tangent frame)
    planet_north_and_pad: vec4<f32>,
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
    let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
    let range_atten = (smooth_f * smooth_f) / max(dist_sq, 0.0001);

    // Spot cone falloff
    let cd = dot(-dir_cos_outer.xyz, L);
    let cos_outer = dir_cos_outer.w;
    let cos_inner = power_cos_inner.w;
    let cone_t = clamp((cd - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
    let spot_atten = cone_t * cone_t;

    // Convert Bevy candela-equivalent lux into ACES display radiance (4500 lux ~ 1.0 sunlit factor)
    let irradiance = (power_cos_inner.rgb * (range_atten * spot_atten)) / 4500.0;

    let H = normalize(L + V);
    let spec = pow(max(dot(N, H), 0.0), 40.0) * ocean_mask * 0.35;
    return irradiance * (albedo * ndotl + vec3<f32>(spec) * ndotl);
}

fn perturb_normal(N: vec3<f32>, north_axis_raw: vec3<f32>, map_xy: vec2<f32>) -> vec3<f32> {
    // Exact analytical spherical tangent basis (East = +U, South = +V).
    // Avoids screen-space dpdx(uv)/dpdy(uv), which hit 1-ULP f32 quantization (< 6e-8)
    // at low altitude (< 2 km) on a 6,371 km sphere and caused random lines/static on continents.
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
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let N_geom = normalize(in.world_normal);
    let P = in.world_position.xyz;
    let V = normalize(view.world_position.xyz - P);
    let sun_dir = normalize(earth.sun_dir_and_intensity.xyz);
    let sun_scale = earth.sun_dir_and_intensity.w;
    let doppler_tint = earth.doppler_tint_and_cloud_offset.rgb;
    let cloud_offset = earth.doppler_tint_and_cloud_offset.a;

    // Sample all surface textures
    let day_albedo = textureSample(day_tex, day_sampler, in.uv).rgb;
    let night_raw = textureSample(night_tex, night_sampler, in.uv).rgb;
    let surf_data = textureSample(surface_tex, surface_sampler, in.uv);
    let ocean_mask = smoothstep(0.35, 0.65, surf_data.b);

    // Apply topographic mountain normal relief strictly on continents (oceans stay smooth)
    let flat_n = vec2<f32>(0.5, 0.5);
    let normal_xy = mix(surf_data.rg, flat_n, ocean_mask);
    let N_surf = perturb_normal(N_geom, earth.planet_north_and_pad.xyz, normal_xy);

    // Cloud density directly overhead & slightly parallax-shifted opposite Sol for 3D cloud shadows
    // (clouds_sampler uses Repeat on U, so skip fract() to avoid 1px mip discontinuity at U=0/1)
    let cloud_uv = vec2<f32>(in.uv.x + cloud_offset, in.uv.y);
    let cloud_here = textureSample(clouds_tex, clouds_sampler, cloud_uv).r;
    let shadow_uv = vec2<f32>(cloud_uv.x - 0.0012, clamp(cloud_uv.y + 0.0004, 0.001, 0.999));
    let cloud_shadow_density = textureSample(clouds_tex, clouds_sampler, shadow_uv).r;

    // 1. Solar Day Illumination & Atmospheric Civil Twilight Terminator
    // Real atmospheric refraction lifts the solar disk ~0.83° above the geometric horizon and
    // Rayleigh sky-bounce illuminates land smoothly through civil twilight (down to -6°, ndotl ≈ -0.105).
    let ndotl_geom = dot(N_geom, sun_dir);
    let ndotl_relief = max(dot(N_surf, sun_dir), 0.0);
    let terminator_smooth = smoothstep(-0.11, 0.14, ndotl_geom);
    let solar_grazing = max(ndotl_geom + 0.025, 0.0);
    let twilight_sky_bounce = smoothstep(-0.11, 0.05, ndotl_geom) * smoothstep(0.24, -0.02, ndotl_geom) * 0.095;
    let diffuse_lit = terminator_smooth * mix(solar_grazing, max(ndotl_relief, solar_grazing * 0.65), 0.80)
        + twilight_sky_bounce;

    // Cloud shadow dims sunlight hitting oceans & continents beneath thick cloud banks
    // (slightly softer on water because open-sky bounce still illuminates the ocean surface)
    let cloud_shadow_floor = mix(0.38, 0.56, ocean_mask);
    let cloud_shadow = mix(1.0, cloud_shadow_floor, cloud_shadow_density * smoothstep(-0.02, 0.25, ndotl_geom));

    // Rayleigh-filtered warm sunset/sunrise tint right along the solar terminator
    let twilight = exp(-pow((ndotl_geom + 0.01) / 0.13, 2.0));
    let sunlight_col = mix(vec3<f32>(1.0, 0.98, 0.95), vec3<f32>(1.0, 0.52, 0.24), twilight * 0.65)
        * doppler_tint * sun_scale;

    // 2. Physical Ocean Lighting: Sun-Glint + Subsurface Marine Scatter + Fresnel Daytime Sky Reflection
    // Satellite deep-ocean albedo in linear space is very dark (~0.01-0.03), so looking straight down
    // at low altitude requires real daytime sky-dome reflection & volumetric seawater scatter so the
    // sunlit ocean reads as deep cerulean blue instead of night-black (while still turning dark at night).
    let H = normalize(sun_dir + V);
    let ndoth = max(dot(N_surf, H), 0.0);
    let glint_core = pow(ndoth, 72.0) * 0.90;
    let glint_sheen = pow(ndoth, 14.0) * 0.14;
    let ocean_spec = (glint_core + glint_sheen) * ocean_mask * cloud_shadow * smoothstep(0.0, 0.18, ndotl_geom);

    let ndotv = clamp(dot(N_geom, V), 0.0, 1.0);
    let day_sky_vis = smoothstep(-0.10, 0.22, ndotl_geom);
    let ocean_sun_level = day_sky_vis * mix(0.32, 1.0, max(ndotl_geom, 0.0));
    // Volumetric deep-water blue-teal scatter (clearly visible even looking straight down at ndotv = 1)
    let ocean_subsurface = vec3<f32>(0.016, 0.072, 0.175)
        * (ocean_mask * ocean_sun_level * cloud_shadow)
        * doppler_tint * sun_scale;
    // Schlick Fresnel sky-dome reflection (azure sky overhead, warm golden-orange at sunset)
    let fresnel_water = 0.045 + 0.955 * pow(1.0 - ndotv, 4.0);
    let sky_reflect_col = mix(vec3<f32>(0.16, 0.42, 0.88), vec3<f32>(0.92, 0.48, 0.24), twilight * 0.65);
    let ocean_sky_reflect = sky_reflect_col
        * (fresnel_water * 0.46 * ocean_mask * day_sky_vis * mix(1.0, 0.65, cloud_here))
        * doppler_tint * sun_scale;

    // 3. Subtle Aerial Perspective Rayleigh Blue Haze across the sunlit disk
    let limb_haze = pow(1.0 - ndotv, 2.8) * smoothstep(-0.08, 0.35, ndotl_geom);
    let aerial_blue = vec3<f32>(0.16, 0.42, 0.95) * doppler_tint * sun_scale * (limb_haze * 0.42);

    // Tiny isotropic starlight ambient so unlit oceans aren't harsh digital zero
    let ambient = day_albedo * vec3<f32>(0.0025, 0.0032, 0.0048) * doppler_tint;
    let day_contrib = sunlight_col * (day_albedo * diffuse_lit * cloud_shadow * 1.15 + vec3<f32>(ocean_spec))
        + ocean_subsurface + ocean_sky_reflect + aerial_blue + ambient;

    // 4. Night-Side City Lights (emerge cleanly after sunset through civil-to-nautical twilight,
    // staying off during late-afternoon golden hour before the Sun drops below the horizon)
    let night_mask = smoothstep(-0.025, -0.20, ndotl_geom);
    let cloud_city_atten = mix(1.0, 0.38, cloud_here);
    let city_lum = max(night_raw.r, max(night_raw.g, night_raw.b));
    let city_color = mix(vec3<f32>(1.0, 0.64, 0.28), vec3<f32>(1.0, 0.88, 0.68), smoothstep(0.15, 0.85, city_lum));
    let city_contrib = night_raw * city_color * (2.3 * earth.thermal_and_night_scale.a * night_mask * cloud_city_atten)
        * doppler_tint;

    // 5. Ship Bow & Belly Floodlights (illuminates night continents/oceans cleanly)
    let bow_lit = eval_spotlight(
        P, N_surf, V, day_albedo, ocean_mask,
        earth.bow_spot_pos_inv_range_sq,
        earth.bow_spot_dir_cos_outer,
        earth.bow_spot_power_cos_inner,
    );
    let belly_lit = eval_spotlight(
        P, N_surf, V, day_albedo, ocean_mask,
        earth.belly_spot_pos_inv_range_sq,
        earth.belly_spot_dir_cos_outer,
        earth.belly_spot_power_cos_inner,
    );

    let final_rgb = day_contrib + city_contrib + bow_lit + belly_lit + earth.thermal_and_night_scale.rgb;
    return vec4<f32>(final_rgb, 1.0);
}
