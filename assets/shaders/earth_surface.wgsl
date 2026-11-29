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

fn perturb_normal(N: vec3<f32>, pos: vec3<f32>, uv: vec2<f32>, map_xy: vec2<f32>) -> vec3<f32> {
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    // Avoid 1px UV seam artifacts across the 180-degree date line
    if abs(duv1.x) > 0.25 || abs(duv2.x) > 0.25 {
        return N;
    }
    let n_xy = map_xy * 2.0 - 1.0;
    let n_z = sqrt(max(0.0, 1.0 - dot(n_xy, n_xy)));
    let dp1 = dpdx(pos);
    let dp2 = dpdy(pos);
    let dp2perp = cross(dp2, N);
    let dp1perp = cross(N, dp1);
    let T = dp2perp * duv1.x + dp1perp * duv2.x;
    let B = dp2perp * duv1.y + dp1perp * duv2.y;
    let max_len = max(dot(T, T), dot(B, B));
    if max_len < 1e-18 {
        return N;
    }
    let invmax = inverseSqrt(max_len);
    return normalize(T * (n_xy.x * invmax) + B * (n_xy.y * invmax) + N * n_z);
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
    let N_surf = perturb_normal(N_geom, P, in.uv, normal_xy);

    // Cloud density directly overhead & slightly parallax-shifted opposite Sol for 3D cloud shadows
    let cloud_uv = vec2<f32>(fract(in.uv.x + cloud_offset), in.uv.y);
    let cloud_here = textureSample(clouds_tex, clouds_sampler, cloud_uv).r;
    // Slight UV shadow shift proportional to sun grazing angle
    let shadow_uv = vec2<f32>(fract(cloud_uv.x - 0.0012), clamp(cloud_uv.y + 0.0004, 0.001, 0.999));
    let cloud_shadow_density = textureSample(clouds_tex, clouds_sampler, shadow_uv).r;

    // 1. Solar Day Illumination & Twilight Terminator
    let ndotl_geom = dot(N_geom, sun_dir);
    let ndotl_relief = max(dot(N_surf, sun_dir), 0.0);
    let terminator_smooth = smoothstep(-0.10, 0.16, ndotl_geom);
    let diffuse_lit = terminator_smooth * mix(max(ndotl_geom, 0.0), ndotl_relief, 0.85);

    // Cloud shadow dims sunlight hitting oceans & continents beneath thick cloud banks
    let cloud_shadow = mix(1.0, 0.38, cloud_shadow_density * smoothstep(-0.02, 0.25, ndotl_geom));

    // Rayleigh-filtered warm sunset/sunrise tint right along the solar terminator
    let twilight = exp(-pow((ndotl_geom - 0.02) / 0.14, 2.0));
    let sunlight_col = mix(vec3<f32>(1.0, 0.98, 0.95), vec3<f32>(1.0, 0.52, 0.24), twilight * 0.65)
        * doppler_tint * sun_scale;

    // 2. Physical Ocean Sun-Glint Specular Reflection (only on water, attenuated under clouds)
    let H = normalize(sun_dir + V);
    let ndoth = max(dot(N_surf, H), 0.0);
    let glint_core = pow(ndoth, 72.0) * 0.90;
    let glint_sheen = pow(ndoth, 14.0) * 0.14;
    let ocean_spec = (glint_core + glint_sheen) * ocean_mask * cloud_shadow * smoothstep(0.0, 0.18, ndotl_geom);

    // 3. Subtle Aerial Perspective Rayleigh Blue Haze across the sunlit disk
    let ndotv = clamp(dot(N_geom, V), 0.0, 1.0);
    let limb_haze = pow(1.0 - ndotv, 2.8) * smoothstep(-0.08, 0.35, ndotl_geom);
    let aerial_blue = vec3<f32>(0.16, 0.42, 0.95) * doppler_tint * sun_scale * (limb_haze * 0.42);

    // Tiny isotropic starlight ambient so unlit oceans aren't harsh digital zero
    let ambient = day_albedo * vec3<f32>(0.0025, 0.0032, 0.0048) * doppler_tint;
    let day_contrib = sunlight_col * (day_albedo * diffuse_lit * cloud_shadow * 1.15 + vec3<f32>(ocean_spec))
        + aerial_blue + ambient;

    // 4. Night-Side City Lights (smoothly revealed past sunset, softly diffused by clouds)
    let night_mask = smoothstep(0.06, -0.18, ndotl_geom);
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
