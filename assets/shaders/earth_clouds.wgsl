#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct EarthCloudsUniformData {
    // XYZ = unit direction from Earth toward Sol (world space), W = solar illuminance scale
    sun_dir_and_intensity: vec4<f32>,
    // RGB = relativistic Doppler + beaming tint, A = cloud longitude UV drift offset
    doppler_tint_and_cloud_offset: vec4<f32>,
    // RGB = relativistic thermal emission, A = night city under-glow scale
    thermal_and_night_scale: vec4<f32>,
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
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let N = normalize(in.world_normal);
    let sun_dir = normalize(clouds.sun_dir_and_intensity.xyz);
    let sun_scale = clouds.sun_dir_and_intensity.w;
    let doppler_tint = clouds.doppler_tint_and_cloud_offset.rgb;
    let cloud_offset = clouds.doppler_tint_and_cloud_offset.a;

    // clouds_sampler uses Repeat on U, so skip fract() to avoid 1px mip discontinuity across U=0/1
    let cloud_uv = vec2<f32>(in.uv.x + cloud_offset, in.uv.y);
    let density = textureSample(clouds_tex, clouds_sampler, cloud_uv).r;
    if density < 0.015 {
        discard;
    }

    // Smooth solar terminator across cloud tops with soft sunset/sunrise warmth
    let ndotl = dot(N, sun_dir);
    let day_lit = smoothstep(-0.14, 0.22, ndotl) * (0.20 + 0.80 * max(ndotl, 0.0));
    let twilight = exp(-pow((ndotl + 0.01) / 0.14, 2.0));
    let cloud_sun_col = mix(vec3<f32>(1.0, 0.99, 0.98), vec3<f32>(1.0, 0.46, 0.20), twilight * 0.72);

    let day_rgb = cloud_sun_col * (day_lit * sun_scale * 1.12) * doppler_tint;

    // Subtle night-side city light diffusion glowing softly through clouds directly above megacities
    let night_mask = smoothstep(0.05, -0.18, ndotl);
    let city_under = textureSample(night_tex, night_sampler, in.uv).rgb;
    let city_glow = city_under * vec3<f32>(1.0, 0.70, 0.35)
        * (0.28 * clouds.thermal_and_night_scale.a * night_mask) * doppler_tint;

    // Night clouds remain softly translucent dark silhouettes so bright cities shine through
    let night_alpha_scale = mix(0.45, 0.92, smoothstep(-0.20, 0.15, ndotl));
    let alpha = clamp(pow(density, 0.82) * night_alpha_scale, 0.0, 0.94);

    let final_rgb = day_rgb + city_glow + clouds.thermal_and_night_scale.rgb;
    return vec4<f32>(final_rgb, alpha);
}
