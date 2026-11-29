#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct AtmosphereUniformData {
    // RGB = linear atmospheric scatter tint (Doppler-shifted & visor-tinted), A = peak limb opacity
    color_and_alpha: vec4<f32>,
    // XYZ = unit direction FROM planet TOWARDS Sol, W = twilight sunset scatter intensity (0..1)
    sun_dir_and_twilight: vec4<f32>,
}

@group(2) @binding(0)
var<uniform> atmo: AtmosphereUniformData;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let N = normalize(in.world_normal);
    let V = normalize(view.world_position.xyz - in.world_position.xyz);
    let sun_dir = normalize(atmo.sun_dir_and_twilight.xyz);

    // Fresnel atmospheric limb glow: thin & transparent straight down, vivid thin halo at grazing horizon
    let ndotv = clamp(dot(N, V), 0.0, 1.0);
    let rim = pow(1.0 - ndotv, 2.5);
    let density = mix(0.14, 1.0, rim);

    // Solar day / twilight / night terminator (strictly sun-lit — immune to ship bow SpotLight glare!)
    let ndotl = dot(N, sun_dir);
    let day_factor = smoothstep(-0.18, 0.45, ndotl);
    let twilight_band = exp(-pow((ndotl + 0.02) / 0.16, 2.0)) * atmo.sun_dir_and_twilight.w;

    let base_col = atmo.color_and_alpha.rgb;
    let sunset_col = vec3<f32>(1.0, 0.42, 0.14);
    let scatter_col = base_col * day_factor + sunset_col * twilight_band * (0.40 + 0.60 * rim);

    let alpha = clamp(
        atmo.color_and_alpha.a * density * max(day_factor, twilight_band * 0.65),
        0.0,
        0.85,
    );
    return vec4<f32>(scatter_col, alpha);
}
