#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct EarthAtmosphereUniformData {
    // XYZ = Earth world center (floating origin space), W = Earth inner solid radius (m)
    planet_center_and_radius: vec4<f32>,
    // XYZ = unit direction from Earth toward Sol (world space), W = outer atmosphere radius (m)
    sun_dir_and_atmo_radius: vec4<f32>,
    // RGB = relativistic Doppler + visor tint, A = solar intensity scale
    doppler_tint_and_intensity: vec4<f32>,
}

@group(2) @binding(0)
var<uniform> atmo: EarthAtmosphereUniformData;

fn ray_sphere_intersect(ro: vec3<f32>, rd: vec3<f32>, r: f32) -> vec2<f32> {
    let b = dot(ro, rd);
    let c = dot(ro, ro) - r * r;
    let h = b * b - c;
    if h < 0.0 {
        return vec2<f32>(-1.0, -1.0);
    }
    let sh = sqrt(h);
    return vec2<f32>(-b - sh, -b + sh);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> @location(0) vec4<f32> {
    let center = atmo.planet_center_and_radius.xyz;
    let r_earth = atmo.planet_center_and_radius.w;
    let r_atmo = atmo.sun_dir_and_atmo_radius.w;
    let atmo_thickness = max(r_atmo - r_earth, 1.0);
    let sun_dir = normalize(atmo.sun_dir_and_atmo_radius.xyz);
    let doppler_tint = atmo.doppler_tint_and_intensity.rgb;
    let intensity = atmo.doppler_tint_and_intensity.a;

    // Camera ray in planet-centered coordinates (works both from space AND from Earth's surface!)
    let cam_rel = view.world_position.xyz - center;

    // Outside atmosphere: shade ONLY front faces (in front of Earth, occluded by Moon/ship!)
    // Inside atmosphere:  shade ONLY back faces  (full 360 sky dome overhead, occluded by ground!)
    let cam_inside = dot(cam_rel, cam_rel) < r_atmo * r_atmo;
    if cam_inside == is_front {
        discard;
    }

    let rd = normalize(in.world_position.xyz - view.world_position.xyz);

    let hit_atmo = ray_sphere_intersect(cam_rel, rd, r_atmo);
    if hit_atmo.y <= 0.0 {
        discard;
    }

    let t_start = max(hit_atmo.x, 0.0);
    var t_end = hit_atmo.y;

    // If the view ray hits solid Earth, stop integrating at the ground surface
    let hit_earth = ray_sphere_intersect(cam_rel, rd, r_earth * 0.9995);
    let hits_ground = hit_earth.x > 0.0;
    if hits_ground {
        t_end = min(t_end, hit_earth.x);
    }

    let path_len = t_end - t_start;
    if path_len <= 0.0 {
        discard;
    }

    // Normalized step length in units of atmosphere thickness (scale-invariant across 1:1 & interstellar)
    let step_t = path_len / 6.0;
    let step_norm = step_t / atmo_thickness;

    // Rayleigh & Mie scattering wavelengths (blue scatters ~5x more strongly than red!)
    let beta_r = vec3<f32>(0.22, 0.56, 1.35);
    let beta_m = vec3<f32>(0.30, 0.34, 0.42);

    // Phase functions
    let mu = dot(rd, sun_dir);
    let phase_r = 0.75 * (1.0 + mu * mu);
    let g = 0.72;
    let g2 = g * g;
    let phase_m = 0.55 * (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * mu, 0.02), 1.5);

    var accum_r = vec3<f32>(0.0);
    var accum_m = vec3<f32>(0.0);
    var view_opt_r = 0.0;
    var view_opt_m = 0.0;

    for (var i = 0; i < 6; i = i + 1) {
        let t = t_start + (f32(i) + 0.5) * step_t;
        let sample_p = cam_rel + rd * t;
        let sample_r = length(sample_p);
        let h = clamp((sample_r - r_earth) / atmo_thickness, 0.0, 1.0);

        let dens_r = exp(-h * 5.2) * step_norm;
        let dens_m = exp(-h * 13.5) * step_norm;
        view_opt_r += dens_r;
        view_opt_m += dens_m;

        // Solar grazing angle at this altitude sample
        let up = sample_p / max(sample_r, 1.0);
        let sun_dot = dot(up, sun_dir);

        // Smooth shadow cutoff below the horizon (accounts for geometric horizon dip at altitude h)
        let horizon_cos = -sqrt(max(1.0 - (r_earth * r_earth) / max(sample_r * sample_r, r_earth * r_earth), 0.0));
        let sun_vis = smoothstep(horizon_cos - 0.10, horizon_cos + 0.16, sun_dot);

        // Approximate solar airmass through the spherical atmosphere (Chapman-like chapman curve)
        // High airmass near sunset (sun_dot ~ 0) strongly attenuates blue -> golden/crimson terminator!
        let airmass = 1.0 / max(sun_dot + 0.22, 0.075);
        let sun_opt_r = exp(-h * 4.5) * min(airmass * 0.48, 8.5);
        let sun_opt_m = exp(-h * 11.0) * min(airmass * 0.35, 6.0);

        let trans = exp(-(beta_r * (view_opt_r * 0.32 + sun_opt_r) + beta_m * (view_opt_m * 0.18 + sun_opt_m)));
        accum_r += trans * dens_r * sun_vis;
        accum_m += trans * dens_m * sun_vis;
    }

    let scatter_r = accum_r * beta_r * phase_r;
    let scatter_m = accum_m * beta_m * phase_m * 0.45;
    // Tone gently so limb stays rich luminous sky-blue and never clips to harsh white
    var color = (scatter_r + scatter_m) * (1.25 * intensity) * doppler_tint;
    // Soft Reinhard-like highlight rolloff before additive composite
    color = color / (vec3<f32>(1.0) + color * 0.45);

    // Subtle visibility boost when looking out from inside the atmosphere (daytime blue sky on Earth!)
    let cam_alt_frac = clamp((length(cam_rel) - r_earth) / atmo_thickness, 0.0, 1.0);
    let inside_sky_boost = mix(1.55, 1.0, smoothstep(0.0, 0.85, cam_alt_frac));
    color *= inside_sky_boost;

    let alpha = clamp(max(color.r, max(color.g, color.b)), 0.0, 1.0);
    if alpha < 0.001 {
        discard;
    }
    return vec4<f32>(color, alpha);
}
