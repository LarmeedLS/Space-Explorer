#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
}
#import space_explorer::spectral::spectral_reflected_sunlight_rgb
#import space_explorer::atmosphere_common::{
    PhysicalAtmoParams,
    integrate_physical_atmosphere,
}

struct EarthAtmosphereUniformData {
    // XYZ = true un-aberrated Earth center (floating origin space), W = Earth inner solid radius (m)
    planet_center_and_radius: vec4<f32>,
    // XYZ = unit direction from Earth toward Sol (world space), W = outer atmosphere radius (m, 100 km Kármán line)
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
    // Ship bow spotlight for realistic dark-side volumetric Rayleigh + Mie scatter
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    // Physical SI Bruneton/Hillaire atmosphere profile (Rayleigh + Mie + Ozone)
    rayleigh_beta_and_h: vec4<f32>,
    mie_scatter_and_h: vec4<f32>,
    mie_ext_and_g: vec4<f32>,
    abs_beta_and_center: vec4<f32>,
    abs_width_sun_rad_scale: vec4<f32>,
}

struct AtmoFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> atmo: EarthAtmosphereUniformData;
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
    @builtin(front_facing) is_front: bool,
) -> AtmoFragOut {
    // Shade proxy ONCE per pixel: front faces when outside proxy, back faces when inside proxy
    let expect_front = atmo.aber_rapidity_and_inside.w < 0.5;
    if is_front != expect_front {
        discard;
    }

    let r_earth = atmo.planet_center_and_radius.w;
    let r_atmo = atmo.sun_dir_and_atmo_radius.w;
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

    // 2. Millimeter-exact analytical intersections with outer atmosphere (100 km) and solid Earth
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
    if t_end <= t_start {
        discard;
    }

    // Cancellation-free planet-centered ray anchor for far-field (>= 50 R_atmo)
    let is_far_field = dist_m >= 50.0 * r_atmo;
    let t_ca_u = dot(c_unit, rd);
    let t_ca_m = t_ca_u * dist_m;
    let p_ca = (rd * t_ca_u - c_unit) * dist_m;
    let outside_atmo = h_atmo >= 0.0;

    // 3. Exact physical Bruneton/Hillaire Rayleigh + Mie + Ozone + Multi-Scattering integration
    var params: PhysicalAtmoParams;
    params.r_planet = r_earth;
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
    // - Inside atmosphere or low orbit (< 500 km): full 16 steps for zero-banding landing/sunrise skies
    // - Medium orbit (500 km .. 25,000 km): 10 steps on ground rays, 12 on grazing twilight limb
    // - High orbit (25,000 km .. 300,000 km): 8 steps on ground rays, 10 on limb
    // - Far space (>= 300,000 km, < 1.2° disk): 6 steps
    var num_steps: i32 = 16;
    if outside_atmo {
        if h_cam >= 300000000.0 {
            num_steps = 6;
        } else if h_cam >= 25000000.0 {
            num_steps = select(10, 8, hits_ground);
        } else if h_cam >= 500000.0 {
            num_steps = select(12, 10, hits_ground);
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
        t_start,
        t_end,
        is_far_field,
        p_ca,
        t_ca_m,
        outside_atmo,
        hits_ground,
        intensity,
        num_steps,
        view.world_position.xyz,
        atmo.bow_spot_pos_inv_range_sq,
        atmo.bow_spot_dir_cos_outer,
        atmo.bow_spot_power_cos_inner,
    );

    // 4. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler (fast identity below 450 km/s)
    var color = vec3<f32>(0.0);
    if atmo.flight_dir_and_beta.w <= 1.5e-3 {
        color = (phys.inscatter + phys.spot_inscatter) * visor_tint;
    } else {
        let d_pixel = doppler_from_rest_dir(
            rd,
            atmo.flight_dir_and_beta.xyz,
            atmo.flight_dir_and_beta.w,
            atmo.doppler_gamma_h_atmo.x,
        );
        let scatter_peak = max(phys.inscatter.r, max(phys.inscatter.g, phys.inscatter.b));
        if scatter_peak > 1e-6 {
            color = spectral_reflected_sunlight_rgb(phys.inscatter / scatter_peak, d_pixel) * (scatter_peak * visor_tint);
        }

        // Add ship spotlight volumetric scatter shifted by exact round-trip double-Doppler (D^2)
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

    // 6. Read-only Reversed-Z depth test against ground, clouds, Station Alpha & Luna:
    // - Outside atmosphere: test at entry `t_start` (foreground moons/stations occlude limb cleanly)
    // - Inside atmosphere: test just in front of `t_end` (blends sky over daytime Moon/stars & haze over ground)
    let t_depth_raw = select(t_end * 0.995, t_start, outside_atmo);
    let t_depth = clamp(t_depth_raw, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: AtmoFragOut;
    out.color = vec4<f32>(color, opacity);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
