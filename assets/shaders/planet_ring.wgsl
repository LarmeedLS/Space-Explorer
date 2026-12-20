#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_ring_plane,
    quat_rotate,
    project_obs_depth,
    apply_wigner_quat,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::{
    spectral_reflected_sunlight_rgb,
    spectral_planet_thermal_rgb,
}

struct PlanetRingUniformData {
    // XYZ = unit world direction from host planet toward Sol, W = solar illuminance scale
    sun_dir_and_intensity: vec4<f32>,
    // X = r_inner (m), Y = r_outer (m), Z = host planet radius (m), W = opacity multiplier
    radii_and_planet_r: vec4<f32>,
    // XYZ = body-local camera position relative to ring center (`inv_rot * ro`), W = exact f64 `|ro|` (m)
    cam_local_and_dist: vec4<f32>,
    // XYZ = body-local unit vector from camera toward center (`inv_rot * c_unit`), W = 1.0 if camera inside proxy
    center_unit_local_and_inside: vec4<f32>,
    // Inverse host planet rotation quaternion (world -> local equatorial plane y = 0)
    inv_rot_quat: vec4<f32>,
    // XYZ = relative rapidity for per-pixel ray un-aberration, W = relative beta (0 if F5 OFF)
    aber_rapidity_and_beta: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // X = rest temperature (K), Y = canopy visor tint, Z = ring_style (0=Saturn tex, 1=Haumea crystalline ice), W = reserved
    doppler_params: vec4<f32>,
    // XYZ = body-local unit direction toward Sol (`inv_rot * sun_dir`), W = reserved
    sun_dir_local_and_pad: vec4<f32>,
    // XYZ = `r_planet / ellipsoid_radii` (`(1, 1, 1)` for spheres, exact triaxial shadow for Haumea), W = pad
    ellipsoid_inv_scale_and_pad: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> host planet rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective host planet velocity boost for universal retarded depth: xyz = beta, w = gamma
    body_beta_and_gamma: vec4<f32>,
}

struct RingFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> ring: PlanetRingUniformData;
@group(2) @binding(1)
var ring_tex: texture_2d<f32>;
@group(2) @binding(2)
var ring_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
) -> RingFragOut {
    // 1. Per-pixel ray un-aberration + Thomas-Wigner rotation into host planet's equatorial plane
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, ring.aber_rapidity_and_beta.xyz);
    let body_world_dir = apply_wigner_quat(rest_dir, ring.wigner_quat);
    let rd_local = normalize(quat_rotate(ring.inv_rot_quat, body_world_dir));

    let r_inner = ring.radii_and_planet_r.x;
    let r_outer = ring.radii_and_planet_r.y;
    let r_planet = ring.radii_and_planet_r.z;
    let ro_local = ring.cam_local_and_dist.xyz;
    let dist_m = ring.cam_local_and_dist.w;
    let c_unit_local = ring.center_unit_local_and_inside.xyz;

    let hit = intersect_ray_ring_plane(ro_local, rd_local, c_unit_local, dist_m, r_inner, r_outer);
    let hit_valid = hit.x > 0.0;

    // Compute radial UV & mipmap derivatives in uniform control flow BEFORE discarding
    let uv = vec2<f32>(hit.y, 0.5);
    let grad_x = dpdx(uv);
    let grad_y = dpdy(uv);

    if !hit_valid {
        discard;
    }

    var tex_sample = textureSampleGrad(ring_tex, ring_sampler, uv, grad_x, grad_y);
    // Procedural infinite-resolution crystalline water-ice narrow ring (e.g. Haumea's 70 km ring at 2,287 km,
    // Ortiz et al. 2017 Nature: tau ~ 0.50 in the 3:1 spin-orbit resonance, icy blue-white albedo)
    if ring.doppler_params.z > 0.5 {
        let u = clamp(hit.y, 0.0, 1.0);
        // Core 70 km dense band (`u in [0.27, 0.73]`) + soft faint icy dust skirts out to [0.0, 1.0]
        let core = smoothstep(0.14, 0.30, u) * smoothstep(0.86, 0.70, u);
        let skirt = smoothstep(0.0, 0.22, u) * smoothstep(1.0, 0.78, u) * 0.18;
        let micro_ringlets = 0.84 + 0.11 * sin(u * 56.0 + 0.7) + 0.05 * sin(u * 138.0);
        let icy_alpha = clamp((core * 0.62 + skirt) * micro_ringlets, 0.0, 0.90);
        let icy_rgb = mix(vec3<f32>(0.76, 0.82, 0.90), vec3<f32>(0.90, 0.94, 0.99), core * micro_ringlets);
        tex_sample = vec4<f32>(icy_rgb, icy_alpha);
    }
    let alpha = clamp(tex_sample.a * ring.radii_and_planet_r.w, 0.0, 0.96);
    if alpha < 0.01 {
        discard;
    }

    let t_hit = hit.x;
    let sun_scale = ring.sun_dir_and_intensity.w;
    let visor_tint = ring.doppler_params.y;

    // 2. Exact analytical host-planet umbra/penumbra shadow across the rings (supports BOTH spheres
    //    like Saturn and rapidly rotating triaxial ellipsoids like Haumea!)
    let is_far = dist_m >= 50.0 * r_outer;
    let safe_rdy = select(rd_local.y, 1e-6, abs(rd_local.y) < 1e-6);
    let p_local = select(
        ro_local + rd_local * t_hit,
        (rd_local * (c_unit_local.y / safe_rdy) - c_unit_local) * dist_m,
        is_far,
    );
    let sun_local = normalize(ring.sun_dir_local_and_pad.xyz);
    let ell_inv = max(ring.ellipsoid_inv_scale_and_pad.xyz, vec3<f32>(1e-4));
    let p_ell = p_local * ell_inv;
    let s_ell = normalize(sun_local * ell_inv);
    let t_ca = dot(-p_ell, s_ell);
    var shadow = 1.0;
    if t_ca > 0.0 {
        let perp = p_ell + s_ell * t_ca;
        let d_axis = length(perp);
        shadow = mix(0.06, 1.0, smoothstep(r_planet * 0.985, r_planet * 1.015, d_axis));
    }

    // Two-sided ice-particle forward/backscatter lighting (Saturn rings glow brightly both from above & below!)
    let sun_elev = abs(sun_local.y);
    let scatter_lit = (0.58 + 0.42 * smoothstep(0.0, 0.35, sun_elev)) * shadow;

    // 3. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler & 110 K thermal incandescence
    let d_pixel = doppler_from_rest_dir(
        rest_dir,
        ring.flight_dir_and_gamma.xyz,
        ring.aber_rapidity_and_beta.w,
        ring.flight_dir_and_gamma.w,
    );
    let albedo_shifted = spectral_reflected_sunlight_rgb(tex_sample.rgb, d_pixel);
    // Per-pixel ring ice temperature: sunlit ring ice (~105..115 K) vs planet-shadowed ring umbra (~60 K)
    var thermal_pixel = vec3<f32>(0.0);
    if d_pixel * (ring.doppler_params.x * 1.10) > 800.0 {
        let t_ring = mix(ring.doppler_params.x * 0.55, ring.doppler_params.x * 1.05, shadow);
        thermal_pixel = spectral_planet_thermal_rgb(t_ring, d_pixel) * visor_tint;
    }

    let final_rgb = albedo_shifted * (scatter_lit * 1.15 * sun_scale * visor_tint) + thermal_pixel;

    // 4. Read-only Reversed-Z depth test so Saturn's globe cleanly occludes the back half of the rings
    //    while the front half passes over Saturn (and icy moons pass cleanly in front/behind rings!)
    let t_depth_univ = body_rest_t_to_univ_depth(t_hit, body_world_dir, ring.body_beta_and_gamma);
    var out: RingFragOut;
    out.color = vec4<f32>(final_rgb, alpha);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
