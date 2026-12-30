#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_with_pole_delta,
    doppler_from_rest_dir,
    intersect_ray_planet_exact_ex,
    quat_rotate,
    sphere_uv_and_grads,
    apply_retarded_spin_twist,
    eval_ship_spotlight_geom,
    eval_single_engine_tube_light,
    EngineTubeSample,
    finish_regolith_spotlight_lit,
    finish_engine_regolith_lit,
    eval_celestial_eclipse_rgb,
    project_obs_depth,
    apply_wigner_quat,
    apply_wigner_quat_vec,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::{
    spectral_reflected_sunlight_rgb,
    spectral_planet_thermal_rgb,
    eval_local_planet_temperature,
}

struct PlanetRaytraceUniformData {
    // XYZ = unit world-space direction from planet toward Sol, W = solar illuminance scale
    sun_dir_and_intensity: vec4<f32>,
    // RGB = rest-frame material tint, A = perceptual roughness (0.45..0.95)
    base_color_and_roughness: vec4<f32>,
    // X = reference radius r_ref = max(rx, ry, rz) (m), YZW = inv_scale = (r_ref/rx, r_ref/ry, r_ref/rz)
    radii_ref_and_inv_scale: vec4<f32>,
    // XYZ = scaled body-local camera offset o_s = (inv_rot * ro) * inv_scale (m), W = exact f64 h_s = |o_s| - r_ref
    cam_local_scaled_and_h: vec4<f32>,
    // XYZ = exact f64 unit vector -o_s / |o_s|, W = exact f64 |o_s| (m)
    center_unit_scaled_and_dist: vec4<f32>,
    // Inverse planet axial rotation quaternion (world -> local)
    inv_rot_quat: vec4<f32>,
    // Forward planet axial rotation quaternion (local -> world)
    rot_quat: vec4<f32>,
    // XYZ = relative rapidity for per-pixel ray un-aberration (0 when landed / F4 OFF),
    // W = 1.0 when camera is inside proxy sphere (shade back faces), 0.0 when outside
    aber_rapidity_and_inside: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative beta (0.0 when landed / F5 OFF)
    flight_dir_and_beta: vec4<f32>,
    // X = relative gamma (>= 1.0), Y = rest temperature (K), Z = canopy visor tint, W = starlight ambient floor
    doppler_params: vec4<f32>,
    // Optional analytical ring shadow on host planet (e.g. Saturn): X = r_inner (0 = none), Y = r_outer, Z = strength
    ring_shadow_params: vec4<f32>,
    // Ship bow spotlights (combined) for night-side exploration & landing
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    // Ship ventral belly landing floodlight for night-side touchdown
    belly_spot_pos_inv_range_sq: vec4<f32>,
    belly_spot_dir_cos_outer: vec4<f32>,
    belly_spot_power_cos_inner: vec4<f32>,
    // Primary & secondary analytical celestial eclipse occluders (e.g. Terra Blood Moon on Luna, Io on Jupiter)
    eclipse_occ0_rel_and_r: vec4<f32>,
    eclipse_occ0_params: vec4<f32>,
    eclipse_occ1_rel_and_r: vec4<f32>,
    eclipse_occ1_params: vec4<f32>,
    // Per-pixel surface thermal profile: x = t_night_k, y = t_subsolar_k, z = afternoon lag (rad), w = style
    thermal_profile: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> planet rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective body boost for universal retarded depth: xyz = beta_body, w = gamma_body
    body_beta_and_gamma: vec4<f32>,
    // Per-object GR frequency shift: x = g_emit * g_obs (<= 0 defaults to 1.0)
    rel_gr_params: vec4<f32>,
    // Cancellation-free high-gamma center offset from nearest boost pole: xyz = c_pre - pole, w = +-1 (0 = off)
    center_delta_and_pole: vec4<f32>,
    // Ship main-engine twin line-segment firelights
    engine_light_pos_inv_range_sq: vec4<f32>,
    engine_light_axis_and_len: vec4<f32>,
    engine_light_right_and_sep: vec4<f32>,
    engine_light_power_and_pad: vec4<f32>,
}

struct PlanetFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> planet: PlanetRaytraceUniformData;
@group(2) @binding(1)
var albedo_tex: texture_2d<f32>;
@group(2) @binding(2)
var albedo_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
) -> PlanetFragOut {
    // 1. Per-pixel camera ray un-aberration + exact Thomas-Wigner rotation into the body's proper rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let pole_sign = planet.center_delta_and_pole.w;
    let use_pole_delta = abs(pole_sign) > 0.5;
    let unab = unaberrate_ray_with_pole_delta(obs_dir, planet.aber_rapidity_and_inside.xyz, pole_sign);
    let rest_dir = unab.dir;
    let body_world_dir = apply_wigner_quat(rest_dir, planet.wigner_quat);
    let delta_world = apply_wigner_quat_vec(unab.delta_pole - planet.center_delta_and_pole.xyz, planet.wigner_quat);

    // Transform rest ray into body-local scaled sphere space (handles spheres AND triaxial ellipsoids)
    let rd_local = normalize(quat_rotate(planet.inv_rot_quat, body_world_dir));
    let r_ref = planet.radii_ref_and_inv_scale.x;
    let inv_scale = planet.radii_ref_and_inv_scale.yzw;
    let d_s_raw = rd_local * inv_scale;
    let d_s_len = max(length(d_s_raw), 1e-6);
    let d_s = d_s_raw / d_s_len;

    let o_s = planet.cam_local_scaled_and_h.xyz;
    let h_s = planet.cam_local_scaled_and_h.w;
    let c_s_unit = planet.center_unit_scaled_and_dist.xyz;
    let o_s_len = planet.center_unit_scaled_and_dist.w;

    // Exact cancellation-free perpendicular offset in scaled body space (valid for spheres & ellipsoids)
    let dv_s = quat_rotate(planet.inv_rot_quat, delta_world) * inv_scale;
    let dv_perp = dv_s - c_s_unit * dot(dv_s, c_s_unit);
    let cos_s = dot(c_s_unit, d_s);
    let perp_u_s = (dv_perp * cos_s) / d_s_len - c_s_unit * (dot(dv_perp, dv_perp) / (d_s_len * d_s_len));

    // 2. Millimeter-exact analytical sphere / triaxial-ellipsoid intersection
    let hit = intersect_ray_planet_exact_ex(
        o_s,
        d_s,
        r_ref,
        h_s,
        c_s_unit,
        o_s_len,
        perp_u_s,
        use_pole_delta,
    );
    let hit_valid = (hit.t_range.y > 0.0) && (hit.t_range.x >= 0.0);

    // Compute equirectangular UV & seam-free mipmap gradients in 100% uniform control flow BEFORE discard
    // Includes exact Terrell-Penrose differential retarded-time spin lag `d_phi = -(omega/c) * (t_hit - t_ref)`
    let t_hit_est = max(hit.t_range.x, 0.0) / d_s_len;
    let t_ref_est = max(h_s, 0.0) / d_s_len;
    let u_hit = hit.normal_near;
    let u_hit_ret = apply_retarded_spin_twist(u_hit, planet.ring_shadow_params.w, t_hit_est - t_ref_est);
    let uvg = sphere_uv_and_grads(u_hit_ret);
    let uv = uvg.uv;
    let grad_x = uvg.grad_x;
    let grad_y = uvg.grad_y;

    if !hit_valid {
        discard;
    }

    let t_hit = hit.t_range.x / d_s_len;
    let P = view.world_position.xyz + body_world_dir * t_hit;
    let V = -body_world_dir;

    // Exact geometric surface normal (accounts for true triaxial ellipsoid slope on Haumea/Methone/Proteus)
    let n_local_geom = normalize(u_hit * inv_scale);
    let N_world = normalize(quat_rotate(planet.rot_quat, n_local_geom));

    let sun_dir = normalize(planet.sun_dir_and_intensity.xyz);
    let sun_scale = planet.sun_dir_and_intensity.w;
    let roughness = planet.base_color_and_roughness.a;
    let visor_tint = planet.doppler_params.z;

    // Sample planetary surface map with explicit seam-free mipmap gradients (compatible with 2K-16K streaming)
    let tex_rgb = textureSampleGrad(albedo_tex, albedo_sampler, uv, grad_x, grad_y).rgb;
    let albedo = tex_rgb * planet.base_color_and_roughness.rgb;

    // 3. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler (SR * GR `g_emit * g_obs`) & thermal IR glow
    let d_sr = doppler_from_rest_dir(
        rest_dir,
        planet.flight_dir_and_beta.xyz,
        planet.flight_dir_and_beta.w,
        planet.doppler_params.x,
    );
    let g_grav = select(1.0, max(planet.rel_gr_params.x, 1e-4), planet.rel_gr_params.x > 0.0);
    let d_pixel = d_sr * g_grav;
    let albedo_shifted = spectral_reflected_sunlight_rgb(albedo, d_pixel);
    let albedo_luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));

    // 4. Observer-independent solar illumination (Lorentz-invariant day/night terminator)
    let ndotl_raw = dot(N_world, sun_dir);
    let ndotv = clamp(dot(N_world, V), 0.0, 1.0);
    // Soft Oren-Nayar-inspired regolith/cloud terminator wrap for smooth planetary limb shading
    let terminator_wrap = smoothstep(-0.06, 0.10, ndotl_raw);
    let diffuse_core = max(ndotl_raw, 0.0);
    // Subtle Lommel-Seeliger / Oren-Nayar limb brightening on dusty matte moons (roughness ~ 0.9)
    let lommel = mix(diffuse_core, pow(diffuse_core, 0.85), clamp((roughness - 0.55) * 1.4, 0.0, 0.5));
    var diffuse_lit = terminator_wrap * lommel;

    // Optional analytical planetary ring shadow (e.g. Saturn's rings casting shadow onto Saturn's clouds)
    let p_local = u_hit * (r_ref / max(inv_scale, vec3<f32>(1e-4)));
    let r_ring_in = planet.ring_shadow_params.x;
    if r_ring_in > 0.0 && ndotl_raw > -0.02 {
        let r_ring_out = planet.ring_shadow_params.y;
        let sun_local = normalize(quat_rotate(planet.inv_rot_quat, sun_dir));
        if abs(sun_local.y) > 1e-4 {
            let t_ring = -p_local.y / sun_local.y;
            if t_ring > 0.0 {
                let r_hit = length(p_local.xz + sun_local.xz * t_ring);
                if r_hit >= r_ring_in && r_hit <= r_ring_out {
                    let ru = (r_hit - r_ring_in) / max(r_ring_out - r_ring_in, 1.0);
                    // Cassini division gap applies to broad gas-giant disks (Saturn); narrow rings (Haumea) cast a single crisp band
                    let is_broad = (r_ring_out - r_ring_in) > 0.25 * r_ring_in;
                    let cassini_gap = select(0.0, exp(-pow((ru - 0.55) / 0.045, 2.0)), is_broad);
                    let edge_soft = smoothstep(0.0, 0.06, ru) * smoothstep(1.0, 0.94, ru);
                    let ring_opacity = (0.72 * edge_soft) * (1.0 - 0.80 * cassini_gap);
                    diffuse_lit *= (1.0 - ring_opacity * planet.ring_shadow_params.z);
                }
            }
        }
    }

    // Real analytical celestial-to-celestial eclipse shadows (Blood Moon on Luna, Galilean shadows on Jupiter, etc.)
    var eclipse_rgb = vec3<f32>(1.0);
    if terminator_wrap > 0.0 {
        let p_rel_body = quat_rotate(planet.rot_quat, p_local);
        eclipse_rgb = eval_celestial_eclipse_rgb(p_rel_body, sun_dir, planet.eclipse_occ0_rel_and_r, planet.eclipse_occ0_params)
            * eval_celestial_eclipse_rgb(p_rel_body, sun_dir, planet.eclipse_occ1_rel_and_r, planet.eclipse_occ1_params);
    }

    // Per-pixel physical thermal emission (diurnal Stefan-Boltzmann, gas-giant belts/zones, volcanic Io calderas,
    // dense greenhouses) — gated so rest-frame overhead is 0 ms except Io's scorching dark volcanic paterae.
    var thermal_pixel = vec3<f32>(0.0);
    let is_volcanic = planet.thermal_profile.w > 1.5 && planet.thermal_profile.w < 2.5;
    let t_max_est = select(planet.thermal_profile.y * 1.12, 1400.0, is_volcanic);
    if d_pixel * t_max_est > 800.0 {
        let sun_local = normalize(quat_rotate(planet.inv_rot_quat, sun_dir));
        let eclipse_lum = dot(eclipse_rgb, vec3<f32>(0.299, 0.587, 0.114));
        let shadow_vis = 0.65 + 0.35 * eclipse_lum;
        let t_local = eval_local_planet_temperature(
            n_local_geom,
            sun_local,
            albedo_luma,
            planet.thermal_profile,
            shadow_vis,
        );
        let thermal_emissivity = 0.92 + 0.16 * clamp(albedo_luma, 0.0, 1.0);
        thermal_pixel = spectral_planet_thermal_rgb(t_local, d_pixel)
            * (visor_tint * thermal_emissivity);
    }

    // Subtle specular sheen for icy worlds (Europa, Enceladus) & smooth gas giants
    // Only evaluate specular power & Doppler tint on lit hemisphere when specular energy is non-negligible
    var spec_lit = vec3<f32>(0.0);
    if terminator_wrap > 0.0 {
        let H = normalize(sun_dir + V);
        let ndoth = max(dot(N_world, H), 0.0);
        let spec_pow = mix(42.0, 6.0, roughness);
        let spec_weight = mix(0.18, 0.012, roughness);
        let spec_scalar = pow(ndoth, spec_pow) * spec_weight * terminator_wrap * sun_scale * visor_tint;
        if spec_scalar > 1e-4 {
            let white_doppler = spectral_reflected_sunlight_rgb(vec3<f32>(1.0), d_pixel);
            spec_lit = white_doppler * eclipse_rgb * spec_scalar;
        }
    }

    // Subtle cosmic starlight ambient floor so unlit night hemispheres stay dimly legible
    let ambient_floor = planet.doppler_params.w;
    let ambient = albedo_shifted * vec3<f32>(ambient_floor * 0.85, ambient_floor * 0.95, ambient_floor * 1.25) * visor_tint;
    let day_contrib = albedo_shifted * eclipse_rgb * (diffuse_lit * 1.12 * sun_scale * visor_tint) + spec_lit + ambient;

    // 5. Ship bow, ventral belly, and main-engine lights with exact round-trip double-Doppler (D^2)
    var bow_lit = vec3<f32>(0.0);
    var belly_lit = vec3<f32>(0.0);
    var engine_lit = vec3<f32>(0.0);
    let has_bow = dot(planet.bow_spot_power_cos_inner.rgb, planet.bow_spot_power_cos_inner.rgb) > 1e-8;
    let has_belly = dot(planet.belly_spot_power_cos_inner.rgb, planet.belly_spot_power_cos_inner.rgb) > 1e-8;
    let has_engine = dot(planet.engine_light_power_and_pad.rgb, planet.engine_light_power_and_pad.rgb) > 1e-8;
    if has_bow || has_belly || has_engine {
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
                P, N_world,
                planet.bow_spot_pos_inv_range_sq,
                planet.bow_spot_dir_cos_outer,
                planet.bow_spot_power_cos_inner,
                2400.0,
            );
        }
        if has_belly {
            belly_geom = eval_ship_spotlight_geom(
                P, N_world,
                planet.belly_spot_pos_inv_range_sq,
                planet.belly_spot_dir_cos_outer,
                planet.belly_spot_power_cos_inner,
                2400.0,
            );
        }
        if has_engine {
            let eng_mid = planet.engine_light_pos_inv_range_sq.xyz;
            let eng_inv_r2 = planet.engine_light_pos_inv_range_sq.w;
            let eng_dir = planet.engine_light_axis_and_len.xyz;
            let eng_len = planet.engine_light_axis_and_len.w;
            let eng_off = planet.engine_light_right_and_sep.xyz * planet.engine_light_right_and_sep.w;
            let eng_pow = planet.engine_light_power_and_pad.rgb;
            let eng_spec_pow = mix(96.0, 16.0, roughness);
            eng_l = eval_single_engine_tube_light(P, N_world, V, eng_mid - eng_off, eng_dir, eng_len, eng_inv_r2, eng_pow, 2400.0, eng_spec_pow);
            eng_r = eval_single_engine_tube_light(P, N_world, V, eng_mid + eng_off, eng_dir, eng_len, eng_inv_r2, eng_pow, 2400.0, eng_spec_pow);
        }
        let bow_active = bow_geom.w > 0.0 && max(bow_geom.r, max(bow_geom.g, bow_geom.b)) > 1e-6;
        let belly_active = belly_geom.w > 0.0 && max(belly_geom.r, max(belly_geom.g, belly_geom.b)) > 1e-6;
        let eng_l_active = eng_l.geom.w > 0.0 && max(eng_l.geom.r, max(eng_l.geom.g, eng_l.geom.b)) > 1e-6;
        let eng_r_active = eng_r.geom.w > 0.0 && max(eng_r.geom.r, max(eng_r.geom.g, eng_r.geom.b)) > 1e-6;
        if bow_active || belly_active || eng_l_active || eng_r_active {
            let d_spot = d_pixel * d_pixel;
            let spot_albedo = spectral_reflected_sunlight_rgb(albedo, d_spot);
            if bow_active {
                bow_lit = finish_regolith_spotlight_lit(
                    P, N_world, V, spot_albedo, roughness,
                    planet.bow_spot_pos_inv_range_sq.xyz,
                    bow_geom,
                );
            }
            if belly_active {
                belly_lit = finish_regolith_spotlight_lit(
                    P, N_world, V, spot_albedo, roughness,
                    planet.belly_spot_pos_inv_range_sq.xyz,
                    belly_geom,
                );
            }
            if eng_l_active {
                engine_lit += finish_engine_regolith_lit(spot_albedo, roughness, eng_l);
            }
            if eng_r_active {
                engine_lit += finish_engine_regolith_lit(spot_albedo, roughness, eng_r);
            }
        }
    }

    let final_rgb = day_contrib + bow_lit + belly_lit + engine_lit + thermal_pixel;

    // 6. Write exact Reversed-Z depth along the observed camera ray (retarded universal light-travel depth)
    let t_depth_univ = body_rest_t_to_univ_depth(t_hit, body_world_dir, planet.body_beta_and_gamma);
    var out: PlanetFragOut;
    out.color = vec4<f32>(final_rgb, 1.0);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
