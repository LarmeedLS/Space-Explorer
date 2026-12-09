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

// Phase 1 spotlight test: pure cheap range/normal/cone check (avoids spectral_reflected_sunlight_rgb outside cone!).
fn eval_spotlight_geom(
    P: vec3<f32>,
    N: vec3<f32>,
    pos_inv_range_sq: vec4<f32>,
    dir_cos_outer: vec4<f32>,
    power_cos_inner: vec4<f32>,
) -> vec4<f32> {
    let to_light = pos_inv_range_sq.xyz - P;
    let dist_sq = dot(to_light, to_light);
    if dist_sq < 1e-4 {
        return vec4<f32>(0.0);
    }
    let factor = dist_sq * pos_inv_range_sq.w;
    if factor >= 1.0 {
        return vec4<f32>(0.0);
    }
    let L = to_light * inverseSqrt(dist_sq);
    let ndotl = max(dot(N, L), 0.0);
    if ndotl <= 0.0 {
        return vec4<f32>(0.0);
    }
    let cd = dot(-dir_cos_outer.xyz, L);
    let cos_outer = dir_cos_outer.w;
    if cd <= cos_outer {
        return vec4<f32>(0.0);
    }
    let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
    let range_atten = (smooth_f * smooth_f) / max(dist_sq, 0.0001);
    let cos_inner = power_cos_inner.w;
    let cone_t = clamp((cd - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
    let spot_atten = cone_t * cone_t;
    // Calibrated to Bevy PBR EV100 exposure (~1/(1000*pi)) with Lommel-Seeliger regolith scatter
    let irradiance = (power_cos_inner.rgb * (range_atten * spot_atten)) / 2400.0;
    return vec4<f32>(irradiance, ndotl);
}

fn finish_spotlight_lit(
    P: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    light_pos: vec3<f32>,
    geom: vec4<f32>,
) -> vec3<f32> {
    let irradiance = geom.rgb;
    let ndotl = geom.w;
    let ndotl_regolith = mix(ndotl, pow(ndotl, 0.72), clamp((roughness - 0.50) * 1.5, 0.0, 0.65));
    let L = normalize(light_pos - P);
    let H = normalize(L + V);
    let spec_pow = mix(48.0, 8.0, roughness);
    let spec_strength = mix(0.22, 0.02, roughness);
    let spec = pow(max(dot(N, H), 0.0), spec_pow) * spec_strength;
    return irradiance * (albedo * ndotl_regolith + vec3<f32>(spec) * ndotl);
}

@fragment
fn fragment(
    in: VertexOutput,
) -> PlanetFragOut {
    // 1. Per-pixel camera ray un-aberration into the body's rest frame (100% uniform control flow)
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, planet.aber_rapidity_and_inside.xyz);

    // Transform rest ray into body-local scaled sphere space (handles spheres AND triaxial ellipsoids!)
    let rd_local = normalize(quat_rotate(planet.inv_rot_quat, rest_dir));
    let r_ref = planet.radii_ref_and_inv_scale.x;
    let inv_scale = planet.radii_ref_and_inv_scale.yzw;
    let d_s_raw = rd_local * inv_scale;
    let d_s_len = max(length(d_s_raw), 1e-6);
    let d_s = d_s_raw / d_s_len;

    let o_s = planet.cam_local_scaled_and_h.xyz;
    let h_s = planet.cam_local_scaled_and_h.w;
    let c_s_unit = planet.center_unit_scaled_and_dist.xyz;
    let o_s_len = planet.center_unit_scaled_and_dist.w;

    // 2. Millimeter-exact analytical sphere / triaxial-ellipsoid intersection
    let hit = intersect_ray_planet_exact(o_s, d_s, r_ref, h_s, c_s_unit, o_s_len);
    let hit_valid = (hit.t_range.y > 0.0) && (hit.t_range.x >= 0.0);

    // Compute equirectangular UV & seam-free mipmap gradients in 100% uniform control flow BEFORE discard
    // Includes exact Terrell-Penrose differential retarded-time spin lag `d_phi = -(omega/c) * (t_hit - t_ref)`
    let t_hit_est = max(hit.t_range.x, 0.0) / d_s_len;
    let t_ref_est = max(h_s, 0.0) / d_s_len;
    let u_hit = hit.normal_near;
    let u_hit_ret = apply_retarded_spin_twist(u_hit, planet.ring_shadow_params.w, t_hit_est - t_ref_est);
    let uv = sphere_dir_to_uv(u_hit_ret);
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

    let t_hit = hit.t_range.x / d_s_len;
    let P = view.world_position.xyz + rest_dir * t_hit;
    let V = -rest_dir;

    // Exact geometric surface normal (accounts for true triaxial ellipsoid slope on Haumea/Methone/Proteus!)
    let n_local_geom = normalize(u_hit * inv_scale);
    let N_world = normalize(quat_rotate(planet.rot_quat, n_local_geom));

    let sun_dir = normalize(planet.sun_dir_and_intensity.xyz);
    let sun_scale = planet.sun_dir_and_intensity.w;
    let roughness = planet.base_color_and_roughness.a;
    let visor_tint = planet.doppler_params.z;

    // Sample planetary surface map with explicit seam-free mipmap gradients (compatible with 2K-16K streaming!)
    let tex_rgb = textureSampleGrad(albedo_tex, albedo_sampler, uv, grad_x, grad_y).rgb;
    let albedo = tex_rgb * planet.base_color_and_roughness.rgb;

    // 3. Per-pixel 16-band CIE 1931 wavelength-shifted spectral Doppler & thermal IR incandescence
    let d_pixel = doppler_from_rest_dir(
        rest_dir,
        planet.flight_dir_and_beta.xyz,
        planet.flight_dir_and_beta.w,
        planet.doppler_params.x,
    );
    let albedo_shifted = spectral_reflected_sunlight_rgb(albedo, d_pixel);
    // Subtle physical IR emissivity variation across dark maria vs bright highlands (+/-8%)
    let albedo_luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let thermal_emissivity = 0.92 + 0.16 * clamp(albedo_luma, 0.0, 1.0);
    let thermal_pixel = spectral_planet_thermal_rgb(planet.doppler_params.y, d_pixel)
        * (visor_tint * thermal_emissivity);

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
    let r_ring_in = planet.ring_shadow_params.x;
    if r_ring_in > 0.0 && ndotl_raw > -0.02 {
        let r_ring_out = planet.ring_shadow_params.y;
        let p_local = u_hit * (r_ref / max(inv_scale, vec3<f32>(1e-4)));
        let sun_local = normalize(quat_rotate(planet.inv_rot_quat, sun_dir));
        if abs(sun_local.y) > 1e-4 {
            let t_ring = -p_local.y / sun_local.y;
            if t_ring > 0.0 {
                let r_hit = length(p_local.xz + sun_local.xz * t_ring);
                if r_hit >= r_ring_in && r_hit <= r_ring_out {
                    let ru = (r_hit - r_ring_in) / max(r_ring_out - r_ring_in, 1.0);
                    // Cassini division gap around ru ~ 0.55 lets a bright sunlit band shine through!
                    let cassini_gap = exp(-pow((ru - 0.55) / 0.045, 2.0));
                    let edge_soft = smoothstep(0.0, 0.06, ru) * smoothstep(1.0, 0.94, ru);
                    let ring_opacity = (0.72 * edge_soft) * (1.0 - 0.80 * cassini_gap);
                    diffuse_lit *= (1.0 - ring_opacity * planet.ring_shadow_params.z);
                }
            }
        }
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
            spec_lit = white_doppler * spec_scalar;
        }
    }

    // Subtle cosmic starlight ambient floor so unlit night hemispheres stay dimly legible
    let ambient_floor = planet.doppler_params.w;
    let ambient = albedo_shifted * vec3<f32>(ambient_floor * 0.85, ambient_floor * 0.95, ambient_floor * 1.25) * visor_tint;
    let day_contrib = albedo_shifted * (diffuse_lit * 1.12 * sun_scale * visor_tint) + spec_lit + ambient;

    // 5. Ship bow & ventral belly spotlights with exact Special Relativity round-trip double-Doppler (D^2):
    //    Check range/cone geometry FIRST so spectral_reflected_sunlight_rgb only runs inside the beam!
    var bow_lit = vec3<f32>(0.0);
    var belly_lit = vec3<f32>(0.0);
    let has_bow = dot(planet.bow_spot_power_cos_inner.rgb, planet.bow_spot_power_cos_inner.rgb) > 1e-8;
    let has_belly = dot(planet.belly_spot_power_cos_inner.rgb, planet.belly_spot_power_cos_inner.rgb) > 1e-8;
    if has_bow || has_belly {
        var bow_geom = vec4<f32>(0.0);
        var belly_geom = vec4<f32>(0.0);
        if has_bow {
            bow_geom = eval_spotlight_geom(
                P, N_world,
                planet.bow_spot_pos_inv_range_sq,
                planet.bow_spot_dir_cos_outer,
                planet.bow_spot_power_cos_inner,
            );
        }
        if has_belly {
            belly_geom = eval_spotlight_geom(
                P, N_world,
                planet.belly_spot_pos_inv_range_sq,
                planet.belly_spot_dir_cos_outer,
                planet.belly_spot_power_cos_inner,
            );
        }
        let bow_active = bow_geom.w > 0.0 && max(bow_geom.r, max(bow_geom.g, bow_geom.b)) > 1e-6;
        let belly_active = belly_geom.w > 0.0 && max(belly_geom.r, max(belly_geom.g, belly_geom.b)) > 1e-6;
        if bow_active || belly_active {
            let d_spot = d_pixel * d_pixel;
            let spot_albedo = spectral_reflected_sunlight_rgb(albedo, d_spot);
            if bow_active {
                bow_lit = finish_spotlight_lit(
                    P, N_world, V, spot_albedo, roughness,
                    planet.bow_spot_pos_inv_range_sq.xyz,
                    bow_geom,
                );
            }
            if belly_active {
                belly_lit = finish_spotlight_lit(
                    P, N_world, V, spot_albedo, roughness,
                    planet.belly_spot_pos_inv_range_sq.xyz,
                    belly_geom,
                );
            }
        }
    }

    let final_rgb = day_contrib + bow_lit + belly_lit + thermal_pixel;

    // 6. Write exact Reversed-Z depth along the observed camera ray
    let t_depth = clamp(t_hit, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: PlanetFragOut;
    out.color = vec4<f32>(final_rgb, 1.0);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
