#import bevy_pbr::{
    pbr_types,
    pbr_functions::alpha_discard,
    pbr_fragment::pbr_input_from_standard_material,
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
}
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
}
#import space_explorer::spectral::{
    spectral_star_rgb,
    star_relativistic_beaming,
}
#import space_explorer::cosmic_sky::{
    GALACTIC_NORTH,
    eval_cosmic_continuum,
    apparent_mag_to_brightness_and_ang_rad,
    star_dir_to_cube_cell_idx,
}

struct ShipSkyReflectionUniform {
    // xyz = relative rapidity for ray un-aberration (0 when F4 OFF), w = beta (0 when F5 OFF)
    aber_rapidity_and_beta: vec4<f32>,
    // xyz = unit flight direction, w = gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // xyz = unit rest direction from shuttle toward Sol, w = solar proximity illuminance factor
    sun_dir_and_intensity: vec4<f32>,
    // x = canopy visor transmittance (0.15..1.0), y = doppler_enabled, z = aberration_enabled, w = sky_exposure
    flags_and_visor: vec4<f32>,
    // Nearest celestial occluder #0: xyz = unit dir from shuttle toward body center, w = sin(ang_radius) = R/dist
    occ0_dir_and_sin_r: vec4<f32>,
    // Nearest occluder #0 planetshine bounce: rgb = albedo tint, a = bounce weight (0 for black hole)
    occ0_albedo_and_lit: vec4<f32>,
    // Second-nearest celestial occluder #1
    occ1_dir_and_sin_r: vec4<f32>,
    occ1_albedo_and_lit: vec4<f32>,
    // xyz = ship 3D offset in light-years relative to active star-catalog bucket origin (live per-frame parallax)
    ship_offset_ly: vec4<f32>,
    // Per-pixel progressive planet/moon shadow terminator across the 168 m hull:
    // xyz = unit world-space vector pointing from shadow into sunlight, w = signed center offset (m)
    eclipse_plane_and_offset: vec4<f32>,
    // x = penumbra half-width (m), y = hull max solar visibility (0..1), z = active (1/0), w = reserved
    eclipse_params: vec4<f32>,
}

struct GpuStarCell {
    start: u32,
    count: u32,
}

struct GpuCatalogStar {
    // xyz = 3D position in light-years relative to active bucket origin, w = absolute magnitude M_V
    pos_rel_and_mag: vec4<f32>,
    // rgb = rest linear color, a = rest temperature in Kelvin
    color_and_temp: vec4<f32>,
}

@group(2) @binding(100)
var<uniform> ship_sky: ShipSkyReflectionUniform;
@group(2) @binding(101)
var<storage, read> star_cells: array<GpuStarCell>;
@group(2) @binding(102)
var<storage, read> star_entries: array<GpuCatalogStar>;

/// Tests a rest-frame reflected ray `r_rest` analytically against one nearby celestial occluder.
/// Returns `rgb = sunlit planetshine reflection`, `w = occlusion mask in [0, 1]`.
fn eval_occluder_reflection(
    r_rest: vec3<f32>,
    occ_dir_sin_r: vec4<f32>,
    occ_albedo_lit: vec4<f32>,
    sun_dir: vec3<f32>,
    sun_scale: f32,
    edge_soft: f32,
) -> vec4<f32> {
    let sin_r = occ_dir_sin_r.w;
    if sin_r <= 0.0005 {
        return vec4<f32>(0.0);
    }
    if sin_r >= 1.999 {
        // Complete wide-angle Black Hole shadow enclosure (deep inside Event Horizon)
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let occ_dir = occ_dir_sin_r.xyz;
    let cos_ang = dot(r_rest, occ_dir);
    // w in (0, 1]: standard celestial occluder half-angle <= 90 deg -> cos_lim = +sqrt(1 - w^2)
    // w in (1, 2): wide-angle Black Hole shadow half-angle in (90, 180) deg -> cos_lim = 1 - w in (-1, 0)
    let cos_lim = select(
        sqrt(max(1.0 - sin_r * sin_r, 0.0)),
        1.0 - sin_r,
        sin_r > 1.0,
    );
    let occ_mask = smoothstep(cos_lim - edge_soft, cos_lim + edge_soft, cos_ang);
    if occ_mask <= 0.0001 {
        return vec4<f32>(0.0);
    }

    var planet_rgb = vec3<f32>(0.0);
    if sin_r <= 1.0 && occ_albedo_lit.a > 0.001 && sun_scale > 0.001 {
        // Compute sphere hit normal in normalized units (R = 1, center distance = 1 / sin_r)
        let d_norm = 1.0 / max(sin_r, 1e-4);
        let b_dot = cos_ang * d_norm;
        let disc = max(b_dot * b_dot - (d_norm * d_norm - 1.0), 0.0);
        let t_hit = max(b_dot - sqrt(disc), 0.0);
        let n_hit = normalize(r_rest * t_hit - occ_dir * d_norm);
        let ndotl_raw = dot(n_hit, sun_dir);
        let day_lit = smoothstep(-0.14, 0.25, ndotl_raw) * (0.22 + 0.78 * max(ndotl_raw, 0.0));
        planet_rgb = occ_albedo_lit.rgb * (occ_albedo_lit.a * day_lit * sun_scale * 0.42);
    }
    return vec4<f32>(planet_rgb * occ_mask, occ_mask);
}

/// Evaluates individual catalog stars along reflected rest-frame direction `r_rest` using the exact
/// shared 3D GPU star catalog (`star_cells` + `star_entries`), broadened cleanly by surface roughness.
fn sample_reflected_catalog_stars(
    r_rest: vec3<f32>,
    d_refl: f32,
    roughness: f32,
    doppler_active: bool,
) -> vec3<f32> {
    let beaming = select(1.0, star_relativistic_beaming(d_refl), doppler_active);
    // Fast-path early-out for heavily redshifted backward hemisphere during ultra-relativistic warp.
    if beaming < 1e-4 {
        return vec3<f32>(0.0);
    }
    let cell_idx = star_dir_to_cube_cell_idx(r_rest);
    let cell = star_cells[cell_idx];
    if cell.count == 0u {
        return vec3<f32>(0.0);
    }

    let r2 = roughness * roughness;
    // Glossy glass/metal reflects sharp pinpoint star glints; satin titanium softens them smoothly
    let rough_ang = 0.0025 + r2 * 0.032;
    let doppler = min(max(d_refl, 0.001), 24.0);
    let end_i = cell.start + min(cell.count, 32u);

    let ship_off = ship_sky.ship_offset_ly.xyz;
    var acc = vec3<f32>(0.0);
    for (var i = cell.start; i < end_i; i = i + 1u) {
        let s = star_entries[i];
        let delta_ly = s.pos_rel_and_mag.xyz - ship_off;
        let dist_ly = max(length(delta_ly), 1e-4);
        let s_dir = delta_ly / dist_ly;
        let v_mag = s.pos_rel_and_mag.w + 1.50514998 * log2(max(dist_ly, 0.0005)) - 7.5671019;
        let mag_props = apparent_mag_to_brightness_and_ang_rad(v_mag);
        let bright = mag_props.x;
        if bright <= 0.002 {
            continue;
        }
        let diff = r_rest - s_dir;
        let dist2 = dot(diff, diff);
        let base_rad = max(mag_props.y, 0.0015);
        let eff_rad = max(base_rad, rough_ang);
        let u2 = dist2 / (eff_rad * eff_rad);
        if u2 < 3.5 {
            // Energy-conserving specular glint falloff
            let aa_energy = clamp(pow(base_rad / eff_rad, 1.15), 0.08, 1.0);
            let lobe = exp(-1.85 * u2) * max(1.0 - u2 / 3.5, 0.0);
            var col = s.color_and_temp.rgb;
            if doppler_active {
                col = spectral_star_rgb(doppler * s.color_and_temp.a, 1.6);
            }
            acc += col * (bright * beaming * aa_energy * lobe * 0.055);
        }
    }
    return min(acc, vec3<f32>(12.0));
}

/// Computes physically grounded per-pixel ray-traced relativistic sky, individual star, CMB,
/// and planetshine reflections for a Bevy PBR ship surface fragment.
fn eval_ship_relativistic_sky_reflection(pbr_input: pbr_types::PbrInput) -> vec3<f32> {
    let visor = ship_sky.flags_and_visor.x;
    let doppler_on = ship_sky.flags_and_visor.y > 0.5;
    let aber_on = ship_sky.flags_and_visor.z > 0.5;
    let sky_exposure = clamp(ship_sky.flags_and_visor.w, 0.0, 1.0);
    if visor <= 0.001 {
        return vec3<f32>(0.0);
    }

    let N = normalize(pbr_input.N);
    let V = normalize(pbr_input.V);
    let ndotv = max(dot(N, V), 0.001);
    let roughness = clamp(pbr_input.material.perceptual_roughness, 0.06, 1.0);
    let metallic = clamp(pbr_input.material.metallic, 0.0, 1.0);
    let base_rgb = pbr_input.material.base_color.rgb;

    // Roughness-aware Schlick Fresnel (energy-conserving dielectric + conductor IBL term)
    let dielectric_f0 = 0.16 * pbr_input.material.reflectance * pbr_input.material.reflectance;
    let f0 = mix(vec3<f32>(dielectric_f0), base_rgb, metallic);
    let one_minus_nv = clamp(1.0 - ndotv, 0.0, 1.0);
    let om2 = one_minus_nv * one_minus_nv;
    let fresnel = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * (om2 * om2 * one_minus_nv);

    // Reflected observed ray -> un-aberrate into celestial rest frame
    let r_obs = normalize(reflect(-V, N));
    let aber_rap = ship_sky.aber_rapidity_and_beta.xyz;
    let has_aber = aber_on && dot(aber_rap, aber_rap) > 2.5e-9;
    let r_rest = select(r_obs, unaberrate_ray_from_rapidity(r_obs, aber_rap), has_aber);

    let sun_dir = normalize(ship_sky.sun_dir_and_intensity.xyz);
    let sun_scale = ship_sky.sun_dir_and_intensity.w;
    let edge_soft = max(0.004, roughness * roughness * 0.10);

    // 1. Per-pixel analytical planet / black-hole occlusion & sunlit planetshine reflections
    let occ0 = eval_occluder_reflection(
        r_rest,
        ship_sky.occ0_dir_and_sin_r,
        ship_sky.occ0_albedo_and_lit,
        sun_dir,
        sun_scale,
        edge_soft,
    );
    let occ1 = eval_occluder_reflection(
        r_rest,
        ship_sky.occ1_dir_and_sin_r,
        ship_sky.occ1_albedo_and_lit,
        sun_dir,
        sun_scale,
        edge_soft,
    );
    let sky_vis = (1.0 - occ0.w) * (1.0 - occ1.w);
    let planet_spec = occ0.rgb + occ1.rgb * (1.0 - occ0.w);

    // Subtle diffuse hemispherical planetshine when hovering close over a bright daytime world
    var planet_diffuse = vec3<f32>(0.0);
    if ship_sky.occ0_dir_and_sin_r.w > 0.18 && ship_sky.occ0_albedo_and_lit.a > 0.001 && sun_scale > 0.001 {
        let occ_dir = ship_sky.occ0_dir_and_sin_r.xyz;
        let facing_planet = max(dot(N, occ_dir), 0.0);
        let planet_sub_sun = smoothstep(-0.25, 0.35, dot(-occ_dir, sun_dir));
        let proximity = smoothstep(0.18, 0.90, ship_sky.occ0_dir_and_sin_r.w);
        planet_diffuse = base_rgb * ship_sky.occ0_albedo_and_lit.rgb
            * (facing_planet * planet_sub_sun * proximity * sun_scale * (1.0 - metallic) * 0.065);
    }

    // 2. Unoccluded per-pixel ray-traced sky reflections (individual stars + Milky Way cone + CIB/CMB/synchrotron)
    var sky_refl = vec3<f32>(0.0);
    if sky_vis > 0.002 && sky_exposure > 0.001 {
        let beta = ship_sky.aber_rapidity_and_beta.w;
        let gamma = max(ship_sky.flight_dir_and_gamma.w, 1.0);
        let flight_dir = ship_sky.flight_dir_and_gamma.xyz;
        let doppler_active = doppler_on && beta > 1.5e-3;

        let d_refl = select(
            1.0,
            max(doppler_from_rest_dir(r_rest, flight_dir, beta, gamma), 0.001),
            doppler_active,
        );

        // 2a. Individual stars from the shared GPU 12k star catalog
        let star_glints = sample_reflected_catalog_stars(r_rest, d_refl, roughness, doppler_active);

        // 2b. Roughness-convolved relativistic Milky Way star-cone sheen (smooth, noise-free on satin titanium)
        var cone_glow = vec3<f32>(0.0);
        if doppler_active && beta > 0.35 {
            let u_beta = clamp((beta - 0.35) / 0.65, 0.0, 1.0);
            let d_apex = max(gamma * (1.0 + beta), 1.0);
            let d_rel = clamp(d_refl / d_apex, 0.0, 1.0);
            let gal_sin_b = abs(dot(r_rest, GALACTIC_NORTH));
            let gal_band = 0.45 + 0.55 * exp(-gal_sin_b * gal_sin_b * 12.0);
            let uv_ease = 1.0 / (1.0 + pow(max(d_refl - 90.0, 0.0) / 110.0, 2.0));
            let t_star = clamp(d_refl * 5800.0, 1000.0, 24000.0);
            let star_col = spectral_star_rgb(t_star, 1.5);
            // Smoothly scales with roughness lobe integration & forward beaming
            let lobe_pow = mix(3.2, 1.6, roughness);
            let u2 = u_beta * u_beta;
            let cone_strength = (u2 * u2) * pow(max(d_rel, 1e-4), lobe_pow) * gal_band * uv_ease * 1.45;
            cone_glow = star_col * cone_strength;
        }

        // 2c. Exact unified 3-band cosmic continuum (20 K Galactic Dust CIB + 2.7255 K CMB + Synchrotron Radio)
        let cont_refl = eval_cosmic_continuum(r_rest, d_refl, 1.0) * 0.24;

        sky_refl = (star_glints + cone_glow + cont_refl) * (sky_vis * sky_exposure);
    }

    return (fresnel * (sky_refl + planet_spec) + planet_diffuse) * visor;
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

    var out: FragmentOutput;
    if (pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr_input);
        // Progressive per-pixel planet/moon shadow sweep across the 168 m Corvette hull
        // (e.g. bow sunlit while stern slides smoothly into Phobos's or Terra's shadow):
        if ship_sky.eclipse_params.z > 0.5 {
            let n_world = normalize(pbr_input.N);
            let sun_dir = normalize(ship_sky.sun_dir_and_intensity.xyz);
            let d_sun = dot(in.world_position.xyz, ship_sky.eclipse_plane_and_offset.xyz)
                + ship_sky.eclipse_plane_and_offset.w;
            let half_w = max(ship_sky.eclipse_params.x, 1.0);
            let pixel_vis = smoothstep(-half_w, half_w, d_sun);
            let hull_max = max(ship_sky.eclipse_params.y, 0.001);
            let sun_scale = clamp(pixel_vis / hull_max, 0.0, 1.0);
            let sun_facing = smoothstep(-0.04, 0.14, dot(n_world, sun_dir));
            let emissive_mask = step(
                0.05,
                max(
                    pbr_input.material.emissive.r,
                    max(pbr_input.material.emissive.g, pbr_input.material.emissive.b),
                ),
            );
            let shadow_mask = mix(1.0, sun_scale, sun_facing * (1.0 - emissive_mask));
            out.color = vec4<f32>(out.color.rgb * shadow_mask, out.color.a);
        }
        let refl_rgb = eval_ship_relativistic_sky_reflection(pbr_input);
        let raw_lit = out.color.rgb + refl_rgb;
        // Soft-shoulder non-emissive hull specular highlights right below Bevy's Bloom threshold (1.8)
        // so bright solar reflections on the metallic nose stay crisp white without spawning a giant
        // 500px grey Bloom halo/visor smudge over background stars. Emissive LEDs/HUDs stay untouched.
        let peak_lit = max(raw_lit.r, max(raw_lit.g, raw_lit.b));
        let emissive_peak = max(
            pbr_input.material.emissive.r,
            max(pbr_input.material.emissive.g, pbr_input.material.emissive.b),
        );
        if peak_lit > 1.35 && emissive_peak < 0.05 {
            let excess = peak_lit - 1.35;
            let knee_peak = 1.35 + (excess / (1.0 + excess * 2.6));
            out.color = vec4<f32>(raw_lit * (knee_peak / peak_lit), out.color.a);
        } else {
            out.color = vec4<f32>(raw_lit, out.color.a);
        }
    } else {
        out.color = pbr_input.material.base_color;
    }

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
