#define_import_path space_explorer::unified_sky_common

#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_obs_dir,
    doppler_from_rest_dir,
    quat_rotate,
    project_obs_depth,
}
#import space_explorer::spectral::{
    spectral_star_rgb,
    star_relativistic_beaming,
}
#import space_explorer::cosmic_sky::{
    eval_cosmic_continuum,
    eval_diffuse_milky_way,
    apparent_mag_to_brightness_and_ang_rad,
    star_dir_to_cube_face_uv,
    star_dir_to_cube_cell_idx,
}
#import space_explorer::gr_geodesic::{
    GeodesicState,
    GpGeodesicState,
    gr_fbm3,
    gr_noise3,
    gr_rk4_step,
    gr_gp_river_velocity,
    gr_gp_coord_dir_to_q_hat,
    gr_gp_kerr_rk2_step,
    gr_gp_kerr_rk4_step,
    sample_lensed_deep_sky,
}

// =============================================================================
// SPACE-EXPLORER — SINGLE UNIFIED RELATIVISTIC SKY & GEODESIC ENGINE (PHASE 4)
// =============================================================================
// Renders ONE single universe sky in a single opaque pass:
//   - 24,000 real Hipparcos + 3D Milky Way stars + 4,000 Sgr A* Nuclear Cluster
//     stars with continuous 165 Hz live 3D parallax (`pos_rel - ship_offset_ly`)
//   - 6-level pre-filtered cube-map starlight mip pyramid (`128 KiB` VRAM) for
//     flicker-free, energy-conserving forward compression at `gamma > 5.5`
//   - Diffuse Milky Way ribbon & Great Rift dark dust lane
//   - 3-band Cosmic Continuum (20 K CIB Dust + 2.7255 K CMB + Synchrotron Radio)
//   - Seamless boundary-free curved-spacetime gravitational lensing (0-loop
//     exact finite-distance Schwarzschild deflection + RK4 strong-field core +
//     3D volumetric flared accretion torus + Event Horizon + Neutron Star crust)
// =============================================================================

struct UnifiedSkyUniformData {
    // XYZ = relative rapidity for SR ray un-aberration (0 when F4 OFF), W = beta (0 when F5 OFF)
    aber_rapidity_and_beta: vec4<f32>,
    // XYZ = unit relative flight direction, W = gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // XYZ = ship offset from active `bucket_origin_ly` (live 3D parallax!), W = star_exposure [0, 1]
    ship_offset_and_exposure: vec4<f32>,
    // XYZ = unit direction from ship to Galactic Center (Sgr A*), W = 3D bulge wrap factor [0, 1]
    mw_center_and_bulge: vec4<f32>,
    // X = diffuse MW vis, Y = galactic plane tilt sin(b_offset), Z = doppler_enabled (1/0), W = visor_tint
    mw_vis_tilt_doppler_visor: vec4<f32>,
    // X = star_visor_tint, Y = cmb_visor_scale, Z = observer grav blueshift g_obs (>= 1), W = comp_t [0..1]
    visor_grav_and_comp_t: vec4<f32>,
    // XYZ = precomputed forward-apex cosmic continuum HDR (for extreme gamma > 120 optical glare), W = d_apex
    apex_hdr_and_d_apex: vec4<f32>,
    // XYZ = camera offset from compact object center (`ro`) in meters, W = exact f64 `|ro|` (m)
    cam_rel_center_and_dist: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward compact object center (`-ro / |ro|`), W = compact_active (1/0)
    center_unit_and_active: vec4<f32>,
    // X = metric radius (`r_s` or `b_0`), Y = solid radius (`r_s`, `R_ns`, `b_0`), Z = R_bound, W = kind (0=BH,1=NS,2=WH)
    metric_radii_and_kind: vec4<f32>,
    // X = disk inner r (m), Y = disk outer r (m), Z = Kerr spin a*, W = peak temp K (BH/NS) or dest theme (WH)
    disk_and_spin: vec4<f32>,
    // Inverse & forward orientation quaternions of active compact object
    inv_rot_quat: vec4<f32>,
    rot_quat: vec4<f32>,
    // XYZ = ship bow headlight world forward dir, W = close-range photon-ring boomerang strength (0 = OFF)
    headlight_dir_and_intensity: vec4<f32>,
    // X = coordinate time (s), Y = axial spin rad/s, Z = aberration_enabled (1/0), W = reserved
    time_spin_flags: vec4<f32>,
    // XYZ = local planetary atmosphere zenith unit vector (`up`), W = local air scattering scale (0.0 in vacuum)
    atmo_up_and_air: vec4<f32>,
    // XYZ = unit direction from host planet toward Sol (`sun_dir`), W = reserved
    atmo_sun_and_pad: vec4<f32>,
    // XYZ = Gullstrand-Painleve local raindrop-frame rapidity (world space), W = GP tetrad active (1.0/0.0)
    gp_local_rapidity_and_active: vec4<f32>,
}

struct GpuStarCell {
    start: u32,
    count: u32,
}

struct GpuCatalogStar {
    // xyz = 3D position in light-years RELATIVE to active bucket origin, w = absolute magnitude M_V
    pos_rel_and_mag: vec4<f32>,
    // rgb = rest linear color, a = rest effective temperature in Kelvin
    color_and_temp: vec4<f32>,
}

struct GpuStarMipTexel {
    // rgb = aberration-invariant rest-frame starlight flux density per steradian, a = mean rest temp K
    flux_and_temp: vec4<f32>,
}

@group(2) @binding(0)
var<uniform> sky: UnifiedSkyUniformData;
@group(2) @binding(1)
var<storage, read> star_cells: array<GpuStarCell>;
@group(2) @binding(2)
var<storage, read> star_entries: array<GpuCatalogStar>;
@group(2) @binding(3)
var<storage, read> star_mip_texels: array<GpuStarMipTexel>;

/// Exact cancellation-free SR aberration angular Jacobian `d(theta_rest) / d(theta_obs) = D(n_rest)`
/// for ANY unit rest-frame sky direction `d` and observer rapidity `rap`.
fn sky_aberration_jacobian_rap(d: vec3<f32>, rap: vec3<f32>) -> f32 {
    let zeta_sq = dot(rap, rap);
    if zeta_sq <= 1e-10 {
        return 1.0;
    }
    let zeta = sqrt(zeta_sq);
    let z_c = min(zeta, 20.0);
    let sum = d + rap / zeta;
    let cos2_half = clamp(0.25 * dot(sum, sum), 0.0, 1.0);
    return max(mix(exp(-z_c), exp(z_c), cos2_half), 1e-4);
}

/// Convenience wrapper using the global `sky.aber_rapidity_and_beta.xyz`.
fn sky_aberration_jacobian(d: vec3<f32>) -> f32 {
    return sky_aberration_jacobian_rap(d, sky.aber_rapidity_and_beta.xyz);
}

/// Bilinearly samples one mip level (`0..5`, resolutions `32, 16, 8, 4, 2, 1`) of the pre-filtered
/// starlight cube-map mip pyramid. Returns `rgb = flux density / sr`, `a = flux-weighted temp K`.
fn sample_star_mip_level(face: u32, u: f32, v: f32, lvl: u32) -> vec4<f32> {
    var base = 0u;
    var res = 32u;
    if lvl == 1u {
        base = 6144u;
        res = 16u;
    } else if lvl == 2u {
        base = 7680u;
        res = 8u;
    } else if lvl == 3u {
        base = 8064u;
        res = 4u;
    } else if lvl == 4u {
        base = 8160u;
        res = 2u;
    } else if lvl >= 5u {
        base = 8184u;
        res = 1u;
    }
    if res == 1u {
        return star_mip_texels[base + face].flux_and_temp;
    }
    let rf = f32(res);
    let fx = clamp(u * rf - 0.5, 0.0, rf - 1.0001);
    let fy = clamp(v * rf - 0.5, 0.0, rf - 1.0001);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, res - 1u);
    let y1 = min(y0 + 1u, res - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let f_off = base + face * res * res;
    let t00 = star_mip_texels[f_off + y0 * res + x0].flux_and_temp;
    let t10 = star_mip_texels[f_off + y0 * res + x1].flux_and_temp;
    let t01 = star_mip_texels[f_off + y1 * res + x0].flux_and_temp;
    let t11 = star_mip_texels[f_off + y1 * res + x1].flux_and_temp;
    let top = mix(t00, t10, tx);
    let bot = mix(t01, t11, tx);
    return mix(top, bot, ty);
}

/// Trilinearly samples the pre-filtered starlight cube-map mip pyramid for a rest-frame pixel
/// cone angular radius `ang_rad`.
fn sample_star_mip_trilinear(d: vec3<f32>, ang_rad: f32) -> vec4<f32> {
    let fuv = star_dir_to_cube_face_uv(d);
    let face = u32(fuv.x + 0.5);
    // Level 0 texel half-width ≈ 0.025 rad; smoothly step up mip levels as angular footprint grows
    let lod = clamp(log2(max(ang_rad / 0.025, 1.0)), 0.0, 5.0);
    let l0 = u32(floor(lod));
    let l1 = min(l0 + 1u, 5u);
    let frac = lod - f32(l0);
    let s0 = sample_star_mip_level(face, fuv.y, fuv.z, l0);
    if l0 == l1 || frac < 1e-3 {
        return s0;
    }
    let s1 = sample_star_mip_level(face, fuv.y, fuv.z, l1);
    return mix(s0, s1, frac);
}

/// Physical directional sunlit/twilight sky luminance along rest-frame ray `dir_world` (0.0 in vacuum!).
fn eval_unified_atmo_sky_luminance(dir_world: vec3<f32>) -> f32 {
    let air_scale = sky.atmo_up_and_air.w;
    if air_scale <= 1e-5 {
        return 0.0;
    }
    let up = sky.atmo_up_and_air.xyz;
    let sun_dir = sky.atmo_sun_and_pad.xyz;
    let mu_sun = dot(up, sun_dir);
    let mu_view = dot(up, dir_world);
    let cos_sun = dot(dir_world, sun_dir);
    let day_base = smoothstep(-0.04, 0.14, mu_sun);
    let twilight = smoothstep(-0.26, 0.04, mu_sun);
    let sun_prox = pow(clamp(0.5 + 0.5 * cos_sun, 0.0, 1.0), 2.5);
    let horizon_glow = exp(-max(mu_view, 0.0) * 3.8);
    let day_lum = day_base * (0.75 + 0.45 * horizon_glow + 0.85 * sun_prox);
    let twi_lum = twilight * (1.0 - day_base) * (
        0.03
        + 0.88 * sun_prox * (0.35 + 0.65 * horizon_glow)
        + 0.20 * horizon_glow * (0.25 + 0.75 * sun_prox)
    );
    return air_scale * (day_lum + twi_lum);
}

/// Evaluates the ONE unified relativistic universe sky along unit rest-frame ray `dir_world`:
/// 1. Diffuse Milky Way ribbon & Great Rift dark dust lane (`eval_diffuse_milky_way`)
/// 2. 3-Band Cosmic Continuum (`20 K` CIB Dust + `2.7255 K` CMB + Synchrotron Radio + forward optical glare)
/// 3. Live 3D-parallax individual stars (`star_cells` + `star_entries`, exact `1.40 px` Nyquist AA)
/// 4. Energy-conserving high-`gamma` trilinear starlight mip pyramid (`desired_rad > 0.011 rad`)
fn sample_unified_sky(
    dir_world: vec3<f32>,
    d_aber: f32,
    obs_dir: vec3<f32>,
    d_sky_sr: f32,
    g_obs: f32,
    total_deflect: f32,
    include_apex_glare: bool,
) -> vec3<f32> {
    let d = normalize(dir_world);
    let gamma_safe = max(sky.flight_dir_and_gamma.w, 1.0);
    let beta = sky.aber_rapidity_and_beta.w;
    let doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;
    let has_shift = doppler_on && (beta > 1e-5 || abs(d_sky_sr * g_obs - 1.0) > 1e-4);
    let raw_doppler = select(1.0, max(d_sky_sr * g_obs, 0.001), has_shift);
    let doppler = min(raw_doppler, 24.0);
    let beaming = select(1.0, star_relativistic_beaming(raw_doppler), has_shift);
    let sat_t = smoothstep(0.0, 0.35, abs(log(max(doppler, 0.001))));
    let sat_boost = mix(1.0, 1.85, sat_t);

    let star_exposure = clamp(sky.ship_offset_and_exposure.w, 0.0, 1.0);
    let star_visor_tint = sky.visor_grav_and_comp_t.x;
    let cmb_visor_scale = sky.visor_grav_and_comp_t.y;

    let atmo_sky_lum = eval_unified_atmo_sky_luminance(d);
    let mw_atmo_fade = select(1.0, exp(-atmo_sky_lum * 22.0), atmo_sky_lum > 1e-5);

    // 1. Diffuse Milky Way band + Great Rift dust lane
    var acc = eval_diffuse_milky_way(
        d,
        raw_doppler,
        doppler_on,
        sky.mw_vis_tilt_doppler_visor.x * mw_atmo_fade,
        sky.mw_center_and_bulge.xyz,
        sky.mw_center_and_bulge.w,
        sky.mw_vis_tilt_doppler_visor.y,
    );

    // 2. 3-Band Cosmic Continuum (20 K CIB Dust + 2.7255 K CMB + Milky Way Synchrotron Radio)
    if doppler_on && raw_doppler > 24.0 {
        acc += eval_cosmic_continuum(d, raw_doppler, cmb_visor_scale);
    }

    // 2b. Extreme-gamma (> 120) forward optical diffraction glare matching `cmb.wgsl`
    if include_apex_glare && doppler_on {
        let comp_t = sky.visor_grav_and_comp_t.w;
        if comp_t > 1e-4 {
            let flight_dir = normalize(sky.flight_dir_and_gamma.xyz);
            let diff_obs = normalize(obs_dir) - flight_dir;
            let sin_half_sq = 0.25 * dot(diff_obs, diff_obs);
            let theta = 2.0 * asin(clamp(sqrt(max(sin_half_sq, 0.0)), 0.0, 1.0));
            let apex_hdr = sky.apex_hdr_and_d_apex.xyz;
            let glare_sigma = mix(0.042, 0.022, comp_t);
            let glare_core = exp(-0.5 * (theta / glare_sigma) * (theta / glare_sigma));
            let glare_halo = 0.20 * exp(-theta / (glare_sigma * 2.8));
            let glare_atten = mix(1.0, 0.65, comp_t);
            let glare = apex_hdr * ((glare_core + glare_halo) * 0.90 * comp_t * glare_atten);
            acc = max(acc, glare);
        }
    }

    let star_gain = beaming * star_visor_tint * star_exposure;
    // Fast-path early-out: skips ALL storage-buffer star loops across the pitch-black redshifted sky
    // during ultra-relativistic warp (gamma = 100 .. 10^11) and inside bright daytime planetary skies!
    if star_gain < 1e-4 {
        return acc;
    }

    // 3. Exact Nyquist screen-space crisp pinpoint catalog stars (matches `starfield.wgsl` 1:1,
    //    ZERO blurry mip fluid blob!).
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let size_comp = clamp(1.0 / (1.0 + 0.085 * log(gamma_safe)), 0.58, 1.0);
    let lens_expand = 1.0 + 0.65 * smoothstep(0.15, 2.5, total_deflect);

    let cell_idx = star_dir_to_cube_cell_idx(d);
    let cell = star_cells[cell_idx];
    let ship_off = sky.ship_offset_and_exposure.xyz;
    if cell.count > 0u {
        for (var k = 0u; k < cell.count; k = k + 1u) {
            let s = star_entries[cell.start + k];
            // Live 165 Hz 3D parallax & exact 1/d^2 Pogson flux relative to active bucket origin!
            let delta_ly = s.pos_rel_and_mag.xyz - ship_off;
            let dist_ly = max(length(delta_ly), 1e-4);
            let n0 = delta_ly / dist_ly;
            let v_mag = s.pos_rel_and_mag.w + 1.50514998 * log2(max(dist_ly, 0.0005)) - 7.5671019;
            let mag_props = apparent_mag_to_brightness_and_ang_rad(v_mag);
            let raw_brightness = mag_props.x;
            if raw_brightness < 0.002 {
                continue;
            }
            let brightness = raw_brightness * smoothstep(0.002, 0.015, raw_brightness);
            let natural_px = (mag_props.y * size_comp) * px_per_rad;
            let clamped_px = max(natural_px, 1.40);
            let ang_rad_eff = clamp((clamped_px / px_per_rad) * d_aber * lens_expand, 1e-7, 0.015);
            let diff = d - n0;
            let dist_sq = dot(diff, diff) / (ang_rad_eff * ang_rad_eff);
            if dist_sq < 1.0 {
                let aa_ratio = clamp(natural_px / clamped_px, 0.05, 1.0);
                let aa_flux = pow(aa_ratio, 1.55) / lens_expand;
                var col = s.color_and_temp.rgb;
                if has_shift {
                    col = spectral_star_rgb(doppler * s.color_and_temp.a, sat_boost);
                }
                let falloff = exp(-2.55 * dist_sq) * smoothstep(1.0, 0.18, dist_sq);
                let star_hdr = min(
                    col * (star_gain * brightness * aa_flux),
                    vec3<f32>(120.0),
                );
                acc += star_hdr * falloff;
            }
        }
    }

    return acc;
}

// =============================================================================
// CURVED-SPACETIME GENERAL RELATIVITY HELPERS (BLACK HOLES, NEUTRON STARS, WH)
// =============================================================================

fn gr_interleaved_gradient_noise(pixel_xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715))));
}

fn accretion_torus_scale_height(r_cyl: f32, r_in_rs: f32, r_out_rs: f32) -> f32 {
    let r_norm = clamp((r_cyl - r_in_rs) / max(r_out_rs - r_in_rs, 0.1), 0.0, 1.0);
    let inner_pinch = 0.22 + 0.78 * smoothstep(0.0, 0.26, r_norm);
    let outer_taper = 0.30 + 0.70 * pow(max(1.0 - r_norm, 0.0001), 0.75);
    return clamp(0.22 * r_cyl * inner_pinch * outer_taper, 0.10, 2.25);
}

fn eval_volumetric_accretion_sample(
    p_rs: vec3<f32>,
    ray_dir_local: vec3<f32>,
    r_in_rs: f32,
    r_out_rs: f32,
    spin: f32,
    peak_temp_k: f32,
    sim_time: f32,
    d_sr: f32,
    g_obs: f32,
) -> vec4<f32> {
    let r_cyl = length(p_rs.xz);
    if r_cyl < r_in_rs * 0.94 || r_cyl > r_out_rs {
        return vec4<f32>(0.0);
    }

    let h_scale = accretion_torus_scale_height(r_cyl, r_in_rs, r_out_rs);
    let y_norm = abs(p_rs.y) / max(h_scale, 0.05);
    if y_norm >= 2.25 {
        return vec4<f32>(0.0);
    }

    let r_norm = clamp((r_cyl - r_in_rs) / max(r_out_rs - r_in_rs, 0.1), 0.0, 1.0);
    let inner_fade = smoothstep(0.0, 0.055, (r_cyl - r_in_rs * 0.94) / max(r_out_rs - r_in_rs * 0.94, 0.1));
    let outer_fade = pow(max(1.0 - r_norm, 0.0001), 2.05);
    let vert_env = exp(-0.85 * y_norm * y_norm) * smoothstep(2.25, 1.55, y_norm);

    // Exact Kerr prograde Keplerian angular velocity Omega(r) = sqrt(M) / (r^(3/2) + a * sqrt(M))
    // in r_s = 1 (M = 0.5, a = 0.5 * spin) units!
    let a_kerr = 0.5 * clamp(spin, -0.998, 0.998);
    let a2 = a_kerr * a_kerr;
    let sqrt_m = 0.70710678;
    let r_cyl_safe = max(r_cyl, 0.65);
    let omega_kerr_orb = sqrt_m / (pow(r_cyl_safe, 1.5) + a_kerr * sqrt_m);
    let omega_orb = omega_kerr_orb * 0.34;
    let phi = atan2(p_rs.z, p_rs.x);
    let spiral_angle = phi + sim_time * omega_orb + 3.0 * log(max(r_cyl, 0.5));
    let y_warp = p_rs.y / max(h_scale, 0.15);
    let n_coord = vec3<f32>(
        cos(spiral_angle) * 1.55 + r_cyl * 0.24,
        y_warp * 1.15,
        sin(spiral_angle) * 1.55 - r_cyl * 0.24,
    );
    let turb = gr_fbm3(n_coord);
    let fine = gr_noise3(n_coord * 2.45 + vec3<f32>(7.3, -4.1, 2.9));
    let clump = clamp(0.68 * turb + 0.32 * fine, 0.0, 1.0);

    let filament = smoothstep(0.18, 0.82, clump);
    let spiral_arms = 0.82 + 0.18 * sin(r_cyl * 1.15 + turb * 6.0);
    let base_rho = inner_fade * outer_fade * vert_env * (0.14 + 0.96 * filament * spiral_arms);
    if base_rho <= 1e-4 {
        return vec4<f32>(0.0);
    }

    let midplane_t = exp(-2.4 * y_norm * y_norm);
    let dust_knot = smoothstep(0.45, 0.85, fine) * midplane_t * smoothstep(0.12, 0.55, r_norm);
    let sigma_t = base_rho * (0.48 + 0.65 * midplane_t + 0.55 * dust_knot);

    // Exact Bardeen-Press-Teukolsky (1972) Kerr ZAMO circular orbital speed + equatorial lapse!
    let r_sph = max(length(p_rs), 1.005);
    let r2_s = r_sph * r_sph;
    let delta_s = max(r2_s - r_sph + a2, 0.005);
    let zamo_num = (r2_s - 2.0 * a_kerr * sqrt(0.5 * r_sph) + a2) * sqrt(0.5 / r_sph);
    let zamo_den = sqrt(delta_s) * (pow(r_sph, 1.5) + a_kerr * sqrt_m);
    let beta_orb = clamp(zamo_num / max(zamo_den, 1e-4), 0.0, 0.72);
    let gamma_orb = 1.0 / sqrt(max(1.0 - beta_orb * beta_orb, 0.05));
    // Exact right-handed prograde tangent around local +Y spin axis: (+Y) x p = (+p.z, 0, -p.x),
    // matching Kerr frame-dragging swirl AND visual spiral arm rotation!
    let tangent_dir = normalize(vec3<f32>(p_rs.z, 0.0, -p_rs.x));
    let photon_dir = -normalize(ray_dir_local);
    let cos_orb = dot(tangent_dir, photon_dir);
    let d_orb = 1.0 / max(gamma_orb * (1.0 - beta_orb * cos_orb), 0.15);

    let g_emit = sqrt(max((r_sph * delta_s) / max(r2_s * r_sph + a2 * r_sph + a2, 1e-4), 0.005));
    let doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;
    let g_total = select(1.0, clamp(d_sr * g_emit * g_obs * d_orb, 0.08, 12.0), doppler_on);

    let radial_temp = peak_temp_k * pow(max(r_in_rs / max(r_cyl, r_in_rs), 0.02), 0.62);
    let vert_temp_mod = mix(1.12, 0.84, dust_knot) * (0.74 + 0.52 * clump);
    let t_obs = clamp(radial_temp * vert_temp_mod * g_total, 450.0, 60000.0);

    let bb_col = spectral_star_rgb(t_obs, 1.45);
    let beaming = clamp(g_total * g_total * g_total, 0.04, 18.0);
    let inner_incandescence = 1.0 + 2.4 * exp(-r_norm * 4.8);
    let knot_dim = 1.0 - 0.58 * dust_knot;
    let emissive_j = min(
        bb_col * (base_rho * beaming * inner_incandescence * knot_dim * 5.8),
        vec3<f32>(36.0),
    );
    return vec4<f32>(emissive_j, sigma_t);
}

fn eval_bh_disk_far_psf(
    ang_from_center: f32,
    dist_m: f32,
    r_out_m: f32,
    g_total: f32,
    d_aber: f32,
) -> f32 {
    if r_out_m <= 0.0 || dist_m <= r_out_m * 4.0 {
        return 0.0;
    }
    let vis_fade = smoothstep(4.73e16, 4.0e15, dist_m);
    if vis_fade <= 1e-4 {
        return 0.0;
    }
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let safe_aber = max(d_aber, 1e-4);
    let ang_disk = r_out_m / max(dist_m, 1.0);
    // True observed screen radius in pixels after SR aberration compression (`ang_disk / d_aber`)!
    let disk_px = (ang_disk / safe_aber) * px_per_rad;
    // ONLY apply far-field PSF / relativistic beacon glare once the disk compresses below ~7 px!
    // When Sgr A* is resolved on screen (`disk_px >= 7 px`), show the sharp RK4 accretion disk & shadow
    // cleanly without any white fog veil covering it!
    let far_t = smoothstep(7.0, 2.2, disk_px);
    if far_t <= 1e-4 {
        return 0.0;
    }
    // Rest-frame angular radius corresponding to a crisp 1.45-pixel screen PSF
    let psf_rad = (1.45 / px_per_rad) * safe_aber;
    let psf_u = ang_from_center / max(psf_rad, 1e-7);

    // Physical relativistic beaming (`I_obs ~ g^3`): when accelerating toward Sgr A*,
    // aberration shrinks its angular diameter while relativistic beaming dramatically boosts its brightness!
    let doppler_beam = clamp(g_total * g_total * g_total, 0.0, 48.0);
    let theta_eff = (0.28 * r_out_m) / max(dist_m, 1.0);
    let solid_angle_ratio = 2.75 * (theta_eff / max(psf_rad, 1e-7)) * (theta_eff / max(psf_rad, 1e-7));
    let intensity = clamp(12.0 * pow(max(solid_angle_ratio, 1e-10), 0.55), 0.0, 20.0);

    var lum = 0.0;
    if psf_u < 1.45 {
        let psf = exp(-2.75 * psf_u * psf_u) * smoothstep(1.45, 0.18, psf_u);
        lum += psf * intensity;
    }
    // Tight star-like blueshifted diffraction shimmer ONLY when sub-resolved (`far_t > 0`) & blueshifted
    let beam_glare_gate = smoothstep(1.45, 3.2, g_total);
    if beam_glare_gate > 1e-4 {
        let obs_ang = ang_from_center / safe_aber;
        let glare_bound = 0.015;
        if obs_ang < glare_bound {
            let u_g = obs_ang / 0.0018;
            let edge_fade = smoothstep(glare_bound, glare_bound * 0.15, obs_ang);
            let cie_veil = 1.0 / pow(1.0 + u_g * u_g, 1.45);
            lum += cie_veil * edge_fade * beam_glare_gate * (0.22 * clamp(intensity, 1.5, 16.0));
        }
    }
    return lum * far_t * vis_fade * doppler_beam;
}

fn eval_ns_optical_glare(
    ang_from_center: f32,
    dist_m: f32,
    r_solid_u: f32,
    dist_u: f32,
    g_total: f32,
    d_aber: f32,
) -> f32 {
    let vis_fade = smoothstep(4.5e12, 3.0e11, dist_m);
    if vis_fade <= 1e-4 {
        return 0.0;
    }
    let safe_aber = max(d_aber, 1e-4);
    let doppler_beam = clamp(g_total * g_total * g_total, 0.0, 28.0);
    let solar_flux = pow(132000000.0 / max(dist_m, 11500.0), 2.0);
    var total_lum = 0.0;

    let ang_disk = (r_solid_u / max(dist_u, 1.0)) / safe_aber;
    let far_t = smoothstep(0.0035, 0.0007, ang_disk);
    if far_t > 1e-4 {
        let psf_rad = 0.0016 * safe_aber;
        let psf_u = ang_from_center / max(psf_rad, 1e-7);
        if psf_u < 1.35 {
            let psf = exp(-3.0 * psf_u * psf_u) * smoothstep(1.35, 0.20, psf_u);
            let intensity = clamp(120.0 * pow(max(solar_flux, 1e-10), 0.28), 0.0, 340.0);
            total_lum += psf * intensity * far_t;
        }
    }

    if dist_m < 40000000.0 && dist_u > r_solid_u * 2.5 {
        let close_t = clamp(1.0 - dist_m / 40000000.0, 0.0, 1.0);
        let glare_bound = (0.0052 + 0.14 * close_t * close_t) * safe_aber;
        let edge_fade = smoothstep(glare_bound, glare_bound * 0.15, ang_from_center);
        if edge_fade > 1e-4 {
            let theta0 = max(ang_disk * 1.15, 0.006) * safe_aber;
            let u = ang_from_center / max(theta0, 1e-7);
            let cie_profile = 1.0 / (1.0 + u * u * 1.65);
            let glare_power = clamp(1.8 * pow(max(solar_flux / 10.0, 0.0), 0.34), 0.0, 26.0);
            let surf_guard = smoothstep(r_solid_u * 2.5, r_solid_u * 8.0, dist_u);
            total_lum += cie_profile * cie_profile * glare_power * edge_fade * surf_guard;
        }
    }

    return total_lum * vis_fade * doppler_beam;
}

/// Exact cancellation-free 1st-order integral of `a = -1.5 * h^2 * x / r^5` from radius `r_u` to infinity:
/// `Δφ_tail(r, b, s) = (1 - s)^2 * (2 + s) / (2 * b) = b^3 * (2 + s) / (2 * r^4 * (1 + s)^2)`.
fn weak_field_tail_angle(r_u: f32, b_u: f32, s: f32) -> f32 {
    let r2 = r_u * r_u;
    let one_plus_s = 1.0 + max(s, 0.0);
    let denom = max(2.0 * r2 * r2 * one_plus_s * one_plus_s, 1e-6);
    return (b_u * b_u * b_u * (2.0 + max(s, 0.0))) / denom;
}

/// Exact C∞ finite-distance weak-field Schwarzschild deflection across ALL 360° of the sky
/// matching `gr_geodesic_accel` (`a = -1.5 * h^2 * x / r^5`) with ZERO `r_bound` cutoff and ZERO `0/0`
/// singularity looking straight away from the compact object!
fn weak_field_einstein_deflect_finite(
    rd_local: vec3<f32>,
    p_ca_u: vec3<f32>,
    b_u: f32,
    t_ca_u: f32,
    dist_u: f32,
) -> vec3<f32> {
    if b_u < 1e-4 {
        return rd_local;
    }
    let cos_cam = clamp(t_ca_u / max(dist_u, 1e-4), -1.0, 1.0);
    // Exact cancellation-free integral `(1 + cos_cam)^2 * (2 - cos_cam) / (2 * b_u)` for ALL 360°!
    var first_order = 0.0;
    if cos_cam >= 0.0 {
        let one_plus = 1.0 + cos_cam;
        first_order = 0.5 * one_plus * one_plus * (2.0 - cos_cam) / max(b_u, 1e-4);
    } else {
        first_order = weak_field_tail_angle(dist_u, b_u, -cos_cam);
    }
    let half_w = 0.5 * (1.0 + cos_cam);
    let second_order = (4.85 / max(b_u * b_u, 1.0)) * half_w * half_w;
    let alpha = min(first_order + second_order, 1.2);
    if alpha < 1e-6 {
        return rd_local;
    }
    let inward_dir = -p_ca_u / b_u;
    return normalize(rd_local * cos(alpha) + inward_dir * sin(alpha));
}

/// Applies exact analytical weak-field Schwarzschild deflection tail from finite radius `r_exit`
/// out to infinity along escaping geodesic `(pos, vel)`, matching `gr_geodesic_accel` bit-for-bit!
fn apply_exit_weak_field_tail(pos: vec3<f32>, vel: vec3<f32>) -> vec3<f32> {
    let r = length(pos);
    if r < 2.0 {
        return vel;
    }
    let rdotv = dot(pos, vel);
    if rdotv <= 0.0 {
        return vel;
    }
    let cos_exit = clamp(rdotv / r, 0.0, 1.0);
    let p_perp = pos - vel * rdotv;
    let b_exit = length(p_perp);
    if b_exit < 1e-4 {
        return vel;
    }
    let alpha_tail = weak_field_tail_angle(r, b_exit, cos_exit);
    let inward = -p_perp / b_exit;
    return normalize(vel * cos(alpha_tail) + inward * sin(alpha_tail));
}

/// Evaluates ONLY the flat-space diffuse Milky Way + 3-band Cosmic Continuum (20 K Red Dust CIB +
/// 2.7255 K CMB + Synchrotron Radio + extreme-gamma optical glare) with ZERO per-pixel star storage
/// loops — used by `unified_sky_flat.wgsl` alongside crisp `starfield.wgsl` pinpoint stars!
fn eval_flat_unified_continuum(obs_dir: vec3<f32>) -> vec3<f32> {
    let rd_world = unaberrate_ray_from_rapidity(obs_dir, sky.aber_rapidity_and_beta.xyz);
    let doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;
    let aber_on = sky.time_spin_flags.z > 0.5;
    let beta = sky.aber_rapidity_and_beta.w;
    let gamma_v = sky.flight_dir_and_gamma.w;
    let d_apex = sky.apex_hdr_and_d_apex.w;
    let g_obs = max(sky.visor_grav_and_comp_t.z, 1.0);
    var d_sky_sr = 1.0;
    if doppler_on && beta > 1e-5 {
        if aber_on {
            d_sky_sr = doppler_from_obs_dir(obs_dir, sky.flight_dir_and_gamma.xyz, beta, gamma_v, d_apex);
        } else {
            d_sky_sr = doppler_from_rest_dir(rd_world, sky.flight_dir_and_gamma.xyz, beta, gamma_v);
        }
    }
    let has_shift = doppler_on && (beta > 1e-5 || abs(d_sky_sr * g_obs - 1.0) > 1e-4);
    let raw_doppler = select(1.0, max(d_sky_sr * g_obs, 0.001), has_shift);
    let cmb_visor_scale = sky.visor_grav_and_comp_t.y;

    let atmo_sky_lum = eval_unified_atmo_sky_luminance(rd_world);
    let mw_atmo_fade = select(1.0, exp(-atmo_sky_lum * 22.0), atmo_sky_lum > 1e-5);
    var acc = eval_diffuse_milky_way(
        rd_world,
        raw_doppler,
        doppler_on,
        sky.mw_vis_tilt_doppler_visor.x * mw_atmo_fade,
        sky.mw_center_and_bulge.xyz,
        sky.mw_center_and_bulge.w,
        sky.mw_vis_tilt_doppler_visor.y,
    );

    if doppler_on && raw_doppler > 24.0 {
        acc += eval_cosmic_continuum(rd_world, raw_doppler, cmb_visor_scale);
    }

    if doppler_on {
        let comp_t = sky.visor_grav_and_comp_t.w;
        if comp_t > 1e-4 {
            let flight_dir = normalize(sky.flight_dir_and_gamma.xyz);
            let diff_obs = normalize(obs_dir) - flight_dir;
            let sin_half_sq = 0.25 * dot(diff_obs, diff_obs);
            let theta = 2.0 * asin(clamp(sqrt(max(sin_half_sq, 0.0)), 0.0, 1.0));
            let apex_hdr = sky.apex_hdr_and_d_apex.xyz;
            let glare_sigma = mix(0.042, 0.022, comp_t);
            let glare_core = exp(-0.5 * (theta / glare_sigma) * (theta / glare_sigma));
            let glare_halo = 0.20 * exp(-theta / (glare_sigma * 2.8));
            let glare_atten = mix(1.0, 0.65, comp_t);
            let glare = apex_hdr * ((glare_core + glare_halo) * 0.90 * comp_t * glare_atten);
            acc = max(acc, glare);
        }
    }

    return acc;
}

/// Evaluates ONE flat-space unified sky pixel (kept as full-sky reference entrypoint).
fn eval_flat_unified_sky(obs_dir: vec3<f32>) -> vec3<f32> {
    let rd_world = unaberrate_ray_from_rapidity(obs_dir, sky.aber_rapidity_and_beta.xyz);
    let d_sky_sr = select(
        1.0,
        doppler_from_rest_dir(
            rd_world,
            sky.flight_dir_and_gamma.xyz,
            sky.aber_rapidity_and_beta.w,
            sky.flight_dir_and_gamma.w,
        ),
        sky.aber_rapidity_and_beta.w > 1e-5,
    );
    let g_obs = max(sky.visor_grav_and_comp_t.z, 1.0);
    return sample_unified_sky(rd_world, sky_aberration_jacobian(rd_world), obs_dir, d_sky_sr, g_obs, 0.0, true);
}

/// Evaluates ONE curved-spacetime unified sky & compact-object pixel (used by `unified_sky_curved.wgsl`):
/// Returns `xyz = final linear HDR sky/horizon/crust/torus RGB`, `w = exact physical depth in meters`
/// (`>= 1e13` means far plane `depth = 0.0`; `< 1e13` writes foreground Reversed-Z depth!).
fn eval_curved_unified_sky(obs_dir: vec3<f32>, pixel_xy: vec2<f32>) -> vec4<f32> {
    let rd_world = unaberrate_ray_from_rapidity(obs_dir, sky.aber_rapidity_and_beta.xyz);

    if sky.center_unit_and_active.w < 0.5 {
        return vec4<f32>(eval_flat_unified_sky(obs_dir), 1.0e14);
    }

    let metric_r = max(sky.metric_radii_and_kind.x, 1.0);
    let solid_r = max(sky.metric_radii_and_kind.y, 1.0);
    let r_bound = max(sky.metric_radii_and_kind.z, metric_r * 4.0);
    let kind = sky.metric_radii_and_kind.w;

    let ro_world = sky.cam_rel_center_and_dist.xyz;
    let dist_m = max(sky.cam_rel_center_and_dist.w, 1.0);
    let c_unit_world = sky.center_unit_and_active.xyz;
    let visor_tint = sky.mw_vis_tilt_doppler_visor.w;
    let g_obs = max(sky.visor_grav_and_comp_t.z, 1.0);
    let sim_time = sky.time_spin_flags.x;

    let d_sr = select(
        doppler_from_rest_dir(
            rd_world,
            sky.flight_dir_and_gamma.xyz,
            sky.aber_rapidity_and_beta.w,
            sky.flight_dir_and_gamma.w,
        ),
        doppler_from_obs_dir(
            obs_dir,
            sky.flight_dir_and_gamma.xyz,
            sky.aber_rapidity_and_beta.w,
            sky.flight_dir_and_gamma.w,
            sky.apex_hdr_and_d_apex.w,
        ),
        sky.time_spin_flags.z > 0.5,
    );

    let rd_local = normalize(quat_rotate(sky.inv_rot_quat, rd_world));
    let c_unit_local = normalize(quat_rotate(sky.inv_rot_quat, c_unit_world));
    let r_bound_u = r_bound / metric_r;
    let r_solid_u = solid_r / metric_r;
    let dist_u = dist_m / metric_r;

    let t_ca_u = dot(c_unit_local, rd_local) * dist_u;
    let p_ca_u = (rd_local * dot(c_unit_local, rd_local) - c_unit_local) * dist_u;
    let b2 = dot(p_ca_u, p_ca_u);
    let b_u = sqrt(max(b2, 0.0));

    // =========================================================================
    // MODE 0: SPINNING KERR / SCHWARZSCHILD BLACK HOLE (DORMANT OR ACCRETING)
    // Exact Horizon-Penetrating Gullstrand–Painlevé / Kerr–Schild Null Geodesics
    // =========================================================================
    if kind < 0.5 {
        let doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;
        let aber_on = sky.time_spin_flags.z > 0.5;
        let has_disk = sky.disk_and_spin.y > sky.disk_and_spin.x && sky.disk_and_spin.y > metric_r;
        let r_in_rs = max(sky.disk_and_spin.x / metric_r, 1.15);
        let r_out_rs = max(sky.disk_and_spin.y / metric_r, r_in_rs + 0.5);
        let spin = sky.disk_and_spin.z;
        let peak_temp = sky.disk_and_spin.w;

        let weak_b_min = max(select(13.0, 15.0, abs(spin) > 0.05), select(0.0, r_out_rs + 3.0, has_disk));
        let r_rk4 = max(weak_b_min * 2.1, 28.0);
        let cam_pos_u = quat_rotate(sky.inv_rot_quat, ro_world) / metric_r;

        // Exact horizon-penetrating GP / Kerr-Schild observer tetrad blend:
        // - For `dist_u >= 4.0 r_s` (`gp_tetrad_w == 0`): uses `rd_local` (un-aberrated by `rel_state.rapidity`,
        //   matching the exterior sky AND HUD apparent reticle with 0.00 px jump across `r_rk4 = 31.5 r_s`!),
        //   converted into exact GP `q_hat` via `gr_gp_coord_dir_to_q_hat`.
        // - Smooth C1 blend across `4.0 -> 1.8 r_s` into pure singularity-free GP raindrop tetrad (`gp_tetrad_w == 1`)
        //   for `dist_u <= 1.8 r_s` across and inside the Event Horizon `r <= 1.0 r_s`!
        let gp_avail = (sky.gp_local_rapidity_and_active.w > 0.5) && (aber_on || dist_u <= 1.02);
        let gp_tetrad_w = select(0.0, smoothstep(4.0, 1.8, dist_u), gp_avail);
        let use_gp_tetrad = gp_tetrad_w > 1e-4;

        var q_world_cam = rd_world;
        var q_local_cam = rd_local;
        var coord_dir_local = rd_local;
        var gp_loc_rap_used = vec3<f32>(0.0);
        var gp_instant_capture = false;
        // Per-pixel exact total (SR + GR + Kerr) observer sky frequency shift `g_ray_obs = omega_ship / omega_inf`
        var g_ray_obs = select(1.0, max(d_sr * g_obs, 0.001), doppler_on);

        if use_gp_tetrad {
            gp_loc_rap_used = select(vec3<f32>(0.0), sky.gp_local_rapidity_and_active.xyz, aber_on);
            q_world_cam = unaberrate_ray_from_rapidity(obs_dir, gp_loc_rap_used);
            let q_local_gp = normalize(quat_rotate(sky.inv_rot_quat, q_world_cam));
            if gp_tetrad_w < 0.9999 && dist_u > 1.05 {
                let q_local_ext = gr_gp_coord_dir_to_q_hat(cam_pos_u, rd_local, spin);
                q_local_cam = normalize(mix(q_local_ext, q_local_gp, gp_tetrad_w));
            } else {
                q_local_cam = q_local_gp;
            }
            let v_river_cam = gr_gp_river_velocity(cam_pos_u, spin);
            // Conserved Killing energy in local raindrop frame: E_rain = 1 - q_hat · v_river.
            // Inside the horizon (`dist_u < 1.0`), any ray with E_rain <= 0.001 cannot originate
            // from infinity or the exterior accretion disk -> exact 0-step shadow capture!
            let e_rain = 1.0 - dot(q_local_cam, v_river_cam);
            if e_rain <= 0.001 {
                gp_instant_capture = true;
            } else if doppler_on {
                let loc_zeta = length(gp_loc_rap_used);
                var d_loc = 1.0;
                if loc_zeta > 1e-5 {
                    let loc_dir = gp_loc_rap_used / loc_zeta;
                    let loc_beta = tanh(min(loc_zeta, 18.0));
                    let loc_gamma = cosh(min(loc_zeta, 18.0));
                    let loc_d_apex = exp(min(loc_zeta, 18.0));
                    d_loc = doppler_from_obs_dir(obs_dir, loc_dir, loc_beta, loc_gamma, loc_d_apex);
                }
                let g_gp = clamp(d_loc / e_rain, 0.001, 45.0);
                g_ray_obs = mix(g_ray_obs, g_gp, gp_tetrad_w);
            }
            let raw_coord_dir = q_local_cam - v_river_cam;
            if dot(raw_coord_dir, raw_coord_dir) > 1e-8 {
                coord_dir_local = normalize(raw_coord_dir);
            }
        }

        // Exact impact parameters in coordinate space (seamless across `r_rk4` and `weak_b_min`!)
        let t_ca_bh = dot(c_unit_local, coord_dir_local) * dist_u;
        let p_ca_bh = (coord_dir_local * dot(c_unit_local, coord_dir_local) - c_unit_local) * dist_u;
        let b2_bh = dot(p_ca_bh, p_ca_bh);
        let b_bh = sqrt(max(b2_bh, 0.0));

        // Skip expensive 3D volumetric torus sampling when heavily redshifted out of visible light
        let disk_visible = has_disk && (g_ray_obs > 0.05);
        // Inside `weak_b_min` (or inside horizon), ALL 360° of pixels trace exact GP/Kerr RK4 geodesics;
        // everywhere outside -> 0-loop exact finite-distance Schwarzschild deflection!
        let use_rk4 = (dist_u <= weak_b_min) || (t_ca_bh > 0.0 && b_bh <= weak_b_min);

        var disk_accum = vec3<f32>(0.0);
        var disk_trans = 1.0;
        var disk_first_travel_u = 1.0e12;
        var t_entry_m = 0.0;
        var hit_horizon = gp_instant_capture;
        var total_deflect = 0.0;
        var min_r = b_bh;
        var escaped_dir_local = coord_dir_local;

        if hit_horizon {
            // Instant 0-step interior horizon capture (E_inf <= 0)
            min_r = dist_u;
        } else if !use_rk4 {
            escaped_dir_local = weak_field_einstein_deflect_finite(coord_dir_local, p_ca_bh, b_bh, t_ca_bh, dist_u);
            total_deflect = acos(clamp(dot(coord_dir_local, escaped_dir_local), -1.0, 1.0));
        } else {
            var start_pos_u = cam_pos_u;
            var start_q_hat = q_local_cam;
            if dist_u > r_rk4 {
                let half_chord = sqrt(max(r_rk4 * r_rk4 - b2_bh, 0.0));
                let t_shift = max(t_ca_bh - half_chord, 0.0);
                start_pos_u = p_ca_bh + coord_dir_local * (t_shift - t_ca_bh);
                t_entry_m = t_shift * metric_r;
                var start_vel_u = coord_dir_local;
                // Exact analytical entry-leg deflection from `dist_u` -> `r_rk4`
                if b_bh > 1e-4 {
                    let s_cam = sqrt(max(1.0 - b2_bh / (dist_u * dist_u), 0.0));
                    let s_rk4 = sqrt(max(1.0 - b2_bh / (r_rk4 * r_rk4), 0.0));
                    let alpha_in = max(
                        weak_field_tail_angle(r_rk4, b_bh, s_rk4) - weak_field_tail_angle(dist_u, b_bh, s_cam),
                        0.0,
                    );
                    let inward = -p_ca_bh / b_bh;
                    start_vel_u = normalize(coord_dir_local * cos(alpha_in) + inward * sin(alpha_in));
                }
                start_q_hat = gr_gp_coord_dir_to_q_hat(start_pos_u, start_vel_u, spin);
            } else if !use_gp_tetrad {
                start_q_hat = gr_gp_coord_dir_to_q_hat(start_pos_u, coord_dir_local, spin);
            }

            var state: GpGeodesicState;
            state.pos = start_pos_u;
            state.q_hat = start_q_hat;
            min_r = dist_u;
            var r_cur = length(state.pos);
            let r_exit = r_rk4 * 1.04;
            // Below 1.055 r_s (strictly inside prograde photon sphere even at a* = 0.90), any ray
            // moving inward (`dr_ds <= 0`) is guaranteed captured -> 3x faster shadow pixels!
            let r_capture = 1.055;
            var escaped_ok = false;
            var ray_travel_u = 0.0;
            let vol_jitter = gr_interleaved_gradient_noise(pixel_xy);
            let torus_max_y = min(r_out_rs * 0.42, 5.2);
            let torus_dt_cap = select(0.45, 0.32, dist_u < 16.0);
            var last_dr_ds = 0.0;

            for (var step = 0; step < 96; step = step + 1) {
                let prev_pos = state.pos;
                let r_hat_cur = prev_pos / max(r_cur, 1e-4);
                let dr_ds = dot(state.q_hat, r_hat_cur) + sqrt(1.0 / max(r_cur, 0.015));
                last_dr_ds = dr_ds;
                min_r = min(min_r, r_cur);

                // Singularity core (only after step 0 so sitting at r=0.02 r_s floor NEVER cuts to black!)
                // OR confirmed inward plunge into Event Horizon (strictly below photon sphere!)
                if (step > 0 && r_cur <= 0.015) || (r_cur <= r_capture && dr_ds <= 0.0) {
                    hit_horizon = true;
                    break;
                }
                if r_cur > r_exit && dr_ds > 0.0 {
                    escaped_ok = true;
                    break;
                }

                // Horizon-penetrating adaptive GP step:
                // - Inside r < 1.0 r_s: scales with r^(3/2) so Δr ≈ 0.125 r (climbs 0.02 -> 1.0 in ~32 steps!)
                // - Outside r >= 1.0 r_s: smooth O(0.125 r) across photon sphere (zero jaggedness at 1.05 r_s!)
                let ds_inner = select(
                    0.125 * r_cur,
                    0.125 * r_cur * sqrt(max(r_cur, 0.015)),
                    r_cur < 1.0,
                );
                var ds = clamp(ds_inner + 0.075 * max(r_cur - 4.0, 0.0), 0.0003, 5.5);
                let near_torus = disk_visible
                    && (r_cur > r_in_rs * 0.85)
                    && (r_cur < r_out_rs * 1.25)
                    && (abs(prev_pos.y) < torus_max_y + ds);
                if near_torus {
                    ds = min(ds, torus_dt_cap);
                }

                // Exact 4-stage RK4 in strong-field core (r <= 5 r_s), fast 2-stage RK2 outside (2x faster!)
                if r_cur <= 5.0 {
                    state = gr_gp_kerr_rk4_step(state, ds, spin);
                } else {
                    state = gr_gp_kerr_rk2_step(state, ds, spin);
                }
                let seg_vec = state.pos - prev_pos;
                let step_len_u = length(seg_vec);
                let step_dir = select(state.q_hat, seg_vec / step_len_u, step_len_u > 1e-6);
                r_cur = length(state.pos);

                if disk_visible && (min(abs(prev_pos.y), abs(state.pos.y)) < torus_max_y) {
                    let p_sample = mix(prev_pos, state.pos, vol_jitter);
                    let r_cyl_sq = p_sample.x * p_sample.x + p_sample.z * p_sample.z;
                    if r_cyl_sq < r_out_rs * r_out_rs && r_cyl_sq > (r_in_rs * 0.90) * (r_in_rs * 0.90) {
                        let v_sample = eval_volumetric_accretion_sample(
                            p_sample,
                            step_dir,
                            r_in_rs,
                            r_out_rs,
                            spin,
                            peak_temp,
                            sim_time,
                            g_ray_obs,
                            1.0,
                        );
                        let sigma_t = v_sample.a;
                        if sigma_t > 1e-5 {
                            let d_tau = sigma_t * step_len_u;
                            let seg_trans = exp(-d_tau);
                            let int_weight = select(
                                step_len_u * (1.0 - 0.5 * d_tau),
                                (1.0 - seg_trans) / sigma_t,
                                d_tau > 1e-3,
                            );
                            disk_accum += disk_trans * v_sample.rgb * int_weight;
                            disk_trans *= seg_trans;
                            if disk_first_travel_u > 1.0e11 && (1.0 - disk_trans) >= 0.20 {
                                disk_first_travel_u = ray_travel_u + step_len_u * vol_jitter;
                            }
                            if disk_trans < 0.015 {
                                break;
                            }
                        }
                    }
                }
                ray_travel_u += step_len_u;
            }

            // Only mark captured if the ray did not clear the photon sphere (prevents blocky step-limit
            // shadow notches on escaping grazing rays near r = 1.05..1.5 r_s!)
            if !escaped_ok && disk_trans >= 0.015 && (r_cur <= 2.2 || last_dr_ds <= 0.0) {
                hit_horizon = true;
            }

            // Convert final GP photon direction into exact asymptotic coordinate direction + weak-field tail
            let w_exit_raw = state.q_hat - gr_gp_river_velocity(state.pos, spin);
            let w_exit = select(state.q_hat, normalize(w_exit_raw), dot(w_exit_raw, w_exit_raw) > 1e-8);
            escaped_dir_local = select(w_exit, apply_exit_weak_field_tail(state.pos, w_exit), !hit_horizon);
            if !hit_horizon && dist_u > weak_b_min && t_ca_bh > 0.0 {
                let collar_t = smoothstep(weak_b_min - 3.0, weak_b_min, b_bh);
                if collar_t > 1e-4 {
                    let wf_dir = weak_field_einstein_deflect_finite(coord_dir_local, p_ca_bh, b_bh, t_ca_bh, dist_u);
                    escaped_dir_local = normalize(mix(escaped_dir_local, wf_dir, collar_t));
                }
            }
            total_deflect = acos(clamp(dot(coord_dir_local, escaped_dir_local), -1.0, 1.0));
        }

        // Authentic Kerr photon ring: traces rays that orbited the true Kerr photon sphere
        // (`total_deflect > 2.25 rad`), hugging the exact D-shaped Kerr shadow for ANY spin `a*`!
        var ring_col = vec3<f32>(0.0);
        if use_rk4 && !hit_horizon && dist_u > 1.35 && total_deflect > 2.15 {
            let photon_ring_scale = select(0.035, 0.42, has_disk);
            let photon_ring = smoothstep(2.15, 3.05, total_deflect) * photon_ring_scale;
            ring_col = spectral_star_rgb(clamp(12000.0 * g_ray_obs, 2000.0, 50000.0), 1.8) * photon_ring;
        }

        if hit_horizon {
            let out_rgb = (disk_accum + ring_col) * visor_tint;
            let t_depth_m = select(max(dist_m - metric_r, 250.0), 1.0e14, dist_u <= 1.05);
            return vec4<f32>(out_rgb, t_depth_m);
        }

        // Sample the ONE unified sky along the exact curved geodesic direction with exact GP/Kerr shift!
        let lensed_world = normalize(quat_rotate(sky.rot_quat, escaped_dir_local));
        let d_sky_eff = select(1.0, g_ray_obs, doppler_on);
        let d_aber_ext = sky_aberration_jacobian(rd_world);
        let d_aber_bh = select(
            d_aber_ext,
            mix(d_aber_ext, sky_aberration_jacobian_rap(q_world_cam, gp_loc_rap_used), gp_tetrad_w),
            use_gp_tetrad,
        );
        let lensed_sky = sample_unified_sky(lensed_world, d_aber_bh, obs_dir, d_sky_eff, 1.0, total_deflect, dist_u > 1.5);

        var hl_boomerang = vec3<f32>(0.0);
        let hl_strength = sky.headlight_dir_and_intensity.w;
        if use_rk4 && dist_u > 1.35 && hl_strength > 1e-4 {
            let ship_fwd = normalize(sky.headlight_dir_and_intensity.xyz);
            let perp_view = rd_world - c_unit_world * dot(rd_world, c_unit_world);
            let opposite_launch = normalize(c_unit_world - perp_view);
            let beam_on_opposite = pow(smoothstep(0.86, 0.992, dot(opposite_launch, ship_fwd)), 1.8);
            let ring_psf = exp(-pow((min_r - 1.51) / 0.075, 2.0));
            let ring_glow = ring_psf * beam_on_opposite * 1.95;
            let retro_return = smoothstep(0.55, 0.98, dot(lensed_world, -c_unit_world));
            let emit_align = pow(smoothstep(0.86, 0.995, dot(-lensed_world, ship_fwd)), 2.0);
            let loop_gate = smoothstep(2.05, 3.02, total_deflect);
            let resolved_glow = retro_return * emit_align * loop_gate * 1.45;
            hl_boomerang = vec3<f32>(0.92, 0.97, 1.0) * ((ring_glow + resolved_glow) * hl_strength);
        }

        var far_disk_psf = vec3<f32>(0.0);
        if has_disk && t_ca_bh > 0.0 && dist_m > sky.disk_and_spin.y * 4.0 {
            let ang_from_center = b_bh / max(dist_u, 1.0);
            let g_total_psf = clamp(g_ray_obs, 0.02, 15.0);
            let d_aber_obj = sky_aberration_jacobian(rd_world);
            let psf_lum = eval_bh_disk_far_psf(ang_from_center, dist_m, sky.disk_and_spin.y, g_total_psf, d_aber_obj);
            if psf_lum > 0.001 {
                let disk_tint = spectral_star_rgb(clamp(peak_temp * 0.85 * g_total_psf, 1400.0, 60000.0), 1.45);
                far_disk_psf = disk_tint * psf_lum;
            }
        }

        let disk_opacity = 1.0 - disk_trans;
        let out_rgb = (disk_accum + ring_col + hl_boomerang + far_disk_psf) * visor_tint + lensed_sky * disk_trans;
        let exact_disk_depth_m = max(t_entry_m + disk_first_travel_u * metric_r, 250.0);
        let t_depth_m = select(1.0e14, exact_disk_depth_m, disk_opacity > 0.25 && disk_first_travel_u < 1.0e11);
        return vec4<f32>(out_rgb, t_depth_m);
    }

    // =========================================================================
    // MODE 1: NEUTRON STAR / PULSAR (>210° GR SURFACE VISIBILITY + POLAR BEAMS)
    // =========================================================================
    if kind < 1.5 {
        let spin = sky.disk_and_spin.z;
        let surf_temp = sky.disk_and_spin.w;
        let mag_tilt = 0.68;
        let mag_axis = normalize(vec3<f32>(sin(mag_tilt), cos(mag_tilt), 0.0));

        let r_beam_outer = r_bound_u * 0.86;
        let u1_mag = dot(p_ca_u / max(b_u, 1e-4), mag_axis);
        let u2_mag = dot(rd_local, mag_axis);
        let ray_misses_beams = (b_u >= r_beam_outer) || ((u1_mag * u1_mag + u2_mag * u2_mag) < (0.89 * 0.89));
        let weak_b_ns = max(13.0, r_solid_u * 4.0);
        let use_rk4_ns = (dist_u <= r_bound_u && (!ray_misses_beams || b_u <= weak_b_ns))
            || (t_ca_u > 0.0 && (b_u <= weak_b_ns || (!ray_misses_beams && b_u < r_beam_outer)));

        var hit_surface = false;
        var hit_pos = vec3<f32>(0.0);
        var min_r = b_u;
        var travel_u = 0.0;
        var t_entry_m = 0.0;
        var beam_accum = vec3<f32>(0.0);
        var escaped_dir_local = rd_local;

        if !use_rk4_ns {
            escaped_dir_local = weak_field_einstein_deflect_finite(rd_local, p_ca_u, b_u, t_ca_u, dist_u);
        } else {
            let r_rk4 = max(r_bound_u, weak_b_ns * 2.1);
            var start_pos_u = quat_rotate(sky.inv_rot_quat, ro_world) / metric_r;
            var start_vel_u = rd_local;
            if dist_u > r_rk4 {
                let half_chord = sqrt(max(r_rk4 * r_rk4 - b2, 0.0));
                let t_shift = max(t_ca_u - half_chord, 0.0);
                start_pos_u = p_ca_u + rd_local * (t_shift - t_ca_u);
                t_entry_m = t_shift * metric_r;
                if b_u > 1e-4 {
                    let s_cam = sqrt(max(1.0 - b2 / (dist_u * dist_u), 0.0));
                    let s_rk4 = sqrt(max(1.0 - b2 / (r_rk4 * r_rk4), 0.0));
                    let alpha_in = max(
                        weak_field_tail_angle(r_rk4, b_u, s_rk4) - weak_field_tail_angle(dist_u, b_u, s_cam),
                        0.0,
                    );
                    let inward = -p_ca_u / b_u;
                    start_vel_u = normalize(rd_local * cos(alpha_in) + inward * sin(alpha_in));
                }
            }

            var state: GeodesicState;
            state.pos = start_pos_u;
            state.vel = start_vel_u;
            let h_vec = cross(state.pos, state.vel);
            let h2 = dot(h_vec, h_vec);
            var r_cur = length(start_pos_u);
            min_r = r_cur;
            let r_exit = r_rk4 * 1.04;
            let r_beam_inner = r_solid_u * 1.01;
            let r_beam_inner_sq = r_beam_inner * r_beam_inner;
            let r_beam_outer_sq = r_beam_outer * r_beam_outer;
            let inv_beam_scale = 1.0 / max(r_solid_u * 3.2, 1e-4);
            let beam_strength = clamp(0.65 + spin * 1.2, 0.65, 1.75);

            for (var step = 0; step < 96; step = step + 1) {
                let prev_pos = state.pos;
                min_r = min(min_r, r_cur);

                if r_cur <= r_solid_u {
                    hit_surface = true;
                    hit_pos = normalize(prev_pos) * r_solid_u;
                    break;
                }
                if r_cur > r_exit && dot(prev_pos, state.vel) > 0.0 {
                    break;
                }

                let alt_u = max(r_cur - r_solid_u, 0.0);
                let dt_far = 0.08 * max(r_cur - 0.8, 0.35) + 0.14 * max(r_cur - 5.0, 0.0);
                let dt = clamp(min(dt_far, 0.40 * alt_u + 0.0005), 0.0006, 5.5);
                state = gr_rk4_step(state, dt, h2, spin);
                state.vel = normalize(state.vel);
                let r_next = length(state.pos);
                if r_next <= r_solid_u {
                    let t_hit = clamp((r_cur - r_solid_u) / max(r_cur - r_next, 1e-6), 0.0, 1.0);
                    hit_surface = true;
                    hit_pos = normalize(mix(prev_pos, state.pos, t_hit)) * r_solid_u;
                    travel_u += dt * t_hit;
                    min_r = r_solid_u;
                    break;
                }
                travel_u += dt;

                if !ray_misses_beams || b_u <= 10.0 {
                    let p_mid = 0.5 * (prev_pos + state.pos);
                    let r_mid_sq = dot(p_mid, p_mid);
                    if r_mid_sq > r_beam_inner_sq && r_mid_sq < r_beam_outer_sq {
                        let inv_r_mid = inverseSqrt(r_mid_sq);
                        let p_dir = p_mid * inv_r_mid;
                        let pole_align = abs(dot(p_dir, mag_axis));
                        if pole_align > 0.935 {
                            let outer_cone = smoothstep(0.935, 0.992, pole_align);
                            let inner_core = smoothstep(0.982, 0.998, pole_align);
                            let cone = outer_cone * 0.42 + inner_core * 1.35;
                            let r_mid = r_mid_sq * inv_r_mid;
                            let radial_falloff = exp(-(r_mid - r_solid_u) * inv_beam_scale);
                            let edge_taper = smoothstep(r_beam_outer, r_bound_u * 0.28, r_mid);
                            let beam_col = vec3<f32>(0.55, 0.82, 1.65) + vec3<f32>(0.65, 0.80, 1.15) * inner_core;
                            beam_accum += beam_col * (cone * radial_falloff * edge_taper * dt * beam_strength);
                        }
                    }
                }
                r_cur = r_next;
            }
            escaped_dir_local = select(apply_exit_weak_field_tail(state.pos, state.vel), state.vel, hit_surface);
            if !hit_surface {
                // Outside `weak_b_ns`, rays only ran RK4 to integrate the outer polar beam volume;
                // force bit-exact weak-field deflection across beam cone edges + C1 collar into `weak_b_ns`!
                if b_u >= weak_b_ns {
                    escaped_dir_local = weak_field_einstein_deflect_finite(rd_local, p_ca_u, b_u, t_ca_u, dist_u);
                } else if t_ca_u > 0.0 {
                    let collar_t = smoothstep(weak_b_ns - 3.0, weak_b_ns, b_u);
                    if collar_t > 1e-4 {
                        let wf_dir = weak_field_einstein_deflect_finite(rd_local, p_ca_u, b_u, t_ca_u, dist_u);
                        escaped_dir_local = normalize(mix(escaped_dir_local, wf_dir, collar_t));
                    }
                }
            }
        }

        let g_grav_surf = sqrt(max(1.0 - 1.0 / max(r_solid_u, 1.0005), 0.0));
        let grav_fade = smoothstep(0.0, 0.35, g_grav_surf);
        let g_total = clamp(d_sr * g_grav_surf * g_obs, 0.005, 15.0);

        if hit_surface {
            let n_surf = normalize(hit_pos);
            let pole_dot = abs(dot(n_surf, mag_axis));
            let polar_cap = smoothstep(0.76, 0.96, pole_dot);
            let phi_s = atan2(n_surf.z, n_surf.x);
            let crust_n = gr_fbm3(vec3<f32>(cos(phi_s) * 4.2, n_surf.y * 5.0, sin(phi_s) * 4.2));
            let meridian_stripes = 0.5 + 0.5 * sin(phi_s * 3.0 + crust_n * 2.4);
            let t_local = mix(surf_temp * (0.68 + 0.42 * crust_n + 0.18 * meridian_stripes), surf_temp * 3.5, polar_cap);
            let surf_col = spectral_star_rgb(clamp(t_local * g_total, 1200.0, 80000.0), 1.45);
            let limb = 0.62 + 0.38 * abs(dot(n_surf, -escaped_dir_local));
            let surf_lum = mix(72.0, 190.0, polar_cap) * (0.78 + 0.34 * crust_n) * limb * grav_fade;
            let out_rgb = (surf_col * surf_lum + beam_accum * (1.4 * grav_fade)) * visor_tint;
            return vec4<f32>(out_rgb, max(t_entry_m + travel_u * metric_r, 0.25));
        }

        let lensed_world = normalize(quat_rotate(sky.rot_quat, escaped_dir_local));
        let ns_deflect = acos(clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0));
        let d_sky_sr = select(1.0, d_sr, sky.aber_rapidity_and_beta.w > 1e-5);
        let lensed_sky = sample_unified_sky(lensed_world, sky_aberration_jacobian(rd_world), obs_dir, d_sky_sr, g_obs, ns_deflect, true);

        let halo_r = max(min_r - r_solid_u, 0.0) / max(r_solid_u, 1.0);
        let inner_corona = select(0.0, exp(-halo_r * 4.8) * 14.0 * grav_fade, use_rk4_ns);
        let ang_from_center = b_u / max(dist_u, 1.0);
        let d_aber_ns = sky_aberration_jacobian(rd_world);
        let psf_lum = select(0.0, eval_ns_optical_glare(ang_from_center, dist_m, r_solid_u, dist_u, g_total, d_aber_ns) * grav_fade, t_ca_u > 0.0);
        let star_tint = spectral_star_rgb(clamp(surf_temp * g_total, 2000.0, 80000.0), 1.45);
        let glow_rgb = star_tint * (inner_corona + psf_lum) + beam_accum * (1.4 * grav_fade);
        return vec4<f32>(lensed_sky + glow_rgb * visor_tint, 1.0e14);
    }

    // =========================================================================
    // MODE 2: TRAVERSABLE ELLIS-MORRIS-THORNE WORMHOLE
    // =========================================================================
    if dist_u > r_bound_u && (t_ca_u <= 0.0 || b_u >= r_bound_u) {
        return vec4<f32>(eval_flat_unified_sky(obs_dir), 1.0e14);
    }
    let dest_theme = sky.disk_and_spin.w;
    var start_pos_u = quat_rotate(sky.inv_rot_quat, ro_world) / metric_r;
    if dist_u > r_bound_u {
        let half_chord = sqrt(max(r_bound_u * r_bound_u - b2, 0.0));
        let t_shift = max(t_ca_u - half_chord, 0.0);
        start_pos_u = p_ca_u + rd_local * (t_shift - t_ca_u);
    }
    let r0_len = max(length(start_pos_u), 1e-4);
    let e_r = start_pos_u / r0_len;
    let v_perp = rd_local - e_r * dot(rd_local, e_r);
    let v_perp_len = length(v_perp);
    let e_phi = select(vec3<f32>(0.0, 1.0, 0.0), v_perp / v_perp_len, v_perp_len > 1e-6);

    var l = sqrt(max(r0_len * r0_len - 1.0, 0.0));
    let h = clamp(b_u, 0.0, r_bound_u);
    let h2 = h * h;
    var dl = select(-sqrt(max(1.0 - h2 / max(l * l + 1.0, 1.0), 0.0)), sqrt(max(1.0 - h2 / max(l * l + 1.0, 1.0), 0.0)), dot(rd_local, e_r) >= 0.0);
    var phi = 0.0;
    let l_max = sqrt(max(r_bound_u * r_bound_u - 1.0, 1.0)) * 1.05;
    for (var step = 0; step < 64; step = step + 1) {
        if abs(l) > l_max && (l * dl > 0.0) {
            break;
        }
        let r_eff = sqrt(l * l + 1.0);
        let dt = clamp(0.075 * r_eff, 0.03, 0.85);
        let d1 = l * l + 1.0;
        let k1_l = dl;
        let k1_dl = (h2 * l) / (d1 * d1);
        let k1_p = h / d1;
        let l2 = l + 0.5 * dt * k1_l;
        let dl2 = dl + 0.5 * dt * k1_dl;
        let d2 = l2 * l2 + 1.0;
        let k2_l = dl2;
        let k2_dl = (h2 * l2) / (d2 * d2);
        let k2_p = h / d2;
        let l3 = l + 0.5 * dt * k2_l;
        let dl3 = dl + 0.5 * dt * k2_dl;
        let d3 = l3 * l3 + 1.0;
        let k3_l = dl3;
        let k3_dl = (h2 * l3) / (d3 * d3);
        let k3_p = h / d3;
        let l4 = l + dt * k3_l;
        let dl4 = dl + dt * k3_dl;
        let d4 = l4 * l4 + 1.0;
        let k4_l = dl4;
        let k4_dl = (h2 * l4) / (d4 * d4);
        let k4_p = h / d4;
        l += (dt / 6.0) * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l);
        dl += (dt / 6.0) * (k1_dl + 2.0 * k2_dl + 2.0 * k3_dl + k4_dl);
        phi += (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
    }

    let crossed_throat = l < 0.0;
    let exit_dir_local = normalize(e_r * cos(phi) + e_phi * sin(phi));
    let exit_dir_world = normalize(quat_rotate(sky.rot_quat, exit_dir_local));
    let throat_ring = exp(-pow((h - 1.0) / 0.045, 2.0)) * 0.42;
    let ring_tint = select(vec3<f32>(1.0, 0.78, 0.48), vec3<f32>(0.55, 0.82, 1.0), dest_theme > 0.5);

    if crossed_throat {
        let other_sky = sample_lensed_deep_sky(exit_dir_world, dest_theme);
        return vec4<f32>((other_sky + ring_tint * throat_ring) * visor_tint, max(dist_m - metric_r, 0.5));
    }
    let total_deflect = acos(clamp(dot(rd_local, exit_dir_local), -1.0, 1.0));
    let d_sky_sr = select(1.0, d_sr, sky.aber_rapidity_and_beta.w > 1e-5);
    let own_sky = sample_unified_sky(exit_dir_world, sky_aberration_jacobian(rd_world), obs_dir, d_sky_sr, g_obs, total_deflect, false);
    return vec4<f32>(own_sky + ring_tint * throat_ring * visor_tint, 1.0e14);
}
