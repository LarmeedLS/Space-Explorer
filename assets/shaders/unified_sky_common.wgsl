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
    spectral_planck_lut_coords,
    spectral_planck_lut_resolve,
    spectral_lut_star_rgb_from_sample,
    spectral_star_hdr_from_lut,
    spectral_catalog_star_hdr_from_lut,
}
#import space_explorer::cosmic_sky::{
    eval_cosmic_continuum,
    eval_cosmic_continuum_ex,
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
// SPACE-EXPLORER — SINGLE UNIFIED RELATIVISTIC SKY & GEODESIC ENGINE
// =============================================================================
// Renders ONE single universe sky in a single opaque pass:
//   - 24,000 real Hipparcos + 3D Milky Way stars + 4,000 Sgr A* Nuclear Cluster
//     stars with continuous per-frame 3D parallax (`pos_rel - ship_offset_ly`)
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
    // XYZ = ship offset from active `bucket_origin_ly` (live 3D parallax), W = star_exposure [0, 1]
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
    // X = coordinate time (s), Y = axial spin rad/s, Z = aberration_enabled (1/0), W = visor_mode (0/1/2)
    time_spin_flags: vec4<f32>,
    // XYZ = local planetary atmosphere zenith unit vector (`up`), W = local air scattering scale (0.0 in vacuum)
    atmo_up_and_air: vec4<f32>,
    // XYZ = unit direction from host planet toward Sol (`sun_dir`), W = reserved
    atmo_sun_and_pad: vec4<f32>,
    // XYZ = Gullstrand-Painleve local raindrop-frame rapidity (world space), W = GP tetrad active (1.0/0.0)
    gp_local_rapidity_and_active: vec4<f32>,
    // Foreground lensed luminous stars (e.g., Star S2 around Sgr A*, or Sol)
    // XYZ = star position in compact-object local r_s=1 coords, W = physical radius in r_s=1 (0 = inactive)
    fg_star0_pos_and_r: vec4<f32>,
    // RGB = calibrated rest-frame linear HDR tint (visor-matched), A = rest effective temperature (K)
    fg_star0_col_and_temp: vec4<f32>,
    // X = CIE far glare strength, Y = camera-to-star dist in r_s=1, Z = star grav redshift g_emit, W = corona strength
    fg_star0_params: vec4<f32>,
    fg_star1_pos_and_r: vec4<f32>,
    fg_star1_col_and_temp: vec4<f32>,
    fg_star1_params: vec4<f32>,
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
@group(2) @binding(4)
var planck_lut: texture_2d<f32>;

fn sky_sample_planck_lut(temp_k: f32) -> vec4<f32> {
    let cf = spectral_planck_lut_coords(temp_k);
    let idx = i32(cf.x);
    let s0 = textureLoad(planck_lut, vec2<i32>(idx, 0), 0);
    let s1 = textureLoad(planck_lut, vec2<i32>(idx + 1, 0), 0);
    return spectral_planck_lut_resolve(s0, s1, temp_k, cf.y);
}

fn sky_lut_star_rgb(temp_k: f32, sat_boost: f32) -> vec3<f32> {
    return spectral_lut_star_rgb_from_sample(sky_sample_planck_lut(temp_k), temp_k, sat_boost);
}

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

/// Physical directional sunlit/twilight sky luminance along rest-frame ray `dir_world` (0.0 in vacuum).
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
    d_lens_dx: vec3<f32>,
    d_lens_dy: vec3<f32>,
    include_apex_glare: bool,
) -> vec3<f32> {
    let d = normalize(dir_world);
    let beta = sky.aber_rapidity_and_beta.w;
    let doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;
    let has_shift = doppler_on && (beta > 1e-5 || abs(d_sky_sr * g_obs - 1.0) > 1e-4);
    let raw_doppler = select(1.0, max(d_sky_sr * g_obs, 0.0001), has_shift);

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

    // 2. 3-Band Cosmic Continuum (20 K CIB / 48 K Galactic Center CMZ Dust + 2.7255 K CMB + Synchrotron)
    if doppler_on && raw_doppler > 9.5 {
        acc += eval_cosmic_continuum_ex(d, raw_doppler, cmb_visor_scale, sky.mw_center_and_bulge.w);
    }

    // 2b. Extreme-gamma (> 120) forward optical diffraction glare for the relativistic CMB apex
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

    let star_gain = star_visor_tint * star_exposure;
    // Fast-path early-out: skips ALL storage-buffer star loops across the pitch-black redshifted sky
    // (when even the hottest 50,000 K O-star drops below 300 K infrared) and inside bright daytime skies.
    if star_gain < 1e-4 || (has_shift && raw_doppler * 50000.0 <= 300.0) {
        return acc;
    }

    // 3. Exact hardware screen-space Jacobian (`dpdx`/`dpdy`) anisotropic star AA:
    //    Maps each catalog star's tangent offset `diff = d - n0` directly into exact screen pixels
    //    `(px_x, px_y)` using the true 2x2 lensing Jacobian in scale-invariant pixel-ratio units
    //    so `g_det` and `demag_atten` remain exact across 1x..500x optical zoom without underflow.
    let optical_zoom = max(abs(view.clip_from_view[1][1]) * 0.41421356, 1.0);
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    // Match `starfield.wgsl` bit-for-bit across all 4 (Aberration x Doppler) toggle states,
    // and include GR gravitational sky compression (`g_grav > 1`) near compact-object horizons
    // so packed stars inside the overhead escape cone stay crisp pinpoints instead of overlapping blobs.
    let aber_zeta = length(sky.aber_rapidity_and_beta.xyz);
    let ln_gamma_aber = select(
        0.0,
        max(aber_zeta - 0.6931472 + log(1.0 + exp(-2.0 * aber_zeta)), 0.0),
        sky.time_spin_flags.z > 0.5 && aber_zeta > 1e-4,
    );
    let grav_compress = max(sky.visor_grav_and_comp_t.z, 1.0);
    let ln_grav = log(grav_compress);
    let size_comp = clamp(1.0 / (1.0 + 0.085 * ln_gamma_aber + 0.35 * ln_grav), 0.38, 1.0);

    let dx_len_raw = length(d_lens_dx);
    let dy_len_raw = length(d_lens_dy);
    let raw_max_step = max(dx_len_raw, dy_len_raw);
    let safe_d_aber = max(d_aber, 1e-4);
    // Normalize derivatives by BOTH SR aberration Jacobian `d_aber` AND `optical_zoom` so
    // `lens_step` measures PURE gravitational lensing compression (strictly invariant to ship
    // Lorentz factor gamma AND optical telephoto zoom 1x..500x). Prevents Einstein-ring star
    // arcs from shrinking, dimming, or disappearing when zooming in!
    let lens_step = (raw_max_step * optical_zoom) / safe_d_aber;
    let has_valid_deriv = (dx_len_raw > 1e-8) && (dy_len_raw > 1e-8);
    let has_jacobian = has_valid_deriv && (lens_step < 0.08);
    let j_scale = select(1.0, min(1.0, 0.0135 / max(lens_step, 1e-8)), has_jacobian);
    let px_scale = px_per_rad / safe_d_aber;
    let jx_n = d_lens_dx * (j_scale * px_scale);
    let jy_n = d_lens_dy * (j_scale * px_scale);
    let g_xx = dot(jx_n, jx_n);
    let g_xy = dot(jx_n, jy_n);
    let g_yy = dot(jy_n, jy_n);
    let use_aniso_aa = has_jacobian && (g_xx + g_yy > 1e-8);
    // Exact Liouville flux conservation in pure lensing pixel-ratio units (~1.0 on flat sky at any gamma/zoom):
    let cos_cam = max((view.clip_from_world * vec4<f32>(normalize(obs_dir), 0.0)).w, 0.15);
    let obs_solid_n = cos_cam * cos_cam * cos_cam;
    let raw_solid_n = length(cross(d_lens_dx * px_scale, d_lens_dy * px_scale));
    let px_solid_n = select(obs_solid_n, max(raw_solid_n, 1e-6), has_valid_deriv);
    let demag_atten = select(
        1.0,
        clamp(obs_solid_n / px_solid_n, 0.001, 1.0),
        has_valid_deriv,
    );
    // Smoothly fade extreme gravitational-lensing sub-pixel compression (`lens_step > 0.008 rad/px`)
    // into the continuous photon ring / far PSF without ever dimming flat-sky high-gamma stars.
    let rim_fade = select(1.0, smoothstep(0.025, 0.008, lens_step), has_valid_deriv);

    let cell_idx = star_dir_to_cube_cell_idx(d);
    let cell = star_cells[cell_idx];
    let ship_off = sky.ship_offset_and_exposure.xyz;
    if cell.count > 0u && rim_fade > 1e-4 {
        // Exact conservative angular rejection bound before per-star transcendentals & 2x2 Woodbury math:
        // Maximum possible natural star disk radius from `apparent_mag_to_brightness_and_ang_rad` is
        // `0.00228 < 0.0024 rad`, and `lambda_max(s2 * I + p2 * J J^T) <= s2 + 1.96 * (g_xx + g_yy)`.
        // Bright/beamed stars (`peak_c > 1.6`) smoothly expand a circular Airy micro-halo up to 2.5x
        // core radius (`dist_sq < 6.25`), so we keep a tight core bound and exact 6.25x halo bound.
        let max_nat_px = (0.0024 * size_comp / optical_zoom) * px_per_rad;
        let max_diff_n_sq = max_nat_px * max_nat_px + 2.0 * (g_xx + g_yy);
        let core_reject_sq = select(
            0.016 * 0.016,
            max_diff_n_sq / max(px_scale * px_scale, 1e-8),
            use_aniso_aa,
        );
        let halo_reject_sq = core_reject_sq * 6.25;
        for (var k = 0u; k < cell.count; k = k + 1u) {
            let pos_mag = star_entries[cell.start + k].pos_rel_and_mag;
            // Live per-frame 3D parallax direction with fast pre-transcendental angular cull
            let delta_ly = pos_mag.xyz - ship_off;
            let dist_sq_ly = max(dot(delta_ly, delta_ly), 1e-8);
            let inv_dist_ly = inverseSqrt(dist_sq_ly);
            let n0 = delta_ly * inv_dist_ly;
            let diff = d - n0;
            let diff_sq = dot(diff, diff);
            if diff_sq > halo_reject_sq {
                continue;
            }
            // Exact 1/d^2 Pogson apparent magnitude only for stars within pixel influence radius
            let dist_ly = max(dist_sq_ly * inv_dist_ly, 1e-4);
            let v_mag = pos_mag.w + 1.50514998 * log2(max(dist_ly, 0.0005)) - 7.5671019;
            let mag_props = apparent_mag_to_brightness_and_ang_rad(v_mag);
            let raw_brightness = mag_props.x;
            if raw_brightness < 0.002 {
                continue;
            }
            if diff_sq > core_reject_sq && !has_shift && raw_brightness < 1.6 {
                continue;
            }
            let brightness = raw_brightness * smoothstep(0.002, 0.015, raw_brightness);
            // Unresolved distant stars keep a constant screen-space diffraction PSF across 1x..500x zoom
            let natural_rad = (mag_props.y * size_comp) / optical_zoom;
            let natural_px = natural_rad * px_per_rad;
            var dist_sq = 10.0;
            var inv_det_a = 1.0;
            var s2 = 1.0;
            var clamped_px = 1.45;
            if use_aniso_aa {
                if dot(d, n0) > 0.9 {
                    // Exact roll-invariant 2x2 Woodbury Gaussian convolution of the source star disk
                    // (`s2 = natural_px^2`) with the screen-space anti-aliasing PSF (`p2 = 1.40^2`):
                    //   Sigma = s2 * I + p2 * (J J^T),  A = s2 * I + p2 * (J^T J)
                    //   dist_sq = (|diff_n|^2 - p2 * r^T A^-1 r) / s2
                    // 100% invariant to camera roll, gamma, and zoom, and singularity-free on Einstein rings.
                    let diff_n = diff * px_scale;
                    let r_x = dot(diff_n, jx_n);
                    let r_y = dot(diff_n, jy_n);
                    s2 = max(natural_px * natural_px, 1e-6);
                    let p_aa = mix(1.40, 1.05, smoothstep(1.2, 4.0, grav_compress));
                    let p2 = p_aa * p_aa;
                    let a_xx = s2 + p2 * g_xx;
                    let a_xy = p2 * g_xy;
                    let a_yy = s2 + p2 * g_yy;
                    let det_a = max(a_xx * a_yy - a_xy * a_xy, 1e-12);
                    inv_det_a = 1.0 / det_a;
                    let q_r = (a_yy * r_x * r_x - 2.0 * a_xy * r_x * r_y + a_xx * r_y * r_y) * inv_det_a;
                    dist_sq = max(dot(diff_n, diff_n) - p2 * q_r, 0.0) / s2;
                }
            } else {
                clamped_px = max(natural_px, 1.45);
                let ang_rad_eff = clamp((clamped_px / px_per_rad) * d_aber, 1e-8, 0.015);
                dist_sq = diff_sq / (ang_rad_eff * ang_rad_eff);
            }
            if dist_sq < 6.25 {
                if dist_sq >= 1.0 && !has_shift && brightness < 1.6 {
                    continue;
                }
                let aa_flux = select(
                    pow(clamp(natural_px / clamped_px, 0.05, 1.0), 1.55),
                    pow(clamp(s2 * sqrt(inv_det_a), 0.0025, 1.0), 0.775) * demag_atten * rim_fade,
                    use_aniso_aa,
                );
                let col_temp = star_entries[cell.start + k].color_and_temp;
                var col = col_temp.rgb;
                var star_beam = 1.0;
                if has_shift {
                    let s_rest = sky_sample_planck_lut(col_temp.a);
                    let s_eff = sky_sample_planck_lut(max(raw_doppler, 0.0) * col_temp.a);
                    let spec = spectral_catalog_star_hdr_from_lut(col, col_temp.a, raw_doppler, s_rest, s_eff);
                    col = spec.rgb;
                    star_beam = spec.a;
                }
                if star_beam > 1e-5 {
                    let raw_star_hdr = col * (star_gain * star_beam * brightness * aa_flux);
                    let peak_c = max(max(raw_star_hdr.r, raw_star_hdr.g), raw_star_hdr.b);
                    // Dampen overlapping 2.5x Airy halos under dense gravitational sky compression
                    // near Black Hole horizons (`grav_compress > 1.15`) while keeping flat-sky halos intact.
                    let grav_halo_damp = clamp(1.0 / (1.0 + 0.65 * max(grav_compress - 1.15, 0.0)), 0.18, 1.0);
                    let halo_u = smoothstep(1.6, 12.0, peak_c) * grav_halo_damp;
                    let max_r = 1.0 + 1.5 * halo_u;
                    let max_dist_sq = max_r * max_r;
                    if dist_sq < max_dist_sq {
                        let star_hdr = select(
                            raw_star_hdr,
                            raw_star_hdr * (24.0 / (24.0 + peak_c)),
                            peak_c > 1e-5,
                        );
                        // Smooth, tight optical PSF (`exp(-4.6 * dist_sq)`) eliminates hard polka-dot
                        // borders on gravitationally beamed stars so close pairs blend naturally.
                        let core = select(
                            0.0,
                            exp(-4.6 * dist_sq) * smoothstep(1.0, 0.12, dist_sq),
                            dist_sq < 1.0,
                        );
                        let halo = halo_u * 0.14 * exp(-1.15 * dist_sq)
                            * smoothstep(max_dist_sq, 0.25, dist_sq);
                        acc += star_hdr * (core + halo);
                    }
                }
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
    // in r_s = 1 (M = 0.5, a = 0.5 * spin) units.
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

    // Exact Bardeen-Press-Teukolsky (1972) Kerr ZAMO circular orbital speed + equatorial lapse.
    let r_sph = max(length(p_rs), 1.005);
    let r2_s = r_sph * r_sph;
    let delta_s = max(r2_s - r_sph + a2, 0.005);
    let zamo_num = (r2_s - 2.0 * a_kerr * sqrt(0.5 * r_sph) + a2) * sqrt(0.5 / r_sph);
    let zamo_den = sqrt(delta_s) * (pow(r_sph, 1.5) + a_kerr * sqrt_m);
    let beta_orb = clamp(zamo_num / max(zamo_den, 1e-4), 0.0, 0.72);
    let gamma_orb = 1.0 / sqrt(max(1.0 - beta_orb * beta_orb, 0.05));
    // Exact right-handed prograde tangent around local +Y spin axis: (+Y) x p = (+p.z, 0, -p.x),
    // matching Kerr frame-dragging swirl AND visual spiral arm rotation.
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

    let bb_col = sky_lut_star_rgb(t_obs, 1.45);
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
    // True observed screen radius in pixels after SR aberration compression (`ang_disk / d_aber`).
    let disk_px = (ang_disk / safe_aber) * px_per_rad;
    // ONLY apply far-field PSF / relativistic beacon glare once the disk compresses below ~7 px.
    // When Sgr A* is resolved on screen (`disk_px >= 7 px`), show the sharp RK4 accretion disk & shadow
    // cleanly without any white fog veil covering it.
    let far_t = smoothstep(7.0, 2.2, disk_px);
    if far_t <= 1e-4 {
        return 0.0;
    }
    // Rest-frame angular radius corresponding to a crisp 1.45-pixel screen PSF
    let psf_rad = (1.45 / px_per_rad) * safe_aber;
    let psf_u = ang_from_center / max(psf_rad, 1e-7);

    // Physical relativistic beaming (`I_obs ~ g^3`): when accelerating toward Sgr A*,
    // aberration shrinks its angular diameter while relativistic beaming dramatically boosts its brightness.
    let doppler_beam = clamp(g_total * g_total * g_total, 0.0, 48.0);
    let theta_eff = (0.28 * r_out_m) / max(dist_m, 1.0);
    let solid_angle_ratio = 2.75 * (theta_eff / max(psf_rad, 1e-7)) * (theta_eff / max(psf_rad, 1e-7));
    let intensity = clamp(12.0 * pow(max(solid_angle_ratio, 1e-10), 0.55), 0.0, 20.0);

    var lum = 0.0;
    if psf_u < 1.45 {
        let psf = exp(-2.75 * psf_u * psf_u) * smoothstep(1.45, 0.18, psf_u);
        lum += psf * intensity;
    }
    // Tight star-like blueshifted diffraction shimmer only when sub-resolved (`far_t > 0`) & blueshifted;
    // scaled by `1 / optical_zoom` with a cubic outer taper so telephoto zoom never inflates a white veil.
    let beam_glare_gate = smoothstep(1.45, 3.2, g_total);
    if beam_glare_gate > 1e-4 {
        let optical_zoom = max(abs(view.clip_from_view[1][1]) * 0.41421356, 1.0);
        let obs_ang = ang_from_center / safe_aber;
        let glare_bound = 0.015 / optical_zoom;
        if obs_ang < glare_bound {
            let u_g = obs_ang / (0.0018 / optical_zoom);
            let edge_t = smoothstep(glare_bound, 0.0, obs_ang);
            let edge_fade = edge_t * edge_t * edge_t;
            let cie_veil = 1.0 / pow(1.0 + u_g * u_g, 1.65);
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
/// singularity looking straight away from the compact object.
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
    // Exact cancellation-free integral `(1 + cos_cam)^2 * (2 - cos_cam) / (2 * b_u)` for ALL 360°.
    var first_order = 0.0;
    if cos_cam >= 0.0 {
        let one_plus = 1.0 + cos_cam;
        first_order = 0.5 * one_plus * one_plus * (2.0 - cos_cam) / max(b_u, 1e-4);
    } else {
        first_order = weak_field_tail_angle(dist_u, b_u, -cos_cam);
    }
    let half_w = 0.5 * (1.0 + cos_cam);
    // Exact 2nd-order Schwarzschild deflection in Euclidean impact parameter `b_u` (`15*pi/16 + 1.0 ≈ 3.95`):
    // matches GP/Kerr RK2 geodesics to < 0.5 px across the entire b = 10.20 r_s collar.
    let second_order = (3.95 / max(b_u * b_u, 1.0)) * half_w * half_w;
    let alpha = min(first_order + second_order, 1.2);
    if alpha < 1e-6 {
        return rd_local;
    }
    let inward_dir = -p_ca_u / b_u;
    return normalize(rd_local * cos(alpha) + inward_dir * sin(alpha));
}

/// Applies exact analytical weak-field Schwarzschild deflection tail from finite radius `r_exit`
/// out to infinity along escaping geodesic `(pos, vel)`, matching `gr_geodesic_accel` bit-for-bit.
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

// =============================================================================
// CURVED-GEODESIC FOREGROUND STAR LENSING (STAR S2, SOL)
// =============================================================================

/// Matches `sun.wgsl`'s `eval_sol_spectral_hdr` 1:1 so foreground lensed stars hand off
/// seamlessly between flat-space `sun.wgsl` and curved-geodesic `unified_sky_curved.wgsl`.
fn eval_curved_star_spectral_hdr(
    base_hdr: vec3<f32>,
    visor_mode: f32,
    rest_temp_k: f32,
    d_pixel: f32,
) -> vec3<f32> {
    let ceiling_mult = select(2.6, 2.2, visor_mode > 1.5);
    let min_ceiling = select(select(48.0, 14.0, visor_mode > 0.5), 6.5, visor_mode > 1.5);
    let s_rest = sky_sample_planck_lut(rest_temp_k);
    let s_eff = sky_sample_planck_lut(max(d_pixel, 0.0) * rest_temp_k);
    return spectral_star_hdr_from_lut(base_hdr, visor_mode, rest_temp_k, d_pixel, s_rest, s_eff, ceiling_mult, min_ceiling);
}

/// Evaluates ONE gravitationally-lensed foreground star along straight ray segment `(ray_orig_u, ray_dir_u)`
/// in compact-object local `r_s = 1` coordinates.
/// Returns `vec4<f32>(hdr_rgb, opacity)` where `opacity = 1.0` on a resolved opaque photosphere hit
/// and `0.0` on additive Nyquist PSF / CIE optical diffraction glare / corona glow.
fn eval_curved_fg_star_on_ray(
    ray_orig_u: vec3<f32>,
    ray_dir_u: vec3<f32>,
    ray_travel_prefix_u: f32,
    max_proj_u: f32,
    star_pos_r: vec4<f32>,
    star_col_temp: vec4<f32>,
    star_params: vec4<f32>,
    g_obs_ray: f32,
    d_aber: f32,
    total_deflect: f32,
    doppler_on: bool,
    visor_mode: f32,
) -> vec4<f32> {
    let star_r_u = star_pos_r.w;
    if star_r_u <= 0.0 {
        return vec4<f32>(0.0);
    }
    let to_star = star_pos_r.xyz - ray_orig_u;
    let proj = dot(to_star, ray_dir_u);
    if proj <= 0.0 || proj > max_proj_u {
        return vec4<f32>(0.0);
    }
    let total_proj_u = ray_travel_prefix_u + proj;
    let perp = to_star - ray_dir_u * proj;
    let perp_len = length(perp);
    let dist_u = sqrt(max(total_proj_u * total_proj_u + perp_len * perp_len, 1e-12));
    let psi = atan2(perp_len, max(total_proj_u, 1e-6));

    let sin_star = clamp(star_r_u / dist_u, 0.0, 0.999999);
    let star_ang_rad = asin(sin_star);
    let hit_disk = (perp_len <= star_r_u) && (dist_u > star_r_u);

    let optical_zoom = max(abs(view.clip_from_view[1][1]) * 0.41421356, 1.0);
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let safe_aber = max(d_aber, 1e-4);
    let star_cam_dist_u = max(star_params.y, 1e-4);
    let dist_ratio = clamp(star_cam_dist_u / dist_u, 0.5, 25.0);
    let lens_expand = 1.0 + 1.25 * smoothstep(0.45, 2.8, total_deflect);

    // Match `sun.wgsl` 1:1 across 1x..500x optical zoom: scale unresolved far-star PSF and corneal
    // glare veil by `1 / optical_zoom` with a cubic outer taper so zoomed stars stay crisp pinpoints
    // with zero outer glow ring and zero pop when handing off to `sun.wgsl`.
    let apparent_rad_obs = (star_r_u / star_cam_dist_u) / safe_aber;
    let far_t = 1.0 - smoothstep(0.0009 / optical_zoom, 0.0028 / optical_zoom, apparent_rad_obs);
    let psf_rad_obs = max(0.00145 / optical_zoom, 1.45 / px_per_rad);
    let psf_rad_src = clamp(psf_rad_obs * safe_aber * dist_ratio * lens_expand, 1e-7, 0.25);

    var core_psf = 0.0;
    let psf_u = psi / psf_rad_src;
    if psf_u < 1.45 {
        core_psf = (exp(-2.85 * psf_u * psf_u) * smoothstep(1.45, 0.15, psf_u)) / lens_expand;
    }

    let glare_amp = star_params.x;
    var optical_glare = 0.0;
    if glare_amp > 0.001 {
        let veil_span_obs = 0.020 / optical_zoom;
        let glare_bound_obs = min(max(apparent_rad_obs + veil_span_obs, apparent_rad_obs * 1.45), 0.14);
        let glare_bound_src = clamp(glare_bound_obs * safe_aber * dist_ratio, 1e-6, 0.65);
        if psi < glare_bound_src {
            let limb_psi = max(psi - star_ang_rad * 0.96, 0.0);
            let limb_span = max(glare_bound_src - star_ang_rad * 0.96, 1e-5 * safe_aber * dist_ratio);
            let edge_t = smoothstep(limb_span, 0.0, limb_psi);
            let edge_fade = edge_t * edge_t * edge_t;
            let theta0 = max(0.0016 / optical_zoom, (apparent_rad_obs * 0.10) / sqrt(optical_zoom))
                * safe_aber
                * dist_ratio;
            let u_g = limb_psi / max(theta0, 1e-7);
            let cie_veil = 1.0 / pow(1.0 + u_g * u_g, 2.0);
            let close_atten = mix(0.16, 0.08, smoothstep(0.003, 0.025, apparent_rad_obs));
            optical_glare = (cie_veil * (close_atten * glare_amp) * edge_fade) / lens_expand;
        }
    }

    let corona_str = star_params.w;
    var corona_glow = 0.0;
    if corona_str > 0.001 && !hit_disk && psi < star_ang_rad * 1.45 && star_ang_rad > 0.001 {
        let d_limb = max((perp_len / max(star_r_u, 1e-6)) - 1.0, 0.0);
        let edge_f = smoothstep(0.35, 0.05, d_limb);
        corona_glow = exp(-8.5 * d_limb) * edge_f * corona_str * 0.45;
    }

    let psf_contrib = core_psf * far_t + optical_glare + corona_glow;
    if !hit_disk && psf_contrib <= 0.00001 {
        return vec4<f32>(0.0);
    }

    let r_norm_disk = clamp(perp_len / max(star_r_u, 1e-6), 0.0, 1.0);
    let ndotv = sqrt(max(1.0 - r_norm_disk * r_norm_disk, 0.0));
    let limb_dark = 0.58 + 0.42 * pow(ndotv, 0.45);

    let g_emit = select(1.0, max(star_params.z, 1e-4), doppler_on);
    let d_pixel = select(1.0, clamp(g_obs_ray * g_emit, 1e-4, 45.0), doppler_on);
    let star_hdr = eval_curved_star_spectral_hdr(star_col_temp.rgb, visor_mode, star_col_temp.a, d_pixel);

    let detail = select(psf_contrib, max(limb_dark, psf_contrib), hit_disk);
    let opacity = select(0.0, 1.0, hit_disk);
    return vec4<f32>(star_hdr * detail, opacity);
}

/// Evaluates both foreground lensed star slots (`fg_star0`, `fg_star1`) on a ray segment.
fn eval_curved_fg_stars_both(
    ray_orig_u: vec3<f32>,
    ray_dir_u: vec3<f32>,
    ray_travel_prefix_u: f32,
    max_proj_u: f32,
    g_obs_ray: f32,
    d_aber: f32,
    total_deflect: f32,
    doppler_on: bool,
    visor_mode: f32,
) -> vec4<f32> {
    var acc_rgb = vec3<f32>(0.0);
    var acc_op = 0.0;
    if sky.fg_star0_pos_and_r.w > 0.0 {
        let s0 = eval_curved_fg_star_on_ray(
            ray_orig_u,
            ray_dir_u,
            ray_travel_prefix_u,
            max_proj_u,
            sky.fg_star0_pos_and_r,
            sky.fg_star0_col_and_temp,
            sky.fg_star0_params,
            g_obs_ray,
            d_aber,
            total_deflect,
            doppler_on,
            visor_mode,
        );
        acc_rgb += s0.rgb;
        acc_op = max(acc_op, s0.a);
    }
    if sky.fg_star1_pos_and_r.w > 0.0 {
        let s1 = eval_curved_fg_star_on_ray(
            ray_orig_u,
            ray_dir_u,
            ray_travel_prefix_u,
            max_proj_u,
            sky.fg_star1_pos_and_r,
            sky.fg_star1_col_and_temp,
            sky.fg_star1_params,
            g_obs_ray,
            d_aber,
            total_deflect,
            doppler_on,
            visor_mode,
        );
        acc_rgb += s1.rgb;
        acc_op = max(acc_op, s1.a);
    }
    return vec4<f32>(acc_rgb, acc_op);
}

/// Fast 3-FLOP segment-sphere intersection inside the RK4 geodesic loop — ONLY invoked when a
/// foreground star physically sits inside `r_exit` (e.g., lowered custom `c` expanding `r_s`).
fn eval_curved_fg_star_in_rk4_seg(
    prev_pos: vec3<f32>,
    seg_dir: vec3<f32>,
    step_len_u: f32,
    star_pos_r: vec4<f32>,
    star_col_temp: vec4<f32>,
    star_params: vec4<f32>,
    g_obs_ray: f32,
    doppler_on: bool,
    visor_mode: f32,
) -> vec4<f32> {
    let s_r = star_pos_r.w;
    let to_s = star_pos_r.xyz - prev_pos;
    let t_seg = clamp(dot(to_s, seg_dir), 0.0, step_len_u);
    let closest = prev_pos + seg_dir * t_seg;
    let diff = closest - star_pos_r.xyz;
    let d_sq = dot(diff, diff);
    if d_sq > s_r * s_r {
        return vec4<f32>(0.0);
    }
    let r_norm = clamp(sqrt(max(d_sq, 0.0)) / max(s_r, 1e-6), 0.0, 1.0);
    let ndotv = sqrt(max(1.0 - r_norm * r_norm, 0.0));
    let limb_dark = 0.58 + 0.42 * pow(ndotv, 0.45);
    let g_emit = select(1.0, max(star_params.z, 1e-4), doppler_on);
    let d_pixel = select(1.0, clamp(g_obs_ray * g_emit, 1e-4, 45.0), doppler_on);
    let star_hdr = eval_curved_star_spectral_hdr(star_col_temp.rgb, visor_mode, star_col_temp.a, d_pixel);
    return vec4<f32>(star_hdr * limb_dark, 1.0);
}

/// Evaluates ONLY the flat-space diffuse Milky Way + 3-band Cosmic Continuum (20 K Red Dust CIB +
/// 2.7255 K CMB + Synchrotron Radio + extreme-gamma optical glare) with ZERO per-pixel star storage
/// loops — used by `unified_sky_flat.wgsl` alongside crisp `starfield.wgsl` pinpoint stars.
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

    if doppler_on && raw_doppler > 9.5 {
        acc += eval_cosmic_continuum_ex(
            rd_world,
            raw_doppler,
            cmb_visor_scale,
            sky.mw_center_and_bulge.w,
        );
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
    return sample_unified_sky(rd_world, sky_aberration_jacobian(rd_world), obs_dir, d_sky_sr, g_obs, vec3<f32>(0.0), vec3<f32>(0.0), true);
}

/// Evaluates ONE curved-spacetime unified sky & compact-object pixel (used by `unified_sky_curved.wgsl`):
/// Returns `xyz = final linear HDR sky/horizon/crust/torus RGB`, `w = exact physical depth in meters`
/// (`>= 1e13` means far plane `depth = 0.0`; `< 1e13` writes foreground Reversed-Z depth).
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
        //   matching the exterior sky AND HUD apparent reticle with 0.00 px jump across `r_rk4 = 31.5 r_s`),
        //   converted into exact GP `q_hat` via `gr_gp_coord_dir_to_q_hat`.
        // - With aberration enabled: smooth C1 blend across `4.0 -> 1.8 r_s` into the singularity-free GP raindrop
        //   tetrad (`gp_tetrad_w == 1`) across and inside the Event Horizon `r <= 1.0 r_s`.
        // - With aberration disabled (`F4` off): smooth C1 blend across `2.4 -> 1.06 r_s` into the horizon-penetrating
        //   GP frame before `r = 1.0 r_s` so crossing the horizon never exhibits a discontinuous frame snap.
        let gp_active = sky.gp_local_rapidity_and_active.w > 0.5;
        let gp_tetrad_w = select(
            0.0,
            select(smoothstep(2.4, 1.06, dist_u), smoothstep(4.0, 1.8, dist_u), aber_on),
            gp_active,
        );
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
            // from infinity or the exterior accretion disk -> exact 0-step shadow capture.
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

        // Exact impact parameters in coordinate space (seamless across `r_rk4` and `weak_b_min`)
        let t_ca_bh = dot(c_unit_local, coord_dir_local) * dist_u;
        let p_ca_bh = (coord_dir_local * dot(c_unit_local, coord_dir_local) - c_unit_local) * dist_u;
        let b2_bh = dot(p_ca_bh, p_ca_bh);
        let b_bh = sqrt(max(b2_bh, 0.0));

        // Skip expensive 3D volumetric torus sampling only once deeply redshifted out of visible light
        // (`g_ray_obs <= 0.015`, where even 50,000 K plasma drops below 750 K) so receding at high gamma
        // never introduces a sharp brightness or step-count dent on the horizon rim.
        let disk_visible = has_disk && (g_ray_obs > 0.015);
        // When receding from a Black Hole at extreme Lorentz factor (`γ > 100`, `g_ray_obs <= 0.005`),
        // SR aberration expands its distant `15 r_s` lensing halo across the entire rear viewport even
        // while Doppler shift pushes the disk, photon ring, stars, and Milky Way below 250 K pitch-black
        // radio. Skip full Kerr RK4 on those invisible rear pixels and tighten the RK4 collar while the
        // accretion disk is redshifted out (`0.005 < g_ray_obs <= 0.015`).
        let deep_redshift_black = doppler_on && (g_ray_obs <= 0.005) && (dist_u > 4.0);
        let rk4_b_min = select(weak_b_min, min(weak_b_min, 8.0), has_disk && !disk_visible && dist_u > 18.0);
        let rk4_r_entry = select(r_rk4, max(rk4_b_min * 2.1, 18.0), has_disk && !disk_visible && dist_u > 18.0);
        // Inside `rk4_b_min` (or inside horizon), ALL 360° of pixels trace exact GP/Kerr RK4 geodesics;
        // everywhere outside -> 0-loop exact finite-distance Schwarzschild deflection.
        let use_rk4 = !deep_redshift_black && ((dist_u <= rk4_b_min) || (t_ca_bh > 0.0 && b_bh <= rk4_b_min));
        let visor_mode_bh = sky.time_spin_flags.w;
        let has_fg_stars = (sky.fg_star0_pos_and_r.w > 0.0) || (sky.fg_star1_pos_and_r.w > 0.0);
        let d_aber_ext_bh = sky_aberration_jacobian(rd_world);
        let d_aber_bh = select(
            d_aber_ext_bh,
            mix(d_aber_ext_bh, sky_aberration_jacobian_rap(q_world_cam, gp_loc_rap_used), gp_tetrad_w),
            use_gp_tetrad,
        );

        var t_entry_u = 0.0;
        if use_rk4 && dist_u > rk4_r_entry {
            let half_chord_pre = sqrt(max(rk4_r_entry * rk4_r_entry - b2_bh, 0.0));
            t_entry_u = max(t_ca_bh - half_chord_pre, 0.0);
        }
        // Check foreground stars sitting strictly IN FRONT of the Black Hole / RK4 sphere
        let t_front_limit = select(max(t_ca_bh, 0.0), t_entry_u, use_rk4);
        var fg_pre = vec4<f32>(0.0);
        var fg_pre_hit = false;
        var fg_pre_out = vec4<f32>(0.0);
        if has_fg_stars && t_front_limit > 0.0 {
            fg_pre = eval_curved_fg_stars_both(
                cam_pos_u,
                coord_dir_local,
                0.0,
                t_front_limit,
                g_ray_obs,
                d_aber_bh,
                0.0,
                doppler_on,
                visor_mode_bh,
            );
            if fg_pre.a > 0.5 {
                let s0_proj = dot(sky.fg_star0_pos_and_r.xyz - cam_pos_u, coord_dir_local);
                let s1_proj = dot(sky.fg_star1_pos_and_r.xyz - cam_pos_u, coord_dir_local);
                let front_proj_u = select(s0_proj, min(s0_proj, s1_proj), sky.fg_star1_pos_and_r.w > 0.0 && s1_proj > 0.0);
                fg_pre_hit = true;
                fg_pre_out = vec4<f32>(fg_pre.rgb, max(front_proj_u * metric_r, 250.0));
            }
        }

        var disk_accum = vec3<f32>(0.0);
        var disk_trans = 1.0;
        var disk_first_travel_u = 1.0e12;
        var t_entry_m = 0.0;
        var hit_horizon = gp_instant_capture;
        var hit_fg_in_rk4 = false;
        var fg_in_rk4_rgb = vec3<f32>(0.0);
        var fg_in_rk4_travel_u = 0.0;
        var total_deflect = 0.0;
        var min_r = b_bh;
        var escaped_dir_local = coord_dir_local;
        var exit_pos_u = select(cam_pos_u, p_ca_bh, t_ca_bh > 0.0);
        var exit_travel_prefix_u = select(0.0, max(t_ca_bh, 0.0), t_ca_bh > 0.0);

        if fg_pre_hit {
            min_r = dist_u;
        } else if hit_horizon {
            // Instant 0-step interior horizon capture (E_inf <= 0)
            min_r = dist_u;
        } else if !use_rk4 {
            escaped_dir_local = weak_field_einstein_deflect_finite(coord_dir_local, p_ca_bh, b_bh, t_ca_bh, dist_u);
            total_deflect = acos(clamp(dot(coord_dir_local, escaped_dir_local), -1.0, 1.0));
        } else {
            var start_pos_u = cam_pos_u;
            var start_q_hat = q_local_cam;
            if dist_u > rk4_r_entry {
                let t_shift = t_entry_u;
                start_pos_u = p_ca_bh + coord_dir_local * (t_shift - t_ca_bh);
                t_entry_m = t_shift * metric_r;
                var start_vel_u = coord_dir_local;
                // Exact analytical entry-leg deflection from `dist_u` -> `rk4_r_entry`
                if b_bh > 1e-4 {
                    let s_cam = sqrt(max(1.0 - b2_bh / (dist_u * dist_u), 0.0));
                    let s_rk4 = sqrt(max(1.0 - b2_bh / (rk4_r_entry * rk4_r_entry), 0.0));
                    let alpha_in = max(
                        weak_field_tail_angle(rk4_r_entry, b_bh, s_rk4) - weak_field_tail_angle(dist_u, b_bh, s_cam),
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
            let r_exit = rk4_r_entry * 1.04;
            let fg0_in_rk4 = (sky.fg_star0_pos_and_r.w > 0.0)
                && (length(sky.fg_star0_pos_and_r.xyz) < r_exit + sky.fg_star0_pos_and_r.w * 1.4);
            let fg1_in_rk4 = (sky.fg_star1_pos_and_r.w > 0.0)
                && (length(sky.fg_star1_pos_and_r.xyz) < r_exit + sky.fg_star1_pos_and_r.w * 1.4);
            let any_fg_in_rk4 = fg0_in_rk4 || fg1_in_rk4;
            // Below 1.055 r_s (strictly inside prograde photon sphere even at a* = 0.90), any ray
            // moving inward (`dr_ds <= 0`) is guaranteed captured -> 3x faster shadow pixels.
            let r_capture = 1.055;
            var escaped_ok = false;
            var ray_travel_u = 0.0;
            let vol_jitter = gr_interleaved_gradient_noise(pixel_xy);
            let torus_max_y = min(r_out_rs * 0.42, 5.2);
            // Smooth C1 step-size transition (eliminates sudden accretion-disk opacity jump at r = 16 r_s)
            // and smoothly coarsens steps for distant, heavily redshifted accretion disks (`dist_u > 200`, `g < 0.06`).
            let base_dt_cap = mix(0.36, 0.48, smoothstep(10.0, 22.0, dist_u));
            let far_dim_w = smoothstep(120.0, 240.0, dist_u) * smoothstep(0.10, 0.04, g_ray_obs);
            let torus_dt_cap = mix(base_dt_cap, 0.78, far_dim_w);
            let far_dim_disk = (dist_u > 200.0) && (g_ray_obs < 0.06);
            let max_steps = select(72, 112, disk_visible && !far_dim_disk);
            var last_dr_ds = 0.0;

            for (var step = 0; step < max_steps; step = step + 1) {
                let prev_pos = state.pos;
                let r_hat_cur = prev_pos / max(r_cur, 1e-4);
                let dr_ds = dot(state.q_hat, r_hat_cur) + sqrt(1.0 / max(r_cur, 0.015));
                last_dr_ds = dr_ds;
                min_r = min(min_r, r_cur);

                // Singularity core (only after step 0 so sitting at r=0.02 r_s floor NEVER cuts to black)
                // OR confirmed inward plunge into Event Horizon (strictly below photon sphere)
                if (step > 0 && r_cur <= 0.015) || (r_cur <= r_capture && dr_ds <= 0.0) {
                    hit_horizon = true;
                    break;
                }
                if r_cur > r_exit && dr_ds > 0.0 {
                    escaped_ok = true;
                    break;
                }

                // Horizon-penetrating adaptive GP step:
                // - Inside r < 1.0 r_s: scales with r^(3/2) so Δr ≈ 0.125 r (climbs 0.02 -> 1.0 in ~32 steps)
                // - Outside r >= 1.0 r_s: smooth O(0.125 r) across photon sphere (zero jaggedness at 1.05 r_s)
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

                // Exact 4-stage RK4 in strong-field core (r <= 5 r_s), fast 2-stage RK2 outside (2x faster)
                let r_prev = r_cur;
                if r_cur <= 5.0 {
                    state = gr_gp_kerr_rk4_step(state, ds, spin);
                } else {
                    state = gr_gp_kerr_rk2_step(state, ds, spin);
                }
                let seg_vec = state.pos - prev_pos;
                let step_len_u = length(seg_vec);
                let step_dir = select(state.q_hat, seg_vec / step_len_u, step_len_u > 1e-6);
                r_cur = length(state.pos);

                // Clip final plunging step cleanly to the smooth `r = r_capture` sphere so adjacent
                // rays never show an N vs N+1 step-count seam line across the foreground accretion haze,
                // while preserving grazing prograde Kerr rays that turn back outward (`dr_ds_end > 0`).
                let r_hat_end = state.pos / max(r_cur, 1e-4);
                let dr_ds_end = dot(state.q_hat, r_hat_end) + sqrt(1.0 / max(r_cur, 0.015));
                let crossed_capture = (r_prev > r_capture) && (r_cur <= r_capture) && (dr_ds_end <= 0.0);
                let clip_f = select(
                    1.0,
                    clamp((r_prev - r_capture) / max(r_prev - r_cur, 1e-4), 0.0, 1.0),
                    crossed_capture,
                );
                let eff_end = mix(prev_pos, state.pos, clip_f);
                let eff_step_len_u = step_len_u * clip_f;

                if any_fg_in_rk4 && step_len_u > 1e-6 {
                    if fg0_in_rk4 {
                        let s0_hit = eval_curved_fg_star_in_rk4_seg(
                            prev_pos,
                            step_dir,
                            step_len_u,
                            sky.fg_star0_pos_and_r,
                            sky.fg_star0_col_and_temp,
                            sky.fg_star0_params,
                            g_ray_obs,
                            doppler_on,
                            visor_mode_bh,
                        );
                        if s0_hit.a > 0.5 {
                            hit_fg_in_rk4 = true;
                            fg_in_rk4_rgb = s0_hit.rgb;
                            fg_in_rk4_travel_u = ray_travel_u + 0.5 * step_len_u;
                            break;
                        }
                    }
                    if fg1_in_rk4 {
                        let s1_hit = eval_curved_fg_star_in_rk4_seg(
                            prev_pos,
                            step_dir,
                            step_len_u,
                            sky.fg_star1_pos_and_r,
                            sky.fg_star1_col_and_temp,
                            sky.fg_star1_params,
                            g_ray_obs,
                            doppler_on,
                            visor_mode_bh,
                        );
                        if s1_hit.a > 0.5 {
                            hit_fg_in_rk4 = true;
                            fg_in_rk4_rgb = s1_hit.rgb;
                            fg_in_rk4_travel_u = ray_travel_u + 0.5 * step_len_u;
                            break;
                        }
                    }
                }

                if disk_visible && eff_step_len_u > 1e-5 && (min(abs(prev_pos.y), abs(eff_end.y)) < torus_max_y) {
                    // Use smooth midpoint integration close to the Event Horizon (eliminates visible
                    // screen-space IGN checkerboard/mesh moire on the close-up foreground disk veil),
                    // blending gentle jitter back in only at distant radii.
                    let jitter_amp = smoothstep(3.5, 9.0, dist_u) * 0.45;
                    let sample_t = 0.5 + (vol_jitter - 0.5) * jitter_amp;
                    let p_sample = mix(prev_pos, eff_end, sample_t);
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
                            let d_tau = sigma_t * eff_step_len_u;
                            let seg_trans = exp(-d_tau);
                            let int_weight = select(
                                eff_step_len_u * (1.0 - 0.5 * d_tau),
                                (1.0 - seg_trans) / sigma_t,
                                d_tau > 1e-3,
                            );
                            disk_accum += disk_trans * v_sample.rgb * int_weight;
                            disk_trans *= seg_trans;
                            if disk_first_travel_u > 1.0e11 && (1.0 - disk_trans) >= 0.20 {
                                disk_first_travel_u = ray_travel_u + eff_step_len_u * sample_t;
                            }
                            if disk_trans < 0.015 {
                                break;
                            }
                        }
                    }
                }
                ray_travel_u += eff_step_len_u;
                if crossed_capture {
                    hit_horizon = true;
                    break;
                }
            }

            // Only mark captured if the ray did not clear the photon sphere (prevents blocky step-limit
            // shadow notches on escaping grazing rays near r = 1.05.1.5 r_s)
            if !hit_fg_in_rk4 && !escaped_ok && disk_trans >= 0.015 && (r_cur <= 2.2 || last_dr_ds <= 0.0) {
                hit_horizon = true;
            }

            // Convert final GP photon direction into exact asymptotic coordinate direction + weak-field tail
            let w_exit_raw = state.q_hat - gr_gp_river_velocity(state.pos, spin);
            let w_exit = select(state.q_hat, normalize(w_exit_raw), dot(w_exit_raw, w_exit_raw) > 1e-8);
            escaped_dir_local = select(w_exit, apply_exit_weak_field_tail(state.pos, w_exit), !hit_horizon);
            exit_pos_u = state.pos;
            exit_travel_prefix_u = t_entry_u + ray_travel_u;
            if !hit_horizon && !hit_fg_in_rk4 && t_ca_bh > 0.0 {
                // Smooth C1 blend in BOTH impact parameter `b_bh` and distance `dist_u` so crossing
                // `r = rk4_b_min` NEVER causes a 1-frame horizon/star pop.
                let dist_collar = smoothstep(rk4_b_min - 1.5, rk4_b_min + 2.5, dist_u);
                let collar_t = smoothstep(rk4_b_min - min(5.0, rk4_b_min * 0.35), rk4_b_min, b_bh) * dist_collar;
                if collar_t > 1e-4 {
                    let wf_dir = weak_field_einstein_deflect_finite(coord_dir_local, p_ca_bh, b_bh, t_ca_bh, dist_u);
                    escaped_dir_local = normalize(mix(escaped_dir_local, wf_dir, collar_t));
                    exit_pos_u = mix(state.pos, p_ca_bh, collar_t);
                    exit_travel_prefix_u = mix(exit_travel_prefix_u, max(t_ca_bh, 0.0), collar_t);
                }
            }
            total_deflect = acos(clamp(dot(coord_dir_local, escaped_dir_local), -1.0, 1.0));
        }

        // Compute exact 2x2 hardware screen-space lensing Jacobian in 100% UNIFORM control flow
        // (strictly BEFORE any per-pixel early returns for foreground stars or Event Horizon).
        let lensed_world = normalize(quat_rotate(sky.rot_quat, escaped_dir_local));
        let d_lens_dx_bh = dpdx(lensed_world);
        let d_lens_dy_bh = dpdy(lensed_world);

        if fg_pre_hit {
            return fg_pre_out;
        }

        if hit_fg_in_rk4 {
            let out_rgb = disk_accum * visor_tint + fg_in_rk4_rgb * disk_trans + fg_pre.rgb;
            let exact_star_depth_m = max(t_entry_m + fg_in_rk4_travel_u * metric_r, 250.0);
            return vec4<f32>(out_rgb, exact_star_depth_m);
        }

        // Authentic Kerr photon ring: traces rays that orbited the true Kerr photon sphere
        // (`total_deflect > 2.25 rad`), hugging the exact D-shaped Kerr shadow for ANY spin `a*`.
        var ring_col = vec3<f32>(0.0);
        if use_rk4 && !hit_horizon && dist_u > 1.35 && total_deflect > 2.15 {
            let photon_ring_scale = select(0.035, 0.42, has_disk);
            let ring_beam = select(1.0, smoothstep(0.015, 0.14, g_ray_obs), doppler_on);
            let photon_ring = smoothstep(2.15, 3.05, total_deflect) * photon_ring_scale * ring_beam;
            ring_col = sky_lut_star_rgb(clamp(12000.0 * g_ray_obs, 2000.0, 50000.0), 1.8) * photon_ring;
        }

        if hit_horizon {
            let out_rgb = (disk_accum + ring_col) * visor_tint + fg_pre.rgb;
            let t_depth_m = select(max(dist_m - metric_r, 250.0), 1.0e14, dist_u <= 1.05);
            return vec4<f32>(out_rgb, t_depth_m);
        }

        // Sample the ONE unified sky along the exact curved geodesic direction with exact GP/Kerr shift.
        let d_sky_eff = select(1.0, g_ray_obs, doppler_on);
        let lensed_sky = sample_unified_sky(lensed_world, d_aber_bh, obs_dir, d_sky_eff, 1.0, d_lens_dx_bh, d_lens_dy_bh, dist_u > 1.5);

        // Evaluate gravitationally-lensed foreground stars (Star S2, Sol)
        // along the exact escaping curved geodesic `(exit_pos_u, escaped_dir_local)`.
        var fg_post = vec4<f32>(0.0);
        if has_fg_stars {
            fg_post = eval_curved_fg_stars_both(
                exit_pos_u,
                escaped_dir_local,
                exit_travel_prefix_u,
                1.0e20,
                g_ray_obs,
                d_aber_bh,
                total_deflect,
                doppler_on,
                visor_mode_bh,
            );
        }
        let sky_with_fg = lensed_sky * (1.0 - fg_post.a) + fg_post.rgb;

        var hl_boomerang = vec3<f32>(0.0);
        let hl_strength = sky.headlight_dir_and_intensity.w;
        if use_rk4 && dist_u > 1.35 && hl_strength > 1e-4 {
            let ship_fwd = normalize(sky.headlight_dir_and_intensity.xyz);
            let perp_view = rd_world - c_unit_world * dot(rd_world, c_unit_world);
            let opposite_launch = normalize(c_unit_world - perp_view);
            let beam_on_opposite = pow(smoothstep(0.86, 0.992, dot(opposite_launch, ship_fwd)), 1.8);
            // Match `ring_col`: exact deflection-based Kerr photon-sphere orbit (`total_deflect > 2.15 rad`)
            // so the bow-headlight boomerang ring smoothly hugs the true Kerr D-shadow with zero disk dent.
            let ring_psf = smoothstep(2.15, 3.05, total_deflect);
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
                let disk_tint = sky_lut_star_rgb(clamp(peak_temp * 0.85 * g_total_psf, 1400.0, 60000.0), 1.45);
                far_disk_psf = disk_tint * psf_lum;
            }
        }

        let disk_opacity = 1.0 - disk_trans;
        let out_rgb = (disk_accum + ring_col + hl_boomerang + far_disk_psf) * visor_tint
            + sky_with_fg * disk_trans
            + fg_pre.rgb;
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

            let r_solid2 = r_solid_u * r_solid_u;
            for (var step = 0; step < 120; step = step + 1) {
                let prev_pos = state.pos;
                min_r = min(min_r, r_cur);

                if r_cur <= r_solid_u {
                    hit_surface = true;
                    hit_pos = normalize(prev_pos) * r_solid_u;
                    break;
                }
                let rdotv_cur = dot(prev_pos, state.vel);
                if r_cur > r_exit && rdotv_cur > 0.0 {
                    break;
                }

                let alt_u = max(r_cur - r_solid_u, 0.0);
                let dt_far = 0.08 * max(r_cur - 0.8, 0.35) + 0.14 * max(r_cur - 5.0, 0.0);
                // Only tighten step size near the solid crust for inward or grazing rays.
                // Outward rays immediately step at `dt_far` so grazing low-altitude paths exit
                // `r_exit` cleanly without exhausting the RK4 step budget.
                let dt_near = max(0.35 * alt_u, 0.035 * r_solid_u);
                let dt_raw = select(min(dt_far, dt_near), dt_far, rdotv_cur >= 0.0);
                let dt = clamp(dt_raw, 0.02, 5.5);
                state = gr_rk4_step(state, dt, h2, spin);
                state.vel = normalize(state.vel);
                let r_next = length(state.pos);

                // Exact chord-to-sphere intersection catches grazing rays that dip below `r_solid_u`
                // mid-step without requiring tiny step sizes near the crust.
                var seg_hit = false;
                var t_hit = 1.0;
                if r_next <= r_solid_u {
                    seg_hit = true;
                    t_hit = clamp((r_cur - r_solid_u) / max(r_cur - r_next, 1e-6), 0.0, 1.0);
                } else if rdotv_cur < 0.0 {
                    let seg = state.pos - prev_pos;
                    let seg_len2 = dot(seg, seg);
                    if seg_len2 > 1e-10 {
                        let t_closest = clamp(-dot(prev_pos, seg) / seg_len2, 0.0, 1.0);
                        let p_closest = prev_pos + seg * t_closest;
                        let d2_closest = dot(p_closest, p_closest);
                        if d2_closest <= r_solid2 {
                            let half_chord_t = sqrt(max(r_solid2 - d2_closest, 0.0) / seg_len2);
                            t_hit = clamp(t_closest - half_chord_t, 0.0, 1.0);
                            seg_hit = true;
                        }
                    }
                }
                if seg_hit {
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
            if !hit_surface && r_cur <= r_solid_u * 1.5 && dot(state.pos, state.vel) <= 0.0 {
                hit_surface = true;
                hit_pos = normalize(state.pos) * r_solid_u;
            }
            escaped_dir_local = select(apply_exit_weak_field_tail(state.pos, state.vel), state.vel, hit_surface);
            if !hit_surface {
                // Outside `weak_b_ns`, rays only ran RK4 to integrate the outer polar beam volume;
                // force bit-exact weak-field deflection across beam cone edges + C1 collar into `weak_b_ns`.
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

        // Compute exact 2x2 screen-space lensing Jacobian in 100% uniform control flow BEFORE `hit_surface` return.
        let lensed_world = normalize(quat_rotate(sky.rot_quat, escaped_dir_local));
        let d_lens_dx_ns = dpdx(lensed_world);
        let d_lens_dy_ns = dpdy(lensed_world);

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
            let surf_col = sky_lut_star_rgb(clamp(t_local * g_total, 1200.0, 80000.0), 1.45);
            let limb = 0.62 + 0.38 * abs(dot(n_surf, -escaped_dir_local));
            let surf_lum = mix(72.0, 190.0, polar_cap) * (0.78 + 0.34 * crust_n) * limb * grav_fade;
            let out_rgb = (surf_col * surf_lum + beam_accum * (1.4 * grav_fade)) * visor_tint;
            return vec4<f32>(out_rgb, max(t_entry_m + travel_u * metric_r, 0.25));
        }

        let ns_deflect = acos(clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0));
        let d_sky_sr = select(1.0, d_sr, sky.aber_rapidity_and_beta.w > 1e-5);
        let d_aber_ns = sky_aberration_jacobian(rd_world);
        var lensed_sky = sample_unified_sky(lensed_world, d_aber_ns, obs_dir, d_sky_sr, g_obs, d_lens_dx_ns, d_lens_dy_ns, true);
        if (sky.fg_star0_pos_and_r.w > 0.0) || (sky.fg_star1_pos_and_r.w > 0.0) {
            let ns_cam_pos_u = quat_rotate(sky.inv_rot_quat, ro_world) / metric_r;
            let ns_exit_u = select(ns_cam_pos_u, p_ca_u, t_ca_u > 0.0);
            let ns_doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;
            let fg_ns = eval_curved_fg_stars_both(
                ns_exit_u,
                escaped_dir_local,
                select(0.0, max(t_ca_u, 0.0), t_ca_u > 0.0),
                1.0e20,
                d_sky_sr * g_obs,
                d_aber_ns,
                ns_deflect,
                ns_doppler_on,
                sky.time_spin_flags.w,
            );
            lensed_sky = lensed_sky * (1.0 - fg_ns.a) + fg_ns.rgb;
        }

        let halo_r = max(min_r - r_solid_u, 0.0) / max(r_solid_u, 1.0);
        let inner_corona = select(0.0, exp(-halo_r * 4.8) * 14.0 * grav_fade, use_rk4_ns);
        let ang_from_center = b_u / max(dist_u, 1.0);
        let psf_lum = select(0.0, eval_ns_optical_glare(ang_from_center, dist_m, r_solid_u, dist_u, g_total, d_aber_ns) * grav_fade, t_ca_u > 0.0);
        let star_tint = sky_lut_star_rgb(clamp(surf_temp * g_total, 2000.0, 80000.0), 1.45);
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
    let d_aber_wh = sky_aberration_jacobian(rd_world);
    var own_sky = sample_unified_sky(exit_dir_world, d_aber_wh, obs_dir, d_sky_sr, g_obs, vec3<f32>(0.0), vec3<f32>(0.0), false);
    if (sky.fg_star0_pos_and_r.w > 0.0) || (sky.fg_star1_pos_and_r.w > 0.0) {
        let wh_cam_pos_u = quat_rotate(sky.inv_rot_quat, ro_world) / metric_r;
        let wh_exit_u = select(wh_cam_pos_u, p_ca_u, t_ca_u > 0.0);
        let fg_wh = eval_curved_fg_stars_both(
            wh_exit_u,
            exit_dir_local,
            select(0.0, max(t_ca_u, 0.0), t_ca_u > 0.0),
            1.0e20,
            d_sky_sr * g_obs,
            d_aber_wh,
            total_deflect,
            sky.mw_vis_tilt_doppler_visor.z > 0.5,
            sky.time_spin_flags.w,
        );
        own_sky = own_sky * (1.0 - fg_wh.a) + fg_wh.rgb;
    }
    return vec4<f32>(own_sky + ring_tint * throat_ring * visor_tint, 1.0e14);
}
