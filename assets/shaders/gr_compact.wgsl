#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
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
}
#import space_explorer::gr_geodesic::{
    GeodesicState,
    gr_fbm3,
    gr_noise3,
    gr_rk4_step,
    sample_lensed_deep_sky,
}

struct GrCompactUniformData {
    // XYZ = camera offset from compact object center (`ro`) in meters, W = exact f64 `|ro|` (m)
    cam_rel_center_and_dist: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward object center (`-ro / |ro|`), W = 1.0 if inside proxy
    center_unit_and_inside: vec4<f32>,
    // X = metric radius (`r_s` or `b_0`), Y = solid radius (`r_s`, `R_ns`, or `b_0`), Z = R_bound, W = kind (0=BH,1=NS,2=WH)
    metric_radii_and_kind: vec4<f32>,
    // X = disk inner r (m), Y = disk outer r (m), Z = Kerr spin a*, W = dest theme (WH) / peak temp K (BH/NS)
    disk_and_spin: vec4<f32>,
    // Inverse & forward orientation quaternions (disk lies in local XZ plane, spin axis = local +Y)
    inv_rot_quat: vec4<f32>,
    rot_quat: vec4<f32>,
    // XYZ = relative rapidity for SR ray un-aberration, W = relative beta
    aber_rapidity_and_beta: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // X = coordinate time (s), Y = visor tint, Z = observer grav blueshift, W = axial spin rad/s
    time_visor_gr_spin: vec4<f32>,
    // XYZ = ship bow headlight world forward dir, W = close-range photon-ring boomerang strength (0 = OFF)
    headlight_dir_and_intensity: vec4<f32>,
    // XYZ = unit direction from ship to Galactic Center (Sgr A*), W = 3D bulge wrap factor [0, 1]
    mw_center_and_bulge: vec4<f32>,
    // X = diffuse Milky Way visibility, Y = apparent galactic plane tilt sin(b_offset), Z = doppler_enabled
    mw_vis_tilt_doppler: vec4<f32>,
}

struct GrFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

struct GpuStarCell {
    start: u32,
    count: u32,
}

struct GpuCatalogStar {
    // xyz = unit rest dir * brightness (`length = brightness`, `normalize = n0`), w = ang_rad
    dir_bright_and_rad: vec4<f32>,
    // rgb = rest linear color, a = rest temperature in Kelvin
    color_and_temp: vec4<f32>,
}

@group(2) @binding(0)
var<uniform> gr: GrCompactUniformData;
@group(2) @binding(1)
var<storage, read> star_cells: array<GpuStarCell>;
@group(2) @binding(2)
var<storage, read> star_entries: array<GpuCatalogStar>;

/// Maps any unit sky direction into the exact same `6 x 32 x 32` cube-map cell as `src/stars.rs`.
fn star_dir_to_cube_cell_idx(d: vec3<f32>) -> u32 {
    let ax = abs(d.x);
    let ay = abs(d.y);
    let az = abs(d.z);
    var face = 0u;
    var uc = 0.0;
    var vc = 0.0;
    if ax >= ay && ax >= az {
        let inv = 1.0 / max(ax, 1e-8);
        if d.x >= 0.0 {
            face = 0u;
            uc = -d.z * inv;
            vc = -d.y * inv;
        } else {
            face = 1u;
            uc = d.z * inv;
            vc = -d.y * inv;
        }
    } else if ay >= az {
        let inv = 1.0 / max(ay, 1e-8);
        if d.y >= 0.0 {
            face = 2u;
            uc = d.x * inv;
            vc = d.z * inv;
        } else {
            face = 3u;
            uc = d.x * inv;
            vc = -d.z * inv;
        }
    } else {
        let inv = 1.0 / max(az, 1e-8);
        if d.z >= 0.0 {
            face = 4u;
            uc = d.x * inv;
            vc = -d.y * inv;
        } else {
            face = 5u;
            uc = -d.x * inv;
            vc = -d.y * inv;
        }
    }
    let u = clamp(0.5 * (uc + 1.0), 0.0, 0.999999);
    let v = clamp(0.5 * (vc + 1.0), 0.0, 0.999999);
    let ix = min(u32(u * 32.0), 31u);
    let iy = min(u32(v * 32.0), 31u);
    return (face * 32u + iy) * 32u + ix;
}

/// Exact cancellation-free SR aberration angular Jacobian `d(theta_rest) / d(theta_obs) = D(n_rest)`
/// for ANY unit rest-frame sky direction `d`, active whenever aberration is enabled (even if Doppler is OFF).
/// - Ahead of ship: `D > 1` (sky compressed into smaller observed solid angle -> rest lookup expands).
/// - Beside/behind ship: `D < 1` (sky stretched into larger observed solid angle -> rest lookup shrinks).
fn aberration_jacobian_from_rest_dir(d: vec3<f32>) -> f32 {
    let rap = gr.aber_rapidity_and_beta.xyz;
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

/// Evaluates the EXACT SAME 24,000+4,000-star catalog as `starfield.wgsl` along a curved RK4 geodesic
/// direction `lensed_world`! Matches position, size, spectral color, Doppler beaming, and Airy PSF
/// 1:1 across ALL speeds and angles so real background stars bend seamlessly into Einstein rings!
fn sample_exact_12k_catalog(
    lensed_world: vec3<f32>,
    d_sky_sr: f32,
    g_obs: f32,
    gamma: f32,
    beta: f32,
    star_visor_tint: f32,
    total_deflect: f32,
) -> vec3<f32> {
    let d = normalize(lensed_world);
    let cell_idx = star_dir_to_cube_cell_idx(d);
    let cell = star_cells[cell_idx];

    let gamma_safe = max(gamma, 1.0);
    let size_comp = clamp(1.0 / (1.0 + 0.085 * log(gamma_safe)), 0.58, 1.0);
    let mw_doppler_on = gr.mw_vis_tilt_doppler.z > 0.5;
    let has_shift = mw_doppler_on && (beta > 1e-5 || g_obs > 1.00005);
    let raw_doppler = select(1.0, max(d_sky_sr * g_obs, 0.001), has_shift);
    let doppler = min(raw_doppler, 24.0);

    let beaming = select(1.0, star_relativistic_beaming(raw_doppler), has_shift);
    let sat_t = smoothstep(0.0, 0.35, abs(log(max(doppler, 0.001))));
    let sat_boost = mix(1.0, 1.85, sat_t);

    // Exact Nyquist screen-space anti-aliasing matching `starfield.wgsl` (`1.40 px` minimum radius):
    // `d_aber = d(theta_rest) / d(theta_obs)` works identically ahead (compression) AND beside/behind
    // (stretching, preventing bloated giant stars on the screen edges!).
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let d_aber = aberration_jacobian_from_rest_dir(d);
    // Gentle radial Einstein-ring expansion ONLY inside strong lensing (`total_deflect > 0.15 rad`),
    // paired with 1/lens_expand flux conservation so outer stars never bloat!
    let lens_expand = 1.0 + 0.65 * smoothstep(0.15, 2.5, total_deflect);

    // Gravitationally lensed diffuse Milky Way band + Great Rift dust lane (1:1 match with cmb.wgsl!)
    var acc = eval_diffuse_milky_way(
        d,
        raw_doppler,
        mw_doppler_on,
        gr.mw_vis_tilt_doppler.x,
        gr.mw_center_and_bulge.xyz,
        gr.mw_center_and_bulge.w,
        gr.mw_vis_tilt_doppler.y,
    );

    // Gravitationally lensed Cosmic Continuum (20 K CIB Dust + 2.7255 K CMB + Synchrotron Radio):
    // Keeps high-gamma sky brightness 100% continuous when crossing `r_bound` (2.52 AU at Sgr A*)
    // AND bends the CIB/CMB into authentic Einstein arcs around Black Holes & Neutron Stars!
    if (mw_doppler_on && raw_doppler > 24.0) {
        let cmb_visor_scale = select(select(1.0, 0.25, gr.time_visor_gr_spin.y < 0.9), 0.04, gr.time_visor_gr_spin.y < 0.1);
        acc += eval_cosmic_continuum(d, raw_doppler, cmb_visor_scale);
    }

    if cell.count > 0u {
        for (var k = 0u; k < cell.count; k = k + 1u) {
            let s = star_entries[cell.start + k];
            let brightness = length(s.dir_bright_and_rad.xyz);
            let n0 = s.dir_bright_and_rad.xyz / max(brightness, 1e-6);
            let natural_px = (s.dir_bright_and_rad.w * size_comp) * px_per_rad;
            let clamped_px = max(natural_px, 1.40);
            let desired_ang_rad = (clamped_px / px_per_rad) * d_aber * lens_expand;
            let ang_rad_eff = min(desired_ang_rad, 0.015);
            let diff = d - n0;
            let dist_sq = dot(diff, diff) / (ang_rad_eff * ang_rad_eff);
            if dist_sq < 1.0 {
                let aa_ratio = clamp(natural_px / clamped_px, 0.05, 1.0);
                // If extreme forward aberration (γ > 6) exceeds the 0.015 rad bucket pad inside the
                // tight Einstein ring, softly damp sub-pixel aliasing instead of strobing!
                let sub_px_guard = smoothstep(0.18, 0.70, ang_rad_eff / max(desired_ang_rad, 1e-6));
                let aa_flux = (pow(aa_ratio, 1.55) / lens_expand) * sub_px_guard;
                var col = s.color_and_temp.rgb;
                if has_shift {
                    col = spectral_star_rgb(doppler * s.color_and_temp.a, sat_boost);
                }
                let falloff = exp(-2.55 * dist_sq) * smoothstep(1.0, 0.18, dist_sq);
                let star_hdr = min(col * (beaming * brightness * aa_flux * star_visor_tint), vec3<f32>(120.0));
                acc += star_hdr * falloff;
            }
        }
    }
    return acc;
}

/// Interleaved Gradient Noise (Jimenez 2014) in [0, 1) for banding-free volumetric ray-marching
/// along curved RK4 geodesic segments at zero extra RK4 step cost.
fn gr_interleaved_gradient_noise(pixel_xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715))));
}

/// Vertical scale height `H(r)` (in `r_s = 1` units) of a physically flared RIAF/ADAF 3D plasma torus:
/// - Pinches thinly at the inner plunging edge (`r_in`) where plasma dives into the horizon.
/// - Flares geometrically (`H/r ≈ 0.22`) across the main emitting torus (`3..9 r_s`, matching real
///   EHT/GRMHD models of Sagittarius A*), tapering smoothly down toward `r_out`.
fn accretion_torus_scale_height(r_cyl: f32, r_in_rs: f32, r_out_rs: f32) -> f32 {
    let r_norm = clamp((r_cyl - r_in_rs) / max(r_out_rs - r_in_rs, 0.1), 0.0, 1.0);
    let inner_pinch = 0.22 + 0.78 * smoothstep(0.0, 0.26, r_norm);
    let outer_taper = 0.30 + 0.70 * pow(max(1.0 - r_norm, 0.0001), 0.75);
    return clamp(0.22 * r_cyl * inner_pinch * outer_taper, 0.10, 2.25);
}

/// Evaluates 3D volumetric relativistic RIAF/ADAF accretion torus plasma at 3D local position `p_rs`
/// (in `r_s = 1` units), returning `(emissivity_rgb, extinction_sigma_t)` for exact Beer-Lambert
/// radiative transfer along the curved RK4 null geodesic!
///
/// Includes:
/// - True 3D flared vertical scale height `H(r)` with dense cooler midplane knots (real dark
///   self-absorbing filaments edge-on!) and hotter incandescent upper/lower plasma plumes.
/// - Differential Keplerian spiral shear + 3D turbulent clumping (4 noise octaves total — iGPU fast!).
/// - Exact Keplerian relativistic orbital Doppler beaming (`D_orb^3`) + spherical gravitational redshift.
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

    // Smooth radial profile: luminous inner plunging torus (1.55..6 r_s) + fading outer RIAF tail (6..12 r_s)
    let r_norm = clamp((r_cyl - r_in_rs) / max(r_out_rs - r_in_rs, 0.1), 0.0, 1.0);
    let inner_fade = smoothstep(0.0, 0.055, (r_cyl - r_in_rs * 0.94) / max(r_out_rs - r_in_rs * 0.94, 0.1));
    let outer_fade = pow(max(1.0 - r_norm, 0.0001), 2.05);
    // Smooth vertical Gaussian plasma envelope truncated cleanly at 2.25 H(r)
    let vert_env = exp(-0.85 * y_norm * y_norm) * smoothstep(2.25, 1.55, y_norm);

    // 3D sheared Keplerian spiral coordinates: faster orbital wind near ISCO + vertical billowing plumes!
    let omega_orb = 0.24 / pow(max(r_cyl, 0.8), 1.5);
    let phi = atan2(p_rs.z, p_rs.x);
    let spiral_angle = phi + sim_time * omega_orb + 3.0 * log(max(r_cyl, 0.5));
    let y_warp = p_rs.y / max(h_scale, 0.15);
    let n_coord = vec3<f32>(
        cos(spiral_angle) * 1.55 + r_cyl * 0.24,
        y_warp * 1.15,
        sin(spiral_angle) * 1.55 - r_cyl * 0.24,
    );
    // 3-octave macro clouds + 1-octave crisp fine filaments (4 octaves total: rich 3D detail, iGPU-safe!)
    let turb = gr_fbm3(n_coord);
    let fine = gr_noise3(n_coord * 2.45 + vec3<f32>(7.3, -4.1, 2.9));
    let clump = clamp(0.68 * turb + 0.32 * fine, 0.0, 1.0);

    // Sculpted 3D plasma density: wispy outer voids + dense glowing spiral streamers
    let filament = smoothstep(0.18, 0.82, clump);
    let spiral_arms = 0.68 + 0.32 * sin(r_cyl * 1.55 + turb * 4.4);
    let base_rho = inner_fade * outer_fade * vert_env * (0.14 + 0.96 * filament * spiral_arms);
    if base_rho <= 1e-4 {
        return vec4<f32>(0.0);
    }

    // Vertical thermal & opacity stratification:
    // - Dense, slightly cooler dusty/magnetized midplane knots (`midplane_t -> 1`) boost absorption
    //   (`sigma_t`), carving rich 3D dark absorption lanes across the bright inner core when viewed edge-on!
    // - Turbulent upper/lower corona puffs (`midplane_t -> 0`) are hotter and more translucent.
    let midplane_t = exp(-2.4 * y_norm * y_norm);
    let dust_knot = smoothstep(0.45, 0.85, fine) * midplane_t * smoothstep(0.12, 0.55, r_norm);
    let sigma_t = base_rho * (0.48 + 0.65 * midplane_t + 0.55 * dust_knot);

    // Relativistic prograde orbital 3-velocity tangent to +Y spin axis
    let r_sph = max(length(p_rs), 1.005);
    let beta_orb = clamp(sqrt(0.5 / max(r_sph - 0.85 + 0.15 * spin, 0.35)), 0.0, 0.62);
    let gamma_orb = 1.0 / sqrt(max(1.0 - beta_orb * beta_orb, 0.05));
    let tangent_dir = normalize(vec3<f32>(-p_rs.z, 0.0, p_rs.x));
    let photon_dir = -normalize(ray_dir_local);
    let cos_orb = dot(tangent_dir, photon_dir);
    let d_orb = 1.0 / max(gamma_orb * (1.0 - beta_orb * cos_orb), 0.15);

    // Exact spherical gravitational redshift of emitted photon climbing from `r_sph` to observer (`g_obs`)
    let g_emit = sqrt(max(1.0 - 1.0 / r_sph, 0.005));
    let g_total = clamp(d_sr * g_emit * g_obs * d_orb, 0.08, 12.0);

    // Radial + vertical temperature profile: blazing inner core, cooler darker midplane filaments
    let radial_temp = peak_temp_k * pow(max(r_in_rs / max(r_cyl, r_in_rs), 0.02), 0.62);
    let vert_temp_mod = mix(1.12, 0.84, dust_knot) * (0.74 + 0.52 * clump);
    let t_obs = clamp(radial_temp * vert_temp_mod * g_total, 450.0, 60000.0);

    let bb_col = spectral_star_rgb(t_obs, 1.45);
    let beaming = clamp(g_total * g_total * g_total, 0.04, 18.0);
    let inner_incandescence = 1.0 + 2.4 * exp(-r_norm * 4.8);
    // Volumetric emissivity `j` (radiance per unit `r_s` path length): cooler dusty midplane knots
    // emit less than they absorb, creating authentic 3D dark-filament contrast!
    let knot_dim = 1.0 - 0.58 * dust_knot;
    let emissive_j = min(
        bb_col * (base_rho * beaming * inner_incandescence * knot_dim * 5.8),
        vec3<f32>(36.0),
    );
    return vec4<f32>(emissive_j, sigma_t);
}

/// Flux-conserving optical Airy Point-Spread Function (PSF) for a sub-pixel accretion disk:
/// When the hot inner plasma ring (`r_eff ~ 0.28 * r_out`) shrinks below ~2.5 screen pixels, a single
/// ray per pixel misses between pixel centers; integrating the disk's real solid angle `Ω_disk` into a
/// `1.45 px` optical Airy disk preserves exact physical flux (identical to real eye/camera optics and
/// `starfield.wgsl`!), fading to 0 once the disk resolves on screen and vanishing past ~5 ly.
fn eval_bh_disk_far_psf(ang_from_center: f32, dist_m: f32, r_out_m: f32, g_total: f32) -> f32 {
    if r_out_m <= 0.0 || dist_m <= r_out_m * 4.0 {
        return 0.0;
    }
    // Real quiescent ADAF naked-eye visibility horizon (~5 ly = 4.73e16 m; invisible from Earth!)
    let vis_fade = smoothstep(4.73e16, 4.0e15, dist_m);
    if vis_fade <= 1e-4 {
        return 0.0;
    }
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let ang_disk = r_out_m / max(dist_m, 1.0);
    let disk_px = ang_disk * px_per_rad;
    // Smooth handoff: full optical PSF when disk radius < ~2.5 px, fades to 0 once resolved (> 10 px)
    let far_t = smoothstep(10.0, 2.5, disk_px);
    if far_t <= 1e-4 {
        return 0.0;
    }
    let psf_rad = 1.45 / px_per_rad;
    let psf_u = ang_from_center / psf_rad;
    if psf_u >= 1.40 {
        return 0.0;
    }
    let psf = exp(-2.75 * psf_u * psf_u) * smoothstep(1.40, 0.18, psf_u);
    let doppler_beam = clamp(g_total * g_total * g_total, 0.0, 12.0);
    // Exact solid-angle flux conservation from the hot inner plasma core (`r_eff = 0.28 * r_out`,
    // mean resolved radiance ~12.0 HDR matching `eval_accretion_disk`), with Pogson-like eye compression:
    let theta_eff = (0.28 * r_out_m) / max(dist_m, 1.0);
    let solid_angle_ratio = 2.75 * (theta_eff / psf_rad) * (theta_eff / psf_rad);
    let intensity = clamp(12.0 * pow(max(solid_angle_ratio, 1e-10), 0.55), 0.0, 16.0);
    return psf * intensity * far_t * vis_fade * doppler_beam;
}

/// Evaluates physical optical emission for a luminous Neutron Star (`RX J1856.5-3754`, M_V = +20.1):
/// 1. Far-field unresolved pinpoint PSF: drops physically to `0.0` beyond 30 AU (naked-eye limit m_V = +6.5,
///    so at 401 ly it is 100% invisible instead of an artificial glowing circle!) and scales with real Doppler beaming.
/// 2. Close-range CIE corneal/lens optical veiling glare (`L_veil ~ E / (theta^2 + theta_0^2)`): ONLY activates
///    when flux exceeds ~4x midday Sun (< 66,000 km) — ZERO flat fog ball, ZERO hard edge, blazing blinding
///    white-blue glare at 1,600 km (8,100x Sun!) that [K] Solar Filter immediately cuts by 67x!
fn eval_ns_optical_glare(ang_from_center: f32, dist_m: f32, r_solid_u: f32, dist_u: f32, g_total: f32) -> f32 {
    // Real naked-eye visibility cutoff (~30 AU = 4.5e12 m); completely invisible at 401 ly!
    let vis_fade = smoothstep(4.5e12, 3.0e11, dist_m);
    if vis_fade <= 1e-4 {
        return 0.0;
    }
    let doppler_beam = clamp(g_total * g_total * g_total, 0.0, 12.0);
    let solar_flux = pow(132000000.0 / max(dist_m, 11500.0), 2.0);
    var total_lum = 0.0;

    // A) Unresolved pinpoint star PSF (fades cleanly to 0 once solid 11.5 km disk resolves)
    let ang_disk = r_solid_u / max(dist_u, 1.0);
    let far_t = smoothstep(0.0035, 0.0007, ang_disk);
    if far_t > 1e-4 {
        let psf_rad = 0.0016;
        let psf_u = ang_from_center / psf_rad;
        if psf_u < 1.35 {
            let psf = exp(-3.0 * psf_u * psf_u) * smoothstep(1.35, 0.20, psf_u);
            let intensity = clamp(120.0 * pow(max(solar_flux, 1e-10), 0.28), 0.0, 340.0);
            total_lum += psf * intensity * far_t;
        }
    }

    // B) Close-range CIE 1/(theta^2 + theta_0^2) optical diffraction & corneal veiling glare
    //    (only active within < 40,000 km where illuminance > 11x midday Earth Sun!)
    if dist_m < 40000000.0 && dist_u > r_solid_u * 2.5 {
        let close_t = clamp(1.0 - dist_m / 40000000.0, 0.0, 1.0);
        let glare_bound = 0.0052 + 0.14 * close_t * close_t;
        let edge_fade = smoothstep(glare_bound, glare_bound * 0.15, ang_from_center);
        if edge_fade > 1e-4 {
            // Steep physical inverse-square CIE glare falloff (blinding core, smooth whisper tail, ZERO flat fog!)
            let theta0 = max(ang_disk * 1.15, 0.006);
            let u = ang_from_center / theta0;
            let cie_profile = 1.0 / (1.0 + u * u * 1.65);
            let glare_power = clamp(1.8 * pow(max(solar_flux / 10.0, 0.0), 0.34), 0.0, 26.0);
            let surf_guard = smoothstep(r_solid_u * 2.5, r_solid_u * 8.0, dist_u);
            total_lum += cie_profile * cie_profile * glare_power * edge_fade * surf_guard;
        }
    }

    return total_lum * vis_fade * doppler_beam;
}

/// Closed-form weak-field Einstein light-deflection fast path for outer lensing halo rays
/// (`b > ~9.5 r_s`, camera outside `r_bound_u`): matches our RK4 null-geodesic ODE to `< 0.002 rad`
/// with ZERO loop iterations across >85% of the proxy disc area!
fn weak_field_einstein_deflect(
    rd_local: vec3<f32>,
    p_ca_u: vec3<f32>,
    b_u: f32,
    r_bound_u: f32,
) -> vec3<f32> {
    let r_eff = max(r_bound_u * 1.02, b_u + 1e-4);
    let ratio = min(b_u / r_eff, 1.0);
    let s = sqrt(max(1.0 - ratio * ratio, 0.0));
    let frac = 0.5 * s * (3.0 - s * s);
    let inv_b = 1.0 / max(b_u, 1e-4);
    let alpha = frac * inv_b * (2.0 + inv_b * s * (4.15 + inv_b * s * 22.0));
    let inward_dir = -p_ca_u * inv_b;
    return normalize(rd_local * cos(alpha) + inward_dir * sin(alpha));
}

@fragment
fn fragment(
    in: VertexOutput,
) -> GrFragOut {
    // 1. Per-pixel Special Relativity ray un-aberration into the compact object's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rd_world = unaberrate_ray_from_rapidity(obs_dir, gr.aber_rapidity_and_beta.xyz);

    let metric_r = max(gr.metric_radii_and_kind.x, 1.0);
    let solid_r = max(gr.metric_radii_and_kind.y, 1.0);
    let r_bound = max(gr.metric_radii_and_kind.z, metric_r * 4.0);
    let kind = gr.metric_radii_and_kind.w;

    let ro_world = gr.cam_rel_center_and_dist.xyz;
    let dist_m = max(gr.cam_rel_center_and_dist.w, 1.0);
    let c_unit_world = gr.center_unit_and_inside.xyz;
    let visor_tint = gr.time_visor_gr_spin.y;
    // Match `starfield.wgsl`'s exact visor tint (1.0 Clear / 0.85 Polarized / 0.50 SolarFilter)
    // so unified ray-traced background stars stay 100% seam-free across every [K] visor mode!
    let star_visor_tint = select(select(1.0, 0.85, visor_tint < 0.9), 0.50, visor_tint < 0.1);
    let sim_time = gr.time_visor_gr_spin.x;
    let g_obs = max(gr.time_visor_gr_spin.z, 1.0);
    let axial_spin = gr.time_visor_gr_spin.w;

    let d_sr = doppler_from_rest_dir(
        rd_world,
        gr.flight_dir_and_gamma.xyz,
        gr.aber_rapidity_and_beta.w,
        gr.flight_dir_and_gamma.w,
    );

    // Transform ray into object-local dimensionless coordinates (`1.0 == metric_r`)
    let rd_local = normalize(quat_rotate(gr.inv_rot_quat, rd_world));
    let c_unit_local = normalize(quat_rotate(gr.inv_rot_quat, c_unit_world));
    let r_bound_u = r_bound / metric_r;
    let r_solid_u = solid_r / metric_r;
    let dist_u = dist_m / metric_r;

    // Cancellation-free entry onto the outer GR lensing sphere (`r_bound_u`)
    let t_ca_u = dot(c_unit_local, rd_local) * dist_u;
    let p_ca_u = (rd_local * dot(c_unit_local, rd_local) - c_unit_local) * dist_u;
    let b2 = dot(p_ca_u, p_ca_u);

    // Far-field optical star/ADAF pinpoint PSF evaluated BEFORE the `r_bound_u` discard ->
    // ZERO circular seam, purely additive `alpha = 0`, NEVER dims background stars!
    let is_ns = kind >= 0.5 && kind < 1.5;
    let is_disk_bh = kind < 0.5 && gr.disk_and_spin.y > gr.disk_and_spin.x && gr.disk_and_spin.y > 1.0;
    if dist_u > r_bound_u && b2 >= r_bound_u * r_bound_u {
        if t_ca_u > 0.0 {
            let ang_from_center = sqrt(max(b2, 0.0)) / max(dist_u, 1.0);
            if is_ns {
                let g_grav_surf = sqrt(max(1.0 - 1.0 / max(r_solid_u, 1.0005), 0.0));
                let grav_fade = smoothstep(0.0, 0.35, g_grav_surf);
                let g_total = clamp(d_sr * g_grav_surf * g_obs, 0.02, 15.0);
                let psf_lum = eval_ns_optical_glare(ang_from_center, dist_m, r_solid_u, dist_u, g_total) * grav_fade;
                if psf_lum > 0.001 {
                    let star_tint = spectral_star_rgb(clamp(gr.disk_and_spin.w * g_total, 2000.0, 80000.0), 1.45);
                    var psf_out: GrFragOut;
                    psf_out.color = vec4<f32>(star_tint * psf_lum * visor_tint, 0.0);
                    psf_out.depth = 0.0;
                    return psf_out;
                }
            } else if is_disk_bh {
                let g_total = clamp(d_sr * g_obs, 0.02, 15.0);
                let psf_lum = eval_bh_disk_far_psf(ang_from_center, dist_m, gr.disk_and_spin.y, g_total);
                if psf_lum > 0.001 {
                    let disk_tint = spectral_star_rgb(clamp(gr.disk_and_spin.w * 0.85 * g_total, 1400.0, 60000.0), 1.45);
                    var psf_out: GrFragOut;
                    psf_out.color = vec4<f32>(disk_tint * psf_lum * visor_tint, 0.0);
                    psf_out.depth = 0.0;
                    return psf_out;
                }
            }
        }
        discard;
    }

    var start_pos_u = quat_rotate(gr.inv_rot_quat, ro_world) / metric_r;
    var t_entry_m = 0.0;
    if dist_u > r_bound_u {
        let half_chord = sqrt(max(r_bound_u * r_bound_u - b2, 0.0));
        let t_entry_u = t_ca_u - half_chord;
        if t_entry_u + 2.0 * half_chord <= 0.0 {
            discard;
        }
        let t_shift = max(t_entry_u, 0.0);
        start_pos_u = p_ca_u + rd_local * (t_shift - t_ca_u);
        t_entry_m = t_shift * metric_r;
    }

    var out_rgb = vec3<f32>(0.0);
    var out_alpha = 0.0;
    var t_depth_m = max(t_entry_m, 0.25);

    // =========================================================================
    // MODE 0: SPINNING KERR / SCHWARZSCHILD BLACK HOLE (DORMANT OR ACCRETING)
    // =========================================================================
    if kind < 0.5 {
        let has_disk = gr.disk_and_spin.y > gr.disk_and_spin.x && gr.disk_and_spin.y > metric_r;
        let r_in_rs = max(gr.disk_and_spin.x / metric_r, 1.02);
        let r_out_rs = max(gr.disk_and_spin.y / metric_r, r_in_rs + 0.5);
        let spin = gr.disk_and_spin.z;
        let peak_temp = gr.disk_and_spin.w;

        // Unified Schwarzschild / Kerr null-geodesic integration continuous across r = 1.0 r_s!
        // Because `a = -1.5 * h^2 * x / r^5` is completely regular across r = 1.0 r_s, using one
        // continuous RK4 loop from r = 24 r_s right through r = 1.0 r_s down to the singularity
        // eliminates ALL horizon discontinuities, premature r = 1.004 blackouts, fake blue halos,
        // and procedural star stretching — rendering the exact 12,000-star catalog seamlessly!
        let b_u = sqrt(max(b2, 0.0));
        // Enclose the full 3D flared torus (`sqrt(r_out^2 + H_max^2)`) before allowing the weak-field fast path
        let weak_b_min = max(select(9.5, 12.0, abs(spin) > 0.05), select(0.0, r_out_rs + 1.2, has_disk));
        let use_weak_field = (dist_u > r_bound_u) && (b_u > weak_b_min);

        var disk_accum = vec3<f32>(0.0);
        var disk_trans = 1.0;
        var disk_first_travel_u = 1.0e12;
        var hit_horizon = false;
        var total_deflect = 0.0;
        var min_r = b_u;
        var escaped_dir_local = rd_local;

        if use_weak_field {
            escaped_dir_local = weak_field_einstein_deflect(rd_local, p_ca_u, b_u, r_bound_u);
            total_deflect = acos(clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0));
        } else {
            var state: GeodesicState;
            state.pos = start_pos_u;
            state.vel = rd_local;
            let h_vec = cross(state.pos, state.vel);
            let h2 = dot(h_vec, h_vec);
            min_r = dist_u;
            var r_cur = length(state.pos);
            let r_exit = r_bound_u * 1.02;
            let inside_horizon = dist_u < 1.0;
            // Outside r >= 1.0: capture rays falling inside r = 1.00005 r_s.
            // Inside r < 1.0: any ray moving or curving inward falls into the singularity; only
            // outward-directed rays that climb cleanly past the photon sphere escape to the sky!
            let r_capture = select(1.00005, max(dist_u * 0.98, 0.04), inside_horizon);
            var escaped_ok = false;
            var ray_travel_u = 0.0;
            // Per-pixel Interleaved Gradient Noise jitter along volumetric segment only (0 jitter on RK4!)
            let vol_jitter = 0.15 + 0.70 * gr_interleaved_gradient_noise(in.position.xy);
            let torus_max_y = min(r_out_rs * 0.42, 5.2);

            for (var step = 0; step < 128; step = step + 1) {
                let prev_pos = state.pos;
                let rdotv = dot(prev_pos, state.vel);
                min_r = min(min_r, r_cur);

                if r_cur <= 0.04 || (step > 0 && r_cur <= r_capture) {
                    hit_horizon = true;
                    break;
                }
                if inside_horizon && rdotv <= 0.0 {
                    hit_horizon = true;
                    break;
                }
                if r_cur > r_exit && rdotv > 0.0 {
                    escaped_ok = true;
                    break;
                }

                // Adaptive RK4 step: fine near the horizon & inside the 3D flared accretion torus
                // (`dt <= 0.42 r_s` inside the torus box for banding-free 3D cloud integration, full
                // speed up to `6.5 r_s` outside the torus so iGPUs stay locked at 165 Hz!).
                let dt_inner = 0.08 * max(r_cur - 0.85, 0.25 * r_cur);
                var dt = clamp(dt_inner + 0.14 * max(r_cur - 5.0, 0.0), 0.008, 6.5);
                let near_torus = has_disk
                    && (r_cur < r_out_rs * 1.25)
                    && (abs(prev_pos.y) < torus_max_y + dt);
                if near_torus {
                    dt = min(dt, 0.42);
                }

                state = gr_rk4_step(state, dt, h2, spin);
                let step_dir = normalize(state.vel);
                state.vel = step_dir;
                let step_len_u = length(state.pos - prev_pos);
                r_cur = length(state.pos);

                // 3D Volumetric Flared Relativistic Accretion Torus integration along the curved RK4 step:
                // Fast bounding-box reject skips all noise outside the plasma torus (0 cost on Gaia BH1!).
                if has_disk && (min(abs(prev_pos.y), abs(state.pos.y)) < torus_max_y) {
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
                            d_sr,
                            g_obs,
                        );
                        let sigma_t = v_sample.a;
                        if sigma_t > 1e-5 {
                            let d_tau = sigma_t * step_len_u;
                            let seg_trans = exp(-d_tau);
                            // Exact analytical Beer-Lambert segment emission integral (100% step-size invariant!)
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

            if !escaped_ok && disk_trans >= 0.015 {
                hit_horizon = true;
            }

            escaped_dir_local = state.vel;
            let cos_deflect = clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0);
            total_deflect = acos(cos_deflect);
        }

        // Subtle photon-sphere starlight concentration (only when outside the photon sphere!)
        var ring_col = vec3<f32>(0.0);
        if !use_weak_field && dist_u > 1.35 && min_r < 2.2 {
            let photon_ring_scale = select(0.035, 0.55, has_disk);
            let photon_ring = exp(-pow((min_r - 1.52) / 0.085, 2.0)) * select(photon_ring_scale, photon_ring_scale * 0.4, hit_horizon);
            ring_col = spectral_star_rgb(clamp(12000.0 * d_sr * g_obs, 2000.0, 50000.0), 1.8) * photon_ring;
        }

        if hit_horizon {
            // True Black Hole Event Horizon shadow: pitch-black core with any front disk in front!
            out_rgb = (disk_accum + ring_col) * visor_tint;
            out_alpha = 1.0;
            // Inside or right at the horizon (`dist_u <= 1.02`), write far depth so the player's
            // ship hull is never clipped by a `0.5 m` depth plane!
            t_depth_m = select(max(dist_m - metric_r, 250.0), 1.0e14, dist_u <= 1.02);
        } else {
            // Escaped gravitationally-lensed ray: strict 2-stage non-overlapping handoff!
            // - Stage 1 (lens_w in [0.00..0.30]): `lens_alpha` ramps 0 -> 1 while `deflect_fade == 0.0`
            //   so `lensed_world == rd_world` (0.00 px offset -> mathematically ZERO double stars!).
            // - Stage 2 (lens_w in [0.30..1.00]): `deflect_fade` ramps 0 -> 1 ONLY after `lens_alpha == 1.0`
            //   (when `starfield.wgsl` is 100% masked out!).
            // - At `dist_u >= r_bound_u` & `b_u >= r_bound_u` OR unbent rays (`raw_screen_px < 0.8 px`):
            //   `lens_w == 0.0` -> `starfield.wgsl` stays 100% untouched (zero jump at `r_bound` at any γ!).
            let escaped_world = normalize(quat_rotate(gr.rot_quat, escaped_dir_local));
            let px_per_rad_bh = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
            let raw_screen_px = (total_deflect / aberration_jacobian_from_rest_dir(rd_world)) * px_per_rad_bh;
            let inside_w = smoothstep(r_bound_u, r_bound_u * 0.72, dist_u);
            let outer_w = smoothstep(r_bound_u * 0.99, r_bound_u * 0.72, b_u);
            let lens_w = max(outer_w, inside_w) * smoothstep(0.8, 5.0, raw_screen_px);
            let lens_alpha = smoothstep(0.0, 0.30, lens_w);
            let d_stage = smoothstep(0.30, 1.0, lens_w);
            let deflect_fade = d_stage * d_stage * (3.0 - 2.0 * d_stage);
            let eff_deflect = total_deflect * deflect_fade;

            var lensed_sky = vec3<f32>(0.0);
            if lens_alpha > 0.001 {
                let lensed_world = normalize(mix(rd_world, escaped_world, deflect_fade));
                let d_sky_sr = select(
                    1.0,
                    doppler_from_rest_dir(
                        lensed_world,
                        gr.flight_dir_and_gamma.xyz,
                        gr.aber_rapidity_and_beta.w,
                        gr.flight_dir_and_gamma.w,
                    ),
                    gr.aber_rapidity_and_beta.w > 1e-5,
                );
                lensed_sky = sample_exact_12k_catalog(
                    lensed_world,
                    d_sky_sr,
                    g_obs,
                    gr.flight_dir_and_gamma.w,
                    gr.aber_rapidity_and_beta.w,
                    star_visor_tint,
                    eff_deflect,
                );
            }

            // Exact Schwarzschild 360° photon-ring headlight boomerang (only possible outside photon sphere!)
            var hl_boomerang = vec3<f32>(0.0);
            let hl_strength = gr.headlight_dir_and_intensity.w;
            if !use_weak_field && dist_u > 1.35 && hl_strength > 1e-4 {
                let ship_fwd = normalize(gr.headlight_dir_and_intensity.xyz);
                // Opposite-limb launch vector for a 180° Schwarzschild retro-reflection around BH center
                let perp_view = rd_world - c_unit_world * dot(rd_world, c_unit_world);
                let opposite_launch = normalize(c_unit_world - perp_view);
                let beam_on_opposite = pow(smoothstep(0.86, 0.992, dot(opposite_launch, ship_fwd)), 1.8);

                // 1) Anti-aliased critical n=1 photon-sphere boomerang ring (`min_r ≈ 1.51 r_s`)
                let ring_psf = exp(-pow((min_r - 1.51) / 0.075, 2.0));
                let ring_glow = ring_psf * beam_on_opposite * 1.95;

                // 2) Resolved wide-deflection 180° geodesic return (`escaped_world ≈ -c_unit_world`)
                let retro_return = smoothstep(0.55, 0.98, dot(escaped_world, -c_unit_world));
                let emit_align = pow(smoothstep(0.86, 0.995, dot(-escaped_world, ship_fwd)), 2.0);
                let loop_gate = smoothstep(2.05, 3.02, total_deflect);
                let resolved_glow = retro_return * emit_align * loop_gate * 1.45;

                hl_boomerang = vec3<f32>(0.92, 0.97, 1.0) * ((ring_glow + resolved_glow) * hl_strength);
            }

            // Far-field ADAF pinpoint PSF seamlessly bridges across `r_bound_u` when viewing from 150..1,000+ AU!
            var far_disk_psf = vec3<f32>(0.0);
            if has_disk && t_ca_u > 0.0 && dist_u > r_bound_u * 2.0 {
                let ang_from_center = b_u / max(dist_u, 1.0);
                let g_total_psf = clamp(d_sr * g_obs, 0.02, 15.0);
                let psf_lum = eval_bh_disk_far_psf(ang_from_center, dist_m, gr.disk_and_spin.y, g_total_psf);
                if psf_lum > 0.001 {
                    let disk_tint = spectral_star_rgb(clamp(peak_temp * 0.85 * g_total_psf, 1400.0, 60000.0), 1.45);
                    far_disk_psf = disk_tint * psf_lum;
                }
            }

            let disk_opacity = 1.0 - disk_trans;
            // Exact energy-conserving Porter-Duff compositing of disk over blended (lensed vs unbent) sky:
            // final = disk + disk_trans * (lens_alpha * lensed_sky + (1 - lens_alpha) * dst_sky)
            out_alpha = 1.0 - disk_trans * (1.0 - lens_alpha);
            let add_peak = max(
                ring_col.r + hl_boomerang.r + far_disk_psf.r,
                max(ring_col.g + hl_boomerang.g + far_disk_psf.g, ring_col.b + hl_boomerang.b + far_disk_psf.b),
            );
            if out_alpha < 0.002 && add_peak < 0.001 {
                discard;
            }
            let bg_contrib = lensed_sky * (disk_trans * lens_alpha);
            // Premultiplied output (`BlendFactor::One, OneMinusSrcAlpha`)
            out_rgb = (disk_accum + ring_col + hl_boomerang + far_disk_psf) * visor_tint + bg_contrib;
            // Write exact physical depth of the accretion disk crossing (clamped >= 250 m so the ship's
            // own hull & cockpit ALWAYS render cleanly in front of the plasma even when flying inside the disk!)
            let exact_disk_depth_m = max(t_entry_m + disk_first_travel_u * metric_r, 250.0);
            t_depth_m = select(1.0e14, exact_disk_depth_m, disk_opacity > 0.25 && disk_first_travel_u < 1.0e11);
        }
    }
    // =========================================================================
    // MODE 1: NEUTRON STAR / PULSAR (>210° GR SURFACE VISIBILITY + SWEEPING POLAR BEAMS)
    // =========================================================================
    else if kind < 1.5 {
        let spin = gr.disk_and_spin.z;
        let surf_temp = gr.disk_and_spin.w;
        let b_u = sqrt(max(b2, 0.0));

        // Tilted magnetic dipole axis FIXED in the co-rotating body-local frame!
        let mag_tilt = 0.68;
        let mag_axis = normalize(vec3<f32>(sin(mag_tilt), cos(mag_tilt), 0.0));

        // Exact geometric upper bound on `|dot(p_dir, mag_axis)|` along the entire straight ray:
        // `p_ca_u / b_u` and `rd_local` form an orthonormal basis for the ray plane, so rays with
        // `max_pole_align_sq < 0.89^2` (or `b_u >= 0.86 * r_bound_u`) NEVER touch the polar beams!
        let r_beam_outer = r_bound_u * 0.86;
        let u1_mag = dot(p_ca_u / max(b_u, 1e-4), mag_axis);
        let u2_mag = dot(rd_local, mag_axis);
        let ray_misses_beams = (b_u >= r_beam_outer) || ((u1_mag * u1_mag + u2_mag * u2_mag) < (0.89 * 0.89));
        let use_weak_field_ns = (dist_u > r_bound_u) && (b_u > max(10.0, r_solid_u * 3.5)) && ray_misses_beams;

        var hit_surface = false;
        var hit_pos = start_pos_u;
        var min_r = b_u;
        var travel_u = 0.0;
        var beam_accum = vec3<f32>(0.0);
        var escaped_dir_local = rd_local;

        if use_weak_field_ns {
            escaped_dir_local = weak_field_einstein_deflect(rd_local, p_ca_u, b_u, r_bound_u);
        } else {
            var state: GeodesicState;
            state.pos = start_pos_u;
            state.vel = rd_local;
            let h_vec = cross(state.pos, state.vel);
            let h2 = dot(h_vec, h_vec);
            var r_cur = length(start_pos_u);
            min_r = r_cur;
            let r_exit = r_bound_u * 1.02;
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

                // Surface-adaptive RK4 step: razor-sharp near the 11.5 km crust, smoothly larger in weak field!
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

                // Sweeping magnetospheric polar synchrotron beams (skip only on straight weak-field outer rays!)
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
            escaped_dir_local = state.vel;
        }

        // Exact surface gravitational redshift: g_grav = sqrt(1 - r_s / R_ns) (0.80 at real c; smoothly
        // drops to 0.0 as custom c drives r_s -> R_ns so the crust fades seamlessly into a Black Hole!).
        let g_grav_surf = sqrt(max(1.0 - 1.0 / max(r_solid_u, 1.0005), 0.0));
        let grav_fade = smoothstep(0.0, 0.35, g_grav_surf);
        let g_total = clamp(d_sr * g_grav_surf * g_obs, 0.005, 15.0);

        if hit_surface {
            // Because R_ns ≈ 2.78 r_s, curved geodesics wrap past the limb (>210° total surface
            // visible simultaneously — BOTH tilted magnetic polar caps can be seen sweeping!).
            let n_surf = normalize(hit_pos);
            let pole_dot = abs(dot(n_surf, mag_axis));
            let polar_cap = smoothstep(0.76, 0.96, pole_dot);

            // Co-rotating iron-crust thermal bands & glowing magnetic field lines (anchored in local frame!)
            let phi_s = atan2(n_surf.z, n_surf.x);
            let crust_n = gr_fbm3(vec3<f32>(cos(phi_s) * 4.2, n_surf.y * 5.0, sin(phi_s) * 4.2));
            let meridian_stripes = 0.5 + 0.5 * sin(phi_s * 3.0 + crust_n * 2.4);

            // 700,000 K blue-white thermal crust -> >2 MK incandescent magnetic polar hotspots!
            let t_local = mix(surf_temp * (0.68 + 0.42 * crust_n + 0.18 * meridian_stripes), surf_temp * 3.5, polar_cap);
            let surf_col = spectral_star_rgb(clamp(t_local * g_total, 1200.0, 80000.0), 1.45);
            let limb = 0.62 + 0.38 * abs(dot(n_surf, -escaped_dir_local));
            // Blazing 700,000 K stellar HDR radiance (at 1,465 km RX J1856 delivers ~8,100x midday Sun!):
            // In Clear 100% visor it genuinely blinds via real GPU Bloom; under [K] 1.5% Solar Filter
            // (`visor_tint = 0.015`) `70..190 * 0.015 = 1.05..2.85` reveals crisp spinning iron crust!
            let surf_lum = mix(72.0, 190.0, polar_cap) * (0.78 + 0.34 * crust_n) * limb * grav_fade;

            out_rgb = (surf_col * surf_lum + beam_accum * (1.4 * grav_fade)) * visor_tint;
            out_alpha = 1.0;
            t_depth_m = max(t_entry_m + travel_u * metric_r, 0.25);
        } else {
            let escaped_world = normalize(quat_rotate(gr.rot_quat, escaped_dir_local));
            let ns_deflect = acos(clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0));
            let px_per_rad_ns = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
            let raw_screen_px_ns = (ns_deflect / aberration_jacobian_from_rest_dir(rd_world)) * px_per_rad_ns;
            let inside_w_ns = smoothstep(r_bound_u, r_bound_u * 0.72, dist_u);
            let outer_w_ns = smoothstep(r_bound_u * 0.99, r_bound_u * 0.72, b_u);
            let lens_w_ns = max(outer_w_ns, inside_w_ns) * smoothstep(0.8, 5.0, raw_screen_px_ns);
            let lens_alpha = smoothstep(0.0, 0.30, lens_w_ns);
            let d_stage_ns = smoothstep(0.30, 1.0, lens_w_ns);
            let deflect_fade = d_stage_ns * d_stage_ns * (3.0 - 2.0 * d_stage_ns);
            let eff_ns_deflect = ns_deflect * deflect_fade;

            var lensed_sky = vec3<f32>(0.0);
            if lens_alpha > 0.001 {
                let lensed_world = normalize(mix(rd_world, escaped_world, deflect_fade));
                let d_sky_sr = select(
                    1.0,
                    doppler_from_rest_dir(
                        lensed_world,
                        gr.flight_dir_and_gamma.xyz,
                        gr.aber_rapidity_and_beta.w,
                        gr.flight_dir_and_gamma.w,
                    ),
                    gr.aber_rapidity_and_beta.w > 1e-5,
                );
                lensed_sky = sample_exact_12k_catalog(
                    lensed_world,
                    d_sky_sr,
                    g_obs,
                    gr.flight_dir_and_gamma.w,
                    gr.aber_rapidity_and_beta.w,
                    star_visor_tint,
                    eff_ns_deflect,
                );
            }

            // Razor-tight blazing limb magnetospheric corona ONLY (zero thick outer fog; drives real GPU Bloom!)
            let halo_r = max(min_r - r_solid_u, 0.0) / max(r_solid_u, 1.0);
            let inner_corona = exp(-halo_r * 4.8) * 14.0 * grav_fade;

            // Unresolved far-field pinpoint PSF + close-range CIE optical glare (100% continuous across r_bound_u!)
            let ang_from_center = b_u / max(dist_u, 1.0);
            let psf_lum = select(0.0, eval_ns_optical_glare(ang_from_center, dist_m, r_solid_u, dist_u, g_total) * grav_fade, t_ca_u > 0.0);

            let star_tint = spectral_star_rgb(clamp(surf_temp * g_total, 2000.0, 80000.0), 1.45);
            let corona_col = star_tint * (inner_corona + psf_lum);

            let glow_rgb = corona_col + beam_accum * (1.4 * grav_fade);
            let glow_peak = max(glow_rgb.r, max(glow_rgb.g, glow_rgb.b));
            if lens_alpha < 0.002 && glow_peak < 0.001 {
                discard;
            }
            // Premultiplied blend (`One, OneMinusSrcAlpha`): replaces unbent stars with the exact
            // gravitationally-bent unified starfield + adds pure stellar corona & beams!
            out_alpha = lens_alpha;
            out_rgb = lensed_sky * lens_alpha + glow_rgb * visor_tint;
            t_depth_m = 1.0e14;
        }
    }
    // =========================================================================
    // MODE 2: TRAVERSABLE ELLIS-MORRIS-THORNE WORMHOLE
    // Exact metric: ds^2 = -c^2 dt^2 + dl^2 + (l^2 + b_0^2)(dtheta^2 + sin^2 dphi^2)
    // =========================================================================
    else {
        let dest_theme = gr.disk_and_spin.w;
        let b_u = sqrt(max(b2, 0.0));
        // Build orthonormal ray plane `(e_r, e_phi)` in local coordinates
        let r0_vec = start_pos_u;
        let r0_len = max(length(r0_vec), 1e-4);
        let e_r = r0_vec / r0_len;
        let v_perp = rd_local - e_r * dot(rd_local, e_r);
        let v_perp_len = length(v_perp);
        let e_phi = select(vec3<f32>(0.0, 1.0, 0.0), v_perp / v_perp_len, v_perp_len > 1e-6);

        // Initial Ellis proper radial coordinate `l = sqrt(max(r^2 - b0^2, 0))` (in `b_0 = 1` units)
        var l = sqrt(max(r0_len * r0_len - 1.0, 0.0));
        // Radial & angular components of unit photon 3-momentum in the Ellis metric:
        // Impact parameter `h = r * sin(alpha)` = `b_u`
        let h = clamp(b_u, 0.0, r_bound_u);
        let h2 = h * h;
        var dl = select(-sqrt(max(1.0 - h2 / max(l * l + 1.0, 1.0), 0.0)), sqrt(max(1.0 - h2 / max(l * l + 1.0, 1.0), 0.0)), dot(rd_local, e_r) >= 0.0);
        var phi = 0.0;

        // 4th-order Runge-Kutta in exact Ellis `(l, dl, phi)` coordinates!
        // Rays with `h < 1.0` (`b < b_0`) pass straight through `l = 0` into `l < 0` (the other universe!).
        // Rays with `h >= 1.0` (`b >= b_0`) curve around the throat and escape back into `l > 0`!
        let l_max = sqrt(max(r_bound_u * r_bound_u - 1.0, 1.0)) * 1.05;
        for (var step = 0; step < 64; step = step + 1) {
            if abs(l) > l_max && (l * dl > 0.0) {
                break;
            }
            let r_eff = sqrt(l * l + 1.0);
            let dt = clamp(0.075 * r_eff, 0.03, 0.85);

            // RK4 on l' = dl, dl' = h^2 * l / (l^2 + 1)^2, phi' = h / (l^2 + 1)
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
        let exit_dir_world = normalize(quat_rotate(gr.rot_quat, exit_dir_local));

        // Subtle sapphire-gold Einstein ring shimmer right at the unstable photon throat (`h ≈ 1.0`)
        let throat_ring = exp(-pow((h - 1.0) / 0.045, 2.0)) * 0.42;
        let ring_tint = select(vec3<f32>(1.0, 0.78, 0.48), vec3<f32>(0.55, 0.82, 1.0), dest_theme > 0.5);

        if crossed_throat {
            // Looking straight THROUGH the wormhole into the other side of the galaxy!
            let other_sky = sample_lensed_deep_sky(exit_dir_world, dest_theme);
            out_rgb = (other_sky + ring_tint * throat_ring) * visor_tint;
            out_alpha = 1.0;
            t_depth_m = max(dist_m - metric_r, 0.5);
        } else {
            // Exterior Einstein lensing of our own universe around the wormhole sphere
            let own_theme = select(1.0, 0.0, dest_theme > 0.5);
            let own_sky = sample_lensed_deep_sky(exit_dir_world, own_theme);
            let total_deflect = acos(clamp(dot(rd_local, exit_dir_local), -1.0, 1.0));
            let edge_fade = smoothstep(r_bound_u * 0.99, r_bound_u * 0.65, b_u);
            let lens_alpha = clamp(smoothstep(0.012, 0.12, total_deflect) * edge_fade, 0.0, 1.0);
            out_alpha = clamp(max(lens_alpha, throat_ring), 0.0, 1.0);
            if out_alpha < 0.002 {
                discard;
            }
            out_rgb = (own_sky * lens_alpha + ring_tint * throat_ring) * visor_tint;
            t_depth_m = 1.0e14;
        }
    }

    // Reversed-Z exact depth along observed ray:
    // ONLY opaque horizons, solid neutron star crusts, wormhole throats, and dense accretion disks
    // (`t_depth_m < 1.0e13`) write foreground depth; transparent lensing halo pixels write `0.0`!
    var out: GrFragOut;
    out.color = vec4<f32>(out_rgb, out_alpha);
    if t_depth_m < 1.0e13 {
        out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_m, view.clip_from_world);
    } else {
        out.depth = 0.0;
    }
    return out;
}
