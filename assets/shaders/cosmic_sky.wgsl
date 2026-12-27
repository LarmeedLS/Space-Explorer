#define_import_path space_explorer::cosmic_sky

#import space_explorer::spectral::{
    spectral_blackbody_rgb,
    star_relativistic_beaming_ex,
}

// =============================================================================
// SPACE-EXPLORER — UNIFIED COSMIC ELECTROMAGNETIC SKY CONTINUUM
// =============================================================================
// Shared across the unified flat & curved celestial sky shaders (`unified_sky_common.wgsl`,
// `unified_sky_flat.wgsl`, `unified_sky_curved.wgsl`) and ship hull sky reflections (`ship_sky_ibl.wgsl`).
//
// Evaluates three real physical cosmological/galactic radiation bands shifted by
// any local relativistic Doppler + gravitational redshift factor `d_local`:
//   1. ~20 K Warm Galactic Dust (Cosmic Infrared Background — CIB), concentrated
//      along the Milky Way galactic plane: emerges first at gamma ~ 15.120.
//   2. 2.7255 K Cosmic Microwave Background (CMB) exact Planckian blackbody:
//      ignites at gamma ~ 150.2,000 into crimson -> orange -> solar white -> blue.
//   3. Milky Way Synchrotron Radio Continuum (free relativistic electrons spiraling
//      in the galactic magnetic field, power-law I(nu) ~ nu^-0.7, lambda ~ 10cm..10m):
//      emerges at gamma ~ 10,000..1,000,000+ after the CMB shrinks to an X-ray
//      pinpoint, producing an authentic glowing relativistic disk/halo dead ahead.
// =============================================================================

// Exact J2000 Galactic North Pole (`b = +90 deg`), Galactic Center (`l = 0, b = 0`, Sgr A*),
// and Galactic East (`l = +90 deg, b = 0`, Cygnus) in Bevy's J2000 Heliocentric Ecliptic frame
// (tilted 60.19 deg from the Solar System ecliptic +Y).
const GALACTIC_NORTH: vec3<f32> = vec3<f32>(-0.867666, 0.497147, 0.000352);
const GALACTIC_CENTER_DIR: vec3<f32> = vec3<f32>(-0.054876, -0.096477, 0.993821);
const GALACTIC_EAST_DIR: vec3<f32> = vec3<f32>(0.494109, 0.862286, 0.110991);

// True 16-band CIE 1931 Planck blackbody color for the CMB:
// Naturally progresses from ruby crimson (800 K) -> fiery orange -> solar white (5,778 K) ->
// icy blue-white Rayleigh-Jeans limit (~(0.29, 0.43, 1.0) above 20,000 K), matching Sol and
// real O/B-type stars (white-hot center with sky-blue halo, never artificial #0000FF cobalt).
fn cmb_spectral_linear_rgb(temp_kelvin: f32) -> vec3<f32> {
    return spectral_blackbody_rgb(temp_kelvin);
}

// Solar-calibrated HDR radiance curve for CMB blackbody temperature
// (matches src/stars.rs::cmb_blackbody_hdr_radiance):
fn cmb_blackbody_hdr_radiance(temp_kelvin: f32) -> f32 {
    if (temp_kelvin <= 500.0) {
        return 0.0;
    }

    let onset_t = clamp((temp_kelvin - 500.0) / 400.0, 0.0, 1.0);
    let onset = onset_t * onset_t * (3.0 - 2.0 * onset_t);

    let u = (temp_kelvin - 500.0) / 5278.0;
    var raw: f32 = 0.0;
    if (u <= 1.0) {
        raw = 0.45 + 21.55 * u * u;
    } else {
        let log_t = clamp((log(temp_kelvin) - log(5778.0)) / (log(16000.0) - log(5778.0)), 0.0, 1.0);
        let smooth_t = log_t * log_t * (3.0 - 2.0 * log_t);
        raw = mix(22.0, 18.0, smooth_t);
    }

    return onset * raw;
}

// Evaluates the unified 3-band cosmic electromagnetic continuum (Interstellar Dust CIB/CMZ +
// 2.7255 K CMB + Milky Way Synchrotron Radio) for a ray arriving from rest direction `rest_dir`
// with total frequency shift `d_local = nu_obs / nu_emit` and Galactic Core proximity `bulge_wrap` [0..1].
// - Outer Milky Way / Solar Neighborhood (`bulge_wrap = 0`): cold ~20 K ISM/CIB dust (145 um),
//   igniting crimson-red at d_local > 24 (gamma ~ 13).
// - Galactic Center Central Molecular Zone (`bulge_wrap = 1`): warmer ~48 K CMZ dust (60 um,
//   Herschel/SOFIA), still completely dark at rest, shifting into visible crimson -> amber -> gold
//   sooner under relativistic boost (d_local > 10, gamma ~ 5) and fading into UV once T_eff > 12,000 K.
fn eval_cosmic_continuum_ex(
    rest_dir: vec3<f32>,
    d_local: f32,
    visor_scale: f32,
    bulge_wrap: f32,
) -> vec3<f32> {
    if (d_local <= 9.5 || visor_scale <= 0.0) {
        return vec3<f32>(0.0);
    }
    var total_hdr = vec3<f32>(0.0);

    let d_n = normalize(rest_dir);
    let bw = clamp(bulge_wrap, 0.0, 1.0);

    // Galactic plane concentration (strongest within +/-16 deg of Milky Way equator, plus diffuse CIB halo)
    let gal_sin_b = abs(dot(d_n, GALACTIC_NORTH));
    let gal_plane = 0.22 + 0.78 * exp(-gal_sin_b * gal_sin_b * 18.0);

    // 1. Interstellar Thermal Dust (20 K outer ISM/CIB -> 48 K Galactic Center CMZ)
    let dust_rest_k = mix(20.0, 48.0, bw);
    let dust_temp_k = d_local * dust_rest_k;
    if (dust_temp_k > 480.0 && dust_temp_k < 36000.0) {
        let dust_on = smoothstep(480.0, 1250.0, dust_temp_k);
        let dust_uv_fade = 1.0 - smoothstep(8500.0, 32000.0, dust_temp_k);
        let dust_rgb = spectral_blackbody_rgb(min(dust_temp_k, 14000.0));
        // Subtle 3D wispy molecular-cloud filament modulation along the galactic plane
        let dust_fil = mw_fbm3(d_n * 6.5 + vec3<f32>(2.3, -4.1, 1.7));
        let fil_mod = mix(0.62, 0.42 + 0.96 * dust_fil, exp(-gal_sin_b * gal_sin_b * 10.0));
        // Optically thin dust emissivity (~30x dimmer than optically thick CMB blackbody)
        let cmz_gain = mix(0.72, 0.56, bw);
        total_hdr += dust_rgb * (cmz_gain * gal_plane * fil_mod * dust_on * dust_uv_fade * visor_scale);
    }

    // 2. 2.7255 K Cosmic Microwave Background (CMB, lambda ~ 1.06 mm)
    //    Optically thick isotropic blackbody — dominates at gamma ~ 100..5,000 (crimson -> white -> blue).
    //    Above T > 40,000 K its peak enters EUV/X-ray, while its real Rayleigh-Jeans tail (I_nu ~ nu^2 T)
    //    keeps contributing a luminous sapphire-blue visible component (overflow-safe up to gamma = 10^12).
    let safe_d = min(max(d_local, 1e-6), 2.0e12);
    let cmb_temp_k = safe_d * 2.7255;
    if (cmb_temp_k > 500.0) {
        let bb_rgb = cmb_spectral_linear_rgb(min(cmb_temp_k, 1.0e6));
        let cmb_rj_floor = 1.0 - 0.72 * smoothstep(log(40000.0), log(1200000.0), log(max(cmb_temp_k, 1.0)));
        let radiance = cmb_blackbody_hdr_radiance(min(cmb_temp_k, 1.0e6)) * cmb_rj_floor * visor_scale;
        total_hdr += bb_rgb * radiance;
    }

    // 3. Milky Way Synchrotron Radio Continuum (free relativistic electrons spiraling in galactic B-field):
    //    Broadband power-law spectrum `I_nu ~ nu^-0.7` spanning 10+ decades of radio (100 kHz .. 100 GHz).
    //    Unlike a single-temperature blackbody, a flat power-law shifted across visible wavelengths stays
    //    brilliant broadband incandescent white all the way from gamma ~ 3,000 to gamma = 10^10+.
    let synch_onset_k = safe_d * 0.08;
    if (synch_onset_k > 450.0) {
        let synch_on = smoothstep(log(450.0), log(4500.0), log(max(synch_onset_k, 1.0)));
        let warm_to_white = smoothstep(log(450.0), log(8000.0), log(max(synch_onset_k, 1.0)));
        let synch_rgb = mix(vec3<f32>(1.0, 0.52, 0.18), vec3<f32>(1.0, 0.97, 0.93), warm_to_white);
        let synch_rad = 18.0 * synch_on * (0.45 + 0.55 * gal_plane) * visor_scale;
        total_hdr += synch_rgb * synch_rad;
    }

    return total_hdr;
}

// Convenience wrapper defaulting to Solar-neighborhood 20 K CIB dust (`bulge_wrap = 0.0`).
fn eval_cosmic_continuum(rest_dir: vec3<f32>, d_local: f32, visor_scale: f32) -> vec3<f32> {
    return eval_cosmic_continuum_ex(rest_dir, d_local, visor_scale, 0.0);
}

// Fast seam-free 3D value noise for procedural Milky Way star clouds and dark Great Rift dust lanes
// (zero textures, zero VRAM; only evaluated inside the narrow |b| < 26 deg galactic ribbon).
fn mw_hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973) + vec3<f32>(0.19, 0.37, 0.71));
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn mw_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = mw_hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = mw_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = mw_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = mw_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = mw_hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = mw_hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = mw_hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = mw_hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn mw_fbm3(p: vec3<f32>) -> f32 {
    var val = 0.0;
    var amp = 0.56;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        val += amp * mw_noise3(q);
        q = q * 2.13 + vec3<f32>(11.3, -7.9, 5.1);
        amp *= 0.48;
    }
    return val;
}

// Subtle 3D-aware diffuse Milky Way stellar band + dark Great Rift dust lane:
// - Zero extra VRAM; ~60% of high-latitude sky pixels early-out in 4 ALU ops before any noise.
// - Aligned to exact J2000 Galactic coordinates (tilted 60.19 deg from ecliptic +Y).
// - Warm golden-cream Bulge toward Sagittarius A*, cooler pale blue-silver outer arms,
//   and an organic dark interstellar dust lane (Great Rift: Cygnus -> Aquila -> Sagittarius).
// - Responds smoothly to 3D ship position (`gc_dir`, `bulge_wrap`, `plane_tilt_sin`) and
//   exact relativistic Doppler shift (`d_local`) + daytime atmospheric sky exposure (`mw_vis`).
fn eval_diffuse_milky_way(
    rest_dir: vec3<f32>,
    d_local: f32,
    doppler_enabled: bool,
    mw_vis: f32,
    gc_dir: vec3<f32>,
    bulge_wrap: f32,
    plane_tilt_sin: f32,
) -> vec3<f32> {
    if (mw_vis <= 1e-4) {
        return vec3<f32>(0.0);
    }

    let d_n = normalize(rest_dir);
    let sin_b_raw = dot(d_n, GALACTIC_NORTH);
    let sin_b = clamp(sin_b_raw - plane_tilt_sin * (1.0 - sin_b_raw * sin_b_raw), -1.0, 1.0);
    let abs_b = abs(sin_b);

    // Fast high-latitude early-out: skips all procedural fBm noise outside |b| < 26 deg when not inside the core.
    if (bulge_wrap < 0.01 && abs_b > 0.44) {
        return vec3<f32>(0.0);
    }

    let gc_n = normalize(gc_dir);
    let east_raw = cross(GALACTIC_NORTH, gc_n);
    let east_len = length(east_raw);
    let east_n = select(GALACTIC_EAST_DIR, east_raw / max(east_len, 1e-5), east_len > 1e-4);

    let cos_gc = dot(d_n, gc_n);
    let sin_l_proj = dot(d_n, east_n);
    let g_vec = vec3<f32>(cos_gc, sin_l_proj, sin_b);
    let l_rad = atan2(sin_l_proj, cos_gc);

    // 2 compact 3-octave 3D fBm samples on the galactic sphere (seam-free across all 360 deg):
    // Stretch `dust_n` tighter in galactic latitude than longitude so the Great Rift forms realistic
    // elongated wispy dust lanes rather than round dark blobs.
    let cloud_n = mw_fbm3(g_vec * 3.9);
    let dust_n = mw_fbm3(vec3<f32>(cos_gc * 5.2, sin_l_proj * 5.2, sin_b * 13.5) + vec3<f32>(4.1, -2.7, 1.9));

    // 1. Thin + thick diffuse unresolved star disk ribbon (C1-smoothly feathered to 0 at |sin b| = 0.44)
    let band_edge = smoothstep(0.44, 0.30, abs_b);
    let thin_disk = exp(-abs_b * abs_b * 78.0);
    let thick_disk = exp(-abs_b * abs_b * 17.5);
    let lon_profile = 0.36 + 0.64 * smoothstep(-0.95, 0.85, cos_gc);
    let star_clouds = 0.58 + 0.82 * cloud_n;
    let disk_energy = (0.58 * thin_disk + 0.42 * thick_disk) * band_edge * lon_profile * star_clouds * 0.036;

    // 2. Warm golden Sagittarius Galactic Bulge (oblate spheroid of unresolved K/M giants wrapping
    //    360 deg around the Galactic Center — soft warm beige-gold veil everywhere at rest, brighter
    //    along the galactic plane, and kept bloom-safe under relativistic blueshift)
    let bulge_dir_profile = pow(max(cos_gc, 0.0), 5.5) * exp(-abs_b * abs_b * 22.0) * band_edge;
    let bulge_plane_wrap = (0.58 + 0.42 * exp(-abs_b * abs_b * 5.0)) * (0.68 + 0.32 * cloud_n);
    let bulge_shape = mix(bulge_dir_profile, bulge_plane_wrap, bulge_wrap * 0.80);
    let bulge_boost = 1.0 + 1.55 * bulge_wrap;
    let bulge_energy = bulge_shape * (0.68 + 0.58 * cloud_n) * (0.050 * bulge_boost);

    // 3. Dark Great Rift dust lane (Cygnus -> Aquila -> Sagittarius -> Scorpius + Coalsack wisps)
    //    Naturally clears as you fly inside the central bulge (`bulge_wrap -> 1`) past foreground dust.
    let dust_open = 1.0 - 0.76 * bulge_wrap;
    let b_rift = 0.016 * sin(l_rad * 2.4 + 0.45) + 0.024 * (cloud_n - 0.5);
    let rift_lat = exp(-pow((sin_b - b_rift) / 0.044, 2.0));
    let rift_lon = smoothstep(-1.25, -0.35, l_rad) * (1.0 - smoothstep(1.15, 1.85, l_rad));
    let rift_mask = rift_lat * (0.24 + 0.76 * rift_lon) * smoothstep(0.24, 0.80, dust_n) * dust_open;
    let outer_dust = exp(-abs_b * abs_b * 135.0) * smoothstep(0.48, 0.88, dust_n) * 0.36 * dust_open;
    let dust_trans = clamp(1.0 - 0.76 * rift_mask - outer_dust, 0.24, 1.0);

    // 4. Smooth C1-continuous Planckian visible-band color & bloom-safe relativistic beaming:
    //    Disk ~7,400 K cool silver-white, Bulge ~4,600 K warm ivory-gold, with subtle dust reddening.
    //    Avoids the hard `min(d^3, 4.2)` wall that created a sharp-edged bright blue-white blooming
    //    sphere across the d = 1.0..1.6 locus in the Galactic Center and blurred resolved stars.
    let d_eff = select(1.0, max(d_local, 0.001), doppler_enabled);
    let disk_col = spectral_blackbody_rgb(clamp(7400.0 * d_eff, 300.0, 1.0e8));
    let bulge_col = spectral_blackbody_rgb(clamp(4600.0 * d_eff, 300.0, 1.0e8));
    let reddening = mix(vec3<f32>(1.0), vec3<f32>(1.10, 0.94, 0.78), rift_mask * 0.45);
    var beaming = 1.0;
    if (doppler_enabled) {
        if (d_eff < 1.0) {
            beaming = d_eff * d_eff * d_eff;
        } else {
            // Smooth logarithmic rise capped below the HDR bloom threshold, then genuine UV roll-off
            // as 4,600..7,400 K stellar light shifts past visible wavelengths into extreme UV (d > 10).
            let soft_rise = 1.0 + 0.85 * (1.0 - exp(-0.95 * (d_eff - 1.0)));
            let uv_rolloff = 1.0 / (1.0 + pow(max(d_eff - 10.0, 0.0) / 38.0, 1.35));
            beaming = soft_rise * uv_rolloff;
        }
    }

    let mw_hdr = (disk_col * disk_energy + bulge_col * bulge_energy) * (dust_trans * reddening * beaming);
    return mw_hdr * mw_vis;
}

// Maps real-time apparent visual magnitude V = M_V + 5*log10(d_pc / 10) to HDR (brightness, ang_rad).
// Matches `src/stars.rs::apparent_mag_to_brightness_and_ang_rad` bit-for-bit across the entire galaxy.
fn apparent_mag_to_brightness_and_ang_rad(v_mag: f32) -> vec2<f32> {
    if (v_mag <= 6.8) {
        // Exact Pogson flux^0.38: (10^(-0.4*(V-4.0)))^0.38 = 2^(-0.5049331*(V-4.0))
        let p = exp2(clamp(-0.5049331 * (v_mag - 4.0), -20.0, 20.0));
        let brightness = clamp(3.1 * p, 1.15, 28.0);
        let mag_t = clamp((6.8 - v_mag) / 8.24, 0.0, 1.0);
        var ang_rad = 0.00034 + 0.00114 * pow(mag_t, 1.55);
        if (v_mag < -1.44) {
            let extra = clamp((-1.44 - v_mag) / 10.0, 0.0, 1.0);
            ang_rad += 0.00080 * extra * extra;
        }
        return vec2<f32>(brightness, ang_rad);
    } else {
        let fade = exp2(clamp(-1.3287712 * (v_mag - 6.8), -30.0, 0.0));
        let brightness = clamp(1.15 * fade, 0.0, 1.15);
        let ang_rad = clamp(0.00027 + 0.00007 * fade, 0.00026, 0.00034);
        return vec2<f32>(brightness, ang_rad);
    }
}

// Maps any unit sky direction `d` to cube-map `(face_f32 [0..5], u [0..1], v [0..1])`.
// Matches `src/stars.rs::star_dir_to_cube_cell` bit-for-bit.
fn star_dir_to_cube_face_uv(d: vec3<f32>) -> vec3<f32> {
    let ax = abs(d.x);
    let ay = abs(d.y);
    let az = abs(d.z);
    var face = 0.0;
    var uc = 0.0;
    var vc = 0.0;
    if ax >= ay && ax >= az {
        let inv = 1.0 / max(ax, 1e-8);
        if d.x >= 0.0 {
            face = 0.0;
            uc = -d.z * inv;
            vc = -d.y * inv;
        } else {
            face = 1.0;
            uc = d.z * inv;
            vc = -d.y * inv;
        }
    } else if ay >= az {
        let inv = 1.0 / max(ay, 1e-8);
        if d.y >= 0.0 {
            face = 2.0;
            uc = d.x * inv;
            vc = d.z * inv;
        } else {
            face = 3.0;
            uc = d.x * inv;
            vc = -d.z * inv;
        }
    } else {
        let inv = 1.0 / max(az, 1e-8);
        if d.z >= 0.0 {
            face = 4.0;
            uc = d.x * inv;
            vc = -d.y * inv;
        } else {
            face = 5.0;
            uc = -d.x * inv;
            vc = -d.y * inv;
        }
    }
    let u = clamp(0.5 * (uc + 1.0), 0.0, 0.999999);
    let v = clamp(0.5 * (vc + 1.0), 0.0, 0.999999);
    return vec3<f32>(face, u, v);
}

// Maps any unit sky direction into the exact `6 x 32 x 32` cube-map cell index.
fn star_dir_to_cube_cell_idx(d: vec3<f32>) -> u32 {
    let fuv = star_dir_to_cube_face_uv(d);
    let face = u32(fuv.x + 0.5);
    let ix = min(u32(fuv.y * 32.0), 31u);
    let iy = min(u32(fuv.z * 32.0), 31u);
    return (face * 32u + iy) * 32u + ix;
}
