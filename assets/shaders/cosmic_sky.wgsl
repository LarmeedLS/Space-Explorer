#define_import_path space_explorer::cosmic_sky

#import space_explorer::spectral::spectral_blackbody_rgb

// =============================================================================
// SPACE-EXPLORER — UNIFIED COSMIC ELECTROMAGNETIC SKY CONTINUUM (STEP 4 & 5)
// =============================================================================
// Shared between the full-sky dome (`cmb.wgsl`) AND Step 5's curved-spacetime
// General Relativity geodesic ray-marcher (Black Holes, Neutron Stars, Wormholes).
//
// Evaluates three real physical cosmological/galactic radiation bands shifted by
// any local relativistic Doppler + gravitational redshift factor `d_local`:
//   1. ~20 K Warm Galactic Dust (Cosmic Infrared Background — CIB), concentrated
//      along the Milky Way galactic plane: emerges first at gamma ~ 15..120!
//   2. 2.7255 K Cosmic Microwave Background (CMB) exact Planckian blackbody:
//      ignites at gamma ~ 150..2,000 into crimson -> orange -> solar white -> blue!
//   3. Milky Way Synchrotron Radio Continuum (free relativistic electrons spiraling
//      in the galactic magnetic field, power-law I(nu) ~ nu^-0.7, lambda ~ 10cm..10m):
//      emerges at gamma ~ 10,000..1,000,000+ after the CMB shrinks to an X-ray
//      pinpoint, producing an authentic glowing relativistic disk/halo dead ahead!
// =============================================================================

// Exact J2000 Galactic North Pole (`b = +90 deg`) & Galactic Center (`l = 0, b = 0`, Sgr A*)
// in Bevy's J2000 Heliocentric Ecliptic frame (tilted 60.19 deg from the Solar System ecliptic +Y).
const GALACTIC_NORTH: vec3<f32> = vec3<f32>(-0.867666, 0.497147, 0.000352);
const GALACTIC_CENTER_DIR: vec3<f32> = vec3<f32>(-0.054876, -0.096477, 0.993821);

// True 16-band CIE 1931 Planck blackbody color with ACES-preserving sapphire blue above 6,500 K
// so ultra-hot CMB (> 8,000 K) retains vivid electric-blue chromaticity under HDR Bloom.
fn cmb_spectral_linear_rgb(temp_kelvin: f32) -> vec3<f32> {
    var rgb = spectral_blackbody_rgb(temp_kelvin);
    if (temp_kelvin > 6500.0) {
        let log_t = clamp((log(temp_kelvin) - log(6500.0)) / (log(16000.0) - log(6500.0)), 0.0, 1.0);
        let blue_t = log_t * log_t * (3.0 - 2.0 * log_t);
        let sapphire = vec3<f32>(0.0, 0.16, 1.0);
        rgb = mix(rgb, sapphire, blue_t);
    }
    return rgb;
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

// Evaluates the unified 3-band cosmic electromagnetic continuum (20 K Galactic Dust CIB +
// 2.7255 K CMB + Milky Way Synchrotron Radio) for a ray arriving from rest direction `rest_dir`
// with total frequency shift `d_local = nu_obs / nu_emit`.
fn eval_cosmic_continuum(rest_dir: vec3<f32>, d_local: f32, visor_scale: f32) -> vec3<f32> {
    if (d_local <= 24.0 || visor_scale <= 0.0) {
        return vec3<f32>(0.0);
    }
    var total_hdr = vec3<f32>(0.0);

    // Galactic plane concentration (strongest within +/-16 deg of Milky Way equator, plus diffuse CIB halo)
    let gal_sin_b = abs(dot(normalize(rest_dir), GALACTIC_NORTH));
    let gal_plane = 0.28 + 0.72 * exp(-gal_sin_b * gal_sin_b * 18.0);

    // 1. 20 K Warm Galactic Dust (Cosmic Infrared Background — CIB, lambda ~ 140 um)
    //    Emerges at d_local ~ 25..180 (gamma ~ 15..100) before the 2.7255 K CMB ignites,
    //    and naturally fades once the 140 um peak shifts past visible into far UV (d > 600).
    let dust_temp_k = d_local * 20.0;
    if (dust_temp_k > 480.0 && d_local < 1800.0) {
        let dust_on = smoothstep(480.0, 1100.0, dust_temp_k);
        let dust_uv_fade = 1.0 - smoothstep(450.0, 1600.0, d_local);
        let dust_rgb = spectral_blackbody_rgb(min(dust_temp_k, 12000.0));
        // Optically thin dust emissivity is ~30x dimmer than the optically thick CMB blackbody
        total_hdr += dust_rgb * (0.78 * gal_plane * dust_on * dust_uv_fade * visor_scale);
    }

    // 2. 2.7255 K Cosmic Microwave Background (CMB, lambda ~ 1.06 mm)
    //    Optically thick isotropic blackbody — dominates at gamma ~ 100..5,000 (crimson -> white -> blue).
    //    Above T > 40,000 K its peak enters EUV/X-ray, while its real Rayleigh-Jeans tail (I_nu ~ nu^2 T)
    //    keeps contributing a luminous sapphire-blue visible component (overflow-safe up to gamma = 10^12!).
    let safe_d = min(max(d_local, 1e-6), 2.0e12);
    let cmb_temp_k = safe_d * 2.7255;
    if (cmb_temp_k > 500.0) {
        let bb_rgb = cmb_spectral_linear_rgb(min(cmb_temp_k, 1.0e6));
        let cmb_rj_floor = 1.0 - 0.72 * smoothstep(log(40000.0), log(1200000.0), log(max(cmb_temp_k, 1.0)));
        let radiance = cmb_blackbody_hdr_radiance(min(cmb_temp_k, 1.0e6)) * cmb_rj_floor * visor_scale;
        total_hdr += bb_rgb * radiance;
    }

    // 3. Milky Way Synchrotron Radio Continuum (free relativistic electrons spiraling in galactic B-field):
    //    Broadband power-law spectrum `I_nu ~ nu^-0.7` spanning 10+ decades of radio (100 kHz .. 100 GHz)!
    //    Unlike a single-temperature blackbody, a flat power-law shifted across visible wavelengths stays
    //    brilliant broadband INCANDESCENT WHITE all the way from gamma ~ 3,000 to gamma = 10^10+!
    let synch_onset_k = safe_d * 0.08;
    if (synch_onset_k > 450.0) {
        let synch_on = smoothstep(log(450.0), log(4500.0), log(max(synch_onset_k, 1.0)));
        let warm_to_white = smoothstep(log(450.0), log(8000.0), log(max(synch_onset_k, 1.0)));
        // Transitions from deep warm amber onset into true flat-spectrum broadband diamond white!
        let synch_rgb = mix(vec3<f32>(1.0, 0.52, 0.18), vec3<f32>(1.0, 0.97, 0.93), warm_to_white);
        let synch_rad = 18.0 * synch_on * (0.45 + 0.55 * gal_plane) * visor_scale;
        total_hdr += synch_rgb * synch_rad;
    }

    return total_hdr;
}
