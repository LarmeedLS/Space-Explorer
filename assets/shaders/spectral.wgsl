#define_import_path space_explorer::spectral

// =============================================================================
// SPACE-EXPLORER — TRUE WAVELENGTH-BASED SPECTRAL DOPPLER ENGINE (CIE 1931)
// =============================================================================
// Evaluates physical Planck blackbody radiation and spectrally uplifted surface
// reflectance across 16 visible wavelengths (380 nm -> 755 nm, Δλ = 25 nm)
// integrated against the CIE 1931 2° Standard Observer color-matching functions
// (Wyman, Sloan & Shirley 2013 analytic multi-lobe fit) and converted to Linear
// sRGB (IEC 61966-2-1, D65).
//
// Accepts a unified frequency ratio `total_doppler = ν_obs / ν_emit` that
// combines BOTH Special Relativity kinetic Doppler and General Relativity
// gravitational redshift/blueshift seamlessly:
//   λ_emit = total_doppler * λ_obs
// =============================================================================

// CODATA 2018 second radiation constant: c2 = h * c / k_B in (nm * K)
const PLANCK_C2_NM_K: f32 = 14387768.8;
const SOLAR_TEMP_K: f32 = 5778.0;

// 16-band visible spectrum sampling grid: 380 nm ..= 755 nm (Δλ = 25 nm)
const SPECTRAL_BANDS: i32 = 16;
const LAMBDA_START_NM: f32 = 380.0;
const LAMBDA_STEP_NM: f32 = 25.0;
const LAMBDA_MAX_NM: f32 = 755.0;

// Precomputed 16-band CIE 1931 2° Standard Observer XYZ (xyz) + 5,778 K rest solar Planck relative
// spectrum (w) at 380..=755 nm (Δλ = 25 nm). Bit-for-bit identical to evaluating cie1931_xyz() and
// planck_relative_spectrum(lambda, 5778 K) inside the loop, while eliminating 144 exp() calls/pixel.
const CIE_SOLAR_LUT: array<vec4<f32>, 16> = array<vec4<f32>, 16>(
    vec4<f32>(0.000204, 0.000253, 0.006685, 0.245470), // 380 nm
    vec4<f32>(0.025189, 0.001867, 0.109896, 0.267684), // 405 nm
    vec4<f32>(0.273393, 0.010384, 1.386823, 0.283922), // 430 nm
    vec4<f32>(0.317285, 0.043507, 1.746756, 0.294557), // 455 nm
    vec4<f32>(0.100877, 0.139442, 0.809347, 0.300203), // 480 nm
    vec4<f32>(0.004352, 0.407184, 0.206459, 0.301587), // 505 nm
    vec4<f32>(0.159607, 0.869052, 0.043036, 0.299454), // 530 nm
    vec4<f32>(0.516945, 0.997928, 0.005605, 0.294509), // 555 nm
    vec4<f32>(0.920461, 0.872134, 0.000450, 0.287388), // 580 nm
    vec4<f32>(1.041185, 0.567075, 0.000022, 0.278643), // 605 nm
    vec4<f32>(0.656211, 0.263667, 0.000001, 0.268741), // 630 nm
    vec4<f32>(0.215459, 0.085204, 0.000000, 0.258068), // 655 nm
    vec4<f32>(0.036855, 0.018890, 0.000000, 0.246938), // 680 nm
    vec4<f32>(0.003284, 0.002863, 0.000000, 0.235598), // 705 nm
    vec4<f32>(0.000152, 0.000296, 0.000000, 0.224244), // 730 nm
    vec4<f32>(0.000004, 0.000021, 0.000000, 0.213025), // 755 nm
);
const REST_SOLAR_WHITE_XYZ: vec3<f32> = vec3<f32>(1.2060204, 1.2420359, 1.2592341);

// Precomputed 16-band rest reflectance uplifting weights at 380..=755 nm (Δλ = 25 nm):
// xyz = normalized visible Gaussian weights (wr, wg, wb) / (wr + wg + wb),
// w   = +nir_blend (> 0 for 680..=755 nm) or -uv_blend (< 0 for 380..=405 nm).
// Bit-for-bit identical to uplift_albedo_spectrum(albedo_rgb, lambda_obs), eliminating 64 exp()/call.
const REST_UPLIFT_LUT: array<vec4<f32>, 16> = array<vec4<f32>, 16>(
    vec4<f32>(0.002778, 0.053243, 0.943979, -0.259259), // 380 nm
    vec4<f32>(0.005727, 0.090964, 0.903310, -0.008916), // 405 nm
    vec4<f32>(0.012243, 0.153201, 0.834556,  0.000000), // 430 nm
    vec4<f32>(0.026456, 0.247930, 0.725614,  0.000000), // 455 nm
    vec4<f32>(0.055722, 0.371765, 0.572512,  0.000000), // 480 nm
    vec4<f32>(0.109905, 0.496256, 0.393840,  0.000000), // 505 nm
    vec4<f32>(0.197289, 0.573135, 0.229576,  0.000000), // 530 nm
    vec4<f32>(0.319633, 0.567915, 0.112451,  0.000000), // 555 nm
    vec4<f32>(0.469025, 0.484527, 0.046448,  0.000000), // 580 nm
    vec4<f32>(0.626198, 0.357550, 0.016252,  0.000000), // 605 nm
    vec4<f32>(0.765493, 0.229659, 0.004848,  0.000000), // 630 nm
    vec4<f32>(0.868588, 0.130163, 0.001250,  0.000000), // 655 nm
    vec4<f32>(0.933305, 0.066411, 0.000284,  0.074074), // 680 nm
    vec4<f32>(0.968824, 0.031118, 0.000058,  0.316406), // 705 nm
    vec4<f32>(0.986394, 0.013595, 0.000011,  0.623843), // 730 nm
    vec4<f32>(0.994407, 0.005591, 0.000002,  0.887876), // 755 nm
);

// Precomputed 16-band Planck constants: x = c2 / lambda_nm, y = 1.0 / (lambda_nm / 550.0)^5
const PLANCK_BAND_LUT: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(37862.5495, 6.351780), // 380 nm
    vec2<f32>(35525.3551, 4.618898), // 405 nm
    vec2<f32>(33459.9274, 3.423507), // 430 nm
    vec2<f32>(31621.4699, 2.580813), // 455 nm
    vec2<f32>(29974.5183, 1.975183), // 480 nm
    vec2<f32>(28490.6313, 1.532345), // 505 nm
    vec2<f32>(27146.7336, 1.203467), // 530 nm
    vec2<f32>(25923.9077, 0.955759), // 555 nm
    vec2<f32>(24806.4979, 0.766785), // 580 nm
    vec2<f32>(23781.4360, 0.620921), // 605 nm
    vec2<f32>(22837.7283, 0.507120), // 630 nm
    vec2<f32>(21966.0592, 0.417452), // 655 nm
    vec2<f32>(21158.4835, 0.346154), // 680 nm
    vec2<f32>(20408.1827, 0.288980), // 705 nm
    vec2<f32>(19709.2723, 0.242772), // 730 nm
    vec2<f32>(19056.6474, 0.205153), // 755 nm
);

// Precomputed 65-entry log2(T) CIE 1931 Planckian sum-normalized chromaticity table (r, g; b = 1 - r - g)
// spanning 300 K .. 200,000 K (with analytic Rayleigh-Jeans limit to 10^8 K). Max error < 0.73 / 255
// across the entire 6-decade spectrum while replacing 32 exp() calls with 1 log2() + 1 mix().
const BB_LOG2_MIN: f32 = 8.22881869;
const BB_LOG2_INV_SPAN: f32 = 6.82243000;
const BB_RJ_CHROM_RG: vec2<f32> = vec2<f32>(0.167998, 0.250832);
// 256 x 1 Rgba32Float (4 KB VRAM) CIE 1931 Planckian Chromaticity + Log Visible Luminance LUT
const PLANCK_LUT_T_MIN: f32 = 300.0;
const PLANCK_LUT_T_MAX: f32 = 200000.0;
const PLANCK_LUT_LOG2_MIN: f32 = 8.22881869;
const PLANCK_LUT_INV_LOG2_SPAN: f32 = 27.18309026;
const PLANCK_RJ_PEAK_RGB: vec3<f32> = vec3<f32>(0.289069, 0.431598, 1.0);
const BLACKBODY_CHROM_LUT: array<vec2<f32>, 65> = array<vec2<f32>, 65>(
    vec2<f32>(0.724809, 0.275191), vec2<f32>(0.825977, 0.174023), vec2<f32>(0.898803, 0.101197), vec2<f32>(0.949862, 0.050138),
    vec2<f32>(0.984442, 0.015558), vec2<f32>(1.000000, 0.000000), vec2<f32>(1.000000, 0.000000), vec2<f32>(1.000000, 0.000000),
    vec2<f32>(1.000000, 0.000000), vec2<f32>(1.000000, 0.000000), vec2<f32>(1.000000, 0.000000), vec2<f32>(0.987615, 0.012385),
    vec2<f32>(0.968737, 0.031263), vec2<f32>(0.946921, 0.053079), vec2<f32>(0.922617, 0.077383), vec2<f32>(0.896273, 0.103727),
    vec2<f32>(0.868340, 0.131660), vec2<f32>(0.839269, 0.160731), vec2<f32>(0.809505, 0.190495), vec2<f32>(0.771119, 0.218160),
    vec2<f32>(0.728442, 0.243354), vec2<f32>(0.684223, 0.265829), vec2<f32>(0.639287, 0.285023), vec2<f32>(0.594536, 0.300600),
    vec2<f32>(0.550860, 0.312459), vec2<f32>(0.509059, 0.320730), vec2<f32>(0.469783, 0.325721), vec2<f32>(0.433498, 0.327872),
    vec2<f32>(0.400479, 0.327687), vec2<f32>(0.370827, 0.325684), vec2<f32>(0.344499, 0.322356), vec2<f32>(0.321339, 0.318139),
    vec2<f32>(0.301119, 0.313397), vec2<f32>(0.283566, 0.308421), vec2<f32>(0.268392, 0.303432), vec2<f32>(0.255310, 0.298584),
    vec2<f32>(0.244047, 0.293981), vec2<f32>(0.234356, 0.289685), vec2<f32>(0.226013, 0.285727), vec2<f32>(0.218824, 0.282116),
    vec2<f32>(0.212618, 0.278845), vec2<f32>(0.207251, 0.275897), vec2<f32>(0.202599, 0.273251), vec2<f32>(0.198558, 0.270883),
    vec2<f32>(0.195038, 0.268767), vec2<f32>(0.191966, 0.266879), vec2<f32>(0.189277, 0.265195), vec2<f32>(0.186918, 0.263693),
    vec2<f32>(0.184845, 0.262354), vec2<f32>(0.183018, 0.261160), vec2<f32>(0.181405, 0.260095), vec2<f32>(0.179979, 0.259143),
    vec2<f32>(0.178715, 0.258293), vec2<f32>(0.177593, 0.257533), vec2<f32>(0.176595, 0.256854), vec2<f32>(0.175708, 0.256245),
    vec2<f32>(0.174916, 0.255701), vec2<f32>(0.174210, 0.255212), vec2<f32>(0.173579, 0.254774), vec2<f32>(0.173015, 0.254381),
    vec2<f32>(0.172510, 0.254028), vec2<f32>(0.172058, 0.253711), vec2<f32>(0.171652, 0.253426), vec2<f32>(0.171288, 0.253170),
    vec2<f32>(0.170961, 0.252940),
);

// IEC 61966-2-1 CIE XYZ -> Linear sRGB (D65 white point)
fn xyz_to_linear_srgb(xyz: vec3<f32>) -> vec3<f32> {
    let r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    let g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    let b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// Fast precomputed-band relative Planck spectral radiance using `band = PLANCK_BAND_LUT[i]`
// (`band.x = c2 / lambda_nm`, `band.y = 1.0 / (lambda_nm / 550)^5`) and `inv_temp = 1.0 / temp_k`.
fn planck_band_radiance(band: vec2<f32>, inv_temp: f32, x_ref: f32) -> f32 {
    let x = band.x * inv_temp;
    if (x < 0.001) {
        return exp(x_ref) * band.y / max(x, 1e-12);
    }
    let dx = x - x_ref;
    if (dx > 80.0) {
        return 0.0;
    }
    let e_dx = exp(-dx) * band.y;
    if (x > 16.0) {
        // Wien limit: 1 - exp(-x) == 1.0 to full f32 precision -> saves 1 exp().
        return e_dx;
    }
    let denom = max(1.0 - exp(-x), 1e-7);
    return e_dx / denom;
}

// True 16-band CIE 1931 Planck blackbody chromaticity in Linear sRGB (peak normalized to 1.0),
// evaluated via our 65-entry log2(T) CIE 1931 Planckian LUT (< 0.73 / 255 max error, 0 exp() calls),
// with smooth continuous Wien extinction below 1,800 K (0.0 at <= 300 K).
// Works smoothly from 300 K infrared embers to 10^8 K Rayleigh-Jeans UV/X-ray blueshift.
fn spectral_blackbody_rgb(temp_k: f32) -> vec3<f32> {
    if (temp_k <= 300.0) {
        return vec3<f32>(0.0);
    }

    let t_clamped = clamp(temp_k, 300.0, 1.0e8);
    var lut = BLACKBODY_CHROM_LUT;
    var rg: vec2<f32>;
    if (t_clamped >= 200000.0) {
        let f = 200000.0 / t_clamped;
        rg = mix(BB_RJ_CHROM_RG, lut[64], f);
    } else {
        let pos = clamp((log2(t_clamped) - BB_LOG2_MIN) * BB_LOG2_INV_SPAN, 0.0, 63.9999);
        let idx = i32(pos);
        let frac = pos - f32(idx);
        rg = mix(lut[idx], lut[idx + 1], frac);
    }

    let rgb = vec3<f32>(rg.x, rg.y, max(1.0 - rg.x - rg.y, 0.0));
    let peak = max(rgb.r, max(rgb.g, rgb.b));
    if (peak <= 1e-12) {
        return vec3<f32>(0.0);
    }

    // Continuous Wien infrared extinction below 1,800 K (Draper visibility rolloff)
    var infrared_fade = 1.0;
    if (t_clamped < 1800.0) {
        let u = clamp(t_clamped / 1800.0, 0.0, 1.0);
        infrared_fade = u * u * (3.0 - 2.0 * u);
    }

    return (rgb / peak) * infrared_fade;
}

// Astrophotographic saturation-enhanced spectral blackbody for HDR starfields & Bloom:
// preserves exact CIE 1931 Planckian hue while keeping stars vividly colorful under ACES tonemapping.
fn spectral_star_rgb(temp_k: f32, sat_boost: f32) -> vec3<f32> {
    let base_rgb = spectral_blackbody_rgb(temp_k);
    let peak_orig = max(base_rgb.r, max(base_rgb.g, base_rgb.b));
    if (peak_orig <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let y = dot(base_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat_rgb = max(vec3<f32>(0.0), vec3<f32>(y) + sat_boost * (base_rgb - vec3<f32>(y)));
    let peak_sat = max(sat_rgb.r, max(sat_rgb.g, max(sat_rgb.b, 1e-4)));
    return sat_rgb * (peak_orig / peak_sat);
}

// Physical broadband Near-IR -> Mid-IR reflectance tail:
// Planetary regolith, dust, and cloud decks retain substantial SWIR reflectance (1..4 um)
// before gradually rolling off across thermal mid-IR (4..18 um), preventing sunlit planets
// from artificially blacking out under strong blueshift before their own thermal IR glows.
fn nir_reflectance_tail(lambda_nm: f32) -> f32 {
    let dl = max(lambda_nm - 780.0, 0.0);
    return (0.48 + 0.52 * exp(-dl / 1800.0)) * exp(-dl / 18000.0);
}

// Smooth physical RGB-to-spectrum reflectance uplifting R(λ) across UV (200 nm),
// Visible (380-700 nm), and Near/Mid-IR (700-18000 nm) with zero-waste NIR/UV fast paths.
fn uplift_albedo_spectrum_fast(
    albedo_rgb: vec3<f32>,
    lambda_nm: f32,
    nir_level: f32,
    uv_level: f32,
) -> f32 {
    if (lambda_nm >= 780.0) {
        return clamp(nir_level * nir_reflectance_tail(lambda_nm), 0.0, 1.5);
    }
    if (lambda_nm <= 320.0) {
        return clamp(uv_level * smoothstep(180.0, 340.0, lambda_nm), 0.0, 1.5);
    }

    let b_d = (lambda_nm - 455.0) * (1.0 / 55.0);
    let g_d = (lambda_nm - 540.0) * (1.0 / 58.0);
    let r_d = (lambda_nm - 630.0) * (1.0 / 68.0);

    let wb = exp(-0.5 * b_d * b_d);
    let wg = exp(-0.5 * g_d * g_d);
    let wr = exp(-0.5 * r_d * r_d);

    let w_sum = wb + wg + wr;
    var refl = 0.0;
    if (w_sum > 1e-4) {
        refl = (albedo_rgb.r * wr + albedo_rgb.g * wg + albedo_rgb.b * wb) / w_sum;
    }

    if (lambda_nm > 660.0) {
        let nir_blend = smoothstep(660.0, 780.0, lambda_nm);
        refl = mix(refl, nir_level, nir_blend);
    } else if (lambda_nm < 410.0) {
        let uv_blend = 1.0 - smoothstep(320.0, 410.0, lambda_nm);
        let uv_rolloff = smoothstep(180.0, 340.0, lambda_nm);
        refl = mix(refl, uv_level * uv_rolloff, uv_blend);
    }
    return clamp(refl, 0.0, 1.5);
}

// True wavelength-shifted reflected sunlight for planetary surfaces, clouds, and rings:
// Evaluates R(D * λ_obs) * B(λ_obs, D * 5778 K) across 16 CIE 1931 visible bands.
// Guaranteed exact rest-frame identity at total_doppler == 1.0 (deadband |D - 1| < 1.5e-3 ~ 450 km/s).
fn spectral_reflected_sunlight_rgb(albedo_rgb: vec3<f32>, total_doppler: f32) -> vec3<f32> {
    let d = max(total_doppler, 0.001);
    if (abs(d - 1.0) < 1.5e-3) {
        return albedo_rgb;
    }

    let t_shifted = clamp(d * SOLAR_TEMP_K, 300.0, 1.0e8);
    let inv_t_shift = 1.0 / t_shifted;
    let x_ref_shift = (PLANCK_C2_NM_K / LAMBDA_MAX_NM) * inv_t_shift;

    var lut = CIE_SOLAR_LUT;
    var p_lut = PLANCK_BAND_LUT;
    var xyz_shift = vec3<f32>(0.0);
    var xyz_rest_albedo = vec3<f32>(0.0);
    var xyz_shift_white = vec3<f32>(0.0);

    // Fast neutral-gray / pure-white path (accelerates vec3(1.0) ocean/cloud/specular Doppler calls
    // by skipping all 112 visible-Gaussian exp() calls with 0.0 mathematical error).
    let is_neutral = (albedo_rgb.r == albedo_rgb.g) && (albedo_rgb.g == albedo_rgb.b)
        && (albedo_rgb.r >= 0.01) && (albedo_rgb.r <= 1.0);
    if (is_neutral) {
        let c_val = albedo_rgb.r;
        xyz_rest_albedo = REST_SOLAR_WHITE_XYZ * c_val;
        for (var i: i32 = 0; i < SPECTRAL_BANDS; i = i + 1) {
            let lambda_emit = (LAMBDA_START_NM + f32(i) * LAMBDA_STEP_NM) * d;
            let cie = lut[i].xyz;
            let b_shift = planck_band_radiance(p_lut[i], inv_t_shift, x_ref_shift);
            var refl_shift = c_val;
            if (lambda_emit > 780.0) {
                refl_shift = c_val * nir_reflectance_tail(lambda_emit);
            } else if (lambda_emit < 340.0) {
                let uv_blend = 1.0 - smoothstep(320.0, 410.0, lambda_emit);
                let uv_rolloff = smoothstep(180.0, 340.0, lambda_emit);
                refl_shift = mix(c_val, c_val * uv_rolloff, uv_blend);
            }
            xyz_shift_white += cie * b_shift;
            xyz_shift += cie * (b_shift * refl_shift);
        }
    } else {
        let veg_nir = max(albedo_rgb.g - albedo_rgb.b, 0.0) * 0.45;
        let nir_level = clamp(albedo_rgb.r + veg_nir, 0.01, 1.0);
        let uv_level = clamp(albedo_rgb.b, 0.01, 1.0);
        var u_lut = REST_UPLIFT_LUT;

        for (var i: i32 = 0; i < SPECTRAL_BANDS; i = i + 1) {
            let lambda_obs = LAMBDA_START_NM + f32(i) * LAMBDA_STEP_NM;
            let entry = lut[i];
            let cie = entry.xyz;
            let b_rest = entry.w;
            let b_shift = planck_band_radiance(p_lut[i], inv_t_shift, x_ref_shift);

            let u = u_lut[i];
            var refl_rest = dot(albedo_rgb, u.xyz);
            if (u.w > 0.0) {
                refl_rest = mix(refl_rest, nir_level, u.w);
            } else if (u.w < 0.0) {
                refl_rest = mix(refl_rest, uv_level, -u.w);
            }
            refl_rest = clamp(refl_rest, 0.0, 1.5);

            let refl_shift = uplift_albedo_spectrum_fast(albedo_rgb, lambda_obs * d, nir_level, uv_level);

            xyz_rest_albedo += cie * (b_rest * refl_rest);
            xyz_shift_white += cie * b_shift;
            xyz_shift += cie * (b_shift * refl_shift);
        }
    }

    let rgb_rest_white = max(xyz_to_linear_srgb(REST_SOLAR_WHITE_XYZ), vec3<f32>(1e-5));
    let rgb_shift_white = max(xyz_to_linear_srgb(xyz_shift_white), vec3<f32>(1e-5));
    let rgb_rest_albedo = max(xyz_to_linear_srgb(xyz_rest_albedo), vec3<f32>(1e-6));
    let rgb_shift = xyz_to_linear_srgb(xyz_shift);

    // Preserve exact rest-frame texture chromaticity at D = 1.0 while smoothly applying
    // the full spectral shift ratio as D departs from 1.0.
    let rest_peak = max(rgb_rest_white.r, max(rgb_rest_white.g, rgb_rest_white.b));
    let shift_peak = max(rgb_shift_white.r, max(rgb_shift_white.g, rgb_shift_white.b));
    let norm_shift = rgb_shift / max(shift_peak, 1e-6);
    let norm_rest = rgb_rest_albedo / max(rest_peak, 1e-6);

    // Chromatic adaptation ratio anchored to the exact input albedo at D = 1.0
    let shift_blend = clamp(abs(log(d)) * 4.0, 0.0, 1.0);
    let adapted = mix(albedo_rgb, norm_shift * (albedo_rgb / max(norm_rest, vec3<f32>(1e-4))), 1.0 - shift_blend);
    let spectral_rgb = mix(adapted, norm_shift, shift_blend);

    // Relativistic beaming & infrared visibility envelope
    let beaming = d * d * d;
    if (d < 1.0) {
        var ir_fade = 1.0;
        if (t_shifted < 1800.0) {
            let u = clamp(t_shifted / 1800.0, 0.0, 1.0);
            ir_fade = u * u * (3.0 - 2.0 * u);
        }
        return spectral_rgb * clamp(beaming * ir_fade, 0.0, 1.0);
    } else {
        // Exact D^3 beaming through our unified C∞ highlight shoulder so blueshifted planets
        // brighten monotonically without ACES whitewash or discontinuous clamp corners.
        let shouldered = spectral_highlight_shoulder(beaming, 4.5, 11.0);
        return spectral_rgb * shouldered;
    }
}

// Relativistic blueshifted intrinsic thermal emission for planets/moons (100 K..1,380 K):
// Uses Wien's visible-band radiance slope above the 800 K Draper incandescence threshold so real
// 20-40 K regional temperature contrasts (Gulf Stream vs Labrador, India vs Tibet, deserts vs
// tundra/poles, cold cloud tops vs warm ocean) render with authentic Planck radiance contrast
// instead of flattening into a uniform orange glow under ACES tonemapping.
fn spectral_planet_thermal_rgb(rest_temp_k: f32, total_doppler: f32) -> vec3<f32> {
    let t_eff = max(total_doppler, 0.0) * rest_temp_k;
    if (t_eff < 800.0) {
        return vec3<f32>(0.0);
    }

    let onset = smoothstep(800.0, 1050.0, t_eff);
    let wien_rel = exp(clamp(12500.0 * ((1.0 / 2100.0) - (1.0 / t_eff)), -12.0, 5.5));
    let doppler_scale = 0.45 + 0.16 * min(total_doppler, 8.0) + min(max(total_doppler - 8.0, 0.0) * 0.85, 24.0);
    let intensity = onset * wien_rel * doppler_scale;
    let shaped = spectral_highlight_shoulder(intensity, 3.5, 18.0);

    return spectral_blackbody_rgb(t_eff) * shaped;
}

// Analytical per-pixel surface temperature (K) for planets, moons & irregular BVH bodies.
// `thermal_profile = (t_night_k, t_subsolar_k, lag_rad, style_flags)`:
// - style 0.0: rocky / airless / icy diurnal Stefan-Boltzmann radiative equilibrium + albedo absorption
// - style 1.0: gas / ice giant (darker cloud belts probe deeper warmer levels, bright zones are cooler)
// - style 2.0: volcanic moon (Io: cold sulfur plains + scorching ~1,150 K dark silicate volcanic calderas)
// - style 3.0: dense greenhouse / internal-heat atmosphere (Venus, Titan, Planet Nine)
fn eval_local_planet_temperature(
    n_local: vec3<f32>,
    sun_local: vec3<f32>,
    albedo_luma: f32,
    thermal_profile: vec4<f32>,
    shadow_vis: f32,
) -> f32 {
    let t_night = thermal_profile.x;
    let t_sub = thermal_profile.y;
    let lag = thermal_profile.z;
    let style = thermal_profile.w;

    // Rotate sun_local by +lag around body-local +Y to align with the afternoon thermal-inertia peak
    let c_lag = cos(lag);
    let s_lag = sin(lag);
    let sun_lag = vec3<f32>(
        sun_local.x * c_lag + sun_local.z * s_lag,
        sun_local.y,
        -sun_local.x * s_lag + sun_local.z * c_lag,
    );
    let ndotl_lag = dot(n_local, sun_lag);
    let lat_abs = abs(n_local.y);
    // Approximate perceptual lightness from linear albedo luminance in a single sqrt
    let luma_srgb = sqrt(max(albedo_luma, 0.0));

    if style > 2.5 {
        // Dense greenhouse (Venus, Titan, Planet Nine): nearly isothermal with subtle equatorial/day warmth
        let eq_warm = 1.0 - 0.35 * lat_abs * lat_abs;
        let day_blend = 0.5 + 0.5 * ndotl_lag;
        return mix(t_night, t_sub, clamp(0.65 * eq_warm + 0.35 * day_blend, 0.0, 1.0));
    }

    if style > 0.5 && style < 1.5 {
        // Gas & ice giants (Jupiter, Saturn, Uranus, Neptune):
        // Darker belts probe deeper, warmer pressure levels; bright ammonia/methane zones sit higher & colder.
        let zone_cool = smoothstep(0.30, 0.78, luma_srgb);
        let belt_temp = mix(t_sub, t_night, zone_cool);
        let eq_mod = mix(1.03, 0.94, lat_abs * lat_abs);
        let sun_mod = 1.0 + 0.025 * max(ndotl_lag, 0.0);
        return clamp(belt_temp * eq_mod * sun_mod, t_night * 0.90, t_sub * 1.06);
    }

    // Rocky / airless / icy diurnal Stefan-Boltzmann radiative equilibrium + asymmetric dusk cooling gradient:
    // Smooths out the infinite derivative of x^0.25 at ndotl = 0 and models subsurface regolith thermal
    // inertia so the evening/dusk hemisphere cools gradually into night while pre-dawn stays cold.
    let vis = clamp(shadow_vis, 0.0, 1.0);
    let insol = max(ndotl_lag, 0.0) * vis;
    let sb_floor = 0.39763536; // pow(0.025, 0.25)
    let sb_inv_span = 1.6431952; // 1.0 / (pow(1.025, 0.25) - pow(0.025, 0.25))
    let sb_day = clamp((sqrt(sqrt(insol + 0.025)) - sb_floor) * sb_inv_span, 0.0, 1.0);

    // Prograde evening/dusk axis perpendicular to sun_local in the equatorial plane
    let dusk_raw = vec3<f32>(sun_local.z, 0.0, -sun_local.x);
    let dusk_len = length(dusk_raw);
    let evening = select(
        0.5,
        clamp(dot(n_local, dusk_raw / max(dusk_len, 1e-4)) * 0.5 + 0.5, 0.0, 1.0),
        dusk_len > 1e-4,
    );
    let dusk_cool = smoothstep(-0.70, 0.12, ndotl_lag) * mix(0.06, 0.30, evening) * clamp(vis, 0.45, 1.0);
    let day_factor = clamp(sb_day + dusk_cool * (1.0 - sb_day), 0.0, 1.0);

    // Darker regolith (lunar maria, Iapetus Cassini Regio, Pluto Cthulhu Macula) absorbs more sunlight
    // than bright icy highlands -> hotter sunlit ground, cooler frost plains.
    let absorption_mod = mix(1.09, 0.93, clamp((luma_srgb - 0.15) / 0.70, 0.0, 1.0));
    let polar_cool = mix(1.0, 0.88, smoothstep(0.68, 1.0, lat_abs));
    var t_local = mix(t_night, t_sub * absorption_mod, day_factor) * polar_cool;

    if style > 1.5 && style < 2.5 {
        // Io: tidal-heated dark silicate volcanic calderas/paterae (Loki Patera, Pele, Tvashtar, Pillan)
        // reach ~1,380 K molten silicate crust temperatures. Taper polar dust caps (|lat| > ~65 deg).
        let lat_gate = smoothstep(0.92, 0.78, lat_abs);
        let caldera_mask = smoothstep(0.355, 0.255, luma_srgb) * lat_gate;
        t_local = mix(t_local, 1380.0, caldera_mask);
    }

    return max(t_local, 5.0);
}

// Antimeridian-safe smooth geographic Gaussian anomaly in (lat_deg, lon_deg East).
fn terra_region_blob(lat_deg: f32, lon_deg: f32, lat0: f32, lon0: f32, dlat: f32, dlon: f32) -> f32 {
    let dl_raw = lon_deg - lon0;
    let dl = dl_raw - 360.0 * round(dl_raw * (1.0 / 360.0));
    let u = (lat_deg - lat0) / dlat;
    let v = dl / dlon;
    return exp(-0.5 * (u * u + v * v));
}

// Analytical per-pixel surface temperature (K) for Terra:
// Combines continuous daily seasons from Terra's 23.44 deg axial obliquity (`sun_local.y`),
// 16K albedo biomes (subtropical deserts, tropical rainforest, sub-arctic tundra, polar ice),
// ocean thermal inertia, major warm/cold ocean currents (Gulf Stream / North Atlantic Drift,
// Kuroshio, Indo-Pacific Warm Pool, Humboldt, Benguela, California, Labrador), high plateaus
// (Tibetan Plateau, Andes), continental winter cold poles (Siberia, Canada), and afternoon lag.
fn eval_terra_local_temperature(
    n_local: vec3<f32>,
    sun_local: vec3<f32>,
    ocean_mask: f32,
    day_albedo: vec3<f32>,
) -> f32 {
    // 0.35 rad (~1.3 hr) afternoon thermal-inertia lag around Terra's +Y spin axis
    let c_lag = 0.9393727;
    let s_lag = 0.3428978;
    let sun_lag = vec3<f32>(
        sun_local.x * c_lag + sun_local.z * s_lag,
        sun_local.y,
        -sun_local.x * s_lag + sun_local.z * c_lag,
    );
    let ndotl_lag = dot(n_local, sun_lag);

    // Exact body-local geographic coordinates matching `sphere_dir_to_uv`:
    // +Y = North Pole (+90), -X = Prime Meridian (0 deg), +Z = +90 deg East, -Z = -90 deg West.
    let lat_deg = asin(clamp(n_local.y, -1.0, 1.0)) * 57.29578;
    let lon_deg = atan2(n_local.z, -n_local.x) * 57.29578;
    let lat_abs = abs(n_local.y);

    // Continuous daily season factor: +1.0 = Northern Summer Solstice, -1.0 = Northern Winter Solstice
    let season = clamp(sun_local.y * 2.5144, -1.0, 1.0);
    let nh_winter = clamp(-season, 0.0, 1.0);
    let nh_summer = clamp(season, 0.0, 1.0);

    // Separate ocean (high heat capacity, muted seasonal shift) vs land (strong seasonal shift)
    let lat_eff_ocean = clamp(abs(n_local.y - 0.30 * sun_local.y), 0.0, 1.0);
    let lat_eff_land = clamp(abs(n_local.y - 0.65 * sun_local.y), 0.0, 1.0);

    // --- 1. Oceans & Major Thermohaline / Boundary Currents ---
    let ocean_base = mix(300.5, 271.5, pow(max(lat_eff_ocean, 1e-5), 1.65)) + 1.2 * ndotl_lag;

    // Warm currents: Gulf Stream, North Atlantic Drift (strongest warming anomaly in winter),
    // Kuroshio, Indo-Pacific Warm Pool, and enclosed warm seas (Red Sea / Persian Gulf / Med)
    let gulf_stream = terra_region_blob(lat_deg, lon_deg, 36.0, -64.0, 7.0, 16.0);
    let na_drift = terra_region_blob(lat_deg, lon_deg, 58.0, -14.0, 9.0, 20.0)
        + 0.75 * terra_region_blob(lat_deg, lon_deg, 66.0, 6.0, 7.5, 16.0);
    let kuroshio = terra_region_blob(lat_deg, lon_deg, 32.0, 140.0, 7.0, 16.0);
    let warm_pool = terra_region_blob(lat_deg, lon_deg, -2.0, 135.0, 12.0, 32.0);
    let warm_seas = terra_region_blob(lat_deg, lon_deg, 25.0, 46.0, 6.5, 11.0)
        + 0.55 * terra_region_blob(lat_deg, lon_deg, 35.0, 18.0, 4.5, 14.0);

    // Cold eastern-boundary & polar outflow currents: Humboldt, Equatorial Cold Tongue,
    // Benguela, California, and Labrador / East Greenland
    let humboldt = terra_region_blob(lat_deg, lon_deg, -18.0, -79.0, 16.0, 9.0);
    let eq_cold_tongue = terra_region_blob(lat_deg, lon_deg, -2.0, -108.0, 5.5, 24.0);
    let benguela = terra_region_blob(lat_deg, lon_deg, -23.0, 10.0, 12.0, 8.0);
    let california = terra_region_blob(lat_deg, lon_deg, 33.0, -124.0, 11.0, 8.0);
    let labrador = terra_region_blob(lat_deg, lon_deg, 57.0, -52.0, 10.0, 12.0);

    let na_warm_amp = mix(6.5, 11.5, nh_winter);
    let ocean_current_delta = 7.5 * gulf_stream
        + na_warm_amp * min(na_drift, 1.15)
        + 5.5 * kuroshio
        + 3.5 * warm_pool
        + 5.0 * min(warm_seas, 1.0)
        - 6.5 * humboldt
        - 3.5 * eq_cold_tongue
        - 5.5 * benguela
        - 4.5 * california
        - 8.5 * labrador;
    let ocean_t = clamp(ocean_base + ocean_current_delta, 271.0, 306.5);

    // --- 2. Land Biomes (16K Albedo + Latitude) ---
    let c_min = min(day_albedo.r, min(day_albedo.g, day_albedo.b));
    let c_max = max(day_albedo.r, max(day_albedo.g, day_albedo.b));
    let snow_mask = smoothstep(0.26, 0.52, c_min) * smoothstep(0.24, 0.06, c_max - c_min);

    // Subtropical & mid-latitude arid deserts (Sahara, Arabia, Outback, Atacama, Namib, Gobi)
    let desert_lat = smoothstep(0.10, 0.22, lat_abs) * smoothstep(0.78, 0.56, lat_abs);
    let sand_chroma = smoothstep(0.01, 0.09, day_albedo.r - day_albedo.g)
        * smoothstep(0.01, 0.07, day_albedo.g - day_albedo.b)
        * smoothstep(0.05, 0.17, day_albedo.r);
    let desert_mask = desert_lat * sand_chroma * (1.0 - snow_mask);

    // Tropical humid rainforest canopy (Amazon, Congo, Indonesia): warm with muted diurnal swing
    let tropic_lat = smoothstep(0.32, 0.14, lat_abs);
    let green_canopy = smoothstep(-0.02, 0.04, day_albedo.g - day_albedo.r * 0.90)
        * smoothstep(0.005, 0.04, day_albedo.g - day_albedo.b)
        * smoothstep(0.26, 0.10, c_max);
    let rainforest_mask = tropic_lat * green_canopy * (1.0 - snow_mask) * (1.0 - desert_mask);

    // Sub-arctic tundra & boreal taiga belt (high-latitude non-ice continents)
    let tundra_mask = smoothstep(0.78, 0.88, lat_abs) * (1.0 - snow_mask) * (1.0 - desert_mask);

    // --- 3. Regional Continental Extremes, Maritime Spillover & High Plateaus ---
    // Warm North Atlantic maritime air moderates Western/Northern Europe in winter
    let europe_maritime = terra_region_blob(lat_deg, lon_deg, 53.0, 5.0, 9.5, 16.0)
        * mix(4.0, 10.5, nh_winter);
    // Deep continental interior winter cold poles (Siberia / Yakutia & Northern Canada)
    let siberia = terra_region_blob(lat_deg, lon_deg, 63.0, 118.0, 11.0, 34.0);
    let canada_interior = terra_region_blob(lat_deg, lon_deg, 61.0, -98.0, 10.0, 24.0);
    let continental_season = siberia * (-24.0 * nh_winter + 5.0 * nh_summer)
        + canada_interior * (-16.0 * nh_winter + 4.0 * nh_summer);

    // High-altitude topographic lapse cooling (Tibetan Plateau, Andes, Greenland, East Antarctica)
    let tibet = terra_region_blob(lat_deg, lon_deg, 33.0, 88.0, 6.5, 14.0);
    let andes = terra_region_blob(lat_deg, lon_deg, -20.0, -69.0, 16.0, 4.5);
    let greenland = terra_region_blob(lat_deg, lon_deg, 72.0, -42.0, 8.0, 14.0);
    let antarctica_dome = smoothstep(-65.0, -76.0, lat_deg);
    let plateau_cool = -19.0 * tibet
        - 14.0 * andes
        - 14.0 * greenland
        - mix(20.0, 8.0, nh_winter) * antarctica_dome;

    let land_base = mix(301.5, 232.0, pow(max(lat_eff_land, 1e-5), 1.45));
    let diurnal_amp = mix(11.0, 22.0, desert_mask)
        * (1.0 - 0.52 * rainforest_mask)
        * (1.0 - 0.45 * snow_mask);
    let desert_day_boost = desert_mask * (19.0 * max(ndotl_lag, 0.0) - 6.0 * max(-ndotl_lag, 0.0));
    let biome_offset = -11.0 * tundra_mask - 16.0 * snow_mask + 2.0 * rainforest_mask;
    let land_t = clamp(
        land_base
            + diurnal_amp * ndotl_lag
            + desert_day_boost
            + biome_offset
            + europe_maritime
            + continental_season
            + plateau_cool,
        205.0,
        342.0,
    );

    return mix(land_t, ocean_t, clamp(ocean_mask, 0.0, 1.0));
}

// Continuous relativistic optical star beaming progression:
// - Receding (D < 1): exact D^3 dimming into ruby red -> infrared.
// - Approaching (D > 1): smooth D^3 rise into sustained blazing sapphire-blue Rayleigh-Jeans
//   luminosity across gamma = 1..500, easing softly past ultra-UV thresholds where the CMB dominates.
fn star_relativistic_beaming_ex(
    raw_doppler: f32,
    low_cap: f32,
    high_gain: f32,
    high_hi: f32,
    uv_start: f32,
    uv_span: f32,
) -> f32 {
    if (raw_doppler < 1.0) {
        return raw_doppler * raw_doppler * raw_doppler;
    }
    let low_beam = min(raw_doppler * raw_doppler * raw_doppler, low_cap);
    let high_boost = 1.0 + high_gain * smoothstep(2.2, high_hi, raw_doppler);
    let ultra_uv_ease = 1.0 / (1.0 + pow(max(raw_doppler - uv_start, 0.0) / uv_span, 1.2));
    return low_beam * high_boost * ultra_uv_ease;
}

// Standard catalog-star beaming envelope shared by `starfield.wgsl` and `unified_sky_common.wgsl`.
fn star_relativistic_beaming(raw_doppler: f32) -> f32 {
    return star_relativistic_beaming_ex(raw_doppler, 12.0, 1.45, 50.0, 1200.0, 2500.0);
}

// Shared CIE 1931 Planck blackbody chromaticity for Sol/Star S2 photosphere (`sun.wgsl`) and corona (`solar_corona.wgsl`):
// Returns normalized chromaticity `chroma` (peak channel = 1.0), strictly C1-continuous across D = 1.0
// (anchoring identically to `rest_tint` at D = 1.0 for ANY stellar temperature — including 28,500 K Star S2
// under the H-Alpha Solar Filter — so the transverse Doppler D = 1.0 locus NEVER draws a seam line).
fn spectral_solar_blackbody_chroma(
    rest_tint: vec3<f32>,
    t_eff: f32,
    d_pixel: f32,
    visor_mode: f32,
) -> vec3<f32> {
    let bb = spectral_blackbody_rgb(t_eff);
    let bb_norm = bb / max(max(bb.r, max(bb.g, bb.b)), 1e-4);
    if (visor_mode > 1.5) {
        let rest_temp_k = t_eff / max(d_pixel, 1e-4);
        let bb_rest = spectral_blackbody_rgb(rest_temp_k);
        let bb_rest_norm = bb_rest / max(max(bb_rest.r, max(bb_rest.g, bb_rest.b)), 1e-4);
        let blue_breakthrough = smoothstep(0.0, 1.8, log(max(d_pixel, 1e-4)));
        let filter_tint = mix(rest_tint, vec3<f32>(1.0), blue_breakthrough);
        // Divide out rest blackbody chromaticity so `rel_bb == (1, 1, 1)` identically at D = 1.0,
        // then smoothly blend to raw `bb_norm` as strong blueshift breaks through the H-Alpha filter.
        let rel_bb = bb_norm / max(bb_rest_norm, vec3<f32>(0.05));
        let eff_bb = mix(rel_bb, bb_norm, blue_breakthrough);
        let filtered = eff_bb * filter_tint;
        return filtered / max(max(filtered.r, max(filtered.g, filtered.b)), 1e-4);
    }
    let shift_blend = clamp(abs(log(max(d_pixel, 1e-4))) * 3.5, 0.0, 1.0);
    return mix(rest_tint, bb_norm, shift_blend);
}

// =============================================================================
// UNIFIED 4 KB CIE 1931 PLANCKIAN LUT & EXACT LIOUVILLE LAW
// =============================================================================

/// Smooth C∞, strictly monotonic, hue-preserving highlight shoulder mapping unbounded physical
/// Liouville HDR radiance into ACES/Bloom display range (matches `relativity.rs::spectral_highlight_shoulder`).
/// - Below `knee`: 100% linear (`y = x`).
/// - Above `knee`: rational asymptotic rolloff approaching `ceiling` (never dims on stronger blueshift).
fn spectral_highlight_shoulder(raw_peak: f32, knee: f32, ceiling: f32) -> f32 {
    if raw_peak <= knee {
        return max(raw_peak, 0.0);
    }
    let span = max(ceiling - knee, 1e-4);
    let excess = raw_peak - knee;
    return knee + (span * excess) / (span + excess);
}

/// Computes exact log2 lookup index & interpolation fraction for the `256 x 1` `Rgba32Float` (`4 KB` VRAM)
/// CIE 1931 Planckian LUT (`300 K .. 200,000 K`). Returns `vec2(idx_f, frac)` where `idx_f ∈ [0, 254]`.
fn spectral_planck_lut_coords(temp_k: f32) -> vec2<f32> {
    let t = clamp(temp_k, PLANCK_LUT_T_MIN, PLANCK_LUT_T_MAX);
    let pos = clamp((log2(t) - PLANCK_LUT_LOG2_MIN) * PLANCK_LUT_INV_LOG2_SPAN, 0.0, 254.9999);
    let idx_f = floor(pos);
    return vec2<f32>(idx_f, pos - idx_f);
}

/// Resolves two adjacent `Rgba32Float` LUT texels `(s0, s1)` into exact `(peak_norm_rgb, ln_y_vis_rel_sol)`
/// across `300 K .. 10^12 K`, applying exact analytic Rayleigh-Jeans continuation above `200,000 K`.
fn spectral_planck_lut_resolve(s0: vec4<f32>, s1: vec4<f32>, temp_k: f32, frac: f32) -> vec4<f32> {
    let t = clamp(temp_k, PLANCK_LUT_T_MIN, 1.0e12);
    if t >= PLANCK_LUT_T_MAX {
        let f = PLANCK_LUT_T_MAX / t;
        let rgb = mix(PLANCK_RJ_PEAK_RGB, s1.rgb, f);
        let ln_y = s1.a + log(t / PLANCK_LUT_T_MAX);
        return vec4<f32>(rgb, ln_y);
    }
    return mix(s0, s1, frac);
}

/// Astrophotographic CIE 1931 Planckian RGB from a resolved `planck_lut` sample `s_eff`
/// with continuous Draper Wien infrared rolloff below 1,800 K (for accretion disks, NS crusts, photon rings).
fn spectral_lut_star_rgb_from_sample(s_eff: vec4<f32>, temp_k: f32, sat_boost: f32) -> vec3<f32> {
    if temp_k <= PLANCK_LUT_T_MIN {
        return vec3<f32>(0.0);
    }
    let base_rgb = s_eff.rgb;
    var infrared_fade = 1.0;
    if temp_k < 1800.0 {
        let u = clamp(temp_k / 1800.0, 0.0, 1.0);
        infrared_fade = u * u * (3.0 - 2.0 * u);
    }
    let y = dot(base_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat_rgb = max(vec3<f32>(0.0), vec3<f32>(y) + sat_boost * (base_rgb - vec3<f32>(y)));
    let peak_sat = max(sat_rgb.r, max(sat_rgb.g, max(sat_rgb.b, 1e-4)));
    return (sat_rgb / peak_sat) * infrared_fade;
}

/// Unified exact Liouville specific-intensity scaling (`I_nu^obs(nu) = D^3 * I_nu^emit(nu / D) = B_nu(nu, D * T_0)`)
/// and hue-preserving highlight shoulder shared 1:1 by `sun.wgsl`, `solar_corona.wgsl`, and curved foreground stars
/// in `unified_sky_common.wgsl`. Pure `vec4` math (zero `OpTypeImage` parameter forwarding).
fn spectral_star_hdr_from_lut(
    base_hdr: vec3<f32>,
    visor_mode: f32,
    rest_temp_k: f32,
    d_pixel: f32,
    s_rest: vec4<f32>,
    s_eff: vec4<f32>,
    ceiling_mult: f32,
    min_ceiling: f32,
) -> vec3<f32> {
    let d_safe = max(d_pixel, 0.0);
    let t_eff = d_safe * rest_temp_k;
    if t_eff <= PLANCK_LUT_T_MIN {
        return vec3<f32>(0.0);
    }
    let base_peak = max(base_hdr.r, max(base_hdr.g, max(base_hdr.b, 1e-5)));
    let rest_tint = base_hdr / base_peak;

    let bb_rest = s_rest.rgb;
    let bb_eff = s_eff.rgb;

    var chroma = rest_tint;
    if visor_mode > 1.5 {
        let blue_breakthrough = smoothstep(0.0, 1.8, log(max(d_safe, 1e-4)));
        let filter_tint = mix(rest_tint, vec3<f32>(1.0), blue_breakthrough);
        let rel_bb = bb_eff / max(bb_rest, vec3<f32>(0.05));
        let eff_bb = mix(rel_bb, bb_eff, blue_breakthrough);
        let filtered = eff_bb * filter_tint;
        chroma = filtered / max(max(filtered.r, max(filtered.g, filtered.b)), 1e-4);
    } else {
        let shift_blend = clamp(abs(log(max(d_safe, 1e-4))) * 3.5, 0.0, 1.0);
        chroma = mix(rest_tint, bb_eff, shift_blend);
    }

    // Exact Liouville visible-band radiance ratio `Y_vis(D * T_0) / Y_vis(T_0)` (`== 1.0` identically at D = 1.0)
    let liouville_ratio = exp(clamp(s_eff.a - s_rest.a, -45.0, 20.0));
    let raw_peak = base_peak * liouville_ratio;
    let knee = max(base_peak * 1.15, 1.0);
    let ceiling = max(base_peak * ceiling_mult, min_ceiling);
    let final_peak = spectral_highlight_shoulder(raw_peak, knee, ceiling);
    return chroma * final_peak;
}

/// Unified exact CIE 1931 Planckian LUT + temperature-aware Liouville beaming for catalog stars
/// shared 1:1 by `starfield.wgsl` and `unified_sky_common.wgsl`.
/// Returns `vec4(shifted_rgb, beaming_multiplier)` — exact identity `(rest_rgb, 1.0)` at D = 1.0.
fn spectral_catalog_star_hdr_from_lut(
    rest_rgb: vec3<f32>,
    rest_temp_k: f32,
    raw_doppler: f32,
    s_rest: vec4<f32>,
    s_eff: vec4<f32>,
) -> vec4<f32> {
    let d_safe = max(raw_doppler, 0.0);
    let t_eff = d_safe * rest_temp_k;
    if t_eff <= PLANCK_LUT_T_MIN {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let abs_ln_d = abs(log(max(d_safe, 1e-4)));
    let sat_t = smoothstep(0.0, 0.35, abs_ln_d);
    let sat_boost = mix(1.0, 1.85, sat_t);
    let base_rgb = s_eff.rgb;
    let y = dot(base_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat_rgb = max(vec3<f32>(0.0), vec3<f32>(y) + sat_boost * (base_rgb - vec3<f32>(y)));
    let peak_sat = max(sat_rgb.r, max(sat_rgb.g, max(sat_rgb.b, 1e-4)));
    let shifted_rgb = mix(rest_rgb, sat_rgb / peak_sat, smoothstep(0.0, 0.12, abs_ln_d));

    // Exact Liouville visible-band ratio: red dwarfs brighten steeply on approach & vanish fast aft,
    // while hot O/B supergiants stay visible longer aft and brighten linearly in Rayleigh-Jeans.
    let liouville = exp(clamp(s_eff.a - s_rest.a, -45.0, 20.0));
    let shouldered = spectral_highlight_shoulder(liouville, 6.0, 28.0);
    let ultra_uv_ease = 1.0 / (1.0 + pow(max(d_safe - 1200.0, 0.0) / 2500.0, 1.2));
    return vec4<f32>(shifted_rgb, shouldered * ultra_uv_ease);
}
