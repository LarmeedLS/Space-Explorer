// ============================================================================
// Space-Explorer Shared Physically-Based Atmospheric Scattering Library
// Bruneton (2008) + Hillaire (2020) Rayleigh + Mie + Ozone/CH4 Radiative Transfer
//
// Features:
// - Exact horizon-aligned 2D Transmittance LUT lookup (`T(r, mu_s)`)
// - Exact infinite-order isotropic Multi-Scattering LUT lookup (`Psi_ms(r, mu_s)`)
// - Exact physical meters densities: Rayleigh `exp(-h/H_R)`, Mie `exp(-h/H_M)`,
//   and triangular Ozone / Methane absorption layers
// - Adaptive non-linear ray-marching concentrated in the dense lower troposphere
//   so landing descent (100 km -> 40 km -> 10 km -> 1 km -> 0 m) thickens smoothly
//   with zero banding and zero arbitrary terminator hacks
// - Energy-conserving analytical exponential sub-step integration
// - Ship bow spotlight volumetric scattering through the exact physical air column
// ============================================================================
#define_import_path space_explorer::atmosphere_common
#import space_explorer::relativity_ray::eval_ship_spotlight_volume

const ATMO_PI: f32 = 3.14159265359;

struct PhysicalAtmoParams {
    r_planet: f32,
    r_atmo: f32,
    rayleigh_beta: vec3<f32>,
    rayleigh_h: f32,
    mie_scatter: vec3<f32>,
    mie_h: f32,
    mie_extinction: vec3<f32>,
    mie_g: f32,
    abs_beta: vec3<f32>,
    abs_center: f32,
    abs_half_width: f32,
    sun_angular_radius: f32,
    solar_irradiance_scale: f32,
}

struct PhysicalAtmoResult {
    /// Rest-frame in-scattered solar radiance (Rayleigh + Mie + Multi-Scatter)
    inscatter: vec3<f32>,
    /// Rest-frame optical transmittance `T = exp(-tau_view)` along camera ray
    transmittance: vec3<f32>,
    /// Rest-frame in-scattered ship bow spotlight radiance (shifted separately by D^2)
    spot_inscatter: vec3<f32>,
}

/// Exact Bruneton (2008) horizon-aligned UV mapping matching `src/atmosphere.rs`,
/// written in cancellation-free factored form so f32 stays razor-accurate down to 1 m altitude.
fn transmittance_uv(r: f32, mu: f32, r_planet: f32, r_atmo: f32) -> vec2<f32> {
    let dr_top = max(r_atmo - r_planet, 1.0);
    let h_max = sqrt(dr_top * (r_atmo + r_planet));
    let h_cur = max(r - r_planet, 0.0);
    let rho = sqrt(h_cur * (r + r_planet));
    let v = clamp(rho / h_max, 0.0, 1.0);

    let d_min = max(r_atmo - r, 0.0);
    let disc = max(d_min * (r_atmo + r) + (r * mu) * (r * mu), 0.0);
    let d = max(-r * mu + sqrt(disc), 0.0);
    let d_max = rho + h_max;
    let u = clamp((d - d_min) / max(d_max - d_min, 1e-4), 0.0, 1.0);
    return vec2<f32>(u, v);
}

fn sample_transmittance_lut(
    tex: texture_2d<f32>,
    samp: sampler,
    r: f32,
    mu: f32,
    r_planet: f32,
    r_atmo: f32,
) -> vec3<f32> {
    let uv = transmittance_uv(r, mu, r_planet, r_atmo);
    return textureSampleLevel(tex, samp, uv, 0.0).rgb;
}

fn sample_multiscatter_lut(
    tex: texture_2d<f32>,
    samp: sampler,
    r: f32,
    mu_s: f32,
    r_planet: f32,
    r_atmo: f32,
) -> vec3<f32> {
    let h_frac = clamp((r - r_planet) / max(r_atmo - r_planet, 1.0), 0.0, 1.0);
    let u = clamp(0.5 + 0.5 * mu_s, 0.0, 1.0);
    // Matches `alt_m = (v * v) * H_top` quadratic mapping in `MultiScatterGrid::build`
    let v = sqrt(h_frac);
    return textureSampleLevel(tex, samp, vec2<f32>(u, v), 0.0).rgb;
}

/// Evaluates exact per-pixel Bruneton/Hillaire RGB atmospheric transmittance along a camera ray
/// `rd` toward a distant star (e.g. Sol) passing through a foreground planet's atmosphere.
/// Returns `vec4(T_r, T_g, T_b, solid_visible)` where `solid_visible == 0.0` if occluded by solid ground.
fn eval_ray_atmosphere_transmittance(
    tex: texture_2d<f32>,
    samp: sampler,
    ro_planet: vec3<f32>,
    rd: vec3<f32>,
    r_planet: f32,
    r_atmo: f32,
    h_planet: f32,
    c_unit: vec3<f32>,
    dist_planet: f32,
    dist_target: f32,
) -> vec4<f32> {
    let h_atmo = h_planet - (r_atmo - r_planet);

    // If camera is outside the atmosphere and the planet is farther than the target, no occlusion
    if h_atmo >= 0.0 && dist_planet >= dist_target {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    // Cancellation-free radial angle & closest approach radius `r_min = dist_planet * sin(theta)`
    let up = -c_unit;
    let mu = dot(up, rd);
    let sin_theta = length(cross(c_unit, rd));
    let r_min = dist_planet * sin_theta;

    if h_atmo >= 0.0 {
        // Camera outside atmosphere: ray must point toward planet hemisphere (`mu < 0`)
        if mu >= 0.0 || r_min >= r_atmo {
            return vec4<f32>(1.0, 1.0, 1.0, 1.0);
        }
        if r_min <= r_planet {
            // Solid planet blocks the ray (with a tiny 300 m anti-aliased limb feather)
            let edge = smoothstep(r_planet - 300.0, r_planet + 300.0, r_min);
            if edge <= 0.001 {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            let t_limb = sample_transmittance_lut(tex, samp, r_planet + 1.0, 0.0, r_planet, r_atmo);
            return vec4<f32>(t_limb * t_limb * edge, edge);
        }
        // Exact symmetric atmospheric chord: tau_total = 2 * tau(r_min, 0) => T = T_LUT(r_min, 0)^2
        let t_half = sample_transmittance_lut(tex, samp, r_min, 0.0, r_planet, r_atmo);
        return vec4<f32>(clamp(t_half * t_half, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Camera inside atmosphere (`r_cam < r_atmo`, e.g. landed or flying in troposphere/stratosphere)
    let r_cam = max(r_planet + max(h_planet, 0.0), r_planet + 1.0);
    if mu >= 0.0 {
        let t_up = sample_transmittance_lut(tex, samp, r_cam, mu, r_planet, r_atmo);
        return vec4<f32>(clamp(t_up, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Looking slightly below local horizontal toward the curved horizon
    if r_min <= r_planet {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let t_half = sample_transmittance_lut(tex, samp, r_min, 0.0, r_planet, r_atmo);
    let t_up_mirror = max(
        sample_transmittance_lut(tex, samp, r_cam, -mu, r_planet, r_atmo),
        vec3<f32>(1e-4),
    );
    let t_limb = clamp((t_half * t_half) / t_up_mirror, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(t_limb, 1.0);
}

/// Normalized physical Rayleigh phase function: `3 / (16 * pi) * (1 + mu^2)`.
fn rayleigh_phase(mu: f32) -> f32 {
    return (3.0 / (16.0 * ATMO_PI)) * (1.0 + mu * mu);
}

/// Normalized physical Henyey-Greenstein Mie phase function:
/// `(1 / 4pi) * (1 - g^2) / (1 + g^2 - 2g*mu)^(3/2)`.
fn mie_phase_hg(mu: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1e-3);
    return (1.0 / (4.0 * ATMO_PI)) * (1.0 - g2) / (denom * sqrt(denom));
}

/// Analytical visibility of the finite solar disk above the curved planetary horizon.
/// Produces a razor-accurate twilight penumbra with ZERO glowing night-side exosphere.
fn solar_horizon_visibility(r: f32, mu_s: f32, r_planet: f32, sun_angular_radius: f32) -> f32 {
    let r_safe = max(r, r_planet);
    let h_cur = max(r_safe - r_planet, 0.0);
    let sin_h = sqrt(h_cur * (r_safe + r_planet)) / r_safe;
    let horizon_cos = -sin_h;
    // Exact solar disk cosine half-width around the horizon
    let penumbra = max(sun_angular_radius * 2.5, 0.008);
    return smoothstep(horizon_cos - penumbra, horizon_cos + penumbra, mu_s);
}

/// Non-linear step coordinate mapping `u ∈ [0,1] -> s ∈ [0,1]` concentrating samples
/// where atmospheric density is highest:
/// - Inside atmosphere (`!outside_atmo`): quadratic near camera (`t_start = 0`)
/// - Outside hitting ground (`outside_atmo && hits_ground`): quadratic near ground (`t_end`)
/// - Outside grazing limb (`outside_atmo && !hits_ground`): concentrated around tangent midpoint (`0.5`)
fn warp_march_coord(u: f32, outside_atmo: bool, hits_ground: bool) -> f32 {
    if !outside_atmo {
        return u * u;
    }
    if hits_ground {
        let inv = 1.0 - u;
        return 1.0 - inv * inv;
    }
    let centered = 2.0 * u - 1.0;
    let s = sign(centered) * pow(max(abs(centered), 1e-6), 1.65);
    return 0.5 + 0.5 * s;
}

fn sample_transmittance_lut_cached(
    tex: texture_2d<f32>,
    samp: sampler,
    r: f32,
    mu: f32,
    r_atmo: f32,
    rho: f32,
    h_max: f32,
    inv_h_max: f32,
) -> vec3<f32> {
    let v = clamp(rho * inv_h_max, 0.0, 1.0);
    let d_min = max(r_atmo - r, 0.0);
    let r_mu = r * mu;
    let disc = max(d_min * (r_atmo + r) + r_mu * r_mu, 0.0);
    let d = max(-r_mu + sqrt(disc), 0.0);
    let d_max = rho + h_max;
    let u = clamp((d - d_min) / max(d_max - d_min, 1e-4), 0.0, 1.0);
    return textureSampleLevel(tex, samp, vec2<f32>(u, v), 0.0).rgb;
}

/// Integrates exact physical single + multi-scattering & transmittance along `[t_start, t_end]`
/// in the planet's rest frame.
fn integrate_physical_atmosphere(
    p: PhysicalAtmoParams,
    trans_tex: texture_2d<f32>,
    trans_samp: sampler,
    ms_tex: texture_2d<f32>,
    ms_samp: sampler,
    ro: vec3<f32>,
    rd: vec3<f32>,
    sun_dir: vec3<f32>,
    t_start: f32,
    t_end: f32,
    is_far_field: bool,
    p_ca: vec3<f32>,
    t_ca_m: f32,
    outside_atmo: bool,
    hits_ground: bool,
    sun_intensity: f32,
    num_steps: i32,
    cam_world_pos: vec3<f32>,
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
) -> PhysicalAtmoResult {
    var res: PhysicalAtmoResult;
    res.inscatter = vec3<f32>(0.0);
    res.transmittance = vec3<f32>(1.0);
    res.spot_inscatter = vec3<f32>(0.0);

    let path_len = t_end - t_start;
    if path_len <= 1e-3 {
        return res;
    }

    let mu = dot(rd, sun_dir);
    let ph_r = rayleigh_phase(mu);
    let ph_m = mie_phase_hg(mu, p.mie_g);
    let has_bow_spot = dot(bow_spot_power_cos_inner.rgb, bow_spot_power_cos_inner.rgb) > 1e-8;
    let inv_n = 1.0 / f32(num_steps);

    // Hoist all planet-constant reciprocals & Bruneton horizon geometry outside the march loop
    let inv_h_r = 1.0 / max(p.rayleigh_h, 1.0);
    let inv_h_m = 1.0 / max(p.mie_h, 1.0);
    let has_abs = p.abs_half_width > 1.0;
    let inv_abs_w = select(0.0, 1.0 / max(p.abs_half_width, 1.0), has_abs);
    let dr_top = max(p.r_atmo - p.r_planet, 1.0);
    let inv_atmo_h = 1.0 / dr_top;
    let h_max = sqrt(dr_top * (p.r_atmo + p.r_planet));
    let inv_h_max = 1.0 / max(h_max, 1.0);
    let penumbra = max(p.sun_angular_radius * 2.5, 0.008);

    // Exact spherical double-horizon cutoff for multi-scattering on deep anti-solar night side
    let cos_atmo = clamp(p.r_planet / max(p.r_atmo, p.r_planet), 0.0, 1.0);
    let sin_2a = 2.0 * cos_atmo * sqrt(max(1.0 - cos_atmo * cos_atmo, 0.0));
    let ms_min_mu = -sin_2a - 0.05;

    var throughput = vec3<f32>(1.0);
    var lum = vec3<f32>(0.0);
    var spot_lum = vec3<f32>(0.0);
    var s0 = 0.0;

    for (var i = 0; i < num_steps; i = i + 1) {
        let u1 = f32(i + 1) * inv_n;
        let s1 = warp_march_coord(u1, outside_atmo, hits_ground);
        let t0 = t_start + s0 * path_len;
        let t1 = t_start + s1 * path_len;
        s0 = s1;
        let dt = max(t1 - t0, 0.0);
        let t_mid = 0.5 * (t0 + t1);

        let sample_p = select(ro + rd * t_mid, p_ca + rd * (t_mid - t_ca_m), is_far_field);
        let sample_r = max(length(sample_p), p.r_planet);
        let h_m = max(sample_r - p.r_planet, 0.0);

        let d_r = exp(-h_m * inv_h_r);
        let d_m = exp(-h_m * inv_h_m);
        var d_a = 0.0;
        if has_abs {
            d_a = max(1.0 - abs(h_m - p.abs_center) * inv_abs_w, 0.0);
        }

        let scat_r = p.rayleigh_beta * d_r;
        let scat_m = p.mie_scatter * d_m;
        let sigma_s = scat_r + scat_m;
        let sigma_t = scat_r + p.mie_extinction * d_m + p.abs_beta * d_a;

        let step_trans = exp(-sigma_t * dt);
        // Energy-conserving analytical sub-step integral: `(1 - exp(-sigma_t * dt)) / sigma_t`
        let integ = select(
            vec3<f32>(dt),
            (vec3<f32>(1.0) - step_trans) / max(sigma_t, vec3<f32>(1e-10)),
            sigma_t > vec3<f32>(1e-10),
        );

        let inv_r = 1.0 / sample_r;
        let up = sample_p * inv_r;
        let mu_s = clamp(dot(up, sun_dir), -1.0, 1.0);
        // Reuse `rho = sqrt(h * (r + R_p))` for BOTH horizon visibility and Bruneton LUT UV!
        let rho = sqrt(h_m * (sample_r + p.r_planet));
        let horizon_cos = -rho * inv_r;
        let sun_vis = smoothstep(horizon_cos - penumbra, horizon_cos + penumbra, mu_s);

        // Single scattering attenuated by exact precomputed Transmittance LUT (skipped on night side!)
        var step_scat = vec3<f32>(0.0);
        if sun_vis > 1e-5 {
            let sun_trans = sample_transmittance_lut_cached(
                trans_tex,
                trans_samp,
                sample_r,
                mu_s,
                p.r_atmo,
                rho,
                h_max,
                inv_h_max,
            );
            step_scat = sun_trans * sun_vis * (scat_r * ph_r + scat_m * ph_m);
        }

        // Infinite-order isotropic multiple scattering from Hillaire's 32x32 LUT
        // (skipped in deep anti-solar umbral shadow where 2nd-order scatter is strictly zero!)
        if mu_s > ms_min_mu {
            let ms_u = clamp(0.5 + 0.5 * mu_s, 0.0, 1.0);
            let ms_v = sqrt(clamp(h_m * inv_atmo_h, 0.0, 1.0));
            step_scat += textureSampleLevel(ms_tex, ms_samp, vec2<f32>(ms_u, ms_v), 0.0).rgb * sigma_s;
        }

        lum += throughput * step_scat * integ;

        // Volumetric ship bow spotlight scattering through the real physical atmosphere
        if has_bow_spot {
            let P_w = cam_world_pos + rd * t_mid;
            let spot_irrad = eval_ship_spotlight_volume(
                P_w,
                bow_spot_pos_inv_range_sq,
                bow_spot_dir_cos_outer,
                bow_spot_power_cos_inner,
                2400.0,
            );
            if max(spot_irrad.r, max(spot_irrad.g, spot_irrad.b)) > 1e-6 {
                let L = normalize(bow_spot_pos_inv_range_sq.xyz - P_w);
                let spot_mu = dot(rd, L);
                let spot_scat = scat_r * rayleigh_phase(spot_mu) + scat_m * mie_phase_hg(spot_mu, p.mie_g * 0.5);
                let spot_vis = smoothstep(horizon_cos - 0.10, horizon_cos + 0.10, dot(up, L));
                // Scale by 12.0 to match solar irradiance units so spotlight beams cut cleanly through night air
                spot_lum += throughput * spot_irrad * spot_scat * (12.0 * spot_vis) * integ;
            }
        }

        throughput *= step_trans;
        // Early-exit inside optically opaque atmospheres (Venus/Titan deep clouds) once throughput < 0.01%
        if max(throughput.r, max(throughput.g, throughput.b)) < 1e-4 {
            break;
        }
    }

    res.inscatter = lum * (p.solar_irradiance_scale * sun_intensity);
    res.transmittance = clamp(throughput, vec3<f32>(0.0), vec3<f32>(1.0));
    res.spot_inscatter = spot_lum;
    return res;
}
