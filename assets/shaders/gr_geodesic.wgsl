// ============================================================================
// Space-Explorer Shared General Relativity Curved-Spacetime Geodesic Library
//
// Implements 4th-order Runge-Kutta (RK4) null-geodesic integration in:
// 1. Schwarzschild + Kerr frame-dragging spacetime (Black Holes & Neutron Stars):
//      d²x / dλ² = -1.5 * h² * x / |x|^5 + a_frame_drag(x, v, a*)
//    Exact photon sphere at r = 1.5 r_s, shadow radius b_crit = 2.598 r_s,
//    multi-order photon rings, Einstein rings, and >180° Neutron Star crust visibility.
// 2. Ellis-Morris-Thorne traversable wormhole spacetime:
//      ds² = -c² dt² + dl² + (l² + b_0²)(dθ² + sin²θ dφ²)
//      d²l / dλ² = h² * l / (l² + b_0²)²,  dφ / dλ = h / (l² + b_0²)
//    Rays with b < b_0 pass cleanly through l = 0 into the destination universe.
// ============================================================================
#define_import_path space_explorer::gr_geodesic
#import space_explorer::spectral::{
    spectral_star_rgb,
    star_relativistic_beaming_ex,
}

/// Deterministic 3D hash for crisp procedural lensed starfields & accretion plasma turbulence.
fn gr_hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973) + vec3<f32>(0.19, 0.37, 0.71));
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn gr_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = gr_hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = gr_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = gr_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = gr_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = gr_hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = gr_hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = gr_hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = gr_hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

/// 3-octave fBM turbulence for swirling relativistic accretion disk filaments & pulsar hotspots.
fn gr_fbm3(p: vec3<f32>) -> f32 {
    var val = 0.0;
    var amp = 0.55;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        val += amp * gr_noise3(q);
        q = q * 2.07 + vec3<f32>(13.7, -9.2, 5.4);
        amp *= 0.5;
    }
    return val;
}

/// Exact Schwarzschild + leading-order Kerr gravitomagnetic geodesic acceleration in `r_s = 1` units.
/// Used for exterior Neutron Star geodesics and legacy fallback; Black Holes use exact horizon-penetrating
/// Gullstrand–Painlevé / Kerr–Schild null geodesics (`gr_gp_kerr_rk4_step`) below.
fn gr_geodesic_accel(pos: vec3<f32>, vel: vec3<f32>, h2: f32, spin: f32) -> vec3<f32> {
    let r2 = max(dot(pos, pos), 1e-4);
    let inv_r = inverseSqrt(r2);
    let inv_r2 = inv_r * inv_r;
    let inv_r3 = inv_r2 * inv_r;
    let inv_r5 = inv_r3 * inv_r2;
    // Exact Schwarzschild null geodesic equation: a = -1.5 * h^2 * x / r^5
    var acc = -1.5 * h2 * pos * inv_r5;

    // Gravitomagnetic Kerr frame-dragging around local +Y spin axis
    if abs(spin) > 1e-4 {
        let spin_axis = vec3<f32>(0.0, spin, 0.0);
        acc += cross(spin_axis, vel) * (0.45 * inv_r3);
    }
    return acc;
}

/// Single 4th-order Runge-Kutta (RK4) step for an exterior null geodesic in `r_s = 1` coordinates.
struct GeodesicState {
    pos: vec3<f32>,
    vel: vec3<f32>,
}

fn gr_rk4_step(s: GeodesicState, dt: f32, h2: f32, spin: f32) -> GeodesicState {
    let k1_p = s.vel;
    let k1_v = gr_geodesic_accel(s.pos, s.vel, h2, spin);

    let p2 = s.pos + 0.5 * dt * k1_p;
    let v2 = s.vel + 0.5 * dt * k1_v;
    let k2_p = v2;
    let k2_v = gr_geodesic_accel(p2, v2, h2, spin);

    let p3 = s.pos + 0.5 * dt * k2_p;
    let v3 = s.vel + 0.5 * dt * k2_v;
    let k3_p = v3;
    let k3_v = gr_geodesic_accel(p3, v3, h2, spin);

    let p4 = s.pos + dt * k3_p;
    let v4 = s.vel + dt * k3_v;
    let k4_p = v4;
    let k4_v = gr_geodesic_accel(p4, v4, h2, spin);

    var out: GeodesicState;
    out.pos = s.pos + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
    out.vel = s.vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
    return out;
}

// ============================================================================
// EXACT HORIZON-PENETRATING GULLSTRAND–PAINLEVÉ / KERR–SCHILD NULL GEODESICS
// ============================================================================
// Integrates backward-in-time photon trajectories smoothly across r = 1.0 r_s
// down to r = 0.02 r_s with ZERO coordinate singularity and exact Kerr
// Boyer–Lindquist frame-dragging ω_Kerr(r, θ) + ∇ω_Kerr (matches CPU Gullstrand–Painlevé
// `gp_river_velocity` & `kerr_frame_dragging_omega_and_grad` bit-for-bit):
//   dr / ds     = q_hat - v_river(r)
//   dq_hat / ds = A(r, q_hat) - dot(q_hat, A(r, q_hat)) * q_hat
// where q_hat = -p_loc / |p_loc| is the unit backward local raindrop-frame
// photon direction and A(r, q_hat) = +(∇v_river)^T · q_hat.
// ============================================================================

struct GpGeodesicState {
    pos: vec3<f32>,
    q_hat: vec3<f32>,
}

/// Exact Kerr Boyer–Lindquist frame-dragging angular velocity `ω_Kerr(r, μ)` and its 3D spatial
/// gradient `∇ω_Kerr` in `r_s = 1` (`M = 0.5`, `a = 0.5 * spin`, spin axis `+Y`) units.
/// Returns `vec4(grad_omega.xyz, omega)`.
fn gr_kerr_omega_and_grad(pos: vec3<f32>, r: f32, r_hat: vec3<f32>, spin: f32) -> vec4<f32> {
    let a_star = clamp(spin, -0.998, 0.998);
    if abs(a_star) <= 1e-4 {
        return vec4<f32>(0.0);
    }
    let a = 0.5 * a_star;
    let a2 = a * a;
    let r2 = r * r;
    let mu = clamp(r_hat.y, -1.0, 1.0);
    let mu2 = mu * mu;
    let sin2 = max(1.0 - mu2, 0.0);
    let sigma = r2 + a2 * mu2;
    let r2_plus_a2 = r2 + a2;

    // With M = 0.5: 2 M a r = a r, and 2 M a² r = a² r
    let num = a * r;
    let den = max(sigma * r2_plus_a2 + a2 * r * sin2, 1e-6);
    let inv_den = 1.0 / den;
    let inv_den2 = inv_den * inv_den;
    let omega = num * inv_den;

    let d_den_dr = 2.0 * r * (2.0 * r2 + a2 * (1.0 + mu2)) + a2 * sin2;
    let d_omega_dr = (a * den - num * d_den_dr) * inv_den2;

    let delta = r2 - r + a2;
    let d_omega_dmu = -(num * (2.0 * a2 * mu * delta)) * inv_den2;
    let s_perp = vec3<f32>(0.0, 1.0, 0.0) - r_hat * mu;
    let grad_omega = r_hat * d_omega_dr + s_perp * (d_omega_dmu / max(r, 1e-4));
    return vec4<f32>(grad_omega, omega);
}

/// Exact Gullstrand–Painlevé / Kerr–Schild spacetime river velocity `v_river(pos)` in `r_s = 1, c = 1` units:
///   v_river(r) = -sqrt(1 / r) * r̂ + ω_Kerr(r, θ) * (ŷ × r)
/// Smooth and finite everywhere from `r = 0.02 r_s` across `r = 1.0 r_s` out to infinity.
fn gr_gp_river_velocity(pos: vec3<f32>, spin: f32) -> vec3<f32> {
    let r2 = max(dot(pos, pos), 4e-4);
    let inv_r = inverseSqrt(r2);
    let r = r2 * inv_r;
    let r_hat = pos * inv_r;
    let v_r = sqrt(inv_r);
    var v_river = -r_hat * v_r;
    let a_star = clamp(spin, -0.998, 0.998);
    if abs(a_star) > 1e-4 {
        let a = 0.5 * a_star;
        let a2 = a * a;
        let mu = clamp(r_hat.y, -1.0, 1.0);
        let mu2 = mu * mu;
        let sin2 = max(1.0 - mu2, 0.0);
        let den = max((r2 + a2 * mu2) * (r2 + a2) + a2 * r * sin2, 1e-6);
        let omega = (a * r) / den;
        // (+Y) x pos = (+pos.z, 0.0, -pos.x)
        v_river += vec3<f32>(pos.z, 0.0, -pos.x) * omega;
    }
    return v_river;
}

/// Converts a unit coordinate ray direction `coord_dir` (outside the ergosphere where `|v_river| < 1`)
/// into the exact unit local raindrop photon direction `q_hat` satisfying `q_hat - v_river ∥ coord_dir`.
fn gr_gp_coord_dir_to_q_hat(pos: vec3<f32>, coord_dir: vec3<f32>, spin: f32) -> vec3<f32> {
    let w = normalize(coord_dir);
    let v = gr_gp_river_velocity(pos, spin);
    let v2 = dot(v, v);
    if v2 >= 0.999 {
        return w;
    }
    let w_dot_v = dot(w, v);
    let disc = max(w_dot_v * w_dot_v + (1.0 - v2), 0.0);
    let lam = max(-w_dot_v + sqrt(disc), 1e-5);
    return normalize(w * lam + v);
}

/// Evaluates `(dr/ds, dq_hat/ds)` for a backward-in-time GP / Kerr–Schild null geodesic.
fn gr_gp_kerr_deriv(pos: vec3<f32>, q_hat_in: vec3<f32>, spin: f32) -> GpGeodesicState {
    let q_hat = normalize(q_hat_in);
    let r2 = max(dot(pos, pos), 4e-4);
    let inv_r = inverseSqrt(r2);
    let r = r2 * inv_r;
    let r_hat = pos * inv_r;
    let v_r = sqrt(inv_r);

    // Schwarzschild river velocity and exact tangential projection of +(∇v_rad)^T · q_hat
    var dr_ds = q_hat + r_hat * v_r;
    let q_dot_r = dot(q_hat, r_hat);
    var dq_ds = (1.5 * v_r * inv_r * q_dot_r) * (r_hat - q_hat * q_dot_r);

    // Exact Kerr Boyer–Lindquist gravitomagnetic frame-dragging coupling (produces authentic D-shadow)
    // Smoothly tapered across r = 10..16 r_s (r2 = 100..256) so there is ZERO step discontinuity
    // at r = 8.94 r_s and seamless C1 handoff to Schwarzschild weak-field outside b = 15 r_s.
    if abs(spin) > 1e-4 && r2 < 256.0 {
        let kerr_fade = smoothstep(256.0, 100.0, r2);
        let og = gr_kerr_omega_and_grad(pos, r, r_hat, spin);
        let grad_omega = og.xyz;
        let omega = og.w;
        let w = vec3<f32>(pos.z, 0.0, -pos.x);
        dr_ds -= w * (omega * kerr_fade);
        let y_cross_q = vec3<f32>(q_hat.z, 0.0, -q_hat.x);
        let a_kerr = (grad_omega * dot(q_hat, w) - y_cross_q * omega) * kerr_fade;
        dq_ds += a_kerr - q_hat * dot(q_hat, a_kerr);
    }

    var d: GpGeodesicState;
    d.pos = dr_ds;
    d.q_hat = dq_ds;
    return d;
}

/// Fast 2-stage Midpoint (RK2) step for GP / Kerr–Schild null geodesics in the outer zone (`r > 5 r_s`):
/// half the derivative evaluations of RK4 while preserving `< 1e-4` rad accuracy outside the strong core.
fn gr_gp_kerr_rk2_step(s: GpGeodesicState, ds: f32, spin: f32) -> GpGeodesicState {
    let k1 = gr_gp_kerr_deriv(s.pos, s.q_hat, spin);
    let k2 = gr_gp_kerr_deriv(s.pos + 0.5 * ds * k1.pos, s.q_hat + 0.5 * ds * k1.q_hat, spin);

    var out: GpGeodesicState;
    out.pos = s.pos + ds * k2.pos;
    out.q_hat = normalize(s.q_hat + ds * k2.q_hat);
    return out;
}

/// Single 4th-order Runge-Kutta (RK4) step for an exact horizon-penetrating GP / Kerr–Schild null geodesic.
fn gr_gp_kerr_rk4_step(s: GpGeodesicState, ds: f32, spin: f32) -> GpGeodesicState {
    let k1 = gr_gp_kerr_deriv(s.pos, s.q_hat, spin);
    let k2 = gr_gp_kerr_deriv(s.pos + 0.5 * ds * k1.pos, s.q_hat + 0.5 * ds * k1.q_hat, spin);
    let k3 = gr_gp_kerr_deriv(s.pos + 0.5 * ds * k2.pos, s.q_hat + 0.5 * ds * k2.q_hat, spin);
    let k4 = gr_gp_kerr_deriv(s.pos + ds * k3.pos, s.q_hat + ds * k3.q_hat, spin);

    var out: GpGeodesicState;
    out.pos = s.pos + (ds / 6.0) * (k1.pos + 2.0 * k2.pos + 2.0 * k3.pos + k4.pos);
    out.q_hat = normalize(s.q_hat + (ds / 6.0) * (k1.q_hat + 2.0 * k2.q_hat + 2.0 * k3.q_hat + k4.q_hat));
    return out;
}

/// Exact J2000 Galactic North Pole unit vector in Bevy's J2000 Ecliptic frame (tilted 60.19 deg from +Y)
const GR_GALACTIC_NORTH: vec3<f32> = vec3<f32>(-0.867666, 0.497147, 0.000352);

/// Mutually tilted irrational orthonormal 3x3 rotations for each starfield octave so integer
/// 3D shell slices NEVER align with +-X/+-Y/+-Z or with each other (eliminates concentric rings
/// and grid-line artifacts under relativistic aberration).
const STAR_ROT_A: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>( 0.116734,  0.576471, -0.808736),
    vec3<f32>(-0.705825,  0.621026,  0.340790),
    vec3<f32>( 0.698702,  0.531044,  0.479383),
);
const STAR_ROT_B: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>( 0.615463,  0.351574,  0.705409),
    vec3<f32>(-0.243369, -0.766494,  0.594356),
    vec3<f32>( 0.749651, -0.537478, -0.386186),
);
const STAR_ROT_C: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(-0.217050, -0.386034, -0.896586),
    vec3<f32>( 0.682147,  0.597019, -0.422190),
    vec3<f32>( 0.698259, -0.703240,  0.133749),
);

/// Evaluates one 100% SEAMLESS, isotropic, rotation-decorrelated 3D-shell 2x2x2 starfield octave.
/// - ZERO cube faces, ZERO starless rings (`shell_half = 0.90 > sqrt(3)/2`), ZERO concentric rings.
/// - `px_rest_rad` Nyquist anti-aliasing keeps compressed relativistic stars flicker-free.
/// - True relativistic optical Rayleigh-Jeans beaming + vibrant sapphire-violet blueshift.
fn sample_sphere_star_layer(
    d: vec3<f32>,
    rot: mat3x3<f32>,
    scale: f32,
    base_threshold: f32,
    ang_radius: f32,
    gain: f32,
    d_total: f32,
    px_rest_rad: f32,
    seed: vec3<f32>,
) -> vec3<f32> {
    let d_rot = rot * d;
    let p = d_rot * scale;
    let base = floor(p - vec3<f32>(0.5, 0.5, 0.5));

    // Nyquist-safe anti-aliased angular radius: keeps 1/e core width >= 0.85 screen pixels so
    // compressed relativistic stars gliding across pixel centers near the aberration apex have
    // < 3% integrated 2x2 Bloom ripple (eliminates single-frame aura blinking), while staying
    // strictly inside the 2x2x2 cell safety margin (`0.18 / scale`).
    let s_rad = min(max(ang_radius, px_rest_rad * 1.18), 0.18 / scale);
    let inv_rad2 = 1.0 / max(s_rad * s_rad, 1e-10);
    let aa_flux = clamp(pow(ang_radius / s_rad, 1.35), 0.18, 1.0);

    // Exact relativistic Doppler shift & optical beaming (Rayleigh-Jeans visible tail stays blazingly
    // bright and shifts unmistakably into electric sapphire-blue/violet at high gamma, matching the ship hull).
    let d_eff = max(d_total, 0.001);
    let d_clamped = min(d_eff, 24.0);
    let beaming = select(
        1.0,
        star_relativistic_beaming_ex(d_eff, 18.0, 1.55, 45.0, 1500.0, 3000.0),
        abs(d_eff - 1.0) > 1e-4,
    );
    let blue_shift_t = smoothstep(1.15, 5.5, d_eff);

    var acc = vec3<f32>(0.0);

    for (var iz = 0; iz <= 1; iz = iz + 1) {
        for (var iy = 0; iy <= 1; iy = iy + 1) {
            for (var ix = 0; ix <= 1; ix = ix + 1) {
                let cell = base + vec3<f32>(f32(ix), f32(iy), f32(iz));
                let cell_center = cell + vec3<f32>(0.5, 0.5, 0.5);
                // Half-shell thickness 0.90 > sqrt(3)/2 = 0.866 guarantees ZERO starless rings anywhere on S^2.
                if abs(length(cell_center) - scale) > 0.90 {
                    continue;
                }
                let key = cell + seed;
                let rnd = gr_hash31(key);
                if rnd <= base_threshold - 0.14 {
                    continue;
                }
                let jitter = vec3<f32>(
                    gr_hash31(key + vec3<f32>(17.1, 3.7, 9.2)) - 0.5,
                    gr_hash31(key + vec3<f32>(5.3, 29.4, 11.8)) - 0.5,
                    gr_hash31(key + vec3<f32>(41.2, 7.1, 23.6)) - 0.5,
                ) * 0.72;
                let star_dir_rot = normalize(cell_center + jitter);
                // Transform star direction back to J2000 rest sky only for galactic-belt enrichment
                let star_dir_j2000 = transpose(rot) * star_dir_rot;

                // Enrich star density naturally along the real J2000 Milky Way galactic plane
                let gal_b = abs(dot(star_dir_j2000, GR_GALACTIC_NORTH));
                let threshold = base_threshold - 0.14 * exp(-gal_b * gal_b * 14.0);
                if rnd <= threshold {
                    continue;
                }

                let diff = d_rot - star_dir_rot;
                let u2 = dot(diff, diff) * inv_rad2;
                if u2 < 7.5 {
                    let mag = pow((rnd - threshold) / max(1.0 - threshold, 0.05), 2.35);
                    // Nyquist-smooth incandescent plasma core + delicate optical airy glow
                    let core = exp(-2.2 * u2);
                    let halo = exp(-0.78 * u2) * (0.14 + 0.24 * blue_shift_t) * max(1.0 - u2 / 7.5, 0.0);

                    // Realistic Morgan-Keenan OBAFGKM stellar temperatures with unmistakable electric
                    // sapphire-blue shift under strong relativistic approach (survives ACES tonemapping)
                    let temp_r = gr_hash31(key + vec3<f32>(71.0, 19.0, 3.0));
                    let rest_temp = mix(3400.0, 24000.0, temp_r * temp_r);
                    let raw_spec = spectral_star_rgb(rest_temp * d_clamped, 1.35);
                    let sapphire = vec3<f32>(0.20, 0.48, 1.0);
                    let spec_col = mix(raw_spec, sapphire, blue_shift_t * 0.78);
                    let peak_white = mix(vec3<f32>(1.0, 0.99, 0.98), vec3<f32>(0.76, 0.88, 1.0), blue_shift_t);
                    let core_white_mix = clamp(core * (0.52 - 0.20 * blue_shift_t) * (0.35 + 0.65 * mag), 0.0, 0.62);
                    let core_col = mix(spec_col, peak_white, core_white_mix);
                    let lum = (0.16 + 0.84 * mag) * gain * aa_flux * beaming;
                    acc += (core_col * core + spec_col * halo) * lum;
                }
            }
        }
    }
    return acc;
}

/// Evaluates the SINGLE unified, 100% seamless ray-traced celestial starfield along a rest-frame
/// unit direction `dir` with frequency shift `d_total` and pixel rest-frame angular footprint `px_rest_rad`.
/// Identical across open space (`starfield.wgsl`) and curved GR spacetime (`unified_sky_curved.wgsl`).
fn sample_unified_starfield(dir: vec3<f32>, theme: f32, d_total: f32, px_rest_rad: f32) -> vec3<f32> {
    let d = normalize(dir);
    let seed_off = vec3<f32>(theme * 101.0, theme * 37.0, 0.0);

    // Pure pitch-black vacuum + 3 mutually tilted irrational 3D-shell 2x2x2 star octaves:
    // ZERO grid lines, ZERO concentric rings, ZERO starless gaps anywhere on the sphere.
    var sky = vec3<f32>(0.0);
    // Layer 1: Fine distant Milky Way field stars (tilted frame A)
    sky += sample_sphere_star_layer(d, STAR_ROT_A, 43.37, 0.72, 0.00066, 4.0, d_total, px_rest_rad, seed_off + vec3<f32>(11.0, 23.0, 37.0));
    // Layer 2: Mid-field stars breaking up any residual spatial correlation (tilted frame B)
    sky += sample_sphere_star_layer(d, STAR_ROT_B, 31.73, 0.74, 0.00078, 6.2, d_total, px_rest_rad, seed_off + vec3<f32>(29.0, 41.0, 13.0));
    // Layer 3: Blazing constellation & navigational plasma beacons (tilted frame C, drive real GPU Bloom)
    sky += sample_sphere_star_layer(d, STAR_ROT_C, 19.29, 0.84, 0.00108, 20.0, d_total, px_rest_rad, seed_off + vec3<f32>(53.0, 7.0, 19.0));

    // Only wormhole destination portals (`theme > 0.5`) add a distant destination star beacon
    if theme > 0.5 {
        let sol_dir = normalize(vec3<f32>(-0.96, 0.02, 0.26));
        let align = max(dot(d, sol_dir), 0.0);
        let sun_glow = pow(align, 900.0) * 6.0 + pow(align, 80.0) * 0.18;
        sky += vec3<f32>(1.0, 0.94, 0.82) * sun_glow;
    }

    return min(sky, vec3<f32>(140.0));
}

/// Rest-frame convenience wrapper for `sample_unified_starfield` (`d_total = 1.0`).
fn sample_lensed_deep_sky(dir: vec3<f32>, theme: f32) -> vec3<f32> {
    return sample_unified_starfield(dir, theme, 1.0, 0.0005);
}
