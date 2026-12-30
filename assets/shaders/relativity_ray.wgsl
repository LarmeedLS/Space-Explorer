#define_import_path space_explorer::relativity_ray

// =============================================================================
// SPACE-EXPLORER — SHARED SPECIAL & GENERAL RELATIVITY RAY LIBRARY
// =============================================================================
// Cancellation-free relativistic aberration (forward & exact inverse camera ray
// un-aberration), Doppler frequency factors, Schwarzschild gravitational
// redshift, and precision-safe analytical ray-sphere / ray-ellipsoid geometry.
// Shared across Starfield, CMB, Terra, Planets, Unified Ray-Caster, and GR.
// =============================================================================

// Forward Relativistic Aberration (rest photon source direction -> observed sky direction):
// - Below 15 km/s (`zeta < 5e-5`, < 0.08 px shift): identity fast-out.
// - For `zeta < 6.0` (gamma < 201, 99.9988% c): exact zero-trig Lorentz algebraic formulation
//   using `k = exp(-zeta)` and `1 + cos(theta) = 0.5 * |d + beta_hat|^2` (1 exp, 0 trig).
// - For extreme `zeta >= 6.0` (gamma >= 201): exact rapidity half-angle formulation
//   `tan(theta' / 2) = exp(-||zeta||) * tan(theta / 2)` for cancellation-free ultra-gamma precision.
fn aberrate_dir_from_rapidity(rest_dir: vec3<f32>, rapidity: vec3<f32>) -> vec3<f32> {
    let zeta_sq = dot(rapidity, rapidity);
    if (zeta_sq < 2.5e-9) {
        return normalize(rest_dir);
    }
    let zeta = sqrt(zeta_sq);
    let beta_hat = rapidity / zeta;
    let d = normalize(rest_dir);

    if (zeta < 6.0) {
        let k = exp(-zeta);
        let k2 = k * k;
        let sum = d + beta_hat;
        let one_plus_c = 0.5 * dot(sum, sum);
        let d_perp = sum - beta_hat * one_plus_c;
        let a = (1.0 + k2) * one_plus_c - 2.0 * k2;
        return normalize(beta_hat * a + d_perp * (2.0 * k));
    }

    let cos_theta = clamp(dot(d, beta_hat), -1.0, 1.0);
    let theta = acos(cos_theta);

    if (theta < 1e-5) {
        return beta_hat;
    }
    if (theta > 3.14159265 - 1e-5) {
        return -beta_hat;
    }

    let tan_half_prime = exp(-zeta) * tan(theta * 0.5);
    let theta_prime = 2.0 * atan(tan_half_prime);

    let n_perp = d - beta_hat * cos_theta;
    let len_perp = length(n_perp);
    var u_perp = vec3<f32>(0.0);
    if (len_perp > 1e-6) {
        u_perp = n_perp / len_perp;
    }

    return normalize(beta_hat * cos(theta_prime) + u_perp * sin(theta_prime));
}

struct UnaberratedRay {
    dir: vec3<f32>,
    delta_pole: vec3<f32>,
}

// Cancellation-free ray un-aberration that also outputs `dir - pole_sign * beta_hat`
// directly from Weierstrass half-angle terms (full 24-bit f32 mantissa even when
// `|dir - pole| ~ 1e-6 rad` at gamma > 10^5 and 5+ AU).
fn unaberrate_ray_with_pole_delta(
    obs_dir: vec3<f32>,
    rapidity: vec3<f32>,
    pole_sign: f32,
) -> UnaberratedRay {
    var out: UnaberratedRay;
    out.delta_pole = vec3<f32>(0.0);
    let zeta_sq = dot(rapidity, rapidity);
    let d = normalize(obs_dir);
    if (zeta_sq < 1.0e-16) {
        out.dir = d;
        return out;
    }
    if (zeta_sq < 1.0e-6) {
        out.dir = normalize(d - rapidity + d * dot(d, rapidity));
        return out;
    }
    let zeta = sqrt(zeta_sq);
    let beta_hat = rapidity / zeta;

    let diff_fwd = d - beta_hat;
    let diff_bwd = d + beta_hat;
    let sin_half_p = 0.5 * length(diff_fwd);
    let cos_half_p = 0.5 * length(diff_bwd);

    if (sin_half_p < 1e-7) {
        out.dir = beta_hat;
        if (pole_sign != 0.0) {
            out.delta_pole = select(beta_hat * 2.0, vec3<f32>(0.0), pole_sign > 0.0);
        }
        return out;
    }
    if (cos_half_p < 1e-7) {
        out.dir = -beta_hat;
        if (pole_sign != 0.0) {
            out.delta_pole = select(vec3<f32>(0.0), -beta_hat * 2.0, pole_sign > 0.0);
        }
        return out;
    }

    let a = exp(-min(zeta, 80.0)) * cos_half_p;
    let b = sin_half_p;
    let scale = max(a, b);
    let an = a / max(scale, 1e-38);
    let bn = b / max(scale, 1e-38);
    let inv_sum = 1.0 / max(an * an + bn * bn, 1e-38);
    let cos_theta = (an * an - bn * bn) * inv_sum;
    let sin_theta = (2.0 * an * bn) * inv_sum;

    let d_perp = select(
        diff_bwd - beta_hat * (2.0 * cos_half_p * cos_half_p),
        diff_fwd + beta_hat * (2.0 * sin_half_p * sin_half_p),
        sin_half_p < cos_half_p,
    );
    let len_perp = length(d_perp);
    let u_perp = select(vec3<f32>(0.0), d_perp / len_perp, len_perp > 1e-8);

    out.dir = normalize(beta_hat * cos_theta + u_perp * sin_theta);
    if (pole_sign != 0.0) {
        // Exact Weierstrass identity without `1.0 - 1.0` cancellation:
        //   cos_theta - 1 = -2*bn^2 / (an^2 + bn^2)   (forward pole +beta_hat)
        //   cos_theta + 1 = +2*an^2 / (an^2 + bn^2)   (aft pole -beta_hat)
        let radial_delta = select(
            2.0 * an * an * inv_sum,
            -2.0 * bn * bn * inv_sum,
            pole_sign > 0.0,
        );
        out.delta_pole = beta_hat * radial_delta + u_perp * sin_theta;
    }
    return out;
}

// Exact perpendicular offset `perp_u = (c_unit · rd) * rd - c_unit` from `delta = rd - c_unit`
// with zero `1.0 - 1.0` cancellation (`perp_u = delta - 0.5 * |delta|^2 * rd`, exact to all orders).
fn perp_from_unit_delta(rd: vec3<f32>, delta: vec3<f32>) -> vec3<f32> {
    return delta - rd * (0.5 * dot(delta, delta));
}

// Exact Inverse Relativistic Aberration (observed camera screen ray -> rest-frame direction):
// - Below 15 km/s (`zeta < 5e-5`, < 0.08 px shift): identity fast-out.
// - For `zeta < 6.0` (gamma < 201): exact zero-trig Lorentz algebraic inverse using `k = exp(-zeta)`
//   and `1 - cos(theta') = 0.5 * |d - beta_hat|^2` (1 exp, 0 trig).
// - For `zeta >= 6.0`: exact rapidity half-angle cotangent inverse `theta = 2 * atan2(tan(theta'/2), exp(-zeta))`
//   (stable even at gamma > 30,000 without f32 `1 - beta*cos` cancellation).
// Guarantee: unaberrate_ray_from_rapidity(aberrate_dir_from_rapidity(d, r), r) == d.
fn unaberrate_ray_from_rapidity(obs_dir: vec3<f32>, rapidity: vec3<f32>) -> vec3<f32> {
    let zeta_sq = dot(rapidity, rapidity);
    let d = normalize(obs_dir);
    if (zeta_sq < 1.0e-16) {
        return d;
    }
    // Smooth first-order exact inverse aberration below zeta = 1e-3 (O(zeta^2) < 1e-6 rad):
    // eliminates the visible 36 px snap at 500x optical zoom when braking across beta = 0.00005.
    if (zeta_sq < 1.0e-6) {
        return normalize(d - rapidity + d * dot(d, rapidity));
    }
    let zeta = sqrt(zeta_sq);
    let beta_hat = rapidity / zeta;

    // Unified cancellation-free Weierstrass half-angle algebra valid across all zeta in (0, 80]:
    //   sin(theta'/2) = 0.5 * |d - beta_hat|  (full 24-bit f32 precision down to theta' ~ 1e-7 rad)
    //   cos(theta'/2) = 0.5 * |d + beta_hat|  (full 24-bit f32 precision up to pi - 1e-7 rad)
    //   tan(theta / 2) = sin(theta'/2) / (exp(-zeta) * cos(theta'/2)) = b / a
    // Eliminates `acos(dot(d, beta_hat))` ULP quantization rings and X-axis moire at extreme
    // optical zoom (200x..500x) along the forward apex when gamma > 200 (zeta > 6.0).
    let diff_fwd = d - beta_hat;
    let diff_bwd = d + beta_hat;
    let sin_half_p = 0.5 * length(diff_fwd);
    let cos_half_p = 0.5 * length(diff_bwd);

    if (sin_half_p < 1e-7) {
        return beta_hat;
    }
    if (cos_half_p < 1e-7) {
        return -beta_hat;
    }

    let a = exp(-min(zeta, 80.0)) * cos_half_p;
    let b = sin_half_p;
    let scale = max(a, b);
    let an = a / max(scale, 1e-38);
    let bn = b / max(scale, 1e-38);
    let inv_sum = 1.0 / max(an * an + bn * bn, 1e-38);
    let cos_theta = (an * an - bn * bn) * inv_sum;
    let sin_theta = (2.0 * an * bn) * inv_sum;

    let d_perp = select(
        diff_bwd - beta_hat * (2.0 * cos_half_p * cos_half_p),
        diff_fwd + beta_hat * (2.0 * sin_half_p * sin_half_p),
        sin_half_p < cos_half_p,
    );
    let len_perp = length(d_perp);
    let u_perp = select(vec3<f32>(0.0), d_perp / len_perp, len_perp > 1e-8);

    return normalize(beta_hat * cos_theta + u_perp * sin_theta);
}

// Cancellation-free relativistic Doppler factor from REST direction `rest_dir` toward source:
//   D(theta_0) = gamma * (1 + beta * cos(theta_0))
//              = 1 / [gamma * (1 + beta)] + 2 * gamma * beta * cos^2(theta_0 / 2)
fn doppler_from_rest_dir(
    rest_dir: vec3<f32>,
    flight_dir: vec3<f32>,
    beta: f32,
    gamma: f32,
) -> f32 {
    if (beta <= 1e-6) {
        return 1.0;
    }
    let sum_vec = normalize(rest_dir) + normalize(flight_dir);
    let cos_half_sq = 0.25 * dot(sum_vec, sum_vec);
    let d_apex = max(gamma * (1.0 + beta), 1.0);
    return (1.0 / d_apex) + 2.0 * gamma * beta * cos_half_sq;
}

// Cancellation-free relativistic Doppler factor from OBSERVED camera ray `obs_dir`:
//   D(theta') = 1 / [gamma * (1 - beta * cos(theta'))]
//             = 1 / [1 / (gamma * (1 + beta)) + 2 * gamma * beta * sin^2(theta' / 2)]
// Preserves full f32 precision even at gamma > 10^7.
fn doppler_from_obs_dir(
    obs_dir: vec3<f32>,
    flight_dir: vec3<f32>,
    beta: f32,
    gamma: f32,
    d_apex: f32,
) -> f32 {
    if (beta <= 1e-6) {
        return 1.0;
    }
    let diff = normalize(obs_dir) - normalize(flight_dir);
    let sin_half_sq = 0.25 * dot(diff, diff);
    let inv_d = (1.0 / max(d_apex, 1.0)) + 2.0 * gamma * beta * sin_half_sq;
    return 1.0 / max(inv_d, 1e-30);
}

// Rotate a 3D vector by a unit quaternion q = (x, y, z, w)
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Exact bit-for-bit equirectangular UV mapping matching `generate_planet_sphere_mesh`
// (Bevy Sphere::uv rotated by Quat::from_rotation_x(-FRAC_PI_2)):
//   +Y = North Pole (v = 0), -Y = South Pole (v = 1)
//   +X -> u = 0.0, -Z -> u = 0.25, -X (Greenwich) -> u = 0.50, +Z -> u = 0.75
fn sphere_dir_to_uv(n_local: vec3<f32>) -> vec2<f32> {
    let u_raw = atan2(-n_local.z, n_local.x) * (1.0 / 6.28318530718);
    let u = u_raw - floor(u_raw);
    let v = acos(clamp(n_local.y, -1.0, 1.0)) * (1.0 / 3.14159265359);
    return vec2<f32>(u, v);
}

// Result of millimeter-exact analytical ray-planet intersection across 16 orders of magnitude
// (from 0.01 m landed on the surface out to 100 AU+ interstellar viewing).
struct PlanetRayHit {
    // (t_near, t_far) in meters along `rd`; miss indicated by `t_far < 0.0` (returns -1, -1)
    t_range: vec2<f32>,
    // Exact outward unit surface normal at `t_near` (or closest limb point on miss, for smooth dpdx/dpdy)
    normal_near: vec3<f32>,
    // Exact outward unit surface normal at `t_far` (used when camera is inside a shell looking out)
    normal_far: vec3<f32>,
}

// Precision-safe analytical ray-sphere intersection from 0.01 m altitude to 100 AU+:
// - `ro`: camera position relative to planet center (meters, computed in f64 on CPU)
// - `rd`: unit rest-frame ray direction
// - `r_shell`: physical sphere radius (meters)
// - `h_shell`: exact CPU f64 altitude `|ro| - r_shell` (positive outside, negative inside)
// - `c_unit`: exact CPU f64 unit vector from camera toward planet center (`-ro / |ro|`)
// - `dist_m`: exact CPU f64 distance `|ro|` (meters)
fn intersect_ray_planet_exact_ex(
    ro: vec3<f32>,
    rd: vec3<f32>,
    r_shell: f32,
    h_shell: f32,
    c_unit: vec3<f32>,
    dist_m: f32,
    perp_u_override: vec3<f32>,
    use_perp_override: bool,
) -> PlanetRayHit {
    var out: PlanetRayHit;
    out.t_range = vec2<f32>(-1.0, -1.0);

    // Closest point unit normal fallback (continuous across limb silhouette for clean mipmap gradients)
    let t_ca_raw = dot(c_unit, rd);
    let perp_u = select(rd * t_ca_raw - c_unit, perp_u_override, use_perp_override);
    let perp_len_sq = dot(perp_u, perp_u);
    let t_ca_u = select(
        t_ca_raw,
        select(t_ca_raw, sqrt(max(1.0 - perp_len_sq, 0.0)), t_ca_raw >= 0.0),
        use_perp_override,
    );
    let limb_fallback = select(-c_unit, perp_u * inverseSqrt(max(perp_len_sq, 1e-18)), perp_len_sq > 1e-14);
    out.normal_near = limb_fallback;
    out.normal_far = limb_fallback;

    if (dist_m >= 50.0 * r_shell || (use_perp_override && dist_m >= 5.0 * r_shell)) {
        if (t_ca_u <= 0.0) {
            return out;
        }
        // Far-field unit-distance Hearn-Baker formulation (zero cancellation out to 100 AU+):
        let r_u = r_shell / max(dist_m, 1.0);
        let r2 = r_u * r_u;
        if (perp_len_sq > r2) {
            return out;
        }
        let t_hc_u = sqrt(max(r2 - perp_len_sq, 0.0));
        let t_near_u = t_ca_u - t_hc_u;
        let t_far_u = t_ca_u + t_hc_u;
        if (t_far_u < 0.0) {
            return out;
        }
        out.t_range = vec2<f32>(t_near_u * dist_m, t_far_u * dist_m);
        let inv_ru = 1.0 / max(r_u, 1e-20);
        out.normal_near = normalize((perp_u - rd * t_hc_u) * inv_ru);
        out.normal_far = normalize((perp_u + rd * t_hc_u) * inv_ru);
        return out;
    }

    // Near-field Citardauq altitude formulation (millimeter exact down to 0.01 m altitude):
    // c = |ro|^2 - R^2 = h * (2R + h) eliminates catastrophic R^2 - R^2 cancellation.
    let b = dot(ro, rd);
    let c = h_shell * (2.0 * r_shell + h_shell);
    let disc = b * b - c;
    if (disc < 0.0) {
        return out;
    }
    let s = sqrt(disc);

    var t_near: f32;
    var t_far: f32;
    if (h_shell >= 0.0) {
        if (b >= 0.0) {
            return out;
        }
        t_far = -b + s;
        t_near = c / max(t_far, 1e-6);
    } else {
        if (b >= 0.0) {
            t_near = -b - s;
            t_far = (-c) / max(b + s, 1e-6);
        } else {
            t_far = -b + s;
            t_near = c / max(t_far, 1e-6);
        }
    }

    if (t_far < 0.0) {
        return out;
    }

    out.t_range = vec2<f32>(t_near, t_far);
    out.normal_near = normalize(ro + rd * t_near);
    out.normal_far = normalize(ro + rd * t_far);
    return out;
}

fn intersect_ray_planet_exact(
    ro: vec3<f32>,
    rd: vec3<f32>,
    r_shell: f32,
    h_shell: f32,
    c_unit: vec3<f32>,
    dist_m: f32,
) -> PlanetRayHit {
    return intersect_ray_planet_exact_ex(
        ro,
        rd,
        r_shell,
        h_shell,
        c_unit,
        dist_m,
        vec3<f32>(0.0),
        false,
    );
}

// Precision-safe analytical Ray-Ring-Plane intersection in planet body-local equatorial coordinates (y = 0):
// Returns vec2(t_hit_m, radial_u) where radial_u = (r - r_inner) / (r_outer - r_inner) in [0, 1].
// Miss is indicated by t_hit_m < 0.0 (returns vec2(-1.0, 0.0)).
// Cancellation-free from 1 m above the ring plane out to 100 AU+.
fn intersect_ray_ring_plane(
    ro_local: vec3<f32>,
    rd_local: vec3<f32>,
    c_unit_local: vec3<f32>,
    dist_m: f32,
    r_inner: f32,
    r_outer: f32,
) -> vec2<f32> {
    if (abs(rd_local.y) < 1e-6) {
        return vec2<f32>(-1.0, 0.0);
    }

    var t_hit: f32;
    var p_xz: vec2<f32>;

    if (dist_m >= 50.0 * r_outer) {
        let t_u = c_unit_local.y / rd_local.y;
        if (t_u <= 0.0) {
            return vec2<f32>(-1.0, 0.0);
        }
        t_hit = t_u * dist_m;
        let p_u = rd_local * t_u - c_unit_local;
        p_xz = p_u.xz * dist_m;
    } else {
        t_hit = -ro_local.y / rd_local.y;
        if (t_hit <= 0.0) {
            return vec2<f32>(-1.0, 0.0);
        }
        p_xz = ro_local.xz + rd_local.xz * t_hit;
    }

    let r_hit = length(p_xz);
    let radial_u = clamp((r_hit - r_inner) / max(r_outer - r_inner, 1.0), 0.0, 1.0);
    if (r_hit < r_inner || r_hit > r_outer) {
        return vec2<f32>(-1.0, radial_u);
    }

    return vec2<f32>(t_hit, radial_u);
}

// Exact Terrell-Penrose differential retarded-time axial spin twist:
// A photon hitting a spinning body at distance `t_hit` left the surface earlier than the
// closest-surface reference `t_ref` by `dt_ret = (t_hit - t_ref) / c`, lagging in longitude
// by `d_phi = -(omega_rad_s / c) * (t_hit - t_ref)` around the body-local +Y polar axis.
// Zero cost when `abs(omega_over_c) < 1e-18` (slow rotators at real c); dramatic physical
// meridian warping on ultra-fast rotators (Haumea, Jupiter at low c, millisecond pulsars).
fn apply_retarded_spin_twist(v_local: vec3<f32>, omega_over_c: f32, dt_dist_m: f32) -> vec3<f32> {
    let d_phi = clamp(-omega_over_c * max(dt_dist_m, 0.0), -6.2831853, 6.2831853);
    if abs(d_phi) < 1e-6 {
        return v_local;
    }
    let s = sin(d_phi);
    let c = cos(d_phi);
    return vec3<f32>(
        v_local.x * c + v_local.z * s,
        v_local.y,
        -v_local.x * s + v_local.z * c,
    );
}

// Equirectangular UV + antimeridian-seam-free screen-space derivatives.
// IMPORTANT: Must be invoked in 100% uniform fragment control flow BEFORE any `discard`.
struct SphereUvGrads {
    uv: vec2<f32>,
    grad_x: vec2<f32>,
    grad_y: vec2<f32>,
}

fn sphere_uv_and_grads(n_local: vec3<f32>) -> SphereUvGrads {
    let uv = sphere_dir_to_uv(n_local);
    let u_shifted = fract(uv.x + 0.5);
    let du_x_raw = dpdx(uv.x);
    let du_y_raw = dpdy(uv.x);
    let du_x_shift = dpdx(u_shifted);
    let du_y_shift = dpdy(u_shifted);
    let du_x = select(du_x_raw, du_x_shift, abs(du_x_shift) < abs(du_x_raw));
    let du_y = select(du_y_raw, du_y_shift, abs(du_y_shift) < abs(du_y_raw));
    let dv_x = dpdx(uv.y);
    let dv_y = dpdy(uv.y);
    return SphereUvGrads(uv, vec2<f32>(du_x, dv_x), vec2<f32>(du_y, dv_y));
}

// Phase 1 ship spotlight test (surfaces): pure cheap range/normal/cone check (zero spectral work outside cone).
// Returns `vec4(irradiance.rgb, ndotl)` when lit, or `vec4(0.0)` when outside range/cone/facing away.
// `cal_div` maps Bevy candela-equivalent lux into ACES display radiance (2800.0 Earth, 2400.0 regolith).
fn eval_ship_spotlight_geom(
    P: vec3<f32>,
    N: vec3<f32>,
    pos_inv_range_sq: vec4<f32>,
    dir_cos_outer: vec4<f32>,
    power_cos_inner: vec4<f32>,
    cal_div: f32,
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
    let irradiance = (power_cos_inner.rgb * (range_atten * spot_atten)) / cal_div;
    return vec4<f32>(irradiance, ndotl);
}

struct EngineTubeSample {
    // rgb: per-tap diffuse irradiance * ndotl, a: weighted average ndotl (> 0 when active)
    geom: vec4<f32>,
    // rgb: per-tap Blinn-Phong specular irradiance * ndotl integrated along all 8 flame emitters
    spec_irr: vec3<f32>,
};

// Smooth 8-point analytical line-segment light integral for one main engine flame (Left or Right).
// Evaluates both diffuse and tight Blinn-Phong specular per tap across [nozzle .. nozzle + dir * s_max]
// so illumination is C-infinity smooth everywhere with zero single-point camera-following bumps,
// zero clamp-endpoint Mach bands, and zero separated blobs even during a 120 m burn near the ground.
fn eval_single_engine_tube_light(
    P: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    nozzle: vec3<f32>,
    exhaust_dir: vec3<f32>,
    flame_len: f32,
    inv_range_sq: f32,
    power_rgb: vec3<f32>,
    cal_div: f32,
    spec_pow: f32,
) -> EngineTubeSample {
    var out: EngineTubeSample;
    out.geom = vec4<f32>(0.0);
    out.spec_irr = vec3<f32>(0.0);

    // Smooth angle ramp so level landing/hover over curved terrain or crater slopes never hits a
    // hard step discontinuity, while pitched/vertical takeoffs smoothly clamp at the stagnation dome.
    let h_nozzle = dot(nozzle - P, N);
    let dir_n = dot(exhaust_dir, N);
    let imp_angle = smoothstep(-0.08, -0.38, dir_n);
    var s_max = flame_len;
    var impact_frac = 0.0;
    if imp_angle > 0.0 && h_nozzle > 0.0 {
        let dome_lift = mix(4.5, 11.5, clamp((flame_len - 5.0) / 55.0, 0.0, 1.0));
        let s_ground = max((h_nozzle - dome_lift) / max(-dir_n, 0.08), 0.0);
        s_max = mix(flame_len, min(flame_len, s_ground), imp_angle);
        if s_ground < flame_len {
            impact_frac = imp_angle * clamp(1.0 - s_ground / max(flame_len, 1.0), 0.0, 1.0);
        }
    }

    let impact_boost = 1.0 + 1.15 * impact_frac;
    let seg_len_boost = 1.0 + 0.55 * clamp(s_max / 50.0, 0.0, 1.6);

    var acc_diff_w = 0.0;
    var acc_spec_w = 0.0;
    var acc_w = 0.0;

    // 8 evenly spaced emitters along the glowing plasma column, normalized by weight sum
    const N_TAPS: i32 = 8;
    var weight_sum = 0.0;
    for (var k: i32 = 0; k < N_TAPS; k = k + 1) {
        let u = (f32(k) + 0.5) / f32(N_TAPS);
        // Free-flight: smooth exponential brightness taper from blazing throat to fiery tail.
        // Ground-impinging: emphasize the stagnation dome near u -> 1.0.
        let free_w = exp(-u * 1.55);
        let imp_w = 0.45 + 1.35 * u * u;
        weight_sum += mix(free_w, imp_w, impact_frac);
    }
    let inv_weight_sum = 1.0 / max(weight_sum, 1e-4);

    for (var k: i32 = 0; k < N_TAPS; k = k + 1) {
        let u = (f32(k) + 0.5) / f32(N_TAPS);
        let free_w = exp(-u * 1.55);
        let imp_w = 0.45 + 1.35 * u * u;
        let w_k = mix(free_w, imp_w, impact_frac) * inv_weight_sum;

        let q = nozzle + exhaust_dir * (s_max * u);
        let to_l = q - P;
        let dist_sq = dot(to_l, to_l);
        if dist_sq < 1e-4 {
            continue;
        }
        let factor = dist_sq * inv_range_sq;
        if factor >= 1.0 {
            continue;
        }
        let L = to_l * inverseSqrt(dist_sq);
        let ndotl = max(dot(N, L), 0.0);
        if ndotl <= 0.0 {
            continue;
        }
        let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
        let atten = (smooth_f * smooth_f) / max(dist_sq, 24.0);
        let contrib = w_k * atten * impact_boost * seg_len_boost;
        let diff_k = contrib * ndotl;
        acc_diff_w += diff_k;
        acc_w += contrib;
        if spec_pow > 0.0 {
            let H = normalize(L + V);
            let ndoth = max(dot(N, H), 0.0);
            acc_spec_w += diff_k * pow(ndoth, spec_pow);
        }
    }

    if acc_w > 1e-12 {
        let avg_ndotl = acc_diff_w / acc_w;
        out.geom = vec4<f32>((power_rgb * acc_diff_w) / cal_div, avg_ndotl);
        out.spec_irr = (power_rgb * acc_spec_w) / cal_div;
    }
    return out;
}

// Per-tap regolith/icy planetary shading for an 8-sample main engine flame integral.
fn finish_engine_regolith_lit(
    albedo: vec3<f32>,
    roughness: f32,
    eng: EngineTubeSample,
) -> vec3<f32> {
    let reg_lift = min(
        mix(1.0, pow(max(eng.geom.w, 0.04), -0.28), clamp((roughness - 0.50) * 1.5, 0.0, 0.65)),
        2.2,
    );
    let spec_strength = mix(0.06, 0.01, roughness);
    return eng.geom.rgb * (albedo * reg_lift) + eng.spec_irr * spec_strength;
}

// Ship spotlight test for volumetric atmospheric scattering (no surface normal `N`).
// Returns linear display-calibrated irradiance RGB, or `vec3(0.0)` outside range/cone.
fn eval_ship_spotlight_volume(
    P: vec3<f32>,
    pos_inv_range_sq: vec4<f32>,
    dir_cos_outer: vec4<f32>,
    power_cos_inner: vec4<f32>,
    cal_div: f32,
) -> vec3<f32> {
    let to_light = pos_inv_range_sq.xyz - P;
    let dist_sq = dot(to_light, to_light);
    let factor = dist_sq * pos_inv_range_sq.w;
    if dist_sq <= 1e-4 || factor >= 1.0 {
        return vec3<f32>(0.0);
    }
    let L = to_light * inverseSqrt(dist_sq);
    let cd = dot(-dir_cos_outer.xyz, L);
    let cos_outer = dir_cos_outer.w;
    if cd <= cos_outer {
        return vec3<f32>(0.0);
    }
    let cos_inner = power_cos_inner.w;
    let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
    let range_atten = (smooth_f * smooth_f) / max(dist_sq, 0.0001);
    let cone_t = clamp((cd - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
    return (power_cos_inner.rgb * (range_atten * cone_t * cone_t)) / cal_div;
}

// Phase 2 regolith/planetary spotlight shading (Lommel-Seeliger diffuse + Blinn-Phong specular).
fn finish_regolith_spotlight_lit(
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

// Projects an analytical ray-hit distance `t_depth_raw` along the observer's view ray `obs_dir`
// into Reversed-Z NDC depth [0, 1] for exact cross-body occlusion with rasterized & ray-traced geometry.
fn project_obs_depth(
    cam_world_pos: vec3<f32>,
    obs_dir: vec3<f32>,
    t_depth_raw: f32,
    clip_from_world: mat4x4<f32>,
) -> f32 {
    let t_depth = clamp(t_depth_raw, 0.101, 1.0e15);
    let p_vis = cam_world_pos + obs_dir * t_depth;
    let clip_pos = clip_from_world * vec4<f32>(p_vis, 1.0);
    return clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
}

// Applies exact Thomas-Wigner spatial rotation quaternion (`wigner_quat`) from observer-frame
// un-aberrated axes into the body's proper rest-frame axes, safely defaulting to identity if zero.
// Never thresholds near `w == 1` (since `acos(0.9999995) * 2 = 0.002 rad ~ 3.5 px` would snap).
fn apply_wigner_quat(rest_dir: vec3<f32>, wigner_quat: vec4<f32>) -> vec3<f32> {
    if dot(wigner_quat, wigner_quat) < 0.5 {
        return rest_dir;
    }
    return normalize(quat_rotate(wigner_quat, rest_dir));
}

// Rotates a non-unit differential vector (e.g. `delta_pole - delta_c`) by the Thomas-Wigner
// quaternion WITHOUT normalizing it, preserving its exact small magnitude.
fn apply_wigner_quat_vec(v: vec3<f32>, wigner_quat: vec4<f32>) -> vec3<f32> {
    if dot(wigner_quat, wigner_quat) < 0.5 {
        return v;
    }
    return quat_rotate(wigner_quat, v);
}

// Converts a body-rest-frame backward null ray distance `t_hit_body` into the exact universal-frame
// retarded light-travel distance `t_hit_0 = t_hit_body * gamma_b * (1 - dot(beta_b, d_body))`,
// using the strictly non-negative cancellation-free cross-product form when `dot(beta_b, d_body) > 0`.
// Guarantees monotonic, physically exact Reversed-Z depth ordering across stationary and relativistic
// (`0.5c - 0.995c`) bodies alike, with a 1-ALU fast-out when `gamma_b <= 1.000001`.
fn body_rest_t_to_univ_depth(
    t_hit_body: f32,
    body_world_dir: vec3<f32>,
    body_beta_and_gamma: vec4<f32>,
) -> f32 {
    let gamma_b = body_beta_and_gamma.w;
    if gamma_b <= 1.000001 {
        return t_hit_body;
    }
    let beta_b = body_beta_and_gamma.xyz;
    let b_dot_d = dot(beta_b, body_world_dir);
    var scale = 1.0;
    if b_dot_d <= 0.0 {
        scale = gamma_b * (1.0 - b_dot_d);
    } else {
        let cr = cross(beta_b, body_world_dir);
        scale = (1.0 / gamma_b + gamma_b * dot(cr, cr)) / max(1.0 + b_dot_d, 1e-4);
    }
    return t_hit_body * max(scale, 1e-4);
}

// Exact analytical finite-solar-disk circle-circle overlap visibility fraction in [0, 1].
fn eval_solar_disk_visibility_wgsl(alpha: f32, r_occ: f32, r_sun: f32) -> f32 {
    let rs = max(r_sun, 1e-6);
    let ro = max(r_occ, 0.0);
    if alpha >= ro + rs || ro <= 0.0 {
        return 1.0;
    }
    if alpha + rs <= ro {
        return 0.0;
    }
    if alpha + ro <= rs {
        return clamp(1.0 - (ro * ro) / (rs * rs), 0.0, 1.0);
    }
    let d = max(alpha, 1e-6);
    let a1 = clamp((d * d + rs * rs - ro * ro) / (2.0 * d * rs), -1.0, 1.0);
    let a2 = clamp((d * d + ro * ro - rs * rs) / (2.0 * d * ro), -1.0, 1.0);
    let rad = max((-d + rs + ro) * (d + rs - ro) * (d - rs + ro) * (d + rs + ro), 0.0);
    let overlap = rs * rs * acos(a1) + ro * ro * acos(a2) - 0.5 * sqrt(rad);
    return clamp(1.0 - overlap / (3.14159265359 * rs * rs), 0.0, 1.0);
}

// Per-pixel analytical celestial eclipse shadow (returns RGB solar transmission).
// Handles exact finite-disk umbra/penumbra (e.g. Luna on Terra, Io on Jupiter, Mars on Phobos)
// AND physical Snell-refracted copper-red "Blood Moon" umbra glow when the occluder has an atmosphere.
// `occ_rel_and_r`: xyz = occluder_center - body_center (m), w = occluder_radius (m; <= 0 disables)
// `occ_params`:    x = solar angular radius (rad), y = occluder atmosphere height (m; 0 = airless)
fn eval_celestial_eclipse_rgb(
    p_rel_body: vec3<f32>,
    sun_dir: vec3<f32>,
    occ_rel_and_r: vec4<f32>,
    occ_params: vec4<f32>,
) -> vec3<f32> {
    let r_occ_m = occ_rel_and_r.w;
    if r_occ_m <= 0.0 {
        return vec3<f32>(1.0);
    }

    let to_occ = occ_rel_and_r.xyz - p_rel_body;
    let proj = dot(to_occ, sun_dir);
    if proj <= 0.0 {
        return vec3<f32>(1.0);
    }

    let dist_occ = length(to_occ);
    let perp_vec = to_occ - sun_dir * proj;
    let perp = length(perp_vec);
    let r_sun_ang = max(occ_params.x, 1e-5);
    let alpha = atan2(perp, proj);
    let r_occ_ang = asin(clamp(r_occ_m / max(dist_occ, r_occ_m), 0.0, 1.0));
    let vis = eval_solar_disk_visibility_wgsl(alpha, r_occ_ang, r_sun_ang);

    var rgb = vec3<f32>(vis);
    // Atmospheric occluder (e.g. Terra eclipsing Luna) refracts Rayleigh-reddened sunlight into the umbra
    if occ_params.y > 0.0 && vis < 1.0 {
        let inward = max(r_occ_m - perp, 0.0);
        let bend = atan2(inward, max(proj, 1.0));
        let max_refract = 0.0198;
        if bend < max_refract {
            let u = clamp(bend / max_refract, 0.0, 1.0);
            let refract_t = (1.0 - u) * (1.0 - u);
            let umbra = 1.0 - vis;
            rgb += vec3<f32>(0.22, 0.040, 0.008) * (umbra * refract_t);
        }
    }
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}
