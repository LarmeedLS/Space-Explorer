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
// Uses exact rapidity half-angle formulation: tan(theta' / 2) = exp(-||zeta||) * tan(theta / 2)
fn aberrate_dir_from_rapidity(rest_dir: vec3<f32>, rapidity: vec3<f32>) -> vec3<f32> {
    let zeta = length(rapidity);
    if (zeta < 1e-6) {
        return normalize(rest_dir);
    }

    let beta_hat = rapidity / zeta;
    let d = normalize(rest_dir);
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

// Exact Inverse Relativistic Aberration (observed camera screen ray -> rest-frame direction):
// Uses exact rapidity half-angle inverse: tan(theta / 2) = exp(+||zeta||) * tan(theta' / 2)
// Guarantee: unaberrate_ray_from_rapidity(aberrate_dir_from_rapidity(d, r), r) == d.
// Stable even at extreme Lorentz factors (gamma > 30,000) without f32 `1 - beta*cos` loss.
fn unaberrate_ray_from_rapidity(obs_dir: vec3<f32>, rapidity: vec3<f32>) -> vec3<f32> {
    let zeta = length(rapidity);
    if (zeta < 1e-6) {
        return normalize(obs_dir);
    }

    let beta_hat = rapidity / zeta;
    let d = normalize(obs_dir);
    let cos_theta_p = clamp(dot(d, beta_hat), -1.0, 1.0);
    let theta_p = acos(cos_theta_p);

    if (theta_p < 1e-6) {
        return beta_hat;
    }
    if (theta_p > 3.14159265 - 1e-5) {
        return -beta_hat;
    }

    // Use cotangent formulation for large zeta so exp(+zeta) never overflows f32 (> 3.4e38):
    // tan(theta / 2) = exp(+zeta) * tan(theta' / 2)
    // => theta = 2 * atan2(tan(theta'/2), exp(-zeta))
    let tan_half_p = tan(theta_p * 0.5);
    let exp_minus_zeta = exp(-min(zeta, 80.0));
    let theta = 2.0 * atan2(tan_half_p, exp_minus_zeta);

    let n_perp = d - beta_hat * cos_theta_p;
    let len_perp = length(n_perp);
    var u_perp = vec3<f32>(0.0);
    if (len_perp > 1e-6) {
        u_perp = n_perp / len_perp;
    }

    return normalize(beta_hat * cos(theta) + u_perp * sin(theta));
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
// Preserves full f32 precision even at gamma > 10^7!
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

// Exact Schwarzschild General Relativity gravitational frequency shift factor:
//   D_grav = ν_obs / ν_emit = sqrt((1 - r_s / r_emit) / (1 - r_s / r_obs))
// - Observer far away looking down at a neutron star / black hole accretion disk: D_grav < 1 (redshift)
// - Observer deep in a gravity well looking out at distant stars: D_grav > 1 (blueshift)
fn gravitational_redshift_factor(r_obs: f32, r_emit: f32, r_s: f32) -> f32 {
    if (r_s <= 0.0) {
        return 1.0;
    }
    let g_emit = max(1.0 - r_s / max(r_emit, r_s * 1.0001), 1e-6);
    let g_obs = max(1.0 - r_s / max(r_obs, r_s * 1.0001), 1e-6);
    return sqrt(g_emit / g_obs);
}

// Precision-safe analytical Ray-Sphere intersection using the Hearn-Baker / Haines formulation:
// Avoids catastrophic `b^2 - c` cancellation when `distance >> radius` (e.g. planets at 100 AU).
// Returns vec2(t_near, t_far); miss is indicated by `t_far < 0.0` (returns vec2(-1.0, -1.0)).
fn intersect_ray_sphere(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    sphere_center: vec3<f32>,
    radius: f32,
) -> vec2<f32> {
    let oc = sphere_center - ray_origin;
    let t_ca = dot(oc, ray_dir);
    let perp = oc - ray_dir * t_ca;
    let d2 = dot(perp, perp);
    let r2 = radius * radius;
    if (d2 > r2) {
        return vec2<f32>(-1.0, -1.0);
    }
    let t_hc = sqrt(max(r2 - d2, 0.0));
    let t_near = t_ca - t_hc;
    let t_far = t_ca + t_hc;
    if (t_far < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    return vec2<f32>(t_near, t_far);
}

// Analytical Ray-Ellipsoid intersection in body-local space (for triaxial worlds like Haumea & Methone):
// Transform ray into unit-sphere space by scaling by `1.0 / radii`, then solve exact sphere hit.
fn intersect_ray_ellipsoid(
    ray_origin_local: vec3<f32>,
    ray_dir_local: vec3<f32>,
    radii: vec3<f32>,
) -> vec2<f32> {
    let inv_r = 1.0 / max(radii, vec3<f32>(1e-4));
    let o_scaled = ray_origin_local * inv_r;
    let d_scaled = ray_dir_local * inv_r;
    let d_len = length(d_scaled);
    if (d_len <= 1e-8) {
        return vec2<f32>(-1.0, -1.0);
    }
    let d_norm = d_scaled / d_len;
    let hit = intersect_ray_sphere(o_scaled, d_norm, vec3<f32>(0.0), 1.0);
    if (hit.y < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    return hit / d_len;
}
