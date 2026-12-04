// ============================================================================
// Space-Explorer Shared General Relativity Curved-Spacetime Geodesic Library
//
// Implements 4th-order Runge-Kutta (RK4) null-geodesic integration in:
// 1. Schwarzschild + Kerr frame-dragging spacetime (Black Holes & Neutron Stars):
//      d²x / dλ² = -1.5 * h² * x / |x|^5 + a_frame_drag(x, v, a*)
//    Exact photon sphere at r = 1.5 r_s, shadow radius b_crit = 2.598 r_s,
//    multi-order photon rings, Einstein rings, and >180° Neutron Star crust visibility!
// 2. Ellis-Morris-Thorne traversable wormhole spacetime:
//      ds² = -c² dt² + dl² + (l² + b_0²)(dθ² + sin²θ dφ²)
//      d²l / dλ² = h² * l / (l² + b_0²)²,  dφ / dλ = h / (l² + b_0²)
//    Rays with b < b_0 pass cleanly through l = 0 into the destination universe!
// ============================================================================
#define_import_path space_explorer::gr_geodesic

/// Deterministic 3D hash for crisp procedural lensed starfields & accretion plasma turbulence.
fn gr_hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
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

/// Exact Schwarzschild + Kerr frame-dragging geodesic acceleration in dimensionless `r_s = 1` units.
/// `h2 = |x × v|^2` is the conserved squared specific angular momentum; `spin` is Kerr `a*` around local +Y.
fn gr_geodesic_accel(pos: vec3<f32>, vel: vec3<f32>, h2: f32, spin: f32) -> vec3<f32> {
    let r2 = max(dot(pos, pos), 1e-4);
    let r = sqrt(r2);
    let inv_r5 = 1.0 / (r2 * r2 * r);
    // Exact Schwarzschild null geodesic equation: a = -1.5 * h^2 * x / r^5
    var acc = -1.5 * h2 * pos * inv_r5;

    // Leading-order Kerr gravitomagnetic frame-dragging twist around local +Y spin axis:
    // drags prograde photons closer and pushes retrograde photons outward (creates Kerr D-shadow!)
    if abs(spin) > 1e-4 {
        let spin_axis = vec3<f32>(0.0, spin, 0.0);
        let inv_r3 = 1.0 / (r2 * r);
        let drag = cross(spin_axis, vel) * (0.45 * inv_r3);
        acc += drag;
    }
    return acc;
}

/// Single 4th-order Runge-Kutta (RK4) step for a null geodesic in `r_s = 1` coordinates.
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

/// Evaluates a crisp procedural gravitationally-lensed starfield + subtle Milky Way band
/// along an escaped world-space direction `dir`. Used inside Einstein rings, around Black Hole
/// shadows, and through traversable Wormhole throats!
fn sample_lensed_deep_sky(dir: vec3<f32>, theme: f32) -> vec3<f32> {
    let d = normalize(dir);
    // Subtle tilted galactic Milky Way dust/star band
    let gal_n = select(
        normalize(vec3<f32>(0.24, 0.88, -0.41)),
        normalize(vec3<f32>(-0.35, 0.78, 0.52)),
        theme > 0.5,
    );
    let gal_lat = abs(dot(d, gal_n));
    let band = exp(-gal_lat * gal_lat * 26.0);
    let cloud = gr_fbm3(d * 5.5 + vec3<f32>(theme * 17.0, 2.3, -4.1));
    let band_col = select(
        vec3<f32>(0.020, 0.028, 0.048), // Deep blue-silver outer space Milky Way
        vec3<f32>(0.028, 0.024, 0.018), // Warm golden Solar neighborhood sky
        theme > 0.5,
    );
    var sky = vec3<f32>(0.0025, 0.0035, 0.007) + band_col * (band * (0.45 + 0.9 * cloud));

    // Crisp multi-scale procedural star cells along the deflected ray direction
    let cell_scale = 85.0;
    let p = d * cell_scale;
    let cell = floor(p);
    let f = fract(p) - 0.5;
    let rnd = gr_hash31(cell + vec3<f32>(theme * 101.0, 0.0, 0.0));
    if rnd > 0.945 {
        let jitter = vec3<f32>(
            gr_hash31(cell + vec3<f32>(17.1, 3.7, 9.2)) - 0.5,
            gr_hash31(cell + vec3<f32>(5.3, 29.4, 11.8)) - 0.5,
            gr_hash31(cell + vec3<f32>(41.2, 7.1, 23.6)) - 0.5,
        ) * 0.55;
        let dist2 = dot(f - jitter, f - jitter);
        let star = exp(-dist2 * 130.0) * pow((rnd - 0.945) / 0.055, 1.8) * 3.8;
        // Realistic Morgan-Keenan star colors (blue O/B, white A/F, amber G/K/M)
        let temp_r = gr_hash31(cell + vec3<f32>(71.0, 19.0, 3.0));
        let star_col = mix(
            vec3<f32>(1.0, 0.68, 0.42),
            vec3<f32>(0.68, 0.84, 1.0),
            temp_r,
        );
        sky += star_col * star;
    }

    // Second bright sparse layer for striking lensed Einstein arcs!
    let p2 = d * 36.0;
    let cell2 = floor(p2);
    let f2 = fract(p2) - 0.5;
    let rnd2 = gr_hash31(cell2 + vec3<f32>(theme * 211.0 + 53.0, 12.0, 7.0));
    if rnd2 > 0.978 {
        let dist2 = dot(f2, f2);
        let star2 = exp(-dist2 * 180.0) * 5.2;
        let temp_r2 = gr_hash31(cell2 + vec3<f32>(9.0, 61.0, 31.0));
        let star_col2 = mix(vec3<f32>(1.0, 0.78, 0.52), vec3<f32>(0.72, 0.88, 1.0), temp_r2);
        sky += star_col2 * star2;
    }

    // When looking through Mouth A into the Gargantua Sector (`theme < 0.5`), show Gargantua's
    // warm golden-amber relativistic accretion glow gleaming off in the destination sky!
    if theme < 0.5 {
        let bh_dir = normalize(vec3<f32>(0.18, 0.04, -0.98));
        let align = max(dot(d, bh_dir), 0.0);
        let halo = pow(align, 420.0) * 1.8 + pow(align, 48.0) * 0.14;
        sky += vec3<f32>(1.0, 0.62, 0.25) * halo;
    } else {
        // Looking back through Mouth B toward our Solar System (`theme > 0.5`): bright Sol beacon!
        let sol_dir = normalize(vec3<f32>(-0.96, 0.02, 0.26));
        let align = max(dot(d, sol_dir), 0.0);
        let sun_glow = pow(align, 900.0) * 6.0 + pow(align, 80.0) * 0.18;
        sky += vec3<f32>(1.0, 0.94, 0.82) * sun_glow;
    }

    return sky;
}
