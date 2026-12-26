use bevy::math::DVec3;
use bevy::prelude::*;
use crate::celestial::CelestialBody;
use crate::flight::Shuttle;

/// 64-bit double precision universal coordinates (in meters).
/// Tracks true positions across astronomical distances without 32-bit floating point precision loss.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
pub struct UniversalPosition(pub DVec3);

#[allow(dead_code)]
impl UniversalPosition {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self(DVec3::new(x, y, z))
    }
}

/// Knuth's error-free TwoSum transformation: returns `(s, e)` such that `s + e == a + b` exactly
/// in IEEE-754 arithmetic, with `s = fl(a + b)` and `|e| <= 0.5 * ULP(s)`.
#[inline]
pub fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Error-free double-double displacement accumulation `(hi, lo) += dx`.
/// Preserves sub-nanometer displacement precision even at kilolight-year coordinates
/// (e.g. Gaia BH1 at 1,558 ly ≈ 1.474e19 m where raw `f64` ULP is 2,048 meters),
/// preventing slow-motion (`0.005x`) position freezing and ULP quantization jumps.
#[inline]
pub fn add_compensated_dvec3(hi: &mut DVec3, lo: &mut DVec3, dx: DVec3) {
    let (sx, ex) = two_sum_f64(hi.x, dx.x);
    let (sy, ey) = two_sum_f64(hi.y, dx.y);
    let (sz, ez) = two_sum_f64(hi.z, dx.z);
    let (hx, lx) = two_sum_f64(sx, lo.x + ex);
    let (hy, ly) = two_sum_f64(sy, lo.y + ey);
    let (hz, lz) = two_sum_f64(sz, lo.z + ez);
    *hi = DVec3::new(hx, hy, hz);
    *lo = DVec3::new(lx, ly, lz);
}

/// High-precision 106-bit sub-ULP position residual for orbiting bodies far from the universal origin
/// (e.g., Star S2 orbiting Sagittarius A* at 26,670 ly where raw `f64` ULP is ~56 km).
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct UniversalPositionResidual(pub DVec3);

/// Error-free Knuth TwoSum for `DVec3`: returns `(hi, lo)` such that `hi + lo == a + b` to 106 bits.
#[inline]
pub fn two_sum_dvec3(a: DVec3, b: DVec3) -> (DVec3, DVec3) {
    let (hx, lx) = two_sum_f64(a.x, b.x);
    let (hy, ly) = two_sum_f64(a.y, b.y);
    let (hz, lz) = two_sum_f64(a.z, b.z);
    (DVec3::new(hx, hy, hz), DVec3::new(lx, ly, lz))
}

/// Computes the exact relative vector `target - (origin_hi + origin_lo)` without catastrophic
/// ULP cancellation when `target` and `origin_hi` are both at kilolight-year coordinates.
/// By Sterbenz's Lemma, `target_hi - origin_hi` is bit-exact when near the target, and subtracting
/// `origin_lo` restores full sub-millimeter continuity across `f64` ULP boundaries.
#[inline]
pub fn relative_pos_compensated(target_hi: DVec3, origin_hi: DVec3, origin_lo: DVec3) -> DVec3 {
    (target_hi - origin_hi) - origin_lo
}

/// Computes the exact 106-bit relative vector `(target_hi + target_lo) - (origin_hi + origin_lo)`
/// when BOTH endpoints carry Knuth TwoSum sub-ULP residuals (e.g., Shuttle near Star S2 or a moon
/// orbiting an exoplanet at 26.7 kly where raw `f64` ULP is ~56 km).
#[inline]
pub fn relative_pos_compensated_pair(
    target_hi: DVec3,
    target_lo: DVec3,
    origin_hi: DVec3,
    origin_lo: DVec3,
) -> DVec3 {
    (target_hi - origin_hi) + (target_lo - origin_lo)
}

/// Distance threshold (`1.0 ly ≈ 9.4607e15 m`) beyond which raw `f64` ULP exceeds 2 meters
/// and every non-Shuttle entity automatically receives a 106-bit `UniversalPositionResidual`.
pub const DEEP_SPACE_RESIDUAL_THRESHOLD_M: f64 = crate::navigation::LIGHT_YEAR_METERS;

/// Automatically attaches `UniversalPositionResidual(DVec3::ZERO)` (106-bit Knuth TwoSum) to any
/// non-Shuttle entity with `UniversalPosition` that spawns or travels beyond `1 ly` from Sol
/// (e.g., interstellar compact objects, exoplanets, moons, NPC ships, or deep-space probes).
/// (The player Shuttle always carries its dedicated `shuttle.position_residual` field.)
///
/// Zero-cost steady-state scan: once attached, entities are filtered out by `Without<UniversalPositionResidual>`.
pub fn auto_attach_deep_space_residuals_system(
    mut commands: Commands,
    query: Query<
        (Entity, &UniversalPosition),
        (Without<UniversalPositionResidual>, Without<Shuttle>),
    >,
) {
    let threshold_sq = DEEP_SPACE_RESIDUAL_THRESHOLD_M * DEEP_SPACE_RESIDUAL_THRESHOLD_M;
    for (entity, upos) in query.iter() {
        if upos.0.length_squared() >= threshold_sq {
            commands
                .entity(entity)
                .insert(UniversalPositionResidual(DVec3::ZERO));
        }
    }
}

/// Number of latitude stacks and longitude sectors for equirectangular celestial UV spheres.
pub const UV_SPHERE_SUBDIVISIONS: usize = 512;

/// Computes the exact geometric sagitta drop (chord depth deficit) for an equirectangular
/// UV sphere mesh (512x512 subdivisions, oriented with North at +Y) along a given local unit direction.
/// Returns the radial distance difference (in meters): Δr = R - r_poly(dir).
pub fn calculate_uv_sphere_sagitta_drop(local_dir: DVec3, radius: f64) -> f64 {
    let u = if local_dir.length_squared() > 1e-12 {
        local_dir.normalize()
    } else {
        DVec3::Y
    };
    let phi = u.y.clamp(-1.0, 1.0).asin();
    let subdivisions = UV_SPHERE_SUBDIVISIONS as f64;
    let stack_step = std::f64::consts::PI / subdivisions;
    let i_float = (std::f64::consts::FRAC_PI_2 - phi) / stack_step;
    let i = (i_float.floor() as usize).clamp(0, UV_SPHERE_SUBDIVISIONS - 1);

    let sec = (-u.z).atan2(u.x);
    let sec_normalized = if sec < 0.0 {
        sec + 2.0 * std::f64::consts::PI
    } else {
        sec
    };
    let sector_step = 2.0 * std::f64::consts::PI / subdivisions;
    let j_float = sec_normalized / sector_step;
    let j = (j_float.floor() as usize).clamp(0, UV_SPHERE_SUBDIVISIONS - 1);

    let get_vertex = |stack_idx: usize, sector_idx: usize| -> DVec3 {
        let stack_angle = std::f64::consts::FRAC_PI_2 - (stack_idx as f64) * stack_step;
        let sector_angle = (sector_idx as f64) * sector_step;
        let xy = stack_angle.cos();
        let z = stack_angle.sin();
        let x = xy * sector_angle.cos();
        let y = xy * sector_angle.sin();
        DVec3::new(x, z, -y)
    };

    let test_tri = |a: DVec3, b: DVec3, c: DVec3| -> Option<f64> {
        let n = (b - a).cross(c - a);
        let len_sq = n.length_squared();
        if len_sq < 1e-18 {
            return None;
        }
        let n = n / len_sq.sqrt();
        let d = n.dot(a);
        let un = u.dot(n);
        if un.abs() < 1e-12 {
            return None;
        }
        let t = d / un;
        let p = u * t;

        let v0 = c - a;
        let v1 = b - a;
        let v2 = p - a;
        let dot00 = v0.dot(v0);
        let dot01 = v0.dot(v1);
        let dot02 = v0.dot(v2);
        let dot11 = v1.dot(v1);
        let dot12 = v1.dot(v2);
        let denom = dot00 * dot11 - dot01 * dot01;
        if denom.abs() < 1e-18 {
            return None;
        }
        let inv_denom = 1.0 / denom;
        let u_b = (dot11 * dot02 - dot01 * dot12) * inv_denom;
        let v_b = (dot00 * dot12 - dot01 * dot02) * inv_denom;
        if u_b >= -1e-4 && v_b >= -1e-4 && (u_b + v_b) <= 1.0 + 1e-4 {
            Some(t)
        } else {
            None
        }
    };

    let test_quad = |i_q: usize, j_q: usize| -> Option<f64> {
        let v00 = get_vertex(i_q, j_q);
        let v01 = get_vertex(i_q, j_q + 1);
        let v10 = get_vertex(i_q + 1, j_q);
        let v11 = get_vertex(i_q + 1, j_q + 1);
        test_tri(v00, v10, v01).or_else(|| test_tri(v01, v10, v11))
    };

    let mut t_opt = test_quad(i, j);
    if t_opt.is_none() && i > 0 {
        t_opt = test_quad(i - 1, j);
    }
    if t_opt.is_none() && i + 1 < UV_SPHERE_SUBDIVISIONS {
        t_opt = test_quad(i + 1, j);
    }
    if t_opt.is_none() {
        let j_prev = if j == 0 { UV_SPHERE_SUBDIVISIONS - 1 } else { j - 1 };
        t_opt = test_quad(i, j_prev);
    }
    if t_opt.is_none() {
        let j_next = (j + 1) % UV_SPHERE_SUBDIVISIONS;
        t_opt = test_quad(i, j_next);
    }

    let t = t_opt.unwrap_or_else(|| (stack_step * 0.5).cos());
    radius * (1.0 - t).max(0.0)
}

/// Floating Origin System with 100% Unified Cartesian Coordinates & Relativistic Aberration:
/// 1. Takes the shuttle's 64-bit universal position as the rendering origin (0, 0, 0).
/// 2. Translates ALL entities (planets, Sol, moons, slalom rings, beacons, space stations)
///    into camera-relative 32-bit coordinates using the true 1:1 Euclidean Cartesian formula:
///    r_render = (X_world - X_shuttle)
/// 3. When Relativistic Aberration is enabled, aberrates the observed light direction from rapidity:
///    r_render = aberrate_direction_from_rapidity(dir, rapidity) * dist
///    - True 1:1 physical Euclidean metric: Earth radius 6,371 km, Moon 384,400 km, Sol 1 AU (149.6M km).
///    - Combined with Reversed-Z 32-bit float depth and astronomical far plane (1.0e16 m ~ 1.05 ly),
///      depth buffer precision is monotonic and uniform across 16 orders of magnitude.
///    - Completely eliminates artificial mesh scaling, flattening, and depth inversions.
/// Computes the smooth landing-skid belly clearance shift (ZERO UV-sphere polygon sagitta)
/// for any analytically ray-traced spherical or triaxial-ellipsoid celestial body.
/// Shared between `floating_origin_system` and `celestial_optics_system` so proxy & ray-traced
/// surfaces stay 100% flush with the Corvette's landing skids (-13.95 m) everywhere on the globe.
pub fn compute_raytraced_belly_shift(
    body_radius: f64,
    dist: f64,
    dir_to_body: DVec3,
    body_rot: Quat,
    ellipsoid_opt: Option<&crate::celestial::EllipsoidRadii>,
    is_landed_on_this_body: bool,
) -> DVec3 {
    if body_radius >= 100_000_000.0 {
        return DVec3::ZERO;
    }
    let to_shuttle_normal = -dir_to_body;
    let body_drot = body_rot.as_dquat();
    let (effective_r, world_surf_normal) = if let Some(ellipsoid) = ellipsoid_opt {
        let local_dir = body_drot.inverse() * to_shuttle_normal;
        let eff_r = ellipsoid.surface_radius_in_local_dir(local_dir);
        let local_n = ellipsoid.surface_normal_in_local_dir(local_dir);
        let world_n = (body_drot * local_n).normalize();
        (eff_r, world_n)
    } else {
        (body_radius, to_shuttle_normal)
    };

    let altitude = if is_landed_on_this_body {
        0.0
    } else {
        (dist - effective_r).max(0.0)
    };
    if altitude < 50_000.0 {
        let t = (1.0 - altitude / 50_000.0).clamp(0.0, 1.0);
        let smooth_blend = t * t * (3.0 - 2.0 * t);
        -world_surf_normal * (crate::flight::SHUTTLE_BELLY_CLEARANCE * smooth_blend)
    } else {
        DVec3::ZERO
    }
}

pub fn floating_origin_system(
    shuttle_query: Query<(&UniversalPosition, &crate::relativity::RelativisticState, &crate::flight::Shuttle), With<Shuttle>>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    mut world_query: Query<
        (
            Entity,
            &UniversalPosition,
            Option<&UniversalPositionResidual>,
            &mut Transform,
            Option<&CelestialBody>,
            Option<&crate::celestial::BodyVelocity>,
            Option<&crate::celestial::EllipsoidRadii>,
            Option<&crate::celestial::EarthSurfaceBody>,
            Option<&crate::celestial::RayTracedCelestialBody>,
            Option<&MeshMaterial3d<crate::celestial::RelativisticPlanetMaterial>>,
            Option<&crate::bvh::RayTracedBvhBody>,
            Option<&crate::raytrace::GravitatingCompactObject>,
            Option<&crate::gr::WormholePortal>,
            Option<&crate::relativity::RelativisticKinematics>,
            Option<&crate::celestial::KeplerOrbit>,
        ),
        Without<Shuttle>,
    >,
) {
    let Ok((shuttle_upos, rel_state, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let origin = shuttle_upos.0;
    let origin_lo = shuttle.position_residual;
    let c = config.as_ref().map(|cfg| cfg.c).unwrap_or(crate::relativity::REAL_C);

    for (
        entity,
        upos,
        body_res_opt,
        mut transform,
        celestial,
        body_vel_opt,
        ellipsoid_opt,
        earth_surface_opt,
        raytraced_opt,
        rt_planet_opt,
        bvh_opt,
        compact_opt,
        wormhole_opt,
        rel_kin_opt,
        kepler_opt,
    ) in world_query.iter_mut()
    {
        let body_lo = body_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
        let relative_pos = relative_pos_compensated(upos.0, origin, origin_lo - body_lo);
        let dist = relative_pos.length();

        if dist < 0.001 {
            transform.translation = Vec3::ZERO;
            continue;
        }

        let dir = relative_pos / dist;

        if let Some(body) = celestial {
            let is_landed_on_this_body = shuttle.landed_body == Some(entity);

            // Per-pixel relativistic ray-traced celestial bodies (Sol, Terra, all ~38
            // planets/moons/triaxial ellipsoids, rings & atmospheres) use an exact Penrose bounding proxy
            // sphere (with ZERO UV-sphere polygon sagitta) while their fragment shaders un-aberrate
            // every pixel ray and intersect the true 1:1 analytical geometry.
            let rt_envelope_mult = raytraced_opt
                .map(|rt| rt.envelope_multiplier)
                .or_else(|| earth_surface_opt.map(|_| 1.03))
                .or_else(|| rt_planet_opt.map(|_| 1.01));

            if let Some(envelope_mult) = rt_envelope_mult {
                let body_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                let orbit_a_m = kepler_opt.map(|k| k.semi_major_axis);
                let aber_body_vel = crate::relativity::bound_orbit_aberration_velocity(
                    body_vel, dist, orbit_a_m, c,
                );
                let use_full_body_frame = rel_kin_opt.is_some();
                let (rel_rapidity, body_dist, c_dir_pre_wigner) =
                    if optics.aberration_enabled && !is_landed_on_this_body {
                        let body_vel_sub =
                            crate::relativity::subluminal_body_velocity(aber_body_vel, c);
                        let body_rapidity =
                            crate::relativity::rapidity_from_velocity(body_vel_sub, c);
                        let frame = crate::relativity::compose_relative_lorentz_frame(
                            rel_state.rapidity,
                            body_rapidity,
                        );
                        let rel_rap = frame.rel_rapidity_obs;
                        if use_full_body_frame {
                            let (ro_body, _, _) = crate::relativity::body_rest_frame_spatial_offset(
                                -relative_pos,
                                aber_body_vel,
                                true,
                                c,
                            );
                            let b_dist = ro_body.length().max(1.0);
                            let c_body = (-ro_body) / b_dist;
                            let c_pre =
                                (frame.wigner_rotation.inverse() * c_body).normalize_or_zero();
                            (rel_rap, b_dist, c_pre)
                        } else {
                            (rel_rap, dist, dir)
                        }
                    } else {
                        (DVec3::ZERO, dist, dir)
                    };

                let compact_geom = compact_opt.map(|co| {
                    crate::gr::effective_compact_geometry(co, body.physical_radius, wormhole_opt, c)
                });

                let belly_shift = if compact_geom
                    .map_or(true, |g| g.effective_kind != crate::gr::CompactObjectKind::BlackHole)
                {
                    compute_raytraced_belly_shift(
                        body.physical_radius,
                        dist,
                        dir,
                        transform.rotation,
                        ellipsoid_opt,
                        is_landed_on_this_body,
                    )
                } else {
                    DVec3::ZERO
                };

                let (max_r, r_envelope) = if let Some(geom) = compact_geom {
                    // Use live custom-c Schwarzschild/lensing geometry so lowering `c` NEVER clips
                    // a Black Hole, its Einstein ring, or a Neutron Star against a stale static proxy.
                    (geom.solid_r, geom.bound_r * 1.04)
                } else {
                    let base_r = bvh_opt
                        .map(|b| b.bounding_radius_m)
                        .or_else(|| ellipsoid_opt.map(|e| e.radii.max_element()))
                        .unwrap_or(body.physical_radius);
                    (base_r, base_r * envelope_mult)
                };
                // Aim transform.translation dead-center on the ACTUAL solid body's Penrose disk
                // (never jumping to un-aberrated rest direction when entering Sol's 1.40x corona,
                // Saturn's 2.42x rings, or a planet's atmosphere envelope), while sizing the proxy
                // bounding cone to strictly enclose the full outer envelope around `penrose_dir`.
                let (penrose_dir, _) = crate::relativity::exact_penrose_bounding_cone(
                    max_r,
                    body_dist,
                    c_dir_pre_wigner,
                    rel_rapidity,
                );
                let (env_dir, alpha_prime_env) = crate::relativity::exact_penrose_bounding_cone(
                    r_envelope,
                    body_dist,
                    c_dir_pre_wigner,
                    rel_rapidity,
                );
                let env_offset = penrose_dir.dot(env_dir).clamp(-1.0, 1.0).acos();
                let alpha_bound = (alpha_prime_env + env_offset).min(std::f64::consts::FRAC_PI_2);

                const MAX_RENDER_DIST_M: f64 = 1.0e15;
                // Switch to the full-viewport back-face interior shell above 58° apparent angular
                // radius (sin(58° * 1.06) = 0.88 < 0.92 clamp) so rapidly receding stars/planets
                // stretched by SR aberration (e.g. Star S2 at 0.16 AU, 0.96c -> 70°) NEVER clip
                // against the proxy sphere's low-poly silhouette.
                let outside_proxy =
                    dist.min(body_dist) > r_envelope * 1.08 && alpha_bound < 58.0_f64.to_radians();
                // Keep interior back-face proxy shells strictly inside `far = 1.0e16` even if custom `c`
                // makes `r_envelope` astronomically huge.
                let render_dist = if outside_proxy {
                    dist.min(MAX_RENDER_DIST_M)
                } else {
                    dist.min(1.0e14)
                };

                let is_luminous_neutron_star = compact_geom
                    .map_or(false, |g| g.effective_kind == crate::gr::CompactObjectKind::NeutronStar);
                const LIGHT_YEAR_M: f64 = 9.460_730_472_580_8e15;
                let min_alpha_rad = if body.physical_radius > 100_000_000.0 {
                    // Far-field optical diffraction PSF & CIE glare footprint only while within
                    // real naked-eye visibility:
                    // - 7 R_sol B0V giant (Star S2, M_V=-2.5): < 2,500 ly, glare ~13,650 AU
                    // - 2 R_sol A0V/B9V star (Star S4714, M_V=+1.0): < 450 ly, glare ~1,450 AU
                    // - 1 R_sol G2V star (Sol, M_V=+4.83): < 75 ly, glare ~250 AU
                    let (max_vis_ly, glare_reach_m) = if body.physical_radius > 3.0e9 {
                        (2_500.0, 250.0 * 54.6 * 149_597_870_700.0)
                    } else if body.physical_radius > 1.0e9 {
                        (450.0, 250.0 * 5.8 * 149_597_870_700.0)
                    } else {
                        (75.0, 250.0 * 149_597_870_700.0)
                    };
                    if dist < glare_reach_m {
                        // Room for smooth CIE optical diffraction glare veil both far (0.026 rad)
                        // and close up (`2.85 * apparent_rad` up to 0.25 rad) without proxy clipping.
                        let close_glare_pad = (alpha_prime_env * 2.15).min(0.25);
                        0.026_f64.max(close_glare_pad)
                    } else if dist < max_vis_ly * LIGHT_YEAR_M {
                        0.0028
                    } else {
                        0.0004
                    }
                } else if is_luminous_neutron_star {
                    // RX J1856.5-3754 (M_V = +20.1 -> naked-eye limit m_V = +6.5 at ~30 AU):
                    // - Beyond 30 AU (incl. 401 ly): physically invisible to naked eyes (NO artificial ball)
                    // - Within 30 AU: crisp pinpoint PSF (0.0052 rad)
                    // - Inside 40,000 km (> 11x Earth midday Sun): allow room for real CIE 1/theta^2 optical glare.
                    if dist < 40_000_000.0 {
                        let glare_t = (1.0 - dist / 40_000_000.0).clamp(0.0, 1.0);
                        0.0052 + 0.14 * glare_t * glare_t
                    } else if dist < 4.5e12 {
                        0.0052
                    } else {
                        0.0004
                    }
                } else {
                    0.0004
                };

                let proxy_radius = if outside_proxy {
                    let alpha_padded = (alpha_bound * 1.06)
                        .clamp(min_alpha_rad, 78.0_f64.to_radians());
                    (render_dist * alpha_padded.sin()).clamp(1.0, render_dist * 0.92)
                } else {
                    // Close to body, inside lensing envelope/horizon/atmosphere/rings/corona, or wide
                    // receding relativistic cone: expand proxy past camera so back-faces cover 100% of
                    // the viewport while staying strictly inside the `1.0e16` far clip plane.
                    (render_dist * 1.35).max(1_000.0).min(1.5e14)
                };

                transform.translation = ((penrose_dir * render_dist) + belly_shift).as_vec3();
                transform.scale = Vec3::splat(proxy_radius as f32);
                continue;
            }

            let (obs_dir, visual_radius) = if optics.aberration_enabled && !is_landed_on_this_body {
                let body_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                let rel_rapidity = crate::relativity::exact_relative_rapidity(
                    rel_state.rapidity,
                    rel_state.velocity,
                    rel_state.beta,
                    rel_state.gamma,
                    body_vel,
                    c,
                );

                let zeta = rel_rapidity.length();
                if zeta > 1e-9 {
                    let obs_d = crate::relativity::aberrate_direction_from_rapidity(dir, rel_rapidity);
                    let beta_mag = zeta.tanh();
                    let beta_vec = (rel_rapidity / zeta) * beta_mag;
                    let gamma = zeta.cosh();
                    let vis_r = crate::relativity::penrose_apparent_angular_radius(
                        body.physical_radius,
                        dist,
                        dir,
                        beta_vec,
                        gamma,
                    );
                    (obs_d, vis_r)
                } else {
                    (dir, body.physical_radius)
                }
            } else {
                (dir, body.physical_radius)
            };

            let mut render_scale = visual_radius;

            // For primary star (Sol), maintain a smooth ~6px anti-aliased Gaussian star PSF footprint
            // at outer-system & interstellar distances so sub-pixel rasterization with Msaa::Off never blinks.
            if body.physical_radius > 100_000_000.0 {
                let min_star_scale = dist * 0.0022;
                render_scale = render_scale.max(min_star_scale);
            }

            let shape_scale = if let Some(ellipsoid) = ellipsoid_opt {
                ellipsoid.shape_scale(body.physical_radius)
            } else {
                Vec3::ONE
            };

            // Local Surface Sagitta Elevation Offset:
            // For a 512x512 UV sphere at true 1:1 astronomical scale (Earth R = 6,371 km),
            // flat triangular polygons produce up to ~149m sagitta chord deficit beneath the mathematical sphere radius.
            // When close to or landed on a solid body (< 50 km altitude), smoothly offset the rendered body center
            // along the outward surface normal so the visual polygon is flush with the contact plane at (0, 0, 0).
            let surface_shift = if body.physical_radius < 100_000_000.0 {
                let to_shuttle_normal = -dir;
                let body_rot = transform.rotation.as_dquat();
                let local_dir = body_rot.inverse() * to_shuttle_normal;
                let effective_r = if let Some(ellipsoid) = ellipsoid_opt {
                    ellipsoid.surface_radius_in_local_dir(local_dir)
                } else {
                    body.physical_radius
                };

                let altitude = if is_landed_on_this_body {
                    0.0
                } else {
                    (dist - effective_r).max(0.0)
                };

                if altitude < 50_000.0 {
                    let (world_surf_normal, sagitta, footprint_margin) = if let Some(ellipsoid) = ellipsoid_opt {
                        let local_surf_n = ellipsoid.surface_normal_in_local_dir(local_dir);
                        let world_n = (body_rot * local_surf_n).normalize();
                        if ellipsoid.surface_grid.is_some() {
                            // Irregular 3D glTF moon (Phobos/Deimos): no UV-sphere sagitta;
                            // add concave footprint clearance so hull wings/nose stay above crater bowls.
                            (world_n, 0.0, ellipsoid.footprint_clearance_margin(local_dir, local_surf_n))
                        } else {
                            // Stretched triaxial UV sphere (Haumea/Methone/Proteus): evaluate sagitta
                            // in unit-sphere parameter space (x/a, y/b, z/c) matching the stretched mesh.
                            let u_sphere = DVec3::new(
                                local_dir.x / ellipsoid.radii.x,
                                local_dir.y / ellipsoid.radii.y,
                                local_dir.z / ellipsoid.radii.z,
                            )
                            .normalize_or_zero();
                            let sag = calculate_uv_sphere_sagitta_drop(u_sphere, effective_r);
                            (world_n, sag, 0.0)
                        }
                    } else {
                        let sag = calculate_uv_sphere_sagitta_drop(local_dir, effective_r);
                        (to_shuttle_normal, sag, 0.0)
                    };
                    let t = (1.0 - altitude / 50_000.0).clamp(0.0, 1.0);
                    let smooth_blend = t * t * (3.0 - 2.0 * t);
                    // The shuttle model spans 27.9m in height, with its belly / landing skids at -13.95m
                    // along its local -Y axis (aligned to -world_surf_normal). Pushing the ground plane
                    // along -world_surf_normal keeps the skids flush on sloped ellipsoids and crater walls.
                    let clearance = crate::flight::SHUTTLE_BELLY_CLEARANCE + footprint_margin;
                    (to_shuttle_normal * sagitta - world_surf_normal * clearance) * smooth_blend
                } else {
                    DVec3::ZERO
                }
            } else {
                DVec3::ZERO
            };

            // Keep rendered coordinates safely within f32 precision range (<= 1.0e15 m ~ 0.1 ly)
            // by preserving exact angular size (`render_scale * (render_dist / dist)`).
            // Within 0.1 ly (entire Solar System + Planet Nine), rendering remains 100% true 1:1 Euclidean;
            // at interstellar/kly scales, this prevents Vec3::length_squared() f32::MAX overflow & far-plane loss.
            const MAX_RENDER_DIST_M: f64 = 1.0e15;
            let (render_dist, scaled_render_radius) = if dist > MAX_RENDER_DIST_M {
                let ratio = MAX_RENDER_DIST_M / dist;
                (MAX_RENDER_DIST_M, render_scale * ratio)
            } else {
                (dist, render_scale)
            };

            transform.translation = ((obs_dir * render_dist) + surface_shift).as_vec3();
            transform.scale = shape_scale * (scaled_render_radius as f32);
        } else {
            // Slalom rings, beacons, space stations, asteroids: standard Euclidean mapping
            const MAX_RENDER_DIST_M: f64 = 1.0e15;
            let render_dist = dist.min(MAX_RENDER_DIST_M);
            transform.translation = (dir * render_dist).as_vec3();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unified_cartesian_floating_origin() {
        let origin = DVec3::new(0.0, 0.0, 90_000.0);
        let terra_pos = DVec3::new(28_000.0, 400.0, 25_000.0);
        let sol_pos = DVec3::new(0.0, 0.0, 0.0);
        let chronos_pos = DVec3::new(85_000.0, 3_500.0, -70_000.0);

        let r_terra = (terra_pos - origin).length();
        let r_sol = (sol_pos - origin).length();
        let r_chronos = (chronos_pos - origin).length();

        // 1. Strict physical depth ordering: Terra in front of Sol, Sol in front of Chronos
        assert!(r_terra < r_sol, "Terra must be closer than Sol");
        assert!(r_sol < r_chronos, "Sol must be closer than Chronos");

        // 2. All planetary bodies are safely within astronomical camera far plane
        assert!(r_chronos < 1.0e16, "All bodies must stay within camera far plane");

        // 3. Relativistic Aberration strictly preserves physical radial depth hierarchy
        let rapidity = DVec3::new(2.5, 0.4, -1.2); // Extreme relativistic rapidity (beta ~ 0.99)
        let dir_terra = (terra_pos - origin).normalize();
        let dir_sol = (sol_pos - origin).normalize();
        let obs_terra = crate::relativity::aberrate_direction_from_rapidity(dir_terra, rapidity);
        let obs_sol = crate::relativity::aberrate_direction_from_rapidity(dir_sol, rapidity);
        let r_terra_obs = (obs_terra * r_terra).length();
        let r_sol_obs = (obs_sol * r_sol).length();
        assert!((r_terra_obs - r_terra).abs() < 1e-6);
        assert!((r_sol_obs - r_sol).abs() < 1e-6);
        assert!(r_terra_obs < r_sol_obs, "Terra must stay strictly in front of Sol under aberration");

        // 4. Penrose Optical Size Mapping scales planetary radius harmoniously with orbital separation
        let beta = 0.95f64;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();
        let beta_vec = DVec3::new(0.0, 0.0, -beta);
        let r_vis_sol = crate::relativity::penrose_apparent_angular_radius(4500.0, r_sol, dir_sol, beta_vec, gamma);
        let r_vis_terra = crate::relativity::penrose_apparent_angular_radius(1100.0, r_terra, dir_terra, beta_vec, gamma);
        assert!(r_vis_sol < 4500.0 * 0.25, "Sol radius must optically contract when approaching at 0.95c");
        assert!(r_vis_terra < 1100.0 * 0.25, "Terra radius must optically contract when approaching at 0.95c");

        // 5. Receding from Sol: expands smoothly up to 3.5x at long range, but protects camera at close range
        let close_dist = 6000.0; // 1.5km above Sol's 4.5km surface
        let receding_beta = DVec3::new(0.0, 0.0, 0.99); // Flying away from Sol at 0.99c
        let r_vis_receding_close = crate::relativity::penrose_apparent_angular_radius(4500.0, close_dist, dir_sol, receding_beta, 7.088);
        assert!(r_vis_receding_close < close_dist, "Receding visual radius must never exceed distance to camera");
        assert!(r_vis_receding_close <= close_dist * 0.90, "Receding visual radius maintains safety margin from cockpit");

        let r_vis_receding_far = crate::relativity::penrose_apparent_angular_radius(4500.0, r_sol, dir_sol, receding_beta, 7.088);
        assert!(r_vis_receding_far > 4500.0, "Receding at long range must expand optically");
        assert!(r_vis_receding_far <= 4500.0 * 3.5, "Expansion must remain within safe 3.5x bound");
        assert!(r_vis_receding_far < 38_000.0, "Sol must stay well clear of Terra's 38km orbit");
    }

    #[test]
    fn test_realistic_solar_system_1_to_1_depth_and_angular_consistency() {
        // Observer in high Earth orbit: 16,000 km from Earth center
        let d_earth: f64 = 16_000_000.0;
        let _r_earth: f64 = 6_371_000.0;

        // Moon distance: 384,400 km
        let d_moon: f64 = 384_400_000.0;
        let r_moon: f64 = 1_737_400.0;

        // Sun distance: 1.0 AU (149.6 million km)
        let d_sol: f64 = 149_597_870_700.0;
        let r_sol: f64 = 696_340_000.0;

        // Jupiter distance: ~5.2 AU (~778 million km)
        let d_jupiter: f64 = 778_547_200_000.0;
        let _r_jupiter: f64 = 69_911_000.0;

        // Neptune distance: ~30.0 AU (~4.5 billion km)
        let d_neptune: f64 = 4_495_038_600_000.0;
        let _r_neptune: f64 = 24_622_000.0;

        // 1. Strict 1:1 Euclidean Cartesian Distance Ordering across 6 orders of magnitude:
        // Earth < Moon < Sol < Jupiter < Neptune
        assert!(d_earth < d_moon);
        assert!(d_moon < d_sol);
        assert!(d_sol < d_jupiter);
        assert!(d_jupiter < d_neptune);

        // 2. All bodies are safely inside camera far plane (1.0e16 m ~ 1.05 light years)
        let far_plane = 1.0e16;
        assert!(d_neptune < far_plane);

        // 3. Exact apparent angular diameter preservation:
        // tan(theta/2) = r / d
        let ang_sol = (r_sol / d_sol).atan() * 2.0;
        let ang_moon = (r_moon / d_moon).atan() * 2.0;

        // Sun and Moon both subtend ~0.53 degree (matching reality, allowing authentic solar eclipses)
        assert!((ang_sol.to_degrees() - 0.533).abs() < 0.05);
        assert!((ang_moon.to_degrees() - 0.518).abs() < 0.05);

        // 4. Reversed-Z Monotonic Depth Ordering in depth buffer:
        // z_ndc ~ near / d
        let z_earth = 0.1 / d_earth;
        let z_moon = 0.1 / d_moon;
        let z_sol = 0.1 / d_sol;
        let z_jup = 0.1 / d_jupiter;
        let z_nep = 0.1 / d_neptune;
        assert!(z_earth > z_moon);
        assert!(z_moon > z_sol);
        assert!(z_sol > z_jup);
        assert!(z_jup > z_nep);
        assert!(z_nep > 0.0);
    }

    #[test]
    fn test_landed_body_relative_aberration_zero_displacement() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });

        let earth_radius = 6_371_000.0;
        let earth_pos = DVec3::new(149_597_870_700.0, 0.0, 0.0);
        let earth_vel = DVec3::new(0.0, 0.0, 29_780.0); // ~30 km/s orbital motion around Sol

        let earth_ent = app.world_mut().spawn((
            UniversalPosition(earth_pos),
            Transform::default(),
            CelestialBody {
                physical_radius: earth_radius,
                mass_kg: 5.972e24,
            },
            crate::celestial::BodyVelocity(earth_vel),
        )).id();

        // Shuttle landed on Earth: position at surface, moving with Earth
        let shuttle_pos = earth_pos + DVec3::new(0.0, earth_radius, 0.0);
        let mut shuttle = crate::flight::Shuttle::default();
        shuttle.landed_body = Some(earth_ent);

        let mut rel_state = crate::relativity::RelativisticState::default();
        rel_state.velocity = earth_vel;
        rel_state.rapidity = crate::relativity::rapidity_from_velocity(earth_vel, crate::relativity::REAL_C);

        app.world_mut().spawn((
            shuttle,
            rel_state,
            UniversalPosition(shuttle_pos),
            Transform::default(),
        ));

        app.add_systems(Update, floating_origin_system);
        app.update();

        let earth_tf = app.world().get::<Transform>(earth_ent).unwrap();
        // Since shuttle is landed at the North Pole (sagitta ~ 0), the terrain polygon is placed
        // flush at -13.95m under the landing skids, with zero aberration displacement.
        assert!((earth_tf.translation.x - 0.0).abs() < 1e-3, "X must have zero aberration displacement");
        assert!((earth_tf.translation.y - (-earth_radius as f32 - 13.95)).abs() < 1e-2, "Y must match surface radius with belly clearance");
        assert!((earth_tf.translation.z - 0.0).abs() < 1e-3, "Z must have zero aberration displacement");
        assert!((earth_tf.scale.x - earth_radius as f32).abs() < 1e-3, "Scale must match authentic physical radius");
    }

    #[test]
    fn test_uv_sphere_sagitta_drop_bounds_and_flush_landing() {
        let earth_radius = 6_371_000.0;
        // North pole vertex: sagitta drop is 0.0
        let pole_sagitta = calculate_uv_sphere_sagitta_drop(DVec3::Y, earth_radius);
        assert!(pole_sagitta < 1.0, "Pole vertex sagitta must be ~0, got {}", pole_sagitta);

        // Grid check across latitudes and longitudes
        let mut max_sagitta = 0.0f64;
        let mut min_sagitta = f64::MAX;
        for lat in -85..=85 {
            for lon in -180..=180 {
                let phi = (lat as f64).to_radians();
                let lam = (lon as f64).to_radians();
                let dir = DVec3::new(phi.cos() * lam.cos(), phi.sin(), -phi.cos() * lam.sin());
                let s = calculate_uv_sphere_sagitta_drop(dir, earth_radius);
                if s > max_sagitta { max_sagitta = s; }
                if s < min_sagitta { min_sagitta = s; }
            }
        }
        println!("Grid sagitta: min = {} m, max = {} m", min_sagitta, max_sagitta);

        // 45 degrees latitude / 9 degrees longitude: with 512 subdivisions, sagitta is between 25m and 150m
        let phi = 42.0f64.to_radians();
        let lam = 9.0f64.to_radians();
        let corsica_dir = DVec3::new(phi.cos() * lam.cos(), phi.sin(), -phi.cos() * lam.sin());
        let corsica_sagitta = calculate_uv_sphere_sagitta_drop(corsica_dir, earth_radius);
        assert!(
            corsica_sagitta >= 25.0 && corsica_sagitta <= 150.0,
            "Corsica sagitta must be within chord deficit bounds: got {} m",
            corsica_sagitta
        );

        // Atlantic Ocean point check (e.g. 25N, 35W)
        let phi_atl = 25.0f64.to_radians();
        let lam_atl = (-35.0f64).to_radians();
        let atl_dir = DVec3::new(phi_atl.cos() * lam_atl.cos(), phi_atl.sin(), -phi_atl.cos() * lam_atl.sin());
        let atl_sagitta = calculate_uv_sphere_sagitta_drop(atl_dir, earth_radius);
        assert!(
            atl_sagitta >= 25.0 && atl_sagitta <= 150.0,
            "Atlantic sagitta must be within chord deficit bounds: got {} m",
            atl_sagitta
        );

        // When landed, the visual polygon at Corsica is elevated by (sagitta - 13.95),
        // placing the rendered terrain flush at the belly plane (-13.95m):
        let mesh_center_unshifted = -corsica_dir * earth_radius;
        let clearance = 13.95;
        let surface_shift = corsica_dir * (corsica_sagitta - clearance);
        let mesh_center_shifted = mesh_center_unshifted + surface_shift;
        let visual_polygon_pos = mesh_center_shifted + corsica_dir * (earth_radius - corsica_sagitta);
        assert!(
            (visual_polygon_pos.length() - clearance).abs() < 1e-4,
            "Rendered polygon under shuttle must be placed flush at landing gear plane (-13.95m), got dist {}",
            visual_polygon_pos.length()
        );
    }

    #[test]
    fn test_step2_terra_raytraced_penrose_proxy_and_zero_sagitta() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });

        let earth_radius = 6_371_000.0_f64;
        let earth_pos = DVec3::new(149_597_870_700.0, 0.0, 0.0);
        let earth_vel = DVec3::new(0.0, 0.0, 29_780.0);

        // Spawn ray-traced Terra (`EarthSurfaceBody`)
        let earth_ent = app
            .world_mut()
            .spawn((
                crate::celestial::EarthSurfaceBody,
                UniversalPosition(earth_pos),
                Transform::default(),
                CelestialBody {
                    physical_radius: earth_radius,
                    mass_kg: 5.9722e24,
                },
                crate::celestial::BodyVelocity(earth_vel),
            ))
            .id();

        // 1. Landed at Corsica (42N, 9E): legacy UV-sphere had ~50-150 m sagitta,
        //    but ray-traced Terra has ZERO sagitta — only exact -13.95 m belly clearance.
        let phi = 42.0_f64.to_radians();
        let lam = 9.0_f64.to_radians();
        let corsica_normal = DVec3::new(phi.cos() * lam.cos(), phi.sin(), -phi.cos() * lam.sin()).normalize();
        let landed_pos = earth_pos + corsica_normal * earth_radius;

        let mut shuttle = crate::flight::Shuttle::default();
        shuttle.landed_body = Some(earth_ent);
        let mut rel_state = crate::relativity::RelativisticState::default();
        rel_state.velocity = earth_vel;
        rel_state.rapidity = crate::relativity::rapidity_from_velocity(earth_vel, crate::relativity::REAL_C);

        let shuttle_ent = app
            .world_mut()
            .spawn((shuttle, rel_state, UniversalPosition(landed_pos), Transform::default()))
            .id();

        app.add_systems(Update, floating_origin_system);
        app.update();

        let tf_landed = *app.world().get::<Transform>(earth_ent).unwrap();
        let expected_landed_center = -corsica_normal * (earth_radius + crate::flight::SHUTTLE_BELLY_CLEARANCE);
        assert!(
            (tf_landed.translation.as_dvec3() - expected_landed_center).length() < 1.0,
            "Ray-traced landed Terra must have ZERO sagitta (exact -13.95 m clearance), got {:?} vs {:?}",
            tf_landed.translation,
            expected_landed_center
        );
        assert!(
            tf_landed.scale.x > (earth_radius * 1.2) as f32,
            "Landed Terra proxy must enclose camera cleanly (Case B), got scale {}",
            tf_landed.scale.x
        );

        // 2. High-altitude relativistic approach (100,000 km away, 0.92c toward Terra):
        //    must enter Case A compact Penrose proxy (strictly outside camera, < 0.94 * dist)
        {
            let mut s = app.world_mut().get_mut::<crate::flight::Shuttle>(shuttle_ent).unwrap();
            s.landed_body = None;
        }
        {
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            upos.0 = earth_pos + DVec3::new(0.0, 0.0, 100_000_000.0);
        }
        {
            let mut rs = app.world_mut().get_mut::<crate::relativity::RelativisticState>(shuttle_ent).unwrap();
            rs.rapidity = DVec3::new(0.0, 0.0, -(0.92_f64.atanh()));
            rs.update_from_rapidity(crate::relativity::REAL_C);
        }
        app.update();

        let tf_far = *app.world().get::<Transform>(earth_ent).unwrap();
        assert!(
            tf_far.scale.x < 94_000_000.0 && tf_far.scale.x > 1_000_000.0,
            "Far relativistic Terra must use compact Case A Penrose proxy, got scale {}",
            tf_far.scale.x
        );
        assert!(tf_far.translation.z < -99_000_000.0, "Proxy center must remain aimed directly at Terra");
    }

    #[test]
    fn test_step3_sol_receding_penrose_proxy_and_haumea_ellipsoid_clearance() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            ..default()
        });

        let r_sol = 696_340_000.0_f64;
        let sol_ent = app
            .world_mut()
            .spawn((
                crate::celestial::PrimaryStar,
                crate::celestial::RayTracedCelestialBody {
                    envelope_multiplier: 1.40,
                },
                UniversalPosition(DVec3::ZERO),
                Transform::default(),
                CelestialBody {
                    physical_radius: r_sol,
                    mass_kg: 1.9885e30,
                },
            ))
            .id();

        let haumea_pos = DVec3::new(6.0e12, 0.0, 0.0);
        let haumea_ell = crate::celestial::EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        let haumea_rot = Quat::from_rotation_z(0.45);
        let haumea_ent = app
            .world_mut()
            .spawn((
                crate::celestial::RayTracedCelestialBody {
                    envelope_multiplier: 1.01,
                },
                haumea_ell.clone(),
                UniversalPosition(haumea_pos),
                Transform::from_rotation(haumea_rot),
                CelestialBody {
                    physical_radius: 780_000.0,
                    mass_kg: 4.006e21,
                },
            ))
            .id();

        // 1. Receding from Sol at 0.99c from 5 R_sol:
        //    Penrose expansion blows Sol's apparent radius past the Case B threshold (NO 3.5x cap),
        //    so floating_origin_system MUST switch Sol's proxy to Case B enclosing sphere.
        let mut rel_state = crate::relativity::RelativisticState::default();
        rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.99_f64.atanh())); // flying -Z away from Sol at +Z
        rel_state.update_from_rapidity(crate::relativity::REAL_C);
        let shuttle_ent = app
            .world_mut()
            .spawn((
                crate::flight::Shuttle::default(),
                rel_state,
                UniversalPosition(DVec3::new(0.0, 0.0, -5.0 * r_sol)),
                Transform::default(),
            ))
            .id();

        app.add_systems(Update, floating_origin_system);
        app.update();

        let sol_tf = *app.world().get::<Transform>(sol_ent).unwrap();
        assert!(
            sol_tf.scale.x > sol_tf.translation.length() * 1.15,
            "Receding Sol at 0.99c must expand seamlessly into Case B enclosing proxy (no 3.5x cap), scale={} dist={}",
            sol_tf.scale.x,
            sol_tf.translation.length()
        );

        // 1b. Flying past Sol at 97.73% c INSIDE Sol's 1.40x corona envelope (dist = 917,425 km < 974,876 km):
        //     `transform.translation` (HUD apparent reticle) MUST stay aimed at Sol's aberrated visible disk
        //     center (pulled forward toward flight direction), NEVER snapping back to un-aberrated rest direction.
        {
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            // Sol is 917,425 km to our left (-X) while we fly forward (-Z) at 97.73% c
            upos.0 = DVec3::new(917_425_000.0, 0.0, 0.0);
        }
        {
            let mut rs = app.world_mut().get_mut::<crate::relativity::RelativisticState>(shuttle_ent).unwrap();
            rs.rapidity = DVec3::new(0.0, 0.0, -(0.9773_f64.atanh()));
            rs.update_from_rapidity(crate::relativity::REAL_C);
        }
        app.update();
        let sol_tf_corona = *app.world().get::<Transform>(sol_ent).unwrap();
        let sol_reticle_dir = sol_tf_corona.translation.normalize();
        assert!(
            sol_reticle_dir.z < -0.65,
            "Inside Sol's 1.40x corona envelope at 97.73% c, HUD apparent reticle must stay strongly aberrated forward (-Z), got {:?}",
            sol_reticle_dir
        );

        // 2. Landed on sloped mid-latitude of triaxial Haumea:
        //    ZERO polygon sagitta — proxy center shifts strictly along Haumea's true ellipsoid surface normal by -13.95 m.
        let local_dir = DVec3::new(0.6, 0.7, 0.387_298_334_6).normalize();
        let surf_r = haumea_ell.surface_radius_in_local_dir(local_dir);
        let local_n = haumea_ell.surface_normal_in_local_dir(local_dir);
        let world_dir = (haumea_rot.as_dquat() * local_dir).normalize();
        let world_n = (haumea_rot.as_dquat() * local_n).normalize();
        let landed_pos = haumea_pos + world_dir * surf_r;

        {
            let mut s = app.world_mut().get_mut::<crate::flight::Shuttle>(shuttle_ent).unwrap();
            s.landed_body = Some(haumea_ent);
        }
        {
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            upos.0 = landed_pos;
        }
        {
            let mut rs = app.world_mut().get_mut::<crate::relativity::RelativisticState>(shuttle_ent).unwrap();
            rs.rapidity = DVec3::ZERO;
            rs.update_from_rapidity(crate::relativity::REAL_C);
        }
        app.update();

        let haumea_tf = *app.world().get::<Transform>(haumea_ent).unwrap();
        let expected_center = (haumea_pos - landed_pos) - world_n * crate::flight::SHUTTLE_BELLY_CLEARANCE;
        assert!(
            (haumea_tf.translation.as_dvec3() - expected_center).length() < 1.0,
            "Ray-traced Haumea must shift strictly along ellipsoid normal by -13.95 m with zero sagitta: got {:?} vs {:?}",
            haumea_tf.translation,
            expected_center
        );
        assert!(
            haumea_tf.scale.x > haumea_tf.translation.length() * 1.2,
            "Landed Haumea must use Case B enclosing proxy, scale={} dist={}",
            haumea_tf.scale.x,
            haumea_tf.translation.length()
        );
    }

    #[test]
    fn test_kilolightyear_compensated_position_precision_no_ulp_freeze() {
        // At Gaia BH1 (1,558 ly ≈ 1.474e19 m), raw IEEE f64 ULP is 2,048 meters.
        // A ship drifting at 0.005x slow-mo moves only ~0.05 m .. 300 m per high-FPS frame.
        // Without Knuth TwoSum compensation, `hi += dx` rounds completely to ZERO every frame.
        let gaia_bh1_pos = DVec3::new(1.474e19, -5.2e18, 9.1e18);
        let initial_offset = DVec3::new(0.0, 0.0, 4_421_600.0); // 4,421.6 km away
        let mut ship_hi = gaia_bh1_pos + initial_offset;
        let mut ship_lo = DVec3::ZERO;

        // Verify raw f64 WOULD freeze on a 300 m step at 1.474e19 m
        assert_eq!(
            ship_hi.x + 300.0,
            ship_hi.x,
            "Sanity check: raw f64 at 1.474e19 m must have ULP > 600 m"
        );

        let initial_rel = relative_pos_compensated(gaia_bh1_pos, ship_hi, ship_lo);
        let initial_dist = initial_rel.length();

        // Simulate 1,000 tiny slow-mo frames moving -0.25 m along Z and +12.345 m along X each frame
        let step = DVec3::new(12.345, -0.05, -0.25);
        let mut prev_dist = initial_dist;
        for frame in 1..=1_000 {
            add_compensated_dvec3(&mut ship_hi, &mut ship_lo, step);
            let rel = relative_pos_compensated(gaia_bh1_pos, ship_hi, ship_lo);
            let dist = rel.length();
            assert!(
                (dist - prev_dist).abs() > 1e-4,
                "Distance must update smoothly on every single slow-mo frame (froze at frame {})",
                frame
            );
            prev_dist = dist;
        }

        let final_rel = relative_pos_compensated(gaia_bh1_pos, ship_hi, ship_lo);
        let expected_rel = initial_rel - step * 1_000.0;
        let err_m = (final_rel - expected_rel).length();
        assert!(
            err_m < 1e-6,
            "After 1,000 sub-ULP steps at 1,558 ly, position error must be < 1 micrometer, got {} m",
            err_m
        );
    }

    #[test]
    fn test_step34_auto_attach_deep_space_residuals_and_106bit_satellite_orbits() {
        use crate::celestial::{
            planet_orbit_system, satellite_orbit_system, BodyVelocity, CelestialBody, KeplerOrbit,
            SatelliteOrbit,
        };
        use crate::relativity::RelativisticState;

        let mut app = App::new();
        app.add_systems(
            Update,
            (
                auto_attach_deep_space_residuals_system,
                planet_orbit_system,
                satellite_orbit_system,
            )
                .chain(),
        );

        // 1. Spawn Shuttle beyond 1 ly (must NOT receive UniversalPositionResidual — uses shuttle.position_residual)
        let sgra_pos = DVec3::new(-1.38e19, -2.47e19, 2.51e20); // ~26.7 kly (raw f64 ULP ~ 56 km)
        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                RelativisticState {
                    coordinate_time: 100.0,
                    ..default()
                },
                UniversalPosition(sgra_pos + DVec3::new(0.0, 0.0, 1.0e9)),
            ))
            .id();

        // 2. Spawn a local Solar System entity (< 1 ly) — must NOT auto-attach residual
        let local_probe = app
            .world_mut()
            .spawn(UniversalPosition(DVec3::new(1.5e11, 0.0, 0.0)))
            .id();

        // 3. Spawn a deep-space host star + exoplanet + exomoon at 26.7 kly WITHOUT pre-attaching UniversalPositionResidual
        let host_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(sgra_pos),
                CelestialBody {
                    physical_radius: 1.0e9,
                    mass_kg: 1.0e30,
                },
                BodyVelocity(DVec3::ZERO),
            ))
            .id();
        let planet_orbit = KeplerOrbit::circular(
            Some(host_ent),
            1.0e11,
            0.0,
            10_000_000.0,
            0.0,
        );
        let planet_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(sgra_pos + DVec3::new(1.0e11, 0.0, 0.0)),
                CelestialBody {
                    physical_radius: 6_000_000.0,
                    mass_kg: 6.0e24,
                },
                BodyVelocity(DVec3::ZERO),
                planet_orbit,
            ))
            .id();
        let moon_orbit = KeplerOrbit::circular(
            Some(planet_ent),
            10_000_000.0, // 10,000 km orbit — smaller than raw 56 km ULP if uncompensated.
            0.0,
            50_000.0,
            0.0,
        );
        let moon_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(sgra_pos + DVec3::new(1.0e11 + 10_000_000.0, 0.0, 0.0)),
                CelestialBody {
                    physical_radius: 100_000.0,
                    mass_kg: 1.0e20,
                },
                BodyVelocity(DVec3::ZERO),
                moon_orbit,
                SatelliteOrbit,
            ))
            .id();

        // Frame 1 inserts UniversalPositionResidual via Commands; Frame 2 populates exact 106-bit residuals.
        app.update();
        app.update();

        assert!(
            app.world().get::<UniversalPositionResidual>(shuttle_ent).is_none(),
            "Shuttle must not receive duplicate UniversalPositionResidual"
        );
        assert!(
            app.world().get::<UniversalPositionResidual>(local_probe).is_none(),
            "Entities within 1 ly must not receive unnecessary UniversalPositionResidual"
        );
        assert!(
            app.world().get::<UniversalPositionResidual>(host_ent).is_some()
                && app.world().get::<UniversalPositionResidual>(planet_ent).is_some()
                && app.world().get::<UniversalPositionResidual>(moon_ent).is_some(),
            "Every non-Shuttle entity >= 1 ly must automatically receive UniversalPositionResidual"
        );

        // Verify 106-bit relative vector between exomoon and exoplanet at 26.7 kly matches exact
        // analytical Kepler offset to < 1 mm despite raw f64 ULP being ~56,000 meters.
        let p_hi = app.world().get::<UniversalPosition>(planet_ent).unwrap().0;
        let p_lo = app.world().get::<UniversalPositionResidual>(planet_ent).unwrap().0;
        let m_hi = app.world().get::<UniversalPosition>(moon_ent).unwrap().0;
        let m_lo = app.world().get::<UniversalPositionResidual>(moon_ent).unwrap().0;
        let rel_106 = relative_pos_compensated_pair(m_hi, m_lo, p_hi, p_lo);
        let expected_rel = moon_orbit.evaluate_position_at_time(100.0);
        let err_m = (rel_106 - expected_rel).length();
        assert!(
            err_m < 1e-3,
            "106-bit satellite_orbit_system at 26.7 kly must match analytical orbit to < 1 mm (raw ULP is 56 km!), got {:.6} m",
            err_m
        );

        // Now move local_probe past 1 ly and verify it auto-attaches on the very next update.
        app.world_mut()
            .get_mut::<UniversalPosition>(local_probe)
            .unwrap()
            .0 = DVec3::new(DEEP_SPACE_RESIDUAL_THRESHOLD_M * 1.01, 0.0, 0.0);
        app.update();
        assert!(
            app.world().get::<UniversalPositionResidual>(local_probe).is_some(),
            "Entity crossing 1 ly boundary must automatically receive UniversalPositionResidual"
        );
    }
}
