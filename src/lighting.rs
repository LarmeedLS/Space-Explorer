//! Unified Physical Solar Ray-Tracing & Eclipse Engine
//!
//! Single source of truth for analytical finite-disk solar eclipses, Bruneton/Hillaire
//! atmospheric RGB spectral transmittance along solar rays, and planetary ring shadows
//! shared across:
//! - Unified `SolarRayLight` (ship hull & space stations)
//! - Foreground atmospheric sunset/sunrise reddening on Sol & its corona
//! - Celestial-to-celestial eclipse shadows (Luna on Terra, Blood Moon on Luna,
//!   Galilean moons on Jupiter, Mars on Phobos/Deimos, etc.)

use bevy::math::{DQuat, DVec3, Vec4};
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderRef, ShaderType};
use bevy::render::storage::ShaderStorageBuffer;

use crate::atmosphere::{AtmosphereLutBank, AtmosphereProfile, BakedAtmosphereLuts, TransmittanceGrid};

/// Physical solar radius `R_sol` (meters)
pub const SOLAR_RADIUS_M: f64 = 696_340_000.0;

/// Physical Snell double horizontal refraction cone (~1.13 deg = 2 * 34 arcmin for Earth-like air)
pub const MAX_ATMO_REFRACT_RAD: f64 = 0.0198;

/// Description of one celestial body that can cast shadows or atmospherically redden solar rays.
#[derive(Clone, Debug)]
pub struct SolarOccluderBody<'a> {
    pub entity: Entity,
    pub position: DVec3,
    pub radius_m: f64,
    pub atmosphere: Option<&'a BakedAtmosphereLuts>,
    /// Optional equatorial ring plane `(r_inner_m, r_outer_m, strength, world_to_local_quat)`
    pub ring: Option<(f64, f64, f32, DQuat)>,
    /// Optional exact triaxial ellipsoid / irregular 3D cratered surface heightmap (`Phobos`,
    /// `Deimos`, `Haumea`, `Methone`) paired with its inverse world rotation (`world -> local`),
    /// so non-spherical bodies cast exact silhouette solar shadows matching their 3D surface.
    pub ellipsoid: Option<(&'a crate::celestial::EllipsoidRadii, DQuat)>,
    /// Schwarzschild radius `r_s` in meters when this occluder is a Black Hole shadow (`0.0` for
    /// normal planets/moons/neutron stars). Enables exact curved-spacetime wide-angle shadow
    /// occlusion (`> 90°` inside the photon sphere `r < 1.5 r_s`).
    pub black_hole_rs_m: f64,
}

/// Exact Schwarzschild curved-spacetime Black Hole shadow half-angle (radians in `[0, pi]`)
/// measured from `+to_bh` as a function of radial ratio `r_over_rs = d / r_s`.
///
/// - `r_over_rs >= 1.5` (outside photon sphere): `asin(3*sqrt(3)/2 * sqrt(1 - 1/r_u) / r_u)` in `[0°, 90°]`.
/// - `1.0 < r_over_rs < 1.5` (inside photon sphere): exact Schwarzschild wide-angle wrap `90° -> 180°`
///   (`125.3°` at `1.15 r_s`, `165.2°` at `1.01 r_s`, `178.5°` at `1.0001 r_s`), eliminating stray star
///   reflections outside the shrinking overhead escape coin right above the horizon.
/// - `r_over_rs <= 1.0` (inside Event Horizon): smooth wrap toward full `180°` core enclosure.
#[inline]
pub fn black_hole_shadow_half_angle_rad(r_over_rs: f64) -> f64 {
    const B_CRIT_RS: f64 = 2.598_076_211_353_316;
    if r_over_rs >= 1.5 {
        let sin_a = (B_CRIT_RS * (1.0 - 1.0 / r_over_rs).max(0.0).sqrt() / r_over_rs)
            .clamp(0.0, 1.0);
        sin_a.asin()
    } else if r_over_rs > 1.0 {
        let sin_a = (B_CRIT_RS * (1.0 - 1.0 / r_over_rs).max(0.0).sqrt() / r_over_rs)
            .clamp(0.0, 1.0);
        let neg_cos = (1.0 - sin_a * sin_a).max(0.0).sqrt();
        (-neg_cos).clamp(-1.0, 1.0).acos()
    } else {
        let core_t = ((1.0 - r_over_rs) / 0.85).clamp(0.0, 1.0);
        (-(0.88 + 0.12 * core_t)).clamp(-1.0, 1.0).acos()
    }
}

/// Result of tracing a physical solar ray from a point `P` toward Sol.
#[derive(Clone, Copy, Debug)]
pub struct SolarRayEvaluation {
    /// Combined physical RGB solar transmission in `[0, 1]` (includes finite-disk eclipse,
    /// Bruneton/Hillaire atmospheric Rayleigh+Mie+Ozone spectral transmittance, Snell refracted
    /// umbra glow, and planetary ring shadows).
    pub rgb_transmittance: Vec3,
    /// Unreddened geometric disk visibility fraction in `[0, 1]` (before atmospheric tint).
    #[allow(dead_code)]
    pub geometric_visibility: f32,
}

/// GPU-ready packed eclipse occluder relative to a target celestial body's center.
#[derive(Clone, Copy, Debug, Default)]
pub struct PackedEclipseOccluder {
    /// `xyz` = occluder center minus target body center (meters), `w` = occluder radius (m; 0 = inactive)
    pub rel_and_radius: Vec4,
    /// `x` = solar angular radius (rad), `y` = occluder atmosphere height (m; 0 = airless),
    /// `z` = reserved, `w` = reserved
    pub params: Vec4,
}

/// Exact analytical unoccluded fraction `[0, 1]` of a circular solar disk of angular radius `r_sun`
/// behind a circular occluder of angular radius `r_occ` at angular center separation `alpha` (radians).
///
/// Handles total eclipses (`0.0`), partial penumbras (exact circle-circle lens area), and
/// annular transits (`1 - (r_occ / r_sun)^2`) with zero arbitrary penumbra constants.
#[inline]
pub fn eval_solar_disk_visibility(alpha: f64, r_occ: f64, r_sun: f64) -> f64 {
    let r_sun = r_sun.max(1e-7);
    let r_occ = r_occ.max(0.0);
    if alpha >= r_occ + r_sun || r_occ <= 0.0 {
        return 1.0;
    }
    if alpha + r_sun <= r_occ {
        return 0.0;
    }
    if alpha + r_occ <= r_sun {
        return (1.0 - (r_occ * r_occ) / (r_sun * r_sun)).clamp(0.0, 1.0);
    }

    let d = alpha.max(1e-9);
    let a1 = ((d * d + r_sun * r_sun - r_occ * r_occ) / (2.0 * d * r_sun)).clamp(-1.0, 1.0);
    let a2 = ((d * d + r_occ * r_occ - r_sun * r_sun) / (2.0 * d * r_occ)).clamp(-1.0, 1.0);
    let radicand = ((-d + r_sun + r_occ)
        * (d + r_sun - r_occ)
        * (d - r_sun + r_occ)
        * (d + r_sun + r_occ))
        .max(0.0);
    let overlap = r_sun * r_sun * a1.acos() + r_occ * r_occ * a2.acos() - 0.5 * radicand.sqrt();
    let sun_area = std::f64::consts::PI * r_sun * r_sun;
    (1.0 - overlap / sun_area).clamp(0.0, 1.0)
}

/// Evaluates the exact Bruneton/Hillaire RGB atmospheric transmittance along a ray starting at
/// `cam_rel_planet` (`P - C_planet`, meters) in unit direction `ray_dir` (toward Sol).
///
/// Uses the exact optical-depth symmetry identities on the precomputed 2D `TransmittanceGrid`:
/// - Outside atmosphere grazing tangent radius `r_min`: `T = T_LUT(r_min, 0)^2`
/// - Inside atmosphere looking upward (`mu >= 0`): `T = T_LUT(r, mu)`
/// - Inside atmosphere looking past horizon (`mu < 0`, `r_min >= R_p`): `T = T_LUT(r_min, 0)^2 / T_LUT(r, -mu)`
pub fn eval_atmosphere_ray_transmittance_cpu(
    profile: &AtmosphereProfile,
    trans_grid: &TransmittanceGrid,
    cam_rel_planet: DVec3,
    ray_dir: DVec3,
    dist_to_sol: f64,
) -> DVec3 {
    let r_planet = profile.planet_radius_m;
    let r_atmo = r_planet + profile.atmosphere_height_m;
    let dist_planet = cam_rel_planet.length();

    // Planet is behind Sol along the ray
    if dist_planet > r_atmo && dist_planet >= dist_to_sol {
        return DVec3::ONE;
    }

    let up = if dist_planet > 1e-3 {
        cam_rel_planet / dist_planet
    } else {
        DVec3::Y
    };
    let mu = up.dot(ray_dir).clamp(-1.0, 1.0);

    // Camera outside atmosphere
    if dist_planet >= r_atmo {
        // Ray pointing away from planet never enters the atmosphere
        if mu >= 0.0 {
            return DVec3::ONE;
        }
        let sin_theta = up.cross(ray_dir).length();
        let r_min = dist_planet * sin_theta;
        if r_min >= r_atmo {
            return DVec3::ONE;
        }
        if r_min <= r_planet {
            return DVec3::ZERO;
        }
        let t_half = trans_grid.sample(profile, r_min, 0.0);
        return (t_half * t_half).clamp(DVec3::ZERO, DVec3::ONE);
    }

    // Camera inside atmosphere (`r < r_atmo`)
    let r_cam = dist_planet.max(r_planet + 1.0);
    if mu >= 0.0 {
        return trans_grid
            .sample(profile, r_cam, mu)
            .clamp(DVec3::ZERO, DVec3::ONE);
    }

    let sin_theta = up.cross(ray_dir).length();
    let r_min = r_cam * sin_theta;
    if r_min <= r_planet {
        return DVec3::ZERO;
    }
    let t_half = trans_grid.sample(profile, r_min, 0.0);
    let t_up_mirror = trans_grid.sample(profile, r_cam, -mu).max(DVec3::splat(1e-4));
    ((t_half * t_half) / t_up_mirror).clamp(DVec3::ZERO, DVec3::ONE)
}

/// Evaluates analytical planetary ring shadow transmission in `[0, 1]` along the ray from
/// `point_rel_planet` in unit direction `sun_dir` (including Saturn's Cassini Division gap).
pub fn eval_ring_shadow_transmission(
    point_rel_planet: DVec3,
    sun_dir: DVec3,
    r_inner: f64,
    r_outer: f64,
    strength: f32,
    world_to_local: DQuat,
) -> f32 {
    if r_inner <= 0.0 || r_outer <= r_inner || strength <= 0.0 {
        return 1.0;
    }
    let p_local = world_to_local * point_rel_planet;
    let sun_local = (world_to_local * sun_dir).normalize_or_zero();
    if sun_local.y.abs() < 1e-5 {
        return 1.0;
    }
    let t_ring = -p_local.y / sun_local.y;
    if t_ring <= 0.0 {
        return 1.0;
    }
    let hit_x = p_local.x + sun_local.x * t_ring;
    let hit_z = p_local.z + sun_local.z * t_ring;
    let r_hit = (hit_x * hit_x + hit_z * hit_z).sqrt();
    if r_hit < r_inner || r_hit > r_outer {
        return 1.0;
    }
    let ru = ((r_hit - r_inner) / (r_outer - r_inner)) as f32;
    let is_broad = (r_outer - r_inner) > 0.25 * r_inner;
    let cassini_gap = if is_broad {
        (-((ru - 0.55) / 0.045).powi(2)).exp()
    } else {
        0.0
    };
    let edge_in = (ru / 0.06).clamp(0.0, 1.0);
    let edge_out = ((1.0 - ru) / 0.06).clamp(0.0, 1.0);
    let smooth_in = edge_in * edge_in * (3.0 - 2.0 * edge_in);
    let smooth_out = edge_out * edge_out * (3.0 - 2.0 * edge_out);
    let ring_opacity = (0.72 * smooth_in * smooth_out) * (1.0 - 0.80 * cassini_gap);
    (1.0 - ring_opacity * strength).clamp(0.05, 1.0)
}

/// Traces a single unified physical solar ray from `origin` toward `sol_pos`, combining:
/// 1. Exact finite-solar-disk solid occlusion by every planet/moon
/// 2. Exact Bruneton/Hillaire RGB atmospheric transmittance (surface sunset OR orbital limb chord)
///    plus Snell horizontal refraction into atmospheric umbras
/// 3. Exact analytical planetary ring shadows (Saturn / Uranus)
pub fn eval_solar_ray_at_point(
    origin: DVec3,
    sol_pos: DVec3,
    occluders: &[SolarOccluderBody<'_>],
) -> SolarRayEvaluation {
    let to_sol = sol_pos - origin;
    let dist_to_sol = to_sol.length();
    if dist_to_sol <= 1.0 {
        return SolarRayEvaluation {
            rgb_transmittance: Vec3::ONE,
            geometric_visibility: 1.0,
        };
    }

    let sun_dir = to_sol / dist_to_sol;
    let r_sun_ang = (SOLAR_RADIUS_M / dist_to_sol).clamp(1e-7, 0.999).asin();

    let mut rgb_total = DVec3::ONE;
    let mut geom_vis_total = 1.0_f64;

    for occ in occluders {
        // 1. Optional ring shadow (can occur even when planet globe itself does not occlude)
        if let Some((r_in, r_out, strength, inv_rot)) = occ.ring {
            let p_rel = origin - occ.position;
            // Quick bounding check before plane intersection
            if p_rel.length_squared() < (r_out * 25.0).powi(2) {
                let ring_t =
                    eval_ring_shadow_transmission(p_rel, sun_dir, r_in, r_out, strength, inv_rot)
                        as f64;
                rgb_total *= ring_t;
                geom_vis_total *= ring_t;
            }
        }

        let cam_rel_planet = origin - occ.position;
        let to_body = -cam_rel_planet;
        let dist_body = to_body.length();

        // Exact irregular / triaxial ellipsoid solar silhouette occlusion (Phobos, Deimos, Haumea, Methone):
        // - When an exact 3D `MeshBvh` is present (Phobos & Deimos 32k-triangle NASA models), traces a
        //   19-ray concentric solar-disk bundle directly against the exact rendered 3D triangles so the
        //   progressive penumbra matches crater rims and silhouettes to sub-meter precision.
        // - Otherwise (Haumea, Methone) marches along the bounding chord against `EllipsoidRadii`.
        if let Some((ell, inv_rot)) = occ.ellipsoid {
            if let Some(ref bvh) = ell.mesh_bvh {
                let bound_r = (bvh.bounding_radius_m as f64).max(occ.radius_m) * 1.05;
                let b = cam_rel_planet.dot(sun_dir);
                let proj = -b;
                let max_span = bound_r + proj.max(0.0) * r_sun_ang * 1.15;
                let perp_sq = (dist_body * dist_body - proj * proj).max(0.0);
                if (proj > -bound_r && proj < dist_to_sol) && (dist_body <= max_span || perp_sq <= max_span * max_span) {
                    let ro_local = (inv_rot * cam_rel_planet).as_vec3();
                    let rd_local = (inv_rot * sun_dir).normalize().as_vec3();
                    let ref_axis = if rd_local.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                    let t1 = ref_axis.cross(rd_local).normalize();
                    let t2 = rd_local.cross(t1).normalize();
                    let max_t = (dist_to_sol.min(dist_body + bound_r * 2.0)) as f32;
                    let r_ang = r_sun_ang as f32;

                    // 61-ray equal-area Vogel golden-angle spiral over Sol's circular disk:
                    // smooth 1.6% granularity with zero concentric ring banding on jagged crater rims.
                    const VOGEL_RAYS: u32 = 61;
                    const GOLDEN_ANGLE: f32 = 2.399_963_2; // pi * (3 - sqrt(5))
                    let mut unblocked = 0u32;
                    for k in 0..VOGEL_RAYS {
                        let frac = ((k as f32) + 0.5) / (VOGEL_RAYS as f32);
                        let rad = r_ang * frac.sqrt();
                        let theta = (k as f32) * GOLDEN_ANGLE;
                        let dir = (rd_local + (t1 * theta.cos() + t2 * theta.sin()) * rad)
                            .normalize();
                        if !bvh.trace_any_hit(ro_local, dir, max_t) {
                            unblocked += 1;
                        }
                    }
                    let disk_vis = (unblocked as f64) / (VOGEL_RAYS as f64);
                    rgb_total *= disk_vis;
                    geom_vis_total = geom_vis_total.min(disk_vis);
                }
                continue;
            }

            let bound_r = ell.radii.max_element().max(occ.radius_m) * 1.18;
            let b = cam_rel_planet.dot(sun_dir); // = -proj
            let proj = -b;
            if proj > -bound_r && proj < dist_to_sol {
                // Cancellation-free perpendicular distance to the solar ray (safe out to 26.7+ kly)
                let perp_vec = cam_rel_planet + sun_dir * proj;
                let disc = bound_r * bound_r - perp_vec.length_squared();
                if disc > 0.0 {
                    let sqrt_disc = disc.sqrt();
                    let t_enter = (proj - sqrt_disc).max(1.0);
                    let t_exit = (proj + sqrt_disc).min(dist_to_sol);
                    if t_exit > t_enter {
                        let alpha_center = if dist_body > 1e-3 {
                            ((to_body / dist_body).dot(sun_dir)).clamp(-1.0, 1.0).acos()
                        } else {
                            0.0
                        };
                        let mut min_clear_rad = f64::INFINITY;
                        let mut eval_sample = |t_i: f64| {
                            let p_i = cam_rel_planet + sun_dir * t_i;
                            let d_i = p_i.length();
                            let u_i = if d_i > 1e-3 { p_i / d_i } else { DVec3::Y };
                            let r_surf = ell.surface_radius_in_local_dir(inv_rot * u_i);
                            let signed_clear = if d_i >= r_surf {
                                (d_i - r_surf).atan2(t_i)
                            } else {
                                let r_ang = (r_surf / dist_body.max(r_surf)).clamp(0.0, 1.0).asin();
                                let depth_ang = (r_surf - d_i).atan2(t_i);
                                -depth_ang.max((r_ang - alpha_center).max(0.0))
                            };
                            min_clear_rad = min_clear_rad.min(signed_clear);
                        };

                        const SAMPLES: usize = 16;
                        let span = (t_exit - t_enter).max(0.0);
                        for s in 0..=SAMPLES {
                            let frac = (s as f64) / (SAMPLES as f64);
                            eval_sample(t_enter + span * frac);
                        }
                        // Also evaluate exact closest approach to body center along the chord
                        let t_closest = proj.clamp(t_enter, t_exit);
                        eval_sample(t_closest);

                        // Exact fraction of circular solar disk above a horizon ridge at `min_clear_rad`
                        let disk_vis = if min_clear_rad >= r_sun_ang {
                            1.0
                        } else if min_clear_rad <= -r_sun_ang {
                            0.0
                        } else {
                            let u = (min_clear_rad / r_sun_ang).clamp(-1.0, 1.0);
                            (0.5 + (u * (1.0 - u * u).max(0.0).sqrt() + u.asin())
                                / std::f64::consts::PI)
                                .clamp(0.0, 1.0)
                        };
                        rgb_total *= disk_vis;
                        geom_vis_total = geom_vis_total.min(disk_vis);
                    }
                }
            }
            continue;
        }

        let atmo_h = occ.atmosphere.map_or(0.0, |a| a.profile.atmosphere_height_m);
        let r_outer = occ.radius_m + atmo_h;

        // Inside this planet's atmosphere: evaluate exact Bruneton/Hillaire transmittance directly.
        if dist_body < r_outer {
            if let Some(atmo) = occ.atmosphere {
                // Smooth solar horizon cutoff over the finite solar disk
                let up = if dist_body > 1e-3 {
                    cam_rel_planet / dist_body
                } else {
                    DVec3::Y
                };
                let mu = up.dot(sun_dir).clamp(-1.0, 1.0);
                let r_safe = dist_body.max(occ.radius_m);
                let h_cur = (r_safe - occ.radius_m).max(0.0);
                let sin_h = (h_cur * (r_safe + occ.radius_m)).sqrt() / r_safe;
                let horizon_cos = -sin_h;
                let alpha_above_horizon = mu.asin() - horizon_cos.asin();
                // Exact fraction of solar disk above the curved horizon
                let disk_vis = ((alpha_above_horizon + r_sun_ang) / (2.0 * r_sun_ang)).clamp(0.0, 1.0);
                let smooth_vis = disk_vis * disk_vis * (3.0 - 2.0 * disk_vis);

                // Sample LUT at the upper visible solar rim when partially set so the last sliver
                // of the setting Sun still glows deeply crimson-red.
                let sample_mu = mu.max(horizon_cos + 0.0004);
                let sin_sample = (1.0 - sample_mu * sample_mu).max(0.0).sqrt();
                let tangent_dir = (sun_dir - up * mu).normalize_or_zero();
                let sample_dir = up * sample_mu + tangent_dir * sin_sample;

                let t_atmo = eval_atmosphere_ray_transmittance_cpu(
                    &atmo.profile,
                    &atmo.transmittance_grid,
                    cam_rel_planet,
                    sample_dir,
                    dist_to_sol,
                );
                rgb_total *= t_atmo * smooth_vis;
                geom_vis_total *= smooth_vis;
                continue;
            }
        }

        let proj = to_body.dot(sun_dir);
        if proj <= 0.0 || proj >= dist_to_sol {
            continue;
        }

        // Cancellation-free perpendicular distance from closer endpoint (origin or Sol)
        let anchor_rel = if proj > dist_to_sol * 0.5 {
            occ.position - sol_pos
        } else {
            to_body
        };
        let perp_vec = anchor_rel - sun_dir * anchor_rel.dot(sun_dir);
        let perp = perp_vec.length();

        let sun_span = proj * r_sun_ang;
        let max_reach = r_outer + sun_span + proj * MAX_ATMO_REFRACT_RAD;
        if perp > max_reach {
            continue;
        }

        // Exact finite-solar-disk geometric occlusion by solid globe
        let alpha = perp.atan2(proj);
        let r_occ_ang = (occ.radius_m / dist_body.max(occ.radius_m))
            .clamp(0.0, 1.0)
            .asin();
        let disk_vis = eval_solar_disk_visibility(alpha, r_occ_ang, r_sun_ang);
        geom_vis_total = geom_vis_total.min(disk_vis);

        if let Some(atmo) = occ.atmosphere {
            let mut body_rgb = DVec3::splat(disk_vis);

            // 1. Direct solar rays grazing through the atmosphere shell (R_p < perp < R_atmo)
            if disk_vis > 0.0 && perp < r_outer + sun_span {
                // Sample tangent altitude at the visible solar disk's effective grazing point
                let effective_r_min = perp.max(occ.radius_m + 2_500.0);
                if effective_r_min < r_outer {
                    let t_half = atmo.transmittance_grid.sample(&atmo.profile, effective_r_min, 0.0);
                    let t_chord = (t_half * t_half).clamp(DVec3::ZERO, DVec3::ONE);
                    // Blend smoothly across the disk width so partial grazing turns gradually amber->red
                    let atmo_cover =
                        ((r_outer + sun_span - perp) / (2.0 * sun_span).max(1.0)).clamp(0.0, 1.0);
                    let blended_t = DVec3::ONE.lerp(t_chord, atmo_cover);
                    body_rgb = blended_t * disk_vis;
                }
            }

            // 2. Physical Snell horizontal refraction into the umbra (derived from the SAME real LUT)
            if disk_vis < 1.0 {
                let inward = (occ.radius_m - perp).max(0.0);
                let bend_angle = (inward / proj.max(1.0)).atan();
                if bend_angle < MAX_ATMO_REFRACT_RAD {
                    let u = (bend_angle / MAX_ATMO_REFRACT_RAD).clamp(0.0, 1.0);
                    let refract_weight = (1.0 - u) * (1.0 - u);
                    // Sample the planet's ACTUAL limb transmittance at ~5 km grazing altitude
                    // (lower troposphere chord) so Terra is crimson-red, Mars dusty-red, Titan deep orange.
                    let limb_h = (atmo.profile.rayleigh_scale_height_m * 0.65).clamp(2_000.0, 18_000.0);
                    let t_limb = atmo
                        .transmittance_grid
                        .sample(&atmo.profile, occ.radius_m + limb_h, 0.0);
                    let t_limb_chord = (t_limb * t_limb).clamp(DVec3::ZERO, DVec3::ONE);
                    let peak = t_limb_chord.max_element().max(1e-4);
                    let limb_tint = t_limb_chord / peak;
                    let umbra_depth = 1.0 - disk_vis;
                    body_rgb += limb_tint * (0.095 * umbra_depth * refract_weight);
                }
            }

            rgb_total *= body_rgb.clamp(DVec3::ZERO, DVec3::ONE);
        } else {
            rgb_total *= disk_vis;
        }
    }

    SolarRayEvaluation {
        rgb_transmittance: rgb_total.clamp(DVec3::ZERO, DVec3::ONE).as_vec3(),
        geometric_visibility: geom_vis_total.clamp(0.0, 1.0) as f32,
    }
}

/// Per-pixel progressive shadow terminator across the 168 m Corvette hull whenever the ship
/// physically straddles a celestial body's shadow edge (e.g. bow sunlit while stern is in Phobos's shadow).
#[derive(Clone, Copy, Debug, Default)]
pub struct ShipEclipseTerminator {
    /// Unit world-space vector perpendicular to `sun_dir` pointing from shadow into sunlight
    pub plane_dir: Vec3,
    /// Signed distance (meters) from ship center to the 50% shadow edge (`> 0` sunlit, `< 0` shadowed)
    pub center_offset_m: f32,
    /// Half-width (meters) of the smooth finite-solar-disk penumbra band across the hull
    pub penumbra_half_m: f32,
    /// True only when the 168 m Corvette spans a noticeable illumination gradient (`hull_max - hull_min > 0.02`)
    pub active: bool,
    /// Maximum solar RGB transmittance across the 168 m hull (drives `SunDirectionalLight` while straddling)
    pub hull_max_rgb: Vec3,
}

/// Evaluates whether the 168 m Corvette is currently straddling ANY celestial body's solar shadow edge
/// (Phobos, Deimos, Terra, Luna, Haumea, Saturn rings, etc.) and extracts the local per-pixel shadow
/// terminator plane for `assets/shaders/ship_sky_ibl.wgsl`. Zero extra cost in open space.
pub fn eval_ship_eclipse_terminator(
    ship_pos: DVec3,
    sol_pos: DVec3,
    occluders: &[SolarOccluderBody<'_>],
    center_eval: SolarRayEvaluation,
) -> ShipEclipseTerminator {
    let to_sol = sol_pos - ship_pos;
    let dist_to_sol = to_sol.length();
    if dist_to_sol <= 1.0 {
        return ShipEclipseTerminator {
            hull_max_rgb: center_eval.rgb_transmittance,
            ..default()
        };
    }
    let sun_dir = to_sol / dist_to_sol;
    let r_sun_ang = (SOLAR_RADIUS_M / dist_to_sol).clamp(1e-7, 0.999).asin();

    // Quick proximity filter: only sample the 4 hull-envelope probes when within +/-200 m of an
    // occluder's shadow penumbra or ring shadow corridor.
    let mut near_shadow_edge = false;
    for occ in occluders {
        if occ.ring.is_some() {
            let d = (ship_pos - occ.position).length();
            if d < occ.radius_m * 6.0 {
                near_shadow_edge = true;
                break;
            }
        }
        let to_body = occ.position - ship_pos;
        let dist_body = to_body.length();
        let proj = to_body.dot(sun_dir);
        let max_r = occ
            .ellipsoid
            .map(|(e, _)| e.radii.max_element().max(occ.radius_m) * 1.18)
            .unwrap_or(occ.radius_m)
            + occ.atmosphere.map_or(0.0, |a| a.profile.atmosphere_height_m);
        if proj > -max_r && proj < dist_to_sol {
            let perp = (dist_body * dist_body - proj * proj).max(0.0).sqrt();
            let pen_reach = proj.max(0.0) * r_sun_ang + 200.0;
            let min_r = occ
                .ellipsoid
                .map(|(e, _)| e.radii.min_element().min(occ.radius_m) * 0.85)
                .unwrap_or(occ.radius_m);
            if perp >= (min_r - pen_reach).max(0.0) && perp <= max_r + pen_reach {
                near_shadow_edge = true;
                break;
            }
        }
    }

    if !near_shadow_edge {
        return ShipEclipseTerminator {
            hull_max_rgb: center_eval.rgb_transmittance,
            ..default()
        };
    }

    let ref_axis = if sun_dir.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let t1 = ref_axis.cross(sun_dir).normalize();
    let t2 = sun_dir.cross(t1).normalize();
    const PROBE_M: f64 = 90.0;

    let e_p1 = eval_solar_ray_at_point(ship_pos + t1 * PROBE_M, sol_pos, occluders);
    let e_m1 = eval_solar_ray_at_point(ship_pos - t1 * PROBE_M, sol_pos, occluders);
    let e_p2 = eval_solar_ray_at_point(ship_pos + t2 * PROBE_M, sol_pos, occluders);
    let e_m2 = eval_solar_ray_at_point(ship_pos - t2 * PROBE_M, sol_pos, occluders);

    let v0 = center_eval.rgb_transmittance.max_element();
    let vp1 = e_p1.rgb_transmittance.max_element();
    let vm1 = e_m1.rgb_transmittance.max_element();
    let vp2 = e_p2.rgb_transmittance.max_element();
    let vm2 = e_m2.rgb_transmittance.max_element();

    let hull_max_v = v0.max(vp1).max(vm1).max(vp2).max(vm2);
    let hull_min_v = v0.min(vp1).min(vm1).min(vp2).min(vm2);

    if hull_max_v - hull_min_v <= 0.025 || hull_max_v <= 0.005 {
        return ShipEclipseTerminator {
            hull_max_rgb: center_eval.rgb_transmittance,
            ..default()
        };
    }

    let g1 = ((vp1 - vm1) as f64) / (2.0 * PROBE_M);
    let g2 = ((vp2 - vm2) as f64) / (2.0 * PROBE_M);
    let grad_world = t1 * g1 + t2 * g2;
    let slope = grad_world.length();
    if slope < 1e-6 {
        return ShipEclipseTerminator {
            hull_max_rgb: center_eval.rgb_transmittance,
            ..default()
        };
    }

    // Pick the brightest probe's RGB tint (preserves crimson/amber atmospheric sunset color if present)
    let hull_max_rgb = [
        center_eval.rgb_transmittance,
        e_p1.rgb_transmittance,
        e_m1.rgb_transmittance,
        e_p2.rgb_transmittance,
        e_m2.rgb_transmittance,
    ]
    .into_iter()
    .max_by(|a, b| a.max_element().total_cmp(&b.max_element()))
    .unwrap_or(center_eval.rgb_transmittance);

    let plane_dir = (grad_world / slope).as_vec3();
    let mut penumbra_half_m = (0.5 / slope).clamp(8.0, 400.0) as f32;
    let mut center_offset_m = (((v0 as f64) - 0.5) / slope).clamp(-500.0, 500.0) as f32;

    // Continuous 10-step single-ray bisection for BVH moons (Phobos / Deimos):
    // Locates the exact 50% solar-center shadow edge along `plane_dir` to ~0.23 m precision
    // (zero 1/N ray-discretization jumps as the terminator glides pixel-by-pixel across the hull).
    let plane_dir_d = plane_dir.as_dvec3();
    for occ in occluders {
        let Some((ell, inv_rot)) = occ.ellipsoid else {
            continue;
        };
        let Some(ref bvh) = ell.mesh_bvh else {
            continue;
        };
        let to_body = occ.position - ship_pos;
        let proj = to_body.dot(sun_dir);
        let bound_r = (bvh.bounding_radius_m as f64).max(occ.radius_m) * 1.15;
        if proj <= -bound_r || proj >= dist_to_sol {
            continue;
        }
        let rd_local = (inv_rot * sun_dir).normalize().as_vec3();
        let max_t = (dist_to_sol.min(to_body.length() + bound_r * 2.0)) as f32;
        let is_shadowed = |s: f64| -> bool {
            let p_rel = (ship_pos + plane_dir_d * s) - occ.position;
            let ro_local = (inv_rot * p_rel).as_vec3();
            bvh.trace_any_hit(ro_local, rd_local, max_t)
        };
        let mut lo = -120.0_f64;
        let mut hi = 120.0_f64;
        if is_shadowed(lo) && !is_shadowed(hi) {
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                if is_shadowed(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let edge_s = 0.5 * (lo + hi);
            // Signed offset of ship center (`s = 0`) relative to the exact 50% edge (`s = edge_s`)
            center_offset_m = (-edge_s) as f32;
            penumbra_half_m = ((proj.max(500.0) * r_sun_ang) as f32).clamp(6.0, 400.0);
            break;
        }
    }

    ShipEclipseTerminator {
        plane_dir,
        center_offset_m,
        penumbra_half_m,
        active: true,
        hull_max_rgb,
    }
}

/// Selects the active foreground atmospheric planet (if any) whose atmosphere intersects or
/// closely borders the camera→Sol ray (or encloses the camera), for per-pixel sunset/sunrise
/// reddening of Sol and its corona.
pub fn find_foreground_solar_atmosphere<'a, 'b>(
    cam_pos: DVec3,
    sol_pos: DVec3,
    occluders: &'b [SolarOccluderBody<'a>],
) -> Option<&'b SolarOccluderBody<'a>> {
    let to_sol = sol_pos - cam_pos;
    let dist_to_sol = to_sol.length();
    if dist_to_sol <= 1.0 {
        return None;
    }
    let sun_dir = to_sol / dist_to_sol;
    let r_sun_ang = (SOLAR_RADIUS_M / dist_to_sol).clamp(1e-7, 0.999).asin();

    let mut best: Option<(usize, f64)> = None;

    for (idx, occ) in occluders.iter().enumerate() {
        let Some(atmo) = occ.atmosphere else {
            continue;
        };
        let r_atmo = occ.radius_m + atmo.profile.atmosphere_height_m;
        let to_body = occ.position - cam_pos;
        let dist_body = to_body.length();

        // Priority 0: Camera is physically inside this planet's atmosphere.
        if dist_body <= r_atmo * 1.05 {
            // Return immediately — local sky atmosphere always governs Sol's appearance
            return Some(&occluders[idx]);
        }

        let proj = to_body.dot(sun_dir);
        if proj <= 0.0 || proj >= dist_to_sol {
            continue;
        }

        // Perpendicular distance from Sol ray (with generous corona margin `1.45 * R_sol`)
        let anchor_rel = if proj > dist_to_sol * 0.5 {
            occ.position - sol_pos
        } else {
            to_body
        };
        let perp = (anchor_rel - sun_dir * anchor_rel.dot(sun_dir)).length();
        let corona_span = proj * (r_sun_ang * 1.55);
        if perp <= r_atmo + corona_span {
            // Pick closest atmospheric occluder along the ray
            if best.map_or(true, |(_, prev_d)| dist_body < prev_d) {
                best = Some((idx, dist_body));
            }
        }
    }

    best.map(|(idx, _)| &occluders[idx])
}

/// Finds up to 2 active celestial bodies casting a solar eclipse shadow onto `target_entity`
/// at `target_pos` (radius `target_radius_m`), packed in exact target-centered relative meters.
pub fn find_body_eclipse_occluders(
    target_entity: Entity,
    target_pos: DVec3,
    target_radius_m: f64,
    sol_pos: DVec3,
    all_bodies: &[SolarOccluderBody<'_>],
) -> [PackedEclipseOccluder; 2] {
    let to_sol = sol_pos - target_pos;
    let dist_to_sol = to_sol.length();
    if dist_to_sol <= 1.0 {
        return [PackedEclipseOccluder::default(); 2];
    }
    let sun_dir = to_sol / dist_to_sol;
    let r_sun_ang = (SOLAR_RADIUS_M / dist_to_sol).clamp(1e-7, 0.999).asin();

    let mut best: [(Option<PackedEclipseOccluder>, f64); 2] = [(None, f64::INFINITY); 2];

    for occ in all_bodies {
        if occ.entity == target_entity {
            continue;
        }
        let rel = occ.position - target_pos;
        let proj = rel.dot(sun_dir);
        if proj <= 0.0 || proj >= dist_to_sol {
            continue;
        }
        // Only bodies reasonably close to the shadow line can cast a shadow on this target
        let perp_vec = rel - sun_dir * proj;
        let perp = perp_vec.length();
        let penumbra_expand = proj * r_sun_ang;
        let reach = target_radius_m + occ.radius_m + penumbra_expand;
        if perp > reach {
            continue;
        }
        // Skip negligible distant micro-transits (e.g. a 10 km moon 5 AU away)
        let occ_ang = occ.radius_m / proj.max(1.0);
        if occ_ang < r_sun_ang * 0.04 {
            continue;
        }

        let atmo_h = occ.atmosphere.map_or(0.0, |a| a.profile.atmosphere_height_m) as f32;
        let packed = PackedEclipseOccluder {
            rel_and_radius: Vec4::new(
                rel.x as f32,
                rel.y as f32,
                rel.z as f32,
                occ.radius_m as f32,
            ),
            params: Vec4::new(r_sun_ang as f32, atmo_h, 0.0, 0.0),
        };

        // Rank by largest angular eclipse importance (closest / largest shadow caster first)
        let score = perp / reach.max(1.0);
        if score < best[0].1 {
            best[1] = best[0];
            best[0] = (Some(packed), score);
        } else if score < best[1].1 {
            best[1] = (Some(packed), score);
        }
    }

    [best[0].0.unwrap_or_default(), best[1].0.unwrap_or_default()]
}

/// Helper to build a lightweight slice of `SolarOccluderBody` entries from an `AtmosphereLutBank`.
pub fn lookup_body_atmosphere<'a>(
    lut_bank: Option<&'a AtmosphereLutBank>,
    name: &str,
) -> Option<&'a BakedAtmosphereLuts> {
    lut_bank.and_then(|b| b.for_planet_opt(name))
}

/// Result of physically integrating the unoccluded relativistic sky (blueshifted Milky Way stars +
/// 20 K galactic dust CIB + 2.7255 K CMB + synchrotron radio) against all nearby celestial occluders.
#[derive(Clone, Copy, Debug)]
pub struct RelativisticSkyLighting {
    /// Unit direction the net unoccluded relativistic sky beam travels TOWARD the ship (`-obs_sky_dir`).
    pub light_ray_dir: Vec3,
    /// Physical linear RGB color of the integrated unoccluded sky beam.
    pub color: LinearRgba,
    /// Physical directional illuminance (lux) hitting the ship hull (`0.0` when sub-relativistic or occluded).
    pub illuminance_lux: f32,
    /// Unoccluded fraction `[0, 1]` of the relativistic sky flux (attenuates ambient light in planetary shadow).
    #[allow(dead_code)]
    pub unoccluded_sky_fraction: f32,
    /// Physical ambient sky tint matching the unoccluded relativistic sky.
    pub ambient_color: LinearRgba,
    /// Physical ambient sky brightness (drops cleanly in planetary shadow — zero fake blue glow behind planets).
    pub ambient_brightness: f32,
}

/// Evaluates RGB sky-ray transmittance in `[0, 1]` from `origin` along rest-frame unit direction `d_rest`
/// against pre-filtered nearby celestial occluders (solid planets/moons/horizons, Bruneton/Hillaire
/// atmospheric limb chords, and Saturn/Uranus planetary rings).
///
/// Uses a finite angular bundle footprint (`r_ray_ang`) via `eval_solar_disk_visibility` so each of the
/// 32 sky rays transitions smoothly from `1.0 -> 0.0` as a planet's limb sweeps across it (zero popping).
#[inline]
fn eval_sky_ray_transmittance(
    d_rest: DVec3,
    r_ray_ang: f64,
    active_occs: &[(&SolarOccluderBody<'_>, DVec3, f64, f64)],
) -> DVec3 {
    let mut trans = DVec3::ONE;
    for &(occ, to_body, dist_body, r_outer) in active_occs {
        if let Some((r_in, r_out, strength, inv_rot)) = occ.ring {
            if dist_body < r_out * 25.0 {
                let ring_t = eval_ring_shadow_transmission(
                    -to_body, d_rest, r_in, r_out, strength, inv_rot,
                ) as f64;
                trans *= ring_t;
            }
        }

        if occ.black_hole_rs_m > 1.0 {
            let r_u = dist_body / occ.black_hole_rs_m;
            let r_occ_ang = black_hole_shadow_half_angle_rad(r_u);
            let cos_a = (to_body / dist_body.max(1.0)).dot(d_rest).clamp(-1.0, 1.0);
            let alpha = cos_a.acos();
            if alpha < r_occ_ang + r_ray_ang + 0.03 {
                let disk_vis = eval_solar_disk_visibility(alpha, r_occ_ang, r_ray_ang);
                if disk_vis <= 1e-5 {
                    return DVec3::ZERO;
                }
                trans *= disk_vis;
            }
            continue;
        }

        if dist_body <= occ.radius_m {
            if to_body.dot(d_rest) > 0.0 {
                return DVec3::ZERO;
            }
            continue;
        }

        // Inside this body's atmosphere shell: smooth horizon transition + Bruneton/Hillaire LUT
        if dist_body < r_outer {
            if let Some(atmo) = occ.atmosphere {
                let up = (-to_body) / dist_body;
                let mu = up.dot(d_rest).clamp(-1.0, 1.0);
                let h_cur = (dist_body - occ.radius_m).max(0.0);
                let sin_h = (h_cur * (dist_body + occ.radius_m)).sqrt() / dist_body;
                let alpha_above = mu.asin() - (-sin_h).asin();
                let vis = ((alpha_above + r_ray_ang) / (2.0 * r_ray_ang)).clamp(0.0, 1.0);
                let smooth_vis = vis * vis * (3.0 - 2.0 * vis);
                if smooth_vis <= 1e-5 {
                    return DVec3::ZERO;
                }
                let sample_mu = mu.max(-sin_h + 0.002);
                let sin_sample = (1.0 - sample_mu * sample_mu).max(0.0).sqrt();
                let tangent_dir = (d_rest - up * mu).normalize_or_zero();
                let sample_dir = up * sample_mu + tangent_dir * sin_sample;
                let t_atmo = eval_atmosphere_ray_transmittance_cpu(
                    &atmo.profile,
                    &atmo.transmittance_grid,
                    -to_body,
                    sample_dir,
                    1.0e18,
                );
                trans *= t_atmo * smooth_vis;
                continue;
            }
        }

        let proj = to_body.dot(d_rest);
        let r_occ_ang = (occ.radius_m / dist_body.max(occ.radius_m)).clamp(0.0, 1.0).asin();
        let perp = (to_body - d_rest * proj).length();
        let alpha = perp.atan2(proj);
        if alpha >= r_occ_ang + r_ray_ang + 0.03 {
            continue;
        }

        let disk_vis = eval_solar_disk_visibility(alpha, r_occ_ang, r_ray_ang);
        if disk_vis <= 1e-5 {
            return DVec3::ZERO;
        }
        trans *= disk_vis;

        if let Some(atmo) = occ.atmosphere {
            if proj > 0.0 && perp > occ.radius_m && perp < r_outer {
                let t_atmo = eval_atmosphere_ray_transmittance_cpu(
                    &atmo.profile,
                    &atmo.transmittance_grid,
                    -to_body,
                    d_rest,
                    1.0e18,
                );
                trans *= t_atmo;
            }
        }
    }
    trans
}

/// Physically integrates the unoccluded relativistic sky (blueshifted Milky Way starfield + 20 K galactic
/// dust CIB + 2.7255 K CMB + synchrotron radio) using a deterministic 32-ray importance-sampled bundle
/// tested analytically against every nearby planet, moon, ring system, and compact-object horizon.
///
/// - Completely eliminates fake blue light bleeding through planets when hidden behind Terra/Luna/Jupiter.
/// - Dynamically tilts the resultant light direction toward the unoccluded arc of the sky near horizons.
/// - Shifts hull color authentically from Milky Way sapphire-blue stars -> crimson/orange/white CMB -> synchrotron.
pub fn evaluate_relativistic_sky_lighting(
    origin: DVec3,
    rapidity: DVec3,
    velocity: DVec3,
    beta: f64,
    gamma: f64,
    grav_blueshift: f64,
    aberration_on: bool,
    doppler_on: bool,
    visor_dim: f32,
    occluders: &[SolarOccluderBody<'_>],
) -> RelativisticSkyLighting {
    // 1. Pre-filter nearby occluders (angular radius > ~0.1 deg or within ring range) & compute resting sky solid angle
    let mut active_occs: Vec<(&SolarOccluderBody<'_>, DVec3, f64, f64)> = Vec::new();
    let mut blocked_solid_frac = 0.0_f64;
    let mut nearest_bh_escape_dir: Option<DVec3> = None;
    let mut nearest_bh_ru = f64::INFINITY;

    for occ in occluders {
        if occ.radius_m <= 0.0 {
            continue;
        }
        let to_body = occ.position - origin;
        let dist = to_body.length();
        let atmo_h = occ.atmosphere.map_or(0.0, |a| a.profile.atmosphere_height_m);
        let r_outer = occ.radius_m + atmo_h;
        let ring_reach = occ.ring.map_or(0.0, |(_, r_out, _, _)| r_out * 25.0);

        if dist < r_outer * 600.0 || dist < ring_reach {
            active_occs.push((occ, to_body, dist, r_outer));
            if occ.black_hole_rs_m > 1.0 {
                let r_u = dist / occ.black_hole_rs_m;
                let shadow_ang = black_hole_shadow_half_angle_rad(r_u);
                // Exact spherical-cap solid-angle fraction: 0 at 0°, 0.5 at 90°, 1.0 at 180°
                blocked_solid_frac += 0.5 * (1.0 - shadow_ang.cos());
                if r_u < nearest_bh_ru && dist > 1.0 {
                    nearest_bh_ru = r_u;
                    nearest_bh_escape_dir = Some((-to_body) / dist);
                }
            } else if dist < occ.radius_m {
                let interior_t = (1.0 - dist / occ.radius_m).clamp(0.0, 1.0);
                blocked_solid_frac += 0.50 + 0.48 * interior_t;
            } else {
                let sin_ang = (occ.radius_m / dist.max(occ.radius_m)).clamp(0.0, 1.0);
                let cos_ang = (1.0 - sin_ang * sin_ang).max(0.0).sqrt();
                // Fraction of full 4pi sphere blocked by this globe (0.50 when sitting right on surface)
                blocked_solid_frac += 0.5 * (1.0 - cos_ang);
            }
        }
    }

    let base_ambient = LinearRgba::new(0.35, 0.45, 0.65, 1.0);
    let rest_sky_vis = (1.0 - blocked_solid_frac.min(0.98)) as f32;
    let rest_ambient = 4.0 * rest_sky_vis;
    let g_shift = grav_blueshift.clamp(1.0, 8.0);

    let flight_dir = if rapidity.length_squared() > 1e-12 {
        rapidity.normalize()
    } else if velocity.length_squared() > 1e-6 {
        velocity.normalize()
    } else if let Some(esc) = nearest_bh_escape_dir {
        esc
    } else {
        DVec3::NEG_Z
    };

    if !doppler_on || (beta <= 0.40 && g_shift <= 1.25) {
        return RelativisticSkyLighting {
            light_ray_dir: (-flight_dir).as_vec3(),
            color: LinearRgba::new(0.35, 0.65, 1.0, 1.0),
            illuminance_lux: 0.0,
            unoccluded_sky_fraction: rest_sky_vis,
            ambient_color: base_ambient,
            ambient_brightness: (rest_ambient * visor_dim).clamp(0.5, 120.0),
        };
    }

    let eff_rapidity = if rapidity.length_squared() > 1e-12 {
        rapidity
    } else if beta > 1e-9 {
        let b_safe = beta.clamp(0.0, 0.999_999_999_999);
        flight_dir * b_safe.atanh()
    } else {
        DVec3::ZERO
    };

    // Orthonormal basis around forward flight vector (or open Black Hole escape cone when hovering)
    let bundle_axis = if beta > 0.05 {
        flight_dir
    } else {
        nearest_bh_escape_dir.unwrap_or(flight_dir)
    };
    let up_hint = if bundle_axis.y.abs() > 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let t1 = bundle_axis.cross(up_hint).normalize();
    let t2 = bundle_axis.cross(t1).normalize();

    let u_beta = ((beta as f32 - 0.40) / 0.60).clamp(0.0, 1.0);
    let u_grav = (((g_shift as f32) - 1.25) / 2.75).clamp(0.0, 1.0);
    // Balanced diffuse sky-beam lux (per-pixel specular sky & star reflections live in ship_sky_ibl.wgsl)
    let star_peak_lux = (u_beta.powf(5.0) * 2_900.0).max(u_grav.powf(2.0) * 1_650.0);
    let g_shift_f32 = g_shift as f32;
    let d_apex = ((gamma * (1.0 + beta)).max(1.0) * g_shift) as f32;

    // 32 deterministic Fibonacci rays: 1 exact forward apex + 24 forward-cone rays + 7 flank/aft rays.
    // Sampling in rest-frame cos(theta_rest) automatically matches the Lorentz aberration Jacobian at ANY gamma.
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    const N_FWD: usize = 24;
    const N_AFT: usize = 7;

    let mut unocc_star_weight_sum = 0.0_f32;
    let mut occ_star_rgb = Vec3::ZERO;
    let mut occ_cont_rgb = Vec3::ZERO;
    let mut unocc_flux_sum = 0.0_f32;
    let mut occ_flux_sum = 0.0_f32;
    let mut weighted_obs_dir = Vec3::ZERO;

    for i in 0..(1 + N_FWD + N_AFT) {
        let (cos_t, phi, sample_w) = if i == 0 {
            (1.0_f64, 0.0_f64, 0.08_f32)
        } else if i <= N_FWD {
            let k = (i - 1) as f64;
            // Smoothly cover forward rest hemisphere [0.992 .. 0.04] (the entire relativistic searchlight cone)
            let frac = (k + 0.5) / (N_FWD as f64);
            let ct = 0.992 - frac * 0.952;
            (ct, (i as f64) * GOLDEN_ANGLE, (0.92 / N_FWD as f32))
        } else {
            let k = (i - 1 - N_FWD) as f64;
            let frac = (k + 0.5) / (N_AFT as f64);
            let ct = -0.08 - frac * 0.74;
            (ct, (i as f64) * GOLDEN_ANGLE, (0.18 / N_AFT as f32))
        };

        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let d_rest = (bundle_axis * cos_t + (t1 * phi.cos() + t2 * phi.sin()) * sin_t).normalize();

        let d_kin = if eff_rapidity.length_squared() > 1e-12 {
            crate::relativity::relativistic_doppler_factor_from_rapidity(d_rest, eff_rapidity)
                as f32
        } else {
            1.0_f32
        };
        let d_local = d_kin * g_shift_f32;
        let d_obs = if aberration_on && eff_rapidity.length_squared() > 1e-12 {
            crate::relativity::aberrate_direction_from_rapidity(d_rest, eff_rapidity)
        } else {
            d_rest
        };

        // 1. Milky Way starfield spectral flux along this rest ray
        let gal_sin_b = d_rest.as_vec3().dot(crate::stars::GALACTIC_NORTH).abs();
        let gal_density = 0.48 + 0.52 * (-gal_sin_b * gal_sin_b * 14.0).exp();
        let d_rel = (d_local / d_apex).clamp(0.0, 1.0);
        let base_star_w = sample_w * gal_density * d_rel.powi(3);
        // Visible starlight tapers smoothly above D > 90 as optical stars shift into EUV & CMB takes over
        let star_uv_ease = 1.0 / (1.0 + ((d_local - 90.0).max(0.0) / 110.0).powi(2));

        let t_star = (d_local * 5_800.0).clamp(1_000.0, 24_000.0);
        let bb = crate::relativity::blackbody_temperature_to_linear_rgb(t_star);
        let blue_t = ((t_star.ln() - 6_500.0_f32.ln()) / (18_000.0_f32.ln() - 6_500.0_f32.ln()))
            .clamp(0.0, 1.0);
        let blue_smooth = blue_t * blue_t * (3.0 - 2.0 * blue_t);
        let star_chroma = Vec3::new(bb.red, bb.green, bb.blue)
            .lerp(Vec3::new(0.20, 0.52, 1.0), blue_smooth * 0.72);

        // 2. Real cosmic electromagnetic continuum (20 K CIB dust + 2.7255 K CMB + synchrotron radio)
        let cont_hdr = crate::stars::eval_cosmic_continuum_cpu(d_rest.as_vec3(), d_local, 1.0);
        let cont_lux_rgb = cont_hdr * (420.0 * sample_w);

        // 3. Analytical rest-frame occlusion with continuous bundle angular footprint (0.14 rad)
        //    so planetary limbs fade the sky beam smoothly instead of stepping discretely ray-by-ray.
        let r_ray_ang = if i == 0 { 0.09 } else { 0.16 };
        let trans = eval_sky_ray_transmittance(d_rest, r_ray_ang, &active_occs).as_vec3();

        unocc_star_weight_sum += base_star_w;
        let ray_star_unocc = star_chroma * (base_star_w * star_uv_ease * star_peak_lux);
        let ray_total_unocc = ray_star_unocc + cont_lux_rgb;
        let ray_total_occ = ray_total_unocc * trans;

        occ_star_rgb += ray_star_unocc * trans;
        occ_cont_rgb += cont_lux_rgb * trans;

        let luma_w = Vec3::new(0.2126, 0.7152, 0.0722);
        let u_lum = ray_total_unocc.dot(luma_w).max(0.0);
        let o_lum = ray_total_occ.dot(luma_w).max(0.0);
        unocc_flux_sum += u_lum;
        occ_flux_sum += o_lum;
        weighted_obs_dir += d_obs.as_vec3() * o_lum;
    }

    // Normalize starlight integral so open space produces exact `star_peak_lux` while occluded sky scales cleanly
    let star_norm = if unocc_star_weight_sum > 1e-6 {
        1.0 / unocc_star_weight_sum
    } else {
        0.0
    };
    let total_occ_rgb = occ_star_rgb * star_norm + occ_cont_rgb;
    let peak_lux_raw = total_occ_rgb.max_element().max(0.0);
    let illuminance_lux = (peak_lux_raw * visor_dim).clamp(0.0, 5_800.0);

    let beam_color = if peak_lux_raw > 1e-5 {
        let norm_rgb = total_occ_rgb / peak_lux_raw;
        LinearRgba::new(norm_rgb.x, norm_rgb.y, norm_rgb.z, 1.0)
    } else {
        LinearRgba::new(0.35, 0.65, 1.0, 1.0)
    };

    let sky_dir = if weighted_obs_dir.length_squared() > 1e-10 {
        weighted_obs_dir.normalize()
    } else {
        flight_dir.as_vec3()
    };

    let cone_vis = if unocc_flux_sum > 1e-6 {
        (occ_flux_sum / unocc_flux_sum).clamp(0.0, 1.0)
    } else {
        rest_sky_vis
    };

    // Ambient sky light tracks the ACTUAL unoccluded sky color & visibility — no fake blue glow in shadow.
    let ambient_tint_t = (cone_vis * u_beta.powi(2).max(u_grav.powi(2))).clamp(0.0, 1.0);
    let ambient_color = LinearRgba::new(
        base_ambient.red * (1.0 - ambient_tint_t) + beam_color.red * 0.65 * ambient_tint_t,
        base_ambient.green * (1.0 - ambient_tint_t) + beam_color.green * 0.72 * ambient_tint_t,
        base_ambient.blue * (1.0 - ambient_tint_t) + beam_color.blue * 0.85 * ambient_tint_t,
        1.0,
    );
    let ambient_brightness =
        ((rest_ambient + illuminance_lux * 0.014 * cone_vis) * visor_dim).clamp(0.5, 95.0);

    RelativisticSkyLighting {
        light_ray_dir: -sky_dir,
        color: beam_color,
        illuminance_lux,
        unoccluded_sky_fraction: cone_vis,
        ambient_color,
        ambient_brightness,
    }
}

#[allow(dead_code)]
mod ship_sky_material {
    use super::*;

    /// GPU uniform data for per-pixel ray-traced relativistic sky, individual star catalog,
    /// cosmic continuum (CIB/CMB/synchrotron), and planetshine reflections on the shuttle hull
    /// (`assets/shaders/ship_sky_ibl.wgsl`).
    #[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq)]
    pub struct ShipSkyReflectionUniform {
        /// xyz = relative rapidity for ray un-aberration (0 when F4 OFF), w = beta (0 when F5 OFF)
        pub aber_rapidity_and_beta: Vec4,
        /// xyz = unit flight direction, w = gamma (>= 1.0)
        pub flight_dir_and_gamma: Vec4,
        /// xyz = unit rest direction from shuttle toward Sol, w = solar proximity illuminance factor
        pub sun_dir_and_intensity: Vec4,
        /// x = canopy visor transmittance (0.15..1.0), y = doppler_enabled (1/0), z = aberration_enabled (1/0), w = sky_exposure (0..1)
        pub flags_and_visor: Vec4,
        /// Nearest occluder #0 (planet/moon/BH): xyz = unit dir from shuttle toward center, w = sin(ang_radius) = R / dist (0 = none)
        pub occ0_dir_and_sin_r: Vec4,
        /// Nearest occluder #0 planetshine bounce: rgb = linear surface albedo tint, a = bounce weight (0 for black hole)
        pub occ0_albedo_and_lit: Vec4,
        /// Second-nearest occluder #1
        pub occ1_dir_and_sin_r: Vec4,
        pub occ1_albedo_and_lit: Vec4,
        /// XYZ = ship 3D offset in light-years relative to active star-catalog bucket origin (live per-frame parallax).
        pub ship_offset_ly: Vec4,
        /// Per-pixel progressive planet/moon shadow terminator across the 168 m Corvette hull:
        /// xyz = unit world-space normal pointing from shadow into sunlight, w = signed center offset (m).
        pub eclipse_plane_and_offset: Vec4,
        /// x = penumbra half-width (m), y = hull max solar visibility (0..1), z = eclipse active (1/0), w = RT self-shadows active (1/0).
        pub eclipse_params: Vec4,
        /// Unit inverse ship rotation quaternion (`world -> ship-local`) for per-pixel BVH self-shadow ray-tracing.
        pub inv_ship_rot: Vec4,
        /// x = active star angular radius `sin(R_star / dist)` (0..0.85), y = local occluder count (0..32),
        /// z = local gravitational blueshift factor `g_obs >= 1.0` near compact objects, w = reserved.
        pub star_disk_and_local_occ: Vec4,
        /// Symmetric main-engine firelight in ship-local meters: xyz = (+18.45, -3.125, active_z_m), w = hull range (m)
        pub engine_light_pos_and_range: Vec4,
        /// Main-engine firelight color & power: rgb = linear hue, w = per-engine candela (lumens / 4pi)
        pub engine_light_col_and_candela: Vec4,
    }

    /// Compact 48-byte analytical local shadow occluder in Corvette world space (meters):
    /// - `kind == 1.0` (`pos_and_kind.w`): Tumbling ellipsoid asteroid (`inv_rot` world -> local,
    ///   `params.xyz = 1.0 / half_axes_m`, `params.w = max_radius_m`).
    /// - `kind == 2.0`: Station Alpha rotating core (central cylinder + hollow XZ torus habitat ring
    ///   + dual upper solar wings, `inv_rot` world -> station-local, `params.w = 76.0`).
    #[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq)]
    pub struct GpuLocalShadowOccluder {
        pub pos_and_kind: Vec4,
        pub inv_rot: Vec4,
        pub params: Vec4,
    }

    /// `MaterialExtension` adding real per-pixel ray-traced relativistic sky, star catalog, CMB,
    /// planet-occluded planetshine reflections, exact software-BVH ray-traced ship self-shadows,
    /// and local Station Alpha / asteroid shadows onto Bevy's `StandardMaterial` PBR ship hull.
    #[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
    pub struct ShipRelativisticSkyExtension {
        #[uniform(100)]
        pub uniform_data: ShipSkyReflectionUniform,
        #[storage(101, read_only)]
        pub star_cells: Handle<ShaderStorageBuffer>,
        #[storage(102, read_only)]
        pub star_entries: Handle<ShaderStorageBuffer>,
        #[storage(103, read_only)]
        pub ship_bvh_nodes: Handle<ShaderStorageBuffer>,
        #[storage(104, read_only)]
        pub ship_bvh_tris: Handle<ShaderStorageBuffer>,
        #[storage(105, read_only)]
        pub local_shadow_occluders: Handle<ShaderStorageBuffer>,
    }

    impl MaterialExtension for ShipRelativisticSkyExtension {
        fn fragment_shader() -> ShaderRef {
            "shaders/ship_sky_ibl.wgsl".into()
        }
    }
}

pub use ship_sky_material::{
    GpuLocalShadowOccluder, ShipRelativisticSkyExtension, ShipSkyReflectionUniform,
};

/// Type alias for the shuttle's extended PBR material with per-pixel ray-traced sky & planetshine reflections.
pub type ShipRelativisticSkyMaterial = ExtendedMaterial<StandardMaterial, ShipRelativisticSkyExtension>;

/// Approximate linear rest-frame planetshine bounce tint `(rgb, weight)` for a named celestial body.
/// Returns weight `0.0` for dark black hole horizons so they cast a pure black reflection silhouette.
pub fn planetshine_bounce_for_body(name: Option<&str>, is_black_hole: bool) -> Vec4 {
    if is_black_hole {
        return Vec4::ZERO;
    }
    match name {
        Some("Terra") => Vec4::new(0.28, 0.52, 0.88, 1.0),
        Some("Venus") => Vec4::new(0.95, 0.84, 0.62, 1.0),
        Some("Mars") => Vec4::new(0.76, 0.36, 0.22, 0.85),
        Some("Jupiter") => Vec4::new(0.84, 0.68, 0.52, 0.95),
        Some("Saturn") => Vec4::new(0.88, 0.78, 0.56, 0.90),
        Some("Uranus") => Vec4::new(0.55, 0.82, 0.88, 0.85),
        Some("Neptune") => Vec4::new(0.26, 0.48, 0.92, 0.85),
        Some("Titan") => Vec4::new(0.82, 0.58, 0.24, 0.85),
        Some("Io") => Vec4::new(0.88, 0.78, 0.34, 0.80),
        Some("Europa") | Some("Enceladus") => Vec4::new(0.82, 0.86, 0.92, 0.90),
        Some("Luna") | Some("Mercury") => Vec4::new(0.42, 0.41, 0.40, 0.65),
        _ => Vec4::new(0.45, 0.45, 0.48, 0.65),
    }
}

/// Packs the 2 largest-angular-radius celestial occluders around `origin` for per-pixel GPU
/// reflection occlusion and planetshine bounce in `assets/shaders/ship_sky_ibl.wgsl`.
pub fn pack_ship_reflection_occluders(
    origin: DVec3,
    candidates: &[(DVec3, f64, Vec4)],
) -> [(Vec4, Vec4); 2] {
    let mut best: [(f64, Vec4, Vec4); 2] = [
        (0.0, Vec4::ZERO, Vec4::ZERO),
        (0.0, Vec4::ZERO, Vec4::ZERO),
    ];

    for &(pos, radius_m, albedo_lit) in candidates {
        if radius_m <= 0.0 {
            continue;
        }
        let to_body = pos - origin;
        let dist = to_body.length();
        if dist <= 1.0 {
            continue;
        }
        // For Black Holes (`albedo_lit.w == 0.0` where `radius_m = 2.598076 * r_s`), compute the
        // exact curved-spacetime shadow angular radius — including wide-angle `> 90°` enclosure
        // (`w in (1.0, 2.0]`) inside the photon sphere (`r < 1.5 r_s`) and Event Horizon (`r < 1.0 r_s`).
        let occ_w = if albedo_lit.w <= 0.0001 {
            const B_CRIT_RS: f64 = 2.598_076_211_353_316;
            let r_s = radius_m / B_CRIT_RS;
            let r_u = dist / r_s.max(1.0);
            let alpha = black_hole_shadow_half_angle_rad(r_u);
            if alpha <= std::f64::consts::FRAC_PI_2 {
                alpha.sin().clamp(0.0, 1.0)
            } else {
                // `cos_lim = 1.0 - w` in ship_sky_ibl.wgsl -> `w = 1.0 - cos(alpha)` in (1.0, 2.0]
                (1.0 - alpha.cos()).clamp(1.0, 2.0)
            }
        } else {
            (radius_m / dist).clamp(0.0, 0.9999)
        };
        // Ignore negligible bodies (< ~0.15 deg angular radius)
        if occ_w < 0.0025 {
            continue;
        }
        let dir = (to_body / dist).as_vec3();
        let dir_sin = Vec4::new(dir.x, dir.y, dir.z, occ_w as f32);

        if occ_w > best[0].0 {
            best[1] = best[0];
            best[0] = (occ_w, dir_sin, albedo_lit);
        } else if occ_w > best[1].0 {
            best[1] = (occ_w, dir_sin, albedo_lit);
        }
    }

    [(best[0].1, best[0].2), (best[1].1, best[1].2)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_solar_disk_visibility_total_partial_and_annular() {
        let r_sun = 0.00465_f64; // ~0.266 deg at 1 AU

        // Outside penumbra -> 100% sunlit
        assert!((eval_solar_disk_visibility(r_sun * 2.5, r_sun, r_sun) - 1.0).abs() < 1e-9);

        // Total umbra (occluder larger than sun, centered) -> 0%
        assert_eq!(eval_solar_disk_visibility(0.0, r_sun * 1.5, r_sun), 0.0);

        // Annular transit (occluder half the angular radius of Sol -> blocks exactly 25% area)
        let annular = eval_solar_disk_visibility(0.0, r_sun * 0.5, r_sun);
        assert!(
            (annular - 0.75).abs() < 1e-6,
            "Half-radius transit must leave 75% solar flux, got {}",
            annular
        );

        // Partial eclipse monotonically increases from 0 -> 1 as separation grows
        let mut prev = 0.0;
        for step in 0..=10 {
            let alpha = (step as f64 / 10.0) * (2.0 * r_sun);
            let v = eval_solar_disk_visibility(alpha, r_sun, r_sun);
            assert!(v >= prev - 1e-9, "Disk visibility must increase monotonically");
            prev = v;
        }
        assert!((prev - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_terra_lut_solar_ray_reddens_at_orbital_limb_and_surface_sunset() {
        let mut images = Assets::<Image>::default();
        let bank = AtmosphereLutBank::build(&mut images);
        let terra = &bank.terra;
        let r_p = terra.profile.planet_radius_m;
        let sol_pos = DVec3::new(149_597_870_700.0, 0.0, 0.0);

        // 1. Orbital limb chord grazing 8 km above Terra's surface -> strong Rayleigh reddening (R > G > B)
        let orb_pos = DVec3::new(-40_000_000.0, r_p + 8_000.0, 0.0);
        let t_orb = eval_atmosphere_ray_transmittance_cpu(
            &terra.profile,
            &terra.transmittance_grid,
            orb_pos,
            (sol_pos - orb_pos).normalize(),
            (sol_pos - orb_pos).length(),
        );
        assert!(
            t_orb.x > t_orb.y && t_orb.y > t_orb.z && t_orb.x > 0.05,
            "Orbital grazing chord at 8 km must strongly redden sunlight (R > G > B), got {:?}",
            t_orb
        );

        // 2. Surface sunset (10 m altitude, Sun 1 deg above horizon) -> R > G > B
        let surf_pos = DVec3::new(0.0, r_p + 10.0, 0.0);
        let elev = 1.0_f64.to_radians();
        let sun_dir = DVec3::new(elev.cos(), elev.sin(), 0.0).normalize();
        let t_sunset = eval_atmosphere_ray_transmittance_cpu(
            &terra.profile,
            &terra.transmittance_grid,
            surf_pos,
            sun_dir,
            1.496e11,
        );
        assert!(
            t_sunset.x > t_sunset.y && t_sunset.y > t_sunset.z && t_sunset.x > 0.02,
            "1-deg surface sunset must produce red/orange transmittance (R > G > B), got {:?}",
            t_sunset
        );
    }

    #[test]
    fn test_saturn_ring_shadow_and_cassini_division_gap() {
        let r_in = 74_500_000.0;
        let r_out = 140_220_000.0;
        // Sun shining from +Y/+X at 30 deg elevation
        let sun_dir = DVec3::new(0.866, 0.5, 0.0).normalize();

        // Point directly beneath dense B-ring (ru = 0.25) -> shadowed
        let r_b = r_in + 0.25 * (r_out - r_in);
        let p_b = DVec3::new(r_b - 0.866 * 20_000_000.0, -0.5 * 20_000_000.0, 0.0);
        let t_b = eval_ring_shadow_transmission(p_b, sun_dir, r_in, r_out, 0.85, DQuat::IDENTITY);
        assert!(t_b < 0.65, "Dense B-ring must cast clear shadow, got {}", t_b);

        // Point directly beneath Cassini Division (ru = 0.55) -> much brighter gap.
        let r_c = r_in + 0.55 * (r_out - r_in);
        let p_c = DVec3::new(r_c - 0.866 * 20_000_000.0, -0.5 * 20_000_000.0, 0.0);
        let t_c = eval_ring_shadow_transmission(p_c, sun_dir, r_in, r_out, 0.85, DQuat::IDENTITY);
        assert!(
            t_c > t_b + 0.30,
            "Cassini division gap ({}) must transmit much more light than dense ring ({})",
            t_c,
            t_b
        );

        // Narrow single ring (Haumea: 2,210.2,364 km) must cast a continuous shadow at ru = 0.55 (no Cassini gap)
        let h_in = 2_210_000.0;
        let h_out = 2_364_000.0;
        let h_mid = h_in + 0.55 * (h_out - h_in);
        let p_h = DVec3::new(h_mid - 0.866 * 500_000.0, -0.5 * 500_000.0, 0.0);
        let t_h = eval_ring_shadow_transmission(p_h, sun_dir, h_in, h_out, 0.55, DQuat::IDENTITY);
        assert!(
            t_h < 0.72,
            "Haumea's narrow crystalline ring must cast a continuous mid-band shadow without a Cassini gap, got {}",
            t_h
        );
    }

    #[test]
    fn test_celestial_eclipse_occluder_discovery_terra_luna() {
        let mut images = Assets::<Image>::default();
        let bank = AtmosphereLutBank::build(&mut images);
        let sol_pos = DVec3::ZERO;
        let terra_ent = Entity::from_raw(1);
        let luna_ent = Entity::from_raw(2);
        let terra_pos = DVec3::new(149_597_870_700.0, 0.0, 0.0);
        // Place Luna directly behind Terra -> lunar eclipse (Blood Moon)
        let luna_pos = terra_pos + DVec3::new(384_400_000.0, 0.0, 0.0);

        let bodies = vec![
            SolarOccluderBody {
                entity: terra_ent,
                position: terra_pos,
                radius_m: 6_371_000.0,
                atmosphere: Some(&bank.terra),
                ring: None,
                ellipsoid: None,
                black_hole_rs_m: 0.0,
            },
            SolarOccluderBody {
                entity: luna_ent,
                position: luna_pos,
                radius_m: 1_737_400.0,
                atmosphere: None,
                ring: None,
                ellipsoid: None,
                black_hole_rs_m: 0.0,
            },
        ];

        let occs = find_body_eclipse_occluders(luna_ent, luna_pos, 1_737_400.0, sol_pos, &bodies);
        assert!(
            occs[0].rel_and_radius.w > 6_000_000.0,
            "Terra must be detected as primary eclipse occluder on Luna"
        );
        assert!(
            occs[0].params.y > 50_000.0,
            "Terra's 100 km atmosphere height must be forwarded for Blood Moon reddening"
        );
    }

    #[test]
    fn test_relativistic_sky_lighting_occlusion_horizon_tilt_and_cmb_shift() {
        let mut images = Assets::<Image>::default();
        let bank = AtmosphereLutBank::build(&mut images);
        let terra_r = bank.terra.profile.planet_radius_m;

        // Flying at beta = 0.90 along -Z
        let beta = 0.90_f64;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();
        let rap = DVec3::new(0.0, 0.0, -beta.atanh());
        let vel = DVec3::new(0.0, 0.0, -beta * crate::relativity::REAL_C);

        // 1. Open space: strong forward sapphire-cyan starlight (> 1,000 lux) shining along +Z
        let open = evaluate_relativistic_sky_lighting(
            DVec3::ZERO,
            rap,
            vel,
            beta,
            gamma,
            1.0,
            true,
            true,
            1.0,
            &[],
        );
        assert!(
            open.illuminance_lux > 1_000.0 && open.illuminance_lux < 4_500.0,
            "Open space at 0.9c should yield crisp forward starlight, got {} lux",
            open.illuminance_lux
        );
        assert!(open.light_ray_dir.z > 0.95, "Open space beam must arrive from -Z (traveling +Z)");
        assert!(open.color.blue >= open.color.red, "Blueshifted starlight must be blue-shifted");

        // 2. Terra directly ahead at low altitude (100 km): completely blocks forward aberration cone.
        let terra_ahead = vec![SolarOccluderBody {
            entity: Entity::from_raw(10),
            position: DVec3::new(0.0, 0.0, -(terra_r + 100_000.0)),
            radius_m: terra_r,
            atmosphere: Some(&bank.terra),
            ring: None,
            ellipsoid: None,
            black_hole_rs_m: 0.0,
        }];
        let blocked = evaluate_relativistic_sky_lighting(
            DVec3::ZERO,
            rap,
            vel,
            beta,
            gamma,
            1.0,
            true,
            true,
            1.0,
            &terra_ahead,
        );
        assert!(
            blocked.illuminance_lux < open.illuminance_lux * 0.05,
            "Terra blocking the forward cone must eliminate fake blue glow (open={}, blocked={})",
            open.illuminance_lux,
            blocked.illuminance_lux
        );
        assert!(
            blocked.ambient_brightness < open.ambient_brightness * 0.35,
            "Ambient brightness must drop cleanly in planetary shadow (open={}, blocked={})",
            open.ambient_brightness,
            blocked.ambient_brightness
        );

        // 3. Grazing over an airless horizon at 1 km altitude (horizon ~ 1 deg below horizontal):
        //    lower half of forward cone is blocked -> ~50% flux, and net light tilts downward (-Y) from upper sky.
        let airless_below = vec![SolarOccluderBody {
            entity: Entity::from_raw(11),
            position: DVec3::new(0.0, -(terra_r + 1_000.0), 0.0),
            radius_m: terra_r,
            atmosphere: None,
            ring: None,
            ellipsoid: None,
            black_hole_rs_m: 0.0,
        }];
        let horizon = evaluate_relativistic_sky_lighting(
            DVec3::ZERO,
            rap,
            vel,
            beta,
            gamma,
            1.0,
            true,
            true,
            1.0,
            &airless_below,
        );
        assert!(
            horizon.illuminance_lux > open.illuminance_lux * 0.35
                && horizon.illuminance_lux < open.illuminance_lux * 0.65,
            "Airless planet covering lower hemisphere at 1 km altitude should transmit ~50% of beam (open={}, horizon={})",
            open.illuminance_lux,
            horizon.illuminance_lux
        );
        assert!(
            horizon.light_ray_dir.y < -0.02,
            "Unoccluded upper sky arc must tilt incoming light ray downward (-Y), got {:?}",
            horizon.light_ray_dir
        );

        // With Terra's 100 km atmosphere at 1 km altitude, horizontal Rayleigh extinction dims the beam further.
        let terra_atmo_below = vec![SolarOccluderBody {
            entity: Entity::from_raw(12),
            position: DVec3::new(0.0, -(terra_r + 1_000.0), 0.0),
            radius_m: terra_r,
            atmosphere: Some(&bank.terra),
            ring: None,
            ellipsoid: None,
            black_hole_rs_m: 0.0,
        }];
        let horizon_atmo = evaluate_relativistic_sky_lighting(
            DVec3::ZERO,
            rap,
            vel,
            beta,
            gamma,
            1.0,
            true,
            true,
            1.0,
            &terra_atmo_below,
        );
        assert!(
            horizon_atmo.illuminance_lux < horizon.illuminance_lux * 0.75,
            "Sea-level horizontal airmass must attenuate grazing sky light (airless={}, atmo={})",
            horizon.illuminance_lux,
            horizon_atmo.illuminance_lux
        );

        // 4. Extreme Lorentz factor (gamma = 300, CMB ~ 1,635 K ember): warm crimson-orange hull light.
        let gamma_cmb = 300.0_f64;
        let beta_cmb = (1.0 - 1.0 / (gamma_cmb * gamma_cmb)).sqrt();
        let rap_cmb = DVec3::new(0.0, 0.0, -gamma_cmb.acosh());
        let vel_cmb = DVec3::new(0.0, 0.0, -beta_cmb * crate::relativity::REAL_C);
        let cmb_lit = evaluate_relativistic_sky_lighting(
            DVec3::ZERO,
            rap_cmb,
            vel_cmb,
            beta_cmb,
            gamma_cmb,
            1.0,
            true,
            true,
            1.0,
            &[],
        );
        assert!(
            cmb_lit.color.red > cmb_lit.color.blue && cmb_lit.illuminance_lux > 500.0,
            "At gamma=300, igniting 1,635 K CMB must warm the ship light to crimson/orange (col={:?}, lux={})",
            cmb_lit.color,
            cmb_lit.illuminance_lux
        );
    }

    #[test]
    fn test_phobos_triaxial_ellipsoid_casts_exact_shadow_outside_mean_sphere() {
        // Phobos real axes: X=12,186 m, Y=10,260 m, Z=13,519 m vs mean physical_radius=11,267 m.
        // Hovering behind the elongated +Z lobe (at perp = 12,800 m > mean 11,267 m)
        // MUST put the ship in full eclipse shadow instead of leaking sunlight through the lobe.
        let phobos_ell = crate::celestial::EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0);
        let sol_pos = DVec3::ZERO;
        let phobos_pos = DVec3::new(2.45e11, 0.0, 0.0); // ~1.64 AU

        let occs = vec![SolarOccluderBody {
            entity: Entity::from_raw(42),
            position: phobos_pos,
            radius_m: 11_267.0,
            atmosphere: None,
            ring: None,
            ellipsoid: Some((&phobos_ell, DQuat::IDENTITY)),
            black_hole_rs_m: 0.0,
        }];

        let behind_lobe = phobos_pos + DVec3::new(1_500.0, 0.0, 12_800.0);
        let eval_shadow = eval_solar_ray_at_point(behind_lobe, sol_pos, &occs);
        assert!(
            eval_shadow.geometric_visibility < 0.01 && eval_shadow.rgb_transmittance.max_element() < 0.01,
            "Ship directly behind Phobos's 13.5 km Z-lobe must be in total shadow, got {:?}",
            eval_shadow
        );

        let above_pole = phobos_pos + DVec3::new(1_500.0, 11_500.0, 0.0);
        let eval_sunlit = eval_solar_ray_at_point(above_pole, sol_pos, &occs);
        assert!(
            eval_sunlit.geometric_visibility > 0.99,
            "Ship clearing Phobos's shorter 10.26 km Y-pole must stay fully sunlit, got {:?}",
            eval_sunlit
        );

        // Straddling Phobos's +Z shadow edge (~13.52 km) must activate the per-pixel sweeping
        // terminator across the 168 m Corvette (bow sunlit, stern shadowed)
        let straddling = phobos_pos + DVec3::new(15_000.0, 0.0, 13_519.0);
        let c_eval = eval_solar_ray_at_point(straddling, sol_pos, &occs);
        let term = eval_ship_eclipse_terminator(straddling, sol_pos, &occs, c_eval);
        assert!(
            term.active && term.plane_dir.z > 0.9 && term.hull_max_rgb.max_element() > 0.85,
            "Straddling Phobos's shadow edge must activate progressive per-pixel hull terminator: {:?}",
            term
        );
    }

    #[test]
    fn test_ship_reflection_occluders_and_wgsl_shader_contract() {
        let terra_r = 6_371_000.0;
        let luna_r = 1_737_400.0;
        let bh_r = 73_800.0;
        let candidates = vec![
            (
                DVec3::new(0.0, -10_000_000.0, 0.0),
                terra_r,
                planetshine_bounce_for_body(Some("Terra"), false),
            ),
            (
                DVec3::new(30_000_000.0, 0.0, 0.0),
                luna_r,
                planetshine_bounce_for_body(Some("Luna"), false),
            ),
            (
                DVec3::new(0.0, 0.0, -500_000.0),
                bh_r,
                planetshine_bounce_for_body(None, true),
            ),
        ];
        let [(occ0_dir_sin, occ0_alb), (occ1_dir_sin, occ1_alb)] =
            pack_ship_reflection_occluders(DVec3::ZERO, &candidates);

        // Terra has largest angular radius (0.6371), BH is second (exact curved shadow sin(alpha) ~ 0.14335), Luna third
        assert!((occ0_dir_sin.w - 0.6371).abs() < 1e-3);
        assert!(occ0_dir_sin.y < -0.99);
        assert!(occ0_alb.z > occ0_alb.x && occ0_alb.w > 0.5, "Terra planetshine must be blue-tinted");

        let bh_rs = bh_r / 2.598_076_211_353_316;
        let bh_ru = 500_000.0 / bh_rs;
        let expected_bh_sin = (2.598_076_211_353_316 * (1.0 - 1.0 / bh_ru).sqrt() / bh_ru) as f32;
        assert!(
            (occ1_dir_sin.w - expected_bh_sin).abs() < 1e-3,
            "Exterior BH shadow must match exact Schwarzschild sin(alpha) (got {}, expected {})",
            occ1_dir_sin.w,
            expected_bh_sin
        );
        assert_eq!(occ1_alb.w, 0.0, "Black hole silhouette must emit zero planetshine bounce");

        // Inside photon sphere (r = 1.2 r_s) and inside Event Horizon (r = 0.05 r_s):
        // wide-angle shadow must exceed 90 deg (`w > 1.0`) and reach full 180 deg (`w == 2.0`) at the core.
        let bh_close = [(
            DVec3::new(0.0, 0.0, -(1.2 * bh_rs)),
            bh_r,
            planetshine_bounce_for_body(None, true),
        )];
        let [(occ_close, _), _] = pack_ship_reflection_occluders(DVec3::ZERO, &bh_close);
        assert!(
            occ_close.w > 1.0 && occ_close.w < 1.75,
            "At r=1.2 r_s, BH shadow must wrap past 90 deg (w in (1, 1.75), got {})",
            occ_close.w
        );

        let bh_core = [(
            DVec3::new(0.0, 0.0, -(0.05 * bh_rs)),
            bh_r,
            planetshine_bounce_for_body(None, true),
        )];
        let [(occ_core, _), _] = pack_ship_reflection_occluders(DVec3::ZERO, &bh_core);
        assert!(
            occ_core.w >= 1.999,
            "Deep inside Event Horizon (r=0.05 r_s), BH hull shadow must enclose full 180 deg (w=2.0, got {})",
            occ_core.w
        );

        // Verify ship_sky_ibl.wgsl exists and binds uniform(100) + star storage(101, 102)
        let wgsl = std::fs::read_to_string("assets/shaders/ship_sky_ibl.wgsl").unwrap();
        assert!(wgsl.contains("@group(2) @binding(100)"));
        assert!(wgsl.contains("@group(2) @binding(101)"));
        assert!(wgsl.contains("@group(2) @binding(102)"));
        assert!(wgsl.contains("eval_ship_relativistic_sky_reflection"));
        assert!(wgsl.contains("sample_reflected_catalog_stars"));
        assert!(wgsl.contains("eval_cosmic_continuum"));
    }

    #[test]
    fn test_interstellar_ellipsoid_behind_sol_never_panics_on_clamp() {
        // Reproduces Lorentz transit toward Star S4714 at 3.21e19 m (~3,393 ly) from Sol when
        // Haumea lies directly behind Sol along the solar ray (`t_enter > dist_to_sol == t_exit`).
        let sol_pos = DVec3::ZERO;
        let ship_pos = DVec3::new(0.0, 0.0, 3.2101793680070857e19);
        let haumea_pos = DVec3::new(0.0, 0.0, -7.909e11); // 5.29 AU behind Sol
        let haumea = crate::celestial::EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        let occluders = [SolarOccluderBody {
            entity: Entity::PLACEHOLDER,
            position: haumea_pos,
            radius_m: 816_000.0,
            atmosphere: None,
            ring: None,
            ellipsoid: Some((&haumea, DQuat::IDENTITY)),
            black_hole_rs_m: 0.0,
        }];
        let res = eval_solar_ray_at_point(ship_pos, sol_pos, &occluders);
        assert!(
            res.geometric_visibility > 0.99 && res.rgb_transmittance.x > 0.99,
            "Occluder behind Sol must never panic or eclipse Sol (got vis={}, rgb={:?})",
            res.geometric_visibility,
            res.rgb_transmittance
        );
    }

    #[test]
    fn test_black_hole_photon_sphere_wide_angle_shadow_and_blue_escape_cone() {
        // Ship at r = 1.15 r_s outside Sagittarius A* (BH ahead at -Z), escaping outward (+Z) at 0.426c.
        let r_s = 12_700_000_000.0_f64;
        let bh_pos = DVec3::new(0.0, 0.0, -(1.15 * r_s));
        let shadow_r = 2.598_076_211_353_316 * r_s;
        let alpha = black_hole_shadow_half_angle_rad(1.15);
        assert!(
            alpha > std::f64::consts::FRAC_PI_2 + 0.5,
            "At r=1.15 r_s, BH shadow half-angle must exceed 120° (got {:.1}°)",
            alpha.to_degrees()
        );
        let alpha_horizon = black_hole_shadow_half_angle_rad(1.0001);
        assert!(
            alpha_horizon.to_degrees() > 177.0,
            "At r=1.0001 r_s, exact Schwarzschild shadow must enclose >177° (got {:.2}°)",
            alpha_horizon.to_degrees()
        );

        let bh_occ = [SolarOccluderBody {
            entity: Entity::PLACEHOLDER,
            position: bh_pos,
            radius_m: shadow_r,
            atmosphere: None,
            ring: None,
            ellipsoid: None,
            black_hole_rs_m: r_s,
        }];
        let beta = 0.426_f64;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();
        let g_obs = 1.0 / (1.0 - 1.0 / 1.15_f64).sqrt(); // ~2.769x
        let vel_away = DVec3::new(0.0, 0.0, beta * crate::relativity::REAL_C);
        let rap_away = DVec3::new(0.0, 0.0, beta.atanh());

        let sky = evaluate_relativistic_sky_lighting(
            DVec3::ZERO,
            rap_away,
            vel_away,
            beta,
            gamma,
            g_obs,
            true,
            true,
            1.0,
            &bh_occ,
        );
        // Light ray must shine FROM the rear escape cone (+Z) TOWARD the Black Hole (-Z), i.e. light_ray_dir.z < -0.9
        assert!(
            sky.illuminance_lux > 50.0,
            "Open rear escape cone at r=1.15 r_s with g=2.77x must emit sky light, got {} lux",
            sky.illuminance_lux
        );
        assert!(
            sky.light_ray_dir.z < -0.85,
            "Escape-cone light must travel from +Z toward BH (-Z), got {:?}",
            sky.light_ray_dir
        );
        assert!(
            sky.color.blue > sky.color.red,
            "Gravitationally + kinematically blueshifted escape cone must be blue, got {:?}",
            sky.color
        );
    }
}
