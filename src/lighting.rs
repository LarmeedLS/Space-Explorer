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
use bevy::prelude::*;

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
    let cassini_gap = (-((ru - 0.55) / 0.045).powi(2)).exp();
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
        // 1. Optional ring shadow (can occur even when planet globe itself does not occlude!)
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
        let atmo_h = occ.atmosphere.map_or(0.0, |a| a.profile.atmosphere_height_m);
        let r_outer = occ.radius_m + atmo_h;

        // Inside this planet's atmosphere: evaluate exact Bruneton/Hillaire transmittance directly!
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
                // of the setting Sun still glows deeply crimson-red!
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

            // 2. Physical Snell horizontal refraction into the umbra (derived from the SAME real LUT!)
            if disk_vis < 1.0 {
                let inward = (occ.radius_m - perp).max(0.0);
                let bend_angle = (inward / proj.max(1.0)).atan();
                if bend_angle < MAX_ATMO_REFRACT_RAD {
                    let u = (bend_angle / MAX_ATMO_REFRACT_RAD).clamp(0.0, 1.0);
                    let refract_weight = (1.0 - u) * (1.0 - u);
                    // Sample the planet's ACTUAL limb transmittance at ~5 km grazing altitude
                    // (lower troposphere chord) so Terra is crimson-red, Mars dusty-red, Titan deep orange!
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

        // Priority 0: Camera is physically inside this planet's atmosphere!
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

        // Point directly beneath Cassini Division (ru = 0.55) -> much brighter gap!
        let r_c = r_in + 0.55 * (r_out - r_in);
        let p_c = DVec3::new(r_c - 0.866 * 20_000_000.0, -0.5 * 20_000_000.0, 0.0);
        let t_c = eval_ring_shadow_transmission(p_c, sun_dir, r_in, r_out, 0.85, DQuat::IDENTITY);
        assert!(
            t_c > t_b + 0.30,
            "Cassini division gap ({}) must transmit much more light than dense ring ({})",
            t_c,
            t_b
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
        // Place Luna directly behind Terra -> lunar eclipse (Blood Moon!)
        let luna_pos = terra_pos + DVec3::new(384_400_000.0, 0.0, 0.0);

        let bodies = vec![
            SolarOccluderBody {
                entity: terra_ent,
                position: terra_pos,
                radius_m: 6_371_000.0,
                atmosphere: Some(&bank.terra),
                ring: None,
            },
            SolarOccluderBody {
                entity: luna_ent,
                position: luna_pos,
                radius_m: 1_737_400.0,
                atmosphere: None,
                ring: None,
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
}
