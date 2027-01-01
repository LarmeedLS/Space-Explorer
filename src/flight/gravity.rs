use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use crate::coords::{UniversalPosition, UniversalPositionResidual};
use crate::relativity::{RelativisticConfig, RelativisticKinematics, RelativisticState};

use super::{
    align_shuttle_to_surface, AutopilotMode, AutopilotPhase, CelestialFlightQuery, Shuttle,
    SimulationPause, SimulationStepState, TargetFlightQuery,
};

/// Lightweight stack-allocated snapshot of a gravitating celestial body for zero-allocation
/// relativistic gravity & adaptive symplectic Leapfrog / Gullstrand–Painlevé evaluation across arbitrary dynamic entities.
/// Carries both 106-bit Knuth TwoSum residuals (`pos_hi + pos_lo`) and optional analytical `KeplerOrbit`
/// (plus host-planet parent orbit for 2-level moon hierarchies like Phobos -> Mars or Io -> Jupiter) so
/// every Leapfrog substep evaluates the exact curved parent/moon position at `orbit_t_end - back_dt`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GravitatingSource {
    pub pos_hi: DVec3,
    pub pos_lo: DVec3,
    pub vel: DVec3,
    pub mass_kg: f64,
    pub radius_m: f64,
    pub kerr_spin: f64,
    pub spin_axis: DVec3,
    pub body_rot: DQuat,
    pub spin_rad_s: f64,
    pub harmonics: crate::celestial::GravityHarmonics,
    pub orbit: Option<crate::celestial::KeplerOrbit>,
    pub orbit_t_end: f64,
    pub orbit_pos_end: DVec3,
    pub parent_orbit: Option<crate::celestial::KeplerOrbit>,
    pub parent_orbit_pos_end: DVec3,
    pub parent_vel: DVec3,
}

impl GravitatingSource {
    /// Evaluates the exact 106-bit universal position `(hi, lo)` of this gravitating source at
    /// `t_sub = orbit_t_end - back_dt`:
    /// - When a `KeplerOrbit` is attached and orbital phase advance across `back_dt` is non-negligible
    ///   (or eccentricity is high, e.g., Star S2 `e = 0.885`), evaluates the exact curved Keplerian
    ///   displacement (including parent-planet curvature for 2-level moon hierarchies like Phobos/Io)
    ///   and applies it via 106-bit Knuth TwoSum (`add_compensated_dvec3`).
    /// - Otherwise uses 106-bit compensated linear velocity extrapolation (`pos - vel * back_dt`).
    #[inline]
    pub fn position_at_back_dt(&self, back_dt: f64) -> (DVec3, DVec3) {
        if back_dt == 0.0 {
            return (self.pos_hi, self.pos_lo);
        }
        if let Some(orbit) = self.orbit {
            if orbit.orbital_period_seconds > 0.0 {
                let d_mean_anom =
                    (std::f64::consts::TAU * back_dt.abs()) / orbit.orbital_period_seconds;
                if d_mean_anom >= 1e-6 || orbit.eccentricity >= 0.5 {
                    let t_sub = self.orbit_t_end - back_dt;
                    let mut delta = orbit.evaluate_position_at_time(t_sub) - self.orbit_pos_end;
                    if let Some(p_orbit) = self.parent_orbit {
                        if p_orbit.orbital_period_seconds > 0.0 {
                            delta += p_orbit.evaluate_position_at_time(t_sub)
                                - self.parent_orbit_pos_end;
                        }
                    } else if self.parent_vel.length_squared() > 0.0 {
                        delta -= self.parent_vel * back_dt;
                    }
                    let mut hi = self.pos_hi;
                    let mut lo = self.pos_lo;
                    crate::coords::add_compensated_dvec3(&mut hi, &mut lo, delta);
                    return (hi, lo);
                }
            }
        }
        let mut hi = self.pos_hi;
        let mut lo = self.pos_lo;
        if self.vel.length_squared() > 0.0 {
            crate::coords::add_compensated_dvec3(&mut hi, &mut lo, -self.vel * back_dt);
        }
        (hi, lo)
    }

    /// Constructs a `GravitatingSource` with precomputed `orbit_pos_end` / `parent_orbit_pos_end`
    /// so inner Leapfrog substep loops only evaluate `t_sub` once per substep.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn with_kepler_state(
        pos_hi: DVec3,
        pos_lo: DVec3,
        vel: DVec3,
        mass_kg: f64,
        radius_m: f64,
        kerr_spin: f64,
        spin_axis: DVec3,
        body_rot: DQuat,
        spin_rad_s: f64,
        harmonics: crate::celestial::GravityHarmonics,
        orbit: Option<crate::celestial::KeplerOrbit>,
        orbit_t_end: f64,
        parent_orbit: Option<crate::celestial::KeplerOrbit>,
        parent_vel: DVec3,
    ) -> Self {
        let orbit_pos_end = orbit
            .filter(|o| o.orbital_period_seconds > 0.0)
            .map(|o| o.evaluate_position_at_time(orbit_t_end))
            .unwrap_or(DVec3::ZERO);
        let parent_orbit_pos_end = parent_orbit
            .filter(|o| o.orbital_period_seconds > 0.0)
            .map(|o| o.evaluate_position_at_time(orbit_t_end))
            .unwrap_or(DVec3::ZERO);
        Self {
            pos_hi,
            pos_lo,
            vel,
            mass_kg,
            radius_m,
            kerr_spin,
            spin_axis,
            body_rot,
            spin_rad_s,
            harmonics,
            orbit,
            orbit_t_end,
            orbit_pos_end,
            parent_orbit,
            parent_orbit_pos_end,
            parent_vel,
        }
    }
}

/// Evaluates combined Paczyński–Wiita spherical gravity + rotating-frame non-spherical $J_2 / C_{22}$
/// quadrupole harmonics for `source` at `rel_to_body = body_pos_sync - ship_pos` and substep offset `back_dt`.
#[inline]
pub fn eval_source_gravity(rel_to_body: DVec3, s: &GravitatingSource, back_dt: f64, c: f64) -> DVec3 {
    let mut g = crate::relativity::paczynski_wiita_gravity(
        DVec3::ZERO,
        rel_to_body,
        s.mass_kg,
        s.radius_m,
        c,
    );
    if s.harmonics.is_active() {
        let q_sub = if s.spin_rad_s.abs() > 1e-12 && back_dt != 0.0 && s.spin_axis.length_squared() > 0.5 {
            DQuat::from_axis_angle(s.spin_axis.normalize(), -s.spin_rad_s * back_dt) * s.body_rot
        } else {
            s.body_rot
        };
        let q_norm = if q_sub.length_squared() > 0.5 {
            q_sub.normalize()
        } else {
            DQuat::IDENTITY
        };
        g += crate::relativity::non_spherical_gravity_harmonics(
            -rel_to_body,
            q_norm,
            s.mass_kg,
            s.harmonics.j2,
            s.harmonics.c22,
            s.harmonics.ref_radius_m,
            s.harmonics.brillouin_radius_m,
        );
    }
    g
}

/// Instantaneous gravitational acceleration, Schwarzschild emission redshift `g_emit`, and
/// orbital angular frequency sampled at a 106-bit universal spacetime position.
#[derive(Clone, Copy, Debug)]
pub struct GravFieldSample {
    pub accel: DVec3,
    pub min_g_emit: f64,
    pub max_omega: f64,
    pub min_r: f64,
}

/// Pure, zero-allocation gravitational field evaluator shared across all dynamic relativistic
/// entities (probes, NPC ships, ejecta). Computes exact Paczyński–Wiita gravity with 106-bit
/// compensated relative vectors, local Schwarzschild emission redshift `g_emit = sqrt(1 - r_s / r)`,
/// and maximum orbital angular frequency for adaptive symplectic substepping.
pub fn evaluate_gravitational_field_at(
    pos_hi: DVec3,
    pos_lo: DVec3,
    vel: DVec3,
    sources: &[GravitatingSource],
    back_dt: f64,
    c: f64,
) -> GravFieldSample {
    let mut accel = DVec3::ZERO;
    let mut min_g_emit = 1.0_f64;
    let mut max_omega = 0.0_f64;
    let mut min_r = f64::MAX;
    let inv_c2 = if c > 0.0 { 1.0 / (c * c) } else { 0.0 };

    for s in sources {
        if s.mass_kg <= 0.0 {
            continue;
        }
        let (body_pos_hi, body_pos_lo) = s.position_at_back_dt(back_dt);
        let rel_to_body = crate::coords::relative_pos_compensated_pair(
            body_pos_hi,
            body_pos_lo,
            pos_hi,
            pos_lo,
        );
        let r = rel_to_body.length();
        let g = eval_source_gravity(rel_to_body, s, back_dt, c);
        let g_mag = g.length();
        if g_mag > 1e-3 {
            let r_safe = r.max(1_000.0);
            min_r = min_r.min(r_safe);
            let v_rel_mag = (vel - s.vel).length().max(1_000.0);
            let omega_g = (g_mag / r_safe).sqrt();
            let omega_v = v_rel_mag / r_safe;
            let omega_a = g_mag / v_rel_mag;
            let omega_triaxial = if s.harmonics.c22.abs() > 1e-6
                && r_safe < crate::relativity::HARMONIC_GRAVITY_RANGE_MULT * s.harmonics.ref_radius_m
            {
                s.spin_rad_s.abs()
            } else {
                0.0
            };
            max_omega = max_omega.max(omega_g).max(omega_v).max(omega_a).max(omega_triaxial);
        }
        if inv_c2 > 0.0 && r > 1.0 {
            let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * s.mass_kg * inv_c2;
            if r_s > 0.0 {
                // Local Schwarzschild gravitational redshift factor g_emit = sqrt(1 - r_s / r)
                // Clamped at 1e-4 (γ_grav = 10,000) near r_s for weak-field fallback outside GP zones.
                let ratio = (r_s / r).min(1.0 - 1e-8);
                let g_emit = (1.0 - ratio).max(1e-8).sqrt();
                min_g_emit = min_g_emit.min(g_emit);
            }
        }
        accel += g;
    }

    GravFieldSample {
        accel,
        min_g_emit,
        max_omega,
        min_r,
    }
}

/// Integrates a single coordinate-time step `dt_coordinate` for any dynamic `RelativisticKinematics`
/// entity using:
/// 1. Optional relativistic proper thrust (`kin.proper_thrust_accel`)
/// 2. Adaptive multi-substep 2nd-order symplectic Drift-Kick-Drift Leapfrog (up to 2048 substeps
///    for tight compact-object orbits)
/// 3. 106-bit Knuth TwoSum position accumulation (`add_compensated_dvec3`)
/// 4. Exact combined SR + GR proper clock advancement (`dτ = dt_coord * g_emit / γ_sr`)
pub fn integrate_relativistic_kinematics_step(
    kin: &mut RelativisticKinematics,
    pos_hi: &mut DVec3,
    pos_lo: &mut DVec3,
    sources: &[GravitatingSource],
    dt_coordinate: f64,
    c: f64,
) {
    if dt_coordinate <= 0.0 || c <= 0.0 {
        return;
    }

    // 1. Sample initial gravitational field & local redshift g_emit
    let start_sample = if kin.affected_by_gravity && !sources.is_empty() {
        evaluate_gravitational_field_at(*pos_hi, *pos_lo, kin.velocity, sources, dt_coordinate, c)
    } else {
        GravFieldSample {
            accel: DVec3::ZERO,
            min_g_emit: 1.0,
            max_omega: 0.0,
            min_r: f64::MAX,
        }
    };
    let start_g_mag = start_sample.accel.length();
    kin.grav_redshift_factor = start_sample.min_g_emit.clamp(1e-4, 1.0);
    kin.grav_time_dilation = 1.0 / kin.grav_redshift_factor;
    kin.current_grav_accel = start_g_mag;

    // 2. Apply optional proper thrust over this entity's local proper time step dτ
    let has_thrust = kin.proper_thrust_accel.length_squared() > 1e-24;
    if has_thrust {
        let d_tau_entity = dt_coordinate * (kin.grav_redshift_factor / kin.gamma.max(1.0));
        kin.apply_proper_acceleration(kin.proper_thrust_accel, d_tau_entity, c);
    }

    // 2b. Strong-field Gullstrand–Painlevé / Kerr-Schild path for external dynamic entities
    //     within `r < 100 r_s` of a compact object (`r_s > 1 m`):
    //     - Circular orbits (`v_r_GP == 0`) evolve with exact Schwarzschild/Kerr GP geodesics (`dT = dt`).
    //     - Radially infalling probes approaching a Black Hole horizon (`radius_m <= r_s`) apply the exact
    //       Schwarzschild-to-Painlevé Jacobian `dT/dt = (1 - r_s/r) / (1 - r_s/r - sqrt(r_s/r) v_r/c)`
    //       so distant observers watch them slow down, freeze on `r = r_s`, and fade ruby-red (`g_emit -> 0`).
    if kin.affected_by_gravity && !has_thrust && !sources.is_empty() {
        let mut gp_source: Option<(GravitatingSource, f64, DVec3, f64)> = None;
        for &s in sources {
            if s.mass_kg <= 0.0 {
                continue;
            }
            let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * s.mass_kg / (c * c);
            if r_s <= 1.0 {
                continue;
            }
            let (body_pos_start_hi, body_pos_start_lo) = s.position_at_back_dt(dt_coordinate);
            let rel_from_body = -crate::coords::relative_pos_compensated_pair(
                body_pos_start_hi,
                body_pos_start_lo,
                *pos_hi,
                *pos_lo,
            );
            let dist = rel_from_body.length();
            if dist > 1.0
                && dist < crate::relativity::GP_STRONG_FIELD_RS_MULT * r_s
                && (s.radius_m <= r_s || dist > s.radius_m)
            {
                let ratio = dist / r_s;
                if gp_source.as_ref().map_or(true, |prev| ratio < prev.3) {
                    gp_source = Some((s, r_s, rel_from_body, ratio));
                }
            }
        }

        if let Some((src, r_s, rel_from_body, _)) = gp_source {
            let spin_axis = if src.spin_axis.length_squared() > 0.5 {
                src.spin_axis.normalize()
            } else {
                DVec3::Y
            };
            let v_river = crate::relativity::gp_river_velocity(
                rel_from_body,
                r_s,
                src.kerr_spin,
                spin_axis,
                c,
            );
            let v_coord_rel = kin.velocity - src.vel;
            let raw_v_loc = v_coord_rel - v_river;
            let u_loc = if raw_v_loc.length() < 0.999_999 * c {
                let rap_loc = crate::relativity::rapidity_from_velocity(raw_v_loc, c);
                crate::relativity::rapidity_to_u_loc(rap_loc, c)
            } else {
                let rap_loc = crate::relativity::exact_relative_rapidity(
                    kin.rapidity,
                    kin.velocity,
                    kin.beta,
                    kin.gamma,
                    src.vel + v_river,
                    c,
                );
                crate::relativity::rapidity_to_u_loc(rap_loc, c)
            };

            let r_now = rel_from_body.length().max(r_s * crate::relativity::GP_CORE_CUTOFF_RS);
            let r_hat = rel_from_body / r_now;
            let v_r_gp = v_coord_rel.dot(r_hat);
            let is_bh = src.radius_m <= r_s * 1.01;
            let dt_gp = if is_bh && r_now > r_s {
                dt_coordinate * crate::relativity::gp_dt_over_schwarzschild_dt(r_now, r_s, v_r_gp, c)
            } else {
                dt_coordinate
            };

            let omega_ang = (rel_from_body.cross(v_coord_rel).length() / (r_now * r_now))
                .max((v_coord_rel.length() / r_now) * 0.5);
            let dr_sub = (v_coord_rel.length() * dt_gp / (0.02 * r_now)).ceil();
            let ang_sub = (omega_ang * dt_gp / 0.04).ceil();
            let substeps = dr_sub.max(ang_sub).clamp(1.0, 2048.0) as usize;

            // Body-relative 106-bit coordinates at start of step
            let (body_pos_start_hi, body_pos_start_lo) = src.position_at_back_dt(dt_coordinate);
            let rel_hi = *pos_hi - body_pos_start_hi;
            let rel_lo = *pos_lo - body_pos_start_lo;
            let (new_rel_hi, new_rel_lo, new_u_loc, _) = crate::relativity::gp_step_rk4(
                rel_hi,
                rel_lo,
                u_loc,
                r_s,
                src.kerr_spin,
                spin_axis,
                c,
                dt_gp,
                substeps,
                is_bh,
            );

            // Prevent distant-observer Schwarzschild coordinate step from overshooting inside `r_s`
            let mut final_rel_hi = new_rel_hi;
            let mut final_rel_lo = new_rel_lo;
            let new_rel = final_rel_hi + final_rel_lo;
            let mut new_r = new_rel.length().max(1.0);
            if is_bh && r_now > r_s && new_r <= r_s * 1.000_1 {
                let clamp_r = r_s * 1.000_1;
                let dir_out = if new_r > 1e-3 { new_rel / new_r } else { r_hat };
                final_rel_hi = dir_out * clamp_r;
                final_rel_lo = DVec3::ZERO;
                new_r = clamp_r;
            }

            // Reconstruct 106-bit universal position at end of step (src.pos_hi + src.pos_lo is already at t + dt_coordinate)
            *pos_hi = src.pos_hi;
            *pos_lo = src.pos_lo;
            crate::coords::add_compensated_dvec3(pos_hi, pos_lo, final_rel_hi);
            crate::coords::add_compensated_dvec3(pos_hi, pos_lo, final_rel_lo);

            let v_river_new = crate::relativity::gp_river_velocity(
                final_rel_hi + final_rel_lo,
                r_s,
                src.kerr_spin,
                spin_axis,
                c,
            );
            let v_loc_new = crate::relativity::u_loc_to_v_loc(new_u_loc, c);
            let v_coord_new = v_loc_new + v_river_new;
            let v_world_new = src.vel + v_coord_new;
            if v_world_new.length() < 0.999_999 * c {
                kin.rapidity = crate::relativity::rapidity_from_velocity(v_world_new, c);
            } else {
                kin.rapidity = crate::relativity::u_loc_to_rapidity(new_u_loc, c);
            }
            kin.update_from_rapidity(c);

            let ratio = (r_s / new_r).min(1.0 - 1e-8);
            let g_emit = (1.0 - ratio).max(1e-8).sqrt();
            kin.grav_redshift_factor = g_emit.clamp(1e-4, 1.0);
            kin.grav_time_dilation = 1.0 / kin.grav_redshift_factor;
            kin.current_grav_accel =
                (crate::relativity::GRAVITATIONAL_CONSTANT * src.mass_kg) / (new_r * new_r);
            let gamma_loc_new = (1.0 + new_u_loc.length_squared() / (c * c)).sqrt();
            kin.proper_time += dt_gp / gamma_loc_new.max(1.0);
            return;
        }
    }

    // 3. Adaptive symplectic Drift-Kick-Drift Leapfrog (free-fall) or single-step integration (powered)
    let use_leapfrog = kin.affected_by_gravity && !has_thrust && !sources.is_empty();
    let substeps: usize = if use_leapfrog && start_g_mag > 1e-3 && start_sample.min_r < f64::MAX {
        ((start_sample.max_omega * dt_coordinate) / 0.04)
            .ceil()
            .clamp(1.0, 2048.0) as usize
    } else {
        1
    };

    if use_leapfrog {
        let sub_dt = dt_coordinate / (substeps as f64);
        let sub_half = 0.5 * sub_dt;
        let mut last_sample = start_sample;
        for step_i in 0..substeps {
            crate::coords::add_compensated_dvec3(pos_hi, pos_lo, kin.velocity * sub_half);
            let mid_back_dt = dt_coordinate - ((step_i as f64) + 0.5) * sub_dt;
            let sample =
                evaluate_gravitational_field_at(*pos_hi, *pos_lo, kin.velocity, sources, mid_back_dt, c);
            last_sample = sample;
            if sample.accel.length_squared() > 1e-12 {
                kin.rapidity = crate::relativity::integrate_relativistic_acceleration(
                    kin.rapidity,
                    sample.accel,
                    sub_dt,
                    c,
                );
                kin.update_from_rapidity(c);
            }
            crate::coords::add_compensated_dvec3(pos_hi, pos_lo, kin.velocity * sub_half);
            kin.grav_redshift_factor = sample.min_g_emit.clamp(1e-4, 1.0);
            kin.grav_time_dilation = 1.0 / kin.grav_redshift_factor;
            kin.advance_proper_clock(sub_dt);
        }
        kin.current_grav_accel = last_sample.accel.length();
    } else {
        if kin.affected_by_gravity && start_sample.accel.length_squared() > 1e-12 {
            kin.rapidity = crate::relativity::integrate_relativistic_acceleration(
                kin.rapidity,
                start_sample.accel,
                dt_coordinate,
                c,
            );
            kin.update_from_rapidity(c);
        }
        crate::coords::add_compensated_dvec3(pos_hi, pos_lo, kin.velocity * dt_coordinate);
        kin.advance_proper_clock(dt_coordinate);
    }
}

/// Shared ECS dynamics system that integrates every non-player dynamic `RelativisticKinematics`
/// entity (probes, NPC ships, relativistic ejecta) using the exact same adaptive symplectic Leapfrog,
/// 106-bit TwoSum precision, and SR+GR proper-clock math as the player shuttle, then keeps
/// `BodyVelocity` automatically synchronized for optics, floating origin, targeting, and radar.
///
/// Zero-cost early return (< 5 ns) when no external dynamic relativistic entities are present.
pub fn relativistic_kinematics_system(
    pause: Res<SimulationPause>,
    config: Res<RelativisticConfig>,
    step_state: Option<Res<SimulationStepState>>,
    epoch: Option<Res<crate::ephemeris::RealTimeEpoch>>,
    shuttle_clock_query: Query<&RelativisticState, With<Shuttle>>,
    gravitating_query: Query<
        (
            Entity,
            &UniversalPosition,
            Option<&UniversalPositionResidual>,
            &crate::celestial::CelestialBody,
            Option<&crate::celestial::BodyVelocity>,
            Option<&crate::raytrace::GravitatingCompactObject>,
            Option<&Transform>,
            Option<&crate::celestial::AxialRotation>,
            Option<&crate::celestial::GravityHarmonics>,
            Option<&crate::celestial::KeplerOrbit>,
        ),
        Without<RelativisticKinematics>,
    >,
    mut dyn_query: Query<
        (
            &mut RelativisticKinematics,
            &mut UniversalPosition,
            Option<&mut UniversalPositionResidual>,
            Option<&mut crate::celestial::BodyVelocity>,
        ),
        (Without<Shuttle>, Without<crate::celestial::KeplerOrbit>),
    >,
) {
    if pause.0 || dyn_query.is_empty() {
        return;
    }
    let dt_coordinate = step_state.as_ref().map(|s| s.dt_coordinate).unwrap_or(0.0);
    if dt_coordinate <= 0.0 {
        return;
    }

    let epoch_offset = epoch.as_ref().map(|e| e.orbit_epoch_offset_secs).unwrap_or(0.0);
    let orbit_t_end = shuttle_clock_query
        .get_single()
        .map(|rs| rs.coordinate_time + epoch_offset)
        .unwrap_or(epoch_offset);

    // Collect gravitating celestial sources once into a stack buffer (zero heap allocation)
    let mut sources_buf = [GravitatingSource::default(); 64];
    let mut source_count = 0usize;
    for (
        _ent,
        upos,
        res_opt,
        body,
        vel_opt,
        compact_opt,
        tf_opt,
        rot_opt,
        harm_opt,
        orbit_opt,
    ) in gravitating_query.iter()
    {
        if body.mass_kg <= 0.0 || source_count >= sources_buf.len() {
            continue;
        }
        let kerr_spin = compact_opt.map(|co| co.kerr_spin).unwrap_or(0.0);
        let body_rot = tf_opt
            .map(|tf| tf.rotation.as_dquat().normalize())
            .unwrap_or(DQuat::IDENTITY);
        let spin_axis = (body_rot * DVec3::Y).normalize_or_zero();
        let spin_axis = if spin_axis.length_squared() > 0.5 {
            spin_axis
        } else {
            DVec3::Y
        };
        let spin_rad_s = rot_opt.map(|r| r.speed_rad_per_sec as f64).unwrap_or(0.0);
        let (parent_orbit, parent_vel) = orbit_opt
            .and_then(|o| o.parent)
            .and_then(|p_ent| gravitating_query.get(p_ent).ok())
            .map(|(_, _, _, _, p_vel, _, _, _, _, p_orb)| {
                (p_orb.copied(), p_vel.map(|v| v.0).unwrap_or(DVec3::ZERO))
            })
            .unwrap_or((None, DVec3::ZERO));
        sources_buf[source_count] = GravitatingSource::with_kepler_state(
            upos.0,
            res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO),
            vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO),
            body.mass_kg,
            body.physical_radius,
            kerr_spin,
            spin_axis,
            body_rot,
            spin_rad_s,
            harm_opt.copied().unwrap_or_default(),
            orbit_opt.copied(),
            orbit_t_end,
            parent_orbit,
            parent_vel,
        );
        source_count += 1;
    }
    let sources = &sources_buf[..source_count];

    for (mut kin, mut upos, res_opt, vel_opt) in dyn_query.iter_mut() {
        let mut pos_lo = res_opt.as_ref().map(|r| r.0).unwrap_or(DVec3::ZERO);
        integrate_relativistic_kinematics_step(
            &mut kin,
            &mut upos.0,
            &mut pos_lo,
            sources,
            dt_coordinate,
            config.c,
        );
        if let Some(mut res) = res_opt {
            res.0 = pos_lo;
        }
        if let Some(mut bvel) = vel_opt {
            bvel.0 = kin.velocity;
        }
    }
}

/// Ground contact elevation offset for the Federal Corvette airframe:
/// The 3D model spans 27.9m in height, with landing skids positioned 13.95m below the center.
pub const SHUTTLE_BELLY_CLEARANCE: f64 = 13.95;

/// Integrates General Relativistic gravity & 106-bit Knuth TwoSum position updates:
/// - Inside strong-field compact-object zones (`r < 100 r_s`, `r_s > 1 m`): exact horizon-penetrating
///   **Gullstrand–Painlevé / Kerr-Schild ("River Model") RK4 integrator** with zero coordinate
///   singularity at `r = r_s`, genuine Event Horizon trapping (`r < r_s`), and Kerr Lense–Thirring
///   azimuthal frame dragging.
/// - Outside strong-field zones (Solar System, planets, moons, interstellar space): Paczyński–Wiita
///   pseudo-Newtonian gravity with adaptive 2nd-order symplectic Drift-Kick-Drift Leapfrog substepping.
/// - Also handles `OrbitInsert` radial station-keeping and landed surface lock.
/// Drives proportional hover / retro-brake thruster visuals (`rcs_linear`, which also engages the
/// twin main engines when tail-down) and updates `current_proper_accel` whenever `[X]` dampers
/// actively hold position against gravity or arrest velocity.
fn apply_hover_and_brake_thruster_visuals(
    shuttle: &mut Shuttle,
    transform: &Transform,
    anti_grav_accel_world: DVec3,
    brake_vel_accel_world: DVec3,
    user_active_thrust: bool,
) {
    let total_thrust_world = anti_grav_accel_world + brake_vel_accel_world;
    let a_mag = total_thrust_world.length();
    if a_mag <= 0.25 {
        return;
    }
    if !user_active_thrust {
        shuttle.current_proper_accel = shuttle.current_proper_accel.max(a_mag);
    }
    let thrust_dir_world = (total_thrust_world / a_mag).as_vec3();
    let local_dir = transform.rotation.inverse() * thrust_dir_world;
    // Scale thruster plume intensity with proper acceleration: gentle puffs over Terra (~9.8 m/s² -> 0.31),
    // medium jets over Jupiter (~25 m/s² -> 0.49), full blast over Sol / Neutron Stars / Black Holes.
    let strength = (((a_mag as f32) / 5.0).sqrt() * 0.22).clamp(0.18, 1.0);
    shuttle.rcs_linear = (shuttle.rcs_linear + local_dir * strength)
        .clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_gravity_and_position_integration(
    shuttle: &mut Shuttle,
    rel_state: &mut RelativisticState,
    upos: &mut UniversalPosition,
    transform: &mut Transform,
    config: &RelativisticConfig,
    nav: &crate::navigation::NavigationComputer,
    target_query: &TargetFlightQuery,
    celestial_query: &CelestialFlightQuery,
    user_active_thrust: bool,
    d_tau: f64,
    dt_coordinate: f64,
    orbit_t_end: f64,
    dt_real_wall: f32,
) {
    let in_guided_autopilot = matches!(
        shuttle.autopilot_mode,
        AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
    );

    // Helper to resolve parent Keplerian orbit & velocity for 2-level moon hierarchies (e.g. Phobos -> Mars)
    let resolve_parent_orbit = |orbit_opt: Option<&crate::celestial::KeplerOrbit>| {
        orbit_opt
            .and_then(|o| o.parent)
            .and_then(|p_ent| celestial_query.get(p_ent).ok())
            .map(|(_, _, _, p_vel, _, _, _, p_orb, _, _, _)| {
                (p_orb.copied(), p_vel.map(|v| v.0).unwrap_or(DVec3::ZERO))
            })
            .unwrap_or((None, DVec3::ZERO))
    };

    // --- STRONG-FIELD GULLSTRAND–PAINLEVÉ / KERR–SCHILD RIVER MODEL (`r < 100 r_s`) ---
    if shuttle.landed_body.is_none() && !in_guided_autopilot && dt_coordinate > 0.0 {
        let mut gp_candidate: Option<(Entity, DVec3, DVec3, DVec3, f64, f64, f64, f64, DVec3, bool, f64)> =
            None;
        for (b_ent, body_upos, body, body_vel_opt, _, b_tf_opt, _, _, compact_opt, _, b_res_opt) in
            celestial_query.iter()
        {
            if body.mass_kg <= 0.0 {
                continue;
            }
            if compact_opt.map(|co| co.kind) == Some(crate::gr::CompactObjectKind::Wormhole) {
                continue;
            }
            let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * body.mass_kg
                / (config.c * config.c);
            if r_s <= 1.0 {
                continue;
            }
            let b_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
            let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let mut body_pos_start_hi = body_upos.0;
            let mut body_pos_start_lo = b_lo;
            if b_vel.length_squared() > 0.0 {
                crate::coords::add_compensated_dvec3(
                    &mut body_pos_start_hi,
                    &mut body_pos_start_lo,
                    -b_vel * dt_coordinate,
                );
            }
            let rel_from_body = -crate::coords::relative_pos_compensated_pair(
                body_pos_start_hi,
                body_pos_start_lo,
                upos.0,
                shuttle.position_residual,
            );
            let dist = rel_from_body.length();
            let eff_is_bh = compact_opt
                .map(|co| co.kind == crate::gr::CompactObjectKind::BlackHole)
                .unwrap_or(false)
                || r_s >= body.physical_radius;
            // Solid non-collapsed stars/planets keep normal crust collisions inside `physical_radius`
            if !eff_is_bh && dist <= body.physical_radius {
                continue;
            }
            let limit_mult = if shuttle.gp_active_body == Some(b_ent) {
                crate::relativity::GP_HYSTERESIS_EXIT_RS_MULT
            } else {
                crate::relativity::GP_STRONG_FIELD_RS_MULT
            };
            let ratio = dist / r_s;
            if ratio < limit_mult {
                if gp_candidate.as_ref().map_or(true, |prev| ratio < prev.10) {
                    let kerr_spin = compact_opt.map(|co| co.kerr_spin).unwrap_or(0.0);
                    let spin_axis = b_tf_opt
                        .map(|tf| (tf.rotation * Vec3::Y).as_dvec3().normalize_or_zero())
                        .filter(|v| v.length_squared() > 0.5)
                        .unwrap_or(DVec3::Y);
                    gp_candidate = Some((
                        b_ent,
                        body_upos.0,
                        b_lo,
                        b_vel,
                        body.mass_kg,
                        body.physical_radius,
                        r_s,
                        kerr_spin,
                        spin_axis,
                        eff_is_bh,
                        ratio,
                    ));
                }
            }
        }

        if let Some((
            gp_ent,
            body_pos_end,
            body_pos_end_lo,
            body_vel,
            mass_kg,
            _phys_r,
            r_s,
            kerr_spin,
            spin_axis,
            eff_is_bh,
            _ratio,
        )) = gp_candidate
        {
            let mut body_pos_start_hi = body_pos_end;
            let mut body_pos_start_lo = body_pos_end_lo;
            if body_vel.length_squared() > 0.0 {
                crate::coords::add_compensated_dvec3(
                    &mut body_pos_start_hi,
                    &mut body_pos_start_lo,
                    -body_vel * dt_coordinate,
                );
            }
            let rel_hi_start = upos.0 - body_pos_start_hi;
            let rel_lo_start = shuttle.position_residual - body_pos_start_lo;
            let rel_start = rel_hi_start + rel_lo_start;
            let r_start = rel_start.length().max(r_s * crate::relativity::GP_CORE_CUTOFF_RS);
            let v_river_start = crate::relativity::gp_river_velocity(
                rel_start, r_s, kerr_spin, spin_axis, config.c,
            );

            // Seamless entry into GP chart: exact Lorentz inverse of `gp_compose_observed_rapidity`
            // so `beta` and `gamma` have zero jump across `r = 100 r_s` at any relativistic speed.
            if shuttle.gp_active_body != Some(gp_ent) {
                shuttle.gp_local_rapidity = crate::relativity::gp_decompose_observed_rapidity(
                    rel_state.rapidity,
                    v_river_start,
                    body_vel,
                    config.c,
                );
                shuttle.gp_active_body = Some(gp_ent);
                shuttle.gp_singularity_warning = false;
            }

            let mut u_loc = crate::relativity::rapidity_to_u_loc(shuttle.gp_local_rapidity, config.c);
            let mut v_loc = crate::relativity::u_loc_to_v_loc(u_loc, config.c);
            let mut hovered_by_dampers = false;
            let mut saturated_brake_accel = DVec3::ZERO;

            // Singularity-free finite-thrust Emergency Retro-Brake `[X]` in Gullstrand–Painlevé spacetime:
            // - Every ship has a finite maximum damper proper acceleration `a_damper_max` (scaling with
            //   surface gravity & boost authority).
            // - Hovering at constant radius requires `a_hover = g_newton / sqrt(1 - β_eq²)` which is
            //   satisfiable whenever `1 - β_eq² > (g_newton / a_damper_max)²` (zero division, zero `atanh(>=1)`):
            //   - Outside the Kerr ergosphere: holds full static hover (`v_coord -> 0`).
            //   - Inside the Kerr ergosphere: blends smoothly into minimum-thrust ZAMO co-rotation (`v_coord -> v_lt`).
            // - Once gravity exceeds `a_damper_max` (very close to, right at, AND inside the Event Horizon):
            //   instead of an abrupt cutoff or silent free-fall, the dampers smoothly saturate at `100%`
            //   (`a_damper_max`) outward against infall via exact RK4 (`du_loc/dT = a_∥ + a_⊥/γ - (∇v_river)^T u_loc`),
            //   reporting exact `ACCEL = a_damper_max` matching the roaring thrusters while the superluminal
            //   river (`|v_river| >= c > |v_loc|`) continues sweeping the ship smoothly across and inside `r_s`.
            if shuttle.braking_active {
                let brake_factor = (-4.0 * d_tau).exp();
                let r_hat_start = rel_start / rel_start.length().max(1.0);
                let v_rad_comp = v_river_start.dot(r_hat_start) * r_hat_start;
                let v_lt_comp = v_river_start - v_rad_comp;
                let g_newton_start =
                    (crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg) / (r_start * r_start).max(1.0);
                let g_horizon = (crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg)
                    / (r_s * r_s).max(1.0);
                let boost_scale = (shuttle.boost_accel_m_s2 / 25_000_000.0).clamp(1.0, 20.0);
                let gamma_damper_cap = 141.4 * boost_scale;
                let a_damper_max = (g_horizon * gamma_damper_cap).max(shuttle.boost_accel_m_s2 * 20.0);

                if !shuttle.brake_to_universal {
                    let v_river_beta = v_river_start.length() / config.c.max(1.0);
                    let zamo_u = ((v_river_beta - 0.985) / (0.998 - 0.985)).clamp(0.0, 1.0);
                    let zamo_t = zamo_u * zamo_u * (3.0 - 2.0 * zamo_u);
                    let v_coord_target = v_lt_comp * zamo_t;
                    let v_eq = v_coord_target - v_river_start;
                    let beta_eq_sq = v_eq.length_squared() / (config.c * config.c).max(1.0);
                    let g_ratio = g_newton_start / a_damper_max.max(1.0);
                    let hover_margin = 1.0 - beta_eq_sq - g_ratio * g_ratio;
                    let v_coord_now = v_loc + v_river_start;
                    let v_excess = v_coord_now - v_coord_target;

                    if hover_margin > 0.0 {
                        let max_beta_hover = (1.0 - g_ratio * g_ratio)
                            .max(0.0)
                            .sqrt()
                            .min(0.999_999);
                        let v_coord_new = v_coord_target + v_excess * brake_factor;
                        let mut v_loc_new = v_coord_new - v_river_start;
                        let v_loc_limit = max_beta_hover * config.c;
                        if v_loc_new.length() > v_loc_limit {
                            v_loc_new = v_loc_new.normalize() * v_loc_limit;
                        }
                        shuttle.gp_local_rapidity =
                            crate::relativity::rapidity_from_velocity(v_loc_new, config.c);
                        u_loc = crate::relativity::rapidity_to_u_loc(shuttle.gp_local_rapidity, config.c);
                        v_loc = crate::relativity::u_loc_to_v_loc(u_loc, config.c);
                        hovered_by_dampers = true;

                        // Drive realistic outward hover thrusters & proper acceleration readout (`γ_loc * GM/r²`)
                        let gamma_loc_hover = shuttle.gp_local_rapidity.length().cosh().max(1.0);
                        let anti_grav_world = r_hat_start * (g_newton_start * gamma_loc_hover);
                        let brake_vel_world = -v_excess * (4.0 * gamma_loc_hover);
                        let mut total_world = anti_grav_world + brake_vel_world;
                        if total_world.length() > a_damper_max {
                            total_world = total_world.normalize() * a_damper_max;
                        }
                        apply_hover_and_brake_thruster_visuals(
                            shuttle,
                            transform,
                            total_world,
                            DVec3::ZERO,
                            user_active_thrust,
                        );
                    } else {
                        // Saturated full-power damper thrust (near, at, and inside the Event Horizon):
                        // completely smooth & singularity-free — gravity smoothly overtakes `a_damper_max`.
                        let gamma_loc_now =
                            (1.0 + u_loc.length_squared() / (config.c * config.c).max(1.0)).sqrt();
                        let desired_pull =
                            r_hat_start * (g_newton_start * gamma_loc_now) - v_excess * (4.0 * gamma_loc_now);
                        let brake_dir = if desired_pull.length_squared() > 1e-12 {
                            desired_pull.normalize()
                        } else {
                            r_hat_start
                        };
                        saturated_brake_accel = brake_dir * a_damper_max;
                        apply_hover_and_brake_thruster_visuals(
                            shuttle,
                            transform,
                            saturated_brake_accel,
                            DVec3::ZERO,
                            user_active_thrust,
                        );
                    }
                } else {
                    // Shift + X (Universal frame brake in GP chart): smoothly arrest local rapidity
                    // and drive thruster visuals strictly proportional to actual deceleration applied.
                    let old_rap = shuttle.gp_local_rapidity;
                    let new_rap = old_rap * brake_factor;
                    let delta_rap = new_rap - old_rap;
                    shuttle.gp_local_rapidity = new_rap;
                    u_loc = crate::relativity::rapidity_to_u_loc(shuttle.gp_local_rapidity, config.c);
                    v_loc = crate::relativity::u_loc_to_v_loc(u_loc, config.c);
                    if d_tau > 1e-9 && delta_rap.length() > 1e-9 {
                        let a_local_world = delta_rap * (config.c / d_tau);
                        apply_hover_and_brake_thruster_visuals(
                            shuttle,
                            transform,
                            DVec3::ZERO,
                            a_local_world,
                            user_active_thrust,
                        );
                    }
                }
            }

            let (new_rel_hi, new_rel_lo, new_u_loc, hit_core) = if hovered_by_dampers {
                let v_coord_hover = v_loc + v_river_start;
                let r_hat_s = rel_start / rel_start.length().max(1.0);
                let v_rad_c = v_coord_hover.dot(r_hat_s);
                let v_tan_c = v_coord_hover - r_hat_s * v_rad_c;
                let omega_arc = rel_start.cross(v_tan_c) / (r_start * r_start).max(1.0);
                let arc_angle = omega_arc.length() * dt_coordinate;
                if arc_angle > 1e-12 {
                    // Exact circular-arc co-rotation in Kerr ergosphere: holds constant radius with
                    // zero straight-line centrifugal drift and co-rotates `v_loc` into the new `r̂`.
                    let arc_q = DQuat::from_axis_angle(omega_arc.normalize(), arc_angle);
                    let mut r_hi = arc_q * rel_hi_start;
                    let mut r_lo = arc_q * rel_lo_start;
                    let r_hat_rot = arc_q * r_hat_s;
                    crate::coords::add_compensated_dvec3(
                        &mut r_hi,
                        &mut r_lo,
                        r_hat_rot * (v_rad_c * dt_coordinate),
                    );
                    let rel_end = r_hi + r_lo;
                    let v_river_end = crate::relativity::gp_river_velocity(
                        rel_end, r_s, kerr_spin, spin_axis, config.c,
                    );
                    let v_coord_rot = arc_q * v_coord_hover;
                    let mut v_loc_end = v_coord_rot - v_river_end;
                    if v_loc_end.length() >= 0.999_999 * config.c {
                        v_loc_end = v_loc_end.normalize() * (0.999_999 * config.c);
                    }
                    let u_loc_end = crate::relativity::rapidity_to_u_loc(
                        crate::relativity::rapidity_from_velocity(v_loc_end, config.c),
                        config.c,
                    );
                    (r_hi, r_lo, u_loc_end, false)
                } else {
                    let mut r_hi = rel_hi_start;
                    let mut r_lo = rel_lo_start;
                    crate::coords::add_compensated_dvec3(
                        &mut r_hi,
                        &mut r_lo,
                        v_coord_hover * dt_coordinate,
                    );
                    (r_hi, r_lo, u_loc, false)
                }
            } else {
                // Weak-field tidal perturbation from any secondary bodies (e.g., Star S2 near Sgr A*)
                let mut ext_accel = DVec3::ZERO;
                for (other_ent, o_upos, o_body, o_vel_opt, _, _, _, o_orb_opt, _, _, o_res_opt) in
                    celestial_query.iter()
                {
                    if other_ent == gp_ent || o_body.mass_kg <= 0.0 {
                        continue;
                    }
                    let o_vel = o_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                    let (p_orb, p_vel) = resolve_parent_orbit(o_orb_opt);
                    let o_src = GravitatingSource::with_kepler_state(
                        o_upos.0,
                        o_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO),
                        o_vel,
                        o_body.mass_kg,
                        o_body.physical_radius,
                        0.0,
                        DVec3::Y,
                        DQuat::IDENTITY,
                        0.0,
                        crate::celestial::GravityHarmonics::default(),
                        o_orb_opt.copied(),
                        orbit_t_end,
                        p_orb,
                        p_vel,
                    );
                    let (o_pos_hi, o_pos_lo) = o_src.position_at_back_dt(0.5 * dt_coordinate);
                    let rel_o = crate::coords::relative_pos_compensated_pair(
                        o_pos_hi,
                        o_pos_lo,
                        upos.0,
                        shuttle.position_residual,
                    );
                    ext_accel += crate::relativity::paczynski_wiita_gravity(
                        DVec3::ZERO,
                        rel_o,
                        o_body.mass_kg,
                        o_body.physical_radius,
                        config.c,
                    );
                }
                if ext_accel.length_squared() > 1e-18 {
                    u_loc += ext_accel * dt_coordinate;
                }

                let v_coord_start = v_loc + v_river_start;
                let omega_ang = (rel_start.cross(v_coord_start).length() / (r_start * r_start))
                    .max((v_coord_start.length() / r_start) * 0.5);
                let dr_sub = (v_coord_start.length() * dt_coordinate / (0.02 * r_start)).ceil();
                let ang_sub = (omega_ang * dt_coordinate / 0.04).ceil();
                let acc_sub = (saturated_brake_accel.length() * dt_coordinate
                    / (0.25 * config.c).max(1.0))
                    .ceil();
                let substeps = dr_sub.max(ang_sub).max(acc_sub).clamp(1.0, 2048.0) as usize;

                crate::relativity::gp_step_rk4_with_proper_accel(
                    rel_hi_start,
                    rel_lo_start,
                    u_loc,
                    saturated_brake_accel,
                    r_s,
                    kerr_spin,
                    spin_axis,
                    config.c,
                    dt_coordinate,
                    substeps,
                    eff_is_bh,
                )
            };

            // Reconstruct exact 106-bit universal position at end of step
            upos.0 = body_pos_end;
            shuttle.position_residual = body_pos_end_lo;
            crate::coords::add_compensated_dvec3(&mut upos.0, &mut shuttle.position_residual, new_rel_hi);
            crate::coords::add_compensated_dvec3(&mut upos.0, &mut shuttle.position_residual, new_rel_lo);

            let new_rel = new_rel_hi + new_rel_lo;
            let new_r = new_rel.length().max(r_s * crate::relativity::GP_CORE_CUTOFF_RS);
            shuttle.gp_local_rapidity = crate::relativity::u_loc_to_rapidity(new_u_loc, config.c);
            let v_loc_new = crate::relativity::u_loc_to_v_loc(new_u_loc, config.c);
            let v_river_new = crate::relativity::gp_river_velocity(
                new_rel, r_s, kerr_spin, spin_axis, config.c,
            );
            let v_coord_rel_new = v_loc_new + v_river_new;
            shuttle.gp_coord_velocity = v_coord_rel_new;
            shuttle.gp_singularity_warning = hit_core || (eff_is_bh && new_r <= r_s * 0.05);
            let g_newton_new =
                (crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg) / (new_r * new_r);
            let grav_gamma_hover = if eff_is_bh && new_r <= r_s {
                1_000.0
            } else {
                crate::gr::gravitational_time_dilation(new_r, r_s)
            };
            shuttle.current_grav_accel = g_newton_new * grav_gamma_hover;

            // Synchronize `rel_state` continuously across BOTH coasting and `[X]` braking (zero snap):
            // - At the singularity core floor (`hit_core == true`), locks cleanly to `0`.
            // - Outside the Kerr ergosphere (`|v_river| <= 0.92 c`), uses exact 3D Lorentz composition
            //   (`ζ_loc ⊕ v_river_eff ⊕ v_body`) so entry/exit at `100 r_s` and high-γ passes are seamless.
            // - Near/inside the ergosphere (`|v_river| > 0.92 c`) whenever `v_coord` is subluminal
            //   (`< 0.96 c`), smoothly blends into exact `v_coord_rel_new ⊕ body_vel` for BOTH free-fall
            //   coasting and `[X]` hovering so pressing/releasing `[X]` never causes a velocity jump and
            //   HUD `SPEED` / `RADIAL` always matches the true motion (`d(ALT)/dt`).
            if hit_core {
                rel_state.rapidity = DVec3::ZERO;
            } else {
                let rap_lorentz = crate::relativity::gp_compose_observed_rapidity(
                    shuttle.gp_local_rapidity,
                    v_river_new,
                    body_vel,
                    config.c,
                );
                let v_river_beta_new = v_river_new.length() / config.c.max(1.0);
                let v_coord_beta_new = v_coord_rel_new.length() / config.c.max(1.0);
                let ergo_u = ((v_river_beta_new - 0.92) / (0.99 - 0.92)).clamp(0.0, 1.0);
                let ergo_w = ergo_u * ergo_u * (3.0 - 2.0 * ergo_u);
                let sub_u = ((0.96 - v_coord_beta_new) / (0.96 - 0.85)).clamp(0.0, 1.0);
                let sub_w = sub_u * sub_u * (3.0 - 2.0 * sub_u);
                let blend_w = ergo_w * sub_w;
                if blend_w > 1e-6 && v_coord_beta_new < 0.999 {
                    let coord_rel_rap =
                        crate::relativity::rapidity_from_velocity(v_coord_rel_new, config.c);
                    let rap_coord = if body_vel.length_squared() > 1e-12 {
                        let neg_body_rap = -crate::relativity::rapidity_from_velocity(
                            crate::relativity::subluminal_body_velocity(body_vel, config.c),
                            config.c,
                        );
                        crate::relativity::compose_relative_lorentz_frame(
                            coord_rel_rap,
                            neg_body_rap,
                        )
                        .rel_rapidity_obs
                    } else {
                        coord_rel_rap
                    };
                    rel_state.rapidity = rap_lorentz.lerp(rap_coord, blend_w);
                } else {
                    rel_state.rapidity = rap_lorentz;
                }
            }
            rel_state.update_from_rapidity(config.c);
            return;
        }
    }

    // Left strong-field zone (or landed / in autopilot): clear GP chart cleanly with zero jump
    if shuttle.gp_active_body.is_some() {
        shuttle.gp_active_body = None;
        shuttle.gp_local_rapidity = DVec3::ZERO;
        shuttle.gp_coord_velocity = DVec3::ZERO;
        shuttle.gp_singularity_warning = false;
    }

    // During free-fall coasting (including AlignOnly `F`, which fires no main thrusters),
    // use exact 2nd-order symplectic Drift-Kick-Drift Leapfrog at midpoint `t + 0.5 * dt_coordinate`.
    // During powered thrust / braking / Hyperdrive / Lorentz, evaluate gravity at consistent
    // start-of-step timestamp `t` so midpoint gravity is never mixed with full-step Euler position.
    let use_symplectic_leapfrog = shuttle.landed_body.is_none()
        && !user_active_thrust
        && !shuttle.braking_active
        && !matches!(
            shuttle.autopilot_mode,
            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
        );
    let v_before_step = rel_state.velocity;
    let half_dt = 0.5 * dt_coordinate;
    let mut grav_ship_hi = upos.0;
    let mut grav_ship_lo = shuttle.position_residual;
    let body_back_dt = if use_symplectic_leapfrog {
        crate::coords::add_compensated_dvec3(
            &mut grav_ship_hi,
            &mut grav_ship_lo,
            v_before_step * half_dt,
        );
        half_dt
    } else {
        dt_coordinate
    };

    let mut total_grav_accel = DVec3::ZERO;
    let mut start_grav_accel = DVec3::ZERO;
    let mut min_start_r = f64::MAX;
    let mut max_start_omega = 0.0_f64;
    for (_, body_upos, body, body_vel_opt, b_rot_opt, b_tf_opt, _, b_orb_opt, _, b_harm_opt, b_res_opt) in
        celestial_query.iter()
    {
        if body.mass_kg <= 0.0 {
            continue;
        }
        let b_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
        let body_rot = b_tf_opt
            .map(|tf| tf.rotation.as_dquat().normalize())
            .unwrap_or(DQuat::IDENTITY);
        let spin_axis = (body_rot * DVec3::Y).normalize_or_zero();
        let spin_axis = if spin_axis.length_squared() > 0.5 {
            spin_axis
        } else {
            DVec3::Y
        };
        let (p_orb, p_vel) = resolve_parent_orbit(b_orb_opt);
        let src = GravitatingSource::with_kepler_state(
            body_upos.0,
            b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO),
            b_vel,
            body.mass_kg,
            body.physical_radius,
            0.0,
            spin_axis,
            body_rot,
            b_rot_opt.map(|r| r.speed_rad_per_sec as f64).unwrap_or(0.0),
            b_harm_opt.copied().unwrap_or_default(),
            b_orb_opt.copied(),
            orbit_t_end,
            p_orb,
            p_vel,
        );
        // 1) Exact Kepler-synchronized midpoint gravity for single-step fallback (`leapfrog_substeps == 1`)
        let (body_pos_hi, body_pos_lo) = src.position_at_back_dt(body_back_dt);
        let rel_to_body = crate::coords::relative_pos_compensated_pair(
            body_pos_hi,
            body_pos_lo,
            grav_ship_hi,
            grav_ship_lo,
        );
        total_grav_accel += eval_source_gravity(rel_to_body, &src, body_back_dt, config.c);
        // 2) Exact start-of-step gravity & orbital angular rate at TRUE ship position `(upos.0, residual)`.
        let (body_start_hi, body_start_lo) = src.position_at_back_dt(dt_coordinate);
        let rel_start = crate::coords::relative_pos_compensated_pair(
            body_start_hi,
            body_start_lo,
            upos.0,
            shuttle.position_residual,
        );
        let r_start = rel_start.length().max(1_000.0);
        let g_start = eval_source_gravity(rel_start, &src, dt_coordinate, config.c);
        let g_start_mag = g_start.length();
        if g_start_mag > 1e-3 {
            min_start_r = min_start_r.min(r_start);
            let v_rel_mag = (v_before_step - b_vel).length().max(1_000.0);
            let omega_g = (g_start_mag / r_start).sqrt();
            let omega_v = v_rel_mag / r_start;
            let omega_a = g_start_mag / v_rel_mag;
            let omega_triaxial = if src.harmonics.c22.abs() > 1e-6
                && r_start < crate::relativity::HARMONIC_GRAVITY_RANGE_MULT * src.harmonics.ref_radius_m
            {
                src.spin_rad_s.abs()
            } else {
                0.0
            };
            max_start_omega = max_start_omega
                .max(omega_g)
                .max(omega_v)
                .max(omega_a)
                .max(omega_triaxial);
        }
        start_grav_accel += g_start;
    }
    let start_grav_mag = start_grav_accel.length();
    shuttle.current_grav_accel = start_grav_mag.max(total_grav_accel.length());

    // When hovering in weak/moderate gravity with `[X]` (not landed on a surface), fire proportional
    // anti-gravity thrusters and report the real hover acceleration instead of floating silently.
    if shuttle.braking_active && shuttle.landed_body.is_none() && start_grav_mag > 0.25 {
        apply_hover_and_brake_thruster_visuals(
            shuttle,
            transform,
            -start_grav_accel,
            DVec3::ZERO,
            user_active_thrust,
        );
    }

    // Adaptive symplectic Leapfrog substepping for tight compact-object, oblate-planet, and spinning-triaxial orbits:
    // keeps Δθ <= 0.04 rad/substep (~2.3°) even at 1000x fast-forward around Haumea, Saturn, or Neutron Stars.
    let leapfrog_substeps: usize =
        if use_symplectic_leapfrog && start_grav_mag > 1e-3 && dt_coordinate > 0.0 && min_start_r < f64::MAX {
            ((max_start_omega * dt_coordinate) / 0.04)
                .ceil()
                .clamp(1.0, 2048.0) as usize
        } else {
            1
        };

    let hold_prelaunch_station = shuttle.autopilot_mode == AutopilotMode::OrbitInsert
        || (matches!(
            shuttle.autopilot_mode,
            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz
        ) && matches!(
            shuttle.autopilot_phase,
            AutopilotPhase::PreBraking | AutopilotPhase::Calculating | AutopilotPhase::Aligning
        ));
    let mut leapfrog_substepped = false;

    if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
        // Sync `rel_state.velocity` with this frame's engine burn rapidity BEFORE projecting out radial drift.
        rel_state.update_from_rapidity(config.c);
        if let Some(target_ent) = nav.target_entity {
            if let Ok((target_upos, _, target_vel_opt, _)) = target_query.get(target_ent) {
                let tgt_vel = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                let rel_from_body = -crate::coords::relative_pos_compensated(
                    target_upos.0,
                    upos.0,
                    shuttle.position_residual,
                );
                let r_now = rel_from_body.length();
                if r_now > 1.0 {
                    let r_hat = rel_from_body / r_now;
                    let r_goal = if shuttle.orbit_target_radius_m > 1.0 {
                        shuttle.orbit_target_radius_m
                    } else {
                        r_now
                    };
                    let v_rel = rel_state.velocity - tgt_vel;
                    let v_rad = v_rel.dot(r_hat);
                    let v_tang = v_rel - r_hat * v_rad;
                    let rad_damp = (-7.0 * (dt_real_wall as f64)).exp();
                    let v_rad_new = if shuttle.autopilot_phase == AutopilotPhase::Aligning {
                        let r_err = r_goal - r_now;
                        let v_restore = (r_err * 0.5).clamp(-0.02 * config.c, 0.02 * config.c);
                        v_rad * rad_damp + v_restore * (1.0 - rad_damp)
                    } else {
                        v_rad * rad_damp
                    };
                    let v_clamped = tgt_vel + v_tang + r_hat * v_rad_new;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(v_clamped, config.c);
                    rel_state.update_from_rapidity(config.c);
                }
            }
        }
        if matches!(
            shuttle.autopilot_phase,
            AutopilotPhase::Aligning | AutopilotPhase::Accelerating
        ) && total_grav_accel.length_squared() > 1e-12
            && min_start_r < f64::MAX
        {
            let v_target_circ = shuttle.orbit_target_speed_m_s.max(1.0);
            let v_now_mag = nav.relative_speed;
            let cent_frac = (v_now_mag / v_target_circ).clamp(0.0, 1.0);
            let g_cent = total_grav_accel * (cent_frac * cent_frac);
            if g_cent.length_squared() > 1e-12 {
                rel_state.rapidity = crate::relativity::integrate_relativistic_acceleration(
                    rel_state.rapidity,
                    g_cent,
                    dt_coordinate,
                    config.c,
                );
            }
        }
    } else if use_symplectic_leapfrog && leapfrog_substeps > 1 && !hold_prelaunch_station {
        let mut active_bodies = [GravitatingSource::default(); 8];
        let mut active_count = 0usize;
        for (_, body_upos, body, body_vel_opt, b_rot_opt, b_tf_opt, _, b_orb_opt, _, b_harm_opt, b_res_opt) in
            celestial_query.iter()
        {
            if body.mass_kg <= 0.0 {
                continue;
            }
            let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let rel0 = crate::coords::relative_pos_compensated_pair(
                body_upos.0,
                b_lo,
                upos.0,
                shuttle.position_residual,
            );
            let g0 = crate::relativity::paczynski_wiita_gravity(
                DVec3::ZERO,
                rel0,
                body.mass_kg,
                body.physical_radius,
                config.c,
            );
            if g0.length_squared() > 1e-8 && active_count < active_bodies.len() {
                let b_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                let body_rot = b_tf_opt
                    .map(|tf| tf.rotation.as_dquat().normalize())
                    .unwrap_or(DQuat::IDENTITY);
                let spin_axis = (body_rot * DVec3::Y).normalize_or_zero();
                let spin_axis = if spin_axis.length_squared() > 0.5 {
                    spin_axis
                } else {
                    DVec3::Y
                };
                let (p_orb, p_vel) = resolve_parent_orbit(b_orb_opt);
                active_bodies[active_count] = GravitatingSource::with_kepler_state(
                    body_upos.0,
                    b_lo,
                    b_vel,
                    body.mass_kg,
                    body.physical_radius,
                    0.0,
                    spin_axis,
                    body_rot,
                    b_rot_opt.map(|r| r.speed_rad_per_sec as f64).unwrap_or(0.0),
                    b_harm_opt.copied().unwrap_or_default(),
                    b_orb_opt.copied(),
                    orbit_t_end,
                    p_orb,
                    p_vel,
                );
                active_count += 1;
            }
        }
        // Exact multi-substep symplectic Drift-Kick-Drift Leapfrog with 106-bit Knuth TwoSum,
        // exact curved KeplerOrbit substep midpoint positions, and phase-locked rotating J2/C22 harmonics.
        let sub_dt = dt_coordinate / (leapfrog_substeps as f64);
        let sub_half = 0.5 * sub_dt;
        let mut cur_hi = upos.0;
        let mut cur_lo = shuttle.position_residual;
        let mut last_g_mag = shuttle.current_grav_accel;
        for step_i in 0..leapfrog_substeps {
            crate::coords::add_compensated_dvec3(
                &mut cur_hi,
                &mut cur_lo,
                rel_state.velocity * sub_half,
            );
            let mid_back_dt = dt_coordinate - ((step_i as f64) + 0.5) * sub_dt;
            let mut g_sub = DVec3::ZERO;
            for src in &active_bodies[..active_count] {
                let (body_pos_hi, body_pos_lo) = src.position_at_back_dt(mid_back_dt);
                let rel_to_body = crate::coords::relative_pos_compensated_pair(
                    body_pos_hi,
                    body_pos_lo,
                    cur_hi,
                    cur_lo,
                );
                g_sub += eval_source_gravity(rel_to_body, src, mid_back_dt, config.c);
            }
            last_g_mag = g_sub.length();
            if g_sub.length_squared() > 1e-12 {
                rel_state.rapidity = crate::relativity::integrate_relativistic_acceleration(
                    rel_state.rapidity,
                    g_sub,
                    sub_dt,
                    config.c,
                );
                rel_state.update_from_rapidity(config.c);
            }
            crate::coords::add_compensated_dvec3(
                &mut cur_hi,
                &mut cur_lo,
                rel_state.velocity * sub_half,
            );
        }
        upos.0 = cur_hi;
        shuttle.position_residual = cur_lo;
        shuttle.current_grav_accel = last_g_mag;
        leapfrog_substepped = true;
    } else if shuttle.landed_body.is_none()
        && !shuttle.braking_active
        && !hold_prelaunch_station
        && total_grav_accel.length_squared() > 1e-12
    {
        rel_state.rapidity = crate::relativity::integrate_relativistic_acceleration(
            rel_state.rapidity,
            total_grav_accel,
            dt_coordinate,
            config.c,
        );
    }

    // Recalculate relativistic quantities from rapidity
    rel_state.update_from_rapidity(config.c);

    // If resting / landed on a celestial body, solidly lock position and velocity to surface (106-bit TwoSum safe)
    if let Some(landed_ent) = shuttle.landed_body {
        let mut found = false;
        for (b_ent, b_upos, b_body, b_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _, _, b_res_opt) in
            celestial_query.iter()
        {
            if b_ent == landed_ent {
                found = true;
                let b_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);

                let effective_r = if let (Some(ellipsoid), Some(_b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                    ellipsoid.surface_radius_in_local_dir(shuttle.landed_local_normal)
                } else {
                    b_body.physical_radius
                };

                if let (Some(rot), Some(b_tf)) = (b_rot_opt, b_tf_opt) {
                    let body_rot = b_tf.rotation.as_dquat();
                    let world_radial = (body_rot * shuttle.landed_local_normal).normalize();
                    let local_geom_normal = b_ellipsoid_opt
                        .map(|e| e.surface_normal_in_local_dir(shuttle.landed_local_normal))
                        .unwrap_or(shuttle.landed_local_normal);
                    let world_surface_normal = (body_rot * local_geom_normal).normalize();

                    upos.0 = b_upos.0;
                    shuttle.position_residual = b_lo;
                    crate::coords::add_compensated_dvec3(
                        &mut upos.0,
                        &mut shuttle.position_residual,
                        world_radial * effective_r,
                    );

                    let polar_axis = (b_tf.rotation * Vec3::Y).as_dvec3().normalize();
                    let dtheta = rot.speed_rad_per_sec as f64 * dt_coordinate;
                    let rot_quat = Quat::from_axis_angle(polar_axis.as_vec3(), dtheta as f32);
                    transform.rotation = rot_quat * transform.rotation;
                    transform.rotation =
                        align_shuttle_to_surface(transform.rotation, world_surface_normal.as_vec3());

                    let tangential_v =
                        polar_axis.cross(world_radial * effective_r) * rot.speed_rad_per_sec as f64;
                    let surface_vel = b_vel + tangential_v;
                    rel_state.velocity = surface_vel;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(surface_vel, config.c);
                    rel_state.update_from_rapidity(config.c);
                } else {
                    let body_rot = b_tf_opt.map(|tf| tf.rotation.as_dquat()).unwrap_or(DQuat::IDENTITY);
                    let local_radial = if shuttle.landed_local_normal.length_squared() > 0.5 {
                        shuttle.landed_local_normal.normalize()
                    } else {
                        let rel = -crate::coords::relative_pos_compensated_pair(
                            b_upos.0,
                            b_lo,
                            upos.0,
                            shuttle.position_residual,
                        );
                        let world_r = if rel.length_squared() > 1e-6 {
                            rel.normalize()
                        } else {
                            DVec3::Y
                        };
                        (body_rot.inverse() * world_r).normalize()
                    };
                    let world_radial = (body_rot * local_radial).normalize();
                    let local_geom_normal = b_ellipsoid_opt
                        .map(|e| e.surface_normal_in_local_dir(local_radial))
                        .unwrap_or(local_radial);
                    let world_surface_normal = (body_rot * local_geom_normal).normalize();

                    upos.0 = b_upos.0;
                    shuttle.position_residual = b_lo;
                    crate::coords::add_compensated_dvec3(
                        &mut upos.0,
                        &mut shuttle.position_residual,
                        world_radial * effective_r,
                    );
                    rel_state.velocity = b_vel;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(b_vel, config.c);
                    rel_state.update_from_rapidity(config.c);
                    transform.rotation =
                        align_shuttle_to_surface(transform.rotation, world_surface_normal.as_vec3());
                }

                // Preserve exact local surface gravitational acceleration for HUD & MFD telemetry
                // while landed (includes GR Paczynski-Wiita and J2/triaxial surface gravity).
                shuttle.current_grav_accel = start_grav_mag;
                shuttle.current_proper_accel = 0.0;
                shuttle.angular_velocity.x = 0.0;
                shuttle.angular_velocity.z = 0.0;
                break;
            }
        }
        if !found {
            shuttle.landed_body = None;
        }
    } else if !leapfrog_substepped {
        // Floating Origin position integration with 106-bit Knuth TwoSum compensation
        if use_symplectic_leapfrog {
            upos.0 = grav_ship_hi;
            shuttle.position_residual = grav_ship_lo;
            crate::coords::add_compensated_dvec3(
                &mut upos.0,
                &mut shuttle.position_residual,
                rel_state.velocity * half_dt,
            );
        } else {
            crate::coords::add_compensated_dvec3(
                &mut upos.0,
                &mut shuttle.position_residual,
                rel_state.velocity * dt_coordinate,
            );
        }
    }
}

/// Resolves solid terrain collisions, gentle surface touchdowns, high-speed rebounds,
/// liftoff detachment, and black-hole singularity core clamping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_surface_collisions(
    shuttle: &mut Shuttle,
    rel_state: &mut RelativisticState,
    upos: &mut UniversalPosition,
    transform: &mut Transform,
    config: &RelativisticConfig,
    celestial_query: &CelestialFlightQuery,
    forward_input: f32,
    strafe_input: f32,
    vertical_input: f32,
) {
    for (body_ent, body_upos, body, body_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, compact_opt, _, b_res_opt) in
        celestial_query.iter()
    {
        if body.physical_radius <= 0.0 {
            continue;
        }
        let body_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
        // Event Horizons (including Neutron Stars collapsed under low custom `c`) and Wormhole throats are NOT solid surfaces.
        if let Some(compact) = compact_opt {
            if compact.kind == crate::gr::CompactObjectKind::Wormhole {
                continue;
            }
            let r_s_live = compact.schwarzschild_radius_m(config.c);
            let eff_is_bh = compact.kind == crate::gr::CompactObjectKind::BlackHole
                || (compact.kind == crate::gr::CompactObjectKind::NeutronStar
                    && r_s_live >= body.physical_radius);
            if eff_is_bh {
                let rel_bh = -crate::coords::relative_pos_compensated_pair(
                    body_upos.0,
                    body_lo,
                    upos.0,
                    shuttle.position_residual,
                );
                let dist_bh = rel_bh.length();
                let sing_core_r = (r_s_live * crate::relativity::GP_CORE_CUTOFF_RS).max(1_000.0);
                if dist_bh < sing_core_r {
                    let out_n = if dist_bh > 1e-3 { rel_bh / dist_bh } else { DVec3::Y };
                    upos.0 = body_upos.0;
                    shuttle.position_residual = body_lo;
                    crate::coords::add_compensated_dvec3(
                        &mut upos.0,
                        &mut shuttle.position_residual,
                        out_n * sing_core_r,
                    );
                    shuttle.gp_local_rapidity = DVec3::ZERO;
                    shuttle.gp_singularity_warning = true;
                    rel_state.rapidity = DVec3::ZERO;
                    rel_state.update_from_rapidity(config.c);
                }
                continue;
            }
        }
        let rel_to_body = -crate::coords::relative_pos_compensated_pair(
            body_upos.0,
            body_lo,
            upos.0,
            shuttle.position_residual,
        );
        let dist = rel_to_body.length();
        let normal = if dist > 0.001 { rel_to_body / dist } else { DVec3::Y };

        let effective_surface_r = if let (Some(ellipsoid), Some(b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
            let local_dir = b_tf.rotation.as_dquat().inverse() * normal;
            ellipsoid.surface_radius_in_local_dir(local_dir)
        } else {
            body.physical_radius
        };

        // Check if on or inside the surface (with a small contact skin of 2.0 m)
        if dist <= effective_surface_r + 2.0 {
            let body_rot = b_tf_opt.map(|tf| tf.rotation.as_dquat()).unwrap_or(DQuat::IDENTITY);
            let local_radial = (body_rot.inverse() * normal).normalize();
            let local_geom_normal = b_ellipsoid_opt
                .map(|e| e.surface_normal_in_local_dir(local_radial))
                .unwrap_or(local_radial);
            let world_surface_normal = (body_rot * local_geom_normal).normalize();

            let body_vel = body_vel_opt.map(|b| b.0).unwrap_or(DVec3::ZERO);
            let surface_vel = if let (Some(rot), Some(b_tf)) = (b_rot_opt, b_tf_opt) {
                let polar_axis = (b_tf.rotation * Vec3::Y).as_dvec3().normalize();
                let tangential_v =
                    polar_axis.cross(normal * effective_surface_r) * rot.speed_rad_per_sec as f64;
                body_vel + tangential_v
            } else {
                body_vel
            };
            let v_rel = rel_state.velocity - surface_vel;
            let v_normal = v_rel.dot(world_surface_normal);
            let v_tangent = v_rel - world_surface_normal * v_normal;

            // Only upward/forward/lateral maneuver thrust inhibits touchdown; downward descent (Ctrl) lands cleanly.
            let takeoff_or_move_thrust =
                forward_input.abs() > 0.01 || strafe_input.abs() > 0.01 || vertical_input > 0.01;

            if dist >= effective_surface_r && (v_normal > 0.05 || (takeoff_or_move_thrust && v_normal > 0.0)) {
                shuttle.landed_body = None;
                continue;
            }

            if dist < effective_surface_r || !takeoff_or_move_thrust {
                upos.0 = body_upos.0;
                shuttle.position_residual = body_lo;
                crate::coords::add_compensated_dvec3(
                    &mut upos.0,
                    &mut shuttle.position_residual,
                    normal * effective_surface_r,
                );
            }

            if v_normal < 0.0 {
                let impact_speed = -v_normal;
                if impact_speed > 75.0 {
                    // High-speed collision bounce along true surface normal (e = 0.45 restitution, 0.85 friction)
                    let new_v_normal = impact_speed * 0.45;
                    let new_v_tangent = v_tangent * 0.85;
                    let new_v_rel = new_v_tangent + world_surface_normal * new_v_normal;
                    let new_v_shuttle = surface_vel + new_v_rel;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(new_v_shuttle, config.c);
                    rel_state.update_from_rapidity(config.c);
                    shuttle.landed_body = None;
                    if matches!(
                        shuttle.autopilot_mode,
                        AutopilotMode::Hyperdrive | AutopilotMode::Lorentz
                    ) {
                        shuttle.autopilot_phase = AutopilotPhase::PreBraking;
                    }
                } else if takeoff_or_move_thrust {
                    let new_v_shuttle = surface_vel + v_tangent;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(new_v_shuttle, config.c);
                    rel_state.update_from_rapidity(config.c);
                    shuttle.landed_body = None;
                } else {
                    // Gentle touchdown (< 75 m/s perpendicular to the rotating ground): lock to surface
                    if shuttle.landed_body.is_none() {
                        shuttle.landed_body = Some(body_ent);
                        shuttle.landed_local_normal = local_radial;
                        transform.rotation =
                            align_shuttle_to_surface(transform.rotation, world_surface_normal.as_vec3());
                        shuttle.angular_velocity = Vec3::ZERO;
                        // Disengage stale approach target-tracking so liftoff keeps the flat
                        // landed orientation instead of pitching nose-down back into the surface.
                        shuttle.align_to_target = false;
                        shuttle.align_locked = false;
                        shuttle.force_align = false;
                        shuttle.retro_align = false;
                        shuttle.tracking_braking = false;
                        if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                            shuttle.autopilot_mode = AutopilotMode::Off;
                            shuttle.autopilot_phase = AutopilotPhase::Idle;
                        }
                    }
                    rel_state.velocity = surface_vel;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(surface_vel, config.c);
                    rel_state.update_from_rapidity(config.c);
                }
            } else if takeoff_or_move_thrust {
                shuttle.landed_body = None;
            } else {
                // Resting on surface without takeoff thrust
                if shuttle.landed_body.is_none() {
                    shuttle.landed_body = Some(body_ent);
                    shuttle.landed_local_normal = local_radial;
                    transform.rotation =
                        align_shuttle_to_surface(transform.rotation, world_surface_normal.as_vec3());
                    shuttle.angular_velocity = Vec3::ZERO;
                    shuttle.align_to_target = false;
                    shuttle.align_locked = false;
                    shuttle.force_align = false;
                    shuttle.retro_align = false;
                    shuttle.tracking_braking = false;
                    if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                        shuttle.autopilot_mode = AutopilotMode::Off;
                        shuttle.autopilot_phase = AutopilotPhase::Idle;
                    }
                }
                rel_state.velocity = surface_vel;
                rel_state.rapidity = crate::relativity::rapidity_from_velocity(surface_vel, config.c);
                rel_state.update_from_rapidity(config.c);
            }
            rel_state.update_from_rapidity(config.c);
        }
    }
}
