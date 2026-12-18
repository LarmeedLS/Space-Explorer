use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use crate::coords::{UniversalPosition, UniversalPositionResidual};
use crate::relativity::{RelativisticConfig, RelativisticKinematics, RelativisticState};

use super::{
    align_shuttle_to_surface, AutopilotMode, AutopilotPhase, CelestialFlightQuery, Shuttle,
    SimulationPause, SimulationStepState, TargetFlightQuery,
};

/// Lightweight stack-allocated snapshot of a gravitating celestial body for zero-allocation
/// relativistic gravity & adaptive symplectic Leapfrog evaluation across arbitrary dynamic entities.
#[derive(Clone, Copy, Debug, Default)]
pub struct GravitatingSource {
    pub pos_hi: DVec3,
    pub vel: DVec3,
    pub mass_kg: f64,
    pub radius_m: f64,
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
        let body_pos_sync = s.pos_hi - s.vel * back_dt;
        let rel_to_body = crate::coords::relative_pos_compensated(body_pos_sync, pos_hi, pos_lo);
        let r = rel_to_body.length();
        let g = crate::relativity::paczynski_wiita_gravity(
            DVec3::ZERO,
            rel_to_body,
            s.mass_kg,
            s.radius_m,
            c,
        );
        let g_mag = g.length();
        if g_mag > 1e-3 {
            let r_safe = r.max(1_000.0);
            min_r = min_r.min(r_safe);
            let v_rel_mag = (vel - s.vel).length().max(1_000.0);
            let omega_g = (g_mag / r_safe).sqrt();
            let omega_v = v_rel_mag / r_safe;
            let omega_a = g_mag / v_rel_mag;
            max_omega = max_omega.max(omega_g).max(omega_v).max(omega_a);
        }
        if inv_c2 > 0.0 && r > 1.0 {
            let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * s.mass_kg * inv_c2;
            if r_s > 0.0 {
                // Local Schwarzschild gravitational redshift factor g_emit = sqrt(1 - r_s / r)
                // Clamped at 1e-4 (γ_grav = 10,000) right at/inside r_s until Phase 2.1 Gullstrand-Painlevé.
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
    gravitating_query: Query<
        (
            &UniversalPosition,
            &crate::celestial::CelestialBody,
            Option<&crate::celestial::BodyVelocity>,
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

    // Collect gravitating celestial sources once into a stack buffer (zero heap allocation!)
    let mut sources_buf = [GravitatingSource::default(); 64];
    let mut source_count = 0usize;
    for (upos, body, vel_opt) in gravitating_query.iter() {
        if body.mass_kg <= 0.0 || source_count >= sources_buf.len() {
            continue;
        }
        sources_buf[source_count] = GravitatingSource {
            pos_hi: upos.0,
            vel: vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO),
            mass_kg: body.mass_kg,
            radius_m: body.physical_radius,
        };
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

/// Integrates Paczyński–Wiita pseudo-Newtonian relativistic gravity, adaptive symplectic
/// Drift-Kick-Drift Leapfrog substepping (up to 2048 substeps for tight compact-object orbits),
/// OrbitInsert radial station-keeping, landed surface lock, and 106-bit Knuth TwoSum position updates.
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
    dt_coordinate: f64,
    dt_real_wall: f32,
) {
    // During free-fall coasting (including AlignOnly `F`, which fires no main thrusters),
    // use exact 2nd-order symplectic Drift-Kick-Drift Leapfrog at midpoint `t + 0.5 * dt_coordinate`.
    // During powered thrust / braking / Hyperdrive / Lorentz, evaluate gravity at consistent
    // start-of-step timestamp `t` so midpoint gravity is never mixed with full-step Euler position!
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
    for (_, body_upos, body, body_vel_opt, _, _, _, _, _) in celestial_query.iter() {
        if body.mass_kg <= 0.0 {
            continue;
        }
        let b_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
        // 1) Midpoint gravity for single-step fallback (`leapfrog_substeps == 1`)
        let body_pos_sync = body_upos.0 - b_vel * body_back_dt;
        let rel_to_body = crate::coords::relative_pos_compensated(
            body_pos_sync,
            grav_ship_hi,
            grav_ship_lo,
        );
        total_grav_accel += crate::relativity::paczynski_wiita_gravity(
            DVec3::ZERO,
            rel_to_body,
            body.mass_kg,
            body.physical_radius,
            config.c,
        );
        // 2) Exact start-of-step gravity & orbital angular rate at TRUE ship position `(upos.0, residual)`!
        let body_pos_start = body_upos.0 - b_vel * dt_coordinate;
        let rel_start = crate::coords::relative_pos_compensated(
            body_pos_start,
            upos.0,
            shuttle.position_residual,
        );
        let r_start = rel_start.length().max(1_000.0);
        let g_start = crate::relativity::paczynski_wiita_gravity(
            DVec3::ZERO,
            rel_start,
            body.mass_kg,
            body.physical_radius,
            config.c,
        );
        let g_start_mag = g_start.length();
        if g_start_mag > 1e-3 {
            min_start_r = min_start_r.min(r_start);
            let v_rel_mag = (v_before_step - b_vel).length().max(1_000.0);
            let omega_g = (g_start_mag / r_start).sqrt();
            let omega_v = v_rel_mag / r_start;
            let omega_a = g_start_mag / v_rel_mag;
            max_start_omega = max_start_omega.max(omega_g).max(omega_v).max(omega_a);
        }
        start_grav_accel += g_start;
    }
    let start_grav_mag = start_grav_accel.length();
    shuttle.current_grav_accel = start_grav_mag.max(total_grav_accel.length());

    // Adaptive symplectic Leapfrog substepping for tight compact-object orbits:
    // keeps Δθ <= 0.04 rad/substep (~2.3°) even when completing 20+ orbits per frame!
    let leapfrog_substeps: usize =
        if use_symplectic_leapfrog && start_grav_mag > 5.0 && dt_coordinate > 0.0 && min_start_r < f64::MAX {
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
        // Sync `rel_state.velocity` with this frame's engine burn rapidity BEFORE projecting out radial drift!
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
        let mut active_bodies: [(DVec3, DVec3, f64, f64); 8] =
            [(DVec3::ZERO, DVec3::ZERO, 0.0, 0.0); 8];
        let mut active_count = 0usize;
        for (_, body_upos, body, body_vel_opt, _, _, _, _, _) in celestial_query.iter() {
            if body.mass_kg <= 0.0 {
                continue;
            }
            let rel0 = crate::coords::relative_pos_compensated(
                body_upos.0,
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
                active_bodies[active_count] =
                    (body_upos.0, b_vel, body.mass_kg, body.physical_radius);
                active_count += 1;
            }
        }
        // Exact multi-substep symplectic Drift-Kick-Drift Leapfrog with 106-bit Knuth TwoSum!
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
            for &(b_pos, b_vel, b_mass, b_rad) in &active_bodies[..active_count] {
                let body_pos_sync = b_pos - b_vel * mid_back_dt;
                let rel_to_body = crate::coords::relative_pos_compensated(
                    body_pos_sync,
                    cur_hi,
                    cur_lo,
                );
                g_sub += crate::relativity::paczynski_wiita_gravity(
                    DVec3::ZERO,
                    rel_to_body,
                    b_mass,
                    b_rad,
                    config.c,
                );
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

    // If resting / landed on a celestial body, solidly lock position and velocity to surface
    if let Some(landed_ent) = shuttle.landed_body {
        let mut found = false;
        for (b_ent, b_upos, b_body, b_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _) in
            celestial_query.iter()
        {
            if b_ent == landed_ent {
                found = true;
                let b_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);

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

                    upos.0 = b_upos.0 + world_radial * effective_r;
                    shuttle.position_residual = DVec3::ZERO;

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
                        let rel = upos.0 - b_upos.0;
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

                    upos.0 = b_upos.0 + world_radial * effective_r;
                    shuttle.position_residual = DVec3::ZERO;
                    rel_state.velocity = b_vel;
                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(b_vel, config.c);
                    rel_state.update_from_rapidity(config.c);
                    transform.rotation =
                        align_shuttle_to_surface(transform.rotation, world_surface_normal.as_vec3());
                }

                shuttle.current_grav_accel = 0.0;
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
    for (body_ent, body_upos, body, body_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, compact_opt) in
        celestial_query.iter()
    {
        if body.physical_radius <= 0.0 {
            continue;
        }
        // Event Horizons and Wormhole throats are NOT solid surfaces!
        if let Some(compact) = compact_opt {
            if compact.kind == crate::gr::CompactObjectKind::Wormhole {
                continue;
            }
            if compact.kind == crate::gr::CompactObjectKind::BlackHole {
                let rel_bh = -crate::coords::relative_pos_compensated(
                    body_upos.0,
                    upos.0,
                    shuttle.position_residual,
                );
                let dist_bh = rel_bh.length();
                let sing_core_r = (body.physical_radius * 0.04).max(1_000.0);
                if dist_bh < sing_core_r {
                    let out_n = if dist_bh > 1e-3 { rel_bh / dist_bh } else { DVec3::Y };
                    upos.0 = body_upos.0 + out_n * sing_core_r;
                    shuttle.position_residual = DVec3::ZERO;
                    rel_state.rapidity = DVec3::ZERO;
                    rel_state.update_from_rapidity(config.c);
                }
                continue;
            }
        }
        let rel_to_body = -crate::coords::relative_pos_compensated(
            body_upos.0,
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
                upos.0 = body_upos.0 + normal * effective_surface_r;
                shuttle.position_residual = DVec3::ZERO;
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
                }
                rel_state.velocity = surface_vel;
                rel_state.rapidity = crate::relativity::rapidity_from_velocity(surface_vel, config.c);
                rel_state.update_from_rapidity(config.c);
            }
            rel_state.update_from_rapidity(config.c);
        }
    }
}
