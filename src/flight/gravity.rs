use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use crate::coords::UniversalPosition;
use crate::relativity::{RelativisticConfig, RelativisticState};

use super::{
    align_shuttle_to_surface, AutopilotMode, AutopilotPhase, CelestialFlightQuery, Shuttle,
    TargetFlightQuery,
};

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
