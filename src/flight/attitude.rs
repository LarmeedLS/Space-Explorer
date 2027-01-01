use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use crate::coords::UniversalPosition;
use crate::relativity::RelativisticState;

use super::{
    AutopilotMode, AutopilotPhase, Shuttle, TargetFlightQuery, SHIP_KEY_PITCH_RATE,
    SHIP_KEY_ROLL_RATE, SHIP_KEY_YAW_RATE, SHIP_SAS_BRAKE_RATE, SHIP_SAS_OFF_PITCH_ACCEL_MULT,
    SHIP_SAS_OFF_ROLL_ACCEL_MULT, SHIP_SAS_OFF_YAW_ACCEL_MULT, SHIP_SAS_SPINUP_RATE,
};

/// Target autopilot alignment rotation speed in degrees per second.
/// Adjust this value to control how fast the ship pivots to focus on locked targets (default: 30.0 deg/s).
pub const TARGET_ALIGN_SPEED_DEG: f32 = 30.0;

#[inline]
pub(crate) fn quat_to_dquat(q: Quat) -> DQuat {
    DQuat::from_xyzw(q.x as f64, q.y as f64, q.z as f64, q.w as f64)
}

/// Computes a stable, roll-neutral target orientation pointing towards `dir`.
/// Unlike Quat::from_rotation_arc, this uses orthogonal vector cross-products
/// which never suffer from near-zero cross-product jitter or axis singularities.
#[cfg_attr(not(test), allow(dead_code))]
pub fn target_rotation_facing(dir: Vec3, current_up: Vec3, current_right: Vec3) -> Quat {
    let mut right = dir.cross(current_up);
    if right.length_squared() < 0.0001 {
        right = dir.cross(current_right);
    }
    if right.length_squared() < 0.0001 {
        right = Vec3::X;
    }
    let right = right.normalize();
    let up = right.cross(dir).normalize();

    // In Bevy coordinate system: +X is right, +Y is up, -Z is forward (dir)
    let mat = Mat3::from_cols(right, up, -dir);
    Quat::from_mat3(&mat).normalize()
}

/// Rotates `current_rot` by the minimal-angle (zero-twist) swing so its local forward (`-Z`)
/// aligns with `target_dir`, preserving existing roll around the forward axis identically across
/// arbitrary per-frame orbital arcs (including high fast-forward around compact objects).
pub fn parallel_transport_facing(
    current_rot: Quat,
    target_dir: Vec3,
    antiparallel_axis_hint: Option<Vec3>,
) -> Quat {
    let dir = target_dir.as_dvec3().normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return current_rot;
    }
    let q_cur = quat_to_dquat(current_rot).normalize();
    let fwd = (q_cur * DVec3::NEG_Z).normalize_or_zero();
    let dot = fwd.dot(dir).clamp(-1.0, 1.0);
    if dot > 1.0 - 1e-12 {
        return current_rot;
    }
    let swing = if dot < -1.0 + 1e-6 {
        // Exact 180-degree reversal: pivot around the orbital plane normal when available
        // (preserving roll angle relative to the orbital plane), else yaw around local +Y.
        let fallback_axis = antiparallel_axis_hint
            .map(|a| a.as_dvec3())
            .filter(|a| a.length_squared() > 1e-8)
            .and_then(|a| {
                let perp = a - fwd * a.dot(fwd);
                (perp.length_squared() > 1e-8).then(|| perp.normalize())
            })
            .unwrap_or_else(|| (q_cur * DVec3::Y).normalize());
        DQuat::from_axis_angle(fallback_axis, std::f64::consts::PI)
    } else {
        DQuat::from_rotation_arc(fwd, dir)
    };
    let q_out = (swing * q_cur).normalize();
    Quat::from_xyzw(q_out.x as f32, q_out.y as f32, q_out.z as f32, q_out.w as f32).normalize()
}

/// Aligns shuttle orientation so that local +Y points along the celestial surface normal
/// and local forward (-Z) is preserved along the terrain tangent plane.
#[allow(dead_code)]
pub fn align_shuttle_to_surface(current_rot: Quat, surface_normal: Vec3) -> Quat {
    let surface_up = surface_normal.normalize();
    let current_fwd = current_rot * Vec3::NEG_Z;
    let tangent_fwd = (current_fwd - surface_up * current_fwd.dot(surface_up)).normalize_or_zero();
    let final_fwd = if tangent_fwd.length_squared() > 0.5 {
        tangent_fwd
    } else {
        let fallback = if surface_up.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        surface_up.cross(fallback).normalize()
    };
    let right = final_fwd.cross(surface_up).normalize();
    let up = surface_up;
    let mat = Mat3::from_cols(right, up, -final_fwd);
    Quat::from_mat3(&mat).normalize()
}

/// Initiates two-phase target tracking smoothly:
/// If the ship is currently tumbling or turning fast (e.g. SAS off or rapid spin),
/// Phase 1 first fires RCS retro-thrusters to brake the existing spin along its current
/// spin direction down to rest before pivoting towards the target.
pub fn initiate_target_alignment(shuttle: &mut Shuttle, transform: &Transform) {
    shuttle.align_to_target = true;
    shuttle.align_locked = false;
    // In Force-Focus (`Ctrl+F`), preserve independent roll angular momentum (`z`) and only brake pitch/yaw.
    let ang_speed_deg = if shuttle.force_align {
        Vec2::new(shuttle.angular_velocity.x, shuttle.angular_velocity.y)
            .length()
            .to_degrees()
    } else {
        shuttle.smoothed_angular_speed_deg.max(shuttle.angular_velocity.length().to_degrees())
    };
    if ang_speed_deg > 3.0 {
        shuttle.tracking_braking = true;
        shuttle.tracking_brake_to_zero = true;
        if !shuttle.force_align && shuttle.angular_velocity.length() < 0.05 {
            let q_curr = quat_to_dquat(transform.rotation);
            let q_prev = quat_to_dquat(shuttle.prev_rotation);
            let rot_diff_world = q_curr * q_prev.inverse();
            let v = DVec3::new(rot_diff_world.x, rot_diff_world.y, rot_diff_world.z);
            if v.length_squared() > 1e-12 {
                let axis_world = (v / v.length()).as_vec3();
                let axis_local: Vec3 = transform.rotation.inverse() * axis_world;
                shuttle.angular_velocity = axis_local * ang_speed_deg.to_radians();
            }
        }
    } else {
        shuttle.tracking_braking = false;
        shuttle.tracking_brake_to_zero = false;
        shuttle.active_track_speed_deg = 4.0;
    }
}

/// Smart target alignment for manual `[F]` / `[Ctrl+F]`:
/// If the nose is already close to the target (`< 18°`) OR the ship's current spin is already
/// turning toward the target (e.g. re-engaging `F` after `Shift+F` in a fast circular orbit),
/// skips full-stop spin braking and smoothly adjusts rate straight onto dead-center lock.
pub(crate) fn initiate_target_alignment_smart(
    shuttle: &mut Shuttle,
    transform: &Transform,
    target_dir_world: Option<Vec3>,
) {
    if let Some(t_dir) = target_dir_world {
        let fwd = transform.forward().as_vec3();
        let angle_deg = fwd.dot(t_dir).clamp(-1.0, 1.0).acos().to_degrees();
        let cur_omega_local = shuttle.angular_velocity;
        let cur_speed_deg = cur_omega_local.length().to_degrees();
        let needed_axis = fwd.cross(t_dir);
        let spin_world = transform.rotation * cur_omega_local;
        let turning_toward_target = needed_axis.length_squared() > 1e-6
            && cur_speed_deg > 1.0
            && spin_world.normalize().dot(needed_axis.normalize()) > 0.35;

        if angle_deg < 18.0 || turning_toward_target {
            shuttle.align_to_target = true;
            shuttle.align_locked = false;
            shuttle.tracking_braking = false;
            shuttle.tracking_brake_to_zero = false;
            shuttle.active_track_speed_deg = cur_speed_deg.max(TARGET_ALIGN_SPEED_DEG);
            return;
        }
    }
    initiate_target_alignment(shuttle, transform);
}

/// Frame-rate-independent angular dynamics step covering:
/// - Manual mouse/keyboard override canceling `AlignOnly` (while preserving orbital spin in SAS OFF)
/// - Two-phase target alignment (RCS spin braking + Hermite ease-out tracking + `Ctrl+F` roll freedom)
/// - Rotational SAS damping + rate-limited mouse buffering
/// - Raw Newtonian tumbling (SAS OFF)
///
/// Returns `rot_dt_measured` (the actual proper-time step used for attitude integration).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_angular_dynamics(
    shuttle: &mut Shuttle,
    transform: &mut Transform,
    upos: &UniversalPosition,
    rel_state: &RelativisticState,
    nav: &crate::navigation::NavigationComputer,
    target_query: &TargetFlightQuery,
    in_autonomous_flight: bool,
    ap_steer_dir: Option<DVec3>,
    sync_disp: DVec3,
    mouse_yaw: f32,
    mouse_pitch: f32,
    key_pitch: f32,
    key_yaw: f32,
    key_roll: f32,
    dt_f32: f32,
    ap_rot_dt_f32: f32,
    dt_real_wall: f32,
    d_tau: f64,
    grav_field: Option<&crate::gr::GravitationalFieldState>,
) -> f64 {
    // At the Black Hole singularity tidal limit (r <= 0.02 r_s), lock ship hull attitude cleanly
    // until `[Shift+R]` respawn (camera free-look / pause orbit still remains usable).
    if shuttle.gp_singularity_warning {
        shuttle.angular_velocity = Vec3::ZERO;
        shuttle.rcs_torque = Vec3::ZERO;
        shuttle.mouse_accum = Vec2::ZERO;
        shuttle.align_to_target = false;
        shuttle.force_align = false;
        shuttle.retro_align = false;
        shuttle.align_locked = false;
        return dt_f32 as f64;
    }

    let mut rcs_torque = Vec3::ZERO;

    let has_manual_rot = mouse_yaw.abs() > 0.0001
        || mouse_pitch.abs() > 0.0001
        || key_pitch != 0.0
        || key_yaw != 0.0
        || key_roll != 0.0;

    if has_manual_rot && !in_autonomous_flight && !shuttle.force_align {
        if shuttle.autopilot_mode == AutopilotMode::AlignOnly
            && shuttle.align_to_target
            && !shuttle.tracking_braking
            && !shuttle.flight_assist
        {
            // Preserve current orbital tracking spin (minus Schiff precession, which is added
            // separately in world space) so pressing arrows / moving mouse in SAS OFF smoothly
            // adds manual torque ON TOP OF the ship's current rotation with zero +Ω_Schiff jump.
            let mut release_omega = shuttle.last_align_ang_vel_local;
            if let Some(gf) = grav_field {
                let schiff_world = gf.schiff_total_omega.as_vec3();
                if schiff_world.length_squared() > 1e-12 {
                    release_omega -= transform.rotation.inverse() * schiff_world;
                }
            }
            shuttle.angular_velocity = release_omega;
        }
        shuttle.align_to_target = false;
        shuttle.retro_align = false;
        shuttle.align_locked = false;
        shuttle.tracking_braking = false;
        shuttle.tracking_brake_to_zero = false;
        if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
            shuttle.autopilot_mode = AutopilotMode::Off;
            shuttle.autopilot_phase = AutopilotPhase::Idle;
        }
    }

    // Tracks the actual simulated proper-time step used for attitude integration so the
    // HUD angular speed (`°/s`) reports true proper ship rotation rate, invariant to time_scale.
    let mut rot_dt_measured: f64 = dt_f32 as f64;

    // Detect target switching (`T`/`Y`/`G`) while `AlignOnly` (`F`) is active:
    // Reset `align_locked` immediately so switching from e.g. RX J1856 -> Gaia BH1 smoothly
    // rotates the ship at 30°/s instead of snapping the nose instantaneously.
    // Never fire spin-braking (`initiate_target_alignment`) mid-flight during autonomous autopilot.
    if shuttle.align_to_target {
        if let Some(prev_tgt) = shuttle.last_aligned_target {
            if nav.target_entity != Some(prev_tgt) {
                shuttle.align_locked = false;
                shuttle.last_aligned_target = nav.target_entity;
                if nav.target_entity.is_some() && !in_autonomous_flight {
                    initiate_target_alignment(shuttle, transform);
                }
            }
        } else {
            shuttle.last_aligned_target = nav.target_entity;
        }
    } else {
        shuttle.last_aligned_target = None;
    }

    if shuttle.align_to_target {
        if let Some(target_ent) = nav.target_entity {
            if let Ok((target_upos, _, target_vel_opt, _)) = target_query.get(target_ent) {
                let to_target = crate::coords::relative_pos_compensated(
                    target_upos.0,
                    upos.0,
                    shuttle.position_residual,
                ) - sync_disp;
                let to_target_dist = to_target.length();
                let tgt_v = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                let v_rel = rel_state.velocity - tgt_v;
                let orbit_normal_hint = if to_target_dist > 1.0 {
                    let n = to_target.cross(v_rel).normalize_or_zero().as_vec3();
                    (n.length_squared() > 0.5).then_some(n)
                } else {
                    None
                };
                let omega_orbit_deg_s = if matches!(
                    shuttle.autopilot_mode,
                    AutopilotMode::AlignOnly | AutopilotMode::OrbitInsert
                ) && to_target_dist > 1.0
                {
                    (to_target.cross(v_rel).length() / to_target.length_squared().max(1.0))
                        .to_degrees() as f32
                } else {
                    0.0
                };

                // Early exit from spin-braking in manual Focus (`F` / `Ctrl+F`):
                // If the orbiting target swings in front of the nose (< 15°) OR our current
                // spin is already turning toward the moving target, abort full-stop spin
                // braking and smoothly accelerate/blend directly into Phase 2 tracking.
                if shuttle.tracking_braking
                    && shuttle.autopilot_mode == AutopilotMode::AlignOnly
                    && to_target_dist > 1.0
                {
                    let fwd = transform.forward().as_vec3();
                    let raw_t_dir = (to_target / to_target_dist).as_vec3();
                    let t_dir = if shuttle.retro_align { -raw_t_dir } else { raw_t_dir };
                    let angle_to_t_deg = fwd.dot(t_dir).clamp(-1.0, 1.0).acos().to_degrees();
                    let brake_omega = if shuttle.force_align {
                        Vec3::new(shuttle.angular_velocity.x, shuttle.angular_velocity.y, 0.0)
                    } else {
                        shuttle.angular_velocity
                    };
                    let cur_speed_deg = brake_omega.length().to_degrees();
                    let needed_axis = fwd.cross(t_dir);
                    let spin_world = transform.rotation * brake_omega;
                    let turning_toward_target = needed_axis.length_squared() > 1e-6
                        && cur_speed_deg > 1.0
                        && spin_world.normalize().dot(needed_axis.normalize()) > 0.35;
                    if angle_to_t_deg < 15.0 || turning_toward_target {
                        shuttle.tracking_braking = false;
                        shuttle.tracking_brake_to_zero = false;
                        let acq_cap = omega_orbit_deg_s * 1.18 + TARGET_ALIGN_SPEED_DEG;
                        shuttle.active_track_speed_deg = cur_speed_deg.clamp(4.5, acq_cap);
                        if shuttle.force_align {
                            shuttle.angular_velocity.x = 0.0;
                            shuttle.angular_velocity.y = 0.0;
                        } else {
                            shuttle.angular_velocity = Vec3::ZERO;
                        }
                    }
                }

                if shuttle.tracking_braking {
                    // PHASE 1: Gentle RCS retro-thrust braking along CURRENT spin direction.
                    // In Force-Focus (`Ctrl+F`), only brake pitch/yaw and preserve Z-axis roll.
                    let brake_vec = if shuttle.force_align {
                        Vec3::new(shuttle.angular_velocity.x, shuttle.angular_velocity.y, 0.0)
                    } else {
                        shuttle.angular_velocity
                    };
                    let ang_speed = brake_vec.length();
                    let target_ang_speed = if shuttle.tracking_brake_to_zero {
                        0.0f32
                    } else {
                        TARGET_ALIGN_SPEED_DEG.to_radians()
                    };

                    let rot_dt = if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
                        // Match Phase 2 real-wall floor so compact-object Δτ throttling NEVER
                        // traps OrbitInsert in a multi-minute spin-braking loop after Shift+F.
                        ap_rot_dt_f32.max(dt_real_wall)
                    } else if in_autonomous_flight {
                        ap_rot_dt_f32
                    } else if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                        (d_tau as f32).clamp(1e-5, 10.0)
                    } else {
                        dt_f32
                    };
                    rot_dt_measured = rot_dt as f64;
                    if ang_speed > target_ang_speed + 0.02 {
                        let axis = brake_vec / ang_speed;
                        // Scale retro-braking authority proportionally for extreme compact-object
                        // orbital spins (> 60°/s, e.g. 3,000°/s after Shift+F around a neutron star)
                        // while preserving the classic smooth 50°/s² feel for normal spins.
                        let brake_accel_deg = if matches!(
                            shuttle.autopilot_mode,
                            AutopilotMode::OrbitInsert | AutopilotMode::AlignOnly
                        ) {
                            50.0f32.max(ang_speed.to_degrees() * 2.2)
                        } else {
                            50.0f32
                        };
                        let brake_accel = brake_accel_deg.to_radians();
                        let new_speed = (ang_speed - brake_accel * rot_dt).max(target_ang_speed);
                        let new_vec = axis * new_speed;
                        let brake_strength = ((ang_speed - target_ang_speed) / 0.35).clamp(0.35, 1.0);
                        rcs_torque -= axis * brake_strength;
                        if shuttle.force_align {
                            shuttle.angular_velocity.x = new_vec.x;
                            shuttle.angular_velocity.y = new_vec.y;
                        } else {
                            shuttle.angular_velocity = new_vec;
                        }

                        let delta_rot = Quat::from_axis_angle(axis, new_speed * rot_dt);
                        transform.rotation = (transform.rotation * delta_rot).normalize();

                        if new_speed <= target_ang_speed + 0.02 {
                            shuttle.tracking_braking = false;
                            if shuttle.force_align {
                                shuttle.angular_velocity.x = 0.0;
                                shuttle.angular_velocity.y = 0.0;
                            } else {
                                shuttle.angular_velocity = Vec3::ZERO;
                            }
                            shuttle.active_track_speed_deg = if shuttle.tracking_brake_to_zero {
                                4.0
                            } else {
                                TARGET_ALIGN_SPEED_DEG
                            };
                        }
                    } else {
                        shuttle.tracking_braking = false;
                        if shuttle.force_align {
                            shuttle.angular_velocity.x = 0.0;
                            shuttle.angular_velocity.y = 0.0;
                        } else {
                            shuttle.angular_velocity = Vec3::ZERO;
                        }
                        shuttle.active_track_speed_deg = if shuttle.tracking_brake_to_zero {
                            4.0
                        } else {
                            TARGET_ALIGN_SPEED_DEG
                        };
                    }
                    if shuttle.force_align {
                        let roll_ctrl_dt = dt_f32.max(1e-9);
                        let prev_roll_z = shuttle.angular_velocity.z;
                        if shuttle.flight_assist {
                            if key_roll.abs() > 1e-4 {
                                let decay = (-SHIP_SAS_SPINUP_RATE * roll_ctrl_dt).exp();
                                shuttle.angular_velocity.z =
                                    key_roll + (shuttle.angular_velocity.z - key_roll) * decay;
                            } else {
                                shuttle.angular_velocity.z *=
                                    (-SHIP_SAS_BRAKE_RATE * roll_ctrl_dt).exp();
                                if shuttle.angular_velocity.z.abs() < 0.002 {
                                    shuttle.angular_velocity.z = 0.0;
                                }
                            }
                            let alpha_z = (shuttle.angular_velocity.z - prev_roll_z) / roll_ctrl_dt;
                            let cmd_z = (key_roll / SHIP_KEY_ROLL_RATE).clamp(-1.0, 1.0);
                            rcs_torque.z = if cmd_z.abs() > 0.01 {
                                let accel_z = (alpha_z / SHIP_SAS_SPINUP_RATE).clamp(-1.0, 1.0);
                                if accel_z.signum() == cmd_z.signum() {
                                    cmd_z.signum() * accel_z.abs().max(0.55 * cmd_z.abs())
                                } else {
                                    accel_z
                                }
                            } else {
                                (alpha_z / SHIP_SAS_SPINUP_RATE).clamp(-1.0, 1.0)
                            };
                        } else {
                            shuttle.angular_velocity.z +=
                                key_roll * SHIP_SAS_OFF_ROLL_ACCEL_MULT * roll_ctrl_dt;
                            rcs_torque.z = (key_roll / SHIP_KEY_ROLL_RATE).clamp(-1.0, 1.0);
                        }
                        let roll_rot_dt = if d_tau > 0.0 { d_tau } else { roll_ctrl_dt as f64 };
                        if shuttle.angular_velocity.z.abs() > 1e-6 {
                            let roll_angle = ((shuttle.angular_velocity.z as f64) * roll_rot_dt)
                                % std::f64::consts::TAU;
                            transform.rotation = (transform.rotation
                                * Quat::from_rotation_z(roll_angle as f32))
                                .normalize();
                        }
                    }
                } else {
                    // PHASE 2: Smooth roll-neutral steering using unified same-timestamp guidance direction.
                    // In `AlignOnly` (`F` / `Ctrl+F`), step with exact simulated `d_tau` so tracking
                    // keeps pace cleanly even at 1000x fast-forward (no 5x clamp lag).
                    let rot_dt = if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
                        ap_rot_dt_f32.max(dt_real_wall)
                    } else if in_autonomous_flight {
                        ap_rot_dt_f32
                    } else if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                        (d_tau as f32).max(1e-6)
                    } else {
                        dt_f32
                    };
                    rot_dt_measured = rot_dt as f64;
                    if to_target_dist > 1.0 {
                        let dir = if let Some(steer_d) = ap_steer_dir {
                            steer_d.as_vec3()
                        } else {
                            let raw_dir = (to_target / to_target_dist).as_vec3();
                            if shuttle.retro_align { -raw_dir } else { raw_dir }
                        };

                        let target_rot = parallel_transport_facing(
                            transform.rotation,
                            dir,
                            orbit_normal_hint,
                        );

                        let mut diff = transform.rotation.inverse() * target_rot;
                        if diff.w < 0.0 {
                            diff = -diff;
                        }
                        let (turn_axis, angle) = diff.to_axis_angle();
                        let angle_deg = angle.to_degrees();

                        // If flipping, transition to decelerating once rotation aligns to retrograde within 1.5 degrees
                        if shuttle.autopilot_phase == AutopilotPhase::Flipping && angle_deg < 1.5 {
                            shuttle.autopilot_phase = AutopilotPhase::Decelerating;
                        }

                        // 1. Time-based smooth acceleration towards target turn speed.
                        let max_turn_speed = if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
                            90.0f32.max(omega_orbit_deg_s * 1.6 + 30.0)
                        } else if shuttle.autopilot_phase == AutopilotPhase::Flipping {
                            60.0f32 // Crisp 60 deg/s turnover flip (~3.5 s proper time inside 4.5 s d_flip budget)
                        } else if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                            if shuttle.align_locked {
                                TARGET_ALIGN_SPEED_DEG.max(omega_orbit_deg_s * 1.6 + TARGET_ALIGN_SPEED_DEG)
                            } else {
                                omega_orbit_deg_s * 1.18 + TARGET_ALIGN_SPEED_DEG
                            }
                        } else {
                            TARGET_ALIGN_SPEED_DEG
                        };

                        let accel = if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                            50.0f32.max(omega_orbit_deg_s * 0.9)
                        } else if shuttle.autopilot_phase == AutopilotPhase::Flipping {
                            80.0f32
                        } else {
                            50.0f32
                        };
                        if shuttle.autopilot_mode == AutopilotMode::AlignOnly && shuttle.align_locked {
                            shuttle.active_track_speed_deg = max_turn_speed;
                        } else {
                            shuttle.active_track_speed_deg =
                                (shuttle.active_track_speed_deg + accel * rot_dt).min(max_turn_speed);

                            // 2. Cubic Hermite ease-out deceleration when acquiring target within 8.0 degrees:
                            // glides smoothly down to just +3% above orbital rate -> dead-center with ZERO snap.
                            let decel_zone_deg = 8.0f32;
                            let min_tracking_speed = 4.5f32.max(omega_orbit_deg_s * 1.03 + 4.5);
                            if angle_deg < decel_zone_deg {
                                let u = (angle_deg / decel_zone_deg).clamp(0.0, 1.0);
                                let smooth_poly = 3.0 * u * u - 2.0 * u * u * u;
                                let allowed_speed =
                                    min_tracking_speed + (max_turn_speed - min_tracking_speed) * smooth_poly;
                                shuttle.active_track_speed_deg =
                                    shuttle.active_track_speed_deg.min(allowed_speed);
                            }
                        }

                        let max_turn = shuttle.active_track_speed_deg.to_radians() * rot_dt;
                        if angle_deg > 0.35 && turn_axis.is_finite() && turn_axis.length_squared() > 0.5 {
                            let axis_norm = turn_axis.normalize();
                            if !shuttle.align_locked {
                                if angle_deg < 8.0 {
                                    // Hermite ease-out deceleration zone: fire counter-thrusters to settle cleanly
                                    let decel_mag = (angle_deg / 8.0).clamp(0.25, 0.85);
                                    rcs_torque -= axis_norm * decel_mag;
                                } else {
                                    // Active slew / flip burn toward target heading
                                    let slew_mag = (shuttle.active_track_speed_deg / max_turn_speed.max(1.0))
                                        .clamp(0.50, 1.0);
                                    rcs_torque += axis_norm * slew_mag;
                                }
                            }
                        }
                        if angle > max_turn && angle > 1e-5 {
                            let t = (max_turn / angle).min(1.0);
                            transform.rotation = transform.rotation.slerp(target_rot, t).normalize();
                        } else {
                            transform.rotation = target_rot;
                            // Only engage post-integration orbital lock AFTER smooth Hermite slew
                            // naturally reaches exact dead-center (eliminates the 2-deg end-of-slew snap)
                            if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                                shuttle.align_locked = true;
                            }
                        }

                        // In Force-Focus (`Ctrl+F`), preserve manual `A`/`E` roll and advance it
                        // using exact simulated proper time `d_tau` so roll scales consistently
                        // with orbital motion at all fast-forward multipliers (including >= 10x).
                        if shuttle.force_align {
                            shuttle.angular_velocity.x = 0.0;
                            shuttle.angular_velocity.y = 0.0;
                            let roll_ctrl_dt = dt_f32.max(1e-9);
                            let prev_roll_z = shuttle.angular_velocity.z;
                            if shuttle.flight_assist {
                                if key_roll.abs() > 1e-4 {
                                    let decay = (-SHIP_SAS_SPINUP_RATE * roll_ctrl_dt).exp();
                                    shuttle.angular_velocity.z =
                                        key_roll + (shuttle.angular_velocity.z - key_roll) * decay;
                                } else {
                                    shuttle.angular_velocity.z *=
                                        (-SHIP_SAS_BRAKE_RATE * roll_ctrl_dt).exp();
                                    if shuttle.angular_velocity.z.abs() < 0.002 {
                                        shuttle.angular_velocity.z = 0.0;
                                    }
                                }
                                let alpha_z = (shuttle.angular_velocity.z - prev_roll_z) / roll_ctrl_dt;
                                let cmd_z = (key_roll / SHIP_KEY_ROLL_RATE).clamp(-1.0, 1.0);
                                rcs_torque.z = if cmd_z.abs() > 0.01 {
                                    let accel_z = (alpha_z / SHIP_SAS_SPINUP_RATE).clamp(-1.0, 1.0);
                                    if accel_z.signum() == cmd_z.signum() {
                                        cmd_z.signum() * accel_z.abs().max(0.55 * cmd_z.abs())
                                    } else {
                                        accel_z
                                    }
                                } else {
                                    (alpha_z / SHIP_SAS_SPINUP_RATE).clamp(-1.0, 1.0)
                                };
                            } else {
                                shuttle.angular_velocity.z +=
                                    key_roll * SHIP_SAS_OFF_ROLL_ACCEL_MULT * roll_ctrl_dt;
                                rcs_torque.z = (key_roll / SHIP_KEY_ROLL_RATE).clamp(-1.0, 1.0);
                            }
                            let roll_rot_dt = if d_tau > 0.0 { d_tau } else { roll_ctrl_dt as f64 };
                            if shuttle.angular_velocity.z.abs() > 1e-6 {
                                let roll_angle = ((shuttle.angular_velocity.z as f64) * roll_rot_dt)
                                    % std::f64::consts::TAU;
                                transform.rotation = (transform.rotation
                                    * Quat::from_rotation_z(roll_angle as f32))
                                    .normalize();
                            }
                        } else {
                            shuttle.angular_velocity = Vec3::ZERO;
                        }
                    }
                }
            } else {
                shuttle.align_to_target = false;
                shuttle.force_align = false;
                shuttle.retro_align = false;
                shuttle.align_locked = false;
                shuttle.tracking_braking = false;
            }
        } else {
            shuttle.align_to_target = false;
            shuttle.force_align = false;
            shuttle.retro_align = false;
            shuttle.align_locked = false;
            shuttle.tracking_braking = false;
        }
    } else if shuttle.flight_assist {
        // Rotational SAS:
        // 1. Keyboard angular velocity damping (zero rebound / bounce-back)
        let omega_before_sas = shuttle.angular_velocity;
        let has_key_rot = key_pitch != 0.0 || key_yaw != 0.0 || key_roll != 0.0;
        if has_key_rot {
            let decay = (-SHIP_SAS_SPINUP_RATE * dt_f32).exp();

            shuttle.angular_velocity.x = key_pitch + (shuttle.angular_velocity.x - key_pitch) * decay;
            shuttle.angular_velocity.y = key_yaw + (shuttle.angular_velocity.y - key_yaw) * decay;
            shuttle.angular_velocity.z = key_roll + (shuttle.angular_velocity.z - key_roll) * decay;
        } else {
            let decay = (-SHIP_SAS_BRAKE_RATE * dt_f32).exp();
            shuttle.angular_velocity *= decay;
            if shuttle.angular_velocity.length() < 0.002 {
                shuttle.angular_velocity = Vec3::ZERO;
            }
        }

        // Capture SAS keyboard spin-up, sustained hold, and opposite-side damping counter-bursts
        if dt_f32 > 1e-9 {
            let alpha_sas = (shuttle.angular_velocity - omega_before_sas) / dt_f32;
            let cmd_norm = Vec3::new(
                (key_pitch / SHIP_KEY_PITCH_RATE).clamp(-1.0, 1.0),
                (key_yaw / SHIP_KEY_YAW_RATE).clamp(-1.0, 1.0),
                (key_roll / SHIP_KEY_ROLL_RATE).clamp(-1.0, 1.0),
            );
            let accel_norm =
                (alpha_sas / SHIP_SAS_SPINUP_RATE).clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
            for axis_i in 0..3 {
                let c = cmd_norm[axis_i];
                let a = accel_norm[axis_i];
                rcs_torque[axis_i] = if c.abs() > 0.01 {
                    if a.signum() == c.signum() {
                        c.signum() * a.abs().max(0.55 * c.abs())
                    } else {
                        a
                    }
                } else {
                    a
                };
            }
        }

        // In extreme compact-object tidal fields exceeding RCS reaction-wheel saturation (> 2.5 rad/s²),
        // gravity-gradient tidal torque can still visibly tug against SAS.
        if let Some(gf) = grav_field {
            if shuttle.landed_body.is_none()
                && !shuttle.gp_singularity_warning
                && gf.dominant_mass_kg > 0.0
                && gf.dominant_rel_from_body.length_squared() > 1.0
            {
                let alpha_tidal = crate::gr::gravity_gradient_tidal_angular_accel_local(
                    gf.dominant_rel_from_body,
                    gf.dominant_mass_kg,
                    transform.rotation,
                );
                let alpha_mag = alpha_tidal.length();
                const RCS_SATURATION_RAD_S2: f32 = 2.5;
                if alpha_mag > RCS_SATURATION_RAD_S2 {
                    let excess = alpha_tidal * ((alpha_mag - RCS_SATURATION_RAD_S2) / alpha_mag);
                    shuttle.angular_velocity =
                        (shuttle.angular_velocity + excess * dt_f32).clamp_length_max(8.0);
                }
            }
        }

        // Apply exact physical axis-angle rotation integration from keyboard angular velocity
        let ang_speed = shuttle.angular_velocity.length();
        if ang_speed > 1e-6 && dt_f32 > 0.0 {
            let axis = shuttle.angular_velocity / ang_speed;
            let delta_rot = Quat::from_axis_angle(axis, ang_speed * dt_f32);
            transform.rotation = (transform.rotation * delta_rot).normalize();
        }

        // 2. Mouse input buffering: physical rate-limiting strictly governed by simulation dt_f32.
        if mouse_pitch != 0.0 || mouse_yaw != 0.0 {
            shuttle.mouse_accum.x += mouse_pitch;
            shuttle.mouse_accum.y += mouse_yaw;
            shuttle.mouse_accum = shuttle.mouse_accum.clamp_length_max(45.0f32.to_radians());
        }

        let accum_len = shuttle.mouse_accum.length();
        if accum_len > 1e-5 && dt_f32 > 0.0 {
            let max_mouse_turn_rate = 2.5f32; // rad/s (~143 deg/s)
            let max_step = max_mouse_turn_rate * dt_f32;
            let step_len = accum_len.min(max_step);
            let dir = shuttle.mouse_accum / accum_len;
            let step = dir * step_len;
            shuttle.mouse_accum -= step;

            let rot_yaw = Quat::from_rotation_y(step.y);
            let rot_pitch = Quat::from_rotation_x(step.x);
            transform.rotation = (transform.rotation * rot_yaw * rot_pitch).normalize();

            let mouse_rate = Vec3::new(step.x / dt_f32, step.y / dt_f32, 0.0);
            rcs_torque += (mouse_rate / 1.1).clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
        }
    } else {
        // RAW SAS OFF: Newtonian rotational inertia (tumbling) + exact Gravity-Gradient Tidal Torque.
        let mouse_accel_scale = 35.0f32;
        let mouse_dv_x = mouse_pitch * mouse_accel_scale * (dt_f32 * 60.0).min(1.0);
        let mouse_dv_y = mouse_yaw * mouse_accel_scale * (dt_f32 * 60.0).min(1.0);
        shuttle.angular_velocity.x += mouse_dv_x;
        shuttle.angular_velocity.y += mouse_dv_y;

        shuttle.angular_velocity.x += key_pitch * SHIP_SAS_OFF_PITCH_ACCEL_MULT * dt_f32;
        shuttle.angular_velocity.y += key_yaw * SHIP_SAS_OFF_YAW_ACCEL_MULT * dt_f32;
        shuttle.angular_velocity.z += key_roll * SHIP_SAS_OFF_ROLL_ACCEL_MULT * dt_f32;

        // In SAS OFF, RCS only fires while the pilot actively commands rotational thrust (zero during free coasting)
        let key_cmd = Vec3::new(
            (key_pitch / SHIP_KEY_PITCH_RATE).clamp(-1.0, 1.0),
            (key_yaw / SHIP_KEY_YAW_RATE).clamp(-1.0, 1.0),
            (key_roll / SHIP_KEY_ROLL_RATE).clamp(-1.0, 1.0),
        );
        let mouse_cmd = if dt_f32 > 1e-9 {
            Vec3::new(mouse_dv_x / dt_f32, mouse_dv_y / dt_f32, 0.0) / 5.0
        } else {
            Vec3::ZERO
        };
        rcs_torque = (key_cmd + mouse_cmd).clamp(Vec3::splat(-1.0), Vec3::splat(1.0));

        // When coasting freely without manual steering input, advance attitude + tidal torque + Schiff
        // precession on one shared proper-time step (`dt_free`) so `ANGULAR:` stays 100% invariant to
        // fast-forward (`50x`/`1000x`) AND never wraps > 180 deg per frame during tight compact orbits.
        let cur_ang_speed = shuttle.angular_velocity.length() as f64;
        let max_safe_dt = if cur_ang_speed > 1.0 {
            (1.2 / cur_ang_speed).min(0.25)
        } else {
            0.25
        };
        let dt_free_f64 = if !has_manual_rot && d_tau > 0.0 {
            d_tau.min(max_safe_dt)
        } else {
            dt_f32 as f64
        };
        let dt_free = dt_free_f64 as f32;
        rot_dt_measured = dt_free_f64;

        let tidal_active = grav_field.filter(|gf| {
            shuttle.landed_body.is_none()
                && !shuttle.gp_singularity_warning
                && gf.dominant_mass_kg > 0.0
                && gf.dominant_rel_from_body.length_squared() > 1.0
        });

        let mut integrated_with_tidal = false;
        if let Some(gf) = tidal_active {
            let alpha0 = crate::gr::gravity_gradient_tidal_angular_accel_local(
                gf.dominant_rel_from_body,
                gf.dominant_mass_kg,
                transform.rotation,
            );
            if alpha0.length_squared() > 1e-12 && dt_free > 0.0 {
                // Symplectic semi-implicit Euler substeps keep high-gradient compact-object tidal
                // pendulums 100% energy-conserving while preserving existing orbital spin momentum
                // (e.g., 4,855 deg/s released via Shift+F around Gaia BH1).
                let omega_nat = alpha0.length().sqrt().max(1.0);
                let substeps = ((omega_nat * dt_free / 0.12).ceil() as usize).clamp(1, 16);
                let h = dt_free / (substeps as f32);
                let spin_cap = shuttle.angular_velocity.length().max(12.0);
                for _ in 0..substeps {
                    let a = crate::gr::gravity_gradient_tidal_angular_accel_local(
                        gf.dominant_rel_from_body,
                        gf.dominant_mass_kg,
                        transform.rotation,
                    );
                    shuttle.angular_velocity =
                        (shuttle.angular_velocity + a * h).clamp_length_max(spin_cap);
                    let ang_speed = shuttle.angular_velocity.length();
                    if ang_speed > 1e-6 {
                        let axis = shuttle.angular_velocity / ang_speed;
                        let delta_rot = Quat::from_axis_angle(axis, ang_speed * h);
                        transform.rotation = (transform.rotation * delta_rot).normalize();
                    }
                }
                integrated_with_tidal = true;
            }
        }

        if !integrated_with_tidal {
            let ang_speed = shuttle.angular_velocity.length();
            if ang_speed > 1e-6 && dt_free > 0.0 {
                let axis = shuttle.angular_velocity / ang_speed;
                let delta_rot = Quat::from_axis_angle(axis, ang_speed * dt_free);
                transform.rotation = (transform.rotation * delta_rot).normalize();
            }
        }
    }

    // Exact Schiff (1960) General Relativistic Gyroscopic Precession (de Sitter geodetic + Kerr
    // Lense–Thirring frame dragging): rotates the ship's inertial gyro reference smoothly in world
    // space during free-flight (both SAS ON and SAS OFF — just like NASA's Gravity Probe B).
    if !shuttle.align_to_target
        && !in_autonomous_flight
        && shuttle.landed_body.is_none()
        && !shuttle.gp_singularity_warning
        && d_tau > 0.0
    {
        if let Some(gf) = grav_field {
            let omega_schiff = gf.schiff_total_omega;
            let omega_mag = omega_schiff.length();
            if omega_mag > 1e-10 {
                // Step Schiff on the exact same `dt_schiff` time base as `rot_dt_measured` in SAS OFF
                // (or `d_tau` in SAS ON when gyro is idle) so `ANGULAR:` stays 100% time-scale invariant.
                let dt_schiff = if !shuttle.flight_assist {
                    rot_dt_measured
                } else if shuttle.angular_velocity.length_squared() < 1e-8 && !has_manual_rot {
                    rot_dt_measured = d_tau.min(0.35 / omega_mag.max(1e-6));
                    rot_dt_measured
                } else {
                    rot_dt_measured
                };
                let angle = (omega_mag * dt_schiff).min(0.35) as f32;
                let axis_world = (omega_schiff / omega_mag).as_vec3();
                transform.rotation =
                    (Quat::from_axis_angle(axis_world, angle) * transform.rotation).normalize();
            }
        }
    }

    shuttle.rcs_torque = rcs_torque.clamp(Vec3::splat(-1.0), Vec3::splat(1.0));

    rot_dt_measured
}

/// Applies post-integration dead-center orbital target lock (`AlignOnly`) and updates
/// proper ship-time angular speed telemetry (`smoothed_angular_speed_deg` & `last_align_ang_vel_local`).
pub(crate) fn finalize_attitude_and_angular_telemetry(
    shuttle: &mut Shuttle,
    transform: &mut Transform,
    upos: &UniversalPosition,
    rel_state: &RelativisticState,
    nav: &crate::navigation::NavigationComputer,
    target_query: &TargetFlightQuery,
    rot_dt_measured: f64,
    dt_real_wall: f32,
) {
    // Post-integration dead-center orbital target lock for `AlignOnly` (`F` / `Ctrl+F`):
    // Re-evaluates the exact compensated end-of-frame line-of-sight AFTER multi-substep
    // curved Leapfrog integration using zero-twist parallel transport so tight orbits at
    // high fast-forward stay dead-center without inducing parasitic roll damping.
    if shuttle.align_to_target
        && shuttle.align_locked
        && shuttle.autopilot_mode == AutopilotMode::AlignOnly
        && !shuttle.tracking_braking
        && shuttle.landed_body.is_none()
    {
        if let Some(target_ent) = nav.target_entity {
            if let Ok((target_upos, _, target_vel_opt, _)) = target_query.get(target_ent) {
                let to_target_post = crate::coords::relative_pos_compensated(
                    target_upos.0,
                    upos.0,
                    shuttle.position_residual,
                );
                let dist_post = to_target_post.length();
                if dist_post > 1.0 {
                    let raw_dir_post = (to_target_post / dist_post).as_vec3();
                    let dir_post = if shuttle.retro_align { -raw_dir_post } else { raw_dir_post };
                    let tgt_v = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                    let v_rel = rel_state.velocity - tgt_v;
                    let n = to_target_post.cross(v_rel).normalize_or_zero().as_vec3();
                    let orbit_normal_hint = (n.length_squared() > 0.5).then_some(n);
                    transform.rotation = parallel_transport_facing(
                        transform.rotation,
                        dir_post,
                        orbit_normal_hint,
                    );
                }
            }
        }
    }

    // Angular speed computation & momentum capture (exact proper ship-time rotation rate)
    if rot_dt_measured > 1e-7 {
        let q_curr = quat_to_dquat(transform.rotation);
        let q_prev = quat_to_dquat(shuttle.prev_rotation);
        let rot_diff = q_curr * q_prev.inverse();
        let v = DVec3::new(rot_diff.x, rot_diff.y, rot_diff.z);
        let angle_rad = 2.0 * v.length().atan2(rot_diff.w.abs());
        let inst_deg_s = (angle_rad / rot_dt_measured).to_degrees() as f32;

        // Wall-clock EMA smoothing (~0.12 s) so readout stays responsive even in 0.005x slow-mo
        let alpha = (1.0 - (-8.0 * dt_real_wall).exp()).clamp(0.0, 1.0);
        shuttle.smoothed_angular_speed_deg =
            shuttle.smoothed_angular_speed_deg * (1.0 - alpha) + inst_deg_s * alpha;

        if inst_deg_s < 0.05 && shuttle.smoothed_angular_speed_deg < 0.05 {
            shuttle.smoothed_angular_speed_deg = 0.0;
        }

        if shuttle.align_to_target && !shuttle.tracking_braking {
            let mut q_local = shuttle.prev_rotation.inverse() * transform.rotation;
            if q_local.w < 0.0 {
                q_local = -q_local;
            }
            let (axis, angle_f32) = q_local.to_axis_angle();
            if angle_f32.is_finite() && axis.is_finite() && angle_f32 > 1e-6 {
                let omega = (angle_f32 as f64 / rot_dt_measured).min(200.0) as f32;
                shuttle.last_align_ang_vel_local = axis.normalize() * omega;
            } else {
                shuttle.last_align_ang_vel_local = Vec3::ZERO;
            }
        }
    }
    shuttle.prev_rotation = transform.rotation;
}
