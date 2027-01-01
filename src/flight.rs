mod attitude;
mod autopilot;
mod gravity;

pub use attitude::{align_shuttle_to_surface, initiate_target_alignment, TARGET_ALIGN_SPEED_DEG};
#[cfg_attr(not(test), allow(unused_imports))]
pub use attitude::{parallel_transport_facing, target_rotation_facing};
pub use autopilot::{
    calculate_exponential_brake_stopping_distance, choose_orbit_insertion_tangent,
    compute_autopilot_flight_plan, compute_live_autopilot_steer_dir,
    compute_relativistic_circular_orbit_speed, predict_entity_world_state, safe_clamp_f64,
    target_arrival_distance, AutopilotFlightPlan, AutopilotMode, AutopilotPhase,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub use autopilot::{
    select_autopilot_proper_accel, solve_brachistochrone_peak_rapidity,
    solve_hyperdrive_peak_rapidity,
};
pub use gravity::SHUTTLE_BELLY_CLEARANCE;

use attitude::{
    finalize_attitude_and_angular_telemetry, initiate_target_alignment_smart,
    step_angular_dynamics,
};
use autopilot::resolve_local_reference_velocity;
use gravity::{resolve_surface_collisions, step_gravity_and_position_integration};
pub use gravity::relativistic_kinematics_system;

use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use bevy::window::{PresentMode, PrimaryWindow};
use crate::camera::{CameraViewMode, SpaceCamera};
use crate::coords::UniversalPosition;
use crate::relativity::{RelativisticConfig, RelativisticState};

pub(crate) type TargetFlightQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static UniversalPosition,
        Option<&'static crate::celestial::CelestialBody>,
        Option<&'static crate::celestial::BodyVelocity>,
        Option<&'static crate::celestial::NavTarget>,
    ),
    (With<crate::celestial::NavTarget>, Without<Shuttle>),
>;

pub(crate) type CelestialFlightQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static UniversalPosition,
        &'static crate::celestial::CelestialBody,
        Option<&'static crate::celestial::BodyVelocity>,
        Option<&'static crate::celestial::AxialRotation>,
        Option<&'static Transform>,
        Option<&'static crate::celestial::EllipsoidRadii>,
        Option<&'static crate::celestial::KeplerOrbit>,
        Option<&'static crate::raytrace::GravitatingCompactObject>,
        Option<&'static crate::celestial::GravityHarmonics>,
        Option<&'static crate::coords::UniversalPositionResidual>,
    ),
    Without<Shuttle>,
>;

#[derive(Resource, Default)]
pub struct SimulationPause(pub bool);

pub fn pause_toggle_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut pause: ResMut<SimulationPause>,
    loading_tracker: Option<Res<crate::ui::StartupLoadingTracker>>,
) {
    if loading_tracker.as_ref().map_or(false, |t| !t.is_loaded) {
        return;
    }
    if keyboard.just_pressed(KeyCode::Backspace) || keyboard.just_pressed(KeyCode::F1) {
        pause.0 = !pause.0;
    }
}

/// Shared per-frame proper-time and coordinate-time increments computed once by `shuttle_time_system`
/// and consumed by `shuttle_input_system`.
/// During autonomous Hyperdrive/Lorentz flight, `shuttle_time_system` smoothly narrows `d_tau` right
/// before critical phase boundaries (midcourse flip, warp-drop braking, orbital insertion) so trajectories
/// stay 100% invariant to `time_scale` (`0.005×`–`5×`), framerate, and extreme `γ` with zero overshoot.
#[derive(Resource, Debug, Clone, Copy)]
pub struct SimulationStepState {
    pub d_tau: f64,
    pub dt_coordinate: f64,
    pub throttled_for_autopilot: bool,
}

impl Default for SimulationStepState {
    fn default() -> Self {
        Self {
            d_tau: 0.0,
            dt_coordinate: 0.0,
            throttled_for_autopilot: false,
        }
    }
}

/// Advances simulation time across coordinate and proper time frames in strict synchrony
/// with celestial orbital mechanics and axial rotation. Runs at the very start of the
/// update chain so all systems (planets, moons, shuttle, targeting) evaluate at the exact
/// same timestamp, eliminating any 1-frame orbital jump when pausing or unpausing.
pub fn shuttle_time_system(
    time: Res<Time>,
    pause: Res<SimulationPause>,
    config: Res<RelativisticConfig>,
    nav: Option<Res<crate::navigation::NavigationComputer>>,
    loading_tracker: Option<Res<crate::ui::StartupLoadingTracker>>,
    grav_field: Option<Res<crate::gr::GravitationalFieldState>>,
    mut step_state: Option<ResMut<SimulationStepState>>,
    mut query: Query<(&Shuttle, &mut RelativisticState)>,
) {
    if pause.0 || loading_tracker.as_ref().map_or(false, |t| !t.is_loaded) {
        if let Some(ref mut st) = step_state {
            st.d_tau = 0.0;
            st.dt_coordinate = 0.0;
            st.throttled_for_autopilot = false;
        }
        return;
    }
    // Use the exact same f64 clamped dt_frame across all simulation systems so celestial orbits
    // and shuttle motion stay bit-for-bit synchronized even during frame hitches.
    let dt_frame = time.delta_secs_f64().min(0.05);
    let raw_d_tau = dt_frame * config.time_scale;

    for (shuttle, mut rel_state) in query.iter_mut() {
        let mut d_tau = raw_d_tau;
        let mut throttled = false;

        let in_autonomous = matches!(
            shuttle.autopilot_mode,
            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
        );
        if in_autonomous && raw_d_tau > 1e-6 {
            let nav_dist = nav.as_ref().map(|n| n.distance_m).unwrap_or(f64::MAX);
            let nav_rel_speed = nav.as_ref().map(|n| n.relative_speed).unwrap_or(0.0);
            let arrival_dist = shuttle.flight_plan.planned_arrival_dist_m.max(400.0);
            let rem_dist = (nav_dist - arrival_dist).max(0.0);
            let accel = shuttle.flight_plan.planned_accel.max(50.0);
            let gamma = rel_state.gamma.max(1.0);
            let eff_speed = if nav.is_some() {
                nav_rel_speed.max(1.0)
            } else {
                rel_state.velocity.length().max(1.0)
            };
            let coord_speed = gamma * eff_speed;

            match (shuttle.autopilot_mode, shuttle.autopilot_phase) {
                (AutopilotMode::Hyperdrive | AutopilotMode::Lorentz, AutopilotPhase::PreBraking) => {
                    // Throttle fast-forward (up to 1000x) during pre-launch velocity cancel so angular
                    // & linear dampers stay synchronized without multi-second coordinate leaps.
                    let max_d_tau = 0.05;
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Hyperdrive | AutopilotMode::Lorentz, AutopilotPhase::Calculating) => {
                    // Calculating runs on a 0.55 s wall-clock display timer; cap coordinate step so
                    // 100x-1000x fast-forward never accumulates minutes of drift before launch.
                    let max_d_tau = 0.015;
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Hyperdrive | AutopilotMode::Lorentz, AutopilotPhase::Aligning) => {
                    // Match pre-launch alignment slew cap so ship finishes pointing cleanly at any time_scale.
                    let max_d_tau = 0.05;
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Hyperdrive, AutopilotPhase::Accelerating | AutopilotPhase::Cruising) => {
                    // Exact cancellation-free continuous-time exponential stopping distance + protective cushion
                    let c_scale = (config.c / crate::relativity::REAL_C).clamp(1e-6, 1.0);
                    let target_vel_est = nav
                        .as_ref()
                        .map(|n| rel_state.velocity - n.relative_velocity)
                        .unwrap_or(DVec3::ZERO);
                    let tgt_beta = (target_vel_est.length() / config.c).clamp(0.0, 0.999_999_999);
                    let tgt_gamma = 1.0 / (1.0 - tgt_beta * tgt_beta).sqrt();
                    let theta_rel = crate::relativity::exact_relative_rapidity(
                        rel_state.rapidity,
                        rel_state.velocity,
                        rel_state.beta,
                        rel_state.gamma,
                        target_vel_est,
                        config.c,
                    )
                    .length();
                    let s_brake_cont = ((config.c / 4.0) * theta_rel.sinh().atan()) / tgt_gamma;
                    let safety_pad = if arrival_dist <= 150_000.0 {
                        5_000.0
                    } else {
                        safe_clamp_f64(
                            arrival_dist * 0.08,
                            15_000_000.0 * c_scale,
                            40_000_000.0 * c_scale,
                        )
                    };
                    let step_frac = if arrival_dist <= 150_000.0 { 0.10 } else { 0.22 };
                    let dist_to_trigger = (rem_dist - (s_brake_cont + safety_pad))
                        .max((arrival_dist * 0.10).min(25_000_000.0 * c_scale));
                    let max_step_dist = (dist_to_trigger * step_frac).max(50.0);
                    let vel_cap = max_step_dist / coord_speed;
                    let accel_cap = (max_step_dist / (gamma * accel)).sqrt();
                    let max_d_tau = vel_cap.min(accel_cap).max(1e-15);
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Hyperdrive, AutopilotPhase::EmergencyBraking) => {
                    // Cap high-gamma braking steps so γ_old * c * d_tau <= 1,500 km per frame (0.005 ls),
                    // keeping discrete Riemann braking tight to the exact continuous integral at any γ
                    // (eliminates high-γ overshoot / moon collision even at γ = 28,500+ or 5x fast-forward).
                    let dist_cap_tau = ((rem_dist.max(arrival_dist * 0.15) * 0.22) / coord_speed).max(1e-15);
                    let gamma_cap_tau = if gamma > 1.5 {
                        (0.005 / gamma).max(1e-15)
                    } else {
                        0.02
                    };
                    let max_d_tau = dist_cap_tau.min(gamma_cap_tau);
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Lorentz, AutopilotPhase::Accelerating) => {
                    // Match `shuttle_input_system`'s exact moving-target stopping distance & flip distance
                    // bit-for-bit so `shuttle_time_system` never prematurely freezes time before flip.
                    let target_vel_est = nav
                        .as_ref()
                        .map(|n| rel_state.velocity - n.relative_velocity)
                        .unwrap_or(DVec3::ZERO);
                    let tgt_beta = (target_vel_est.length() / config.c).clamp(0.0, 0.999_999_999);
                    let tgt_gamma = 1.0 / (1.0 - tgt_beta * tgt_beta).sqrt();
                    let rel_gamma = crate::relativity::exact_relative_rapidity(
                        rel_state.rapidity,
                        rel_state.velocity,
                        rel_state.beta,
                        rel_state.gamma,
                        target_vel_est,
                        config.c,
                    )
                    .length()
                    .cosh();
                    let d_stop = (config.c * config.c * (rel_gamma - 1.0)) / (accel * tgt_gamma);
                    let d_flip = gamma * nav_rel_speed * 4.5;
                    let dist_to_flip = (rem_dist - (d_stop + d_flip)).max(arrival_dist * 0.20);
                    let max_step_dist = (dist_to_flip * 0.22).max(50.0);
                    let vel_cap = max_step_dist / coord_speed;
                    let accel_cap = (max_step_dist / (gamma * accel)).sqrt();
                    let max_d_tau = vel_cap.min(accel_cap).max(1e-14);
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Lorentz, AutopilotPhase::Flipping) => {
                    // Keep flip rotation crisp & smooth at any fast-forward speed (<= 3°/frame at 60°/s)
                    // without overshooting retrograde or stalling into multi-second wall-clock turns.
                    let max_d_tau = 0.05;
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Lorentz | AutopilotMode::Hyperdrive, AutopilotPhase::Decelerating | AutopilotPhase::TerminalApproach) => {
                    let max_step_dist = (rem_dist.max(arrival_dist * 0.15) * 0.22).max(25.0);
                    let vel_cap = max_step_dist / coord_speed;
                    let accel_cap = (max_step_dist / (gamma * accel)).sqrt();
                    // Guard against single-frame gravitational rapidity spikes at 500x-1000x near
                    // compact objects (e.g., Sagittarius A* / Gaia BH1).
                    let grav_cap = if shuttle.current_grav_accel > 10.0 {
                        (0.05 * config.c / (gamma * shuttle.current_grav_accel)).max(1e-8)
                    } else {
                        f64::MAX
                    };
                    let phase_cap = if shuttle.autopilot_phase == AutopilotPhase::TerminalApproach {
                        0.10
                    } else {
                        f64::MAX
                    };
                    // Keep per-frame rapidity drop Δθ = (a/c) * d_tau <= 0.006 (~0.3% discrete
                    // Euler vs continuous hyperbolic braking error, 5x smaller than the 1.5%
                    // lead_margin) so 20x-1000x fast-forward during low-FPS hitches never
                    // accumulates overshoot and slams into the destination star or planet.
                    let rap_cap = if shuttle.autopilot_mode == AutopilotMode::Lorentz
                        && shuttle.autopilot_phase == AutopilotPhase::Decelerating
                    {
                        (0.006 * config.c / accel).max(1e-6)
                    } else {
                        f64::MAX
                    };
                    let max_d_tau = vel_cap
                        .min(accel_cap)
                        .min(grav_cap)
                        .min(phase_cap)
                        .min(rap_cap)
                        .max(1e-8);
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::OrbitInsert, _) => {
                    // Keep orbital angular turn <= 0.006 rad (~0.34 deg) per frame during physical
                    // insertion burns so the ship's 65 deg/s attitude thrusters (~1.0 deg/frame)
                    // effortlessly stay locked onto the orbital burn vector even at 12 r_s around Gaia BH1.
                    let v_orb = shuttle.orbit_target_speed_m_s.max(eff_speed).max(100.0);
                    let r_orb = nav_dist.max(1_000.0);
                    let ang_cap = (0.006 * r_orb) / (gamma * v_orb);
                    let max_d_tau = 0.025_f64.min(ang_cap).max(1e-7);
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                _ => {}
            }
        }

        rel_state.proper_time += d_tau;
        let dt_coordinate = if shuttle.gp_active_body.is_some() {
            // Exact Gullstrand–Painlevé time relation: dT_GP = γ_loc * dτ (finite & smooth across r = r_s)
            shuttle.gp_local_rapidity.length().cosh().max(1.0) * d_tau
        } else {
            let grav_gamma = grav_field
                .as_ref()
                .map(|gf| gf.grav_gamma.max(1.0))
                .unwrap_or(1.0);
            rel_state.gamma * grav_gamma * d_tau
        };
        rel_state.coordinate_time += dt_coordinate;

        if let Some(ref mut st) = step_state {
            st.d_tau = d_tau;
            st.dt_coordinate = dt_coordinate;
            st.throttled_for_autopilot = throttled;
        }
    }
}

#[derive(Resource)]
pub struct FpsTracker {
    pub smoothed_fps: f64,
    pub smoothed_frame_time_ms: f64,
    pub recent_texture_op: Option<(String, std::time::Instant)>,
}

impl Default for FpsTracker {
    fn default() -> Self {
        Self {
            smoothed_fps: 60.0,
            smoothed_frame_time_ms: 16.6,
            recent_texture_op: None,
        }
    }
}

impl FpsTracker {
    pub fn record_texture_op(&mut self, description: String) {
        self.recent_texture_op = Some((description, std::time::Instant::now()));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fps_tracking_system(
    time: Res<Time>,
    mut tracker: ResMut<FpsTracker>,
    perf_telemetry: Option<Res<crate::perf::PerfTelemetryState>>,
    mut perf_diag: Option<ResMut<crate::perf::RenderPerfDiagnostics>>,
    optics: Option<Res<crate::relativity::RelativisticOpticsConfig>>,
    nav: Option<Res<crate::navigation::NavigationComputer>>,
    engine_light: Option<Res<MainEngineLightState>>,
    shuttle_query: Query<&RelativisticState, With<Shuttle>>,
    camera_query: Query<&crate::camera::SpaceCamera>,
    rcs_cloud_query: Query<&RcsParticleCloud>,
) {
    let dt = time.delta_secs_f64();
    if dt > 0.0001 {
        let current_fps = 1.0 / dt;
        let current_ms = dt * 1000.0;
        // Consistent ~0.2s time constant exponential smoothing across any FPS
        let alpha = (1.0 - (-5.0 * dt).exp()).clamp(0.01, 1.0);
        tracker.smoothed_fps = tracker.smoothed_fps * (1.0 - alpha) + current_fps * alpha;
        tracker.smoothed_frame_time_ms =
            tracker.smoothed_frame_time_ms * (1.0 - alpha) + current_ms * alpha;

        // Diagnostic Performance Alert: Detect frame time hitch exceeding 50ms (drops below 20 FPS)
        // Suppresses alerts during the first 3.0 seconds of engine startup (asset loading & shader pipeline compilation)
        if current_ms >= 50.0 && time.elapsed_secs() > 3.0 {
            let now = std::time::Instant::now();
            let mut suppressed_note = String::new();
            if let Some(ref mut diag) = perf_diag {
                if let Some(last) = diag.last_hitch_log {
                    if now.duration_since(last).as_secs_f64() < 0.5 {
                        diag.suppressed_hitches = diag.suppressed_hitches.saturating_add(1);
                        if current_ms > diag.worst_suppressed_ms {
                            diag.worst_suppressed_ms = current_ms;
                        }
                        return;
                    }
                }
                if diag.suppressed_hitches > 0 {
                    suppressed_note = format!(
                        " (+{} hitches in last 0.5s, peak {:.1} ms)",
                        diag.suppressed_hitches, diag.worst_suppressed_ms
                    );
                    diag.suppressed_hitches = 0;
                    diag.worst_suppressed_ms = 0.0;
                }
                diag.last_hitch_log = Some(now);
            }

            let hw = perf_telemetry
                .as_deref()
                .map(|p| p.hardware_snapshot())
                .unwrap_or_default();
            let bottleneck = crate::perf::classify_bottleneck(
                hw.gpu_util_pct,
                hw.cpu_core_pct,
                hw.cpu_total_pct,
            );
            let gpu_pct_str = hw
                .gpu_util_pct
                .map(|g| format!("{:.0}%", g))
                .unwrap_or_else(|| "N/A".to_string());
            let cpu_pct_str = hw
                .cpu_core_pct
                .map(|c| format!("{:.0}%", c))
                .unwrap_or_else(|| "N/A".to_string());

            let (sky_str, shd_str, star_rebucket_note) = if let Some(ref diag) = perf_diag {
                let sky = if diag.sky_curved {
                    let body = if diag.curved_body_name.is_empty() {
                        "Compact"
                    } else {
                        diag.curved_body_name.as_str()
                    };
                    format!(
                        "Curved({} @ {:.1}r_s, fg={}, max_cell={})",
                        body, diag.curved_dist_rs, diag.curved_fg_stars, diag.star_max_cell
                    )
                } else {
                    format!(
                        "Flat(entries={}, max_cell={})",
                        diag.star_entries, diag.star_max_cell
                    )
                };
                let shd = if diag.shadows_rt {
                    format!(
                        "RT-BVH(lights={}, occ={})",
                        diag.active_dir_lights, diag.local_shadow_occluders
                    )
                } else {
                    format!("Raster(lights={})", diag.active_dir_lights)
                };
                let rebucket = diag
                    .recent_star_rebucket
                    .as_ref()
                    .and_then(|(desc, ts)| {
                        let age_ms = ts.elapsed().as_secs_f64() * 1000.0;
                        if age_ms < 1500.0 {
                            Some(format!("StarRebucket '{}' ({:.0} ms ago)", desc, age_ms))
                        } else {
                            None
                        }
                    });
                (sky, shd, rebucket)
            } else {
                ("Unknown".to_string(), "Unknown".to_string(), None)
            };

            let rcs_puffs = rcs_cloud_query
                .get_single()
                .map(|c| c.puffs.len())
                .unwrap_or(0);
            let plume_str = engine_light
                .as_deref()
                .map(|e| {
                    if e.active_throttle > 0.02 || e.ghost_count > 0 {
                        format!(
                            "ON(thr={:.2}, ghosts={}, rcs={})",
                            e.active_throttle, e.ghost_count, rcs_puffs
                        )
                    } else {
                        format!("IDLE(rcs={})", rcs_puffs)
                    }
                })
                .unwrap_or_else(|| format!("IDLE(rcs={})", rcs_puffs));

            let cam_str = camera_query
                .get_single()
                .map(|c| {
                    let mode = match c.mode {
                        crate::camera::CameraViewMode::Cockpit => "Cockpit",
                        crate::camera::CameraViewMode::Chase => "Chase",
                    };
                    format!("{}({:.1}x)", mode, c.optical_zoom)
                })
                .unwrap_or_else(|_| "Unknown".to_string());

            let gamma = shuttle_query
                .get_single()
                .map(|r| r.gamma)
                .unwrap_or(1.0);
            let (aber_str, dop_str) = optics
                .as_deref()
                .map(|o| {
                    (
                        if o.aberration_enabled { "ON" } else { "OFF" },
                        if o.doppler_enabled { "ON" } else { "OFF" },
                    )
                })
                .unwrap_or(("?", "?"));
            let loc_str = nav
                .as_deref()
                .map(|n| {
                    let body = n
                        .closest_body_name
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or(n.target_name.as_str());
                    let alt = n
                        .closest_altitude_m
                        .or(n.altitude_m)
                        .map(crate::navigation::format_nav_distance)
                        .unwrap_or_else(|| "N/A".to_string());
                    format!("{} ({})", body, alt)
                })
                .unwrap_or_else(|| "Space".to_string());

            let tex_note = tracker.recent_texture_op.as_ref().and_then(|(op_desc, ts)| {
                let elapsed_ms = ts.elapsed().as_secs_f64() * 1000.0;
                if elapsed_ms < 1500.0 {
                    Some(format!("Tex '{}' ({:.0} ms ago)", op_desc, elapsed_ms))
                } else {
                    None
                }
            });
            let recent_events = match (tex_note, star_rebucket_note) {
                (Some(t), Some(s)) => format!(" -> Recent: {}; {}", t, s),
                (Some(t), None) => format!(" -> Recent: {}", t),
                (None, Some(s)) => format!(" -> Recent: {}", s),
                (None, None) => String::new(),
            };

            warn!(
                "[PerfAlert] Hitch {:.1} ms ({:.1} FPS, avg {:.1}){}: {} (GPU={} CPU={}) | Sky={} | Shd={} | Plumes={} | Cam={} | γ={:.2} Aber={} Dop={} | Loc={}{}",
                current_ms,
                current_fps,
                tracker.smoothed_fps,
                suppressed_note,
                bottleneck,
                gpu_pct_str,
                cpu_pct_str,
                sky_str,
                shd_str,
                plume_str,
                cam_str,
                gamma,
                aber_str,
                dop_str,
                loc_str,
                recent_events,
            );
        }
    }
}

pub fn vsync_toggle_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    // F2 toggles between VSync (synced to monitor refresh rate) and uncapped framerate
    if keyboard.just_pressed(KeyCode::F2) {
        if let Ok(mut window) = windows.get_single_mut() {
            let is_vsync = matches!(
                window.present_mode,
                PresentMode::AutoVsync | PresentMode::Fifo | PresentMode::FifoRelaxed
            );
            window.present_mode = if is_vsync {
                PresentMode::AutoNoVsync
            } else {
                PresentMode::AutoVsync
            };
        }
    }
}

pub const DEFAULT_BOOST_ACCEL_M_S2: f64 = 25_000_000.0; // Default manual boost proper acceleration (25 Mm/s²)
pub const MIN_BOOST_ACCEL_M_S2: f64 = 2.0e3;            // Minimum tunable boost acceleration (2.0 km/s²)
pub const MAX_BOOST_ACCEL_M_S2: f64 = 1.0e10;           // Maximum tunable boost acceleration (10 Gm/s²)

// ==============================================================================
// SHIP ROTATIONAL CONTROL CONFIGURATION (Keyboard Pitch / Yaw / Roll)
// ==============================================================================
// Single source of truth shared across SAS ON, SAS OFF, Ctrl+F Force-Focus roll,
// and RCS thruster throttle normalization:
pub const SHIP_KEY_PITCH_RATE: f32 = 1.8; // Max SAS ON pitch speed (rad/s, ~103 deg/s)
pub const SHIP_KEY_YAW_RATE: f32 = 1.8;   // Max SAS ON yaw speed (rad/s, ~103 deg/s)
pub const SHIP_KEY_ROLL_RATE: f32 = 2.0;  // Max SAS ON roll speed (rad/s, ~115 deg/s)

// Direct rotational acceleration multipliers in SAS OFF (accel = rate * mult rad/s^2):
pub const SHIP_SAS_OFF_PITCH_ACCEL_MULT: f32 = 2.5;
pub const SHIP_SAS_OFF_YAW_ACCEL_MULT: f32 = 2.5;
pub const SHIP_SAS_OFF_ROLL_ACCEL_MULT: f32 = 2.5;

// Rotational SAS spin-up & braking damping rates (1/s):
pub const SHIP_SAS_SPINUP_RATE: f32 = 6.0;
pub const SHIP_SAS_BRAKE_RATE: f32 = 8.0;

/// Main player-controlled space shuttle physics & flight-control state.
#[derive(Component)]
pub struct Shuttle {
    /// Pilot-tunable manual afterburner/boost proper acceleration in m/s² (Keys `1`/`&` decrease, `2`/`é` increase)
    pub boost_accel_m_s2: f64,
    pub angular_velocity: Vec3,
    pub prev_rotation: Quat,
    /// Mouse rotation buffer for physical rate-limiting in slow motion
    pub mouse_accum: Vec2,
    pub smoothed_angular_speed_deg: f32,
    pub current_proper_accel: f64,
    pub current_grav_accel: f64,
    pub flight_assist: bool,
    pub boost_active: bool,
    pub braking_active: bool,
    pub thruster_forward: f32,
    pub thruster_strafe: f32,
    pub thruster_vertical: f32,
    /// Normalized local rotational RCS torque command in `[-1.0, 1.0]` (`+X` pitch up, `+Y` yaw left, `+Z` roll left)
    pub rcs_torque: Vec3,
    /// Normalized local translational RCS thrust command in `[-1.0, 1.0]` (`+X` right, `+Y` up, `+Z` retro/aft)
    pub rcs_linear: Vec3,
    pub mouse_sensitivity: Vec2,
    /// Cruise control / Autopilot locks:
    /// -1.0 for reverse cruise, +1.0 for forward cruise, 0.0 for none
    pub locked_thrust_dir: f32,
    pub locked_boost: bool,
    /// Automated alignment to current navigation target (Key F)
    pub align_to_target: bool,
    /// Persistent Force-Focus lock (Ctrl+F): focuses even behind obstacles and stays locked
    /// while rolling (`A`/`E`) or maneuvering; cleared by `F`, `T`, `Y`, `G` or target clear.
    pub force_align: bool,
    /// True when Retro-Focus (`Alt+F`) is active: locks the ship's TAIL (`+Z`) onto the target so
    /// the nose (`-Z`) points directly away toward the Universe (full main-engine escape posture).
    pub retro_align: bool,
    /// True once `AlignOnly` has acquired the target (`< 2°`) so orbital angular tracking follows
    /// circular/elliptical orbits dead-center without lagging behind the 30°/s acquisition slew cap.
    pub align_locked: bool,
    /// Instantaneous local-frame angular velocity (rad/s) measured during target alignment (`F`/`Ctrl+F`),
    /// transferred into `angular_velocity` when releasing lock with `Shift+F` to preserve spin momentum.
    pub last_align_ang_vel_local: Vec3,
    /// Active target tracking turn speed in deg/s (default: TARGET_ALIGN_SPEED_DEG = 30.0)
    pub active_track_speed_deg: f32,
    /// Two-phase target tracking: when true, RCS thrusters first brake existing fast spin
    /// along its current direction before pivoting to target.
    pub tracking_braking: bool,
    /// Whether initial braking should stop completely at zero (if spinning away from target)
    /// or stop at 30 deg/s (if already spinning towards target).
    pub tracking_brake_to_zero: bool,
    /// Autopilot high-level flight mode
    pub autopilot_mode: AutopilotMode,
    /// Current phase within the autonomous autopilot state machine
    pub autopilot_phase: AutopilotPhase,
    /// When true, holding X brakes relative to the universal Sun frame (Shift+X) rather than target
    pub brake_to_universal: bool,
    /// Celestial body on which the shuttle is currently landed/docked
    pub landed_body: Option<Entity>,
    /// Unit normal vector in the planet's local body frame at the touchdown site
    pub landed_local_normal: DVec3,
    /// Timer for line-of-sight occlusion warning banner (in seconds)
    pub occlusion_warning_timer: f32,
    /// Timer for orbit-insertion safety inhibition banner (in seconds)
    pub orbit_warning_timer: f32,
    /// Diagnostic reason when `[J]` orbit insertion cannot engage (e.g. inside photon sphere)
    pub orbit_warning_msg: String,
    /// Locked orbital radius (meters from body center) captured when `[J]` is pressed so
    /// circular orbit insertion holds the exact altitude chosen by the pilot.
    pub orbit_target_radius_m: f64,
    /// Last target entity tracked by `align_to_target`, so switching targets (`T`/`Y`/`G`)
    /// smoothly slews the ship at 30°/s instead of snapping instantaneously.
    pub last_aligned_target: Option<Entity>,
    /// Live target circular orbital speed (m/s) during `AutopilotMode::OrbitInsert`
    pub orbit_target_speed_m_s: f64,
    /// Remaining Δv (m/s) to reach circular orbit during `AutopilotMode::OrbitInsert`
    pub orbit_remaining_dv_m_s: f64,
    /// Locked orbital plane tangent hint chosen when `[J]` is pressed so orbital plane stays steady
    pub orbit_tangent_hint: DVec3,
    /// Previous autopilot mode for change-detection logging
    pub prev_autopilot_mode: AutopilotMode,
    /// Previous autopilot phase for change-detection logging
    pub prev_autopilot_phase: AutopilotPhase,
    /// Timer for periodic diagnostic logging during autonomous flight
    pub last_ap_log_timer: f32,
    /// Last retro-burn state for change-detection logging in Lorentz decelerating phase
    pub last_need_burn: bool,
    /// Previous manual boost state for diagnostic flight logging
    pub prev_manual_boost: bool,
    /// Previous manual brake state for diagnostic flight logging
    pub prev_manual_brake: bool,
    /// Pre-calculated predictive intercept & relativistic trajectory plan for Hyperdrive / Lorentz
    pub flight_plan: AutopilotFlightPlan,
    /// Low-order Knuth TwoSum residual (in meters) paired with `UniversalPosition(hi)` for
    /// 106-bit double-double position accuracy at kilolight-year coordinates (eliminates f64 ULP
    /// freezing during slow-motion near RX J1856.5-3754 and Gaia BH1).
    pub position_residual: DVec3,
    /// Active strong-field compact body (`r < 100 r_s`) currently integrated via the exact
    /// horizon-penetrating Gullstrand–Painlevé / Kerr-Schild "River Model" integrator.
    pub gp_active_body: Option<Entity>,
    /// Local inertial raindrop-frame rapidity `ζ_loc` (`|v_loc| = c tanh(‖ζ_loc‖) < c` everywhere,
    /// even inside `r < r_s` where the spacetime river exceeds `c`).
    pub gp_local_rapidity: DVec3,
    /// Body-relative Gullstrand–Painlevé coordinate velocity `v_coord = v_loc + v_river` (m/s).
    pub gp_coord_velocity: DVec3,
    /// True when the ship has reached the tidal singularity core floor (`r <= 0.05 r_s`) inside a Black Hole.
    pub gp_singularity_warning: bool,
}

impl Default for Shuttle {
    fn default() -> Self {
        Self {
            boost_accel_m_s2: DEFAULT_BOOST_ACCEL_M_S2,
            angular_velocity: Vec3::ZERO,
            prev_rotation: Quat::IDENTITY,
            mouse_accum: Vec2::ZERO,
            smoothed_angular_speed_deg: 0.0,
            current_proper_accel: 0.0,
            current_grav_accel: 0.0,
            flight_assist: true,
            boost_active: false,
            braking_active: false,
            brake_to_universal: false,
            landed_body: None,
            landed_local_normal: DVec3::Y,
            occlusion_warning_timer: 0.0,
            orbit_warning_timer: 0.0,
            orbit_warning_msg: String::new(),
            orbit_target_radius_m: 0.0,
            last_aligned_target: None,
            orbit_target_speed_m_s: 0.0,
            orbit_remaining_dv_m_s: 0.0,
            orbit_tangent_hint: DVec3::X,
            prev_autopilot_mode: AutopilotMode::Off,
            prev_autopilot_phase: AutopilotPhase::Idle,
            last_ap_log_timer: 0.0,
            last_need_burn: false,
            prev_manual_boost: false,
            prev_manual_brake: false,
            flight_plan: AutopilotFlightPlan::default(),
            position_residual: DVec3::ZERO,
            gp_active_body: None,
            gp_local_rapidity: DVec3::ZERO,
            gp_coord_velocity: DVec3::ZERO,
            gp_singularity_warning: false,
            thruster_forward: 0.0,
            thruster_strafe: 0.0,
            thruster_vertical: 0.0,
            rcs_torque: Vec3::ZERO,
            rcs_linear: Vec3::ZERO,
            mouse_sensitivity: Vec2::new(0.0003, 0.0003),
            locked_thrust_dir: 0.0,
            locked_boost: false,
            align_to_target: false,
            force_align: false,
            retro_align: false,
            align_locked: false,
            last_align_ang_vel_local: Vec3::ZERO,
            active_track_speed_deg: TARGET_ALIGN_SPEED_DEG,
            tracking_braking: false,
            tracking_brake_to_zero: false,
            autopilot_mode: AutopilotMode::Off,
            autopilot_phase: AutopilotPhase::Idle,
        }
    }
}

/// Component for volumetric 3D main engine fire/plasma plume bounding volumes
#[derive(Component, Debug, Clone, Copy)]
pub struct EnginePlume {
    /// Center X of this engine housing in ship-local meters (`-18.45` Left, `+18.45` Right)
    pub center_x: f32,
    /// Center Y of the 4 horizontal emitter slats in ship-local meters (`-3.125`)
    pub center_y: f32,
    /// Aft Z exit plane flush with the metal engine shroud lip in ship-local meters (`80.08`)
    pub nozzle_z: f32,
}

impl Default for EnginePlume {
    fn default() -> Self {
        Self {
            center_x: 0.0,
            center_y: -3.125,
            nozzle_z: 80.08,
        }
    }
}

/// Marker component for the 4 glowing horizontal rectangular emitter slats in each engine housing
#[derive(Component, Debug, Clone, Copy)]
pub struct EngineSlat;

// ==============================================================================
// MAIN ENGINE VISUALS & LIGHTING CONFIGURATION (Federal Corvette - Dual Thrusters)
// ==============================================================================
pub const ENGINE_SLAT_LUM_IDLE: f32 = 4.0;     // Cruising / resting glow (no forward thrust)
pub const ENGINE_SLAT_LUM_THRUST: f32 = 16.0;  // Standard forward burn (holding 'Z' key)
pub const ENGINE_SLAT_LUM_BOOST: f32 = 32.0;   // Hyperdrive / afterburner boost (holding 'Shift' key)

pub const MAIN_PLUME_BOX_WIDTH: f32 = 18.5;    // Bounding volume width per engine (m)
pub const MAIN_PLUME_BOX_HEIGHT: f32 = 10.2;   // Bounding volume height per engine (stays below rear tail wings)
pub const MAIN_PLUME_LEN_IDLE: f32 = 6.5;      // Compact pilot fire licking behind nozzles at rest (m)
pub const MAIN_PLUME_LEN_THRUST: f32 = 66.0;   // Long fiery burn plume (m)
pub const MAIN_PLUME_LEN_BOOST: f32 = 120.0;   // Massive blazing afterburner plasma lance (m)

pub const MAIN_PLUME_STRENGTH_IDLE: f32 = 0.42;
pub const MAIN_PLUME_STRENGTH_THRUST: f32 = 4.4;
pub const MAIN_PLUME_STRENGTH_BOOST: f32 = 8.2;

#[allow(dead_code)]
mod main_engine_plume_shader_types {
    use bevy::prelude::*;
    use bevy::render::render_resource::ShaderType;

    /// Per-cloud GPU record for cooling engine blowdown plumes (staying attached on coasting
    /// cutoff and briefly trailing aft if the ship accelerates again during the ~0.15 s cooldown).
    #[derive(ShaderType, Debug, Clone, Copy, Default)]
    pub struct GpuDetachedPlume {
        /// x: trailing edge back_m (m, 0 while attached on coasting blowdown), y: tip front_m (m),
        /// z: peak throttle at cutoff [0..1.8], w: HDR emissive strength with rapid exponential cooling
        pub geom_and_power: Vec4,
        /// x: smooth detachment pinch progress [0..1] (0 while attached -> 1 if left behind by boost),
        /// y: thermal cooling color shift [0..1] (0 white-hot -> 1 deep cooling ember),
        /// z: vacuum lateral expansion scale [1.0..1.8] as density drops,
        /// w: original active flame length at cutoff (m) so rotational bend never snaps straight
        pub style: Vec4,
    }

    /// GPU uniform data for the volumetric 3D main-engine fire/plasma raymarch shader
    /// (`assets/shaders/main_engine_plume.wgsl`).
    #[derive(ShaderType, Debug, Clone, Copy, Default)]
    pub struct MainEnginePlumeUniformData {
        /// rgb: linear relativistic flame color, a: active flame HDR emissive strength
        pub color_and_strength: Vec4,
        /// rgb: incandescent inner core tint, a: monotonically integrated 3D fire advection phase
        pub core_and_time: Vec4,
        /// x: active throttle [0..1.8], y: box width (m), z: box height (m), w: total box length (m)
        pub throttle_and_dims: Vec4,
        /// xy: inertial plume bend (m), z: canopy visor transmittance, w: ground-wash splash radius (m)
        pub bend_and_visor: Vec4,
        /// Nearest solid surface plane in plume-local meters: xyz = outward normal in ship-local space
        /// (0,0,0 when far from any surface), w = height of nozzle exit above visual ground surface (m)
        pub ground_plane: Vec4,
        /// x: active attached flame length (m), y: monotonically integrated Mach shock phase (rad),
        /// z: live detached cloud count in storage buffer, w: per-engine ground-wash HDR strength
        pub active_and_meta: Vec4,
        /// xyz: engine nozzle exit center in ship-local meters (for exact Corvette BVH2 hull occlusion),
        /// w: ground-wash height scale [0..1]
        pub engine_origin_and_wash: Vec4,
    }
}
pub use main_engine_plume_shader_types::{GpuDetachedPlume, MainEnginePlumeUniformData};

/// Custom Bevy Material rendering volumetric 3D ray-marched main-engine fire & plasma plumes
/// (`assets/shaders/main_engine_plume.wgsl`).
#[derive(Asset, TypePath, bevy::render::render_resource::AsBindGroup, Debug, Clone)]
pub struct MainEnginePlumeMaterial {
    #[uniform(0)]
    pub uniform_data: MainEnginePlumeUniformData,
    #[storage(1, read_only)]
    pub ghosts: Handle<bevy::render::storage::ShaderStorageBuffer>,
    #[storage(2, read_only)]
    pub ship_bvh_nodes: Handle<bevy::render::storage::ShaderStorageBuffer>,
    #[storage(3, read_only)]
    pub ship_bvh_tris: Handle<bevy::render::storage::ShaderStorageBuffer>,
}

impl Material for MainEnginePlumeMaterial {
    fn vertex_shader() -> bevy::render::render_resource::ShaderRef {
        "shaders/main_engine_plume.wgsl".into()
    }

    fn fragment_shader() -> bevy::render::render_resource::ShaderRef {
        "shaders/main_engine_plume.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }

    fn specialize(
        _pipeline: &bevy::pbr::MaterialPipeline<Self>,
        descriptor: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        _layout: &bevy::render::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        // Disable face culling so the fragment shader selects front faces when the camera is
        // outside the volume (preventing far faces behind planetary terrain from failing the
        // hardware depth test and clipping above-ground jets) and back faces when inside.
        descriptor.primitive.cull_mode = None;
        // Premultiplied-alpha blending (Src=One, Dst=OneMinusSrcAlpha): outer diffuse flames emit
        // with alpha=0 (pure additive over stars), while the dense incandescent core rises toward
        // alpha=0.92 so blazing fire naturally hides the dark thruster bars behind it.
        if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
            if let Some(target) = target {
                target.blend = Some(bevy::render::render_resource::BlendState {
                    color: bevy::render::render_resource::BlendComponent {
                        src_factor: bevy::render::render_resource::BlendFactor::One,
                        dst_factor: bevy::render::render_resource::BlendFactor::OneMinusSrcAlpha,
                        operation: bevy::render::render_resource::BlendOperation::Add,
                    },
                    alpha: bevy::render::render_resource::BlendComponent {
                        src_factor: bevy::render::render_resource::BlendFactor::One,
                        dst_factor: bevy::render::render_resource::BlendFactor::OneMinusSrcAlpha,
                        operation: bevy::render::render_resource::BlendOperation::Add,
                    },
                });
            }
        }
        Ok(())
    }
}

/// Computes the continuous, C1-smooth relativistic spectral RGB color for the main engines
/// as ship velocity ratio `beta = v/c` climbs from `0` to `1`:
/// - `0.00..0.20`: Warm amber/orange combustion flame
/// - `0.20..0.58`: High-energy plasma cyan/azure
/// - `0.58..0.84`: Relativistic antimatter violet/magenta
/// - `0.84..0.99`: Smooth continuous blend into the exact hottest blackbody radiation color
///   (`T -> 200,000 K` Rayleigh-Jeans electric blue-white, zero sudden snap)
pub fn main_engine_spectral_color(beta: f64) -> Vec3 {
    let smooth = |x: f32| {
        let c = x.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };
    let amber = Vec3::new(1.0, 0.48, 0.10);
    let cyan = Vec3::new(0.08, 0.84, 1.0);
    let magenta = Vec3::new(0.88, 0.18, 1.0);
    let bb_hot = crate::relativity::blackbody_temperature_to_linear_rgb(200_000.0);
    let hottest_bb = Vec3::new(bb_hot.red, bb_hot.green, bb_hot.blue);

    let b = beta.clamp(0.0, 1.0) as f32;
    if b < 0.20 {
        amber
    } else if b < 0.58 {
        amber.lerp(cyan, smooth((b - 0.20) / 0.38))
    } else if b < 0.84 {
        cyan.lerp(magenta, smooth((b - 0.58) / 0.26))
    } else {
        magenta.lerp(hottest_bb, smooth((b - 0.84) / 0.15))
    }
}

/// Marker component for the Layer-0 engine bay lights (illuminating nearby stations & asteroids)
#[derive(Component, Debug, Clone, Copy)]
pub struct EngineBayLight {
    pub base_intensity: f32,
}

/// Shared per-frame main engine firelight telemetry published by `update_engine_plumes` and
/// consumed by:
/// - `ship_sky_ibl.wgsl` (BVH-shadowed ship-hull illumination with zero hull light leaks)
/// - `earth_surface.wgsl`, `planet_raytrace.wgsl`, and `bvh_mesh_raytrace.wgsl` (planet/moon
///   terrain and ocean illumination when skimming or taking off near surfaces)
#[derive(Resource, Debug, Clone, Copy)]
pub struct MainEngineLightState {
    /// Active flame illumination center along +Z in ship-local meters (shifts aft as plume grows)
    pub active_z_m: f32,
    /// Current physical volumetric plume length in meters (6.5 idle .. 66 thrust .. 120 boost)
    pub plume_len_m: f32,
    /// Effective illumination reach in meters for planetary & orbital surfaces
    pub world_range_m: f32,
    /// Linear RGB firelight hue (follows continuous relativistic spectral progression)
    pub linear_color: Vec3,
    /// Per-engine luminous flux in lumens (already modulated by throttle, visor, and flicker)
    pub per_engine_lumens: f32,
    /// Current effective main-engine throttle (`0.0..1.4`) for performance telemetry
    pub active_throttle: f32,
    /// Active trailing detached plume puff count for performance telemetry
    pub ghost_count: usize,
}

impl Default for MainEngineLightState {
    fn default() -> Self {
        Self {
            active_z_m: 82.5,
            plume_len_m: MAIN_PLUME_LEN_IDLE,
            world_range_m: 180.0,
            linear_color: Vec3::new(1.0, 0.52, 0.14),
            per_engine_lumens: 0.0,
            active_throttle: 0.0,
            ghost_count: 0,
        }
    }
}

#[allow(dead_code)]
mod rcs_plume_shader_types {
    use bevy::prelude::*;
    use bevy::render::render_resource::ShaderType;

    /// GPU uniform data for the volumetric 3D RCS gas puff particle shader (`assets/shaders/rcs_plume.wgsl`).
    #[derive(ShaderType, Debug, Clone, Copy, Default)]
    pub struct RcsPlumeUniformData {
        /// RGB = outer gas color, A = emissive strength
        pub outer_color_and_strength: Vec4,
        /// RGB = hot inner core color, A = simulation-scaled animation time
        pub core_color_and_time: Vec4,
    }
}
pub use rcs_plume_shader_types::RcsPlumeUniformData;

/// Custom Bevy Material rendering turbulent volumetric RCS gas/plasma exhaust (`assets/shaders/rcs_plume.wgsl`).
#[derive(Asset, TypePath, bevy::render::render_resource::AsBindGroup, Debug, Clone)]
pub struct RcsPlumeMaterial {
    #[uniform(0)]
    pub uniform_data: RcsPlumeUniformData,
}

impl Material for RcsPlumeMaterial {
    fn vertex_shader() -> bevy::render::render_resource::ShaderRef {
        "shaders/rcs_plume.wgsl".into()
    }

    fn fragment_shader() -> bevy::render::render_resource::ShaderRef {
        "shaders/rcs_plume.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }

    fn specialize(
        _pipeline: &bevy::pbr::MaterialPipeline<Self>,
        descriptor: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        _layout: &bevy::render::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
            if let Some(target) = target {
                target.blend = Some(bevy::render::render_resource::BlendState {
                    color: bevy::render::render_resource::BlendComponent {
                        src_factor: bevy::render::render_resource::BlendFactor::One,
                        dst_factor: bevy::render::render_resource::BlendFactor::One,
                        operation: bevy::render::render_resource::BlendOperation::Add,
                    },
                    alpha: bevy::render::render_resource::BlendComponent {
                        src_factor: bevy::render::render_resource::BlendFactor::One,
                        dst_factor: bevy::render::render_resource::BlendFactor::One,
                        operation: bevy::render::render_resource::BlendOperation::Add,
                    },
                });
            }
        }
        Ok(())
    }
}

/// Per-nozzle hull-mounted PointLight anchored right outside one of the Corvette's 22 RCS ports
/// (Layer 1 ONLY, shadowless, hidden when idle) so every active thruster smoothly illuminates
/// its surrounding armor plates and recessed louver bays with zero per-particle flicker.
#[derive(Component, Debug, Clone, Copy)]
pub struct RcsHullLight {
    pub nozzle_index: usize,
    pub smoothed_intensity: f32,
}

/// A single free-flying physical 3D gas/plasma puff emitted by an RCS nozzle.
/// Evolves in the ship-centered inertial frame (world orientation), inheriting nozzle-tip
/// tangential velocity on emission and experiencing `-a_ship` pseudo-acceleration whenever
/// the ship accelerates — so puffs stay comoving at any constant speed, curve naturally under
/// linear/rotational thrust, and keep flying along their inertial trajectory after shutoff.
#[derive(Debug, Clone, Copy)]
pub struct RcsGasPuff {
    /// Position relative to ship center in world-orientation meters (Layer 1 overlay space).
    pub pos: Vec3,
    /// Velocity relative to ship center in world-orientation m/s.
    pub vel: Vec3,
    /// Elapsed age in flow-time seconds.
    pub age: f32,
    /// Total lifetime in flow-time seconds before full vacuum dispersion.
    pub lifetime: f32,
    /// Starting cloud radius right at the nozzle aperture (meters).
    pub start_radius: f32,
    /// Expanded cloud radius at end of life (meters).
    pub end_radius: f32,
    /// Initial firing throttle amplitude `[0.0, 1.0]`.
    pub intensity: f32,
    /// Billboard spin angle (radians) and spin rate (rad/s).
    pub rot: f32,
    pub rot_speed: f32,
    /// Unique per-puff noise seed `[0.0, 1.0]`.
    pub seed: f32,
}

/// Emitter configuration and fractional spawn state for one of the Corvette's 22 RCS nozzles.
#[derive(Debug, Clone, Copy)]
pub struct RcsNozzleEmitter {
    pub nozzle_pos: Vec3,
    pub exhaust_dir: Vec3,
    /// Orthonormal tangent axes spanning the physical nozzle opening (circle plane or slanted louver grille).
    pub aperture_u: Vec3,
    pub aperture_v: Vec3,
    /// Half-extents along `aperture_u` and `aperture_v` where puffs spawn (meters).
    pub spawn_half_u: f32,
    pub spawn_half_v: f32,
    /// Starting puff radius at the nozzle mouth (meters).
    pub puff_start_radius: f32,
    /// Per-nozzle exhaust speed & travel distance multiplier.
    pub length_scale: f32,
    /// True for rectangular slanted louver grilles (uniform box sampling), false for circular turbine dishes.
    pub is_rectangular: bool,
    /// Precomputed unit reaction torque axis (`nozzle_pos x (-exhaust_dir)`).
    pub torque_axis: Vec3,
    /// Precomputed unit reaction force direction (`-exhaust_dir`).
    pub force_dir: Vec3,
    /// Fractional puff emission accumulator.
    pub emit_accum: f32,
    /// Whether this nozzle was firing on the previous frame (instant burst on rising edge).
    pub was_firing: bool,
}

/// Single batched 3D volumetric RCS particle cloud rendered in one draw call on Layer 1.
#[derive(Component, Debug)]
pub struct RcsParticleCloud {
    pub emitters: Vec<RcsNozzleEmitter>,
    pub puffs: Vec<RcsGasPuff>,
    pub mesh: Handle<Mesh>,
    pub material: Handle<RcsPlumeMaterial>,
    pub rng_state: u32,
    pub prev_proper_time: f64,
}

impl RcsParticleCloud {
    #[inline]
    pub fn next_rand01(&mut self) -> f32 {
        // Fast deterministic xorshift32 PRNG (zero allocations, reproducible in tests)
        let mut x = self.rng_state;
        if x == 0 {
            x = 0x9E37_79B9;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) * (1.0 / (u32::MAX as f32))
    }
}

/// Computes the normalized firing throttle `[0.0, 1.0]` for a single RCS thruster nozzle from
/// its unit reaction torque axis (`nozzle_pos x (-exhaust_dir)`), unit reaction force direction
/// (`-exhaust_dir`), and the shuttle's current normalized local torque and linear RCS commands.
pub fn compute_rcs_thruster_throttle(
    torque_axis: Vec3,
    force_dir: Vec3,
    rcs_torque: Vec3,
    rcs_linear: Vec3,
) -> f32 {
    let torque_mag = rcs_torque.length();
    let rot_throttle = if torque_mag > 1e-4 && torque_axis.length_squared() > 0.5 {
        let cos_align = torque_axis.dot(rcs_torque / torque_mag);
        // 0.068 includes the narrow-beam Bow Fwd dorsal/ventral dishes on roll (|tau.z| = 0.073..0.091)
        // while keeping the diagonal bow louvers (|tau.x| = 0.065, |tau.z| = 0.014) off on pitch/roll.
        if cos_align > 0.068 {
            let align_gain = 0.36 + 0.64 * ((cos_align - 0.068) / 0.28).clamp(0.0, 1.0);
            (align_gain * torque_mag).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let lin_mag = rcs_linear.length();
    let lin_throttle = if lin_mag > 1e-4 && force_dir.length_squared() > 0.5 {
        let cos_align = force_dir.dot(rcs_linear / lin_mag);
        if cos_align > 0.125 {
            let align_gain = 0.38 + 0.62 * ((cos_align - 0.125) / 0.22).clamp(0.0, 1.0);
            (align_gain * lin_mag).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    (rot_throttle + lin_throttle).clamp(0.0, 1.0)
}

/// Optional auxiliary flight resources bundled into a single `SystemParam` to keep
/// `shuttle_input_system` well below Bevy's 16-parameter limit while preserving full
/// backwards compatibility with minimal unit-test worlds.
#[derive(bevy::ecs::system::SystemParam)]
pub struct OptionalFlightResources<'w> {
    pub loading_tracker: Option<Res<'w, crate::ui::StartupLoadingTracker>>,
    pub epoch: Option<ResMut<'w, crate::ephemeris::RealTimeEpoch>>,
    pub step_state: Option<Res<'w, SimulationStepState>>,
    pub grav_field: Option<Res<'w, crate::gr::GravitationalFieldState>>,
    pub settings_overlay: Option<Res<'w, crate::ui::SettingsOverlayState>>,
}

pub fn shuttle_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut mouse_motion: EventReader<MouseMotion>,
    mut mouse_wheel: EventReader<MouseWheel>,
    config: Res<RelativisticConfig>,
    pause: Res<SimulationPause>,
    nav: Res<crate::navigation::NavigationComputer>,
    target_query: TargetFlightQuery,
    celestial_query: CelestialFlightQuery,
    mut query: Query<
        (
            &mut Shuttle,
            &mut RelativisticState,
            Option<&mut crate::relativity::RelativisticKinematics>,
            &mut UniversalPosition,
            &mut Transform,
        ),
        (With<Shuttle>, Without<crate::celestial::NavTarget>),
    >,
    time: Res<Time>,
    windows: Query<&Window>,
    mut camera_query: Query<&mut SpaceCamera>,
    mut opt_res: OptionalFlightResources,
) {
    let Ok(window) = windows.get_single() else {
        return;
    };
    let is_cursor_locked = window.cursor_options.grab_mode != bevy::window::CursorGrabMode::None;

    // Suppress pilot steering inputs while the startup loading screen is active
    if opt_res.loading_tracker.as_ref().map_or(false, |t| !t.is_loaded) {
        return;
    }
    let dt_frame = time.delta_secs_f64().min(0.05);
    let dt_real_wall = time.delta_secs().min(0.05);
    // Synchronized proper-time step from shuttle_time_system (automatically throttled right before
    // flip/brake/arrival boundaries so Hyperdrive & Lorentz are 100% invariant to time_scale & high γ)
    let d_tau = opt_res
        .step_state
        .as_ref()
        .filter(|s| s.d_tau > 0.0)
        .map(|s| s.d_tau)
        .unwrap_or(dt_frame * config.time_scale);
    // In slow-motion, manual steering scales smoothly with simulation speed; autonomous autopilot
    // slewing uses exact `d_tau` so rotation and linear motion never desync at 5x fast-forward.
    let sim_time_factor = (config.time_scale as f32).clamp(0.0001, 5.0);
    let dt_f32 = (time.delta_secs() * sim_time_factor).min(0.05);
    let ap_rot_dt_f32 = (d_tau as f32).clamp(1e-5, 0.25);

    let ctrl_pressed = keyboard.pressed(KeyCode::ControlLeft) || keyboard.pressed(KeyCode::ControlRight);
    let shift_pressed = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
    let overlay_open = opt_res
        .settings_overlay
        .as_ref()
        .map_or(false, |o| o.visible);

    // Read mouse scroll wheel / trackpad 2-finger swipe (suppressed while F9 MFD menu is scrolling)
    let mut scroll_delta = 0.0f32;
    for ev in mouse_wheel.read() {
        if !overlay_open {
            match ev.unit {
                MouseScrollUnit::Line => scroll_delta += ev.y,
                MouseScrollUnit::Pixel => scroll_delta += ev.y * 0.05,
            }
        }
    }

    // Mouse Sensitivity Adjustment:
    // 1. Ctrl + Scroll (or Ctrl + 2-finger trackpad swipe)
    // 2. Keyboard buttons: [-] and [+] on numpad or main keyboard
    let mut sens_change = 0.0f32;
    if ctrl_pressed && scroll_delta.abs() > 0.0 {
        sens_change += scroll_delta * 0.15;
    }
    if keyboard.just_pressed(KeyCode::NumpadAdd) || keyboard.just_pressed(KeyCode::Equal) {
        sens_change += 0.20; // +20%
    }
    if keyboard.just_pressed(KeyCode::NumpadSubtract) || keyboard.just_pressed(KeyCode::Minus) {
        sens_change -= 0.20; // -20%
    }

    // Camera Zoom via Scroll (when Ctrl is not held and cursor is locked for flight piloting):
    // - Shift + Scroll: optical telephoto magnification (narrows PerspectiveProjection::fov, 1x..500x)
    // - Plain Scroll: moves chase/cockpit camera distance relative to the shuttle
    // In Free Mouse mode (Tab, cursor unlocked), scroll wheel zooms the orbital radar map instead.
    if is_cursor_locked && !ctrl_pressed && scroll_delta.abs() > 0.0 {
        if shift_pressed {
            let zoom_factor = 1.25_f32.powf(scroll_delta);
            for mut cam in camera_query.iter_mut() {
                cam.target_optical_zoom = (cam.target_optical_zoom * zoom_factor).clamp(
                    crate::camera::MIN_OPTICAL_ZOOM,
                    crate::camera::MAX_OPTICAL_ZOOM,
                );
            }
        } else {
            for mut cam in camera_query.iter_mut() {
                match cam.mode {
                    CameraViewMode::Chase => {
                        cam.target_chase_distance = (cam.target_chase_distance - scroll_delta * 8.0).clamp(60.0, 350.0);
                    }
                    CameraViewMode::Cockpit => {
                        cam.target_cockpit_z = (cam.target_cockpit_z + scroll_delta * 0.5).clamp(14.0, 25.0);
                    }
                }
            }
        }
    }

    // 1. Check Free-Look (holding Alt temporarily, permanent toggle via F3 / Numpad, or when Paused)
    // Permanent free-look (F3 / Numpad) is NOT cancelled by pressing Alt, so OS shortcuts like Alt+Tab
    // never accidentally reset the camera back to center. Press F3 or Numpad 5 to recenter.
    let alt_pressed = keyboard.pressed(KeyCode::AltLeft) || keyboard.pressed(KeyCode::AltRight);

    for mut cam in camera_query.iter_mut() {
        if keyboard.just_pressed(KeyCode::F3) {
            cam.free_look_active = !cam.free_look_active;
        }
    }

    let in_autonomous_flight = query.iter().next().map(|(s, _, _, _, _)| {
        matches!(
            s.autopilot_mode,
            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
        )
    }).unwrap_or(false);

    let alt_focus_chord = alt_pressed && keyboard.just_pressed(KeyCode::KeyF);
    let is_free_look = pause.0
        || camera_query.iter().any(|c| c.free_look_active)
        || (alt_pressed && !alt_focus_chord)
        || in_autonomous_flight;

    // 2. Read mouse motion
    let mut mouse_delta = Vec2::ZERO;
    if is_cursor_locked {
        for motion in mouse_motion.read() {
            mouse_delta += motion.delta;
        }
    } else {
        for _ in mouse_motion.read() {}
    }

    // Apply mouse sensitivity change if triggered (operates in both active flight and pause modes)
    if sens_change != 0.0 {
        for (mut shuttle, _, _, _, _) in query.iter_mut() {
            let new_sens = (shuttle.mouse_sensitivity.x * (1.0 + sens_change)).clamp(0.00005, 0.0030);
            shuttle.mouse_sensitivity.x = new_sens;
            shuttle.mouse_sensitivity.y = new_sens;
        }
    }

    // Continuous manual boost acceleration tuning (operates in both active flight and pause modes):
    // Hold '1' ('&' on AZERTY) to smoothly decrease boost acceleration; hold '2' ('é' on AZERTY) to increase.
    let boost_rate = 2.5_f64;
    let boost_dt = dt_real_wall as f64;
    if keyboard.pressed(KeyCode::Digit1) {
        for (mut shuttle, _, _, _, _) in query.iter_mut() {
            shuttle.boost_accel_m_s2 =
                (shuttle.boost_accel_m_s2 * (1.0 / boost_rate).powf(boost_dt))
                    .clamp(MIN_BOOST_ACCEL_M_S2, MAX_BOOST_ACCEL_M_S2);
        }
    }
    if keyboard.pressed(KeyCode::Digit2) {
        for (mut shuttle, _, _, _, _) in query.iter_mut() {
            shuttle.boost_accel_m_s2 = (shuttle.boost_accel_m_s2 * boost_rate.powf(boost_dt))
                .clamp(MIN_BOOST_ACCEL_M_S2, MAX_BOOST_ACCEL_M_S2);
        }
    }

    // 3. Numpad Camera Controls:
    // 8: Pitch Up, 2: Pitch Down, 4: Yaw Left, 6: Yaw Right
    // 7: Up-Left, 9: Up-Right, 1: Down-Left, 3: Down-Right
    // 5: Recenter view to front
    // 0: Look directly back (180° snap view)
    let mut numpad_pitch_dir = 0.0f32;
    let mut numpad_yaw_dir = 0.0f32;

    if keyboard.pressed(KeyCode::Numpad8) {
        numpad_pitch_dir += 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad2) {
        numpad_pitch_dir -= 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad4) {
        numpad_yaw_dir += 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad6) {
        numpad_yaw_dir -= 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad7) {
        numpad_pitch_dir += 1.0;
        numpad_yaw_dir += 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad9) {
        numpad_pitch_dir += 1.0;
        numpad_yaw_dir -= 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad1) {
        numpad_pitch_dir -= 1.0;
        numpad_yaw_dir += 1.0;
    }
    if keyboard.pressed(KeyCode::Numpad3) {
        numpad_pitch_dir -= 1.0;
        numpad_yaw_dir -= 1.0;
    }

    // Numpad 5 camera controls:
    // - Shift + Numpad5 (hold): smooth continuous optical zoom in
    // - Ctrl + Numpad5 (hold): smooth continuous optical zoom out
    // - Plain Numpad5 (tap): recenter view to front AND reset optical zoom to 1.0x
    // - Shift + Middle-Click: reset optical zoom to 1.0x without altering camera orientation
    let numpad5_pressed = keyboard.pressed(KeyCode::Numpad5);
    let numpad5_just_pressed = keyboard.just_pressed(KeyCode::Numpad5);
    let numpad_zoom_in = shift_pressed && !ctrl_pressed && numpad5_pressed;
    let numpad_zoom_out = ctrl_pressed && !shift_pressed && numpad5_pressed;
    let numpad_center = numpad5_just_pressed && !shift_pressed && !ctrl_pressed;
    let shift_middle_zoom_reset =
        shift_pressed && !ctrl_pressed && mouse_buttons.just_pressed(MouseButton::Middle);

    let numpad_look_back = keyboard.pressed(KeyCode::Numpad0) || keyboard.pressed(KeyCode::Insert);
    for mut cam in camera_query.iter_mut() {
        cam.rear_view_active = numpad_look_back;
    }

    // Real wall-clock frame delta for camera viewport controls (unaffected by simulation slow-motion/warp)
    let dt_real = time.delta_secs().min(0.05);

    if numpad_zoom_in || numpad_zoom_out {
        let zoom_rate = 3.0_f32;
        let factor = if numpad_zoom_in {
            zoom_rate.powf(dt_real)
        } else {
            (1.0 / zoom_rate).powf(dt_real)
        };
        for mut cam in camera_query.iter_mut() {
            cam.target_optical_zoom = (cam.target_optical_zoom * factor).clamp(
                crate::camera::MIN_OPTICAL_ZOOM,
                crate::camera::MAX_OPTICAL_ZOOM,
            );
        }
    }

    if shift_middle_zoom_reset {
        for mut cam in camera_query.iter_mut() {
            cam.target_optical_zoom = crate::camera::MIN_OPTICAL_ZOOM;
        }
    }

    let is_landed = query
        .iter()
        .next()
        .map_or(false, |(s, _, _, _, _)| s.landed_body.is_some());

    let numpad_active = numpad_pitch_dir != 0.0 || numpad_yaw_dir != 0.0;
    if numpad_active {
        let len = (numpad_pitch_dir * numpad_pitch_dir + numpad_yaw_dir * numpad_yaw_dir).sqrt();
        let norm_pitch = numpad_pitch_dir / len;
        let norm_yaw = numpad_yaw_dir / len;

        for mut cam in camera_query.iter_mut() {
            let numpad_pan_speed = 1.6f32 / cam.optical_zoom.max(1.0);
            cam.free_look_active = true;
            cam.apply_look_delta(
                norm_yaw * numpad_pan_speed * dt_real,
                norm_pitch * numpad_pan_speed * dt_real,
                is_landed,
            );
        }
    }

    if numpad_center {
        for mut cam in camera_query.iter_mut() {
            cam.free_look_active = false;
            // Wrap current smoothed angles to shortest (-PI, PI] before zeroing target so
            // Numpad 5 after multiple 360° loops returns smoothly via the shortest arc (no unwind spin).
            cam.look_yaw = crate::camera::wrap_angle_pi(cam.look_yaw);
            cam.look_pitch = crate::camera::wrap_angle_pi(cam.look_pitch);
            cam.reset_look();
            cam.target_optical_zoom = crate::camera::MIN_OPTICAL_ZOOM;
        }
    }

    // 4. Update Camera Orbit / Look if Free-Look is active, or smooth return to center if not.
    // Free orbit camera sensitivity uses the player's general calibrated sensitivity divided by
    // optical_zoom so high-magnification telephoto views pan smoothly without sudden jumps.
    let shuttle_sens = query.iter().next().map(|(s, _, _, _, _)| s.mouse_sensitivity.x).unwrap_or(0.0004);
    let active_optical_zoom = camera_query
        .iter()
        .next()
        .map(|c| c.optical_zoom.max(1.0))
        .unwrap_or(1.0);
    let orbit_sens = shuttle_sens / active_optical_zoom;

    if is_free_look || numpad_active {
        for mut cam in camera_query.iter_mut() {
            cam.apply_look_delta(-mouse_delta.x * orbit_sens, -mouse_delta.y * orbit_sens, is_landed);
        }
    } else {
        let decay = (-12.0 * dt_real).exp();
        for mut cam in camera_query.iter_mut() {
            // Wrap into (-PI, PI] before decaying so releasing Alt after a 360° loop never unwinds
            let ty = crate::camera::wrap_angle_pi(cam.target_look_yaw);
            let tp = crate::camera::wrap_angle_pi(cam.target_look_pitch);
            cam.look_yaw = ty + crate::camera::wrap_angle_pi(cam.look_yaw - ty);
            cam.look_pitch = tp + crate::camera::wrap_angle_pi(cam.look_pitch - tp);
            cam.target_look_yaw = ty * decay;
            cam.target_look_pitch = tp * decay;
            if cam.target_look_yaw.abs() < 0.0001 {
                cam.target_look_yaw = 0.0;
            }
            if cam.target_look_pitch.abs() < 0.0001 {
                cam.target_look_pitch = 0.0;
            }
            cam.target_look_quat = (Quat::from_rotation_y(cam.target_look_yaw)
                * Quat::from_rotation_x(cam.target_look_pitch))
            .normalize();
        }
    }

    // 4. While paused, freeze spacecraft state (no rotation, movement, or physics),
    //    preserving `smoothed_angular_speed_deg` so frozen telemetry matches linear `SPEED:`.
    if pause.0 {
        for (mut shuttle, _rel_state, _kin_opt, mut upos, mut transform) in query.iter_mut() {
            transform.translation = Vec3::ZERO;
            shuttle.prev_rotation = transform.rotation;

            // If resting / landed on a celestial body, solidly maintain surface lock even while paused
            if let Some(landed_ent) = shuttle.landed_body {
                for (b_ent, b_upos, b_body, _b_vel_opt, _b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _, _, b_res_opt) in celestial_query.iter() {
                    if b_ent == landed_ent {
                        let effective_r = if let (Some(ellipsoid), Some(_b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                            ellipsoid.surface_radius_in_local_dir(shuttle.landed_local_normal)
                        } else {
                            b_body.physical_radius
                        };

                        let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                        let body_rot = b_tf_opt.map(|tf| tf.rotation.as_dquat()).unwrap_or(DQuat::IDENTITY);
                        let world_normal = if shuttle.landed_local_normal.length_squared() > 0.5 {
                            (body_rot * shuttle.landed_local_normal).normalize()
                        } else {
                            let rel = -crate::coords::relative_pos_compensated_pair(
                                b_upos.0,
                                b_lo,
                                upos.0,
                                shuttle.position_residual,
                            );
                            if rel.length_squared() > 1e-6 { rel.normalize() } else { DVec3::Y }
                        };

                        upos.0 = b_upos.0;
                        shuttle.position_residual = b_lo;
                        crate::coords::add_compensated_dvec3(
                            &mut upos.0,
                            &mut shuttle.position_residual,
                            world_normal * effective_r,
                        );
                        break;
                    }
                }
            }
        }
        return;
    }

    for (mut shuttle, mut rel_state, mut kin_opt, mut upos, mut transform) in query.iter_mut() {
        // Toggle Flight Assist (SAS attitude damping vs raw Newtonian tumble) with physical 'W' (KeyZ on AZERTY)
        if keyboard.just_pressed(KeyCode::KeyZ) {
            shuttle.flight_assist = !shuttle.flight_assist;
        }

        if shuttle.occlusion_warning_timer > 0.0 {
            shuttle.occlusion_warning_timer = (shuttle.occlusion_warning_timer - dt_f32).max(0.0);
        }
        if shuttle.orbit_warning_timer > 0.0 {
            shuttle.orbit_warning_timer = (shuttle.orbit_warning_timer - dt_real_wall).max(0.0);
        }

        // 1. Toggle Autopilot Target Alignment (`F`), Persistent Force-Focus (`Ctrl + F`),
        //    and Momentum-Preserving Release (`Shift + F`):
        //    - `Ctrl + F`: Force-focuses locked target even behind obstacles, survives `A`/`E` roll
        //      and maneuvering; released by pressing `F`, `Shift + F`, `T`, `Y`, `G`, or clearing target.
        //    - `Alt + F`: Retro-Focus / Anti-Focus (tail `+Z` locked onto target, nose `-Z` straight
        //      away toward the Universe for full main-engine Black Hole / planet escapes; survives
        //      occlusion and `A`/`E` roll). Pressing `Alt + F` again or `F` disengages cleanly.
        //    - `Shift + F`: Releases active focus lock while transferring instantaneous orbital rotation
        //      velocity into `angular_velocity` (keeps ship spinning with angular momentum).
        //    - `F` (alone): Toggles normal target alignment (respects occlusion) or cancels focus cleanly.
        if shuttle.force_align
            && (keyboard.just_pressed(KeyCode::KeyT)
                || keyboard.just_pressed(KeyCode::KeyY)
                || keyboard.just_pressed(KeyCode::KeyG)
                || (mouse_buttons.just_pressed(MouseButton::Middle) && !shift_pressed))
        {
            shuttle.force_align = false;
            shuttle.retro_align = false;
            shuttle.align_to_target = false;
            shuttle.align_locked = false;
            shuttle.tracking_braking = false;
            shuttle.tracking_brake_to_zero = false;
            if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
            }
        }

        if keyboard.just_pressed(KeyCode::KeyF) {
            let nav_target_dir_world = nav.target_entity.and_then(|tgt_ent| {
                target_query.get(tgt_ent).ok().and_then(|(t_upos, _, _, _)| {
                    let to_t = crate::coords::relative_pos_compensated(
                        t_upos.0,
                        upos.0,
                        shuttle.position_residual,
                    );
                    if to_t.length_squared() > 1.0 {
                        Some(to_t.normalize().as_vec3())
                    } else {
                        None
                    }
                })
            });
            if in_autonomous_flight {
                // Ignore manual tracking toggle while full autopilot (Hyperdrive, Lorentz, OrbitInsert) is running
            } else if alt_pressed && !ctrl_pressed && !shift_pressed {
                if shuttle.retro_align && shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                    // Toggle Retro-Focus OFF cleanly on second Alt+F press
                    shuttle.autopilot_mode = AutopilotMode::Off;
                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                    shuttle.align_to_target = false;
                    shuttle.force_align = false;
                    shuttle.retro_align = false;
                    shuttle.align_locked = false;
                    shuttle.tracking_braking = false;
                    shuttle.tracking_brake_to_zero = false;
                    shuttle.angular_velocity = Vec3::ZERO;
                    info!("[AUTOPILOT] Retro-Focus [Alt+F] disengaged");
                } else if nav.target_entity.is_some() {
                    shuttle.force_align = true;
                    shuttle.retro_align = true;
                    shuttle.autopilot_mode = AutopilotMode::AlignOnly;
                    shuttle.autopilot_phase = AutopilotPhase::Aligning;
                    shuttle.braking_active = false;
                    shuttle.occlusion_warning_timer = 0.0;
                    initiate_target_alignment_smart(
                        &mut shuttle,
                        &transform,
                        nav_target_dir_world.map(|d| -d),
                    );
                    info!("[AUTOPILOT] Retro-Focus [Alt+F] tail-locked onto '{}' (nose away)", nav.target_name);
                }
            } else if ctrl_pressed {
                if nav.target_entity.is_some() {
                    let already_focusing_same = shuttle.autopilot_mode == AutopilotMode::AlignOnly
                        && shuttle.align_to_target
                        && !shuttle.retro_align
                        && shuttle.last_aligned_target == nav.target_entity;
                    shuttle.force_align = true;
                    shuttle.retro_align = false;
                    shuttle.autopilot_mode = AutopilotMode::AlignOnly;
                    shuttle.autopilot_phase = AutopilotPhase::Aligning;
                    shuttle.braking_active = false;
                    shuttle.occlusion_warning_timer = 0.0;
                    if !already_focusing_same {
                        initiate_target_alignment_smart(&mut shuttle, &transform, nav_target_dir_world);
                    }
                    info!("[AUTOPILOT] Force-Focus [Ctrl+F] locked onto '{}'", nav.target_name);
                }
            } else if shuttle.autopilot_mode == AutopilotMode::AlignOnly || shuttle.force_align || shuttle.retro_align {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.align_to_target = false;
                shuttle.force_align = false;
                shuttle.retro_align = false;
                shuttle.align_locked = false;
                shuttle.tracking_braking = false;
                shuttle.tracking_brake_to_zero = false;
                if shift_pressed {
                    let mut release_omega = shuttle.last_align_ang_vel_local;
                    // Subtract local Schiff gyroscopic precession (already baked into world-frame
                    // `last_align_ang_vel_local` while Focus-locked) so `[Shift+F]` never adds an
                    // extra +Ω_Schiff jump (+276 deg/s around Gaia BH1) on the release frame.
                    if let Some(ref gf) = opt_res.grav_field {
                        let schiff_world = gf.schiff_total_omega.as_vec3();
                        if schiff_world.length_squared() > 1e-12 {
                            release_omega -= transform.rotation.inverse() * schiff_world;
                        }
                    }
                    shuttle.angular_velocity = release_omega;
                    info!(
                        "[AUTOPILOT] Focus released [Shift+F] preserving angular momentum ({:.1} deg/s)",
                        shuttle.last_align_ang_vel_local.length().to_degrees()
                    );
                } else {
                    shuttle.angular_velocity = Vec3::ZERO;
                }
            } else if shift_pressed {
                // Shift+F is dedicated to momentum-preserving disengage; ignore when not currently focused
            } else if nav.is_occluded {
                shuttle.occlusion_warning_timer = 3.5; // Inhibit normal alignment through planetary obstacles
            } else if nav.target_entity.is_some() {
                shuttle.force_align = false;
                shuttle.retro_align = false;
                shuttle.autopilot_mode = AutopilotMode::AlignOnly;
                shuttle.autopilot_phase = AutopilotPhase::Aligning;
                shuttle.braking_active = false;
                initiate_target_alignment_smart(&mut shuttle, &transform, nav_target_dir_world);
            } else {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.align_to_target = false;
                shuttle.force_align = false;
                shuttle.retro_align = false;
                shuttle.align_locked = false;
                shuttle.tracking_braking = false;
                shuttle.tracking_brake_to_zero = false;
            }
        }

        // 2. Toggle Sci-Fi Hyperdrive Warp Autopilot with physical 'H' (Predictive Intercept + Warp Drop)
        if keyboard.just_pressed(KeyCode::KeyH) {
            if shuttle.autopilot_mode == AutopilotMode::Lorentz {
                // Disallow mode clash while Lorentz is actively engaged
            } else if shuttle.autopilot_mode == AutopilotMode::Hyperdrive {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.flight_plan.valid = false;
                shuttle.align_to_target = false;
                shuttle.tracking_braking = false;
                shuttle.tracking_brake_to_zero = false;
                shuttle.braking_active = false;
            } else if nav.is_occluded {
                shuttle.occlusion_warning_timer = 3.5; // Inhibit warp through planetary obstacles
            } else if let Some(target_ent) = nav.target_entity {
                // If already at or inside target arrival distance, do nothing
                let mut already_arrived = false;
                let mut body_radius = 100.0;
                let mut target_dist = f64::MAX;
                let mut target_vel_init = DVec3::ZERO;
                if let Ok((target_upos, target_body, target_vel_opt, _)) = target_query.get(target_ent) {
                    target_dist = (target_upos.0 - upos.0).length();
                    body_radius = target_body.map(|b| b.physical_radius).unwrap_or(100.0);
                    target_vel_init = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                    let target_arr_dist = target_arrival_distance(body_radius, config.c);
                    let arrival_margin = if body_radius < 1_000.0 { 35_000.0 } else { 0.25 * config.c };
                    if target_dist <= target_arr_dist + arrival_margin {
                        already_arrived = true;
                    }
                }

                if already_arrived {
                    // Already at target orbit: do nothing
                    shuttle.autopilot_mode = AutopilotMode::Off;
                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                    shuttle.flight_plan.valid = false;
                    shuttle.align_to_target = false;
                    shuttle.braking_active = false;
                } else {
                    // Come to a full stop (PreBraking) BEFORE pre-calculating the flight plan so the
                    // trajectory & ETA are computed once from exact stationary launch coordinates.
                    let ref_vel = if body_radius < 1_000.0 && target_dist < 0.25 * config.c {
                        target_vel_init
                    } else {
                        let mut closest_dist = f64::MAX;
                        let mut closest_vel = DVec3::ZERO;
                        for (_, b_upos, _, b_vel_opt, _, _, _, _, _, _, b_res_opt) in celestial_query.iter() {
                            let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                            let d = crate::coords::relative_pos_compensated_pair(
                                b_upos.0,
                                b_lo,
                                upos.0,
                                shuttle.position_residual,
                            )
                            .length();
                            if d < closest_dist {
                                closest_dist = d;
                                closest_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                            }
                        }
                        closest_vel
                    };
                    let needs_prebrake = (rel_state.velocity - ref_vel).length() > 15.0;

                    shuttle.force_align = false;
                    shuttle.retro_align = false;
                    shuttle.autopilot_mode = AutopilotMode::Hyperdrive;
                    if needs_prebrake {
                        shuttle.flight_plan.valid = false;
                        shuttle.autopilot_phase = AutopilotPhase::PreBraking;
                        shuttle.braking_active = true;
                    } else {
                        let epoch_offset = opt_res
                            .epoch
                            .as_ref()
                            .map(|e| e.orbit_epoch_offset_secs)
                            .unwrap_or(0.0);
                        let t_now = rel_state.coordinate_time + epoch_offset;
                        let lookup = |ent: Entity| {
                            celestial_query
                                .get(ent)
                                .ok()
                                .map(|(_, p, _, v, _, _, _, orb, _, _, _)| {
                                    (p.0, v.map(|bv| bv.0).unwrap_or(DVec3::ZERO), orb.copied())
                                })
                        };
                        let plan = compute_autopilot_flight_plan(
                            AutopilotMode::Hyperdrive,
                            upos.0,
                            rel_state.velocity,
                            Some(target_ent),
                            body_radius,
                            config.c,
                            t_now,
                            |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                        );
                        info!(
                            "[HYPERDRIVE] Flight plan pre-calculated for '{}' | c: {:.1} km/s | Drift: {} | Accel: {:.0} m/s² | Peak γ: {:.2} | Est Δτ: {:.1}s / Δt: {:.1}s",
                            nav.target_name,
                            config.c / 1000.0,
                            crate::navigation::format_nav_distance(plan.intercept_drift_m),
                            plan.planned_accel,
                            plan.planned_peak_gamma,
                            plan.planned_proper_duration_s,
                            plan.planned_coord_duration_s
                        );
                        shuttle.flight_plan = plan;
                        shuttle.autopilot_phase = AutopilotPhase::Calculating;
                        shuttle.braking_active = false;
                    }
                    initiate_target_alignment(&mut shuttle, &transform);
                }
            }
        }

        // 3. Toggle Realistic Relativistic Lorentz Brachistochrone Autopilot with physical 'L' (Midcourse Flip)
        if keyboard.just_pressed(KeyCode::KeyL) {
            if shuttle.autopilot_mode == AutopilotMode::Hyperdrive {
                // Disallow mode clash while Hyperdrive is actively engaged
            } else if shuttle.autopilot_mode == AutopilotMode::Lorentz {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.flight_plan.valid = false;
                shuttle.align_to_target = false;
                shuttle.tracking_braking = false;
                shuttle.tracking_brake_to_zero = false;
                shuttle.braking_active = false;
            } else if nav.is_occluded {
                shuttle.occlusion_warning_timer = 3.5; // Inhibit Lorentz brachistochrone through planetary obstacles
            } else if let Some(target_ent) = nav.target_entity {
                // If already at or inside target arrival distance, do nothing
                let mut already_arrived = false;
                let mut body_radius = 100.0;
                let mut target_dist = f64::MAX;
                let mut target_vel_init = DVec3::ZERO;
                if let Ok((target_upos, target_body, target_vel_opt, _)) = target_query.get(target_ent) {
                    target_dist = (target_upos.0 - upos.0).length();
                    body_radius = target_body.map(|b| b.physical_radius).unwrap_or(100.0);
                    target_vel_init = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                    let target_arr_dist = target_arrival_distance(body_radius, config.c);
                    let arrival_margin = if body_radius < 1_000.0 { 35_000.0 } else { 0.25 * config.c };
                    if target_dist <= target_arr_dist + arrival_margin {
                        already_arrived = true;
                    }
                }

                if already_arrived {
                    // Already at target orbit: do nothing
                    shuttle.autopilot_mode = AutopilotMode::Off;
                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                    shuttle.flight_plan.valid = false;
                    shuttle.align_to_target = false;
                    shuttle.braking_active = false;
                } else {
                    // Come to a full stop (PreBraking) BEFORE pre-calculating the flight plan so the
                    // trajectory & ETA are computed once from exact stationary launch coordinates.
                    let ref_vel = if body_radius < 1_000.0 && target_dist < 0.25 * config.c {
                        target_vel_init
                    } else {
                        let mut closest_dist = f64::MAX;
                        let mut closest_vel = DVec3::ZERO;
                        for (_, b_upos, _, b_vel_opt, _, _, _, _, _, _, b_res_opt) in celestial_query.iter() {
                            let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                            let d = crate::coords::relative_pos_compensated_pair(
                                b_upos.0,
                                b_lo,
                                upos.0,
                                shuttle.position_residual,
                            )
                            .length();
                            if d < closest_dist {
                                closest_dist = d;
                                closest_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                            }
                        }
                        closest_vel
                    };
                    let needs_prebrake = (rel_state.velocity - ref_vel).length() > 15.0;

                    shuttle.force_align = false;
                    shuttle.retro_align = false;
                    shuttle.autopilot_mode = AutopilotMode::Lorentz;
                    if needs_prebrake {
                        shuttle.flight_plan.valid = false;
                        shuttle.autopilot_phase = AutopilotPhase::PreBraking;
                        shuttle.braking_active = true;
                    } else {
                        let epoch_offset = opt_res
                            .epoch
                            .as_ref()
                            .map(|e| e.orbit_epoch_offset_secs)
                            .unwrap_or(0.0);
                        let t_now = rel_state.coordinate_time + epoch_offset;
                        let lookup = |ent: Entity| {
                            celestial_query
                                .get(ent)
                                .ok()
                                .map(|(_, p, _, v, _, _, _, orb, _, _, _)| {
                                    (p.0, v.map(|bv| bv.0).unwrap_or(DVec3::ZERO), orb.copied())
                                })
                        };
                        let plan = compute_autopilot_flight_plan(
                            AutopilotMode::Lorentz,
                            upos.0,
                            rel_state.velocity,
                            Some(target_ent),
                            body_radius,
                            config.c,
                            t_now,
                            |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                        );
                        info!(
                            "[LORENTZ] Flight plan pre-calculated for '{}' | c: {:.1} km/s | Drift: {} | Accel: {:.0} m/s² | Peak γ: {:.2} | Est Δτ: {:.1}s / Δt: {:.1}s",
                            nav.target_name,
                            config.c / 1000.0,
                            crate::navigation::format_nav_distance(plan.intercept_drift_m),
                            plan.planned_accel,
                            plan.planned_peak_gamma,
                            plan.planned_proper_duration_s,
                            plan.planned_coord_duration_s
                        );
                        shuttle.flight_plan = plan;
                        shuttle.autopilot_phase = AutopilotPhase::Calculating;
                        shuttle.braking_active = false;
                    }
                    initiate_target_alignment(&mut shuttle, &transform);
                }
            }
        }

        // 4. Toggle Physical Circular Orbit Insertion Autopilot with physical 'J'
        if keyboard.just_pressed(KeyCode::KeyJ) {
            if matches!(
                shuttle.autopilot_mode,
                AutopilotMode::Hyperdrive | AutopilotMode::Lorentz
            ) {
                // Disallow clash while interstellar/interplanetary autopilot is active
            } else if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.align_to_target = false;
                shuttle.tracking_braking = false;
                shuttle.tracking_brake_to_zero = false;
                shuttle.braking_active = false;
                info!("[ORBIT] Circular orbit insertion disengaged by pilot.");
            } else if let Some(target_ent) = nav.target_entity {
                if let Ok((target_upos, target_body_opt, target_vel_opt, _)) = target_query.get(target_ent) {
                    let mass_kg = target_body_opt.map(|b| b.mass_kg).unwrap_or(0.0);
                    let body_radius = target_body_opt.map(|b| b.physical_radius).unwrap_or(0.0);
                    let target_vel = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                    let rel_from_body = -crate::coords::relative_pos_compensated(
                        target_upos.0,
                        upos.0,
                        shuttle.position_residual,
                    );
                    let dist = rel_from_body.length();
                    let r_s = if mass_kg > 0.0 {
                        2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg / (config.c * config.c)
                    } else {
                        0.0
                    };

                    if mass_kg <= 0.0 {
                        shuttle.orbit_warning_timer = 3.5;
                        shuttle.orbit_warning_msg = "TARGET HAS NO GRAVITATIONAL MASS TO ORBIT".to_string();
                        info!("[ORBIT] Inhibited: '{}' has zero mass", nav.target_name);
                    } else if r_s > 0.0 && dist <= r_s * 1.55 {
                        shuttle.orbit_warning_timer = 4.0;
                        shuttle.orbit_warning_msg = format!(
                            "INSIDE PHOTON SPHERE ({:.2} r_s) — NO CIRCULAR ORBIT EXISTS! PULL OUT > 1.6 r_s",
                            dist / r_s
                        );
                        info!(
                            "[ORBIT] Inhibited around '{}': r = {:.2} r_s <= 1.55 r_s (Photon Sphere)",
                            nav.target_name,
                            dist / r_s
                        );
                    } else if let Some(v_circ) = compute_relativistic_circular_orbit_speed(
                        mass_kg,
                        dist,
                        body_radius,
                        config.c,
                    ) {
                        let r_hat = rel_from_body / dist.max(1.0);
                        let v_rel = rel_state.velocity - target_vel;
                        let v_tang = v_rel - r_hat * v_rel.dot(r_hat);
                        // Determine target body's true tilted spin axis (accounting for axial tilt &
                        // retrograde rotators like Venus; Kerr compact objects spin right-handedly around +Y).
                        let body_spin_axis = celestial_query
                            .get(target_ent)
                            .ok()
                            .map(|(_, _, _, _, axial_opt, tf_opt, _, _, _, _, _)| {
                                let base_axis = tf_opt
                                    .map(|tf| (tf.rotation * Vec3::Y).as_dvec3().normalize_or_zero())
                                    .filter(|v| v.length_squared() > 0.5)
                                    .unwrap_or(DVec3::Y);
                                let sign = axial_opt
                                    .map(|a| if a.speed_rad_per_sec < -1e-9 { -1.0 } else { 1.0 })
                                    .unwrap_or(1.0);
                                base_axis * sign
                            })
                            .unwrap_or(DVec3::Y);
                        let ship_fwd = transform.forward().as_vec3().as_dvec3();
                        let ship_right = transform.right().as_vec3().as_dvec3();
                        let (t_hat, orbit_plane_label) = choose_orbit_insertion_tangent(
                            r_hat,
                            ship_fwd,
                            ship_right,
                            body_spin_axis,
                            v_tang,
                        );

                        shuttle.force_align = false;
                        shuttle.retro_align = false;
                        shuttle.autopilot_mode = AutopilotMode::OrbitInsert;
                        shuttle.autopilot_phase = AutopilotPhase::Aligning;
                        shuttle.flight_plan.valid = false;
                        shuttle.landed_body = None;
                        shuttle.braking_active = false;
                        shuttle.brake_to_universal = false;
                        shuttle.locked_thrust_dir = 0.0;
                        shuttle.locked_boost = false;
                        shuttle.orbit_warning_timer = 0.0;
                        shuttle.orbit_target_radius_m = dist;
                        shuttle.orbit_tangent_hint = t_hat;
                        shuttle.orbit_target_speed_m_s = v_circ;
                        shuttle.orbit_remaining_dv_m_s = ((target_vel + t_hat * v_circ) - rel_state.velocity).length();
                        initiate_target_alignment(&mut shuttle, &transform);
                        info!(
                            "[ORBIT] Engaging physical circular orbit insertion around '{}' [{}] | r={} ({:.1} r_s) | Target v_circ={:.2} km/s (β={:.4}) | Δv={:.2} km/s",
                            nav.target_name,
                            orbit_plane_label,
                            crate::navigation::format_nav_distance(dist),
                            if r_s > 1e-3 { dist / r_s } else { 0.0 },
                            v_circ / 1_000.0,
                            v_circ / config.c,
                            shuttle.orbit_remaining_dv_m_s / 1_000.0,
                        );
                    } else {
                        shuttle.orbit_warning_timer = 3.5;
                        shuttle.orbit_warning_msg = "TOO CLOSE TO SURFACE — CLIMB HIGHER TO ORBIT".to_string();
                        info!("[ORBIT] Inhibited around '{}': too close to surface (r={:.0} m)", nav.target_name, dist);
                    }
                }
            }
        }

        // Auto-cancel if target is cleared
        if nav.target_entity.is_none() && shuttle.autopilot_mode != AutopilotMode::Off {
            shuttle.autopilot_mode = AutopilotMode::Off;
            shuttle.autopilot_phase = AutopilotPhase::Idle;
            shuttle.align_to_target = false;
            shuttle.force_align = false;
            shuttle.retro_align = false;
            shuttle.align_locked = false;
            shuttle.tracking_braking = false;
            shuttle.tracking_brake_to_zero = false;
            shuttle.braking_active = false;
        }

        // Active Emergency Retro-Brake with X (disengages autopilot as fail-safe abort):
        // Hold X: brake relative to target / nearest celestial body
        // Hold Shift + X: brake relative to the Sun (Universal Rest Frame)
        if keyboard.pressed(KeyCode::KeyX) {
            shuttle.braking_active = true;
            shuttle.brake_to_universal = shift_pressed;
            if in_autonomous_flight {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.align_to_target = false;
            }
        } else if !in_autonomous_flight {
            shuttle.braking_active = false;
            shuttle.brake_to_universal = false;
        }

        // Respawn / Return to Origin (Numpad . or Shift+R): requires Shift modifier on R so brushing
        // R next to T (Cycle Target) never accidentally teleports you 400-1,558 ly back to Terra.
        if keyboard.just_pressed(KeyCode::NumpadDecimal)
            || (shift_pressed && keyboard.just_pressed(KeyCode::KeyR))
        {
            info!("[FLIGHT] Ship reset to Terra orbit [Shift+R / Num .]");
            shuttle.locked_thrust_dir = 0.0;
            shuttle.locked_boost = false;
            shuttle.align_to_target = false;
            shuttle.force_align = false;
            shuttle.retro_align = false;
            shuttle.align_locked = false;
            shuttle.autopilot_mode = AutopilotMode::Off;
            shuttle.autopilot_phase = AutopilotPhase::Idle;
            shuttle.flight_plan.valid = false;
            shuttle.tracking_braking = false;
            shuttle.tracking_brake_to_zero = false;
            shuttle.active_track_speed_deg = TARGET_ALIGN_SPEED_DEG;
            shuttle.landed_body = None;
            let (spawn_pos, spawn_rot, spawn_vel) = if let Some(ref mut epoch) = opt_res.epoch {
                epoch.reset_to_now();
                info!(
                    "[FLIGHT] Respawn clock resynced to live UTC: {} (orbit offset {:+.1} s)",
                    crate::ephemeris::format_utc_timestamp(epoch.unix_secs_at_t0),
                    epoch.orbit_epoch_offset_secs
                );
                crate::celestial::realistic_earth_orbital_spawn_at_epoch_with_offset(
                    epoch.startup_j2000_days,
                    epoch.orbit_epoch_offset_secs,
                )
            } else {
                let now_epoch = crate::ephemeris::RealTimeEpoch::now();
                crate::celestial::realistic_earth_orbital_spawn_at_epoch(now_epoch.j2000_days_at_t0)
            };
            upos.0 = spawn_pos;
            shuttle.position_residual = DVec3::ZERO;
            shuttle.gp_active_body = None;
            shuttle.gp_local_rapidity = DVec3::ZERO;
            shuttle.gp_coord_velocity = DVec3::ZERO;
            shuttle.gp_singularity_warning = false;
            transform.rotation = spawn_rot;
            transform.translation = Vec3::ZERO;
            rel_state.rapidity = crate::relativity::rapidity_from_velocity(spawn_vel, config.c);
            rel_state.update_from_rapidity(config.c);
            rel_state.proper_time = 0.0;
            rel_state.coordinate_time = 0.0;
            shuttle.angular_velocity = Vec3::ZERO;
            shuttle.rcs_torque = Vec3::ZERO;
            shuttle.rcs_linear = Vec3::ZERO;
            shuttle.current_grav_accel = 0.0;
            shuttle.boost_active = false;
            shuttle.braking_active = false;
            if let Some(ref mut kin) = kin_opt {
                kin.sync_from_shuttle(&rel_state, 1.0, 0.0);
            }
            // Skip position/gravity integration on the respawn frame so a stale high-gamma
            // `step_state.dt_coordinate = gamma_old * d_tau` computed earlier this frame NEVER
            // displaces the freshly respawned ship away from Terra.
            continue;
        }

        // Same-timestamp ship position at t_new = t_old + dt_coordinate:
        // planet_orbit_system & satellite_orbit_system already advanced target_upos to t_new,
        // whereas upos.0 is integrated at the end of this system. Evaluating relative vectors
        // against ship_pos_sync removes the 1-frame orbital velocity skew (~220-592 m near Terra/Station Alpha).
        let mut d_tau = d_tau;
        let mut dt_coord_sync = opt_res
            .step_state
            .as_ref()
            .filter(|s| s.dt_coordinate > 0.0)
            .map(|s| s.dt_coordinate)
            .unwrap_or(rel_state.gamma * d_tau);
        // If `[J]` OrbitInsert was JUST engaged on this frame while running at high fast-forward
        // (e.g. 100x-1000x), `shuttle_time_system` ran before input while `autopilot_mode` was
        // still `Off`. Apply the exact same angular-step Δτ cap immediately on the engagement frame
        // so one unthrottled 1.6 s frame of `g_cent` never flings the ship 478,000 km away.
        if shuttle.autopilot_mode == AutopilotMode::OrbitInsert && d_tau > 1e-6 {
            let r_orb = shuttle.orbit_target_radius_m.max(nav.distance_m).max(1_000.0);
            let v_orb = shuttle
                .orbit_target_speed_m_s
                .max(nav.relative_speed)
                .max(rel_state.velocity.length())
                .max(100.0);
            let ang_cap = (0.006 * r_orb) / (rel_state.gamma.max(1.0) * v_orb);
            let max_d_tau = 0.025_f64.min(ang_cap).max(1e-7);
            if d_tau > max_d_tau {
                let ratio = max_d_tau / d_tau;
                d_tau = max_d_tau;
                dt_coord_sync *= ratio;
            }
        }
        let sync_disp = if shuttle.landed_body.is_some() {
            DVec3::ZERO
        } else {
            rel_state.velocity * dt_coord_sync
        };
        let ship_pos_sync = upos.0 + (shuttle.position_residual + sync_disp);

        // --- AUTONOMOUS AUTOPILOT GUIDANCE LOGIC ---
        let mut ap_forward_input = 0.0f32;
        let mut ap_boost = false;
        let mut ap_braking = false;
        let mut ap_steer_dir: Option<DVec3> = None;
        let mut orbit_burn_delta_rap_mag: Option<f64> = None;

        if in_autonomous_flight {
            if let Some(target_ent) = nav.target_entity {
                if let Ok((target_upos, target_body, target_vel_opt, _)) = target_query.get(target_ent) {
                    let to_target = crate::coords::relative_pos_compensated(
                        target_upos.0,
                        upos.0,
                        shuttle.position_residual,
                    ) - sync_disp;
                    let dist = to_target.length();
                    let target_dir = if dist > 0.001 { to_target / dist } else { DVec3::NEG_Z };
                    let target_vel_now = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);

                    let body_radius = target_body.map(|b| b.physical_radius).unwrap_or(100.0);
                    let target_arrival_dist = target_arrival_distance(body_radius, config.c);
                    let remaining_dist = (dist - target_arrival_dist).max(0.0);
                    let is_small_station = body_radius < 1_000.0;
                    let close_station_hop = is_small_station && dist < 0.25 * config.c;

                    let epoch_offset = opt_res
                        .epoch
                        .as_ref()
                        .map(|e| e.orbit_epoch_offset_secs)
                        .unwrap_or(0.0);
                    let t_now = rel_state.coordinate_time + epoch_offset;
                    let lookup = |ent: Entity| {
                        celestial_query
                            .get(ent)
                            .ok()
                            .map(|(_, p, _, v, _, _, _, orb, _, _, _)| {
                                (p.0, v.map(|bv| bv.0).unwrap_or(DVec3::ZERO), orb.copied())
                            })
                    };

                    // Live closed-loop relativistic guidance direction (shared with attitude slewing):
                    // focuses dead-center on Station Alpha & close targets, dynamically predicts moving
                    // orbits during cruise/burn, and cancels cross-track velocity v_perp -> 0.
                    let live_steer_dir = compute_live_autopilot_steer_dir(
                        shuttle.autopilot_mode,
                        shuttle.autopilot_phase,
                        ship_pos_sync,
                        rel_state.velocity,
                        rel_state.gamma,
                        target_ent,
                        target_upos.0,
                        target_vel_now,
                        remaining_dist,
                        is_small_station,
                        &shuttle.flight_plan,
                        config.c,
                        t_now,
                        |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                    );
                    ap_steer_dir = Some(live_steer_dir);

                    let periodic_log = {
                        shuttle.last_ap_log_timer += dt_real_wall;
                        if shuttle.last_ap_log_timer >= 2.5 {
                            shuttle.last_ap_log_timer = 0.0;
                            true
                        } else {
                            false
                        }
                    };

                    let forward = transform.forward().as_dvec3();
                    // Angle to current desired forward guidance vector (and separately to live target center)
                    let cos_angle = forward.dot(live_steer_dir).clamp(-1.0, 1.0);
                    let angle_to_steer_deg = cos_angle.acos().to_degrees() as f32;
                    let cos_live_target = forward.dot(target_dir).clamp(-1.0, 1.0);
                    let angle_to_target_deg = cos_live_target.acos().to_degrees() as f32;

                    let current_rapidity = rel_state.rapidity.length();
                    let current_speed = rel_state.velocity.length();

                    let retro_dir = {
                        let target_rap_r =
                            crate::relativity::rapidity_from_velocity(target_vel_now, config.c);
                        let delta_rap_r = target_rap_r - rel_state.rapidity;
                        if delta_rap_r.length_squared() > 1e-12 {
                            delta_rap_r.normalize()
                        } else if nav.relative_speed > 0.5 {
                            -nav.relative_velocity.normalize()
                        } else {
                            -target_dir
                        }
                    };
                    let cos_retro = forward.dot(retro_dir).clamp(-1.0, 1.0);
                    let angle_to_retro_deg = cos_retro.acos().to_degrees() as f32;

                    // True velocity-vector overshoot check (immune to nose rotation tracking the target behind us)
                    let vel_to_target_cos = if nav.relative_velocity.length_squared() > 1.0 {
                        nav.relative_velocity
                            .normalize_or_zero()
                            .dot(target_dir)
                            .clamp(-1.0, 1.0)
                    } else {
                        1.0
                    };
                    // True velocity-vector overshoot check (immune to nose rotation tracking the target behind us).
                    // Gate by approach zone OR relativistic speed (> 0.10 c) so launching out of a nearby
                    // compact object's strong gravity well (e.g. RX J1856 pulling 110 km/s sideways at 1.29 kly
                    // from Gaia BH1) NEVER false-triggers overshoot braking on frame 1 of warp acceleration.
                    let overshoot_zone = (target_arrival_dist * 25.0).max(5.0 * config.c);
                    let is_velocity_overshot = !nav.closing
                        && nav.radial_velocity > 500.0
                        && vel_to_target_cos < -0.15
                        && (remaining_dist <= overshoot_zone || nav.relative_speed > 0.10 * config.c)
                        && ((is_small_station && nav.relative_speed > 2_000.0)
                            || nav.relative_speed > 100_000.0
                            || remaining_dist <= target_arrival_dist * 4.0);

                    // Phase 0: Pre-Flight Braking (runs FIRST when moving > 15 m/s so flight plan is calculated at full stop)
                    if shuttle.autopilot_phase == AutopilotPhase::PreBraking {
                        ap_forward_input = 0.0;
                        ap_boost = false;
                        ap_braking = true;
                        shuttle.brake_to_universal = false;
                        shuttle.align_to_target = true; // Allow Phase 1 RCS tracking_braking to decelerate spin smoothly.

                        let mut ref_vel = if close_station_hop {
                            target_vel_now
                        } else {
                            resolve_local_reference_velocity(
                                &upos,
                                &shuttle,
                                nav.target_entity,
                                &celestial_query,
                                false,
                            )
                        };
                        // If the nearest body is a distant high-speed S-star far outside its local
                        // well (`alt > 100 R` and `|ref_vel - target_vel| > 1,000 km/s`), brake to
                        // the target's rest frame instead of chasing an accelerating star 20+ AU away.
                        let distant_fast_local = !close_station_hop
                            && (ref_vel - target_vel_now).length() > 1_000_000.0
                            && nav.closest_altitude_m.map_or(false, |alt| {
                                alt > (nav.closest_body_radius_m * 100.0).max(5.0e10)
                            });
                        if distant_fast_local {
                            ref_vel = target_vel_now;
                        }

                        let rel_speed_to_ref = (rel_state.velocity - ref_vel).length();
                        let is_angular_stopped = !shuttle.tracking_braking && shuttle.angular_velocity.length() < 0.05;
                        let is_linear_stopped = rel_speed_to_ref < 5.0;

                        if is_angular_stopped && is_linear_stopped {
                            rel_state.rapidity = crate::relativity::rapidity_from_velocity(ref_vel, config.c);
                            rel_state.update_from_rapidity(config.c);
                            shuttle.angular_velocity = Vec3::ZERO;
                            shuttle.braking_active = false;
                            shuttle.brake_to_universal = false;
                            shuttle.landed_body = None;
                            // Compute the exact flight plan ONCE from the stationary launch point.
                            let plan = compute_autopilot_flight_plan(
                                shuttle.autopilot_mode,
                                ship_pos_sync,
                                rel_state.velocity,
                                Some(target_ent),
                                body_radius,
                                config.c,
                                t_now,
                                |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                            );
                            let mode_tag = if shuttle.autopilot_mode == AutopilotMode::Hyperdrive {
                                "HYPERDRIVE"
                            } else {
                                "LORENTZ"
                            };
                            info!(
                                "[{}] Flight plan pre-calculated for '{}' | c: {:.1} km/s | Drift: {} | Accel: {:.0} m/s² | Peak γ: {:.2} | Est Δτ: {:.1}s / Δt: {:.1}s",
                                mode_tag,
                                nav.target_name,
                                config.c / 1000.0,
                                crate::navigation::format_nav_distance(plan.intercept_drift_m),
                                plan.planned_accel,
                                plan.planned_peak_gamma,
                                plan.planned_proper_duration_s,
                                plan.planned_coord_duration_s
                            );
                            shuttle.flight_plan = plan;
                            shuttle.autopilot_phase = AutopilotPhase::Calculating;
                        }
                    } else if shuttle.autopilot_phase == AutopilotPhase::Calculating {
                        // Phase 1: Pre-Calculation Flight Computer Lock (wall-clock timer independent of time_scale)
                        ap_forward_input = 0.0;
                        ap_boost = false;
                        ap_braking = false;
                        shuttle.align_to_target = true;
                        shuttle.flight_plan.calc_display_timer =
                            (shuttle.flight_plan.calc_display_timer - dt_real_wall).max(0.0);

                        if shuttle.flight_plan.calc_display_timer <= 0.0 {
                            shuttle.autopilot_phase = AutopilotPhase::Aligning;
                            shuttle.braking_active = false;
                            initiate_target_alignment(&mut shuttle, &transform);
                        }
                    }

                    let c_scale = (config.c / crate::relativity::REAL_C).clamp(1e-6, 1.0);
                    let target_beta = (target_vel_now.length() / config.c).clamp(0.0, 0.999_999_999);
                    let target_gamma = 1.0 / (1.0 - target_beta * target_beta).sqrt();
                    let exact_rel_rap_vec = crate::relativity::exact_relative_rapidity(
                        rel_state.rapidity,
                        rel_state.velocity,
                        rel_state.beta,
                        rel_state.gamma,
                        target_vel_now,
                        config.c,
                    );
                    let exact_rel_rapidity = exact_rel_rap_vec.length();

                    let phase_before_mode = shuttle.autopilot_phase;
                    match shuttle.autopilot_mode {
                        AutopilotMode::Hyperdrive => {
                            // HYPERDRIVE: Uses exact same brake dampers as physical 'X' (k = 4.0),
                            // evaluated in the target's rest frame via exact 3D Lorentz composition
                            // (accurate even when custom `c` makes planetary orbital speed relativistic).
                            let rel_rapidity = exact_rel_rapidity;
                            // Evaluate s_brake using the actual EmergencyBraking step size so sublight stops
                            // (e.g. Station Alpha at 100 km) match discrete braking to < 5 km in ONE single shot,
                            // while high-γ warps (γ >= 1.2) take the upper bound with exact continuous integral.
                            let brake_step_dt = if rel_state.gamma > 1.5 {
                                (0.005 / rel_state.gamma).max(1e-14)
                            } else {
                                (dt_frame * config.time_scale).min(0.02)
                            };
                            let s_brake_discrete = calculate_exponential_brake_stopping_distance(
                                config.c,
                                rel_rapidity,
                                4.0,
                                brake_step_dt,
                            ) / target_gamma;
                            let s_brake_exact = ((config.c / 4.0) * rel_rapidity.sinh().atan()) / target_gamma;
                            let s_brake = if rel_state.gamma >= 1.2 {
                                s_brake_discrete.max(s_brake_exact)
                            } else {
                                s_brake_discrete
                            };
                            let hd_arr_hi = (0.35 * config.c).max(body_radius * 1.5);
                            let hd_arr_tol = if is_small_station {
                                50_000.0
                            } else {
                                safe_clamp_f64(
                                    target_arrival_dist * 0.35,
                                    (25_000_000.0 * c_scale).min(hd_arr_hi),
                                    hd_arr_hi,
                                )
                            };

                            match shuttle.autopilot_phase {
                                AutopilotPhase::Calculating | AutopilotPhase::PreBraking => {}
                                AutopilotPhase::Aligning => {
                                    shuttle.align_to_target = true;
                                    if remaining_dist <= hd_arr_tol && nav.relative_speed < 15.0 {
                                        shuttle.autopilot_phase = AutopilotPhase::EmergencyBraking;
                                    } else if angle_to_steer_deg < 1.0 && !shuttle.tracking_braking {
                                        shuttle.autopilot_phase = AutopilotPhase::Accelerating;
                                    }
                                }
                                AutopilotPhase::Accelerating | AutopilotPhase::Cruising => {
                                    shuttle.align_to_target = true;

                                    // Exact relativistic 1-step lead buffer + protective orbital cushion:
                                    // guarantees zero surface collisions even at γ = 200+ or after texture hitches.
                                    let safety_margin = if is_small_station {
                                        5_000.0
                                    } else {
                                        let c_scale = (config.c / crate::relativity::REAL_C).clamp(1e-5, 1.0);
                                        safe_clamp_f64(
                                            target_arrival_dist * 0.08,
                                            15_000_000.0 * c_scale,
                                            40_000_000.0 * c_scale,
                                        )
                                    };
                                    let step_mult = if is_small_station { 1.1 } else { 2.0 };
                                    let lead_buffer = rel_state.gamma
                                        * nav.relative_speed.max(if is_small_station { 1_000.0 } else { config.c * 0.01 })
                                        * d_tau
                                        * step_mult
                                        + safety_margin;

                                    // True velocity-vector overshoot detection (works even if nose keeps tracking target)
                                    let live_cos = forward.dot(target_dir).clamp(-1.0, 1.0);
                                    let is_overshot = is_velocity_overshot
                                        || (live_cos < -0.2 && nav.relative_speed >= 250.0)
                                        || (remaining_dist <= target_arrival_dist * 2.0 && nav.radial_velocity > 100.0);

                                    if remaining_dist <= s_brake + lead_buffer || is_overshot {
                                        let v_rel_now = rel_state.velocity - target_vel_now;
                                        let perp_miss_v = v_rel_now - target_dir * v_rel_now.dot(target_dir);
                                        shuttle.autopilot_phase = AutopilotPhase::EmergencyBraking;
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = true;
                                        info!(
                                            "[HYPERDRIVE] Dropping from warp to sublight | Trigger: {} | Rem dist: {} | s_brake: {} | Speed: {:.1} km/s | LatV: {:.2} km/s",
                                            if is_overshot { "overshoot" } else { "s_brake" },
                                            crate::navigation::format_nav_distance(remaining_dist),
                                            crate::navigation::format_nav_distance(s_brake),
                                            nav.relative_speed / 1000.0,
                                            perp_miss_v.length() / 1000.0
                                        );
                                    } else {
                                        // Only enter genuine coasting (`Cruising`, main engines OFF) once we have reached
                                        // the flight plan's planned peak rapidity (`Peak γ`) — or when already placed in
                                        // `Cruising` without an active flight plan. While climbing toward `Peak γ`, stay
                                        // in `Accelerating` so the HUD banner and engine plumes match the real thrust state.
                                        let has_peak_cap = shuttle.flight_plan.valid
                                            && shuttle.flight_plan.planned_peak_rapidity > 1e-4;
                                        let peak_rap = shuttle.flight_plan.planned_peak_rapidity;
                                        let reached_peak = if shuttle.autopilot_phase == AutopilotPhase::Cruising {
                                            !has_peak_cap || rel_rapidity >= peak_rap * 0.995
                                        } else {
                                            has_peak_cap && rel_rapidity >= peak_rap - 1e-6
                                        };

                                        if reached_peak {
                                            shuttle.autopilot_phase = AutopilotPhase::Cruising;
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            ap_braking = false;
                                            // Precision zero-thrust cross-track RCS trim during interstellar coasting:
                                            // preserves exact `|rapidity|` (`γ == Peak γ`, engines OFF) while aligning
                                            // the velocity vector onto the exact `f64` intercept line-of-sight `los_int`
                                            // (never the 3x thrust-bias `live_steer_dir`, which would overdrive `v_perp`).
                                            let rap_mag = rel_state.rapidity.length();
                                            if remaining_dist > s_brake * 1.2 && rap_mag > 1e-4 {
                                                let t_go_c = (remaining_dist
                                                    / rel_state.velocity.length().max(config.c * 0.1))
                                                .min(shuttle.flight_plan.planned_coord_duration_s.max(1.0));
                                                let (p_int_c, _) = predict_entity_world_state(
                                                    target_ent,
                                                    t_now,
                                                    t_now + t_go_c,
                                                    &lookup,
                                                );
                                                let to_int_c = crate::coords::relative_pos_compensated(
                                                    p_int_c,
                                                    upos.0,
                                                    shuttle.position_residual,
                                                ) - sync_disp;
                                                if to_int_c.length_squared() > 1.0 {
                                                    let los_int = to_int_c.normalize();
                                                    let rap_dir = rel_state.rapidity / rap_mag;
                                                    if rap_dir.dot(los_int) > 0.996 {
                                                        rel_state.rapidity = los_int * rap_mag;
                                                        rel_state.update_from_rapidity(config.c);
                                                    }
                                                }
                                            }
                                            if periodic_log && in_autonomous_flight {
                                                info!(
                                                    "[HYPERDRIVE] Coasting at Peak γ | Rem dist: {} | RelSpeed: {:.1} km/s | β: {:.6} | γ: {:.2}",
                                                    crate::navigation::format_nav_distance(remaining_dist),
                                                    nav.relative_speed / 1000.0,
                                                    rel_state.beta,
                                                    rel_state.gamma
                                                );
                                            }
                                        } else {
                                            shuttle.autopilot_phase = AutopilotPhase::Accelerating;
                                            ap_forward_input = 1.0;
                                            ap_boost = true;
                                            ap_braking = false;
                                            if periodic_log && in_autonomous_flight {
                                                info!(
                                                    "[HYPERDRIVE] Accelerating at warp | Rem dist: {} | RelSpeed: {:.1} km/s | β: {:.6} | γ: {:.2}",
                                                    crate::navigation::format_nav_distance(remaining_dist),
                                                    nav.relative_speed / 1000.0,
                                                    rel_state.beta,
                                                    rel_state.gamma
                                                );
                                            }
                                        }
                                    }
                                }
                                AutopilotPhase::EmergencyBraking => {
                                    shuttle.align_to_target = true;
                                    ap_braking = true; // Engage exact 'X' dampers (k = 4.0)
                                    shuttle.brake_to_universal = false; // Brake relative to target body.

                                    // One-shot full stop at target arrival distance (100 km for stations, 0.1–3.2 ls for bodies)
                                    if nav.relative_speed < 15.0 || (current_rapidity < 1e-4 && current_speed < 15.0) {
                                        if remaining_dist <= hd_arr_tol {
                                            if angle_to_target_deg < 1.0 && !shuttle.tracking_braking {
                                                shuttle.autopilot_phase = AutopilotPhase::Arrived;
                                            }
                                        } else {
                                            // Overshot or deflected: refresh flight plan from current range & re-align.
                                            let mut refreshed = compute_autopilot_flight_plan(
                                                shuttle.autopilot_mode,
                                                ship_pos_sync,
                                                rel_state.velocity,
                                                Some(target_ent),
                                                body_radius,
                                                config.c,
                                                t_now,
                                                |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                                            );
                                            refreshed.calc_display_timer = 0.0;
                                            shuttle.flight_plan = refreshed;
                                            initiate_target_alignment(&mut shuttle, &transform);
                                            shuttle.autopilot_phase = AutopilotPhase::Aligning;
                                        }
                                    }
                                }
                                AutopilotPhase::TerminalApproach => {
                                    shuttle.align_to_target = true;
                                    let hd_term_hi = (0.12 * config.c).max(body_radius * 0.6);
                                    let arrival_tolerance = if is_small_station {
                                        200.0
                                    } else {
                                        safe_clamp_f64(
                                            target_arrival_dist * 0.25,
                                            (8_000_000.0 * c_scale).min(hd_term_hi),
                                            hd_term_hi,
                                        )
                                    };
                                    if remaining_dist <= arrival_tolerance {
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = true;
                                        if angle_to_target_deg < 0.8
                                            && !shuttle.tracking_braking
                                            && (nav.relative_speed < 15.0 || (current_rapidity < 1e-4 && current_speed < 15.0))
                                        {
                                            shuttle.autopilot_phase = AutopilotPhase::Arrived;
                                        }
                                    } else if angle_to_target_deg < 3.0 {
                                        let target_v = if is_small_station {
                                            ((remaining_dist * 40.0).sqrt()).clamp(15.0, 2_500.0_f64.min(0.05 * config.c).max(15.0))
                                        } else {
                                            safe_clamp_f64((remaining_dist * 200_000.0).sqrt(), 50.0, 0.05 * config.c)
                                        };
                                        let lateral_speed = (nav.relative_velocity
                                            - target_dir * nav.relative_velocity.dot(target_dir))
                                            .length();
                                        if (!nav.closing && nav.relative_speed > 30.0)
                                            || lateral_speed > (target_v * 0.25).max(20.0)
                                        {
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            ap_braking = true;
                                        } else if nav.relative_speed < target_v * 0.85 {
                                            ap_forward_input = 1.0;
                                            ap_boost = false;
                                            ap_braking = false;
                                        } else if nav.relative_speed > target_v * 1.15 {
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            ap_braking = true;
                                        }
                                    } else {
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = true;
                                    }
                                }
                                AutopilotPhase::Arrived => {
                                    // Parked safely in orbit: match target orbital velocity and disengage autopilot
                                    shuttle.autopilot_mode = AutopilotMode::Off;
                                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                                    shuttle.flight_plan.valid = false;
                                    shuttle.align_to_target = false;
                                    shuttle.braking_active = false;
                                    ap_forward_input = 0.0;
                                    ap_boost = false;
                                    ap_braking = false;
                                    let target_vel = if let Some(target_ent) = nav.target_entity {
                                        if let Ok((_, _, target_vel_opt, _)) = target_query.get(target_ent) {
                                            target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO)
                                        } else {
                                            DVec3::ZERO
                                        }
                                    } else {
                                        DVec3::ZERO
                                    };
                                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(target_vel, config.c);
                                    rel_state.update_from_rapidity(config.c);
                                    shuttle.angular_velocity = Vec3::ZERO;
                                    info!(
                                        "[HYPERDRIVE] Orbit insertion complete! Arrived at {} | Dist: {}",
                                        nav.target_name,
                                        crate::navigation::format_nav_distance(dist)
                                    );
                                }
                                _ => {}
                            }
                        }
                        AutopilotMode::Lorentz => {
                            // LORENTZ: Predictive Relativistic Brachistochrone trajectory with uncapped γ
                            // and synchronized d_tau (100% invariant to 0.005x–5x time_scale).
                            let proper_accel = if shuttle.flight_plan.valid {
                                shuttle.flight_plan.planned_accel
                            } else {
                                25_000_000.0 * (config.c / crate::relativity::REAL_C).clamp(1e-6, 1.0)
                            };

                            let rel_speed = nav.relative_speed;
                            // Exact moving-target relativistic stopping distance in coordinate space:
                            //   - At sublight (`γ_ship < 1.5`), use exact Lorentz boost composition
                            //     `Δx_close = (c² / (a * γ_target)) * (γ_rel - 1)`.
                            //   - At relativistic speeds (`γ_ship >= 1.5`), evaluate the target's EXACT
                            //     future Keplerian position `predict_target(t_now + Δt_stop)` so even
                            //     multi-week curved planetary orbits under low custom `c` hit dead-center.
                            let rel_gamma = exact_rel_rapidity.cosh();
                            let rel_beta_phys = exact_rel_rapidity.tanh();
                            let t_flip_proper = 4.5;

                            let ship_theta = rel_state.rapidity.length();
                            let ship_speed_now = rel_state.velocity.length();
                            let ship_dir = if ship_speed_now > 1e-3 {
                                rel_state.velocity / ship_speed_now
                            } else {
                                target_dir
                            };
                            let target_rap = crate::relativity::rapidity_from_velocity(target_vel_now, config.c);
                            let rap_along = target_rap.dot(ship_dir);
                            let dt_stop_coord = if rap_along >= 0.0 {
                                (config.c / proper_accel) * (ship_theta.sinh() - rap_along.sinh()).max(0.0)
                            } else {
                                (config.c / proper_accel) * (ship_theta.sinh() + (-rap_along).sinh())
                            };
                            let d_ship_stop = (config.c * config.c / proper_accel)
                                * (rel_state.gamma - rap_along.cosh()).max(0.0);

                            // Effective remaining distance to where the target will ACTUALLY be at stop time.
                            let (d_stop, d_flip, eff_rem_flip, eff_rem_dec) = if rel_state.gamma >= 1.5 {
                                let dt_flip_coord = rel_state.gamma * t_flip_proper;
                                let d_ship_flip = dt_flip_coord * ship_speed_now;
                                let (p_at_flip_stop, _) =
                                    predict_entity_world_state(target_ent, t_now, t_now + dt_flip_coord + dt_stop_coord, &lookup);
                                let (p_at_dec_stop, _) =
                                    predict_entity_world_state(target_ent, t_now, t_now + dt_stop_coord, &lookup);
                                let rem_flip = ((p_at_flip_stop - ship_pos_sync).length() - target_arrival_dist).max(0.0);
                                let rem_dec = ((p_at_dec_stop - ship_pos_sync).length() - target_arrival_dist).max(0.0);
                                (d_ship_stop, d_ship_flip, rem_flip, rem_dec)
                            } else {
                                let d_s = (config.c * config.c * (rel_gamma - 1.0)) / (proper_accel * target_gamma);
                                let d_f = rel_state.gamma * rel_speed * t_flip_proper;
                                (d_s, d_f, remaining_dist, remaining_dist)
                            };

                            // Exact relativistic 1-step lead buffer with ship coordinate time `dt_coord = γ_ship * dτ`.
                            let frame_lead = rel_state.gamma * rel_speed * d_tau * 1.25;
                            let lead_hi = (0.08 * config.c).max(body_radius * 0.4);
                            let lead_margin = if is_small_station {
                                (d_stop * 0.02).max(5_000.0)
                            } else {
                                (d_stop * 0.015).max(safe_clamp_f64(
                                    target_arrival_dist * 0.15,
                                    (4_500_000.0 * c_scale).min(lead_hi),
                                    lead_hi,
                                ))
                            };
                            let approach_window = if is_small_station {
                                250_000.0
                            } else {
                                (3.0 * config.c).max(target_arrival_dist * 0.75)
                            };
                            let term_speed_cap = 10_000.0_f64.min(0.15 * config.c).max(150.0);
                            let arr_hi = (0.12 * config.c).max(body_radius * 0.6);
                            let arrival_tolerance = if is_small_station {
                                35_000.0
                            } else {
                                safe_clamp_f64(
                                    target_arrival_dist * 0.22,
                                    (6_000_000.0 * c_scale).min(arr_hi),
                                    arr_hi,
                                )
                            };

                            match shuttle.autopilot_phase {
                                AutopilotPhase::Calculating | AutopilotPhase::PreBraking => {}
                                AutopilotPhase::Aligning => {
                                    shuttle.align_to_target = true;
                                    if remaining_dist <= approach_window && nav.relative_speed < term_speed_cap {
                                        // Already in close approach window at sublight speed: transition directly to TerminalApproach
                                        initiate_target_alignment(&mut shuttle, &transform);
                                        shuttle.autopilot_phase = AutopilotPhase::TerminalApproach;
                                    } else if angle_to_steer_deg < 1.0 && !shuttle.tracking_braking {
                                        shuttle.autopilot_phase = AutopilotPhase::Accelerating;
                                    }
                                }
                                AutopilotPhase::Accelerating => {
                                    shuttle.align_to_target = true;
                                    let live_cos = forward.dot(target_dir).clamp(-1.0, 1.0);
                                    let is_overshot = is_velocity_overshot
                                        || (live_cos < -0.2 && nav.relative_speed >= 250.0)
                                        || (remaining_dist <= target_arrival_dist * 2.0 && nav.radial_velocity > 100.0);

                                    if remaining_dist <= arrival_tolerance {
                                        shuttle.autopilot_phase = AutopilotPhase::TerminalApproach;
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = true;
                                    } else if eff_rem_flip <= d_stop + d_flip + frame_lead + lead_margin || is_overshot {
                                        shuttle.autopilot_phase = AutopilotPhase::Flipping;
                                        info!(
                                            "[LORENTZ] Midcourse turnover flip initiated (180°) | Rem dist: {} | d_stop: {} | d_flip: {} | RelSpeed: {:.1} km/s | γ: {:.1}",
                                            crate::navigation::format_nav_distance(remaining_dist),
                                            crate::navigation::format_nav_distance(d_stop),
                                            crate::navigation::format_nav_distance(d_flip),
                                            nav.relative_speed / 1000.0,
                                            rel_gamma
                                        );
                                    } else {
                                        ap_forward_input = 1.0;
                                        ap_boost = true;
                                        if periodic_log && in_autonomous_flight {
                                            info!(
                                                "[LORENTZ] Accelerating | Rem dist: {} | RelSpeed: {:.1} km/s | β_rel: {:.6} | γ_rel: {:.2}",
                                                crate::navigation::format_nav_distance(remaining_dist),
                                                nav.relative_speed / 1000.0,
                                                rel_beta_phys,
                                                rel_gamma
                                            );
                                        }
                                    }
                                }
                                AutopilotPhase::Flipping => {
                                    ap_forward_input = 0.0;
                                    ap_boost = false;
                                    shuttle.align_to_target = true;
                                    // Tracking system turns towards physical retrograde (-rel_state.velocity)
                                    // Once rotation reaches < 1.5° of retrograde, it transitions to Decelerating
                                }
                                AutopilotPhase::Decelerating => {
                                    shuttle.align_to_target = true;

                                    let is_overshot = !nav.closing && nav.radial_velocity > 50.0;
                                    let retro_trigger = d_stop + frame_lead + lead_margin;

                                    // CLOSED-LOOP ROCKET BRAKING CONTROLLER WITH HYSTERESIS:
                                    // Compare against exact Keplerian future-stop distance `eff_rem_dec` so
                                    // curved planetary orbits never cause multi-million-km undershoot or overshoot.
                                    let release_trigger = retro_trigger + lead_margin * 0.25;
                                    let need_burn = if shuttle.last_need_burn {
                                        eff_rem_dec <= release_trigger || is_overshot
                                    } else {
                                        eff_rem_dec <= retro_trigger || is_overshot
                                    };

                                    if need_burn {
                                        if angle_to_retro_deg < 25.0 {
                                            if nav.relative_speed > 25.0 {
                                                ap_forward_input = 1.0;
                                                ap_boost = true;
                                                ap_braking = false;
                                            } else {
                                                // Near complete stop relative to target: apply dampers to zero residual motion
                                                ap_forward_input = 0.0;
                                                ap_boost = false;
                                                ap_braking = true;
                                            }
                                        } else {
                                            // Slewing nose toward retrograde
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            if is_overshot {
                                                ap_braking = true; // Slam dampers while slewing to retrograde during overshoot
                                            }
                                        }
                                    } else {
                                        // Ahead of schedule: coast in free fall facing retrograde towards target.
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = false;
                                    }

                                    // Diagnostic logging for retro-burn vs free-fall state changes and periodic updates
                                    if need_burn != shuttle.last_need_burn || (periodic_log && in_autonomous_flight) {
                                        shuttle.last_need_burn = need_burn;
                                        if need_burn {
                                            info!(
                                                "[LORENTZ] Retro-burn firing | Rem dist: {} | d_stop: {} | RelSpeed: {:.1} km/s | β_rel: {:.6} | γ_rel: {:.2}",
                                                crate::navigation::format_nav_distance(remaining_dist),
                                                crate::navigation::format_nav_distance(d_stop),
                                                nav.relative_speed / 1000.0,
                                                rel_beta_phys,
                                                rel_gamma,
                                            );
                                        } else {
                                            let delta_dist = remaining_dist - d_stop;
                                            info!(
                                                "[LORENTZ] Free-fall retro-coasting | Rem dist: {} | d_stop: {} (excess: {}) | RelSpeed: {:.1} km/s",
                                                crate::navigation::format_nav_distance(remaining_dist),
                                                crate::navigation::format_nav_distance(d_stop),
                                                crate::navigation::format_nav_distance(delta_dist),
                                                nav.relative_speed / 1000.0,
                                            );
                                        }
                                    }

                                    if remaining_dist <= approach_window && nav.relative_speed < term_speed_cap {
                                        initiate_target_alignment(&mut shuttle, &transform);
                                        shuttle.autopilot_phase = AutopilotPhase::TerminalApproach;
                                        info!(
                                            "[LORENTZ] Entering terminal approach | Rem dist: {} | RelSpeed: {:.1} km/s",
                                            crate::navigation::format_nav_distance(remaining_dist),
                                            nav.relative_speed / 1000.0
                                        );
                                    } else if (remaining_dist > approach_window || is_overshot) && nav.relative_speed < 500.0 {
                                        // Stopped outside approach window or finished stopping after overshoot:
                                        // refresh flight plan from current range so Aligning never points at a stale intercept.
                                        let mut refreshed = compute_autopilot_flight_plan(
                                            shuttle.autopilot_mode,
                                            ship_pos_sync,
                                            rel_state.velocity,
                                            Some(target_ent),
                                            body_radius,
                                            config.c,
                                            t_now,
                                            |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                                        );
                                        refreshed.calc_display_timer = 0.0;
                                        shuttle.flight_plan = refreshed;
                                        initiate_target_alignment(&mut shuttle, &transform);
                                        shuttle.autopilot_phase = AutopilotPhase::Aligning;
                                        info!(
                                            "[LORENTZ] Repositioning burn needed | Rem dist: {} | Re-engaging alignment",
                                            crate::navigation::format_nav_distance(remaining_dist)
                                        );
                                    }
                                }
                                AutopilotPhase::TerminalApproach => {
                                    shuttle.align_to_target = true;

                                    if remaining_dist <= arrival_tolerance {
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = true;
                                        // Wait for craft to face target DEAD-CENTER (< 0.8°) and damp out residual motion
                                        if angle_to_target_deg < 0.8
                                            && !shuttle.tracking_braking
                                            && (nav.relative_speed < 15.0 || (current_rapidity < 1e-4 && current_speed < 15.0))
                                        {
                                            shuttle.autopilot_phase = AutopilotPhase::Arrived;
                                        }
                                    } else if angle_to_target_deg < 3.0 {
                                        let target_v = if is_small_station {
                                            ((remaining_dist * 40.0).sqrt()).clamp(15.0, 2_500.0_f64.min(0.05 * config.c).max(15.0))
                                        } else {
                                            safe_clamp_f64((remaining_dist * 200_000.0).sqrt(), 50.0, 0.05 * config.c)
                                        };

                                        let lateral_speed = (nav.relative_velocity
                                            - target_dir * nav.relative_velocity.dot(target_dir))
                                            .length();
                                        let current_v = nav.relative_speed;
                                        if (!nav.closing && current_v > 30.0)
                                            || lateral_speed > (target_v * 0.25).max(25.0)
                                        {
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            ap_braking = true;
                                        } else if current_v < target_v * 0.85 {
                                            ap_forward_input = 1.0;
                                            ap_boost = !is_small_station && remaining_dist > 0.10 * config.c;
                                            ap_braking = false;
                                        } else if current_v > target_v * 1.15 {
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            ap_braking = true;
                                        } else {
                                            ap_forward_input = 0.0;
                                            ap_boost = false;
                                            ap_braking = false;
                                        }
                                    } else {
                                        // Finish 180° turn to dead-center before gliding in
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = true;
                                    }

                                    if periodic_log {
                                        let action_str = if ap_braking {
                                            "Braking"
                                        } else if ap_boost {
                                            "Boost"
                                        } else if ap_forward_input > 0.0 {
                                            "Thrust"
                                        } else {
                                            "Coasting"
                                        };
                                        info!(
                                            "[LORENTZ] Terminal approach glide | Rem dist: {} | Speed: {:.1} km/s | Action: {}",
                                            crate::navigation::format_nav_distance(remaining_dist),
                                            nav.relative_speed / 1000.0,
                                            action_str
                                        );
                                    }
                                }
                                AutopilotPhase::Arrived => {
                                    // Parked safely in orbit: match target orbital velocity and disengage autopilot
                                    shuttle.autopilot_mode = AutopilotMode::Off;
                                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                                    shuttle.flight_plan.valid = false;
                                    shuttle.align_to_target = false;
                                    shuttle.braking_active = false;
                                    ap_forward_input = 0.0;
                                    ap_boost = false;
                                    ap_braking = false;
                                    let target_vel = if let Some(target_ent) = nav.target_entity {
                                        if let Ok((_, _, target_vel_opt, _)) = target_query.get(target_ent) {
                                            target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO)
                                        } else {
                                            DVec3::ZERO
                                        }
                                    } else {
                                        DVec3::ZERO
                                    };
                                    rel_state.rapidity = crate::relativity::rapidity_from_velocity(target_vel, config.c);
                                    rel_state.update_from_rapidity(config.c);
                                    shuttle.angular_velocity = Vec3::ZERO;
                                    info!(
                                        "[LORENTZ] Orbit insertion complete! Arrived at {} | Dist: {}",
                                        nav.target_name,
                                        crate::navigation::format_nav_distance(dist)
                                    );
                                }
                                _ => {}
                            }
                        }
                        AutopilotMode::OrbitInsert => {
                            let mass_kg = target_body.map(|b| b.mass_kg).unwrap_or(0.0);
                            // Evaluate exact instantaneous radial vector at current compensated position
                            // (without `sync_disp` lead) so `t_hat` is strictly orthogonal to `r_hat` at
                            // handoff into free-fall Leapfrog (gives <0.02% circular eccentricity).
                            let rel_from_body = -crate::coords::relative_pos_compensated(
                                target_upos.0,
                                upos.0,
                                shuttle.position_residual,
                            );
                            let r_dist = rel_from_body.length();
                            if let Some(v_circ) = compute_relativistic_circular_orbit_speed(
                                mass_kg,
                                r_dist,
                                body_radius,
                                config.c,
                            ) {
                                let r_hat = rel_from_body / r_dist.max(1.0);
                                let raw_t = shuttle.orbit_tangent_hint
                                    - r_hat * shuttle.orbit_tangent_hint.dot(r_hat);
                                let t_hat = if raw_t.length_squared() > 1e-6 {
                                    raw_t.normalize()
                                } else {
                                    let fallback = DVec3::Y.cross(r_hat);
                                    if fallback.length_squared() > 1e-4 {
                                        fallback.normalize()
                                    } else {
                                        DVec3::X.cross(r_hat).normalize()
                                    }
                                };
                                shuttle.orbit_tangent_hint = t_hat;
                                let v_orbit_target = target_vel_now + t_hat * v_circ;
                                let rap_target =
                                    crate::relativity::rapidity_from_velocity(v_orbit_target, config.c);
                                let delta_rap = rap_target - rel_state.rapidity;
                                let delta_rap_mag = delta_rap.length();
                                let dv_mag = (v_orbit_target - rel_state.velocity).length();

                                shuttle.orbit_target_speed_m_s = v_circ;
                                shuttle.orbit_remaining_dv_m_s = dv_mag;

                                let v_tol = (v_circ * 0.002).max(2.0);
                                if dv_mag <= v_tol || delta_rap_mag <= 1e-8 {
                                    rel_state.rapidity = rap_target;
                                    rel_state.update_from_rapidity(config.c);
                                    shuttle.autopilot_mode = AutopilotMode::Off;
                                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                                    shuttle.align_to_target = false;
                                    shuttle.braking_active = false;
                                    shuttle.angular_velocity = Vec3::ZERO;
                                    shuttle.orbit_remaining_dv_m_s = 0.0;
                                    ap_forward_input = 0.0;
                                    ap_boost = false;
                                    ap_braking = false;
                                    let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg
                                        / (config.c * config.c);
                                    // When completing circular orbit insertion inside a compact object's
                                    // Gullstrand-Painleve strong-field zone (`r < 100 r_s`), seed the GP
                                    // chart directly with exact analytical `v_loc = v_circ - v_river` so
                                    // the orbit transitions into free-fall RK4 with zero eccentricity.
                                    if r_s > 1.0 && r_dist < r_s * crate::relativity::GP_STRONG_FIELD_RS_MULT {
                                        if let Ok((_, _, _, _, _, b_tf_opt, _, _, compact_opt, _, _)) =
                                            celestial_query.get(target_ent)
                                        {
                                            if compact_opt.map(|co| co.kind)
                                                != Some(crate::gr::CompactObjectKind::Wormhole)
                                            {
                                                let kerr_spin =
                                                    compact_opt.map(|co| co.kerr_spin).unwrap_or(0.0);
                                                let spin_axis = b_tf_opt
                                                    .map(|tf| {
                                                        (tf.rotation * Vec3::Y)
                                                            .as_dvec3()
                                                            .normalize_or_zero()
                                                    })
                                                    .filter(|v| v.length_squared() > 0.5)
                                                    .unwrap_or(DVec3::Y);
                                                let v_river = crate::relativity::gp_river_velocity(
                                                    rel_from_body,
                                                    r_s,
                                                    kerr_spin,
                                                    spin_axis,
                                                    config.c,
                                                );
                                                let v_loc = t_hat * v_circ - v_river;
                                                if v_loc.length() < 0.999_999 * config.c {
                                                    shuttle.gp_active_body = Some(target_ent);
                                                    shuttle.gp_local_rapidity =
                                                        crate::relativity::rapidity_from_velocity(
                                                            v_loc,
                                                            config.c,
                                                        );
                                                    shuttle.gp_singularity_warning = false;
                                                }
                                            }
                                        }
                                    }
                                    let period_s =
                                        (std::f64::consts::TAU * r_dist) / v_circ.max(1.0);
                                    info!(
                                        "[ORBIT] Stable relativistic circular orbit established around '{}' | r={} ({:.1} r_s) | v_circ={:.2} km/s (β={:.4}, γ={:.4}) | Period={:.2} s",
                                        nav.target_name,
                                        crate::navigation::format_nav_distance(r_dist),
                                        if r_s > 1e-3 { r_dist / r_s } else { 0.0 },
                                        v_circ / 1_000.0,
                                        v_circ / config.c,
                                        rel_state.gamma,
                                        period_s,
                                    );
                                } else {
                                    let burn_dir = delta_rap / delta_rap_mag;
                                    ap_steer_dir = Some(burn_dir);
                                    shuttle.align_to_target = true;
                                    orbit_burn_delta_rap_mag = Some(delta_rap_mag);

                                    let angle_to_burn_deg =
                                        forward.dot(burn_dir).clamp(-1.0, 1.0).acos().to_degrees()
                                            as f32;
                                    // Hysteresis prevents tight compact-object orbits from kicking back
                                    // from Accelerating -> Aligning mid-burn and flinging outward.
                                    let burn_thresh = if shuttle.autopilot_phase == AutopilotPhase::Accelerating {
                                        45.0
                                    } else {
                                        12.0
                                    };
                                    if angle_to_burn_deg < burn_thresh && !shuttle.tracking_braking {
                                        shuttle.autopilot_phase = AutopilotPhase::Accelerating;
                                        ap_forward_input = 1.0;
                                        ap_boost = dv_mag > 15_000.0;
                                        ap_braking = false;
                                    } else {
                                        shuttle.autopilot_phase = AutopilotPhase::Aligning;
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = false;
                                    }
                                    if periodic_log {
                                        info!(
                                            "[ORBIT] {:?} around '{}' | r={} | v_circ={:.1} km/s | Δv rem={:.1} km/s | align={:.1}°",
                                            shuttle.autopilot_phase,
                                            nav.target_name,
                                            crate::navigation::format_nav_distance(r_dist),
                                            v_circ / 1_000.0,
                                            dv_mag / 1_000.0,
                                            angle_to_burn_deg,
                                        );
                                    }
                                }
                            } else {
                                shuttle.autopilot_mode = AutopilotMode::Off;
                                shuttle.autopilot_phase = AutopilotPhase::Idle;
                                shuttle.align_to_target = false;
                                shuttle.braking_active = false;
                                shuttle.orbit_warning_timer = 3.5;
                                shuttle.orbit_warning_msg =
                                    "ORBIT INSERTION ABORTED — UNSAFE ALTITUDE".to_string();
                                ap_forward_input = 0.0;
                                ap_boost = false;
                                ap_braking = false;
                            }
                        }
                        _ => {}
                    }

                    // If autopilot phase transitioned on this frame (e.g. Accelerating -> Flipping),
                    // refresh ap_steer_dir immediately so attitude slewing NEVER checks alignment against
                    // the previous phase's vector (fixes 1-frame Flipping skip bug).
                    if shuttle.autopilot_phase != phase_before_mode
                        && matches!(
                            shuttle.autopilot_mode,
                            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz
                        )
                    {
                        ap_steer_dir = Some(compute_live_autopilot_steer_dir(
                            shuttle.autopilot_mode,
                            shuttle.autopilot_phase,
                            ship_pos_sync,
                            rel_state.velocity,
                            rel_state.gamma,
                            target_ent,
                            target_upos.0,
                            target_vel_now,
                            remaining_dist,
                            is_small_station,
                            &shuttle.flight_plan,
                            config.c,
                            t_now,
                            |t_fut| predict_entity_world_state(target_ent, t_now, t_fut, &lookup),
                        ));
                    }
                }
            }
        }

        if shuttle.autopilot_mode != shuttle.prev_autopilot_mode
            || shuttle.autopilot_phase != shuttle.prev_autopilot_phase
        {
            let target_str = if shuttle.autopilot_mode != AutopilotMode::Off {
                format!("{} [{}]", nav.target_name, crate::navigation::format_nav_distance(nav.distance_m))
            } else {
                "None".to_string()
            };
            info!(
                "[AUTOPILOT] Mode: {:?} | Phase: {:?} -> {:?} | Target: {} | RelSpeed: {:.1} km/s | β: {:.6} | γ: {:.2}",
                shuttle.autopilot_mode,
                shuttle.prev_autopilot_phase,
                shuttle.autopilot_phase,
                target_str,
                nav.relative_speed / 1000.0,
                rel_state.beta,
                rel_state.gamma,
            );
            shuttle.prev_autopilot_mode = shuttle.autopilot_mode;
            shuttle.prev_autopilot_phase = shuttle.autopilot_phase;
        }

        // --- CRUISE CONTROL / AUTOPILOT THRUSTER LOCKS ---
        let mouse_left_held = is_cursor_locked && mouse_buttons.pressed(MouseButton::Left);
        let mouse_right_held = is_cursor_locked && mouse_buttons.pressed(MouseButton::Right);
        let mouse_left_clicked = is_cursor_locked && mouse_buttons.just_pressed(MouseButton::Left);
        let mouse_right_clicked = is_cursor_locked && mouse_buttons.just_pressed(MouseButton::Right);

        // Ctrl + Z or Ctrl + Left Click: Forward Cruise Lock
        if ctrl_pressed && (keyboard.just_pressed(KeyCode::KeyW) || mouse_left_clicked) {
            shuttle.locked_thrust_dir = 1.0;
            shuttle.locked_boost = shift_pressed;
        }

        // Ctrl + S or Ctrl + Right Click: Reverse Cruise Lock
        if ctrl_pressed && (keyboard.just_pressed(KeyCode::KeyS) || mouse_right_clicked) {
            shuttle.locked_thrust_dir = -1.0;
            shuttle.locked_boost = shift_pressed;
        }

        // Cancel lock if user taps Z, S, Left Click, Right Click, or X without Ctrl
        if !ctrl_pressed && (
            keyboard.just_pressed(KeyCode::KeyW)
            || keyboard.just_pressed(KeyCode::KeyS)
            || keyboard.just_pressed(KeyCode::KeyX)
            || mouse_left_clicked
            || mouse_right_clicked
        ) {
            shuttle.locked_thrust_dir = 0.0;
            shuttle.locked_boost = false;
        }

        // Determine forward/reverse burn and boost state
        let forward_input = if in_autonomous_flight {
            shuttle.boost_active = ap_boost;
            shuttle.braking_active = ap_braking;
            ap_forward_input
        } else if shuttle.locked_thrust_dir != 0.0 {
            shuttle.boost_active = shuttle.locked_boost || (shift_pressed && shuttle.locked_thrust_dir != 0.0);
            shuttle.locked_thrust_dir
        } else {
            let mut f_in = 0.0f32;
            if keyboard.pressed(KeyCode::KeyW) || mouse_left_held { // Physical 'Z' on AZERTY or Left Click
                f_in += 1.0;
            }
            if keyboard.pressed(KeyCode::KeyS) || mouse_right_held { // Physical 'S' on AZERTY or Right Click
                f_in -= 1.0;
            }
            f_in
        };
        shuttle.thruster_forward = forward_input;

        let strafe_input = if in_autonomous_flight {
            0.0f32
        } else {
            let mut s_in = 0.0f32;
            if keyboard.pressed(KeyCode::KeyD) { // Physical 'D' on AZERTY
                s_in += 1.0;
            }
            if keyboard.pressed(KeyCode::KeyA) { // Physical 'Q' on AZERTY
                s_in -= 1.0;
            }
            s_in
        };
        shuttle.thruster_strafe = strafe_input;

        let vertical_input = if in_autonomous_flight {
            0.0f32
        } else {
            let mut v_in = 0.0f32;
            if keyboard.pressed(KeyCode::Space) {
                v_in += 1.0;
            }
            if keyboard.pressed(KeyCode::KeyC) {
                v_in -= 1.0;
            }
            v_in
        };
        shuttle.thruster_vertical = vertical_input;
        shuttle.rcs_linear = Vec3::new(
            strafe_input,
            vertical_input,
            (-forward_input).max(0.0),
        );

        if !in_autonomous_flight && shuttle.locked_thrust_dir == 0.0 {
            let any_thrust = forward_input != 0.0 || strafe_input != 0.0 || vertical_input != 0.0;
            shuttle.boost_active = shift_pressed && any_thrust;
        }

        // Edge-triggered diagnostic flight logs for manual Boost & Brake transitions
        let cur_manual_boost = !in_autonomous_flight && shuttle.boost_active;
        let cur_manual_brake = !in_autonomous_flight && shuttle.braking_active;
        if cur_manual_boost != shuttle.prev_manual_boost {
            shuttle.prev_manual_boost = cur_manual_boost;
            info!(
                "[FLIGHT] Manual BOOST {} | time={:.4}x | RelSpeed={:.2} km/s | β={:.6} | γ={:.2} | Tgt={} [{}]",
                if cur_manual_boost { "ENGAGED" } else { "RELEASED" },
                config.time_scale,
                nav.relative_speed / 1_000.0,
                rel_state.beta,
                rel_state.gamma,
                nav.target_name,
                crate::navigation::format_nav_distance(nav.distance_m),
            );
        }
        if cur_manual_brake != shuttle.prev_manual_brake {
            shuttle.prev_manual_brake = cur_manual_brake;
            info!(
                "[FLIGHT] Manual BRAKE {} ({}) | time={:.4}x | RelSpeed={:.2} km/s | β={:.6} | γ={:.2} | Tgt={} [{}]",
                if cur_manual_brake { "ENGAGED" } else { "RELEASED" },
                if shuttle.brake_to_universal { "Shift+X Universal" } else { "X Local" },
                config.time_scale,
                nav.relative_speed / 1_000.0,
                rel_state.beta,
                rel_state.gamma,
                nav.target_name,
                crate::navigation::format_nav_distance(nav.distance_m),
            );
        }

        // --- ROTATIONAL / ATTITUDE INPUTS ---
        let is_landed = shuttle.landed_body.is_some();
        let steer_sens_x = shuttle.mouse_sensitivity.x / active_optical_zoom;
        let steer_sens_y = shuttle.mouse_sensitivity.y / active_optical_zoom;
        let (mouse_pitch, mouse_yaw) = if is_free_look {
            (0.0f32, 0.0f32)
        } else if is_landed {
            (0.0f32, -mouse_delta.x * steer_sens_x)
        } else {
            (-mouse_delta.y * steer_sens_y, -mouse_delta.x * steer_sens_x)
        };

        let mut key_pitch = 0.0f32;
        let mut key_yaw = 0.0f32;
        let mut key_roll = 0.0f32;

        if !in_autonomous_flight && !overlay_open {
            if !is_landed {
                if keyboard.pressed(KeyCode::ArrowUp) {
                    key_pitch += SHIP_KEY_PITCH_RATE;
                }
                if keyboard.pressed(KeyCode::ArrowDown) {
                    key_pitch -= SHIP_KEY_PITCH_RATE;
                }
            }
            if keyboard.pressed(KeyCode::ArrowLeft) {
                key_yaw += SHIP_KEY_YAW_RATE;
            }
            if keyboard.pressed(KeyCode::ArrowRight) {
                key_yaw -= SHIP_KEY_YAW_RATE;
            }
            if !is_landed {
                if keyboard.pressed(KeyCode::KeyQ) { // Physical 'A' on AZERTY
                    key_roll += SHIP_KEY_ROLL_RATE;
                }
                if keyboard.pressed(KeyCode::KeyE) { // Physical 'E' on AZERTY
                    key_roll -= SHIP_KEY_ROLL_RATE;
                }
            }
        }

        if is_landed {
            shuttle.angular_velocity.x = 0.0;
            shuttle.angular_velocity.z = 0.0;
            shuttle.mouse_accum.x = 0.0;
        }

        // --- ANGULAR DYNAMICS (100% Frame-Rate Independent) ---
        let rot_dt_measured = step_angular_dynamics(
            &mut shuttle,
            &mut transform,
            &upos,
            &rel_state,
            &nav,
            &target_query,
            in_autonomous_flight,
            ap_steer_dir,
            sync_disp,
            mouse_yaw,
            mouse_pitch,
            key_pitch,
            key_yaw,
            key_roll,
            dt_f32,
            ap_rot_dt_f32,
            dt_real_wall,
            d_tau,
            opt_res.grav_field.as_deref(),
        );

        // --- PROPER ACCELERATION SCALING ---
        let proper_accel = if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
            // Smooth steady physical insertion burn (~1.0-1.5 real seconds regardless of slow-mo
            // or compact-object precision Δτ throttling so inserting into orbit at 0.005x near
            // RX J1856 or at 12 r_s around Gaia BH1 finishes crisply without exponential crawl)
            let eff_scale = (d_tau / dt_frame.max(1e-4)).clamp(1e-6, 10.0);
            let ref_dv = shuttle
                .orbit_target_speed_m_s
                .max(shuttle.orbit_remaining_dv_m_s);
            ((ref_dv * 0.95) / eff_scale).clamp(250.0, 5.0e12)
        } else if in_autonomous_flight && shuttle.boost_active && shuttle.flight_plan.valid {
            shuttle.flight_plan.planned_accel
        } else if in_autonomous_flight && shuttle.autopilot_phase == AutopilotPhase::TerminalApproach {
            // Smooth adaptive terminal glide acceleration scaled with `c / REAL_C` so low-c custom
            // worlds glide smoothly instead of jumping into relativistic gamma on final approach.
            let c_scale = (config.c / crate::relativity::REAL_C).clamp(1e-6, 1.0);
            if shuttle.flight_plan.valid && shuttle.flight_plan.planned_arrival_dist_m <= 150_000.0 {
                (nav.distance_m * 0.08).clamp(500.0 * c_scale, 50_000.0 * c_scale)
            } else {
                (nav.distance_m * 0.08).clamp(2_000.0 * c_scale, 1_500_000.0 * c_scale)
            }
        } else if shuttle.boost_active {
            shuttle.boost_accel_m_s2
        } else {
            // Check closest celestial body altitude and surface gravity for fine landing RCS throttle
            let mut min_surface_alt = f64::MAX;
            let mut closest_surface_g = 0.0_f64;
            for (_, b_upos, b_body, _, _, b_tf_opt, b_ellipsoid_opt, _, compact_opt, _, b_res_opt) in celestial_query.iter() {
                if b_body.physical_radius <= 0.0
                    || matches!(
                        compact_opt.map(|co| co.kind),
                        Some(crate::gr::CompactObjectKind::BlackHole | crate::gr::CompactObjectKind::Wormhole)
                    )
                {
                    continue;
                }
                let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                let rel = -crate::coords::relative_pos_compensated_pair(
                    b_upos.0,
                    b_lo,
                    upos.0,
                    shuttle.position_residual,
                );
                let d = rel.length();
                let effective_r = if let (Some(ellipsoid), Some(b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                    let normal = if d > 0.001 { rel / d } else { DVec3::Y };
                    let local_dir = b_tf.rotation.as_dquat().inverse() * normal;
                    ellipsoid.surface_radius_in_local_dir(local_dir)
                } else {
                    b_body.physical_radius
                };
                let alt = d - effective_r;
                if alt < min_surface_alt {
                    min_surface_alt = alt;
                    closest_surface_g = if effective_r > 1.0 && b_body.mass_kg > 0.0 {
                        crate::relativity::GRAVITATIONAL_CONSTANT * b_body.mass_kg
                            / (effective_r * effective_r)
                    } else {
                        0.0
                    };
                }
            }

            // Within 200 km of a surface, scale smoothly down to fine landing thrust:
            // stays 30 m/s^2 on low-g planets/moons (Terra, Luna, Mars, Haumea), and scales up
            // above 2.2x local surface gravity on massive stars (Star S4714, Star S2, Sol) so
            // standard Space/Z liftoff always overcomes surface gravity cleanly.
            if min_surface_alt < 200_000.0 {
                let surface_floor = (closest_surface_g * 2.2).clamp(30.0, 1_800.0);
                let t = (min_surface_alt.max(0.0) / 200_000.0).clamp(0.0, 1.0);
                surface_floor + (2_000.0 - surface_floor) * t
            } else {
                2_000.0
            }
        };

        let local_forward = transform.forward().as_dvec3();
        let local_right = transform.right().as_dvec3();
        let local_up = transform.up().as_dvec3();

        // During autonomous Hyperdrive/Lorentz burns, once the ship's nose is aligned within ~1.8°
        // of the exact `f64` guidance vector, apply thrust along that exact `f64` direction so
        // 32-bit `Transform::rotation` quantization (~6e-8 rad) never causes 0.4+ AU misses over 1.5 kly.
        let effective_forward = if matches!(
            shuttle.autopilot_mode,
            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz
        ) {
            if let Some(steer_d) = ap_steer_dir {
                if local_forward.dot(steer_d) > 0.9995 {
                    steer_d
                } else {
                    local_forward
                }
            } else {
                local_forward
            }
        } else if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
            if let Some(steer_d) = ap_steer_dir {
                if local_forward.dot(steer_d) > 0.984 {
                    steer_d
                } else {
                    local_forward
                }
            } else {
                local_forward
            }
        } else {
            local_forward
        };

        let mut thrust_dir = DVec3::ZERO;
        thrust_dir += effective_forward * (forward_input as f64);
        thrust_dir += local_right * (strafe_input as f64);
        thrust_dir += local_up * (vertical_input as f64);

        // Check active user thrust input (forward/reverse, vertical, strafe)
        let was_landed = shuttle.landed_body.is_some();
        let user_active_thrust = forward_input.abs() > 0.01 || strafe_input.abs() > 0.01 || vertical_input > 0.01;
        if user_active_thrust {
            shuttle.landed_body = None;
        }

        // When resting near or on a celestial body:
        // - Space (vertical thruster) directly pushes upward along surface normal.
        // - W (forward thruster) when launching from the surface adds a gentle VTOL takeoff lift
        //   along the surface normal so either Space or W lifts off cleanly without requiring Shift.
        if vertical_input > 0.0 || (forward_input > 0.0 && was_landed) || forward_input > 0.0 {
            for (_, b_upos, b_body, _, _, b_tf_opt, b_ellipsoid_opt, _, compact_opt, _, b_res_opt) in celestial_query.iter() {
                if b_body.physical_radius <= 0.0
                    || matches!(
                        compact_opt.map(|co| co.kind),
                        Some(crate::gr::CompactObjectKind::BlackHole | crate::gr::CompactObjectKind::Wormhole)
                    )
                {
                    continue;
                }
                let b_lo = b_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                let rel = -crate::coords::relative_pos_compensated_pair(
                    b_upos.0,
                    b_lo,
                    upos.0,
                    shuttle.position_residual,
                );
                let d = rel.length();
                let effective_r = if let (Some(ellipsoid), Some(b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                    let normal = if d > 0.001 { rel / d } else { DVec3::Y };
                    let local_dir = b_tf.rotation.as_dquat().inverse() * normal;
                    ellipsoid.surface_radius_in_local_dir(local_dir)
                } else {
                    b_body.physical_radius
                };
                if vertical_input > 0.0 && d <= effective_r + 50.0 {
                    let normal = if d > 0.001 { rel / d } else { DVec3::Y };
                    thrust_dir += normal * (vertical_input as f64 * 2.0);
                    break;
                } else if forward_input > 0.0 && (was_landed || d <= effective_r + 5.0) {
                    let normal = if d > 0.001 { rel / d } else { DVec3::Y };
                    thrust_dir += normal * (forward_input as f64 * 0.75);
                    break;
                }
            }
        }

        // Uses synchronized `d_tau` from `SimulationStepState` (computed at top of shuttle_input_system)
        if thrust_dir.length_squared() > 0.0 {
            thrust_dir = thrust_dir.normalize();
            let mut delta_rapidity = (proper_accel / config.c) * d_tau;

            // In Lorentz deceleration: if thrusters oppose velocity, clamp delta_rapidity
            // to exact target-relative rapidity so deceleration can NEVER overshoot into reverse velocity.
            let is_retro_burn = shuttle.autopilot_mode == AutopilotMode::Lorentz
                && shuttle.autopilot_phase == AutopilotPhase::Decelerating;
            let is_hyperdrive_accel = shuttle.autopilot_mode == AutopilotMode::Hyperdrive
                && shuttle.autopilot_phase == AutopilotPhase::Accelerating
                && shuttle.flight_plan.valid
                && shuttle.flight_plan.planned_peak_rapidity > 1e-4;
            if is_retro_burn || is_hyperdrive_accel {
                let target_vel_clamp = nav
                    .target_entity
                    .and_then(|te| target_query.get(te).ok())
                    .and_then(|(_, _, bv_opt, _)| bv_opt.map(|bv| bv.0))
                    .unwrap_or(DVec3::ZERO);
                let exact_rel_rap = crate::relativity::exact_relative_rapidity(
                    rel_state.rapidity,
                    rel_state.velocity,
                    rel_state.beta,
                    rel_state.gamma,
                    target_vel_clamp,
                    config.c,
                )
                .length();
                if is_retro_burn {
                    if exact_rel_rap > 0.0 {
                        delta_rapidity = delta_rapidity.min(exact_rel_rap);
                    }
                } else {
                    // In Hyperdrive acceleration: clamp the final thrust step so rapidity lands cleanly
                    // on `planned_peak_rapidity` (`Peak γ`) instead of overshooting before entering `Cruising`.
                    let remaining_rap = (shuttle.flight_plan.planned_peak_rapidity - exact_rel_rap).max(0.0);
                    delta_rapidity = delta_rapidity.min(remaining_rap);
                }
            }

            if let Some(max_orbit_drap) = orbit_burn_delta_rap_mag {
                delta_rapidity = delta_rapidity.min(max_orbit_drap);
            }

            let gp_manual_active = shuttle.gp_active_body.is_some()
                && !matches!(
                    shuttle.autopilot_mode,
                    AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
                );
            if gp_manual_active {
                // Exact GR proper rocket thrust in the local Gullstrand–Painlevé inertial raindrop frame.
                shuttle.gp_local_rapidity += thrust_dir * delta_rapidity;
            } else {
                rel_state.rapidity += thrust_dir * delta_rapidity;
            }
            shuttle.current_proper_accel = proper_accel;
        } else {
            shuttle.current_proper_accel = 0.0;
        }

        // Active Emergency Retro-Brake (holding X), PreBraking, or Hyperdrive Warp Drop:
        // Decelerates relative to local reference frame (target body if locked, closest body if within 10x radius, or deep space).
        // When inside a Gullstrand–Painlevé strong-field river zone (`gp_active_body.is_some()`),
        // linear braking is handled physically inside `step_gravity_and_position_integration` so
        // dampers can hover outside `r > r_s` but CANNOT magically stop superluminal infall inside `r < r_s`.
        let gp_handles_brake = shuttle.gp_active_body.is_some()
            && !matches!(
                shuttle.autopilot_mode,
                AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
            );
        if shuttle.braking_active {
            let decay_k = 4.0; // Emergency dampers (identical across physical 'X', PreBraking, and Hyperdrive)
            let brake_factor = (-decay_k * d_tau).exp();
            let ang_before_brake = shuttle.angular_velocity;
            if ang_before_brake.length() > 0.03 {
                let brake_rot_strength = (ang_before_brake.length() / 0.6).clamp(0.25, 1.0);
                shuttle.rcs_torque = (shuttle.rcs_torque
                    - ang_before_brake.normalize() * brake_rot_strength)
                    .clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
            }
            shuttle.angular_velocity *= brake_factor as f32;

            if gp_handles_brake {
                if !shuttle.gp_singularity_warning && shuttle.gp_coord_velocity.length() > 0.5 {
                    let brake_dir_world = -shuttle.gp_coord_velocity.normalize().as_vec3();
                    let local_brake = transform.rotation.inverse() * brake_dir_world;
                    let strength = (shuttle.gp_coord_velocity.length() as f32 / 15.0).clamp(0.25, 1.0);
                    shuttle.rcs_linear = (shuttle.rcs_linear + local_brake * strength)
                        .clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
                }
            } else {
                let is_close_station_prebrake = shuttle.autopilot_phase == AutopilotPhase::PreBraking
                    && nav.distance_m < 0.25 * config.c
                    && nav.target_entity.map_or(false, |te| {
                        target_query
                            .get(te)
                            .ok()
                            .and_then(|(_, b, _, _)| b)
                            .map_or(false, |b| b.physical_radius < 1_000.0)
                    });
                let ref_vel = if shuttle.brake_to_universal {
                    // Shift + X: Brake relative to the Sun (Universal Rest Frame)
                    DVec3::ZERO
                } else if shuttle.autopilot_phase == AutopilotPhase::EmergencyBraking
                    || shuttle.autopilot_phase == AutopilotPhase::TerminalApproach
                    || shuttle.autopilot_phase == AutopilotPhase::Decelerating
                    || is_close_station_prebrake
                {
                    // Destination arrival braking: decelerate relative to the locked target
                    if let Some(target_ent) = nav.target_entity {
                        if let Ok((_, _, bv_opt, _)) = target_query.get(target_ent) {
                            bv_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO)
                        } else {
                            DVec3::ZERO
                        }
                    } else {
                        DVec3::ZERO
                    }
                } else {
                    // Manual holding 'X' and PreBraking: brake relative to the dominant nearby celestial body
                    // (co-rotating with surface below 0.5 R only during manual 'X', never during PreBraking).
                    let local_ref = resolve_local_reference_velocity(
                        &upos,
                        &shuttle,
                        nav.target_entity,
                        &celestial_query,
                        shuttle.autopilot_phase != AutopilotPhase::PreBraking,
                    );
                    if shuttle.autopilot_phase == AutopilotPhase::PreBraking {
                        let tgt_v = nav
                            .target_entity
                            .and_then(|te| target_query.get(te).ok())
                            .and_then(|(_, _, bv_opt, _)| bv_opt.map(|bv| bv.0))
                            .unwrap_or(DVec3::ZERO);
                        let distant_fast_local = (local_ref - tgt_v).length() > 1_000_000.0
                            && nav.closest_altitude_m.map_or(false, |alt| {
                                alt > (nav.closest_body_radius_m * 100.0).max(5.0e10)
                            });
                        if distant_fast_local {
                            tgt_v
                        } else {
                            local_ref
                        }
                    } else {
                        local_ref
                    }
                };

                let v_rel = rel_state.velocity - ref_vel;
                let v_rel_mag = v_rel.length();
                if v_rel_mag > 0.5 {
                    let brake_dir_world = -(v_rel / v_rel_mag).as_vec3();
                    let local_brake = transform.rotation.inverse() * brake_dir_world;
                    let strength = (v_rel_mag as f32 / 15.0).clamp(0.25, 1.0);
                    shuttle.rcs_linear = (shuttle.rcs_linear + local_brake * strength)
                        .clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
                }
                let mut new_v_rel = v_rel * brake_factor;
                // Add a minimum linear braking floor during PreBraking so strong background gravity
                // (e.g. near Sagittarius A* at 20-150 m/s^2) cannot pin exponential decay above 5 m/s.
                if shuttle.autopilot_phase == AutopilotPhase::PreBraking {
                    let rem = new_v_rel.length();
                    let linear_cut = 500.0 * d_tau;
                    if rem <= linear_cut {
                        new_v_rel = DVec3::ZERO;
                    } else if rem > 1e-6 {
                        new_v_rel *= (rem - linear_cut) / rem;
                    }
                }
                let new_v_shuttle = ref_vel + new_v_rel;
                rel_state.rapidity = crate::relativity::rapidity_from_velocity(new_v_shuttle, config.c);
            }
        }

        // Dual Spacetime Integration: dt = γ * dτ (synchronized with shuttle_time_system)
        let dt_coordinate = dt_coord_sync;
        let orbit_t_end = rel_state.coordinate_time
            + opt_res
                .epoch
                .as_ref()
                .map(|e| e.orbit_epoch_offset_secs)
                .unwrap_or(0.0);

        // --- RELATIVISTIC GRAVITY (GULLSTRAND–PAINLEVÉ / KERR–SCHILD & WEAK-FIELD) + POSITION INTEGRATION ---
        step_gravity_and_position_integration(
            &mut shuttle,
            &mut rel_state,
            &mut upos,
            &mut transform,
            &config,
            &nav,
            &target_query,
            &celestial_query,
            user_active_thrust,
            d_tau,
            dt_coordinate,
            orbit_t_end,
            dt_real_wall,
        );

        // --- POST-INTEGRATION ORBITAL LOCK & ANGULAR SPEED TELEMETRY ---
        finalize_attitude_and_angular_telemetry(
            &mut shuttle,
            &mut transform,
            &upos,
            &rel_state,
            &nav,
            &target_query,
            rot_dt_measured,
            dt_real_wall,
        );

        // --- TERRAIN COLLISION RESOLUTION & SURFACE CONTACT ---
        resolve_surface_collisions(
            &mut shuttle,
            &mut rel_state,
            &mut upos,
            &mut transform,
            &config,
            &celestial_query,
            forward_input,
            strafe_input,
            vertical_input,
        );

        // Keep shared `RelativisticKinematics` component synchronized on the player Shuttle
        if let Some(ref mut kin) = kin_opt {
            let grav_td = opt_res
                .grav_field
                .as_ref()
                .map(|gf| gf.total_time_dilation)
                .unwrap_or(1.0);
            kin.sync_from_shuttle(&rel_state, grav_td, shuttle.current_grav_accel);
        }

        transform.translation = Vec3::ZERO;
    }
}

const LOW_TIER_MAX_DETACHED_CLOUDS: usize = 12;
const MAX_DETACHED_CLOUD_DIST_M: f32 = 620.0;
const PLUME_DESPAWN_FADE: f32 = 1.0e-5;

/// C²-smooth terminal taper on top of exponential radiative cooling so detached/blowdown plumes
/// dim smoothly all the way down to strictly sub-8-bit black (`< 1e-5`, `0/255` in sRGB even at
/// full HDR boost) before despawning, preventing any sudden visibility pop in slow-motion.
#[inline]
fn smooth_plume_fade(raw_fade: f32) -> f32 {
    const FLOOR: f32 = 0.005;
    const KNEE: f32 = 0.16;
    if raw_fade <= FLOOR {
        return 0.0;
    }
    let u = ((raw_fade - FLOOR) / (KNEE - FLOOR)).clamp(0.0, 1.0);
    let s = u * u * (3.0 - 2.0 * u);
    raw_fade * s * s
}

#[derive(Clone, Copy, Default)]
struct DetachedPlumeCloud {
    back_m: f32,
    front_m: f32,
    orig_len_m: f32,
    peak_thr: f32,
    peak_str: f32,
    fade: f32,
    vel_z: f32,
    age: f32,
    cool_rate: f32,
}

#[derive(Default)]
pub struct EnginePlumeAnimState {
    active_throttle: f32,
    was_thrusting: bool,
    slat_heat: f32,
    detached: Vec<DetachedPlumeCloud>,
    smoothed_bend: Vec2,
    anim_time: f32,
    flow_phase: f32,
    shock_phase: f32,
    prev_proper_time: f64,
    had_ghosts_last_frame: bool,
}

pub fn update_engine_plumes(
    time: Res<Time>,
    shuttle_query: Query<(
        &Shuttle,
        &RelativisticState,
        Option<&UniversalPosition>,
        Option<&Transform>,
    )>,
    bodies_query: Query<
        (
            Entity,
            &UniversalPosition,
            &crate::celestial::CelestialBody,
            Option<&crate::celestial::EllipsoidRadii>,
            Option<&Transform>,
        ),
        (
            Without<Shuttle>,
            Without<EnginePlume>,
            Without<EngineBayLight>,
            Without<crate::celestial::PrimaryStar>,
            Without<crate::raytrace::GravitatingCompactObject>,
        ),
    >,
    pause: Res<SimulationPause>,
    config: Option<Res<RelativisticConfig>>,
    visor: Option<Res<crate::celestial::CanopyVisorState>>,
    tex_quality: Option<Res<crate::celestial::TextureQualityConfig>>,
    mut plume_query: Query<
        (&EnginePlume, &mut Transform, &MeshMaterial3d<MainEnginePlumeMaterial>),
        Without<Shuttle>,
    >,
    slat_query: Query<&MeshMaterial3d<StandardMaterial>, With<EngineSlat>>,
    mut light_query: Query<
        (&EngineBayLight, &mut PointLight, Option<&mut Transform>),
        (Without<EnginePlume>, Without<Shuttle>),
    >,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    mut plume_materials: ResMut<Assets<MainEnginePlumeMaterial>>,
    mut storage_buffers: Option<ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>>,
    mut engine_light_state: Option<ResMut<MainEngineLightState>>,
    mut anim: Local<EnginePlumeAnimState>,
) {
    let Ok((shuttle, rel_state, shuttle_upos_opt, shuttle_tf_opt)) = shuttle_query.get_single() else {
        return;
    };

    // Cleanly reset active & detached plumes on ship respawn (`[Shift+R]` resets `proper_time` to 0)
    if rel_state.proper_time + 1e-4 < anim.prev_proper_time {
        anim.detached.clear();
        anim.active_throttle = 0.0;
        anim.was_thrusting = false;
        anim.slat_heat = 0.0;
        anim.smoothed_bend = Vec2::ZERO;
    }
    anim.prev_proper_time = rel_state.proper_time;

    let is_low_tier_gpu = tex_quality
        .as_deref()
        .map(|tq| {
            !tq.is_discrete_gpu
                || tq.detected_vram_gb.map(|v| v < 4.0).unwrap_or(false)
                || tq.max_texture_dimension <= 2048
        })
        .unwrap_or(false);

    let visor_dim = visor
        .as_deref()
        .map(|v| v.mode.transmittance().clamp(0.15, 1.0))
        .unwrap_or(1.0);

    // Fire the main engines not only on manual/autopilot forward thrust, but also whenever [X]
    // retro-brake (or autopilot braking) is cancelling backward velocity (`rcs_linear.z < 0`).
    let brake_fwd_thr = if shuttle.braking_active && shuttle.rcs_linear.z < -0.05 {
        (-shuttle.rcs_linear.z).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let is_boosting = (shuttle.thruster_forward > 0.0 && shuttle.boost_active)
        || (brake_fwd_thr > 0.65 && shuttle.current_proper_accel > 250.0);
    let target_throttle = if is_boosting {
        1.8
    } else if shuttle.thruster_forward > 0.0 {
        shuttle.thruster_forward.clamp(0.1, 1.0)
    } else if brake_fwd_thr > 0.0 {
        brake_fwd_thr.clamp(0.15, 1.0)
    } else {
        0.0
    };

    // Smoothly interpolate plume length, volumetric brightness, slat emissive, and light reach
    let eval_thr_curve = |v: f32| -> (f32, f32, f32, f32, f32, f32) {
        if v <= 1.0 {
            let u = v.clamp(0.0, 1.0);
            let s = u * u * (3.0 - 2.0 * u);
            (
                MAIN_PLUME_LEN_IDLE + (MAIN_PLUME_LEN_THRUST - MAIN_PLUME_LEN_IDLE) * s,
                MAIN_PLUME_STRENGTH_IDLE + (MAIN_PLUME_STRENGTH_THRUST - MAIN_PLUME_STRENGTH_IDLE) * s,
                ENGINE_SLAT_LUM_IDLE + (ENGINE_SLAT_LUM_THRUST - ENGINE_SLAT_LUM_IDLE) * s,
                0.08 + 0.92 * s,
                82.2 + (89.5 - 82.2) * s,
                220.0 + (650.0 - 220.0) * s,
            )
        } else {
            let u = ((v - 1.0) / 0.8).clamp(0.0, 1.0);
            let s = u * u * (3.0 - 2.0 * u);
            (
                MAIN_PLUME_LEN_THRUST + (MAIN_PLUME_LEN_BOOST - MAIN_PLUME_LEN_THRUST) * s,
                MAIN_PLUME_STRENGTH_THRUST + (MAIN_PLUME_STRENGTH_BOOST - MAIN_PLUME_STRENGTH_THRUST) * s,
                ENGINE_SLAT_LUM_THRUST + (ENGINE_SLAT_LUM_BOOST - ENGINE_SLAT_LUM_THRUST) * s,
                1.0 + 1.50 * s,
                89.5 + (97.5 - 89.5) * s,
                650.0 + (1_100.0 - 650.0) * s,
            )
        }
    };

    // Detect nearest solid planetary/lunar surface within 450 m BEFORE advancing cooling clouds
    // so ground-impact transit delay ("raindrops still falling to the ground after cutoff") can
    // keep the splash alive until the final exhaust finishes traveling to the surface.
    let mut nearest_ground: Option<(Vec3, f32)> = None; // (n_local, visual_alt_m)
    if let (Some(shuttle_upos), Some(shuttle_tf)) = (shuttle_upos_opt, shuttle_tf_opt) {
        let inv_ship_rot = shuttle_tf.rotation.inverse();
        let mut best_alt = 450.0_f64;
        for (body_ent, body_upos, body, ellipsoid_opt, body_tf_opt) in bodies_query.iter() {
            if body.physical_radius < 500.0 {
                continue;
            }
            let rel = shuttle_upos.0 - body_upos.0;
            let dist = rel.length();
            if dist < 1.0 {
                continue;
            }
            let to_shuttle = rel / dist;
            let (eff_r, world_n) = if let (Some(ell), Some(btf)) = (ellipsoid_opt, body_tf_opt) {
                let b_drot = btf.rotation.as_dquat();
                let local_dir = b_drot.inverse() * to_shuttle;
                let r_dir = ell.surface_radius_in_local_dir(local_dir);
                let n_dir = (b_drot * ell.surface_normal_in_local_dir(local_dir)).normalize();
                (r_dir, n_dir)
            } else {
                (body.physical_radius, to_shuttle)
            };
            let is_landed_here = shuttle.landed_body == Some(body_ent);
            let alt = if is_landed_here {
                0.0
            } else {
                (dist - eff_r).max(0.0)
            };
            if alt < best_alt {
                best_alt = alt;
                let t = (1.0 - alt / 50_000.0).clamp(0.0, 1.0);
                let smooth_blend = t * t * (3.0 - 2.0 * t);
                let visual_alt = (alt + SHUTTLE_BELLY_CLEARANCE * smooth_blend) as f32;
                let n_local = (inv_ship_rot * world_n.as_vec3()).normalize_or_zero();
                if n_local.length_squared() > 0.5 {
                    nearest_ground = Some((n_local, visual_alt));
                }
            }
        }
    }
    let max_ground_transit_delay = if let Some((n_local, visual_alt)) = nearest_ground {
        if n_local.z < -0.05 {
            let approx_h = (Vec3::new(0.0, -3.125, 80.08).dot(n_local) + visual_alt).max(0.0);
            let approx_zhit = approx_h / (-n_local.z).max(0.05);
            if approx_zhit < MAIN_PLUME_LEN_BOOST + 15.0 {
                (approx_zhit / 420.0).clamp(0.0, 0.24)
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };

    if !pause.0 {
        let dt_wall = time.delta_secs().min(0.05);
        let time_scale = config.as_deref().map(|c| c.time_scale as f32).unwrap_or(1.0);
        // Simulation-time aware spool, detachment, and fluid-advection clock: slows faithfully in
        // slow-motion down to 0.0000001x and caps gently at fast-forward.
        let dt_sim_ramp = dt_wall * time_scale.clamp(0.0, 4.0);
        let anim_scale = if time_scale < 1.0 {
            time_scale.max(0.0)
        } else {
            1.0 + (time_scale - 1.0).ln_1p() * 0.45
        };
        anim.anim_time = (anim.anim_time + dt_wall * anim_scale) % 10_000.0;

        // Equivalence Principle: gravity accelerates the ship and its exhaust gas identically in
        // free-fall, so ONLY genuine forward *proper* thrust acceleration (not gravitational infall
        // toward a planet or black hole, and not while held stationary by [X] retro-brake or landed)
        // causes the ship to pull away from an already-ejected cooling flame cloud.
        let real_fwd_accel = if shuttle.landed_body.is_none()
            && !shuttle.braking_active
            && shuttle.thruster_forward > 0.0
            && shuttle.current_proper_accel > 0.5
        {
            (shuttle.current_proper_accel * (shuttle.thruster_forward.clamp(0.0, 1.0) as f64))
                as f32
        } else {
            0.0
        };

        // Exact 1:1 physical acceleration up to 120 m/s^2, smoothly log-compressed for relativistic
        // boosts (25 Mm/s^2 -> ~5,500 m/s^2 visual inertial drift).
        let ship_aft_accel = if real_fwd_accel <= 120.0 {
            real_fwd_accel
        } else {
            (120.0 + 440.0 * ((real_fwd_accel - 120.0) / 120.0).ln_1p()).min(5_500.0)
        };
        anim.detached.retain_mut(|cloud| {
            cloud.vel_z = (cloud.vel_z + ship_aft_accel * dt_sim_ramp).min(4_500.0);
            let dz = cloud.vel_z * dt_sim_ramp;
            cloud.back_m += dz;
            // Gentle passive vacuum dispersion forward (+18 m/s) plus any real inertial boost drift
            cloud.front_m =
                (cloud.front_m + (dz + 18.0 * dt_sim_ramp) * 1.04).min(MAX_DETACHED_CLOUD_DIST_M);
            cloud.age += dt_sim_ramp;
            let dist_u = ((cloud.back_m - (MAX_DETACHED_CLOUD_DIST_M - 160.0)) / 160.0)
                .clamp(0.0, 1.0);
            let dist_fade = 1.0 - dist_u * dist_u * (3.0 - 2.0 * dist_u);
            cloud.fade = smooth_plume_fade((-cloud.age * cloud.cool_rate).exp() * dist_fade);
            let delayed_ground_fade = smooth_plume_fade(
                (-(cloud.age - max_ground_transit_delay).max(0.0) * cloud.cool_rate).exp(),
            );
            let alive_fade = cloud.fade.max(if max_ground_transit_delay > 0.001 {
                delayed_ground_fade
            } else {
                0.0
            });
            alive_fade > PLUME_DESPAWN_FADE
                && cloud.back_m < cloud.front_m - 1.5
                && cloud.back_m < MAX_DETACHED_CLOUD_DIST_M - 1.0
        });

        if target_throttle > 0.001 {
            // Active ignition/thrust: always spool up cleanly outward from the nozzle lip
            let ramp_rate = if target_throttle > anim.active_throttle { 8.5 } else { 6.5 };
            let alpha = 1.0 - (-ramp_rate * dt_sim_ramp).exp();
            anim.active_throttle += (target_throttle - anim.active_throttle) * alpha;
            anim.was_thrusting = true;
        } else {
            // Fresh engine cutoff: hand off the active flame into a rapid (~0.15 s) cooling &
            // vacuum-expanding blowdown state starting attached (`back_m = 0`, `vel_z = 0`).
            if anim.was_thrusting && anim.active_throttle > 0.025 {
                let (cur_len, cur_str, _, _, _, _) = eval_thr_curve(anim.active_throttle);
                let thr_frac = (anim.active_throttle / 1.8).clamp(0.0, 1.0);
                let new_cloud = DetachedPlumeCloud {
                    back_m: 0.0,
                    front_m: cur_len,
                    orig_len_m: cur_len,
                    peak_thr: anim.active_throttle,
                    peak_str: cur_str,
                    fade: 1.0,
                    vel_z: 0.0,
                    age: 0.0,
                    cool_rate: 17.5 - 2.5 * thr_frac,
                };
                if is_low_tier_gpu && anim.detached.len() >= LOW_TIER_MAX_DETACHED_CLOUDS {
                    if let Some((idx, _)) = anim
                        .detached
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.fade.total_cmp(&b.1.fade))
                    {
                        anim.detached[idx] = new_cloud;
                    }
                } else {
                    anim.detached.push(new_cloud);
                }
            }
            anim.active_throttle = 0.0;
            anim.was_thrusting = false;
        }

        // Smooth thermal glow decay on the recessed nozzle slats
        let heat_rate = if anim.active_throttle > anim.slat_heat { 12.0 } else { 6.0 };
        let heat_alpha = 1.0 - (-heat_rate * dt_sim_ramp).exp();
        anim.slat_heat += (anim.active_throttle - anim.slat_heat) * heat_alpha;

        // Monotonically integrate 3D fluid advection and Mach shock phases using current flow speed
        // (never `anim_time * flow_speed(thr)` which would create a huge `anim_time * d(flow)/dt`
        // hyperspeed blur during slow-motion spool-up and a sudden slowdown on release).
        let mut eff_flow_thr = anim.active_throttle;
        for c in &anim.detached {
            eff_flow_thr = eff_flow_thr.max(c.peak_thr * c.fade);
        }
        let flow_speed = 8.0 + (30.0 - 8.0) * (eff_flow_thr / 1.8).clamp(0.0, 1.0);
        anim.flow_phase = (anim.flow_phase + dt_wall * anim_scale * flow_speed) % 10_000.0;
        anim.shock_phase = (anim.shock_phase + dt_wall * anim_scale * 11.0) % std::f32::consts::TAU;

        // Inertial exhaust lag behind the swinging aft nozzles at +Z:
        // `-(omega x +Z) = (-omega.y, +omega.x, 0)`, plus linear acceleration lag `-rcs_linear`.
        // Yaw left (omega.y > 0) swings the tail right (+X), so the exhaust lags left (-X);
        // pitch down (omega.x < 0) swings the tail up (+Y), so the exhaust lags down (-Y).
        let omega = shuttle.angular_velocity;
        let target_bend = Vec2::new(
            (-omega.y * 8.5 - shuttle.rcs_linear.x * 2.5).clamp(-6.0, 6.0),
            (omega.x * 8.5 - shuttle.rcs_linear.y * 2.5).clamp(-4.5, 4.5),
        );
        let bend_alpha = 1.0 - (-7.5 * dt_sim_ramp).exp();
        anim.smoothed_bend = anim.smoothed_bend.lerp(target_bend, bend_alpha);
    }

    let active_thr = anim.active_throttle;
    let mut eff_light_thr = active_thr;
    let (active_len, active_strength, _, _, _, _) = eval_thr_curve(active_thr);
    let mut light_flame_len = active_len;
    for c in &anim.detached {
        // Detached fireballs within 260 m continue illuminating nearby terrain & ground impact pools
        let prox = (1.0 - (c.back_m.max(0.0) / 260.0)).clamp(0.0, 1.0);
        let delayed_ground_fade = if max_ground_transit_delay > 0.001 {
            smooth_plume_fade(
                (-(c.age - max_ground_transit_delay).max(0.0) * c.cool_rate).exp(),
            )
        } else {
            0.0
        };
        let eff_fade = c.fade.max(delayed_ground_fade);
        let contrib_thr = c.peak_thr * eff_fade * prox;
        eff_light_thr = eff_light_thr.max(contrib_thr);
        if prox > 0.05 && eff_fade > 0.02 {
            light_flame_len = light_flame_len.max(c.front_m.min(260.0));
        }
    }

    // Continuous C1-smooth relativistic spectral progression ending at exact hottest blackbody color
    let base_col = main_engine_spectral_color(rel_state.beta);
    let r = base_col.x;
    let g = base_col.y;
    let b = base_col.z;
    // White-hot incandescent core shifts gently toward pure hot plasma with throttle
    let core_col = base_col.lerp(Vec3::ONE, (0.62 + 0.18 * (eff_light_thr / 1.8)).clamp(0.0, 0.85));

    let (_, _, slat_intensity, _, _, _) = eval_thr_curve(anim.slat_heat);
    let (_, _, _, light_mult, flame_z_m, world_range_m) = eval_thr_curve(eff_light_thr);

    let t_flicker = anim.anim_time;
    let smoothed_bend = anim.smoothed_bend;
    let flicker = 1.0 + (0.045 * (t_flicker * 31.0).sin() * (t_flicker * 19.3).cos()) * (0.3 + 0.7 * (eff_light_thr / 1.8));

    // Build GPU storage records for every live cooling blowdown plume
    let mut gpu_ghosts: Vec<GpuDetachedPlume> = Vec::with_capacity(anim.detached.len().max(1));
    let mut box_len = active_len;
    let mut max_expand_scale = 1.0_f32;
    for c in &anim.detached {
        if c.fade > PLUME_DESPAWN_FADE {
            // Ramp detachment transition smoothly over the first 10 m once real acceleration pulls
            // the ship ahead of the cooling cloud.
            let du_raw = (c.back_m / 10.0).clamp(0.0, 1.0);
            let detach_u = du_raw * du_raw * (3.0 - 2.0 * du_raw);
            let cool_shift = (1.0 - (-c.age * 13.0).exp()).clamp(0.0, 1.0);
            let expand_scale = 1.0 + 0.72 * (1.0 - (-c.age * 11.0).exp());
            max_expand_scale = max_expand_scale.max(expand_scale);
            gpu_ghosts.push(GpuDetachedPlume {
                geom_and_power: Vec4::new(
                    c.back_m,
                    c.front_m,
                    c.peak_thr,
                    c.peak_str * c.fade * flicker,
                ),
                style: Vec4::new(detach_u, cool_shift, expand_scale, c.orig_len_m),
            });
            box_len = box_len.max(c.front_m);
        } else if max_ground_transit_delay > 0.001 {
            // Keep box reaching the ground while the delayed raindrop splash finishes fading out
            box_len = box_len.max(c.front_m.min(MAIN_PLUME_LEN_BOOST));
        }
    }
    let ghost_count = gpu_ghosts.len();
    let plume_len = box_len;

    // Upload detached clouds once to the shared GPU storage buffer (only when live or clearing to 0)
    let need_buf_upload = ghost_count > 0 || anim.had_ghosts_last_frame;
    anim.had_ghosts_last_frame = ghost_count > 0;
    if need_buf_upload {
        if let Some(ref mut buffers) = storage_buffers {
            if let Some((_, _, first_handle)) = plume_query.iter().next() {
                if let Some(mat) = plume_materials.get(first_handle) {
                    if let Some(buf) = buffers.get_mut(&mat.ghosts) {
                        if gpu_ghosts.is_empty() {
                            *buf = bevy::render::storage::ShaderStorageBuffer::from(vec![
                                GpuDetachedPlume::default(),
                            ]);
                        } else {
                            *buf = bevy::render::storage::ShaderStorageBuffer::from(gpu_ghosts);
                        }
                    }
                }
            }
        }
    }

    // Update both volumetric 3D main engine plume boxes & per-engine shader uniforms
    for (plume, mut transform, material_handle) in plume_query.iter_mut() {
        // Widen the volume while a cooling blowdown plume expands into vacuum or bends under rotation
        let mut box_w = MAIN_PLUME_BOX_WIDTH * (1.0 + 0.65 * (max_expand_scale - 1.0))
            + smoothed_bend.x.abs() * 2.2;
        let mut box_h = MAIN_PLUME_BOX_HEIGHT * (1.0 + 0.75 * (max_expand_scale - 1.0))
            + smoothed_bend.y.abs() * 2.2;
        let mut ground_plane = Vec4::new(0.0, 0.0, 0.0, 1.0e6);
        let mut wash_radius_m = 0.0_f32;
        let mut wash_eff_str = 0.0_f32;
        let mut wash_h_scale = 0.0_f32;

        if let Some((n_local, visual_alt)) = nearest_ground {
            let engine_origin = Vec3::new(plume.center_x, plume.center_y, plume.nozzle_z);
            let h_nozzle = engine_origin.dot(n_local) + visual_alt;
            ground_plane = Vec4::new(n_local.x, n_local.y, n_local.z, h_nozzle);

            // Compute physical radial wall-jet splash radius & brightness per engine with exact
            // exhaust transit delay (`t_transit = z_hit / 420 m/s`): after cutoff, the splash keeps
            // its size and brightness until the final plasma finishes traveling down to the ground,
            // then shrinks and cools smoothly to zero.
            if n_local.z < -0.05 && h_nozzle > -2.0 {
                let z_hit = h_nozzle.max(0.0) / (-n_local.z).max(0.05);
                if z_hit < active_len {
                    let impact_frac = (1.0 - z_hit / active_len.max(1.0)).clamp(0.0, 1.0);
                    let imp_soft = (impact_frac / 0.28).clamp(0.0, 1.0);
                    let imp_smooth = imp_soft * imp_soft * (3.0 - 2.0 * imp_soft);
                    let imp_b = ((impact_frac - 0.04) / (0.58 - 0.04)).clamp(0.0, 1.0);
                    let imp_u = imp_b * imp_b * (3.0 - 2.0 * imp_b);
                    let thr_factor = (active_thr / 1.0).clamp(0.0, 1.45);
                    if thr_factor > 0.02 && impact_frac > 0.005 {
                        wash_radius_m =
                            ((8.0 + 20.0 * impact_frac * thr_factor) * imp_smooth).min(30.0);
                        wash_eff_str += (active_strength * flicker) * (imp_u * imp_u);
                        wash_h_scale = wash_h_scale.max(imp_u);
                    } else if h_nozzle < 6.5 && impact_frac > 0.02 {
                        wash_radius_m = 5.5 * impact_frac * imp_smooth;
                        wash_eff_str += (active_strength * flicker) * (imp_u * imp_u);
                        wash_h_scale = wash_h_scale.max(imp_u);
                    }
                }
                let t_transit = (z_hit / 420.0).clamp(0.0, 0.24);
                for c in &anim.detached {
                    if c.back_m < z_hit + 4.0 && c.front_m > z_hit {
                        let ground_age = (c.age - t_transit).max(0.0);
                        let ground_fade = smooth_plume_fade((-ground_age * c.cool_rate).exp());
                        if ground_fade > PLUME_DESPAWN_FADE {
                            let c_imp_frac = (1.0 - z_hit / c.front_m.max(1.0)).clamp(0.0, 1.0);
                            let c_soft = (c_imp_frac / 0.28).clamp(0.0, 1.0);
                            let c_smooth = c_soft * c_soft * (3.0 - 2.0 * c_soft);
                            let c_b = ((c_imp_frac - 0.04) / (0.58 - 0.04)).clamp(0.0, 1.0);
                            let c_u = c_b * c_b * (3.0 - 2.0 * c_b);
                            let exit_u = ((z_hit - c.back_m + 4.0) / 20.0).clamp(0.0, 1.0);
                            let s_ex = exit_u * exit_u * (3.0 - 2.0 * exit_u);
                            let c_thr = (c.peak_thr / 1.0).clamp(0.0, 1.45);
                            let cloud_r = ((8.0 + 20.0 * c_imp_frac * c_thr)
                                * c_smooth
                                * (s_ex * ground_fade).sqrt())
                            .min(30.0);
                            wash_radius_m = wash_radius_m.max(cloud_r);
                            wash_eff_str += (c.peak_str * ground_fade * flicker) * (c_u * c_u * s_ex);
                            wash_h_scale = wash_h_scale.max(c_u * ground_fade.sqrt());
                        }
                    }
                }
                if wash_radius_m > 0.2 {
                    let req_span = wash_radius_m * 2.8 + 10.0;
                    box_w = box_w.max(req_span);
                    box_h = box_h.max(req_span);
                }
            }
        }

        transform.scale = Vec3::new(box_w, box_h, plume_len);
        transform.translation = Vec3::new(
            plume.center_x,
            plume.center_y,
            plume.nozzle_z + plume_len * 0.5,
        );

        let active_and_meta = Vec4::new(
            active_len,
            anim.shock_phase,
            ghost_count as f32,
            wash_eff_str,
        );
        let engine_origin_and_wash = Vec4::new(
            plume.center_x,
            plume.center_y,
            plume.nozzle_z,
            wash_h_scale,
        );

        if let Some(mat) = plume_materials.get_mut(material_handle) {
            mat.uniform_data = MainEnginePlumeUniformData {
                color_and_strength: Vec4::new(r, g, b, active_strength * flicker),
                core_and_time: Vec4::new(core_col.x, core_col.y, core_col.z, anim.flow_phase),
                throttle_and_dims: Vec4::new(active_thr, box_w, box_h, plume_len),
                bend_and_visor: Vec4::new(smoothed_bend.x, smoothed_bend.y, visor_dim, wash_radius_m),
                ground_plane,
                active_and_meta,
                engine_origin_and_wash,
            };
        }
    }

    // Update 4 glowing rectangular emitter slats per engine
    let slat_hdr = slat_intensity * visor_dim * flicker;
    for material_handle in slat_query.iter() {
        if let Some(mat) = std_materials.get_mut(material_handle) {
            mat.base_color = Color::LinearRgba(LinearRgba::new(
                r * slat_hdr,
                g * slat_hdr,
                b * slat_hdr,
                1.0,
            ));
            mat.emissive = LinearRgba::rgb(r * slat_hdr, g * slat_hdr, b * slat_hdr);
        }
    }

    // Update Layer-0 engine lights (stations/asteroids) & shared firelight state (BVH-shadowed hull + planets)
    let light_rgb = Vec3::new(
        (r * 0.86 + core_col.x * 0.14).clamp(0.0, 1.0),
        (g * 0.86 + core_col.y * 0.14).clamp(0.0, 1.0),
        (b * 0.86 + core_col.z * 0.14).clamp(0.0, 1.0),
    );
    let light_col = Color::LinearRgba(LinearRgba::new(
        light_rgb.x,
        light_rgb.y,
        light_rgb.z,
        1.0,
    ));
    let mut ref_base_lumens = 24_000_000.0_f32;
    for (light_cfg, mut light, tf_opt) in light_query.iter_mut() {
        ref_base_lumens = light_cfg.base_intensity;
        light.color = light_col;
        light.intensity = light_cfg.base_intensity * light_mult * visor_dim * flicker;
        light.range = world_range_m;
        if let Some(mut tf) = tf_opt {
            tf.translation.z = flame_z_m;
        }
    }
    if let Some(ref mut state) = engine_light_state {
        state.active_z_m = flame_z_m;
        state.plume_len_m = light_flame_len;
        state.world_range_m = world_range_m;
        state.linear_color = light_rgb;
        state.per_engine_lumens = ref_base_lumens * light_mult * visor_dim * flicker;
        state.active_throttle = active_thr;
        state.ghost_count = ghost_count;
    }
}

/// Simulates free-flying 3D volumetric RCS gas puffs in the ship-centered inertial frame
/// and packs all active clouds into one single dynamic billboard mesh on Layer 1.
/// - At constant velocity (up to 0.999999c), puffs move comoving with the ship (`a = 0`).
/// - Under linear or rotational acceleration, already-ejected puffs follow true Newtonian
///   inertia (`v -= a_ship * dt`) independently of newly emitted puffs (zero snapping or unbending).
/// - While paused (`[F1]`), physics freezes while camera-facing billboards continue orienting
///   so you can orbit 360 degrees around frozen 3D gas clouds.
pub fn update_rcs_plumes_system(
    time: Res<Time>,
    pause: Res<SimulationPause>,
    config: Option<Res<RelativisticConfig>>,
    step_state: Option<Res<SimulationStepState>>,
    shuttle_query: Query<
        (&Shuttle, Option<&Transform>, Option<&RelativisticState>),
        (Without<RcsParticleCloud>, Without<RcsHullLight>),
    >,
    cam_query: Query<
        &Transform,
        (
            With<crate::camera::ShipOverlayCamera>,
            Without<Shuttle>,
            Without<RcsParticleCloud>,
            Without<RcsHullLight>,
        ),
    >,
    mut cloud_query: Query<(&mut RcsParticleCloud, &mut Visibility), Without<RcsHullLight>>,
    mut hull_light_query: Query<
        (&mut RcsHullLight, &mut PointLight, &mut Visibility),
        Without<RcsParticleCloud>,
    >,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<RcsPlumeMaterial>>,
    mut sim_anim_time: Local<f32>,
    mut last_omega_flow: Local<Vec3>,
    mut last_time_scale: Local<f32>,
) {
    const MAX_RCS_PUFFS: usize = 1_600;

    let Ok((shuttle, shuttle_tf_opt, rel_opt)) = shuttle_query.get_single() else {
        return;
    };
    let Ok((mut cloud, mut visibility)) = cloud_query.get_single_mut() else {
        return;
    };

    let ship_rot = shuttle_tf_opt.map(|t| t.rotation).unwrap_or(Quat::IDENTITY);
    let omega_world = ship_rot * shuttle.angular_velocity;
    let cur_proper_time = rel_opt.map(|r| r.proper_time).unwrap_or(0.0);

    // Clear stale puffs and hull lights cleanly on ship respawn (`[Shift+R]` resets `proper_time` to 0.0)
    if cur_proper_time + 1e-4 < cloud.prev_proper_time {
        cloud.puffs.clear();
        for e in &mut cloud.emitters {
            e.emit_accum = 0.0;
            e.was_firing = false;
        }
        for (mut hl, mut pl, mut hl_vis) in hull_light_query.iter_mut() {
            hl.smoothed_intensity = 0.0;
            pl.intensity = 0.0;
            *hl_vis = Visibility::Hidden;
        }
        *last_omega_flow = Vec3::ZERO;
    }
    cloud.prev_proper_time = cur_proper_time;

    if !pause.0 {
        let dt = time.delta_secs().clamp(1e-4, 0.1);
        let raw_time_scale = config
            .as_ref()
            .map(|c| c.time_scale as f32)
            .unwrap_or(1.0)
            .max(0.0);

        // Advance RCS puffs on exact ship proper time `d_tau` (capped only at 0.04 s/frame for
        // extreme >6x..10,000x fast-forward so bursts remain visible). Keeping `dt_flow == d_tau`
        // across all slow-motion and moderate fast-forward speeds makes jet velocity, length, and
        // spin curvature 100% invariant to simulation speed.
        let d_tau_f32 = step_state
            .as_ref()
            .map(|s| s.d_tau as f32)
            .filter(|&d| d > 0.0)
            .unwrap_or(dt * raw_time_scale);
        let dt_flow = d_tau_f32.clamp(1e-7, 0.04);
        *sim_anim_time = (*sim_anim_time + dt_flow) % 10_000.0;

        // Effective angular velocity in particle flow-time (`omega_flow == omega_world` whenever
        // `d_tau <= 0.04 s`, and automatically scales during extreme >10x fast-forward).
        let omega_flow = omega_world * (d_tau_f32 / dt_flow.max(1e-7));

        // When the pilot switches simulation speed (`F6`/`F7`/`F8`) while spinning, re-express living
        // puffs' tangential spin velocity in the new flow-time frame while preserving their exhaust
        // velocity, so older puffs do not suddenly fling off at the previous time scale's spin speed.
        if *last_time_scale > 0.0
            && (raw_time_scale - *last_time_scale).abs() > 1e-4 * (*last_time_scale).max(1.0)
        {
            let delta_omega = omega_flow - *last_omega_flow;
            if delta_omega.length_squared() > 1e-4 {
                for p in &mut cloud.puffs {
                    p.vel += delta_omega.cross(p.pos);
                }
            }
        }
        *last_omega_flow = omega_flow;
        *last_time_scale = raw_time_scale;

        // 1. Compute ship's active inertial acceleration in world orientation (zero while coasting)
        let mut thrust_local = Vec3::new(
            shuttle.thruster_strafe,
            shuttle.thruster_vertical,
            -shuttle.thruster_forward,
        );
        if thrust_local.length_squared() <= 1e-4
            && shuttle.braking_active
            && shuttle.rcs_linear.length_squared() > 1e-4
        {
            thrust_local = shuttle.rcs_linear;
        }
        let accel_mag = shuttle.current_proper_accel as f32;
        let ship_accel_world = if accel_mag > 0.5 && thrust_local.length_squared() > 1e-4 {
            let accel_dir_world = ship_rot * thrust_local.normalize();
            // Exact physical acceleration up to 120 m/s^2, smoothly log-saturated above for
            // extreme relativistic boosts so plasma jets curve visibly without stretching infinitely.
            let visual_accel = if accel_mag <= 120.0 {
                accel_mag
            } else {
                (120.0 + 75.0 * ((accel_mag - 120.0) / 80.0).ln_1p()).min(480.0)
            };
            accel_dir_world * visual_accel
        } else {
            Vec3::ZERO
        };

        // 2. Advance every living plasma puff independently under true Newtonian inertia
        let mut write_idx = 0usize;
        for read_idx in 0..cloud.puffs.len() {
            let mut p = cloud.puffs[read_idx];
            p.age += dt_flow;
            if p.age < p.lifetime {
                p.vel -= ship_accel_world * dt_flow;
                p.pos += p.vel * dt_flow;
                p.rot += p.rot_speed * dt_flow;
                cloud.puffs[write_idx] = p;
                write_idx += 1;
            }
        }
        cloud.puffs.truncate(write_idx);

        // 3. Emit fresh fiery puffs across each active nozzle and record per-nozzle throttles
        let omega_mag_sq = omega_flow.length_squared();
        let boost_mult = if shuttle.boost_active && shuttle.rcs_linear.length_squared() > 0.01 {
            1.25
        } else {
            1.0
        };
        let mut nozzle_throttles = [0.0_f32; 32];
        let emitter_count = cloud.emitters.len();

        for i in 0..emitter_count {
            let em = cloud.emitters[i];
            let target_throttle = compute_rcs_thruster_throttle(
                em.torque_axis,
                em.force_dir,
                shuttle.rcs_torque,
                shuttle.rcs_linear,
            );
            let is_firing = target_throttle > 0.02;

            if !is_firing {
                cloud.emitters[i].was_firing = false;
                cloud.emitters[i].emit_accum = 0.0;
                continue;
            }

            if i < nozzle_throttles.len() {
                nozzle_throttles[i] = target_throttle;
            }

            let just_started = !em.was_firing;
            cloud.emitters[i].was_firing = true;

            // Centripetal shear acceleration (omega_flow^2 * r_perp) during rapid or fast-forward spin:
            // adaptively increases puff density along the rotational arc and solves the exact
            // kinematic travel time so rapid spin stays a cohesive curved flame instead of far-flung beads.
            let nozzle_world_now = ship_rot * em.nozzle_pos;
            let v_tip_now = omega_flow.cross(nozzle_world_now);
            let a_centripetal = omega_flow.cross(v_tip_now).length();
            let spin_density_mult = 1.0 + (a_centripetal / 260.0).min(4.0);

            let emit_rate = (95.0 + 75.0 * target_throttle)
                * if em.is_rectangular { 1.35 } else { 1.0 }
                * spin_density_mult;
            let mut accum = em.emit_accum + emit_rate * dt_flow;
            // Guarantee an immediate crisp multi-puff burst on frame 1 even in deep slow-motion
            if just_started && accum < 2.0 {
                accum = 2.0;
            }
            let spawn_count = (accum.floor() as usize).min(12);
            cloud.emitters[i].emit_accum = accum - (spawn_count as f32);

            if spawn_count == 0 {
                continue;
            }

            // Brisk fiery exhaust speed; puff lifetime solves `v*t + 0.5*a_shear*t^2 = target_len`
            // so `RCS_PLUME_MAX_LENGTH` stays visually accurate at rest, during extreme spin, and in fast-forward.
            let target_len =
                (crate::world::RCS_PLUME_MAX_LENGTH * em.length_scale * boost_mult).max(0.5);
            let base_speed = (28.0 + 10.0 * target_throttle) * boost_mult;
            let a_shear = 0.55 * a_centripetal;
            let base_lifetime = if a_shear > 1.0 {
                ((-base_speed + (base_speed * base_speed + 2.0 * a_shear * target_len).sqrt())
                    / a_shear)
                    .clamp(0.008, 0.45)
            } else {
                (target_len / base_speed).clamp(0.008, 0.45)
            };

            for s_idx in 0..spawn_count {
                let r1 = cloud.next_rand01();
                let r2 = cloud.next_rand01();
                let r3 = cloud.next_rand01();
                let r4 = cloud.next_rand01();
                let r5 = cloud.next_rand01();
                let r6 = cloud.next_rand01();

                // Sub-frame interpolation along both time and ship rotation arc prevents clumping
                // into dotted beads when spinning rapidly without SAS or in fast-forward.
                let sub_age = if spawn_count > 1 {
                    (s_idx as f32 / spawn_count as f32) * dt_flow
                } else {
                    0.0
                };
                let sub_rot = if omega_mag_sq > 1e-6 && sub_age > 0.0 {
                    Quat::from_scaled_axis(-omega_flow * sub_age) * ship_rot
                } else {
                    ship_rot
                };
                let exhaust_world = (sub_rot * em.exhaust_dir).normalize_or_zero();

                // Sample point on the real physical nozzle opening (circle vs slanted louver rectangle)
                let (du, dv) = if em.is_rectangular {
                    (
                        (r1 * 2.0 - 1.0) * em.spawn_half_u,
                        (r2 * 2.0 - 1.0) * em.spawn_half_v,
                    )
                } else {
                    let ang = r1 * std::f32::consts::TAU;
                    let rad = r2.sqrt();
                    (
                        ang.cos() * rad * em.spawn_half_u,
                        ang.sin() * rad * em.spawn_half_v,
                    )
                };

                let local_spawn = em.nozzle_pos + em.aperture_u * du + em.aperture_v * dv;
                let spawn_pos_world = sub_rot * local_spawn;

                // Inherit exact rotating-ship nozzle tip tangential velocity + exhaust + slight plasma spread
                let v_tip = omega_flow.cross(spawn_pos_world);
                let speed_jitter = 0.90 + 0.22 * r3;
                let spread_u = (r4 * 2.0 - 1.0) * base_speed * 0.08;
                let spread_v = (r5 * 2.0 - 1.0) * base_speed * 0.08;
                let spread_world = sub_rot * (em.aperture_u * spread_u + em.aperture_v * spread_v);
                let vel = v_tip + exhaust_world * (base_speed * speed_jitter) + spread_world;

                let lifetime = base_lifetime * (0.84 + 0.32 * r6);
                let start_r = em.puff_start_radius * (0.86 + 0.24 * r3);
                // Taper down to a fiery tip instead of billowing into wide smoke clouds
                let end_r = start_r * (0.58 + 0.26 * r6);

                let puff = RcsGasPuff {
                    pos: spawn_pos_world + vel * sub_age,
                    vel,
                    age: sub_age,
                    lifetime,
                    start_radius: start_r,
                    end_radius: end_r,
                    intensity: target_throttle * boost_mult.min(1.2),
                    rot: r4 * std::f32::consts::TAU,
                    rot_speed: (r5 * 2.0 - 1.0) * 2.4,
                    seed: r6,
                };

                if cloud.puffs.len() >= MAX_RCS_PUFFS {
                    cloud.puffs.remove(0);
                }
                cloud.puffs.push(puff);
            }
        }

        // 4. Smoothly update each per-nozzle hull PointLight (hidden when idle -> zero GPU cost at rest)
        let hull_light_color = crate::world::RCS_PLUME_COLOR;
        let hull_light_base = crate::world::RCS_HULL_LIGHT_INTENSITY;
        for (mut hl, mut pl, mut hl_vis) in hull_light_query.iter_mut() {
            let throttle = nozzle_throttles
                .get(hl.nozzle_index)
                .copied()
                .unwrap_or(0.0);
            let target_intensity = if throttle > 0.02 && hull_light_base > 0.0 {
                hull_light_base * throttle * boost_mult
            } else {
                0.0
            };

            let rate = if target_intensity > hl.smoothed_intensity {
                38.0
            } else {
                18.0
            };
            // Keep hull light transitions responsive even in deep slow-motion (still frozen on pause)
            let dt_light = dt_flow.max(dt * 0.25);
            let alpha = (1.0 - (-rate * dt_light).exp()).clamp(0.0, 1.0);
            hl.smoothed_intensity += (target_intensity - hl.smoothed_intensity) * alpha;
            if hl.smoothed_intensity < 25.0 && target_intensity <= 0.0 {
                hl.smoothed_intensity = 0.0;
            }
            pl.intensity = hl.smoothed_intensity;
            pl.color = hull_light_color;
            let desired_vis = if hl.smoothed_intensity > 0.0 {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
            if *hl_vis != desired_vis {
                *hl_vis = desired_vis;
            }
        }
    }

    // 5. Rebuild single batched velocity-aligned 3D billboard mesh (also runs while paused for 360° orbit)
    if cloud.puffs.is_empty() {
        if *visibility != Visibility::Hidden {
            *visibility = Visibility::Hidden;
        }
        return;
    }

    if *visibility != Visibility::Inherited {
        *visibility = Visibility::Inherited;
    }

    let (cam_right, cam_up) = cam_query
        .get_single()
        .map(|tf| (tf.right().as_vec3(), tf.up().as_vec3()))
        .unwrap_or((Vec3::X, Vec3::Y));

    let count = cloud.puffs.len();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(count * 4);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(count * 4);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(count * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(count * 6);

    for (idx, p) in cloud.puffs.iter().enumerate() {
        let life_t = (p.age / p.lifetime.max(1e-4)).clamp(0.0, 1.0);
        // Gentle hot plasma waist near the nozzle tapering smoothly to a pointed fiery tip
        let waist_swell = 1.0 + 0.24 * (life_t * std::f32::consts::PI).sin();
        let radius = (p.start_radius + (p.end_radius - p.start_radius) * life_t.powf(0.9)) * waist_swell;

        // Align flame streaks along velocity relative to the rotating ship frame (`v - omega_flow x pos`),
        // which matches `p.vel` at rest and follows the exact curved plasma arc during rapid or
        // fast-forward spin so adjacent puffs stitch into a continuous fiery streak instead of beads.
        let v_rel = p.vel - (*last_omega_flow).cross(p.pos);
        let vx = v_rel.dot(cam_right);
        let vy = v_rel.dot(cam_up);
        let proj_len = (vx * vx + vy * vy).sqrt();
        let speed = v_rel.length().max(1e-3);
        let side_factor = (proj_len / speed).clamp(0.0, 1.0);

        let (dir_along, dir_perp) = if proj_len > 0.25 {
            let nx = vx / proj_len;
            let ny = vy / proj_len;
            (cam_right * nx + cam_up * ny, -cam_right * ny + cam_up * nx)
        } else {
            let (sin_r, cos_r) = p.rot.sin_cos();
            (
                cam_right * cos_r + cam_up * sin_r,
                -cam_right * sin_r + cam_up * cos_r,
            )
        };

        let shear_boost = ((speed - 45.0).max(0.0) / 85.0).min(1.65);
        let stretch = 1.0 + (0.85 + shear_boost) * side_factor * (0.65 + 0.35 * (1.0 - life_t));
        let axis_x = dir_along * (radius * stretch);
        let axis_y = dir_perp * radius;

        let p0 = p.pos - axis_x - axis_y;
        let p1 = p.pos + axis_x - axis_y;
        let p2 = p.pos + axis_x + axis_y;
        let p3 = p.pos - axis_x + axis_y;

        let packed = [life_t, p.intensity, p.seed];
        positions.extend_from_slice(&[
            [p0.x, p0.y, p0.z],
            [p1.x, p1.y, p1.z],
            [p2.x, p2.y, p2.z],
            [p3.x, p3.y, p3.z],
        ]);
        normals.extend_from_slice(&[packed, packed, packed, packed]);
        uvs.extend_from_slice(&[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]);

        let base = (idx * 4) as u32;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    if let Some(mesh) = meshes.get_mut(&cloud.mesh) {
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_indices(bevy::render::mesh::Indices::U32(indices));
    }

    if let Some(mat) = materials.get_mut(&cloud.material) {
        let outer_color = crate::world::RCS_PLUME_COLOR.to_linear();
        let inner_color = crate::world::RCS_PLUME_CORE_COLOR.to_linear();
        mat.uniform_data.outer_color_and_strength = Vec4::new(
            outer_color.red,
            outer_color.green,
            outer_color.blue,
            crate::world::RCS_PLUME_EMISSIVE_STRENGTH,
        );
        mat.uniform_data.core_color_and_time = Vec4::new(
            inner_color.red,
            inner_color.green,
            inner_color.blue,
            *sim_anim_time,
        );
    }
}

#[cfg(test)]
mod tests;
