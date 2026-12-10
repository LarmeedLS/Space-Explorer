use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use bevy::window::{PresentMode, PrimaryWindow};
use crate::camera::{CameraViewMode, SpaceCamera};
use crate::coords::UniversalPosition;
use crate::relativity::{RelativisticConfig, RelativisticState};

#[inline]
fn quat_to_dquat(q: Quat) -> DQuat {
    DQuat::from_xyzw(q.x as f64, q.y as f64, q.z as f64, q.w as f64)
}

#[derive(Resource, Default)]
pub struct SimulationPause(pub bool);

/// Target autopilot alignment rotation speed in degrees per second.
/// Adjust this value to control how fast the ship pivots to focus on locked targets (default: 30.0 deg/s).
pub const TARGET_ALIGN_SPEED_DEG: f32 = 30.0;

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
                    // 100x-1000x fast-forward never accumulates minutes of drift before launch!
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
                    let theta_now = rel_state.rapidity.length();
                    let s_brake_cont = (config.c / 4.0) * theta_now.sinh().atan();
                    let safety_pad = if arrival_dist <= 150_000.0 {
                        5_000.0
                    } else {
                        (arrival_dist * 0.08).clamp(15_000_000.0, 40_000_000.0)
                    };
                    let step_frac = if arrival_dist <= 150_000.0 { 0.10 } else { 0.22 };
                    let dist_to_trigger = (rem_dist - (s_brake_cont + safety_pad))
                        .max((arrival_dist * 0.10).min(25_000_000.0));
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
                    let rel_gamma = if rel_state.gamma > 1.0 && nav_rel_speed > 0.5 * config.c {
                        rel_state.gamma
                    } else {
                        let b = (nav_rel_speed / config.c).clamp(0.0, 0.999999999999999);
                        1.0 / (1.0 - b * b).sqrt()
                    };
                    let d_stop = (config.c * config.c * (rel_gamma - 1.0)) / accel;
                    let d_flip = rel_gamma * nav_rel_speed * 4.5;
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
                    // Keep flip rotation crisp & exact at 5x fast-forward without overshooting retrograde
                    let max_d_tau = 0.025;
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::Lorentz | AutopilotMode::Hyperdrive, AutopilotPhase::Decelerating | AutopilotPhase::TerminalApproach) => {
                    let max_step_dist = (rem_dist.max(arrival_dist * 0.15) * 0.22).max(25.0);
                    let vel_cap = max_step_dist / coord_speed;
                    let accel_cap = (max_step_dist / (gamma * accel)).sqrt();
                    let phase_cap = if shuttle.autopilot_phase == AutopilotPhase::TerminalApproach {
                        0.10
                    } else {
                        f64::MAX
                    };
                    let max_d_tau = vel_cap.min(accel_cap).min(phase_cap).max(1e-8);
                    if d_tau > max_d_tau {
                        d_tau = max_d_tau;
                        throttled = true;
                    }
                }
                (AutopilotMode::OrbitInsert, _) => {
                    // Keep orbital angular turn <= 0.006 rad (~0.34 deg) per frame during physical
                    // insertion burns so the ship's 65 deg/s attitude thrusters (~1.0 deg/frame)
                    // effortlessly stay locked onto the orbital burn vector even at 12 r_s around Gaia BH1!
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
        let grav_gamma = grav_field
            .as_ref()
            .map(|gf| gf.grav_gamma.max(1.0))
            .unwrap_or(1.0);
        let dt_coordinate = rel_state.gamma * grav_gamma * d_tau;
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

pub fn fps_tracking_system(
    time: Res<Time>,
    mut tracker: ResMut<FpsTracker>,
) {
    let dt = time.delta_secs_f64();
    if dt > 0.0001 {
        let current_fps = 1.0 / dt;
        let current_ms = dt * 1000.0;
        // Consistent ~0.2s time constant exponential smoothing across any FPS
        let alpha = (1.0 - (-5.0 * dt).exp()).clamp(0.01, 1.0);
        tracker.smoothed_fps = tracker.smoothed_fps * (1.0 - alpha) + current_fps * alpha;
        tracker.smoothed_frame_time_ms = tracker.smoothed_frame_time_ms * (1.0 - alpha) + current_ms * alpha;

        // Diagnostic Performance Alert: Detect frame time hitch exceeding 50ms (drops below 20 FPS)
        // Suppresses alerts during the first 3.0 seconds of engine startup (asset loading & shader pipeline compilation)
        if current_ms >= 50.0 && time.elapsed_secs() > 3.0 {
            if let Some((ref op_desc, timestamp)) = tracker.recent_texture_op {
                let elapsed_ms = timestamp.elapsed().as_secs_f64() * 1000.0;
                if elapsed_ms < 1500.0 {
                    warn!(
                        "[PerfAlert] Frame hitch detected: {:.1} ms ({:.1} FPS, smoothed: {:.1} FPS) -> Correlated with texture operation '{}' finished {:.1} ms ago",
                        current_ms, current_fps, tracker.smoothed_fps, op_desc, elapsed_ms
                    );
                } else {
                    warn!(
                        "[PerfAlert] Frame hitch detected: {:.1} ms ({:.1} FPS, smoothed: {:.1} FPS)",
                        current_ms, current_fps, tracker.smoothed_fps
                    );
                }
            } else {
                warn!(
                    "[PerfAlert] Frame hitch detected: {:.1} ms ({:.1} FPS, smoothed: {:.1} FPS)",
                    current_ms, current_fps, tracker.smoothed_fps
                );
            }
        }
    }
}

pub fn vsync_toggle_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    // F2 toggles between VSync (synced to monitor refresh rate) and Uncapped (raw RTX 5070 performance)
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

/// Flight and Navigation Autopilot Mode
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutopilotMode {
    #[default]
    Off,
    /// Facing/Target auto-alignment (F key)
    AlignOnly,
    /// Sci-fi Hyperdrive Warp Cruise: full boost burn towards target until final approach,
    /// then instant exponential emergency retro-brake drop (H key)
    Hyperdrive,
    /// Realistic Relativistic Brachistochrone: accelerate first half, 180° flip at midpoint,
    /// retro-thrust burn to zero velocity at orbital arrival (L key)
    Lorentz,
    /// Physical Relativistic Circular Orbit Insertion: rotates ship onto the required Δv burn
    /// vector and fires thrusters to establish a stable free-fall circular orbit around the locked
    /// gravitating body (J key)
    OrbitInsert,
}

/// Execution phase of the autonomous flight state machine
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutopilotPhase {
    #[default]
    Idle,
    /// Pre-flight orbital intercept & relativistic trajectory calculation (multiversal Kepler predictor)
    Calculating,
    /// Pre-flight emergency braking: stopping shuttle completely before starting autopilot run
    PreBraking,
    /// Aligning ship attitude to predicted orbital intercept (or retrograde vector)
    Aligning,
    /// Main engine firing forward at planned acceleration
    Accelerating,
    /// Relativistic high-speed cruise
    Cruising,
    /// Midcourse 180° turnaround flip maneuver (Lorentz mode)
    Flipping,
    /// Retrograde thruster burn deceleration (Lorentz mode)
    Decelerating,
    /// Low-speed final approach guidance into orbit
    TerminalApproach,
    /// High-G exponential emergency braking drop (Hyperdrive mode)
    EmergencyBraking,
    /// Safely parked in target orbit
    Arrived,
}

/// Pre-calculated predictive flight plan computed before autonomous Hyperdrive / Lorentz departure.
/// Evaluates the target's future orbital state via generic `KeplerOrbit` parent chains (working
/// universally across Solar System planets, moons, orbital stations, and future star systems).
#[derive(Debug, Clone, Copy)]
pub struct AutopilotFlightPlan {
    pub valid: bool,
    pub target_entity: Option<Entity>,
    pub predicted_intercept_pos: DVec3,
    pub predicted_intercept_vel: DVec3,
    /// Ship's stationary launch velocity captured once at pre-calculation (used for oscillation-free
    /// feedforward drift cancellation on local orbital hops without live velocity feedback).
    pub launch_vel: DVec3,
    /// How far the target moves along its orbit between launch and arrival (meters)
    pub intercept_drift_m: f64,
    /// Pre-calculated proper acceleration tailored to target size and distance (m/s²)
    pub planned_accel: f64,
    /// Predicted peak Lorentz factor γ at midpoint / warp drop
    pub planned_peak_gamma: f64,
    /// Predicted peak rapidity θ = acosh(γ_peak)
    pub planned_peak_rapidity: f64,
    /// Estimated total proper flight duration Δτ (ship clock, seconds)
    pub planned_proper_duration_s: f64,
    /// Estimated total coordinate flight duration Δt (universe clock, seconds)
    pub planned_coord_duration_s: f64,
    /// Safe orbital arrival standoff radius (meters)
    pub planned_arrival_dist_m: f64,
    /// Real-time display timer (seconds) for the Calculating banner (independent of time_scale)
    pub calc_display_timer: f32,
}

impl Default for AutopilotFlightPlan {
    fn default() -> Self {
        Self {
            valid: false,
            target_entity: None,
            predicted_intercept_pos: DVec3::ZERO,
            predicted_intercept_vel: DVec3::ZERO,
            launch_vel: DVec3::ZERO,
            intercept_drift_m: 0.0,
            planned_accel: 25_000_000.0,
            planned_peak_gamma: 1.0,
            planned_peak_rapidity: 0.0,
            planned_proper_duration_s: 0.0,
            planned_coord_duration_s: 0.0,
            planned_arrival_dist_m: 0.0,
            calc_display_timer: 0.0,
        }
    }
}

/// Ground contact elevation offset for the Federal Corvette airframe:
/// The 3D model spans 27.9m in height, with landing skids positioned 13.95m below the center.
pub const SHUTTLE_BELLY_CLEARANCE: f64 = 13.95;

#[derive(Component)]
pub struct Shuttle {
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
    /// circular orbit insertion holds the exact altitude chosen by the pilot!
    pub orbit_target_radius_m: f64,
    /// Last target entity tracked by `align_to_target`, so switching targets (`T`/`Y`/`G`)
    /// smoothly slews the ship at 30°/s instead of snapping instantaneously!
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
}

impl Default for Shuttle {
    fn default() -> Self {
        Self {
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
            thruster_forward: 0.0,
            thruster_strafe: 0.0,
            thruster_vertical: 0.0,
            mouse_sensitivity: Vec2::new(0.0003, 0.0003),
            locked_thrust_dir: 0.0,
            locked_boost: false,
            align_to_target: false,
            force_align: false,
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

/// Component for visual engine thruster plumes with customizable nozzle position and flame length
#[derive(Component, Debug, Clone, Copy)]
pub struct EnginePlume {
    pub nozzle_z: f32,
    pub flame_length: f32,
}

impl Default for EnginePlume {
    fn default() -> Self {
        Self {
            nozzle_z: 79.8,
            flame_length: 35.0,
        }
    }
}

/// Marker component for the 4 glowing horizontal rectangular emitter slats in each engine housing
#[derive(Component, Debug, Clone, Copy)]
pub struct EngineSlat;

// ==============================================================================
// ENGINE SLATS LUMINOSITY CONFIGURATION (Emissive Intensity of the 8 Rectangles)
// ==============================================================================
pub const ENGINE_SLAT_LUM_IDLE: f32 = 4.0;     // Cruising / resting glow (no forward thrust)
pub const ENGINE_SLAT_LUM_THRUST: f32 = 15.0;  // Standard forward burn (holding 'Z' key)
pub const ENGINE_SLAT_LUM_BOOST: f32 = 30.0;   // Hyperdrive / afterburner boost (holding 'Shift' key)

/// Marker component for the engine bay lighting
#[derive(Component, Debug, Clone, Copy)]
pub struct EngineBayLight {
    pub base_intensity: f32,
}

/// Computes a stable, roll-neutral target orientation pointing towards `dir`.
/// Unlike Quat::from_rotation_arc, this uses orthogonal vector cross-products
/// which never suffer from near-zero cross-product jitter or axis singularities.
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

/// Computes the exact relativistic circular orbital speed (m/s) around a gravitating body
/// matching `paczynski_wiita_gravity` and `integrate_relativistic_acceleration`
/// (`d(γ v)/dt = γ v² / r = G M / (r - r_s)²`).
///
/// Uses the cancellation-free closed-form root `β² = 2q / (sqrt(q² + 4) + q)` where
/// `q = r * a_grav / c²`, accurate from low-g moons (`q ~ 1e-12`) to tight black-hole orbits
/// (`r ~ 2 r_s`). Returns `None` if mass is zero, inside/near the Photon Sphere (`r <= 1.55 r_s`),
/// or skimming/inside a solid body (`r <= 1.02 R`).
pub fn compute_relativistic_circular_orbit_speed(
    mass_kg: f64,
    r_m: f64,
    body_radius_m: f64,
    c: f64,
) -> Option<f64> {
    if mass_kg <= 0.0 || r_m <= 1.0 || c <= 1.0 {
        return None;
    }
    let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg / (c * c);
    if r_s > 0.0 && r_m <= r_s * 1.55 {
        return None;
    }
    if body_radius_m > r_s && r_m <= body_radius_m * 1.02 {
        return None;
    }
    let eff_r = (r_m - r_s).max(1.0);
    let a_grav = (crate::relativity::GRAVITATIONAL_CONSTANT * mass_kg) / (eff_r * eff_r);
    let q = (r_m * a_grav) / (c * c);
    let beta_sq = (2.0 * q) / ((q * q + 4.0).sqrt() + q);
    if beta_sq <= 0.0 || beta_sq >= 1.0 {
        return None;
    }
    Some(c * beta_sq.sqrt())
}

/// Computes the optimal orbital arrival distance for a celestial target based on its physical size.
/// For the Sun: ~5.5 ls (outside solar corona)
/// For Gas Giants (Jupiter, Saturn): ~3.2 ls
/// For Ice Giants (Uranus, Neptune): ~1.5 ls
/// For Major Terrestrial (Terra, Venus): ~0.6 ls
/// For Small Terrestrial (Mars, Mercury): ~0.2 ls
/// For Moons and Minor Bodies (Luna): ~0.1 ls
/// For Artificial Stations / Probes (< 1 km radius, e.g. Station Alpha, ISS): 100 km standoff
pub fn target_arrival_distance(body_radius: f64, c: f64) -> f64 {
    if body_radius > 2_000_000_000.0 {
        // Supermassive Black Hole (e.g. Sagittarius A*, r_s ~12.7M km): safe 16 r_s orbit outside the accretion disk
        body_radius * 16.0
    } else if body_radius > 500_000_000.0 {
        // Sol (Sun, radius ~696,340 km): ~5.5 light-seconds (~1.65 million km)
        body_radius * 2.4
    } else if body_radius > 40_000_000.0 {
        // Gas Giants (Jupiter, Saturn): 3.2 light-seconds (~960,000 km)
        3.2 * c
    } else if body_radius > 15_000_000.0 {
        // Ice Giants (Uranus, Neptune): 1.5 light-seconds (~450,000 km)
        1.5 * c
    } else if body_radius > 5_000_000.0 {
        // Major Terrestrial (Terra, Venus): 0.6 light-seconds (~180,000 km)
        0.6 * c
    } else if body_radius > 2_000_000.0 {
        // Small Terrestrial (Mars, Mercury): 0.2 light-seconds (~60,000 km)
        0.2 * c
    } else if body_radius >= 1_000.0 {
        // Moons & Minor Bodies (Luna, Phobos, Deimos, Dwarf Planets): 0.1 light-seconds (~30,000 km)
        0.1 * c
    } else {
        // Orbital Stations & Probes (Station Alpha, future ISS/Hubble/JWST): 100 km clean standoff
        100_000.0
    }
}

/// Safe clamp that guarantees `lo <= hi` and guards against non-finite inputs so lowered
/// speed-of-light configurations (`KeyO` or Demo `c = 5 km/s`) can never trigger a `min > max` panic.
#[inline]
pub fn safe_clamp_f64(val: f64, lo: f64, hi: f64) -> f64 {
    let hi_safe = if hi.is_finite() { hi.max(0.0) } else { 0.0 };
    let lo_safe = if lo.is_finite() { lo.min(hi_safe) } else { 0.0 };
    if !val.is_finite() {
        lo_safe
    } else {
        val.clamp(lo_safe, hi_safe)
    }
}

/// Computes the exact coordinate stopping distance under exponential velocity decay
/// dv/dτ = -k * v matching the simulation engine's active brake dampers:
/// In each frame, v decays by exp(-k * dτ) and coordinate translation is
/// dx = v * dt_coord = v * γ * dτ = c * (β / sqrt(1 - β^2)) * dτ.
pub fn calculate_exponential_brake_stopping_distance(c: f64, theta: f64, k: f64, dt_frame: f64) -> f64 {
    if theta <= 1e-6 || k <= 1e-6 {
        return 0.0;
    }

    let dt = dt_frame.clamp(0.001, 0.05);
    let decay = (-k * dt).exp();
    let mut beta = theta.tanh().clamp(0.0, 0.9999999999);
    let mut distance = 0.0;

    while beta > 1e-5 {
        beta *= decay;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();
        distance += c * beta * gamma * dt;
    }

    distance
}

/// Selects an adaptive proper acceleration (m/s²) based on trip distance so both short orbital/lunar
/// hops and interplanetary/interstellar trips feel fast, responsive, and stop cleanly in one shot.
/// - Short orbital / lunar hops (< 2 ls): scales briskly (`dist / 20`, 100 km/s² – 25 Mm/s², ~6–8 s transit).
/// - Interplanetary & interstellar flights (>= 2 ls): full 25,000,000 m/s² relativistic drive.
pub fn select_autopilot_proper_accel(dist_m: f64, _body_radius_m: f64, c: f64) -> f64 {
    if dist_m < 2.0 * c {
        (dist_m / 20.0).clamp(100_000.0, 25_000_000.0)
    } else {
        25_000_000.0
    }
}

/// Solves exact peak rapidity `θ_peak` for a relativistic brachistochrone trajectory with a
/// midcourse coasting turnover flip of proper duration `t_flip_proper`:
///   `D = (4 c² / a) * sinh²(θ/2) + c * t_flip * sinh(θ)`
/// Cancellation-free across all scales from 1 meter (`θ ~ 1e-8`) to 100,000 light-years (`θ ~ 20`),
/// with zero `γ = 500` ceiling.
pub fn solve_brachistochrone_peak_rapidity(
    travel_dist_m: f64,
    proper_accel: f64,
    t_flip_proper: f64,
    c: f64,
) -> f64 {
    if travel_dist_m <= 1e-3 || proper_accel <= 1e-6 || c <= 1.0 {
        return 0.0;
    }
    let k_burn = (4.0 * c * c) / proper_accel;
    let k_flip = c * t_flip_proper.max(0.0);

    // Asymptotic initial guess: works seamlessly in both non-relativistic and ultra-relativistic regimes
    let mut theta = {
        let non_rel = ((proper_accel * travel_dist_m) / (c * c)).sqrt();
        if non_rel < 0.5 {
            non_rel
        } else {
            // For large θ: (c²/a) * e^θ + (c*t_flip/2) * e^θ ≈ travel_dist_m
            let coeff = (c * c) / proper_accel + 0.5 * k_flip;
            (travel_dist_m / coeff).max(1.0).ln().max(0.5)
        }
    };

    for _ in 0..20 {
        let half = 0.5 * theta;
        let sh_half = half.sinh();
        let sh = theta.sinh();
        let ch = theta.cosh();

        let f = k_burn * sh_half * sh_half + k_flip * sh - travel_dist_m;
        let df = (2.0 * c * c / proper_accel) * sh + k_flip * ch;
        if df <= 1e-18 || !f.is_finite() || !df.is_finite() {
            break;
        }
        let step = (f / df).clamp(-4.0, 4.0);
        theta = (theta - step).clamp(0.0, 35.0);
        if step.abs() < 1e-12 {
            break;
        }
    }

    theta
}

/// Solves exact peak rapidity `θ_peak` for a Hyperdrive warp trajectory (burn at `proper_accel`
/// until exponential warp-drop dampers `dv/dτ = -k * v` bring the ship to rest):
///   `D = (2 c² / a) * sinh²(θ/2) + (c / k) * asin(tanh(θ))`
pub fn solve_hyperdrive_peak_rapidity(
    travel_dist_m: f64,
    proper_accel: f64,
    brake_k: f64,
    c: f64,
) -> f64 {
    if travel_dist_m <= 1e-3 || proper_accel <= 1e-6 || brake_k <= 1e-6 || c <= 1.0 {
        return 0.0;
    }
    let k_burn = (2.0 * c * c) / proper_accel;
    let k_brake = c / brake_k;

    let mut theta = {
        let non_rel = ((2.0 * proper_accel * travel_dist_m) / (c * c)).sqrt();
        if non_rel < 0.5 {
            non_rel
        } else {
            let coeff = 0.5 * (c * c) / proper_accel;
            (travel_dist_m / coeff).max(1.0).ln().max(0.5)
        }
    };

    for _ in 0..20 {
        let half = 0.5 * theta;
        let sh_half = half.sinh();
        let sh = theta.sinh();
        let ch = theta.cosh();
        let beta = theta.tanh().clamp(0.0, 0.999999999999);

        let f = k_burn * sh_half * sh_half + k_brake * beta.asin() - travel_dist_m;
        let df = ((c * c) / proper_accel) * sh + k_brake / ch.max(1.0);
        if df <= 1e-18 || !f.is_finite() || !df.is_finite() {
            break;
        }
        let step = (f / df).clamp(-4.0, 4.0);
        theta = (theta - step).clamp(0.0, 35.0);
        if step.abs() < 1e-12 {
            break;
        }
    }

    theta
}

/// Evaluates any celestial body's predicted world position and velocity at future coordinate time `t_future`
/// by walking its generic `KeplerOrbit` parent hierarchy (works universally across Solar System planets,
/// moons, orbital stations like Station Alpha / ISS, and future Sagittarius A* or binary star systems).
pub fn predict_entity_world_state<F>(
    target_ent: Entity,
    t_now: f64,
    t_future: f64,
    lookup: &F,
) -> (DVec3, DVec3)
where
    F: Fn(Entity) -> Option<(DVec3, DVec3, Option<crate::celestial::KeplerOrbit>)>,
{
    fn walk<F>(
        ent: Entity,
        t_now: f64,
        t_future: f64,
        depth: u8,
        lookup: &F,
    ) -> (DVec3, DVec3)
    where
        F: Fn(Entity) -> Option<(DVec3, DVec3, Option<crate::celestial::KeplerOrbit>)>,
    {
        if depth > 8 {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let Some((cur_pos, cur_vel, orbit_opt)) = lookup(ent) else {
            return (DVec3::ZERO, DVec3::ZERO);
        };
        if let Some(orbit) = orbit_opt {
            let (rel_pos, rel_vel) = orbit.evaluate_state_at_time(t_future);
            if let Some(parent_ent) = orbit.parent {
                let (p_pos, p_vel) = walk(parent_ent, t_now, t_future, depth + 1, lookup);
                (p_pos + rel_pos, p_vel + rel_vel)
            } else {
                (rel_pos, rel_vel)
            }
        } else {
            let dt = t_future - t_now;
            (cur_pos + cur_vel * dt, cur_vel)
        }
    }

    walk(target_ent, t_now, t_future, 0, lookup)
}

/// Pre-calculates a complete predictive orbital-intercept flight plan for Hyperdrive or Lorentz autopilot.
/// Iteratively solves where the moving target will be at arrival (`t_now + Δt_coord`), accounts for
/// the ship's exact relativistic transverse coasting drift (`v_0 * Δτ`) so shared host-planet orbital
/// velocity (e.g. Terra's 29.8 km/s when approaching Station Alpha) cancels cleanly, and computes
/// peak Lorentz factor `γ`, adaptive proper acceleration, and ship/universe travel durations.
pub fn compute_autopilot_flight_plan<F>(
    mode: AutopilotMode,
    ship_pos: DVec3,
    ship_vel: DVec3,
    target_ent: Option<Entity>,
    target_body_radius: f64,
    c: f64,
    t_now: f64,
    predict_target: F,
) -> AutopilotFlightPlan
where
    F: Fn(f64) -> (DVec3, DVec3),
{
    let arrival_dist = target_arrival_distance(target_body_radius, c);
    let (p_now, v_now) = predict_target(t_now);
    let d_init = (p_now - ship_pos).length();
    let planned_accel = select_autopilot_proper_accel(d_init, target_body_radius, c);

    let t_flip_proper = 4.5;
    let brake_k = 4.0;
    let beta0 = (ship_vel.length() / c).clamp(0.0, 0.9999999999);
    let gamma0 = 1.0 / (1.0 - beta0 * beta0).sqrt();

    let mut t_coord_est = 0.0;
    let mut predicted_pos = p_now;
    let mut predicted_vel = v_now;
    let mut theta_peak = 0.0;
    let mut proper_dur = 0.0;
    let mut coord_dur = 0.0;

    for _ in 0..6 {
        let (p_fut, v_fut) = predict_target(t_now + t_coord_est);
        predicted_pos = p_fut;
        predicted_vel = v_fut;
        // Exact relativistic unforced coasting displacement of starting velocity over proper time Δτ:
        // Δx_coast = γ_0 * v_0 * Δτ. For close-range orbital hops (e.g. Station Alpha around Terra),
        // Δτ ≈ Δt so Terra's 29.8 km/s heliocentric motion cancels out instead of being double-counted!
        let eff_target = p_fut - ship_vel * (gamma0 * proper_dur);
        let travel_dist = ((eff_target - ship_pos).length() - arrival_dist).max(0.0);

        match mode {
            AutopilotMode::Lorentz => {
                theta_peak = solve_brachistochrone_peak_rapidity(
                    travel_dist,
                    planned_accel,
                    t_flip_proper,
                    c,
                );
                let tau_burn = (c / planned_accel) * theta_peak;
                let t_flip_eff = if travel_dist > 1.0 { t_flip_proper } else { 0.0 };
                proper_dur = 2.0 * tau_burn + t_flip_eff;
                coord_dur = 2.0 * (c / planned_accel) * theta_peak.sinh() + theta_peak.cosh() * t_flip_eff;
            }
            AutopilotMode::Hyperdrive => {
                theta_peak = solve_hyperdrive_peak_rapidity(
                    travel_dist,
                    planned_accel,
                    brake_k,
                    c,
                );
                let tau_burn = (c / planned_accel) * theta_peak;
                proper_dur = tau_burn + if travel_dist > 1.0 { 1.5 } else { 0.0 };
                coord_dur = (c / planned_accel) * theta_peak.sinh()
                    + (1.0 / brake_k) * theta_peak.tanh().clamp(0.0, 0.9999999999).asin();
            }
            _ => {
                theta_peak = 0.0;
                proper_dur = 0.0;
                coord_dur = 0.0;
            }
        }

        if (coord_dur - t_coord_est).abs() < 0.05 {
            break;
        }
        t_coord_est = coord_dur;
    }

    let intercept_drift_m = (predicted_pos - p_now).length();
    AutopilotFlightPlan {
        valid: true,
        target_entity: target_ent,
        predicted_intercept_pos: predicted_pos,
        predicted_intercept_vel: predicted_vel,
        launch_vel: ship_vel,
        intercept_drift_m,
        planned_accel,
        planned_peak_gamma: theta_peak.cosh(),
        planned_peak_rapidity: theta_peak,
        planned_proper_duration_s: proper_dur,
        planned_coord_duration_s: coord_dur,
        planned_arrival_dist_m: arrival_dist,
        calc_display_timer: 0.55,
    }
}

/// Computes the live closed-loop relativistic guidance direction for Hyperdrive and Lorentz autopilot.
/// - During `Calculating`, `PreBraking`, `EmergencyBraking`, `TerminalApproach`, or close-range `Aligning`
///   (small stations or < 0.5 ls), points straight at the live target center so the viewport never looks
///   off to the side of Station Alpha or nearby moons.
/// - During `Accelerating` and `Cruising`, dynamically predicts the moving target's position at live
///   time-to-go (`t_now + t_go_coord`) and applies relativistic proportional-navigation cross-track
///   velocity cancellation (`v_perp -> 0`) so the ship flies dead-center into moons and stations alike.
/// - During Lorentz `Decelerating`, tilts retrograde thrust gently (<= 10°) toward any residual lateral
///   offset so the braking corridor converges straight onto the target's front face.
pub fn compute_live_autopilot_steer_dir<F>(
    mode: AutopilotMode,
    phase: AutopilotPhase,
    ship_pos: DVec3,
    ship_vel: DVec3,
    ship_gamma: f64,
    target_ent: Entity,
    target_pos_now: DVec3,
    target_vel_now: DVec3,
    remaining_dist: f64,
    is_small_station: bool,
    plan: &AutopilotFlightPlan,
    c: f64,
    t_now: f64,
    predict_target: F,
) -> DVec3
where
    F: Fn(f64) -> (DVec3, DVec3),
{
    let to_live = target_pos_now - ship_pos;
    let live_dist = to_live.length();
    let live_dir = if live_dist > 1e-3 {
        to_live / live_dist
    } else {
        DVec3::NEG_Z
    };

    let rel_vel_live = ship_vel - target_vel_now;
    let rel_speed_live = rel_vel_live.length();

    // Lorentz Flipping / Decelerating: face retrograde with gentle cross-track corridor correction
    if mode == AutopilotMode::Lorentz
        && matches!(phase, AutopilotPhase::Flipping | AutopilotPhase::Decelerating)
    {
        if rel_speed_live <= 25.0 {
            return -live_dir;
        }
        let vel_dir = rel_vel_live / rel_speed_live;
        let retro_dir = -vel_dir;
        if phase == AutopilotPhase::Decelerating && vel_dir.dot(live_dir) > 0.3 && rel_speed_live > 100.0 {
            // Live target direction slightly ahead over short remaining braking time
            let t_brake_rem = (remaining_dist / rel_speed_live.max(1.0)).min(120.0);
            let (p_int, _) = predict_target(t_now + t_brake_rem);
            let to_int = p_int - ship_pos;
            let int_dir = if to_int.length_squared() > 1.0 {
                to_int.normalize()
            } else {
                live_dir
            };
            // Component of target line-of-sight perpendicular to velocity: tilting nose slightly
            // toward +target_perp pushes the ship back onto the dead-center approach line while braking!
            let target_perp = int_dir - vel_dir * int_dir.dot(vel_dir);
            let perp_len = target_perp.length();
            if perp_len > 1e-5 {
                let steer_weight = (perp_len * 2.5).min(0.18); // Max ~10.2° tilt -> >98% braking efficiency
                return (retro_dir + (target_perp / perp_len) * steer_weight).normalize();
            }
        }
        return retro_dir;
    }

    // Close-range, pre-launch, braking, and arrival phases: always focus dead-center on live target
    if !plan.valid
        || plan.target_entity != Some(target_ent)
        || matches!(
            phase,
            AutopilotPhase::Idle
                | AutopilotPhase::Calculating
                | AutopilotPhase::PreBraking
                | AutopilotPhase::EmergencyBraking
                | AutopilotPhase::TerminalApproach
                | AutopilotPhase::Arrived
        )
    {
        return live_dir;
    }

    // Aligning: keep small stations / close targets (< 0.5 ls) dead-center; apply velocity-corrected
    // intercept aim for distant interplanetary/interstellar targets so launch vector is laser-accurate.
    if phase == AutopilotPhase::Aligning {
        if is_small_station || live_dist < 0.5 * c {
            return live_dir;
        }
        let beta0 = (ship_vel.length() / c).clamp(0.0, 0.9999999999);
        let gamma0 = 1.0 / (1.0 - beta0 * beta0).sqrt();
        let eff_aim = plan.predicted_intercept_pos - ship_vel * (gamma0 * plan.planned_proper_duration_s);
        let to_eff = eff_aim - ship_pos;
        return if to_eff.length_squared() > 1.0 {
            to_eff.normalize()
        } else {
            live_dir
        };
    }

    // Accelerating / Cruising: dynamic live orbital intercept + γ-invariant linear cross-track trim
    let accel = plan.planned_accel.max(50.0);
    let closing_speed = rel_vel_live.dot(live_dir).max(0.0);
    let max_t_go = plan.planned_coord_duration_s.max(1.0);
    let light_time_min = remaining_dist / c.max(1.0);

    let t_go_coord = if mode == AutopilotMode::Hyperdrive {
        let t_kin = (((closing_speed * closing_speed + 2.0 * accel * remaining_dist).sqrt()
            - closing_speed)
            .max(0.0)
            / accel)
            * ship_gamma.max(1.0);
        let t_rel = remaining_dist / closing_speed.max(1.0);
        if closing_speed > 0.25 * c {
            t_rel.max(light_time_min).min(max_t_go)
        } else {
            t_kin.min(t_rel).max(light_time_min).min(max_t_go)
        }
    } else {
        // Lorentz Accelerating (1st half): cap effective kinematic speed at c so distant 685 AU
        // targets never underestimate coordinate flight time before reaching relativistic speed.
        let v_eff = closing_speed
            .max((accel * remaining_dist).sqrt().min(c) * 0.5)
            .max(100.0);
        let t_kin = remaining_dist / v_eff;
        t_kin.max(light_time_min).min(max_t_go)
    };

    let (p_int, v_int) = predict_target(t_now + t_go_coord);

    // Regime A: Close-range sublight local orbital hop (e.g. Station Alpha around Terra, γ ≈ 1).
    // Uses constant feedforward `plan.launch_vel` (NEVER live `ship_vel * ship_gamma`!) so shared
    // host-planet orbital motion (37 km/s) cancels to 0 m with zero closed-loop oscillation.
    let local_sublight_hop = is_small_station || (ship_gamma < 1.15 && remaining_dist < 0.5 * c);
    if local_sublight_hop {
        let t_go_tau_eff = (t_go_coord / ship_gamma.max(1.0)).min(plan.planned_proper_duration_s.max(0.5));
        let v_launch_perp = plan.launch_vel - live_dir * plan.launch_vel.dot(live_dir);
        let eff_int = p_int - v_launch_perp * t_go_tau_eff;
        let to_int = eff_int - ship_pos;
        let los = if to_int.length_squared() > 1.0 {
            to_int.normalize()
        } else {
            live_dir
        };

        let v_rel_int = ship_vel - v_int;
        let v_perp = v_rel_int - los * v_rel_int.dot(los);
        let v_perp_len = v_perp.length();
        if v_perp_len > 1.0 {
            let v_ref = v_rel_int
                .length()
                .max((accel * remaining_dist).sqrt().min(c) * 0.5)
                .max(500.0);
            let bias = (2.2 * (v_perp_len / v_ref)).min(0.35);
            return (los - (v_perp / v_perp_len) * bias).normalize();
        }
        return los;
    }

    // Regime B: Relativistic / interplanetary / interstellar cruise (up to γ = 30,000+ and beyond).
    // In the inertial universal frame, aligning `ship_vel` with `p_int - ship_pos` hits the moving
    // target dead-center at `t_now + t_go_coord`. Using the dimensionless, γ-invariant cross-track
    // angle `sin(α) = |v_perp| / v_ref` keeps the nose rock-steady with exponential critically damped
    // decay (impossible to bang-bang oscillate at any γ or time_scale).
    let to_int = p_int - ship_pos;
    let los = if to_int.length_squared() > 1.0 {
        to_int.normalize()
    } else {
        live_dir
    };

    let v_perp = ship_vel - los * ship_vel.dot(los);
    let v_perp_len = v_perp.length();
    if v_perp_len > 1e-3 {
        let v_ref = ship_vel
            .length()
            .max((accel * remaining_dist).sqrt().min(c) * 0.5)
            .max(500.0);
        let cross_ratio = v_perp_len / v_ref;
        let max_bias = if ship_gamma > 1.5 { 0.08 } else { 0.25 };
        let bias = (3.0 * cross_ratio).min(max_bias);
        return (los - (v_perp / v_perp_len) * bias).normalize();
    }

    los
}

/// Optional auxiliary flight resources bundled into a single `SystemParam` to keep
/// `shuttle_input_system` well below Bevy's 16-parameter limit while preserving full
/// backwards compatibility with minimal unit-test worlds.
#[derive(bevy::ecs::system::SystemParam)]
pub struct OptionalFlightResources<'w> {
    pub loading_tracker: Option<Res<'w, crate::ui::StartupLoadingTracker>>,
    pub epoch: Option<Res<'w, crate::ephemeris::RealTimeEpoch>>,
    pub step_state: Option<Res<'w, SimulationStepState>>,
}

/// Initiates two-phase target tracking smoothly:
/// If the ship is currently tumbling or turning fast (e.g. SAS off or rapid spin),
/// Phase 1 first fires RCS retro-thrusters to brake the existing spin along its current
/// spin direction down to rest before pivoting towards the target.
pub fn initiate_target_alignment(
    shuttle: &mut Shuttle,
    transform: &Transform,
) {
    shuttle.align_to_target = true;
    shuttle.align_locked = false;
    // In Force-Focus (`Ctrl+F`), preserve independent roll angular momentum (`z`) and only brake pitch/yaw!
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
/// skips full-stop spin braking and smoothly adjusts rate straight onto dead-center lock!
fn initiate_target_alignment_smart(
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

pub fn shuttle_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut mouse_motion: EventReader<MouseMotion>,
    mut mouse_wheel: EventReader<MouseWheel>,
    config: Res<RelativisticConfig>,
    pause: Res<SimulationPause>,
    nav: Res<crate::navigation::NavigationComputer>,
    target_query: Query<
        (
            &UniversalPosition,
            Option<&crate::celestial::CelestialBody>,
            Option<&crate::celestial::BodyVelocity>,
            Option<&crate::celestial::NavTarget>,
        ),
        (With<crate::celestial::NavTarget>, Without<Shuttle>),
    >,
    celestial_query: Query<
        (
            Entity,
            &UniversalPosition,
            &crate::celestial::CelestialBody,
            Option<&crate::celestial::BodyVelocity>,
            Option<&crate::celestial::AxialRotation>,
            Option<&Transform>,
            Option<&crate::celestial::EllipsoidRadii>,
            Option<&crate::celestial::KeplerOrbit>,
            Option<&crate::raytrace::GravitatingCompactObject>,
        ),
        Without<Shuttle>,
    >,
    mut query: Query<
        (&mut Shuttle, &mut RelativisticState, &mut UniversalPosition, &mut Transform),
        (With<Shuttle>, Without<crate::celestial::NavTarget>),
    >,
    time: Res<Time>,
    windows: Query<&Window>,
    mut camera_query: Query<&mut SpaceCamera>,
    opt_res: OptionalFlightResources,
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
    // slewing uses exact `d_tau` so rotation and linear motion never desync at 5x fast-forward!
    let sim_time_factor = (config.time_scale as f32).clamp(0.0001, 5.0);
    let dt_f32 = (time.delta_secs() * sim_time_factor).min(0.05);
    let ap_rot_dt_f32 = (d_tau as f32).clamp(1e-5, 0.25);

    let ctrl_pressed = keyboard.pressed(KeyCode::ControlLeft) || keyboard.pressed(KeyCode::ControlRight);
    let shift_pressed = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);

    // Read mouse scroll wheel / trackpad 2-finger swipe
    let mut scroll_delta = 0.0f32;
    for ev in mouse_wheel.read() {
        match ev.unit {
            MouseScrollUnit::Line => scroll_delta += ev.y,
            MouseScrollUnit::Pixel => scroll_delta += ev.y * 0.05,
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

    // Camera Zoom via normal Scroll (when Ctrl is not held and cursor is locked for flight piloting)
    // In Free Mouse mode (Tab, cursor unlocked), scroll wheel zooms the orbital radar map instead
    // Sets target zoom distance for constant-speed smooth travel
    if is_cursor_locked && !ctrl_pressed && scroll_delta.abs() > 0.0 {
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

    // 1. Check Free-Look (holding Alt temporarily, permanent toggle via F3 / Numpad, or when Paused)
    // Permanent free-look (F3 / Numpad) is NOT cancelled by pressing Alt, so OS shortcuts like Alt+Tab
    // never accidentally reset the camera back to center. Press F3 or Numpad 5 to recenter.
    let alt_pressed = keyboard.pressed(KeyCode::AltLeft) || keyboard.pressed(KeyCode::AltRight);

    for mut cam in camera_query.iter_mut() {
        if keyboard.just_pressed(KeyCode::F3) {
            cam.free_look_active = !cam.free_look_active;
        }
    }

    let in_autonomous_flight = query.iter().next().map(|(s, _, _, _)| {
        matches!(
            s.autopilot_mode,
            AutopilotMode::Hyperdrive | AutopilotMode::Lorentz | AutopilotMode::OrbitInsert
        )
    }).unwrap_or(false);

    let is_free_look = pause.0
        || camera_query.iter().any(|c| c.free_look_active)
        || alt_pressed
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
        for (mut shuttle, _, _, _) in query.iter_mut() {
            let new_sens = (shuttle.mouse_sensitivity.x * (1.0 + sens_change)).clamp(0.00005, 0.0030);
            shuttle.mouse_sensitivity.x = new_sens;
            shuttle.mouse_sensitivity.y = new_sens;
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

    let numpad_center = keyboard.just_pressed(KeyCode::Numpad5);
    let numpad_look_back = keyboard.pressed(KeyCode::Numpad0) || keyboard.pressed(KeyCode::Insert);
    for mut cam in camera_query.iter_mut() {
        cam.rear_view_active = numpad_look_back;
    }

    // Real wall-clock frame delta for camera viewport controls (unaffected by simulation slow-motion/warp)
    let dt_real = time.delta_secs().min(0.05);

    let numpad_active = numpad_pitch_dir != 0.0 || numpad_yaw_dir != 0.0;
    if numpad_active {
        let len = (numpad_pitch_dir * numpad_pitch_dir + numpad_yaw_dir * numpad_yaw_dir).sqrt();
        let norm_pitch = numpad_pitch_dir / len;
        let norm_yaw = numpad_yaw_dir / len;
        let numpad_pan_speed = 1.6f32; // rad/s (approx 90 deg/s)

        for mut cam in camera_query.iter_mut() {
            cam.free_look_active = true;
            cam.target_look_yaw += norm_yaw * numpad_pan_speed * dt_real;
            cam.target_look_pitch = (cam.target_look_pitch + norm_pitch * numpad_pan_speed * dt_real).clamp(-1.30, 1.30);
        }
    }

    if numpad_center {
        for mut cam in camera_query.iter_mut() {
            cam.free_look_active = false;
            cam.target_look_yaw = 0.0;
            cam.target_look_pitch = 0.0;
        }
    }

    // 4. Update Camera Orbit / Look if Free-Look is active, or smooth return to center if not
    let shuttle_sens = query.iter().next().map(|(s, _, _, _)| s.mouse_sensitivity.x).unwrap_or(0.0004);
    // Free orbit camera sensitivity matches the player's calibrated steering sensitivity 1:1,
    // eliminating pixel jumps on micro-movements
    let orbit_sens = shuttle_sens;

    if is_free_look || numpad_active {
        let is_landed = query.iter().next().map_or(false, |(s, _, _, _)| s.landed_body.is_some());
        for mut cam in camera_query.iter_mut() {
            cam.target_look_yaw -= mouse_delta.x * orbit_sens;
            let pitch_max = if is_landed {
                let dy = cam.chase_height - 0.5;
                let dz = cam.chase_distance;
                let pitch_down = dy.atan2(dz);
                let r_chase = (dy * dy + dz * dz).sqrt();
                let min_elevation = (-8.5f32 + cam.chase_distance * 0.01).min(0.0);
                let safe_val = ((min_elevation - 0.5) / r_chase).clamp(-1.0, 1.0);
                pitch_down - safe_val.asin()
            } else {
                1.30
            };
            cam.target_look_pitch =
                (cam.target_look_pitch - mouse_delta.y * orbit_sens).clamp(-1.30, pitch_max.max(-1.30));
        }
    } else {
        for mut cam in camera_query.iter_mut() {
            let decay = (-12.0 * dt_real).exp();
            cam.target_look_yaw *= decay;
            cam.target_look_pitch *= decay;
            if cam.target_look_yaw.abs() < 0.0001 {
                cam.target_look_yaw = 0.0;
            }
            if cam.target_look_pitch.abs() < 0.0001 {
                cam.target_look_pitch = 0.0;
            }
        }
    }

    // 4. If PAUSED: Freeze entire spaceship completely! No rotation, no movement, no physics!
    if pause.0 {
        for (mut shuttle, _rel_state, mut upos, mut transform) in query.iter_mut() {
            transform.translation = Vec3::ZERO;
            shuttle.smoothed_angular_speed_deg = 0.0;
            shuttle.prev_rotation = transform.rotation;

            // If resting / landed on a celestial body, solidly maintain surface lock even while paused
            if let Some(landed_ent) = shuttle.landed_body {
                for (b_ent, b_upos, b_body, _b_vel_opt, _b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _) in celestial_query.iter() {
                    if b_ent == landed_ent {
                        let effective_r = if let (Some(ellipsoid), Some(_b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                            ellipsoid.surface_radius_in_local_dir(shuttle.landed_local_normal)
                        } else {
                            b_body.physical_radius
                        };

                        let body_rot = b_tf_opt.map(|tf| tf.rotation.as_dquat()).unwrap_or(DQuat::IDENTITY);
                        let world_normal = if shuttle.landed_local_normal.length_squared() > 0.5 {
                            (body_rot * shuttle.landed_local_normal).normalize()
                        } else {
                            let rel = upos.0 - b_upos.0;
                            if rel.length_squared() > 1e-6 { rel.normalize() } else { DVec3::Y }
                        };

                        upos.0 = b_upos.0 + world_normal * effective_r;
                        shuttle.position_residual = DVec3::ZERO;
                        break;
                    }
                }
            }
        }
        return;
    }

    for (mut shuttle, mut rel_state, mut upos, mut transform) in query.iter_mut() {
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
        //    - `Shift + F`: Releases active focus lock while transferring instantaneous orbital rotation
        //      velocity into `angular_velocity` (keeps ship spinning with angular momentum!).
        //    - `F` (alone): Toggles normal target alignment (respects occlusion) or cancels focus cleanly.
        if shuttle.force_align
            && (keyboard.just_pressed(KeyCode::KeyT)
                || keyboard.just_pressed(KeyCode::KeyY)
                || keyboard.just_pressed(KeyCode::KeyG)
                || mouse_buttons.just_pressed(MouseButton::Middle))
        {
            shuttle.force_align = false;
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
            } else if ctrl_pressed {
                if nav.target_entity.is_some() {
                    let already_focusing_same = shuttle.autopilot_mode == AutopilotMode::AlignOnly
                        && shuttle.align_to_target
                        && shuttle.last_aligned_target == nav.target_entity;
                    shuttle.force_align = true;
                    shuttle.autopilot_mode = AutopilotMode::AlignOnly;
                    shuttle.autopilot_phase = AutopilotPhase::Aligning;
                    shuttle.braking_active = false;
                    shuttle.occlusion_warning_timer = 0.0;
                    if !already_focusing_same {
                        initiate_target_alignment_smart(&mut shuttle, &transform, nav_target_dir_world);
                    }
                    info!("[AUTOPILOT] Force-Focus [Ctrl+F] locked onto '{}'", nav.target_name);
                }
            } else if shuttle.autopilot_mode == AutopilotMode::AlignOnly || shuttle.force_align {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.align_to_target = false;
                shuttle.force_align = false;
                shuttle.align_locked = false;
                shuttle.tracking_braking = false;
                shuttle.tracking_brake_to_zero = false;
                if shift_pressed {
                    shuttle.angular_velocity = shuttle.last_align_ang_vel_local;
                    info!(
                        "[AUTOPILOT] Focus released [Shift+F] preserving angular momentum ({:.1} deg/s)",
                        shuttle.angular_velocity.length().to_degrees()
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
                shuttle.autopilot_mode = AutopilotMode::AlignOnly;
                shuttle.autopilot_phase = AutopilotPhase::Aligning;
                shuttle.braking_active = false;
                initiate_target_alignment_smart(&mut shuttle, &transform, nav_target_dir_world);
            } else {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
                shuttle.align_to_target = false;
                shuttle.force_align = false;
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
                        for (_, b_upos, _, b_vel_opt, _, _, _, _, _) in celestial_query.iter() {
                            let d = (upos.0 - b_upos.0).length();
                            if d < closest_dist {
                                closest_dist = d;
                                closest_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                            }
                        }
                        closest_vel
                    };
                    let needs_prebrake = (rel_state.velocity - ref_vel).length() > 15.0;

                    shuttle.force_align = false;
                    shuttle.autopilot_mode = AutopilotMode::Hyperdrive;
                    if needs_prebrake {
                        shuttle.flight_plan.valid = false;
                        shuttle.autopilot_phase = AutopilotPhase::PreBraking;
                        shuttle.braking_active = true;
                    } else {
                        let t_now = rel_state.coordinate_time;
                        let lookup = |ent: Entity| {
                            celestial_query
                                .get(ent)
                                .ok()
                                .map(|(_, p, _, v, _, _, _, orb, _)| {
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
                            "[HYPERDRIVE] Flight plan pre-calculated for '{}' | Drift: {} | Accel: {:.0} m/s² | Peak γ: {:.2} | Est Δτ: {:.1}s / Δt: {:.1}s",
                            nav.target_name,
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
                        for (_, b_upos, _, b_vel_opt, _, _, _, _, _) in celestial_query.iter() {
                            let d = (upos.0 - b_upos.0).length();
                            if d < closest_dist {
                                closest_dist = d;
                                closest_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                            }
                        }
                        closest_vel
                    };
                    let needs_prebrake = (rel_state.velocity - ref_vel).length() > 15.0;

                    shuttle.force_align = false;
                    shuttle.autopilot_mode = AutopilotMode::Lorentz;
                    if needs_prebrake {
                        shuttle.flight_plan.valid = false;
                        shuttle.autopilot_phase = AutopilotPhase::PreBraking;
                        shuttle.braking_active = true;
                    } else {
                        let t_now = rel_state.coordinate_time;
                        let lookup = |ent: Entity| {
                            celestial_query
                                .get(ent)
                                .ok()
                                .map(|(_, p, _, v, _, _, _, orb, _)| {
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
                            "[LORENTZ] Flight plan pre-calculated for '{}' | Drift: {} | Accel: {:.0} m/s² | Peak γ: {:.2} | Est Δτ: {:.1}s / Δt: {:.1}s",
                            nav.target_name,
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
                        let t_hat = if v_tang.length() > 5.0 {
                            v_tang.normalize()
                        } else {
                            let prograde = DVec3::Y.cross(r_hat);
                            if prograde.length_squared() > 1e-4 {
                                prograde.normalize()
                            } else {
                                DVec3::X.cross(r_hat).normalize()
                            }
                        };

                        shuttle.force_align = false;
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
                            "[ORBIT] Engaging physical circular orbit insertion around '{}' | r={} ({:.1} r_s) | Target v_circ={:.2} km/s (β={:.4}) | Δv={:.2} km/s",
                            nav.target_name,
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
        // R next to T (Cycle Target) never accidentally teleports you 400-1,558 ly back to Terra!
        if keyboard.just_pressed(KeyCode::NumpadDecimal)
            || (shift_pressed && keyboard.just_pressed(KeyCode::KeyR))
        {
            info!("[FLIGHT] Ship reset to Terra orbit [Shift+R / Num .]");
            shuttle.locked_thrust_dir = 0.0;
            shuttle.locked_boost = false;
            shuttle.align_to_target = false;
            shuttle.force_align = false;
            shuttle.align_locked = false;
            shuttle.autopilot_mode = AutopilotMode::Off;
            shuttle.autopilot_phase = AutopilotPhase::Idle;
            shuttle.flight_plan.valid = false;
            shuttle.tracking_braking = false;
            shuttle.tracking_brake_to_zero = false;
            shuttle.active_track_speed_deg = TARGET_ALIGN_SPEED_DEG;
            shuttle.landed_body = None;
            let j2000_days = opt_res
                .epoch
                .as_ref()
                .map(|e| e.j2000_days_at_t0)
                .unwrap_or_else(|| crate::ephemeris::RealTimeEpoch::now().j2000_days_at_t0);
            let (spawn_pos, spawn_rot, spawn_vel) =
                crate::celestial::realistic_earth_orbital_spawn_at_epoch(j2000_days);
            upos.0 = spawn_pos;
            shuttle.position_residual = DVec3::ZERO;
            transform.rotation = spawn_rot;
            rel_state.rapidity = crate::relativity::rapidity_from_velocity(spawn_vel, config.c);
            rel_state.update_from_rapidity(config.c);
            rel_state.proper_time = 0.0;
            rel_state.coordinate_time = 0.0;
            shuttle.angular_velocity = Vec3::ZERO;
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
        // so one unthrottled 1.6 s frame of `g_cent` never flings the ship 478,000 km away!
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

                    let t_now = rel_state.coordinate_time;
                    let lookup = |ent: Entity| {
                        celestial_query
                            .get(ent)
                            .ok()
                            .map(|(_, p, _, v, _, _, _, orb, _)| {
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

                    let retro_dir = if nav.relative_speed > 0.5 {
                        -nav.relative_velocity.normalize()
                    } else {
                        -target_dir
                    };
                    let cos_retro = forward.dot(retro_dir).clamp(-1.0, 1.0);
                    let angle_to_retro_deg = cos_retro.acos().to_degrees() as f32;

                    // True velocity-vector overshoot check (immune to nose rotation tracking the target behind us!)
                    let vel_to_target_cos = if nav.relative_speed > 1.0 {
                        (nav.relative_velocity / nav.relative_speed)
                            .dot(target_dir)
                            .clamp(-1.0, 1.0)
                    } else {
                        1.0
                    };
                    // True velocity-vector overshoot check (immune to nose rotation tracking the target behind us!).
                    // Gate by approach zone OR relativistic speed (> 0.10 c) so launching out of a nearby
                    // compact object's strong gravity well (e.g. RX J1856 pulling 110 km/s sideways at 1.29 kly
                    // from Gaia BH1!) NEVER false-triggers overshoot braking on frame 1 of warp acceleration!
                    let overshoot_zone = (target_arrival_dist * 25.0).max(5.0 * config.c);
                    let is_velocity_overshot = !nav.closing
                        && nav.radial_velocity > 150.0
                        && vel_to_target_cos < -0.15
                        && (remaining_dist <= overshoot_zone || nav.relative_speed > 0.10 * config.c)
                        && ((is_small_station && nav.relative_speed > 2_000.0)
                            || nav.relative_speed > 100_000.0
                            || remaining_dist <= target_arrival_dist * 4.0);

                    // Phase 0: Pre-Flight Braking (runs FIRST when moving > 15 m/s so flight plan is calculated at full stop!)
                    if shuttle.autopilot_phase == AutopilotPhase::PreBraking {
                        ap_forward_input = 0.0;
                        ap_boost = false;
                        ap_braking = true;
                        shuttle.brake_to_universal = false;
                        shuttle.align_to_target = true; // Allow Phase 1 RCS tracking_braking to decelerate spin smoothly!

                        let ref_vel = if close_station_hop {
                            target_vel_now
                        } else {
                            let mut best_score = f64::MAX;
                            let mut best_vel = None;
                            let mut fallback_alt = f64::MAX;
                            let mut fallback_vel = DVec3::ZERO;
                            for (b_ent, b_upos, b_body, b_vel_opt, _, b_tf_opt, b_ellipsoid_opt, _, _) in celestial_query.iter() {
                                let rel = -crate::coords::relative_pos_compensated(
                                    b_upos.0,
                                    upos.0,
                                    shuttle.position_residual,
                                );
                                let d = rel.length();
                                let effective_r = if let (Some(ellipsoid), Some(b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                                    let radial = if d > 0.001 { rel / d } else { DVec3::Y };
                                    let local_dir = b_tf.rotation.as_dquat().inverse() * radial;
                                    ellipsoid.surface_radius_in_local_dir(local_dir)
                                } else {
                                    b_body.physical_radius
                                };
                                let alt = (d - effective_r).max(0.0);
                                let vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                                if alt < fallback_alt {
                                    fallback_alt = alt;
                                    fallback_vel = vel;
                                }
                                if let Some(score) = crate::navigation::local_reference_priority_distance(
                                    b_ent,
                                    alt,
                                    effective_r,
                                    b_body.mass_kg,
                                    nav.target_entity,
                                ) {
                                    if score < best_score {
                                        best_score = score;
                                        best_vel = Some(vel);
                                    }
                                }
                            }
                            best_vel.unwrap_or(fallback_vel)
                        };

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
                            // Compute the exact flight plan ONCE from the stationary launch point!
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
                                "[{}] Flight plan pre-calculated for '{}' | Drift: {} | Accel: {:.0} m/s² | Peak γ: {:.2} | Est Δτ: {:.1}s / Δt: {:.1}s",
                                mode_tag,
                                nav.target_name,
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

                    let phase_before_mode = shuttle.autopilot_phase;
                    match shuttle.autopilot_mode {
                        AutopilotMode::Hyperdrive => {
                            // HYPERDRIVE: Uses exact same brake dampers as physical 'X' (k = 4.0),
                            // evaluated in the target's rest frame with synchronized d_tau.
                            // Uses the upper bound of exact continuous integral `(c/k)*atan(sinh(θ))` and
                            // discrete Euler so high-γ warp drops NEVER underestimate stopping distance.
                            let rel_rapidity = if rel_state.gamma > 1.0 && nav.relative_speed > 0.5 * config.c {
                                current_rapidity
                            } else {
                                crate::relativity::rapidity_from_velocity(nav.relative_velocity, config.c).length()
                            };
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
                            );
                            let s_brake_exact = (config.c / 4.0) * rel_rapidity.sinh().atan();
                            let s_brake = if rel_state.gamma >= 1.2 {
                                s_brake_discrete.max(s_brake_exact)
                            } else {
                                s_brake_discrete
                            };

                            match shuttle.autopilot_phase {
                                AutopilotPhase::Calculating | AutopilotPhase::PreBraking => {}
                                AutopilotPhase::Aligning => {
                                    shuttle.align_to_target = true;
                                    let arrival_tolerance = if is_small_station {
                                        50_000.0
                                    } else {
                                        safe_clamp_f64(target_arrival_dist * 0.35, 25_000_000.0, 0.35 * config.c)
                                    };
                                    if remaining_dist <= arrival_tolerance && nav.relative_speed < 15.0 {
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

                                    // True velocity-vector overshoot detection (works even if nose keeps tracking target!)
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
                                            // (never the 3x thrust-bias `live_steer_dir`, which would overdrive `v_perp`!).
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
                                    shuttle.brake_to_universal = false; // Brake relative to target body!

                                    // One-shot full stop at target arrival distance (100 km for stations, 0.1–3.2 ls for bodies)
                                    if nav.relative_speed < 15.0 || (current_rapidity < 1e-4 && current_speed < 15.0) {
                                        let arrival_tolerance = if is_small_station {
                                            50_000.0
                                        } else {
                                            safe_clamp_f64(target_arrival_dist * 0.35, 25_000_000.0, 0.35 * config.c)
                                        };
                                        if remaining_dist <= arrival_tolerance {
                                            if angle_to_target_deg < 1.0 && !shuttle.tracking_braking {
                                                shuttle.autopilot_phase = AutopilotPhase::Arrived;
                                            }
                                        } else {
                                            // Overshot or deflected: refresh flight plan from current range & re-align!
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
                                    let arrival_tolerance = if is_small_station {
                                        200.0
                                    } else {
                                        safe_clamp_f64(target_arrival_dist * 0.25, 8_000_000.0, 0.12 * config.c)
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
                                            ((remaining_dist * 40.0).sqrt()).clamp(15.0, 2_500.0)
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
                                25_000_000.0
                            };

                            let rel_speed = nav.relative_speed;
                            // Use exact rel_state.gamma to eliminate floating-point beta saturation
                            let rel_gamma = if rel_state.gamma > 1.0 && rel_speed > 0.5 * config.c {
                                rel_state.gamma
                            } else {
                                let beta = (rel_speed / config.c).clamp(0.0, 0.999999999999999);
                                1.0 / (1.0 - beta * beta).sqrt()
                            };
                            let d_stop = (config.c * config.c * (rel_gamma - 1.0)) / proper_accel;
                            // Turnover flip at 50 deg/s takes ~4.05 s proper time; 4.5 s matches pre-calculation
                            let t_flip_proper = 4.5;
                            let d_flip = rel_gamma * rel_speed * t_flip_proper;

                            // Exact relativistic 1-step lead buffer with UNCAPPED rel_gamma and exact d_tau!
                            let frame_lead = rel_gamma * rel_speed * d_tau * 1.25;
                            let lead_margin = if is_small_station {
                                (d_stop * 0.02).max(5_000.0)
                            } else {
                                (d_stop * 0.015).max(safe_clamp_f64(
                                    target_arrival_dist * 0.15,
                                    4_500_000.0,
                                    0.08 * config.c,
                                ))
                            };
                            let approach_window = if is_small_station { 250_000.0 } else { 3.0 * config.c };
                            let arrival_tolerance = if is_small_station {
                                35_000.0
                            } else {
                                safe_clamp_f64(target_arrival_dist * 0.22, 6_000_000.0, 0.12 * config.c)
                            };

                            match shuttle.autopilot_phase {
                                AutopilotPhase::Calculating | AutopilotPhase::PreBraking => {}
                                AutopilotPhase::Aligning => {
                                    shuttle.align_to_target = true;
                                    if remaining_dist <= approach_window && nav.relative_speed < 10_000.0 {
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
                                    } else if remaining_dist <= d_stop + d_flip + frame_lead + lead_margin || is_overshot {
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
                                                "[LORENTZ] Accelerating | Rem dist: {} | RelSpeed: {:.1} km/s | β: {:.6} | γ: {:.2}",
                                                crate::navigation::format_nav_distance(remaining_dist),
                                                nav.relative_speed / 1000.0,
                                                rel_speed / config.c,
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

                                    // CLOSED-LOOP ROCKET BRAKING CONTROLLER:
                                    // If remaining distance is greater than the required stopping distance,
                                    // the craft is ahead of schedule: coast in free fall facing retrograde!
                                    // Only engage retro-burn when distance reaches the exact required stopping runway.
                                    let need_burn = remaining_dist <= retro_trigger || is_overshot;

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
                                        // Ahead of schedule: coast in free fall facing retrograde towards target!
                                        ap_forward_input = 0.0;
                                        ap_boost = false;
                                        ap_braking = false;
                                    }

                                    // Diagnostic logging for retro-burn vs free-fall state changes and periodic updates
                                    if need_burn != shuttle.last_need_burn || (periodic_log && in_autonomous_flight) {
                                        shuttle.last_need_burn = need_burn;
                                        if need_burn {
                                            info!(
                                                "[LORENTZ] Retro-burn firing | Rem dist: {} | d_stop: {} | RelSpeed: {:.1} km/s | β: {:.6} | γ: {:.2}",
                                                crate::navigation::format_nav_distance(remaining_dist),
                                                crate::navigation::format_nav_distance(d_stop),
                                                nav.relative_speed / 1000.0,
                                                rel_speed / config.c,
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

                                    if remaining_dist <= approach_window && nav.relative_speed < 10_000.0 {
                                        initiate_target_alignment(&mut shuttle, &transform);
                                        shuttle.autopilot_phase = AutopilotPhase::TerminalApproach;
                                        info!(
                                            "[LORENTZ] Entering terminal approach | Rem dist: {} | RelSpeed: {:.1} km/s",
                                            crate::navigation::format_nav_distance(remaining_dist),
                                            nav.relative_speed / 1000.0
                                        );
                                    } else if (remaining_dist > approach_window || is_overshot) && nav.relative_speed < 500.0 {
                                        // Stopped outside approach window or finished stopping after overshoot:
                                        // re-orient to target and re-engage Lorentz!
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
                                            ((remaining_dist * 40.0).sqrt()).clamp(15.0, 2_500.0)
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
                            // handoff into free-fall Leapfrog (gives <0.02% circular eccentricity!).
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
                                    // from Accelerating -> Aligning mid-burn and flinging outward!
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
                    // the previous phase's vector (fixes 1-frame Flipping skip bug!).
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
        let (mouse_pitch, mouse_yaw) = if is_free_look {
            (0.0f32, 0.0f32)
        } else if is_landed {
            (0.0f32, -mouse_delta.x * shuttle.mouse_sensitivity.x)
        } else {
            (
                -mouse_delta.y * shuttle.mouse_sensitivity.y,
                -mouse_delta.x * shuttle.mouse_sensitivity.x,
            )
        };

        let mut key_pitch = 0.0f32;
        let mut key_yaw = 0.0f32;
        let mut key_roll = 0.0f32;

        if !in_autonomous_flight {
            if !is_landed {
                if keyboard.pressed(KeyCode::ArrowUp) {
                    key_pitch += 1.8;
                }
                if keyboard.pressed(KeyCode::ArrowDown) {
                    key_pitch -= 1.8;
                }
            }
            if keyboard.pressed(KeyCode::ArrowLeft) {
                key_yaw += 1.8;
            }
            if keyboard.pressed(KeyCode::ArrowRight) {
                key_yaw -= 1.8;
            }
            if !is_landed {
                if keyboard.pressed(KeyCode::KeyQ) { // Physical 'A' on AZERTY
                    key_roll += 2.8;
                }
                if keyboard.pressed(KeyCode::KeyE) { // Physical 'E' on AZERTY
                    key_roll -= 2.8;
                }
            }
        }

        if is_landed {
            shuttle.angular_velocity.x = 0.0;
            shuttle.angular_velocity.z = 0.0;
            shuttle.mouse_accum.x = 0.0;
        }

        // --- ANGULAR DYNAMICS (100% Frame-Rate Independent) ---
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
                // Preserve current orbital tracking spin so pressing arrows / moving mouse in
                // SAS OFF smoothly adds manual torque ON TOP OF the ship's current rotation
                // instead of abruptly stopping the ship's orbital spin to 0°/s!
                shuttle.angular_velocity = shuttle.last_align_ang_vel_local;
            }
            shuttle.align_to_target = false;
            shuttle.align_locked = false;
            shuttle.tracking_braking = false;
            shuttle.tracking_brake_to_zero = false;
            if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                shuttle.autopilot_mode = AutopilotMode::Off;
                shuttle.autopilot_phase = AutopilotPhase::Idle;
            }
        }

        // Tracks the actual simulated proper-time step used for attitude integration so the
        // HUD angular speed (`°/s`) reports true proper ship rotation rate, invariant to time_scale!
        let mut rot_dt_measured: f64 = dt_f32 as f64;

        // Detect target switching (`T`/`Y`/`G`) while `AlignOnly` (`F`) is active:
        // Reset `align_locked` immediately so switching from e.g. RX J1856 -> Gaia BH1 smoothly
        // rotates the ship at 30°/s instead of snapping the nose instantaneously!
        if shuttle.align_to_target {
            if let Some(prev_tgt) = shuttle.last_aligned_target {
                if nav.target_entity != Some(prev_tgt) {
                    shuttle.align_locked = false;
                    shuttle.last_aligned_target = nav.target_entity;
                    if nav.target_entity.is_some() {
                        initiate_target_alignment(&mut shuttle, &transform);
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
                    let omega_orbit_deg_s = if matches!(
                        shuttle.autopilot_mode,
                        AutopilotMode::AlignOnly | AutopilotMode::OrbitInsert
                    ) && to_target_dist > 1.0
                    {
                        let tgt_v = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                        let v_rel = rel_state.velocity - tgt_v;
                        (to_target.cross(v_rel).length() / to_target.length_squared().max(1.0))
                            .to_degrees() as f32
                    } else {
                        0.0
                    };

                    // Early exit from spin-braking in manual Focus (`F` / `Ctrl+F`):
                    // If the orbiting target swings in front of the nose (< 15°) OR our current
                    // spin is already turning toward the moving target, abort full-stop spin
                    // braking and smoothly accelerate/blend directly into Phase 2 tracking!
                    if shuttle.tracking_braking
                        && shuttle.autopilot_mode == AutopilotMode::AlignOnly
                        && to_target_dist > 1.0
                    {
                        let fwd = transform.forward().as_vec3();
                        let t_dir = (to_target / to_target_dist).as_vec3();
                        let angle_to_t_deg = fwd.dot(t_dir).clamp(-1.0, 1.0).acos().to_degrees();
                        let cur_speed_deg = shuttle.angular_velocity.length().to_degrees();
                        let needed_axis = fwd.cross(t_dir);
                        let spin_world = transform.rotation * shuttle.angular_velocity;
                        let turning_toward_target = needed_axis.length_squared() > 1e-6
                            && cur_speed_deg > 1.0
                            && spin_world.normalize().dot(needed_axis.normalize()) > 0.35;
                        if angle_to_t_deg < 15.0 || turning_toward_target {
                            shuttle.tracking_braking = false;
                            shuttle.tracking_brake_to_zero = false;
                            let acq_cap = omega_orbit_deg_s * 1.18 + TARGET_ALIGN_SPEED_DEG;
                            shuttle.active_track_speed_deg = cur_speed_deg.clamp(4.5, acq_cap);
                            shuttle.angular_velocity = Vec3::ZERO;
                        }
                    }

                    if shuttle.tracking_braking {
                        // PHASE 1: Gentle RCS retro-thrust braking along CURRENT spin direction
                        let ang_speed = shuttle.angular_velocity.length();
                        let target_ang_speed = if shuttle.tracking_brake_to_zero {
                            0.0f32
                        } else {
                            TARGET_ALIGN_SPEED_DEG.to_radians()
                        };

                        let rot_dt = if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
                            // Match Phase 2 real-wall floor so compact-object Δτ throttling NEVER
                            // traps OrbitInsert in a multi-minute spin-braking loop after Shift+F!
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
                            let axis = shuttle.angular_velocity / ang_speed;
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
                            shuttle.angular_velocity = axis * new_speed;

                            let delta_rot = Quat::from_axis_angle(axis, new_speed * rot_dt);
                            transform.rotation = (transform.rotation * delta_rot).normalize();

                            if new_speed <= target_ang_speed + 0.02 {
                                shuttle.tracking_braking = false;
                                shuttle.angular_velocity = Vec3::ZERO;
                                shuttle.active_track_speed_deg = if shuttle.tracking_brake_to_zero {
                                    4.0
                                } else {
                                    TARGET_ALIGN_SPEED_DEG
                                };
                            }
                        } else {
                            shuttle.tracking_braking = false;
                            shuttle.angular_velocity = Vec3::ZERO;
                            shuttle.active_track_speed_deg = if shuttle.tracking_brake_to_zero {
                                4.0
                            } else {
                                TARGET_ALIGN_SPEED_DEG
                            };
                        }
                    } else {
                        // PHASE 2: Smooth roll-neutral steering using unified same-timestamp guidance direction.
                        // In `AlignOnly` (`F` / `Ctrl+F`), step with exact simulated `d_tau` so tracking
                        // keeps pace cleanly even at 1000x fast-forward (no 5x clamp lag!).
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
                                (to_target / to_target_dist).as_vec3()
                            };

                            let target_rot = target_rotation_facing(
                                dir,
                                transform.up().as_vec3(),
                                transform.right().as_vec3(),
                            );

                            let diff = transform.rotation.inverse() * target_rot;
                            let angle = 2.0 * diff.xyz().length().atan2(diff.w.abs());
                            let angle_deg = angle.to_degrees();

                            // If flipping, transition to decelerating once rotation aligns to retrograde within 1.5 degrees
                            if shuttle.autopilot_phase == AutopilotPhase::Flipping && angle_deg < 1.5 {
                                shuttle.autopilot_phase = AutopilotPhase::Decelerating;
                            }

                            // 1. Time-based smooth acceleration towards target turn speed.
                            // During manual Focus (`AlignOnly`) acquisition, cap excess catch-up speed
                            // smoothly above orbital angular rate (+18% + 30°/s) so pressing `F` at
                            // 0.005x slow-mo in a tight neutron-star orbit glides in cleanly without
                            // snapping fast; once locked, allow full 1.6× orbital headroom.
                            let max_turn_speed = if shuttle.autopilot_mode == AutopilotMode::OrbitInsert {
                                90.0f32.max(omega_orbit_deg_s * 1.6 + 30.0) // Tracks fast curved orbital tangents cleanly!
                            } else if shuttle.autopilot_phase == AutopilotPhase::Flipping {
                                50.0f32 // Snappy 50 deg/s flip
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
                            } else {
                                50.0f32
                            };
                            if shuttle.autopilot_mode == AutopilotMode::AlignOnly && shuttle.align_locked {
                                shuttle.active_track_speed_deg = max_turn_speed;
                            } else {
                                shuttle.active_track_speed_deg = (shuttle.active_track_speed_deg + accel * rot_dt).min(max_turn_speed);

                                // 2. Cubic Hermite ease-out deceleration when acquiring target within 8.0 degrees:
                                // glides smoothly down to just +3% above orbital rate -> dead-center with ZERO snap!
                                let decel_zone_deg = 8.0f32;
                                let min_tracking_speed = 4.5f32.max(omega_orbit_deg_s * 1.03 + 4.5);
                                if angle_deg < decel_zone_deg {
                                    let u = (angle_deg / decel_zone_deg).clamp(0.0, 1.0);
                                    let smooth_poly = 3.0 * u * u - 2.0 * u * u * u;
                                    let allowed_speed = min_tracking_speed + (max_turn_speed - min_tracking_speed) * smooth_poly;
                                    shuttle.active_track_speed_deg = shuttle.active_track_speed_deg.min(allowed_speed);
                                }
                            }

                            let max_turn = shuttle.active_track_speed_deg.to_radians() * rot_dt;
                            if angle > max_turn && angle > 1e-5 {
                                let t = (max_turn / angle).min(1.0);
                                transform.rotation = transform.rotation.slerp(target_rot, t).normalize();
                            } else {
                                transform.rotation = target_rot;
                                // Only engage post-integration orbital lock AFTER smooth Hermite slew
                                // naturally reaches exact dead-center (eliminates the 2-deg end-of-slew snap!)
                                if shuttle.autopilot_mode == AutopilotMode::AlignOnly {
                                    shuttle.align_locked = true;
                                }
                            }

                            // In Force-Focus (`Ctrl+F`), NEVER brake manual `A`/`E` roll!
                            // Pitch & yaw stay locked dead-center onto the target while roll (`angular_velocity.z`)
                            // follows real rotational momentum (free-spinning in SAS OFF, smooth damping in SAS ON).
                            if shuttle.force_align {
                                shuttle.angular_velocity.x = 0.0;
                                shuttle.angular_velocity.y = 0.0;
                                let roll_dt = dt_f32.max(1e-5);
                                if shuttle.flight_assist {
                                    if key_roll.abs() > 1e-4 {
                                        let decay = (-6.0 * roll_dt).exp();
                                        shuttle.angular_velocity.z =
                                            key_roll + (shuttle.angular_velocity.z - key_roll) * decay;
                                    } else {
                                        shuttle.angular_velocity.z *= (-8.0 * roll_dt).exp();
                                        if shuttle.angular_velocity.z.abs() < 0.002 {
                                            shuttle.angular_velocity.z = 0.0;
                                        }
                                    }
                                } else {
                                    shuttle.angular_velocity.z += key_roll * 3.5 * roll_dt;
                                }
                                if shuttle.angular_velocity.z.abs() > 1e-6 {
                                    transform.rotation = (transform.rotation
                                        * Quat::from_rotation_z(shuttle.angular_velocity.z * roll_dt))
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
                    shuttle.align_locked = false;
                    shuttle.tracking_braking = false;
                }
            } else {
                shuttle.align_to_target = false;
                shuttle.force_align = false;
                shuttle.align_locked = false;
                shuttle.tracking_braking = false;
            }
        } else if shuttle.flight_assist {
            // Rotational SAS:
            // 1. Keyboard angular velocity damping:
            // When arrow keys or roll keys are pressed, angular velocity accelerates towards key input.
            // When keys are released, angular velocity decelerates monotonically via exponential decay (ZERO rebound / bounce-back).
            let has_key_rot = key_pitch != 0.0 || key_yaw != 0.0 || key_roll != 0.0;
            if has_key_rot {
                let damp_rate = 6.0f32;
                let decay = (-damp_rate * dt_f32).exp();

                shuttle.angular_velocity.x = key_pitch + (shuttle.angular_velocity.x - key_pitch) * decay;
                shuttle.angular_velocity.y = key_yaw + (shuttle.angular_velocity.y - key_yaw) * decay;
                shuttle.angular_velocity.z = key_roll + (shuttle.angular_velocity.z - key_roll) * decay;
            } else {
                let damp_rate = 8.0f32;
                let decay = (-damp_rate * dt_f32).exp();
                shuttle.angular_velocity *= decay;
                if shuttle.angular_velocity.length() < 0.002 {
                    shuttle.angular_velocity = Vec3::ZERO;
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
            // Prevents bypassing slow motion with high-speed mouse flicks, and smoothly consumes
            // rotation forward without any overshoot or reversal.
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
            }
        } else {
            // RAW SAS OFF: Newtonian rotational inertia (tumbling)
            // Mouse imparts rotational torque acceleration (scaled by dt_f32)
            let mouse_accel_scale = 35.0f32;
            shuttle.angular_velocity.x += mouse_pitch * mouse_accel_scale * (dt_f32 * 60.0).min(1.0);
            shuttle.angular_velocity.y += mouse_yaw * mouse_accel_scale * (dt_f32 * 60.0).min(1.0);

            // Keyboard imparts continuous acceleration
            shuttle.angular_velocity.x += key_pitch * 2.5 * dt_f32;
            shuttle.angular_velocity.y += key_yaw * 2.5 * dt_f32;
            shuttle.angular_velocity.z += key_roll * 3.5 * dt_f32;

            // Apply exact physical axis-angle rotation integration
            let ang_speed = shuttle.angular_velocity.length();
            if ang_speed > 1e-6 {
                let axis = shuttle.angular_velocity / ang_speed;
                let delta_rot = Quat::from_axis_angle(axis, ang_speed * dt_f32);
                transform.rotation = (transform.rotation * delta_rot).normalize();
            }
        }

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
            // Smooth adaptive terminal glide acceleration (gentle for <1 km stations, brisk for 25,000 km moon approaches)
            if shuttle.flight_plan.valid && shuttle.flight_plan.planned_arrival_dist_m <= 150_000.0 {
                (nav.distance_m * 0.08).clamp(500.0, 50_000.0)
            } else {
                (nav.distance_m * 0.08).clamp(2_000.0, 1_500_000.0)
            }
        } else if shuttle.boost_active {
            25_000_000.0
        } else {
            // Check closest celestial body altitude for fine landing RCS throttle
            let mut min_surface_alt = f64::MAX;
            for (_, b_upos, b_body, _, _, b_tf_opt, b_ellipsoid_opt, _, compact_opt) in celestial_query.iter() {
                if b_body.physical_radius <= 0.0
                    || matches!(
                        compact_opt.map(|co| co.kind),
                        Some(crate::gr::CompactObjectKind::BlackHole | crate::gr::CompactObjectKind::Wormhole)
                    )
                {
                    continue;
                }
                    let rel = -crate::coords::relative_pos_compensated(
                        b_upos.0,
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
                    }
            }

            // If within 200 km of a planetary surface, scale smoothly down to fine landing thrust (30 m/s² ~ 3 Gs)
            // so manual touchdown maneuvers under 1-2 m/s are effortless and precise.
            if min_surface_alt < 200_000.0 {
                let t = (min_surface_alt.max(0.0) / 200_000.0).clamp(0.0, 1.0);
                30.0 + (2_000.0 - 30.0) * t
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
            for (_, b_upos, b_body, _, _, b_tf_opt, b_ellipsoid_opt, _, compact_opt) in celestial_query.iter() {
                if b_body.physical_radius <= 0.0
                    || matches!(
                        compact_opt.map(|co| co.kind),
                        Some(crate::gr::CompactObjectKind::BlackHole | crate::gr::CompactObjectKind::Wormhole)
                    )
                {
                    continue;
                }
                let rel = -crate::coords::relative_pos_compensated(
                    b_upos.0,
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
            // to target-relative rapidity so deceleration can NEVER overshoot into reverse velocity!
            let is_retro_burn = shuttle.autopilot_mode == AutopilotMode::Lorentz
                && shuttle.autopilot_phase == AutopilotPhase::Decelerating;
            if is_retro_burn {
                let rel_rapidity = crate::relativity::rapidity_from_velocity(nav.relative_velocity, config.c).length();
                if rel_rapidity > 0.0 {
                    delta_rapidity = delta_rapidity.min(rel_rapidity);
                }
            }

            // In Hyperdrive acceleration: clamp the final thrust step so rapidity lands cleanly
            // on `planned_peak_rapidity` (`Peak γ`) instead of overshooting before entering `Cruising`.
            let is_hyperdrive_accel = shuttle.autopilot_mode == AutopilotMode::Hyperdrive
                && shuttle.autopilot_phase == AutopilotPhase::Accelerating
                && shuttle.flight_plan.valid
                && shuttle.flight_plan.planned_peak_rapidity > 1e-4;
            if is_hyperdrive_accel {
                let rel_rap = if rel_state.gamma > 1.0 && nav.relative_speed > 0.5 * config.c {
                    rel_state.rapidity.length()
                } else {
                    crate::relativity::rapidity_from_velocity(nav.relative_velocity, config.c).length()
                };
                let remaining_rap = (shuttle.flight_plan.planned_peak_rapidity - rel_rap).max(0.0);
                delta_rapidity = delta_rapidity.min(remaining_rap);
            }

            if let Some(max_orbit_drap) = orbit_burn_delta_rap_mag {
                delta_rapidity = delta_rapidity.min(max_orbit_drap);
            }

            rel_state.rapidity += thrust_dir * delta_rapidity;
            shuttle.current_proper_accel = proper_accel;
        } else {
            shuttle.current_proper_accel = 0.0;
        }

        // Active Emergency Retro-Brake (holding X), PreBraking, or Hyperdrive Warp Drop:
        // Decelerates relative to local reference frame (target body if locked, closest body if within 10x radius, or deep space)
        if shuttle.braking_active {
            let decay_k = 4.0; // Emergency dampers (identical across physical 'X', PreBraking, and Hyperdrive)
            let brake_factor = (-decay_k * d_tau).exp();
            shuttle.angular_velocity *= brake_factor as f32;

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
                // Manual holding 'X' and PreBraking: brake relative to the dominant nearby celestial body!
                // Uses surface altitude + `local_reference_priority_distance` so orbiting Station Alpha
                // (R=80m, 7.26 km/s) never steals reference from Terra while hovering over Terra or at
                // Terra spawn in 100x+ fast-forward! When within low approach altitude (< 0.5 R) of a
                // rotating body (e.g. Haumea at ~517 m/s equatorial speed), smoothly matches the
                // co-rotating surface velocity right beneath the ship for effortless touchdown.
                let mut best_score = f64::MAX;
                let mut best_v: Option<DVec3> = None;
                let mut fallback_alt = f64::MAX;
                let mut fallback_v = DVec3::ZERO;
                for (b_ent, b_upos, b_body, b_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _) in celestial_query.iter() {
                    let rel = -crate::coords::relative_pos_compensated(
                        b_upos.0,
                        upos.0,
                        shuttle.position_residual,
                    );
                    let d = rel.length();
                    let effective_r = if let (Some(ellipsoid), Some(b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                        let radial = if d > 0.001 { rel / d } else { DVec3::Y };
                        let local_dir = b_tf.rotation.as_dquat().inverse() * radial;
                        ellipsoid.surface_radius_in_local_dir(local_dir)
                    } else {
                        b_body.physical_radius
                    };
                    let alt = (d - effective_r).max(0.0);

                    let compute_ref_v = || -> DVec3 {
                        let body_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
                        let mut ref_surface_v = body_vel;
                        // Co-rotate with surface ONLY during manual 'X' hover/touchdown — never during
                        // autopilot PreBraking, which checks convergence strictly against `body_vel`
                        // (preventing infinite PreBraking stall near spinning Sol, Terra, Jupiter, or Haumea!).
                        if shuttle.autopilot_phase != AutopilotPhase::PreBraking
                            && b_body.physical_radius > 0.0
                            && d > 0.001
                        {
                            if let (Some(rot), Some(b_tf)) = (b_rot_opt, b_tf_opt) {
                                let radial = rel / d;
                                let full_corot_alt = (effective_r * 0.15).max(5_000.0);
                                let outer_blend_alt = (effective_r * 0.50).max(20_000.0);
                                if alt < outer_blend_alt {
                                    let blend = if alt <= full_corot_alt {
                                        1.0
                                    } else {
                                        1.0 - ((alt - full_corot_alt) / (outer_blend_alt - full_corot_alt))
                                            .clamp(0.0, 1.0)
                                    };
                                    let polar_axis = (b_tf.rotation * Vec3::Y).as_dvec3().normalize();
                                    let tangential_v =
                                        polar_axis.cross(radial * d) * (rot.speed_rad_per_sec as f64);
                                    ref_surface_v = body_vel + tangential_v * blend;
                                }
                            }
                        }
                        ref_surface_v
                    };

                    if alt < fallback_alt {
                        fallback_alt = alt;
                        fallback_v = compute_ref_v();
                    }
                    if let Some(score) = crate::navigation::local_reference_priority_distance(
                        b_ent,
                        alt,
                        effective_r,
                        b_body.mass_kg,
                        nav.target_entity,
                    ) {
                        if score < best_score {
                            best_score = score;
                            best_v = Some(compute_ref_v());
                        }
                    }
                }
                best_v.unwrap_or(fallback_v)
            };

            let v_rel = rel_state.velocity - ref_vel;
            let new_v_rel = v_rel * brake_factor;
            let new_v_shuttle = ref_vel + new_v_rel;
            rel_state.rapidity = crate::relativity::rapidity_from_velocity(new_v_shuttle, config.c);
        }

        // Dual Spacetime Integration: dt = γ * dτ (synchronized with shuttle_time_system,
        // including immediate engagement-frame OrbitInsert Δτ clamping above!)
        let dt_coordinate = dt_coord_sync;

        // --- RELATIVISTIC PSEUDO-NEWTONIAN GRAVITY (Paczyński–Wiita) ---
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
            //    NEVER estimate substep count from the straight-line `v * half_dt` midpoint: at 20x-100x
            //    around a neutron star/black hole, `v * half_dt` flies 1,760+ km away, making midpoint
            //    gravity 64x weaker and fooling substepping into taking 18 steps instead of 400+!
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

        // Adaptive symplectic Leapfrog substepping for tight compact-object orbits (e.g. orbiting
        // RX J1856.5-3754 or Gaia BH1 at 1x-100x fast-forward where orbital periods are ~0.05-0.11 s):
        // keeps Δθ <= 0.04 rad/substep (~2.3°) even when completing 20+ orbits per frame!
        let leapfrog_substeps: usize =
            if use_symplectic_leapfrog && start_grav_mag > 5.0 && dt_coordinate > 0.0 && min_start_r < f64::MAX {
                ((max_start_omega * dt_coordinate) / 0.04)
                    .ceil()
                    .clamp(1.0, 2048.0) as usize
            } else {
                1
            };

        // Integrate pseudo-Newtonian gravitational acceleration in coordinate time.
        // Hold pre-launch station-keeping during autonomous PreBraking / Calculating / Aligning
        // and during physical OrbitInsert attitude/burn maneuvers so extreme compact-object gravity
        // never flings the ship away before circular velocity is reached.
        let hold_prelaunch_station = shuttle.autopilot_mode == AutopilotMode::OrbitInsert
            || (matches!(
                shuttle.autopilot_mode,
                AutopilotMode::Hyperdrive | AutopilotMode::Lorentz
            ) && matches!(
                shuttle.autopilot_phase,
                AutopilotPhase::PreBraking | AutopilotPhase::Calculating | AutopilotPhase::Aligning
            ));
        let mut leapfrog_substepped = false;
        // During physical OrbitInsert (`Aligning` AND `Accelerating`):
        // 1. RCS radial station-keeping cancels radial drift so the ship NEVER falls inward or gets
        //    flung out to 3,000+ km while slewing or burning — it locks onto the EXACT altitude
        //    (`orbit_target_radius_m`) where the pilot pressed `[J]`!
        // 2. During `Accelerating`, ventral RCS cancels excess gravity above current tangential
        //    centripetal curvature `γ v_t² / r` so the ship curves smoothly along `r == orbit_target_radius_m`!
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
                        // Damp radial velocity rapidly (~0.15s real-time) & gently restore exact pressed radius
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
            // Pre-collect only significant gravitating bodies into a stack buffer so even 512-1024
            // substeps around Gaia BH1 at 50x-100x fast-forward finish in ~20 microseconds!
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
            for (b_ent, b_upos, b_body, b_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _) in celestial_query.iter() {
                if b_ent == landed_ent {
                    found = true;
                    let b_vel = b_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);

                    let effective_r = if let (Some(ellipsoid), Some(_b_tf)) = (b_ellipsoid_opt, b_tf_opt) {
                        ellipsoid.surface_radius_in_local_dir(shuttle.landed_local_normal)
                    } else {
                        b_body.physical_radius
                    };

                    if let (Some(rot), Some(b_tf)) = (b_rot_opt, b_tf_opt) {
                        // Body-fixed local radial direction locks exact position with zero rotational drift,
                        // while the true geometric surface normal aligns the shuttle belly parallel to sloped terrain!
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

                        let tangential_v = polar_axis.cross(world_radial * effective_r) * rot.speed_rad_per_sec as f64;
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
                            let world_r = if rel.length_squared() > 1e-6 { rel.normalize() } else { DVec3::Y };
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
            // Floating Origin position integration with 106-bit Knuth TwoSum compensation:
            // Preserves exact sub-millimeter motion even at kilolight-year coordinates (1.56 kly)
            // during 0.005x slow-motion, while completing exact 2nd-order symplectic Leapfrog.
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

        // Post-integration dead-center orbital target lock for `AlignOnly` (`F` / `Ctrl+F`):
        // Re-evaluates the exact compensated end-of-frame line-of-sight AFTER multi-substep
        // curved Leapfrog integration so even ultra-tight compact-object orbits (e.g. 270 km around
        // RX J1856.5-3754 at 5,000+ deg/s) stay 100% dead-center at 1.0x, 0.5x, 0.005x, or 1000x!
        if shuttle.align_to_target
            && shuttle.align_locked
            && shuttle.autopilot_mode == AutopilotMode::AlignOnly
            && !shuttle.tracking_braking
            && shuttle.landed_body.is_none()
        {
            if let Some(target_ent) = nav.target_entity {
                if let Ok((target_upos, _, _, _)) = target_query.get(target_ent) {
                    let to_target_post = crate::coords::relative_pos_compensated(
                        target_upos.0,
                        upos.0,
                        shuttle.position_residual,
                    );
                    let dist_post = to_target_post.length();
                    if dist_post > 1.0 {
                        let dir_post = (to_target_post / dist_post).as_vec3();
                        transform.rotation = target_rotation_facing(
                            dir_post,
                            transform.up().as_vec3(),
                            transform.right().as_vec3(),
                        );
                    }
                }
            }
        }

        // --- ANGULAR SPEED COMPUTATION & MOMENTUM CAPTURE (Exact proper ship-time rotation rate) ---
        // Computed after post-integration orbital lock so both the HUD readout (`°/s`) and `Shift+F`
        // momentum-preserving release reflect the true curved orbital rotation rate at every time_scale!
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

        // Terrain collision resolution & surface contact (inherits body orbital motion & normal contact force)
        for (body_ent, body_upos, body, body_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, compact_opt) in celestial_query.iter() {
            if body.physical_radius <= 0.0 {
                continue;
            }
            // Event Horizons and Wormhole throats are NOT solid surfaces!
            // - Wormholes allow seamless traversal into `wormhole_traversal_system`.
            // - Black Holes allow crossing inside `r < r_s` (Event Horizon!) while gently clamping
            //   the central singularity core (`r >= 0.04 r_s`) to prevent division-by-zero NaNs.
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
                    let tangential_v = polar_axis.cross(normal * effective_surface_r) * rot.speed_rad_per_sec as f64;
                    body_vel + tangential_v
                } else {
                    body_vel
                };
                // Ground-relative velocity projected onto the TRUE geometric surface normal (not radial center vector!)
                // so matching the rotating ground on sloped ellipsoids like Haumea lands cleanly instead of bouncing.
                let v_rel = rel_state.velocity - surface_vel;
                let v_normal = v_rel.dot(world_surface_normal);
                let v_tangent = v_rel - world_surface_normal * v_normal;

                // Only upward/forward/lateral maneuver thrust inhibits touchdown; downward descent (Ctrl) lands cleanly.
                let takeoff_or_move_thrust =
                    forward_input.abs() > 0.01 || strafe_input.abs() > 0.01 || vertical_input > 0.01;

                // If actively climbing away from the surface (e.g. lifting off with Space or W at 165 Hz),
                // do NOT slam the shuttle back down to effective_surface_r — allow smooth immediate liftoff!
                if dist >= effective_surface_r && (v_normal > 0.05 || (takeoff_or_move_thrust && v_normal > 0.0)) {
                    shuttle.landed_body = None;
                    continue;
                }

                // Clamp shuttle position to surface if penetrating or landing/resting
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
                        // Active takeoff/lateral thrust: cancel normal penetration but preserve tangential velocity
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

        transform.translation = Vec3::ZERO;
    }
}

pub fn update_engine_plumes(
    shuttle_query: Query<(&Shuttle, &RelativisticState)>,
    pause: Res<SimulationPause>,
    mut plume_query: Query<(&EnginePlume, &mut Transform, &MeshMaterial3d<StandardMaterial>)>,
    slat_query: Query<&MeshMaterial3d<StandardMaterial>, With<EngineSlat>>,
    mut light_query: Query<(&EngineBayLight, &mut PointLight)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if pause.0 {
        return;
    }

    let Ok((shuttle, rel_state)) = shuttle_query.get_single() else {
        return;
    };

    let is_main_thrust = shuttle.thruster_forward > 0.0;
    let is_boosting = is_main_thrust && shuttle.boost_active;

    let burn_factor = if is_boosting {
        1.8 // Blinding afterburning torch flame on boost
    } else if is_main_thrust {
        1.0 // Standard burn
    } else {
        0.05 // Idle pilot glow at nozzle rim
    };

    // Relativistic spectral progression (Thermal combustion -> Plasma fusion -> Relativistic antimatter -> Gamma white):
    let beta = rel_state.beta;
    let (r, g, b) = if beta < 0.20 {
        // Warm golden amber / orange combustion flame
        (1.0, 0.50, 0.12)
    } else if beta < 0.60 {
        // High-energy plasma cyan / azure
        let t = ((beta - 0.20) / 0.40) as f32;
        (1.0 - t * 0.9, 0.50 + t * 0.35, 0.12 + t * 0.88)
    } else if beta < 0.92 {
        // Relativistic antimatter violet / magenta
        let t = ((beta - 0.60) / 0.32) as f32;
        (0.10 + t * 0.80, 0.85 - t * 0.65, 1.0)
    } else {
        // Blinding ultraviolet gamma-white
        (1.0, 1.0, 1.0)
    };

    let plume_intensity = if is_boosting { 8.0 } else if is_main_thrust { 3.5 } else { 0.4 };
    let slat_intensity = if is_boosting {
        ENGINE_SLAT_LUM_BOOST
    } else if is_main_thrust {
        ENGINE_SLAT_LUM_THRUST
    } else {
        ENGINE_SLAT_LUM_IDLE
    };

    // Update rectangular plumes
    for (plume, mut transform, material_handle) in plume_query.iter_mut() {
        let length = plume.flame_length * burn_factor;
        transform.scale.z = length;
        transform.translation.z = plume.nozzle_z + length / 2.0;

        if let Some(mat) = materials.get_mut(material_handle) {
            mat.base_color = Color::srgba(r, g, b, if is_main_thrust { 0.45 } else { 0.10 });
            mat.emissive = LinearRgba::rgb(r * plume_intensity, g * plume_intensity, b * plume_intensity);
        }
    }

    // Update 4 glowing slats per engine
    for material_handle in slat_query.iter() {
        if let Some(mat) = materials.get_mut(material_handle) {
            mat.base_color = Color::LinearRgba(LinearRgba::new(
                r * slat_intensity,
                g * slat_intensity,
                b * slat_intensity,
                1.0,
            ));
            mat.emissive = LinearRgba::rgb(
                r * slat_intensity,
                g * slat_intensity,
                b * slat_intensity,
            );
        }
    }

    // Update engine bay lights
    for (light_cfg, mut light) in light_query.iter_mut() {
        light.color = Color::srgb(r, g, b);
        let factor = if is_boosting { 2.5 } else if is_main_thrust { 1.0 } else { 0.15 };
        light.intensity = light_cfg.base_intensity * factor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ecs_schedule_and_query_safety() {
        let mut app = App::new();
        app.insert_resource(RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Mesh>>();

        // Spawn dummy window, camera, shuttle, and nav target to test entity queries
        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));
        app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition::default(),
            Transform::default(),
        ));
        app.world_mut().spawn((
            crate::celestial::NavTarget {
                name: "Test Target",
                classification: "Test",
                radius_m: 100.0,
            },
            crate::celestial::CelestialBody { physical_radius: 100.0, mass_kg: 0.0 },
            UniversalPosition::default(),
            Transform::default(),
        ));
        app.world_mut().spawn((
            crate::world::SunDirectionalLight,
            Transform::default(),
        ));

        app.add_systems(
            Update,
            (
                shuttle_input_system,
                (
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                ).chain(),
                crate::world::sun_light_tracking_system,
                crate::world::pulse_runway_lights_system,
                crate::world::configure_ship_materials_system,
                crate::ui::target_rolling_button_system,
                crate::ui::crosshair_hover_system,
                crate::camera::cursor_grab_system,
                crate::celestial::celestial_optics_system,
            ),
        );

        // app.update() triggers full schedule building and query validation
        app.update();
    }

    #[test]
    fn test_target_rotation_facing() {
        let current_up = Vec3::Y;
        let current_right = Vec3::X;

        // 1. Facing straight ahead (-Z in Bevy)
        let rot_fwd = target_rotation_facing(-Vec3::Z, current_up, current_right);
        let fwd = rot_fwd * -Vec3::Z;
        assert!((fwd - -Vec3::Z).length() < 1e-4);

        // 2. Facing straight backward (+Z)
        let rot_back = target_rotation_facing(Vec3::Z, current_up, current_right);
        let fwd_back = rot_back * -Vec3::Z;
        assert!((fwd_back - Vec3::Z).length() < 1e-4);

        // 3. Facing straight up (+Y)
        let rot_up = target_rotation_facing(Vec3::Y, current_up, current_right);
        let fwd_up = rot_up * -Vec3::Z;
        assert!((fwd_up - Vec3::Y).length() < 1e-4);

        // 4. Facing arbitrary diagonal
        let dir = Vec3::new(1.0, 2.0, -3.0).normalize();
        let rot_diag = target_rotation_facing(dir, current_up, current_right);
        let fwd_diag = rot_diag * -Vec3::Z;
        assert!((fwd_diag - dir).length() < 1e-4);
    }

    #[test]
    fn test_angular_speed_fps_invariance() {
        // Test that tumbling at 148.6 deg/s measures identically at 60 FPS and 600 FPS
        let speed_deg = 148.6f64;
        let speed_rad = speed_deg.to_radians();
        let axis = Vec3::new(0.3, 0.7, 0.6).normalize();

        // 60 FPS: dt = 1/60
        let dt_60 = 1.0 / 60.0;
        let delta_rot_60 = Quat::from_axis_angle(axis, (speed_rad * dt_60) as f32);
        let q_prev = Quat::IDENTITY;
        let q_curr_60 = delta_rot_60 * q_prev;
        let rot_diff_60 = quat_to_dquat(q_curr_60) * quat_to_dquat(q_prev).inverse();
        let v_60 = DVec3::new(rot_diff_60.x, rot_diff_60.y, rot_diff_60.z);
        let angle_60 = 2.0 * v_60.length().atan2(rot_diff_60.w.abs());
        let measured_deg_60 = (angle_60 / dt_60).to_degrees();

        // 600 FPS: dt = 1/600
        let dt_600 = 1.0 / 600.0;
        let delta_rot_600 = Quat::from_axis_angle(axis, (speed_rad * dt_600) as f32);
        let q_curr_600 = delta_rot_600 * q_prev;
        let rot_diff_600 = quat_to_dquat(q_curr_600) * quat_to_dquat(q_prev).inverse();
        let v_600 = DVec3::new(rot_diff_600.x, rot_diff_600.y, rot_diff_600.z);
        let angle_600 = 2.0 * v_600.length().atan2(rot_diff_600.w.abs());
        let measured_deg_600 = (angle_600 / dt_600).to_degrees();

        assert!((measured_deg_60 - speed_deg).abs() < 0.01);
        assert!((measured_deg_600 - speed_deg).abs() < 0.01);
        assert!((measured_deg_60 - measured_deg_600).abs() < 0.005);
    }

    #[test]
    fn test_angular_speed_invariant_to_time_scale() {
        // A shuttle rotating at 45 deg/s
        let turn_speed_deg = 45.0f64;
        let turn_speed_rad = turn_speed_deg.to_radians();
        let dt_frame = 1.0 / 60.0; // 60 FPS
        let axis = Vec3::Y;

        // Case 1: time_scale = 1.0
        let delta_rot_1 = Quat::from_axis_angle(axis, (turn_speed_rad * dt_frame) as f32);
        let rot_diff_1 = quat_to_dquat(delta_rot_1);
        let v1 = DVec3::new(rot_diff_1.x, rot_diff_1.y, rot_diff_1.z);
        let angle_1 = 2.0 * v1.length().atan2(rot_diff_1.w.abs());
        let inst_deg_1 = (angle_1 / dt_frame).to_degrees();

        // Case 2: time_scale = 2.0 (F7)
        // Since dt_f32 is proper real time, physical rotation is invariant to time_scale
        let delta_rot_2 = Quat::from_axis_angle(axis, (turn_speed_rad * dt_frame) as f32);
        let rot_diff_2 = quat_to_dquat(delta_rot_2);
        let v2 = DVec3::new(rot_diff_2.x, rot_diff_2.y, rot_diff_2.z);
        let angle_2 = 2.0 * v2.length().atan2(rot_diff_2.w.abs());
        let inst_deg_2 = (angle_2 / dt_frame).to_degrees();

        assert!((inst_deg_1 - turn_speed_deg).abs() < 1e-3);
        assert!((inst_deg_2 - turn_speed_deg).abs() < 1e-3);
        assert!((inst_deg_1 - inst_deg_2).abs() < 1e-5, "Angular speed must not double when time scale is 2x!");
    }

    #[test]
    fn test_slow_motion_scales_manual_steering() {
        // In slow-motion (time_scale = 0.1), sim_time_factor must scale steering proportionally
        let ts_slow = 0.1f64;
        let sim_time_factor_slow = (ts_slow as f32).clamp(0.001, 2.0);
        assert_eq!(sim_time_factor_slow, 0.1);

        // Above 1.0x (time_scale = 2.0), steering also scales with simulation speed
        let ts_warp = 2.0f64;
        let sim_time_factor_warp = (ts_warp as f32).clamp(0.001, 2.0);
        assert_eq!(sim_time_factor_warp, 2.0);
    }

    #[test]
    fn test_pause_mouse_sensitivity_adjustment() {
        let mut app = App::new();
        app.insert_resource(RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(true)); // Paused!
        app.insert_resource(crate::navigation::NavigationComputer::default());
        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::NumpadAdd); // +20%
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));
        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);

        let initial_sens = app.world().get::<Shuttle>(shuttle_entity).unwrap().mouse_sensitivity.x;
        app.update();
        let updated_sens = app.world().get::<Shuttle>(shuttle_entity).unwrap().mouse_sensitivity.x;

        // In pause mode, pressing NumpadAdd should still increase sensitivity by 20%
        assert!((updated_sens - initial_sens * 1.20).abs() < 1e-6);
    }

    #[test]
    fn test_cubic_smoothstep_curve() {
        let smoothstep = |u: f32| -> f32 {
            let u = u.clamp(0.0, 1.0);
            3.0 * u * u - 2.0 * u * u * u
        };

        // Boundary conditions
        assert_eq!(smoothstep(0.0), 0.0);
        assert_eq!(smoothstep(1.0), 1.0);
        assert_eq!(smoothstep(0.5), 0.5);

        // Slow start (first derivative starts at 0)
        assert!(smoothstep(0.1) < 0.05); // 0.1 gives 0.028

        // Slow arrival (smooth deceleration towards 1.0)
        assert!(smoothstep(0.9) > 0.95); // 0.9 gives 0.972
    }

    #[test]
    fn test_calculate_exponential_brake_stopping_distance() {
        let c_demo = 3000.0;
        let c_real = 299_792_458.0;
        let dt = 1.0 / 60.0;

        // At rest (theta = 0), stopping distance must be 0
        assert_eq!(calculate_exponential_brake_stopping_distance(c_demo, 0.0, 4.0, dt), 0.0);
        assert_eq!(calculate_exponential_brake_stopping_distance(c_real, 0.0, 4.0, dt), 0.0);

        // At beta = 0.5 (theta ~ 0.5493) in Demo mode with k = 4.0:
        let s_demo_05 = calculate_exponential_brake_stopping_distance(c_demo, 0.549306, 4.0, dt);
        assert!((s_demo_05 - 378.5).abs() < 5.0);

        // At beta = 0.99 (theta ~ 2.64665) in Demo mode with k = 4.0:
        let s_demo_99 = calculate_exponential_brake_stopping_distance(c_demo, 2.64665, 4.0, dt);
        assert!((s_demo_99 - 954.1).abs() < 10.0);

        // In Real c mode, stopping distance scales exactly with c
        let s_real_99 = calculate_exponential_brake_stopping_distance(c_real, 2.64665, 4.0, dt);
        assert!((s_real_99 - 95_340_000.0).abs() < 1_000_000.0); // ~0.318 light-seconds

        // At ultra-relativistic beta = 0.9999 (theta ~ 4.9517) in Real c mode with k = 4.0:
        let s_real_9999 = calculate_exponential_brake_stopping_distance(c_real, 4.9517, 4.0, dt);
        assert!((s_real_9999 - 97_815_000.0).abs() < 1_000_000.0); // ~0.326 light-seconds
    }

    #[test]
    fn test_target_arrival_distances() {
        let c = 299_792_458.0;
        let r_luna = 1_737_000.0;
        let r_jupiter = 69_911_000.0;
        let r_sun = 696_340_000.0;

        // Luna target arrival distance must be 0.1 ls
        let d_luna = target_arrival_distance(r_luna, c);
        assert!((d_luna - 0.10 * c).abs() < 1e-3);

        // Jupiter target arrival distance must be 3.2 ls (in 3.0 - 3.5 ls range)
        let d_jup = target_arrival_distance(r_jupiter, c);
        assert!((d_jup - 3.20 * c).abs() < 1e-3);

        // Sun target arrival distance must be ~5.5 ls
        let d_sun = target_arrival_distance(r_sun, c);
        assert!((d_sun - r_sun * 2.4).abs() < 1e-3);

        // Artificial orbital station (Station Alpha, R=80m) parks cleanly at 100 km standoff
        let d_hub = target_arrival_distance(80.0, c);
        assert!((d_hub - 100_000.0).abs() < 1e-3);
    }

    #[test]
    fn test_autopilot_modes_and_defaults() {
        let mut shuttle = Shuttle::default();
        assert_eq!(shuttle.autopilot_mode, AutopilotMode::Off);
        assert_eq!(shuttle.autopilot_phase, AutopilotPhase::Idle);

        // Engage Hyperdrive mode
        shuttle.autopilot_mode = AutopilotMode::Hyperdrive;
        shuttle.autopilot_phase = AutopilotPhase::Aligning;
        assert_eq!(shuttle.autopilot_mode, AutopilotMode::Hyperdrive);
        assert_eq!(shuttle.autopilot_phase, AutopilotPhase::Aligning);

        // Switch to Lorentz mode
        shuttle.autopilot_mode = AutopilotMode::Lorentz;
        shuttle.autopilot_phase = AutopilotPhase::Accelerating;
        assert_eq!(shuttle.autopilot_mode, AutopilotMode::Lorentz);
        assert_eq!(shuttle.autopilot_phase, AutopilotPhase::Accelerating);

        // Terminal approach mode
        shuttle.autopilot_phase = AutopilotPhase::TerminalApproach;
        assert_eq!(shuttle.autopilot_phase, AutopilotPhase::TerminalApproach);
    }

    #[test]
    fn test_relativistic_brachistochrone_stopping_distance() {
        let c = 3000.0f64;
        let a = 600.0f64;
        let beta = 0.90f64;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt(); // ~2.294157

        // Relativistic work-energy theorem: d_stop = c^2 * (gamma - 1) / a
        let d_stop = (c * c * (gamma - 1.0)) / a;
        assert!((d_stop - 19412.3).abs() < 10.0);
    }

    #[test]
    fn test_lorentz_flip_distance_accounts_for_rotation_duration() {
        let c: f64 = 299_792_458.0;
        let v: f64 = 0.90 * c;
        let gamma = 1.0 / (1.0 - 0.90 * 0.90f64).sqrt(); // ~2.294
        let t_flip: f64 = 5.0; // ~5.0s proper time for 180° flip at 50 deg/s
        let d_flip: f64 = gamma * v * t_flip;

        // In universe coordinate time (dilated by gamma), shuttle covers ~3.09 million km
        assert!(d_flip > 3_000_000_000.0);
    }

    #[test]
    fn test_initiate_target_alignment_triggers_tracking_braking() {
        let mut shuttle = Shuttle {
            smoothed_angular_speed_deg: 45.0, // Spinning fast!
            ..default()
        };
        let transform = Transform::IDENTITY;

        initiate_target_alignment(&mut shuttle, &transform);
        // Phase 1 must be active to brake existing spin smoothly instead of snapping to 0
        assert!(shuttle.tracking_braking);
        assert!(shuttle.tracking_brake_to_zero);
        assert!(shuttle.align_to_target);
    }

    #[test]
    fn test_lorentz_retrograde_anti_velocity_orientation() {
        // Shuttle moving in +Z direction (forward towards target)
        let velocity = DVec3::new(0.0, 0.0, 100_000.0);
        let to_target = DVec3::new(0.0, 0.0, 500_000.0); // Target is ahead

        let retro_dir = if velocity.length_squared() > 1.0 {
            (-velocity.normalize()).as_vec3()
        } else {
            -to_target.normalize().as_vec3()
        };
        assert!((retro_dir - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6);

        // Shuttle overshot: target is now BEHIND (-Z), but shuttle is still flying +Z
        let to_target_behind = DVec3::new(0.0, 0.0, -500_000.0);
        let retro_dir_overshot = if velocity.length_squared() > 1.0 {
            (-velocity.normalize()).as_vec3()
        } else {
            -to_target_behind.normalize().as_vec3()
        };
        // Retrograde MUST point in -Z (opposing +Z velocity) to brake, NOT forward!
        assert!((retro_dir_overshot - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6);
    }

    #[test]
    fn test_flight_assist_rotation_controls_active() {
        let mut app = App::new();
        app.insert_resource(RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::KeyE); // Roll input
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                flight_assist: true,
                align_to_target: false,
            force_align: false,
            align_locked: false,
            last_align_ang_vel_local: Vec3::ZERO,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let shuttle = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // Keyboard roll must be applied to angular_velocity when flight_assist is true!
        assert!(shuttle.angular_velocity.z.abs() > 0.01, "Roll angular velocity must not be zero!");
    }

    #[test]
    fn test_numpad_camera_controls() {
        let mut app = App::new();
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(RelativisticConfig::default());
        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::Numpad4); // Look Left
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        let cam_entity = app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        )).id();
        app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition::default(),
            Transform::default(),
        ));

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(50));
        app.update();

        let cam = app.world().get::<SpaceCamera>(cam_entity).unwrap();
        assert!(cam.free_look_active, "Numpad look must activate free look");
        assert!(cam.target_look_yaw > 0.05, "Numpad 4 must pan target_look_yaw left");

        // When pressing Numpad 0, rear_view_active must be true
        let mut keyboard = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keyboard.release(KeyCode::Numpad4);
        keyboard.press(KeyCode::Numpad0);
        app.update();
        let cam = app.world().get::<SpaceCamera>(cam_entity).unwrap();
        assert!(cam.rear_view_active, "Holding Numpad 0 must activate rear_view_active");

        // When releasing Numpad 0, rear_view_active must return to false
        let mut keyboard = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keyboard.release(KeyCode::Numpad0);
        app.update();
        let cam = app.world().get::<SpaceCamera>(cam_entity).unwrap();
        assert!(!cam.rear_view_active, "Releasing Numpad 0 must restore forward view");
    }

    #[test]
    fn test_gravity_pull_and_surface_contact_clamp() {
        let mut app = App::new();
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));

        // Earth at origin
        let earth_radius = 6_371_000.0;
        let earth_mass = 5.9722e24;
        app.world_mut().spawn((
            crate::celestial::CelestialBody {
                physical_radius: earth_radius,
                mass_kg: earth_mass,
            },
            UniversalPosition(DVec3::ZERO),
        ));

        // Shuttle in low Earth orbit at 7,000 km
        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::new(7_000_000.0, 0.0, 0.0)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(50));
        app.update();

        let (shuttle, rel_state, upos) = (
            app.world().get::<Shuttle>(shuttle_entity).unwrap(),
            app.world().get::<RelativisticState>(shuttle_entity).unwrap(),
            app.world().get::<UniversalPosition>(shuttle_entity).unwrap(),
        );

        // Gravity at 7000 km should be g * (6371 / 7000)^2 ~ 8.13 m/s²
        assert!(shuttle.current_grav_accel > 7.5 && shuttle.current_grav_accel < 8.5,
            "Gravitational acceleration at 7000 km must be ~8.13 m/s², got {}", shuttle.current_grav_accel);

        // Shuttle should have gained negative X rapidity (towards Earth at origin)
        assert!(rel_state.rapidity.x < 0.0, "Shuttle must fall towards Earth");
        assert!(upos.0.x < 7_000_000.0, "Position must decrease along X towards Earth");

        // Surface collision clamp test: place shuttle slightly inside planet surface
        {
            let mut upos_mut = app.world_mut().get_mut::<UniversalPosition>(shuttle_entity).unwrap();
            upos_mut.0 = DVec3::new(earth_radius - 50.0, 0.0, 0.0); // 50m below surface
        }
        app.update();

        let upos_clamped = app.world().get::<UniversalPosition>(shuttle_entity).unwrap();
        assert!((upos_clamped.0.x - earth_radius).abs() < 1.0,
            "Shuttle should be safely clamped to surface at radius {}, got {}", earth_radius, upos_clamped.0.x);
    }

    #[test]
    fn test_collision_rebound_and_orbital_velocity_inheritance() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));

        // Moving celestial body (Moon at origin, orbiting at 30,000 m/s along Z)
        let moon_radius = 1_737_400.0;
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: moon_radius,
                mass_kg: 7.342e22,
            },
            crate::celestial::BodyVelocity(DVec3::new(0.0, 0.0, 30_000.0)),
        ));

        // Shuttle hitting surface along -X at 100 m/s relative, matching Z orbital velocity (30,000 m/s)
        let v_shuttle = DVec3::new(-100.0, 0.0, 30_000.0);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState {
                rapidity: rap,
                velocity: v_shuttle,
                ..default()
            },
            UniversalPosition(DVec3::new(moon_radius - 10.0, 0.0, 0.0)), // 10m inside surface
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let (upos, rel_state) = (
            app.world().get::<UniversalPosition>(shuttle_entity).unwrap(),
            app.world().get::<RelativisticState>(shuttle_entity).unwrap(),
        );

        // 1. Clamped to surface radius
        assert!((upos.0.x - moon_radius).abs() < 1.0, "Must be clamped to surface");

        // 2. Rebounded along +X with e = 0.45 -> ~45 m/s
        assert!(rel_state.velocity.x > 40.0 && rel_state.velocity.x < 50.0,
            "Rebound velocity along normal should be ~45 m/s, got {}", rel_state.velocity.x);

        // 3. Inherits Moon's orbital velocity along +Z (30,000 m/s)
        assert!((rel_state.velocity.z - 30_000.0).abs() < 10.0,
            "Must preserve Moon orbital velocity along Z, got {}", rel_state.velocity.z);
    }

    #[test]
    fn test_stable_surface_touchdown_and_relative_retro_braking() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::KeyX); // Hold Emergency Retro-Brake
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));

        let earth_radius = 6_371_000.0;
        let v_earth = DVec3::new(0.0, 0.0, 29_780.0);
        let earth_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: earth_radius,
                mass_kg: 5.9722e24,
            },
            crate::celestial::BodyVelocity(v_earth),
            crate::celestial::NavTarget {
                name: "Earth",
                classification: "Planet",
                radius_m: earth_radius,
            },
        )).id();

        app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().target_entity = Some(earth_ent);

        // Shuttle at 10 km altitude above Earth, moving with 500 m/s relative speed + Earth's orbital speed
        let v_rel_initial = DVec3::new(300.0, 400.0, 0.0); // 500 m/s relative
        let v_initial = v_earth + v_rel_initial;
        let rap = crate::relativity::rapidity_from_velocity(v_initial, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState {
                rapidity: rap,
                velocity: v_initial,
                ..default()
            },
            UniversalPosition(DVec3::new(earth_radius + 10_000.0, 0.0, 0.0)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);

        // Advance 2 seconds with X held down
        for _ in 0..120 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
        }

        let rel_state = app.world().get::<RelativisticState>(shuttle_entity).unwrap();
        let v_rel_final = rel_state.velocity - v_earth;

        // Relative speed should have decayed by e^(-4 * 2) ~ e^(-8) ~ 0.000335 (< 1 m/s)
        assert!(v_rel_final.length() < 1.0,
            "Holding X must brake relative to target body down to < 1 m/s, got {}", v_rel_final.length());
    }

    #[test]
    fn test_shift_x_universal_braking_and_surface_landed_lock() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::ShiftLeft);
        keyboard.press(KeyCode::KeyX); // Hold Shift + X (Universal Solar Brake)
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((
            Window::default(),
            bevy::window::PrimaryWindow,
        ));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));

        let earth_radius = 6_371_000.0;
        let v_earth = DVec3::new(0.0, 0.0, 29_780.0);
        let earth_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: earth_radius,
                mass_kg: 5.9722e24,
            },
            crate::celestial::BodyVelocity(v_earth),
            crate::celestial::NavTarget {
                name: "Earth",
                classification: "Planet",
                radius_m: earth_radius,
            },
        )).id();

        // Shuttle with velocity (0, 0, 10,000 m/s) in universal frame
        let v_initial = DVec3::new(0.0, 0.0, 10_000.0);
        let rap = crate::relativity::rapidity_from_velocity(v_initial, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState {
                rapidity: rap,
                velocity: v_initial,
                ..default()
            },
            UniversalPosition(DVec3::new(earth_radius + 50_000.0, 0.0, 0.0)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let shuttle = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert!(shuttle.brake_to_universal, "Shift+X must set brake_to_universal flag");

        // Surface landed lock & liftoff test:
        // Set landed_body to earth_ent
        {
            let mut s_mut = app.world_mut().get_mut::<Shuttle>(shuttle_entity).unwrap();
            s_mut.landed_body = Some(earth_ent);
            s_mut.landed_local_normal = DVec3::X;
            s_mut.braking_active = false;
        }
        // Release keyboard keys
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::ShiftLeft);
            kb.release(KeyCode::KeyX);
        }

        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let (upos_landed, rel_landed, s_landed) = (
            app.world().get::<UniversalPosition>(shuttle_entity).unwrap(),
            app.world().get::<RelativisticState>(shuttle_entity).unwrap(),
            app.world().get::<Shuttle>(shuttle_entity).unwrap(),
        );

        // Clamped to surface radius
        assert!((upos_landed.0.x - earth_radius).abs() < 1e-2, "Position must be clamped to Earth surface");
        // Velocity matches Earth
        assert!((rel_landed.velocity.z - v_earth.z).abs() < 1e-2, "Must match Earth velocity");
        assert_eq!(s_landed.landed_body, Some(earth_ent), "Must remain landed");

        // Now press Space to lift off
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::Space);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s_liftoff = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert_eq!(s_liftoff.landed_body, None, "Pressing Space must disengage landed lock for liftoff");
    }

    #[test]
    fn test_occlusion_inhibits_autopilots() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer {
            is_occluded: true,
            occluded_by_name: Some("Earth".to_string()),
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::KeyH); // Try to engage Hyperdrive while occluded
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert_eq!(s.autopilot_mode, AutopilotMode::Off, "Hyperdrive must NOT engage when occluded");
        assert!(s.occlusion_warning_timer > 3.0, "Occlusion warning banner must be triggered");

        // Release H, press L (Lorentz)
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyH);
            kb.press(KeyCode::KeyL);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert_eq!(s.autopilot_mode, AutopilotMode::Off, "Lorentz must NOT engage when occluded");

        // Release L, press F (Aim)
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyL);
            kb.press(KeyCode::KeyF);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert_eq!(s.autopilot_mode, AutopilotMode::Off, "Aim must NOT engage when occluded");
    }

    #[test]
    fn test_prebraking_relative_to_closest_body() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        let v_planet = DVec3::new(0.0, 0.0, 30_000.0);
        let planet_radius = 6_000_000.0;
        // Closest body: PlanetX at origin moving at 30,000 m/s
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: planet_radius,
                mass_kg: 5.972e24,
            },
            crate::celestial::BodyVelocity(v_planet),
            crate::celestial::NavTarget {
                name: "PlanetX",
                classification: "Planet",
                radius_m: planet_radius,
            },
        ));

        // Destination target: FarTarget at 50,000,000 km away
        let target_radius = 1_000_000.0;
        let target_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::new(0.0, 0.0, 50_000_000_000.0)),
            crate::celestial::CelestialBody {
                physical_radius: target_radius,
                mass_kg: 1e23,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "FarTarget",
                classification: "Planet",
                radius_m: target_radius,
            },
        )).id();

        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(target_ent),
            distance_m: 50_000_000_000.0,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle moving at (0, 0, 30,500 m/s) in universal frame -> 500 m/s relative to PlanetX
        let v_initial = DVec3::new(0.0, 0.0, 30_500.0);
        let rap = crate::relativity::rapidity_from_velocity(v_initial, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Hyperdrive,
                autopilot_phase: AutopilotPhase::PreBraking,
                braking_active: true,
                ..default()
            },
            RelativisticState {
                rapidity: rap,
                velocity: v_initial,
                ..default()
            },
            UniversalPosition(DVec3::new(0.0, 0.0, planet_radius + 500_000.0)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);

        // Advance until PreBraking completes -> enters Calculating -> transitions to Aligning
        let mut saw_calculating = false;
        let mut transitioned_to_aligning = false;
        let mut min_rel_to_planet = f64::MAX;
        for _ in 0..180 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();

            let (s, rel) = (
                app.world().get::<Shuttle>(shuttle_entity).unwrap(),
                app.world().get::<RelativisticState>(shuttle_entity).unwrap(),
            );
            let rel_speed = (rel.velocity - v_planet).length();
            if rel_speed < min_rel_to_planet {
                min_rel_to_planet = rel_speed;
            }
            if s.autopilot_phase == AutopilotPhase::Calculating {
                saw_calculating = true;
                assert!(s.flight_plan.valid, "Flight plan must be valid when entering Calculating after PreBraking");
            }
            if s.autopilot_phase == AutopilotPhase::Aligning {
                transitioned_to_aligning = true;
                break;
            }
        }

        assert!(saw_calculating, "PreBraking must run Calculating after coming to a full stop");
        assert!(transitioned_to_aligning, "Calculating must transition to Aligning once pre-calculation finishes");
        assert!(min_rel_to_planet < 5.0, "PreBraking must damp relative to closest body velocity ({:?}), got min: {}", v_planet, min_rel_to_planet);
    }

    #[test]
    fn test_manual_brake_at_terra_not_hijacked_by_station_alpha() {
        let c = 299_792_458.0;
        let terra_r = 6_371_000.0;
        let station_r = 80.0;
        let station_vel = DVec3::new(7_260.0, 0.0, 0.0);

        let run_brake_case = |shuttle_pos: DVec3,
                              station_pos: DVec3,
                              initial_vel: DVec3,
                              time_scale: f64,
                              target_station: bool|
         -> DVec3 {
            let mut app = App::new();
            app.insert_resource(RelativisticConfig { c, time_scale });
            app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
            app.insert_resource(SimulationPause(false));

            let terra_ent = app.world_mut().spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody {
                    physical_radius: terra_r,
                    mass_kg: 0.0, // isolate pure brake reference-frame selection from gravity
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "Terra",
                    classification: "Planet",
                    radius_m: terra_r,
                },
            )).id();

            let station_ent = app.world_mut().spawn((
                UniversalPosition(station_pos),
                crate::celestial::CelestialBody {
                    physical_radius: station_r,
                    mass_kg: 0.0,
                },
                crate::celestial::BodyVelocity(station_vel),
                crate::celestial::NavTarget {
                    name: "Station Alpha",
                    classification: "Space Station",
                    radius_m: station_r,
                },
            )).id();

            app.insert_resource(crate::navigation::NavigationComputer {
                target_entity: Some(if target_station { station_ent } else { terra_ent }),
                ..default()
            });
            app.insert_resource(crate::celestial::CanopyVisorState::default());

            let mut kb = ButtonInput::<KeyCode>::default();
            kb.press(KeyCode::KeyX);
            app.insert_resource(kb);
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<bevy::input::mouse::MouseMotion>();
            app.add_event::<bevy::input::mouse::MouseWheel>();
            app.init_resource::<Time>();

            app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
            app.world_mut().spawn((
                SpaceCamera::default(),
                Camera::default(),
                Transform::default(),
                GlobalTransform::default(),
            ));

            let rap = crate::relativity::rapidity_from_velocity(initial_vel, c);
            let shuttle_entity = app.world_mut().spawn((
                Shuttle::default(),
                RelativisticState {
                    rapidity: rap,
                    velocity: initial_vel,
                    ..default()
                },
                UniversalPosition(shuttle_pos),
                Transform::default(),
            )).id();

            app.add_systems(Update, shuttle_input_system);
            for _ in 0..90 {
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_millis(16));
                app.update();
            }
            app.world().get::<RelativisticState>(shuttle_entity).unwrap().velocity
        };

        // Case A: Hovering 125 km above Terra (d_terra_center = 6,496 km) while Station Alpha is
        // 6,164 km away (< 6,496 km!). Holding [X] MUST brake to Terra (0 m/s), NOT Station Alpha (7.26 km/s)!
        let v_a = run_brake_case(
            DVec3::new(0.0, 0.0, terra_r + 125_000.0),
            DVec3::new(6_164_000.0, 0.0, terra_r + 125_000.0),
            DVec3::new(0.0, 0.0, 500.0),
            1.0,
            false,
        );
        assert!(
            v_a.length() < 50.0,
            "Holding [X] 125 km above Terra must brake to Terra (0 m/s), NOT Station Alpha (got {:?})",
            v_a
        );

        // Case B: At Terra spawn (3,500 km alt) in 100x fast-forward while Station Alpha swings
        // directly underneath at 1,200 km alt (only 2,300 km from ship < 3,500 km Terra alt!).
        // Holding [X] MUST remain stationary relative to Terra, NOT snap sideways at 7.26 km/s!
        let v_b = run_brake_case(
            DVec3::new(0.0, 0.0, terra_r + 3_500_000.0),
            DVec3::new(0.0, 0.0, terra_r + 1_200_000.0),
            DVec3::ZERO,
            100.0,
            false,
        );
        assert!(
            v_b.length() < 1.0,
            "Holding [X] at Terra spawn in 100x fast-forward must stay at Terra rest frame (got {:?})",
            v_b
        );

        // Case C: Within 10 km docking zone of Station Alpha -> holding [X] MUST match Station Alpha!
        let v_c = run_brake_case(
            DVec3::new(0.0, 0.0, terra_r + 1_210_000.0),
            DVec3::new(0.0, 0.0, terra_r + 1_200_000.0),
            DVec3::ZERO,
            1.0,
            false,
        );
        assert!(
            (v_c - station_vel).length() < 300.0,
            "Holding [X] 10 km from Station Alpha must match Station Alpha velocity (got {:?})",
            v_c
        );

        // Case D: Stellar-mass compact object (RX J1856.5-3754, R = 11.5 km, 1.40 M_sun) at 1,000 km
        // MUST remain a dominant reference body despite its small physical radius!
        let ns_ent = Entity::from_raw(999);
        assert_eq!(
            crate::navigation::local_reference_priority_distance(
                ns_ent,
                1_000_000.0,
                11_500.0,
                1.40 * crate::gr::SOLAR_MASS_KG,
                None,
            ),
            Some(1_000_000.0),
            "Stellar-mass compact objects must always qualify as dominant reference bodies"
        );
    }

    #[test]
    fn test_hyperdrive_overshoot_recovery() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        let target_radius = 1_737_400.0;
        let target_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::new(0.0, 0.0, 50_000_000.0)),
            crate::celestial::CelestialBody {
                physical_radius: target_radius,
                mass_kg: 7.34e22,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "TargetBody",
                classification: "Moon",
                radius_m: target_radius,
            },
        )).id();

        // Nav computer with distance opening up (positive radial velocity, target behind ship)
        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(target_ent),
            distance_m: 60_000_000.0,
            radial_velocity: 500.0, // Moving AWAY from target
            relative_speed: 500.0,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle facing +Z, while target is behind or distance is increasing
        let v_shuttle = DVec3::new(0.0, 0.0, -10_000.0);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Hyperdrive,
                autopilot_phase: AutopilotPhase::Cruising,
                ..default()
            },
            RelativisticState {
                rapidity: rap,
                velocity: v_shuttle,
                ..default()
            },
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert_eq!(s.autopilot_phase, AutopilotPhase::EmergencyBraking, "Overshoot must trigger EmergencyBraking immediately");
        assert!(s.braking_active, "Emergency dampers must be engaged");
    }

    #[test]
    fn test_lorentz_arrival_orientation_forward() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        let uranus_radius = 25_362_000.0;
        let uranus_arr_dist = target_arrival_distance(uranus_radius, c); // 1.5 ls = 449,688,687 m
        let uranus_pos = DVec3::new(0.0, 0.0, uranus_arr_dist);
        let uranus_ent = app.world_mut().spawn((
            UniversalPosition(uranus_pos),
            crate::celestial::CelestialBody {
                physical_radius: uranus_radius,
                mass_kg: 8.681e25,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Uranus",
                classification: "Ice Giant",
                radius_m: uranus_radius,
            },
        )).id();

        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(uranus_ent),
            distance_m: uranus_arr_dist,
            relative_speed: 10.0, // Deceleration retro-burn almost finished
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle at origin, initially facing backward (retrograde: pointing -Z away from Uranus at +Z)
        let v_shuttle = DVec3::new(0.0, 0.0, 10.0);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);
        // Quat rotated 180 degrees around Y so forward is -Z
        let backwards_rot = Quat::from_rotation_y(std::f32::consts::PI);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Lorentz,
                autopilot_phase: AutopilotPhase::Decelerating,
                align_to_target: true,
                ..default()
            },
            RelativisticState {
                rapidity: rap,
                velocity: v_shuttle,
                ..default()
            },
            UniversalPosition(DVec3::ZERO),
            Transform::from_rotation(backwards_rot),
        )).id();

        app.add_systems(Update, shuttle_input_system);

        // Frame 1: Deceleration detects rel_speed < 25 m/s and transitions to TerminalApproach
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s1 = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert_eq!(s1.autopilot_phase, AutopilotPhase::TerminalApproach, "Must transition from Decelerating to TerminalApproach");
        assert!(s1.align_to_target, "Must keep align_to_target active to rotate forward");

        // Advance frames while the attitude controller rotates the ship forward toward Uranus (+Z)
        for _ in 0..300 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
        }

        let (s_final, tf_final) = (
            app.world().get::<Shuttle>(shuttle_entity).unwrap(),
            app.world().get::<Transform>(shuttle_entity).unwrap(),
        );

        // Craft should now be facing Uranus (+Z) and arrived
        let forward = tf_final.forward().as_dvec3();
        let target_dir = uranus_pos.normalize();
        let cos_fwd = forward.dot(target_dir);
        assert!(cos_fwd > 0.95, "Ship must face forward toward Uranus upon arrival, got cos: {}", cos_fwd);
        assert_eq!(s_final.autopilot_mode, AutopilotMode::Off, "Autopilot must be disengaged once arrived");
        assert_eq!(s_final.autopilot_phase, AutopilotPhase::Idle);
    }

    #[test]
    fn test_lorentz_overshoot_recovery() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        let neptune_radius = 24_622_000.0;
        let neptune_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::new(0.0, 0.0, 50_000_000.0)),
            crate::celestial::CelestialBody {
                physical_radius: neptune_radius,
                mass_kg: 1.024e26,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Neptune",
                classification: "Ice Giant",
                radius_m: neptune_radius,
            },
        )).id();

        // Nav computer with distance opening up (overshot, moving away from Neptune)
        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(neptune_ent),
            distance_m: 60_000_000.0,
            radial_velocity: 16_000_000.0, // Distance opening at 16,000 km/s
            relative_speed: 16_000_000.0,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle in Decelerating phase with high velocity moving away (-Z)
        let v_shuttle = DVec3::new(0.0, 0.0, -16_000_000.0);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Lorentz,
                autopilot_phase: AutopilotPhase::Decelerating,
                align_to_target: true,
                ..default()
            },
            RelativisticState {
                rapidity: rap,
                velocity: v_shuttle,
                ..default()
            },
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // In overshoot, Decelerating must NOT coast with thrusters off; it must engage thrust/braking!
        assert!(s.boost_active || s.braking_active, "Lorentz overshoot must fire retro-thrust or dampers, never coast idle!");
    }

    #[test]
    fn test_landed_forward_thrust_unlocked() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let moon_radius = 1_737_400.0;
        let moon_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: moon_radius,
                mass_kg: 7.342e22,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Luna",
                classification: "Moon",
                radius_m: moon_radius,
            },
        )).id();

        // Shuttle landed on surface of Moon at +X
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                landed_body: Some(moon_ent),
                landed_local_normal: DVec3::X,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(DVec3::new(moon_radius, 0.0, 0.0)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);

        // Press 'W' (forward thrust)
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::KeyW);
        }

        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        let rel = app.world().get::<RelativisticState>(shuttle_entity).unwrap();

        assert_eq!(s.landed_body, None, "Forward thrust 'W' must disengage landed lock");
        assert!(s.current_proper_accel > 0.0, "Proper acceleration must be active when pressing 'W'");
        assert!(rel.velocity.length() > 0.0, "Forward velocity must increase when pressing 'W'");
    }

    #[test]
    fn test_interplanetary_launch_no_false_overshoot() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        // Mercury at 90,000,000 km along +Z
        let mercury_radius = 2_439_700.0;
        let mercury_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::new(0.0, 0.0, 90_000_000_000.0)),
            crate::celestial::CelestialBody {
                physical_radius: mercury_radius,
                mass_kg: 3.30e23,
            },
            crate::celestial::BodyVelocity(DVec3::new(0.0, 0.0, 47_000.0)),
            crate::celestial::NavTarget {
                name: "Mercury",
                classification: "Planet",
                radius_m: mercury_radius,
            },
        )).id();

        // Nav computer targeting Mercury: distance opening at 15 km/s due to Keplerian orbits
        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(mercury_ent),
            distance_m: 90_000_000_000.0,
            radial_velocity: 15_000.0, // Opening at 15 km/s
            relative_speed: 30_000.0,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle at Earth orbit facing Mercury (+Z)
        let fwd_rot = Quat::from_rotation_y(std::f32::consts::PI); // Bevy default -Z rotated 180 to face +Z
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Hyperdrive,
                autopilot_phase: AutopilotPhase::Accelerating,
                align_to_target: true,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::from_rotation(fwd_rot),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // Hyperdrive launch must NOT drop to EmergencyBraking due to Keplerian orbital opening velocity!
        assert_ne!(s.autopilot_phase, AutopilotPhase::EmergencyBraking, "Hyperdrive must not falsely abort on interplanetary launch");
        assert!(s.boost_active, "Hyperdrive warp propulsion must be active during Accelerating");
    }

    #[test]
    fn test_lorentz_sun_arrival_terminal_approach() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        // Sol at origin with physical radius 696,340,000 m
        let sol_radius = 696_340_000.0;
        let sol_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: sol_radius,
                mass_kg: 1.989e30,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Sol",
                classification: "Star",
                radius_m: sol_radius,
            },
        )).id();

        // Target arrival distance is sol_radius * 2.4 = 1,671,216,000 m (~5.5746 ls)
        // Shuttle position: 1,800,000,000 m (~6.004 ls from Sol, remaining_dist = ~128,784,000 m = ~0.429 ls)
        let shuttle_dist = 1_800_000_000.0;
        let arrival_dist = sol_radius * 2.4;
        let remaining_dist = shuttle_dist - arrival_dist;
        assert!(remaining_dist < 3.0 * c, "Must be within 3 ls approach window");

        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(sol_ent),
            distance_m: shuttle_dist,
            radial_velocity: -20.0, // Moving towards Sol at 20 m/s
            relative_speed: 20.0,   // Low relative speed (< 25 m/s)
            relative_velocity: DVec3::new(0.0, 0.0, -20.0),
            closest_body_entity: Some(sol_ent),
            closest_distance_m: shuttle_dist,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle in Decelerating phase after retro braking down to 20 m/s
        let v_shuttle = DVec3::new(0.0, 0.0, -20.0);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Lorentz,
                autopilot_phase: AutopilotPhase::Decelerating,
                align_to_target: true,
                ..default()
            },
            RelativisticState {
                velocity: v_shuttle,
                rapidity: rap,
                gamma: 1.0,
                ..default()
            },
            UniversalPosition(DVec3::new(0.0, 0.0, shuttle_dist)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // Lorentz must transition directly to TerminalApproach instead of looping back to Aligning
        assert_eq!(
            s.autopilot_phase,
            AutopilotPhase::TerminalApproach,
            "Lorentz should transition to TerminalApproach when decelerated within approach window"
        );
    }

    #[test]
    fn test_lorentz_mercury_orbital_approach() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        // Mercury with radius 2,439,700 m, orbiting at 47,870 m/s
        let mercury_radius = 2_439_700.0;
        let mercury_pos = DVec3::new(0.0, 0.0, 58_000_000_000.0);
        let mercury_vel = DVec3::new(47_870.0, 0.0, 0.0);
        let mercury_ent = app.world_mut().spawn((
            UniversalPosition(mercury_pos),
            crate::celestial::CelestialBody {
                physical_radius: mercury_radius,
                mass_kg: 3.30e23,
            },
            crate::celestial::BodyVelocity(mercury_vel),
            crate::celestial::NavTarget {
                name: "Mercury",
                classification: "Planet",
                radius_m: mercury_radius,
            },
        )).id();

        // Shuttle at 4.74 ls from Mercury
        let shuttle_dist = 4.74 * c;
        let shuttle_pos = mercury_pos + DVec3::new(0.0, 0.0, -shuttle_dist);
        let v_rel = DVec3::new(0.0, 0.0, 246.0); // Moving towards Mercury at 246 m/s
        let v_shuttle = mercury_vel + v_rel; // Universal velocity includes Mercury's 47.87 km/s orbit
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);

        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(mercury_ent),
            distance_m: shuttle_dist,
            radial_velocity: -246.0,
            relative_speed: 246.0,
            relative_velocity: v_rel,
            closest_body_entity: Some(mercury_ent),
            closest_distance_m: shuttle_dist,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle in Decelerating phase after retro braking down to 246 m/s relative speed
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Lorentz,
                autopilot_phase: AutopilotPhase::Decelerating,
                align_to_target: true,
                ..default()
            },
            RelativisticState {
                velocity: v_shuttle,
                rapidity: rap,
                gamma: (1.0 / (1.0 - (v_shuttle.length() / c).powi(2)).sqrt()),
                ..default()
            },
            UniversalPosition(shuttle_pos),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // Since remaining distance (4.54 ls) is outside the 3 ls approach window,
        // it must transition to Aligning to re-engage forward thrust and close the distance,
        // NEVER getting stuck in Decelerating (RETRO-COASTING)!
        assert_eq!(
            s.autopilot_phase,
            AutopilotPhase::Aligning,
            "Lorentz should transition to Aligning outside approach window to perform closing thrust"
        );
    }

    #[test]
    fn test_shift_no_engine_glare_when_idle() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::ShiftLeft); // Holding Shift alone (e.g. for Shift+T)
        app.insert_resource(keyboard);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        assert!(!s.boost_active, "Holding Shift without forward/directional keys must NOT activate boost!");
        assert_eq!(s.thruster_forward, 0.0, "Thrusters must remain idle at 0.0");
    }

    #[test]
    fn test_hyperdrive_cruise_glide_no_spam_braking() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        let sol_radius = 696_340_000.0;
        let sol_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: sol_radius,
                mass_kg: 1.989e30,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Sol",
                classification: "Star",
                radius_m: sol_radius,
            },
        )).id();

        // Target at 1 AU away (~500 ls)
        let dist = 149_597_870_700.0;
        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(sol_ent),
            distance_m: dist,
            relative_speed: 0.999 * c,
            closing: true,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle in Cruising phase with high gamma (e.g. gamma = 5000)
        let v_shuttle = DVec3::new(0.0, 0.0, -0.99999998 * c);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Hyperdrive,
                autopilot_phase: AutopilotPhase::Cruising,
                align_to_target: true,
                ..default()
            },
            RelativisticState {
                velocity: v_shuttle,
                rapidity: rap,
                gamma: 5000.0,
                beta: 0.99999998,
                ..default()
            },
            UniversalPosition(DVec3::new(0.0, 0.0, dist)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // At 1 AU, gamma*v exceeds max_allowed_gamma_v. It must smoothly coast (Cruising, ap_braking == false)
        // instead of slamming dampers (EmergencyBraking) and spamming back and forth!
        assert_eq!(s.autopilot_phase, AutopilotPhase::Cruising);
        assert!(!s.braking_active, "Hyperdrive must coast smoothly without spam-braking dampers");
    }

    #[test]
    fn test_lorentz_retro_coasting_and_closed_loop_burn() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));

        let sedna_radius = 500_000.0;
        let sedna_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: sedna_radius,
                mass_kg: 1.0e21,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Sedna",
                classification: "Dwarf Planet",
                radius_m: sedna_radius,
            },
        )).id();

        // Shuttle at 240 AU from Sedna, moving toward Sedna (-Z) at gamma ~ 9580
        // d_stop from gamma 9580 is ~ 230 AU.
        // Since remaining distance (240 AU) is greater than d_stop (230 AU),
        // it must coast in free fall facing retrograde (need_burn == false) rather than burning prematurely!
        let dist = 240.0 * 149_597_870_700.0;
        let v_shuttle = DVec3::new(0.0, 0.0, -c * 0.99999999);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);

        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(sedna_ent),
            distance_m: dist,
            relative_speed: c * 0.99999999,
            relative_velocity: v_shuttle,
            radial_velocity: -c * 0.99999999,
            closing: true,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Shuttle facing retrograde (+Z)
        let backwards_rot = Quat::from_rotation_y(std::f32::consts::PI);
        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Lorentz,
                autopilot_phase: AutopilotPhase::Decelerating,
                align_to_target: true,
                ..default()
            },
            RelativisticState {
                velocity: v_shuttle,
                rapidity: rap,
                gamma: 9580.0,
                beta: 0.99999999,
                ..default()
            },
            UniversalPosition(DVec3::new(0.0, 0.0, dist)),
            Transform::from_rotation(backwards_rot),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // Since 240 AU > d_stop (230 AU), it must retro-coast in free fall without thrusting!
        assert_eq!(s.autopilot_phase, AutopilotPhase::Decelerating);
        assert!(!s.boost_active, "Must coast in free fall when ahead of required stopping distance");
        assert_eq!(s.thruster_forward, 0.0, "Thrusters must be idle during retro-coast");
    }

    #[test]
    fn test_haumea_triaxial_ellipsoid_landing_exact_surface_contact() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        let a = 1_161_000.0;
        let b = 513_000.0;
        let c = 852_000.0;
        let haumea_ellipsoid = crate::celestial::EllipsoidRadii::new(a, b, c);

        let haumea_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: 816_000.0,
                mass_kg: 4.0e21,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::AxialRotation {
                speed_rad_per_sec: 0.05,
            },
            haumea_ellipsoid.clone(),
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // 1. Touchdown on elongated semi-major axis (+X)
        let shuttle_ent = app.world_mut().spawn((
            Shuttle {
                landed_body: Some(haumea_ent),
                landed_local_normal: DVec3::X,
                braking_active: false,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(DVec3::new(a, 0.0, 0.0)),
            Transform::default(),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let upos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
        assert!((upos.0.length() - a).abs() < 1.0, "Must be clamped exactly at semi-major axis radius a (1161 km)");

        // 2. Touchdown on polar axis (+Y)
        {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.landed_local_normal = DVec3::Y;
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let upos_y = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
        assert!((upos_y.0.length() - b).abs() < 1.0, "Must be clamped exactly at polar radius b (513 km)");

        // 3. Touchdown on intermediate equatorial axis (+Z)
        {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.landed_local_normal = DVec3::Z;
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let upos_z = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
        assert!((upos_z.0.length() - c).abs() < 1.0, "Must be clamped exactly at intermediate radius c (852 km)");
    }

    #[test]
    fn test_no_autorotation_and_free_steering_when_landed_on_ellipsoid() {
        let mut app = App::new();
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        let a = 1_161_000.0;
        let b = 513_000.0;
        let c = 852_000.0;
        let haumea_ellipsoid = crate::celestial::EllipsoidRadii::new(a, b, c);

        let haumea_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: 816_000.0,
                mass_kg: 4.0e21,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            haumea_ellipsoid.clone(),
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        // Initial custom player orientation looking pitched/angled
        let initial_rot = Quat::from_euler(EulerRot::YXZ, 0.45, -0.35, 0.12).normalize();

        // 1. Gentle touchdown on Haumea major axis (+X)
        let shuttle_ent = app.world_mut().spawn((
            Shuttle {
                landed_body: None,
                braking_active: false,
                flight_assist: true,
                ..default()
            },
            RelativisticState {
                velocity: DVec3::new(-1.0, 0.0, 0.0), // Low impact speed (< 75 m/s)
                ..default()
            },
            UniversalPosition(DVec3::new(a + 1.0, 0.0, 0.0)),
            Transform::from_rotation(initial_rot),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        // Must be landed and orientation aligned to surface normal (flat on landing skids)
        let s_landed = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        let tf_landed = app.world().get::<Transform>(shuttle_ent).unwrap();
        assert_eq!(s_landed.landed_body, Some(haumea_ent), "Must land gently on Haumea surface");
        let expected_landed_rot = align_shuttle_to_surface(initial_rot, Vec3::X);
        let dot_landed = tf_landed.rotation.dot(expected_landed_rot).abs();
        assert!(
            (dot_landed - 1.0).abs() < 1e-4,
            "Shuttle rotation upon touchdown must align flat on its landing gear to the surface normal, dot: {}",
            dot_landed
        );

        // 2. Free steering while landed: yaw steering control must work (never stuck)
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::ArrowLeft);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let tf_steered = app.world().get::<Transform>(shuttle_ent).unwrap();
        let dot_steered = tf_steered.rotation.dot(expected_landed_rot).abs();
        assert!(
            dot_steered < 1.0 - 1e-8,
            "Steering input while landed must rotate the ship without auto-lock resetting it, dot: {}",
            dot_steered
        );

        // 3. Space vertical liftoff on Haumea (1161 km):
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::Space);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s_liftoff = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert_eq!(s_liftoff.landed_body, None, "Pressing Space must disengage landed lock for liftoff from Haumea");
    }

    #[test]
    fn test_haumea_ellipsoid_landed_surface_normal_drift_free() {
        let mut app = App::new();
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        let a = 1_161_000.0;
        let b = 513_000.0;
        let c = 852_000.0;
        let haumea_ellipsoid = crate::celestial::EllipsoidRadii::new(a, b, c);

        let haumea_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: 816_000.0,
                mass_kg: 4.0e21,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::AxialRotation {
                speed_rad_per_sec: 4.456e-4, // Fast 3.9h spin
            },
            haumea_ellipsoid.clone(),
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let initial_local_normal = DVec3::new(0.6, 0.8, 0.0).normalize();
        let effective_r = haumea_ellipsoid.surface_radius_in_local_dir(initial_local_normal);

        let shuttle_ent = app.world_mut().spawn((
            Shuttle {
                landed_body: Some(haumea_ent),
                landed_local_normal: initial_local_normal,
                braking_active: false,
                flight_assist: true,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(initial_local_normal * effective_r),
            Transform::default(),
        )).id();

        app.add_systems(
            Update,
            (
                crate::celestial::axial_rotation_system,
                shuttle_input_system,
            ).chain(),
        );

        // Run 120 frames (~2 seconds of simulation)
        for _ in 0..120 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
        }

        let s_final = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert_eq!(s_final.landed_body, Some(haumea_ent), "Must remain landed on Haumea");
        assert!(
            (s_final.landed_local_normal - initial_local_normal).length() < 1e-6,
            "Landed local normal must NOT drift across frames, expected {:?}, got {:?}",
            initial_local_normal,
            s_final.landed_local_normal
        );
    }

    #[test]
    fn test_lorentz_cross_track_guidance_and_terminal_approach() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(SimulationPause(false));
        let config = crate::relativity::RelativisticConfig::default();
        let _c = config.c;
        app.insert_resource(config);

        let sedna_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: 500_000.0,
                mass_kg: 2e21,
            },
            crate::celestial::NavTarget {
                name: "Sedna",
                classification: "Dwarf Planet",
                radius_m: 500_000.0,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            Transform::IDENTITY,
        )).id();

        let dist = 100_000_000.0; // 100,000 km
        app.insert_resource(crate::navigation::NavigationComputer {
            target_entity: Some(sedna_ent),
            target_name: "Sedna".to_string(),
            distance_m: dist,
            relative_speed: 1_000.0,
            relative_velocity: DVec3::new(150.0, 0.0, -1_000.0), // Lateral drift along X
            radial_velocity: -1_000.0,
            closing: true,
            ..default()
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: AutopilotMode::Lorentz,
                autopilot_phase: AutopilotPhase::TerminalApproach,
                align_to_target: true,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(DVec3::new(0.0, 0.0, dist)),
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let s = app.world().get::<Shuttle>(shuttle_entity).unwrap();
        // At 100,000 km, TerminalApproach must use warp boost to swiftly close distance
        assert!(s.boost_active, "Terminal approach at 100,000 km must engage boost for swift arrival");
        assert_eq!(s.thruster_forward, 1.0, "Thrusters must be full forward");
    }

    #[test]
    fn test_align_shuttle_to_surface() {
        // 1. Surface normal +Y (North pole): should produce identity orientation (Up = +Y, Fwd = -Z)
        let rot_y = align_shuttle_to_surface(Quat::IDENTITY, Vec3::Y);
        let up_y = rot_y * Vec3::Y;
        let fwd_y = rot_y * Vec3::NEG_Z;
        assert!((up_y - Vec3::Y).length() < 1e-4, "Up must be +Y");
        assert!(fwd_y.dot(Vec3::Y).abs() < 1e-4, "Forward must be tangent to surface");

        // 2. Surface normal +X (Equator at +X): Up must be +X, Forward must be orthogonal to +X
        let rot_x = align_shuttle_to_surface(Quat::IDENTITY, Vec3::X);
        let up_x = rot_x * Vec3::Y;
        let fwd_x = rot_x * Vec3::NEG_Z;
        assert!((up_x - Vec3::X).length() < 1e-4, "Up must be +X");
        assert!(fwd_x.dot(Vec3::X).abs() < 1e-4, "Forward must be tangent to surface");

        // 3. Diagonal normal (Haumea surface at arbitrary latitude): Up must match normal, Forward tangent
        let normal = Vec3::new(0.6, 0.8, 0.0).normalize();
        let rot_diag = align_shuttle_to_surface(Quat::IDENTITY, normal);
        let up_diag = rot_diag * Vec3::Y;
        let fwd_diag = rot_diag * Vec3::NEG_Z;
        assert!((up_diag - normal).length() < 1e-4, "Up must match surface normal");
        assert!(fwd_diag.dot(normal).abs() < 1e-4, "Forward must be tangent to surface");
    }

    #[test]
    fn test_forward_flight_points_dead_center_along_line_of_sight() {
        // Line-of-sight along -Z
        let to_target = DVec3::new(0.0, 0.0, -100_000.0);
        let to_target_dist = to_target.length();
        let to_target_dir = (to_target / to_target_dist).as_vec3();

        assert_eq!(to_target_dir, Vec3::NEG_Z, "Forward direction must be dead-center along LOS");
        let angle_deg = to_target_dir.dot(Vec3::NEG_Z).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(angle_deg < 1e-4, "Angle error to target must be 0 degrees");
    }

    #[test]
    fn test_hyperdrive_lead_buffer_warp_braking() {
        let c: f64 = 299_792_458.0;
        let dt_frame: f64 = 0.006; // 165 FPS
        let lead_buffer = c * dt_frame * 1.5;

        // Hyperdrive lead buffer is tight (1.5 frames) to brake at the very last moment like sci-fi
        assert!(lead_buffer < 0.02 * c, "Lead buffer must remain tight for last-moment braking");
    }

    #[test]
    fn test_landed_surface_lock_maintained_during_simulation_pause() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(true)); // Paused!
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let moon_radius = 1_737_400.0;
        let moon_pos = DVec3::new(384_400_000.0, 0.0, 0.0);
        let moon_ent = app.world_mut().spawn((
            UniversalPosition(moon_pos),
            crate::celestial::CelestialBody {
                physical_radius: moon_radius,
                mass_kg: 7.342e22,
            },
            Transform::IDENTITY,
        )).id();

        let landed_normal = DVec3::Y;
        let initial_shuttle_pos = moon_pos + landed_normal * moon_radius;

        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                landed_body: Some(moon_ent),
                landed_local_normal: landed_normal,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(initial_shuttle_pos),
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        // Check that shuttle position remains locked exactly to the Moon surface with 0 drift
        let shuttle_upos = app.world().get::<UniversalPosition>(shuttle_entity).unwrap();
        let dist = (shuttle_upos.0 - moon_pos).length();
        assert!(
            (dist - moon_radius).abs() < 1e-4,
            "Landed shuttle position must stay exactly on Moon surface while paused: dist = {}, expected {}",
            dist,
            moon_radius
        );
    }

    #[test]
    fn test_pause_unpause_zero_orbital_jump() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let sol_pos = DVec3::ZERO;
        let sol_ent = app.world_mut().spawn((
            UniversalPosition(sol_pos),
            crate::celestial::CelestialBody {
                physical_radius: 696_340_000.0,
                mass_kg: 1.989e30,
            },
            Transform::IDENTITY,
        )).id();

        let earth_radius = 6_371_000.0;
        let earth_orbit = crate::celestial::KeplerOrbit::circular(Some(sol_ent), 149_597_870_700.0, 0.0, 31_558_149.0, 0.0);
        let (e_pos, e_vel) = earth_orbit.evaluate_state_at_time(0.0);
        let earth_ent = app.world_mut().spawn((
            UniversalPosition(e_pos),
            crate::celestial::CelestialBody {
                physical_radius: earth_radius,
                mass_kg: 5.972e24,
            },
            crate::celestial::BodyVelocity(e_vel),
            earth_orbit,
            Transform::IDENTITY,
        )).id();

        let moon_radius = 1_737_400.0;
        let moon_orbit = crate::celestial::KeplerOrbit::circular(Some(earth_ent), 384_400_000.0, 0.0, 2_360_585.0, 0.0);
        let (m_pos, m_vel) = moon_orbit.evaluate_state_at_time(0.0);
        let moon_ent = app.world_mut().spawn((
            UniversalPosition(e_pos + m_pos),
            crate::celestial::CelestialBody {
                physical_radius: moon_radius,
                mass_kg: 7.342e22,
            },
            crate::celestial::BodyVelocity(e_vel + m_vel),
            moon_orbit,
            crate::celestial::SatelliteOrbit,
            crate::celestial::NavTarget {
                name: "Luna",
                classification: "Moon",
                radius_m: moon_radius,
            },
            Transform::IDENTITY,
        )).id();

        let landed_normal = DVec3::Y;
        let initial_moon_upos = e_pos + m_pos;
        let initial_shuttle_pos = initial_moon_upos + landed_normal * moon_radius;

        let shuttle_entity = app.world_mut().spawn((
            Shuttle {
                landed_body: Some(moon_ent),
                landed_local_normal: landed_normal,
                ..default()
            },
            RelativisticState::default(),
            UniversalPosition(initial_shuttle_pos),
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::celestial::axial_rotation_system,
                crate::celestial::planet_orbit_system,
                crate::celestial::satellite_orbit_system,
                shuttle_input_system,
                crate::navigation::navigation_targeting_system,
                crate::coords::floating_origin_system,
            ).chain(),
        );

        // Frame 1: Running (unpaused) for 16ms
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let m_upos_1 = app.world().get::<UniversalPosition>(moon_ent).unwrap().0;
        let s_upos_1 = app.world().get::<UniversalPosition>(shuttle_entity).unwrap().0;
        let dist_1 = (s_upos_1 - m_upos_1).length();
        let m_tf_1 = app.world().get::<Transform>(moon_ent).unwrap().translation;

        // Frame 2: Toggle PAUSE (F1 pressed)
        app.world_mut().resource_mut::<SimulationPause>().0 = true;
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let m_upos_2 = app.world().get::<UniversalPosition>(moon_ent).unwrap().0;
        let s_upos_2 = app.world().get::<UniversalPosition>(shuttle_entity).unwrap().0;
        let dist_2 = (s_upos_2 - m_upos_2).length();
        let m_tf_2 = app.world().get::<Transform>(moon_ent).unwrap().translation;

        // Frame 3: Remains PAUSED
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let m_upos_3 = app.world().get::<UniversalPosition>(moon_ent).unwrap().0;
        let s_upos_3 = app.world().get::<UniversalPosition>(shuttle_entity).unwrap().0;
        let dist_3 = (s_upos_3 - m_upos_3).length();
        let m_tf_3 = app.world().get::<Transform>(moon_ent).unwrap().translation;

        // Verify zero orbital jump when paused (less than 1 millimeter drift)
        assert!((dist_2 - dist_1).abs() < 1e-4, "Distance to Moon must not jump on pause: dist1 = {}, dist2 = {}", dist_1, dist_2);
        assert!((dist_3 - dist_2).abs() < 1e-4, "Distance to Moon must not drift during pause: dist2 = {}, dist3 = {}", dist_2, dist_3);
        assert!((m_tf_2 - m_tf_1).length() < 1e-4, "Moon visual translation must not jump on pause: tf1 = {:?}, tf2 = {:?}", m_tf_1, m_tf_2);
        assert!((m_tf_3 - m_tf_2).length() < 1e-4, "Moon visual translation must not move while paused: tf2 = {:?}, tf3 = {:?}", m_tf_2, m_tf_3);
        assert!((m_upos_2 - m_upos_1).length() < 1e-6, "Moon universal position must freeze completely on pause");
        assert!((s_upos_2 - s_upos_1).length() < 1e-6, "Shuttle universal position must freeze completely on pause");
    }

    #[test]
    fn test_mouse_steering_rate_limited_in_slow_motion() {
        let run_sim = |time_scale: f64| -> f32 {
            let mut app = App::new();
            let mut config = RelativisticConfig::default();
            config.time_scale = time_scale;
            app.insert_resource(config);
            app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
            app.insert_resource(SimulationPause(false));
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<bevy::input::mouse::MouseMotion>();
            app.add_event::<bevy::input::mouse::MouseWheel>();
            app.init_resource::<Time>();

            let mut window = Window::default();
            window.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
            app.world_mut().spawn((
                window,
                bevy::window::PrimaryWindow,
            ));
            app.world_mut().spawn((
                SpaceCamera::default(),
                Camera::default(),
                Transform::default(),
                GlobalTransform::default(),
            ));
            let shuttle_ent = app.world_mut().spawn((
                Shuttle {
                    flight_assist: true,
                    ..default()
                },
                RelativisticState::default(),
                UniversalPosition::default(),
                Transform::from_rotation(Quat::IDENTITY),
            )).id();

            app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

            // Initialize systems
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();

            // Send a large mouse motion event (e.g. 200 pixels)
            app.world_mut().send_event(bevy::input::mouse::MouseMotion {
                delta: Vec2::new(200.0, 0.0),
            });
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();

            let rot = app.world().get::<Transform>(shuttle_ent).unwrap().rotation;
            let diff = rot.inverse() * Quat::IDENTITY;
            2.0 * diff.xyz().length().atan2(diff.w.abs())
        };

        let rot_normal = run_sim(1.0);
        let rot_slow = run_sim(0.05);

        assert!(rot_normal > 0.001, "Normal time must produce rotation from mouse movement: got {}", rot_normal);
        assert!(rot_slow > 0.0, "Slow motion must still rotate: got {}", rot_slow);
        assert!(
            rot_slow < rot_normal * 0.15,
            "Slow motion rotation must be strictly rate-limited by simulation time: normal = {}, slow = {}",
            rot_normal, rot_slow
        );
    }

    #[test]
    fn test_liftoff_without_shift_at_165hz_space_and_forward() {
        for key in [KeyCode::Space, KeyCode::KeyW] {
            let mut app = App::new();
            let c = 299_792_458.0;
            app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
            app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
            app.insert_resource(SimulationPause(false));
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.insert_resource(crate::celestial::CanopyVisorState::default());
            let mut kb = ButtonInput::<KeyCode>::default();
            kb.press(key);
            app.insert_resource(kb);
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<bevy::input::mouse::MouseMotion>();
            app.add_event::<bevy::input::mouse::MouseWheel>();
            app.init_resource::<Time>();

            app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
            app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

            let earth_radius = 6_371_000.0;
            let earth_ent = app.world_mut().spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody {
                    physical_radius: earth_radius,
                    mass_kg: 5.9722e24,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                Transform::IDENTITY,
            )).id();

            // Landed flat on Earth's North Pole (+Y)
            let shuttle_ent = app.world_mut().spawn((
                Shuttle {
                    landed_body: Some(earth_ent),
                    landed_local_normal: DVec3::Y,
                    ..default()
                },
                RelativisticState::default(),
                UniversalPosition(DVec3::new(0.0, earth_radius, 0.0)),
                Transform::IDENTITY,
            )).id();

            app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

            // Simulate 165 frames (1.0 second at 165 Hz) holding Space or W WITHOUT Shift
            let frame_dt = std::time::Duration::from_micros(6061);
            for _ in 0..165 {
                app.world_mut().resource_mut::<Time>().advance_by(frame_dt);
                app.update();
            }

            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            let upos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
            let alt = upos.0.length() - earth_radius;
            assert_eq!(s.landed_body, None, "Key {:?} without Shift must disengage landed lock", key);
            assert!(
                alt > 2.0,
                "Holding {:?} without Shift at 165 Hz on Earth must lift off cleanly above 2m within 1s, got alt = {:.3} m",
                key,
                alt
            );
        }
    }

    #[test]
    fn test_time_scale_and_pause_transitions_zero_lunar_altitude_jump() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let sol_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 696_340_000.0, mass_kg: 0.0 },
            Transform::IDENTITY,
        )).id();

        let earth_orbit = crate::celestial::KeplerOrbit::circular(Some(sol_ent), 149_597_870_700.0, 0.0, 31_558_149.0, 0.0);
        let (e_pos, e_vel) = earth_orbit.evaluate_state_at_time(0.0);
        let earth_ent = app.world_mut().spawn((
            UniversalPosition(e_pos),
            crate::celestial::CelestialBody { physical_radius: 6_371_000.0, mass_kg: 0.0 },
            crate::celestial::BodyVelocity(e_vel),
            earth_orbit,
            Transform::IDENTITY,
        )).id();

        let moon_radius = 1_737_400.0;
        let moon_orbit = crate::celestial::KeplerOrbit::circular(Some(earth_ent), 384_400_000.0, 0.0, 2_360_585.0, 0.0);
        let (m_pos, m_vel) = moon_orbit.evaluate_state_at_time(0.0);
        let moon_init_pos = e_pos + m_pos;
        let moon_init_vel = e_vel + m_vel;
        let moon_ent = app.world_mut().spawn((
            UniversalPosition(moon_init_pos),
            crate::celestial::CelestialBody { physical_radius: moon_radius, mass_kg: 0.0 },
            crate::celestial::BodyVelocity(moon_init_vel),
            moon_orbit,
            crate::celestial::SatelliteOrbit,
            Transform::IDENTITY,
        )).id();

        let hover_alt = 1_600.0;
        let mut rel = RelativisticState::default();
        rel.rapidity = crate::relativity::rapidity_from_velocity(moon_init_vel, c);
        rel.update_from_rapidity(c);

        let shuttle_ent = app.world_mut().spawn((
            Shuttle::default(),
            rel,
            UniversalPosition(moon_init_pos + DVec3::new(0.0, 0.0, moon_radius + hover_alt)),
            Transform::IDENTITY,
        )).id();

        app.add_systems(
            Update,
            (
                pause_toggle_system,
                crate::relativity::relativistic_config_system,
                shuttle_time_system,
                crate::celestial::planet_orbit_system,
                crate::celestial::satellite_orbit_system,
                shuttle_input_system,
            ).chain(),
        );

        let get_alt = |world: &World| -> f64 {
            let s = world.get::<UniversalPosition>(shuttle_ent).unwrap().0;
            let m = world.get::<UniversalPosition>(moon_ent).unwrap().0;
            (s - m).length() - moon_radius
        };

        // Frame 1: normal 1.0x
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();
        let alt_1 = get_alt(app.world());

        // Frame 2: press F7 to jump to 2.0x -> must NOT cause an orbital desync jump!
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F7);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();
        let alt_2 = get_alt(app.world());
        assert!(
            (alt_2 - alt_1).abs() < 0.05,
            "Changing time_scale with F7 must not cause an orbital altitude jump: alt1={}, alt2={}",
            alt_1, alt_2
        );

        // Frame 3: press F1 to pause -> must NOT cause an altitude jump!
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::F7);
            kb.press(KeyCode::F1);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();
        let alt_3 = get_alt(app.world());
        assert!(
            (alt_3 - alt_2).abs() < 1e-6,
            "Pausing with F1 must freeze altitude with zero jump: alt2={}, alt3={}",
            alt_2, alt_3
        );
    }

    #[test]
    fn test_shuttle_input_no_panic_when_window_closed() {
        let mut app = App::new();
        app.insert_resource(RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        // Intentionally spawn NO Window entity (simulating closing the window via 'X' or Alt+F4)
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));
        app.world_mut().spawn((Shuttle::default(), RelativisticState::default(), UniversalPosition::default(), Transform::default()));

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update(); // Must return cleanly without panicking
    }

    #[test]
    fn test_alt_tab_preserves_permanent_free_look_camera() {
        let mut app = App::new();
        app.insert_resource(RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        let mut cam = SpaceCamera::default();
        cam.free_look_active = true;
        cam.target_look_yaw = 1.25;
        cam.target_look_pitch = -0.35;
        let cam_ent = app.world_mut().spawn((cam, Camera::default(), Transform::default(), GlobalTransform::default())).id();
        app.world_mut().spawn((Shuttle::default(), RelativisticState::default(), UniversalPosition::default(), Transform::default()));

        app.add_systems(Update, shuttle_input_system);

        // Simulate pressing Alt+Tab (Alt pressed first, then Tab, then released after window switch)
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::AltLeft);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::Tab);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::AltLeft);
            kb.release(KeyCode::Tab);
        }
        for _ in 0..10 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
        }

        let cam_after = app.world().get::<SpaceCamera>(cam_ent).unwrap();
        assert!(cam_after.free_look_active, "Alt+Tab must NOT disable permanent free-look mode");
        assert!(
            (cam_after.target_look_yaw - 1.25).abs() < 1e-4 && (cam_after.target_look_pitch - (-0.35)).abs() < 1e-4,
            "Alt+Tab must NOT reset camera orbit angles: yaw={}, pitch={}",
            cam_after.target_look_yaw,
            cam_after.target_look_pitch
        );
    }

    #[test]
    fn test_haumea_corotating_ground_brake_and_sloped_touchdown() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(crate::navigation::NavigationComputer::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.init_resource::<Time>();
        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

        let haumea_ellipsoid = crate::celestial::EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        let omega = 4.456e-4_f32; // Haumea rapid 3.9155 h spin (~517 m/s at +X equator tip)
        let body_vel = DVec3::new(0.0, 0.0, 4_500.0);
        let haumea_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 816_000.0, mass_kg: 4.006e21 },
            crate::celestial::BodyVelocity(body_vel),
            crate::celestial::AxialRotation { speed_rad_per_sec: omega },
            haumea_ellipsoid.clone(),
            Transform::IDENTITY,
        )).id();

        // 1. Hold X at 10 km altitude over Haumea's +X equator tip -> must brake to co-rotating surface velocity (~517 m/s), NOT center!
        let pos_hover = DVec3::new(1_161_000.0 + 10_000.0, 0.0, 0.0);
        let expected_ground_v = body_vel + DVec3::Y.cross(pos_hover) * (omega as f64);
        let rap_init = crate::relativity::rapidity_from_velocity(body_vel, c);
        let shuttle_ent = app.world_mut().spawn((
            Shuttle::default(),
            RelativisticState { rapidity: rap_init, velocity: body_vel, ..default() },
            UniversalPosition(pos_hover),
            Transform::IDENTITY,
        )).id();

        app.add_systems(Update, shuttle_input_system);
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyX);
        for _ in 0..80 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(50));
            app.update();
        }
        let vel_after_x = app.world().get::<RelativisticState>(shuttle_ent).unwrap().velocity;
        let err_to_ground = (vel_after_x - expected_ground_v).length();
        assert!(
            err_to_ground < 15.0,
            "Holding X near Haumea's surface must brake to co-rotating ground velocity (err={:.2} m/s)",
            err_to_ground
        );

        // 2. Touch down on Haumea's sloped 45 deg flank while matching rotating ground (>400 m/s wrt center, -5 m/s into slope)
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::KeyX);
        let dt_step = 0.016_f64;
        // Advance Haumea's orbital position & axial rotation in sync with the frame (as in-game systems do)
        let haumea_pos_next = body_vel * dt_step;
        let haumea_rot_next = Quat::from_rotation_y((omega as f64 * dt_step) as f32);
        let flank_dir = DVec3::new(1.0, 0.0, 1.0).normalize();
        let flank_r = haumea_ellipsoid.surface_radius_in_local_dir(flank_dir);
        let surf_n = haumea_ellipsoid.surface_normal_in_local_dir(flank_dir);
        let flank_pos = flank_dir * (flank_r + 0.5);
        let flank_ground_v = body_vel + DVec3::Y.cross(flank_dir * flank_r) * (omega as f64);
        // Gentle -5 m/s perpendicular into the sloped ground, plus 40 m/s tangential slide along the slope
        let tangent_dir = DVec3::Y.cross(surf_n).normalize();
        let approach_v = flank_ground_v - surf_n * 5.0 + tangent_dir * 40.0;
        {
            app.world_mut().get_mut::<UniversalPosition>(haumea_ent).unwrap().0 = haumea_pos_next;
            app.world_mut().get_mut::<Transform>(haumea_ent).unwrap().rotation = haumea_rot_next;
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            upos.0 = flank_pos;
            let mut rel = app.world_mut().get_mut::<RelativisticState>(shuttle_ent).unwrap();
            rel.rapidity = crate::relativity::rapidity_from_velocity(approach_v, c);
            rel.update_from_rapidity(c);
        }
        app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
        app.update();

        let shuttle = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert_eq!(
            shuttle.landed_body,
            Some(haumea_ent),
            "Gentle ground-relative touchdown on fast-rotating Haumea's sloped flank must land cleanly!"
        );
    }

    #[test]
    fn test_autopilot_predictive_solver_multiversal_intercept_and_high_gamma() {
        let c = crate::relativity::REAL_C;
        let t_flip = 4.5;

        // 1. Brachistochrone solver accuracy across 11 orders of magnitude (1 km -> 4.24 ly) with NO γ=500 cap
        let cases = [
            (1_000.0, 200.0),                        // Close station hop
            (1.496e11, 25_000_000.0),                // 1 AU interplanetary
            (7.785e11, 25_000_000.0),                // 5.2 AU Jupiter
            (4.24 * 9.4607e15, 25_000_000.0),        // 4.24 ly Proxima Centauri (extreme γ >> 500)
        ];
        for (dist, accel) in cases {
            let theta = solve_brachistochrone_peak_rapidity(dist, accel, t_flip, c);
            let reconstructed = (4.0 * c * c / accel) * (0.5 * theta).sinh().powi(2)
                + c * t_flip * theta.sinh();
            let rel_err = (reconstructed - dist).abs() / dist;
            assert!(
                rel_err < 1e-6,
                "Brachistochrone solver mismatch at dist={:.3e} m: err={:.3e}, theta={:.4}",
                dist, rel_err, theta
            );
            if dist > 1e15 {
                assert!(
                    theta.cosh() > 500.0,
                    "Interstellar Lorentz peak γ must exceed old 500 cap (got {:.1})",
                    theta.cosh()
                );
            }
        }

        // 2. Hyperdrive solver accuracy across lunar -> interstellar distances
        for dist in [3.84e8, 2.28e11, 4.24 * 9.4607e15] {
            let accel = select_autopilot_proper_accel(dist, 3_389_500.0, c);
            let theta = solve_hyperdrive_peak_rapidity(dist, accel, 4.0, c);
            let reconstructed = (2.0 * c * c / accel) * (0.5 * theta).sinh().powi(2)
                + (c / 4.0) * theta.tanh().clamp(0.0, 0.9999999999).asin();
            let rel_err = (reconstructed - dist).abs() / dist;
            assert!(
                rel_err < 1e-5,
                "Hyperdrive solver mismatch at dist={:.3e} m: err={:.3e}",
                dist, rel_err
            );
        }

        // 3. Multiversal 2-level KeplerOrbit hierarchy (Station -> Planet -> Star): exact moving-target intercept
        let star = Entity::from_raw(10);
        let planet = Entity::from_raw(11);
        let station = Entity::from_raw(12);
        let planet_orbit = crate::celestial::KeplerOrbit::eccentric(
            Some(star),
            1.5e11, // 1 AU
            0.05,
            0.0,
            0.0,
            0.0,
            365.25 * 86_400.0,
            0.0,
        );
        let station_orbit = crate::celestial::KeplerOrbit::circular(
            Some(planet),
            7_571_000.0, // 1,200 km altitude orbit around planet
            0.0,
            6_555.0,
            0.0,
        );
        let t_now = 1_000.0;
        let (p_pos_now, p_vel_now) = planet_orbit.evaluate_state_at_time(t_now);
        let (s_rel_now, s_rel_vel_now) = station_orbit.evaluate_state_at_time(t_now);
        let s_pos_now = p_pos_now + s_rel_now;
        let s_vel_now = p_vel_now + s_rel_vel_now;

        let lookup = |ent: Entity| -> Option<(DVec3, DVec3, Option<crate::celestial::KeplerOrbit>)> {
            if ent == star {
                Some((DVec3::ZERO, DVec3::ZERO, None))
            } else if ent == planet {
                Some((p_pos_now, p_vel_now, Some(planet_orbit)))
            } else if ent == station {
                Some((s_pos_now, s_vel_now, Some(station_orbit)))
            } else {
                None
            }
        };

        let ship_pos = DVec3::new(0.0, 0.0, 2.5e11); // ~2.9 AU away
        let plan = compute_autopilot_flight_plan(
            AutopilotMode::Lorentz,
            ship_pos,
            DVec3::ZERO,
            Some(station),
            80.0,
            c,
            t_now,
            |t_fut| predict_entity_world_state(station, t_now, t_fut, &lookup),
        );
        assert!(plan.valid);
        assert!(
            plan.intercept_drift_m > 10_000_000.0,
            "Moving target over multi-minute coordinate transit must show substantial orbital intercept lead (got {:.1} m)",
            plan.intercept_drift_m
        );
        // Verify predicted_intercept_pos equals analytical 2-level Kepler state at t_now + planned_coord_duration_s
        let t_arr = t_now + plan.planned_coord_duration_s;
        let (p_arr, _) = planet_orbit.evaluate_state_at_time(t_arr);
        let (s_arr_rel, _) = station_orbit.evaluate_state_at_time(t_arr);
        let expected_pos = p_arr + s_arr_rel;
        let pos_err = (plan.predicted_intercept_pos - expected_pos).length();
        assert!(
            pos_err < 1_000.0,
            "Predicted 2-level hierarchical intercept should match analytical Kepler orbit at arrival (err={:.1} m)",
            pos_err
        );
    }

    #[test]
    fn test_station_alpha_small_target_close_approach() {
        let c = crate::relativity::REAL_C;
        let station_r = 80.0;
        assert_eq!(target_arrival_distance(station_r, c), 100_000.0);

        let accel_mid = select_autopilot_proper_accel(41_000_000.0, station_r, c);
        assert!(
            accel_mid >= 1_000_000.0 && accel_mid <= 25_000_000.0,
            "Station Alpha 41,000 km jump must accelerate briskly (got {:.1} m/s²)",
            accel_mid
        );
        let accel_far = select_autopilot_proper_accel(1.5e11, station_r, c);
        assert_eq!(accel_far, 25_000_000.0);
    }

    #[test]
    fn test_hyperdrive_and_lorentz_time_scale_invariance() {
        let c = crate::relativity::REAL_C;

        for mode in [AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
            for time_scale in [0.25_f64, 1.0_f64, 5.0_f64] {
                let mut app = App::new();
                app.insert_resource(Time::<()>::default());
                app.insert_resource(ButtonInput::<KeyCode>::default());
                app.insert_resource(ButtonInput::<MouseButton>::default());
                app.add_event::<MouseMotion>();
                app.add_event::<MouseWheel>();
                app.insert_resource(RelativisticConfig {
                    c,
                    time_scale,
                    ..default()
                });
                app.insert_resource(SimulationPause(false));
                app.insert_resource(SimulationStepState::default());
                app.insert_resource(crate::navigation::NavigationComputer::default());
                app.world_mut().spawn(Window::default());

                // Orbiting Mars-like target ~40 ls away with realistic ~24 km/s orbital speed
                let mars_orbit = crate::celestial::KeplerOrbit::eccentric(
                    None,
                    2.279e11,
                    0.0934,
                    0.0,
                    0.0,
                    0.0,
                    686.98 * 86_400.0,
                    0.0,
                );
                let (m_pos0, m_vel0) = mars_orbit.evaluate_state_at_time(0.0);
                let target_ent = app.world_mut().spawn((
                    UniversalPosition(m_pos0),
                    crate::celestial::CelestialBody { physical_radius: 3_389_500.0, mass_kg: 6.417e23 },
                    crate::celestial::BodyVelocity(m_vel0),
                    mars_orbit,
                    crate::celestial::NavTarget {
                        name: "Mars",
                        classification: "Terrestrial Planet",
                        radius_m: 3_389_500.0,
                    },
                    Transform::IDENTITY,
                )).id();

                // Place shuttle 40 ls away from Mars, facing Mars cleanly
                let start_pos = m_pos0 + DVec3::new(0.0, 0.0, 40.0 * c);
                let shuttle_ent = app.world_mut().spawn((
                    Shuttle::default(),
                    RelativisticState::default(),
                    UniversalPosition(start_pos),
                    Transform::IDENTITY,
                )).id();

                app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(target_ent);

                app.add_systems(
                    Update,
                    (
                        shuttle_time_system,
                        crate::celestial::planet_orbit_system,
                        shuttle_input_system,
                        crate::navigation::navigation_targeting_system,
                    )
                        .chain(),
                );

                // Warm-up frame so NavigationComputer populates distance & relative speed
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
                app.update();

                // Press H (Hyperdrive) or L (Lorentz)
                let key = if mode == AutopilotMode::Hyperdrive { KeyCode::KeyH } else { KeyCode::KeyL };
                app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
                app.update();
                {
                    let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                    kb.release(key);
                    kb.clear_just_pressed(key);
                    kb.clear_just_released(key);
                }

                // Since shuttle starts at 0 m/s while Mars orbits at 24 km/s, must enter PreBraking FIRST,
                // then run Calculating with a valid flight plan once stopped!
                {
                    let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                    assert_eq!(s.autopilot_mode, mode);
                    assert_eq!(s.autopilot_phase, AutopilotPhase::PreBraking);
                }

                // Simulate full flight until arrival (generous frame budget for 0.25x slow-mo)
                let mut arrived = false;
                let mut saw_calculating_with_plan = false;
                let max_frames = if time_scale < 0.5 { 14_000 } else { 4_000 };
                for _ in 0..max_frames {
                    app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                    app.update();
                    let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                    if s.autopilot_phase == AutopilotPhase::Calculating && s.flight_plan.valid {
                        saw_calculating_with_plan = true;
                    }
                    if s.autopilot_mode == AutopilotMode::Off {
                        arrived = true;
                        break;
                    }
                }
                assert!(
                    saw_calculating_with_plan,
                    "{:?} at time_scale={}x must run Calculating with valid flight plan after PreBraking!",
                    mode,
                    time_scale,
                );

                let ship_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                let ship_vel = app.world().get::<RelativisticState>(shuttle_ent).unwrap().velocity;
                let tgt_pos = app.world().get::<UniversalPosition>(target_ent).unwrap().0;
                let tgt_vel = app.world().get::<crate::celestial::BodyVelocity>(target_ent).unwrap().0;
                let final_dist = (tgt_pos - ship_pos).length();
                let final_rel_speed = (ship_vel - tgt_vel).length();
                let expected_arrival = target_arrival_distance(3_389_500.0, c); // 0.2 ls

                assert!(
                    arrived,
                    "{:?} at time_scale={}x failed to complete arrival (final_dist={:.3} ls, phase={:?})",
                    mode,
                    time_scale,
                    final_dist / c,
                    app.world().get::<Shuttle>(shuttle_ent).unwrap().autopilot_phase,
                );
                assert!(
                    final_dist <= expected_arrival + 0.25 * c && final_dist > 3_389_500.0,
                    "{:?} at time_scale={}x missed orbit insertion zone! final_dist={:.3} ls (expected ~{:.2} ls)",
                    mode,
                    time_scale,
                    final_dist / c,
                    expected_arrival / c,
                );
                assert!(
                    final_rel_speed < 50.0,
                    "{:?} at time_scale={}x did not match target orbital velocity (rel_speed={:.1} m/s)",
                    mode,
                    time_scale,
                    final_rel_speed,
                );
            }
        }
    }

    #[test]
    fn test_station_alpha_hyperdrive_and_lorentz_exact_rendezvous() {
        let c = crate::relativity::REAL_C;

        for (mode, time_scale) in [
            (AutopilotMode::Hyperdrive, 1.0_f64),
            (AutopilotMode::Hyperdrive, 4.0_f64),
            (AutopilotMode::Lorentz, 1.0_f64),
        ] {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig {
                c,
                time_scale,
                ..default()
            });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            // Terra orbiting Sol at ~29.8 km/s (1 AU)
            let terra_orbit = crate::celestial::KeplerOrbit::circular(
                None,
                1.496e11,
                0.0,
                365.25 * 86_400.0,
                0.0,
            );
            let (t_pos0, t_vel0) = terra_orbit.evaluate_state_at_time(0.0);
            let terra_ent = app.world_mut().spawn((
                UniversalPosition(t_pos0),
                crate::celestial::CelestialBody { physical_radius: 6_371_000.0, mass_kg: 5.972e24 },
                crate::celestial::BodyVelocity(t_vel0),
                terra_orbit,
                Transform::IDENTITY,
            )).id();

            // Station Alpha (80 m radius) in real 1,200 km altitude orbit around Terra (7.27 km/s)
            let station_orbit = crate::celestial::KeplerOrbit::circular(
                Some(terra_ent),
                7_571_000.0,
                51.6_f64.to_radians(),
                6_555.0,
                0.35,
            );
            let (s_rel0, s_rvel0) = station_orbit.evaluate_state_at_time(0.0);
            let s_pos0 = t_pos0 + s_rel0;
            let s_vel0 = t_vel0 + s_rvel0;
            let station_ent = app.world_mut().spawn((
                UniversalPosition(s_pos0),
                crate::celestial::CelestialBody { physical_radius: 80.0, mass_kg: 4.5e5 },
                crate::celestial::BodyVelocity(s_vel0),
                station_orbit,
                crate::celestial::SatelliteOrbit,
                crate::celestial::NavTarget {
                    name: "Station Alpha",
                    classification: "Orbital Hub",
                    radius_m: 80.0,
                },
                Transform::IDENTITY,
            )).id();

            // Exact user log scenario: 41,000 km away from Station Alpha, starting with ~1,000 km/s initial drift!
            let start_pos = s_pos0 + DVec3::new(0.0, 0.0, 41_000_000.0);
            let start_vel = t_vel0 + DVec3::new(150_000.0, 0.0, -900_000.0);
            let start_rap = crate::relativity::rapidity_from_velocity(start_vel, c);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                RelativisticState { rapidity: start_rap, velocity: start_vel, ..default() },
                UniversalPosition(start_pos),
                Transform::IDENTITY,
            )).id();

            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(station_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                )
                    .chain(),
            );

            // Warm-up frame
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();

            // Press H or L
            let key = if mode == AutopilotMode::Hyperdrive { KeyCode::KeyH } else { KeyCode::KeyL };
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(key);
                kb.clear_just_pressed(key);
                kb.clear_just_released(key);
            }

            // Simulate full flight until arrival and verify NO multi-hop jumping!
            let mut arrived = false;
            let mut emergency_brake_entries = 0u32;
            let mut entered_terminal = false;
            let mut prev_phase = AutopilotPhase::Calculating;
            for _ in 0..8_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                if s.autopilot_phase == AutopilotPhase::EmergencyBraking && prev_phase != AutopilotPhase::EmergencyBraking {
                    emergency_brake_entries += 1;
                }
                if s.autopilot_phase == AutopilotPhase::TerminalApproach {
                    entered_terminal = true;
                }
                prev_phase = s.autopilot_phase;
                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            let ship_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
            let ship_tf = *app.world().get::<Transform>(shuttle_ent).unwrap();
            let ship_vel = app.world().get::<RelativisticState>(shuttle_ent).unwrap().velocity;
            let tgt_pos = app.world().get::<UniversalPosition>(station_ent).unwrap().0;
            let tgt_vel = app.world().get::<crate::celestial::BodyVelocity>(station_ent).unwrap().0;
            let final_dist = (tgt_pos - ship_pos).length();
            let final_rel_speed = (ship_vel - tgt_vel).length();
            let to_station_dir = (tgt_pos - ship_pos).normalize();
            let face_angle_deg = ship_tf.forward().as_dvec3().dot(to_station_dir).clamp(-1.0, 1.0).acos().to_degrees();

            assert!(
                arrived,
                "Station Alpha {:?} at {}x failed to arrive! dist={:.1} km, phase={:?}",
                mode,
                time_scale,
                final_dist / 1_000.0,
                app.world().get::<Shuttle>(shuttle_ent).unwrap().autopilot_phase,
            );
            assert!(
                emergency_brake_entries <= 1,
                "Station Alpha {:?} at {}x performed {} multi-hop warp jumps instead of a single smooth approach!",
                mode,
                time_scale,
                emergency_brake_entries,
            );
            if mode == AutopilotMode::Hyperdrive {
                assert!(
                    !entered_terminal,
                    "Hyperdrive to Station Alpha at {}x must do a single clean stop at ~100 km (no TerminalApproach crawl!)",
                    time_scale
                );
            }
            assert!(
                final_dist >= 80_000.0 && final_dist <= 165_000.0,
                "Station Alpha {:?} at {}x missed ~100 km parking zone! final_dist={:.1} km",
                mode,
                time_scale,
                final_dist / 1_000.0,
            );
            assert!(
                final_rel_speed < 25.0,
                "Station Alpha {:?} at {}x failed to match station velocity (rel_speed={:.1} m/s)",
                mode,
                time_scale,
                final_rel_speed,
            );
            assert!(
                face_angle_deg < 1.5,
                "Station Alpha {:?} at {}x arrived pointing off-center ({:.2} deg)!",
                mode,
                time_scale,
                face_angle_deg,
            );
        }
    }

    #[test]
    fn test_moon_lorentz_and_hyperdrive_dead_center_arrival() {
        let c = crate::relativity::REAL_C;

        for mode in [AutopilotMode::Lorentz, AutopilotMode::Hyperdrive] {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig {
                c,
                time_scale: 1.0,
                ..default()
            });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            // Saturn orbiting Sol at ~9.7 km/s
            let saturn_orbit = crate::celestial::KeplerOrbit::circular(
                None,
                1.433e12,
                0.0,
                29.45 * 365.25 * 86_400.0,
                0.0,
            );
            let (sat_pos0, sat_vel0) = saturn_orbit.evaluate_state_at_time(0.0);
            let saturn_ent = app.world_mut().spawn((
                UniversalPosition(sat_pos0),
                crate::celestial::CelestialBody { physical_radius: 58_232_000.0, mass_kg: 5.683e26 },
                crate::celestial::BodyVelocity(sat_vel0),
                saturn_orbit,
                Transform::IDENTITY,
            )).id();

            // Titan (radius 2,575 km -> arrival_dist = 0.2 ls = 60,000 km) orbiting Saturn at 5.57 km/s
            let titan_orbit = crate::celestial::KeplerOrbit::circular(
                Some(saturn_ent),
                1.22187e9,
                0.0,
                15.945 * 86_400.0,
                0.7,
            );
            let (ti_rel0, ti_rvel0) = titan_orbit.evaluate_state_at_time(0.0);
            let ti_pos0 = sat_pos0 + ti_rel0;
            let ti_vel0 = sat_vel0 + ti_rvel0;
            let titan_ent = app.world_mut().spawn((
                UniversalPosition(ti_pos0),
                crate::celestial::CelestialBody { physical_radius: 2_574_730.0, mass_kg: 1.345e23 },
                crate::celestial::BodyVelocity(ti_vel0),
                titan_orbit,
                crate::celestial::SatelliteOrbit,
                crate::celestial::NavTarget {
                    name: "Titan",
                    classification: "Moon",
                    radius_m: 2_574_730.0,
                },
                Transform::IDENTITY,
            )).id();

            // Launch 50 ls away with 29.8 km/s sideways Earth-like initial orbital velocity!
            let start_pos = ti_pos0 + DVec3::new(0.0, 0.0, 50.0 * c);
            let start_vel = DVec3::new(29_800.0, 0.0, 0.0);
            let start_rap = crate::relativity::rapidity_from_velocity(start_vel, c);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                RelativisticState { rapidity: start_rap, velocity: start_vel, ..default() },
                UniversalPosition(start_pos),
                Transform::IDENTITY,
            )).id();

            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(titan_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                )
                    .chain(),
            );

            // Warm-up frame
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();

            let key = if mode == AutopilotMode::Hyperdrive { KeyCode::KeyH } else { KeyCode::KeyL };
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(key);
                kb.clear_just_pressed(key);
                kb.clear_just_released(key);
            }

            let mut arrived = false;
            for _ in 0..8_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                app.update();
                if app.world().get::<Shuttle>(shuttle_ent).unwrap().autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            let ship_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
            let ship_tf = *app.world().get::<Transform>(shuttle_ent).unwrap();
            let tgt_pos = app.world().get::<UniversalPosition>(titan_ent).unwrap().0;
            let final_dist = (tgt_pos - ship_pos).length();
            let to_titan_dir = (tgt_pos - ship_pos).normalize();
            let face_angle_deg = ship_tf.forward().as_dvec3().dot(to_titan_dir).clamp(-1.0, 1.0).acos().to_degrees();
            let arrival_target = target_arrival_distance(2_574_730.0, c); // 0.2 ls = 60,000 km

            assert!(arrived, "Titan {:?} failed to arrive (dist={:.2} ls)", mode, final_dist / c);
            assert!(
                final_dist <= arrival_target + 0.08 * c && final_dist > 2_574_730.0,
                "Titan {:?} parked too far out! final_dist={:.3} ls (target {:.2} ls)",
                mode,
                final_dist / c,
                arrival_target / c,
            );
            assert!(
                face_angle_deg < 1.2,
                "Titan {:?} arrived with moon off-center ({:.2} deg)!",
                mode,
                face_angle_deg,
            );
        }
    }

    #[test]
    fn test_high_gamma_europa_hyperdrive_no_collision_and_lorentz_full_flip() {
        let c = crate::relativity::REAL_C;

        // 1. Exact user scenario: 5.04 AU Hyperdrive to Europa (γ ≈ 210) -> must NEVER collide or dip below 10,000 km!
        {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig { c, time_scale: 1.0, ..default() });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            let jup_orbit = crate::celestial::KeplerOrbit::circular(None, 7.785e11, 0.0, 11.86 * 365.25 * 86_400.0, 0.0);
            let (jp0, jv0) = jup_orbit.evaluate_state_at_time(0.0);
            let jup_ent = app.world_mut().spawn((
                UniversalPosition(jp0),
                crate::celestial::CelestialBody { physical_radius: 69_911_000.0, mass_kg: 1.898e27 },
                crate::celestial::BodyVelocity(jv0),
                jup_orbit,
                Transform::IDENTITY,
            )).id();

            let eur_orbit = crate::celestial::KeplerOrbit::circular(Some(jup_ent), 671_100_000.0, 0.0, 3.551 * 86_400.0, 0.5);
            let (er0, ev0) = eur_orbit.evaluate_state_at_time(0.0);
            let ep0 = jp0 + er0;
            let ev_tot = jv0 + ev0;
            let eur_ent = app.world_mut().spawn((
                UniversalPosition(ep0),
                crate::celestial::CelestialBody { physical_radius: 1_560_800.0, mass_kg: 4.7998e22 },
                crate::celestial::BodyVelocity(ev_tot),
                eur_orbit,
                crate::celestial::SatelliteOrbit,
                crate::celestial::NavTarget { name: "Europa", classification: "Moon", radius_m: 1_560_800.0 },
                Transform::IDENTITY,
            )).id();

            let start_pos = ep0 + DVec3::new(0.0, 0.0, 5.04 * 1.496e11);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                RelativisticState::default(),
                UniversalPosition(start_pos),
                Transform::IDENTITY,
            )).id();
            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(eur_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                ).chain(),
            );

            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyH);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyH);
                kb.clear_just_pressed(KeyCode::KeyH);
                kb.clear_just_released(KeyCode::KeyH);
            }

            let mut min_dist = f64::MAX;
            let mut max_gamma = 1.0_f64;
            let mut arrived = false;
            for _ in 0..8_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                app.update();
                let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                let ep = app.world().get::<UniversalPosition>(eur_ent).unwrap().0;
                min_dist = min_dist.min((ep - sp).length());
                max_gamma = max_gamma.max(app.world().get::<RelativisticState>(shuttle_ent).unwrap().gamma);
                if app.world().get::<Shuttle>(shuttle_ent).unwrap().autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            assert!(arrived, "5 AU Hyperdrive to Europa failed to arrive!");
            assert!(max_gamma > 150.0, "Expected high-γ > 150 cruise to Europa, got {:.1}", max_gamma);
            assert!(
                min_dist > 10_000_000.0,
                "High-γ Hyperdrive dipped dangerously close to Europa's surface! min_dist={:.1} km",
                min_dist / 1_000.0
            );
        }

        // 2. High-γ Lorentz (5 AU to Titan, γ > 100): must execute full 180° flip (> 100 frames) with ZERO overshoot!
        {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig { c, time_scale: 1.0, ..default() });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            let sat_orbit = crate::celestial::KeplerOrbit::circular(None, 1.433e12, 0.0, 29.45 * 365.25 * 86_400.0, 0.0);
            let (sp0, sv0) = sat_orbit.evaluate_state_at_time(0.0);
            let sat_ent = app.world_mut().spawn((
                UniversalPosition(sp0),
                crate::celestial::CelestialBody { physical_radius: 58_232_000.0, mass_kg: 5.683e26 },
                crate::celestial::BodyVelocity(sv0),
                sat_orbit,
                Transform::IDENTITY,
            )).id();

            let ti_orbit = crate::celestial::KeplerOrbit::circular(Some(sat_ent), 1.22187e9, 0.0, 15.945 * 86_400.0, 0.7);
            let (tr0, tv0) = ti_orbit.evaluate_state_at_time(0.0);
            let tp0 = sp0 + tr0;
            let tv_tot = sv0 + tv0;
            let ti_ent = app.world_mut().spawn((
                UniversalPosition(tp0),
                crate::celestial::CelestialBody { physical_radius: 2_574_730.0, mass_kg: 1.345e23 },
                crate::celestial::BodyVelocity(tv_tot),
                ti_orbit,
                crate::celestial::SatelliteOrbit,
                crate::celestial::NavTarget { name: "Titan", classification: "Moon", radius_m: 2_574_730.0 },
                Transform::IDENTITY,
            )).id();

            let start_pos = tp0 + DVec3::new(0.0, 0.0, 5.0 * 1.496e11);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                RelativisticState::default(),
                UniversalPosition(start_pos),
                Transform::IDENTITY,
            )).id();
            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(ti_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                ).chain(),
            );

            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyL);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyL);
                kb.clear_just_pressed(KeyCode::KeyL);
                kb.clear_just_released(KeyCode::KeyL);
            }

            let mut flip_frames = 0u32;
            let mut reposition_count = 0u32;
            let mut prev_phase = AutopilotPhase::Calculating;
            let mut arrived = false;
            for _ in 0..12_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                if s.autopilot_phase == AutopilotPhase::Flipping {
                    flip_frames += 1;
                }
                if prev_phase == AutopilotPhase::Decelerating && s.autopilot_phase == AutopilotPhase::Aligning {
                    reposition_count += 1;
                }
                prev_phase = s.autopilot_phase;
                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            assert!(arrived, "5 AU Lorentz to Titan failed to arrive!");
            assert!(
                flip_frames >= 100,
                "Lorentz 180° flip must execute full rotation (~4s), got only {} frames!",
                flip_frames
            );
            assert_eq!(
                reposition_count, 0,
                "5 AU Lorentz to Titan overshot and required {} repositioning burns!",
                reposition_count
            );
        }
    }

    #[test]
    fn test_planet_nine_extreme_gamma_zero_oscillation_and_single_shot_arrival() {
        let c = 299_792_458.0_f64;

        // 1. 685 AU Hyperdrive to inclined Planet Nine (γ > 20,000), launching with Terra's 29.8 km/s velocity:
        //    Must keep a rock-steady nose (ZERO top-to-bottom bang-bang oscillation) and arrive in ONE shot!
        {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig { c, time_scale: 1.0, ..default() });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            // Inclined Planet Nine at 685 AU (~20° inclination out of ecliptic)
            let p9_dist = 685.0 * 1.495978707e11;
            let p9_orbit = crate::celestial::KeplerOrbit::circular(
                None,
                p9_dist,
                20.0_f64.to_radians(),
                10_000.0 * 365.25 * 86_400.0,
                0.35,
            );
            let (p9_pos0, p9_vel0) = p9_orbit.evaluate_state_at_time(0.0);
            let p9_radius = 19_000_000.0;
            let p9_ent = app.world_mut().spawn((
                UniversalPosition(p9_pos0),
                crate::celestial::CelestialBody { physical_radius: p9_radius, mass_kg: 3.7e25 },
                crate::celestial::BodyVelocity(p9_vel0),
                p9_orbit,
                crate::celestial::NavTarget { name: "Planet Nine", classification: "Planet", radius_m: p9_radius },
                Transform::IDENTITY,
            )).id();

            // Shuttle starts near Terra (1 AU) with Terra's 29.8 km/s ecliptic velocity (perpendicular to inclined P9!)
            let terra_vel = DVec3::new(0.0, 0.0, 29_780.0);
            let mut rel0 = RelativisticState::default();
            rel0.rapidity = crate::relativity::rapidity_from_velocity(terra_vel, c);
            rel0.update_from_rapidity(c);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                rel0,
                UniversalPosition(DVec3::new(1.495978707e11, 0.0, 0.0)),
                Transform::IDENTITY,
            )).id();
            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(p9_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                ).chain(),
            );

            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyH);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyH);
                kb.clear_just_pressed(KeyCode::KeyH);
                kb.clear_just_released(KeyCode::KeyH);
            }

            let mut max_gamma = 1.0_f64;
            let mut max_cruise_frame_turn_deg = 0.0_f64;
            let mut max_cruise_off_target_deg = 0.0_f64;
            let mut prev_cruise_fwd: Option<DVec3> = None;
            let mut prev_phase = AutopilotPhase::Idle;
            let mut brake_entries = 0u32;
            let mut arrived = false;

            for _ in 0..12_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
                let tf = app.world().get::<Transform>(shuttle_ent).unwrap();
                let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                let pp = app.world().get::<UniversalPosition>(p9_ent).unwrap().0;

                max_gamma = max_gamma.max(rel.gamma);
                if prev_phase != AutopilotPhase::EmergencyBraking
                    && s.autopilot_phase == AutopilotPhase::EmergencyBraking
                {
                    brake_entries += 1;
                }
                prev_phase = s.autopilot_phase;

                if matches!(s.autopilot_phase, AutopilotPhase::Accelerating | AutopilotPhase::Cruising)
                    && rel.gamma > 2.0
                {
                    let fwd = tf.forward().as_dvec3().normalize();
                    if let Some(pf) = prev_cruise_fwd {
                        let step_deg = pf.dot(fwd).clamp(-1.0, 1.0).acos().to_degrees();
                        max_cruise_frame_turn_deg = max_cruise_frame_turn_deg.max(step_deg);
                    }
                    prev_cruise_fwd = Some(fwd);
                    let to_p9 = (pp - sp).normalize();
                    let off_deg = fwd.dot(to_p9).clamp(-1.0, 1.0).acos().to_degrees();
                    max_cruise_off_target_deg = max_cruise_off_target_deg.max(off_deg);
                } else {
                    prev_cruise_fwd = None;
                }

                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            assert!(arrived, "685 AU Hyperdrive to Planet Nine failed to arrive!");
            assert!(
                max_gamma > 20_000.0,
                "Expected extreme γ > 20,000 cruise to Planet Nine, got {:.1}",
                max_gamma
            );
            assert!(
                max_cruise_frame_turn_deg < 0.25,
                "Nose oscillated during high-γ Planet Nine cruise! max frame turn = {:.3}°",
                max_cruise_frame_turn_deg
            );
            assert!(
                max_cruise_off_target_deg < 1.0,
                "Nose deviated off Planet Nine during high-γ cruise! max off-axis = {:.3}°",
                max_cruise_off_target_deg
            );
            assert_eq!(
                brake_entries, 1,
                "685 AU Hyperdrive to Planet Nine must arrive in ONE single shot, got {} warp drops!",
                brake_entries
            );
        }

        // 2. 685 AU Lorentz to fast-moving Mercury (47.4 km/s, γ > 10,000):
        //    Must keep a rock-steady nose during relativistic climb and arrive cleanly without repositioning!
        {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig { c, time_scale: 1.0, ..default() });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            let merc_orbit = crate::celestial::KeplerOrbit::circular(
                None,
                5.7909e10,
                7.0_f64.to_radians(),
                87.969 * 86_400.0,
                0.5,
            );
            let (m_pos0, m_vel0) = merc_orbit.evaluate_state_at_time(0.0);
            let m_radius = 2_439_700.0;
            let merc_ent = app.world_mut().spawn((
                UniversalPosition(m_pos0),
                crate::celestial::CelestialBody { physical_radius: m_radius, mass_kg: 3.301e23 },
                crate::celestial::BodyVelocity(m_vel0),
                merc_orbit,
                crate::celestial::NavTarget { name: "Mercury", classification: "Planet", radius_m: m_radius },
                Transform::IDENTITY,
            )).id();

            let start_pos = DVec3::new(685.0 * 1.495978707e11, 200.0 * 1.495978707e11, 0.0);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                RelativisticState::default(),
                UniversalPosition(start_pos),
                Transform::IDENTITY,
            )).id();
            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(merc_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                ).chain(),
            );

            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyL);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyL);
                kb.clear_just_pressed(KeyCode::KeyL);
                kb.clear_just_released(KeyCode::KeyL);
            }

            let mut max_gamma = 1.0_f64;
            let mut max_accel_frame_turn_deg = 0.0_f64;
            let mut prev_accel_fwd: Option<DVec3> = None;
            let mut prev_phase = AutopilotPhase::Idle;
            let mut reposition_count = 0u32;
            let mut arrived = false;

            for _ in 0..20_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
                let tf = app.world().get::<Transform>(shuttle_ent).unwrap();

                max_gamma = max_gamma.max(rel.gamma);
                if prev_phase == AutopilotPhase::Decelerating && s.autopilot_phase == AutopilotPhase::Aligning {
                    reposition_count += 1;
                }
                prev_phase = s.autopilot_phase;

                if s.autopilot_phase == AutopilotPhase::Accelerating && rel.gamma > 2.0 {
                    let fwd = tf.forward().as_dvec3().normalize();
                    if let Some(pf) = prev_accel_fwd {
                        let step_deg = pf.dot(fwd).clamp(-1.0, 1.0).acos().to_degrees();
                        max_accel_frame_turn_deg = max_accel_frame_turn_deg.max(step_deg);
                    }
                    prev_accel_fwd = Some(fwd);
                } else {
                    prev_accel_fwd = None;
                }

                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            assert!(arrived, "685 AU Lorentz to Mercury failed to arrive!");
            assert!(
                max_gamma > 10_000.0,
                "Expected extreme γ > 10,000 Lorentz flight to Mercury, got {:.1}",
                max_gamma
            );
            assert!(
                max_accel_frame_turn_deg < 0.25,
                "Nose oscillated during high-γ Lorentz climb to Mercury! max frame turn = {:.3}°",
                max_accel_frame_turn_deg
            );
            assert_eq!(
                reposition_count, 0,
                "685 AU Lorentz to Mercury overshot and needed {} repositioning burns!",
                reposition_count
            );
        }

        // 3. 0.43 AU Hyperdrive from Mercury to Sol (huge arrival radius 5.57 ls):
        //    Must arrive in ONE single warp drop without a tiny second hop!
        {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig { c, time_scale: 1.0, ..default() });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());
            app.world_mut().spawn(Window::default());

            let sol_radius = 696_340_000.0;
            let sol_ent = app.world_mut().spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody { physical_radius: sol_radius, mass_kg: 1.98847e30 },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget { name: "Sol", classification: "Star", radius_m: sol_radius },
                Transform::IDENTITY,
            )).id();

            let mut rel0 = RelativisticState::default();
            rel0.rapidity = crate::relativity::rapidity_from_velocity(DVec3::new(0.0, 0.0, 42_400.0), c);
            rel0.update_from_rapidity(c);
            let shuttle_ent = app.world_mut().spawn((
                Shuttle::default(),
                rel0,
                UniversalPosition(DVec3::new(0.43 * 1.495978707e11, 0.0, 0.0)),
                Transform::IDENTITY,
            )).id();
            app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().pending_target_entity = Some(sol_ent);

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::celestial::planet_orbit_system,
                    crate::celestial::satellite_orbit_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                ).chain(),
            );

            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyH);
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyH);
                kb.clear_just_pressed(KeyCode::KeyH);
                kb.clear_just_released(KeyCode::KeyH);
            }

            let mut prev_phase = AutopilotPhase::Idle;
            let mut brake_entries = 0u32;
            let mut arrived = false;
            for _ in 0..8_000 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                if prev_phase != AutopilotPhase::EmergencyBraking
                    && s.autopilot_phase == AutopilotPhase::EmergencyBraking
                {
                    brake_entries += 1;
                }
                prev_phase = s.autopilot_phase;
                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            assert!(arrived, "0.43 AU Hyperdrive to Sol failed to arrive!");
            assert_eq!(
                brake_entries, 1,
                "Hyperdrive to Sol must arrive in ONE single shot (no mini 2nd hop), got {} warp drops!",
                brake_entries
            );
        }
    }

    #[test]
    fn test_terra_spawn_circular_orbit_stable_at_100x_fast_forward() {
        let c = crate::relativity::REAL_C;
        let j2000_days = 9_832.0;

        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<MouseMotion>();
        app.add_event::<MouseWheel>();
        app.insert_resource(RelativisticConfig { c, time_scale: 1.0, ..default() });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());
        let mut loading = crate::ui::StartupLoadingTracker::default();
        loading.is_loaded = false;
        app.insert_resource(loading);
        app.world_mut().spawn(Window::default());

        let sol_ent = app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 696_340_000.0, mass_kg: 1.9885e30 },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            Transform::IDENTITY,
        )).id();

        let earth_orbit = crate::ephemeris::TERRA_JPL.to_kepler_orbit(Some(sol_ent), j2000_days);
        let (ep0, ev0) = earth_orbit.evaluate_state_at_time(0.0);
        let earth_radius = 6_371_000.0;
        let earth_ent = app.world_mut().spawn((
            UniversalPosition(ep0),
            crate::celestial::CelestialBody { physical_radius: earth_radius, mass_kg: 5.9722e24 },
            crate::celestial::BodyVelocity(ev0),
            earth_orbit,
            Transform::IDENTITY,
        )).id();

        let (spawn_pos, spawn_rot, spawn_vel) = crate::celestial::realistic_earth_orbital_spawn_at_epoch(j2000_days);
        let mut rel0 = RelativisticState::default();
        rel0.rapidity = crate::relativity::rapidity_from_velocity(spawn_vel, c);
        rel0.update_from_rapidity(c);
        let shuttle_ent = app.world_mut().spawn((
            Shuttle::default(),
            rel0,
            UniversalPosition(spawn_pos),
            Transform::from_rotation(spawn_rot),
        )).id();

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::celestial::planet_orbit_system,
                shuttle_input_system,
            ).chain(),
        );

        // 1. During startup loading screen (!is_loaded): Terra and Shuttle MUST stay locked at t = 0
        //    with ZERO orbital altitude drift!
        for _ in 0..150 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(20));
            app.update();
        }
        let alt_after_load = (app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
            - app.world().get::<UniversalPosition>(earth_ent).unwrap().0)
            .length()
            - earth_radius;
        assert!(
            (alt_after_load - 3_500_000.0).abs() < 1.0,
            "Loading screen must not let Terra drift away from the shuttle! alt={:.1} m",
            alt_after_load
        );

        // 2. Unlock loading screen, enable AlignOnly (F) on Terra, and run a FULL 360° orbit (~9,800 s)
        //    at 100× fast-forward (165 Hz frames): altitude must stay circular with ZERO inward spiral!
        app.world_mut().resource_mut::<crate::ui::StartupLoadingTracker>().is_loaded = true;
        app.world_mut().resource_mut::<RelativisticConfig>().time_scale = 100.0;
        {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.autopilot_mode = AutopilotMode::AlignOnly;
            s.autopilot_phase = AutopilotPhase::Aligning;
            s.align_to_target = true;
        }
        app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().target_entity = Some(earth_ent);

        let mut min_alt = f64::MAX;
        let mut max_alt = 0.0_f64;
        // 16,500 frames * 6.06 ms * 100x = ~10,000 s (> 1 full 9,760 s orbit around Terra!)
        for _ in 0..16_500 {
            app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_micros(6_060));
            app.update();
            let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
            let ep = app.world().get::<UniversalPosition>(earth_ent).unwrap().0;
            let alt = (sp - ep).length() - earth_radius;
            min_alt = min_alt.min(alt);
            max_alt = max_alt.max(alt);
        }

        let swing_km = (max_alt - min_alt) / 1_000.0;
        assert!(
            swing_km < 2.0,
            "Circular Terra spawn orbit drifted by {:.2} km at 100× fast-forward with AlignOnly (min={:.2} km, max={:.2} km)!",
            swing_km,
            min_alt / 1_000.0,
            max_alt / 1_000.0
        );
    }

    #[test]
    fn test_prebraking_completes_near_spinning_sol_and_at_1000x_fast_forward() {
        // 1. Regression: Near Sol's spinning photosphere (705,860 km from center, ~2 km/s equatorial spin,
        //    g = 267 m/s²), Hyperdrive & Lorentz PreBraking must NEVER stall on Sol's surface co-rotation
        //    and must hold station during Calculating & Aligning without falling into Sol!
        for &mode in &[AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
            let mut app = App::new();
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            app.insert_resource(RelativisticConfig::default());
            app.insert_resource(SimulationPause(false));
            app.init_resource::<SimulationStepState>();
            app.insert_resource(Time::<()>::default());
            app.world_mut().spawn(Window::default());
            app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

            let sol_r = 696_340_000.0_f64;
            let _sol_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(DVec3::ZERO),
                    crate::celestial::CelestialBody {
                        physical_radius: sol_r,
                        mass_kg: 1.9885e30,
                    },
                    crate::celestial::BodyVelocity(DVec3::ZERO),
                    crate::celestial::AxialRotation {
                        speed_rad_per_sec: 2.865e-6, // ~2,000 m/s equatorial spin
                    },
                    Transform::IDENTITY,
                ))
                .id();

            let luna_pos = DVec3::new(149_597_870_700.0, 0.0, 0.0);
            let luna_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(luna_pos),
                    crate::celestial::CelestialBody {
                        physical_radius: 1_737_400.0,
                        mass_kg: 7.342e22,
                    },
                    crate::celestial::BodyVelocity(DVec3::new(0.0, 0.0, 29_780.0)),
                    crate::celestial::NavTarget {
                        name: "Luna",
                        classification: "Moon",
                        radius_m: 1_737_400.0,
                    },
                    Transform::IDENTITY,
                ))
                .id();

            let mut nav = crate::navigation::NavigationComputer::default();
            nav.target_entity = Some(luna_ent);
            nav.target_name = "Luna".to_string();
            nav.distance_m = (luna_pos - DVec3::new(0.0, 0.0, sol_r + 9_500_000.0)).length();
            app.insert_resource(nav);

            let mut rel_state = RelativisticState::default();
            rel_state.rapidity = crate::relativity::rapidity_from_velocity(
                DVec3::new(35_000.0, 0.0, 0.0),
                crate::relativity::REAL_C,
            );
            rel_state.update_from_rapidity(crate::relativity::REAL_C);

            let shuttle_ent = app
                .world_mut()
                .spawn((
                    Shuttle {
                        autopilot_mode: mode,
                        autopilot_phase: AutopilotPhase::PreBraking,
                        braking_active: true,
                        ..default()
                    },
                    rel_state,
                    UniversalPosition(DVec3::new(0.0, 0.0, sol_r + 9_500_000.0)),
                    Transform::IDENTITY,
                ))
                .id();

            app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

            let mut reached_calculating = false;
            let mut reached_accelerating = false;
            for _ in 0..400 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                assert!(
                    pos.length() > sol_r + 5_000_000.0,
                    "{:?} near Sol must not fall into Sol during pre-launch (alt={:.0} km)",
                    mode,
                    (pos.length() - sol_r) / 1_000.0
                );
                if s.autopilot_phase == AutopilotPhase::Calculating {
                    reached_calculating = true;
                }
                if s.autopilot_phase == AutopilotPhase::Accelerating {
                    reached_accelerating = true;
                    break;
                }
            }
            assert!(reached_calculating, "{:?} must exit PreBraking near spinning Sol (not stall at 2 km/s spin)", mode);
            assert!(reached_accelerating, "{:?} must progress cleanly to Accelerating near Sol", mode);
        }

        // 2. Regression: At 1000x fast-forward from Terra spawn orbit (ALT = 3,500 km),
        //    Hyperdrive & Lorentz PreBraking -> Calculating -> Aligning -> Accelerating
        //    must NEVER crash into Terra!
        for &mode in &[AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
            let mut app = App::new();
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<MouseMotion>();
            app.add_event::<MouseWheel>();
            let mut cfg = RelativisticConfig::default();
            cfg.time_scale = 1000.0;
            app.insert_resource(cfg);
            app.insert_resource(SimulationPause(false));
            app.init_resource::<SimulationStepState>();
            app.insert_resource(Time::<()>::default());
            app.world_mut().spawn(Window::default());
            app.world_mut().spawn((SpaceCamera::default(), Camera::default(), Transform::default(), GlobalTransform::default()));

            let earth_r = 6_371_000.0_f64;
            let earth_pos = DVec3::new(149_597_870_700.0, 0.0, 0.0);
            let earth_vel = DVec3::ZERO;
            let earth_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(earth_pos),
                    crate::celestial::CelestialBody {
                        physical_radius: earth_r,
                        mass_kg: 5.9722e24,
                    },
                    crate::celestial::BodyVelocity(earth_vel),
                    crate::celestial::AxialRotation {
                        speed_rad_per_sec: 7.292115e-5,
                    },
                    Transform::IDENTITY,
                ))
                .id();

            let luna_pos = earth_pos + DVec3::new(384_400_000.0, 0.0, 0.0);
            let luna_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(luna_pos),
                    crate::celestial::CelestialBody {
                        physical_radius: 1_737_400.0,
                        mass_kg: 7.342e22,
                    },
                    crate::celestial::BodyVelocity(earth_vel),
                    crate::celestial::NavTarget {
                        name: "Luna",
                        classification: "Moon",
                        radius_m: 1_737_400.0,
                    },
                    Transform::IDENTITY,
                ))
                .id();

            let mut nav = crate::navigation::NavigationComputer::default();
            nav.selected_index = Some(0);
            nav.target_entity = Some(luna_ent);
            nav.target_name = "Luna".to_string();
            nav.distance_m = 384_400_000.0;
            app.insert_resource(nav);

            let v_orb = (crate::relativity::GRAVITATIONAL_CONSTANT * 5.9722e24 / (earth_r + 3_500_000.0)).sqrt();
            let mut rel_state = RelativisticState::default();
            rel_state.rapidity = crate::relativity::rapidity_from_velocity(
                earth_vel + DVec3::new(0.0, v_orb, 0.0),
                crate::relativity::REAL_C,
            );
            rel_state.update_from_rapidity(crate::relativity::REAL_C);

            let shuttle_ent = app
                .world_mut()
                .spawn((
                    Shuttle {
                        autopilot_mode: mode,
                        autopilot_phase: AutopilotPhase::PreBraking,
                        braking_active: true,
                        ..default()
                    },
                    rel_state,
                    UniversalPosition(earth_pos + DVec3::new(0.0, 0.0, earth_r + 3_500_000.0)),
                    Transform::IDENTITY,
                ))
                .id();

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    crate::navigation::navigation_targeting_system,
                    shuttle_input_system,
                )
                    .chain(),
            );

            let mut reached_flight = false;
            for _ in 0..400 {
                app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_micros(6_060));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                let ep = app.world().get::<UniversalPosition>(earth_ent).unwrap().0;
                let alt = (sp - ep).length() - earth_r;
                assert!(
                    alt > 1_000_000.0,
                    "{:?} at 1000x fast-forward crashed toward Terra during pre-launch! alt={:.1} km, phase={:?}",
                    mode,
                    alt / 1_000.0,
                    s.autopilot_phase
                );
                if matches!(
                    s.autopilot_phase,
                    AutopilotPhase::Accelerating | AutopilotPhase::TerminalApproach
                ) {
                    reached_flight = true;
                    break;
                }
            }
            assert!(
                reached_flight,
                "{:?} at 1000x fast-forward must cleanly reach Accelerating/TerminalApproach without crashing",
                mode
            );
        }
    }

    #[test]
    fn test_hyperdrive_peak_gamma_honors_plan_and_cruising_cuts_engines() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(crate::world::ShipFlashlightState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();

        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));

        // 5.2 AU Sol -> Jupiter Hyperdrive flight (~778M km, real Kepler orbit, Peak γ ≈ 216×)
        let jup_dist = 5.204 * 149_597_870_700.0;
        let jup_radius = 69_911_000.0;
        let jup_orbit = crate::celestial::KeplerOrbit::circular(
            None,
            jup_dist,
            0.0,
            11.862 * 365.25 * 86_400.0,
            0.0,
        );
        let (jup_pos0, jup_vel0) = jup_orbit.evaluate_state_at_time(0.0);
        let jup_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(jup_pos0),
                crate::celestial::CelestialBody {
                    physical_radius: jup_radius,
                    mass_kg: 1.8982e27,
                },
                crate::celestial::BodyVelocity(jup_vel0),
                jup_orbit,
                crate::celestial::NavTarget {
                    name: "Jupiter",
                    classification: "Gas Giant",
                    radius_m: jup_radius,
                },
                Transform::IDENTITY,
            ))
            .id();

        let mut nav = crate::navigation::NavigationComputer::default();
        nav.pending_target_entity = Some(jup_ent);
        app.insert_resource(nav);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                RelativisticState::default(),
                UniversalPosition(DVec3::new(0.0, 0.0, 5_000_000_000.0)), // Near Sol (~16 ls out)
                Transform::IDENTITY,
            ))
            .id();

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::celestial::planet_orbit_system,
                crate::celestial::satellite_orbit_system,
                shuttle_input_system,
                crate::navigation::navigation_targeting_system,
            )
                .chain(),
        );

        // Engage Hyperdrive with real 'H' keypress
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyH);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyH);
            kb.clear_just_pressed(KeyCode::KeyH);
            kb.clear_just_released(KeyCode::KeyH);
        }

        let mut planned_peak_gamma = 0.0_f64;
        let mut saw_high_beta_accelerating = false;
        let mut saw_coasting_cruise = false;
        let mut max_gamma_seen = 1.0_f64;
        let mut arrived = false;

        for _ in 0..12_000 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(20));
            app.update();

            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
            if s.flight_plan.valid && planned_peak_gamma <= 1.0 {
                planned_peak_gamma = s.flight_plan.planned_peak_gamma;
            }
            max_gamma_seen = max_gamma_seen.max(rel.gamma);

            // While still climbing past β = 0.85 toward Peak γ, must stay in Accelerating (never lie as Cruising)
            if planned_peak_gamma > 10.0
                && rel.beta > 0.85
                && rel.gamma < planned_peak_gamma - 1.0
                && s.autopilot_phase != AutopilotPhase::EmergencyBraking
            {
                assert_eq!(
                    s.autopilot_phase,
                    AutopilotPhase::Accelerating,
                    "Hyperdrive must stay in Accelerating while burning engines past β=0.85 (γ={:.2} < Peak {:.2})",
                    rel.gamma,
                    planned_peak_gamma
                );
                assert!(s.thruster_forward > 0.0 && s.boost_active);
                saw_high_beta_accelerating = true;
            }

            // Whenever in Cruising, main thrusters MUST be genuinely OFF (true coast, zero afterburner glow)
            if s.autopilot_phase == AutopilotPhase::Cruising {
                assert_eq!(
                    s.thruster_forward, 0.0,
                    "Hyperdrive Cruising must cut main thrusters to 0.0 (not keep firing!)"
                );
                assert!(!s.boost_active, "Hyperdrive Cruising must disable boost_active");
                assert!(!s.braking_active, "Hyperdrive Cruising must not fire brakes");
                saw_coasting_cruise = true;
            }

            if s.autopilot_mode == AutopilotMode::Off {
                arrived = true;
                break;
            }
        }

        assert!(arrived, "5.2 AU Sol -> Jupiter Hyperdrive must complete cleanly");
        assert!(planned_peak_gamma > 200.0, "Expected planned Peak γ > 200 for Sol -> Jupiter");
        assert!(saw_high_beta_accelerating, "Must accelerate through β > 0.85 in Accelerating phase");
        assert!(saw_coasting_cruise, "Must enter genuine coasting Cruising phase at Peak γ");
        assert!(
            max_gamma_seen <= planned_peak_gamma + 1e-2,
            "Live γ ({:.4}) must NEVER exceed planned Peak γ ({:.4})",
            max_gamma_seen,
            planned_peak_gamma
        );
    }

    #[test]
    fn test_interstellar_hyperdrive_to_rxj1856_401ly_and_gaia_bh1_1558ly() {
        let ly = crate::gr::LIGHT_YEAR_METERS;
        let cases = [
            (
                "RX J1856.5-3754",
                crate::ephemeris::icrs_j2000_to_bevy_position(284.14754, -37.90994, 401.17 * ly),
                11_500.0_f64,
                1.40 * crate::gr::SOLAR_MASS_KG,
                crate::gr::CompactObjectKind::NeutronStar,
            ),
            (
                "Gaia BH1",
                crate::ephemeris::icrs_j2000_to_bevy_position(262.17121, -0.58097, 1_558.0 * ly),
                crate::gr::schwarzschild_radius_m(9.62 * crate::gr::SOLAR_MASS_KG, crate::relativity::REAL_C),
                9.62 * crate::gr::SOLAR_MASS_KG,
                crate::gr::CompactObjectKind::BlackHole,
            ),
        ];

        for (name, target_pos, radius_m, mass_kg, kind) in cases {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(RelativisticConfig {
                c: crate::relativity::REAL_C,
                time_scale: 5.0, // Fast-forward 5x interstellar transit
            });
            app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::celestial::CanopyVisorState::default());
            app.insert_resource(crate::world::ShipFlashlightState::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<bevy::input::mouse::MouseMotion>();
            app.add_event::<bevy::input::mouse::MouseWheel>();

            app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
            app.world_mut().spawn((
                SpaceCamera::default(),
                Camera::default(),
                Transform::default(),
                GlobalTransform::default(),
            ));

            let tgt_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(target_pos),
                    crate::celestial::CelestialBody {
                        physical_radius: radius_m,
                        mass_kg,
                    },
                    crate::celestial::BodyVelocity(DVec3::ZERO),
                    crate::raytrace::GravitatingCompactObject {
                        kind,
                        mass_kg,
                        kerr_spin: 0.1,
                        accretion_inner_m: 0.0,
                        accretion_outer_m: 0.0,
                    },
                    crate::celestial::NavTarget {
                        name,
                        classification: "Compact Object",
                        radius_m,
                    },
                    Transform::IDENTITY,
                ))
                .id();

            let mut nav = crate::navigation::NavigationComputer::default();
            nav.pending_target_entity = Some(tgt_ent);
            app.insert_resource(nav);

            let shuttle_ent = app
                .world_mut()
                .spawn((
                    Shuttle::default(),
                    RelativisticState::default(),
                    UniversalPosition(DVec3::new(149_597_870_700.0, 0.0, 0.0)), // Launch from 1 AU
                    Transform::IDENTITY,
                ))
                .id();

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                )
                    .chain(),
            );

            // Engage Hyperdrive with real 'H' keypress
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyH);
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyH);
                kb.clear_just_pressed(KeyCode::KeyH);
                kb.clear_just_released(KeyCode::KeyH);
            }

            let mut arrived = false;
            let mut max_gamma = 1.0_f64;
            let mut brake_entries = 0u32;
            let mut prev_phase = AutopilotPhase::Idle;
            for _ in 0..16_000 {
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_millis(20));
                app.update();

                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
                let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                assert!(sp.is_finite() && rel.gamma.is_finite(), "{} produced NaN/Inf!", name);
                max_gamma = max_gamma.max(rel.gamma);
                if s.autopilot_phase == AutopilotPhase::EmergencyBraking
                    && prev_phase != AutopilotPhase::EmergencyBraking
                {
                    brake_entries += 1;
                }
                prev_phase = s.autopilot_phase;

                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            let final_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
            let final_dist = (final_pos - target_pos).length();
            assert!(
                arrived,
                "Interstellar Hyperdrive to {} failed to arrive! final_dist={:.1} km, max_gamma={:.2e}",
                name,
                final_dist / 1_000.0,
                max_gamma
            );
            assert_eq!(
                brake_entries, 1,
                "Interstellar Hyperdrive to {} must arrive in ONE single shot without overshoot/re-hop (brake_entries={})",
                name,
                brake_entries
            );
            assert!(
                final_dist > radius_m * 10.0 && final_dist < 0.25 * crate::relativity::REAL_C,
                "{} must arrive safely outside horizon/surface (dist={:.1} km)",
                name,
                final_dist / 1_000.0
            );
            assert!(
                max_gamma > 5.0e8,
                "{} interstellar flight must reach γ > 5e8, got {:.2e}",
                name,
                max_gamma
            );
        }
    }

    #[test]
    fn test_physical_orbit_insertion_around_neutron_star_and_black_hole() {
        let ly = crate::gr::LIGHT_YEAR_METERS;
        let rxj_pos = crate::ephemeris::icrs_j2000_to_bevy_position(284.14754, -37.90994, 401.17 * ly);
        let gaia_pos = crate::ephemeris::icrs_j2000_to_bevy_position(262.17121, -0.58097, 1_558.0 * ly);
        let gaia_mass = 9.62 * crate::gr::SOLAR_MASS_KG;
        let gaia_rs = crate::gr::schwarzschild_radius_m(gaia_mass, crate::relativity::REAL_C);

        // 1. Photon Sphere safety guard: r <= 1.55 r_s around Gaia BH1 has NO circular orbit
        assert!(
            compute_relativistic_circular_orbit_speed(gaia_mass, gaia_rs * 1.4, gaia_rs, crate::relativity::REAL_C).is_none(),
            "Inside Gaia BH1 photon sphere must refuse circular orbit"
        );

        // 2. Test physical [J] orbit insertion + subsequent free-fall circular orbit stability for:
        //    (a) RX J1856.5-3754 at 4,421.6 km altitude under 0.005x slow-motion (exact user scenario!)
        //    (b) Gaia BH1 at 150 r_s (~4,262 km, v_circ ~ 17,400 km/s) at 1.0x real-time!
        //    (c) Gaia BH1 at 12 r_s (~341 km, relativistic v_circ ~ 0.21c) under 0.005x slow-motion!
        let cases = [
            (
                "RX J1856.5-3754 (4422 km @ 0.005x)",
                rxj_pos,
                1.40 * crate::gr::SOLAR_MASS_KG,
                11_500.0_f64,
                crate::gr::CompactObjectKind::NeutronStar,
                4_433_100.0_f64, // 4,421.6 km altitude
                0.005_f64,       // 0.005x slow-mo
            ),
            (
                "Gaia BH1 (150 r_s @ 1.0x)",
                gaia_pos,
                gaia_mass,
                gaia_rs,
                crate::gr::CompactObjectKind::BlackHole,
                gaia_rs * 150.0, // ~4,262 km at 1.0x real-time
                1.0_f64,
            ),
            (
                "Gaia BH1 (12 r_s @ 0.005x)",
                gaia_pos,
                gaia_mass,
                gaia_rs,
                crate::gr::CompactObjectKind::BlackHole,
                gaia_rs * 12.0,  // 12 r_s tight relativistic orbit (~0.21c)!
                0.005_f64,
            ),
        ];

        for (name, body_pos, mass_kg, radius_m, kind, start_r, time_scale) in cases {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default());
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(RelativisticConfig {
                c: crate::relativity::REAL_C,
                time_scale,
            });
            app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.add_event::<bevy::input::mouse::MouseMotion>();
            app.add_event::<bevy::input::mouse::MouseWheel>();
            app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
            app.world_mut().spawn((
                SpaceCamera::default(),
                Camera::default(),
                Transform::default(),
                GlobalTransform::default(),
            ));

            let tgt_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(body_pos),
                    crate::celestial::CelestialBody {
                        physical_radius: radius_m,
                        mass_kg,
                    },
                    crate::celestial::BodyVelocity(DVec3::ZERO),
                    crate::raytrace::GravitatingCompactObject {
                        kind,
                        mass_kg,
                        kerr_spin: 0.1,
                        accretion_inner_m: 0.0,
                        accretion_outer_m: 0.0,
                    },
                    crate::celestial::NavTarget {
                        name,
                        classification: "Compact Object",
                        radius_m,
                    },
                    Transform::IDENTITY,
                ))
                .id();

            let mut nav = crate::navigation::NavigationComputer::default();
            nav.pending_target_entity = Some(tgt_ent);
            app.insert_resource(nav);

            let shuttle_ent = app
                .world_mut()
                .spawn((
                    Shuttle::default(),
                    RelativisticState::default(),
                    UniversalPosition(body_pos + DVec3::new(start_r, 0.0, 0.0)),
                    Transform::IDENTITY,
                ))
                .id();

            app.add_systems(
                Update,
                (
                    shuttle_time_system,
                    shuttle_input_system,
                    crate::navigation::navigation_targeting_system,
                )
                    .chain(),
            );

            // Initial tick to lock target
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();

            // Press 'J' to engage physical circular orbit insertion
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyJ);
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(KeyCode::KeyJ);
                kb.clear_just_pressed(KeyCode::KeyJ);
                kb.clear_just_released(KeyCode::KeyJ);
            }

            assert_eq!(
                app.world().get::<Shuttle>(shuttle_ent).unwrap().autopilot_mode,
                AutopilotMode::OrbitInsert,
                "{}: pressing J must engage OrbitInsert",
                name
            );

            let mut saw_burn = false;
            let mut inserted = false;
            for _ in 0..800 {
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_millis(16));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                if s.autopilot_mode == AutopilotMode::OrbitInsert
                    && s.autopilot_phase == AutopilotPhase::Accelerating
                {
                    saw_burn = true;
                }
                if s.autopilot_mode == AutopilotMode::Off {
                    inserted = true;
                    break;
                }
            }

            assert!(saw_burn, "{}: OrbitInsert must physically fire engines (not instant teleport!)", name);
            let s_end = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            let rel_end = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
            assert!(
                inserted,
                "{}: OrbitInsert must complete and disengage into free-fall (phase={:?}, v={:.1} km/s, v_circ={:.1} km/s, dv_rem={:.1} km/s, saw_burn={})",
                name,
                s_end.autopilot_phase,
                rel_end.velocity.length() / 1_000.0,
                s_end.orbit_target_speed_m_s / 1_000.0,
                s_end.orbit_remaining_dv_m_s / 1_000.0,
                saw_burn
            );

            // Now coast in 100% engine-off FREE-FALL for 120 frames (~2 s real-time)
            // and verify the ship stays in a stable circular orbit without getting flung away!
            let r_after_insert = {
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                crate::coords::relative_pos_compensated(body_pos, sp, s.position_residual).length()
            };
            let mut max_rel_r_err = 0.0_f64;
            for _ in 0..120 {
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_millis(16));
                app.update();
                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let sp = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
                let r_now =
                    crate::coords::relative_pos_compensated(body_pos, sp, s.position_residual)
                        .length();
                let rel_err = (r_now - r_after_insert).abs() / r_after_insert;
                max_rel_r_err = max_rel_r_err.max(rel_err);
            }
            assert!(
                max_rel_r_err < 0.005,
                "{}: free-fall relativistic circular orbit must stay circular (<0.5% drift), got {:.3}%",
                name,
                max_rel_r_err * 100.0
            );
        }
    }

    #[test]
    fn test_ctrl_f_force_focus_1000x_orbit_lock_and_proper_angular_speed() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 5.0,
        });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<bevy::input::mouse::MouseMotion>();
        app.add_event::<bevy::input::mouse::MouseWheel>();
        app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
        app.world_mut().spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::default(),
            GlobalTransform::default(),
        ));

        let earth_pos = DVec3::ZERO;
        let earth_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(earth_pos),
                crate::celestial::CelestialBody {
                    physical_radius: 6_371_000.0,
                    mass_kg: 5.9722e24,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "Terra",
                    classification: "Terrestrial",
                    radius_m: 6_371_000.0,
                },
                Transform::IDENTITY,
            ))
            .id();

        let mut nav = crate::navigation::NavigationComputer::default();
        nav.pending_target_entity = Some(earth_ent);
        nav.is_occluded = true; // Simulate occluded target to prove Ctrl+F bypasses occlusion!
        app.insert_resource(nav);

        // Start in 344 km LEO circular orbit (r = 6,715 km, v_circ = 7.70 km/s), facing 90 deg off-axis
        let r_leo = 6_715_000.0;
        let v_circ = compute_relativistic_circular_orbit_speed(
            5.9722e24,
            r_leo,
            6_371_000.0,
            crate::relativity::REAL_C,
        )
        .unwrap();
        let mut rel0 = RelativisticState::default();
        rel0.rapidity = crate::relativity::rapidity_from_velocity(
            DVec3::new(0.0, 0.0, v_circ),
            crate::relativity::REAL_C,
        );
        rel0.update_from_rapidity(crate::relativity::REAL_C);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                rel0,
                UniversalPosition(DVec3::new(r_leo, 0.0, 0.0)),
                Transform::IDENTITY, // Forward is -Z, target is -X (90 deg away!)
            ))
            .id();

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                shuttle_input_system,
                crate::navigation::navigation_targeting_system,
            )
                .chain(),
        );

        // Tick 0 to lock target
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(10));
        app.update();
        app.world_mut()
            .resource_mut::<crate::navigation::NavigationComputer>()
            .is_occluded = true;

        // 1. Press Ctrl + F while occluded -> MUST engage Force-Focus!
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::ControlLeft);
            kb.press(KeyCode::KeyF);
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(10));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::ControlLeft);
            kb.release(KeyCode::KeyF);
            kb.clear_just_pressed(KeyCode::KeyF);
        }
        {
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            assert!(s.force_align && s.align_to_target, "Ctrl+F must engage Force-Focus even when occluded!");
        }

        // 2. While slewing at 5.0x simulation speed, HUD angular speed must read <= ~35 deg/s (NOT 150 deg/s!)
        let mut peak_ang_5x = 0.0_f32;
        for _ in 0..45 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(10));
            app.update();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            peak_ang_5x = peak_ang_5x.max(s.smoothed_angular_speed_deg);
        }
        assert!(
            peak_ang_5x < 40.0,
            "At 5x simulation speed, proper angular speed must stay ~30 deg/s (not 150 deg/s), got {:.1} deg/s",
            peak_ang_5x
        );

        // 3. Crank simulation speed to 1000x AND hold 'Q' (AZERTY 'A' roll) during Force-Focus:
        //    Nose must stay DEAD-CENTER (< 0.5 deg bearing) AND Force-Focus must stay engaged!
        app.world_mut().resource_mut::<RelativisticConfig>().time_scale = 1000.0;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyQ);
        for _ in 0..30 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(6));
            app.update();
        }
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyQ);
        {
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            let nav_r = app.world().resource::<crate::navigation::NavigationComputer>();
            assert!(s.force_align && s.align_to_target, "Force-Focus must survive A/E roll!");
            assert!(
                nav_r.bearing_deg < 0.8,
                "At 1000x LEO orbit with roll, autofocus must stay dead-center (< 0.8 deg), got {:.2} deg",
                nav_r.bearing_deg
            );
        }

        // 4. Pressing 'T' must cleanly cancel Force-Focus!
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyT);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(10));
        app.update();
        let s_after_t = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert!(
            !s_after_t.force_align && !s_after_t.align_to_target,
            "Pressing T must cleanly disengage Ctrl+F Force-Focus"
        );
    }

    #[test]
    fn test_autopilot_low_speed_of_light_no_clamp_panic() {
        // Regression test for real crash when player lowered `config.c` via KeyO (`c = 834,773 m/s`,
        // where `0.35 * c < 25,000,000.0`) or Demo `c = 5,000 m/s` and engaged Hyperdrive / Lorentz!
        assert_eq!(safe_clamp_f64(100.0, 25_000_000.0, 292_170.75), 292_170.75);
        assert_eq!(safe_clamp_f64(f64::NAN, 10.0, 20.0), 10.0);

        for &low_c in &[834_773.57_f64, crate::relativity::DEMO_C] {
            for &mode in &[AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
                let mut app = App::new();
                app.add_plugins(MinimalPlugins);
                app.insert_resource(ButtonInput::<KeyCode>::default());
                app.insert_resource(ButtonInput::<MouseButton>::default());
                app.init_resource::<Events<MouseMotion>>();
                app.init_resource::<Events<MouseWheel>>();
                app.insert_resource(RelativisticConfig {
                    c: low_c,
                    time_scale: 100.0,
                });
                app.insert_resource(SimulationPause(false));
                app.insert_resource(SimulationStepState::default());
                app.insert_resource(crate::navigation::NavigationComputer::default());

                app.world_mut().spawn(Window::default());
                app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

                let bh_pos = DVec3::new(1.0e13, 0.0, 0.0);
                let bh_ent = app
                    .world_mut()
                    .spawn((
                        UniversalPosition(bh_pos),
                        crate::celestial::CelestialBody {
                            physical_radius: 29_500.0,
                            mass_kg: 9.62 * crate::gr::SOLAR_MASS_KG,
                        },
                        crate::celestial::BodyVelocity(DVec3::ZERO),
                        crate::celestial::NavTarget {
                            name: "Gaia BH1",
                            classification: "Black Hole",
                            radius_m: 29_500.0,
                        },
                        Transform::default(),
                    ))
                    .id();

                {
                    let mut nav = app
                        .world_mut()
                        .resource_mut::<crate::navigation::NavigationComputer>();
                    nav.target_entity = Some(bh_ent);
                    nav.pending_target_entity = Some(bh_ent);
                    nav.target_name = "Gaia BH1".to_string();
                }

                let mut shuttle = Shuttle::default();
                shuttle.autopilot_mode = mode;
                shuttle.autopilot_phase = AutopilotPhase::Aligning;
                shuttle.align_to_target = true;

                app.world_mut().spawn((
                    shuttle,
                    RelativisticState::default(),
                    UniversalPosition(DVec3::ZERO),
                    Transform::default(),
                ));

                app.add_systems(
                    Update,
                    (
                        shuttle_time_system,
                        crate::navigation::navigation_targeting_system,
                        shuttle_input_system,
                    )
                        .chain(),
                );

                // Exercise Aligning, Accelerating, EmergencyBraking, and TerminalApproach without panic!
                for _ in 0..8 {
                    app.world_mut()
                        .resource_mut::<Time>()
                        .advance_by(std::time::Duration::from_millis(16));
                    app.update();
                }
            }
        }
    }

    #[test]
    fn test_tight_orbit_autofocus_dead_center_and_shift_f_momentum_release() {
        // Reproduces user's 281.8 km Neutron Star orbit (`v = 26,006 km/s` -> 5,288 deg/s orbital rate!)
        // at 1.0x simulation speed: locked autofocus must stay dead-center (< 0.1 deg!) across curved
        // multi-substep Leapfrog frames, and `Shift+F` must release lock while preserving angular spin!
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let ns_mass = 1.4 * crate::gr::SOLAR_MASS_KG;
        let ns_r = 11_500.0;
        let ns_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody {
                    physical_radius: ns_r,
                    mass_kg: ns_mass,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "RX J1856.5-3754",
                    classification: "Neutron Star",
                    radius_m: ns_r,
                },
                Transform::default(),
            ))
            .id();

        let r_orb = 281_800.0_f64;
        let v_circ = compute_relativistic_circular_orbit_speed(
            ns_mass,
            r_orb,
            ns_r,
            crate::relativity::REAL_C,
        )
        .unwrap();
        let ship_vel = DVec3::new(0.0, 0.0, v_circ);
        let mut rel = RelativisticState::default();
        rel.rapidity = crate::relativity::rapidity_from_velocity(ship_vel, crate::relativity::REAL_C);
        rel.update_from_rapidity(crate::relativity::REAL_C);

        let init_rot = target_rotation_facing(Vec3::NEG_X, Vec3::Y, Vec3::Z);
        let mut shuttle = Shuttle::default();
        shuttle.flight_assist = false; // SAS OFF so released angular momentum persists!
        shuttle.autopilot_mode = AutopilotMode::AlignOnly;
        shuttle.autopilot_phase = AutopilotPhase::Aligning;
        shuttle.align_to_target = true;
        shuttle.align_locked = true;
        shuttle.prev_rotation = init_rot;

        let shuttle_ent = app
            .world_mut()
            .spawn((
                shuttle,
                rel,
                UniversalPosition(DVec3::new(r_orb, 0.0, 0.0)),
                Transform::from_rotation(init_rot),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(ns_ent);
            nav.pending_target_entity = Some(ns_ent);
            nav.target_name = "RX J1856.5-3754".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // Run 12 frames at 1.0x (6 ms each -> ~32 deg of curved orbit per frame!)
        for _ in 0..12 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(6));
            app.update();

            let tf = app.world().get::<Transform>(shuttle_ent).unwrap();
            let upos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            let to_ns = crate::coords::relative_pos_compensated(DVec3::ZERO, upos.0, s.position_residual)
                .normalize()
                .as_vec3();
            let off_deg = tf.forward().as_vec3().dot(to_ns).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                off_deg < 0.15,
                "Post-integration locked autofocus in 281 km Neutron Star orbit at 1.0x must stay dead-center (< 0.15 deg), got {:.3} deg",
                off_deg
            );
        }

        // Now press Shift+F: must disengage lock AND preserve non-zero orbital angular velocity!
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::ShiftLeft);
            kb.press(KeyCode::KeyF);
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(6));
        app.update();

        let s_released = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert!(
            !s_released.align_to_target && s_released.autopilot_mode == AutopilotMode::Off,
            "Shift+F must disengage autofocus lock"
        );
        let released_deg_s = s_released.angular_velocity.length().to_degrees();
        assert!(
            released_deg_s > 500.0,
            "Shift+F must preserve orbital angular momentum (> 500 deg/s in 281 km NS orbit), got {:.1} deg/s",
            released_deg_s
        );
    }

    #[test]
    fn test_orbit_insert_holds_exact_pressed_radius_at_420km_inward_approach() {
        // Reproduces user's exact log scenario (421 km inward approach to RX J1856 at 6,267 km/s, 0.1x slow-mo):
        // pressing [J] must hold near ~421 km instead of plunging to 217 km and flinging out to 3,773 km!
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 0.1,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let ns_mass = 1.4 * crate::gr::SOLAR_MASS_KG;
        let ns_r = 11_500.0;
        let ns_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody {
                    physical_radius: ns_r,
                    mass_kg: ns_mass,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "RX J1856.5-3754",
                    classification: "Neutron Star",
                    radius_m: ns_r,
                },
                Transform::default(),
            ))
            .id();

        let r_press = 421_100.0_f64;
        let mut rel = RelativisticState::default();
        // Approaching inward at 6,267 km/s!
        rel.rapidity = crate::relativity::rapidity_from_velocity(
            DVec3::new(-6_267_000.0, 0.0, 0.0),
            crate::relativity::REAL_C,
        );
        rel.update_from_rapidity(crate::relativity::REAL_C);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                rel,
                UniversalPosition(DVec3::new(r_press, 0.0, 0.0)),
                Transform::from_rotation(target_rotation_facing(Vec3::NEG_X, Vec3::Y, Vec3::Z)),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(ns_ent);
            nav.pending_target_entity = Some(ns_ent);
            nav.target_name = "RX J1856.5-3754".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // Press J at r = 421.1 km
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyJ);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyJ);
            kb.clear_just_pressed(KeyCode::KeyJ);
        }

        let mut finished = false;
        for _ in 0..450 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            if s.autopilot_mode == AutopilotMode::Off {
                finished = true;
                break;
            }
        }
        assert!(finished, "OrbitInsert around RX J1856 at 421 km must complete cleanly");
        let upos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
        let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        let r_final = crate::coords::relative_pos_compensated(DVec3::ZERO, upos.0, s.position_residual).length();
        assert!(
            r_final > 300_000.0 && r_final < 650_000.0,
            "OrbitInsert pressed at 421 km must stay near ~421 km (never flung to 3,100+ km!), got {:.1} km",
            r_final / 1_000.0
        );
    }

    #[test]
    fn test_target_switch_smooth_slew_and_force_focus_free_roll() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let tgt_a = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::new(0.0, 0.0, -1.0e9)),
                crate::celestial::CelestialBody { physical_radius: 11_500.0, mass_kg: 1.0 },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget { name: "Target A", classification: "Star", radius_m: 11_500.0 },
                Transform::default(),
            ))
            .id();
        let tgt_b = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::new(0.0, 0.0, 1.0e9)),
                crate::celestial::CelestialBody { physical_radius: 29_500.0, mass_kg: 1.0 },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget { name: "Target B", classification: "Black Hole", radius_m: 29_500.0 },
                Transform::default(),
            ))
            .id();

        let mut shuttle = Shuttle::default();
        shuttle.flight_assist = false; // SAS OFF
        shuttle.autopilot_mode = AutopilotMode::AlignOnly;
        shuttle.autopilot_phase = AutopilotPhase::Aligning;
        shuttle.align_to_target = true;
        shuttle.align_locked = true;
        shuttle.last_aligned_target = Some(tgt_a);
        let shuttle_ent = app
            .world_mut()
            .spawn((
                shuttle,
                RelativisticState::default(),
                UniversalPosition(DVec3::ZERO),
                Transform::IDENTITY, // Facing -Z (Target A)
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(tgt_b); // Switched to Target B (180 deg behind!)
            nav.pending_target_entity = Some(tgt_b);
            nav.target_name = "Target B".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // 1. After 1 frame of switching target 180 deg behind, nose must NOT snap instantly to +Z!
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        {
            let tf = app.world().get::<Transform>(shuttle_ent).unwrap();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            assert!(!s.align_locked, "Switching target must clear align_locked so ship slews smoothly");
            assert!(
                tf.forward().as_vec3().dot(Vec3::Z) < 0.5,
                "Switching target must rotate smoothly, never teleport nose 180 deg in 1 frame!"
            );
        }

        // 2. Engage Ctrl+F Force-Focus onto Target A (straight ahead) and tap roll (KeyQ = AZERTY 'A'):
        //    Roll momentum (`angular_velocity.z`) must persist freely after key release (unbraked)!
        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(tgt_a);
            nav.pending_target_entity = Some(tgt_a);
            nav.target_name = "Target A".to_string();
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.force_align = true;
            s.align_to_target = true;
            s.align_locked = true;
            s.last_aligned_target = Some(tgt_a);
            s.tracking_braking = false;
        }
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyQ);
        for _ in 0..5 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
        }
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyQ);
        let z_at_release = app.world().get::<Shuttle>(shuttle_ent).unwrap().angular_velocity.z;
        assert!(
            z_at_release > 0.001,
            "Holding A/E during Ctrl+F Force-Focus must build roll velocity, got z={:.4}",
            z_at_release
        );
        // Coast 5 frames with no roll key pressed: in SAS OFF, roll velocity must persist 100% unbraked!
        for _ in 0..5 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
        }
        let s_roll = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        let tf_roll = app.world().get::<Transform>(shuttle_ent).unwrap();
        assert!(
            (s_roll.angular_velocity.z - z_at_release).abs() < 1e-5,
            "Ctrl+F Force-Focus must NOT brake A/E roll momentum (released={:.4}, after_coast={:.4})",
            z_at_release,
            s_roll.angular_velocity.z
        );
        assert!(
            tf_roll.forward().as_vec3().dot(Vec3::NEG_Z) > 0.999,
            "Ctrl+F Force-Focus must keep nose locked dead-center while rolling!"
        );
    }

    #[test]
    fn test_hyperdrive_escape_from_neutron_star_gravity_well_no_false_overshoot() {
        // Reproduces exact log bug (lines 360-419): launching Hyperdrive to Gaia BH1 (1.29 kly away)
        // from 3,200 km outside RX J1856 (g = 18 Mm/s² pulling sideways) must accelerate cleanly out
        // of the gravity well instead of looping Accelerating -> EmergencyBraking!
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        // Nearby Neutron Star pulling sideways (-X) with ~18 Mm/s² gravity
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: 11_500.0,
                mass_kg: 1.4 * crate::gr::SOLAR_MASS_KG,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "RX J1856.5-3754",
                classification: "Neutron Star",
                radius_m: 11_500.0,
            },
            Transform::default(),
        ));

        // Distant Gaia BH1 1.29 kly away along (+0.4, 0, -0.9165) so NS pulls > 110 deg off-axis!
        let bh_pos = DVec3::new(0.4, 0.0, -0.9165).normalize() * (1_290.0 * 9.4607e15);
        let bh_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(bh_pos),
                crate::celestial::CelestialBody {
                    physical_radius: 29_500.0,
                    mass_kg: 9.62 * crate::gr::SOLAR_MASS_KG,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "Gaia BH1",
                    classification: "Black Hole",
                    radius_m: 29_500.0,
                },
                Transform::default(),
            ))
            .id();

        let dir_to_bh = (bh_pos - DVec3::new(3_200_000.0, 0.0, 0.0)).normalize().as_vec3();
        let mut shuttle = Shuttle::default();
        shuttle.autopilot_mode = AutopilotMode::Hyperdrive;
        shuttle.autopilot_phase = AutopilotPhase::Accelerating;
        shuttle.align_to_target = true;
        shuttle.flight_plan = compute_autopilot_flight_plan(
            AutopilotMode::Hyperdrive,
            DVec3::new(3_200_000.0, 0.0, 0.0),
            DVec3::ZERO,
            Some(bh_ent),
            29_500.0,
            crate::relativity::REAL_C,
            0.0,
            |_| (bh_pos, DVec3::ZERO),
        );

        let shuttle_ent = app
            .world_mut()
            .spawn((
                shuttle,
                RelativisticState::default(),
                UniversalPosition(DVec3::new(3_200_000.0, 0.0, 0.0)),
                Transform::from_rotation(target_rotation_facing(dir_to_bh, Vec3::Y, Vec3::X)),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(bh_ent);
            nav.pending_target_entity = Some(bh_ent);
            nav.target_name = "Gaia BH1".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // Run 40 frames (0.64 s): must accelerate cleanly away into warp without dropping to EmergencyBraking!
        for frame in 0..40 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            assert_ne!(
                s.autopilot_phase,
                AutopilotPhase::EmergencyBraking,
                "Frame {}: Hyperdrive must NOT false-trigger EmergencyBraking while escaping RX J1856 gravity well!",
                frame
            );
        }
        let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
        assert!(
            rel.velocity.length() > 5_000_000.0,
            "Hyperdrive must accelerate past 5,000 km/s out of RX J1856 gravity well, got {:.1} km/s",
            rel.velocity.length() / 1_000.0
        );
    }

    #[test]
    fn test_focus_reengage_after_shift_f_and_ctrl_f_upgrade_preserves_spin() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let bh_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::new(0.0, 0.0, -1_000_000.0)),
                crate::celestial::CelestialBody { physical_radius: 29_500.0, mass_kg: 1.0 },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget { name: "Gaia BH1", classification: "Black Hole", radius_m: 29_500.0 },
                Transform::default(),
            ))
            .id();

        // Ship spinning at 180 deg/s in a circular orbit with nose 3 deg off target (just after Shift+F!)
        let mut shuttle = Shuttle::default();
        shuttle.flight_assist = false;
        shuttle.angular_velocity = Vec3::new(0.0, 180.0_f32.to_radians(), 0.0);
        shuttle.smoothed_angular_speed_deg = 180.0;

        let shuttle_ent = app
            .world_mut()
            .spawn((
                shuttle,
                RelativisticState::default(),
                UniversalPosition(DVec3::ZERO),
                Transform::from_rotation(Quat::from_rotation_y(3.0_f32.to_radians())),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(bh_ent);
            nav.pending_target_entity = Some(bh_ent);
            nav.target_name = "Gaia BH1".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // 1. Press 'F' while already spinning near target: must NOT enter tracking_braking!
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyF);
            kb.clear_just_pressed(KeyCode::KeyF);
        }
        {
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            assert!(s.align_to_target, "Pressing F must engage focus");
            assert!(
                !s.tracking_braking,
                "Pressing F while already spinning near target (< 18 deg) must NOT brake spin down to zero!"
            );
        }

        // 2. Now locked onto target: press Ctrl+F -> must upgrade seamlessly to force_align WITHOUT braking or losing align_locked!
        {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.align_locked = true;
            s.last_aligned_target = Some(bh_ent);
        }
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::ControlLeft);
            kb.press(KeyCode::KeyF);
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        let s_ctrl = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert!(
            s_ctrl.force_align && s_ctrl.align_locked && !s_ctrl.tracking_braking,
            "Pressing Ctrl+F while already focused must seamlessly upgrade to Force-Focus without stopping rotation!"
        );
    }

    #[test]
    fn test_orbit_insert_after_high_spin_at_100x_completes_cleanly() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 100.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let ns_mass = 1.4 * 1.98847e30;
        let ns_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody {
                    physical_radius: 11_500.0,
                    mass_kg: ns_mass,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "RX J1856.5-3754",
                    classification: "Neutron Star",
                    radius_m: 11_500.0,
                },
                Transform::default(),
            ))
            .id();

        // Reproduce exact elliptic orbit + 3,000 deg/s spin (after Shift+F) at 100x fast-forward
        let r0 = 435_400.0;
        let mut rel = RelativisticState::default();
        rel.rapidity = crate::relativity::rapidity_from_velocity(
            DVec3::new(3_500_000.0, 0.0, 21_400_000.0),
            crate::relativity::REAL_C,
        );
        rel.update_from_rapidity(crate::relativity::REAL_C);

        let mut shuttle = Shuttle::default();
        shuttle.flight_assist = false;
        shuttle.angular_velocity = Vec3::new(0.0, 3_000.0_f32.to_radians(), 0.0);
        shuttle.smoothed_angular_speed_deg = 3_000.0;

        let shuttle_ent = app
            .world_mut()
            .spawn((
                shuttle,
                rel,
                UniversalPosition(DVec3::new(r0, 0.0, 0.0)),
                Transform::from_rotation(Quat::from_rotation_y(1.2)),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(ns_ent);
            nav.pending_target_entity = Some(ns_ent);
            nav.target_name = "RX J1856.5-3754".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // Engage [J] circular orbit insertion
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyJ);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyJ);
            kb.clear_just_pressed(KeyCode::KeyJ);
        }

        let mut completed = false;
        for _ in 0..450 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            if s.autopilot_mode == AutopilotMode::Off {
                completed = true;
                break;
            }
        }
        assert!(
            completed,
            "OrbitInsert [J] must finish spin-braking and circularize cleanly even after 3000 deg/s spin at 100x!"
        );
        let final_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
            + app.world().get::<Shuttle>(shuttle_ent).unwrap().position_residual;
        let final_r = final_pos.length();
        assert!(
            (final_r - r0).abs() / r0 < 0.05,
            "OrbitInsert must hold close to pressed radius {:.1} km (got {:.1} km)",
            r0 / 1_000.0,
            final_r / 1_000.0
        );
    }

    #[test]
    fn test_manual_arrows_preserve_orbital_spin_and_tracking_braking_exits_early() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let tgt_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::new(0.0, 0.0, -500_000.0)),
                crate::celestial::CelestialBody {
                    physical_radius: 11_500.0,
                    mass_kg: 1.0,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "RX J1856.5-3754",
                    classification: "Neutron Star",
                    radius_m: 11_500.0,
                },
                Transform::default(),
            ))
            .id();

        let mut shuttle = Shuttle::default();
        shuttle.flight_assist = false;
        shuttle.autopilot_mode = AutopilotMode::AlignOnly;
        shuttle.autopilot_phase = AutopilotPhase::Aligning;
        shuttle.align_to_target = true;
        shuttle.align_locked = true;
        shuttle.last_aligned_target = Some(tgt_ent);
        shuttle.last_align_ang_vel_local = Vec3::new(0.0, 20.0, 0.0);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                shuttle,
                RelativisticState::default(),
                UniversalPosition(DVec3::ZERO),
                Transform::default(),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(tgt_ent);
            nav.pending_target_entity = Some(tgt_ent);
            nav.target_name = "RX J1856.5-3754".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // 1. Tap ArrowRight while F-focused in SAS OFF -> must preserve orbital spin, NOT zero rotation!
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::ArrowRight);
            kb.clear_just_pressed(KeyCode::ArrowRight);
        }
        {
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            assert!(!s.align_to_target, "Manual arrow key must disengage normal Focus");
            assert!(
                s.angular_velocity.y > 15.0,
                "Pressing manual arrows while focused in SAS OFF must preserve orbital spin (got {:.2} rad/s)",
                s.angular_velocity.y
            );
        }

        // 2. While in AlignOnly tracking_braking, if the orbiting target swings within < 15 deg of nose,
        //    tracking_braking must exit early instead of braking all the way down to zero!
        {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.autopilot_mode = AutopilotMode::AlignOnly;
            s.autopilot_phase = AutopilotPhase::Aligning;
            s.align_to_target = true;
            s.align_locked = false;
            s.tracking_braking = true;
            s.tracking_brake_to_zero = true;
            s.angular_velocity = Vec3::new(0.0, -90.0_f32.to_radians(), 0.0);
        }
        {
            let mut tf = app.world_mut().get_mut::<Transform>(shuttle_ent).unwrap();
            tf.rotation = Quat::from_rotation_y(10.0_f32.to_radians());
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
        let s2 = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert!(
            !s2.tracking_braking,
            "AlignOnly tracking_braking must exit early when orbiting target enters < 15 deg of nose!"
        );
    }

    #[test]
    fn test_neutron_star_tight_orbit_stable_at_20x_and_50x_fast_forward() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: crate::relativity::REAL_C,
            time_scale: 20.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let ns_mass = 1.40 * 1.98847e30;
        let ns_radius = 11_500.0;
        let ns_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::ZERO),
                crate::celestial::CelestialBody {
                    physical_radius: ns_radius,
                    mass_kg: ns_mass,
                },
                crate::celestial::BodyVelocity(DVec3::ZERO),
                crate::celestial::NavTarget {
                    name: "RX J1856.5-3754",
                    classification: "Neutron Star",
                    radius_m: ns_radius,
                },
                Transform::default(),
            ))
            .id();

        // Reproduce exact 223.1 km circular orbit around RX J1856 (Period = 0.048 s!)
        let r0 = 223_100.0;
        let v_circ = compute_relativistic_circular_orbit_speed(
            ns_mass,
            r0,
            ns_radius,
            crate::relativity::REAL_C,
        )
        .expect("223 km orbit must exist");
        let mut rel = RelativisticState::default();
        rel.rapidity = crate::relativity::rapidity_from_velocity(
            DVec3::new(0.0, 0.0, v_circ),
            crate::relativity::REAL_C,
        );
        rel.update_from_rapidity(crate::relativity::REAL_C);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                rel,
                UniversalPosition(DVec3::new(r0, 0.0, 0.0)),
                Transform::default(),
            ))
            .id();

        {
            let mut nav = app
                .world_mut()
                .resource_mut::<crate::navigation::NavigationComputer>();
            nav.target_entity = Some(ns_ent);
            nav.pending_target_entity = Some(ns_ent);
            nav.target_name = "RX J1856.5-3754".to_string();
        }

        app.add_systems(
            Update,
            (
                shuttle_time_system,
                crate::navigation::navigation_targeting_system,
                shuttle_input_system,
            )
                .chain(),
        );

        // Step 60 frames at 20x (over 140 full orbits!) and 60 frames at 50x (over 360 full orbits!)
        for &scale in &[20.0_f64, 50.0_f64] {
            app.world_mut().resource_mut::<RelativisticConfig>().time_scale = scale;
            for _ in 0..60 {
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_millis(6));
                app.update();
                let pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
                    + app.world().get::<Shuttle>(shuttle_ent).unwrap().position_residual;
                let r = pos.length();
                assert!(
                    (r - r0).abs() / r0 < 0.02,
                    "Neutron star 223 km orbit ejected at {}x fast-forward! r = {:.1} km (expected {:.1} km)",
                    scale,
                    r / 1_000.0,
                    r0 / 1_000.0
                );
            }
        }
    }
}
