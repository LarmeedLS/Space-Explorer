use bevy::math::DVec3;
use bevy::prelude::*;
use crate::coords::UniversalPosition;

use super::{CelestialFlightQuery, Shuttle};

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
        // Supermassive Black Hole (e.g. Sagittarius A*, r_s ~12.7M km): safe 24 r_s orbit outside the sweeping 18 r_s accretion disk
        body_radius * 24.0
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

/// Resolves the dominant nearby reference body's velocity for `PreBraking` or manual `[X]` Local Brake.
/// Uses surface altitude + `local_reference_priority_distance` so orbiting Station Alpha (R = 80 m, 7.26 km/s)
/// never steals reference from Terra while hovering over Terra or at spawn in 100x+ fast-forward.
/// When `include_surface_corotation` is true (manual `[X]` hover/touchdown), smoothly blends in the
/// body's co-rotating tangential surface velocity below `0.5 R`.
pub(crate) fn resolve_local_reference_velocity(
    upos: &UniversalPosition,
    shuttle: &Shuttle,
    locked_target: Option<Entity>,
    celestial_query: &CelestialFlightQuery,
    include_surface_corotation: bool,
) -> DVec3 {
    let mut best_score = f64::MAX;
    let mut best_v: Option<DVec3> = None;
    let mut fallback_alt = f64::MAX;
    let mut fallback_v = DVec3::ZERO;

    for (b_ent, b_upos, b_body, b_vel_opt, b_rot_opt, b_tf_opt, b_ellipsoid_opt, _, _) in
        celestial_query.iter()
    {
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
            if include_surface_corotation && b_body.physical_radius > 0.0 && d > 0.001 {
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
            locked_target,
        ) {
            if score < best_score {
                best_score = score;
                best_v = Some(compute_ref_v());
            }
        }
    }

    best_v.unwrap_or(fallback_v)
}
