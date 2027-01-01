use bevy::prelude::*;
use crate::flight::{FpsTracker, Shuttle, SimulationPause};
use crate::relativity::{RelativisticConfig, RelativisticState};

use super::formatting::{
    format_autopilot_accel, format_autopilot_duration, format_minimal_beta_pct, format_time_scale,
    format_timestamp_aligned,
};
use super::{
    set_text_color_if_changed, set_text_if_changed, AutopilotBannerDetailText, AutopilotBannerRoot,
    AutopilotBannerTitleText, FullHudElement, FullNavTargetPanel, HudDisplayMode, HudDisplayState,
    MinimalAutopilotBannerRoot, MinimalAutopilotBannerText, MinimalHudRoot, MinimalKinematicsText,
    MinimalMetricsText, MinimalTargetBox, MinimalTargetText, StartupCreditsToast,
};

/// Listens for [I] (cycle Minimal -> Hidden -> Full), [Shift+I] (previous mode), and [Ctrl+I] (hide/show toggle)
pub fn hud_display_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut hud_state: ResMut<HudDisplayState>,
) {
    if keyboard.just_pressed(KeyCode::KeyI) {
        let ctrl_pressed = keyboard.pressed(KeyCode::ControlLeft) || keyboard.pressed(KeyCode::ControlRight);
        let shift_pressed = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
        if ctrl_pressed {
            hud_state.toggle_hidden();
        } else if shift_pressed {
            hud_state.cycle_prev();
        } else {
            hud_state.cycle();
        }
    }
}

/// Applies active HUD display mode visibility (Full / Minimal / Hidden) and updates Minimal HUD readouts
pub fn hud_display_update_system(
    hud_state: Res<HudDisplayState>,
    shuttle_query: Query<(&Shuttle, &RelativisticState), With<Shuttle>>,
    config: Res<RelativisticConfig>,
    pause: Res<SimulationPause>,
    fps_tracker: Res<FpsTracker>,
    nav: Res<crate::navigation::NavigationComputer>,
    flashlight_state: Option<Res<crate::world::ShipFlashlightState>>,
    time: Option<Res<Time>>,
    mut last_minimal_secs: Local<f64>,
    mut full_hud_query: Query<&mut Node, (With<FullHudElement>, Without<MinimalHudRoot>, Without<MinimalTargetBox>, Without<StartupCreditsToast>)>,
    mut minimal_root_query: Query<&mut Node, (With<MinimalHudRoot>, Without<FullHudElement>, Without<MinimalTargetBox>, Without<StartupCreditsToast>)>,
    mut minimal_target_box_query: Query<(&mut Node, Option<&mut BorderColor>), (With<MinimalTargetBox>, Without<FullHudElement>, Without<MinimalHudRoot>, Without<StartupCreditsToast>)>,
    mut toast_query: Query<&mut Node, (With<StartupCreditsToast>, Without<FullHudElement>, Without<MinimalHudRoot>, Without<MinimalTargetBox>)>,
    mut min_kinematics_query: Query<&mut Text, (With<MinimalKinematicsText>, Without<MinimalTargetText>, Without<MinimalMetricsText>)>,
    mut min_target_query: Query<&mut Text, (With<MinimalTargetText>, Without<MinimalKinematicsText>, Without<MinimalMetricsText>)>,
    mut min_metrics_query: Query<&mut Text, (With<MinimalMetricsText>, Without<MinimalKinematicsText>, Without<MinimalTargetText>)>,
) {
    let full_display = if hud_state.mode == HudDisplayMode::Full {
        Display::Flex
    } else {
        Display::None
    };
    for mut node in full_hud_query.iter_mut() {
        if node.as_ref().display != full_display {
            node.display = full_display;
        }
    }

    let minimal_display = if hud_state.mode == HudDisplayMode::Minimal {
        Display::Flex
    } else {
        Display::None
    };
    for mut node in minimal_root_query.iter_mut() {
        if node.as_ref().display != minimal_display {
            node.display = minimal_display;
        }
    }

    let toast_display = if hud_state.mode == HudDisplayMode::Hidden {
        Display::None
    } else {
        Display::Flex
    };
    for mut node in toast_query.iter_mut() {
        if node.as_ref().display != toast_display {
            node.display = toast_display;
        }
    }

    if hud_state.mode != HudDisplayMode::Minimal {
        return;
    }

    // Throttle Minimal HUD numeric text updates to 30 Hz (0-frame latency on mode/pause/config/flashlight toggles)
    let now_secs = time.as_ref().map_or(0.0, |t| t.elapsed_secs_f64());
    let immediate = now_secs == 0.0
        || *last_minimal_secs <= 0.0
        || hud_state.is_changed()
        || pause.is_changed()
        || config.is_changed()
        || flashlight_state.as_ref().is_some_and(|f| f.is_changed());
    if !immediate && (now_secs - *last_minimal_secs) < (1.0 / 30.0) {
        return;
    }
    *last_minimal_secs = now_secs;

    let Ok((shuttle, rel_state)) = shuttle_query.get_single() else {
        return;
    };

    // 1. Minimal Top-Left Kinematics Pill (fixed-width padded columns + always-visible TIME scale)
    let speed = rel_state.velocity.length();
    let speed_str = if speed >= 10_000.0 {
        format!("{:>9.2} km/s", speed / 1_000.0)
    } else {
        format!("{:>10.1} m/s", speed)
    };

    let beta_pct_str = format_minimal_beta_pct(rel_state.beta, rel_state.gamma);
    let gamma_str = if rel_state.gamma >= 10_000.0 {
        format!("{:>7.2e}×", rel_state.gamma)
    } else {
        format!("{:>7.2}×", rel_state.gamma)
    };

    let time_scale_part = if (config.time_scale - 1.0).abs() < 0.00005 {
        format!("TIME: {:>7}", format_time_scale(config.time_scale))
    } else if config.time_scale < 1.0 {
        format!("TIME: {:>7} [SLOW-MO]", format_time_scale(config.time_scale))
    } else {
        format!("TIME: {:>7} [FAST-FWD]", format_time_scale(config.time_scale))
    };

    let mut status_tags: Vec<String> = Vec::new();
    if pause.0 {
        status_tags.push("[PAUSED]".to_string());
    } else if shuttle.autopilot_mode == crate::flight::AutopilotMode::Hyperdrive {
        status_tags.push("[WARP AP]".to_string());
    } else if shuttle.autopilot_mode == crate::flight::AutopilotMode::Lorentz {
        status_tags.push("[LORENTZ AP]".to_string());
    } else if shuttle.autopilot_mode == crate::flight::AutopilotMode::OrbitInsert {
        status_tags.push("[ORBIT AP]".to_string());
    } else if shuttle.retro_align {
        status_tags.push("[RETRO AIM]".to_string());
    } else if shuttle.force_align {
        status_tags.push("[FORCE AIM]".to_string());
    } else if shuttle.braking_active {
        status_tags.push("[BRAKE]".to_string());
    }
    if !shuttle.flight_assist {
        status_tags.push("[SAS OFF]".to_string());
    }
    if let Some(tag) = flashlight_state.as_ref().and_then(|f| f.mode.short_tag()) {
        status_tags.push(tag.to_string());
    }

    let mut second_line_parts: Vec<String> = vec![time_scale_part];
    if !status_tags.is_empty() {
        second_line_parts.push(status_tags.join("  "));
    }

    let line1 = format!(
        "SPD: {} ({})  •  γ: {}",
        speed_str,
        beta_pct_str,
        gamma_str,
    );
    let full_kinematics = format!("{}\n{}", line1, second_line_parts.join("  •  "));

    for mut text in min_kinematics_query.iter_mut() {
        set_text_if_changed(&mut text, full_kinematics.clone());
    }

    // 2. Minimal Top-Center Target & Altitude Pill (visible when a target is locked or near a body surface)
    let has_target = nav.target_entity.is_some();
    let near_proximity = match (&nav.closest_body_name, nav.closest_altitude_m) {
        (Some(c_name), Some(c_alt))
            if c_alt < 50_000_000.0
                || (shuttle.landed_body.is_some()
                    && shuttle.landed_body == nav.closest_body_entity) =>
        {
            let alt_label = if c_alt < 1.0
                || (shuttle.landed_body.is_some()
                    && shuttle.landed_body == nav.closest_body_entity)
            {
                "0 m [TOUCHDOWN]".to_string()
            } else {
                crate::navigation::format_nav_distance(c_alt)
            };
            Some((c_name.to_uppercase(), alt_label))
        }
        _ => None,
    };
    let show_center_pill = has_target || near_proximity.is_some();

    let target_border_col = if has_target && nav.is_occluded {
        BorderColor(Color::srgba(1.0, 0.45, 0.1, 0.88))
    } else {
        BorderColor(Color::srgba(0.2, 0.8, 0.6, 0.45))
    };
    for (mut node, border_opt) in minimal_target_box_query.iter_mut() {
        let target_display = if show_center_pill { Display::Flex } else { Display::None };
        if node.as_ref().display != target_display {
            node.display = target_display;
        }
        if let Some(mut border) = border_opt {
            border.set_if_neq(target_border_col);
        }
    }
    if has_target {
        let dist_str = crate::navigation::format_nav_distance(nav.distance_m);
        let rel_spd_str = if nav.relative_speed >= 1_000.0 {
            format!("{:>9.2} km/s", nav.relative_speed / 1_000.0)
        } else {
            format!("{:>10.1} m/s", nav.relative_speed)
        };
        let target_alt_label = if shuttle.landed_body.is_some()
            && nav.closest_body_entity == nav.target_entity
        {
            Some("0 m [TOUCHDOWN]".to_string())
        } else {
            nav.altitude_m.map(|alt| {
                if alt < 1.0 {
                    "0 m [TOUCHDOWN]".to_string()
                } else {
                    crate::navigation::format_nav_distance(alt)
                }
            })
        };

        let mut target_text = if let Some(alt_label) = target_alt_label {
            format!(
                "{}  •  DIST: {}\nALT: {}  •  REL: {}",
                nav.target_name.to_uppercase(),
                dist_str,
                alt_label,
                rel_spd_str
            )
        } else {
            format!(
                "{}  •  DIST: {}  •  REL: {}",
                nav.target_name.to_uppercase(),
                dist_str,
                rel_spd_str
            )
        };

        if nav.is_occluded {
            let obs_name = nav.occluded_by_name.as_deref().unwrap_or("OBSTACLE");
            target_text.push_str(&format!("\nWARN: BLOCKED BY [{}]", obs_name.to_uppercase()));
        }

        if nav.closest_body_entity != nav.target_entity {
            if let Some((prox_name, prox_alt)) = near_proximity {
                target_text.push_str(&format!("\nPROXIMITY: {}  •  ALT: {}", prox_name, prox_alt));
            }
        }

        for mut text in min_target_query.iter_mut() {
            set_text_if_changed(&mut text, target_text.clone());
        }
    } else if let Some((prox_name, prox_alt)) = near_proximity {
        let prox_text = format!("PROXIMITY: {}  •  ALT: {}", prox_name, prox_alt);
        for mut text in min_target_query.iter_mut() {
            set_text_if_changed(&mut text, prox_text.clone());
        }
    }

    // 3. Minimal Top-Right Clocks & FPS Pill (stacked 2-line digital-clock column alignment)
    let ship_clock = format_timestamp_aligned(rel_state.proper_time);
    let univ_clock = format_timestamp_aligned(rel_state.coordinate_time);
    for mut text in min_metrics_query.iter_mut() {
        set_text_if_changed(
            &mut text,
            format!(
                "τ {}  •  {:>3.0} FPS\nt {}  •  [I] HUD",
                ship_clock,
                fps_tracker.smoothed_fps,
                univ_clock,
            ),
        );
    }
}


/// Updates the centered Autopilot HUD Banner for Hyperdrive and Lorentz modes.
/// - In `HudDisplayMode::Full`, displays a clear plain-English explanation of the active phase
///   and the pre-calculated orbital intercept plan (intercept drift, peak γ/β, proper accel, Δτ/Δt).
/// - In `HudDisplayMode::Minimal`, displays a clean single-line status pill without technical clutter.
/// - In `HudDisplayMode::Hidden` or when autopilot is inactive, hides the banner completely.
pub fn update_autopilot_banner_system(
    hud_state: Res<HudDisplayState>,
    shuttle_query: Query<&Shuttle>,
    nav: Res<crate::navigation::NavigationComputer>,
    step_state: Option<Res<crate::flight::SimulationStepState>>,
    mut root_query: Query<
        (&mut Node, &mut BorderColor),
        (
            With<AutopilotBannerRoot>,
            Without<AutopilotBannerTitleText>,
            Without<AutopilotBannerDetailText>,
            Without<MinimalAutopilotBannerRoot>,
            Without<MinimalAutopilotBannerText>,
        ),
    >,
    mut title_query: Query<
        (&mut Text, &mut TextColor),
        (
            With<AutopilotBannerTitleText>,
            Without<AutopilotBannerRoot>,
            Without<AutopilotBannerDetailText>,
            Without<MinimalAutopilotBannerRoot>,
            Without<MinimalAutopilotBannerText>,
        ),
    >,
    mut detail_query: Query<
        (&mut Node, &mut Text),
        (
            With<AutopilotBannerDetailText>,
            Without<AutopilotBannerRoot>,
            Without<AutopilotBannerTitleText>,
            Without<MinimalAutopilotBannerRoot>,
            Without<MinimalAutopilotBannerText>,
        ),
    >,
    mut min_root_query: Query<
        (&mut Node, &mut BorderColor),
        (
            With<MinimalAutopilotBannerRoot>,
            Without<AutopilotBannerRoot>,
            Without<AutopilotBannerTitleText>,
            Without<AutopilotBannerDetailText>,
            Without<MinimalAutopilotBannerText>,
        ),
    >,
    mut min_text_query: Query<
        (&mut Text, &mut TextColor),
        (
            With<MinimalAutopilotBannerText>,
            Without<AutopilotBannerRoot>,
            Without<AutopilotBannerTitleText>,
            Without<AutopilotBannerDetailText>,
            Without<MinimalAutopilotBannerRoot>,
        ),
    >,
    mut full_nav_panel_query: Query<
        &mut BorderColor,
        (
            With<FullNavTargetPanel>,
            Without<AutopilotBannerRoot>,
            Without<MinimalAutopilotBannerRoot>,
        ),
    >,
) {
    // Automatically tint the Full HUD top-center Targeting & Navigation panel border warning orange
    // whenever the locked target is occluded (only in Full HUD and only when color actually changes).
    if hud_state.mode == HudDisplayMode::Full {
        let nav_panel_border = if nav.target_entity.is_some() && nav.is_occluded {
            BorderColor(Color::srgba(1.0, 0.45, 0.1, 0.90))
        } else {
            BorderColor(Color::srgba(0.2, 0.8, 0.6, 0.45))
        };
        for mut border in full_nav_panel_query.iter_mut() {
            border.set_if_neq(nav_panel_border);
        }
    }

    let Ok(shuttle) = shuttle_query.get_single() else {
        return;
    };

    let is_active_ap = matches!(
        shuttle.autopilot_mode,
        crate::flight::AutopilotMode::Hyperdrive
            | crate::flight::AutopilotMode::Lorentz
            | crate::flight::AutopilotMode::OrbitInsert
    );
    // In Full HUD, the left telemetry panel already displays the orange occlusion/orbit warning.
    // In Minimal (simplified) HUD, show a compact pill docked directly below the top-center target pill.
    let show_minimal_occlusion_alert = !is_active_ap
        && (shuttle.occlusion_warning_timer > 0.0 || shuttle.orbit_warning_timer > 0.0)
        && hud_state.mode == HudDisplayMode::Minimal;

    if show_minimal_occlusion_alert {
        let warn_color = Color::srgb(1.0, 0.45, 0.12);
        let warn_border = warn_color.with_alpha(0.85);
        let title_str = if shuttle.orbit_warning_timer > 0.0 && !shuttle.orbit_warning_msg.is_empty() {
            format!("ORBIT: {}", shuttle.orbit_warning_msg)
        } else {
            let obs_upper = nav
                .occluded_by_name
                .as_deref()
                .unwrap_or("OBSTACLE")
                .to_uppercase();
            format!("AUTOPILOT BLOCKED BY [{}]", obs_upper)
        };
        for (mut node, _) in root_query.iter_mut() {
            if node.as_ref().display != Display::None {
                node.display = Display::None;
            }
        }
        for (mut node, mut border) in min_root_query.iter_mut() {
            if node.as_ref().display != Display::Flex {
                node.display = Display::Flex;
            }
            border.set_if_neq(BorderColor(warn_border));
        }
        for (mut text, mut color) in min_text_query.iter_mut() {
            set_text_if_changed(&mut text, title_str.clone());
            set_text_color_if_changed(&mut color, warn_color);
        }
        return;
    }

    let visible = is_active_ap && hud_state.mode != HudDisplayMode::Hidden;

    if !visible {
        for (mut node, _) in root_query.iter_mut() {
            if node.as_ref().display != Display::None {
                node.display = Display::None;
            }
        }
        for (mut node, _) in min_root_query.iter_mut() {
            if node.as_ref().display != Display::None {
                node.display = Display::None;
            }
        }
        return;
    }

    let is_hyperdrive = shuttle.autopilot_mode == crate::flight::AutopilotMode::Hyperdrive;
    let is_orbit_insert = shuttle.autopilot_mode == crate::flight::AutopilotMode::OrbitInsert;
    let mode_short = if is_orbit_insert {
        "ORBIT INSERT"
    } else if is_hyperdrive {
        "HYPERDRIVE"
    } else {
        "LORENTZ"
    };
    let disengage_key = if is_orbit_insert {
        "J"
    } else if is_hyperdrive {
        "H"
    } else {
        "L"
    };
    let target_upper = if nav.target_name.is_empty() {
        "TARGET".to_string()
    } else {
        nav.target_name.to_uppercase()
    };

    let accent_color = if is_orbit_insert {
        Color::srgb(0.32, 0.98, 0.65)
    } else {
        match shuttle.autopilot_phase {
            crate::flight::AutopilotPhase::Calculating => Color::srgb(0.25, 0.98, 1.0),
            crate::flight::AutopilotPhase::Flipping
            | crate::flight::AutopilotPhase::Decelerating
            | crate::flight::AutopilotPhase::EmergencyBraking => Color::srgb(1.0, 0.78, 0.25),
            _ if is_hyperdrive => Color::srgb(0.92, 0.48, 1.0),
            _ => Color::srgb(0.28, 0.90, 1.0),
        }
    };
    let border_color = accent_color.with_alpha(0.72);

    if hud_state.mode == HudDisplayMode::Minimal {
        let minimal_phase = match shuttle.autopilot_phase {
            crate::flight::AutopilotPhase::Calculating => "CALCULATING",
            crate::flight::AutopilotPhase::PreBraking => "STABILIZING",
            crate::flight::AutopilotPhase::Aligning => "ALIGNING",
            crate::flight::AutopilotPhase::Accelerating => {
                if is_hyperdrive { "WARP BURN" } else { "ACCELERATING" }
            }
            crate::flight::AutopilotPhase::Cruising => "CRUISE",
            crate::flight::AutopilotPhase::Flipping => "180° FLIP",
            crate::flight::AutopilotPhase::Decelerating => "RETRO-BURN",
            crate::flight::AutopilotPhase::EmergencyBraking => "WARP DROP",
            crate::flight::AutopilotPhase::TerminalApproach => "APPROACH",
            crate::flight::AutopilotPhase::Arrived => "ARRIVED",
            crate::flight::AutopilotPhase::Idle => "ACTIVE",
        };
        let title_str = format!("{} → {}  •  {}", mode_short, target_upper, minimal_phase);

        for (mut node, _) in root_query.iter_mut() {
            if node.as_ref().display != Display::None {
                node.display = Display::None;
            }
        }
        for (mut node, mut border) in min_root_query.iter_mut() {
            if node.as_ref().display != Display::Flex {
                node.display = Display::Flex;
            }
            border.set_if_neq(BorderColor(border_color));
        }
        for (mut text, mut color) in min_text_query.iter_mut() {
            set_text_if_changed(&mut text, title_str.clone());
            set_text_color_if_changed(&mut color, accent_color);
        }
        return;
    }

    // Full HUD Mode: hide the Minimal docked pill and show the informative middle-of-screen banner
    for (mut node, _) in min_root_query.iter_mut() {
        if node.as_ref().display != Display::None {
            node.display = Display::None;
        }
    }

    // Full HUD Mode: informative middle-of-screen guidance & flight-plan telemetry
    let full_phase_label = match shuttle.autopilot_phase {
        crate::flight::AutopilotPhase::Calculating => "PRE-CALCULATING ORBITAL INTERCEPT",
        crate::flight::AutopilotPhase::PreBraking => "PRE-LAUNCH VELOCITY CANCEL",
        crate::flight::AutopilotPhase::Aligning => {
            if is_orbit_insert {
                "ALIGNING TO ORBITAL BURN VECTOR"
            } else {
                "INTERCEPT VECTOR ALIGNMENT"
            }
        }
        crate::flight::AutopilotPhase::Accelerating => {
            if is_orbit_insert {
                "RELATIVISTIC CIRCULARIZATION BURN"
            } else if is_hyperdrive {
                "RELATIVISTIC WARP ACCELERATION"
            } else {
                "BRACHISTOCHRONE ACCELERATION (HALF 1)"
            }
        }
        crate::flight::AutopilotPhase::Cruising => "RELATIVISTIC CRUISE",
        crate::flight::AutopilotPhase::Flipping => "MIDCOURSE 180° TURNOVER FLIP",
        crate::flight::AutopilotPhase::Decelerating => "BRACHISTOCHRONE RETRO-BURN (HALF 2)",
        crate::flight::AutopilotPhase::EmergencyBraking => "WARP DROP BRAKING",
        crate::flight::AutopilotPhase::TerminalApproach => "PRECISION ORBIT INSERTION",
        crate::flight::AutopilotPhase::Arrived => "ORBIT INSERTION COMPLETE",
        crate::flight::AutopilotPhase::Idle => "AUTOPILOT ACTIVE",
    };

    let title_str = format!(
        "{} AUTOPILOT → {}  •  {}",
        mode_short, target_upper, full_phase_label
    );

    let plan = &shuttle.flight_plan;
    let throttled = step_state
        .as_ref()
        .map_or(false, |s| s.throttled_for_autopilot);

    let explanation = if is_orbit_insert {
        match shuttle.autopilot_phase {
            crate::flight::AutopilotPhase::Aligning => {
                "Slewing nose onto the relativistic circular orbital burn vector while RCS holds radial altitude.".to_string()
            }
            _ => {
                "Firing main engines to match exact Paczyński–Wiita relativistic circular velocity for hands-free free-fall orbit.".to_string()
            }
        }
    } else {
        match shuttle.autopilot_phase {
            crate::flight::AutopilotPhase::Calculating => {
                if plan.valid && plan.intercept_drift_m >= 1.0 {
                    let drift_str = crate::navigation::format_nav_distance(plan.intercept_drift_m);
                    let tgt_vel_km_s = plan.predicted_intercept_vel.length() / 1_000.0;
                    format!(
                        "Predicting moving target's future orbit (orbital speed {:.1} km/s, intercept lead +{}). Trajectory is locked independent of slow-mo / fast-forward.",
                        tgt_vel_km_s, drift_str
                    )
                } else {
                    "Solving relativistic acceleration curve and braking trigger ahead of launch. Trajectory is locked independent of slow-mo / fast-forward.".to_string()
                }
            }
            crate::flight::AutopilotPhase::PreBraking => {
                "Canceling local relative drift before aligning onto the predicted orbital intercept vector.".to_string()
            }
            crate::flight::AutopilotPhase::Aligning => {
                if plan.valid && plan.intercept_drift_m >= 1_000.0 {
                    let drift_str = crate::navigation::format_nav_distance(plan.intercept_drift_m);
                    format!(
                        "Aligning nose toward predicted future position (+{} ahead of current orbit) before ignition.",
                        drift_str
                    )
                } else {
                    "Aligning nose onto target intercept vector before main engine ignition.".to_string()
                }
            }
            crate::flight::AutopilotPhase::Accelerating => {
                if is_hyperdrive {
                    "Accelerating into relativistic warp toward the predicted intercept while tracking exact warp-drop distance.".to_string()
                } else {
                    "Burning toward midpoint along the brachistochrone curve — solving the exact 180° turnover point automatically.".to_string()
                }
            }
            crate::flight::AutopilotPhase::Cruising => {
                "Coasting at relativistic cruise velocity and monitoring real-time stopping distance for warp drop.".to_string()
            }
            crate::flight::AutopilotPhase::Flipping => {
                "Executing midcourse 180° flip — swinging main engines forward to cancel relativistic momentum cleanly.".to_string()
            }
            crate::flight::AutopilotPhase::Decelerating => {
                "Firing full relativistic retro-burn to shed velocity along the exact braking profile without overshoot.".to_string()
            }
            crate::flight::AutopilotPhase::EmergencyBraking => {
                "Warp drop active — exponential kinetic damping bleeding speed for zero-overshoot orbital arrival.".to_string()
            }
            crate::flight::AutopilotPhase::TerminalApproach => {
                "Fine-tuning close approach and matching target orbital velocity for safe parking.".to_string()
            }
            crate::flight::AutopilotPhase::Arrived => {
                "Arrived at target orbit and matched local orbital velocity.".to_string()
            }
            crate::flight::AutopilotPhase::Idle => {
                "Relativistic autopilot engaged.".to_string()
            }
        }
    };

    let plan_line = if is_orbit_insert {
        format!(
            "Target v_circ: {:.2} km/s ({:.2}% c) • Remaining Δv: {:.2} km/s • [{}] Disengage",
            shuttle.orbit_target_speed_m_s / 1_000.0,
            (shuttle.orbit_target_speed_m_s / crate::relativity::REAL_C) * 100.0,
            shuttle.orbit_remaining_dv_m_s / 1_000.0,
            disengage_key,
        )
    } else if plan.valid {
        let peak_beta_pct = plan.planned_peak_rapidity.tanh() * 100.0;
        let peak_gamma_str = if plan.planned_peak_gamma >= 10_000.0 {
            format!("{:.2e}×", plan.planned_peak_gamma)
        } else {
            format!("{:.2}×", plan.planned_peak_gamma)
        };
        let lock_badge = if throttled {
            "  •  [PRECISION Δτ LOCK]"
        } else {
            ""
        };
        format!(
            "Plan: Peak γ {} ({:.2}% c) • Accel {} • Ship τ {} | Univ t {}{} • [{}] Disengage",
            peak_gamma_str,
            peak_beta_pct,
            format_autopilot_accel(plan.planned_accel),
            format_autopilot_duration(plan.planned_proper_duration_s),
            format_autopilot_duration(plan.planned_coord_duration_s),
            lock_badge,
            disengage_key,
        )
    } else {
        format!("Press [{}] at any time to disengage autopilot.", disengage_key)
    };

    let detail_str = format!("{}\n{}", explanation, plan_line);

    let target_padding = UiRect::axes(Val::Px(18.0), Val::Px(10.0));
    for (mut node, mut border) in root_query.iter_mut() {
        if node.as_ref().display != Display::Flex
            || node.as_ref().top != Val::Percent(21.0)
            || node.as_ref().padding != target_padding
            || node.as_ref().max_width != Val::Px(680.0)
        {
            node.display = Display::Flex;
            node.top = Val::Percent(21.0);
            node.padding = target_padding;
            node.max_width = Val::Px(680.0);
        }
        border.set_if_neq(BorderColor(border_color));
    }
    for (mut text, mut color) in title_query.iter_mut() {
        set_text_if_changed(&mut text, title_str.clone());
        set_text_color_if_changed(&mut color, accent_color);
    }
    for (mut node, mut text) in detail_query.iter_mut() {
        if node.as_ref().display != Display::Flex {
            node.display = Display::Flex;
        }
        set_text_if_changed(&mut text, detail_str.clone());
    }
}

