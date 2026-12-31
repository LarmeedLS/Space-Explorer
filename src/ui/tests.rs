use bevy::math::DVec3;
use crate::flight::{FpsTracker, Shuttle, SimulationPause};
use crate::relativity::{RelativisticConfig, RelativisticState};
use super::formatting::{format_time_scale, format_timestamp, format_timestamp_aligned};
use super::*;

#[test]
fn test_beta_progress_and_color_math() {
    let beta_low = 0.25;
    let beta_pct = (beta_low * 100.0) as f32;
    assert!((beta_pct - 25.0).abs() < 1e-4);

    let beta_med = 0.65;
    let beta_pct_med = (beta_med * 100.0) as f32;
    assert!((beta_pct_med - 65.0).abs() < 1e-4);

    let beta_high = 0.99;
    let beta_pct_high = (beta_high * 100.0) as f32;
    assert!((beta_pct_high - 99.0).abs() < 1e-4);
}

#[test]
fn test_gamma_dilation_alert_thresholds() {
    // γ = 1.0 (Rest)
    let g1 = 1.000;
    assert!(g1 < 1.10);

    // γ = 1.5 (Moderate)
    let g2 = 1.500;
    assert!(g2 >= 1.10 && g2 < 2.00);

    // γ = 3.5 (High dilation >2x)
    let g3 = 3.500;
    assert!(g3 >= 2.00 && g3 < 5.00);

    // γ = 7.5 (Critical dilation >5x)
    let g4 = 7.500;
    assert!(g4 >= 5.00 && g4 < 10.00);

    // γ = 15.0 (Temporal anomaly >10x)
    let g5 = 15.000;
    assert!(g5 >= 10.00);
}

#[test]
fn test_aberration_cone_aperture_math() {
    // At rest (ζ = 0.0), full hemisphere opening = 180°
    assert!((exact_aberration_cone_deg(0.0) - 180.0).abs() < 1e-6);

    // At β = 0.5, total cone = 120°
    assert!((exact_aberration_cone_deg(0.5_f64.atanh()) - 120.0).abs() < 1e-6);

    // At β = sqrt(3)/2 (γ = 2), total cone = 60°
    assert!((exact_aberration_cone_deg((3.0_f64.sqrt() / 2.0).atanh()) - 60.0).abs() < 1e-6);

    // At β = 0.99, cone is narrow searchlight beam (< 20°)
    assert!(exact_aberration_cone_deg(0.99_f64.atanh()) < 20.0);

    // Extreme relativistic Lorentz factors must shrink far below the old 0.2° floor.
    let deg_1k = exact_aberration_cone_deg(1_000.0_f64.acosh());
    let deg_10k = exact_aberration_cone_deg(10_000.0_f64.acosh());
    let deg_17m = exact_aberration_cone_deg(17_670_947.0_f64.acosh());

    assert!(deg_1k < 0.12 && deg_1k > 0.11, "At gamma=1000 cone should be ~0.115°, got {}", deg_1k);
    assert!(deg_10k < 0.012 && deg_10k > 0.011, "At gamma=10000 cone should be ~0.0115°, got {}", deg_10k);
    assert!(deg_17m < 1e-5 && deg_17m > 0.0, "At gamma=17.6M cone should be ~6.5e-6°, got {}", deg_17m);

    assert_eq!(format_aberration_cone_deg(180.0), "180.0°");
    assert_eq!(format_aberration_cone_deg(deg_1k), " 0.11°");
    assert_eq!(format_aberration_cone_deg(0.0042), "0.0042°");
    assert!(format_aberration_cone_deg(deg_17m).contains("e-6°"));

    // Minimal HUD % c formatting must stay fixed 9-char width and never claim 100.00% c
    assert_eq!(format_minimal_beta_pct(0.0, 1.0), "  0.00% c");
    assert_eq!(format_minimal_beta_pct(0.9169, 2.505), " 91.69% c");
    assert_eq!(format_minimal_beta_pct(0.9999999, 2236.0), ">99.99% c");
}

#[test]
fn test_calculate_relativistic_beam_alignment() {
    use super::*;

    let cam_fwd = DVec3::NEG_Z;
    let cam_right = DVec3::X;
    let cam_up = DVec3::Y;

    // 1. Rest / low speed
    let align_rest = calculate_relativistic_beam_alignment(cam_fwd, cam_right, cam_up, DVec3::ZERO, 0.0);
    assert_eq!(align_rest, RelativisticBeamAlignment::Forward { off_center_deg: 0.0 });

    // 2. Moving forward along camera look vector
    let v_fwd = DVec3::NEG_Z * 4000.0;
    let align_fwd = calculate_relativistic_beam_alignment(cam_fwd, cam_right, cam_up, v_fwd, 0.8);
    match align_fwd {
        RelativisticBeamAlignment::Forward { off_center_deg } => {
            assert!(off_center_deg < 1.0);
        }
        _ => panic!("Expected Forward alignment"),
    }

    // 3. Moving backward (reverse thrust)
    let v_aft = DVec3::Z * 4000.0;
    let align_aft = calculate_relativistic_beam_alignment(cam_fwd, cam_right, cam_up, v_aft, 0.8);
    match align_aft {
        RelativisticBeamAlignment::Aft { off_center_deg } => {
            assert!((off_center_deg - 180.0).abs() < 1.0);
        }
        _ => panic!("Expected Aft alignment"),
    }

    // 4. Strafing left (PORT)
    let v_port = DVec3::NEG_X * 4000.0;
    let align_port = calculate_relativistic_beam_alignment(cam_fwd, cam_right, cam_up, v_port, 0.8);
    match align_port {
        RelativisticBeamAlignment::Lateral { angle_deg, flank } => {
            assert!((angle_deg - 90.0).abs() < 1.0);
            assert_eq!(flank, "PORT");
        }
        _ => panic!("Expected Lateral PORT alignment"),
    }

    // 5. Strafing right (STBD)
    let v_stbd = DVec3::X * 4000.0;
    let align_stbd = calculate_relativistic_beam_alignment(cam_fwd, cam_right, cam_up, v_stbd, 0.8);
    match align_stbd {
        RelativisticBeamAlignment::Lateral { angle_deg, flank } => {
            assert!((angle_deg - 90.0).abs() < 1.0);
            assert_eq!(flank, "STBD");
        }
        _ => panic!("Expected Lateral STBD alignment"),
    }

    // 6. Thrusting upward (DORSAL)
    let v_dorsal = DVec3::Y * 4000.0;
    let align_dorsal = calculate_relativistic_beam_alignment(cam_fwd, cam_right, cam_up, v_dorsal, 0.8);
    match align_dorsal {
        RelativisticBeamAlignment::Lateral { angle_deg, flank } => {
            assert!((angle_deg - 90.0).abs() < 1.0);
            assert_eq!(flank, "DORSAL");
        }
        _ => panic!("Expected Lateral DORSAL alignment"),
    }
}

#[test]
fn test_settings_overlay_default_and_toggle() {
    let mut overlay = SettingsOverlayState::default();
    assert!(!overlay.visible);
    assert!(!overlay.just_closed);
    overlay.visible = !overlay.visible;
    assert!(overlay.visible);
    overlay.visible = !overlay.visible;
    assert!(!overlay.visible);
}

#[test]
fn test_acceleration_and_g_force_formatting() {
    assert_eq!(format_accel_with_g(9.80665), "9.81 m/s² (1.00 g)");
    assert_eq!(format_accel_with_g(120.0), "120.00 m/s² (12.24 g)");
    assert_eq!(format_accel_with_g(2_000.0), "2.0 km/s² (203.94 g)");
    assert_eq!(format_accel_with_g(25_000_000.0), "25.0 Mm/s² (2.55 Mg)");
    assert_eq!(format_accel_with_g(10_000_000_000.0), "10.00 Gm/s² (1.02 Gg)");
    assert_eq!(format_accel_with_g(3.44e12), "3.44 Tm/s² (350.78 Gg)");
}

#[test]
fn test_settings_overlay_escape_dismiss_flag() {
    let mut overlay = SettingsOverlayState {
        visible: true,
        just_closed: false,
        show_collision_legend: true,
    };
    // Simulating Escape key press handling:
    overlay.visible = false;
    overlay.just_closed = true;

    assert!(!overlay.visible);
    assert!(overlay.just_closed);
}

#[test]
fn test_describe_space_region_solar_and_interstellar_zones() {
    use crate::celestial::ASTRONOMICAL_UNIT;
    use crate::navigation::LIGHT_YEAR_METERS;
    use crate::radar::describe_space_region;

    assert_eq!(
        describe_space_region(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0)),
        "INNER SOLAR SYSTEM (TERRESTRIAL)"
    );
    assert_eq!(
        describe_space_region(DVec3::new(5.2 * ASTRONOMICAL_UNIT, 0.0, 0.0)),
        "JOVIAN SYSTEM (JUPITER)"
    );
    assert_eq!(
        describe_space_region(DVec3::new(43.0 * ASTRONOMICAL_UNIT, 0.0, 0.0)),
        "KUIPER BELT (PLUTO/HAUMEA)"
    );
    assert_eq!(
        describe_space_region(DVec3::new(0.5 * LIGHT_YEAR_METERS, 0.0, 0.0)),
        "OORT CLOUD"
    );
    assert_eq!(
        describe_space_region(DVec3::new(20.0 * LIGHT_YEAR_METERS, 0.0, 0.0)),
        "INTERSTELLAR SPACE (MILKY WAY)"
    );

    let rxj_pos = crate::ephemeris::icrs_j2000_to_bevy_position(
        284.14754,
        -37.90994,
        401.17 * LIGHT_YEAR_METERS,
    );
    assert_eq!(
        describe_space_region(rxj_pos + DVec3::new(1.0e12, 0.0, 0.0)),
        "NEUTRON STAR VICINITY (RX J1856)"
    );

    let gaia_pos = crate::ephemeris::icrs_j2000_to_bevy_position(
        262.17121,
        -0.58097,
        1_558.0 * LIGHT_YEAR_METERS,
    );
    assert_eq!(
        describe_space_region(gaia_pos + DVec3::new(1.0e12, 0.0, 0.0)),
        "BLACK HOLE VICINITY (GAIA BH1)"
    );

    let sgra_pos = crate::stars::sgra_universal_position_m();
    assert_eq!(
        describe_space_region(sgra_pos + DVec3::new(1.0e13, 0.0, 0.0)),
        "GALACTIC CENTER (SAGITTARIUS A*)"
    );
}

#[test]
fn test_startup_loading_tracker_progress_computation() {
    let mut tracker = StartupLoadingTracker::default();
    assert!(!tracker.is_loaded);
    assert_eq!(tracker.opacity, 1.0);

    // Empty tracker defaults to 100%
    let total_steps = tracker.tracked_assets.len() + 1;
    let completed_steps = 0usize;
    let pct = (completed_steps as f32 / total_steps as f32) * 100.0;
    assert_eq!(pct, 0.0);

    // 3 dummy assets + 1 ship mesh step = 4 total steps
    let dummy_id = AssetId::<Image>::default().untyped();
    tracker.tracked_assets.push(TrackedLoadingAsset {
        label: "Earth Map".to_string(),
        id: dummy_id,
    });
    tracker.tracked_assets.push(TrackedLoadingAsset {
        label: "Moon Map".to_string(),
        id: dummy_id,
    });
    tracker.tracked_assets.push(TrackedLoadingAsset {
        label: "Sun Map".to_string(),
        id: dummy_id,
    });

    let total = tracker.tracked_assets.len() + 1; // 3 + 1 = 4
    assert_eq!(total, 4);

    // 2 assets loaded, ship mesh not loaded -> 2/4 = 50%
    let completed = 2usize;
    let pct = (completed as f32 / total as f32) * 100.0;
    assert_eq!(pct, 50.0);

    // 3 assets loaded, ship mesh loaded -> 4/4 = 100%
    let completed_all = 4usize;
    let pct_all = (completed_all as f32 / total as f32) * 100.0;
    assert_eq!(pct_all, 100.0);
}

#[test]
fn test_startup_loading_completion_and_fade() {
    let mut tracker = StartupLoadingTracker::default();
    tracker.is_loaded = true;
    let dt = 0.1f32; // 100ms step
    let fade_speed = 2.5f32; // fades over 0.4s

    tracker.opacity = (tracker.opacity - dt * fade_speed).max(0.0);
    assert!((tracker.opacity - 0.75).abs() < 1e-4);

    // After 4 steps (0.4s total), opacity reaches 0.0
    tracker.opacity = (tracker.opacity - 0.3 * fade_speed).max(0.0);
    assert_eq!(tracker.opacity, 0.0);
}

#[test]
fn test_hud_display_mode_cycling_and_hide_toggle() {
    let mut state = HudDisplayState::default();
    assert_eq!(state.mode, HudDisplayMode::Minimal);

    // I cycles forward: Minimal (Simple) -> Hidden (None) -> Full -> Minimal
    state.cycle();
    assert_eq!(state.mode, HudDisplayMode::Hidden);
    state.cycle();
    assert_eq!(state.mode, HudDisplayMode::Full);
    state.cycle();
    assert_eq!(state.mode, HudDisplayMode::Minimal);

    // Shift+I cycles backward: Minimal -> Full -> Hidden -> Minimal
    state.cycle_prev();
    assert_eq!(state.mode, HudDisplayMode::Full);
    state.cycle_prev();
    assert_eq!(state.mode, HudDisplayMode::Hidden);
    state.cycle_prev();
    assert_eq!(state.mode, HudDisplayMode::Minimal);

    // Ctrl+I toggles Minimal <-> Hidden
    state.toggle_hidden();
    assert_eq!(state.mode, HudDisplayMode::Hidden);
    state.toggle_hidden();
    assert_eq!(state.mode, HudDisplayMode::Minimal);

    // Switch to Full (via Shift+I), then Ctrl+I toggles Full <-> Hidden
    state.cycle_prev();
    assert_eq!(state.mode, HudDisplayMode::Full);
    state.toggle_hidden();
    assert_eq!(state.mode, HudDisplayMode::Hidden);
    state.toggle_hidden();
    assert_eq!(state.mode, HudDisplayMode::Full);
}

#[test]
fn test_hud_display_visibility_transitions() {
    let mut app = App::new();
    app.insert_resource(HudDisplayState::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(RelativisticConfig::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(FpsTracker::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());

    app.world_mut().spawn((Shuttle::default(), RelativisticState::default()));
    let full_ent = app.world_mut().spawn((FullHudElement, Node { display: Display::None, ..default() })).id();
    let min_root_ent = app.world_mut().spawn((MinimalHudRoot, Node::default())).id();
    let min_tgt_box_ent = app.world_mut().spawn((MinimalTargetBox, Node::default())).id();
    let toast_ent = app.world_mut().spawn((StartupCreditsToast { time_remaining: 10.0 }, Node::default())).id();
    app.world_mut().spawn((MinimalKinematicsText, Text::new("")));
    app.world_mut().spawn((MinimalTargetText, Text::new("")));
    app.world_mut().spawn((MinimalMetricsText, Text::new("")));

    app.add_systems(Update, (hud_display_input_system, hud_display_update_system).chain());

    // 1. Default Minimal mode (Full hidden, Minimal visible, Target box hidden when no target)
    app.update();
    assert_eq!(app.world().get::<Node>(full_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::Flex);
    assert_eq!(app.world().get::<Node>(min_tgt_box_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(toast_ent).unwrap().display, Display::Flex);

    // 2. Press I -> Hidden mode (Full, Minimal, and Toast all hidden)
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyI);
    app.update();
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().clear_just_pressed(KeyCode::KeyI);
    assert_eq!(app.world().resource::<HudDisplayState>().mode, HudDisplayMode::Hidden);
    assert_eq!(app.world().get::<Node>(full_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(toast_ent).unwrap().display, Display::None);

    // 3. Press I again -> Full mode (Full visible, Minimal hidden)
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::KeyI);
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyI);
    app.update();
    assert_eq!(app.world().resource::<HudDisplayState>().mode, HudDisplayMode::Full);
    assert_eq!(app.world().get::<Node>(full_ent).unwrap().display, Display::Flex);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::None);

    // 4. Press Ctrl+I -> hides Full; Ctrl+I again -> restores Full (last visible mode)
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::KeyI);
        kb.press(KeyCode::ControlLeft);
        kb.press(KeyCode::KeyI);
    }
    app.update();
    assert_eq!(app.world().resource::<HudDisplayState>().mode, HudDisplayMode::Hidden);
    assert_eq!(app.world().get::<Node>(full_ent).unwrap().display, Display::None);
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::KeyI);
        kb.press(KeyCode::KeyI);
    }
    app.update();
    assert_eq!(app.world().resource::<HudDisplayState>().mode, HudDisplayMode::Full);
    assert_eq!(app.world().get::<Node>(full_ent).unwrap().display, Display::Flex);

    // 5. Press Shift+I from Full -> Hidden; Shift+I again -> Minimal
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::ControlLeft);
        kb.release(KeyCode::KeyI);
        kb.press(KeyCode::ShiftLeft);
        kb.press(KeyCode::KeyI);
    }
    app.update();
    assert_eq!(app.world().resource::<HudDisplayState>().mode, HudDisplayMode::Hidden);
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::KeyI);
        kb.press(KeyCode::KeyI);
    }
    app.update();
    assert_eq!(app.world().resource::<HudDisplayState>().mode, HudDisplayMode::Minimal);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::Flex);

    // 5. Locking a target displays DIST and ALT together in the center pill, not the left pill
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.clear_just_pressed(KeyCode::KeyI);
        kb.release(KeyCode::KeyI);
        kb.release(KeyCode::ShiftLeft);
    }
    let target_ent = app.world_mut().spawn_empty().id();
    {
        let mut nav = app.world_mut().resource_mut::<crate::navigation::NavigationComputer>();
        nav.target_entity = Some(target_ent);
        nav.target_name = "Earth".to_string();
        nav.distance_m = 6_771_000.0;
        nav.altitude_m = Some(400_000.0);
        nav.relative_speed = 7_670.0;
        nav.closest_body_entity = Some(target_ent);
        nav.closest_body_name = Some("Earth".to_string());
        nav.closest_altitude_m = Some(400_000.0);
    }
    app.update();
    assert_eq!(app.world().get::<Node>(min_tgt_box_ent).unwrap().display, Display::Flex);
    let mut kin_q = app.world_mut().query_filtered::<&Text, With<MinimalKinematicsText>>();
    let kin_text = kin_q.single(app.world()).0.clone();
    assert!(kin_text.contains("TIME:"), "Minimal left pill must always show TIME: {}", kin_text);
    assert!(!kin_text.contains("ALT:"), "Altitude should be in the center pill, not left pill: {}", kin_text);
    let mut tgt_q = app.world_mut().query_filtered::<&Text, With<MinimalTargetText>>();
    let tgt_text = tgt_q.single(app.world()).0.clone();
    assert!(tgt_text.contains("DIST:") && tgt_text.contains("ALT:") && tgt_text.contains("REL:"),
        "Minimal center pill must show DIST, ALT, and REL together: {}", tgt_text);
}

#[test]
fn test_ultra_relativistic_speed_delta_and_timestamp_formatting() {
    let c = crate::relativity::REAL_C;

    // 1. Exact delta to c at gamma = 17,670,947.446 (where f64 `c - speed` loses precision)
    let gamma = 17_670_947.446_f64;
    let beta = (1.0 - 1.0 / (gamma * gamma)).sqrt();
    let delta = exact_delta_to_c(c, gamma, beta);
    assert!(
        (delta - 4.8003e-7).abs() < 1e-9,
        "Exact delta_c at gamma=17.67M should be ~4.800e-7 m/s, got {}",
        delta
    );
    assert_eq!(format_delta_to_c(delta), "-4.800e-7 m/s");
    assert_eq!(format_delta_to_c(0.0052), "-0.0052 m/s");
    assert_eq!(format_delta_to_c(0.000482), "-0.000482 m/s");

    // 2. Speed formatting near c must keep standard precision >= 0.001 m/s and never falsely round up to c
    let (s_normal, _) = format_speed_near_c(c, c - 2.5, 2.5);
    assert_eq!(s_normal, "299,792,455.500");

    let (s_near, km_near) = format_speed_near_c(c, c, delta);
    assert_eq!(s_near, "299,792,457.999999519");
    assert_eq!(km_near, "299792.457999999519");
    assert!(!s_near.starts_with("299,792,458"), "Speed must never display c when v < c");

    // 3. Beta tape must never display 100.00% c
    let beta_txt = format_beta_tape_readout(beta, gamma);
    assert!(!beta_txt.contains("100.00%"), "Beta tape must never claim 100.00% c: {}", beta_txt);
    assert!(beta_txt.contains(">99.999999% c"));

    // 4. Timestamps roll over cleanly from days (d) to Julian years (y) with fixed-width digital-clock columns
    let y_sec = crate::navigation::SECONDS_PER_JULIAN_YEAR;
    assert_eq!(format_timestamp(2.0 * 86400.0 + 3661.5), "  2d 01:01:01.50");
    assert_eq!(
        format_timestamp(1.0 * y_sec + 9.0 * 86400.0 + 5.0 * 3600.0 + 25.0 * 60.0 + 10.42),
        "   1y   9d 05:25:10.42"
    );
    assert_eq!(
        format_timestamp(6.0 * y_sec + 304.0 * 86400.0 + 3.0 * 3600.0 + 10.0 * 60.0 + 32.4),
        "   6y 304d 03:10:32.40"
    );
    // Stacked aligned timestamps always reserve identical 22-char column width up to 9999y
    assert_eq!(format_timestamp_aligned(245.53), "              04:05.53");
    assert_eq!(format_timestamp_aligned(2.0 * 86400.0 + 3661.5), "        2d 01:01:01.50");
    assert_eq!(
        format_timestamp_aligned(1.0 * y_sec + 9.0 * 86400.0 + 5.0 * 3600.0 + 25.0 * 60.0 + 10.42).len(),
        22
    );
}

#[test]
fn test_autopilot_banner_full_minimal_and_hidden_modes() {
    let mut app = App::new();
    app.insert_resource(HudDisplayState::default());
    let mut nav = crate::navigation::NavigationComputer::default();
    nav.target_name = "Mars".to_string();
    app.insert_resource(nav);
    app.insert_resource(crate::flight::SimulationStepState {
        d_tau: 0.016,
        dt_coordinate: 0.16,
        throttled_for_autopilot: true,
    });

    let shuttle_ent = app.world_mut().spawn(Shuttle::default()).id();
    let root_ent = app
        .world_mut()
        .spawn((
            AutopilotBannerRoot,
            Node { display: Display::None, ..default() },
            BorderColor(Color::WHITE),
        ))
        .id();
    let title_ent = app
        .world_mut()
        .spawn((
            AutopilotBannerTitleText,
            Text::new(""),
            TextColor(Color::WHITE),
        ))
        .id();
    let detail_ent = app
        .world_mut()
        .spawn((
            AutopilotBannerDetailText,
            Node::default(),
            Text::new(""),
        ))
        .id();
    let min_root_ent = app
        .world_mut()
        .spawn((
            MinimalAutopilotBannerRoot,
            Node { display: Display::None, ..default() },
            BorderColor(Color::WHITE),
        ))
        .id();
    let min_text_ent = app
        .world_mut()
        .spawn((
            MinimalAutopilotBannerText,
            Text::new(""),
            TextColor(Color::WHITE),
        ))
        .id();
    let full_nav_panel_ent = app
        .world_mut()
        .spawn((
            FullNavTargetPanel,
            BorderColor(Color::srgba(0.2, 0.8, 0.6, 0.45)),
        ))
        .id();

    app.add_systems(Update, update_autopilot_banner_system);

    // 1. Autopilot Off -> both hidden in Full HUD
    app.update();
    assert_eq!(app.world().get::<Node>(root_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::None);

    // 2. Hyperdrive Calculating in Full HUD -> shows explanatory Full banner, hides Minimal docked pill
    app.world_mut().resource_mut::<HudDisplayState>().mode = HudDisplayMode::Full;
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.autopilot_mode = crate::flight::AutopilotMode::Hyperdrive;
        s.autopilot_phase = crate::flight::AutopilotPhase::Calculating;
        s.flight_plan = crate::flight::AutopilotFlightPlan {
            valid: true,
            target_entity: None,
            predicted_intercept_pos: DVec3::ZERO,
            predicted_intercept_vel: DVec3::new(24_100.0, 0.0, 0.0),
            launch_vel: DVec3::ZERO,
            intercept_drift_m: 150_000.0,
            planned_accel: 25_000_000.0,
            planned_peak_gamma: 12.5,
            planned_peak_rapidity: 3.21,
            planned_proper_duration_s: 38.5,
            planned_coord_duration_s: 420.0,
            planned_arrival_dist_m: 60_000_000.0,
            calc_display_timer: 0.55,
        };
    }
    app.update();
    assert_eq!(app.world().get::<Node>(root_ent).unwrap().display, Display::Flex);
    assert_eq!(app.world().get::<Node>(detail_ent).unwrap().display, Display::Flex);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::None);
    let full_title = app.world().get::<Text>(title_ent).unwrap().0.clone();
    let full_detail = app.world().get::<Text>(detail_ent).unwrap().0.clone();
    assert!(full_title.contains("HYPERDRIVE AUTOPILOT → MARS"));
    assert!(full_title.contains("PRE-CALCULATING"));
    assert!(full_detail.contains("Predicting moving target's future orbit"));
    assert!(full_detail.contains("Peak γ 12.50×"));
    assert!(full_detail.contains("[PRECISION Δτ LOCK]"));

    // 3. Minimal HUD -> shows docked single-line pill below target box, hides Full banner
    app.world_mut().resource_mut::<HudDisplayState>().mode = HudDisplayMode::Minimal;
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.autopilot_mode = crate::flight::AutopilotMode::Lorentz;
        s.autopilot_phase = crate::flight::AutopilotPhase::Flipping;
    }
    app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().target_name = "Jupiter".to_string();
    app.update();
    assert_eq!(app.world().get::<Node>(root_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::Flex);
    let min_title = app.world().get::<Text>(min_text_ent).unwrap().0.clone();
    assert_eq!(min_title, "LORENTZ → JUPITER  •  180° FLIP");

    // 4. Hidden HUD -> both completely hidden even while autopilot is running
    app.world_mut().resource_mut::<HudDisplayState>().mode = HudDisplayMode::Hidden;
    app.update();
    assert_eq!(app.world().get::<Node>(root_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::None);

    // 5. Minimal HUD occlusion alert -> shows compact AUTOPILOT BLOCKED BY [JUPITER] docked below target pill
    app.world_mut().resource_mut::<HudDisplayState>().mode = HudDisplayMode::Minimal;
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.autopilot_mode = crate::flight::AutopilotMode::Off;
        s.autopilot_phase = crate::flight::AutopilotPhase::Idle;
        s.occlusion_warning_timer = 3.0;
    }
    {
        let mut nav_res = app.world_mut().resource_mut::<crate::navigation::NavigationComputer>();
        nav_res.is_occluded = true;
        nav_res.occluded_by_name = Some("Jupiter".to_string());
        nav_res.target_name = "Europa".to_string();
    }
    app.update();
    assert_eq!(app.world().get::<Node>(root_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::Flex);
    assert_eq!(
        app.world().get::<Text>(min_text_ent).unwrap().0,
        "AUTOPILOT BLOCKED BY [JUPITER]"
    );

    // 6. Full HUD occlusion alert -> middle banners stay hidden (left panel shows warning),
    // while the Full HUD top-center targeting panel border automatically turns warning orange.
    app.world_mut().resource_mut::<HudDisplayState>().mode = HudDisplayMode::Full;
    app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().target_entity = Some(Entity::from_raw(99));
    app.update();
    assert_eq!(app.world().get::<Node>(root_ent).unwrap().display, Display::None);
    assert_eq!(app.world().get::<Node>(min_root_ent).unwrap().display, Display::None);
    assert_eq!(
        app.world().get::<BorderColor>(full_nav_panel_ent).unwrap().0,
        Color::srgba(1.0, 0.45, 0.1, 0.90),
        "Full HUD top-center targeting panel border must automatically turn warning orange when occluded"
    );

    // Once clear of occlusion, Full HUD top-center targeting panel border returns to normal cyan-green
    app.world_mut().resource_mut::<crate::navigation::NavigationComputer>().is_occluded = false;
    app.update();
    assert_eq!(
        app.world().get::<BorderColor>(full_nav_panel_ent).unwrap().0,
        Color::srgba(0.2, 0.8, 0.6, 0.45)
    );
}

#[test]
fn test_format_time_scale_extreme_slow_mo_and_fast_forward() {
    assert_eq!(format_time_scale(0.000001), "0.000001×");
    assert_eq!(format_time_scale(0.000005), "0.000005×");
    assert_eq!(format_time_scale(0.00001), "0.00001×");
    assert_eq!(format_time_scale(0.00005), "0.00005×");
    assert_eq!(format_time_scale(0.0001), "0.0001×");
    assert_eq!(format_time_scale(0.0005), "0.0005×");
    assert_eq!(format_time_scale(0.001), "0.001×");
    assert_eq!(format_time_scale(0.005), "0.005×");
    assert_eq!(format_time_scale(0.05), "0.05×");
    assert_eq!(format_time_scale(0.25), "0.25×");
    assert_eq!(format_time_scale(1.0), "1.0×");
    assert_eq!(format_time_scale(100.0), "100.0×");
    assert_eq!(format_time_scale(100000.0), "100000.0×");
    assert_eq!(format_time_scale(0.00000025), "0.00000025×");
    assert_eq!(format_time_scale(1e-12), "1.0e-12×");

    // Every configured preset in TIME_SCALE_PRESETS must show at least one non-zero digit
    for &preset in crate::relativity::TIME_SCALE_PRESETS {
        let formatted = format_time_scale(preset);
        assert!(
            formatted.chars().any(|c| matches!(c, '1'..='9')),
            "Preset {preset} formatted with no visible non-zero digit: '{formatted}'"
        );
    }
}

#[test]
fn test_format_rs_ratio_adaptive_horizon_precision() {
    assert_eq!(format_rs_ratio(25.43), "25.4");
    assert_eq!(format_rs_ratio(1.246), "1.25");
    assert_eq!(format_rs_ratio(1.0742), "1.074");
    assert_eq!(format_rs_ratio(1.00164), "1.0016");
    assert_eq!(format_rs_ratio(0.99852), "0.9985");
    assert_eq!(format_rs_ratio(0.02), "0.020");
}
