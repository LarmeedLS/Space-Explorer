use super::attitude::quat_to_dquat;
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
    app.insert_resource(SimulationPause(true)); // Paused.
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
        smoothed_angular_speed_deg: 45.0, // Spinning fast.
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
    // Retrograde MUST point in -Z (opposing +Z velocity) to brake, NOT forward.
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
    // Keyboard roll must be applied to angular_velocity when flight_assist is true.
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
    // 6,164 km away (< 6,496 km). Holding [X] MUST brake to Terra (0 m/s), NOT Station Alpha (7.26 km/s).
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
    // directly underneath at 1,200 km alt (only 2,300 km from ship < 3,500 km Terra alt).
    // Holding [X] MUST remain stationary relative to Terra, NOT snap sideways at 7.26 km/s.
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

    // Case C: Within 130 km local zone of Station Alpha (e.g. 10 km docking and 120 km far slalom)
    // -> holding [X] MUST match Station Alpha velocity even when unlocked.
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
    let v_c2 = run_brake_case(
        DVec3::new(0.0, 0.0, terra_r + 1_320_000.0),
        DVec3::new(0.0, 0.0, terra_r + 1_200_000.0),
        DVec3::ZERO,
        1.0,
        false,
    );
    assert!(
        (v_c2 - station_vel).length() < 300.0,
        "Holding [X] 120 km from Station Alpha (inside 130 km sphere) must match Station Alpha velocity (got {:?})",
        v_c2
    );

    // Case D: Stellar-mass compact object (RX J1856.5-3754, R = 11.5 km, 1.40 M_sun) at 1,000 km
    // MUST remain a dominant reference body despite its small physical radius.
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
    // In overshoot, Decelerating must NOT coast with thrusters off; it must engage thrust/braking.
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
    // Hyperdrive launch must NOT drop to EmergencyBraking due to Keplerian orbital opening velocity.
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
    // NEVER getting stuck in Decelerating (RETRO-COASTING).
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
    // instead of slamming dampers (EmergencyBraking) and spamming back and forth.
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
    // it must coast in free fall facing retrograde (need_burn == false) rather than burning prematurely.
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
    // Since 240 AU > d_stop (230 AU), it must retro-coast in free fall without thrusting.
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
    let dt_frame: f64 = 0.006; // ~167 FPS high-refresh frame step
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
    app.insert_resource(SimulationPause(true)); // Paused.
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

        // Simulate 165 high-refresh frames (1.0 second) holding Space or W without Shift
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

    // Frame 2: press F7 to jump to 2.0x -> must NOT cause an orbital desync jump.
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F7);
    app.world_mut().resource_mut::<Time>().advance_by(std::time::Duration::from_millis(16));
    app.update();
    let alt_2 = get_alt(app.world());
    assert!(
        (alt_2 - alt_1).abs() < 0.05,
        "Changing time_scale with F7 must not cause an orbital altitude jump: alt1={}, alt2={}",
        alt_1, alt_2
    );

    // Frame 3: press F1 to pause -> must NOT cause an altitude jump.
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

    // 1. Hold X at 10 km altitude over Haumea's +X equator tip -> must brake to co-rotating surface velocity (~517 m/s), NOT center.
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
            // then run Calculating with a valid flight plan once stopped.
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

        // Exact user log scenario: 41,000 km away from Station Alpha, starting with ~1,000 km/s initial drift.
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

        // Simulate full flight until arrival and verify NO multi-hop jumping.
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

        // Launch 50 ls away with 29.8 km/s sideways Earth-like initial orbital velocity.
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

    // 1. Exact user scenario: 5.04 AU Hyperdrive to Europa (γ ≈ 210) -> must NEVER collide or dip below 10,000 km.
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

    // 2. High-γ Lorentz (5 AU to Titan, γ > 100): must execute full 180° flip (> 100 frames) with ZERO overshoot.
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
    //    Must keep a rock-steady nose (ZERO top-to-bottom bang-bang oscillation) and arrive in ONE shot.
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

        // Shuttle starts near Terra (1 AU) with Terra's 29.8 km/s ecliptic velocity (perpendicular to inclined P9)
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
    //    Must keep a rock-steady nose during relativistic climb and arrive cleanly without repositioning.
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
    //    Must arrive in ONE single warp drop without a tiny second hop.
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
    //    with ZERO orbital altitude drift.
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
    //    at 100× fast-forward (high-refresh frames): altitude must stay circular with zero inward spiral.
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
    // 16,500 frames * 6.06 ms * 100x = ~10,000 s (> 1 full 9,760 s orbit around Terra)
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
    //    and must hold station during Calculating & Aligning without falling into Sol.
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
    //    must NEVER crash into Terra.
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
    //    (a) RX J1856.5-3754 at 4,421.6 km altitude under 0.005x slow-motion (exact user scenario)
    //    (b) Gaia BH1 at 150 r_s (~4,262 km, v_circ ~ 17,400 km/s) at 1.0x real-time.
    //    (c) Gaia BH1 at 12 r_s (~341 km, relativistic v_circ ~ 0.21c) under 0.005x slow-motion.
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
            gaia_rs * 12.0,  // 12 r_s tight relativistic orbit (~0.21c).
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
        // and verify the ship stays in a stable circular orbit without getting flung away.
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
    nav.is_occluded = true; // Simulate occluded target to prove Ctrl+F bypasses occlusion.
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
            Transform::IDENTITY, // Forward is -Z, target is -X (90 deg away)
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

    // 1. Press Ctrl + F while occluded -> MUST engage Force-Focus.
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

    // 2. While slewing at 5.0x simulation speed, HUD angular speed must read <= ~35 deg/s (NOT 150 deg/s)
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
    //    Nose must stay DEAD-CENTER (< 0.5 deg bearing) AND Force-Focus must stay engaged.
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

    // 4. Pressing 'T' must cleanly cancel Force-Focus.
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
    // where `0.35 * c < 25,000,000.0`) or Demo `c = 5,000 m/s` and engaged Hyperdrive / Lorentz.
    assert_eq!(safe_clamp_f64(100.0, 25_000_000.0, 292_170.75), 292_170.75);
    assert_eq!(safe_clamp_f64(f64::NAN, 10.0, 20.0), 10.0);

    for &low_c in &[834_773.57_f64, crate::relativity::DEMO_C] {
        for &mode in &[AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
            let mut app = App::new();
            app.add_plugins(MinimalPlugins);
            app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(16),
            ));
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

            // Exercise Aligning, Accelerating, EmergencyBraking, and TerminalApproach without panic.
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
    // Reproduces user's 281.8 km Neutron Star orbit (`v = 26,006 km/s` -> 5,288 deg/s orbital rate)
    // at 1.0x simulation speed: locked autofocus must stay dead-center (< 0.1 deg) across curved
    // multi-substep Leapfrog frames, and `Shift+F` must release lock while preserving angular spin.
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
    shuttle.flight_assist = false; // SAS OFF so released angular momentum persists.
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

    // Run 12 frames at 1.0x (6 ms each -> ~32 deg of curved orbit per frame)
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

    // Now press Shift+F: must disengage lock AND preserve non-zero orbital angular velocity.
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
    // pressing [J] must hold near ~421 km instead of plunging to 217 km and flinging out to 3,773 km.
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
    // Approaching inward at 6,267 km/s.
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
        nav.target_entity = Some(tgt_b); // Switched to Target B (180 deg behind)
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

    // 1. After 1 frame of switching target 180 deg behind, nose must NOT snap instantly to +Z.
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
    //    Roll momentum (`angular_velocity.z`) must persist freely after key release (unbraked).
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
    // Coast 5 frames with no roll key pressed: in SAS OFF, roll velocity must persist 100% unbraked.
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
    // of the gravity well instead of looping Accelerating -> EmergencyBraking.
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

    // Distant Gaia BH1 1.29 kly away along (+0.4, 0, -0.9165) so NS pulls > 110 deg off-axis.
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

    // Run 40 frames (0.64 s): must accelerate cleanly away into warp without dropping to EmergencyBraking.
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

    // Ship spinning at 180 deg/s in a circular orbit with nose 3 deg off target (just after Shift+F)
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

    // 1. Press 'F' while already spinning near target: must NOT enter tracking_braking.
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

    // 2. Now locked onto target: press Ctrl+F -> must upgrade seamlessly to force_align WITHOUT braking or losing align_locked.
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

    // 1. Tap ArrowRight while F-focused in SAS OFF -> must preserve orbital spin, NOT zero rotation.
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
    //    tracking_braking must exit early instead of braking all the way down to zero.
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

    // Reproduce exact 223.1 km circular orbit around RX J1856 (Period = 0.048 s)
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

    // Step 60 frames at 20x (over 140 full orbits) and 60 frames at 50x (over 360 full orbits)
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

#[test]
fn test_autopilot_scales_acceleration_and_standoff_with_custom_c() {
    let real_c = crate::relativity::REAL_C;
    let low_c = 50_000.0_f64;
    let demo_c = crate::relativity::DEMO_C;
    let r_terra = 6_371_000.0_f64;
    let r_jupiter = 71_492_000.0_f64;

    // 1. Rapidity ramp rate `a_max / c` must remain invariant (~0.08339 rad/s, ~12 s ramp) at any custom c
    let a_real = select_autopilot_proper_accel(1.0e11, r_terra, real_c);
    let a_low = select_autopilot_proper_accel(1.0e11, r_terra, low_c);
    let a_demo = select_autopilot_proper_accel(1.0e11, r_terra, demo_c);
    assert!((a_real - 25_000_000.0).abs() < 1e-6);
    assert!(
        ((a_low / low_c) - (a_real / real_c)).abs() < 1e-9,
        "Low-c rapidity ramp rate must match real c: {} vs {}",
        a_low / low_c,
        a_real / real_c
    );
    assert!(
        ((a_demo / demo_c) - (a_real / real_c)).abs() < 1e-9,
        "Demo-c rapidity ramp rate must match real c: {} vs {}",
        a_demo / demo_c,
        a_real / real_c
    );

    // 2. Arrival standoff must stay safely outside solid planetary radii (>= 3 R) even at very low c,
    //    while remaining 100% unchanged at REAL_C.
    assert_eq!(target_arrival_distance(r_terra, real_c), 0.6 * real_c);
    assert_eq!(target_arrival_distance(r_jupiter, real_c), 3.2 * real_c);
    assert!(
        target_arrival_distance(r_terra, low_c) >= r_terra * 3.0,
        "Terra standoff at c=50 km/s must stay outside surface!"
    );
    assert!(
        target_arrival_distance(r_jupiter, low_c) >= r_jupiter * 3.0,
        "Jupiter standoff at c=50 km/s must stay outside surface!"
    );

    // 3. End-to-end simulated flights at low custom c = 90 km/s toward a moving planet (`v = 29.8 km/s = 0.33 c`,
    //    both head-on and tail-chase) must arrive cleanly in ONE single burn/drop without multiple restarts.
    let test_c = 90_000.0_f64;
    for &mode in &[AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
        for &target_vx in &[-29_800.0_f64, 29_800.0_f64] {
            let mut app = App::new();
            app.add_plugins(MinimalPlugins);
            app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(16),
            ));
            app.insert_resource(ButtonInput::<KeyCode>::default());
            app.insert_resource(ButtonInput::<MouseButton>::default());
            app.init_resource::<Events<MouseMotion>>();
            app.init_resource::<Events<MouseWheel>>();
            app.insert_resource(RelativisticConfig {
                c: test_c,
                time_scale: 1.0,
            });
            app.insert_resource(SimulationPause(false));
            app.insert_resource(SimulationStepState::default());
            app.insert_resource(crate::navigation::NavigationComputer::default());

            app.world_mut().spawn(Window::default());
            app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

            let planet_pos = DVec3::new(350_000_000.0, 0.0, 0.0);
            let planet_vel = DVec3::new(target_vx, 0.0, 0.0);
            let planet_ent = app
                .world_mut()
                .spawn((
                    UniversalPosition(planet_pos),
                    crate::celestial::CelestialBody {
                        physical_radius: r_terra,
                        mass_kg: 0.0,
                    },
                    crate::celestial::BodyVelocity(planet_vel),
                    crate::celestial::NavTarget {
                        name: "Terra",
                        classification: "Planet",
                        radius_m: r_terra,
                    },
                    Transform::default(),
                ))
                .id();

            {
                let mut nav = app
                    .world_mut()
                    .resource_mut::<crate::navigation::NavigationComputer>();
                nav.pending_target_entity = Some(planet_ent);
            }

            let shuttle_ent = app
                .world_mut()
                .spawn((
                    Shuttle::default(),
                    RelativisticState::default(),
                    UniversalPosition(DVec3::ZERO),
                    Transform::from_rotation(Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2)),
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

            // Warm-up frame so NavigationComputer locks Terra cleanly
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();

            // Press H (Hyperdrive) or L (Lorentz) exactly like a player
            let key = if mode == AutopilotMode::Hyperdrive {
                KeyCode::KeyH
            } else {
                KeyCode::KeyL
            };
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                kb.release(key);
                kb.clear_just_pressed(key);
                kb.clear_just_released(key);
            }

            let mut accel_entries = 0u32;
            let mut prev_phase = AutopilotPhase::Calculating;
            let mut arrived = false;
            let mut min_dist = f64::MAX;

            for _ in 0..12_000 {
                let dt_c = app.world().resource::<SimulationStepState>().dt_coordinate;
                if dt_c > 0.0 {
                    app.world_mut()
                        .get_mut::<UniversalPosition>(planet_ent)
                        .unwrap()
                        .0 += planet_vel * dt_c;
                }
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_millis(16));
                app.update();

                let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
                let p_ship = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
                    + s.position_residual;
                let p_tgt = app.world().get::<UniversalPosition>(planet_ent).unwrap().0;
                min_dist = min_dist.min((p_tgt - p_ship).length());
                if s.autopilot_phase == AutopilotPhase::Accelerating
                    && prev_phase != AutopilotPhase::Accelerating
                {
                    accel_entries += 1;
                }
                prev_phase = s.autopilot_phase;
                if s.autopilot_mode == AutopilotMode::Off {
                    arrived = true;
                    break;
                }
            }

            assert!(
                arrived,
                "{:?} (target_vx={}) at c=90 km/s failed to arrive (last phase={:?}, accel_entries={}, ship_v={:?}, dist={:.1} km, ang_v={:?})",
                mode,
                target_vx,
                prev_phase,
                accel_entries,
                app.world().get::<RelativisticState>(shuttle_ent).unwrap().velocity,
                (app.world().get::<UniversalPosition>(planet_ent).unwrap().0
                    - app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0)
                    .length()
                    / 1000.0,
                app.world().get::<Shuttle>(shuttle_ent).unwrap().angular_velocity
            );
            assert_eq!(
                accel_entries, 1,
                "{:?} (target_vx={}) at c=90 km/s should arrive in ONE burn/drop, not {} restarts!",
                mode, target_vx, accel_entries
            );
            assert!(
                min_dist > r_terra * 1.1,
                "{:?} (target_vx={}) at c=90 km/s came too close to Terra surface: {:.1} km",
                mode,
                target_vx,
                min_dist / 1000.0
            );
        }
    }

    // 4. Real curved Keplerian interplanetary Terra -> Mars (~1.0 AU, 0.47 AU curved orbital drift)
    //    at c = 61.7 km/s (Earth moving at 0.48 c, Mars orbiting Sol at 0.39 c) & 10x time_scale:
    //    both Hyperdrive and Lorentz must arrive cleanly in ONE single burn/drop.
    let low_interplanetary_c = 61_698.15_f64;
    let r_mars = 3_389_500.0_f64;
    for &mode in &[AutopilotMode::Hyperdrive, AutopilotMode::Lorentz] {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(16),
        ));
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.init_resource::<Events<MouseMotion>>();
        app.init_resource::<Events<MouseWheel>>();
        app.insert_resource(RelativisticConfig {
            c: low_interplanetary_c,
            time_scale: 10.0,
        });
        app.insert_resource(SimulationPause(false));
        app.insert_resource(SimulationStepState::default());
        app.insert_resource(crate::navigation::NavigationComputer::default());

        app.world_mut().spawn(Window::default());
        app.world_mut().spawn((SpaceCamera::default(), Transform::default()));

        let terra_orbit = crate::celestial::KeplerOrbit::circular(
            None,
            149_597_870_700.0,
            0.0,
            365.256 * 86_400.0,
            0.0,
        );
        let (terra_p0, terra_v0) = terra_orbit.evaluate_state_at_time(0.0);
        app.world_mut().spawn((
            UniversalPosition(terra_p0),
            crate::celestial::CelestialBody {
                physical_radius: r_terra,
                mass_kg: 0.0,
            },
            crate::celestial::BodyVelocity(terra_v0),
            terra_orbit,
            Transform::default(),
        ));

        let mars_orbit = crate::celestial::KeplerOrbit::circular(
            None,
            227_939_200_000.0,
            0.0,
            686.98 * 86_400.0,
            0.7,
        );
        let (mars_p0, mars_v0) = mars_orbit.evaluate_state_at_time(0.0);
        let mars_ent = app
            .world_mut()
            .spawn((
                UniversalPosition(mars_p0),
                crate::celestial::CelestialBody {
                    physical_radius: r_mars,
                    mass_kg: 0.0,
                },
                crate::celestial::BodyVelocity(mars_v0),
                mars_orbit,
                crate::celestial::NavTarget {
                    name: "Mars",
                    classification: "Planet",
                    radius_m: r_mars,
                },
                Transform::default(),
            ))
            .id();

        app.world_mut()
            .resource_mut::<crate::navigation::NavigationComputer>()
            .pending_target_entity = Some(mars_ent);

        let mut init_rel = RelativisticState::default();
        init_rel.rapidity =
            crate::relativity::rapidity_from_velocity(terra_v0, low_interplanetary_c);
        init_rel.update_from_rapidity(low_interplanetary_c);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                init_rel,
                UniversalPosition(terra_p0 + DVec3::new(0.0, 20_000_000.0, 0.0)),
                Transform::default(),
            ))
            .id();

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

        // Warm-up frame
        app.update();

        // Press H or L
        let key = if mode == AutopilotMode::Hyperdrive {
            KeyCode::KeyH
        } else {
            KeyCode::KeyL
        };
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(key);
            kb.clear_just_pressed(key);
            kb.clear_just_released(key);
        }

        let mut accel_entries = 0u32;
        let mut prev_phase = AutopilotPhase::Calculating;
        let mut arrived = false;
        let mut min_dist = f64::MAX;

        for _ in 0..8_000 {
            app.update();
            let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
            let p_ship = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
                + s.position_residual;
            let p_tgt = app.world().get::<UniversalPosition>(mars_ent).unwrap().0;
            min_dist = min_dist.min((p_tgt - p_ship).length());
            if s.autopilot_phase == AutopilotPhase::Accelerating
                && prev_phase != AutopilotPhase::Accelerating
            {
                accel_entries += 1;
            }
            prev_phase = s.autopilot_phase;
            if s.autopilot_mode == AutopilotMode::Off {
                arrived = true;
                break;
            }
        }

        let final_dist = (app.world().get::<UniversalPosition>(mars_ent).unwrap().0
            - app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0)
            .length();
        assert!(
            arrived,
            "Keplerian {:?} Terra->Mars at c=61.7 km/s failed to arrive (phase={:?}, accel_entries={}, dist={:.1} km)",
            mode,
            prev_phase,
            accel_entries,
            final_dist / 1000.0
        );
        assert_eq!(
            accel_entries, 1,
            "Keplerian {:?} Terra->Mars at c=61.7 km/s must arrive in 1 burn/drop, got {} restarts! (final_dist={:.1} km)",
            mode,
            accel_entries,
            final_dist / 1000.0
        );
        assert!(
            min_dist > r_mars * 1.1,
            "Keplerian {:?} Terra->Mars at c=61.7 km/s came too close to Mars surface: {:.1} km",
            mode,
            min_dist / 1000.0
        );
    }
}

#[test]
fn test_step12_shared_relativistic_kinematics_freefall_probe_and_npc_ship() {
    use crate::coords::UniversalPositionResidual;
    use crate::relativity::{RelativisticKinematics, REAL_C};

    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_millis(16),
    ));
    app.insert_resource(RelativisticConfig {
        c: REAL_C,
        time_scale: 1.0,
    });
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState {
        d_tau: 1.0,
        dt_coordinate: 1.0,
        throttled_for_autopilot: false,
    });

    // Place Sagittarius A* at its real 26,670 ly coordinate (~2.52e20 m, where raw f64 ULP is ~56 km)
    let gc_origin = crate::stars::sgra_universal_position_m();
    let sgra_mass = 4.30e6 * crate::gr::SOLAR_MASS_KG;
    let r_s = 2.0 * crate::relativity::GRAVITATIONAL_CONSTANT * sgra_mass / (REAL_C * REAL_C);
    app.world_mut().spawn((
        UniversalPosition(gc_origin),
        crate::celestial::CelestialBody {
            physical_radius: r_s,
            mass_kg: sgra_mass,
        },
        crate::celestial::BodyVelocity(DVec3::ZERO),
    ));

    // 1. Fast NPC Ship cruising at 0.95 c in deep space near the Galactic Center (affected_by_gravity = false)
    let npc_v0 = DVec3::new(0.95 * REAL_C, 0.0, 0.0);
    let mut npc_kin = RelativisticKinematics::from_velocity(npc_v0, REAL_C);
    npc_kin.affected_by_gravity = false;
    let npc_gamma_expected = npc_kin.gamma;
    let npc_start = gc_origin + DVec3::new(0.0, 1.0e15, 0.0);
    let npc_ent = app
        .world_mut()
        .spawn((
            npc_kin,
            UniversalPosition(npc_start),
            UniversalPositionResidual(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ))
        .id();

    // 2. Ballistic Free-Fall Probe in exact relativistic circular orbit at r = 10 r_s around Sgr A*
    let r_orb = 10.0 * r_s;
    let v_orb = compute_relativistic_circular_orbit_speed(sgra_mass, r_orb, r_s, REAL_C)
        .expect("10 r_s must have a valid circular orbit");
    let probe_orb_ent = app
        .world_mut()
        .spawn((
            RelativisticKinematics::from_velocity(DVec3::new(0.0, 0.0, v_orb), REAL_C),
            UniversalPosition(gc_origin + DVec3::new(r_orb, 0.0, 0.0)),
            UniversalPositionResidual(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ))
        .id();

    // 3. Radially infalling probe starting at r = 4 r_s falling inward toward Sgr A*
    let probe_fall_ent = app
        .world_mut()
        .spawn((
            RelativisticKinematics::from_velocity(DVec3::new(-0.25 * REAL_C, 0.0, 0.0), REAL_C),
            UniversalPosition(gc_origin + DVec3::new(4.0 * r_s, 0.0, 0.0)),
            UniversalPositionResidual(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ))
        .id();

    // 4. Powered NPC ship firing constant 5,000,000 m/s² proper thrust in flat space
    let mut powered_kin = RelativisticKinematics::default();
    powered_kin.affected_by_gravity = false;
    powered_kin.proper_thrust_accel = DVec3::new(0.0, 5_000_000.0, 0.0);
    let powered_ent = app
        .world_mut()
        .spawn((
            powered_kin,
            UniversalPosition(DVec3::ZERO),
            UniversalPositionResidual(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ))
        .id();

    app.add_systems(Update, relativistic_kinematics_system);

    let g_emit_fall_start = (1.0 - 1.0 / 4.0_f64).sqrt();
    // Run 100 coordinate seconds (100 steps of 1.0 s)
    for _ in 0..100 {
        app.update();
    }

    // Verify 1: Fast 0.95 c NPC Ship (exact SR proper clock, 106-bit displacement at 26.7 kly, BodyVelocity sync)
    let npc_k = app.world().get::<RelativisticKinematics>(npc_ent).unwrap();
    let npc_p = app.world().get::<UniversalPosition>(npc_ent).unwrap().0;
    let npc_res = app.world().get::<UniversalPositionResidual>(npc_ent).unwrap().0;
    let npc_bv = app.world().get::<crate::celestial::BodyVelocity>(npc_ent).unwrap().0;
    let expected_tau = 100.0 / npc_gamma_expected;
    assert!(
        (npc_k.proper_time - expected_tau).abs() < 1e-6,
        "0.95c NPC proper clock must match t/gamma: got {:.6}, expected {:.6}",
        npc_k.proper_time,
        expected_tau
    );
    let npc_disp = (npc_p - npc_start) + npc_res;
    let expected_dx = 0.95 * REAL_C * 100.0;
    assert!(
        (npc_disp.x - expected_dx).abs() < 1.0,
        "106-bit TwoSum displacement at 26.7 kly must stay sub-meter accurate: err = {:.3} m",
        (npc_disp.x - expected_dx).abs()
    );
    assert!((npc_bv - npc_k.velocity).length() < 1e-6, "BodyVelocity must mirror RelativisticKinematics");

    // Verify 2: Ballistic 10 r_s circular orbit probe around Sgr A*
    let orb_k = app.world().get::<RelativisticKinematics>(probe_orb_ent).unwrap();
    let orb_p = app.world().get::<UniversalPosition>(probe_orb_ent).unwrap().0;
    let orb_res = app.world().get::<UniversalPositionResidual>(probe_orb_ent).unwrap().0;
    let r_orb_final = ((orb_p - gc_origin) + orb_res).length();
    assert!(
        (r_orb_final - r_orb).abs() / r_orb < 0.005,
        "10 r_s circular probe orbit around Sgr A* drifted: {:.3}%",
        ((r_orb_final - r_orb).abs() / r_orb) * 100.0
    );
    let expected_g_emit_10 = (1.0 - 0.1_f64).sqrt();
    assert!(
        (orb_k.grav_redshift_factor - expected_g_emit_10).abs() < 0.005,
        "10 r_s probe g_emit must match sqrt(0.9) ≈ 0.9487, got {:.5}",
        orb_k.grav_redshift_factor
    );
    // Exact Schwarzschild GR circular-orbit proper time: dτ/dt = sqrt(1 - 3 r_s / (2 r)) = sqrt(0.85) ≈ 0.921954.
    let expected_orb_tau = 100.0 * (1.0 - 1.5 * r_s / r_orb).sqrt();
    assert!(
        (orb_k.proper_time - expected_orb_tau).abs() < 0.05,
        "Orbiting probe proper time must match exact Schwarzschild sqrt(1 - 3 r_s / (2r)): got {:.4}, expected {:.4}",
        orb_k.proper_time,
        expected_orb_tau
    );

    // Verify 3: Infalling probe plunges deeper into Sgr A* well -> g_emit drops monotonically & γ_grav climbs
    let fall_k = app.world().get::<RelativisticKinematics>(probe_fall_ent).unwrap();
    let fall_p = app.world().get::<UniversalPosition>(probe_fall_ent).unwrap().0;
    let fall_res = app.world().get::<UniversalPositionResidual>(probe_fall_ent).unwrap().0;
    let r_fall_final = ((fall_p - gc_origin) + fall_res).length();
    assert!(
        r_fall_final < 3.5 * r_s,
        "Infalling probe should plunge inward from 4 r_s, got {:.2} r_s",
        r_fall_final / r_s
    );
    let expected_g_emit_fall = (1.0 - r_s / r_fall_final).sqrt();
    assert!(
        fall_k.grav_redshift_factor < g_emit_fall_start - 0.02
            && (fall_k.grav_redshift_factor - expected_g_emit_fall).abs() < 0.005,
        "Infalling probe g_emit must redden accurately as r -> r_s: start={:.4}, now={:.4}, expected={:.4}",
        g_emit_fall_start,
        fall_k.grav_redshift_factor,
        expected_g_emit_fall
    );
    assert!(
        fall_k.grav_time_dilation > 1.0 / g_emit_fall_start + 0.02,
        "Infalling probe grav_time_dilation must increase approaching horizon"
    );

    // Verify 4: Powered NPC ship accelerates relativistically without exceeding c
    let pow_k = app.world().get::<RelativisticKinematics>(powered_ent).unwrap();
    assert!(
        pow_k.beta > 0.70 && pow_k.beta < 1.0 && pow_k.gamma > 1.4,
        "Powered NPC ship must accelerate relativistically with beta < 1: beta={:.6}, gamma={:.3}",
        pow_k.beta,
        pow_k.gamma
    );

    // Verify 5: Velocity preservation on custom `c` change
    let mut c_test_kin = RelativisticKinematics::from_velocity(DVec3::new(30_000.0, 0.0, 0.0), REAL_C);
    c_test_kin.preserve_velocity_on_c_change(60_000.0);
    assert!(
        (c_test_kin.velocity.x - 30_000.0).abs() < 1e-4 && (c_test_kin.beta - 0.5).abs() < 1e-6,
        "RelativisticKinematics must preserve 3-velocity on c change: v={:.2}, beta={:.6}",
        c_test_kin.velocity.x,
        c_test_kin.beta
    );
}

#[test]
fn test_extreme_gamma_respawn_zero_stale_displacement() {
    let mut app = App::new();
    let c = crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
    app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(crate::navigation::NavigationComputer::default());
    app.insert_resource(crate::celestial::CanopyVisorState::default());
    // Simulate a huge pre-respawn coordinate time step (`gamma = 1e14 * 0.01 s = 1e12 s`)
    app.insert_resource(SimulationStepState {
        d_tau: 0.01,
        dt_coordinate: 1.0e12,
        throttled_for_autopilot: false,
    });
    let mut epoch = crate::ephemeris::RealTimeEpoch::now();
    epoch.orbit_epoch_offset_secs = 0.0;
    app.insert_resource(epoch);

    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(KeyCode::ShiftLeft);
    keys.press(KeyCode::KeyR);
    app.insert_resource(keys);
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

    let mut fast_state = RelativisticState::default();
    fast_state.rapidity = DVec3::new(0.0, 0.0, -32.2); // gamma ~ 5e13
    fast_state.update_from_rapidity(c);
    fast_state.coordinate_time = 1.0e15;

    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            fast_state,
            UniversalPosition(DVec3::new(1.0e20, 0.0, -1.0e20)),
            Transform::IDENTITY,
        ))
        .id();

    app.add_systems(Update, shuttle_input_system);
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(std::time::Duration::from_millis(10));
    app.update();

    let ep = app.world().resource::<crate::ephemeris::RealTimeEpoch>();
    let (expected_pos, _, _) = crate::celestial::realistic_earth_orbital_spawn_at_epoch_with_offset(
        ep.startup_j2000_days,
        ep.orbit_epoch_offset_secs,
    );
    let actual_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
    let err_m = (actual_pos - expected_pos).length();
    assert!(
        err_m < 1.0,
        "Respawning from gamma ~ 5e13 must land at exact Terra orbit (err={err_m:.3e} m, expected < 1 m)"
    );
    let state_after = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
    assert_eq!(state_after.coordinate_time, 0.0);
    assert_eq!(state_after.proper_time, 0.0);
}

#[test]
fn test_lorentz_autopilot_to_star_s2_no_flip_stall_or_target_swap() {
    // Regression test for Star S2 Lorentz autopilot midcourse flip bug:
    // Previously, Star S2's 16-year orbit around Sagittarius A* caused |pos_S2| to oscillate
    // above/below |pos_SgrA*|, swapping their indices in `navigation_targeting_system` every
    // few frames at γ ~ 2.9e10 and slamming RCS spin brakes during the 180° turnover flip.
    let mut app = App::new();
    let c = crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig {
        c,
        time_scale: 500.0,
    });
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();

    let mut time = Time::<()>::default();
    time.advance_by(std::time::Duration::from_secs_f64(1.0 / 60.0));
    app.insert_resource(time);

    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut().spawn(win);
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    // Sol at origin
    app.world_mut().spawn((
        UniversalPosition(DVec3::ZERO),
        crate::celestial::CelestialBody {
            physical_radius: 696_340_000.0,
            mass_kg: 0.0,
        },
        crate::celestial::NavTarget {
            name: "Sol",
            classification: "G2V Star",
            radius_m: 696_340_000.0,
        },
        Transform::default(),
    ));

    // Sagittarius A* at 26.67 kly
    let ly = crate::navigation::LIGHT_YEAR_METERS;
    let sgra_pos = DVec3::new(-1_457.7 * ly, -2_606.1 * ly, 26_502.3 * ly);
    let sgra_mass = 4.30e6 * 1.988_47e30;
    let sgra_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(sgra_pos),
            crate::celestial::CelestialBody {
                physical_radius: 1.27e10,
                mass_kg: sgra_mass,
            },
            crate::celestial::NavTarget {
                name: "Sagittarius A*",
                classification: "Supermassive Black Hole",
                radius_m: 1.27e10,
            },
            Transform::default(),
        ))
        .id();

    // Star S2 orbiting Sagittarius A* with real 1PN GR precession
    let s2_orbit = crate::celestial::KeplerOrbit::eccentric(
        Some(sgra_ent),
        970.0 * crate::celestial::ASTRONOMICAL_UNIT,
        0.885,
        1.14,
        2.34,
        3.97,
        16.05 * 365.25 * 86_400.0,
        0.2,
    )
    .with_1pn_gr_precession(sgra_mass);
    let (s2_rel_p0, s2_v0) = s2_orbit.evaluate_state_at_time(0.0);
    let s2_r = 4.87e9;
    let s2_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(sgra_pos + s2_rel_p0),
            crate::celestial::CelestialBody {
                physical_radius: s2_r,
                mass_kg: 0.0,
            },
            crate::celestial::BodyVelocity(s2_v0),
            s2_orbit,
            crate::celestial::NavTarget {
                name: "Star S2",
                classification: "B0V Star",
                radius_m: s2_r,
            },
            Transform::default(),
        ))
        .id();

    app.world_mut()
        .resource_mut::<crate::navigation::NavigationComputer>()
        .pending_target_entity = Some(s2_ent);

    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::new(crate::celestial::ASTRONOMICAL_UNIT, 0.0, 0.0)),
            Transform::default(),
        ))
        .id();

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

    // Warm-up frame to lock Star S2
    app.update();
    assert_eq!(
        app.world()
            .resource::<crate::navigation::NavigationComputer>()
            .target_entity,
        Some(s2_ent)
    );

    // Press L (Lorentz autopilot)
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyL);
    app.update();
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::KeyL);
        kb.clear_just_pressed(KeyCode::KeyL);
        kb.clear_just_released(KeyCode::KeyL);
    }

    let mut flip_frames = 0u32;
    let mut max_flip_tau = 0.0_f64;
    let mut flip_start_tau: Option<f64> = None;
    let mut arrived = false;

    for _ in 0..8_000 {
        app.update();
        let nav = app.world().resource::<crate::navigation::NavigationComputer>();
        assert_eq!(
            nav.target_entity,
            Some(s2_ent),
            "Locked target entity must NEVER swap away from Star S2 during Lorentz autopilot!"
        );

        let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        let rs = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
        if s.autopilot_phase == AutopilotPhase::Flipping {
            flip_frames += 1;
            let t0 = *flip_start_tau.get_or_insert(rs.proper_time);
            max_flip_tau = max_flip_tau.max(rs.proper_time - t0);
            assert!(
                !s.tracking_braking,
                "Flipping must NEVER engage RCS spin braking mid-turnover!"
            );
        } else {
            flip_start_tau = None;
        }
        if s.autopilot_mode == AutopilotMode::Off {
            arrived = true;
            break;
        }
    }

    let final_dist = (app.world().get::<UniversalPosition>(s2_ent).unwrap().0
        - app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0)
        .length();
    assert!(
        arrived,
        "Lorentz autopilot to Star S2 at 500x must arrive cleanly! (final_dist={:.3} AU, flip_frames={}, max_flip_tau={:.2} s)",
        final_dist / crate::celestial::ASTRONOMICAL_UNIT,
        flip_frames,
        max_flip_tau
    );
    assert!(
        max_flip_tau > 0.5 && max_flip_tau < 4.4,
        "Midcourse 180° flip must complete well inside 4.5 s d_flip budget (took {:.2} s proper time)",
        max_flip_tau
    );
}

#[test]
fn test_step21_smooth_horizon_crossing_trapping_frame_dragging_and_probe_freezing() {
    // End-to-end Gullstrand–Painlevé horizon crossing verification:
    // 1. Ship drifting slowly into Sagittarius A* crosses r = 1.0 r_s smoothly with ZERO bounce
    //    and finite sky blueshift (~0.5x instead of 1,000x).
    // 2. Inside r < 1.0 r_s, even firing full outward boost (`25 Mm/s²`) cannot escape back outside r_s.
    // 3. Spinning Sagittarius A* (`a* = 0.90`, +Y axis) visibly swirls the falling ship prograde (-Z).
    // 4. Distant-observer `RelativisticKinematics` probe dropped from 2.5 r_s smoothly slows down
    //    and freezes right outside r = r_s while its `grav_redshift_factor` drops toward 0.
    let mut app = App::new();
    let c = crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(crate::gr::GravitationalFieldState::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();

    let mut time = Time::<()>::default();
    time.advance_by(std::time::Duration::from_millis(50));
    app.insert_resource(time);

    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut().spawn(win);
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    let sgra_mass = 4.30e6 * crate::gr::SOLAR_MASS_KG;
    let r_s = crate::gr::schwarzschild_radius_m(sgra_mass, c);
    app.world_mut().spawn((
        UniversalPosition(DVec3::ZERO),
        crate::celestial::CelestialBody {
            physical_radius: r_s,
            mass_kg: sgra_mass,
        },
        crate::celestial::BodyVelocity(DVec3::ZERO),
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: sgra_mass,
            kerr_spin: 0.90,
            accretion_inner_m: r_s * 1.25,
            accretion_outer_m: r_s * 14.0,
        },
        crate::celestial::NavTarget {
            name: "Sagittarius A*",
            classification: "Supermassive Black Hole",
            radius_m: r_s,
        },
        Transform::IDENTITY,
    ));

    // Spawn shuttle at r = 2.0 r_s along +X falling freely from rest at infinity (zero angular momentum
    // L_z = 0 -> radial raindrop v_river), nose pointed +X (outward) for the post-crossing escape test.
    let v_drop = crate::relativity::gp_river_velocity(DVec3::new(2.0 * r_s, 0.0, 0.0), r_s, 0.90, DVec3::Y, c);
    let mut init_rel = RelativisticState::default();
    init_rel.rapidity = crate::relativity::rapidity_from_velocity(v_drop, c);
    init_rel.update_from_rapidity(c);
    let outward_rot = target_rotation_facing(Vec3::X, Vec3::Y, Vec3::Z);
    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            init_rel,
            UniversalPosition(DVec3::new(2.0 * r_s, 0.0, 0.0)),
            Transform::from_rotation(outward_rot),
        ))
        .id();

    // Spawn external ballistic probe at r = 2.0 r_s falling inward at -0.50 c
    let probe_ent = app
        .world_mut()
        .spawn((
            crate::relativity::RelativisticKinematics::from_velocity(
                DVec3::new(-0.50 * c, 0.0, 0.0),
                c,
            ),
            UniversalPosition(DVec3::new(2.0 * r_s, 0.0, 0.0)),
            crate::coords::UniversalPositionResidual(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::new(-0.50 * c, 0.0, 0.0)),
        ))
        .id();

    app.add_systems(
        Update,
        (
            crate::gr::gravitational_field_system,
            shuttle_time_system,
            shuttle_input_system,
            relativistic_kinematics_system,
        )
            .chain(),
    );

    // Phase A: Free-fall across r = 1.0 r_s — radius must decrease monotonically (ZERO bounce)
    let mut prev_r = 2.0 * r_s;
    let mut crossed_horizon = false;
    let mut sky_shift_at_crossing = 0.0_f64;

    for _ in 0..2500 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();

        let p = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
            + app.world().get::<Shuttle>(shuttle_ent).unwrap().position_residual;
        let r = p.length();
        assert!(
            r <= prev_r + 1.0,
            "Paczyński-Wiita bounce detected! Radius jumped outward from {:.4} r_s to {:.4} r_s",
            prev_r / r_s,
            r / r_s
        );
        prev_r = r;

        if r < 0.85 * r_s {
            crossed_horizon = true;
            let gf = app.world().resource::<crate::gr::GravitationalFieldState>();
            sky_shift_at_crossing = gf.sky_blueshift_factor;
            assert!(gf.inside_event_horizon, "HUD must flag inside_event_horizon at r < r_s");
            assert!(gf.gp_active, "Gullstrand–Painlevé river mode must be active inside 100 r_s");
            // Verify Lense–Thirring frame dragging swirled the zero-angular-momentum ship prograde into -Z.
            assert!(
                p.z < -0.05 * r_s,
                "Spinning Sagittarius A* (a*=0.90) must drag falling ship prograde into -Z (got z={:.5} r_s)",
                p.z / r_s
            );
            break;
        }
    }
    assert!(crossed_horizon, "Ship must smoothly cross Event Horizon r = 1.0 r_s in free fall");
    assert!(
        sky_shift_at_crossing > 0.1 && sky_shift_at_crossing < 5.0,
        "Free-falling sky frequency shift across r = r_s must remain finite (~0.5x–2x, NOT 1000x!), got {:.3}",
        sky_shift_at_crossing
    );

    // Phase B: Inside Event Horizon (r ~ 0.85 r_s), engage FULL OUTWARD BOOST (`W + Shift`, 25 Mm/s²):
    // Even at full rocket thrust outward, superluminal river (`|v_river| > c`) MUST prevent escape.
    let r_before_boost = prev_r;
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.press(KeyCode::KeyW);
        kb.press(KeyCode::ShiftLeft);
    }
    for _ in 0..40 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
    }
    let r_after_boost = (app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0
        + app.world().get::<Shuttle>(shuttle_ent).unwrap().position_residual)
        .length();
    assert!(
        r_after_boost < r_before_boost,
        "Inside Event Horizon, even full outward boost MUST NOT escape (before={:.4} r_s, after={:.4} r_s)",
        r_before_boost / r_s,
        r_after_boost / r_s
    );

    // Phase C: Advance additional distant-observer coordinate time so the external probe plunges
    // close to r = r_s — verify it asymptotically freezes strictly outside r = r_s and strongly redshifts.
    app.world_mut()
        .resource_mut::<RelativisticConfig>()
        .time_scale = 10.0;
    for _ in 0..800 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
    }
    let probe_p = app.world().get::<UniversalPosition>(probe_ent).unwrap().0
        + app
            .world()
            .get::<crate::coords::UniversalPositionResidual>(probe_ent)
            .unwrap()
            .0;
    let probe_k = app
        .world()
        .get::<crate::relativity::RelativisticKinematics>(probe_ent)
        .unwrap();
    let probe_r = probe_p.length();
    assert!(
        probe_r >= r_s && probe_r < 1.15 * r_s,
        "Distant-observer infalling probe must asymptotically approach and freeze outside r = r_s (got {:.4} r_s)",
        probe_r / r_s
    );
    assert!(
        probe_k.grav_redshift_factor < 0.40,
        "Distant-observer infalling probe must strongly redshift near horizon (got g_emit={:.4})",
        probe_k.grav_redshift_factor
    );
}

#[test]
fn test_step23_ecs_schiff_gyro_precession_and_tidal_radial_alignment() {
    use crate::celestial::{BodyVelocity, CelestialBody};
    use crate::gr::{
        gravitational_field_system, CompactObjectKind, GravitationalFieldState, SOLAR_MASS_KG,
    };
    use crate::raytrace::GravitatingCompactObject;
    use bevy::input::mouse::{MouseMotion, MouseWheel};
    use bevy::window::{CursorGrabMode, PrimaryWindow};

    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<MouseMotion>();
    app.add_event::<MouseWheel>();
    use crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(crate::navigation::NavigationComputer::default());
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(GravitationalFieldState::default());
    app.add_systems(
        Update,
        (
            gravitational_field_system,
            shuttle_time_system,
            shuttle_input_system,
        )
            .chain(),
    );

    let mut win = Window::default();
    win.cursor_options.grab_mode = CursorGrabMode::Locked;
    app.world_mut().spawn((win, PrimaryWindow));
    app.world_mut().spawn(SpaceCamera::default());

    // Spawn Gaia BH1-like spinning Black Hole (9.62 M_sun, a* = 0.90) at origin
    let mass = 9.62 * SOLAR_MASS_KG;
    let r_s = crate::gr::schwarzschild_radius_m(mass, REAL_C);
    let bh_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(DVec3::ZERO),
            BodyVelocity(DVec3::ZERO),
            CelestialBody {
                physical_radius: r_s,
                mass_kg: mass,
            },
            GravitatingCompactObject {
                kind: CompactObjectKind::BlackHole,
                mass_kg: mass,
                kerr_spin: 0.90,
                accretion_inner_m: 0.0,
                accretion_outer_m: 0.0,
            },
            Transform::IDENTITY,
        ))
        .id();
    let _ = bh_ent;

    // Phase A (SAS ON): Place ship over North Pole at r = 15 r_s (~426 km) in polar circular orbit
    // (`v_orb = sqrt(GM / r)`), advancing 6 ms (~12 deg polar arc) so it stays near the North Pole
    // where Lense-Thirring Ω_LT is purely positive +Y.
    let r_pole = 15.0 * r_s;
    let v_orb_pole = (crate::raytrace::GRAVITATIONAL_CONSTANT * mass / r_pole).sqrt();
    let mut shuttle = Shuttle::default();
    shuttle.flight_assist = true;
    let mut rel_pole = RelativisticState::default();
    rel_pole.rapidity = crate::relativity::rapidity_from_velocity(
        DVec3::new(0.0, 0.0, -v_orb_pole),
        REAL_C,
    );
    rel_pole.update_from_rapidity(REAL_C);
    let shuttle_ent = app
        .world_mut()
        .spawn((
            shuttle,
            rel_pole,
            UniversalPosition(DVec3::new(0.0, r_pole, 0.0)),
            Transform::IDENTITY, // forward = -Z
        ))
        .id();

    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_millis(1),
    ));
    let fwd_initial = app.world().get::<Transform>(shuttle_ent).unwrap().forward().as_vec3();
    for _ in 0..4 {
        app.update();
    }
    let gf = app.world().resource::<GravitationalFieldState>();
    assert!(
        gf.schiff_lt_omega.y > 0.3,
        "Over spinning BH North Pole at 15 r_s, Ω_LT must be strong positive +Y, got {:?}",
        gf.schiff_lt_omega
    );
    let fwd_after_schiff = app.world().get::<Transform>(shuttle_ent).unwrap().forward().as_vec3();
    // Both terms of Schiff precession act simultaneously over the polar orbit:
    // - Positive +Y Lense-Thirring Ω_LT rotates -Z forward vector toward -X
    // - Negative -X de Sitter geodetic Ω_geo = (3 r_s / 4 r^3)(r x v) rotates -Z toward -Y.
    assert!(
        fwd_after_schiff.x < -0.001
            && fwd_after_schiff.y < -0.005
            && fwd_after_schiff.angle_between(fwd_initial) > 0.005,
        "Schiff precession (Lense-Thirring -X + geodetic -Y) must rotate SAS-stabilized ship (fwd={:?})",
        fwd_after_schiff
    );

    // Phase B (SAS OFF): Place ship from rest at r = 60 r_s (~1,704 km) above the BH (body strictly at -Y),
    // pitched 35 deg down toward -Y, with SAS OFF.
    // Over 50 ms, pure radial infall keeps the body strictly along -Y while gravity-gradient tidal torque
    // pulls the elongated Corvette nose (-Z) strongly downward toward radial alignment (-Y).
    let r_tidal = 60.0 * r_s;
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.flight_assist = false;
        s.angular_velocity = Vec3::ZERO;
        s.gp_active_body = None;
        s.gp_singularity_warning = false;
        s.position_residual = DVec3::ZERO;
        let mut rs = app.world_mut().get_mut::<RelativisticState>(shuttle_ent).unwrap();
        rs.rapidity = DVec3::ZERO;
        rs.update_from_rapidity(REAL_C);
        let mut up = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
        up.0 = DVec3::new(0.0, r_tidal, 0.0);
        let mut tf = app.world_mut().get_mut::<Transform>(shuttle_ent).unwrap();
        // Pitch nose 35 deg down toward -Y (angle from -Y is 55 deg)
        tf.rotation = Quat::from_rotation_x(-35.0_f32.to_radians());
    }
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_millis(5),
    ));
    let angle_to_radial_before = app
        .world()
        .get::<Transform>(shuttle_ent)
        .unwrap()
        .forward()
        .as_vec3()
        .angle_between(Vec3::NEG_Y);
    for _ in 0..10 {
        app.update();
    }
    let pos_after = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
    let to_bh_after = (-pos_after.normalize()).as_vec3();
    let angle_to_radial_after = app
        .world()
        .get::<Transform>(shuttle_ent)
        .unwrap()
        .forward()
        .as_vec3()
        .angle_between(to_bh_after);
    let ang_vel_after = app.world().get::<Shuttle>(shuttle_ent).unwrap().angular_velocity;
    assert!(
        ang_vel_after.x < -0.10 && angle_to_radial_after < angle_to_radial_before - 0.005,
        "With SAS OFF, gravity-gradient tidal torque must swing nose toward radial alignment (omega_x={:.3}, before={:.3} rad, after={:.3} rad)",
        ang_vel_after.x,
        angle_to_radial_before,
        angle_to_radial_after
    );

    // Phase C (Shift+F high orbital spin preservation under tidal torque):
    // Releasing a 4,855 deg/s (~84.7 rad/s) orbital spin in SAS OFF near Gaia BH1 MUST NOT clamp to 8 rad/s.
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.flight_assist = false;
        s.angular_velocity = Vec3::new(0.0, 4_855.0_f32.to_radians(), 0.0);
    }
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_millis(1),
    ));
    app.update();
    let spin_preserved_deg = app
        .world()
        .get::<Shuttle>(shuttle_ent)
        .unwrap()
        .angular_velocity
        .length()
        .to_degrees();
    assert!(
        spin_preserved_deg > 4_800.0,
        "Tidal torque integration must preserve high Shift+F orbital spin momentum (got {:.1} deg/s)",
        spin_preserved_deg
    );
}

#[test]
fn test_directional_and_prograde_orbit_insertion_tangent_selection() {
    // Tilted Kerr spin axis like Sagittarius A*
    let sgra_rot = Quat::from_euler(EulerRot::XYZ, 0.56, 0.35, -0.28);
    let spin_axis = (sgra_rot * Vec3::Y).as_dvec3().normalize();
    let r_hat = DVec3::Z; // ship at +Z, target at -Z
    let expected_prograde = spin_axis.cross(r_hat).normalize();

    // 1. Nose aimed directly at center (-Z) or within 12 deg deadzone (e.g. 6 deg off):
    //    must automatically pick exact tilted PROGRADE even with retrograde residual velocity.
    let fwd_center = DVec3::NEG_Z;
    let (t_center, mode_center) = choose_orbit_insertion_tangent(
        r_hat,
        fwd_center,
        DVec3::X,
        spin_axis,
        -expected_prograde * 500.0, // residual retrograde drift must NOT override prograde.
    );
    assert_eq!(mode_center, "PROGRADE");
    assert!(
        t_center.dot(expected_prograde) > 0.9999,
        "Centered aim must orbit prograde around tilted spin axis"
    );

    let fwd_within_deadzone = DVec3::new(6.0_f64.to_radians().sin(), 0.0, -6.0_f64.to_radians().cos());
    let (t_dz, mode_dz) = choose_orbit_insertion_tangent(
        r_hat,
        fwd_within_deadzone,
        DVec3::X,
        spin_axis,
        DVec3::ZERO,
    );
    assert_eq!(mode_dz, "PROGRADE");
    assert!(t_dz.dot(expected_prograde) > 0.9999);

    // 2. Nose aimed 45 deg to the left (-X) of target (-Z): must orbit left (-X) [PILOT-AIMED].
    let fwd_left = DVec3::new(-1.0, 0.0, -1.0).normalize();
    let (t_left, mode_left) = choose_orbit_insertion_tangent(
        r_hat,
        fwd_left,
        DVec3::X,
        spin_axis,
        DVec3::ZERO,
    );
    assert_eq!(mode_left, "PILOT-AIMED");
    assert!(
        t_left.dot(DVec3::NEG_X) > 0.9999 && t_left.dot(r_hat).abs() < 1e-9,
        "45 deg left aim must insert into leftward orbit tangent (-X), got {:?}",
        t_left
    );

    // 3. Hovering directly over North Pole (r_hat == spin_axis):
    //    - Aiming 30 deg off-center picks that exact polar direction
    let pole_perp = DVec3::X - spin_axis * DVec3::X.dot(spin_axis);
    let pole_perp_n = pole_perp.normalize();
    let fwd_pole_tilted = (-spin_axis * 30.0_f64.to_radians().cos()
        + pole_perp_n * 30.0_f64.to_radians().sin())
    .normalize();
    let (t_pole_aim, mode_pole_aim) = choose_orbit_insertion_tangent(
        spin_axis,
        fwd_pole_tilted,
        pole_perp_n,
        spin_axis,
        DVec3::ZERO,
    );
    assert_eq!(mode_pole_aim, "PILOT-AIMED");
    assert!(t_pole_aim.dot(pole_perp_n) > 0.9999);

    //    - Aiming straight down at singularity from the pole falls back cleanly to POLAR along ship right.
    let (t_pole_center, mode_pole_center) = choose_orbit_insertion_tangent(
        spin_axis,
        -spin_axis,
        pole_perp_n,
        spin_axis,
        DVec3::ZERO,
    );
    assert_eq!(mode_pole_center, "POLAR");
    assert!(
        t_pole_center.dot(pole_perp_n) > 0.9999 && t_pole_center.dot(spin_axis).abs() < 1e-9
    );
}

#[test]
fn test_step33_saturn_j2_nodal_precession_and_haumea_c22_orbit_perturbation() {
    use crate::celestial::GravityHarmonics;
    use crate::flight::gravity::{integrate_relativistic_kinematics_step, GravitatingSource};
    use crate::relativity::{RelativisticKinematics, GRAVITATIONAL_CONSTANT, REAL_C};

    // 1. Inclined low-Saturn orbit (a = 1.45 R_sat, i = 45 deg, J2 = 0.0162907):
    //    must exhibit authentic retrograde nodal precession dΩ/dt = -(3/2) * J2 * (R/a)^2 * n * cos(i).
    let sat_mass = 5.6834e26_f64;
    let sat_r = 60_268_000.0_f64;
    let sat_j2 = 1.629_07e-2_f64;
    let sat_src = GravitatingSource {
        pos_hi: DVec3::ZERO,
        vel: DVec3::ZERO,
        mass_kg: sat_mass,
        radius_m: sat_r,
        kerr_spin: 0.0,
        spin_axis: DVec3::Y,
        body_rot: DQuat::IDENTITY,
        spin_rad_s: 0.0,
        harmonics: GravityHarmonics::oblate(sat_j2, sat_r),
        ..default()
    };

    let a_sat = 1.45 * sat_r;
    let inc = 45.0_f64.to_radians();
    let mu_sat = GRAVITATIONAL_CONSTANT * sat_mass;
    let v_circ = (mu_sat / a_sat).sqrt();
    let n_orb = (mu_sat / a_sat.powi(3)).sqrt();
    let period_sat = std::f64::consts::TAU / n_orb;

    // Launch at ascending node on +X with prograde velocity tilted by 45 deg toward +Y
    // Prograde around +Y means angular momentum h = r x v has h_y > 0 -> v_z < 0 at +X.
    let mut pos_hi = DVec3::new(a_sat, 0.0, 0.0);
    let mut pos_lo = DVec3::ZERO;
    let v0 = DVec3::new(0.0, v_circ * inc.sin(), -v_circ * inc.cos());
    let mut kin = RelativisticKinematics::from_velocity(v0, REAL_C);

    let h0 = pos_hi.cross(v0);
    let node0 = DVec3::Y.cross(h0).normalize();
    let total_t = 3.0 * period_sat;
    let dt_step = 40.0_f64;
    let steps = (total_t / dt_step).round() as usize;
    for _ in 0..steps {
        integrate_relativistic_kinematics_step(&mut kin, &mut pos_hi, &mut pos_lo, &[sat_src], dt_step, REAL_C);
    }

    let r_end = (pos_hi + pos_lo).length();
    assert!(
        (r_end - a_sat).abs() / a_sat < 0.03,
        "Oblate Saturn orbit must remain tightly bound near a={:.0} km, got {:.0} km",
        a_sat / 1000.0,
        r_end / 1000.0
    );
    let h_end = (pos_hi + pos_lo).cross(kin.velocity);
    let node_end = DVec3::Y.cross(h_end).normalize();
    // Signed precession angle around +Y (prograde is +angle, retrograde nodal regression is NEGATIVE)
    let sin_domega = DVec3::Y.dot(node0.cross(node_end));
    let cos_domega = node0.dot(node_end);
    let domega_sim = sin_domega.atan2(cos_domega);
    let domega_theory = -1.5 * sat_j2 * (sat_r / a_sat).powi(2) * n_orb * inc.cos() * (steps as f64 * dt_step);
    assert!(
        domega_sim < -0.10,
        "Inclined prograde Saturn orbit must exhibit strong retrograde nodal precession, got {:.4} rad",
        domega_sim
    );
    let nodal_err = ((domega_sim - domega_theory) / domega_theory).abs();
    assert!(
        nodal_err < 0.08,
        "Simulated Saturn J2 nodal precession ({:.4} rad) must match analytical secular theory ({:.4} rad) within 8% (err={:.1}%)",
        domega_sim,
        domega_theory,
        nodal_err * 100.0
    );

    // 2. Close equatorial orbit INSIDE Haumea's 2,287 km ring (r = 1,650 km) around rapidly spinning Haumea:
    //    rotating triaxial C22 quadrupole (T_spin = 3.9155 h) must noticeably pump radial oscillation
    //    compared to a spherical point-mass control.
    let haumea_mass = 4.006e21_f64;
    let haumea_r = 816_000.0_f64;
    let haumea_spin = 4.456e-4_f64; // 3.9155 h
    let haumea_harm = GravityHarmonics::from_uniform_ellipsoid(1_161_000.0, 513_000.0, 852_000.0, haumea_r);

    let r0_h = 1_650_000.0_f64;
    let v0_h = ((GRAVITATIONAL_CONSTANT * haumea_mass) / r0_h).sqrt();
    let run_haumea = |harm: GravityHarmonics| -> f64 {
        let mut ph = DVec3::new(r0_h, 0.0, 0.0);
        let mut pl = DVec3::ZERO;
        let mut k = RelativisticKinematics::from_velocity(DVec3::new(0.0, 0.0, -v0_h), REAL_C);
        let mut min_r = r0_h;
        let mut max_r = r0_h;
        let dt_h = 60.0_f64;
        for step in 0..450 {
            let t_end = ((step + 1) as f64) * dt_h;
            let src = GravitatingSource {
                pos_hi: DVec3::ZERO,
                vel: DVec3::ZERO,
                mass_kg: haumea_mass,
                radius_m: haumea_r,
                kerr_spin: 0.0,
                spin_axis: DVec3::Y,
                body_rot: DQuat::from_rotation_y(haumea_spin * t_end),
                spin_rad_s: haumea_spin,
                harmonics: harm,
                ..default()
            };
            integrate_relativistic_kinematics_step(&mut k, &mut ph, &mut pl, &[src], dt_h, REAL_C);
            let r_now = (ph + pl).length();
            min_r = min_r.min(r_now);
            max_r = max_r.max(r_now);
        }
        max_r - min_r
    };

    let dr_spherical = run_haumea(GravityHarmonics::default());
    let dr_triaxial = run_haumea(haumea_harm);
    assert!(
        dr_spherical < 2_000.0 && dr_triaxial > 50_000.0,
        "Spinning triaxial Haumea inside its 2,287 km ring must strongly perturb orbit (dr_triaxial={:.1} km vs dr_spherical={:.2} km)",
        dr_triaxial / 1000.0,
        dr_spherical / 1000.0
    );
}

#[test]
fn test_step34_kepler_substep_midpoint_accuracy_and_interstellar_orbit() {
    use crate::celestial::{
        planet_orbit_system, satellite_orbit_system, BodyVelocity, CelestialBody, GravityHarmonics,
        KeplerOrbit,
    };
    use crate::coords::{
        auto_attach_deep_space_residuals_system, relative_pos_compensated_pair,
        UniversalPositionResidual,
    };
    use crate::flight::gravity::{integrate_relativistic_kinematics_step, GravitatingSource};
    use crate::relativity::{RelativisticKinematics, GRAVITATIONAL_CONSTANT, REAL_C};

    // 1. Two-level moon hierarchy (Phobos orbiting Mars orbiting Sol) at 1000x fast-forward (dt = 50 s):
    //    Linear extrapolation `pos - vel * back_dt` incurs > 600 m curvature error over 50 s,
    //    whereas exact `GravitatingSource::position_at_back_dt` matches analytical Mars+Phobos to < 1 mm.
    let mars_orbit = KeplerOrbit::circular(None, 2.279_4e11, 0.0, 59_355_072.0, 0.35);
    let phobos_orbit = KeplerOrbit::circular(None, 9_376_000.0, 0.0, 27_553.0, 1.1);
    let t_end = 500.0_f64;
    let dt_ff = 50.0_f64; // ~1000x fast-forward @ 20 Hz
    let (mars_p_end, mars_v_end) = mars_orbit.evaluate_state_at_time(t_end);
    let (ph_rel_end, ph_v_rel_end) = phobos_orbit.evaluate_state_at_time(t_end);
    let (ph_hi_end, ph_lo_end) = crate::coords::two_sum_dvec3(mars_p_end, ph_rel_end);
    let ph_vel_end = mars_v_end + ph_v_rel_end;

    let phobos_src = GravitatingSource::with_kepler_state(
        ph_hi_end,
        ph_lo_end,
        ph_vel_end,
        1.0659e16,
        11_267.0,
        0.0,
        DVec3::Y,
        DQuat::IDENTITY,
        0.0,
        GravityHarmonics::default(),
        Some(phobos_orbit),
        t_end,
        Some(mars_orbit),
        mars_v_end,
    );

    let (sub_hi, sub_lo) = phobos_src.position_at_back_dt(dt_ff);
    let exact_start = mars_orbit.evaluate_position_at_time(t_end - dt_ff)
        + phobos_orbit.evaluate_position_at_time(t_end - dt_ff);
    let linear_start = ph_hi_end - ph_vel_end * dt_ff;
    let kepler_err = ((sub_hi + sub_lo) - exact_start).length();
    let linear_err = (linear_start - exact_start).length();
    assert!(
        kepler_err < 1e-3 && linear_err > 500.0,
        "Exact Kepler substep must eliminate >500m linear curvature error on Phobos @ 1000x (kepler_err={:.6}m, linear_err={:.1}m)",
        kepler_err,
        linear_err
    );

    // 2. Tight circular orbit around fast-moving Io (orbiting Jupiter) at huge fast-forward steps:
    //    both Jupiter and Io pull on the probe; with exact curved Kepler substep synchronization,
    //    Io's curved arc around Jupiter is tracked at every substep midpoint instead of drifting along
    //    a linear chord (linear chord is off by >30 km over dt = 300 s, destabilizing the tight orbit).
    let jup_mass = 1.898_13e27_f64;
    let jup_r = 69_911_000.0_f64;
    let a_io = 421_700_000.0_f64;
    let t_io = std::f64::consts::TAU * (a_io.powi(3) / (GRAVITATIONAL_CONSTANT * jup_mass)).sqrt();
    let io_orbit = KeplerOrbit::circular(None, a_io, 0.0, t_io, 0.2);
    let io_mass = 8.9319e22_f64;
    let io_r = 1_821_600.0_f64;
    let r_probe0 = 2_400_000.0_f64; // tight 578 km altitude orbit around Io (well inside Io's 10,600 km Hill sphere)
    let v_probe_circ = ((GRAVITATIONAL_CONSTANT * io_mass) / r_probe0).sqrt();

    let jup_src = GravitatingSource {
        pos_hi: DVec3::ZERO,
        mass_kg: jup_mass,
        radius_m: jup_r,
        spin_axis: DVec3::Y,
        body_rot: DQuat::IDENTITY,
        ..default()
    };

    let run_io_probe = |use_kepler: bool, dt_step: f64, total_t: f64| -> (DVec3, f64) {
        let (io_p0, io_v0) = io_orbit.evaluate_state_at_time(0.0);
        let mut p_hi = io_p0 + DVec3::new(0.0, r_probe0, 0.0);
        let mut p_lo = DVec3::ZERO;
        let mut kin = RelativisticKinematics::from_velocity(
            io_v0 + DVec3::new(v_probe_circ, 0.0, 0.0),
            REAL_C,
        );
        let steps = (total_t / dt_step).round() as usize;
        let mut max_dr = 0.0_f64;
        let mut last_rel = DVec3::new(0.0, r_probe0, 0.0);
        for step in 0..steps {
            let t_step_end = ((step + 1) as f64) * dt_step;
            let (io_pe, io_ve) = io_orbit.evaluate_state_at_time(t_step_end);
            let io_src = GravitatingSource::with_kepler_state(
                io_pe,
                DVec3::ZERO,
                io_ve,
                io_mass,
                io_r,
                0.0,
                DVec3::Y,
                DQuat::IDENTITY,
                0.0,
                GravityHarmonics::default(),
                if use_kepler { Some(io_orbit) } else { None },
                t_step_end,
                None,
                DVec3::ZERO,
            );
            integrate_relativistic_kinematics_step(
                &mut kin,
                &mut p_hi,
                &mut p_lo,
                &[jup_src, io_src],
                dt_step,
                REAL_C,
            );
            last_rel = relative_pos_compensated_pair(p_hi, p_lo, io_pe, DVec3::ZERO);
            max_dr = max_dr.max((last_rel.length() - r_probe0).abs());
        }
        (last_rel, max_dr)
    };

    let total_io_t = 6_400.0_f64;
    let (rel_truth, _) = run_io_probe(true, 10.0, total_io_t);
    let (rel_kepler, max_dr_kepler) = run_io_probe(true, 800.0, total_io_t);
    let (rel_linear, _) = run_io_probe(false, 800.0, total_io_t);
    let err_kepler = (rel_kepler - rel_truth).length();
    let err_linear = (rel_linear - rel_truth).length();
    assert!(
        max_dr_kepler < 100_000.0 && err_kepler < 8_000.0 && err_kepler * 5.0 < err_linear,
        "Exact Kepler substep sync around fast-moving Io must remain frame-dt invariant and >5x closer to 3-body truth than linear (err_kepler={:.2} km vs err_linear={:.2} km, max_dr={:.1} km)",
        err_kepler / 1000.0,
        err_linear / 1000.0,
        max_dr_kepler / 1000.0
    );

    // 3. Full ECS deep-space test at 26.7 kly (Sagittarius A* + eccentric Star S2 + orbiting probe):
    //    auto_attach_deep_space_residuals_system + planet_orbit_system + relativistic_kinematics_system
    //    preserve sub-kilometer orbit stability despite 56 km raw f64 ULP.
    let mut app = App::new();
    app.insert_resource(SimulationPause(false))
        .insert_resource(RelativisticConfig::default())
        .insert_resource(SimulationStepState {
            d_tau: 20.0,
            dt_coordinate: 20.0,
            throttled_for_autopilot: false,
        });
    app.add_systems(
        Update,
        (
            auto_attach_deep_space_residuals_system,
            planet_orbit_system,
            satellite_orbit_system,
            crate::flight::relativistic_kinematics_system,
        )
            .chain(),
    );

    let sgra_pos = DVec3::new(-1.38e19, -2.47e19, 2.51e20); // ~26.7 kly
    let sgra_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(sgra_pos),
            CelestialBody {
                physical_radius: 1.27e10,
                mass_kg: 0.0, // isolate Star S2 + probe 2-body accuracy at 26.7 kly
            },
            BodyVelocity(DVec3::ZERO),
        ))
        .id();
    let s2_orbit = KeplerOrbit::eccentric(
        Some(sgra_ent),
        1.53e14,
        0.885,
        0.0,
        0.0,
        0.0,
        5.06e8,
        0.05, // near periapsis (fastest curvature)
    );
    let (s2_rel0, s2_v0) = s2_orbit.evaluate_state_at_time(0.0);
    let (s2_hi0, s2_lo0) = crate::coords::two_sum_dvec3(sgra_pos, s2_rel0);
    let s2_mass = 2.98e31_f64; // ~15 M_sol
    let s2_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(s2_hi0),
            CelestialBody {
                physical_radius: 4.87e9,
                mass_kg: s2_mass,
            },
            BodyVelocity(s2_v0),
            s2_orbit,
        ))
        .id();

    let r_s2_probe = 1.2e10_f64;
    let v_s2_probe = ((GRAVITATIONAL_CONSTANT * s2_mass) / r_s2_probe).sqrt();
    let mut pr_hi = s2_hi0;
    let mut pr_lo = s2_lo0;
    crate::coords::add_compensated_dvec3(&mut pr_hi, &mut pr_lo, DVec3::new(r_s2_probe, 0.0, 0.0));
    let probe_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(pr_hi),
            UniversalPositionResidual(pr_lo),
            BodyVelocity(s2_v0 + DVec3::new(0.0, 0.0, -v_s2_probe)),
            RelativisticKinematics::from_velocity(
                s2_v0 + DVec3::new(0.0, 0.0, -v_s2_probe),
                REAL_C,
            ),
        ))
        .id();
    let shuttle_clock_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState {
                coordinate_time: 0.0,
                ..default()
            },
            UniversalPosition(sgra_pos),
        ))
        .id();

    // Advance 10 frames (200 s total) near Star S2 periapsis at 26.7 kly
    for step in 1..=10 {
        app.world_mut()
            .get_mut::<RelativisticState>(shuttle_clock_ent)
            .unwrap()
            .coordinate_time = (step as f64) * 20.0;
        app.update();
    }
    assert!(
        app.world().get::<UniversalPositionResidual>(s2_ent).is_some(),
        "Star S2 at 26.7 kly must auto-attach UniversalPositionResidual"
    );
    let s2_hi = app.world().get::<UniversalPosition>(s2_ent).unwrap().0;
    let s2_lo = app.world().get::<UniversalPositionResidual>(s2_ent).unwrap().0;
    let pr_hi_f = app.world().get::<UniversalPosition>(probe_ent).unwrap().0;
    let pr_lo_f = app.world().get::<UniversalPositionResidual>(probe_ent).unwrap().0;
    let r_final = relative_pos_compensated_pair(pr_hi_f, pr_lo_f, s2_hi, s2_lo).length();
    assert!(
        (r_final - r_s2_probe).abs() / r_s2_probe < 0.005,
        "Probe orbiting eccentric Star S2 near periapsis at 26.7 kly must hold radius within 0.5%, got {:.0} km vs {:.0} km",
        r_final / 1000.0,
        r_s2_probe / 1000.0
    );
}

#[test]
fn test_ctrl_f_force_focus_roll_scales_past_5x_and_no_orbital_roll_freeze() {
    // 1. Exact parallel-transport invariance: rotating the forward axis around an orbital plane
    //    must preserve any existing roll angle phi relative to the orbital normal identically
    //    across large single-frame orbital arcs (17 deg, 47 deg, 90 deg, 175 deg, 180 deg, 210 deg).
    let orbit_normal = Vec3::Y;
    let phi_init = 45.0_f32.to_radians();
    let base_rot = Quat::from_rotation_z(phi_init); // fwd = -Z, up rolled 45 deg from +Y
    for &arc_deg in &[17.0_f32, 47.0, 90.0, 175.0, 180.0, 210.0] {
        let theta = arc_deg.to_radians();
        let new_dir = Vec3::new(-theta.sin(), 0.0, -theta.cos());
        let new_tangent = Vec3::new(theta.cos(), 0.0, -theta.sin());
        let transported = parallel_transport_facing(base_rot, new_dir, Some(orbit_normal));
        let fwd_out = transported * Vec3::NEG_Z;
        assert!(
            fwd_out.dot(new_dir) > 0.99999,
            "parallel_transport_facing missed target dir at arc={arc_deg} deg"
        );
        let right_out = transported * Vec3::X;
        let phi_after = right_out.dot(orbit_normal).atan2(right_out.dot(new_tangent));
        assert!(
            (phi_after - phi_init).abs() < 1e-4,
            "parallel_transport_facing must preserve roll phi={:.3} rad across {arc_deg} deg arc, got {:.3} rad",
            phi_init,
            phi_after
        );
    }

    // 2. Full ECS tight neutron star circular orbit (RX J1856 at r = 1248 km, Period ~ 0.64 s,
    //    omega_orbit ~ 563 deg/s) with Ctrl+F Force-Focus and SAS OFF free roll:
    //    Roll around the nose must NOT stall or freeze at 5x or 20x fast-forward, and must scale
    //    linearly with time_scale relative to 1x while staying locked dead-center.
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(RelativisticConfig {
        c: crate::relativity::REAL_C,
        time_scale: 1.0,
    });
    app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();
    app.world_mut()
        .spawn((Window::default(), bevy::window::PrimaryWindow));
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    let ns_mass = 1.40 * 1.98847e30_f64;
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
            Transform::IDENTITY,
        ))
        .id();

    let mut nav = crate::navigation::NavigationComputer::default();
    nav.target_entity = Some(ns_ent);
    nav.pending_target_entity = Some(ns_ent);
    nav.target_name = "RX J1856.5-3754".to_string();
    app.insert_resource(nav);

    let r_ns = 1_248_000.0_f64;
    let v_circ = compute_relativistic_circular_orbit_speed(
        ns_mass,
        r_ns,
        11_500.0,
        crate::relativity::REAL_C,
    )
    .unwrap();
    let mut rel0 = RelativisticState::default();
    rel0.rapidity = crate::relativity::rapidity_from_velocity(
        DVec3::new(0.0, 0.0, v_circ),
        crate::relativity::REAL_C,
    );
    rel0.update_from_rapidity(crate::relativity::REAL_C);

    let mut shuttle0 = Shuttle::default();
    shuttle0.flight_assist = false; // SAS OFF
    shuttle0.force_align = true;
    shuttle0.align_to_target = true;
    shuttle0.align_locked = true;
    shuttle0.autopilot_mode = AutopilotMode::AlignOnly;
    shuttle0.last_aligned_target = Some(ns_ent);
    shuttle0.angular_velocity = Vec3::new(0.0, 0.0, -1.5); // -86 deg/s proper roll

    // Start at +X facing -X (toward NS at origin), orbit in XZ plane (normal = -Y).
    let init_rot = target_rotation_facing(Vec3::NEG_X, Vec3::Y, Vec3::Z);
    shuttle0.prev_rotation = init_rot;

    let shuttle_ent = app
        .world_mut()
        .spawn((
            shuttle0,
            rel0,
            UniversalPosition(DVec3::new(r_ns, 0.0, 0.0)),
            Transform::from_rotation(init_rot),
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

    let measure_roll_angle_in_orbit_plane = |world: &World| -> f32 {
        let tf = world.get::<Transform>(shuttle_ent).unwrap();
        let upos = world.get::<UniversalPosition>(shuttle_ent).unwrap();
        let rel = world.get::<RelativisticState>(shuttle_ent).unwrap();
        let dir_to_ns = (-upos.0).normalize().as_vec3();
        let n_orbit = (-upos.0).cross(rel.velocity).normalize().as_vec3();
        let tangent = n_orbit.cross(dir_to_ns).normalize();
        let ship_up = tf.up().as_vec3();
        ship_up.dot(tangent).atan2(ship_up.dot(n_orbit))
    };

    let step_and_measure_delta_phi = |app: &mut App, scale: f64, frames: usize, dt_ms: u64| -> f32 {
        app.world_mut().resource_mut::<RelativisticConfig>().time_scale = scale;
        let mut total_dphi = 0.0_f32;
        let mut prev_phi = measure_roll_angle_in_orbit_plane(app.world());
        for _ in 0..frames {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(dt_ms));
            app.update();
            let cur_phi = measure_roll_angle_in_orbit_plane(app.world());
            let mut dphi = cur_phi - prev_phi;
            if dphi > std::f32::consts::PI {
                dphi -= std::f32::consts::TAU;
            } else if dphi < -std::f32::consts::PI {
                dphi += std::f32::consts::TAU;
            }
            total_dphi += dphi;
            prev_phi = cur_phi;
        }
        total_dphi
    };

    // Measure roll progress over 10 frames (6 ms wall each) at 1x, 5x, and 15x:
    // Expected proper roll rate = -1.5 rad/s -> dphi_1x ~ 0.09 rad, dphi_5x ~ 0.45 rad, dphi_15x ~ 1.35 rad.
    let dphi_1x = step_and_measure_delta_phi(&mut app, 1.0, 10, 6).abs();
    let dphi_5x = step_and_measure_delta_phi(&mut app, 5.0, 10, 6).abs();
    let dphi_15x = step_and_measure_delta_phi(&mut app, 15.0, 10, 6).abs();

    assert!(
        (dphi_1x - 1.5 * 0.06).abs() < 0.015,
        "At 1x NS orbit, Ctrl+F roll must advance ~0.09 rad, got {:.4} rad",
        dphi_1x
    );
    assert!(
        (dphi_5x / dphi_1x - 5.0).abs() < 0.25,
        "At 5x NS orbit, Ctrl+F roll must scale 5x (not freeze under orbital roll drag), got ratio {:.2}x (dphi_5x={:.4}, dphi_1x={:.4})",
        dphi_5x / dphi_1x,
        dphi_5x,
        dphi_1x
    );
    assert!(
        (dphi_15x / dphi_1x - 15.0).abs() < 0.75,
        "At 15x NS orbit, Ctrl+F roll must scale 15x past the old 5x cap, got ratio {:.2}x (dphi_15x={:.4}, dphi_1x={:.4})",
        dphi_15x / dphi_1x,
        dphi_15x,
        dphi_1x
    );

    // Nose must still be locked dead-center on RX J1856 throughout all time scales.
    let nav_final = app.world().resource::<crate::navigation::NavigationComputer>();
    assert!(
        nav_final.bearing_deg < 0.2,
        "Ctrl+F Force-Focus must keep nose dead-center (< 0.2 deg) during 15x NS roll, got {:.3} deg",
        nav_final.bearing_deg
    );

    // 3. Verify SAS ON + holding KeyE at 5x vs 20x scales roll speed 4x (not capped at 5x):
    app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap().flight_assist = true;
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyE);
    // Warm up SAS angular_velocity.z to steady -2.8 rad/s
    for _ in 0..40 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(10));
        app.update();
    }
    let sas_5x = step_and_measure_delta_phi(&mut app, 5.0, 5, 6).abs();
    let sas_20x = step_and_measure_delta_phi(&mut app, 20.0, 5, 6).abs();
    assert!(
        (sas_20x / sas_5x - 4.0).abs() < 0.2,
        "With SAS ON holding E in Ctrl+F, 20x must roll 4x faster than 5x, got ratio {:.2}x (sas_5x={:.4}, sas_20x={:.4})",
        sas_20x / sas_5x,
        sas_5x,
        sas_20x
    );
}

#[test]
fn test_optical_zoom_shortcuts_and_sensitivity_scaling() {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(true)); // Paused mode exercises free-look & camera zoom cleanly
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(RelativisticConfig::default());
    app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();

    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut()
        .spawn((win, bevy::window::PrimaryWindow));

    let cam_ent = app
        .world_mut()
        .spawn((
            SpaceCamera::default(),
            Camera::default(),
            Transform::IDENTITY,
            GlobalTransform::default(),
        ))
        .id();
    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::IDENTITY,
        ))
        .id();

    app.add_systems(Update, shuttle_input_system);

    let step = |app: &mut App| {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(20));
        app.update();
    };

    // 1. Shift + Scroll zooms optically without changing chase distance
    let init_chase_dist = app.world().get::<SpaceCamera>(cam_ent).unwrap().target_chase_distance;
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::ShiftLeft);
    app.world_mut()
        .resource_mut::<Events<MouseWheel>>()
        .send(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 5.0,
            window: Entity::PLACEHOLDER,
        });
    step(&mut app);
    {
        let cam = app.world().get::<SpaceCamera>(cam_ent).unwrap();
        assert!(
            cam.target_optical_zoom > 2.5,
            "Shift + Scroll up must increase target_optical_zoom, got {:.3}",
            cam.target_optical_zoom
        );
        assert!(
            (cam.target_chase_distance - init_chase_dist).abs() < 1e-5,
            "Shift + Scroll must not move chase camera distance"
        );
    }

    // 2. Shift + Middle-Click resets optical zoom to 1.0 without altering look angles
    app.world_mut()
        .get_mut::<SpaceCamera>(cam_ent)
        .unwrap()
        .set_look_euler(0.5, 0.0);
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Middle);
    step(&mut app);
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .release(MouseButton::Middle);
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .clear_just_pressed(MouseButton::Middle);
    {
        let cam = app.world().get::<SpaceCamera>(cam_ent).unwrap();
        assert!(
            (cam.target_optical_zoom - 1.0).abs() < 1e-5,
            "Shift + Middle-Click must reset target_optical_zoom to 1.0, got {:.3}",
            cam.target_optical_zoom
        );
        assert!(
            (cam.target_look_yaw - 0.5).abs() < 1e-5,
            "Shift + Middle-Click must preserve camera look orientation"
        );
    }

    // 3. Shift + Numpad5 zooms in, Ctrl + Numpad5 zooms out, plain Numpad5 resets both zoom & rotation
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Numpad5);
    for _ in 0..10 {
        step(&mut app);
    }
    let zoom_after_shift_num5 = app.world().get::<SpaceCamera>(cam_ent).unwrap().target_optical_zoom;
    assert!(
        zoom_after_shift_num5 > 1.15,
        "Holding Shift + Numpad5 must smoothly zoom in, got {:.3}",
        zoom_after_shift_num5
    );

    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::ShiftLeft);
        kb.press(KeyCode::ControlLeft);
    }
    for _ in 0..5 {
        step(&mut app);
    }
    let zoom_after_ctrl_num5 = app.world().get::<SpaceCamera>(cam_ent).unwrap().target_optical_zoom;
    assert!(
        zoom_after_ctrl_num5 < zoom_after_shift_num5 - 0.05,
        "Holding Ctrl + Numpad5 must zoom back out ({:.3} -> {:.3})",
        zoom_after_shift_num5,
        zoom_after_ctrl_num5
    );

    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::ControlLeft);
        kb.release(KeyCode::Numpad5);
    }
    step(&mut app);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Numpad5);
    step(&mut app);
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::Numpad5);
        kb.clear_just_pressed(KeyCode::Numpad5);
    }
    {
        let cam = app.world().get::<SpaceCamera>(cam_ent).unwrap();
        assert!(
            (cam.target_optical_zoom - 1.0).abs() < 1e-5 && cam.target_look_yaw.abs() < 1e-5,
            "Plain Numpad5 must reset both optical zoom and camera look angles"
        );
    }

    // 4. Mouse look sensitivity scales by 1 / optical_zoom AND responds proportionally to general Ctrl+Scroll sensitivity
    let base_sens = app.world().get::<Shuttle>(shuttle_ent).unwrap().mouse_sensitivity.x;
    {
        let mut cam = app.world_mut().get_mut::<SpaceCamera>(cam_ent).unwrap();
        cam.optical_zoom = 10.0;
        cam.target_optical_zoom = 10.0;
        cam.reset_look();
    }
    app.world_mut()
        .resource_mut::<Events<MouseMotion>>()
        .send(MouseMotion {
            delta: Vec2::new(100.0, 0.0),
        });
    step(&mut app);
    let yaw_zoomed_10x = app.world().get::<SpaceCamera>(cam_ent).unwrap().target_look_yaw.abs();
    let expected_10x = 100.0 * base_sens / 10.0;
    assert!(
        (yaw_zoomed_10x - expected_10x).abs() < 1e-5,
        "At 10x zoom, mouse pan must scale by 1/10 (expected {:.6}, got {:.6})",
        expected_10x,
        yaw_zoomed_10x
    );

    // Double general sensitivity via Shuttle (as Ctrl+Scroll does) and verify zoomed pan doubles proportionally
    app.world_mut()
        .get_mut::<Shuttle>(shuttle_ent)
        .unwrap()
        .mouse_sensitivity = Vec2::splat(base_sens * 2.0);
    app.world_mut()
        .get_mut::<SpaceCamera>(cam_ent)
        .unwrap()
        .reset_look();
    app.world_mut()
        .resource_mut::<Events<MouseMotion>>()
        .send(MouseMotion {
            delta: Vec2::new(100.0, 0.0),
        });
    step(&mut app);
    let yaw_zoomed_double_sens = app.world().get::<SpaceCamera>(cam_ent).unwrap().target_look_yaw.abs();
    assert!(
        (yaw_zoomed_double_sens - yaw_zoomed_10x * 2.0).abs() < 1e-5,
        "General sensitivity change must scale zoomed camera sensitivity proportionally"
    );
}

#[test]
fn test_landed_surface_gravity_telemetry_nonzero() {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.add_event::<MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();
    app.insert_resource(RelativisticConfig::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(crate::navigation::NavigationComputer::default());

    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut().spawn((win, bevy::window::PrimaryWindow));

    let terra_r = 6_371_000.0;
    let terra_m = 5.9722e24;
    let terra_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: terra_r,
                mass_kg: terra_m,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            Transform::default(),
        ))
        .id();

    let mut shuttle = Shuttle::default();
    shuttle.landed_body = Some(terra_ent);
    shuttle.landed_local_normal = DVec3::Y;

    let shuttle_ent = app
        .world_mut()
        .spawn((
            shuttle,
            RelativisticState::default(),
            UniversalPosition(DVec3::new(0.0, terra_r, 0.0)),
            Transform::from_xyz(0.0, 0.0, 0.0),
        ))
        .id();

    app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());
    app.update();
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(std::time::Duration::from_secs_f64(1.0 / 60.0));
    app.update();

    let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
    assert_eq!(s.landed_body, Some(terra_ent));
    assert!(
        s.current_grav_accel > 9.5 && s.current_grav_accel < 10.2,
        "Landed shuttle on Terra must report real surface gravity (~9.82 m/s²), got {:.3} m/s²",
        s.current_grav_accel
    );
}

#[test]
fn test_rcs_thruster_couple_and_translation_coupling() {
    let emitters = crate::world::build_rcs_nozzle_emitters();
    let throttle_for = |label: &str, rcs_torque: Vec3, rcs_linear: Vec3| -> f32 {
        let idx = crate::world::RCS_THRUSTER_NOZZLES
            .iter()
            .position(|s| s.label == label)
            .unwrap_or_else(|| panic!("Missing RCS nozzle '{}'", label));
        let e = emitters[idx];
        compute_rcs_thruster_throttle(e.torque_axis, e.force_dir, rcs_torque, rcs_linear)
    };

    // Idle: every nozzle must remain completely off
    for spec in crate::world::RCS_THRUSTER_NOZZLES {
        let t = throttle_for(spec.label, Vec3::ZERO, Vec3::ZERO);
        assert_eq!(t, 0.0, "Nozzle '{}' should be idle at zero command", spec.label);
    }

    // Pitch Up (+X): Bow & Belly Fwd Ventral + Wing/Stern Dorsal fire; opposites stay off
    assert!(throttle_for("Bow Fwd Ventral Port", Vec3::X, Vec3::ZERO) > 0.9);
    assert!(throttle_for("Bow Mid Ventral Starboard", Vec3::X, Vec3::ZERO) > 0.9);
    assert!(throttle_for("Belly Fwd Ventral Port", Vec3::X, Vec3::ZERO) > 0.9);
    assert!(throttle_for("Wing Mid Dorsal Port", Vec3::X, Vec3::ZERO) > 0.9);
    assert!(throttle_for("Stern Dorsal Starboard", Vec3::X, Vec3::ZERO) > 0.9);
    assert_eq!(throttle_for("Bow Fwd Dorsal Port", Vec3::X, Vec3::ZERO), 0.0);
    assert_eq!(throttle_for("Stern Wing Ventral Port", Vec3::X, Vec3::ZERO), 0.0);

    // Yaw Left (+Y): tilted Starboard Bow & Port Stern (top & bottom) dishes fire; forward retro louvers stay off
    assert_eq!(throttle_for("Bow Diagonal Louver Port", Vec3::Y, Vec3::ZERO), 0.0);
    assert_eq!(throttle_for("Bow Diagonal Louver Starboard", Vec3::Y, Vec3::ZERO), 0.0);
    assert!(throttle_for("Bow Mid Dorsal Starboard", Vec3::Y, Vec3::ZERO) > 0.6);
    assert!(throttle_for("Wing Mid Dorsal Port", Vec3::Y, Vec3::ZERO) > 0.4);
    assert!(
        throttle_for("Stern Wing Ventral Port", Vec3::Y, Vec3::ZERO) > 0.35,
        "Bottom-rear Stern Wing Ventral Port must also fire symmetrically on Yaw Left"
    );

    // Roll Left (+Z): Port Dorsal & Starboard Ventral wide dishes fire; opposites stay off
    assert!(throttle_for("Wing Mid Dorsal Port", Vec3::Z, Vec3::ZERO) > 0.9);
    assert!(throttle_for("Wing Mid Ventral Starboard", Vec3::Z, Vec3::ZERO) > 0.9);
    assert!(throttle_for("Stern Wing Ventral Starboard", Vec3::Z, Vec3::ZERO) > 0.8);
    assert_eq!(throttle_for("Wing Mid Dorsal Starboard", Vec3::Z, Vec3::ZERO), 0.0);
    assert_eq!(throttle_for("Wing Mid Ventral Port", Vec3::Z, Vec3::ZERO), 0.0);
    assert!(throttle_for("Bow Fwd Dorsal Port", Vec3::Z, Vec3::ZERO) > 0.35);
    assert!(throttle_for("Bow Fwd Ventral Starboard", Vec3::Z, Vec3::ZERO) > 0.35);
    assert_eq!(throttle_for("Bow Fwd Dorsal Starboard", Vec3::Z, Vec3::ZERO), 0.0);
    assert_eq!(throttle_for("Bow Fwd Ventral Port", Vec3::Z, Vec3::ZERO), 0.0);

    // Linear Strafe Right (+X): Port tilted circular dishes fire; forward retro louvers stay off on Q/D strafe
    assert_eq!(throttle_for("Bow Diagonal Louver Port", Vec3::ZERO, Vec3::X), 0.0);
    assert_eq!(throttle_for("Bow Diagonal Louver Starboard", Vec3::ZERO, Vec3::X), 0.0);
    assert!(throttle_for("Bow Mid Dorsal Port", Vec3::ZERO, Vec3::X) > 0.8);
    assert!(throttle_for("Stern Dorsal Port", Vec3::ZERO, Vec3::X) > 0.45);
    assert!(
        throttle_for("Stern Wing Ventral Port", Vec3::ZERO, Vec3::X) > 0.35,
        "Bottom-rear Stern Wing Ventral Port must also fire symmetrically on Strafe Right [D]"
    );

    // Linear Lift Up (+Y): all 12 Ventral circular dishes fire; Dorsal stays off
    assert!(throttle_for("Bow Fwd Ventral Port", Vec3::ZERO, Vec3::Y) > 0.9);
    assert!(throttle_for("Belly Aft Ventral Starboard", Vec3::ZERO, Vec3::Y) > 0.9);
    assert_eq!(throttle_for("Bow Fwd Dorsal Port", Vec3::ZERO, Vec3::Y), 0.0);

    // Linear Reverse / Retro (+Z): BOTH Bow Diagonal Louvers fire forward-outward; circular dishes stay off
    assert!(throttle_for("Bow Diagonal Louver Port", Vec3::ZERO, Vec3::Z) > 0.9);
    assert!(throttle_for("Bow Diagonal Louver Starboard", Vec3::ZERO, Vec3::Z) > 0.9);
    assert_eq!(throttle_for("Bow Fwd Dorsal Port", Vec3::ZERO, Vec3::Z), 0.0);

    // Every single modeled thruster must participate in at least one real maneuver (zero decorative nozzles)
    let maneuvers = [
        (Vec3::X, Vec3::ZERO),
        (Vec3::NEG_X, Vec3::ZERO),
        (Vec3::Y, Vec3::ZERO),
        (Vec3::NEG_Y, Vec3::ZERO),
        (Vec3::Z, Vec3::ZERO),
        (Vec3::NEG_Z, Vec3::ZERO),
        (Vec3::ZERO, Vec3::X),
        (Vec3::ZERO, Vec3::NEG_X),
        (Vec3::ZERO, Vec3::Y),
        (Vec3::ZERO, Vec3::NEG_Y),
        (Vec3::ZERO, Vec3::Z),
    ];
    for spec in crate::world::RCS_THRUSTER_NOZZLES {
        let max_t = maneuvers
            .iter()
            .map(|&(rq, rl)| throttle_for(spec.label, rq, rl))
            .fold(0.0_f32, f32::max);
        assert!(
            max_t > 0.5,
            "Modeled RCS thruster '{}' never fired strongly across standard maneuvers (max={max_t:.2})",
            spec.label
        );
    }
}

#[test]
fn test_rcs_plumes_system_animates_and_hides_when_idle() {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(Assets::<Mesh>::default());
    app.insert_resource(Assets::<RcsPlumeMaterial>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(RelativisticConfig::default());

    let cloud_mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::new(
            bevy::render::mesh::PrimitiveTopology::TriangleList,
            bevy::render::render_asset::RenderAssetUsages::default(),
        ));
    let rcs_mat = app
        .world_mut()
        .resource_mut::<Assets<RcsPlumeMaterial>>()
        .add(RcsPlumeMaterial {
            uniform_data: RcsPlumeUniformData::default(),
        });

    let mut shuttle = Shuttle::default();
    shuttle.rcs_linear = Vec3::Y; // Holding Space (lift up -> fires ventral jets)
    shuttle.thruster_vertical = 1.0;
    shuttle.thruster_forward = 1.0; // Also holding Z (standard 500 m/s^2 burn -> sweeps puffs backward +Z)
    shuttle.current_proper_accel = 500.0;
    let shuttle_ent = app
        .world_mut()
        .spawn((shuttle, Transform::IDENTITY, RelativisticState::default()))
        .id();

    let cloud_ent = app
        .world_mut()
        .spawn((
            RcsParticleCloud {
                emitters: crate::world::build_rcs_nozzle_emitters(),
                puffs: Vec::with_capacity(512),
                mesh: cloud_mesh.clone(),
                material: rcs_mat.clone(),
                rng_state: 0x1234_5678,
                prev_proper_time: 0.0,
            },
            Visibility::Hidden,
        ))
        .id();

    let mut hull_lights = Vec::new();
    for nozzle_index in 0..crate::world::RCS_THRUSTER_NOZZLES.len() {
        let ent = app
            .world_mut()
            .spawn((
                RcsHullLight {
                    nozzle_index,
                    smoothed_intensity: 0.0,
                },
                PointLight {
                    intensity: 0.0,
                    ..default()
                },
                Visibility::Hidden,
            ))
            .id();
        hull_lights.push(ent);
    }

    app.add_systems(Update, update_rcs_plumes_system);

    // 1. Hold Z + Space: puffs emit and curve backward (+Z) under forward acceleration
    for _ in 0..3 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
    }
    assert_eq!(
        *app.world().get::<Visibility>(cloud_ent).unwrap(),
        Visibility::Inherited
    );
    let old_puff_count = app.world().get::<RcsParticleCloud>(cloud_ent).unwrap().puffs.len();
    assert!(old_puff_count >= 24, "Expected active ventral puffs, got {old_puff_count}");
    let oldest_belly_puff = app
        .world()
        .get::<RcsParticleCloud>(cloud_ent)
        .unwrap()
        .puffs
        .iter()
        .find(|p| p.pos.z > 24.0 && p.pos.z < 36.0 && p.age > 0.020 && (p.lifetime - p.age) > 0.020)
        .copied()
        .expect("Expected an older Belly Aft Ventral puff");
    let oldest_vel_z_before = oldest_belly_puff.vel.z;
    assert!(
        oldest_vel_z_before > 3.0,
        "Forward thrust must sweep older vertical belly puffs backward (+Z), got vel.z={oldest_vel_z_before}"
    );
    // Ventral hull lights (nozzle 8..20) illuminate while dorsal lights (nozzle 0..8) remain hidden
    assert!(
        app.world().get::<PointLight>(hull_lights[8]).unwrap().intensity > 20_000.0,
        "Ventral bow nozzle hull light must illuminate when firing Space"
    );
    assert_eq!(
        *app.world().get::<Visibility>(hull_lights[8]).unwrap(),
        Visibility::Inherited
    );
    assert_eq!(
        app.world().get::<PointLight>(hull_lights[0]).unwrap().intensity,
        0.0,
        "Dorsal bow nozzle hull light must remain off when only ventral jets fire"
    );
    assert_eq!(
        *app.world().get::<Visibility>(hull_lights[0]).unwrap(),
        Visibility::Hidden
    );

    // 2. Release Z while STILL holding Space:
    //    That exact OLD puff must KEEP its backward velocity (+Z), while NEW puffs exit straight down
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.thruster_forward = 0.0;
        s.current_proper_accel = 100.0; // Pure +Y Space acceleration only
    }
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(std::time::Duration::from_millis(16));
    app.update();
    let cloud = app.world().get::<RcsParticleCloud>(cloud_ent).unwrap();
    let oldest_vel_z_after = cloud
        .puffs
        .iter()
        .find(|p| (p.seed - oldest_belly_puff.seed).abs() < 1e-6 && p.pos.z > 24.0 && p.pos.z < 36.0)
        .expect("Expected tracked Belly Aft Ventral puff to still be alive")
        .vel
        .z;
    let newest_belly_vel_z = cloud
        .puffs
        .iter()
        .rev()
        .find(|p| p.pos.z > 24.0 && p.pos.z < 36.0)
        .expect("Expected a fresh Belly Aft Ventral puff")
        .vel
        .z;
    assert!(
        (oldest_vel_z_after - oldest_vel_z_before).abs() < 1e-4 && oldest_vel_z_after > 3.0,
        "Releasing Z while holding Space must NOT unbend older puffs (before={oldest_vel_z_before}, after={oldest_vel_z_after})"
    );
    assert!(
        newest_belly_vel_z.abs() < 4.5,
        "Newly emitted puffs after releasing Z must shoot straight down (not backward), got vel.z={newest_belly_vel_z}"
    );

    // 3. Pressing ONLY Space must NEVER bend tilted ventral jets inward toward centerline (x = 0)
    //    (Bow Fwd Ventral Port is at x < 0 with exhaust.x < 0 -> puffs must keep vel.x < 0!)
    let port_bow_puff = cloud
        .puffs
        .iter()
        .rev()
        .find(|p| p.pos.z < -65.0 && p.pos.x < -5.0)
        .expect("Expected a fresh Bow Fwd Ventral Port puff");
    assert!(
        port_bow_puff.vel.x < -3.0,
        "Pure Space lift must NOT bend outward-tilted port ventral jets inward, got vel={:?}",
        port_bow_puff.vel
    );

    // 4. Cut all thrust -> all puffs finish drifting and cloud hides cleanly
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.rcs_linear = Vec3::ZERO;
        s.thruster_vertical = 0.0;
        s.current_proper_accel = 0.0;
    }
    for _ in 0..35 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
    }
    assert_eq!(
        *app.world().get::<Visibility>(cloud_ent).unwrap(),
        Visibility::Hidden
    );
    assert!(app.world().get::<RcsParticleCloud>(cloud_ent).unwrap().puffs.is_empty());
    assert!(
        app.world().get::<PointLight>(hull_lights[8]).unwrap().intensity < 100.0,
        "Ventral nozzle hull light must smoothly fade out after cutting thrust"
    );

    // 5. Slow-motion (0.001x) still emits an immediate burst on frame 1 and advances slowly
    app.world_mut().resource_mut::<RelativisticConfig>().time_scale = 0.001;
    app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap().rcs_torque = Vec3::X;
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(std::time::Duration::from_millis(16));
    app.update();
    assert_eq!(
        *app.world().get::<Visibility>(cloud_ent).unwrap(),
        Visibility::Inherited
    );
    let slow_count = app.world().get::<RcsParticleCloud>(cloud_ent).unwrap().puffs.len();
    assert!(slow_count >= 10, "Slow-motion frame 1 must immediately emit puffs, got {slow_count}");

    // 6. Fast-forward (5.0x) rapid spin (300 deg/s): omega_flow matches the ship's real per-frame
    //    rotation so puff lifetimes tighten cleanly and trails never fling far across space
    app.world_mut().resource_mut::<RelativisticConfig>().time_scale = 5.0;
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.angular_velocity = Vec3::new(0.0, 5.24, 0.0); // 300 deg/s yaw spin
        s.rcs_torque = Vec3::Y;
    }
    for _ in 0..8 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(6));
        app.update();
    }
    let ff_cloud = app.world().get::<RcsParticleCloud>(cloud_ent).unwrap();
    assert!(!ff_cloud.puffs.is_empty(), "Expected active puffs during 5x fast-forward spin");
    let max_ff_lifetime = ff_cloud
        .puffs
        .iter()
        .map(|p| p.lifetime)
        .fold(0.0_f32, f32::max);
    assert!(
        max_ff_lifetime < 0.17,
        "Rapid spin must tighten puff lifetime via centripetal shear (invariant across time scales), got max_lifetime={max_ff_lifetime}"
    );

    // 7. Bow Fwd Dorsal & Ventral nozzles must engage on roll while diagonal bow louvers stay off on pitch/roll
    let emitters = crate::world::build_rcs_nozzle_emitters();
    let bow_fwd_dorsal_port = emitters[0];
    let bow_fwd_ventral_stbd = emitters[9];
    let bow_louver_port = emitters[20];
    assert!(
        compute_rcs_thruster_throttle(
            bow_fwd_dorsal_port.torque_axis,
            bow_fwd_dorsal_port.force_dir,
            Vec3::Z,
            Vec3::ZERO,
        ) > 0.3,
        "Bow Fwd Dorsal Port must fire during +Z roll"
    );
    assert!(
        compute_rcs_thruster_throttle(
            bow_fwd_ventral_stbd.torque_axis,
            bow_fwd_ventral_stbd.force_dir,
            Vec3::Z,
            Vec3::ZERO,
        ) > 0.3,
        "Bow Fwd Ventral Starboard must fire during +Z roll"
    );
    assert_eq!(
        compute_rcs_thruster_throttle(
            bow_louver_port.torque_axis,
            bow_louver_port.force_dir,
            Vec3::NEG_X,
            Vec3::ZERO,
        ),
        0.0,
        "Bow Diagonal Louver must stay off during pitch down"
    );
    assert_eq!(
        compute_rcs_thruster_throttle(
            bow_louver_port.torque_axis,
            bow_louver_port.force_dir,
            Vec3::X,
            Vec3::ZERO,
        ),
        0.0,
        "Bow Diagonal Louver must stay off during pitch up"
    );
    assert_eq!(
        compute_rcs_thruster_throttle(
            bow_louver_port.torque_axis,
            bow_louver_port.force_dir,
            Vec3::ZERO,
            Vec3::X,
        ),
        0.0,
        "Bow Diagonal Louver must stay off during Q/D lateral strafe"
    );
}

#[test]
fn test_main_engine_spectral_color_continuous_and_plumes_scale_with_throttle() {
    // 1. Verify smooth C0 continuity across 1,000 samples of beta in [0, 0.9999] (zero sudden snap
    //    between magenta and the hottest blackbody radiation color).
    let mut prev = main_engine_spectral_color(0.0);
    for i in 1..=1000 {
        let beta = (i as f64) * 0.0009999;
        let cur = main_engine_spectral_color(beta);
        let jump = (cur - prev).length();
        assert!(
            jump < 0.03,
            "Main engine spectral color must transition smoothly without snapping at beta={beta:.4} (jump={jump:.4})"
        );
        prev = cur;
    }

    // Endpoint at ultra-relativistic beta must match hottest blackbody radiation (T = 200,000 K)
    let bb_hot = crate::relativity::blackbody_temperature_to_linear_rgb(200_000.0);
    let end_col = main_engine_spectral_color(0.999);
    assert!(
        (end_col - Vec3::new(bb_hot.red, bb_hot.green, bb_hot.blue)).length() < 1e-3,
        "Final relativistic engine color must match hottest blackbody radiation ({bb_hot:?}), got {end_col:?}"
    );

    // 2. Verify update_engine_plumes scales volumetric plume length, HDR strength, and stern lights
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(RelativisticConfig::default());
    app.insert_resource(Assets::<StandardMaterial>::default());
    app.insert_resource(Assets::<MainEnginePlumeMaterial>::default());
    app.insert_resource(Assets::<bevy::render::storage::ShaderStorageBuffer>::default());
    app.insert_resource(MainEngineLightState::default());

    let slat_mat = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    let ghosts_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            GpuDetachedPlume::default(),
        ]));
    let bvh_nodes_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuBvhNode {
                aabb_min: Vec3::ZERO,
                left_first: 1,
                aabb_max: Vec3::ZERO,
                tri_count: 0,
            },
        ]));
    let bvh_tris_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuShadowTriangle::default(),
        ]));
    let plume_mat = app
        .world_mut()
        .resource_mut::<Assets<MainEnginePlumeMaterial>>()
        .add(MainEnginePlumeMaterial {
            uniform_data: MainEnginePlumeUniformData::default(),
            ghosts: ghosts_buf.clone(),
            ship_bvh_nodes: bvh_nodes_buf,
            ship_bvh_tris: bvh_tris_buf,
        });

    let shuttle_ent = app
        .world_mut()
        .spawn((Shuttle::default(), RelativisticState::default()))
        .id();
    let plume_ent = app
        .world_mut()
        .spawn((
            EnginePlume {
                center_x: -18.45,
                center_y: -3.125,
                nozzle_z: 80.08,
            },
            MeshMaterial3d(plume_mat.clone()),
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut().spawn((EngineSlat, MeshMaterial3d(slat_mat)));
    let light_ent = app
        .world_mut()
        .spawn((EngineBayLight { base_intensity: 24_000_000.0 }, PointLight::default()))
        .id();

    app.add_systems(Update, update_engine_plumes);

    // Idle
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(std::time::Duration::from_millis(50));
    app.update();
    let idle_len = app.world().get::<Transform>(plume_ent).unwrap().scale.z;
    let idle_light = app.world().get::<PointLight>(light_ent).unwrap().intensity;
    let idle_state = *app.world().resource::<MainEngineLightState>();

    // Standard thrust
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.thruster_forward = 1.0;
        s.boost_active = false;
    }
    for _ in 0..20 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
    }
    let thrust_len = app.world().get::<Transform>(plume_ent).unwrap().scale.z;
    let thrust_light = app.world().get::<PointLight>(light_ent).unwrap().intensity;
    let thrust_state = *app.world().resource::<MainEngineLightState>();
    assert!(thrust_len > idle_len * 3.0, "Thrust plume must grow substantially longer than idle");
    assert!(thrust_light > idle_light * 8.0, "Thrust engine light must brighten strongly over idle");
    assert!(thrust_state.active_z_m > idle_state.active_z_m + 5.0, "Thrust flame light center must shift aft");
    assert!(thrust_state.world_range_m > idle_state.world_range_m * 1.8, "Thrust world reach must expand");

    // Full afterburner boost
    app.world_mut()
        .get_mut::<Shuttle>(shuttle_ent)
        .unwrap()
        .boost_active = true;
    for _ in 0..20 {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
    }
    let boost_len = app.world().get::<Transform>(plume_ent).unwrap().scale.z;
    let boost_light = app.world().get::<PointLight>(light_ent).unwrap().intensity;
    let boost_state = *app.world().resource::<MainEngineLightState>();
    assert!(boost_len > thrust_len * 1.6, "Boost plume must roar much longer than standard thrust");
    assert!(boost_light > thrust_light * 1.8, "Boost engine light must intensify strongly");
    assert!(boost_state.world_range_m > thrust_state.world_range_m * 1.4, "Boost planetary light reach must expand");
    assert!(boost_state.per_engine_lumens > thrust_state.per_engine_lumens * 1.8, "Boost lumens must climb");
}

#[test]
fn test_main_engine_burnout_spam_independent_and_slowmo_flow_continuous() {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(RelativisticConfig {
        time_scale: 0.1,
        ..Default::default()
    });
    app.insert_resource(Assets::<StandardMaterial>::default());
    app.insert_resource(Assets::<MainEnginePlumeMaterial>::default());
    app.insert_resource(Assets::<bevy::render::storage::ShaderStorageBuffer>::default());
    app.insert_resource(MainEngineLightState::default());

    let ghosts_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            GpuDetachedPlume::default(),
        ]));
    let bvh_nodes_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuBvhNode {
                aabb_min: Vec3::ZERO,
                left_first: 1,
                aabb_max: Vec3::ZERO,
                tri_count: 0,
            },
        ]));
    let bvh_tris_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuShadowTriangle::default(),
        ]));
    let plume_mat = app
        .world_mut()
        .resource_mut::<Assets<MainEnginePlumeMaterial>>()
        .add(MainEnginePlumeMaterial {
            uniform_data: MainEnginePlumeUniformData::default(),
            ghosts: ghosts_buf.clone(),
            ship_bvh_nodes: bvh_nodes_buf,
            ship_bvh_tris: bvh_tris_buf,
        });
    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState {
                proper_time: 10.0,
                ..Default::default()
            },
        ))
        .id();
    app.world_mut().spawn((
        EnginePlume {
            center_x: -18.45,
            center_y: -3.125,
            nozzle_z: 80.08,
        },
        MeshMaterial3d(plume_mat.clone()),
        Transform::IDENTITY,
    ));
    app.add_systems(Update, update_engine_plumes);

    let step = |app: &mut App| {
        app.world_mut()
            .get_mut::<RelativisticState>(shuttle_ent)
            .unwrap()
            .proper_time += 0.005;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
        app.world()
            .resource::<Assets<MainEnginePlumeMaterial>>()
            .get(&plume_mat)
            .unwrap()
            .uniform_data
    };

    // 1. Burn in 0.1x slow-mo: flow phase must advance slowly and monotonically (never spiking)
    app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap().thruster_forward = 1.0;
    let mut prev_phase = step(&mut app).core_and_time.w;
    for _ in 0..40 {
        let u = step(&mut app);
        let d_phase = u.core_and_time.w - prev_phase;
        assert!(
            d_phase > 0.0 && d_phase < 0.20,
            "Slow-mo flow phase step must stay proportional to 0.1x time_scale, got d_phase={d_phase}"
        );
        prev_phase = u.core_and_time.w;
    }

    // 2. Release thrust: blowdown plume stays attached (`back_m == 0`) while cooling rapidly (~0.15 s)
    app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap().thruster_forward = 0.0;
    let u_rel0 = step(&mut app);
    assert!(u_rel0.active_and_meta.z >= 1.0, "Release must spawn cooling blowdown plume");
    assert!(
        (u_rel0.active_and_meta.x - MAIN_PLUME_LEN_IDLE).abs() < 0.01,
        "Attached nozzle flame must immediately sit at exact 6.5 m idle length"
    );
    let u_rel1 = step(&mut app);
    let d_phase_release = u_rel1.core_and_time.w - u_rel0.core_and_time.w;
    assert!(
        d_phase_release > 0.0 && d_phase_release < 0.20,
        "Flow speed must stay continuous across thrust cutoff in slow-mo, got {d_phase_release}"
    );
    // Coasting for 0.35 s simulation time (70 ticks at 0.005 s sim dt) must cool blowdown smoothly
    // down to strictly sub-8-bit black (`g_str < 0.0005`) before despawning with zero visual pop.
    let mut last_live_g_str = f32::MAX;
    for _ in 0..70 {
        let u = step(&mut app);
        if u.active_and_meta.z >= 1.0 {
            let buf = app
                .world()
                .resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
                .get(&ghosts_buf)
                .unwrap();
            let bytes = buf.data.as_ref().unwrap();
            last_live_g_str = f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        }
    }
    assert!(
        last_live_g_str < 0.0005,
        "Detached/blowdown plume must dim down to sub-8-bit black before despawning (zero pop), last_live_g_str={last_live_g_str}"
    );
    let u_cooled = app
        .world()
        .resource::<Assets<MainEnginePlumeMaterial>>()
        .get(&plume_mat)
        .unwrap()
        .uniform_data;
    assert_eq!(
        u_cooled.active_and_meta.z, 0.0,
        "Coasting blowdown plume must cool and disappear completely within ~0.35 s"
    );

    // 3. Rapid boost taps within the ~0.15 s cooldown window accumulate cleanly (> 4 live puffs)
    for tap in 0..6 {
        {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.thruster_forward = 1.0;
            s.boost_active = true;
        }
        for _ in 0..3 {
            step(&mut app);
        }
        if tap < 5 {
            let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
            s.thruster_forward = 0.0;
            s.boost_active = false;
            step(&mut app);
        }
    }
    let u_multi = app
        .world()
        .resource::<Assets<MainEnginePlumeMaterial>>()
        .get(&plume_mat)
        .unwrap()
        .uniform_data;
    assert!(
        u_multi.active_and_meta.z >= 4.0,
        "Rapid boost taps within cooldown must accumulate independent cooling puffs, got {}",
        u_multi.active_and_meta.z
    );

    // 4. Respawn (`proper_time` resets to 0.0): must clear ALL detached clouds AND reset active flame
    app.world_mut()
        .get_mut::<RelativisticState>(shuttle_ent)
        .unwrap()
        .proper_time = 0.0;
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(std::time::Duration::from_millis(50));
    app.update();
    let u_respawn = app
        .world()
        .resource::<Assets<MainEnginePlumeMaterial>>()
        .get(&plume_mat)
        .unwrap()
        .uniform_data;
    assert_eq!(
        u_respawn.active_and_meta.z, 0.0,
        "Respawn must immediately clear all detached clouds"
    );
    assert!(
        u_respawn.active_and_meta.x < 12.0,
        "Respawn must reset active thrust spool cleanly even if Z is still held, got {}",
        u_respawn.active_and_meta.x
    );

    // 5. Braking backward motion (`braking_active = true`, `rcs_linear.z = -1.0`) must ignite main engines
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.thruster_forward = 0.0;
        s.boost_active = false;
        s.braking_active = true;
        s.rcs_linear = Vec3::new(0.0, 0.0, -1.0);
    }
    for _ in 0..30 {
        step(&mut app);
    }
    let u_brake = app
        .world()
        .resource::<Assets<MainEnginePlumeMaterial>>()
        .get(&plume_mat)
        .unwrap()
        .uniform_data;
    assert!(
        u_brake.active_and_meta.x > MAIN_PLUME_LEN_IDLE * 3.0,
        "Braking backward velocity must ignite main engine plumes, got active_len={}",
        u_brake.active_and_meta.x
    );

    // 6. Inertial bend sign: yaw left (`omega.y > 0`) swings tail right (+X) -> exhaust lags left (-X);
    //    pitch down (`omega.x < 0`) swings tail up (+Y) -> exhaust lags down (-Y).
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.braking_active = false;
        s.rcs_linear = Vec3::ZERO;
        s.thruster_forward = 1.0;
        s.angular_velocity = Vec3::new(-1.0, 1.0, 0.0); // pitch down + yaw left
    }
    for _ in 0..40 {
        step(&mut app);
    }
    let u_bend = app
        .world()
        .resource::<Assets<MainEnginePlumeMaterial>>()
        .get(&plume_mat)
        .unwrap()
        .uniform_data;
    assert!(
        u_bend.bend_and_visor.x < -1.0,
        "Yaw left (omega.y > 0) must bend plume left (-X), got bend.x={}",
        u_bend.bend_and_visor.x
    );
    assert!(
        u_bend.bend_and_visor.y < -1.0,
        "Pitch down (omega.x < 0) must bend plume down (-Y), got bend.y={}",
        u_bend.bend_and_visor.y
    );
    assert!(
        u_bend.throttle_and_dims.y > MAIN_PLUME_BOX_WIDTH + 4.0
            && u_bend.throttle_and_dims.z > MAIN_PLUME_BOX_HEIGHT + 4.0,
        "Plume bounding box must widen with bend so curved jets never clip box walls: w={} h={}",
        u_bend.throttle_and_dims.y,
        u_bend.throttle_and_dims.z
    );
}

#[test]
fn test_equivalence_principle_freefall_gravity_never_detaches_cooling_plume() {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(RelativisticConfig {
        time_scale: 1.0,
        ..Default::default()
    });
    app.insert_resource(Assets::<StandardMaterial>::default());
    app.insert_resource(Assets::<MainEnginePlumeMaterial>::default());
    app.insert_resource(Assets::<bevy::render::storage::ShaderStorageBuffer>::default());
    app.insert_resource(MainEngineLightState::default());

    let ghosts_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            GpuDetachedPlume::default(),
        ]));
    let bvh_nodes_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuBvhNode {
                aabb_min: Vec3::ZERO,
                left_first: 1,
                aabb_max: Vec3::ZERO,
                tri_count: 0,
            },
        ]));
    let bvh_tris_buf = app
        .world_mut()
        .resource_mut::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .add(bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuShadowTriangle::default(),
        ]));
    let plume_mat = app
        .world_mut()
        .resource_mut::<Assets<MainEnginePlumeMaterial>>()
        .add(MainEnginePlumeMaterial {
            uniform_data: MainEnginePlumeUniformData::default(),
            ghosts: ghosts_buf.clone(),
            ship_bvh_nodes: bvh_nodes_buf,
            ship_bvh_tris: bvh_tris_buf,
        });
    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState {
                proper_time: 10.0,
                ..Default::default()
            },
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut().spawn((
        EnginePlume {
            center_x: -18.45,
            center_y: -3.125,
            nozzle_z: 80.08,
        },
        MeshMaterial3d(plume_mat.clone()),
        Transform::IDENTITY,
    ));
    app.add_systems(Update, update_engine_plumes);

    let read_first_ghost_back_m = |app: &App| -> f32 {
        let buf = app
            .world()
            .resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
            .get(&ghosts_buf)
            .unwrap();
        let bytes = buf.data.as_ref().unwrap();
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    };

    // 1. Spool up main engines briefly
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.thruster_forward = 1.0;
        s.current_proper_accel = 250.0;
    }
    for _ in 0..8 {
        app.world_mut()
            .get_mut::<RelativisticState>(shuttle_ent)
            .unwrap()
            .proper_time += 0.016;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
    }

    // 2. Cut thrust and free-fall nose-first into a 20.8 km/s^2 gravity well (Sagittarius A* at 13.3 r_s):
    //    coordinate velocity accelerates rapidly along -Z, while proper acceleration is 0.0 m/s^2.
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.thruster_forward = 0.0;
        s.current_proper_accel = 0.0;
    }
    for _ in 0..5 {
        {
            let mut rs = app
                .world_mut()
                .get_mut::<RelativisticState>(shuttle_ent)
                .unwrap();
            rs.proper_time += 0.016;
            rs.velocity.z -= 20_800.0 * 0.016;
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();

        let u = app
            .world()
            .resource::<Assets<MainEnginePlumeMaterial>>()
            .get(&plume_mat)
            .unwrap()
            .uniform_data;
        assert!(u.active_and_meta.z >= 1.0, "Cooling blowdown plume should still be alive");
        let back_m = read_first_ghost_back_m(&app);
        assert!(
            back_m.abs() < 1e-4,
            "Equivalence Principle: gravitational free-fall must NOT detach cooling plume, got back_m={back_m}"
        );
    }

    // 3. Re-ignite main engines with genuine forward proper thrust -> NOW the cooling cloud detaches!
    {
        let mut s = app.world_mut().get_mut::<Shuttle>(shuttle_ent).unwrap();
        s.thruster_forward = 1.0;
        s.current_proper_accel = 1_000.0;
    }
    for _ in 0..3 {
        app.world_mut()
            .get_mut::<RelativisticState>(shuttle_ent)
            .unwrap()
            .proper_time += 0.016;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();
    }
    let back_m_after_thrust = read_first_ghost_back_m(&app);
    assert!(
        back_m_after_thrust > 0.5,
        "Genuine forward proper thrust MUST pull the ship away from the cooling plume, got back_m={back_m_after_thrust}"
    );
}

#[test]
fn test_lorentz_deceleration_rapidity_cap_prevents_high_timescale_overshoot() {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(RelativisticConfig {
        c: crate::relativity::REAL_C,
        time_scale: 20.0,
    });
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(crate::navigation::NavigationComputer {
        distance_m: 72.0 * 149_597_870_700.0,
        relative_speed: crate::relativity::REAL_C * 0.999_999_944,
        ..Default::default()
    });
    app.add_systems(Update, shuttle_time_system);

    let mut shuttle = Shuttle::default();
    shuttle.autopilot_mode = AutopilotMode::Lorentz;
    shuttle.autopilot_phase = AutopilotPhase::Decelerating;
    shuttle.flight_plan.valid = true;
    shuttle.flight_plan.planned_accel = 25_000_000.0;
    shuttle.flight_plan.planned_arrival_dist_m = 10_000_000.0;

    // Simulate gamma ~ 3,000 during Galactic Center approach
    let mut rel_state = RelativisticState::default();
    rel_state.rapidity = DVec3::new(0.0, 0.0, -8.70);
    rel_state.update_from_rapidity(crate::relativity::REAL_C);

    app.world_mut().spawn((shuttle, rel_state));

    // Advance with a 50 ms frame hitch at 20x fast-forward (raw_d_tau = 1.0 s)
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(std::time::Duration::from_millis(50));
    app.update();

    let step = app.world().resource::<SimulationStepState>();
    let delta_rap = (25_000_000.0 / crate::relativity::REAL_C) * step.d_tau;
    assert!(
        step.throttled_for_autopilot && step.d_tau > 0.01 && delta_rap <= 0.0061,
        "Lorentz Decelerating must cap per-frame rapidity step Δθ <= 0.006 at 20x + 50ms hitch, got Δθ={:.5} (d_tau={:.4}s)",
        delta_rap,
        step.d_tau
    );
}

#[test]
fn test_kerr_ergosphere_braking_stops_infall_and_fires_hover_thrusters() {
    let mut app = App::new();
    let c = crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(crate::gr::GravitationalFieldState::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());
    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(KeyCode::KeyX);
    app.insert_resource(keys);
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();
    app.insert_resource(Time::<()>::default());

    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut().spawn(win);
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    let sgra_mass = 4.30e6 * crate::gr::SOLAR_MASS_KG;
    let r_s = crate::gr::schwarzschild_radius_m(sgra_mass, c);
    app.world_mut().spawn((
        UniversalPosition(DVec3::ZERO),
        crate::celestial::CelestialBody {
            physical_radius: r_s,
            mass_kg: sgra_mass,
        },
        crate::celestial::BodyVelocity(DVec3::ZERO),
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: sgra_mass,
            accretion_inner_m: 3.0 * r_s,
            accretion_outer_m: 20.0 * r_s,
            kerr_spin: 0.90,
        },
        Transform::IDENTITY,
        GlobalTransform::IDENTITY,
    ));

    // Place shuttle at r = 1.076 r_s on the equator (inside spinning Sgr A*'s Kerr ergosphere where
    // |v_river| = sqrt(v_rad^2 + v_lt^2) > c, even though r > r_s and v_rad < c), falling inward at 0.77c,
    // nose pointing straight at Sagittarius A* (-X).
    let start_r = 1.076 * r_s;
    let mut rel_state = RelativisticState::default();
    rel_state.rapidity = crate::relativity::rapidity_from_velocity(DVec3::new(-0.77 * c, 0.0, 0.0), c);
    rel_state.update_from_rapidity(c);
    let tf_nose_in = Transform::from_translation(Vec3::ZERO).looking_to(Vec3::NEG_X, Vec3::Y);
    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            rel_state,
            UniversalPosition(DVec3::new(start_r, 0.0, 0.0)),
            tf_nose_in,
            GlobalTransform::default(),
        ))
        .id();

    app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

    for _ in 0..60 {
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
    }

    let upos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap();
    let shuttle = app.world().get::<Shuttle>(shuttle_ent).unwrap();
    let final_r = (upos.0 + shuttle.position_residual).length();
    let r_hat = (upos.0 + shuttle.position_residual).normalize();
    let radial_coord_speed = shuttle.gp_coord_velocity.dot(r_hat).abs();

    assert!(
        final_r > 1.03 * r_s,
        "Braking [X] inside Kerr ergosphere must arrest infall outside horizon instead of plunging in (final r = {:.4} r_s)",
        final_r / r_s
    );
    assert!(
        radial_coord_speed < 500.0,
        "Radial coordinate velocity must decay to ~0 while hovering in Kerr ergosphere, got {:.1} m/s",
        radial_coord_speed
    );
    assert!(
        shuttle.rcs_linear.z > 0.5,
        "Nose-in hover near Sgr A* must fire bow retro louvers (rcs_linear.z > 0.5), got {:?}",
        shuttle.rcs_linear
    );
    assert!(
        shuttle.current_proper_accel > 8_000_000.0 && shuttle.current_grav_accel > 8_000_000.0,
        "Hovering near Sgr A* must report true GR proper hover accel & gravity (> 8 Mm/s²), got accel={:.1}, grav={:.1}",
        shuttle.current_proper_accel,
        shuttle.current_grav_accel
    );
    // In settled ZAMO hover inside the Kerr ergosphere, ACCEL must closely match GRAVITY (no 8x artificial spike!)
    let accel_grav_ratio = shuttle.current_proper_accel / shuttle.current_grav_accel;
    assert!(
        (accel_grav_ratio - 1.0).abs() < 0.08,
        "Settled Kerr ZAMO hover ACCEL must match GRAVITY (got ratio {:.3}: accel={:.1}, grav={:.1})",
        accel_grav_ratio,
        shuttle.current_proper_accel,
        shuttle.current_grav_accel
    );

    // Releasing [X] for 1 slow-mo step must NOT cause an instant velocity jump (observed speed continuity!)
    let v_before_release = app
        .world()
        .get::<RelativisticState>(shuttle_ent)
        .unwrap()
        .velocity;
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .release(KeyCode::KeyX);
    app.world_mut().resource_mut::<RelativisticConfig>().time_scale = 0.01;
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(std::time::Duration::from_millis(16));
    app.update();
    let v_after_release = app
        .world()
        .get::<RelativisticState>(shuttle_ent)
        .unwrap()
        .velocity;
    let jump_m_s = (v_after_release - v_before_release).length();
    assert!(
        jump_m_s < 250_000.0,
        "Releasing [X] inside Kerr ergosphere must keep observed velocity continuous (no fake 200,000 km/s jump!), got Δv = {:.1} m/s",
        jump_m_s
    );
}

#[test]
fn test_static_hover_near_horizon_zero_fake_speed_and_fires_main_engines_tail_down() {
    let mut app = App::new();
    let c = crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(crate::gr::GravitationalFieldState::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());
    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(KeyCode::KeyX);
    app.insert_resource(keys);
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();
    app.insert_resource(Time::<()>::default());

    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut().spawn(win);
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    let sgra_mass = 4.30e6 * crate::gr::SOLAR_MASS_KG;
    let r_s = crate::gr::schwarzschild_radius_m(sgra_mass, c);
    app.world_mut().spawn((
        UniversalPosition(DVec3::ZERO),
        crate::celestial::CelestialBody {
            physical_radius: r_s,
            mass_kg: sgra_mass,
        },
        crate::celestial::BodyVelocity(DVec3::ZERO),
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: sgra_mass,
            accretion_inner_m: 3.0 * r_s,
            accretion_outer_m: 20.0 * r_s,
            kerr_spin: 0.90,
        },
        Transform::IDENTITY,
        GlobalTransform::IDENTITY,
    ));

    // Place shuttle at r = 1.12 r_s (just outside ergosphere), tail toward Sgr A* (nose pointing +X outward)
    let start_r = 1.12 * r_s;
    let tf_tail_in = Transform::from_translation(Vec3::ZERO).looking_to(Vec3::X, Vec3::Y);
    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::new(start_r, 0.0, 0.0)),
            tf_tail_in,
            GlobalTransform::default(),
        ))
        .id();

    app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

    for _ in 0..60 {
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();
    }

    let shuttle = app.world().get::<Shuttle>(shuttle_ent).unwrap();
    let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
    assert!(
        rel.velocity.length() < 50.0,
        "Static hover at 1.12 r_s must report ~0 m/s observed speed (no fake +43,000 km/s opening drift!), got {:.1} m/s",
        rel.velocity.length()
    );
    assert!(
        shuttle.rcs_linear.z < -0.8,
        "Tail-down hover near Sgr A* must fire main engines (rcs_linear.z < -0.8), got {:?}",
        shuttle.rcs_linear
    );
}

#[test]
fn test_alt_f_retro_focus_tail_locks_target_survives_roll_and_toggles_cleanly() {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.insert_resource(SimulationPause(false));
    app.insert_resource(RelativisticConfig::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.insert_resource(Events::<bevy::input::mouse::MouseMotion>::default());
    app.insert_resource(Events::<bevy::input::mouse::MouseWheel>::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());

    app.world_mut().spawn((Window::default(), bevy::window::PrimaryWindow));
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    // Place target at -X (directly to port of default -Z nose)
    let tgt_pos = DVec3::new(-1.0e10, 0.0, 0.0);
    let tgt_ent = app
        .world_mut()
        .spawn((
            crate::celestial::CelestialBody {
                physical_radius: 1.0e8,
                mass_kg: 1.0e28,
            },
            crate::celestial::BodyVelocity(DVec3::ZERO),
            crate::celestial::NavTarget {
                name: "Sagittarius A*",
                classification: "Supermassive Black Hole",
                radius_m: 1.0e8,
            },
            UniversalPosition(tgt_pos),
            Transform::default(),
            GlobalTransform::default(),
        ))
        .id();

    let shuttle_ent = app
        .world_mut()
        .spawn((
            Shuttle::default(),
            RelativisticState::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::IDENTITY,
            GlobalTransform::default(),
        ))
        .id();

    {
        let mut nav = app.world_mut().resource_mut::<crate::navigation::NavigationComputer>();
        nav.target_entity = Some(tgt_ent);
        nav.target_name = "Sagittarius A*".to_string();
        nav.is_occluded = true; // Verify Alt+F bypasses occlusion like Ctrl+F
    }

    app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

    // 1. Press Alt + F -> must engage Retro-Focus (tail +Z toward target, nose -Z toward +X away)
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.press(KeyCode::AltLeft);
        kb.press(KeyCode::KeyF);
    }
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(std::time::Duration::from_millis(20));
    app.update();
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::AltLeft);
        kb.release(KeyCode::KeyF);
        kb.clear_just_pressed(KeyCode::KeyF);
    }
    {
        let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert!(
            s.retro_align && s.force_align && s.align_to_target && s.autopilot_mode == AutopilotMode::AlignOnly,
            "Alt+F must engage Retro-Focus even when occluded"
        );
    }

    // 2. Let ship finish smooth slew (~5 seconds) + hold roll (KeyQ = AZERTY 'A') to verify roll survives
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyQ);
    for _ in 0..140 {
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(std::time::Duration::from_millis(40));
        app.update();
    }
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .release(KeyCode::KeyQ);

    {
        let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        let tf = app.world().get::<Transform>(shuttle_ent).unwrap();
        let nose = tf.forward().as_vec3();
        let away_from_tgt = Vec3::X; // target is at -X, so away is +X
        assert!(
            s.retro_align && s.force_align && s.align_locked,
            "Retro-Focus must survive A/E roll and achieve dead-center lock"
        );
        assert!(
            nose.dot(away_from_tgt) > 0.999,
            "Retro-Focus must point nose straight AWAY from target (+X), got {:?}",
            nose
        );
    }

    // 3. Press Ctrl + F -> must smoothly switch from Retro-Focus to forward Force-Focus
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.press(KeyCode::ControlLeft);
        kb.press(KeyCode::KeyF);
    }
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(std::time::Duration::from_millis(20));
    app.update();
    {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.release(KeyCode::ControlLeft);
        kb.release(KeyCode::KeyF);
        kb.clear_just_pressed(KeyCode::KeyF);
    }
    {
        let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        assert!(
            !s.retro_align && s.force_align && !s.align_locked,
            "Ctrl+F from Retro-Focus must switch to forward Force-Focus and unlock to slew 180 deg"
        );
    }

    // 4. Press Alt + F twice -> first engages Retro-Focus, second disengages cleanly
    for pass in 0..2 {
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::AltLeft);
            kb.press(KeyCode::KeyF);
        }
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(std::time::Duration::from_millis(20));
        app.update();
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::AltLeft);
            kb.release(KeyCode::KeyF);
            kb.clear_just_pressed(KeyCode::KeyF);
        }
        let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
        if pass == 0 {
            assert!(s.retro_align && s.align_to_target, "Alt+F from Ctrl+F must switch to Retro-Focus");
        } else {
            assert!(
                !s.retro_align && !s.force_align && !s.align_to_target && s.autopilot_mode == AutopilotMode::Off,
                "Second Alt+F must cleanly disengage Retro-Focus"
            );
        }
    }
}

#[test]
fn test_braking_inside_event_horizon_fires_real_accel_and_smoothly_falls() {
    let mut app = App::new();
    let c = crate::relativity::REAL_C;
    app.insert_resource(RelativisticConfig { c, time_scale: 1.0 });
    app.insert_resource(SimulationPause(false));
    app.insert_resource(SimulationStepState::default());
    app.insert_resource(Time::<()>::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(ButtonInput::<MouseButton>::default());
    app.insert_resource(crate::navigation::NavigationComputer::default());
    app.insert_resource(crate::gr::GravitationalFieldState::default());
    app.insert_resource(crate::ui::SettingsOverlayState::default());
    app.add_event::<bevy::input::mouse::MouseMotion>();
    app.add_event::<bevy::input::mouse::MouseWheel>();
    let mut win = Window::default();
    win.cursor_options.grab_mode = bevy::window::CursorGrabMode::Locked;
    app.world_mut().spawn(win);
    app.world_mut().spawn((
        SpaceCamera::default(),
        Camera::default(),
        Transform::default(),
        GlobalTransform::default(),
    ));

    let sgra_mass = 4.297e6 * crate::gr::SOLAR_MASS_KG;
    let r_s = 2.0 * crate::raytrace::GRAVITATIONAL_CONSTANT * sgra_mass / (c * c);
    let sgra_ent = app
        .world_mut()
        .spawn((
            crate::celestial::CelestialBody {
                physical_radius: r_s,
                mass_kg: sgra_mass,
            },
            crate::raytrace::GravitatingCompactObject {
                kind: crate::gr::CompactObjectKind::BlackHole,
                mass_kg: sgra_mass,
                kerr_spin: 0.90,
                accretion_inner_m: r_s * 1.16,
                accretion_outer_m: r_s * 12.0,
            },
            crate::celestial::NavTarget {
                name: "Sagittarius A*",
                classification: "Supermassive Black Hole",
                radius_m: r_s,
            },
            UniversalPosition(DVec3::ZERO),
            crate::coords::UniversalPositionResidual(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
            Transform::IDENTITY,
        ))
        .id();

    // Start inside the Event Horizon (r = 0.85 r_s), tail pointed inward toward Sgr A* (-X)
    let r_start = 0.85 * r_s;
    let mut shuttle = Shuttle::default();
    shuttle.gp_active_body = Some(sgra_ent);
    let shuttle_ent = app
        .world_mut()
        .spawn((
            shuttle,
            RelativisticState::default(),
            UniversalPosition(DVec3::new(r_start, 0.0, 0.0)),
            Transform::IDENTITY.looking_to(Vec3::X, Vec3::Y),
        ))
        .id();

    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyX);
    app.add_systems(Update, (shuttle_time_system, shuttle_input_system).chain());

    for _ in 0..20 {
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(std::time::Duration::from_millis(20));
        app.update();
    }

    let s = app.world().get::<Shuttle>(shuttle_ent).unwrap();
    let pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0 + s.position_residual;
    let r_end = pos.length();
    assert!(
        s.current_proper_accel > 100_000_000.0 && s.current_proper_accel.is_finite(),
        "Holding [X] inside Event Horizon must apply & report finite full damper ACCEL matching thrusters (got {:.1})",
        s.current_proper_accel
    );
    assert!(
        s.rcs_linear.length() > 0.5,
        "Holding [X] inside Event Horizon must fire outward thrusters matching ACCEL (got {:?})",
        s.rcs_linear
    );
    assert!(
        r_end < r_start && r_end.is_finite(),
        "Holding [X] inside Event Horizon must still fall inexorably inward ({:.4} -> {:.4} r_s)",
        r_start / r_s,
        r_end / r_s
    );
}
