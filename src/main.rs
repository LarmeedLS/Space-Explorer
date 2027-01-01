#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod atmosphere;
mod bvh;
mod camera;
mod celestial;
mod constellations;
mod coords;
mod debug_collisions;
mod ephemeris;
mod flight;
mod gr;
mod lighting;
mod navigation;
mod perf;
mod radar;
mod raytrace;
mod relativity;
mod self_test;
mod stars;
mod ui;
mod updater;
mod world;

use bevy::core_pipeline::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
use bevy::core_pipeline::fxaa::Fxaa;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::log::{BoxedLayer, LogPlugin};
use bevy::prelude::*;
use bevy::render::settings::{PowerPreference, RenderCreation, WgpuSettings};
use bevy::render::RenderPlugin;
use bevy::window::{
    CursorGrabMode, Monitor, MonitorSelection, PresentMode, PrimaryMonitor, PrimaryWindow,
    WindowMode, WindowPosition,
};
use bevy::winit::WinitWindows;

use camera::{
    app_exit_system, camera_follow_system, camera_toggle_system, canopy_visor_camera_system,
    cursor_grab_system, ShipOverlayCamera, SpaceCamera,
};
use celestial::{
    axial_rotation_system, canopy_visor_input_system, celestial_optics_system,
    configure_celestial_model_materials_system, earth_optics_system,
    gpu_texture_quality_init_system, planet_distance_texture_streaming_system, planet_orbit_system,
    satellite_orbit_system, texture_quality_input_system, texture_quality_scaling_system,
    CanopyVisorState, DynamicTextureStreamingConfig, PlanetTextureRamCache, TextureQualityConfig,
};
use coords::floating_origin_system;
use flight::{
    fps_tracking_system, pause_toggle_system, shuttle_input_system, shuttle_time_system,
    update_engine_plumes, update_rcs_plumes_system, vsync_toggle_system, FpsTracker,
    SimulationPause, SimulationStepState,
};
use navigation::{
    navigation_targeting_system, setup_navigation_ui, update_navigation_reticle_system,
    update_singularity_marker_system, update_target_screen_position_system, NavigationComputer,
};
use radar::update_orbital_radar_system;
use relativity::{relativistic_config_system, RelativisticConfig, RelativisticOpticsConfig};
use stars::{
    star_catalog_lensing_rebucket_system, starfield_tracking_system, unified_sky_update_system,
};
use ui::{
    canopy_visor_ui_system, crosshair_hover_system, fade_startup_credits_toast_system,
    hud_display_input_system, hud_display_update_system, settings_overlay_input_system,
    settings_overlay_interaction_system, setup_loading_screen, setup_ui, setup_update_prompt_ui,
    ship_flashlight_ui_system, target_rolling_button_system, update_autopilot_banner_system,
    update_loading_screen_system, update_prompt_ui_system, update_relativistic_gauges_system,
    update_settings_overlay_system, update_ui_system, HudDisplayState, SettingsOverlayState,
    StartupLoadingTracker,
};
use world::{
    canopy_visor_glass_system, configure_ship_materials_system, pulse_beacons_system,
    pulse_runway_lights_system, rotate_landmarks_system, ship_flashlight_input_system,
    ship_flashlight_update_system, spawn_world, sun_light_tracking_system,
    sync_ship_shadow_mode_system, update_ship_shadow_cascades_system, ShipFlashlightState,
    ShipShadowSettings,
};

#[derive(Resource, Default)]
struct ActiveLogFilePath(Option<std::path::PathBuf>);

/// On Windows release builds (`windows_subsystem = "windows"`), double-clicking the executable
/// will not spawn a console window. When launched from CMD, PowerShell, or Windows Terminal,
/// attaching to the parent console restores live terminal log output automatically.
#[cfg(windows)]
fn attach_parent_console_if_present() {
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    // SAFETY: Standard Win32 kernel32 call. Returns 0 cleanly when there is no parent console
    // (e.g. launched from Explorer or a Start Menu shortcut), leaving redirected pipes intact.
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

/// Computes candidate file paths for the session log file in priority order.
/// Returns an empty list if file logging is explicitly disabled via `SPACE_LOG_FILE=off`.
fn resolve_log_file_candidates(
    env_override: Option<&str>,
    is_cargo_run: bool,
    exe_dir: Option<&std::path::Path>,
    temp_dir: &std::path::Path,
) -> Vec<std::path::PathBuf> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed == "0"
        {
            return Vec::new();
        }
        if !trimmed.is_empty() {
            return vec![std::path::PathBuf::from(trimmed)];
        }
    }

    let mut candidates = Vec::with_capacity(2);
    if !is_cargo_run {
        if let Some(dir) = exe_dir {
            candidates.push(dir.join("space_explorer.log"));
        }
    }
    candidates.push(temp_dir.join("space_explorer.log"));
    candidates
}

fn open_session_log_file() -> Option<(std::path::PathBuf, std::fs::File)> {
    let env_override = std::env::var("SPACE_LOG_FILE").ok();
    let is_cargo_run = std::env::var_os("CARGO_MANIFEST_DIR").is_some();
    let exe_path = std::env::current_exe().ok();
    let exe_dir = exe_path.as_deref().and_then(|p| p.parent());
    let temp_dir = std::env::temp_dir();

    let candidates = resolve_log_file_candidates(
        env_override.as_deref(),
        is_cargo_run,
        exe_dir,
        &temp_dir,
    );

    for path in candidates {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Ok(file) = std::fs::File::create(&path) {
            return Some((path, file));
        }
    }
    None
}

fn file_log_layer(app: &mut App) -> Option<BoxedLayer> {
    let (path, file) = open_session_log_file()?;
    app.insert_resource(ActiveLogFilePath(Some(path)));
    Some(Box::new(
        bevy::log::tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(file)),
    ))
}

fn log_session_file_path_system(log_path: Option<Res<ActiveLogFilePath>>) {
    if let Some(Some(path)) = log_path.as_ref().map(|r| r.0.as_ref()) {
        info!("Session log file: {}", path.display());
    }
}

fn main() {
    #[cfg(windows)]
    attach_parent_console_if_present();

    // If launched directly without cargo run or BEVY_ASSET_ROOT, check if ./assets exists in the current working directory
    if std::env::var("BEVY_ASSET_ROOT").is_err() && std::env::var("CARGO_MANIFEST_DIR").is_err() {
        if std::path::Path::new("assets").is_dir() {
            std::env::set_var("BEVY_ASSET_ROOT", ".");
        }
    }

    let self_test_cfg = self_test::SelfTestConfig::from_env_and_args();
    let collision_debug_cfg = debug_collisions::CollisionDebugConfig::from_env_and_args();
    let self_test_enabled = self_test_cfg.enabled;
    let headless_gpu = self_test_enabled && !self_test_cfg.visible;
    let initial_present_mode = if self_test_enabled {
        PresentMode::AutoNoVsync
    } else {
        PresentMode::AutoVsync
    };
    let initial_resolution = if self_test_enabled {
        (1280.0_f32, 720.0_f32)
    } else {
        (1600.0_f32, 900.0_f32)
    };

    let mut app = App::new();
    if headless_gpu {
        // Truly windowless real-GPU mode (works identically on Wayland, X11, Windows & CI):
        // disables WinitPlugin so zero OS window is ever created, drives frames via
        // ScheduleRunnerPlugin, and renders Camera 0 + Camera 1 onto a real 1280x720 Vulkan
        // off-screen RenderTarget::Image.
        app.add_plugins((
            DefaultPlugins
                .set(LogPlugin {
                    custom_layer: file_log_layer,
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: bevy::window::ExitCondition::DontExit,
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: RenderCreation::Automatic(WgpuSettings {
                        power_preference: PowerPreference::HighPerformance,
                        ..default()
                    }),
                    ..default()
                })
                .disable::<bevy::winit::WinitPlugin>(),
            bevy::app::ScheduleRunnerPlugin::run_loop(std::time::Duration::ZERO),
        ));
    } else {
        // Standard windowed/fullscreen mode (or `--self-test --self-test-visible`)
        app.add_plugins(
            DefaultPlugins
                .set(LogPlugin {
                    custom_layer: file_log_layer,
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Space-Explorer".into(),
                        name: Some("space-explorer".into()),
                        mode: WindowMode::Windowed,
                        resolution: initial_resolution.into(),
                        position: WindowPosition::Automatic,
                        present_mode: initial_present_mode,
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: RenderCreation::Automatic(WgpuSettings {
                        power_preference: PowerPreference::HighPerformance,
                        ..default()
                    }),
                    ..default()
                }),
        );
    }

    app
        // Shared Special/General Relativity WGSL Libraries (`space_explorer::spectral`, `space_explorer::relativity_ray`)
        .add_plugins(crate::relativity::RelativisticShadersPlugin)
        // Custom GPU Unified Relativistic Sky, Geodesic & Ray-Traced Celestial Material Plugins
        // (`prepass_enabled: false` + `shadows_enabled: false`: zero lights cast shadows & no prepass is used,
        // avoiding unused per-frame render-phase extraction & pipeline hooks)
        .add_plugins(MaterialPlugin::<crate::stars::UnifiedSkyFlatMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::stars::UnifiedSkyCurvedMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::stars::RelativisticStarMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::SolarPhotosphereMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::SolarCoronaMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::AtmosphereShellMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::RelativisticPlanetMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::RelativisticRingMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::EarthSurfaceMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::celestial::EarthCloudsMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .add_plugins(MaterialPlugin::<crate::bvh::BvhMeshRaytraceMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        // Per-pixel GPU ray-traced relativistic sky, star catalog, CMB & planetshine reflections on the shuttle hull
        .add_plugins(MaterialPlugin::<crate::lighting::ShipRelativisticSkyMaterial> {
            prepass_enabled: false,
            shadows_enabled: true,
            ..default()
        })
        // Volumetric turbulent gas/plasma RCS attitude-control thruster plumes
        .add_plugins(MaterialPlugin::<crate::flight::RcsPlumeMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        // Volumetric 3D ray-marched main-engine fire & plasma plumes
        .add_plugins(MaterialPlugin::<crate::flight::MainEnginePlumeMaterial> {
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .init_resource::<crate::flight::MainEngineLightState>()
        // General Relativity gravitational time dilation, tidal gradient, and wormhole portal state
        .init_resource::<crate::gr::GravitationalFieldState>()
        .init_resource::<crate::gr::WormholeTraversalCooldown>()
        // Lightweight FPS & hardware resource benchmark telemetry (`/tmp/space-perf.txt`)
        .init_resource::<crate::perf::PerfTelemetryState>()
        .init_resource::<crate::perf::RenderPerfDiagnostics>()
        // Precomputed physically-based Bruneton/Hillaire atmosphere LUT bank (~432 KB VRAM total)
        .init_resource::<crate::atmosphere::AtmosphereLutBank>()
        .init_resource::<crate::relativity::PlanckSpectralLut>()
        // Compact 2048px shadow map for single-cascade real local shadows on ship hull & stations (~8 MB VRAM)
        .insert_resource(bevy::pbr::DirectionalLightShadowMap { size: 2048 })
        // Space vacuum background color
        .insert_resource(ClearColor(Color::srgb(0.005, 0.007, 0.015)))
        // Subtle cosmos starlight ambient light
        .insert_resource(AmbientLight {
            color: Color::srgb(0.35, 0.45, 0.65),
            brightness: 4.0,
        })
        // Relativistic physics configuration
        .insert_resource(RelativisticConfig::default())
        // Relativistic optical shaders & visual deformation configuration
        .insert_resource(RelativisticOpticsConfig::default())
        // Offline real-world UTC / J2000 ephemeris epoch captured from local OS clock
        .init_resource::<ephemeris::RealTimeEpoch>()
        // Simulation pause state
        .insert_resource(SimulationPause::default())
        // Synchronized per-frame proper/coordinate step state for time_scale-independent autopilot
        .init_resource::<SimulationStepState>()
        // Frame rate and performance tracker
        .insert_resource(FpsTracker::default())
        // Navigation and target tracking computer
        .insert_resource(NavigationComputer::default())
        // Optical canopy visor and solar filter mode state
        .insert_resource(CanopyVisorState::default())
        // Cockpit MFD settings & help overlay modal state
        .insert_resource(SettingsOverlayState::default())
        // Hardware-adaptive & user-toggleable ship self-shadow quality (Ray-Traced BVH vs Raster)
        .init_resource::<ShipShadowSettings>()
        // Active HUD display mode (Full / Minimal / Hidden)
        .insert_resource(HudDisplayState::default())
        // Bow floodlights / searchlights state (Off / Flood / HighBeam)
        .insert_resource(ShipFlashlightState::default())
        // Audio and music settings (master volume and mute state)
        .insert_resource(AudioSettings::default())
        // Dynamic GPU adapter texture quality scaling & resolution cap
        .init_resource::<TextureQualityConfig>()
        // Dynamic distance-based planetary texture streaming / VRAM LOD
        .init_resource::<DynamicTextureStreamingConfig>()
        // In-memory CPU texture pyramid cache (auto-enabled on >= 24GB RAM)
        .init_resource::<PlanetTextureRamCache>()
        // Startup asset loading tracker & cinematic loading screen state
        .insert_resource(StartupLoadingTracker {
            min_display_time: if self_test_enabled { 0.0 } else { 0.40 },
            ..default()
        })
        // Real-GPU automated windowless self-test configuration (`--self-test` / `./run.sh self-test`)
        .insert_resource(self_test_cfg)
        .init_resource::<self_test::SelfTestRuntime>()
        // Auto-fullscreen initialization state
        .init_resource::<StartupFullscreenState>()
        // Background GitHub Release update checker & confirmation panel state
        .init_resource::<updater::UpdateCheckState>()
        // Optional 3D Constellation Lines & Famous Star Labels overlay ([U] to cycle)
        .init_resource::<constellations::ConstellationOverlayState>()
        .init_gizmo_group::<constellations::ConstellationGizmoGroup>()
        // Opt-in 3D Collision & Physical Boundary Debug Wireframes (`--debug-collisions` / [F10])
        .insert_resource(collision_debug_cfg)
        .init_gizmo_group::<debug_collisions::CollisionDebugGizmoGroup>()
        // Startup systems
        .add_systems(
            Startup,
            (
                log_session_file_path_system,
                updater::start_background_update_check_system,
                setup_window_cursor,
                set_window_icon_system,
                spawn_world,
                setup_ui,
                setup_navigation_ui,
                constellations::setup_constellation_overlay,
                debug_collisions::setup_collision_debug_gizmos,
                setup_loading_screen,
                setup_update_prompt_ui,
                setup_camera,
                setup_soundtrack,
            ),
        )
        // Flight, input, camera & visor controls
        .add_systems(
            Update,
            (
                update_loading_screen_system,
                auto_fullscreen_startup_system,
                (
                    gpu_texture_quality_init_system,
                    texture_quality_scaling_system,
                    texture_quality_input_system,
                    planet_distance_texture_streaming_system,
                )
                    .chain(),
                fullscreen_toggle_system,
                vsync_toggle_system,
                fps_tracking_system,
                perf::perf_telemetry_system,
                update_engine_plumes,
                camera_toggle_system,
                cursor_grab_system,
                updater::poll_update_check_system,
                (
                    update_prompt_ui_system,
                    settings_overlay_input_system,
                    app_exit_system,
                )
                    .chain(),
                canopy_visor_input_system,
                canopy_visor_camera_system,
                canopy_visor_glass_system,
            ),
        )
        .add_systems(
            Update,
            (
                hud_display_input_system,
                constellations::constellation_overlay_input_system,
                debug_collisions::collision_debug_input_system,
                ship_flashlight_input_system,
                ship_flashlight_update_system,
                ship_flashlight_ui_system,
            ),
        )
        // World animation, celestial dynamics, synchronized physics pipeline & parallel HUD updates
        .configure_sets(
            Update,
            (
                UpdateSimSet::PreSim,
                UpdateSimSet::CelestialDynamics,
                UpdateSimSet::FlightAndNav,
                UpdateSimSet::Hud,
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                rotate_landmarks_system,
                pulse_beacons_system,
                pulse_runway_lights_system,
                configure_ship_materials_system,
                sync_ship_shadow_mode_system.after(configure_ship_materials_system),
                configure_celestial_model_materials_system,
                canopy_visor_ui_system,
                target_rolling_button_system,
                settings_overlay_interaction_system,
                update_settings_overlay_system,
                fade_startup_credits_toast_system,
                audio_mute_toggle_system,
            ),
        )
        .add_systems(
            Update,
            (
                pause_toggle_system,
                relativistic_config_system,
                coords::auto_attach_deep_space_residuals_system,
                crate::gr::gravitational_field_system,
                shuttle_time_system,
            )
                .chain()
                .in_set(UpdateSimSet::PreSim),
        )
        .add_systems(
            Update,
            (
                axial_rotation_system,
                (
                    planet_orbit_system,
                    satellite_orbit_system,
                    flight::relativistic_kinematics_system,
                )
                    .chain(),
            )
                .in_set(UpdateSimSet::CelestialDynamics),
        )
        .add_systems(
            Update,
            (
                shuttle_input_system,
                crate::gr::wormhole_traversal_system,
                navigation_targeting_system,
            )
                .chain()
                .in_set(UpdateSimSet::FlightAndNav),
        )
        .add_systems(
            Update,
            (
                update_ui_system,
                hud_display_update_system,
                update_autopilot_banner_system,
                update_orbital_radar_system,
                update_relativistic_gauges_system,
            )
                .in_set(UpdateSimSet::Hud),
        )
        // In PostUpdate: parallel 3-stage DAG ordered before TransformPropagate:
        //   1. PostSimSet::Origin  — floating origin, camera follow, sky dome tracking & sunlight transforms
        //   2. PostSimSet::Optics  — 8 independent optics/projection systems running IN PARALLEL across CPU cores
        //   3. PostSimSet::Reticle — screen-space HUD targeting reticles & crosshair hover labels
        .configure_sets(
            PostUpdate,
            (PostSimSet::Origin, PostSimSet::Optics, PostSimSet::Reticle)
                .chain()
                .before(bevy::transform::TransformSystem::TransformPropagate),
        )
        .add_systems(
            PostUpdate,
            (
                floating_origin_system,
                camera_follow_system,
                starfield_tracking_system,
                sun_light_tracking_system,
            )
                .chain()
                .in_set(PostSimSet::Origin),
        )
        .add_systems(
            PostUpdate,
            (
                star_catalog_lensing_rebucket_system.before(unified_sky_update_system),
                unified_sky_update_system,
                celestial_optics_system,
                earth_optics_system,
                update_rcs_plumes_system,
                update_ship_shadow_cascades_system,
                update_target_screen_position_system,
            )
                .in_set(PostSimSet::Optics),
        )
        .add_systems(
            PostUpdate,
            (
                update_navigation_reticle_system,
                update_singularity_marker_system,
                crosshair_hover_system,
                constellations::update_constellation_overlay_system,
                debug_collisions::draw_collision_debug_wireframes_system,
            )
                .chain()
                .in_set(PostSimSet::Reticle),
        );

    if self_test_enabled {
        app.add_systems(Update, self_test::self_test_monitor_system);
    }

    app.run();
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
enum UpdateSimSet {
    PreSim,
    CelestialDynamics,
    FlightAndNav,
    Hud,
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
enum PostSimSet {
    Origin,
    Optics,
    Reticle,
}

#[derive(Resource, Default)]
pub struct StartupFullscreenState {
    pub frame_count: u32,
    pub base_width: f32,
    pub base_height: f32,
    pub engaged: bool,
}

fn setup_window_cursor(
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    self_test: Option<Res<self_test::SelfTestConfig>>,
) {
    if self_test.as_ref().map_or(false, |s| s.enabled) {
        return;
    }
    if let Ok(mut window) = windows.get_single_mut() {
        window.cursor_options.grab_mode = CursorGrabMode::Locked;
        window.cursor_options.visible = false;
    }
}

/// Resolves `assets/icons/icon.png` relative to BEVY_ASSET_ROOT, current working directory,
/// or the executable's parent directory so swapping the icon file works without recompiling.
fn resolve_window_icon_path() -> Option<std::path::PathBuf> {
    let rel = std::path::Path::new("assets/icons/icon.png");
    if let Ok(root) = std::env::var("BEVY_ASSET_ROOT") {
        let candidate = std::path::Path::new(&root).join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if rel.is_file() {
        return Some(rel.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Decodes a PNG image file into raw RGBA8 bytes `(rgba, width, height)` for `winit::window::Icon`.
fn load_window_icon_rgba(path: &std::path::Path) -> Option<(Vec<u8>, u32, u32)> {
    let bytes = std::fs::read(path).ok()?;
    let img = bevy::image::Image::from_buffer(
        &bytes,
        bevy::image::ImageType::Extension("png"),
        bevy::image::CompressedImageFormats::NONE,
        true,
        bevy::image::ImageSampler::Default,
        bevy::render::render_asset::RenderAssetUsages::MAIN_WORLD,
    )
    .ok()?;
    let width = img.width();
    let height = img.height();
    let rgba = img.try_into_dynamic().ok()?.into_rgba8().into_raw();
    Some((rgba, width, height))
}

/// Loads `assets/icons/icon.png` at startup and sets the OS titlebar & taskbar icon (X11 / Windows).
/// Note: On Wayland, KDE/GNOME matches `Window::name` ("space-explorer") to `space-explorer.desktop`.
fn set_window_icon_system(winit_windows: Option<NonSend<WinitWindows>>) {
    let Some(winit_windows) = winit_windows else {
        return;
    };
    let Some(icon_path) = resolve_window_icon_path() else {
        return;
    };
    let Some((rgba, width, height)) = load_window_icon_rgba(&icon_path) else {
        warn!("Failed to decode window icon at {}", icon_path.display());
        return;
    };
    let Ok(icon) = winit::window::Icon::from_rgba(rgba, width, height) else {
        warn!("Failed to build winit Icon from {}", icon_path.display());
        return;
    };
    for window in winit_windows.windows.values() {
        window.set_window_icon(Some(icon.clone()));
    }
}

/// Starts windowed so KDE/KWin registers the windowed geometry properly,
/// then auto-engages Borderless Fullscreen cleanly without stretching or zooming.
fn auto_fullscreen_startup_system(
    mut state: ResMut<StartupFullscreenState>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    monitors: Query<&Monitor, With<PrimaryMonitor>>,
    self_test: Option<Res<self_test::SelfTestConfig>>,
) {
    if state.engaged || self_test.as_ref().map_or(false, |s| s.enabled) {
        return;
    }

    state.frame_count += 1;

    // Record monitor-proportional windowed resolution (80% of screen)
    if state.base_width == 0.0 {
        if let Ok(monitor) = monitors.get_single() {
            let scale = if monitor.scale_factor > 0.0 { monitor.scale_factor } else { 1.0 };
            let logical_w = monitor.physical_width as f64 / scale;
            let logical_h = monitor.physical_height as f64 / scale;
            state.base_width = (logical_w * 0.80) as f32;
            state.base_height = (logical_h * 0.80) as f32;
        } else {
            state.base_width = 1600.0;
            state.base_height = 900.0;
        }
    }

    // After 2 frames of windowed registration, transition cleanly to Borderless Fullscreen
    if state.frame_count >= 2 {
        if let Ok(mut window) = windows.get_single_mut() {
            window.mode = WindowMode::BorderlessFullscreen(MonitorSelection::Primary);
            state.engaged = true;
            info!(
                "[Display] Windowed base recorded ({}x{} @ ~80% screen) -> Engaged Borderless Fullscreen",
                state.base_width as u32, state.base_height as u32
            );
        }
    }
}

fn fullscreen_toggle_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    state: Res<StartupFullscreenState>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    if keyboard.just_pressed(KeyCode::F11) {
        if let Ok(mut window) = windows.get_single_mut() {
            window.mode = match window.mode {
                WindowMode::Windowed => WindowMode::BorderlessFullscreen(MonitorSelection::Primary),
                _ => {
                    let w = if state.base_width > 0.0 { state.base_width } else { 1600.0 };
                    let h = if state.base_height > 0.0 { state.base_height } else { 900.0 };
                    window.resolution.set(w, h);
                    window.position = WindowPosition::Centered(MonitorSelection::Primary);
                    WindowMode::Windowed
                }
            };
            info!("[Display] Fullscreen mode toggled via [F11]: {:?}", window.mode);
        }
    }
}

fn setup_camera(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    self_test: Option<Res<self_test::SelfTestConfig>>,
) {
    let initial_tf =
        Transform::from_xyz(0.0, 3.5, 14.0).looking_at(Vec3::new(0.0, 0.0, -10.0), Vec3::Y);
    let projection = Projection::Perspective(PerspectiveProjection {
        near: 0.1,
        far: 1.0e16,
        fov: std::f32::consts::PI / 4.0,
        ..default()
    });

    // In windowless GPU self-test mode, render both cameras onto a real 1280x720 Vulkan
    // off-screen texture so every shader, Bloom, ACES, FXAA, and UI pass executes with zero OS window.
    let render_target = if self_test.as_ref().map_or(false, |s| s.enabled && !s.visible) {
        let mut offscreen = Image::new_fill(
            bevy::render::render_resource::Extent3d {
                width: 1280,
                height: 720,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            &[0, 0, 0, 255],
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            bevy::render::render_asset::RenderAssetUsages::default(),
        );
        offscreen.texture_descriptor.usage =
            bevy::render::render_resource::TextureUsages::TEXTURE_BINDING
                | bevy::render::render_resource::TextureUsages::COPY_DST
                | bevy::render::render_resource::TextureUsages::RENDER_ATTACHMENT;
        bevy::render::camera::RenderTarget::Image(images.add(offscreen))
    } else {
        bevy::render::camera::RenderTarget::default()
    };

    // Camera 0 (Layer 0 — Celestial Universe): renders ray-traced planets, moons, rings, stars & CMB
    // (plus Station Alpha) into the shared HDR color + reversed-Z depth buffer.
    // Skips tonemapping/upscaling so Camera 1 composites the ship and runs Bloom + ACES + FXAA once.
    commands.spawn((
        Camera3d::default(),
        bevy::render::view::RenderLayers::layer(0),
        Camera {
            order: 0,
            hdr: true,
            target: render_target.clone(),
            output_mode: bevy::render::camera::CameraOutputMode::Skip,
            ..default()
        },
        Msaa::Off,
        bevy::pbr::ShadowFilteringMethod::Gaussian,
        projection.clone(),
        Tonemapping::None,
        SpaceCamera::default(),
        initial_tf,
    ));

    // Camera 1 (Layer 1 — Player Ship): renders the Corvette on top of Camera 0's shared HDR buffer
    // and loaded depth buffer using the same unified physical `SunDirectionalLight` (while isolating
    // high-power Layer-0 bow floodlights from over-exposing the ship's own nose), then runs
    // Bloom, ACES Tonemapping, FXAA, and UI cleanly in a single pass with zero extra VRAM.
    commands.spawn((
        Camera3d {
            depth_load_op: bevy::core_pipeline::core_3d::Camera3dDepthLoadOp::Load,
            ..default()
        },
        bevy::render::view::RenderLayers::layer(1),
        IsDefaultUiCamera,
        Camera {
            order: 1,
            hdr: true,
            target: render_target,
            clear_color: ClearColorConfig::None,
            ..default()
        },
        Msaa::Off,
        bevy::pbr::ShadowFilteringMethod::Gaussian,
        Fxaa::default(),
        projection,
        Tonemapping::AcesFitted,
        Bloom {
            intensity: 0.22,
            low_frequency_boost: 0.72,
            low_frequency_boost_curvature: 0.95,
            high_pass_frequency: 0.45,
            max_mip_dimension: 1024,
            composite_mode: BloomCompositeMode::Additive,
            prefilter: BloomPrefilter {
                threshold: 1.8,
                threshold_softness: 0.35,
            },
            ..default()
        },
        ShipOverlayCamera,
        initial_tf,
    ));
}

#[derive(Component)]
pub struct BackgroundMusic;

#[derive(Resource)]
pub struct AudioSettings {
    pub music_muted: bool,
    pub master_volume: f32,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            music_muted: false,
            master_volume: 0.25,
        }
    }
}

fn setup_soundtrack(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    audio_settings: Res<AudioSettings>,
    self_test: Option<Res<self_test::SelfTestConfig>>,
) {
    if self_test.as_ref().map_or(false, |s| s.enabled) {
        return;
    }
    let ogg_path = std::path::Path::new("assets/audio/scienceclic.ogg");
    let flac_path = std::path::Path::new("assets/audio/scienceclic.flac");

    let audio_track = if ogg_path.exists() {
        Some("audio/scienceclic.ogg")
    } else if flac_path.exists() {
        Some("audio/scienceclic.flac")
    } else {
        None
    };

    if let Some(track) = audio_track {
        commands.spawn((
            AudioPlayer::new(asset_server.load(track)),
            PlaybackSettings::LOOP.with_volume(bevy::audio::Volume::new(audio_settings.master_volume)),
            BackgroundMusic,
        ));
        info!("================================================================================");
        info!("♫ SPACE-EXPLORER SOUNDTRACK: ScienceClic (Musique mystérieuse)");
        info!("  Track: {}", track);
        info!("  Composer: Alessandro Roussel (Album: ScienceClic)");
        info!("  Inspiration: ScienceClic - \"Que verrait-on à la vitesse de la lumière ?\"");
        info!("  Video URL: https://www.youtube.com/watch?v=rrreYWD5_z8");
        info!("  Music URL: https://www.youtube.com/watch?v=DBqgHwd4QYo");
        info!("  Shortcut: Press [M] to toggle mute (supports AZERTY and QWERTY)");
        info!("================================================================================");
    } else {
        info!("No background audio track found at assets/audio/ (running without music).");
    }
}

fn audio_mute_toggle_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut audio_settings: ResMut<AudioSettings>,
    music_query: Query<&AudioSink, With<BackgroundMusic>>,
) {
    // KeyCode::KeyM: physical 'M' on QWERTY or ',' on AZERTY
    // KeyCode::Semicolon: physical 'M' on AZERTY (right of L)
    let m_pressed = keyboard.just_pressed(KeyCode::KeyM) || keyboard.just_pressed(KeyCode::Semicolon);
    if m_pressed {
        audio_settings.music_muted = !audio_settings.music_muted;
        for sink in music_query.iter() {
            if audio_settings.music_muted {
                sink.pause();
                info!("♫ Soundtrack paused (Muted via [M])");
            } else {
                sink.play();
                sink.set_volume(audio_settings.master_volume);
                info!("♫ Soundtrack resumed (Unmuted via [M])");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_window_icon_loader_missing_and_valid_png() {
        // Missing path must safely return None without panicking
        assert!(load_window_icon_rgba(std::path::Path::new("assets/icons/does_not_exist.png")).is_none());

        // Minimal valid 2x2 RGBA PNG (10, 200, 255, 255) verifies decode + winit::window::Icon construction
        let minimal_png: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x72, 0xB6, 0x0D, 0x24, 0x00, 0x00, 0x00, 0x15, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0xE4, 0x3A, 0xF1, 0xFF, 0x3F, 0x03, 0x03, 0x03, 0x03, 0x13, 0x88, 0x00,
            0x61, 0x00, 0x2A, 0x43, 0x02, 0xD4, 0x4D, 0xA8, 0x4E, 0xAA, 0x00, 0x00, 0x00, 0x00,
            0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let tmp_path = std::env::temp_dir().join("space_explorer_test_icon.png");
        std::fs::write(&tmp_path, minimal_png).expect("write temp test png");

        let decoded = load_window_icon_rgba(&tmp_path);
        assert!(decoded.is_some(), "Valid PNG must decode cleanly");
        let (rgba, w, h) = decoded.unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgba.len(), 16);
        assert_eq!(&rgba[0..4], &[10, 200, 255, 255]);
        assert!(winit::window::Icon::from_rgba(rgba, w, h).is_ok());

        // If assets/icons/icon.png is present, validate it as well
        let project_icon = std::path::Path::new("assets/icons/icon.png");
        if project_icon.is_file() {
            let (rgba, w, h) = load_window_icon_rgba(project_icon)
                .expect("assets/icons/icon.png must decode cleanly");
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
            assert!(winit::window::Icon::from_rgba(rgba, w, h).is_ok());
        }
    }

    #[test]
    fn test_resolve_log_file_candidates_portable_cargo_and_override() {
        let exe_dir = std::path::Path::new("/opt/space-explorer");
        let temp_dir = std::path::Path::new("/tmp");

        // Portable release prefers <exe_dir>/space_explorer.log then falls back to temp_dir
        let portable = resolve_log_file_candidates(None, false, Some(exe_dir), temp_dir);
        assert_eq!(
            portable,
            vec![
                std::path::PathBuf::from("/opt/space-explorer/space_explorer.log"),
                std::path::PathBuf::from("/tmp/space_explorer.log"),
            ]
        );

        // Cargo run skips exe_dir (target/) and writes directly to temp_dir
        let cargo_run = resolve_log_file_candidates(None, true, Some(exe_dir), temp_dir);
        assert_eq!(
            cargo_run,
            vec![std::path::PathBuf::from("/tmp/space_explorer.log")]
        );

        // Explicit env override uses exact custom path
        let custom = resolve_log_file_candidates(
            Some("/var/log/custom_space.log"),
            false,
            Some(exe_dir),
            temp_dir,
        );
        assert_eq!(
            custom,
            vec![std::path::PathBuf::from("/var/log/custom_space.log")]
        );

        // Explicit disable values return empty candidate list
        for off in ["off", "OFF", "none", "false", "0"] {
            assert!(
                resolve_log_file_candidates(Some(off), false, Some(exe_dir), temp_dir).is_empty(),
                "SPACE_LOG_FILE={off} should disable file logging"
            );
        }
    }
}
