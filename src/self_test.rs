use std::time::Instant;

use bevy::app::AppExit;
use bevy::asset::LoadState;
use bevy::prelude::*;

use crate::camera::SpaceCamera;
use crate::celestial::CelestialBody;
use crate::flight::Shuttle;
use crate::perf::PerfTelemetryState;
use crate::ui::StartupLoadingTracker;
use crate::world::ShipSceneRoot;

/// Configuration for automated real-GPU windowless self-test runs (`--self-test` / `./run.sh self-test`).
/// Launches the real game with zero OS window (`WinitPlugin` disabled + off-screen `1280x720` Vulkan
/// `RenderTarget::Image`), verifies every tracked asset, GLTF airframe mesh, GPU shader pipeline,
/// and rendered frame, logs a structured summary, and exits cleanly with `0` (PASS) or `1` (FAIL).
#[derive(Resource, Debug, Clone)]
pub struct SelfTestConfig {
    pub enabled: bool,
    pub visible: bool,
    pub target_frames: u32,
    pub timeout_secs: f64,
}

impl Default for SelfTestConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            visible: false,
            target_frames: 60,
            timeout_secs: 45.0,
        }
    }
}

impl SelfTestConfig {
    pub fn from_env_and_args() -> Self {
        let args: Vec<String> = std::env::args().collect();
        let env_enabled = std::env::var("SPACE_SELF_TEST").ok();
        let env_visible = std::env::var("SPACE_SELF_TEST_VISIBLE").ok();
        let env_frames = std::env::var("SPACE_SELF_TEST_FRAMES").ok();
        let env_timeout = std::env::var("SPACE_SELF_TEST_TIMEOUT").ok();
        Self::parse(
            &args,
            env_enabled.as_deref(),
            env_visible.as_deref(),
            env_frames.as_deref(),
            env_timeout.as_deref(),
        )
    }

    pub fn parse(
        args: &[String],
        env_enabled: Option<&str>,
        env_visible: Option<&str>,
        env_frames: Option<&str>,
        env_timeout: Option<&str>,
    ) -> Self {
        let is_truthy = |v: Option<&str>| {
            v.map(|s| {
                let t = s.trim();
                t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
            })
            .unwrap_or(false)
        };

        let mut cfg = Self::default();
        cfg.enabled = is_truthy(env_enabled) || args.iter().any(|a| a == "--self-test");
        cfg.visible = is_truthy(env_visible) || args.iter().any(|a| a == "--self-test-visible");

        if let Some(raw) = env_frames.and_then(|s| s.trim().parse::<u32>().ok()) {
            cfg.target_frames = raw.max(1);
        }
        if let Some(raw) = env_timeout.and_then(|s| s.trim().parse::<f64>().ok()) {
            cfg.timeout_secs = raw.max(5.0);
        }

        let mut i = 0;
        while i < args.len() {
            if args[i] == "--self-test-frames" {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    cfg.target_frames = val.max(1);
                    i += 1;
                }
            } else if let Some(rest) = args[i].strip_prefix("--self-test-frames=") {
                if let Ok(val) = rest.parse::<u32>() {
                    cfg.target_frames = val.max(1);
                }
            } else if args[i] == "--self-test-timeout" {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.timeout_secs = val.max(5.0);
                    i += 1;
                }
            } else if let Some(rest) = args[i].strip_prefix("--self-test-timeout=") {
                if let Ok(val) = rest.parse::<f64>() {
                    cfg.timeout_secs = val.max(5.0);
                }
            }
            i += 1;
        }

        cfg
    }
}

#[derive(Resource)]
pub struct SelfTestRuntime {
    start_instant: Instant,
    load_finished_secs: Option<f64>,
    post_load_frames: u32,
    total_post_load_dt: f64,
    steady_frames: u32,
    steady_dt: f64,
    first_frame_ms: f64,
    min_frame_ms: f64,
    max_frame_ms: f64,
    exited: bool,
}

impl Default for SelfTestRuntime {
    fn default() -> Self {
        Self {
            start_instant: Instant::now(),
            load_finished_secs: None,
            post_load_frames: 0,
            total_post_load_dt: 0.0,
            steady_frames: 0,
            steady_dt: 0.0,
            first_frame_ms: 0.0,
            min_frame_ms: f64::INFINITY,
            max_frame_ms: 0.0,
            exited: false,
        }
    }
}

/// Drives real-GPU self-test execution:
/// 1. Fails immediately (exit code 1) if any tracked startup asset enters `LoadState::Failed`.
/// 2. Waits until every tracked asset is `LoadState::Loaded`, the Corvette GLTF airframe has
///    instantiated its child meshes, and `StartupLoadingTracker.is_loaded` is true.
/// 3. Verifies core world entities spawned cleanly (Shuttle, SpaceCamera, CelestialBodies >= 20).
/// 4. Renders `config.target_frames` live GPU frames so every shader & render pipeline runs.
/// 5. Prints a structured `[SELF-TEST] PASS` summary (load time, assets, FPS, RAM/VRAM) and exits cleanly (`0`).
pub fn self_test_monitor_system(
    time: Res<Time>,
    config: Res<SelfTestConfig>,
    mut rt: ResMut<SelfTestRuntime>,
    asset_server: Res<AssetServer>,
    loading_tracker: Res<StartupLoadingTracker>,
    perf: Option<Res<PerfTelemetryState>>,
    shuttle_query: Query<&Shuttle>,
    camera_query: Query<&SpaceCamera>,
    celestial_query: Query<&CelestialBody>,
    ship_scene_query: Query<&Children, With<ShipSceneRoot>>,
    mut exit_writer: EventWriter<AppExit>,
) {
    if !config.enabled || rt.exited {
        return;
    }

    let wall_elapsed = rt.start_instant.elapsed().as_secs_f64();

    // 1. Check all tracked assets for failures or completion
    let total_assets = loading_tracker.tracked_assets.len();
    let mut loaded_count = 0usize;
    let mut pending_label: Option<&str> = None;

    for asset in &loading_tracker.tracked_assets {
        match asset_server.load_state(asset.id) {
            LoadState::Loaded => loaded_count += 1,
            LoadState::Failed(err) => {
                error!(
                    "[SELF-TEST] FAIL: Asset '{}' failed to load after {:.2}s: {:?}",
                    asset.label, wall_elapsed, err
                );
                rt.exited = true;
                exit_writer.send(AppExit::error());
                return;
            }
            _ => {
                if pending_label.is_none() {
                    pending_label = Some(asset.label.as_str());
                }
            }
        }
    }

    let ship_mesh_ready = ship_scene_query.iter().any(|children| !children.is_empty());

    // 2. Hard timeout guard so terminal / automated self-tests can never hang indefinitely
    if wall_elapsed >= config.timeout_secs {
        error!(
            "[SELF-TEST] FAIL: Timed out after {:.1}s | Assets: {}/{} (pending: {:?}) | ShipMesh: {} | Loaded: {} | PostLoadFrames: {}/{}",
            wall_elapsed,
            loaded_count,
            total_assets,
            pending_label,
            ship_mesh_ready,
            loading_tracker.is_loaded,
            rt.post_load_frames,
            config.target_frames
        );
        rt.exited = true;
        exit_writer.send(AppExit::error());
        return;
    }

    // 3. Wait until EVERY tracked asset is genuinely Loaded, the ship GLTF is instantiated,
    //    and `StartupLoadingTracker` finished its warmup frames.
    if loaded_count < total_assets || !ship_mesh_ready || !loading_tracker.is_loaded {
        return;
    }

    if rt.load_finished_secs.is_none() {
        rt.load_finished_secs = Some(wall_elapsed);
        let shuttle_count = shuttle_query.iter().count();
        let cam_count = camera_query.iter().count();
        let body_count = celestial_query.iter().count();
        if shuttle_count != 1 || cam_count < 1 || body_count < 20 {
            error!(
                "[SELF-TEST] FAIL: World entity sanity check failed (shuttles={}, cameras={}, celestial_bodies={})",
                shuttle_count, cam_count, body_count
            );
            rt.exited = true;
            exit_writer.send(AppExit::error());
            return;
        }
        info!(
            "[SELF-TEST] All {}/{} assets + Corvette GLTF loaded in {:.2}s ({} celestial bodies). Rendering {} live GPU frames...",
            loaded_count, total_assets, wall_elapsed, body_count, config.target_frames
        );
    }

    // 4. Measure live post-load GPU frames
    let dt_s = time.delta_secs_f64();
    let frame_ms = dt_s * 1_000.0;
    rt.post_load_frames += 1;
    rt.total_post_load_dt += dt_s;
    if rt.post_load_frames == 1 {
        rt.first_frame_ms = frame_ms;
    }
    if frame_ms > 0.0 {
        rt.min_frame_ms = rt.min_frame_ms.min(frame_ms);
        rt.max_frame_ms = rt.max_frame_ms.max(frame_ms);
    }
    // Steady-state metrics exclude the first 5 frames (shader pipeline specialization warm-up)
    if rt.post_load_frames > 5 {
        rt.steady_frames += 1;
        rt.steady_dt += dt_s;
    }

    if rt.post_load_frames >= config.target_frames {
        let load_s = rt.load_finished_secs.unwrap_or(wall_elapsed);
        let total_avg_fps = if rt.total_post_load_dt > 1e-4 {
            rt.post_load_frames as f64 / rt.total_post_load_dt
        } else {
            0.0
        };
        let (steady_fps, steady_ms) = if rt.steady_frames > 0 && rt.steady_dt > 1e-4 {
            let fps = rt.steady_frames as f64 / rt.steady_dt;
            (fps, 1_000.0 / fps)
        } else {
            (total_avg_fps, if total_avg_fps > 0.0 { 1_000.0 / total_avg_fps } else { 0.0 })
        };
        let hw_summary = perf
            .as_ref()
            .map(|p| {
                let hw = p.hardware_snapshot();
                let ram = hw
                    .ram_mib
                    .map(|r| format!("{:.0} MiB", r))
                    .unwrap_or_else(|| "N/A".to_string());
                let vram = hw
                    .game_vram_mib
                    .map(|v| format!("{:.0} MiB", v))
                    .unwrap_or_else(|| "N/A".to_string());
                format!("RAM={} | VRAM={}", ram, vram)
            })
            .unwrap_or_else(|| "RAM=N/A | VRAM=N/A".to_string());

        info!("================================================================================");
        info!(
            "[SELF-TEST] PASS | Load: {:.2}s | Assets: {}/{} loaded (0 failed) | Bodies: {}",
            load_s,
            loaded_count,
            total_assets,
            celestial_query.iter().count()
        );
        info!(
            "[SELF-TEST] PERF | Frames: {} | Steady: {:.1} FPS ({:.2} ms) | Overall: {:.1} FPS | Min/Max: {:.2}/{:.2} ms (Frame1: {:.2} ms) | {}",
            rt.post_load_frames,
            steady_fps,
            steady_ms,
            total_avg_fps,
            if rt.min_frame_ms.is_finite() { rt.min_frame_ms } else { 0.0 },
            rt.max_frame_ms,
            rt.first_frame_ms,
            hw_summary
        );
        info!("================================================================================");

        rt.exited = true;
        exit_writer.send(AppExit::Success);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_self_test_config_cli_and_env_parsing() {
        let def = SelfTestConfig::parse(&["space_explorer".into()], None, None, None, None);
        assert!(!def.enabled);
        assert!(!def.visible);
        assert_eq!(def.target_frames, 60);
        assert_eq!(def.timeout_secs, 45.0);

        let cli = SelfTestConfig::parse(
            &[
                "space_explorer".into(),
                "--self-test".into(),
                "--self-test-frames".into(),
                "120".into(),
                "--self-test-timeout=30".into(),
                "--self-test-visible".into(),
            ],
            None,
            None,
            None,
            None,
        );
        assert!(cli.enabled);
        assert!(cli.visible);
        assert_eq!(cli.target_frames, 120);
        assert_eq!(cli.timeout_secs, 30.0);

        let env = SelfTestConfig::parse(
            &["space_explorer".into()],
            Some("1"),
            Some("false"),
            Some("45"),
            Some("25"),
        );
        assert!(env.enabled);
        assert!(!env.visible);
        assert_eq!(env.target_frames, 45);
        assert_eq!(env.timeout_secs, 25.0);
    }

    /// Compiles and validates EVERY `.wgsl` shader in `assets/shaders/` using the exact same
    /// `naga_oil` preprocessor + `naga` validator that Bevy runs on the GPU at runtime —
    /// catching syntax errors, struct/field typos, bad imports, and type mismatches in < 0.2s
    /// offline with zero GPU or window needed.
    #[test]
    fn test_all_wgsl_shaders_compose_and_validate_with_naga() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        use naga_oil::compose::{
            ComposableModuleDescriptor, Composer, NagaModuleDescriptor, ShaderLanguage,
        };

        let mut composer = Composer::default();

        // Lightweight WGSL stubs for the Bevy 0.15 `bevy_pbr::*` bindings imported by our shaders
        let bevy_stubs: &[(&str, &str)] = &[
            (
                "bevy_pbr::forward_io",
                r#"
                #define_import_path bevy_pbr::forward_io
                struct VertexOutput {
                    @builtin(position) position: vec4<f32>,
                    @location(0) world_position: vec4<f32>,
                    @location(1) world_normal: vec3<f32>,
                    @location(2) uv: vec2<f32>,
                };
                struct FragmentOutput {
                    @location(0) color: vec4<f32>,
                };
                "#,
            ),
            (
                "bevy_pbr::mesh_view_bindings",
                r#"
                #define_import_path bevy_pbr::mesh_view_bindings
                struct View {
                    clip_from_world: mat4x4<f32>,
                    clip_from_view: mat4x4<f32>,
                    world_position: vec3<f32>,
                    viewport: vec4<f32>,
                    exposure: f32,
                };
                struct DirectionalLight {
                    color: vec4<f32>,
                    direction_to_light: vec3<f32>,
                    skip: u32,
                };
                struct Lights {
                    directional_lights: array<DirectionalLight, 10>,
                    n_directional_lights: u32,
                };
                @group(0) @binding(0) var<uniform> view: View;
                @group(0) @binding(1) var<uniform> lights: Lights;
                "#,
            ),
            (
                "bevy_pbr::mesh_types",
                r#"
                #define_import_path bevy_pbr::mesh_types
                const MESH_FLAGS_SHADOW_RECEIVER_BIT: u32 = 1u;
                "#,
            ),
            (
                "bevy_pbr::lighting",
                r#"
                #define_import_path bevy_pbr::lighting
                const LAYER_BASE: u32 = 0u;
                struct LayerLightingInput {
                    NdotV: f32,
                    N: vec3<f32>,
                    R: vec3<f32>,
                    perceptual_roughness: f32,
                    roughness: f32,
                };
                struct LightingInput {
                    layers: array<LayerLightingInput, 1>,
                    P: vec3<f32>,
                    V: vec3<f32>,
                    diffuse_color: vec3<f32>,
                    F0_: vec3<f32>,
                    F_ab: vec2<f32>,
                };
                fn perceptualRoughnessToRoughness(perceptual_roughness: f32) -> f32 {
                    let clamped = clamp(perceptual_roughness, 0.089, 1.0);
                    return clamped * clamped;
                }
                fn F_AB(perceptual_roughness: f32, NdotV: f32) -> vec2<f32> {
                    return vec2<f32>(1.0, 0.0);
                }
                fn directional_light(light_id: u32, input: ptr<function, LightingInput>) -> vec3<f32> {
                    return (*input).diffuse_color * 0.5;
                }
                "#,
            ),
            (
                "bevy_pbr::mesh_functions",
                r#"
                #define_import_path bevy_pbr::mesh_functions
                fn get_world_from_local(instance_index: u32) -> mat4x4<f32> {
                    return mat4x4<f32>(
                        vec4<f32>(1.0, 0.0, 0.0, 0.0),
                        vec4<f32>(0.0, 1.0, 0.0, 0.0),
                        vec4<f32>(0.0, 0.0, 1.0, 0.0),
                        vec4<f32>(0.0, 0.0, 0.0, 1.0),
                    );
                }
                fn mesh_position_local_to_world(world_from_local: mat4x4<f32>, vertex_position: vec4<f32>) -> vec4<f32> {
                    return world_from_local * vertex_position;
                }
                "#,
            ),
            (
                "bevy_pbr::view_transformations",
                r#"
                #define_import_path bevy_pbr::view_transformations
                #import bevy_pbr::mesh_view_bindings::view
                fn position_world_to_clip(world_pos: vec3<f32>) -> vec4<f32> {
                    return view.clip_from_world * vec4<f32>(world_pos, 1.0);
                }
                "#,
            ),
            (
                "bevy_pbr::pbr_types",
                r#"
                #define_import_path bevy_pbr::pbr_types
                const STANDARD_MATERIAL_FLAGS_UNLIT_BIT: u32 = 32u;
                struct StandardMaterial {
                    base_color: vec4<f32>,
                    emissive: vec4<f32>,
                    perceptual_roughness: f32,
                    metallic: f32,
                    reflectance: f32,
                    flags: u32,
                };
                struct PbrInput {
                    material: StandardMaterial,
                    flags: u32,
                    world_position: vec4<f32>,
                    world_normal: vec3<f32>,
                    N: vec3<f32>,
                    V: vec3<f32>,
                };
                "#,
            ),
            (
                "bevy_pbr::pbr_fragment",
                r#"
                #define_import_path bevy_pbr::pbr_fragment
                #import bevy_pbr::forward_io::VertexOutput
                #import bevy_pbr::pbr_types::{PbrInput, StandardMaterial}
                fn pbr_input_from_standard_material(in: VertexOutput, is_front: bool) -> PbrInput {
                    var mat: StandardMaterial;
                    mat.base_color = vec4<f32>(1.0);
                    mat.emissive = vec4<f32>(0.0);
                    mat.perceptual_roughness = 0.5;
                    mat.metallic = 0.0;
                    mat.reflectance = 0.5;
                    mat.flags = 0u;
                    var out: PbrInput;
                    out.material = mat;
                    out.flags = 1u;
                    out.world_position = in.world_position;
                    out.world_normal = in.world_normal;
                    out.N = normalize(in.world_normal);
                    out.V = vec3<f32>(0.0, 0.0, 1.0);
                    return out;
                }
                "#,
            ),
            (
                "bevy_pbr::pbr_functions",
                r#"
                #define_import_path bevy_pbr::pbr_functions
                #import bevy_pbr::pbr_types::{PbrInput, StandardMaterial}
                fn alpha_discard(material: StandardMaterial, output_color: vec4<f32>) -> vec4<f32> {
                    return output_color;
                }
                fn calculate_diffuse_color(base_color: vec3<f32>, metallic: f32, specular_transmission: f32, diffuse_transmission: f32) -> vec3<f32> {
                    return base_color * (1.0 - metallic);
                }
                fn calculate_F0(base_color: vec3<f32>, metallic: f32, reflectance: f32) -> vec3<f32> {
                    return mix(vec3<f32>(0.16 * reflectance * reflectance), base_color, metallic);
                }
                fn apply_pbr_lighting(in: PbrInput) -> vec4<f32> {
                    return in.material.base_color;
                }
                fn main_pass_post_lighting_processing(pbr_input: PbrInput, input_color: vec4<f32>) -> vec4<f32> {
                    return input_color;
                }
                "#,
            ),
        ];

        for &(name, src) in bevy_stubs {
            composer
                .add_composable_module(ComposableModuleDescriptor {
                    source: src,
                    file_path: name,
                    language: ShaderLanguage::Wgsl,
                    ..Default::default()
                })
                .unwrap_or_else(|e| panic!("Failed to register Bevy stub '{name}': {e}"));
        }

        // Register all 6 shared `space_explorer::*` shader libraries in exact dependency order
        let shared_libs = [
            "assets/shaders/spectral.wgsl",
            "assets/shaders/relativity_ray.wgsl",
            "assets/shaders/cosmic_sky.wgsl",
            "assets/shaders/atmosphere_common.wgsl",
            "assets/shaders/gr_geodesic.wgsl",
            "assets/shaders/unified_sky_common.wgsl",
        ];

        for path in shared_libs {
            let src = std::fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("Failed to read shared shader '{path}': {e}"));
            composer
                .add_composable_module(ComposableModuleDescriptor {
                    source: &src,
                    file_path: path,
                    language: ShaderLanguage::Wgsl,
                    ..Default::default()
                })
                .unwrap_or_else(|e| panic!("Failed to add shared WGSL module '{path}': {e}"));
        }

        // Discover EVERY `.wgsl` file in `assets/shaders/` and validate all entry-point shaders
        let mut entry_shaders: Vec<String> = Vec::new();
        for entry in std::fs::read_dir("assets/shaders").expect("read assets/shaders directory") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("wgsl") {
                let p_str = path.to_string_lossy().to_string();
                if !shared_libs.contains(&p_str.as_str()) {
                    entry_shaders.push(p_str);
                }
            }
        }
        entry_shaders.sort();
        assert!(
            entry_shaders.len() >= 12,
            "Expected at least 12 entry-point WGSL shaders, found {}",
            entry_shaders.len()
        );

        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        for path in &entry_shaders {
            let src = std::fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("Failed to read shader '{path}': {e}"));
            let module = composer
                .make_naga_module(NagaModuleDescriptor {
                    source: &src,
                    file_path: path,
                    shader_defs: Default::default(),
                    ..Default::default()
                })
                .unwrap_or_else(|e| {
                    panic!(
                        "WGSL compose error in '{}':\n{}",
                        path,
                        e.emit_to_string(&composer)
                    )
                });
            validator.validate(&module).unwrap_or_else(|e| {
                panic!("Naga validation error in '{}': {}", path, e.emit_to_string(""))
            });
        }
    }

    #[test]
    fn test_all_runtime_assets_present_on_disk() {
        let required_files = [
            "assets/models/ship.glb",
            "assets/models/phobos.glb",
            "assets/models/deimos.glb",
            "assets/icons/icon.png",
            "assets/fonts/DejaVuSans.ttf",
            "assets/fonts/DejaVuSansMono.ttf",
            "assets/textures/planets/earth_surface.ktx2",
            "assets/textures/planets/earth_clouds.ktx2",
            "assets/textures/planets/earth_night.ktx2",
            "assets/textures/planets/sun.ktx2",
            "assets/textures/planets/mercury.ktx2",
            "assets/textures/planets/venus.ktx2",
            "assets/textures/planets/mars.ktx2",
            "assets/textures/planets/jupiter.ktx2",
            "assets/textures/planets/saturn.ktx2",
            "assets/textures/planets/saturn_ring_alpha.ktx2",
            "assets/textures/planets/uranus.ktx2",
            "assets/textures/planets/neptune.ktx2",
            "assets/textures/planets/moon.ktx2",
            "assets/textures/planets/pluto.ktx2",
            "assets/textures/planets/haumea.ktx2",
        ];
        for rel in required_files {
            let p = Path::new(rel);
            assert!(p.is_file(), "Required runtime asset missing: '{rel}'");
            let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            assert!(len > 0, "Required runtime asset is empty (0 bytes): '{rel}'");
        }
    }

    /// Headless full-world boot test (zero window, zero GPU): spawns the real Solar System +
    /// Galactic Core via `spawn_world` and ticks the real core simulation chain for 30 frames,
    /// asserting zero panics, expected celestial roster, and finite coordinates/velocities.
    #[test]
    fn test_full_world_headless_boot_and_30_simulation_frames() {
        use crate::atmosphere::AtmosphereLutBank;
        use crate::celestial::{
            axial_rotation_system, planet_orbit_system, satellite_orbit_system,
            AtmosphereShellMaterial, CelestialBody, EarthCloudsMaterial, EarthSurfaceMaterial,
            NavTarget, RelativisticPlanetMaterial, RelativisticRingMaterial, SolarCoronaMaterial,
            SolarPhotosphereMaterial,
        };
        use crate::coords::{floating_origin_system, UniversalPosition};
        use crate::ephemeris::RealTimeEpoch;
        use crate::flight::{
            relativistic_kinematics_system, shuttle_time_system, Shuttle, SimulationPause,
            SimulationStepState,
        };
        use crate::gr::{gravitational_field_system, GravitationalFieldState};
        use crate::navigation::{navigation_targeting_system, NavigationComputer};
        use crate::relativity::{RelativisticConfig, RelativisticOpticsConfig, RelativisticState};
        use crate::stars::{
            RelativisticStarMaterial, UnifiedSkyCurvedMaterial, UnifiedSkyFlatMaterial,
        };
        use crate::world::spawn_world;

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            bevy::scene::ScenePlugin,
        ));
        app.init_asset::<Mesh>()
            .init_asset::<Image>()
            .init_asset::<StandardMaterial>()
            .init_asset::<crate::flight::RcsPlumeMaterial>()
            .init_asset::<crate::flight::MainEnginePlumeMaterial>()
            .init_resource::<crate::flight::MainEngineLightState>()
            .init_asset::<UnifiedSkyFlatMaterial>()
            .init_asset::<UnifiedSkyCurvedMaterial>()
            .init_asset::<RelativisticStarMaterial>()
            .init_asset::<SolarPhotosphereMaterial>()
            .init_asset::<SolarCoronaMaterial>()
            .init_asset::<AtmosphereShellMaterial>()
            .init_asset::<RelativisticPlanetMaterial>()
            .init_asset::<RelativisticRingMaterial>()
            .init_asset::<EarthSurfaceMaterial>()
            .init_asset::<EarthCloudsMaterial>()
            .init_asset::<crate::bvh::BvhMeshRaytraceMaterial>()
            .init_asset::<bevy::render::storage::ShaderStorageBuffer>()
            .init_resource::<AtmosphereLutBank>()
            .init_resource::<crate::relativity::PlanckSpectralLut>()
            .init_resource::<StartupLoadingTracker>()
            .init_resource::<RealTimeEpoch>()
            .init_resource::<RelativisticConfig>()
            .init_resource::<RelativisticOpticsConfig>()
            .init_resource::<SimulationPause>()
            .init_resource::<SimulationStepState>()
            .init_resource::<GravitationalFieldState>()
            .init_resource::<NavigationComputer>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>();

        app.add_systems(Startup, spawn_world);
        app.add_systems(
            Update,
            (
                gravitational_field_system,
                shuttle_time_system,
                axial_rotation_system,
                planet_orbit_system,
                satellite_orbit_system,
                relativistic_kinematics_system,
                navigation_targeting_system,
                floating_origin_system,
            )
                .chain(),
        );

        // Run Startup + 30 simulation frames with finite 60 Hz steps
        app.world_mut().resource_mut::<StartupLoadingTracker>().is_loaded = true;
        for _ in 0..30 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_secs_f64(1.0 / 60.0));
            app.update();
        }

        // Verify Shuttle spawned cleanly with finite state
        let mut shuttle_q = app
            .world_mut()
            .query::<(&Shuttle, &UniversalPosition, &RelativisticState)>();
        let shuttles: Vec<_> = shuttle_q.iter(app.world()).collect();
        assert_eq!(shuttles.len(), 1, "spawn_world must spawn exactly 1 Shuttle");
        assert!(shuttles[0].1 .0.is_finite(), "Shuttle position must be finite");
        assert!(
            shuttles[0].2.velocity.is_finite() && shuttles[0].2.gamma.is_finite(),
            "Shuttle relativistic state must be finite"
        );

        // Verify core celestial roster spawned with finite positions
        let mut target_q = app
            .world_mut()
            .query::<(&NavTarget, &UniversalPosition, Option<&CelestialBody>)>();
        let mut names = Vec::new();
        for (nt, upos, _) in target_q.iter(app.world()) {
            assert!(
                upos.0.is_finite(),
                "Celestial body '{}' has non-finite position: {:?}",
                nt.name,
                upos.0
            );
            names.push(nt.name);
        }
        assert!(
            names.len() >= 30,
            "Expected full Solar System + Galactic Core (>= 30 targets), found {}",
            names.len()
        );
        for required in [
            "Sol",
            "Mercury",
            "Terra",
            "Mars",
            "Jupiter",
            "Saturn",
            "Haumea",
            "Station Alpha",
            "RX J1856.5-3754",
            "Gaia BH1",
            "Sagittarius A*",
            "Star S4714",
            "Star S2",
        ] {
            assert!(
                names.contains(&required),
                "Missing expected celestial target '{required}' in spawn_world"
            );
        }

        // Verify startup tracker registered tracked assets
        let tracked = app
            .world()
            .resource::<StartupLoadingTracker>()
            .tracked_assets
            .len();
        assert!(
            tracked >= 10,
            "spawn_world must register tracked startup assets (found {tracked})"
        );
    }
}
