use bevy::math::DVec3;
use bevy::pbr::{CascadeShadowConfig, NotShadowCaster};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::view::{NoFrustumCulling, RenderLayers};
use crate::coords::UniversalPosition;
use crate::flight::{
    EngineBayLight, EnginePlume, EngineSlat, GpuDetachedPlume, MainEnginePlumeMaterial,
    MainEnginePlumeUniformData,
    RcsHullLight, RcsNozzleEmitter, RcsParticleCloud, RcsPlumeMaterial, RcsPlumeUniformData,
    Shuttle, SimulationPause,
};
use crate::relativity::RelativisticState;

#[derive(Component)]
pub struct RotatingLandmark {
    pub rotation_axis: Vec3,
    pub speed: f32,
}

#[derive(Component)]
pub struct PulsingBeacon {
    pub base_emissive: LinearRgba,
    pub frequency: f32,
}

/// User-toggleable & hardware-adaptive ship self-shadow quality setting.
/// - `raytraced_shadows = true` (default on discrete GPUs): per-pixel software SAH BVH2 ray-traced
///   ship self-shadows (~13.7 MB VRAM, zero sawtooth at any zoom, zero cascade splits or leaks).
/// - `raytraced_shadows = false` (default on integrated / low-VRAM GPUs): lightweight 4-cascade
///   raster shadow maps.
#[derive(Resource, Debug, Clone)]
pub struct ShipShadowSettings {
    pub raytraced_shadows: bool,
    pub auto_configured: bool,
}

impl Default for ShipShadowSettings {
    fn default() -> Self {
        Self {
            raytraced_shadows: true,
            auto_configured: false,
        }
    }
}

/// Marker on the Station Alpha orbital anchor entity (`hub_anchor`)
#[derive(Component)]
pub struct StationAlphaAnchor;

/// Marker on Station Alpha's rotating habitat core (central hub + torus ring + solar wings)
#[derive(Component)]
pub struct StationAlphaCore;

/// Marker on each of the 20 tumbling ellipsoidal asteroids orbiting near Station Alpha
#[derive(Component)]
pub struct StationAlphaAsteroid;

/// GPU storage-buffer handles and asynchronous worker state for the Federal Corvette's 200,952-tri
/// shadow-only SAH BVH2 (`~12.1 MB` VRAM total, built once on a background thread at startup)
/// plus the compact `1 KB` local analytical occluder buffer (Station Alpha & nearby asteroids).
#[derive(Resource)]
pub struct ShipShadowBvhGpu {
    pub nodes_handle: Handle<bevy::render::storage::ShaderStorageBuffer>,
    pub tris_handle: Handle<bevy::render::storage::ShaderStorageBuffer>,
    pub local_occluders_handle: Handle<bevy::render::storage::ShaderStorageBuffer>,
    pub build_started: bool,
    pub ready: bool,
    pub tri_count: usize,
    pub pending_rx:
        Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<crate::bvh::ShadowBvh>>>>,
}

/// Single unified physical solar ray light (`RenderLayers::from_layers(&[0, 1])`):
/// illuminates local 3D meshes (ship hull, cockpit, Station Alpha) with exact analytical finite-disk
/// eclipses, Bruneton/Hillaire atmospheric RGB transmittance, planetary ring shadows, relativistic
/// aberration/Doppler, and crisp tight-cascade local self-shadows.
/// (All planets, moons, rings, atmospheres, and Sol evaluate their own per-pixel ray-traced shaders.)
#[derive(Component)]
pub struct SunDirectionalLight;

/// Marker component for the dynamic Relativistic Cosmic Searchlight directional light,
/// which shines intense blueshifted starlight onto the shuttle as velocity approaches c.
#[derive(Component)]
pub struct CosmicSearchlightDirectionalLight;

/// Marker component for the physical 3D shuttle cockpit canopy glass
#[derive(Component)]
pub struct CockpitCanopyGlass;

#[derive(Component)]
pub struct RunwayLight {
    pub base_emissive: LinearRgba,
    pub phase: f32,
    pub frequency: f32,
}

/// Marker on the glTF root scene entity spawned under the Shuttle
#[derive(Component)]
pub struct ShipSceneRoot;

/// Marker component for forward-facing bow floodlights / searchlights mounted on the shuttle
#[derive(Component)]
pub struct ShipFloodlight;

/// Marker component for the ventral (belly-mounted) wide landing floodlight pointing straight down (-Y)
#[derive(Component)]
pub struct ShipBellyFloodlight;

/// Marker component for the visible emissive LED lamp strip meshes on the shuttle bow
#[derive(Component)]
pub struct ShipFloodlightLed;

/// Marker component for local bow hull reflection PointLights right beside each LED emitter
#[derive(Component)]
pub struct ShipFloodlightGlow;

/// Operating mode for the shuttle's forward floodlights / searchlights (Hotkey: B)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Reflect)]
pub enum FlashlightMode {
    #[default]
    Off,
    /// Wide landing floodlight beam (15 km range, 50° cone) for low approaches & night terrain
    Flood,
    /// Adaptive planetary orbital searchlight (up to 8,000 km range, 36° cone) lighting dark hemispheres
    HighBeam,
}

/// Maximum effective illumination distance (meters) for High Beam searchlight given a body's radius.
/// Scales with object size (10× radius up to 750,000 km for gas giants), with an 8,000 km minimum
/// floor so very small objects (e.g. Phobos, Deimos, Methone) are still illuminated from afar.
pub fn high_beam_max_reach_m(body_radius_m: f64) -> f64 {
    (body_radius_m.max(0.0) * 10.0).clamp(8_000_000.0, 750_000_000.0)
}

impl FlashlightMode {
    pub fn next(&self) -> Self {
        match self {
            FlashlightMode::Off => FlashlightMode::Flood,
            FlashlightMode::Flood => FlashlightMode::HighBeam,
            FlashlightMode::HighBeam => FlashlightMode::Off,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            FlashlightMode::Off => "OFF",
            FlashlightMode::Flood => "LANDING FLOOD [CLOSE]",
            FlashlightMode::HighBeam => "HIGH BEAM [ORBITAL]",
        }
    }

    pub fn short_tag(&self) -> Option<&'static str> {
        match self {
            FlashlightMode::Off => None,
            FlashlightMode::Flood => Some("[FLOOD]"),
            FlashlightMode::HighBeam => Some("[HIGH BEAM]"),
        }
    }

    /// Returns `(intensity_lumens, range_m, inner_angle_rad, outer_angle_rad)` per bow lamp.
    /// In `HighBeam` mode, both reach and surface brightness scale with `target_body_radius_m`
    /// (brighter and longer-reaching for large planets like Planet Nine / Jupiter, while keeping
    /// an 8,000 km minimum reach floor so tiny moons and asteroids can still be lit from afar).
    pub fn spotlight_params(&self, target_surface_alt_m: f64, target_body_radius_m: f64) -> (f32, f32, f32, f32) {
        match self {
            FlashlightMode::Off => (0.0, 1.0, 0.2, 0.4),
            FlashlightMode::Flood => {
                // Gentle, wide close-range landing floodlight (0 m .. 15 km altitude).
                // Always softer than HighBeam (~1,200 lux) and scales smoothly with surface altitude
                // (min 30 m) so dark landing terrain (e.g. Haumea) stays clearly visible without flare.
                let d_eff = target_surface_alt_m.clamp(30.0, 15_000.0) as f32;
                let intensity = 900.0 * 4.0 * std::f32::consts::PI * d_eff * d_eff;
                let range = (d_eff * 3.0).clamp(15_000.0, 45_000.0);
                (
                    intensity,
                    range,
                    30.0_f32.to_radians(),
                    58.0_f32.to_radians(),
                )
            }
            FlashlightMode::HighBeam => {
                let max_reach = high_beam_max_reach_m(target_body_radius_m);
                // Smooth down to 40 m so HighBeam never flares blindingly on low approach or touchdown
                let d_eff = target_surface_alt_m.clamp(40.0, max_reach) as f32;
                // Scale surface illuminance smoothly upward with object radius so massive dark
                // hemispheres (Planet Nine, Neptune, Saturn, Jupiter) light up vividly past their curved limbs.
                let size_boost = (target_body_radius_m / 1_000_000.0)
                    .max(1.0)
                    .powf(0.35)
                    .clamp(1.0, 4.5) as f32;
                // Two bow lamps together deliver ~(2,500 * size_boost) lux at distance d_eff
                let lux_per_lamp = 1_250.0 * size_boost;
                let intensity = lux_per_lamp * 4.0 * std::f32::consts::PI * d_eff * d_eff;
                // Extend spotlight range past the curved planetary limb (d_eff + 2 * R)
                let range = ((d_eff as f64) * 3.0 + target_body_radius_m.max(0.0) * 2.0)
                    .clamp(30_000.0, 2_500_000_000.0) as f32;
                (
                    intensity,
                    range,
                    18.0_f32.to_radians(),
                    36.0_f32.to_radians(),
                )
            }
        }
    }

    /// HDR emissive brightness multiplier for the visible bow LED lamp strips
    pub fn led_brightness(&self) -> f32 {
        match self {
            FlashlightMode::Off => FLOODLIGHT_LED_OFF_BRIGHTNESS,
            FlashlightMode::Flood => FLOODLIGHT_LED_FLOOD_BRIGHTNESS,
            FlashlightMode::HighBeam => FLOODLIGHT_LED_HIGH_BEAM_BRIGHTNESS,
        }
    }

    /// Local hull reflection PointLight intensity right beside each bow LED lamp
    pub fn hull_glow_intensity(&self) -> f32 {
        match self {
            FlashlightMode::Off => 0.0,
            FlashlightMode::Flood => FLOODLIGHT_HULL_GLOW_FLOOD_INTENSITY,
            FlashlightMode::HighBeam => FLOODLIGHT_HULL_GLOW_HIGH_BEAM_INTENSITY,
        }
    }
}

/// Resource tracking the shuttle's active bow floodlight / searchlight mode
#[derive(Resource, Debug, Clone, Default)]
pub struct ShipFlashlightState {
    pub mode: FlashlightMode,
}

/// Listens for [B] to cycle ship floodlights: Off -> Landing Flood -> High Beam -> Off
/// Ignored while the simulation is paused.
pub fn ship_flashlight_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    pause: Option<Res<SimulationPause>>,
    mut state: ResMut<ShipFlashlightState>,
) {
    if pause.as_ref().map_or(false, |p| p.0) {
        return;
    }
    if keyboard.just_pressed(KeyCode::KeyB) {
        state.mode = state.mode.next();
    }
}

/// Synchronizes bow SpotLights, ventral landing floodlight, visible LED strip emissive glow,
/// and local bow hull PointLights.
///
/// Bow spotlight power & reach adapt purely to what is physically **in front of the ship's beam**
/// (line-of-sight cone scan across celestial bodies & stations), completely independent of your
/// `[T]` navigation lock:
/// - Big planets in front of you receive strong, wide-reaching illumination (`size_boost` + `max_reach`).
/// - Smaller moons or close stations in front of you receive gentler, appropriately scaled light.
/// - Sub-pixel distant specks (e.g. Station Alpha from thousands of km away) never steal beam focus
///   from a resolved planet behind them.
pub fn ship_flashlight_update_system(
    state: Res<ShipFlashlightState>,
    nav: Option<Res<crate::navigation::NavigationComputer>>,
    shuttle_query: Query<(&UniversalPosition, &Transform), (With<Shuttle>, Without<ShipFloodlight>, Without<ShipBellyFloodlight>)>,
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
            Without<ShipFloodlight>,
            Without<crate::celestial::PrimaryStar>,
            Without<crate::raytrace::GravitatingCompactObject>,
        ),
    >,
    mut lights_query: Query<(&mut SpotLight, Option<&mut Transform>), (With<ShipFloodlight>, Without<ShipBellyFloodlight>, Without<Shuttle>)>,
    mut belly_query: Query<&mut SpotLight, (With<ShipBellyFloodlight>, Without<ShipFloodlight>)>,
    mut glow_query: Query<&mut PointLight, With<ShipFloodlightGlow>>,
    led_query: Query<&MeshMaterial3d<StandardMaterial>, With<ShipFloodlightLed>>,
    mut materials: Option<ResMut<Assets<StandardMaterial>>>,
) {
    // Pitch bow spotlights slightly further downward in Flood mode (-15 deg) for terrain ahead,
    // and straight forward (-3 deg) in HighBeam mode for orbital illumination.
    let bow_pitch_rad = match state.mode {
        FlashlightMode::Flood => -15.0_f32.to_radians(),
        _ => -3.0_f32.to_radians(),
    };
    let bow_rot = Quat::from_rotation_x(bow_pitch_rad);
    let cone_outer_rad: f64 = match state.mode {
        FlashlightMode::Flood => 58.0_f64.to_radians(),
        _ => 36.0_f64.to_radians(),
    };
    const CENTER_CONE_RAD: f64 = 0.14; // ~8 deg around beam centerline
    const RESOLVED_MIN_ANG_R: f64 = 0.003; // ~0.34 deg diameter (~25 km for Station Alpha, ~580,000 km for Luna)

    // Ventral belly landing floodlight always tracks the surface directly beneath the ship
    let closest_alt = nav
        .as_ref()
        .and_then(|n| n.closest_altitude_m)
        .unwrap_or(50_000.0);
    let closest_radius = nav
        .as_ref()
        .map(|n| n.closest_body_radius_m)
        .unwrap_or(1_000_000.0);

    // Pure line-of-sight scan: find the surface physically illuminated in front of the ship's nose
    let mut best_center_resolved: Option<(f64, f64, f64)> = None; // (surface_alt, radius, slant_alt)
    let mut best_cone_resolved: Option<(f64, f64, f64)> = None;
    let mut best_center_any: Option<(f64, f64, f64)> = None;

    if let Ok((shuttle_upos, shuttle_tf)) = shuttle_query.get_single() {
        let beam_world_dir = (shuttle_tf.rotation * bow_rot * Vec3::NEG_Z)
            .normalize()
            .as_dvec3();

        for (_ent, body_upos, body, ellipsoid_opt, body_tf_opt) in bodies_query.iter() {
            let rel = body_upos.0 - shuttle_upos.0;
            let dist = rel.length();
            if dist < 1.0 {
                continue;
            }
            let to_body = rel / dist;
            // Exact directional surface radius for triaxial ellipsoids (e.g. Haumea 1161 x 513 x 852 km,
            // Methone, Phobos, Deimos) so polar approaches don't prematurely clamp to 0 m altitude and
            // equatorial tip/waist landings don't blast 15 km max floodlight glare on touchdown.
            let surf_r = if let (Some(ellipsoid), Some(body_tf)) = (ellipsoid_opt, body_tf_opt) {
                let local_dir = body_tf.rotation.as_dquat().inverse() * (-to_body);
                ellipsoid.surface_radius_in_local_dir(local_dir).max(1.0)
            } else {
                body.physical_radius.max(1.0)
            };
            let r_size = ellipsoid_opt
                .map(|e| e.radii.max_element().max(1.0))
                .unwrap_or_else(|| body.physical_radius.max(1.0));
            let alt = (dist - surf_r).max(0.0);

            // Check whether this body lies within High Beam's smooth falloff envelope
            let reach = high_beam_max_reach_m(r_size);
            let full_falloff = reach * 3.0 + r_size * 2.0;
            if alt > full_falloff * 1.1 {
                continue;
            }

            let cos_angle = to_body.dot(beam_world_dir).clamp(-1.0, 1.0);
            let angle = cos_angle.acos();
            let ang_r = (surf_r.max(r_size) / dist).clamp(0.0, 1.0).asin();

            // Must overlap the spotlight's outer cone
            if angle > cone_outer_rad + ang_r {
                continue;
            }

            // Compute exact forward slant distance to the illuminated surface along the beam
            let slant_alt = alt / cos_angle.clamp(0.30, 1.0);
            let in_center = angle <= CENTER_CONE_RAD + ang_r;
            let resolved = ang_r >= RESOLVED_MIN_ANG_R;

            if resolved && in_center {
                if best_center_resolved.map_or(true, |(b_alt, _, _)| alt < b_alt) {
                    best_center_resolved = Some((alt, r_size, slant_alt));
                }
            } else if resolved {
                if best_cone_resolved.map_or(true, |(b_alt, _, _)| alt < b_alt) {
                    best_cone_resolved = Some((alt, r_size, slant_alt));
                }
            } else if in_center {
                if best_center_any.map_or(true, |(b_alt, _, _)| alt < b_alt) {
                    best_center_any = Some((alt, r_size, slant_alt));
                }
            }
        }
    }

    let (bow_slant_alt, body_radius) = if let Some((_, r, slant)) = best_center_resolved
        .or(best_cone_resolved)
        .or(best_center_any)
    {
        (slant, r)
    } else {
        // Looking into empty space (or minimal headless test without Shuttle/CelestialBody):
        // smoothly retain closest body scale without depending on the [T] nav target.
        let mut slant = closest_alt;
        if let (Ok((shuttle_upos, shuttle_tf)), Some(c_ent)) = (
            shuttle_query.get_single(),
            nav.as_ref().and_then(|n| n.closest_body_entity),
        ) {
            if let Ok((_, body_upos, _, _, _)) = bodies_query.get(c_ent) {
                let to_body = (body_upos.0 - shuttle_upos.0).normalize_or_zero().as_vec3();
                if to_body.length_squared() > 0.5 {
                    let beam_world_dir = (shuttle_tf.rotation * bow_rot * Vec3::NEG_Z).normalize();
                    let cos_down = beam_world_dir.dot(to_body).clamp(0.30, 1.0) as f64;
                    slant = closest_alt / cos_down;
                }
            }
        }
        (slant, closest_radius)
    };

    let (intensity, range, inner_angle, outer_angle) =
        state.mode.spotlight_params(bow_slant_alt, body_radius);
    for (mut spot, tf_opt) in lights_query.iter_mut() {
        spot.intensity = intensity;
        spot.range = range;
        spot.inner_angle = inner_angle;
        spot.outer_angle = outer_angle;
        if let Some(mut tf) = tf_opt {
            tf.rotation = bow_rot;
        }
    }

    // Ventral belly landing floodlight (pointing straight down -Y at dot(N,L)=1.0):
    // Keeps the exact landing zone beneath the ship clearly lit on pitch-black worlds (like Haumea)
    // from 20 km all the way down to 0 m touchdown without poking underground.
    let (belly_intensity, belly_range) = match state.mode {
        FlashlightMode::Off => (0.0, 1.0),
        FlashlightMode::Flood => {
            let d = closest_alt.clamp(22.0, 20_000.0) as f32;
            (1_400.0 * 4.0 * std::f32::consts::PI * d * d, (d * 3.5).clamp(15_000.0, 70_000.0))
        }
        FlashlightMode::HighBeam => {
            if closest_alt < 25_000.0 {
                let d = closest_alt.clamp(25.0, 25_000.0) as f32;
                (1_800.0 * 4.0 * std::f32::consts::PI * d * d, (d * 3.5).clamp(15_000.0, 85_000.0))
            } else {
                (0.0, 1.0)
            }
        }
    };
    for mut belly in belly_query.iter_mut() {
        belly.intensity = belly_intensity;
        belly.range = belly_range;
    }

    let glow_intensity = state.mode.hull_glow_intensity();
    for mut glow in glow_query.iter_mut() {
        glow.intensity = glow_intensity;
    }

    if let Some(ref mut mats) = materials {
        let led_br = state.mode.led_brightness();
        let emissive = LinearRgba::rgb(
            FLOODLIGHT_LED_COLOR.red * led_br,
            FLOODLIGHT_LED_COLOR.green * led_br,
            FLOODLIGHT_LED_COLOR.blue * led_br,
        );
        let base_color = if led_br > 0.0 {
            Color::srgb(0.95, 0.98, 1.0)
        } else {
            Color::srgb(0.08, 0.10, 0.14) // Dark unlit headlamp glass when OFF
        };
        for mat_handle in led_query.iter() {
            if let Some(mat) = mats.get_mut(&mat_handle.0) {
                mat.emissive = emissive;
                mat.base_color = base_color;
            }
        }
    }
}

pub fn spawn_world(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    (mut materials, mut rcs_materials, mut main_plume_materials): (
        ResMut<Assets<StandardMaterial>>,
        ResMut<Assets<RcsPlumeMaterial>>,
        ResMut<Assets<MainEnginePlumeMaterial>>,
    ),
    mut unified_flat_materials: ResMut<Assets<crate::stars::UnifiedSkyFlatMaterial>>,
    mut unified_curved_materials: ResMut<Assets<crate::stars::UnifiedSkyCurvedMaterial>>,
    mut star_materials: ResMut<Assets<crate::stars::RelativisticStarMaterial>>,
    mut storage_buffers: ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>,
    mut celestial_mats: crate::celestial::CelestialMaterialAssets,
    mut earth_surface_materials: ResMut<Assets<crate::celestial::EarthSurfaceMaterial>>,
    mut earth_clouds_materials: ResMut<Assets<crate::celestial::EarthCloudsMaterial>>,
    atmo_luts: Res<crate::atmosphere::AtmosphereLutBank>,
    planck_lut: Res<crate::relativity::PlanckSpectralLut>,
    asset_server: Res<AssetServer>,
    mut loading_tracker: Option<ResMut<crate::ui::StartupLoadingTracker>>,
    epoch: Option<Res<crate::ephemeris::RealTimeEpoch>>,
) {
    let active_epoch = epoch.map(|e| *e).unwrap_or_else(crate::ephemeris::RealTimeEpoch::now);
    let j2000_days = active_epoch.j2000_days_at_t0;
    info!(
        "[Ephemeris] Offline J2000 Solar System Epoch: {} (JD {:.4}, J2000 + {:.4} d)",
        crate::ephemeris::format_utc_timestamp(active_epoch.unix_secs_at_t0),
        active_epoch.julian_date_at_t0(),
        j2000_days
    );
    // 1a. Unified Physical Solar Ray Light (Layers 0 & 1: Corvette hull + Station Alpha):
    // Driven by `crate::lighting::eval_solar_ray_at_point` (real finite-disk eclipses including
    // irregular 3D moons, Bruneton/Hillaire atmospheric RGB transmittance, ring shadows, and
    // aberration/Doppler). Uses 4 dynamically camera-fitted shadow cascades (`update_ship_shadow_cascades_system`)
    // so the entire 168 m Corvette retains crisp, acne-free self-shadows at every chase distance & zoom.
    commands.spawn((
        SunDirectionalLight,
        RenderLayers::from_layers(&[0, 1]),
        DirectionalLight {
            illuminance: 4_500.0,
            color: Color::srgb(1.0, 1.0, 1.0),
            shadows_enabled: true,
            shadow_depth_bias: 0.015,
            shadow_normal_bias: 0.95,
            ..default()
        },
        compute_ship_shadow_cascades(35.0),
        Transform::from_xyz(0.0, 50.0, 200.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 1c. Dynamic Relativistic Sky Directional Light (physically integrated & planet-occluded sky beaming + self-shadows)
    commands.spawn((
        CosmicSearchlightDirectionalLight,
        RenderLayers::from_layers(&[0, 1]),
        DirectionalLight {
            illuminance: 0.0,
            color: Color::srgb(0.35, 0.65, 1.0),
            shadows_enabled: false,
            shadow_depth_bias: 0.015,
            shadow_normal_bias: 0.95,
            ..default()
        },
        compute_ship_shadow_cascades(35.0),
        Transform::from_xyz(0.0, 0.0, -150.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 1b. Initialize placeholder GPU storage buffers for the Corvette's software-BVH shadow &
    //     plume-occlusion pass. Populated in-place once the background BVH builder finishes.
    let ship_bvh_nodes = storage_buffers.add(
        bevy::render::storage::ShaderStorageBuffer::from(vec![crate::bvh::GpuBvhNode {
            aabb_min: Vec3::ZERO,
            left_first: 1,
            aabb_max: Vec3::ZERO,
            tri_count: 0,
        }]),
    );
    let ship_bvh_tris = storage_buffers.add(
        bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::bvh::GpuShadowTriangle::default(),
        ]),
    );
    let local_occluders_handle = storage_buffers.add(
        bevy::render::storage::ShaderStorageBuffer::from(vec![
            crate::lighting::GpuLocalShadowOccluder::default(),
        ]),
    );

    // 2. Spawn the Player's Space Shuttle with Universal Coordinates
    spawn_shuttle(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut rcs_materials,
        &mut main_plume_materials,
        &mut storage_buffers,
        ship_bvh_nodes.clone(),
        ship_bvh_tris.clone(),
        &asset_server,
        loading_tracker.as_deref_mut(),
        j2000_days,
    );

    // 3. Spawn the Single Unified Relativistic Sky & Geodesic Pass:
    //    ONE 3D Milky Way + Sgr A* Nuclear Cluster spatial catalog & 6-level mip pyramid shared 1:1
    //    between open space (`UnifiedSkyFlatDome`), curved GR spacetime (`UnifiedSkyCurvedDome`),
    //    and per-pixel ship hull reflections (`ShipRelativisticSkyMaterial`).
    let star_catalog_gpu = crate::stars::spawn_unified_sky(
        &mut commands,
        &mut meshes,
        &mut unified_flat_materials,
        &mut unified_curved_materials,
        &mut star_materials,
        &mut storage_buffers,
        &planck_lut,
    );

    commands.insert_resource(ShipShadowBvhGpu {
        nodes_handle: ship_bvh_nodes,
        tris_handle: ship_bvh_tris,
        local_occluders_handle,
        build_started: false,
        ready: false,
        tri_count: 0,
        pending_rx: None,
    });

    // 4. Spawn 1:1 Scale Authentic Solar System at real-world UTC epoch (Default Universe Mode)
    crate::celestial::spawn_realistic_solar_system(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut celestial_mats,
        &mut earth_surface_materials,
        &mut earth_clouds_materials,
        &atmo_luts,
        &planck_lut,
        &star_catalog_gpu,
        &asset_server,
        loading_tracker.as_deref_mut(),
        j2000_days,
    );
}

// ==============================================================================
// SHIP ENGINE RECTANGLES CONFIGURATION (Federal Corvette - 8 Thruster Slats)
// ==============================================================================
// 1. Dimensions of the rectangular thrusters [Width (X), Height (Y), Depth (Z)]:
pub const ENGINE_SLAT_SIZE: Vec3 = Vec3::new(10.25, 1.05, 0.40);

// 2. Left Engine Thruster Slats: [X, Y, Z] coordinates for each of the 4 rectangles:
pub const LEFT_ENGINE_SLAT_POSITIONS: [[f32; 3]; 4] = [
    [-18.45, -1.05, 79.1],  // Left Slat 1 (Top)
    [-18.45, -2.45, 79.1],  // Left Slat 2 (Upper-mid)
    [-18.45, -3.82, 79.1],  // Left Slat 3 (Lower-mid)
    [-18.45, -5.20, 79.1],  // Left Slat 4 (Bottom)
];

// 3. Right Engine Thruster Slats: [X, Y, Z] coordinates for each of the 4 rectangles:
pub const RIGHT_ENGINE_SLAT_POSITIONS: [[f32; 3]; 4] = [
    [ 18.45, -1.05, 79.1],  // Right Slat 1 (Top)
    [ 18.45, -2.45, 79.1],  // Right Slat 2 (Upper-mid)
    [ 18.45, -3.82, 79.1],  // Right Slat 3 (Lower-mid)
    [ 18.45, -5.20, 79.1],  // Right Slat 4 (Bottom)
];

// ==============================================================================
// SHIP BOW FLOODLIGHT LED CONFIGURATION (Federal Corvette - 2 Bow Headlamps)
// ==============================================================================
// 1. Dimensions of each visible LED lamp strip [Width (X), Height (Y), Depth (Z)]:
pub const FLOODLIGHT_LED_SIZE: Vec3 = Vec3::new(5.1, 0.85, 0.5);

// 2. Positions [X, Y, Z] for Left and Right bow LED strips & SpotLight origins (-Z is forward toward the nose, +Y is up, ±X is starboard/port):
pub const FLOODLIGHT_LED_POSITIONS: [[f32; 3]; 2] = [
    [-7.22, -1.86, -83.51], // Left Bow LED
    [ 7.22, -1.86, -83.51], // Right Bow LED
];

// 3. LED Mesh Rotations in DEGREES [Pitch (X), Yaw (Y), Roll (Z)] for Left and Right LEDs:
//    - Pitch (X): tilts up/down vertically
//    - Yaw   (Y): angles sideways horizontally along the tapered bow (mirror sign for Left vs Right)
//    - Roll  (Z): tilts diagonally sideways in the front plane (mirror sign for Left vs Right)
//    (Only rotates the visible LED mesh; the SpotLight beam continues aiming straight forward.)
pub const FLOODLIGHT_LED_ROTATIONS_DEG: [[f32; 3]; 2] = [
    [0.0,  45.0,  0.0], // Left Bow LED  [Pitch X, Yaw Y, Roll Z]
    [0.0,  -45.0,  0.0], // Right Bow LED [Pitch X, Yaw Y, Roll Z]
];

// 4. LED Emissive Color & HDR Brightness (drives visible LED glow & bloom):
pub const FLOODLIGHT_LED_COLOR: LinearRgba = LinearRgba::rgb(0.92, 0.96, 1.0);
pub const FLOODLIGHT_LED_OFF_BRIGHTNESS: f32 = 0.1;
pub const FLOODLIGHT_LED_FLOOD_BRIGHTNESS: f32 = 6.0;       // Subtle, crisp LED glow in Flood mode
pub const FLOODLIGHT_LED_HIGH_BEAM_BRIGHTNESS: f32 = 28.0;  // Strong HDR bloom emitter in High Beam

// 5. Local bow hull reflection PointLight intensity (illuminates nearby hull around each LED):
pub const FLOODLIGHT_HULL_GLOW_FLOOD_INTENSITY: f32 = 28_000.0;
pub const FLOODLIGHT_HULL_GLOW_HIGH_BEAM_INTENSITY: f32 = 120_000.0;
pub const FLOODLIGHT_HULL_GLOW_RANGE: f32 = 40.0;

// ==============================================================================
// SHIP RCS ATTITUDE-CONTROL THRUSTER CONFIGURATION (Federal Corvette - 22 Nozzles)
// ==============================================================================
// 1. Global RCS plume dimensions & independent shape radius scales:
//    - RCS_CIRCULAR_RADIUS_SCALE: Multiplier on the 20 circular fan dishes' plume width
//    - RCS_LOUVER_RADIUS_SCALE:   Multiplier on the 2 diagonal bow side louvers' plume width
//    - RCS_PLUME_MAX_LENGTH:      Base maximum exhaust jet length in meters (decrease for shorter plumes)
pub const RCS_CIRCULAR_RADIUS_SCALE: f32 = 0.9;
pub const RCS_LOUVER_RADIUS_SCALE: f32 = 1.0;
pub const RCS_PLUME_MAX_LENGTH: f32 = 8.0;

// 2. Global RCS plasma/fire plume colors (standard sRGB 0.0..1.0), HDR bloom strength, & hull glow:
//    Standard sRGB converts nonlinearly into rich linear HDR so ACES tonemapping and Bloom
//    preserve vibrant colored halos instead of washing out to white.
pub const RCS_PLUME_COLOR: Color = Color::srgb(0.7, 0.8, 1.0);
pub const RCS_PLUME_CORE_COLOR: Color = Color::srgb(0.58, 0.69, 1.0);
pub const RCS_PLUME_EMISSIVE_STRENGTH: f32 = 10.0;
pub const RCS_HULL_LIGHT_INTENSITY: f32 = 220_000.0;

/// Physical aperture shape matching the Federal Corvette 3D hull geometry (`assets/models/ship.glb`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RcsNozzleShape {
    /// Recessed circular dorsal/ventral turbine dish (`~1.76 m` inner white fan blade diameter).
    CircularDish,
    /// Slanted rectangular louver bay on the port bow flank (sheared flush to the hull bevel).
    RectangularLouverPort,
    /// Slanted rectangular louver bay on the starboard bow flank (mirrored shear flush to the hull bevel).
    RectangularLouverStarboard,
}

/// Configuration for a single RCS attitude-control thruster nozzle extracted from `models/ship.glb`.
/// - `pos`:           Local hull blade/louver plane `[X, Y, Z]` in meters (`-Z` bow, `+Z` stern, `+Y` top, `-Y` belly, `-X` port, `+X` starboard)
/// - `exhaust_dir`:   Unit vector `[X, Y, Z]` pointing OUT of the nozzle (reaction force is `-exhaust_dir`)
/// - `aperture_half`: Half-size `[half_width_x, half_height_z]` of the active thruster mouth in meters
/// - `length_scale`:  Per-nozzle multiplier on `RCS_PLUME_MAX_LENGTH`
/// - `shape`:         Circular dish vs rounded-rectangular louver plume geometry
#[derive(Debug, Clone, Copy)]
pub struct RcsNozzleSpec {
    #[allow(dead_code)]
    pub label: &'static str,
    pub pos: [f32; 3],
    pub exhaust_dir: [f32; 3],
    pub aperture_half: [f32; 2],
    pub length_scale: f32,
    pub shape: RcsNozzleShape,
}

// 3. All 22 real modeled RCS nozzles (8 dorsal circular + 12 ventral circular + 2 diagonal bow louvers):
//    Circular dishes are anchored directly inside the recessed white turbine fan plane (recessed
//    slightly inward along `-exhaust_dir`) with uniform inner-fan aperture radius so gas exits strictly
//    from the white fan blades without spilling onto the outer black bezel ring.
pub const RCS_THRUSTER_NOZZLES: &[RcsNozzleSpec] = &[
    // --- 8 DORSAL CIRCULAR DISHES (Top view) ---
    RcsNozzleSpec { label: "Bow Fwd Dorsal Port",       pos: [ -7.86,   2.26, -72.64], exhaust_dir: [-0.348,  0.930, -0.119], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Bow Fwd Dorsal Starboard",  pos: [  7.86,   2.26, -72.64], exhaust_dir: [ 0.348,  0.930, -0.119], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Bow Mid Dorsal Port",       pos: [-13.77,   3.27, -39.43], exhaust_dir: [-0.378,  0.923, -0.070], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Bow Mid Dorsal Starboard",  pos: [ 13.77,   3.27, -39.43], exhaust_dir: [ 0.378,  0.923, -0.070], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Wing Mid Dorsal Port",      pos: [-24.43,   5.91,  21.92], exhaust_dir: [-0.283,  0.958, -0.045], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Wing Mid Dorsal Starboard", pos: [ 24.43,   5.91,  21.92], exhaust_dir: [ 0.283,  0.958, -0.045], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Stern Dorsal Port",         pos: [-23.65,   5.96,  72.76], exhaust_dir: [-0.192,  0.981,  0.002], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Stern Dorsal Starboard",    pos: [ 23.65,   5.96,  72.76], exhaust_dir: [ 0.192,  0.981,  0.002], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    // --- 12 VENTRAL CIRCULAR DISHES (Bottom view) ---
    RcsNozzleSpec { label: "Bow Fwd Ventral Port",      pos: [ -7.86,  -6.04, -72.64], exhaust_dir: [-0.348, -0.930, -0.119], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Bow Fwd Ventral Starboard", pos: [  7.86,  -6.04, -72.64], exhaust_dir: [ 0.348, -0.930, -0.119], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Bow Mid Ventral Port",      pos: [-13.77,  -7.05, -39.43], exhaust_dir: [-0.378, -0.923, -0.070], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Bow Mid Ventral Starboard", pos: [ 13.77,  -7.05, -39.43], exhaust_dir: [ 0.378, -0.923, -0.070], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Belly Fwd Ventral Port",    pos: [ -5.84, -11.43, -12.48], exhaust_dir: [-0.041, -0.998, -0.057], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Belly Fwd Ventral Starboard",pos:[  5.84, -11.43, -12.48], exhaust_dir: [ 0.041, -0.998, -0.057], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Wing Mid Ventral Port",     pos: [-23.16,  -8.47,  21.47], exhaust_dir: [-0.214, -0.975, -0.055], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Wing Mid Ventral Starboard",pos: [ 23.16,  -8.47,  21.47], exhaust_dir: [ 0.214, -0.975, -0.055], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Belly Aft Ventral Port",    pos: [ -4.18, -13.03,  28.01], exhaust_dir: [ 0.000, -1.000,  0.000], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Belly Aft Ventral Starboard",pos:[  4.18, -13.03,  28.01], exhaust_dir: [ 0.000, -1.000,  0.000], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Stern Wing Ventral Port",   pos: [-26.95,  -8.98,  60.15], exhaust_dir: [-0.140, -0.990,  0.028], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    RcsNozzleSpec { label: "Stern Wing Ventral Starboard",pos:[ 26.95, -8.98,  60.15], exhaust_dir: [ 0.140, -0.990,  0.028], aperture_half: [0.88, 0.88], length_scale: 0.5, shape: RcsNozzleShape::CircularDish },
    // --- 2 BOW DIAGONAL RETRO / YAW / STRAFE LOUVERS (Side view) ---
    // Puffs spawn across the full slanted metallic louver grille (`pos = [±16.12, -1.65, -43.00]`)
    // and shoot sharply forward-diagonal (~12 deg outward from -Z: `[±sin(12°), 0, -cos(12°)]`).
    // To adjust their outward angle, change `exhaust_dir` (`X` = sideways spread, `-Z` = forward aim).
    RcsNozzleSpec { label: "Bow Diagonal Louver Port",     pos: [-16.12, -1.65, -43.00], exhaust_dir: [-0.210,  0.000, -0.978], aperture_half: [1.05, 0.92], length_scale: 1.35, shape: RcsNozzleShape::RectangularLouverPort },
    RcsNozzleSpec { label: "Bow Diagonal Louver Starboard",pos: [ 16.12, -1.65, -43.00], exhaust_dir: [ 0.210,  0.000, -0.978], aperture_half: [1.05, 0.92], length_scale: 1.35, shape: RcsNozzleShape::RectangularLouverStarboard },
];

/// Builds all 22 physical `RcsNozzleEmitter` entries from `RCS_THRUSTER_NOZZLES`, computing
/// each nozzle's exact local aperture tangent plane (circular blade disk or slanted bow louver
/// grille), reaction force direction (`-exhaust_dir`), and reaction torque axis (`pos x force`).
pub fn build_rcs_nozzle_emitters() -> Vec<RcsNozzleEmitter> {
    RCS_THRUSTER_NOZZLES
        .iter()
        .map(|spec| {
            let nozzle_pos = Vec3::from_array(spec.pos);
            let exhaust_dir = Vec3::from_array(spec.exhaust_dir).normalize_or_zero();
            let (force_dir, torque_axis) = match spec.shape {
                RcsNozzleShape::CircularDish => {
                    let f = -exhaust_dir;
                    (f, nozzle_pos.cross(f).normalize_or_zero())
                }
                RcsNozzleShape::RectangularLouverPort | RcsNozzleShape::RectangularLouverStarboard => {
                    // Dedicated forward-facing retro louvers: fire strictly for reverse thrust [S]
                    // and forward retro-braking [X] (off during pitch, yaw, roll, and Q/D strafe).
                    (Vec3::Z, Vec3::ZERO)
                }
            };

            let (aperture_u, aperture_v, spawn_half_u, spawn_half_v, puff_start_radius, is_rectangular) =
                match spec.shape {
                    RcsNozzleShape::CircularDish => {
                        let ref_axis = if exhaust_dir.z.abs() < 0.9 {
                            Vec3::Z
                        } else {
                            Vec3::X
                        };
                        let u = ref_axis.cross(exhaust_dir).normalize_or_zero();
                        let v = exhaust_dir.cross(u).normalize_or_zero();
                        let r = spec.aperture_half[0] * RCS_CIRCULAR_RADIUS_SCALE;
                        (u, v, r * 0.36, r * 0.36, r * 0.68, false)
                    }
                    RcsNozzleShape::RectangularLouverPort => {
                        // Slanted port hull louver face runs along (-0.33, 0, +0.944) horizontally and +Y vertically
                        let u = Vec3::new(-0.33, 0.0, 0.944).normalize();
                        let v = Vec3::Y;
                        let su = spec.aperture_half[0] * RCS_LOUVER_RADIUS_SCALE;
                        let sv = spec.aperture_half[1] * RCS_LOUVER_RADIUS_SCALE;
                        (u, v, su * 0.72, sv * 0.72, 0.68 * RCS_LOUVER_RADIUS_SCALE, true)
                    }
                    RcsNozzleShape::RectangularLouverStarboard => {
                        // Mirrored slanted starboard hull louver face
                        let u = Vec3::new(0.33, 0.0, 0.944).normalize();
                        let v = Vec3::Y;
                        let su = spec.aperture_half[0] * RCS_LOUVER_RADIUS_SCALE;
                        let sv = spec.aperture_half[1] * RCS_LOUVER_RADIUS_SCALE;
                        (u, v, su * 0.72, sv * 0.72, 0.68 * RCS_LOUVER_RADIUS_SCALE, true)
                    }
                };

            RcsNozzleEmitter {
                nozzle_pos,
                exhaust_dir,
                aperture_u,
                aperture_v,
                spawn_half_u,
                spawn_half_v,
                puff_start_radius,
                length_scale: spec.length_scale,
                is_rectangular,
                torque_axis,
                force_dir,
                emit_accum: 0.0,
                was_firing: false,
            }
        })
        .collect()
}

/// Creates an initial empty triangle-list mesh used by `RcsParticleCloud` for single-draw-call
/// batched 3D volumetric gas puff billboards.
fn build_empty_rcs_cloud_mesh() -> Mesh {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<[f32; 3]>::new());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, Vec::<[f32; 3]>::new());
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, Vec::<[f32; 2]>::new());
    mesh.insert_indices(Indices::U32(Vec::new()));
    mesh
}

fn spawn_shuttle(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    rcs_materials: &mut ResMut<Assets<RcsPlumeMaterial>>,
    main_plume_materials: &mut ResMut<Assets<MainEnginePlumeMaterial>>,
    storage_buffers: &mut ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>,
    ship_bvh_nodes: Handle<bevy::render::storage::ShaderStorageBuffer>,
    ship_bvh_tris: Handle<bevy::render::storage::ShaderStorageBuffer>,
    asset_server: &Res<AssetServer>,
    mut loading_tracker: Option<&mut crate::ui::StartupLoadingTracker>,
    j2000_days: f64,
) {
    // Engine Slat Material (4 glowing horizontal rectangular emitter bars per engine)
    let engine_slat_material = materials.add(StandardMaterial {
        base_color: Color::LinearRgba(LinearRgba::new(
            1.0 * crate::flight::ENGINE_SLAT_LUM_IDLE,
            0.55 * crate::flight::ENGINE_SLAT_LUM_IDLE,
            0.15 * crate::flight::ENGINE_SLAT_LUM_IDLE,
            1.0,
        )),
        emissive: LinearRgba::rgb(
            1.0 * crate::flight::ENGINE_SLAT_LUM_IDLE,
            0.55 * crate::flight::ENGINE_SLAT_LUM_IDLE,
            0.15 * crate::flight::ENGINE_SLAT_LUM_IDLE,
        ),
        unlit: true,
        ..default()
    });

    // Root Shuttle Entity at Universal Coordinates:
    // Spawns in orbit around Terra at the active real-world UTC epoch, overlooking Terra on the right and Sol on the left
    let (spawn_pos, spawn_rot, spawn_vel) = crate::celestial::realistic_earth_orbital_spawn_at_epoch(j2000_days);
    let mut initial_rel_state = RelativisticState::default();
    initial_rel_state.rapidity = crate::relativity::rapidity_from_velocity(spawn_vel, crate::relativity::REAL_C);
    initial_rel_state.update_from_rapidity(crate::relativity::REAL_C);

    let initial_kinematics =
        crate::relativity::RelativisticKinematics::from_velocity(spawn_vel, crate::relativity::REAL_C);

    let shuttle_entity = commands
        .spawn((
            Shuttle::default(),
            initial_rel_state,
            initial_kinematics,
            UniversalPosition(spawn_pos),
            Transform::from_rotation(spawn_rot),
            Visibility::default(),
        ))
        .id();

    // Shuttle Meshes & Model Hierarchy
    commands.entity(shuttle_entity).with_children(|parent| {
        // 1. 3D Ship glTF Model (Federal Corvette: 168m x 87m x 28m)
        // Scaled to 1:1 true scale (0.01 scale for cm-modeled glTF)
        // The glTF file already contains Sketchfab's root transform orienting -Z forward and +Y up
        let ship_scene_handle = asset_server.load("models/ship.glb#Scene0");
        if let Some(ref mut tracker) = loading_tracker {
            tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
                label: "Federal Corvette Airframe (models/ship.glb)".to_string(),
                id: ship_scene_handle.id().untyped(),
            });
        }

        parent.spawn((
            ShipSceneRoot,
            SceneRoot(ship_scene_handle),
            Transform::from_scale(Vec3::splat(0.01)),
        ));

        // Shared rectangular mesh geometry for all 8 thruster slats
        let slat_mesh = meshes.add(Cuboid::new(
            ENGINE_SLAT_SIZE.x,
            ENGINE_SLAT_SIZE.y,
            ENGINE_SLAT_SIZE.z,
        ));

        // Shared unit-cube volume mesh and per-engine ray-marched volumetric fire materials
        // (separate handles allow exact per-engine ground-plane heights when banked near a surface)
        let main_plume_mesh = meshes.add(Cuboid::new(1.0, 1.0, 1.0));
        let shared_ghosts_buf = storage_buffers.add(
            bevy::render::storage::ShaderStorageBuffer::from(vec![GpuDetachedPlume::default()]),
        );
        let initial_plume_mat = MainEnginePlumeMaterial {
            uniform_data: MainEnginePlumeUniformData {
                color_and_strength: Vec4::new(
                    1.0,
                    0.48,
                    0.10,
                    crate::flight::MAIN_PLUME_STRENGTH_IDLE,
                ),
                core_and_time: Vec4::new(1.0, 0.82, 0.68, 0.0),
                throttle_and_dims: Vec4::new(
                    0.0,
                    crate::flight::MAIN_PLUME_BOX_WIDTH,
                    crate::flight::MAIN_PLUME_BOX_HEIGHT,
                    crate::flight::MAIN_PLUME_LEN_IDLE,
                ),
                bend_and_visor: Vec4::new(0.0, 0.0, 1.0, 0.0),
                ground_plane: Vec4::new(0.0, 0.0, 0.0, 1.0e6),
                active_and_meta: Vec4::new(
                    crate::flight::MAIN_PLUME_LEN_IDLE,
                    0.0,
                    0.0,
                    0.0,
                ),
                engine_origin_and_wash: Vec4::new(-18.45, -3.125, 80.08, 0.0),
            },
            ghosts: shared_ghosts_buf,
            ship_bvh_nodes,
            ship_bvh_tris,
        };
        let main_plume_mat_l = main_plume_materials.add(initial_plume_mat.clone());
        let main_plume_mat_r = main_plume_materials.add(initial_plume_mat);

        // 2. LEFT ENGINE (4 Glowing Rectangular Slats + Volumetric 3D Fire Plume + Hot Stern Lights)
        for &[x, y, z] in &LEFT_ENGINE_SLAT_POSITIONS {
            parent.spawn((
                EngineSlat,
                NotShadowCaster,
                RenderLayers::layer(1),
                Mesh3d(slat_mesh.clone()),
                MeshMaterial3d(engine_slat_material.clone()),
                Transform::from_xyz(x, y, z),
            ));
        }
        parent.spawn((
            EnginePlume {
                center_x: -18.45,
                center_y: -3.125,
                nozzle_z: 80.08,
            },
            NotShadowCaster,
            NoFrustumCulling,
            RenderLayers::layer(1),
            Mesh3d(main_plume_mesh.clone()),
            MeshMaterial3d(main_plume_mat_l),
            Transform::from_xyz(-18.45, -3.125, 80.08 + crate::flight::MAIN_PLUME_LEN_IDLE * 0.5)
                .with_scale(Vec3::new(
                    crate::flight::MAIN_PLUME_BOX_WIDTH,
                    crate::flight::MAIN_PLUME_BOX_HEIGHT,
                    crate::flight::MAIN_PLUME_LEN_IDLE,
                )),
        ));

        // Left Engine Aft Plume Light (Layer 0 only: illuminates nearby Station Alpha & asteroids;
        // ship hull reflections are evaluated with exact Corvette BVH shadowing in ship_sky_ibl.wgsl
        // and planetary surfaces receive MainEngineLightState in their ray-traced shaders)
        parent.spawn((
            EngineBayLight { base_intensity: 24_000_000.0 },
            RenderLayers::layer(0),
            PointLight {
                color: Color::srgb(1.0, 0.52, 0.12),
                intensity: 1_920_000.0,
                range: 180.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(-18.45, -3.125, 82.5),
        ));

        // 3. RIGHT ENGINE (4 Glowing Rectangular Slats + Volumetric 3D Fire Plume + Hot Stern Lights)
        for &[x, y, z] in &RIGHT_ENGINE_SLAT_POSITIONS {
            parent.spawn((
                EngineSlat,
                NotShadowCaster,
                RenderLayers::layer(1),
                Mesh3d(slat_mesh.clone()),
                MeshMaterial3d(engine_slat_material.clone()),
                Transform::from_xyz(x, y, z),
            ));
        }
        parent.spawn((
            EnginePlume {
                center_x: 18.45,
                center_y: -3.125,
                nozzle_z: 80.08,
            },
            NotShadowCaster,
            NoFrustumCulling,
            RenderLayers::layer(1),
            Mesh3d(main_plume_mesh),
            MeshMaterial3d(main_plume_mat_r),
            Transform::from_xyz(18.45, -3.125, 80.08 + crate::flight::MAIN_PLUME_LEN_IDLE * 0.5)
                .with_scale(Vec3::new(
                    crate::flight::MAIN_PLUME_BOX_WIDTH,
                    crate::flight::MAIN_PLUME_BOX_HEIGHT,
                    crate::flight::MAIN_PLUME_LEN_IDLE,
                )),
        ));

        // Right Engine Aft Plume Light (Layer 0 only: illuminates nearby Station Alpha & asteroids)
        parent.spawn((
            EngineBayLight { base_intensity: 24_000_000.0 },
            RenderLayers::layer(0),
            PointLight {
                color: Color::srgb(1.0, 0.52, 0.12),
                intensity: 1_920_000.0,
                range: 180.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(18.45, -3.125, 82.5),
        ));

        // 4. BOW FLOODLIGHTS / SEARCHLIGHTS + VISIBLE LED LAMPS (Toggled via [B])
        // Mounted at FLOODLIGHT_LED_POSITIONS, pitched -5 deg down to illuminate landing terrain ahead.
        let floodlight_led_mesh = meshes.add(Cuboid::new(
            FLOODLIGHT_LED_SIZE.x,
            FLOODLIGHT_LED_SIZE.y,
            FLOODLIGHT_LED_SIZE.z,
        ));
        let floodlight_led_material = materials.add(StandardMaterial {
            base_color: Color::srgb(0.08, 0.10, 0.14),
            emissive: LinearRgba::BLACK,
            perceptual_roughness: 0.2,
            metallic: 0.1,
            ..default()
        });
        let floodlight_rot = Quat::from_rotation_x(-5.0_f32.to_radians());
        for (&[x, y, z], &[rx, ry, rz]) in FLOODLIGHT_LED_POSITIONS
            .iter()
            .zip(FLOODLIGHT_LED_ROTATIONS_DEG.iter())
        {
            let led_rot = Quat::from_euler(
                EulerRot::YXZ,
                ry.to_radians(),
                rx.to_radians(),
                rz.to_radians(),
            );
            // Visible LED emitter strip mesh
            parent.spawn((
                ShipFloodlightLed,
                NotShadowCaster,
                RenderLayers::layer(1),
                Mesh3d(floodlight_led_mesh.clone()),
                MeshMaterial3d(floodlight_led_material.clone()),
                Transform::from_xyz(x, y, z).with_rotation(led_rot),
            ));

            // Forward SpotLight beam (Layer 0 ONLY: illuminates planets/moons without blasting ship nose bloom)
            parent.spawn((
                ShipFloodlight,
                RenderLayers::layer(0),
                SpotLight {
                    color: Color::srgb(0.92, 0.96, 1.0),
                    intensity: 0.0, // Off by default
                    range: 15_000.0,
                    inner_angle: 30.0_f32.to_radians(),
                    outer_angle: 58.0_f32.to_radians(),
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_xyz(x, y, z - 0.6).with_rotation(floodlight_rot),
            ));

            // Subtle local bow hull reflection PointLight right in front of the LED lens (Layer 1: ship hull)
            parent.spawn((
                ShipFloodlightGlow,
                RenderLayers::layer(1),
                PointLight {
                    color: Color::srgb(0.92, 0.96, 1.0),
                    intensity: 0.0, // Off by default
                    range: FLOODLIGHT_HULL_GLOW_RANGE,
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_xyz(x, y + 0.5, z - 1.5),
            ));
        }

        // 5. VENTRAL BELLY LANDING FLOODLIGHT (Layer 0 ONLY, pointing straight down -Y):
        // Mounted at y = -9.0 (above the -13.95 m skids) so the landing surface directly beneath the ship
        // stays illuminated down to 0 m touchdown on pitch-black worlds like Haumea.
        parent.spawn((
            ShipBellyFloodlight,
            RenderLayers::layer(0),
            SpotLight {
                color: Color::srgb(0.92, 0.96, 1.0),
                intensity: 0.0, // Off by default
                range: 15_000.0,
                inner_angle: 45.0_f32.to_radians(),
                outer_angle: 72.0_f32.to_radians(),
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(0.0, -9.0, 0.0)
                .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
        ));
        // 6. PER-NOZZLE RCS HULL ILLUMINATION POINT LIGHTS (Layer 1 ONLY: ship hull, zero shadows):
        // Anchored directly outside each of the 22 Corvette RCS ports so active jets cast bright,
        // localized glow onto surrounding armor bevels and recessed bow louver channels without
        // clipping inside the hull or flickering; hidden when idle so idle ports cost zero GPU time.
        for (nozzle_index, spec) in RCS_THRUSTER_NOZZLES.iter().enumerate() {
            let pos = Vec3::from_array(spec.pos);
            let dir = Vec3::from_array(spec.exhaust_dir).normalize_or_zero();
            let offset = match spec.shape {
                RcsNozzleShape::CircularDish => 2.4,
                RcsNozzleShape::RectangularLouverPort | RcsNozzleShape::RectangularLouverStarboard => 2.8,
            };
            parent.spawn((
                RcsHullLight {
                    nozzle_index,
                    smoothed_intensity: 0.0,
                },
                RenderLayers::layer(1),
                PointLight {
                    color: RCS_PLUME_COLOR,
                    intensity: 0.0,
                    range: 20.0,
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_translation(pos + dir * offset),
                Visibility::Hidden,
            ));
        }
    });

    // 7. PHYSICAL 3D VOLUMETRIC RCS PLASMA/FIRE PARTICLE CLOUD (Layer 1: ship overlay camera):
    // Spawned at world-orientation origin `Transform::IDENTITY` (NOT a child of the rotating Shuttle)
    // so already-ejected puffs stay fixed in inertial space when the ship rotates or accelerates,
    // batched into ONE dynamic mesh draw call across all 22 Corvette nozzles.
    let rcs_cloud_mesh = meshes.add(build_empty_rcs_cloud_mesh());
    let outer_lin = RCS_PLUME_COLOR.to_linear();
    let core_lin = RCS_PLUME_CORE_COLOR.to_linear();
    let rcs_cloud_mat = rcs_materials.add(RcsPlumeMaterial {
        uniform_data: RcsPlumeUniformData {
            outer_color_and_strength: Vec4::new(
                outer_lin.red,
                outer_lin.green,
                outer_lin.blue,
                RCS_PLUME_EMISSIVE_STRENGTH,
            ),
            core_color_and_time: Vec4::new(
                core_lin.red,
                core_lin.green,
                core_lin.blue,
                0.0,
            ),
        },
    });
    commands.spawn((
        Name::new("Corvette RCS Gas Cloud"),
        RcsParticleCloud {
            emitters: build_rcs_nozzle_emitters(),
            puffs: Vec::with_capacity(1_200),
            mesh: rcs_cloud_mesh.clone(),
            material: rcs_cloud_mat.clone(),
            rng_state: 0x5EED_CAFE,
            prev_proper_time: 0.0,
        },
        NotShadowCaster,
        NoFrustumCulling,
        RenderLayers::layer(1),
        Mesh3d(rcs_cloud_mesh),
        MeshMaterial3d(rcs_cloud_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
    ));
}

/// Spawns **Station Alpha** and the entire Legacy Demo Sector neighborhood (15 neon rainbow slalom gates
/// with chasing runway strobes, 3D pulsing orange grid beacons, and 20 tumbling asteroids) preserved as an
/// Easter Egg in a real circular Keplerian orbit around Terra (1,200 km altitude, 51.6° inclination).
pub fn spawn_terra_orbital_hub(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    earth_entity: Entity,
    earth_pos: DVec3,
    earth_vel: DVec3,
    j2000_days: f64,
) {
    let station_metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.78, 0.84),
        metallic: 0.9,
        perceptual_roughness: 0.2,
        ..default()
    });

    let solar_panel_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.05, 0.12, 0.35),
        metallic: 0.95,
        perceptual_roughness: 0.1,
        emissive: LinearRgba::rgb(0.02, 0.06, 0.18),
        ..default()
    });

    let beacon_mat = materials.add(StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::rgb(0.4, 3.5, 5.0),
        ..default()
    });

    // Circular 1,200 km altitude LEO orbit around Terra (orbital radius = 7,571 km)
    // Exact Keplerian period: T = 2π * sqrt(a³ / (G * M_earth)) ≈ 6,555.8 s (~109.3 min)
    let earth_radius = 6_371_000.0;
    let hub_semi_major = earth_radius + 1_200_000.0;
    let hub_period_secs = 6_555.8;
    let hub_inc_rad = 51.6_f64.to_radians();
    let hub_mean_anom = crate::ephemeris::propagate_j2000_mean_anomaly_rad(42.0, hub_period_secs, j2000_days);

    let hub_orbit = crate::celestial::KeplerOrbit::circular(
        Some(earth_entity),
        hub_semi_major,
        hub_inc_rad,
        hub_period_secs,
        hub_mean_anom,
    );
    let (rel_pos, rel_vel) = hub_orbit.evaluate_state_at_time(0.0);
    let station_upos = earth_pos + rel_pos;
    let station_vel = earth_vel + rel_vel;

    // Non-rotating orbital anchor carrying the entire Legacy Demo Sector park in Terra orbit
    let hub_anchor = commands
        .spawn((
            StationAlphaAnchor,
            crate::celestial::UniverseEntity,
            UniversalPosition(station_upos),
            crate::celestial::BodyVelocity(station_vel),
            crate::celestial::CelestialBody {
                physical_radius: 80.0,
                mass_kg: 4.5e5, // ~450 tonnes (negligible gravity, clean proximity/collision radius)
            },
            hub_orbit,
            crate::celestial::SatelliteOrbit,
            crate::celestial::NavTarget {
                name: "Station Alpha",
                classification: "Legacy Orbital Hub & Slalom Park (Easter Egg)",
                radius_m: 80.0,
            },
            Transform::from_xyz(station_upos.x as f32, station_upos.y as f32, station_upos.z as f32),
            Visibility::default(),
        ))
        .id();

    // Shared meshes for Station Alpha & preserved Demo Sector Easter Egg props
    let hub_cyl_mesh = meshes.add(Cylinder::new(12.0, 35.0));
    let hub_ring_mesh = meshes.add(Torus {
        minor_radius: 2.8,
        major_radius: 40.0,
    });
    let solar_array_mesh = meshes.add(Cuboid::new(50.0, 0.3, 12.0));
    let hub_beacon_mesh = meshes.add(Sphere::new(1.5));

    let gate_ring_mesh = meshes.add(Torus {
        minor_radius: 0.85,
        major_radius: 12.0,
    });
    let runway_beacon_mesh = meshes.add(Sphere::new(0.45));
    let grid_beacon_mesh = meshes.add(Sphere::new(1.2));
    let asteroid_mesh = meshes.add(Sphere::new(1.0));
    let asteroid_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.35, 0.32, 0.3),
        perceptual_roughness: 0.9,
        metallic: 0.15,
        ..default()
    });

    // Original Demo Sector offset of the runway origin relative to Station Alpha:
    // Station Alpha used to sit at DEMO_SPAWN + (160, 40, -220), so the old spawn origin sits at (-160, -40, +220)
    let origin_offset = Vec3::new(-160.0, -40.0, 220.0);

    let neon_colors = [
        Color::srgb(0.1, 0.85, 1.0), // High-vis Neon Cyan
        Color::srgb(0.3, 0.65, 1.0), // Electric Azure
        Color::srgb(0.95, 0.35, 1.0), // Fluorescent Purple
        Color::srgb(0.2, 1.0, 0.65), // Mint Green
        Color::srgb(1.0, 0.75, 0.2), // Runway Amber
    ];
    let neon_emissive = [
        LinearRgba::rgb(0.2, 3.2, 4.5),
        LinearRgba::rgb(0.4, 2.2, 4.8),
        LinearRgba::rgb(3.5, 0.5, 4.2),
        LinearRgba::rgb(0.3, 4.5, 1.5),
        LinearRgba::rgb(4.2, 2.5, 0.4),
    ];

    commands.entity(hub_anchor).with_children(|park| {
        // 1. STATION ALPHA ROTATING HABITAT CORE
        park.spawn((
            StationAlphaCore,
            RotatingLandmark {
                rotation_axis: Vec3::Y,
                speed: 0.12,
            },
            Transform::IDENTITY,
            Visibility::default(),
        ))
        .with_children(|station| {
            // Central Station Hub
            station.spawn((
                Mesh3d(hub_cyl_mesh),
                MeshMaterial3d(station_metal.clone()),
                crate::celestial::RelativisticOpticsBody {
                    base_color: LinearRgba::new(0.75, 0.78, 0.84, 1.0),
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 290.0,
                },
                Transform::IDENTITY,
            ));

            // Rotating Ring Habitat (lies flat in XZ plane, spinning around Y axis like a centrifuge)
            station.spawn((
                Mesh3d(hub_ring_mesh),
                MeshMaterial3d(station_metal),
                crate::celestial::RelativisticOpticsBody {
                    base_color: LinearRgba::new(0.75, 0.78, 0.84, 1.0),
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 290.0,
                },
                Transform::IDENTITY,
            ));

            // Large Solar Array Left & Right (mounted on upper hub collar clear above the ring)
            for x_wing in [-45.0_f32, 45.0_f32] {
                station.spawn((
                    Mesh3d(solar_array_mesh.clone()),
                    MeshMaterial3d(solar_panel_mat.clone()),
                    crate::celestial::RelativisticOpticsBody {
                        base_color: LinearRgba::new(0.05, 0.12, 0.35, 1.0),
                        base_emissive: LinearRgba::rgb(0.02, 0.06, 0.18),
                        is_emissive_star: false,
                        rest_temperature_k: 290.0,
                    },
                    Transform::from_xyz(x_wing, 13.0, 0.0),
                ));
            }

            // Top & Bottom Navigation Beacons (visible even on Terra's night side)
            for y_tip in [19.0_f32, -19.0_f32] {
                station.spawn((
                    PulsingBeacon {
                        base_emissive: LinearRgba::rgb(0.4, 3.5, 5.0),
                        frequency: 2.2,
                    },
                    Mesh3d(hub_beacon_mesh.clone()),
                    MeshMaterial3d(beacon_mat.clone()),
                    Transform::from_xyz(0.0, y_tip, 0.0),
                ));
            }
        });

        // 2. 15 GLOWING RAINBOW SLALOM GATES WITH CHASING RUNWAY STROBES
        for i in 0..15 {
            let t = i as f32;
            let pos = origin_offset
                + Vec3::new(
                    (t * 0.4).sin() * 50.0,
                    (t * 0.3).cos() * 25.0,
                    -60.0 - t * 90.0,
                );

            let (gate_color, gate_emissive) = if i == 0 {
                // ALPHA GATE: High-visibility Emerald & Gold Runway Threshold Gateway
                (Color::srgb(0.2, 0.95, 0.45), LinearRgba::rgb(0.6, 6.0, 2.2))
            } else {
                (
                    neon_colors[i % neon_colors.len()],
                    neon_emissive[i % neon_emissive.len()],
                )
            };

            let mat = materials.add(StandardMaterial {
                base_color: gate_color,
                emissive: gate_emissive,
                metallic: 0.85,
                perceptual_roughness: 0.15,
                ..default()
            });

            park.spawn((
                Mesh3d(gate_ring_mesh.clone()),
                MeshMaterial3d(mat),
                crate::celestial::RelativisticOpticsBody {
                    base_color: LinearRgba::from(gate_color),
                    base_emissive: gate_emissive,
                    is_emissive_star: false,
                    rest_temperature_k: 290.0,
                },
                Transform::from_translation(pos)
                    .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            ))
            .with_children(|gate| {
                let light_count = if i == 0 { 12 } else { 8 };
                for j in 0..light_count {
                    let frac = j as f32 / light_count as f32;
                    let angle = frac * std::f32::consts::TAU;
                    let lx = angle.cos() * 12.0;
                    let ly = angle.sin() * 12.0;

                    let (base_emissive, freq) = if i == 0 {
                        if j % 2 == 0 {
                            (LinearRgba::rgb(0.4, 8.0, 2.0), 3.5)
                        } else {
                            (LinearRgba::rgb(6.0, 6.0, 7.5), 7.0)
                        }
                    } else {
                        (gate_emissive * 1.5, 3.0)
                    };

                    let light_mat = materials.add(StandardMaterial {
                        base_color: Color::BLACK,
                        emissive: base_emissive,
                        ..default()
                    });

                    gate.spawn((
                        RunwayLight {
                            base_emissive,
                            phase: frac * std::f32::consts::TAU,
                            frequency: freq,
                        },
                        Mesh3d(runway_beacon_mesh.clone()),
                        MeshMaterial3d(light_mat),
                        Transform::from_xyz(lx, ly, 0.0),
                    ));
                }
            });
        }

        // 3. PULSING ORANGE 3D SPATIAL GRID REFERENCE BEACONS
        let coords_x: [f32; 5] = [-300.0, -150.0, 0.0, 150.0, 300.0];
        let coords_z: [f32; 5] = [-400.0, -200.0, 0.0, 200.0, 400.0];
        for &x in &coords_x {
            for &z in &coords_z {
                if (x == 0.0 && z == 0.0) || (x.abs() < 50.0 && z < -50.0 && z > -1400.0) {
                    continue;
                }
                let grid_mat = materials.add(StandardMaterial {
                    base_color: Color::BLACK,
                    emissive: LinearRgba::rgb(2.5, 0.4, 0.1),
                    ..default()
                });
                park.spawn((
                    PulsingBeacon {
                        base_emissive: LinearRgba::rgb(2.5, 0.4, 0.1),
                        frequency: 2.5,
                    },
                    Mesh3d(grid_beacon_mesh.clone()),
                    MeshMaterial3d(grid_mat),
                    Transform::from_translation(origin_offset + Vec3::new(x, -50.0, z)),
                ));
            }
        }

        // 4. 20 TUMBLING SMALL ASTEROIDS AROUND STATION ALPHA
        for i in 0..20 {
            let angle = (i as f32) * 0.35;
            let radius = 120.0 + ((i as f32) * 17.0) % 180.0;
            let x = angle.cos() * radius - 80.0;
            let z = angle.sin() * radius - 300.0;
            let y = (((i as f32) * 31.0) % 90.0) - 45.0;
            let scale = 3.0 + (((i as f32) * 7.0) % 12.0);

            park.spawn((
                StationAlphaAsteroid,
                RotatingLandmark {
                    rotation_axis: Vec3::new(
                        (i as f32 * 0.3).sin(),
                        (i as f32 * 0.5).cos(),
                        (i as f32 * 0.7).sin(),
                    )
                    .normalize(),
                    speed: 0.05 + (i as f32 % 5.0) * 0.04,
                },
                crate::celestial::RelativisticOpticsBody {
                    base_color: LinearRgba::new(0.35, 0.32, 0.3, 1.0),
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 180.0,
                },
                Mesh3d(asteroid_mesh.clone()),
                MeshMaterial3d(asteroid_mat.clone()),
                Transform::from_translation(origin_offset + Vec3::new(x, y, z))
                    .with_scale(Vec3::new(scale * 1.1, scale * 0.8, scale * 1.3)),
            ));
        }
    });
}

pub fn rotate_landmarks_system(
    time: Res<Time>,
    pause: Res<SimulationPause>,
    config: Res<crate::relativity::RelativisticConfig>,
    mut query: Query<(&RotatingLandmark, &mut Transform)>,
) {
    if pause.0 {
        return;
    }
    let dt = time.delta_secs() * config.time_scale as f32;
    for (landmark, mut transform) in query.iter_mut() {
        let rot = Quat::from_axis_angle(landmark.rotation_axis, landmark.speed * dt);
        transform.rotation = (transform.rotation * rot).normalize();
    }
}

pub fn pulse_beacons_system(
    time: Res<Time>,
    pause: Res<SimulationPause>,
    beacon_query: Query<(&PulsingBeacon, &MeshMaterial3d<StandardMaterial>)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if pause.0 {
        return;
    }
    let t = time.elapsed_secs();
    for (beacon, mat_handle) in beacon_query.iter() {
        if let Some(mat) = materials.get_mut(mat_handle) {
            let pulse = (t * beacon.frequency).sin() * 0.5 + 0.5;
            let mult = 0.4 + pulse * 1.6;
            mat.emissive = LinearRgba::rgb(
                beacon.base_emissive.red * mult,
                beacon.base_emissive.green * mult,
                beacon.base_emissive.blue * mult,
            );
        }
    }
}

/// Chases and pulses the airport runway perimeter lights on the flight slalom gates
pub fn pulse_runway_lights_system(
    time: Res<Time>,
    pause: Res<SimulationPause>,
    query: Query<(&RunwayLight, &MeshMaterial3d<StandardMaterial>)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if pause.0 {
        return;
    }
    let t = time.elapsed_secs();
    for (light, mat_handle) in query.iter() {
        if let Some(mat) = materials.get_mut(mat_handle) {
            let wave = (t * light.frequency + light.phase).sin() * 0.5 + 0.5;
            let strobe = if wave > 0.85 { 4.5 } else { 0.35 + wave * 0.85 };
            mat.emissive = LinearRgba::rgb(
                light.base_emissive.red * strobe,
                light.base_emissive.green * strobe,
                light.base_emissive.blue * strobe,
            );
        }
    }
}

/// Computes Sol's directional illuminance multiplier at `dist_au` Astronomical Units.
/// Inside the planetary Solar System (0.005..60 AU), uses a perceptual exposure-adaptation curve
/// (`1 / d^0.35`) so worlds from Mercury to Pluto/Eris remain vividly legible.
/// Beyond the Kuiper Belt (Planet Nine -> Oort Cloud -> Interstellar Space), smooth inverse-square
/// attenuation extinguishes Sol into an ordinary distant star (~0 lux at >= 1 ly).
pub fn solar_proximity_illuminance_factor(dist_au: f64) -> f32 {
    let d = dist_au.max(0.005);
    let base = (1.0 / d.powf(0.35)).min(2.5);
    let interstellar_atten = 1.0 / (1.0 + (d / 250.0).powi(2));
    (base * interstellar_atten) as f32
}

/// Builds a tight 4-cascade `CascadeShadowConfig` fitted to the 168 m Federal Corvette's exact
/// depth span from the active camera (`cam_dist` = distance from `ShipOverlayCamera` to ship center):
/// - Close / Cockpit view (`<= 105 m`): places Cascades 0–2 tightly over `[0.1, 115 m]` (sub-cm
///   to 2.5 cm texels across the full bow) plus Cascade 3 out to `240 m` for nearby landmarks.
/// - Orbit / Chase view (`> 105 m`, up to `358 m` max): shifts `minimum_distance` right in front of
///   the Corvette's near bounding sphere (`cam_dist - 100 m`) and wraps all 4 cascades tightly across
///   the entire 168 m hull (`cam_dist + 150 m`, up to ~510 m), eliminating half-shadowed cutoffs and
///   wasted empty-vacuum cascades at far orbit distances.
pub fn compute_ship_shadow_cascades(cam_dist: f32) -> CascadeShadowConfig {
    let overlap_proportion = 0.25;
    if cam_dist <= 105.0 {
        // Places Cascade 1 out to 72 m so the mid-bow recessed vents (~65-68 m from cockpit)
        // receive high-resolution shadow texels even at 1x FOV without popping on zoom.
        CascadeShadowConfig {
            bounds: vec![30.0, 72.0, 125.0, 240.0],
            overlap_proportion,
            minimum_distance: 0.1,
        }
    } else {
        let near_ship = (cam_dist - 100.0).max(0.1);
        let far_ship = (cam_dist + 150.0).max(260.0);
        let span = (far_ship - near_ship).max(160.0);
        CascadeShadowConfig {
            bounds: vec![
                near_ship + span * 0.22,
                near_ship + span * 0.48,
                near_ship + span * 0.75,
                far_ship,
            ],
            overlap_proportion,
            minimum_distance: near_ship,
        }
    }
}

/// Keeps BOTH `SunDirectionalLight` (Sol, Star S2/S4714, Neutron Star, Sgr A* disk) AND
/// `CosmicSearchlightDirectionalLight` (aberrated background stars & blueshifted CMB) tightly
/// wrapped around the 168 m Corvette across Cockpit view and every Chase orbit distance (`60..358 m`)
/// with 8 m hysteresis to avoid shimmer.
pub fn update_ship_shadow_cascades_system(
    cam_query: Query<&Transform, With<crate::camera::ShipOverlayCamera>>,
    mut light_query: Query<
        &mut CascadeShadowConfig,
        Or<(With<SunDirectionalLight>, With<CosmicSearchlightDirectionalLight>)>,
    >,
    mut last_fitted_dist: Local<Option<f32>>,
) {
    let Ok(cam_tf) = cam_query.get_single() else {
        return;
    };
    let cam_dist = cam_tf.translation.length();
    let should_update = match *last_fitted_dist {
        None => true,
        Some(prev) => {
            let mode_flipped = (prev <= 105.0) != (cam_dist <= 105.0);
            mode_flipped || (cam_dist - prev).abs() >= 8.0
        }
    };
    if should_update {
        let new_cfg = compute_ship_shadow_cascades(cam_dist);
        for mut cascade_cfg in light_query.iter_mut() {
            *cascade_cfg = new_cfg.clone();
        }
        *last_fitted_dist = Some(cam_dist);
    }
}

/// Auxiliary resources & local-occluder queries bundled into one `SystemParam` so
/// `sun_light_tracking_system` stays well below Bevy's 16-parameter limit.
#[derive(bevy::ecs::system::SystemParam)]
pub struct SunLightAuxRes<'w, 's> {
    pub lensing_state: Option<Res<'w, crate::stars::StarCatalogLensingState>>,
    pub shadow_settings: Option<Res<'w, ShipShadowSettings>>,
    pub ship_bvh_gpu: Option<Res<'w, ShipShadowBvhGpu>>,
    pub engine_light: Option<Res<'w, crate::flight::MainEngineLightState>>,
    pub perf_diag: Option<ResMut<'w, crate::perf::RenderPerfDiagnostics>>,
    pub storage_buffers: Option<ResMut<'w, Assets<bevy::render::storage::ShaderStorageBuffer>>>,
    pub station_anchor: Query<
        'w,
        's,
        (&'static UniversalPosition, &'static Transform),
        (
            With<StationAlphaAnchor>,
            Without<Shuttle>,
            Without<SunDirectionalLight>,
            Without<CosmicSearchlightDirectionalLight>,
            Without<StationAlphaCore>,
            Without<StationAlphaAsteroid>,
        ),
    >,
    pub station_core: Query<
        'w,
        's,
        &'static Transform,
        (
            With<StationAlphaCore>,
            Without<Shuttle>,
            Without<SunDirectionalLight>,
            Without<CosmicSearchlightDirectionalLight>,
            Without<StationAlphaAnchor>,
            Without<StationAlphaAsteroid>,
        ),
    >,
    pub station_asteroids: Query<
        'w,
        's,
        &'static Transform,
        (
            With<StationAlphaAsteroid>,
            Without<Shuttle>,
            Without<SunDirectionalLight>,
            Without<CosmicSearchlightDirectionalLight>,
            Without<StationAlphaAnchor>,
            Without<StationAlphaCore>,
        ),
    >,
}

/// Synchronizes Corvette hull shadow casting (`NotShadowCaster`) and `DirectionalLightShadowMap::size`
/// whenever Ray-Traced Ship Self-Shadows become ready or are toggled in `[F9]` Settings:
/// - Ray-Traced ON & ready: removes Corvette from raster shadow maps and shrinks `DirectionalLightShadowMap`
///   to `1024 px` (Station Alpha only), saving `~240 MB` VRAM.
/// - Raster fallback: restores Corvette shadow casting and hardware-adaptive `2048`/`4096 px` cascades.
pub fn sync_ship_shadow_mode_system(
    mut commands: Commands,
    shadow_settings: Option<Res<ShipShadowSettings>>,
    ship_bvh_gpu: Option<Res<ShipShadowBvhGpu>>,
    tex_quality: Option<Res<crate::celestial::TextureQualityConfig>>,
    mut shadow_map: Option<ResMut<bevy::pbr::DirectionalLightShadowMap>>,
    hull_meshes: Query<Entity, With<ShipMaterialConfigured>>,
    mut last_applied_rt: Local<Option<bool>>,
    mut last_hull_count: Local<usize>,
) {
    let rt_active = shadow_settings
        .as_ref()
        .map_or(false, |s| s.raytraced_shadows)
        && ship_bvh_gpu.as_ref().map_or(false, |b| b.ready);
    let hull_count = hull_meshes.iter().count();
    if hull_count == 0 {
        return;
    }
    if *last_applied_rt == Some(rt_active) && *last_hull_count == hull_count {
        return;
    }
    *last_applied_rt = Some(rt_active);
    *last_hull_count = hull_count;

    for ent in hull_meshes.iter() {
        if rt_active {
            commands.entity(ent).insert(NotShadowCaster);
        } else {
            commands.entity(ent).remove::<NotShadowCaster>();
        }
    }

    if let Some(ref mut sm) = shadow_map {
        let desired_size = if rt_active {
            1024
        } else if let Some(ref tq) = tex_quality {
            crate::celestial::choose_directional_shadow_map_size(
                tq.is_discrete_gpu,
                tq.detected_vram_gb,
                tq.hardware_max_texture_dimension,
            )
        } else {
            2048
        };
        if sm.size != desired_size {
            sm.size = desired_size;
        }
    }
}

/// Computes the apparent rest-frame light direction (unit vector pointing FROM ship TOWARD
/// the lensed accretion disk / escape-cone photon ring), gravitational frequency shift factor
/// `g_disk`, horizon fade `[0, 1]`, and angular disk radius `sin_r` for a Black Hole's
/// accretion disk at radial distance `d_bh` from a Schwarzschild radius `r_s`.
///
/// - Far outside (`r_u >= 1.85`): light arrives directly from `+to_bh` with `g_disk ≈ 1.0`
///   (preserving warm golden-amber ADAF disk illumination, including inside the foreground torus).
/// - Passing through the photon sphere (`r_u: 1.85 -> 1.28`): gravitational lensing bends the
///   visible accretion disk & photon ring smoothly around the sky into the opposite escape
///   cone (`-to_bh`), while `+to_bh` becomes a `> 180°` pitch-black shadow.
/// - Deep outside the horizon (`1.002 < r_u <= 1.28`): light arrives strictly from `-to_bh`
///   with strong gravitational blueshift `g_disk = (0.91 / sqrt(1 - 1/r_u)).clamp(0.85, 6.0)`.
pub(crate) fn compute_black_hole_disk_light_params(
    to_bh: DVec3,
    d_bh: f64,
    r_s: f64,
    accretion_outer_m: f64,
) -> Option<(DVec3, f32, f32, f32)> {
    if r_s <= 1.0 || d_bh <= r_s * 1.002 {
        return None;
    }
    let r_u = d_bh / r_s;
    let horizon_fade = ((r_u - 1.002) / 0.08).clamp(0.0, 1.0) as f32;
    let swing_u = ((1.85 - r_u) / (1.85 - 1.28)).clamp(0.0, 1.0);
    let swing_s = swing_u * swing_u * (3.0 - 2.0 * swing_u);
    let swing_theta = swing_s * std::f64::consts::PI;
    let disk_axis = if to_bh.y.abs() < 0.95 { DVec3::Y } else { DVec3::X };
    let tangent_disk = to_bh.cross(disk_axis).normalize_or_zero();
    let disk_dir_rest = (to_bh * swing_theta.cos() + tangent_disk * swing_theta.sin())
        .normalize_or_zero();
    let g_obs = (1.0 / (1.0 - 1.0 / r_u).max(1e-4).sqrt()).clamp(1.0, 6.0);
    let g_disk = (g_obs * 0.91).clamp(0.85, 6.0) as f32;
    let raw_sin_r = (accretion_outer_m / d_bh.max(1.0)).clamp(0.0, 0.85);
    let sin_r = if r_u < 1.5 {
        let shadow_ang = crate::lighting::black_hole_shadow_half_angle_rad(r_u);
        let escape_sin = (std::f64::consts::PI - shadow_ang).sin().clamp(0.05, 0.85);
        raw_sin_r.min(escape_sin) as f32
    } else {
        raw_sin_r as f32
    };
    Some((disk_dir_rest, g_disk, horizon_fade, sin_r))
}

/// Dynamically aligns the single unified physical `SunDirectionalLight` using
/// `crate::lighting::eval_solar_ray_at_point` (real finite-disk eclipses, Bruneton/Hillaire
/// atmospheric RGB transmittance, Saturn/Uranus ring shadows, Neutron Star proximity,
/// relativistic aberration, Doppler shift, and canopy visor transmittance).
pub fn sun_light_tracking_system(
    sol_query: Query<
        &UniversalPosition,
        (
            With<crate::celestial::CelestialBody>,
            Without<crate::celestial::KeplerOrbit>,
            Without<crate::raytrace::GravitatingCompactObject>,
        ),
    >,
    compact_stars_query: Query<
        (
            &UniversalPosition,
            &crate::raytrace::GravitatingCompactObject,
            Option<&crate::celestial::CelestialBody>,
        ),
        Without<Shuttle>,
    >,
    shuttle_query: Query<
        (
            &UniversalPosition,
            Option<&RelativisticState>,
            Option<&Shuttle>,
            Option<&Transform>,
        ),
        (
            With<Shuttle>,
            Without<SunDirectionalLight>,
            Without<CosmicSearchlightDirectionalLight>,
        ),
    >,
    occluders_query: Query<
        (
            Entity,
            &UniversalPosition,
            Option<&crate::coords::UniversalPositionResidual>,
            &crate::celestial::CelestialBody,
            Option<&crate::celestial::NavTarget>,
            Option<&crate::celestial::EarthSurfaceBody>,
            Option<&Transform>,
            Option<&crate::celestial::RelativisticOpticsBody>,
            Option<&crate::celestial::EllipsoidRadii>,
        ),
        (
            With<crate::celestial::KeplerOrbit>,
            Without<Shuttle>,
            Without<SunDirectionalLight>,
            Without<CosmicSearchlightDirectionalLight>,
        ),
    >,
    rings_query: Query<(&Parent, &crate::celestial::PlanetaryRing)>,
    atmo_luts: Option<Res<crate::atmosphere::AtmosphereLutBank>>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    visor: Res<crate::celestial::CanopyVisorState>,
    optics: Option<Res<crate::relativity::RelativisticOpticsConfig>>,
    mut light_query: Query<
        (&mut Transform, &mut DirectionalLight),
        (With<SunDirectionalLight>, Without<CosmicSearchlightDirectionalLight>),
    >,
    mut searchlight_query: Query<
        (&mut Transform, &mut DirectionalLight),
        (With<CosmicSearchlightDirectionalLight>, Without<SunDirectionalLight>),
    >,
    ambient_light: Option<ResMut<AmbientLight>>,
    mut ship_sky_mats: Option<ResMut<Assets<crate::lighting::ShipRelativisticSkyMaterial>>>,
    mut aux: SunLightAuxRes,
) {
    let Ok(sol_upos) = sol_query.get_single() else {
        return;
    };
    let Ok((shuttle_upos, rel_state_opt, shuttle_opt, shuttle_tf_opt)) = shuttle_query.get_single() else {
        return;
    };
    let shuttle_residual = shuttle_opt.map(|s| s.position_residual).unwrap_or(DVec3::ZERO);
    let inv_ship_rot = shuttle_tf_opt
        .map(|tf| tf.rotation.inverse())
        .unwrap_or(Quat::IDENTITY);
    let rt_shadows_active = aux
        .shadow_settings
        .as_ref()
        .map_or(false, |s| s.raytraced_shadows)
        && aux.ship_bvh_gpu.as_ref().map_or(false, |b| b.ready);
    let Ok((mut light_tf, mut light)) = light_query.get_single_mut() else {
        return;
    };

    let shuttle_to_sol = sol_upos.0 - shuttle_upos.0;
    if shuttle_to_sol.length_squared() > 1.0 {
        let sun_dir_rest = shuttle_to_sol.normalize();

        let aberration_on = optics.as_ref().map(|o| o.aberration_enabled).unwrap_or(false);
        let doppler_on = optics.as_ref().map(|o| o.doppler_enabled).unwrap_or(false);

        // 1. Relativistic Aberration for incoming direct solar ray at the observer's local frame
        let apparent_to_sol = if aberration_on {
            if let Some(rel) = rel_state_opt {
                if rel.rapidity.length_squared() > 1e-10 {
                    crate::relativity::aberrate_direction_from_rapidity(shuttle_to_sol, rel.rapidity)
                } else {
                    sun_dir_rest
                }
            } else {
                sun_dir_rest
            }
        } else {
            sun_dir_rest
        };
        let solar_ray_dir = -apparent_to_sol.normalize().as_vec3();

        let visor_dim = visor.mode.transmittance().clamp(0.15, 1.0);

        // 2. Relativistic Doppler & Beaming for Sunlight (exact cancellation-free f64 rapidity math):
        let (light_col, beaming) = if doppler_on {
            if let Some(rel) = rel_state_opt {
                if rel.beta > 0.001 {
                    let d = crate::relativity::relativistic_doppler_factor_from_rapidity(
                        sun_dir_rest,
                        rel.rapidity,
                    ) as f32;
                    let (c, b) = crate::relativity::blackbody_star_doppler(5778.0, d);
                    (c, b.clamp(0.0, 8.0))
                } else {
                    (LinearRgba::WHITE, 1.0)
                }
            } else {
                (LinearRgba::WHITE, 1.0)
            }
        } else {
            (LinearRgba::WHITE, 1.0)
        };

        let dist_to_sol = shuttle_to_sol.length();
        let au = 149_597_870_700.0f64;
        let proximity_factor = if dist_to_sol > 1.0 {
            solar_proximity_illuminance_factor(dist_to_sol / au)
        } else {
            1.0
        };

        // 3. Unified Physical Solar Ray Trace (finite-disk eclipses + real Bruneton/Hillaire
        //    atmospheric RGB transmittance + Snell refraction + Saturn/Uranus ring shadows)
        //    while also collecting orbiting luminous stars (e.g. Star S2 around Sagittarius A*).
        let mut refl_candidates: Vec<(DVec3, f64, Vec4)> = Vec::new();
        let mut terra_pos_opt: Option<DVec3> = None;
        let mut orbiting_stars: Vec<(DVec3, f64, f32)> = Vec::new(); // (rel_vec_to_star, radius_m, rest_temp_k)
        let occluders: Vec<crate::lighting::SolarOccluderBody<'_>> = occluders_query
            .iter()
            .filter_map(|(body_ent, body_upos, body_res_opt, body, nav_opt, earth_opt, tf_opt, optics_opt, ellipsoid_opt)| {
                let body_res = body_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                if let Some(opt_body) = optics_opt {
                    if opt_body.is_emissive_star {
                        let to_star = crate::coords::relative_pos_compensated(
                            body_upos.0,
                            shuttle_upos.0,
                            shuttle_residual,
                        ) + body_res;
                        orbiting_stars.push((
                            to_star,
                            body.physical_radius,
                            opt_body.rest_temperature_k.max(1_000.0),
                        ));
                        return None;
                    }
                }
                let body_pos = body_upos.0 + body_res;
                let body_name = if earth_opt.is_some() {
                    terra_pos_opt = Some(body_pos);
                    Some("Terra")
                } else {
                    nav_opt.map(|n| n.name)
                };
                // Station Alpha casts exact per-pixel hollow-ring + hub + solar-wing shadows via
                // `local_shadow_occluders` rather than a coarse solid 80 m sphere.
                if body_name == Some("Station Alpha") {
                    return None;
                }
                refl_candidates.push((
                    body_pos,
                    body.physical_radius,
                    crate::lighting::planetshine_bounce_for_body(body_name, false),
                ));
                let atmo = if earth_opt.is_some() {
                    atmo_luts.as_deref().map(|b| &b.terra)
                } else {
                    nav_opt.and_then(|n| {
                        crate::lighting::lookup_body_atmosphere(atmo_luts.as_deref(), &n.name)
                    })
                };
                let inv_rot = tf_opt
                    .map(|tf| tf.rotation.inverse().as_dquat())
                    .unwrap_or(bevy::math::DQuat::IDENTITY);
                let ring = rings_query
                    .iter()
                    .find(|(p, _)| p.get() == body_ent)
                    .map(|(_, r)| {
                        (
                            (r.inner_mult as f64) * body.physical_radius,
                            (r.outer_mult as f64) * body.physical_radius,
                            0.85_f32,
                            inv_rot,
                        )
                    });
                Some(crate::lighting::SolarOccluderBody {
                    entity: body_ent,
                    position: body_pos,
                    radius_m: body.physical_radius,
                    atmosphere: atmo,
                    ring,
                    ellipsoid: ellipsoid_opt.map(|e| (e, inv_rot)),
                    black_hole_rs_m: 0.0,
                })
            })
            .collect();

        let ship_world_pos = shuttle_upos.0 + shuttle_residual;
        let ray_eval =
            crate::lighting::eval_solar_ray_at_point(ship_world_pos, sol_upos.0, &occluders);
        let ship_eclipse_term = crate::lighting::eval_ship_eclipse_terminator(
            ship_world_pos,
            sol_upos.0,
            &occluders,
            ray_eval,
        );
        let effective_rgb_t = if ship_eclipse_term.active {
            ship_eclipse_term.hull_max_rgb
        } else {
            ray_eval.rgb_transmittance
        };
        let peak_t = effective_rgb_t.max_element();
        let base_sol_lux = 4_500.0 * visor_dim * proximity_factor;
        let sol_lux = base_sol_lux * beaming * peak_t;

        // Check ALL non-Sol luminous sources (orbiting stars like Star S2, Neutron Stars, and
        // close-range accreting Black Hole disks like Sagittarius A*'s quiescent ADAF) so the
        // shuttle hull receives physically accurate directional starlight & shadows anywhere in the galaxy.
        let c_now = config
            .as_ref()
            .map(|cfg| cfg.c)
            .unwrap_or(crate::relativity::REAL_C);

        // Compute local Schwarzschild gravitational blueshift factor `g_obs >= 1.0` from the
        // nearest compact object (smoothly continuous across the Event Horizon) so external
        // starlight, lensed accretion-disk light, and metallic sky reflections shift blue
        // authentically deep inside a Black Hole's gravity well.
        let mut local_grav_blueshift = 1.0_f64;
        for (c_upos, compact, body_opt) in compact_stars_query.iter() {
            let r_s = compact.schwarzschild_radius_m(c_now);
            if r_s <= 1.0 {
                continue;
            }
            let r_phys = body_opt.map(|b| b.physical_radius).unwrap_or(11_500.0);
            let is_bh = compact.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= r_phys;
            let d_c = crate::coords::relative_pos_compensated(
                c_upos.0,
                shuttle_upos.0,
                shuttle_residual,
            )
            .length();
            let r_u = d_c / r_s;
            let g_here = if r_u > 1.001 && (!is_bh || r_u < 100.0) {
                (1.0 / (1.0 - 1.0 / r_u).max(1e-4).sqrt()).clamp(1.0, 6.0)
            } else if is_bh && r_u <= 1.001 {
                let core_fade = ((r_u - 0.12) / 0.88).clamp(0.0, 1.0);
                1.0 + 5.0 * core_fade
            } else {
                1.0
            };
            local_grav_blueshift = local_grav_blueshift.max(g_here);
        }

        // (unit_dir_rest, base_lux, prox_factor, rest_color, rest_temp_k, max_lux_cap, sin_ang_r, grav_doppler)
        let mut best_alt_star: Option<(DVec3, f32, f32, LinearRgba, f32, f32, f32, f32)> = None;

        // 3a. Orbiting luminous main-sequence/giant stars (e.g. Star S2: 7 R_sol, 28,500 K B0V):
        //     Exact Planck visible-band (550 nm) luminosity ratio L_V / L_V,sol.
        let sol_planck_denom = (26_160.0_f64 / 5_778.0).exp() - 1.0;
        for &(to_star, star_r, star_temp_k) in &orbiting_stars {
            let d_star = to_star.length().max(star_r.max(1.0));
            let r_ratio = star_r / crate::lighting::SOLAR_RADIUS_M;
            let planck_ratio = sol_planck_denom / ((26_160.0 / (star_temp_k as f64)).exp() - 1.0).max(1e-6);
            let l_vis_sol = (r_ratio * r_ratio * planck_ratio).clamp(1e-6, 1.0e8);
            let star_eq_au = (d_star / au) / l_vis_sol.sqrt();
            let star_prox = solar_proximity_illuminance_factor(star_eq_au);
            let star_lux = (4_500.0 * visor_dim * star_prox).clamp(0.0, 11_500.0);
            if star_lux > sol_lux && star_lux > 0.5 {
                let dir_rest = to_star / d_star;
                // Check eclipse by nearby compact-object shadows (e.g. Sgr A* eclipsing Star S2,
                // including wide-angle `> 90°` Black Hole shadow inside the photon sphere!)
                let mut shadow_vis = 1.0_f32;
                for (c_upos, compact, body_opt) in compact_stars_query.iter() {
                    let r_s = compact.schwarzschild_radius_m(c_now);
                    let r_phys = body_opt.map(|b| b.physical_radius).unwrap_or(11_500.0);
                    let is_bh = compact.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= r_phys;
                    let to_occ = crate::coords::relative_pos_compensated(
                        c_upos.0,
                        shuttle_upos.0,
                        shuttle_residual,
                    );
                    let d_occ = to_occ.length();
                    let r_star_ang = (star_r / d_star).clamp(1e-7, 0.999).asin();
                    if is_bh && r_s > 1.0 && d_occ > 1.0 && d_occ < d_star {
                        let r_u = d_occ / r_s;
                        let r_occ_ang = crate::lighting::black_hole_shadow_half_angle_rad(r_u);
                        let cos_a = (to_occ / d_occ).dot(dir_rest).clamp(-1.0, 1.0);
                        let alpha = cos_a.acos();
                        shadow_vis *= crate::lighting::eval_solar_disk_visibility(
                            alpha,
                            r_occ_ang,
                            r_star_ang,
                        ) as f32;
                    } else if !is_bh && d_occ > r_phys && d_occ < d_star {
                        let cos_a = (to_occ / d_occ).dot(dir_rest).clamp(-1.0, 1.0);
                        if cos_a > 0.0 {
                            let alpha = cos_a.acos();
                            let r_occ_ang = (r_phys / d_occ).clamp(0.0, 1.0).asin();
                            shadow_vis *= crate::lighting::eval_solar_disk_visibility(
                                alpha,
                                r_occ_ang,
                                r_star_ang,
                            ) as f32;
                        }
                    }
                }
                let eff_lux = star_lux * shadow_vis;
                if best_alt_star.map_or(true, |(_, prev, _, _, _, _, _, _)| eff_lux > prev) {
                    let rest_col = crate::relativity::blackbody_temperature_to_linear_rgb(star_temp_k);
                    let sin_r = (star_r / d_star).clamp(0.0, 0.85) as f32;
                    best_alt_star = Some((
                        dir_rest,
                        eff_lux,
                        star_prox * shadow_vis,
                        rest_col,
                        star_temp_k,
                        12_000.0,
                        sin_r,
                        local_grav_blueshift as f32,
                    ));
                }
            }
        }

        // 3b. Luminous compact objects: Neutron Stars & close-range accreting Black Hole disks.
        for (c_upos, compact, body_opt) in compact_stars_query.iter() {
            let to_c = crate::coords::relative_pos_compensated(
                c_upos.0,
                shuttle_upos.0,
                shuttle_residual,
            );
            let r_s = compact.schwarzschild_radius_m(c_now);
            match compact.kind {
                crate::gr::CompactObjectKind::NeutronStar => {
                    let r_crust = body_opt.map(|b| b.physical_radius).unwrap_or(11_500.0);
                    if r_s >= r_crust {
                        continue;
                    }
                    let g_surf = (1.0 - r_s / r_crust).max(0.0).sqrt();
                    let grav_dim = ((g_surf / 0.35).clamp(0.0, 1.0) as f32).powi(2);
                    let d_ns = to_c.length().max(11_500.0);
                    let ns_eq_au = d_ns / 132_000_000.0;
                    let ns_prox = solar_proximity_illuminance_factor(ns_eq_au);
                    let ns_lux = (4_500.0 * visor_dim * ns_prox * grav_dim).clamp(0.0, 5_800.0);
                    if ns_lux > sol_lux && ns_lux > 1.0 {
                        if best_alt_star.map_or(true, |(_, prev, _, _, _, _, _, _)| ns_lux > prev) {
                            let sin_r = (r_crust / d_ns).clamp(0.0, 0.85) as f32;
                            best_alt_star = Some((
                                to_c / d_ns,
                                ns_lux,
                                ns_prox * grav_dim,
                                LinearRgba::new(0.40, 0.70, 1.0, 1.0),
                                28_000.0,
                                6_500.0,
                                sin_r,
                                1.0,
                            ));
                        }
                    }
                }
                crate::gr::CompactObjectKind::BlackHole => {
                    // Quiescent ADAF accretion disk (~3 L_sun visible, 3,800 K rest amber):
                    // Far outside (`r >= 3.2 r_s`) shines warm amber from `+to_bh`; inside the
                    // photon sphere (`r < 1.5 r_s`) gravitational lensing swings all visible disk
                    // light into the rear escape cone (`-to_bh`) with strong gravitational blueshift.
                    if compact.accretion_outer_m > compact.accretion_inner_m
                        && compact.accretion_outer_m > 1.0
                    {
                        let d_bh = to_c.length();
                        if d_bh > 1.0 {
                            if let Some((disk_dir_rest, g_disk, horizon_fade, sin_r)) =
                                compute_black_hole_disk_light_params(
                                    to_c / d_bh,
                                    d_bh,
                                    r_s,
                                    compact.accretion_outer_m,
                                )
                            {
                                // ~3 L_sun visible -> equivalent 1 AU distance = sqrt(3) AU ≈ 1.732 AU
                                let disk_eq_au = (d_bh / au) / 3.0_f64.sqrt();
                                let disk_prox = solar_proximity_illuminance_factor(disk_eq_au);
                                let disk_lux =
                                    (4_500.0 * visor_dim * disk_prox * horizon_fade).clamp(0.0, 6_500.0);
                                if disk_lux > sol_lux && disk_lux > 1.0 {
                                    if best_alt_star
                                        .map_or(true, |(_, prev, _, _, _, _, _, _)| disk_lux > prev)
                                    {
                                        let disk_temp = 2_650.0_f32;
                                        let disk_col =
                                            crate::relativity::blackbody_temperature_to_linear_rgb(
                                                disk_temp,
                                            );
                                        best_alt_star = Some((
                                            disk_dir_rest,
                                            disk_lux,
                                            disk_prox * horizon_fade,
                                            disk_col,
                                            disk_temp,
                                            7_500.0,
                                            sin_r,
                                            g_disk,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                crate::gr::CompactObjectKind::Wormhole => {}
            }
        }

        let (active_star_dir_rest, active_star_prox, active_star_sin_r) = if let Some((
            star_dir_rest,
            star_base_lux,
            star_prox,
            star_rest_col,
            star_temp_k,
            lux_cap,
            star_sin_r,
            star_grav_doppler,
        )) = best_alt_star
        {
            let apparent_to_star = if aberration_on {
                if let Some(rel) = rel_state_opt {
                    if rel.rapidity.length_squared() > 1e-10 {
                        crate::relativity::aberrate_direction_from_rapidity(star_dir_rest, rel.rapidity)
                    } else {
                        star_dir_rest
                    }
                } else {
                    star_dir_rest
                }
            } else {
                star_dir_rest
            };
            let (star_col, star_beaming) = if doppler_on {
                let d_kin = if let Some(rel) = rel_state_opt {
                    if rel.rapidity.length_squared() > 1e-12 {
                        crate::relativity::relativistic_doppler_factor_from_rapidity(
                            star_dir_rest,
                            rel.rapidity,
                        ) as f32
                    } else {
                        1.0_f32
                    }
                } else {
                    1.0_f32
                };
                let d = d_kin * star_grav_doppler;
                let (tinted, b) = crate::relativity::blackbody_star_doppler_tinted(
                    star_rest_col,
                    star_temp_k,
                    d,
                );
                (tinted, b.clamp(0.0, 4.0))
            } else {
                (star_rest_col, 1.0)
            };
            let star_ray_dir = -apparent_to_star.normalize().as_vec3();
            light_tf.translation = -star_ray_dir * 150.0;
            *light_tf = light_tf.looking_to(star_ray_dir, Vec3::Y);
            light.color = Color::LinearRgba(star_col);
            light.illuminance = (star_base_lux * star_beaming).clamp(0.0, lux_cap);
            (star_dir_rest, star_prox, star_sin_r)
        } else {
            light_tf.translation = -solar_ray_dir * 150.0;
            *light_tf = light_tf.looking_to(solar_ray_dir, Vec3::Y);
            if peak_t <= 1e-6 {
                light.color = Color::LinearRgba(light_col);
                light.illuminance = 0.0;
            } else {
                let tint = effective_rgb_t / peak_t;
                light.color = Color::LinearRgba(LinearRgba::new(
                    light_col.red * tint.x,
                    light_col.green * tint.y,
                    light_col.blue * tint.z,
                    1.0,
                ));
                light.illuminance = sol_lux;
            }
            let sol_sin_r = (crate::lighting::SOLAR_RADIUS_M / dist_to_sol.max(1.0))
                .clamp(0.0, 0.85) as f32;
            (sun_dir_rest, proximity_factor, sol_sin_r)
        };

        // 4. Physically Integrated & Planet-Occluded Relativistic Sky Illumination on the Ship:
        //    Traces a 32-ray importance-sampled bundle over the relativistic aberration cone against
        //    every nearby planet, moon, ring system, atmosphere, and compact-object shadow horizon.
        //    Hiding behind Terra/Luna/Jupiter/Gaia BH1 cleanly blocks the relativistic sky beam.
        let mut sky_occluders = occluders;
        let mut bh_interior_star_atten = 1.0_f32;
        for (compact_upos, compact, body_opt) in compact_stars_query.iter() {
            let r_s = compact.schwarzschild_radius_m(c_now);
            let r_phys = body_opt.map(|b| b.physical_radius).unwrap_or(11_500.0);
            // Photon-capture shadow radius (3*sqrt(3)/2 * r_s) for black holes / collapsed stars,
            // or physical crust radius for neutron stars
            let is_bh_shadow =
                compact.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= r_phys;
            if is_bh_shadow && r_s > 1.0 {
                let r_u = (shuttle_upos.0 - compact_upos.0).length() / r_s;
                if r_u < 1.0 {
                    // Inside a Black Hole Event Horizon, distant external stars (Sol / Star S2) redshift
                    // and dim rapidly behind the infalling ship instead of casting flat-space glare on the hull
                    let t = ((r_u - 0.12) / 0.88).clamp(0.0, 1.0) as f32;
                    bh_interior_star_atten = bh_interior_star_atten.min(t * t * t);
                }
            }
            let shadow_r = if is_bh_shadow {
                (2.598_076_211_353_316 * r_s).max(r_phys)
            } else {
                r_phys
            };
            if shadow_r > 0.0 {
                let mut occ_bounce =
                    crate::lighting::planetshine_bounce_for_body(None, is_bh_shadow);
                if is_bh_shadow
                    && r_s > 1.0
                    && compact.accretion_outer_m > compact.accretion_inner_m
                    && compact.accretion_outer_m > 1.0
                {
                    let d_bh = (compact_upos.0 - shuttle_upos.0).length().max(1.0);
                    let r_u = d_bh / r_s;
                    let shadow_ang = crate::lighting::black_hole_shadow_half_angle_rad(r_u);
                    // Smooth C1 angular width across ALL radii (zero discontinuity at r = 1.5 r_s):
                    // far out it tracks the disk outer rim; inside/near the accretion disk it
                    // smoothly fills ~68% of the remaining open sky around the shadow, shrinking
                    // cleanly all the way down to the tiny escape coin right above `1.0001 r_s`.
                    let open_sky_rad = (std::f64::consts::PI - shadow_ang).max(0.01);
                    let inside_t = ((compact.accretion_outer_m * 1.8 - d_bh)
                        / (compact.accretion_outer_m * 1.2))
                        .clamp(0.0, 1.0);
                    let inside_s = inside_t * inside_t * (3.0 - 2.0 * inside_t);
                    let far_width =
                        ((compact.accretion_outer_m / d_bh).atan() - shadow_ang).clamp(0.08, 0.95);
                    let near_width = (open_sky_rad * 0.65).clamp(0.01, 1.35);
                    let disk_width_rad = far_width * (1.0 - inside_s) + near_width * inside_s;
                    let disk_eq_au = (d_bh / au) / 3.0_f64.sqrt();
                    let prox = solar_proximity_illuminance_factor(disk_eq_au);
                    let interior_fade = if r_u < 1.0 {
                        let t = ((r_u - 0.12) / 0.88).clamp(0.0, 1.0) as f32;
                        t * t * t
                    } else {
                        1.0
                    };
                    // Weight hull ring glow by the actual open escape-cone solid angle inside the
                    // photon sphere so hovering at r = 1.0001 r_s (tiny ~3° overhead coin) never
                    // casts sudden wrong-side reflections across the hull.
                    let cone_scale = if r_u < 1.5 {
                        let open_solid_frac = (0.5 * (1.0 + shadow_ang.cos())).clamp(0.0, 1.0);
                        ((open_solid_frac / 0.5).clamp(0.0, 1.0)).powf(0.55) as f32
                    } else {
                        1.0
                    };
                    let disk_strength = (prox * 1.45 * interior_fade * cone_scale).clamp(0.0, 2.2);
                    if disk_strength > 0.002 {
                        // Keep .w == 0.0 so the Black Hole shadow stays pitch-black inside the
                        // silhouette, while .xyz packs (disk_strength, disk_width_rad, temp/10000).
                        occ_bounce = Vec4::new(disk_strength, disk_width_rad as f32, 0.265, 0.0);
                    }
                }
                refl_candidates.push((compact_upos.0, shadow_r, occ_bounce));
                sky_occluders.push(crate::lighting::SolarOccluderBody {
                    entity: Entity::PLACEHOLDER,
                    position: compact_upos.0,
                    radius_m: shadow_r,
                    atmosphere: None,
                    ring: None,
                    ellipsoid: None,
                    black_hole_rs_m: if is_bh_shadow { r_s } else { 0.0 },
                });
            }
        }
        if bh_interior_star_atten < 1.0 {
            light.illuminance *= bh_interior_star_atten;
        }

        let (rap, vel, beta, gamma) = rel_state_opt
            .map(|r| (r.rapidity, r.velocity, r.beta, r.gamma))
            .unwrap_or((DVec3::ZERO, DVec3::ZERO, 0.0, 1.0));
        let sky_lit = crate::lighting::evaluate_relativistic_sky_lighting(
            shuttle_upos.0,
            rap,
            vel,
            beta,
            gamma,
            local_grav_blueshift,
            aberration_on,
            doppler_on,
            visor_dim,
            &sky_occluders,
        );

        let mut active_dir_lights = if light.illuminance > 0.01 { 1u8 } else { 0u8 };
        if let Ok((mut s_tf, mut s_light)) = searchlight_query.get_single_mut() {
            s_light.illuminance = sky_lit.illuminance_lux;
            s_light.color = Color::LinearRgba(sky_lit.color);
            // Dynamically enable local ship self-shadows ONLY while the sky beam is active (0 ms cost at rest)
            s_light.shadows_enabled = sky_lit.illuminance_lux > 5.0;
            if sky_lit.illuminance_lux > 0.01 {
                active_dir_lights += 1;
            }
            if sky_lit.illuminance_lux > 0.0 {
                s_tf.translation = -sky_lit.light_ray_dir * 150.0;
                *s_tf = s_tf.looking_to(sky_lit.light_ray_dir, Vec3::Y);
            }
        }

        if let Some(mut ambient) = ambient_light {
            ambient.color = Color::LinearRgba(sky_lit.ambient_color);
            ambient.brightness = sky_lit.ambient_brightness;
        }

        // 5. Update Per-Pixel GPU Ray-Traced Relativistic Sky, Star Catalog, CMB & Planetshine Reflections
        //    on the Shuttle's Extended PBR Materials (`assets/shaders/ship_sky_ibl.wgsl`, change-gated)
        if let Some(ref mut sky_mats) = ship_sky_mats {
            let flight_dir_f32 = if rap.length_squared() > 1e-12 {
                rap.normalize().as_vec3()
            } else if vel.length_squared() > 1e-6 {
                vel.normalize().as_vec3()
            } else {
                Vec3::NEG_Z
            };
            let aber_rap_f32 = if aberration_on {
                rap.as_vec3()
            } else {
                Vec3::ZERO
            };
            let sky_exposure = if let (Some(t_pos), Some(bank)) = (terra_pos_opt, atmo_luts.as_deref()) {
                crate::stars::compute_daytime_sky_star_visibility(
                    shuttle_upos.0,
                    t_pos,
                    &bank.terra.profile,
                )
            } else {
                1.0
            };
            let [(occ0_dir_sin, occ0_alb), (occ1_dir_sin, occ1_alb)] =
                crate::lighting::pack_ship_reflection_occluders(shuttle_upos.0, &refl_candidates);
            let sun_dir_f32 = active_star_dir_rest.as_vec3();
            let ship_pos_ly = shuttle_upos.0 / crate::gr::LIGHT_YEAR_METERS;
            let bucket_origin_ly = aux
                .lensing_state
                .as_deref()
                .map(|s| s.last_bucket_origin_ly)
                .unwrap_or(DVec3::ZERO);
            let ship_off_ly = (ship_pos_ly - bucket_origin_ly).as_vec3();
            // 5a. Pack exact Station Alpha core + 20 tumbling asteroids into the 1 KB GPU local
            //     shadow occluder buffer whenever the Corvette is within 130 km of Station Alpha.
            //     Note: `floating_origin_system` scales `StationAlphaAnchor` by `physical_radius` (80x),
            //     so all child offsets & radii are multiplied by `st_anchor_tf.scale.x`.
            let mut local_occ_count: u32 = 0;
            if let (Ok((st_upos, st_anchor_tf)), Some(ref bvh_gpu), Some(ref mut storage_assets)) = (
                aux.station_anchor.get_single(),
                aux.ship_bvh_gpu.as_ref(),
                aux.storage_buffers.as_mut(),
            ) {
                let d_station_sq = (st_upos.0 - shuttle_upos.0).length_squared();
                if d_station_sq <= 130_000.0 * 130_000.0 {
                    let st_pos = st_anchor_tf.translation;
                    let st_rot = st_anchor_tf.rotation;
                    let st_scale = st_anchor_tf.scale.x.max(1.0);
                    let mut packed: Vec<crate::lighting::GpuLocalShadowOccluder> =
                        Vec::with_capacity(24);
                    if let Ok(core_tf) = aux.station_core.get_single() {
                        let world_rot = st_rot * core_tf.rotation;
                        let inv_r = world_rot.inverse();
                        packed.push(crate::lighting::GpuLocalShadowOccluder {
                            pos_and_kind: st_pos.extend(2.0),
                            inv_rot: Vec4::new(inv_r.x, inv_r.y, inv_r.z, inv_r.w),
                            params: Vec4::new(st_scale, 0.0, 0.0, 76.0 * st_scale),
                        });
                    }
                    for ast_tf in aux.station_asteroids.iter() {
                        let ast_pos = st_pos + (st_rot * (ast_tf.translation * st_scale));
                        let world_rot = st_rot * ast_tf.rotation;
                        let inv_r = world_rot.inverse();
                        let s = (ast_tf.scale * st_scale).max(Vec3::splat(0.1));
                        packed.push(crate::lighting::GpuLocalShadowOccluder {
                            pos_and_kind: ast_pos.extend(1.0),
                            inv_rot: Vec4::new(inv_r.x, inv_r.y, inv_r.z, inv_r.w),
                            params: Vec4::new(1.0 / s.x, 1.0 / s.y, 1.0 / s.z, s.max_element()),
                        });
                    }
                    if !packed.is_empty() {
                        local_occ_count = packed.len() as u32;
                        if let Some(buf) = storage_assets.get_mut(&bvh_gpu.local_occluders_handle) {
                            buf.set_data(packed);
                        }
                    }
                }
            }

            let eclipse_on = best_alt_star.is_none() && ship_eclipse_term.active;
            let new_u = crate::lighting::ShipSkyReflectionUniform {
                aber_rapidity_and_beta: Vec4::new(
                    aber_rap_f32.x,
                    aber_rap_f32.y,
                    aber_rap_f32.z,
                    if doppler_on { beta as f32 } else { 0.0 },
                ),
                flight_dir_and_gamma: Vec4::new(
                    flight_dir_f32.x,
                    flight_dir_f32.y,
                    flight_dir_f32.z,
                    (gamma as f32).max(1.0),
                ),
                sun_dir_and_intensity: Vec4::new(
                    sun_dir_f32.x,
                    sun_dir_f32.y,
                    sun_dir_f32.z,
                    active_star_prox,
                ),
                flags_and_visor: Vec4::new(
                    visor_dim,
                    if doppler_on { 1.0 } else { 0.0 },
                    if aberration_on { 1.0 } else { 0.0 },
                    sky_exposure,
                ),
                occ0_dir_and_sin_r: occ0_dir_sin,
                occ0_albedo_and_lit: occ0_alb,
                occ1_dir_and_sin_r: occ1_dir_sin,
                occ1_albedo_and_lit: occ1_alb,
                ship_offset_ly: ship_off_ly.extend(0.0),
                eclipse_plane_and_offset: if eclipse_on {
                    ship_eclipse_term
                        .plane_dir
                        .extend(ship_eclipse_term.center_offset_m)
                } else {
                    Vec4::ZERO
                },
                eclipse_params: Vec4::new(
                    if eclipse_on { ship_eclipse_term.penumbra_half_m } else { 0.0 },
                    if eclipse_on { ship_eclipse_term.hull_max_rgb.max_element() } else { 0.0 },
                    if eclipse_on { 1.0 } else { 0.0 },
                    if rt_shadows_active { 1.0 } else { 0.0 },
                ),
                inv_ship_rot: Vec4::new(
                    inv_ship_rot.x,
                    inv_ship_rot.y,
                    inv_ship_rot.z,
                    inv_ship_rot.w,
                ),
                star_disk_and_local_occ: Vec4::new(
                    active_star_sin_r,
                    local_occ_count as f32,
                    local_grav_blueshift as f32,
                    0.0,
                ),
                engine_light_pos_and_range: aux
                    .engine_light
                    .as_deref()
                    .map(|e| Vec4::new(18.45, -3.125, e.active_z_m, 120.0))
                    .unwrap_or(Vec4::ZERO),
                engine_light_col_and_candela: aux
                    .engine_light
                    .as_deref()
                    .map(|e| {
                        Vec4::new(
                            e.linear_color.x,
                            e.linear_color.y,
                            e.linear_color.z,
                            e.per_engine_lumens / (4.0 * std::f32::consts::PI),
                        )
                    })
                    .unwrap_or(Vec4::ZERO),
            };
            let any_changed = sky_mats
                .iter()
                .any(|(_, m)| m.extension.uniform_data != new_u);
            if any_changed {
                for (_, m) in sky_mats.iter_mut() {
                    m.extension.uniform_data = new_u;
                }
            }
            if let Some(ref mut diag) = aux.perf_diag {
                diag.shadows_rt = rt_shadows_active;
                diag.active_dir_lights = active_dir_lights;
                diag.local_shadow_occluders = local_occ_count.min(u8::MAX as u32) as u8;
            }
        } else if let Some(ref mut diag) = aux.perf_diag {
            diag.shadows_rt = false;
            diag.active_dir_lights = active_dir_lights;
            diag.local_shadow_occluders = 0;
        }
    }
}

/// Dynamically updates the physical 3D canopy glass material of the shuttle
/// based on the active visor mode (Clear / Polarized / Solar Filter).
pub fn canopy_visor_glass_system(
    visor: Res<crate::celestial::CanopyVisorState>,
    glass_query: Query<&MeshMaterial3d<StandardMaterial>, With<CockpitCanopyGlass>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !visor.is_changed() {
        return;
    }
    for mat_handle in glass_query.iter() {
        let Some(mat) = materials.get_mut(&mat_handle.0) else {
            continue;
        };
        match visor.mode {
            crate::celestial::CanopyVisorMode::Clear => {
                mat.base_color = Color::srgba(0.04, 0.10, 0.22, 0.40);
                mat.emissive = LinearRgba::rgb(0.01, 0.03, 0.06);
            }
            crate::celestial::CanopyVisorMode::Polarized => {
                mat.base_color = Color::srgba(0.02, 0.04, 0.08, 0.85);
                mat.emissive = LinearRgba::rgb(0.005, 0.01, 0.02);
            }
            crate::celestial::CanopyVisorMode::SolarFilter => {
                mat.base_color = Color::srgba(0.20, 0.09, 0.02, 0.94);
                mat.emissive = LinearRgba::rgb(0.08, 0.03, 0.01);
            }
        }
    }
}

/// Marker component added to ship mesh entities whose PBR materials have been configured.
#[derive(Component)]
pub struct ShipMaterialConfigured;

/// Configures materials on the loaded Federal Corvette airframe:
/// - Maintains double-sided rendering (`double_sided = true`, `cull_mode = None`) so lateral side panels
///   and single-layer geometry remain fully opaque and don't punch transparent holes through the hull.
/// - Unbinds the metallic/roughness texture which had extreme 0.0/0.18 roughness values causing infinite mirror spikes.
/// - Sets a balanced satin-metallic spacecraft hull finish (perceptual_roughness = 0.45, metallic = 0.35, reflectance = 0.45)
///   providing smooth, visible solar specular highlights without blinding mirror glare.
/// - Strictly ensures only materials with active emissive textures glow, while setting materials without emissive
///   textures (such as Material 4: Sides) to LinearRgba::BLACK so they never render as glowing flat white panels.
pub fn configure_ship_materials_system(
    mut commands: Commands,
    ship_root_query: Query<(Entity, Option<&Transform>), With<ShipSceneRoot>>,
    children_query: Query<&Children>,
    node_tf_query: Query<&Transform>,
    mesh3d_query: Query<&Mesh3d>,
    unconfigured_meshes: Query<(Entity, &MeshMaterial3d<StandardMaterial>), Without<ShipMaterialConfigured>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut ship_sky_mats: Option<ResMut<Assets<crate::lighting::ShipRelativisticSkyMaterial>>>,
    star_catalog_gpu: Option<Res<crate::stars::StarCatalogGpuBuffers>>,
    mut ship_bvh_gpu: Option<ResMut<ShipShadowBvhGpu>>,
    meshes: Option<Res<Assets<Mesh>>>,
    mut storage_buffers: Option<ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>>,
    mut upgraded_cache: Local<
        std::collections::HashMap<
            AssetId<StandardMaterial>,
            Handle<crate::lighting::ShipRelativisticSkyMaterial>,
        >,
    >,
) {
    // 1. Poll background Corvette shadow-BVH build if in flight; upload buffers in-place when ready
    if let (Some(ref mut bvh_gpu), Some(ref mut bufs)) = (ship_bvh_gpu.as_mut(), storage_buffers.as_mut()) {
        if !bvh_gpu.ready {
            let received = bvh_gpu
                .pending_rx
                .as_ref()
                .and_then(|rx| rx.lock().ok().and_then(|g| g.try_recv().ok()));
            if let Some(built_opt) = received {
                bvh_gpu.pending_rx = None;
                if let Some(bvh) = built_opt {
                    let tri_count = bvh.tris.len();
                    let node_count = bvh.nodes.len();
                    let max_d = bvh.max_depth;
                    let vram_mb = ((node_count * std::mem::size_of::<crate::bvh::GpuBvhNode>())
                        + (tri_count * std::mem::size_of::<crate::bvh::GpuShadowTriangle>()))
                        as f64
                        / (1024.0 * 1024.0);
                    if let Some(nbuf) = bufs.get_mut(&bvh_gpu.nodes_handle) {
                        *nbuf = bevy::render::storage::ShaderStorageBuffer::from(bvh.nodes);
                    }
                    if let Some(tbuf) = bufs.get_mut(&bvh_gpu.tris_handle) {
                        *tbuf = bevy::render::storage::ShaderStorageBuffer::from(bvh.tris);
                    }
                    bvh_gpu.tri_count = tri_count;
                    bvh_gpu.ready = true;
                    info!(
                        "[ShipShadowBVH] Built {} tri / {} node Corvette shadow BVH2 (depth {}, {:.1} MB VRAM)",
                        tri_count, node_count, max_d, vram_mb
                    );
                }
            }
        }
    }

    let mut configured_any = false;
    for (root, root_tf_opt) in ship_root_query.iter() {
        let mut stack = vec![root];
        while let Some(entity) = stack.pop() {
            if let Ok(children) = children_query.get(entity) {
                for &child in children.iter() {
                    stack.push(child);
                }
            }

            if let Ok((mesh_entity, mat_handle)) = unconfigured_meshes.get(entity) {
                configured_any = true;
                let mut cloned_base: Option<StandardMaterial> = None;
                if let Some(mat) = materials.get_mut(&mat_handle.0) {
                    mat.double_sided = true;
                    mat.cull_mode = None;
                    mat.metallic_roughness_texture = None;
                    mat.perceptual_roughness = 0.45;
                    mat.metallic = 0.35;
                    mat.reflectance = 0.45;

                    // Only materials that actually have an emissive texture (running lights, cockpit HUDs)
                    // should have emissive illumination. Materials without an emissive texture (e.g. Sides)
                    // MUST be set to BLACK to prevent flat white emission.
                    if mat.emissive_texture.is_some() {
                        mat.emissive = LinearRgba::new(0.5, 0.5, 0.5, 1.0);
                    } else {
                        mat.emissive = LinearRgba::BLACK;
                    }
                    cloned_base = Some(mat.clone());
                }

                // Upgrade hull StandardMaterial -> ExtendedMaterial with per-pixel ray-traced
                // relativistic sky, star catalog, CMB, planetshine reflections, and software-BVH shadows.
                if let (Some(base), Some(ref mut sky_mats), Some(ref star_gpu), Some(ref bvh_gpu)) = (
                    cloned_base,
                    ship_sky_mats.as_mut(),
                    star_catalog_gpu.as_ref(),
                    ship_bvh_gpu.as_ref(),
                ) {
                    let ext_handle = upgraded_cache
                        .entry(mat_handle.0.id())
                        .or_insert_with(|| {
                            sky_mats.add(crate::lighting::ShipRelativisticSkyMaterial {
                                base,
                                extension: crate::lighting::ShipRelativisticSkyExtension {
                                    uniform_data: crate::lighting::ShipSkyReflectionUniform {
                                        flight_dir_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
                                        sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
                                        flags_and_visor: Vec4::new(1.0, 1.0, 1.0, 1.0),
                                        inv_ship_rot: Vec4::W,
                                        ..default()
                                    },
                                    star_cells: star_gpu.star_cells.clone(),
                                    star_entries: star_gpu.star_entries.clone(),
                                    ship_bvh_nodes: bvh_gpu.nodes_handle.clone(),
                                    ship_bvh_tris: bvh_gpu.tris_handle.clone(),
                                    local_shadow_occluders: bvh_gpu.local_occluders_handle.clone(),
                                },
                            })
                        })
                        .clone();
                    commands
                        .entity(mesh_entity)
                        .remove::<MeshMaterial3d<StandardMaterial>>()
                        .insert((
                            MeshMaterial3d(ext_handle),
                            ShipMaterialConfigured,
                            RenderLayers::layer(1),
                        ));
                } else {
                    commands
                        .entity(mesh_entity)
                        .insert((ShipMaterialConfigured, RenderLayers::layer(1)));
                }
            }
        }

        // 2. Once Corvette meshes have finished loading, extract all ship-local triangles and build
        //    the flat SAH BVH2 asynchronously on a background worker thread (0 ms startup stall).
        if configured_any {
            if let (Some(ref mut bvh_gpu), Some(ref mesh_assets)) =
                (ship_bvh_gpu.as_mut(), meshes.as_ref())
            {
                if !bvh_gpu.build_started {
                    let root_mat = root_tf_opt
                        .map(|t| t.compute_matrix())
                        .unwrap_or(Mat4::IDENTITY);
                    let mut raw_tris: Vec<[Vec3; 3]> = Vec::new();
                    let mut tf_stack: Vec<(Entity, Mat4)> = vec![(root, root_mat)];
                    while let Some((ent, acc_mat)) = tf_stack.pop() {
                        if let Ok(mesh3d) = mesh3d_query.get(ent) {
                            if let Some(m) = mesh_assets.get(&mesh3d.0) {
                                crate::bvh::ShadowBvh::extract_transformed_triangles(
                                    m,
                                    acc_mat,
                                    &mut raw_tris,
                                );
                            }
                        }
                        if let Ok(children) = children_query.get(ent) {
                            for &child in children.iter() {
                                let child_mat = node_tf_query
                                    .get(child)
                                    .map(|t| t.compute_matrix())
                                    .unwrap_or(Mat4::IDENTITY);
                                tf_stack.push((child, acc_mat * child_mat));
                            }
                        }
                    }
                    if !raw_tris.is_empty() {
                        bvh_gpu.build_started = true;
                        let (tx, rx) = std::sync::mpsc::channel();
                        bvh_gpu.pending_rx = Some(std::sync::Mutex::new(rx));
                        std::thread::spawn(move || {
                            let built = crate::bvh::ShadowBvh::from_triangles(&raw_tris);
                            let _ = tx.send(built);
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sun_light_aberration_and_doppler_tracking() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(crate::relativity::RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(AmbientLight::default());

        // Sol at universal origin
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 696_340_000.0, mass_kg: 1.989e30 },
        ));

        // Shuttle at (100,000,000, 0, 0) moving fast along -Z at beta = 0.8
        let beta = 0.8f64;
        let zeta = beta.atanh();
        let rap = DVec3::new(0.0, 0.0, -zeta);
        let v = DVec3::new(0.0, 0.0, -beta * c);
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();

        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(100_000_000.0, 0.0, 0.0)),
            RelativisticState {
                velocity: v,
                rapidity: rap,
                beta,
                beta_vec: DVec3::new(0.0, 0.0, -beta),
                gamma,
                ..default()
            },
        ));

        let light_ent = app.world_mut().spawn((
            SunDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, sun_light_tracking_system);
        app.update();

        let light_tf = app.world().get::<Transform>(light_ent).unwrap();
        let light = app.world().get::<DirectionalLight>(light_ent).unwrap();

        // Unified physical solar ray light receives relativistically aberrated sunlight matching Sol's apparent sky position.
        let ray_forward = light_tf.forward();
        assert!(
            ray_forward.z > 0.5,
            "Unified solar ray light must shine towards +Z due to aberration at 0.8c, got {}",
            ray_forward.z
        );
        assert!(light.illuminance > 0.0, "Light illuminance must be positive");
        let transverse_lux = light.illuminance;

        // Now fly directly AWAY from Sol (+X at 0.9c): direct sunlight on the local ship dims & redshifts.
        let beta_away = 0.9f64;
        let zeta_away = beta_away.atanh();
        let gamma_away = 1.0 / (1.0 - beta_away * beta_away).sqrt();
        for mut rel in app.world_mut().query::<&mut RelativisticState>().iter_mut(app.world_mut()) {
            rel.rapidity = DVec3::new(zeta_away, 0.0, 0.0);
            rel.velocity = DVec3::new(beta_away * c, 0.0, 0.0);
            rel.beta = beta_away;
            rel.beta_vec = DVec3::new(beta_away, 0.0, 0.0);
            rel.gamma = gamma_away;
        }
        app.update();

        let light_away = app.world().get::<DirectionalLight>(light_ent).unwrap();
        assert!(
            light_away.illuminance < transverse_lux * 0.05,
            "Unified solar ray light must dim strongly when Sol is receding directly aft at 0.9c (away={} vs transverse={})",
            light_away.illuminance,
            transverse_lux
        );
    }

    #[test]
    fn test_configure_ship_materials() {
        let mut app = App::new();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Mesh>>();

        let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
        let shiny_mat = materials.add(StandardMaterial {
            perceptual_roughness: 0.1,
            metallic: 0.9,
            reflectance: 0.8,
            double_sided: true,
            cull_mode: None,
            emissive: LinearRgba::WHITE,
            ..default()
        });

        // Spawn ship scene root with child mesh
        let child_mesh = app.world_mut().spawn(MeshMaterial3d(shiny_mat.clone())).id();

        app.world_mut().spawn(ShipSceneRoot).add_child(child_mesh);

        app.add_systems(Update, configure_ship_materials_system);
        app.update();

        // Check child now has ShipMaterialConfigured
        assert!(app.world().get::<ShipMaterialConfigured>(child_mesh).is_some());

        // Check material properties were corrected
        let mats = app.world().resource::<Assets<StandardMaterial>>();
        let mat = mats.get(&shiny_mat).unwrap();
        assert_eq!(mat.perceptual_roughness, 0.45);
        assert_eq!(mat.metallic, 0.35);
        assert_eq!(mat.reflectance, 0.45);
        assert!(mat.double_sided);
        assert_eq!(mat.cull_mode, None);
        assert!(mat.metallic_roughness_texture.is_none());
        assert_eq!(mat.emissive, LinearRgba::BLACK);
    }

    #[test]
    fn test_sun_light_planetary_eclipse_occlusion() {
        let mut app = App::new();
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        let mut images = Assets::<Image>::default();
        let lut_bank = crate::atmosphere::AtmosphereLutBank::build(&mut images);
        app.insert_resource(lut_bank);

        // Sol at origin (0, 0, 0)
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 696_340_000.0, mass_kg: 1.989e30 },
        ));

        // Earth at 1 AU (149,597,870.7 km) with radius 6,371 km
        let earth_x = 149_597_870_700.0;
        app.world_mut().spawn((
            UniversalPosition(DVec3::new(earth_x, 0.0, 0.0)),
            crate::celestial::CelestialBody { physical_radius: 6_371_000.0, mass_kg: 5.972e24 },
            crate::celestial::KeplerOrbit::default(),
        ));

        // Shuttle 10,000 km directly behind Earth (deep inside airless umbra)
        let shuttle_ent = app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(earth_x + 10_000_000.0, 0.0, 0.0)),
        )).id();

        let light_ent = app.world_mut().spawn((
            SunDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, sun_light_tracking_system);
        app.update();

        // Airless umbra -> unified sunlight illuminance must be 0.0
        let umbra_light = app.world().get::<DirectionalLight>(light_ent).unwrap();
        assert_eq!(umbra_light.illuminance, 0.0, "Unified solar light must be 0 in complete planetary umbra");

        // Move shuttle well out of Earth's shadow (Y = 50,000 km)
        app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap().0 =
            DVec3::new(earth_x + 10_000_000.0, 50_000_000.0, 0.0);
        app.update();

        let sunlit = app.world().get::<DirectionalLight>(light_ent).unwrap();
        assert!(sunlit.illuminance > 0.0, "Unified solar light must be positive when line of sight to Sol is clear");
        let full_sun_lux = sunlit.illuminance;

        // Now mark the occluding planet as atmospheric Terra (using real Bruneton/Hillaire LUT):
        // 1. Close behind Earth's solid bulk (10,000 km behind center -> required bend = 32.5° >> 1.13°):
        //    ZERO light may pass through solid Earth.
        let occluder_ent = app
            .world_mut()
            .query_filtered::<Entity, With<crate::celestial::KeplerOrbit>>()
            .single(app.world());
        app.world_mut().entity_mut(occluder_ent).insert(crate::celestial::EarthSurfaceBody);
        app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap().0 =
            DVec3::new(earth_x + 10_000_000.0, 0.0, 0.0);
        app.update();

        let deep_umbra_light = app.world().get::<DirectionalLight>(light_ent).unwrap();
        assert_eq!(
            deep_umbra_light.illuminance, 0.0,
            "Light must NOT pass through solid Earth when Sol is >1.13° behind limb (got {} lux)",
            deep_umbra_light.illuminance
        );

        // 2. Out at Lunar Eclipse distance (384,400 km behind Earth's center -> bend = 0.95° < 1.13°):
        //    Terra's real Bruneton/Hillaire limb transmittance casts dim crimson-red Blood-Moon light.
        app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap().0 =
            DVec3::new(earth_x + 384_400_000.0, 0.0, 0.0);
        app.update();

        let eclipse_light = app.world().get::<DirectionalLight>(light_ent).unwrap();
        let eclipse_col = eclipse_light.color.to_linear();
        assert!(
            eclipse_light.illuminance > 0.0 && eclipse_light.illuminance < full_sun_lux * 0.15,
            "Atmospheric refraction at Lunar Eclipse distance must cast dim red light (0 < {} < {})",
            eclipse_light.illuminance,
            full_sun_lux * 0.15
        );
        assert!(
            eclipse_col.red > eclipse_col.green * 2.5 && eclipse_col.red > eclipse_col.blue * 10.0,
            "Real Bruneton/Hillaire atmospheric eclipse light must be crimson-red, got {:?}",
            eclipse_col
        );
    }

    #[test]
    fn test_cosmic_searchlight_illumination_at_relativistic_speed() {
        let mut app = App::new();
        let c = 299_792_458.0;
        app.insert_resource(crate::relativity::RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });
        app.insert_resource(crate::celestial::CanopyVisorState::default());
        app.insert_resource(AmbientLight::default());

        // Sol at universal origin
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 696_340_000.0, mass_kg: 1.989e30 },
        ));

        // Shuttle at (0, 0, 100_000_000) moving at beta = 0.9 along -Z (forward flight)
        let beta = 0.9f64;
        let zeta = beta.atanh();
        let rap = DVec3::new(0.0, 0.0, -zeta);
        let v = DVec3::new(0.0, 0.0, -beta * c);
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();

        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(0.0, 0.0, 100_000_000.0)),
            RelativisticState {
                velocity: v,
                rapidity: rap,
                beta,
                beta_vec: DVec3::new(0.0, 0.0, -beta),
                gamma,
                ..default()
            },
        ));

        app.world_mut().spawn((
            SunDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        ));

        let searchlight_ent = app.world_mut().spawn((
            CosmicSearchlightDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, sun_light_tracking_system);
        app.update();

        let s_light = app.world().get::<DirectionalLight>(searchlight_ent).unwrap();
        let s_tf = app.world().get::<Transform>(searchlight_ent).unwrap();

        // At beta = 0.9, cosmic searchlight MUST be on with strong forward illuminance (> 1,000 lux)
        assert!(s_light.illuminance > 1_000.0, "Searchlight illuminance must exceed 1,000 lux at beta = 0.9, got {}", s_light.illuminance);

        // Rays arrive from forward flight direction (-Z) shining backwards towards craft (+Z)
        let fwd = s_tf.forward();
        assert!(fwd.z > 0.9, "Searchlight directional light must shine along +Z towards the front of the ship, got z: {}", fwd.z);

        // Ambient light must be boosted with blue chromaticity
        let ambient = app.world().resource::<AmbientLight>();
        assert!(ambient.brightness > 20.0, "Ambient starlight brightness must be boosted by relativistic beaming, got {}", ambient.brightness);

        // At low speed (beta = 0.15), searchlight must be completely OFF (0.0 lux, no premature pop-in)
        let mut rel_state = app.world_mut().query::<&mut RelativisticState>().single_mut(app.world_mut());
        rel_state.beta = 0.15;
        rel_state.velocity = DVec3::new(0.0, 0.0, -0.15 * c);
        app.update();

        let s_light = app.world().get::<DirectionalLight>(searchlight_ent).unwrap();
        assert_eq!(s_light.illuminance, 0.0, "Searchlight illuminance must be 0.0 lux at beta = 0.15");
        assert!(!s_light.shadows_enabled, "Sky beam self-shadows must turn off at rest for 0 ms GPU cost");

        // Now fly at beta = 0.90 directly toward an occluding planet (Terra at 100 km ahead) -> beam MUST be blocked.
        let mut rel_state = app.world_mut().query::<&mut RelativisticState>().single_mut(app.world_mut());
        rel_state.beta = beta;
        rel_state.rapidity = rap;
        rel_state.velocity = v;
        rel_state.gamma = gamma;
        app.world_mut().spawn((
            UniversalPosition(DVec3::new(0.0, 0.0, 100_000_000.0 - 6_471_000.0)),
            crate::celestial::CelestialBody {
                physical_radius: 6_371_000.0,
                mass_kg: 5.972e24,
            },
            crate::celestial::KeplerOrbit::circular(None, 1.496e11, 0.0, 31_557_600.0, 0.0),
        ));
        app.update();

        let s_light_occ = app.world().get::<DirectionalLight>(searchlight_ent).unwrap();
        assert!(
            s_light_occ.illuminance < 100.0,
            "Planet blocking ~80° of the forward aberration cone must cut >93% of relativistic sky glow, got {} lux",
            s_light_occ.illuminance
        );
    }

    #[test]
    fn test_ship_flashlight_cycling_and_spotlight_updates() {
        let mut app = App::new();
        app.insert_resource(ShipFlashlightState::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        let mut nav = crate::navigation::NavigationComputer::default();
        nav.closest_altitude_m = Some(500_000.0); // 500 km lunar/planetary orbit
        app.insert_resource(nav);

        let mut mats = Assets::<StandardMaterial>::default();
        let led_mat = mats.add(StandardMaterial::default());
        app.insert_resource(mats);

        let lamp_ent = app.world_mut().spawn((
            ShipFloodlight,
            SpotLight {
                intensity: 0.0,
                shadows_enabled: false,
                ..default()
            },
        )).id();
        let glow_ent = app.world_mut().spawn((
            ShipFloodlightGlow,
            PointLight {
                intensity: 0.0,
                shadows_enabled: false,
                ..default()
            },
        )).id();
        app.world_mut().spawn((
            ShipFloodlightLed,
            MeshMaterial3d(led_mat.clone()),
        ));

        app.add_systems(Update, (ship_flashlight_input_system, ship_flashlight_update_system).chain());

        let expected_off_emissive = LinearRgba::rgb(
            FLOODLIGHT_LED_COLOR.red * FLOODLIGHT_LED_OFF_BRIGHTNESS,
            FLOODLIGHT_LED_COLOR.green * FLOODLIGHT_LED_OFF_BRIGHTNESS,
            FLOODLIGHT_LED_COLOR.blue * FLOODLIGHT_LED_OFF_BRIGHTNESS,
        );

        // 1. Default Off -> intensity 0, LED at standby OFF brightness
        app.update();
        assert_eq!(app.world().resource::<ShipFlashlightState>().mode, FlashlightMode::Off);
        assert_eq!(app.world().get::<SpotLight>(lamp_ent).unwrap().intensity, 0.0);
        assert_eq!(app.world().get::<PointLight>(glow_ent).unwrap().intensity, 0.0);
        assert_eq!(app.world().resource::<Assets<StandardMaterial>>().get(&led_mat).unwrap().emissive, expected_off_emissive);

        // 2. Press B -> Adaptive Wide Landing Flood (up to 15 km descent, gentler than HighBeam)
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyB);
        app.update();
        assert_eq!(app.world().resource::<ShipFlashlightState>().mode, FlashlightMode::Flood);
        let flood_spot = app.world().get::<SpotLight>(lamp_ent).unwrap();
        assert!(flood_spot.intensity > 1e11, "Flood mode must emit clean landing lumens");
        assert!(flood_spot.range >= 15_000.0 && flood_spot.range <= 45_000.0, "Flood mode range must stay close-range");
        assert!(app.world().get::<PointLight>(glow_ent).unwrap().intensity > 10_000.0);
        let flood_led_r = app.world().resource::<Assets<StandardMaterial>>().get(&led_mat).unwrap().emissive.red;
        assert!(flood_led_r > 5.0, "Flood LED emissive must be brightly lit");

        // 3. Press B again -> Adaptive Orbital High Beam (always strictly brighter than Flood)
        let flood_intensity = flood_spot.intensity;
        let flood_angle = flood_spot.outer_angle;
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyB);
            kb.press(KeyCode::KeyB);
        }
        app.update();
        assert_eq!(app.world().resource::<ShipFlashlightState>().mode, FlashlightMode::HighBeam);
        let high_spot = app.world().get::<SpotLight>(lamp_ent).unwrap();
        assert!(high_spot.intensity > flood_intensity * 100.0, "Orbital high beam must scale well above Flood at 500 km");
        // Verify Flood is ALSO strictly softer than HighBeam at close approach (500 m & 100 m)
        let (flood_500, _, _, _) = FlashlightMode::Flood.spotlight_params(500.0, 816_000.0);
        let (high_500, _, _, _) = FlashlightMode::HighBeam.spotlight_params(500.0, 816_000.0);
        assert!(flood_500 < high_500, "Flood must always stay softer than HighBeam at 500 m: {} vs {}", flood_500, high_500);
        let (flood_100, _, _, _) = FlashlightMode::Flood.spotlight_params(100.0, 816_000.0);
        let (high_100, _, _, _) = FlashlightMode::HighBeam.spotlight_params(100.0, 816_000.0);
        assert!(flood_100 < high_100, "Flood must always stay softer than HighBeam at 100 m: {} vs {}", flood_100, high_100);
        assert!(high_spot.outer_angle < flood_angle, "High beam cone must be tighter than landing flood");
        assert!(high_spot.range >= 1_500_000.0, "Orbital high beam range must reach well beyond 500 km");
        let high_led_r = app.world().resource::<Assets<StandardMaterial>>().get(&led_mat).unwrap().emissive.red;
        assert!(high_led_r > flood_led_r * 2.0, "High beam LED emissive must shine brighter than Flood");

        // 4. Press B again -> Off
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyB);
            kb.press(KeyCode::KeyB);
        }
        app.update();
        assert_eq!(app.world().resource::<ShipFlashlightState>().mode, FlashlightMode::Off);
        assert_eq!(app.world().get::<SpotLight>(lamp_ent).unwrap().intensity, 0.0);
        assert_eq!(app.world().get::<PointLight>(glow_ent).unwrap().intensity, 0.0);
        assert_eq!(app.world().resource::<Assets<StandardMaterial>>().get(&led_mat).unwrap().emissive, expected_off_emissive);

        // 5. While paused, pressing B must NOT toggle the beam mode
        app.insert_resource(SimulationPause(true));
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyB);
            kb.press(KeyCode::KeyB);
        }
        app.update();
        assert_eq!(
            app.world().resource::<ShipFlashlightState>().mode,
            FlashlightMode::Off,
            "Pressing B while paused must not change beam mode"
        );
    }

    #[test]
    fn test_high_beam_scales_with_object_size_and_keeps_small_object_floor() {
        let phobos_r = 11_267.0;        // ~11 km small moon
        let earth_r = 6_371_000.0;      // ~6,371 km terrestrial planet
        let planet9_r = 19_113_000.0;   // ~19,113 km ice giant
        let jupiter_r = 69_911_000.0;   // ~69,911 km gas giant

        // 1. Small object floor: even tiny Phobos gets an 8,000 km reach floor so it lights up from afar
        let (phobos_int, phobos_range, _, _) = FlashlightMode::HighBeam.spotlight_params(6_000_000.0, phobos_r);
        assert!(phobos_range >= 18_000_000.0, "Tiny objects must still have far searchlight range: {}", phobos_range);
        assert!(phobos_int > 1e17, "Tiny object at 6,000 km must still receive strong lumens: {}", phobos_int);

        // 2. Bigger objects are brighter at the exact same surface altitude
        let (small_int, small_range, _, _) = FlashlightMode::HighBeam.spotlight_params(1_000_000.0, phobos_r);
        let (earth_int, earth_range, _, _) = FlashlightMode::HighBeam.spotlight_params(1_000_000.0, earth_r);
        let (p9_int, p9_range, _, _) = FlashlightMode::HighBeam.spotlight_params(1_000_000.0, planet9_r);
        let (jup_int, jup_range, _, _) = FlashlightMode::HighBeam.spotlight_params(1_000_000.0, jupiter_r);
        assert!(earth_int > small_int * 1.5, "Earth must be brighter than small moon at same altitude");
        assert!(p9_int > earth_int * 1.3, "Planet Nine must be brighter than Earth at same altitude");
        assert!(jup_int > p9_int * 1.4, "Jupiter must be brighter than Planet Nine at same altitude");
        assert!(jup_range > p9_range && p9_range > earth_range && earth_range > small_range);

        // 3. Large distant worlds (Planet Nine at 120,000 km, Jupiter at 500,000 km) stay within reach and finite in f32
        let (p9_far_int, p9_far_range, _, _) = FlashlightMode::HighBeam.spotlight_params(120_000_000.0, planet9_r);
        let (jup_far_int, jup_far_range, _, _) = FlashlightMode::HighBeam.spotlight_params(500_000_000.0, jupiter_r);
        assert!(p9_far_range > 350_000_000.0 && p9_far_int.is_finite());
        assert!(jup_far_range > 1_500_000_000.0 && jup_far_int.is_finite());
    }

    #[test]
    fn test_line_of_sight_beam_ignores_nav_target_and_scales_to_visible_body() {
        let mut app = App::new();
        app.insert_resource(ShipFlashlightState {
            mode: FlashlightMode::HighBeam,
        });

        // Shuttle at origin facing -Z
        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                UniversalPosition(DVec3::ZERO),
                Transform::IDENTITY,
            ))
            .id();

        // Terra 25,000 km altitude straight ahead (-Z)
        let terra_r = 6_371_000.0;
        let terra_ent = app
            .world_mut()
            .spawn((
                crate::celestial::CelestialBody {
                    physical_radius: terra_r,
                    mass_kg: 5.972e24,
                },
                UniversalPosition(DVec3::new(0.0, 0.0, -(25_000_000.0 + terra_r))),
            ))
            .id();

        // Station Alpha (80 m) at 24,000 km straight ahead (sub-pixel speck in front of Terra)
        let station_ent = app
            .world_mut()
            .spawn((
                crate::celestial::CelestialBody {
                    physical_radius: 80.0,
                    mass_kg: 4.5e5,
                },
                UniversalPosition(DVec3::new(0.0, 0.0, -24_000_000.0)),
            ))
            .id();

        // Luna 25,000 km altitude directly behind (+Z)
        let luna_r = 1_737_400.0;
        let _luna_ent = app
            .world_mut()
            .spawn((
                crate::celestial::CelestialBody {
                    physical_radius: luna_r,
                    mass_kg: 7.342e22,
                },
                UniversalPosition(DVec3::new(0.0, 0.0, 25_000_000.0 + luna_r)),
            ))
            .id();

        let lamp_ent = app
            .world_mut()
            .spawn((
                ShipFloodlight,
                SpotLight {
                    intensity: 0.0,
                    shadows_enabled: false,
                    ..default()
                },
            ))
            .id();

        // Even with [T] locked onto Station Alpha, beam MUST illuminate Terra in front of us.
        let mut nav = crate::navigation::NavigationComputer::default();
        nav.target_entity = Some(station_ent);
        nav.target_radius_m = 80.0;
        nav.altitude_m = Some(24_000_000.0);
        nav.is_in_front = true;
        nav.bearing_deg = 0.0;
        nav.closest_body_entity = Some(terra_ent);
        nav.closest_body_radius_m = terra_r;
        nav.closest_altitude_m = Some(25_000_000.0);
        app.insert_resource(nav);

        app.add_systems(Update, ship_flashlight_update_system);
        app.update();

        let spot_terra = *app.world().get::<SpotLight>(lamp_ent).unwrap();
        assert!(
            spot_terra.range > 80_000_000.0,
            "Looking at Terra while targeting distant Station Alpha must illuminate Terra (range={} m)",
            spot_terra.range
        );

        // Turn ship 180 deg to look at Luna (25,000 km away, smaller than Terra) -> less light.
        app.world_mut()
            .get_mut::<Transform>(shuttle_ent)
            .unwrap()
            .rotation = Quat::from_rotation_y(std::f32::consts::PI);
        app.update();

        let spot_luna = *app.world().get::<SpotLight>(lamp_ent).unwrap();
        assert!(
            spot_luna.intensity < spot_terra.intensity * 0.7,
            "Looking at smaller Luna must emit less light than big Terra (luna={} vs terra={})",
            spot_luna.intensity,
            spot_terra.intensity
        );

        // Turn back toward Terra & place Station Alpha 10 km ahead -> resolved station adapts down cleanly.
        app.world_mut()
            .get_mut::<Transform>(shuttle_ent)
            .unwrap()
            .rotation = Quat::IDENTITY;
        app.world_mut()
            .get_mut::<UniversalPosition>(station_ent)
            .unwrap()
            .0 = DVec3::new(0.0, 0.0, -10_000.0);
        app.update();

        let spot_station = *app.world().get::<SpotLight>(lamp_ent).unwrap();
        assert!(
            spot_station.range < 100_000.0,
            "Flying 10 km in front of Station Alpha must adapt beam to local station scale (range={} m)",
            spot_station.range
        );
    }

    #[test]
    fn test_solar_proximity_illuminance_interstellar_falloff() {
        let f_earth = solar_proximity_illuminance_factor(1.0);
        let f_pluto = solar_proximity_illuminance_factor(39.5);
        let f_p9 = solar_proximity_illuminance_factor(500.0);
        let f_1ly = solar_proximity_illuminance_factor(63_241.0);
        let f_28ly = solar_proximity_illuminance_factor(28.48 * 63_241.0);

        assert!((f_earth - 1.0).abs() < 0.01, "Earth at 1 AU should have ~1.0x solar illuminance");
        assert!(f_pluto > 0.20 && f_pluto < 0.35, "Pluto at 39.5 AU must stay clearly lit, got {}", f_pluto);
        assert!(f_p9 > 0.01 && f_p9 < f_pluto, "Planet Nine at 500 AU should be dimly lit, got {}", f_p9);
        assert!(f_1ly * 4_500.0 < 0.01, "At 1 ly, Sol should contribute < 0.01 lux, got {} lux", f_1ly * 4_500.0);
        assert!(f_28ly * 4_500.0 < 1e-5, "At 28.48 ly, Sol must not light up the ship, got {} lux", f_28ly * 4_500.0);
    }

    #[test]
    fn test_star_s2_illuminates_shuttle_at_galactic_center() {
        let mut app = App::new();
        app.insert_resource(crate::celestial::CanopyVisorState::default());

        // Sol at origin (26,670 ly away -> 0 lux)
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody {
                physical_radius: crate::lighting::SOLAR_RADIUS_M,
                mass_kg: 1.98847e30,
            },
        ));

        // Star S2 at Galactic Center (26,670 ly away, 7 R_sol, 28,500 K B0V)
        let gc = DVec3::new(0.0, 0.0, -26_670.0 * crate::gr::LIGHT_YEAR_METERS);
        let s2_offset = DVec3::new(0.29 * 149_597_870_700.0, 0.0, 0.0);
        let (s2_hi, s2_lo) = crate::coords::two_sum_dvec3(gc, s2_offset);
        app.world_mut().spawn((
            UniversalPosition(s2_hi),
            crate::coords::UniversalPositionResidual(s2_lo),
            crate::celestial::KeplerOrbit {
                parent: None,
                semi_major_axis: 970.0 * 149_597_870_700.0,
                eccentricity: 0.8846,
                inclination_rad: 0.0,
                longitude_of_ascending_node_rad: 0.0,
                argument_of_periapsis_rad: 0.0,
                orbital_period_seconds: 16.05 * 365.25 * 86_400.0,
                initial_mean_anomaly: 0.0,
                gr_precession_rad_per_s: 0.0,
            },
            crate::celestial::CelestialBody {
                physical_radius: 7.0 * crate::lighting::SOLAR_RADIUS_M,
                mass_kg: 14.0 * 1.98847e30,
            },
            crate::celestial::RelativisticOpticsBody {
                base_color: LinearRgba::rgb(14.0, 20.0, 42.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 28_500.0,
            },
        ));

        // Shuttle hovering 0.29 AU from Star S2
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(gc),
            RelativisticState::default(),
        ));

        let light_ent = app
            .world_mut()
            .spawn((
                SunDirectionalLight,
                DirectionalLight::default(),
                Transform::default(),
            ))
            .id();

        app.add_systems(Update, sun_light_tracking_system);
        app.update();

        let light = app.world().get::<DirectionalLight>(light_ent).unwrap();
        let tf = app.world().get::<Transform>(light_ent).unwrap();
        assert!(
            light.illuminance > 8_000.0,
            "Hovering 0.29 AU from blazing 28,500 K Star S2 must strongly illuminate shuttle, got {} lux",
            light.illuminance
        );
        // Light ray must travel from Star S2 (+X) toward shuttle (-X)
        assert!(
            tf.forward().x < -0.95,
            "Light ray should point from Star S2 (+X) toward shuttle (-X), got {:?}",
            tf.forward()
        );
        let c_lin = light.color.to_linear();
        assert!(
            c_lin.blue > c_lin.red,
            "28,500 K B0V Star S2 must illuminate the ship with icy blue-white light, got {:?}",
            c_lin
        );
    }

    #[test]
    fn test_triaxial_ellipsoid_haumea_flashlight_pole_waist_and_tip() {
        let mut app = App::new();
        app.insert_resource(ShipFlashlightState {
            mode: FlashlightMode::HighBeam,
        });
        let haumea_ell = crate::celestial::EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            Transform::IDENTITY,
            crate::celestial::CelestialBody {
                physical_radius: 816_000.0,
                mass_kg: 4.006e21,
            },
            haumea_ell,
        ));

        // 1. Approaching Haumea's flattened +Y pole (r = 513 km) at 256 km true altitude (dist = 769 km < 816 km mean radius):
        //    High Beam must see true polar altitude (~256 km), NOT clamp to 0 m (which collapsed brightness 40,000,000x).
        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                UniversalPosition(DVec3::new(0.0, 769_000.0, 0.0)),
                Transform::IDENTITY.looking_at(Vec3::NEG_Y, Vec3::Z),
            ))
            .id();
        let bow_ent = app
            .world_mut()
            .spawn((ShipFloodlight, SpotLight::default(), Transform::default()))
            .id();
        app.add_systems(Update, ship_flashlight_update_system);
        app.update();

        let (expected_pole_int, _, _, _) =
            FlashlightMode::HighBeam.spotlight_params(256_000.0, 1_161_000.0);
        let actual_pole_int = app.world().get::<SpotLight>(bow_ent).unwrap().intensity;
        assert!(
            actual_pole_int > expected_pole_int * 0.85,
            "High Beam at 256 km over Haumea's 513 km pole must scale to 256 km (not 0 m!), got {actual_pole_int:.2e} vs expected {expected_pole_int:.2e}"
        );

        // 2. Landed on Haumea's +Z waist (r = 852 km > 816 km mean radius) in Flood mode:
        //    Floodlight must see 0 m true surface altitude (d_eff = 30 m), NOT 36 km -> 15 km blinding flare.
        app.world_mut().resource_mut::<ShipFlashlightState>().mode = FlashlightMode::Flood;
        {
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            upos.0 = DVec3::new(0.0, 0.0, 852_000.0);
            let mut tf = app.world_mut().get_mut::<Transform>(shuttle_ent).unwrap();
            *tf = Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
        }
        app.update();
        let (expected_landed_int, _, _, _) =
            FlashlightMode::Flood.spotlight_params(0.0, 1_161_000.0);
        let actual_waist_int = app.world().get::<SpotLight>(bow_ent).unwrap().intensity;
        assert!(
            (actual_waist_int - expected_landed_int).abs() / expected_landed_int < 0.01,
            "Floodlight landed on Haumea's +Z waist must use 0 m (d_eff=30 m) power, got {actual_waist_int:.2e} vs {expected_landed_int:.2e}"
        );

        // 3. Landed on Haumea's +X tip (r = 1,161 km > 816 km mean radius) in Flood mode:
        //    Must also use gentle 0 m power (NOT 345 km -> 15 km blinding flare).
        {
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            upos.0 = DVec3::new(1_161_000.0, 0.0, 0.0);
            let mut tf = app.world_mut().get_mut::<Transform>(shuttle_ent).unwrap();
            *tf = Transform::from_rotation(Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2));
        }
        app.update();
        let actual_tip_int = app.world().get::<SpotLight>(bow_ent).unwrap().intensity;
        assert!(
            (actual_tip_int - expected_landed_int).abs() / expected_landed_int < 0.01,
            "Floodlight landed on Haumea's +X tip must use 0 m (d_eff=30 m) power, got {actual_tip_int:.2e} vs {expected_landed_int:.2e}"
        );
    }

    #[test]
    fn test_rcs_nozzle_configuration_and_mesh_geometry() {
        assert_eq!(RCS_THRUSTER_NOZZLES.len(), 22);
        let emitters = build_rcs_nozzle_emitters();
        assert_eq!(emitters.len(), 22);
        for (spec, em) in RCS_THRUSTER_NOZZLES.iter().zip(emitters.iter()) {
            let dir = Vec3::from_array(spec.exhaust_dir);
            assert!(
                (dir.length() - 1.0).abs() < 2e-3,
                "RCS nozzle '{}' exhaust_dir must be unit length, got {}",
                spec.label,
                dir.length()
            );
            assert!(
                spec.aperture_half[0] > 0.5
                    && spec.aperture_half[1] > 0.5
                    && spec.length_scale > 0.0
            );
            assert!((em.aperture_u.length() - 1.0).abs() < 1e-4);
            assert!((em.aperture_v.length() - 1.0).abs() < 1e-4);
            assert!(em.aperture_u.dot(em.aperture_v).abs() < 1e-4);
            assert!(em.puff_start_radius > 0.2);
        }

        let empty_mesh = build_empty_rcs_cloud_mesh();
        assert!(empty_mesh.attribute(Mesh::ATTRIBUTE_POSITION).is_some());
        assert!(empty_mesh.attribute(Mesh::ATTRIBUTE_NORMAL).is_some());
        assert!(empty_mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_some());
    }

    #[test]
    fn test_ship_shadow_cascades_cover_entire_corvette_at_all_distances_and_gpu_tiers() {
        // 1. Cockpit / close view (<= 105 m): tight 4 cascades starting at 0.1 m covering the full bow
        let cockpit = compute_ship_shadow_cascades(31.0);
        assert_eq!(cockpit.bounds.len(), 4);
        assert!((cockpit.minimum_distance - 0.1).abs() < 1e-4);
        assert!(cockpit.bounds[0] <= 32.0 && cockpit.bounds[1] >= 70.0 && cockpit.bounds[2] >= 120.0 && cockpit.bounds[3] >= 240.0);

        // 2. Chase orbit at 278 m and max 358 m: entire 168 m Corvette ([cam_dist - 92, cam_dist + 92])
        //    must lie strictly inside [minimum_distance, bounds[3]] with zero half-shadow cutoff
        for &cam_dist in &[145.0_f32, 222.0, 278.0, 358.0] {
            let cfg = compute_ship_shadow_cascades(cam_dist);
            assert_eq!(cfg.bounds.len(), 4);
            assert!(
                cfg.minimum_distance <= cam_dist - 92.0,
                "Near edge of Corvette must be inside cascade range at {cam_dist} m"
            );
            assert!(
                *cfg.bounds.last().unwrap() >= cam_dist + 92.0,
                "Far edge of Corvette must be inside cascade range at {cam_dist} m"
            );
        }

        // 3. Hardware shadow-map scaling: 4096px on >= 6 GiB discrete GPU, 2048px on iGPU / low VRAM
        assert_eq!(
            crate::celestial::choose_directional_shadow_map_size(true, Some(8.0), 32768),
            4096
        );
        assert_eq!(
            crate::celestial::choose_directional_shadow_map_size(true, Some(4.0), 16384),
            2048
        );
        assert_eq!(
            crate::celestial::choose_directional_shadow_map_size(false, Some(8.0), 16384),
            2048
        );

        // 4. ECS system dynamically updates `CascadeShadowConfig` when Chase camera moves out to 350 m
        let mut app = App::new();
        let cam_ent = app
            .world_mut()
            .spawn((
                crate::camera::ShipOverlayCamera,
                Transform::from_xyz(0.0, 0.0, 350.0),
            ))
            .id();
        let sun_ent = app
            .world_mut()
            .spawn((SunDirectionalLight, compute_ship_shadow_cascades(35.0)))
            .id();
        app.add_systems(Update, update_ship_shadow_cascades_system);
        app.update();

        let far_cfg = app.world().get::<CascadeShadowConfig>(sun_ent).unwrap();
        assert!(far_cfg.minimum_distance >= 245.0 && *far_cfg.bounds.last().unwrap() >= 490.0);

        // Moving back to Cockpit (31 m) snaps cascades back to close range
        app.world_mut()
            .get_mut::<Transform>(cam_ent)
            .unwrap()
            .translation = Vec3::new(0.0, 10.7, 29.0);
        app.update();
        let near_cfg = app.world().get::<CascadeShadowConfig>(sun_ent).unwrap();
        assert!((near_cfg.minimum_distance - 0.1).abs() < 1e-4);
    }

    #[test]
    fn test_sync_ship_shadow_mode_toggles_not_shadow_caster_and_map_size() {
        let mut app = App::new();
        app.insert_resource(bevy::pbr::DirectionalLightShadowMap { size: 4096 });
        app.insert_resource(ShipShadowSettings {
            raytraced_shadows: true,
            auto_configured: true,
        });
        app.insert_resource(crate::celestial::TextureQualityConfig {
            is_discrete_gpu: true,
            detected_vram_gb: Some(12.0),
            hardware_max_texture_dimension: 32768,
            ..default()
        });
        let bvh_gpu = ShipShadowBvhGpu {
            nodes_handle: Handle::default(),
            tris_handle: Handle::default(),
            local_occluders_handle: Handle::default(),
            build_started: true,
            ready: true,
            tri_count: 100,
            pending_rx: None,
        };
        app.insert_resource(bvh_gpu);
        let hull_ent = app.world_mut().spawn(ShipMaterialConfigured).id();

        app.add_systems(Update, sync_ship_shadow_mode_system);
        app.update();

        // RT active -> Corvette meshes skip raster shadow pass & shadow map shrinks to 1024 px
        assert!(app.world().get::<bevy::pbr::NotShadowCaster>(hull_ent).is_some());
        assert_eq!(app.world().resource::<bevy::pbr::DirectionalLightShadowMap>().size, 1024);

        // Toggle back to Raster -> NotShadowCaster removed & 4096 px shadow map restored
        app.world_mut()
            .resource_mut::<ShipShadowSettings>()
            .raytraced_shadows = false;
        app.update();
        assert!(app.world().get::<bevy::pbr::NotShadowCaster>(hull_ent).is_none());
        assert_eq!(app.world().resource::<bevy::pbr::DirectionalLightShadowMap>().size, 4096);
    }

    #[test]
    fn test_black_hole_disk_light_swings_to_blue_escape_cone_inside_photon_sphere() {
        let r_s = 12_700_000_000.0_f64;
        let outer_m = 20.0 * r_s;
        let to_bh = DVec3::NEG_Z; // Black Hole straight ahead (-Z)

        // 1. Far outside (r = 10 r_s): light arrives from +to_bh with warm amber ADAF color
        let (dir_far, g_far, fade_far, _) =
            compute_black_hole_disk_light_params(to_bh, 10.0 * r_s, r_s, outer_m)
                .expect("r = 10 r_s must be active");
        assert!(
            dir_far.dot(to_bh) > 0.999,
            "At r = 10 r_s, disk light must arrive from +to_bh, got {:?}",
            dir_far
        );
        assert!((fade_far - 1.0).abs() < 1e-4);
        let rest_col = crate::relativity::blackbody_temperature_to_linear_rgb(2_650.0);
        let (far_col, _) = crate::relativity::blackbody_star_doppler_tinted(rest_col, 2_650.0, g_far);
        assert!(
            far_col.red > far_col.blue,
            "At r = 10 r_s, ADAF disk light must stay warm amber (got {:?})",
            far_col
        );

        // 2. Deep inside photon sphere (r = 1.15 r_s, escaping outward at beta = 0.426c):
        //    light MUST swing 180° to -to_bh (rear escape cone) and shift icy blue-white (B > R).
        let (dir_near, g_near, fade_near, _) =
            compute_black_hole_disk_light_params(to_bh, 1.15 * r_s, r_s, outer_m)
                .expect("r = 1.15 r_s must remain active outside horizon");
        assert!(
            dir_near.dot(-to_bh) > 0.999,
            "At r = 1.15 r_s, all visible disk light must arrive from rear escape cone (-to_bh), got {:?}",
            dir_near
        );
        assert!(fade_near > 0.95 && g_near > 2.4);
        let rap_away = (-to_bh) * 0.426_f64.atanh();
        let d_kin = crate::relativity::relativistic_doppler_factor_from_rapidity(dir_near, rap_away) as f32;
        let (near_col, _) = crate::relativity::blackbody_star_doppler_tinted(
            rest_col,
            2_650.0,
            d_kin * g_near,
        );
        assert!(
            near_col.blue > near_col.red,
            "At r = 1.15 r_s escaping at 0.426c, escape-cone light must be icy blue (got {:?})",
            near_col
        );

        // 3. Inside Event Horizon (r = 0.95 r_s): exterior disk light turns off cleanly
        assert!(compute_black_hole_disk_light_params(to_bh, 0.95 * r_s, r_s, outer_m).is_none());
    }
}
