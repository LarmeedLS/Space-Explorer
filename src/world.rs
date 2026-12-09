use bevy::math::DVec3;
use bevy::prelude::*;
use bevy::render::view::RenderLayers;
use crate::coords::UniversalPosition;
use crate::flight::{EngineBayLight, EngineSlat, Shuttle, SimulationPause};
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

/// World-space directional sunlight (Layer 0: planets, moons, rings, stations).
#[derive(Component)]
pub struct SunDirectionalLight;

/// Ship-only directional sunlight (Layer 1: shuttle hull & cockpit).
/// Eclipsed smoothly to 0 lux in planetary umbra without turning off sunlight on the Moon/planets.
#[derive(Component)]
pub struct ShipSunDirectionalLight;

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
        (Entity, &UniversalPosition, &crate::celestial::CelestialBody),
        (
            Without<Shuttle>,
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

        for (_ent, body_upos, body) in bodies_query.iter() {
            let rel = body_upos.0 - shuttle_upos.0;
            let dist = rel.length();
            if dist < 1.0 {
                continue;
            }
            let r = body.physical_radius.max(1.0);
            let alt = (dist - r).max(0.0);

            // Check whether this body lies within High Beam's smooth falloff envelope
            let reach = high_beam_max_reach_m(r);
            let full_falloff = reach * 3.0 + r * 2.0;
            if alt > full_falloff * 1.1 {
                continue;
            }

            let to_body = rel / dist;
            let cos_angle = to_body.dot(beam_world_dir).clamp(-1.0, 1.0);
            let angle = cos_angle.acos();
            let ang_r = (r / dist).clamp(0.0, 1.0).asin();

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
                    best_center_resolved = Some((alt, r, slant_alt));
                }
            } else if resolved {
                if best_cone_resolved.map_or(true, |(b_alt, _, _)| alt < b_alt) {
                    best_cone_resolved = Some((alt, r, slant_alt));
                }
            } else if in_center {
                if best_center_any.map_or(true, |(b_alt, _, _)| alt < b_alt) {
                    best_center_any = Some((alt, r, slant_alt));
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
            if let Ok((_, body_upos, _)) = bodies_query.get(c_ent) {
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
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut star_materials: ResMut<Assets<crate::stars::RelativisticStarMaterial>>,
    mut dust_halo_materials: ResMut<Assets<crate::stars::InterstellarDustHaloMaterial>>,
    mut cmb_materials: ResMut<Assets<crate::stars::RealCmbMaterial>>,
    mut storage_buffers: ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>,
    mut celestial_mats: crate::celestial::CelestialMaterialAssets,
    mut earth_surface_materials: ResMut<Assets<crate::celestial::EarthSurfaceMaterial>>,
    mut earth_clouds_materials: ResMut<Assets<crate::celestial::EarthCloudsMaterial>>,
    mut earth_atmo_materials: ResMut<Assets<crate::celestial::EarthAtmosphereMaterial>>,
    atmo_luts: Res<crate::atmosphere::AtmosphereLutBank>,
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
    // 1a. Dynamic World Sun Directional Light (Layer 0: illuminates planets, moons, rings, stations;
    // never darkened when the player's ship ducks into a planet's shadow)
    commands.spawn((
        SunDirectionalLight,
        RenderLayers::layer(0),
        DirectionalLight {
            illuminance: 4_500.0,
            color: Color::srgb(1.0, 1.0, 1.0),
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, 50.0, 200.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 1b. Dynamic Ship Sun Directional Light (Layer 1: illuminates only the player's ship;
    // smoothly eclipsed to 0 lux in planetary umbra so the hull goes dark while the Moon stays sunlit)
    commands.spawn((
        ShipSunDirectionalLight,
        RenderLayers::layer(1),
        DirectionalLight {
            illuminance: 4_500.0,
            color: Color::srgb(1.0, 1.0, 1.0),
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, 50.0, 200.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 1c. Dynamic Cosmic Searchlight Directional Light (Relativistic Starfield Beaming on both universe & ship)
    commands.spawn((
        CosmicSearchlightDirectionalLight,
        RenderLayers::from_layers(&[0, 1]),
        DirectionalLight {
            illuminance: 0.0,
            color: Color::srgb(0.35, 0.65, 1.0),
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, -150.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 2. Spawn the Player's Space Shuttle with Universal Coordinates
    spawn_shuttle(
        &mut commands,
        &mut meshes,
        &mut materials,
        &asset_server,
        loading_tracker.as_deref_mut(),
        j2000_days,
    );

    // 3. Spawn Procedural 12,000-star Cosmos & Real GPU CMB Sphere (Morgan-Keenan Blackbody Spectra)
    //    Also uploads the exact same 12,000 stars to a ~0.5 MB GPU spatial buffer for 1:1 GR lensing!
    let star_catalog_gpu = crate::stars::spawn_procedural_starfield(
        &mut commands,
        &mut meshes,
        &mut star_materials,
        &mut dust_halo_materials,
        &mut cmb_materials,
        &mut storage_buffers,
    );

    // 4. Spawn 1:1 Scale Authentic Solar System at real-world UTC epoch (Default Universe Mode)
    crate::celestial::spawn_realistic_solar_system(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut celestial_mats,
        &mut earth_surface_materials,
        &mut earth_clouds_materials,
        &mut earth_atmo_materials,
        &atmo_luts,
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

fn spawn_shuttle(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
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

    let shuttle_entity = commands
        .spawn((
            Shuttle::default(),
            initial_rel_state,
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

        // 2. LEFT ENGINE (4 Glowing Rectangular Slats)
        for &[x, y, z] in &LEFT_ENGINE_SLAT_POSITIONS {
            parent.spawn((
                EngineSlat,
                RenderLayers::layer(1),
                Mesh3d(slat_mesh.clone()),
                MeshMaterial3d(engine_slat_material.clone()),
                Transform::from_xyz(x, y, z),
            ));
        }

        // Left Engine Bay Lighting (Ambient plasma illumination on hull & nearby landing surface)
        parent.spawn((
            EngineBayLight { base_intensity: 28_000.0 },
            RenderLayers::from_layers(&[0, 1]),
            PointLight {
                color: Color::srgb(1.0, 0.55, 0.15),
                intensity: 4_200.0,
                range: 40.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(-18.45, -3.1, 79.2),
        ));

        // 3. RIGHT ENGINE (4 Glowing Rectangular Slats)
        for &[x, y, z] in &RIGHT_ENGINE_SLAT_POSITIONS {
            parent.spawn((
                EngineSlat,
                RenderLayers::layer(1),
                Mesh3d(slat_mesh.clone()),
                MeshMaterial3d(engine_slat_material.clone()),
                Transform::from_xyz(x, y, z),
            ));
        }

        // Right Engine Bay Lighting (Ambient plasma illumination on hull & nearby landing surface)
        parent.spawn((
            EngineBayLight { base_intensity: 28_000.0 },
            RenderLayers::from_layers(&[0, 1]),
            PointLight {
                color: Color::srgb(1.0, 0.55, 0.15),
                intensity: 4_200.0,
                range: 40.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(18.45, -3.1, 79.2),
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
                RenderLayers::layer(1),
                Mesh3d(floodlight_led_mesh.clone()),
                MeshMaterial3d(floodlight_led_material.clone()),
                Transform::from_xyz(x, y, z).with_rotation(led_rot),
            ));

            // Forward SpotLight beam (Layer 0 ONLY: illuminates planets/moons without blasting ship nose bloom!)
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
    });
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
        base_color: Color::WHITE,
        emissive: LinearRgba::rgb(0.4, 3.5, 5.0),
        unlit: true,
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

            // Rotating Ring Habitat
            station.spawn((
                Mesh3d(hub_ring_mesh),
                MeshMaterial3d(station_metal),
                crate::celestial::RelativisticOpticsBody {
                    base_color: LinearRgba::new(0.75, 0.78, 0.84, 1.0),
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 290.0,
                },
                Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            ));

            // Large Solar Array Left & Right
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
                    Transform::from_xyz(x_wing, 0.0, 0.0),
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
                        base_color: Color::WHITE,
                        emissive: base_emissive,
                        unlit: true,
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
                    unlit: true,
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

/// Dynamically aligns the primary DirectionalLight to shine from Sol towards the player's shuttle,
/// taking relativistic aberration, Doppler shift, and canopy visor transmittance into account.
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
        (&UniversalPosition, &crate::raytrace::GravitatingCompactObject),
        Without<Shuttle>,
    >,
    shuttle_query: Query<(&UniversalPosition, Option<&RelativisticState>, Option<&Shuttle>), With<Shuttle>>,
    occluders_query: Query<
        (
            Entity,
            &UniversalPosition,
            &crate::celestial::CelestialBody,
            Option<&crate::celestial::EarthSurfaceBody>,
        ),
        (With<crate::celestial::KeplerOrbit>, Without<Shuttle>),
    >,
    atmo_shells_query: Query<&Parent, With<crate::celestial::PlanetaryAtmosphere>>,
    visor: Res<crate::celestial::CanopyVisorState>,
    optics: Option<Res<crate::relativity::RelativisticOpticsConfig>>,
    mut light_query: Query<
        (&mut Transform, &mut DirectionalLight),
        (With<SunDirectionalLight>, Without<ShipSunDirectionalLight>, Without<CosmicSearchlightDirectionalLight>),
    >,
    mut ship_light_query: Query<
        (&mut Transform, &mut DirectionalLight),
        (With<ShipSunDirectionalLight>, Without<SunDirectionalLight>, Without<CosmicSearchlightDirectionalLight>),
    >,
    mut searchlight_query: Query<
        (&mut Transform, &mut DirectionalLight),
        (With<CosmicSearchlightDirectionalLight>, Without<SunDirectionalLight>, Without<ShipSunDirectionalLight>),
    >,
    ambient_light: Option<ResMut<AmbientLight>>,
) {
    let Ok(sol_upos) = sol_query.get_single() else {
        return;
    };
    let Ok((shuttle_upos, rel_state_opt, shuttle_opt)) = shuttle_query.get_single() else {
        return;
    };
    let shuttle_residual = shuttle_opt.map(|s| s.position_residual).unwrap_or(DVec3::ZERO);
    let Ok((mut light_tf, mut light)) = light_query.get_single_mut() else {
        return;
    };

    let shuttle_to_sol = sol_upos.0 - shuttle_upos.0;
    if shuttle_to_sol.length_squared() > 1.0 {
        let sun_dir_rest = shuttle_to_sol.normalize();

        let aberration_on = optics.as_ref().map(|o| o.aberration_enabled).unwrap_or(false);
        let doppler_on = optics.as_ref().map(|o| o.doppler_enabled).unwrap_or(false);

        // 1. Relativistic Aberration (Ship Hull Only — Layer 1) vs Rest-Frame Planetary Sunlight (Layer 0):
        // Whether a crater on Luna or a canyon on Mars is sunlit or in shadow is a Lorentz-invariant
        // physical event independent of the player's speed/braking. Therefore Layer 0 (planets, moons,
        // rings) MUST be lit along the true physical rest-frame solar vector (-sun_dir_rest), while
        // Layer 1 (player shuttle hull) receives relativistically aberrated sunlight (-apparent_to_sol)
        // matching Sol's apparent position in the moving ship's sky.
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

        // Layer 0 (Planets & Moons): strictly rest-frame solar ray direction so terminators never shift with ship speed!
        let world_sun_ray_dir = -sun_dir_rest.as_vec3();
        light_tf.translation = -world_sun_ray_dir * 150.0;
        *light_tf = light_tf.looking_to(world_sun_ray_dir, Vec3::Y);

        // Layer 1 (Player Ship Hull): aberrated solar ray direction matching Sol's apparent sky position
        let ship_sun_ray_dir = -apparent_to_sol.normalize().as_vec3();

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

        // 3. Planetary Solar Eclipse / Shadow Occlusion + Atmospheric Refraction ("Blood Moon" Reddening):
        // - Airless bodies (Luna, Mercury, etc.) cast a crisp dark shadow (`occlusion_factor -> 0`).
        // - Atmospheric worlds (Terra, Mars, Venus, Titan) refract grazing sunlight through their
        //   limb while Rayleigh scattering strips blue/green light, bathing ships inside the umbra
        //   in a dim copper-red sunset glow (the same physics that turns the Moon red during a lunar eclipse!).
        let mut occlusion_factor = 1.0f32;
        let mut atmospheric_eclipse_red = 0.0f32;
        let ray_origin = shuttle_upos.0;
        let ray_dir = sun_dir_rest; // Unit vector from shuttle towards Sol

        for (body_ent, body_upos, body, earth_opt) in occluders_query.iter() {
            let to_body = body_upos.0 - ray_origin;
            let proj = to_body.dot(ray_dir);

            // Only bodies between the shuttle and Sol can cast an eclipse shadow on the shuttle.
            // Measure perpendicular distance from the closer ray endpoint (shuttle or Sol) to avoid
            // `to_body.length_squared() - proj * proj` f64 cancellation at kly interstellar scales.
            if proj > 0.0 && proj < dist_to_sol {
                let anchor_rel = if proj > dist_to_sol * 0.5 {
                    body_upos.0 - sol_upos.0
                } else {
                    to_body
                };
                let perp_vec = anchor_rel - ray_dir * anchor_rel.dot(ray_dir);
                let perp_dist_sq = perp_vec.length_squared();
                let r = body.physical_radius;
                let penumbra = (r * 0.05).max(10_000.0);
                let outer_r = r + penumbra;

                if perp_dist_sq < outer_r * outer_r {
                    let perp_dist = perp_dist_sq.max(0.0).sqrt();
                    let shadow = if perp_dist <= r {
                        0.0f32
                    } else {
                        let t = ((perp_dist - r) / penumbra).clamp(0.0, 1.0) as f32;
                        t * t * (3.0 - 2.0 * t)
                    };
                    let has_atmosphere = earth_opt.is_some()
                        || atmo_shells_query.iter().any(|p| p.get() == body_ent);
                    if has_atmosphere && shadow < 1.0 {
                        // Exact physical Snell horizontal refraction cone:
                        // Earth's double horizontal refraction is 2 * 34 arcmin ≈ 1.13° (0.0198 rad).
                        // A solar ray grazing the planet's limb `(perp = r)` can only reach `(proj, perp_dist)`
                        // if the required inward bend angle `atan((r - perp_dist) / proj) < 1.13°`.
                        // - Close behind Earth (e.g. LEO / 2,871 km deep in night): θ_bend >> 1.13° -> 0.0 (pitch-black umbra!)
                        // - Right at orbital sunset (grazing within 1.13° of limb): warm copper-red sunset!
                        // - Beyond ~321,000 km (Luna's 384,400 km orbit): opposite refraction cones cross -> Blood Moon!
                        const MAX_REFRACT_RAD: f64 = 0.0198; // ~1.13 deg physical double horizontal refraction
                        let inward_offset = (r - perp_dist).max(0.0);
                        let bend_angle = (inward_offset / proj.max(1.0)).atan();
                        if bend_angle < MAX_REFRACT_RAD {
                            let u = (bend_angle / MAX_REFRACT_RAD).clamp(0.0, 1.0) as f32;
                            // Rays bending closer to 1.13° pass deeper through dense sea-level air (higher extinction)
                            let refract_trans = (1.0 - u) * (1.0 - u);
                            let umbra_depth = 1.0 - shadow;
                            let red_glow = 0.075 * umbra_depth * refract_trans;
                            atmospheric_eclipse_red = atmospheric_eclipse_red.max(red_glow);
                        }
                    }
                    occlusion_factor = occlusion_factor.min(shadow);
                    if occlusion_factor <= 0.0 && !has_atmosphere {
                        break;
                    }
                }
            }
        }

        let world_illuminance = 4_500.0 * visor_dim * proximity_factor;
        // Layer 0 (Solar System planets, moons, rings): strictly rest-frame white sunlight & rest-frame
        // illuminance — NEVER modulated by Sol's Doppler/beaming relative to the ship! Sunlight strikes
        // each planet in its own rest frame (5,778 K white), and each body's material (`celestial_optics_system`)
        // applies the exact per-body Doppler shift & beaming for reflected photons traveling from that
        // planet toward the ship (so approaching outer planets with Sol behind you brighten & blueshift
        // instead of being redshifted to darkness!).
        light.color = Color::WHITE;
        light.illuminance = world_illuminance;

        // Layer 1 (Player Ship): receives direct relativistic Doppler color, beaming, aberration,
        // planetary eclipse shadow, AND copper-red refracted sunset glow from Sol — OR, when near
        // a luminous Neutron Star (e.g. RX J1856.5-3754 at 401 ly, where 1 AU-equivalent daylight
        // occurs at d_eq ≈ 132,000 km), dynamically switches to the Neutron Star's intense sapphire-white light!
        if let Ok((mut ship_tf, mut ship_light)) = ship_light_query.get_single_mut() {
            let eff_factor = (occlusion_factor + atmospheric_eclipse_red).clamp(0.0, 1.0);
            let sol_ship_lux = world_illuminance * beaming * eff_factor;

            // Check luminous compact stars (Neutron Stars) for stronger local stellar illumination on the hull
            let mut best_ns: Option<(DVec3, f64, f32)> = None;
            for (ns_upos, compact) in compact_stars_query.iter() {
                if compact.kind != crate::gr::CompactObjectKind::NeutronStar {
                    continue;
                }
                let to_ns = crate::coords::relative_pos_compensated(
                    ns_upos.0,
                    shuttle_upos.0,
                    shuttle_residual,
                );
                let d_ns = to_ns.length().max(11_500.0);
                // Real RX J1856.5-3754 optical 1-AU-equivalent distance: d_eq ≈ 132,000 km (0.44 ls).
                // Keep PBR lux in Sol's physical exposure range (<= 5,800 lux) so metallic hull
                // reflections preserve the Neutron Star's true sapphire-blue color instead of clipping white!
                let ns_eq_au = d_ns / 132_000_000.0;
                let ns_prox = solar_proximity_illuminance_factor(ns_eq_au);
                let ns_lux = (4_500.0 * visor_dim * ns_prox).clamp(0.0, 5_800.0);
                if ns_lux > sol_ship_lux && ns_lux > 1.0 {
                    if best_ns.map_or(true, |(_, _, prev)| ns_lux > prev) {
                        best_ns = Some((to_ns / d_ns, d_ns, ns_lux));
                    }
                }
            }

            if let Some((ns_dir_rest, _d_ns, ns_base_lux)) = best_ns {
                let apparent_to_ns = if aberration_on {
                    if let Some(rel) = rel_state_opt {
                        if rel.rapidity.length_squared() > 1e-10 {
                            crate::relativity::aberrate_direction_from_rapidity(ns_dir_rest, rel.rapidity)
                        } else {
                            ns_dir_rest
                        }
                    } else {
                        ns_dir_rest
                    }
                } else {
                    ns_dir_rest
                };
                // True rest-frame sapphire-blue emission color of the 700,000 K Neutron Star crust
                // (`blackbody_star_doppler` returns a *relative* ratio = (1,1,1) at d=1, so multiplying
                // by `ns_rest_col` with NO `beta > 0.001` threshold guarantees 100% smooth continuity!)
                let ns_rest_col = LinearRgba::new(0.40, 0.70, 1.0, 1.0);
                let (ns_col, ns_beaming) = if doppler_on {
                    if let Some(rel) = rel_state_opt {
                        let d = if rel.rapidity.length_squared() > 1e-12 {
                            crate::relativity::relativistic_doppler_factor_from_rapidity(
                                ns_dir_rest,
                                rel.rapidity,
                            ) as f32
                        } else {
                            1.0_f32
                        };
                        let (shift_c, b) = crate::relativity::blackbody_star_doppler(28_000.0, d);
                        let tinted = LinearRgba::new(
                            ns_rest_col.red * shift_c.red,
                            ns_rest_col.green * shift_c.green,
                            ns_rest_col.blue * shift_c.blue,
                            1.0,
                        );
                        (tinted, b.clamp(0.0, 4.0))
                    } else {
                        (ns_rest_col, 1.0)
                    }
                } else {
                    (ns_rest_col, 1.0)
                };
                let ship_ns_ray_dir = -apparent_to_ns.normalize().as_vec3();
                ship_tf.translation = -ship_ns_ray_dir * 150.0;
                *ship_tf = ship_tf.looking_to(ship_ns_ray_dir, Vec3::Y);
                ship_light.color = Color::LinearRgba(ns_col);
                ship_light.illuminance = (ns_base_lux * ns_beaming).clamp(0.0, 6_500.0);
            } else {
                ship_tf.translation = -ship_sun_ray_dir * 150.0;
                *ship_tf = ship_tf.looking_to(ship_sun_ray_dir, Vec3::Y);
                let eclipse_col = if atmospheric_eclipse_red > 1e-4 && eff_factor > 1e-5 {
                    let red_weight = (atmospheric_eclipse_red / eff_factor).clamp(0.0, 1.0);
                    // Deep copper-red Rayleigh-filtered refracted sunset (Blood Moon spectrum)
                    let copper_r = light_col.red * 1.0;
                    let copper_g = light_col.green * 0.22;
                    let copper_b = light_col.blue * 0.05;
                    LinearRgba::new(
                        light_col.red * (1.0 - red_weight) + copper_r * red_weight,
                        light_col.green * (1.0 - red_weight) + copper_g * red_weight,
                        light_col.blue * (1.0 - red_weight) + copper_b * red_weight,
                        1.0,
                    )
                } else {
                    light_col
                };
                ship_light.color = Color::LinearRgba(eclipse_col);
                ship_light.illuminance = sol_ship_lux;
            }
        }

        // 4. Relativistic Cosmic Searchlight Directional Light & Ambient Illumination:
        // In the resting celestial frame, background starlight is subtle, isotropic, and neutral-white.
        // As beta exceeds ~0.40 and approaches 1.0, relativistic aberration compresses stars into a forward cone
        // and Doppler effect blueshifts their radiation.
        // Below beta = 0.50 (cone > 105°), starlight remains subtle and diffuse.
        // At beta = 0.80 (cone ~ 73°), starlight provides gentle, moody contouring (~200 lux) without specular blowout.
        // Only as beta approaches 0.96+ (cone < 30°) and 0.99+ (cone < 15°) does it intensify into a powerful beam.
        let searchlight_lux = if doppler_on && rel_state_opt.map_or(false, |r| r.beta > 0.40) {
            let rel = rel_state_opt.unwrap();
            let beta = rel.beta as f32;
            let flight_dir = if rel.velocity.length_squared() > 1e-6 {
                rel.velocity.normalize().as_vec3()
            } else {
                -Vec3::Z
            };

            // Incoming starlight arrives from the forward flight direction towards the craft
            let searchlight_ray_dir = -flight_dir;

            // Normalized relativistic compression factor u in [0.0, 1.0] from beta = 0.40 to 1.0
            let u = ((beta - 0.40) / 0.60).clamp(0.0, 1.0);
            // Power curve (u^8.0) ensures soft starlight (~230 lux) at beta = 0.80 and exponential surge toward c
            let beam_factor = u.powf(8.0);
            let lux = (beam_factor * 6_000.0 * visor_dim).clamp(0.0, 6_000.0);

            if let Ok((mut s_tf, mut s_light)) = searchlight_query.get_single_mut() {
                s_tf.translation = -searchlight_ray_dir * 150.0;
                *s_tf = s_tf.looking_to(searchlight_ray_dir, Vec3::Y);
                s_light.illuminance = lux;

                // Color transition matching the Doppler shift of the Milky Way star catalog:
                // At low beta: Average resting starlight (creamy diamond white, ~6,000 K)
                // At beta ~ 0.80: Pale diamond with subtle cyan tinge
                // At beta ~ 0.95: Electric cyan-blue
                // At beta ~ 1.00: Deep electric sapphire blue
                let r = (1.00 * (1.0 - u) + 0.18 * u).max(0.05);
                let g = (0.94 * (1.0 - u) + 0.48 * u).max(0.10);
                let b = 0.88 * (1.0 - u) + 1.85 * u;
                s_light.color = Color::LinearRgba(LinearRgba::new(r, g, b, 1.0));
            }

            lux
        } else {
            if let Ok((_, mut s_light)) = searchlight_query.get_single_mut() {
                s_light.illuminance = 0.0;
            }
            0.0
        };

        if let Some(mut ambient) = ambient_light {
            let base_ambient = LinearRgba::new(0.35, 0.45, 0.65, 1.0);
            let rest_ambient = 4.0;
            if doppler_on && rel_state_opt.map_or(false, |r| r.beta > 0.40) {
                let beta = rel_state_opt.unwrap().beta as f32;
                let u = ((beta - 0.40) / 0.60).clamp(0.0, 1.0);
                let color_t = u.powf(2.0);
                let ambient_blue = LinearRgba::new(
                    base_ambient.red * (1.0 - 0.45 * color_t),
                    base_ambient.green * (1.0 - 0.15 * color_t) + 0.10 * color_t,
                    base_ambient.blue * (1.0 + 0.6 * color_t),
                    1.0,
                );
                ambient.color = Color::LinearRgba(ambient_blue);
                // Ambient brightness scales gently with forward searchlight
                ambient.brightness = ((rest_ambient + searchlight_lux * 0.015) * visor_dim).clamp(1.0, 120.0);
            } else {
                ambient.color = Color::LinearRgba(base_ambient);
                ambient.brightness = rest_ambient * visor_dim;
            }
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
    ship_root_query: Query<Entity, With<ShipSceneRoot>>,
    children_query: Query<&Children>,
    unconfigured_meshes: Query<(Entity, &MeshMaterial3d<StandardMaterial>), Without<ShipMaterialConfigured>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for root in ship_root_query.iter() {
        let mut stack = vec![root];
        while let Some(entity) = stack.pop() {
            if let Ok(children) = children_query.get(entity) {
                for &child in children.iter() {
                    stack.push(child);
                }
            }

            if let Ok((mesh_entity, mat_handle)) = unconfigured_meshes.get(entity) {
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
                }
                commands
                    .entity(mesh_entity)
                    .insert((ShipMaterialConfigured, RenderLayers::layer(1)));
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
        let ship_light_ent = app.world_mut().spawn((
            ShipSunDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, sun_light_tracking_system);
        app.update();

        let light_tf = app.world().get::<Transform>(light_ent).unwrap();
        let light = app.world().get::<DirectionalLight>(light_ent).unwrap();
        let ship_light_tf = app.world().get::<Transform>(ship_light_ent).unwrap();

        // Layer 0 (planets & moons): terminator MUST remain strictly rest-frame (+X, zero Z aberration)
        // so lunar/Martian shadows never shift when the ship accelerates or brakes!
        let world_forward = light_tf.forward();
        assert!(
            world_forward.x > 0.999 && world_forward.z.abs() < 1e-4,
            "Layer 0 planetary sunlight must stay strictly observer-independent rest-frame (+X), got {:?}",
            world_forward
        );

        // Layer 1 (player ship hull): receives relativistically aberrated sunlight matching Sol's apparent sky position!
        let ship_forward = ship_light_tf.forward();
        assert!(
            ship_forward.z > 0.5,
            "Layer 1 ship hull sunlight ray must shine towards +Z due to aberration at 0.8c, got {}",
            ship_forward.z
        );
        assert!(light.illuminance > 0.0, "Light illuminance must be positive");
        assert_eq!(
            light.color,
            Color::WHITE,
            "Layer 0 planetary sunlight must stay rest-frame white so per-body reflected Doppler is never double-shifted or redshifted by Sol!"
        );

        // Now fly directly AWAY from Sol (+X at 0.9c, e.g. approaching an outer planet like Mars/Jupiter):
        // Layer 0 (planets) MUST stay bright rest-frame white (full rest-frame illuminance) while
        // Layer 1 (ship hull) dims & redshifts due to Sol receding directly aft!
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

        let world_light_away = app.world().get::<DirectionalLight>(light_ent).unwrap();
        let ship_light_away = app.world().get::<DirectionalLight>(ship_light_ent).unwrap();
        assert_eq!(world_light_away.color, Color::WHITE);
        assert!(
            world_light_away.illuminance > 4_000.0,
            "Layer 0 planetary sunlight must NOT dim when flying away from Sol toward an outer planet! got {} lux",
            world_light_away.illuminance
        );
        assert!(
            ship_light_away.illuminance < world_light_away.illuminance * 0.05,
            "Layer 1 ship hull sunlight must dim strongly when Sol is receding directly aft at 0.9c (ship={} vs world={})",
            ship_light_away.illuminance,
            world_light_away.illuminance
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

        // Sol at origin (0, 0, 0)
        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            crate::celestial::CelestialBody { physical_radius: 696_340_000.0, mass_kg: 1.989e30 },
        ));

        // Earth between Sol and Shuttle at X = 10_000_000.0 with radius 6_371_000.0
        app.world_mut().spawn((
            UniversalPosition(DVec3::new(10_000_000.0, 0.0, 0.0)),
            crate::celestial::CelestialBody { physical_radius: 6_371_000.0, mass_kg: 5.972e24 },
            crate::celestial::KeplerOrbit::default(),
        ));

        // Shuttle at X = 20_000_000.0 (directly behind Earth in umbra)
        let shuttle_ent = app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(20_000_000.0, 0.0, 0.0)),
        )).id();

        let world_light_ent = app.world_mut().spawn((
            SunDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        )).id();

        let ship_light_ent = app.world_mut().spawn((
            ShipSunDirectionalLight,
            DirectionalLight::default(),
            Transform::default(),
        )).id();

        app.add_systems(Update, sun_light_tracking_system);
        app.update();

        // Shuttle is in full umbra: ship sunlight MUST be 0.0, while world sunlight stays lit so the Moon & planets stay visible!
        let ship_light = app.world().get::<DirectionalLight>(ship_light_ent).unwrap();
        let world_light = app.world().get::<DirectionalLight>(world_light_ent).unwrap();
        assert_eq!(ship_light.illuminance, 0.0, "Ship sunlight illuminance must be 0 in complete planetary umbra");
        assert!(world_light.illuminance > 0.0, "World sunlight must remain illuminated for distant moons/planets when ship is behind Earth");

        // Move shuttle well out of Earth's shadow (Y = 50_000_000.0)
        app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap().0 = DVec3::new(20_000_000.0, 50_000_000.0, 0.0);
        app.update();

        let ship_light = app.world().get::<DirectionalLight>(ship_light_ent).unwrap();
        assert!(ship_light.illuminance > 0.0, "Ship sunlight illuminance must be positive when line of sight to Sol is clear");
        let full_sun_lux = ship_light.illuminance;

        // Now mark the occluding planet as an atmospheric world (Terra):
        // 1. Close behind Earth's solid bulk (10,000 km behind center -> required bend = 32.5° >> 1.13°):
        //    ZERO light may pass through solid Earth!
        let occluder_ent = app
            .world_mut()
            .query_filtered::<Entity, With<crate::celestial::KeplerOrbit>>()
            .single(app.world());
        app.world_mut().entity_mut(occluder_ent).insert(crate::celestial::EarthSurfaceBody);
        app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap().0 = DVec3::new(20_000_000.0, 0.0, 0.0);
        app.update();

        let deep_umbra_light = app.world().get::<DirectionalLight>(ship_light_ent).unwrap();
        assert_eq!(
            deep_umbra_light.illuminance, 0.0,
            "Light must NOT pass through solid Earth when Sol is >1.13° behind limb (got {} lux)",
            deep_umbra_light.illuminance
        );

        // 2. Out at Lunar Eclipse distance (384,400 km behind Earth's center -> bend = 0.95° < 1.13°):
        //    Earth's refracted sunset cones cross and cast dim copper-red Blood-Moon light!
        app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap().0 =
            DVec3::new(10_000_000.0 + 384_400_000.0, 0.0, 0.0);
        app.update();

        let eclipse_light = app.world().get::<DirectionalLight>(ship_light_ent).unwrap();
        let eclipse_col = eclipse_light.color.to_linear();
        assert!(
            eclipse_light.illuminance > 0.0 && eclipse_light.illuminance < full_sun_lux * 0.15,
            "Atmospheric refraction at Lunar Eclipse distance must cast dim copper-red light (0 < {} < {})",
            eclipse_light.illuminance,
            full_sun_lux * 0.15
        );
        assert!(
            eclipse_col.red > eclipse_col.green * 3.0 && eclipse_col.red > eclipse_col.blue * 10.0,
            "Atmospheric eclipse light must be deep copper-red, got {:?}",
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

        // 3. Press B again -> Adaptive Orbital High Beam (always strictly brighter than Flood!)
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

        // Station Alpha (80 m) at 24,000 km straight ahead (sub-pixel speck in front of Terra!)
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

        // Even with [T] locked onto Station Alpha, beam MUST illuminate Terra in front of us!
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

        // Turn ship 180 deg to look at Luna (25,000 km away, smaller than Terra) -> less light!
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

        // Turn back toward Terra & place Station Alpha 10 km ahead -> resolved station adapts down cleanly!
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
}
