//! Step 3.5: Optional 3D Constellation Lines & Famous Star Labels Overlay (`[U]` to cycle).
//!
//! Projects 10 iconic real constellations (Orion, Ursa Major, Cassiopeia, Scorpius, Crux, Cygnus,
//! Canis Major, Lyra, Taurus, Leo) and 28 famous real stars directly from their true 3D J2000
//! heliocentric positions (`RA, Dec, dist_ly`) with:
//! - True real-time 3D interstellar parallax (fly 50+ ly from Sol and watch constellations deform!)
//! - Exact Special Relativistic aberration (curved multi-segment geodesic arcs when `F4` is active)
//! - Natural Reversed-Z depth occlusion behind planets, moons, rings, Black Holes, and the ship hull
//! - Daytime atmospheric sky fading and **0.00 ms CPU/GPU overhead** while `Off` (default)

use bevy::math::DVec3;
use bevy::prelude::*;
use bevy::render::view::RenderLayers;

use crate::camera::SpaceCamera;
use crate::celestial::{CelestialBody, EarthSurfaceBody, PlanetaryAtmosphere};
use crate::coords::UniversalPosition;
use crate::ephemeris::icrs_j2000_to_bevy_position;
use crate::flight::Shuttle;
use crate::relativity::{aberrate_direction_from_rapidity, RelativisticOpticsConfig, RelativisticState};
use crate::stars::{
    compute_local_atmosphere_sky_params, eval_directional_atmo_star_visibility,
    LocalAtmosphereSkyParams,
};

/// Dedicated Bevy `GizmoConfigGroup` for crisp 1.5 px celestial constellation stick-figure lines
/// rendered strictly on Layer 0 (occluded behind planets, moons, black holes, and the Layer-1 ship hull).
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct ConstellationGizmoGroup;

/// Display mode for the 3D Constellation Lines & Famous Star Labels overlay (Hotkey: `[U]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Reflect)]
pub enum ConstellationOverlayMode {
    #[default]
    Off,
    /// Full astronomical chart: 3D constellation stick-figure lines, constellation names & famous star labels
    LinesAndLabels,
    /// Minimalist 3D stick-figure lines + constellation names only (no individual star labels)
    LinesOnly,
}

impl ConstellationOverlayMode {
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::LinesAndLabels,
            Self::LinesAndLabels => Self::LinesOnly,
            Self::LinesOnly => Self::Off,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Off => Self::LinesOnly,
            Self::LinesAndLabels => Self::Off,
            Self::LinesOnly => Self::LinesAndLabels,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF (Press U)",
            Self::LinesAndLabels => "3D LINES + STAR LABELS (U)",
            Self::LinesOnly => "3D LINES ONLY (U)",
        }
    }

    #[inline]
    pub fn show_lines(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub fn show_star_labels(self) -> bool {
        matches!(self, Self::LinesAndLabels)
    }
}

/// Global toggle resource for the 3D Constellation Lines & Famous Star Labels overlay.
#[derive(Resource, Debug, Clone, Default)]
pub struct ConstellationOverlayState {
    pub mode: ConstellationOverlayMode,
}

/// Static definition of a real J2000 catalog star used as a constellation vertex and/or labeled landmark.
#[derive(Clone, Copy, Debug)]
pub struct NamedStarDef {
    pub name: &'static str,
    pub ra_deg: f64,
    pub dec_deg: f64,
    pub dist_ly: f64,
    /// True if this star should display an individual HUD label (with live 3D distance!) in `LinesAndLabels` mode
    pub show_label: bool,
}

impl NamedStarDef {
    /// Returns this star's exact 3D J2000 Heliocentric Ecliptic position in light-years,
    /// matching `tools/build_star_catalog.py` & `assets/data/real_stars.bin` bit-for-bit.
    #[inline]
    pub fn pos_ly(self) -> DVec3 {
        icrs_j2000_to_bevy_position(self.ra_deg, self.dec_deg, self.dist_ly)
    }
}

/// Static definition of one real constellation's 3D stick-figure topology.
#[derive(Clone, Copy, Debug)]
pub struct ConstellationDef {
    pub name: &'static str,
    /// Pairs of indices into `NAMED_STARS` forming the authentic IAU stick figure
    pub segments: &'static [(usize, usize)],
}

// Indices into `NAMED_STARS` (verified against `assets/data/real_stars.bin` by unit test!)
// 0..8: Orion
const BETELGEUSE: usize = 0;
const BELLATRIX: usize = 1;
const MINTAKA: usize = 2;
const ALNILAM: usize = 3;
const ALNITAK: usize = 4;
const SAIPH: usize = 5;
const RIGEL: usize = 6;
const MEISSA: usize = 7;

// 8..15: Ursa Major (Big Dipper)
const DUBHE: usize = 8;
const MERAK: usize = 9;
const PHECDA: usize = 10;
const MEGREZ: usize = 11;
const ALIOTH: usize = 12;
const MIZAR: usize = 13;
const ALKAID: usize = 14;

// 15..20: Cassiopeia
const CAPH: usize = 15;
const SCHEDAR: usize = 16;
const GAMMA_CAS: usize = 17;
const RUCHBAH: usize = 18;
const SEGIN: usize = 19;

// 20..28: Scorpius
const ANTARES: usize = 20;
const GRAFFIAS: usize = 21;
const DSCHUBBA: usize = 22;
const FANG: usize = 23;
const LARAWAG: usize = 24;
const SARGAS: usize = 25;
const SHAULA: usize = 26;
const TAU_SCO: usize = 27;

// 28..32: Crux (Southern Cross)
const ACRUX: usize = 28;
const MIMOSA: usize = 29;
const GACRUX: usize = 30;
const IMAI: usize = 31;

// 32..37: Cygnus (Northern Cross)
const DENEB: usize = 32;
const SADR: usize = 33;
const GIENAH_CYG: usize = 34;
const FAWARIS: usize = 35;
const ALBIREO: usize = 36;

// 37..43: Canis Major
const SIRIUS: usize = 37;
const MIRZAM: usize = 38;
const MULIPHEIN: usize = 39;
const WEZEN: usize = 40;
const ADHARA: usize = 41;
const ALUDRA: usize = 42;

// 43..48: Lyra
const VEGA: usize = 43;
const SHELIAK: usize = 44;
const SULAFAT: usize = 45;
const ZETA_LYR: usize = 46;
const DELTA2_LYR: usize = 47;

// 48..54: Taurus
const ALDEBARAN: usize = 48;
const ELNATH: usize = 49;
const ZETA_TAU: usize = 50;
const AIN: usize = 51;
const HYADUM_I: usize = 52;
const THETA2_TAU: usize = 53;

// 54..61: Leo
const REGULUS: usize = 54;
const DENEBOLA: usize = 55;
const ALGIEBA: usize = 56;
const ZOSMA: usize = 57;
const CHERTAN: usize = 58;
const ADHAFERA: usize = 59;
const ETA_LEO: usize = 60;

// 61..73: Standalone Famous Landmark Stars (brightest sky beacons & nearest neighbors)
// Alpha Centauri, Procyon, Altair, Arcturus, Capella, Spica, Canopus, Polaris,
// Pollux, Castor, Fomalhaut, Achernar, Hadar

/// Real J2000 ICRS star table (Hipparcos/HYG coordinates & true parallax distances in light-years).
pub const NAMED_STARS: &[NamedStarDef] = &[
    // --- ORION (0..7) ---
    NamedStarDef { name: "Betelgeuse", ra_deg: 88.7929, dec_deg: 7.4071, dist_ly: 497.9, show_label: true },
    NamedStarDef { name: "Bellatrix", ra_deg: 81.2828, dec_deg: 6.3497, dist_ly: 252.2, show_label: false },
    NamedStarDef { name: "Mintaka", ra_deg: 83.0017, dec_deg: -0.2991, dist_ly: 691.5, show_label: false },
    NamedStarDef { name: "Alnilam", ra_deg: 84.0534, dec_deg: -1.2019, dist_ly: 1977.0, show_label: true },
    NamedStarDef { name: "Alnitak", ra_deg: 85.1897, dec_deg: -1.9426, dist_ly: 736.2, show_label: false },
    NamedStarDef { name: "Saiph", ra_deg: 86.9391, dec_deg: -9.6696, dist_ly: 647.4, show_label: false },
    NamedStarDef { name: "Rigel", ra_deg: 78.6345, dec_deg: -8.2016, dist_ly: 862.9, show_label: true },
    NamedStarDef { name: "Meissa", ra_deg: 83.7845, dec_deg: 9.9342, dist_ly: 1056.0, show_label: false },

    // --- URSA MAJOR / BIG DIPPER (8..14) ---
    NamedStarDef { name: "Dubhe", ra_deg: 165.9320, dec_deg: 61.7510, dist_ly: 123.0, show_label: true },
    NamedStarDef { name: "Merak", ra_deg: 165.4603, dec_deg: 56.3824, dist_ly: 79.7, show_label: false },
    NamedStarDef { name: "Phecda", ra_deg: 178.4577, dec_deg: 53.6948, dist_ly: 83.2, show_label: false },
    NamedStarDef { name: "Megrez", ra_deg: 183.8565, dec_deg: 57.0326, dist_ly: 80.5, show_label: false },
    NamedStarDef { name: "Alioth", ra_deg: 193.5073, dec_deg: 55.9598, dist_ly: 82.6, show_label: false },
    NamedStarDef { name: "Mizar", ra_deg: 200.9814, dec_deg: 54.9254, dist_ly: 85.8, show_label: true },
    NamedStarDef { name: "Alkaid", ra_deg: 206.8852, dec_deg: 49.3133, dist_ly: 103.9, show_label: false },

    // --- CASSIOPEIA (15..19) ---
    NamedStarDef { name: "Caph", ra_deg: 2.2945, dec_deg: 59.1498, dist_ly: 54.7, show_label: false },
    NamedStarDef { name: "Schedar", ra_deg: 10.1268, dec_deg: 56.5373, dist_ly: 228.3, show_label: true },
    NamedStarDef { name: "Gamma Cas", ra_deg: 14.1772, dec_deg: 60.7167, dist_ly: 549.1, show_label: false },
    NamedStarDef { name: "Ruchbah", ra_deg: 21.4540, dec_deg: 60.2353, dist_ly: 99.4, show_label: false },
    NamedStarDef { name: "Segin", ra_deg: 28.5989, dec_deg: 63.6701, dist_ly: 412.2, show_label: false },

    // --- SCORPIUS (20..27) ---
    NamedStarDef { name: "Antares", ra_deg: 247.3519, dec_deg: -26.4320, dist_ly: 553.8, show_label: true },
    NamedStarDef { name: "Graffias", ra_deg: 241.3593, dec_deg: -19.8055, dist_ly: 404.0, show_label: false },
    NamedStarDef { name: "Dschubba", ra_deg: 240.0834, dec_deg: -22.6217, dist_ly: 491.3, show_label: false },
    NamedStarDef { name: "Fang", ra_deg: 239.7130, dec_deg: -26.1141, dist_ly: 585.8, show_label: false },
    NamedStarDef { name: "Larawag", ra_deg: 252.5409, dec_deg: -34.2932, dist_ly: 63.7, show_label: false },
    NamedStarDef { name: "Sargas", ra_deg: 264.3297, dec_deg: -42.9978, dist_ly: 300.5, show_label: false },
    NamedStarDef { name: "Shaula", ra_deg: 263.4022, dec_deg: -37.1038, dist_ly: 571.0, show_label: true },
    NamedStarDef { name: "Tau Sco", ra_deg: 248.9706, dec_deg: -28.2160, dist_ly: 474.3, show_label: false },

    // --- CRUX / SOUTHERN CROSS (28..31) ---
    NamedStarDef { name: "Acrux", ra_deg: 186.6496, dec_deg: -63.0991, dist_ly: 321.9, show_label: true },
    NamedStarDef { name: "Mimosa", ra_deg: 191.9303, dec_deg: -59.6888, dist_ly: 278.5, show_label: true },
    NamedStarDef { name: "Gacrux", ra_deg: 187.7915, dec_deg: -57.1132, dist_ly: 88.6, show_label: false },
    NamedStarDef { name: "Imai", ra_deg: 183.7863, dec_deg: -58.7489, dist_ly: 345.0, show_label: false },

    // --- CYGNUS / NORTHERN CROSS (32..36) ---
    NamedStarDef { name: "Deneb", ra_deg: 310.3580, dec_deg: 45.2803, dist_ly: 1411.9, show_label: true },
    NamedStarDef { name: "Sadr", ra_deg: 305.5571, dec_deg: 40.2567, dist_ly: 1832.0, show_label: false },
    NamedStarDef { name: "Gienah Cyg", ra_deg: 311.5528, dec_deg: 33.9703, dist_ly: 72.7, show_label: false },
    NamedStarDef { name: "Fawaris", ra_deg: 296.2437, dec_deg: 45.1308, dist_ly: 165.0, show_label: false },
    NamedStarDef { name: "Albireo", ra_deg: 292.6803, dec_deg: 27.9597, dist_ly: 433.8, show_label: false },

    // --- CANIS MAJOR (37..42) ---
    NamedStarDef { name: "Sirius", ra_deg: 101.2872, dec_deg: -16.7161, dist_ly: 8.60, show_label: true },
    NamedStarDef { name: "Mirzam", ra_deg: 95.6749, dec_deg: -17.9559, dist_ly: 492.7, show_label: false },
    NamedStarDef { name: "Muliphein", ra_deg: 105.9396, dec_deg: -15.6333, dist_ly: 443.9, show_label: false },
    NamedStarDef { name: "Wezen", ra_deg: 107.0979, dec_deg: -26.3932, dist_ly: 1607.0, show_label: false },
    NamedStarDef { name: "Adhara", ra_deg: 104.6565, dec_deg: -28.9721, dist_ly: 405.4, show_label: false },
    NamedStarDef { name: "Aludra", ra_deg: 111.0238, dec_deg: -29.3031, dist_ly: 1990.0, show_label: false },

    // --- LYRA (43..47) ---
    NamedStarDef { name: "Vega", ra_deg: 279.2347, dec_deg: 38.7837, dist_ly: 25.04, show_label: true },
    NamedStarDef { name: "Sheliak", ra_deg: 282.5200, dec_deg: 33.3627, dist_ly: 960.0, show_label: false },
    NamedStarDef { name: "Sulafat", ra_deg: 284.7359, dec_deg: 32.6896, dist_ly: 619.7, show_label: false },
    NamedStarDef { name: "Zeta Lyr", ra_deg: 281.1932, dec_deg: 37.6051, dist_ly: 151.7, show_label: false },
    NamedStarDef { name: "Delta2 Lyr", ra_deg: 283.6262, dec_deg: 36.8986, dist_ly: 740.0, show_label: false },

    // --- TAURUS (48..53) ---
    NamedStarDef { name: "Aldebaran", ra_deg: 68.9802, dec_deg: 16.5093, dist_ly: 66.6, show_label: true },
    NamedStarDef { name: "Elnath", ra_deg: 81.5730, dec_deg: 28.6075, dist_ly: 133.9, show_label: false },
    NamedStarDef { name: "Zeta Tau", ra_deg: 84.4112, dec_deg: 21.1425, dist_ly: 444.0, show_label: false },
    NamedStarDef { name: "Ain", ra_deg: 67.1542, dec_deg: 19.1804, dist_ly: 146.7, show_label: false },
    NamedStarDef { name: "Hyadum I", ra_deg: 64.9483, dec_deg: 15.6276, dist_ly: 154.0, show_label: false },
    NamedStarDef { name: "Theta2 Tau", ra_deg: 67.1656, dec_deg: 15.8709, dist_ly: 150.5, show_label: false },

    // --- LEO (54..60) ---
    NamedStarDef { name: "Regulus", ra_deg: 152.0930, dec_deg: 11.9672, dist_ly: 79.3, show_label: true },
    NamedStarDef { name: "Denebola", ra_deg: 177.2649, dec_deg: 14.5721, dist_ly: 35.9, show_label: true },
    NamedStarDef { name: "Algieba", ra_deg: 154.9931, dec_deg: 19.8415, dist_ly: 130.1, show_label: false },
    NamedStarDef { name: "Zosma", ra_deg: 168.5271, dec_deg: 20.5237, dist_ly: 58.4, show_label: false },
    NamedStarDef { name: "Chertan", ra_deg: 168.5600, dec_deg: 15.4296, dist_ly: 165.1, show_label: false },
    NamedStarDef { name: "Adhafera", ra_deg: 154.1726, dec_deg: 23.4173, dist_ly: 274.0, show_label: false },
    NamedStarDef { name: "Eta Leo", ra_deg: 151.8331, dec_deg: 16.7627, dist_ly: 1270.0, show_label: false },

    // --- STANDALONE ICONIC LANDMARK STARS (61..73) ---
    NamedStarDef { name: "Alpha Centauri", ra_deg: 219.9021, dec_deg: -60.8340, dist_ly: 4.37, show_label: true },
    NamedStarDef { name: "Procyon", ra_deg: 114.8255, dec_deg: 5.2250, dist_ly: 11.46, show_label: true },
    NamedStarDef { name: "Altair", ra_deg: 297.6958, dec_deg: 8.8683, dist_ly: 16.73, show_label: true },
    NamedStarDef { name: "Fomalhaut", ra_deg: 344.4127, dec_deg: -29.6222, dist_ly: 25.13, show_label: true },
    NamedStarDef { name: "Pollux", ra_deg: 116.3290, dec_deg: 28.0262, dist_ly: 33.78, show_label: true },
    NamedStarDef { name: "Arcturus", ra_deg: 213.9153, dec_deg: 19.1824, dist_ly: 36.71, show_label: true },
    NamedStarDef { name: "Capella", ra_deg: 79.1723, dec_deg: 45.9980, dist_ly: 42.80, show_label: true },
    NamedStarDef { name: "Castor", ra_deg: 113.6494, dec_deg: 31.8883, dist_ly: 50.90, show_label: true },
    NamedStarDef { name: "Achernar", ra_deg: 24.4285, dec_deg: -57.2368, dist_ly: 139.4, show_label: true },
    NamedStarDef { name: "Spica", ra_deg: 201.2983, dec_deg: -11.1613, dist_ly: 249.7, show_label: true },
    NamedStarDef { name: "Canopus", ra_deg: 95.9880, dec_deg: -52.6957, dist_ly: 309.2, show_label: true },
    NamedStarDef { name: "Hadar", ra_deg: 210.9559, dec_deg: -60.3730, dist_ly: 392.0, show_label: true },
    NamedStarDef { name: "Polaris", ra_deg: 37.9546, dec_deg: 89.2641, dist_ly: 432.6, show_label: true },
];

/// 10 iconic Northern & Southern real IAU constellations whose stick figures deform live in 3D parallax!
pub const CONSTELLATIONS: &[ConstellationDef] = &[
    ConstellationDef {
        name: "ORION",
        segments: &[
            (MEISSA, BETELGEUSE),
            (MEISSA, BELLATRIX),
            (BETELGEUSE, BELLATRIX),
            (BETELGEUSE, ALNITAK),
            (BELLATRIX, MINTAKA),
            (MINTAKA, ALNILAM),
            (ALNILAM, ALNITAK),
            (ALNITAK, SAIPH),
            (MINTAKA, RIGEL),
            (SAIPH, RIGEL),
        ],
    },
    ConstellationDef {
        name: "URSA MAJOR",
        segments: &[
            (DUBHE, MERAK),
            (MERAK, PHECDA),
            (PHECDA, MEGREZ),
            (MEGREZ, DUBHE),
            (MEGREZ, ALIOTH),
            (ALIOTH, MIZAR),
            (MIZAR, ALKAID),
        ],
    },
    ConstellationDef {
        name: "CASSIOPEIA",
        segments: &[
            (CAPH, SCHEDAR),
            (SCHEDAR, GAMMA_CAS),
            (GAMMA_CAS, RUCHBAH),
            (RUCHBAH, SEGIN),
        ],
    },
    ConstellationDef {
        name: "SCORPIUS",
        segments: &[
            (GRAFFIAS, DSCHUBBA),
            (DSCHUBBA, FANG),
            (DSCHUBBA, ANTARES),
            (ANTARES, TAU_SCO),
            (TAU_SCO, LARAWAG),
            (LARAWAG, SARGAS),
            (SARGAS, SHAULA),
        ],
    },
    ConstellationDef {
        name: "CRUX",
        segments: &[(GACRUX, ACRUX), (IMAI, MIMOSA)],
    },
    ConstellationDef {
        name: "CYGNUS",
        segments: &[
            (DENEB, SADR),
            (SADR, ALBIREO),
            (FAWARIS, SADR),
            (SADR, GIENAH_CYG),
        ],
    },
    ConstellationDef {
        name: "CANIS MAJOR",
        segments: &[
            (MIRZAM, SIRIUS),
            (SIRIUS, MULIPHEIN),
            (SIRIUS, WEZEN),
            (WEZEN, ADHARA),
            (WEZEN, ALUDRA),
        ],
    },
    ConstellationDef {
        name: "LYRA",
        segments: &[
            (VEGA, ZETA_LYR),
            (ZETA_LYR, DELTA2_LYR),
            (DELTA2_LYR, SULAFAT),
            (SULAFAT, SHELIAK),
            (SHELIAK, ZETA_LYR),
        ],
    },
    ConstellationDef {
        name: "TAURUS",
        segments: &[
            (ELNATH, AIN),
            (AIN, HYADUM_I),
            (HYADUM_I, THETA2_TAU),
            (THETA2_TAU, ALDEBARAN),
            (ALDEBARAN, ZETA_TAU),
        ],
    },
    ConstellationDef {
        name: "LEO",
        segments: &[
            (REGULUS, ETA_LEO),
            (ETA_LEO, ALGIEBA),
            (ALGIEBA, ADHAFERA),
            (ALGIEBA, ZOSMA),
            (ZOSMA, DENEBOLA),
            (DENEBOLA, CHERTAN),
            (CHERTAN, ZOSMA),
            (REGULUS, CHERTAN),
        ],
    },
];

/// UI marker for a projected 3D constellation name label.
#[derive(Component)]
pub struct ConstellationNameLabel {
    pub constellation_idx: usize,
}

/// UI marker for a projected 3D famous star label (showing live distance in ly).
#[derive(Component)]
pub struct FamousStarLabel {
    pub star_idx: usize,
}

/// Configures `ConstellationGizmoGroup` on Layer 0 with crisp 1.5 px sky-chart lines.
pub fn setup_constellation_overlay(
    mut commands: Commands,
    mut gizmo_store: ResMut<GizmoConfigStore>,
    asset_server: Res<AssetServer>,
) {
    let (cfg, _) = gizmo_store.config_mut::<ConstellationGizmoGroup>();
    cfg.line_width = 1.5;
    cfg.render_layers = RenderLayers::layer(0);
    cfg.depth_bias = 0.0;

    let font_mono: Handle<Font> = asset_server.load("fonts/DejaVuSansMono.ttf");

    // Pre-spawn lightweight pooled UI labels (hidden with Display::None while overlay is Off -> 0 cost!)
    for (idx, cdef) in CONSTELLATIONS.iter().enumerate() {
        commands.spawn((
            ConstellationNameLabel {
                constellation_idx: idx,
            },
            Text::new(cdef.name),
            TextFont {
                font: font_mono.clone(),
                font_size: 11.5,
                ..default()
            },
            TextColor(Color::srgba(0.45, 0.78, 1.0, 0.72)),
            Node {
                position_type: PositionType::Absolute,
                display: Display::None,
                ..default()
            },
            ZIndex(-5),
        ));
    }

    for (idx, sdef) in NAMED_STARS.iter().enumerate() {
        if !sdef.show_label {
            continue;
        }
        commands.spawn((
            FamousStarLabel { star_idx: idx },
            Text::new(sdef.name),
            TextFont {
                font: font_mono.clone(),
                font_size: 10.5,
                ..default()
            },
            TextColor(Color::srgba(0.78, 0.90, 1.0, 0.85)),
            Node {
                position_type: PositionType::Absolute,
                display: Display::None,
                ..default()
            },
            ZIndex(-4),
        ));
    }
}

/// Cycles 3D Constellation Lines & Famous Star Labels via `[U]` (`OFF -> LINES+LABELS -> LINES ONLY -> OFF`),
/// or reverses the cycle with `[Shift+U]` (matching `[T]` / `[Shift+T]` target cycling).
/// Intentionally works even while paused so players can inspect constellations and 3D parallax freely.
pub fn constellation_overlay_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut state: ResMut<ConstellationOverlayState>,
) {
    if keyboard.just_pressed(KeyCode::KeyU) {
        let shift_pressed =
            keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
        state.mode = if shift_pressed {
            state.mode.prev()
        } else {
            state.mode.next()
        };
        info!("[Constellations] Overlay mode -> {}", state.mode.label());
    }
}

/// Computes the apparent unit sky direction & live 3D distance (ly) from `ship_pos_ly` to a 3D star,
/// including exact Special Relativistic aberration when enabled.
#[inline]
pub fn project_3d_star_direction(
    star_pos_ly: DVec3,
    ship_pos_ly: DVec3,
    aberration_enabled: bool,
    rapidity: DVec3,
) -> (Vec3, f64) {
    let delta = star_pos_ly - ship_pos_ly;
    let dist_ly = delta.length().max(1e-5);
    let rest_dir = delta / dist_ly;
    let obs_dir = if aberration_enabled && rapidity.length_squared() > 2.5e-9 {
        aberrate_direction_from_rapidity(rest_dir, rapidity)
    } else {
        rest_dir
    };
    (obs_dir.as_vec3().normalize_or_zero(), dist_ly)
}

/// Formats a live 3D star distance concisely (`8.6 ly`, `0.42 ly`, `1,412 ly`, `26.7 kly`).
pub fn format_star_distance_ly(dist_ly: f64) -> String {
    if dist_ly >= 10_000.0 {
        format!("{:.1} kly", dist_ly / 1_000.0)
    } else if dist_ly >= 100.0 {
        format!("{:.0} ly", dist_ly)
    } else if dist_ly >= 10.0 {
        format!("{:.1} ly", dist_ly)
    } else {
        format!("{:.2} ly", dist_ly)
    }
}

/// Renders 3D parallax-accurate constellation lines (via Layer-0 `Gizmos` at `5e13 m` so every planet,
/// moon, black hole, and ship hull cleanly occludes them!) and updates projected famous star &
/// constellation labels in `PostUpdate`. Runs at **0.00 ms** whenever `mode == Off`.
#[allow(clippy::too_many_arguments)]
pub fn update_constellation_overlay_system(
    state: Res<ConstellationOverlayState>,
    optics: Res<RelativisticOpticsConfig>,
    shuttle_query: Query<(&UniversalPosition, &RelativisticState), With<Shuttle>>,
    camera_query: Query<(&Camera, &GlobalTransform), With<SpaceCamera>>,
    terra_query: Query<&UniversalPosition, With<EarthSurfaceBody>>,
    atmo_shells_query: Query<(&Parent, &PlanetaryAtmosphere)>,
    bodies_query: Query<(&UniversalPosition, &CelestialBody)>,
    mut gizmos: Gizmos<ConstellationGizmoGroup>,
    mut const_labels: Query<
        (&ConstellationNameLabel, &mut Node, &mut TextColor),
        Without<FamousStarLabel>,
    >,
    mut star_labels: Query<
        (&FamousStarLabel, &mut Node, &mut Text, &mut TextColor),
        Without<ConstellationNameLabel>,
    >,
) {
    if !state.mode.show_lines() {
        for (_, mut node, _) in const_labels.iter_mut() {
            if node.display != Display::None {
                node.display = Display::None;
            }
        }
        for (_, mut node, _, _) in star_labels.iter_mut() {
            if node.display != Display::None {
                node.display = Display::None;
            }
        }
        return;
    }

    let Ok((shuttle_upos, rel_state)) = shuttle_query.get_single() else {
        return;
    };
    let Ok((camera, cam_global)) = camera_query.get_single() else {
        return;
    };

    // Directional atmospheric twilight/daytime visibility so constellation lines & star labels vanish
    // inside bright sunset/daylight glare while remaining visible in the dark overhead & anti-solar sky!
    let mut local_atmo = LocalAtmosphereSkyParams::default();
    let terra_profile = crate::atmosphere::AtmosphereProfile::terra();
    for terra_upos in terra_query.iter() {
        let p = compute_local_atmosphere_sky_params(shuttle_upos.0, terra_upos.0, &terra_profile);
        if p.air_scale > local_atmo.air_scale {
            local_atmo = p;
        }
    }
    for (parent, atmo) in atmo_shells_query.iter() {
        if let Ok((planet_upos, _)) = bodies_query.get(parent.get()) {
            let p = compute_local_atmosphere_sky_params(shuttle_upos.0, planet_upos.0, &atmo.profile);
            if p.air_scale > local_atmo.air_scale {
                local_atmo = p;
            }
        }
    }
    let dir_sky_vis = |rest_dir: Vec3, star_brightness: f32| -> f32 {
        eval_directional_atmo_star_visibility(
            rest_dir,
            local_atmo.up,
            local_atmo.sun_dir,
            local_atmo.air_scale,
            star_brightness,
        )
    };

    // Collect large foreground occluders (planets/moons with angular radius > 0.008 rad) so UI text
    // labels cleanly disappear behind Terra, Luna, Jupiter, etc. instead of floating on top of planets!
    let mut fg_occluders: Vec<(Vec3, f32)> = Vec::new();
    for (b_upos, body) in bodies_query.iter() {
        let rel = b_upos.0 - shuttle_upos.0;
        let dist = rel.length();
        if dist > body.physical_radius && body.physical_radius / dist > 0.008 {
            let rest_dir = rel / dist;
            let obs_dir = if optics.aberration_enabled && rel_state.rapidity.length_squared() > 2.5e-9 {
                aberrate_direction_from_rapidity(rest_dir, rel_state.rapidity)
            } else {
                rest_dir
            };
            let sin_r = (body.physical_radius / dist).clamp(0.0, 0.999) as f32;
            let cos_lim = (1.0 - sin_r * sin_r).max(0.0).sqrt();
            fg_occluders.push((obs_dir.as_vec3().normalize_or_zero(), cos_lim));
        }
    }
    let is_occluded_by_planet = |dir: Vec3| -> bool {
        fg_occluders
            .iter()
            .any(|&(occ_dir, cos_lim)| dir.dot(occ_dir) > cos_lim)
    };

    let ship_pos_ly = shuttle_upos.0 / crate::gr::LIGHT_YEAR_METERS;
    let cam_pos = cam_global.translation();
    let cam_fwd = cam_global.forward().as_vec3();
    let aber_on = optics.aberration_enabled;
    let rapidity = rel_state.rapidity;

    // 5e13 m (334 AU): strictly inside camera far=1e16 and strictly behind every Solar System planet,
    // moon, ring, and the Layer-1 ship hull -> automatic Reversed-Z depth occlusion!
    const LINE_SPHERE_R: f32 = 5.0e13;

    // Precompute rest-frame unit directions, observed directions & live distances for all 74 named stars
    let mut rest_dirs = [DVec3::ZERO; 74];
    let mut obs_dirs = [Vec3::ZERO; 74];
    let mut dists_ly = [0.0_f64; 74];
    for (i, sdef) in NAMED_STARS.iter().enumerate() {
        let delta = sdef.pos_ly() - ship_pos_ly;
        let d = delta.length().max(1e-5);
        let rdir = delta / d;
        rest_dirs[i] = rdir;
        let (odir, _) = project_3d_star_direction(sdef.pos_ly(), ship_pos_ly, aber_on, rapidity);
        obs_dirs[i] = odir;
        dists_ly[i] = d;
    }

    // 1. Draw 3D Constellation Stick-Figure Lines (subdivided into great-circle arcs so long lines
    //    bend smoothly under relativistic aberration instead of cutting flat chords!)
    let subdivs: usize = if aber_on && rel_state.beta > 0.05 { 6 } else { 3 };
    for cdef in CONSTELLATIONS {
        for &(ia, ib) in cdef.segments {
            let da = rest_dirs[ia];
            let db = rest_dirs[ib];
            // Skip degenerate 180-degree opposite endpoints when flying directly between two stars
            if da.dot(db) < -0.98 {
                continue;
            }
            let mid_rest = (da + db).normalize_or_zero().as_vec3();
            let seg_vis = dir_sky_vis(mid_rest, 4.5);
            if seg_vis <= 0.02 {
                continue;
            }
            let line_color = Color::srgba(0.36, 0.72, 1.0, 0.38 * seg_vis);
            let mut prev_pt = cam_pos + obs_dirs[ia] * LINE_SPHERE_R;
            for s in 1..=subdivs {
                let t = (s as f64) / (subdivs as f64);
                let dir_t = if s == subdivs {
                    obs_dirs[ib]
                } else {
                    let interp_rest = (da * (1.0 - t) + db * t).normalize_or_zero();
                    if aber_on && rapidity.length_squared() > 2.5e-9 {
                        aberrate_direction_from_rapidity(interp_rest, rapidity)
                            .as_vec3()
                            .normalize_or_zero()
                    } else {
                        interp_rest.as_vec3().normalize_or_zero()
                    }
                };
                let next_pt = cam_pos + dir_t * LINE_SPHERE_R;
                // Draw only segments where at least one endpoint is in front of the camera
                if dir_t.dot(cam_fwd) > -0.25 || (prev_pt - cam_pos).normalize_or_zero().dot(cam_fwd) > -0.25 {
                    gizmos.line(prev_pt, next_pt, line_color);
                }
                prev_pt = next_pt;
            }
        }
    }

    // 2. Update Projected Constellation Name Labels (centered on each constellation's 3D observed centroid)
    let vp_size = camera.logical_viewport_size().unwrap_or(Vec2::new(1920.0, 1080.0));
    for (marker, mut node, mut color) in const_labels.iter_mut() {
        let cdef = &CONSTELLATIONS[marker.constellation_idx];
        let mut sum_dir = Vec3::ZERO;
        let mut sum_rest = Vec3::ZERO;
        let mut count = 0.0_f32;
        for &(ia, ib) in cdef.segments {
            sum_dir += obs_dirs[ia] + obs_dirs[ib];
            sum_rest += rest_dirs[ia].as_vec3() + rest_dirs[ib].as_vec3();
            count += 2.0;
        }
        let centroid_dir = if count > 0.0 && sum_dir.length_squared() > 1e-4 {
            sum_dir.normalize()
        } else {
            Vec3::ZERO
        };
        let c_vis = if count > 0.0 && sum_rest.length_squared() > 1e-4 {
            dir_sky_vis(sum_rest.normalize(), 5.0)
        } else {
            0.0
        };
        if c_vis <= 0.04 || centroid_dir.dot(cam_fwd) <= 0.05 || is_occluded_by_planet(centroid_dir) {
            if node.display != Display::None {
                node.display = Display::None;
            }
            continue;
        }
        let world_pt = cam_pos + centroid_dir * LINE_SPHERE_R;
        if let Ok(vp) = camera.world_to_viewport(cam_global, world_pt) {
            if vp.x >= 20.0 && vp.x <= vp_size.x - 90.0 && vp.y >= 20.0 && vp.y <= vp_size.y - 40.0 {
                node.display = Display::Flex;
                node.left = Val::Px((vp.x - 28.0).max(0.0));
                node.top = Val::Px((vp.y - 8.0).max(0.0));
                color.0 = Color::srgba(0.42, 0.78, 1.0, 0.68 * c_vis);
            } else if node.display != Display::None {
                node.display = Display::None;
            }
        } else if node.display != Display::None {
            node.display = Display::None;
        }
    }

    // 3. Update Projected Famous Star Labels (with live 3D parallax distance!)
    let show_stars = state.mode.show_star_labels();
    for (marker, mut node, mut text, mut color) in star_labels.iter_mut() {
        if !show_stars {
            if node.display != Display::None {
                node.display = Display::None;
            }
            continue;
        }
        let idx = marker.star_idx;
        let s_vis = dir_sky_vis(rest_dirs[idx].as_vec3(), 12.0);
        let dir = obs_dirs[idx];
        if s_vis <= 0.04 || dir.dot(cam_fwd) <= 0.05 || is_occluded_by_planet(dir) {
            if node.display != Display::None {
                node.display = Display::None;
            }
            continue;
        }
        let world_pt = cam_pos + dir * LINE_SPHERE_R;
        if let Ok(vp) = camera.world_to_viewport(cam_global, world_pt) {
            if vp.x >= 16.0 && vp.x <= vp_size.x - 110.0 && vp.y >= 16.0 && vp.y <= vp_size.y - 36.0 {
                node.display = Display::Flex;
                node.left = Val::Px(vp.x + 8.0);
                node.top = Val::Px((vp.y - 7.0).max(0.0));
                color.0 = Color::srgba(0.82, 0.92, 1.0, 0.85 * s_vis);
                let label_str = format!(
                    "{} ({})",
                    NAMED_STARS[idx].name,
                    format_star_distance_ly(dists_ly[idx])
                );
                if text.0 != label_str {
                    text.0 = label_str;
                }
            } else if node.display != Display::None {
                node.display = Display::None;
            }
        } else if node.display != Display::None {
            node.display = Display::None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constellation_indices_and_real_catalog_alignment() {
        // 1. Every constellation segment endpoint must be a valid index into NAMED_STARS
        for cdef in CONSTELLATIONS {
            assert!(!cdef.segments.is_empty(), "Constellation {} has no segments", cdef.name);
            for &(a, b) in cdef.segments {
                assert!(a < NAMED_STARS.len(), "Out-of-bounds index {} in {}", a, cdef.name);
                assert!(b < NAMED_STARS.len(), "Out-of-bounds index {} in {}", b, cdef.name);
                assert_ne!(a, b, "Self-loop segment in {}", cdef.name);
            }
        }

        // 2. Every named star must align to < 0.35 deg with an actual Hipparcos star in real_stars.bin!
        let real_stars = crate::stars::load_real_star_catalog();
        assert!(real_stars.len() > 5000);

        for sdef in NAMED_STARS {
            let expected_dir = sdef.pos_ly().normalize().as_vec3();
            let mut best_dot = -1.0_f32;
            for rstar in &real_stars {
                let d = rstar.pos_ly.normalize_or_zero().dot(expected_dir);
                if d > best_dot {
                    best_dot = d;
                }
            }
            let err_deg = best_dot.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                err_deg < 0.35,
                "Star '{}' (RA={}, Dec={}) failed to match assets/data/real_stars.bin within 0.35 deg (nearest={:.3} deg)",
                sdef.name,
                sdef.ra_deg,
                sdef.dec_deg,
                err_deg
            );
        }
    }

    #[test]
    fn test_3d_constellation_parallax_deforms_with_interstellar_travel() {
        let sirius = NAMED_STARS[SIRIUS].pos_ly();
        let betelgeuse = NAMED_STARS[BETELGEUSE].pos_ly();

        // At Sol: Sirius (8.6 ly) and Betelgeuse (498 ly) have their familiar Earth separation
        let (dir_s_earth, d_s_earth) = project_3d_star_direction(sirius, DVec3::ZERO, false, DVec3::ZERO);
        let (dir_b_earth, _) = project_3d_star_direction(betelgeuse, DVec3::ZERO, false, DVec3::ZERO);
        assert!((d_s_earth - 8.60).abs() < 0.05);

        // Fly 15 light-years perpendicular to Sirius -> nearby Sirius swings massively while distant Betelgeuse barely moves!
        let far_ship = DVec3::new(15.0, 0.0, 0.0);
        let (dir_s_far, _) = project_3d_star_direction(sirius, far_ship, false, DVec3::ZERO);
        let (dir_b_far, _) = project_3d_star_direction(betelgeuse, far_ship, false, DVec3::ZERO);

        let sirius_shift_deg = dir_s_earth.dot(dir_s_far).clamp(-1.0, 1.0).acos().to_degrees();
        let betel_shift_deg = dir_b_earth.dot(dir_b_far).clamp(-1.0, 1.0).acos().to_degrees();

        assert!(
            sirius_shift_deg > 40.0,
            "Sirius (8.6 ly) should shift dramatically (> 40 deg) after 15 ly travel, got {:.1} deg",
            sirius_shift_deg
        );
        assert!(
            betel_shift_deg < 3.0,
            "Distant Betelgeuse (498 ly) should shift < 3 deg after 15 ly travel, got {:.1} deg",
            betel_shift_deg
        );
    }

    #[test]
    fn test_constellation_mode_cycle() {
        let m0 = ConstellationOverlayMode::Off;
        assert!(!m0.show_lines());
        assert!(!m0.show_star_labels());
        let m1 = m0.next();
        assert_eq!(m1, ConstellationOverlayMode::LinesAndLabels);
        assert!(m1.show_lines() && m1.show_star_labels());
        let m2 = m1.next();
        assert_eq!(m2, ConstellationOverlayMode::LinesOnly);
        assert!(m2.show_lines() && !m2.show_star_labels());
        assert_eq!(m2.next(), ConstellationOverlayMode::Off);
        // Reverse cycle (`Shift+U`)
        assert_eq!(ConstellationOverlayMode::Off.prev(), ConstellationOverlayMode::LinesOnly);
        assert_eq!(ConstellationOverlayMode::LinesOnly.prev(), ConstellationOverlayMode::LinesAndLabels);
        assert_eq!(ConstellationOverlayMode::LinesAndLabels.prev(), ConstellationOverlayMode::Off);
    }
}
