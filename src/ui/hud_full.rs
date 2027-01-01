use bevy::math::DVec3;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use crate::camera::{CameraViewMode, SpaceCamera};
use crate::coords::UniversalPosition;
use crate::flight::{FpsTracker, Shuttle, SimulationPause};
use crate::relativity::{RelativisticConfig, RelativisticState, REAL_C};

use super::formatting::{
    exact_aberration_cone_deg, exact_delta_to_c, format_aberration_cone_deg, format_accel_with_g,
    format_beta_tape_readout, format_delta_to_c, format_number_with_commas_2, format_rs_ratio,
    format_speed_near_c, format_time_scale, format_timestamp_aligned,
};
use super::{
    clear_text_if_nonempty, set_node_width_if_changed, set_text_color_if_changed,
    set_text_if_changed, AberrationConeFill, AberrationConeText, AutopilotBannerDetailText,
    AutopilotBannerRoot, AutopilotBannerTitleText, BetaTapeFill, BetaTapeText,
    CollisionDebugToggleButton, CollisionDebugToggleButtonText, CollisionLegendPanel,
    CollisionLegendToggleButton, CollisionLegendToggleButtonText, CrosshairHoverText,
    FlashlightStatusText, FlightCrosshairUi, FlightModeText, FullHudElement, FullNavTargetPanel,
    GammaAlertBadge, GammaAlertText, GammaTapeFill, HudDisplayMode, HudDisplayState,
    MinimalAutopilotBannerRoot, MinimalAutopilotBannerText, MinimalHudRoot, MinimalKinematicsText,
    MinimalMetricsText, MinimalTargetBox, MinimalTargetText, NavTargetLockNameText,
    NavTelemetryText, SettingsOverlayRegionText, SettingsOverlayRoot, SettingsOverlayScrollArea,
    SettingsOverlayTelemetryText, SettingsScrollArrowDown, SettingsScrollArrowUp,
    SettingsScrollThumb, SettingsScrollbarTrack, ShipShadowModeToggleButton,
    ShipShadowModeToggleButtonText, SpacetimeClocksText, StartupCreditsToast,
    TargetNextButton, TargetPrevButton, TelemetryText, VisorScreenOverlay, VisorStatusText,
};

/// Spawns a compact vertical MFD scrollbar rail (top `▲`, track + sliding cyan thumb, bottom `▼`)
/// paired with `SettingsOverlayScrollArea(scroll_id)`. Automatically hides when content fits.
fn spawn_mfd_scrollbar(parent: &mut ChildBuilder, scroll_id: u8, font: &Handle<Font>) {
    parent
        .spawn((
            SettingsScrollbarTrack(scroll_id),
            Node {
                width: Val::Px(12.0),
                height: Val::Percent(100.0),
                flex_shrink: 0.0,
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: Val::Px(2.0),
                display: Display::None,
                ..default()
            },
        ))
        .with_children(|bar| {
            bar.spawn((
                Button,
                SettingsScrollArrowUp(scroll_id),
                Text::new("▲"),
                TextFont {
                    font: font.clone(),
                    font_size: 9.0,
                    ..default()
                },
                TextColor(Color::srgba(0.25, 0.42, 0.58, 0.35)),
            ));

            bar.spawn((
                Node {
                    width: Val::Px(6.0),
                    flex_grow: 1.0,
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.05, 0.14, 0.24, 0.65)),
                BorderColor(Color::srgba(0.20, 0.55, 0.80, 0.35)),
            ))
            .with_children(|rail| {
                rail.spawn((
                    SettingsScrollThumb(scroll_id),
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(0.0),
                        top: Val::Percent(0.0),
                        width: Val::Percent(100.0),
                        height: Val::Percent(40.0),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.35, 0.88, 1.0, 0.88)),
                ));
            });

            bar.spawn((
                Button,
                SettingsScrollArrowDown(scroll_id),
                Text::new("▼"),
                TextFont {
                    font: font.clone(),
                    font_size: 9.0,
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.80, 0.30)),
            ));
        });
}

pub fn setup_ui(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
) {
    let font_sans = asset_server.load("fonts/DejaVuSans.ttf");
    let font_mono = asset_server.load("fonts/DejaVuSansMono.ttf");

    // Fullscreen Screen-Space Visor Tint Overlay (sits behind HUD text)
    commands.spawn((
        VisorScreenOverlay,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        },
        BackgroundColor(Color::NONE),
        ZIndex(-1),
    ));

    // Cockpit MFD Settings & Help Overlay Modal (Toggled by F9) + optional side Color Legend panel
    commands.spawn((
        SettingsOverlayRoot,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            column_gap: Val::Px(14.0),
            padding: UiRect::all(Val::Px(18.0)),
            display: Display::None, // Hidden by default
            ..default()
        },
        BackgroundColor(Color::srgba(0.005, 0.012, 0.025, 0.78)),
        ZIndex(50),
    )).with_children(|backdrop| {
        backdrop.spawn((
            Node {
                width: Val::Px(940.0),
                max_width: Val::Percent(92.0),
                height: Val::Px(670.0),
                max_height: Val::Percent(90.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(16.0)),
                row_gap: Val::Px(10.0),
                border: UiRect::all(Val::Px(1.5)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.015, 0.03, 0.07, 0.96)),
            BorderColor(Color::srgba(0.3, 0.8, 1.0, 0.75)),
        )).with_children(|panel| {
            // Header Bar
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    padding: UiRect::bottom(Val::Px(6.0)),
                    border: UiRect::bottom(Val::Px(1.0)),
                    ..default()
                },
                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.40)),
            )).with_children(|header| {
                header.spawn((
                    Text::new("COCKPIT MULTI-FUNCTION DISPLAY (MFD) // FLIGHT MANUAL & DIAGNOSTICS"),
                    TextFont {
                        font: font_sans.clone(),
                        font_size: 13.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.35, 0.90, 1.0)),
                ));

                header.spawn((
                    Text::new("[SCROLL / ↑↓ • F9 OR ESC TO CLOSE]"),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 11.0,
                        ..default()
                    },
                    TextColor(Color::srgb(1.0, 0.75, 0.2)),
                ));
            });

            // Two-Column Scrollable Content Area
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_grow: 1.0,
                    min_height: Val::Px(0.0),
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(14.0),
                    ..default()
                },
            )).with_children(|row| {
                // Left Column: Live Simulation Telemetry & States
                row.spawn((
                    Node {
                        width: Val::Percent(50.0),
                        height: Val::Percent(100.0),
                        min_height: Val::Px(0.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        padding: UiRect::all(Val::Px(10.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.01, 0.02, 0.05, 0.70)),
                    BorderColor(Color::srgba(0.2, 0.5, 0.8, 0.35)),
                )).with_children(|col| {
                    col.spawn((
                        Text::new("► LIVE SIMULATION TELEMETRY & STATES"),
                        TextFont {
                            font: font_sans.clone(),
                            font_size: 12.0,
                            ..default()
                        },
                        TextColor(Color::srgb(0.4, 0.85, 1.0)),
                    ));

                    col.spawn((
                        Node {
                            width: Val::Percent(100.0),
                            flex_grow: 1.0,
                            min_height: Val::Px(0.0),
                            flex_direction: FlexDirection::Row,
                            column_gap: Val::Px(6.0),
                            ..default()
                        },
                    )).with_children(|body| {
                        body.spawn((
                            SettingsOverlayScrollArea(0),
                            Node {
                                flex_grow: 1.0,
                                height: Val::Percent(100.0),
                                min_height: Val::Px(0.0),
                                flex_direction: FlexDirection::Column,
                                overflow: Overflow::scroll_y(),
                                padding: UiRect::right(Val::Px(2.0)),
                                ..default()
                            },
                            ScrollPosition::default(),
                            Interaction::None,
                        )).with_children(|scroll| {
                            scroll.spawn((
                                Node {
                                    width: Val::Percent(100.0),
                                    padding: UiRect::bottom(Val::Px(8.0)),
                                    ..default()
                                },
                            )).with_children(|inner| {
                                inner.spawn((
                                    SettingsOverlayTelemetryText,
                                    Text::new("INITIALIZING MFD TELEMETRY..."),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 10.5,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.85, 0.92, 1.0)),
                                ));
                            });
                        });

                        spawn_mfd_scrollbar(body, 0, &font_sans);
                    });
                });

                // Right Column: Flight Controls & Commands Reference Manual
                row.spawn((
                    Node {
                        width: Val::Percent(50.0),
                        height: Val::Percent(100.0),
                        min_height: Val::Px(0.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        padding: UiRect::all(Val::Px(10.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.01, 0.02, 0.05, 0.70)),
                    BorderColor(Color::srgba(0.2, 0.5, 0.8, 0.35)),
                )).with_children(|col| {
                    col.spawn((
                        Text::new("► FLIGHT CONTROLS & COMMAND MANUAL"),
                        TextFont {
                            font: font_sans.clone(),
                            font_size: 12.0,
                            ..default()
                        },
                        TextColor(Color::srgb(1.0, 0.80, 0.3)),
                    ));

                    col.spawn((
                        Node {
                            width: Val::Percent(100.0),
                            flex_grow: 1.0,
                            min_height: Val::Px(0.0),
                            flex_direction: FlexDirection::Row,
                            column_gap: Val::Px(6.0),
                            ..default()
                        },
                    )).with_children(|body| {
                        body.spawn((
                            SettingsOverlayScrollArea(1),
                            Node {
                                flex_grow: 1.0,
                                height: Val::Percent(100.0),
                                min_height: Val::Px(0.0),
                                flex_direction: FlexDirection::Column,
                                overflow: Overflow::scroll_y(),
                                padding: UiRect::right(Val::Px(2.0)),
                                ..default()
                            },
                            ScrollPosition::default(),
                            Interaction::None,
                        )).with_children(|scroll| {
                            scroll.spawn((
                                Node {
                                    width: Val::Percent(100.0),
                                    padding: UiRect::bottom(Val::Px(8.0)),
                                    ..default()
                                },
                            )).with_children(|inner| {
                                inner.spawn((
                                    Text::new(
                                        "FLIGHT & ATTITUDE:\n  [↑ / ↓] / Mouse         Pitch Down / Up (Scroll Menu in F9)\n  [← / →] / Mouse         Yaw Port / Starboard\n  [A / E]                 Roll Port / Starboard\n  [Z / Left-Click]        Main Plasma Thrusters\n  [S / Right-Click]       Reverse Retro-Thrusters\n  [Q / D]                 Lateral Strafe Port/Starboard\n  [Shift]                 Afterburner Boost Thruster\n  [1 / 2] (& / é)         Decrease / Increase Boost Acceleration\n  [X]                     Emergency Retro-Brake\n  [W]                     Toggle SAS Attitude Assist\n  [B]                     Bow Floodlights (Off/Flood/High)\n  [Shift+R / Num .]       Reset Ship to Terra Orbit\n\nTARGETING, AUTOPILOT & RADAR:\n  [T / Y]                 Cycle Target / Lock Nearest\n  [G / MMB]               Point & Select Target (Shift+G Clear)\n  [F / Ctrl+F / Alt+F]    Auto-Aim / Force-Focus / Retro-Focus (Tail Lock)\n  [Shift+F]               Release Focus Lock (Keep Spin Momentum)\n  [J]                     Physical Circular Orbit Insertion\n  [H]                     Sci-Fi Warp Autopilot (Instant Drop)\n  [L]                     Lorentz Autopilot (Midcourse Flip)\n  [N]                     Toggle Orbital Radar Map (Shift+N Mode)\n\nOPTICS, HUD, TIME & SYSTEM:\n  [I / Shift+I / Ctrl+I]  HUD Next / Prev (Simple/Hide/Full) / Toggle Hide\n  [U / Shift+U]           3D Constellation Lines & Star Labels (Off/Full/Lines)\n  [K]                     Canopy Visor (Clear/Pol/H-α)\n  [M]                     Mute\n  [F1 / Return]           Pause\n  [F2]                    VSync\n  [Alt / F3]              Free-Look\n  [Num 8/2/4/6/5]         Numpad Look (5 Reset • Shift/Ctrl+5 Zoom)\n  [F4 / F5]               Toggle Aberration / Doppler\n  [F6 / F7 / F8]          Slow-Mo / Time-Warp / Reset (0.0001×-1000×)\n  [F9]                    Info and Controls Menu\n  [F10]                   Toggle 3D Collision & GR Boundary Wireframes\n  [F11]                   Toggle Fullscreen (Borderless / Windowed)\n  [F12 / Shift+F12]       Texture Profile (16K/8K/4K/2K) / Toggle Dynamic Streaming\n  [O / P]                 Adjust Light Constant c\n  [V] • [Scroll/Shift+Sc] Camera Mode • Distance / Optical Zoom (Shift+MMB Reset)\n  [Tab]                   Mouse Locking"
                                    ),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 10.5,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.85, 0.90, 0.95)),
                                ));
                            });
                        });

                        spawn_mfd_scrollbar(body, 1, &font_sans);
                    });
                });
            });

            // Bottom Action Bar: Live Space Region + Collision Debug & Color Legend Buttons
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    padding: UiRect::top(Val::Px(6.0)),
                    border: UiRect::top(Val::Px(1.0)),
                    ..default()
                },
                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.30)),
            )).with_children(|footer| {
                footer.spawn((
                    SettingsOverlayRegionText,
                    Text::new("REGION: INNER SOLAR SYSTEM (TERRESTRIAL)"),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 10.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.4, 0.9, 1.0)),
                ));

                footer.spawn((
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.0),
                        ..default()
                    },
                )).with_children(|actions| {
                    actions.spawn((
                        Button,
                        ShipShadowModeToggleButton,
                        Node {
                            padding: UiRect::axes(Val::Px(10.0), Val::Px(5.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.05, 0.24, 0.22, 0.84)),
                        BorderColor(Color::srgb(0.25, 0.90, 0.65)),
                    )).with_children(|btn| {
                        btn.spawn((
                            ShipShadowModeToggleButtonText,
                            Text::new("SHIP SHADOWS: RAY-TRACED"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 10.5,
                                ..default()
                            },
                            TextColor(Color::srgb(0.85, 0.98, 1.0)),
                        ));
                    });

                    actions.spawn((
                        Button,
                        CollisionDebugToggleButton,
                        Node {
                            padding: UiRect::axes(Val::Px(10.0), Val::Px(5.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.80)),
                        BorderColor(Color::srgb(0.25, 0.65, 0.85)),
                    )).with_children(|btn| {
                        btn.spawn((
                            CollisionDebugToggleButtonText,
                            Text::new("COLLISION DEBUG: OFF [F10]"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 10.5,
                                ..default()
                            },
                            TextColor(Color::srgb(0.85, 0.95, 1.0)),
                        ));
                    });

                    actions.spawn((
                        Button,
                        CollisionLegendToggleButton,
                        Node {
                            padding: UiRect::axes(Val::Px(10.0), Val::Px(5.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.80)),
                        BorderColor(Color::srgb(0.35, 0.78, 1.0)),
                    )).with_children(|btn| {
                        btn.spawn((
                            CollisionLegendToggleButtonText,
                            Text::new("COLOR LEGEND ▸"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 10.5,
                                ..default()
                            },
                            TextColor(Color::srgb(0.85, 0.95, 1.0)),
                        ));
                    });
                });
            });
        });

        // Separate Side Window beside F9: Collision Wireframe Color Legend
        backdrop.spawn((
            CollisionLegendPanel,
            Node {
                width: Val::Px(330.0),
                max_width: Val::Percent(36.0),
                height: Val::Px(670.0),
                max_height: Val::Percent(90.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(14.0)),
                row_gap: Val::Px(8.0),
                border: UiRect::all(Val::Px(1.5)),
                display: Display::None,
                ..default()
            },
            BackgroundColor(Color::srgba(0.015, 0.03, 0.07, 0.96)),
            BorderColor(Color::srgba(0.3, 0.8, 1.0, 0.75)),
        )).with_children(|legend| {
            legend.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(2.0),
                    padding: UiRect::bottom(Val::Px(6.0)),
                    border: UiRect::bottom(Val::Px(1.0)),
                    ..default()
                },
                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.40)),
            )).with_children(|hdr| {
                hdr.spawn((
                    Text::new("COLLISION WIREFRAME LEGEND"),
                    TextFont {
                        font: font_sans.clone(),
                        font_size: 12.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.35, 0.90, 1.0)),
                ));
                hdr.spawn((
                    Text::new("Toggle: [F10] • Ref: docs/DEBUG_COLLISIONS.md"),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 9.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.65, 0.80, 0.95)),
                ));
            });

            legend.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_grow: 1.0,
                    min_height: Val::Px(0.0),
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    ..default()
                },
            )).with_children(|body| {
                body.spawn((
                    SettingsOverlayScrollArea(2),
                    Node {
                        flex_grow: 1.0,
                        height: Val::Percent(100.0),
                        min_height: Val::Px(0.0),
                        flex_direction: FlexDirection::Column,
                        overflow: Overflow::scroll_y(),
                        padding: UiRect::right(Val::Px(2.0)),
                        ..default()
                    },
                    ScrollPosition::default(),
                    Interaction::None,
                )).with_children(|scroll| {
                    scroll.spawn((
                        Node {
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(7.0),
                            padding: UiRect::bottom(Val::Px(8.0)),
                            ..default()
                        },
                    )).with_children(|list| {
                let legend_entries: [(&str, &str, Color); 13] = [
                    (
                        "Spherical Surface",
                        "Planets, moons, stars, Station Alpha, and Neutron Star solid crust",
                        Color::srgba(0.20, 0.90, 1.0, 0.95),
                    ),
                    (
                        "Triaxial Ellipsoid",
                        "Analytic 3-axis collision shell (Haumea egg, Methone)",
                        Color::srgba(0.15, 0.95, 0.68, 0.95),
                    ),
                    (
                        "Ellipsoid Axes (R/B/Y)",
                        "Principal semi-axes: Red = X major, Blue = Y polar, Yellow = Z waist",
                        Color::srgba(1.0, 0.35, 0.35, 0.95),
                    ),
                    (
                        "Irregular 3D Mesh",
                        "Baked glTF terrain heightmap (Phobos, Deimos)",
                        Color::srgba(0.55, 1.0, 0.25, 0.95),
                    ),
                    (
                        "Atmosphere Shell",
                        "Outer planetary atmosphere boundary rings",
                        Color::srgba(0.35, 0.72, 1.0, 0.85),
                    ),
                    (
                        "Event Horizon (r_s)",
                        "Black hole horizon & live custom-c Neutron Star r_s preview",
                        Color::srgba(1.0, 0.16, 0.22, 0.95),
                    ),
                    (
                        "Kerr Ergosphere",
                        "Oblate static-limit shell (|v_river| = c) around spinning black holes",
                        Color::srgba(0.48, 0.52, 1.0, 0.95),
                    ),
                    (
                        "Photon Sphere (1.5 r_s)",
                        "Unstable circular photon orbit radius around black holes",
                        Color::srgba(1.0, 0.80, 0.22, 0.95),
                    ),
                    (
                        "Prograde ISCO Ring",
                        "Innermost stable circular orbit (Kerr spin or 3.0 r_s)",
                        Color::srgba(1.0, 0.48, 0.12, 0.95),
                    ),
                    (
                        "Singularity Core",
                        "Infall termination floor (0.02 r_s inside Event Horizon)",
                        Color::srgba(1.0, 0.15, 0.95, 0.95),
                    ),
                    (
                        "Wormhole Throat",
                        "Traversable Ellis-Morris-Thorne portal throat radius b_0",
                        Color::srgba(0.75, 0.35, 1.0, 0.95),
                    ),
                    (
                        "Local Landing Patch",
                        "High-density tangent terrain grid beneath ship at low altitude",
                        Color::srgba(0.30, 1.0, 0.85, 0.90),
                    ),
                    (
                        "Contact & Normal",
                        "Exact collision touchdown point and outward surface normal",
                        Color::srgba(1.0, 0.95, 0.20, 0.95),
                    ),
                ];

                for (title, desc, swatch_color) in legend_entries {
                    list.spawn((
                        Node {
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::FlexStart,
                            column_gap: Val::Px(8.0),
                            ..default()
                        },
                    )).with_children(|item| {
                        item.spawn((
                            Node {
                                width: Val::Px(12.0),
                                height: Val::Px(12.0),
                                margin: UiRect::top(Val::Px(2.0)),
                                flex_shrink: 0.0,
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                            BackgroundColor(swatch_color),
                            BorderColor(Color::srgba(1.0, 1.0, 1.0, 0.45)),
                        ));

                        item.spawn((
                            Text::new(format!("{}\n{}", title, desc)),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 9.8,
                                ..default()
                            },
                            TextColor(Color::srgb(0.86, 0.93, 1.0)),
                        ));
                    });
                }

                list.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        margin: UiRect::top(Val::Px(4.0)),
                        padding: UiRect::all(Val::Px(8.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.03, 0.06, 0.12, 0.85)),
                    BorderColor(Color::srgba(1.0, 0.72, 0.25, 0.45)),
                )).with_children(|note| {
                    note.spawn((
                        Text::new(
                            "GR OPTICAL NOTE:\nWireframes show true coordinate geometry. A black hole's visual shadow appears ~2.60 r_s wide (near the orange ISCO ring) because curved light rays with impact parameter b < 2.60 r_s fall into the red 1.0 r_s horizon."
                        ),
                        TextFont {
                            font: font_mono.clone(),
                            font_size: 9.5,
                            ..default()
                        },
                        TextColor(Color::srgb(1.0, 0.86, 0.55)),
                    ));
                });
                });
                });

                spawn_mfd_scrollbar(body, 2, &font_sans);
            });
        });
    });

    // Initialize Orbital Radar texture buffer and state
    let radar_state = crate::radar::init_orbital_radar(&mut images);
    let radar_image_handle = radar_state.image_handle.clone();
    commands.insert_resource(radar_state);

    // Root full-screen UI container
    commands
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            position_type: PositionType::Absolute,
            justify_content: JustifyContent::SpaceBetween,
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(Val::Px(24.0)),
            ..default()
        })
        .with_children(|root| {
            // Unified Top HUD Bar (hosts Full panels, Minimal pills, and the shared Orbital Radar Map)
            root.spawn(Node {
                width: Val::Percent(100.0),
                justify_content: JustifyContent::SpaceBetween,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::FlexStart,
                ..default()
            })
            .with_children(|top_bar| {
                // Left Column: Active Left Telemetry (Full Avionics OR Minimal Kinematics) + Orbital Radar Map
                top_bar
                    .spawn(Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(10.0),
                        align_items: AlignItems::FlexStart,
                        ..default()
                    })
                    .with_children(|left_col| {
                        // Top-Left Compact Minimal Kinematics Pill (Displayed only in HudDisplayMode::Minimal)
                        left_col
                            .spawn((
                                MinimalHudRoot,
                                Node {
                                    padding: UiRect::axes(Val::Px(12.0), Val::Px(7.0)),
                                    border: UiRect::all(Val::Px(1.0)),
                                    min_width: Val::Px(310.0),
                                    display: Display::Flex,
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.72)),
                                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.45)),
                            ))
                            .with_children(|pill| {
                                pill.spawn((
                                    MinimalKinematicsText,
                                    Text::new("SPD: 0.0 m/s (0.00% c)  •  γ: 1.00×"),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 12.0,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.88, 0.95, 1.0)),
                                ));
                            });

                        // Top Left Relativistic Telemetry Panel (Displayed only in HudDisplayMode::Full)
                        left_col
                            .spawn((
                                FullHudElement,
                                Node {
                                    flex_direction: FlexDirection::Column,
                                    padding: UiRect::all(Val::Px(12.0)),
                                    row_gap: Val::Px(5.0),
                                    border: UiRect::all(Val::Px(1.0)),
                                    min_width: Val::Px(460.0),
                                    display: Display::None,
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.85)),
                                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.5)),
                            ))
                            .with_children(|panel| {
                        panel.spawn((
                            Text::new("RELATIVISTIC AVIONICS & KINEMATICS"),
                            TextFont {
                                font: font_sans.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.4, 0.8, 1.0)),
                        ));

                        // 1. Graphical Beta Velocity Tape
                        panel.spawn((
                            Node {
                                flex_direction: FlexDirection::Column,
                                width: Val::Percent(100.0),
                                row_gap: Val::Px(2.0),
                                margin: UiRect::vertical(Val::Px(2.0)),
                                ..default()
                            },
                        )).with_children(|gauge| {
                            gauge.spawn((
                                BetaTapeText,
                                Text::new("VELOCITY / c: β = 0.000000 (0.00% c)"),
                                TextFont {
                                    font: font_mono.clone(),
                                    font_size: 11.5,
                                    ..default()
                                },
                                TextColor(Color::srgb(0.3, 0.85, 1.0)),
                            ));

                            // Outer Bar Track
                            gauge.spawn((
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(10.0),
                                    border: UiRect::all(Val::Px(1.0)),
                                    overflow: Overflow::clip(),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.02, 0.05, 0.12, 0.95)),
                                BorderColor(Color::srgba(0.2, 0.5, 0.8, 0.6)),
                            )).with_children(|track| {
                                track.spawn((
                                    BetaTapeFill,
                                    Node {
                                        width: Val::Percent(0.0),
                                        height: Val::Percent(100.0),
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgb(0.2, 0.75, 1.0)),
                                ));
                            });

                            // Scale Ticks (evenly spaced flex row across 100% width)
                            gauge.spawn(Node {
                                width: Val::Percent(100.0),
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                margin: UiRect::top(Val::Px(2.0)),
                                ..default()
                            }).with_children(|ticks| {
                                for label in ["0c", "0.25c", "0.50c", "0.75c", "1.0c"] {
                                    ticks.spawn((
                                        Text::new(label),
                                        TextFont {
                                            font: font_mono.clone(),
                                            font_size: 9.5,
                                            ..default()
                                        },
                                        TextColor(Color::srgba(0.5, 0.7, 0.9, 0.6)),
                                    ));
                                }
                            });
                        });

                        // 2. High-Precision Numerical Telemetry
                        panel.spawn((
                            TelemetryText,
                            Text::new("SPEED:     0.000 m/s\nCOORDS:    X: 0.0 m | Y: 0.0 m | Z: 0.0 m\nTHRUST:    IDLE\nACCEL:     0.0 m/s² (0.0 g) [INERTIAL]"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(Color::WHITE),
                        ));

                        // 3. Lorentz Gamma Meter & Visual Dilation Alert Row
                        panel.spawn((
                            Node {
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                width: Val::Percent(100.0),
                                column_gap: Val::Px(8.0),
                                margin: UiRect::top(Val::Px(2.0)),
                                ..default()
                            },
                        )).with_children(|row| {
                            // Left: Gamma meter track
                            row.spawn((
                                Node {
                                    flex_direction: FlexDirection::Column,
                                    flex_grow: 1.0,
                                    row_gap: Val::Px(2.0),
                                    ..default()
                                },
                            )).with_children(|g_col| {
                                g_col.spawn((
                                    Text::new("LORENTZ γ PROGRESSION:"),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 9.5,
                                        ..default()
                                    },
                                    TextColor(Color::srgba(0.5, 0.7, 0.9, 0.6)),
                                ));
                                g_col.spawn((
                                    Node {
                                        width: Val::Percent(100.0),
                                        height: Val::Px(7.0),
                                        border: UiRect::all(Val::Px(1.0)),
                                        overflow: Overflow::clip(),
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgba(0.02, 0.05, 0.12, 0.95)),
                                    BorderColor(Color::srgba(0.2, 0.5, 0.8, 0.5)),
                                )).with_children(|track| {
                                    track.spawn((
                                        GammaTapeFill,
                                        Node {
                                            width: Val::Percent(0.0),
                                            height: Val::Percent(100.0),
                                            ..default()
                                        },
                                        BackgroundColor(Color::srgb(0.25, 0.85, 0.45)),
                                    ));
                                });
                            });

                            // Right: Alert Badge
                            row.spawn((
                                GammaAlertBadge,
                                Node {
                                    padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
                                    border: UiRect::all(Val::Px(1.0)),
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    min_width: Val::Px(160.0),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.02, 0.08, 0.04, 0.85)),
                                BorderColor(Color::srgba(0.2, 0.8, 0.4, 0.6)),
                            )).with_children(|badge| {
                                badge.spawn((
                                    GammaAlertText,
                                    Text::new("γ: 1.000× [REST]"),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 11.0,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.3, 0.9, 0.5)),
                                ));
                            });
                        });

                        panel.spawn((
                            FlightModeText,
                            Text::new("ROTATIONAL SAS: [ACTIVE (W to toggle)]"),
                            TextFont {
                                font: font_sans.clone(),
                                font_size: 11.5,
                                ..default()
                            },
                            TextColor(Color::srgb(0.2, 1.0, 0.4)),
                        ));

                        panel.spawn((
                            VisorStatusText,
                            Text::new("CANOPY VISOR: [CLEAR 100% (K to cycle)]"),
                            TextFont {
                                font: font_sans.clone(),
                                font_size: 11.5,
                                ..default()
                            },
                            TextColor(Color::srgb(0.3, 0.85, 1.0)),
                        ));

                        panel.spawn((
                            FlashlightStatusText,
                            Text::new("BOW FLOODLIGHTS: [OFF (B to cycle)]"),
                            TextFont {
                                font: font_sans.clone(),
                                font_size: 11.5,
                                ..default()
                            },
                            TextColor(Color::srgba(0.55, 0.70, 0.85, 0.85)),
                        ));
                    });

                // Solar System Orbital Radar Map (Docked in left column, flows dynamically below Avionics)
                crate::radar::setup_radar_ui(
                    &radar_image_handle,
                    &font_sans,
                    &font_mono,
                    left_col,
                );
            });

                // Top-Center Compact Minimal Column (Target Lock Pill + dynamically docked Autopilot / Warning Pill below it)
                top_bar
                    .spawn((
                        MinimalHudRoot,
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(0.0),
                            right: Val::Px(0.0),
                            top: Val::Px(0.0),
                            flex_direction: FlexDirection::Column,
                            justify_content: JustifyContent::FlexStart,
                            align_items: AlignItems::Center,
                            row_gap: Val::Px(6.0),
                            display: Display::Flex,
                            ..default()
                        },
                    ))
                    .with_children(|center_wrap| {
                        center_wrap
                            .spawn((
                                MinimalTargetBox,
                                Node {
                                    padding: UiRect::axes(Val::Px(12.0), Val::Px(7.0)),
                                    border: UiRect::all(Val::Px(1.0)),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.72)),
                                BorderColor(Color::srgba(0.2, 0.8, 0.6, 0.45)),
                            ))
                            .with_children(|pill| {
                                pill.spawn((
                                    MinimalTargetText,
                                    Text::new("LOCK: [NO TARGET]"),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 12.0,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.4, 1.0, 0.8)),
                                ));
                            });

                        // Docked directly underneath MinimalTargetBox (flows cleanly below regardless of line count)
                        center_wrap
                            .spawn((
                                MinimalAutopilotBannerRoot,
                                Node {
                                    padding: UiRect::axes(Val::Px(14.0), Val::Px(6.0)),
                                    border: UiRect::all(Val::Px(1.5)),
                                    max_width: Val::Px(540.0),
                                    display: Display::None,
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.015, 0.035, 0.075, 0.88)),
                                BorderColor(Color::srgba(0.25, 0.90, 1.0, 0.72)),
                                BorderRadius::all(Val::Px(5.0)),
                            ))
                            .with_children(|pill| {
                                pill.spawn((
                                    MinimalAutopilotBannerText,
                                    Text::new(""),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 12.5,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.30, 0.95, 1.0)),
                                    TextLayout::new_with_justify(JustifyText::Center),
                                ));
                            });
                    });

                // Top Center Targeting & Navigation Computer Panel (Displayed only in HudDisplayMode::Full)
                top_bar
                    .spawn((
                        FullHudElement,
                        FullNavTargetPanel,
                        Node {
                            flex_direction: FlexDirection::Column,
                            padding: UiRect::all(Val::Px(10.0)),
                            row_gap: Val::Px(4.0),
                            border: UiRect::all(Val::Px(1.0)),
                            width: Val::Px(520.0),
                            min_width: Val::Px(520.0),
                            max_width: Val::Px(520.0),
                            align_items: AlignItems::Center,
                            align_self: AlignSelf::FlexStart,
                            display: Display::None,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.85)),
                        BorderColor(Color::srgba(0.2, 0.8, 0.6, 0.45)),
                    ))
                    .with_children(|panel| {
                        panel.spawn((
                            Text::new("TARGETING & NAVIGATION COMPUTER"),
                            TextFont {
                                font: font_sans.clone(),
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.3, 1.0, 0.6)),
                        ));

                        // Interactive Rolling Target Header: [ < ] LOCK: Target [Class] [ > ]
                        panel.spawn((
                            Node {
                                flex_direction: FlexDirection::Row,
                                align_items: AlignItems::Center,
                                justify_content: JustifyContent::SpaceBetween,
                                column_gap: Val::Px(6.0),
                                width: Val::Percent(100.0),
                                margin: UiRect::vertical(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_children(|row| {
                            // Previous Target Button
                            row.spawn((
                                Button,
                                TargetPrevButton,
                                Node {
                                    width: Val::Px(24.0),
                                    height: Val::Px(18.0),
                                    flex_shrink: 0.0,
                                    border: UiRect::all(Val::Px(1.0)),
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.70)),
                                BorderColor(Color::srgb(0.2, 0.6, 0.8)),
                                BorderRadius::all(Val::Px(3.0)),
                            ))
                            .with_children(|btn| {
                                btn.spawn((
                                    Text::new("<"),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 11.0,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.4, 1.0, 0.8)),
                                ));
                            });

                            // Target Name and Classification Label (Centered between buttons)
                            row.spawn((
                                NavTargetLockNameText,
                                Text::new("LOCK:  [NO TARGET]"),
                                TextFont {
                                    font: font_mono.clone(),
                                    font_size: 12.0,
                                    ..default()
                                },
                                TextColor(Color::srgb(0.4, 1.0, 0.8)),
                                TextLayout::new_with_justify(JustifyText::Center),
                                Node {
                                    flex_grow: 1.0,
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    ..default()
                                },
                            ));

                            // Next Target Button
                            row.spawn((
                                Button,
                                TargetNextButton,
                                Node {
                                    width: Val::Px(24.0),
                                    height: Val::Px(18.0),
                                    flex_shrink: 0.0,
                                    border: UiRect::all(Val::Px(1.0)),
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.70)),
                                BorderColor(Color::srgb(0.2, 0.6, 0.8)),
                                BorderRadius::all(Val::Px(3.0)),
                            ))
                            .with_children(|btn| {
                                btn.spawn((
                                    Text::new(">"),
                                    TextFont {
                                        font: font_mono.clone(),
                                        font_size: 11.0,
                                        ..default()
                                    },
                                    TextColor(Color::srgb(0.4, 1.0, 0.8)),
                                ));
                            });
                        });

                        panel.spawn((
                            NavTelemetryText,
                            Text::new("RANGE: N/A\nRADIAL: N/A\n[T Cycle • Y Nearest • F Aim • H Warp • L Lorentz • G Clear]"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.85, 0.95, 1.0)),
                        ));
                    });

                // Top-Right Compact Minimal Clocks & FPS Pill (Displayed only in HudDisplayMode::Minimal)
                top_bar
                    .spawn((
                        MinimalHudRoot,
                        Node {
                            padding: UiRect::axes(Val::Px(12.0), Val::Px(7.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            display: Display::Flex,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.72)),
                        BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.45)),
                    ))
                    .with_children(|pill| {
                        pill.spawn((
                            MinimalMetricsText,
                            Text::new("τ: 00:00  |  t: 00:00  •  60 FPS  •  [I] HUD"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.85, 0.92, 1.0)),
                        ));
                    });

                // Top Right Spacetime Clocks & Settings Panel (Displayed only in HudDisplayMode::Full)
                top_bar
                    .spawn((
                        FullHudElement,
                        Node {
                            flex_direction: FlexDirection::Column,
                            padding: UiRect::all(Val::Px(12.0)),
                            row_gap: Val::Px(5.0),
                            border: UiRect::all(Val::Px(1.0)),
                            min_width: Val::Px(430.0),
                            align_items: AlignItems::FlexEnd,
                            display: Display::None,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.85)),
                        BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.5)),
                    ))
                    .with_children(|panel| {
                        panel.spawn((
                            Text::new("SPACETIME METRICS & RELATIVISTIC CONE"),
                            TextFont {
                                font: font_sans.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.4, 0.8, 1.0)),
                        ));

                        panel.spawn((
                            SpacetimeClocksText,
                            Text::new("SHIP CLOCK (τ):      00:00.00\nUNIVERSE CLOCK (t):  00:00.00\nTIME DILATION:       1.000 : 1\nSPEED OF LIGHT (c):  5,000 m/s [DEMO]\nPITCH: +0° | YAW: +0° | ROLL: +0°"),
                            TextFont {
                                font: font_mono.clone(),
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.85, 0.9, 1.0)),
                        ));

                        // Relativistic Aberration Searchlight Cone Meter
                        panel.spawn((
                            Node {
                                flex_direction: FlexDirection::Column,
                                width: Val::Percent(100.0),
                                row_gap: Val::Px(2.0),
                                margin: UiRect::top(Val::Px(3.0)),
                                align_items: AlignItems::FlexEnd,
                                ..default()
                            },
                        )).with_children(|cone_box| {
                            cone_box.spawn((
                                AberrationConeText,
                                Text::new("ABERRATION: 180.0° [REST FRAME - WIDE VIEW]"),
                                TextFont {
                                    font: font_mono.clone(),
                                    font_size: 11.5,
                                    ..default()
                                },
                                TextColor(Color::srgb(0.3, 0.85, 1.0)),
                            ));

                            // Graphical searchlight cone aperture track (centers from outside in)
                            cone_box.spawn((
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(8.0),
                                    border: UiRect::all(Val::Px(1.0)),
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    overflow: Overflow::clip(),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.02, 0.05, 0.12, 0.95)),
                                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.5)),
                            )).with_children(|track| {
                                track.spawn((
                                    AberrationConeFill,
                                    Node {
                                        width: Val::Percent(100.0),
                                        height: Val::Percent(100.0),
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgb(0.2, 0.75, 1.0)),
                                ));
                            });

                            cone_box.spawn((
                                Text::new("FORWARD APERTURE: 180° (WIDE) ───► 10° (SEARCHLIGHT)"),
                                TextFont {
                                    font: font_mono.clone(),
                                    font_size: 9.5,
                                    ..default()
                                },
                                TextColor(Color::srgba(0.4, 0.7, 0.9, 0.6)),
                            ));
                        });
                    });
            });

            // Center Reticle / Crosshair with Hover Object Label
            root.spawn((
                FlightCrosshairUi,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Percent(50.0),
                    top: Val::Percent(50.0),
                    margin: UiRect {
                        left: Val::Px(-12.0),
                        top: Val::Px(-12.0),
                        ..default()
                    },
                    width: Val::Px(24.0),
                    height: Val::Px(24.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ))
            .with_children(|center| {
                center.spawn((
                    Text::new("+"),
                    TextFont {
                        font: font_sans.clone(),
                        font_size: 26.0,
                        ..default()
                    },
                    TextColor(Color::srgba(0.3, 0.85, 1.0, 0.75)),
                ));

                center.spawn((
                    CrosshairHoverText,
                    Text::new(""),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 11.5,
                        ..default()
                    },
                    TextLayout::new_with_justify(JustifyText::Center),
                    TextColor(Color::srgb(0.25, 1.0, 0.7)),
                    Node {
                        position_type: PositionType::Absolute,
                        top: Val::Px(28.0),
                        left: Val::Px(-128.0), // Center 280px wide container under 24px crosshair
                        width: Val::Px(280.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                ));
            });

            // Centered Autopilot Telemetry & Pre-Calculation Banner (Full: detailed explanation, Minimal: compact pill)
            root.spawn((
                AutopilotBannerRoot,
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Percent(21.0),
                    align_self: AlignSelf::Center,
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(4.0),
                    padding: UiRect::axes(Val::Px(18.0), Val::Px(10.0)),
                    border: UiRect::all(Val::Px(1.5)),
                    max_width: Val::Px(680.0),
                    display: Display::None,
                    ..default()
                },
                BackgroundColor(Color::srgba(0.015, 0.035, 0.075, 0.88)),
                BorderColor(Color::srgba(0.25, 0.90, 1.0, 0.70)),
                BorderRadius::all(Val::Px(5.0)),
            ))
            .with_children(|banner| {
                banner.spawn((
                    AutopilotBannerTitleText,
                    Text::new(""),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 13.0,
                        ..default()
                    },
                    TextColor(Color::srgb(0.30, 0.95, 1.0)),
                    TextLayout::new_with_justify(JustifyText::Center),
                ));

                banner.spawn((
                    AutopilotBannerDetailText,
                    Text::new(""),
                    TextFont {
                        font: font_sans.clone(),
                        font_size: 11.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.84, 0.93, 1.0)),
                    TextLayout::new_with_justify(JustifyText::Center),
                    Node {
                        display: Display::Flex,
                        ..default()
                    },
                ));
            });

            // Startup Credits Toast (displays soundtrack and ScienceClic inspiration for 12 seconds)
            root.spawn((
                StartupCreditsToast { time_remaining: 12.0 },
                Node {
                    position_type: PositionType::Absolute,
                    bottom: Val::Px(56.0),
                    align_self: AlignSelf::Center,
                    padding: UiRect::axes(Val::Px(16.0), Val::Px(7.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.01, 0.03, 0.07, 0.90)),
                BorderColor(Color::srgba(0.25, 0.75, 1.0, 0.5)),
            ))
            .with_children(|toast| {
                toast.spawn((
                    Text::new(
                        "♫ Soundtrack: \"ScienceClic (Musique mystérieuse)\" by Alessandro Roussel • Inspired by ScienceClic • Press [M] to Mute",
                    ),
                    TextFont {
                        font: font_sans.clone(),
                        font_size: 11.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.35, 0.88, 1.0)),
                ));
            });

            // Bottom Controls Bar with AZERTY Keymapping, Cruise Locks, and Performance shortcuts
            root.spawn((
                FullHudElement,
                Node {
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    padding: UiRect::all(Val::Px(10.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    display: Display::None,
                    ..default()
                },
                BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.85)),
                BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.4)),
            ))
            .with_children(|bar| {
                bar.spawn((
                    Text::new(
                        "[Z/L-Click] Thrust • [S/R-Click] Retro • [T/Y/G] Target • [F] Aim • [H] Warp AP • [L] Lorentz AP • [J] Orbit • [N] Radar • [B] Lights • [I] HUD • [U] Constellations • [K] Visor • [M] Mute • [W] SAS • [Shift+R] Reset • [F1] Pause • [F4] Aberr • [F5] Doppler • [F6-F8] Time • [F9] Menu • [F11] Fullscreen • [F12] Quality",
                    ),
                    TextFont {
                        font: font_sans.clone(),
                        font_size: 11.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.7, 0.85, 1.0)),
                ));
            });
        });
}


#[derive(bevy::ecs::system::SystemParam)]
pub struct UiGrContext<'w, 's> {
    pub epoch: Option<Res<'w, crate::ephemeris::RealTimeEpoch>>,
    pub grav_field: Option<Res<'w, crate::gr::GravitationalFieldState>>,
    pub wormhole_cd: Option<Res<'w, crate::gr::WormholeTraversalCooldown>>,
    pub hud_state: Option<Res<'w, HudDisplayState>>,
    pub time: Option<Res<'w, Time>>,
    pub last_full_update_secs: Local<'s, f64>,
}

pub fn update_ui_system(
    shuttle_query: Query<(&Shuttle, &RelativisticState, &UniversalPosition, &Transform)>,
    camera_query: Query<&SpaceCamera>,
    config: Res<RelativisticConfig>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    pause: Res<SimulationPause>,
    fps_tracker: Res<FpsTracker>,
    nav: Res<crate::navigation::NavigationComputer>,
    windows: Query<&Window, With<PrimaryWindow>>,
    monitors: Query<&bevy::window::Monitor, With<bevy::window::PrimaryMonitor>>,
    mut telemetry_query: Query<&mut Text, (With<TelemetryText>, Without<FlightModeText>, Without<SpacetimeClocksText>, Without<NavTelemetryText>, Without<NavTargetLockNameText>, Without<CrosshairHoverText>, Without<BetaTapeText>, Without<GammaAlertText>, Without<AberrationConeText>, Without<VisorStatusText>, Without<SettingsOverlayTelemetryText>)>,
    mut flight_mode_query: Query<(&mut Text, &mut TextColor), (With<FlightModeText>, Without<TelemetryText>, Without<SpacetimeClocksText>, Without<NavTelemetryText>, Without<NavTargetLockNameText>, Without<CrosshairHoverText>, Without<BetaTapeText>, Without<GammaAlertText>, Without<AberrationConeText>, Without<VisorStatusText>, Without<SettingsOverlayTelemetryText>)>,
    mut clocks_query: Query<&mut Text, (With<SpacetimeClocksText>, Without<TelemetryText>, Without<FlightModeText>, Without<NavTelemetryText>, Without<NavTargetLockNameText>, Without<CrosshairHoverText>, Without<BetaTapeText>, Without<GammaAlertText>, Without<AberrationConeText>, Without<VisorStatusText>, Without<SettingsOverlayTelemetryText>)>,
    mut nav_query: Query<&mut Text, (With<NavTelemetryText>, Without<TelemetryText>, Without<FlightModeText>, Without<SpacetimeClocksText>, Without<NavTargetLockNameText>, Without<CrosshairHoverText>, Without<BetaTapeText>, Without<GammaAlertText>, Without<AberrationConeText>, Without<VisorStatusText>, Without<SettingsOverlayTelemetryText>)>,
    mut nav_lock_query: Query<&mut Text, (With<NavTargetLockNameText>, Without<TelemetryText>, Without<FlightModeText>, Without<SpacetimeClocksText>, Without<NavTelemetryText>, Without<CrosshairHoverText>, Without<BetaTapeText>, Without<GammaAlertText>, Without<AberrationConeText>, Without<VisorStatusText>, Without<SettingsOverlayTelemetryText>)>,
    mut gr_ctx: UiGrContext,
) {
    // Skip ALL Full-HUD formatting & CosmicText layout work when Full HUD is hidden (Minimal / Hidden).
    if gr_ctx
        .hud_state
        .as_ref()
        .is_some_and(|h| h.mode != HudDisplayMode::Full)
    {
        return;
    }

    // Throttle Full-HUD numeric telemetry formatting to 30 Hz (0-frame latency on mode/pause/config toggles)
    let now_secs = gr_ctx.time.as_ref().map_or(0.0, |t| t.elapsed_secs_f64());
    let immediate = now_secs == 0.0
        || *gr_ctx.last_full_update_secs <= 0.0
        || gr_ctx.hud_state.as_ref().is_some_and(|h| h.is_changed())
        || pause.is_changed()
        || config.is_changed()
        || optics.is_changed();
    if !immediate && (now_secs - *gr_ctx.last_full_update_secs) < (1.0 / 30.0) {
        return;
    }
    *gr_ctx.last_full_update_secs = now_secs;
    let Ok((shuttle, rel_state, upos, transform)) = shuttle_query.get_single() else {
        return;
    };
    let Ok(camera) = camera_query.get_single() else {
        return;
    };
    let Ok(window) = windows.get_single() else {
        return;
    };

    let is_cursor_locked = window.cursor_options.grab_mode == CursorGrabMode::Locked;
    let speed = rel_state.velocity.length();

    // 1. Update High-Precision Relativistic Telemetry Text
    for mut text in telemetry_query.iter_mut() {
        let thrust_state = if pause.0 {
            "SIMULATION PAUSED"
        } else if shuttle.landed_body.is_some() {
            "TOUCHDOWN - LANDED ON SURFACE [Space to Lift Off]"
        } else if shuttle.braking_active {
            if shuttle.brake_to_universal {
                "SOLAR RETRO BRAKE [Shift+X]"
            } else {
                "TARGET RETRO BRAKE [X]"
            }
        } else if shuttle.locked_thrust_dir > 0.0 {
            if shuttle.locked_boost {
                "AUTOPILOT: LOCKED IMPULSE BOOST [Ctrl+Shift+Z/L-Click] (Tap to cancel)"
            } else {
                "AUTOPILOT: LOCKED FORWARD CRUISE [Ctrl+Z/L-Click] (Tap to cancel)"
            }
        } else if shuttle.locked_thrust_dir < 0.0 {
            if shuttle.locked_boost {
                "AUTOPILOT: LOCKED REVERSE IMPULSE [Ctrl+Shift+S/R-Click] (Tap to cancel)"
            } else {
                "AUTOPILOT: LOCKED REVERSE CRUISE [Ctrl+S/R-Click] (Tap to cancel)"
            }
        } else if shuttle.boost_active && (shuttle.thruster_forward != 0.0 || shuttle.thruster_strafe.abs() > 0.0 || shuttle.thruster_vertical.abs() > 0.0) {
            "RELATIVISTIC IMPULSE DRIVE"
        } else if shuttle.thruster_forward > 0.0 {
            "MAIN BURN [Z / L-Click]"
        } else if shuttle.thruster_forward < 0.0 {
            "RETRO BURN [S / R-Click]"
        } else if shuttle.thruster_strafe.abs() > 0.0 || shuttle.thruster_vertical.abs() > 0.0 {
            "RCS MANEUVERING"
        } else if rel_state.beta > 0.00001 {
            "RELATIVISTIC COASTING"
        } else {
            "STATIONARY AT REST"
        };

        // Format coordinates (m -> km -> M km -> AU -> ly -> kly)
        let pos_len = upos.0.length();
        let ly_m = crate::navigation::LIGHT_YEAR_METERS;
        let (x_str, y_str, z_str) = if pos_len >= ly_m * 1_000.0 {
            let kly = ly_m * 1_000.0;
            (
                format!("{:>+7.3} kly", upos.0.x / kly),
                format!("{:>+7.3} kly", upos.0.y / kly),
                format!("{:>+7.3} kly", upos.0.z / kly),
            )
        } else if pos_len >= ly_m * 0.1 {
            (
                format!("{:>+7.3} ly", upos.0.x / ly_m),
                format!("{:>+7.3} ly", upos.0.y / ly_m),
                format!("{:>+7.3} ly", upos.0.z / ly_m),
            )
        } else if pos_len >= 149_597_870_700.0 * 0.1 {
            let au = 149_597_870_700.0;
            (
                format!("{:>+7.3} AU", upos.0.x / au),
                format!("{:>+7.3} AU", upos.0.y / au),
                format!("{:>+7.3} AU", upos.0.z / au),
            )
        } else if pos_len >= 10_000_000.0 {
            (
                format!("{:>+7.1}M km", upos.0.x / 1_000_000_000.0),
                format!("{:>+7.1}M km", upos.0.y / 1_000_000_000.0),
                format!("{:>+7.1}M km", upos.0.z / 1_000_000_000.0),
            )
        } else if pos_len > 10000.0 {
            (
                format!("{:>+8.2} km", upos.0.x / 1000.0),
                format!("{:>+8.2} km", upos.0.y / 1000.0),
                format!("{:>+8.2} km", upos.0.z / 1000.0),
            )
        } else {
            (
                format!("{:>+8.1} m", upos.0.x),
                format!("{:>+8.1} m", upos.0.y),
                format!("{:>+8.1} m", upos.0.z),
            )
        };

        // Exact analytical delta to c = c / (gamma^2 * (1 + beta)) — immune to f64 cancellation near c
        let delta_c = exact_delta_to_c(config.c, rel_state.gamma, rel_state.beta);
        let (speed_formatted, speed_km_formatted) = format_speed_near_c(config.c, speed, delta_c);
        let delta_str = format!("Δ to c:   {}", format_delta_to_c(delta_c));

        // Speed line with km/s if in real mode
        let speed_line = if config.c >= 1_000_000.0 {
            format!("SPEED:    {} m/s\n          ({} km/s)", speed_formatted, speed_km_formatted)
        } else {
            format!("SPEED:    {} m/s", speed_formatted)
        };

        let rel_speed_line = {
            let mut line = String::new();
            if nav.target_entity.is_some() {
                let rel_v_formatted = format_number_with_commas_2(nav.relative_speed);
                if nav.relative_speed >= 1_000.0 {
                    line.push_str(&format!("\nTGT REL:   {} m/s ({:.2} km/s)", rel_v_formatted, nav.relative_speed / 1_000.0));
                } else {
                    line.push_str(&format!("\nTGT REL:   {} m/s", rel_v_formatted));
                }
            }

            // Dual / Closest Object Altitude Meter logic:
            let inside_bh_horizon = gr_ctx
                .grav_field
                .as_ref()
                .map_or(false, |gf| gf.inside_event_horizon);
            let zero_alt_tag = if inside_bh_horizon {
                "INSIDE HORIZON"
            } else {
                "0 m [TOUCHDOWN]"
            };
            if shuttle.landed_body.is_some() {
                line.push_str("\nALT (SURF): 0 m [TOUCHDOWN]");
            } else if nav.target_entity.is_some() && nav.closest_body_entity == nav.target_entity {
                // Target is also the closest body: show single unified altitude
                if let Some(alt) = nav.altitude_m {
                    if alt < 1.0 {
                        line.push_str(&format!("\nALT (SURF): {}", zero_alt_tag));
                    } else {
                        line.push_str(&format!("\nALT (SURF): {}", crate::navigation::format_nav_distance(alt)));
                    }
                }
            } else if let (Some(ref c_name), Some(c_alt)) = (&nav.closest_body_name, nav.closest_altitude_m) {
                // Closest body is different from target (e.g. targeting Sun while orbiting Venus):
                if let Some(tgt_alt) = nav.altitude_m {
                    line.push_str(&format!("\nALT (TGT):  {}", crate::navigation::format_nav_distance(tgt_alt)));
                }
                if c_alt < 1.0 {
                    line.push_str(&format!("\nALT ({}): {}", c_name.to_uppercase(), zero_alt_tag));
                } else {
                    line.push_str(&format!("\nALT ({}): {}", c_name.to_uppercase(), crate::navigation::format_nav_distance(c_alt)));
                }
            } else if let Some(alt) = nav.altitude_m {
                if alt < 1.0 {
                    line.push_str(&format!("\nALT (SURF): {}", zero_alt_tag));
                } else {
                    line.push_str(&format!("\nALT (SURF): {}", crate::navigation::format_nav_distance(alt)));
                }
            }
            line
        };

        let ang_deg_s = shuttle.smoothed_angular_speed_deg;
        let ang_rot_s = ang_deg_s / 360.0;
        let ang_str = if pause.0 {
            format!("{:>5.1}°/s ({:.2} rot/s) [FROZEN]", ang_deg_s, ang_rot_s)
        } else {
            format!("{:>5.1}°/s ({:.2} rot/s)", ang_deg_s, ang_rot_s)
        };

        let boost_tag = {
            let b = shuttle.boost_accel_m_s2;
            if b >= 1.0e12 {
                format!("{:.2} Tm/s²", b / 1.0e12)
            } else if b >= 1.0e9 {
                format!("{:.2} Gm/s²", b / 1.0e9)
            } else if b >= 1.0e6 {
                format!("{:.1} Mm/s²", b / 1.0e6)
            } else if b >= 1.0e3 {
                format!("{:.1} km/s²", b / 1.0e3)
            } else {
                format!("{:.0} m/s²", b)
            }
        };

        let accel_str = if pause.0 {
            if shuttle.current_proper_accel > 0.0 {
                format!(
                    "{} [FROZEN • BOOST {}]",
                    format_accel_with_g(shuttle.current_proper_accel),
                    boost_tag
                )
            } else {
                format!("0.00 m/s² (0.00 g) [FROZEN • BOOST {}]", boost_tag)
            }
        } else if shuttle.current_proper_accel <= 0.0 {
            format!("0.00 m/s² (0.00 g) [INERTIAL • BOOST {}]", boost_tag)
        } else {
            format!("{} [BOOST {}]", format_accel_with_g(shuttle.current_proper_accel), boost_tag)
        };

        let grav_mag = shuttle.current_grav_accel;
        let mut grav_str = if shuttle.landed_body.is_some() {
            if grav_mag >= 0.01 {
                format!("{} [SURFACE]", format_accel_with_g(grav_mag))
            } else {
                format!("{:.4} m/s² ({:.4} g) [SURFACE]", grav_mag, grav_mag / 9.80665)
            }
        } else if grav_mag >= 0.01 {
            format_accel_with_g(grav_mag)
        } else {
            "0.00 m/s² [FREE-FALL]".to_string()
        };
        if let Some(ref gf) = gr_ctx.grav_field {
            let rs_str = format_rs_ratio(gf.nearest_r_over_rs);
            if shuttle.gp_singularity_warning {
                grav_str.push_str(&format!(
                    "\nGR FIELD:  r={} r_s • SINGULARITY TIDAL LIMIT [Shift+R Reset]",
                    rs_str
                ));
            } else if gf.inside_event_horizon {
                grav_str.push_str(&format!(
                    "\nGR FIELD:  r={} r_s • EVENT HORIZON CROSSED (v_river={:.0}%c) [Shift+R]",
                    rs_str,
                    gf.escape_vel_beta * 100.0
                ));
            } else if gf.nearest_r_over_rs < 250.0 {
                let v_esc_pct = gf.escape_vel_beta * 100.0;
                let lt_tag = if gf.frame_dragging_beta >= 0.002 {
                    format!(" • LT:{:.1}%c", gf.frame_dragging_beta * 100.0)
                } else {
                    String::new()
                };
                let gyro_deg_s = gf.schiff_total_omega.length().to_degrees();
                let gyro_tag = if gyro_deg_s >= 0.05 {
                    format!(" • GYRO:{:.2}°/s", gyro_deg_s)
                } else if gyro_deg_s >= 0.0005 {
                    format!(" • GYRO:{:.2}°/m", gyro_deg_s * 60.0)
                } else {
                    String::new()
                };
                if gf.tidal_accel_m_s2 >= 0.05 {
                    grav_str.push_str(&format!(
                        "\nGR FIELD:  r={} r_s • v_esc={:.1}%c{}{} • TIDAL: {}",
                        rs_str,
                        v_esc_pct,
                        lt_tag,
                        gyro_tag,
                        format_accel_with_g(gf.tidal_accel_m_s2),
                    ));
                } else {
                    grav_str.push_str(&format!(
                        "\nGR FIELD:  r={} r_s • v_esc={:.1}%c{}{}",
                        rs_str, v_esc_pct, lt_tag, gyro_tag
                    ));
                }
            }
        }

        let sector_label = crate::radar::describe_space_region(upos.0);

        set_text_if_changed(
            &mut text,
            format!(
                "REGION:    {}\n{}{}\n{}\nANGULAR:   {}\nCOORDS:    X: {} | Y: {} | Z: {}\nTHRUST:    {}\nACCEL:     {}\nGRAVITY:   {}",
                sector_label,
                speed_line,
                rel_speed_line,
                delta_str,
                ang_str,
                x_str, y_str, z_str,
                thrust_state,
                accel_str,
                grav_str
            ),
        );
    }

    // 2. Update Flight Assist / Pause Text
    for (mut text, mut color) in flight_mode_query.iter_mut() {
        let (new_text, new_color) = if pause.0 {
            (
                "SIMULATION: [PAUSED - Move Mouse to Orbit Camera • F1 to Resume]".to_string(),
                Color::srgb(1.0, 0.85, 0.1),
            )
        } else if let Some(msg) = gr_ctx.wormhole_cd.as_ref().and_then(|cd| cd.last_portal_message.as_ref()) {
            (msg.clone(), Color::srgb(0.45, 0.92, 1.0))
        } else if shuttle.gp_singularity_warning {
            (
                "⚠ SINGULARITY TIDAL LIMIT REACHED: SPACETIME CURVATURE DIVERGING (Press [Shift+R] to Reset to Terra)".to_string(),
                Color::srgb(1.0, 0.15, 0.15),
            )
        } else if gr_ctx.grav_field.as_ref().map_or(false, |gf| gf.inside_event_horizon) {
            (
                "⚠ EVENT HORIZON CROSSED: INSIDE SCHWARZSCHILD RADIUS (Press [Shift+R] to Reset to Terra)".to_string(),
                Color::srgb(1.0, 0.25, 0.25),
            )
        } else if shuttle.occlusion_warning_timer > 0.0 {
            let obs_name = nav.occluded_by_name.as_deref().unwrap_or("OBSTACLE");
            (
                format!("AUTOPILOT INHIBITED: LINE OF SIGHT BLOCKED BY [{}]! CLEAR OBSTACLE TO ENGAGE", obs_name.to_uppercase()),
                Color::srgb(1.0, 0.40, 0.1),
            )
        } else if shuttle.orbit_warning_timer > 0.0 && !shuttle.orbit_warning_msg.is_empty() {
            (
                format!("ORBIT INSERT INHIBITED: {}", shuttle.orbit_warning_msg),
                Color::srgb(1.0, 0.42, 0.15),
            )
        } else if shuttle.autopilot_mode == crate::flight::AutopilotMode::OrbitInsert {
            let phase_str = match shuttle.autopilot_phase {
                crate::flight::AutopilotPhase::Aligning => "ALIGNING TO ORBITAL BURN",
                crate::flight::AutopilotPhase::Accelerating => "CIRCULARIZING ORBIT BURN",
                _ => "ORBIT INSERTION",
            };
            (
                format!(
                    "AUTOPILOT [ORBIT/J]: {} (Δv {:.1} km/s) [J to disengage]",
                    phase_str,
                    shuttle.orbit_remaining_dv_m_s / 1_000.0
                ),
                Color::srgb(0.32, 0.98, 0.65),
            )
        } else if shuttle.autopilot_mode == crate::flight::AutopilotMode::Hyperdrive {
            let phase_str = match shuttle.autopilot_phase {
                crate::flight::AutopilotPhase::Calculating => "PRE-CALCULATING INTERCEPT",
                crate::flight::AutopilotPhase::PreBraking => "PRE-STOPPING (X-BRAKE)",
                crate::flight::AutopilotPhase::Aligning => "ALIGNING TO VECTOR",
                crate::flight::AutopilotPhase::Accelerating => "WARP PROPULSION (BOOST)",
                crate::flight::AutopilotPhase::Cruising => "RELATIVISTIC CRUISE (COAST)",
                crate::flight::AutopilotPhase::EmergencyBraking => "BRAKING (WARP DROP)",
                crate::flight::AutopilotPhase::TerminalApproach => "FINAL APPROACH",
                crate::flight::AutopilotPhase::Arrived => "ARRIVED (ORBIT INSERTED)",
                _ => "CRUISE",
            };
            (
                format!("AUTOPILOT [WARP/H]: {} [H to disengage]", phase_str),
                Color::srgb(0.92, 0.45, 1.0),
            )
        } else if shuttle.autopilot_mode == crate::flight::AutopilotMode::Lorentz {
            let phase_str = match shuttle.autopilot_phase {
                crate::flight::AutopilotPhase::Calculating => "PRE-CALCULATING INTERCEPT",
                crate::flight::AutopilotPhase::PreBraking => "PRE-STOPPING (X-BRAKE)",
                crate::flight::AutopilotPhase::Aligning => "ALIGNING TO TARGET",
                crate::flight::AutopilotPhase::Accelerating => "PROPULSION ACCEL",
                crate::flight::AutopilotPhase::Flipping => "MIDCOURSE FLIP (180°)",
                crate::flight::AutopilotPhase::Decelerating => {
                    if shuttle.braking_active || shuttle.boost_active {
                        "RETRO-BRAKING BURN"
                    } else {
                        "RETRO-COASTING"
                    }
                }
                crate::flight::AutopilotPhase::TerminalApproach => "FINAL APPROACH",
                crate::flight::AutopilotPhase::Arrived => "ARRIVED (ORBIT INSERTED)",
                _ => "CRUISE",
            };
            (
                format!("AUTOPILOT [LORENTZ/L]: {} [L to disengage]", phase_str),
                Color::srgb(0.25, 0.90, 1.0),
            )
        } else if shuttle.retro_align {
            (
                format!("AUTOPILOT [RETRO AIM/Alt+F]: [TAIL LOCKED ON {} • F stop / Shift+F free-spin]", nav.target_name),
                Color::srgb(1.0, 0.52, 0.25),
            )
        } else if shuttle.force_align {
            (
                format!("AUTOPILOT [FORCE AIM/Ctrl+F]: [LOCKED ON {} • F stop / Shift+F free-spin]", nav.target_name),
                Color::srgb(1.0, 0.84, 0.25),
            )
        } else if shuttle.align_to_target || shuttle.autopilot_mode == crate::flight::AutopilotMode::AlignOnly {
            (
                format!("AUTOPILOT [AIM/F]: [TRACKING {} • F stop / Shift+F free-spin]", nav.target_name),
                Color::srgb(0.2, 0.95, 1.0),
            )
        } else if shuttle.flight_assist {
            let free_str = if camera.is_look_offset() || camera.free_look_active {
                " • [FREE-LOOK ACTIVE]"
            } else {
                ""
            };
            (
                format!("ROTATIONAL SAS: [ACTIVE (W to toggle)]{}", free_str),
                Color::srgb(0.2, 1.0, 0.4),
            )
        } else {
            let free_str = if camera.is_look_offset() || camera.free_look_active {
                " • [FREE-LOOK ACTIVE]"
            } else {
                ""
            };
            (
                format!("ROTATIONAL SAS: [OFF - RAW TUMBLE (W to toggle)]{}", free_str),
                Color::srgb(1.0, 0.6, 0.1),
            )
        };
        set_text_if_changed(&mut text, new_text);
        set_text_color_if_changed(&mut color, new_color);
    }

    // 3. Update Dual Spacetime Clocks & Settings Text
    for mut text in clocks_query.iter_mut() {
        let (yaw, pitch, roll) = transform.rotation.to_euler(EulerRot::YXZ);

        let c_str = if (config.c - REAL_C).abs() < 1.0 {
            "299,792,458 m/s [REAL c]".to_string()
        } else {
            format!("{} m/s [CUSTOM c]", format_number_with_commas_2(config.c))
        };

        let zoom_suffix = if camera.optical_zoom >= 99.95 {
            format!(" [{:.0}× ZOOM]", camera.optical_zoom)
        } else if camera.optical_zoom > 1.01 {
            format!(" [{:.1}× ZOOM]", camera.optical_zoom)
        } else {
            String::new()
        };

        let view_str = match camera.mode {
            CameraViewMode::Cockpit => {
                if camera.is_look_offset() {
                    format!("COCKPIT [LOOK]{}", zoom_suffix)
                } else {
                    format!("COCKPIT [V]{}", zoom_suffix)
                }
            }
            CameraViewMode::Chase => {
                if camera.is_look_offset() {
                    format!("CHASE [ORBIT] ({:.0}m){}", camera.chase_distance, zoom_suffix)
                } else {
                    format!("CHASE [V] ({:.0}m){}", camera.chase_distance, zoom_suffix)
                }
            }
        };

        let cursor_str = if is_cursor_locked {
            format!("LOCKED [Tab] ({:.5})", shuttle.mouse_sensitivity.x)
        } else {
            "FREE".to_string()
        };

        let ship_time = format_timestamp_aligned(rel_state.proper_time);
        let universe_time = format_timestamp_aligned(rel_state.coordinate_time);
        let utc_epoch_str = gr_ctx
            .epoch
            .as_ref()
            .map(|e| crate::ephemeris::format_utc_timestamp(e.simulated_unix_secs(rel_state.coordinate_time)))
            .unwrap_or_else(|| "J2000.0".to_string());

        let detected_hz = monitors
            .get_single()
            .ok()
            .and_then(|m| m.refresh_rate_millihertz)
            .map(|mhz| (mhz as f64 / 1000.0).round() as u32);

        let is_vsync = matches!(
            window.present_mode,
            bevy::window::PresentMode::AutoVsync
                | bevy::window::PresentMode::Fifo
                | bevy::window::PresentMode::FifoRelaxed
        );

        let vsync_str = if is_vsync {
            if let Some(hz) = detected_hz {
                format!("VSYNC: ON [{}Hz] (F2)", hz)
            } else {
                "VSYNC: ON [SYNCED] (F2)".to_string()
            }
        } else {
            "VSYNC: OFF [UNCAPPED] (F2)".to_string()
        };

        let aberr_str = if optics.aberration_enabled { "ON" } else { "OFF" };
        let fwd_doppler = if rel_state.beta > 0.001 {
            let fwd = transform.forward().as_dvec3();
            crate::relativity::relativistic_doppler_factor_from_rapidity(fwd, rel_state.rapidity) as f32
        } else {
            1.0
        };

        let doppler_status = if !optics.doppler_enabled {
            "OFF (F5)".to_string()
        } else if fwd_doppler > 1.05 {
            format!("{:.2}x [BLUE] (F5)", fwd_doppler)
        } else if fwd_doppler < 0.95 {
            format!("{:.2}x [RED] (F5)", fwd_doppler)
        } else {
            "1.00x [REST] (F5)".to_string()
        };

        let time_scale_str = if (config.time_scale - 1.0).abs() < 0.001 {
            "1.00x (F6/F7)".to_string()
        } else if config.time_scale < 1.0 {
            format!("{} [SLOW-MO] (F6/F7/F8)", format_time_scale(config.time_scale))
        } else {
            format!("{} [FAST-FWD] (F6/F7/F8)", format_time_scale(config.time_scale))
        };

        let (grav_gamma, total_gamma, gp_active, inside_eh) = gr_ctx
            .grav_field
            .as_ref()
            .map(|gf| {
                (
                    gf.grav_gamma.max(1.0),
                    gf.total_time_dilation.max(1.0),
                    gf.gp_active,
                    gf.inside_event_horizon,
                )
            })
            .unwrap_or((1.0, rel_state.gamma.max(1.0), false, false));
        let dilation_str = if gp_active {
            if inside_eh {
                format!("{:>8.3} : 1 [GP • GR ∞]", total_gamma)
            } else {
                format!("{:>8.3} : 1 [GP • GR {:.2}×]", total_gamma, grav_gamma)
            }
        } else if grav_gamma > 1.0005 {
            format!(
                "{:>8.3} : 1 [SR {:.2}× • GR {:.2}×]",
                total_gamma, rel_state.gamma, grav_gamma
            )
        } else {
            format!("{:>8.3} : 1", total_gamma)
        };

        set_text_if_changed(
            &mut text,
            format!(
                "FPS: {:>5.1} ({:>4.1} ms) | {}\nSIMULATED UTC:       {}\nSHIP CLOCK (τ):      {}\nUNIVERSE CLOCK (t):  {}\nTIME DILATION (γ):   {}\nTIME SCALE:          {}\nSPEED OF LIGHT (c):  {}\nABERRATION: [{} (F4)] | DOPPLER: {}\nVIEW: {} | MOUSE: {}\nPITCH: {:>+4.0}° | YAW: {:>+4.0}° | ROLL: {:>+4.0}°",
                fps_tracker.smoothed_fps,
                fps_tracker.smoothed_frame_time_ms,
                vsync_str,
                utc_epoch_str,
                ship_time,
                universe_time,
                dilation_str,
                time_scale_str,
                c_str,
                aberr_str,
                doppler_status,
                view_str,
                cursor_str,
                pitch.to_degrees(),
                yaw.to_degrees(),
                roll.to_degrees(),
            ),
        );
    }

    // 4. Update Targeting & Navigation Computer Text
    let nav_inside_bh = gr_ctx
        .grav_field
        .as_ref()
        .map_or(false, |gf| gf.inside_event_horizon);
    for mut text in nav_query.iter_mut() {
        if nav.target_entity.is_some() {
            let dist_str = crate::navigation::format_nav_distance(nav.distance_m);
            let alt_str = if shuttle.landed_body.is_some() && nav.closest_body_entity == nav.target_entity {
                " | ALT: 0 m [TOUCHDOWN]".to_string()
            } else if nav.closest_body_entity == nav.target_entity {
                if let Some(alt) = nav.altitude_m {
                    if alt < 1.0 {
                        if nav_inside_bh {
                            " | [INSIDE HORIZON]".to_string()
                        } else {
                            " | ALT: 0 m [TOUCHDOWN]".to_string()
                        }
                    } else {
                        format!(" | ALT: {}", crate::navigation::format_nav_distance(alt))
                    }
                } else {
                    String::new()
                }
            } else {
                let tgt_part = if let Some(alt) = nav.altitude_m {
                    format!(" | ALT: {}", crate::navigation::format_nav_distance(alt))
                } else {
                    String::new()
                };
                let closest_part = if let (Some(ref c_name), Some(c_alt)) = (&nav.closest_body_name, nav.closest_altitude_m) {
                    if shuttle.landed_body == nav.closest_body_entity {
                        format!("\nPROXIMITY: {} [0 m TOUCHDOWN]", c_name.to_uppercase())
                    } else if c_alt < 1.0 {
                        if nav_inside_bh {
                            format!("\nPROXIMITY: {} [INSIDE HORIZON]", c_name.to_uppercase())
                        } else {
                            format!("\nPROXIMITY: {} [0 m TOUCHDOWN]", c_name.to_uppercase())
                        }
                    } else {
                        format!("\nPROXIMITY: {} (ALT: {})", c_name.to_uppercase(), crate::navigation::format_nav_distance(c_alt))
                    }
                } else {
                    String::new()
                };
                format!("{}{}", tgt_part, closest_part)
            };

            let rel_speed_str = if nav.relative_speed >= 1_000.0 {
                format!("{:.2} km/s", nav.relative_speed / 1_000.0)
            } else {
                format!("{:.1} m/s", nav.relative_speed)
            };
            let tgt_speed_str = if nav.target_speed >= 1_000.0 {
                format!("{:.2} km/s", nav.target_speed / 1_000.0)
            } else {
                format!("{:.1} m/s", nav.target_speed)
            };

            let radial_str = if nav.closing {
                format!("{:+8.1} m/s [CLOSING] | LAT: {:>5.1} m/s", nav.radial_velocity, nav.lateral_velocity)
            } else if nav.radial_velocity.abs() < 1.0 {
                format!("    0.0 m/s [STATIONARY] | LAT: {:>5.1} m/s", nav.lateral_velocity)
            } else {
                format!("{:+8.1} m/s [OPENING] | LAT: {:>5.1} m/s", nav.radial_velocity, nav.lateral_velocity)
            };

            let eta_str = if let Some(eta) = nav.eta_seconds {
                let gamma = (rel_state.gamma as f64).max(1.0);
                let proper_eta = eta / gamma;
                format!(
                    "ETA (t): {:>18} [UNIV]\nETA (τ): {:>18} [SHIP]",
                    crate::navigation::format_eta(eta),
                    crate::navigation::format_eta(proper_eta)
                )
            } else {
                "ETA:     N/A".to_string()
            };

            let temp_str = if let (Some(t_rest), Some(t_perceived)) = (nav.rest_temperature_k, nav.perceived_temperature_k) {
                if (nav.doppler_factor - 1.0).abs() < 0.01 {
                    format!("TEMP:    {:.0} K [REST]", t_rest)
                } else if nav.doppler_factor > 1.0 {
                    format!("TEMP:    {:.0} K -> {:.0} K [{:.2}x BLUE]", t_rest, t_perceived, nav.doppler_factor)
                } else {
                    format!("TEMP:    {:.0} K -> {:.0} K [{:.2}x RED]", t_rest, t_perceived, nav.doppler_factor)
                }
            } else {
                "TEMP:    N/A".to_string()
            };

            let occluded_str = if let Some(ref obs) = nav.occluded_by_name {
                format!("\nWARN:    LINE OF SIGHT BLOCKED BY [{}]", obs.to_uppercase())
            } else {
                String::new()
            };

            set_text_if_changed(
                &mut text,
                format!(
                    "RANGE:   {} (BRG: {:>+4.0}°){}\nREL SPD: {:<14} | TGT: {}\nRADIAL:  {}\n{}\n{}{}",
                    dist_str,
                    nav.bearing_deg,
                    alt_str,
                    rel_speed_str,
                    tgt_speed_str,
                    radial_str,
                    temp_str,
                    eta_str,
                    occluded_str
                ),
            );
        } else {
            let proximity_str = if let (Some(ref c_name), Some(c_alt)) = (&nav.closest_body_name, nav.closest_altitude_m) {
                if c_alt < 1.0 {
                    format!("PROXIMITY: {} [0 m TOUCHDOWN]\n", c_name.to_uppercase())
                } else {
                    format!("PROXIMITY: {} (ALT: {})\n", c_name.to_uppercase(), crate::navigation::format_nav_distance(c_alt))
                }
            } else {
                String::new()
            };
            set_text_if_changed(
                &mut text,
                format!("{}RANGE:  N/A\nRADIAL: N/A\n[T Cycle • Y Nearest • F Aim • H Warp • L Lorentz • G Clear]", proximity_str),
            );
        }
    }

    // 4b. Update Rolling Header Target Lock Label
    for mut text in nav_lock_query.iter_mut() {
        let new_lock = if nav.target_entity.is_some() {
            format!("LOCK:  {} [{}]", nav.target_name, nav.target_class)
        } else {
            "LOCK:  [NO TARGET]".to_string()
        };
        set_text_if_changed(&mut text, new_lock);
    }
}

/// Relative spatial alignment of the relativistic searchlight beam relative to the observer's gaze.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelativisticBeamAlignment {
    /// In forward line of sight (searchlight beam ahead)
    Forward { off_center_deg: f64 },
    /// In rear line of sight (searchlight beam behind, forward view is expansion void)
    Aft { off_center_deg: f64 },
    /// Lateral / drifting flight (searchlight beam on flank)
    Lateral { angle_deg: f64, flank: &'static str },
}

/// Computes the spatial alignment and angle of the relativistic aberration searchlight beam
/// relative to the observer camera's forward, right, and up axes.
pub fn calculate_relativistic_beam_alignment(
    cam_forward: DVec3,
    cam_right: DVec3,
    cam_up: DVec3,
    velocity: DVec3,
    beta: f64,
) -> RelativisticBeamAlignment {
    if beta < 0.005 || velocity.length_squared() < 1e-8 {
        return RelativisticBeamAlignment::Forward { off_center_deg: 0.0 };
    }
    let v_dir = velocity.normalize();
    let cos_look = cam_forward.dot(v_dir).clamp(-1.0, 1.0);
    let look_angle_deg = cos_look.acos().to_degrees();

    if look_angle_deg <= 45.0 {
        RelativisticBeamAlignment::Forward {
            off_center_deg: look_angle_deg,
        }
    } else if look_angle_deg >= 135.0 {
        RelativisticBeamAlignment::Aft {
            off_center_deg: look_angle_deg,
        }
    } else {
        let lat_dot = cam_right.dot(v_dir);
        let vert_dot = cam_up.dot(v_dir);
        let flank = if lat_dot.abs() >= vert_dot.abs() {
            if lat_dot > 0.0 {
                "STBD"
            } else {
                "PORT"
            }
        } else if vert_dot > 0.0 {
            "DORSAL"
        } else {
            "VENTRAL"
        };
        RelativisticBeamAlignment::Lateral {
            angle_deg: look_angle_deg,
            flank,
        }
    }
}

/// Real-time updates for Relativistic Avionics HUD telemetry:
/// 1. Dynamic Beta (v/c) tape gauge with multi-stage color transitions & 95%+ pulse
/// 2. Logarithmic Lorentz gamma meter and visual dilation alert badge
/// 3. Direction-aware Relativistic Aberration searchlight cone aperture & cosmic void indicator
pub fn update_relativistic_gauges_system(
    time: Res<Time>,
    hud_state: Option<Res<HudDisplayState>>,
    mut last_gauge_secs: Local<f64>,
    shuttle_query: Query<&RelativisticState, With<Shuttle>>,
    camera_query: Query<&Transform, With<SpaceCamera>>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    mut beta_tape_query: Query<
        (&mut Node, &mut BackgroundColor),
        (
            With<BetaTapeFill>,
            Without<GammaTapeFill>,
            Without<AberrationConeFill>,
            Without<GammaAlertBadge>,
        ),
    >,
    mut beta_text_query: Query<
        (&mut Text, &mut TextColor),
        (
            With<BetaTapeText>,
            Without<TelemetryText>,
            Without<FlightModeText>,
            Without<SpacetimeClocksText>,
            Without<NavTelemetryText>,
            Without<NavTargetLockNameText>,
            Without<CrosshairHoverText>,
            Without<GammaAlertText>,
            Without<AberrationConeText>,
            Without<VisorStatusText>,
            Without<SettingsOverlayTelemetryText>,
        ),
    >,
    mut gamma_tape_query: Query<
        (&mut Node, &mut BackgroundColor),
        (
            With<GammaTapeFill>,
            Without<BetaTapeFill>,
            Without<AberrationConeFill>,
            Without<GammaAlertBadge>,
        ),
    >,
    mut gamma_badge_query: Query<
        (&mut BackgroundColor, &mut BorderColor),
        (
            With<GammaAlertBadge>,
            Without<BetaTapeFill>,
            Without<GammaTapeFill>,
            Without<AberrationConeFill>,
        ),
    >,
    mut gamma_alert_text_query: Query<
        (&mut Text, &mut TextColor),
        (
            With<GammaAlertText>,
            Without<TelemetryText>,
            Without<FlightModeText>,
            Without<SpacetimeClocksText>,
            Without<NavTelemetryText>,
            Without<NavTargetLockNameText>,
            Without<CrosshairHoverText>,
            Without<BetaTapeText>,
            Without<AberrationConeText>,
            Without<VisorStatusText>,
            Without<SettingsOverlayTelemetryText>,
        ),
    >,
    mut cone_fill_query: Query<
        (&mut Node, &mut BackgroundColor),
        (
            With<AberrationConeFill>,
            Without<BetaTapeFill>,
            Without<GammaTapeFill>,
            Without<GammaAlertBadge>,
        ),
    >,
    mut cone_text_query: Query<
        (&mut Text, &mut TextColor),
        (
            With<AberrationConeText>,
            Without<TelemetryText>,
            Without<FlightModeText>,
            Without<SpacetimeClocksText>,
            Without<NavTelemetryText>,
            Without<NavTargetLockNameText>,
            Without<CrosshairHoverText>,
            Without<BetaTapeText>,
            Without<GammaAlertText>,
            Without<VisorStatusText>,
            Without<SettingsOverlayTelemetryText>,
        ),
    >,
) {
    // Skip ALL hidden Full-HUD gauge node/text mutations in Minimal & Hidden HUD modes.
    if hud_state
        .as_ref()
        .is_some_and(|h| h.mode != HudDisplayMode::Full)
    {
        return;
    }
    let now_secs = time.elapsed_secs_f64();
    let immediate = now_secs == 0.0
        || *last_gauge_secs <= 0.0
        || hud_state.as_ref().is_some_and(|h| h.is_changed())
        || optics.is_changed();
    if !immediate && (now_secs - *last_gauge_secs) < (1.0 / 30.0) {
        return;
    }
    *last_gauge_secs = now_secs;

    let Ok(rel_state) = shuttle_query.get_single() else {
        return;
    };

    let beta = rel_state.beta.clamp(0.0, 0.999999);
    let beta_pct = (beta * 100.0) as f32;

    // 1. Beta Velocity Progress Bar & Dynamic Color Transitions
    let beta_bar_col = if beta < 0.50 {
        let t = (beta / 0.50) as f32;
        Color::srgb(0.2 + 0.3 * t, 0.75 - 0.05 * t, 1.0 - 0.2 * t)
    } else if beta < 0.85 {
        let t = ((beta - 0.50) / 0.35) as f32;
        Color::srgb(0.5 + 0.5 * t, 0.7 - 0.3 * t, 0.8 - 0.7 * t)
    } else {
        let pulse = if beta >= 0.95 {
            (time.elapsed_secs() * 8.0).sin().abs() * 0.25
        } else {
            0.0
        };
        Color::srgb(1.0, 0.15 + pulse * 0.3, 0.2 + pulse * 0.2)
    };
    let beta_pct_q = (beta_pct * 20.0).round() * 0.05;
    for (mut node, mut bg) in beta_tape_query.iter_mut() {
        set_node_width_if_changed(&mut node, Val::Percent(beta_pct_q));
        bg.set_if_neq(BackgroundColor(beta_bar_col));
    }

    // 2. Beta Numeric Tape Text
    let beta_text_col = if beta < 0.50 {
        Color::srgb(0.3, 0.85, 1.0)
    } else if beta < 0.85 {
        Color::srgb(1.0, 0.75, 0.2)
    } else {
        Color::srgb(1.0, 0.3, 0.35)
    };
    for (mut text, mut color) in beta_text_query.iter_mut() {
        set_text_if_changed(&mut text, format_beta_tape_readout(beta, rel_state.gamma));
        set_text_color_if_changed(&mut color, beta_text_col);
    }

    // 3. Lorentz Gamma Meter Bar (Logarithmic progression up to 16x+)
    let gamma = rel_state.gamma;
    let gamma_log = if gamma > 1.0 { (gamma - 1.0).log2() } else { 0.0 };
    let gamma_pct = ((((gamma_log / 4.0).clamp(0.0, 1.0) * 100.0) as f32) * 20.0).round() * 0.05;
    let gamma_bar_col = if gamma < 1.25 {
        Color::srgb(0.25, 0.85, 0.45)
    } else if gamma < 2.50 {
        Color::srgb(0.2, 0.80, 1.0)
    } else if gamma < 5.00 {
        Color::srgb(1.0, 0.70, 0.15)
    } else {
        Color::srgb(1.0, 0.20, 0.30)
    };
    for (mut node, mut bg) in gamma_tape_query.iter_mut() {
        set_node_width_if_changed(&mut node, Val::Percent(gamma_pct));
        bg.set_if_neq(BackgroundColor(gamma_bar_col));
    }

    // 4. Lorentz Gamma Alert Badge Container
    let (badge_bg, badge_border) = if gamma < 1.10 {
        (Color::srgba(0.02, 0.08, 0.04, 0.85), Color::srgba(0.2, 0.8, 0.4, 0.6))
    } else if gamma < 2.00 {
        (Color::srgba(0.02, 0.06, 0.12, 0.85), Color::srgba(0.2, 0.6, 1.0, 0.7))
    } else if gamma < 5.00 {
        (Color::srgba(0.12, 0.08, 0.02, 0.85), Color::srgba(1.0, 0.7, 0.2, 0.8))
    } else if gamma < 10.00 {
        (Color::srgba(0.15, 0.04, 0.02, 0.90), Color::srgba(1.0, 0.4, 0.1, 0.9))
    } else if (time.elapsed_secs() * 10.0).sin().abs() > 0.5 {
        (Color::srgba(0.35, 0.05, 0.05, 0.95), Color::srgb(1.0, 0.2, 0.2))
    } else {
        (Color::srgba(0.20, 0.02, 0.02, 0.90), Color::srgba(0.9, 0.1, 0.1, 0.8))
    };
    for (mut bg, mut border) in gamma_badge_query.iter_mut() {
        bg.set_if_neq(BackgroundColor(badge_bg));
        border.set_if_neq(BorderColor(badge_border));
    }

    // 5. Lorentz Gamma Alert Badge Text
    for (mut text, mut color) in gamma_alert_text_query.iter_mut() {
        let (new_txt, new_col) = if gamma < 1.10 {
            (format!("γ: {:>5.3}× [REST]", gamma), Color::srgb(0.3, 0.9, 0.5))
        } else if gamma < 2.00 {
            (format!("γ: {:>5.3}× [MODERATE DILATION]", gamma), Color::srgb(0.2, 0.85, 1.0))
        } else if gamma < 5.00 {
            (format!("γ: {:>5.2}× [HIGH DILATION >2×]", gamma), Color::srgb(1.0, 0.75, 0.2))
        } else if gamma < 10.00 {
            (format!("γ: {:>5.2}× [CRITICAL DILATION >5×]", gamma), Color::srgb(1.0, 0.45, 0.1))
        } else {
            (format!("γ: {:>5.1}× [TEMPORAL ANOMALY >10×]", gamma), Color::srgb(1.0, 0.2, 0.3))
        };
        set_text_if_changed(&mut text, new_txt);
        set_text_color_if_changed(&mut color, new_col);
    }

    // 6. Direction-Aware Relativistic Aberration Searchlight & Aperture
    let (cam_fwd, cam_right, cam_up) = if let Some(cam_tf) = camera_query.iter().next() {
        (
            cam_tf.forward().as_dvec3(),
            cam_tf.right().as_dvec3(),
            cam_tf.up().as_dvec3(),
        )
    } else {
        (DVec3::NEG_Z, DVec3::X, DVec3::Y)
    };

    let beam_alignment = calculate_relativistic_beam_alignment(
        cam_fwd,
        cam_right,
        cam_up,
        rel_state.velocity,
        beta,
    );

    let zeta = rel_state.rapidity.length();
    let total_cone_deg = exact_aberration_cone_deg(zeta);
    let cone_deg_str = format_aberration_cone_deg(total_cone_deg);

    let (cone_w, cone_bg) = if !optics.aberration_enabled {
        (Val::Percent(100.0), Color::srgba(0.25, 0.35, 0.45, 0.5))
    } else if beta < 0.005 {
        (Val::Percent(100.0), Color::srgb(0.2, 0.75, 1.0))
    } else {
        match beam_alignment {
            RelativisticBeamAlignment::Forward { .. } => {
                let aperture_pct = ((((total_cone_deg / 180.0).clamp(0.02, 1.0) * 100.0) as f32) * 20.0).round() * 0.05;
                let col = if total_cone_deg > 120.0 {
                    Color::srgb(0.2, 0.75, 1.0)
                } else if total_cone_deg > 60.0 {
                    Color::srgb(1.0, 0.7, 0.2)
                } else {
                    Color::srgb(0.85, 0.25, 1.0)
                };
                (Val::Percent(aperture_pct), col)
            }
            RelativisticBeamAlignment::Aft { .. } => (Val::Percent(100.0), Color::srgb(0.95, 0.2, 0.35)),
            RelativisticBeamAlignment::Lateral { .. } => {
                let aperture_pct = ((((total_cone_deg / 180.0).clamp(0.02, 1.0) * 100.0) as f32) * 20.0).round() * 0.05;
                (Val::Percent(aperture_pct), Color::srgb(1.0, 0.65, 0.15))
            }
        }
    };
    for (mut node, mut bg) in cone_fill_query.iter_mut() {
        set_node_width_if_changed(&mut node, cone_w);
        bg.set_if_neq(BackgroundColor(cone_bg));
    }

    // 7. Relativistic Aberration Cone Text Readout
    for (mut text, mut color) in cone_text_query.iter_mut() {
        let (new_txt, new_col) = if !optics.aberration_enabled {
            (
                "ABERRATION: [DISABLED (F4 to toggle)]".to_string(),
                Color::srgba(0.6, 0.7, 0.8, 0.6),
            )
        } else if beta < 0.005 {
            (
                "ABERRATION: 180.0° [REST FRAME - WIDE VIEW]".to_string(),
                Color::srgb(0.3, 0.85, 1.0),
            )
        } else {
            match beam_alignment {
                RelativisticBeamAlignment::Forward { off_center_deg } => {
                    if off_center_deg <= 15.0 {
                        if total_cone_deg > 120.0 {
                            (format!("ABERRATION: {} [FWD SEARCHLIGHT - IN FOV]", cone_deg_str), Color::srgb(0.3, 0.85, 1.0))
                        } else if total_cone_deg > 60.0 {
                            (format!("ABERRATION: {} [FWD SEARCHLIGHT - COMPRESSION]", cone_deg_str), Color::srgb(1.0, 0.75, 0.2))
                        } else {
                            (format!("ABERRATION: {} [FWD SEARCHLIGHT - BEAM]", cone_deg_str), Color::srgb(0.9, 0.35, 1.0))
                        }
                    } else {
                        (format!("ABERRATION: {} [FWD SEARCHLIGHT - {:>2.0}° OFF-AXIS]", cone_deg_str, off_center_deg), Color::srgb(0.35, 0.85, 1.0))
                    }
                }
                RelativisticBeamAlignment::Aft { .. } => (
                    format!("ABERRATION: {} [AFT BEAM - FORWARD EXPANSION VOID]", cone_deg_str),
                    Color::srgb(1.0, 0.3, 0.45),
                ),
                RelativisticBeamAlignment::Lateral { angle_deg, flank } => (
                    format!("ABERRATION: {} [DRIFT: {:>2.0}° {}]", cone_deg_str, angle_deg, flank),
                    Color::srgb(1.0, 0.75, 0.2),
                ),
            }
        };
        set_text_if_changed(&mut text, new_txt);
        set_text_color_if_changed(&mut color, new_col);
    }
}

/// Real-time updates for Canopy Visor HUD badge and full-screen overlay tint
pub fn canopy_visor_ui_system(
    visor: Res<crate::celestial::CanopyVisorState>,
    mut initialized: Local<bool>,
    mut text_query: Query<(&mut Text, &mut TextColor), With<VisorStatusText>>,
    mut overlay_query: Query<&mut BackgroundColor, With<VisorScreenOverlay>>,
) {
    if *initialized && !visor.is_changed() {
        return;
    }
    *initialized = true;

    let label = format!("CANOPY VISOR: [{} (K to cycle)]", visor.mode.label());
    let text_col = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => Color::srgb(0.3, 0.85, 1.0),
        crate::celestial::CanopyVisorMode::Polarized => Color::srgb(1.0, 0.75, 0.2),
        crate::celestial::CanopyVisorMode::SolarFilter => Color::srgb(1.0, 0.45, 0.2),
    };
    for (mut text, mut color) in text_query.iter_mut() {
        set_text_if_changed(&mut text, label.clone());
        set_text_color_if_changed(&mut color, text_col);
    }

    let overlay_col = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => Color::NONE,
        crate::celestial::CanopyVisorMode::Polarized => Color::srgba(0.01, 0.02, 0.05, 0.16),
        crate::celestial::CanopyVisorMode::SolarFilter => Color::srgba(0.12, 0.04, 0.01, 0.22),
    };
    for mut bg in overlay_query.iter_mut() {
        bg.set_if_neq(BackgroundColor(overlay_col));
    }
}

/// Real-time updates for Bow Floodlights / Searchlights HUD status line in Full HUD mode
pub fn ship_flashlight_ui_system(
    flashlight: Res<crate::world::ShipFlashlightState>,
    mut initialized: Local<bool>,
    mut text_query: Query<(&mut Text, &mut TextColor), With<FlashlightStatusText>>,
) {
    if *initialized && !flashlight.is_changed() {
        return;
    }
    *initialized = true;

    let label = format!("BOW FLOODLIGHTS: [{} (B to cycle)]", flashlight.mode.label());
    let text_col = match flashlight.mode {
        crate::world::FlashlightMode::Off => Color::srgba(0.55, 0.70, 0.85, 0.85),
        crate::world::FlashlightMode::Flood => Color::srgb(0.45, 0.95, 1.0),
        crate::world::FlashlightMode::HighBeam => Color::srgb(1.0, 0.95, 0.55),
    };
    for (mut text, mut color) in text_query.iter_mut() {
        set_text_if_changed(&mut text, label.clone());
        set_text_color_if_changed(&mut color, text_col);
    }
}


/// Tight pixel radius around a close-range Black Hole's apparent center (`r = 0`) that switches
/// crosshair hover readout from the Black Hole / accretion disk to `>> <NAME> SINGULARITY <<`.
const SINGULARITY_HOVER_CORE_PX: f32 = 24.0;

/// Computes the screen-space hover radius (pixels) for a Black Hole from its true visual
/// accretion disk or Event Horizon shadow — NOT its inflated ray-tracing bounding envelope.
fn black_hole_hover_radius_px(
    true_dist_m: f64,
    r_s: f64,
    accretion_outer_m: f64,
    half_fov_rad: f32,
    window_height: f32,
) -> f32 {
    // Outside the visible accretion torus, match the glowing disk edge (~0.88 * accretion_outer_m)
    // or the 2.6 r_s photon-capture shadow for bare black holes (e.g., Gaia BH1).
    // Once inside the outer disk, shrink hover radius to the Event Horizon shadow (2.6 r_s)
    // so the whole starfield doesn't falsely show the Black Hole label.
    let visible_disk_m = if accretion_outer_m > 0.0 {
        (accretion_outer_m * 0.88).max(2.6 * r_s)
    } else {
        2.6 * r_s
    };
    let visual_r_m = if true_dist_m > visible_disk_m * 1.05 {
        visible_disk_m
    } else {
        2.6 * r_s
    };
    let tan_half_fov = half_fov_rad.clamp(1e-4, 1.45).tan().max(1e-4);
    let pixel_radius = if true_dist_m > visual_r_m * 1.02 {
        let ang_r = (visual_r_m / true_dist_m).clamp(0.0, 0.999).asin() as f32;
        ((ang_r.tan() / tan_half_fov) * (window_height * 0.5)).min(window_height * 0.48)
    } else {
        // Very close to / inside the Event Horizon shadow: cap cleanly to central horizon view
        window_height * 0.38
    };
    (pixel_radius + 18.0).max(42.0)
}

/// Dynamically manages flight crosshair visibility and identifies any navigation object under the crosshair
pub fn crosshair_hover_system(
    camera_query: Query<(&Camera, &Transform, &SpaceCamera, Option<&Projection>)>,
    pause: Res<SimulationPause>,
    hud_state: Option<Res<HudDisplayState>>,
    nav: Option<Res<crate::navigation::NavigationComputer>>,
    config: Option<Res<RelativisticConfig>>,
    time: Option<Res<Time>>,
    mut last_scan_secs: Local<f64>,
    windows: Query<&Window, With<PrimaryWindow>>,
    shuttle_query: Query<(&UniversalPosition, &Shuttle), With<Shuttle>>,
    targets_query: Query<(
        Entity,
        &crate::celestial::NavTarget,
        &UniversalPosition,
        &Transform,
        Option<&crate::raytrace::GravitatingCompactObject>,
        Option<&crate::celestial::CelestialBody>,
    )>,
    mut crosshair_query: Query<&mut Node, With<FlightCrosshairUi>>,
    mut hover_text_query: Query<&mut Text, With<CrosshairHoverText>>,
) {
    let Ok((camera, cam_tf, space_cam, proj_opt)) = camera_query.get_single() else {
        return;
    };
    let cam_global = GlobalTransform::from(*cam_tf);
    let Ok(mut crosshair_node) = crosshair_query.get_single_mut() else {
        return;
    };
    let Ok(mut hover_text) = hover_text_query.get_single_mut() else {
        return;
    };

    if hud_state.as_ref().map_or(false, |h| h.mode == HudDisplayMode::Hidden) {
        if crosshair_node.as_ref().display != Display::None {
            crosshair_node.display = Display::None;
        }
        clear_text_if_nonempty(&mut hover_text);
        return;
    }

    let is_cockpit = space_cam.mode == CameraViewMode::Cockpit;
    let is_freelook = space_cam.free_look_active
        || space_cam.is_look_offset()
        || pause.0;

    // Crosshair is active in first-person (cockpit) or during active free-look / pause
    let show_crosshair = is_cockpit || is_freelook;

    if !show_crosshair {
        if crosshair_node.as_ref().display != Display::None {
            crosshair_node.display = Display::None;
        }
        clear_text_if_nonempty(&mut hover_text);
        return;
    }

    if crosshair_node.as_ref().display != Display::Flex {
        crosshair_node.display = Display::Flex;
    }

    // Throttle the 40-body world_to_viewport hover scan to 30 Hz (imperceptible latency, saves CPU)
    let now_secs = time.as_ref().map_or(0.0, |t| t.elapsed_secs_f64());
    if now_secs > 0.0 && *last_scan_secs > 0.0 && (now_secs - *last_scan_secs) < (1.0 / 30.0) {
        return;
    }
    *last_scan_secs = now_secs;

    let Ok(window) = windows.get_single() else {
        return;
    };
    let Ok((shuttle_upos, shuttle)) = shuttle_query.get_single() else {
        return;
    };
    let c_now = config
        .as_ref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);

    let screen_center = Vec2::new(window.width() * 0.5, window.height() * 0.5);
    let half_fov_rad = match proj_opt {
        Some(Projection::Perspective(p)) => (p.fov * 0.5).clamp(1e-4, 1.45),
        _ => (60.0_f32.to_radians() / space_cam.optical_zoom.max(0.1)) * 0.5,
    };
    let cam_forward = cam_global.forward().normalize();
    let cam_pos = cam_global.translation();

    // (entity, name, true_dist_m, Option<(r_over_rs, is_singularity_core)>)
    let mut closest_target: Option<(Entity, &str, f64, Option<(f64, bool)>)> = None;
    let mut min_pixel_dist = f32::MAX;

    for (ent, target, target_upos, target_tf, compact_opt, body_opt) in targets_query.iter() {
        let rel_f64 = target_tf.translation.as_dvec3() - cam_pos.as_dvec3();
        let dist_render = rel_f64.length();
        if dist_render < 0.1 {
            continue;
        }

        let dir = (rel_f64 / dist_render).as_vec3();
        if cam_forward.dot(dir) <= 0.0 {
            // Behind camera
            continue;
        }

        let proj_pt = if dist_render > 100_000.0 {
            cam_pos + dir * 100_000.0
        } else {
            target_tf.translation
        };

        if let Ok(viewport_pos) = camera.world_to_viewport(&cam_global, proj_pt) {
            let pixel_dist = (viewport_pos - screen_center).length();

            let true_dist = crate::coords::relative_pos_compensated(
                target_upos.0,
                shuttle_upos.0,
                shuttle.position_residual,
            )
            .length();
            let bh_info = compact_opt.and_then(|co| {
                let r_s = co.schwarzschild_radius_m(c_now);
                let r_phys = body_opt.map(|b| b.physical_radius).unwrap_or(11_500.0);
                let is_bh = co.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= r_phys;
                if is_bh && r_s > 1.0 {
                    Some((r_s, co.accretion_outer_m, true_dist / r_s))
                } else {
                    None
                }
            });

            // Compute target's apparent pixel size + hover bracket
            let hover_tolerance = if let Some((r_s, acc_outer, _)) = bh_info {
                black_hole_hover_radius_px(
                    true_dist,
                    r_s,
                    acc_outer,
                    half_fov_rad,
                    window.height(),
                )
            } else {
                let render_radius = target_tf.scale.x;
                let ang_radius = ((render_radius as f64) / dist_render).clamp(0.0, 1.5) as f32;
                let pixel_radius = ang_radius * (window.height() / 1.05);
                (pixel_radius + 36.0).max(42.0)
            };

            if pixel_dist <= hover_tolerance && pixel_dist < min_pixel_dist {
                min_pixel_dist = pixel_dist;
                let bh_hover = bh_info.map(|(_, _, r_u)| {
                    (r_u, r_u <= 30.0 && pixel_dist <= SINGULARITY_HOVER_CORE_PX)
                });
                closest_target = Some((ent, target.name, true_dist, bh_hover));
            }
        }
    }

    let locked_entity = nav.as_ref().and_then(|n| n.target_entity);
    if let Some((ent, name, dist, bh_hover_opt)) = closest_target {
        // Suppress duplicate crosshair label when hovering over the already-locked target
        // (Target Lock HUD already displays its name and live telemetry).
        if locked_entity == Some(ent) {
            clear_text_if_nonempty(&mut hover_text);
        } else if let Some((r_u, is_singularity_core)) = bh_hover_opt.filter(|&(ru, _)| ru <= 30.0) {
            let dist_str = crate::navigation::format_nav_distance(dist);
            let rs_str = format_rs_ratio(r_u);
            let status = if r_u <= 1.0 {
                format!("INSIDE HORIZON • r={} r_s", rs_str)
            } else {
                format!("{} • r={} r_s", dist_str, rs_str)
            };
            if is_singularity_core {
                set_text_if_changed(
                    &mut hover_text,
                    format!(">> {} SINGULARITY <<\n[{}]", name.to_uppercase(), status),
                );
            } else {
                set_text_if_changed(
                    &mut hover_text,
                    format!(">> {} <<\n[{}]", name.to_uppercase(), status),
                );
            }
        } else {
            let dist_str = crate::navigation::format_nav_distance(dist);
            set_text_if_changed(
                &mut hover_text,
                format!(">> {} <<\n[{}]", name.to_uppercase(), dist_str),
            );
        }
    } else {
        clear_text_if_nonempty(&mut hover_text);
    }
}

#[cfg(test)]
mod hover_tests {
    use super::*;

    #[test]
    fn test_black_hole_hover_radius_matches_visible_disk_and_separates_singularity_core() {
        let r_s = 12.69e9;
        let acc_outer = 12.0 * r_s;
        let half_fov = 30.0_f32.to_radians();
        let win_h = 1050.0;

        // At r = 21 r_s (exact scenario from Screenshot_20270101_184710):
        // Hover tolerance must stay tightly bounded to the glowing accretion disk (~520 px),
        // NOT the inflated 25 r_s raytracing bounding envelope (~1200 px)!
        let tol_21 = black_hole_hover_radius_px(21.0 * r_s, r_s, acc_outer, half_fov, win_h);
        assert!(
            tol_21 < 600.0 && tol_21 > 200.0,
            "At 21 r_s, Sgr A* hover radius must match visible accretion disk (~500px), got {:.1}px",
            tol_21
        );
        // Empty starfield ~900 px away from Sgr A* center must NOT trigger hover
        assert!(900.0 > tol_21);
        // Singularity core label must only trigger tightly around the center pinpoint (<= 24 px)
        assert!(SINGULARITY_HOVER_CORE_PX <= 28.0 && SINGULARITY_HOVER_CORE_PX >= 16.0);

        // Bare Black Hole (Gaia BH1, accretion_outer = 0): hover matches 2.6 r_s shadow (~135 px at 21 r_s)
        let tol_bare = black_hole_hover_radius_px(21.0 * r_s, r_s, 0.0, half_fov, win_h);
        assert!(
            tol_bare < 200.0 && tol_bare > 80.0,
            "Bare Black Hole at 21 r_s must hover only over its 2.6 r_s shadow, got {:.1}px",
            tol_bare
        );
    }
}

