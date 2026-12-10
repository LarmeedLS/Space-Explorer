use bevy::asset::LoadState;
use bevy::prelude::*;

use super::{
    LoadingPercentageText, LoadingProgressBarFill, LoadingScreenPanel, LoadingScreenRoot,
    LoadingScreenText, LoadingStatusText, StartupCreditsToast, StartupLoadingTracker,
};

/// Smoothly fades out and despawns the startup credits toast after its display duration
pub fn fade_startup_credits_toast_system(
    time: Res<Time>,
    loading_tracker: Option<Res<StartupLoadingTracker>>,
    mut commands: Commands,
    mut query: Query<(Entity, &mut StartupCreditsToast, &mut BackgroundColor, &mut BorderColor)>,
) {
    if loading_tracker.as_ref().map_or(false, |t| !t.is_loaded) {
        return; // Hold countdown until the loading screen finishes and fades out
    }
    let dt = time.delta_secs();
    for (entity, mut toast, mut bg, mut border) in query.iter_mut() {
        toast.time_remaining -= dt;
        if toast.time_remaining <= 0.0 {
            commands.entity(entity).despawn_recursive();
        } else if toast.time_remaining < 3.0 {
            let alpha = (toast.time_remaining / 3.0).clamp(0.0, 1.0);
            bg.0 = Color::srgba(0.01, 0.03, 0.07, 0.90 * alpha);
            border.0 = Color::srgba(0.25, 0.75, 1.0, 0.50 * alpha);
        }
    }
}

/// Spawns the fullscreen cinematic loading screen overlay at startup
pub fn setup_loading_screen(mut commands: Commands, asset_server: Res<AssetServer>) {
    let font_sans = asset_server.load("fonts/DejaVuSans.ttf");
    let font_mono = asset_server.load("fonts/DejaVuSansMono.ttf");

    commands.spawn((
        LoadingScreenRoot,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.006, 0.010, 0.020, 1.0)),
        GlobalZIndex(9999),
    )).with_children(|root| {
        root.spawn((
            LoadingScreenPanel,
            Node {
                width: Val::Px(620.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(22.0)),
                row_gap: Val::Px(12.0),
                border: UiRect::all(Val::Px(1.5)),
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::srgba(0.010, 0.020, 0.040, 0.98)),
            BorderColor(Color::srgba(0.25, 0.75, 1.0, 0.70)),
        )).with_children(|panel| {
            // Simulator Title
            panel.spawn((
                LoadingScreenText,
                Text::new("RELATIVISTIC SPACE SIMULATOR"),
                TextFont {
                    font: font_sans.clone(),
                    font_size: 16.5,
                    ..default()
                },
                TextColor(Color::srgb(0.35, 0.88, 1.0)),
            ));

            // Subtitle
            panel.spawn((
                LoadingScreenText,
                Text::new("ORBITAL DEPLOYMENT & TELEMETRY INITIALIZATION"),
                TextFont {
                    font: font_mono.clone(),
                    font_size: 10.5,
                    ..default()
                },
                TextColor(Color::srgb(0.55, 0.72, 0.90)),
            ));

            // Mission info box
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(Val::Px(10.0)),
                    row_gap: Val::Px(4.0),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.005, 0.012, 0.025, 0.85)),
                BorderColor(Color::srgba(0.20, 0.50, 0.80, 0.40)),
            )).with_children(|info| {
                info.spawn((
                    LoadingScreenText,
                    Text::new("VESSEL: FEDERAL CORVETTE [TRUE SCALE 168M]"),
                    TextFont { font: font_mono.clone(), font_size: 9.5, ..default() },
                    TextColor(Color::srgb(0.35, 0.80, 0.95)),
                ));
                info.spawn((
                    LoadingScreenText,
                    Text::new("LOCATION: LOW EARTH ORBIT (3,500 KM ALTITUDE)"),
                    TextFont { font: font_mono.clone(), font_size: 9.5, ..default() },
                    TextColor(Color::srgb(0.35, 0.80, 0.95)),
                ));
                info.spawn((
                    LoadingScreenText,
                    Text::new("SYSTEMS: RELATIVISTIC ABERRATION & LORENTZ ENGINE READY"),
                    TextFont { font: font_mono.clone(), font_size: 9.5, ..default() },
                    TextColor(Color::srgb(0.40, 0.90, 0.65)),
                ));
            });

            // Progress Bar Outer Track
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(14.0),
                    border: UiRect::all(Val::Px(1.0)),
                    padding: UiRect::all(Val::Px(1.5)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.015, 0.04, 0.08, 0.90)),
                BorderColor(Color::srgba(0.25, 0.70, 1.0, 0.55)),
            )).with_children(|bar_outer| {
                bar_outer.spawn((
                    LoadingProgressBarFill,
                    Node {
                        width: Val::Percent(0.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(Color::srgb(0.25, 0.85, 1.0)),
                ));
            });

            // Status Row
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
            )).with_children(|row| {
                row.spawn((
                    LoadingStatusText,
                    LoadingScreenText,
                    Text::new("ACQUIRING ORBITAL TELEMETRY..."),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 10.0,
                        ..default()
                    },
                    TextColor(Color::srgb(0.70, 0.85, 1.0)),
                ));

                row.spawn((
                    LoadingPercentageText,
                    LoadingScreenText,
                    Text::new("0%"),
                    TextFont {
                        font: font_mono.clone(),
                        font_size: 10.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.35, 0.90, 1.0)),
                ));
            });
        });
    });
}

/// Dynamically tracks asset loading, GLTF mesh instantiation, updates progress bar, and smoothly fades out
pub fn update_loading_screen_system(
    mut commands: Commands,
    time: Res<Time>,
    asset_server: Res<AssetServer>,
    mut tracker: ResMut<StartupLoadingTracker>,
    ship_scene_query: Query<&Children, With<crate::world::ShipSceneRoot>>,
    mut root_query: Query<(Entity, &mut BackgroundColor), With<LoadingScreenRoot>>,
    mut panel_query: Query<(&mut BackgroundColor, &mut BorderColor), (With<LoadingScreenPanel>, Without<LoadingScreenRoot>)>,
    mut bar_fill_query: Query<(&mut Node, &mut BackgroundColor), (With<LoadingProgressBarFill>, Without<LoadingScreenRoot>, Without<LoadingScreenPanel>)>,
    mut status_text_query: Query<&mut Text, (With<LoadingStatusText>, Without<LoadingPercentageText>)>,
    mut pct_text_query: Query<&mut Text, (With<LoadingPercentageText>, Without<LoadingStatusText>)>,
    mut text_color_query: Query<&mut TextColor, With<LoadingScreenText>>,
) {
    let Ok((root_entity, mut root_bg)) = root_query.get_single_mut() else {
        return; // Already despawned once loading was complete
    };

    let dt = time.delta_secs();
    tracker.elapsed += dt;

    // 1. Tally loaded assets
    let total_assets = tracker.tracked_assets.len();
    let mut loaded_count = 0usize;
    let mut active_asset_name: Option<String> = None;

    for asset in &tracker.tracked_assets {
        let state = asset_server.load_state(asset.id);
        if matches!(state, LoadState::Loaded) || matches!(state, LoadState::Failed(_)) {
            loaded_count += 1;
        } else if active_asset_name.is_none() {
            active_asset_name = Some(asset.label.clone());
        }
    }

    // 2. Check if Federal Corvette GLTF airframe has instantiated child meshes
    let ship_mesh_instantiated = ship_scene_query.iter().any(|children| !children.is_empty());

    // 3. Compute overall progress:
    let total_steps = total_assets + 1;
    let completed_steps = loaded_count + if ship_mesh_instantiated { 1 } else { 0 };
    let pct = if total_steps > 0 {
        ((completed_steps as f32 / total_steps as f32) * 100.0).clamp(0.0, 100.0)
    } else {
        100.0
    };

    // 4. Update Status and Percentage Texts
    let all_assets_ready = loaded_count == total_assets;
    let is_all_ready = (all_assets_ready && ship_mesh_instantiated && tracker.elapsed >= tracker.min_display_time)
        || tracker.elapsed >= 6.0; // 6-second fallback to prevent any permanent hang

    for mut text in status_text_query.iter_mut() {
        if is_all_ready {
            **text = "ALL SYSTEMS NOMINAL // WARPING COCKPIT ONLINE".to_string();
        } else if !all_assets_ready {
            if let Some(ref name) = active_asset_name {
                **text = format!("LOADING: {} ({}/{})", name.to_uppercase(), loaded_count, total_assets);
            } else {
                **text = format!("UPLOADING TEXTURES TO GPU ({}/{})", loaded_count, total_assets);
            }
        } else if !ship_mesh_instantiated {
            **text = "ASSEMBLING CORVETTE AIRFRAME MESH...".to_string();
        }
    }

    for mut text in pct_text_query.iter_mut() {
        **text = format!("{:.0}%", pct);
    }

    // 5. Update Progress Bar Width and Color
    for (mut node, mut bg) in bar_fill_query.iter_mut() {
        node.width = Val::Percent(pct);
        if is_all_ready {
            bg.0 = Color::srgb(0.35, 1.0, 0.65); // Radiant emerald/cyan when ready
        }
    }

    // 6. Handle Warm-up & Smooth Fade-Out
    if is_all_ready {
        if tracker.warm_up_frames < 3 {
            tracker.warm_up_frames += 1;
        } else {
            tracker.is_loaded = true;
        }
    }

    if tracker.is_loaded {
        tracker.opacity = (tracker.opacity - dt * 2.5).max(0.0);

        if tracker.opacity <= 0.0 {
            commands.entity(root_entity).despawn_recursive();
            return;
        }

        // Apply smooth fading to all loading screen elements
        root_bg.0 = Color::srgba(0.006, 0.010, 0.020, tracker.opacity);

        for (mut p_bg, mut p_border) in panel_query.iter_mut() {
            p_bg.0 = Color::srgba(0.010, 0.020, 0.040, 0.98 * tracker.opacity);
            p_border.0 = Color::srgba(0.25, 0.75, 1.0, 0.70 * tracker.opacity);
        }

        for mut text_color in text_color_query.iter_mut() {
            text_color.0 = match text_color.0 {
                Color::Srgba(c) => Color::srgba(c.red, c.green, c.blue, tracker.opacity),
                Color::LinearRgba(c) => Color::srgba(c.red, c.green, c.blue, tracker.opacity),
                other => other,
            };
        }
    }
}

