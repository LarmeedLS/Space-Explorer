use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, PrimaryWindow};

use crate::updater::{copy_text_to_clipboard, spawn_detached_updater, UpdateCheckState};

use super::{set_text_if_changed, SettingsOverlayState};

#[derive(Component)]
pub struct UpdatePromptRoot;

#[derive(Component)]
pub struct UpdatePromptVersionText;

#[derive(Component)]
pub struct UpdatePromptBodyText;

#[derive(Component)]
pub struct UpdatePromptStatusText;

#[derive(Component)]
pub struct UpdateConfirmButton;

#[derive(Component)]
pub struct UpdateCopyLinkButton;

#[derive(Component)]
pub struct UpdateDismissButton;

const CONFIRM_BG_NORMAL: Color = Color::srgba(0.06, 0.30, 0.24, 0.92);
const CONFIRM_BG_HOVER: Color = Color::srgba(0.10, 0.44, 0.34, 0.98);
const CONFIRM_BG_PRESSED: Color = Color::srgba(0.14, 0.56, 0.42, 1.0);
const CONFIRM_BORDER: Color = Color::srgba(0.25, 0.95, 0.72, 0.85);

const COPY_BG_NORMAL: Color = Color::srgba(0.05, 0.16, 0.28, 0.90);
const COPY_BG_HOVER: Color = Color::srgba(0.10, 0.28, 0.46, 0.96);
const COPY_BG_PRESSED: Color = Color::srgba(0.16, 0.38, 0.58, 1.0);
const COPY_BORDER: Color = Color::srgba(0.32, 0.82, 1.0, 0.78);

const DISMISS_BG_NORMAL: Color = Color::srgba(0.06, 0.10, 0.18, 0.90);
const DISMISS_BG_HOVER: Color = Color::srgba(0.12, 0.20, 0.34, 0.96);
const DISMISS_BG_PRESSED: Color = Color::srgba(0.18, 0.28, 0.44, 1.0);
const DISMISS_BORDER: Color = Color::srgba(0.35, 0.70, 0.95, 0.65);

pub fn setup_update_prompt_ui(mut commands: Commands, asset_server: Res<AssetServer>) {
    let font_sans = asset_server.load("fonts/DejaVuSans.ttf");
    let font_mono = asset_server.load("fonts/DejaVuSansMono.ttf");

    commands
        .spawn((
            UpdatePromptRoot,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                display: Display::None,
                ..default()
            },
            BackgroundColor(Color::srgba(0.004, 0.010, 0.022, 0.74)),
            GlobalZIndex(100),
        ))
        .with_children(|backdrop| {
            backdrop
                .spawn((
                    Node {
                        width: Val::Px(590.0),
                        max_width: Val::Percent(92.0),
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::all(Val::Px(20.0)),
                        row_gap: Val::Px(14.0),
                        border: UiRect::all(Val::Px(1.5)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.015, 0.032, 0.072, 0.97)),
                    BorderColor(Color::srgba(0.30, 0.85, 1.0, 0.82)),
                ))
                .with_children(|panel| {
                    // Header bar
                    panel
                        .spawn((
                            Node {
                                width: Val::Percent(100.0),
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                padding: UiRect::bottom(Val::Px(8.0)),
                                border: UiRect::bottom(Val::Px(1.0)),
                                ..default()
                            },
                            BorderColor(Color::srgba(0.22, 0.65, 1.0, 0.42)),
                        ))
                        .with_children(|header| {
                            header.spawn((
                                Text::new("SOFTWARE UPDATE AVAILABLE // SPACE-EXPLORER"),
                                TextFont {
                                    font: font_sans.clone(),
                                    font_size: 13.5,
                                    ..default()
                                },
                                TextColor(Color::srgb(0.35, 0.92, 1.0)),
                            ));

                            header.spawn((
                                Text::new("[ESC TO SKIP]"),
                                TextFont {
                                    font: font_mono.clone(),
                                    font_size: 11.0,
                                    ..default()
                                },
                                TextColor(Color::srgb(1.0, 0.78, 0.28)),
                            ));
                        });

                    // Version comparison box
                    panel
                        .spawn((
                            Node {
                                width: Val::Percent(100.0),
                                padding: UiRect::axes(Val::Px(14.0), Val::Px(10.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.01, 0.05, 0.11, 0.90)),
                            BorderColor(Color::srgba(0.25, 0.75, 0.95, 0.45)),
                        ))
                        .with_children(|ver_box| {
                            ver_box.spawn((
                                UpdatePromptVersionText,
                                Text::new(""),
                                TextFont {
                                    font: font_mono.clone(),
                                    font_size: 15.0,
                                    ..default()
                                },
                                TextColor(Color::srgb(0.45, 1.0, 0.78)),
                            ));
                        });

                    // Explanation text
                    panel.spawn((
                        UpdatePromptBodyText,
                        Text::new(""),
                        TextFont {
                            font: font_sans.clone(),
                            font_size: 13.0,
                            ..default()
                        },
                        TextColor(Color::srgb(0.84, 0.90, 0.98)),
                    ));

                    // Dynamic status / clipboard / error readout
                    panel.spawn((
                        UpdatePromptStatusText,
                        Text::new(""),
                        TextFont {
                            font: font_mono.clone(),
                            font_size: 11.5,
                            ..default()
                        },
                        TextColor(Color::srgb(1.0, 0.78, 0.32)),
                    ));

                    // Action buttons row
                    panel
                        .spawn(Node {
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Row,
                            justify_content: JustifyContent::FlexEnd,
                            column_gap: Val::Px(10.0),
                            margin: UiRect::top(Val::Px(4.0)),
                            ..default()
                        })
                        .with_children(|buttons| {
                            buttons
                                .spawn((
                                    UpdateCopyLinkButton,
                                    Button,
                                    Node {
                                        padding: UiRect::axes(Val::Px(16.0), Val::Px(10.0)),
                                        border: UiRect::all(Val::Px(1.5)),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        margin: UiRect::right(Val::Auto),
                                        ..default()
                                    },
                                    BackgroundColor(COPY_BG_NORMAL),
                                    BorderColor(COPY_BORDER),
                                ))
                                .with_children(|btn| {
                                    btn.spawn((
                                        Text::new("COPY LINK"),
                                        TextFont {
                                            font: font_mono.clone(),
                                            font_size: 12.5,
                                            ..default()
                                        },
                                        TextColor(Color::srgb(0.75, 0.94, 1.0)),
                                    ));
                                });

                            buttons
                                .spawn((
                                    UpdateDismissButton,
                                    Button,
                                    Node {
                                        padding: UiRect::axes(Val::Px(16.0), Val::Px(10.0)),
                                        border: UiRect::all(Val::Px(1.5)),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        ..default()
                                    },
                                    BackgroundColor(DISMISS_BG_NORMAL),
                                    BorderColor(DISMISS_BORDER),
                                ))
                                .with_children(|btn| {
                                    btn.spawn((
                                        Text::new("LATER (ESC)"),
                                        TextFont {
                                            font: font_mono.clone(),
                                            font_size: 12.5,
                                            ..default()
                                        },
                                        TextColor(Color::srgb(0.82, 0.90, 1.0)),
                                    ));
                                });

                            buttons
                                .spawn((
                                    UpdateConfirmButton,
                                    Button,
                                    Node {
                                        padding: UiRect::axes(Val::Px(20.0), Val::Px(10.0)),
                                        border: UiRect::all(Val::Px(1.5)),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        ..default()
                                    },
                                    BackgroundColor(CONFIRM_BG_NORMAL),
                                    BorderColor(CONFIRM_BORDER),
                                ))
                                .with_children(|btn| {
                                    btn.spawn((
                                        Text::new("UPDATE NOW"),
                                        TextFont {
                                            font: font_mono.clone(),
                                            font_size: 12.5,
                                            ..default()
                                        },
                                        TextColor(Color::srgb(0.75, 1.0, 0.88)),
                                    ));
                                });
                        });
                });
        });
}

fn dismiss_update_prompt(
    state: &mut UpdateCheckState,
    settings_overlay: Option<&SettingsOverlayState>,
    windows: &mut Query<&mut Window, With<PrimaryWindow>>,
) {
    state.prompt_visible = false;
    state.dismissed = true;
    state.just_dismissed = true;

    let settings_open = settings_overlay.map_or(false, |o| o.visible);
    if !settings_open {
        if let Ok(mut window) = windows.get_single_mut() {
            window.cursor_options.grab_mode = CursorGrabMode::Locked;
            window.cursor_options.visible = false;
        }
    }
}

/// Manages visibility, button clicks (Copy Link / Later / Update Now), and Escape dismissal.
pub fn update_prompt_ui_system(
    mut keyboard: ResMut<ButtonInput<KeyCode>>,
    mut state: ResMut<UpdateCheckState>,
    settings_overlay: Option<Res<SettingsOverlayState>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut root_query: Query<&mut Node, With<UpdatePromptRoot>>,
    mut version_text_query: Query<
        &mut Text,
        (
            With<UpdatePromptVersionText>,
            Without<UpdatePromptBodyText>,
            Without<UpdatePromptStatusText>,
        ),
    >,
    mut body_text_query: Query<
        &mut Text,
        (
            With<UpdatePromptBodyText>,
            Without<UpdatePromptVersionText>,
            Without<UpdatePromptStatusText>,
        ),
    >,
    mut status_text_query: Query<
        (&mut Text, &mut TextColor),
        (
            With<UpdatePromptStatusText>,
            Without<UpdatePromptVersionText>,
            Without<UpdatePromptBodyText>,
        ),
    >,
    mut confirm_btn_query: Query<
        (&Interaction, &mut BackgroundColor, &mut Node),
        (
            With<UpdateConfirmButton>,
            Without<UpdateDismissButton>,
            Without<UpdateCopyLinkButton>,
            Without<UpdatePromptRoot>,
        ),
    >,
    mut copy_btn_query: Query<
        (Ref<Interaction>, &mut BackgroundColor),
        (
            With<UpdateCopyLinkButton>,
            Without<UpdateConfirmButton>,
            Without<UpdateDismissButton>,
        ),
    >,
    mut dismiss_btn_query: Query<
        (&Interaction, &mut BackgroundColor),
        (
            With<UpdateDismissButton>,
            Without<UpdateConfirmButton>,
            Without<UpdateCopyLinkButton>,
        ),
    >,
    mut app_exit: EventWriter<AppExit>,
) {
    state.just_dismissed = false;

    // 1. Sync modal visibility
    let target_display = if state.prompt_visible {
        Display::Flex
    } else {
        Display::None
    };
    for mut node in root_query.iter_mut() {
        if node.display != target_display {
            node.display = target_display;
        }
    }

    if !state.prompt_visible {
        return;
    }

    // 2. Escape dismisses the update prompt instead of closing the application
    if keyboard.just_pressed(KeyCode::Escape) && !state.is_launching_updater {
        keyboard.clear_just_pressed(KeyCode::Escape);
        dismiss_update_prompt(&mut state, settings_overlay.as_deref(), &mut windows);
        return;
    }

    let Some(info) = state.available_update.clone() else {
        return;
    };

    // 3. Populate version & guidance text
    let version_line = format!(
        "INSTALLED: v{}    ->    LATEST: v{}",
        info.current_version, info.latest_version
    );
    for mut text in version_text_query.iter_mut() {
        set_text_if_changed(&mut text, version_line.clone());
    }

    let has_script = info.updater_script_path.is_some();
    let body_line = if has_script {
        "A newer Space-Explorer release is ready. Clicking UPDATE NOW will launch the bundled updater, close the game cleanly, verify SHA-256 checksums, swap files atomically, and relaunch automatically.".to_string()
    } else {
        format!(
            "A newer Space-Explorer release is available, but the bundled updater script was not found next to this executable.\n\nDownload manually from:\n{}",
            info.release_url
        )
    };
    for mut text in body_text_query.iter_mut() {
        set_text_if_changed(&mut text, body_line.clone());
    }

    // 4. Handle [COPY LINK] button (edge-triggered via interaction_ref.is_changed())
    let mut copy_clicked = false;
    for (interaction_ref, mut bg) in copy_btn_query.iter_mut() {
        match *interaction_ref {
            Interaction::Pressed => {
                *bg = BackgroundColor(COPY_BG_PRESSED);
                if interaction_ref.is_changed() {
                    copy_clicked = true;
                }
            }
            Interaction::Hovered => {
                *bg = BackgroundColor(COPY_BG_HOVER);
            }
            Interaction::None => {
                *bg = BackgroundColor(COPY_BG_NORMAL);
            }
        }
    }
    if copy_clicked {
        match copy_text_to_clipboard(&info.release_url) {
            Ok(()) => {
                info!("Copied release URL to clipboard: {}", info.release_url);
                state.status_message = Some(format!("Copied to clipboard: {}", info.release_url));
            }
            Err(err) => {
                warn!("Clipboard copy failed: {}", err);
                state.status_message = Some(format!("Clipboard unavailable ({}).", err));
            }
        }
    }

    // 5. Handle [LATER (ESC)] button
    let mut dismiss_clicked = false;
    for (interaction, mut bg) in dismiss_btn_query.iter_mut() {
        match *interaction {
            Interaction::Pressed => {
                *bg = BackgroundColor(DISMISS_BG_PRESSED);
                dismiss_clicked = true;
            }
            Interaction::Hovered => {
                *bg = BackgroundColor(DISMISS_BG_HOVER);
            }
            Interaction::None => {
                *bg = BackgroundColor(DISMISS_BG_NORMAL);
            }
        }
    }
    if dismiss_clicked && !state.is_launching_updater {
        dismiss_update_prompt(&mut state, settings_overlay.as_deref(), &mut windows);
        return;
    }

    // 6. Handle [UPDATE NOW] button
    let mut confirm_clicked = false;
    for (interaction, mut bg, mut node) in confirm_btn_query.iter_mut() {
        let btn_display = if has_script {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != btn_display {
            node.display = btn_display;
        }
        if !has_script {
            continue;
        }
        match *interaction {
            Interaction::Pressed => {
                *bg = BackgroundColor(CONFIRM_BG_PRESSED);
                confirm_clicked = true;
            }
            Interaction::Hovered => {
                *bg = BackgroundColor(CONFIRM_BG_HOVER);
            }
            Interaction::None => {
                *bg = BackgroundColor(CONFIRM_BG_NORMAL);
            }
        }
    }

    if confirm_clicked && !state.is_launching_updater {
        if let Some(ref script_path) = info.updater_script_path {
            match spawn_detached_updater(script_path, std::process::id()) {
                Ok(()) => {
                    info!(
                        "Handed off update v{} -> v{} to '{}'; exiting cleanly.",
                        info.current_version,
                        info.latest_version,
                        script_path.display()
                    );
                    state.is_launching_updater = true;
                    state.status_message = Some(
                        "Updater launched! Closing Space-Explorer to apply update...".to_string(),
                    );
                    app_exit.send(AppExit::Success);
                }
                Err(err) => {
                    error!("Failed to launch updater script: {}", err);
                    state.status_message = Some(format!(
                        "Could not launch updater ({}). Run it manually or visit {}",
                        err, info.release_url
                    ));
                }
            }
        }
    }

    let status_line = state.status_message.clone().unwrap_or_default();
    let status_color = if status_line.starts_with("Copied") || status_line.starts_with("Updater") {
        Color::srgb(0.45, 1.0, 0.78)
    } else {
        Color::srgb(1.0, 0.75, 0.32)
    };
    for (mut text, mut color) in status_text_query.iter_mut() {
        set_text_if_changed(&mut text, status_line.clone());
        if color.0 != status_color {
            color.0 = status_color;
        }
    }
}
