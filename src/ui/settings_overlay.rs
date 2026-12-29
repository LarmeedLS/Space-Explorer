use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use crate::coords::UniversalPosition;
use crate::flight::{Shuttle, SimulationPause};
use crate::relativity::{RelativisticConfig, RelativisticState};

use super::formatting::{format_accel_with_g, format_number_with_commas_2, format_time_scale};
use super::{
    set_text_if_changed, CollisionDebugToggleButton, CollisionDebugToggleButtonText,
    CollisionLegendPanel, CollisionLegendToggleButton, CollisionLegendToggleButtonText,
    HudDisplayState, SettingsOverlayRegionText, SettingsOverlayRoot, SettingsOverlayScrollArea,
    SettingsOverlayState, SettingsOverlayTelemetryText, SettingsScrollArrowDown,
    SettingsScrollArrowUp, SettingsScrollThumb, SettingsScrollbarTrack, ShipShadowModeToggleButton,
    ShipShadowModeToggleButtonText, TargetNextButton, TargetPrevButton,
};

/// Listens for F9 to toggle the Cockpit MFD Settings & Help Overlay, and Escape to dismiss.
/// Automatically manages mouse cursor visibility and locking state.
pub fn settings_overlay_input_system(
    mut keyboard: ResMut<ButtonInput<KeyCode>>,
    mut overlay: ResMut<SettingsOverlayState>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    overlay.just_closed = false;

    if keyboard.just_pressed(KeyCode::F9) {
        overlay.visible = !overlay.visible;
        if let Ok(mut window) = windows.get_single_mut() {
            if overlay.visible {
                window.cursor_options.grab_mode = CursorGrabMode::None;
                window.cursor_options.visible = true;
            } else {
                window.cursor_options.grab_mode = CursorGrabMode::Locked;
                window.cursor_options.visible = false;
            }
        }
    } else if keyboard.just_pressed(KeyCode::Escape) && overlay.visible {
        overlay.visible = false;
        overlay.just_closed = true;
        keyboard.clear_just_pressed(KeyCode::Escape);
        if let Ok(mut window) = windows.get_single_mut() {
            window.cursor_options.grab_mode = CursorGrabMode::Locked;
            window.cursor_options.visible = false;
        }
    }
}

/// Updates live simulation telemetry and system states inside the Settings & Help MFD Overlay
pub fn update_settings_overlay_system(
    overlay: Res<SettingsOverlayState>,
    shuttle_query: Query<(&Shuttle, &RelativisticState, &UniversalPosition), With<Shuttle>>,
    config: Res<RelativisticConfig>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    visor: Res<crate::celestial::CanopyVisorState>,
    pause: Res<SimulationPause>,
    nav: Res<crate::navigation::NavigationComputer>,
    audio_settings: Res<crate::AudioSettings>,
    (hud_state, flashlight_state, texture_quality, constellation_state): (
        Option<Res<HudDisplayState>>,
        Option<Res<crate::world::ShipFlashlightState>>,
        Option<Res<crate::celestial::TextureQualityConfig>>,
        Option<Res<crate::constellations::ConstellationOverlayState>>,
    ),
    (texture_streaming, ram_cache, collision_debug, ship_shadows): (
        Option<Res<crate::celestial::DynamicTextureStreamingConfig>>,
        Option<Res<crate::celestial::PlanetTextureRamCache>>,
        Option<Res<crate::debug_collisions::CollisionDebugConfig>>,
        Option<Res<crate::world::ShipShadowSettings>>,
    ),
    windows: Query<&Window, With<PrimaryWindow>>,
    mut root_query: Query<&mut Node, (With<SettingsOverlayRoot>, Without<CollisionLegendPanel>)>,
    mut legend_panel_query: Query<
        &mut Node,
        (With<CollisionLegendPanel>, Without<SettingsOverlayRoot>),
    >,
    mut telemetry_query: Query<
        &mut Text,
        (With<SettingsOverlayTelemetryText>, Without<SettingsOverlayRegionText>),
    >,
    mut region_query: Query<
        &mut Text,
        (With<SettingsOverlayRegionText>, Without<SettingsOverlayTelemetryText>),
    >,
) {
    // 1. Sync overlay modal backdrop and optional side Color Legend visibility
    for mut node in root_query.iter_mut() {
        let target_display = if overlay.visible {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != target_display {
            node.display = target_display;
        }
    }
    for mut node in legend_panel_query.iter_mut() {
        let target_display = if overlay.visible && overlay.show_collision_legend {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != target_display {
            node.display = target_display;
        }
    }

    if !overlay.visible {
        return;
    }

    let Ok((shuttle, rel_state, upos)) = shuttle_query.get_single() else {
        return;
    };
    let Ok(window) = windows.get_single() else {
        return;
    };

    let target_name = if nav.target_entity.is_some() {
        nav.target_name.as_str()
    } else {
        "NONE (Press T/Y)"
    };

    let space_region = crate::radar::describe_space_region(upos.0);
    for mut region_text in region_query.iter_mut() {
        set_text_if_changed(&mut region_text, format!("REGION: {}", space_region));
    }
    let collision_debug_str = if collision_debug.as_ref().map_or(false, |d| d.enabled) {
        "ENABLED (F10)"
    } else {
        "DISABLED (F10)"
    };
    let ship_shadows_str = if ship_shadows.as_ref().map_or(false, |s| s.raytraced_shadows) {
        "RAY-TRACED BVH [EXACT PER-PIXEL]"
    } else {
        "RASTER SHADOW MAPS [CASCADE FALLBACK]"
    };

    let c_str = if (config.c - crate::relativity::REAL_C).abs() < 1.0 {
        format!("{} m/s [REAL VACUUM c]", format_number_with_commas_2(config.c))
    } else {
        format!("{} m/s [CUSTOM c (Keys O/P)]", format_number_with_commas_2(config.c))
    };

    let vsync_str = match window.present_mode {
        bevy::window::PresentMode::AutoVsync => "ACTIVE [SYNCED] (F2)",
        _ => "UNCAPPED [MAX FPS] (F2)",
    };

    let display_mode_str = match window.mode {
        bevy::window::WindowMode::BorderlessFullscreen(_) => "BORDERLESS FULLSCREEN (F11)",
        bevy::window::WindowMode::Fullscreen(_) | bevy::window::WindowMode::SizedFullscreen(_) => "EXCLUSIVE FULLSCREEN (F11)",
        bevy::window::WindowMode::Windowed => "WINDOWED (F11)",
    };

    let audio_str = if audio_settings.music_muted {
        "MUTED (M to unmute)".to_string()
    } else {
        format!("PLAYING [{:.0}% VOL] (M)", audio_settings.master_volume * 100.0)
    };

    let time_str = if pause.0 {
        "PAUSED [F1 to resume]".to_string()
    } else if (config.time_scale - 1.0).abs() < 0.001 {
        "1.00× [REAL-TIME] (F6/F7)".to_string()
    } else {
        format!("{} [TIME-WARP] (F6/F7/F8)", format_time_scale(config.time_scale))
    };

    let (gpu_str, tex_str) = if let Some(ref tex_cfg) = texture_quality {
        let gpu_type = if tex_cfg.is_discrete_gpu {
            "dGPU"
        } else {
            "iGPU"
        };
        let vram_tag = match tex_cfg.detected_vram_gb {
            Some(gb) => format!(" | {:.1}G VRAM", gb),
            None => String::new(),
        };
        let hw_k = (tex_cfg.hardware_max_texture_dimension / 1024).max(1);
        (
            format!("{} [{}{} | Max {}K]", tex_cfg.gpu_name, gpu_type, vram_tag, hw_k),
            format!("{}px [{}]", tex_cfg.max_texture_dimension, tex_cfg.quality_label),
        )
    } else {
        ("PROBING ADAPTER...".to_string(), "8192px [DEFAULT]".to_string())
    };

    let near_k = texture_quality
        .as_ref()
        .map(|cfg| (cfg.max_texture_dimension / 1024).max(2))
        .unwrap_or(8);

    let streaming_str = if let Some(st) = texture_streaming {
        let ram_info = if let Some(ref rc) = ram_cache {
            if rc.enabled {
                format!(" | RAM Cache: ON ({:.1}G)", rc.total_ram_gb)
            } else {
                format!(" | RAM Cache: OFF ({:.1}G)", rc.total_ram_gb)
            }
        } else {
            String::new()
        };
        if st.enabled {
            format!("DYNAMIC PROXIMITY LOD [NEAR {}K ↔ DISTANT 2K]{} (Shift+F12)", near_k, ram_info)
        } else {
            format!("OFF [STATIC ALL-RESIDENT]{} (Shift+F12)", ram_info)
        }
    } else {
        "DYNAMIC PROXIMITY LOD (Shift+F12)".to_string()
    };

    let d_apex = rel_state.gamma * (1.0 + rel_state.beta);

    let dust_str = if !optics.doppler_enabled {
        "DISABLED (F5)".to_string()
    } else {
        let dust_temp_k = d_apex * 20.0;
        if dust_temp_k >= 480.0 && d_apex < 1_800.0 {
            format!("VISIBLE [20 K GALACTIC DUST CIB → {:.0} K]", dust_temp_k)
        } else if d_apex >= 1_800.0 {
            format!("UV-SHIFTED PAST VISIBLE [D = {:.1e}×]", d_apex)
        } else {
            format!("INVISIBLE FAR-IR [{:.0} K @ γ = {:.2} | ON AT γ ≥ 12]", dust_temp_k, rel_state.gamma)
        }
    };

    let cmb_str = if !optics.doppler_enabled {
        "DISABLED (F5)".to_string()
    } else {
        let (temp_k, _, _) = crate::relativity::cmb_dipole_forward_optics(rel_state.gamma as f32, rel_state.beta as f32);
        if temp_k >= 100_000.0 {
            format!("X-RAY / UV PINPOINT [{:.2e} K]", temp_k)
        } else if temp_k >= 500.0 {
            format!("VISIBLE [{:.0} K FORWARD THERMAL DISK]", temp_k)
        } else {
            format!("INVISIBLE MICROWAVES [{:.1} K @ γ = {:.2}]", temp_k, rel_state.gamma)
        }
    };

    let synch_str = if !optics.doppler_enabled {
        "DISABLED (F5)".to_string()
    } else {
        let synch_temp_k = d_apex * 0.08;
        if synch_temp_k >= 100_000.0 {
            format!("X-RAY / UV PINPOINT [{:.2e} K]", synch_temp_k)
        } else if synch_temp_k >= 500.0 {
            format!("VISIBLE [{:.0} K FORWARD RADIO DISK]", synch_temp_k)
        } else {
            format!("INVISIBLE RADIO WAVES [{:.1} K @ γ = {:.2}]", synch_temp_k, rel_state.gamma)
        }
    };

    let grav_mag = shuttle.current_grav_accel;
    let grav_str = if shuttle.landed_body.is_some() {
        if grav_mag >= 0.01 {
            format!("{} [SURFACE]", format_accel_with_g(grav_mag))
        } else {
            format!("{:.4} m/s² ({:.4} g) [SURFACE]", grav_mag, grav_mag / 9.80665)
        }
    } else if grav_mag >= 0.01 {
        format_accel_with_g(grav_mag)
    } else {
        "0.00 m/s² [ZERO-G / FREE-FALL]".to_string()
    };

    for mut text in telemetry_query.iter_mut() {
        set_text_if_changed(
            &mut text,
            format!(
                "SPACE REGION:         {}\n\
                 SPEED OF LIGHT (c):   {}\n\
                 SHIP SPEED (v):       {} m/s ({:.2} km/s)\n\
                 VELOCITY RATIO (β):   {:.4}c ({:.2}% c)\n\
                 LORENTZ FACTOR (γ):   {:.4}×\n\
                 TIME ACCELERATION:    {}\n\
                 SHIP PROPER TIME (τ): {:.2} s\n\
                 COORDINATE TIME (t):  {:.2} s\n\
                 LOCAL GRAVITY:        {}\n\n\
                 GPU / ADAPTER:        {}\n\
                 TEXTURE RES CAP:      {}\n\
                 TEXTURE STREAMING:    {}\n\
                 SHIP SELF-SHADOWS:    {}\n\
                 TEXTURE FILTERING:    16× ANISOTROPIC TRILINEAR MIPMAPS\n\
                 ANTI-ALIASING:        FXAA ACTIVE [EDGE SMOOTHING]\n\
                 DISPLAY MODE:         {}\n\
                 RELATIVISTIC ABERR:   {}\n\
                 DOPPLER FREQUENCY:    {}\n\
                 INTERSTELLAR DUST:    {}\n\
                 COSMIC MICROWAVE:     {}\n\
                 SYNCHROTRON RADIO:    {}\n\
                 BEAMING FACTOR:       {}\n\
                 CANOPY VISOR FILTER:  {}\n\n\
                 ROTATIONAL SAS:       {}\n\
                 AUTOPILOT HOMING:     {}\n\
                 NAVIGATION LOCK:      {}\n\
                 BOW FLOODLIGHTS:      {}\n\
                 CONSTELLATION CHART:  {}\n\
                 COLLISION DEBUG:      {}\n\
                 HUD DISPLAY MODE:     {}\n\
                 AUDIO SOUNDTRACK:     {}\n\
                 DISPLAY REFRESH:      {}",
                space_region,
                c_str,
                format_number_with_commas_2(rel_state.velocity.length()),
                rel_state.velocity.length() / 1_000.0,
                rel_state.beta,
                rel_state.beta * 100.0,
                rel_state.gamma,
                time_str,
                rel_state.proper_time,
                rel_state.coordinate_time,
                grav_str,
                gpu_str,
                format!("{} [F12]", tex_str),
                streaming_str,
                ship_shadows_str,
                display_mode_str,
                if optics.aberration_enabled { "ENABLED (F4)" } else { "BYPASSED (F4)" },
                if optics.doppler_enabled { "ENABLED (F5)" } else { "BYPASSED (F5)" },
                dust_str,
                cmb_str,
                synch_str,
                if optics.beaming_enabled { "ENABLED" } else { "DISABLED" },
                visor.mode.label(),
                if shuttle.flight_assist { "ACTIVE [DAMPED] (W)" } else { "INERTIAL [TUMBLING] (W)" },
                if shuttle.align_to_target { "ACTIVE CONTINUOUS (F)" } else { "STANDBY (F)" },
                target_name,
                format!("{} (B)", flashlight_state.as_ref().map_or("OFF", |f| f.mode.label())),
                constellation_state.as_ref().map_or("OFF (Press U)", |c| c.mode.label()),
                collision_debug_str,
                format!("{} (I / Shift+I / Ctrl+I)", hud_state.as_ref().map_or("MINIMAL", |h| h.mode.label())),
                audio_str,
                vsync_str,
            ),
        );
    }
}

/// Bundled scrollbar visual queries for the F9 MFD columns (track visibility, thumb geometry, arrows).
#[derive(bevy::ecs::system::SystemParam)]
pub struct SettingsScrollbarQueries<'w, 's> {
    pub tracks: Query<
        'w,
        's,
        (&'static SettingsScrollbarTrack, &'static mut Node),
        (Without<SettingsScrollThumb>, Without<SettingsOverlayScrollArea>),
    >,
    pub thumbs: Query<
        'w,
        's,
        (&'static SettingsScrollThumb, &'static mut Node),
        (Without<SettingsScrollbarTrack>, Without<SettingsOverlayScrollArea>),
    >,
    pub arrows_up: Query<
        'w,
        's,
        (
            &'static SettingsScrollArrowUp,
            &'static Interaction,
            &'static mut TextColor,
        ),
        Without<SettingsScrollArrowDown>,
    >,
    pub arrows_down: Query<
        'w,
        's,
        (
            &'static SettingsScrollArrowDown,
            &'static Interaction,
            &'static mut TextColor,
        ),
        Without<SettingsScrollArrowUp>,
    >,
}

/// Bundled footer action-button queries for the F9 MFD overlay.
#[derive(bevy::ecs::system::SystemParam)]
pub struct SettingsFooterButtons<'w, 's> {
    pub shadow_btn: Query<
        'w,
        's,
        (&'static Interaction, &'static mut BackgroundColor, &'static mut BorderColor),
        (
            With<ShipShadowModeToggleButton>,
            Without<CollisionDebugToggleButton>,
            Without<CollisionLegendToggleButton>,
        ),
    >,
    pub shadow_btn_text: Query<
        'w,
        's,
        &'static mut Text,
        (
            With<ShipShadowModeToggleButtonText>,
            Without<CollisionDebugToggleButtonText>,
            Without<CollisionLegendToggleButtonText>,
        ),
    >,
    pub debug_btn: Query<
        'w,
        's,
        (&'static Interaction, &'static mut BackgroundColor, &'static mut BorderColor),
        (
            With<CollisionDebugToggleButton>,
            Without<CollisionLegendToggleButton>,
            Without<ShipShadowModeToggleButton>,
        ),
    >,
    pub debug_btn_text: Query<
        'w,
        's,
        &'static mut Text,
        (
            With<CollisionDebugToggleButtonText>,
            Without<CollisionLegendToggleButtonText>,
            Without<ShipShadowModeToggleButtonText>,
        ),
    >,
    pub legend_btn: Query<
        'w,
        's,
        (&'static Interaction, &'static mut BackgroundColor, &'static mut BorderColor),
        (
            With<CollisionLegendToggleButton>,
            Without<CollisionDebugToggleButton>,
            Without<ShipShadowModeToggleButton>,
        ),
    >,
    pub legend_btn_text: Query<
        'w,
        's,
        &'static mut Text,
        (
            With<CollisionLegendToggleButtonText>,
            Without<CollisionDebugToggleButtonText>,
            Without<ShipShadowModeToggleButtonText>,
        ),
    >,
}

/// Handles scrolling (mouse wheel + Up/Down/PageUp/PageDown/Home/End + scrollbar arrows)
/// inside the F9 MFD columns, updates visual scrollbar tracks/thumbs/arrows, and handles
/// clicking the Ship Shadow Mode, Collision Debug, and Color Legend toggle buttons.
pub fn settings_overlay_interaction_system(
    time: Res<Time>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mut mouse_wheel: EventReader<MouseWheel>,
    mut overlay: ResMut<SettingsOverlayState>,
    mut collision_debug: Option<ResMut<crate::debug_collisions::CollisionDebugConfig>>,
    mut ship_shadows: Option<ResMut<crate::world::ShipShadowSettings>>,
    mut scroll_query: Query<
        (
            &SettingsOverlayScrollArea,
            &mut ScrollPosition,
            &ComputedNode,
            &Interaction,
            &Children,
        ),
        (Without<SettingsScrollbarTrack>, Without<SettingsScrollThumb>),
    >,
    child_nodes: Query<&ComputedNode, Without<SettingsOverlayScrollArea>>,
    mut scrollbars: SettingsScrollbarQueries,
    mut footer_btns: SettingsFooterButtons,
    mut prev_shadow_pressed: Local<bool>,
    mut prev_debug_pressed: Local<bool>,
    mut prev_legend_pressed: Local<bool>,
) {
    if !overlay.visible {
        // Drain any stale scroll events while closed so opening F9 never jumps unexpectedly
        mouse_wheel.clear();
        *prev_shadow_pressed = false;
        *prev_debug_pressed = false;
        *prev_legend_pressed = false;
        return;
    }

    // 1. Collect vertical scroll input (mouse wheel + Up/Down/PageUp/PageDown/Home/End + arrow buttons)
    let mut wheel_px = 0.0f32;
    for ev in mouse_wheel.read() {
        match ev.unit {
            MouseScrollUnit::Line => wheel_px -= ev.y * 34.0,
            MouseScrollUnit::Pixel => wheel_px -= ev.y,
        }
    }

    let dt = time.delta_secs().min(0.05);
    let mut key_px = 0.0f32;
    if keyboard.pressed(KeyCode::ArrowDown) {
        key_px += 340.0 * dt;
    }
    if keyboard.pressed(KeyCode::ArrowUp) {
        key_px -= 340.0 * dt;
    }
    if keyboard.just_pressed(KeyCode::PageDown) {
        key_px += 220.0;
    }
    if keyboard.just_pressed(KeyCode::PageUp) {
        key_px -= 220.0;
    }
    let jump_home = keyboard.just_pressed(KeyCode::Home);
    let jump_end = keyboard.just_pressed(KeyCode::End);

    // Per-column click/hold on the visual scrollbar up/down arrows
    let mut arrow_btn_delta = [0.0f32; 4];
    for (arrow, inter, _) in scrollbars.arrows_up.iter() {
        if *inter == Interaction::Pressed && (arrow.0 as usize) < arrow_btn_delta.len() {
            arrow_btn_delta[arrow.0 as usize] -= 340.0 * dt;
        }
    }
    for (arrow, inter, _) in scrollbars.arrows_down.iter() {
        if *inter == Interaction::Pressed && (arrow.0 as usize) < arrow_btn_delta.len() {
            arrow_btn_delta[arrow.0 as usize] += 340.0 * dt;
        }
    }

    let total_delta_px = wheel_px + key_px;
    let any_hovered = scroll_query
        .iter()
        .any(|(_, _, _, inter, _)| matches!(*inter, Interaction::Hovered | Interaction::Pressed));

    // Per-column scroll bar metrics: (can_scroll, can_up, can_down, thumb_top_pct, thumb_height_pct)
    let mut bar_metrics = [(false, false, false, 0.0f32, 100.0f32); 4];

    for (area, mut scroll_pos, computed, inter, children) in scroll_query.iter_mut() {
        let id = area.0 as usize;
        let content_h: f32 = children
            .iter()
            .filter_map(|&c| child_nodes.get(c).ok().map(|n| n.size().y))
            .sum();
        let viewport_h = computed.size().y;
        let max_y = ((content_h - viewport_h) * computed.inverse_scale_factor()).max(0.0);
        let targeted = !any_hovered || matches!(*inter, Interaction::Hovered | Interaction::Pressed);
        let btn_px = if id < arrow_btn_delta.len() {
            arrow_btn_delta[id]
        } else {
            0.0
        };
        if targeted {
            if jump_home {
                scroll_pos.offset_y = 0.0;
            } else if jump_end {
                scroll_pos.offset_y = max_y;
            } else if (total_delta_px + btn_px).abs() > 0.0 {
                scroll_pos.offset_y = (scroll_pos.offset_y + total_delta_px + btn_px).clamp(0.0, max_y);
            } else if scroll_pos.offset_y > max_y {
                scroll_pos.offset_y = max_y;
            }
        } else if btn_px.abs() > 0.0 {
            scroll_pos.offset_y = (scroll_pos.offset_y + btn_px).clamp(0.0, max_y);
        } else if scroll_pos.offset_y > max_y {
            scroll_pos.offset_y = max_y;
        }

        if id < bar_metrics.len() {
            let can_scroll = max_y > 1.0 && viewport_h > 1.0 && content_h > viewport_h;
            let can_up = can_scroll && scroll_pos.offset_y > 1.5;
            let can_down = can_scroll && scroll_pos.offset_y < (max_y - 1.5);
            let thumb_frac = if can_scroll {
                (viewport_h / content_h.max(1.0)).clamp(0.14, 0.92)
            } else {
                1.0
            };
            let scroll_frac = if can_scroll {
                (scroll_pos.offset_y / max_y).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let top_pct = scroll_frac * (1.0 - thumb_frac) * 100.0;
            let height_pct = thumb_frac * 100.0;
            bar_metrics[id] = (can_scroll, can_up, can_down, top_pct, height_pct);
        }
    }

    // Sync visual scrollbar tracks, sliding thumbs, and directional up/down arrows
    for (track, mut node) in scrollbars.tracks.iter_mut() {
        let id = track.0 as usize;
        let desired = if id < bar_metrics.len() && bar_metrics[id].0 {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != desired {
            node.display = desired;
        }
    }
    for (thumb, mut node) in scrollbars.thumbs.iter_mut() {
        let id = thumb.0 as usize;
        if id < bar_metrics.len() && bar_metrics[id].0 {
            let new_top = Val::Percent(bar_metrics[id].3);
            let new_height = Val::Percent(bar_metrics[id].4);
            if node.top != new_top {
                node.top = new_top;
            }
            if node.height != new_height {
                node.height = new_height;
            }
        }
    }
    for (arrow, inter, mut color) in scrollbars.arrows_up.iter_mut() {
        let id = arrow.0 as usize;
        let can_up = id < bar_metrics.len() && bar_metrics[id].1;
        let desired = if !can_up {
            Color::srgba(0.25, 0.42, 0.58, 0.35)
        } else if matches!(*inter, Interaction::Hovered | Interaction::Pressed) {
            Color::srgb(1.0, 0.90, 0.35)
        } else {
            Color::srgb(0.35, 0.92, 1.0)
        };
        if color.0 != desired {
            color.0 = desired;
        }
    }
    for (arrow, inter, mut color) in scrollbars.arrows_down.iter_mut() {
        let id = arrow.0 as usize;
        let can_down = id < bar_metrics.len() && bar_metrics[id].2;
        let desired = if !can_down {
            Color::srgba(0.25, 0.42, 0.58, 0.35)
        } else if matches!(*inter, Interaction::Hovered | Interaction::Pressed) {
            Color::srgb(1.0, 0.95, 0.45)
        } else {
            Color::srgb(1.0, 0.80, 0.30)
        };
        if color.0 != desired {
            color.0 = desired;
        }
    }

    // 2. Interactive Ship Self-Shadow Mode Toggle Button (Ray-Traced BVH <-> Raster Cascades)
    let mut rt_enabled = ship_shadows.as_ref().map_or(false, |s| s.raytraced_shadows);
    for (interaction, mut bg, mut border) in footer_btns.shadow_btn.iter_mut() {
        let is_pressed = *interaction == Interaction::Pressed;
        if is_pressed && !*prev_shadow_pressed {
            if let Some(ref mut cfg) = ship_shadows {
                cfg.raytraced_shadows = !cfg.raytraced_shadows;
                cfg.auto_configured = true;
                rt_enabled = cfg.raytraced_shadows;
                info!(
                    "[SHADOWS] Ship self-shadows switched to {} (F9 Menu Button)",
                    if rt_enabled {
                        "Ray-Traced BVH"
                    } else {
                        "Raster Cascades"
                    }
                );
            }
        }
        *prev_shadow_pressed = is_pressed;

        match *interaction {
            Interaction::Pressed => {
                *bg = BackgroundColor(Color::srgba(0.10, 0.42, 0.56, 0.95));
                *border = BorderColor(Color::srgb(1.0, 0.9, 0.3));
            }
            Interaction::Hovered => {
                *bg = if rt_enabled {
                    BackgroundColor(Color::srgba(0.08, 0.34, 0.30, 0.92))
                } else {
                    BackgroundColor(Color::srgba(0.08, 0.24, 0.38, 0.90))
                };
                *border = BorderColor(Color::srgb(0.45, 0.95, 1.0));
            }
            Interaction::None => {
                *bg = if rt_enabled {
                    BackgroundColor(Color::srgba(0.05, 0.26, 0.22, 0.85))
                } else {
                    BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.80))
                };
                *border = if rt_enabled {
                    BorderColor(Color::srgb(0.25, 0.95, 0.65))
                } else {
                    BorderColor(Color::srgb(0.25, 0.65, 0.85))
                };
            }
        }
    }
    for mut text in footer_btns.shadow_btn_text.iter_mut() {
        let label = if rt_enabled {
            "SHIP SHADOWS: RAY-TRACED"
        } else {
            "SHIP SHADOWS: RASTER"
        };
        set_text_if_changed(&mut text, label.to_string());
    }

    // 3. Interactive Collision Debug Toggle Button (mirrors F10)
    let mut debug_enabled = collision_debug.as_ref().map_or(false, |d| d.enabled);
    for (interaction, mut bg, mut border) in footer_btns.debug_btn.iter_mut() {
        let is_pressed = *interaction == Interaction::Pressed;
        if is_pressed && !*prev_debug_pressed {
            if let Some(ref mut cfg) = collision_debug {
                cfg.enabled = !cfg.enabled;
                debug_enabled = cfg.enabled;
                info!(
                    "[DEBUG] Collision wireframes: {} (F9 Menu Button)",
                    if debug_enabled { "ENABLED" } else { "DISABLED" }
                );
            }
        }
        *prev_debug_pressed = is_pressed;

        match *interaction {
            Interaction::Pressed => {
                *bg = BackgroundColor(Color::srgba(0.10, 0.42, 0.56, 0.95));
                *border = BorderColor(Color::srgb(1.0, 0.9, 0.3));
            }
            Interaction::Hovered => {
                *bg = if debug_enabled {
                    BackgroundColor(Color::srgba(0.08, 0.34, 0.30, 0.92))
                } else {
                    BackgroundColor(Color::srgba(0.08, 0.24, 0.38, 0.90))
                };
                *border = BorderColor(Color::srgb(0.45, 0.95, 1.0));
            }
            Interaction::None => {
                *bg = if debug_enabled {
                    BackgroundColor(Color::srgba(0.05, 0.26, 0.22, 0.85))
                } else {
                    BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.80))
                };
                *border = if debug_enabled {
                    BorderColor(Color::srgb(0.25, 0.95, 0.65))
                } else {
                    BorderColor(Color::srgb(0.25, 0.65, 0.85))
                };
            }
        }
    }
    for mut text in footer_btns.debug_btn_text.iter_mut() {
        let label = if debug_enabled {
            "COLLISION DEBUG: ON  [F10]"
        } else {
            "COLLISION DEBUG: OFF [F10]"
        };
        set_text_if_changed(&mut text, label.to_string());
    }

    // 4. Interactive Color Legend Side Panel Toggle Button
    for (interaction, mut bg, mut border) in footer_btns.legend_btn.iter_mut() {
        let is_pressed = *interaction == Interaction::Pressed;
        if is_pressed && !*prev_legend_pressed {
            overlay.show_collision_legend = !overlay.show_collision_legend;
        }
        *prev_legend_pressed = is_pressed;

        let open = overlay.show_collision_legend;
        match *interaction {
            Interaction::Pressed => {
                *bg = BackgroundColor(Color::srgba(0.10, 0.42, 0.56, 0.95));
                *border = BorderColor(Color::srgb(1.0, 0.9, 0.3));
            }
            Interaction::Hovered => {
                *bg = if open {
                    BackgroundColor(Color::srgba(0.10, 0.30, 0.48, 0.92))
                } else {
                    BackgroundColor(Color::srgba(0.08, 0.24, 0.38, 0.90))
                };
                *border = BorderColor(Color::srgb(0.45, 0.95, 1.0));
            }
            Interaction::None => {
                *bg = if open {
                    BackgroundColor(Color::srgba(0.06, 0.22, 0.36, 0.88))
                } else {
                    BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.80))
                };
                *border = if open {
                    BorderColor(Color::srgb(0.40, 0.95, 1.0))
                } else {
                    BorderColor(Color::srgb(0.35, 0.78, 1.0))
                };
            }
        }
    }
    for mut text in footer_btns.legend_btn_text.iter_mut() {
        let label = if overlay.show_collision_legend {
            "HIDE LEGEND ◂"
        } else {
            "COLOR LEGEND ▸"
        };
        set_text_if_changed(&mut text, label.to_string());
    }
}

/// Handles clicking and hovering the interactive rolling Target selection buttons (< and >) in the Targeting panel
pub fn target_rolling_button_system(
    mut button_query: Query<
        (
            &Interaction,
            &mut BackgroundColor,
            &mut BorderColor,
            Option<&TargetPrevButton>,
            Option<&TargetNextButton>,
        ),
        (
            Changed<Interaction>,
            Or<(With<TargetPrevButton>, With<TargetNextButton>)>,
        ),
    >,
    mut nav: ResMut<crate::navigation::NavigationComputer>,
) {
    for (interaction, mut bg, mut border, is_prev, is_next) in button_query.iter_mut() {
        match *interaction {
            Interaction::Pressed => {
                if is_prev.is_some() {
                    nav.cycle_target_offset -= 1;
                }
                if is_next.is_some() {
                    nav.cycle_target_offset += 1;
                }
                *bg = BackgroundColor(Color::srgba(0.1, 0.4, 0.6, 0.95));
                *border = BorderColor(Color::srgb(1.0, 0.9, 0.3));
            }
            Interaction::Hovered => {
                *bg = BackgroundColor(Color::srgba(0.08, 0.25, 0.40, 0.85));
                *border = BorderColor(Color::srgb(0.4, 0.9, 1.0));
            }
            Interaction::None => {
                *bg = BackgroundColor(Color::srgba(0.04, 0.12, 0.20, 0.70));
                *border = BorderColor(Color::srgb(0.2, 0.6, 0.8));
            }
        }
    }
}

