use bevy::prelude::*;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use crate::coords::UniversalPosition;
use crate::flight::{Shuttle, SimulationPause};
use crate::relativity::{RelativisticConfig, RelativisticState};

use super::formatting::{format_number_with_commas_2, format_time_scale};
use super::{
    set_text_if_changed, HudDisplayState, SettingsOverlayRoot, SettingsOverlayState,
    SettingsOverlayTelemetryText, TargetNextButton, TargetPrevButton,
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
    texture_streaming: Option<Res<crate::celestial::DynamicTextureStreamingConfig>>,
    ram_cache: Option<Res<crate::celestial::PlanetTextureRamCache>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut root_query: Query<&mut Node, With<SettingsOverlayRoot>>,
    mut telemetry_query: Query<&mut Text, With<SettingsOverlayTelemetryText>>,
) {
    // 1. Sync overlay modal backdrop visibility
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

    if !overlay.visible {
        return;
    }

    let Ok((shuttle, rel_state, _upos)) = shuttle_query.get_single() else {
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

    let universe_str = format!("{} [More Star Systems Planned]", crate::celestial::ACTIVE_SECTOR_LABEL);

    let c_str = if (config.c - crate::relativity::REAL_C).abs() < 1.0 {
        format!("{} m/s [REAL VACUUM c]", format_number_with_commas_2(config.c))
    } else {
        format!("{} m/s [CUSTOM c (Keys 1/2/O/P)]", format_number_with_commas_2(config.c))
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
    let grav_g = grav_mag / 9.80665;
    let grav_str = if grav_mag >= 1_000_000.0 {
        format!("{:.1}M m/s² ({:.2}M g)", grav_mag / 1_000_000.0, grav_g / 1_000_000.0)
    } else if grav_mag >= 1_000.0 {
        format!("{:.1} km/s² ({:.1} g)", grav_mag / 1_000.0, grav_g)
    } else if grav_mag >= 0.01 {
        format!("{:.2} m/s² ({:.2} g)", grav_mag, grav_g)
    } else {
        "0.00 m/s² [ZERO-G / FREE-FALL]".to_string()
    };

    for mut text in telemetry_query.iter_mut() {
        set_text_if_changed(
            &mut text,
            format!(
                "ACTIVE UNIVERSE:     {}\n\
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
                 HUD DISPLAY MODE:     {}\n\
                 AUDIO SOUNDTRACK:     {}\n\
                 DISPLAY REFRESH:      {}",
                universe_str,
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
                format!("{} (I / Shift+I / Ctrl+I)", hud_state.as_ref().map_or("MINIMAL", |h| h.mode.label())),
                audio_str,
                vsync_str,
            ),
        );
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

