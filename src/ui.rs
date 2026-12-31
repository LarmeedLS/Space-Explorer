mod formatting;
mod hud_full;
mod hud_minimal;
mod loading;
mod settings_overlay;
mod update_prompt;

#[cfg_attr(not(test), allow(unused_imports))]
pub use formatting::{
    exact_aberration_cone_deg, exact_delta_to_c, format_aberration_cone_deg, format_accel_with_g,
    format_beta_tape_readout, format_delta_to_c, format_minimal_beta_pct, format_rs_ratio,
    format_speed_near_c, format_time_scale,
};
pub use hud_full::{
    canopy_visor_ui_system, crosshair_hover_system, setup_ui, ship_flashlight_ui_system,
    update_relativistic_gauges_system, update_ui_system,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub use hud_full::{calculate_relativistic_beam_alignment, RelativisticBeamAlignment};
pub use hud_minimal::{
    hud_display_input_system, hud_display_update_system, update_autopilot_banner_system,
};
pub use loading::{
    fade_startup_credits_toast_system, setup_loading_screen, update_loading_screen_system,
};
pub use settings_overlay::{
    settings_overlay_input_system, settings_overlay_interaction_system,
    target_rolling_button_system, update_settings_overlay_system,
};
pub use update_prompt::{setup_update_prompt_ui, update_prompt_ui_system};

use bevy::asset::UntypedAssetId;
use bevy::prelude::*;

#[derive(Component)]
pub struct TelemetryText;

#[derive(Component)]
pub struct FlightModeText;

#[derive(Component)]
pub struct SpacetimeClocksText;

#[derive(Component)]
pub struct NavTelemetryText;

/// UI Marker for the rolling target lock display text
#[derive(Component)]
pub struct NavTargetLockNameText;

/// UI Marker for the Full HUD Top-Center Targeting & Navigation Computer panel container
#[derive(Component)]
pub struct FullNavTargetPanel;

/// Button component to cycle to previous navigation target
#[derive(Component)]
pub struct TargetPrevButton;

/// Button component to cycle to next navigation target
#[derive(Component)]
pub struct TargetNextButton;

#[derive(Component)]
pub struct FlightCrosshairUi;

#[derive(Component)]
pub struct CrosshairHoverText;

#[derive(Component)]
pub struct StartupCreditsToast {
    pub time_remaining: f32,
}

/// An individual asset being tracked for startup loading completion
#[derive(Clone, Debug)]
pub struct TrackedLoadingAsset {
    pub label: String,
    pub id: UntypedAssetId,
}

/// Global resource tracking startup asset loading, glTF instantiation, and the cinematic loading screen
#[derive(Resource)]
pub struct StartupLoadingTracker {
    pub tracked_assets: Vec<TrackedLoadingAsset>,
    pub is_loaded: bool,
    pub warm_up_frames: u32,
    pub opacity: f32,
    pub elapsed: f32,
    pub min_display_time: f32,
}

impl Default for StartupLoadingTracker {
    fn default() -> Self {
        Self {
            tracked_assets: Vec::new(),
            is_loaded: false,
            warm_up_frames: 0,
            opacity: 1.0,
            elapsed: 0.0,
            min_display_time: 0.40,
        }
    }
}

#[derive(Component)]
pub struct LoadingScreenRoot;

#[derive(Component)]
pub struct LoadingScreenPanel;

#[derive(Component)]
pub struct LoadingProgressBarFill;

#[derive(Component)]
pub struct LoadingStatusText;

#[derive(Component)]
pub struct LoadingPercentageText;

#[derive(Component)]
pub struct LoadingScreenText;

/// Dynamic fill bar for the Beta (v/c) velocity tape
#[derive(Component)]
pub struct BetaTapeFill;

/// Numerical label displaying live velocity beta and light-speed percentage
#[derive(Component)]
pub struct BetaTapeText;

/// Logarithmic progression fill bar for the Lorentz gamma factor
#[derive(Component)]
pub struct GammaTapeFill;

/// Cockpit visual alert badge for exponential time dilation thresholds
#[derive(Component)]
pub struct GammaAlertBadge;

/// Text inside the Lorentz gamma alert badge
#[derive(Component)]
pub struct GammaAlertText;

/// Aperture fill bar for the relativistic aberration searchlight cone
#[derive(Component)]
pub struct AberrationConeFill;

/// Text readout for the forward relativistic aberration cone opening angle
#[derive(Component)]
pub struct AberrationConeText;

/// Text status readout for the active Canopy Visor / Polarized Solar Filter
#[derive(Component)]
pub struct VisorStatusText;

/// Text status readout for the active Bow Floodlights / Searchlights in Full HUD mode
#[derive(Component)]
pub struct FlashlightStatusText;

/// Fullscreen Screen-Space Visor Tint Overlay
#[derive(Component)]
pub struct VisorScreenOverlay;

/// Active HUD display mode: Minimal essential info (default), Full telemetry, or completely Hidden
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Reflect)]
pub enum HudDisplayMode {
    /// Complete scientific telemetry panels, gauges, orbital radar, clocks, and controls bar
    Full,
    /// Compact, unobtrusive flight HUD showing only essential telemetry (speed, β/γ, altitude, target, clocks)
    #[default]
    Minimal,
    /// Pure game view — 100% of HUD panels, reticles, crosshair, and bars hidden
    Hidden,
}

impl HudDisplayMode {
    pub fn label(&self) -> &'static str {
        match self {
            HudDisplayMode::Full => "FULL",
            HudDisplayMode::Minimal => "MINIMAL",
            HudDisplayMode::Hidden => "HIDDEN",
        }
    }
}

/// Resource managing the active HUD display mode (Hotkeys: I next, Shift+I previous, Ctrl+I hide/show)
#[derive(Resource, Debug, Clone)]
pub struct HudDisplayState {
    pub mode: HudDisplayMode,
    /// Remembers the last visible mode (Minimal or Full) so Ctrl+I restores it cleanly
    pub last_visible_mode: HudDisplayMode,
}

impl Default for HudDisplayState {
    fn default() -> Self {
        Self {
            mode: HudDisplayMode::Minimal,
            last_visible_mode: HudDisplayMode::Minimal,
        }
    }
}

impl HudDisplayState {
    /// Cycles forward: Minimal (Simple) -> Hidden (None) -> Full -> Minimal
    pub fn cycle(&mut self) {
        self.mode = match self.mode {
            HudDisplayMode::Minimal => {
                self.last_visible_mode = HudDisplayMode::Minimal;
                HudDisplayMode::Hidden
            }
            HudDisplayMode::Hidden => {
                self.last_visible_mode = HudDisplayMode::Full;
                HudDisplayMode::Full
            }
            HudDisplayMode::Full => {
                self.last_visible_mode = HudDisplayMode::Minimal;
                HudDisplayMode::Minimal
            }
        };
    }

    /// Cycles backward (Shift+I): Minimal (Simple) -> Full -> Hidden (None) -> Minimal
    pub fn cycle_prev(&mut self) {
        self.mode = match self.mode {
            HudDisplayMode::Minimal => {
                self.last_visible_mode = HudDisplayMode::Full;
                HudDisplayMode::Full
            }
            HudDisplayMode::Full => {
                self.last_visible_mode = HudDisplayMode::Full;
                HudDisplayMode::Hidden
            }
            HudDisplayMode::Hidden => {
                self.last_visible_mode = HudDisplayMode::Minimal;
                HudDisplayMode::Minimal
            }
        };
    }

    /// Instantly toggles between Hidden and the last active visible mode (Minimal or Full) via Ctrl+I
    pub fn toggle_hidden(&mut self) {
        if self.mode == HudDisplayMode::Hidden {
            self.mode = match self.last_visible_mode {
                HudDisplayMode::Hidden => HudDisplayMode::Minimal,
                other => other,
            };
        } else {
            self.last_visible_mode = self.mode;
            self.mode = HudDisplayMode::Hidden;
        }
    }
}

/// Marker for HUD containers shown only in Full HUD mode (top full panels & bottom controls bar)
#[derive(Component)]
pub struct FullHudElement;

/// Root container for the compact Minimal HUD top bar
#[derive(Component)]
pub struct MinimalHudRoot;

/// Top-left compact kinematics text in Minimal HUD mode
#[derive(Component)]
pub struct MinimalKinematicsText;

/// Top-center compact target lock container in Minimal HUD mode
#[derive(Component)]
pub struct MinimalTargetBox;

/// Top-center compact target lock text in Minimal HUD mode
#[derive(Component)]
pub struct MinimalTargetText;

/// Top-right compact clocks & FPS text in Minimal HUD mode
#[derive(Component)]
pub struct MinimalMetricsText;

/// Centered Autopilot status & predictive flight-plan banner container
#[derive(Component)]
pub struct AutopilotBannerRoot;

/// Headline text inside the centered Autopilot HUD banner
#[derive(Component)]
pub struct AutopilotBannerTitleText;

/// Explanatory telemetry details shown inside the centered Autopilot banner (Full HUD only)
#[derive(Component)]
pub struct AutopilotBannerDetailText;

/// Compact Autopilot / Occlusion pill docked directly beneath the Minimal Top-Center Target Pill
#[derive(Component)]
pub struct MinimalAutopilotBannerRoot;

/// Single-line text inside the Minimal HUD docked Autopilot / Occlusion pill
#[derive(Component)]
pub struct MinimalAutopilotBannerText;

/// Resource managing visibility of the Cockpit MFD Settings & Help Overlay (Hotkey: F9)
#[derive(Resource, Debug, Clone, Default)]
pub struct SettingsOverlayState {
    pub visible: bool,
    pub just_closed: bool,
    pub show_collision_legend: bool,
}

/// Root backdrop container for the Settings & Keybindings MFD Overlay
#[derive(Component)]
pub struct SettingsOverlayRoot;

/// Scrollable column viewport inside the MFD Settings Overlay (mouse wheel + Up/Down arrows)
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingsOverlayScrollArea(pub u8);

/// Vertical scrollbar rail container paired with a `SettingsOverlayScrollArea(id)`
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingsScrollbarTrack(pub u8);

/// Sliding thumb inside a `SettingsScrollbarTrack(id)`
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingsScrollThumb(pub u8);

/// Up-arrow indicator & button at the top of a `SettingsScrollbarTrack(id)`
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingsScrollArrowUp(pub u8);

/// Down-arrow indicator & button at the bottom of a `SettingsScrollbarTrack(id)`
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingsScrollArrowDown(pub u8);

/// Live simulation telemetry text entity inside the MFD Settings Overlay
#[derive(Component)]
pub struct SettingsOverlayTelemetryText;

/// Live space region text readout inside the MFD Settings Overlay bottom action bar
#[derive(Component)]
pub struct SettingsOverlayRegionText;

/// Interactive MFD button toggling the 3D collision-model debug overlay (mirrors F10)
#[derive(Component)]
pub struct CollisionDebugToggleButton;

/// Label text inside the MFD collision-debug toggle button
#[derive(Component)]
pub struct CollisionDebugToggleButtonText;

/// Interactive MFD button toggling the Collision Wireframe Color Legend side panel beside F9
#[derive(Component)]
pub struct CollisionLegendToggleButton;

/// Label text inside the MFD color-legend toggle button
#[derive(Component)]
pub struct CollisionLegendToggleButtonText;

/// Interactive MFD button toggling between Software-BVH Ray-Traced and Raster Ship Self-Shadows
#[derive(Component)]
pub struct ShipShadowModeToggleButton;

/// Label text inside the MFD ship-shadow mode toggle button
#[derive(Component)]
pub struct ShipShadowModeToggleButtonText;

/// Separate side panel rendered beside the F9 MFD menu explaining collision wireframe colors
#[derive(Component)]
pub struct CollisionLegendPanel;


#[inline]
pub(crate) fn set_text_if_changed(text: &mut Mut<Text>, new_val: String) {
    if text.as_ref().0 != new_val {
        text.0 = new_val;
    }
}

#[inline]
pub(crate) fn clear_text_if_nonempty(text: &mut Mut<Text>) {
    if !text.as_ref().0.is_empty() {
        text.0.clear();
    }
}

#[inline]
pub(crate) fn set_node_width_if_changed(node: &mut Mut<Node>, new_width: Val) {
    if node.as_ref().width != new_width {
        node.width = new_width;
    }
}

#[inline]
pub(crate) fn set_text_color_if_changed(color: &mut Mut<TextColor>, new_color: Color) {
    if color.as_ref().0 != new_color {
        color.0 = new_color;
    }
}


#[cfg(test)]
mod tests;
