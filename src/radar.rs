use std::f64::consts::PI;

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::math::DVec3;
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::ui::RelativeCursorPosition;
use bevy::window::{CursorGrabMode, PrimaryWindow};

use crate::celestial::{
    BodyVelocity, CelestialBody, EllipsoidRadii, KeplerOrbit, NavTarget, SatelliteOrbit,
    ASTRONOMICAL_UNIT,
};
use crate::coords::UniversalPosition;
use crate::flight::{
    compute_relativistic_circular_orbit_speed, initiate_target_alignment, AutopilotMode,
    AutopilotPhase, Shuttle,
};
use crate::navigation::NavigationComputer;
use crate::raytrace::GravitatingCompactObject;

pub const RADAR_PIXEL_SIZE: usize = 280;
pub const RADAR_CX: f32 = 140.0;
pub const RADAR_CY: f32 = 140.0;
pub const RADAR_MAX_R: f32 = 132.0;

/// Double-click time threshold window (in seconds) for targeting and auto-aiming at celestial bodies on the radar map.
/// Adjust this value to require faster (< 0.30s) or more relaxed (> 0.40s) double-clicking.
pub const MAP_DOUBLE_CLICK_WINDOW_SECS: f64 = 0.35;

/// Root UI panel container for the Orbital Radar Map
#[derive(Component)]
pub struct OrbitalRadarRoot;

/// Image node component displaying the dynamic rasterized radar texture
#[derive(Component)]
pub struct OrbitalRadarImageNode;

/// Telemetry text readout below the radar scope
#[derive(Component)]
pub struct OrbitalRadarTelemetryText;

/// Zoom focus modes for the orbital radar
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RadarZoomMode {
    #[default]
    ShipAuto,    // Automatically zooms to match the shuttle's region in the solar system
    TargetFocus, // Automatically zooms to the locked target's orbital scale (independent of ship position)
    Manual,      // Manual scroll zoom in Free Mouse mode; persists until Shift+N resets to auto
}

/// Global resource tracking orbital radar display state, dynamic zoom, and mouse hover/selection
#[derive(Resource)]
pub struct OrbitalRadarState {
    pub image_handle: Handle<Image>,
    pub current_radius_m: f64,
    pub target_radius_m: f64,
    pub visible: bool,
    pub zoom_mode: RadarZoomMode,
    pub tier_name: String,
    pub is_hovered: bool,
    pub hovered_body_name: Option<String>,
    pub last_click_time_secs: f64,
    pub last_clicked_entity: Option<Entity>,
    /// Optional celestial entity placed at the center of the radar scope (`None` = Sol at world origin).
    /// Right-clicking the radar centers on the hovered body or locked target; right-clicking again returns to Sol.
    pub center_entity: Option<Entity>,
    /// Pre-rendered static scope background (navy disc, outer rim, concentric range rings, Sol axes)
    pub static_bg: Vec<u8>,
    /// Cached `static_bg` + Keplerian planetary orbit ellipses + Sol disc for `(cached_orbit_radius_m, cached_orbit_target, cached_orbit_center)`
    pub orbit_cache: Vec<u8>,
    pub cached_orbit_radius_m: f64,
    pub cached_orbit_target: Option<Entity>,
    pub cached_orbit_center: DVec3,
    pub cached_orbit_time_s: f64,
    pub last_raster_secs: f64,
    pub last_rendered_target: Option<Entity>,
    pub last_rendered_center: Option<Entity>,
    pub last_rendered_hover: Option<String>,
    pub last_rendered_heading: f32,
    pub was_visible: bool,
}

impl Default for OrbitalRadarState {
    fn default() -> Self {
        Self {
            image_handle: Handle::default(),
            current_radius_m: 2.2 * ASTRONOMICAL_UNIT,
            target_radius_m: 2.2 * ASTRONOMICAL_UNIT,
            visible: true,
            zoom_mode: RadarZoomMode::ShipAuto,
            tier_name: "INNER / TERRESTRIAL".to_string(),
            is_hovered: false,
            hovered_body_name: None,
            last_click_time_secs: -100.0,
            last_clicked_entity: None,
            center_entity: None,
            static_bg: Vec::new(),
            orbit_cache: Vec::new(),
            cached_orbit_radius_m: -1.0,
            cached_orbit_target: None,
            cached_orbit_center: DVec3::splat(f64::NAN),
            cached_orbit_time_s: f64::NAN,
            last_raster_secs: -100.0,
            last_rendered_target: None,
            last_rendered_center: None,
            last_rendered_hover: None,
            last_rendered_heading: f32::NAN,
            was_visible: false,
        }
    }
}

/// Pre-renders the static radar scope background (navy interior, glowing outer rim, corner padding,
/// 3 concentric range rings, and Sol crosshair axes) ONCE at startup so redraws become a fast `memcpy`.
pub fn build_static_radar_background() -> Vec<u8> {
    let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];

    // 1. Scope Background, Outer Rim & Corner Padding
    for y in 0..RADAR_PIXEL_SIZE {
        for x in 0..RADAR_PIXEL_SIZE {
            let dx = x as f32 - RADAR_CX;
            let dy = y as f32 - RADAR_CY;
            let r2 = dx * dx + dy * dy;
            let idx = (y * RADAR_PIXEL_SIZE + x) * 4;

            if r2 <= RADAR_MAX_R * RADAR_MAX_R {
                buf[idx] = 6;
                buf[idx + 1] = 10;
                buf[idx + 2] = 20;
                buf[idx + 3] = 230;
            } else if r2 <= (RADAR_MAX_R + 1.5) * (RADAR_MAX_R + 1.5) {
                buf[idx] = 45;
                buf[idx + 1] = 140;
                buf[idx + 2] = 220;
                buf[idx + 3] = 180;
            } else {
                buf[idx] = 3;
                buf[idx + 1] = 5;
                buf[idx + 2] = 10;
                buf[idx + 3] = 240;
            }
        }
    }

    // 2. Concentric Range Rings (at 33%, 66%, and 100% of max radius)
    for fraction in [0.33f32, 0.66f32, 1.00f32] {
        let r = RADAR_MAX_R * fraction;
        let ring_steps = (r * 3.5) as usize;
        for i in 0..ring_steps {
            if i % 3 != 0 {
                let th = (i as f32) * 2.0 * std::f32::consts::PI / (ring_steps as f32);
                let px = (RADAR_CX + r * th.cos()).round() as i32;
                let py = (RADAR_CY + r * th.sin()).round() as i32;
                put_pixel(&mut buf, px, py, [35, 75, 115, 80]);
            }
        }
    }

    // 3. Sol Crosshair (Central axes through Sol with 6px center gap)
    for i in 6..(RADAR_MAX_R as i32) {
        let faint_sol_axis = [30, 65, 100, 65];
        put_pixel(&mut buf, RADAR_CX as i32 + i, RADAR_CY as i32, faint_sol_axis);
        put_pixel(&mut buf, RADAR_CX as i32 - i, RADAR_CY as i32, faint_sol_axis);
        put_pixel(&mut buf, RADAR_CX as i32, RADAR_CY as i32 + i, faint_sol_axis);
        put_pixel(&mut buf, RADAR_CX as i32, RADAR_CY as i32 - i, faint_sol_axis);
    }

    buf
}

/// Initializes the Orbital Radar texture buffer and returns the resource state to insert
pub fn init_orbital_radar(images: &mut ResMut<Assets<Image>>) -> OrbitalRadarState {
    let static_bg = build_static_radar_background();
    let image = Image::new(
        Extent3d {
            width: RADAR_PIXEL_SIZE as u32,
            height: RADAR_PIXEL_SIZE as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        static_bg.clone(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    let image_handle = images.add(image);

    OrbitalRadarState {
        image_handle,
        static_bg,
        ..default()
    }
}

/// Spawns the Orbital Radar Map UI panel docked inside the left column below Avionics
pub fn setup_radar_ui(
    image_handle: &Handle<Image>,
    font_sans: &Handle<Font>,
    font_mono: &Handle<Font>,
    left_col: &mut ChildBuilder,
) {
    // Spawn Radar Panel with relative flex positioning (flows naturally below Avionics, preventing overlap)
    left_col.spawn((
        OrbitalRadarRoot,
        Node {
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(Val::Px(8.0)),
            row_gap: Val::Px(4.0),
            border: UiRect::all(Val::Px(1.0)),
            width: Val::Px(298.0),
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.02, 0.04, 0.08, 0.88)),
        BorderColor(Color::srgba(0.2, 0.6, 1.0, 0.5)),
    ))
    .with_children(|panel| {
        // Header
        panel.spawn((
            Text::new("UNIVERSAL ORBITAL RADAR"),
            TextFont {
                font: font_sans.clone(),
                font_size: 11.5,
                ..default()
            },
            TextColor(Color::srgb(0.35, 0.85, 1.0)),
        ));

        // Radar Canvas Display with RelativeCursorPosition for pixel-exact cursor tracking
        panel.spawn((
            OrbitalRadarImageNode,
            ImageNode {
                image: image_handle.clone(),
                ..default()
            },
            Node {
                width: Val::Px(280.0),
                height: Val::Px(280.0),
                border: UiRect::all(Val::Px(1.0)),
                ..default()
            },
            BorderColor(Color::srgba(0.15, 0.45, 0.8, 0.4)),
            RelativeCursorPosition::default(),
            Interaction::default(),
        ));

        // Scale & Telemetry Text Readout
        panel.spawn((
            OrbitalRadarTelemetryText,
            Text::new("SCALE: 2.20 AU [INNER] • AUTO (SHIP)\nSOL: 1.00 AU | SHIP: (X: +1.00 AU, Z: 0.00 AU)"),
            TextFont {
                font: font_mono.clone(),
                font_size: 9.5,
                ..default()
            },
            TextLayout::new_with_justify(JustifyText::Center),
            TextColor(Color::srgba(0.75, 0.9, 1.0, 0.9)),
        ));
    });
}

/// Helper function returning standard color for celestial bodies on the radar
pub fn planet_radar_color(name: &str) -> [u8; 4] {
    match name {
        "Sol" => [255, 230, 90, 255],        // Golden yellow
        "Mercury" => [175, 175, 185, 255],   // Slate grey
        "Venus" => [235, 210, 160, 255],     // Pale amber
        "Earth" | "Terra" => [75, 160, 240, 255], // Azure blue
        "Mars" | "Ares" => [225, 90, 70, 255],    // Rust red
        "Phobos" => [185, 165, 150, 255],         // Dusty regolith grey-brown
        "Deimos" => [175, 160, 148, 255],         // Pale carbonaceous dust
        "Ceres" => [175, 175, 175, 255],     // Stone grey
        "Jupiter" | "Chronos" => [225, 190, 150, 255], // Cream / banded beige
        "Saturn" => [230, 200, 130, 255],    // Pale gold
        "Uranus" => [115, 220, 245, 255],    // Cyan
        "Neptune" => [60, 135, 255, 255],    // Deep azure
        "Pluto" => [200, 180, 220, 255],     // Icy lavender
        "Haumea" => [225, 235, 230, 255],    // Elongated egg white
        "Makemake" => [225, 150, 120, 255],  // Terracotta
        "Eris" => [240, 240, 240, 255],      // Snow white
        "Gonggong" => [210, 140, 90, 255],   // Reddish brown
        "Sedna" => [200, 75, 45, 255],       // Crimson red
        "Farfarout" => [160, 130, 140, 255], // Muted mauve
        "Planet Nine" => [140, 70, 210, 255], // Deep purple
        "Sagittarius A*" => [255, 130, 40, 255], // Accretion amber-orange
        "Star S4714" => [205, 232, 255, 255],    // Fast A0V/B9V diamond blue-white
        "Star S2" => [145, 200, 255, 255],       // Hot B0V blue-white
        "Gaia BH1" => [225, 110, 255, 255],      // Relativistic violet
        "RX J1856.5-3754" => [120, 240, 255, 255], // Neutron cyan-white
        _ => [180, 210, 230, 255],           // Default sci-fi blue
    }
}

#[inline(always)]
fn put_pixel(buf: &mut [u8], x: i32, y: i32, color: [u8; 4]) {
    if x >= 0 && x < RADAR_PIXEL_SIZE as i32 && y >= 0 && y < RADAR_PIXEL_SIZE as i32 {
        let idx = ((y as usize) * RADAR_PIXEL_SIZE + (x as usize)) * 4;
        let alpha = color[3] as u32;
        if alpha == 255 {
            buf[idx] = color[0];
            buf[idx + 1] = color[1];
            buf[idx + 2] = color[2];
            buf[idx + 3] = 255;
        } else if alpha > 0 {
            let inv_alpha = 255 - alpha;
            buf[idx] = ((color[0] as u32 * alpha + buf[idx] as u32 * inv_alpha) / 255) as u8;
            buf[idx + 1] = ((color[1] as u32 * alpha + buf[idx + 1] as u32 * inv_alpha) / 255) as u8;
            buf[idx + 2] = ((color[2] as u32 * alpha + buf[idx + 2] as u32 * inv_alpha) / 255) as u8;
            buf[idx + 3] = (alpha + (buf[idx + 3] as u32 * inv_alpha) / 255).min(255) as u8;
        }
    }
}

/// Liang-Barsky clip of a 2D line segment against `[0, RADAR_PIXEL_SIZE - 1]^2` so zooming tightly
/// onto a planet (where outer solar-system orbits span millions of pixels) never stalls Bresenham.
fn clip_line_to_radar(x0: f64, y0: f64, x1: f64, y1: f64) -> Option<(i32, i32, i32, i32)> {
    let min_b = 0.0_f64;
    let max_b = (RADAR_PIXEL_SIZE - 1) as f64;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, x0 - min_b),
        (dx, max_b - x0),
        (-dy, y0 - min_b),
        (dy, max_b - y0),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }

    let cx0 = (x0 + t0 * dx).round() as i32;
    let cy0 = (y0 + t0 * dy).round() as i32;
    let cx1 = (x0 + t1 * dx).round() as i32;
    let cy1 = (y0 + t1 * dy).round() as i32;
    Some((cx0, cy0, cx1, cy1))
}

fn draw_line(buf: &mut [u8], x0_in: i32, y0_in: i32, x1_in: i32, y1_in: i32, color: [u8; 4]) {
    let Some((mut x0, mut y0, x1, y1)) =
        clip_line_to_radar(x0_in as f64, y0_in as f64, x1_in as f64, y1_in as f64)
    else {
        return;
    };
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        let cx_diff = x0 as f32 - RADAR_CX;
        let cy_diff = y0 as f32 - RADAR_CY;
        if cx_diff * cx_diff + cy_diff * cy_diff <= (RADAR_MAX_R + 1.0) * (RADAR_MAX_R + 1.0) {
            put_pixel(buf, x0, y0, color);
        }

        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn draw_line_f64(buf: &mut [u8], x0: f64, y0: f64, x1: f64, y1: f64, color: [u8; 4]) {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let Some((cx0, cy0, cx1, cy1)) = clip_line_to_radar(x0, y0, x1, y1) else {
        return;
    };
    draw_line(buf, cx0, cy0, cx1, cy1, color);
}

fn draw_disc(buf: &mut [u8], cx: i32, cy: i32, r: i32, color: [u8; 4]) {
    if r <= 0 {
        return;
    }
    let min_x = (cx - r).max(0);
    let max_x = (cx + r).min(RADAR_PIXEL_SIZE as i32 - 1);
    let min_y = (cy - r).max(0);
    let max_y = (cy + r).min(RADAR_PIXEL_SIZE as i32 - 1);
    let r2 = (r as i64) * (r as i64);
    let scope_r2 = (RADAR_MAX_R + 2.0) * (RADAR_MAX_R + 2.0);
    for py in min_y..=max_y {
        let dy = (py - cy) as i64;
        let r_diff_y = py as f32 - RADAR_CY;
        for px in min_x..=max_x {
            let dx = (px - cx) as i64;
            if dx * dx + dy * dy <= r2 {
                let r_diff_x = px as f32 - RADAR_CX;
                if r_diff_x * r_diff_x + r_diff_y * r_diff_y <= scope_r2 {
                    put_pixel(buf, px, py, color);
                }
            }
        }
    }
}

/// Draws a true-to-scale anti-aliased celestial disk (filled interior + crisp limb outline)
/// clipped strictly to the circular radar scope in O(visible radar pixels), safe even when
/// zoomed right onto a planet surface or Black Hole Event Horizon (`r_px >> RADAR_PIXEL_SIZE`).
fn draw_scaled_body_disc(
    buf: &mut [u8],
    cx: f64,
    cy: f64,
    r_px: f64,
    fill_color: [u8; 4],
    rim_color: [u8; 4],
) {
    if r_px <= 0.5 {
        return;
    }
    let r_outer = r_px + 0.75;
    let min_x = ((cx - r_outer).floor() as i32).max(0);
    let max_x = ((cx + r_outer).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let min_y = ((cy - r_outer).floor() as i32).max(0);
    let max_y = ((cy + r_outer).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let scope_r2 = (RADAR_MAX_R + 0.5) * (RADAR_MAX_R + 0.5);
    let rim_inner = (r_px - 1.35).max(0.0);

    for py in min_y..=max_y {
        let r_diff_y = py as f32 - RADAR_CY;
        let r_diff_y2 = r_diff_y * r_diff_y;
        let dy = py as f64 - cy;
        let dy2 = dy * dy;
        for px in min_x..=max_x {
            let r_diff_x = px as f32 - RADAR_CX;
            if r_diff_x * r_diff_x + r_diff_y2 > scope_r2 {
                continue;
            }
            let dx = px as f64 - cx;
            let d2 = dx * dx + dy2;
            if d2 > r_outer * r_outer {
                continue;
            }
            let d = d2.sqrt();
            let cov = ((r_px + 0.5) - d).clamp(0.0, 1.0) as f32;
            if cov <= 0.001 {
                continue;
            }
            let base = if d >= rim_inner { rim_color } else { fill_color };
            let alpha = ((base[3] as f32) * cov).round() as u8;
            if alpha > 0 {
                put_pixel(buf, px, py, [base[0], base[1], base[2], alpha]);
            }
        }
    }
}

/// Draws a soft translucent annular accretion-disk band (`r_in_px .. r_out_px`) around a
/// Black Hole when zoomed in closely, clipped strictly to the radar scope.
fn draw_accretion_annulus(
    buf: &mut [u8],
    cx: f64,
    cy: f64,
    r_in_px: f64,
    r_out_px: f64,
    color: [u8; 4],
) {
    if r_out_px <= r_in_px + 0.5 || r_out_px <= 3.0 {
        return;
    }
    let min_x = ((cx - r_out_px).floor() as i32).max(0);
    let max_x = ((cx + r_out_px).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let min_y = ((cy - r_out_px).floor() as i32).max(0);
    let max_y = ((cy + r_out_px).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let scope_r2 = (RADAR_MAX_R + 0.5) * (RADAR_MAX_R + 0.5);
    let span = (r_out_px - r_in_px).max(1.0);
    let r_in2 = r_in_px * r_in_px;
    let r_out2 = r_out_px * r_out_px;

    for py in min_y..=max_y {
        let r_diff_y = py as f32 - RADAR_CY;
        let r_diff_y2 = r_diff_y * r_diff_y;
        let dy = py as f64 - cy;
        let dy2 = dy * dy;
        for px in min_x..=max_x {
            let r_diff_x = px as f32 - RADAR_CX;
            if r_diff_x * r_diff_x + r_diff_y2 > scope_r2 {
                continue;
            }
            let dx = px as f64 - cx;
            let d2 = dx * dx + dy2;
            if d2 < r_in2 || d2 > r_out2 {
                continue;
            }
            let d = d2.sqrt();
            let u = ((d - r_in_px) / span).clamp(0.0, 1.0) as f32;
            let inner_ramp = (u / 0.10).clamp(0.0, 1.0);
            let inner_s = inner_ramp * inner_ramp * (3.0 - 2.0 * inner_ramp);
            let falloff = (1.0 - u) * (1.0 - u) * inner_s;
            let alpha = ((color[3] as f32) * falloff).round() as u8;
            if alpha > 0 {
                put_pixel(buf, px, py, [color[0], color[1], color[2], alpha]);
            }
        }
    }
}

fn draw_circle_outline(buf: &mut [u8], cx: i32, cy: i32, r: i32, color: [u8; 4]) {
    if r <= 0 {
        return;
    }
    let scope_r2 = (RADAR_MAX_R + 2.0) * (RADAR_MAX_R + 2.0);
    if r > 220 {
        // Large clipped arc: scan only visible radar pixels along the 1px ring band
        let rf = r as f64;
        let min_x = (cx - r - 1).max(0);
        let max_x = (cx + r + 1).min(RADAR_PIXEL_SIZE as i32 - 1);
        let min_y = (cy - r - 1).max(0);
        let max_y = (cy + r + 1).min(RADAR_PIXEL_SIZE as i32 - 1);
        let r_lo2 = (rf - 0.85).max(0.0).powi(2);
        let r_hi2 = (rf + 0.85).powi(2);
        for py in min_y..=max_y {
            let r_diff_y = py as f32 - RADAR_CY;
            let dy = (py - cy) as f64;
            for px in min_x..=max_x {
                let r_diff_x = px as f32 - RADAR_CX;
                if r_diff_x * r_diff_x + r_diff_y * r_diff_y > scope_r2 {
                    continue;
                }
                let dx = (px - cx) as f64;
                let d2 = dx * dx + dy * dy;
                if d2 >= r_lo2 && d2 <= r_hi2 {
                    put_pixel(buf, px, py, color);
                }
            }
        }
        return;
    }
    let steps = (r * 6).max(20) as usize;
    for i in 0..steps {
        let th = (i as f32) * 2.0 * std::f32::consts::PI / (steps as f32);
        let px = (cx as f32 + (r as f32) * th.cos()).round() as i32;
        let py = (cy as f32 + (r as f32) * th.sin()).round() as i32;
        let r_diff_x = px as f32 - RADAR_CX;
        let r_diff_y = py as f32 - RADAR_CY;
        if r_diff_x * r_diff_x + r_diff_y * r_diff_y <= scope_r2 {
            put_pixel(buf, px, py, color);
        }
    }
}

/// Draws the exact top-down (XZ) orthographic silhouette of a rotating 3D triaxial ellipsoid
/// (`EllipsoidRadii` without irregular heightmap: Haumea, Methone, Proteus, future oblate stars
/// like Vega/Altair) with uniform anti-aliased limb width in O(visible radar pixels).
fn draw_scaled_ellipsoid_disc(
    buf: &mut [u8],
    cx: f64,
    cy: f64,
    radii_m: DVec3,
    rot: bevy::math::DQuat,
    px_per_m: f64,
    fill_color: [u8; 4],
    rim_color: [u8; 4],
) {
    let ax = rot * DVec3::new(radii_m.x * px_per_m, 0.0, 0.0);
    let ay = rot * DVec3::new(0.0, radii_m.y * px_per_m, 0.0);
    let az = rot * DVec3::new(0.0, 0.0, radii_m.z * px_per_m);

    // Exact 2x2 projected covariance M = sum_k (a_k.xz)(a_k.xz)^T
    let m_xx = ax.x * ax.x + ay.x * ay.x + az.x * az.x;
    let m_xz = ax.x * ax.z + ay.x * ay.z + az.x * az.z;
    let m_zz = ax.z * ax.z + ay.z * ay.z + az.z * az.z;
    let det = m_xx * m_zz - m_xz * m_xz;
    if det <= 1e-6 {
        return;
    }
    let inv_det = 1.0 / det;
    let inv_xx = m_zz * inv_det;
    let inv_xz = -m_xz * inv_det;
    let inv_zz = m_xx * inv_det;

    let half_x = m_xx.sqrt() + 1.5;
    let half_z = m_zz.sqrt() + 1.5;
    let min_x = ((cx - half_x).floor() as i32).max(0);
    let max_x = ((cx + half_x).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let min_y = ((cy - half_z).floor() as i32).max(0);
    let max_y = ((cy + half_z).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let scope_r2 = (RADAR_MAX_R + 0.5) * (RADAR_MAX_R + 0.5);

    for py in min_y..=max_y {
        let r_diff_y = py as f32 - RADAR_CY;
        let r_diff_y2 = r_diff_y * r_diff_y;
        let dz = py as f64 - cy;
        for px in min_x..=max_x {
            let r_diff_x = px as f32 - RADAR_CX;
            if r_diff_x * r_diff_x + r_diff_y2 > scope_r2 {
                continue;
            }
            let dx = px as f64 - cx;
            let q = inv_xx * dx * dx + 2.0 * inv_xz * dx * dz + inv_zz * dz * dz;
            if q > 2.25 {
                continue;
            }
            // Exact first-order Euclidean pixel signed distance to the rotated ellipse boundary
            let gx = inv_xx * dx + inv_xz * dz;
            let gz = inv_xz * dx + inv_zz * dz;
            let g_len = (gx * gx + gz * gz).sqrt();
            let signed_px = if g_len > 1e-9 {
                let s = q.sqrt();
                (s - 1.0) * s / g_len
            } else {
                -half_x.min(half_z)
            };
            let cov = (0.5 - signed_px).clamp(0.0, 1.0) as f32;
            if cov <= 0.001 {
                continue;
            }
            let base = if signed_px >= -1.35 {
                rim_color
            } else {
                fill_color
            };
            let alpha = ((base[3] as f32) * cov).round() as u8;
            if alpha > 0 {
                put_pixel(buf, px, py, [base[0], base[1], base[2], alpha]);
            }
        }
    }
}

/// Draws the exact rotating top-down (XZ) silhouette of an irregular 3D heightmap body
/// (e.g. NASA's Phobos & Deimos) by sampling its live rotated `EllipsoidRadii` surface envelope
/// around 72 azimuths across 7 elevation latitudes.
fn draw_irregular_silhouette_disc(
    buf: &mut [u8],
    cx: f64,
    cy: f64,
    ell: &EllipsoidRadii,
    rot: bevy::math::DQuat,
    px_per_m: f64,
    fill_color: [u8; 4],
    rim_color: [u8; 4],
) {
    const N_AZ: usize = 72;
    const LATS: [f64; 7] = [-1.05, -0.70, -0.35, 0.0, 0.35, 0.70, 1.05];
    let inv_rot = rot.inverse();
    let mut r_profile = [0.0_f64; N_AZ];
    let mut max_r_px = 0.0_f64;

    for (i, slot) in r_profile.iter_mut().enumerate() {
        let phi = (i as f64) * std::f64::consts::TAU / (N_AZ as f64);
        let (sp, cp) = phi.sin_cos();
        let mut best_r = 0.0_f64;
        for &lat in &LATS {
            let (sl, cl) = lat.sin_cos();
            let w_dir = DVec3::new(cl * cp, sl, cl * sp);
            let l_dir = inv_rot * w_dir;
            let r_surf = ell.surface_radius_in_local_dir(l_dir);
            let p_w = rot * (l_dir * r_surf);
            let r_xz = (p_w.x * p_w.x + p_w.z * p_w.z).sqrt() * px_per_m;
            if r_xz > best_r {
                best_r = r_xz;
            }
        }
        *slot = best_r;
        if best_r > max_r_px {
            max_r_px = best_r;
        }
    }

    if max_r_px <= 0.5 {
        return;
    }
    let r_bound = max_r_px + 1.5;
    let min_x = ((cx - r_bound).floor() as i32).max(0);
    let max_x = ((cx + r_bound).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let min_y = ((cy - r_bound).floor() as i32).max(0);
    let max_y = ((cy + r_bound).ceil() as i32).min(RADAR_PIXEL_SIZE as i32 - 1);
    let scope_r2 = (RADAR_MAX_R + 0.5) * (RADAR_MAX_R + 0.5);
    let r_bound2 = r_bound * r_bound;

    for py in min_y..=max_y {
        let r_diff_y = py as f32 - RADAR_CY;
        let r_diff_y2 = r_diff_y * r_diff_y;
        let dz = py as f64 - cy;
        let dz2 = dz * dz;
        for px in min_x..=max_x {
            let r_diff_x = px as f32 - RADAR_CX;
            if r_diff_x * r_diff_x + r_diff_y2 > scope_r2 {
                continue;
            }
            let dx = px as f64 - cx;
            let d2 = dx * dx + dz2;
            if d2 > r_bound2 {
                continue;
            }
            let d = d2.sqrt();
            let az = dz.atan2(dx).rem_euclid(std::f64::consts::TAU);
            let f_idx = az * (N_AZ as f64) / std::f64::consts::TAU;
            let i0 = (f_idx.floor() as usize) % N_AZ;
            let i1 = (i0 + 1) % N_AZ;
            let frac = f_idx - f_idx.floor();
            let r_edge = r_profile[i0] * (1.0 - frac) + r_profile[i1] * frac;
            let signed_px = d - r_edge;
            let cov = (0.5 - signed_px).clamp(0.0, 1.0) as f32;
            if cov <= 0.001 {
                continue;
            }
            let base = if signed_px >= -1.35 {
                rim_color
            } else {
                fill_color
            };
            let alpha = ((base[3] as f32) * cov).round() as u8;
            if alpha > 0 {
                put_pixel(buf, px, py, [base[0], base[1], base[2], alpha]);
            }
        }
    }
}

/// Live osculating bound Keplerian/relativistic orbit of the player's ship around a gravitating body.
#[derive(Clone, Copy, Debug)]
pub struct ShipOsculatingOrbit {
    pub body_pos: DVec3,
    pub body_radius_m: f64,
    pub semi_major_axis_m: f64,
    pub eccentricity: f64,
    pub periapsis_dir: DVec3,
    pub q_dir: DVec3,
    pub periapsis_m: f64,
    pub apoapsis_m: f64,
}

/// Computes the ship's live bound osculating ellipse from its instantaneous position & velocity
/// relative to a gravitating body (`mass_kg`, `body_radius_m`), using relativistic circular
/// `mu_eff = v_circ^2 * r` near compact objects so `[J]` relativistic orbits around Black Holes
/// and Neutron Stars plot cleanly as closed circular/elliptical trajectories.
pub fn compute_ship_osculating_orbit(
    ship_pos: DVec3,
    ship_vel: DVec3,
    body_pos: DVec3,
    body_vel: DVec3,
    mass_kg: f64,
    body_radius_m: f64,
    c_now: f64,
) -> Option<ShipOsculatingOrbit> {
    if mass_kg <= 0.0 {
        return None;
    }
    let r_vec = ship_pos - body_pos;
    let r = r_vec.length();
    if r <= body_radius_m || !r.is_finite() {
        return None;
    }
    let v_vec = ship_vel - body_vel;
    let v2 = v_vec.length_squared();
    if !v2.is_finite() || v2 <= 1e-6 {
        return None;
    }

    let mu_newt = crate::raytrace::GRAVITATIONAL_CONSTANT * mass_kg;
    let mu_eff = compute_relativistic_circular_orbit_speed(mass_kg, r, body_radius_m, c_now)
        .map(|vc| (vc * vc * r).max(mu_newt))
        .unwrap_or(mu_newt);
    if mu_eff <= 0.0 {
        return None;
    }

    let energy = 0.5 * v2 - mu_eff / r;
    if energy >= 0.0 {
        return None;
    }

    let h_vec = r_vec.cross(v_vec);
    let h_mag = h_vec.length();
    if h_mag <= 1e-3 {
        return None;
    }

    let e_vec = v_vec.cross(h_vec) / mu_eff - r_vec / r;
    let e = e_vec.length();
    if !e.is_finite() || e >= 0.995 {
        return None;
    }

    let a = -mu_eff / (2.0 * energy);
    if !a.is_finite() || a <= 0.0 {
        return None;
    }

    let w_hat = h_vec / h_mag;
    let p_hat = if e > 1e-5 {
        e_vec / e
    } else {
        (r_vec / r).normalize_or_zero()
    };
    let q_hat = w_hat.cross(p_hat).normalize_or_zero();
    if p_hat.length_squared() < 0.5 || q_hat.length_squared() < 0.5 {
        return None;
    }

    Some(ShipOsculatingOrbit {
        body_pos,
        body_radius_m,
        semi_major_axis_m: a,
        eccentricity: e,
        periapsis_dir: p_hat,
        q_dir: q_hat,
        periapsis_m: a * (1.0 - e),
        apoapsis_m: a * (1.0 + e),
    })
}

/// Draws a closed Keplerian/osculating ellipse curve `(eval_pt(E) -> (px, py))` with sub-pixel
/// accuracy (`sagitta < 0.2 px`) at ANY zoom scale — from `40,000 kly` all the way down to `5 km`
/// on Methone (`r_max_px > 500,000 px`).
///
/// Uses a 64-arc coarse pass with convex off-screen rejection and recursive midpoint subdivision
/// ONLY on arcs intersecting the visible radar disc (`O(visible arc)`), completely eliminating
/// polygon chord sagitta where moons or planets appeared to bounce on and off their orbit line.
fn draw_adaptive_orbit_curve<F>(buf: &mut [u8], color: [u8; 4], eval_pt: F)
where
    F: Fn(f64) -> (f64, f64),
{
    const COARSE_STEPS: usize = 64;
    const MAX_DEPTH: u8 = 20;
    const MAX_SAGITTA_PX: f64 = 0.20;
    const SCOPE_R: f64 = (RADAR_MAX_R as f64) + 3.0;

    fn subdivide<F: Fn(f64) -> (f64, f64)>(
        buf: &mut [u8],
        color: [u8; 4],
        eval_pt: &F,
        ea: f64,
        pa: (f64, f64),
        eb: f64,
        pb: (f64, f64),
        depth: u8,
    ) {
        let em = 0.5 * (ea + eb);
        let pm = eval_pt(em);
        let mid_x = 0.5 * (pa.0 + pb.0);
        let mid_y = 0.5 * (pa.1 + pb.1);
        let sagitta = ((pm.0 - mid_x).powi(2) + (pm.1 - mid_y).powi(2)).sqrt();

        // Convex bounding ball around exact midpoint `pm` enclosing the entire sub-arc `[ea, eb]`
        let d_am = ((pa.0 - pm.0).powi(2) + (pa.1 - pm.1).powi(2)).sqrt();
        let d_bm = ((pb.0 - pm.0).powi(2) + (pb.1 - pm.1).powi(2)).sqrt();
        let arc_bound = d_am.max(d_bm) + sagitta * 1.5 + 4.0;
        let dist_to_scope = ((pm.0 - RADAR_CX as f64).powi(2) + (pm.1 - RADAR_CY as f64).powi(2)).sqrt();
        if dist_to_scope > SCOPE_R + arc_bound {
            return;
        }

        if sagitta > MAX_SAGITTA_PX && depth < MAX_DEPTH {
            subdivide(buf, color, eval_pt, ea, pa, em, pm, depth + 1);
            subdivide(buf, color, eval_pt, em, pm, eb, pb, depth + 1);
        } else {
            draw_line_f64(buf, pa.0, pa.1, pm.0, pm.1, color);
            draw_line_f64(buf, pm.0, pm.1, pb.0, pb.1, color);
        }
    }

    let step = (2.0 * PI) / (COARSE_STEPS as f64);
    let mut e_prev = 0.0_f64;
    let mut p_prev = eval_pt(0.0);
    let p_first = p_prev;
    for i in 1..COARSE_STEPS {
        let e_cur = (i as f64) * step;
        let p_cur = eval_pt(e_cur);
        subdivide(buf, color, &eval_pt, e_prev, p_prev, e_cur, p_cur, 0);
        e_prev = e_cur;
        p_prev = p_cur;
    }
    subdivide(buf, color, &eval_pt, e_prev, p_prev, 2.0 * PI, p_first, 0);
}

/// Resolves the physical radar bounding radius (meters), Black Hole flag, and optional accretion
/// disk `(r_in_m, r_out_m)` for a celestial body (using live Schwarzschild radius for Black Holes,
/// and semi-major radius for non-spherical `EllipsoidRadii` bodies like Haumea/Methone/Phobos).
pub fn effective_radar_body_geometry(
    target: &NavTarget,
    body_opt: Option<&CelestialBody>,
    compact_opt: Option<&GravitatingCompactObject>,
    ellipsoid_opt: Option<&EllipsoidRadii>,
    c_now: f64,
) -> (f64, bool, Option<(f64, f64)>) {
    if let Some(compact) = compact_opt {
        let r_s = compact.schwarzschild_radius_m(c_now);
        let r_phys = body_opt.map(|b| b.physical_radius).unwrap_or(target.radius_m);
        let is_bh = compact.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= r_phys;
        if is_bh {
            let disk = if compact.accretion_outer_m > compact.accretion_inner_m
                && compact.accretion_outer_m > r_s
            {
                Some((compact.accretion_inner_m.max(r_s), compact.accretion_outer_m))
            } else {
                None
            };
            return (r_s.max(target.radius_m), true, disk);
        }
        return (r_phys.max(1.0), false, None);
    }
    let r_phys = ellipsoid_opt
        .map(|e| e.radii.max_element())
        .unwrap_or_else(|| body_opt.map(|b| b.physical_radius).unwrap_or(target.radius_m));
    let is_bh = target.classification.contains("Black Hole");
    (r_phys.max(1.0), is_bh, None)
}

/// Draws two perpendicular crosshair lines (horizontal and vertical) passing through the ship,
/// acting as the graph's origin cross with coordinate ticks along each axis.
fn draw_ship_cross_of_origin(buf: &mut [u8], spx: i32, spy: i32, color: [u8; 4]) {
    // 1. Horizontal axis (y = spy)
    for x in 0..(RADAR_PIXEL_SIZE as i32) {
        let dx = x as f32 - RADAR_CX;
        let dy = spy as f32 - RADAR_CY;
        if dx * dx + dy * dy <= RADAR_MAX_R * RADAR_MAX_R {
            let rel_x = x - spx;
            if rel_x.abs() >= 6 {
                put_pixel(buf, x, spy, color);
                if rel_x % 16 == 0 {
                    let tick_color = [color[0], color[1], color[2], (color[3] as f32 * 0.75) as u8];
                    put_pixel(buf, x, spy - 1, tick_color);
                    put_pixel(buf, x, spy + 1, tick_color);
                }
            }
        }
    }

    // 2. Vertical axis (x = spx)
    for y in 0..(RADAR_PIXEL_SIZE as i32) {
        let dx = spx as f32 - RADAR_CX;
        let dy = y as f32 - RADAR_CY;
        if dx * dx + dy * dy <= RADAR_MAX_R * RADAR_MAX_R {
            let rel_y = y - spy;
            if rel_y.abs() >= 6 {
                put_pixel(buf, spx, y, color);
                if rel_y % 16 == 0 {
                    let tick_color = [color[0], color[1], color[2], (color[3] as f32 * 0.75) as u8];
                    put_pixel(buf, spx - 1, y, tick_color);
                    put_pixel(buf, spx + 1, y, tick_color);
                }
            }
        }
    }
}

/// Draws an oriented shuttle chevron marker pointing along its ecliptic forward heading
fn draw_ship_marker(buf: &mut [u8], spx: f32, spy: f32, heading_rad: f32) {
    let tip_len = 7.0;
    let wing_len = 6.0;
    let wing_angle = 2.4;

    let tip_x = (spx + tip_len * heading_rad.cos()).round() as i32;
    let tip_y = (spy + tip_len * heading_rad.sin()).round() as i32;

    let left_x = (spx + wing_len * (heading_rad + wing_angle).cos()).round() as i32;
    let left_y = (spy + wing_len * (heading_rad + wing_angle).sin()).round() as i32;

    let right_x = (spx + wing_len * (heading_rad - wing_angle).cos()).round() as i32;
    let right_y = (spy + wing_len * (heading_rad - wing_angle).sin()).round() as i32;

    let center_x = (spx - 1.0 * heading_rad.cos()).round() as i32;
    let center_y = (spy - 1.0 * heading_rad.sin()).round() as i32;

    let chevron_color = [90, 255, 150, 255]; // Luminous neon green
    draw_line(buf, tip_x, tip_y, left_x, left_y, chevron_color);
    draw_line(buf, tip_x, tip_y, right_x, right_y, chevron_color);
    draw_line(buf, left_x, left_y, center_x, center_y, chevron_color);
    draw_line(buf, right_x, right_y, center_x, center_y, chevron_color);

    // Glowing center core dot
    put_pixel(buf, spx.round() as i32, spy.round() as i32, [220, 255, 240, 255]);
}

/// Draws a 4-corner bracket target reticle around the locked destination body (scales smoothly
/// when zoomed into a true-scale planet or Black Hole disk, clipped to the radar scope).
fn draw_target_bracket(buf: &mut [u8], px: i32, py: i32, half_span: i32, color: [u8; 4]) {
    let d = half_span.max(5);
    let arm = if d >= 16 { 4 } else if d >= 9 { 3 } else { 1 };
    let scope_r2 = (RADAR_MAX_R + 1.0) * (RADAR_MAX_R + 1.0);
    let mut plot = |x: i32, y: i32| {
        let rx = x as f32 - RADAR_CX;
        let ry = y as f32 - RADAR_CY;
        if rx * rx + ry * ry <= scope_r2 {
            put_pixel(buf, x, y, color);
        }
    };
    for step in 0..=arm {
        // Top-left
        plot(px - d + step, py - d);
        plot(px - d, py - d + step);
        // Top-right
        plot(px + d - step, py - d);
        plot(px + d, py - d + step);
        // Bottom-left
        plot(px - d + step, py + d);
        plot(px - d, py + d - step);
        // Bottom-right
        plot(px + d - step, py + d);
        plot(px + d, py + d - step);
    }
}

/// Draws an off-screen pointer arrow along the radar scope rim pointing towards an off-screen entity (target or ship)
fn draw_offscreen_arrow(buf: &mut [u8], rim_x: f32, rim_y: f32, phi: f32, color: [u8; 4], pip_color: [u8; 4]) {
    let tip_len = 5.0;
    let wing_len = 6.0;
    let wing_angle = 0.85;

    let tip_x = (rim_x + tip_len * phi.cos()).round() as i32;
    let tip_y = (rim_y + tip_len * phi.sin()).round() as i32;

    let left_x = (rim_x - wing_len * (phi - wing_angle).cos()).round() as i32;
    let left_y = (rim_y - wing_len * (phi - wing_angle).sin()).round() as i32;

    let right_x = (rim_x - wing_len * (phi + wing_angle).cos()).round() as i32;
    let right_y = (rim_y - wing_len * (phi + wing_angle).sin()).round() as i32;

    draw_line(buf, tip_x, tip_y, left_x, left_y, color);
    draw_line(buf, tip_x, tip_y, right_x, right_y, color);
    draw_line(buf, left_x, left_y, right_x, right_y, color);

    // Glowing center pip at rim contact
    put_pixel(buf, rim_x.round() as i32, rim_y.round() as i32, pip_color);
}

/// Returns a human-readable galactic or solar-system region name for the given universal position.
/// Matches the orbital radar scale tiers while also recognizing deep-space compact-object vicinities.
pub fn describe_space_region(ship_pos_m: DVec3) -> &'static str {
    let ly = crate::navigation::LIGHT_YEAR_METERS;

    let rxj_pos = crate::ephemeris::icrs_j2000_to_bevy_position(284.14754, -37.90994, 401.17 * ly);
    if ship_pos_m.distance(rxj_pos) <= 15.0 * ly {
        return "NEUTRON STAR VICINITY (RX J1856)";
    }

    let gaia_pos = crate::ephemeris::icrs_j2000_to_bevy_position(262.17121, -0.58097, 1_558.0 * ly);
    if ship_pos_m.distance(gaia_pos) <= 25.0 * ly {
        return "BLACK HOLE VICINITY (GAIA BH1)";
    }

    let sgra_pos = crate::stars::sgra_universal_position_m();
    let dist_sgra = ship_pos_m.distance(sgra_pos);
    if dist_sgra <= 50.0 * ly {
        return "GALACTIC CENTER (SAGITTARIUS A*)";
    }
    if dist_sgra <= 3_000.0 * ly {
        return "GALACTIC BULGE / CORE";
    }

    let dist_sol_m = ship_pos_m.length();
    let dist_au = dist_sol_m / ASTRONOMICAL_UNIT;
    if dist_au <= 1.8 {
        "INNER SOLAR SYSTEM (TERRESTRIAL)"
    } else if dist_au <= 3.8 {
        "ASTEROID BELT (CERES)"
    } else if dist_au <= 7.5 {
        "JOVIAN SYSTEM (JUPITER)"
    } else if dist_au <= 14.5 {
        "SATURNIAN SYSTEM (SATURN)"
    } else if dist_au <= 24.0 {
        "URANIAN SYSTEM (URANUS)"
    } else if dist_au <= 35.0 {
        "NEPTUNIAN SYSTEM (NEPTUNE)"
    } else if dist_au <= 60.0 {
        "KUIPER BELT (PLUTO/HAUMEA)"
    } else if dist_au <= 110.0 {
        "SCATTERED DISC (ERIS)"
    } else if dist_au <= 2_000.0 {
        "TRANS-NEPTUNIAN SPACE"
    } else if dist_sol_m < ly {
        "OORT CLOUD"
    } else if dist_sol_m < 15_000.0 * ly {
        "INTERSTELLAR SPACE (MILKY WAY)"
    } else {
        "DEEP MILKY WAY / OUTER GALAXY"
    }
}

/// Primary system updating the Orbital Radar Map:
/// - Handles [N] visibility toggle and [Shift+N] / [Ctrl+N] Target Focus Zoom toggle
/// - Automatic zoom: ShipAuto tracks ship distance, TargetFocus scales strictly to target distance
/// - Off-screen arrows: points to target if target is off-screen, or points to ship if ship is off-screen
/// - Interactive map clicking: in mouse free mode (Tab), clicking any celestial body selects it as target
pub fn update_orbital_radar_system(
    mut images: ResMut<Assets<Image>>,
    mut radar: ResMut<OrbitalRadarState>,
    mut shuttle_query: Query<(
        &mut Shuttle,
        &UniversalPosition,
        &Transform,
        Option<&crate::relativity::RelativisticState>,
    )>,
    all_targets_query: Query<
        (
            Entity,
            &NavTarget,
            &UniversalPosition,
            Option<&CelestialBody>,
            Option<&GravitatingCompactObject>,
            Option<&EllipsoidRadii>,
            Option<&Transform>,
            Option<&BodyVelocity>,
        ),
        Without<Shuttle>,
    >,
    orbiting_bodies_query: Query<(Entity, &NavTarget, &UniversalPosition, &KeplerOrbit, Option<&SatelliteOrbit>)>,
    mut nav: ResMut<NavigationComputer>,
    (hud_state, settings_overlay, rel_config): (
        Option<Res<crate::ui::HudDisplayState>>,
        Option<Res<crate::ui::SettingsOverlayState>>,
        Option<Res<crate::relativity::RelativisticConfig>>,
    ),
    time: Res<Time>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut mouse_wheel: EventReader<MouseWheel>,
    windows: Query<&Window, With<PrimaryWindow>>,
    radar_image_query: Query<(&RelativeCursorPosition, &Interaction), With<OrbitalRadarImageNode>>,
    mut radar_root_query: Query<&mut Node, (With<OrbitalRadarRoot>, Without<OrbitalRadarImageNode>)>,
    mut radar_telemetry_query: Query<&mut Text, With<OrbitalRadarTelemetryText>>,
) {
    let Ok((mut shuttle, shuttle_upos, shuttle_tf, rel_state_opt)) = shuttle_query.get_single_mut() else {
        return;
    };
    let sim_coord_time_s = rel_state_opt.map(|r| r.coordinate_time).unwrap_or(0.0);
    let c_now = rel_config
        .as_deref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);

    let in_autonomous_flight = matches!(
        shuttle.autopilot_mode,
        crate::flight::AutopilotMode::Hyperdrive
            | crate::flight::AutopilotMode::Lorentz
            | crate::flight::AutopilotMode::OrbitInsert
    );

    // Find universal position of locked destination target (if any)
    let targeted_pos: Option<DVec3> = nav.target_entity.and_then(|ent| {
        all_targets_query.get(ent).ok().map(|(_, _, pos, _, _, _, _, _)| pos.0)
    });

    // 1. Keyboard & Mouse Controls:
    // [N] alone: Toggle radar visibility
    // [Shift+N] or [Ctrl+N]: Toggle Target Focus Zoom (Auto Ship <-> Target Scale) or reset from Manual Zoom
    let shift_or_ctrl = keyboard.pressed(KeyCode::ShiftLeft)
        || keyboard.pressed(KeyCode::ShiftRight)
        || keyboard.pressed(KeyCode::ControlLeft)
        || keyboard.pressed(KeyCode::ControlRight);

    let mut zoom_mode_toggled = false;
    if keyboard.just_pressed(KeyCode::KeyN) {
        if shift_or_ctrl {
            zoom_mode_toggled = true;
            radar.zoom_mode = match radar.zoom_mode {
                RadarZoomMode::ShipAuto => {
                    if targeted_pos.is_some() {
                        RadarZoomMode::TargetFocus
                    } else {
                        RadarZoomMode::ShipAuto
                    }
                }
                RadarZoomMode::TargetFocus => RadarZoomMode::ShipAuto,
                RadarZoomMode::Manual => RadarZoomMode::ShipAuto,
            };
        } else {
            radar.visible = !radar.visible;
        }
    }

    let hud_is_visible = hud_state.as_ref().map_or(true, |h| h.mode != crate::ui::HudDisplayMode::Hidden);

    // Apply visibility to UI container ONLY when display actually changes (prevents per-frame Taffy layout churn)
    let show_radar = radar.visible && hud_is_visible;
    let desired_display = if show_radar {
        Display::Flex
    } else {
        Display::None
    };
    for mut node in radar_root_query.iter_mut() {
        if node.display != desired_display {
            node.display = desired_display;
        }
    }

    if !show_radar {
        radar.is_hovered = false;
        radar.was_visible = false;
        return;
    }

    let cursor_unlocked = windows.get_single().map_or(false, |w| w.cursor_options.grab_mode == CursorGrabMode::None);

    // Free Mouse Scroll Zoom: in Free Mouse mode (Tab), mouse wheel zooms in and out manually
    let mut scroll_delta = 0.0f32;
    for ev in mouse_wheel.read() {
        match ev.unit {
            MouseScrollUnit::Line => scroll_delta += ev.y,
            MouseScrollUnit::Pixel => scroll_delta += ev.y * 0.05,
        }
    }

    // Resolve current map origin: either a user-centered body (`Right-Click`) or Sol at `(0, 0, 0)`.
    let mut map_center_pos = DVec3::ZERO;
    let mut map_center_name: Option<String> = None;
    let mut center_body_radius_m: f64 = 696_340_000.0; // Sol radius when centered on Sol
    if let Some(c_ent) = radar.center_entity {
        if let Ok((_, c_target, c_pos, c_body, c_compact, c_ell, _, _)) = all_targets_query.get(c_ent) {
            if c_target.name.eq_ignore_ascii_case("Sol") {
                radar.center_entity = None;
            } else {
                map_center_pos = c_pos.0;
                map_center_name = Some(c_target.name.to_string());
                center_body_radius_m =
                    effective_radar_body_geometry(c_target, c_body, c_compact, c_ell, c_now).0;
            }
        } else {
            radar.center_entity = None;
        }
    }
    let min_manual_radius_m = (center_body_radius_m * 1.25).max(5_000.0);

    let overlay_open = settings_overlay.as_ref().map_or(false, |o| o.visible);
    if cursor_unlocked && !overlay_open && scroll_delta.abs() > 0.0 {
        radar.zoom_mode = RadarZoomMode::Manual;
        // Smooth logarithmic scroll zoom: brisker steps past 1,000 AU (interstellar) and below
        // 0.05 AU (planetary/horizon close-up) so zooming down to a planet or Event Horizon disk
        // takes only a few scroll ticks.
        let step_base = if radar.target_radius_m > 1_000.0 * ASTRONOMICAL_UNIT {
            1.48f64
        } else if radar.target_radius_m < 0.05 * ASTRONOMICAL_UNIT {
            1.28f64
        } else {
            1.18f64
        };
        let zoom_factor = step_base.powf(-scroll_delta as f64);
        let max_radius = 40_000.0 * crate::navigation::LIGHT_YEAR_METERS;
        radar.target_radius_m =
            (radar.target_radius_m * zoom_factor).clamp(min_manual_radius_m, max_radius);
    }

    // Fall back to ShipAuto if locked target is cleared (unless centered on a specific body)
    if radar.zoom_mode == RadarZoomMode::TargetFocus && targeted_pos.is_none() && radar.center_entity.is_none() {
        radar.zoom_mode = RadarZoomMode::ShipAuto;
    }

    // 2. Compute Target Zoom Radius (relative to `map_center_pos`)
    let ship_rel = shuttle_upos.0 - map_center_pos;
    let dist_center_m = (ship_rel.x * ship_rel.x + ship_rel.z * ship_rel.z).sqrt();
    let dist_sol_m = (shuttle_upos.0.x * shuttle_upos.0.x + shuttle_upos.0.z * shuttle_upos.0.z).sqrt();
    let dist_au = dist_sol_m / ASTRONOMICAL_UNIT;

    match radar.zoom_mode {
        RadarZoomMode::ShipAuto => {
            if let Some(ref c_name) = map_center_name {
                let min_auto_m = (center_body_radius_m * 1.85).max(10_000.0);
                radar.target_radius_m = (dist_center_m * 1.35)
                    .clamp(min_auto_m, 40_000.0 * crate::navigation::LIGHT_YEAR_METERS);
                let expected = format!("CENTER: {}", c_name.to_uppercase());
                if radar.tier_name != expected {
                    radar.tier_name = expected;
                }
            } else {
                let (target_r_au, name) = if dist_au <= 1.8 {
                    (2.2, "INNER / TERRESTRIAL")
                } else if dist_au <= 3.8 {
                    (4.5, "ASTEROID BELT (CERES)")
                } else if dist_au <= 7.5 {
                    (8.0, "JOVIAN SYSTEM (JUPITER)")
                } else if dist_au <= 14.5 {
                    (15.0, "SATURNIAN SYSTEM (SATURN)")
                } else if dist_au <= 24.0 {
                    (25.0, "URANIAN SYSTEM (URANUS)")
                } else if dist_au <= 35.0 {
                    (38.0, "NEPTUNIAN SYSTEM (NEPTUNE)")
                } else if dist_au <= 60.0 {
                    (65.0, "KUIPER BELT (PLUTO/HAUMEA)")
                } else if dist_au <= 110.0 {
                    (120.0, "SCATTERED DISC (ERIS)")
                } else if dist_au <= 2_000.0 {
                    ((dist_au * 1.35).max(150.0), "TRANS-NEPTUNIAN")
                } else if dist_au < crate::navigation::LIGHT_YEAR_METERS / ASTRONOMICAL_UNIT {
                    (dist_au * 1.35, "OORT CLOUD")
                } else if dist_au < 15_000.0 * (crate::navigation::LIGHT_YEAR_METERS / ASTRONOMICAL_UNIT) {
                    (dist_au * 1.35, "INTERSTELLAR SPACE")
                } else {
                    (dist_au * 1.35, "GALACTIC CORE")
                };
                radar.target_radius_m = target_r_au * ASTRONOMICAL_UNIT;
                if radar.tier_name != name {
                    radar.tier_name.clear();
                    radar.tier_name.push_str(name);
                }
            }
        }
        RadarZoomMode::TargetFocus => {
            if let Some(c_ent) = radar.center_entity {
                // Frame the centered body's local orbital system cleanly (e.g., Sagittarius A* -> Star S2's
                // 1,829 AU apoapsis; Jupiter -> Callisto's orbit; Star S2 -> its full orbit around Sgr A*).
                let mut frame_r_m: f64 = 0.0;
                for (_, _, _, orb, _) in orbiting_bodies_query.iter() {
                    if orb.parent == Some(c_ent) {
                        let apo = orb.semi_major_axis * (1.0 + orb.eccentricity);
                        frame_r_m = frame_r_m.max(apo * 1.25);
                    }
                }
                if frame_r_m <= 0.0 {
                    if let Ok((_, _, _, own_orb, _)) = orbiting_bodies_query.get(c_ent) {
                        // Centered on an orbiting body (e.g. Star S2): frame its entire orbit + parent.
                        let span = own_orb.semi_major_axis * (1.0 + own_orb.eccentricity) * 1.35;
                        frame_r_m = span;
                    } else if let Some(t_pos) = targeted_pos {
                        let d_rel = (t_pos - map_center_pos).length();
                        if d_rel > 0.005 * ASTRONOMICAL_UNIT {
                            frame_r_m = d_rel * 1.35;
                        }
                    }
                }
                if frame_r_m <= 0.0 {
                    frame_r_m = 2.2 * ASTRONOMICAL_UNIT;
                }
                radar.target_radius_m = frame_r_m.clamp(
                    min_manual_radius_m,
                    40_000.0 * crate::navigation::LIGHT_YEAR_METERS,
                );
                let c_label = map_center_name.as_deref().unwrap_or(nav.target_name.as_str());
                let expected = format!("CENTER: {}", c_label.to_uppercase());
                if radar.tier_name != expected {
                    radar.tier_name = expected;
                }
            } else if let Some(t_pos) = targeted_pos {
                let dist_target_sol = (t_pos.x * t_pos.x + t_pos.z * t_pos.z).sqrt();
                let tgt_au = dist_target_sol / ASTRONOMICAL_UNIT;

                // Scale strictly to target's orbital zone (independent of ship position)
                let (target_r_au, _) = if tgt_au <= 1.8 {
                    (2.2, "INNER / TERRESTRIAL")
                } else if tgt_au <= 3.8 {
                    (4.5, "ASTEROID BELT (CERES)")
                } else if tgt_au <= 7.5 {
                    (8.0, "JOVIAN SYSTEM (JUPITER)")
                } else if tgt_au <= 14.5 {
                    (15.0, "SATURNIAN SYSTEM (SATURN)")
                } else if tgt_au <= 24.0 {
                    (25.0, "URANIAN SYSTEM (URANUS)")
                } else if tgt_au <= 35.0 {
                    (38.0, "NEPTUNIAN SYSTEM (NEPTUNE)")
                } else if tgt_au <= 60.0 {
                    (65.0, "KUIPER BELT (PLUTO/HAUMEA)")
                } else if tgt_au <= 110.0 {
                    (120.0, "SCATTERED DISC (ERIS)")
                } else {
                    ((tgt_au * 1.35).max(150.0), "TRANS-NEPTUNIAN")
                };

                radar.target_radius_m = target_r_au * ASTRONOMICAL_UNIT;
                let expected = format!("TARGET FOCUS: {}", nav.target_name.to_uppercase());
                if radar.tier_name != expected {
                    radar.tier_name = expected;
                }
            }
        }
        RadarZoomMode::Manual => {
            if let Some(ref c_name) = map_center_name {
                let expected = format!("MANUAL ({})", c_name.to_uppercase());
                if radar.tier_name != expected {
                    radar.tier_name = expected;
                }
            } else {
                let r_au = radar.target_radius_m / ASTRONOMICAL_UNIT;
                let name = if r_au <= 1.8 {
                    "MANUAL (TERRESTRIAL)"
                } else if r_au <= 3.8 {
                    "MANUAL (ASTEROID BELT)"
                } else if r_au <= 7.5 {
                    "MANUAL (JOVIAN)"
                } else if r_au <= 14.5 {
                    "MANUAL (SATURNIAN)"
                } else if r_au <= 24.0 {
                    "MANUAL (URANIAN)"
                } else if r_au <= 35.0 {
                    "MANUAL (NEPTUNIAN)"
                } else if r_au <= 60.0 {
                    "MANUAL (KUIPER BELT)"
                } else if r_au <= 110.0 {
                    "MANUAL (SCATTERED DISC)"
                } else if r_au <= 2_000.0 {
                    "MANUAL (TRANS-NEPTUNIAN)"
                } else if radar.target_radius_m < crate::navigation::LIGHT_YEAR_METERS {
                    "MANUAL (OORT CLOUD)"
                } else {
                    "MANUAL (INTERSTELLAR)"
                };
                if radar.tier_name != name {
                    radar.tier_name.clear();
                    radar.tier_name.push_str(name);
                }
            }
        }
    }

    // Smooth exponential lerp toward target radius
    let dt = time.delta_secs() as f64;
    let blend = (1.0 - (-5.0 * dt).exp()).clamp(0.0, 1.0);
    radar.current_radius_m += (radar.target_radius_m - radar.current_radius_m) * blend;

    let view_radius_m = radar.current_radius_m.max(min_manual_radius_m);

    // 3. Mouse Hover, Left-Click (Target/Aim), and Right-Click (Center Map on Target/Body)
    radar.is_hovered = false;
    radar.hovered_body_name = None;
    let mut hovered_candidate_screen_pos: Option<(f32, f32, i32)> = None;
    let mut clicked_body: Option<(Entity, String, bool)> = None;
    let mut center_changed = false;

    if let Ok((rel_cursor, interaction)) = radar_image_query.get_single() {
        if *interaction != Interaction::None || rel_cursor.mouse_over() {
            radar.is_hovered = true;
        }

        if cursor_unlocked {
            if let Some(norm_pos) = rel_cursor.normalized {
                // norm_pos is in [0.0, 1.0] range with (0.0, 0.0) at top-left and (1.0, 1.0) at bottom-right
                let cursor_radar_x = norm_pos.x * RADAR_PIXEL_SIZE as f32;
                let cursor_radar_y = norm_pos.y * RADAR_PIXEL_SIZE as f32;

                let dx = cursor_radar_x - RADAR_CX;
                let dy = cursor_radar_y - RADAR_CY;

                if dx * dx + dy * dy <= (RADAR_MAX_R + 6.0) * (RADAR_MAX_R + 6.0) {
                    radar.is_hovered = true;

                    let mut best_score = f32::INFINITY;
                    let mut candidate = None;

                    for (ent, target, pos, body_opt, compact_opt, ell_opt, _, _) in all_targets_query.iter() {
                        let rel = pos.0 - map_center_pos;
                        let px_f = RADAR_CX as f64 + (rel.x / view_radius_m) * (RADAR_MAX_R as f64);
                        let py_f = RADAR_CY as f64 + (rel.z / view_radius_m) * (RADAR_MAX_R as f64);
                        let (phys_r_m, _, _) =
                            effective_radar_body_geometry(target, body_opt, compact_opt, ell_opt, c_now);
                        let true_r_px = ((phys_r_m / view_radius_m) * (RADAR_MAX_R as f64)) as f32;
                        let d_px = ((cursor_radar_x - px_f as f32).powi(2)
                            + (cursor_radar_y - py_f as f32).powi(2))
                        .sqrt();
                        let hit_r = (true_r_px + 6.0).max(16.0);

                        if d_px < hit_r {
                            // Prefer smaller / closer-center bodies when clicking moons near a large planet disk
                            let score = d_px + true_r_px * 0.25;
                            if score < best_score {
                                best_score = score;
                                let hover_r = (true_r_px.round() as i32 + 3).max(6);
                                candidate = Some((
                                    ent,
                                    target.name.to_string(),
                                    px_f as f32,
                                    py_f as f32,
                                    hover_r,
                                ));
                            }
                        }
                    }

                    // Right-click on the radar map: center map on hovered body (or locked target if on empty space);
                    // right-clicking again on the already-centered body (or empty space when centered on target) resets to Sol.
                    if mouse_buttons.just_pressed(MouseButton::Right) {
                        let desired_center = if let Some((h_ent, ref h_name, _, _, _)) = candidate {
                            if h_name.eq_ignore_ascii_case("Sol") || radar.center_entity == Some(h_ent) {
                                None
                            } else {
                                Some(h_ent)
                            }
                        } else if let Some(tgt_ent) = nav.target_entity {
                            let is_sol_target = all_targets_query
                                .get(tgt_ent)
                                .ok()
                                .map_or(false, |(_, t, _, _, _, _, _, _)| t.name.eq_ignore_ascii_case("Sol"));
                            if is_sol_target || radar.center_entity == Some(tgt_ent) {
                                None
                            } else {
                                Some(tgt_ent)
                            }
                        } else {
                            None
                        };

                        if desired_center != radar.center_entity {
                            radar.center_entity = desired_center;
                            center_changed = true;
                            if desired_center.is_some() {
                                radar.zoom_mode = RadarZoomMode::TargetFocus;
                            } else {
                                radar.zoom_mode = RadarZoomMode::ShipAuto;
                            }
                        }
                    }

                    if let Some((ent, name, h_px, h_py, h_r)) = candidate {
                        radar.hovered_body_name = Some(name.clone());
                        hovered_candidate_screen_pos = Some((h_px, h_py, h_r));

                        if mouse_buttons.just_pressed(MouseButton::Left) && !in_autonomous_flight {
                            let now = time.elapsed_secs_f64();
                            let is_double_click = radar.last_clicked_entity == Some(ent)
                                && (now - radar.last_click_time_secs) <= MAP_DOUBLE_CLICK_WINDOW_SECS;

                            if is_double_click {
                                radar.last_click_time_secs = -100.0;
                            } else {
                                radar.last_click_time_secs = now;
                            }
                            radar.last_clicked_entity = Some(ent);

                            clicked_body = Some((ent, name, is_double_click));
                        }
                    } else if mouse_buttons.just_pressed(MouseButton::Left) {
                        // Clicked empty space on radar scope: clear double click candidate
                        radar.last_click_time_secs = -100.0;
                        radar.last_clicked_entity = None;
                    }
                }
            }
        }
    }

    // If right-click changed `radar.center_entity` this frame, snap `map_center_pos` & framing radius
    // immediately so the scope centers cleanly on the very same frame.
    if center_changed {
        if let Some(c_ent) = radar.center_entity {
            if let Ok((_, c_target, c_pos, c_body, c_compact, c_ell, _, _)) = all_targets_query.get(c_ent) {
                map_center_pos = c_pos.0;
                map_center_name = Some(c_target.name.to_string());
                center_body_radius_m =
                    effective_radar_body_geometry(c_target, c_body, c_compact, c_ell, c_now).0;
                let snap_min_m = (center_body_radius_m * 1.25).max(5_000.0);
                let mut snap_r_m: f64 = 0.0;
                for (_, _, _, orb, _) in orbiting_bodies_query.iter() {
                    if orb.parent == Some(c_ent) {
                        snap_r_m = snap_r_m.max(orb.semi_major_axis * (1.0 + orb.eccentricity) * 1.25);
                    }
                }
                if snap_r_m <= 0.0 {
                    if let Ok((_, _, _, own_orb, _)) = orbiting_bodies_query.get(c_ent) {
                        snap_r_m = own_orb.semi_major_axis * (1.0 + own_orb.eccentricity) * 1.35;
                    } else {
                        snap_r_m = (center_body_radius_m * 4.5).max(2.2 * ASTRONOMICAL_UNIT);
                    }
                }
                let clamped = snap_r_m.clamp(
                    snap_min_m,
                    40_000.0 * crate::navigation::LIGHT_YEAR_METERS,
                );
                radar.target_radius_m = clamped;
                radar.current_radius_m = clamped;
            }
        } else {
            map_center_pos = DVec3::ZERO;
            map_center_name = None;
            center_body_radius_m = 696_340_000.0;
        }
    }
    let min_view_radius_m = (center_body_radius_m * 1.25).max(5_000.0);
    let view_radius_m = radar.current_radius_m.max(min_view_radius_m);
    let view_au = view_radius_m / ASTRONOMICAL_UNIT;
    let ship_rel = shuttle_upos.0 - map_center_pos;
    let dist_center_m = (ship_rel.x * ship_rel.x + ship_rel.z * ship_rel.z).sqrt();
    let dist_center_au = dist_center_m / ASTRONOMICAL_UNIT;
    let ship_px_f = RADAR_CX as f64 + (ship_rel.x / view_radius_m) * (RADAR_MAX_R as f64);
    let ship_py_f = RADAR_CY as f64 + (ship_rel.z / view_radius_m) * (RADAR_MAX_R as f64);
    let ship_dx = (ship_px_f - RADAR_CX as f64) as f32;
    let ship_dy = (ship_py_f - RADAR_CY as f64) as f32;
    let ship_r = (ship_dx * ship_dx + ship_dy * ship_dy).sqrt();
    let ship_is_offscreen = ship_r > RADAR_MAX_R;
    let offscreen_ship = if ship_is_offscreen {
        let phi = ship_dy.atan2(ship_dx);
        Some((
            RADAR_CX + (RADAR_MAX_R - 4.0) * phi.cos(),
            RADAR_CY + (RADAR_MAX_R - 4.0) * phi.sin(),
            phi,
        ))
    } else {
        None
    };
    let offscreen_target = targeted_pos.and_then(|t_pos| {
        let t_rel = t_pos - map_center_pos;
        let px_f = RADAR_CX as f64 + (t_rel.x / view_radius_m) * (RADAR_MAX_R as f64);
        let py_f = RADAR_CY as f64 + (t_rel.z / view_radius_m) * (RADAR_MAX_R as f64);
        let dx = (px_f - RADAR_CX as f64) as f32;
        let dy = (py_f - RADAR_CY as f64) as f32;
        if (dx * dx + dy * dy).sqrt() > RADAR_MAX_R {
            let phi = dy.atan2(dx);
            Some((
                RADAR_CX + (RADAR_MAX_R - 4.0) * phi.cos(),
                RADAR_CY + (RADAR_MAX_R - 4.0) * phi.sin(),
                phi,
            ))
        } else {
            None
        }
    });

    let body_was_clicked = clicked_body.is_some();
    if let Some((ent, name, is_double_click)) = clicked_body {
        // Single click: target the celestial body (like 'G')
        nav.pending_target_entity = Some(ent);
        nav.target_entity = Some(ent);
        nav.target_name = name;

        // Double click: target and aim/align ship at the destination (like 'G' then 'F')
        if is_double_click && !in_autonomous_flight {
            if nav.is_occluded {
                shuttle.occlusion_warning_timer = 3.5;
            } else {
                shuttle.force_align = false;
                shuttle.retro_align = false;
                shuttle.autopilot_mode = AutopilotMode::AlignOnly;
                shuttle.autopilot_phase = AutopilotPhase::Aligning;
                shuttle.braking_active = false;
                initiate_target_alignment(&mut shuttle, shuttle_tf);
            }
        }
    }

    // 4. Throttle Software Rasterization & Telemetry Text Updates:
    // - Input (keys, scroll zoom, hover, click/double-click) ran above at full frame rate (0 latency).
    // - Redraw immediately on any interaction (visibility toggle, scroll, click, hover/target change),
    //   at 60 Hz during smooth zoom transitions or active ship yawing, and at 30 Hz during steady cruise.
    let now_secs = time.elapsed_secs_f64();
    let elapsed_since_draw = now_secs - radar.last_raster_secs;
    let fwd = (shuttle_tf.rotation * -Vec3::Z).normalize_or_zero();
    let heading_rad = fwd.z.atan2(fwd.x);
    let heading_diff = (heading_rad - radar.last_rendered_heading).abs();
    let heading_turning = !radar.last_rendered_heading.is_finite()
        || (heading_diff > 0.03 && (std::f32::consts::TAU - heading_diff).abs() > 0.03);
    let is_zooming = (radar.target_radius_m - radar.current_radius_m).abs() > view_radius_m * 1e-4;
    let immediate_redraw = !radar.was_visible
        || zoom_mode_toggled
        || center_changed
        || (cursor_unlocked && scroll_delta.abs() > 0.0)
        || body_was_clicked
        || nav.target_entity != radar.last_rendered_target
        || radar.center_entity != radar.last_rendered_center
        || radar.hovered_body_name != radar.last_rendered_hover;
    let min_interval = if is_zooming || heading_turning {
        1.0 / 60.0
    } else {
        1.0 / 30.0
    };
    if !immediate_redraw && elapsed_since_draw >= 0.0 && elapsed_since_draw < min_interval {
        return;
    }

    radar.last_raster_secs = now_secs;
    radar.last_rendered_target = nav.target_entity;
    radar.last_rendered_center = radar.center_entity;
    radar.last_rendered_hover = radar.hovered_body_name.clone();
    radar.last_rendered_heading = heading_rad;
    radar.was_visible = true;

    // 4b. Update Text Telemetry Readout ONLY when string actually changed (prevents CosmicText churn)
    for mut text in radar_telemetry_query.iter_mut() {
        let line2 = if let Some(ref h_name) = radar.hovered_body_name {
            if in_autonomous_flight {
                format!("HOVER: [{}] (R-CLICK: CENTER • AP LOCKED)", h_name.to_uppercase())
            } else {
                format!("HOVER: [{}] (L: TGT • 2x: AIM • R: CTR)", h_name.to_uppercase())
            }
        } else if let Some(ref c_name) = map_center_name {
            format!("CENTER: [{}] • [R-Click: Sol]", c_name.to_uppercase())
        } else {
            match radar.zoom_mode {
                RadarZoomMode::TargetFocus => {
                    if ship_is_offscreen {
                        format!("TGT FOCUS [{}] • [R-Click: Center]", nav.target_name)
                    } else {
                        format!("MODE: TARGET FOCUS [{}] • [R-Click: Center]", nav.target_name)
                    }
                }
                RadarZoomMode::ShipAuto => {
                    if offscreen_target.is_some() {
                        format!("TGT: {} (OFF-SCREEN) • [R-Click: Center]", nav.target_name)
                    } else if targeted_pos.is_some() {
                        format!("MODE: AUTO • [Shift+N: Focus • R-Click: Ctr]")
                    } else {
                        "MODE: AUTO-ZOOM (SHIP) • [Tab] Free Mouse".to_string()
                    }
                }
                RadarZoomMode::Manual => {
                    if offscreen_target.is_some() {
                        format!("MANUAL ZOOM • TGT OFF-SCREEN [R-Click: Ctr]")
                    } else if targeted_pos.is_some() {
                        format!("MODE: MANUAL • [Shift+N: Auto • R-Click: Ctr]")
                    } else {
                        "MODE: MANUAL ZOOM • [Shift+N: Reset Auto]".to_string()
                    }
                }
            }
        };

        let origin_tag = if map_center_name.is_some() { "CTR" } else { "SOL" };
        let origin_dist_au = if map_center_name.is_some() { dist_center_au } else { dist_au };
        let line3 = if ship_is_offscreen {
            let d_str = format_radar_distance_au(origin_dist_au);
            format!("{}: {} | SHIP: {} (OFF-SCREEN)", origin_tag, d_str, d_str)
        } else {
            let x_au = ship_rel.x / ASTRONOMICAL_UNIT;
            let z_au = ship_rel.z / ASTRONOMICAL_UNIT;
            format!(
                "{}: {} | SHIP: (X: {}, Z: {})",
                origin_tag,
                format_radar_distance_au(origin_dist_au),
                format_radar_coord_au(x_au, origin_dist_au),
                format_radar_coord_au(z_au, origin_dist_au),
            )
        };

        let new_text = format!(
            "SCALE: {} [{}]\n{}\n{}",
            format_radar_distance_au(view_au),
            radar.tier_name,
            line2,
            line3
        );
        if text.0 != new_text {
            text.0 = new_text;
        }
    }

    // 5. Software Rasterization onto Radar Image Buffer (using pre-rendered static & orbit caches)
    let targeted_entity = nav.target_entity;
    let expected_len = RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4;
    if radar.static_bg.len() != expected_len {
        radar.static_bg = build_static_radar_background();
    }

    // Rebuild cached orbit-ellipse layer when zoom radius, map center, highlighted target, or visible GR precession shifts
    let orbit_radius_changed = radar.cached_orbit_radius_m <= 0.0
        || ((view_radius_m - radar.cached_orbit_radius_m).abs() / view_radius_m) > 5e-4;
    let orbit_center_changed = !radar.cached_orbit_center.is_finite()
        || (map_center_pos - radar.cached_orbit_center).length() > view_radius_m * 1e-4;
    let orbit_precession_changed = if radar.cached_orbit_time_s.is_nan() {
        true
    } else {
        let dt_cache = (sim_coord_time_s - radar.cached_orbit_time_s).abs();
        orbiting_bodies_query
            .iter()
            .any(|(_, _, _, o, _)| o.gr_precession_rad_per_s.abs() * dt_cache > 0.002)
    };
    let orbit_cache_dirty = radar.orbit_cache.len() != expected_len
        || orbit_radius_changed
        || orbit_center_changed
        || orbit_precession_changed
        || radar.cached_orbit_target != targeted_entity;

    if orbit_cache_dirty {
        let radar_state = &mut *radar;
        radar_state.orbit_cache.resize(expected_len, 0);
        radar_state.orbit_cache.copy_from_slice(&radar_state.static_bg);
        let cache_buf = &mut radar_state.orbit_cache;

        // 5.4 Planetary, Stellar & Local Moon Orbits (projected relative to `map_center_pos`)
        for (ent, _target, _pos, orbit, sat_opt) in orbiting_bodies_query.iter() {
            let parent_pos = orbit
                .parent
                .and_then(|p| all_targets_query.get(p).ok().map(|(_, _, p_pos, _, _, _, _, _)| p_pos.0))
                .unwrap_or(DVec3::ZERO);
            let parent_rel = parent_pos - map_center_pos;
            let a = orbit.semi_major_axis;
            let e = orbit.eccentricity;
            let parent_dist_px = ((parent_rel.x * parent_rel.x + parent_rel.z * parent_rel.z).sqrt()
                / view_radius_m)
                * (RADAR_MAX_R as f64);
            let r_min_px = ((a * (1.0 - e)) / view_radius_m) * (RADAR_MAX_R as f64);
            let r_max_px = ((a * (1.0 + e)) / view_radius_m) * (RADAR_MAX_R as f64);
            // Only draw satellite/moon orbits when zoomed in closely around their parent planet
            let min_visible_px = if sat_opt.is_some() { 6.0 } else { 1.2 };
            let cull_margin = (RADAR_MAX_R as f64) * 1.15;

            // Exact annulus intersection test against the radar disc:
            // - Outer apoapsis must reach the disc (`parent_dist_px - r_max_px <= cull_margin`)
            // - Inner periapsis hole must NOT completely swallow the disc (`r_min_px - parent_dist_px <= cull_margin`)
            if r_max_px >= min_visible_px
                && (parent_dist_px - r_max_px) <= cull_margin
                && (r_min_px - parent_dist_px) <= cull_margin
            {
                let is_targeted = Some(ent) == targeted_entity;
                let orbit_color = if is_targeted {
                    [65, 215, 255, 190] // Glowing bright cyan for targeted destination orbit
                } else {
                    [42, 88, 135, 75]   // Subtle tactical navy for planetary orbits
                };

                let omega_now = orbit.argument_of_periapsis_at_time(sim_coord_time_s);
                draw_adaptive_orbit_curve(cache_buf, orbit_color, |e_anom| {
                    let pt_rel =
                        parent_rel + orbit.position_at_eccentric_anomaly_and_omega(e_anom, omega_now);
                    (
                        RADAR_CX as f64 + (pt_rel.x / view_radius_m) * (RADAR_MAX_R as f64),
                        RADAR_CY as f64 + (pt_rel.z / view_radius_m) * (RADAR_MAX_R as f64),
                    )
                });
            }
        }

        // 5.5 Sol Golden Glow (only when Sol is within the radar scope and still dot-sized;
        //     when zoomed in closely, Sol renders as a true-to-scale disk in step 5.6 below)
        let sol_rel = DVec3::ZERO - map_center_pos;
        let sol_px_f = RADAR_CX as f64 + (sol_rel.x / view_radius_m) * (RADAR_MAX_R as f64);
        let sol_py_f = RADAR_CY as f64 + (sol_rel.z / view_radius_m) * (RADAR_MAX_R as f64);
        let sol_r_px = (696_340_000.0 / view_radius_m) * (RADAR_MAX_R as f64);
        let sol_dx = (sol_px_f - RADAR_CX as f64) as f32;
        let sol_dy = (sol_py_f - RADAR_CY as f64) as f32;
        if sol_r_px <= 3.5 && sol_dx * sol_dx + sol_dy * sol_dy <= RADAR_MAX_R * RADAR_MAX_R {
            draw_disc(cache_buf, sol_px_f.round() as i32, sol_py_f.round() as i32, 4, [255, 200, 60, 110]);
            draw_disc(cache_buf, sol_px_f.round() as i32, sol_py_f.round() as i32, 2, [255, 245, 170, 255]);
        }

        radar.cached_orbit_radius_m = view_radius_m;
        radar.cached_orbit_target = targeted_entity;
        radar.cached_orbit_center = map_center_pos;
        radar.cached_orbit_time_s = sim_coord_time_s;
    }

    let Some(image) = images.get_mut(&radar.image_handle) else {
        return;
    };
    let buf = &mut image.data;
    if buf.len() == radar.orbit_cache.len() {
        buf.copy_from_slice(&radar.orbit_cache);
    }

    // 5.5b Live Osculating Ship Orbit Line (drawn dynamically at spawn, during & after `[J]`
    //      orbit insertion, and whenever gravitationally bound to the dominant or centered body).
    if shuttle.landed_body.is_none() {
        if let Some(rel_state) = rel_state_opt {
            let ship_pos_full = shuttle_upos.0 + shuttle.position_residual;
            let ship_vel = rel_state.velocity;

            // Find the dominant gravitating body (highest Newtonian g = GM/r^2), and also check
            // whether the radar's currently centered body holds meaningful gravity for a bound orbit.
            let mut dom_g = 0.0_f64;
            let mut dom_body: Option<(DVec3, DVec3, f64, f64)> = None;
            let mut centered_body: Option<(f64, DVec3, DVec3, f64, f64)> = None;
            let mut inside_event_horizon = false;

            for (ent, target, pos, body_opt, compact_opt, ell_opt, _, vel_opt) in all_targets_query.iter() {
                let mass_kg = compact_opt
                    .map(|c| c.mass_kg)
                    .filter(|&m| m > 0.0)
                    .or_else(|| body_opt.map(|b| b.mass_kg))
                    .unwrap_or(0.0);
                if mass_kg <= 0.0 {
                    continue;
                }
                let r_m = (ship_pos_full - pos.0).length();
                if r_m < 1.0 {
                    continue;
                }
                let g = (crate::raytrace::GRAVITATIONAL_CONSTANT * mass_kg) / (r_m * r_m);
                let b_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                let (b_rad, is_bh, _) =
                    effective_radar_body_geometry(target, body_opt, compact_opt, ell_opt, c_now);
                if is_bh && r_m <= b_rad {
                    inside_event_horizon = true;
                }
                if g > dom_g {
                    dom_g = g;
                    dom_body = Some((pos.0, b_vel, mass_kg, b_rad));
                }
                if radar.center_entity == Some(ent) {
                    centered_body = Some((g, pos.0, b_vel, mass_kg, b_rad));
                }
            }

            let chosen_orbit = if inside_event_horizon {
                None
            } else {
                centered_body
                    .filter(|(cg, _, _, _, _)| dom_g <= 0.0 || *cg >= dom_g * 0.05)
                    .and_then(|(_, bp, bv, bm, br)| {
                        compute_ship_osculating_orbit(ship_pos_full, ship_vel, bp, bv, bm, br, c_now)
                    })
                    .or_else(|| {
                        dom_body.and_then(|(bp, bv, bm, br)| {
                            compute_ship_osculating_orbit(ship_pos_full, ship_vel, bp, bv, bm, br, c_now)
                        })
                    })
            };

            if let Some(orb) = chosen_orbit {
                let r_max_px = (orb.apoapsis_m / view_radius_m) * (RADAR_MAX_R as f64);
                let parent_rel = orb.body_pos - map_center_pos;
                let parent_dist_px = ((parent_rel.x * parent_rel.x + parent_rel.z * parent_rel.z).sqrt()
                    / view_radius_m)
                    * (RADAR_MAX_R as f64);
                let r_min_px = (orb.periapsis_m / view_radius_m) * (RADAR_MAX_R as f64);
                let cull_margin = (RADAR_MAX_R as f64) * 1.15;

                if r_max_px >= 4.5
                    && (parent_dist_px - r_max_px) <= cull_margin
                    && (r_min_px - parent_dist_px) <= cull_margin
                {
                    let intersects_surface = orb.periapsis_m < orb.body_radius_m * 1.005;
                    let ship_orbit_color = if intersects_surface {
                        [255, 145, 75, 185] // Warm coral-amber: sub-orbital / intersecting trajectory
                    } else {
                        [95, 255, 175, 190] // Crisp emerald-mint: stable closed ship orbit
                    };
                    let b_semi = orb.semi_major_axis_m * (1.0 - orb.eccentricity * orb.eccentricity).max(0.0).sqrt();
                    draw_adaptive_orbit_curve(buf, ship_orbit_color, |e_anom| {
                        let (se, ce) = e_anom.sin_cos();
                        let offset = orb.periapsis_dir * (orb.semi_major_axis_m * (ce - orb.eccentricity))
                            + orb.q_dir * (b_semi * se);
                        let pt_rel = parent_rel + offset;
                        (
                            RADAR_CX as f64 + (pt_rel.x / view_radius_m) * (RADAR_MAX_R as f64),
                            RADAR_CY as f64 + (pt_rel.z / view_radius_m) * (RADAR_MAX_R as f64),
                        )
                    });

                    // Mark Periapsis (cyan-white pip) & Apoapsis (amber-mint pip) on eccentric orbits
                    if orb.eccentricity >= 0.04 && r_max_px >= 12.0 {
                        let pe_rel = parent_rel + orb.periapsis_dir * orb.periapsis_m;
                        let ap_rel = parent_rel - orb.periapsis_dir * orb.apoapsis_m;
                        for (pt_rel, pip_col) in [
                            (pe_rel, [215, 255, 240, 235]),
                            (ap_rel, [150, 235, 255, 220]),
                        ] {
                            let px = RADAR_CX as f64 + (pt_rel.x / view_radius_m) * (RADAR_MAX_R as f64);
                            let py = RADAR_CY as f64 + (pt_rel.z / view_radius_m) * (RADAR_MAX_R as f64);
                            let d2 = (px - RADAR_CX as f64).powi(2) + (py - RADAR_CY as f64).powi(2);
                            if d2 <= ((RADAR_MAX_R - 2.0) as f64).powi(2) {
                                draw_disc(buf, px.round() as i32, py.round() as i32, 2, pip_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 5.6 Planetary, Stellar & Compact-Object Bodies (projected relative to `map_center_pos`).
    //     When zoomed in closely enough that a body's true physical/Event-Horizon radius exceeds
    //     its tactical dot size, render it as an anti-aliased true-to-scale disk or live rotating
    //     non-spherical silhouette (`EllipsoidRadii` + `Transform.rotation`), sorted largest first
    //     so orbiting moons & stations draw cleanly on top of parent disks.
    struct RadarBodyDraw<'a> {
        ent: Entity,
        name: &'static str,
        px_f: f64,
        py_f: f64,
        true_r_px: f64,
        min_dot_r: i32,
        is_black_hole: bool,
        accretion_px: Option<(f64, f64)>,
        ergo_radii_m: Option<DVec3>,
        ellipsoid: Option<&'a EllipsoidRadii>,
        rotation: bevy::math::DQuat,
    }
    let px_per_m = (RADAR_MAX_R as f64) / view_radius_m;
    let mut visible_bodies: Vec<RadarBodyDraw<'_>> = Vec::with_capacity(48);
    for (ent, target, pos, body_opt, compact_opt, ell_opt, tf_opt, _) in all_targets_query.iter() {
        let rel = pos.0 - map_center_pos;
        let px_f = RADAR_CX as f64 + rel.x * px_per_m;
        let py_f = RADAR_CY as f64 + rel.z * px_per_m;
        let (phys_r_m, is_black_hole, accretion_m) =
            effective_radar_body_geometry(target, body_opt, compact_opt, ell_opt, c_now);
        let true_r_px = phys_r_m * px_per_m;
        let accretion_px = accretion_m.map(|(rin, rout)| (rin * px_per_m, rout * px_per_m));
        let ergo_radii_m = if is_black_hole && phys_r_m > 0.0 {
            compact_opt.and_then(|co| {
                if co.kerr_spin.abs() > 1e-3 {
                    let eq_m = crate::relativity::kerr_ergosphere_radius_m(
                        0.0,
                        phys_r_m,
                        co.kerr_spin,
                        c_now,
                    );
                    if eq_m > phys_r_m {
                        Some(DVec3::new(eq_m, phys_r_m, eq_m))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
        } else {
            None
        };
        let reach_px = accretion_px
            .map(|(_, rout)| rout.max(true_r_px * 1.5))
            .unwrap_or(true_r_px)
            .max(ergo_radii_m.map(|e| e.x * px_per_m).unwrap_or(0.0))
            .max(3.0);

        let dx = px_f - RADAR_CX as f64;
        let dy = py_f - RADAR_CY as f64;
        let dist_from_scope = (dx * dx + dy * dy).sqrt();
        if dist_from_scope <= (RADAR_MAX_R as f64) + reach_px + 2.0 {
            let min_dot_r = match target.name {
                "Jupiter" | "Saturn" | "Chronos" | "Sagittarius A*" => 3,
                "Ceres" | "Pluto" | "Haumea" | "Makemake" | "Eris" | "Farfarout" => 2,
                _ => 2,
            };
            let rotation = tf_opt
                .map(|t| t.rotation.as_dquat())
                .unwrap_or(bevy::math::DQuat::IDENTITY);
            visible_bodies.push(RadarBodyDraw {
                ent,
                name: target.name,
                px_f,
                py_f,
                true_r_px,
                min_dot_r,
                is_black_hole,
                accretion_px,
                ergo_radii_m,
                ellipsoid: ell_opt,
                rotation,
            });
        }
    }
    visible_bodies.sort_by(|a, b| b.true_r_px.total_cmp(&a.true_r_px));

    for b in &visible_bodies {
        let px = b.px_f.round() as i32;
        let py = b.py_f.round() as i32;
        let is_targeted = Some(b.ent) == targeted_entity;
        let color = planet_radar_color(b.name);
        let render_as_disk = b.true_r_px > (b.min_dot_r as f64) + 0.5;

        if render_as_disk {
            if b.is_black_hole {
                // Soft translucent accretion-disk glow behind the Event Horizon
                if let Some((r_in_px, r_out_px)) = b.accretion_px {
                    draw_accretion_annulus(
                        buf,
                        b.px_f,
                        b.py_f,
                        r_in_px,
                        r_out_px,
                        [color[0], color[1], color[2], 78],
                    );
                }
                // Subtle 1.5 r_s photon-sphere ring when clearly resolved outside the Event Horizon
                let r_photon_px = (b.true_r_px * 1.5).round() as i32;
                if r_photon_px >= 6 && r_photon_px <= 1_200 {
                    draw_circle_outline(
                        buf,
                        px,
                        py,
                        r_photon_px,
                        [color[0], ((color[1] as u16 + 220) / 2) as u8, 120, 85],
                    );
                }
                // Kerr Ergosphere (Electric Indigo, matching 3D `[F10]` debug wireframe):
                // shown only when the equatorial bulge clears the Event Horizon by >= 2.5 px
                // (hides cleanly when zoomed out or for slow-spinning Black Holes like Gaia BH1).
                if let Some(ergo_radii_m) = b.ergo_radii_m {
                    let ergo_eq_px = ergo_radii_m.x * px_per_m;
                    if (ergo_eq_px - b.true_r_px) >= 2.5 && ergo_eq_px <= 1_400.0 {
                        draw_scaled_ellipsoid_disc(
                            buf,
                            b.px_f,
                            b.py_f,
                            ergo_radii_m,
                            b.rotation,
                            px_per_m,
                            [122, 133, 255, 38],
                            [122, 133, 255, 220],
                        );
                    }
                }
                // Pitch-black Event Horizon disk at exact 1.0 r_s with a crisp luminous horizon rim
                draw_scaled_body_disc(buf, b.px_f, b.py_f, b.true_r_px, [4, 5, 10, 245], color);
                // Central singularity pinpoint (`r = 0`) inside resolved Black Hole Event Horizons
                if b.true_r_px >= 4.0 {
                    let halo_r = if b.true_r_px >= 10.0 { 2.5 } else { 1.6 };
                    let halo_col = [235, 70, 185, 130];
                    let core_col = [255, 235, 255, 255];
                    draw_scaled_body_disc(buf, b.px_f, b.py_f, halo_r, halo_col, halo_col);
                    draw_scaled_body_disc(buf, b.px_f, b.py_f, 1.15, core_col, core_col);
                }
            } else {
                // True-scale planet/moon/star disk (or rotating non-spherical triaxial/irregular shape)
                let fill = if b.name == "Sol" {
                    [255, 225, 105, 220]
                } else {
                    [
                        ((color[0] as u16 * 65) / 100) as u8,
                        ((color[1] as u16 * 65) / 100) as u8,
                        ((color[2] as u16 * 65) / 100) as u8,
                        185,
                    ]
                };
                if let Some(ell) = b.ellipsoid {
                    if ell.surface_grid.is_some() {
                        draw_irregular_silhouette_disc(
                            buf,
                            b.px_f,
                            b.py_f,
                            ell,
                            b.rotation,
                            px_per_m,
                            fill,
                            color,
                        );
                    } else {
                        draw_scaled_ellipsoid_disc(
                            buf,
                            b.px_f,
                            b.py_f,
                            ell.radii,
                            b.rotation,
                            px_per_m,
                            fill,
                            color,
                        );
                    }
                } else {
                    draw_scaled_body_disc(buf, b.px_f, b.py_f, b.true_r_px, fill, color);
                }
            }
        } else {
            draw_disc(buf, px, py, b.min_dot_r, color);
        }

        // Highlight targeted destination with a 4-corner bracket reticle scaled around the body
        if is_targeted {
            let bracket_span = if render_as_disk {
                (b.true_r_px.round() as i32 + 4).clamp(5, RADAR_MAX_R as i32 - 3)
            } else {
                5
            };
            draw_target_bracket(buf, px, py, bracket_span, [60, 255, 150, 240]);
        }
    }

    // 5.7 Mouse Hover Ring
    if let Some((h_px, h_py, h_r)) = hovered_candidate_screen_pos {
        let hover_ring_color = if in_autonomous_flight {
            [235, 120, 40, 190] // Muted amber when target selection is locked by autopilot
        } else {
            [100, 225, 255, 230] // Cyan when selectable
        };
        draw_circle_outline(buf, h_px.round() as i32, h_py.round() as i32, h_r, hover_ring_color);
    }

    // 5.8 Off-Screen Target Indicator Arrow (Cyan/Teal)
    if let Some((rim_x, rim_y, phi)) = offscreen_target {
        draw_offscreen_arrow(buf, rim_x, rim_y, phi, [60, 215, 255, 255], [200, 245, 255, 255]);
    }

    // 5.9 Shuttle / Player: Cross of Origin & Chevron (if On-Screen) OR Off-Screen Ship Arrow (if Off-Screen)
    if !ship_is_offscreen {
        let spx = ship_px_f.round() as i32;
        let spy = ship_py_f.round() as i32;

        // Draw the user-requested perpendicular origin cross lines with coordinate ticks
        let cross_color = [60, 220, 130, 130];
        draw_ship_cross_of_origin(buf, spx, spy, cross_color);

        draw_ship_marker(buf, ship_px_f as f32, ship_py_f as f32, heading_rad);
    } else if let Some((rim_x, rim_y, phi)) = offscreen_ship {
        // Draw bright green arrow on the radar perimeter pointing to the distant ship
        draw_offscreen_arrow(buf, rim_x, rim_y, phi, [80, 255, 140, 255], [220, 255, 240, 255]);
    }
}

/// Formats a non-negative radar distance (given in AU) dynamically into m, km, M km, AU, ly, or kly.
pub fn format_radar_distance_au(dist_au: f64) -> String {
    let au_per_ly = crate::navigation::LIGHT_YEAR_METERS / ASTRONOMICAL_UNIT;
    if dist_au >= au_per_ly * 0.1 {
        let ly = dist_au / au_per_ly;
        if ly >= 1_000.0 {
            format!("{:.2} kly", ly / 1_000.0)
        } else {
            format!("{:.2} ly", ly)
        }
    } else if dist_au >= 0.01 {
        format!("{:.2} AU", dist_au)
    } else {
        let dist_m = dist_au * ASTRONOMICAL_UNIT;
        if dist_m >= 1.0e9 {
            format!("{:.2}M km", dist_m / 1.0e9)
        } else if dist_m >= 1_000.0 {
            format!("{:.0} km", dist_m / 1_000.0)
        } else {
            format!("{:.0} m", dist_m)
        }
    }
}

/// Formats a signed radar coordinate (given in AU) using the unit appropriate for `ref_dist_au`.
pub fn format_radar_coord_au(coord_au: f64, ref_dist_au: f64) -> String {
    let au_per_ly = crate::navigation::LIGHT_YEAR_METERS / ASTRONOMICAL_UNIT;
    if ref_dist_au >= au_per_ly * 0.1 {
        let ly = coord_au / au_per_ly;
        if ref_dist_au >= au_per_ly * 1_000.0 {
            format!("{:+.2} kly", ly / 1_000.0)
        } else {
            format!("{:+.2} ly", ly)
        }
    } else if ref_dist_au >= 0.01 {
        format!("{:+.2} AU", coord_au)
    } else {
        let coord_m = coord_au * ASTRONOMICAL_UNIT;
        let ref_m = ref_dist_au * ASTRONOMICAL_UNIT;
        if ref_m >= 1.0e9 {
            format!("{:+.2}M km", coord_m / 1.0e9)
        } else if ref_m >= 1_000.0 {
            format!("{:+.0} km", coord_m / 1_000.0)
        } else {
            format!("{:+.0} m", coord_m)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radar_pixel_buffer_dimensions() {
        assert_eq!(RADAR_PIXEL_SIZE, 280);
        let expected_bytes = RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4;
        assert_eq!(expected_bytes, 313_600);
    }

    #[test]
    fn test_planet_radar_color_mapping() {
        let sol = planet_radar_color("Sol");
        assert_eq!(sol[0], 255);
        assert!(sol[1] > 200);

        let earth = planet_radar_color("Earth");
        assert_eq!(earth, [75, 160, 240, 255]);

        let mars = planet_radar_color("Mars");
        assert_eq!(mars, [225, 90, 70, 255]);

        let haumea = planet_radar_color("Haumea");
        assert_eq!(haumea, [225, 235, 230, 255]);
    }

    #[test]
    fn test_radar_ecliptic_coordinate_projection() {
        let view_radius = 2.2 * ASTRONOMICAL_UNIT;

        let sol_x = 0.0;
        let sol_z = 0.0;
        let sol_px = RADAR_CX as f64 + (sol_x / view_radius) * (RADAR_MAX_R as f64);
        let sol_py = RADAR_CY as f64 + (sol_z / view_radius) * (RADAR_MAX_R as f64);
        assert!((sol_px - RADAR_CX as f64).abs() < 1e-6);
        assert!((sol_py - RADAR_CY as f64).abs() < 1e-6);

        // Planet at +X (East/Right in 3D) maps to right of radar center (px > RADAR_CX)
        let earth_x = ASTRONOMICAL_UNIT;
        let earth_z = 0.0;
        let earth_px = RADAR_CX as f64 + (earth_x / view_radius) * (RADAR_MAX_R as f64);
        let earth_py = RADAR_CY as f64 + (earth_z / view_radius) * (RADAR_MAX_R as f64);
        assert!(earth_px > RADAR_CX as f64);
        assert!((earth_py - RADAR_CY as f64).abs() < 1e-6);

        // Planet at -Z (North/Forward in 3D) maps to top of radar screen (py < RADAR_CY)
        let fwd_z = -ASTRONOMICAL_UNIT;
        let fwd_py = RADAR_CY as f64 + (fwd_z / view_radius) * (RADAR_MAX_R as f64);
        assert!(fwd_py < RADAR_CY as f64, "Forward (-Z) in 3D must map to top of radar scope");

        // Planet at +Z (South/Aft in 3D) maps to bottom of radar screen (py > RADAR_CY)
        let aft_z = ASTRONOMICAL_UNIT;
        let aft_py = RADAR_CY as f64 + (aft_z / view_radius) * (RADAR_MAX_R as f64);
        assert!(aft_py > RADAR_CY as f64, "Backward (+Z) in 3D must map to bottom of radar scope");
    }

    #[test]
    fn test_ship_heading_and_chirality() {
        // Forward flight (-Z in 3D) must point UP on screen (Δy < 0, Δx = 0)
        let fwd_unrotated = -Vec3::Z;
        let heading_fwd = fwd_unrotated.z.atan2(fwd_unrotated.x);
        let tip_dx = heading_fwd.cos();
        let tip_dy = heading_fwd.sin();
        assert!(tip_dx.abs() < 1e-5, "Forward flight should have dx = 0 on screen");
        assert!(tip_dy < -0.99, "Forward flight should point directly UP (dy < 0) on screen");

        // Turning left (yaw counter-clockwise in 3D around +Y) rotates -Z toward -X
        let yaw_left = Quat::from_rotation_y(15.0_f32.to_radians());
        let fwd_left = (yaw_left * -Vec3::Z).normalize();
        assert!(fwd_left.x < 0.0, "Yawing left in 3D must rotate heading into negative X");
        let heading_left = fwd_left.z.atan2(fwd_left.x);
        let tip_dx_left = heading_left.cos();
        assert!(tip_dx_left < -0.2, "Turning left in 3D must point left (negative dx) on radar screen");

        // Turning right (yaw clockwise in 3D around +Y) rotates -Z toward +X
        let yaw_right = Quat::from_rotation_y(-15.0_f32.to_radians());
        let fwd_right = (yaw_right * -Vec3::Z).normalize();
        assert!(fwd_right.x > 0.0, "Yawing right in 3D must rotate heading into positive X");
        let heading_right = fwd_right.z.atan2(fwd_right.x);
        let tip_dx_right = heading_right.cos();
        assert!(tip_dx_right > 0.2, "Turning right in 3D must point right (positive dx) on radar screen");

        // Relative targets: From ship looking down -Z, Mars at (-X) is on the left, Mercury at (+X) is on the right
        let view_radius = 2.0 * ASTRONOMICAL_UNIT;
        let mars_x = -0.5 * ASTRONOMICAL_UNIT;
        let mercury_x = 0.5 * ASTRONOMICAL_UNIT;
        let mars_px = RADAR_CX as f64 + (mars_x / view_radius) * (RADAR_MAX_R as f64);
        let mercury_px = RADAR_CX as f64 + (mercury_x / view_radius) * (RADAR_MAX_R as f64);
        assert!(mars_px < RADAR_CX as f64, "Body on player's left (-X) must appear on the left on radar");
        assert!(mercury_px > RADAR_CX as f64, "Body on player's right (+X) must appear on the right on radar");
        assert!(mercury_px > mars_px, "Mercury on the right of Mars must have px_mercury > px_mars");
    }

    #[test]
    fn test_cross_of_origin_raster_safety() {
        let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        draw_ship_cross_of_origin(&mut buf, RADAR_CX as i32, RADAR_CY as i32, [60, 220, 130, 130]);
        let center_idx = ((RADAR_CY as usize) * RADAR_PIXEL_SIZE + (RADAR_CX as usize)) * 4;
        assert_eq!(buf[center_idx + 3], 0, "Center of cross must leave a gap for ship chevron");

        let arm_idx = ((RADAR_CY as usize) * RADAR_PIXEL_SIZE + (RADAR_CX as usize + 20)) * 4;
        assert!(buf[arm_idx + 3] > 0, "Crosshair line must be drawn");
    }

    #[test]
    fn test_target_focus_zoom_independent_of_ship() {
        // Target is Earth (1.0 AU), while ship is at Pluto (40.0 AU)
        let earth_pos = DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0);
        let dist_target_sol = (earth_pos.x * earth_pos.x + earth_pos.z * earth_pos.z).sqrt();
        let tgt_au = dist_target_sol / ASTRONOMICAL_UNIT;

        let target_r_au = if tgt_au <= 1.8 {
            2.2
        } else {
            tgt_au * 1.35
        };

        // Target focus must zoom in to terrestrial scale (2.2 AU) regardless of ship at 40 AU.
        assert_eq!(target_r_au, 2.2);
    }

    #[test]
    fn test_offscreen_ship_and_target_arrows() {
        let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        let rim_x = RADAR_CX + RADAR_MAX_R - 4.0;
        let rim_y = RADAR_CY;

        // Draw offscreen arrow
        draw_offscreen_arrow(&mut buf, rim_x, rim_y, 0.0, [80, 255, 140, 255], [220, 255, 240, 255]);

        let center_idx = ((rim_y as usize) * RADAR_PIXEL_SIZE + (rim_x as usize)) * 4;
        assert!(buf[center_idx + 3] > 0, "Pip on rim must be drawn");
    }

    #[test]
    fn test_radar_relative_cursor_exact_pixel_mapping() {
        // Test 1: Sol at exact center of radar
        let norm_center = Vec2::new(0.5, 0.5);
        let cursor_x = norm_center.x * RADAR_PIXEL_SIZE as f32;
        let cursor_y = norm_center.y * RADAR_PIXEL_SIZE as f32;
        assert_eq!(cursor_x, RADAR_CX);
        assert_eq!(cursor_y, RADAR_CY);

        // Test 2: Venus located 30 pixels above Sol on radar (y = 110.0)
        let venus_y_expected = 110.0f32;
        let norm_venus = Vec2::new(0.5, venus_y_expected / RADAR_PIXEL_SIZE as f32);
        let calculated_y = norm_venus.y * RADAR_PIXEL_SIZE as f32;
        assert!((calculated_y - venus_y_expected).abs() < 1e-4, "Cursor at Venus must map directly to Venus y-coordinate with zero offset");
    }

    #[test]
    fn test_radar_manual_scroll_zoom_scaling() {
        let mut radar = OrbitalRadarState::default();
        let initial_r = radar.target_radius_m;

        // Scroll Up (zoom in, scroll_delta = 1.0)
        let scroll_up = 1.0f32;
        let zoom_in_factor = (1.18f64).powf(-scroll_up as f64);
        radar.target_radius_m = (radar.target_radius_m * zoom_in_factor).clamp(0.15 * ASTRONOMICAL_UNIT, 350.0 * ASTRONOMICAL_UNIT);
        radar.zoom_mode = RadarZoomMode::Manual;

        assert_eq!(radar.zoom_mode, RadarZoomMode::Manual);
        assert!(radar.target_radius_m < initial_r, "Scrolling up must zoom in (decrease scope radius)");

        // Scroll Down (zoom out, scroll_delta = -2.0)
        let scroll_down = -2.0f32;
        let zoom_out_factor = (1.18f64).powf(-scroll_down as f64);
        radar.target_radius_m = (radar.target_radius_m * zoom_out_factor).clamp(0.15 * ASTRONOMICAL_UNIT, 350.0 * ASTRONOMICAL_UNIT);
        assert!(radar.target_radius_m > initial_r, "Scrolling down must zoom out (increase scope radius)");

        // Minimum clamping check
        let extreme_scroll_in = 50.0f32;
        radar.target_radius_m = (radar.target_radius_m * (1.18f64).powf(-extreme_scroll_in as f64))
            .clamp(0.15 * ASTRONOMICAL_UNIT, 350.0 * ASTRONOMICAL_UNIT);
        assert!((radar.target_radius_m - 0.15 * ASTRONOMICAL_UNIT).abs() < 1e-3, "Must clamp to minimum radius");

        // Maximum clamping check
        let extreme_scroll_out = -100.0f32;
        radar.target_radius_m = (radar.target_radius_m * (1.18f64).powf(-extreme_scroll_out as f64))
            .clamp(0.15 * ASTRONOMICAL_UNIT, 350.0 * ASTRONOMICAL_UNIT);
        assert!((radar.target_radius_m - 350.0 * ASTRONOMICAL_UNIT).abs() < 1e-3, "Must clamp to maximum radius");
    }

    #[test]
    fn test_radar_manual_zoom_shift_n_cycle() {
        let mut zoom_mode = RadarZoomMode::Manual;

        // Pressing Shift+N when in Manual mode must reset to ShipAuto
        zoom_mode = match zoom_mode {
            RadarZoomMode::ShipAuto => RadarZoomMode::TargetFocus,
            RadarZoomMode::TargetFocus => RadarZoomMode::ShipAuto,
            RadarZoomMode::Manual => RadarZoomMode::ShipAuto,
        };
        assert_eq!(zoom_mode, RadarZoomMode::ShipAuto, "Shift+N in Manual mode must return to ShipAuto");

        // Pressing Shift+N when in ShipAuto (with target) switches to TargetFocus
        zoom_mode = match zoom_mode {
            RadarZoomMode::ShipAuto => RadarZoomMode::TargetFocus,
            RadarZoomMode::TargetFocus => RadarZoomMode::ShipAuto,
            RadarZoomMode::Manual => RadarZoomMode::ShipAuto,
        };
        assert_eq!(zoom_mode, RadarZoomMode::TargetFocus);
    }

    #[test]
    fn test_radar_manual_zoom_tier_naming() {
        let tier_name_for_radius = |r_au: f64| {
            if r_au <= 1.8 {
                "MANUAL (TERRESTRIAL)"
            } else if r_au <= 3.8 {
                "MANUAL (ASTEROID BELT)"
            } else if r_au <= 7.5 {
                "MANUAL (JOVIAN)"
            } else if r_au <= 14.5 {
                "MANUAL (SATURNIAN)"
            } else if r_au <= 24.0 {
                "MANUAL (URANIAN)"
            } else if r_au <= 35.0 {
                "MANUAL (NEPTUNIAN)"
            } else if r_au <= 60.0 {
                "MANUAL (KUIPER BELT)"
            } else if r_au <= 110.0 {
                "MANUAL (SCATTERED DISC)"
            } else {
                "MANUAL (TRANS-NEPTUNIAN)"
            }
        };

        assert_eq!(tier_name_for_radius(1.0), "MANUAL (TERRESTRIAL)");
        assert_eq!(tier_name_for_radius(2.7), "MANUAL (ASTEROID BELT)");
        assert_eq!(tier_name_for_radius(5.2), "MANUAL (JOVIAN)");
        assert_eq!(tier_name_for_radius(9.5), "MANUAL (SATURNIAN)");
        assert_eq!(tier_name_for_radius(19.2), "MANUAL (URANIAN)");
        assert_eq!(tier_name_for_radius(30.0), "MANUAL (NEPTUNIAN)");
        assert_eq!(tier_name_for_radius(45.0), "MANUAL (KUIPER BELT)");
        assert_eq!(tier_name_for_radius(90.0), "MANUAL (SCATTERED DISC)");
        assert_eq!(tier_name_for_radius(140.0), "MANUAL (TRANS-NEPTUNIAN)");
    }

    #[test]
    fn test_radar_eccentric_orbit_projection_and_focus() {
        // Farfarout: a = 132 AU, e = 0.655
        let a = 19_747_000_000_000.0;
        let e = 0.6550;
        let orbit = KeplerOrbit::eccentric(None, a, e, 0.0, 0.0, 0.0, 1000.0, 0.0);

        let view_radius_m = 250.0 * ASTRONOMICAL_UNIT;

        let peri_pt = orbit.position_at_eccentric_anomaly(0.0);
        let aph_pt = orbit.position_at_eccentric_anomaly(std::f64::consts::PI);

        let peri_px = RADAR_CX as f64 + (peri_pt.x / view_radius_m) * (RADAR_MAX_R as f64);
        let peri_py = RADAR_CY as f64 + (peri_pt.z / view_radius_m) * (RADAR_MAX_R as f64);

        let aph_px = RADAR_CX as f64 + (aph_pt.x / view_radius_m) * (RADAR_MAX_R as f64);
        let aph_py = RADAR_CY as f64 + (aph_pt.z / view_radius_m) * (RADAR_MAX_R as f64);

        let dist_peri_from_sol = ((peri_px - RADAR_CX as f64).powi(2) + (peri_py - RADAR_CY as f64).powi(2)).sqrt();
        let dist_aph_from_sol = ((aph_px - RADAR_CX as f64).powi(2) + (aph_py - RADAR_CY as f64).powi(2)).sqrt();

        // Sol is at RADAR_CX, RADAR_CY. Aphelion must be much farther from Sol than perihelion:
        assert!(dist_aph_from_sol > dist_peri_from_sol * 4.0, "Aphelion on radar must be > 4x farther from Sol than perihelion");

        // The midpoint of perihelion and aphelion (the geometric center of the ellipse) is offset from Sol
        let center_px = (peri_px + aph_px) * 0.5;
        let offset_px = (center_px - RADAR_CX as f64).abs();
        let expected_offset_px = ((a * e) / view_radius_m) * (RADAR_MAX_R as f64);
        assert!((offset_px - expected_offset_px).abs() < 1e-4, "Geometric center must be offset from Sol by a*e on radar screen");
    }

    #[test]
    fn test_radar_map_double_click_timing_and_aim() {
        let mut radar = OrbitalRadarState::default();
        let dummy_entity_1 = Entity::from_raw(42);
        let dummy_entity_2 = Entity::from_raw(99);

        // First click on entity 1 at t = 10.0s
        let t1 = 10.0f64;
        let is_dc_1 = radar.last_clicked_entity == Some(dummy_entity_1)
            && (t1 - radar.last_click_time_secs) <= MAP_DOUBLE_CLICK_WINDOW_SECS;
        assert!(!is_dc_1, "First click should not trigger double-click");
        radar.last_click_time_secs = t1;
        radar.last_clicked_entity = Some(dummy_entity_1);

        // Second click on entity 1 within threshold (t = 10.20s, delta = 0.20s <= 0.35s)
        let t2 = 10.20f64;
        let is_dc_2 = radar.last_clicked_entity == Some(dummy_entity_1)
            && (t2 - radar.last_click_time_secs) <= MAP_DOUBLE_CLICK_WINDOW_SECS;
        assert!(is_dc_2, "Second click within window must trigger double-click targeting + aim");
        // Reset timer after double click
        radar.last_click_time_secs = -100.0;
        radar.last_clicked_entity = Some(dummy_entity_1);

        // Third quick click (t = 10.25s) after a successful double-click must NOT re-trigger double-click
        let t3 = 10.25f64;
        let is_dc_3 = radar.last_clicked_entity == Some(dummy_entity_1)
            && (t3 - radar.last_click_time_secs) <= MAP_DOUBLE_CLICK_WINDOW_SECS;
        assert!(!is_dc_3, "Immediate third click must not trigger double click again");
        radar.last_click_time_secs = t3;
        radar.last_clicked_entity = Some(dummy_entity_1);

        // Click on a DIFFERENT entity (dummy_entity_2) at t = 10.35s must NOT trigger double-click
        let t4 = 10.35f64;
        let is_dc_4 = radar.last_clicked_entity == Some(dummy_entity_2)
            && (t4 - radar.last_click_time_secs) <= MAP_DOUBLE_CLICK_WINDOW_SECS;
        assert!(!is_dc_4, "Clicking a different entity must not trigger double click");
        radar.last_click_time_secs = t4;
        radar.last_clicked_entity = Some(dummy_entity_2);

        // Click on entity 2 after threshold expired (t = 11.00s, delta = 0.65s > 0.35s)
        let t5 = 11.00f64;
        let is_dc_5 = radar.last_clicked_entity == Some(dummy_entity_2)
            && (t5 - radar.last_click_time_secs) <= MAP_DOUBLE_CLICK_WINDOW_SECS;
        assert!(!is_dc_5, "Clicking after double click window expired must not trigger double click");
    }

    #[test]
    fn test_radar_interstellar_ly_formatting() {
        let au_per_ly = crate::navigation::LIGHT_YEAR_METERS / ASTRONOMICAL_UNIT;
        assert_eq!(format_radar_distance_au(57.89), "57.89 AU");
        assert_eq!(format_radar_distance_au(500.0), "500.00 AU");
        assert_eq!(format_radar_distance_au(6.83 * au_per_ly), "6.83 ly");
        assert_eq!(format_radar_distance_au(1500.0 * au_per_ly), "1.50 kly");
        assert_eq!(format_radar_coord_au(-6.67 * au_per_ly, 6.83 * au_per_ly), "-6.67 ly");
        assert_eq!(format_radar_coord_au(-42.5, 57.89), "-42.50 AU");
    }

    #[test]
    fn test_radar_static_background_cache_pixels() {
        let bg = build_static_radar_background();
        assert_eq!(bg.len(), RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4);
        // Center pixel (inside 6 px Sol crosshair gap): deep tactical dark navy
        let center_idx = ((RADAR_CY as usize) * RADAR_PIXEL_SIZE + (RADAR_CX as usize)) * 4;
        assert_eq!(&bg[center_idx..center_idx + 4], &[6, 10, 20, 230]);
        // Outer corner padding pixel (0, 0)
        assert_eq!(&bg[0..4], &[3, 5, 10, 240]);
        // Pixel along Sol crosshair arm (cx + 20, cy) should be alpha-blended brighter than navy interior
        let axis_idx = ((RADAR_CY as usize) * RADAR_PIXEL_SIZE + (RADAR_CX as usize + 20)) * 4;
        assert!(bg[axis_idx + 2] > 20, "Static background must include pre-rendered Sol crosshair");
    }

    #[test]
    fn test_radar_right_click_centers_on_target_and_toggles_back_to_sol() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<MouseWheel>();
        app.insert_resource(Assets::<Image>::default());

        let img = Image::new_fill(
            Extent3d {
                width: RADAR_PIXEL_SIZE as u32,
                height: RADAR_PIXEL_SIZE as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 255],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        let img_handle = app.world_mut().resource_mut::<Assets<Image>>().add(img);

        let mut radar_state = OrbitalRadarState::default();
        radar_state.image_handle = img_handle;
        app.insert_resource(radar_state);

        // Unlocked window (Free Mouse mode)
        let mut win = Window::default();
        win.cursor_options.grab_mode = CursorGrabMode::None;
        app.world_mut().spawn((win, PrimaryWindow));

        // Shuttle near Sol
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0)),
            Transform::IDENTITY,
            crate::relativity::RelativisticState::default(),
        ));

        // Sagittarius A* at 26.67 kly + Star S2 orbiting it at a = 970 AU, e = 0.885
        let sgra_pos = DVec3::new(
            -1_457.7 * crate::navigation::LIGHT_YEAR_METERS,
            -2_606.1 * crate::navigation::LIGHT_YEAR_METERS,
            26_502.3 * crate::navigation::LIGHT_YEAR_METERS,
        );
        let sgra_ent = app
            .world_mut()
            .spawn((
                NavTarget {
                    name: "Sagittarius A*",
                    classification: "Supermassive Black Hole",
                    radius_m: 1.27e10,
                },
                UniversalPosition(sgra_pos),
            ))
            .id();
        let s2_orbit = KeplerOrbit::eccentric(
            Some(sgra_ent),
            970.0 * ASTRONOMICAL_UNIT,
            0.885,
            0.0,
            0.0,
            0.0,
            16.05 * 365.25 * 86_400.0,
            0.0,
        );
        let (s2_offset, _) = s2_orbit.evaluate_state_at_time(0.0);
        let _s2_ent = app
            .world_mut()
            .spawn((
                NavTarget {
                    name: "Star S2",
                    classification: "B0V Star",
                    radius_m: 4.87e9,
                },
                UniversalPosition(sgra_pos + s2_offset),
                s2_orbit,
            ))
            .id();

        let mut nav = NavigationComputer::default();
        nav.target_entity = Some(sgra_ent);
        nav.target_name = "Sagittarius A*".to_string();
        app.insert_resource(nav);

        // Radar UI node with cursor over the center of the radar disc
        let mut rel_cur = RelativeCursorPosition::default();
        rel_cur.normalized = Some(Vec2::new(0.5, 0.5));
        app.world_mut().spawn((
            OrbitalRadarImageNode,
            rel_cur,
            Interaction::Hovered,
        ));
        app.world_mut().spawn((OrbitalRadarTelemetryText, Text::new("")));

        app.add_systems(Update, update_orbital_radar_system);

        // 1. Right-click empty radar space -> centers on locked target (Sagittarius A*) and frames S2's orbit.
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear_just_pressed(MouseButton::Right);
            mb.clear_just_released(MouseButton::Right);
        }

        let r1 = app.world().resource::<OrbitalRadarState>();
        assert_eq!(
            r1.center_entity,
            Some(sgra_ent),
            "Right-clicking radar must center map on locked target (Sagittarius A*)"
        );
        let r_au = r1.current_radius_m / ASTRONOMICAL_UNIT;
        assert!(
            r_au > 1_800.0 && r_au < 3_000.0,
            "Centering on Sagittarius A* must auto-frame Star S2's ~1,829 AU apoapsis (got {:.1} AU)",
            r_au
        );
        assert!(
            (r1.cached_orbit_center - sgra_pos).length() < 1.0,
            "Orbit cache center must match Sagittarius A* world position"
        );

        // 2. Right-click again -> toggles center back to Sol.
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();

        let r2 = app.world().resource::<OrbitalRadarState>();
        assert_eq!(
            r2.center_entity, None,
            "Second right-click on already-centered target must toggle radar center back to Sol"
        );
        assert_eq!(r2.zoom_mode, RadarZoomMode::ShipAuto);
    }

    #[test]
    fn test_radar_line_clipping_handles_huge_zoomed_orbits_in_o1() {
        // When zoomed tightly onto Terra/Jupiter (e.g. 0.002 AU), outer planetary orbits span
        // tens of millions of pixels. Liang-Barsky clipping must reject off-screen segments
        // and clip crossing chords cleanly in O(RADAR_PIXEL_SIZE) without ever stalling.
        let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        let start = std::time::Instant::now();
        for _ in 0..240 {
            // Wholly off-screen 60-million-pixel segment (like Sedna at 0.002 AU zoom)
            draw_line_f64(&mut buf, -60_000_000.0, 5_000_000.0, 60_000_000.0, 5_000_000.0, [255, 255, 255, 255]);
            // Crossing chord spanning 100 million pixels right through radar center
            draw_line_f64(&mut buf, -50_000_000.0, RADAR_CY as f64, 50_000_000.0, RADAR_CY as f64, [65, 215, 255, 255]);
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert!(
            elapsed_ms < 50.0,
            "240 clipped 100M-pixel chords must finish in < 50 ms (took {:.2} ms)",
            elapsed_ms
        );
        // Center pixel must have been painted by the clipped crossing chord
        let idx = ((RADAR_CY as usize) * RADAR_PIXEL_SIZE + (RADAR_CX as usize)) * 4;
        assert_eq!(&buf[idx..idx + 4], &[65, 215, 255, 255]);
    }

    #[test]
    fn test_radar_true_scale_disks_and_close_range_formatting() {
        // 1. Sub-0.01 AU formatting displays readable km / M km units instead of "0.00 AU"
        assert_eq!(format_radar_distance_au(15_000_000.0 / ASTRONOMICAL_UNIT), "15000 km");
        assert_eq!(format_radar_distance_au(1_490_000_000.0 / ASTRONOMICAL_UNIT), "1.49M km");
        assert_eq!(
            format_radar_coord_au(-6_371_000.0 / ASTRONOMICAL_UNIT, 15_000_000.0 / ASTRONOMICAL_UNIT),
            "-6371 km"
        );

        // 2. Render Sagittarius A* centered at 0.18 AU manual zoom (matching the user's screenshot):
        //    Event Horizon r_s = 12.7e9 m -> ~62.3 px radius (pitch-black interior + amber-orange rim)
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<MouseWheel>();
        app.insert_resource(Assets::<Image>::default());

        let img = Image::new_fill(
            Extent3d {
                width: RADAR_PIXEL_SIZE as u32,
                height: RADAR_PIXEL_SIZE as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 255],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        let img_handle = app.world_mut().resource_mut::<Assets<Image>>().add(img);

        let sgra_pos = DVec3::new(0.0, 0.0, 1.0e18);
        let sgra_rs = 12.7e9;
        let sgra_ent = app
            .world_mut()
            .spawn((
                NavTarget {
                    name: "Sagittarius A*",
                    classification: "Supermassive Black Hole",
                    radius_m: sgra_rs,
                },
                UniversalPosition(sgra_pos),
                GravitatingCompactObject {
                    kind: crate::gr::CompactObjectKind::BlackHole,
                    mass_kg: 4_300_000.0 * crate::gr::SOLAR_MASS_KG,
                    kerr_spin: 0.90,
                    accretion_inner_m: sgra_rs * 2.32,
                    accretion_outer_m: sgra_rs * 12.0,
                },
            ))
            .id();

        let mut radar_state = OrbitalRadarState::default();
        radar_state.image_handle = img_handle.clone();
        radar_state.center_entity = Some(sgra_ent);
        radar_state.zoom_mode = RadarZoomMode::Manual;
        let view_r_m = 0.18 * ASTRONOMICAL_UNIT;
        radar_state.target_radius_m = view_r_m;
        radar_state.current_radius_m = view_r_m;
        app.insert_resource(radar_state);

        // Shuttle hovering just outside the Event Horizon at 1.04 r_s
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(sgra_pos + DVec3::new(sgra_rs * 1.04, 0.0, 0.0)),
            Transform::IDENTITY,
            crate::relativity::RelativisticState::default(),
        ));
        app.insert_resource(NavigationComputer::default());
        app.world_mut().spawn((OrbitalRadarTelemetryText, Text::new("")));
        app.add_systems(Update, update_orbital_radar_system);
        app.update();

        let images = app.world().resource::<Assets<Image>>();
        let data = &images.get(&img_handle).unwrap().data;
        // Interior pixel deep inside Event Horizon (off the ship's green origin crosshair) must be dark black
        let c_idx = (((RADAR_CY as usize) - 15) * RADAR_PIXEL_SIZE + (RADAR_CX as usize)) * 4;
        assert!(
            data[c_idx] < 16 && data[c_idx + 1] < 16 && data[c_idx + 2] < 20,
            "Event Horizon interior must render dark black, got {:?}",
            &data[c_idx..c_idx + 4]
        );
        // Pixel right on the Event Horizon rim (`r_px ~ 62`) along -Y must glow amber-orange (R > 180)
        let r_px = ((sgra_rs / view_r_m) * (RADAR_MAX_R as f64)).round() as usize;
        let rim_idx = (((RADAR_CY as usize) - r_px) * RADAR_PIXEL_SIZE + (RADAR_CX as usize)) * 4;
        assert!(
            data[rim_idx] > 180 && data[rim_idx + 1] > 80 && data[rim_idx] > data[rim_idx + 2] * 2,
            "Event Horizon rim at r_px={} must glow amber-orange, got {:?}",
            r_px,
            &data[rim_idx..rim_idx + 4]
        );

        // 3. Clipping safety: huge surface-level disk (`r = 50,000 px`) must stay O(visible radar pixels)
        let mut scratch = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        let t0 = std::time::Instant::now();
        draw_scaled_body_disc(
            &mut scratch,
            RADAR_CX as f64 + 49_950.0,
            RADAR_CY as f64,
            50_000.0,
            [45, 100, 155, 185],
            [75, 160, 240, 255],
        );
        assert!(
            t0.elapsed().as_secs_f64() * 1000.0 < 50.0,
            "Huge clipped disk must finish in < 50 ms"
        );
    }

    #[test]
    fn test_radar_rotating_triaxial_ellipsoid_silhouette() {
        // Haumea: a = 1,161 km (X), b = 513 km (Y pole), c = 852 km (Z)
        // At px_per_m such that a = 80 px -> c = 58.7 px:
        // - At 0 deg spin: (cx + 70, cy) is INSIDE, while (cx, cy + 70) is OUTSIDE.
        // - At 90 deg spin around Y: (cx, cy + 70) is INSIDE, while (cx + 70, cy) is OUTSIDE.
        let haumea_radii = DVec3::new(1_161_000.0, 513_000.0, 852_000.0);
        let px_per_m = 80.0 / 1_161_000.0;
        let fill = [146, 152, 149, 255];
        let rim = [225, 235, 230, 255];

        let mut buf0 = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        draw_scaled_ellipsoid_disc(
            &mut buf0,
            RADAR_CX as f64,
            RADAR_CY as f64,
            haumea_radii,
            bevy::math::DQuat::IDENTITY,
            px_per_m,
            fill,
            rim,
        );
        let px_x = ((RADAR_CY as usize) * RADAR_PIXEL_SIZE + (RADAR_CX as usize + 70)) * 4;
        let px_z = (((RADAR_CY as usize + 70) * RADAR_PIXEL_SIZE) + (RADAR_CX as usize)) * 4;
        assert!(buf0[px_x] > 100, "At 0 deg spin, +X tip (70 px) must be inside Haumea egg");
        assert_eq!(buf0[px_z], 0, "At 0 deg spin, +Z waist (70 px > 58.7 px) must be outside Haumea egg");

        let mut buf90 = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        draw_scaled_ellipsoid_disc(
            &mut buf90,
            RADAR_CX as f64,
            RADAR_CY as f64,
            haumea_radii,
            bevy::math::DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2),
            px_per_m,
            fill,
            rim,
        );
        assert_eq!(buf90[px_x], 0, "At 90 deg spin, +X waist (70 px) must be outside rotated Haumea egg");
        assert!(buf90[px_z] > 100, "At 90 deg spin, +Z tip (70 px) must be inside rotated Haumea egg");
    }

    #[test]
    fn test_radar_live_ship_osculating_orbit_drawn_around_terra() {
        let terra_r = 6_371_000.0;
        let terra_mass = 5.972_19e24;
        let r_orb = terra_r + 3_500_000.0; // Exact spawn LEO radius (9,871 km)
        let v_circ = (crate::raytrace::GRAVITATIONAL_CONSTANT * terra_mass / r_orb).sqrt();
        let terra_vel = DVec3::new(0.0, 0.0, 29_784.0);

        let orb = compute_ship_osculating_orbit(
            DVec3::new(r_orb, 0.0, 0.0),
            terra_vel + DVec3::new(0.0, 0.0, v_circ),
            DVec3::ZERO,
            terra_vel,
            terra_mass,
            terra_r,
            crate::relativity::REAL_C,
        )
        .expect("Circular LEO at spawn must produce a valid bound osculating orbit");
        assert!(
            (orb.semi_major_axis_m - r_orb).abs() < 10.0,
            "Semi-major axis must match circular LEO radius, got {} vs {}",
            orb.semi_major_axis_m,
            r_orb
        );
        assert!(orb.eccentricity < 1e-4, "Circular LEO must have ~0 eccentricity, got {}", orb.eccentricity);

        // End-to-end radar render centered on Terra at 15,000 km zoom:
        // verifies the emerald-green orbit line is painted opposite the ship at (-r_orb, 0)
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.add_event::<MouseWheel>();
        app.insert_resource(Assets::<Image>::default());

        let img = Image::new_fill(
            Extent3d {
                width: RADAR_PIXEL_SIZE as u32,
                height: RADAR_PIXEL_SIZE as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 255],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        let img_handle = app.world_mut().resource_mut::<Assets<Image>>().add(img);

        let terra_ent = app
            .world_mut()
            .spawn((
                NavTarget {
                    name: "Terra",
                    classification: "Terrestrial Planet",
                    radius_m: terra_r,
                },
                CelestialBody {
                    physical_radius: terra_r,
                    mass_kg: terra_mass,
                },
                UniversalPosition(DVec3::ZERO),
                BodyVelocity(terra_vel),
                Transform::IDENTITY,
            ))
            .id();

        let mut radar_state = OrbitalRadarState::default();
        radar_state.image_handle = img_handle.clone();
        radar_state.center_entity = Some(terra_ent);
        radar_state.zoom_mode = RadarZoomMode::Manual;
        let view_r_m = 15_000_000.0;
        radar_state.target_radius_m = view_r_m;
        radar_state.current_radius_m = view_r_m;
        app.insert_resource(radar_state);

        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(r_orb, 0.0, 0.0)),
            Transform::IDENTITY,
            crate::relativity::RelativisticState {
                velocity: terra_vel + DVec3::new(0.0, 0.0, v_circ),
                ..Default::default()
            },
        ));
        app.insert_resource(NavigationComputer::default());
        app.world_mut().spawn((OrbitalRadarTelemetryText, Text::new("")));
        app.add_systems(Update, update_orbital_radar_system);
        app.update();

        // Check a point on the north side of the ship's circular orbit `(0, -r_orb)` (off the
        // ship's horizontal/vertical crosshairs) for the emerald-green orbit line (`G > 140`)
        let orb_r_px = ((r_orb / view_r_m) * (RADAR_MAX_R as f64)).round() as i32;
        let images = app.world().resource::<Assets<Image>>();
        let data = &images.get(&img_handle).unwrap().data;
        let mut found_green = false;
        for dy in -2..=2 {
            let py = (RADAR_CY as i32 - orb_r_px + dy) as usize;
            let px = RADAR_CX as usize;
            let idx = (py * RADAR_PIXEL_SIZE + px) * 4;
            if data[idx + 1] > 140 && data[idx + 1] > data[idx] + 40 {
                found_green = true;
                break;
            }
        }
        assert!(found_green, "Emerald-green ship orbit ring must be painted around Terra at r_px={}", orb_r_px);
    }

    #[test]
    fn test_radar_adaptive_orbit_zero_sagitta_when_zoomed_on_methone() {
        // Exact repro of Methone (`a = 194,440 km` around Saturn) centered at `SCALE: 46 km`:
        // orbit radius on radar is `557,958 px`. With the old fixed 240-gon, halfway between
        // polygon vertices (`angle = pi/240`) the straight chord cut 48 px off Methone's center.
        // Adaptive midpoint subdivision must keep the orbit line dead-center (`<= 1 px`) at EVERY
        // orbital angle while finishing in < 5 ms.
        let a_m = 194_440_000.0_f64;
        let view_radius_m = 46_000.0_f64;
        let px_per_m = (RADAR_MAX_R as f64) / view_radius_m;

        for phase_rad in [0.0_f64, PI / 240.0, 0.731, 2.419] {
            let methone_rel = DVec3::new(a_m * phase_rad.cos(), 0.0, a_m * phase_rad.sin());
            let parent_rel = -methone_rel; // Saturn relative to radar-centered Methone
            let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
            let t0 = std::time::Instant::now();
            draw_adaptive_orbit_curve(&mut buf, [65, 215, 255, 255], |e_anom| {
                let pt_rel = parent_rel + DVec3::new(a_m * e_anom.cos(), 0.0, a_m * e_anom.sin());
                (
                    RADAR_CX as f64 + pt_rel.x * px_per_m,
                    RADAR_CY as f64 + pt_rel.z * px_per_m,
                )
            });
            assert!(
                t0.elapsed().as_secs_f64() * 1000.0 < 10.0,
                "Adaptive orbit subdivision must run in < 10 ms"
            );
            // Orbit line MUST pass within <= 1 px of Methone's exact center `(RADAR_CX, RADAR_CY)`
            let mut hit_center = false;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let px = (RADAR_CX as i32 + dx) as usize;
                    let py = (RADAR_CY as i32 + dy) as usize;
                    let idx = (py * RADAR_PIXEL_SIZE + px) * 4;
                    if buf[idx + 2] > 200 {
                        hit_center = true;
                    }
                }
            }
            assert!(
                hit_center,
                "Adaptive orbit curve must pass dead-center through Methone at phase={phase_rad:.4} rad"
            );
        }
    }

    #[test]
    fn test_ship_osculating_orbit_suppressed_inside_event_horizon() {
        let sgra_mass = 4_300_000.0 * crate::gr::SOLAR_MASS_KG;
        let c = crate::relativity::REAL_C;
        let r_s = 2.0 * crate::raytrace::GRAVITATIONAL_CONSTANT * sgra_mass / (c * c);
        // Ship inside Event Horizon (r = 0.774 r_s): no bound Keplerian orbit may be plotted
        let orb_in = compute_ship_osculating_orbit(
            DVec3::new(0.774 * r_s, 0.0, 0.0),
            DVec3::new(-0.93 * c, 0.0, 0.35 * c),
            DVec3::ZERO,
            DVec3::ZERO,
            sgra_mass,
            r_s,
            c,
        );
        assert!(
            orb_in.is_none(),
            "Ship inside Event Horizon (r <= r_s) must NEVER produce an osculating orbit ellipse"
        );
    }

    #[test]
    fn test_black_hole_radar_draws_central_singularity_pinpoint() {
        let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        let halo_col = [235, 70, 185, 130];
        let core_col = [255, 235, 255, 255];
        draw_scaled_body_disc(&mut buf, RADAR_CX as f64, RADAR_CY as f64, 30.0, [4, 5, 10, 245], [255, 130, 35, 255]);
        draw_scaled_body_disc(&mut buf, RADAR_CX as f64, RADAR_CY as f64, 2.5, halo_col, halo_col);
        draw_scaled_body_disc(&mut buf, RADAR_CX as f64, RADAR_CY as f64, 1.15, core_col, core_col);
        let cx = RADAR_CX as usize;
        let cy = RADAR_CY as usize;
        let c_idx = (cy * RADAR_PIXEL_SIZE + cx) * 4;
        let off_idx = ((cy - 12) * RADAR_PIXEL_SIZE + cx) * 4;
        assert!(
            buf[c_idx] > 220 && buf[c_idx + 2] > 220,
            "Singularity center pixel must be bright white-magenta, got {:?}",
            &buf[c_idx..c_idx + 4]
        );
        assert!(
            buf[off_idx] < 20 && buf[off_idx + 1] < 20,
            "Surrounding Event Horizon interior must remain pitch-black, got {:?}",
            &buf[off_idx..off_idx + 4]
        );
    }

    #[test]
    fn test_black_hole_radar_ergosphere_visibility_gap_and_indigo_ring() {
        let c = crate::relativity::REAL_C;
        let r_s = 12.69e9; // Sagittarius A*

        // 1. Sgr A* (a* = 0.90) zoomed in (r_horizon = 50 px -> ergo gap ~4.3 px >= 2.5 px):
        //    Draws Electric Indigo Ergosphere outside Event Horizon!
        let eq_sgra = crate::relativity::kerr_ergosphere_radius_m(0.0, r_s, 0.90, c);
        let px_per_m_close = 50.0 / r_s;
        assert!(
            (eq_sgra - r_s) * px_per_m_close >= 2.5,
            "Zoomed-in Sgr A* must clear 2.5 px ergosphere gap"
        );
        let mut buf = vec![0u8; RADAR_PIXEL_SIZE * RADAR_PIXEL_SIZE * 4];
        draw_scaled_ellipsoid_disc(
            &mut buf,
            RADAR_CX as f64,
            RADAR_CY as f64,
            DVec3::new(eq_sgra, r_s, eq_sgra),
            bevy::math::DQuat::IDENTITY,
            px_per_m_close,
            [122, 133, 255, 38],
            [122, 133, 255, 220],
        );
        draw_scaled_body_disc(
            &mut buf,
            RADAR_CX as f64,
            RADAR_CY as f64,
            50.0,
            [4, 5, 10, 245],
            [255, 130, 35, 255],
        );
        // Sample pixel at the equatorial Ergosphere rim (~54 px right of center): strong blue/indigo channel
        let rim_x = (RADAR_CX as f64 + eq_sgra * px_per_m_close).round() as usize;
        let rim_y = RADAR_CY as usize;
        let rim_idx = (rim_y * RADAR_PIXEL_SIZE + rim_x) * 4;
        assert!(
            buf[rim_idx + 2] > 150 && buf[rim_idx + 2] > buf[rim_idx],
            "Ergosphere rim pixel must show Electric Indigo (B > R), got {:?}",
            &buf[rim_idx..rim_idx + 4]
        );

        // 2. Slow-spinning Gaia BH1 (a* = 0.15) at the same 50 px Event Horizon zoom:
        //    Ergosphere gap (~0.14 px) is < 2.5 px -> cleanly suppressed!
        let r_s_gaia = 28_410.0;
        let eq_gaia = crate::relativity::kerr_ergosphere_radius_m(0.0, r_s_gaia, 0.15, c);
        let px_per_m_gaia = 50.0 / r_s_gaia;
        assert!(
            (eq_gaia - r_s_gaia) * px_per_m_gaia < 2.5,
            "Slow-spinning Gaia BH1 must suppress overlapping Ergosphere on radar at normal zooms"
        );
    }
}
