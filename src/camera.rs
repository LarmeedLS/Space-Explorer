use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::ui::Interaction;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use crate::flight::Shuttle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraViewMode {
    Cockpit,
    Chase,
}

/// Baseline vertical field of view at 1.0x optical magnification (45 degrees).
pub const BASE_CAMERA_FOV_RAD: f32 = std::f32::consts::FRAC_PI_4;
/// Minimum optical camera zoom factor (normal 45-degree view).
pub const MIN_OPTICAL_ZOOM: f32 = 1.0;
/// Maximum optical telephoto magnification factor (~0.095-degree vertical FOV).
pub const MAX_OPTICAL_ZOOM: f32 = 500.0;

/// Converts an optical magnification factor (`1.0..=500.0`) into exact vertical perspective FOV
/// so apparent linear angular size on screen scales proportionally with `zoom`.
pub fn optical_zoom_to_fov(zoom: f32) -> f32 {
    let z = zoom.clamp(MIN_OPTICAL_ZOOM, MAX_OPTICAL_ZOOM);
    2.0 * ((BASE_CAMERA_FOV_RAD * 0.5).tan() / z).atan()
}

#[derive(Component)]
pub struct SpaceCamera {
    pub mode: CameraViewMode,
    pub chase_distance: f32,
    pub target_chase_distance: f32,
    pub chase_height: f32,
    pub cockpit_offset: Vec3,
    pub target_cockpit_z: f32,
    pub optical_zoom: f32,
    pub target_optical_zoom: f32,
    pub look_yaw: f32,
    pub target_look_yaw: f32,
    pub look_pitch: f32,
    pub target_look_pitch: f32,
    /// Smoothed 3D free-orbit look orientation relative to the shuttle (`Quat::IDENTITY` = centered).
    /// Replaces clamped Euler angles so both vertical and horizontal camera orbit are unrestricted 360°.
    pub look_quat: Quat,
    /// Target 3D free-orbit look orientation relative to the shuttle.
    pub target_look_quat: Quat,
    pub free_look_active: bool,
    pub rear_view_active: bool,
}

/// Wraps an angle in radians into `(-PI, PI]` so recentering after multi-turn 360° orbits
/// always takes the shortest arc back to `0`.
#[inline]
pub fn wrap_angle_pi(angle: f32) -> f32 {
    let w = (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    if w <= -std::f32::consts::PI {
        std::f32::consts::PI
    } else {
        w
    }
}

impl SpaceCamera {
    /// Returns true if the camera is currently rotated away from the default forward/centered view.
    #[inline]
    pub fn is_look_offset(&self) -> bool {
        self.look_quat.angle_between(Quat::IDENTITY) > 0.02
            || wrap_angle_pi(self.look_yaw).abs() > 0.02
            || wrap_angle_pi(self.look_pitch).abs() > 0.02
    }

    /// Resets target look orientation cleanly to centered forward (`Quat::IDENTITY`).
    #[inline]
    pub fn reset_look(&mut self) {
        self.target_look_quat = Quat::IDENTITY;
        self.target_look_yaw = 0.0;
        self.target_look_pitch = 0.0;
    }

    /// Sets both live and target look orientation from Euler `(yaw, pitch)` radians (helper for tests).
    #[allow(dead_code)]
    pub fn set_look_euler(&mut self, yaw: f32, pitch: f32) {
        let q = (Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch)).normalize();
        self.look_quat = q;
        self.target_look_quat = q;
        self.look_yaw = yaw;
        self.target_look_yaw = yaw;
        self.look_pitch = pitch;
        self.target_look_pitch = pitch;
    }

    /// Applies an incremental yaw (`+Y`) and pitch (`+X`) orbit delta with unrestricted 360°
    /// vertical & horizontal motion and ZERO parasitic camera roll (horizon always stays level
    /// with the ship's horizontal plane — drawing an up/left/down/right square never slants the view).
    /// When `is_landed` in Chase view, keeps pitch safely above the ground plane.
    pub fn apply_look_delta(&mut self, d_yaw: f32, d_pitch: f32, is_landed: bool) {
        if d_yaw.abs() < 1e-8 && d_pitch.abs() < 1e-8 {
            return;
        }
        if is_landed && self.mode == CameraViewMode::Chase {
            let dy = self.chase_height - 0.5;
            let dz = self.chase_distance;
            let pitch_down = dy.atan2(dz);
            let r_chase = (dy * dy + dz * dz).sqrt();
            let min_elevation = (-8.5f32 + self.chase_distance * 0.01).min(0.0);
            let safe_val = ((min_elevation - 0.5) / r_chase).clamp(-1.0, 1.0);
            let pitch_max = (pitch_down - safe_val.asin()).max(-1.30);
            self.target_look_yaw += d_yaw;
            self.target_look_pitch = (self.target_look_pitch + d_pitch).clamp(-1.48, pitch_max);
        } else {
            // In the inverted hemisphere (cos(pitch) < 0), flip yaw sign so moving mouse/numpad
            // left still pans left on screen while keeping roll strictly zero.
            let yaw_sign = if self.target_look_pitch.cos() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            self.target_look_yaw += d_yaw * yaw_sign;
            self.target_look_pitch += d_pitch;
        }
        self.target_look_quat = (Quat::from_rotation_y(self.target_look_yaw)
            * Quat::from_rotation_x(self.target_look_pitch))
        .normalize();
    }
}

/// Secondary 3D camera (order 1, Layer 1) synced identically to `SpaceCamera` that renders the player ship
/// with its own eclipse-occluded sunlight while sharing the main camera's HDR color and Z-depth buffers.
#[derive(Component)]
pub struct ShipOverlayCamera;

impl Default for SpaceCamera {
    fn default() -> Self {
        Self {
            mode: CameraViewMode::Chase,
            chase_distance: 145.0,
            target_chase_distance: 145.0,
            chase_height: 32.0,
            cockpit_offset: Vec3::new(0.0, 15.0, 21.0),
            target_cockpit_z: 20.0,
            optical_zoom: MIN_OPTICAL_ZOOM,
            target_optical_zoom: MIN_OPTICAL_ZOOM,
            look_yaw: 0.0,
            target_look_yaw: 0.0,
            look_pitch: 0.0,
            target_look_pitch: 0.0,
            look_quat: Quat::IDENTITY,
            target_look_quat: Quat::IDENTITY,
            free_look_active: false,
            rear_view_active: false,
        }
    }
}

pub fn camera_toggle_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut camera_query: Query<&mut SpaceCamera>,
) {
    if keyboard.just_pressed(KeyCode::KeyV) {
        for mut cam in camera_query.iter_mut() {
            cam.mode = match cam.mode {
                CameraViewMode::Cockpit => CameraViewMode::Chase,
                CameraViewMode::Chase => CameraViewMode::Cockpit,
            };
        }
    }
}

/// Runs in PostUpdate with Floating Origin.
/// Because the shuttle stays locked at (0, 0, 0), the camera is placed relative
/// to origin using the shuttle's current orientation and free-look orbit angles.
/// Implements constant-speed smooth zooming and analytical quaternion rotation
/// to guarantee zero gimbal singularity jitter.
pub fn camera_follow_system(
    time: Res<Time>,
    shuttle_query: Query<(&Transform, &Shuttle), (Without<SpaceCamera>, Without<ShipOverlayCamera>)>,
    mut camera_query: Query<
        (&mut SpaceCamera, &mut Transform, Option<&mut Projection>),
        Without<ShipOverlayCamera>,
    >,
    mut ship_overlay_query: Query<
        (&mut Transform, Option<&mut Projection>),
        (With<ShipOverlayCamera>, Without<SpaceCamera>),
    >,
) {
    let Ok((shuttle_tf, shuttle)) = shuttle_query.get_single() else {
        return;
    };
    let dt = time.delta_secs();
    let mut synced_cam_tf: Option<Transform> = None;
    let mut synced_fov: Option<f32> = None;

    for (mut cam, mut cam_tf, cam_proj_opt) in camera_query.iter_mut() {
        // 1. Constant-speed smooth camera distance travel
        let chase_zoom_speed = 35.0f32; // m/s
        let dist_diff = cam.target_chase_distance - cam.chase_distance;
        let dist_step = chase_zoom_speed * dt;
        if dist_diff.abs() <= dist_step {
            cam.chase_distance = cam.target_chase_distance;
        } else {
            cam.chase_distance += dist_diff.signum() * dist_step;
        }
        cam.chase_height = (cam.chase_distance * 0.22).clamp(12.0, 75.0);

        let cockpit_zoom_speed = 4.0f32; // m/s
        let z_diff = cam.target_cockpit_z - cam.cockpit_offset.z;
        let z_step = cockpit_zoom_speed * dt;
        if z_diff.abs() <= z_step {
            cam.cockpit_offset.z = cam.target_cockpit_z;
        } else {
            cam.cockpit_offset.z += z_diff.signum() * z_step;
        }

        // 1b. Smooth log-space optical telephoto zoom (syncs PerspectiveProjection::fov)
        cam.target_optical_zoom = cam
            .target_optical_zoom
            .clamp(MIN_OPTICAL_ZOOM, MAX_OPTICAL_ZOOM);
        let cur_ln = cam
            .optical_zoom
            .clamp(MIN_OPTICAL_ZOOM, MAX_OPTICAL_ZOOM)
            .ln();
        let tgt_ln = cam.target_optical_zoom.ln();
        let zoom_blend = (1.0 - (-14.0 * dt).exp()).clamp(0.0, 1.0);
        let next_ln = cur_ln + (tgt_ln - cur_ln) * zoom_blend;
        cam.optical_zoom = if (tgt_ln - next_ln).abs() < 1e-4 {
            cam.target_optical_zoom
        } else {
            next_ln.exp().clamp(MIN_OPTICAL_ZOOM, MAX_OPTICAL_ZOOM)
        };
        let target_fov = optical_zoom_to_fov(cam.optical_zoom);
        if let Some(mut proj) = cam_proj_opt {
            if let Projection::Perspective(ref mut persp) = *proj {
                if (persp.fov - target_fov).abs() > 1e-6 {
                    persp.fov = target_fov;
                }
            }
        }
        synced_fov = Some(target_fov);

        // 2. Subpixel zero-roll camera look smoothing (unrestricted 360° vertical + horizontal orbit)
        cam.target_look_quat = (Quat::from_rotation_y(cam.target_look_yaw)
            * Quat::from_rotation_x(cam.target_look_pitch))
        .normalize();
        let rot_blend = (1.0 - (-45.0 * dt).exp()).clamp(0.0, 1.0);
        cam.look_yaw += (cam.target_look_yaw - cam.look_yaw) * rot_blend;
        cam.look_pitch += (cam.target_look_pitch - cam.look_pitch) * rot_blend;
        cam.look_quat = (Quat::from_rotation_y(cam.look_yaw)
            * Quat::from_rotation_x(cam.look_pitch))
        .normalize();

        let head_rot = if cam.rear_view_active {
            (cam.look_quat * Quat::from_rotation_y(std::f32::consts::PI)).normalize()
        } else {
            cam.look_quat
        };

        match cam.mode {
            CameraViewMode::Cockpit => {
                // Cockpit view: placed at eye position on the shuttle, rotated by head look
                cam_tf.translation = shuttle_tf.rotation * cam.cockpit_offset;
                cam_tf.rotation = (shuttle_tf.rotation * head_rot).normalize();
            }
            CameraViewMode::Chase => {
                // Chase view: positioned behind and above the shuttle, orbiting with 3D quaternion look.
                // Analytically computed without look_at matrix inversion to guarantee zero singularity jitter
                // across full 360° vertical and horizontal orbits.
                let pivot = Vec3::new(0.0, 0.5, 0.0);
                let dy = cam.chase_height - 0.5;
                let dz = cam.chase_distance;
                let pitch_down = dy.atan2(dz);
                let base_cam_rot = Quat::from_rotation_x(-pitch_down);

                let orbit_offset = head_rot * Vec3::new(0.0, dy, dz);
                let cam_pos = pivot + orbit_offset;

                let mut cam_world = shuttle_tf.rotation * cam_pos;
                // When landed on a celestial body, clamp camera elevation along the surface normal
                // so it never drops below ground level, accounting for flat UV-sphere polygon slope
                // at chase orbit distance plus camera near-clip plane.
                if shuttle.landed_body.is_some() {
                    let surface_up = (shuttle_tf.rotation * Vec3::Y).normalize();
                    let min_elevation = (-8.5f32 + cam.chase_distance * 0.01).min(0.0);
                    let current_elevation = cam_world.dot(surface_up);
                    if current_elevation < min_elevation {
                        cam_world += surface_up * (min_elevation - current_elevation);
                    }
                }

                cam_tf.translation = cam_world;
                cam_tf.rotation = (shuttle_tf.rotation * head_rot * base_cam_rot).normalize();
            }
        }
        synced_cam_tf = Some(*cam_tf);
    }

    if let Some(tf) = synced_cam_tf {
        for (mut overlay_tf, overlay_proj_opt) in ship_overlay_query.iter_mut() {
            *overlay_tf = tf;
            if let (Some(fov), Some(mut proj)) = (synced_fov, overlay_proj_opt) {
                if let Projection::Perspective(ref mut persp) = *proj {
                    if (persp.fov - fov).abs() > 1e-6 {
                        persp.fov = fov;
                    }
                }
            }
        }
    }
}

pub fn cursor_grab_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    overlay: Option<Res<crate::ui::SettingsOverlayState>>,
    update_prompt: Option<Res<crate::updater::UpdateCheckState>>,
    radar: Option<Res<crate::radar::OrbitalRadarState>>,
    radar_image_query: Query<&bevy::ui::RelativeCursorPosition, With<crate::radar::OrbitalRadarImageNode>>,
    ui_interactions: Query<&Interaction>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    let Ok(mut window) = windows.get_single_mut() else {
        return;
    };

    let overlay_visible = overlay.as_ref().map_or(false, |o| o.visible)
        || update_prompt.as_ref().map_or(false, |u| u.prompt_visible);
    let radar_hovered = radar.as_ref().map_or(false, |r| r.visible && r.is_hovered)
        || radar_image_query.get_single().map_or(false, |rc| rc.mouse_over());
    let ui_hovered = ui_interactions.iter().any(|i| *i != Interaction::None);

    // Toggle cursor grab on Tab (only when menu is not open)
    if keyboard.just_pressed(KeyCode::Tab) && !overlay_visible {
        if window.cursor_options.grab_mode == CursorGrabMode::Locked {
            window.cursor_options.grab_mode = CursorGrabMode::None;
            window.cursor_options.visible = true;
        } else {
            window.cursor_options.grab_mode = CursorGrabMode::Locked;
            window.cursor_options.visible = false;
        }
    }

    // Click inside window to grab cursor if unlocked (only when menu is not open and NOT clicking the radar or UI elements)
    if mouse_buttons.just_pressed(MouseButton::Left)
        && window.cursor_options.grab_mode == CursorGrabMode::None
        && !overlay_visible
        && !radar_hovered
        && !ui_hovered
    {
        window.cursor_options.grab_mode = CursorGrabMode::Locked;
        window.cursor_options.visible = false;
    }
}

pub fn app_exit_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    overlay: Option<Res<crate::ui::SettingsOverlayState>>,
    update_prompt: Option<Res<crate::updater::UpdateCheckState>>,
    mut app_exit: EventWriter<AppExit>,
) {
    // Exit application immediately on Escape, unless dismissing a modal overlay
    if keyboard.just_pressed(KeyCode::Escape) {
        if let Some(u) = update_prompt {
            if u.prompt_visible || u.just_dismissed {
                return;
            }
        }
        if let Some(o) = overlay {
            if o.visible || o.just_closed {
                return;
            }
        }
        app_exit.send(AppExit::Success);
    }
}

/// Adjusts Camera Bloom parameters according to the active Canopy Visor mode:
/// In SolarFilter mode, cuts bloom to eliminate blown-out glare so sunspots & photospheric granules are crisp.
pub fn canopy_visor_camera_system(
    visor: Res<crate::celestial::CanopyVisorState>,
    mut bloom_query: Query<
        &mut bevy::core_pipeline::bloom::Bloom,
        Or<(With<SpaceCamera>, With<ShipOverlayCamera>)>,
    >,
) {
    if !visor.is_changed() {
        return;
    }
    for mut bloom in bloom_query.iter_mut() {
        match visor.mode {
            crate::celestial::CanopyVisorMode::Clear => {
                bloom.intensity = 0.22;
                bloom.prefilter.threshold = 1.8;
                bloom.prefilter.threshold_softness = 0.35;
            }
            crate::celestial::CanopyVisorMode::Polarized => {
                bloom.intensity = 0.09;
                bloom.prefilter.threshold = 2.0;
                bloom.prefilter.threshold_softness = 0.25;
            }
            crate::celestial::CanopyVisorMode::SolarFilter => {
                bloom.intensity = 0.012;
                bloom.prefilter.threshold = 3.2;
                bloom.prefilter.threshold_softness = 0.15;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_camera_constant_zoom_travel() {
        let mut cam = SpaceCamera::default();
        cam.chase_distance = 14.0;
        cam.target_chase_distance = 20.0; // 6m zoom out requested

        let zoom_speed = 18.0f32;
        let dt = 0.1f32; // 100ms
        let step = zoom_speed * dt; // 1.8m per frame

        // Step 1: 14.0 -> 15.8
        let diff = cam.target_chase_distance - cam.chase_distance;
        if diff.abs() <= step {
            cam.chase_distance = cam.target_chase_distance;
        } else {
            cam.chase_distance += diff.signum() * step;
        }
        assert!((cam.chase_distance - 15.8).abs() < 1e-5);

        // Step 2: 15.8 -> 17.6
        let diff = cam.target_chase_distance - cam.chase_distance;
        if diff.abs() <= step {
            cam.chase_distance = cam.target_chase_distance;
        } else {
            cam.chase_distance += diff.signum() * step;
        }
        assert!((cam.chase_distance - 17.6).abs() < 1e-5);

        // Step 3: 17.6 -> 19.4
        let diff = cam.target_chase_distance - cam.chase_distance;
        if diff.abs() <= step {
            cam.chase_distance = cam.target_chase_distance;
        } else {
            cam.chase_distance += diff.signum() * step;
        }
        assert!((cam.chase_distance - 19.4).abs() < 1e-5);

        // Step 4: 19.4 -> 20.0 (clean clamp to target without overshoot)
        let diff = cam.target_chase_distance - cam.chase_distance;
        if diff.abs() <= step {
            cam.chase_distance = cam.target_chase_distance;
        } else {
            cam.chase_distance += diff.signum() * step;
        }
        assert_eq!(cam.chase_distance, 20.0);
    }

    #[test]
    fn test_analytical_chase_camera_stability() {
        let shuttle_rot = Quat::IDENTITY;
        for pitch_deg in [-70.0, -45.0, 0.0, 45.0, 70.0] {
            for yaw_deg in [-180.0, -90.0, 0.0, 90.0, 180.0] {
                let look_yaw = (yaw_deg as f32).to_radians();
                let look_pitch = (pitch_deg as f32).to_radians();
                let head_rot = Quat::from_euler(EulerRot::YXZ, look_yaw, look_pitch, 0.0);

                let dy = 3.5f32 - 0.5f32;
                let dz = 14.0f32;
                let pitch_down = dy.atan2(dz);
                let base_cam_rot = Quat::from_rotation_x(-pitch_down);

                let rot = (shuttle_rot * head_rot * base_cam_rot).normalize();
                assert!(!rot.is_nan(), "Rotation must not be NaN at pitch {pitch_deg}, yaw {yaw_deg}");
                assert!((rot.length() - 1.0).abs() < 1e-4, "Rotation must be normalized");
            }
        }
    }

    #[test]
    fn test_cursor_grab_inhibited_by_ui_interaction() {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        let mut mouse_buttons = ButtonInput::<MouseButton>::default();
        mouse_buttons.press(MouseButton::Left);
        app.insert_resource(mouse_buttons);

        // Window initially unlocked
        let mut window = Window::default();
        window.cursor_options.grab_mode = CursorGrabMode::None;
        window.cursor_options.visible = true;
        let window_ent = app.world_mut().spawn((window, PrimaryWindow)).id();

        // Spawn a UI button currently Hovered
        let button_ent = app.world_mut().spawn(Interaction::Hovered).id();

        app.add_systems(Update, cursor_grab_system);
        app.update();

        // Since UI button was hovered, Left click must NOT lock the cursor
        let win = app.world().get::<Window>(window_ent).unwrap();
        assert_eq!(win.cursor_options.grab_mode, CursorGrabMode::None);
        assert!(win.cursor_options.visible);

        // Now set button to None (user clicked empty space)
        *app.world_mut().get_mut::<Interaction>(button_ent).unwrap() = Interaction::None;
        app.update();

        // Now left click MUST lock the cursor
        let win = app.world().get::<Window>(window_ent).unwrap();
        assert_eq!(win.cursor_options.grab_mode, CursorGrabMode::Locked);
        assert!(!win.cursor_options.visible);
    }

    #[test]
    fn test_perspective_projection_astronomical_far() {
        use bevy::render::camera::CameraProjection;
        let mut proj = PerspectiveProjection {
            near: 0.1,
            far: 1.0e16,
            fov: std::f32::consts::PI / 4.0,
            ..default()
        };
        proj.update(1920.0, 1080.0);
        let mat = proj.get_clip_from_view();
        assert!(!mat.is_nan());

        // In Bevy's Reversed-Z Vulkan projection:
        // View space is right-handed (looking down -Z):
        // At near plane (-0.1), z_ndc = 1.0
        // As distance increases towards -infinity, z_ndc decreases towards 0.0
        let p_near = mat.project_point3(Vec3::new(0.0, 0.0, -0.1));
        let p_earth = mat.project_point3(Vec3::new(0.0, 0.0, -6_371_000.0));
        let p_sun = mat.project_point3(Vec3::new(0.0, 0.0, -149_597_870_700.0));
        let p_pluto = mat.project_point3(Vec3::new(0.0, 0.0, -5_906_380_000_000.0));
        let p_far = mat.project_point3(Vec3::new(0.0, 0.0, -1.0e16));

        assert!((p_near.z - 1.0).abs() < 1e-4, "Near plane must project to ~1.0 in Reversed-Z: got {}", p_near.z);
        assert!(p_near.z > p_earth.z, "Near must be closer (higher Z) than Earth");
        assert!(p_earth.z > p_sun.z, "Earth must be closer than Sun");
        assert!(p_sun.z > p_pluto.z, "Sun must be closer than Pluto");
        assert!(p_pluto.z > p_far.z, "Pluto must be closer than Far plane");
        assert!(p_far.z >= 0.0, "Far plane must stay inside the Reversed-Z frustum [0.0, 1.0]");
    }

    #[test]
    fn test_chase_camera_landed_ground_clamp() {
        let mut app = App::new();
        app.init_resource::<Time>();

        // Spawn landed shuttle (landed_body is Some)
        let mut landed_shuttle = Shuttle::default();
        let dummy_body = app.world_mut().spawn_empty().id();
        landed_shuttle.landed_body = Some(dummy_body);

        app.world_mut().spawn((
            landed_shuttle,
            Transform::IDENTITY,
        ));

        // Spawn chase camera pitched way up to +73 deg (1.27 rad) which would penetrate ground without clamp
        let mut cam = SpaceCamera::default();
        cam.mode = CameraViewMode::Chase;
        cam.chase_distance = 350.0;
        cam.target_chase_distance = 350.0;
        cam.chase_height = 75.0;
        cam.set_look_euler(0.0, 1.274); // ~73 deg

        let cam_ent = app.world_mut().spawn((
            cam,
            Transform::IDENTITY,
        )).id();

        app.add_systems(Update, camera_follow_system);
        app.update();

        let cam_tf = app.world().get::<Transform>(cam_ent).unwrap();
        // Camera Y must stay well above ground plane at -13.95m (for chase_distance=350m, min_elevation = -5.0m)
        assert!(
            cam_tf.translation.y >= -5.01,
            "Landed chase camera must stay safely above ground, got Y = {}",
            cam_tf.translation.y
        );
    }

    #[test]
    fn test_optical_zoom_fov_math_and_projection_sync() {
        // Exact telephoto tangent scaling: tan(fov(z)/2) == tan(BASE_FOV/2) / z
        let base_tan = (BASE_CAMERA_FOV_RAD * 0.5).tan();
        assert!((optical_zoom_to_fov(1.0) - BASE_CAMERA_FOV_RAD).abs() < 1e-6);
        for &z in &[2.0_f32, 10.0, 50.0, 200.0, 500.0] {
            let fov = optical_zoom_to_fov(z);
            let ratio = base_tan / (fov * 0.5).tan();
            assert!(
                (ratio - z).abs() < 1e-2,
                "Optical zoom {z}x must scale linear angular magnification by {z}x, got {ratio:.5}x"
            );
        }

        // Verify camera_follow_system smoothly updates optical_zoom and syncs FOV to both cameras
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.world_mut()
            .spawn((Shuttle::default(), Transform::IDENTITY));
        let mut cam = SpaceCamera::default();
        cam.target_optical_zoom = 10.0;
        let base_proj = Projection::Perspective(PerspectiveProjection {
            fov: BASE_CAMERA_FOV_RAD,
            ..default()
        });
        let main_cam = app
            .world_mut()
            .spawn((cam, Transform::IDENTITY, base_proj.clone()))
            .id();
        let overlay_cam = app
            .world_mut()
            .spawn((ShipOverlayCamera, Transform::IDENTITY, base_proj))
            .id();

        app.add_systems(Update, camera_follow_system);
        for _ in 0..80 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_millis(16));
            app.update();
        }

        let cam_after = app.world().get::<SpaceCamera>(main_cam).unwrap();
        assert!(
            (cam_after.optical_zoom - 10.0).abs() < 0.05,
            "optical_zoom should converge smoothly to 10.0x, got {:.3}x",
            cam_after.optical_zoom
        );
        let expected_fov = optical_zoom_to_fov(cam_after.optical_zoom);
        let main_fov = match app.world().get::<Projection>(main_cam).unwrap() {
            Projection::Perspective(p) => p.fov,
            _ => panic!("Expected PerspectiveProjection on SpaceCamera"),
        };
        let overlay_fov = match app.world().get::<Projection>(overlay_cam).unwrap() {
            Projection::Perspective(p) => p.fov,
            _ => panic!("Expected PerspectiveProjection on ShipOverlayCamera"),
        };
        assert!((main_fov - expected_fov).abs() < 1e-5);
        assert!(
            (overlay_fov - main_fov).abs() < 1e-6,
            "ShipOverlayCamera FOV must stay identically synced to SpaceCamera FOV"
        );
    }

    #[test]
    fn test_unrestricted_360_vertical_pitch_orbit_and_zero_roll() {
        let mut cam = SpaceCamera::default();
        cam.mode = CameraViewMode::Chase;

        // 1. Continuous 360° upward pitch in 72 steps of 5° each (passes smoothly over poles and returns to identity)
        let step_rad = 5.0_f32.to_radians();
        let mut saw_overhead = false;
        let mut saw_inverted = false;
        for step in 1..=72 {
            cam.apply_look_delta(0.0, step_rad, false);
            assert!(cam.target_look_quat.is_finite());
            let fwd = cam.target_look_quat * Vec3::NEG_Z;
            let right = cam.target_look_quat * Vec3::X;
            // Camera right axis must ALWAYS stay strictly horizontal (zero parasitic roll!)
            assert!(
                right.y.abs() < 1e-5,
                "Camera right axis must stay level (roll=0) at step {step}, got {:?}",
                right
            );
            if step == 18 {
                assert!(fwd.y > 0.99, "At +90° pitch, camera forward must point +Y, got {:?}", fwd);
                saw_overhead = true;
            } else if step == 36 {
                assert!(fwd.z > 0.99, "At +180° pitch, camera forward must point +Z, got {:?}", fwd);
                assert!(cam.target_look_quat.angle_between(Quat::IDENTITY) > 3.0);
                saw_inverted = true;
            }
        }
        assert!(saw_overhead && saw_inverted);
        assert!(
            cam.target_look_quat.angle_between(Quat::IDENTITY) < 1e-3,
            "Full 360° vertical pitch must return cleanly to default orientation, got angle {:.4} rad",
            cam.target_look_quat.angle_between(Quat::IDENTITY)
        );

        // 2. Drawing a square (up -> left -> down -> right) must NEVER induce camera roll/slant!
        cam.reset_look();
        let a = 45.0_f32.to_radians();
        cam.apply_look_delta(0.0, a, false);   // up
        cam.apply_look_delta(a, 0.0, false);   // left
        let right_mid = cam.target_look_quat * Vec3::X;
        assert!(
            right_mid.y.abs() < 1e-5,
            "Diagonal look (up + left) must stay strictly level with ship horizontal, got right={:?}",
            right_mid
        );
        cam.apply_look_delta(0.0, -a, false);  // down
        cam.apply_look_delta(-a, 0.0, false);  // right
        assert!(
            cam.target_look_quat.angle_between(Quat::IDENTITY) < 1e-5,
            "Up/left/down/right square must return to exact zero-roll identity, got angle {:.5} rad",
            cam.target_look_quat.angle_between(Quat::IDENTITY)
        );

        // 3. While inverted (180° pitch), panning left (+d_yaw) must pan screen-left (camera -X), not inverted!
        cam.reset_look();
        cam.apply_look_delta(0.0, std::f32::consts::PI, false);
        let fwd_inv = cam.target_look_quat * Vec3::NEG_Z;
        let screen_left_inv = -(cam.target_look_quat * Vec3::X);
        cam.apply_look_delta(0.25, 0.0, false);
        let fwd_after_left = cam.target_look_quat * Vec3::NEG_Z;
        assert!(
            fwd_after_left.dot(screen_left_inv) > 0.20 && fwd_after_left.dot(fwd_inv) > 0.90,
            "Panning left while upside-down must still pan toward screen-left, got {:?}",
            fwd_after_left
        );

        // 4. When landed in Chase mode, downward/groundward pitch stops above ground while yaw stays free
        cam.reset_look();
        for _ in 0..40 {
            cam.apply_look_delta(0.0, 0.05, true);
        }
        let dy = cam.chase_height - 0.5;
        let dz = cam.chase_distance;
        let min_elev = (-8.5f32 + cam.chase_distance * 0.01).min(0.0);
        let pos_y = 0.5 + (cam.target_look_quat * Vec3::new(0.0, dy, dz)).y;
        assert!(
            pos_y >= min_elev - 0.5,
            "Landed Chase camera pitch must stop cleanly above ground floor ({:.2} m), got {:.2} m",
            min_elev,
            pos_y
        );
    }
}
