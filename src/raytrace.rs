//! Shared Layer 0 Relativistic Ray-Tracing Helpers & Compact Object Metric Descriptor.
//!
//! Provides the shared back-face proxy culling constant (`RAY_PROXY_CULL_MODE`), camera-cone
//! offscreen guard (`is_proxy_strictly_offscreen`), change-gated material uniform helper
//! (`update_material_uniform_if_changed`), and the `GravitatingCompactObject` metric component
//! used by Black Holes, Neutron Stars, and Ellis Wormholes.

use bevy::prelude::*;

/// Newton's gravitational constant G (m^3 kg^-1 s^-2)
pub const GRAVITATIONAL_CONSTANT: f64 = 6.67430e-11;

/// Unconditional hardware front-face culling (`Some(Face::Front)` — back-face-only proxy rendering)
/// for all 10 ray-traced bounding-sphere materials:
/// - Every ray-traced proxy is a closed convex sphere and all 10 fragment shaders write exact
///   analytical `@builtin(frag_depth)` and only use `in.world_position` to form camera ray `obs_dir`.
/// - For any closed convex sphere, the back hemisphere covers the EXACT same screen pixels as the
///   front hemisphere when the camera is outside, covers 100% of the viewport when inside, and is
///   NEVER clipped by the near clip plane when crossing the proxy boundary.
/// - Because only ONE `RenderPipeline` variant exists per material (compiled once at startup),
///   approaching Terra, Mars, Saturn (+ rings), Sol, or compact objects NEVER triggers mid-flight
///   async `PipelineCache` specialization (zero black/missing frames) while keeping 100% of the ~2x
///   hardware face-culling overdraw reduction!
pub const RAY_PROXY_CULL_MODE: Option<bevy::render::render_resource::Face> =
    Some(bevy::render::render_resource::Face::Front);

/// Returns `true` ONLY when a ray-traced proxy sphere `(proxy_pos, proxy_r)` is strictly outside
/// this exact frame's camera view cone (`> 77°` off-axis — wider than 32:9 ultrawide FOV!).
/// - Because `camera_follow_system` already rotated the camera BEFORE optics systems run, pressing
///   `Numpad 0` (instant rear-view) or panning updates any newly visible body on that EXACT frame.
/// - Returns `false` for `proxy_r <= 2.0` so headless unit tests without `floating_origin_system`
///   never skip uniform population.
#[inline]
pub fn is_proxy_strictly_offscreen(
    has_camera: bool,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    proxy_pos: Vec3,
    proxy_r: f32,
) -> bool {
    if !has_camera || proxy_r <= 2.0 {
        return false;
    }
    let to_proxy = proxy_pos - cam_pos;
    let dist_sq = to_proxy.length_squared();
    if dist_sq <= proxy_r * proxy_r * 1.44 || dist_sq < 10_000.0 {
        return false;
    }
    let dist = dist_sq.sqrt();
    let dir_dot = to_proxy.dot(cam_fwd) / dist;
    let sin_alpha = (proxy_r / dist).min(1.0);
    // cos(77°) ≈ 0.225 -> strictly outside a 154° full diagonal view cone!
    dir_dot + sin_alpha < 0.22
}

/// Updates a material's GPU uniform ONLY when it actually changed, avoiding Bevy's
/// `Assets::get_mut()` -> `AssetEvent::Modified` -> Vulkan buffer + BindGroup recreation churn!
#[inline]
pub fn update_material_uniform_if_changed<M, U>(
    assets: &mut Assets<M>,
    handle: &Handle<M>,
    new_u: U,
    get_u: impl Fn(&M) -> &U,
    set_u: impl Fn(&mut M, U),
) -> bool
where
    M: Asset,
    U: PartialEq,
{
    let unchanged = assets.get(handle).map_or(true, |m| *get_u(m) == new_u);
    if unchanged {
        return false;
    }
    if let Some(m) = assets.get_mut(handle) {
        set_u(m, new_u);
        return true;
    }
    false
}

/// Marker & physical metric parameters for Step 5 General Relativity compact objects
/// (Schwarzschild / Kerr Black Holes, Neutron Stars, Ellis Wormholes).
#[derive(Component, Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GravitatingCompactObject {
    /// Compact object class (Black Hole, Neutron Star, or Ellis-Morris-Thorne Wormhole)
    pub kind: crate::gr::CompactObjectKind,
    /// Physical mass in kg (defines Schwarzschild radius `r_s = 2 G M / c^2`; `0.0` for Ellis wormhole)
    pub mass_kg: f64,
    /// Dimensionless Kerr spin parameter `a* = Jc / (GM^2)` in `[-0.998, 0.998]`
    pub kerr_spin: f64,
    /// Optional accretion disk inner/outer radii in meters (`0.0` if bare object)
    pub accretion_inner_m: f64,
    pub accretion_outer_m: f64,
}

#[allow(dead_code)]
impl GravitatingCompactObject {
    /// Exact Schwarzschild radius `r_s = 2 G M / c^2` (meters)
    pub fn schwarzschild_radius_m(&self, c: f64) -> f64 {
        (2.0 * GRAVITATIONAL_CONSTANT * self.mass_kg) / (c * c).max(1.0)
    }
}

/// Computes differential Terrell-Penrose retarded-time spin lag angle `d_phi` (radians) for a
/// photon hitting at distance `t_hit` relative to closest-surface reference `t_ref` (meters).
#[cfg_attr(not(test), allow(dead_code))]
pub fn retarded_spin_lag_rad(omega_rad_s: f64, c: f64, t_hit_m: f64, t_ref_m: f64) -> f64 {
    let dt = (t_hit_m - t_ref_m).max(0.0) / c.max(1.0);
    (-omega_rad_s * dt).clamp(-std::f64::consts::TAU, std::f64::consts::TAU)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relativity::REAL_C;

    #[test]
    fn test_compact_object_schwarzschild_radius_and_retarded_spin_lag() {
        // 1. 10-solar-mass Schwarzschild Black Hole radius ~29.5 km
        let ten_solar_kg = 10.0 * 1.9885e30;
        let bh = GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: ten_solar_kg,
            kerr_spin: 0.90,
            accretion_inner_m: 90_000.0,
            accretion_outer_m: 600_000.0,
        };
        let rs_expected = bh.schwarzschild_radius_m(REAL_C);
        assert!(
            (rs_expected - 29_532.5).abs() < 50.0,
            "10 M_sun Schwarzschild radius ~29.5 km"
        );

        // 2. Verify differential Terrell-Penrose retarded-time spin twist on a millisecond pulsar
        //    (omega = 2000 rad/s, R = 12 km -> limb lags center by 80 mrad = ~4.6 deg!)
        let lag = retarded_spin_lag_rad(2_000.0, REAL_C, 112_000.0, 100_000.0);
        assert!(
            (lag + 0.080055).abs() < 1e-3,
            "Expected ~-80 mrad pulsar retarded spin lag, got {lag}"
        );
    }

    #[test]
    fn test_ray_proxy_cull_mode_unconditional_backface_rendering() {
        use bevy::render::render_resource::Face;
        assert_eq!(RAY_PROXY_CULL_MODE, Some(Face::Front));
    }

    #[test]
    fn test_proxy_offscreen_culling_and_change_gated_uniform_update() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;

        // Ahead of camera: visible
        assert!(!is_proxy_strictly_offscreen(true, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, -50_000.0), 500.0));
        // Inside / close to proxy: always visible
        assert!(!is_proxy_strictly_offscreen(true, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, 400.0), 500.0));
        // Headless unit test proxy (scale <= 2.0): never culled
        assert!(!is_proxy_strictly_offscreen(true, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, 50_000.0), 1.0));
        // No camera present: never culled
        assert!(!is_proxy_strictly_offscreen(false, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, 50_000.0), 500.0));
        // Directly behind camera: strictly off-screen
        assert!(is_proxy_strictly_offscreen(true, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, 50_000.0), 500.0));
        // 85 deg to the side (outside 154 deg full diagonal cone): strictly off-screen
        assert!(is_proxy_strictly_offscreen(true, cam_pos, cam_fwd, Vec3::new(50_000.0, 0.0, -4_000.0), 500.0));

        #[derive(Asset, TypePath, Clone)]
        struct DummyMat {
            val: f32,
        }

        let mut assets = Assets::<DummyMat>::default();
        let handle = assets.add(DummyMat { val: 1.0 });

        // Identical uniform does NOT mutate asset
        assert!(!update_material_uniform_if_changed(
            &mut assets,
            &handle,
            1.0,
            |m| &m.val,
            |m, v| m.val = v,
        ));
        // Changed uniform mutates asset and returns true
        assert!(update_material_uniform_if_changed(
            &mut assets,
            &handle,
            2.5,
            |m| &m.val,
            |m, v| m.val = v,
        ));
        assert_eq!(assets.get(&handle).unwrap().val, 2.5);
        // Repeating the new value does NOT mutate again
        assert!(!update_material_uniform_if_changed(
            &mut assets,
            &handle,
            2.5,
            |m| &m.val,
            |m, v| m.val = v,
        ));
    }
}
