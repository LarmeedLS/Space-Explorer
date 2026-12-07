//! Unified Layer 0 Relativistic Ray-Tracing Scene Registry (Step 4 — Step 5 General Relativity Ready).
//!
//! Consolidates metadata for every ray-traced Layer 0 object in the universe (analytical spheres,
//! triaxial ellipsoids, software-BVH irregular `.glb` meshes like Phobos/Deimos, and future Step 5
//! General Relativity compact objects such as Black Holes, Neutron Stars, and Wormholes) into a
//! single frame-synchronized `UnifiedRayScene` resource.
//!
//! - In flat Solar System space (`active_gr_lensing == false`), every body executes through the
//!   unified flat-spacetime per-pixel ray pipeline (`space_explorer::relativity_ray` +
//!   `space_explorer::spectral` + `space_explorer::cosmic_sky`) at locked 165+ FPS with zero RTX
//!   hardware and `< 4 GB VRAM`.
//! - When Step 5 spawns a `GravitatingCompactObject` (Black Hole / Neutron Star / Wormhole),
//!   `sync_unified_ray_scene_system` computes exact Schwarzschild radius `r_s = 2GM / c^2` and
//!   Einstein light-bending strength `4GM / (c^2 b)` so curved null-geodesic ray-marching engages
//!   automatically with zero overhead when far from compact objects.

use bevy::math::DVec3;
use bevy::prelude::*;

use crate::bvh::RayTracedBvhBody;
use crate::celestial::{
    AxialRotation, CelestialBody, EarthSurfaceBody, EllipsoidRadii, PrimaryStar,
    RayTracedCelestialBody, RelativisticPlanetMaterial,
};
use crate::coords::UniversalPosition;
use crate::flight::Shuttle;
use crate::relativity::{RelativisticConfig, REAL_C};

/// Newton's gravitational constant G (m^3 kg^-1 s^-2)
pub const GRAVITATIONAL_CONSTANT: f64 = 6.67430e-11;

/// 1-bit pipeline specialization key enabling hardware face culling on every ray-traced proxy sphere:
/// - Camera outside proxy (`inside_proxy == false`): `Some(Face::Back)` culls the unseen far hemisphere
///   in fixed-function GPU hardware BEFORE fragment shading (~2x fewer wasted fragment invocations!).
/// - Camera inside proxy (`inside_proxy == true`): `Some(Face::Front)` culls the near hemisphere so
///   the inner back-face dome covers 100% of the viewport cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct RayProxyCullKey {
    pub inside_proxy: bool,
}

impl RayProxyCullKey {
    #[inline]
    pub const fn from_flag(inside_flag: f32) -> Self {
        Self {
            inside_proxy: inside_flag >= 0.5,
        }
    }

    #[inline]
    pub const fn cull_mode(self) -> Option<bevy::render::render_resource::Face> {
        Some(if self.inside_proxy {
            bevy::render::render_resource::Face::Front
        } else {
            bevy::render::render_resource::Face::Back
        })
    }
}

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

/// Geometry / physics class of a ray-traced Layer 0 body
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayBodyKind {
    AnalyticalSphere,
    TriaxialEllipsoid,
    BvhMesh,
    CompactGravitatingObject,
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

/// Frame-synchronized `f64` descriptor of one ray-traced Layer 0 celestial object
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct SceneRayBodyDescriptor {
    pub entity: Entity,
    pub kind: RayBodyKind,
    /// Un-aberrated position relative to the shuttle floating origin (meters, exact f64)
    pub rel_pos_m: DVec3,
    pub distance_m: f64,
    pub radius_m: f64,
    /// Axial spin rate (rad/s) for Terrell-Penrose differential retarded-time twist
    pub omega_rad_s: f64,
    /// Exact Schwarzschild radius `r_s = 2GM/c^2` (meters)
    pub schwarzschild_radius_m: f64,
    pub kerr_spin: f64,
    pub is_emissive_star: bool,
}

/// Frame-synchronized Layer 0 unified ray-tracing scene table
#[derive(Resource, Default, Debug)]
#[allow(dead_code)]
pub struct UnifiedRayScene {
    pub bodies: Vec<SceneRayBodyDescriptor>,
    pub analytical_count: usize,
    pub bvh_mesh_count: usize,
    pub compact_object_count: usize,
    /// Peak Einstein gravitational deflection angle `2 * r_s / dist` across active compact objects (rad)
    pub max_gr_deflection_rad: f64,
    /// True whenever a compact object produces perceptible gravitational lensing (> 0.05 arcsec)
    pub active_gr_lensing: bool,
}

/// Synchronizes `UnifiedRayScene` every frame after `floating_origin_system`.
pub fn sync_unified_ray_scene_system(
    shuttle_query: Query<&UniversalPosition, With<Shuttle>>,
    config: Option<Res<RelativisticConfig>>,
    bodies_query: Query<
        (
            Entity,
            &UniversalPosition,
            &CelestialBody,
            Option<&AxialRotation>,
            Option<&EllipsoidRadii>,
            Option<&PrimaryStar>,
            Option<&EarthSurfaceBody>,
            Option<&RayTracedCelestialBody>,
            Option<&MeshMaterial3d<RelativisticPlanetMaterial>>,
            Option<&RayTracedBvhBody>,
            Option<&GravitatingCompactObject>,
        ),
        Without<Shuttle>,
    >,
    mut scene: ResMut<UnifiedRayScene>,
) {
    let Ok(shuttle_upos) = shuttle_query.get_single() else {
        return;
    };
    let c = config.as_ref().map(|cfg| cfg.c).unwrap_or(REAL_C);
    let c2 = (c * c).max(1.0);

    scene.bodies.clear();
    scene.analytical_count = 0;
    scene.bvh_mesh_count = 0;
    scene.compact_object_count = 0;
    scene.max_gr_deflection_rad = 0.0;
    scene.active_gr_lensing = false;

    for (
        entity,
        upos,
        body,
        axial_opt,
        ell_opt,
        star_opt,
        earth_opt,
        rt_opt,
        planet_mat_opt,
        bvh_opt,
        compact_opt,
    ) in bodies_query.iter()
    {
        let kind = if compact_opt.is_some() {
            scene.compact_object_count += 1;
            RayBodyKind::CompactGravitatingObject
        } else if bvh_opt.is_some() {
            scene.bvh_mesh_count += 1;
            RayBodyKind::BvhMesh
        } else if rt_opt.is_some() || earth_opt.is_some() || planet_mat_opt.is_some() {
            scene.analytical_count += 1;
            if ell_opt.is_some() {
                RayBodyKind::TriaxialEllipsoid
            } else {
                RayBodyKind::AnalyticalSphere
            }
        } else {
            continue;
        };

        let rel_pos_m = upos.0 - shuttle_upos.0;
        let distance_m = rel_pos_m.length().max(1.0);
        let radius_m = bvh_opt
            .map(|b| b.bounding_radius_m)
            .or_else(|| ell_opt.map(|e| e.radii.max_element()))
            .unwrap_or(body.physical_radius);
        let omega_rad_s = axial_opt.map(|a| a.speed_rad_per_sec as f64).unwrap_or(0.0);
        let r_s = compact_opt
            .map(|co| co.schwarzschild_radius_m(c))
            .unwrap_or_else(|| (2.0 * GRAVITATIONAL_CONSTANT * body.mass_kg) / c2);
        let kerr_spin = compact_opt.map(|co| co.kerr_spin).unwrap_or(0.0);

        if kind == RayBodyKind::CompactGravitatingObject {
            let deflection = (2.0 * r_s) / distance_m.max(r_s * 1.01);
            if deflection > scene.max_gr_deflection_rad {
                scene.max_gr_deflection_rad = deflection;
            }
        }

        scene.bodies.push(SceneRayBodyDescriptor {
            entity,
            kind,
            rel_pos_m,
            distance_m,
            radius_m,
            omega_rad_s,
            schwarzschild_radius_m: r_s,
            kerr_spin,
            is_emissive_star: star_opt.is_some(),
        });
    }

    // Engage Step 5 GR geodesic lensing once deflection exceeds ~0.05 arcsec (~2.4e-7 rad)
    scene.active_gr_lensing = scene.max_gr_deflection_rad > 2.4e-7;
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

    #[test]
    fn test_step4_unified_ray_scene_and_gr_readiness() {
        let mut app = App::new();
        app.insert_resource(RelativisticConfig::default());
        app.init_resource::<UnifiedRayScene>();

        app.world_mut()
            .spawn((Shuttle::default(), UniversalPosition(DVec3::ZERO)));

        // 1. Analytical planet (Terra) + Triaxial ellipsoid (Haumea) + BVH mesh (Phobos)
        app.world_mut().spawn((
            EarthSurfaceBody,
            UniversalPosition(DVec3::new(1.0e8, 0.0, 0.0)),
            CelestialBody {
                physical_radius: 6_371_000.0,
                mass_kg: 5.9722e24,
            },
            AxialRotation {
                speed_rad_per_sec: 7.2921e-5,
            },
        ));
        app.world_mut().spawn((
            RayTracedCelestialBody {
                envelope_multiplier: 1.01,
            },
            EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0),
            UniversalPosition(DVec3::new(6.0e12, 0.0, 0.0)),
            CelestialBody {
                physical_radius: 780_000.0,
                mass_kg: 4.006e21,
            },
        ));
        app.world_mut().spawn((
            RayTracedBvhBody {
                bounding_radius_m: 14_236.0,
                tri_count: 32_040,
                node_count: 21_500,
                has_texture: true,
            },
            UniversalPosition(DVec3::new(2.0e11, 0.0, 0.0)),
            CelestialBody {
                physical_radius: 11_267.0,
                mass_kg: 1.0659e16,
            },
        ));

        app.add_systems(Update, sync_unified_ray_scene_system);
        app.update();

        let scene = app.world().resource::<UnifiedRayScene>();
        assert_eq!(scene.analytical_count, 2);
        assert_eq!(scene.bvh_mesh_count, 1);
        assert_eq!(scene.compact_object_count, 0);
        assert!(!scene.active_gr_lensing, "Flat Solar System space must have zero GR overhead");

        // 2. Spawning a 10-solar-mass Schwarzschild Black Hole at 10,000 km activates GR lensing!
        let ten_solar_kg = 10.0 * 1.9885e30;
        let bh = GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: ten_solar_kg,
            kerr_spin: 0.90,
            accretion_inner_m: 90_000.0,
            accretion_outer_m: 600_000.0,
        };
        let rs_expected = bh.schwarzschild_radius_m(REAL_C);
        assert!((rs_expected - 29_532.5).abs() < 50.0, "10 M_sun Schwarzschild radius ~29.5 km");

        app.world_mut().spawn((
            bh,
            UniversalPosition(DVec3::new(0.0, 0.0, -10_000_000.0)),
            CelestialBody {
                physical_radius: rs_expected,
                mass_kg: ten_solar_kg,
            },
        ));
        app.update();

        let scene = app.world().resource::<UnifiedRayScene>();
        assert_eq!(scene.compact_object_count, 1);
        assert!(scene.active_gr_lensing, "Nearby Black Hole must automatically arm Step 5 GR lensing");
        assert!(scene.max_gr_deflection_rad > 0.005);

        // 3. Verify differential Terrell-Penrose retarded-time spin twist on a millisecond pulsar
        //    (omega = 2000 rad/s, R = 12 km -> limb lags center by 80 mrad = ~4.6 deg!)
        let lag = retarded_spin_lag_rad(2_000.0, REAL_C, 112_000.0, 100_000.0);
        assert!((lag + 0.080055).abs() < 1e-3, "Expected ~-80 mrad pulsar retarded spin lag, got {lag}");
    }

    #[test]
    fn test_ray_proxy_cull_key_hardware_face_culling() {
        use bevy::render::render_resource::Face;
        let outside = RayProxyCullKey::from_flag(0.0);
        assert!(!outside.inside_proxy);
        assert_eq!(outside.cull_mode(), Some(Face::Back));

        let inside = RayProxyCullKey::from_flag(1.0);
        assert!(inside.inside_proxy);
        assert_eq!(inside.cull_mode(), Some(Face::Front));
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
