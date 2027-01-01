use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use bevy::render::view::RenderLayers;
use std::collections::HashMap;

use crate::camera::SpaceCamera;
use crate::celestial::{CelestialBody, EarthSurfaceBody, EllipsoidRadii, PlanetaryAtmosphere};
use crate::coords::{compute_raytraced_belly_shift, relative_pos_compensated_pair, UniversalPosition, UniversalPositionResidual};
use crate::flight::Shuttle;
use crate::gr::{kerr_prograde_isco_rs, CompactObjectKind, WormholePortal};
use crate::raytrace::GravitatingCompactObject;
use crate::relativity::{RelativisticConfig, GP_CORE_CUTOFF_RS, REAL_C};

/// Dedicated Bevy `GizmoConfigGroup` for live collision-model and physical boundary wireframes.
/// Configured on Layer 0 with slight negative depth bias so front-hemisphere lines stay crisp
/// on top of analytically ray-traced terrain while back hemispheres remain depth-occluded.
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct CollisionDebugGizmoGroup;

/// Runtime configuration for the opt-in collision-model wireframe debug overlay.
/// Enabled via `--debug-collisions`, `SPACE_DEBUG_COLLISIONS=1`, or toggled live with `[F10]`.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollisionDebugConfig {
    pub enabled: bool,
}

impl CollisionDebugConfig {
    /// Parses `--debug-collisions` from process arguments and `SPACE_DEBUG_COLLISIONS` from env.
    pub fn from_env_and_args() -> Self {
        let env_val = std::env::var("SPACE_DEBUG_COLLISIONS").ok();
        Self::parse_from_iter(std::env::args(), env_val.as_deref())
    }

    pub fn parse_from_iter<I, S>(args: I, env_val: Option<&str>) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut enabled = env_val.map(is_truthy_flag).unwrap_or(false);
        for arg in args {
            let a = arg.as_ref();
            if a == "--debug-collisions" {
                enabled = true;
            } else if a == "--no-debug-collisions" {
                enabled = false;
            }
        }
        Self { enabled }
    }
}

fn is_truthy_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Configures `CollisionDebugGizmoGroup` on Layer 0 at startup.
pub fn setup_collision_debug_gizmos(
    mut gizmo_store: ResMut<GizmoConfigStore>,
    debug_cfg: Res<CollisionDebugConfig>,
) {
    let (cfg, _) = gizmo_store.config_mut::<CollisionDebugGizmoGroup>();
    cfg.line_width = 1.6;
    cfg.render_layers = RenderLayers::layer(0);
    cfg.depth_bias = -0.002;
    if debug_cfg.enabled {
        info!("[DEBUG] Collision wireframes enabled via CLI/env (press F10 to toggle)");
    }
}

/// Toggles live collision-model debug wireframes with `[F10]`.
pub fn collision_debug_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut debug_cfg: ResMut<CollisionDebugConfig>,
) {
    if keyboard.just_pressed(KeyCode::F10) {
        debug_cfg.enabled = !debug_cfg.enabled;
        info!(
            "[DEBUG] Collision wireframes: {} (F10)",
            if debug_cfg.enabled { "ENABLED" } else { "DISABLED" }
        );
    }
}

/// Samples a closed latitude-longitude wireframe directly from a radius callback `radius_fn(local_unit_dir)`,
/// ensuring spheres, triaxial ellipsoids (Haumea, Methone), and irregular 3D glTF heightmaps
/// (Phobos, Deimos) render their exact collision geometry with zero hardcoded shape assumptions.
fn draw_sampled_surface_wireframe<F>(
    gizmos: &mut Gizmos<CollisionDebugGizmoGroup>,
    center: DVec3,
    rot: DQuat,
    lat_rings: usize,
    lon_meridians: usize,
    seg_per_ring: usize,
    color: Color,
    mut radius_fn: F,
) where
    F: FnMut(DVec3) -> f64,
{
    let pi = std::f64::consts::PI;
    let tau = std::f64::consts::TAU;

    // 1. Latitude parallels
    for ilat in 1..lat_rings {
        let lat = -0.5 * pi + (ilat as f64 / lat_rings as f64) * pi;
        let cos_lat = lat.cos();
        let sin_lat = lat.sin();
        let mut prev: Option<Vec3> = None;
        for step in 0..=seg_per_ring {
            let lon = (step as f64 / seg_per_ring as f64) * tau;
            let u = DVec3::new(cos_lat * lon.cos(), sin_lat, cos_lat * lon.sin());
            let r = radius_fn(u);
            let p = (center + (rot * (u * r))).as_vec3();
            if let Some(p0) = prev {
                gizmos.line(p0, p, color);
            }
            prev = Some(p);
        }
    }

    // 2. Longitude meridians (pole to pole)
    let mer_steps = (seg_per_ring / 2).max(12);
    for ilon in 0..lon_meridians {
        let lon = (ilon as f64 / lon_meridians as f64) * tau;
        let cos_lon = lon.cos();
        let sin_lon = lon.sin();
        let mut prev: Option<Vec3> = None;
        for step in 0..=mer_steps {
            let lat = -0.5 * pi + (step as f64 / mer_steps as f64) * pi;
            let cos_lat = lat.cos();
            let sin_lat = lat.sin();
            let u = DVec3::new(cos_lat * cos_lon, sin_lat, cos_lat * sin_lon);
            let r = radius_fn(u);
            let p = (center + (rot * (u * r))).as_vec3();
            if let Some(p0) = prev {
                gizmos.line(p0, p, color);
            }
            prev = Some(p);
        }
    }
}

/// Draws a single 3D circle in the plane orthogonal to `axis` centered at `center` with radius `radius`.
fn draw_circle_3d(
    gizmos: &mut Gizmos<CollisionDebugGizmoGroup>,
    center: DVec3,
    axis: DVec3,
    radius: f64,
    segments: usize,
    color: Color,
) {
    if radius <= 0.0 || segments < 8 {
        return;
    }
    let n = axis.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return;
    }
    let ref_v = if n.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let t1 = ref_v.cross(n).normalize();
    let t2 = n.cross(t1).normalize();
    let tau = std::f64::consts::TAU;
    let mut prev: Option<Vec3> = None;
    for i in 0..=segments {
        let a = (i as f64 / segments as f64) * tau;
        let p = (center + (t1 * a.cos() + t2 * a.sin()) * radius).as_vec3();
        if let Some(p0) = prev {
            gizmos.line(p0, p, color);
        }
        prev = Some(p);
    }
}

/// Draws three orthogonal great-circle rings (equatorial + two meridians) for secondary boundary shells
/// such as photon spheres, planetary atmospheres, or wormhole throats.
fn draw_orthogonal_shell_rings(
    gizmos: &mut Gizmos<CollisionDebugGizmoGroup>,
    center: DVec3,
    rot: DQuat,
    radius: f64,
    segments: usize,
    color: Color,
) {
    draw_circle_3d(gizmos, center, rot * DVec3::Y, radius, segments, color);
    draw_circle_3d(gizmos, center, rot * DVec3::X, radius, segments, color);
    draw_circle_3d(gizmos, center, rot * DVec3::Z, radius, segments, color);
}

/// Draws a fine local tangent-surface grid patch directly underneath the ship when descending or
/// landed on a large solid body (where global latitude lines may be hundreds of kilometers apart).
fn draw_local_landing_patch<F>(
    gizmos: &mut Gizmos<CollisionDebugGizmoGroup>,
    center: DVec3,
    rot: DQuat,
    local_radial: DVec3,
    half_span_rad: f64,
    grid_lines: i32,
    color: Color,
    mut radius_fn: F,
) where
    F: FnMut(DVec3) -> f64,
{
    let u0 = local_radial.normalize_or_zero();
    if u0.length_squared() < 0.5 || half_span_rad <= 1e-9 {
        return;
    }
    let ref_v = if u0.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let t1 = ref_v.cross(u0).normalize();
    let t2 = u0.cross(t1).normalize();
    let steps = (grid_lines * 2).max(4);

    for i in -grid_lines..=grid_lines {
        let frac_i = (i as f64) / (grid_lines.max(1) as f64);
        let off_i = frac_i * half_span_rad;
        let mut prev_u: Option<Vec3> = None;
        let mut prev_v: Option<Vec3> = None;
        for s in 0..=steps {
            let frac_s = -1.0 + 2.0 * (s as f64 / steps as f64);
            let off_s = frac_s * half_span_rad;

            let dir_a = (u0 + t1 * off_i + t2 * off_s).normalize();
            let pa = (center + (rot * (dir_a * radius_fn(dir_a)))).as_vec3();
            if let Some(p0) = prev_u {
                gizmos.line(p0, pa, color);
            }
            prev_u = Some(pa);

            let dir_b = (u0 + t1 * off_s + t2 * off_i).normalize();
            let pb = (center + (rot * (dir_b * radius_fn(dir_b)))).as_vec3();
            if let Some(p0) = prev_v {
                gizmos.line(p0, pb, color);
            }
            prev_v = Some(pb);
        }
    }
}

/// Renders live 3D collision-model and physical boundary wireframes for nearby celestial objects:
/// - Spherical solid bodies (`CelestialBody::physical_radius`) in cyan
/// - Triaxial ellipsoids (`EllipsoidRadii` without heightmap, e.g. Haumea/Methone) in emerald + axis ticks
/// - Irregular 3D glTF heightmaps (`IrregularSurfaceGrid`, e.g. Phobos/Deimos) in lime
/// - Black Holes & collapsed Neutron Stars: Event Horizon (crimson), Photon Sphere (amber),
///   prograde ISCO (orange), and Singularity Core clamp (magenta), tracking live `c`
/// - Planetary atmosphere outer shells (`PlanetaryAtmosphere` / Terra) in faint sky-blue
/// - Wormhole throats (`WormholePortal`) in violet
/// - Live surface contact point and outward surface normal arrow under the ship when nearby/landed
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn draw_collision_debug_wireframes_system(
    debug_cfg: Res<CollisionDebugConfig>,
    mut gizmos: Gizmos<CollisionDebugGizmoGroup>,
    shuttle_query: Query<(&UniversalPosition, &Shuttle), With<Shuttle>>,
    camera_query: Query<&Transform, With<SpaceCamera>>,
    config: Option<Res<RelativisticConfig>>,
    atmo_query: Query<(&Parent, &PlanetaryAtmosphere)>,
    bodies_query: Query<(
        Entity,
        &UniversalPosition,
        Option<&UniversalPositionResidual>,
        &Transform,
        &CelestialBody,
        Option<&EllipsoidRadii>,
        Option<&GravitatingCompactObject>,
        Option<&WormholePortal>,
        Option<&EarthSurfaceBody>,
    )>,
) {
    if !debug_cfg.enabled {
        return;
    }
    let Ok((shuttle_upos, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let c = config.as_ref().map(|cfg| cfg.c).unwrap_or(REAL_C);
    let cam_tf_opt = camera_query.get_single().ok();

    let mut atmo_outer_by_parent: HashMap<Entity, f64> = HashMap::new();
    for (parent, atmo) in atmo_query.iter() {
        let r_atmo = atmo.profile.planet_radius_m + atmo.profile.atmosphere_height_m;
        atmo_outer_by_parent
            .entry(parent.get())
            .and_modify(|r| *r = r.max(r_atmo))
            .or_insert(r_atmo);
    }

    for (
        body_ent,
        body_upos,
        body_res_opt,
        body_tf,
        body,
        ellipsoid_opt,
        compact_opt,
        wormhole_opt,
        earth_opt,
    ) in bodies_query.iter()
    {
        let body_lo = body_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
        let raw_rel = relative_pos_compensated_pair(
            body_upos.0,
            body_lo,
            shuttle_upos.0,
            shuttle.position_residual,
        );
        let dist = raw_rel.length();
        if dist >= 1.0e14 {
            continue;
        }

        let r_s_live = compact_opt
            .map(|co| co.schwarzschild_radius_m(c))
            .unwrap_or(0.0);
        let eff_is_bh = compact_opt.map_or(false, |co| {
            co.kind == CompactObjectKind::BlackHole
                || (co.kind == CompactObjectKind::NeutronStar && r_s_live >= body.physical_radius)
        });
        let atmo_r = atmo_outer_by_parent
            .get(&body_ent)
            .copied()
            .or_else(|| {
                earth_opt.map(|_| {
                    let p = crate::atmosphere::AtmosphereProfile::terra();
                    p.planet_radius_m + p.atmosphere_height_m
                })
            })
            .unwrap_or(0.0);
        let wormhole_r = wormhole_opt.map(|w| w.throat_radius_m).unwrap_or(0.0);
        let max_r = body
            .physical_radius
            .max(ellipsoid_opt.map(|e| e.radii.max_element()).unwrap_or(0.0))
            .max(if eff_is_bh { r_s_live * 3.0 } else { 0.0 })
            .max(atmo_r)
            .max(wormhole_r);
        if max_r <= 0.0 {
            continue;
        }

        // Cull distant bodies that are sub-pixel specks (keep nearby / prominent objects only)
        let vis_cutoff = (max_r * 140.0).max(250_000.0);
        if dist > vis_cutoff {
            continue;
        }

        // Skip bodies strictly behind the camera when outside their outer shell
        if let Some(cam_tf) = cam_tf_opt {
            if dist > max_r * 2.5 {
                let cam_fwd = cam_tf.forward().as_dvec3();
                let to_body = (raw_rel - cam_tf.translation.as_dvec3()).normalize_or_zero();
                if cam_fwd.dot(to_body) < -0.25 {
                    continue;
                }
            }
        }

        let body_drot = body_tf.rotation.as_dquat().normalize();

        // 1. Traversable Wormhole throat boundary
        if let Some(wh) = wormhole_opt {
            draw_sampled_surface_wireframe(
                &mut gizmos,
                raw_rel,
                body_drot,
                8,
                16,
                32,
                Color::srgba(0.75, 0.35, 1.0, 0.85),
                |_| wh.throat_radius_m,
            );
            continue;
        }

        // 2. Black Holes & custom-c collapsed Neutron Stars
        if eff_is_bh && r_s_live > 0.0 {
            // Event Horizon (r = r_s)
            draw_sampled_surface_wireframe(
                &mut gizmos,
                raw_rel,
                body_drot,
                10,
                20,
                40,
                Color::srgba(1.0, 0.16, 0.22, 0.90),
                |_| r_s_live,
            );
            // Kerr Ergosphere / Static-Limit shell (|v_river(r, θ)| == c) for spinning Black Holes:
            // touches Event Horizon at the spin poles (±Y) and bulges into an oblate shell at the equator.
            if let Some(co) = compact_opt {
                if co.kerr_spin.abs() > 1e-3 {
                    let spin = co.kerr_spin;
                    draw_sampled_surface_wireframe(
                        &mut gizmos,
                        raw_rel,
                        body_drot,
                        10,
                        20,
                        40,
                        Color::srgba(0.48, 0.52, 1.0, 0.82),
                        |u| crate::relativity::kerr_ergosphere_radius_m(u.y, r_s_live, spin, c),
                    );
                }
            }
            // Photon Sphere (r = 1.5 r_s)
            draw_orthogonal_shell_rings(
                &mut gizmos,
                raw_rel,
                body_drot,
                r_s_live * 1.5,
                48,
                Color::srgba(1.0, 0.80, 0.22, 0.65),
            );
            // Prograde ISCO equatorial ring (exact Kerr ISCO if spinning, else 3.0 r_s)
            let isco_r = compact_opt
                .map(|co| {
                    if co.accretion_inner_m > 0.0 {
                        (r_s_live * kerr_prograde_isco_rs(co.kerr_spin)).max(r_s_live * 1.05)
                    } else {
                        r_s_live * 3.0
                    }
                })
                .unwrap_or(r_s_live * 3.0);
            draw_circle_3d(
                &mut gizmos,
                raw_rel,
                body_drot * DVec3::Y,
                isco_r,
                56,
                Color::srgba(1.0, 0.48, 0.12, 0.60),
            );
            // Singularity core clamp (exact GP_CORE_CUTOFF_RS * r_s floor where infall terminates)
            let sing_r = (r_s_live * GP_CORE_CUTOFF_RS).max(1_000.0);
            draw_orthogonal_shell_rings(
                &mut gizmos,
                raw_rel,
                body_drot,
                sing_r,
                24,
                Color::srgba(1.0, 0.15, 0.95, 0.95),
            );
            continue;
        }

        // 3. Solid celestial bodies (spheres, triaxial ellipsoids, irregular 3D glTF heightmaps)
        if body.physical_radius <= 0.0 {
            continue;
        }
        let dir_to_body = if dist > 1e-3 { raw_rel / dist } else { DVec3::NEG_Y };
        let belly_shift = compute_raytraced_belly_shift(
            body.physical_radius,
            dist,
            dir_to_body,
            body_tf.rotation,
            ellipsoid_opt,
            shuttle.landed_body == Some(body_ent),
        );
        let render_center = raw_rel + belly_shift;

        if let Some(ellipsoid) = ellipsoid_opt {
            if ellipsoid.surface_grid.is_some() {
                // Irregular 3D glTF heightmap (Phobos, Deimos, future asteroids)
                draw_sampled_surface_wireframe(
                    &mut gizmos,
                    render_center,
                    body_drot,
                    16,
                    32,
                    48,
                    Color::srgba(0.55, 1.0, 0.25, 0.82),
                    |u| ellipsoid.surface_radius_in_local_dir(u),
                );
            } else {
                // Analytic triaxial ellipsoid (Haumea egg, Methone) + principal semi-axis markers
                draw_sampled_surface_wireframe(
                    &mut gizmos,
                    render_center,
                    body_drot,
                    12,
                    24,
                    44,
                    Color::srgba(0.15, 0.95, 0.68, 0.82),
                    |u| ellipsoid.surface_radius_in_local_dir(u),
                );
                let ax_x = body_drot * (DVec3::X * (ellipsoid.radii.x * 1.12));
                let ax_y = body_drot * (DVec3::Y * (ellipsoid.radii.y * 1.12));
                let ax_z = body_drot * (DVec3::Z * (ellipsoid.radii.z * 1.12));
                gizmos.line(
                    (render_center - ax_x).as_vec3(),
                    (render_center + ax_x).as_vec3(),
                    Color::srgba(1.0, 0.35, 0.35, 0.75),
                );
                gizmos.line(
                    (render_center - ax_y).as_vec3(),
                    (render_center + ax_y).as_vec3(),
                    Color::srgba(0.35, 0.60, 1.0, 0.75),
                );
                gizmos.line(
                    (render_center - ax_z).as_vec3(),
                    (render_center + ax_z).as_vec3(),
                    Color::srgba(1.0, 0.90, 0.30, 0.75),
                );
            }
        } else {
            // Spherical solid body (planets, moons, stars, neutron star crust, Station Alpha)
            let is_ns = compact_opt.map_or(false, |co| co.kind == CompactObjectKind::NeutronStar);
            let sphere_col = if is_ns {
                Color::srgba(0.45, 0.95, 1.0, 0.88)
            } else {
                Color::srgba(0.20, 0.90, 1.0, 0.72)
            };
            draw_sampled_surface_wireframe(
                &mut gizmos,
                render_center,
                body_drot,
                10,
                20,
                40,
                sphere_col,
                |_| body.physical_radius,
            );
            // For non-collapsed Neutron Stars, also preview live Schwarzschild radius inside/near crust
            if is_ns && r_s_live > 100.0 {
                draw_orthogonal_shell_rings(
                    &mut gizmos,
                    render_center,
                    body_drot,
                    r_s_live,
                    32,
                    Color::srgba(1.0, 0.16, 0.22, 0.70),
                );
            }
        }

        // 4. Planetary atmosphere outer shell (when present)
        if atmo_r > body.physical_radius {
            draw_orthogonal_shell_rings(
                &mut gizmos,
                render_center,
                body_drot,
                atmo_r,
                56,
                Color::srgba(0.35, 0.72, 1.0, 0.38),
            );
        }

        // 5. Local fine surface patch + live outward surface normal & contact marker under the ship
        let world_radial = -dir_to_body;
        let local_radial = (body_drot.inverse() * world_radial).normalize_or_zero();
        let effective_r = ellipsoid_opt
            .map(|e| e.surface_radius_in_local_dir(local_radial))
            .unwrap_or(body.physical_radius);
        let alt = (dist - effective_r).max(0.0);

        if alt < (effective_r * 1.5).max(50_000.0) && local_radial.length_squared() > 0.5 {
            let local_geom_normal = ellipsoid_opt
                .map(|e| e.surface_normal_in_local_dir(local_radial))
                .unwrap_or(local_radial);
            let world_surface_normal = (body_drot * local_geom_normal).normalize();
            let clearance = ellipsoid_opt
                .map(|e| e.footprint_clearance_margin(local_radial, local_geom_normal))
                .unwrap_or(0.0);

            // Fine local tangent wireframe patch right beneath the ship during landing / low flight
            if alt < (effective_r * 0.15).max(2_500.0) {
                let max_patch_span = (effective_r * 0.18).max(10.0);
                let min_patch_span = 350.0_f64.min(max_patch_span);
                let patch_span_m = (alt * 2.2).clamp(min_patch_span, max_patch_span);
                let half_span_rad = (patch_span_m / effective_r.max(1.0)).clamp(1e-5, 0.35);
                let patch_col = Color::srgba(0.30, 1.0, 0.85, 0.55);
                if let Some(ellipsoid) = ellipsoid_opt {
                    draw_local_landing_patch(
                        &mut gizmos,
                        render_center,
                        body_drot,
                        local_radial,
                        half_span_rad,
                        5,
                        patch_col,
                        |u| ellipsoid.surface_radius_in_local_dir(u),
                    );
                } else {
                    draw_local_landing_patch(
                        &mut gizmos,
                        render_center,
                        body_drot,
                        local_radial,
                        half_span_rad,
                        5,
                        patch_col,
                        |_| body.physical_radius,
                    );
                }
            }

            // Exact contact point on collision shell & outward surface normal vector
            let contact_pt = render_center
                + world_radial * effective_r
                + world_surface_normal * clearance;
            let arrow_len = (alt * 0.35).clamp(60.0, (effective_r * 0.18).max(120.0));
            let arrow_tip = contact_pt + world_surface_normal * arrow_len;
            let normal_col = Color::srgba(1.0, 0.95, 0.20, 0.95);
            gizmos.line(contact_pt.as_vec3(), arrow_tip.as_vec3(), normal_col);

            // Cross marker at exact contact point on the collision surface
            let ref_v = if world_surface_normal.y.abs() < 0.9 {
                DVec3::Y
            } else {
                DVec3::X
            };
            let t1 = ref_v.cross(world_surface_normal).normalize() * (arrow_len * 0.18);
            let t2 = world_surface_normal.cross(t1).normalize() * (arrow_len * 0.18);
            gizmos.line(
                (contact_pt - t1).as_vec3(),
                (contact_pt + t1).as_vec3(),
                normal_col,
            );
            gizmos.line(
                (contact_pt - t2).as_vec3(),
                (contact_pt + t2).as_vec3(),
                normal_col,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collision_debug_config_cli_and_env_parsing() {
        let off = CollisionDebugConfig::parse_from_iter(["space_explorer"], None);
        assert!(!off.enabled);

        let cli_on = CollisionDebugConfig::parse_from_iter(
            ["space_explorer", "--debug-collisions"],
            None,
        );
        assert!(cli_on.enabled);

        let env_on = CollisionDebugConfig::parse_from_iter(["space_explorer"], Some("1"));
        assert!(env_on.enabled);

        let env_true = CollisionDebugConfig::parse_from_iter(["space_explorer"], Some("true"));
        assert!(env_true.enabled);

        let cli_override_off = CollisionDebugConfig::parse_from_iter(
            ["space_explorer", "--no-debug-collisions"],
            Some("1"),
        );
        assert!(!cli_override_off.enabled);
    }

    #[test]
    fn test_collision_debug_samples_haumea_triaxial_egg_radii() {
        // Exact Haumea semi-axes (1,161 km major tip, 513 km polar, 852 km waist)
        let haumea = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        assert!((haumea.surface_radius_in_local_dir(DVec3::X) - 1_161_000.0).abs() < 1.0);
        assert!((haumea.surface_radius_in_local_dir(DVec3::Y) - 513_000.0).abs() < 1.0);
        assert!((haumea.surface_radius_in_local_dir(DVec3::Z) - 852_000.0).abs() < 1.0);
    }

    #[test]
    fn test_collision_debug_small_station_patch_span_no_clamp_panic() {
        // Station Alpha (`r = 80 m`) has `effective_r * 0.18 = 14.4 m < 350 m`:
        // patch span calculation must never panic with `min > max` at any close approach altitude.
        for effective_r in [10.0_f64, 80.0, 1_450.0, 6_371_000.0] {
            for alt in [0.0_f64, 5.0, 500.0, 2_400.0] {
                let max_patch_span = (effective_r * 0.18).max(10.0);
                let min_patch_span = 350.0_f64.min(max_patch_span);
                let patch_span_m = (alt * 2.2).clamp(min_patch_span, max_patch_span);
                assert!(patch_span_m.is_finite() && patch_span_m >= min_patch_span && patch_span_m <= max_patch_span);
            }
        }
    }

    #[test]
    fn test_kerr_ergosphere_wireframe_poles_and_equatorial_bulge() {
        let c = REAL_C;
        let r_s = 12.69e9; // Sagittarius A*

        // 1. Spinning Kerr Black Hole (a* = 0.90): touches Event Horizon at ±Y poles, bulges at equator
        let r_pole = crate::relativity::kerr_ergosphere_radius_m(1.0, r_s, 0.90, c);
        let r_south = crate::relativity::kerr_ergosphere_radius_m(-1.0, r_s, 0.90, c);
        let r_mid = crate::relativity::kerr_ergosphere_radius_m(0.5, r_s, 0.90, c);
        let r_eq = crate::relativity::kerr_ergosphere_radius_m(0.0, r_s, 0.90, c);
        assert!((r_pole - r_s).abs() < 1e-3, "North pole must touch r_s");
        assert!((r_south - r_s).abs() < 1e-3, "South pole must touch r_s");
        assert!(
            r_eq > r_mid && r_mid > r_s && r_eq > 1.05 * r_s && r_eq < 1.25 * r_s,
            "Sgr A* Ergosphere must bulge monotonically toward equator (~1.086 r_s), got mid={:.4}, eq={:.4}",
            r_mid / r_s,
            r_eq / r_s
        );
        // Verify exact |v_river(r_eq)| == c on the solved equatorial boundary
        let v_eq = crate::relativity::gp_river_velocity(DVec3::new(r_eq, 0.0, 0.0), r_s, 0.90, DVec3::Y, c);
        assert!(
            (v_eq.length() / c - 1.0).abs() < 1e-5,
            "Solved Ergosphere equator must satisfy |v_river| == c (got {:.6} c)",
            v_eq.length() / c
        );

        // 2. Non-spinning Schwarzschild Black Hole (a* = 0): Ergosphere collapses cleanly to r_s
        let r_schw = crate::relativity::kerr_ergosphere_radius_m(0.0, r_s, 0.0, c);
        assert!((r_schw - r_s).abs() < 1e-3);
    }
}
