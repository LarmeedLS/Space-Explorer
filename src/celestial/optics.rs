use bevy::math::DVec3;
use bevy::prelude::*;
use crate::coords::UniversalPosition;

use super::{
    AtmosphereShellMaterial, AtmosphereUniformData, AxialRotation, BodyVelocity, CanopyVisorMode,
    CanopyVisorState, CelestialBody, EarthCloudLayer, EarthCloudsMaterial, EarthCloudsUniformData,
    EarthSurfaceBody, EarthSurfaceMaterial, EarthSurfaceUniformData, EllipsoidRadii,
    PlanetRaytraceUniformData, PlanetRingUniformData, PlanetaryAtmosphere, PlanetaryRing,
    PrimaryStar, RelativisticOpticsBody, RelativisticPlanetMaterial, RelativisticRingMaterial,
    SolarCorona, SolarCoronaMaterial, SolarCoronaUniformData, SolarPhotosphereMaterial,
    SolarUniformData, ASTRONOMICAL_UNIT, SOLAR_CORONA_SCALE,
    compute_star_apparent_hdr, sol_corona_visor_base_hdr, surface_thermal_profile_for_body,
};

/// Frame-exact aggregated ship bow, ventral belly, and main-engine light uniforms for ray-traced planetary shaders
#[derive(Clone, Copy, Debug)]
struct ShipSpotlightsUniforms {
    bow_pos_inv_range_sq: Vec4,
    bow_dir_cos_outer: Vec4,
    bow_power_cos_inner: Vec4,
    belly_pos_inv_range_sq: Vec4,
    belly_dir_cos_outer: Vec4,
    belly_power_cos_inner: Vec4,
    engine_pos_inv_range_sq: Vec4,
    engine_axis_and_len: Vec4,
    engine_right_and_sep: Vec4,
    engine_power_and_pad: Vec4,
    /// Maximum active spotlight or engine light range (m) (0.0 when all lamps & engines are Off)
    max_range_m: f32,
    engine_range_m: f32,
}

impl ShipSpotlightsUniforms {
    const ZERO: Self = Self {
        bow_pos_inv_range_sq: Vec4::ZERO,
        bow_dir_cos_outer: Vec4::new(0.0, 0.0, -1.0, 0.8),
        bow_power_cos_inner: Vec4::new(0.0, 0.0, 0.0, 0.9),
        belly_pos_inv_range_sq: Vec4::ZERO,
        belly_dir_cos_outer: Vec4::new(0.0, -1.0, 0.0, 0.3),
        belly_power_cos_inner: Vec4::new(0.0, 0.0, 0.0, 0.7),
        engine_pos_inv_range_sq: Vec4::ZERO,
        engine_axis_and_len: Vec4::new(0.0, 0.0, 1.0, 0.0),
        engine_right_and_sep: Vec4::new(1.0, 0.0, 0.0, 18.45),
        engine_power_and_pad: Vec4::ZERO,
        max_range_m: 0.0,
        engine_range_m: 0.0,
    };
}

/// Bundled optional celestial material assets so `celestial_optics_system` stays well under Bevy's
/// 16-parameter limit AND remains compatible with minimal unit-test Worlds that omit unused shaders.
#[derive(bevy::ecs::system::SystemParam)]
pub struct OptionalCelestialMaterials<'w> {
    pub standard: Option<ResMut<'w, Assets<StandardMaterial>>>,
    pub sun: Option<ResMut<'w, Assets<SolarPhotosphereMaterial>>>,
    pub corona: Option<ResMut<'w, Assets<SolarCoronaMaterial>>>,
    pub atmosphere: Option<ResMut<'w, Assets<AtmosphereShellMaterial>>>,
    pub planet: Option<ResMut<'w, Assets<RelativisticPlanetMaterial>>>,
    pub ring: Option<ResMut<'w, Assets<RelativisticRingMaterial>>>,
    pub bvh: Option<ResMut<'w, Assets<crate::bvh::BvhMeshRaytraceMaterial>>>,
}

/// Bundled ship bow, belly, and main-engine light queries shared by `celestial_optics_system` and `earth_optics_system`.
#[derive(bevy::ecs::system::SystemParam)]
pub struct ShipSpotlightsParam<'w, 's> {
    pub bow: Query<'w, 's, (&'static Transform, &'static SpotLight), With<crate::world::ShipFloodlight>>,
    pub belly:
        Query<'w, 's, (&'static Transform, &'static SpotLight), With<crate::world::ShipBellyFloodlight>>,
    pub engine: Option<Res<'w, crate::flight::MainEngineLightState>>,
}

impl ShipSpotlightsParam<'_, '_> {
    fn collect(&self, shuttle_rot: Quat) -> ShipSpotlightsUniforms {
        let mut bow_pos = Vec3::ZERO;
        let mut bow_dir = Vec3::NEG_Z;
        let mut bow_power = Vec3::ZERO;
        let mut bow_inv_range_sq = 0.0_f32;
        let mut bow_cos_outer = 0.8_f32;
        let mut bow_cos_inner = 0.9_f32;
        let mut bow_count = 0.0_f32;
        let mut max_range_m = 0.0_f32;
        for (local_tf, spot) in self.bow.iter() {
            if spot.intensity > 0.0 && spot.range > 0.0 {
                bow_pos += shuttle_rot * local_tf.translation;
                bow_dir = (shuttle_rot * local_tf.rotation * Vec3::NEG_Z).normalize();
                let col = spot.color.to_linear();
                let candela = spot.intensity / (4.0 * std::f32::consts::PI);
                bow_power += Vec3::new(col.red, col.green, col.blue) * candela;
                bow_inv_range_sq = 1.0 / (spot.range * spot.range);
                bow_cos_outer = spot.outer_angle.cos();
                bow_cos_inner = spot.inner_angle.cos();
                bow_count += 1.0;
                max_range_m = max_range_m.max(spot.range);
            }
        }
        if bow_count > 0.0 {
            bow_pos /= bow_count;
        }

        let mut belly_pos = Vec3::ZERO;
        let mut belly_dir = Vec3::NEG_Y;
        let mut belly_power = Vec3::ZERO;
        let mut belly_inv_range_sq = 0.0_f32;
        let mut belly_cos_outer = 0.3_f32;
        let mut belly_cos_inner = 0.7_f32;
        for (local_tf, spot) in self.belly.iter() {
            if spot.intensity > 0.0 && spot.range > 0.0 {
                belly_pos = shuttle_rot * local_tf.translation;
                belly_dir = (shuttle_rot * local_tf.rotation * Vec3::NEG_Z).normalize();
                let col = spot.color.to_linear();
                let candela = spot.intensity / (4.0 * std::f32::consts::PI);
                belly_power = Vec3::new(col.red, col.green, col.blue) * candela;
                belly_inv_range_sq = 1.0 / (spot.range * spot.range);
                belly_cos_outer = spot.outer_angle.cos();
                belly_cos_inner = spot.inner_angle.cos();
                max_range_m = max_range_m.max(spot.range);
            }
        }

        // Twin main-engine line-segment firelights positioned at the exact Left (-18.45) and
        // Right (+18.45) nozzles and stretching along the live volumetric plume length (+Z_ship)
        let mut engine_pos_inv_range_sq = Vec4::ZERO;
        let mut engine_axis_and_len = Vec4::new(0.0, 0.0, 1.0, 0.0);
        let mut engine_right_and_sep = Vec4::new(1.0, 0.0, 0.0, 18.45);
        let mut engine_power_and_pad = Vec4::ZERO;
        let mut engine_range_m = 0.0_f32;
        if let Some(eng) = self.engine.as_deref() {
            if eng.per_engine_lumens > 0.0 && eng.world_range_m > 0.0 {
                let nozzle_mid = shuttle_rot * Vec3::new(0.0, -3.125, 80.5);
                let exhaust_dir = (shuttle_rot * Vec3::Z).normalize_or_zero();
                let ship_right = (shuttle_rot * Vec3::X).normalize_or_zero();
                // Calibrate planetary surface firelight so dark regolith & night-side oceans visibly
                // illuminate across the surrounding launch area during takeoff and low flybys.
                let per_engine_candela = (eng.per_engine_lumens * 3.5) / (4.0 * std::f32::consts::PI);
                let eng_power = eng.linear_color * per_engine_candela;
                engine_pos_inv_range_sq = Vec4::new(
                    nozzle_mid.x,
                    nozzle_mid.y,
                    nozzle_mid.z,
                    1.0 / (eng.world_range_m * eng.world_range_m),
                );
                engine_axis_and_len = Vec4::new(
                    exhaust_dir.x,
                    exhaust_dir.y,
                    exhaust_dir.z,
                    (eng.plume_len_m * 0.85).max(3.0),
                );
                engine_right_and_sep = Vec4::new(ship_right.x, ship_right.y, ship_right.z, 18.45);
                engine_power_and_pad = Vec4::new(eng_power.x, eng_power.y, eng_power.z, 0.0);
                engine_range_m = eng.world_range_m;
                max_range_m = max_range_m.max(eng.world_range_m);
            }
        }

        ShipSpotlightsUniforms {
            bow_pos_inv_range_sq: Vec4::new(bow_pos.x, bow_pos.y, bow_pos.z, bow_inv_range_sq),
            bow_dir_cos_outer: Vec4::new(bow_dir.x, bow_dir.y, bow_dir.z, bow_cos_outer),
            bow_power_cos_inner: Vec4::new(bow_power.x, bow_power.y, bow_power.z, bow_cos_inner),
            belly_pos_inv_range_sq: Vec4::new(
                belly_pos.x,
                belly_pos.y,
                belly_pos.z,
                belly_inv_range_sq,
            ),
            belly_dir_cos_outer: Vec4::new(belly_dir.x, belly_dir.y, belly_dir.z, belly_cos_outer),
            belly_power_cos_inner: Vec4::new(
                belly_power.x,
                belly_power.y,
                belly_power.z,
                belly_cos_inner,
            ),
            engine_pos_inv_range_sq,
            engine_axis_and_len,
            engine_right_and_sep,
            engine_power_and_pad,
            max_range_m,
            engine_range_m,
        }
    }
}

/// Bundled read-only celestial entity queries for `celestial_optics_system`
#[derive(bevy::ecs::system::SystemParam)]
pub struct CelestialOpticsQueries<'w, 's> {
    pub sun: Query<
        'w,
        's,
        (
            Entity,
            Option<&'static Transform>,
            &'static MeshMaterial3d<SolarPhotosphereMaterial>,
            &'static RelativisticOpticsBody,
            &'static CelestialBody,
            Option<&'static UniversalPosition>,
            Option<&'static crate::coords::UniversalPositionResidual>,
            Option<&'static BodyVelocity>,
            Option<&'static crate::relativity::RelativisticKinematics>,
        ),
    >,
    pub corona: Query<
        'w,
        's,
        (
            Entity,
            &'static MeshMaterial3d<SolarCoronaMaterial>,
            &'static RelativisticOpticsBody,
            Option<&'static UniversalPosition>,
            Option<&'static Parent>,
            Option<&'static Visibility>,
        ),
        With<SolarCorona>,
    >,
    pub planet: Query<
        'w,
        's,
        (
            Entity,
            &'static UniversalPosition,
            Option<&'static crate::coords::UniversalPositionResidual>,
            Option<&'static Transform>,
            &'static CelestialBody,
            Option<&'static BodyVelocity>,
            Option<&'static EllipsoidRadii>,
            Option<&'static AxialRotation>,
            &'static MeshMaterial3d<RelativisticPlanetMaterial>,
            &'static RelativisticOpticsBody,
            Option<&'static super::NavTarget>,
            Option<&'static crate::relativity::RelativisticKinematics>,
        ),
        Without<PrimaryStar>,
    >,
    pub bvh: Query<
        'w,
        's,
        (
            Entity,
            &'static UniversalPosition,
            Option<&'static crate::coords::UniversalPositionResidual>,
            Option<&'static Transform>,
            &'static CelestialBody,
            Option<&'static BodyVelocity>,
            Option<&'static EllipsoidRadii>,
            Option<&'static AxialRotation>,
            &'static crate::bvh::RayTracedBvhBody,
            &'static MeshMaterial3d<crate::bvh::BvhMeshRaytraceMaterial>,
            &'static RelativisticOpticsBody,
            Option<&'static super::NavTarget>,
            Option<&'static crate::relativity::RelativisticKinematics>,
        ),
        Without<PrimaryStar>,
    >,
    pub ring: Query<
        'w,
        's,
        (
            &'static MeshMaterial3d<RelativisticRingMaterial>,
            &'static PlanetaryRing,
            &'static RelativisticOpticsBody,
            Option<&'static Parent>,
        ),
    >,
    pub atmo: Query<
        'w,
        's,
        (
            Entity,
            &'static MeshMaterial3d<AtmosphereShellMaterial>,
            &'static PlanetaryAtmosphere,
            &'static RelativisticOpticsBody,
            Option<&'static UniversalPosition>,
            Option<&'static Parent>,
            Option<&'static Visibility>,
        ),
        Without<SolarCorona>,
    >,
    pub standard: Query<
        'w,
        's,
        (
            &'static MeshMaterial3d<StandardMaterial>,
            &'static RelativisticOpticsBody,
            Option<&'static UniversalPosition>,
            Option<&'static Parent>,
        ),
    >,
    pub parent_body: Query<
        'w,
        's,
        (
            Option<&'static UniversalPosition>,
            Option<&'static crate::coords::UniversalPositionResidual>,
            Option<&'static Transform>,
            Option<&'static CelestialBody>,
            Option<&'static BodyVelocity>,
            Option<&'static EllipsoidRadii>,
            Option<&'static Parent>,
            Option<&'static crate::relativity::RelativisticKinematics>,
            Option<&'static super::KeplerOrbit>,
        ),
    >,
    pub compact_sources: Query<
        'w,
        's,
        (
            &'static UniversalPosition,
            &'static crate::raytrace::GravitatingCompactObject,
            Option<&'static CelestialBody>,
            Option<&'static Transform>,
            Option<&'static crate::gr::WormholePortal>,
        ),
    >,
    pub gr_field: Option<Res<'w, crate::gr::GravitationalFieldState>>,
    pub eclipse_occluders: Query<
        'w,
        's,
        (
            Entity,
            &'static UniversalPosition,
            &'static CelestialBody,
            Option<&'static super::NavTarget>,
            Option<&'static EarthSurfaceBody>,
        ),
        Without<PrimaryStar>,
    >,
}

/// Dynamically transforms celestial bodies, rings, Sol, corona, and atmospheres under Einstein's
/// Special Relativity (per-pixel ray un-aberration, exact analytical sphere/ellipsoid/ring/atmosphere
/// intersection, and 16-band CIE 1931 wavelength-shifted spectral Doppler & beaming), modulated by
/// the variable canopy visor attenuation filter (Clear / Polarized / Solar Filter):
/// 1. Feeds exact `f64`-computed camera-to-center offsets, altitudes, inverse spin quaternions, and
///    relative rapidity into Sol, Corona, all ~38 planets/moons/ellipsoids, Saturn's Rings, and all
///    5 planetary atmosphere shells
/// 2. Preserves legacy `StandardMaterial` Doppler updates for irregular `.glb` meshes (Phobos/Deimos)
///    and Station Alpha when not rendered by the software BVH mesh ray-tracer
pub fn celestial_optics_system(
    shuttle_query: Query<
        (
            &crate::relativity::RelativisticState,
            &UniversalPosition,
            Option<&Transform>,
            &crate::flight::Shuttle,
        ),
        With<crate::flight::Shuttle>,
    >,
    camera_query: Query<
        (&Transform, &crate::camera::SpaceCamera),
        Without<crate::flight::Shuttle>,
    >,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    visor: Res<CanopyVisorState>,
    atmo_luts: Option<Res<crate::atmosphere::AtmosphereLutBank>>,
    spotlights: ShipSpotlightsParam,
    queries: CelestialOpticsQueries,
    mut mats: OptionalCelestialMaterials,
    mut commands: Commands,
) {
    let Ok((rel_state, shuttle_upos, shuttle_tf_opt, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let c = config
        .as_ref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);
    let (has_camera, cam_pos, cam_fwd, cam_optical_zoom) = camera_query
        .get_single()
        .map(|(tf, cam)| {
            (
                true,
                tf.translation,
                tf.forward().as_vec3(),
                (cam.optical_zoom as f64).max(1.0),
            )
        })
        .unwrap_or((false, Vec3::ZERO, Vec3::NEG_Z, 1.0));
    let shuttle_rot = shuttle_tf_opt.map(|tf| tf.rotation).unwrap_or(Quat::IDENTITY);
    let ship_spots = spotlights.collect(shuttle_rot);

    // Resolve ancestor physical body (entity, pos_hi, pos_lo, proxy Transform, CelestialBody radius, BodyVelocity, EllipsoidRadii)
    let parent_body_q = &queries.parent_body;
    let resolve_ancestor_body = |start_parent: Option<&Parent>| -> (
        Option<Entity>,
        DVec3,
        DVec3,
        Transform,
        Option<f64>,
        DVec3,
        Option<EllipsoidRadii>,
    ) {
        let mut cursor = start_parent.map(|p| p.get());
        for _ in 0..8 {
            let Some(ent) = cursor else {
                break;
            };
            if let Ok((u_opt, res_opt, tf_opt, body_opt, vel_opt, ell_opt, next_p, _kin_opt, _kep_opt)) =
                parent_body_q.get(ent)
            {
                if let Some(u) = u_opt {
                    return (
                        Some(ent),
                        u.0,
                        res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO),
                        tf_opt.copied().unwrap_or(Transform::IDENTITY),
                        body_opt.map(|b| b.physical_radius),
                        vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO),
                        ell_opt.cloned(),
                    );
                }
                cursor = next_p.map(|p| p.get());
            } else {
                break;
            }
        }
        (None, DVec3::ZERO, DVec3::ZERO, Transform::IDENTITY, None, DVec3::ZERO, None)
    };

    // Collect active compact-object Schwarzschild wells once per frame (<= 3 objects, < 0.0001 ms)
    // and observer-frame gravitational sky blueshift `g_obs = 1 / sqrt(1 - r_s / r_obs)`.
    // Also identify the exact same dominant active compact object as `unified_sky_update_system`
    // so curved-geodesic foreground star lensing & flat-space suppression flip atomically on the same frame.
    // Tuple: `(pos, r_s_m, is_black_hole, kerr_spin, has_disk, spin_axis)`
    let mut active_curved_compact: Option<(f64, DVec3, f64, crate::gr::CompactObjectKind)> = None;
    let compact_wells: Vec<(DVec3, f64, bool, f64, bool, DVec3)> = queries
        .compact_sources
        .iter()
        .filter_map(|(u, co, body_opt, tf_opt, wh_opt)| {
            let solid_r = body_opt.map(|b| b.physical_radius).unwrap_or(0.0);
            let raw_rel = crate::coords::relative_pos_compensated(
                u.0,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let raw_dist = raw_rel.length();
            let geom = crate::gr::effective_compact_geometry(co, solid_r, wh_opt, c);
            if crate::gr::is_compact_object_sky_active(raw_dist, co, &geom) {
                let score = raw_dist / geom.bound_r.max(1.0);
                if active_curved_compact.as_ref().map_or(true, |b| score < b.0) {
                    active_curved_compact = Some((
                        score,
                        raw_rel - cam_pos.as_dvec3(),
                        geom.metric_r,
                        geom.effective_kind,
                    ));
                }
            }
            let r_s = co.schwarzschild_radius_m(c);
            if r_s <= 0.0 {
                return None;
            }
            let is_bh = co.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= solid_r;
            let has_disk = co.accretion_outer_m > co.accretion_inner_m && co.accretion_inner_m > 0.0;
            let spin_axis = tf_opt
                .map(|tf| (tf.rotation * Vec3::Y).as_dvec3().normalize_or_zero())
                .filter(|v| v.length_squared() > 0.5)
                .unwrap_or(DVec3::Y);
            Some((u.0, r_s, is_bh, co.kerr_spin, has_disk, spin_axis))
        })
        .collect();
    // Deterministically match `unified_sky_update_system`'s top-2 curved-lensed
    // foreground stars so `sun.wgsl` and `solar_corona.wgsl` suppress double rendering on the exact same frame.
    let mut curved_lensed_stars: [Option<Entity>; 2] = [None; 2];
    if let Some((_, cam_to_bh, bh_metric_r, bh_kind)) = active_curved_compact {
        let mut lensed_candidates: Vec<(f64, Entity)> = Vec::new();
        for (sol_ent, _, _, body_optics, body, upos_opt, body_res_opt, _, _) in queries.sun.iter() {
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(DVec3::ZERO);
            let body_lo = body_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let raw_rel = crate::coords::relative_pos_compensated(
                body_pos,
                shuttle_upos.0,
                shuttle.position_residual - body_lo,
            );
            let cam_to_star = raw_rel - cam_pos.as_dvec3();
            let r_star_m = body.physical_radius.max(1.0);
            if crate::gr::should_lens_foreground_star(
                cam_to_bh,
                bh_metric_r,
                bh_kind,
                cam_to_star,
                r_star_m,
                body_optics.rest_temperature_k,
            ) {
                let eq_ly = compute_star_apparent_hdr(
                    r_star_m,
                    body_optics.rest_temperature_k,
                    cam_to_star.length().max(1.0),
                    visor.mode,
                )
                .eq_dist_ly;
                lensed_candidates.push((eq_ly, sol_ent));
            }
        }
        lensed_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (idx, (_, ent)) in lensed_candidates.into_iter().take(2).enumerate() {
            curved_lensed_stars[idx] = Some(ent);
        }
    }
    let g_obs = queries
        .gr_field
        .as_ref()
        .map(|gf| gf.sky_blueshift_factor.clamp(0.15, 20.0))
        .unwrap_or(1.0);

    // Per-object exact General Relativistic frequency shift ratio `g_emit * g_obs` (1.0 when F5 OFF).
    // Uses authoritative `RelativisticKinematics.grav_redshift_factor` when present (probes, NPC ships)
    // and analytical Schwarzschild `sqrt(1 - r_s / r)` against compact objects otherwise (Star S2, etc.).
    let body_grav_freq_ratio = |body_pos: DVec3,
                                kin_opt: Option<&crate::relativity::RelativisticKinematics>|
     -> f32 {
        if !optics.doppler_enabled {
            return 1.0_f32;
        }
        let g_emit = if let Some(kin) = kin_opt {
            kin.grav_redshift_factor.clamp(1e-4, 1.0)
        } else {
            let mut g = 1.0_f64;
            for &(c_pos, r_s, _, _, _, _) in &compact_wells {
                let r = (body_pos - c_pos).length();
                if r > 1.0 && r < r_s * 1.0e7 {
                    g = g.min((1.0 - r_s / r).max(1e-8).sqrt());
                }
            }
            g
        };
        (g_emit * g_obs).clamp(1e-4, 25.0) as f32
    };

    // Exact foreground Black Hole shadow eclipse cone `(bh_obs_dir.xyz, cos(alpha_shadow))`
    // matched to `unified_sky_common.wgsl`'s RK4 Event Horizon & Kerr frame-dragged shadow,
    // preventing background stars (e.g. Star S2 behind Sagittarius A*) from shining through
    // the depth-less curved-sky Event Horizon.
    let foreground_bh_shadow_cone = |star_dist_m: f64, obs_star_dir: DVec3| -> Vec4 {
        let mut best_cone = Vec4::ZERO;
        let mut best_margin = f64::INFINITY;
        for &(bh_pos, r_s, is_bh, kerr_spin, has_disk, spin_axis) in &compact_wells {
            if !is_bh || r_s <= 0.0 {
                continue;
            }
            let bh_rel = crate::coords::relative_pos_compensated(
                bh_pos,
                shuttle_upos.0,
                shuttle.position_residual,
            ) - cam_pos.as_dvec3();
            let dist_bh = bh_rel.length();
            if dist_bh >= star_dist_m || dist_bh <= r_s * 1.001 {
                continue;
            }
            let bh_dir_raw = bh_rel / dist_bh;
            // Account for Kerr frame-dragging shadow centroid shift along `(bh_dir x spin_axis)`
            // matching `gr_geodesic.wgsl`'s `cross(spin_axis, vel) * 0.45 / r^3` twist.
            let kerr_shift = bh_dir_raw.cross(spin_axis) * (0.35 * kerr_spin * r_s / dist_bh);
            let bh_dir = (bh_dir_raw + kerr_shift).normalize_or_zero();
            // Match `unified_sky_common.wgsl`'s Euclidean RK4 capture shadow + inner disk cavity
            let b_shadow_rs = if has_disk {
                3.05
            } else if kerr_spin.abs() > 0.1 {
                2.75
            } else {
                2.65
            };
            let sin_a = ((b_shadow_rs * r_s) / dist_bh).clamp(0.0, 1.0);
            let alpha_eff = if dist_bh > 1.5 * r_s {
                sin_a.asin()
            } else {
                std::f64::consts::PI - sin_a.asin()
            }
            .clamp(1e-6, std::f64::consts::PI - 1e-4);

            let (bh_obs_dir, bh_obs_alpha) = if optics.aberration_enabled
                && rel_state.rapidity.length_squared() > 1e-18
                && alpha_eff < std::f64::consts::FRAC_PI_2 - 1e-3
            {
                crate::relativity::exact_penrose_bounding_cone(
                    dist_bh * alpha_eff.sin(),
                    dist_bh,
                    bh_dir,
                    rel_state.rapidity,
                )
            } else if optics.aberration_enabled && rel_state.rapidity.length_squared() > 1e-18 {
                (
                    crate::relativity::aberrate_direction_from_rapidity(bh_dir, rel_state.rapidity),
                    alpha_eff,
                )
            } else {
                (bh_dir, alpha_eff)
            };

            let sep = obs_star_dir.dot(bh_obs_dir).clamp(-1.0, 1.0).acos();
            let margin = sep - bh_obs_alpha;
            if margin < 0.25 && margin < best_margin {
                best_margin = margin;
                best_cone = Vec4::new(
                    bh_obs_dir.x as f32,
                    bh_obs_dir.y as f32,
                    bh_obs_dir.z as f32,
                    bh_obs_alpha.cos() as f32,
                );
            }
        }
        best_cone
    };

    // Helper: compute exact 3D relative Lorentz frame (rapidity, Thomas-Wigner rotation, aberration, Doppler).
    // Doppler ALWAYS uses the full instantaneous body velocity; aberration suppresses linear
    // light-time extrapolation for bound Keplerian bodies beyond their orbital radius (e.g. Star S2 at 26.7 kly).
    let body_kinematics = |body_entity: Option<Entity>,
                           body_vel: DVec3,
                           dist_m: f64,
                           use_full_body_frame: bool|
     -> (DVec3, bevy::math::DQuat, Vec3, Vec3, f32, f32) {
        let is_landed = body_entity.is_some() && shuttle.landed_body == body_entity;
        let orbit_a_m = body_entity
            .and_then(|e| parent_body_q.get(e).ok())
            .and_then(|t| t.8)
            .map(|k| k.semi_major_axis);
        let (aber_rel_rapidity, doppler_rel_rapidity, wigner_rot) = if is_landed {
            (DVec3::ZERO, DVec3::ZERO, bevy::math::DQuat::IDENTITY)
        } else {
            let doppler_vel_sub = crate::relativity::subluminal_body_velocity(body_vel, c);
            let doppler_body_rap = crate::relativity::rapidity_from_velocity(doppler_vel_sub, c);
            let doppler_frame = crate::relativity::compose_relative_lorentz_frame(
                rel_state.rapidity,
                doppler_body_rap,
            );

            let aber_vel = crate::relativity::bound_orbit_aberration_velocity(
                body_vel, dist_m, orbit_a_m, c,
            );
            let aber_vel_sub = crate::relativity::subluminal_body_velocity(aber_vel, c);
            let aber_body_rap = crate::relativity::rapidity_from_velocity(aber_vel_sub, c);
            let aber_frame = crate::relativity::compose_relative_lorentz_frame(
                rel_state.rapidity,
                aber_body_rap,
            );
            let wq = if optics.aberration_enabled && use_full_body_frame {
                aber_frame.wigner_rotation
            } else {
                bevy::math::DQuat::IDENTITY
            };
            (aber_frame.rel_rapidity_obs, doppler_frame.rel_rapidity_obs, wq)
        };
        let aber_zeta = aber_rel_rapidity.length();
        let aber_rapidity = if optics.aberration_enabled && aber_zeta > 1e-9 {
            aber_rel_rapidity.as_vec3()
        } else {
            Vec3::ZERO
        };
        let doppler_zeta = doppler_rel_rapidity.length();
        let (flight_dir, doppler_beta, doppler_gamma) =
            if optics.doppler_enabled && doppler_zeta > 1e-9 {
                let dir = (doppler_rel_rapidity / doppler_zeta).as_vec3();
                let beta = doppler_zeta.tanh() as f32;
                let gamma = doppler_zeta.cosh() as f32;
                (dir, beta, gamma)
            } else {
                (Vec3::NEG_Z, 0.0_f32, 1.0_f32)
            };
        (
            aber_rel_rapidity,
            wigner_rot,
            aber_rapidity,
            flight_dir,
            doppler_beta,
            doppler_gamma,
        )
    };

    let has_doppler = optics.doppler_enabled && rel_state.rapidity.length_squared() > 1e-10;

    let visor_mode_f32 = match visor.mode {
        CanopyVisorMode::Clear => 0.0_f32,
        CanopyVisorMode::Polarized => 1.0_f32,
        CanopyVisorMode::SolarFilter => 2.0_f32,
    };
    let planet_visor_tint = match visor.mode {
        CanopyVisorMode::Clear => 1.0_f32,
        CanopyVisorMode::Polarized => 0.85_f32,
        CanopyVisorMode::SolarFilter => 0.50_f32,
    };

    // Build lightweight physical occluder list once per frame (~40 bodies) for:
    // (a) Per-pixel Bruneton/Hillaire atmospheric sunset/sunrise reddening on Sol & Corona
    // (b) Per-pixel analytical celestial-to-celestial eclipse shadows (Blood Moon, Jovian transits, etc.)
    let all_occluders: Vec<crate::lighting::SolarOccluderBody<'_>> = queries
        .eclipse_occluders
        .iter()
        .map(|(ent, upos, body, nav_opt, earth_opt)| {
            let atmo = if earth_opt.is_some() {
                atmo_luts.as_deref().map(|b| &b.terra)
            } else {
                nav_opt.and_then(|n| crate::lighting::lookup_body_atmosphere(atmo_luts.as_deref(), &n.name))
            };
            crate::lighting::SolarOccluderBody {
                entity: ent,
                position: upos.0,
                radius_m: body.physical_radius,
                atmosphere: atmo,
                ring: None,
                ellipsoid: None,
                black_hole_rs_m: 0.0,
            }
        })
        .collect();

    // Find foreground atmospheric planet along the camera -> Sol ray (if any)
    let cam_world_upos = shuttle_upos.0 + cam_pos.as_dvec3();
    let sol_fg_atmo = crate::lighting::find_foreground_solar_atmosphere(
        cam_world_upos,
        DVec3::ZERO,
        &all_occluders,
    );
    let (sol_atmo_cam_rel_h, sol_atmo_unit_dist, sol_atmo_radii_active, sol_atmo_lut_handle) =
        if let Some(occ) = sol_fg_atmo {
            if let Some(atmo) = occ.atmosphere {
                let ro_atmo_f64 = cam_pos.as_dvec3() - (occ.position - shuttle_upos.0);
                let dist_atmo_f64 = ro_atmo_f64.length().max(1.0);
                let r_p_f64 = atmo.profile.planet_radius_m;
                let r_a_f64 = r_p_f64 + atmo.profile.atmosphere_height_m;
                let h_p_f64 = dist_atmo_f64 - r_p_f64;
                let c_u_f64 = (-ro_atmo_f64) / dist_atmo_f64;
                (
                    Vec4::new(
                        ro_atmo_f64.x as f32,
                        ro_atmo_f64.y as f32,
                        ro_atmo_f64.z as f32,
                        h_p_f64 as f32,
                    ),
                    Vec4::new(
                        c_u_f64.x as f32,
                        c_u_f64.y as f32,
                        c_u_f64.z as f32,
                        dist_atmo_f64 as f32,
                    ),
                    Vec4::new(r_p_f64 as f32, r_a_f64 as f32, 1.0_f32, 0.0_f32),
                    Some(atmo.transmittance_lut.clone()),
                )
            } else {
                (Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, None)
            }
        } else {
            (Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, None)
        };

    // 1. Update Star Photospheres (Sol & Star S2) per-pixel relativistic ray-traced GPU shader (`sun.wgsl`)
    if let Some(ref mut sun_mats) = mats.sun {
        for (
            sol_ent,
            sol_tf_opt,
            mat_handle,
            body_optics,
            body,
            upos_opt,
            body_res_opt,
            vel_opt,
            kin_opt,
        ) in queries.sun.iter()
        {
            if sun_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            let is_curved_lensed = curved_lensed_stars.contains(&Some(sol_ent));
            let sol_tf = sol_tf_opt.copied().unwrap_or(Transform::IDENTITY);
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(DVec3::ZERO);
            let body_lo = body_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let is_landed = shuttle.landed_body == Some(sol_ent);
            let use_full_body_frame = kin_opt.is_some();

            let r_sol_f64 = body.physical_radius.max(1.0);
            let raw_rel = crate::coords::relative_pos_compensated(
                body_pos,
                shuttle_upos.0,
                shuttle.position_residual - body_lo,
            );
            let ro_f64 = cam_pos.as_dvec3() - raw_rel;
            let cam_dist_f64 = ro_f64.length().max(1.0);
            let (rel_rapidity, wigner_rot, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(Some(sol_ent), body_vel, cam_dist_f64, use_full_body_frame);
            let (ro_body_f64, eff_body_beta, eff_body_gamma) =
                if optics.aberration_enabled && !is_landed {
                    crate::relativity::body_rest_frame_spatial_offset(
                        ro_f64,
                        body_vel,
                        use_full_body_frame,
                        c,
                    )
                } else {
                    (ro_f64, DVec3::ZERO, 1.0)
                };
            let cam_dist_body_f64 = ro_body_f64.length().max(1.0);
            let h_sol_f64 = cam_dist_body_f64 - r_sol_f64;
            let c_unit_f64 = (-ro_body_f64) / cam_dist_body_f64;
            let grav_freq_ratio = body_grav_freq_ratio(body_pos, kin_opt);

            let apparent = compute_star_apparent_hdr(
                r_sol_f64,
                body_optics.rest_temperature_k,
                cam_dist_f64,
                visor.mode,
            );
            let star_psf_rad = 0.00145_f32;
            let far_glare_strength = apparent.far_glare_strength;
            let effective_base = apparent.effective_base;

            let c_unit_pre_wigner = (wigner_rot.inverse() * c_unit_f64).normalize_or_zero();
            let (obs_center_dir, alpha_prime_sol) =
                if optics.aberration_enabled && rel_rapidity.length_squared() > 1e-18 && h_sol_f64 > 0.0 {
                    crate::relativity::exact_penrose_bounding_cone(
                        r_sol_f64,
                        cam_dist_body_f64,
                        c_unit_pre_wigner,
                        rel_rapidity,
                    )
                } else {
                    (c_unit_pre_wigner, (r_sol_f64 / cam_dist_body_f64).clamp(0.0, 0.999_999).asin())
                };

            let inside_proxy = if (cam_pos - sol_tf.translation).length() < sol_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };
            let inv_rot = sol_tf.rotation.inverse().normalize();
            let wigner_f32 = wigner_rot.as_quat().normalize();

            let new_u = SolarUniformData {
                hdr_color: Vec4::new(
                    effective_base.red,
                    effective_base.green,
                    effective_base.blue,
                    visor_mode_f32,
                ),
                sol_radii_and_psf: Vec4::new(
                    r_sol_f64 as f32,
                    alpha_prime_sol as f32,
                    body_optics.rest_temperature_k,
                    star_psf_rad,
                ),
                cam_rel_center_and_h: Vec4::new(
                    ro_body_f64.x as f32,
                    ro_body_f64.y as f32,
                    ro_body_f64.z as f32,
                    h_sol_f64 as f32,
                ),
                center_unit_and_dist: Vec4::new(
                    c_unit_f64.x as f32,
                    c_unit_f64.y as f32,
                    c_unit_f64.z as f32,
                    cam_dist_body_f64 as f32,
                ),
                inv_rot_quat: Vec4::new(inv_rot.x, inv_rot.y, inv_rot.z, inv_rot.w),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                obs_center_and_gamma: Vec4::new(
                    obs_center_dir.x as f32,
                    obs_center_dir.y as f32,
                    obs_center_dir.z as f32,
                    doppler_gamma,
                ),
                atmo_cam_rel_and_h: sol_atmo_cam_rel_h,
                atmo_unit_and_dist: sol_atmo_unit_dist,
                atmo_radii_and_active: Vec4::new(
                    sol_atmo_radii_active.x,
                    sol_atmo_radii_active.y,
                    sol_atmo_radii_active.z,
                    far_glare_strength,
                ),
                wigner_quat: Vec4::new(wigner_f32.x, wigner_f32.y, wigner_f32.z, wigner_f32.w),
                body_beta_and_gamma: Vec4::new(
                    eff_body_beta.x as f32,
                    eff_body_beta.y as f32,
                    eff_body_beta.z as f32,
                    eff_body_gamma as f32,
                ),
                rel_gr_params: Vec4::new(
                    grav_freq_ratio,
                    0.0,
                    0.0,
                    if is_curved_lensed { 1.0 } else { 0.0 },
                ),
                bh_shadow_dir_and_cos: foreground_bh_shadow_cone(cam_dist_f64, obs_center_dir),
            };
            if let Some(ref lut_h) = sol_atmo_lut_handle {
                if sun_mats.get(&mat_handle.0).map_or(false, |m| m.atmo_transmittance_lut != *lut_h) {
                    if let Some(m) = sun_mats.get_mut(&mat_handle.0) {
                        m.atmo_transmittance_lut = lut_h.clone();
                    }
                }
            }
            crate::raytrace::update_material_uniform_if_changed(
                sun_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 2. Update Star Volumetric Coronas (Sol & Star S2) per-pixel relativistic ray-traced GPU shader (`solar_corona.wgsl`)
    if let Some(ref mut corona_mats) = mats.corona {
        let base_sol_corona = sol_corona_visor_base_hdr(visor.mode);
        for (corona_ent, mat_handle, body_optics, upos_opt, parent_opt, vis_opt) in queries.corona.iter() {
            if corona_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            let (parent_ent, ancestor_pos, parent_lo, parent_tf, parent_r_opt, parent_vel, _) =
                resolve_ancestor_body(parent_opt);
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(ancestor_pos);
            let r_sol_f64 = parent_r_opt.unwrap_or(696_340_000.0).max(1.0);
            let r_corona_f64 = r_sol_f64 * (SOLAR_CORONA_SCALE as f64);

            let raw_rel = crate::coords::relative_pos_compensated_pair(
                body_pos,
                parent_lo,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let ro_f64 = cam_pos.as_dvec3() - raw_rel;
            let cam_dist_f64 = ro_f64.length().max(1.0);

            let is_curved_lensed =
                parent_ent.is_some() && curved_lensed_stars.contains(&parent_ent);
            let apparent = compute_star_apparent_hdr(
                r_sol_f64,
                body_optics.rest_temperature_k,
                cam_dist_f64,
                visor.mode,
            );
            let corona_strength = if is_curved_lensed {
                0.0_f32
            } else {
                apparent.corona_strength
            };
            if corona_strength <= 0.001 {
                crate::raytrace::update_material_uniform_if_changed(
                    corona_mats,
                    &mat_handle.0,
                    SolarCoronaUniformData {
                        hdr_color: Vec4::ZERO,
                        doppler_params: Vec4::new(1.0, visor_mode_f32, 1.0, if is_curved_lensed { 1.0 } else { 0.0 }),
                        ..default()
                    },
                    |m| &m.uniform_data,
                    |m, u| m.uniform_data = u,
                );
                if let Some(vis) = vis_opt {
                    if *vis != Visibility::Hidden {
                        commands.entity(corona_ent).insert(Visibility::Hidden);
                    }
                }
                continue;
            }
            if let Some(vis) = vis_opt {
                if *vis != Visibility::Inherited {
                    commands.entity(corona_ent).insert(Visibility::Inherited);
                }
            }

            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                parent_tf.translation,
                parent_tf.scale.x,
            ) {
                continue;
            }

            let parent_kin_opt = parent_ent
                .and_then(|e| parent_body_q.get(e).ok())
                .and_then(|t| t.7);
            let use_full_body_frame = parent_kin_opt.is_some();
            let (rel_rapidity, wigner_rot, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(parent_ent, parent_vel, cam_dist_f64, use_full_body_frame);
            let corona_grav_ratio = body_grav_freq_ratio(body_pos, parent_kin_opt);
            let is_landed = parent_ent.is_some() && shuttle.landed_body == parent_ent;
            let raw_star_dist_f64 = cam_dist_f64;
            let (ro_f64, eff_body_beta, eff_body_gamma) = if optics.aberration_enabled && !is_landed {
                crate::relativity::body_rest_frame_spatial_offset(
                    ro_f64,
                    parent_vel,
                    use_full_body_frame,
                    c,
                )
            } else {
                (ro_f64, DVec3::ZERO, 1.0)
            };
            let cam_dist_f64 = ro_f64.length().max(1.0);
            let wigner_f32 = wigner_rot.as_quat().normalize();

            let h_sol_f64 = cam_dist_f64 - r_sol_f64;
            let h_corona_f64 = cam_dist_f64 - r_corona_f64;
            let c_unit_f64 = (-ro_f64) / cam_dist_f64;
            let c_unit_pre_wigner = (wigner_rot.inverse() * c_unit_f64).normalize_or_zero();
            let obs_corona_dir = if optics.aberration_enabled && rel_rapidity.length_squared() > 1e-18 {
                crate::relativity::aberrate_direction_from_rapidity(c_unit_pre_wigner, rel_rapidity)
            } else {
                c_unit_pre_wigner
            };
            let bh_shadow_cone = foreground_bh_shadow_cone(raw_star_dist_f64, obs_corona_dir);
            let inside_proxy = if (cam_pos - parent_tf.translation).length() < parent_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            // Preserve calibrated warm-white corona for Sol; tint hot B0V stars (Star S2, 28,500 K)
            // with their real CIE 1931 Planckian sapphire-blue-white corona glow.
            let base = if body_optics.rest_temperature_k > 8_000.0
                && visor.mode != CanopyVisorMode::SolarFilter
            {
                let bb = crate::relativity::blackbody_temperature_to_linear_rgb(
                    body_optics.rest_temperature_k,
                );
                let peak = base_sol_corona
                    .red
                    .max(base_sol_corona.green)
                    .max(base_sol_corona.blue)
                    * 1.35;
                LinearRgba::new(bb.red * peak, bb.green * peak, bb.blue * peak, base_sol_corona.alpha)
            } else {
                base_sol_corona
            };

            let is_primary_sol = body_pos.length_squared() < 1.0e24;
            let (cor_atmo_cam, cor_atmo_unit, cor_atmo_radii) = if is_primary_sol {
                (sol_atmo_cam_rel_h, sol_atmo_unit_dist, sol_atmo_radii_active)
            } else {
                (Vec4::ZERO, Vec4::ZERO, Vec4::ZERO)
            };

            let new_u = SolarCoronaUniformData {
                hdr_color: Vec4::new(base.red, base.green, base.blue, corona_strength),
                corona_radii_and_temp: Vec4::new(
                    r_sol_f64 as f32,
                    r_corona_f64 as f32,
                    h_corona_f64 as f32,
                    body_optics.rest_temperature_k,
                ),
                cam_rel_center_and_h: Vec4::new(
                    ro_f64.x as f32,
                    ro_f64.y as f32,
                    ro_f64.z as f32,
                    h_sol_f64 as f32,
                ),
                center_unit_and_dist: Vec4::new(
                    c_unit_f64.x as f32,
                    c_unit_f64.y as f32,
                    c_unit_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(doppler_gamma, visor_mode_f32, corona_grav_ratio, 0.0),
                atmo_cam_rel_and_h: cor_atmo_cam,
                atmo_unit_and_dist: cor_atmo_unit,
                atmo_radii_and_active: cor_atmo_radii,
                wigner_quat: Vec4::new(wigner_f32.x, wigner_f32.y, wigner_f32.z, wigner_f32.w),
                body_beta_and_gamma: Vec4::new(
                    eff_body_beta.x as f32,
                    eff_body_beta.y as f32,
                    eff_body_beta.z as f32,
                    eff_body_gamma as f32,
                ),
                bh_shadow_dir_and_cos: bh_shadow_cone,
            };
            if let Some(ref lut_h) = sol_atmo_lut_handle {
                if corona_mats.get(&mat_handle.0).map_or(false, |m| m.atmo_transmittance_lut != *lut_h) {
                    if let Some(m) = corona_mats.get_mut(&mat_handle.0) {
                        m.atmo_transmittance_lut = lut_h.clone();
                    }
                }
            }
            crate::raytrace::update_material_uniform_if_changed(
                corona_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 3. Update All Per-Pixel Relativistic Ray-Traced Planets, Moons & Triaxial Ellipsoids (`assets/shaders/planet_raytrace.wgsl`)
    if let Some(ref mut planet_mats) = mats.planet {
        for (
            entity,
            upos,
            res_opt,
            tf_opt,
            body,
            vel_opt,
            ellipsoid_opt,
            axial_opt,
            mat_handle,
            body_optics,
            nav_opt,
            kin_opt,
        ) in queries.planet.iter()
        {
            let body_tf = tf_opt.copied().unwrap_or(Transform::IDENTITY);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                body_tf.translation,
                body_tf.scale.x,
            ) {
                continue;
            }
            let Some(existing) = planet_mats.get(&mat_handle.0) else {
                continue;
            };
            let roughness = existing.uniform_data.base_color_and_roughness.w;
            let ambient_floor = existing.uniform_data.doppler_params.w;
            let mut ring_shadow_params = existing.uniform_data.ring_shadow_params;

            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let body_lo = res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let is_landed = shuttle.landed_body == Some(entity);
            let use_full_body_frame = kin_opt.is_some();

            let raw_rel = crate::coords::relative_pos_compensated_pair(
                upos.0,
                body_lo,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let raw_dist_m = raw_rel.length().max(1.0);
            let (rel_rapidity, wigner_rot, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(Some(entity), body_vel, raw_dist_m, use_full_body_frame);
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                body.physical_radius,
                raw_dist,
                raw_dir,
                body_tf.rotation,
                ellipsoid_opt,
                is_landed,
            );
            let true_rel = raw_rel + belly_shift;
            let ro_f64 = cam_pos.as_dvec3() - true_rel;
            let (ro_body_f64, eff_body_beta, eff_body_gamma) =
                if optics.aberration_enabled && !is_landed {
                    crate::relativity::body_rest_frame_spatial_offset(
                        ro_f64,
                        body_vel,
                        use_full_body_frame,
                        c,
                    )
                } else {
                    (ro_f64, DVec3::ZERO, 1.0)
                };

            // Body-local scaled ellipsoid coordinates in f64 (handles BOTH spheres & triaxial ellipsoids
            // like Haumea, Methone, Proteus with millimeter precision from 0.01 m to 100 AU+)
            let radii_f64 = ellipsoid_opt
                .map(|e| e.radii)
                .unwrap_or(DVec3::splat(body.physical_radius));
            let r_ref_f64 = radii_f64.max_element().max(1.0);
            let inv_scale_f64 = DVec3::splat(r_ref_f64) / radii_f64.max(DVec3::splat(1.0));
            let rot_q = body_tf.rotation.normalize();
            let inv_rot_q = rot_q.inverse().normalize();
            let inv_rot_f64 = inv_rot_q.as_dquat();
            let o_s_f64 = (inv_rot_f64 * ro_body_f64) * inv_scale_f64;
            let o_s_len_f64 = o_s_f64.length().max(1.0);
            let h_s_f64 = o_s_len_f64 - r_ref_f64;
            let c_s_unit_f64 = (-o_s_f64) / o_s_len_f64;
            let grav_freq_ratio = body_grav_freq_ratio(upos.0, kin_opt);
            let wigner_f32 = wigner_rot.as_quat().normalize();

            // Lorentz-invariant rest-frame sunlight direction & proximity-scaled solar illuminance
            let to_sol_rest = (-upos.0).normalize_or_zero();
            let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
                Vec3::NEG_X
            } else {
                to_sol_rest.as_vec3()
            };
            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                upos.0.length() / ASTRONOMICAL_UNIT,
            );

            let inside_proxy = if (cam_pos - body_tf.translation).length() < body_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            // Preserve per-planet roughness, starlight ambient floor, and optional host-planet ring shadow,
            // and feed exact Terrell-Penrose retarded-time spin rate `omega / c` into ring_shadow_params.w.
            let omega_over_c = axial_opt
                .map(|a| (a.speed_rad_per_sec as f64 / c.max(1.0)) as f32)
                .unwrap_or(0.0);
            ring_shadow_params.w = omega_over_c;

            // Feed ship spotlights dynamically up to their true active range (e.g. 45 km Flood,
            // 8,000+ km orbital High Beam on Luna, up to 2.5M km on gas giants) while skipping
            // out-of-range worlds cleanly with zero f32 overflow at interstellar distances.
            // Use true unscaled geometric altitude (NOT ellipsoid-stretched `h_s_f64`, which inflates
            // altitude by 2.26x over Haumea's flattened 513 km poles).
            let max_spot_alt = (ship_spots.max_range_m as f64) * 1.15;
            let true_spot_alt_f64 = if let Some(ell) = ellipsoid_opt {
                let ro_len = ro_body_f64.length();
                let local_cam_dir = if ro_len > 1e-6 {
                    (inv_rot_f64 * (ro_body_f64 / ro_len)).normalize()
                } else {
                    DVec3::Y
                };
                (ro_len - ell.surface_radius_in_local_dir(local_cam_dir)).max(0.0)
            } else {
                h_s_f64.max(0.0)
            };
            let spots = if ship_spots.max_range_m > 0.0 && true_spot_alt_f64 < max_spot_alt {
                ship_spots
            } else {
                ShipSpotlightsUniforms::ZERO
            };

            let planet_occs = crate::lighting::find_body_eclipse_occluders(
                entity,
                upos.0,
                body.physical_radius,
                DVec3::ZERO,
                &all_occluders,
            );
            let c_world_unit_f64 = (-ro_body_f64) / ro_body_f64.length().max(1.0);
            let planet_pole_delta = crate::relativity::compute_boost_pole_delta(
                c_world_unit_f64,
                wigner_rot,
                rel_rapidity,
                optics.aberration_enabled && !is_landed,
            );
            let new_u = PlanetRaytraceUniformData {
                sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, sun_scale),
                base_color_and_roughness: Vec4::new(
                    body_optics.base_color.red,
                    body_optics.base_color.green,
                    body_optics.base_color.blue,
                    roughness,
                ),
                radii_ref_and_inv_scale: Vec4::new(
                    r_ref_f64 as f32,
                    inv_scale_f64.x as f32,
                    inv_scale_f64.y as f32,
                    inv_scale_f64.z as f32,
                ),
                cam_local_scaled_and_h: Vec4::new(
                    o_s_f64.x as f32,
                    o_s_f64.y as f32,
                    o_s_f64.z as f32,
                    h_s_f64 as f32,
                ),
                center_unit_scaled_and_dist: Vec4::new(
                    c_s_unit_f64.x as f32,
                    c_s_unit_f64.y as f32,
                    c_s_unit_f64.z as f32,
                    o_s_len_f64 as f32,
                ),
                inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
                rot_quat: Vec4::new(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(
                    doppler_gamma,
                    body_optics.rest_temperature_k,
                    planet_visor_tint,
                    ambient_floor,
                ),
                ring_shadow_params,
                bow_spot_pos_inv_range_sq: spots.bow_pos_inv_range_sq,
                bow_spot_dir_cos_outer: spots.bow_dir_cos_outer,
                bow_spot_power_cos_inner: spots.bow_power_cos_inner,
                belly_spot_pos_inv_range_sq: spots.belly_pos_inv_range_sq,
                belly_spot_dir_cos_outer: spots.belly_dir_cos_outer,
                belly_spot_power_cos_inner: spots.belly_power_cos_inner,
                eclipse_occ0_rel_and_r: planet_occs[0].rel_and_radius,
                eclipse_occ0_params: planet_occs[0].params,
                eclipse_occ1_rel_and_r: planet_occs[1].rel_and_radius,
                eclipse_occ1_params: planet_occs[1].params,
                thermal_profile: surface_thermal_profile_for_body(
                    nav_opt.map(|n| n.name),
                    body_optics.rest_temperature_k,
                ),
                wigner_quat: Vec4::new(wigner_f32.x, wigner_f32.y, wigner_f32.z, wigner_f32.w),
                body_beta_and_gamma: Vec4::new(
                    eff_body_beta.x as f32,
                    eff_body_beta.y as f32,
                    eff_body_beta.z as f32,
                    eff_body_gamma as f32,
                ),
                rel_gr_params: Vec4::new(grav_freq_ratio, 0.0, 0.0, 0.0),
                center_delta_and_pole: planet_pole_delta,
                engine_light_pos_inv_range_sq: spots.engine_pos_inv_range_sq,
                engine_light_axis_and_len: spots.engine_axis_and_len,
                engine_light_right_and_sep: spots.engine_right_and_sep,
                engine_light_power_and_pad: if spots.engine_range_m > 0.0
                    && true_spot_alt_f64 < (spots.engine_range_m as f64) * 1.15
                {
                    spots.engine_power_and_pad
                } else {
                    Vec4::ZERO
                },
            };
            crate::raytrace::update_material_uniform_if_changed(
                planet_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 3b. Update Software-BVH Ray-Traced Irregular 3D Meshes (`assets/shaders/bvh_mesh_raytrace.wgsl` — Phobos & Deimos)
    if let Some(ref mut bvh_mats) = mats.bvh {
        for (
            entity,
            upos,
            res_opt,
            tf_opt,
            body,
            vel_opt,
            ellipsoid_opt,
            axial_opt,
            bvh_body,
            mat_handle,
            body_optics,
            nav_opt,
            kin_opt,
        ) in queries.bvh.iter()
        {
            let body_tf = tf_opt.copied().unwrap_or(Transform::IDENTITY);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                body_tf.translation,
                body_tf.scale.x,
            ) {
                continue;
            }
            let Some(existing) = bvh_mats.get(&mat_handle.0) else {
                continue;
            };
            let roughness = existing.uniform_data.base_color_and_roughness.w;
            let ambient_floor = existing.uniform_data.doppler_params.w;
            let shadow_strength = existing.uniform_data.retarded_and_flags.w;

            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let body_lo = res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let is_landed = shuttle.landed_body == Some(entity);
            let use_full_body_frame = kin_opt.is_some();

            let raw_rel = crate::coords::relative_pos_compensated_pair(
                upos.0,
                body_lo,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let raw_dist_m = raw_rel.length().max(1.0);
            let (_rel_rapidity, wigner_rot, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(Some(entity), body_vel, raw_dist_m, use_full_body_frame);
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                body.physical_radius,
                raw_dist,
                raw_dir,
                body_tf.rotation,
                ellipsoid_opt,
                is_landed,
            );
            let true_rel = raw_rel + belly_shift;
            let ro_f64 = cam_pos.as_dvec3() - true_rel;
            let (ro_body_f64, eff_body_beta, eff_body_gamma) =
                if optics.aberration_enabled && !is_landed {
                    crate::relativity::body_rest_frame_spatial_offset(
                        ro_f64,
                        body_vel,
                        use_full_body_frame,
                        c,
                    )
                } else {
                    (ro_f64, DVec3::ZERO, 1.0)
                };
            let cam_dist_f64 = ro_body_f64.length().max(1.0);

            let rot_q = body_tf.rotation.normalize();
            let inv_rot_q = rot_q.inverse().normalize();
            let inv_rot_f64 = inv_rot_q.as_dquat();
            let ro_local_f64 = inv_rot_f64 * ro_body_f64;
            let c_unit_local_f64 = (-ro_local_f64) / cam_dist_f64;
            let grav_freq_ratio = body_grav_freq_ratio(upos.0, kin_opt);
            let wigner_f32 = wigner_rot.as_quat().normalize();

            let to_sol_rest = (-upos.0).normalize_or_zero();
            let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
                Vec3::NEG_X
            } else {
                to_sol_rest.as_vec3()
            };
            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                upos.0.length() / ASTRONOMICAL_UNIT,
            );
            let inside_proxy = if (cam_pos - body_tf.translation).length() < body_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            let r_bound_f64 = bvh_body.bounding_radius_m.max(body.physical_radius);
            let h_approx = (cam_dist_f64 - r_bound_f64).max(0.0);
            let max_spot_alt = (ship_spots.max_range_m as f64) * 1.15;
            let spots = if ship_spots.max_range_m > 0.0 && h_approx < max_spot_alt {
                ship_spots
            } else {
                ShipSpotlightsUniforms::ZERO
            };

            let omega_over_c = axial_opt
                .map(|a| (a.speed_rad_per_sec as f64 / c.max(1.0)) as f32)
                .unwrap_or(0.0);

            let bvh_occs = crate::lighting::find_body_eclipse_occluders(
                entity,
                upos.0,
                body.physical_radius,
                DVec3::ZERO,
                &all_occluders,
            );
            let new_u = crate::bvh::BvhRaytraceUniformData {
                sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, sun_scale),
                base_color_and_roughness: Vec4::new(
                    body_optics.base_color.red,
                    body_optics.base_color.green,
                    body_optics.base_color.blue,
                    roughness,
                ),
                cam_local_and_dist: Vec4::new(
                    ro_local_f64.x as f32,
                    ro_local_f64.y as f32,
                    ro_local_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                center_unit_local_and_bound: Vec4::new(
                    c_unit_local_f64.x as f32,
                    c_unit_local_f64.y as f32,
                    c_unit_local_f64.z as f32,
                    r_bound_f64 as f32,
                ),
                inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
                rot_quat: Vec4::new(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(
                    doppler_gamma,
                    body_optics.rest_temperature_k,
                    planet_visor_tint,
                    ambient_floor,
                ),
                retarded_and_flags: Vec4::new(
                    omega_over_c,
                    h_approx as f32,
                    if bvh_body.has_texture { 1.0 } else { 0.0 },
                    shadow_strength,
                ),
                bow_spot_pos_inv_range_sq: spots.bow_pos_inv_range_sq,
                bow_spot_dir_cos_outer: spots.bow_dir_cos_outer,
                bow_spot_power_cos_inner: spots.bow_power_cos_inner,
                belly_spot_pos_inv_range_sq: spots.belly_pos_inv_range_sq,
                belly_spot_dir_cos_outer: spots.belly_dir_cos_outer,
                belly_spot_power_cos_inner: spots.belly_power_cos_inner,
                eclipse_occ0_rel_and_r: bvh_occs[0].rel_and_radius,
                eclipse_occ0_params: bvh_occs[0].params,
                eclipse_occ1_rel_and_r: bvh_occs[1].rel_and_radius,
                eclipse_occ1_params: bvh_occs[1].params,
                thermal_profile: surface_thermal_profile_for_body(
                    nav_opt.map(|n| n.name),
                    body_optics.rest_temperature_k,
                ),
                wigner_quat: Vec4::new(wigner_f32.x, wigner_f32.y, wigner_f32.z, wigner_f32.w),
                body_beta_and_gamma: Vec4::new(
                    eff_body_beta.x as f32,
                    eff_body_beta.y as f32,
                    eff_body_beta.z as f32,
                    eff_body_gamma as f32,
                ),
                rel_gr_params: Vec4::new(grav_freq_ratio, 0.0, 0.0, 0.0),
                engine_light_pos_inv_range_sq: spots.engine_pos_inv_range_sq,
                engine_light_axis_and_len: spots.engine_axis_and_len,
                engine_light_right_and_sep: spots.engine_right_and_sep,
                engine_light_power_and_pad: if spots.engine_range_m > 0.0
                    && h_approx < (spots.engine_range_m as f64) * 1.15
                {
                    spots.engine_power_and_pad
                } else {
                    Vec4::ZERO
                },
            };
            crate::raytrace::update_material_uniform_if_changed(
                bvh_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 4. Update Per-Pixel Relativistic Ray-Traced Planetary Rings (`assets/shaders/planet_ring.wgsl`)
    if let Some(ref mut ring_mats) = mats.ring {
        for (mat_handle, ring_cfg, body_optics, parent_opt) in queries.ring.iter() {
            let Some(existing) = ring_mats.get(&mat_handle.0) else {
                continue;
            };
            let ring_style = existing.uniform_data.doppler_params.z;
            let (parent_ent, p_upos, p_lo, p_tf, p_r_opt, p_vel, p_ell_opt) =
                resolve_ancestor_body(parent_opt);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                p_tf.translation,
                p_tf.scale.x,
            ) {
                continue;
            }
            let r_planet_f64 = p_r_opt.unwrap_or(58_232_000.0).max(1.0);
            let r_inner_f64 = r_planet_f64 * (ring_cfg.inner_mult as f64);
            let r_outer_f64 = r_planet_f64 * (ring_cfg.outer_mult as f64);

            let is_landed = parent_ent.is_some() && shuttle.landed_body == parent_ent;
            let use_full_body_frame = parent_ent
                .and_then(|e| parent_body_q.get(e).ok())
                .and_then(|t| t.7)
                .is_some();
            let raw_rel = crate::coords::relative_pos_compensated_pair(
                p_upos,
                p_lo,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let raw_dist_m = raw_rel.length().max(1.0);
            let (_rel_rapidity, wigner_rot, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(parent_ent, p_vel, raw_dist_m, use_full_body_frame);
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                r_planet_f64,
                raw_dist,
                raw_dir,
                p_tf.rotation,
                p_ell_opt.as_ref(),
                is_landed,
            );
            let ro_univ = cam_pos.as_dvec3() - (raw_rel + belly_shift);
            let (ro_f64, eff_body_beta, eff_body_gamma) = if optics.aberration_enabled && !is_landed {
                crate::relativity::body_rest_frame_spatial_offset(
                    ro_univ,
                    p_vel,
                    use_full_body_frame,
                    c,
                )
            } else {
                (ro_univ, DVec3::ZERO, 1.0)
            };
            let cam_dist_f64 = ro_f64.length().max(1.0);
            let wigner_f32 = wigner_rot.as_quat().normalize();

            let inv_rot_q = p_tf.rotation.inverse().normalize();
            let inv_rot_f64 = inv_rot_q.as_dquat();
            let ro_local_f64 = inv_rot_f64 * ro_f64;
            let c_unit_local_f64 = (-ro_local_f64) / cam_dist_f64;

            let to_sol_rest = (-p_upos).normalize_or_zero();
            let sun_dir_f64 = if to_sol_rest.length_squared() < 1e-12 {
                DVec3::NEG_X
            } else {
                to_sol_rest
            };
            let sun_dir_local_f64 = (inv_rot_f64 * sun_dir_f64).normalize_or_zero();
            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                p_upos.length() / ASTRONOMICAL_UNIT,
            );
            let inside_proxy = if (cam_pos - p_tf.translation).length() < p_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            let ell_inv = p_ell_opt
                .map(|e| (DVec3::splat(r_planet_f64) / e.radii.max(DVec3::splat(1.0))).as_vec3())
                .unwrap_or(Vec3::ONE);

            let new_u = PlanetRingUniformData {
                sun_dir_and_intensity: Vec4::new(
                    sun_dir_f64.x as f32,
                    sun_dir_f64.y as f32,
                    sun_dir_f64.z as f32,
                    sun_scale,
                ),
                radii_and_planet_r: Vec4::new(
                    r_inner_f64 as f32,
                    r_outer_f64 as f32,
                    r_planet_f64 as f32,
                    body_optics.base_color.alpha,
                ),
                cam_local_and_dist: Vec4::new(
                    ro_local_f64.x as f32,
                    ro_local_f64.y as f32,
                    ro_local_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                center_unit_local_and_inside: Vec4::new(
                    c_unit_local_f64.x as f32,
                    c_unit_local_f64.y as f32,
                    c_unit_local_f64.z as f32,
                    inside_proxy,
                ),
                inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
                aber_rapidity_and_beta: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    doppler_beta,
                ),
                flight_dir_and_gamma: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_gamma,
                ),
                doppler_params: Vec4::new(
                    body_optics.rest_temperature_k,
                    planet_visor_tint,
                    ring_style,
                    0.0,
                ),
                sun_dir_local_and_pad: Vec4::new(
                    sun_dir_local_f64.x as f32,
                    sun_dir_local_f64.y as f32,
                    sun_dir_local_f64.z as f32,
                    0.0,
                ),
                ellipsoid_inv_scale_and_pad: ell_inv.extend(0.0),
                wigner_quat: Vec4::new(wigner_f32.x, wigner_f32.y, wigner_f32.z, wigner_f32.w),
                body_beta_and_gamma: Vec4::new(
                    eff_body_beta.x as f32,
                    eff_body_beta.y as f32,
                    eff_body_beta.z as f32,
                    eff_body_gamma as f32,
                ),
            };
            crate::raytrace::update_material_uniform_if_changed(
                ring_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 5. Update Per-Pixel Relativistic Ray-Traced Planetary Atmosphere Shells (`assets/shaders/atmosphere.wgsl`)
    if let Some(ref mut atmo_mats) = mats.atmosphere {
        for (atmo_ent, mat_handle, atmo_cfg, body_optics, upos_opt, parent_opt, vis_opt) in
            queries.atmo.iter()
        {
            if atmo_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            let (parent_ent, ancestor_pos, ancestor_lo, p_tf, p_r_opt, p_vel, p_ell_opt) =
                resolve_ancestor_body(parent_opt);
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(ancestor_pos);
            let body_lo = if upos_opt.is_some() { DVec3::ZERO } else { ancestor_lo };
            let r_planet_f64 = p_r_opt.unwrap_or(atmo_cfg.profile.planet_radius_m).max(1.0);
            let r_atmo_f64 = r_planet_f64 + atmo_cfg.profile.atmosphere_height_m;

            let is_landed = parent_ent.is_some() && shuttle.landed_body == parent_ent;
            let raw_rel = crate::coords::relative_pos_compensated_pair(
                body_pos,
                body_lo,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                r_planet_f64,
                raw_dist,
                raw_dir,
                p_tf.rotation,
                p_ell_opt.as_ref(),
                is_landed,
            );
            let ro_f64 = cam_pos.as_dvec3() - (raw_rel + belly_shift);
            let use_full_body_frame = parent_ent
                .and_then(|e| parent_body_q.get(e).ok())
                .and_then(|t| t.7)
                .is_some();
            let atmo_dist_f64 = ro_f64.length().max(1.0);
            let (rel_rapidity, wigner_rot, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(parent_ent, p_vel, atmo_dist_f64, use_full_body_frame);
            let (ro_f64, eff_body_beta, eff_body_gamma) = if optics.aberration_enabled && !is_landed {
                crate::relativity::body_rest_frame_spatial_offset(
                    ro_f64,
                    p_vel,
                    use_full_body_frame,
                    c,
                )
            } else {
                (ro_f64, DVec3::ZERO, 1.0)
            };
            let cam_dist_f64 = ro_f64.length().max(1.0);
            let c_unit_f64 = (-ro_f64) / cam_dist_f64;

            // Evaluate the *apparent* angular radius (including SR aberration expansion when
            // receding at high gamma and optical telephoto zoom) so atmospheres stay visible
            // whenever the planet itself is visually resolved on screen, while still culling
            // truly sub-pixel far-field shells (< 2 px ~ 0.0018 rad).
            let apparent_alpha_rad = if optics.aberration_enabled
                && !is_landed
                && rel_rapidity.length_squared() > 1e-18
            {
                let c_pre_wigner = (wigner_rot.inverse() * c_unit_f64).normalize_or_zero();
                let (_, alpha_prime) = crate::relativity::exact_penrose_bounding_cone(
                    r_atmo_f64,
                    cam_dist_f64,
                    c_pre_wigner,
                    rel_rapidity,
                );
                alpha_prime
            } else {
                (r_atmo_f64 / cam_dist_f64).min(1.0).asin()
            };
            let magnified_alpha_rad = apparent_alpha_rad * cam_optical_zoom;

            if p_tf.scale.x > 2.0 && magnified_alpha_rad < 0.0018 {
                if let Some(vis) = vis_opt {
                    if *vis != Visibility::Hidden {
                        commands.entity(atmo_ent).insert(Visibility::Hidden);
                    }
                    continue;
                }
            }
            if let Some(vis) = vis_opt {
                if *vis != Visibility::Inherited {
                    commands.entity(atmo_ent).insert(Visibility::Inherited);
                }
            }
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                p_tf.translation,
                p_tf.scale.x,
            ) {
                continue;
            }

            let wigner_f32 = wigner_rot.as_quat().normalize();
            let h_planet_f64 = cam_dist_f64 - r_planet_f64;
            let h_atmo_f64 = cam_dist_f64 - r_atmo_f64;

            let to_sol_rest = (-body_pos).normalize_or_zero();
            let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
                Vec3::Z
            } else {
                to_sol_rest.as_vec3()
            };
            let inside_proxy = if (cam_pos - p_tf.translation).length() < p_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            // Feed bow spotlight into dark planetary atmospheres using altitude above the OUTER
            // atmosphere (`h_atmo_f64`) so beams never pop on while already inside the atmosphere.
            let max_spot_alt = (ship_spots.max_range_m as f64) * 1.15;
            let spots = if ship_spots.max_range_m > 0.0 && h_atmo_f64 < max_spot_alt {
                ship_spots
            } else {
                ShipSpotlightsUniforms::ZERO
            };

            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                body_pos.length() / ASTRONOMICAL_UNIT,
            );
            let gpu_profile = crate::atmosphere::AtmosphereGpuProfile::from(atmo_cfg.profile);

            let atmo_pole_delta = crate::relativity::compute_boost_pole_delta(
                c_unit_f64,
                wigner_rot,
                rel_rapidity,
                optics.aberration_enabled && !is_landed,
            );

            // Rest-frame physical SI profile + LUTs — `atmosphere.wgsl` applies per-pixel CIE 1931 spectral Doppler.
            let new_u = AtmosphereUniformData {
                color_and_alpha: Vec4::new(
                    body_optics.base_color.red * planet_visor_tint,
                    body_optics.base_color.green * planet_visor_tint,
                    body_optics.base_color.blue * planet_visor_tint,
                    sun_scale,
                ),
                sun_dir_and_twilight: Vec4::new(
                    sun_dir.x,
                    sun_dir.y,
                    sun_dir.z,
                    planet_visor_tint,
                ),
                radii_and_heights: Vec4::new(
                    r_planet_f64 as f32,
                    r_atmo_f64 as f32,
                    h_planet_f64 as f32,
                    h_atmo_f64 as f32,
                ),
                cam_rel_center_and_dist: Vec4::new(
                    ro_f64.x as f32,
                    ro_f64.y as f32,
                    ro_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                center_unit_and_inside: Vec4::new(
                    c_unit_f64.x as f32,
                    c_unit_f64.y as f32,
                    c_unit_f64.z as f32,
                    inside_proxy,
                ),
                aber_rapidity_and_beta: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    doppler_beta,
                ),
                flight_dir_and_gamma: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_gamma,
                ),
                bow_spot_pos_inv_range_sq: spots.bow_pos_inv_range_sq,
                bow_spot_dir_cos_outer: spots.bow_dir_cos_outer,
                bow_spot_power_cos_inner: spots.bow_power_cos_inner,
                rayleigh_beta_and_h: gpu_profile.rayleigh_beta_and_h,
                mie_scatter_and_h: gpu_profile.mie_scatter_and_h,
                mie_ext_and_g: gpu_profile.mie_ext_and_g,
                abs_beta_and_center: gpu_profile.abs_beta_and_center,
                abs_width_sun_rad_scale: gpu_profile.abs_width_sun_rad_scale,
                wigner_quat: Vec4::new(wigner_f32.x, wigner_f32.y, wigner_f32.z, wigner_f32.w),
                body_beta_and_gamma: Vec4::new(
                    eff_body_beta.x as f32,
                    eff_body_beta.y as f32,
                    eff_body_beta.z as f32,
                    eff_body_gamma as f32,
                ),
                center_delta_and_pole: atmo_pole_delta,
            };
            crate::raytrace::update_material_uniform_if_changed(
                atmo_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 6. StandardMaterial Doppler loop (Station Alpha / fallback meshes — change-gated)
    //    Sol photosphere, corona, planets, Terra, rings, and Phobos/Deimos are all ray-traced above.
    let Some(ref mut materials) = mats.standard else {
        return;
    };

    for (mat_handle, body_optics, upos_opt, parent_opt) in queries.standard.iter() {
        let Some(existing) = materials.get(&mat_handle.0) else {
            continue;
        };
        let cur_base = existing.base_color;
        let cur_emissive = existing.emissive;
        let cur_reflectance = existing.reflectance;

        let effective_base = LinearRgba::new(
            body_optics.base_color.red * planet_visor_tint,
            body_optics.base_color.green * planet_visor_tint,
            body_optics.base_color.blue * planet_visor_tint,
            body_optics.base_color.alpha,
        );
        let effective_emissive = LinearRgba::rgb(
            body_optics.base_emissive.red * planet_visor_tint,
            body_optics.base_emissive.green * planet_visor_tint,
            body_optics.base_emissive.blue * planet_visor_tint,
        );

        let (new_base, new_emissive, new_reflectance) = if has_doppler {
            let (body_pos, body_lo) = if let Some(upos) = upos_opt {
                (upos.0, DVec3::ZERO)
            } else {
                let anc = resolve_ancestor_body(parent_opt);
                (anc.1, anc.2)
            };
            let rest_rel = crate::coords::relative_pos_compensated_pair(
                body_pos,
                body_lo,
                shuttle_upos.0,
                shuttle.position_residual,
            );
            let rest_dir = rest_rel.normalize_or_zero();
            if rest_dir.length_squared() < 1e-12 {
                continue;
            }

            let doppler = crate::relativity::relativistic_doppler_factor_from_rapidity(
                rest_dir,
                rel_state.rapidity,
            ) as f32;

            let (spectral_tint, _bright_or_dim, reflectance_scale) =
                crate::relativity::blackbody_reflected_sunlight_shift(doppler);
            let thermal_emissive = crate::relativity::planet_blueshifted_thermal_emission(
                body_optics.rest_temperature_k,
                doppler,
            );
            (
                Color::LinearRgba(LinearRgba::new(
                    effective_base.red * spectral_tint.red,
                    effective_base.green * spectral_tint.green,
                    effective_base.blue * spectral_tint.blue,
                    effective_base.alpha,
                )),
                LinearRgba::rgb(
                    effective_emissive.red + thermal_emissive.red,
                    effective_emissive.green + thermal_emissive.green,
                    effective_emissive.blue + thermal_emissive.blue,
                ),
                (0.5 * reflectance_scale).clamp(0.0, 1.0),
            )
        } else {
            (Color::LinearRgba(effective_base), effective_emissive, 0.5)
        };

        if cur_base != new_base || cur_emissive != new_emissive || cur_reflectance != new_reflectance {
            if let Some(mat) = materials.get_mut(&mat_handle.0) {
                mat.base_color = new_base;
                mat.emissive = new_emissive;
                mat.reflectance = new_reflectance;
            }
        }
    }
}

/// Synchronizes Earth's per-pixel relativistic ray-traced GPU shaders (`EarthSurfaceMaterial` and
/// `EarthCloudsMaterial`) every frame after `floating_origin_system` and `camera_follow_system`
/// (Terra's volumetric atmosphere uses the unified `AtmosphereShellMaterial` updated in parallel
/// by `celestial_optics_system`):
/// - Supplies exact `f64`-computed true Terra center, radius (6,371 km), inverse spin quaternion,
///   camera altitude `h_cam`, and relative rapidity so every pixel un-aberrates its own camera ray
///   and intersects Terra's exact analytical sphere with zero polygon sagitta
/// - Feeds exact relative flight direction, beta, and gamma for per-pixel 16-band CIE 1931 spectral
///   Doppler shifts across continents, oceans, clouds, and Rayleigh/Mie atmosphere
/// - Aligns day/night solar terminator & Rayleigh sunset ring to Sol's observer-independent direction
/// - Drives slow, continuous tropospheric cloud longitude drift synchronized with simulation time
/// - Feeds frame-exact ship bow & belly spotlights into Earth's surface shader (never the atmosphere)
pub fn earth_optics_system(
    shuttle_query: Query<
        (
            &crate::relativity::RelativisticState,
            &UniversalPosition,
            &Transform,
            &crate::flight::Shuttle,
        ),
        With<crate::flight::Shuttle>,
    >,
    camera_query: Query<
        &Transform,
        (
            With<crate::camera::SpaceCamera>,
            Without<crate::flight::Shuttle>,
            Without<EarthSurfaceBody>,
        ),
    >,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    visor: Res<CanopyVisorState>,
    earth_query: Query<
        (
            Entity,
            &UniversalPosition,
            &Transform,
            &MeshMaterial3d<EarthSurfaceMaterial>,
            &RelativisticOpticsBody,
            Option<&CelestialBody>,
            Option<&BodyVelocity>,
            Option<&AxialRotation>,
        ),
        (With<EarthSurfaceBody>, Without<crate::flight::Shuttle>),
    >,
    clouds_query: Query<(&MeshMaterial3d<EarthCloudsMaterial>, &Parent), With<EarthCloudLayer>>,
    eclipse_occluders: Query<
        (Entity, &UniversalPosition, &CelestialBody),
        (Without<PrimaryStar>, Without<EarthSurfaceBody>),
    >,
    ship_spots_param: ShipSpotlightsParam,
    mut surface_mats: Option<ResMut<Assets<EarthSurfaceMaterial>>>,
    mut cloud_mats: Option<ResMut<Assets<EarthCloudsMaterial>>>,
) {
    let Ok((rel_state, shuttle_upos, shuttle_tf, shuttle)) = shuttle_query.get_single() else {
        return;
    };
    let Ok((
        earth_entity,
        earth_upos,
        earth_tf,
        surf_mat_handle,
        body_optics,
        celestial_opt,
        body_vel_opt,
        axial_opt,
    )) = earth_query.get_single()
    else {
        return;
    };

    let c = config
        .as_ref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);
    let is_landed_on_terra = shuttle.landed_body == Some(earth_entity);
    let visor_tint = match visor.mode {
        CanopyVisorMode::Clear => 1.0_f32,
        CanopyVisorMode::Polarized => 0.85_f32,
        CanopyVisorMode::SolarFilter => 0.45_f32,
    };

    // Relative rapidity between shuttle and Terra: Doppler uses full instantaneous velocity;
    // aberration suppresses linear light-time extrapolation beyond Terra's 1 AU orbit at interstellar range.
    let earth_dist_approx = (earth_upos.0 - shuttle_upos.0).length();
    let (aber_rel_rapidity, doppler_rel_rapidity, earth_wigner_rot) = if is_landed_on_terra {
        (DVec3::ZERO, DVec3::ZERO, bevy::math::DQuat::IDENTITY)
    } else {
        let body_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
        let doppler_vel_sub = crate::relativity::subluminal_body_velocity(body_vel, c);
        let doppler_body_rap = crate::relativity::rapidity_from_velocity(doppler_vel_sub, c);
        let doppler_frame =
            crate::relativity::compose_relative_lorentz_frame(rel_state.rapidity, doppler_body_rap);

        let aber_vel = crate::relativity::bound_orbit_aberration_velocity(
            body_vel,
            earth_dist_approx,
            Some(crate::celestial::ASTRONOMICAL_UNIT),
            c,
        );
        let aber_vel_sub = crate::relativity::subluminal_body_velocity(aber_vel, c);
        let aber_body_rap = crate::relativity::rapidity_from_velocity(aber_vel_sub, c);
        let aber_frame =
            crate::relativity::compose_relative_lorentz_frame(rel_state.rapidity, aber_body_rap);
        (aber_frame.rel_rapidity_obs, doppler_frame.rel_rapidity_obs, bevy::math::DQuat::IDENTITY)
    };
    let earth_wigner_f32 = earth_wigner_rot.as_quat().normalize();

    let aber_zeta = aber_rel_rapidity.length();
    let aber_rapidity = if optics.aberration_enabled && aber_zeta > 1e-9 {
        aber_rel_rapidity.as_vec3()
    } else {
        Vec3::ZERO
    };

    let doppler_zeta = doppler_rel_rapidity.length();
    let (flight_dir, doppler_beta, doppler_gamma) =
        if optics.doppler_enabled && doppler_zeta > 1e-9 {
            let dir = (doppler_rel_rapidity / doppler_zeta).as_vec3();
            let beta = doppler_zeta.tanh() as f32;
            let gamma = doppler_zeta.cosh() as f32;
            (dir, beta, gamma)
        } else {
            (Vec3::NEG_Z, 0.0_f32, 1.0_f32)
        };

    // Direction FROM Earth TOWARDS Sol (universal origin DVec3::ZERO):
    // Earth's day/night terminator, twilight zone, and night city lights depend ONLY on the physical
    // Sun–Earth geometry (Lorentz-invariant), never on the observing shuttle's speed or heading.
    let to_sol_rest = (-earth_upos.0).normalize_or_zero();
    let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
        Vec3::NEG_X
    } else {
        to_sol_rest.as_vec3()
    };

    // True physical Terra geometry in f64 (with smooth -13.95 m belly skid clearance below 50 km,
    // and ZERO UV-sphere polygon sagitta since Terra is analytically ray-traced per pixel)
    let r_earth_f64 = celestial_opt
        .map(|cb| cb.physical_radius)
        .unwrap_or_else(|| (earth_tf.scale.x as f64).max(1.0));
    let r_clouds_f64 = r_earth_f64 * 1.0022;

    let raw_rel_shuttle = earth_upos.0 - shuttle_upos.0;
    let shuttle_dist_f64 = raw_rel_shuttle.length();
    let shuttle_to_earth_dir = if shuttle_dist_f64 > 1e-6 {
        raw_rel_shuttle / shuttle_dist_f64
    } else {
        DVec3::NEG_Y
    };
    let shuttle_alt_f64 = if is_landed_on_terra {
        0.0
    } else {
        (shuttle_dist_f64 - r_earth_f64).max(0.0)
    };
    let belly_shift_f64 = if shuttle_alt_f64 < 50_000.0 {
        let t = (1.0 - shuttle_alt_f64 / 50_000.0).clamp(0.0, 1.0);
        let smooth_blend = t * t * (3.0 - 2.0 * t);
        shuttle_to_earth_dir * (crate::flight::SHUTTLE_BELLY_CLEARANCE * smooth_blend)
    } else {
        DVec3::ZERO
    };
    let true_earth_rel_shuttle_f64 = raw_rel_shuttle + belly_shift_f64;

    // Exact f64 camera offset from true Terra center (eliminates f32 cancellation from 0.01 m to 100 AU+)
    let (has_camera, cam_pos, cam_fwd) = camera_query
        .get_single()
        .map(|tf| (true, tf.translation, tf.forward().as_vec3()))
        .unwrap_or((false, Vec3::ZERO, Vec3::NEG_Z));
    if crate::raytrace::is_proxy_strictly_offscreen(
        has_camera,
        cam_pos,
        cam_fwd,
        earth_tf.translation,
        earth_tf.scale.x,
    ) {
        return;
    }
    let ro_f64 = cam_pos.as_dvec3() - true_earth_rel_shuttle_f64;
    let earth_eff_beta = DVec3::ZERO;
    let earth_eff_gamma = 1.0_f64;
    let cam_dist_f64 = ro_f64.length().max(1.0);
    let h_cam_f64 = cam_dist_f64 - r_earth_f64;
    let h_clouds_f64 = cam_dist_f64 - r_clouds_f64;
    let c_unit_f64 = (-ro_f64) / cam_dist_f64;

    // Proxy inside/outside flags matching `floating_origin_system`'s exact Penrose proxy spheres
    // (All Earth layers share Terra's 1.03 enclosing proxy cage via Transform::IDENTITY)
    let cam_dist_to_proxy = (cam_pos - earth_tf.translation).length();
    let proxy_r = earth_tf.scale.x.max(1.0);
    let surface_inside_proxy = if cam_dist_to_proxy < proxy_r { 1.0_f32 } else { 0.0_f32 };
    let clouds_inside_proxy = surface_inside_proxy;

    // Legacy/center-line Doppler fallback values (used for HUD/tests & scalar visor tint;
    // the shaders compute exact per-pixel CIE 1931 wavelength-shifted Doppler directly)
    let mut doppler_rgb = Vec3::splat(visor_tint);
    let mut thermal_rgb = Vec3::ZERO;
    if doppler_beta > 1e-6 {
        let rest_dir = c_unit_f64;
        if rest_dir.length_squared() > 1e-12 {
            let doppler = crate::relativity::relativistic_doppler_factor_from_rapidity(
                rest_dir,
                doppler_rel_rapidity,
            ) as f32;
            let (spectral_tint, _, _) =
                crate::relativity::blackbody_reflected_sunlight_shift(doppler);
            doppler_rgb = Vec3::new(
                spectral_tint.red * visor_tint,
                spectral_tint.green * visor_tint,
                spectral_tint.blue * visor_tint,
            );
            let thermal = crate::relativity::planet_blueshifted_thermal_emission(
                body_optics.rest_temperature_k,
                doppler,
            );
            thermal_rgb = Vec3::new(thermal.red, thermal.green, thermal.blue);
        }
    }

    // Gentle longitudinal cloud drift (~1 full revolution every ~7 Earth days, pauses cleanly with simulation)
    let cloud_offset = ((rel_state.coordinate_time * 1.65e-6).rem_euclid(1.0)) as f32;

    // Combine the shuttle's bow spotlights, ventral belly floodlight, and main-engine firelight
    let collected_spots = ship_spots_param.collect(shuttle_tf.rotation);
    let bow_pos_inv = collected_spots.bow_pos_inv_range_sq;
    let bow_dir_outer = collected_spots.bow_dir_cos_outer;
    // Gate bow spotlight on altitude above Earth's cloud deck (`h_clouds_f64`) so beams never pop on during approach
    let bow_power_inner = if collected_spots.max_range_m > 0.0
        && h_clouds_f64 <= (collected_spots.max_range_m as f64) * 1.15
    {
        collected_spots.bow_power_cos_inner
    } else {
        Vec4::new(0.0, 0.0, 0.0, collected_spots.bow_power_cos_inner.w)
    };
    let belly_pos_inv = collected_spots.belly_pos_inv_range_sq;
    let belly_dir_outer = collected_spots.belly_dir_cos_outer;
    let belly_power_inner = collected_spots.belly_power_cos_inner;
    let eng_pos_inv = collected_spots.engine_pos_inv_range_sq;
    let eng_axis_len = collected_spots.engine_axis_and_len;
    let eng_right_sep = collected_spots.engine_right_and_sep;
    let eng_power_pad = if collected_spots.engine_range_m > 0.0
        && h_cam_f64 <= (collected_spots.engine_range_m as f64) * 1.25
    {
        collected_spots.engine_power_and_pad
    } else {
        Vec4::ZERO
    };

    let earth_true_center_f32 = true_earth_rel_shuttle_f64.as_vec3();
    let r_earth_f32 = r_earth_f64 as f32;
    let r_clouds_f32 = r_clouds_f64 as f32;
    let earth_north = (earth_tf.rotation * Vec3::Y).normalize_or_zero();
    let earth_north = if earth_north.length_squared() > 1e-6 {
        earth_north
    } else {
        Vec3::Y
    };
    let inv_rot = earth_tf.rotation.inverse().normalize();
    let inv_rot_vec4 = Vec4::new(inv_rot.x, inv_rot.y, inv_rot.z, inv_rot.w);

    let ro_f32 = ro_f64.as_vec3();
    let c_unit_f32 = c_unit_f64.as_vec3();
    let cam_dist_f32 = cam_dist_f64 as f32;

    // Detect active celestial eclipse occluders on Terra (e.g. Luna casting a real total solar eclipse)
    let earth_occ_bodies: Vec<crate::lighting::SolarOccluderBody<'_>> = eclipse_occluders
        .iter()
        .map(|(ent, upos, body)| crate::lighting::SolarOccluderBody {
            entity: ent,
            position: upos.0,
            radius_m: body.physical_radius,
            atmosphere: None,
            ring: None,
            ellipsoid: None,
            black_hole_rs_m: 0.0,
        })
        .collect();
    let earth_eclipse_occs = crate::lighting::find_body_eclipse_occluders(
        earth_entity,
        earth_upos.0,
        r_earth_f64,
        DVec3::ZERO,
        &earth_occ_bodies,
    );

    let earth_pole_delta = crate::relativity::compute_boost_pole_delta(
        c_unit_f64,
        earth_wigner_rot,
        aber_rel_rapidity,
        optics.aberration_enabled && !is_landed_on_terra,
    );

    // 1. Update Earth Surface Shader
    if let Some(ref mut mats) = surface_mats {
        if mats.get(&surf_mat_handle.0).is_some() {
            let new_u = EarthSurfaceUniformData {
                sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 1.0),
                doppler_tint_and_cloud_offset: Vec4::new(
                    doppler_rgb.x,
                    doppler_rgb.y,
                    doppler_rgb.z,
                    cloud_offset,
                ),
                thermal_and_night_scale: Vec4::new(
                    thermal_rgb.x,
                    thermal_rgb.y,
                    thermal_rgb.z,
                    visor_tint,
                ),
                bow_spot_pos_inv_range_sq: bow_pos_inv,
                bow_spot_dir_cos_outer: bow_dir_outer,
                bow_spot_power_cos_inner: bow_power_inner,
                belly_spot_pos_inv_range_sq: belly_pos_inv,
                belly_spot_dir_cos_outer: belly_dir_outer,
                belly_spot_power_cos_inner: belly_power_inner,
                planet_center_and_radius: Vec4::new(
                    earth_true_center_f32.x,
                    earth_true_center_f32.y,
                    earth_true_center_f32.z,
                    r_earth_f32,
                ),
                planet_north_and_pad: Vec4::new(
                    earth_north.x,
                    earth_north.y,
                    earth_north.z,
                    body_optics.rest_temperature_k,
                ),
                cam_rel_center_and_h: Vec4::new(ro_f32.x, ro_f32.y, ro_f32.z, h_cam_f64 as f32),
                center_unit_and_dist: Vec4::new(c_unit_f32.x, c_unit_f32.y, c_unit_f32.z, cam_dist_f32),
                inv_rot_quat: inv_rot_vec4,
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    surface_inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(
                    doppler_gamma,
                    body_optics.rest_temperature_k,
                    visor_tint,
                    axial_opt
                        .map(|a| (a.speed_rad_per_sec as f64 / c.max(1.0)) as f32)
                        .unwrap_or(0.0),
                ),
                t_noon_and_pad: {
                    static TERRA_T_NOON: std::sync::OnceLock<Vec3> = std::sync::OnceLock::new();
                    let t_noon = *TERRA_T_NOON.get_or_init(|| {
                        let p = crate::atmosphere::AtmosphereProfile::terra();
                        p.integrate_transmittance(p.planet_radius_m, 1.0, 64)
                            .as_vec3()
                            .max(Vec3::splat(0.05))
                    });
                    Vec4::new(t_noon.x, t_noon.y, t_noon.z, 0.0)
                },
                eclipse_occ0_rel_and_r: earth_eclipse_occs[0].rel_and_radius,
                eclipse_occ0_params: earth_eclipse_occs[0].params,
                eclipse_occ1_rel_and_r: earth_eclipse_occs[1].rel_and_radius,
                eclipse_occ1_params: earth_eclipse_occs[1].params,
                wigner_quat: Vec4::new(
                    earth_wigner_f32.x,
                    earth_wigner_f32.y,
                    earth_wigner_f32.z,
                    earth_wigner_f32.w,
                ),
                body_beta_and_gamma: Vec4::new(
                    earth_eff_beta.x as f32,
                    earth_eff_beta.y as f32,
                    earth_eff_beta.z as f32,
                    earth_eff_gamma as f32,
                ),
                center_delta_and_pole: earth_pole_delta,
                engine_light_pos_inv_range_sq: eng_pos_inv,
                engine_light_axis_and_len: eng_axis_len,
                engine_light_right_and_sep: eng_right_sep,
                engine_light_power_and_pad: eng_power_pad,
            };
            crate::raytrace::update_material_uniform_if_changed(
                mats,
                &surf_mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 2. Update Earth Clouds Shader
    if let Some(ref mut mats) = cloud_mats {
        for (mat_handle, _parent) in clouds_query.iter() {
            if mats.get(&mat_handle.0).is_some() {
                let new_u = EarthCloudsUniformData {
                    sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 1.0),
                    doppler_tint_and_cloud_offset: Vec4::new(
                        doppler_rgb.x,
                        doppler_rgb.y,
                        doppler_rgb.z,
                        cloud_offset,
                    ),
                    thermal_and_night_scale: Vec4::new(
                        thermal_rgb.x,
                        thermal_rgb.y,
                        thermal_rgb.z,
                        visor_tint,
                    ),
                    planet_radii_and_heights: Vec4::new(
                        r_earth_f32,
                        r_clouds_f32,
                        h_cam_f64 as f32,
                        h_clouds_f64 as f32,
                    ),
                    cam_rel_center_and_dist: Vec4::new(ro_f32.x, ro_f32.y, ro_f32.z, cam_dist_f32),
                    center_unit_and_inside: Vec4::new(
                        c_unit_f32.x,
                        c_unit_f32.y,
                        c_unit_f32.z,
                        clouds_inside_proxy,
                    ),
                    inv_rot_quat: inv_rot_vec4,
                    aber_rapidity_and_beta: Vec4::new(
                        aber_rapidity.x,
                        aber_rapidity.y,
                        aber_rapidity.z,
                        doppler_beta,
                    ),
                    flight_dir_and_gamma: Vec4::new(
                        flight_dir.x,
                        flight_dir.y,
                        flight_dir.z,
                        doppler_gamma,
                    ),
                    bow_spot_pos_inv_range_sq: bow_pos_inv,
                    bow_spot_dir_cos_outer: bow_dir_outer,
                    bow_spot_power_cos_inner: bow_power_inner,
                    eclipse_occ0_rel_and_r: earth_eclipse_occs[0].rel_and_radius,
                    eclipse_occ0_params: earth_eclipse_occs[0].params,
                    eclipse_occ1_rel_and_r: earth_eclipse_occs[1].rel_and_radius,
                    eclipse_occ1_params: earth_eclipse_occs[1].params,
                    wigner_quat: Vec4::new(
                        earth_wigner_f32.x,
                        earth_wigner_f32.y,
                        earth_wigner_f32.z,
                        earth_wigner_f32.w,
                    ),
                    body_beta_and_gamma: Vec4::new(
                        earth_eff_beta.x as f32,
                        earth_eff_beta.y as f32,
                        earth_eff_beta.z as f32,
                        earth_eff_gamma as f32,
                    ),
                    center_delta_and_pole: earth_pole_delta,
                };
                crate::raytrace::update_material_uniform_if_changed(
                    mats,
                    &mat_handle.0,
                    new_u,
                    |m| &m.uniform_data,
                    |m, u| m.uniform_data = u,
                );
            }
        }
    }
}

