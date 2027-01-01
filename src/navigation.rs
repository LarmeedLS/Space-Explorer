use bevy::prelude::*;
use bevy::math::DVec3;
use crate::celestial::NavTarget;
use crate::coords::UniversalPosition;
use crate::flight::Shuttle;
use crate::relativity::RelativisticState;

/// Minimum on-screen pixel separation required between the apparent aberrated target and the true
/// rest-frame target position before the secondary [TRUE / REST FRAME] reticle is displayed.
/// Change this value (default: 50.0 px) if you want the second reticle to appear sooner or later.
pub const ABERRATION_RETICLE_MIN_PIXEL_OFFSET: f32 = 50.0;

/// Global Navigation and Targeting Computer State
#[derive(Resource)]
pub struct NavigationComputer {
    pub selected_index: Option<usize>,
    pub pending_target_entity: Option<Entity>,
    pub target_entity: Option<Entity>,
    pub target_name: String,
    pub target_class: String,
    pub distance_m: f64,
    /// Distance from the collision surface of the target in meters: (distance_m - target_radius_m).max(0.0)
    pub altitude_m: Option<f64>,
    /// Physical radius of the locked target in meters
    pub target_radius_m: f64,
    /// Whether direct line-of-sight to the locked target is obstructed by an intervening celestial body
    pub is_occluded: bool,
    /// Name of the celestial body obstructing line-of-sight to the locked target
    pub occluded_by_name: Option<String>,
    pub radial_velocity: f64,
    pub lateral_velocity: f64,
    pub relative_speed: f64,
    pub target_speed: f64,
    pub relative_velocity: DVec3,
    pub closing: bool,
    pub eta_seconds: Option<f64>,
    pub bearing_deg: f32,
    pub screen_pos: Option<Vec2>,
    pub is_in_front: bool,
    /// On-screen viewport coordinates for true geometric position in universal rest frame
    pub true_screen_pos: Option<Vec2>,
    pub true_is_in_front: bool,
    /// Whether aberration has displaced the visual image by >= ABERRATION_RETICLE_MIN_PIXEL_OFFSET
    pub show_true_reticle: bool,
    /// Distance in screen pixels between apparent target and true rest-frame target
    pub reticle_pixel_offset: f32,
    /// Target resting thermodynamic blackbody temperature in Kelvin (T_0)
    pub rest_temperature_k: Option<f32>,
    /// Perceived Doppler-shifted blackbody temperature in Kelvin (T_eff = D * T_0)
    pub perceived_temperature_k: Option<f32>,
    /// Line-of-sight Doppler factor D to target
    pub doppler_factor: f32,
    /// Entity of the closest celestial body with physical radius
    pub closest_body_entity: Option<Entity>,
    /// Name of the closest celestial body with physical radius
    pub closest_body_name: Option<String>,
    /// Distance from the surface of the closest celestial body: (closest_distance_m - radius).max(0.0)
    pub closest_altitude_m: Option<f64>,
    /// Distance to the center of the closest celestial body
    pub closest_distance_m: f64,
    /// Physical radius of the closest celestial body in meters
    pub closest_body_radius_m: f64,
    /// Pending target cycling offset requested by interactive UI rolling buttons (+1 = next, -1 = prev)
    pub cycle_target_offset: i32,
}

impl Default for NavigationComputer {
    fn default() -> Self {
        Self {
            selected_index: None,
            pending_target_entity: None,
            cycle_target_offset: 0,
            target_entity: None,
            target_name: "NO TARGET".to_string(),
            target_class: "N/A".to_string(),
            distance_m: 0.0,
            altitude_m: None,
            target_radius_m: 0.0,
            is_occluded: false,
            occluded_by_name: None,
            radial_velocity: 0.0,
            lateral_velocity: 0.0,
            relative_speed: 0.0,
            target_speed: 0.0,
            relative_velocity: DVec3::ZERO,
            closing: false,
            eta_seconds: None,
            bearing_deg: 0.0,
            screen_pos: None,
            is_in_front: false,
            true_screen_pos: None,
            true_is_in_front: false,
            show_true_reticle: false,
            reticle_pixel_offset: 0.0,
            rest_temperature_k: None,
            perceived_temperature_k: None,
            doppler_factor: 1.0,
            closest_body_entity: None,
            closest_body_name: None,
            closest_altitude_m: None,
            closest_distance_m: 0.0,
            closest_body_radius_m: 0.0,
        }
    }
}

/// UI Marker for the on-screen holographic targeting bracket (Apparent visual position)
#[derive(Component)]
pub struct TargetReticleUi;

/// UI Marker for the targeting bracket label
#[derive(Component)]
pub struct TargetReticleText;

/// UI Marker for the secondary true geometric rest-frame bracket
#[derive(Component)]
pub struct TrueTargetReticleUi;

/// UI Marker for the secondary true geometric bracket label
#[derive(Component)]
pub struct TrueTargetReticleText;

/// UI Marker for the subtle close-range Black Hole singularity center (`r = 0`) pinpoint
#[derive(Component)]
pub struct SingularityMarkerUi;

/// UI Marker for the off-screen directional chevron indicator
#[derive(Component)]
#[allow(dead_code)]
pub struct TargetOffscreenIndicator;

/// Sorts navigation targets into a deterministic astronomical hierarchy:
/// 1. Sol (Central Star)
/// 2. Primary celestial bodies (planets and dwarf planets orbiting Sol), ordered by semi-major axis (Mercury -> Venus -> Earth -> Mars...)
/// 3. For any planet with moons, its moons are placed immediately after it, ordered by their orbital radius around that planet (e.g., Earth -> Luna)
/// 4. Secondary targets (gates, stations, beacons) placed at the end.
pub fn sort_nav_targets<T, F>(items: &mut Vec<T>, mut extract: F)
where
    F: FnMut(&T) -> (Entity, &'static str, Option<&crate::celestial::KeplerOrbit>, f64),
{
    use std::collections::HashMap;

    // Step 1: Identify Sol entity (if present)
    let mut sol_entity = None;
    for item in items.iter() {
        let (ent, name, orbit, _) = extract(item);
        if name.eq_ignore_ascii_case("Sol") || name.eq_ignore_ascii_case("Sun") || (orbit.is_none() && name.eq_ignore_ascii_case("Sol")) {
            sol_entity = Some(ent);
            break;
        }
    }

    // Step 2: Build maps of primary bodies (Sol-orbiting planets AND extrasolar primaries like Sgr A*)
    // so orbiting children (moons around planets, or Star S2 around Sagittarius A*) always sort
    // deterministically right after their parent instead of swapping indices as they orbit.
    let mut primary_dist_map: HashMap<Entity, f64> = HashMap::new();
    let mut extrasolar_primary_map: HashMap<Entity, f64> = HashMap::new();
    for item in items.iter() {
        let (ent, name, orbit, dist_from_origin) = extract(item);
        if Some(ent) == sol_entity || name.eq_ignore_ascii_case("Sol") {
            continue;
        }

        match orbit {
            Some(orb) if orb.parent == sol_entity || orb.parent.is_none() => {
                let primary_a = if orb.semi_major_axis > 0.0 {
                    orb.semi_major_axis
                } else {
                    dist_from_origin
                };
                primary_dist_map.insert(ent, primary_a);
            }
            None => {
                extrasolar_primary_map.insert(ent, dist_from_origin);
            }
            _ => {}
        }
    }

    // Step 3: Compute sorting keys: (group, primary_dist, child_dist, name)
    let mut keys: Vec<(u32, f64, f64, &'static str)> = Vec::with_capacity(items.len());
    for item in items.iter() {
        let (ent, name, orbit, dist_from_origin) = extract(item);
        let key = if Some(ent) == sol_entity || name.eq_ignore_ascii_case("Sol") {
            (0, 0.0, 0.0, name)
        } else if let Some(orb) = orbit {
            if let Some(parent_ent) = orb.parent {
                if let Some(&parent_a) = primary_dist_map.get(&parent_ent) {
                    (1, parent_a, orb.semi_major_axis + 1.0, name)
                } else if let Some(&parent_dist) = extrasolar_primary_map.get(&parent_ent) {
                    (2, parent_dist, orb.semi_major_axis + 1.0, name)
                } else if Some(parent_ent) == sol_entity {
                    let a = if orb.semi_major_axis > 0.0 { orb.semi_major_axis } else { dist_from_origin };
                    (1, a, 0.0, name)
                } else {
                    (2, dist_from_origin, 0.0, name)
                }
            } else {
                let a = if orb.semi_major_axis > 0.0 { orb.semi_major_axis } else { dist_from_origin };
                (1, a, 0.0, name)
            }
        } else if let Some(&a) = primary_dist_map.get(&ent) {
            (1, a, 0.0, name)
        } else {
            (2, dist_from_origin, 0.0, name)
        };
        keys.push(key);
    }

    // Step 4: Sort items according to computed keys
    let mut indices: Vec<usize> = (0..items.len()).collect();
    indices.sort_by(|&a, &b| {
        let ka = keys[a];
        let kb = keys[b];
        ka.0.cmp(&kb.0)
            .then_with(|| ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| ka.2.partial_cmp(&kb.2).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| ka.3.cmp(kb.3))
    });

    let mut temp: Vec<Option<T>> = items.drain(..).map(Some).collect();
    for idx in indices {
        items.push(temp[idx].take().unwrap());
    }
}

/// Handles target cycling (<kbd>T</kbd>, <kbd>Shift+T</kbd>, <kbd>Y</kbd>, <kbd>G / M-Click</kbd>) and real-time range/vector solutions
pub fn navigation_targeting_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Option<Res<ButtonInput<MouseButton>>>,
    shuttle_query: Query<(&UniversalPosition, &Transform, &RelativisticState, &Shuttle)>,
    camera_query: Query<(&Camera, &Transform), With<crate::camera::SpaceCamera>>,
    targets_query: Query<(
        Entity,
        &NavTarget,
        &UniversalPosition,
        Option<&crate::coords::UniversalPositionResidual>,
        Option<&crate::celestial::RelativisticOpticsBody>,
        Option<&crate::celestial::BodyVelocity>,
        Option<&crate::celestial::EllipsoidRadii>,
        Option<&Transform>,
        Option<&crate::celestial::KeplerOrbit>,
        Option<&crate::celestial::CelestialBody>,
    )>,
    optics: Option<Res<crate::relativity::RelativisticOpticsConfig>>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    mut nav: ResMut<NavigationComputer>,
) {
    let Ok((shuttle_upos, shuttle_tf, rel_state, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let mut targets: Vec<(
        Entity,
        &NavTarget,
        &UniversalPosition,
        Option<&crate::coords::UniversalPositionResidual>,
        Option<&crate::celestial::RelativisticOpticsBody>,
        Option<&crate::celestial::BodyVelocity>,
        Option<&crate::celestial::EllipsoidRadii>,
        Option<&Transform>,
        Option<&crate::celestial::KeplerOrbit>,
        Option<&crate::celestial::CelestialBody>,
    )> = targets_query.iter().collect();
    if targets.is_empty() {
        return;
    }

    // Sort targets by astronomical hierarchy: Sol -> Mercury -> Venus -> Earth -> Luna -> Mars ...
    sort_nav_targets(&mut targets, |t| (t.0, t.1.name, t.8, t.2.0.length()));

    // Keep `selected_index` synchronized to the currently locked `target_entity` so orbital motion
    // or target-list reordering can NEVER silently swap the locked target under pilot or autopilot.
    if let Some(locked_ent) = nav.target_entity {
        if let Some(idx) = targets.iter().position(|(ent, ..)| *ent == locked_ent) {
            nav.selected_index = Some(idx);
        }
    }

    let in_autonomous_flight = shuttle.autopilot_mode == crate::flight::AutopilotMode::Hyperdrive
        || shuttle.autopilot_mode == crate::flight::AutopilotMode::Lorentz;

    let shift = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);

    // Target Selection Hotkeys, Rolling UI Buttons & Radar Clicks (Disabled during autonomous autopilot to prevent trajectory derailment)
    if !in_autonomous_flight {
        // Apply interactive UI target rolling menu offset ([ < ] and [ > ] buttons)
        if nav.cycle_target_offset != 0 {
            let offset = nav.cycle_target_offset;
            nav.cycle_target_offset = 0;
            let count = targets.len();
            if count > 0 {
                let curr = nav.selected_index.unwrap_or(0) as isize;
                let next = (curr + offset as isize).rem_euclid(count as isize) as usize;
                nav.selected_index = Some(next);
            }
        }

        // Apply pending target selection from Radar click or external UI
        if let Some(requested_ent) = nav.pending_target_entity.take() {
            if let Some(idx) = targets.iter().position(|(ent, ..)| *ent == requested_ent) {
                nav.selected_index = Some(idx);
            }
        }

        // T: Cycle Next | Shift + T: Cycle Prev
        if keyboard.just_pressed(KeyCode::KeyT) {
            let count = targets.len();
            nav.selected_index = match nav.selected_index {
                None => Some(0),
                Some(idx) => {
                    if shift {
                        Some((idx + count - 1) % count)
                    } else {
                        Some((idx + 1) % count)
                    }
                }
            };
        }

        // Y: Lock Nearest Target
        if keyboard.just_pressed(KeyCode::KeyY) {
            let mut nearest_idx = None;
            let mut min_dist = f64::MAX;
            for (i, (_ent, _target, upos, ..)) in targets.iter().enumerate() {
                let dist = crate::coords::relative_pos_compensated(
                    upos.0,
                    shuttle_upos.0,
                    shuttle.position_residual,
                )
                .length();
                if dist < min_dist {
                    min_dist = dist;
                    nearest_idx = Some(i);
                }
            }
            nav.selected_index = nearest_idx;
        }

        // G / Middle Click: Target Object Under Crosshairs (Point & Select) | Shift + G: Clear Target Lock
        // Shift + Middle Click is reserved for resetting optical camera zoom without dropping target lock.
        let key_g = keyboard.just_pressed(KeyCode::KeyG);
        let middle_click = mouse_buttons.as_ref().map(|m| m.just_pressed(MouseButton::Middle)).unwrap_or(false);
        if key_g || (middle_click && !shift) {
            if key_g && shift {
                nav.selected_index = None;
                nav.target_entity = None;
            } else {
                let cam_forward = if let Ok((_, cam_tf)) = camera_query.get_single() {
                    cam_tf.forward().as_dvec3()
                } else {
                    shuttle_tf.forward().as_dvec3()
                };

                let aberration_on = optics.as_ref().map(|o| o.aberration_enabled).unwrap_or(false);
                let c_val = config
                    .as_ref()
                    .map(|cfg| cfg.c)
                    .unwrap_or(crate::relativity::REAL_C);
                let mut best_idx = None;
                let mut best_cos = 0.866; // Minimum 30° targeting cone around crosshairs

                for (i, (_ent, _target, upos, res_opt, _, vel_opt, _, _, orbit_opt, _)) in
                    targets.iter().enumerate()
                {
                    let body_lo = res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
                    let to_target = crate::coords::relative_pos_compensated(
                        upos.0,
                        shuttle_upos.0,
                        shuttle.position_residual - body_lo,
                    );
                    let dist = to_target.length();
                    if dist > 1.0 {
                        let apparent_dir = if aberration_on {
                            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
                            let aber_vel = crate::relativity::bound_orbit_aberration_velocity(
                                body_vel,
                                dist,
                                orbit_opt.map(|o| o.semi_major_axis),
                                c_val,
                            );
                            let rel_rap = crate::relativity::exact_relative_rapidity(
                                rel_state.rapidity,
                                rel_state.velocity,
                                rel_state.beta,
                                rel_state.gamma,
                                aber_vel,
                                c_val,
                            );
                            if rel_rap.length_squared() > 1e-10 {
                                crate::relativity::aberrate_direction_from_rapidity(
                                    to_target / dist,
                                    rel_rap,
                                )
                            } else {
                                to_target / dist
                            }
                        } else {
                            to_target / dist
                        };

                        let cos_angle = cam_forward.dot(apparent_dir);
                        if cos_angle > best_cos {
                            best_cos = cos_angle;
                            best_idx = Some(i);
                        }
                    }
                }

                if let Some(idx) = best_idx {
                    nav.selected_index = Some(idx);
                }
            }
        }
    } else {
        // Discard any external target requests during autonomous autopilot
        nav.pending_target_entity = None;
    }

    // Solve navigation telemetry for active target
    if let Some(idx) = nav.selected_index {
        if idx >= targets.len() {
            nav.selected_index = Some(0);
        }
        let (target_ent, target, target_upos, target_res_opt, target_optics, target_vel_opt, target_ellipsoid_opt, target_tf_opt, _target_orbit, _target_body) = targets[nav.selected_index.unwrap_or(0)];
        nav.target_entity = Some(target_ent);
        nav.target_name = target.name.to_string();
        nav.target_class = target.classification.to_string();

        let target_vel = target_vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
        nav.target_speed = target_vel.length();

        let target_lo = target_res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
        let rel_pos = crate::coords::relative_pos_compensated(
            target_upos.0,
            shuttle_upos.0,
            shuttle.position_residual - target_lo,
        );
        let dist = rel_pos.length();
        nav.distance_m = dist;

        if target.radius_m > 0.0 {
            let effective_r = if let (Some(ellipsoid), Some(tf)) = (target_ellipsoid_opt, target_tf_opt) {
                let to_shuttle = if dist > 0.001 { -rel_pos / dist } else { DVec3::Y };
                let local_dir = tf.rotation.as_dquat().inverse() * to_shuttle;
                ellipsoid.surface_radius_in_local_dir(local_dir)
            } else {
                target.radius_m
            };
            nav.target_radius_m = effective_r;
            if shuttle.landed_body == Some(target_ent) {
                nav.altitude_m = Some(0.0);
            } else {
                nav.altitude_m = Some((dist - effective_r).max(0.0));
            }
        } else {
            nav.target_radius_m = 0.0;
            nav.altitude_m = None;
        }

        if dist > 0.001 {
            let dir_to_target = rel_pos / dist;
            let c = config
                .as_ref()
                .map(|cfg| cfg.c)
                .unwrap_or(crate::relativity::REAL_C);
            let is_landed_on_target = shuttle.landed_body == Some(target_ent);
            // Coordinate velocity difference (for `dr/dt` closing/ETA telemetry & autopilot guidance)
            let v_rel = rel_state.velocity - target_vel;
            nav.relative_velocity = v_rel;
            // Exact Special-Relativistic relative speed `c * tanh(||zeta_rel||)` (strictly `< c` everywhere)
            let rel_rapidity = if is_landed_on_target {
                DVec3::ZERO
            } else {
                crate::relativity::exact_relative_rapidity(
                    rel_state.rapidity,
                    rel_state.velocity,
                    rel_state.beta,
                    rel_state.gamma,
                    target_vel,
                    c,
                )
            };
            nav.relative_speed = if is_landed_on_target {
                0.0
            } else {
                (c * rel_rapidity.length().tanh()).min(c)
            };

            // Radial velocity: rate of change of distance (closing if negative, opening if positive)
            // v_radial = - (v_rel . dir_to_target)
            let v_radial = -v_rel.dot(dir_to_target);
            nav.radial_velocity = if is_landed_on_target {
                0.0
            } else {
                v_radial
            };
            nav.closing = nav.radial_velocity < -0.5;

            // Lateral / tangential speed relative to line of sight
            let v_tangent = v_rel - dir_to_target * (-v_radial);
            nav.lateral_velocity = v_tangent.length();

            if nav.closing && v_radial.abs() > 0.5 {
                nav.eta_seconds = Some(dist / v_radial.abs());
            } else {
                nav.eta_seconds = None;
            }

            // Bearing angle relative to shuttle forward
            let forward = shuttle_tf.forward().as_dvec3();
            let cos_angle = forward.dot(dir_to_target).clamp(-1.0, 1.0);
            nav.bearing_deg = cos_angle.acos().to_degrees() as f32;

            // Exact cancellation-free f64 Relativistic Doppler Factor using target-relative rapidity
            // (so comoving with Terra/Phobos at lowered custom `c` correctly reports 1.00x [REST])
            let doppler = crate::relativity::relativistic_doppler_factor_from_rapidity(
                dir_to_target,
                rel_rapidity,
            ) as f32;
            nav.doppler_factor = doppler;

            // Line of Sight (LOS) Ray-Sphere Occlusion Check:
            // Check if any intervening celestial body blocks direct path to target
            let mut occluded_by = None;
            for (obs_ent, obs_target, obs_pos, ..) in targets.iter() {
                if *obs_ent == target_ent {
                    continue;
                }
                if obs_target.radius_m <= 0.0 {
                    continue;
                }

                let to_obs = crate::coords::relative_pos_compensated(
                    obs_pos.0,
                    shuttle_upos.0,
                    shuttle.position_residual,
                );
                let t = to_obs.dot(dir_to_target);

                // Line-of-sight ray-sphere intersection with safety corridor.
                // Measure perpendicular offset from whichever ray endpoint (shuttle or target) is closer
                // to the obstacle, avoiding `f64` catastrophic cancellation in `|to_obs|^2 - t^2` at kly scales.
                if t > 0.0 && t < dist {
                    let anchor_rel = if t > dist * 0.5 {
                        obs_pos.0 - target_upos.0
                    } else {
                        to_obs
                    };
                    let perp_vec = anchor_rel - dir_to_target * anchor_rel.dot(dir_to_target);
                    let dist_sq = perp_vec.length_squared();
                    let r_margin = obs_target.radius_m * 1.15; // 15% safety buffer
                    if dist_sq < r_margin * r_margin {
                        occluded_by = Some(obs_target.name.to_string());
                        break;
                    }
                }
            }
            nav.is_occluded = occluded_by.is_some();
            nav.occluded_by_name = occluded_by;

            if let Some(optics) = target_optics {
                nav.rest_temperature_k = Some(optics.rest_temperature_k);
                nav.perceived_temperature_k = Some(doppler * optics.rest_temperature_k);
            } else {
                nav.rest_temperature_k = None;
                nav.perceived_temperature_k = None;
            }
        } else {
            nav.radial_velocity = 0.0;
            nav.lateral_velocity = 0.0;
            nav.relative_speed = 0.0;
            nav.relative_velocity = DVec3::ZERO;
            nav.closing = false;
            nav.eta_seconds = None;
            nav.bearing_deg = 0.0;
            nav.rest_temperature_k = None;
            nav.perceived_temperature_k = None;
            nav.doppler_factor = 1.0;
            nav.is_occluded = false;
            nav.occluded_by_name = None;
        }
    } else {
        nav.target_entity = None;
        nav.target_name = "NO TARGET".to_string();
        nav.target_class = "N/A".to_string();
        nav.distance_m = 0.0;
        nav.altitude_m = None;
        nav.target_radius_m = 0.0;
        nav.is_occluded = false;
        nav.occluded_by_name = None;
        nav.radial_velocity = 0.0;
        nav.lateral_velocity = 0.0;
        nav.relative_speed = 0.0;
        nav.target_speed = 0.0;
        nav.relative_velocity = DVec3::ZERO;
        nav.closing = false;
        nav.eta_seconds = None;
        nav.bearing_deg = 0.0;
        nav.screen_pos = None;
        nav.is_in_front = false;
        nav.true_screen_pos = None;
        nav.true_is_in_front = false;
        nav.show_true_reticle = false;
        nav.reticle_pixel_offset = 0.0;
        nav.rest_temperature_k = None;
        nav.perceived_temperature_k = None;
        nav.doppler_factor = 1.0;
    }

    // Solve closest dominant celestial body proximity telemetry (always active, independent of target lock):
    // Uses surface altitude + `local_reference_priority_distance` so orbiting stations (Station Alpha, R=80m)
    // or tiny distant moons never override Terra while hovering over Terra's surface or at spawn.
    let mut closest_ent = None;
    let mut closest_name = None;
    let mut closest_score = f64::MAX;
    let mut closest_dist = f64::MAX;
    let mut closest_alt = None;
    let mut closest_radius = 0.0;

    let mut fallback_ent = None;
    let mut fallback_name = None;
    let mut fallback_dist = f64::MAX;
    let mut fallback_alt = None;
    let mut fallback_radius = 0.0;

    for (ent, target, pos, res_opt, _, _, ellipsoid_opt, tf_opt, _, body_opt) in targets.iter() {
        if target.radius_m > 0.0 {
            let body_lo = res_opt.map(|r| r.0).unwrap_or(DVec3::ZERO);
            let rel = -crate::coords::relative_pos_compensated(
                pos.0,
                shuttle_upos.0,
                shuttle.position_residual - body_lo,
            );
            let d = rel.length();
            let effective_r = if let (Some(ellipsoid), Some(tf)) = (ellipsoid_opt, tf_opt) {
                let to_shuttle = if d > 0.001 { rel / d } else { DVec3::Y };
                let local_dir = tf.rotation.as_dquat().inverse() * to_shuttle;
                ellipsoid.surface_radius_in_local_dir(local_dir)
            } else {
                target.radius_m
            };
            let alt = if shuttle.landed_body == Some(*ent) {
                0.0
            } else {
                (d - effective_r).max(0.0)
            };

            if alt < fallback_alt.unwrap_or(f64::MAX) {
                fallback_ent = Some(*ent);
                fallback_name = Some(target.name.to_string());
                fallback_dist = d;
                fallback_alt = Some(alt);
                fallback_radius = target.radius_m;
            }

            let mass_kg = body_opt.map(|b| b.mass_kg).unwrap_or(0.0);
            if let Some(score) = local_reference_priority_distance(
                *ent,
                alt,
                effective_r,
                mass_kg,
                nav.target_entity,
            ) {
                if score < closest_score {
                    closest_score = score;
                    closest_dist = d;
                    closest_ent = Some(*ent);
                    closest_name = Some(target.name.to_string());
                    closest_alt = Some(alt);
                    closest_radius = target.radius_m;
                }
            }
        }
    }

    if closest_ent.is_some() {
        nav.closest_body_entity = closest_ent;
        nav.closest_body_name = closest_name;
        nav.closest_altitude_m = closest_alt;
        nav.closest_distance_m = closest_dist;
        nav.closest_body_radius_m = closest_radius;
    } else {
        nav.closest_body_entity = fallback_ent;
        nav.closest_body_name = fallback_name;
        nav.closest_altitude_m = fallback_alt;
        nav.closest_distance_m = fallback_dist;
        nav.closest_body_radius_m = fallback_radius;
    }
}

/// Computes the effective local-frame priority distance (meters, lower wins) for selecting the
/// dominant nearby reference body (shared by `nav.closest_body_*`, `PreBraking`, and manual `[X]` Brake):
/// - Uses **surface altitude** (`alt = (d - effective_r).max(0.0)`) rather than center-to-center distance
///   so hovering near Terra's surface is never beaten by an orbiting station thousands of km away.
/// - Excludes tiny low-mass satellites/asteroid moons (`effective_r < 50 km && mass_kg < 1e20`, e.g.
///   Station Alpha `R = 80 m`, Phobos `R = 11 km`, Deimos `R = 6 km`) until genuinely within local
///   close-approach / docking distance (`max(25 * R, 130 km)` — covers the full Station Alpha slalom
///   park without interfering with Terra spawn 2,300 km above or low Terra orbit), while stellar-mass
///   compact objects (Neutron Star `R = 11.5 km`, Black Hole `R = 28.4 km`) always remain dominant.
#[inline]
pub fn local_reference_priority_distance(
    _entity: Entity,
    surface_alt_m: f64,
    effective_radius_m: f64,
    mass_kg: f64,
    _locked_target: Option<Entity>,
) -> Option<f64> {
    if effective_radius_m < 50_000.0 && mass_kg < 1e20 {
        let local_zone = (effective_radius_m * 25.0).max(130_000.0);
        if surface_alt_m > local_zone {
            return None;
        }
    }
    Some(surface_alt_m)
}

/// Computes screen-space projections for both the apparent aberrated targeting reticle
/// and the true geometric rest-frame targeting reticle.
pub fn update_target_screen_position_system(
    camera_query: Query<(&Camera, &Transform), With<crate::camera::SpaceCamera>>,
    targets_query: Query<(&Transform, &UniversalPosition), With<NavTarget>>,
    shuttle_query: Query<(&UniversalPosition, &Shuttle), With<Shuttle>>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    mut nav: ResMut<NavigationComputer>,
) {
    let Ok((camera, cam_tf)) = camera_query.get_single() else {
        return;
    };
    let cam_global = GlobalTransform::from(*cam_tf);

    let Ok((shuttle_upos, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let Some(target_ent) = nav.target_entity else {
        nav.screen_pos = None;
        nav.is_in_front = false;
        nav.true_screen_pos = None;
        nav.true_is_in_front = false;
        nav.show_true_reticle = false;
        nav.reticle_pixel_offset = 0.0;
        return;
    };

    if let Ok((target_tf, target_upos)) = targets_query.get(target_ent) {
        let cam_forward = cam_global.forward();
        let cam_pos = cam_global.translation();

        // 1. Apparent visual target position (with aberration applied by floating_origin_system).
        // Use safe f64 normalization so interstellar coordinates (> 1.95 kly) never overflow f32::MAX in length_squared().
        let apparent_rel_f64 = target_tf.translation.as_dvec3() - cam_pos.as_dvec3();
        let apparent_dist_f64 = apparent_rel_f64.length();
        let to_apparent = if apparent_dist_f64 > 1e-3 {
            (apparent_rel_f64 / apparent_dist_f64).as_vec3()
        } else {
            Vec3::ZERO
        };
        nav.is_in_front = cam_forward.dot(to_apparent) > 0.0;

        if nav.is_in_front {
            let proj_point = if apparent_dist_f64 > 100_000.0 {
                cam_pos + to_apparent * 100_000.0
            } else {
                target_tf.translation
            };
            nav.screen_pos = camera.world_to_viewport(&cam_global, proj_point).ok();
        } else {
            nav.screen_pos = None;
        }

        // 2. True geometric target position in universal rest frame (unaberrated)
        let true_rel_pos = crate::coords::relative_pos_compensated(
            target_upos.0,
            shuttle_upos.0,
            shuttle.position_residual,
        );
        let true_dist = true_rel_pos.length();
        let mut to_true = Vec3::ZERO;

        if true_dist > 0.001 {
            let true_dir = (true_rel_pos / true_dist).as_vec3();
            let proj_point = if true_dist > 100_000.0 {
                cam_pos + true_dir * 100_000.0
            } else {
                true_dir * (true_dist as f32)
            };

            to_true = (proj_point - cam_pos).normalize_or_zero();
            nav.true_is_in_front = cam_forward.dot(to_true) > 0.0;

            if nav.true_is_in_front {
                nav.true_screen_pos = camera.world_to_viewport(&cam_global, proj_point).ok();
            } else {
                nav.true_screen_pos = None;
            }
        } else {
            nav.true_screen_pos = None;
            nav.true_is_in_front = false;
        }

        // 3. Dual reticle activation:
        // Enable the Amber [TRUE] reticle (and [APPARENT] label) whenever aberration produces a meaningful
        // separation — EITHER on-screen pixel offset >= threshold OR 3D angular separation >= 0.8 deg.
        // This guarantees turning around to look behind you still shows the Amber [TRUE] bracket even when
        // the aberrated [APPARENT] mirage has been pulled all the way in front of the ship.
        if optics.aberration_enabled && to_apparent.length_squared() > 0.5 && to_true.length_squared() > 0.5 {
            let angular_sep_deg = to_apparent.dot(to_true).clamp(-1.0, 1.0).acos().to_degrees();
            if let (Some(pos_app), Some(pos_true)) = (nav.screen_pos, nav.true_screen_pos) {
                let offset = pos_app.distance(pos_true);
                nav.reticle_pixel_offset = offset;
                nav.show_true_reticle =
                    offset >= ABERRATION_RETICLE_MIN_PIXEL_OFFSET || angular_sep_deg >= 0.8;
            } else {
                nav.reticle_pixel_offset = 0.0;
                nav.show_true_reticle = angular_sep_deg >= 0.8;
            }
        } else {
            nav.reticle_pixel_offset = 0.0;
            nav.show_true_reticle = false;
        }
    } else {
        nav.screen_pos = None;
        nav.is_in_front = false;
        nav.true_screen_pos = None;
        nav.true_is_in_front = false;
        nav.show_true_reticle = false;
        nav.reticle_pixel_offset = 0.0;
    }
}

/// Spawns the HUD reticle UI elements
pub fn setup_navigation_ui(mut commands: Commands, asset_server: Res<AssetServer>) {
    let font_mono = asset_server.load("fonts/DejaVuSansMono.ttf");

    // 1. Primary Apparent Target Reticle (Cyan/Green bracket tracking the aberrated visual image)
    commands
        .spawn((
            TargetReticleUi,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(52.0),
                height: Val::Px(52.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.5)),
                display: Display::None,
                ..default()
            },
            BorderColor(Color::srgba(0.2, 0.9, 1.0, 0.85)),
        ))
        .with_children(|parent| {
            parent.spawn((
                TargetReticleText,
                Text::new(""),
                TextFont {
                    font: font_mono.clone(),
                    font_size: 11.5,
                    ..default()
                },
                TextLayout::new_with_justify(JustifyText::Center),
                TextColor(Color::srgb(0.3, 1.0, 0.6)),
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(56.0),
                    left: Val::Px(-84.0), // Center 220px wide label under 52px bracket
                    width: Val::Px(220.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ));
        });

    // 2. Secondary True Geometric Rest-Frame Reticle (Amber bracket tracking where target physically is)
    commands
        .spawn((
            TrueTargetReticleUi,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(52.0),
                height: Val::Px(52.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.5)),
                display: Display::None,
                ..default()
            },
            BorderColor(Color::srgba(1.0, 0.78, 0.2, 0.9)), // Amber / Gold indicator
        ))
        .with_children(|parent| {
            parent.spawn((
                TrueTargetReticleText,
                Text::new(""),
                TextFont {
                    font: font_mono,
                    font_size: 11.5,
                    ..default()
                },
                TextLayout::new_with_justify(JustifyText::Center),
                TextColor(Color::srgb(1.0, 0.82, 0.3)),
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(56.0),
                    left: Val::Px(-84.0),
                    width: Val::Px(220.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ));
        });

    // 3. Subtle close-range Black Hole Singularity center (r = 0) pinpoint
    commands
        .spawn((
            SingularityMarkerUi,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(12.0),
                height: Val::Px(12.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.2)),
                display: Display::None,
                ..default()
            },
            BorderColor(Color::srgba(1.0, 0.35, 0.65, 0.85)),
            BorderRadius::MAX,
        ))
        .with_children(|parent| {
            parent.spawn((
                Node {
                    width: Val::Px(4.0),
                    height: Val::Px(4.0),
                    ..default()
                },
                BackgroundColor(Color::srgba(1.0, 0.88, 0.96, 0.96)),
                BorderRadius::MAX,
            ));
        });
}

/// Updates position and visibility of both the apparent holographic reticle and the true rest-frame reticle
pub fn update_navigation_reticle_system(
    nav: Res<NavigationComputer>,
    hud_state: Option<Res<crate::ui::HudDisplayState>>,
    mut reticle_query: Query<(&mut Node, &mut BorderColor), (With<TargetReticleUi>, Without<TrueTargetReticleUi>)>,
    mut text_query: Query<&mut Text, (With<TargetReticleText>, Without<TrueTargetReticleText>)>,
    mut true_reticle_query: Query<&mut Node, (With<TrueTargetReticleUi>, Without<TargetReticleUi>)>,
    mut true_text_query: Query<&mut Text, (With<TrueTargetReticleText>, Without<TargetReticleText>)>,
) {
    if hud_state.as_ref().map_or(false, |h| h.mode == crate::ui::HudDisplayMode::Hidden) {
        if let Ok((mut node, _)) = reticle_query.get_single_mut() {
            if node.as_ref().display != Display::None {
                node.display = Display::None;
            }
        }
        if let Ok(mut true_node) = true_reticle_query.get_single_mut() {
            if true_node.as_ref().display != Display::None {
                true_node.display = Display::None;
            }
        }
        return;
    }

    // 1. Primary Apparent Reticle (all Node/BorderColor/Text writes change-gated to prevent Taffy/CosmicText churn)
    if let (Ok((mut node, mut border_color)), Ok(mut label)) = (
        reticle_query.get_single_mut(),
        text_query.get_single_mut(),
    ) {
        if let (Some(pos), true) = (nav.screen_pos, nav.is_in_front) {
            let target_left = (pos.x - 26.0).round();
            let target_top = (pos.y - 26.0).round();
            let pos_changed = match (node.as_ref().left, node.as_ref().top) {
                (Val::Px(l), Val::Px(t)) => (l - target_left).abs() >= 0.5 || (t - target_top).abs() >= 0.5,
                _ => true,
            };
            if node.as_ref().display != Display::Flex || pos_changed {
                node.display = Display::Flex;
                node.left = Val::Px(target_left);
                node.top = Val::Px(target_top);
            }

            let dist_str = format_nav_distance(nav.distance_m);
            let (new_label, new_border) = if nav.is_occluded {
                let obs_name = nav.occluded_by_name.as_deref().unwrap_or("OBSTACLE");
                (
                    format!("{}\n[{} • BLOCKED BY {}]", nav.target_name, dist_str, obs_name.to_uppercase()),
                    BorderColor(Color::srgba(1.0, 0.45, 0.1, 0.95)),
                )
            } else {
                let border = if nav.closing {
                    BorderColor(Color::srgba(0.2, 1.0, 0.4, 0.9))
                } else {
                    BorderColor(Color::srgba(0.2, 0.85, 1.0, 0.85))
                };
                let text = if nav.show_true_reticle {
                    format!("{}\n[{} • APPARENT]", nav.target_name, dist_str)
                } else {
                    format!("{}\n[{}]", nav.target_name, dist_str)
                };
                (text, border)
            };
            if label.as_ref().0 != new_label {
                label.0 = new_label;
            }
            border_color.set_if_neq(new_border);
        } else if node.as_ref().display != Display::None {
            node.display = Display::None;
        }
    }

    // 2. Secondary True Geometric Rest-Frame Reticle
    if let (Ok(mut true_node), Ok(mut true_label)) = (
        true_reticle_query.get_single_mut(),
        true_text_query.get_single_mut(),
    ) {
        if nav.show_true_reticle && nav.true_is_in_front && nav.true_screen_pos.is_some() {
            let pos = nav.true_screen_pos.unwrap();
            let target_left = (pos.x - 26.0).round();
            let target_top = (pos.y - 26.0).round();
            let pos_changed = match (true_node.as_ref().left, true_node.as_ref().top) {
                (Val::Px(l), Val::Px(t)) => (l - target_left).abs() >= 0.5 || (t - target_top).abs() >= 0.5,
                _ => true,
            };
            if true_node.as_ref().display != Display::Flex || pos_changed {
                true_node.display = Display::Flex;
                true_node.left = Val::Px(target_left);
                true_node.top = Val::Px(target_top);
            }

            let new_true_label = if nav.reticle_pixel_offset >= ABERRATION_RETICLE_MIN_PIXEL_OFFSET {
                format!("TRUE POSITION\n[Δ{:.0}px REST FRAME]", nav.reticle_pixel_offset)
            } else {
                "TRUE POSITION\n[REST FRAME]".to_string()
            };
            if true_label.as_ref().0 != new_true_label {
                true_label.0 = new_true_label;
            }
        } else if true_node.as_ref().display != Display::None {
            true_node.display = Display::None;
        }
    }
}

/// Returns the clamped world-space projection point for a Black Hole singularity (`r = 0`)
/// if the ship is within `30 r_s` and the apparent center lies in front of the camera.
fn singularity_marker_proj_point(
    bh_upos: DVec3,
    bh_translation: Vec3,
    compact: &crate::raytrace::GravitatingCompactObject,
    physical_radius_opt: Option<f64>,
    shuttle_upos: DVec3,
    shuttle_residual: DVec3,
    cam_pos: Vec3,
    cam_forward: Vec3,
    c_now: f64,
) -> Option<(f64, Vec3)> {
    let r_s = compact.schwarzschild_radius_m(c_now);
    let r_phys = physical_radius_opt.unwrap_or(11_500.0);
    let is_bh = compact.kind == crate::gr::CompactObjectKind::BlackHole || r_s >= r_phys;
    if !is_bh || r_s <= 1.0 {
        return None;
    }

    let true_dist = crate::coords::relative_pos_compensated(bh_upos, shuttle_upos, shuttle_residual)
        .length();
    let r_u = true_dist / r_s;
    if r_u > 30.0 {
        return None;
    }

    let rel_f64 = bh_translation.as_dvec3() - cam_pos.as_dvec3();
    let dist_render = rel_f64.length();
    if dist_render <= 1e-3 {
        return None;
    }
    let dir = (rel_f64 / dist_render).as_vec3();
    if cam_forward.dot(dir) <= 0.0 {
        return None;
    }

    let proj_point = if dist_render > 100_000.0 {
        cam_pos + dir * 100_000.0
    } else {
        bh_translation
    };
    Some((r_u, proj_point))
}

/// Shows a subtle pinpoint HUD marker at the apparent center (`r = 0` singularity) of the nearest
/// Black Hole whenever the ship is within `30 r_s` — even when the Black Hole is not targeted.
pub fn update_singularity_marker_system(
    camera_query: Query<(&Camera, &Transform), With<crate::camera::SpaceCamera>>,
    shuttle_query: Query<(&UniversalPosition, &Shuttle), With<Shuttle>>,
    bh_query: Query<(
        &UniversalPosition,
        &Transform,
        &crate::raytrace::GravitatingCompactObject,
        Option<&crate::celestial::CelestialBody>,
    )>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    hud_state: Option<Res<crate::ui::HudDisplayState>>,
    mut marker_query: Query<
        &mut Node,
        (
            With<SingularityMarkerUi>,
            Without<TargetReticleUi>,
            Without<TrueTargetReticleUi>,
        ),
    >,
) {
    let Ok(mut marker_node) = marker_query.get_single_mut() else {
        return;
    };

    if hud_state
        .as_ref()
        .map_or(false, |h| h.mode == crate::ui::HudDisplayMode::Hidden)
    {
        if marker_node.as_ref().display != Display::None {
            marker_node.display = Display::None;
        }
        return;
    }

    let Ok((camera, cam_tf)) = camera_query.get_single() else {
        return;
    };
    let Ok((shuttle_upos, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let c_now = config
        .as_ref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);
    let cam_global = GlobalTransform::from(*cam_tf);
    let cam_forward = cam_global.forward().as_vec3();
    let cam_pos = cam_global.translation();

    let mut best_screen_pos: Option<Vec2> = None;
    let mut best_ru = f64::INFINITY;

    for (bh_upos, bh_tf, compact, body_opt) in bh_query.iter() {
        let Some((r_u, proj_point)) = singularity_marker_proj_point(
            bh_upos.0,
            bh_tf.translation,
            compact,
            body_opt.map(|b| b.physical_radius),
            shuttle_upos.0,
            shuttle.position_residual,
            cam_pos,
            cam_forward,
            c_now,
        ) else {
            continue;
        };
        if r_u >= best_ru {
            continue;
        }

        if let Ok(screen_pos) = camera.world_to_viewport(&cam_global, proj_point) {
            best_ru = r_u;
            best_screen_pos = Some(screen_pos);
        }
    }

    if let Some(pos) = best_screen_pos {
        let target_left = (pos.x - 6.0).round();
        let target_top = (pos.y - 6.0).round();
        let pos_changed = match (marker_node.as_ref().left, marker_node.as_ref().top) {
            (Val::Px(l), Val::Px(t)) => {
                (l - target_left).abs() >= 0.5 || (t - target_top).abs() >= 0.5
            }
            _ => true,
        };
        if marker_node.as_ref().display != Display::Flex || pos_changed {
            marker_node.display = Display::Flex;
            marker_node.left = Val::Px(target_left);
            marker_node.top = Val::Px(target_top);
        }
    } else if marker_node.as_ref().display != Display::None {
        marker_node.display = Display::None;
    }
}

/// IAU Julian year duration in seconds (exact: 365.25 days)
pub const SECONDS_PER_JULIAN_YEAR: f64 = 31_557_600.0;

/// Exact IAU Light-Year in meters (c * 1 Julian year ≈ 9.4607e15 m ≈ 63,241.077 AU)
pub const LIGHT_YEAR_METERS: f64 = 299_792_458.0 * SECONDS_PER_JULIAN_YEAR;

/// Formats distance dynamically into meters, kilometers, astronomical light units (ls, lm, lh, ld, ly, kly) and AU
pub fn format_nav_distance(dist_m: f64) -> String {
    let au = crate::celestial::ASTRONOMICAL_UNIT;
    let c = 299_792_458.0;
    if dist_m < 10_000.0 {
        format!("{:.0} m", dist_m)
    } else if dist_m < 10_000_000.0 {
        format!("{:.1} km", dist_m / 1000.0)
    } else if dist_m >= LIGHT_YEAR_METERS {
        let ly = dist_m / LIGHT_YEAR_METERS;
        if ly >= 1_000.0 {
            format!("{:.2} kly", ly / 1_000.0)
        } else {
            format!("{:.2} ly", ly)
        }
    } else if dist_m >= au * 0.1 {
        let ls = dist_m / c;
        let au_val = dist_m / au;
        if ls >= 86_400.0 {
            let ld = ls / 86_400.0;
            format!("{:.2} AU ({:.2} ld)", au_val, ld)
        } else if ls >= 3_600.0 {
            let lh = ls / 3_600.0;
            format!("{:.2} AU ({:.2} lh)", au_val, lh)
        } else if ls >= 60.0 {
            let lm = ls / 60.0;
            format!("{:.2} AU ({:.1} lm)", au_val, lm)
        } else {
            format!("{:.3} AU ({:.1} ls)", au_val, ls)
        }
    } else {
        let ls = dist_m / c;
        format!("{:.0} km ({:.2} ls)", dist_m / 1000.0, ls)
    }
}

/// Formats ETA with fixed-width digital-clock space-padded fields so digits never jump horizontally
/// (`02m 05s`, ` 1h 01m 05s`, `  1d  1h 01m 05s`, `   1y   9d  5h 25m`).
pub fn format_eta(eta_secs: f64) -> String {
    let clamped = eta_secs.max(0.0);
    if clamped >= SECONDS_PER_JULIAN_YEAR {
        let years = (clamped / SECONDS_PER_JULIAN_YEAR).floor() as u64;
        let rem_secs = (clamped - (years as f64) * SECONDS_PER_JULIAN_YEAR).max(0.0) as u64;
        let days = rem_secs / 86400;
        let hours = (rem_secs % 86400) / 3600;
        let mins = (rem_secs % 3600) / 60;
        return format!("{:>4}y {:>3}d {:>2}h {:02}m", years, days, hours, mins);
    }
    let total_secs = clamped as u64;
    let days = total_secs / 86400;
    let hours = (total_secs % 86400) / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if days > 0 {
        format!("{:>3}d {:>2}h {:02}m {:02}s", days, hours, mins, secs)
    } else if hours > 0 {
        format!("{:>2}h {:02}m {:02}s", hours, mins, secs)
    } else {
        format!("{:02}m {:02}s", mins, secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::DVec3;

    #[test]
    fn test_format_nav_distance() {
        let au = crate::celestial::ASTRONOMICAL_UNIT;
        assert_eq!(format_nav_distance(500.0), "500 m");
        assert_eq!(format_nav_distance(15_000.0), "15.0 km");
        assert_eq!(format_nav_distance(150_000_000_000.0), "1.00 AU (8.3 lm)");
        assert_eq!(format_nav_distance(40.0 * au), "40.00 AU (5.54 lh)");
        assert_eq!(format_nav_distance(500.0 * au), "500.00 AU (2.89 ld)");
        assert_eq!(format_nav_distance(4.24 * LIGHT_YEAR_METERS), "4.24 ly");
        assert_eq!(format_nav_distance(2_500.0 * LIGHT_YEAR_METERS), "2.50 kly");
    }

    #[test]
    fn test_format_eta() {
        assert_eq!(format_eta(45.0), "00m 45s");
        assert_eq!(format_eta(125.0), "02m 05s");
        assert_eq!(format_eta(3665.0), " 1h 01m 05s");
        assert_eq!(format_eta(90065.0), "  1d  1h 01m 05s");
        assert_eq!(
            format_eta(1.0 * SECONDS_PER_JULIAN_YEAR + 9.0 * 86400.0 + 5.0 * 3600.0 + 25.0 * 60.0),
            "   1y   9d  5h 25m"
        );
    }

    #[test]
    fn test_autopilot_locks_target_cycling() {
        let mut app = App::new();
        let mut keyboard = ButtonInput::<KeyCode>::default();
        keyboard.press(KeyCode::KeyT); // Attempt to cycle target
        app.insert_resource(keyboard);
        app.insert_resource(NavigationComputer {
            selected_index: Some(0),
            ..default()
        });

        // Spawn targets
        app.world_mut().spawn((
            NavTarget { name: "Target 1", classification: "Planet", radius_m: 1000.0 },
            UniversalPosition(DVec3::new(0.0, 0.0, 1000.0)),
        ));
        app.world_mut().spawn((
            NavTarget { name: "Target 2", classification: "Moon", radius_m: 500.0 },
            UniversalPosition(DVec3::new(0.0, 0.0, 2000.0)),
        ));

        // Spawn shuttle in Lorentz Autopilot mode
        app.world_mut().spawn((
            Shuttle {
                autopilot_mode: crate::flight::AutopilotMode::Lorentz,
                ..default()
            },
            UniversalPosition::default(),
            Transform::default(),
            RelativisticState::default(),
        ));

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        // During autonomous flight, pressing T must NOT change target.
        assert_eq!(nav.selected_index, Some(0));
    }

    #[test]
    fn test_relative_velocity_and_closing_rate() {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(NavigationComputer {
            selected_index: Some(0),
            ..default()
        });

        // Target: Moon orbiting at (0, 0, 30_000 m/s) at distance 100,000 m along +Z
        app.world_mut().spawn((
            NavTarget { name: "Luna", classification: "Moon", radius_m: 1_737_400.0 },
            UniversalPosition(DVec3::new(0.0, 0.0, 100_000.0)),
            crate::celestial::BodyVelocity(DVec3::new(0.0, 0.0, 30_000.0)),
        ));

        // Shuttle moving at (0, 100.0, 30_500 m/s)
        // Relative velocity v_shuttle - v_target = (0, 100.0, 500.0)
        // Closing towards target (target is at +Z, shuttle is approaching at 500 m/s along Z)
        let c = 299_792_458.0;
        let v_shuttle = DVec3::new(0.0, 100.0, 30_500.0);
        let rap = crate::relativity::rapidity_from_velocity(v_shuttle, c);

        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
            RelativisticState {
                rapidity: rap,
                velocity: v_shuttle,
                ..default()
            },
        ));

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert!((nav.target_speed - 30_000.0).abs() < 1e-3, "Target speed must be 30,000 m/s, got {}", nav.target_speed);
        // Relative velocity magnitude: sqrt(100^2 + 500^2) = sqrt(260000) ~ 509.90 m/s
        let expected_rel_speed = (100.0_f64.powi(2) + 500.0_f64.powi(2)).sqrt();
        assert!((nav.relative_speed - expected_rel_speed).abs() < 1e-2, "Relative speed must be ~509.9 m/s, got {}", nav.relative_speed);
        // Radial velocity towards target: distance is decreasing at 500 m/s -> -500 m/s
        assert!((nav.radial_velocity - (-500.0)).abs() < 1e-2, "Radial velocity must be -500 m/s, got {}", nav.radial_velocity);
        assert!(nav.closing, "Target should be closing");
        // Lateral velocity: 100 m/s
        assert!((nav.lateral_velocity - 100.0).abs() < 1e-2, "Lateral drift must be 100 m/s, got {}", nav.lateral_velocity);
    }

    #[test]
    fn test_surface_altitude_and_touchdown() {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(NavigationComputer {
            selected_index: Some(0),
            ..default()
        });

        let moon_radius = 1_737_400.0;
        let moon_center_dist = moon_radius + 5_000.0; // 5,000 m (5 km) above surface

        // Target: Moon
        app.world_mut().spawn((
            NavTarget { name: "Luna", classification: "Moon", radius_m: moon_radius },
            UniversalPosition(DVec3::new(0.0, 0.0, moon_center_dist)),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ));

        // Shuttle at origin
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
            RelativisticState::default(),
        ));

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert!((nav.distance_m - moon_center_dist).abs() < 1e-2, "Center distance must be 1,742,400 m");
        assert_eq!(nav.target_radius_m, moon_radius);
        assert!(nav.altitude_m.is_some(), "Altitude must be computed for bodies with radius");
        let alt = nav.altitude_m.unwrap();
        assert!((alt - 5_000.0).abs() < 1e-2, "Surface altitude must be 5,000 m, got {alt}");
    }

    #[test]
    fn test_haumea_ellipsoid_landed_zero_altitude_stability() {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(NavigationComputer {
            selected_index: Some(0),
            ..default()
        });

        let a = 1_161_000.0;
        let b = 513_000.0;
        let c = 852_000.0;
        let haumea_ellipsoid = crate::celestial::EllipsoidRadii::new(a, b, c);

        let haumea_ent = app.world_mut().spawn((
            NavTarget { name: "Haumea", classification: "Dwarf Planet", radius_m: 816_000.0 },
            UniversalPosition(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
            haumea_ellipsoid,
            Transform::from_rotation(Quat::IDENTITY),
        )).id();

        // Shuttle landed on Haumea
        app.world_mut().spawn((
            Shuttle {
                landed_body: Some(haumea_ent),
                landed_local_normal: DVec3::Y,
                ..default()
            },
            UniversalPosition(DVec3::new(0.0, b, 0.0)),
            Transform::default(),
            RelativisticState::default(),
        ));

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert_eq!(nav.target_entity, Some(haumea_ent));
        assert_eq!(nav.altitude_m, Some(0.0), "Landed altitude on targeted ellipsoid must be exactly 0.0 m");
        assert_eq!(nav.closest_altitude_m, Some(0.0), "Closest body altitude must be exactly 0.0 m");
        assert_eq!(nav.radial_velocity, 0.0, "Landed radial velocity must be 0.0 m/s");
    }

    #[test]
    fn test_line_of_sight_occlusion() {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        // Select Luna (index 1)
        app.insert_resource(NavigationComputer {
            selected_index: Some(1),
            ..default()
        });

        let earth_radius = 6_371_000.0;
        let moon_radius = 1_737_400.0;

        // Obstacle: Earth at (0, 0, 20_000_000.0)
        app.world_mut().spawn((
            NavTarget { name: "Earth", classification: "Planet", radius_m: earth_radius },
            UniversalPosition(DVec3::new(0.0, 0.0, 20_000_000.0)),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ));

        // Target: Luna at (0, 0, 384_000_000.0) directly behind Earth
        app.world_mut().spawn((
            NavTarget { name: "Luna", classification: "Moon", radius_m: moon_radius },
            UniversalPosition(DVec3::new(0.0, 0.0, 384_000_000.0)),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ));

        // Shuttle at origin (0, 0, 0)
        let shuttle_entity = app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::default(),
            RelativisticState::default(),
        )).id();

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert!(nav.is_occluded, "Luna behind Earth must be flagged as occluded");
        assert_eq!(nav.occluded_by_name.as_deref(), Some("Earth"), "Occluding body name must be Earth");

        // Now move the shuttle sideways to (50,000,000, 0, 0) where LOS to Luna is clear
        let mut shuttle_pos = app.world_mut().get_mut::<UniversalPosition>(shuttle_entity).unwrap();
        shuttle_pos.0 = DVec3::new(50_000_000.0, 0.0, 0.0);

        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert!(!nav.is_occluded, "Luna from offset angle must not be occluded");
        assert_eq!(nav.occluded_by_name, None);

        // Verify the 15% safety buffer:
        // Ray passing close to Earth limb within 1.15 corridor triggers occlusion
        let mut shuttle_pos = app.world_mut().get_mut::<UniversalPosition>(shuttle_entity).unwrap();
        shuttle_pos.0 = DVec3::new(earth_radius * 1.08, 0.0, 0.0);
        app.update();
        let nav = app.world().resource::<NavigationComputer>();
        assert!(nav.is_occluded, "Ray passing at 1.08x radius must be flagged by 1.15 safety corridor");

        // Ray passing well outside 1.15 corridor (X = 1.30x Earth radius -> dist ~ 1.23x R at Earth) is clear
        let mut shuttle_pos = app.world_mut().get_mut::<UniversalPosition>(shuttle_entity).unwrap();
        shuttle_pos.0 = DVec3::new(earth_radius * 1.30, 0.0, 0.0);
        app.update();
        let nav = app.world().resource::<NavigationComputer>();
        assert!(!nav.is_occluded, "Ray passing at 1.30x radius must not be occluded");
    }

    #[test]
    fn test_closest_body_proximity_telemetry() {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        // Target is Sol (index 0 in astronomical hierarchy) at (0, 0, 150_000_000_000.0)
        app.insert_resource(NavigationComputer {
            selected_index: Some(0),
            ..default()
        });

        let venus_radius = 6_051_800.0;
        let sol_radius = 696_340_000.0;

        // Closest body: Venus at (0, 0, 0)
        let venus_ent = app.world_mut().spawn((
            NavTarget { name: "Venus", classification: "Planet", radius_m: venus_radius },
            UniversalPosition(DVec3::ZERO),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        )).id();

        // Target: Sol far away
        app.world_mut().spawn((
            NavTarget { name: "Sol", classification: "Star", radius_m: sol_radius },
            UniversalPosition(DVec3::new(0.0, 0.0, 150_000_000_000.0)),
            crate::celestial::BodyVelocity(DVec3::ZERO),
        ));

        // Shuttle at (0, 0, venus_radius + 1_250.0) -> altitude 1,250 m above Venus
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(0.0, 0.0, venus_radius + 1_250.0)),
            Transform::default(),
            RelativisticState::default(),
        ));

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        // Target is Sol
        assert_eq!(nav.target_name, "Sol");
        // But closest body is Venus
        assert_eq!(nav.closest_body_entity, Some(venus_ent));
        assert_eq!(nav.closest_body_name.as_deref(), Some("Venus"));
        assert!(nav.closest_altitude_m.is_some());
        let alt = nav.closest_altitude_m.unwrap();
        assert!((alt - 1_250.0).abs() < 1e-2, "Closest altitude above Venus must be 1,250 m, got {alt}");
    }

    #[test]
    fn test_point_and_select_target_ahead() {
        let mut app = App::new();
        let mut kb = ButtonInput::<KeyCode>::default();
        kb.press(KeyCode::KeyG); // Press 'G' to select target under crosshairs
        app.insert_resource(kb);
        app.insert_resource(ButtonInput::<MouseButton>::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(NavigationComputer::default());

        // Spawn Target 1 off to the side (+X: 10,000, 0, 0)
        app.world_mut().spawn((
            NavTarget { name: "Target 1", classification: "Planet", radius_m: 1000.0 },
            UniversalPosition(DVec3::new(10_000.0, 0.0, 0.0)),
        ));

        // Spawn Target 2 straight ahead (+Z: 0, 0, 10,000)
        app.world_mut().spawn((
            NavTarget { name: "Target 2", classification: "Moon", radius_m: 500.0 },
            UniversalPosition(DVec3::new(0.0, 0.0, 10_000.0)),
        ));

        // Shuttle at origin looking at +Z (rotated 180 deg around Y so forward -Z points at +Z)
        let rot_to_pos_z = Quat::from_rotation_y(std::f32::consts::PI);
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::from_rotation(rot_to_pos_z),
            RelativisticState::default(),
        ));

        // Camera looking at +Z
        app.world_mut().spawn((
            crate::camera::SpaceCamera::default(),
            Camera::default(),
            Transform::from_rotation(rot_to_pos_z),
            GlobalTransform::default(),
        ));

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        // Target 2 is straight ahead in camera view, so 'G' must select Target 2 (index 1)
        assert_eq!(nav.selected_index, Some(1), "Point & Select with 'G' must lock onto target ahead in crosshairs");
        assert_eq!(nav.target_name, "Target 2");

        // Shift + G clears selection
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.release(KeyCode::KeyG);
            kb.press(KeyCode::ShiftLeft);
            kb.press(KeyCode::KeyG);
        }
        app.update();
        let nav2 = app.world().resource::<NavigationComputer>();
        assert_eq!(nav2.selected_index, None, "Shift + G must clear target selection");
    }

    #[test]
    fn test_pending_target_entity_and_t_cycling_no_lockup() {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.insert_resource(NavigationComputer::default());

        let t1 = app.world_mut().spawn((
            NavTarget { name: "Earth", classification: "Terrestrial", radius_m: 6_371_000.0 },
            UniversalPosition(DVec3::new(100.0, 0.0, 0.0)),
        )).id();

        let t2 = app.world_mut().spawn((
            NavTarget { name: "Mars", classification: "Terrestrial", radius_m: 3_389_500.0 },
            UniversalPosition(DVec3::new(200.0, 0.0, 0.0)),
        )).id();

        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::ZERO),
            Transform::IDENTITY,
            RelativisticState::default(),
        ));

        app.add_systems(Update, navigation_targeting_system);

        // 1. External UI (e.g. Radar map click) requests Mars (t2)
        app.world_mut().resource_mut::<NavigationComputer>().pending_target_entity = Some(t2);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert_eq!(nav.target_entity, Some(t2));
        assert_eq!(nav.target_name, "Mars");
        assert_eq!(nav.selected_index, Some(1));

        // 2. Press 'T' to cycle target. It must switch to Earth (index 0) without being reverted.
        {
            let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            kb.press(KeyCode::KeyT);
        }
        app.update();

        let nav_after_t = app.world().resource::<NavigationComputer>();
        assert_eq!(nav_after_t.selected_index, Some(0), "'T' must advance target cycle without getting stuck");
        assert_eq!(nav_after_t.target_name, "Earth");
        assert_eq!(nav_after_t.target_entity, Some(t1));
    }

    #[test]
    fn test_autopilot_blocks_radar_target_selection() {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.insert_resource(NavigationComputer {
            selected_index: Some(0),
            ..default()
        });

        let t1 = app.world_mut().spawn((
            NavTarget { name: "Earth", classification: "Terrestrial", radius_m: 6_371_000.0 },
            UniversalPosition(DVec3::new(100.0, 0.0, 0.0)),
        )).id();

        let t2 = app.world_mut().spawn((
            NavTarget { name: "Mars", classification: "Terrestrial", radius_m: 3_389_500.0 },
            UniversalPosition(DVec3::new(200.0, 0.0, 0.0)),
        )).id();

        let shuttle_ent = app.world_mut().spawn((
            Shuttle {
                autopilot_mode: crate::flight::AutopilotMode::Hyperdrive,
                ..default()
            },
            UniversalPosition(DVec3::ZERO),
            Transform::IDENTITY,
            RelativisticState::default(),
        )).id();

        app.add_systems(Update, navigation_targeting_system);
        app.update();

        // Target should be Earth (t1) initially
        let nav = app.world().resource::<NavigationComputer>();
        assert_eq!(nav.target_entity, Some(t1));

        // Attempt to select Mars (t2) via radar map click during Hyperdrive autopilot
        app.world_mut().resource_mut::<NavigationComputer>().pending_target_entity = Some(t2);
        app.update();

        // Autopilot must block target change.
        let nav_blocked = app.world().resource::<NavigationComputer>();
        assert_eq!(nav_blocked.target_entity, Some(t1), "Hyperdrive autopilot must prevent changing target via Radar map click");
        assert_eq!(nav_blocked.pending_target_entity, None, "Pending target must be discarded");

        // Same for Lorentz autopilot
        app.world_mut().entity_mut(shuttle_ent).get_mut::<Shuttle>().unwrap().autopilot_mode = crate::flight::AutopilotMode::Lorentz;
        app.world_mut().resource_mut::<NavigationComputer>().pending_target_entity = Some(t2);
        app.update();

        let nav_lorentz = app.world().resource::<NavigationComputer>();
        assert_eq!(nav_lorentz.target_entity, Some(t1), "Lorentz autopilot must prevent changing target via Radar map click");
        assert_eq!(nav_lorentz.pending_target_entity, None);
    }

    #[test]
    fn test_sort_nav_targets_astronomical_order() {
        let mut app = App::new();

        let sol = app.world_mut().spawn(NavTarget { name: "Sol", classification: "Star", radius_m: 696_340_000.0 }).id();
        let earth = app.world_mut().spawn(NavTarget { name: "Earth", classification: "Planet", radius_m: 6_371_000.0 }).id();
        let moon = app.world_mut().spawn(NavTarget { name: "Luna", classification: "Moon", radius_m: 1_737_400.0 }).id();
        let mars = app.world_mut().spawn(NavTarget { name: "Mars", classification: "Planet", radius_m: 3_389_500.0 }).id();
        let jupiter = app.world_mut().spawn(NavTarget { name: "Jupiter", classification: "Gas Giant", radius_m: 69_911_000.0 }).id();
        let io = app.world_mut().spawn(NavTarget { name: "Io", classification: "Moon", radius_m: 1_821_600.0 }).id();
        let europa = app.world_mut().spawn(NavTarget { name: "Europa", classification: "Moon", radius_m: 1_560_800.0 }).id();
        let gate = app.world_mut().spawn(NavTarget { name: "Gate Alpha", classification: "Artifact", radius_m: 100.0 }).id();

        let earth_orbit = crate::celestial::KeplerOrbit {
            parent: Some(sol),
            semi_major_axis: 1.0 * 149_597_870_700.0,
            ..default()
        };
        let moon_orbit = crate::celestial::KeplerOrbit {
            parent: Some(earth),
            semi_major_axis: 384_400_000.0,
            ..default()
        };
        let mars_orbit = crate::celestial::KeplerOrbit {
            parent: Some(sol),
            semi_major_axis: 1.524 * 149_597_870_700.0,
            ..default()
        };
        let jupiter_orbit = crate::celestial::KeplerOrbit {
            parent: Some(sol),
            semi_major_axis: 5.204 * 149_597_870_700.0,
            ..default()
        };
        let io_orbit = crate::celestial::KeplerOrbit {
            parent: Some(jupiter),
            semi_major_axis: 421_700_000.0,
            ..default()
        };
        let europa_orbit = crate::celestial::KeplerOrbit {
            parent: Some(jupiter),
            semi_major_axis: 670_900_000.0,
            ..default()
        };

        // Create an intentionally shuffled list of targets
        struct TargetItem {
            ent: Entity,
            name: &'static str,
            orbit: Option<crate::celestial::KeplerOrbit>,
            dist: f64,
        }

        let mut items = vec![
            TargetItem { ent: europa, name: "Europa", orbit: Some(europa_orbit), dist: 5.2 * 149e9 },
            TargetItem { ent: mars, name: "Mars", orbit: Some(mars_orbit), dist: 1.524 * 149e9 },
            TargetItem { ent: gate, name: "Gate Alpha", orbit: None, dist: 1000.0 },
            TargetItem { ent: moon, name: "Luna", orbit: Some(moon_orbit), dist: 1.0 * 149e9 },
            TargetItem { ent: sol, name: "Sol", orbit: None, dist: 0.0 },
            TargetItem { ent: io, name: "Io", orbit: Some(io_orbit), dist: 5.2 * 149e9 },
            TargetItem { ent: earth, name: "Earth", orbit: Some(earth_orbit), dist: 1.0 * 149e9 },
            TargetItem { ent: jupiter, name: "Jupiter", orbit: Some(jupiter_orbit), dist: 5.2 * 149e9 },
        ];

        sort_nav_targets(&mut items, |it| (it.ent, it.name, it.orbit.as_ref(), it.dist));

        let sorted_names: Vec<&str> = items.iter().map(|it| it.name).collect();
        assert_eq!(
            sorted_names,
            vec!["Sol", "Earth", "Luna", "Mars", "Jupiter", "Io", "Europa", "Gate Alpha"],
            "Targets must sort in exact astronomical hierarchy: Sol -> Earth -> Luna -> Mars -> Jupiter -> Io -> Europa -> Gate"
        );
    }

    #[test]
    fn test_interstellar_kly_line_of_sight_no_false_planet_occlusion() {
        // Reproduce user's exact 4.8 kly scenario: ship at (-3.334 kly, +0.073 kly, +3.446 kly)
        // targeting Sol at origin, while Earth orbits at 1 AU in front of Sol in the ecliptic plane.
        // Previously `|to_obs|^2 - t^2` suffered ~4.5 AU f64 cancellation and falsely flagged Earth/Venus.
        let kly = 1_000.0 * LIGHT_YEAR_METERS;
        let au = crate::celestial::ASTRONOMICAL_UNIT;

        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(NavigationComputer::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());

        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(DVec3::new(-3.334 * kly, 0.073 * kly, 3.446 * kly)),
            RelativisticState::default(),
            Transform::default(),
        ));

        let sol_ent = app.world_mut().spawn((
            NavTarget {
                name: "Sol".into(),
                classification: "Star".into(),
                radius_m: 696_340_000.0,
            },
            UniversalPosition(DVec3::ZERO),
        )).id();

        // Earth at 1 AU on the shuttle-facing side of Sol (in ecliptic y=0, well off the tilted 0.073 kly ray)
        app.world_mut().spawn((
            NavTarget {
                name: "Earth".into(),
                classification: "Planet".into(),
                radius_m: 6_371_000.0,
            },
            UniversalPosition(DVec3::new(-0.707 * au, 0.0, 0.707 * au)),
        ));

        app.world_mut().resource_mut::<NavigationComputer>().pending_target_entity = Some(sol_ent);
        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert_eq!(nav.target_entity, Some(sol_ent));
        assert!(
            !nav.is_occluded,
            "Earth at 1 AU in ecliptic must NOT falsely block Sol at 4.8 kly (got blocked by {:?})",
            nav.occluded_by_name
        );
    }

    #[test]
    fn test_dual_reticle_shows_true_target_when_aberrated_opposite_hemisphere() {
        // When Sol is physically behind the ship (+Z) at 9.76 ly while aberrated dead ahead (-Z),
        // looking backward (+Z) must still enable `show_true_reticle` so the Amber [TRUE] bracket renders.
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });

        let shuttle_pos = DVec3::new(0.0, 0.0, -9.76 * LIGHT_YEAR_METERS);
        app.world_mut().spawn((
            Shuttle::default(),
            UniversalPosition(shuttle_pos),
        ));

        // Sol physically at +Z relative to shuttle, but Transform::translation aberrated to -Z (in front)
        let sol_ent = app.world_mut().spawn((
            NavTarget {
                name: "Sol".into(),
                classification: "Star".into(),
                radius_m: 696_340_000.0,
            },
            UniversalPosition(DVec3::ZERO),
            Transform::from_translation(Vec3::new(0.0, 0.0, -1.0e15)),
        )).id();

        // Camera looking backward (+Z) toward Sol's true geometric location
        app.world_mut().spawn((
            Camera::default(),
            Transform::IDENTITY.looking_to(Vec3::Z, Vec3::Y),
            crate::camera::SpaceCamera::default(),
        ));

        let mut nav = NavigationComputer::default();
        nav.target_entity = Some(sol_ent);
        app.insert_resource(nav);

        app.add_systems(Update, update_target_screen_position_system);
        app.update();

        let nav_res = app.world().resource::<NavigationComputer>();
        assert!(!nav_res.is_in_front, "Aberrated mirage (-Z) is behind backward-looking camera");
        assert!(nav_res.true_is_in_front, "True geometric position (+Z) is in front of backward-looking camera");
        assert!(
            nav_res.show_true_reticle,
            "Amber [TRUE] reticle must be enabled when 3D aberration separation >= 0.8 deg even if apparent mirage is off-screen"
        );
    }

    #[test]
    fn test_reticle_stays_visible_when_target_centered_on_crosshair() {
        let mut app = App::new();
        app.insert_resource(crate::ui::HudDisplayState::default());

        let reticle_ent = app
            .world_mut()
            .spawn((
                TargetReticleUi,
                Node { display: Display::None, ..default() },
                BorderColor(Color::WHITE),
            ))
            .id();
        let label_ent = app.world_mut().spawn((TargetReticleText, Text::new(""))).id();
        app.world_mut().spawn((TrueTargetReticleUi, Node { display: Display::None, ..default() }));
        app.world_mut().spawn((TrueTargetReticleText, Text::new("")));

        let mut nav = NavigationComputer::default();
        nav.target_name = "Ganymede".to_string();
        nav.distance_m = 50_000_000.0;
        nav.is_in_front = true;
        nav.screen_pos = Some(Vec2::new(640.0, 360.0));
        app.insert_resource(nav);

        app.add_systems(Update, update_navigation_reticle_system);

        // Target square + info stay visible even when centered on screen (crosshair hover text is what hides)
        app.update();
        assert_eq!(app.world().get::<Node>(reticle_ent).unwrap().display, Display::Flex);
        assert!(app.world().get::<Text>(label_ent).unwrap().0.contains("Ganymede"));
    }

    #[test]
    fn test_relativistic_nav_speed_never_exceeds_c_and_comoving_doppler_is_rest() {
        // 1. Ship approaching Star S2 at 0.999999c while S2 moves opposite at 791 km/s:
        //    Exact Einstein relative speed MUST remain strictly < c (never 300,247 km/s).
        let mut app = App::new();
        let c = crate::relativity::REAL_C;
        app.insert_resource(crate::relativity::RelativisticConfig { c, time_scale: 1.0 });
        app.insert_resource(ButtonInput::<KeyCode>::default());
        app.insert_resource(NavigationComputer::default());

        let mut ship_rel = RelativisticState::default();
        ship_rel.rapidity = DVec3::new(0.0, 0.0, -(0.999_999_f64).atanh());
        ship_rel.update_from_rapidity(c);
        app.world_mut().spawn((
            Shuttle::default(),
            ship_rel,
            UniversalPosition(DVec3::ZERO),
            Transform::IDENTITY,
        ));
        let s2_ent = app
            .world_mut()
            .spawn((
                NavTarget {
                    name: "Star S2",
                    classification: "B0V Star",
                    radius_m: 4.87e9,
                },
                UniversalPosition(DVec3::new(0.0, 0.0, -1.0e14)),
                crate::celestial::BodyVelocity(DVec3::new(0.0, 0.0, 791_120.0)),
            ))
            .id();
        let mut nav_init = app.world_mut().resource_mut::<NavigationComputer>();
        nav_init.selected_index = Some(0);
        nav_init.target_entity = Some(s2_ent);
        app.add_systems(Update, navigation_targeting_system);
        app.update();

        let nav = app.world().resource::<NavigationComputer>();
        assert!(
            nav.relative_speed < c && nav.relative_speed > 0.999_999 * c,
            "Einstein relative speed must stay strictly below c (got {:.3} m/s vs c={:.3})",
            nav.relative_speed,
            c
        );

        // 2. Comoving with Terra (30 km/s) at lowered custom c = 52 km/s:
        //    `nav.relative_speed` must be ~0 and `nav.doppler_factor` must be 1.00 (REST, not 0.58x RED).
        let mut app2 = App::new();
        let c_low = 52_000.0;
        let v_terra = DVec3::new(30_000.0, 0.0, 0.0);
        app2.insert_resource(crate::relativity::RelativisticConfig { c: c_low, time_scale: 1.0 });
        app2.insert_resource(ButtonInput::<KeyCode>::default());
        app2.insert_resource(NavigationComputer::default());

        let mut ship_comoving = RelativisticState::default();
        ship_comoving.rapidity = crate::relativity::rapidity_from_velocity(v_terra, c_low);
        ship_comoving.update_from_rapidity(c_low);
        app2.world_mut().spawn((
            Shuttle::default(),
            ship_comoving,
            UniversalPosition(DVec3::new(0.0, 10_000_000.0, 0.0)),
            Transform::IDENTITY,
        ));
        let terra_ent = app2
            .world_mut()
            .spawn((
                NavTarget {
                    name: "Terra",
                    classification: "Terrestrial",
                    radius_m: 6_371_000.0,
                },
                UniversalPosition(DVec3::ZERO),
                crate::celestial::BodyVelocity(v_terra),
            ))
            .id();
        let mut nav2_init = app2.world_mut().resource_mut::<NavigationComputer>();
        nav2_init.selected_index = Some(0);
        nav2_init.target_entity = Some(terra_ent);
        app2.add_systems(Update, navigation_targeting_system);
        app2.update();

        let nav2 = app2.world().resource::<NavigationComputer>();
        assert!(
            nav2.relative_speed < 1e-3,
            "Comoving relative speed must be ~0 m/s, got {:.4}",
            nav2.relative_speed
        );
        assert!(
            (nav2.doppler_factor - 1.0).abs() < 1e-4,
            "Comoving target Doppler must be 1.00 [REST], got {:.5}",
            nav2.doppler_factor
        );

        // 3. Verify shader contracts: accretion disk respects F5 Doppler toggle & Weierstrass high-gamma unaberration
        let sky_wgsl = include_str!("../assets/shaders/unified_sky_common.wgsl");
        let ray_wgsl = include_str!("../assets/shaders/relativity_ray.wgsl");
        assert!(
            sky_wgsl.contains("let doppler_on = sky.mw_vis_tilt_doppler_visor.z > 0.5;"),
            "Accretion disk beaming must respect F5 Doppler toggle"
        );
        assert!(
            ray_wgsl.contains("(an * an - bn * bn) * inv_sum"),
            "High-gamma unaberration must use cancellation-free Weierstrass half-angle algebra"
        );
    }

    #[test]
    fn test_sort_nav_targets_keeps_star_s2_stable_after_sgr_a_star() {
        // Star S2 orbits Sagittarius A* at a = 970 AU, so half the time |pos_S2| < |pos_SgrA*|
        // and half the time |pos_S2| > |pos_SgrA*|. `sort_nav_targets` MUST ALWAYS keep
        // Star S2 immediately after Sagittarius A* so their indices NEVER swap mid-flight.
        let sol_ent = Entity::from_raw(1);
        let sgra_ent = Entity::from_raw(2);
        let s2_ent = Entity::from_raw(3);
        let s4714_ent = Entity::from_raw(4);
        let s2_orbit = crate::celestial::KeplerOrbit::eccentric(
            Some(sgra_ent),
            970.0 * crate::celestial::ASTRONOMICAL_UNIT,
            0.885,
            0.0,
            0.0,
            0.0,
            16.05 * 365.25 * 86_400.0,
            0.0,
        );
        let s4714_orbit = crate::celestial::KeplerOrbit::eccentric(
            Some(sgra_ent),
            852.14 * crate::celestial::ASTRONOMICAL_UNIT,
            0.985,
            0.0,
            0.0,
            0.0,
            12.0 * 365.25 * 86_400.0,
            0.0,
        );
        let d_sgra = 26_670.0 * LIGHT_YEAR_METERS;
        let offset = 970.0 * crate::celestial::ASTRONOMICAL_UNIT;

        for &s2_dist in &[d_sgra - offset, d_sgra + offset] {
            let mut items: Vec<(Entity, &'static str, Option<&crate::celestial::KeplerOrbit>, f64)> = vec![
                (s2_ent, "Star S2", Some(&s2_orbit), s2_dist),
                (s4714_ent, "Star S4714", Some(&s4714_orbit), d_sgra - 0.5 * offset),
                (sgra_ent, "Sagittarius A*", None, d_sgra),
                (sol_ent, "Sol", None, 0.0),
            ];
            sort_nav_targets(&mut items, |t| *t);
            let order: Vec<&str> = items.iter().map(|t| t.1).collect();
            assert_eq!(
                order,
                vec!["Sol", "Sagittarius A*", "Star S4714", "Star S2"],
                "Sgr A* S-stars must always sort deterministically by semi-major axis after Sagittarius A*"
            );
        }
    }

    #[test]
    fn test_singularity_marker_visibility_threshold_and_hud_hide() {
        let sgra_mass = 4_300_000.0 * crate::gr::SOLAR_MASS_KG;
        let c = crate::relativity::REAL_C;
        let compact = crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: sgra_mass,
            kerr_spin: 0.90,
            accretion_inner_m: 0.0,
            accretion_outer_m: 0.0,
        };
        let r_s = compact.schwarzschild_radius_m(c);

        // 1. Beyond 30 r_s (50 r_s): no singularity marker
        assert!(
            singularity_marker_proj_point(
                DVec3::ZERO,
                Vec3::new(0.0, 0.0, -50_000.0),
                &compact,
                None,
                DVec3::new(0.0, 0.0, 50.0 * r_s),
                DVec3::ZERO,
                Vec3::ZERO,
                Vec3::NEG_Z,
                c,
            )
            .is_none(),
            "Singularity marker must stay hidden beyond 30 r_s"
        );

        // 2. Within 30 r_s (10 r_s) and in front of camera: produces clamped projection point
        let hit = singularity_marker_proj_point(
            DVec3::ZERO,
            Vec3::new(0.0, 0.0, -500_000.0),
            &compact,
            None,
            DVec3::new(0.0, 0.0, 10.0 * r_s),
            DVec3::ZERO,
            Vec3::ZERO,
            Vec3::NEG_Z,
            c,
        );
        let (r_u, proj) = hit.expect("Singularity marker must trigger at 10 r_s");
        assert!((r_u - 10.0).abs() < 1e-6);
        assert!((proj.z - (-100_000.0)).abs() < 1e-2, "Projection must clamp to 100 km along sightline");

        // 3. Behind camera (+Z when looking -Z): hidden
        assert!(
            singularity_marker_proj_point(
                DVec3::ZERO,
                Vec3::new(0.0, 0.0, 50_000.0),
                &compact,
                None,
                DVec3::new(0.0, 0.0, 5.0 * r_s),
                DVec3::ZERO,
                Vec3::ZERO,
                Vec3::NEG_Z,
                c,
            )
            .is_none(),
            "Singularity marker must stay hidden when behind the camera"
        );

        // 4. Hidden HUD mode always forces Display::None on SingularityMarkerUi
        let mut app = App::new();
        app.insert_resource(crate::ui::HudDisplayState {
            mode: crate::ui::HudDisplayMode::Hidden,
            ..default()
        });
        let marker_ent = app
            .world_mut()
            .spawn((
                SingularityMarkerUi,
                Node {
                    display: Display::Flex,
                    ..default()
                },
            ))
            .id();
        app.add_systems(Update, update_singularity_marker_system);
        app.update();
        assert_eq!(
            app.world().get::<Node>(marker_ent).unwrap().display,
            Display::None,
            "Singularity marker must hide immediately when HUD is hidden"
        );
    }
}
