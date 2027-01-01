#import bevy_pbr::{
    pbr_types,
    mesh_view_bindings as view_bindings,
    lighting,
    lighting::LAYER_BASE,
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
    pbr_functions::{
        alpha_discard,
        apply_pbr_lighting,
        calculate_diffuse_color,
        calculate_F0,
        main_pass_post_lighting_processing,
    },
    pbr_fragment::pbr_input_from_standard_material,
    forward_io::{VertexOutput, FragmentOutput},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
}
#import space_explorer::relativity_ray::{
    aberrate_dir_from_rapidity,
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
}
#import space_explorer::spectral::{
    spectral_star_rgb,
    star_relativistic_beaming,
}
#import space_explorer::cosmic_sky::{
    GALACTIC_NORTH,
    eval_cosmic_continuum,
    apparent_mag_to_brightness_and_ang_rad,
    star_dir_to_cube_cell_idx,
}

struct ShipSkyReflectionUniform {
    // xyz = relative rapidity for ray un-aberration (0 when F4 OFF), w = beta (0 when F5 OFF)
    aber_rapidity_and_beta: vec4<f32>,
    // xyz = unit flight direction, w = gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // xyz = unit rest direction from shuttle toward Sol, w = solar proximity illuminance factor
    sun_dir_and_intensity: vec4<f32>,
    // x = canopy visor transmittance (0.15..1.0), y = doppler_enabled, z = aberration_enabled, w = sky_exposure
    flags_and_visor: vec4<f32>,
    // Nearest celestial occluder #0: xyz = unit dir from shuttle toward body center, w = sin(ang_radius) = R/dist
    occ0_dir_and_sin_r: vec4<f32>,
    // Nearest occluder #0 planetshine bounce: rgb = albedo tint, a = bounce weight (0 for black hole)
    occ0_albedo_and_lit: vec4<f32>,
    // Second-nearest celestial occluder #1
    occ1_dir_and_sin_r: vec4<f32>,
    occ1_albedo_and_lit: vec4<f32>,
    // xyz = ship 3D offset in light-years relative to active star-catalog bucket origin (live per-frame parallax)
    ship_offset_ly: vec4<f32>,
    // Per-pixel progressive planet/moon shadow terminator across the 168 m hull:
    // xyz = unit world-space vector pointing from shadow into sunlight, w = signed center offset (m)
    eclipse_plane_and_offset: vec4<f32>,
    // x = penumbra half-width (m), y = hull max solar visibility (0..1), z = eclipse active (1/0), w = RT self-shadows active (1/0)
    eclipse_params: vec4<f32>,
    // Unit inverse ship rotation quaternion (world -> ship-local) for exact BVH self-shadow ray-tracing
    inv_ship_rot: vec4<f32>,
    // x = active star angular radius sin(R_star / dist) (0..0.85), y = local occluder count (0..32)
    star_disk_and_local_occ: vec4<f32>,
    // Symmetric main-engine firelight in ship-local meters: xyz = (+18.45, -3.125, active_z_m), w = hull range (m)
    engine_light_pos_and_range: vec4<f32>,
    // Main-engine firelight color & power: rgb = linear hue, w = per-engine candela (lumens / 4pi)
    engine_light_col_and_candela: vec4<f32>,
}

struct GpuStarCell {
    start: u32,
    count: u32,
}

struct GpuCatalogStar {
    // xyz = 3D position in light-years relative to active bucket origin, w = absolute magnitude M_V
    pos_rel_and_mag: vec4<f32>,
    // rgb = rest linear color, a = rest temperature in Kelvin
    color_and_temp: vec4<f32>,
}

struct GpuBvhNode {
    aabb_min: vec3<f32>,
    left_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
}

struct GpuShadowTriangle {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
}

struct GpuLocalShadowOccluder {
    // xyz = world-space center relative to Corvette (m), w = primitive kind (1 = ellipsoid, 2 = Station Alpha core)
    pos_and_kind: vec4<f32>,
    // Unit inverse rotation quaternion (world -> primitive local)
    inv_rot: vec4<f32>,
    // kind 1: xyz = 1.0 / world_half_axes_m, w = bounding_radius_m
    // kind 2: x = station_world_scale (e.g. 80.0), w = bounding_radius_m (76 * scale)
    params: vec4<f32>,
}

@group(2) @binding(100)
var<uniform> ship_sky: ShipSkyReflectionUniform;
@group(2) @binding(101)
var<storage, read> star_cells: array<GpuStarCell>;
@group(2) @binding(102)
var<storage, read> star_entries: array<GpuCatalogStar>;
@group(2) @binding(103)
var<storage, read> ship_bvh_nodes: array<GpuBvhNode>;
@group(2) @binding(104)
var<storage, read> ship_bvh_tris: array<GpuShadowTriangle>;
@group(2) @binding(105)
var<storage, read> local_shadow_occluders: array<GpuLocalShadowOccluder>;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn intersect_aabb_hit(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_min: f32) -> bool {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tsmaller = min(t0, t1);
    let tbigger = max(t0, t1);
    let t_enter = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, t_min));
    let t_exit = min(min(tbigger.x, tbigger.y), tbigger.z);
    return t_exit >= t_enter;
}

fn intersect_aabb_hit_bounded(
    ro: vec3<f32>,
    inv_rd: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min: f32,
    t_max: f32,
) -> bool {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tsmaller = min(t0, t1);
    let tbigger = max(t0, t1);
    let t_enter = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, t_min));
    let t_exit = min(min(tbigger.x, tbigger.y), min(tbigger.z, t_max));
    return t_exit >= t_enter;
}

fn safe_inv_dir(rd: vec3<f32>) -> vec3<f32> {
    // Avoid WGSL `sign(0.0) == 0.0`, which would zero `inv_rd` whenever a ship nose aligns
    // dead-on with a directional light (`l_local = (0, 0, -1)`), causing `t_exit = 0.0 < t_min`
    // and making the root BVH AABB miss on ~64% of frames.
    return vec3<f32>(
        select(select(-1e8, 1e8, rd.x >= 0.0), 1.0 / rd.x, abs(rd.x) > 1e-8),
        select(select(-1e8, 1e8, rd.y >= 0.0), 1.0 / rd.y, abs(rd.y) > 1e-8),
        select(select(-1e8, 1e8, rd.z >= 0.0), 1.0 / rd.z, abs(rd.z) > 1e-8),
    );
}

/// Stackless DFS-preorder SAH BVH2 shadow ray traversal in ship-local meters against the Corvette
/// hull triangles. Uses zero local-memory stack arrays (single scalar cursor register) for high GPU
/// occupancy while remaining bit-exact at any optical zoom.
fn trace_ship_shadow_any_hit(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    let inv_rd = safe_inv_dir(rd);

    let node_count = arrayLength(&ship_bvh_nodes);
    var idx: u32 = 0u;
    while idx < node_count {
        let node = ship_bvh_nodes[idx];
        let hit_box = intersect_aabb_hit_bounded(ro, inv_rd, node.aabb_min, node.aabb_max, t_min, t_max);
        if node.tri_count == 0u {
            idx = select(node.left_first, idx + 1u, hit_box);
        } else {
            if hit_box {
                let first = node.left_first;
                let end = first + node.tri_count;
                for (var ti: u32 = first; ti < end; ti = ti + 1u) {
                    let tri = ship_bvh_tris[ti];
                    let v0 = tri.v0.xyz;
                    let e1 = tri.e1.xyz;
                    let e2 = tri.e2.xyz;
                    let pvec = cross(rd, e2);
                    let det = dot(e1, pvec);
                    if abs(det) <= 1e-8 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let tvec = ro - v0;
                    let u = dot(tvec, pvec) * inv_det;
                    if u < 0.0 || u > 1.0 {
                        continue;
                    }
                    let qvec = cross(tvec, e1);
                    let v = dot(rd, qvec) * inv_det;
                    if v < 0.0 || (u + v) > 1.0 {
                        continue;
                    }
                    let t = dot(e2, qvec) * inv_det;
                    if t > t_min && t < t_max {
                        return true;
                    }
                }
            }
            idx = idx + 1u;
        }
    }
    return false;
}

/// Evaluates exact per-pixel analytical shadow occlusion from nearby local 3D structures
/// (Station Alpha's hub cylinder, hollow rotating habitat ring, dual solar wings, and its
/// 20 tumbling ellipsoidal asteroids). Uses cancellation-free closest-approach geometry so
/// shadows remain razor-sharp with zero f32 speckle noise even at 10-100 km distance.
fn trace_local_occluders_any_hit(p_world: vec3<f32>, l_world: vec3<f32>, count: u32) -> bool {
    let max_count = min(count, arrayLength(&local_shadow_occluders));
    for (var k: u32 = 0u; k < max_count; k = k + 1u) {
        let occ = local_shadow_occluders[k];
        let oc = p_world - occ.pos_and_kind.xyz;
        let r_bound = occ.params.w;
        // Cancellation-free bounding-sphere reject along ray p_world + t * l_world (t > 0)
        let t_c = -dot(oc, l_world);
        if t_c + r_bound <= 0.0 {
            continue;
        }
        let p_near_b = oc + l_world * max(t_c, 0.0);
        if dot(p_near_b, p_near_b) > r_bound * r_bound {
            continue;
        }

        let kind = occ.pos_and_kind.w;
        if kind < 1.5 {
            // Kind 1: Exact rotating ellipsoid (tumbling asteroid), cancellation-free closest-approach test
            let inv_axes = occ.params.xyz;
            let ro_e = quat_rotate(occ.inv_rot, oc) * inv_axes;
            let rd_e = quat_rotate(occ.inv_rot, l_world) * inv_axes;
            let a_e = dot(rd_e, rd_e);
            if a_e <= 1e-12 {
                continue;
            }
            let t_mid = -dot(ro_e, rd_e) / a_e;
            let perp_e = ro_e + rd_e * t_mid;
            let perp_d2 = dot(perp_e, perp_e);
            if perp_d2 <= 1.0 {
                let half_t = sqrt(max(1.0 - perp_d2, 0.0) / a_e);
                if (t_mid + half_t) > 0.02 {
                    return true;
                }
            }
        } else {
            // Kind 2: Station Alpha rotating core (normalized by station world scale, e.g. 80x)
            let st_scale = max(occ.params.x, 1.0);
            let ro_s = quat_rotate(occ.inv_rot, oc) / st_scale;
            let rd_s = quat_rotate(occ.inv_rot, l_world);
            let inv_rd_s = safe_inv_dir(rd_s);
            let t_min_s = 0.02 / st_scale;

            // 2a. Dual Solar Panel Wings (50 x 0.3 x 12 local units at x = +/-45, y = +13)
            if intersect_aabb_hit(
                ro_s,
                inv_rd_s,
                vec3<f32>(-70.0, 12.85, -6.0),
                vec3<f32>(-20.0, 13.15, 6.0),
                t_min_s,
            ) || intersect_aabb_hit(
                ro_s,
                inv_rd_s,
                vec3<f32>(20.0, 12.85, -6.0),
                vec3<f32>(70.0, 13.15, 6.0),
                t_min_s,
            ) {
                return true;
            }

            // 2b. Central Hub Cylinder (r = 12, y in [-17.5, +17.5]) — cancellation-free XZ closest approach
            let ro_xz = vec2<f32>(ro_s.x, ro_s.z);
            let rd_xz = vec2<f32>(rd_s.x, rd_s.z);
            let a_c = dot(rd_xz, rd_xz);
            if a_c > 1e-10 {
                let t_mid_c = -dot(ro_xz, rd_xz) / a_c;
                let perp_xz = ro_xz + rd_xz * t_mid_c;
                let d2_xz = dot(perp_xz, perp_xz);
                if d2_xz <= 144.0 {
                    let half_c = sqrt(max(144.0 - d2_xz, 0.0) / a_c);
                    let t1 = t_mid_c - half_c;
                    let t2 = t_mid_c + half_c;
                    if t1 > t_min_s && abs(ro_s.y + t1 * rd_s.y) <= 17.5 {
                        return true;
                    }
                    if t2 > t_min_s && abs(ro_s.y + t2 * rd_s.y) <= 17.5 {
                        return true;
                    }
                }
            }
            if abs(rd_s.y) > 1e-6 {
                let t_top = (17.5 - ro_s.y) / rd_s.y;
                if t_top > t_min_s {
                    let p_cap = ro_s + rd_s * t_top;
                    if p_cap.x * p_cap.x + p_cap.z * p_cap.z <= 144.0 {
                        return true;
                    }
                }
                let t_bot = (-17.5 - ro_s.y) / rd_s.y;
                if t_bot > t_min_s {
                    let p_cap = ro_s + rd_s * t_bot;
                    if p_cap.x * p_cap.x + p_cap.z * p_cap.z <= 144.0 {
                        return true;
                    }
                }
            }

            // 2c. Hollow Rotating Habitat Ring (XZ Torus: major_radius = 40, minor_radius = 2.8)
            let t0_r = (vec3<f32>(-43.0, -3.0, -43.0) - ro_s) * inv_rd_s;
            let t1_r = (vec3<f32>(43.0, 3.0, 43.0) - ro_s) * inv_rd_s;
            let tmin_r = min(t0_r, t1_r);
            let tmax_r = max(t0_r, t1_r);
            let t_enter = max(max(tmin_r.x, tmin_r.y), max(tmin_r.z, t_min_s));
            let t_exit = min(min(tmax_r.x, tmax_r.y), tmax_r.z);
            if t_exit >= t_enter {
                var t_m = t_enter;
                for (var step: u32 = 0u; step < 20u; step = step + 1u) {
                    let pm = ro_s + rd_s * t_m;
                    let q_t = vec2<f32>(length(pm.xz) - 40.0, pm.y);
                    let dist = length(q_t) - 2.8;
                    if dist < 0.025 {
                        return true;
                    }
                    t_m += dist;
                    if t_m > t_exit {
                        break;
                    }
                }
            }
        }
    }
    return false;
}

/// Evaluates ship-local ray-traced visibility toward light direction `l_local` using 1 exact
/// BVH ray gated cleanly on the flat triangle geometric normal (zero ghost shadow lines, zero
/// grazing roll flashes near Sol, zero corner light leaks).
/// When `giant_star_soft > 0` (hovering right above a giant extended star), softens only the
/// BVH occlusion contrast while preserving `term_vis` so back-facing bevels never pop lit.
fn trace_ship_shadow_visibility(
    p_local: vec3<f32>,
    geom_n_local: vec3<f32>,
    l_local: vec3<f32>,
    giant_star_soft: f32,
) -> f32 {
    let geom_ndotl = dot(geom_n_local, l_local);
    // Strict flat-face grazing rolloff:
    // - Whenever `geom_ndotl <= 0.0`, the flat hull face turns away from the light, cleanly
    //   shadowing grazing normal-map bumps without launching a BVH ray.
    // - Squared smoothstep over 0..5.7 deg suppresses blinding 0-deg grazing flashes when
    //   rolling in front of close-up Sol while keeping normal sunlit faces at full brightness.
    let s = smoothstep(0.0, 0.10, geom_ndotl);
    let term_vis = s * s;
    if term_vis <= 0.001 {
        return 0.0;
    }

    let bias_n = mix(0.008, 0.0025, clamp(geom_ndotl, 0.0, 1.0));
    let ro = p_local + geom_n_local * bias_n + l_local * 0.002;
    let bvh_vis = select(1.0, 0.0, trace_ship_shadow_any_hit(ro, l_local, 0.002, 1e6));
    let soft_bvh = mix(bvh_vis, 1.0, giant_star_soft);
    return soft_bvh * term_vis;
}

/// Evaluates physically BVH-shadowed PBR illumination from the Left & Right main engine flames
/// onto the Corvette hull. Because each engine point light traces an exact bounded segment ray
/// against the Corvette hull BVH2, surfaces without true line-of-sight to the flames (such as the
/// bridge, forward upper deck, or top of wings when the flames sit behind the hull) receive zero
/// phantom light, while exposed aft shrouds, stern plates, and wing undersides reflect vivid firelight.
fn eval_ship_engine_hull_lighting(
    p_local: vec3<f32>,
    geom_n_local: vec3<f32>,
    n_local: vec3<f32>,
    v_local: vec3<f32>,
    base_color: vec3<f32>,
    metallic: f32,
    perceptual_roughness: f32,
    reflectance: f32,
) -> vec3<f32> {
    let candela = ship_sky.engine_light_col_and_candela.w;
    let range = ship_sky.engine_light_pos_and_range.w;
    if candela <= 1e-3 || range <= 1.0 {
        return vec3<f32>(0.0);
    }

    let eng_col = ship_sky.engine_light_col_and_candela.rgb;
    let eng_xyz = ship_sky.engine_light_pos_and_range.xyz;
    let inv_range_sq = 1.0 / (range * range);
    let has_bvh = arrayLength(&ship_bvh_nodes) > 1u;

    let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let a = max(roughness, 0.02);
    let a2 = a * a;
    let diffuse_color = calculate_diffuse_color(base_color, metallic, 0.0, 0.0);
    let F0 = calculate_F0(base_color, metallic, reflectance);
    let ndotv = max(dot(n_local, v_local), 0.001);
    let k_g = (perceptual_roughness + 1.0) * (perceptual_roughness + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k_g) + k_g);

    var total = vec3<f32>(0.0);
    for (var side: i32 = -1; side <= 1; side = side + 2) {
        let light_pos = vec3<f32>(f32(side) * eng_xyz.x, eng_xyz.y, eng_xyz.z);
        let to_l = light_pos - p_local;
        let dist2 = dot(to_l, to_l);
        let factor = dist2 * inv_range_sq;
        if factor >= 1.0 || dist2 < 1e-4 {
            continue;
        }
        let inv_dist = inverseSqrt(dist2);
        let dist = dist2 * inv_dist;
        let l_local = to_l * inv_dist;

        let ndotl = dot(n_local, l_local);
        let geom_ndotl = dot(geom_n_local, l_local);
        if ndotl <= 0.0 || geom_ndotl <= 0.0 {
            continue;
        }

        let s = smoothstep(0.0, 0.08, geom_ndotl);
        let term_vis = s * s;
        if term_vis <= 0.001 {
            continue;
        }

        if has_bvh {
            let bias_n = mix(0.015, 0.005, clamp(geom_ndotl, 0.0, 1.0));
            let ro = p_local + geom_n_local * bias_n + l_local * 0.004;
            let t_max = max(dist - 0.5, 0.02);
            if trace_ship_shadow_any_hit(ro, l_local, 0.004, t_max) {
                continue;
            }
        }

        let smooth_win = clamp(1.0 - factor * factor, 0.0, 1.0);
        let atten = (smooth_win * smooth_win) / max(dist2, 6.0);
        let radiance = eng_col * (candela * atten * ndotl * term_vis);

        let diff = diffuse_color * 0.318309886;
        let h_local = normalize(l_local + v_local);
        let ndoth = max(dot(n_local, h_local), 0.0);
        let vdoth = max(dot(v_local, h_local), 0.0);
        let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        let D = a2 / (3.14159265 * denom * denom + 1e-6);
        let g_l = ndotl / (ndotl * (1.0 - k_g) + k_g);
        let G = g_v * g_l;
        let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - vdoth, 5.0);
        let spec = (D * G * F) / max(4.0 * ndotv * ndotl, 0.001);

        total += (diff + spec) * radiance;
    }
    return total * view_bindings::view.exposure;
}

/// Tests a rest-frame reflected ray `r_rest` analytically against one nearby celestial occluder.
/// Returns `rgb = sunlit planetshine reflection`, `w = occlusion mask in [0, 1]`.
fn eval_occluder_reflection(
    r_rest: vec3<f32>,
    occ_dir_sin_r: vec4<f32>,
    occ_albedo_lit: vec4<f32>,
    sun_dir: vec3<f32>,
    sun_scale: f32,
    edge_soft: f32,
) -> vec4<f32> {
    let sin_r = occ_dir_sin_r.w;
    if sin_r <= 0.0005 {
        return vec4<f32>(0.0);
    }
    if sin_r >= 1.999 {
        // Complete wide-angle Black Hole shadow enclosure (deep inside Event Horizon)
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let occ_dir = occ_dir_sin_r.xyz;
    let cos_ang = dot(r_rest, occ_dir);
    // w in (0, 1]: standard celestial occluder half-angle <= 90 deg -> cos_lim = +sqrt(1 - w^2)
    // w in (1, 2): wide-angle Black Hole shadow half-angle in (90, 180) deg -> cos_lim = 1 - w in (-1, 0)
    let cos_lim = select(
        sqrt(max(1.0 - sin_r * sin_r, 0.0)),
        1.0 - sin_r,
        sin_r > 1.0,
    );
    let occ_mask = smoothstep(cos_lim - edge_soft, cos_lim + edge_soft, cos_ang);
    if occ_mask <= 0.0001 {
        return vec4<f32>(0.0);
    }

    var planet_rgb = vec3<f32>(0.0);
    if sin_r <= 1.0 && occ_albedo_lit.a > 0.001 && sun_scale > 0.001 {
        // Compute sphere hit normal in normalized units (R = 1, center distance = 1 / sin_r)
        let d_norm = 1.0 / max(sin_r, 1e-4);
        let b_dot = cos_ang * d_norm;
        let disc = max(b_dot * b_dot - (d_norm * d_norm - 1.0), 0.0);
        let t_hit = max(b_dot - sqrt(disc), 0.0);
        let n_hit = normalize(r_rest * t_hit - occ_dir * d_norm);
        let ndotl_raw = dot(n_hit, sun_dir);
        let day_lit = smoothstep(-0.14, 0.25, ndotl_raw) * (0.22 + 0.78 * max(ndotl_raw, 0.0));
        planet_rgb = occ_albedo_lit.rgb * (occ_albedo_lit.a * day_lit * sun_scale * 0.42);
    }
    return vec4<f32>(planet_rgb * occ_mask, occ_mask);
}

/// Evaluates individual catalog stars along reflected rest-frame direction `r_rest` using the exact
/// shared 3D GPU star catalog (`star_cells` + `star_entries`), broadened cleanly by surface roughness.
fn sample_reflected_catalog_stars(
    r_rest: vec3<f32>,
    d_refl: f32,
    roughness: f32,
    doppler_active: bool,
) -> vec3<f32> {
    let beaming = select(1.0, star_relativistic_beaming(d_refl), doppler_active);
    // Fast-path early-out for heavily redshifted backward hemisphere during ultra-relativistic warp.
    if beaming < 1e-4 {
        return vec3<f32>(0.0);
    }
    let cell_idx = star_dir_to_cube_cell_idx(r_rest);
    let cell = star_cells[cell_idx];
    if cell.count == 0u {
        return vec3<f32>(0.0);
    }

    let r2 = roughness * roughness;
    // Glossy glass/metal reflects sharp pinpoint star glints; satin titanium softens them smoothly
    let rough_ang = 0.0025 + r2 * 0.032;
    let doppler = min(max(d_refl, 0.001), 24.0);
    let end_i = cell.start + min(cell.count, 32u);

    let ship_off = ship_sky.ship_offset_ly.xyz;
    var acc = vec3<f32>(0.0);
    for (var i = cell.start; i < end_i; i = i + 1u) {
        let s = star_entries[i];
        let delta_ly = s.pos_rel_and_mag.xyz - ship_off;
        let dist_ly = max(length(delta_ly), 1e-4);
        let s_dir = delta_ly / dist_ly;
        let v_mag = s.pos_rel_and_mag.w + 1.50514998 * log2(max(dist_ly, 0.0005)) - 7.5671019;
        let mag_props = apparent_mag_to_brightness_and_ang_rad(v_mag);
        let bright = mag_props.x;
        if bright <= 0.002 {
            continue;
        }
        let diff = r_rest - s_dir;
        let dist2 = dot(diff, diff);
        let base_rad = max(mag_props.y, 0.0015);
        let eff_rad = max(base_rad, rough_ang);
        let u2 = dist2 / (eff_rad * eff_rad);
        if u2 < 3.5 {
            // Energy-conserving specular glint falloff
            let aa_energy = clamp(pow(base_rad / eff_rad, 1.15), 0.08, 1.0);
            let lobe = exp(-1.85 * u2) * max(1.0 - u2 / 3.5, 0.0);
            var col = s.color_and_temp.rgb;
            if doppler_active {
                col = spectral_star_rgb(doppler * s.color_and_temp.a, 1.6);
            }
            acc += col * (bright * beaming * aa_energy * lobe * 0.055);
        }
    }
    return min(acc, vec3<f32>(12.0));
}

/// Computes physically grounded per-pixel ray-traced relativistic sky, individual star, CMB,
/// and planetshine reflections for a Bevy PBR ship surface fragment.
fn eval_ship_relativistic_sky_reflection(pbr_input: pbr_types::PbrInput) -> vec3<f32> {
    let visor = ship_sky.flags_and_visor.x;
    let doppler_on = ship_sky.flags_and_visor.y > 0.5;
    let aber_on = ship_sky.flags_and_visor.z > 0.5;
    let sky_exposure = clamp(ship_sky.flags_and_visor.w, 0.0, 1.0);
    if visor <= 0.001 {
        return vec3<f32>(0.0);
    }

    let N = normalize(pbr_input.N);
    let V = normalize(pbr_input.V);
    let ndotv = max(dot(N, V), 0.001);
    let R_app = reflect(-V, N);

    let rapidity = ship_sky.aber_rapidity_and_beta.xyz;
    let beta = ship_sky.aber_rapidity_and_beta.w;
    let flight_dir = ship_sky.flight_dir_and_gamma.xyz;
    let gamma = max(ship_sky.flight_dir_and_gamma.w, 1.0);
    let sun_dir = ship_sky.sun_dir_and_intensity.xyz;
    let sun_scale = ship_sky.sun_dir_and_intensity.w;

    // 1. Exact inverse relativistic aberration for the reflected ray direction (R_app -> R_rest)
    var r_rest = R_app;
    if aber_on && dot(rapidity, rapidity) > 1e-10 {
        r_rest = unaberrate_ray_from_rapidity(R_app, rapidity);
    }

    // Material Fresnel & roughness response (matches Bevy's StandardMaterial F0 formula)
    let base_rgb = pbr_input.material.base_color.rgb;
    let metallic = pbr_input.material.metallic;
    let roughness = clamp(pbr_input.material.perceptual_roughness, 0.08, 1.0);
    let dielec_f0 = 0.16 * pbr_input.material.reflectance * pbr_input.material.reflectance;
    let f0 = mix(vec3<f32>(dielec_f0), base_rgb, metallic);
    let fresnel = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);

    // Analytical occlusion & planetshine bounce from the 2 largest nearby celestial bodies
    let edge_soft = 0.025 + roughness * 0.11;
    let occ0 = eval_occluder_reflection(
        r_rest,
        ship_sky.occ0_dir_and_sin_r,
        ship_sky.occ0_albedo_and_lit,
        sun_dir,
        sun_scale,
        edge_soft,
    );
    let occ1 = eval_occluder_reflection(
        r_rest,
        ship_sky.occ1_dir_and_sin_r,
        ship_sky.occ1_albedo_and_lit,
        sun_dir,
        sun_scale,
        edge_soft,
    );
    let occ_total = clamp(occ0.w + occ1.w * (1.0 - occ0.w), 0.0, 1.0);
    let sky_vis = 1.0 - occ_total;
    let planet_spec = occ0.rgb + occ1.rgb * (1.0 - occ0.w);

    // Soft diffuse planetshine bounce on ship plates facing a sunlit planet/moon
    var planet_diffuse = vec3<f32>(0.0);
    if ship_sky.occ0_dir_and_sin_r.w > 0.01 && ship_sky.occ0_dir_and_sin_r.w <= 1.0 && ship_sky.occ0_albedo_and_lit.a > 0.001 && sun_scale > 0.001 {
        let to_p = ship_sky.occ0_dir_and_sin_r.xyz;
        let p_day = smoothstep(-0.20, 0.40, dot(-to_p, sun_dir));
        let face_p = max(dot(N, to_p), 0.0);
        let solid_ang_frac = ship_sky.occ0_dir_and_sin_r.w * ship_sky.occ0_dir_and_sin_r.w;
        planet_diffuse = base_rgb
            * (1.0 - metallic)
            * ship_sky.occ0_albedo_and_lit.rgb
            * (ship_sky.occ0_albedo_and_lit.a * p_day * face_p * solid_ang_frac * sun_scale * 0.24);
    }

    // 2. Relativistic sky reflection (only when not occluded by a planet/moon/black hole)
    let grav_blueshift = max(ship_sky.star_disk_and_local_occ.z, 1.0);
    // Smooth, threshold-free Doppler evaluation (eliminates any sudden brightness step at beta = 0.001)
    let doppler_active = doppler_on;
    var sky_refl = vec3<f32>(0.0);
    if sky_vis > 0.001 && sky_exposure > 0.001 {
        let d_kin = select(
            1.0,
            max(doppler_from_rest_dir(r_rest, flight_dir, beta, gamma), 0.001),
            doppler_on && beta > 1e-6,
        );
        let d_refl = select(
            1.0,
            max(d_kin * grav_blueshift, 0.001),
            doppler_active,
        );

        // 2a. Individual stars from the shared GPU 12k star catalog
        let star_glints = sample_reflected_catalog_stars(r_rest, d_refl, roughness, doppler_active);

        // 2b. Roughness-convolved relativistic Milky Way star-cone sheen (smooth, noise-free on satin titanium)
        var cone_glow = vec3<f32>(0.0);
        if doppler_active && (beta > 0.35 || grav_blueshift > 1.25) {
            let u_beta = clamp((beta - 0.35) / 0.65, 0.0, 1.0);
            let u_grav = clamp((grav_blueshift - 1.25) / 2.75, 0.0, 1.0);
            let d_apex = max(gamma * (1.0 + beta) * grav_blueshift, 1.0);
            let d_rel = clamp(d_refl / d_apex, 0.0, 1.0);
            let gal_sin_b = abs(dot(r_rest, GALACTIC_NORTH));
            let gal_band = 0.45 + 0.55 * exp(-gal_sin_b * gal_sin_b * 12.0);
            let uv_ease = 1.0 / (1.0 + pow(max(d_refl - 90.0, 0.0) / 110.0, 2.0));
            let t_star = clamp(d_refl * 5800.0, 1000.0, 24000.0);
            let star_col = spectral_star_rgb(t_star, 1.5);
            // Smoothly scales with roughness lobe integration & forward/gravitational beaming
            let lobe_pow = mix(3.2, 1.6, roughness);
            let u2 = u_beta * u_beta;
            let kin_strength = (u2 * u2) * pow(max(d_rel, 1e-4), lobe_pow) * 1.45;
            let grav_strength = (u_grav * u_grav) * pow(max(d_rel, 1e-4), 1.2) * 0.85;
            let cone_strength = max(kin_strength, grav_strength) * gal_band * uv_ease;
            cone_glow = star_col * cone_strength;
        }

        // 2c. Exact unified 3-band cosmic continuum (20 K Galactic Dust CIB + 2.7255 K CMB + Synchrotron Radio)
        let cont_refl = eval_cosmic_continuum(r_rest, d_refl, 1.0) * 0.24;

        sky_refl = (star_glints + cone_glow + cont_refl) * (sky_vis * sky_exposure);
    }

    // 3. 360° Lensed Black Hole Accretion Disk & Einstein Photon Ring reflections + multi-directional
    //    annular hull illumination (strictly outside the pitch-black shadow; 0 on diskless BHs).
    let is_bh_accretion_occ = ship_sky.occ0_dir_and_sin_r.w > 0.0005
        && ship_sky.occ0_albedo_and_lit.a <= 0.0001
        && ship_sky.occ0_albedo_and_lit.x > 0.001;
    var bh_disk_spec = vec3<f32>(0.0);
    var bh_disk_diffuse = vec3<f32>(0.0);
    if is_bh_accretion_occ {
        let occ_dir = ship_sky.occ0_dir_and_sin_r.xyz;
        let sin_r = ship_sky.occ0_dir_and_sin_r.w;
        let cos_lim = select(
            sqrt(max(1.0 - sin_r * sin_r, 0.0)),
            1.0 - sin_r,
            sin_r > 1.0,
        );
        let shadow_ang = acos(clamp(cos_lim, -1.0, 1.0));
        let disk_strength = ship_sky.occ0_albedo_and_lit.x;
        let disk_width = max(ship_sky.occ0_albedo_and_lit.y, 0.06);
        let disk_temp_k = max(ship_sky.occ0_albedo_and_lit.z * 10000.0, 1500.0);
        // Smooth gravitational blueshift for accretion plasma (strictly >= 1.0 so far-range rest
        // color has ZERO step drop when crossing beta = 0.001).
        let g_disk = max(grav_blueshift * 0.94, 1.0);

        // 3a. Per-pixel specular reflection of the razor-bright Einstein photon ring + lensed disk.
        //     Outside the photon sphere (`sin_r < 0.95`), allow a smooth foreground accretion-plasma
        //     sheen for rays traversing the glowing foreground torus in front of the shadow;
        //     at/inside the photon sphere (`sin_r >= 0.95`), strictly 0 inside the pitch-black shadow.
        let fg_plasma_vis = smoothstep(0.95, 0.62, sin_r) * 0.48;
        let disk_refl_vis = max(sky_vis, fg_plasma_vis);
        if disk_refl_vis > 0.001 {
            let d_kin_r = select(
                1.0,
                max(doppler_from_rest_dir(r_rest, flight_dir, beta, gamma), 0.001),
                doppler_on && beta > 1e-6,
            );
            let d_disk_r = select(
                1.0,
                clamp(d_kin_r * g_disk, 0.15, 16.0),
                doppler_on,
            );
            let r_ang = acos(clamp(dot(r_rest, occ_dir), -1.0, 1.0));
            let d_pos = max(r_ang - shadow_ang, 0.0);
            let eff_w = disk_width + roughness * 0.42;
            let ring_w = 0.055 + roughness * 0.22;
            let photon_ring = exp(-(d_pos * d_pos) / (ring_w * ring_w)) * (0.90 / (1.0 + roughness * 2.2));
            let disk_halo = exp(-d_pos / eff_w) * (1.0 - smoothstep(eff_w * 2.4, eff_w * 4.2, d_pos))
                * (1.0 / (1.0 + roughness * 1.8));
            // Match the visual ADAF disk's radial cooling: hot inner ring (~3,200 K) -> warm orange outer torus (~1,800 K)
            let local_rest_temp = mix(disk_temp_k * 1.22, disk_temp_k * 0.68, smoothstep(0.0, eff_w * 1.35, d_pos));
            let disk_col_r = spectral_star_rgb(clamp(local_rest_temp * d_disk_r, 1100.0, 24000.0), 1.35);
            let disk_beam_r = select(1.0, clamp(pow(d_disk_r, 0.72), 0.25, 2.35), doppler_on);
            // Soft tone-compression keeps satin titanium looking metallic rather than clipped liquid chrome
            let raw_spec = disk_col_r
                * (disk_strength * disk_beam_r * (photon_ring * 1.05 + disk_halo * 0.95) * disk_refl_vis);
            bh_disk_spec = raw_spec / (vec3<f32>(1.0) + raw_spec * 0.42);
        }

        // 3b. 4-quadrant 360° annular diffuse + satin metallic sheen from the surrounding accretion ring
        //     (illuminates top/bottom/left/right hull plates & bevels like a ring of blazing suns)
        let ring_ang = clamp(shadow_ang + disk_width * 0.34, 0.06, 3.08);
        let cr = cos(ring_ang);
        let sr = sin(ring_ang);
        let up_ref = select(
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(1.0, 0.0, 0.0),
            abs(occ_dir.y) > 0.92,
        );
        let t1 = normalize(cross(occ_dir, up_ref));
        let t2 = cross(occ_dir, t1);
        let q0 = normalize(occ_dir * cr + t1 * sr);
        let q1 = normalize(occ_dir * cr - t1 * sr);
        let q2 = normalize(occ_dir * cr + t2 * sr);
        let q3 = normalize(occ_dir * cr - t2 * sr);
        let spec_pow = mix(14.0, 2.8, roughness);
        let spec_norm = mix(0.68, 0.32, roughness);
        var ring_irrad = vec3<f32>(0.0);
        var ring_spec_lobe = vec3<f32>(0.0);
        for (var qi = 0u; qi < 4u; qi = qi + 1u) {
            var q_rest = q0;
            if qi == 1u {
                q_rest = q1;
            } else if qi == 2u {
                q_rest = q2;
            } else if qi == 3u {
                q_rest = q3;
            }
            var q_app = q_rest;
            if aber_on && dot(rapidity, rapidity) > 1e-10 {
                q_app = aberrate_dir_from_rapidity(q_rest, rapidity);
            }
            let ndotl = max(dot(N, q_app), 0.0);
            if ndotl > 0.001 {
                let d_kin_q = select(
                    1.0,
                    max(doppler_from_rest_dir(q_rest, flight_dir, beta, gamma), 0.001),
                    doppler_on && beta > 1e-6,
                );
                let d_disk_q = select(
                    1.0,
                    clamp(d_kin_q * g_disk, 0.15, 16.0),
                    doppler_on,
                );
                let q_col = spectral_star_rgb(clamp(disk_temp_k * d_disk_q, 1100.0, 24000.0), 1.35);
                let q_beam = select(1.0, clamp(pow(d_disk_q, 0.85), 0.25, 2.8), doppler_on);
                ring_irrad += q_col * (ndotl * q_beam * 0.25);

                let H = normalize(q_app + V);
                let ndoth = max(dot(N, H), 0.0);
                let lobe = pow(ndoth, spec_pow) * spec_norm * ndotl;
                ring_spec_lobe += q_col * (lobe * q_beam * 0.26);
            }
        }
        let diff_alb = base_rgb * mix(1.0, 0.38, metallic);
        bh_disk_diffuse = diff_alb * ring_irrad * (disk_strength * 0.65);
        bh_disk_spec += ring_spec_lobe * disk_strength;
    }

    // 4. Close-range extended stellar photosphere reflection (Sol, Star S2, S4714, Neutron Star):
    //    When a luminous star subtends a large disk in the sky (`star_sin_r > 0.04`), reflect its
    //    entire blazing photosphere across the metallic hull & canopy glass instead of just a pinpoint.
    var star_disk_spec = vec3<f32>(0.0);
    let star_sin_r_refl = clamp(ship_sky.star_disk_and_local_occ.x, 0.0, 0.85);
    if !is_bh_accretion_occ && sky_vis > 0.01 && star_sin_r_refl > 0.04 && sun_scale > 0.05 {
        var sun_dir_app = sun_dir;
        if aber_on && dot(rapidity, rapidity) > 1e-10 {
            sun_dir_app = aberrate_dir_from_rapidity(sun_dir, rapidity);
        }
        // Read active primary star light color (0 when eclipsed behind a planet/moon)
        var star_rgb = vec3<f32>(0.0);
        let n_dir_l = view_bindings::lights.n_directional_lights;
        for (var li = 0u; li < n_dir_l; li = li + 1u) {
            let dl = &view_bindings::lights.directional_lights[li];
            if (*dl).skip == 0u && dot((*dl).direction_to_light.xyz, sun_dir_app) > 0.85 {
                let lc = (*dl).color.rgb;
                let pk = max(lc.r, max(lc.g, lc.b));
                if pk > 1e-3 {
                    star_rgb = lc / pk;
                }
                break;
            }
        }
        if max(star_rgb.r, max(star_rgb.g, star_rgb.b)) > 0.01 {
            let star_ang = asin(star_sin_r_refl);
            let r_star_ang = acos(clamp(dot(r_rest, sun_dir), -1.0, 1.0));
            let soft_rim = 0.025 + roughness * 0.24;
            let disk_hit = 1.0 - smoothstep(star_ang * 0.82, star_ang + soft_rim, r_star_ang);
            let corona_halo = exp(-max(r_star_ang - star_ang, 0.0) / (0.08 + roughness * 0.22)) * 0.45;
            let size_fade = smoothstep(0.04, 0.14, star_sin_r_refl);
            let prox_boost = clamp(sun_scale, 0.5, 2.2);
            let rough_energy = 1.0 / (1.0 + roughness * 1.4);
            star_disk_spec = star_rgb
                * ((disk_hit * 2.1 + corona_halo) * size_fade * prox_boost * rough_energy * sky_vis);
        }
    }

    return (fresnel * (sky_refl + bh_disk_spec + star_disk_spec + planet_spec) + planet_diffuse + bh_disk_diffuse) * visor;
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

    var out: FragmentOutput;
    if (pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        let rt_active = ship_sky.eclipse_params.w > 0.5;
        let eclipse_active = ship_sky.eclipse_params.z > 0.5;
        let star_sin_r = clamp(ship_sky.star_disk_and_local_occ.x, 0.0, 0.85);
        let local_occ_count = u32(max(ship_sky.star_disk_and_local_occ.y, 0.0) + 0.5);
        // When hovering right above a giant extended star (angular radius > 3 deg, e.g. Sol
        // filling 48 deg of the sky), its wide photosphere physically washes out razor-sharp
        // point-source umbrae over the ship and wraps soft illumination around grazing edges.
        let giant_star_soft = smoothstep(0.09, 0.38, star_sin_r);

        // When exact software-BVH ray-traced ship shadows are enabled, suppress Bevy's raster
        // shadow map on the ship and replace directional-light shadows below with exact per-pixel
        // BVH triangle intersections while keeping all PointLights & AmbientLight bit-exact.
        if rt_active {
            pbr_input.flags = pbr_input.flags & (~MESH_FLAGS_SHADOW_RECEIVER_BIT);
        }

        out.color = apply_pbr_lighting(pbr_input);

        let has_engine_hull_light = ship_sky.engine_light_col_and_candela.w > 1e-3
            && ship_sky.engine_light_pos_and_range.w > 1.0;

        if rt_active || eclipse_active || local_occ_count > 0u || giant_star_soft > 0.001 || has_engine_hull_light {
            let N = pbr_input.N;
            let V = pbr_input.V;

            // Exact flat triangle geometric normal (via screen-space derivatives) oriented toward
            // the viewer. Prevents smooth-shaded bevel vertex normals from tilting shadow ray origins
            // back into their own flat triangle planes (eliminating bevel sawtooth and shadow leaks).
            let dpdx_w = dpdx(in.world_position.xyz);
            let dpdy_w = dpdy(in.world_position.xyz);
            let tri_n_w = cross(dpdx_w, dpdy_w);
            let tri_n_len = length(tri_n_w);
            var geom_n = select(
                normalize(pbr_input.world_normal),
                tri_n_w / tri_n_len,
                tri_n_len > 1e-10,
            );
            if dot(geom_n, V) < 0.0 {
                geom_n = -geom_n;
            }
            let inv_q = ship_sky.inv_ship_rot;
            let p_local = quat_rotate(inv_q, in.world_position.xyz);
            let geom_n_local = normalize(quat_rotate(inv_q, geom_n));

            if rt_active || eclipse_active || local_occ_count > 0u || giant_star_soft > 0.001 {
                let sun_dir_ref = normalize(ship_sky.sun_dir_and_intensity.xyz);
                let half_w = max(ship_sky.eclipse_params.x, 1.0);
                let hull_max = max(ship_sky.eclipse_params.y, 0.001);
                let d_sun = dot(in.world_position.xyz, ship_sky.eclipse_plane_and_offset.xyz)
                    + ship_sky.eclipse_plane_and_offset.w;
                let ecl_scale = clamp(smoothstep(-half_w, half_w, d_sun) / hull_max, 0.0, 1.0);

                // Lazily initialized only for fragments where at least one directional light is occluded
                var li_ready: bool = false;
                var lighting_input: lighting::LightingInput;

                let n_dir_lights = view_bindings::lights.n_directional_lights;
                for (var i: u32 = 0u; i < n_dir_lights; i = i + 1u) {
                    let light = &view_bindings::lights.directional_lights[i];
                    if (*light).skip != 0u {
                        continue;
                    }
                    // Skip zero-illuminance directional lights (e.g. Cosmic Searchlight at rest) so we
                    // never trace wasted BVH rays against black lights.
                    let lc = (*light).color.rgb;
                    if max(lc.r, max(lc.g, lc.b)) <= 1e-4 {
                        continue;
                    }
                    let L_world = (*light).direction_to_light.xyz;
                    let is_primary_star = dot(L_world, sun_dir_ref) > 0.85;

                    // Soft extended-disk hemisphere wrap when hovering right above a giant star
                    // (e.g. Sol filling 48 deg of the sky): illuminates grazing/parallel hull plates
                    // steadily from the star's wide limb so rolling never snaps light on/off.
                    if is_primary_star && giant_star_soft > 0.001 {
                        let wrap_ndotl = clamp((dot(N, L_world) + star_sin_r) / (1.0 + star_sin_r), 0.0, 1.0);
                        let wrap_geom = clamp((dot(geom_n, L_world) + star_sin_r) / (1.0 + star_sin_r), 0.0, 1.0);
                        let wrap_diff = pbr_input.material.base_color.rgb
                            * (1.0 - pbr_input.material.metallic * 0.65)
                            * lc
                            * view_bindings::view.exposure
                            * (0.14 * giant_star_soft * wrap_ndotl * wrap_geom);
                        out.color = vec4<f32>(out.color.rgb + wrap_diff, out.color.a);
                    }

                    if dot(N, L_world) <= 0.0 {
                        continue;
                    }

                    var rt_vis: f32 = 1.0;
                    if rt_active {
                        let l_local = normalize(quat_rotate(inv_q, L_world));
                        let star_soft = select(0.0, giant_star_soft, is_primary_star);
                        rt_vis = trace_ship_shadow_visibility(p_local, geom_n_local, l_local, star_soft);
                    }

                    var ecl_vis: f32 = 1.0;
                    if eclipse_active && is_primary_star {
                        ecl_vis = ecl_scale;
                    }

                    var local_vis: f32 = 1.0;
                    if local_occ_count > 0u && rt_vis > 0.001 && ecl_vis > 0.001 {
                        if trace_local_occluders_any_hit(in.world_position.xyz, L_world, local_occ_count) {
                            local_vis = 0.0;
                        }
                    }

                    let total_vis = rt_vis * ecl_vis * local_vis;
                    if total_vis < 0.999 {
                        if !li_ready {
                            let NdotV = max(dot(N, V), 0.0001);
                            let R = reflect(-V, N);
                            let perceptual_roughness = pbr_input.material.perceptual_roughness;
                            let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
                            let diffuse_color = calculate_diffuse_color(
                                pbr_input.material.base_color.rgb,
                                pbr_input.material.metallic,
                                0.0,
                                0.0,
                            );
                            let F0 = calculate_F0(
                                pbr_input.material.base_color.rgb,
                                pbr_input.material.metallic,
                                pbr_input.material.reflectance,
                            );
                            let F_ab = lighting::F_AB(perceptual_roughness, NdotV);

                            lighting_input.layers[LAYER_BASE].NdotV = NdotV;
                            lighting_input.layers[LAYER_BASE].N = N;
                            lighting_input.layers[LAYER_BASE].R = R;
                            lighting_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
                            lighting_input.layers[LAYER_BASE].roughness = roughness;
                            lighting_input.P = pbr_input.world_position.xyz;
                            lighting_input.V = V;
                            lighting_input.diffuse_color = diffuse_color;
                            lighting_input.F0_ = F0;
                            lighting_input.F_ab = F_ab;
                            li_ready = true;
                        }
                        let dl = lighting::directional_light(i, &lighting_input)
                            * view_bindings::view.exposure;
                        out.color = vec4<f32>(
                            max(out.color.rgb - dl * (1.0 - total_vis), vec3<f32>(0.0)),
                            out.color.a,
                        );
                    }
                }
            }

            if has_engine_hull_light {
                let n_local = normalize(quat_rotate(inv_q, N));
                let v_local = normalize(quat_rotate(inv_q, V));
                let eng_rgb = eval_ship_engine_hull_lighting(
                    p_local,
                    geom_n_local,
                    n_local,
                    v_local,
                    pbr_input.material.base_color.rgb,
                    pbr_input.material.metallic,
                    pbr_input.material.perceptual_roughness,
                    pbr_input.material.reflectance,
                );
                out.color = vec4<f32>(out.color.rgb + eng_rgb, out.color.a);
            }
        }

        let refl_rgb = eval_ship_relativistic_sky_reflection(pbr_input);
        let raw_lit = out.color.rgb + refl_rgb;
        // Soft-shoulder non-emissive hull highlights so normal 1 AU solar reflections stay crisp
        // with zero grey bloom smudge, while blazing close-range photospheres & accretion rings
        // still reach luminous specular gleam (~2.35 HDR) on metallic bevels and canopy glass.
        let peak_lit = max(raw_lit.r, max(raw_lit.g, raw_lit.b));
        let emissive_peak = max(
            pbr_input.material.emissive.r,
            max(pbr_input.material.emissive.g, pbr_input.material.emissive.b),
        );
        if peak_lit > 1.55 && emissive_peak < 0.05 {
            let excess = peak_lit - 1.55;
            let knee_peak = 1.55 + (excess / (1.0 + excess * 1.25));
            out.color = vec4<f32>(raw_lit * (knee_peak / peak_lit), out.color.a);
        } else {
            out.color = vec4<f32>(raw_lit, out.color.a);
        }
    } else {
        out.color = pbr_input.material.base_color;
    }

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
