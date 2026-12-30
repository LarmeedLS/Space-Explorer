#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
    quat_rotate,
    apply_retarded_spin_twist,
    eval_ship_spotlight_geom,
    eval_single_engine_tube_light,
    EngineTubeSample,
    finish_regolith_spotlight_lit,
    finish_engine_regolith_lit,
    eval_celestial_eclipse_rgb,
    project_obs_depth,
    apply_wigner_quat,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::{
    spectral_reflected_sunlight_rgb,
    spectral_planet_thermal_rgb,
    eval_local_planet_temperature,
}

// 32-byte Jacco Bikker flat BVH2 node (matches src/bvh.rs::GpuBvhNode)
struct BvhNode {
    aabb_min: vec3<f32>,
    left_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
}

// 96-byte precomputed Möller-Trumbore triangle (matches src/bvh.rs::GpuBvhTriangle)
struct BvhTriangle {
    v0_u0: vec4<f32>,
    e1_v0: vec4<f32>,
    e2_u1: vec4<f32>,
    n0_v1: vec4<f32>,
    n1_u2: vec4<f32>,
    n2_v2: vec4<f32>,
}

struct BvhRaytraceUniformData {
    sun_dir_and_intensity: vec4<f32>,
    base_color_and_roughness: vec4<f32>,
    cam_local_and_dist: vec4<f32>,
    center_unit_local_and_bound: vec4<f32>,
    inv_rot_quat: vec4<f32>,
    rot_quat: vec4<f32>,
    aber_rapidity_and_inside: vec4<f32>,
    flight_dir_and_beta: vec4<f32>,
    doppler_params: vec4<f32>,
    retarded_and_flags: vec4<f32>,
    bow_spot_pos_inv_range_sq: vec4<f32>,
    bow_spot_dir_cos_outer: vec4<f32>,
    bow_spot_power_cos_inner: vec4<f32>,
    belly_spot_pos_inv_range_sq: vec4<f32>,
    belly_spot_dir_cos_outer: vec4<f32>,
    belly_spot_power_cos_inner: vec4<f32>,
    // Primary & secondary analytical celestial eclipse occluders (e.g. Mars eclipsing Phobos & Deimos)
    eclipse_occ0_rel_and_r: vec4<f32>,
    eclipse_occ0_params: vec4<f32>,
    eclipse_occ1_rel_and_r: vec4<f32>,
    eclipse_occ1_params: vec4<f32>,
    // Per-pixel surface thermal profile: x = t_night_k, y = t_subsolar_k, z = afternoon lag (rad), w = style
    thermal_profile: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> body rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective body boost for universal retarded depth: xyz = beta_body, w = gamma_body
    body_beta_and_gamma: vec4<f32>,
    // Per-object GR frequency shift: x = g_emit * g_obs (<= 0 defaults to 1.0)
    rel_gr_params: vec4<f32>,
    // Ship main-engine twin line-segment firelights
    engine_light_pos_inv_range_sq: vec4<f32>,
    engine_light_axis_and_len: vec4<f32>,
    engine_light_right_and_sep: vec4<f32>,
    engine_light_power_and_pad: vec4<f32>,
}

struct BvhFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

struct BvhHit {
    t: f32,
    normal: vec3<f32>,
    uv: vec2<f32>,
    hit: bool,
}

@group(2) @binding(0) var<uniform> mesh_u: BvhRaytraceUniformData;
@group(2) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(2) @binding(2) var<storage, read> bvh_tris: array<BvhTriangle>;
@group(2) @binding(3) var albedo_tex: texture_2d<f32>;
@group(2) @binding(4) var albedo_sampler: sampler;

fn safe_inv_dir(rd: vec3<f32>) -> vec3<f32> {
    let ix = select(select(-1e8, 1e8, rd.x >= 0.0), 1.0 / rd.x, abs(rd.x) > 1e-8);
    let iy = select(select(-1e8, 1e8, rd.y >= 0.0), 1.0 / rd.y, abs(rd.y) > 1e-8);
    let iz = select(select(-1e8, 1e8, rd.z >= 0.0), 1.0 / rd.z, abs(rd.z) > 1e-8);
    return vec3<f32>(ix, iy, iz);
}

fn intersect_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tmin = max(max(tmin_v.x, max(tmin_v.y, tmin_v.z)), 0.0);
    let tmax = min(min(tmax_v.x, min(tmax_v.y, tmax_v.z)), t_max);
    return select(1e30, tmin, tmax >= tmin);
}

fn trace_bvh_closest(ro: vec3<f32>, rd: vec3<f32>, t_limit: f32) -> BvhHit {
    var out: BvhHit;
    out.t = t_limit;
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv = vec2<f32>(0.0);
    out.hit = false;

    let inv_rd = safe_inv_dir(rd);
    let root = bvh_nodes[0];
    if intersect_aabb(ro, inv_rd, root.aabb_min, root.aabb_max, out.t) >= out.t {
        return out;
    }

    var stack: array<u32, 32>;
    var sp: i32 = 1;
    stack[0] = 0u;

    var best_u = 0.0;
    var best_v = 0.0;
    var best_tri: u32 = 0u;

    while sp > 0 {
        sp -= 1;
        let node = bvh_nodes[stack[sp]];
        if node.tri_count > 0u {
            let end_i = node.left_first + node.tri_count;
            for (var ti: u32 = node.left_first; ti < end_i; ti = ti + 1u) {
                let tri = bvh_tris[ti];
                let v0 = tri.v0_u0.xyz;
                let e1 = tri.e1_v0.xyz;
                let e2 = tri.e2_u1.xyz;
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
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = dot(e2, qvec) * inv_det;
                if t > 1e-3 && t < out.t {
                    out.t = t;
                    best_u = u;
                    best_v = v;
                    best_tri = ti;
                    out.hit = true;
                }
            }
        } else {
            let left = node.left_first;
            let right = left + 1u;
            let n_l = bvh_nodes[left];
            let n_r = bvh_nodes[right];
            let d_l = intersect_aabb(ro, inv_rd, n_l.aabb_min, n_l.aabb_max, out.t);
            let d_r = intersect_aabb(ro, inv_rd, n_r.aabb_min, n_r.aabb_max, out.t);
            if d_l < d_r {
                if d_r < out.t && sp < 32 {
                    stack[sp] = right;
                    sp += 1;
                }
                if d_l < out.t && sp < 32 {
                    stack[sp] = left;
                    sp += 1;
                }
            } else {
                if d_l < out.t && sp < 32 {
                    stack[sp] = left;
                    sp += 1;
                }
                if d_r < out.t && sp < 32 {
                    stack[sp] = right;
                    sp += 1;
                }
            }
        }
    }

    if out.hit {
        let tri = bvh_tris[best_tri];
        let w = 1.0 - best_u - best_v;
        out.normal = normalize(tri.n0_v1.xyz * w + tri.n1_u2.xyz * best_u + tri.n2_v2.xyz * best_v);
        out.uv = vec2<f32>(
            tri.v0_u0.w * w + tri.e2_u1.w * best_u + tri.n1_u2.w * best_v,
            tri.e1_v0.w * w + tri.n0_v1.w * best_u + tri.n2_v2.w * best_v,
        );
    }
    return out;
}

// Fast any-hit shadow ray for real crater rim self-shadowing (e.g. Stickney Crater on Phobos)
fn trace_bvh_shadow_any(ro: vec3<f32>, rd: vec3<f32>, t_max: f32) -> bool {
    let inv_rd = safe_inv_dir(rd);
    let root = bvh_nodes[0];
    if intersect_aabb(ro, inv_rd, root.aabb_min, root.aabb_max, t_max) >= t_max {
        return false;
    }

    var stack: array<u32, 32>;
    var sp: i32 = 1;
    stack[0] = 0u;

    while sp > 0 {
        sp -= 1;
        let node = bvh_nodes[stack[sp]];
        if node.tri_count > 0u {
            let end_i = node.left_first + node.tri_count;
            for (var ti: u32 = node.left_first; ti < end_i; ti = ti + 1u) {
                let tri = bvh_tris[ti];
                let v0 = tri.v0_u0.xyz;
                let e1 = tri.e1_v0.xyz;
                let e2 = tri.e2_u1.xyz;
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
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = dot(e2, qvec) * inv_det;
                if t > 1.0 && t < t_max {
                    return true;
                }
            }
        } else {
            let left = node.left_first;
            let right = left + 1u;
            let n_l = bvh_nodes[left];
            let n_r = bvh_nodes[right];
            let d_l = intersect_aabb(ro, inv_rd, n_l.aabb_min, n_l.aabb_max, t_max);
            let d_r = intersect_aabb(ro, inv_rd, n_r.aabb_min, n_r.aabb_max, t_max);
            if d_r < t_max && sp < 32 {
                stack[sp] = right;
                sp += 1;
            }
            if d_l < t_max && sp < 32 {
                stack[sp] = left;
                sp += 1;
            }
        }
    }
    return false;
}

@fragment
fn fragment(
    in: VertexOutput,
) -> BvhFragOut {

    // 1. Per-pixel camera ray un-aberration + exact Thomas-Wigner rotation into the body's proper rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, mesh_u.aber_rapidity_and_inside.xyz);
    let body_world_dir = apply_wigner_quat(rest_dir, mesh_u.wigner_quat);
    let rd_local = normalize(quat_rotate(mesh_u.inv_rot_quat, body_world_dir));

    let ro_local = mesh_u.cam_local_and_dist.xyz;
    let dist_m = mesh_u.cam_local_and_dist.w;
    let c_unit_local = mesh_u.center_unit_local_and_bound.xyz;
    let r_bound = mesh_u.center_unit_local_and_bound.w * 1.06;
    let h_bound = dist_m - r_bound;

    // 2. Cancellation-free bounding sphere pre-test (shifts ray origin onto bounding sphere so
    //    BVH traversal stays millimeter-exact in f32 from 0.01 m landed out to 100 AU+)
    let hit_bound = intersect_ray_planet_exact(ro_local, rd_local, r_bound, h_bound, c_unit_local, dist_m);
    if hit_bound.t_range.y <= 0.0 {
        discard;
    }

    let t_entry = max(hit_bound.t_range.x, 0.0);
    let t_span = max(hit_bound.t_range.y - t_entry, 1.0);
    let is_far = dist_m >= 50.0 * r_bound;
    let ro_bvh = select(
        ro_local + rd_local * t_entry,
        hit_bound.normal_near * r_bound,
        is_far,
    );

    // Optional Terrell-Penrose differential retarded-time spin twist on the entering ray
    let omega_over_c = mesh_u.retarded_and_flags.x;
    let t_ref = mesh_u.retarded_and_flags.y;
    let ro_trace = apply_retarded_spin_twist(ro_bvh, omega_over_c, t_entry - t_ref);
    let rd_trace = normalize(apply_retarded_spin_twist(rd_local, omega_over_c, t_entry - t_ref));

    // 3. Traverse flat SAH BVH2 on GPU storage buffers (zero RTX hardware required)
    let hit = trace_bvh_closest(ro_trace, rd_trace, t_span + 10.0);
    if !hit.hit {
        discard;
    }

    let t_hit = t_entry + hit.t;
    let P_local = ro_trace + rd_trace * hit.t;
    let P_world = view.world_position.xyz + body_world_dir * t_hit;
    let V = -body_world_dir;

    let n_local = normalize(hit.normal);
    let N_world = normalize(quat_rotate(mesh_u.rot_quat, n_local));

    let sun_dir = normalize(mesh_u.sun_dir_and_intensity.xyz);
    let sun_scale = mesh_u.sun_dir_and_intensity.w;
    let roughness = mesh_u.base_color_and_roughness.a;
    let visor_tint = mesh_u.doppler_params.z;

    // Sample glTF regolith albedo with explicit mip level (safe in non-uniform BVH control flow)
    var albedo = mesh_u.base_color_and_roughness.rgb;
    if mesh_u.retarded_and_flags.z > 0.5 {
        let mip_lod = clamp(log2(max(t_hit / max(r_bound * 0.25, 100.0), 1.0)), 0.0, 6.0);
        albedo *= textureSampleLevel(albedo_tex, albedo_sampler, hit.uv, mip_lod).rgb;
    }

    // 4. Per-pixel 16-band CIE 1931 spectral Doppler (exact SR * GR `g_emit * g_obs`) & thermal IR glow
    let d_sr = doppler_from_rest_dir(
        rest_dir,
        mesh_u.flight_dir_and_beta.xyz,
        mesh_u.flight_dir_and_beta.w,
        mesh_u.doppler_params.x,
    );
    let g_grav = select(1.0, max(mesh_u.rel_gr_params.x, 1e-4), mesh_u.rel_gr_params.x > 0.0);
    let d_pixel = d_sr * g_grav;
    let albedo_shifted = spectral_reflected_sunlight_rgb(albedo, d_pixel);
    let albedo_luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));

    // 5. Solar illumination + REAL ray-traced crater self-shadowing across Phobos & Deimos.
    let ndotl_raw = dot(N_world, sun_dir);
    let terminator_wrap = smoothstep(-0.04, 0.08, ndotl_raw);
    let diffuse_core = max(ndotl_raw, 0.0);
    let lommel = mix(diffuse_core, pow(diffuse_core, 0.85), clamp((roughness - 0.55) * 1.4, 0.0, 0.5));
    var shadow_factor = 1.0;
    if ndotl_raw > 0.02 && dist_m < r_bound * 120.0 && mesh_u.retarded_and_flags.w > 0.01 {
        let sun_local = normalize(quat_rotate(mesh_u.inv_rot_quat, sun_dir));
        let bias = max(r_bound * 0.0015, 2.5);
        if trace_bvh_shadow_any(P_local + n_local * bias, sun_local, r_bound * 2.5) {
            shadow_factor = 1.0 - mesh_u.retarded_and_flags.w;
        }
    }

    var eclipse_rgb = vec3<f32>(1.0);
    if terminator_wrap > 0.0 {
        let p_rel_body = quat_rotate(mesh_u.rot_quat, P_local);
        eclipse_rgb = eval_celestial_eclipse_rgb(p_rel_body, sun_dir, mesh_u.eclipse_occ0_rel_and_r, mesh_u.eclipse_occ0_params)
            * eval_celestial_eclipse_rgb(p_rel_body, sun_dir, mesh_u.eclipse_occ1_rel_and_r, mesh_u.eclipse_occ1_params);
    }

    // Per-pixel rocky diurnal temperature modulated by real BVH crater self-shadowing & planetary eclipses
    var thermal_pixel = vec3<f32>(0.0);
    if d_pixel * (mesh_u.thermal_profile.y * 1.12) > 800.0 {
        let sun_local = normalize(quat_rotate(mesh_u.inv_rot_quat, sun_dir));
        let eclipse_lum = dot(eclipse_rgb, vec3<f32>(0.299, 0.587, 0.114));
        let shadow_vis = shadow_factor * (0.55 + 0.45 * eclipse_lum);
        let t_local = eval_local_planet_temperature(
            n_local,
            sun_local,
            albedo_luma,
            mesh_u.thermal_profile,
            shadow_vis,
        );
        let thermal_emissivity = 0.92 + 0.16 * clamp(albedo_luma, 0.0, 1.0);
        thermal_pixel = spectral_planet_thermal_rgb(t_local, d_pixel)
            * (visor_tint * thermal_emissivity);
    }

    let ambient_floor = mesh_u.doppler_params.w;
    let ambient = albedo_shifted * vec3<f32>(ambient_floor * 0.85, ambient_floor * 0.95, ambient_floor * 1.25) * visor_tint;
    let day_contrib = albedo_shifted * eclipse_rgb * (terminator_wrap * lommel * shadow_factor * 1.15 * sun_scale * visor_tint) + ambient;

    // 6. Ship bow, belly, and main-engine lights with exact round-trip double-Doppler (D^2)
    var bow_lit = vec3<f32>(0.0);
    var belly_lit = vec3<f32>(0.0);
    var engine_lit = vec3<f32>(0.0);
    let has_bow = dot(mesh_u.bow_spot_power_cos_inner.rgb, mesh_u.bow_spot_power_cos_inner.rgb) > 1e-8;
    let has_belly = dot(mesh_u.belly_spot_power_cos_inner.rgb, mesh_u.belly_spot_power_cos_inner.rgb) > 1e-8;
    let has_engine = dot(mesh_u.engine_light_power_and_pad.rgb, mesh_u.engine_light_power_and_pad.rgb) > 1e-8;
    if has_bow || has_belly || has_engine {
        var bow_geom = vec4<f32>(0.0);
        var belly_geom = vec4<f32>(0.0);
        var eng_l: EngineTubeSample;
        eng_l.geom = vec4<f32>(0.0);
        eng_l.spec_irr = vec3<f32>(0.0);
        var eng_r: EngineTubeSample;
        eng_r.geom = vec4<f32>(0.0);
        eng_r.spec_irr = vec3<f32>(0.0);
        if has_bow {
            bow_geom = eval_ship_spotlight_geom(
                P_world, N_world,
                mesh_u.bow_spot_pos_inv_range_sq,
                mesh_u.bow_spot_dir_cos_outer,
                mesh_u.bow_spot_power_cos_inner,
                2400.0,
            );
        }
        if has_belly {
            belly_geom = eval_ship_spotlight_geom(
                P_world, N_world,
                mesh_u.belly_spot_pos_inv_range_sq,
                mesh_u.belly_spot_dir_cos_outer,
                mesh_u.belly_spot_power_cos_inner,
                2400.0,
            );
        }
        if has_engine {
            let eng_mid = mesh_u.engine_light_pos_inv_range_sq.xyz;
            let eng_inv_r2 = mesh_u.engine_light_pos_inv_range_sq.w;
            let eng_dir = mesh_u.engine_light_axis_and_len.xyz;
            let eng_len = mesh_u.engine_light_axis_and_len.w;
            let eng_off = mesh_u.engine_light_right_and_sep.xyz * mesh_u.engine_light_right_and_sep.w;
            let eng_pow = mesh_u.engine_light_power_and_pad.rgb;
            let eng_spec_pow = mix(96.0, 16.0, roughness);
            eng_l = eval_single_engine_tube_light(P_world, N_world, V, eng_mid - eng_off, eng_dir, eng_len, eng_inv_r2, eng_pow, 2400.0, eng_spec_pow);
            eng_r = eval_single_engine_tube_light(P_world, N_world, V, eng_mid + eng_off, eng_dir, eng_len, eng_inv_r2, eng_pow, 2400.0, eng_spec_pow);
        }
        let bow_active = bow_geom.w > 0.0 && max(bow_geom.r, max(bow_geom.g, bow_geom.b)) > 1e-6;
        let belly_active = belly_geom.w > 0.0 && max(belly_geom.r, max(belly_geom.g, belly_geom.b)) > 1e-6;
        let eng_l_active = eng_l.geom.w > 0.0 && max(eng_l.geom.r, max(eng_l.geom.g, eng_l.geom.b)) > 1e-6;
        let eng_r_active = eng_r.geom.w > 0.0 && max(eng_r.geom.r, max(eng_r.geom.g, eng_r.geom.b)) > 1e-6;
        if bow_active || belly_active || eng_l_active || eng_r_active {
            let d_spot = d_pixel * d_pixel;
            let spot_albedo = spectral_reflected_sunlight_rgb(albedo, d_spot);
            if bow_active {
                bow_lit = finish_regolith_spotlight_lit(
                    P_world, N_world, V, spot_albedo, roughness,
                    mesh_u.bow_spot_pos_inv_range_sq.xyz,
                    bow_geom,
                );
            }
            if belly_active {
                belly_lit = finish_regolith_spotlight_lit(
                    P_world, N_world, V, spot_albedo, roughness,
                    mesh_u.belly_spot_pos_inv_range_sq.xyz,
                    belly_geom,
                );
            }
            if eng_l_active {
                engine_lit += finish_engine_regolith_lit(spot_albedo, roughness, eng_l);
            }
            if eng_r_active {
                engine_lit += finish_engine_regolith_lit(spot_albedo, roughness, eng_r);
            }
        }
    }

    let final_rgb = day_contrib + bow_lit + belly_lit + engine_lit + thermal_pixel;

    // 7. Write exact Reversed-Z depth along the observed camera ray (retarded universal light-travel depth)
    let t_depth_univ = body_rest_t_to_univ_depth(t_hit, body_world_dir, mesh_u.body_beta_and_gamma);
    var out: BvhFragOut;
    out.color = vec4<f32>(final_rgb, 1.0);
    out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    return out;
}
