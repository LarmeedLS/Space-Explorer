#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}

struct GpuDetachedPlume {
    // x: trailing edge back_m (m, 0 while attached on coasting blowdown), y: tip front_m (m),
    // z: peak throttle at cutoff [0..1.8], w: HDR emissive strength with rapid exponential cooling
    geom_and_power: vec4<f32>,
    // x: smooth detachment pinch/expansion progress [0..1],
    // y: thermal cooling color shift [0..1] (0 white-hot -> 1 deep cooling ember),
    // z: vacuum lateral expansion scale [1.0..1.8] as density drops,
    // w: original active flame length at cutoff (m) so rotational bend never snaps straight
    style: vec4<f32>,
};

struct GpuBvhNode {
    aabb_min: vec3<f32>,
    left_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
};

struct GpuShadowTriangle {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
};

struct MainEnginePlumeUniform {
    // rgb: linear relativistic flame color (amber -> cyan -> magenta -> hottest blackbody blue-white),
    // a: active flame HDR emissive strength
    color_and_strength: vec4<f32>,
    // rgb: incandescent white-hot inner core tint, a: monotonically integrated 3D fire advection phase
    core_and_time: vec4<f32>,
    // x: active attached throttle [0.0 idle .. 1.0 thrust .. 1.8 boost],
    // y: box width (m), z: box height (m), w: total box length (m)
    throttle_and_dims: vec4<f32>,
    // xy: inertial plume tail bend in ship-local meters (from yaw/pitch/strafe),
    // z: canopy visor transmittance [0.15..1.0], w: active ground-wash splash radius (m, 0 = off)
    bend_and_visor: vec4<f32>,
    // Nearest solid surface plane in plume-local meters:
    // xyz = outward ground normal in ship-local space (0,0,0 when in deep space),
    // w = height of nozzle exit above visual ground surface (m)
    ground_plane: vec4<f32>,
    // x: active attached flame length (m), y: monotonically integrated Mach shock phase (rad),
    // z: live detached cloud count in storage buffer, w: per-engine ground-wash HDR strength
    active_and_meta: vec4<f32>,
    // xyz: engine nozzle exit center in ship-local meters (for exact Corvette BVH2 hull occlusion),
    // w: ground-wash vertical height scale [0..1]
    engine_origin_and_wash: vec4<f32>,
};

@group(2) @binding(0) var<uniform> mat: MainEnginePlumeUniform;
@group(2) @binding(1) var<storage, read> ghosts: array<GpuDetachedPlume>;
@group(2) @binding(2) var<storage, read> ship_bvh_nodes: array<GpuBvhNode>;
@group(2) @binding(3) var<storage, read> ship_bvh_tris: array<GpuShadowTriangle>;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    // Fragment position on bounding box face [-0.5, +0.5]^3
    @location(0) local_pos: vec3<f32>,
    // Camera position transformed into the exact same unit bounding box space
    @location(1) cam_local: vec3<f32>,
};

@vertex
fn vertex(v: VertexInput) -> VertexOutput {
    let world_from_local = mesh_functions::get_world_from_local(v.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(v.position, 1.0),
    ).xyz;

    // Exact orthogonal-scaled inverse transform of camera position into unit box space [-0.5, 0.5]^3
    let c0 = world_from_local[0].xyz;
    let c1 = world_from_local[1].xyz;
    let c2 = world_from_local[2].xyz;
    let center = world_from_local[3].xyz;
    let cam_rel = view.world_position - center;
    let cam_local = vec3<f32>(
        dot(cam_rel, c0) / max(dot(c0, c0), 1e-8),
        dot(cam_rel, c1) / max(dot(c1, c1), 1e-8),
        dot(cam_rel, c2) / max(dot(c2, c2), 1e-8),
    );

    var out: VertexOutput;
    out.clip_position = position_world_to_clip(world_pos);
    out.local_pos = v.position;
    out.cam_local = cam_local;
    return out;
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

// Stackless DFS-preorder SAH BVH2 closest-hit ray traversal in ship-local meters against the
// Corvette hull triangles. Clips plume raymarch `t_exit` pixel-accurately behind metal tail wings,
// shrouds, and stern panels even when ground-wash expands the bounding box to 90 m.
fn trace_ship_hull_closest_hit(ro: vec3<f32>, rd: vec3<f32>, t_max_in: f32) -> f32 {
    let node_count = arrayLength(&ship_bvh_nodes);
    if node_count <= 1u {
        return t_max_in;
    }
    let inv_rd = vec3<f32>(
        select(sign(rd.x) * 1e8, 1.0 / rd.x, abs(rd.x) > 1e-8),
        select(sign(rd.y) * 1e8, 1.0 / rd.y, abs(rd.y) > 1e-8),
        select(sign(rd.z) * 1e8, 1.0 / rd.z, abs(rd.z) > 1e-8),
    );
    var best_t = t_max_in;
    var idx: u32 = 0u;
    while idx < node_count {
        let node = ship_bvh_nodes[idx];
        let hit_box = intersect_aabb_hit_bounded(ro, inv_rd, node.aabb_min, node.aabb_max, 0.05, best_t);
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
                    if t > 0.05 && t < best_t {
                        best_t = t;
                    }
                }
            }
            idx = idx + 1u;
        }
    }
    return best_t;
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// Rotated-octave 3D fBm so consecutive octaves never align with the XYZ grid axes
// (eliminates blocky cubic noise puffs along long 120 m afterburner tails).
fn fbm_fire(p_in: vec3<f32>) -> f32 {
    let rot = mat3x3<f32>(
        vec3<f32>( 0.80,  0.60,  0.00),
        vec3<f32>(-0.36,  0.48,  0.80),
        vec3<f32>( 0.48, -0.64,  0.60),
    );
    var p = p_in;
    var val = 0.0;
    var amp = 0.54;
    for (var i = 0; i < 3; i = i + 1) {
        val += amp * value_noise_3d(p);
        p = (rot * p) * 2.09 + vec3<f32>(11.3, -7.1, 17.9);
        amp *= 0.47;
    }
    return val;
}

// Interleaved gradient noise for smooth, banding-free per-pixel raymarch jitter
fn ign_jitter(xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(xy, vec2<f32>(0.06711056, 0.00583715))));
}

// Rounded 2D box signed distance (returns 0 inside rounded core, >0 outside)
fn sd_rounded_box_2d(p: vec2<f32>, half_ext: vec2<f32>, corner_r: f32) -> f32 {
    let q = abs(p) - max(half_ext - vec2<f32>(corner_r), vec2<f32>(0.0));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - corner_r;
}

// Evaluates the rectangular plasma jet profile for either the attached active plume
// (`detach_u = 0, cool_shift = 0, expand_scale = 1`) or a rapidly cooling & expanding blowdown
// plume (`cool_shift > 0, expand_scale > 1`; if left behind by real ship acceleration, `detach_u`
// flares the exposed rear face immediately into a curved turbulent expanding wave front).
fn eval_jet_profile(
    xy: vec2<f32>,
    p_m_z: f32,
    z_t: f32,
    thr_in: f32,
    shock_phase: f32,
    fire_turb: f32,
    turb_lo: f32,
    flame_col: vec3<f32>,
    core_col: vec3<f32>,
    deep_col: vec3<f32>,
    include_throat_occ: bool,
    detach_u: f32,
    cool_shift: f32,
    expand_scale: f32,
) -> vec4<f32> {
    if z_t <= 0.0005 || z_t >= 0.9995 {
        return vec4<f32>(0.0);
    }
    let active_thr = clamp(thr_in, 0.0, 1.8);
    let burn_u = clamp(active_thr, 0.0, 1.0);

    // Gas right at the metal throat (`z_t = 0`) is confined by the nozzle walls and only expands
    // outward once clear of the aperture (`z_t > 0`), preventing a flat expanding rectangle from
    // bulging out past the shroud on shutdown. As it cools/detaches, corners round organically.
    let nozzle_clear = smoothstep(0.0, 0.24, z_t);
    let eff_expand = mix(1.0, expand_scale, nozzle_clear);
    let back_flare = mix(1.0, 1.0 + 0.45 * (1.0 - smoothstep(0.0, 0.42, z_t)), detach_u);
    let lat_scale = eff_expand * back_flare;

    // 1. Crisp thin rectangular nozzle exit (10.2 x 5.0 m, 2:1 horizontal aspect)
    let slat_half_w = 4.90 * (1.0 - 0.14 * z_t) * lat_scale;
    let slat_half_h = mix(0.52, 1.10, smoothstep(0.0, 0.10, z_t)) * lat_scale;
    let d_s0 = sd_rounded_box_2d(xy - vec2<f32>(0.0,  1.95 * back_flare), vec2<f32>(slat_half_w, slat_half_h), 0.24);
    let d_s1 = sd_rounded_box_2d(xy - vec2<f32>(0.0,  0.65 * back_flare), vec2<f32>(slat_half_w, slat_half_h), 0.24);
    let d_s2 = sd_rounded_box_2d(xy - vec2<f32>(0.0, -0.65 * back_flare), vec2<f32>(slat_half_w, slat_half_h), 0.24);
    let d_s3 = sd_rounded_box_2d(xy - vec2<f32>(0.0, -1.95 * back_flare), vec2<f32>(slat_half_w, slat_half_h), 0.24);
    let d_slats = min(min(d_s0, d_s1), min(d_s2, d_s3));

    // Unified thin rectangular plasma lance tapering smoothly into a sharp fiery tail;
    // cooling/expanding exhaust smoothly rounds from a rectangular exit into a soft organic oval.
    let taper = pow(z_t, 0.78);
    let core_half_w = mix(4.95, 0.68, taper) * lat_scale;
    let core_half_h = mix(2.35, 0.34, taper) * lat_scale;
    let round_u = clamp(cool_shift * 0.85 + detach_u * 0.65, 0.0, 1.0) * max(nozzle_clear, detach_u);
    let core_corner = mix(mix(0.32, 0.24, z_t), min(core_half_w, core_half_h), round_u);
    let d_unified = sd_rounded_box_2d(xy, vec2<f32>(core_half_w, core_half_h), core_corner);

    let merge_t = max(smoothstep(0.0, mix(0.14, 0.055, burn_u), z_t), max(detach_u, cool_shift * 0.65));
    let d_jet = mix(d_slats, d_unified, merge_t);

    // Tight rectangular outer ionization envelope (rounds & diffuses smoothly as cooling gas expands)
    let sheath_half_w = mix(5.05, 1.70, pow(z_t, 0.82)) * lat_scale;
    let sheath_half_h = mix(2.42, 0.82, pow(z_t, 0.82)) * lat_scale;
    let sheath_corner = mix(mix(0.42, 0.32, z_t), min(sheath_half_w, sheath_half_h), round_u);
    let d_sheath = sd_rounded_box_2d(xy, vec2<f32>(sheath_half_w, sheath_half_h), sheath_corner);

    // Supersonic Mach shock diamond nodes dissipate quickly as chamber pressure drops
    let shock_freq = mix(0.62, 0.34, active_thr / 1.8);
    let shock_wave = 0.5 + 0.5 * cos(p_m_z * shock_freq - shock_phase);
    let shock_boost = 1.0 + 0.52 * pow(shock_wave, 2.4) * (1.0 - z_t) * smoothstep(0.015, 0.12, z_t) * (1.0 - 0.85 * cool_shift);

    // Anisotropic turbulent fire licks: tight near the nozzle exit, freer downstream & while diffusing
    let lick_scale = max(mix(0.22, 1.75, pow(z_t, 0.85)), max(detach_u, cool_shift * 0.8) * 1.35);
    let lick_disp = (fire_turb - 0.48) * lick_scale;
    let d_flame = d_jet - lick_disp;

    let entry_ramp = smoothstep(0.0, 0.012, z_t);
    let tip_fade = smoothstep(1.0, 0.48, z_t);
    let core_pow = mix(2.5, 1.65, active_thr / 1.8) + cool_shift * 2.1;
    let tail_pow = mix(2.0, 1.22, active_thr / 1.8) + cool_shift * 1.2;
    let core_axial = pow(max(1.0 - z_t, 0.0), core_pow) * smoothstep(0.92, 0.36, z_t);
    let tail_axial = pow(max(1.0 - z_t, 0.0), tail_pow) * tip_fade;

    // Softer radial falloff as the cooling gas & flared rear face expand and drop in density
    let radial_soft = 1.0 / max(lat_scale, 1.0);

    // Zone A: Blazing white-hot inner throat & core lance (cools faster than outer ember mantle)
    let core_d = max(d_flame + 0.12, 0.0);
    let core_rad = exp(-core_d * mix(2.35, 1.35, z_t) * radial_soft - core_d * core_d * 0.35 * radial_soft);
    let core_dens = core_rad * core_axial * shock_boost * (0.76 + 0.52 * fire_turb)
        * (1.0 - 0.78 * cool_shift);

    // Zone B: Fiery turbulent mid-mantle diffusing rapidly and smoothly off the sides
    let mantle_d = max(d_flame, 0.0);
    let mantle_rad = exp(-mantle_d * mix(1.65, 1.05, z_t) * radial_soft - mantle_d * mantle_d * 0.22 * radial_soft);
    let mantle_licks = mix(0.72 + 0.56 * fire_turb, smoothstep(0.24, 0.84, fire_turb + 0.18), z_t);
    let mantle_dens = mantle_rad * tail_axial * mantle_licks;

    // Zone C: Fast-diffusing soft outer ionized veil
    let sheath_d = max(d_sheath, 0.0);
    let sheath_rad = exp(-sheath_d * mix(1.85, 1.18, z_t) * radial_soft - sheath_d * sheath_d * 0.28 * radial_soft);
    let sheath_dens = sheath_rad * tail_axial * (0.42 + 0.62 * turb_lo) * mix(0.10, 0.24, burn_u);

    // Concentrated incandescent flare strictly at the nozzle aperture (dims rapidly on cutoff/detach)
    let nozzle_d = max(d_unified, 0.0);
    let nozzle_flare = exp(-pow(z_t / 0.10, 2.0))
        * exp(-nozzle_d * 1.95 - nozzle_d * nozzle_d * 0.45)
        * mix(0.45, 1.35, burn_u)
        * max(1.0 - max(detach_u, cool_shift * 0.9), 0.0);

    // Radiative thermal cooling tint shift (white-hot -> golden fire -> rich cooling amber ember)
    let eff_core_col = mix(core_col, flame_col, cool_shift * 0.88);
    let eff_flame_col = mix(flame_col, deep_col, cool_shift * 0.72);

    let rgb = (eff_core_col * (core_dens * 0.72 + nozzle_flare * 0.76)
        + eff_flame_col * (mantle_dens * 0.60 + nozzle_flare * 0.36)
        + deep_col * (sheath_dens * 0.48)) * entry_ramp;

    var occ = 0.0;
    if include_throat_occ {
        occ = nozzle_flare * 0.95 * burn_u * entry_ramp;
    }
    return vec4<f32>(rgb, occ);
}

// Evaluates supersonic radial ground-impingement spreading & Mach stagnation shock dome driven by
// exact per-engine transit-delayed `wash_eff_str` from `mat.active_and_meta.w`.
fn eval_ground_wash(
    p_m: vec3<f32>,
    g_n: vec3<f32>,
    h_ground: f32,
    z_hit: f32,
    wash_radius: f32,
    flow_phase: f32,
    flame_col: vec3<f32>,
    core_col: vec3<f32>,
    deep_col: vec3<f32>,
    wash_eff_str: f32,
    wash_height_scale: f32,
) -> vec3<f32> {
    if wash_radius <= 0.1 || g_n.z >= -0.05 || wash_eff_str <= 0.00005 {
        return vec3<f32>(0.0);
    }

    let impact_pt = vec3<f32>(0.0, 0.0, max(z_hit, 0.0));
    let rel = p_m - impact_pt;
    let rel_tan = rel - g_n * dot(rel, g_n);
    let r_tan = length(rel_tan);

    let exh_tan_raw = vec3<f32>(0.0, 0.0, 1.0) - g_n * g_n.z;
    let exh_tan_len = length(exh_tan_raw);
    let oblique_dir = select(
        vec3<f32>(0.0, 0.0, 1.0),
        exh_tan_raw / max(exh_tan_len, 1e-4),
        exh_tan_len > 1e-4,
    );
    let rad_dir = select(
        vec3<f32>(1.0, 0.0, 0.0),
        rel_tan / max(r_tan, 1e-4),
        r_tan > 0.05,
    );
    let cos_flow = dot(rad_dir, oblique_dir);
    let dir_stretch = 1.0 + exh_tan_len * (0.65 * cos_flow);
    let r_eff = r_tan / max(dir_stretch, 0.48);

    let r_frac = clamp(r_eff / max(wash_radius, 1.0), 0.0, 1.5);
    let wash_h_thick = mix(1.4, 3.4, clamp(r_frac, 0.0, 1.0)) * mix(0.45, 1.0, wash_height_scale);

    let p_wash_n = rel_tan * 0.24 - rad_dir * (flow_phase * 0.95) + g_n * (h_ground * 0.42);
    let wash_lo = fbm_fire(p_wash_n);
    let wash_hi = value_noise_3d(p_wash_n * 2.4 - rad_dir * (flow_phase * 0.65));
    let wash_turb = wash_lo * 0.62 + wash_hi * 0.38;

    let noisy_r = r_eff / max(wash_radius * (0.76 + 0.44 * wash_turb), 0.5);
    let wash_rad = exp(-noisy_r * noisy_r * 2.3) * smoothstep(1.22, 0.58, noisy_r);
    let h_ratio = h_ground / max(wash_h_thick, 0.4);
    let wash_h = smoothstep(0.0, 0.06, h_ground) * exp(-h_ratio - h_ratio * h_ratio * 0.22);
    let front_safe = smoothstep(0.0, max(wash_radius * 0.55, 6.0), p_m.z);
    let wash_dens = wash_rad * wash_h * front_safe * (0.70 + 0.95 * wash_turb);

    let stag_r2 = max(wash_radius * 0.32, 2.5);
    let stag_dens = exp(-(r_tan * r_tan) / (stag_r2 * stag_r2))
        * smoothstep(0.0, 0.06, h_ground)
        * exp(-h_ground * 0.52 - h_ground * h_ground * 0.05)
        * front_safe;

    return (core_col * (stag_dens * 2.40 + wash_dens * 0.85)
        + flame_col * (wash_dens * 2.15 + stag_dens * 0.80)
        + deep_col * (wash_dens * 1.10)) * wash_eff_str;
}

// Evaluates volumetric fire & plasma emission (HDR-scaled) and throat self-occlusion at `p_m`.
fn sample_plume_volume(
    p_m: vec3<f32>,
    box_len: f32,
    active_len: f32,
    active_thr: f32,
    active_strength: f32,
    flow_phase: f32,
    shock_phase: f32,
    ghost_count: u32,
    flame_col: vec3<f32>,
    core_col: vec3<f32>,
    deep_col: vec3<f32>,
    eval_active: bool,
    eval_ghosts: bool,
) -> vec4<f32> {
    if p_m.z <= 0.002 || p_m.z >= box_len - 0.002 {
        return vec4<f32>(0.0);
    }

    // Physical surface impingement check: never let fire clip below the nearest planet/moon surface
    let g_n = mat.ground_plane.xyz;
    let has_ground = dot(g_n, g_n) > 0.5;
    var h_ground: f32 = 1.0e6;
    var ground_clip: f32 = 1.0;
    if has_ground {
        h_ground = dot(p_m, g_n) + mat.ground_plane.w;
        if h_ground <= 0.0 {
            return vec4<f32>(0.0);
        }
        ground_clip = smoothstep(0.0, 0.06, h_ground);
    }

    let z_t_box = clamp(p_m.z / max(box_len, 1.0), 0.0, 1.0);
    let bend = mat.bend_and_visor.xy;
    let xy_box = p_m.xy - bend * (z_t_box * z_t_box);

    // Compute rotated-octave 3D fire turbulence ONCE per step using monotonically integrated `flow_phase`
    let p_n = vec3<f32>(
        xy_box.x * 0.34,
        xy_box.y * 0.46,
        p_m.z * 0.145 - flow_phase,
    );
    let turb_lo = fbm_fire(p_n);
    let turb_hi = value_noise_3d(
        vec3<f32>(
            p_n.x * 1.9 + p_n.z * 1.1,
            p_n.y * 2.1 - p_n.x * 0.9,
            p_n.z * 2.2 - flow_phase * 0.75,
        ) + vec3<f32>(1.7, -2.3, 4.1)
    );
    let fire_turb = turb_lo * 0.65 + turb_hi * 0.35;

    var total_rgb = vec3<f32>(0.0);
    var total_occ: f32 = 0.0;

    // 1. Attached active plume (either 6.5 m idle pilot flame or actively spooling/burning jet)
    if eval_active && p_m.z < active_len {
        let z_t_act = clamp(p_m.z / max(active_len, 1.0), 0.0, 1.0);
        let xy_act = p_m.xy - bend * (z_t_act * z_t_act);
        let act = eval_jet_profile(
            xy_act,
            p_m.z,
            z_t_act,
            active_thr,
            shock_phase,
            fire_turb,
            turb_lo,
            flame_col,
            core_col,
            deep_col,
            true,
            0.0,
            0.0,
            1.0,
        );
        total_rgb += act.rgb * (active_strength * ground_clip);
        total_occ += act.w * ground_clip;
    }

    // 2. Cooling blowdown / detached exhaust clouds + transit-delayed ground-impingement splash
    if eval_ghosts {
        for (var gi: u32 = 0u; gi < ghost_count; gi = gi + 1u) {
            let rec = ghosts[gi];
            let g_back = rec.geom_and_power.x;
            let g_front = rec.geom_and_power.y;
            let g_thr = rec.geom_and_power.z;
            let g_str = rec.geom_and_power.w;
            let g_detach_u = rec.style.x;
            let g_cool = rec.style.y;
            let g_expand = max(rec.style.z, 1.0);
            let g_orig_len = max(rec.style.w, 1.0);

            if g_str > 0.00005 && p_m.z > g_back - 10.0 && p_m.z < g_front {
                // Evaluate rotational bend against this cloud's own cutoff length `g_orig_len`
                // (not `box_len`, which earlier detached clouds can stretch to 300+ m when spamming
                // thrust), preserving exact bend continuity on release with zero snap-straight jump.
                let g_bend_t = clamp(p_m.z / g_orig_len, 0.0, 1.25);
                let xy_g = p_m.xy - bend * (g_bend_t * g_bend_t);
                // Non-flat curved + turbulent detachment surface (parabolic core velocity profile
                // plus 3D eddies) so even 1 m behind the nozzles the detached face is a billowing
                // expanding flame front rather than a flat vertical cut.
                let r_norm_sq = (xy_g.x * xy_g.x) / 25.0 + (xy_g.y * xy_g.y) / 6.25;
                let curved_back = g_back
                    + (0.50 * min(r_norm_sq, 1.8) - 0.35) * 6.5 * g_detach_u
                    + (fire_turb - 0.5) * 11.5 * g_detach_u;
                if p_m.z > curved_back - 4.0 {
                    let g_start = max(g_back, 0.0);
                    let g_span = max(g_front - g_start, 1.0);
                    let g_zt = clamp((p_m.z - g_start) / g_span, 0.0, 1.0);
                    let back_mask = mix(
                        1.0,
                        smoothstep(curved_back - 3.5, curved_back + 8.5, p_m.z),
                        g_detach_u,
                    );
                    let g_res = eval_jet_profile(
                        xy_g,
                        p_m.z,
                        g_zt,
                        g_thr,
                        shock_phase,
                        fire_turb,
                        turb_lo,
                        flame_col,
                        core_col,
                        deep_col,
                        false,
                        g_detach_u,
                        g_cool,
                        g_expand,
                    );
                    total_rgb += g_res.rgb * (g_str * back_mask * ground_clip);
                }
            }
        }

        // 3. Supersonic ground-impingement wall-jet spread (precomputed per-engine with transit delay)
        let wash_radius = mat.bend_and_visor.w;
        let wash_eff_str = mat.active_and_meta.w;
        if has_ground && wash_radius > 0.1 && wash_eff_str > 0.00005 && g_n.z < -0.05 {
            let z_hit = mat.ground_plane.w / max(-g_n.z, 0.05);
            let wash_h_scale = mat.engine_origin_and_wash.w;
            total_rgb += eval_ground_wash(
                p_m,
                g_n,
                h_ground,
                z_hit,
                wash_radius,
                flow_phase,
                flame_col,
                core_col,
                deep_col,
                wash_eff_str,
                wash_h_scale,
            );
        }
    }

    return vec4<f32>(total_rgb, total_occ);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> @location(0) vec4<f32> {
    // Dual-sided volume face selection (matching `cull_mode = None`):
    // - Camera OUTSIDE the plume box: render FRONT faces only so far faces poking behind Layer 0
    //   planetary terrain never fail the hardware depth test and clip the above-ground flame.
    // - Camera INSIDE the plume box: render BACK faces only so flying inside the jet never vanishes.
    let ro = in.cam_local;
    let cam_inside = abs(ro.x) < 0.499 && abs(ro.y) < 0.499 && abs(ro.z) < 0.499;
    if cam_inside == is_front {
        discard;
    }

    let to_face = in.local_pos - ro;
    let face_dist = length(to_face);
    if face_dist <= 1e-5 {
        discard;
    }
    let rd = to_face / face_dist;

    // Ray-AABB entry/exit against unit box [-0.5, +0.5]^3 (identical for front and back faces)
    let inv_rd = vec3<f32>(
        select(sign(rd.x) * 1e8, 1.0 / rd.x, abs(rd.x) > 1e-8),
        select(sign(rd.y) * 1e8, 1.0 / rd.y, abs(rd.y) > 1e-8),
        select(sign(rd.z) * 1e8, 1.0 / rd.z, abs(rd.z) > 1e-8),
    );
    let t0 = (vec3<f32>(-0.5) - ro) * inv_rd;
    let t1 = (vec3<f32>( 0.5) - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    var t_enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    var t_exit = min(min(tmax.x, tmax.y), tmax.z);
    if t_exit <= t_enter {
        discard;
    }

    let dims = mat.throttle_and_dims.yzw; // (box_w, box_h, box_len)
    let active_thr = mat.throttle_and_dims.x;
    let active_len = mat.active_and_meta.x;
    let shock_phase = mat.active_and_meta.y;
    let ghost_count = min(u32(mat.active_and_meta.z + 0.5), arrayLength(&ghosts));
    let flow_phase = mat.core_and_time.w;
    let flame_col = max(mat.color_and_strength.rgb, vec3<f32>(0.0));
    let active_strength = mat.color_and_strength.a;
    let core_col = max(mat.core_and_time.rgb, vec3<f32>(0.0));
    let deep_col = pow(max(flame_col, vec3<f32>(0.001)), vec3<f32>(1.32));
    let visor_dim = mat.bend_and_visor.z;

    // Analytically clip the ray segment [t_enter, t_exit] to the above-ground half-space so all
    // raymarch steps concentrate strictly inside the above-ground flame & surface wash.
    let g_n = mat.ground_plane.xyz;
    if dot(g_n, g_n) > 0.5 {
        let ro_m = vec3<f32>(ro.x * dims.x, ro.y * dims.y, (ro.z + 0.5) * dims.z);
        let rd_m = rd * dims;
        let h0 = dot(ro_m, g_n) + mat.ground_plane.w;
        let dh = dot(rd_m, g_n);
        if abs(dh) > 1e-5 {
            let t_plane = -h0 / dh;
            if dh > 0.0 {
                t_enter = max(t_enter, t_plane);
            } else {
                t_exit = min(t_exit, t_plane);
            }
        } else if h0 <= 0.0 {
            discard;
        }
        if t_exit <= t_enter {
            discard;
        }
    }

    // Clip `t_exit` pixel-accurately against the 200,929-triangle Corvette hull BVH2 so metal
    // tail wings, stern nacelles, and engine shrouds strictly occlude any flames behind them
    // (while any flame/glow in front of the hull still renders smoothly).
    let rd_world_len_per_unit = length(rd * dims);
    if rd_world_len_per_unit > 1e-5 {
        let ro_ship = mat.engine_origin_and_wash.xyz
            + vec3<f32>(ro.x * dims.x, ro.y * dims.y, (ro.z + 0.5) * dims.z);
        let rd_ship = (rd * dims) / rd_world_len_per_unit;
        let t_exit_m = t_exit * rd_world_len_per_unit;
        let t_hull_m = trace_ship_hull_closest_hit(ro_ship, rd_ship, t_exit_m);
        t_exit = min(t_exit, t_hull_m / rd_world_len_per_unit);
        if t_exit <= t_enter {
            discard;
        }
    }

    let jitter = ign_jitter(in.clip_position.xy);
    let split_active = ghost_count > 0u;

    var acc_rgb = vec3<f32>(0.0);
    var acc_occ: f32 = 0.0;

    // Whenever any cooling/detached clouds are active, march the attached active zone [0 .. active_len]
    // over its exact sub-segment so the resting pilot flame or a newly igniting burn stays 100%
    // invariant in size and brightness regardless of how far clouds stretch `box_len`.
    if split_active {
        let z_cut = (active_len / max(dims.z, 1.0)) - 0.5;
        var t_a0 = t_enter;
        var t_a1 = t_exit;
        if abs(rd.z) > 1e-6 {
            let t_z = (z_cut - ro.z) / rd.z;
            if rd.z > 0.0 {
                t_a1 = min(t_a1, t_z);
            } else {
                t_a0 = max(t_a0, t_z);
            }
        } else if ro.z > z_cut {
            t_a1 = t_a0 - 1.0;
        }
        if t_a1 > t_a0 {
            const ACT_STEPS: u32 = 20u;
            let seg_act_local = t_a1 - t_a0;
            let seg_act_m = seg_act_local * rd_world_len_per_unit;
            let dt_act = seg_act_local / f32(ACT_STEPS);
            let ds_act = min(seg_act_m, 26.0) / (f32(ACT_STEPS) * 6.5);
            for (var i: u32 = 0u; i < ACT_STEPS; i = i + 1u) {
                let t = t_a0 + (f32(i) + jitter) * dt_act;
                let p_box = ro + rd * t;
                let z_t = p_box.z + 0.5;
                let edge_fade = smoothstep(0.5, 0.34, abs(p_box.x)) * smoothstep(0.5, 0.34, abs(p_box.y));
                let p_m = vec3<f32>(p_box.x * dims.x, p_box.y * dims.y, z_t * dims.z);
                let s = sample_plume_volume(
                    p_m, dims.z, active_len, active_thr, active_strength,
                    flow_phase, shock_phase, 0u, flame_col, core_col, deep_col,
                    true, false,
                );
                let w = ds_act * edge_fade;
                acc_rgb += s.rgb * w;
                acc_occ += s.w * w;
            }
        }
    }

    // Main march across the full bounding box (36 steps normally; 52 steps when viewing down
    // a long multi-cloud train so short puffs never alias).
    let seg_local = t_exit - t_enter;
    let seg_meters = seg_local * rd_world_len_per_unit;
    let steps_u: u32 = select(36u, 52u, ghost_count > 0u && seg_meters > 140.0);
    let dt_local = seg_local / f32(steps_u);
    let ds_weight = min(seg_meters, 26.0) / (f32(steps_u) * 6.5);

    for (var i: u32 = 0u; i < steps_u; i = i + 1u) {
        let t = t_enter + (f32(i) + jitter) * dt_local;
        let p_box = ro + rd * t;
        let z_t = p_box.z + 0.5;
        let edge_fade = smoothstep(0.5, 0.34, abs(p_box.x)) * smoothstep(0.5, 0.34, abs(p_box.y));
        let p_m = vec3<f32>(p_box.x * dims.x, p_box.y * dims.y, z_t * dims.z);
        let s = sample_plume_volume(
            p_m, dims.z, active_len, active_thr, active_strength,
            flow_phase, shock_phase, ghost_count, flame_col, core_col, deep_col,
            !split_active, true,
        );
        let w = ds_weight * edge_fade;
        acc_rgb += s.rgb * w;
        acc_occ += s.w * w;
    }

    let hdr = acc_rgb * visor_dim;
    // Premultiplied alpha: 0.0 on outer diffuse flames (pure additive over stars), rising smoothly
    // toward 0.92 strictly inside the blinding incandescent throat so dark metal bars vanish in fire.
    let alpha = clamp(1.0 - exp(-acc_occ * 1.45), 0.0, 0.92);
    if max(max(hdr.r, hdr.g), max(hdr.b, alpha)) < 0.00005 {
        discard;
    }
    return vec4<f32>(hdr, alpha);
}
