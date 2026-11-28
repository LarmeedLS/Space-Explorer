#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}

struct SolarCoronaUniform {
    // rgb: uniform HDR corona color matching Sol's blackbody / Doppler chromaticity
    // a:   overall corona strength (0.0 in SolarFilter mode)
    hdr_color: vec4<f32>,
    // Outer corona sphere radius multiple relative to Sol's photosphere (1.35)
    corona_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(2) @binding(0) var<uniform> uniforms: SolarCoronaUniform;

struct CoronaVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct CoronaVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) sol_center: vec3<f32>,
    @location(2) sol_radius: f32,
};

@vertex
fn vertex(in: CoronaVertexInput) -> CoronaVertexOutput {
    var out: CoronaVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.world_position = world_pos.xyz;
    // Exact rendered center & radius of Sol extracted directly from the instance transform
    out.sol_center = world_from_local[3].xyz;
    let corona_radius = length(world_from_local[0].xyz);
    out.sol_radius = max(corona_radius / max(uniforms.corona_scale, 1.01), 1.0);
    out.clip_position = position_world_to_clip(world_pos.xyz);
    return out;
}

@fragment
fn fragment(in: CoronaVertexOutput) -> @location(0) vec4<f32> {
    if (uniforms.hdr_color.a <= 0.001) {
        discard;
    }

    // Overflow-safe ray direction from camera through this fragment
    let ray_raw = in.world_position - view.world_position;
    let ray_max = max(abs(ray_raw.x), max(abs(ray_raw.y), abs(ray_raw.z)));
    let ray_dir = normalize(ray_raw / max(ray_max, 1e-6));

    // Vector from camera to Sol's center in units of R_sol (keeps all numbers O(1..1e6), zero f32 overflow)
    let to_sol_units = (in.sol_center - view.world_position) / in.sol_radius;
    let dist_sq = dot(to_sol_units, to_sol_units);
    let proj = dot(to_sol_units, ray_dir);
    let perp_sq = max(0.0, dist_sq - proj * proj);

    // Exact ray-sphere intersection with the outer corona shell [s_enter, s_exit] in front of camera (s >= 0).
    // Fully C1-continuous across proj = 0 and across the outer corona boundary — zero vertical cutoffs
    // when flying inside the corona (< 0.75 ls) and zero fog when outside looking away from Sol!
    let outer_r = uniforms.corona_scale;
    let half_chord_sq = outer_r * outer_r - perp_sq;
    if (half_chord_sq <= 0.0) {
        discard;
    }

    let half_chord = sqrt(half_chord_sq);
    let s_enter = max(0.0, proj - half_chord);
    let s_exit = max(0.0, proj + half_chord);
    let path_len = s_exit - s_enter;
    if (path_len <= 1e-4) {
        discard;
    }

    // 4-sample volumetric line integral of optically thin coronal plasma density exp(-9.5 * (r - 1))
    // along the actual forward ray segment inside the corona shell.
    let max_span = max(outer_r - 1.0, 0.05);
    let ds = path_len * 0.25;
    var optical_depth = 0.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let s = s_enter + (f32(i) + 0.5) * ds;
        let dt = s - proj;
        let r = sqrt(perp_sq + dt * dt);
        let d_limb = max(0.0, r - 1.0);
        let edge_fade = smoothstep(max_span, max_span * 0.15, d_limb);
        optical_depth += exp(-9.5 * d_limb) * edge_fade * ds;
    }

    // Normalize against tangential limb grazing path (~0.75 R_sol effective optical depth)
    let radial_glow = min(optical_depth * 1.15, 1.35);
    if (radial_glow <= 0.0005) {
        discard;
    }

    return vec4<f32>(uniforms.hdr_color.rgb * (radial_glow * uniforms.hdr_color.a), 1.0);
}
