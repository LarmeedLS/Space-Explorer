#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import space_explorer::relativity_ray::project_obs_depth
#import space_explorer::unified_sky_common::eval_curved_unified_sky

struct SkyVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
}

struct SkyVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_dir: vec3<f32>,
}

struct SkyCurvedFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vertex(in: SkyVertexInput) -> SkyVertexOutput {
    var out: SkyVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    out.clip_position.z = 0.0;
    out.local_dir = normalize(in.position);
    return out;
}

@fragment
fn fragment(in: SkyVertexOutput) -> SkyCurvedFragOut {
    let obs_dir = normalize(in.local_dir);
    let res = eval_curved_unified_sky(obs_dir, in.clip_position.xy);
    var out: SkyCurvedFragOut;
    out.color = vec4<f32>(res.rgb, 1.0);
    if res.w < 1.0e13 {
        out.depth = project_obs_depth(view.world_position.xyz, obs_dir, res.w, view.clip_from_world);
    } else {
        out.depth = 0.0;
    }
    return out;
}
