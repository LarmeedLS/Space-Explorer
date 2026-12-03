#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}

struct DustHaloUniform {
    // RGB = tint multiplier, A = halo intensity scale (0.0 .. 0.10 * visor_scale)
    color_and_intensity: vec4<f32>,
};

@group(2) @binding(0) var<uniform> halo: DustHaloUniform;

struct DustHaloVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(5) color: vec4<f32>,
};

struct DustHaloVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vertex(in: DustHaloVertexInput) -> DustHaloVertexOutput {
    var out: DustHaloVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    // Pin the interstellar dust rainbow halo to the absolute infinite far plane (Z = 0.0 in Reversed-Z)
    // so Terra, Luna, Sol, and all foreground planets/moons cleanly occlude the background ring.
    out.clip_position.z = 0.0;
    out.color = in.color;
    return out;
}

@fragment
fn fragment(in: DustHaloVertexOutput) -> @location(0) vec4<f32> {
    let intensity = halo.color_and_intensity.a;
    let rgb = in.color.rgb * halo.color_and_intensity.rgb * (in.color.a * intensity);
    return vec4<f32>(rgb, 1.0);
}
