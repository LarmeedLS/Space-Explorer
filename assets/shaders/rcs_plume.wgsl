#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}

struct RcsPlumeUniform {
    // rgb: linear outer plasma/fire color, a: HDR emissive strength
    outer_color_and_strength: vec4<f32>,
    // rgb: linear hot inner flame core color, a: simulation-scaled animation time
    core_color_and_time: vec4<f32>,
};

@group(2) @binding(0) var<uniform> mat: RcsPlumeUniform;

struct RcsPuffVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    // Packed per-puff attributes: x = normalized life_t [0..1], y = intensity [0..1], z = unique puff seed [0..1]
    @location(1) normal: vec3<f32>,
    // Velocity-aligned billboard local coords: x in [-1, 1] along exhaust flow, y in [-1, 1] across width
    @location(2) uv: vec2<f32>,
};

struct RcsPuffVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) puff_params: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vertex(v: RcsPuffVertexInput) -> RcsPuffVertexOutput {
    let world_from_local = mesh_functions::get_world_from_local(v.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(v.position, 1.0),
    ).xyz;

    var out: RcsPuffVertexOutput;
    out.clip_position = position_world_to_clip(world_pos);
    out.puff_params = v.normal;
    out.uv = v.uv;
    return out;
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// C2-continuous quintic 3D value noise for turbulent plasma flame filaments
fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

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

fn fbm_flame(p_in: vec3<f32>) -> f32 {
    let rot = mat3x3<f32>(
        vec3<f32>( 0.00,  0.80,  0.60),
        vec3<f32>(-0.80,  0.36, -0.48),
        vec3<f32>(-0.60, -0.48,  0.64),
    );
    var p = p_in;
    var val = 0.0;
    var amp = 0.56;
    for (var i = 0; i < 3; i = i + 1) {
        val += amp * value_noise_3d(p);
        p = rot * p * 2.04 + vec3<f32>(13.7, -7.9, 19.1);
        amp *= 0.45;
    }
    return val;
}

@fragment
fn fragment(in: RcsPuffVertexOutput) -> @location(0) vec4<f32> {
    // Subtle downstream flame taper: rounded pressurized throat base narrowing toward fiery tip
    let downstream_taper = 1.0 + max(in.uv.x, 0.0) * 0.42;
    let shaped_uv = vec2<f32>(in.uv.x, in.uv.y * downstream_taper);
    let r2 = dot(shaped_uv, shaped_uv);
    if r2 >= 1.0 {
        discard;
    }

    let life_t = clamp(in.puff_params.x, 0.0, 1.0);
    let puff_amp = in.puff_params.y;
    let seed = in.puff_params.z;
    if puff_amp <= 0.004 || life_t >= 0.995 {
        discard;
    }

    let outer_color = max(mat.outer_color_and_strength.rgb, vec3<f32>(0.0));
    let strength = mat.outer_color_and_strength.w;
    let core_color = max(mat.core_color_and_time.rgb, vec3<f32>(0.0));

    let r = sqrt(r2);

    // Directional high-energy plasma flame filaments flowing along +uv.x (not round smoke puffs)
    let p_flame = vec3<f32>(
        in.uv.x * 1.15 - life_t * 3.8,
        in.uv.y * 2.55,
        seed * 37.1 + life_t * 1.8,
    );
    let n1 = fbm_flame(p_flame);
    let n2 = fbm_flame(p_flame * 1.65 + vec3<f32>(-2.4, 3.1, life_t * 1.3));
    let turb = n1 * 0.65 + n2 * 0.35;

    // Cohesive flame core body near the nozzle tapering into sharp flickering plasma tongues
    let flame_body = pow(max(0.0, 1.0 - r2), 1.55);
    let licks = mix(
        0.72 + 0.46 * turb,
        smoothstep(0.24, 0.86, turb + (1.0 - r) * 0.42),
        smoothstep(0.12, 0.82, life_t),
    );

    // Tight incandescent throat core + saturated outer glow aura (preserves rich hue under ACES + Bloom)
    let core_mask = exp(-r2 * 5.2) * pow(1.0 - life_t, 2.35);
    let aura_mask = pow(max(0.0, 1.0 - r2), 2.35) * 0.48 * pow(1.0 - life_t, 1.35);

    // Deeply saturated cooling hue for any user-chosen RGB color (prevents ACES desaturation to white)
    let deep_halo = pow(outer_color, vec3<f32>(1.38));
    let mantle_col = mix(deep_halo, outer_color, pow(1.0 - life_t, 0.70));

    // Snappy ignition and rapid thermal burn-out (short fiery bursts instead of lingering smoke)
    let birth = smoothstep(0.0, 0.03, life_t);
    let death = pow(1.0 - life_t, 2.05);
    let throat_flare = 1.0 + 0.55 * exp(-pow(life_t / 0.14, 2.0));

    let flame_rgb = mantle_col * (flame_body * licks * 0.24 * throat_flare)
        + deep_halo * (aura_mask * 0.22)
        + core_color * (core_mask * 0.30);

    let hdr = flame_rgb * (birth * death * puff_amp * strength);
    if max(hdr.r, max(hdr.g, hdr.b)) < 1e-4 {
        discard;
    }
    return vec4<f32>(hdr, 1.0);
}
