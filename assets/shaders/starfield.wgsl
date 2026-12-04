#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}
#import space_explorer::spectral::spectral_star_rgb
#import space_explorer::relativity_ray::{
    aberrate_dir_from_rapidity,
    doppler_from_rest_dir,
}

struct StarfieldUniform {
    rapidity: vec3<f32>,
    beta: f32,
    beta_vec: vec3<f32>,
    gamma: f32,
    sphere_radius: f32,
    aberration_enabled: u32,
    doppler_enabled: u32,
    visor_mode: u32,
    /// X = physical eye/camera star exposure visibility in `[0, 1]` (fades smoothly to 0 in bright sunlit atmospheres), YZW = reserved
    sky_exposure: vec4<f32>,
};

@group(2) @binding(0) var<uniform> uniforms: StarfieldUniform;

struct StarVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>, // x: offset_x, y: offset_y, z: brightness
    @location(1) normal: vec3<f32>,   // rest unit direction n_0
    @location(2) uv: vec2<f32>,       // billboard quad uv [-1, 1]
    @location(5) color: vec4<f32>,    // rgb: rest blackbody color, a: rest temperature in Kelvin
};

struct StarVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vertex(in: StarVertexInput) -> StarVertexOutput {
    var out: StarVertexOutput;
    out.uv = in.uv;

    let n0 = normalize(in.normal);
    var obs_dir = n0;
    if (uniforms.aberration_enabled != 0u && length(uniforms.rapidity) > 1e-6) {
        obs_dir = aberrate_dir_from_rapidity(n0, uniforms.rapidity);
    }

    // Billboarding orientation perpendicular to observed ray direction
    var up_hint = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(obs_dir.y) > 0.95) {
        up_hint = vec3<f32>(1.0, 0.0, 0.0);
    }
    let right_vec = normalize(cross(obs_dir, up_hint));
    let up_vec = cross(right_vec, obs_dir);

    // Quad vertex offset: in.position.x = offset_x, in.position.y = offset_y, in.position.z = brightness
    let star_center = obs_dir * uniforms.sphere_radius;
    let local_pos = star_center + right_vec * in.position.x + up_vec * in.position.y;

    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(local_pos, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    // Pin starfield depth to the absolute infinite far plane (Z = 0.0 in Reversed-Z depth buffer)
    // so all physical 1:1 celestial bodies (even at 100 AU) strictly occlude background stars.
    out.clip_position.z = 0.0;

    // True 16-band CIE 1931 wavelength-based relativistic Doppler shift & beaming
    var shifted_col = in.color.rgb;
    var beaming = 1.0;
    let rest_temp = in.color.a;
    let brightness = in.position.z;

    let grav_blueshift = max(uniforms.sky_exposure.y, 1.0);
    if (uniforms.doppler_enabled != 0u && (uniforms.beta > 1e-5 || grav_blueshift > 1.001)) {
        var raw_doppler = grav_blueshift;
        if (uniforms.beta > 1e-5) {
            let rap_len = length(uniforms.rapidity);
            var beta_hat = vec3<f32>(0.0, 0.0, -1.0);
            if (rap_len > 1e-6) {
                beta_hat = uniforms.rapidity / rap_len;
            } else {
                let bv_len = length(uniforms.beta_vec);
                if (bv_len > 1e-6) {
                    beta_hat = uniforms.beta_vec / bv_len;
                }
            }
            raw_doppler *= max(doppler_from_rest_dir(n0, beta_hat, uniforms.beta, uniforms.gamma), 0.001);
        }
        let doppler = min(raw_doppler, 20.0);
        let shifted_temp = doppler * rest_temp;
        shifted_col = spectral_star_rgb(shifted_temp, 2.0);
        // Exact relativistic point-source visible flux:
        // - Moderate blueshift (D = 1..10): Planck radiance climbs steeply -> stars brighten & turn blue.
        // - Extreme blueshift (D > 15, Rayleigh-Jeans UV/X-ray): B_vis ~ D while apparent star solid
        //   angle shrinks as 1/D^2 -> total visible flux fades as 1/D! Prevents 12,000 additive stars
        //   from piling onto one center pixel and drowning out the CMB & Synchrotron Radio at high gamma.
        let rj_xray_fade = 1.0 / (1.0 + pow(max(raw_doppler - 12.0, 0.0) / 35.0, 1.4));
        beaming = clamp(doppler * doppler * doppler, 0.0, 10.0) * rj_xray_fade;
    }

    var visor_tint = 1.0;
    if (uniforms.visor_mode == 1u) {
        visor_tint = 0.85;
    } else if (uniforms.visor_mode == 2u) {
        visor_tint = 0.50;
    }

    let star_exposure = clamp(uniforms.sky_exposure.x, 0.0, 1.0);
    let rgb = min(shifted_col * (beaming * brightness * visor_tint * star_exposure), vec3<f32>(60.0));
    out.color = vec4<f32>(rgb, 1.0);

    return out;
}

@fragment
fn fragment(in: StarVertexOutput) -> @location(0) vec4<f32> {
    // Smooth circular point-spread function (optical starlight point source)
    let dist_sq = dot(in.uv, in.uv);
    if (dist_sq > 1.0) {
        discard;
    }
    let falloff = exp(-1.5 * dist_sq) * (1.0 - dist_sq);
    return vec4<f32>(in.color.rgb * falloff, 1.0);
}
