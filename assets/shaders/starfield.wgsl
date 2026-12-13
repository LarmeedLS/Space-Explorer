#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import space_explorer::spectral::{
    spectral_star_rgb,
    star_relativistic_beaming,
}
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
    /// X = physical eye/camera star exposure visibility in `[0, 1]` (fades smoothly in bright sunlit atmospheres), Y = gravitational sky blueshift (>= 1.0)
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
    if (uniforms.aberration_enabled != 0u && length(uniforms.rapidity) > 5e-5) {
        obs_dir = aberrate_dir_from_rapidity(n0, uniforms.rapidity);
    }

    // Billboarding orientation perpendicular to observed ray direction
    var up_hint = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(obs_dir.y) > 0.95) {
        up_hint = vec3<f32>(1.0, 0.0, 0.0);
    }
    let right_vec = normalize(cross(obs_dir, up_hint));
    let up_vec = cross(right_vec, obs_dir);

    // Gently tighten quad radius at extreme Lorentz factors (gamma > 10) so compressed star
    // clusters stay dazzling pinpoint diamond fields instead of merging into a solid blob!
    let gamma_safe = max(uniforms.gamma, 1.0);
    let size_comp = clamp(1.0 / (1.0 + 0.085 * log(gamma_safe)), 0.58, 1.0);

    // Nyquist-safe screen-space anti-aliasing: enforce a minimum 1.40-pixel Gaussian radius
    // (`2.8 px` quad diameter) and conserve integrated flux via `aa_flux` so sub-pixel stars
    // NEVER pop, disappear, or strobe — neither at the aberration apex nor far off-axis!
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let base_half_size = abs(in.position.x);
    let ang_rad = base_half_size / max(uniforms.sphere_radius, 1.0);
    let natural_px = ang_rad * size_comp * px_per_rad;
    let clamped_px = max(natural_px, 1.40);
    let aa_expand = clamped_px / max(natural_px, 1e-4);
    let aa_ratio = clamp(natural_px / clamped_px, 0.05, 1.0);
    let aa_flux = pow(aa_ratio, 1.55);

    // Quad vertex offset: in.position.x = offset_x, in.position.y = offset_y, in.position.z = brightness
    let star_center = obs_dir * uniforms.sphere_radius;
    let final_scale = size_comp * aa_expand;
    let local_pos = star_center
        + right_vec * (in.position.x * final_scale)
        + up_vec * (in.position.y * final_scale);

    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(local_pos, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    // Pin starfield depth to the absolute infinite far plane (Z = 0.0 in Reversed-Z depth buffer)
    // so all physical 1:1 celestial bodies (even at 100 AU) strictly occlude background stars.
    out.clip_position.z = 0.0;

    // True 16-band CIE 1931 wavelength-based relativistic Doppler shift & optical beaming
    var shifted_col = in.color.rgb;
    var beaming = 1.0;
    let rest_temp = in.color.a;
    let brightness = in.position.z;

    let grav_blueshift = max(uniforms.sky_exposure.y, 1.0);
    if (uniforms.doppler_enabled != 0u && (uniforms.beta > 1e-5 || grav_blueshift > 1.00005)) {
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
        let doppler = min(raw_doppler, 24.0);
        let shifted_temp = doppler * rest_temp;
        // C1-smooth saturation ramp from rest-frame 1.0 (matches CPU-baked in.color.rgb!)
        // to vivid 1.85 at strong relativistic shift — ZERO color pop at 450 km/s (0.15% c)!
        let sat_t = smoothstep(0.0, 0.35, abs(log(max(doppler, 0.001))));
        let sat_boost = mix(1.0, 1.85, sat_t);
        shifted_col = spectral_star_rgb(shifted_temp, sat_boost);

        // Continuous relativistic optical luminosity progression (shared with gr_compact.wgsl)
        beaming = star_relativistic_beaming(raw_doppler);
    }

    var visor_tint = 1.0;
    if (uniforms.visor_mode == 1u) {
        visor_tint = 0.85;
    } else if (uniforms.visor_mode == 2u) {
        visor_tint = 0.50;
    }

    let star_exposure = clamp(uniforms.sky_exposure.x, 0.0, 1.0);
    let rgb = min(shifted_col * (beaming * brightness * aa_flux * visor_tint * star_exposure), vec3<f32>(120.0));
    out.color = vec4<f32>(rgb, 1.0);

    return out;
}

@fragment
fn fragment(in: StarVertexOutput) -> @location(0) vec4<f32> {
    // Nyquist-smooth circular optical Airy/Gaussian point-spread function (zero sub-pixel flicker!)
    let dist_sq = dot(in.uv, in.uv);
    if (dist_sq > 1.0) {
        discard;
    }
    let falloff = exp(-2.55 * dist_sq) * smoothstep(1.0, 0.18, dist_sq);
    return vec4<f32>(in.color.rgb * falloff, 1.0);
}
