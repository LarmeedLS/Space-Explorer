#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}

struct CmbUniform {
    flight_dir: vec3<f32>,
    beta: f32,
    gamma: f32,
    d_apex: f32,
    visor_scale: f32,
    aberration_enabled: u32,
};

@group(2) @binding(0) var<uniform> uniforms: CmbUniform;

struct CmbVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct CmbVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_dir: vec3<f32>,
};

fn to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    } else {
        return pow((c + 0.055) / 1.055, 2.4);
    }
}

// Physical Planckian blackbody locus with astrophotographic electric sapphire-blue transition above 6,500 K.
// Tuned for Bevy's ACES Fitted tonemapper so hot CMB (> 8,000 K) stays vividly glowing blue across
// all Canopy Visor modes instead of clipping all three RGB channels into flat white.
fn blackbody_temperature_to_linear_rgb(temp_kelvin: f32) -> vec3<f32> {
    if (temp_kelvin <= 300.0) {
        return vec3<f32>(0.0);
    }

    let t = clamp(temp_kelvin / 100.0, 3.0, 1000.0);

    var r_srgb = 1.0;
    if (t > 66.0) {
        r_srgb = clamp(329.698727446 * pow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0);
    }

    var g_srgb = 0.0;
    if (t <= 66.0) {
        g_srgb = clamp((99.4708025861 * log(t) - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
        g_srgb = clamp((288.1221695283 * pow(t - 60.0, -0.0755148492)) / 255.0, 0.0, 1.0);
    }

    var b_srgb = 1.0;
    if (t <= 19.0) {
        b_srgb = 0.0;
    } else if (t < 66.0) {
        b_srgb = clamp((138.5177312231 * log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0);
    }

    var infrared_fade = 1.0;
    if (temp_kelvin < 1800.0) {
        let x = clamp(temp_kelvin / 1800.0, 0.0, 1.0);
        infrared_fade = x * x * (3.0 - 2.0 * x);
    }

    var rgb = vec3<f32>(
        to_linear(r_srgb) * infrared_fade,
        to_linear(g_srgb) * infrared_fade,
        to_linear(b_srgb) * infrared_fade,
    );

    // Above 6,500 K (hotter than solar white), transition cleanly into bright electric sapphire blue
    // as the Planck peak moves into ultraviolet/X-rays, keeping strong green-cyan luminance so blue
    // stays intensely luminous & opaque-looking under ACES + Bloom without washing out to flat white.
    if (temp_kelvin > 6500.0) {
        let log_t = clamp((log(temp_kelvin) - log(6500.0)) / (log(16000.0) - log(6500.0)), 0.0, 1.0);
        let blue_t = log_t * log_t * (3.0 - 2.0 * log_t);
        let sapphire = vec3<f32>(0.0, 0.16, 1.0);
        rgb = mix(rgb, sapphire, blue_t);
    }

    return rgb;
}

// Solar-calibrated HDR radiance curve for blackbody temperature (matches src/stars.rs::cmb_blackbody_hdr_radiance):
// - Below 500 K: invisible (0.0)
// - 500 K..1,600 K: glowing deep crimson / ruby ember emerging from infrared
// - ~1,800 K+: crosses Bloom threshold (1.8), producing genuine warm incandescent glow
// - 5,778 K (Sol photosphere temperature): 22.0 linear HDR (blazing solar white-gold glow + bloom)
// - > 6,500 K (UV-shifted electric blue): stays blazing bright (~18.0 HDR — 10x Bloom threshold)
//   with vivid electric sapphire-blue hue across all Canopy Visor modes.
fn cmb_blackbody_hdr_radiance(temp_kelvin: f32) -> f32 {
    if (temp_kelvin <= 500.0) {
        return 0.0;
    }

    let onset_t = clamp((temp_kelvin - 500.0) / 400.0, 0.0, 1.0);
    let onset = onset_t * onset_t * (3.0 - 2.0 * onset_t);

    let u = (temp_kelvin - 500.0) / 5278.0;
    var raw: f32 = 0.0;
    if (u <= 1.0) {
        raw = 0.45 + 21.55 * u * u;
    } else {
        let log_t = clamp((log(temp_kelvin) - log(5778.0)) / (log(16000.0) - log(5778.0)), 0.0, 1.0);
        let smooth_t = log_t * log_t * (3.0 - 2.0 * log_t);
        raw = mix(22.0, 18.0, smooth_t);
    }

    return onset * raw;
}

@vertex
fn vertex(in: CmbVertexInput) -> CmbVertexOutput {
    var out: CmbVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    // Pin CMB to absolute infinite far plane (Z = 0.0 in Reversed-Z depth buffer)
    // so planets, moons, stars, and the spacecraft naturally occlude the cosmic background.
    out.clip_position.z = 0.0;
    out.local_dir = normalize(in.position);
    return out;
}

@fragment
fn fragment(in: CmbVertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.local_dir);
    let flight_dir = normalize(uniforms.flight_dir);
    let cos_theta = clamp(dot(dir, flight_dir), -1.0, 1.0);

    // Angular footprint of one screen pixel in radians (uniform control flow, for sub-pixel anti-aliasing)
    let px_rad = max(0.5 * (length(dpdx(dir)) + length(dpdy(dir))), 1e-5);

    var hdr_rgb = vec3<f32>(0.0);

    if (uniforms.aberration_enabled != 0u) {
        // 100% EXACT Einstein relativistic Doppler formula under light aberration:
        //   D(theta') = 1 / [gamma * (1 - beta * cos(theta'))]
        //             = 1 / [1 / (gamma * (1 + beta)) + 2 * gamma * beta * sin^2(theta'/2)]
        // Using sin^2(theta'/2) = 0.25 * |dir - flight_dir|^2 gives full f32 precision even at gamma > 10^7.
        let diff = dir - flight_dir;
        let sin_half_sq = 0.25 * dot(diff, diff);
        let inv_d = (1.0 / max(uniforms.d_apex, 1.0)) + 2.0 * uniforms.gamma * uniforms.beta * sin_half_sq;
        let d_local = 1.0 / max(inv_d, 1e-30);
        let temp_k = d_local * 2.7255;

        if (temp_k > 500.0) {
            let bb_rgb = blackbody_temperature_to_linear_rgb(temp_k);
            let radiance = cmb_blackbody_hdr_radiance(temp_k) * uniforms.visor_scale;
            hdr_rgb = bb_rgb * radiance;
        }

        // Sub-pixel Airy diffraction anti-aliasing ONLY when the true physical visible CMB spot
        // shrinks smaller than ~1.5 screen pixels (at gamma > ~1,500): keeps the pinpoint stably
        // visible dead ahead without blinking between pixels, and strictly zero outside ~4.5 pixels.
        let dist_chord = length(diff);
        let psf_sigma = 1.35 * px_rad;
        if (dist_chord < 4.5 * px_rad) {
            let theta_half_phys = 1.0 / max(uniforms.gamma, 1.0);
            if (theta_half_phys < 1.5 * px_rad) {
                let subpixel_blend = clamp(1.0 - theta_half_phys / (1.5 * px_rad), 0.0, 1.0);
                let u_psf = dist_chord / psf_sigma;
                let psf = exp(-0.5 * u_psf * u_psf);
                let apex_temp = uniforms.d_apex * 2.7255;
                let apex_rgb = blackbody_temperature_to_linear_rgb(apex_temp);
                let apex_rad = cmb_blackbody_hdr_radiance(apex_temp) * uniforms.visor_scale;
                hdr_rgb = max(hdr_rgb, apex_rgb * (apex_rad * psf * subpixel_blend));
            }
        }
    } else {
        // Un-aberrated sky distribution: D(theta_0) = gamma * (1 + beta * cos(theta_0))
        // Peak straight ahead (2*gamma), transverse time-dilation blueshift at 90 deg (gamma), dark aft.
        let d_min = 1.0 / max(uniforms.d_apex, 1.0);
        let d_local = max(uniforms.gamma * (1.0 + uniforms.beta * cos_theta), d_min);
        let temp_k = d_local * 2.7255;

        if (temp_k > 500.0) {
            let bb_rgb = blackbody_temperature_to_linear_rgb(temp_k);
            let radiance = cmb_blackbody_hdr_radiance(temp_k) * uniforms.visor_scale;
            hdr_rgb = bb_rgb * radiance;
        }
    }

    if (max(hdr_rgb.r, max(hdr_rgb.g, hdr_rgb.b)) <= 1e-5) {
        discard;
    }

    return vec4<f32>(hdr_rgb, 1.0);
}
