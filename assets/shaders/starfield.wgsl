#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import space_explorer::spectral::{
    spectral_planck_lut_coords,
    spectral_planck_lut_resolve,
    spectral_catalog_star_hdr_from_lut,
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
    /// XYZ = ship's 3D heliocentric J2000 Ecliptic position in light-years (real-time 3D parallax & 1/d^2 flux)
    ship_pos_ly: vec4<f32>,
    /// XYZ = local planetary atmosphere zenith unit vector (`up`), W = local air scattering scale (0.0 in vacuum)
    atmo_up_and_air: vec4<f32>,
    /// XYZ = unit direction from host planet toward Sol (`sun_dir`), W = reserved
    atmo_sun_and_pad: vec4<f32>,
};

@group(2) @binding(0) var<uniform> uniforms: StarfieldUniform;
@group(2) @binding(1) var planck_lut: texture_2d<f32>;

fn sample_planck_lut_local(temp_k: f32) -> vec4<f32> {
    let cf = spectral_planck_lut_coords(temp_k);
    let idx = i32(cf.x);
    let s0 = textureLoad(planck_lut, vec2<i32>(idx, 0), 0);
    let s1 = textureLoad(planck_lut, vec2<i32>(idx + 1, 0), 0);
    return spectral_planck_lut_resolve(s0, s1, temp_k, cf.y);
}

struct StarVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>, // x: quad_sign_x [-1,1], y: quad_sign_y [-1,1], z: absolute magnitude M_V
    @location(1) normal: vec3<f32>,   // 3D J2000 Ecliptic position in light-years (relative to Sol)
    @location(2) uv: vec2<f32>,       // billboard quad uv [-1, 1]
    @location(5) color: vec4<f32>,    // rgb: rest blackbody color, a: rest temperature in Kelvin
};

struct StarVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

// Maps real-time apparent visual magnitude V = M_V + 5*log10(d_pc / 10) to HDR (brightness, ang_rad).
// Matches `src/stars.rs::apparent_mag_to_brightness_and_ang_rad` bit-for-bit across Earth's sky
// and smoothly scales up if the ship flies close (< 1 ly) to a star or dims far-behind faint stars.
fn apparent_mag_to_brightness_and_ang_rad(v_mag: f32) -> vec2<f32> {
    if (v_mag <= 6.8) {
        // Exact Pogson flux^0.38: (10^(-0.4*(V-4.0)))^0.38 = 2^(-0.5049331*(V-4.0))
        let p = exp2(clamp(-0.5049331 * (v_mag - 4.0), -20.0, 20.0));
        let brightness = clamp(3.1 * p, 1.15, 28.0);
        let mag_t = clamp((6.8 - v_mag) / 8.24, 0.0, 1.0);
        var ang_rad = 0.00034 + 0.00114 * pow(mag_t, 1.55);
        // Gentle optical beacon growth when passing very close to a bright star (V < -1.44)
        if (v_mag < -1.44) {
            let extra = clamp((-1.44 - v_mag) / 10.0, 0.0, 1.0);
            ang_rad += 0.00080 * extra * extra;
        }
        return vec2<f32>(brightness, ang_rad);
    } else {
        // Faint Milky Way & telescopic stars (V > 6.8): 10^(-0.4*(V-6.8)) = 2^(-1.3287712*(V-6.8))
        let fade = exp2(clamp(-1.3287712 * (v_mag - 6.8), -30.0, 0.0));
        let brightness = clamp(1.15 * fade, 0.0, 1.15);
        let ang_rad = clamp(0.00027 + 0.00007 * fade, 0.00026, 0.00034);
        return vec2<f32>(brightness, ang_rad);
    }
}

@vertex
fn vertex(in: StarVertexInput) -> StarVertexOutput {
    var out: StarVertexOutput;
    out.uv = in.uv;

    // 1. True 3D Interstellar Parallax & exact 1/d^2 Pogson apparent magnitude from ship's 3D position.
    let delta_ly = in.normal - uniforms.ship_pos_ly.xyz;
    let dist_ly = max(length(delta_ly), 1e-4);
    let n0 = delta_ly / dist_ly;
    // V = M_V + 5 * log10(dist_ly / 32.61563777) = M_V + 1.50514998 * log2(dist_ly) - 7.5671019
    let v_mag = in.position.z + 1.50514998 * log2(max(dist_ly, 0.0005)) - 7.5671019;
    let mag_props = apparent_mag_to_brightness_and_ang_rad(v_mag);
    let raw_brightness = mag_props.x;
    let ang_rad = mag_props.y;

    // Smoothly feather very faint stars instead of a hard pop at 0.004 (prevents threshold flicker)
    if (raw_brightness < 0.002) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let brightness = raw_brightness * smoothstep(0.002, 0.015, raw_brightness);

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

    // Gently tighten quad radius at extreme Lorentz factors (gamma > 10) ONLY when aberration is ON,
    // so aberration-compressed star clusters stay crisp pinpoint diamonds without dimming un-aberrated stars.
    let gamma_safe = max(uniforms.gamma, 1.0);
    let size_comp = select(
        1.0,
        clamp(1.0 / (1.0 + 0.085 * log(gamma_safe)), 0.58, 1.0),
        uniforms.aberration_enabled != 0u,
    );

    // Nyquist-safe screen-space anti-aliasing: enforce a minimum 1.40-pixel Gaussian radius
    // (`2.8 px` quad diameter) and conserve integrated flux via `aa_flux` so sub-pixel stars
    // NEVER pop, disappear, or strobe — neither at the aberration apex nor far off-axis.
    // Distant stars are optical point sources whose diffraction PSF stays constant in screen pixels
    // across 1x..500x optical telescope zoom while angular separation between stars magnifies.
    let optical_zoom = max(abs(view.clip_from_view[1][1]) * 0.41421356, 1.0);
    let px_per_rad = max(0.5 * view.viewport.w * abs(view.clip_from_view[1][1]), 200.0);
    let natural_px = (ang_rad / optical_zoom) * size_comp * px_per_rad;
    let clamped_px = max(natural_px, 1.40);
    let aa_ratio = clamp(natural_px / clamped_px, 0.05, 1.0);
    let aa_flux = pow(aa_ratio, 1.55);

    // True 16-band CIE 1931 wavelength-based relativistic Doppler shift & optical beaming
    var shifted_col = in.color.rgb;
    var beaming = 1.0;
    let rest_temp = in.color.a;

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
        // Unified 4 KB CIE 1931 Planckian LUT + exact temperature-aware Liouville beaming (matches unified_sky_common.wgsl 1:1)
        let s_rest = sample_planck_lut_local(rest_temp);
        let s_eff = sample_planck_lut_local(max(raw_doppler, 0.0) * rest_temp);
        let spec = spectral_catalog_star_hdr_from_lut(in.color.rgb, rest_temp, raw_doppler, s_rest, s_eff);
        shifted_col = spec.rgb;
        beaming = spec.a;
    }

    var visor_tint = 1.0;
    if (uniforms.visor_mode == 1u) {
        visor_tint = 0.85;
    } else if (uniforms.visor_mode == 2u) {
        visor_tint = 0.50;
    }

    var star_exposure = clamp(uniforms.sky_exposure.x, 0.0, 1.0);
    // Physical per-direction twilight/daytime atmospheric contrast masking (0.00 ms in vacuum):
    // masks stars inside bright sunlit/orange twilight glow while revealing bright stars first in the
    // dark overhead & anti-solar sky during sunset/twilight.
    let air_scale = uniforms.atmo_up_and_air.w;
    if (air_scale > 1e-5) {
        let up = uniforms.atmo_up_and_air.xyz;
        let sun_dir = uniforms.atmo_sun_and_pad.xyz;
        let mu_sun = dot(up, sun_dir);
        let mu_view = dot(up, n0);
        let cos_sun = dot(n0, sun_dir);
        let day_base = smoothstep(-0.04, 0.14, mu_sun);
        let twilight = smoothstep(-0.26, 0.04, mu_sun);
        let sun_prox = pow(clamp(0.5 + 0.5 * cos_sun, 0.0, 1.0), 2.5);
        let horizon_glow = exp(-max(mu_view, 0.0) * 3.8);
        let day_lum = day_base * (0.75 + 0.45 * horizon_glow + 0.85 * sun_prox);
        let twi_lum = twilight * (1.0 - day_base) * (
            0.03
            + 0.88 * sun_prox * (0.35 + 0.65 * horizon_glow)
            + 0.20 * horizon_glow * (0.25 + 0.75 * sun_prox)
        );
        let sky_lum = air_scale * (day_lum + twi_lum);
        if (sky_lum > 1e-5) {
            let k = 16.0 / (1.0 + 0.06 * clamp(brightness, 0.0, 24.0));
            star_exposure *= exp(-sky_lum * k);
        }
    }
    // Early-out cull invisible heavily-redshifted backward stars in @vertex (0 fragment cost during gamma > 50 warp)
    if (beaming * brightness * aa_flux * star_exposure < 1e-4) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    // Smooth asymptotic HDR peak shoulder (24.0 ceiling vs hard 120.0 Dirac spike) + purely
    // circular optical Airy micro-halo for bright/beamed stars so Bevy's Bloom mip pyramid
    // never aliases single pinpoint stars into square halos while normal stars stay razor-sharp.
    let raw_rgb = shifted_col * (beaming * brightness * aa_flux * visor_tint * star_exposure);
    let peak_c = max(max(raw_rgb.r, raw_rgb.g), raw_rgb.b);
    let rgb = select(raw_rgb, raw_rgb * (24.0 / (24.0 + peak_c)), peak_c > 1e-5);
    let halo_u = smoothstep(1.6, 12.0, peak_c);
    let halo_mult = 1.0 + 1.5 * halo_u;

    // Quad vertex offset: in.position.xy = corner signs [-1, 1] scaled by effective world half-size
    let star_center = obs_dir * uniforms.sphere_radius;
    let world_half_size = ((clamped_px * halo_mult) / px_per_rad) * uniforms.sphere_radius;
    let local_pos = star_center
        + right_vec * (in.position.x * world_half_size)
        + up_vec * (in.position.y * world_half_size);

    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(local_pos, 1.0));
    out.clip_position = position_world_to_clip(world_pos.xyz);
    // Pin starfield depth to the absolute infinite far plane (Z = 0.0 in Reversed-Z depth buffer)
    // so all physical 1:1 celestial bodies (even at 100 AU) strictly occlude background stars.
    out.clip_position.z = 0.0;
    out.uv = in.uv * halo_mult;
    out.color = vec4<f32>(rgb, halo_u);

    return out;
}

@fragment
fn fragment(in: StarVertexOutput) -> @location(0) vec4<f32> {
    // Nyquist-smooth circular optical Airy/Gaussian point-spread function (zero sub-pixel flicker)
    // with a smooth circular micro-halo for beamed/bright stars (`halo_u > 0`).
    let halo_u = in.color.a;
    let max_r = 1.0 + 1.5 * halo_u;
    let max_dist_sq = max_r * max_r;
    let dist_sq = dot(in.uv, in.uv);
    if (dist_sq > max_dist_sq) {
        discard;
    }
    let core = select(
        0.0,
        exp(-2.55 * dist_sq) * smoothstep(1.0, 0.18, dist_sq),
        dist_sq < 1.0,
    );
    let halo = halo_u * 0.18 * exp(-0.82 * dist_sq) * smoothstep(max_dist_sq, 0.35, dist_sq);
    return vec4<f32>(in.color.rgb * (core + halo), 1.0);
}
