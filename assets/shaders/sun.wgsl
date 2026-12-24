#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    intersect_ray_planet_exact,
    quat_rotate,
    sphere_uv_and_grads,
    project_obs_depth,
    apply_wigner_quat,
    body_rest_t_to_univ_depth,
}
#import space_explorer::spectral::spectral_solar_blackbody_chroma
#import space_explorer::atmosphere_common::eval_ray_atmosphere_transmittance

struct SolarUniform {
    // rgb: rest-frame solar HDR color (5,778 K white-gold or H-Alpha / visor-scaled)
    // a:   visor_mode (0.0 = Clear, 1.0 = Polarized, 2.0 = SolarFilter)
    hdr_color: vec4<f32>,
    // x: physical radius R_sol (m), y: observed Penrose apparent half-angle (rad),
    // z: rest temperature (5778 K), w: far-field anti-aliased PSF angular radius (rad)
    sol_radii_and_psf: vec4<f32>,
    // xyz: camera offset from true Sol center (`ro`), w: exact f64 `|ro| - R_sol` (m)
    cam_rel_center_and_h: vec4<f32>,
    // xyz: exact f64 unit vector from camera toward Sol (`-ro / |ro|`), w: exact f64 `|ro|` (m)
    center_unit_and_dist: vec4<f32>,
    // Sol inverse axial rotation quaternion (world -> local)
    inv_rot_quat: vec4<f32>,
    // xyz: relative rapidity for per-pixel ray un-aberration (0 when F4 OFF),
    // w:   1.0 if camera inside Sol proxy sphere (shade back faces), 0.0 if outside
    aber_rapidity_and_inside: vec4<f32>,
    // xyz: unit flight direction, w: beta (0.0 when F5 Doppler OFF)
    flight_dir_and_beta: vec4<f32>,
    // xyz: observed Penrose center unit direction (for far star PSF), w: gamma (>= 1.0)
    obs_center_and_gamma: vec4<f32>,
    // Foreground atmospheric planet: xyz = cam offset from planet center (m), w = exact f64 h_planet (m)
    atmo_cam_rel_and_h: vec4<f32>,
    // Foreground atmospheric planet: xyz = exact f64 unit dir from cam toward planet, w = exact f64 dist (m)
    atmo_unit_and_dist: vec4<f32>,
    // Foreground atmospheric planet: x = R_planet (m), y = R_atmo (m), z = 1.0 if active else 0.0,
    // w = far-field CIE optical diffraction glare strength (0 in SolarFilter / deep interstellar space)
    atmo_radii_and_active: vec4<f32>,
    // Exact Thomas-Wigner spatial rotation quaternion (observer un-aberrated -> star rest-frame axes)
    wigner_quat: vec4<f32>,
    // Effective star boost for universal retarded depth: xyz = beta_body, w = gamma_body
    body_beta_and_gamma: vec4<f32>,
    // Per-star GR frequency shift: x = g_emit * g_obs (<= 0 defaults to 1.0)
    rel_gr_params: vec4<f32>,
    // Foreground Black Hole shadow eclipse cone: xyz = unit obs dir toward BH (0 if none), w = cos(alpha_shadow)
    bh_shadow_dir_and_cos: vec4<f32>,
};

struct SunFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0) var<uniform> uniforms: SolarUniform;
@group(2) @binding(1) var photosphere_texture: texture_2d<f32>;
@group(2) @binding(2) var photosphere_sampler: sampler;
@group(2) @binding(3) var atmo_transmittance_tex: texture_2d<f32>;
@group(2) @binding(4) var atmo_transmittance_sampler: sampler;

// Smooth per-pixel CIE 1931 Planck blackbody Doppler & relativistic beaming for stars (Sol & Star S2)
fn eval_sol_spectral_hdr(base_hdr: vec3<f32>, visor_mode: f32, rest_temp_k: f32, d_pixel: f32) -> vec3<f32> {
    let t_eff = d_pixel * rest_temp_k;
    if t_eff < 300.0 {
        return vec3<f32>(0.0);
    }
    let base_peak = max(base_hdr.r, max(base_hdr.g, max(base_hdr.b, 1e-5)));
    let rest_tint = base_hdr / base_peak;
    let chroma = spectral_solar_blackbody_chroma(rest_tint, t_eff, d_pixel, visor_mode);
    // Relativistic beaming (smoothly clamped so ACES + Bloom stay vivid without NaN/whitewash)
    var beaming = 1.0;
    if d_pixel < 1.0 {
        let b3 = d_pixel * d_pixel * d_pixel;
        let ir_fade = smoothstep(300.0, 1600.0, t_eff);
        beaming = clamp(b3 * ir_fade, 0.0, 1.0);
    } else {
        let cap = select(4.5, 2.2, visor_mode > 1.5);
        beaming = clamp(pow(d_pixel, 1.35), 1.0, cap);
    }
    // Preserve vivid electric sapphire-blue saturation under ACES Fitted tonemapping + Bloom ONLY
    // as a C1-smooth function of relativistic blueshift (`d_pixel > 1.0`) — anchored cleanly to
    // exact `rest_tint` at `d_pixel == 1.0` so hot B0V stars like Star S2 (28,500 K) NEVER snap blue
    // at 30 km/s or show a white `|D-1| < 1e-4` stripe across their photosphere!
    var final_chroma = chroma;
    var final_peak = base_peak * beaming;
    if d_pixel > 1.0 && t_eff > 6500.0 && visor_mode < 1.5 {
        let shift_t = clamp(log(d_pixel) / log(3.5), 0.0, 1.0);
        let log_t = clamp((log(t_eff) - log(6500.0)) / (log(22000.0) - log(6500.0)), 0.0, 1.0);
        let blue_t = shift_t * shift_t * (3.0 - 2.0 * shift_t) * log_t * log_t * (3.0 - 2.0 * log_t);
        final_chroma = mix(final_chroma, vec3<f32>(0.18, 0.48, 1.0), blue_t);
        let blue_cap = select(max(base_peak * 2.4, 38.0), max(base_peak * 1.4, 12.0), visor_mode > 0.5);
        final_peak = mix(final_peak, min(final_peak, blue_cap), blue_t);
    }
    return final_chroma * final_peak;
}

@fragment
fn fragment(
    in: VertexOutput,
) -> SunFragOut {
    // Phase 3 / Step 3.1: Suppress flat-space rendering atomically when `unified_sky_curved.wgsl`
    // renders this star along the exact curved Kerr/Schwarzschild geodesics (uniform scalar -> 0 cost!).
    if uniforms.rel_gr_params.w > 0.5 {
        discard;
    }
    // 1. Per-pixel camera ray un-aberration + Thomas-Wigner rotation into star's proper rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, uniforms.aber_rapidity_and_inside.xyz);
    let body_world_dir = apply_wigner_quat(rest_dir, uniforms.wigner_quat);
    // Exact foreground Black Hole photon-sphere shadow eclipse (prevents background stars like Star S2
    // from shining through Sagittarius A*'s depth-less curved-sky Event Horizon!)
    let bh_shadow_hit = dot(uniforms.bh_shadow_dir_and_cos.xyz, uniforms.bh_shadow_dir_and_cos.xyz) > 0.5
        && dot(obs_dir, uniforms.bh_shadow_dir_and_cos.xyz) > uniforms.bh_shadow_dir_and_cos.w;

    let r_sol = uniforms.sol_radii_and_psf.x;
    let apparent_rad = uniforms.sol_radii_and_psf.y;
    let rest_temp_k = uniforms.sol_radii_and_psf.z;
    let psf_rad = uniforms.sol_radii_and_psf.w;

    let ro = uniforms.cam_rel_center_and_h.xyz;
    let h_sol = uniforms.cam_rel_center_and_h.w;
    let c_unit = uniforms.center_unit_and_dist.xyz;
    let dist_m = uniforms.center_unit_and_dist.w;

    // 2. Exact analytical ray-sphere intersection on 696,340 km Sol / Star S2
    let hit = intersect_ray_planet_exact(ro, body_world_dir, r_sol, h_sol, c_unit, dist_m);
    let obs_center = normalize(uniforms.obs_center_and_gamma.xyz);
    let obs_cos = dot(obs_dir, obs_center);
    let obs_perp = length(obs_dir - obs_center * obs_cos);
    // At extreme gamma > 11,000 (`zeta > 10.0`), `f32` `vec3` un-aberration near the antapex reaches
    // machine epsilon (`6e-8 rad`) and would quantize distant receding Sol into concentric rings.
    // By Penrose (1959), the apparent disk of a sphere is an EXACT circle centered on `obs_center`
    // with f64-computed half-angle `apparent_rad` — keeping Sol razor-smooth even at gamma = 10^9!
    let ultra_gamma_penrose = dot(uniforms.aber_rapidity_and_inside.xyz, uniforms.aber_rapidity_and_inside.xyz) > 100.0
        && h_sol > 0.0
        && apparent_rad > 1e-5;
    let obs_angle = atan2(obs_perp, obs_cos);
    let hit_disk = select(
        (hit.t_range.y > 0.0) && (hit.t_range.x >= 0.0),
        obs_angle <= apparent_rad,
        ultra_gamma_penrose,
    );

    // Smooth transition from resolved close-up disk (>= 0.0028 rad, ~1.7 AU) to crisp diffraction-limited
    // pinpoint star PSF (<= 0.0009 rad, ~5 AU and beyond) so Sol shrinks naturally as you leave the inner system!
    let far_t = 1.0 - smoothstep(0.0009, 0.0028, apparent_rad);
    let psf_u = obs_perp / max(psf_rad, 1e-4);
    let core_psf = select(0.0, exp(-2.85 * psf_u * psf_u) * smoothstep(1.45, 0.15, psf_u), obs_cos > 0.0 && psf_u < 1.45);
    // Physical CIE inverse-square corneal/lens diffraction glow around blazing stars (Sol & Star S2):
    // stays crisp and tight around the pinpoint core from afar, and hugs the resolved photosphere limb
    // closely at near range (where the real 3D volumetric `SolarCorona` + HDR Bloom take over so the star
    // looks incandescent and razor-sharp rather than a diffuse cloud!), turning off under [K] Solar Filter!
    let glare_amp = uniforms.atmo_radii_and_active.w;
    var optical_glare = 0.0;
    if glare_amp > 0.001 && obs_cos > 0.0 {
        let glare_bound = clamp(max(0.022, apparent_rad * 1.65), 0.022, 0.14);
        if obs_perp < glare_bound {
            let limb_perp = max(obs_perp - apparent_rad * 0.96, 0.0);
            let limb_span = max(glare_bound - apparent_rad * 0.96, 0.003);
            let edge_fade = smoothstep(limb_span, limb_span * 0.15, limb_perp);
            let u_g = limb_perp / max(0.0018, apparent_rad * 0.14);
            let cie_veil = 1.0 / pow(1.0 + u_g * u_g, 1.85);
            // Smoothly hand off from wide far-field diffraction veil to tight close-up limb sheen
            let close_atten = mix(0.16, 0.08, smoothstep(0.003, 0.025, apparent_rad));
            optical_glare = cie_veil * (close_atten * glare_amp) * edge_fade;
        }
    }

    let hit_valid = (!bh_shadow_hit) && (hit_disk || (far_t > 0.01 && core_psf > 0.0004) || (optical_glare > 0.0004));

    // Seam-free equirectangular UV & gradients in 100% uniform control flow BEFORE discard
    let N_geom = hit.normal_near;
    let n_local = normalize(quat_rotate(uniforms.inv_rot_quat, N_geom));
    let uvg = sphere_uv_and_grads(n_local);
    let uv = uvg.uv;
    let grad_x = uvg.grad_x;
    let grad_y = uvg.grad_y;

    if !hit_valid {
        discard;
    }

    // Extract monochrome granulation & sunspot detail from sun.ktx2
    let tex_rgb = textureSampleGrad(photosphere_texture, photosphere_sampler, uv, grad_x, grad_y).rgb;
    let raw_lum = dot(tex_rgb, vec3<f32>(0.299, 0.587, 0.114));
    var granule = clamp(raw_lum / 0.52, 0.16, 1.38);
    let visor_mode = uniforms.hdr_color.a;
    if visor_mode > 1.5 {
        granule = pow(granule, 1.50);
    } else if visor_mode > 0.5 {
        granule = pow(granule, 1.22);
    }

    // Physical G2V stellar limb darkening across resolved disk
    let penrose_r_norm = clamp(obs_angle / max(apparent_rad, 1e-6), 0.0, 1.0);
    let ndotv_penrose = sqrt(max(1.0 - penrose_r_norm * penrose_r_norm, 0.0));
    let ndotv = select(clamp(dot(N_geom, -body_world_dir), 0.0, 1.0), ndotv_penrose, ultra_gamma_penrose);
    let limb_dark = 0.58 + 0.42 * pow(ndotv, 0.45);
    let disk_detail = select(0.0, select(granule, 1.0, ultra_gamma_penrose) * limb_dark, hit_disk);

    // 3. Per-pixel 16-band CIE 1931 Planck blackbody Doppler (exact SR * GR `g_emit * g_obs`)!
    let d_sr = doppler_from_rest_dir(
        rest_dir,
        uniforms.flight_dir_and_beta.xyz,
        uniforms.flight_dir_and_beta.w,
        uniforms.obs_center_and_gamma.w,
    );
    let g_grav = select(1.0, max(uniforms.rel_gr_params.x, 1e-4), uniforms.rel_gr_params.x > 0.0);
    let d_pixel = d_sr * g_grav;
    var sol_hdr = eval_sol_spectral_hdr(uniforms.hdr_color.rgb, visor_mode, rest_temp_k, d_pixel);

    // 3b. Exact per-pixel Bruneton/Hillaire RGB atmospheric reddening when viewing Sol through
    //     a foreground planet's atmosphere (Terra, Mars, Venus, Titan, Uranus, Neptune).
    //     Pre-compensates AtmosphereShellMaterial's scalar `dst * luma(T)` blend so the final
    //     composited pixel equals exact per-channel RGB Beer-Lambert radiative transfer `inscatter + sol * T`!
    if uniforms.atmo_radii_and_active.z > 0.5 {
        let atmo_t = eval_ray_atmosphere_transmittance(
            atmo_transmittance_tex,
            atmo_transmittance_sampler,
            uniforms.atmo_cam_rel_and_h.xyz,
            rest_dir,
            uniforms.atmo_radii_and_active.x,
            uniforms.atmo_radii_and_active.y,
            uniforms.atmo_cam_rel_and_h.w,
            uniforms.atmo_unit_and_dist.xyz,
            uniforms.atmo_unit_and_dist.w,
            dist_m,
        );
        if atmo_t.w <= 0.001 {
            discard;
        }
        let t_lum = dot(atmo_t.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let chroma_t = (atmo_t.rgb / max(t_lum, 1e-4)) * smoothstep(0.0, 1e-4, t_lum);
        sol_hdr = sol_hdr * (chroma_t * atmo_t.w);
    }

    // Premultiplied compositing (`final = out.rgb + dst * (1 - out.a)`):
    // - On the true physical 696,340 km solar disk (`hit_disk == true`): `alpha = 1.0` (100% opaque
    //   star occluding background sky/CMB, writing exact Reversed-Z depth so planets eclipse Sol!).
    // - On the far-field optical diffraction PSF halo (`hit_disk == false`): `alpha = 0.0` (100% pure
    //   additive starlight!) and `out.depth = 0.0` (NEVER punches a black depth hole out of the bright
    //   CMB behind it, while foreground planets in Opaque3d still cleanly eclipse it via GreaterEqual!).
    let psf_contrib = core_psf * far_t + optical_glare;
    let detail = select(psf_contrib, max(disk_detail, psf_contrib), hit_disk);
    let alpha = select(0.0, 1.0, hit_disk);
    let peak_hdr = max(sol_hdr.r, max(sol_hdr.g, sol_hdr.b)) * detail;
    if !hit_disk && peak_hdr < 0.002 {
        discard;
    }

    // 4. Write exact Reversed-Z depth ONLY on physical disk hits; far-field optical glare stays at far plane `0.0`
    var out: SunFragOut;
    out.color = vec4<f32>(sol_hdr * detail, alpha);
    if hit_disk {
        let t_hit_safe = select(hit.t_range.x, max(h_sol, 1.0), ultra_gamma_penrose);
        let t_depth_univ = body_rest_t_to_univ_depth(t_hit_safe, body_world_dir, uniforms.body_beta_and_gamma);
        out.depth = project_obs_depth(view.world_position.xyz, obs_dir, t_depth_univ, view.clip_from_world);
    } else {
        out.depth = 0.0;
    }
    return out;
}
