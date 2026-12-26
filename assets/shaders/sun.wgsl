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
#import space_explorer::spectral::{
    spectral_planck_lut_coords,
    spectral_planck_lut_resolve,
    spectral_star_hdr_from_lut,
}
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
@group(2) @binding(5) var planck_lut: texture_2d<f32>;

fn sample_planck_lut_local(temp_k: f32) -> vec4<f32> {
    let cf = spectral_planck_lut_coords(temp_k);
    let idx = i32(cf.x);
    let s0 = textureLoad(planck_lut, vec2<i32>(idx, 0), 0);
    let s1 = textureLoad(planck_lut, vec2<i32>(idx + 1, 0), 0);
    return spectral_planck_lut_resolve(s0, s1, temp_k, cf.y);
}

// Unified 4 KB CIE 1931 Planckian LUT + exact Liouville specific-intensity scaling (`I_nu' = D^3 I_nu(nu/D)`)
// with smooth hue-preserving highlight shoulder (zero empirical beaming exponents or color-cap overrides)
fn eval_sol_spectral_hdr(base_hdr: vec3<f32>, visor_mode: f32, rest_temp_k: f32, d_pixel: f32) -> vec3<f32> {
    let ceiling_mult = select(2.6, 2.2, visor_mode > 1.5);
    let min_ceiling = select(select(48.0, 14.0, visor_mode > 0.5), 6.5, visor_mode > 1.5);
    let s_rest = sample_planck_lut_local(rest_temp_k);
    let s_eff = sample_planck_lut_local(max(d_pixel, 0.0) * rest_temp_k);
    return spectral_star_hdr_from_lut(base_hdr, visor_mode, rest_temp_k, d_pixel, s_rest, s_eff, ceiling_mult, min_ceiling);
}

@fragment
fn fragment(
    in: VertexOutput,
) -> SunFragOut {
    // Suppress flat-space rendering atomically when `unified_sky_curved.wgsl`
    // renders this star along the exact curved Kerr/Schwarzschild geodesics (uniform scalar -> 0 cost).
    if uniforms.rel_gr_params.w > 0.5 {
        discard;
    }
    // 1. Per-pixel camera ray un-aberration + Thomas-Wigner rotation into star's proper rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rest_dir = unaberrate_ray_from_rapidity(obs_dir, uniforms.aber_rapidity_and_inside.xyz);
    let body_world_dir = apply_wigner_quat(rest_dir, uniforms.wigner_quat);
    // Exact foreground Black Hole photon-sphere shadow eclipse (prevents background stars like Star S2
    // from shining through Sagittarius A*'s depth-less curved-sky Event Horizon)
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
    // with f64-computed half-angle `apparent_rad` — keeping Sol razor-smooth even at gamma = 10^9.
    let ultra_gamma_penrose = dot(uniforms.aber_rapidity_and_inside.xyz, uniforms.aber_rapidity_and_inside.xyz) > 100.0
        && h_sol > 0.0
        && apparent_rad > 1e-5;
    let obs_angle = atan2(obs_perp, obs_cos);
    let hit_disk = select(
        (hit.t_range.y > 0.0) && (hit.t_range.x >= 0.0),
        obs_angle <= apparent_rad,
        ultra_gamma_penrose,
    );

    // Optical telephoto zoom factor relative to 45-degree baseline FOV: keeps unresolved far-star
    // PSF and corneal optical glare fixed in screen angle rather than inflating into giant rings on zoom.
    let optical_zoom = max(abs(view.clip_from_view[1][1]) * 0.41421356, 1.0);
    let psf_rad_eff = max(psf_rad / optical_zoom, 1e-6);

    // Smooth transition from resolved close-up disk to crisp diffraction-limited pinpoint star PSF.
    let far_t = 1.0 - smoothstep(0.0009 / optical_zoom, 0.0028 / optical_zoom, apparent_rad);
    let psf_u = obs_perp / psf_rad_eff;
    let core_psf = select(0.0, exp(-2.85 * psf_u * psf_u) * smoothstep(1.45, 0.15, psf_u), obs_cos > 0.0 && psf_u < 1.45);
    // Physical CIE inverse-square corneal/lens diffraction glow around blazing stars (Sol & Star S2):
    // scales in screen angle (`1 / optical_zoom`) and tapers cubically to exact 0.0 well inside the
    // outer veil boundary so there is never an abrupt circular step against pitch-black space.
    let glare_amp = uniforms.atmo_radii_and_active.w;
    var optical_glare = 0.0;
    if glare_amp > 0.001 && obs_cos > 0.0 {
        let veil_span = 0.020 / optical_zoom;
        let glare_bound = min(max(apparent_rad + veil_span, apparent_rad * 1.45), 0.14);
        if obs_perp < glare_bound {
            let limb_perp = max(obs_perp - apparent_rad * 0.96, 0.0);
            let limb_span = max(glare_bound - apparent_rad * 0.96, 1e-5);
            let edge_t = smoothstep(limb_span, 0.0, limb_perp);
            let edge_fade = edge_t * edge_t * edge_t;
            let u_g = limb_perp / max(0.0016 / optical_zoom, (apparent_rad * 0.10) / sqrt(optical_zoom));
            let cie_veil = 1.0 / pow(1.0 + u_g * u_g, 2.0);
            let close_atten = mix(0.16, 0.08, smoothstep(0.003, 0.025, apparent_rad));
            optical_glare = cie_veil * (close_atten * glare_amp) * edge_fade;
        }
    }

    let hit_valid = (!bh_shadow_hit) && (hit_disk || (far_t > 0.01 && core_psf > 0.00005) || (optical_glare > 0.00001));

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

    // 3. Per-pixel 16-band CIE 1931 Planck blackbody Doppler (exact SR * GR `g_emit * g_obs`).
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
    //     composited pixel equals exact per-channel RGB Beer-Lambert radiative transfer `inscatter + sol * T`.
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
    //   star occluding background sky/CMB, writing exact Reversed-Z depth so planets eclipse Sol).
    // - On the far-field optical diffraction PSF halo (`hit_disk == false`): `alpha = 0.0` (100% pure
    //   additive starlight) and `out.depth = 0.0` (NEVER punches a black depth hole out of the bright
    //   CMB behind it, while foreground planets in Opaque3d still cleanly eclipse it via GreaterEqual).
    let psf_contrib = core_psf * far_t + optical_glare;
    let detail = select(psf_contrib, max(disk_detail, psf_contrib), hit_disk);
    let alpha = select(0.0, 1.0, hit_disk);
    let peak_hdr = max(sol_hdr.r, max(sol_hdr.g, sol_hdr.b)) * detail;
    if !hit_disk && peak_hdr < 0.00002 {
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
