#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view
#import space_explorer::relativity_ray::{
    unaberrate_ray_from_rapidity,
    doppler_from_rest_dir,
    quat_rotate,
}
#import space_explorer::spectral::spectral_star_rgb
#import space_explorer::gr_geodesic::{
    GeodesicState,
    gr_fbm3,
    gr_rk4_step,
    sample_lensed_deep_sky,
}

struct GrCompactUniformData {
    // XYZ = camera offset from compact object center (`ro`) in meters, W = exact f64 `|ro|` (m)
    cam_rel_center_and_dist: vec4<f32>,
    // XYZ = exact f64 unit vector from camera toward object center (`-ro / |ro|`), W = 1.0 if inside proxy
    center_unit_and_inside: vec4<f32>,
    // X = metric radius (`r_s` or `b_0`), Y = solid radius (`r_s`, `R_ns`, or `b_0`), Z = R_bound, W = kind (0=BH,1=NS,2=WH)
    metric_radii_and_kind: vec4<f32>,
    // X = disk inner r (m), Y = disk outer r (m), Z = Kerr spin a*, W = dest theme (WH) / peak temp K (BH/NS)
    disk_and_spin: vec4<f32>,
    // Inverse & forward orientation quaternions (disk lies in local XZ plane, spin axis = local +Y)
    inv_rot_quat: vec4<f32>,
    rot_quat: vec4<f32>,
    // XYZ = relative rapidity for SR ray un-aberration, W = relative beta
    aber_rapidity_and_beta: vec4<f32>,
    // XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
    flight_dir_and_gamma: vec4<f32>,
    // X = coordinate time (s), Y = visor tint, Z = observer grav blueshift, W = axial spin rad/s
    time_visor_gr_spin: vec4<f32>,
}

struct GrFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(2) @binding(0)
var<uniform> gr: GrCompactUniformData;

/// Evaluates relativistic Novikov-Thorne accretion disk plasma emission at local crossing point `p_rs`
/// (in `r_s = 1` units), including Keplerian orbital Doppler beaming + gravitational redshift!
fn eval_accretion_disk(
    p_rs: vec3<f32>,
    ray_dir_local: vec3<f32>,
    r_in_rs: f32,
    r_out_rs: f32,
    spin: f32,
    peak_temp_k: f32,
    sim_time: f32,
    d_sr: f32,
    g_obs: f32,
) -> vec4<f32> {
    let r = length(p_rs.xz);
    if r < r_in_rs || r > r_out_rs {
        return vec4<f32>(0.0);
    }

    // Smooth radial Novikov-Thorne profile: peaks near 1.6 * r_in, tapers cleanly at inner ISCO & outer edge
    let r_norm = clamp((r - r_in_rs) / max(r_out_rs - r_in_rs, 0.1), 0.0, 1.0);
    let inner_fade = smoothstep(0.0, 0.06, r_norm);
    let outer_fade = pow(max(1.0 - r_norm, 0.0001), 1.65);

    // Relativistic Keplerian angular velocity: faster near ISCO, shearing spiral plasma filaments!
    let omega_orb = 0.35 / pow(max(r, 0.8), 1.5);
    let phi = atan2(p_rs.z, p_rs.x);
    let spiral_angle = phi + sim_time * omega_orb + 4.8 * log(max(r, 0.5));
    let n_coord = vec3<f32>(
        cos(spiral_angle) * 2.2 + r * 0.45,
        sin(spiral_angle) * 2.2 - r * 0.45,
        r * 0.85,
    );
    let turb = gr_fbm3(n_coord);
    let rings = 0.65 + 0.35 * sin(r * 5.2 + turb * 3.8);
    let density = inner_fade * outer_fade * clamp(0.32 + 0.95 * turb * rings, 0.0, 1.0);

    // Local orbital 3-velocity tangent to prograde circle around +Y spin axis:
    // v_orb / c = sqrt(0.5 / max(r - 1.0, 0.25)) clamped to realistic relativistic plasma speed (< 0.62c)
    let beta_orb = clamp(sqrt(0.5 / max(r - 0.85 + 0.15 * spin, 0.35)), 0.0, 0.62);
    let gamma_orb = 1.0 / sqrt(max(1.0 - beta_orb * beta_orb, 0.05));
    let tangent_dir = normalize(vec3<f32>(-p_rs.z, 0.0, p_rs.x));
    // Photon travels FROM disk TO camera (opposite to camera ray direction `ray_dir_local`)
    let photon_dir = -normalize(ray_dir_local);
    let cos_orb = dot(tangent_dir, photon_dir);
    let d_orb = 1.0 / max(gamma_orb * (1.0 - beta_orb * cos_orb), 0.15);

    // Exact gravitational redshift of emitted disk photon climbing from `r` to observer (`g_obs`)
    let g_emit = sqrt(max(1.0 - 1.0 / max(r, 1.005), 0.005));
    let g_total = clamp(d_sr * g_emit * g_obs * d_orb, 0.08, 12.0);

    // Novikov-Thorne radial temperature falloff: T(r) ~ r^(-3/4)
    let t_rest = peak_temp_k * pow(max(r_in_rs / max(r, r_in_rs), 0.02), 0.72) * (0.75 + 0.50 * turb);
    let t_obs = clamp(t_rest * g_total, 450.0, 60000.0);

    // CIE 1931 wavelength-accurate blackbody color + relativistic I_obs ~ g^3 beaming
    let bb_col = spectral_star_rgb(t_obs, 1.8);
    let beaming = clamp(g_total * g_total * g_total, 0.02, 18.0);
    let emissive = bb_col * (density * beaming * 1.45);
    let alpha = clamp(density * 0.92, 0.0, 0.96);
    return vec4<f32>(emissive, alpha);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> GrFragOut {
    let expect_front = gr.center_unit_and_inside.w < 0.5;
    if is_front != expect_front {
        discard;
    }

    let metric_r = max(gr.metric_radii_and_kind.x, 1.0);
    let solid_r = max(gr.metric_radii_and_kind.y, 1.0);
    let r_bound = max(gr.metric_radii_and_kind.z, metric_r * 4.0);
    let kind = gr.metric_radii_and_kind.w;

    let ro_world = gr.cam_rel_center_and_dist.xyz;
    let dist_m = max(gr.cam_rel_center_and_dist.w, 1.0);
    let c_unit_world = gr.center_unit_and_inside.xyz;
    let visor_tint = gr.time_visor_gr_spin.y;
    let sim_time = gr.time_visor_gr_spin.x;
    let g_obs = max(gr.time_visor_gr_spin.z, 1.0);
    let axial_spin = gr.time_visor_gr_spin.w;

    // 1. Per-pixel Special Relativity ray un-aberration into the compact object's rest frame
    let obs_dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let rd_world = unaberrate_ray_from_rapidity(obs_dir, gr.aber_rapidity_and_beta.xyz);
    let d_sr = doppler_from_rest_dir(
        rd_world,
        gr.flight_dir_and_gamma.xyz,
        gr.aber_rapidity_and_beta.w,
        gr.flight_dir_and_gamma.w,
    );

    // Transform ray into object-local dimensionless coordinates (`1.0 == metric_r`)
    let rd_local = normalize(quat_rotate(gr.inv_rot_quat, rd_world));
    let c_unit_local = normalize(quat_rotate(gr.inv_rot_quat, c_unit_world));
    let r_bound_u = r_bound / metric_r;
    let r_solid_u = solid_r / metric_r;
    let dist_u = dist_m / metric_r;

    // Cancellation-free entry onto the outer GR lensing sphere (`r_bound_u`)
    let t_ca_u = dot(c_unit_local, rd_local) * dist_u;
    let p_ca_u = (rd_local * dot(c_unit_local, rd_local) - c_unit_local) * dist_u;
    let b2 = dot(p_ca_u, p_ca_u);

    if dist_u > r_bound_u && b2 >= r_bound_u * r_bound_u {
        discard;
    }

    var start_pos_u = quat_rotate(gr.inv_rot_quat, ro_world) / metric_r;
    var t_entry_m = 0.0;
    if dist_u > r_bound_u {
        let half_chord = sqrt(max(r_bound_u * r_bound_u - b2, 0.0));
        let t_entry_u = t_ca_u - half_chord;
        if t_entry_u + 2.0 * half_chord <= 0.0 {
            discard;
        }
        let t_shift = max(t_entry_u, 0.0);
        start_pos_u = p_ca_u + rd_local * (t_shift - t_ca_u);
        t_entry_m = t_shift * metric_r;
    }

    var out_rgb = vec3<f32>(0.0);
    var out_alpha = 0.0;
    var t_depth_m = max(t_entry_m, 0.25);

    // =========================================================================
    // MODE 0: SPINNING KERR / SCHWARZSCHILD BLACK HOLE + ACCRETION DISK
    // =========================================================================
    if kind < 0.5 {
        let r_in_rs = max(gr.disk_and_spin.x / metric_r, 1.02);
        let r_out_rs = max(gr.disk_and_spin.y / metric_r, r_in_rs + 0.5);
        let spin = gr.disk_and_spin.z;
        let peak_temp = gr.disk_and_spin.w;

        // Special case: Observer has crossed INSIDE the Event Horizon (`dist_u < 1.0`)!
        // In Gullstrand-Painlevé free-fall coordinates, outgoing directions inside `r < r_s`
        // compress the entire external universe into a shrinking, intensely blueshifted circular
        // aperture directly overhead (`-c_unit_local`), ringed by the warped accretion disk!
        if dist_u < 1.0 {
            let outward = -c_unit_local;
            let cos_zenith = dot(rd_local, outward);
            // Critical horizon sky aperture shrinks monotonically as `r / r_s -> 0`
            let r_frac = clamp(dist_u, 0.04, 0.999);
            let cos_edge = mix(0.88, -0.35, sqrt(r_frac));
            let sky_mask = smoothstep(cos_edge - 0.03, cos_edge + 0.06, cos_zenith);

            // Remap rays inside the shrinking aperture across the entire external celestial sphere
            let aper_t = clamp((cos_zenith - cos_edge) / max(1.0 - cos_edge, 0.05), 0.0, 1.0);
            let perp = rd_local - outward * cos_zenith;
            let perp_dir = select(vec3<f32>(1.0, 0.0, 0.0), normalize(perp), dot(perp, perp) > 1e-6);
            let theta_ext = (1.0 - aper_t) * 3.05;
            let ext_dir_local = outward * cos(theta_ext) + perp_dir * sin(theta_ext);
            let ext_dir_world = normalize(quat_rotate(gr.rot_quat, ext_dir_local));

            // Intense gravitational blueshift of external universe falling in behind you!
            let blue_boost = clamp(1.0 / sqrt(max(r_frac, 0.05)), 1.2, 5.0);
            let sky_raw = sample_lensed_deep_sky(ext_dir_world, 0.0);
            let sky_blue = sky_raw * vec3<f32>(0.45, 0.78, 1.45) * (blue_boost * 1.35);

            // Blazing blueshifted accretion-ring rim hugging the shrinking horizon aperture!
            let rim = exp(-pow((cos_zenith - cos_edge - 0.02) / 0.045, 2.0));
            let rim_col = spectral_star_rgb(clamp(12000.0 * blue_boost, 6000.0, 45000.0), 1.8) * (rim * 3.5);

            out_rgb = (sky_blue * sky_mask + rim_col) * visor_tint;
            out_alpha = 1.0;
            t_depth_m = 1.0e14;
        } else {
            // Exterior Schwarzschild / Kerr RK4 null-geodesic ray-marching
            var state: GeodesicState;
            state.pos = start_pos_u;
            state.vel = rd_local;
            let h_vec = cross(state.pos, state.vel);
            let h2 = dot(h_vec, h_vec);

            var disk_accum = vec3<f32>(0.0);
            var disk_trans = 1.0;
            var hit_horizon = false;
            var total_deflect = 0.0;
            var min_r = dist_u;

            for (var step = 0; step < 84; step = step + 1) {
                let prev_pos = state.pos;
                let r_cur = length(prev_pos);
                min_r = min(min_r, r_cur);

                if r_cur <= 1.004 {
                    hit_horizon = true;
                    break;
                }
                if r_cur > r_bound_u * 1.02 && dot(prev_pos, state.vel) > 0.0 {
                    break;
                }

                // Adaptive RK4 step: razor-fine near photon sphere (`1.5 r_s`), brisk far out
                let dt = clamp(0.065 * (r_cur - 0.85), 0.025, 1.15);
                state = gr_rk4_step(state, dt, h2, spin);
                let v_len = max(length(state.vel), 1e-6);
                let prev_dir = normalize(state.vel);
                state.vel = state.vel / v_len;

                // Exact equatorial accretion disk plane crossing check (`y = 0` in local frame)
                if (prev_pos.y > 0.0 && state.pos.y <= 0.0) || (prev_pos.y < 0.0 && state.pos.y >= 0.0) {
                    let frac = abs(prev_pos.y) / max(abs(prev_pos.y - state.pos.y), 1e-6);
                    let cross_p = mix(prev_pos, state.pos, frac);
                    let d_sample = eval_accretion_disk(
                        cross_p,
                        prev_dir,
                        r_in_rs,
                        r_out_rs,
                        spin,
                        peak_temp,
                        sim_time,
                        d_sr,
                        g_obs,
                    );
                    if d_sample.a > 1e-4 {
                        disk_accum += disk_trans * d_sample.rgb;
                        disk_trans *= (1.0 - d_sample.a);
                        if disk_trans < 0.01 {
                            break;
                        }
                    }
                }
            }

            let escaped_dir_local = normalize(state.vel);
            let cos_deflect = clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0);
            total_deflect = acos(cos_deflect);

            // Razor-thin glowing photon ring right around the critical photon sphere (`min_r ~ 1.5 r_s`)
            let photon_ring = exp(-pow((min_r - 1.52) / 0.14, 2.0)) * select(0.55, 0.25, hit_horizon);
            let ring_col = spectral_star_rgb(clamp(14000.0 * d_sr * g_obs, 2000.0, 50000.0), 1.8) * photon_ring;

            if hit_horizon {
                // True Black Hole Event Horizon shadow: pitch-black core with front accretion disk in front!
                out_rgb = (disk_accum + ring_col) * visor_tint;
                out_alpha = 1.0;
                t_depth_m = max(dist_m - metric_r, 0.5);
            } else {
                // Escaped gravitationally-lensed ray: sample lensed deep sky & blend seamlessly at outer edge
                let escaped_world = normalize(quat_rotate(gr.rot_quat, escaped_dir_local));
                let lensed_sky = sample_lensed_deep_sky(escaped_world, 0.0) * clamp(g_obs, 1.0, 4.0);
                // Smooth outer alpha fade based on true gravitational deflection angle + disk opacity
                let edge_fade = smoothstep(r_bound_u * 0.99, r_bound_u * 0.65, sqrt(max(b2, 0.0)));
                let lens_alpha = clamp(smoothstep(0.015, 0.14, total_deflect) * edge_fade, 0.0, 1.0);
                let disk_opacity = 1.0 - disk_trans;
                out_alpha = max(lens_alpha, disk_opacity);
                if out_alpha < 0.002 {
                    discard;
                }
                let bg_contrib = lensed_sky * (disk_trans * lens_alpha);
                out_rgb = (disk_accum + ring_col + bg_contrib) * visor_tint;
                // Write far depth for pure lensing halo so foreground planets/ships stay in front
                t_depth_m = select(1.0e14, max(dist_m - r_out_rs * metric_r, 0.5), disk_opacity > 0.25);
            }
        }
    }
    // =========================================================================
    // MODE 1: NEUTRON STAR / MILLISECOND MAGNETAR (>180° GR SURFACE VISIBILITY)
    // =========================================================================
    else if kind < 1.5 {
        var state: GeodesicState;
        state.pos = start_pos_u;
        state.vel = rd_local;
        let h_vec = cross(state.pos, state.vel);
        let h2 = dot(h_vec, h_vec);
        let spin = gr.disk_and_spin.z;
        let surf_temp = gr.disk_and_spin.w;

        var hit_surface = false;
        var hit_pos = state.pos;
        var beam_accum = vec3<f32>(0.0);

        // Tilted magnetic dipole axis rotating with the pulsar!
        let rot_phase = sim_time * axial_spin;
        let mag_tilt = 0.58; // ~33 deg magnetic inclination -> dramatic sweeping pulsar lighthouse!
        let mag_axis = normalize(vec3<f32>(
            sin(mag_tilt) * cos(rot_phase),
            cos(mag_tilt),
            sin(mag_tilt) * sin(rot_phase),
        ));

        for (var step = 0; step < 68; step = step + 1) {
            let prev_pos = state.pos;
            let r_cur = length(prev_pos);

            if r_cur <= r_solid_u {
                hit_surface = true;
                hit_pos = normalize(prev_pos) * r_solid_u;
                break;
            }
            if r_cur > r_bound_u * 1.02 && dot(prev_pos, state.vel) > 0.0 {
                break;
            }

            let dt = clamp(0.08 * max(r_cur - 0.8, 0.35), 0.03, 1.1);
            state = gr_rk4_step(state, dt, h2, spin);
            state.vel = normalize(state.vel);

            // Volumetric relativistic synchrotron pulsar lighthouse beams emerging from BOTH magnetic poles!
            let p_mid = 0.5 * (prev_pos + state.pos);
            let r_mid = length(p_mid);
            if r_mid > r_solid_u * 1.02 && r_mid < r_bound_u * 0.92 {
                let p_dir = p_mid / r_mid;
                let pole_align = abs(dot(p_dir, mag_axis));
                let cone = smoothstep(0.955, 0.996, pole_align);
                if cone > 1e-4 {
                    let radial_falloff = exp(-(r_mid - r_solid_u) / (r_solid_u * 4.5));
                    beam_accum += vec3<f32>(0.42, 0.74, 1.35) * (cone * radial_falloff * dt * 0.45);
                }
            }
        }

        if hit_surface {
            // Because R_ns ≈ 2.02 r_s, curved geodesics wrap ALL THE WAY around to the back hemisphere
            // (>230° total surface visible simultaneously — BOTH magnetic polar caps visible at once!)
            let n_surf = normalize(hit_pos);
            let pole_dot = abs(dot(n_surf, mag_axis));
            let polar_cap = smoothstep(0.80, 0.97, pole_dot);

            // Spinning iron-crust thermal bands + glowing magnetic cracks
            let phi_s = atan2(n_surf.z, n_surf.x) - rot_phase;
            let crust_n = gr_fbm3(vec3<f32>(cos(phi_s) * 4.0, n_surf.y * 5.0, sin(phi_s) * 4.0));

            // Exact surface gravitational redshift: g_grav = sqrt(1 - r_s / R_ns) ≈ 0.71!
            let g_grav_surf = sqrt(max(1.0 - 1.0 / max(r_solid_u, 1.05), 0.05));
            let g_total = clamp(d_sr * g_grav_surf * g_obs, 0.1, 15.0);

            // Crust (~650 kK) -> Magnetic polar hotspots (~2.2 MK) shifted via CIE 1931 spectrum
            let t_local = mix(surf_temp * (0.72 + 0.50 * crust_n), surf_temp * 3.4, polar_cap);
            let surf_col = spectral_star_rgb(clamp(t_local * g_total, 2000.0, 80000.0), 1.6);
            let limb = 0.65 + 0.35 * abs(dot(n_surf, -state.vel));
            let surf_lum = mix(1.5, 5.2, polar_cap) * limb;

            out_rgb = (surf_col * surf_lum + beam_accum) * visor_tint;
            out_alpha = 1.0;
            t_depth_m = max(dist_m - solid_r, 0.5);
        } else {
            let escaped_dir_local = normalize(state.vel);
            let total_deflect = acos(clamp(dot(rd_local, escaped_dir_local), -1.0, 1.0));
            let escaped_world = normalize(quat_rotate(gr.rot_quat, escaped_dir_local));
            let lensed_sky = sample_lensed_deep_sky(escaped_world, 0.0) * clamp(g_obs, 1.0, 3.0);

            let edge_fade = smoothstep(r_bound_u * 0.99, r_bound_u * 0.65, sqrt(max(b2, 0.0)));
            let lens_alpha = clamp(smoothstep(0.015, 0.14, total_deflect) * edge_fade, 0.0, 1.0);
            let beam_peak = max(beam_accum.r, max(beam_accum.g, beam_accum.b));
            out_alpha = clamp(max(lens_alpha, beam_peak), 0.0, 1.0);
            if out_alpha < 0.002 {
                discard;
            }
            out_rgb = (lensed_sky * lens_alpha + beam_accum) * visor_tint;
            t_depth_m = 1.0e14;
        }
    }
    // =========================================================================
    // MODE 2: TRAVERSABLE ELLIS-MORRIS-THORNE WORMHOLE
    // Exact metric: ds^2 = -c^2 dt^2 + dl^2 + (l^2 + b_0^2)(dtheta^2 + sin^2 dphi^2)
    // =========================================================================
    else {
        let dest_theme = gr.disk_and_spin.w;
        let b_u = sqrt(max(b2, 0.0));
        // Build orthonormal ray plane `(e_r, e_phi)` in local coordinates
        let r0_vec = start_pos_u;
        let r0_len = max(length(r0_vec), 1e-4);
        let e_r = r0_vec / r0_len;
        let v_perp = rd_local - e_r * dot(rd_local, e_r);
        let v_perp_len = length(v_perp);
        let e_phi = select(vec3<f32>(0.0, 1.0, 0.0), v_perp / v_perp_len, v_perp_len > 1e-6);

        // Initial Ellis proper radial coordinate `l = sqrt(max(r^2 - b0^2, 0))` (in `b_0 = 1` units)
        var l = sqrt(max(r0_len * r0_len - 1.0, 0.0));
        // Radial & angular components of unit photon 3-momentum in the Ellis metric:
        // Impact parameter `h = r * sin(alpha)` = `b_u`
        let h = clamp(b_u, 0.0, r_bound_u);
        let h2 = h * h;
        var dl = select(-sqrt(max(1.0 - h2 / max(l * l + 1.0, 1.0), 0.0)), sqrt(max(1.0 - h2 / max(l * l + 1.0, 1.0), 0.0)), dot(rd_local, e_r) >= 0.0);
        var phi = 0.0;

        // 4th-order Runge-Kutta in exact Ellis `(l, dl, phi)` coordinates!
        // Rays with `h < 1.0` (`b < b_0`) pass straight through `l = 0` into `l < 0` (the other universe!).
        // Rays with `h >= 1.0` (`b >= b_0`) curve around the throat and escape back into `l > 0`!
        let l_max = sqrt(max(r_bound_u * r_bound_u - 1.0, 1.0)) * 1.05;
        for (var step = 0; step < 64; step = step + 1) {
            if abs(l) > l_max && (l * dl > 0.0) {
                break;
            }
            let r_eff = sqrt(l * l + 1.0);
            let dt = clamp(0.075 * r_eff, 0.03, 0.85);

            // RK4 on l' = dl, dl' = h^2 * l / (l^2 + 1)^2, phi' = h / (l^2 + 1)
            let d1 = l * l + 1.0;
            let k1_l = dl;
            let k1_dl = (h2 * l) / (d1 * d1);
            let k1_p = h / d1;

            let l2 = l + 0.5 * dt * k1_l;
            let dl2 = dl + 0.5 * dt * k1_dl;
            let d2 = l2 * l2 + 1.0;
            let k2_l = dl2;
            let k2_dl = (h2 * l2) / (d2 * d2);
            let k2_p = h / d2;

            let l3 = l + 0.5 * dt * k2_l;
            let dl3 = dl + 0.5 * dt * k2_dl;
            let d3 = l3 * l3 + 1.0;
            let k3_l = dl3;
            let k3_dl = (h2 * l3) / (d3 * d3);
            let k3_p = h / d3;

            let l4 = l + dt * k3_l;
            let dl4 = dl + dt * k3_dl;
            let d4 = l4 * l4 + 1.0;
            let k4_l = dl4;
            let k4_dl = (h2 * l4) / (d4 * d4);
            let k4_p = h / d4;

            l += (dt / 6.0) * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l);
            dl += (dt / 6.0) * (k1_dl + 2.0 * k2_dl + 2.0 * k3_dl + k4_dl);
            phi += (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
        }

        let crossed_throat = l < 0.0;
        let exit_dir_local = normalize(e_r * cos(phi) + e_phi * sin(phi));
        let exit_dir_world = normalize(quat_rotate(gr.rot_quat, exit_dir_local));

        // Subtle sapphire-gold Einstein ring shimmer right at the unstable photon throat (`h ≈ 1.0`)
        let throat_ring = exp(-pow((h - 1.0) / 0.045, 2.0)) * 0.42;
        let ring_tint = select(vec3<f32>(1.0, 0.78, 0.48), vec3<f32>(0.55, 0.82, 1.0), dest_theme > 0.5);

        if crossed_throat {
            // Looking straight THROUGH the wormhole into the other side of the galaxy!
            let other_sky = sample_lensed_deep_sky(exit_dir_world, dest_theme);
            out_rgb = (other_sky + ring_tint * throat_ring) * visor_tint;
            out_alpha = 1.0;
            t_depth_m = max(dist_m - metric_r, 0.5);
        } else {
            // Exterior Einstein lensing of our own universe around the wormhole sphere
            let own_theme = select(1.0, 0.0, dest_theme > 0.5);
            let own_sky = sample_lensed_deep_sky(exit_dir_world, own_theme);
            let total_deflect = acos(clamp(dot(rd_local, exit_dir_local), -1.0, 1.0));
            let edge_fade = smoothstep(r_bound_u * 0.99, r_bound_u * 0.65, b_u);
            let lens_alpha = clamp(smoothstep(0.012, 0.12, total_deflect) * edge_fade, 0.0, 1.0);
            out_alpha = clamp(max(lens_alpha, throat_ring), 0.0, 1.0);
            if out_alpha < 0.002 {
                discard;
            }
            out_rgb = (own_sky * lens_alpha + ring_tint * throat_ring) * visor_tint;
            t_depth_m = 1.0e14;
        }
    }

    // Reversed-Z exact depth along observed ray
    let t_depth = clamp(t_depth_m, 0.101, 1.0e15);
    let p_vis = view.world_position.xyz + obs_dir * t_depth;
    let clip_pos = view.clip_from_world * vec4<f32>(p_vis, 1.0);

    var out: GrFragOut;
    out.color = vec4<f32>(out_rgb, out_alpha);
    out.depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    return out;
}
