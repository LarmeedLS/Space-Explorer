use bevy::asset::RenderAssetUsages;
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

pub const REAL_C: f64 = 299_792_458.0; // True speed of light in vacuum (m/s)
pub const DEMO_C: f64 = 5_000.0;       // Scaled demonstration speed of light (m/s)
pub const GRAVITATIONAL_CONSTANT: f64 = 6.67430e-11; // Universal Gravitational Constant G (m³·kg⁻¹·s⁻²)

/// Internal asset handle for `assets/shaders/spectral.wgsl` (`#import space_explorer::spectral`)
pub const SPECTRAL_SHADER_HANDLE: Handle<Shader> =
    Handle::weak_from_u128(0x5A3C_7E11_A001_0001_5E1C_72A1_0000_0001);
/// Internal asset handle for `assets/shaders/relativity_ray.wgsl` (`#import space_explorer::relativity_ray`)
pub const RELATIVITY_RAY_SHADER_HANDLE: Handle<Shader> =
    Handle::weak_from_u128(0x5A3C_7E11_A001_0002_5E1C_72A1_0000_0002);
/// Internal asset handle for `assets/shaders/cosmic_sky.wgsl` (`#import space_explorer::cosmic_sky`)
pub const COSMIC_SKY_SHADER_HANDLE: Handle<Shader> =
    Handle::weak_from_u128(0x5A3C_7E11_A001_0003_5E1C_72A1_0000_0003);
pub const ATMOSPHERE_COMMON_SHADER_HANDLE: Handle<Shader> =
    Handle::weak_from_u128(0x5A3C_7E11_A001_0004_5E1C_72A1_0000_0004);
pub const GR_GEODESIC_SHADER_HANDLE: Handle<Shader> =
    Handle::weak_from_u128(0x5A3C_7E11_A001_0005_5E1C_72A1_0000_0005);
pub const UNIFIED_SKY_COMMON_SHADER_HANDLE: Handle<Shader> =
    Handle::weak_from_u128(0x5A3C_7E11_A001_0006_5E1C_72A1_0000_0006);

/// Registers shared Special/General Relativity WGSL shader libraries (`space_explorer::spectral`,
/// `space_explorer::relativity_ray`, `space_explorer::cosmic_sky`, `space_explorer::atmosphere_common`,
/// `space_explorer::gr_geodesic`, and `space_explorer::unified_sky_common`) into Bevy's shader pipeline
/// before materials compile.
pub struct RelativisticShadersPlugin;

impl Plugin for RelativisticShadersPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::load_internal_asset!(
            app,
            SPECTRAL_SHADER_HANDLE,
            "../assets/shaders/spectral.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            RELATIVITY_RAY_SHADER_HANDLE,
            "../assets/shaders/relativity_ray.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            COSMIC_SKY_SHADER_HANDLE,
            "../assets/shaders/cosmic_sky.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            ATMOSPHERE_COMMON_SHADER_HANDLE,
            "../assets/shaders/atmosphere_common.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            GR_GEODESIC_SHADER_HANDLE,
            "../assets/shaders/gr_geodesic.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            UNIFIED_SKY_COMMON_SHADER_HANDLE,
            "../assets/shaders/unified_sky_common.wgsl",
            Shader::from_wgsl
        );
    }
}

#[derive(Resource)]
pub struct RelativisticConfig {
    /// Active speed of light constant (m/s)
    pub c: f64,
    /// Simulation time multiplier (default 1.0)
    pub time_scale: f64,
}

impl Default for RelativisticConfig {
    fn default() -> Self {
        Self {
            c: REAL_C,
            time_scale: 1.0,
        }
    }
}

#[derive(Resource, Clone, Copy, Debug)]
pub struct RelativisticOpticsConfig {
    /// Whether relativistic aberration (searchlight cone compression) is enabled
    pub aberration_enabled: bool,
    /// Whether relativistic Doppler shift (blueshift/redshift) is enabled
    pub doppler_enabled: bool,
    /// Whether relativistic beaming (radiance amplification D^3) is enabled
    pub beaming_enabled: bool,
}

impl Default for RelativisticOpticsConfig {
    fn default() -> Self {
        Self {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        }
    }
}

/// Core relativistic state of an entity in spacetime.
#[derive(Component, Clone, Debug)]
pub struct RelativisticState {
    /// Rapidity vector ζ in direction of motion (dimensionless).
    /// Rapidity accumulates linearly under proper acceleration: dζ = (α/c) dτ
    pub rapidity: DVec3,
    /// Physical coordinate velocity v = c * tanh(||ζ||) * (ζ/||ζ||) (m/s)
    pub velocity: DVec3,
    /// Fraction of speed of light: β = ||v|| / c in [0.0, 1.0)
    pub beta: f64,
    /// Directional beta vector: β_vec = v / c
    pub beta_vec: DVec3,
    /// Lorentz factor: γ = 1 / sqrt(1 - β²) = cosh(||ζ||) >= 1.0
    pub gamma: f64,
    /// Ship Proper Time τ (seconds experienced on the cockpit clock)
    pub proper_time: f64,
    /// Universe / Coordinate Time t (seconds elapsed across the static universe)
    pub coordinate_time: f64,
    /// 4-Velocity: u^μ = (γc, γv)
    pub four_velocity: (f64, DVec3),
    /// Space shuttle rest mass (kg, ~50 metric tons)
    pub rest_mass: f64,
    /// Total relativistic energy: E = γ m₀ c² (Joules)
    pub total_energy: f64,
    /// Relativistic kinetic energy: E_k = (γ - 1) m₀ c² (Joules)
    pub kinetic_energy: f64,
    /// Relativistic momentum: p = γ m₀ v (kg·m/s)
    pub momentum: DVec3,
}

impl Default for RelativisticState {
    fn default() -> Self {
        let rest_mass = 50_000.0;
        let c = DEMO_C;
        let e0 = rest_mass * c * c;
        Self {
            rapidity: DVec3::ZERO,
            velocity: DVec3::ZERO,
            beta: 0.0,
            beta_vec: DVec3::ZERO,
            gamma: 1.0,
            proper_time: 0.0,
            coordinate_time: 0.0,
            four_velocity: (c, DVec3::ZERO),
            rest_mass,
            total_energy: e0,
            kinetic_energy: 0.0,
            momentum: DVec3::ZERO,
        }
    }
}

/// Computes a relativistic rapidity vector ζ from an arbitrary 3-velocity vector v:
/// ζ = atanh(||v|| / c) * (v / ||v||)
/// Clamps ||v|| to < c to prevent infinite rapidity.
pub fn rapidity_from_velocity(v: DVec3, c: f64) -> DVec3 {
    let speed = v.length();
    if speed < 1e-12 || c <= 0.0 {
        return DVec3::ZERO;
    }
    let beta = (speed / c).clamp(0.0, 0.999999999999999);
    let rap_mag = beta.atanh();
    (v / speed) * rap_mag
}

impl RelativisticState {
    /// Updates all relativistic quantities from the current rapidity vector and active speed of light c
    pub fn update_from_rapidity(&mut self, c: f64) {
        let zeta = self.rapidity.length();

        if zeta < 1e-14 {
            self.beta = 0.0;
            self.beta_vec = DVec3::ZERO;
            self.velocity = DVec3::ZERO;
            self.gamma = 1.0;
            self.four_velocity = (c, DVec3::ZERO);
            self.total_energy = self.rest_mass * c * c;
            self.kinetic_energy = 0.0;
            self.momentum = DVec3::ZERO;
            return;
        }

        let dir = self.rapidity / zeta;

        // β = tanh(ζ)
        let beta = zeta.tanh();
        self.beta = beta;
        self.beta_vec = dir * beta;

        // v = c * β
        self.velocity = self.beta_vec * c;

        // γ = cosh(ζ) = 1 / sqrt(1 - β²)
        let gamma = zeta.cosh();
        self.gamma = gamma;

        // 4-Velocity: u^μ = (γc, γv)
        let u0 = gamma * c;
        let u_spatial = dir * (c * zeta.sinh());
        self.four_velocity = (u0, u_spatial);

        // Relativistic energy and momentum
        self.total_energy = gamma * self.rest_mass * c * c;
        self.kinetic_energy = (gamma - 1.0) * self.rest_mass * c * c;
        self.momentum = self.velocity * (gamma * self.rest_mass);
    }

    /// Preserves physical velocity (m/s) when c is changed, recalculating rapidity
    pub fn preserve_velocity_on_c_change(&mut self, new_c: f64) {
        let current_speed = self.velocity.length();
        if current_speed < 1e-6 {
            self.rapidity = DVec3::ZERO;
            self.update_from_rapidity(new_c);
            return;
        }

        let dir = self.velocity / current_speed;
        let new_beta = (current_speed / new_c).min(0.99999999);
        let new_zeta = new_beta.atanh();

        self.rapidity = dir * new_zeta;
        self.update_from_rapidity(new_c);
    }
}

/// Shared lightweight relativistic kinematics, proper clock, and gravitational redshift component
/// usable by **any** dynamic entity in spacetime (player shuttle, probes, NPC ships, ejecta).
///
/// Pairs with `UniversalPosition`, optional `UniversalPositionResidual` (106-bit Knuth TwoSum),
/// and optional `BodyVelocity` (kept automatically synced by `relativistic_kinematics_system` so
/// optics, floating origin, targeting, and radar work identically on every dynamic relativistic entity).
#[derive(Component, Clone, Copy, Debug)]
pub struct RelativisticKinematics {
    /// Rapidity vector ζ in direction of motion (`dζ = (a_proper / c) dτ`, dimensionless).
    pub rapidity: DVec3,
    /// Physical coordinate velocity `v = c * tanh(||ζ||) * ζ_hat` (m/s).
    pub velocity: DVec3,
    /// Speed fraction `β = ||v|| / c` in `[0.0, 1.0)`.
    pub beta: f64,
    /// Special-relativistic Lorentz factor `γ = cosh(||ζ||) >= 1.0`.
    pub gamma: f64,
    /// Entity's onboard proper time clock `τ` (seconds in its own rest frame).
    /// Advances as `dτ = dt_coord * grav_redshift_factor / gamma`.
    pub proper_time: f64,
    /// Local gravitational emission redshift factor `g_emit = sqrt(1 - r_s / r)` in `(0.0, 1.0]`.
    /// Equals `1.0` in flat space and drops smoothly toward `0.0` approaching an Event Horizon.
    pub grav_redshift_factor: f64,
    /// Local gravitational time dilation factor `γ_grav = 1 / g_emit >= 1.0`.
    pub grav_time_dilation: f64,
    /// Magnitude of local gravitational acceleration `|a_grav|` (m/s²) on the last integration step.
    pub current_grav_accel: f64,
    /// Optional proper thrust acceleration vector in universal coordinates (m/s²).
    /// `DVec3::ZERO` for ballistic free-fall probes/debris; non-zero for powered ships/drones.
    pub proper_thrust_accel: DVec3,
    /// Whether gravitational acceleration acts on this entity (true by default).
    pub affected_by_gravity: bool,
}

impl Default for RelativisticKinematics {
    fn default() -> Self {
        Self {
            rapidity: DVec3::ZERO,
            velocity: DVec3::ZERO,
            beta: 0.0,
            gamma: 1.0,
            proper_time: 0.0,
            grav_redshift_factor: 1.0,
            grav_time_dilation: 1.0,
            current_grav_accel: 0.0,
            proper_thrust_accel: DVec3::ZERO,
            affected_by_gravity: true,
        }
    }
}

impl RelativisticKinematics {
    /// Constructs a relativistic kinematics state from an initial 3-velocity `vel` (m/s) at `c`.
    pub fn from_velocity(vel: DVec3, c: f64) -> Self {
        let mut s = Self {
            rapidity: rapidity_from_velocity(vel, c),
            ..default()
        };
        s.update_from_rapidity(c);
        s
    }

    /// Constructs a relativistic kinematics state directly from a rapidity vector `rapidity` at `c`.
    #[allow(dead_code)]
    pub fn from_rapidity(rapidity: DVec3, c: f64) -> Self {
        let mut s = Self {
            rapidity,
            ..default()
        };
        s.update_from_rapidity(c);
        s
    }

    /// Recomputes `beta`, `gamma`, and `velocity` from `rapidity` at active speed of light `c`.
    #[inline]
    pub fn update_from_rapidity(&mut self, c: f64) {
        let zeta = self.rapidity.length();
        if zeta < 1e-14 || c <= 0.0 {
            self.beta = 0.0;
            self.gamma = 1.0;
            self.velocity = DVec3::ZERO;
            return;
        }
        let dir = self.rapidity / zeta;
        let beta = zeta.tanh();
        self.beta = beta;
        self.gamma = zeta.cosh();
        self.velocity = dir * (beta * c);
    }

    /// Applies an instantaneous proper thrust acceleration `accel_proper` (m/s²) over proper time `d_tau`.
    #[inline]
    pub fn apply_proper_acceleration(&mut self, accel_proper: DVec3, d_tau: f64, c: f64) {
        if d_tau <= 0.0 || c <= 0.0 || accel_proper.length_squared() <= 1e-24 {
            return;
        }
        self.rapidity += (accel_proper / c) * d_tau;
        self.update_from_rapidity(c);
    }

    /// Advances the entity's onboard proper time clock `τ` across coordinate time step `dt_coordinate`,
    /// combining exact Special Relativistic (`1 / γ_sr`) and General Relativistic (`g_emit = 1 / γ_grav`)
    /// time dilation.
    #[inline]
    pub fn advance_proper_clock(&mut self, dt_coordinate: f64) {
        if dt_coordinate > 0.0 {
            let g_emit = self.grav_redshift_factor.clamp(1e-6, 1.0);
            let sr_gamma = self.gamma.max(1.0);
            self.proper_time += dt_coordinate * (g_emit / sr_gamma);
        }
    }

    /// Preserves physical 3-velocity when the speed of light `c` is tuned continuously via `O`/`P`.
    pub fn preserve_velocity_on_c_change(&mut self, new_c: f64) {
        let current_speed = self.velocity.length();
        if current_speed < 1e-6 || new_c <= 0.0 {
            self.rapidity = DVec3::ZERO;
            self.update_from_rapidity(new_c);
            return;
        }
        let dir = self.velocity / current_speed;
        let new_beta = (current_speed / new_c).min(0.99999999);
        self.rapidity = dir * new_beta.atanh();
        self.update_from_rapidity(new_c);
    }

    /// Synchronizes the player shuttle's shared `RelativisticKinematics` mirror from its authoritative
    /// `RelativisticState` and local gravitational field telemetry.
    #[inline]
    pub fn sync_from_shuttle(
        &mut self,
        rel_state: &RelativisticState,
        grav_time_dilation: f64,
        current_grav_accel: f64,
    ) {
        let g_td = grav_time_dilation.max(1.0);
        self.rapidity = rel_state.rapidity;
        self.velocity = rel_state.velocity;
        self.beta = rel_state.beta;
        self.gamma = rel_state.gamma;
        self.proper_time = rel_state.proper_time;
        self.grav_time_dilation = g_td;
        self.grav_redshift_factor = (1.0 / g_td).clamp(1e-6, 1.0);
        self.current_grav_accel = current_grav_accel;
    }
}

/// System to toggle speed of light presets or continuously adjust c while holding O/P.
/// Single canonical list of simulation time-scale presets (F6 / '[' slows down, F7 / ']' speeds up, F8 / '\' resets to 1.0x)
pub const TIME_SCALE_PRESETS: &[f64] = &[0.0000001, 0.0000005, 0.000001, 0.000005, 0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0, 100000.0];

/// Returns the next slower time scale preset below `current` (clamped to the minimum preset)
pub fn step_time_scale_down(current: f64) -> f64 {
    TIME_SCALE_PRESETS
        .iter()
        .rev()
        .copied()
        .find(|&s| s < current * 0.99)
        .unwrap_or(*TIME_SCALE_PRESETS.first().unwrap_or(&0.005))
}

/// Returns the next faster time scale preset above `current` (clamped to the maximum preset)
pub fn step_time_scale_up(current: f64) -> f64 {
    TIME_SCALE_PRESETS
        .iter()
        .copied()
        .find(|&s| s > current * 1.01)
        .unwrap_or(*TIME_SCALE_PRESETS.last().unwrap_or(&5.0))
}

pub fn relativistic_config_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut config: ResMut<RelativisticConfig>,
    mut optics: ResMut<RelativisticOpticsConfig>,
    mut shuttle_query: Query<&mut RelativisticState>,
    mut dyn_kin_query: Query<&mut RelativisticKinematics>,
) {
    let mut config_changed = false;
    let dt = time.delta_secs_f64();

    // F4 toggles Relativistic Aberration (Searchlight effect cone compression)
    if keyboard.just_pressed(KeyCode::F4) {
        optics.aberration_enabled = !optics.aberration_enabled;
    }

    // F5 toggles Relativistic Doppler Shift & Radiance Beaming
    if keyboard.just_pressed(KeyCode::F5) {
        optics.doppler_enabled = !optics.doppler_enabled;
        optics.beaming_enabled = optics.doppler_enabled;
    }

    // CONTINUOUS TUNING: Hold 'O' to smoothly decrease c
    if keyboard.pressed(KeyCode::KeyO) {
        // Smooth continuous exponential decrease (~40% per second)
        let rate = 1.6_f64;
        config.c = (config.c * (1.0 / rate).powf(dt)).max(100.0);
        config_changed = true;
    }

    // CONTINUOUS TUNING: Hold 'P' to smoothly increase c
    if keyboard.pressed(KeyCode::KeyP) {
        // Smooth continuous exponential increase (~40% per second)
        let rate = 1.6_f64;
        config.c = (config.c * rate.powf(dt)).min(REAL_C);
        config_changed = true;
    }

    if keyboard.just_released(KeyCode::KeyO) || keyboard.just_released(KeyCode::KeyP) {
        info!(
            "[RELATIVITY] Speed of light set: c = {:.2} m/s ({:.3} km/s, {:.6}x REAL c)",
            config.c,
            config.c / 1000.0,
            config.c / REAL_C
        );
    }

    // TIME SCALE / BULLET-TIME CONTROLS (driven by single canonical TIME_SCALE_PRESETS):
    // F6 or [ / BracketLeft: Slow down simulation (down to 0.005x)
    // F7 or ] / BracketRight: Speed up simulation (up to 1000.0x)
    // F8 or \ / Backslash: Reset time scale to 1.0 (realtime)
    let prev_ts = config.time_scale;
    if keyboard.just_pressed(KeyCode::F6) || keyboard.just_pressed(KeyCode::BracketLeft) {
        config.time_scale = step_time_scale_down(config.time_scale);
    }
    if keyboard.just_pressed(KeyCode::F7) || keyboard.just_pressed(KeyCode::BracketRight) {
        config.time_scale = step_time_scale_up(config.time_scale);
    }
    if keyboard.just_pressed(KeyCode::F8) || keyboard.just_pressed(KeyCode::Backslash) {
        config.time_scale = 1.0;
    }
    if (config.time_scale - prev_ts).abs() > 1e-12 {
        info!(
            "[TIME] Simulation speed changed: {} -> {}",
            crate::ui::format_time_scale(prev_ts),
            crate::ui::format_time_scale(config.time_scale),
        );
    }

    if config_changed {
        for mut state in shuttle_query.iter_mut() {
            state.preserve_velocity_on_c_change(config.c);
        }
        for mut kin in dyn_kin_query.iter_mut() {
            kin.preserve_velocity_on_c_change(config.c);
        }
    }
}

/// Calculates the relativistic pseudo-Newtonian (Paczyński–Wiita) gravitational acceleration
/// vector exerted by a celestial mass M at `body_upos` on a body at `shuttle_upos`:
///
/// Outside the body (r >= R):
///   a_grav = (G * M / (r - r_s)^2) * normalize(rel_pos)
///   where r_s = 2 * G * M / c^2 is the Schwarzschild radius (event horizon).
///
/// Inside a normal celestial body (r < R and R > r_s):
///   By Newton's shell theorem, interior mass scales as (r / R)^3, yielding linear
///   force scaling towards the core: a_grav = a_surface * (r / R).
///   This physically prevents any singularity / division-by-zero if a craft penetrates terrain.
///
/// Physical Properties:
/// - When r >> r_s (planets, normal stars): Identical to Newtonian gravity G * M / r^2.
/// - When r -> r_s (neutron stars, black holes): Gravity diverges asymptotically,
///   analytically reproducing the Schwarzschild event horizon, ISCO (3 * r_s), and marginally bound orbit (2 * r_s).
pub fn paczynski_wiita_gravity(
    shuttle_upos: DVec3,
    body_upos: DVec3,
    body_mass: f64,
    body_radius: f64,
    c: f64,
) -> DVec3 {
    let rel_pos = body_upos - shuttle_upos;
    let dist = rel_pos.length();

    if dist < 0.1 || body_mass <= 0.0 {
        return DVec3::ZERO;
    }

    // Schwarzschild radius: r_s = 2 * G * M / c^2
    let r_s = 2.0 * GRAVITATIONAL_CONSTANT * body_mass / (c * c);

    // If dist < body_radius and body_radius > r_s (interior of solid/gaseous planet):
    // Gravity linearly scales with r (Newton's shell theorem): a = a_surface * (dist / body_radius)
    if body_radius > r_s && dist < body_radius {
        let effective_surf_dist = (body_radius - r_s).max(1.0);
        let surf_accel = (GRAVITATIONAL_CONSTANT * body_mass) / (effective_surf_dist * effective_surf_dist);
        let interior_accel = surf_accel * (dist / body_radius);
        let dir = rel_pos / dist;
        return dir * interior_accel;
    }

    // Outside the body (or compact object where body_radius <= r_s):
    let effective_dist = if dist > r_s {
        (dist - r_s).max(r_s * 0.001).max(1.0)
    } else {
        r_s * 0.001
    };

    let accel_mag = (GRAVITATIONAL_CONSTANT * body_mass) / (effective_dist * effective_dist);
    let dir = rel_pos / dist;
    dir * accel_mag
}

/// Outer evaluation cutoff for non-spherical $J_2$ / $C_{22}$ gravity harmonics (`10 R_ref`).
pub const HARMONIC_GRAVITY_RANGE_MULT: f64 = 10.0;

/// Exact conservative quadrupole gravitational potential $U_{J_2} + U_{C_{22}}$ (J/kg, positive-upward so
/// $\mathbf{a} = +\nabla U$) in the body's rotating local frame (`+Y` spin pole, `+X` longest axis, `+Z` waist),
/// evaluated exterior to the Brillouin sphere (`r >= brillouin_radius_m`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn non_spherical_gravity_potential_local(
    pos_local: DVec3,
    body_mass_kg: f64,
    j2: f64,
    c22: f64,
    ref_radius_m: f64,
) -> f64 {
    let r2 = pos_local.length_squared();
    if r2 < 1.0 || body_mass_kg <= 0.0 || ref_radius_m <= 0.0 {
        return 0.0;
    }
    let r = r2.sqrt();
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let mu_rref2 = GRAVITATIONAL_CONSTANT * body_mass_kg * ref_radius_m * ref_radius_m;
    let u_j2 = 0.5 * mu_rref2 * j2 * (1.0 / r3 - 3.0 * pos_local.y * pos_local.y / r5);
    let u_c22 = 3.0 * mu_rref2 * c22 * (pos_local.x * pos_local.x - pos_local.z * pos_local.z) / r5;
    u_j2 + u_c22
}

/// Analytical non-spherical gravitational perturbation $\mathbf{a}_{J_2} + \mathbf{a}_{C_{22}}$
/// (m/s²) in world space for an oblate planet ($J_2$) or rotating triaxial ellipsoid ($J_2 + C_{22}$, e.g. Haumea).
///
/// - `rel_from_body_world`: displacement vector **from body center to ship** (`ship_pos - body_pos`, meters).
/// - `body_rot`: body's instantaneous world-space orientation (`+Y` spin axis, `+X` longest equatorial axis).
/// - Returns `DVec3::ZERO` outside `10 R_ref` (with a smooth $C^1$ cubic taper across `9.5..10.0 R_ref`).
/// - Inside the circumscribing Brillouin sphere (`r < brillouin_radius_m`, e.g., descending onto Haumea's
///   flattened `513 km` poles), smoothly tapers the multipole perturbation by `(r / r_brillouin)²` so net
///   gravity remains strictly inward all the way to surface touchdown.
pub fn non_spherical_gravity_harmonics(
    rel_from_body_world: DVec3,
    body_rot: DQuat,
    body_mass_kg: f64,
    j2: f64,
    c22: f64,
    ref_radius_m: f64,
    brillouin_radius_m: f64,
) -> DVec3 {
    if body_mass_kg <= 0.0
        || ref_radius_m <= 0.0
        || (j2.abs() <= 1e-12 && c22.abs() <= 1e-12)
    {
        return DVec3::ZERO;
    }

    let r2_raw = rel_from_body_world.length_squared();
    let max_r = HARMONIC_GRAVITY_RANGE_MULT * ref_radius_m;
    if r2_raw >= max_r * max_r || r2_raw < 1.0 {
        return DVec3::ZERO;
    }

    let r_raw = r2_raw.sqrt();
    // Smooth C1 outer range fade across 9.5 . 10.0 R_ref (0.00 ns outside 10 R_ref)
    let fade_start = (HARMONIC_GRAVITY_RANGE_MULT - 0.5) * ref_radius_m;
    let outer_fade = if r_raw > fade_start {
        let s = ((r_raw - fade_start) / (max_r - fade_start)).clamp(0.0, 1.0);
        1.0 - s * s * (3.0 - 2.0 * s)
    } else {
        1.0
    };

    // Transform into body's rotating local frame (`+Y` spin pole, `+X` long equatorial axis, `+Z` waist)
    let p_raw = body_rot.inverse() * rel_from_body_world;

    // Safeguard multipole convergence inside the circumscribing Brillouin sphere (`r < max(a,b,c)`):
    // evaluate the harmonic gradient on the Brillouin sphere along the same direction and taper smoothly
    // by `(r / r_brillouin)²` so polar gravity on triaxial bodies (Haumea) never inverts.
    let r_brill = brillouin_radius_m.max(ref_radius_m);
    let (p, r, r2, inner_taper) = if r_raw < r_brill {
        let scale = r_brill / r_raw;
        let ratio = r_raw / r_brill;
        (p_raw * scale, r_brill, r_brill * r_brill, ratio * ratio)
    } else {
        (p_raw, r_raw, r2_raw, 1.0)
    };

    let inv_r2 = 1.0 / r2;
    let r5 = r2 * r2 * r;
    let mu_rref2_inv_r5 = (GRAVITATIONAL_CONSTANT * body_mass_kg * ref_radius_m * ref_radius_m) / r5;

    let mut a_local = DVec3::ZERO;

    // 1. Zonal oblateness J2 gradient: a = ∇[ +0.5 * μ * J2 * R² * (1/r³ - 3*y²/r⁵) ]
    if j2.abs() > 1e-12 {
        let five_y2_r2 = 5.0 * p.y * p.y * inv_r2;
        let k_j2 = -1.5 * j2 * mu_rref2_inv_r5;
        a_local.x += k_j2 * p.x * (1.0 - five_y2_r2);
        a_local.y += k_j2 * p.y * (3.0 - five_y2_r2);
        a_local.z += k_j2 * p.z * (1.0 - five_y2_r2);
    }

    // 2. Sectorial triaxial quadrupole C22 gradient: a = ∇[ +3 * μ * C22 * R² * (x² - z²)/r⁵ ]
    if c22.abs() > 1e-12 {
        let diff_xz_r2 = (p.x * p.x - p.z * p.z) * inv_r2;
        let k_c22 = 3.0 * c22 * mu_rref2_inv_r5;
        a_local.x += k_c22 * p.x * (2.0 - 5.0 * diff_xz_r2);
        a_local.y += k_c22 * p.y * (-5.0 * diff_xz_r2);
        a_local.z += k_c22 * p.z * (-2.0 - 5.0 * diff_xz_r2);
    }

    (body_rot * a_local) * (outer_fade * inner_taper)
}

/// Integrates a 3-acceleration vector into the shuttle's relativistic rapidity vector over time dt.
///
/// In Special Relativity, momentum is p = m * u = m * gamma * v.
/// The equation of motion is:
///   d(gamma * v) / dt = a_grav
///
/// Given current rapidity zeta, proper velocity is u = c * sinh(||zeta||) * dir.
/// Under acceleration a_grav:
///   u_new = u + a_grav * dt
/// Then new rapidity is:
///   zeta_new = asinh(||u_new|| / c) * (u_new / ||u_new||)
///
/// This mathematically guarantees that coordinate velocity v = c * tanh(zeta) can NEVER exceed c.
pub fn integrate_relativistic_acceleration(rapidity: DVec3, accel: DVec3, dt: f64, c: f64) -> DVec3 {
    if accel.length_squared() < 1e-18 || dt <= 0.0 {
        return rapidity;
    }

    let rap_mag = rapidity.length();
    let current_u = if rap_mag > 1e-12 {
        let dir = rapidity / rap_mag;
        dir * (c * rap_mag.sinh())
    } else {
        DVec3::ZERO
    };

    let new_u = current_u + accel * dt;
    let new_u_mag = new_u.length();

    if new_u_mag > 1e-12 {
        let new_dir = new_u / new_u_mag;
        let new_rap_mag = (new_u_mag / c).asinh();
        new_dir * new_rap_mag
    } else {
        DVec3::ZERO
    }
}

/// Strong-field threshold (`r < 100 r_s`) for switching from weak-field gravity to the exact
/// horizon-penetrating Gullstrand–Painlevé / Kerr-Schild "River Model" integrator.
pub const GP_STRONG_FIELD_RS_MULT: f64 = 100.0;
/// Hysteresis exit threshold (`r >= 102 r_s`) preventing boundary chatter at `100 r_s`.
pub const GP_HYSTERESIS_EXIT_RS_MULT: f64 = 102.0;
/// Microscopic singularity core floor (`0.02 r_s`) preventing `r -> 0` NaN/Inf inside a Black Hole.
pub const GP_CORE_CUTOFF_RS: f64 = 0.02;

/// Exact Kerr Boyer-Lindquist frame-dragging angular velocity `ω_Kerr(r, θ)` (rad/s) and its
/// 3D spatial gradient `∇ω_Kerr` (rad / (s·m)) at vector `rel_from_body = r_ship - r_bh`:
///
///   ω(r, μ) = (2 M_g a c r) / [Σ (r² + a²) + 2 M_g a² r (1 - μ²)]
///
/// where `M_g = r_s / 2`, `a = a* M_g`, `μ = cos θ = r̂ · ŝ`, `Σ = r² + a² μ²`.
/// Smooth and finite everywhere down to and across the Kerr horizon `r_+ = M_g (1 + sqrt(1 - a*²))`,
/// reducing identically to weak-field Lense–Thirring `2 G J / (c² r³)` at large `r` and `0` when `a* = 0`.
pub fn kerr_frame_dragging_omega_and_grad(
    rel_from_body: DVec3,
    r_s: f64,
    kerr_spin: f64,
    spin_axis: DVec3,
    c: f64,
) -> (f64, DVec3) {
    let a_star = kerr_spin.clamp(-0.998, 0.998);
    if a_star.abs() <= 1e-9 || r_s <= 1e-6 || c <= 1.0 {
        return (0.0, DVec3::ZERO);
    }
    let r_raw = rel_from_body.length();
    if r_raw <= 1e-6 {
        return (0.0, DVec3::ZERO);
    }
    let r = r_raw.max(r_s * GP_CORE_CUTOFF_RS);
    let r_hat = rel_from_body / r_raw;
    let s_hat = if spin_axis.length_squared() > 0.5 {
        spin_axis.normalize()
    } else {
        DVec3::Y
    };

    let m_g = 0.5 * r_s;
    let a = a_star * m_g;
    let a2 = a * a;
    let r2 = r * r;
    let mu = r_hat.dot(s_hat).clamp(-1.0, 1.0);
    let mu2 = mu * mu;
    let sin2 = (1.0 - mu2).max(0.0);
    let sigma = r2 + a2 * mu2;
    let r2_plus_a2 = r2 + a2;

    let num = 2.0 * m_g * a * c * r;
    let den = (sigma * r2_plus_a2 + 2.0 * m_g * a2 * r * sin2).max(1e-12);
    let omega = num / den;

    let d_num_dr = 2.0 * m_g * a * c;
    let d_den_dr = 2.0 * r * (2.0 * r2 + a2 * (1.0 + mu2)) + 2.0 * m_g * a2 * sin2;
    let d_omega_dr = (d_num_dr * den - num * d_den_dr) / (den * den);

    // Exact identity: ∂D/∂μ = 2 a² μ (r² - r_s r + a²) = 2 a² μ Δ
    let delta = r2 - r_s * r + a2;
    let d_omega_dmu = -(num * (2.0 * a2 * mu * delta)) / (den * den);
    let grad_omega = r_hat * d_omega_dr + (s_hat - r_hat * mu) * (d_omega_dmu / r);

    (omega, grad_omega)
}

/// Exact Gullstrand–Painlevé / Kerr-Schild spacetime "river" velocity field `v_river(r)` (m/s):
///
///   v_river(r) = -c * sqrt(r_s / r) * r̂ + ω_Kerr(r, θ) * (ŝ × r)
///
/// - Outside Event Horizon (`r > r_s`): `|v_rad| < c` (subluminal; hover/escape possible).
/// - At Event Horizon (`r = r_s`): `|v_rad| == c` smoothly with ZERO coordinate singularity.
/// - Inside Event Horizon (`r < r_s`): `|v_rad| > c` (superluminal river; any local `|v_loc| < c`
///   is inevitably swept inward toward `r -> 0`).
pub fn gp_river_velocity(
    rel_from_body: DVec3,
    r_s: f64,
    kerr_spin: f64,
    spin_axis: DVec3,
    c: f64,
) -> DVec3 {
    let r_raw = rel_from_body.length();
    if r_raw <= 1e-6 || r_s <= 1e-6 || c <= 1.0 {
        return DVec3::ZERO;
    }
    let r = r_raw.max(r_s * GP_CORE_CUTOFF_RS);
    let r_hat = rel_from_body / r_raw;
    let v_rad_mag = c * (r_s / r).sqrt();
    let v_rad = -r_hat * v_rad_mag;

    let (omega_kerr, _) = kerr_frame_dragging_omega_and_grad(rel_from_body, r_s, kerr_spin, spin_axis, c);
    if omega_kerr.abs() > 1e-18 {
        let s_hat = if spin_axis.length_squared() > 0.5 {
            spin_axis.normalize()
        } else {
            DVec3::Y
        };
        let v_lt = s_hat.cross(rel_from_body) * omega_kerr;
        v_rad + v_lt
    } else {
        v_rad
    }
}

/// Solves for the exact Kerr Ergosphere (static-limit) outer radius `r_ergo(θ)` (meters) where
/// `|v_river(r, θ)| == c` in our Gullstrand–Painlevé / Kerr–Schild chart.
///
/// - At the spin poles (`|cos_theta| == 1`): touches the Event Horizon (`r_ergo == r_s`).
/// - At the equator (`cos_theta == 0`): bulges outward into an oblate shell (`~1.086 r_s` for
///   Sagittarius A* at `a* = 0.90`), matching the exact static-hover / ZAMO transition boundary.
/// - For non-spinning black holes (`a* == 0`): collapses identically to `r_s`.
pub fn kerr_ergosphere_radius_m(cos_theta: f64, r_s: f64, kerr_spin: f64, c: f64) -> f64 {
    if r_s <= 1e-6 || c <= 1.0 {
        return r_s.max(0.0);
    }
    let a_star = kerr_spin.clamp(-0.998, 0.998);
    let mu = cos_theta.clamp(-1.0, 1.0);
    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
    if a_star.abs() <= 1e-6 || sin_theta <= 1e-9 {
        return r_s;
    }

    // Both `r_s / r` and `(ω_Kerr(r, θ) * r * sin θ / c)²` decrease strictly monotonically for `r >= r_s`.
    // Bisect cleanly on `[r_s, 2.0 * r_s]` to `< 1e-8 * r_s` accuracy.
    let mut lo = r_s;
    let mut hi = r_s * 2.0;
    let unit_dir = DVec3::new(sin_theta, mu, 0.0);
    let c2 = c * c;
    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        let v_river = gp_river_velocity(unit_dir * mid, r_s, a_star, DVec3::Y, c);
        if v_river.length_squared() > c2 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Exact Euler–Lagrange geodesic acceleration of local raindrop-frame 4-velocity spatial component
/// `u_loc = γ_loc * v_loc` with respect to Gullstrand–Painlevé time `T`:
///
///   du_loc / dT = -(∇ v_river)^T · u_loc
///               = -(v_r / (2r)) (u_loc · r̂) r̂ + (v_r / r) u_loc,⊥
///                 - (u_loc · (ŝ × r)) ∇ω_Kerr + ω_Kerr (ŝ × u_loc)
///
/// Exact Schwarzschild/Kerr geodesic dynamics: reproduces exact circular orbits (`v = sqrt(GM/r)`),
/// exact Photon Sphere (`1.5 r_s`), exact ISCO (`3.0 r_s` Schwarzschild, prograde/retrograde Kerr
/// splitting), exact perihelion precession, and bump-free horizon crossing at `r = r_s`.
pub fn gp_geodesic_u_accel(
    rel_from_body: DVec3,
    u_loc: DVec3,
    r_s: f64,
    kerr_spin: f64,
    spin_axis: DVec3,
    c: f64,
) -> DVec3 {
    let r_raw = rel_from_body.length();
    if r_raw <= 1e-6 || r_s <= 1e-6 || c <= 1.0 || u_loc.length_squared() <= 1e-24 {
        return DVec3::ZERO;
    }
    let r = r_raw.max(r_s * GP_CORE_CUTOFF_RS);
    let r_hat = rel_from_body / r_raw;
    let v_r = c * (r_s / r).sqrt();
    let u_rad = u_loc.dot(r_hat);
    let u_perp = u_loc - r_hat * u_rad;
    let mut du_dt = r_hat * (-(v_r / (2.0 * r)) * u_rad) + u_perp * (v_r / r);

    let (omega_kerr, grad_omega) =
        kerr_frame_dragging_omega_and_grad(rel_from_body, r_s, kerr_spin, spin_axis, c);
    if omega_kerr.abs() > 1e-18 {
        let s_hat = if spin_axis.length_squared() > 0.5 {
            spin_axis.normalize()
        } else {
            DVec3::Y
        };
        let w = s_hat.cross(rel_from_body);
        du_dt += -grad_omega * u_loc.dot(w) + s_hat.cross(u_loc) * omega_kerr;
    }
    du_dt
}

/// Exact Gullstrand–Painlevé observer-tetrad radial sky frequency shift `g_obs = ν_obs / ν_∞`:
///
///   g_obs = γ_loc * (1 + (v_loc · r̂) / c) / (1 + sqrt(r_s / r))
///
/// - Static hovering observer (`v_loc · r̂ = +sqrt(r_s/r) c`, `γ_loc = 1/sqrt(1 - r_s/r)`):
///   recovers exact Schwarzschild blueshift `1 / sqrt(1 - r_s / r)`.
/// - Free-falling raindrop from rest at ∞ (`v_loc = 0`, `γ_loc = 1`):
///   yields exact finite `1 / (1 + sqrt(r_s / r))` -> **`0.50x`** smoothly across `r = r_s`.
/// - Circular orbit (`v_loc · r̂ = +sqrt(r_s/r) c`, `γ_loc = 1/sqrt(1 - 3 r_s / (2r))`):
///   recovers exact `1 / sqrt(1 - 3 r_s / (2r))`.
#[inline]
pub fn gp_observer_sky_blueshift(
    rel_from_body: DVec3,
    v_loc: DVec3,
    gamma_loc: f64,
    r_s: f64,
    c: f64,
) -> f64 {
    let r_raw = rel_from_body.length();
    if r_raw <= 1e-6 || r_s <= 1e-6 || c <= 1.0 {
        return 1.0;
    }
    let r = r_raw.max(r_s * GP_CORE_CUTOFF_RS);
    let r_hat = rel_from_body / r_raw;
    let beta_r_loc = (v_loc.dot(r_hat) / c).clamp(-0.999_999, 0.999_999);
    let sqrt_rs_r = (r_s / r).sqrt();
    let g = (gamma_loc.max(1.0) * (1.0 + beta_r_loc)) / (1.0 + sqrt_rs_r);
    g.clamp(0.05, 1_000.0)
}

/// Exact Jacobian `dT_GP / dt_Schw` converting distant-observer Schwarzschild coordinate time `dt`
/// into Gullstrand–Painlevé time `dT` for an external dynamic entity outside a Black Hole horizon:
///
///   dT / dt = (1 - r_s / r) / (1 - r_s / r - sqrt(r_s / r) * (v_r_GP / c))
///
/// - For a circular orbit (`v_r_GP == 0`): identically `1.0` (zero orbital distortion).
/// - For radial infall (`v_r_GP < 0`): vanishes smoothly as `(1 - r_s / r) -> 0` at `r -> r_s+`,
///   causing distant observers to watch infalling probes freeze on the Event Horizon while reddening.
#[inline]
pub fn gp_dt_over_schwarzschild_dt(r_m: f64, r_s: f64, v_r_gp: f64, c: f64) -> f64 {
    if r_s <= 1e-6 || c <= 1.0 || r_m <= 1e-6 {
        return 1.0;
    }
    let f = 1.0 - r_s / r_m;
    if f <= 1e-6 {
        return 1e-6;
    }
    let denom = (f - (r_s / r_m).sqrt() * (v_r_gp / c)).max(1e-6);
    (f / denom).clamp(1e-6, 4.0)
}

/// Converts a local inertial 4-velocity spatial vector `u_loc = γ_loc * v_loc` into local 3-velocity `v_loc` (`|v_loc| < c`).
#[inline]
pub fn u_loc_to_v_loc(u_loc: DVec3, c: f64) -> DVec3 {
    let u2 = u_loc.length_squared();
    if u2 <= 1e-24 || c <= 1.0 {
        return DVec3::ZERO;
    }
    let inv_gamma = 1.0 / (1.0 + u2 / (c * c)).sqrt();
    u_loc * inv_gamma
}

/// Converts local rapidity `ζ_loc` into local proper 4-velocity spatial vector `u_loc = c * sinh(‖ζ_loc‖) * ζ̂_loc`.
#[inline]
pub fn rapidity_to_u_loc(rapidity: DVec3, c: f64) -> DVec3 {
    let mag = rapidity.length();
    if mag <= 1e-12 || c <= 1.0 {
        return DVec3::ZERO;
    }
    (rapidity / mag) * (c * mag.sinh())
}

/// Converts local proper 4-velocity spatial vector `u_loc` into local rapidity `ζ_loc = asinh(‖u_loc‖ / c) * û_loc`.
#[inline]
pub fn u_loc_to_rapidity(u_loc: DVec3, c: f64) -> DVec3 {
    let mag = u_loc.length();
    if mag <= 1e-12 || c <= 1.0 {
        return DVec3::ZERO;
    }
    (u_loc / mag) * (mag / c).asinh()
}

/// Smoothly maps a Gullstrand–Painlevé river velocity vector into a strictly subluminal
/// boost velocity (`< 0.995 c`) for 3D Lorentz rapidity composition:
/// - Exact identity (`v_river_eff == v_river`) everywhere `|v_river| <= 0.95 c` (`r >= 1.11 r_s`),
///   so static hovering cancels to exact `0.00 m/s` and entry/exit at `100 r_s` is seamless.
/// - C1-smooth `tanh` saturation from `0.95 c` toward `0.995 c` right at and inside `r <= r_s`
///   so crossing the horizon has ZERO discontinuity and NEVER snaps aberration/Doppler.
#[inline]
pub fn gp_smooth_subluminal_river_vel(v_river: DVec3, c: f64) -> DVec3 {
    if c <= 1.0 {
        return DVec3::ZERO;
    }
    let speed = v_river.length();
    if speed <= 1e-12 {
        return DVec3::ZERO;
    }
    let raw_beta = speed / c;
    let knee = 0.99;
    if raw_beta <= knee {
        return v_river;
    }
    let ceiling = 0.9995;
    let span = ceiling - knee;
    let eff_beta = knee + span * ((raw_beta - knee) / span).tanh();
    v_river * ((eff_beta * c) / speed)
}

/// Composes a Gullstrand–Painlevé local raindrop-frame rapidity `ζ_loc` with the spacetime
/// river velocity `v_river` (and parent body velocity `body_vel`) via exact 3D Lorentz boost
/// composition (`ζ_obs = ζ_loc ⊕ v_river_eff ⊕ body_vel`):
/// - Strictly `< c` ALWAYS (never spikes to fake `γ = 205×` when Galilean `v_loc + v_river`
///   crosses `c` at `r = 22 r_s`, and never snaps suddenly down to `ζ_loc`).
/// - Cancels identically to `0` for a static hovering observer outside the horizon (`v_loc = -v_river`).
/// - Remains smoothly `[CLOSING]` across and inside `r < r_s` with zero discontinuity.
pub fn gp_compose_observed_rapidity(
    gp_local_rapidity: DVec3,
    v_river: DVec3,
    body_vel: DVec3,
    c: f64,
) -> DVec3 {
    if c <= 1.0 {
        return gp_local_rapidity;
    }
    let v_river_eff = gp_smooth_subluminal_river_vel(v_river, c);
    let rap_with_river = if v_river_eff.length_squared() > 1e-12 {
        let neg_river_rap = -rapidity_from_velocity(v_river_eff, c);
        compose_relative_lorentz_frame(gp_local_rapidity, neg_river_rap).rel_rapidity_obs
    } else {
        gp_local_rapidity
    };
    if body_vel.length_squared() > 1e-12 {
        let neg_body_rap = -rapidity_from_velocity(subluminal_body_velocity(body_vel, c), c);
        compose_relative_lorentz_frame(rap_with_river, neg_body_rap).rel_rapidity_obs
    } else {
        rap_with_river
    }
}

/// Exact Lorentz inverse of [`gp_compose_observed_rapidity`]: converts an external observed
/// universal rapidity (`rel_state.rapidity`) into the local Gullstrand-Painleve raindrop-frame
/// rapidity (`gp_local_rapidity`) on strong-field entry (`r < 100 r_s`) with zero velocity or
/// Lorentz-factor discontinuity at any relativistic speed.
pub fn gp_decompose_observed_rapidity(
    obs_rapidity: DVec3,
    v_river: DVec3,
    body_vel: DVec3,
    c: f64,
) -> DVec3 {
    if c <= 1.0 {
        return obs_rapidity;
    }
    let rap_rel_body = if body_vel.length_squared() > 1e-12 {
        let body_rap = rapidity_from_velocity(subluminal_body_velocity(body_vel, c), c);
        compose_relative_lorentz_frame(obs_rapidity, body_rap).rel_rapidity_obs
    } else {
        obs_rapidity
    };
    let v_river_eff = gp_smooth_subluminal_river_vel(v_river, c);
    if v_river_eff.length_squared() > 1e-12 {
        let river_rap = rapidity_from_velocity(v_river_eff, c);
        compose_relative_lorentz_frame(rap_rel_body, river_rap).rel_rapidity_obs
    } else {
        rap_rel_body
    }
}

/// Adaptive 4th-order Runge–Kutta (RK4) Gullstrand–Painlevé / Kerr-Schild geodesic integrator
/// Exact local 4-velocity rate `du_loc / dT` induced by a finite proper acceleration `a_prop`
/// (in `m/s²`) in Gullstrand–Painlevé time `T`:
///
///   (du_loc / dT)_thrust = a_∥ + a_⊥ / γ_loc
///
/// Completely singularity-free for all finite `u_loc ∈ ℝ³` (`γ_loc = sqrt(1 + |u_loc|²/c²) ≥ 1`).
#[inline]
pub fn gp_proper_accel_to_du_dt(u_loc: DVec3, a_prop: DVec3, c: f64) -> DVec3 {
    if a_prop.length_squared() <= 1e-24 {
        return DVec3::ZERO;
    }
    let u2 = u_loc.length_squared();
    let inv_gamma = 1.0 / (1.0 + u2 / (c * c).max(1.0)).sqrt();
    if u2 <= 1e-18 {
        return a_prop;
    }
    let u_hat = u_loc / u2.sqrt();
    let a_par = u_hat * a_prop.dot(u_hat);
    let a_perp = a_prop - a_par;
    a_par + a_perp * inv_gamma
}

/// 4th-order Runge–Kutta integrator for exact Gullstrand–Painlevé / Kerr–Schild geodesics
/// operating on body-relative 106-bit coordinates `(rel_hi, rel_lo)` and local raindrop-frame
/// 4-velocity `u_loc = γ_loc * v_loc` over GP time step `dt_gp`.
///
/// Returns `(new_rel_hi, new_rel_lo, new_u_loc, hit_singularity_core)`.
#[allow(clippy::too_many_arguments)]
pub fn gp_step_rk4(
    rel_hi: DVec3,
    rel_lo: DVec3,
    u_loc: DVec3,
    r_s: f64,
    kerr_spin: f64,
    spin_axis: DVec3,
    c: f64,
    dt_gp: f64,
    substeps: usize,
    enforce_core_floor: bool,
) -> (DVec3, DVec3, DVec3, bool) {
    gp_step_rk4_with_proper_accel(
        rel_hi,
        rel_lo,
        u_loc,
        DVec3::ZERO,
        r_s,
        kerr_spin,
        spin_axis,
        c,
        dt_gp,
        substeps,
        enforce_core_floor,
    )
}

/// 4th-order Runge–Kutta integrator for exact Gullstrand–Painlevé / Kerr–Schild trajectories
/// under continuous proper acceleration `proper_accel_world` (e.g. saturated `[X]` dampers near
/// or inside an Event Horizon). Completely free of coordinate singularities for all `r > 0`.
#[allow(clippy::too_many_arguments)]
pub fn gp_step_rk4_with_proper_accel(
    mut rel_hi: DVec3,
    mut rel_lo: DVec3,
    mut u_loc: DVec3,
    proper_accel_world: DVec3,
    r_s: f64,
    kerr_spin: f64,
    spin_axis: DVec3,
    c: f64,
    dt_gp: f64,
    substeps: usize,
    enforce_core_floor: bool,
) -> (DVec3, DVec3, DVec3, bool) {
    if dt_gp <= 0.0 || r_s <= 1e-6 || c <= 1.0 {
        return (rel_hi, rel_lo, u_loc, false);
    }
    let n = substeps.clamp(1, 2048);
    let h = dt_gp / (n as f64);
    let core_r = (r_s * GP_CORE_CUTOFF_RS).max(1_000.0);
    let mut hit_core = false;

    for _ in 0..n {
        let r0 = rel_hi + rel_lo;
        if enforce_core_floor && r0.length() <= core_r {
            hit_core = true;
            let n_out = if r0.length_squared() > 1e-6 {
                r0.normalize()
            } else {
                DVec3::Y
            };
            rel_hi = n_out * core_r;
            rel_lo = DVec3::ZERO;
            u_loc = DVec3::ZERO;
            break;
        }

        // RK4 stage 1
        let k1_r = u_loc_to_v_loc(u_loc, c) + gp_river_velocity(r0, r_s, kerr_spin, spin_axis, c);
        let k1_u = gp_geodesic_u_accel(r0, u_loc, r_s, kerr_spin, spin_axis, c)
            + gp_proper_accel_to_du_dt(u_loc, proper_accel_world, c);

        // RK4 stage 2
        let r2 = r0 + k1_r * (0.5 * h);
        let u2 = u_loc + k1_u * (0.5 * h);
        let k2_r = u_loc_to_v_loc(u2, c) + gp_river_velocity(r2, r_s, kerr_spin, spin_axis, c);
        let k2_u = gp_geodesic_u_accel(r2, u2, r_s, kerr_spin, spin_axis, c)
            + gp_proper_accel_to_du_dt(u2, proper_accel_world, c);

        // RK4 stage 3
        let r3 = r0 + k2_r * (0.5 * h);
        let u3 = u_loc + k2_u * (0.5 * h);
        let k3_r = u_loc_to_v_loc(u3, c) + gp_river_velocity(r3, r_s, kerr_spin, spin_axis, c);
        let k3_u = gp_geodesic_u_accel(r3, u3, r_s, kerr_spin, spin_axis, c)
            + gp_proper_accel_to_du_dt(u3, proper_accel_world, c);

        // RK4 stage 4
        let r4 = r0 + k3_r * h;
        let u4 = u_loc + k3_u * h;
        let k4_r = u_loc_to_v_loc(u4, c) + gp_river_velocity(r4, r_s, kerr_spin, spin_axis, c);
        let k4_u = gp_geodesic_u_accel(r4, u4, r_s, kerr_spin, spin_axis, c)
            + gp_proper_accel_to_du_dt(u4, proper_accel_world, c);

        let dr = (k1_r + k2_r * 2.0 + k3_r * 2.0 + k4_r) * (h / 6.0);
        let du = (k1_u + k2_u * 2.0 + k3_u * 2.0 + k4_u) * (h / 6.0);

        crate::coords::add_compensated_dvec3(&mut rel_hi, &mut rel_lo, dr);
        u_loc += du;

        let r_after = rel_hi + rel_lo;
        if enforce_core_floor && r_after.length() <= core_r {
            hit_core = true;
            let n_out = if r_after.length_squared() > 1e-6 {
                r_after.normalize()
            } else {
                DVec3::Y
            };
            rel_hi = n_out * core_r;
            rel_lo = DVec3::ZERO;
            u_loc = DVec3::ZERO;
            break;
        }
    }

    (rel_hi, rel_lo, u_loc, hit_core)
}

/// Calculates relativistic light aberration for an incoming direction vector.
/// Given an un-aberrated unit direction `dir_to_source` (from observer towards light source),
/// and observer's velocity vector `beta_vec` (where beta = ||v||/c < 1.0),
/// returns the observed unit direction vector in the moving frame.
#[allow(dead_code)]
pub fn aberrate_direction(dir_to_source: Vec3, beta_vec: Vec3) -> Vec3 {
    let beta_sq = beta_vec.length_squared() as f64;
    if beta_sq < 1e-10 {
        return dir_to_source;
    }
    let beta = beta_sq.sqrt().min(0.999999);
    let dir = dir_to_source.as_dvec3().normalize();
    let beta_hat = beta_vec.as_dvec3() / beta;
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();

    let cos_theta = dir.dot(beta_hat).clamp(-1.0, 1.0);
    let n_par = beta_hat * cos_theta;
    let n_perp = dir - n_par;

    // Standard relativistic aberration formula with 64-bit numerical stability:
    let denom = (1.0 + beta * cos_theta).max(1e-12);
    let aberrated = (n_par + beta_hat * beta + n_perp * (1.0 / gamma)) / denom;
    aberrated.normalize().as_vec3()
}

/// Analytical relativistic aberration using rapidity half-angle formulation:
/// tan(theta'/2) = exp(-||zeta||) * tan(theta/2)
///
/// Uses the exact vector half-angle identity `tan(theta/2) = |dir - beta_hat| / |dir + beta_hat|`
/// instead of `acos(cos_theta)`, preserving full 53-bit `f64` precision near both theta = 0 and
/// theta = pi (even for targets light-years behind the ship at extreme Lorentz factors).
pub fn aberrate_direction_from_rapidity(dir_to_source: DVec3, rapidity: DVec3) -> DVec3 {
    let zeta = rapidity.length();
    if zeta < 1e-12 {
        return dir_to_source.normalize_or_zero();
    }

    let beta_hat = rapidity / zeta;
    let dir = dir_to_source.normalize_or_zero();
    if dir.length_squared() < 1e-12 {
        return beta_hat;
    }

    let diff = dir - beta_hat;
    let sum = dir + beta_hat;
    let diff_len = diff.length();
    let sum_len = sum.length();

    if diff_len < 1e-14 {
        return beta_hat;
    }
    if sum_len < 1e-14 {
        return -beta_hat;
    }

    // Exact cancellation-free half-angle tangent: tan(theta/2) = |dir - beta_hat| / |dir + beta_hat|
    let tan_half_theta = diff_len / sum_len;
    let exp_minus_zeta = (-zeta).exp();
    let tan_half_prime = exp_minus_zeta * tan_half_theta;
    let theta_prime = 2.0 * tan_half_prime.atan();

    // Stable perpendicular component: project from `sum` when aft (cos < 0) or `diff` when forward (cos >= 0)
    // to eliminate catastrophic cancellation near both poles.
    let base_vec = if dir.dot(beta_hat) >= 0.0 { diff } else { sum };
    let n_perp = base_vec - beta_hat * base_vec.dot(beta_hat);
    let len_perp = n_perp.length();
    let u_perp = if len_perp > 1e-15 {
        n_perp / len_perp
    } else {
        DVec3::ZERO
    };

    (beta_hat * theta_prime.cos() + u_perp * theta_prime.sin()).normalize()
}

/// Exact inverse relativistic aberration (observed camera screen ray -> rest-frame photon direction):
/// Uses the cancellation-free half-angle inverse `theta = 2 * atan2(tan(theta'/2), exp(-zeta))`
/// so `unaberrate_direction_from_rapidity(aberrate_direction_from_rapidity(d, r), r) == d`
/// down to `< 1e-12` even at `gamma > 30,000`.
#[allow(dead_code)]
pub fn unaberrate_direction_from_rapidity(obs_dir: DVec3, rapidity: DVec3) -> DVec3 {
    let zeta = rapidity.length();
    if zeta < 1e-12 {
        return obs_dir.normalize_or_zero();
    }

    let beta_hat = rapidity / zeta;
    let dir = obs_dir.normalize_or_zero();
    if dir.length_squared() < 1e-12 {
        return beta_hat;
    }

    let diff = dir - beta_hat;
    let sum = dir + beta_hat;
    let diff_len = diff.length();
    let sum_len = sum.length();

    if diff_len < 1e-14 {
        return beta_hat;
    }
    if sum_len < 1e-14 {
        return -beta_hat;
    }

    let tan_half_prime = diff_len / sum_len;
    let exp_minus_zeta = (-zeta).exp();
    let theta = 2.0 * tan_half_prime.atan2(exp_minus_zeta);

    let base_vec = if dir.dot(beta_hat) >= 0.0 { diff } else { sum };
    let n_perp = base_vec - beta_hat * base_vec.dot(beta_hat);
    let len_perp = n_perp.length();
    let u_perp = if len_perp > 1e-15 {
        n_perp / len_perp
    } else {
        DVec3::ZERO
    };

    (beta_hat * theta.cos() + u_perp * theta.sin()).normalize()
}

/// Exact Schwarzschild General Relativity gravitational frequency shift factor:
/// `D_grav = ν_obs / ν_emit = sqrt((1 - r_s / r_emit) / (1 - r_s / r_obs))`.
/// - Distant observer looking at a neutron star / black hole disk: `D_grav < 1.0` (redshift).
/// - Observer deep in a gravity well looking out at distant stars: `D_grav > 1.0` (blueshift).
#[allow(dead_code)]
pub fn gravitational_redshift_factor(r_obs: f64, r_emit: f64, r_s: f64) -> f64 {
    if r_s <= 0.0 {
        return 1.0;
    }
    let g_emit = (1.0 - r_s / r_emit.max(r_s * 1.000_001)).max(1e-12);
    let g_obs = (1.0 - r_s / r_obs.max(r_s * 1.000_001)).max(1e-12);
    (g_emit / g_obs).sqrt()
}

/// Precision-safe analytical Ray-Sphere intersection (Hearn-Baker / Haines discriminant):
/// avoids `b^2 - c` catastrophic cancellation at astronomical distances (`dist >> radius`).
/// Returns `Some((t_near, t_far))` when the forward ray hits the sphere (`t_far >= 0.0`).
#[allow(dead_code)]
pub fn intersect_ray_sphere(
    ray_origin: DVec3,
    ray_dir: DVec3,
    sphere_center: DVec3,
    radius: f64,
) -> Option<(f64, f64)> {
    let dir = ray_dir.normalize_or_zero();
    if dir.length_squared() < 0.5 || radius <= 0.0 {
        return None;
    }
    let oc = sphere_center - ray_origin;
    let t_ca = oc.dot(dir);
    let perp = oc - dir * t_ca;
    let d2 = perp.length_squared();
    let r2 = radius * radius;
    if d2 > r2 {
        return None;
    }
    let t_hc = (r2 - d2).max(0.0).sqrt();
    let t_near = t_ca - t_hc;
    let t_far = t_ca + t_hc;
    if t_far < 0.0 {
        return None;
    }
    Some((t_near, t_far))
}

/// Computes the exact apparent visual radius of a spherical celestial body under relativistic aberration:
/// In Special Relativity, Penrose (1959) proved that the apparent boundary of a moving sphere
/// remains an exact circle under any Lorentz transformation.
/// 
/// The rest angular half-angle of the sphere is: sin(alpha) = R / d.
/// Under relativistic aberration, the angular boundary rays transform via:
///     tan(alpha' / 2) = M * tan(alpha / 2)
/// where M = 1 / [gamma * (1 + beta_vec . dir)].
/// - Approaching (beta_vec . dir > 0): M = exp(-zeta) < 1, shrinking the visual radius
///   in exact proportion to the orbital aberration cone compression (preventing planet collisions).
/// - Receding (beta_vec . dir < 0): M = exp(+zeta) > 1, expanding the apparent angular radius
///   across the sky so the star takes up the visual field in deep-red Doppler shift.
/// 
/// The resulting visual radius is: R_visual = d * sin(alpha').
/// For camera safety, alpha' is capped at 85 degrees (sin <= 0.996), guaranteeing that the
/// sphere fills the entire screen without its 3D mesh ever crossing or engulfing the camera.
pub fn penrose_apparent_angular_radius(
    physical_radius: f64,
    distance: f64,
    dir_to_source: DVec3,
    beta_vec: DVec3,
    gamma: f64,
) -> f64 {
    if distance <= physical_radius || distance < 1.0 {
        return physical_radius;
    }

    let beta_sq = beta_vec.length_squared();
    let sin_alpha = (physical_radius / distance).clamp(0.0, 1.0);
    let cos_alpha = (1.0 - sin_alpha * sin_alpha).sqrt();
    let tan_half_alpha = sin_alpha / (1.0 + cos_alpha);

    if beta_sq < 1e-12 {
        return physical_radius;
    }

    let dir = dir_to_source.normalize_or_zero();
    let beta_dot_dir = beta_vec.dot(dir);
    let denom = gamma * (1.0 + beta_dot_dir);
    if denom <= 1e-12 {
        return physical_radius;
    }

    let m = 1.0 / denom;
    let tan_half_prime = m * tan_half_alpha;
    let alpha_prime = 2.0 * tan_half_prime.atan();

    let clamped_alpha_prime = alpha_prime.clamp(0.0001, std::f64::consts::FRAC_PI_2);
    let sin_alpha_prime = clamped_alpha_prime.sin();

    let visual_radius = distance * sin_alpha_prime;

    if m <= 1.0 {
        // Approaching/transverse: contract visual radius smoothly to match aberration cone
        // and eliminate visual collisions between orbiting planets and the central star.
        visual_radius.clamp(physical_radius * 0.005, physical_radius)
    } else {
        // Receding (aft): soft-knee relativistic optical expansion up to 3.5x physical size.
        // Uses hyperbolic tangent asymptotic saturation so that expansion remains smooth (C^inf)
        // without any sudden stalling or freezing, while preserving a safe 20km+ orbital clearance
        // to Terra and never crossing the camera plane.
        let delta_r = (visual_radius - physical_radius).max(0.0);
        let max_expansion_headroom = physical_radius * 2.5; // Up to 3.5x total radius
        let smooth_expansion = max_expansion_headroom * (delta_r / max_expansion_headroom).tanh();
        let expanded_radius = physical_radius + smooth_expansion;

        // Camera clearance: ensure sphere front surface remains at least 10% of distance away
        let camera_clearance_limit = distance * 0.90;
        expanded_radius.clamp(physical_radius, camera_clearance_limit.max(physical_radius))
    }
}

/// Computes the exact apparent Penrose (1959) circular bounding cone `(center_dir, half_angle_rad)`
/// of a sphere of `physical_radius` at rest-frame distance `distance` along unit vector `dir_to_source`,
/// as seen by an observer moving with rapidity vector `rapidity`.
///
/// Unlike an approximate single-ray center aberration, this transforms BOTH extreme limb rays
/// `theta_1 = theta_c - alpha` and `theta_2 = theta_c + alpha` via the exact singularity-free
/// rapidity half-angle mapping `theta' = 2 * atan2(exp(-zeta) * sin(theta/2), cos(theta/2))`,
/// which remains continuous and exact across the forward apex (`theta = 0`), transverse (`90 deg`),
/// and rear antapex (`180 deg`).
///
/// Used by per-pixel relativistic ray-traced bodies (Terra, planets, moons) to size and
/// aim the proxy bounding sphere so ZERO limb pixels are clipped at any altitude, angle, or gamma.
/// Computes the cancellation-free rest-frame center offset `c_pre_wigner - pole_f64` (in exact `f64`)
/// relative to the nearest boost axis pole (`±beta_hat_f64`) for high-gamma far-field raytracing.
///
/// Using the exact 53-bit `f64` boost pole prevents 1-ULP `f32` quantization sawtooth jitter in
/// `rapidity.as_vec3()` from being amplified by `gamma * optical_zoom` into visible left-right
/// vibration while keeping all 24 bits of `f32` mantissa intact in `delta_c` (sub-10 m accuracy
/// at `5+ AU` and `gamma > 10^5`).
///
/// Returns `Vec4::ZERO` (`w == 0.0`, disabled) when aberration is off, rapidity is modest, or
/// the body center is far from both boost poles.
pub fn compute_boost_pole_delta(
    c_unit_rest: DVec3,
    wigner_rot: DQuat,
    rel_rapidity: DVec3,
    aberration_enabled: bool,
) -> Vec4 {
    if !aberration_enabled {
        return Vec4::ZERO;
    }
    let zeta = rel_rapidity.length();
    if zeta < 0.5 {
        return Vec4::ZERO;
    }
    let beta_hat_f64 = rel_rapidity / zeta;
    let c_pre = (wigner_rot.inverse() * c_unit_rest).normalize_or_zero();
    if c_pre.length_squared() < 0.5 {
        return Vec4::ZERO;
    }
    let pole_sign = if c_pre.dot(beta_hat_f64) >= 0.0 {
        1.0_f64
    } else {
        -1.0_f64
    };
    let pole_f64 = beta_hat_f64 * pole_sign;
    let delta_c = c_pre - pole_f64;
    // Active within ~29 deg of either boost pole (where high-gamma aberration magnifies/compresses cones)
    if delta_c.length_squared() < 0.25 {
        Vec4::new(
            delta_c.x as f32,
            delta_c.y as f32,
            delta_c.z as f32,
            pole_sign as f32,
        )
    } else {
        Vec4::ZERO
    }
}

pub fn exact_penrose_bounding_cone(
    physical_radius: f64,
    distance: f64,
    dir_to_source: DVec3,
    rapidity: DVec3,
) -> (DVec3, f64) {
    let c_hat = dir_to_source.normalize_or_zero();
    if c_hat.length_squared() < 1e-12 {
        return (DVec3::NEG_Z, std::f64::consts::FRAC_PI_2);
    }
    if distance <= physical_radius || distance < 1.0 {
        let obs_c = aberrate_direction_from_rapidity(c_hat, rapidity);
        return (obs_c, std::f64::consts::FRAC_PI_2);
    }

    let alpha = (physical_radius / distance).clamp(0.0, 1.0).asin();
    let zeta = rapidity.length();
    if zeta < 1e-12 {
        return (c_hat, alpha);
    }

    let beta_hat = rapidity / zeta;
    let cos_c = c_hat.dot(beta_hat).clamp(-1.0, 1.0);
    let perp = c_hat - beta_hat * cos_c;
    let sin_c = perp.length();
    let theta_c = sin_c.atan2(cos_c); // exact in [0, pi]

    let exp_minus_zeta = (-zeta).exp();
    let aberrate_signed_angle = |theta: f64| -> f64 {
        let half = theta * 0.5;
        2.0 * (exp_minus_zeta * half.sin()).atan2(half.cos())
    };

    let theta_1_prime = aberrate_signed_angle(theta_c - alpha);
    let theta_2_prime = aberrate_signed_angle(theta_c + alpha);

    let theta_mid_prime = 0.5 * (theta_1_prime + theta_2_prime);
    let alpha_prime = (0.5 * (theta_2_prime - theta_1_prime))
        .abs()
        .clamp(1e-7, std::f64::consts::PI);

    let penrose_dir = if sin_c > 1e-12 {
        let u_perp = perp / sin_c;
        (beta_hat * theta_mid_prime.cos() + u_perp * theta_mid_prime.sin()).normalize()
    } else if cos_c >= 0.0 {
        beta_hat
    } else {
        -beta_hat
    };

    (penrose_dir, alpha_prime)
}

/// Exact 3D Special Relativity decomposition of the composite Lorentz transformation between an
/// observer moving with rapidity `ship_rapidity` (`S1`) and a target body/ship moving with rapidity
/// `body_rapidity` (`S2`), both measured in the universal inertial frame `S0`:
///
///   `L(-body_rapidity) * L(ship_rapidity) = R_wigner * L(rel_rapidity_obs)`
///
/// Valid across ALL velocities from `0` to `0.999999999999 c` (`gamma > 10^12`) with zero
/// catastrophic subtraction cancellation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeLorentzFrame {
    /// Exact observer-frame relative rapidity vector (`u_rel_obs = -u_{body in obs}`):
    /// drives exact relativistic aberration & Doppler in the observer's camera frame for any `v1, v2 < c`.
    pub rel_rapidity_obs: DVec3,
    /// Exact target-frame relative rapidity vector (`u_rel_body = +u_{obs in body} = R_wigner * rel_rapidity_obs`):
    /// direction & rapidity of the observer expressed in the target's proper rest-frame axes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub rel_rapidity_body: DVec3,
    /// Exact Lorentz-invariant relative Lorentz factor `gamma_rel = u_ship · u_body >= 1.0`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub rel_gamma: f64,
    /// Exact Thomas–Wigner spatial rotation mapping observer-frame un-aberrated spatial vectors into
    /// the target's rest-frame spatial axes (`DQuat::IDENTITY` for collinear boosts).
    #[cfg_attr(not(test), allow(dead_code))]
    pub wigner_rotation: DQuat,
}

/// Computes the exact, cancellation-free 3D Lorentz boost composition and Thomas–Wigner rotation
/// between an observer boost `ship_rapidity` and a target boost `body_rapidity`.
///
/// Uses the strictly non-negative hyperbolic half-angle identities:
///   `gamma_rel = cosh(z1 - z2) + 2 * sinh(z1) * sinh(z2) * sin²(theta / 2)`
///   `u_rel_obs_par = sinh(z1 - z2) + 2 * cosh(z1) * sinh(z2) * sin²(theta / 2)`
///   `u_rel_obs_perp = -sinh(z2) * (n2 - (n2 · n1) * n1)`
/// and the exact Rhodes–Semon / Ungar half-angle Wigner rotation:
///   `tan(omega_W / 2) = tanh(z1/2) * tanh(z2/2) * sin(theta) / (1 - tanh(z1/2) * tanh(z2/2) * cos(theta))`
/// so both collinear (`theta = 0, pi`) and extreme `gamma > 10^11` regimes remain accurate to machine epsilon.
pub fn compose_relative_lorentz_frame(
    ship_rapidity: DVec3,
    body_rapidity: DVec3,
) -> RelativeLorentzFrame {
    let z1 = ship_rapidity.length();
    let z2 = body_rapidity.length();

    if z2 < 1e-14 {
        return RelativeLorentzFrame {
            rel_rapidity_obs: ship_rapidity,
            rel_rapidity_body: ship_rapidity,
            rel_gamma: z1.cosh(),
            wigner_rotation: DQuat::IDENTITY,
        };
    }
    if z1 < 1e-14 {
        return RelativeLorentzFrame {
            rel_rapidity_obs: -body_rapidity,
            rel_rapidity_body: -body_rapidity,
            rel_gamma: z2.cosh(),
            wigner_rotation: DQuat::IDENTITY,
        };
    }

    let n1 = ship_rapidity / z1;
    let n2 = body_rapidity / z2;
    let diff_n = n1 - n2;
    let sin2_half = (0.25 * diff_n.length_squared()).clamp(0.0, 1.0);
    let cos_theta = (1.0 - 2.0 * sin2_half).clamp(-1.0, 1.0);
    let cross_12 = n1.cross(n2);
    let sin_theta = cross_12.length();

    // Exact overflow-safe Wigner rotation quaternion `R_wigner` (uses bounded `tanh(z/2) in [0, 1)`)
    let wigner_rotation = if sin_theta > 1e-14 {
        let th1 = (0.5 * z1).tanh();
        let th2 = (0.5 * z2).tanh();
        let prod = th1 * th2;
        let num = prod * sin_theta;
        // Cancellation-free denominator `1 - prod * cos(theta) = (1 - prod) + 2 * prod * sin²(theta/2) > 0`
        let den = (1.0 - prod) + 2.0 * prod * sin2_half;
        let omega = 2.0 * num.atan2(den);
        let axis = cross_12 / sin_theta;
        // Maps observer-frame un-aberrated vectors into target's rest-frame axes (`R_wigner * u_obs = u_body`)
        DQuat::from_axis_angle(axis, -omega).normalize()
    } else {
        DQuat::IDENTITY
    };

    // Extreme overflow guard only if `z1 + z2 > 650` (`gamma1 * gamma2 > 1e282`)
    if z1 + z2 > 650.0 {
        let dz = z1 - z2;
        let (rel_zeta, rel_dir_obs, rel_dir_body) = if sin2_half > 1e-15 {
            let z_rel = (z1 + z2 + sin2_half.ln()).max(dz.abs());
            (z_rel, n1, -n2)
        } else if dz >= 0.0 {
            (dz, n1, n1)
        } else {
            (-dz, -n1, -n1)
        };
        return RelativeLorentzFrame {
            rel_rapidity_obs: rel_dir_obs * rel_zeta,
            rel_rapidity_body: rel_dir_body * rel_zeta,
            rel_gamma: rel_zeta.min(700.0).cosh(),
            wigner_rotation,
        };
    }

    let dz = z1 - z2;
    let sh1 = z1.sinh();
    let ch1 = z1.cosh();
    let sh2 = z2.sinh();
    let ch2 = z2.cosh();

    // 1. Exact cancellation-free relative Lorentz factor `gamma_rel = u_ship · u_body >= 1.0`
    let rel_gamma = dz.cosh() + 2.0 * sh1 * sh2 * sin2_half;

    // 2. Observer-frame relative proper velocity `u_rel_obs = -u_{body in obs}`
    let u_obs_par = dz.sinh() + 2.0 * ch1 * sh2 * sin2_half;
    let n2_perp_n1 = n2 - n1 * cos_theta;
    let u_rel_obs = n1 * u_obs_par - n2_perp_n1 * sh2;

    // 3. Target-frame relative proper velocity `u_rel_body = +u_{obs in body}`
    let u_body_par = dz.sinh() - 2.0 * ch2 * sh1 * sin2_half;
    let n1_perp_n2 = n1 - n2 * cos_theta;
    let u_rel_body = n2 * u_body_par + n1_perp_n2 * sh1;

    let u_obs_mag = u_rel_obs.length();
    if u_obs_mag < 1e-15 {
        return RelativeLorentzFrame {
            rel_rapidity_obs: DVec3::ZERO,
            rel_rapidity_body: DVec3::ZERO,
            rel_gamma: 1.0,
            wigner_rotation: DQuat::IDENTITY,
        };
    }

    let rel_zeta = u_obs_mag.asinh();
    let u_body_mag = u_rel_body.length().max(1e-15);

    RelativeLorentzFrame {
        rel_rapidity_obs: (u_rel_obs / u_obs_mag) * rel_zeta,
        rel_rapidity_body: (u_rel_body / u_body_mag) * rel_zeta,
        rel_gamma,
        wigner_rotation,
    }
}

/// Computes the exact observer-frame relative rapidity for relativistic aberration and Doppler
/// using full 3D Lorentz boost composition (`compose_relative_lorentz_frame`).
///
/// Exact for ANY combination of observer and target speeds (`0 <= v1, v2 < c`, up to `gamma > 10^12`):
/// - Automatically gives exact zero relative rapidity for comoving observers at ANY speed (sublight or `0.9999c`).
/// - Automatically applies exact Lorentz transverse time dilation at ultra-high `gamma` (e.g., `gamma = 229,042`
///   past Terra's 30 km/s perpendicular orbit tilts the apex by only `~4.3e-10 rad`).
/// - Automatically obeys Einstein 3D relativistic velocity addition when both observer and target move near `c`.
pub fn exact_relative_rapidity(
    ship_rapidity: DVec3,
    _ship_vel: DVec3,
    _ship_beta: f64,
    _ship_gamma: f64,
    body_vel: DVec3,
    c: f64,
) -> DVec3 {
    if body_vel.length_squared() < 1e-12 || c <= 0.0 {
        return ship_rapidity;
    }
    let body_rapidity = rapidity_from_velocity(body_vel, c);
    compose_relative_lorentz_frame(ship_rapidity, body_rapidity).rel_rapidity_obs
}

/// Clamps an arbitrary coordinate 3-velocity to `< 0.995 c` only when a user artificially lowers
/// `c` below a Keplerian planet's orbital speed (`v >= 0.995 c`), leaving all physical subluminal
/// velocities (`0 <= v < 0.995 c`, including fast relativistic ships/probes and Star S2) untouched.
#[inline]
pub fn subluminal_body_velocity(body_vel: DVec3, c: f64) -> DVec3 {
    if c <= 0.0 {
        return DVec3::ZERO;
    }
    let speed = body_vel.length();
    let max_speed = 0.995 * c;
    if speed > max_speed {
        body_vel * (max_speed / speed)
    } else {
        body_vel
    }
}

/// Returns the effective body velocity to include in straight-line light-time aberration.
/// - For an inertially coasting body (`orbit_semi_major_m == None`), straight-line extrapolation
///   `x(t - d/c) = x(t) - v * d/c` holds at all distances (full `body_vel`).
/// - For a gravitationally bound orbiting body (semi-major axis `a`), linear extrapolation holds
///   when `d * (|v| / c) << a` (nearby or comoving, preserving zero aberration when comoving with
///   Terra, Phobos, or Star S2). At interstellar distances (`d * (|v| / c) >> a`, e.g. viewing
///   Star S2 from 26.7 kly where `v * d/c ~ 34 ly >> 970 AU`), the bound star stays inside its
///   orbit at retarded time, so aberration is governed strictly by the observer's own velocity.
#[inline]
pub fn bound_orbit_aberration_velocity(
    body_vel: DVec3,
    dist_m: f64,
    orbit_semi_major_m: Option<f64>,
    c: f64,
) -> DVec3 {
    let Some(a_m) = orbit_semi_major_m else {
        return body_vel;
    };
    if a_m <= 0.0 || c <= 0.0 {
        return body_vel;
    }
    let speed = body_vel.length();
    if speed <= 1e-9 {
        return DVec3::ZERO;
    }
    let linear_shift_m = dist_m * (speed / c);
    let ratio = linear_shift_m / (0.35 * a_m);
    let weight = 1.0 / (1.0 + ratio * ratio);
    body_vel * weight
}

/// Exact, cancellation-free quadratic solution for the retarded light-travel time offset `dt >= 0`
/// (seconds) of a body moving at constant velocity `body_vel` whose instantaneous position relative
/// to the observer at `t_now` is `rel_pos_now = x_body(t_now) - x_obs`:
///
///   `c * dt = ||rel_pos_now - body_vel * dt||`
///
/// Exact for all subluminal velocities `0 <= ||body_vel|| < c` across approaching, abeam, and
/// receding geometries with zero subtraction cancellation.
#[allow(dead_code)]
pub fn solve_retarded_emission_time_offset(
    rel_pos_now: DVec3,
    body_vel: DVec3,
    c: f64,
) -> f64 {
    if c <= 0.0 {
        return 0.0;
    }
    let r0_sq = rel_pos_now.length_squared();
    if r0_sq < 1e-18 {
        return 0.0;
    }
    let v_sub = subluminal_body_velocity(body_vel, c);
    let beta_vec = v_sub / c;
    let beta_sq = beta_vec.length_squared();
    if beta_sq < 1e-16 {
        return r0_sq.sqrt() / c;
    }
    let r_dot_b = rel_pos_now.dot(beta_vec);
    let one_minus_b2 = (1.0 - beta_sq).max(1e-15);
    let disc = (r_dot_b * r_dot_b + one_minus_b2 * r0_sq).max(0.0).sqrt();
    let c_dt = if r_dot_b >= 0.0 {
        // Rationalized positive-sum form avoids `disc - r_dot_b` cancellation when receding
        r0_sq / (disc + r_dot_b).max(1e-18)
    } else {
        (disc - r_dot_b) / one_minus_b2
    };
    c_dt / c
}

/// Solves the exact retarded emission state `(pos_ret, vel_ret, dt_ret)` on an arbitrary curved
/// trajectory (`eval_body(t) -> (pos, vel)`) via 3 safeguarded Newton–Raphson iterations of
/// `f(dt) = ||pos(t_now - dt) - observer_pos|| - c * dt = 0`.
///
/// Converges to `< 1e-12` relative accuracy in 2–3 evaluations (`< 0.001 ms` on CPU in `f64`).
/// Feeding the tangent inertial extrapolation `pos_tangent = pos_ret + vel_ret * dt_ret` and
/// `vel_ret` into `lorentz_boost_offset_to_body_rest_frame` yields exact curved-orbit retarded
/// positioning together with exact per-pixel Lorentz contraction and Terrell–Penrose rotation.
#[allow(dead_code)]
pub fn solve_retarded_kepler_emission_state<F>(
    observer_pos: DVec3,
    t_now: f64,
    c: f64,
    mut eval_body: F,
) -> (DVec3, DVec3, f64)
where
    F: FnMut(f64) -> (DVec3, DVec3),
{
    let (pos_now, vel_now) = eval_body(t_now);
    if c <= 0.0 {
        return (pos_now, vel_now, 0.0);
    }
    let rel_now = pos_now - observer_pos;
    let mut dt = solve_retarded_emission_time_offset(rel_now, vel_now, c);
    let mut pos_ret = pos_now;
    let mut vel_ret = vel_now;

    for _ in 0..3 {
        let (p, v) = eval_body(t_now - dt);
        pos_ret = p;
        vel_ret = v;
        let rel = p - observer_pos;
        let dist = rel.length();
        let f = dist - c * dt;
        if f.abs() <= 1e-9 * dist.max(1.0) {
            break;
        }
        let r_hat = if dist > 1e-12 { rel / dist } else { DVec3::ZERO };
        // df/d(dt) = -(r_hat · v) - c < 0 for all subluminal |v| < c
        let v_sub = subluminal_body_velocity(v, c);
        let df = -(r_hat.dot(v_sub) + c);
        if df.abs() > 1e-6 {
            dt = (dt - f / df).max(0.0);
        }
    }
    (pos_ret, vel_ret, dt)
}

/// Exact Lorentz spatial boost of the simultaneous universal-frame camera offset
/// `offset_univ = x_cam(t_0) - x_body(t_0)` into the rigid body's proper rest frame `S_body`:
///
///   `r_cam,body = offset_univ + (gamma_body - 1) * (offset_univ · v_hat) * v_hat`
///
/// Combined with per-pixel un-aberration + Wigner rotation `d_body = R_W * unaberrate(obs_dir, zeta_rel_obs)`,
/// tracing a rigid mesh/sphere/ellipsoid from `r_cam,body` along `d_body` automatically produces
/// **exact Lorentz length contraction, retarded light-travel time, Terrell–Penrose visual rotation,
/// and apparent superluminal approach** at every pixel with zero extra BVH traversal cost.
///
/// Fast-path: returns `offset_univ` unchanged when `beta_body < 1e-4` (`gamma_body - 1 < 5e-9`).
#[inline]
pub fn lorentz_boost_offset_to_body_rest_frame(
    offset_univ: DVec3,
    body_vel: DVec3,
    c: f64,
) -> DVec3 {
    if c <= 0.0 {
        return offset_univ;
    }
    let v_sub = subluminal_body_velocity(body_vel, c);
    let speed = v_sub.length();
    let beta = speed / c;
    if beta < 1e-4 {
        return offset_univ;
    }
    let v_hat = v_sub / speed;
    let gamma = 1.0 / (1.0 - beta * beta).max(1e-15).sqrt();
    // Cancellation-free `gamma - 1 = gamma * beta^2 / (1 + 1/gamma)`
    let gm1 = (gamma * beta * beta) / (1.0 + 1.0 / gamma);
    let par = offset_univ.dot(v_hat);
    offset_univ + v_hat * (gm1 * par)
}

/// Computes the exact body-rest-frame spatial camera offset `ro_body`, Thomas–Wigner rotation,
/// and effective body boost `(body_beta_vec, body_gamma)` shared identically by
/// `floating_origin_system` and `celestial_optics_system`.
///
/// **Exact Lorentz pairing invariant:**
/// `L(-v_body)` spatial boosting and `R_wigner` rotation are exact mathematical partners
/// (`L(-zeta_2) L(zeta_1) = R_wigner L(rel_rapidity_obs)`). Partially ramping `eff_beta` while
/// keeping full `R_wigner` breaks their exact cancellation and produces an artificial sideways
/// drift that stops abruptly at `rel_beta == beta_body`.
///
/// Therefore:
/// - When `use_full_body_lorentz_frame` is `true` (free-flying dynamic `RelativisticKinematics`
///   entities like relativistic NPC ships & probes): applies **100% full, un-clamped**
///   `lorentz_boost_offset_to_body_rest_frame` paired with full `frame.wigner_rotation`.
/// - When `false` (Keplerian planets/moons/stars whose orbital speeds at real `c` are `<= 1.6e-4 c`
///   and whose landing/orbit altitudes are defined in uncontracted `S_0` even at lowered custom `c`):
///   uses pure `offset_univ` paired with `DQuat::IDENTITY` and exact `frame.rel_rapidity_obs`,
///   guaranteeing `C^inf`-smooth aberration, Terrell–Penrose 3D rotation, and exact `0.00 m` landing.
#[inline]
pub fn body_rest_frame_spatial_offset(
    offset_univ: DVec3,
    body_vel: DVec3,
    use_full_body_lorentz_frame: bool,
    c: f64,
) -> (DVec3, DVec3, f64) {
    if !use_full_body_lorentz_frame || c <= 0.0 {
        return (offset_univ, DVec3::ZERO, 1.0);
    }
    let v_sub = subluminal_body_velocity(body_vel, c);
    let speed = v_sub.length();
    let beta = speed / c;
    if beta < 1e-4 {
        return (offset_univ, DVec3::ZERO, 1.0);
    }
    let beta_vec = v_sub / c;
    let gamma = 1.0 / (1.0 - beta * beta).max(1e-15).sqrt();
    let ro_body = lorentz_boost_offset_to_body_rest_frame(offset_univ, v_sub, c);
    (ro_body, beta_vec, gamma)
}

/// Calculates the relativistic Doppler shift factor D = nu' / nu (legacy f32 helper kept for unit tests;
/// runtime code uses the exact cancellation-free f64 `relativistic_doppler_factor_from_rapidity`).
/// D > 1.0 indicates blueshift (higher frequency, shorter wavelength).
/// D < 1.0 indicates redshift (lower frequency, longer wavelength).
#[cfg(test)]
pub fn relativistic_doppler_factor(dir_to_source: Vec3, beta_vec: Vec3, gamma: f32) -> f32 {
    let beta_sq = beta_vec.length_squared();
    if beta_sq < 1e-8 {
        return 1.0;
    }
    // D = gamma * (1 + beta_vec . dir_to_source)
    let cos_theta = dir_to_source.dot(beta_vec);
    let factor = gamma * (1.0 + cos_theta);
    factor.max(0.001)
}

/// Exact, cancellation-free `f64` relativistic Doppler factor from rest-frame unit direction
/// `dir_to_source` and rapidity vector `rapidity`:
///   D(theta_0) = gamma * (1 + beta * cos(theta_0))
///              = 1 / [gamma * (1 + beta)] + 0.5 * gamma * beta * |dir + beta_hat|^2
///
/// Immune to floating-point catastrophic cancellation even directly behind the ship (theta_0 = 180 deg)
/// at extreme Lorentz factors (gamma > 10^7), eliminating erratic perceived-temperature jumps.
pub fn relativistic_doppler_factor_from_rapidity(dir_to_source: DVec3, rapidity: DVec3) -> f64 {
    let zeta = rapidity.length();
    if zeta < 1e-12 {
        return 1.0;
    }
    let dir = dir_to_source.normalize_or_zero();
    if dir.length_squared() < 1e-12 {
        return 1.0;
    }
    let beta_hat = rapidity / zeta;
    let gamma = zeta.cosh();
    let beta = zeta.tanh();
    let sum = dir + beta_hat;
    let cos_half_sq = 0.25 * sum.length_squared();
    let d_min = 1.0 / (gamma * (1.0 + beta));
    (d_min + 2.0 * gamma * beta * cos_half_sq).max(0.0)
}

/// Computes the Doppler-shifted color for an input RGB color based on the Doppler factor D.
/// Ahead (D > 1.0): Blueshift towards cyan, violet, and high-energy white.
/// Behind (D < 1.0): Physical Redshift into Infrared (The Aft Shadow):
/// 1. D in [0.70, 1.00]: Blue extinguishes, gold/amber transition.
/// 2. D in [0.35, 0.70]: Green extinguishes, shifts to deep scarlet and ruby red.
/// 3. D in [0.15, 0.35]: Red shifts to dark wine / bordeaux as peak radiation leaves visible band.
/// 4. D in [0.03, 0.15]: Fades to dark chocolate brown / faint ember.
/// 5. D < 0.03: Complete infrared extinction into pitch black (invisible).
#[allow(dead_code)]
pub fn doppler_shift_color(color: LinearRgba, doppler: f32) -> LinearRgba {
    if (doppler - 1.0).abs() < 0.005 {
        return color;
    }

    if doppler > 1.0 {
        // Blueshift: red channel attenuates, blue and cyan intensify proportionally
        let t = ((doppler - 1.0) * 0.5).clamp(0.0, 1.0);
        let base_intensity = color.red.max(color.green).max(color.blue);
        let r = color.red * (1.0 - 0.75 * t);
        let g = color.green * (1.0 - 0.25 * t) + base_intensity * 0.3 * t;
        let b = color.blue * (1.0 + 0.8 * t) + base_intensity * 0.5 * t;
        LinearRgba::new(r, g, b, color.alpha)
    } else {
        let d = doppler.clamp(0.0, 1.0);

        // Blue extinguishes monotonically by D = 0.65
        let b = if d > 0.65 {
            color.blue * ((d - 0.65) / 0.35).powi(2)
        } else {
            0.0
        };

        // Green extinguishes monotonically all the way down to D = 0.03
        // Strictly monotonic cubic decay: guarantees that green NEVER increases as redshift deepens,
        // eliminating any discontinuous orange flare-ups.
        let green_factor = if d > 0.03 {
            ((d - 0.03) / 0.97).powf(3.0)
        } else {
            0.0
        };
        let g = color.green * green_factor;

        // Red shifts smoothly:
        // D in [0.40, 1.00]: Red stays at color.red (pure un-amplified red)
        // D in [0.01, 0.40]: Red decays smoothly from 1.0 down to 0.0
        // D <= 0.01: Total infrared extinction into pitch black
        let r = if d > 0.40 {
            color.red
        } else if d > 0.01 {
            let t = (d - 0.01) / 0.39;
            color.red * (t * t * (3.0 - 2.0 * t))
        } else {
            0.0
        };

        LinearRgba::new(r, g, b, color.alpha)
    }
}

/// Computes the relativistic beaming radiance amplification factor I' / I = D^3.
/// Extinguishes smoothly to 0.0 in the aft shadow (infrared extinction).
pub fn relativistic_beaming_factor(doppler: f32) -> f32 {
    let d = doppler.max(0.0);
    (d * d * d).clamp(0.0, 180.0)
}

/// Converts an astrophysical blackbody temperature T (in Kelvin) to a physical LinearRgba color.
///
/// Implements Wien's displacement law (lambda_peak = b / T) and Planckian locus spectral integration:
/// - T <= 300 K: Deep infrared, completely invisible to the human eye (LinearRgba::BLACK).
/// - 300 K < T < 1,800 K: Continuous Wien extinction into the infrared without abrupt cliff edges.
/// - 1,800 K <= T <= 6,600 K: Warm incandescent Planckian locus (deep ruby red -> orange -> solar yellow).
/// - 6,600 K < T <= 40,000 K: Crisp white -> diamond blue-white -> electric cyan (A, B, O spectral classes).
/// - T > 40,000 K: Asymptotic Rayleigh-Jeans limit in the visible spectrum (intense violet-blue).
/// CIE 1931 2° Standard Observer color-matching functions (Wyman, Sloan & Shirley 2013 analytic fit)
/// for wavelength `lambda_nm` in nanometers (matches `assets/shaders/spectral.wgsl::cie1931_xyz`).
pub fn cie1931_xyz_nm(lambda_nm: f32) -> Vec3 {
    let x1 = (lambda_nm - 442.0) * if lambda_nm < 442.0 { 0.0624 } else { 0.0374 };
    let x2 = (lambda_nm - 599.8) * if lambda_nm < 599.8 { 0.0264 } else { 0.0323 };
    let x3 = (lambda_nm - 501.1) * if lambda_nm < 501.1 { 0.0490 } else { 0.0382 };
    let cx = 0.362 * (-0.5 * x1 * x1).exp()
        + 1.056 * (-0.5 * x2 * x2).exp()
        - 0.065 * (-0.5 * x3 * x3).exp();

    let y1 = (lambda_nm - 568.8) * if lambda_nm < 568.8 { 0.0213 } else { 0.0247 };
    let y2 = (lambda_nm - 530.9) * if lambda_nm < 530.9 { 0.0613 } else { 0.0322 };
    let cy = 0.821 * (-0.5 * y1 * y1).exp() + 0.286 * (-0.5 * y2 * y2).exp();

    let z1 = (lambda_nm - 437.0) * if lambda_nm < 437.0 { 0.0845 } else { 0.0278 };
    let z2 = (lambda_nm - 459.0) * if lambda_nm < 459.0 { 0.0385 } else { 0.0725 };
    let cz = 1.217 * (-0.5 * z1 * z1).exp() + 0.681 * (-0.5 * z2 * z2).exp();

    Vec3::new(cx.max(0.0), cy.max(0.0), cz.max(0.0))
}

#[inline]
fn xyz_to_linear_srgb_vec3(xyz: Vec3) -> Vec3 {
    let r = 3.240_454_2 * xyz.x - 1.537_138_5 * xyz.y - 0.498_531_4 * xyz.z;
    let g = -0.969_266_0 * xyz.x + 1.876_010_8 * xyz.y + 0.041_556_0 * xyz.z;
    let b = 0.055_643_4 * xyz.x - 0.204_025_9 * xyz.y + 1.057_225_2 * xyz.z;
    Vec3::new(r.max(0.0), g.max(0.0), b.max(0.0))
}

#[inline]
fn planck_relative_spectrum(lambda_nm: f32, temp_k: f32, x_ref: f32) -> f32 {
    const PLANCK_C2_NM_K: f32 = 14_387_768.8;
    let l_norm = lambda_nm / 550.0;
    let l5 = l_norm * l_norm * l_norm * l_norm * l_norm;
    let x = PLANCK_C2_NM_K / (lambda_nm * temp_k);
    if x < 0.001 {
        return x_ref.exp() / (l5 * x).max(1e-12);
    }
    let dx = x - x_ref;
    if dx > 80.0 {
        return 0.0;
    }
    let inv_ex = (-x.min(80.0)).exp();
    let denom = (1.0 - inv_ex).max(1e-7);
    (-dx).exp() / (l5 * denom)
}

/// True 16-band CIE 1931 Planck blackbody chromaticity in Linear sRGB (matches `spectral.wgsl`).
/// - T <= 300 K: deep infrared, invisible (0, 0, 0).
/// - 300 K < T < 1,800 K: continuous Wien extinction into infrared without cliff edges.
/// - 1,800 K..6,600 K: authentic Planckian ruby red -> amber -> solar white-gold (5,778 K).
/// - > 6,600 K: crisp white -> Rayleigh-Jeans electric blue-white (A/B/O stars & UV blueshift).
pub fn blackbody_temperature_to_linear_rgb(temp_kelvin: f32) -> LinearRgba {
    if temp_kelvin <= 300.0 {
        return LinearRgba::new(0.0, 0.0, 0.0, 1.0);
    }

    const PLANCK_C2_NM_K: f32 = 14_387_768.8;
    const LAMBDA_START_NM: f32 = 380.0;
    const LAMBDA_STEP_NM: f32 = 25.0;
    const LAMBDA_MAX_NM: f32 = 755.0;

    let t_clamped = temp_kelvin.clamp(300.0, 1.0e8);
    let x_ref = PLANCK_C2_NM_K / (LAMBDA_MAX_NM * t_clamped);

    let mut xyz = Vec3::ZERO;
    for i in 0..16 {
        let lambda_nm = LAMBDA_START_NM + (i as f32) * LAMBDA_STEP_NM;
        let radiance = planck_relative_spectrum(lambda_nm, t_clamped, x_ref);
        xyz += cie1931_xyz_nm(lambda_nm) * radiance;
    }

    let rgb = xyz_to_linear_srgb_vec3(xyz);
    let peak = rgb.x.max(rgb.y).max(rgb.z);
    if peak <= 1e-12 {
        return LinearRgba::new(0.0, 0.0, 0.0, 1.0);
    }

    let infrared_fade = if t_clamped < 1800.0 {
        let u = (t_clamped / 1800.0).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    } else {
        1.0
    };

    let norm = rgb / peak * infrared_fade;
    LinearRgba::new(norm.x, norm.y, norm.z, 1.0)
}

/// Precomputed `256 × 1` `Rgba32Float` (`4 KB` VRAM) exact CIE 1931 Planckian
/// Chromaticity + Visible-Band Luminance LUT shared across CPU & GPU (`sun.wgsl`, `solar_corona.wgsl`,
/// `starfield.wgsl`, `unified_sky_flat.wgsl`, `unified_sky_curved.wgsl`).
///
/// Each texel `i ∈ 0..256` at `T_i = 300 * (200_000 / 300)^(i / 255)` stores:
/// - `RGB`: exact 81-band (380..=780 nm, Δλ = 5 nm) CIE 1931 Linear sRGB chromaticity (peak = 1.0)
/// - `A`:   exact `ln(Y_vis(T_i) / Y_vis(5778 K))` — log photopic visible-band blackbody radiance
///   normalized to Sol (`5,778 K` → `0.0`), enabling exact Liouville specific-intensity scaling
///   `I_ν^obs(ν) = D³ I_ν^emit(ν/D) = B_ν(ν, D·T₀)` in 2 L1-cached texel loads with zero `exp()` loops.
pub const PLANCK_LUT_SIZE: usize = 256;
pub const PLANCK_LUT_T_MIN: f32 = 300.0;
pub const PLANCK_LUT_T_MAX: f32 = 200_000.0;
pub const PLANCK_LUT_LOG2_MIN: f32 = 8.228_819; // log2(300.0)
pub const PLANCK_LUT_INV_LOG2_SPAN: f32 = 27.183_09; // 255.0 / (log2(200_000.0) - log2(300.0))
pub const PLANCK_RJ_PEAK_RGB: Vec3 = Vec3::new(0.289_069, 0.431_598, 1.0);

/// Smooth $C^\infty$, strictly monotonic, hue-preserving highlight shoulder mapping unbounded physical
/// Liouville HDR radiance into ACES / Bloom display range (matches `spectral.wgsl::spectral_highlight_shoulder`).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn spectral_highlight_shoulder(raw_peak: f32, knee: f32, ceiling: f32) -> f32 {
    if raw_peak <= knee {
        return raw_peak.max(0.0);
    }
    let span = (ceiling - knee).max(1e-4);
    let excess = raw_peak - knee;
    knee + (span * excess) / (span + excess)
}

/// Exact 81-band (380..=780 nm, Δλ = 5 nm) `f64` CIE 1931 Planck blackbody integrator.
/// Returns `(peak_normalized_linear_srgb, ln_y_vis_absolute)` with zero underflow/overflow across `100 K .. 10^12 K`.
fn integrate_planck_cie1931_f64(temp_k: f64) -> (Vec3, f64) {
    const C2_NM_K: f64 = 14_387_768.8;
    const LAMBDA_START: f64 = 380.0;
    const LAMBDA_STEP: f64 = 5.0;
    const BANDS: usize = 81; // 380..=780 nm
    const LAMBDA_MAX: f64 = 780.0;

    let t = temp_k.clamp(100.0, 1.0e12);
    // Factor out `exp(-x_ref)` where `x_ref = c2 / (780 nm * T)` so extreme Wien tails never underflow f64.
    let x_ref = C2_NM_K / (LAMBDA_MAX * t);

    let mut xyz = [0.0_f64; 3];
    for i in 0..BANDS {
        let lam = LAMBDA_START + (i as f64) * LAMBDA_STEP;
        let l_norm = lam / 550.0;
        let l5 = l_norm * l_norm * l_norm * l_norm * l_norm;
        let x = C2_NM_K / (lam * t);
        let scaled_b = if x < 1e-4 {
            // Exact Rayleigh-Jeans limit scaled by `exp(+x_ref)`
            x_ref.exp() / (l5 * x)
        } else {
            let dx = x - x_ref;
            if dx > 700.0 {
                0.0
            } else {
                let denom = (1.0 - (-x).exp()).max(1e-30);
                (-dx).exp() / (l5 * denom)
            }
        };
        let cie = cie1931_xyz_nm(lam as f32);
        xyz[0] += (cie.x as f64) * scaled_b;
        xyz[1] += (cie.y as f64) * scaled_b;
        xyz[2] += (cie.z as f64) * scaled_b;
    }

    let r = (3.240_454_2 * xyz[0] - 1.537_138_5 * xyz[1] - 0.498_531_4 * xyz[2]).max(0.0);
    let g = (-0.969_266_0 * xyz[0] + 1.876_010_8 * xyz[1] + 0.041_556_0 * xyz[2]).max(0.0);
    let b = (0.055_643_4 * xyz[0] - 0.204_025_9 * xyz[1] + 1.057_225_2 * xyz[2]).max(0.0);
    let peak = r.max(g).max(b).max(1e-30);
    let rgb = Vec3::new((r / peak) as f32, (g / peak) as f32, (b / peak) as f32);

    // Exact log photopic visible-band luminance: `ln(Y_vis) = -x_ref + ln(xyz[1])`
    let ln_y = -x_ref + xyz[1].max(1e-300).ln();
    (rgb, ln_y)
}

#[derive(Resource, Clone, Debug)]
pub struct PlanckSpectralLut {
    /// `256 × 1` `Rgba32Float` GPU texture (`4,096 bytes` = `4 KB` VRAM)
    pub image: Handle<Image>,
    /// CPU-side 256-entry mirror `(r, g, b, ln_y_vis_rel_sol)` matching GPU texels bit-for-bit
    pub entries: Vec<Vec4>,
}

impl FromWorld for PlanckSpectralLut {
    fn from_world(world: &mut World) -> Self {
        let mut images = world.resource_mut::<Assets<Image>>();
        Self::build(&mut images)
    }
}

/// Cached 256-entry CPU mirror of the exact CIE 1931 Planckian Spectral LUT (`300 K .. 200,000 K`),
/// initialized once on first use so CPU stellar lighting matches `assets/shaders/spectral.wgsl` bit-for-bit.
fn cpu_planck_lut() -> &'static [Vec4; PLANCK_LUT_SIZE] {
    static LUT: std::sync::OnceLock<[Vec4; PLANCK_LUT_SIZE]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let (_, ln_y_sol) = integrate_planck_cie1931_f64(5778.0);
        let t_min = PLANCK_LUT_T_MIN as f64;
        let t_max = PLANCK_LUT_T_MAX as f64;
        let ratio = t_max / t_min;
        let mut table = [Vec4::ZERO; PLANCK_LUT_SIZE];
        for (i, slot) in table.iter_mut().enumerate() {
            let u = (i as f64) / ((PLANCK_LUT_SIZE - 1) as f64);
            let temp_k = t_min * ratio.powf(u);
            let (rgb, ln_y_abs) = integrate_planck_cie1931_f64(temp_k);
            let ln_y_rel = (ln_y_abs - ln_y_sol) as f32;
            *slot = Vec4::new(rgb.x, rgb.y, rgb.z, ln_y_rel);
        }
        table
    })
}

/// Samples `(peak_norm_r, peak_norm_g, peak_norm_b, ln_y_vis_rel_sol)` on the CPU identically to
/// `assets/shaders/spectral.wgsl::spectral_sample_planck_lut`.
pub fn sample_planck_lut_cpu(temp_k: f32) -> Vec4 {
    let entries = cpu_planck_lut();
    let t = temp_k.clamp(PLANCK_LUT_T_MIN, 1.0e12);
    if t >= PLANCK_LUT_T_MAX {
        let last = entries[PLANCK_LUT_SIZE - 1];
        let f = PLANCK_LUT_T_MAX / t;
        let rgb = PLANCK_RJ_PEAK_RGB.lerp(last.truncate(), f);
        let ln_y = last.w + (t / PLANCK_LUT_T_MAX).ln();
        return rgb.extend(ln_y);
    }
    let pos = ((t.log2() - PLANCK_LUT_LOG2_MIN) * PLANCK_LUT_INV_LOG2_SPAN)
        .clamp(0.0, (PLANCK_LUT_SIZE - 1) as f32 - 1e-4);
    let idx = pos as usize;
    let frac = pos - (idx as f32);
    entries[idx].lerp(entries[idx + 1], frac)
}

impl PlanckSpectralLut {
    /// Precomputes the `256 × 1` `Rgba32Float` exact CIE 1931 Planckian LUT (`4 KB` VRAM) in `< 0.2 ms`.
    pub fn build(images: &mut Assets<Image>) -> Self {
        let entries = cpu_planck_lut().to_vec();
        let mut bytes = Vec::with_capacity(PLANCK_LUT_SIZE * 16);
        for v in &entries {
            bytes.extend_from_slice(&v.x.to_le_bytes());
            bytes.extend_from_slice(&v.y.to_le_bytes());
            bytes.extend_from_slice(&v.z.to_le_bytes());
            bytes.extend_from_slice(&v.w.to_le_bytes());
        }

        let img = Image::new(
            Extent3d {
                width: PLANCK_LUT_SIZE as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            bytes,
            TextureFormat::Rgba32Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        let handle = images.add(img);
        info!(
            "[Spectral] Baked {}x1 Rgba32Float CIE 1931 Planckian Spectral LUT ({} bytes VRAM, 300 K .. 200,000 K)",
            PLANCK_LUT_SIZE,
            PLANCK_LUT_SIZE * 16
        );
        Self {
            image: handle,
            entries,
        }
    }

    /// Samples `(peak_norm_r, peak_norm_g, peak_norm_b, ln_y_vis_rel_sol)` identically to
    /// `assets/shaders/spectral.wgsl::spectral_sample_planck_lut`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sample(&self, temp_k: f32) -> Vec4 {
        let t = temp_k.clamp(PLANCK_LUT_T_MIN, 1.0e12);
        if t >= PLANCK_LUT_T_MAX {
            let last = self.entries[PLANCK_LUT_SIZE - 1];
            let f = PLANCK_LUT_T_MAX / t;
            let rgb = PLANCK_RJ_PEAK_RGB.lerp(last.truncate(), f);
            let ln_y = last.w + (t / PLANCK_LUT_T_MAX).ln();
            return rgb.extend(ln_y);
        }
        let pos = ((t.log2() - PLANCK_LUT_LOG2_MIN) * PLANCK_LUT_INV_LOG2_SPAN)
            .clamp(0.0, (PLANCK_LUT_SIZE - 1) as f32 - 1e-4);
        let idx = pos as usize;
        let frac = pos - (idx as f32);
        self.entries[idx].lerp(self.entries[idx + 1], frac)
    }

    /// Exact Liouville visible-band specific-intensity ratio `Y_vis(D * T_0) / Y_vis(T_0)`
    /// (`I_ν^obs(ν) = D³ I_ν^emit(ν/D) = B_ν(ν, D·T₀)`), identical to `spectral.wgsl::spectral_liouville_ratio_lut`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn liouville_visible_ratio(&self, rest_temp_k: f32, doppler: f32) -> f32 {
        let d = doppler.max(0.0);
        let t_eff = d * rest_temp_k;
        if t_eff <= PLANCK_LUT_T_MIN {
            return 0.0;
        }
        let s_rest = self.sample(rest_temp_k);
        let s_eff = self.sample(t_eff);
        (s_eff.w - s_rest.w).clamp(-45.0, 20.0).exp()
    }
}

/// CPU counterpart of `spectral.wgsl::spectral_reflected_sunlight_rgb`:
/// uplifts `(R, G, B)` surface albedo into a continuous UV/Visible/Near-IR reflectance curve `R(λ)`
/// and integrates `R(D * λ_obs) * B(λ_obs, D * 5778 K)` against CIE 1931 across 16 visible bands.
#[allow(dead_code)]
pub fn spectral_reflected_sunlight_rgb(albedo_rgb: Vec3, total_doppler: f32) -> Vec3 {
    const PLANCK_C2_NM_K: f32 = 14_387_768.8;
    const SOLAR_TEMP_K: f32 = 5778.0;
    const LAMBDA_START_NM: f32 = 380.0;
    const LAMBDA_STEP_NM: f32 = 25.0;
    const LAMBDA_MAX_NM: f32 = 755.0;

    let d = total_doppler.max(0.001);
    if (d - 1.0).abs() < 1e-4 {
        return albedo_rgb;
    }

    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let uplift = |lambda_nm: f32| -> f32 {
        let b_d = (lambda_nm - 455.0) / 55.0;
        let g_d = (lambda_nm - 540.0) / 58.0;
        let r_d = (lambda_nm - 630.0) / 68.0;
        let wb = (-0.5 * b_d * b_d).exp();
        let wg = (-0.5 * g_d * g_d).exp();
        let wr = (-0.5 * r_d * r_d).exp();
        let w_sum = wb + wg + wr;
        let vis_refl = if w_sum > 1e-4 {
            (albedo_rgb.x * wr + albedo_rgb.y * wg + albedo_rgb.z * wb) / w_sum
        } else {
            0.0
        };
        let veg_nir = (albedo_rgb.y - albedo_rgb.z).max(0.0) * 0.45;
        let nir_level = (albedo_rgb.x + veg_nir).clamp(0.01, 1.0);
        let nir_blend = smoothstep(660.0, 780.0, lambda_nm);
        let dl = (lambda_nm - 780.0).max(0.0);
        let nir_tail = (0.48 + 0.52 * (-dl / 1800.0).exp()) * (-dl / 18000.0).exp();
        let uv_level = albedo_rgb.z.clamp(0.01, 1.0);
        let uv_blend = 1.0 - smoothstep(320.0, 410.0, lambda_nm);
        let uv_rolloff = smoothstep(180.0, 340.0, lambda_nm);
        let r1 = vis_refl * (1.0 - nir_blend) + (nir_level * nir_tail) * nir_blend;
        let r2 = r1 * (1.0 - uv_blend) + (uv_level * uv_rolloff) * uv_blend;
        r2.clamp(0.0, 1.5)
    };

    let t_shifted = (d * SOLAR_TEMP_K).clamp(300.0, 1.0e8);
    let x_ref_shift = PLANCK_C2_NM_K / (LAMBDA_MAX_NM * t_shifted);
    let x_ref_rest = PLANCK_C2_NM_K / (LAMBDA_MAX_NM * SOLAR_TEMP_K);

    let mut xyz_shift = Vec3::ZERO;
    let mut xyz_rest_albedo = Vec3::ZERO;
    let mut xyz_rest_white = Vec3::ZERO;
    let mut xyz_shift_white = Vec3::ZERO;

    for i in 0..16 {
        let lambda_obs = LAMBDA_START_NM + (i as f32) * LAMBDA_STEP_NM;
        let cie = cie1931_xyz_nm(lambda_obs);
        let b_rest = planck_relative_spectrum(lambda_obs, SOLAR_TEMP_K, x_ref_rest);
        let b_shift = planck_relative_spectrum(lambda_obs, t_shifted, x_ref_shift);
        let refl_rest = uplift(lambda_obs);
        let refl_shift = uplift(lambda_obs * d);

        xyz_rest_white += cie * b_rest;
        xyz_rest_albedo += cie * (b_rest * refl_rest);
        xyz_shift_white += cie * b_shift;
        xyz_shift += cie * (b_shift * refl_shift);
    }

    let rgb_rest_white = xyz_to_linear_srgb_vec3(xyz_rest_white).max(Vec3::splat(1e-5));
    let rgb_shift_white = xyz_to_linear_srgb_vec3(xyz_shift_white).max(Vec3::splat(1e-5));
    let rgb_rest_albedo = xyz_to_linear_srgb_vec3(xyz_rest_albedo).max(Vec3::splat(1e-6));
    let rgb_shift = xyz_to_linear_srgb_vec3(xyz_shift);

    let rest_peak = rgb_rest_white.x.max(rgb_rest_white.y).max(rgb_rest_white.z);
    let shift_peak = rgb_shift_white.x.max(rgb_shift_white.y).max(rgb_shift_white.z);
    let norm_shift = rgb_shift / shift_peak.max(1e-6);
    let norm_rest = rgb_rest_albedo / rest_peak.max(1e-6);

    let shift_blend = (d.ln().abs() * 4.0).clamp(0.0, 1.0);
    let ratio_adapted = norm_shift * (albedo_rgb / norm_rest.max(Vec3::splat(1e-4)));
    let adapted = albedo_rgb.lerp(ratio_adapted, 1.0 - shift_blend);
    let spectral_rgb = adapted.lerp(norm_shift, shift_blend);

    let beaming = d * d * d;
    if d < 1.0 {
        let ir_fade = if t_shifted < 1800.0 {
            let u = (t_shifted / 1800.0).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        } else {
            1.0
        };
        spectral_rgb * (beaming * ir_fade).clamp(0.0, 1.0)
    } else {
        let beam_cap = 6.0 + 1.8 * (d / 1.817_120_6).max(1.0).ln();
        spectral_rgb * beaming.clamp(1.0, beam_cap)
    }
}

/// Computes the Doppler-shifted blackbody color and relativistic radiance amplification
/// for a primary star or blackbody emitter of resting temperature T_0 (e.g. Sol or background stars).
///
/// Computes exact CIE 1931 Planckian Doppler chromaticity and Liouville visible-band
/// specific-intensity scaling (`Y_vis(D * T_0) / Y_vis(T_0)`) for directional starlight,
/// matching `assets/shaders/sun.wgsl` (`spectral_star_hdr_from_lut`) 1:1.
///
/// - At rest (`doppler = 1.0`): returns `rest_tint` and `1.0`.
/// - When blueshifted (`doppler > 1.0`): shifts smoothly to hot blue-white and brightens.
/// - When redshifted (`doppler < 1.0`): shifts smoothly through orange/deep red and applies
///   the exact Wien exponential visible-band extinction so hull reflections fade to black
///   in lockstep with the visible stellar photosphere.
pub fn blackbody_star_doppler_tinted(
    rest_tint: LinearRgba,
    rest_temp_kelvin: f32,
    doppler: f32,
) -> (LinearRgba, f32) {
    let d = doppler.max(0.0);
    let t_eff = d * rest_temp_kelvin;
    if t_eff <= PLANCK_LUT_T_MIN {
        return (LinearRgba::new(0.0, 0.0, 0.0, 1.0), 0.0);
    }

    let s_rest = sample_planck_lut_cpu(rest_temp_kelvin);
    let s_eff = sample_planck_lut_cpu(t_eff);

    let rest_v = Vec3::new(rest_tint.red, rest_tint.green, rest_tint.blue);
    let shift_blend = (d.max(1e-4).ln().abs() * 3.5).clamp(0.0, 1.0);
    let chroma = rest_v.lerp(s_eff.truncate(), shift_blend);
    let liouville_ratio = (s_eff.w - s_rest.w).clamp(-45.0, 20.0).exp();

    (
        LinearRgba::new(chroma.x, chroma.y, chroma.z, 1.0),
        liouville_ratio.min(180.0),
    )
}

/// Chromatic-adapted stellar Doppler shift using white `(1, 1, 1)` as the observer's rest reference
/// (matches Sol's rest white point in `sun.wgsl`).
pub fn blackbody_star_doppler(rest_temp_kelvin: f32, doppler: f32) -> (LinearRgba, f32) {
    blackbody_star_doppler_tinted(LinearRgba::WHITE, rest_temp_kelvin, doppler)
}

/// Computes the continuous spectral color modulation, radiance amplification, and reflectance scale
/// for sunlight (T_sol = 5,778 K) reflected off a planetary body or ring.
///
/// Returns:
/// 1. `color_tint`: LinearRgba multiplier for the planet's texture/base_color.
/// 2. `dim_or_bright_factor`: Radiance beaming factor for the diffuse & specular reflection.
/// 3. `reflectance_scale`: Factor in [0.0, 1.0] to scale material reflectance (eliminates specular when redshifted).
pub fn blackbody_reflected_sunlight_shift(doppler: f32) -> (LinearRgba, f32, f32) {
    const T_SOL: f32 = 5778.0;
    let base_sun_color = blackbody_temperature_to_linear_rgb(T_SOL);

    let shifted_temp = (doppler * T_SOL).max(0.0);
    let shifted_color = blackbody_temperature_to_linear_rgb(shifted_temp);

    // Compute relative chromaticity shift compared to rest-frame sunlight
    let r_ratio = if base_sun_color.red > 1e-4 {
        shifted_color.red / base_sun_color.red
    } else {
        1.0
    };
    let g_ratio = if base_sun_color.green > 1e-4 {
        shifted_color.green / base_sun_color.green
    } else {
        1.0
    };
    let b_ratio = if base_sun_color.blue > 1e-4 {
        shifted_color.blue / base_sun_color.blue
    } else {
        1.0
    };

    let beaming = relativistic_beaming_factor(doppler);

    if doppler < 1.0 {
        // Redshift into Infrared (The Aft Darkness):
        // 1. Color shifts from solar yellow -> orange -> crimson red -> burgundy wine.
        // 2. Total visible radiance diminishes monotonically as photons shift into the infrared.
        let visible_fraction = (shifted_color.red + shifted_color.green + shifted_color.blue)
            / (base_sun_color.red + base_sun_color.green + base_sun_color.blue);
        let dim_factor = (beaming * visible_fraction).clamp(0.0, 1.0);

        let color_tint = LinearRgba::new(
            r_ratio * dim_factor,
            g_ratio * dim_factor,
            b_ratio * dim_factor,
            1.0,
        );
        // Specular reflectance scales down to zero with dim_factor:
        // When redshifting, the reflection of Sol completely extinguishes.
        (color_tint, dim_factor, dim_factor)
    } else {
        // Blueshift (Approaching planet):
        // 1. Color shifts to crisp white -> brilliant cyan/blue.
        // 2. Beaming amplifies illuminated radiance, making the planet's sunlit side luminous.
        let bright_factor = beaming.clamp(1.0, 6.0);
        let color_tint = LinearRgba::new(
            r_ratio * bright_factor,
            g_ratio * bright_factor,
            b_ratio * bright_factor,
            1.0,
        );
        (color_tint, bright_factor, 1.0)
    }
}

/// Computes the blueshifted intrinsic thermal blackbody emission for a planetary body (e.g. Venus, Jupiter, Earth)
/// as observed by a relativistic traveler approaching at high speeds.
///
/// Physical Draper Point & Incandescence Progression:
/// - In the rest frame, cold planets (100 K - 737 K) emit exclusively in the far infrared, appearing pitch black in the visible spectrum.
/// - Below T_eff = 800 K: Complete visible darkness (0.0). Venus (737 K) and Mercury (440 K) remain dark at sub-relativistic speeds.
/// - 800 K <= T_eff < 1,400 K: Deep infrared photons leak into the visible spectrum as a very faint, dim brown ember (like an L/T-type brown dwarf).
/// - 1,400 K <= T_eff < 2,200 K: Deep crimson red ember.
/// - 2,200 K <= T_eff < 3,200 K: Incandescent glowing scarlet / ruby red.
/// - 3,200 K <= T_eff < 4,500 K: Fiery incandescent orange (M/K-type).
/// - 4,500 K <= T_eff < 6,500 K: Radiant golden solar yellow to white (G-type).
/// - T_eff >= 6,500 K: Dazzling diamond white and electric sapphire blue (A/B/O-type).
pub fn planet_blueshifted_thermal_emission(rest_temp_k: f32, doppler: f32) -> LinearRgba {
    let t_eff = doppler * rest_temp_k;
    if t_eff < 800.0 {
        return LinearRgba::new(0.0, 0.0, 0.0, 1.0);
    }

    // Smooth cubic fade-in above the 800 K incandescence threshold
    // Prevents any step discontinuities or popping
    let u = ((t_eff - 800.0) / 2200.0).clamp(0.0, 1.0);
    let intensity_fade = u * u * (3.0 - 2.0 * u);

    // Relativistic beaming boost: as the observer approaches near c,
    // total flux scales with D^4, transforming cold dark worlds into incandescent glowing stellar bodies.
    // Smoothly scale beaming up to 40.0 for extreme ultra-relativistic encounters.
    let beaming_mult = if doppler > 8.0 {
        4.0 + ((doppler - 8.0) * 1.5).min(36.0)
    } else {
        (doppler / 2.0).clamp(0.2, 4.0)
    };
    let total_intensity = intensity_fade * beaming_mult;

    // Chromatic progression from dim brown dwarf to blue-hot incandescence
    let color = if t_eff < 1400.0 {
        // Very dim brown dwarf ember (burnt mahogany / warm chocolate umber)
        let t = (t_eff - 800.0) / 600.0;
        LinearRgba::new(
            0.40 + 0.45 * t,
            0.16 + 0.02 * t,
            0.04 - 0.01 * t,
            1.0,
        )
    } else if t_eff < 2200.0 {
        // Deep crimson red ember -> glowing scarlet
        let t = (t_eff - 1400.0) / 800.0;
        LinearRgba::new(
            0.85 + 0.15 * t,
            0.18 + 0.17 * t,
            0.03 + 0.02 * t,
            1.0,
        )
    } else {
        // Full Planckian incandescence (orange -> yellow -> white -> sapphire blue)
        blackbody_temperature_to_linear_rgb(t_eff)
    };

    LinearRgba::new(
        color.red * total_intensity,
        color.green * total_intensity,
        color.blue * total_intensity,
        1.0,
    )
}

/// Computes the forward Cosmic Microwave Background (CMB) dipole temperature and visible color
/// along the flight vector for a given Lorentz factor gamma and velocity ratio beta.
///
/// In the cosmic rest frame, the universe is filled with isotropic 2.7255 K microwave radiation.
/// At extreme relativistic speeds (gamma > 100), the forward Doppler factor D_max = gamma * (1 + beta)
/// shifts the peak wavelength from microwaves (1 mm) into the visible spectrum:
/// - gamma < 110: T'_max <= 600 K (infrared, invisible to human eye).
/// - 110 <= gamma < 250: 600 K < T'_max <= 1,360 K (faint deep crimson/ruby red ember forward halo).
/// - 250 <= gamma < 600: 1,360 K < T'_max <= 3,270 K (warm fiery incandescent orange dawn).
/// - gamma >= 600: T'_max >= 3,270 K (dazzling diamond white and electric violet-cyan "Eye of Light").
pub fn cmb_dipole_forward_optics(gamma: f32, beta: f32) -> (f32, LinearRgba, f32) {
    const T_CMB: f32 = 2.7255;
    if beta < 0.1 || gamma < 1.0 {
        return (T_CMB, LinearRgba::new(0.0, 0.0, 0.0, 1.0), 0.0);
    }
    let d_max = gamma * (1.0 + beta);
    let peak_temp_k = d_max * T_CMB;
    let visible_color = blackbody_temperature_to_linear_rgb(peak_temp_k);

    // Radiant intensity scales with relativistic beaming above the 600 K visible threshold
    let intensity = if peak_temp_k > 600.0 {
        let t = (peak_temp_k - 600.0) / 1000.0;
        t.powf(1.4).clamp(0.0, 20.0)
    } else {
        0.0
    };

    (peak_temp_k, visible_color, intensity)
}

/// Computes the spectral color of the Relativistic Cosmic Background Rainbow Ring
/// (Cosmic Infrared Background & Cosmic Microwave Background).
///
/// In ScienceClic's relativistic visualization ("Que verrait-on à la vitesse de la lumière ?"),
/// the cosmic background radiation shifts into the visible spectrum as a distinct circular HOLLOW RING:
/// - Inside the ring (towards forward apex): radiation is shifted into the ultraviolet (< 380 nm), appearing black.
/// - Inside edge: Electric blue and cyan (380 - 480 nm).
/// - Middle of ring: Vibrant emerald green (490 - 560 nm).
/// - Outer edge: Golden yellow, warm orange, and scarlet red (570 - 700 nm).
/// - Outside the ring (towards aft/flanks): radiation remains in the infrared (> 700 nm), appearing black.
///
/// As speed increases (beta: 0.70 -> 0.80 -> 0.95 -> 0.9988 -> 0.99999):
/// The ring appears wide on the sides (~50°), then slowly crunches forward towards the front (~18°, then ~8°).
#[allow(dead_code)]
pub fn relativistic_background_rainbow(theta_deg: f32, beta: f32, intensity: f32, gamma: f32) -> LinearRgba {
    if intensity <= 0.001 || beta < 0.60 {
        return LinearRgba::new(0.0, 0.0, 0.0, 0.0);
    }

    let (th_ring, delta_th) = relativistic_rainbow_ring_params(beta);
    let r_inner = th_ring - delta_th;
    let r_outer = th_ring + delta_th;

    // Check if within the visible rainbow ring
    if theta_deg < r_inner || theta_deg > r_outer {
        // High-energy focal beam ("Eye of Light") in the extreme forward apex at gamma > 50
        if theta_deg < 2.5 && gamma > 50.0 {
            let core_t = (1.0 - theta_deg / 2.5).clamp(0.0, 1.0);
            let boost = ((gamma - 50.0) / 100.0).clamp(0.0, 1.5) * intensity * core_t;
            return LinearRgba::new(boost, boost, boost * 1.25, core_t);
        }
        return LinearRgba::new(0.0, 0.0, 0.0, 0.0);
    }

    let u = (theta_deg - r_inner) / (r_outer - r_inner);
    relativistic_rainbow_color_at_u(u, intensity)
}

/// Computes the exact spectral color across the radial thickness of the relativistic rainbow ring.
/// u in [0.0, 1.0]:
/// - u = 0.0: Inner boundary of the ring (smooth Hermite fade into dark ultraviolet void)
/// - u ~ 0.15: Electric Royal Blue (440 nm)
/// - u ~ 0.25: Electric Cyan (480 nm)
/// - u ~ 0.45: Vibrant Emerald Green (530 nm)
/// - u ~ 0.70: Golden Solar Yellow & Warm Orange (600 nm)
/// - u ~ 0.90: Deep Scarlet Red (660 nm)
/// - u = 1.0: Outer boundary of the ring (smooth Hermite fade into dark infrared void)
pub fn relativistic_rainbow_color_at_u(u: f32, intensity: f32) -> LinearRgba {
    if intensity <= 0.001 || u < 0.0 || u > 1.0 {
        return LinearRgba::new(0.0, 0.0, 0.0, 0.0);
    }

    let wl = 420.0 + u * 260.0;

    let (r, g, b) = if wl < 440.0 {
        (-(wl - 440.0) / 60.0, 0.0, 1.0)
    } else if wl < 490.0 {
        (0.0, (wl - 440.0) / 50.0, 1.0)
    } else if wl < 510.0 {
        (0.0, 1.0, -(wl - 510.0) / 20.0)
    } else if wl < 580.0 {
        ((wl - 510.0) / 70.0, 1.0, 0.0)
    } else if wl < 645.0 {
        (1.0, -(wl - 645.0) / 65.0, 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };

    // Smooth cubic Hermite fade near inner edge (u < 0.12) and outer edge (u > 0.88)
    let edge_fade = if u < 0.12 {
        let t = u / 0.12;
        t * t * (3.0 - 2.0 * t)
    } else if u > 0.88 {
        let t = (1.0 - u) / 0.12;
        t * t * (3.0 - 2.0 * t)
    } else {
        1.0
    };

    let final_r = r * edge_fade * intensity;
    let final_g = g * edge_fade * intensity;
    let final_b = b * edge_fade * intensity;
    let final_a = edge_fade * intensity;

    LinearRgba::new(final_r, final_g, final_b, final_a)
}

/// Calculates the center angle and half-width of the relativistic rainbow ring in degrees from 64-bit rapidity zeta.
/// As speed approaches c (zeta -> infty), the ring smoothly contracts towards 0° with no artificial size floor
/// and zero float32 quantization jumps, and proportionally thins out into a delicate circular halo.
pub fn relativistic_rainbow_ring_params_from_zeta(zeta: f64) -> (f32, f32) {
    let factor = (-0.48 * (zeta - 1.0).max(0.0)).exp() as f32;
    let th_ring = 52.0 * factor;
    // Ring half-thickness in degrees: shrinks proportionally from ~16 deg down to <1 deg at ultra-relativistic speeds
    let thickness_ratio = 0.22 + 0.10 * factor;
    let delta_th = (th_ring * thickness_ratio).max(0.02);
    (th_ring, delta_th)
}

/// Calculates the center angle and half-width of the relativistic rainbow ring in degrees from beta.
pub fn relativistic_rainbow_ring_params(beta: f32) -> (f32, f32) {
    let beta_clamped = (beta as f64).clamp(0.0, 0.99999999);
    let zeta = beta_clamped.atanh();
    relativistic_rainbow_ring_params_from_zeta(zeta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relativistic_aberration_identity_at_zero_beta() {
        let dir = Vec3::new(0.5, 0.5, 0.7071).normalize();
        let aberrated = aberrate_direction(dir, Vec3::ZERO);
        assert!((aberrated - dir).length() < 1e-5);
    }

    #[test]
    fn test_relativistic_aberration_fixed_points() {
        let beta_vec = Vec3::new(0.0, 0.0, -0.8); // 80% speed of light forward (-Z)
        
        // Forward star stays directly forward
        let forward = Vec3::new(0.0, 0.0, -1.0);
        let aberrated_fwd = aberrate_direction(forward, beta_vec);
        assert!((aberrated_fwd - forward).length() < 1e-4);

        // Aft star stays directly aft
        let aft = Vec3::new(0.0, 0.0, 1.0);
        let aberrated_aft = aberrate_direction(aft, beta_vec);
        assert!((aberrated_aft - aft).length() < 1e-4);
    }

    #[test]
    fn test_relativistic_aberration_right_angle_compression() {
        let beta = 0.8f32;
        let beta_vec = Vec3::new(0.0, 0.0, -beta); // Forward is -Z
        let side_star = Vec3::new(1.0, 0.0, 0.0);   // Star at 90 deg (dot with beta_vec = 0)

        let aberrated = aberrate_direction(side_star, beta_vec);
        // Observed angle must have cos(theta') = beta along forward vector (-Z)
        let fwd_component = aberrated.dot(Vec3::new(0.0, 0.0, -1.0));
        assert!((fwd_component - beta).abs() < 1e-4);
        assert!((aberrated.length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_relativistic_doppler_blueshift_and_redshift() {
        let beta = 0.8f32;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt(); // 1.6667
        let beta_vec = Vec3::new(0.0, 0.0, -beta);    // Forward is -Z

        // Forward direction: D = sqrt((1 + beta) / (1 - beta)) = sqrt(1.8 / 0.2) = 3.0
        let forward = Vec3::new(0.0, 0.0, -1.0);
        let d_fwd = relativistic_doppler_factor(forward, beta_vec, gamma);
        assert!((d_fwd - 3.0).abs() < 1e-3);

        // Aft direction: D = sqrt((1 - beta) / (1 + beta)) = sqrt(0.2 / 1.8) = 1/3 ~ 0.3333
        let aft = Vec3::new(0.0, 0.0, 1.0);
        let d_aft = relativistic_doppler_factor(aft, beta_vec, gamma);
        assert!((d_aft - 1.0 / 3.0).abs() < 1e-3);
    }

    #[test]
    fn test_doppler_color_shift_and_beaming() {
        let white = LinearRgba::new(1.0, 1.0, 1.0, 1.0);

        // Blueshift: Red decreases, blue increases
        let blue_shifted = doppler_shift_color(white, 2.5);
        assert!(blue_shifted.blue > blue_shifted.red);

        // Moderate Redshift: Blue extinguishes, red dominates
        let red_shifted = doppler_shift_color(white, 0.5);
        assert!(red_shifted.red > red_shifted.blue);
        assert_eq!(red_shifted.blue, 0.0);

        // Dark Bordeaux / Wine: Red intensity declines as radiation leaves visible spectrum
        let bordeaux_shifted = doppler_shift_color(white, 0.20);
        assert!(bordeaux_shifted.red < red_shifted.red);
        assert_eq!(bordeaux_shifted.blue, 0.0);

        // Total Infrared Extinction (Aft Shadow): D < 0.03 completely pitch black
        let extinguished = doppler_shift_color(white, 0.01);
        assert_eq!(extinguished.red, 0.0);
        assert_eq!(extinguished.green, 0.0);
        assert_eq!(extinguished.blue, 0.0);

        // Strict Monotonicity: Green and blue must never increase as redshift deepens (no orange flashes)
        let d_values = [0.80, 0.60, 0.50, 0.40, 0.35, 0.34, 0.30, 0.20, 0.10, 0.05, 0.02];
        let mut prev_g = 1.0f32;
        for &d in &d_values {
            let col = doppler_shift_color(white, d);
            assert!(col.green <= prev_g, "Green must monotonically decrease, at d={d} got g={} > prev={prev_g}", col.green);
            prev_g = col.green;
        }

        // Beaming factor grows cubically, and extinguishes to zero
        assert!((relativistic_beaming_factor(1.0) - 1.0).abs() < 1e-5);
        assert!((relativistic_beaming_factor(2.0) - 8.0).abs() < 1e-5);
        assert_eq!(relativistic_beaming_factor(0.0), 0.0);
    }

    #[test]
    fn test_aberrate_direction_from_rapidity_continuity() {
        // At 80% lightspeed, rapidity zeta = atanh(0.8)
        let beta = 0.8f64;
        let zeta = beta.atanh();
        let rapidity = DVec3::new(0.0, 0.0, -zeta);
        let side_star = DVec3::new(1.0, 0.0, 0.0);

        let aberrated = aberrate_direction_from_rapidity(side_star, rapidity);
        let fwd = aberrated.dot(DVec3::new(0.0, 0.0, -1.0));
        assert!((fwd - beta).abs() < 1e-10);

        // Extreme relativistic boost (zeta = 8.0, gamma = cosh(8) = 1490, beta = 0.9999998)
        let extreme_rapidity = DVec3::new(0.0, 0.0, -8.0);
        let aberrated_extreme = aberrate_direction_from_rapidity(side_star, extreme_rapidity);
        assert!(aberrated_extreme.length().is_finite());
        assert!((aberrated_extreme.length() - 1.0).abs() < 1e-12);
        // Angle must be smoothly compressed towards forward
        assert!(aberrated_extreme.z < -0.999);
    }

    #[test]
    fn test_penrose_apparent_angular_radius_bounds() {
        let physical_radius = 4500.0;
        let distance = 90_000.0;
        let dir = DVec3::new(0.0, 0.0, -1.0);
        let beta = 0.8f64;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();

        // 1. Approaching (-Z motion towards source at -Z): contracts visual radius
        let beta_fwd = DVec3::new(0.0, 0.0, -beta);
        let r_fwd = penrose_apparent_angular_radius(physical_radius, distance, dir, beta_fwd, gamma);
        assert!(r_fwd < physical_radius);

        // 2. Receding (+Z motion away from source at -Z): expands safely up to 3.5x physical size
        let beta_aft = DVec3::new(0.0, 0.0, beta);
        let r_aft = penrose_apparent_angular_radius(physical_radius, distance, dir, beta_aft, gamma);
        assert!(r_aft > physical_radius);
        assert!(r_aft <= physical_radius * 3.5);
        assert!(r_aft <= distance * 0.90);

        // 3. Zero velocity: exact rest radius
        let r_zero = penrose_apparent_angular_radius(physical_radius, distance, dir, DVec3::ZERO, 1.0);
        assert_eq!(r_zero, physical_radius);
    }

    #[test]
    fn test_blackbody_temperature_to_linear_rgb() {
        // Cold objects (T <= 600 K) are completely in the infrared, returning black
        let cold = blackbody_temperature_to_linear_rgb(300.0);
        assert_eq!(cold.red, 0.0);
        assert_eq!(cold.green, 0.0);
        assert_eq!(cold.blue, 0.0);

        // M-class red dwarf (3,000 K): red dominates, blue is faint
        let m_dwarf = blackbody_temperature_to_linear_rgb(3000.0);
        assert!(m_dwarf.red > m_dwarf.green);
        assert!(m_dwarf.green > m_dwarf.blue);
        assert!(m_dwarf.blue < 0.25);

        // Sol (5,778 K): solar yellow-white
        let sol = blackbody_temperature_to_linear_rgb(5778.0);
        assert_eq!(sol.red, 1.0);
        assert!(sol.green > 0.80);
        assert!(sol.blue > 0.70);

        // A-class star (Vega, 9,500 K): blue exceeds red
        let vega = blackbody_temperature_to_linear_rgb(9500.0);
        assert!(vega.blue > vega.red);

        // O-class supergiant (35,000 K): intense electric blue
        let o_star = blackbody_temperature_to_linear_rgb(35000.0);
        assert_eq!(o_star.blue, 1.0);
        assert!(o_star.blue > o_star.green);
        assert!(o_star.green > o_star.red);
    }

    #[test]
    fn test_blackbody_star_doppler_identity_at_rest_and_color_shifts() {
        // At rest (D = 1.0): must be exactly pure white (1.0, 1.0, 1.0) with beaming 1.0
        let (col_rest, beaming_rest) = blackbody_star_doppler(5778.0, 1.0);
        assert!((col_rest.red - 1.0).abs() < 1e-4);
        assert!((col_rest.green - 1.0).abs() < 1e-4);
        assert!((col_rest.blue - 1.0).abs() < 1e-4);
        assert!((beaming_rest - 1.0).abs() < 1e-4);

        // Blueshift (D = 2.0): diamond/sapphire blue (blue component dominates)
        let (col_blue, beaming_blue) = blackbody_star_doppler(5778.0, 2.0);
        assert_eq!(col_blue.blue, 1.0);
        assert!(col_blue.blue > col_blue.green);
        assert!(col_blue.green > col_blue.red);
        assert!(beaming_blue > 2.0);

        // Redshift (D = 0.5): warm red/orange (red component dominates)
        let (col_red, beaming_red) = blackbody_star_doppler(5778.0, 0.5);
        assert_eq!(col_red.red, 1.0);
        assert!(col_red.red > col_red.green);
        assert!(col_red.green > col_red.blue);
        assert!(beaming_red < 0.5);

        // Receding from Sol at 75% c (D ≈ 0.378, T ≈ 2,184 K) and 87% c (D ≈ 0.264, T ≈ 1,528 K):
        // Exact Planck visible-band Wien extinction must dim hull light in lockstep with `sun.wgsl`
        // so an invisible redshifted Sol never casts a bright orange reflection on the hull.
        let (col_75c, beaming_75c) = blackbody_star_doppler(5778.0, 0.378);
        assert!(col_75c.red > col_75c.green && col_75c.green > col_75c.blue);
        assert!(
            beaming_75c < 0.002,
            "At 75% c receding (2,184 K), Planck visible-band luminance must be < 0.2% of rest, got {}",
            beaming_75c
        );

        let (_col_87c, beaming_87c) = blackbody_star_doppler(5778.0, 0.264);
        assert!(
            beaming_87c < 5e-5,
            "At 87% c receding (1,528 K), Sol is visually dark and hull reflection must be < 0.005%, got {}",
            beaming_87c
        );

        // Near-complete infrared extinction (D = 0.01 -> T = 57.8 K <= 300 K cutoff):
        let (col_dark, beaming_dark) = blackbody_star_doppler(5778.0, 0.01);
        assert_eq!(col_dark.red, 0.0);
        assert_eq!(beaming_dark, 0.0);

        // Hot B0V Star S2 (28,500 K, sapphire-blue at rest) receding at D = 0.15 (T_eff = 4,275 K):
        // Must shift cleanly to warm golden-orange instead of multiplying blue * orange into grey.
        let s2_rest = blackbody_temperature_to_linear_rgb(28_500.0);
        let (s2_red, s2_beam) = blackbody_star_doppler_tinted(s2_rest, 28_500.0, 0.15);
        assert!(
            s2_red.red > s2_red.green && s2_red.green > s2_red.blue && s2_beam < 0.01,
            "Redshifted Star S2 (4,275 K) must shift cleanly to warm golden-orange, got {:?} (beam={})",
            s2_red,
            s2_beam
        );
    }

    #[test]
    fn test_blackbody_reflected_sunlight_shift() {
        // At rest (D = 1.0): identity scaling
        let (tint_rest, bright_rest, refl_rest) = blackbody_reflected_sunlight_shift(1.0);
        assert!((tint_rest.red - 1.0).abs() < 0.02);
        assert!((tint_rest.green - 1.0).abs() < 0.02);
        assert!((tint_rest.blue - 1.0).abs() < 0.02);
        assert_eq!(bright_rest, 1.0);
        assert_eq!(refl_rest, 1.0);

        // Extreme Redshift (D = 0.20): Chronos receding at 0.90c
        let (tint_red, dim_red, refl_red) = blackbody_reflected_sunlight_shift(0.20);
        assert!(refl_red < 0.02, "Specular reflectance must extinguish when redshifted, got {}", refl_red);
        assert!(dim_red < 0.02);
        assert!(tint_red.blue < 0.001);

        // Total Infrared Extinction (D = 0.02): completely dark
        let (tint_ext, dim_ext, refl_ext) = blackbody_reflected_sunlight_shift(0.02);
        assert_eq!(refl_ext, 0.0);
        assert_eq!(dim_ext, 0.0);
        assert_eq!(tint_ext.red, 0.0);
        assert_eq!(tint_ext.green, 0.0);
        assert_eq!(tint_ext.blue, 0.0);

        // Blueshift (D = 2.0): approaching planet
        let (tint_blue, bright_blue, refl_blue) = blackbody_reflected_sunlight_shift(2.0);
        assert!(bright_blue >= 2.0, "Approaching planet must brighten up, got {}", bright_blue);
        assert_eq!(refl_blue, 1.0);
        assert!(tint_blue.blue > tint_blue.red);
    }

    #[test]
    fn test_planet_blueshifted_thermal_emission() {
        // 1. Venus (737 K) at rest (D = 1.0) and at 3,600 m/s (D ≈ 1.00001): must be completely dark (T < 800 K)
        let venus_rest = planet_blueshifted_thermal_emission(737.0, 1.0);
        assert_eq!(venus_rest.red, 0.0);
        assert_eq!(venus_rest.green, 0.0);
        assert_eq!(venus_rest.blue, 0.0);

        let venus_low_speed = planet_blueshifted_thermal_emission(737.0, 1.00001);
        assert_eq!(venus_low_speed.red, 0.0);

        // 2. Jupiter (165 K) at gamma = 1.184 (D ≈ 1.818, T_eff ≈ 300 K): must be completely dark
        let jupiter_low_gamma = planet_blueshifted_thermal_emission(165.0, 1.818);
        assert_eq!(jupiter_low_gamma.red, 0.0);

        // 3. Brown dwarf ember phase (T_eff ≈ 1,000 K, e.g. Venus at D = 1.36): dim brown mahogany ember
        let brown_dwarf = planet_blueshifted_thermal_emission(737.0, 1.36);
        assert!(brown_dwarf.red > 0.0 && brown_dwarf.red < 0.10, "Brown dwarf must be very dim ember");
        assert!(brown_dwarf.green > 0.0 && brown_dwarf.green < brown_dwarf.red);
        assert!(brown_dwarf.blue < brown_dwarf.green);

        // 4. Crimson red ember phase (T_eff ≈ 1,800 K, e.g. Earth at D = 6.25):
        let crimson = planet_blueshifted_thermal_emission(288.0, 6.25);
        assert!(crimson.red > 0.15 && crimson.red < 2.0);
        assert!(crimson.red > crimson.green);

        // 5. Incandescent orange phase (T_eff ≈ 3,600 K, e.g. Jupiter at D = 22.0):
        let orange = planet_blueshifted_thermal_emission(165.0, 22.0);
        assert!(orange.red > orange.green);
        assert!(orange.green > orange.blue);

        // 6. High relativistic blue phase (T_eff ≈ 12,000 K, e.g. Jupiter at D = 73.0):
        let blue = planet_blueshifted_thermal_emission(165.0, 73.0);
        assert!(blue.blue > blue.red, "Ultra-relativistic blueshift must shift to blue");
    }

    #[test]
    fn test_cmb_dipole_forward_optics() {
        // Rest state (gamma = 1.0, beta = 0.0): isotropic 2.73 K microwaves, completely dark in visible band
        let (temp_0, col_0, int_0) = cmb_dipole_forward_optics(1.0, 0.0);
        assert!((temp_0 - 2.7255).abs() < 1e-3);
        assert_eq!(col_0.red, 0.0);
        assert_eq!(col_0.green, 0.0);
        assert_eq!(col_0.blue, 0.0);
        assert_eq!(int_0, 0.0);

        // Sub-relativistic speed (gamma = 50.0, beta = 0.9998): T' ~ 272 K <= 600 K, still infrared/invisible
        let (temp_50, col_50, int_50) = cmb_dipole_forward_optics(50.0, 0.9998);
        assert!(temp_50 < 600.0);
        assert_eq!(col_50.red, 0.0);
        assert_eq!(int_50, 0.0);

        // Extreme relativistic boost (gamma = 163.0, beta = 0.999981): T' ~ 888 K, crimson ember halo emerges
        let (temp_163, col_163, int_163) = cmb_dipole_forward_optics(163.0, 0.999981);
        assert!(temp_163 > 800.0 && temp_163 < 950.0);
        assert!(col_163.red > 0.0);
        assert_eq!(col_163.blue, 0.0); // Infrared edge: pure red/crimson
        assert!(int_163 > 0.10);

        // Ultra-relativistic boost (gamma = 1,000.0, beta = 0.9999995): T' ~ 5,450 K, incandescent solar white
        let (temp_1000, col_1000, int_1000) = cmb_dipole_forward_optics(1000.0, 0.9999995);
        assert!(temp_1000 > 5000.0);
        assert!(col_1000.red > 0.8 && col_1000.green > 0.7 && col_1000.blue > 0.5);
        assert!(int_1000 > 5.0);

        // Super-relativistic boost (gamma = 4,000.0): T' > 20,000 K, dazzling electric violet-blue
        let (temp_4000, col_4000, int_4000) = cmb_dipole_forward_optics(4000.0, 0.9999999);
        assert!(temp_4000 > 20000.0);
        assert_eq!(col_4000.blue, 1.0);
        assert!(col_4000.blue > col_4000.red);
        assert!(int_4000 > 15.0);
    }

    #[test]
    fn test_relativistic_background_rainbow() {
        // Sub-relativistic speed (beta = 0.28): 100% pitch black everywhere
        let low_speed = relativistic_background_rainbow(45.0, 0.28, 0.35, 1.04);
        assert_eq!(low_speed.red, 0.0);
        assert_eq!(low_speed.green, 0.0);
        assert_eq!(low_speed.blue, 0.0);

        // At beta = 0.8082 (ScienceClic Screenshot 1 speed):
        // 1. Inside ring (theta = 10 deg): pitch black space
        let inside = relativistic_background_rainbow(10.0, 0.8082, 0.45, 1.70);
        assert_eq!(inside.red, 0.0);
        assert_eq!(inside.green, 0.0);
        assert_eq!(inside.blue, 0.0);

        // 2. Inner edge of ring (theta = 38 deg): Electric Blue / Cyan
        let blue_edge = relativistic_background_rainbow(38.0, 0.8082, 0.45, 1.70);
        assert!(blue_edge.blue > 0.2);

        // 3. Middle of ring (theta = 48 deg): Emerald Green dominance
        let green_mid = relativistic_background_rainbow(48.0, 0.8082, 0.45, 1.70);
        assert!(green_mid.green > 0.2);

        // 4. Outer edge of ring (theta = 60 deg): Orange / Scarlet Red
        let red_edge = relativistic_background_rainbow(60.0, 0.8082, 0.45, 1.70);
        assert!(red_edge.red > 0.2);
        assert_eq!(red_edge.blue, 0.0);

        // 5. Outside ring (theta = 85 deg): pitch black space
        let outside = relativistic_background_rainbow(85.0, 0.8082, 0.45, 1.70);
        assert_eq!(outside.red, 0.0);
        assert_eq!(outside.green, 0.0);
        assert_eq!(outside.blue, 0.0);

        // Continuous contraction without artificial limit:
        // - At beta = 0.80c: wide on side (~49°)
        // - At beta = 0.9988c: crunch forward (~14°)
        // - At beta = 0.99999c: tight halo (<5°)
        // - At beta = 0.999999c: thin needle ring (<3°)
        let (th_80, dth_80) = relativistic_rainbow_ring_params(0.8082);
        let (th_9988, dth_9988) = relativistic_rainbow_ring_params(0.9988);
        let (th_99999, dth_99999) = relativistic_rainbow_ring_params(0.99999);
        let (th_999999, dth_999999) = relativistic_rainbow_ring_params(0.999999);

        assert!(th_80 > 40.0, "At 0.80c ring must be wide on side, got {}", th_80);
        assert!(th_9988 < 20.0, "At 0.9988c ring must crunch to front, got {}", th_9988);
        assert!(th_99999 < 6.0, "At 0.99999c ring must continue crunching, got {}", th_99999);
        assert!(th_999999 < 3.5, "At 0.999999c ring must reach thin needle halo, got {}", th_999999);

        // Half-thickness must thin proportionally as speed approaches c
        assert!(dth_80 > 10.0);
        assert!(dth_9988 < dth_80);
        assert!(dth_99999 < dth_9988);
        assert!(dth_999999 < 1.0, "At ultra-relativistic speed thickness must be < 1.0 deg, got {}", dth_999999);

        // Continuous precision test across gamma = 2360 to 4100 (where float32 quantization stalls):
        // 64-bit rapidity zeta guarantees strictly monotonic shrinking with zero stalls/jumps
        let zeta_2360 = (2360.0_f64).acosh();
        let zeta_3000 = (3000.0_f64).acosh();
        let zeta_4100 = (4100.0_f64).acosh();
        let (th_2360, _) = relativistic_rainbow_ring_params_from_zeta(zeta_2360);
        let (th_3000, _) = relativistic_rainbow_ring_params_from_zeta(zeta_3000);
        let (th_4100, _) = relativistic_rainbow_ring_params_from_zeta(zeta_4100);
        assert!(th_2360 > th_3000, "Must shrink between gamma=2360 and gamma=3000, got {} vs {}", th_2360, th_3000);
        assert!(th_3000 > th_4100, "Must shrink between gamma=3000 and gamma=4100, got {} vs {}", th_3000, th_4100);
    }

    #[test]
    fn test_relativistic_rainbow_color_radial_spectrum() {
        // Inner edge (u = 0.0): alpha 0, completely dark
        let c0 = relativistic_rainbow_color_at_u(0.0, 0.45);
        assert_eq!(c0.alpha, 0.0);
        assert_eq!(c0.red, 0.0);
        assert_eq!(c0.green, 0.0);
        assert_eq!(c0.blue, 0.0);

        // Blue edge (u = 0.15): royal blue
        let c_blue = relativistic_rainbow_color_at_u(0.15, 0.45);
        assert!(c_blue.blue > 0.3);
        assert_eq!(c_blue.red, 0.0);

        // Green middle (u = 0.45): emerald green
        let c_green = relativistic_rainbow_color_at_u(0.45, 0.45);
        assert!(c_green.green > 0.3);

        // Red outer edge (u = 0.90): deep red
        let c_red = relativistic_rainbow_color_at_u(0.90, 0.45);
        assert!(c_red.red > 0.3);
        assert_eq!(c_red.blue, 0.0);

        // Outer boundary (u = 1.0): alpha 0, completely dark
        let c1 = relativistic_rainbow_color_at_u(1.0, 0.45);
        assert_eq!(c1.alpha, 0.0);
        assert_eq!(c1.red, 0.0);
        assert_eq!(c1.green, 0.0);
        assert_eq!(c1.blue, 0.0);

        // Out of bounds (u < 0 or u > 1)
        assert_eq!(relativistic_rainbow_color_at_u(-0.1, 0.45).alpha, 0.0);
        assert_eq!(relativistic_rainbow_color_at_u(1.1, 0.45).alpha, 0.0);
    }

    #[test]
    fn test_paczynski_wiita_gravity_planetary_and_horizon_limits() {
        let earth_mass = 5.9722e24; // kg
        let earth_radius = 6_371_000.0; // m
        let c = REAL_C;

        let body_pos = DVec3::ZERO;
        // Surface test
        let shuttle_surf = DVec3::new(earth_radius, 0.0, 0.0);
        let g_surf = paczynski_wiita_gravity(shuttle_surf, body_pos, earth_mass, earth_radius, c);
        let g_mag = g_surf.length();
        // Earth standard surface gravity ~ 9.82 m/s²
        assert!((g_mag - 9.82).abs() < 0.05, "Surface gravity should be ~9.82 m/s², got {}", g_mag);
        assert!(g_surf.x < 0.0, "Gravity vector must point towards body at origin");

        // High orbit test (2 * R_earth): should follow inverse-square law (~ g / 4)
        let shuttle_orbit = DVec3::new(earth_radius * 2.0, 0.0, 0.0);
        let g_orbit = paczynski_wiita_gravity(shuttle_orbit, body_pos, earth_mass, earth_radius, c);
        assert!((g_orbit.length() - (g_mag / 4.0)).abs() < 0.05);

        // Planetary interior test (halfway to core): should linearly scale to g / 2
        let shuttle_interior = DVec3::new(earth_radius * 0.5, 0.0, 0.0);
        let g_int = paczynski_wiita_gravity(shuttle_interior, body_pos, earth_mass, earth_radius, c);
        assert!((g_int.length() - (g_mag * 0.5)).abs() < 0.05);

        // Core test (dist = 0): should be 0
        let g_core = paczynski_wiita_gravity(DVec3::ZERO, body_pos, earth_mass, earth_radius, c);
        assert_eq!(g_core, DVec3::ZERO);

        // Black hole horizon limit test (M = 10 solar masses, r -> r_s)
        let bh_mass = 10.0 * 1.9885e30;
        let r_s = 2.0 * GRAVITATIONAL_CONSTANT * bh_mass / (c * c);
        // At 1.01 * r_s, effective distance is 0.01 * r_s, acceleration diverges immensely
        let shuttle_bh = DVec3::new(r_s * 1.01, 0.0, 0.0);
        let g_bh = paczynski_wiita_gravity(shuttle_bh, body_pos, bh_mass, 0.0, c);
        assert!(g_bh.length() > 1e12, "Gravity near event horizon must diverge");
    }

    #[test]
    fn test_integrate_relativistic_acceleration_speed_of_light_limit() {
        let c = DEMO_C; // 5000 m/s
        let mut rapidity = DVec3::ZERO;
        let accel = DVec3::new(100_000.0, 0.0, 0.0); // Extreme acceleration (100,000 m/s²)
        let dt = 1.0; // 1 second

        // Accelerate for 100 seconds
        for _ in 0..100 {
            rapidity = integrate_relativistic_acceleration(rapidity, accel, dt, c);
        }

        // Coordinate velocity v = c * tanh(zeta)
        let v = c * rapidity.length().tanh();
        assert!(v < c, "Coordinate velocity must NEVER reach or exceed c (got {} vs c = {})", v, c);
        assert!(v > c * 0.9999, "Velocity should approach c asymptotically");
    }

    #[test]
    fn test_time_scale_presets_stepping() {
        assert!(!TIME_SCALE_PRESETS.is_empty(), "TIME_SCALE_PRESETS must not be empty");
        // Verify presets are strictly ascending
        for pair in TIME_SCALE_PRESETS.windows(2) {
            assert!(pair[0] < pair[1], "TIME_SCALE_PRESETS must be strictly ascending");
        }

        // Stepping down from max preset walks every entry down to min preset and clamps there
        let max_s = *TIME_SCALE_PRESETS.last().unwrap();
        let min_s = *TIME_SCALE_PRESETS.first().unwrap();
        let mut s = max_s;
        for &expected in TIME_SCALE_PRESETS.iter().rev().skip(1) {
            s = step_time_scale_down(s);
            assert!((s - expected).abs() < 1e-9, "Expected {}, got {}", expected, s);
        }
        assert!((step_time_scale_down(s) - min_s).abs() < 1e-9, "Min preset must clamp");

        // Stepping up from min preset walks every entry up to max preset and clamps there
        s = min_s;
        for &expected in TIME_SCALE_PRESETS.iter().skip(1) {
            s = step_time_scale_up(s);
            assert!((s - expected).abs() < 1e-9, "Expected {}, got {}", expected, s);
        }
        assert!((step_time_scale_up(s) - max_s).abs() < 1e-9, "Max preset must clamp");
    }

    #[test]
    fn test_exact_doppler_and_aberration_stability_at_extreme_gamma() {
        // 1. Extreme Lorentz factor gamma ~ 56,356 and 17.6M: aft Sol must redshift smoothly to ~0 K
        // without f32 cancellation spikes (previously jumped 6 K -> 21 K -> 1581 K).
        let zeta_56k = (56_356.392_f64).acosh();
        let rap_56k = DVec3::new(0.0, 0.0, -zeta_56k);
        let d_aft_56k = relativistic_doppler_factor_from_rapidity(DVec3::Z, rap_56k);
        let t_aft_56k = 5778.0 * d_aft_56k;
        assert!(
            t_aft_56k < 0.1,
            "Sol directly behind ship at gamma=56,356 must be ~0.05 K, got {} K",
            t_aft_56k
        );

        let zeta_17m = (17_670_947.446_f64).acosh();
        let rap_17m = DVec3::new(0.0, 0.0, -zeta_17m);
        let d_aft_17m = relativistic_doppler_factor_from_rapidity(DVec3::Z, rap_17m);
        assert!(
            5778.0 * d_aft_17m < 1e-3,
            "Sol directly behind ship at gamma=17.6M must be < 0.001 K, got {} K",
            5778.0 * d_aft_17m
        );
        // Forward apex must equal 2 * gamma
        let d_fwd_17m = relativistic_doppler_factor_from_rapidity(DVec3::NEG_Z, rap_17m);
        assert!((d_fwd_17m / (2.0 * 17_670_947.446) - 1.0).abs() < 1e-6);

        // 2. Smoothness of aberrate_direction_from_rapidity for Sol 3 ly behind & 1 AU to the right
        // while accelerating continuously near c (no left/right jitter).
        let ly = 9.460_730_472_580_8e15_f64;
        let au = 149_597_870_700.0_f64;
        let to_sol = DVec3::new(au, 0.0, 3.0 * ly).normalize();
        let mut prev_fwd_cos = aberrate_direction_from_rapidity(to_sol, DVec3::new(0.0, 0.0, -12.0)).dot(DVec3::NEG_Z);
        for step in 1..=60 {
            let z = 12.0 + step as f64 * 0.05;
            let obs = aberrate_direction_from_rapidity(to_sol, DVec3::new(0.0, 0.0, -z));
            assert!(obs.x > 0.0 && obs.x.is_finite(), "Aberrated Sol must stay smoothly on the right (+X)");
            let fwd_cos = obs.dot(DVec3::NEG_Z);
            // As rapidity increases, Sol sweeps monotonically forward from aft toward -Z without jittering
            assert!(
                fwd_cos >= prev_fwd_cos - 1e-12,
                "Aberrated Sol must sweep smoothly forward while accelerating (prev={}, curr={})",
                prev_fwd_cos,
                fwd_cos
            );
            prev_fwd_cos = fwd_cos;
        }
    }

    #[test]
    fn test_step1_spectral_ray_library_and_shader_registration() {
        // 1. Exact inverse aberration round-trip up to extreme Lorentz factors (gamma = 30,000)
        for &gamma in &[1.0_f64, 2.539, 100.0, 30_000.0] {
            let zeta = gamma.acosh();
            let rapidity = DVec3::new(0.0, 0.0, -zeta);
            for rest_dir in [
                DVec3::new(0.0, 0.0, -1.0),
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::new(0.3, -0.5, 0.8).normalize(),
                DVec3::new(-0.2, 0.7, -0.68).normalize(),
            ] {
                let obs = aberrate_direction_from_rapidity(rest_dir, rapidity);
                let recovered = unaberrate_direction_from_rapidity(obs, rapidity);
                assert!(
                    (recovered - rest_dir).length() < 1e-10,
                    "Inverse aberration round-trip failed at gamma={}: rest={:?}, obs={:?}, rec={:?}",
                    gamma,
                    rest_dir,
                    obs,
                    recovered
                );
            }
        }

        // 2. Schwarzschild gravitational redshift / blueshift bounds
        let r_s = 3_000.0_f64;
        // Distant observer looking at neutron star surface (r_emit = 3 * r_s): sqrt(1 - 1/3) = sqrt(2/3)
        let d_ns = gravitational_redshift_factor(1.0e12, 3.0 * r_s, r_s);
        assert!((d_ns - (2.0_f64 / 3.0).sqrt()).abs() < 1e-6);
        // Deep-well observer looking out at distant star: exact reciprocal blueshift
        let d_out = gravitational_redshift_factor(3.0 * r_s, 1.0e12, r_s);
        assert!((d_ns * d_out - 1.0).abs() < 1e-6);

        // 3. Astronomical-scale precision-safe ray-sphere intersection (100 AU distance, Earth radius)
        let au = 149_597_870_700.0_f64;
        let center = DVec3::new(0.0, 0.0, -100.0 * au);
        let r_earth = 6_371_000.0_f64;
        let hit = intersect_ray_sphere(DVec3::ZERO, DVec3::NEG_Z, center, r_earth)
            .expect("Direct ray at 100 AU must hit Earth cleanly without f64 cancellation");
        assert!(((hit.0 - (100.0 * au - r_earth)).abs()) < 1.0);
        assert!(((hit.1 - (100.0 * au + r_earth)).abs()) < 1.0);
        // Grazing miss just outside radius
        let miss_dir = DVec3::new(r_earth * 1.01, 0.0, -100.0 * au).normalize();
        assert!(intersect_ray_sphere(DVec3::ZERO, miss_dir, center, r_earth).is_none());

        // 4. Spectral reflected sunlight: identity at D = 1.0, blueshift shifts hue strongly blue
        //    (and brightens NIR-reflective land/clouds under D^3 beaming), redshift shifts red & dims
        let terra_ocean = Vec3::new(0.08, 0.25, 0.65);
        assert_eq!(spectral_reflected_sunlight_rgb(terra_ocean, 1.0), terra_ocean);
        let shifted_blue = spectral_reflected_sunlight_rgb(terra_ocean, 2.0);
        assert!(shifted_blue.z > shifted_blue.x && shifted_blue.z > shifted_blue.y);
        let terra_land = Vec3::new(0.40, 0.48, 0.25);
        let shifted_land = spectral_reflected_sunlight_rgb(terra_land, 2.0);
        assert!(shifted_land.z > shifted_land.x && shifted_land.z > terra_land.z);
        let shifted_red = spectral_reflected_sunlight_rgb(terra_ocean, 0.35);
        assert!(shifted_red.x > shifted_red.z && shifted_red.length() < terra_ocean.length());

        // 5. RelativisticShadersPlugin registers both WGSL libraries in Bevy's Assets<Shader>
        let mut app = App::new();
        app.init_resource::<Assets<Shader>>();
        app.add_plugins(RelativisticShadersPlugin);
        let shaders = app.world().resource::<Assets<Shader>>();
        assert!(shaders.get(&SPECTRAL_SHADER_HANDLE).is_some(), "spectral.wgsl must be registered");
        assert!(shaders.get(&RELATIVITY_RAY_SHADER_HANDLE).is_some(), "relativity_ray.wgsl must be registered");
    }

    #[test]
    fn test_step2_exact_penrose_bounding_cone() {
        // 1. Direct approach to Terra at ALT = 73.8 km, beta = 0.919169:
        //    Exact Penrose apparent angular diameter must be 40.0 deg (half-angle ~20.0 deg).
        let r_terra = 6_371_000.0_f64;
        let d_approach = r_terra + 73_800.0;
        let beta = 0.919_169_f64;
        let zeta = beta.atanh();
        let rapidity = DVec3::new(0.0, 0.0, -zeta);
        let (center_dir, alpha_prime) = exact_penrose_bounding_cone(r_terra, d_approach, DVec3::NEG_Z, rapidity);
        assert!((center_dir - DVec3::NEG_Z).length() < 1e-12);
        let full_diam_deg = (2.0 * alpha_prime).to_degrees();
        assert!(
            (full_diam_deg - 40.0).abs() < 0.2,
            "Approaching Terra at 0.919c, 73.8 km alt must subtend ~40.0 deg Penrose disk, got {:.3} deg",
            full_diam_deg
        );

        // 2. Off-axis (45 deg, 90 deg transverse) and rear antapex (175 deg straddling -beta_hat)
        //    bounding cones must strictly enclose 100% of aberrated limb rays on the sphere.
        for &(theta_deg, dist) in &[(45.0_f64, 15_000_000.0), (90.0, 12_000_000.0), (175.0, 30_000_000.0)] {
            let theta = theta_deg.to_radians();
            let c_hat = DVec3::new(theta.sin(), 0.0, -theta.cos()).normalize();
            let alpha = (r_terra / dist).asin();
            let (p_dir, p_half) = exact_penrose_bounding_cone(r_terra, dist, c_hat, rapidity);

            // Sample 16 rays around the rest limb ring of the sphere and verify every aberrated
            // limb ray sits at angular distance == p_half from p_dir.
            let up = DVec3::Y;
            let right = c_hat.cross(up).normalize();
            let true_up = right.cross(c_hat).normalize();
            for k in 0..16 {
                let phi = (k as f64) * std::f64::consts::TAU / 16.0;
                let limb_rest = (c_hat * alpha.cos() + (right * phi.cos() + true_up * phi.sin()) * alpha.sin()).normalize();
                let limb_obs = aberrate_direction_from_rapidity(limb_rest, rapidity);
                let ang_from_center = limb_obs.dot(p_dir).clamp(-1.0, 1.0).acos();
                assert!(
                    (ang_from_center - p_half).abs() < 1e-7,
                    "Penrose limb circle mismatch at theta={} deg, phi={}: got {:.6} vs {:.6}",
                    theta_deg,
                    phi,
                    ang_from_center,
                    p_half
                );
            }
        }

        // 3. Rest limit (rapidity = 0) equals exact Euclidean cone (c_hat, asin(R / d))
        let (rest_dir, rest_alpha) = exact_penrose_bounding_cone(r_terra, 20_000_000.0, DVec3::X, DVec3::ZERO);
        assert!((rest_dir - DVec3::X).length() < 1e-12);
        assert!((rest_alpha - (r_terra / 20_000_000.0).asin()).abs() < 1e-12);
    }

    #[test]
    fn test_exact_relative_rapidity_and_smooth_blue_spectral_shift() {
        // 1. At gamma = 229,042 (216 ly from Terra), Terra's 30 km/s perpendicular orbital velocity
        //    must NEVER tilt the ship's aberration apex by ~0.00044 deg (which slingshotted Terra
        //    across the 0.0005 deg searchlight beam every 13 seconds).
        let gamma = 229_042.0_f64;
        let zeta = gamma.acosh();
        let ship_rap = DVec3::new(0.0, 0.0, -zeta);
        let ship_beta = zeta.tanh();
        let ship_vel = DVec3::new(0.0, 0.0, -ship_beta * REAL_C);
        let earth_vel_perp = DVec3::new(29_780.0, 0.0, 0.0);

        let rel_rap = exact_relative_rapidity(ship_rap, ship_vel, ship_beta, gamma, earth_vel_perp, REAL_C);
        let tilt_rad = rel_rap.normalize().cross(DVec3::NEG_Z).length();
        assert!(
            tilt_rad < 1e-8,
            "At gamma=229,042, perpendicular 30 km/s orbit must tilt aberration apex < 1e-8 rad, got {:.3e} rad",
            tilt_rad
        );

        // 2. Comoving at low speed (hovering beside Terra at 30 km/s): exact zero relative rapidity
        let hover_rap = rapidity_from_velocity(earth_vel_perp, REAL_C);
        let hover_beta = hover_rap.length().tanh();
        let hover_gamma = hover_rap.length().cosh();
        let rel_hover = exact_relative_rapidity(
            hover_rap,
            earth_vel_perp,
            hover_beta,
            hover_gamma,
            earth_vel_perp,
            REAL_C,
        );
        assert!(rel_hover.length() < 1e-12, "Comoving observer must have zero relative rapidity");

        // 3. Blue Rayleigh sky at D = 1.25 must stay smoothly blue (R < G < B) without a fake magenta spike
        let blue_sky = Vec3::new(0.16, 0.42, 1.0);
        let shifted = spectral_reflected_sunlight_rgb(blue_sky, 1.25);
        assert!(
            shifted.x < shifted.y && shifted.y < shifted.z,
            "Rayleigh blue sky at D=1.25 must stay monotonic blue (no fake NIR magenta band), got {:?}",
            shifted
        );

        // 4. Strong blueshift (D = 5.27 at 93.05% c and D = 8.0) on sunlit Jupiter clouds must
        //    stay brighter in perceived luminance than at rest (no premature darkening before thermal IR)
        let jupiter_cloud = Vec3::new(0.55, 0.45, 0.33);
        let luma = |c: Vec3| 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        let rest_y = luma(jupiter_cloud);
        for &d in &[2.0_f32, 5.27, 8.0] {
            let shifted_jup = spectral_reflected_sunlight_rgb(jupiter_cloud, d);
            let shifted_y = luma(shifted_jup);
            assert!(
                shifted_y > rest_y && shifted_jup.z > shifted_jup.y && shifted_jup.y > shifted_jup.x,
                "Sunlit Jupiter at D={} must stay brighter icy blue-white than rest (rest Y={:.3}, got {:?} Y={:.3})",
                d,
                rest_y,
                shifted_jup,
                shifted_y
            );
        }
    }

    /// Reference 4x4 pure Lorentz boost matrix `L(zeta)` transforming a 4-vector `(t, x, y, z)` from
    /// a frame at rest in `S_boost` to `S_0` (so `L(zeta) * (1, 0) = (cosh z, sinh z * n)`).
    fn lorentz_boost_matrix_4x4(rapidity: DVec3) -> [[f64; 4]; 4] {
        let z = rapidity.length();
        if z < 1e-14 {
            return [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
        }
        let n = rapidity / z;
        let g = z.cosh();
        let sh = z.sinh();
        let gm1 = g - 1.0;
        let nv = [n.x, n.y, n.z];
        let mut m = [[0.0_f64; 4]; 4];
        m[0][0] = g;
        for i in 0..3 {
            m[0][i + 1] = sh * nv[i];
            m[i + 1][0] = sh * nv[i];
            for j in 0..3 {
                let delta = if i == j { 1.0 } else { 0.0 };
                m[i + 1][j + 1] = delta + gm1 * nv[i] * nv[j];
            }
        }
        m
    }

    fn spatial_rot_matrix_4x4(q: DQuat) -> [[f64; 4]; 4] {
        let ex = q * DVec3::X;
        let ey = q * DVec3::Y;
        let ez = q * DVec3::Z;
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, ex.x, ey.x, ez.x],
            [0.0, ex.y, ey.y, ez.y],
            [0.0, ex.z, ey.z, ez.z],
        ]
    }

    fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
        let mut c = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    c[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        c
    }

    #[test]
    fn test_step11_exact_3d_lorentz_boost_composition_and_wigner_rotation() {
        // 1. Verify FULL 4x4 Minkowski matrix identity:
        //      L(-zeta_2) * L(zeta_1) == R_wigner * L(rel_rapidity_obs)
        //    across arbitrary 3D non-collinear speeds (low speed, 0.9c perp, 0.99c oblique, head-on, comoving).
        let test_pairs: &[(DVec3, DVec3)] = &[
            // Slow orbital vs relativistic ship
            (DVec3::new(0.0, 0.0, -2.5), DVec3::new(1e-4, 2e-5, -5e-5)),
            // Two ships at 0.90c perpendicular (classic strong Thomas-Wigner rotation ~42.88 deg)
            (DVec3::new(0.9_f64.atanh(), 0.0, 0.0), DVec3::new(0.0, 0.9_f64.atanh(), 0.0)),
            // Oblique 3D relativistic flyby (0.85c vs 0.95c at arbitrary 3D angles)
            (
                DVec3::new(0.4, -0.7, 1.1).normalize() * 0.85_f64.atanh(),
                DVec3::new(-0.6, 0.5, 0.3).normalize() * 0.95_f64.atanh(),
            ),
            // Ultra-relativistic oblique (0.999c vs 0.995c)
            (
                DVec3::new(1.0, 0.3, -0.5).normalize() * 0.999_f64.atanh(),
                DVec3::new(-0.2, 0.9, 0.4).normalize() * 0.995_f64.atanh(),
            ),
            // Head-on relativistic collision (0.9c vs -0.9c -> exact beta_rel = 1.8 / 1.81)
            (DVec3::new(0.9_f64.atanh(), 0.0, 0.0), DVec3::new(-0.9_f64.atanh(), 0.0, 0.0)),
            // Exact comoving at 0.9999c (cancellation-free zero)
            (DVec3::new(0.0, 0.0, 5.3), DVec3::new(0.0, 0.0, 5.3)),
            // Target moving fast while observer is stationary
            (DVec3::ZERO, DVec3::new(0.0, 0.0, 2.2)),
            // Observer moving fast while target is stationary
            (DVec3::new(0.0, -3.1, 0.0), DVec3::ZERO),
        ];

        for &(z1, z2) in test_pairs {
            let frame = compose_relative_lorentz_frame(z1, z2);
            let lhs = mat4_mul(lorentz_boost_matrix_4x4(-z2), lorentz_boost_matrix_4x4(z1));
            let rhs = mat4_mul(
                spatial_rot_matrix_4x4(frame.wigner_rotation),
                lorentz_boost_matrix_4x4(frame.rel_rapidity_obs),
            );
            let scale = frame.rel_gamma.max(1.0);
            for i in 0..4 {
                for j in 0..4 {
                    let err = (lhs[i][j] - rhs[i][j]).abs();
                    assert!(
                        err <= 1e-10 * scale,
                        "4x4 Lorentz identity mismatch at ({i},{j}) for z1={z1:?}, z2={z2:?}: lhs={} rhs={} err={err:.3e}",
                        lhs[i][j],
                        rhs[i][j]
                    );
                }
            }
            // Verify Wigner rotation maps observer-frame relative rapidity onto target-frame relative rapidity
            let mapped = frame.wigner_rotation * frame.rel_rapidity_obs;
            assert!(
                (mapped - frame.rel_rapidity_body).length() <= 1e-11 * frame.rel_rapidity_obs.length().max(1.0),
                "R_wigner * rel_rapidity_obs must equal rel_rapidity_body ({:?} vs {:?})",
                mapped,
                frame.rel_rapidity_body
            );
        }

        // 2. Verify exact Einstein velocity addition for 0.9c head-on vs 0.9c: beta_rel = 1.8 / 1.81
        let z09 = 0.9_f64.atanh();
        let head_on = compose_relative_lorentz_frame(DVec3::new(z09, 0.0, 0.0), DVec3::new(-z09, 0.0, 0.0));
        let beta_rel = head_on.rel_rapidity_obs.length().tanh();
        assert!((beta_rel - (1.8 / 1.81)).abs() < 1e-14);
        assert!((head_on.rel_rapidity_obs.length() - 2.0 * z09).abs() < 1e-13);

        // 3. Verify exact Thomas-Wigner angle for perpendicular 0.9c x 0.9c boosts (~42.88 deg)
        let perp = compose_relative_lorentz_frame(DVec3::new(z09, 0.0, 0.0), DVec3::new(0.0, z09, 0.0));
        let expected_wigner_rad = 2.0 * ((0.5 * z09).tanh().powi(2)).atan();
        let (_, actual_angle) = perp.wigner_rotation.to_axis_angle();
        assert!(
            (actual_angle - expected_wigner_rad).abs() < 1e-12,
            "Perp 0.9c x 0.9c Wigner angle must be {:.6} rad, got {:.6} rad",
            expected_wigner_rad,
            actual_angle
        );

        // 4. Verify extreme gamma = 70 billion comoving cancellation-free zero (no NaN / Inf)
        let z_warp = (7.0e10_f64).acosh();
        let comoving_warp = compose_relative_lorentz_frame(
            DVec3::new(0.0, 0.0, -z_warp),
            DVec3::new(0.0, 0.0, -z_warp),
        );
        assert!(comoving_warp.rel_rapidity_obs.length() < 1e-12);
        assert!((comoving_warp.rel_gamma - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_step13_exact_lorentz_contraction_retarded_time_and_terrell_penrose() {
        let c = REAL_C;

        // 1. Exact cancellation-free retarded light-time equation: c * dt == ||rel_pos - v * dt||
        let cases: &[(DVec3, DVec3)] = &[
            (DVec3::new(1.0e8, 0.0, 0.0), DVec3::ZERO),
            (DVec3::new(1.0e8, 0.0, 0.0), DVec3::new(-0.90 * c, 0.0, 0.0)), // head-on approaching
            (DVec3::new(1.0e8, 0.0, 0.0), DVec3::new(0.90 * c, 0.0, 0.0)),  // tail-on receding
            (DVec3::new(86.6025403784, 100.0, 0.0), DVec3::new(0.866025403784 * c, 0.0, 0.0)), // abeam
            (DVec3::new(-5.0e7, 8.0e7, 3.0e7), DVec3::new(0.6 * c, -0.5 * c, 0.3 * c)),        // 3D oblique
        ];
        for &(rel_pos, vel) in cases {
            let dt = solve_retarded_emission_time_offset(rel_pos, vel, c);
            assert!(dt > 0.0);
            let emitted_dist = (rel_pos - vel * dt).length();
            let err = (emitted_dist - c * dt).abs() / emitted_dist.max(1.0);
            assert!(
                err < 1e-12,
                "Retarded light-time residual too large ({err:.3e}) for rel_pos={rel_pos:?}, vel={vel:?}"
            );
        }

        // 2. Curved relativistic circular orbit (v = 0.25 c) Newton-Raphson retarded emission solver
        let r_orb = 1.0e9_f64;
        let omega = (0.25 * c) / r_orb;
        let obs_pos = DVec3::new(0.0, 0.0, 5.0 * r_orb);
        let t_now = 12.345_f64;
        let eval_orbit = |t: f64| -> (DVec3, DVec3) {
            let ang = omega * t;
            let p = DVec3::new(r_orb * ang.cos(), r_orb * ang.sin(), 0.0);
            let v = DVec3::new(-r_orb * omega * ang.sin(), r_orb * omega * ang.cos(), 0.0);
            (p, v)
        };
        let (p_ret, v_ret, dt_ret) = solve_retarded_kepler_emission_state(obs_pos, t_now, c, eval_orbit);
        let dist_ret = (p_ret - obs_pos).length();
        assert!(
            ((dist_ret - c * dt_ret).abs() / dist_ret) < 1e-11,
            "Curved-orbit retarded state failed light-cone check: dist={dist_ret}, c*dt={}",
            c * dt_ret
        );
        assert!((v_ret.length() - 0.25 * c).abs() < 1e-3);

        // 3. Classic Einstein-Terrell-Penrose cube flyby (beta = sqrt(3)/2, gamma = 2.0, y0 = 100 m):
        //    At t0 = 0 the cube center is at (+86.60254, +100, 0) moving along +X at beta = 0.8660254 c,
        //    so its retarded emission at t = -100/c happened directly abeam at (0, +100, 0).
        let beta = (0.75_f64).sqrt();
        let gamma = 2.0_f64;
        let v_body = DVec3::new(beta * c, 0.0, 0.0);
        let ro_univ = DVec3::new(-beta * 100.0, -100.0, 0.0); // x_cam - x_body(0)
        let ro_body = lorentz_boost_offset_to_body_rest_frame(ro_univ, v_body, c);
        assert!((ro_body.x - (-gamma * beta * 100.0)).abs() < 1e-9);
        assert!((ro_body.y - (-100.0)).abs() < 1e-9);

        let frame = compose_relative_lorentz_frame(DVec3::ZERO, rapidity_from_velocity(v_body, c));
        // Observer looks straight abeam (+Y): un-aberrate into body rest frame via exact inverse aberration
        let obs_dir = DVec3::Y;
        let d_rest = aberrate_direction_from_rapidity(obs_dir, -frame.rel_rapidity_obs);
        let d_body = frame.wigner_rotation * d_rest;
        // Ray enters body rest frame at exact 60 deg = asin(beta) revealing the rear -X face.
        assert!((d_body.x - beta).abs() < 1e-12);
        assert!((d_body.y - 0.5).abs() < 1e-12);
        // Ray hits exact cube center (0, 0, 0) at proper distance t_hit_body = 200 m.
        let t_hit_body = -ro_body.dot(d_body);
        let miss = (ro_body + d_body * t_hit_body).length();
        assert!((t_hit_body - 200.0).abs() < 1e-10);
        assert!(miss < 1e-10, "Terrell-Penrose abeam ray missed cube center by {miss:.3e} m");
        // Exact universal retarded light-travel depth: t_hit_0 = t_hit_body * gamma * (1 - beta . d_body) == 100 m.
        let t_hit_univ = t_hit_body * gamma * (1.0 - (v_body / c).dot(d_body));
        assert!((t_hit_univ - 100.0).abs() < 1e-10);

        // 4. Dual-relativistic non-collinear flyby with strong Thomas-Wigner rotation:
        //    Observer moving at 0.85 c along +Z, body moving at 0.85 c along +X.
        let v_ship = DVec3::new(0.0, 0.0, 0.85 * c);
        let v_obj = DVec3::new(0.85 * c, 0.0, 0.0);
        let z_ship = rapidity_from_velocity(v_ship, c);
        let z_obj = rapidity_from_velocity(v_obj, c);
        let dual_frame = compose_relative_lorentz_frame(z_ship, z_obj);
        let (_, wigner_angle) = dual_frame.wigner_rotation.to_axis_angle();
        assert!(wigner_angle > 0.5, "Expected strong > 28 deg Wigner rotation, got {wigner_angle:.4} rad");

        let rel_now = DVec3::new(1.2e6, 2.5e6, -1.8e6); // x_obj(0) - x_ship(0)
        let dt_exact = solve_retarded_emission_time_offset(rel_now, v_obj, c);
        let dir_univ_ret = (rel_now - v_obj * dt_exact).normalize();
        // Observed direction in S_ship of the exact retarded center ray from S_0:
        let obs_center_exact = aberrate_direction_from_rapidity(dir_univ_ret, z_ship);

        // Run the exact GPU + CPU Lorentz-boosted BVH pipeline:
        let ro_obj_body = lorentz_boost_offset_to_body_rest_frame(-rel_now, v_obj, c);
        let d_rest_obs = aberrate_direction_from_rapidity(obs_center_exact, -dual_frame.rel_rapidity_obs);
        let d_obj_body = dual_frame.wigner_rotation * d_rest_obs;
        let t_hit_dual = -ro_obj_body.dot(d_obj_body);
        let miss_dual = (ro_obj_body + d_obj_body * t_hit_dual).length();
        assert!(
            miss_dual < 1e-6,
            "Dual-relativistic Wigner-rotated ray must hit moving body center (0,0,0), missed by {miss_dual:.3e} m"
        );
        // Verify floating_origin_system Penrose cone tracks the exact same observed center direction:
        // - In the point limit (r -> 0), the Penrose cone axis equals `obs_center_exact` to < 1e-11 rad.
        // - For a finite sphere (r = 10 km), the nonlinear limb shift offsets the circle midpoint by
        //   O(alpha^2) (~7.5e-6 rad << alpha_prime), keeping `obs_center_exact` strictly inside the cone.
        let c_body = (-ro_obj_body).normalize();
        let c_pre_wigner = (dual_frame.wigner_rotation.inverse() * c_body).normalize();
        let (penrose_point, _) = exact_penrose_bounding_cone(
            1e-3,
            ro_obj_body.length(),
            c_pre_wigner,
            dual_frame.rel_rapidity_obs,
        );
        let point_err = penrose_point.dot(obs_center_exact).clamp(-1.0, 1.0).acos();
        assert!(
            point_err < 1e-11,
            "Point-limit Penrose axis misaligned from dual-relativistic retarded center by {point_err:.3e} rad"
        );
        let (penrose_center, penrose_half_angle) = exact_penrose_bounding_cone(
            10_000.0,
            ro_obj_body.length(),
            c_pre_wigner,
            dual_frame.rel_rapidity_obs,
        );
        let cone_err = penrose_center.dot(obs_center_exact).clamp(-1.0, 1.0).acos();
        assert!(
            cone_err < 0.05 * penrose_half_angle,
            "Finite-sphere Penrose cone misaligned by {cone_err:.3e} rad vs half-angle {penrose_half_angle:.3e} rad"
        );

        // 5. Verify strict Lorentz pairing invariant in `body_rest_frame_spatial_offset`:
        //    - Keplerian planets/moons (`use_full_body_lorentz_frame = false`): exact `offset_univ`,
        //      zero sideways drift/wall at lowered custom `c`, and strictly monotonic receding expansion.
        //    - Dynamic `RelativisticKinematics` ships/probes (`use_full_body_lorentz_frame = true`):
        //      100% exact, un-clamped `L(-v_body)` Lorentz boost paired with full `wigner_rotation`.
        let (ro_kep, b_kep, g_kep) = body_rest_frame_spatial_offset(ro_univ, v_body, false, c);
        assert_eq!(ro_kep, ro_univ);
        assert_eq!(b_kep, DVec3::ZERO);
        assert_eq!(g_kep, 1.0);

        let c_terra = 52_486.0_f64;
        let v_terra = DVec3::new(30_270.0, 0.0, 0.0);
        let ro_terra = DVec3::new(10_264_000.0, 0.0, 0.0);
        let mut prev_alpha = 0.0_f64;
        for step in 0..=20 {
            let rb = (step as f64) * 0.03; // 0.00 -> 0.60
            let (ro_s, _, _) = body_rest_frame_spatial_offset(ro_terra, v_terra, false, c_terra);
            let rap = DVec3::new(rb.atanh(), 0.0, 0.0);
            let (_, alpha) = exact_penrose_bounding_cone(
                6_371_000.0,
                ro_s.length(),
                (-ro_s).normalize(),
                rap,
            );
            assert!(
                alpha > prev_alpha,
                "Receding Terra angular radius must grow monotonically (step {step}: {alpha:.6} <= {prev_alpha:.6})"
            );
            prev_alpha = alpha;
        }

        let (ro_fly, b_fly, g_fly) = body_rest_frame_spatial_offset(ro_univ, v_body, true, c);
        assert!((ro_fly - ro_body).length() < 1e-10);
        assert!((b_fly - v_body / c).length() < 1e-12);
        assert!((g_fly - gamma).abs() < 1e-12);

        // 6. Verify WGSL shader contracts across ALL 8 ray-traced body shaders & shared ray library
        let ray_wgsl = include_str!("../assets/shaders/relativity_ray.wgsl");
        let bvh_wgsl = include_str!("../assets/shaders/bvh_mesh_raytrace.wgsl");
        let planet_wgsl = include_str!("../assets/shaders/planet_raytrace.wgsl");
        let sun_wgsl = include_str!("../assets/shaders/sun.wgsl");
        let corona_wgsl = include_str!("../assets/shaders/solar_corona.wgsl");
        let atmo_wgsl = include_str!("../assets/shaders/atmosphere.wgsl");
        let ring_wgsl = include_str!("../assets/shaders/planet_ring.wgsl");
        let earth_wgsl = include_str!("../assets/shaders/earth_surface.wgsl");
        let clouds_wgsl = include_str!("../assets/shaders/earth_clouds.wgsl");
        assert!(ray_wgsl.contains("fn apply_wigner_quat"));
        assert!(ray_wgsl.contains("fn body_rest_t_to_univ_depth"));
        assert!(
            !ray_wgsl.contains("abs(wigner_quat.w) > 0.9999995"),
            "apply_wigner_quat must never threshold near w==1 (causes ~3.5 px jump at ~447 m/s)"
        );
        for (name, src) in [
            ("bvh_mesh_raytrace.wgsl", bvh_wgsl),
            ("planet_raytrace.wgsl", planet_wgsl),
            ("sun.wgsl", sun_wgsl),
            ("solar_corona.wgsl", corona_wgsl),
            ("atmosphere.wgsl", atmo_wgsl),
            ("planet_ring.wgsl", ring_wgsl),
            ("earth_surface.wgsl", earth_wgsl),
            ("earth_clouds.wgsl", clouds_wgsl),
        ] {
            assert!(src.contains("apply_wigner_quat"), "{name} missing apply_wigner_quat");
            assert!(
                src.contains("body_rest_t_to_univ_depth"),
                "{name} missing body_rest_t_to_univ_depth"
            );
        }
        for (name, src) in [
            ("bvh_mesh_raytrace.wgsl", bvh_wgsl),
            ("planet_raytrace.wgsl", planet_wgsl),
            ("sun.wgsl", sun_wgsl),
        ] {
            assert!(src.contains("rel_gr_params"), "{name} missing rel_gr_params");
            assert!(src.contains("d_sr * g_grav"), "{name} missing d_sr * g_grav frequency shift");
        }
        assert!(corona_wgsl.contains("d_sr * g_grav"), "solar_corona.wgsl missing d_sr * g_grav");
        assert!(sun_wgsl.contains("bh_shadow_dir_and_cos"), "sun.wgsl missing BH shadow eclipse");
        assert!(
            corona_wgsl.contains("bh_shadow_dir_and_cos"),
            "solar_corona.wgsl missing BH shadow eclipse"
        );
    }

    #[test]
    fn test_step21_gullstrand_painleve_river_model_kerr_and_horizon_physics() {
        let c = REAL_C;
        let sgra_mass = 4.30e6 * 1.988_47e30;
        let r_s = 2.0 * GRAVITATIONAL_CONSTANT * sgra_mass / (c * c);

        // 1. Exact Schwarzschild radial river velocity: |v_river(r_s)| == c, subluminal outside, superluminal inside.
        let v_at_rs = gp_river_velocity(DVec3::new(r_s, 0.0, 0.0), r_s, 0.0, DVec3::Y, c);
        assert!(
            (v_at_rs.x + c).abs() / c < 1e-12,
            "At Event Horizon r = r_s, radial river speed must equal -c exactly (got {:.3e})",
            v_at_rs.x
        );
        let v_in = gp_river_velocity(DVec3::new(0.5 * r_s, 0.0, 0.0), r_s, 0.0, DVec3::Y, c);
        assert!(
            (-v_in.x / c - 2.0_f64.sqrt()).abs() < 1e-12,
            "At r = 0.5 r_s, river speed must equal -sqrt(2) c"
        );

        // 2. Exact GP observer sky shift:
        //    - Static hover at 1.5 r_s -> exact sqrt(3)
        //    - Free-fall raindrop at r_s -> exact finite 0.50x (NOT 1000x)
        //    - Circular orbit at 3 r_s (ISCO) -> exact sqrt(2)
        let r_15 = DVec3::new(1.5 * r_s, 0.0, 0.0);
        let v_hover_15 = -gp_river_velocity(r_15, r_s, 0.0, DVec3::Y, c);
        let g_hover_15 = 1.0 / (1.0 - v_hover_15.length_squared() / (c * c)).sqrt();
        let sky_hover_15 = gp_observer_sky_blueshift(r_15, v_hover_15, g_hover_15, r_s, c);
        assert!(
            (sky_hover_15 - 3.0_f64.sqrt()).abs() < 1e-9,
            "Static hover at 1.5 r_s must see exact sqrt(3) blueshift, got {:.6}",
            sky_hover_15
        );
        let sky_rain_rs = gp_observer_sky_blueshift(DVec3::new(r_s, 0.0, 0.0), DVec3::ZERO, 1.0, r_s, c);
        assert!(
            (sky_rain_rs - 0.5).abs() < 1e-9,
            "Free-falling raindrop at r = r_s must see exact finite 0.50x shift, got {:.6}",
            sky_rain_rs
        );
        let r_isco = DVec3::new(3.0 * r_s, 0.0, 0.0);
        let v_orb_isco = (GRAVITATIONAL_CONSTANT * sgra_mass / (3.0 * r_s)).sqrt();
        let v_loc_isco = DVec3::new(c * (1.0 / 3.0_f64).sqrt(), 0.0, v_orb_isco);
        let g_isco = 1.0 / (1.0 - v_loc_isco.length_squared() / (c * c)).sqrt();
        let sky_isco = gp_observer_sky_blueshift(r_isco, v_loc_isco, g_isco, r_s, c);
        assert!(
            (sky_isco - 2.0_f64.sqrt()).abs() < 1e-9,
            "Circular ISCO orbit at 3 r_s must see exact sqrt(2) shift, got {:.6}",
            sky_isco
        );

        // 3. Exact Schwarzschild circular orbit stability at ISCO (r = 3 r_s) over 5 full orbits via gp_step_rk4.
        let u_loc_isco = v_loc_isco * g_isco;
        let period_isco = std::f64::consts::TAU * (3.0 * r_s) / v_orb_isco;
        let (rel_hi, rel_lo, _, hit_core) = gp_step_rk4(
            r_isco,
            DVec3::ZERO,
            u_loc_isco,
            r_s,
            0.0,
            DVec3::Y,
            c,
            period_isco * 5.0,
            2000,
            true,
        );
        assert!(!hit_core);
        let r_after = (rel_hi + rel_lo).length();
        assert!(
            (r_after - 3.0 * r_s).abs() / (3.0 * r_s) < 1e-5,
            "5 full Schwarzschild ISCO orbits in GP RK4 must hold radius to < 0.001% (err={:.3e})",
            (r_after - 3.0 * r_s).abs() / (3.0 * r_s)
        );

        // 4. Exact Kerr Lense–Thirring frame dragging (a* = 0.90 around +Y spin axis):
        //    A raindrop dropped from rest (u_loc = 0) at (+3 r_s, 0, 0) must be dragged prograde
        //    in the exact `+Y × +X = -Z` azimuthal direction.
        let v_kerr = gp_river_velocity(DVec3::new(3.0 * r_s, 0.0, 0.0), r_s, 0.90, DVec3::Y, c);
        assert!(
            v_kerr.z < -0.02 * c,
            "Spinning Kerr BH (a*=0.90, +Y axis) must exert strong prograde -Z frame dragging at +X (got v_z={:.4} c)",
            v_kerr.z / c
        );
        // Check analytical gradient against central finite difference
        let p_test = DVec3::new(2.2 * r_s, 1.1 * r_s, -0.7 * r_s);
        let (_, grad_ana) = kerr_frame_dragging_omega_and_grad(p_test, r_s, 0.90, DVec3::Y, c);
        let eps = 1e-5 * r_s;
        let mut grad_num = DVec3::ZERO;
        for axis in 0..3 {
            let mut dp = DVec3::ZERO;
            dp[axis] = eps;
            let w_p = kerr_frame_dragging_omega_and_grad(p_test + dp, r_s, 0.90, DVec3::Y, c).0;
            let w_m = kerr_frame_dragging_omega_and_grad(p_test - dp, r_s, 0.90, DVec3::Y, c).0;
            grad_num[axis] = (w_p - w_m) / (2.0 * eps);
        }
        let rel_err = (grad_ana - grad_num).length() / grad_num.length().max(1e-30);
        assert!(
            rel_err < 1e-6,
            "Analytical ∇ω_Kerr must match finite differences to < 1e-6 (got rel_err={:.3e})",
            rel_err
        );

        // 5. Schwarzschild-to-Painlevé Jacobian: 1.0 for circular orbit, -> 0 for horizon infall
        assert!((gp_dt_over_schwarzschild_dt(5.0 * r_s, r_s, 0.0, c) - 1.0).abs() < 1e-12);
        let jac_infall = gp_dt_over_schwarzschild_dt(1.01 * r_s, r_s, -c * (1.0 / 1.01_f64).sqrt(), c);
        assert!(
            (jac_infall - (1.0 - 1.0 / 1.01)).abs() < 1e-6,
            "Raindrop infall Jacobian at 1.01 r_s must equal 1 - r_s/r (~0.0099), got {:.6}",
            jac_infall
        );

        // 6. Exact 3D Lorentz composition of GP local rapidity + river velocity:
        //    Reproduces the exact 22.1 r_s Sagittarius A* inward boost scenario (v_loc = -0.7873 c,
        //    v_river = -0.2127 c): Galilean sum crosses c and would spike γ -> 205x then snap down,
        //    whereas exact Lorentz composition stays smooth & monotonic (~0.857 c, γ ~ 1.94).
        let v_river_22 = gp_river_velocity(DVec3::new(22.1 * r_s, 0.0, 0.0), r_s, 0.0, DVec3::Y, c);
        let mut prev_beta = 0.0_f64;
        for step in 0..=20 {
            let b_loc = 0.70 + (step as f64) * 0.01; // 0.70 c -> 0.90 c inward (crosses Galilean 1.0 c at 0.787 c)
            let rap_loc = rapidity_from_velocity(DVec3::new(-b_loc * c, 0.0, 0.0), c);
            let obs_rap = gp_compose_observed_rapidity(rap_loc, v_river_22, DVec3::ZERO, c);
            let obs_beta = obs_rap.length().tanh();
            let obs_gamma = obs_rap.length().cosh();
            assert!(
                obs_beta > prev_beta && obs_beta < 0.99,
                "Observed β must rise smoothly & monotonically without snapping across Galilean c (step={step}, β={obs_beta:.6}, prev={prev_beta:.6})"
            );
            assert!(
                obs_gamma < 10.0,
                "Observed γ at 22.1 r_s must stay physical (< 10x, NOT 205x spike!), got {obs_gamma:.2}"
            );
            prev_beta = obs_beta;
        }
        // Static hover at 1.5 r_s cancels to exact 0.00 m/s.
        let hover_rap = rapidity_from_velocity(v_hover_15, c);
        let obs_hover = gp_compose_observed_rapidity(hover_rap, -v_hover_15, DVec3::ZERO, c);
        assert!(
            obs_hover.length() < 1e-10,
            "Static hovering observer outside horizon must compose to exact zero observed rapidity"
        );
    }

    #[test]
    fn test_step32_planck_spectral_lut_and_exact_liouville_beaming() {
        // 1. Verify startup-baked 256x1 Rgba32Float LUT is exactly 4 KB VRAM and finite everywhere
        let mut images = Assets::<Image>::default();
        let lut = PlanckSpectralLut::build(&mut images);
        assert_eq!(lut.entries.len(), PLANCK_LUT_SIZE);
        let img = images.get(&lut.image).expect("PlanckSpectralLut image must be registered");
        assert_eq!(img.texture_descriptor.size.width, 256);
        assert_eq!(img.texture_descriptor.size.height, 1);
        assert_eq!(img.texture_descriptor.format, TextureFormat::Rgba32Float);
        assert_eq!(img.data.len(), 4096, "256x1 Rgba32Float LUT must be exactly 4,096 bytes (4 KB)");
        for (i, e) in lut.entries.iter().enumerate() {
            assert!(
                e.is_finite() && e.x >= 0.0 && e.y >= 0.0 && e.z >= 0.0,
                "LUT entry {i} must be finite non-negative chromaticity, got {e:?}"
            );
            let peak = e.x.max(e.y).max(e.z);
            assert!(
                (peak - 1.0).abs() < 1e-5,
                "LUT entry {i} chromaticity must be peak-normalized to 1.0, got {peak}"
            );
        }

        // 2. Solar 5,778 K reference normalization & Rayleigh-Jeans continuation up to 10^8 K
        let s_sol = lut.sample(5778.0);
        assert!(
            s_sol.w.abs() < 0.015,
            "ln(Y_vis(5778 K) / Y_vis(5778 K)) must be ~0.0, got {}",
            s_sol.w
        );
        let s_rj_1m = lut.sample(1_000_000.0);
        let s_rj_10m = lut.sample(10_000_000.0);
        assert!(
            ((s_rj_10m.w - s_rj_1m.w) - 10.0_f32.ln()).abs() < 1e-4,
            "Rayleigh-Jeans visible radiance must scale linearly with T above 200,000 K"
        );
        assert!(
            (s_rj_10m.truncate() - PLANCK_RJ_PEAK_RGB).length() < 0.02,
            "Extreme UV/X-ray blackbody must converge smoothly to exact CIE Rayleigh-Jeans limit"
        );

        // 3. Exact Liouville visible-band specific-intensity law: I_nu' = D^3 I_nu(nu / D) = B_nu(nu, D * T_0)
        //    - Exact rest identity R(T_0, 1.0) == 1.0 for ALL stellar classes.
        for &t0 in &[3_000.0_f32, 5_778.0, 10_000.0, 28_500.0, 35_000.0] {
            let r_rest = lut.liouville_visible_ratio(t0, 1.0);
            assert!(
                (r_rest - 1.0).abs() < 1e-5,
                "Rest Liouville ratio must be exact 1.0 for T_0={t0} K, got {r_rest}"
            );
        }
        //    - Temperature-dependent physics: M-dwarf (3,000 K) brightens MUCH steeper at D=2 and dims
        //      MUCH faster at D=0.5 than a hot O-star (35,000 K) whose UV shifts into visible.
        let m_blue = lut.liouville_visible_ratio(3_000.0, 2.0);
        let o_blue = lut.liouville_visible_ratio(35_000.0, 2.0);
        assert!(
            m_blue > 15.0 && o_blue > 1.8 && o_blue < 3.0 && m_blue > o_blue * 5.0,
            "At D=2, M-dwarf ({m_blue:.2}x) must brighten far more steeply than Rayleigh-Jeans O-star ({o_blue:.2}x)"
        );
        let m_red = lut.liouville_visible_ratio(3_000.0, 0.5);
        let o_red = lut.liouville_visible_ratio(35_000.0, 0.5);
        assert!(
            m_red < 0.01 && o_red > 0.30 && o_red > m_red * 30.0,
            "At D=0.5, M-dwarf ({m_red:.5}x) must fade into IR far faster than O-star ({o_red:.3}x)"
        );

        // 4. Strictly monotonic, linear-below-knee C∞ highlight shoulder (NEVER dims on stronger blueshift)
        assert_eq!(spectral_highlight_shoulder(22.0, 25.3, 57.2), 22.0);
        let mut prev_s = 0.0_f32;
        for step in 1..=20 {
            let raw = (step as f32).powi(3);
            let s = spectral_highlight_shoulder(raw, 25.3, 57.2);
            assert!(
                s > prev_s && s < 57.2,
                "Highlight shoulder must be strictly monotonic and bounded below ceiling (raw={raw}, s={s}, prev={prev_s})"
            );
            prev_s = s;
        }

        // 5. Shader contract assertions: all 4 primary optical shaders bind `planck_lut` and have zero
        //    remaining empirical `pow(d, 1.35)` / `pow(d, 1.25)` / `blue_cap` overrides.
        let spectral_wgsl = std::fs::read_to_string("assets/shaders/spectral.wgsl").unwrap();
        assert!(spectral_wgsl.contains("fn spectral_planck_lut_coords("));
        assert!(spectral_wgsl.contains("fn spectral_planck_lut_resolve("));
        assert!(spectral_wgsl.contains("fn spectral_star_hdr_from_lut("));
        assert!(spectral_wgsl.contains("fn spectral_catalog_star_hdr_from_lut("));
        assert!(spectral_wgsl.contains("fn spectral_highlight_shoulder("));

        for path in [
            "assets/shaders/sun.wgsl",
            "assets/shaders/solar_corona.wgsl",
            "assets/shaders/starfield.wgsl",
            "assets/shaders/unified_sky_common.wgsl",
        ] {
            let src = std::fs::read_to_string(path).unwrap();
            assert!(src.contains("var planck_lut: texture_2d<f32>"), "{path} must bind planck_lut");
            assert!(!src.contains("blue_cap"), "{path} must not contain manual blue_cap hack");
            assert!(!src.contains("pow(d_pixel, 1.35)"), "{path} must not contain empirical pow(d, 1.35)");
            assert!(!src.contains("pow(d_pixel, 1.25)"), "{path} must not contain empirical pow(d, 1.25)");
        }
    }

    #[test]
    fn test_step33_non_spherical_j2_and_c22_gravity_harmonics() {
        // 1. Haumea exact uniform triaxial ellipsoid harmonics (1,161 x 513 x 852 km, R_ref = 816 km):
        //    must match Ortiz et al. (2017) / Winter et al. (2019): J2 ~ 0.2324, C22 ~ 0.04671.
        let h = crate::celestial::GravityHarmonics::from_uniform_ellipsoid(
            1_161_000.0,
            513_000.0,
            852_000.0,
            816_000.0,
        );
        assert!(
            (h.j2 - 0.2324).abs() < 0.002,
            "Haumea J2 must be ~0.2324, got {:.6}",
            h.j2
        );
        assert!(
            (h.c22 - 0.04671).abs() < 0.001,
            "Haumea C22 must be ~0.04671, got {:.6}",
            h.c22
        );
        assert_eq!(h.brillouin_radius_m, 1_161_000.0);

        // 2. Exact analytical gradient verification a = +∇(U_J2 + U_C22) against central finite differences
        //    at an arbitrary 3D off-axis point AND arbitrary rotated body orientation.
        let mass = 4.006e21_f64;
        let rot = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.48, 1.15, 0.22).normalize();
        let p_local = DVec3::new(1_520_000.0, 640_000.0, -980_000.0); // r = 1,919 km > 1,161 km Brillouin
        let p_world = rot * p_local;
        let a_world = non_spherical_gravity_harmonics(
            p_world,
            rot,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        let a_local = rot.inverse() * a_world;

        let eps = 1.0_f64; // 1 meter central difference
        let mut grad_num = DVec3::ZERO;
        for axis in 0..3 {
            let mut dp = DVec3::ZERO;
            dp[axis] = eps;
            let u_p = non_spherical_gravity_potential_local(p_local + dp, mass, h.j2, h.c22, h.ref_radius_m);
            let u_m = non_spherical_gravity_potential_local(p_local - dp, mass, h.j2, h.c22, h.ref_radius_m);
            grad_num[axis] = (u_p - u_m) / (2.0 * eps);
        }
        let rel_err = (a_local - grad_num).length() / grad_num.length().max(1e-30);
        assert!(
            rel_err < 1e-9,
            "Analytical J2+C22 acceleration must match ∇U to < 1e-9 (got rel_err={:.3e})",
            rel_err
        );

        // 3. Physical sign & directional checks around Haumea at r = 2,000 km:
        //    - Long equatorial tip (+X): strongest inward pull (both J2 & C22 pull inward)
        //    - Narrow equatorial waist (+Z): weaker than +X (C22 opposes J2)
        //    - Pole (+Y): weakest inward pull (J2 reduces polar gravity)
        //    - 45 deg equatorial diagonal (+X/+Z): pure azimuthal torque pulling toward long axis (+X).
        let r_eq = 2_000_000.0;
        let a_tip = non_spherical_gravity_harmonics(
            DVec3::new(r_eq, 0.0, 0.0),
            DQuat::IDENTITY,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        let a_waist = non_spherical_gravity_harmonics(
            DVec3::new(0.0, 0.0, r_eq),
            DQuat::IDENTITY,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        let a_pole = non_spherical_gravity_harmonics(
            DVec3::new(0.0, r_eq, 0.0),
            DQuat::IDENTITY,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        assert!(a_tip.x < 0.0 && a_tip.y.abs() < 1e-12 && a_tip.z.abs() < 1e-12, "Long tip must pull inward");
        assert!(a_pole.y > 0.0, "Flattened pole must have outward J2 perturbation (weaker net pull)");
        assert!(
            (-a_tip.x) > (-a_waist.z),
            "Long tip extra inward pull ({:.5}) must exceed narrow waist ({:.5})",
            -a_tip.x,
            -a_waist.z
        );

        let p_45 = DVec3::new(r_eq, 0.0, r_eq) * std::f64::consts::FRAC_1_SQRT_2;
        let a_45 = non_spherical_gravity_harmonics(
            p_45,
            DQuat::IDENTITY,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        // Tangent vector pointing from 45 deg toward +X long axis is (+1, 0, -1)/sqrt(2)
        let toward_long_axis = DVec3::new(1.0, 0.0, -1.0) * std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            a_45.dot(toward_long_axis) > 1e-4,
            "At 45 deg diagonal, C22 must exert azimuthal torque pulling toward long +X axis (got {:.6})",
            a_45.dot(toward_long_axis)
        );

        // 4. Inside Brillouin sphere over Haumea's flattened 513 km pole: net gravity stays strictly inward.
        let p_pole_surf = DVec3::new(0.0, 520_000.0, 0.0);
        let g_sph_pole = paczynski_wiita_gravity(p_pole_surf, DVec3::ZERO, mass, 816_000.0, REAL_C);
        let g_harm_pole = non_spherical_gravity_harmonics(
            p_pole_surf,
            DQuat::IDENTITY,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        assert!(
            (g_sph_pole + g_harm_pole).y < -0.05,
            "Net gravity over Haumea's 520 km pole must remain strictly inward (got {:.4} m/s²)",
            (g_sph_pole + g_harm_pole).y
        );

        // 5. Outer 10 R_ref cutoff returns exact zero
        let a_far = non_spherical_gravity_harmonics(
            DVec3::new(10.01 * h.ref_radius_m, 0.0, 0.0),
            DQuat::IDENTITY,
            mass,
            h.j2,
            h.c22,
            h.ref_radius_m,
            h.brillouin_radius_m,
        );
        assert_eq!(a_far, DVec3::ZERO, "Harmonics outside 10 R_ref must early-out to exact zero");
    }

    #[test]
    fn test_bound_orbit_aberration_velocity_local_vs_interstellar() {
        let c = REAL_C;
        let au = 149_597_870_700.0_f64;
        let ly = 9.460_730_472_580_8e15_f64;

        // 1. Star S2 (a = 970 AU, v = 592 km/s) viewed from Solar System (26.67 kly) at rest:
        //    Linear light-time extrapolation would be ~52 ly >> 970 AU, so body velocity must
        //    vanish (< 1e-4) in aberration while remaining untouched for Doppler.
        let s2_vel = DVec3::new(451_000.0, 0.0, 384_000.0);
        let s2_aber_far = bound_orbit_aberration_velocity(s2_vel, 26_670.0 * ly, Some(970.0 * au), c);
        assert!(
            s2_aber_far.length() < 1.0,
            "Bound Star S2 at 26.7 kly must not induce false rest-frame aberration, got {:.3} m/s",
            s2_aber_far.length()
        );

        // 2. Star S2 viewed locally from Sgr A* (~500 AU): full comoving velocity preserved (> 99.9%)
        let s2_aber_near = bound_orbit_aberration_velocity(s2_vel, 500.0 * au, Some(970.0 * au), c);
        assert!(
            (s2_aber_near - s2_vel).length() / s2_vel.length() < 1e-3,
            "Local Star S2 must retain full comoving velocity for zero-aberration rendezvous"
        );

        // 3. Terra (a = 1 AU, v = 30 km/s) from LEO (10,000 km): exact comoving velocity preserved
        let terra_vel = DVec3::new(0.0, 0.0, 30_000.0);
        let terra_local = bound_orbit_aberration_velocity(terra_vel, 10_000_000.0, Some(au), c);
        assert!((terra_local - terra_vel).length() < 1e-6);

        // 4. Inertially coasting free-flying ship (orbit_semi_major_m = None): exact full velocity everywhere
        let ship_vel = DVec3::new(0.5 * c, 0.0, 0.0);
        let ship_far = bound_orbit_aberration_velocity(ship_vel, 1_000.0 * ly, None, c);
        assert_eq!(ship_far, ship_vel);
    }

    #[test]
    fn test_gp_decompose_compose_roundtrip_high_gamma() {
        let c = REAL_C;
        // Crossing r = 100 r_s inward at gamma = 45.13 with v_river = 0.10 c must preserve
        // exact rapidity and Lorentz factor (never collapsing to gamma = 2.51 via Galilean subtraction).
        let zeta_in = DVec3::new(0.0, 0.0, -45.13_f64.acosh());
        let v_river = DVec3::new(0.0, 0.0, -0.10 * c);
        let body_vel = DVec3::ZERO;
        let loc_rap = gp_decompose_observed_rapidity(zeta_in, v_river, body_vel, c);
        let roundtrip = gp_compose_observed_rapidity(loc_rap, v_river, body_vel, c);
        assert!(
            (roundtrip - zeta_in).length() < 1e-11,
            "GP decompose->compose roundtrip must be exact at gamma=45.13: got {:?} vs {:?}",
            roundtrip,
            zeta_in
        );
        assert!(
            (roundtrip.length().cosh() - 45.13).abs() < 1e-9,
            "Lorentz factor must stay 45.13 across GP boundary, got {:.6}",
            roundtrip.length().cosh()
        );
    }

    #[test]
    fn test_boost_pole_delta_submeter_precision_at_5au_gamma_170k() {
        // Reproduce receding from Terra to 5.24 AU at gamma = 170,000 along a diagonal boost axis.
        // Without boost-pole delta, `rd - c_unit` in f32 loses ~18 bits (~93 km voxel blocks).
        // With `compute_boost_pole_delta` + Weierstrass `delta_pole`, `perp_u` stays accurate to < 10 m!
        let dist_m = 5.24 * 149_597_870_700.0_f64;
        let gamma = 170_000.0_f64;
        let zeta = gamma.acosh();
        let beta_hat = DVec3::new(0.61, -0.37, 0.700713921654).normalize();
        let rel_rap = beta_hat * zeta;

        // Place Terra slightly off-axis (~2.5e-6 rad from -beta_hat, i.e. ~2,000 km off the aft pole)
        let ortho = beta_hat.cross(DVec3::Y).normalize();
        let c_unit = (-beta_hat + ortho * 2.5e-6).normalize();

        let pole_delta = compute_boost_pole_delta(c_unit, DQuat::IDENTITY, rel_rap, true);
        assert_eq!(pole_delta.w, -1.0, "Receding body must pick the aft boost pole (-beta_hat)");

        // Simulate a camera ray aimed 40 deg from the aft pole (hits right on Terra's magnified disk)
        let obs_dir_f32 = (-beta_hat.as_vec3() * 0.76604444 + ortho.as_vec3() * 0.64278761).normalize();
        let rap_f32 = rel_rap.as_vec3();
        let zeta_f32 = rap_f32.length();
        let bh_f32 = rap_f32 / zeta_f32;
        let diff_fwd = obs_dir_f32 - bh_f32;
        let diff_bwd = obs_dir_f32 + bh_f32;
        let sin_half_p = 0.5 * diff_fwd.length();
        let cos_half_p = 0.5 * diff_bwd.length();
        let a = (-zeta_f32).exp() * cos_half_p;
        let b = sin_half_p;
        let scale = a.max(b);
        let an = a / scale;
        let bn = b / scale;
        let inv_sum = 1.0 / (an * an + bn * bn);
        let cos_theta = (an * an - bn * bn) * inv_sum;
        let sin_theta = 2.0 * an * bn * inv_sum;
        let d_perp = if sin_half_p < cos_half_p {
            diff_fwd + bh_f32 * (2.0 * sin_half_p * sin_half_p)
        } else {
            diff_bwd - bh_f32 * (2.0 * cos_half_p * cos_half_p)
        };
        let u_perp = d_perp.normalize();
        let rd_f32 = (bh_f32 * cos_theta + u_perp * sin_theta).normalize();
        let delta_r_f32 = bh_f32 * (2.0 * an * an * inv_sum) + u_perp * sin_theta;
        let delta_f32 = delta_r_f32 - pole_delta.truncate();
        let perp_u_exact_f32 = delta_f32 - rd_f32 * (0.5 * delta_f32.length_squared());

        // Compare against exact 53-bit f64 un-aberration along the TRUE `f64` rapidity `rel_rap`
        // (proving both sub-10 m accuracy AND zero `f32` sawtooth vibration as `zeta` increments).
        let rd_f64 = unaberrate_direction_from_rapidity(obs_dir_f32.as_dvec3(), rel_rap);
        let perp_u_ref_f64 = rd_f64 * c_unit.dot(rd_f64) - c_unit;

        let err_m = (perp_u_exact_f32.as_dvec3() - perp_u_ref_f64).length() * dist_m;
        let naive_perp_f32 = rd_f32 * c_unit.as_vec3().dot(rd_f32) - c_unit.as_vec3();
        let naive_err_m = (naive_perp_f32.as_dvec3() - perp_u_ref_f64).length() * dist_m;

        assert!(
            err_m < 10.0,
            "Boost-pole differential must match TRUE f64 within < 10 m at 5.24 AU @ gamma=170k (got {:.2} m; naive f32 was {:.0} m)",
            err_m,
            naive_err_m
        );
        assert!(
            naive_err_m > 10_000.0,
            "Naive f32 path exhibits multi-km block error at 5.24 AU (got {:.0} m)",
            naive_err_m
        );
    }

    #[test]
    fn test_gp_step_rk4_with_proper_accel_singularity_free_hover_and_inside_horizon() {
        let c = REAL_C;
        let mass = 4.297e6 * crate::gr::SOLAR_MASS_KG;
        let r_s = 2.0 * GRAVITATIONAL_CONSTANT * mass / (c * c);

        // 1. Exact GR hover equilibrium outside horizon (r = 1.05 r_s):
        //    `u_loc = +gamma_hover * v_r` with `a_prop = gamma_hover * GM / r^2` keeps r constant.
        let r_hover = 1.05 * r_s;
        let v_r = c * (r_s / r_hover).sqrt();
        let gamma_hover = 1.0 / (1.0 - r_s / r_hover).sqrt();
        let u_hover = DVec3::new(gamma_hover * v_r, 0.0, 0.0);
        let a_hover = DVec3::new(gamma_hover * GRAVITATIONAL_CONSTANT * mass / (r_hover * r_hover), 0.0, 0.0);
        let (r_hi, r_lo, u_end, hit_core) = gp_step_rk4_with_proper_accel(
            DVec3::new(r_hover, 0.0, 0.0),
            DVec3::ZERO,
            u_hover,
            a_hover,
            r_s,
            0.0,
            DVec3::Y,
            c,
            1.0,
            32,
            true,
        );
        assert!(!hit_core);
        let r_after = (r_hi + r_lo).length();
        assert!(
            (r_after - r_hover).abs() < 1.0,
            "Exact GR proper hover accel must hold radius within < 1 m over 1s (drift={:.4} m)",
            r_after - r_hover
        );
        assert!((u_end - u_hover).length() / u_hover.length() < 1e-6);

        // 2. Inside Event Horizon (r = 0.70 r_s) with huge outward proper acceleration (500 Mm/s^2):
        //    Completely finite (zero NaN/Inf) AND still strictly infalling (cannot escape!).
        let r_in = 0.70 * r_s;
        let (r_hi_in, r_lo_in, u_in_end, _) = gp_step_rk4_with_proper_accel(
            DVec3::new(r_in, 0.0, 0.0),
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(500_000_000.0, 0.0, 0.0),
            r_s,
            0.90,
            DVec3::Y,
            c,
            2.0,
            64,
            true,
        );
        let r_in_after = (r_hi_in + r_lo_in).length();
        assert!(r_in_after.is_finite() && u_in_end.is_finite(), "RK4 inside horizon must remain strictly finite");
        assert!(
            r_in_after < r_in,
            "Even 500 Mm/s^2 outward thrust inside r = 0.70 r_s must remain strictly infalling ({:.4} -> {:.4} r_s)",
            r_in / r_s,
            r_in_after / r_s
        );
    }
}
