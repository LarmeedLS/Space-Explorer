use bevy::asset::RenderAssetUsages;
use bevy::math::DVec3;
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat,
};
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};

/// Transmittance LUT resolution (256 solar zenith samples × 64 altitude samples = 64 KB RGBA16F)
pub const TRANSMITTANCE_LUT_WIDTH: usize = 256;
pub const TRANSMITTANCE_LUT_HEIGHT: usize = 64;

/// Multi-scattering LUT resolution (32 solar zenith × 32 altitude = 8 KB RGBA16F)
pub const MULTISCATTER_LUT_WIDTH: usize = 32;
pub const MULTISCATTER_LUT_HEIGHT: usize = 32;

/// Physical SI parameters describing a planetary atmosphere for Bruneton/Hillaire
/// Rayleigh + Mie + Absorption (Ozone / Methane / Tholin) radiative transfer.
#[derive(Clone, Copy, Debug)]
pub struct AtmosphereProfile {
    pub name: &'static str,
    /// Solid surface or cloud-deck reference radius `R_p` (meters)
    pub planet_radius_m: f64,
    /// Atmosphere outer boundary thickness `H_top = R_atmo - R_p` (meters)
    pub atmosphere_height_m: f64,
    /// Sea-level Rayleigh scattering coefficient `β_R` (m⁻¹) for linear (R, G, B)
    pub rayleigh_scattering: DVec3,
    /// Rayleigh exponential scale height `H_R` (meters)
    pub rayleigh_scale_height_m: f64,
    /// Sea-level Mie aerosol scattering coefficient `β_{M,s}` (m⁻¹)
    pub mie_scattering: DVec3,
    /// Sea-level Mie aerosol extinction coefficient `β_{M,e} = β_{M,s} + β_{M,a}` (m⁻¹)
    pub mie_extinction: DVec3,
    /// Mie aerosol exponential scale height `H_M` (meters)
    pub mie_scale_height_m: f64,
    /// Henyey–Greenstein phase anisotropy parameter `g` in `(-1, 1)`
    pub mie_g: f64,
    /// Peak absorption coefficient `β_abs` (m⁻¹), e.g. Earth Ozone Chappuis band or CH4
    pub absorption_extinction: DVec3,
    /// Altitude of peak absorption tent layer `h_0` (meters)
    pub absorption_center_m: f64,
    /// Half-width of triangular absorption layer `w` (meters); `<= 0` disables layer
    pub absorption_half_width_m: f64,
    /// Average planetary surface diffuse albedo for multi-scattering ground bounce
    pub ground_albedo: DVec3,
    /// Apparent angular radius of Sol at this planet's orbit (radians) for exact horizon penumbra
    pub sun_angular_radius_rad: f64,
    /// Radiometric exposure multiplier mapping physical solar irradiance into Space-Explorer HDR linear space
    pub solar_irradiance_scale: f32,
    /// Maximum ray-marching integration steps inside / close to the atmosphere (16 for Terra, 12 for outer planets)
    pub max_ray_steps: u32,
}

impl AtmosphereProfile {
    /// Exact Bruneton (2008) / Hillaire (2020) physical Earth atmosphere:
    /// `R_p = 6,371 km`, `H_top = 100 km` (Kármán line), `H_R = 8.0 km`, `H_M = 1.2 km`,
    /// plus stratospheric Ozone layer (`25 km ± 15 km`) for authentic azure zenith & twilight colors.
    pub fn terra() -> Self {
        Self {
            name: "Terra",
            planet_radius_m: 6_371_000.0,
            atmosphere_height_m: 100_000.0,
            rayleigh_scattering: DVec3::new(5.802e-6, 13.558e-6, 33.100e-6),
            rayleigh_scale_height_m: 8_000.0,
            mie_scattering: DVec3::splat(3.996e-6),
            mie_extinction: DVec3::splat(4.440e-6),
            mie_scale_height_m: 1_200.0,
            mie_g: 0.76,
            absorption_extinction: DVec3::new(0.650e-6, 1.881e-6, 0.085e-6),
            absorption_center_m: 25_000.0,
            absorption_half_width_m: 15_000.0,
            ground_albedo: DVec3::new(0.18, 0.22, 0.28),
            sun_angular_radius_rad: 0.00465, // ~0.266 deg at 1 AU
            solar_irradiance_scale: 13.5,
            max_ray_steps: 16,
        }
    }

    /// Physical Mars atmosphere (`~0.6%` Earth pressure CO2 + suspended iron-oxide dust):
    /// Thin Rayleigh layer + warm butterscotch Mie dust that absorbs blue light while forward-scattering
    /// cool bluish-white twilight around the setting Sun (real Martian blue sunsets!).
    pub fn mars() -> Self {
        Self {
            name: "Mars",
            planet_radius_m: 3_389_500.0,
            atmosphere_height_m: 70_000.0,
            rayleigh_scattering: DVec3::new(1.10e-6, 2.20e-6, 4.80e-6),
            rayleigh_scale_height_m: 11_100.0,
            // Fine Martian hematite dust: scatters butterscotch/ochre broadly, absorbs blue
            mie_scattering: DVec3::new(11.5e-6, 7.6e-6, 4.2e-6),
            mie_extinction: DVec3::new(13.0e-6, 11.2e-6, 10.5e-6),
            mie_scale_height_m: 8_500.0,
            mie_g: 0.68,
            absorption_extinction: DVec3::new(0.0, 0.35e-6, 1.25e-6),
            absorption_center_m: 12_000.0,
            absorption_half_width_m: 12_000.0,
            ground_albedo: DVec3::new(0.32, 0.16, 0.09),
            sun_angular_radius_rad: 0.00305, // ~0.175 deg at 1.52 AU
            solar_irradiance_scale: 9.5,
            max_ray_steps: 12,
        }
    }

    /// Physical Venus upper cloud-deck & dense CO2 atmosphere:
    /// Thick cream-gold sulfuric acid haze & strong multiple scattering that rapidly envelops
    /// descending craft in a dense warm golden-amber overcast sky.
    pub fn venus() -> Self {
        Self {
            name: "Venus",
            planet_radius_m: 6_051_800.0,
            atmosphere_height_m: 150_000.0,
            rayleigh_scattering: DVec3::new(8.5e-6, 15.0e-6, 28.0e-6),
            rayleigh_scale_height_m: 15_900.0,
            mie_scattering: DVec3::new(34.0e-6, 28.5e-6, 18.0e-6),
            mie_extinction: DVec3::new(36.0e-6, 32.0e-6, 26.0e-6),
            mie_scale_height_m: 14_000.0,
            mie_g: 0.72,
            absorption_extinction: DVec3::new(0.4e-6, 2.2e-6, 11.5e-6),
            absorption_center_m: 58_000.0,
            absorption_half_width_m: 28_000.0,
            ground_albedo: DVec3::new(0.68, 0.58, 0.36),
            sun_angular_radius_rad: 0.00643, // ~0.368 deg at 0.723 AU
            solar_irradiance_scale: 11.5,
            max_ray_steps: 12,
        }
    }

    /// Physical Titan atmosphere (1.45-bar N2 + tall golden-orange photochemical tholin haze):
    /// Very large scale height (`H_R = 21 km`, `H_M = 40 km`) producing Titan's iconic deep orange halo
    /// and thick hazy descent all the way to the methane seas.
    pub fn titan() -> Self {
        Self {
            name: "Titan",
            planet_radius_m: 2_574_730.0,
            atmosphere_height_m: 180_000.0,
            rayleigh_scattering: DVec3::new(4.2e-6, 9.5e-6, 22.0e-6),
            rayleigh_scale_height_m: 21_000.0,
            mie_scattering: DVec3::new(24.0e-6, 15.2e-6, 5.8e-6),
            mie_extinction: DVec3::new(26.0e-6, 19.5e-6, 15.0e-6),
            mie_scale_height_m: 38_000.0,
            mie_g: 0.70,
            absorption_extinction: DVec3::new(0.3e-6, 2.4e-6, 12.0e-6),
            absorption_center_m: 65_000.0,
            absorption_half_width_m: 55_000.0,
            ground_albedo: DVec3::new(0.30, 0.19, 0.08),
            sun_angular_radius_rad: 0.00049, // at 9.5 AU
            solar_irradiance_scale: 10.5,
            max_ray_steps: 12,
        }
    }

    /// Physical Uranus upper H2/He/CH4 atmosphere:
    /// Pale cyan-aquamarine Rayleigh scattering with methane red-band absorption.
    pub fn uranus() -> Self {
        let r_p = 25_362_000.0;
        let h_top = r_p * 0.025; // ~634 km optical upper envelope
        Self {
            name: "Uranus",
            planet_radius_m: r_p,
            atmosphere_height_m: h_top,
            rayleigh_scattering: DVec3::new(1.10e-6, 3.10e-6, 5.20e-6),
            rayleigh_scale_height_m: 68_000.0,
            mie_scattering: DVec3::new(1.30e-6, 2.10e-6, 2.40e-6),
            mie_extinction: DVec3::new(1.60e-6, 2.30e-6, 2.60e-6),
            mie_scale_height_m: 26_000.0,
            mie_g: 0.65,
            // Methane CH4 absorption strongly attenuates red wavelengths
            absorption_extinction: DVec3::new(4.20e-6, 0.85e-6, 0.12e-6),
            absorption_center_m: 120_000.0,
            absorption_half_width_m: 110_000.0,
            ground_albedo: DVec3::new(0.36, 0.62, 0.68),
            sun_angular_radius_rad: 0.00024, // at 19.2 AU
            solar_irradiance_scale: 10.0,
            max_ray_steps: 12,
        }
    }

    /// Physical Neptune upper H2/He/CH4 atmosphere:
    /// Deep azure-cobalt Rayleigh scattering with strong methane red absorption.
    pub fn neptune() -> Self {
        let r_p = 24_622_000.0;
        let h_top = r_p * 0.025; // ~615 km optical upper envelope
        Self {
            name: "Neptune",
            planet_radius_m: r_p,
            atmosphere_height_m: h_top,
            rayleigh_scattering: DVec3::new(0.85e-6, 2.45e-6, 6.40e-6),
            rayleigh_scale_height_m: 58_000.0,
            mie_scattering: DVec3::new(0.80e-6, 1.40e-6, 2.10e-6),
            mie_extinction: DVec3::new(1.10e-6, 1.60e-6, 2.30e-6),
            mie_scale_height_m: 22_000.0,
            mie_g: 0.68,
            // Stronger CH4 red & green absorption gives Neptune's deep cobalt hue
            absorption_extinction: DVec3::new(5.80e-6, 1.65e-6, 0.15e-6),
            absorption_center_m: 110_000.0,
            absorption_half_width_m: 100_000.0,
            ground_albedo: DVec3::new(0.16, 0.34, 0.66),
            sun_angular_radius_rad: 0.00015, // at 30.1 AU
            solar_irradiance_scale: 11.0,
            max_ray_steps: 12,
        }
    }

    #[inline]
    pub fn outer_radius_m(&self) -> f64 {
        self.planet_radius_m + self.atmosphere_height_m
    }

    /// Evaluates physical Rayleigh, Mie, and Absorption (Ozone/CH4) densities at altitude `h_m` (meters).
    #[inline]
    pub fn densities_at_altitude(&self, h_m: f64) -> (f64, f64, f64) {
        let h = h_m.max(0.0);
        let d_r = (-h / self.rayleigh_scale_height_m.max(1.0)).exp();
        let d_m = (-h / self.mie_scale_height_m.max(1.0)).exp();
        let d_a = if self.absorption_half_width_m > 1.0 {
            (1.0 - (h - self.absorption_center_m).abs() / self.absorption_half_width_m).max(0.0)
        } else {
            0.0
        };
        (d_r, d_m, d_a)
    }

    /// Evaluates total optical extinction `σ_t(h)` (m⁻¹) at altitude `h_m`.
    #[inline]
    pub fn extinction_at_altitude(&self, h_m: f64) -> DVec3 {
        let (d_r, d_m, d_a) = self.densities_at_altitude(h_m);
        self.rayleigh_scattering * d_r
            + self.mie_extinction * d_m
            + self.absorption_extinction * d_a
    }

    /// Evaluates Rayleigh + Mie scattering coefficient `σ_s(h)` (m⁻¹) at altitude `h_m`.
    #[inline]
    pub fn scattering_at_altitude(&self, h_m: f64) -> (DVec3, DVec3) {
        let (d_r, d_m, _) = self.densities_at_altitude(h_m);
        (self.rayleigh_scattering * d_r, self.mie_scattering * d_m)
    }

    /// Distance from radius `r` along ray with zenith cosine `mu` to outer atmosphere sphere `R_top`.
    #[inline]
    pub fn distance_to_top(&self, r: f64, mu: f64) -> f64 {
        let r_top = self.outer_radius_m();
        let disc = (r * r * (mu * mu - 1.0) + r_top * r_top).max(0.0);
        (-r * mu + disc.sqrt()).max(0.0)
    }

    /// Distance to solid surface `R_p` along ray `(r, mu)`, or `None` if ray misses ground.
    #[inline]
    pub fn distance_to_ground(&self, r: f64, mu: f64) -> Option<f64> {
        let r_p = self.planet_radius_m;
        let disc = r * r * (mu * mu - 1.0) + r_p * r_p;
        if disc >= 0.0 && mu < 0.0 {
            let d = -r * mu - disc.sqrt();
            if d >= 0.0 {
                return Some(d);
            }
        }
        None
    }

    /// Exact Bruneton (2008) horizon-aligned mapping from `(u, v) ∈ [0,1]²` to `(r, mu)`.
    #[inline]
    pub fn uv_to_transmittance_params(&self, u: f64, v: f64) -> (f64, f64) {
        let r_p = self.planet_radius_m;
        let r_top = self.outer_radius_m();
        let h_max = (r_top * r_top - r_p * r_p).max(1.0).sqrt();
        let rho = h_max * v.clamp(0.0, 1.0);
        let r = (rho * rho + r_p * r_p).sqrt();

        let d_min = r_top - r;
        let d_max = rho + h_max;
        let d = d_min + u.clamp(0.0, 1.0) * (d_max - d_min);
        let mu = if d <= 1e-6 {
            1.0
        } else {
            ((h_max * h_max - rho * rho - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0)
        };
        (r, mu)
    }

    /// Exact inverse Bruneton mapping from `(r, mu)` to `(u, v) ∈ [0,1]²` (matches WGSL `transmittance_uv`).
    #[inline]
    pub fn transmittance_params_to_uv(&self, r: f64, mu: f64) -> (f64, f64) {
        let r_p = self.planet_radius_m;
        let r_top = self.outer_radius_m();
        let h_max = (r_top * r_top - r_p * r_p).max(1.0).sqrt();
        let rho = (r * r - r_p * r_p).max(0.0).sqrt();
        let v = (rho / h_max).clamp(0.0, 1.0);

        let d_min = r_top - r;
        let d_max = rho + h_max;
        let d = self.distance_to_top(r, mu);
        let u = ((d - d_min) / (d_max - d_min).max(1e-6)).clamp(0.0, 1.0);
        (u, v)
    }

    /// Integrates exact optical transmittance `T(r, mu)` from radius `r` to `R_top` along zenith cosine `mu`.
    pub fn integrate_transmittance(&self, r: f64, mu: f64, steps: usize) -> DVec3 {
        let dist = self.distance_to_top(r, mu);
        if dist <= 1e-3 {
            return DVec3::ONE;
        }
        let dt = dist / (steps as f64);
        let mut optical_depth = DVec3::ZERO;
        for i in 0..steps {
            let t = (i as f64 + 0.5) * dt;
            let r_i = (r * r + t * t + 2.0 * r * mu * t).max(self.planet_radius_m * self.planet_radius_m).sqrt();
            let h_i = (r_i - self.planet_radius_m).max(0.0);
            optical_depth += self.extinction_at_altitude(h_i) * dt;
        }
        DVec3::new(
            (-optical_depth.x).exp(),
            (-optical_depth.y).exp(),
            (-optical_depth.z).exp(),
        )
    }

    /// Evaluates optical depth along a ray from altitude `h_cam` looking straight along zenith cosine `mu`
    /// out to either top of atmosphere or ground.
    #[cfg(test)]
    pub fn optical_depth_from_altitude(&self, h_cam: f64, mu: f64, steps: usize) -> DVec3 {
        let r = self.planet_radius_m + h_cam.max(0.0);
        let dist = self
            .distance_to_ground(r, mu)
            .unwrap_or_else(|| self.distance_to_top(r, mu));
        if dist <= 1e-3 {
            return DVec3::ZERO;
        }
        let dt = dist / (steps as f64);
        let mut tau = DVec3::ZERO;
        for i in 0..steps {
            let t = (i as f64 + 0.5) * dt;
            let r_i = (r * r + t * t + 2.0 * r * mu * t)
                .max(self.planet_radius_m * self.planet_radius_m)
                .sqrt();
            let h_i = (r_i - self.planet_radius_m).max(0.0);
            tau += self.extinction_at_altitude(h_i) * dt;
        }
        tau
    }
}

/// CPU-side grid of a precomputed Transmittance LUT for fast bilinear lookup during Multi-Scatter baking & tests.
#[derive(Debug)]
pub struct TransmittanceGrid {
    pub width: usize,
    pub height: usize,
    pub data: Vec<DVec3>,
}

impl TransmittanceGrid {
    pub fn build(profile: &AtmosphereProfile) -> Self {
        let w = TRANSMITTANCE_LUT_WIDTH;
        let h = TRANSMITTANCE_LUT_HEIGHT;
        let mut data = Vec::with_capacity(w * h);
        for y in 0..h {
            let v = (y as f64 + 0.5) / (h as f64);
            for x in 0..w {
                let u = (x as f64 + 0.5) / (w as f64);
                let (r, mu) = profile.uv_to_transmittance_params(u, v);
                data.push(profile.integrate_transmittance(r, mu, 40));
            }
        }
        Self { width: w, height: h, data }
    }

    pub fn sample_uv(&self, u: f64, v: f64) -> DVec3 {
        let fx = (u.clamp(0.0, 1.0) * (self.width as f64) - 0.5).clamp(0.0, (self.width - 1) as f64);
        let fy = (v.clamp(0.0, 1.0) * (self.height as f64) - 0.5).clamp(0.0, (self.height - 1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - (x0 as f64);
        let ty = fy - (y0 as f64);

        let c00 = self.data[y0 * self.width + x0];
        let c10 = self.data[y0 * self.width + x1];
        let c01 = self.data[y1 * self.width + x0];
        let c11 = self.data[y1 * self.width + x1];
        let c0 = c00.lerp(c10, tx);
        let c1 = c01.lerp(c11, tx);
        c0.lerp(c1, ty)
    }

    pub fn sample(&self, profile: &AtmosphereProfile, r: f64, mu: f64) -> DVec3 {
        let (u, v) = profile.transmittance_params_to_uv(r, mu);
        self.sample_uv(u, v)
    }

    pub fn to_bevy_image(&self) -> Image {
        vec3_grid_to_rgba16f_image(self.width, self.height, &self.data)
    }
}

/// CPU-side grid of Hillaire (2020) isotropic infinite-order Multi-Scattering LUT (`32 × 32`).
pub struct MultiScatterGrid {
    pub width: usize,
    pub height: usize,
    pub data: Vec<DVec3>,
}

impl MultiScatterGrid {
    pub fn build(profile: &AtmosphereProfile, trans_grid: &TransmittanceGrid) -> Self {
        let w = MULTISCATTER_LUT_WIDTH;
        let h = MULTISCATTER_LUT_HEIGHT;
        let mut data = Vec::with_capacity(w * h);

        // Precompute 24 uniform Fibonacci-sphere unit directions
        const N_DIRS: usize = 24;
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let mut sphere_dirs = [DVec3::ZERO; N_DIRS];
        for i in 0..N_DIRS {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / (N_DIRS as f64);
            let rad = (1.0 - y * y).max(0.0).sqrt();
            let phi = golden * (i as f64);
            sphere_dirs[i] = DVec3::new(phi.cos() * rad, y, phi.sin() * rad);
        }
        let inv_4pi = 1.0 / (4.0 * std::f64::consts::PI);
        let dir_weight = 1.0 / (N_DIRS as f64); // integral over sphere * (1 / 4pi)

        for py in 0..h {
            let v = (py as f64 + 0.5) / (h as f64);
            // Slight quadratic concentration near the lower atmosphere
            let alt_m = (v * v) * profile.atmosphere_height_m;
            let r0 = profile.planet_radius_m + alt_m;
            let p0 = DVec3::new(0.0, r0, 0.0);

            for px in 0..w {
                let u = (px as f64 + 0.5) / (w as f64);
                let mu_s = u * 2.0 - 1.0;
                let sin_s = (1.0 - mu_s * mu_s).max(0.0).sqrt();
                let sun_dir = DVec3::new(sin_s, mu_s, 0.0);

                let mut l_2nd = DVec3::ZERO;
                let mut f_ms = DVec3::ZERO;

                for rd in sphere_dirs {
                    let mu_view = rd.y;
                    let hit_ground = profile.distance_to_ground(r0, mu_view);
                    let ray_len = hit_ground.unwrap_or_else(|| profile.distance_to_top(r0, mu_view));
                    if ray_len <= 1e-3 {
                        continue;
                    }

                    const STEPS: usize = 16;
                    let dt = ray_len / (STEPS as f64);
                    let mut throughput = DVec3::ONE;
                    let mut lum = DVec3::ZERO;
                    let mut f_acc = DVec3::ZERO;

                    for s in 0..STEPS {
                        let t = (s as f64 + 0.5) * dt;
                        let p = p0 + rd * t;
                        let r_i = p.length().max(profile.planet_radius_m);
                        let h_i = (r_i - profile.planet_radius_m).max(0.0);
                        let up_i = p / r_i;

                        let (scat_r, scat_m) = profile.scattering_at_altitude(h_i);
                        let sigma_s = scat_r + scat_m;
                        let sigma_t = profile.extinction_at_altitude(h_i);
                        let step_trans = DVec3::new(
                            (-sigma_t.x * dt).exp(),
                            (-sigma_t.y * dt).exp(),
                            (-sigma_t.z * dt).exp(),
                        );

                        // Energy-conserving analytical exponential integral `(1 - exp(-σ_t dt)) / σ_t`
                        let integ = DVec3::new(
                            if sigma_t.x > 1e-12 { (1.0 - step_trans.x) / sigma_t.x } else { dt },
                            if sigma_t.y > 1e-12 { (1.0 - step_trans.y) / sigma_t.y } else { dt },
                            if sigma_t.z > 1e-12 { (1.0 - step_trans.z) / sigma_t.z } else { dt },
                        );

                        // Multi-scatter transfer factor `f_ms`
                        f_acc += throughput * sigma_s * integ;

                        // Direct solar contribution at this sample (if not shadowed by planet)
                        let mu_s_i = up_i.dot(sun_dir).clamp(-1.0, 1.0);
                        let horizon_cos = -(1.0 - (profile.planet_radius_m / r_i).powi(2)).max(0.0).sqrt();
                        if mu_s_i > horizon_cos {
                            let sun_t = trans_grid.sample(profile, r_i, mu_s_i);
                            lum += throughput * sun_t * sigma_s * (inv_4pi) * integ;
                        }

                        throughput *= step_trans;
                    }

                    // Diffuse planetary ground bounce
                    if hit_ground.is_some() {
                        let p_g = p0 + rd * ray_len;
                        let up_g = p_g.normalize();
                        let ndotl = up_g.dot(sun_dir).max(0.0);
                        if ndotl > 0.0 {
                            let sun_t_g = trans_grid.sample(profile, profile.planet_radius_m + 1.0, ndotl);
                            lum += throughput * sun_t_g * profile.ground_albedo * (ndotl / std::f64::consts::PI);
                        }
                    }

                    l_2nd += lum * dir_weight;
                    f_ms += f_acc * dir_weight;
                }

                // Infinite geometric series: Ψ_ms = L_2nd / (1 - f_ms), safely clamped to conserve energy
                let psi = DVec3::new(
                    l_2nd.x / (1.0 - f_ms.x.clamp(0.0, 0.92)),
                    l_2nd.y / (1.0 - f_ms.y.clamp(0.0, 0.92)),
                    l_2nd.z / (1.0 - f_ms.z.clamp(0.0, 0.92)),
                );
                data.push(psi.clamp(DVec3::ZERO, DVec3::splat(8.0)));
            }
        }

        Self { width: w, height: h, data }
    }

    pub fn to_bevy_image(&self) -> Image {
        vec3_grid_to_rgba16f_image(self.width, self.height, &self.data)
    }
}

/// Converts a linear f64 RGB grid into an `Rgba16Float` Bevy `Image` with linear clamp-to-edge sampling.
fn vec3_grid_to_rgba16f_image(width: usize, height: usize, data: &[DVec3]) -> Image {
    let mut bytes = Vec::with_capacity(width * height * 8);
    for v in data {
        let r = f32_to_f16_bits(v.x.max(0.0) as f32);
        let g = f32_to_f16_bits(v.y.max(0.0) as f32);
        let b = f32_to_f16_bits(v.z.max(0.0) as f32);
        let a = f32_to_f16_bits(1.0_f32);
        bytes.extend_from_slice(&r.to_le_bytes());
        bytes.extend_from_slice(&g.to_le_bytes());
        bytes.extend_from_slice(&b.to_le_bytes());
        bytes.extend_from_slice(&a.to_le_bytes());
    }
    let mut img = Image::new(
        Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        label: Some("atmosphere_lut_sampler".to_string()),
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    img
}

/// IEEE 754 binary32 (`f32`) to binary16 (`f16`) conversion (handles normal, subnormal, zero, clamp to max finite).
/// Subnormal `f16` holds 10 mantissa bits (`2^-15 .. 2^-24`), so any exponent `< -24` (`shift > 10`)
/// MUST flush cleanly to zero — never shifting a `u32` by `>= 32`!
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    if !val.is_finite() {
        return if val.is_sign_negative() { 0xFBFF } else { 0x7BFF };
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;

    if exp > 15 {
        // Saturate to max finite f16 (65504.0)
        return sign | 0x7BFF;
    }
    if exp < -14 {
        // f16 subnormal range: exp in [-24, -15] => shift in [1, 10], shift + 13 in [14, 23] (< 32!)
        let shift = -14 - exp;
        if shift > 10 {
            return sign;
        }
        let mant = (0x0080_0000 | frac) >> (shift + 13);
        return sign | (mant as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    sign | h_exp | h_frac
}

/// Precomputed GPU texture handles, CPU transmittance grid, and SI profile for one atmospheric world.
#[derive(Clone, Debug)]
pub struct BakedAtmosphereLuts {
    pub profile: AtmosphereProfile,
    pub transmittance_grid: std::sync::Arc<TransmittanceGrid>,
    pub transmittance_lut: Handle<Image>,
    pub multiscatter_lut: Handle<Image>,
}

/// Shared Bevy Resource holding all precomputed physical atmosphere LUTs (~432 KB total VRAM).
#[derive(Resource, Clone, Debug)]
pub struct AtmosphereLutBank {
    pub terra: BakedAtmosphereLuts,
    pub mars: BakedAtmosphereLuts,
    pub venus: BakedAtmosphereLuts,
    pub titan: BakedAtmosphereLuts,
    pub uranus: BakedAtmosphereLuts,
    pub neptune: BakedAtmosphereLuts,
}

impl FromWorld for AtmosphereLutBank {
    fn from_world(world: &mut World) -> Self {
        let mut images = world.resource_mut::<Assets<Image>>();
        Self::build(&mut images)
    }
}

impl AtmosphereLutBank {
    pub fn build(images: &mut Assets<Image>) -> Self {
        let t_start = std::time::Instant::now();
        let profiles = [
            AtmosphereProfile::terra(),
            AtmosphereProfile::mars(),
            AtmosphereProfile::venus(),
            AtmosphereProfile::titan(),
            AtmosphereProfile::uranus(),
            AtmosphereProfile::neptune(),
        ];

        let bake_one =
            |profile: AtmosphereProfile| -> (AtmosphereProfile, std::sync::Arc<TransmittanceGrid>, Image, Image) {
                let t_grid = TransmittanceGrid::build(&profile);
                let ms_grid = MultiScatterGrid::build(&profile, &t_grid);
                let t_img = t_grid.to_bevy_image();
                let ms_img = ms_grid.to_bevy_image();
                (profile, std::sync::Arc::new(t_grid), t_img, ms_img)
            };

        // Compute all 6 planetary Transmittance + Multi-Scattering LUTs in parallel across CPU cores
        // via Bevy's built-in ComputeTaskPool (falls back cleanly to sequential in minimal headless tests).
        let (baked, parallel) = if let Some(pool) = bevy::tasks::ComputeTaskPool::try_get() {
            let results: Vec<(AtmosphereProfile, std::sync::Arc<TransmittanceGrid>, Image, Image)> =
                pool.scope(|scope| {
                    for profile in profiles {
                        scope.spawn(async move { bake_one(profile) });
                    }
                });
            (results, true)
        } else {
            (profiles.into_iter().map(bake_one).collect(), false)
        };

        let mut iter = baked.into_iter().map(|(profile, t_grid, t_img, ms_img)| {
            debug!(
                "[Atmosphere] Baked Bruneton/Hillaire LUTs for {} (R_p={:.0} km, H_top={:.0} km)",
                profile.name,
                profile.planet_radius_m / 1_000.0,
                profile.atmosphere_height_m / 1_000.0
            );
            BakedAtmosphereLuts {
                profile,
                transmittance_grid: t_grid,
                transmittance_lut: images.add(t_img),
                multiscatter_lut: images.add(ms_img),
            }
        });

        let bank = Self {
            terra: iter.next().expect("terra LUT"),
            mars: iter.next().expect("mars LUT"),
            venus: iter.next().expect("venus LUT"),
            titan: iter.next().expect("titan LUT"),
            uranus: iter.next().expect("uranus LUT"),
            neptune: iter.next().expect("neptune LUT"),
        };

        info!(
            "[Atmosphere] Baked all 6 Bruneton/Hillaire LUT sets in {:.1} ms (parallel={})",
            t_start.elapsed().as_secs_f64() * 1000.0,
            parallel
        );
        bank
    }

    pub fn for_planet_opt(&self, name: &str) -> Option<&BakedAtmosphereLuts> {
        match name {
            "Terra" | "Earth" => Some(&self.terra),
            "Mars" => Some(&self.mars),
            "Venus" => Some(&self.venus),
            "Titan" => Some(&self.titan),
            "Uranus" => Some(&self.uranus),
            "Neptune" => Some(&self.neptune),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn for_planet(&self, name: &str) -> &BakedAtmosphereLuts {
        self.for_planet_opt(name).unwrap_or(&self.terra)
    }
}

/// Packs physical SI scattering/absorption coefficients into GPU `Vec4` uniform slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereGpuProfile {
    /// XYZ = Rayleigh `β_R` (m⁻¹), W = Rayleigh scale height `H_R` (m)
    pub rayleigh_beta_and_h: Vec4,
    /// XYZ = Mie scattering `β_{M,s}` (m⁻¹), W = Mie scale height `H_M` (m)
    pub mie_scatter_and_h: Vec4,
    /// XYZ = Mie extinction `β_{M,e}` (m⁻¹), W = Henyey-Greenstein `g`
    pub mie_ext_and_g: Vec4,
    /// XYZ = Ozone/CH4 absorption `β_abs` (m⁻¹), W = absorption center altitude `h_0` (m)
    pub abs_beta_and_center: Vec4,
    /// X = absorption half-width `w` (m), Y = Sun angular radius (rad), Z = solar irradiance scale, W = reserved
    pub abs_width_sun_rad_scale: Vec4,
}

impl From<AtmosphereProfile> for AtmosphereGpuProfile {
    fn from(p: AtmosphereProfile) -> Self {
        Self {
            rayleigh_beta_and_h: Vec4::new(
                p.rayleigh_scattering.x as f32,
                p.rayleigh_scattering.y as f32,
                p.rayleigh_scattering.z as f32,
                p.rayleigh_scale_height_m as f32,
            ),
            mie_scatter_and_h: Vec4::new(
                p.mie_scattering.x as f32,
                p.mie_scattering.y as f32,
                p.mie_scattering.z as f32,
                p.mie_scale_height_m as f32,
            ),
            mie_ext_and_g: Vec4::new(
                p.mie_extinction.x as f32,
                p.mie_extinction.y as f32,
                p.mie_extinction.z as f32,
                p.mie_g as f32,
            ),
            abs_beta_and_center: Vec4::new(
                p.absorption_extinction.x as f32,
                p.absorption_extinction.y as f32,
                p.absorption_extinction.z as f32,
                p.absorption_center_m as f32,
            ),
            abs_width_sun_rad_scale: Vec4::new(
                p.absorption_half_width_m as f32,
                p.sun_angular_radius_rad as f32,
                p.solar_irradiance_scale,
                p.max_ray_steps as f32,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_terra_transmittance_zenith_horizon_and_space() {
        let p = AtmosphereProfile::terra();
        let grid = TransmittanceGrid::build(&p);

        // 1. Sea-level zenith (r = R_earth, mu = 1.0): blue scatters much more strongly than red
        let t_zenith = grid.sample(&p, p.planet_radius_m, 1.0);
        assert!(
            t_zenith.x > t_zenith.y && t_zenith.y > t_zenith.z,
            "Rayleigh λ^-4 must yield T_red > T_green > T_blue at sea-level zenith, got {:?}",
            t_zenith
        );
        assert!(
            t_zenith.x > 0.90 && t_zenith.x < 0.98 && t_zenith.z > 0.70 && t_zenith.z < 0.85,
            "Sea-level zenith transmittance must match physical Earth atmosphere, got {:?}",
            t_zenith
        );

        // 2. Sea-level sunset horizon (mu = 0.0): blue almost completely extinguished, red survives!
        let t_horizon = grid.sample(&p, p.planet_radius_m, 0.0);
        assert!(
            t_horizon.x > t_horizon.z * 5.0 && t_horizon.z < 0.02,
            "Horizon sunset transmittance must strongly redden sunlight (T_red >> T_blue), got {:?}",
            t_horizon
        );

        // 3. Top of atmosphere (Kármán line, 100 km): vacuum transmittance == 1.0
        let t_space = grid.sample(&p, p.outer_radius_m(), 1.0);
        assert!(
            (t_space - DVec3::ONE).length() < 0.02,
            "Top-of-atmosphere transmittance must approach 1.0, got {:?}",
            t_space
        );
    }

    #[test]
    fn test_altitude_optical_depth_monotonically_thickens_on_descent() {
        let p = AtmosphereProfile::terra();
        let altitudes = [95_000.0, 50_000.0, 20_000.0, 8_000.0, 2_000.0, 500.0, 0.0];
        let mut prev_tau_blue = -1.0_f64;
        for alt in altitudes {
            // Overhead sky optical depth increases exponentially as ship descends toward sea level
            let tau = p.optical_depth_from_altitude(alt, 0.5, 48);
            assert!(
                tau.z > prev_tau_blue,
                "Sky optical depth must strictly increase on descent: alt={} m gave tau_b={:.5} <= prev {:.5}",
                alt,
                tau.z,
                prev_tau_blue
            );
            prev_tau_blue = tau.z;
        }
        // Sea-level optical depth must be > 50x denser than 40 km stratosphere!
        let tau_40km = p.optical_depth_from_altitude(40_000.0, 1.0, 48);
        let tau_0m = p.optical_depth_from_altitude(0.0, 1.0, 48);
        assert!(
            tau_0m.z > tau_40km.z * 50.0,
            "Sea-level air column ({:.4}) must be >50x denser than 40 km stratosphere ({:.6})",
            tau_0m.z,
            tau_40km.z
        );
    }

    #[test]
    fn test_f32_to_f16_bits_exact_and_no_subnormal_overflow() {
        // Decode helper to verify encoded f16 value monotonically stays finite and accurate
        fn f16_bits_to_f32(h: u16) -> f32 {
            let sign = if (h & 0x8000) != 0 { -1.0_f32 } else { 1.0_f32 };
            let exp = ((h >> 10) & 0x1F) as i32;
            let frac = (h & 0x03FF) as f32;
            assert!(exp != 31, "f16 bits 0x{:04X} must NEVER encode NaN or Inf!", h);
            if exp == 0 {
                sign * (frac / 1024.0) * 2.0_f32.powi(-14)
            } else {
                sign * (1.0 + frac / 1024.0) * 2.0_f32.powi(exp - 15)
            }
        }

        // Exact key values
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(0.0)), 0.0);
        assert!((f16_bits_to_f32(f32_to_f16_bits(1.0)) - 1.0).abs() < 1e-3);
        assert!((f16_bits_to_f32(f32_to_f16_bits(0.5)) - 0.5).abs() < 1e-3);

        // Regression test across the EXACT exponential decay band (2^-15 .. 2^-126, including 2^-33..2^-38)
        // that previously triggered u32 shift-by-32 wrap into huge garbage f16 spikes!
        for p in 1..=126 {
            let v = 2.0_f32.powi(-p) * 1.375;
            let h = f32_to_f16_bits(v);
            let decoded = f16_bits_to_f32(h);
            assert!(
                decoded >= 0.0 && decoded <= v * 1.01 + 1e-7,
                "f16 overflow for 2^-{} ({:e}): encoded 0x{:04X} -> decoded {:e}",
                p,
                v,
                h,
                decoded
            );
            if p >= 25 {
                assert_eq!(h, 0, "Values < 2^-24 (2^-{}) must flush to 0x0000, got 0x{:04X}", p, h);
            }
        }

        // Non-finite inputs must clamp to max finite (never NaN/Inf)
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x7BFF);
    }

    #[test]
    fn test_all_six_planetary_luts_finite_and_energy_conserving() {
        let profiles = [
            AtmosphereProfile::terra(),
            AtmosphereProfile::mars(),
            AtmosphereProfile::venus(),
            AtmosphereProfile::titan(),
            AtmosphereProfile::uranus(),
            AtmosphereProfile::neptune(),
        ];
        for p in profiles {
            let t_grid = TransmittanceGrid::build(&p);
            for (idx, t) in t_grid.data.iter().enumerate() {
                assert!(
                    t.is_finite() && t.min_element() >= 0.0 && t.max_element() <= 1.0001,
                    "{} transmittance texel {} out of [0,1]: {:?}",
                    p.name,
                    idx,
                    t
                );
            }
            let ms_grid = MultiScatterGrid::build(&p, &t_grid);
            for (idx, ms) in ms_grid.data.iter().enumerate() {
                assert!(
                    ms.is_finite() && ms.min_element() >= 0.0 && ms.max_element() <= 8.01,
                    "{} multiscatter texel {} out of bounds: {:?}",
                    p.name,
                    idx,
                    ms
                );
            }
            // Verify Venus & Titan dense atmospheres produce strong multi-scattering
            let max_ms = ms_grid
                .data
                .iter()
                .map(|v| v.max_element())
                .fold(0.0_f64, f64::max);
            assert!(
                max_ms > 0.01,
                "{} multiscatter LUT unexpectedly dark: max={}",
                p.name,
                max_ms
            );
        }
    }
}
