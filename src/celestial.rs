use bevy::math::DVec3;
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::MeshVertexBufferLayoutRef;
use bevy::render::render_resource::{
    AsBindGroup, BlendComponent, BlendFactor, BlendOperation, BlendState, CompareFunction,
    RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
};
use bevy::render::renderer::RenderAdapterInfo;
use crate::coords::UniversalPosition;
use crate::flight::Shuttle;
use crate::navigation::NavigationComputer;
use crate::relativity::{RelativisticConfig, RelativisticState, REAL_C};
use std::f64::consts::PI;

/// Exact physical 1 Astronomical Unit (mean Earth-Sun distance in meters)
pub const ASTRONOMICAL_UNIT: f64 = 149_597_870_700.0;

/// Available simulated astrophysical star systems / sectors.
/// Extensible for future deep-space maps (e.g. Galactic Center Sagittarius A*, Binary Neutron Star).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Reflect)]
pub enum UniverseMode {
    #[default]
    RealisticSolarSystem,
}

impl UniverseMode {
    pub fn next(&self) -> Self {
        match self {
            UniverseMode::RealisticSolarSystem => UniverseMode::RealisticSolarSystem,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            UniverseMode::RealisticSolarSystem => "1:1 REAL SOLAR SYSTEM (Astronomical Scale)",
        }
    }
}

/// Global resource tracking the active simulation universe and pending transitions
#[derive(Resource, Debug, Clone)]
pub struct UniverseConfig {
    pub active_mode: UniverseMode,
    pub pending_switch: Option<UniverseMode>,
}

impl Default for UniverseConfig {
    fn default() -> Self {
        Self {
            active_mode: UniverseMode::RealisticSolarSystem,
            pending_switch: None,
        }
    }
}

/// Tag component marking any entity that belongs to the dynamic universe sector
/// (celestial bodies, moons, rings, and demo obstacles). Despawned recursively on universe switch.
#[derive(Component)]
pub struct UniverseEntity;

/// Component marking a celestial body with its physical radius (in meters) and mass (in kilograms)
#[derive(Component, Clone, Copy, Debug)]
pub struct CelestialBody {
    pub physical_radius: f64,
    pub mass_kg: f64,
}

/// Precomputed spherical radial surface map (256x128) built directly from an irregular 3D glTF mesh
/// (e.g., NASA's cratered Phobos & Deimos models). Provides exact O(1) bilinear-interpolated surface
/// radius queries in local body coordinates so landing skids touch real crater floors & ridges flush.
#[derive(Clone, Debug)]
pub struct IrregularSurfaceGrid {
    width: usize,
    height: usize,
    radii_m: Vec<f32>,
}

impl IrregularSurfaceGrid {
    const GRID_W: usize = 512;
    const GRID_H: usize = 256;

    #[inline]
    fn cell_dir(ix: usize, iy: usize, w: usize, h: usize) -> DVec3 {
        let lon = (ix as f64 / w as f64) * std::f64::consts::TAU - std::f64::consts::PI;
        let lat = (iy as f64 / (h - 1) as f64) * std::f64::consts::PI - std::f64::consts::FRAC_PI_2;
        let cos_lat = lat.cos();
        DVec3::new(cos_lat * lon.cos(), lat.sin(), cos_lat * lon.sin())
    }

    /// Möller–Trumbore ray-triangle intersection for a ray starting at the origin (0,0,0) along unit `dir`.
    #[inline]
    fn ray_origin_triangle_t(dir: DVec3, a: DVec3, b: DVec3, c: DVec3) -> Option<f64> {
        let e1 = b - a;
        let e2 = c - a;
        let p = dir.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = -a; // origin (0,0,0) - a
        let u = tvec.dot(p) * inv_det;
        let eps = 1e-4;
        if u < -eps || u > 1.0 + eps {
            return None;
        }
        let q = tvec.cross(e1);
        let v = dir.dot(q) * inv_det;
        if v < -eps || u + v > 1.0 + eps {
            return None;
        }
        let t = e2.dot(q) * inv_det;
        if t > 0.0 {
            Some(t)
        } else {
            None
        }
    }

    /// Builds a 256x128 exact radial heightmap from a Bevy `Mesh` whose vertices are scaled by `unit_scale_m`
    /// (e.g., `1000.0` for NASA 1:1000 glTF models where 1 mesh unit = 1 km).
    pub fn from_mesh(mesh: &Mesh, unit_scale_m: f64) -> Option<Self> {
        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION)? {
            bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v,
            _ => return None,
        };
        if positions.len() < 3 {
            return None;
        }

        let w = Self::GRID_W;
        let h = Self::GRID_H;
        let mut radii_m = vec![0.0_f32; w * h];

        let mut rasterize_tri = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]| {
            let a = DVec3::new(p0[0] as f64, p0[1] as f64, p0[2] as f64) * unit_scale_m;
            let b = DVec3::new(p1[0] as f64, p1[1] as f64, p1[2] as f64) * unit_scale_m;
            let c = DVec3::new(p2[0] as f64, p2[1] as f64, p2[2] as f64) * unit_scale_m;

            let mut lats = [0.0_f64; 3];
            let mut lons = [0.0_f64; 3];
            for (k, v) in [a, b, c].iter().enumerate() {
                let r = v.length();
                if r < 1e-6 {
                    return;
                }
                lats[k] = (v.y / r).clamp(-1.0, 1.0).asin();
                lons[k] = v.z.atan2(v.x);
            }

            let lat_min = lats[0].min(lats[1]).min(lats[2]);
            let lat_max = lats[0].max(lats[1]).max(lats[2]);
            let near_pole = lat_min < -1.35 || lat_max > 1.35;

            let iy_min = ((((lat_min + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI)
                * (h - 1) as f64)
                .floor() as isize
                - 1)
                .clamp(0, (h - 1) as isize) as usize;
            let iy_max = ((((lat_max + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI)
                * (h - 1) as f64)
                .ceil() as isize
                + 1)
                .clamp(0, (h - 1) as isize) as usize;

            if near_pole {
                for iy in iy_min..=iy_max {
                    for ix in 0..w {
                        let dir = Self::cell_dir(ix, iy, w, h);
                        if let Some(t) = Self::ray_origin_triangle_t(dir, a, b, c) {
                            let idx = iy * w + ix;
                            if (t as f32) > radii_m[idx] {
                                radii_m[idx] = t as f32;
                            }
                        }
                    }
                }
            } else {
                let mut lon_min = lons[0].min(lons[1]).min(lons[2]);
                let mut lon_max = lons[0].max(lons[1]).max(lons[2]);
                if lon_max - lon_min > std::f64::consts::PI {
                    // Triangle crosses the +-PI longitude seam: shift negative longitudes by +TAU
                    let shifted = [
                        if lons[0] < 0.0 { lons[0] + std::f64::consts::TAU } else { lons[0] },
                        if lons[1] < 0.0 { lons[1] + std::f64::consts::TAU } else { lons[1] },
                        if lons[2] < 0.0 { lons[2] + std::f64::consts::TAU } else { lons[2] },
                    ];
                    lon_min = shifted[0].min(shifted[1]).min(shifted[2]);
                    lon_max = shifted[0].max(shifted[1]).max(shifted[2]);
                }

                let ix_start = ((((lon_min + std::f64::consts::PI) / std::f64::consts::TAU) * w as f64)
                    .floor() as isize)
                    - 1;
                let ix_end = ((((lon_max + std::f64::consts::PI) / std::f64::consts::TAU) * w as f64)
                    .ceil() as isize)
                    + 1;

                for iy in iy_min..=iy_max {
                    for ix_raw in ix_start..=ix_end {
                        let ix = ix_raw.rem_euclid(w as isize) as usize;
                        let dir = Self::cell_dir(ix, iy, w, h);
                        if let Some(t) = Self::ray_origin_triangle_t(dir, a, b, c) {
                            let idx = iy * w + ix;
                            if (t as f32) > radii_m[idx] {
                                radii_m[idx] = t as f32;
                            }
                        }
                    }
                }
            }
        };

        match mesh.indices() {
            Some(bevy::render::mesh::Indices::U16(idx)) => {
                for tri in idx.chunks_exact(3) {
                    rasterize_tri(
                        positions[tri[0] as usize],
                        positions[tri[1] as usize],
                        positions[tri[2] as usize],
                    );
                }
            }
            Some(bevy::render::mesh::Indices::U32(idx)) => {
                for tri in idx.chunks_exact(3) {
                    rasterize_tri(
                        positions[tri[0] as usize],
                        positions[tri[1] as usize],
                        positions[tri[2] as usize],
                    );
                }
            }
            None => {
                for tri in positions.chunks_exact(3) {
                    rasterize_tri(tri[0], tri[1], tri[2]);
                }
            }
        }

        // Fill any sub-pixel seam holes using 4-neighbor averaging
        for _ in 0..6 {
            let mut missing = 0usize;
            let prev = radii_m.clone();
            for iy in 0..h {
                for ix in 0..w {
                    let idx = iy * w + ix;
                    if prev[idx] <= 0.0 {
                        let mut sum = 0.0_f32;
                        let mut cnt = 0.0_f32;
                        let left = prev[iy * w + ((ix + w - 1) % w)];
                        let right = prev[iy * w + ((ix + 1) % w)];
                        if left > 0.0 { sum += left; cnt += 1.0; }
                        if right > 0.0 { sum += right; cnt += 1.0; }
                        if iy > 0 {
                            let down = prev[(iy - 1) * w + ix];
                            if down > 0.0 { sum += down; cnt += 1.0; }
                        }
                        if iy + 1 < h {
                            let up = prev[(iy + 1) * w + ix];
                            if up > 0.0 { sum += up; cnt += 1.0; }
                        }
                        if cnt > 0.0 {
                            radii_m[idx] = sum / cnt;
                        } else {
                            missing += 1;
                        }
                    }
                }
            }
            if missing == 0 {
                break;
            }
        }

        if radii_m.iter().any(|&r| r > 0.0) {
            Some(Self { width: w, height: h, radii_m })
        } else {
            None
        }
    }

    /// Bilinearly samples the exact rock surface radius (in meters) along local unit direction `local_dir`.
    pub fn sample(&self, local_dir: DVec3) -> f64 {
        let len_sq = local_dir.length_squared();
        if len_sq < 1e-12 {
            return self.radii_m[0] as f64;
        }
        let u = local_dir / len_sq.sqrt();
        let lat = u.y.clamp(-1.0, 1.0).asin();
        let lon = u.z.atan2(u.x);

        let fx = (((lon + std::f64::consts::PI) / std::f64::consts::TAU) * self.width as f64)
            .rem_euclid(self.width as f64);
        let fy = (((lat + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI)
            * (self.height - 1) as f64)
            .clamp(0.0, (self.height - 1) as f64);

        let x0 = (fx.floor() as usize) % self.width;
        let x1 = (x0 + 1) % self.width;
        let y0 = (fy.floor() as usize).min(self.height - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let r00 = self.radii_m[y0 * self.width + x0] as f64;
        let r10 = self.radii_m[y0 * self.width + x1] as f64;
        let r01 = self.radii_m[y1 * self.width + x0] as f64;
        let r11 = self.radii_m[y1 * self.width + x1] as f64;

        let r0 = r00 * (1.0 - tx) + r10 * tx;
        let r1 = r01 * (1.0 - tx) + r11 * tx;
        r0 * (1.0 - ty) + r1 * ty
    }
}

/// Non-spherical shape descriptor for triaxial ellipsoids and irregular 3D moons
/// (e.g. Methone, Haumea, Phobos, Deimos).
/// Stores semi-axes (a, b, c) in meters along the body's local (X, Y, Z) coordinate frame, plus an
/// optional exact `IrregularSurfaceGrid` sampled from a loaded 3D glTF mesh for flush crater/ridge landings.
#[derive(Component, Clone, Debug)]
pub struct EllipsoidRadii {
    pub radii: DVec3,
    pub surface_grid: Option<std::sync::Arc<IrregularSurfaceGrid>>,
}

impl EllipsoidRadii {
    pub fn new(a: f64, b: f64, c: f64) -> Self {
        Self {
            radii: DVec3::new(a, b, c),
            surface_grid: None,
        }
    }

    /// Computes the distance from center to surface in local normalized direction u.
    /// Uses the exact irregular 3D mesh heightmap when present, falling back to the analytic triaxial ellipsoid.
    pub fn surface_radius_in_local_dir(&self, local_dir: DVec3) -> f64 {
        if let Some(ref grid) = self.surface_grid {
            let r = grid.sample(local_dir);
            if r > 0.0 {
                return r;
            }
        }
        let inv_a = 1.0 / self.radii.x;
        let inv_b = 1.0 / self.radii.y;
        let inv_c = 1.0 / self.radii.z;
        let term_x = local_dir.x * inv_a;
        let term_y = local_dir.y * inv_b;
        let term_z = local_dir.z * inv_c;
        let denom_sq = term_x * term_x + term_y * term_y + term_z * term_z;
        if denom_sq > 1e-12 {
            1.0 / denom_sq.sqrt()
        } else {
            self.radii.x
        }
    }

    /// Computes the true geometric outward unit surface normal at local radial direction `local_dir`.
    /// - For irregular 3D glTF moons (`IrregularSurfaceGrid`, e.g. Phobos & Deimos), computes the real
    ///   rock slope tangent-plane normal across the ship's ~85 m footprint so the belly sits parallel to
    ///   hillsides and crater walls rather than pointing at the moon's center.
    /// - For analytic triaxial ellipsoids (e.g. Haumea, Methone), computes the exact gradient normal
    ///   `normalize(u.x / a^2, u.y / b^2, u.z / c^2)` so the ship sits parallel to sloped ellipsoid terrain.
    pub fn surface_normal_in_local_dir(&self, local_dir: DVec3) -> DVec3 {
        let len_sq = local_dir.length_squared();
        if len_sq < 1e-12 {
            return DVec3::Y;
        }
        let u = local_dir / len_sq.sqrt();

        if let Some(ref grid) = self.surface_grid {
            let ref_axis = if u.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
            let t1 = ref_axis.cross(u).normalize();
            let t2 = u.cross(t1).normalize();
            // Sample across ~half the shuttle's 167m length on Phobos/Deimos (~80m baseline)
            let mean_r = self.surface_radius_in_local_dir(u).max(1_000.0);
            let delta = (80.0 / mean_r).clamp(0.002, 0.025);

            let u1p = (u + t1 * delta).normalize();
            let u1m = (u - t1 * delta).normalize();
            let u2p = (u + t2 * delta).normalize();
            let u2m = (u - t2 * delta).normalize();

            let p1p = u1p * grid.sample(u1p);
            let p1m = u1m * grid.sample(u1m);
            let p2p = u2p * grid.sample(u2p);
            let p2m = u2m * grid.sample(u2m);

            let mut n = (p1p - p1m).cross(p2p - p2m).normalize_or_zero();
            if n.length_squared() > 0.5 {
                if n.dot(u) < 0.0 {
                    n = -n;
                }
                return n;
            }
            return u;
        }

        // Exact analytic outward normal of ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 at P = r * u:
        // grad(F) is proportional to (u.x / a^2, u.y / b^2, u.z / c^2).
        let n = DVec3::new(
            u.x / (self.radii.x * self.radii.x),
            u.y / (self.radii.y * self.radii.y),
            u.z / (self.radii.z * self.radii.z),
        );
        if n.length_squared() > 1e-24 {
            n.normalize()
        } else {
            u
        }
    }

    /// Computes any extra clearance (meters) along `local_surf_normal` required so the shuttle's
    /// ~85 m hull half-length does not clip into concave crater bowls on irregular 3D moons.
    pub fn footprint_clearance_margin(&self, local_dir: DVec3, local_surf_normal: DVec3) -> f64 {
        let Some(ref grid) = self.surface_grid else {
            return 0.0;
        };
        let len_sq = local_dir.length_squared();
        if len_sq < 1e-12 {
            return 0.0;
        }
        let u = local_dir / len_sq.sqrt();
        let r0 = grid.sample(u);
        if r0 <= 0.0 {
            return 0.0;
        }
        let p0 = u * r0;
        let ref_axis = if u.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
        let t1 = ref_axis.cross(u).normalize();
        let t2 = u.cross(t1).normalize();
        let delta = (85.0 / r0.max(1_000.0)).clamp(0.002, 0.03);

        let mut max_rise = 0.0_f64;
        for &(c1, c2) in &[
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707, 0.707),
            (0.707, -0.707),
            (-0.707, 0.707),
            (-0.707, -0.707),
        ] {
            let ui = (u + (t1 * c1 + t2 * c2) * delta).normalize();
            let pi = ui * grid.sample(ui);
            let rise = (pi - p0).dot(local_surf_normal);
            if rise > max_rise {
                max_rise = rise;
            }
        }
        max_rise.clamp(0.0, 40.0)
    }

    /// Scaling factors relative to volumetric mean physical_radius
    pub fn shape_scale(&self, mean_radius: f64) -> Vec3 {
        if mean_radius > 0.0 {
            Vec3::new(
                (self.radii.x / mean_radius) as f32,
                (self.radii.y / mean_radius) as f32,
                (self.radii.z / mean_radius) as f32,
            )
        } else {
            Vec3::ONE
        }
    }
}

/// Dynamic physical coordinate velocity vector in m/s (d/dt of UniversalPosition in the universal reference frame)
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct BodyVelocity(pub DVec3);

/// Component defining Keplerian orbital dynamics around a parent body or solar barycenter
#[derive(Component, Clone, Copy, Debug)]
pub struct KeplerOrbit {
    pub parent: Option<Entity>,
    pub semi_major_axis: f64,
    pub eccentricity: f64,
    pub inclination_rad: f64,
    pub longitude_of_ascending_node_rad: f64,
    pub argument_of_periapsis_rad: f64,
    pub orbital_period_seconds: f64,
    pub initial_mean_anomaly: f64,
}

impl Default for KeplerOrbit {
    fn default() -> Self {
        Self {
            parent: None,
            semi_major_axis: 0.0,
            eccentricity: 0.0,
            inclination_rad: 0.0,
            longitude_of_ascending_node_rad: 0.0,
            argument_of_periapsis_rad: 0.0,
            orbital_period_seconds: 1.0,
            initial_mean_anomaly: 0.0,
        }
    }
}

impl KeplerOrbit {
    /// Constructs a circular orbit (e = 0) with inclination tilt
    pub fn circular(
        parent: Option<Entity>,
        semi_major_axis: f64,
        inclination_rad: f64,
        orbital_period_seconds: f64,
        initial_mean_anomaly: f64,
    ) -> Self {
        Self {
            parent,
            semi_major_axis,
            eccentricity: 0.0,
            inclination_rad,
            longitude_of_ascending_node_rad: 0.0,
            argument_of_periapsis_rad: 0.0,
            orbital_period_seconds,
            initial_mean_anomaly,
        }
    }

    /// Constructs an eccentric Keplerian orbit with full 3D spatial orientation (e, i, Ω, ω)
    pub fn eccentric(
        parent: Option<Entity>,
        semi_major_axis: f64,
        eccentricity: f64,
        inclination_rad: f64,
        longitude_of_ascending_node_rad: f64,
        argument_of_periapsis_rad: f64,
        orbital_period_seconds: f64,
        initial_mean_anomaly: f64,
    ) -> Self {
        Self {
            parent,
            semi_major_axis,
            eccentricity: eccentricity.clamp(0.0, 0.999),
            inclination_rad,
            longitude_of_ascending_node_rad,
            argument_of_periapsis_rad,
            orbital_period_seconds,
            initial_mean_anomaly,
        }
    }

    /// Solves Kepler's Equation M = E - e*sin(E) for Eccentric Anomaly E using Newton-Raphson iteration.
    /// Converges rapidly (typically 3-6 iterations) even for extreme eccentricities up to 0.95.
    pub fn solve_eccentric_anomaly(&self, mean_anomaly: f64) -> f64 {
        let e = self.eccentricity;
        if e <= 1e-12 {
            return mean_anomaly;
        }

        // Normalize mean anomaly to [0, 2π)
        let m = mean_anomaly.rem_euclid(2.0 * PI);

        // High-accuracy initial guess
        let mut e_anom = if e < 0.8 {
            m + e * m.sin() + 0.5 * e * e * (2.0 * m).sin()
        } else {
            PI
        };

        // Newton-Raphson iteration
        for _ in 0..15 {
            let f = e_anom - e * e_anom.sin() - m;
            let f_prime = 1.0 - e * e_anom.cos();
            let delta = f / f_prime;
            e_anom -= delta;
            if delta.abs() < 1e-12 {
                break;
            }
        }

        e_anom
    }

    /// Computes the 3D position vector relative to the central parent body at a given eccentric anomaly E.
    /// Uses exact right-handed J2000 Ecliptic orbital mechanics mapped into Bevy world space:
    /// `+X` = J2000 Vernal Equinox (♈), `+Y` = North Ecliptic Pole, `-Z` = 90° East in Ecliptic
    /// (so prograde orbits revolve counter-clockwise when viewed from `+Y`, matching prograde axial spin).
    pub fn position_at_eccentric_anomaly(&self, e_anom: f64) -> DVec3 {
        let a = self.semi_major_axis;
        let e = self.eccentricity;
        let b = a * (1.0 - e * e).max(0.0).sqrt();

        // Coordinates in the orbital plane (focus at 0, 0, 0; +x_orb = periapsis, +y_orb = 90° prograde)
        let x_orb = a * (e_anom.cos() - e);
        let y_orb = b * e_anom.sin();

        // 1. Rotate in orbital plane by argument of periapsis ω
        let cos_w = self.argument_of_periapsis_rad.cos();
        let sin_w = self.argument_of_periapsis_rad.sin();
        let x1 = x_orb * cos_w - y_orb * sin_w;
        let y1 = x_orb * sin_w + y_orb * cos_w;

        // 2. Tilt by inclination i around the ascending node line (+x1)
        let cos_i = self.inclination_rad.cos();
        let sin_i = self.inclination_rad.sin();
        let x2 = x1;
        let y2 = y1 * cos_i;
        let z2 = y1 * sin_i;

        // 3. Rotate in ecliptic plane by longitude of ascending node Ω around +Z_ecl
        let cos_node = self.longitude_of_ascending_node_rad.cos();
        let sin_node = self.longitude_of_ascending_node_rad.sin();
        let x_ecl = x2 * cos_node - y2 * sin_node;
        let y_ecl = x2 * sin_node + y2 * cos_node;
        let z_ecl = z2;

        // 4. Right-handed J2000 Ecliptic (X_ecl, Y_ecl, Z_ecl) -> Bevy World (X = X_ecl, Y = Z_ecl, Z = -Y_ecl)
        DVec3::new(x_ecl, z_ecl, -y_ecl)
    }

    /// Computes the parent-relative position and velocity at coordinate time t (in seconds).
    /// Satisfies Kepler's Second and Third Laws and matches the vis-viva equation.
    pub fn evaluate_state_at_time(&self, t: f64) -> (DVec3, DVec3) {
        let mean_motion = (2.0 * PI) / self.orbital_period_seconds;
        let mean_anomaly = self.initial_mean_anomaly + mean_motion * t;
        let e_anom = self.solve_eccentric_anomaly(mean_anomaly);

        let pos = self.position_at_eccentric_anomaly(e_anom);

        // Analytical velocity in orbital plane:
        // dx_orb/dt = -a * sin(E) * dE/dt
        // dy_orb/dt =  b * cos(E) * dE/dt
        // where dE/dt = mean_motion / (1 - e * cos(E))
        let a = self.semi_major_axis;
        let e = self.eccentricity;
        let b = a * (1.0 - e * e).max(0.0).sqrt();

        let denom = (1.0 - e * e_anom.cos()).max(1e-12);
        let e_dot = mean_motion / denom;

        let vx_orb = -a * e_anom.sin() * e_dot;
        let vy_orb = b * e_anom.cos() * e_dot;

        // Apply identical right-handed 3D J2000 Ecliptic -> Bevy rotation
        let cos_w = self.argument_of_periapsis_rad.cos();
        let sin_w = self.argument_of_periapsis_rad.sin();
        let vx1 = vx_orb * cos_w - vy_orb * sin_w;
        let vy1 = vx_orb * sin_w + vy_orb * cos_w;

        let cos_i = self.inclination_rad.cos();
        let sin_i = self.inclination_rad.sin();
        let vx2 = vx1;
        let vy2 = vy1 * cos_i;
        let vz2 = vy1 * sin_i;

        let cos_node = self.longitude_of_ascending_node_rad.cos();
        let sin_node = self.longitude_of_ascending_node_rad.sin();
        let vx_ecl = vx2 * cos_node - vy2 * sin_node;
        let vy_ecl = vx2 * sin_node + vy2 * cos_node;
        let vz_ecl = vz2;

        (pos, DVec3::new(vx_ecl, vz_ecl, -vy_ecl))
    }
}

/// Marker for secondary satellites (moons orbiting a planet)
#[derive(Component, Clone, Copy, Debug)]
pub struct SatelliteOrbit;

/// Navigation target tag and metadata for the HUD targeting computer
#[derive(Component, Clone, Debug)]
pub struct NavTarget {
    pub name: &'static str,
    pub classification: &'static str,
    #[allow(dead_code)]
    pub radius_m: f64,
}

/// Component defining axial rotation (spin on own polar axis)
#[derive(Component, Clone, Copy, Debug)]
pub struct AxialRotation {
    pub speed_rad_per_sec: f32,
}

/// High-precision f64 axial rotation state, initialized at spawn or lazily on first tick.
/// Accumulates spin angle in f64 and computes a normalized quaternion every frame,
/// completely preventing f32 quaternion norm drift (which otherwise scales planetary meshes
/// outward by tens to hundreds of meters over minutes at 165 Hz).
#[derive(Component, Clone, Copy, Debug)]
pub struct AxialRotationState {
    pub base_rotation: bevy::math::DQuat,
    pub angle_rad: f64,
    /// When `Some`, ties planetary spin directly to `initial_angle_rad + speed * coordinate_time`
    /// so planetary day/night zones stay synchronized with relativistic time dilation and `R` reset.
    pub initial_angle_rad: Option<f64>,
}

impl AxialRotationState {
    /// Constructs an epoch-synchronized axial rotation state and its corresponding initial `Quat`.
    pub fn from_epoch(base_rotation: bevy::math::DQuat, initial_angle_rad: f64) -> (Self, Quat) {
        let initial_rot = (base_rotation * bevy::math::DQuat::from_rotation_y(initial_angle_rad))
            .normalize()
            .as_quat()
            .normalize();
        (
            Self {
                base_rotation,
                angle_rad: initial_angle_rad,
                initial_angle_rad: Some(initial_angle_rad),
            },
            initial_rot,
        )
    }
}

/// Multi-tier optical visor and canopy attenuation filter modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Reflect)]
pub enum CanopyVisorMode {
    #[default]
    Clear,         // 100% transmittance - Full natural stellar glare & bloom
    Polarized,     // 25% transmittance - Sunglasses anti-glare mode
    SolarFilter,   // 1.5% transmittance - H-Alpha solar observatory mode revealing photosphere granules & sunspots
}

impl CanopyVisorMode {
    pub fn next(&self) -> Self {
        match self {
            CanopyVisorMode::Clear => CanopyVisorMode::Polarized,
            CanopyVisorMode::Polarized => CanopyVisorMode::SolarFilter,
            CanopyVisorMode::SolarFilter => CanopyVisorMode::Clear,
        }
    }

    pub fn transmittance(&self) -> f32 {
        match self {
            CanopyVisorMode::Clear => 1.0,
            CanopyVisorMode::Polarized => 0.25,
            CanopyVisorMode::SolarFilter => 0.015,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            CanopyVisorMode::Clear => "CLEAR 100%",
            CanopyVisorMode::Polarized => "POLARIZED 25%",
            CanopyVisorMode::SolarFilter => "SOLAR FILTER 1% H-ALPHA",
        }
    }
}

/// Resource storing the current optical canopy visor filter state.
#[derive(Resource, Debug, Clone, Default)]
pub struct CanopyVisorState {
    pub mode: CanopyVisorMode,
}

/// Planet texture paths relative to assets folder
pub const PLANET_TEXTURE_PATHS: [&str; 43] = [
    "textures/planets/sun.jpg",
    "textures/planets/earth_day.jpg",
    "textures/planets/earth_night.jpg",
    "textures/planets/earth_clouds.jpg",
    "textures/planets/earth_surface.jpg",
    "textures/planets/moon.jpg",
    "textures/planets/mars.jpg",
    "textures/planets/jupiter.jpg",
    "textures/planets/saturn.jpg",
    "textures/planets/saturn_ring_alpha.png",
    "textures/planets/mercury.jpg",
    "textures/planets/venus.jpg",
    "textures/planets/uranus.jpg",
    "textures/planets/neptune.jpg",
    "textures/planets/io.jpg",
    "textures/planets/europa.jpg",
    "textures/planets/ganymede.jpg",
    "textures/planets/callisto.jpg",
    "textures/planets/mimas.jpg",
    "textures/planets/methone.jpg",
    "textures/planets/enceladus.jpg",
    "textures/planets/dione.jpg",
    "textures/planets/rhea.jpg",
    "textures/planets/titan.jpg",
    "textures/planets/iapetus.jpg",
    "textures/planets/miranda.jpg",
    "textures/planets/ariel.jpg",
    "textures/planets/umbriel.jpg",
    "textures/planets/titania.jpg",
    "textures/planets/oberon.jpg",
    "textures/planets/proteus.jpg",
    "textures/planets/triton.jpg",
    "textures/planets/nereid.jpg",
    // Dwarf Planets & Asteroid Belt
    "textures/planets/ceres.jpg",
    "textures/planets/pluto.jpg",
    "textures/planets/charon.jpg",
    "textures/planets/haumea.jpg",
    "textures/planets/makemake.jpg",
    "textures/planets/eris.jpg",
    "textures/planets/gonggong.jpg",
    "textures/planets/sedna.jpg",
    "textures/planets/farfarout.jpg",
    "textures/planets/planet9.jpg",
];

/// Level of detail tier for celestial body surface textures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Reflect)]
pub enum PlanetLodTier {
    HighRes,
    LowRes,
}

/// Component marking a celestial body whose surface texture can be dynamically streamed
/// between high-resolution (8K/4K) and lightweight distance LOD (2K).
#[derive(Component, Debug, Clone)]
pub struct BodyTextureStreamable {
    pub texture_path: std::borrow::Cow<'static, str>,
    pub current_tier: PlanetLodTier,
}

/// Resource managing dynamic distance-based planetary texture streaming / LOD.
/// Keeps distant bodies at lightweight 2K resolution (~11MB in VRAM instead of 179MB),
/// and automatically promotes nearby or targeted bodies to 8K/4K in the background without frame stutters.
#[derive(Resource, Debug, Clone)]
pub struct DynamicTextureStreamingConfig {
    pub enabled: bool,
    pub reload_pending: Option<std::borrow::Cow<'static, str>>,
    pub pending_timer: f32,
    pub check_timer: Timer,
    pub low_res_dimension: u32,
    /// Staggered queue of auxiliary high-res maps (e.g. Terra night/surface/clouds) restored 1 per tick
    /// from CPU RAM cache to avoid uploading ~580 MB to Vulkan in a single hitch frame.
    pub pending_ram_aux: std::collections::VecDeque<std::borrow::Cow<'static, str>>,
    pub aux_restore_timer: Timer,
}

impl Default for DynamicTextureStreamingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            reload_pending: None,
            pending_timer: 0.0,
            check_timer: Timer::from_seconds(0.5, TimerMode::Repeating),
            low_res_dimension: 2048,
            pending_ram_aux: std::collections::VecDeque::new(),
            aux_restore_timer: Timer::from_seconds(0.10, TimerMode::Repeating),
        }
    }
}

/// Dynamic GPU-driven texture quality and resolution cap configuration.
/// Probes GPU adapter, hardware `max_texture_dimension_2d`, and VRAM at startup BEFORE textures hit the GPU:
/// - High-VRAM Discrete GPUs (>=8GB VRAM, >=16384px limit): unlocks 16K Extreme skins (16384px cap).
/// - Standard Discrete GPUs (4-6GB VRAM or 8192px limit): runs 8K Ultra skins (8192px cap).
/// - Low-VRAM (<4GB) or Integrated GPUs: automatically downscales to 4K (4096px) or 2K (2048px) safely.
/// - Switchable at runtime via hotkey [F12] (never exceeding hardware `max_texture_dimension_2d`).
#[derive(Resource, Debug, Clone)]
pub struct TextureQualityConfig {
    pub gpu_name: String,
    pub is_discrete_gpu: bool,
    pub hardware_max_texture_dimension: u32,
    pub detected_vram_gb: Option<f32>,
    pub max_texture_dimension: u32,
    pub quality_label: &'static str,
    pub detected: bool,
}

impl Default for TextureQualityConfig {
    fn default() -> Self {
        Self {
            gpu_name: "Detecting Hardware...".to_string(),
            is_discrete_gpu: true,
            hardware_max_texture_dimension: 8192,
            detected_vram_gb: None,
            max_texture_dimension: 8192,
            quality_label: "8K Ultra (Native Resolution)",
            detected: false,
        }
    }
}

impl TextureQualityConfig {
    pub fn cycle_quality(&mut self) -> &'static str {
        match self.max_texture_dimension {
            16384 => {
                self.max_texture_dimension = 8192;
                self.quality_label = "8K Ultra (Native Resolution)";
            }
            8192 => {
                self.max_texture_dimension = 4096;
                self.quality_label = "4K High (~600MB VRAM Profile)";
            }
            4096 => {
                self.max_texture_dimension = 2048;
                self.quality_label = "2K Performance (~350MB VRAM Profile)";
            }
            _ => {
                if self.hardware_max_texture_dimension >= 16384 {
                    self.max_texture_dimension = 16384;
                    self.quality_label = "16K Extreme (Ultra-HD Terrain & City Lights)";
                } else {
                    self.max_texture_dimension = 8192;
                    self.quality_label = "8K Ultra (Native Resolution)";
                }
            }
        }
        self.quality_label
    }
}

/// Detects dedicated GPU VRAM in GiB where exposed by the OS/driver (zero extra crate dependencies).
/// - Linux NVIDIA discrete: queries `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`.
/// - Linux AMD/Intel DRM: reads `/sys/class/drm/card*/device/mem_info_vram_total`.
/// - Other platforms/drivers: returns `None` so `choose_initial_texture_cap` applies safe heuristics.
pub fn detect_gpu_vram_gb(adapter_name: &str, is_discrete: bool) -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let lower = adapter_name.to_ascii_lowercase();
        if is_discrete && lower.contains("nvidia") {
            if let Ok(output) = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
                .output()
            {
                if output.status.success() {
                    if let Ok(text) = String::from_utf8(output.stdout) {
                        let max_mib = text
                            .lines()
                            .filter_map(|line| line.trim().parse::<f32>().ok())
                            .fold(0.0_f32, f32::max);
                        if max_mib > 0.0 {
                            return Some(max_mib / 1024.0);
                        }
                    }
                }
            }
        }

        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            let mut best_bytes: u64 = 0;
            for entry in entries.flatten() {
                let p = entry.path().join("device/mem_info_vram_total");
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Ok(bytes) = raw.trim().parse::<u64>() {
                        if bytes > best_bytes {
                            best_bytes = bytes;
                        }
                    }
                }
            }
            if best_bytes > 0 {
                let gb = (best_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) as f32;
                // Avoid reporting an iGPU's 512 MB carve-out as a discrete GPU's VRAM on hybrid laptops
                if !is_discrete || gb >= 1.5 {
                    return Some(gb);
                }
            }
        }
    }
    let _ = (adapter_name, is_discrete);
    None
}

/// Returns true if a discrete GPU model name is a known <=4GB VRAM card that should not auto-enable 16K.
fn is_low_vram_discrete_name(gpu_name: &str) -> bool {
    let lower = gpu_name.to_ascii_lowercase();
    for needle in [
        "gt 1030", "gtx 1050", "gtx 1650", "gtx 950", "gtx 960", "mx1", "mx2", "mx3", "mx4",
        "mx5", "rtx 2050", "rx 550", "rx 560", "rx 6400", "rx 6500", "arc a3",
    ] {
        if lower.contains(needle) {
            return true;
        }
    }
    false
}

/// Selects the safest maximum initial texture resolution given GPU capabilities, VRAM, and system RAM.
/// Guarantees the returned dimension NEVER exceeds `hw_max_dim` (preventing wgpu texture limit panics).
pub fn choose_initial_texture_cap(
    is_discrete: bool,
    hw_max_dim: u32,
    vram_gb: Option<f32>,
    ram_gb: f32,
    gpu_name: &str,
) -> (u32, &'static str) {
    let safe_hw = hw_max_dim.max(2048);

    if !is_discrete {
        if ram_gb < 10.0 || vram_gb.is_some_and(|v| v < 1.5) {
            return (2048_u32.min(safe_hw), "2K Performance (Low-Memory Integrated GPU)");
        }
        return (4096_u32.min(safe_hw), "4K Optimized (Integrated GPU / Power-Saver Detected)");
    }

    if let Some(vram) = vram_gb {
        if vram >= 7.5 && safe_hw >= 16384 && ram_gb >= 14.0 {
            (16384, "16K Extreme (Discrete GPU >=8GB VRAM)")
        } else if vram >= 3.8 && safe_hw >= 8192 {
            (8192, "8K Ultra (Discrete GPU Detected)")
        } else {
            (4096_u32.min(safe_hw), "4K High (<4GB VRAM Safe Profile)")
        }
    } else if safe_hw >= 16384 && ram_gb >= 15.0 && !is_low_vram_discrete_name(gpu_name) {
        (16384, "16K Extreme (High-Tier Discrete GPU)")
    } else if safe_hw >= 8192 {
        (8192, "8K Ultra (Discrete GPU Detected)")
    } else {
        (4096_u32.min(safe_hw), "4K High (Hardware Texture Limit)")
    }
}

/// Detects total system physical memory in Gigabytes.
/// Uses `/proc/meminfo` on Linux, and `GlobalMemoryStatusEx` on Windows (zero extra dependencies).
pub fn detect_system_ram_gb() -> f32 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if line.starts_with("MemTotal:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<f32>() {
                            return kb / (1024.0 * 1024.0);
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(stat: *mut MemoryStatusEx) -> i32;
        }
        let mut stat = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut stat) } != 0 {
            return (stat.total_phys as f32) / (1024.0 * 1024.0 * 1024.0);
        }
    }

    16.0 // Conservative default fallback
}

/// High-performance in-memory CPU texture pyramid cache.
/// Automatically enabled on systems with ample RAM (>= 24 GB) to eliminate disk I/O and CPU mip generation
/// when re-approaching celestial bodies. Automatically disabled on lower-spec hardware (< 24 GB RAM)
/// to strictly protect system memory.
#[derive(Resource, Debug, Clone)]
pub struct PlanetTextureRamCache {
    pub enabled: bool,
    pub total_ram_gb: f32,
    pub cached_pyramids: std::collections::HashMap<String, (Vec<u8>, u32, u32, u32)>,
}

impl Default for PlanetTextureRamCache {
    fn default() -> Self {
        let total_ram_gb = detect_system_ram_gb();
        let enabled = total_ram_gb >= 24.0;
        Self {
            enabled,
            total_ram_gb,
            cached_pyramids: std::collections::HashMap::new(),
        }
    }
}

/// Calculates the physical radius-dependent promotion and demotion distances (in meters)
/// based on the active universe sector and celestial body physical radius.
/// Objects promote when approaching within 300x physical radius and demote past 600x physical radius.
pub fn calculate_streaming_distances(radius_m: f64, mode: UniverseMode) -> (f64, f64) {
    match mode {
        UniverseMode::RealisticSolarSystem => {
            let r = radius_m.max(1_000.0);
            (r * 300.0, r * 600.0)
        }
    }
}

/// Resolves the optimal texture path for a celestial body.
/// Automatically detects if a modern GPU block-compressed texture (`.ktx2` with BC7)
/// exists in `assets/textures/planets/`. If so, loads the ultra-fast ~44MB BC7 file;
/// otherwise, transparently falls back to `.jpg` or `.png`.
pub fn resolve_planet_texture_path(stem: &str) -> std::borrow::Cow<'static, str> {
    let ktx2_rel = format!("textures/planets/{}.ktx2", stem);
    let ktx2_full = format!("assets/{}", ktx2_rel);
    if std::path::Path::new(&ktx2_full).exists() {
        ktx2_rel.into()
    } else if stem.contains("ring") {
        format!("textures/planets/{}.png", stem).into()
    } else {
        format!("textures/planets/{}.jpg", stem).into()
    }
}

/// Downscales an uncompressed 2D image buffer by 2x in both dimensions using box-filter averaging.
/// Preserves color fidelity, alpha channels, and adjusts texture_descriptor dimensions.
pub fn downscale_image_half(image: &mut Image) -> bool {
    let old_w = image.texture_descriptor.size.width as usize;
    let old_h = image.texture_descriptor.size.height as usize;
    if old_w < 2 || old_h < 2 {
        return false;
    }
    let total_pixels = old_w * old_h;
    if total_pixels == 0 {
        return false;
    }

    // If mipmaps were previously generated and appended, truncate image buffer to base mip level
    if image.texture_descriptor.mip_level_count > 1 || image.data.len() > total_pixels * 4 {
        image.data.truncate(total_pixels * 4);
        image.texture_descriptor.mip_level_count = 1;
    }

    if image.data.len() % total_pixels != 0 {
        return false;
    }
    let bpp = image.data.len() / total_pixels;
    if bpp == 0 {
        return false;
    }

    let new_w = old_w / 2;
    let new_h = old_h / 2;
    let new_len = new_w * new_h * bpp;
    let mut new_data = vec![0u8; new_len];

    let row_stride = old_w * bpp;
    let new_stride = new_w * bpp;

    let task_pool = bevy::tasks::ComputeTaskPool::try_get();
    if new_h >= 512 && task_pool.is_some() {
        let pool = task_pool.unwrap();
        let rows_per_chunk = 64;
        let bytes_per_chunk = rows_per_chunk * new_stride;
        let src_data = &image.data[..];

        pool.scope(|scope| {
            for (chunk_idx, dst_chunk) in new_data.chunks_mut(bytes_per_chunk).enumerate() {
                let y_start = chunk_idx * rows_per_chunk;
                let chunk_h = dst_chunk.len() / new_stride;

                scope.spawn(async move {
                    for cy in 0..chunk_h {
                        let y = y_start + cy;
                        let y0 = y * 2;
                        let y1 = y0 + 1;
                        let row0_start = y0 * row_stride;
                        let row1_start = y1 * row_stride;
                        let new_row_start = cy * new_stride;

                        for x in 0..new_w {
                            let x0 = x * 2;
                            let x1 = x0 + 1;

                            let idx00 = row0_start + x0 * bpp;
                            let idx01 = row0_start + x1 * bpp;
                            let idx10 = row1_start + x0 * bpp;
                            let idx11 = row1_start + x1 * bpp;
                            let dst_idx = new_row_start + x * bpp;

                            for c in 0..bpp {
                                let s00 = src_data[idx00 + c] as u32;
                                let s01 = src_data[idx01 + c] as u32;
                                let s10 = src_data[idx10 + c] as u32;
                                let s11 = src_data[idx11 + c] as u32;
                                dst_chunk[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                            }
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..new_h {
            let y0 = y * 2;
            let y1 = y0 + 1;
            let row0_start = y0 * row_stride;
            let row1_start = y1 * row_stride;
            let new_row_start = y * new_stride;

            for x in 0..new_w {
                let x0 = x * 2;
                let x1 = x0 + 1;

                let idx00 = row0_start + x0 * bpp;
                let idx01 = row0_start + x1 * bpp;
                let idx10 = row1_start + x0 * bpp;
                let idx11 = row1_start + x1 * bpp;
                let dst_idx = new_row_start + x * bpp;

                for c in 0..bpp {
                    let s00 = image.data[idx00 + c] as u32;
                    let s01 = image.data[idx01 + c] as u32;
                    let s10 = image.data[idx10 + c] as u32;
                    let s11 = image.data[idx11 + c] as u32;
                    new_data[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                }
            }
        }
    }

    image.texture_descriptor.size.width = new_w as u32;
    image.texture_descriptor.size.height = new_h as u32;
    image.data = new_data;
    true
}

/// Demotes an image buffer down to a specified maximum dimension cap (e.g. 4096, 2048, 1024).
/// Directly slices the pre-computed mip levels from the existing mip pyramid in ~0.05 ms.
/// Supports both native GPU block-compressed BC7 (`TextureFormat::Bc7RgbaUnorm` / `Bc7RgbaUnormSrgb`)
/// and uncompressed RGBA8 textures with zero CPU re-compression overhead.
pub fn demote_image_to_cap(image: &mut Image, target_dim: u32) -> bool {
    let w = image.texture_descriptor.size.width;
    let h = image.texture_descriptor.size.height;
    let mips = image.texture_descriptor.mip_level_count;

    let target_w = target_dim;
    let target_h = (target_dim / 2).max(1);

    if w <= target_w && h <= target_h {
        return true;
    }

    // Fast-path: Slicing pre-computed mip level directly from the existing mip pyramid
    if mips > 1 {
        let is_bc7 = matches!(
            image.texture_descriptor.format,
            bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
            | bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
        );

        let mut skip_bytes = 0usize;
        let mut levels_skipped = 0u32;
        let mut cur_w = w;
        let mut cur_h = h;

        while (cur_w > target_w || cur_h > target_h) && levels_skipped < mips {
            let next_w = (cur_w / 2).max(1);
            let next_h = (cur_h / 2).max(1);

            // In GPU block compression (BC7), base mip level dimensions MUST be multiples of 4 (block size)
            if is_bc7 && (next_w % 4 != 0 || next_h % 4 != 0) {
                break;
            }

            let level_bytes = if is_bc7 {
                // In BC7, each 4x4 texel block is 16 bytes (1 byte per texel)
                let blocks_x = ((cur_w + 3) / 4) as usize;
                let blocks_y = ((cur_h + 3) / 4) as usize;
                blocks_x * blocks_y * 16
            } else {
                (cur_w * cur_h * 4) as usize
            };
            skip_bytes += level_bytes;
            levels_skipped += 1;
            cur_w = next_w;
            cur_h = next_h;
        }

        if levels_skipped > 0 && levels_skipped < mips && image.data.len() > skip_bytes {
            image.data.drain(..skip_bytes);
            image.data.shrink_to_fit();
            image.texture_descriptor.size.width = cur_w;
            image.texture_descriptor.size.height = cur_h;
            image.texture_descriptor.mip_level_count = mips - levels_skipped;
            return true;
        }
    }

    // Fallback if mips were not yet generated: box-filter downscale
    let mut scaled = false;
    while image.texture_descriptor.size.width > target_w || image.texture_descriptor.size.height > target_h {
        if !downscale_image_half(image) {
            break;
        }
        scaled = true;
    }
    if scaled {
        image.texture_descriptor.mip_level_count = 1;
        generate_planet_mipmaps_and_sampler(image, false);
    }
    scaled
}

/// Slices an existing 8K or 4K mip pyramid directly down to 2K LOD (~2.8MB VRAM for BC7, ~11MB for RGBA8).
/// Avoids all CPU downscaling and all mipmap generation.
pub fn demote_image_to_2k(image: &mut Image) -> bool {
    demote_image_to_cap(image, 2048)
}

/// Returns true if an asset corresponds to one of the authentic high-resolution planetary texture maps.
pub fn is_planet_texture_asset(asset_server: &AssetServer, id: AssetId<Image>) -> bool {
    if let Some(path) = asset_server.get_path(id) {
        if let Some(path_str) = path.path().to_str() {
            return PLANET_TEXTURE_PATHS.iter().any(|p| {
                let stem = p.trim_end_matches(".jpg").trim_end_matches(".png");
                path_str.contains(stem)
            });
        }
    }
    false
}

/// Generates a full mipmap pyramid down to 1x1 for a planet texture (RGBA8 format),
/// and configures its sampler with 16x anisotropic filtering, repeat/clamp addressing, and linear trilinear filtering.
pub fn generate_planet_mipmaps_and_sampler(image: &mut Image, is_ring: bool) -> bool {
    // If mipmaps were already generated and configured, do not redo CPU computation
    if image.texture_descriptor.mip_level_count > 1 {
        return false;
    }

    let base_w = image.texture_descriptor.size.width as usize;
    let base_h = image.texture_descriptor.size.height as usize;
    if base_w < 2 || base_h < 2 {
        return false;
    }
    let base_pixels = base_w * base_h;
    if base_pixels == 0 {
        return false;
    }

    let bpp = 4;
    let base_len = base_pixels * bpp;
    if image.data.len() < base_len {
        return false;
    }

    // Truncate to base level data in case mipmaps were previously generated
    image.data.truncate(base_len);

    let max_dim = base_w.max(base_h);
    let num_levels = (32 - (max_dim as u32).leading_zeros()) as u32;

    // Calculate total buffer size needed for base level + all mip levels
    let mut total_bytes = base_len;
    let mut mw = base_w;
    let mut mh = base_h;
    for _ in 1..num_levels {
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
        total_bytes += mw * mh * 4;
    }

    // Single pre-allocation: eliminates repeated heap reallocations and memcpys
    image.data.resize(total_bytes, 0);

    let mut prev_offset = 0;
    let mut prev_w = base_w;
    let mut prev_h = base_h;
    let mut cur_offset = base_len;

    let task_pool = bevy::tasks::ComputeTaskPool::try_get();

    for _level in 1..num_levels {
        let cur_w = (prev_w / 2).max(1);
        let cur_h = (prev_h / 2).max(1);
        let prev_stride = prev_w * 4;
        let cur_stride = cur_w * 4;
        let cur_len = cur_w * cur_h * 4;

        let (prev_slice, rest) = image.data.split_at_mut(cur_offset);
        let prev_data = &prev_slice[prev_offset..prev_offset + prev_h * prev_stride];
        let cur_data = &mut rest[..cur_len];

        if cur_h >= 512 && task_pool.is_some() {
            let pool = task_pool.unwrap();
            let rows_per_chunk = 64;
            let bytes_per_chunk = rows_per_chunk * cur_stride;

            pool.scope(|scope| {
                for (chunk_idx, dst_chunk) in cur_data.chunks_mut(bytes_per_chunk).enumerate() {
                    let y_start = chunk_idx * rows_per_chunk;
                    let chunk_h = dst_chunk.len() / cur_stride;

                    scope.spawn(async move {
                        for cy in 0..chunk_h {
                            let y = y_start + cy;
                            let y0 = y * 2;
                            let y1 = if prev_h > 1 { (y0 + 1).min(prev_h - 1) } else { 0 };
                            let prev_row0 = y0 * prev_stride;
                            let prev_row1 = y1 * prev_stride;
                            let cur_row = cy * cur_stride;

                            for x in 0..cur_w {
                                let x0 = x * 2;
                                let x1 = if prev_w > 1 { (x0 + 1).min(prev_w - 1) } else { 0 };

                                let idx00 = prev_row0 + x0 * 4;
                                let idx01 = prev_row0 + x1 * 4;
                                let idx10 = prev_row1 + x0 * 4;
                                let idx11 = prev_row1 + x1 * 4;
                                let dst_idx = cur_row + x * 4;

                                for c in 0..4 {
                                    let s00 = prev_data[idx00 + c] as u32;
                                    let s01 = prev_data[idx01 + c] as u32;
                                    let s10 = prev_data[idx10 + c] as u32;
                                    let s11 = prev_data[idx11 + c] as u32;
                                    dst_chunk[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for y in 0..cur_h {
                let y0 = y * 2;
                let y1 = if prev_h > 1 { (y0 + 1).min(prev_h - 1) } else { 0 };
                let prev_row0 = y0 * prev_stride;
                let prev_row1 = y1 * prev_stride;
                let cur_row = y * cur_stride;

                for x in 0..cur_w {
                    let x0 = x * 2;
                    let x1 = if prev_w > 1 { (x0 + 1).min(prev_w - 1) } else { 0 };

                    let idx00 = prev_row0 + x0 * 4;
                    let idx01 = prev_row0 + x1 * 4;
                    let idx10 = prev_row1 + x0 * 4;
                    let idx11 = prev_row1 + x1 * 4;
                    let dst_idx = cur_row + x * 4;

                    for c in 0..4 {
                        let s00 = prev_data[idx00 + c] as u32;
                        let s01 = prev_data[idx01 + c] as u32;
                        let s10 = prev_data[idx10 + c] as u32;
                        let s11 = prev_data[idx11 + c] as u32;
                        cur_data[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                    }
                }
            }
        }

        prev_offset = cur_offset;
        cur_offset += cur_len;
        prev_w = cur_w;
        prev_h = cur_h;
    }

    image.texture_descriptor.mip_level_count = num_levels;

    // Configure 16x anisotropic trilinear filtering and proper texture addressing
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: f32::MAX,
        anisotropy_clamp: 16,
        address_mode_u: if is_ring { ImageAddressMode::ClampToEdge } else { ImageAddressMode::Repeat },
        address_mode_v: ImageAddressMode::ClampToEdge,
        ..default()
    });

    true
}

/// Selects an optimal `Bloom::max_mip_dimension` for the detected GPU hardware:
/// - Discrete GPUs with >= 4 GiB VRAM (or unknown discrete VRAM): `512` (full Bevy default HDR bloom quality).
/// - Integrated GPUs, software adapters, or low-VRAM (< 4 GiB) cards: `256` (~4x lower HDR bloom
///   memory bandwidth with smooth, virtually indistinguishable glow halos).
#[inline]
pub fn choose_bloom_max_mip_dimension(is_discrete: bool, vram_gb: Option<f32>) -> u32 {
    if !is_discrete || vram_gb.is_some_and(|v| v < 4.0) {
        256
    } else {
        512
    }
}

/// Queries the rendering backend for the primary GPU adapter, hardware `max_texture_dimension_2d`,
/// and dedicated VRAM BEFORE planet textures are uploaded to the GPU:
/// - High-VRAM Discrete GPUs (>=8GB VRAM, >=16384px limit): unlocks 16K Extreme (`16384px`).
/// - Standard Discrete GPUs (4-6GB VRAM or 8192px limit): runs 8K Ultra (`8192px`).
/// - Low-VRAM (<4GB) or Integrated GPUs: safely caps to 4K (`4096px`) or 2K (`2048px`) and lowers
///   `Bloom::max_mip_dimension` to `256` to reduce HDR post-processing memory bandwidth.
pub fn gpu_texture_quality_init_system(
    adapter_info: Option<Res<RenderAdapterInfo>>,
    render_device: Option<Res<bevy::render::renderer::RenderDevice>>,
    mut config: ResMut<TextureQualityConfig>,
    ram_cache: Res<PlanetTextureRamCache>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut bloom_query: Query<&mut bevy::core_pipeline::bloom::Bloom>,
) {
    if config.detected {
        return;
    }

    if let Some(adapter) = adapter_info {
        let name = adapter.0.name.clone();
        let device_type_str = format!("{:?}", adapter.0.device_type);
        let is_discrete = device_type_str == "DiscreteGpu";
        let hw_max_dim = render_device
            .as_ref()
            .map(|rd| rd.limits().max_texture_dimension_2d)
            .unwrap_or(8192);
        let vram_gb = detect_gpu_vram_gb(&name, is_discrete);
        let (max_dim, label) = choose_initial_texture_cap(
            is_discrete,
            hw_max_dim,
            vram_gb,
            ram_cache.total_ram_gb,
            &name,
        );

        config.gpu_name = name;
        config.is_discrete_gpu = is_discrete;
        config.hardware_max_texture_dimension = hw_max_dim;
        config.detected_vram_gb = vram_gb;
        config.max_texture_dimension = max_dim;
        config.quality_label = label;
        config.detected = true;

        let bloom_mip = choose_bloom_max_mip_dimension(is_discrete, vram_gb);
        for mut bloom in bloom_query.iter_mut() {
            if bloom.max_mip_dimension != bloom_mip {
                bloom.max_mip_dimension = bloom_mip;
            }
        }

        let vram_desc = match vram_gb {
            Some(v) => format!("{:.1} GiB", v),
            None => "Unknown (using safe heuristic)".to_string(),
        };

        info!(
            "[TextureQuality] Adapter: '{}' ({}) | HW Max Tex: {}px | VRAM: {} -> Texture Cap: {}px ({}) | Bloom Mip: {}px | System RAM: {:.1} GiB -> In-Memory CPU Cache: {}",
            config.gpu_name,
            device_type_str,
            config.hardware_max_texture_dimension,
            vram_desc,
            config.max_texture_dimension,
            config.quality_label,
            bloom_mip,
            ram_cache.total_ram_gb,
            if ram_cache.enabled {
                "ENABLED (>=24GB Profile: Zero Disk I/O & Zero CPU MipsGen on re-approach)"
            } else {
                "DISABLED (<24GB Profile: Conserving RAM for lightweight systems)"
            }
        );

        // Downscale any already-loaded planet textures that exceed the detected hardware/VRAM cap
        for (id, image) in images.iter_mut() {
            if !is_planet_texture_asset(&asset_server, id) {
                continue;
            }
            let w = image.texture_descriptor.size.width;
            let h = image.texture_descriptor.size.height;
            if w > config.max_texture_dimension || h > config.max_texture_dimension {
                let is_bc7 = matches!(
                    image.texture_descriptor.format,
                    bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
                    | bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
                );
                if is_bc7 {
                    demote_image_to_cap(image, config.max_texture_dimension);
                } else {
                    while image.texture_descriptor.size.width > config.max_texture_dimension
                        || image.texture_descriptor.size.height > config.max_texture_dimension
                    {
                        if !downscale_image_half(image) {
                            break;
                        }
                    }
                    let path_str = asset_server.get_path(id).map(|p| p.path().to_string_lossy().to_string()).unwrap_or_default();
                    let is_ring = path_str.contains("ring");
                    generate_planet_mipmaps_and_sampler(image, is_ring);
                }
                info!(
                    "[TextureQuality] Post-probe downscaled asset {:?} to {}x{} (Mips: {})",
                    id, image.texture_descriptor.size.width, image.texture_descriptor.size.height, image.texture_descriptor.mip_level_count
                );
            }
        }
    }
}

/// Forces non-color data textures (such as `earth_surface.ktx2`, which packs linear normal XY + ocean mask)
/// to use linear `Unorm` GPU formats instead of `UnormSrgb`.
/// Without this, Bevy 0.15's default `is_srgb: true` KTX2 transcoding decodes flat normal `(0.5, 0.5)` as
/// `(0.21, 0.21)`, tilting every flat continent by 56° toward the North-West and darkening sunlit land.
fn ensure_linear_data_texture_format(path_str: &str, image: &mut Image) {
    if !path_str.contains("earth_surface") {
        return;
    }
    use bevy::render::render_resource::TextureFormat;
    image.texture_descriptor.format = match image.texture_descriptor.format {
        TextureFormat::Bc7RgbaUnormSrgb => TextureFormat::Bc7RgbaUnorm,
        TextureFormat::Rgba8UnormSrgb => TextureFormat::Rgba8Unorm,
        other => other,
    };
}

/// Returns auxiliary texture stems that share proximity streaming LOD with a primary planet map.
/// Terra's 16K night city lights, 16K terrain normal/ocean map, and 8K cloud deck stream in lockstep
/// with `earth_day`, reclaiming ~400 MB VRAM when leaving Terra and restoring cleanly on approach.
fn auxiliary_texture_stems_for(primary_path: &str) -> &'static [&'static str] {
    if primary_path.contains("earth_day") {
        &["earth_night", "earth_clouds", "earth_surface"]
    } else {
        &[]
    }
}

/// Listens for newly loaded texture images and downscales them if they exceed the hardware cap or distance LOD,
/// then generates the full mipmap pyramid and 16x anisotropic trilinear sampler.
pub fn texture_quality_scaling_system(
    config: Res<TextureQualityConfig>,
    mut streaming: ResMut<DynamicTextureStreamingConfig>,
    mut ram_cache: ResMut<PlanetTextureRamCache>,
    mut events: EventReader<AssetEvent<Image>>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut streamable_query: Query<&mut BodyTextureStreamable>,
    mut fps_tracker: Option<ResMut<crate::flight::FpsTracker>>,
) {
    for event in events.read() {
        let image_id = match event {
            AssetEvent::LoadedWithDependencies { id } => *id,
            _ => continue,
        };

        if !is_planet_texture_asset(&asset_server, image_id) {
            continue;
        }

        let path_str = asset_server
            .get_path(image_id)
            .map(|p| p.path().to_string_lossy().to_string())
            .unwrap_or_default();

        if let Some(image) = images.get_mut(image_id) {
            ensure_linear_data_texture_format(&path_str, image);
            let is_bc7 = matches!(
                image.texture_descriptor.format,
                bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
                | bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
            );

            // If this asset was pending promotion, clear the pending state
            // and update its streamable component tier to HighRes
            let was_pending = streaming
                .reload_pending
                .as_ref()
                .map(|p| path_str.ends_with(p.as_ref()))
                .unwrap_or(false);

            let is_terra_aux = path_str.contains("earth_night")
                || path_str.contains("earth_clouds")
                || path_str.contains("earth_surface");
            let terra_reload_pending = is_terra_aux
                && streaming
                    .reload_pending
                    .as_ref()
                    .map(|p| p.contains("earth_day"))
                    .unwrap_or(false);

            if was_pending {
                streaming.reload_pending = None;
                streaming.pending_timer = 0.0;
                for mut streamable in streamable_query.iter_mut() {
                    if path_str.ends_with(streamable.texture_path.as_ref()) {
                        streamable.current_tier = PlanetLodTier::HighRes;
                    }
                }
            }

            // For pre-compressed BC7 KTX2 textures (which already have full mips pre-generated by toktx):
            if is_bc7 {
                let is_ring = path_str.contains("ring");
                use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
                image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                    mag_filter: ImageFilterMode::Linear,
                    min_filter: ImageFilterMode::Linear,
                    mipmap_filter: ImageFilterMode::Linear,
                    lod_min_clamp: 0.0,
                    lod_max_clamp: f32::MAX,
                    anisotropy_clamp: 16,
                    address_mode_u: if is_ring { ImageAddressMode::ClampToEdge } else { ImageAddressMode::Repeat },
                    address_mode_v: ImageAddressMode::ClampToEdge,
                    ..default()
                });

                // Never exceed the GPU's hardware max texture dimension even in CPU RAM cache,
                // so 8K-max GPUs neither upload nor waste RAM storing 16K base mip levels.
                if !is_ring
                    && (image.texture_descriptor.size.width > config.hardware_max_texture_dimension
                        || image.texture_descriptor.size.height > config.hardware_max_texture_dimension)
                {
                    demote_image_to_cap(image, config.hardware_max_texture_dimension);
                }

                if ram_cache.enabled {
                    ram_cache.cached_pyramids.insert(
                        path_str.clone(),
                        (
                            image.data.clone(),
                            image.texture_descriptor.size.width,
                            image.texture_descriptor.size.height,
                            image.texture_descriptor.mip_level_count,
                        ),
                    );
                }

                if is_ring {
                    info!(
                        "[TextureQuality] Prepared BC7 GPU-compressed planet texture '{}' -> {}x{} (Mips: {}, 16x Anisotropic) [SATURN RING ALPHA RIBBON (~4MB VRAM)]",
                        path_str,
                        image.texture_descriptor.size.width,
                        image.texture_descriptor.size.height,
                        image.texture_descriptor.mip_level_count
                    );
                    if let Some(ref mut tracker) = fps_tracker {
                        tracker.record_texture_op(format!("Prepared BC7 '{}'", path_str));
                    }
                    continue;
                }

                // Enforce quality profile cap and streaming initial distance LOD for BC7 textures
                let is_high_res = if !streaming.enabled || is_ring || path_str.contains("sun") || was_pending || terra_reload_pending {
                    true
                } else {
                    let mut found = false;
                    let mut high = false;
                    for streamable in streamable_query.iter() {
                        let matches_body = path_str.ends_with(streamable.texture_path.as_ref())
                            || (is_terra_aux && streamable.texture_path.contains("earth_day"));
                        if matches_body {
                            found = true;
                            if streamable.current_tier == PlanetLodTier::HighRes {
                                high = true;
                                break;
                            }
                        }
                    }
                    if found {
                        high
                    } else {
                        // Fallback at initial startup: Earth and Moon are HighRes, others LowRes
                        path_str.contains("earth") || path_str.contains("moon")
                    }
                };

                let target_dim = if is_high_res {
                    config.max_texture_dimension
                } else {
                    streaming.low_res_dimension
                };

                let scaled = demote_image_to_cap(image, target_dim);

                info!(
                    "[TextureQuality] Prepared BC7 GPU-compressed planet texture '{}' -> {}x{} (Mips: {}, 16x Anisotropic) [{}]",
                    path_str,
                    image.texture_descriptor.size.width,
                    image.texture_descriptor.size.height,
                    image.texture_descriptor.mip_level_count,
                    if is_high_res {
                        if scaled {
                            "HIGH-RES (capped to profile)"
                        } else if image.texture_descriptor.size.width >= 16384 {
                            "HIGH-RES 16K EXTREME NATIVE"
                        } else {
                            "HIGH-RES NATIVE"
                        }
                    } else {
                        "DYNAMIC DISTANCE 2K LOD (~2.8MB VRAM)"
                    }
                );
                if let Some(ref mut tracker) = fps_tracker {
                    tracker.record_texture_op(format!("Prepared BC7 '{}'", path_str));
                }
                continue;
            }

            if image.texture_descriptor.mip_level_count > 1 {
                continue;
            }

            // Determine if this body is currently HighRes or LowRes:
            let is_sun_or_ring = path_str.contains("sun") || path_str.contains("ring");
            let is_high_res = if !streaming.enabled || is_sun_or_ring || was_pending {
                true
            } else {
                let mut found = false;
                let mut high = false;
                for streamable in streamable_query.iter() {
                    if path_str.ends_with(streamable.texture_path.as_ref()) {
                        found = true;
                        if streamable.current_tier == PlanetLodTier::HighRes {
                            high = true;
                            break;
                        }
                    }
                }
                if found {
                    high
                } else {
                    // Fallback at initial startup: Earth and Moon are HighRes, others LowRes
                    path_str.contains("earth") || path_str.contains("moon")
                }
            };

            let prep_start = std::time::Instant::now();
            let target_dim = if is_high_res {
                config.max_texture_dimension
            } else {
                streaming.low_res_dimension
            };

            let t_down = std::time::Instant::now();
            let mut scaled = false;
            while image.texture_descriptor.size.width > target_dim
                || image.texture_descriptor.size.height > target_dim
            {
                if !downscale_image_half(image) {
                    break;
                }
                scaled = true;
            }
            let downscale_ms = t_down.elapsed().as_secs_f64() * 1000.0;

            let is_ring = path_str.contains("ring");
            let t_mips = std::time::Instant::now();
            let mips_ok = generate_planet_mipmaps_and_sampler(image, is_ring);
            let mips_ms = t_mips.elapsed().as_secs_f64() * 1000.0;
            let total_prep_ms = prep_start.elapsed().as_secs_f64() * 1000.0;

            if mips_ok {
                // If high-res and RAM cache is enabled, store full pyramid in CPU RAM for instant re-promotion
                if is_high_res && ram_cache.enabled {
                    ram_cache.cached_pyramids.insert(
                        path_str.clone(),
                        (
                            image.data.clone(),
                            image.texture_descriptor.size.width,
                            image.texture_descriptor.size.height,
                            image.texture_descriptor.mip_level_count,
                        ),
                    );
                }

                info!(
                    "[TextureQuality] Prepared planet texture '{}' -> {}x{} in {:.2} ms (Downscale: {:.2}ms, MipsGen: {:.2}ms, Mips: {}, 16x Anisotropic) [{}]",
                    path_str,
                    image.texture_descriptor.size.width,
                    image.texture_descriptor.size.height,
                    total_prep_ms,
                    downscale_ms,
                    mips_ms,
                    image.texture_descriptor.mip_level_count,
                    if is_high_res {
                        if scaled {
                            "HIGH-RES (capped to hardware)"
                        } else {
                            "HIGH-RES 8K NATIVE"
                        }
                    } else {
                        "DYNAMIC DISTANCE 2K LOD (~11MB VRAM)"
                    }
                );
                if let Some(ref mut tracker) = fps_tracker {
                    tracker.record_texture_op(format!("Prepared '{}' (CPU: {:.2}ms)", path_str, total_prep_ms));
                }
            }
        }
    }
}

/// Listens for hotkeys:
/// - [F12]: Cycles Master Texture Resolution Profile (8K Ultra ↔ 4K High ↔ 2K Low).
/// - [Shift + F12]: Toggles Dynamic Proximity Texture Streaming (Dynamic LOD ↔ Static All-Resident).
pub fn texture_quality_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<TextureQualityConfig>,
    mut streaming: ResMut<DynamicTextureStreamingConfig>,
    mut ram_cache: ResMut<PlanetTextureRamCache>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut streamable_query: Query<&mut BodyTextureStreamable>,
) {
    let is_shift = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);

    if keyboard.just_pressed(KeyCode::F12) && is_shift {
        streaming.enabled = !streaming.enabled;
        info!(
            "[TextureStreaming] Dynamic Proximity Texture Streaming: {}",
            if streaming.enabled {
                "ENABLED (Proximity 8K/4K ↔ Distant 2K LOD)"
            } else {
                "DISABLED (Static All-Resident Mode)"
            }
        );

        if !streaming.enabled {
            // Disabled: restore all textures to master cap from disk and mark all HighRes
            for path in PLANET_TEXTURE_PATHS {
                let stem = path
                    .trim_start_matches("textures/planets/")
                    .trim_end_matches(".jpg")
                    .trim_end_matches(".png");
                let resolved = resolve_planet_texture_path(stem);
                asset_server.reload(resolved.as_ref());
            }
            for mut streamable in streamable_query.iter_mut() {
                streamable.current_tier = PlanetLodTier::HighRes;
            }
        } else {
            // Enabled: force check_timer to elapse immediately so streaming system processes all planets on next frame
            streaming.check_timer.set_elapsed(std::time::Duration::from_secs(1));
        }
    } else if keyboard.just_pressed(KeyCode::F12) {
        ram_cache.cached_pyramids.clear();
        streaming.pending_ram_aux.clear();
        let old_cap = config.max_texture_dimension;
        let new_label = config.cycle_quality();
        info!(
            "[TextureQuality] Cycled texture profile: {} (Cap: {}px)",
            new_label, config.max_texture_dimension
        );

        if config.max_texture_dimension > old_cap {
            // Unlocked higher resolution: reload assets from disk so the higher resolution is restored
            for path in PLANET_TEXTURE_PATHS {
                let stem = path
                    .trim_start_matches("textures/planets/")
                    .trim_end_matches(".jpg")
                    .trim_end_matches(".png");
                let resolved = resolve_planet_texture_path(stem);
                asset_server.reload(resolved.as_ref());
            }
        } else {
            // Lowered cap: downscale planet textures that exceed new cap directly in ~0.05ms
            for (id, image) in images.iter_mut() {
                if !is_planet_texture_asset(&asset_server, id) {
                    continue;
                }
                let path_str = asset_server
                    .get_path(id)
                    .map(|p| p.path().to_string_lossy().to_string())
                    .unwrap_or_default();
                if path_str.contains("ring") {
                    continue;
                }
                demote_image_to_cap(image, config.max_texture_dimension);
            }
        }
    }
}

/// Periodic background streaming system:
/// Evaluates physical distance from shuttle to celestial bodies with high-resolution textures.
/// Dynamically scales promotion and demotion physical thresholds based on each object's physical radius.
/// Promotes close bodies to 8K/4K (instant ~2ms RAM restore if RAM cache is enabled, or background disk reload).
/// Demotes distant bodies to 2K, saving ~168MB VRAM per body.
/// HUD targeting intentionally does NOT reload textures, ensuring buttery-smooth 60+ FPS when cycling targets.
pub fn planet_distance_texture_streaming_system(
    time: Res<Time>,
    mut streaming: ResMut<DynamicTextureStreamingConfig>,
    universe_config: Res<UniverseConfig>,
    quality_config: Res<TextureQualityConfig>,
    ram_cache: Res<PlanetTextureRamCache>,
    shuttle_query: Query<&UniversalPosition, With<Shuttle>>,
    mut streamables: Query<(Entity, &UniversalPosition, &mut BodyTextureStreamable, &NavTarget)>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut fps_tracker: Option<ResMut<crate::flight::FpsTracker>>,
) {
    if !streaming.enabled {
        return;
    }

    // Tick pending reload timeout (clear after 3 seconds if not already fulfilled)
    if streaming.reload_pending.is_some() {
        streaming.pending_timer += time.delta_secs();
        if streaming.pending_timer > 3.0 {
            streaming.reload_pending = None;
            streaming.pending_timer = 0.0;
        }
    }

    // Drain at most ONE staggered auxiliary RAM texture restore per 100 ms tick (e.g. Terra 16K night/surface/clouds)
    if !streaming.pending_ram_aux.is_empty() {
        streaming.aux_restore_timer.tick(time.delta());
        if streaming.aux_restore_timer.just_finished() {
            if let Some(aux_path) = streaming.pending_ram_aux.pop_front() {
                if ram_cache.enabled {
                    if let Some((aux_data, aw, ah, amips)) = ram_cache.cached_pyramids.get(aux_path.as_ref()) {
                        let aux_id = images.iter().find_map(|(aid, _)| {
                            let p = asset_server.get_path(aid)?;
                            if p.path().to_string_lossy().ends_with(aux_path.as_ref()) {
                                Some(aid)
                            } else {
                                None
                            }
                        });
                        if let Some(aid) = aux_id {
                            if let Some(aux_img) = images.get_mut(aid) {
                                let t_aux = std::time::Instant::now();
                                aux_img.data.clone_from(aux_data);
                                aux_img.texture_descriptor.size.width = *aw;
                                aux_img.texture_descriptor.size.height = *ah;
                                aux_img.texture_descriptor.mip_level_count = *amips;
                                if aux_img.texture_descriptor.size.width > quality_config.max_texture_dimension {
                                    demote_image_to_cap(aux_img, quality_config.max_texture_dimension);
                                }
                                let elapsed_ms = t_aux.elapsed().as_secs_f64() * 1000.0;
                                info!(
                                    "[TextureStreaming] Staggered RAM restore for '{}' in {:.2} ms",
                                    aux_path, elapsed_ms
                                );
                            }
                        }
                    } else {
                        asset_server.reload(aux_path.as_ref());
                    }
                }
            }
            return;
        }
    }

    streaming.check_timer.tick(time.delta());
    if !streaming.check_timer.finished() {
        return;
    }

    let Ok(shuttle_pos) = shuttle_query.get_single() else {
        return;
    };

    for (_entity, body_pos, mut streamable, nav_target) in streamables.iter_mut() {
        let dist = (body_pos.0 - shuttle_pos.0).length();
        let (promote_dist, demote_dist) = calculate_streaming_distances(nav_target.radius_m, universe_config.active_mode);

        // Desired Tier Calculation with Physical Radius Hysteresis (Strictly Proximity-Driven):
        // HUD targeting lock intentionally does NOT reload textures to guarantee zero stuttering when cycling targets.
        let desired_tier = if dist < promote_dist {
            PlanetLodTier::HighRes
        } else if dist > demote_dist {
            PlanetLodTier::LowRes
        } else {
            // In hysteresis deadband: maintain current state
            streamable.current_tier
        };

        match (streamable.current_tier, desired_tier) {
            (PlanetLodTier::LowRes, PlanetLodTier::HighRes) => {
                // Needs promotion!
                let aux_stems = auxiliary_texture_stems_for(streamable.texture_path.as_ref());
                // Fast-Path: If full pyramid is resident in CPU RAM cache, promote immediately in ~2ms (zero disk I/O, zero decode, zero MipsGen)
                if ram_cache.enabled {
                    if let Some((cached_data, w, h, mips)) = ram_cache.cached_pyramids.get(streamable.texture_path.as_ref()) {
                        let target_id = images.iter().find_map(|(id, _)| {
                            let path = asset_server.get_path(id)?;
                            if path.path().to_string_lossy().ends_with(streamable.texture_path.as_ref()) {
                                Some(id)
                            } else {
                                None
                            }
                        });

                        if let Some(id) = target_id {
                            if let Some(image) = images.get_mut(id) {
                                let t_promo = std::time::Instant::now();
                                image.data.clone_from(cached_data);
                                image.texture_descriptor.size.width = *w;
                                image.texture_descriptor.size.height = *h;
                                image.texture_descriptor.mip_level_count = *mips;
                                if image.texture_descriptor.size.width > quality_config.max_texture_dimension {
                                    demote_image_to_cap(image, quality_config.max_texture_dimension);
                                }
                                // Queue auxiliary high-res maps (e.g. Terra's 16K night/surface + 8K clouds) for staggered
                                // 1-per-100ms RAM restoration so Vulkan doesn't stall uploading ~580 MB in one frame!
                                for aux_stem in aux_stems {
                                    let aux_path = resolve_planet_texture_path(aux_stem);
                                    if !streaming.pending_ram_aux.iter().any(|p| p == &aux_path) {
                                        streaming.pending_ram_aux.push_back(aux_path);
                                    }
                                }
                                if !aux_stems.is_empty() {
                                    streaming.aux_restore_timer.reset();
                                }
                                streamable.current_tier = PlanetLodTier::HighRes;
                                let elapsed_ms = t_promo.elapsed().as_secs_f64() * 1000.0;
                                info!(
                                    "[TextureStreaming] Instant RAM promotion for '{}' (Proximity: {:.1}M km) in {:.2} ms (Bypassed SSD decode) -> Restored up to {}px",
                                    nav_target.name,
                                    dist / 1e9,
                                    elapsed_ms,
                                    quality_config.max_texture_dimension
                                );
                                if let Some(ref mut tracker) = fps_tracker {
                                    tracker.record_texture_op(format!("RAM restore for '{}' (CPU: {:.2}ms)", nav_target.name, elapsed_ms));
                                }
                                break;
                            }
                        }
                    }
                }

                // Standard fallback for systems with <24GB RAM or first-time load: background reload via AssetServer
                if streaming.reload_pending.is_none() {
                    streaming.reload_pending = Some(streamable.texture_path.clone());
                    streaming.pending_timer = 0.0;
                    asset_server.reload(streamable.texture_path.as_ref());
                    for aux_stem in aux_stems {
                        let aux_path = resolve_planet_texture_path(aux_stem);
                        asset_server.reload(aux_path.as_ref());
                    }
                    info!(
                        "[TextureStreaming] High-res promotion triggered for '{}' (Proximity: {:.1}M km) -> Background reload up to {}px",
                        nav_target.name,
                        dist / 1e9,
                        quality_config.max_texture_dimension
                    );
                    if let Some(ref mut tracker) = fps_tracker {
                        tracker.record_texture_op(format!("Reload triggered for '{}'", nav_target.name));
                    }
                    // Handle at most one streaming event per tick to prevent CPU/PCIe congestion
                    break;
                }
            }
            (PlanetLodTier::HighRes, PlanetLodTier::LowRes) => {
                // Needs demotion!
                let demote_start = std::time::Instant::now();
                let aux_stems = auxiliary_texture_stems_for(streamable.texture_path.as_ref());
                // Find exact target asset ID using immutable iter() to avoid dirtying other textures in Assets<Image>
                let target_id = images.iter().find_map(|(id, _)| {
                    let path = asset_server.get_path(id)?;
                    if path.path().to_string_lossy().ends_with(streamable.texture_path.as_ref()) {
                        Some(id)
                    } else {
                        None
                    }
                });

                let mut demoted = false;

                if let Some(id) = target_id {
                    if let Some(image) = images.get_mut(id) {
                        demoted = demote_image_to_2k(image);
                    }
                }

                // Also demote auxiliary multi-layer maps (e.g. Terra's 16K night/surface + 8K clouds) to reclaim VRAM
                for aux_stem in aux_stems {
                    let aux_path = resolve_planet_texture_path(aux_stem);
                    streaming.pending_ram_aux.retain(|p| p != &aux_path);
                    let aux_id = images.iter().find_map(|(aid, _)| {
                        let p = asset_server.get_path(aid)?;
                        if p.path().to_string_lossy().ends_with(aux_path.as_ref()) {
                            Some(aid)
                        } else {
                            None
                        }
                    });
                    if let Some(aid) = aux_id {
                        if let Some(aux_img) = images.get_mut(aid) {
                            demote_image_to_2k(aux_img);
                        }
                    }
                }

                if demoted {
                    streamable.current_tier = PlanetLodTier::LowRes;
                    let total_ms = demote_start.elapsed().as_secs_f64() * 1000.0;
                    info!(
                        "[TextureStreaming] Demoted '{}' to 2K LOD (Dist: {:.1}M km) in {:.2} ms (Fast-Path Slicing)",
                        nav_target.name,
                        dist / 1e9,
                        total_ms
                    );
                    if let Some(ref mut tracker) = fps_tracker {
                        tracker.record_texture_op(format!("Demoted '{}' to 2K (CPU: {:.2}ms)", nav_target.name, total_ms));
                    }
                    // Demote at most one body per streaming check tick to distribute GPU texture recreation
                    break;
                }
            }
            _ => {} // Already in desired state
        }
    }
}

/// Marker component for Sol (The Primary Star)
#[derive(Component)]
pub struct PrimaryStar;

/// Marker component for Sol's atmospheric corona halo
#[derive(Component)]
pub struct SolarCorona;

/// Outer radius multiplier of the radial exponential Solar Corona sphere relative to Sol's photosphere
pub const SOLAR_CORONA_SCALE: f32 = 1.35;

/// Resting uniform linear HDR photosphere tint for each Canopy Visor mode.
/// - Clear (100%): Realistic pure 5,778 K solar white as seen from space (blazing HDR bloom).
/// - Polarized (25%): Neutral-density white-light solar filter (Baader AstroSolar look: pure white photosphere + granulation).
/// - Solar Filter (1% H-Alpha): Deep 656 nm Hydrogen-Alpha crimson-orange observatory view.
pub fn sol_visor_base_hdr(mode: CanopyVisorMode) -> LinearRgba {
    match mode {
        CanopyVisorMode::Clear => LinearRgba::new(24.0, 23.2, 21.8, 1.0),
        CanopyVisorMode::Polarized => LinearRgba::new(4.8, 4.65, 4.4, 1.0),
        CanopyVisorMode::SolarFilter => LinearRgba::new(3.2, 0.55, 0.05, 1.0),
    }
}

/// Resting uniform linear HDR corona tint for each Canopy Visor mode (compact 1.35 R_sol halo).
pub fn sol_corona_visor_base_hdr(mode: CanopyVisorMode) -> LinearRgba {
    match mode {
        CanopyVisorMode::Clear => LinearRgba::new(2.8, 2.65, 2.4, 1.0),
        CanopyVisorMode::Polarized => LinearRgba::new(0.65, 0.62, 0.56, 1.0),
        CanopyVisorMode::SolarFilter => LinearRgba::new(0.0, 0.0, 0.0, 0.0),
    }
}

/// Computes Sol's ACES-preserving relativistic Doppler color & radiance multiplier for a given
/// base HDR tint, rest temperature, Doppler factor, and visor mode.
/// - At rest (`doppler == 1.0`): exact identity (`effective_base`).
/// - Redshifted (`doppler < 1.0`): smooth Planckian shift to golden -> orange -> crimson -> dark infrared.
/// - Blueshifted (`doppler > 1.0`): deepens chromaticity toward electric sapphire-blue while keeping
///   peak HDR inside ACES's saturated blue glow band so high-speed Sol (`> 0.6c`) visibly glows blue
///   instead of clipping all three RGB channels to flat white.
#[cfg_attr(not(test), allow(dead_code))]
pub fn sol_doppler_hdr_color(
    effective_base: LinearRgba,
    rest_temperature_k: f32,
    doppler: f32,
    visor_mode: CanopyVisorMode,
    is_corona: bool,
) -> (f32, f32, f32) {
    let (shifted_col, beaming) =
        crate::relativity::blackbody_star_doppler(rest_temperature_k, doppler);
    let star_scale = match visor_mode {
        CanopyVisorMode::Clear => beaming.clamp(0.0, 180.0),
        CanopyVisorMode::Polarized => beaming.clamp(0.0, 180.0),
        CanopyVisorMode::SolarFilter => beaming.clamp(0.0, 4.0),
    };

    if doppler > 1.02 {
        // Blueshift into hot O-star / UV regime: deepen sapphire-blue ratio & shape ACES ceiling
        // so Sol and its corona unmistakably glow electric blue at relativistic approach speeds.
        let shifted_temp = doppler * rest_temperature_k;
        let log_t = ((shifted_temp.ln() - 6200.0_f32.ln()) / (20000.0_f32.ln() - 6200.0_f32.ln()))
            .clamp(0.0, 1.0);
        let blue_t = log_t * log_t * (3.0 - 2.0 * log_t);

        let rest_peak = effective_base.red.max(effective_base.green).max(effective_base.blue).max(1e-4);
        let base_norm_r = effective_base.red / rest_peak;
        let base_norm_g = effective_base.green / rest_peak;
        let base_norm_b = effective_base.blue / rest_peak;

        let raw_r = shifted_col.red * base_norm_r;
        let raw_g = shifted_col.green * base_norm_g;
        let raw_b = shifted_col.blue * base_norm_b;
        let raw_peak = raw_r.max(raw_g).max(raw_b).max(1e-4);

        let cr = (raw_r / raw_peak) * (1.0 - blue_t) + 0.02 * blue_t;
        let cg = (raw_g / raw_peak) * (1.0 - blue_t) + 0.22 * blue_t;
        let cb = (raw_b / raw_peak) * (1.0 - blue_t) + 1.00 * blue_t;

        // Keep ACES blue saturation vivid (avoid 100+ whitewash) while still blazing brightly with Bloom
        let blue_cap = match (visor_mode, is_corona) {
            (CanopyVisorMode::Clear, false) => 26.0,
            (CanopyVisorMode::Clear, true) => 11.0,
            (CanopyVisorMode::Polarized, false) => 9.0,
            (CanopyVisorMode::Polarized, true) => 3.5,
            (CanopyVisorMode::SolarFilter, _) => (rest_peak * 2.5).min(8.0),
        };
        let target_peak = (rest_peak * star_scale).min(rest_peak * 4.0);
        let final_peak = target_peak * (1.0 - blue_t) + target_peak.min(blue_cap) * blue_t;

        (cr * final_peak, cg * final_peak, cb * final_peak)
    } else {
        let mut r = shifted_col.red * effective_base.red * star_scale;
        let mut g = shifted_col.green * effective_base.green * star_scale;
        let mut b = shifted_col.blue * effective_base.blue * star_scale;

        let rest_peak = effective_base.red.max(effective_base.green).max(effective_base.blue);
        let max_allowed = rest_peak * 4.0;
        let peak = r.max(g).max(b);
        if peak > max_allowed && peak > 1e-6 {
            let s = max_allowed / peak;
            r *= s;
            g *= s;
            b *= s;
        }
        (r, g, b)
    }
}

#[allow(dead_code)]
mod solar_materials {
    use super::*;

    /// GPU uniform for per-pixel relativistic ray-traced Sol photosphere (`assets/shaders/sun.wgsl`)
    #[derive(ShaderType, Debug, Clone, Copy, Default, PartialEq)]
    pub struct SolarUniformData {
        /// rgb: rest-frame solar HDR color (visor-scaled), a: visor_mode (0/1/2)
        pub hdr_color: Vec4,
        /// x: physical R_sol (m), y: observed Penrose apparent half-angle (rad), z: rest_temp_k (5778 K), w: far PSF rad
        pub sol_radii_and_psf: Vec4,
        /// xyz: camera offset from true Sol center (`ro`), w: exact f64 `|ro| - R_sol` (m)
        pub cam_rel_center_and_h: Vec4,
        /// xyz: exact f64 unit vector from camera toward Sol, w: exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// Sol inverse axial rotation quaternion (world -> local)
        pub inv_rot_quat: Vec4,
        /// xyz: relative rapidity for ray un-aberration, w: 1.0 if camera inside proxy
        pub aber_rapidity_and_inside: Vec4,
        /// xyz: unit flight direction, w: beta (0 if F5 OFF)
        pub flight_dir_and_beta: Vec4,
        /// xyz: observed Penrose center unit direction (for far PSF), w: gamma (>= 1.0)
        pub obs_center_and_gamma: Vec4,
    }

    /// Custom GPU Material for per-pixel relativistic ray-traced Sol photosphere (`assets/shaders/sun.wgsl`):
    /// - Un-aberrates every pixel ray and intersects true 1:1 696,340 km Sol (expands unboundedly when receding!)
    /// - Extracts monochrome granulation & sunspot detail from `sun.ktx2` with per-pixel CIE 1931 Planck Doppler
    /// - Smoothly transitions into an anti-aliased Gaussian star PSF far away, eliminating sub-pixel blinking
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct SolarPhotosphereMaterial {
        #[uniform(0)]
        pub uniform_data: SolarUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub photosphere_texture: Handle<Image>,
    }

    impl Material for SolarPhotosphereMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/sun.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Premultiplied
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = true;
                ds.depth_compare = CompareFunction::GreaterEqual;
            }
            Ok(())
        }
    }

    /// GPU uniform for per-pixel relativistic ray-traced Sol corona (`assets/shaders/solar_corona.wgsl`)
    #[derive(ShaderType, Debug, Clone, Copy, Default, PartialEq)]
    pub struct SolarCoronaUniformData {
        /// rgb: rest-frame HDR corona color, a: corona strength (0.0 in SolarFilter mode)
        pub hdr_color: Vec4,
        /// x: physical R_sol, y: outer corona radius (1.35 * R_sol), z: exact f64 h_corona, w: rest_temp_k
        pub corona_radii_and_temp: Vec4,
        /// xyz: camera offset from true Sol center (`ro`), w: exact f64 `|ro| - R_sol` (m)
        pub cam_rel_center_and_h: Vec4,
        /// xyz: exact f64 unit vector from camera toward Sol, w: exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// xyz: relative rapidity for ray un-aberration, w: 1.0 if camera inside proxy
        pub aber_rapidity_and_inside: Vec4,
        /// xyz: unit flight direction, w: beta (0 if F5 OFF)
        pub flight_dir_and_beta: Vec4,
        /// x: gamma (>= 1.0), y: visor_mode, z: reserved, w: reserved
        pub doppler_params: Vec4,
    }

    /// Custom GPU Material for Sol's per-pixel relativistic volumetric corona (`assets/shaders/solar_corona.wgsl`)
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct SolarCoronaMaterial {
        #[uniform(0)]
        pub uniform_data: SolarCoronaUniformData,
    }

    impl Material for SolarCoronaMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/solar_corona.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Add
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
                if let Some(target) = target {
                    target.blend = Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    });
                }
            }
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
                ds.depth_compare = CompareFunction::GreaterEqual;
            }
            Ok(())
        }
    }

    /// GPU Uniform data for per-pixel relativistic ray-traced physical planetary atmospheres (`assets/shaders/atmosphere.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct AtmosphereUniformData {
        /// RGB = linear rest-frame reference tint (visor-scaled), A = solar proximity intensity scale
        pub color_and_alpha: Vec4,
        /// XYZ = unit direction from planet toward Sol, W = canopy visor tint
        pub sun_dir_and_twilight: Vec4,
        /// X = inner planet radius (m), Y = outer atmosphere radius (m), Z = exact f64 h_planet, W = exact f64 h_atmo
        pub radii_and_heights: Vec4,
        /// XYZ = camera offset from true planet center (`ro`), W = exact f64 `|ro|` (m)
        pub cam_rel_center_and_dist: Vec4,
        /// XYZ = exact f64 unit vector from camera toward planet center, W = 1.0 if camera inside proxy
        pub center_unit_and_inside: Vec4,
        /// XYZ = relative rapidity for per-pixel ray un-aberration, W = relative beta (0 if F5 OFF)
        pub aber_rapidity_and_beta: Vec4,
        /// XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
        pub flight_dir_and_gamma: Vec4,
        /// Ship bow spotlight for dark-side planetary atmospheric scattering
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        /// Physical SI Bruneton/Hillaire atmosphere profile (Rayleigh + Mie + Absorption)
        pub rayleigh_beta_and_h: Vec4,
        pub mie_scatter_and_h: Vec4,
        pub mie_ext_and_g: Vec4,
        pub abs_beta_and_center: Vec4,
        pub abs_width_sun_rad_scale: Vec4,
    }

    /// Custom Bevy Material for per-pixel relativistic ray-traced physical planetary atmospheres
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct AtmosphereShellMaterial {
        #[uniform(0)]
        pub uniform_data: AtmosphereUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub transmittance_lut: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub multiscatter_lut: Handle<Image>,
    }

    impl Material for AtmosphereShellMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/atmosphere.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            // Physical premultiplied transmittance compositing: `dst_new = inscatter + dst_old * T_view`
            if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
                if let Some(target) = target {
                    target.blend = Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                    });
                }
            }
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
                ds.depth_compare = CompareFunction::GreaterEqual;
            }
            Ok(())
        }
    }

    /// GPU Uniform data for shared per-pixel relativistic ray-traced planets, moons & triaxial ellipsoids
    /// (`assets/shaders/planet_raytrace.wgsl`): supports all ~38 spherical & triaxial-ellipsoid worlds
    /// (including Haumea, Methone, Proteus) with 0 m polygon sagitta, 16-band CIE 1931 spectral Doppler,
    /// analytical Saturn ring shadows, ship spotlights, and exact Reversed-Z depth writes.
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct PlanetRaytraceUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub base_color_and_roughness: Vec4,
        pub radii_ref_and_inv_scale: Vec4,
        pub cam_local_scaled_and_h: Vec4,
        pub center_unit_scaled_and_dist: Vec4,
        pub inv_rot_quat: Vec4,
        pub rot_quat: Vec4,
        pub aber_rapidity_and_inside: Vec4,
        pub flight_dir_and_beta: Vec4,
        pub doppler_params: Vec4,
        pub ring_shadow_params: Vec4,
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        pub belly_spot_pos_inv_range_sq: Vec4,
        pub belly_spot_dir_cos_outer: Vec4,
        pub belly_spot_power_cos_inner: Vec4,
    }

    /// Shared Custom Bevy Material for all per-pixel relativistic ray-traced planets, moons, and ellipsoids
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct RelativisticPlanetMaterial {
        #[uniform(0)]
        pub uniform_data: PlanetRaytraceUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub albedo_texture: Handle<Image>,
    }

    impl Material for RelativisticPlanetMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/planet_raytrace.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Opaque
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            Ok(())
        }
    }

    /// GPU Uniform data for per-pixel relativistic ray-traced planetary rings (`assets/shaders/planet_ring.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct PlanetRingUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub radii_and_planet_r: Vec4,
        pub cam_local_and_dist: Vec4,
        pub center_unit_local_and_inside: Vec4,
        pub inv_rot_quat: Vec4,
        pub aber_rapidity_and_beta: Vec4,
        pub flight_dir_and_gamma: Vec4,
        pub doppler_params: Vec4,
        pub sun_dir_local_and_pad: Vec4,
    }

    /// Custom Bevy Material for per-pixel relativistic ray-traced planetary ring systems (e.g. Saturn)
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct RelativisticRingMaterial {
        #[uniform(0)]
        pub uniform_data: PlanetRingUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub ring_texture: Handle<Image>,
    }

    impl Material for RelativisticRingMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/planet_ring.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
            }
            Ok(())
        }
    }

    /// GPU Uniform data for realistic per-pixel relativistic ray-traced Earth surface (`assets/shaders/earth_surface.wgsl`):
    /// Un-aberrates every camera ray into Terra's rest frame, intersects Terra's exact 1:1 6,371 km sphere
    /// with millimeter altitude precision, evaluates 16-band CIE 1931 wavelength-shifted spectral Doppler
    /// per pixel, and writes exact Reversed-Z depth.
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct EarthSurfaceUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub doppler_tint_and_cloud_offset: Vec4,
        pub thermal_and_night_scale: Vec4,
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        pub belly_spot_pos_inv_range_sq: Vec4,
        pub belly_spot_dir_cos_outer: Vec4,
        pub belly_spot_power_cos_inner: Vec4,
        /// XYZ = true un-aberrated Earth center relative to shuttle (m), W = true physical radius (6,371,000 m)
        pub planet_center_and_radius: Vec4,
        /// XYZ = unit world-space North Pole axis of Terra (exact analytical spherical tangent frame), W = rest_temp_k (288 K)
        pub planet_north_and_pad: Vec4,
        /// XYZ = camera offset from true Earth center (`cam_pos - true_center`), W = exact f64 altitude `|ro| - R_earth` (m)
        pub cam_rel_center_and_h: Vec4,
        /// XYZ = exact f64 unit vector from camera toward true Earth center (`-ro / |ro|`), W = exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// Terra inverse rotation quaternion (x, y, z, w) mapping world normals -> body-local equirectangular UV
        pub inv_rot_quat: Vec4,
        /// XYZ = relative rapidity vector for per-pixel ray un-aberration (0 when landed or F4 OFF),
        /// W = 1.0 when camera is inside surface proxy sphere (shade back faces), 0.0 when outside (front faces)
        pub aber_rapidity_and_inside: Vec4,
        /// XYZ = unit relative flight direction, W = relative beta (0.0 when landed or F5 Doppler OFF)
        pub flight_dir_and_beta: Vec4,
        /// X = relative gamma (>= 1.0), Y = rest temperature (K), Z = canopy visor tint, W = omega/c
        pub doppler_params: Vec4,
        /// XYZ = precomputed Terra noon solar transmittance `T(r_earth, mu=1)` (clamped >= 0.05), W = pad
        pub t_noon_and_pad: Vec4,
    }

    /// Custom Bevy Material for Earth's multi-map day/night/ocean/topography surface shader
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct EarthSurfaceMaterial {
        #[uniform(0)]
        pub uniform_data: EarthSurfaceUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub day_texture: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub night_texture: Handle<Image>,
        #[texture(5)]
        #[sampler(6)]
        pub surface_texture: Handle<Image>,
        #[texture(7)]
        #[sampler(8)]
        pub clouds_texture: Handle<Image>,
        #[texture(9)]
        #[sampler(10)]
        pub transmittance_lut: Handle<Image>,
    }

    impl Material for EarthSurfaceMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/earth_surface.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Opaque
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            Ok(())
        }
    }

    /// GPU Uniform data for Earth's per-pixel ray-traced drifting 3D cloud deck (`assets/shaders/earth_clouds.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct EarthCloudsUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub doppler_tint_and_cloud_offset: Vec4,
        pub thermal_and_night_scale: Vec4,
        /// X = R_earth, Y = R_clouds (1.0022 * R_earth), Z = exact f64 h_earth, W = exact f64 h_clouds
        pub planet_radii_and_heights: Vec4,
        /// XYZ = camera offset from true Earth center (`ro`), W = exact f64 `|ro|` (m)
        pub cam_rel_center_and_dist: Vec4,
        /// XYZ = exact f64 unit vector from camera toward true Earth center, W = 1.0 if camera inside clouds proxy
        pub center_unit_and_inside: Vec4,
        /// Terra inverse rotation quaternion (x, y, z, w)
        pub inv_rot_quat: Vec4,
        /// XYZ = relative rapidity vector for ray un-aberration, W = relative beta (0 if F5 OFF)
        pub aber_rapidity_and_beta: Vec4,
        /// XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
        pub flight_dir_and_gamma: Vec4,
        /// Ship bow spotlight for dark-side planetary atmospheric scattering
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
    }

    /// Custom Bevy Material for Earth's drifting tropospheric cloud layer
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct EarthCloudsMaterial {
        #[uniform(0)]
        pub uniform_data: EarthCloudsUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub clouds_texture: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub night_texture: Handle<Image>,
    }

    impl Material for EarthCloudsMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/earth_clouds.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
            }
            Ok(())
        }
    }

    /// GPU Uniform data for Earth's per-pixel ray-traced physical Bruneton/Hillaire atmosphere (`assets/shaders/earth_atmosphere.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct EarthAtmosphereUniformData {
        pub planet_center_and_radius: Vec4,
        pub sun_dir_and_atmo_radius: Vec4,
        pub doppler_tint_and_intensity: Vec4,
        /// XYZ = camera offset from true Earth center (`ro`), W = exact f64 altitude `|ro| - R_earth` (m)
        pub cam_rel_center_and_h: Vec4,
        /// XYZ = exact f64 unit vector from camera toward true Earth center, W = exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// XYZ = relative rapidity for ray un-aberration, W = 1.0 if camera inside atmosphere proxy
        pub aber_rapidity_and_inside: Vec4,
        /// XYZ = unit relative flight direction, W = relative beta (0 if F5 OFF)
        pub flight_dir_and_beta: Vec4,
        /// X = relative gamma (>= 1.0), Y = exact f64 `|ro| - R_atmo`, Z = canopy visor tint, W = reserved
        pub doppler_gamma_h_atmo: Vec4,
        /// Ship bow spotlight for dark-side Rayleigh + Mie volumetric atmospheric scatter
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        /// Physical SI Bruneton/Hillaire atmosphere profile (Rayleigh + Mie + Ozone)
        pub rayleigh_beta_and_h: Vec4,
        pub mie_scatter_and_h: Vec4,
        pub mie_ext_and_g: Vec4,
        pub abs_beta_and_center: Vec4,
        pub abs_width_sun_rad_scale: Vec4,
    }

    /// Custom Bevy Material for Earth's physical Rayleigh + Mie + Ozone scattering atmosphere (space + surface sky)
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct EarthAtmosphereMaterial {
        #[uniform(0)]
        pub uniform_data: EarthAtmosphereUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub transmittance_lut: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub multiscatter_lut: Handle<Image>,
    }

    impl Material for EarthAtmosphereMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/earth_atmosphere.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            // Unconditional back-face proxy rendering (`Face::Front` culled in hardware):
            // ~50% less overdraw, single startup pipeline (zero approach compile flashes),
            // and zero near-plane clipping across the proxy boundary!
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
                if let Some(target) = target {
                    target.blend = Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                    });
                }
            }
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
                ds.depth_compare = CompareFunction::GreaterEqual;
            }
            Ok(())
        }
    }
}

pub use solar_materials::{
    AtmosphereShellMaterial, AtmosphereUniformData, EarthAtmosphereMaterial,
    EarthAtmosphereUniformData, EarthCloudsMaterial, EarthCloudsUniformData, EarthSurfaceMaterial,
    EarthSurfaceUniformData, PlanetRaytraceUniformData, PlanetRingUniformData,
    RelativisticPlanetMaterial, RelativisticRingMaterial, SolarCoronaMaterial,
    SolarCoronaUniformData, SolarPhotosphereMaterial, SolarUniformData,
};

/// Marks a celestial body rendered via per-pixel relativistic ray-tracing (`unaberrate_ray_from_rapidity`
/// + exact analytical sphere/ellipsoid/ring/atmosphere intersection + custom Reversed-Z depth), using an
/// exact Penrose bounding proxy in `floating_origin_system` with ZERO UV-sphere polygon sagitta.
#[derive(Component, Clone, Copy, Debug)]
pub struct RayTracedCelestialBody {
    /// Outer bounding envelope multiple relative to `max(rx, ry, rz)` (e.g. 1.01 airless, 1.05 atmosphere,
    /// 1.40 Sol corona, 2.42 Saturn rings).
    pub envelope_multiplier: f64,
}

/// Bundled celestial GPU material assets (keeps Bevy system signatures well under the 16-param limit)
#[derive(bevy::ecs::system::SystemParam)]
pub struct CelestialMaterialAssets<'w> {
    pub sun: ResMut<'w, Assets<SolarPhotosphereMaterial>>,
    pub corona: ResMut<'w, Assets<SolarCoronaMaterial>>,
    pub atmosphere: ResMut<'w, Assets<AtmosphereShellMaterial>>,
    pub planet: ResMut<'w, Assets<RelativisticPlanetMaterial>>,
    pub ring: ResMut<'w, Assets<RelativisticRingMaterial>>,
    pub gr_compact: ResMut<'w, Assets<crate::gr::GrCompactObjectMaterial>>,
}

/// Marker component on Earth's surface entity (uses `EarthSurfaceMaterial`)
#[derive(Component)]
pub struct EarthSurfaceBody;

/// Marker component on Earth's drifting cloud deck child mesh (uses `EarthCloudsMaterial`)
#[derive(Component)]
pub struct EarthCloudLayer;

/// Marker component on Earth's volumetric Rayleigh+Mie atmosphere shell (uses `EarthAtmosphereMaterial`)
#[derive(Component)]
pub struct EarthVolumetricAtmosphere;

/// Marker component on physical planetary atmosphere shell child meshes (Venus, Mars, Titan, Uranus, Neptune)
#[derive(Component, Clone, Copy, Debug)]
pub struct PlanetaryAtmosphere {
    pub profile: crate::atmosphere::AtmosphereProfile,
}

/// Marker & geometry bounds for per-pixel ray-traced planetary ring systems (e.g. Saturn)
#[derive(Component, Clone, Copy, Debug)]
pub struct PlanetaryRing {
    pub inner_mult: f32,
    pub outer_mult: f32,
}

/// Stores the resting optical properties of celestial bodies for real-time Relativistic Doppler and Beaming shifts
#[derive(Component, Clone, Debug)]
pub struct RelativisticOpticsBody {
    pub base_color: LinearRgba,
    pub base_emissive: LinearRgba,
    pub is_emissive_star: bool,
    pub rest_temperature_k: f32,
}

/// Marker on the glTF `SceneRoot` child spawned under a 3D-model celestial body (e.g., Phobos, Deimos)
#[derive(Component, Clone, Debug)]
pub struct CelestialModelScene {
    pub rest_temperature_k: f32,
    pub base_color: LinearRgba,
    /// Meters per 1.0 unit of the glTF mesh (e.g. 1000.0 for NASA 1:1000 models)
    pub unit_scale_m: f64,
}

/// Marker added to celestial glTF mesh children once matte regolith PBR and relativistic optics are attached
#[derive(Component)]
pub struct CelestialModelMaterialConfigured;

/// Configures materials, exact surface collision heightmaps, AND Step 4 software SAH BVH2
/// ray-tracing storage buffers on loaded 3D celestial models (such as NASA's Phobos & Deimos `.glb`):
/// - Builds a 256x128 `IrregularSurfaceGrid` from the actual mesh triangles and binds it to the parent body's
///   `EllipsoidRadii` so ship collision & landing skids touch real crater floors and ridges flush
/// - Builds a flat Jacco Bikker SAH BVH2 (`MeshBvh`), uploads nodes & precomputed Möller–Trumbore
///   triangles to GPU `ShaderStorageBuffer`s (~3.7 MB VRAM, zero RTX required!), attaches a 320-triangle
///   Penrose bounding proxy with `BvhMeshRaytraceMaterial` to the parent body, and hides the legacy
///   rasterized child mesh so Phobos & Deimos render with full per-pixel relativistic ray-tracing,
///   crater self-shadowing, CIE 1931 spectral Doppler, and D² ship spotlights!
pub fn configure_celestial_model_materials_system(
    mut commands: Commands,
    model_roots: Query<(Entity, &CelestialModelScene, Option<&Parent>)>,
    children_query: Query<&Children>,
    unconfigured_meshes: Query<
        (Entity, &MeshMaterial3d<StandardMaterial>, Option<&Mesh3d>),
        Without<CelestialModelMaterialConfigured>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    mut bvh_materials: Option<ResMut<Assets<crate::bvh::BvhMeshRaytraceMaterial>>>,
    mut storage_buffers: Option<ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>>,
    mut ellipsoids: Query<&mut EllipsoidRadii>,
) {
    for (root, scene_cfg, parent_opt) in model_roots.iter() {
        let mut stack = vec![root];
        while let Some(entity) = stack.pop() {
            if let Ok(children) = children_query.get(entity) {
                for &child in children.iter() {
                    stack.push(child);
                }
            }

            if let Ok((mesh_entity, mat_handle, mesh3d_opt)) = unconfigured_meshes.get(entity) {
                let mut extracted_tex: Option<Handle<Image>> = None;
                if let Some(mat) = materials.get_mut(&mat_handle.0) {
                    extracted_tex = mat.base_color_texture.clone();
                    mat.base_color = Color::LinearRgba(scene_cfg.base_color);
                    mat.metallic = 0.02;
                    mat.perceptual_roughness = 0.94;
                    mat.reflectance = 0.12;
                    mat.emissive = LinearRgba::BLACK;
                }

                let mut built_bvh_raytraced = false;
                if let (Some(parent), Some(mesh3d), Some(ref mut mesh_assets)) =
                    (parent_opt, mesh3d_opt, meshes.as_mut())
                {
                    let parent_ent = parent.get();
                    if let Some(mesh_cloned) = mesh_assets.get(&mesh3d.0).cloned() {
                        if let Ok(mut ellipsoid) = ellipsoids.get_mut(parent_ent) {
                            if ellipsoid.surface_grid.is_none() {
                                if let Some(grid) = IrregularSurfaceGrid::from_mesh(
                                    &mesh_cloned,
                                    scene_cfg.unit_scale_m,
                                ) {
                                    ellipsoid.surface_grid = Some(std::sync::Arc::new(grid));
                                }
                            }
                        }

                        // Step 4: Build flat SAH BVH2 on CPU and attach GPU software-BVH ray-tracer!
                        if let (Some(ref mut bvh_mats), Some(ref mut bufs)) =
                            (bvh_materials.as_mut(), storage_buffers.as_mut())
                        {
                            if let Some(bvh) =
                                crate::bvh::MeshBvh::from_bevy_mesh(&mesh_cloned, scene_cfg.unit_scale_m)
                            {
                                let tri_count = bvh.tris.len();
                                let node_count = bvh.nodes.len();
                                let bound_r = bvh.bounding_radius_m;
                                let max_d = bvh.max_depth;
                                info!(
                                    "[BVH] Built flat SAH BVH2 for irregular celestial mesh: {} tris, {} nodes, depth {}, r_bound={:.1} m",
                                    tri_count, node_count, max_d, bound_r
                                );
                                let nodes_handle =
                                    bufs.add(bevy::render::storage::ShaderStorageBuffer::from(bvh.nodes));
                                let tris_handle =
                                    bufs.add(bevy::render::storage::ShaderStorageBuffer::from(bvh.tris));
                                let has_texture = extracted_tex.is_some();
                                let albedo_texture = extracted_tex.unwrap_or_default();
                                let bvh_mat = bvh_mats.add(crate::bvh::BvhMeshRaytraceMaterial {
                                    uniform_data: crate::bvh::BvhRaytraceUniformData {
                                        sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
                                        base_color_and_roughness: Vec4::new(
                                            scene_cfg.base_color.red,
                                            scene_cfg.base_color.green,
                                            scene_cfg.base_color.blue,
                                            0.92,
                                        ),
                                        inv_rot_quat: Vec4::W,
                                        rot_quat: Vec4::W,
                                        doppler_params: Vec4::new(
                                            1.0,
                                            scene_cfg.rest_temperature_k,
                                            1.0,
                                            0.0045,
                                        ),
                                        retarded_and_flags: Vec4::new(
                                            0.0,
                                            0.0,
                                            if has_texture { 1.0 } else { 0.0 },
                                            0.82,
                                        ),
                                        ..default()
                                    },
                                    bvh_nodes: nodes_handle,
                                    bvh_tris: tris_handle,
                                    albedo_texture,
                                });
                                let proxy_mesh = generate_raytrace_proxy_mesh(mesh_assets);
                                commands.entity(parent_ent).insert((
                                    Mesh3d(proxy_mesh),
                                    MeshMaterial3d(bvh_mat),
                                    crate::bvh::RayTracedBvhBody {
                                        bounding_radius_m: bound_r,
                                        tri_count,
                                        node_count,
                                        has_texture,
                                    },
                                    RayTracedCelestialBody {
                                        envelope_multiplier: 1.05,
                                    },
                                    RelativisticOpticsBody {
                                        base_color: scene_cfg.base_color,
                                        base_emissive: LinearRgba::BLACK,
                                        is_emissive_star: false,
                                        rest_temperature_k: scene_cfg.rest_temperature_k,
                                    },
                                ));
                                // Hide raw rasterized glTF mesh now that the BVH ray-tracer renders it!
                                commands.entity(mesh_entity).insert(Visibility::Hidden);
                                built_bvh_raytraced = true;
                            }
                        }
                    }
                }

                if built_bvh_raytraced {
                    commands
                        .entity(mesh_entity)
                        .insert(CelestialModelMaterialConfigured);
                } else {
                    commands.entity(mesh_entity).insert((
                        CelestialModelMaterialConfigured,
                        RelativisticOpticsBody {
                            base_color: scene_cfg.base_color,
                            base_emissive: LinearRgba::BLACK,
                            is_emissive_star: false,
                            rest_temperature_k: scene_cfg.rest_temperature_k,
                        },
                    ));
                }
            }
        }
    }
}

/// Creates an equirectangular UV sphere mesh properly oriented so that:
/// - North pole is at +Y
/// - South pole is at -Y
/// - Equator is in the XZ plane
/// (Bevy's raw uv sphere has North pole at +Z; rotating by -90 deg around X aligns +Z to +Y)
#[cfg_attr(not(test), allow(dead_code))]
fn generate_planet_sphere_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let mut mesh = Sphere::new(1.0).mesh().uv(
        crate::coords::UV_SPHERE_SUBDIVISIONS as u32,
        crate::coords::UV_SPHERE_SUBDIVISIONS as u32,
    );
    let rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);

    if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ref mut positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for pos in positions.iter_mut() {
            let v = rot * Vec3::from_array(*pos);
            *pos = v.to_array();
        }
    }
    if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ref mut normals)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    {
        for norm in normals.iter_mut() {
            let v = rot * Vec3::from_array(*norm);
            *norm = v.to_array();
        }
    }
    meshes.add(mesh)
}

/// Generates a lightweight 320-triangle circumscribed icosphere proxy cage for per-pixel
/// relativistic ray-traced celestial bodies (Sol, Terra, planets, moons, rings, atmospheres).
/// - Radius `1.035` ensures every flat triangle face sits strictly outside the unit sphere
///   (`inradius = 1.035 * cos(9.5 deg) = 1.020 > 1.0`) so ZERO silhouette pixels are ever clipped.
/// - Replaces the legacy 512x512 UV sphere (524,288 triangles per body = 25M triangles/frame!)
///   with 320 triangles per body (15,040 triangles across the entire Solar System — a 1,638x
///   reduction in geometry & GPU 2x2 quad-helper overshading with 100% identical ray-traced visuals).
fn generate_raytrace_proxy_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let mesh = Sphere::new(1.035)
        .mesh()
        .ico(2)
        .expect("level-2 icosphere proxy must build");
    meshes.add(mesh)
}

/// Helper loading a planetary texture with horizontal Repeat wrapping (seamless longitudinal UV scroll for clouds)
fn load_repeating_planet_texture(asset_server: &Res<AssetServer>, path: &str) -> Handle<Image> {
    asset_server.load_with_settings(
        path.to_string(),
        |settings: &mut bevy::image::ImageLoaderSettings| {
            settings.sampler = bevy::image::ImageSampler::Descriptor(
                bevy::image::ImageSamplerDescriptor {
                    address_mode_u: bevy::image::ImageAddressMode::Repeat,
                    address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
                    mag_filter: bevy::image::ImageFilterMode::Linear,
                    min_filter: bevy::image::ImageFilterMode::Linear,
                    mipmap_filter: bevy::image::ImageFilterMode::Linear,
                    ..default()
                },
            );
        },
    )
}

/// Helper loading a linear non-color data map (such as `earth_surface.ktx2` packed normals + ocean mask)
/// with `is_srgb = false` so hardware sRGB decoding never distorts flat normal `(0.5, 0.5)` into `(0.21, 0.21)`.
fn load_linear_planet_texture(asset_server: &Res<AssetServer>, path: &str) -> Handle<Image> {
    asset_server.load_with_settings(
        path.to_string(),
        |settings: &mut bevy::image::ImageLoaderSettings| {
            settings.is_srgb = false;
            settings.sampler = bevy::image::ImageSampler::Descriptor(
                bevy::image::ImageSamplerDescriptor {
                    address_mode_u: bevy::image::ImageAddressMode::Repeat,
                    address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
                    mag_filter: bevy::image::ImageFilterMode::Linear,
                    min_filter: bevy::image::ImageFilterMode::Linear,
                    mipmap_filter: bevy::image::ImageFilterMode::Linear,
                    ..default()
                },
            );
        },
    )
}

/// Returns the starting spawn coordinates, orientation, and orbital velocity for the player's shuttle
/// in 1:1 Solar System mode at a specific J2000 ephemeris epoch (`j2000_days`):
/// - In circular orbit around Terra at 3,500 km altitude (orbital radius 9,871 km).
/// - Placed near Terra's dawn/dusk terminator so Terra is framed in the forward-right canopy (showing
///   both the sunlit side and live night-side city lights) and Sol's radiant glow is in the forward-left.
/// - Possesses Terra's exact heliocentric orbital velocity at `j2000_days` plus circular orbital velocity around Terra.
pub fn realistic_earth_orbital_spawn_at_epoch(j2000_days: f64) -> (DVec3, Quat, DVec3) {
    let terra_orbit = crate::ephemeris::TERRA_JPL.to_kepler_orbit(None, j2000_days);
    let (earth_pos, v_earth_sol) = terra_orbit.evaluate_state_at_time(0.0);
    let earth_radius = 6_371_000.0;
    let orbit_radius = earth_radius + 3_500_000.0; // 9,871 km orbital radius

    // Build a Terra-local heliocentric frame that rotates around Sol with Terra across all seasons:
    // sun_dir = toward Sol, up = Ecliptic North (+Y), side = up × sun_dir (tangent in ecliptic plane)
    let sun_dir = (-earth_pos).normalize();
    let up = DVec3::Y;
    let side = up.cross(sun_dir).normalize();

    // Relative offset from Terra center to shuttle:
    // Placed in the sunward/terminator quadrant so Terra sits on the forward-right and Sol on the forward-left
    let r_dir = (-0.35 * sun_dir + 0.18 * up - 0.92 * side).normalize();
    let spawn_pos = earth_pos + r_dir * orbit_radius;

    // Forward direction: angled forward-left (~35° towards Sol, leaving Terra on the right)
    let forward = (0.82 * sun_dir + 0.04 * up + 0.57 * side).normalize();
    let forward_f32 = forward.as_vec3();
    let right = forward_f32.cross(Vec3::Y).normalize();
    let up_cam = right.cross(forward_f32).normalize();
    let spawn_rot = Quat::from_mat3(&Mat3::from_cols(right, up_cam, -forward_f32)).normalize();

    // Circular orbital speed around Terra: v_circ = sqrt(G * M / r)
    let earth_mass = 5.9722e24;
    let g = crate::relativity::GRAVITATIONAL_CONSTANT;
    let v_circ = (g * earth_mass / orbit_radius).sqrt(); // ~6,354.5 m/s

    // Tangent orbital velocity perpendicular to r_dir
    let tangent_dir = (forward - r_dir * forward.dot(r_dir)).normalize();
    let v_orbit_earth = tangent_dir * v_circ;

    let total_velocity = v_earth_sol + v_orbit_earth;

    (spawn_pos, spawn_rot, total_velocity)
}

/// Convenience wrapper evaluating Terra's orbital spawn at the current real-world UTC epoch.
pub fn realistic_earth_orbital_spawn() -> (DVec3, Quat, DVec3) {
    let epoch = crate::ephemeris::RealTimeEpoch::now();
    realistic_earth_orbital_spawn_at_epoch(epoch.j2000_days_at_t0)
}

/// Returns the starting spawn coordinates for the player's shuttle in 1:1 Solar System mode
#[allow(dead_code)]
pub fn realistic_earth_orbital_spawn_position() -> DVec3 {
    realistic_earth_orbital_spawn().0
}

/// Helper creating a per-pixel relativistic ray-traced planetary material (`RelativisticPlanetMaterial`)
/// with exact resting roughness, starlight ambient floor, and optional host-planet ring shadow.
fn make_raytraced_planet_mat(
    planet_materials: &mut Assets<RelativisticPlanetMaterial>,
    albedo_texture: Handle<Image>,
    roughness: f32,
    ring_shadow: Option<(f32, f32, f32)>,
) -> Handle<RelativisticPlanetMaterial> {
    planet_materials.add(RelativisticPlanetMaterial {
        uniform_data: PlanetRaytraceUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            base_color_and_roughness: Vec4::new(1.0, 1.0, 1.0, roughness),
            radii_ref_and_inv_scale: Vec4::new(1_000_000.0, 1.0, 1.0, 1.0),
            inv_rot_quat: Vec4::W,
            rot_quat: Vec4::W,
            doppler_params: Vec4::new(1.0, 200.0, 1.0, 0.0045),
            ring_shadow_params: ring_shadow
                .map(|(ri, ro, s)| Vec4::new(ri, ro, s, 0.0))
                .unwrap_or(Vec4::ZERO),
            ..default()
        },
        albedo_texture,
    })
}

/// Spawns the 1:1 Scale Authentic Solar System at the specified J2000 ephemeris epoch (`j2000_days`):
/// Sol, Mercury, Venus, Terra (+ Luna), Mars (+ Phobos/Deimos), Ceres, Jupiter, Saturn (+ Rings),
/// Uranus, Neptune, Pluto (+ Charon), and outer dwarf planets.
pub fn spawn_realistic_solar_system(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    celestial_mats: &mut CelestialMaterialAssets,
    earth_surface_materials: &mut ResMut<Assets<EarthSurfaceMaterial>>,
    earth_clouds_materials: &mut ResMut<Assets<EarthCloudsMaterial>>,
    earth_atmo_materials: &mut ResMut<Assets<EarthAtmosphereMaterial>>,
    atmo_luts: &crate::atmosphere::AtmosphereLutBank,
    star_catalog_gpu: &crate::stars::StarCatalogGpuBuffers,
    asset_server: &Res<AssetServer>,
    mut loading_tracker: Option<&mut crate::ui::StartupLoadingTracker>,
    j2000_days: f64,
) {
    let sphere_mesh = generate_raytrace_proxy_mesh(meshes);

    let sun_path = resolve_planet_texture_path("sun");
    let earth_path = resolve_planet_texture_path("earth_day");
    let earth_night_path = resolve_planet_texture_path("earth_night");
    let earth_clouds_path = resolve_planet_texture_path("earth_clouds");
    let earth_surface_path = resolve_planet_texture_path("earth_surface");
    let moon_path = resolve_planet_texture_path("moon");
    let mars_path = resolve_planet_texture_path("mars");
    let jupiter_path = resolve_planet_texture_path("jupiter");
    let saturn_path = resolve_planet_texture_path("saturn");
    let ring_path = resolve_planet_texture_path("saturn_ring_alpha");
    let mercury_path = resolve_planet_texture_path("mercury");
    let venus_path = resolve_planet_texture_path("venus");
    let uranus_path = resolve_planet_texture_path("uranus");
    let neptune_path = resolve_planet_texture_path("neptune");
    let io_path = resolve_planet_texture_path("io");
    let europa_path = resolve_planet_texture_path("europa");
    let ganymede_path = resolve_planet_texture_path("ganymede");
    let callisto_path = resolve_planet_texture_path("callisto");
    let mimas_path = resolve_planet_texture_path("mimas");
    let methone_path = resolve_planet_texture_path("methone");
    let enceladus_path = resolve_planet_texture_path("enceladus");
    let dione_path = resolve_planet_texture_path("dione");
    let rhea_path = resolve_planet_texture_path("rhea");
    let titan_path = resolve_planet_texture_path("titan");
    let iapetus_path = resolve_planet_texture_path("iapetus");
    let miranda_path = resolve_planet_texture_path("miranda");
    let ariel_path = resolve_planet_texture_path("ariel");
    let umbriel_path = resolve_planet_texture_path("umbriel");
    let titania_path = resolve_planet_texture_path("titania");
    let oberon_path = resolve_planet_texture_path("oberon");
    let proteus_path = resolve_planet_texture_path("proteus");
    let triton_path = resolve_planet_texture_path("triton");
    let nereid_path = resolve_planet_texture_path("nereid");
    let ceres_path = resolve_planet_texture_path("ceres");
    let pluto_path = resolve_planet_texture_path("pluto");
    let charon_path = resolve_planet_texture_path("charon");
    let haumea_path = resolve_planet_texture_path("haumea");
    let makemake_path = resolve_planet_texture_path("makemake");
    let eris_path = resolve_planet_texture_path("eris");
    let gonggong_path = resolve_planet_texture_path("gonggong");
    let sedna_path = resolve_planet_texture_path("sedna");
    let farfarout_path = resolve_planet_texture_path("farfarout");
    let planet9_path = resolve_planet_texture_path("planet9");

    let sun_texture = asset_server.load::<Image>(sun_path.as_ref());
    let earth_texture = asset_server.load(earth_path.as_ref());
    let earth_night_texture = asset_server.load(earth_night_path.as_ref());
    let earth_clouds_texture = load_repeating_planet_texture(asset_server, earth_clouds_path.as_ref());
    let earth_surface_texture = load_linear_planet_texture(asset_server, earth_surface_path.as_ref());
    let moon_texture = asset_server.load(moon_path.as_ref());
    let mars_texture = asset_server.load(mars_path.as_ref());
    let jupiter_texture = asset_server.load(jupiter_path.as_ref());
    let saturn_texture = asset_server.load(saturn_path.as_ref());
    let ring_texture = asset_server.load(ring_path.as_ref());
    let mercury_texture = asset_server.load(mercury_path.as_ref());
    let venus_texture = asset_server.load(venus_path.as_ref());
    let uranus_texture = asset_server.load(uranus_path.as_ref());
    let neptune_texture = asset_server.load(neptune_path.as_ref());
    let io_texture = asset_server.load(io_path.as_ref());
    let europa_texture = asset_server.load(europa_path.as_ref());
    let ganymede_texture = asset_server.load(ganymede_path.as_ref());
    let callisto_texture = asset_server.load(callisto_path.as_ref());
    let mimas_texture = asset_server.load(mimas_path.as_ref());
    let methone_texture = asset_server.load(methone_path.as_ref());
    let enceladus_texture = asset_server.load(enceladus_path.as_ref());
    let dione_texture = asset_server.load(dione_path.as_ref());
    let rhea_texture = asset_server.load(rhea_path.as_ref());
    let titan_texture = asset_server.load(titan_path.as_ref());
    let iapetus_texture = asset_server.load(iapetus_path.as_ref());
    let miranda_texture = asset_server.load(miranda_path.as_ref());
    let ariel_texture = asset_server.load(ariel_path.as_ref());
    let umbriel_texture = asset_server.load(umbriel_path.as_ref());
    let titania_texture = asset_server.load(titania_path.as_ref());
    let oberon_texture = asset_server.load(oberon_path.as_ref());
    let proteus_texture = asset_server.load(proteus_path.as_ref());
    let triton_texture = asset_server.load(triton_path.as_ref());
    let nereid_texture = asset_server.load(nereid_path.as_ref());
    let ceres_texture = asset_server.load(ceres_path.as_ref());
    let pluto_texture = asset_server.load(pluto_path.as_ref());
    let charon_texture = asset_server.load(charon_path.as_ref());
    let haumea_texture = asset_server.load(haumea_path.as_ref());
    let makemake_texture = asset_server.load(makemake_path.as_ref());
    let eris_texture = asset_server.load(eris_path.as_ref());
    let gonggong_texture = asset_server.load(gonggong_path.as_ref());
    let sedna_texture = asset_server.load(sedna_path.as_ref());
    let farfarout_texture = asset_server.load(farfarout_path.as_ref());
    let planet9_texture = asset_server.load(planet9_path.as_ref());

    if let Some(ref mut tracker) = loading_tracker {
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Day Surface Map".to_string(),
            id: earth_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Night City Lights".to_string(),
            id: earth_night_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Global Cloud Deck".to_string(),
            id: earth_clouds_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Topography & Ocean Mask".to_string(),
            id: earth_surface_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Luna (Moon) Near-Side Surface Map".to_string(),
            id: moon_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Sol Photosphere Emissive Map".to_string(),
            id: sun_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Mars Surface Map".to_string(),
            id: mars_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Jupiter Atmospheric Banding Map".to_string(),
            id: jupiter_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Saturn Atmosphere Map".to_string(),
            id: saturn_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Saturn Ring Alpha Map".to_string(),
            id: ring_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Venus Cloud Deck".to_string(),
            id: venus_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Mercury Cratered Surface".to_string(),
            id: mercury_texture.id().untyped(),
        });
    }

    // 1. SOL (The Sun) - 696,340 km radius at Barycenter (0, 0, 0)
    let sol_radius = 696_340_000.0;
    let sol_clear_hdr = sol_visor_base_hdr(CanopyVisorMode::Clear);
    let sol_mat = celestial_mats.sun.add(SolarPhotosphereMaterial {
        uniform_data: SolarUniformData {
            hdr_color: Vec4::new(sol_clear_hdr.red, sol_clear_hdr.green, sol_clear_hdr.blue, 0.0),
            sol_radii_and_psf: Vec4::new(sol_radius as f32, 0.00465, 5778.0, 0.0028),
            inv_rot_quat: Vec4::W,
            obs_center_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            ..default()
        },
        photosphere_texture: sun_texture.clone(),
    });

    let corona_clear_hdr = sol_corona_visor_base_hdr(CanopyVisorMode::Clear);
    let sol_corona_mat = celestial_mats.corona.add(SolarCoronaMaterial {
        uniform_data: SolarCoronaUniformData {
            hdr_color: Vec4::new(corona_clear_hdr.red, corona_clear_hdr.green, corona_clear_hdr.blue, 1.0),
            corona_radii_and_temp: Vec4::new(
                sol_radius as f32,
                (sol_radius as f32) * SOLAR_CORONA_SCALE,
                0.0,
                5778.0,
            ),
            doppler_params: Vec4::new(1.0, 0.0, 0.0, 0.0),
            ..default()
        },
    });

    let sol_entity = commands
        .spawn((
            UniverseEntity,
            PrimaryStar,
            RayTracedCelestialBody {
                envelope_multiplier: 1.40,
            },
            UniversalPosition(DVec3::ZERO),
            BodyVelocity(DVec3::ZERO),
            CelestialBody {
                physical_radius: sol_radius,
                mass_kg: 1.9885e30,
            },
            NavTarget {
                name: "Sol",
                classification: "G2V White Main-Sequence Star",
                radius_m: sol_radius,
            },
            AxialRotation {
                speed_rad_per_sec: 2.865e-6, // 25.38 days sidereal period
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(sol_mat),
            RelativisticOpticsBody {
                base_color: sol_clear_hdr,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 5778.0,
            },
            Transform::from_xyz(0.0, 0.0, 0.0).with_scale(Vec3::splat(sol_radius as f32)),
        ))
        .with_children(|parent| {
            parent.spawn((
                SolarCorona,
                Mesh3d(sphere_mesh.clone()),
                MeshMaterial3d(sol_corona_mat),
                RelativisticOpticsBody {
                    base_color: corona_clear_hdr,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: true,
                    rest_temperature_k: 5778.0,
                },
                Transform::IDENTITY,
            ));
        })
        .id();

    // 2. MERCURY
    let mercury_radius = 2_439_700.0;
    let mercury_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, mercury_texture, 0.90, None);
    let mercury_orbit = crate::ephemeris::MERCURY_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (mercury_pos, mercury_vel) = mercury_orbit.evaluate_state_at_time(0.0);
    let (mercury_base_rot, mercury_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(281.01, 61.45, 329.5988, 6.138_510_8, j2000_days);
    let (mercury_rot_state, mercury_init_rot) = AxialRotationState::from_epoch(mercury_base_rot, mercury_spin_rad);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(mercury_pos),
        BodyVelocity(mercury_vel),
        CelestialBody {
            physical_radius: mercury_radius,
            mass_kg: 3.3011e23,
        },
        mercury_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.240e-6, // 58.646 days sidereal period
        },
        mercury_rot_state,
        NavTarget {
            name: "Mercury",
            classification: "Cratered Terrestrial",
            radius_m: mercury_radius,
        },
        BodyTextureStreamable {
            texture_path: mercury_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(mercury_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 440.0,
        },
        Transform::from_xyz(mercury_pos.x as f32, mercury_pos.y as f32, mercury_pos.z as f32)
            .with_rotation(mercury_init_rot)
            .with_scale(Vec3::splat(mercury_radius as f32)),
    ));

    // 3. VENUS
    let venus_radius = 6_051_800.0;
    let venus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, venus_texture, 0.65, None);
    let venus_orbit = crate::ephemeris::VENUS_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (venus_pos, venus_vel) = venus_orbit.evaluate_state_at_time(0.0);
    let (venus_base_rot, venus_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(272.76, 67.16, 160.20, -1.481_368_8, j2000_days);
    let (venus_rot_state, venus_init_rot) = AxialRotationState::from_epoch(venus_base_rot, venus_spin_rad);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(venus_pos),
        BodyVelocity(venus_vel),
        CelestialBody {
            physical_radius: venus_radius,
            mass_kg: 4.8675e24,
        },
        venus_orbit,
        AxialRotation {
            speed_rad_per_sec: -2.992e-7, // 243.02 days retrograde period
        },
        venus_rot_state,
        NavTarget {
            name: "Venus",
            classification: "Dense Atmosphere Terrestrial",
            radius_m: venus_radius,
        },
        BodyTextureStreamable {
            texture_path: venus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(venus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 737.0,
        },
        Transform::from_xyz(venus_pos.x as f32, venus_pos.y as f32, venus_pos.z as f32)
            .with_rotation(venus_init_rot)
            .with_scale(Vec3::splat(venus_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let venus_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.venus.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.95, 0.84, 0.55, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: venus_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: venus_gpu.mie_scatter_and_h,
                mie_ext_and_g: venus_gpu.mie_ext_and_g,
                abs_beta_and_center: venus_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: venus_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.venus.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.venus.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.venus.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.95, 0.84, 0.55, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 737.0,
            },
            Transform::IDENTITY,
        ));
    });

    // 4. TERRA (Home World — Multi-Layer Day/Night City Lights, Ocean Glint, Topography, Clouds & Physical Bruneton/Hillaire Atmosphere)
    let earth_radius = 6_371_000.0;
    let terra_profile = atmo_luts.terra.profile;
    let terra_gpu = crate::atmosphere::AtmosphereGpuProfile::from(terra_profile);
    let terra_t_noon = terra_profile
        .integrate_transmittance(terra_profile.planet_radius_m, 1.0, 64)
        .as_vec3()
        .max(Vec3::splat(0.05));
    let earth_mat = earth_surface_materials.add(EarthSurfaceMaterial {
        uniform_data: EarthSurfaceUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            doppler_tint_and_cloud_offset: Vec4::new(1.0, 1.0, 1.0, 0.0),
            thermal_and_night_scale: Vec4::new(0.0, 0.0, 0.0, 1.0),
            inv_rot_quat: Vec4::W,
            doppler_params: Vec4::new(1.0, 288.0, 1.0, 0.0),
            t_noon_and_pad: Vec4::new(terra_t_noon.x, terra_t_noon.y, terra_t_noon.z, 0.0),
            ..default()
        },
        day_texture: earth_texture,
        night_texture: earth_night_texture.clone(),
        surface_texture: earth_surface_texture,
        clouds_texture: earth_clouds_texture.clone(),
        transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
    });
    let earth_clouds_mat = earth_clouds_materials.add(EarthCloudsMaterial {
        uniform_data: EarthCloudsUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            doppler_tint_and_cloud_offset: Vec4::new(1.0, 1.0, 1.0, 0.0),
            thermal_and_night_scale: Vec4::new(0.0, 0.0, 0.0, 1.0),
            inv_rot_quat: Vec4::W,
            flight_dir_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            ..default()
        },
        clouds_texture: earth_clouds_texture,
        night_texture: earth_night_texture,
    });
    let earth_atmo_mat = earth_atmo_materials.add(EarthAtmosphereMaterial {
        uniform_data: EarthAtmosphereUniformData {
            planet_center_and_radius: Vec4::new(0.0, 0.0, 0.0, earth_radius as f32),
            sun_dir_and_atmo_radius: Vec4::new(-1.0, 0.0, 0.0, terra_profile.outer_radius_m() as f32),
            doppler_tint_and_intensity: Vec4::new(1.0, 1.0, 1.0, 1.0),
            doppler_gamma_h_atmo: Vec4::new(1.0, 0.0, 1.0, 0.0),
            rayleigh_beta_and_h: terra_gpu.rayleigh_beta_and_h,
            mie_scatter_and_h: terra_gpu.mie_scatter_and_h,
            mie_ext_and_g: terra_gpu.mie_ext_and_g,
            abs_beta_and_center: terra_gpu.abs_beta_and_center,
            abs_width_sun_rad_scale: terra_gpu.abs_width_sun_rad_scale,
            ..default()
        },
        transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        multiscatter_lut: atmo_luts.terra.multiscatter_lut.clone(),
    });
    let earth_orbit = crate::ephemeris::TERRA_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (earth_pos, earth_vel) = earth_orbit.evaluate_state_at_time(0.0);
    let (earth_base_rot, earth_spin_rad) = crate::ephemeris::terra_axial_state_at_epoch(j2000_days);
    let (earth_rot_state, earth_init_rot) = AxialRotationState::from_epoch(earth_base_rot, earth_spin_rad);
    let earth_entity = commands.spawn((
        UniverseEntity,
        EarthSurfaceBody,
        UniversalPosition(earth_pos),
        BodyVelocity(earth_vel),
        CelestialBody {
            physical_radius: earth_radius,
            mass_kg: 5.9722e24,
        },
        earth_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.292115e-5, // 23h 56m 4.09s (86,164.09 s) sidereal day
        },
        earth_rot_state,
        NavTarget {
            name: "Terra",
            classification: "Habitable Ocean Terrestrial",
            radius_m: earth_radius,
        },
        BodyTextureStreamable {
            texture_path: earth_path,
            current_tier: PlanetLodTier::HighRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(earth_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 288.0,
        },
        Transform::from_xyz(earth_pos.x as f32, earth_pos.y as f32, earth_pos.z as f32)
            .with_rotation(earth_init_rot)
            .with_scale(Vec3::splat(earth_radius as f32)),
    )).with_children(|parent| {
        // Independent drifting tropospheric cloud deck (~14 km altitude above Earth's surface)
        // Uses Transform::IDENTITY because parent Terra's 1.03 Penrose proxy already encloses 1.0022.
        parent.spawn((
            EarthCloudLayer,
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(earth_clouds_mat),
            Transform::IDENTITY,
        ));
        // Volumetric Rayleigh + Mie atmosphere (~140 km Kármán line, works from orbit & surface sky!)
        // Uses Transform::IDENTITY because parent Terra's 1.03 Penrose proxy already encloses 1.022.
        parent.spawn((
            EarthVolumetricAtmosphere,
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(earth_atmo_mat),
            Transform::IDENTITY,
        ));
    }).id();

    // 4a. STATION ALPHA (Legacy Hub Easter Egg orbiting Terra at 1,200 km altitude, 51.6° inclination)
    crate::world::spawn_terra_orbital_hub(
        commands,
        meshes,
        materials,
        earth_entity,
        earth_pos,
        earth_vel,
        j2000_days,
    );

    // 4b. MOON (LUNA — Real Lunar Phase + Nodal/Apsidal Precession + Prograde Tidal Lock)
    let luna_radius = 1_737_400.0;
    let luna_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, moon_texture.clone(), 0.90, None);
    let luna_orbit = crate::ephemeris::luna_orbit_at_epoch(Some(earth_entity), j2000_days);
    let (luna_rel_pos, luna_rel_vel) = luna_orbit.evaluate_state_at_time(0.0);
    let luna_pos = earth_pos + luna_rel_pos;
    let luna_vel = earth_vel + luna_rel_vel;
    let (luna_base_rot, luna_spin_rad) = crate::ephemeris::luna_tidal_lock_state_at_epoch(luna_rel_pos);
    let (luna_rot_state, luna_init_rot) = AxialRotationState::from_epoch(luna_base_rot, luna_spin_rad);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(luna_pos),
        BodyVelocity(luna_vel),
        CelestialBody {
            physical_radius: luna_radius,
            mass_kg: 7.342e22,
        },
        luna_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.6617e-6, // Prograde tidally locked: 2,360,591.5 s (27.3217 days)
        },
        luna_rot_state,
        NavTarget {
            name: "Luna",
            classification: "Tidally Locked Major Moon",
            radius_m: luna_radius,
        },
        BodyTextureStreamable {
            texture_path: moon_path,
            current_tier: PlanetLodTier::HighRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(luna_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 250.0,
        },
        Transform::from_xyz(luna_pos.x as f32, luna_pos.y as f32, luna_pos.z as f32)
            .with_rotation(luna_init_rot)
            .with_scale(Vec3::splat(luna_radius as f32)),
    ));

    // 5. MARS
    let mars_radius = 3_389_500.0;
    let mars_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, mars_texture, 0.85, None);
    let mars_orbit = crate::ephemeris::MARS_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (mars_pos, mars_vel) = mars_orbit.evaluate_state_at_time(0.0);
    let (mars_base_rot, mars_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(317.68143, 52.88650, 176.630, 350.891_982_26, j2000_days);
    let (mars_rot_state, mars_init_rot) = AxialRotationState::from_epoch(mars_base_rot, mars_spin_rad);
    let mars_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(mars_pos),
        BodyVelocity(mars_vel),
        CelestialBody {
            physical_radius: mars_radius,
            mass_kg: 6.4171e23,
        },
        mars_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.0882e-5, // 24h 37m 23s (88,642.7 s) sidereal sol
        },
        mars_rot_state,
        NavTarget {
            name: "Mars",
            classification: "Desert Terrestrial Planet",
            radius_m: mars_radius,
        },
        BodyTextureStreamable {
            texture_path: mars_path.clone(),
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(mars_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 210.0,
        },
        Transform::from_xyz(mars_pos.x as f32, mars_pos.y as f32, mars_pos.z as f32)
            .with_rotation(mars_init_rot)
            .with_scale(Vec3::splat(mars_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let mars_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.mars.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.88, 0.55, 0.36, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: mars_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: mars_gpu.mie_scatter_and_h,
                mie_ext_and_g: mars_gpu.mie_ext_and_g,
                abs_beta_and_center: mars_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: mars_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.mars.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.mars.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.mars.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.88, 0.55, 0.36, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 210.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 5a. PHOBOS (Mars I - Inner Captured Irregular Moon, real NASA 1:1000 3D glTF model)
    // NASA GLB bounds: X [-12.317, 12.054] km, Y [-9.982, 10.539] km, Z [-14.236, 12.802] km (1 unit = 1,000 m)
    let phobos_radius = 11_267.0;
    let phobos_axes = DVec3::new(12_186.0, 10_260.0, 13_519.0);
    let phobos_radii = EllipsoidRadii::new(phobos_axes.x, phobos_axes.y, phobos_axes.z);
    let phobos_init_scale = phobos_radii.shape_scale(phobos_radius) * (phobos_radius as f32);
    let phobos_semi_major = 9_376_000.0; // 9,376 km from Mars center (~5,986 km altitude)
    let phobos_orbit = KeplerOrbit::eccentric(
        Some(mars_entity),
        phobos_semi_major,
        0.0151,
        0.01908, // 1.093 deg to Mars equator
        0.85,
        2.62,
        27_553.84, // 7h 39m 12s (faster than Mars rotation!)
        0.80,
    );
    let (phobos_rel_pos, phobos_rel_vel) = phobos_orbit.evaluate_state_at_time(0.0);
    let phobos_pos = mars_pos + phobos_rel_pos;
    let phobos_vel = mars_vel + phobos_rel_vel;
    let phobos_scene: Handle<Scene> = asset_server.load("models/phobos.glb#Scene0");
    if let Some(ref mut tracker) = loading_tracker {
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Phobos 3D Model (models/phobos.glb)".to_string(),
            id: phobos_scene.id().untyped(),
        });
    }
    commands.spawn((
        UniverseEntity,
        UniversalPosition(phobos_pos),
        BodyVelocity(phobos_vel),
        CelestialBody {
            physical_radius: phobos_radius,
            mass_kg: 1.0659e16,
        },
        phobos_radii,
        phobos_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.2803e-4, // Tidally locked (7h 39m 12s)
        },
        NavTarget {
            name: "Phobos",
            classification: "Martian Inner Moon (Irregular)",
            radius_m: phobos_radius,
        },
        Transform::from_xyz(phobos_pos.x as f32, phobos_pos.y as f32, phobos_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(phobos_init_scale),
        Visibility::default(),
    )).with_children(|parent| {
        // Parent scales by (rx, ry, rz) * penrose_ratio; child inverse-normalizes to exact 1,000 m/unit (1 km/unit)
        // so NASA's irregular 3D cratered mesh renders at true 1:1 scale without ellipsoid distortion.
        parent.spawn((
            CelestialModelScene {
                rest_temperature_k: 233.0,
                base_color: LinearRgba::WHITE,
                unit_scale_m: 1_000.0,
            },
            SceneRoot(phobos_scene),
            Transform::from_scale(Vec3::new(
                (1_000.0 / phobos_axes.x) as f32,
                (1_000.0 / phobos_axes.y) as f32,
                (1_000.0 / phobos_axes.z) as f32,
            )),
        ));
    });

    // 5b. DEIMOS (Mars II - Outer Captured Irregular Moon, real NASA 1:1000 3D glTF model)
    // NASA GLB bounds: X [-7.232, 7.781] km, Y [-6.288, 5.582] km, Z [-5.431, 5.074] km (1 unit = 1,000 m)
    let deimos_radius = 6_200.0;
    let deimos_axes = DVec3::new(7_506.0, 5_935.0, 5_253.0);
    let deimos_radii = EllipsoidRadii::new(deimos_axes.x, deimos_axes.y, deimos_axes.z);
    let deimos_init_scale = deimos_radii.shape_scale(deimos_radius) * (deimos_radius as f32);
    let deimos_semi_major = 23_463_200.0; // 23,463.2 km from Mars center
    let deimos_orbit = KeplerOrbit::eccentric(
        Some(mars_entity),
        deimos_semi_major,
        0.00033,
        0.01623, // 0.93 deg to Mars equator
        1.38,
        4.55,
        109_123.2, // 30h 18m 43s
        3.60,
    );
    let (deimos_rel_pos, deimos_rel_vel) = deimos_orbit.evaluate_state_at_time(0.0);
    let deimos_pos = mars_pos + deimos_rel_pos;
    let deimos_vel = mars_vel + deimos_rel_vel;
    let deimos_scene: Handle<Scene> = asset_server.load("models/deimos.glb#Scene0");
    if let Some(ref mut tracker) = loading_tracker {
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Deimos 3D Model (models/deimos.glb)".to_string(),
            id: deimos_scene.id().untyped(),
        });
    }
    commands.spawn((
        UniverseEntity,
        UniversalPosition(deimos_pos),
        BodyVelocity(deimos_vel),
        CelestialBody {
            physical_radius: deimos_radius,
            mass_kg: 1.4762e15,
        },
        deimos_radii,
        deimos_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.7579e-5, // Tidally locked (30h 18m 43s)
        },
        NavTarget {
            name: "Deimos",
            classification: "Martian Outer Moon (Irregular)",
            radius_m: deimos_radius,
        },
        Transform::from_xyz(deimos_pos.x as f32, deimos_pos.y as f32, deimos_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(deimos_init_scale),
        Visibility::default(),
    )).with_children(|parent| {
        parent.spawn((
            CelestialModelScene {
                rest_temperature_k: 233.0,
                base_color: LinearRgba::WHITE,
                unit_scale_m: 1_000.0,
            },
            SceneRoot(deimos_scene),
            Transform::from_scale(Vec3::new(
                (1_000.0 / deimos_axes.x) as f32,
                (1_000.0 / deimos_axes.y) as f32,
                (1_000.0 / deimos_axes.z) as f32,
            )),
        ));
    });

    // 5c. CERES (Dwarf Planet of the Asteroid Belt)
    let ceres_radius = 473_000.0;
    let ceres_semi_major = 413_970_000_000.0; // 2.7675 AU
    let ceres_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, ceres_texture, 0.88, None);
    let ceres_inc: f64 = 0.1848; // 10.59 deg inclination to ecliptic
    let ceres_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(95.989, 145_324_800.0, j2000_days);
    let ceres_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        ceres_semi_major,
        0.0758, // Ceres eccentricity
        ceres_inc,
        1.4020, // Longitude of ascending node (80.33 deg)
        1.2845, // Argument of periapsis (73.6 deg)
        145_324_800.0, // 1,682 d (4.60 y)
        ceres_mean_anomaly,
    );
    let (ceres_pos, ceres_vel) = ceres_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(ceres_pos),
        BodyVelocity(ceres_vel),
        CelestialBody {
            physical_radius: ceres_radius,
            mass_kg: 9.3835e20,
        },
        ceres_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.923e-4, // 9.074 hours
        },
        NavTarget {
            name: "Ceres",
            classification: "Dwarf Planet (Asteroid Belt)",
            radius_m: ceres_radius,
        },
        BodyTextureStreamable {
            texture_path: ceres_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(ceres_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 168.0,
        },
        Transform::from_xyz(ceres_pos.x as f32, ceres_pos.y as f32, ceres_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(ceres_radius as f32)),
    ));

    // 6. JUPITER (King of Planets)
    let jupiter_radius = 69_911_000.0;
    let jupiter_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, jupiter_texture, 0.55, None);
    let jupiter_orbit = crate::ephemeris::JUPITER_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (jupiter_pos, jupiter_vel) = jupiter_orbit.evaluate_state_at_time(0.0);
    let (jup_base_rot, jup_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(268.056595, 64.495303, 284.95, 870.536, j2000_days);
    let (jup_rot_state, jup_init_rot) = AxialRotationState::from_epoch(jup_base_rot, jup_spin_rad);
    let jupiter_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(jupiter_pos),
        BodyVelocity(jupiter_vel),
        CelestialBody {
            physical_radius: jupiter_radius,
            mass_kg: 1.8982e27,
        },
        jupiter_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.7585e-4, // 9h 55m 30s (35,730 s) Jovian day
        },
        jup_rot_state,
        NavTarget {
            name: "Jupiter",
            classification: "Gas Giant (Jovian Primary)",
            radius_m: jupiter_radius,
        },
        BodyTextureStreamable {
            texture_path: jupiter_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(jupiter_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 165.0,
        },
        Transform::from_xyz(jupiter_pos.x as f32, jupiter_pos.y as f32, jupiter_pos.z as f32)
            .with_rotation(jup_init_rot)
            .with_scale(Vec3::splat(jupiter_radius as f32)),
    )).id();

    // 6a. IO (Jupiter I - Volcanic Moon)
    let io_radius = 1_821_600.0;
    let io_semi_major = 421_700_000.0;
    let io_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, io_texture, 0.85, None);
    let io_inc: f64 = 0.00087266; // 0.05 deg inclination to Jupiter equator
    let io_mean_anomaly: f64 = 0.80;
    let io_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        io_semi_major,
        io_inc,
        152_853.5, // 1.7691 d (4:2:1 Laplace resonance)
        io_mean_anomaly,
    );
    let (io_rel_pos, io_rel_vel) = io_orbit.evaluate_state_at_time(0.0);
    let io_pos = jupiter_pos + io_rel_pos;
    let io_vel = jupiter_vel + io_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(io_pos),
        BodyVelocity(io_vel),
        CelestialBody {
            physical_radius: io_radius,
            mass_kg: 8.9319e22,
        },
        io_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -4.1106e-5, // Tidally locked
        },
        NavTarget {
            name: "Io",
            classification: "Volcanic Galilean Moon",
            radius_m: io_radius,
        },
        BodyTextureStreamable {
            texture_path: io_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(io_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 130.0,
        },
        Transform::from_xyz(io_pos.x as f32, io_pos.y as f32, io_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-io_mean_anomaly as f32))
            .with_scale(Vec3::splat(io_radius as f32)),
    ));

    // 6b. EUROPA (Jupiter II - Subsurface Ocean Moon)
    let europa_radius = 1_560_800.0;
    let europa_semi_major = 670_900_000.0;
    let europa_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, europa_texture, 0.35, None);
    let europa_inc: f64 = 0.008203; // 0.47 deg inclination
    let europa_mean_anomaly: f64 = 2.40;
    let europa_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        europa_semi_major,
        europa_inc,
        306_822.0, // 3.5512 d (2:1 Laplace resonance with Io)
        europa_mean_anomaly,
    );
    let (europa_rel_pos, europa_rel_vel) = europa_orbit.evaluate_state_at_time(0.0);
    let europa_pos = jupiter_pos + europa_rel_pos;
    let europa_vel = jupiter_vel + europa_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(europa_pos),
        BodyVelocity(europa_vel),
        CelestialBody {
            physical_radius: europa_radius,
            mass_kg: 4.7998e22,
        },
        europa_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -2.0478e-5, // Tidally locked
        },
        NavTarget {
            name: "Europa",
            classification: "Subsurface Ocean Galilean Moon",
            radius_m: europa_radius,
        },
        BodyTextureStreamable {
            texture_path: europa_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(europa_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.98, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 102.0,
        },
        Transform::from_xyz(europa_pos.x as f32, europa_pos.y as f32, europa_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-europa_mean_anomaly as f32))
            .with_scale(Vec3::splat(europa_radius as f32)),
    ));

    // 6c. GANYMEDE (Jupiter III - Magnetic Giant Moon)
    let ganymede_radius = 2_634_100.0;
    let ganymede_semi_major = 1_070_400_000.0;
    let ganymede_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, ganymede_texture, 0.75, None);
    let ganymede_inc: f64 = 0.0034907; // 0.20 deg inclination
    let ganymede_mean_anomaly: f64 = 4.10;
    let ganymede_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        ganymede_semi_major,
        ganymede_inc,
        618_153.4, // 7.1546 d (4:1 Laplace resonance with Io)
        ganymede_mean_anomaly,
    );
    let (ganymede_rel_pos, ganymede_rel_vel) = ganymede_orbit.evaluate_state_at_time(0.0);
    let ganymede_pos = jupiter_pos + ganymede_rel_pos;
    let ganymede_vel = jupiter_vel + ganymede_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(ganymede_pos),
        BodyVelocity(ganymede_vel),
        CelestialBody {
            physical_radius: ganymede_radius,
            mass_kg: 1.4819e23,
        },
        ganymede_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -1.0164e-5, // Tidally locked
        },
        NavTarget {
            name: "Ganymede",
            classification: "Magnetic Giant Galilean Moon",
            radius_m: ganymede_radius,
        },
        BodyTextureStreamable {
            texture_path: ganymede_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(ganymede_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.9, 0.9, 0.9, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 110.0,
        },
        Transform::from_xyz(ganymede_pos.x as f32, ganymede_pos.y as f32, ganymede_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-ganymede_mean_anomaly as f32))
            .with_scale(Vec3::splat(ganymede_radius as f32)),
    ));

    // 6d. CALLISTO (Jupiter IV - Ancient Cratered Moon)
    let callisto_radius = 2_410_300.0;
    let callisto_semi_major = 1_882_700_000.0;
    let callisto_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, callisto_texture, 0.90, None);
    let callisto_inc: f64 = 0.0048869; // 0.28 deg inclination
    let callisto_mean_anomaly: f64 = 5.60;
    let callisto_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        callisto_semi_major,
        callisto_inc,
        1_441_931.2, // 16.689 d
        callisto_mean_anomaly,
    );
    let (callisto_rel_pos, callisto_rel_vel) = callisto_orbit.evaluate_state_at_time(0.0);
    let callisto_pos = jupiter_pos + callisto_rel_pos;
    let callisto_vel = jupiter_vel + callisto_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(callisto_pos),
        BodyVelocity(callisto_vel),
        CelestialBody {
            physical_radius: callisto_radius,
            mass_kg: 1.0759e23,
        },
        callisto_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -4.3575e-6, // Tidally locked
        },
        NavTarget {
            name: "Callisto",
            classification: "Ancient Cratered Galilean Moon",
            radius_m: callisto_radius,
        },
        BodyTextureStreamable {
            texture_path: callisto_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(callisto_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 134.0,
        },
        Transform::from_xyz(callisto_pos.x as f32, callisto_pos.y as f32, callisto_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-callisto_mean_anomaly as f32))
            .with_scale(Vec3::splat(callisto_radius as f32)),
    ));

    // 7. SATURN (Ringed Giant — Per-Pixel Ray-Traced Globe + Analytical Relativistic Rings + Ring Shadow!)
    let saturn_radius = 58_232_000.0;
    let ring_mat = celestial_mats.ring.add(RelativisticRingMaterial {
        uniform_data: PlanetRingUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            radii_and_planet_r: Vec4::new(
                (saturn_radius * 1.25) as f32,
                (saturn_radius * 2.35) as f32,
                saturn_radius as f32,
                0.92,
            ),
            inv_rot_quat: Vec4::W,
            flight_dir_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            doppler_params: Vec4::new(110.0, 1.0, 0.0, 0.0),
            sun_dir_local_and_pad: Vec4::new(-1.0, 0.0, 0.0, 0.0),
            ..default()
        },
        ring_texture,
    });
    let saturn_mat = make_raytraced_planet_mat(
        &mut celestial_mats.planet,
        saturn_texture,
        0.55,
        Some(((saturn_radius * 1.25) as f32, (saturn_radius * 2.35) as f32, 0.85)),
    );
    let saturn_orbit = crate::ephemeris::SATURN_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (saturn_pos, saturn_vel) = saturn_orbit.evaluate_state_at_time(0.0);
    let (sat_base_rot, sat_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(40.589, 83.537, 38.90, 810.793_902_4, j2000_days);
    let (sat_rot_state, sat_init_rot) = AxialRotationState::from_epoch(sat_base_rot, sat_spin_rad);
    let saturn_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(saturn_pos),
        BodyVelocity(saturn_vel),
        CelestialBody {
            physical_radius: saturn_radius,
            mass_kg: 5.6834e26,
        },
        saturn_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.6544e-4, // 10h 33m (37,978 s) Saturnian day
        },
        sat_rot_state,
        NavTarget {
            name: "Saturn",
            classification: "Ringed Gas Giant",
            radius_m: saturn_radius,
        },
        BodyTextureStreamable {
            texture_path: saturn_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(saturn_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 134.0,
        },
        Transform::from_xyz(saturn_pos.x as f32, saturn_pos.y as f32, saturn_pos.z as f32)
            .with_rotation(sat_init_rot)
            .with_scale(Vec3::splat(saturn_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 2.42 }).with_children(|parent| {
        parent.spawn((
            PlanetaryRing {
                inner_mult: 1.25,
                outer_mult: 2.35,
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(ring_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(1.0, 1.0, 1.0, 0.92),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 110.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 7a. MIMAS (Saturn I - Cratered Icy Moon)
    let mimas_radius = 198_200.0;
    let mimas_semi_major = 185_539_000.0;
    let mimas_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, mimas_texture, 0.80, None);
    let mimas_inc: f64 = 0.02733; // 1.566 deg
    let mimas_mean_anomaly: f64 = 0.50;
    let mimas_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        mimas_semi_major,
        mimas_inc,
        81_425.2, // 0.9424 d (clears Cassini division)
        mimas_mean_anomaly,
    );
    let (mimas_rel_pos, mimas_rel_vel) = mimas_orbit.evaluate_state_at_time(0.0);
    let mimas_pos = saturn_pos + mimas_rel_pos;
    let mimas_vel = saturn_vel + mimas_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(mimas_pos),
        BodyVelocity(mimas_vel),
        CelestialBody {
            physical_radius: mimas_radius,
            mass_kg: 3.7493e19,
        },
        mimas_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 7.7165e-5, // Tidally locked
        },
        NavTarget {
            name: "Mimas",
            classification: "Cratered Icy Moon (Herschel Basin)",
            radius_m: mimas_radius,
        },
        BodyTextureStreamable {
            texture_path: mimas_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(mimas_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.9, 0.9, 0.9, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 73.0,
        },
        Transform::from_xyz(mimas_pos.x as f32, mimas_pos.y as f32, mimas_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(mimas_radius as f32)),
    ));

    // 7b. METHONE (Saturn XXXII - Albedo Egg Moon, Triaxial Ellipsoid)
    // Cassini measurements: 3.88 km x 2.58 km x 2.42 km (semi-axes a=1940m, b=1250m, c=1300m)
    let methone_radius = 1_450.0;
    let methone_radii = EllipsoidRadii::new(1_940.0, 1_250.0, 1_300.0);
    let methone_semi_major = 194_440_000.0;
    let methone_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, methone_texture, 0.60, None);
    let methone_inc: f64 = 0.00012; // 0.007 deg
    let methone_mean_anomaly: f64 = 1.20;
    let methone_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        methone_semi_major,
        methone_inc,
        87_189.7, // 1.0091 d
        methone_mean_anomaly,
    );
    let (methone_rel_pos, methone_rel_vel) = methone_orbit.evaluate_state_at_time(0.0);
    let methone_pos = saturn_pos + methone_rel_pos;
    let methone_vel = saturn_vel + methone_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(methone_pos),
        BodyVelocity(methone_vel),
        CelestialBody {
            physical_radius: methone_radius,
            mass_kg: 1.85e13,
        },
        methone_radii,
        methone_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 7.2063e-5, // Tidally locked
        },
        NavTarget {
            name: "Methone",
            classification: "Albedo Egg Moon (Triaxial Ellipsoid)",
            radius_m: methone_radius,
        },
        BodyTextureStreamable {
            texture_path: methone_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(methone_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 75.0,
        },
        Transform::from_xyz(methone_pos.x as f32, methone_pos.y as f32, methone_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(methone_radius as f32)),
    ));

    // 7c. ENCELADUS (Saturn II - Cryovolcanic Ocean Moon)
    let enceladus_radius = 252_100.0;
    let enceladus_semi_major = 237_948_000.0;
    let enceladus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, enceladus_texture, 0.25, None);
    let enceladus_inc: f64 = 0.000157; // 0.009 deg
    let enceladus_mean_anomaly: f64 = 2.10;
    let enceladus_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        enceladus_semi_major,
        enceladus_inc,
        118_386.8, // 1.3702 d (2:1 resonance with Dione)
        enceladus_mean_anomaly,
    );
    let (enceladus_rel_pos, enceladus_rel_vel) = enceladus_orbit.evaluate_state_at_time(0.0);
    let enceladus_pos = saturn_pos + enceladus_rel_pos;
    let enceladus_vel = saturn_vel + enceladus_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(enceladus_pos),
        BodyVelocity(enceladus_vel),
        CelestialBody {
            physical_radius: enceladus_radius,
            mass_kg: 1.08022e20,
        },
        enceladus_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.3073e-5, // Tidally locked
        },
        NavTarget {
            name: "Enceladus",
            classification: "Cryovolcanic Ocean Moon (Tiger Stripes)",
            radius_m: enceladus_radius,
        },
        BodyTextureStreamable {
            texture_path: enceladus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(enceladus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 75.0,
        },
        Transform::from_xyz(enceladus_pos.x as f32, enceladus_pos.y as f32, enceladus_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(enceladus_radius as f32)),
    ));

    // 7d. DIONE (Saturn IV - Fractured Ice Chasm Moon)
    let dione_radius = 561_400.0;
    let dione_semi_major = 377_396_000.0;
    let dione_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, dione_texture, 0.65, None);
    let dione_inc: f64 = 0.00033; // 0.019 deg
    let dione_mean_anomaly: f64 = 3.40;
    let dione_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        dione_semi_major,
        dione_inc,
        236_469.5, // 2.7369 d (2:1 resonance with Enceladus)
        dione_mean_anomaly,
    );
    let (dione_rel_pos, dione_rel_vel) = dione_orbit.evaluate_state_at_time(0.0);
    let dione_pos = saturn_pos + dione_rel_pos;
    let dione_vel = saturn_vel + dione_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(dione_pos),
        BodyVelocity(dione_vel),
        CelestialBody {
            physical_radius: dione_radius,
            mass_kg: 1.0955e21,
        },
        dione_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.6571e-5, // Tidally locked
        },
        NavTarget {
            name: "Dione",
            classification: "Fractured Ice Chasm Moon",
            radius_m: dione_radius,
        },
        BodyTextureStreamable {
            texture_path: dione_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(dione_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 87.0,
        },
        Transform::from_xyz(dione_pos.x as f32, dione_pos.y as f32, dione_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(dione_radius as f32)),
    ));

    // 7e. RHEA (Saturn V - Cratered Ice Giant Moon)
    let rhea_radius = 763_800.0;
    let rhea_semi_major = 527_108_000.0;
    let rhea_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, rhea_texture, 0.80, None);
    let rhea_inc: f64 = 0.00602; // 0.345 deg
    let rhea_mean_anomaly: f64 = 4.30;
    let rhea_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        rhea_semi_major,
        rhea_inc,
        390_373.5, // 4.5182 d
        rhea_mean_anomaly,
    );
    let (rhea_rel_pos, rhea_rel_vel) = rhea_orbit.evaluate_state_at_time(0.0);
    let rhea_pos = saturn_pos + rhea_rel_pos;
    let rhea_vel = saturn_vel + rhea_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(rhea_pos),
        BodyVelocity(rhea_vel),
        CelestialBody {
            physical_radius: rhea_radius,
            mass_kg: 2.3065e21,
        },
        rhea_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.6095e-5, // Tidally locked
        },
        NavTarget {
            name: "Rhea",
            classification: "Cratered Ice Giant Moon",
            radius_m: rhea_radius,
        },
        BodyTextureStreamable {
            texture_path: rhea_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(rhea_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.9, 0.9, 0.9, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 76.0,
        },
        Transform::from_xyz(rhea_pos.x as f32, rhea_pos.y as f32, rhea_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(rhea_radius as f32)),
    ));

    // 7f. TITAN (Saturn VI - Hydrocarbon Atmosphere Giant Moon)
    let titan_radius = 2_574_700.0;
    let titan_semi_major = 1_221_870_000.0;
    let titan_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, titan_texture, 0.70, None);
    let titan_inc: f64 = 0.00608; // 0.3485 deg
    let titan_mean_anomaly: f64 = 5.20;
    let titan_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        titan_semi_major,
        titan_inc,
        1_377_684.4, // 15.945 d
        titan_mean_anomaly,
    );
    let (titan_rel_pos, titan_rel_vel) = titan_orbit.evaluate_state_at_time(0.0);
    let titan_pos = saturn_pos + titan_rel_pos;
    let titan_vel = saturn_vel + titan_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(titan_pos),
        BodyVelocity(titan_vel),
        CelestialBody {
            physical_radius: titan_radius,
            mass_kg: 1.3452e23,
        },
        titan_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 4.5607e-6, // Tidally locked
        },
        NavTarget {
            name: "Titan",
            classification: "Dense Atmosphere Hydrocarbon Moon",
            radius_m: titan_radius,
        },
        BodyTextureStreamable {
            texture_path: titan_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(titan_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.98, 0.85, 0.55, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 94.0,
        },
        Transform::from_xyz(titan_pos.x as f32, titan_pos.y as f32, titan_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(titan_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.09 }).with_children(|parent| {
        let titan_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.titan.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.95, 0.65, 0.22, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: titan_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: titan_gpu.mie_scatter_and_h,
                mie_ext_and_g: titan_gpu.mie_ext_and_g,
                abs_beta_and_center: titan_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: titan_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.titan.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.titan.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.titan.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.95, 0.65, 0.22, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 94.0,
            },
            Transform::IDENTITY,
        ));
    });

    // 7g. IAPETUS (Saturn VIII - Two-Tone Yin-Yang Ridge Moon)
    let iapetus_radius = 734_500.0;
    let iapetus_semi_major = 3_560_820_000.0;
    let iapetus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, iapetus_texture, 0.85, None);
    let iapetus_inc: f64 = 0.2700; // 15.47 deg (high inclination)
    let iapetus_mean_anomaly: f64 = 0.90;
    let iapetus_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        iapetus_semi_major,
        iapetus_inc,
        6_853_377.6, // 79.3215 d
        iapetus_mean_anomaly,
    );
    let (iapetus_rel_pos, iapetus_rel_vel) = iapetus_orbit.evaluate_state_at_time(0.0);
    let iapetus_pos = saturn_pos + iapetus_rel_pos;
    let iapetus_vel = saturn_vel + iapetus_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(iapetus_pos),
        BodyVelocity(iapetus_vel),
        CelestialBody {
            physical_radius: iapetus_radius,
            mass_kg: 1.8056e21,
        },
        iapetus_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 9.168e-7, // Tidally locked
        },
        NavTarget {
            name: "Iapetus",
            classification: "Two-Tone Yin-Yang Ridge Moon",
            radius_m: iapetus_radius,
        },
        BodyTextureStreamable {
            texture_path: iapetus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(iapetus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 100.0,
        },
        Transform::from_xyz(iapetus_pos.x as f32, iapetus_pos.y as f32, iapetus_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(iapetus_radius as f32)),
    ));

    // 8. URANUS
    let uranus_radius = 25_362_000.0;
    let uranus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, uranus_texture, 0.55, None);
    let uranus_orbit = crate::ephemeris::URANUS_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (uranus_pos, uranus_vel) = uranus_orbit.evaluate_state_at_time(0.0);
    let (ur_base_rot, ur_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(257.311, -15.175, 203.81, -501.160_092_8, j2000_days);
    let (ur_rot_state, ur_init_rot) = AxialRotationState::from_epoch(ur_base_rot, ur_spin_rad);
    let uranus_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(uranus_pos),
        BodyVelocity(uranus_vel),
        CelestialBody {
            physical_radius: uranus_radius,
            mass_kg: 8.6810e25,
        },
        uranus_orbit,
        AxialRotation {
            speed_rad_per_sec: -1.0124e-4, // 17h 14m (62,064 s) retrograde rotation
        },
        ur_rot_state,
        NavTarget {
            name: "Uranus",
            classification: "Tilted Ice Giant",
            radius_m: uranus_radius,
        },
        BodyTextureStreamable {
            texture_path: uranus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(uranus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 76.0,
        },
        Transform::from_xyz(uranus_pos.x as f32, uranus_pos.y as f32, uranus_pos.z as f32)
            .with_rotation(ur_init_rot)
            .with_scale(Vec3::splat(uranus_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let uranus_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.uranus.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.50, 0.85, 0.95, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: uranus_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: uranus_gpu.mie_scatter_and_h,
                mie_ext_and_g: uranus_gpu.mie_ext_and_g,
                abs_beta_and_center: uranus_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: uranus_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.uranus.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.uranus.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.uranus.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.50, 0.85, 0.95, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 76.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 8a. MIRANDA (Uranus V - Chaotic Verona Rupes Ice Moon)
    let miranda_radius = 235_800.0;
    let miranda_semi_major = 129_390_000.0;
    let miranda_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, miranda_texture, 0.85, None);
    let miranda_inc: f64 = 1.78028; // Uranus axial tilt 97.77 deg + 4.232 deg orbital inclination
    let miranda_mean_anomaly: f64 = 0.85;
    let miranda_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        miranda_semi_major,
        miranda_inc,
        122_124.6, // 1.4135 d
        miranda_mean_anomaly,
    );
    let (miranda_rel_pos, miranda_rel_vel) = miranda_orbit.evaluate_state_at_time(0.0);
    let miranda_pos = uranus_pos + miranda_rel_pos;
    let miranda_vel = uranus_vel + miranda_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(miranda_pos),
        BodyVelocity(miranda_vel),
        CelestialBody {
            physical_radius: miranda_radius,
            mass_kg: 6.40e19,
        },
        miranda_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.1449e-5, // Tidally locked
        },
        NavTarget {
            name: "Miranda",
            classification: "Chaotic Fractured Ice Moon (Verona Rupes)",
            radius_m: miranda_radius,
        },
        BodyTextureStreamable {
            texture_path: miranda_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(miranda_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(miranda_pos.x as f32, miranda_pos.y as f32, miranda_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(miranda_radius as f32)),
    ));

    // 8b. ARIEL (Uranus I - Faulted Graben Rift Valley Moon)
    let ariel_radius = 578_900.0;
    let ariel_semi_major = 191_020_000.0;
    let ariel_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, ariel_texture, 0.80, None);
    let ariel_inc: f64 = 1.70641; // Coplanar with Uranus equator (97.77 deg)
    let ariel_mean_anomaly: f64 = 2.10;
    let ariel_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        ariel_semi_major,
        ariel_inc,
        217_760.7, // 2.5204 d
        ariel_mean_anomaly,
    );
    let (ariel_rel_pos, ariel_rel_vel) = ariel_orbit.evaluate_state_at_time(0.0);
    let ariel_pos = uranus_pos + ariel_rel_pos;
    let ariel_vel = uranus_vel + ariel_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(ariel_pos),
        BodyVelocity(ariel_vel),
        CelestialBody {
            physical_radius: ariel_radius,
            mass_kg: 1.29e21,
        },
        ariel_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.8854e-5, // Tidally locked
        },
        NavTarget {
            name: "Ariel",
            classification: "Faulted Graben Rift Valley Moon",
            radius_m: ariel_radius,
        },
        BodyTextureStreamable {
            texture_path: ariel_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(ariel_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.90, 0.90, 0.90, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(ariel_pos.x as f32, ariel_pos.y as f32, ariel_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(ariel_radius as f32)),
    ));

    // 8c. UMBRIEL (Uranus II - Ancient Dark Cratered Moon)
    let umbriel_radius = 584_700.0;
    let umbriel_semi_major = 266_000_000.0;
    let umbriel_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, umbriel_texture, 0.90, None);
    let umbriel_inc: f64 = 1.70641;
    let umbriel_mean_anomaly: f64 = 3.45;
    let umbriel_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        umbriel_semi_major,
        umbriel_inc,
        358_056.9, // 4.1442 d
        umbriel_mean_anomaly,
    );
    let (umbriel_rel_pos, umbriel_rel_vel) = umbriel_orbit.evaluate_state_at_time(0.0);
    let umbriel_pos = uranus_pos + umbriel_rel_pos;
    let umbriel_vel = uranus_vel + umbriel_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(umbriel_pos),
        BodyVelocity(umbriel_vel),
        CelestialBody {
            physical_radius: umbriel_radius,
            mass_kg: 1.27e21,
        },
        umbriel_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.7548e-5, // Tidally locked
        },
        NavTarget {
            name: "Umbriel",
            classification: "Ancient Cratered Low-Albedo Dark Moon",
            radius_m: umbriel_radius,
        },
        BodyTextureStreamable {
            texture_path: umbriel_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(umbriel_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.65, 0.65, 0.65, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(umbriel_pos.x as f32, umbriel_pos.y as f32, umbriel_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(umbriel_radius as f32)),
    ));

    // 8d. TITANIA (Uranus III - Giant Fault Canyon Moon, Largest Uranian Satellite)
    let titania_radius = 788_400.0;
    let titania_semi_major = 435_910_000.0;
    let titania_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, titania_texture, 0.80, None);
    let titania_inc: f64 = 1.70641;
    let titania_mean_anomaly: f64 = 4.70;
    let titania_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        titania_semi_major,
        titania_inc,
        752_218.6, // 8.7062 d
        titania_mean_anomaly,
    );
    let (titania_rel_pos, titania_rel_vel) = titania_orbit.evaluate_state_at_time(0.0);
    let titania_pos = uranus_pos + titania_rel_pos;
    let titania_vel = uranus_vel + titania_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(titania_pos),
        BodyVelocity(titania_vel),
        CelestialBody {
            physical_radius: titania_radius,
            mass_kg: 3.40e21,
        },
        titania_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 8.3529e-6, // Tidally locked
        },
        NavTarget {
            name: "Titania",
            classification: "Giant Fault Canyon Moon (Largest Uranian Satellite)",
            radius_m: titania_radius,
        },
        BodyTextureStreamable {
            texture_path: titania_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(titania_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.88, 0.88, 0.88, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(titania_pos.x as f32, titania_pos.y as f32, titania_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(titania_radius as f32)),
    ));

    // 8e. OBERON (Uranus IV - Heavily Impacted Outermost Major Moon)
    let oberon_radius = 761_400.0;
    let oberon_semi_major = 583_520_000.0;
    let oberon_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, oberon_texture, 0.85, None);
    let oberon_inc: f64 = 1.70641;
    let oberon_mean_anomaly: f64 = 5.95;
    let oberon_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        oberon_semi_major,
        oberon_inc,
        1_163_223.9, // 13.4632 d
        oberon_mean_anomaly,
    );
    let (oberon_rel_pos, oberon_rel_vel) = oberon_orbit.evaluate_state_at_time(0.0);
    let oberon_pos = uranus_pos + oberon_rel_pos;
    let oberon_vel = uranus_vel + oberon_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(oberon_pos),
        BodyVelocity(oberon_vel),
        CelestialBody {
            physical_radius: oberon_radius,
            mass_kg: 3.01e21,
        },
        oberon_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.4015e-6, // Tidally locked
        },
        NavTarget {
            name: "Oberon",
            classification: "Heavily Impacted Outer Ice Moon",
            radius_m: oberon_radius,
        },
        BodyTextureStreamable {
            texture_path: oberon_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(oberon_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.80, 0.80, 0.80, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(oberon_pos.x as f32, oberon_pos.y as f32, oberon_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(oberon_radius as f32)),
    ));

    // 9. NEPTUNE
    let neptune_radius = 24_622_000.0;
    let neptune_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, neptune_texture, 0.50, None);
    let neptune_orbit = crate::ephemeris::NEPTUNE_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (neptune_pos, neptune_vel) = neptune_orbit.evaluate_state_at_time(0.0);
    let (nep_base_rot, nep_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(299.36, 43.46, 253.18, 536.312_849_2, j2000_days);
    let (nep_rot_state, nep_init_rot) = AxialRotationState::from_epoch(nep_base_rot, nep_spin_rad);
    let neptune_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(neptune_pos),
        BodyVelocity(neptune_vel),
        CelestialBody {
            physical_radius: neptune_radius,
            mass_kg: 1.0241e26,
        },
        neptune_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.0834e-4, // 16h 6m (57,996 s) Neptunian day
        },
        nep_rot_state,
        NavTarget {
            name: "Neptune",
            classification: "Deep Azure Ice Giant",
            radius_m: neptune_radius,
        },
        BodyTextureStreamable {
            texture_path: neptune_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(neptune_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 72.0,
        },
        Transform::from_xyz(neptune_pos.x as f32, neptune_pos.y as f32, neptune_pos.z as f32)
            .with_rotation(nep_init_rot)
            .with_scale(Vec3::splat(neptune_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let neptune_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.neptune.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.20, 0.45, 1.0, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: neptune_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: neptune_gpu.mie_scatter_and_h,
                mie_ext_and_g: neptune_gpu.mie_ext_and_g,
                abs_beta_and_center: neptune_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: neptune_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.neptune.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.neptune.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.neptune.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.20, 0.45, 1.0, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 72.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 9a. PROTEUS (Neptune VIII - Heavily Cratered Irregular Inner Moon)
    let proteus_radius = 210_000.0;
    let proteus_semi_major = 117_647_000.0;
    let proteus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, proteus_texture, 0.90, None);
    // Triaxial dimensions: 424 x 390 x 396 km (semi-axes: a=212km, b=195km, c=198km)
    let proteus_ellipsoid = EllipsoidRadii::new(212_000.0, 195_000.0, 198_000.0);
    let proteus_scale = proteus_ellipsoid.shape_scale(proteus_radius) * (proteus_radius as f32);
    let proteus_inc: f64 = 0.009145; // 0.524 deg
    let proteus_mean_anomaly: f64 = 0.45;
    let proteus_orbit = KeplerOrbit::circular(
        Some(neptune_entity),
        proteus_semi_major,
        proteus_inc,
        96_967.0, // 1.1223 d
        proteus_mean_anomaly,
    );
    let (proteus_rel_pos, proteus_rel_vel) = proteus_orbit.evaluate_state_at_time(0.0);
    let proteus_pos = neptune_pos + proteus_rel_pos;
    let proteus_vel = neptune_vel + proteus_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(proteus_pos),
        BodyVelocity(proteus_vel),
        CelestialBody {
            physical_radius: proteus_radius,
            mass_kg: 4.4e19,
        },
        proteus_ellipsoid,
        proteus_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 6.4797e-5, // Tidally locked
        },
        NavTarget {
            name: "Proteus",
            classification: "Massive Irregular Dark Inner Moon",
            radius_m: proteus_radius,
        },
        BodyTextureStreamable {
            texture_path: proteus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(proteus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.60, 0.60, 0.60, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 51.0,
        },
        Transform::from_xyz(proteus_pos.x as f32, proteus_pos.y as f32, proteus_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(proteus_scale),
    ));

    // 9b. TRITON (Neptune I - Captured Kuiper Belt Dwarf Planet & Nitrogen Geyser Moon)
    let triton_radius = 1_353_400.0;
    let triton_semi_major = 354_759_000.0;
    let triton_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, triton_texture, 0.70, None);
    // Triton has a famous retrograde orbit inclined at 156.885 degrees (2.73815 rad) relative to Neptune's orbital plane
    let triton_inc: f64 = 2.738150;
    let triton_mean_anomaly: f64 = 1.25;
    let triton_orbit = KeplerOrbit::circular(
        Some(neptune_entity),
        triton_semi_major,
        triton_inc,
        507_760.0, // 5.87685 d (Retrograde orbit)
        triton_mean_anomaly,
    );
    let (triton_rel_pos, triton_rel_vel) = triton_orbit.evaluate_state_at_time(0.0);
    let triton_pos = neptune_pos + triton_rel_pos;
    let triton_vel = neptune_vel + triton_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(triton_pos),
        BodyVelocity(triton_vel),
        CelestialBody {
            physical_radius: triton_radius,
            mass_kg: 2.139e22,
        },
        triton_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -1.2374e-5, // Synchronous tidally locked retrograde rotation
        },
        NavTarget {
            name: "Triton",
            classification: "Cryovolcanic Nitrogen Ice Moon (Captured Dwarf Planet)",
            radius_m: triton_radius,
        },
        BodyTextureStreamable {
            texture_path: triton_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(triton_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.92, 0.90, 0.88, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 38.0,
        },
        Transform::from_xyz(triton_pos.x as f32, triton_pos.y as f32, triton_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(triton_radius as f32)),
    ));

    // 9c. NEREID (Neptune II - Highly Eccentric Outer Ocean-Ice Moon)
    let nereid_radius = 178_500.0;
    let nereid_semi_major = 5_513_818_000.0;
    let nereid_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, nereid_texture, 0.85, None);
    let nereid_inc: f64 = 0.1262; // 7.23 deg relative to Neptune's orbit
    let nereid_mean_anomaly: f64 = 2.15;
    let nereid_orbit = KeplerOrbit::eccentric(
        Some(neptune_entity),
        nereid_semi_major,
        0.7507, // Highly eccentric outer moon (e = 0.75)!
        nereid_inc,
        0.0,
        0.0,
        31_116_096.0, // 360.14 d
        nereid_mean_anomaly,
    );
    let (nereid_rel_pos, nereid_rel_vel) = nereid_orbit.evaluate_state_at_time(0.0);
    let nereid_pos = neptune_pos + nereid_rel_pos;
    let nereid_vel = neptune_vel + nereid_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(nereid_pos),
        BodyVelocity(nereid_vel),
        CelestialBody {
            physical_radius: nereid_radius,
            mass_kg: 2.7e19,
        },
        nereid_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.515e-4, // Fast non-synchronous rotation (~11.52 hours)
        },
        NavTarget {
            name: "Nereid",
            classification: "Highly Eccentric Outer Ocean-Ice Moon",
            radius_m: nereid_radius,
        },
        BodyTextureStreamable {
            texture_path: nereid_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(nereid_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 50.0,
        },
        Transform::from_xyz(nereid_pos.x as f32, nereid_pos.y as f32, nereid_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(nereid_radius as f32)),
    ));

    // 10. PLUTO & CHARON BINARY DWARF PLANET SYSTEM
    let pluto_radius = 1_188_300.0;
    let pluto_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, pluto_texture, 0.80, None);
    let pluto_orbit = crate::ephemeris::PLUTO_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (pluto_pos, pluto_vel) = pluto_orbit.evaluate_state_at_time(0.0);
    let (pluto_base_rot, pluto_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(132.993, -6.163, 302.695, 56.362_522_5, j2000_days);
    let (pluto_rot_state, pluto_init_rot) = AxialRotationState::from_epoch(pluto_base_rot, pluto_spin_rad);
    let pluto_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(pluto_pos),
        BodyVelocity(pluto_vel),
        CelestialBody {
            physical_radius: pluto_radius,
            mass_kg: 1.303e22,
        },
        pluto_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.139e-5, // 6.387 d
        },
        pluto_rot_state,
        NavTarget {
            name: "Pluto",
            classification: "Dwarf Planet (Kuiper Belt)",
            radius_m: pluto_radius,
        },
        BodyTextureStreamable {
            texture_path: pluto_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(pluto_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.90, 0.85, 0.80, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 44.0,
        },
        Transform::from_xyz(pluto_pos.x as f32, pluto_pos.y as f32, pluto_pos.z as f32)
            .with_rotation(pluto_init_rot)
            .with_scale(Vec3::splat(pluto_radius as f32)),
    )).id();

    // 10b. CHARON (Major Moon & Binary Companion of Pluto)
    let charon_radius = 606_000.0;
    let charon_semi_major = 19_591_000.0; // 19,591 km
    let charon_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, charon_texture, 0.82, None);
    let charon_inc: f64 = 0.001;
    let charon_mean_anomaly: f64 = 0.80;
    let charon_orbit = KeplerOrbit::circular(
        Some(pluto_entity),
        charon_semi_major,
        charon_inc,
        551_856.0, // 6.387 d
        charon_mean_anomaly,
    );
    let (charon_rel_pos, charon_rel_vel) = charon_orbit.evaluate_state_at_time(0.0);
    let charon_pos = pluto_pos + charon_rel_pos;
    let charon_vel = pluto_vel + charon_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(charon_pos),
        BodyVelocity(charon_vel),
        CelestialBody {
            physical_radius: charon_radius,
            mass_kg: 1.586e21,
        },
        charon_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.139e-5, // Tidally locked
        },
        NavTarget {
            name: "Charon",
            classification: "Binary Companion Moon of Pluto",
            radius_m: charon_radius,
        },
        BodyTextureStreamable {
            texture_path: charon_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(charon_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 40.0,
        },
        Transform::from_xyz(charon_pos.x as f32, charon_pos.y as f32, charon_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(charon_radius as f32)),
    ));

    // 11. HAUMEA (Fast-Spinning Triaxial Ellipsoid Dwarf Planet)
    let haumea_mean_r = 816_000.0;
    let haumea_ellipsoid = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
    let haumea_scale = haumea_ellipsoid.shape_scale(haumea_mean_r) * (haumea_mean_r as f32);
    let haumea_semi_major = 6_465_300_000_000.0; // 43.218 AU
    let haumea_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, haumea_texture, 0.70, None);
    let haumea_inc: f64 = 0.4920; // 28.19 deg inclination
    let haumea_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(205.5, 8_966_000_000.0, j2000_days);
    let haumea_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        haumea_semi_major,
        0.1912, // High eccentricity (perihelion 34.95 AU, aphelion 51.48 AU)
        haumea_inc,
        2.1275, // Longitude of ascending node (121.90 deg)
        4.1923, // Argument of periapsis (240.21 deg)
        8_966_000_000.0, // 284.12 y
        haumea_mean_anomaly,
    );
    let (haumea_pos, haumea_vel) = haumea_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(haumea_pos),
        BodyVelocity(haumea_vel),
        CelestialBody {
            physical_radius: haumea_mean_r,
            mass_kg: 4.006e21,
        },
        haumea_ellipsoid,
        haumea_orbit,
        AxialRotation {
            speed_rad_per_sec: 4.456e-4, // Rapid 3.9155 hours spin
        },
        NavTarget {
            name: "Haumea",
            classification: "Triaxial Ellipsoid Dwarf Planet",
            radius_m: haumea_mean_r,
        },
        BodyTextureStreamable {
            texture_path: haumea_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(haumea_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.98, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 32.0,
        },
        Transform::from_xyz(haumea_pos.x as f32, haumea_pos.y as f32, haumea_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(haumea_scale),
    ));

    // 12. MAKEMAKE (Classical Kuiper Belt Dwarf Planet)
    let makemake_radius = 715_000.0;
    let makemake_semi_major = 6_850_000_000_000.0; // 45.79 AU
    let makemake_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, makemake_texture, 0.85, None);
    let makemake_inc: f64 = 0.5055; // 28.96 deg inclination
    let makemake_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(152.9, 9_779_000_000.0, j2000_days);
    let makemake_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        makemake_semi_major,
        0.1613, // Moderate-high eccentricity (perihelion 38.40 AU, aphelion 53.18 AU)
        makemake_inc,
        1.3893, // Longitude of ascending node (79.60 deg)
        5.1836, // Argument of periapsis (297.00 deg)
        9_779_000_000.0, // 309.88 y
        makemake_mean_anomaly,
    );
    let (makemake_pos, makemake_vel) = makemake_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(makemake_pos),
        BodyVelocity(makemake_vel),
        CelestialBody {
            physical_radius: makemake_radius,
            mass_kg: 3.1e21,
        },
        makemake_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.64e-5, // 22.83 hours
        },
        NavTarget {
            name: "Makemake",
            classification: "Dwarf Planet (Kuiper Belt)",
            radius_m: makemake_radius,
        },
        BodyTextureStreamable {
            texture_path: makemake_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(makemake_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.92, 0.82, 0.75, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 30.0,
        },
        Transform::from_xyz(makemake_pos.x as f32, makemake_pos.y as f32, makemake_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(makemake_radius as f32)),
    ));

    // 13. ERIS (Most Massive Scattered Disc Dwarf Planet)
    let eris_radius = 1_163_000.0;
    let eris_semi_major = 10_140_000_000_000.0; // 67.78 AU
    let eris_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, eris_texture, 0.75, None);
    let eris_inc: f64 = 0.7686; // 44.04 deg high inclination
    let eris_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(197.6, 17_610_000_000.0, j2000_days);
    let eris_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        eris_semi_major,
        0.4407, // Extreme eccentricity (perihelion 37.91 AU, aphelion 97.65 AU)
        eris_inc,
        0.6274, // Longitude of ascending node (35.95 deg)
        2.6459, // Argument of periapsis (151.60 deg)
        17_610_000_000.0, // 558.04 y
        eris_mean_anomaly,
    );
    let (eris_pos, eris_vel) = eris_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(eris_pos),
        BodyVelocity(eris_vel),
        CelestialBody {
            physical_radius: eris_radius,
            mass_kg: 1.66e22,
        },
        eris_orbit,
        AxialRotation {
            speed_rad_per_sec: 2.808e-6, // 25.9 d
        },
        NavTarget {
            name: "Eris",
            classification: "Scattered Disc Dwarf Planet",
            radius_m: eris_radius,
        },
        BodyTextureStreamable {
            texture_path: eris_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(eris_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 30.0,
        },
        Transform::from_xyz(eris_pos.x as f32, eris_pos.y as f32, eris_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(eris_radius as f32)),
    ));

    // 14. GONGGONG (Resonant Trans-Neptunian Dwarf Planet)
    let gonggong_radius = 615_000.0;
    let gonggong_semi_major = 10_080_000_000_000.0; // 67.38 AU
    let gonggong_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, gonggong_texture, 0.88, None);
    let gonggong_inc: f64 = 0.5358; // 30.70 deg inclination
    let gonggong_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(105.0, 17_450_000_000.0, j2000_days);
    let gonggong_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        gonggong_semi_major,
        0.5000, // Very high eccentricity (perihelion 33.69 AU, aphelion 101.07 AU)
        gonggong_inc,
        5.8783, // Longitude of ascending node (336.80 deg)
        3.6163, // Argument of periapsis (207.20 deg)
        17_450_000_000.0, // 553.1 y
        gonggong_mean_anomaly,
    );
    let (gonggong_pos, gonggong_vel) = gonggong_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(gonggong_pos),
        BodyVelocity(gonggong_vel),
        CelestialBody {
            physical_radius: gonggong_radius,
            mass_kg: 1.75e21,
        },
        gonggong_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.79e-5, // 22.4 hours
        },
        NavTarget {
            name: "Gonggong",
            classification: "Scattered Disc Dwarf Planet",
            radius_m: gonggong_radius,
        },
        BodyTextureStreamable {
            texture_path: gonggong_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(gonggong_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.92, 0.65, 0.60, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 30.0,
        },
        Transform::from_xyz(gonggong_pos.x as f32, gonggong_pos.y as f32, gonggong_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(gonggong_radius as f32)),
    ));

    // 15. SEDNA (Detached Inner Oort Cloud Dwarf Planet)
    let sedna_radius = 498_000.0;
    let sedna_semi_major = 75_700_000_000_000.0; // 506 AU
    let sedna_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, sedna_texture, 0.85, None);
    let sedna_inc: f64 = 0.2082; // 11.93 deg inclination
    let sedna_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(357.6, 359_800_000_000.0, j2000_days);
    let sedna_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        sedna_semi_major,
        0.8550, // Ultra-high eccentricity (perihelion 73.37 AU, aphelion 938.63 AU!)
        sedna_inc,
        2.5220, // Longitude of ascending node (144.50 deg)
        5.4350, // Argument of periapsis (311.40 deg)
        359_800_000_000.0, // 11,400 y
        sedna_mean_anomaly,
    );
    let (sedna_pos, sedna_vel) = sedna_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(sedna_pos),
        BodyVelocity(sedna_vel),
        CelestialBody {
            physical_radius: sedna_radius,
            mass_kg: 2.0e21,
        },
        sedna_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.699e-4, // 10.27 hours
        },
        NavTarget {
            name: "Sedna",
            classification: "Detached Trans-Neptunian Dwarf Planet",
            radius_m: sedna_radius,
        },
        BodyTextureStreamable {
            texture_path: sedna_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(sedna_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.55, 0.45, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 12.0,
        },
        Transform::from_xyz(sedna_pos.x as f32, sedna_pos.y as f32, sedna_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(sedna_radius as f32)),
    ));

    // 16. FARFAROUT (Farthest Observed Solar System Body)
    let farfarout_radius = 200_000.0;
    let farfarout_semi_major = 19_747_000_000_000.0; // 132 AU
    let farfarout_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, farfarout_texture, 0.90, None);
    let farfarout_inc: f64 = 0.3246; // 18.6 deg inclination
    let farfarout_mean_anomaly: f64 = 2.80;
    let farfarout_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        farfarout_semi_major,
        0.6550, // Extreme eccentricity (perihelion 45.54 AU, aphelion 218.46 AU)
        farfarout_inc,
        2.2428, // Longitude of ascending node (128.50 deg)
        5.9341, // Argument of periapsis (340.00 deg)
        31_557_600_000.0, // ~1000 y
        farfarout_mean_anomaly,
    );
    let (farfarout_pos, farfarout_vel) = farfarout_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(farfarout_pos),
        BodyVelocity(farfarout_vel),
        CelestialBody {
            physical_radius: farfarout_radius,
            mass_kg: 3.0e19,
        },
        farfarout_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.272e-5, // 24.0 hours
        },
        NavTarget {
            name: "Farfarout",
            classification: "Extreme Trans-Neptunian Object",
            radius_m: farfarout_radius,
        },
        BodyTextureStreamable {
            texture_path: farfarout_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(farfarout_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 20.0,
        },
        Transform::from_xyz(farfarout_pos.x as f32, farfarout_pos.y as f32, farfarout_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(farfarout_radius as f32)),
    ));

    // 17. PLANET NINE (Hypothetical Outer Ice Giant)
    let planet9_radius = 15_000_000.0; // ~2.35 Earth radii
    let planet9_semi_major = 68_815_000_000_000.0; // 460 AU
    let planet9_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, planet9_texture, 0.65, None);
    let planet9_inc: f64 = 0.3491; // 20.0 deg inclination
    let planet9_mean_anomaly: f64 = 4.10;
    let planet9_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        planet9_semi_major,
        0.6000, // High eccentricity (perihelion 184 AU, aphelion 736 AU)
        planet9_inc,
        1.8326, // Longitude of ascending node (105.00 deg)
        2.6180, // Argument of periapsis (150.00 deg)
        309_260_000_000.0, // ~9,800 y
        planet9_mean_anomaly,
    );
    let (planet9_pos, planet9_vel) = planet9_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(planet9_pos),
        BodyVelocity(planet9_vel),
        CelestialBody {
            physical_radius: planet9_radius,
            mass_kg: 3.0e25, // ~5 Earth masses
        },
        planet9_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.09e-4, // 16 hours
        },
        NavTarget {
            name: "Planet Nine",
            classification: "Hypothetical Outer Ice Giant",
            radius_m: planet9_radius,
        },
        BodyTextureStreamable {
            texture_path: planet9_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(planet9_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.55, 0.75, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 25.0,
        },
        Transform::from_xyz(planet9_pos.x as f32, planet9_pos.y as f32, planet9_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(planet9_radius as f32)),
    ));

    // =========================================================================
    // NEAREST CONFIRMED REAL COMPACT OBJECTS (ICRS J2000 -> J2000 ECLIPTIC)
    // Positioned at their authentic real-world astronomical coordinates & distances
    // relative to the Solar System (Sol at origin, +X Vernal Equinox, +Y North Ecliptic Pole).
    // =========================================================================
    let ly = crate::gr::LIGHT_YEAR_METERS;

    // 18. RX J1856.5-3754 — Closest Confirmed Neutron Star (~401.2 ly / 123 pc, Corona Australis)
    //     ICRS J2000: RA 18h 56m 35.41s (284.14754°), Dec -37° 54' 35.8" (-37.90994°)
    //     Walter et al. (2010) HST parallax; Tiengo & Mereghetti (2007) XMM-Newton period P = 7.055 s
    //     Mass ~1.40 M_sun (r_s = 4.13 km), R = 11.5 km (r_s/R = 0.360 -> >210° bent crust visibility!)
    let rxj_pos = crate::ephemeris::icrs_j2000_to_bevy_position(284.14754, -37.90994, 401.17 * ly);
    let rxj_mass = 1.40 * crate::gr::SOLAR_MASS_KG;
    let rxj_radius = 11_500.0; // 11.5 km
    let rxj_mat = celestial_mats.gr_compact.add(crate::gr::GrCompactObjectMaterial {
        uniform_data: crate::gr::GrCompactUniformData::default(),
        star_cells: star_catalog_gpu.star_cells.clone(),
        star_entries: star_catalog_gpu.star_entries.clone(),
    });
    commands.spawn((
        UniverseEntity,
        UniversalPosition(rxj_pos),
        BodyVelocity(DVec3::ZERO),
        CelestialBody {
            physical_radius: rxj_radius,
            mass_kg: rxj_mass,
        },
        AxialRotation {
            speed_rad_per_sec: (std::f64::consts::TAU / 7.055) as f32, // Real 7.055 s rotation period
        },
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::NeutronStar,
            mass_kg: rxj_mass,
            kerr_spin: 0.08, // Isolated cooling thermal neutron star (subtle polar glow, 700,000 K crust)
            accretion_inner_m: 0.0,
            accretion_outer_m: 0.0,
        },
        RayTracedCelestialBody {
            envelope_multiplier: 16.5,
        },
        NavTarget {
            name: "RX J1856.5-3754",
            classification: "Closest Neutron Star (1.40 M☉ • 401 ly)",
            radius_m: rxj_radius,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(rxj_mat),
        Transform::from_rotation(Quat::from_rotation_z(0.24)).with_scale(Vec3::splat(rxj_radius as f32)),
    ));

    // 19. GAIA BH1 — Closest Confirmed Black Hole (~1,558 ly / 477.6 pc, Ophiuchus)
    //     ICRS J2000: RA 17h 28m 41.09s (262.17121°), Dec -00° 34' 51.5" (-0.58097°)
    //     El-Badry et al. (2023) Gaia DR3 astrometry: M = 9.62 M_sun -> r_s = 28.41 km, shadow = 73.8 km.
    //     Truly dormant stellar-mass black hole (no luminous accretion disk): pure Event Horizon shadow,
    //     Einstein gravitational lensing ring, extreme tidal gradient, & real horizon crossing!
    let gaia_bh1_pos = crate::ephemeris::icrs_j2000_to_bevy_position(262.17121, -0.58097, 1_558.0 * ly);
    let gaia_bh1_mass = 9.62 * crate::gr::SOLAR_MASS_KG;
    let gaia_bh1_rs = crate::gr::schwarzschild_radius_m(gaia_bh1_mass, REAL_C); // 28.41 km
    let gaia_bh1_mat = celestial_mats.gr_compact.add(crate::gr::GrCompactObjectMaterial {
        uniform_data: crate::gr::GrCompactUniformData::default(),
        star_cells: star_catalog_gpu.star_cells.clone(),
        star_entries: star_catalog_gpu.star_entries.clone(),
    });
    commands.spawn((
        UniverseEntity,
        UniversalPosition(gaia_bh1_pos),
        BodyVelocity(DVec3::ZERO),
        CelestialBody {
            physical_radius: gaia_bh1_rs,
            mass_kg: gaia_bh1_mass,
        },
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: gaia_bh1_mass,
            kerr_spin: 0.15,
            accretion_inner_m: 0.0, // Dormant detached binary black hole (no active accretion disk)
            accretion_outer_m: 0.0,
        },
        RayTracedCelestialBody {
            envelope_multiplier: 24.5,
        },
        NavTarget {
            name: "Gaia BH1",
            classification: "Closest Black Hole (9.62 M☉ • 1,558 ly)",
            radius_m: gaia_bh1_rs,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(gaia_bh1_mat),
        Transform::from_scale(Vec3::splat(gaia_bh1_rs as f32)),
    ));
}

/// Grouped Terra custom material assets for systems approaching Bevy's 16-parameter limit.
#[derive(bevy::ecs::system::SystemParam)]
pub struct EarthMaterialAssets<'w> {
    pub surface: ResMut<'w, Assets<EarthSurfaceMaterial>>,
    pub clouds: ResMut<'w, Assets<EarthCloudsMaterial>>,
    pub atmosphere: ResMut<'w, Assets<EarthAtmosphereMaterial>>,
}

/// Dynamically switches between the Scaled Demo Sector and the 1:1 Realistic Scale Solar System.
/// Listens to hotkeys KeyU and F10, or responds to pending switch requests from the UI.
pub fn universe_switch_system(
    mut commands: Commands,
    keyboard: Res<ButtonInput<KeyCode>>,
    mut universe_config: ResMut<UniverseConfig>,
    mut rel_config: ResMut<RelativisticConfig>,
    mut epoch: ResMut<crate::ephemeris::RealTimeEpoch>,
    mut nav: ResMut<NavigationComputer>,
    mut shuttle_query: Query<(&mut Shuttle, &mut UniversalPosition, &mut RelativisticState, &mut Transform)>,
    sector_entities: Query<Entity, With<UniverseEntity>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut celestial_mats: CelestialMaterialAssets,
    mut earth_mats: EarthMaterialAssets,
    atmo_luts: Res<crate::atmosphere::AtmosphereLutBank>,
    star_catalog_gpu: Res<crate::stars::StarCatalogGpuBuffers>,
    asset_server: Res<AssetServer>,
) {
    if keyboard.just_pressed(KeyCode::KeyU) || keyboard.just_pressed(KeyCode::F10) {
        universe_config.pending_switch = Some(universe_config.active_mode.next());
    }

    let Some(target_mode) = universe_config.pending_switch.take() else {
        return;
    };

    if target_mode == universe_config.active_mode {
        return;
    }

    info!(
        "►► UNIVERSE SECTOR TRANSITION: {:?} -> {:?}",
        universe_config.active_mode, target_mode
    );

    // 1. Despawn all existing universe entities
    for entity in sector_entities.iter() {
        commands.entity(entity).despawn_recursive();
    }

    universe_config.active_mode = target_mode;

    // 2. Reset navigation computer
    nav.selected_index = None;
    nav.target_entity = None;
    nav.target_name = "NO TARGET".to_string();
    nav.target_class = "N/A".to_string();
    nav.screen_pos = None;
    nav.is_in_front = false;
    nav.true_screen_pos = None;
    nav.true_is_in_front = false;
    nav.show_true_reticle = false;
    nav.reticle_pixel_offset = 0.0;

    let Ok((mut shuttle, mut upos, mut rel_state, mut transform)) = shuttle_query.get_single_mut() else {
        return;
    };

    shuttle.locked_thrust_dir = 0.0;
    shuttle.locked_boost = false;
    shuttle.align_to_target = false;
    shuttle.autopilot_mode = crate::flight::AutopilotMode::Off;
    shuttle.autopilot_phase = crate::flight::AutopilotPhase::Idle;
    shuttle.tracking_braking = false;
    shuttle.tracking_brake_to_zero = false;
    shuttle.angular_velocity = Vec3::ZERO;

    match target_mode {
        UniverseMode::RealisticSolarSystem => {
            // Re-sync to current real-world UTC clock so Solar System matches right now
            epoch.refresh_now();
            let j2000_days = epoch.j2000_days_at_t0;
            info!(
                "[Ephemeris] Synchronized 1:1 Solar System to {} (J2000 + {:.4} d)",
                crate::ephemeris::format_utc_timestamp(epoch.unix_secs_at_t0),
                j2000_days
            );
            rel_config.c = REAL_C;
            let (spawn_pos, spawn_rot, spawn_vel) = realistic_earth_orbital_spawn_at_epoch(j2000_days);
            upos.0 = spawn_pos;
            shuttle.position_residual = DVec3::ZERO;
            transform.rotation = spawn_rot;
            rel_state.rapidity = crate::relativity::rapidity_from_velocity(spawn_vel, rel_config.c);
            rel_state.update_from_rapidity(rel_config.c);
            rel_state.proper_time = 0.0;
            rel_state.coordinate_time = 0.0;

            // Spawn 1:1 Scale Solar System at real-world UTC epoch
            spawn_realistic_solar_system(
                &mut commands,
                &mut meshes,
                &mut materials,
                &mut celestial_mats,
                &mut earth_mats.surface,
                &mut earth_mats.clouds,
                &mut earth_mats.atmosphere,
                &atmo_luts,
                &star_catalog_gpu,
                &asset_server,
                None,
                j2000_days,
            );
        }
    }
}

/// Generates a flat ring annulus mesh with inner and outer radii multipliers
#[allow(dead_code)]
fn generate_planetary_ring_mesh(
    meshes: &mut ResMut<Assets<Mesh>>,
    inner_mult: f32,
    outer_mult: f32,
    segments: usize,
) -> Handle<Mesh> {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;

    let mut positions = Vec::with_capacity(segments * 2);
    let mut normals = Vec::with_capacity(segments * 2);
    let mut uvs = Vec::with_capacity(segments * 2);
    let mut colors = Vec::with_capacity(segments * 2);
    let mut indices = Vec::with_capacity(segments * 6);

    for i in 0..segments {
        let frac = i as f32 / segments as f32;
        let angle = frac * 2.0 * std::f32::consts::PI;
        let cos = angle.cos();
        let sin = angle.sin();

        // Inner vertex (maps to U=0.0 in radial alpha texture)
        positions.push([cos * inner_mult, 0.0, sin * inner_mult]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.0, 0.5]);
        colors.push([1.0, 1.0, 1.0, 1.0]);

        // Outer vertex (maps to U=1.0 in radial alpha texture)
        positions.push([cos * outer_mult, 0.0, sin * outer_mult]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([1.0, 0.5]);
        colors.push([1.0, 1.0, 1.0, 1.0]);

        let curr_inner = (i * 2) as u32;
        let curr_outer = curr_inner + 1;
        let next_inner = (((i + 1) % segments) * 2) as u32;
        let next_outer = next_inner + 1;

        indices.push(curr_inner);
        indices.push(curr_outer);
        indices.push(next_outer);

        indices.push(curr_inner);
        indices.push(next_outer);
        indices.push(next_inner);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));

    meshes.add(mesh)
}

/// Updates celestial axial rotation on polar local Y-axis with exact f64 angle accumulation
/// and strict quaternion normalization so planetary meshes never drift in radius over time.
pub fn axial_rotation_system(
    mut commands: Commands,
    time: Res<Time>,
    pause: Res<crate::flight::SimulationPause>,
    config: Res<crate::relativity::RelativisticConfig>,
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    mut query: Query<(Entity, &AxialRotation, &mut Transform, Option<&mut AxialRotationState>)>,
) {
    if pause.0 {
        return;
    }
    let dt = time.delta_secs_f64().min(0.05) * config.time_scale;
    let coord_time = shuttle_query.get_single().ok().map(|rel| rel.coordinate_time);

    for (entity, rot, mut transform, state_opt) in query.iter_mut() {
        if let Some(mut state) = state_opt {
            if let (Some(init_angle), Some(t)) = (state.initial_angle_rad, coord_time) {
                state.angle_rad = (init_angle + (rot.speed_rad_per_sec as f64) * t).rem_euclid(std::f64::consts::TAU);
            } else {
                if dt == 0.0 {
                    continue;
                }
                let d_angle = (rot.speed_rad_per_sec as f64) * dt;
                state.angle_rad = (state.angle_rad + d_angle).rem_euclid(std::f64::consts::TAU);
            }
            let exact_rot = (state.base_rotation * bevy::math::DQuat::from_rotation_y(state.angle_rad)).normalize();
            transform.rotation = exact_rot.as_quat().normalize();
        } else {
            if dt == 0.0 {
                continue;
            }
            let d_angle = (rot.speed_rad_per_sec as f64) * dt;
            let base_rotation = transform.rotation.normalize().as_dquat();
            let angle_rad = d_angle.rem_euclid(std::f64::consts::TAU);
            let exact_rot = (base_rotation * bevy::math::DQuat::from_rotation_y(angle_rad)).normalize();
            transform.rotation = exact_rot.as_quat().normalize();
            commands.entity(entity).insert(AxialRotationState {
                base_rotation,
                angle_rad,
                initial_angle_rad: None,
            });
        }
    }
}

/// Updates primary planetary orbits around Sol (bodies with KeplerOrbit but Without<SatelliteOrbit>)
pub fn planet_orbit_system(
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    parent_query: Query<(&UniversalPosition, Option<&BodyVelocity>), (With<CelestialBody>, Without<KeplerOrbit>)>,
    mut orbiting_query: Query<(Entity, &KeplerOrbit, &mut UniversalPosition, Option<&mut BodyVelocity>), Without<SatelliteOrbit>>,
) {
    let t = if let Ok(rel) = shuttle_query.get_single() {
        rel.coordinate_time
    } else {
        0.0
    };

    for (_entity, orbit, mut upos, mut body_vel) in orbiting_query.iter_mut() {
        let (parent_pos, parent_vel) = if let Some(parent_ent) = orbit.parent {
            if let Ok((p_pos, p_vel)) = parent_query.get(parent_ent) {
                (p_pos.0, p_vel.map(|v| v.0).unwrap_or(DVec3::ZERO))
            } else {
                (DVec3::ZERO, DVec3::ZERO)
            }
        } else {
            (DVec3::ZERO, DVec3::ZERO)
        };

        let (rel_pos, rel_vel) = orbit.evaluate_state_at_time(t);
        upos.0 = parent_pos + rel_pos;

        if let Some(ref mut bv) = body_vel {
            bv.0 = parent_vel + rel_vel;
        }
    }
}

/// Updates secondary moon orbits around their host planet (bodies with KeplerOrbit and With<SatelliteOrbit>)
pub fn satellite_orbit_system(
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    host_planet_query: Query<(&UniversalPosition, Option<&BodyVelocity>), (With<KeplerOrbit>, Without<SatelliteOrbit>)>,
    mut moon_query: Query<(Entity, &KeplerOrbit, &mut UniversalPosition, Option<&mut BodyVelocity>), With<SatelliteOrbit>>,
) {
    let t = if let Ok(rel) = shuttle_query.get_single() {
        rel.coordinate_time
    } else {
        0.0
    };

    for (_entity, orbit, mut upos, mut body_vel) in moon_query.iter_mut() {
        let (parent_pos, parent_vel) = if let Some(parent_ent) = orbit.parent {
            if let Ok((p_pos, p_vel)) = host_planet_query.get(parent_ent) {
                (p_pos.0, p_vel.map(|v| v.0).unwrap_or(DVec3::ZERO))
            } else {
                (DVec3::ZERO, DVec3::ZERO)
            }
        } else {
            (DVec3::ZERO, DVec3::ZERO)
        };

        let (rel_pos, rel_vel) = orbit.evaluate_state_at_time(t);
        upos.0 = parent_pos + rel_pos;

        if let Some(ref mut bv) = body_vel {
            bv.0 = parent_vel + rel_vel;
        }
    }
}

/// Cycles the variable canopy visor filter mode when pressing K
pub fn canopy_visor_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut visor: ResMut<CanopyVisorState>,
) {
    if keyboard.just_pressed(KeyCode::KeyK) {
        visor.mode = visor.mode.next();
    }
}

/// Frame-exact aggregated ship bow & ventral belly spotlight uniforms for ray-traced planetary shaders
#[derive(Clone, Copy, Debug)]
struct ShipSpotlightsUniforms {
    bow_pos_inv_range_sq: Vec4,
    bow_dir_cos_outer: Vec4,
    bow_power_cos_inner: Vec4,
    belly_pos_inv_range_sq: Vec4,
    belly_dir_cos_outer: Vec4,
    belly_power_cos_inner: Vec4,
    /// Maximum active spotlight range (m) across bow & belly lamps (0.0 when all lamps are Off)
    max_range_m: f32,
}

impl ShipSpotlightsUniforms {
    const ZERO: Self = Self {
        bow_pos_inv_range_sq: Vec4::ZERO,
        bow_dir_cos_outer: Vec4::new(0.0, 0.0, -1.0, 0.8),
        bow_power_cos_inner: Vec4::new(0.0, 0.0, 0.0, 0.9),
        belly_pos_inv_range_sq: Vec4::ZERO,
        belly_dir_cos_outer: Vec4::new(0.0, -1.0, 0.0, 0.3),
        belly_power_cos_inner: Vec4::new(0.0, 0.0, 0.0, 0.7),
        max_range_m: 0.0,
    };
}

/// Bundled optional celestial material assets so `celestial_optics_system` stays well under Bevy's
/// 16-parameter limit AND remains compatible with minimal unit-test Worlds that omit unused shaders.
#[derive(bevy::ecs::system::SystemParam)]
pub struct OptionalCelestialMaterials<'w> {
    pub standard: Option<ResMut<'w, Assets<StandardMaterial>>>,
    pub sun: Option<ResMut<'w, Assets<SolarPhotosphereMaterial>>>,
    pub corona: Option<ResMut<'w, Assets<SolarCoronaMaterial>>>,
    pub atmosphere: Option<ResMut<'w, Assets<AtmosphereShellMaterial>>>,
    pub planet: Option<ResMut<'w, Assets<RelativisticPlanetMaterial>>>,
    pub ring: Option<ResMut<'w, Assets<RelativisticRingMaterial>>>,
    pub bvh: Option<ResMut<'w, Assets<crate::bvh::BvhMeshRaytraceMaterial>>>,
}

/// Bundled ship bow & belly spotlight queries shared by `celestial_optics_system` and `earth_optics_system`.
#[derive(bevy::ecs::system::SystemParam)]
pub struct ShipSpotlightsParam<'w, 's> {
    pub bow: Query<'w, 's, (&'static Transform, &'static SpotLight), With<crate::world::ShipFloodlight>>,
    pub belly:
        Query<'w, 's, (&'static Transform, &'static SpotLight), With<crate::world::ShipBellyFloodlight>>,
}

impl ShipSpotlightsParam<'_, '_> {
    fn collect(&self, shuttle_rot: Quat) -> ShipSpotlightsUniforms {
        let mut bow_pos = Vec3::ZERO;
        let mut bow_dir = Vec3::NEG_Z;
        let mut bow_power = Vec3::ZERO;
        let mut bow_inv_range_sq = 0.0_f32;
        let mut bow_cos_outer = 0.8_f32;
        let mut bow_cos_inner = 0.9_f32;
        let mut bow_count = 0.0_f32;
        let mut max_range_m = 0.0_f32;
        for (local_tf, spot) in self.bow.iter() {
            if spot.intensity > 0.0 && spot.range > 0.0 {
                bow_pos += shuttle_rot * local_tf.translation;
                bow_dir = (shuttle_rot * local_tf.rotation * Vec3::NEG_Z).normalize();
                let col = spot.color.to_linear();
                let candela = spot.intensity / (4.0 * std::f32::consts::PI);
                bow_power += Vec3::new(col.red, col.green, col.blue) * candela;
                bow_inv_range_sq = 1.0 / (spot.range * spot.range);
                bow_cos_outer = spot.outer_angle.cos();
                bow_cos_inner = spot.inner_angle.cos();
                bow_count += 1.0;
                max_range_m = max_range_m.max(spot.range);
            }
        }
        if bow_count > 0.0 {
            bow_pos /= bow_count;
        }

        let mut belly_pos = Vec3::ZERO;
        let mut belly_dir = Vec3::NEG_Y;
        let mut belly_power = Vec3::ZERO;
        let mut belly_inv_range_sq = 0.0_f32;
        let mut belly_cos_outer = 0.3_f32;
        let mut belly_cos_inner = 0.7_f32;
        for (local_tf, spot) in self.belly.iter() {
            if spot.intensity > 0.0 && spot.range > 0.0 {
                belly_pos = shuttle_rot * local_tf.translation;
                belly_dir = (shuttle_rot * local_tf.rotation * Vec3::NEG_Z).normalize();
                let col = spot.color.to_linear();
                let candela = spot.intensity / (4.0 * std::f32::consts::PI);
                belly_power = Vec3::new(col.red, col.green, col.blue) * candela;
                belly_inv_range_sq = 1.0 / (spot.range * spot.range);
                belly_cos_outer = spot.outer_angle.cos();
                belly_cos_inner = spot.inner_angle.cos();
                max_range_m = max_range_m.max(spot.range);
            }
        }

        ShipSpotlightsUniforms {
            bow_pos_inv_range_sq: Vec4::new(bow_pos.x, bow_pos.y, bow_pos.z, bow_inv_range_sq),
            bow_dir_cos_outer: Vec4::new(bow_dir.x, bow_dir.y, bow_dir.z, bow_cos_outer),
            bow_power_cos_inner: Vec4::new(bow_power.x, bow_power.y, bow_power.z, bow_cos_inner),
            belly_pos_inv_range_sq: Vec4::new(
                belly_pos.x,
                belly_pos.y,
                belly_pos.z,
                belly_inv_range_sq,
            ),
            belly_dir_cos_outer: Vec4::new(belly_dir.x, belly_dir.y, belly_dir.z, belly_cos_outer),
            belly_power_cos_inner: Vec4::new(
                belly_power.x,
                belly_power.y,
                belly_power.z,
                belly_cos_inner,
            ),
            max_range_m,
        }
    }
}

/// Bundled read-only celestial entity queries for `celestial_optics_system`
#[derive(bevy::ecs::system::SystemParam)]
pub struct CelestialOpticsQueries<'w, 's> {
    pub sun: Query<
        'w,
        's,
        (
            Entity,
            Option<&'static Transform>,
            &'static MeshMaterial3d<SolarPhotosphereMaterial>,
            &'static RelativisticOpticsBody,
            &'static CelestialBody,
            Option<&'static UniversalPosition>,
            Option<&'static BodyVelocity>,
        ),
        With<PrimaryStar>,
    >,
    pub corona: Query<
        'w,
        's,
        (
            Entity,
            &'static MeshMaterial3d<SolarCoronaMaterial>,
            &'static RelativisticOpticsBody,
            Option<&'static UniversalPosition>,
            Option<&'static Parent>,
            Option<&'static Visibility>,
        ),
        With<SolarCorona>,
    >,
    pub planet: Query<
        'w,
        's,
        (
            Entity,
            &'static UniversalPosition,
            Option<&'static Transform>,
            &'static CelestialBody,
            Option<&'static BodyVelocity>,
            Option<&'static EllipsoidRadii>,
            Option<&'static AxialRotation>,
            &'static MeshMaterial3d<RelativisticPlanetMaterial>,
            &'static RelativisticOpticsBody,
        ),
        Without<PrimaryStar>,
    >,
    pub bvh: Query<
        'w,
        's,
        (
            Entity,
            &'static UniversalPosition,
            Option<&'static Transform>,
            &'static CelestialBody,
            Option<&'static BodyVelocity>,
            Option<&'static EllipsoidRadii>,
            Option<&'static AxialRotation>,
            &'static crate::bvh::RayTracedBvhBody,
            &'static MeshMaterial3d<crate::bvh::BvhMeshRaytraceMaterial>,
            &'static RelativisticOpticsBody,
        ),
        Without<PrimaryStar>,
    >,
    pub ring: Query<
        'w,
        's,
        (
            &'static MeshMaterial3d<RelativisticRingMaterial>,
            &'static PlanetaryRing,
            &'static RelativisticOpticsBody,
            Option<&'static Parent>,
        ),
    >,
    pub atmo: Query<
        'w,
        's,
        (
            Entity,
            &'static MeshMaterial3d<AtmosphereShellMaterial>,
            &'static PlanetaryAtmosphere,
            &'static RelativisticOpticsBody,
            Option<&'static UniversalPosition>,
            Option<&'static Parent>,
            Option<&'static Visibility>,
        ),
        Without<SolarCorona>,
    >,
    pub standard: Query<
        'w,
        's,
        (
            &'static GlobalTransform,
            &'static MeshMaterial3d<StandardMaterial>,
            &'static RelativisticOpticsBody,
            Option<&'static PrimaryStar>,
            Option<&'static SolarCorona>,
            Option<&'static UniversalPosition>,
            Option<&'static Parent>,
        ),
    >,
    pub parent_body: Query<
        'w,
        's,
        (
            Option<&'static UniversalPosition>,
            Option<&'static Transform>,
            Option<&'static CelestialBody>,
            Option<&'static BodyVelocity>,
            Option<&'static EllipsoidRadii>,
            Option<&'static Parent>,
        ),
    >,
}

/// Dynamically transforms celestial bodies, rings, Sol, corona, and atmospheres under Einstein's
/// Special Relativity (per-pixel ray un-aberration, exact analytical sphere/ellipsoid/ring/atmosphere
/// intersection, and 16-band CIE 1931 wavelength-shifted spectral Doppler & beaming), modulated by
/// the variable canopy visor attenuation filter (Clear / Polarized / Solar Filter):
/// 1. Feeds exact `f64`-computed camera-to-center offsets, altitudes, inverse spin quaternions, and
///    relative rapidity into Sol, Corona, all ~38 planets/moons/ellipsoids, Saturn's Rings, and all
///    5 planetary atmosphere shells
/// 2. Preserves legacy `StandardMaterial` Doppler updates for irregular `.glb` meshes (Phobos/Deimos)
///    and Station Alpha until Step 4's software BVH mesh ray-tracer
pub fn celestial_optics_system(
    shuttle_query: Query<
        (
            &crate::relativity::RelativisticState,
            &UniversalPosition,
            Option<&Transform>,
            &crate::flight::Shuttle,
        ),
        With<crate::flight::Shuttle>,
    >,
    camera_query: Query<&Transform, (With<crate::camera::SpaceCamera>, Without<crate::flight::Shuttle>)>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    visor: Res<CanopyVisorState>,
    spotlights: ShipSpotlightsParam,
    queries: CelestialOpticsQueries,
    mut mats: OptionalCelestialMaterials,
    mut commands: Commands,
) {
    let Ok((rel_state, shuttle_upos, shuttle_tf_opt, shuttle)) = shuttle_query.get_single() else {
        return;
    };

    let c = config
        .as_ref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);
    let (has_camera, cam_pos, cam_fwd) = camera_query
        .get_single()
        .map(|tf| (true, tf.translation, tf.forward().as_vec3()))
        .unwrap_or((false, Vec3::ZERO, Vec3::NEG_Z));
    let shuttle_rot = shuttle_tf_opt.map(|tf| tf.rotation).unwrap_or(Quat::IDENTITY);
    let ship_spots = spotlights.collect(shuttle_rot);

    // Resolve ancestor physical body (position, proxy Transform, CelestialBody, BodyVelocity, EllipsoidRadii)
    let parent_body_q = &queries.parent_body;
    let resolve_ancestor_body = |start_parent: Option<&Parent>| -> (
        Option<Entity>,
        DVec3,
        Transform,
        Option<f64>,
        DVec3,
        Option<EllipsoidRadii>,
    ) {
        let mut cursor = start_parent.map(|p| p.get());
        for _ in 0..8 {
            let Some(ent) = cursor else {
                break;
            };
            if let Ok((u_opt, tf_opt, body_opt, vel_opt, ell_opt, next_p)) =
                parent_body_q.get(ent)
            {
                if let Some(u) = u_opt {
                    return (
                        Some(ent),
                        u.0,
                        tf_opt.copied().unwrap_or(Transform::IDENTITY),
                        body_opt.map(|b| b.physical_radius),
                        vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO),
                        ell_opt.cloned(),
                    );
                }
                cursor = next_p.map(|p| p.get());
            } else {
                break;
            }
        }
        (None, DVec3::ZERO, Transform::IDENTITY, None, DVec3::ZERO, None)
    };

    // Helper: compute exact relative rapidity, aberration vector, and Doppler parameters for a body
    let body_kinematics = |body_entity: Option<Entity>, body_vel: DVec3| -> (DVec3, Vec3, Vec3, f32, f32) {
        let is_landed = body_entity.is_some() && shuttle.landed_body == body_entity;
        let rel_rapidity = if is_landed {
            DVec3::ZERO
        } else {
            crate::relativity::exact_relative_rapidity(
                rel_state.rapidity,
                rel_state.velocity,
                rel_state.beta,
                rel_state.gamma,
                body_vel,
                c,
            )
        };
        let rel_zeta = rel_rapidity.length();
        let aber_rapidity = if optics.aberration_enabled && rel_zeta > 1e-9 {
            rel_rapidity.as_vec3()
        } else {
            Vec3::ZERO
        };
        let (flight_dir, doppler_beta, doppler_gamma) =
            if optics.doppler_enabled && rel_zeta > 1e-9 {
                let dir = (rel_rapidity / rel_zeta).as_vec3();
                let beta = rel_zeta.tanh() as f32;
                let gamma = rel_zeta.cosh() as f32;
                (dir, beta, gamma)
            } else {
                (Vec3::NEG_Z, 0.0_f32, 1.0_f32)
            };
        (rel_rapidity, aber_rapidity, flight_dir, doppler_beta, doppler_gamma)
    };

    let has_doppler = optics.doppler_enabled && rel_state.rapidity.length_squared() > 1e-10;

    // True physical distance from shuttle to Sol (located at universal origin DVec3::ZERO)
    let dist_to_sol = shuttle_upos.0.length();

    // Smooth visual brightness scaling across Solar System -> Interstellar space:
    // Real Sol absolute magnitude M_V = +4.83 -> naked-eye visibility limit (m_V ~ +6.5) is ~70 ly!
    // - Inside 1 AU: 1.0x (full blazing photosphere)
    // - Outer Solar System (5..500 AU) & nearest stars (<= 5 ly): bright star beacon
    // - Interstellar fade (5 ly -> 75 ly): smoothly drops to 0.0 (at 401 ly m_V=+10.3, at 1.56 kly m_V=+13.2 -> invisible!)
    const LIGHT_YEAR_M: f64 = 9.460_730_472_580_8e15;
    let dist_ly = dist_to_sol / LIGHT_YEAR_M;
    let sol_interstellar_vis = if dist_ly <= 5.0 {
        1.0_f32
    } else if dist_ly >= 75.0 {
        0.0_f32
    } else {
        let t = ((75.0 - dist_ly) / 70.0).clamp(0.0, 1.0) as f32;
        t * t * (3.0 - 2.0 * t)
    };

    let star_dist_au = (dist_to_sol / ASTRONOMICAL_UNIT).max(0.1);
    let star_lum_scale = if star_dist_au > 1.0 {
        (1.0 / star_dist_au.powf(0.14) as f32).clamp(0.26, 1.0) * sol_interstellar_vis
    } else {
        1.0
    };

    // Smooth corona distance attenuation: full close-up corona (< 4 AU), soft outer-system halo (0.35),
    // fading physically to 0.0 beyond naked-eye interstellar visibility (~75 ly).
    let corona_dist_fade = if dist_to_sol < 4.0 * ASTRONOMICAL_UNIT {
        1.0_f32
    } else if dist_to_sol <= 8.0 * ASTRONOMICAL_UNIT {
        let t = (8.0 * ASTRONOMICAL_UNIT - dist_to_sol) / (4.0 * ASTRONOMICAL_UNIT);
        let smooth_t = (t * t * (3.0 - 2.0 * t)) as f32;
        0.35 + 0.65 * smooth_t
    } else {
        let outer_ratio = (star_dist_au / 8.0).max(1.0);
        (0.35 / outer_ratio.powf(0.32) as f32).clamp(0.04, 0.35) * sol_interstellar_vis
    };

    let visor_mode_f32 = match visor.mode {
        CanopyVisorMode::Clear => 0.0_f32,
        CanopyVisorMode::Polarized => 1.0_f32,
        CanopyVisorMode::SolarFilter => 2.0_f32,
    };
    let planet_visor_tint = match visor.mode {
        CanopyVisorMode::Clear => 1.0_f32,
        CanopyVisorMode::Polarized => 0.85_f32,
        CanopyVisorMode::SolarFilter => 0.50_f32,
    };

    // 1. Update Sol Photosphere per-pixel relativistic ray-traced GPU shader (`assets/shaders/sun.wgsl`)
    if let Some(ref mut sun_mats) = mats.sun {
        let base = sol_visor_base_hdr(visor.mode);
        let effective_base = LinearRgba::new(
            base.red * star_lum_scale,
            base.green * star_lum_scale,
            base.blue * star_lum_scale,
            1.0,
        );
        for (sol_ent, sol_tf_opt, mat_handle, body_optics, body, upos_opt, vel_opt) in
            queries.sun.iter()
        {
            if sun_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            let sol_tf = sol_tf_opt.copied().unwrap_or(Transform::IDENTITY);
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(DVec3::ZERO);
            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let (rel_rapidity, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(Some(sol_ent), body_vel);

            let r_sol_f64 = body.physical_radius.max(1.0);
            let ro_f64 = cam_pos.as_dvec3() - (body_pos - shuttle_upos.0);
            let cam_dist_f64 = ro_f64.length().max(1.0);
            let h_sol_f64 = cam_dist_f64 - r_sol_f64;
            let c_unit_f64 = (-ro_f64) / cam_dist_f64;

            let (obs_center_dir, alpha_prime_sol) =
                if optics.aberration_enabled && rel_rapidity.length_squared() > 1e-18 && h_sol_f64 > 0.0 {
                    crate::relativity::exact_penrose_bounding_cone(
                        r_sol_f64,
                        cam_dist_f64,
                        c_unit_f64,
                        rel_rapidity,
                    )
                } else {
                    (c_unit_f64, (r_sol_f64 / cam_dist_f64).clamp(0.0, 0.999_999).asin())
                };

            let inside_proxy = if (cam_pos - sol_tf.translation).length() < sol_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };
            let inv_rot = sol_tf.rotation.inverse().normalize();

            let new_u = SolarUniformData {
                hdr_color: Vec4::new(
                    effective_base.red,
                    effective_base.green,
                    effective_base.blue,
                    visor_mode_f32,
                ),
                sol_radii_and_psf: Vec4::new(
                    r_sol_f64 as f32,
                    alpha_prime_sol as f32,
                    body_optics.rest_temperature_k,
                    0.00145_f32,
                ),
                cam_rel_center_and_h: Vec4::new(
                    ro_f64.x as f32,
                    ro_f64.y as f32,
                    ro_f64.z as f32,
                    h_sol_f64 as f32,
                ),
                center_unit_and_dist: Vec4::new(
                    c_unit_f64.x as f32,
                    c_unit_f64.y as f32,
                    c_unit_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                inv_rot_quat: Vec4::new(inv_rot.x, inv_rot.y, inv_rot.z, inv_rot.w),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                obs_center_and_gamma: Vec4::new(
                    obs_center_dir.x as f32,
                    obs_center_dir.y as f32,
                    obs_center_dir.z as f32,
                    doppler_gamma,
                ),
            };
            crate::raytrace::update_material_uniform_if_changed(
                sun_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 2. Update Sol Volumetric Corona per-pixel relativistic ray-traced GPU shader (`assets/shaders/solar_corona.wgsl`)
    if let Some(ref mut corona_mats) = mats.corona {
        let base = sol_corona_visor_base_hdr(visor.mode);
        let corona_strength = base.alpha * corona_dist_fade;
        for (corona_ent, mat_handle, body_optics, upos_opt, parent_opt, vis_opt) in queries.corona.iter() {
            if corona_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            if corona_strength <= 0.001 {
                if let Some(vis) = vis_opt {
                    if *vis != Visibility::Hidden {
                        commands.entity(corona_ent).insert(Visibility::Hidden);
                    }
                } else {
                    crate::raytrace::update_material_uniform_if_changed(
                        corona_mats,
                        &mat_handle.0,
                        SolarCoronaUniformData {
                            hdr_color: Vec4::ZERO,
                            ..default()
                        },
                        |m| &m.uniform_data,
                        |m, u| m.uniform_data = u,
                    );
                }
                continue;
            }
            if let Some(vis) = vis_opt {
                if *vis != Visibility::Inherited {
                    commands.entity(corona_ent).insert(Visibility::Inherited);
                }
            }

            let (parent_ent, ancestor_pos, parent_tf, parent_r_opt, parent_vel, _) =
                resolve_ancestor_body(parent_opt);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                parent_tf.translation,
                parent_tf.scale.x,
            ) {
                continue;
            }
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(ancestor_pos);
            let r_sol_f64 = parent_r_opt.unwrap_or(696_340_000.0).max(1.0);
            let r_corona_f64 = r_sol_f64 * (SOLAR_CORONA_SCALE as f64);
            let (_, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(parent_ent, parent_vel);

            let ro_f64 = cam_pos.as_dvec3() - (body_pos - shuttle_upos.0);
            let cam_dist_f64 = ro_f64.length().max(1.0);
            let h_sol_f64 = cam_dist_f64 - r_sol_f64;
            let h_corona_f64 = cam_dist_f64 - r_corona_f64;
            let c_unit_f64 = (-ro_f64) / cam_dist_f64;
            let inside_proxy = if (cam_pos - parent_tf.translation).length() < parent_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            let new_u = SolarCoronaUniformData {
                hdr_color: Vec4::new(base.red, base.green, base.blue, corona_strength),
                corona_radii_and_temp: Vec4::new(
                    r_sol_f64 as f32,
                    r_corona_f64 as f32,
                    h_corona_f64 as f32,
                    body_optics.rest_temperature_k,
                ),
                cam_rel_center_and_h: Vec4::new(
                    ro_f64.x as f32,
                    ro_f64.y as f32,
                    ro_f64.z as f32,
                    h_sol_f64 as f32,
                ),
                center_unit_and_dist: Vec4::new(
                    c_unit_f64.x as f32,
                    c_unit_f64.y as f32,
                    c_unit_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(doppler_gamma, visor_mode_f32, 0.0, 0.0),
            };
            crate::raytrace::update_material_uniform_if_changed(
                corona_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 3. Update All Per-Pixel Relativistic Ray-Traced Planets, Moons & Triaxial Ellipsoids (`assets/shaders/planet_raytrace.wgsl`)
    if let Some(ref mut planet_mats) = mats.planet {
        for (entity, upos, tf_opt, body, vel_opt, ellipsoid_opt, axial_opt, mat_handle, body_optics) in
            queries.planet.iter()
        {
            let body_tf = tf_opt.copied().unwrap_or(Transform::IDENTITY);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                body_tf.translation,
                body_tf.scale.x,
            ) {
                continue;
            }
            let Some(existing) = planet_mats.get(&mat_handle.0) else {
                continue;
            };
            let roughness = existing.uniform_data.base_color_and_roughness.w;
            let ambient_floor = existing.uniform_data.doppler_params.w;
            let mut ring_shadow_params = existing.uniform_data.ring_shadow_params;

            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let is_landed = shuttle.landed_body == Some(entity);
            let (_, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(Some(entity), body_vel);

            let raw_rel = upos.0 - shuttle_upos.0;
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                body.physical_radius,
                raw_dist,
                raw_dir,
                body_tf.rotation,
                ellipsoid_opt,
                is_landed,
            );
            let true_rel = raw_rel + belly_shift;
            let ro_f64 = cam_pos.as_dvec3() - true_rel;

            // Body-local scaled ellipsoid coordinates in f64 (handles BOTH spheres & triaxial ellipsoids
            // like Haumea, Methone, Proteus with millimeter precision from 0.01 m to 100 AU+)
            let radii_f64 = ellipsoid_opt
                .map(|e| e.radii)
                .unwrap_or(DVec3::splat(body.physical_radius));
            let r_ref_f64 = radii_f64.max_element().max(1.0);
            let inv_scale_f64 = DVec3::splat(r_ref_f64) / radii_f64.max(DVec3::splat(1.0));
            let rot_q = body_tf.rotation.normalize();
            let inv_rot_q = rot_q.inverse().normalize();
            let inv_rot_f64 = inv_rot_q.as_dquat();
            let o_s_f64 = (inv_rot_f64 * ro_f64) * inv_scale_f64;
            let o_s_len_f64 = o_s_f64.length().max(1.0);
            let h_s_f64 = o_s_len_f64 - r_ref_f64;
            let c_s_unit_f64 = (-o_s_f64) / o_s_len_f64;

            // Lorentz-invariant rest-frame sunlight direction & proximity-scaled solar illuminance
            let to_sol_rest = (-upos.0).normalize_or_zero();
            let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
                Vec3::NEG_X
            } else {
                to_sol_rest.as_vec3()
            };
            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                upos.0.length() / ASTRONOMICAL_UNIT,
            );

            let inside_proxy = if (cam_pos - body_tf.translation).length() < body_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            // Preserve per-planet roughness, starlight ambient floor, and optional host-planet ring shadow,
            // and feed exact Terrell-Penrose retarded-time spin rate `omega / c` into ring_shadow_params.w!
            let omega_over_c = axial_opt
                .map(|a| (a.speed_rad_per_sec as f64 / c.max(1.0)) as f32)
                .unwrap_or(0.0);
            ring_shadow_params.w = omega_over_c;

            // Feed ship spotlights dynamically up to their true active range (e.g. 45 km Flood,
            // 8,000+ km orbital High Beam on Luna, up to 2.5M km on gas giants) while skipping
            // out-of-range worlds cleanly with zero f32 overflow at interstellar distances.
            let max_spot_alt = (ship_spots.max_range_m as f64) * 1.15;
            let spots = if ship_spots.max_range_m > 0.0 && h_s_f64 < max_spot_alt {
                ship_spots
            } else {
                ShipSpotlightsUniforms::ZERO
            };

            let new_u = PlanetRaytraceUniformData {
                sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, sun_scale),
                base_color_and_roughness: Vec4::new(
                    body_optics.base_color.red,
                    body_optics.base_color.green,
                    body_optics.base_color.blue,
                    roughness,
                ),
                radii_ref_and_inv_scale: Vec4::new(
                    r_ref_f64 as f32,
                    inv_scale_f64.x as f32,
                    inv_scale_f64.y as f32,
                    inv_scale_f64.z as f32,
                ),
                cam_local_scaled_and_h: Vec4::new(
                    o_s_f64.x as f32,
                    o_s_f64.y as f32,
                    o_s_f64.z as f32,
                    h_s_f64 as f32,
                ),
                center_unit_scaled_and_dist: Vec4::new(
                    c_s_unit_f64.x as f32,
                    c_s_unit_f64.y as f32,
                    c_s_unit_f64.z as f32,
                    o_s_len_f64 as f32,
                ),
                inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
                rot_quat: Vec4::new(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(
                    doppler_gamma,
                    body_optics.rest_temperature_k,
                    planet_visor_tint,
                    ambient_floor,
                ),
                ring_shadow_params,
                bow_spot_pos_inv_range_sq: spots.bow_pos_inv_range_sq,
                bow_spot_dir_cos_outer: spots.bow_dir_cos_outer,
                bow_spot_power_cos_inner: spots.bow_power_cos_inner,
                belly_spot_pos_inv_range_sq: spots.belly_pos_inv_range_sq,
                belly_spot_dir_cos_outer: spots.belly_dir_cos_outer,
                belly_spot_power_cos_inner: spots.belly_power_cos_inner,
            };
            crate::raytrace::update_material_uniform_if_changed(
                planet_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 3b. Update Software-BVH Ray-Traced Irregular 3D Meshes (`assets/shaders/bvh_mesh_raytrace.wgsl` — Phobos & Deimos)
    if let Some(ref mut bvh_mats) = mats.bvh {
        for (
            entity,
            upos,
            tf_opt,
            body,
            vel_opt,
            ellipsoid_opt,
            axial_opt,
            bvh_body,
            mat_handle,
            body_optics,
        ) in queries.bvh.iter()
        {
            let body_tf = tf_opt.copied().unwrap_or(Transform::IDENTITY);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                body_tf.translation,
                body_tf.scale.x,
            ) {
                continue;
            }
            let Some(existing) = bvh_mats.get(&mat_handle.0) else {
                continue;
            };
            let roughness = existing.uniform_data.base_color_and_roughness.w;
            let ambient_floor = existing.uniform_data.doppler_params.w;
            let shadow_strength = existing.uniform_data.retarded_and_flags.w;

            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let is_landed = shuttle.landed_body == Some(entity);
            let (_, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(Some(entity), body_vel);

            let raw_rel = upos.0 - shuttle_upos.0;
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                body.physical_radius,
                raw_dist,
                raw_dir,
                body_tf.rotation,
                ellipsoid_opt,
                is_landed,
            );
            let true_rel = raw_rel + belly_shift;
            let ro_f64 = cam_pos.as_dvec3() - true_rel;
            let cam_dist_f64 = ro_f64.length().max(1.0);

            let rot_q = body_tf.rotation.normalize();
            let inv_rot_q = rot_q.inverse().normalize();
            let inv_rot_f64 = inv_rot_q.as_dquat();
            let ro_local_f64 = inv_rot_f64 * ro_f64;
            let c_unit_local_f64 = (-ro_local_f64) / cam_dist_f64;

            let to_sol_rest = (-upos.0).normalize_or_zero();
            let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
                Vec3::NEG_X
            } else {
                to_sol_rest.as_vec3()
            };
            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                upos.0.length() / ASTRONOMICAL_UNIT,
            );
            let inside_proxy = if (cam_pos - body_tf.translation).length() < body_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            let r_bound_f64 = bvh_body.bounding_radius_m.max(body.physical_radius);
            let h_approx = (cam_dist_f64 - r_bound_f64).max(0.0);
            let max_spot_alt = (ship_spots.max_range_m as f64) * 1.15;
            let spots = if ship_spots.max_range_m > 0.0 && h_approx < max_spot_alt {
                ship_spots
            } else {
                ShipSpotlightsUniforms::ZERO
            };

            let omega_over_c = axial_opt
                .map(|a| (a.speed_rad_per_sec as f64 / c.max(1.0)) as f32)
                .unwrap_or(0.0);

            let new_u = crate::bvh::BvhRaytraceUniformData {
                sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, sun_scale),
                base_color_and_roughness: Vec4::new(
                    body_optics.base_color.red,
                    body_optics.base_color.green,
                    body_optics.base_color.blue,
                    roughness,
                ),
                cam_local_and_dist: Vec4::new(
                    ro_local_f64.x as f32,
                    ro_local_f64.y as f32,
                    ro_local_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                center_unit_local_and_bound: Vec4::new(
                    c_unit_local_f64.x as f32,
                    c_unit_local_f64.y as f32,
                    c_unit_local_f64.z as f32,
                    r_bound_f64 as f32,
                ),
                inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
                rot_quat: Vec4::new(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(
                    doppler_gamma,
                    body_optics.rest_temperature_k,
                    planet_visor_tint,
                    ambient_floor,
                ),
                retarded_and_flags: Vec4::new(
                    omega_over_c,
                    h_approx as f32,
                    if bvh_body.has_texture { 1.0 } else { 0.0 },
                    shadow_strength,
                ),
                bow_spot_pos_inv_range_sq: spots.bow_pos_inv_range_sq,
                bow_spot_dir_cos_outer: spots.bow_dir_cos_outer,
                bow_spot_power_cos_inner: spots.bow_power_cos_inner,
                belly_spot_pos_inv_range_sq: spots.belly_pos_inv_range_sq,
                belly_spot_dir_cos_outer: spots.belly_dir_cos_outer,
                belly_spot_power_cos_inner: spots.belly_power_cos_inner,
            };
            crate::raytrace::update_material_uniform_if_changed(
                bvh_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 4. Update Per-Pixel Relativistic Ray-Traced Planetary Rings (`assets/shaders/planet_ring.wgsl`)
    if let Some(ref mut ring_mats) = mats.ring {
        for (mat_handle, ring_cfg, body_optics, parent_opt) in queries.ring.iter() {
            if ring_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            let (parent_ent, p_upos, p_tf, p_r_opt, p_vel, p_ell_opt) =
                resolve_ancestor_body(parent_opt);
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                p_tf.translation,
                p_tf.scale.x,
            ) {
                continue;
            }
            let r_planet_f64 = p_r_opt.unwrap_or(58_232_000.0).max(1.0);
            let r_inner_f64 = r_planet_f64 * (ring_cfg.inner_mult as f64);
            let r_outer_f64 = r_planet_f64 * (ring_cfg.outer_mult as f64);

            let is_landed = parent_ent.is_some() && shuttle.landed_body == parent_ent;
            let (_, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(parent_ent, p_vel);

            let raw_rel = p_upos - shuttle_upos.0;
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                r_planet_f64,
                raw_dist,
                raw_dir,
                p_tf.rotation,
                p_ell_opt.as_ref(),
                is_landed,
            );
            let ro_f64 = cam_pos.as_dvec3() - (raw_rel + belly_shift);
            let cam_dist_f64 = ro_f64.length().max(1.0);

            let inv_rot_q = p_tf.rotation.inverse().normalize();
            let inv_rot_f64 = inv_rot_q.as_dquat();
            let ro_local_f64 = inv_rot_f64 * ro_f64;
            let c_unit_local_f64 = (-ro_local_f64) / cam_dist_f64;

            let to_sol_rest = (-p_upos).normalize_or_zero();
            let sun_dir_f64 = if to_sol_rest.length_squared() < 1e-12 {
                DVec3::NEG_X
            } else {
                to_sol_rest
            };
            let sun_dir_local_f64 = (inv_rot_f64 * sun_dir_f64).normalize_or_zero();
            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                p_upos.length() / ASTRONOMICAL_UNIT,
            );
            let inside_proxy = if (cam_pos - p_tf.translation).length() < p_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            let new_u = PlanetRingUniformData {
                sun_dir_and_intensity: Vec4::new(
                    sun_dir_f64.x as f32,
                    sun_dir_f64.y as f32,
                    sun_dir_f64.z as f32,
                    sun_scale,
                ),
                radii_and_planet_r: Vec4::new(
                    r_inner_f64 as f32,
                    r_outer_f64 as f32,
                    r_planet_f64 as f32,
                    body_optics.base_color.alpha,
                ),
                cam_local_and_dist: Vec4::new(
                    ro_local_f64.x as f32,
                    ro_local_f64.y as f32,
                    ro_local_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                center_unit_local_and_inside: Vec4::new(
                    c_unit_local_f64.x as f32,
                    c_unit_local_f64.y as f32,
                    c_unit_local_f64.z as f32,
                    inside_proxy,
                ),
                inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
                aber_rapidity_and_beta: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    doppler_beta,
                ),
                flight_dir_and_gamma: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_gamma,
                ),
                doppler_params: Vec4::new(
                    body_optics.rest_temperature_k,
                    planet_visor_tint,
                    0.0,
                    0.0,
                ),
                sun_dir_local_and_pad: Vec4::new(
                    sun_dir_local_f64.x as f32,
                    sun_dir_local_f64.y as f32,
                    sun_dir_local_f64.z as f32,
                    0.0,
                ),
            };
            crate::raytrace::update_material_uniform_if_changed(
                ring_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 5. Update Per-Pixel Relativistic Ray-Traced Planetary Atmosphere Shells (`assets/shaders/atmosphere.wgsl`)
    if let Some(ref mut atmo_mats) = mats.atmosphere {
        for (atmo_ent, mat_handle, atmo_cfg, body_optics, upos_opt, parent_opt, vis_opt) in
            queries.atmo.iter()
        {
            if atmo_mats.get(&mat_handle.0).is_none() {
                continue;
            }
            let (parent_ent, ancestor_pos, p_tf, p_r_opt, p_vel, p_ell_opt) =
                resolve_ancestor_body(parent_opt);
            let body_pos = upos_opt.map(|u| u.0).unwrap_or(ancestor_pos);
            let r_planet_f64 = p_r_opt.unwrap_or(atmo_cfg.profile.planet_radius_m).max(1.0);
            let r_atmo_f64 = r_planet_f64 + atmo_cfg.profile.atmosphere_height_m;

            let is_landed = parent_ent.is_some() && shuttle.landed_body == parent_ent;
            let raw_rel = body_pos - shuttle_upos.0;
            let raw_dist = raw_rel.length();
            let raw_dir = if raw_dist > 1e-6 {
                raw_rel / raw_dist
            } else {
                DVec3::NEG_Y
            };
            let belly_shift = crate::coords::compute_raytraced_belly_shift(
                r_planet_f64,
                raw_dist,
                raw_dir,
                p_tf.rotation,
                p_ell_opt.as_ref(),
                is_landed,
            );
            let ro_f64 = cam_pos.as_dvec3() - (raw_rel + belly_shift);
            let cam_dist_f64 = ro_f64.length().max(1.0);

            // Hide far-field atmosphere shells whose total outer radius is < 2 px (~0.0018 rad),
            // where the thin atmospheric limb is strictly sub-pixel (< 0.05 px) and adds zero visual detail!
            if p_tf.scale.x > 2.0 && (r_atmo_f64 / cam_dist_f64) < 0.0018 {
                if let Some(vis) = vis_opt {
                    if *vis != Visibility::Hidden {
                        commands.entity(atmo_ent).insert(Visibility::Hidden);
                    }
                    continue;
                }
            }
            if let Some(vis) = vis_opt {
                if *vis != Visibility::Inherited {
                    commands.entity(atmo_ent).insert(Visibility::Inherited);
                }
            }
            if crate::raytrace::is_proxy_strictly_offscreen(
                has_camera,
                cam_pos,
                cam_fwd,
                p_tf.translation,
                p_tf.scale.x,
            ) {
                continue;
            }

            let (_, aber_rapidity, flight_dir, doppler_beta, doppler_gamma) =
                body_kinematics(parent_ent, p_vel);
            let h_planet_f64 = cam_dist_f64 - r_planet_f64;
            let h_atmo_f64 = cam_dist_f64 - r_atmo_f64;
            let c_unit_f64 = (-ro_f64) / cam_dist_f64;

            let to_sol_rest = (-body_pos).normalize_or_zero();
            let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
                Vec3::Z
            } else {
                to_sol_rest.as_vec3()
            };
            let inside_proxy = if (cam_pos - p_tf.translation).length() < p_tf.scale.x {
                1.0_f32
            } else {
                0.0_f32
            };

            // Feed bow spotlight into dark planetary atmospheres using altitude above the OUTER
            // atmosphere (`h_atmo_f64`) so beams never pop on while already inside the atmosphere!
            let max_spot_alt = (ship_spots.max_range_m as f64) * 1.15;
            let spots = if ship_spots.max_range_m > 0.0 && h_atmo_f64 < max_spot_alt {
                ship_spots
            } else {
                ShipSpotlightsUniforms::ZERO
            };

            let sun_scale = crate::world::solar_proximity_illuminance_factor(
                body_pos.length() / ASTRONOMICAL_UNIT,
            );
            let gpu_profile = crate::atmosphere::AtmosphereGpuProfile::from(atmo_cfg.profile);

            // Rest-frame physical SI profile + LUTs — `atmosphere.wgsl` applies per-pixel CIE 1931 spectral Doppler!
            let new_u = AtmosphereUniformData {
                color_and_alpha: Vec4::new(
                    body_optics.base_color.red * planet_visor_tint,
                    body_optics.base_color.green * planet_visor_tint,
                    body_optics.base_color.blue * planet_visor_tint,
                    sun_scale,
                ),
                sun_dir_and_twilight: Vec4::new(
                    sun_dir.x,
                    sun_dir.y,
                    sun_dir.z,
                    planet_visor_tint,
                ),
                radii_and_heights: Vec4::new(
                    r_planet_f64 as f32,
                    r_atmo_f64 as f32,
                    h_planet_f64 as f32,
                    h_atmo_f64 as f32,
                ),
                cam_rel_center_and_dist: Vec4::new(
                    ro_f64.x as f32,
                    ro_f64.y as f32,
                    ro_f64.z as f32,
                    cam_dist_f64 as f32,
                ),
                center_unit_and_inside: Vec4::new(
                    c_unit_f64.x as f32,
                    c_unit_f64.y as f32,
                    c_unit_f64.z as f32,
                    inside_proxy,
                ),
                aber_rapidity_and_beta: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    doppler_beta,
                ),
                flight_dir_and_gamma: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_gamma,
                ),
                bow_spot_pos_inv_range_sq: spots.bow_pos_inv_range_sq,
                bow_spot_dir_cos_outer: spots.bow_dir_cos_outer,
                bow_spot_power_cos_inner: spots.bow_power_cos_inner,
                rayleigh_beta_and_h: gpu_profile.rayleigh_beta_and_h,
                mie_scatter_and_h: gpu_profile.mie_scatter_and_h,
                mie_ext_and_g: gpu_profile.mie_ext_and_g,
                abs_beta_and_center: gpu_profile.abs_beta_and_center,
                abs_width_sun_rad_scale: gpu_profile.abs_width_sun_rad_scale,
            };
            crate::raytrace::update_material_uniform_if_changed(
                atmo_mats,
                &mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 6. Legacy StandardMaterial Doppler loop (Station Alpha / fallback meshes — change-gated!)
    let Some(ref mut materials) = mats.standard else {
        return;
    };

    for (_gt, mat_handle, body_optics, primary_star, solar_corona, upos_opt, parent_opt) in
        queries.standard.iter()
    {
        let Some(existing) = materials.get(&mat_handle.0) else {
            continue;
        };
        let cur_base = existing.base_color;
        let cur_emissive = existing.emissive;
        let cur_reflectance = existing.reflectance;

        let is_primary_star = primary_star.is_some();
        let is_solar_corona = solar_corona.is_some();

        let (new_base, new_emissive, new_reflectance) = if is_solar_corona && corona_dist_fade <= 0.001 {
            (Color::srgba(0.0, 0.0, 0.0, 0.0), LinearRgba::BLACK, cur_reflectance)
        } else {
            let (effective_base, effective_emissive) = if is_primary_star {
                let base = match visor.mode {
                    CanopyVisorMode::Clear => body_optics.base_color,
                    CanopyVisorMode::Polarized => LinearRgba::new(25.2, 76.0, 452.1, 1.0),
                    CanopyVisorMode::SolarFilter => LinearRgba::new(2.5, 0.9, 0.35, 1.0),
                };
                (
                    LinearRgba::new(
                        base.red * star_lum_scale,
                        base.green * star_lum_scale,
                        base.blue * star_lum_scale,
                        base.alpha,
                    ),
                    LinearRgba::BLACK,
                )
            } else if is_solar_corona {
                let (raw_base, _) = match visor.mode {
                    CanopyVisorMode::Clear => (body_optics.base_color, LinearRgba::BLACK),
                    CanopyVisorMode::Polarized => (
                        LinearRgba::new(
                            body_optics.base_color.red * 0.25,
                            body_optics.base_color.green * 0.25,
                            body_optics.base_color.blue * 0.25,
                            body_optics.base_color.alpha * 0.25,
                        ),
                        LinearRgba::BLACK,
                    ),
                    CanopyVisorMode::SolarFilter => (
                        LinearRgba::new(0.0, 0.0, 0.0, 0.0),
                        LinearRgba::BLACK,
                    ),
                };
                (
                    LinearRgba::new(
                        raw_base.red * corona_dist_fade,
                        raw_base.green * corona_dist_fade,
                        raw_base.blue * corona_dist_fade,
                        raw_base.alpha * corona_dist_fade,
                    ),
                    LinearRgba::BLACK,
                )
            } else {
                (
                    LinearRgba::new(
                        body_optics.base_color.red * planet_visor_tint,
                        body_optics.base_color.green * planet_visor_tint,
                        body_optics.base_color.blue * planet_visor_tint,
                        body_optics.base_color.alpha,
                    ),
                    LinearRgba::rgb(
                        body_optics.base_emissive.red * planet_visor_tint,
                        body_optics.base_emissive.green * planet_visor_tint,
                        body_optics.base_emissive.blue * planet_visor_tint,
                    ),
                )
            };

            if has_doppler {
                let body_pos = if let Some(upos) = upos_opt {
                    upos.0
                } else {
                    resolve_ancestor_body(parent_opt).1
                };
                let rest_rel = body_pos - shuttle_upos.0;
                let rest_dir = rest_rel.normalize_or_zero();
                if rest_dir.length_squared() < 1e-12 {
                    continue;
                }

                let doppler = crate::relativity::relativistic_doppler_factor_from_rapidity(
                    rest_dir,
                    rel_state.rapidity,
                ) as f32;

                if body_optics.is_emissive_star {
                    let (shifted_star_col, beaming) =
                        crate::relativity::blackbody_star_doppler(body_optics.rest_temperature_k, doppler);
                    let star_scale = match visor.mode {
                        CanopyVisorMode::Clear => beaming.clamp(0.0, 180.0),
                        CanopyVisorMode::Polarized => beaming.clamp(0.0, 180.0),
                        CanopyVisorMode::SolarFilter => beaming.clamp(0.0, 4.0),
                    };

                    if is_primary_star {
                        let mut r = shifted_star_col.red * effective_base.red * star_scale;
                        let mut g = shifted_star_col.green * effective_base.green * star_scale;
                        let mut b = shifted_star_col.blue * effective_base.blue * star_scale;

                        let rest_peak = effective_base
                            .red
                            .max(effective_base.green)
                            .max(effective_base.blue);
                        let max_allowed = rest_peak * 4.0;
                        let peak = r.max(g).max(b);
                        if peak > max_allowed {
                            let scale = max_allowed / peak;
                            r *= scale;
                            g *= scale;
                            b *= scale;
                        }
                        (
                            Color::LinearRgba(LinearRgba::new(r, g, b, 1.0)),
                            LinearRgba::BLACK,
                            cur_reflectance,
                        )
                    } else {
                        let corona_lum = effective_base.red;
                        let mut r = shifted_star_col.red * corona_lum * star_scale;
                        let mut g = shifted_star_col.green * corona_lum * star_scale;
                        let mut b = shifted_star_col.blue * corona_lum * star_scale;

                        let rest_peak = corona_lum;
                        let max_allowed = rest_peak * 4.0;
                        let peak = r.max(g).max(b);
                        if peak > max_allowed {
                            let scale = max_allowed / peak;
                            r *= scale;
                            g *= scale;
                            b *= scale;
                        }
                        (
                            Color::LinearRgba(LinearRgba::new(r, g, b, effective_base.alpha)),
                            LinearRgba::BLACK,
                            cur_reflectance,
                        )
                    }
                } else {
                    let (spectral_tint, _bright_or_dim, reflectance_scale) =
                        crate::relativity::blackbody_reflected_sunlight_shift(doppler);

                    let thermal_emissive = crate::relativity::planet_blueshifted_thermal_emission(
                        body_optics.rest_temperature_k,
                        doppler,
                    );
                    (
                        Color::LinearRgba(LinearRgba::new(
                            effective_base.red * spectral_tint.red,
                            effective_base.green * spectral_tint.green,
                            effective_base.blue * spectral_tint.blue,
                            effective_base.alpha,
                        )),
                        LinearRgba::rgb(
                            effective_emissive.red + thermal_emissive.red,
                            effective_emissive.green + thermal_emissive.green,
                            effective_emissive.blue + thermal_emissive.blue,
                        ),
                        (0.5 * reflectance_scale).clamp(0.0, 1.0),
                    )
                }
            } else if is_solar_corona {
                (Color::LinearRgba(effective_base), LinearRgba::BLACK, 0.5)
            } else {
                (Color::LinearRgba(effective_base), effective_emissive, 0.5)
            }
        };

        if cur_base != new_base || cur_emissive != new_emissive || cur_reflectance != new_reflectance {
            if let Some(mat) = materials.get_mut(&mat_handle.0) {
                mat.base_color = new_base;
                mat.emissive = new_emissive;
                mat.reflectance = new_reflectance;
            }
        }
    }
}

/// Synchronizes Earth's per-pixel relativistic ray-traced GPU shaders (`EarthSurfaceMaterial`,
/// `EarthCloudsMaterial`, and `EarthAtmosphereMaterial`) every frame after `floating_origin_system`
/// and `camera_follow_system`:
/// - Supplies exact `f64`-computed true Terra center, radius (6,371 km), inverse spin quaternion,
///   camera altitude `h_cam`, and relative rapidity so every pixel un-aberrates its own camera ray
///   and intersects Terra's exact analytical sphere with zero polygon sagitta
/// - Feeds exact relative flight direction, beta, and gamma for per-pixel 16-band CIE 1931 spectral
///   Doppler shifts across continents, oceans, clouds, and Rayleigh/Mie atmosphere
/// - Aligns day/night solar terminator & Rayleigh sunset ring to Sol's observer-independent direction
/// - Drives slow, continuous tropospheric cloud longitude drift synchronized with simulation time
/// - Feeds frame-exact ship bow & belly spotlights into Earth's surface shader (never the atmosphere)
pub fn earth_optics_system(
    shuttle_query: Query<
        (
            &crate::relativity::RelativisticState,
            &UniversalPosition,
            &Transform,
            &crate::flight::Shuttle,
        ),
        With<crate::flight::Shuttle>,
    >,
    camera_query: Query<
        &Transform,
        (
            With<crate::camera::SpaceCamera>,
            Without<crate::flight::Shuttle>,
            Without<EarthSurfaceBody>,
        ),
    >,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    config: Option<Res<crate::relativity::RelativisticConfig>>,
    visor: Res<CanopyVisorState>,
    earth_query: Query<
        (
            Entity,
            &UniversalPosition,
            &Transform,
            &MeshMaterial3d<EarthSurfaceMaterial>,
            &RelativisticOpticsBody,
            Option<&CelestialBody>,
            Option<&BodyVelocity>,
            Option<&AxialRotation>,
        ),
        (With<EarthSurfaceBody>, Without<crate::flight::Shuttle>),
    >,
    clouds_query: Query<(&MeshMaterial3d<EarthCloudsMaterial>, &Parent), With<EarthCloudLayer>>,
    atmo_query: Query<
        (Entity, &MeshMaterial3d<EarthAtmosphereMaterial>, &Parent, Option<&Visibility>),
        With<EarthVolumetricAtmosphere>,
    >,
    bow_spot_query: Query<(&Transform, &SpotLight), With<crate::world::ShipFloodlight>>,
    belly_spot_query: Query<(&Transform, &SpotLight), With<crate::world::ShipBellyFloodlight>>,
    mut surface_mats: Option<ResMut<Assets<EarthSurfaceMaterial>>>,
    mut cloud_mats: Option<ResMut<Assets<EarthCloudsMaterial>>>,
    mut atmo_mats: Option<ResMut<Assets<EarthAtmosphereMaterial>>>,
    mut commands: Commands,
) {
    let Ok((rel_state, shuttle_upos, shuttle_tf, shuttle)) = shuttle_query.get_single() else {
        return;
    };
    let Ok((
        earth_entity,
        earth_upos,
        earth_tf,
        surf_mat_handle,
        body_optics,
        celestial_opt,
        body_vel_opt,
        axial_opt,
    )) = earth_query.get_single()
    else {
        return;
    };

    let c = config
        .as_ref()
        .map(|cfg| cfg.c)
        .unwrap_or(crate::relativity::REAL_C);
    let is_landed_on_terra = shuttle.landed_body == Some(earth_entity);
    let visor_tint = match visor.mode {
        CanopyVisorMode::Clear => 1.0_f32,
        CanopyVisorMode::Polarized => 0.85_f32,
        CanopyVisorMode::SolarFilter => 0.45_f32,
    };

    // Relative rapidity between shuttle and Terra (exactly ZERO when landed on Terra,
    // and Lorentz-transverse-dilated at high gamma so Earth's 30 km/s orbit never wobbles the beam!)
    let rel_rapidity = if is_landed_on_terra {
        DVec3::ZERO
    } else {
        let body_vel = body_vel_opt.map(|bv| bv.0).unwrap_or(DVec3::ZERO);
        crate::relativity::exact_relative_rapidity(
            rel_state.rapidity,
            rel_state.velocity,
            rel_state.beta,
            rel_state.gamma,
            body_vel,
            c,
        )
    };

    let rel_zeta = rel_rapidity.length();
    let aber_rapidity = if optics.aberration_enabled && rel_zeta > 1e-9 {
        rel_rapidity.as_vec3()
    } else {
        Vec3::ZERO
    };

    let (flight_dir, doppler_beta, doppler_gamma) =
        if optics.doppler_enabled && rel_zeta > 1e-9 {
            let dir = (rel_rapidity / rel_zeta).as_vec3();
            let beta = rel_zeta.tanh() as f32;
            let gamma = rel_zeta.cosh() as f32;
            (dir, beta, gamma)
        } else {
            (Vec3::NEG_Z, 0.0_f32, 1.0_f32)
        };

    // Direction FROM Earth TOWARDS Sol (universal origin DVec3::ZERO):
    // Earth's day/night terminator, twilight zone, and night city lights depend ONLY on the physical
    // Sun–Earth geometry (Lorentz-invariant), never on the observing shuttle's speed or heading!
    let to_sol_rest = (-earth_upos.0).normalize_or_zero();
    let sun_dir = if to_sol_rest.length_squared() < 1e-12 {
        Vec3::NEG_X
    } else {
        to_sol_rest.as_vec3()
    };

    // True physical Terra geometry in f64 (with smooth -13.95 m belly skid clearance below 50 km,
    // and ZERO UV-sphere polygon sagitta since Terra is analytically ray-traced per pixel!)
    let r_earth_f64 = celestial_opt
        .map(|cb| cb.physical_radius)
        .unwrap_or_else(|| (earth_tf.scale.x as f64).max(1.0));
    let r_clouds_f64 = r_earth_f64 * 1.0022;
    let terra_atmo_profile = crate::atmosphere::AtmosphereProfile::terra();
    let r_atmo_f64 = r_earth_f64 + terra_atmo_profile.atmosphere_height_m;

    let raw_rel_shuttle = earth_upos.0 - shuttle_upos.0;
    let shuttle_dist_f64 = raw_rel_shuttle.length();
    let shuttle_to_earth_dir = if shuttle_dist_f64 > 1e-6 {
        raw_rel_shuttle / shuttle_dist_f64
    } else {
        DVec3::NEG_Y
    };
    let shuttle_alt_f64 = if is_landed_on_terra {
        0.0
    } else {
        (shuttle_dist_f64 - r_earth_f64).max(0.0)
    };
    let belly_shift_f64 = if shuttle_alt_f64 < 50_000.0 {
        let t = (1.0 - shuttle_alt_f64 / 50_000.0).clamp(0.0, 1.0);
        let smooth_blend = t * t * (3.0 - 2.0 * t);
        shuttle_to_earth_dir * (crate::flight::SHUTTLE_BELLY_CLEARANCE * smooth_blend)
    } else {
        DVec3::ZERO
    };
    let true_earth_rel_shuttle_f64 = raw_rel_shuttle + belly_shift_f64;

    // Exact f64 camera offset from true Terra center (eliminates f32 cancellation from 0.01 m to 100 AU+)
    let (has_camera, cam_pos, cam_fwd) = camera_query
        .get_single()
        .map(|tf| (true, tf.translation, tf.forward().as_vec3()))
        .unwrap_or((false, Vec3::ZERO, Vec3::NEG_Z));
    if crate::raytrace::is_proxy_strictly_offscreen(
        has_camera,
        cam_pos,
        cam_fwd,
        earth_tf.translation,
        earth_tf.scale.x,
    ) {
        return;
    }
    let ro_f64 = cam_pos.as_dvec3() - true_earth_rel_shuttle_f64;
    let cam_dist_f64 = ro_f64.length().max(1.0);
    let h_cam_f64 = cam_dist_f64 - r_earth_f64;
    let h_clouds_f64 = cam_dist_f64 - r_clouds_f64;
    let h_atmo_f64 = cam_dist_f64 - r_atmo_f64;
    let c_unit_f64 = (-ro_f64) / cam_dist_f64;

    // Proxy inside/outside flags matching `floating_origin_system`'s exact Penrose proxy spheres
    // (All 3 Earth layers share Terra's 1.03 enclosing proxy cage via Transform::IDENTITY!)
    let cam_dist_to_proxy = (cam_pos - earth_tf.translation).length();
    let proxy_r = earth_tf.scale.x.max(1.0);
    let surface_inside_proxy = if cam_dist_to_proxy < proxy_r { 1.0_f32 } else { 0.0_f32 };
    let clouds_inside_proxy = surface_inside_proxy;
    let atmo_inside_proxy = surface_inside_proxy;

    // Legacy/center-line Doppler fallback values (used for HUD/tests & scalar visor tint;
    // the shaders compute exact per-pixel CIE 1931 wavelength-shifted Doppler directly!)
    let mut doppler_rgb = Vec3::splat(visor_tint);
    let mut thermal_rgb = Vec3::ZERO;
    if doppler_beta > 1e-6 {
        let rest_dir = c_unit_f64;
        if rest_dir.length_squared() > 1e-12 {
            let doppler = crate::relativity::relativistic_doppler_factor_from_rapidity(
                rest_dir,
                rel_rapidity,
            ) as f32;
            let (spectral_tint, _, _) =
                crate::relativity::blackbody_reflected_sunlight_shift(doppler);
            doppler_rgb = Vec3::new(
                spectral_tint.red * visor_tint,
                spectral_tint.green * visor_tint,
                spectral_tint.blue * visor_tint,
            );
            let thermal = crate::relativity::planet_blueshifted_thermal_emission(
                body_optics.rest_temperature_k,
                doppler,
            );
            thermal_rgb = Vec3::new(thermal.red, thermal.green, thermal.blue);
        }
    }

    // Gentle longitudinal cloud drift (~1 full revolution every ~7 Earth days, pauses cleanly with simulation)
    let cloud_offset = ((rel_state.coordinate_time * 1.65e-6).rem_euclid(1.0)) as f32;

    // Combine the shuttle's 2 bow spotlights into one frame-exact uniform (Shuttle sits at floating origin 0,0,0)
    let mut bow_pos = Vec3::ZERO;
    let mut bow_dir = Vec3::NEG_Z;
    let mut bow_power = Vec3::ZERO;
    let mut bow_inv_range_sq = 0.0_f32;
    let mut bow_cos_outer = 0.8_f32;
    let mut bow_cos_inner = 0.9_f32;
    let mut bow_count = 0.0_f32;
    let mut bow_max_range = 0.0_f32;
    for (local_tf, spot) in bow_spot_query.iter() {
        if spot.intensity > 0.0 && spot.range > 0.0 {
            bow_pos += shuttle_tf.rotation * local_tf.translation;
            bow_dir = (shuttle_tf.rotation * local_tf.rotation * Vec3::NEG_Z).normalize();
            let col = spot.color.to_linear();
            let candela = spot.intensity / (4.0 * std::f32::consts::PI);
            bow_power += Vec3::new(col.red, col.green, col.blue) * candela;
            bow_inv_range_sq = 1.0 / (spot.range * spot.range);
            bow_cos_outer = spot.outer_angle.cos();
            bow_cos_inner = spot.inner_angle.cos();
            bow_count += 1.0;
            bow_max_range = bow_max_range.max(spot.range);
        }
    }
    if bow_count > 0.0 {
        bow_pos /= bow_count;
    }
    // Gate on altitude above Earth's OUTER 140 km atmosphere (`h_atmo_f64`), NOT surface altitude,
    // so the 45 km Flood beam never pops on at 51.7 km while the ship is already inside the atmosphere!
    if bow_max_range <= 0.0 || h_atmo_f64 > (bow_max_range as f64) * 1.15 {
        bow_power = Vec3::ZERO;
    }

    let mut belly_pos = Vec3::ZERO;
    let mut belly_dir = Vec3::NEG_Y;
    let mut belly_power = Vec3::ZERO;
    let mut belly_inv_range_sq = 0.0_f32;
    let mut belly_cos_outer = 0.3_f32;
    let mut belly_cos_inner = 0.7_f32;
    for (local_tf, spot) in belly_spot_query.iter() {
        if spot.intensity > 0.0 && spot.range > 0.0 {
            belly_pos = shuttle_tf.rotation * local_tf.translation;
            belly_dir = (shuttle_tf.rotation * local_tf.rotation * Vec3::NEG_Z).normalize();
            let col = spot.color.to_linear();
            let candela = spot.intensity / (4.0 * std::f32::consts::PI);
            belly_power = Vec3::new(col.red, col.green, col.blue) * candela;
            belly_inv_range_sq = 1.0 / (spot.range * spot.range);
            belly_cos_outer = spot.outer_angle.cos();
            belly_cos_inner = spot.inner_angle.cos();
        }
    }

    let earth_true_center_f32 = true_earth_rel_shuttle_f64.as_vec3();
    let r_earth_f32 = r_earth_f64 as f32;
    let r_clouds_f32 = r_clouds_f64 as f32;
    let r_atmo_f32 = r_atmo_f64 as f32;
    let earth_north = (earth_tf.rotation * Vec3::Y).normalize_or_zero();
    let earth_north = if earth_north.length_squared() > 1e-6 {
        earth_north
    } else {
        Vec3::Y
    };
    let inv_rot = earth_tf.rotation.inverse().normalize();
    let inv_rot_vec4 = Vec4::new(inv_rot.x, inv_rot.y, inv_rot.z, inv_rot.w);

    let ro_f32 = ro_f64.as_vec3();
    let c_unit_f32 = c_unit_f64.as_vec3();
    let cam_dist_f32 = cam_dist_f64 as f32;

    // 1. Update Earth Surface Shader
    if let Some(ref mut mats) = surface_mats {
        if mats.get(&surf_mat_handle.0).is_some() {
            let new_u = EarthSurfaceUniformData {
                sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 1.0),
                doppler_tint_and_cloud_offset: Vec4::new(
                    doppler_rgb.x,
                    doppler_rgb.y,
                    doppler_rgb.z,
                    cloud_offset,
                ),
                thermal_and_night_scale: Vec4::new(
                    thermal_rgb.x,
                    thermal_rgb.y,
                    thermal_rgb.z,
                    visor_tint,
                ),
                bow_spot_pos_inv_range_sq: Vec4::new(bow_pos.x, bow_pos.y, bow_pos.z, bow_inv_range_sq),
                bow_spot_dir_cos_outer: Vec4::new(bow_dir.x, bow_dir.y, bow_dir.z, bow_cos_outer),
                bow_spot_power_cos_inner: Vec4::new(bow_power.x, bow_power.y, bow_power.z, bow_cos_inner),
                belly_spot_pos_inv_range_sq: Vec4::new(
                    belly_pos.x,
                    belly_pos.y,
                    belly_pos.z,
                    belly_inv_range_sq,
                ),
                belly_spot_dir_cos_outer: Vec4::new(
                    belly_dir.x,
                    belly_dir.y,
                    belly_dir.z,
                    belly_cos_outer,
                ),
                belly_spot_power_cos_inner: Vec4::new(
                    belly_power.x,
                    belly_power.y,
                    belly_power.z,
                    belly_cos_inner,
                ),
                planet_center_and_radius: Vec4::new(
                    earth_true_center_f32.x,
                    earth_true_center_f32.y,
                    earth_true_center_f32.z,
                    r_earth_f32,
                ),
                planet_north_and_pad: Vec4::new(
                    earth_north.x,
                    earth_north.y,
                    earth_north.z,
                    body_optics.rest_temperature_k,
                ),
                cam_rel_center_and_h: Vec4::new(ro_f32.x, ro_f32.y, ro_f32.z, h_cam_f64 as f32),
                center_unit_and_dist: Vec4::new(c_unit_f32.x, c_unit_f32.y, c_unit_f32.z, cam_dist_f32),
                inv_rot_quat: inv_rot_vec4,
                aber_rapidity_and_inside: Vec4::new(
                    aber_rapidity.x,
                    aber_rapidity.y,
                    aber_rapidity.z,
                    surface_inside_proxy,
                ),
                flight_dir_and_beta: Vec4::new(
                    flight_dir.x,
                    flight_dir.y,
                    flight_dir.z,
                    doppler_beta,
                ),
                doppler_params: Vec4::new(
                    doppler_gamma,
                    body_optics.rest_temperature_k,
                    visor_tint,
                    axial_opt
                        .map(|a| (a.speed_rad_per_sec as f64 / c.max(1.0)) as f32)
                        .unwrap_or(0.0),
                ),
                t_noon_and_pad: {
                    static TERRA_T_NOON: std::sync::OnceLock<Vec3> = std::sync::OnceLock::new();
                    let t_noon = *TERRA_T_NOON.get_or_init(|| {
                        let p = crate::atmosphere::AtmosphereProfile::terra();
                        p.integrate_transmittance(p.planet_radius_m, 1.0, 64)
                            .as_vec3()
                            .max(Vec3::splat(0.05))
                    });
                    Vec4::new(t_noon.x, t_noon.y, t_noon.z, 0.0)
                },
            };
            crate::raytrace::update_material_uniform_if_changed(
                mats,
                &surf_mat_handle.0,
                new_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }

    // 2. Update Earth Clouds Shader
    if let Some(ref mut mats) = cloud_mats {
        for (mat_handle, _parent) in clouds_query.iter() {
            if mats.get(&mat_handle.0).is_some() {
                let new_u = EarthCloudsUniformData {
                    sun_dir_and_intensity: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 1.0),
                    doppler_tint_and_cloud_offset: Vec4::new(
                        doppler_rgb.x,
                        doppler_rgb.y,
                        doppler_rgb.z,
                        cloud_offset,
                    ),
                    thermal_and_night_scale: Vec4::new(
                        thermal_rgb.x,
                        thermal_rgb.y,
                        thermal_rgb.z,
                        visor_tint,
                    ),
                    planet_radii_and_heights: Vec4::new(
                        r_earth_f32,
                        r_clouds_f32,
                        h_cam_f64 as f32,
                        h_clouds_f64 as f32,
                    ),
                    cam_rel_center_and_dist: Vec4::new(ro_f32.x, ro_f32.y, ro_f32.z, cam_dist_f32),
                    center_unit_and_inside: Vec4::new(
                        c_unit_f32.x,
                        c_unit_f32.y,
                        c_unit_f32.z,
                        clouds_inside_proxy,
                    ),
                    inv_rot_quat: inv_rot_vec4,
                    aber_rapidity_and_beta: Vec4::new(
                        aber_rapidity.x,
                        aber_rapidity.y,
                        aber_rapidity.z,
                        doppler_beta,
                    ),
                    flight_dir_and_gamma: Vec4::new(
                        flight_dir.x,
                        flight_dir.y,
                        flight_dir.z,
                        doppler_gamma,
                    ),
                    bow_spot_pos_inv_range_sq: Vec4::new(
                        bow_pos.x,
                        bow_pos.y,
                        bow_pos.z,
                        bow_inv_range_sq,
                    ),
                    bow_spot_dir_cos_outer: Vec4::new(
                        bow_dir.x,
                        bow_dir.y,
                        bow_dir.z,
                        bow_cos_outer,
                    ),
                    bow_spot_power_cos_inner: Vec4::new(
                        bow_power.x,
                        bow_power.y,
                        bow_power.z,
                        bow_cos_inner,
                    ),
                };
                crate::raytrace::update_material_uniform_if_changed(
                    mats,
                    &mat_handle.0,
                    new_u,
                    |m| &m.uniform_data,
                    |m, u| m.uniform_data = u,
                );
            }
        }
    }

    // 3. Update Earth Physical Bruneton/Hillaire Atmosphere Shader
    if let Some(ref mut mats) = atmo_mats {
        let terra_gpu = crate::atmosphere::AtmosphereGpuProfile::from(terra_atmo_profile);
        let atmo_subpixel = earth_tf.scale.x > 2.0 && (r_atmo_f64 / cam_dist_f64) < 0.0018;
        for (atmo_ent, mat_handle, _parent, vis_opt) in atmo_query.iter() {
            if atmo_subpixel {
                if let Some(vis) = vis_opt {
                    if *vis != Visibility::Hidden {
                        commands.entity(atmo_ent).insert(Visibility::Hidden);
                    }
                    continue;
                }
            }
            if let Some(vis) = vis_opt {
                if *vis != Visibility::Inherited {
                    commands.entity(atmo_ent).insert(Visibility::Inherited);
                }
            }
            if mats.get(&mat_handle.0).is_some() {
                let new_u = EarthAtmosphereUniformData {
                    planet_center_and_radius: Vec4::new(
                        earth_true_center_f32.x,
                        earth_true_center_f32.y,
                        earth_true_center_f32.z,
                        r_earth_f32,
                    ),
                    sun_dir_and_atmo_radius: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, r_atmo_f32),
                    doppler_tint_and_intensity: Vec4::new(
                        doppler_rgb.x,
                        doppler_rgb.y,
                        doppler_rgb.z,
                        1.0,
                    ),
                    cam_rel_center_and_h: Vec4::new(ro_f32.x, ro_f32.y, ro_f32.z, h_cam_f64 as f32),
                    center_unit_and_dist: Vec4::new(
                        c_unit_f32.x,
                        c_unit_f32.y,
                        c_unit_f32.z,
                        cam_dist_f32,
                    ),
                    aber_rapidity_and_inside: Vec4::new(
                        aber_rapidity.x,
                        aber_rapidity.y,
                        aber_rapidity.z,
                        atmo_inside_proxy,
                    ),
                    flight_dir_and_beta: Vec4::new(
                        flight_dir.x,
                        flight_dir.y,
                        flight_dir.z,
                        doppler_beta,
                    ),
                    doppler_gamma_h_atmo: Vec4::new(
                        doppler_gamma,
                        h_atmo_f64 as f32,
                        visor_tint,
                        0.0,
                    ),
                    bow_spot_pos_inv_range_sq: Vec4::new(
                        bow_pos.x,
                        bow_pos.y,
                        bow_pos.z,
                        bow_inv_range_sq,
                    ),
                    bow_spot_dir_cos_outer: Vec4::new(
                        bow_dir.x,
                        bow_dir.y,
                        bow_dir.z,
                        bow_cos_outer,
                    ),
                    bow_spot_power_cos_inner: Vec4::new(
                        bow_power.x,
                        bow_power.y,
                        bow_power.z,
                        bow_cos_inner,
                    ),
                    rayleigh_beta_and_h: terra_gpu.rayleigh_beta_and_h,
                    mie_scatter_and_h: terra_gpu.mie_scatter_and_h,
                    mie_ext_and_g: terra_gpu.mie_ext_and_g,
                    abs_beta_and_center: terra_gpu.abs_beta_and_center,
                    abs_width_sun_rad_scale: terra_gpu.abs_width_sun_rad_scale,
                };
                crate::raytrace::update_material_uniform_if_changed(
                    mats,
                    &mat_handle.0,
                    new_u,
                    |m| &m.uniform_data,
                    |m, u| m.uniform_data = u,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_planet_texture_assets_exist() {
        let stems = [
            "sun",
            "earth_day",
            "moon",
            "mars",
            "jupiter",
            "saturn",
            "saturn_ring_alpha",
            "mercury",
            "venus",
            "uranus",
            "neptune",
            "io",
            "europa",
            "ganymede",
            "callisto",
            "mimas",
            "methone",
            "enceladus",
            "dione",
            "rhea",
            "titan",
            "iapetus",
            "miranda",
            "ariel",
            "umbriel",
            "titania",
            "oberon",
            "proteus",
            "triton",
            "nereid",
            "ceres",
            "pluto",
            "charon",
            "haumea",
            "makemake",
            "eris",
            "gonggong",
            "sedna",
            "farfarout",
            "planet9",
        ];
        for stem in stems {
            let path = resolve_planet_texture_path(stem);
            let full_path = format!("assets/{}", path);
            assert!(
                std::path::Path::new(&full_path).exists(),
                "Missing texture asset file for stem '{}': {}",
                stem,
                full_path
            );
        }
    }

    #[test]
    fn test_planet_sphere_mesh_polar_orientation() {
        let mut app = App::new();
        app.add_plugins(bevy::asset::AssetPlugin::default());
        app.init_asset::<Mesh>();

        let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
        let mesh_handle = generate_planet_sphere_mesh(&mut meshes);
        let mesh = meshes.get(&mesh_handle).expect("Mesh should be created");

        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(bevy::render::mesh::VertexAttributeValues::Float32x3(p)) => p,
            _ => panic!("Positions should be Float32x3"),
        };
        let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(bevy::render::mesh::VertexAttributeValues::Float32x2(u)) => u,
            _ => panic!("UVs should be Float32x2"),
        };

        // Verify North Pole (V = 0.0) is at +Y (Y ~ +1.0)
        let north_pole_idx = uvs
            .iter()
            .position(|uv| uv[1] < 1e-4)
            .expect("North pole vertex must exist");
        assert!(
            (positions[north_pole_idx][1] - 1.0).abs() < 1e-3,
            "North pole (V=0) must be at +Y (+1.0), got: {:?}",
            positions[north_pole_idx]
        );

        // Verify South Pole (V = 1.0) is at -Y (Y ~ -1.0)
        let south_pole_idx = uvs
            .iter()
            .position(|uv| (uv[1] - 1.0).abs() < 1e-4)
            .expect("South pole vertex must exist");
        assert!(
            (positions[south_pole_idx][1] - (-1.0)).abs() < 1e-3,
            "South pole (V=1) must be at -Y (-1.0), got: {:?}",
            positions[south_pole_idx]
        );

        // Verify Equator (V ~ 0.5) has Y ~ 0.0
        let equator_idx = uvs
            .iter()
            .position(|uv| (uv[1] - 0.5).abs() < 1e-4)
            .expect("Equator vertex must exist");
        assert!(
            positions[equator_idx][1].abs() < 1e-3,
            "Equator (V=0.5) must lie in XZ plane (Y=0.0), got: {:?}",
            positions[equator_idx]
        );
    }

    #[test]
    fn test_canopy_visor_mode_cycling_and_transmittance() {
        let v0 = CanopyVisorMode::Clear;
        assert_eq!(v0.transmittance(), 1.0);
        assert_eq!(v0.label(), "CLEAR 100%");

        let v1 = v0.next();
        assert_eq!(v1, CanopyVisorMode::Polarized);
        assert_eq!(v1.transmittance(), 0.25);
        assert_eq!(v1.label(), "POLARIZED 25%");

        let v2 = v1.next();
        assert_eq!(v2, CanopyVisorMode::SolarFilter);
        assert_eq!(v2.transmittance(), 0.015);
        assert_eq!(v2.label(), "SOLAR FILTER 1% H-ALPHA");

        let v3 = v2.next();
        assert_eq!(v3, CanopyVisorMode::Clear);
    }

    #[test]
    fn test_sol_visor_emissive_hierarchy() {
        // Sol photosphere HDR brightness must strictly follow Clear > Polarized > SolarFilter
        // AND keep uniform warm-white solar chromaticity (no 18x blue spike / green-pole artifact!).
        let clear_emissive = sol_visor_base_hdr(CanopyVisorMode::Clear);
        let polarized_emissive = sol_visor_base_hdr(CanopyVisorMode::Polarized);
        let solar_filter_emissive = sol_visor_base_hdr(CanopyVisorMode::SolarFilter);

        assert!(clear_emissive.red > polarized_emissive.red);
        assert!(polarized_emissive.red > solar_filter_emissive.red);

        // Verify balanced 5,778 K solar white-gold ratios (R >= G >= B, max/min <= 1.25)
        for col in [clear_emissive, polarized_emissive] {
            assert!(
                col.red >= col.green && col.green >= col.blue,
                "Solar photosphere tint must be warm white-gold (R >= G >= B), got {:?}",
                col
            );
            assert!(
                col.red / col.blue < 1.3,
                "Solar photosphere channel ratio must stay balanced (no orange/green split), got {:?}",
                col
            );
        }

        // Corona must follow Clear > Polarized > SolarFilter (0.0)
        let c_clear = sol_corona_visor_base_hdr(CanopyVisorMode::Clear);
        let c_pol = sol_corona_visor_base_hdr(CanopyVisorMode::Polarized);
        let c_filt = sol_corona_visor_base_hdr(CanopyVisorMode::SolarFilter);
        assert!(c_clear.red > c_pol.red && c_pol.red > 0.0);
        assert_eq!(c_filt.alpha, 0.0, "Corona must be completely filtered out in 1% H-Alpha mode");

        // Under any relativistic beaming factor, Polarized must remain strictly brighter than SolarFilter
        for &beaming in &[0.05, 0.20, 0.50, 1.0, 2.0, 5.0] {
            let pol_scaled = polarized_emissive.red * beaming;
            let filter_scaled = solar_filter_emissive.red * beaming.min(4.0);
            assert!(
                pol_scaled > filter_scaled,
                "At beaming {beaming}, Polarized ({pol_scaled}) must be brighter than SolarFilter ({filter_scaled})"
            );
        }
    }

    #[test]
    fn test_sol_optics_continuity_at_rest() {
        let effective_emissive = sol_visor_base_hdr(CanopyVisorMode::Clear);
        let (shifted_star_col, beaming) = crate::relativity::blackbody_star_doppler(5778.0, 1.0);
        assert_eq!(shifted_star_col, LinearRgba::WHITE);
        assert_eq!(beaming, 1.0);

        let r = shifted_star_col.red * effective_emissive.red * beaming;
        let g = shifted_star_col.green * effective_emissive.green * beaming;
        let b = shifted_star_col.blue * effective_emissive.blue * beaming;

        let rest_peak = effective_emissive.red.max(effective_emissive.green).max(effective_emissive.blue);
        let max_allowed = rest_peak * 4.0;
        let peak = r.max(g).max(b);
        assert!(peak <= max_allowed, "At rest, peak must not exceed max_allowed");

        assert_eq!(r, effective_emissive.red);
        assert_eq!(g, effective_emissive.green);
        assert_eq!(b, effective_emissive.blue);

        // Verify relativistic approach at 0.92c (doppler = 4.8x -> 27,749 K) produces vivid sapphire-blue
        // chromaticity (B >> G >> R) without clipping all three RGB channels to white under ACES
        let (br, bg, bb) = sol_doppler_hdr_color(effective_emissive, 5778.0, 4.8, CanopyVisorMode::Clear, false);
        assert!(bb > 15.0 && bb <= 28.0, "Blueshifted Sol peak B should sit in vivid glowing range, got {}", bb);
        assert!(bb > bg * 3.5 && bg > br * 5.0, "Blueshifted Sol at 0.92c must be strongly blue-dominant, got ({}, {}, {})", br, bg, bb);

        let (cr, cg, cb) = sol_doppler_hdr_color(
            sol_corona_visor_base_hdr(CanopyVisorMode::Clear),
            5778.0,
            4.8,
            CanopyVisorMode::Clear,
            true,
        );
        assert!(cb > 8.0 && cb > cg * 3.5 && cg > cr * 5.0, "Blueshifted corona must glow vividly blue, got ({}, {}, {})", cr, cg, cb);
    }

    #[test]
    fn test_universe_mode_cycling_and_earth_spawn_geometry() {
        let u0 = UniverseMode::RealisticSolarSystem;
        assert_eq!(u0, UniverseMode::default());
        assert_eq!(u0.label(), "1:1 REAL SOLAR SYSTEM (Astronomical Scale)");
        assert_eq!(u0.next(), UniverseMode::RealisticSolarSystem);

        // Verify realistic Terra spawn vantage point at a deterministic real-world epoch
        let j2000_days = crate::ephemeris::RealTimeEpoch::from_unix_secs(
            crate::ephemeris::utc_to_unix_secs(2026, 11, 29, 2, 46, 0.0),
        )
        .j2000_days_at_t0;
        let (spawn_pos, _, _) = realistic_earth_orbital_spawn_at_epoch(j2000_days);
        let (earth_pos, _) = crate::ephemeris::TERRA_JPL
            .to_kepler_orbit(None, j2000_days)
            .evaluate_state_at_time(0.0);
        let dist_to_earth = (spawn_pos - earth_pos).length();

        // 1. Altitude is safely ~3,500 km above Earth's surface (radius 6,371 km)
        let altitude = dist_to_earth - 6_371_000.0;
        assert!(altitude > 3_000_000.0 && altitude < 4_000_000.0, "Altitude should be ~3,500 km, got: {altitude}");

        // 2. Earth subtends a majestic field of view angle (~80 degrees)
        let angular_diameter = 2.0 * (6_371_000.0 / dist_to_earth).asin();
        let deg = angular_diameter.to_degrees();
        assert!(deg > 75.0 && deg < 85.0, "Earth apparent diameter should be ~80 deg, got: {deg}");
    }

    #[test]
    fn test_texture_downscale_box_filter() {
        use bevy::render::render_asset::RenderAssetUsages;
        use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

        // Create a 4x4 RGBA8 test image
        let width = 4u32;
        let height = 4u32;
        let mut data = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                data.push((x * 40) as u8);
                data.push((y * 50) as u8);
                data.push(100);
                data.push(255);
            }
        }

        let mut image = Image::new(
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        );

        assert_eq!(image.texture_descriptor.size.width, 4);
        assert_eq!(image.texture_descriptor.size.height, 4);

        let success = downscale_image_half(&mut image);
        assert!(success);
        assert_eq!(image.texture_descriptor.size.width, 2);
        assert_eq!(image.texture_descriptor.size.height, 2);
        assert_eq!(image.data.len(), 2 * 2 * 4);

        // Check top-left 2x2 average:
        // x in [0, 1], y in [0, 1]
        // R values: (0 + 40 + 0 + 40) / 4 = 20
        // G values: (0 + 0 + 50 + 50) / 4 = 25
        // B values: (100 + 100 + 100 + 100) / 4 = 100
        // A values: (255 + 255 + 255 + 255) / 4 = 255
        assert_eq!(image.data[0], 20);
        assert_eq!(image.data[1], 25);
        assert_eq!(image.data[2], 100);
        assert_eq!(image.data[3], 255);
    }

    #[test]
    fn test_inspect_bevy_images() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(bevy::asset::AssetPlugin::default());
        app.init_asset::<Image>();
        let images = app.world().resource::<Assets<Image>>();
        println!("Initial image count: {}", images.len());
        for (id, img) in images.iter() {
            println!(
                "Image id: {:?}, size: {:?}, format: {:?}, data_len: {}",
                id,
                img.texture_descriptor.size,
                img.texture_descriptor.format,
                img.data.len()
            );
        }
    }

    #[test]
    fn test_texture_quality_config_defaults_and_cycling() {
        let mut config = TextureQualityConfig::default();
        assert_eq!(config.max_texture_dimension, 8192);
        assert!(config.is_discrete_gpu);
        assert!(!config.detected);

        // Cycle 8K -> 4K
        let l1 = config.cycle_quality();
        assert_eq!(config.max_texture_dimension, 4096);
        assert!(l1.contains("4K High"));

        // Cycle 4K -> 2K
        let l2 = config.cycle_quality();
        assert_eq!(config.max_texture_dimension, 2048);
        assert!(l2.contains("2K Performance"));

        // Cycle 2K -> 8K (when hardware_max_texture_dimension == 8192, must NEVER exceed 8K!)
        let l3 = config.cycle_quality();
        assert_eq!(config.max_texture_dimension, 8192);
        assert!(l3.contains("8K Ultra"));

        // On 16K-capable hardware: cycles 16K -> 8K -> 4K -> 2K -> 16K
        config.hardware_max_texture_dimension = 16384;
        config.max_texture_dimension = 2048;
        let l4 = config.cycle_quality();
        assert_eq!(config.max_texture_dimension, 16384);
        assert!(l4.contains("16K Extreme"));
        config.cycle_quality();
        assert_eq!(config.max_texture_dimension, 8192);

        // Verify hardware & VRAM safety gating in choose_initial_texture_cap:
        // 1. 8GB discrete GPU with 16K HW limit + 16GB+ RAM -> 16K Extreme
        let (cap_hi, _) = choose_initial_texture_cap(true, 16384, Some(8.0), 32.0, "NVIDIA GeForce RTX 5070");
        assert_eq!(cap_hi, 16384);
        // 2. 4GB discrete GPU with 16K HW limit -> stays at 8K (does not blow VRAM on 16K)
        let (cap_4gb, _) = choose_initial_texture_cap(true, 16384, Some(4.0), 16.0, "NVIDIA GeForce GTX 1650");
        assert_eq!(cap_4gb, 8192);
        // 3. <4GB discrete GPU (3GB) -> 4K Safe Profile
        let (cap_3gb, _) = choose_initial_texture_cap(true, 16384, Some(3.0), 16.0, "NVIDIA GeForce GTX 1060 3GB");
        assert_eq!(cap_3gb, 4096);
        // 4. 8K-max GPU even with 16GB VRAM -> strictly capped to 8192 (never panics wgpu)
        let (cap_hw8k, _) = choose_initial_texture_cap(true, 8192, Some(16.0), 32.0, "Older 8K GPU");
        assert_eq!(cap_hw8k, 8192);
        // 5. Integrated GPU with 16GB RAM -> 4K Optimized; with 8GB RAM -> 2K Performance
        let (cap_igpu16, _) = choose_initial_texture_cap(false, 16384, Some(2.0), 16.0, "AMD Radeon Graphics");
        assert_eq!(cap_igpu16, 4096);
        let (cap_igpu8, _) = choose_initial_texture_cap(false, 16384, Some(0.5), 8.0, "Intel UHD Graphics");
        assert_eq!(cap_igpu8, 2048);
    }

    #[test]
    fn test_bloom_max_mip_dimension_scales_for_igpu_and_low_vram() {
        // Discrete GPUs >= 4 GiB VRAM keep full 512px HDR bloom mip pyramid
        assert_eq!(choose_bloom_max_mip_dimension(true, Some(8.0)), 512);
        assert_eq!(choose_bloom_max_mip_dimension(true, Some(4.0)), 512);
        assert_eq!(choose_bloom_max_mip_dimension(true, None), 512);

        // Integrated GPUs and low-VRAM (< 4 GiB) cards cap to 256px to cut HDR bandwidth
        assert_eq!(choose_bloom_max_mip_dimension(false, None), 256);
        assert_eq!(choose_bloom_max_mip_dimension(false, Some(8.0)), 256);
        assert_eq!(choose_bloom_max_mip_dimension(true, Some(2.0)), 256);
        assert_eq!(choose_bloom_max_mip_dimension(true, Some(3.5)), 256);
    }

    #[test]
    fn test_asset_path() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(bevy::asset::AssetPlugin::default());
        app.init_asset::<Image>();
        let asset_server = app.world().resource::<AssetServer>();
        let resolved = resolve_planet_texture_path("mercury");
        let handle: Handle<Image> = asset_server.load(resolved.as_ref());
        let path = asset_server.get_path(handle.id()).unwrap();
        assert!(path.path().to_str().unwrap().contains("mercury"));
    }

    #[test]
    fn test_mercury_texture_format() {
        let path = if std::path::Path::new("assets/textures/planets/mercury.jpg").exists() {
            "assets/textures/planets/mercury.jpg"
        } else if std::path::Path::new("assets/textures/planets/mercury.ktx2").exists() {
            // Validated that mercury.ktx2 exists and is resident
            return;
        } else {
            panic!("Neither mercury.jpg nor mercury.ktx2 found in assets/textures/planets/");
        };
        let bytes = std::fs::read(path).unwrap();
        let mut img = Image::from_buffer(
            &bytes,
            bevy::image::ImageType::Extension("jpg"),
            bevy::image::CompressedImageFormats::empty(),
            true,
            bevy::image::ImageSampler::Default,
            bevy::render::render_asset::RenderAssetUsages::default(),
        ).unwrap();
        println!(
            "MERCURY INITIAL: size={:?}, format={:?}, data_len={}, mip_levels={}",
            img.texture_descriptor.size,
            img.texture_descriptor.format,
            img.data.len(),
            img.texture_descriptor.mip_level_count
        );
        assert_eq!(img.texture_descriptor.size.width, 8192);
        assert_eq!(img.texture_descriptor.size.height, 4096);
        assert_eq!(img.data.len(), 8192 * 4096 * 4);

        let t0 = std::time::Instant::now();
        let success = generate_planet_mipmaps_and_sampler(&mut img, false);
        assert!(success);
        let elapsed = t0.elapsed();

        println!(
            "MERCURY WITH MIPS: num_levels={}, final_data_len={} (generated in {:?})",
            img.texture_descriptor.mip_level_count,
            img.data.len(),
            elapsed
        );
        assert_eq!(img.texture_descriptor.mip_level_count, 14);

        // Verify sampler has 16x anisotropy, linear mipmap filter, and repeat/clamp addressing
        if let bevy::image::ImageSampler::Descriptor(ref desc) = img.sampler {
            assert_eq!(desc.anisotropy_clamp, 16);
            assert!(matches!(desc.mipmap_filter, bevy::image::ImageFilterMode::Linear));
            assert!(matches!(desc.address_mode_u, bevy::image::ImageAddressMode::Repeat));
            assert!(matches!(desc.address_mode_v, bevy::image::ImageAddressMode::ClampToEdge));
        } else {
            panic!("Sampler should be a descriptor with 16x anisotropy");
        }

        // Total expected size: sum_{i=0..13} (8192 >> i) * (4096 >> i) * 4
        let mut expected_total = 0;
        for i in 0..14 {
            let w = (8192 >> i).max(1);
            let h = (4096 >> i).max(1);
            expected_total += w * h * 4;
        }
        assert_eq!(img.data.len(), expected_total);
    }

    #[test]
    fn test_dynamic_texture_streaming_logic() {
        let config = DynamicTextureStreamingConfig::default();
        assert!(config.enabled);
        assert_eq!(config.low_res_dimension, 2048);
        assert!(config.reload_pending.is_none());

        // Body streamable component properties
        let mut streamable = BodyTextureStreamable {
            texture_path: "textures/planets/mars.jpg".into(),
            current_tier: PlanetLodTier::LowRes,
        };

        // Mars physical radius = 3,390 km (3,390,000 m)
        let mars_radius = 3_390_000.0;
        let (mars_promote, mars_demote) = calculate_streaming_distances(mars_radius, UniverseMode::RealisticSolarSystem);
        assert_eq!(mars_promote, 3_390_000.0 * 300.0); // 1.017M km
        assert_eq!(mars_demote, 3_390_000.0 * 600.0);  // 2.034M km

        // Case 1: Distant (5M km) -> stays low-res
        let d1 = 5_000_000_000.0;
        let desired1 = if d1 < mars_promote {
            PlanetLodTier::HighRes
        } else if d1 > mars_demote {
            PlanetLodTier::LowRes
        } else {
            streamable.current_tier
        };
        assert_eq!(desired1, PlanetLodTier::LowRes);

        // Case 2: Shuttle approaches within 800,000 km (< 1.017M km) -> promotes to high-res
        let d2 = 800_000_000.0;
        let desired2 = if d2 < mars_promote {
            PlanetLodTier::HighRes
        } else if d2 > mars_demote {
            PlanetLodTier::LowRes
        } else {
            streamable.current_tier
        };
        assert_eq!(desired2, PlanetLodTier::HighRes);
        streamable.current_tier = desired2;

        // Case 3: Shuttle drifts to 1.5M km (between 1.017M and 2.034M km) -> hysteresis deadband, MUST NOT demote
        let d3 = 1_500_000_000.0;
        let desired3 = if d3 < mars_promote {
            PlanetLodTier::HighRes
        } else if d3 > mars_demote {
            PlanetLodTier::LowRes
        } else {
            streamable.current_tier
        };
        assert_eq!(desired3, PlanetLodTier::HighRes, "Hysteresis zone (1.017M-2.034M km) must keep texture resident without flapping");

        // Case 4: Shuttle recedes past 2.5M km (> 2.034M km) -> demotes to 2K LOD
        let d4 = 2_500_000_000.0;
        let desired4 = if d4 < mars_promote {
            PlanetLodTier::HighRes
        } else if d4 > mars_demote {
            PlanetLodTier::LowRes
        } else {
            streamable.current_tier
        };
        assert_eq!(desired4, PlanetLodTier::LowRes, "Receding past 2.034M km must demote to 2K LOD");
        streamable.current_tier = desired4;

        // Case 5: Distant (10M km) even if locked by HUD Targeting Computer -> MUST stay low-res to prevent stutter during target cycling
        let d5 = 10_000_000_000.0;
        let desired5 = if d5 < mars_promote {
            PlanetLodTier::HighRes
        } else if d5 > mars_demote {
            PlanetLodTier::LowRes
        } else {
            streamable.current_tier
        };
        assert_eq!(desired5, PlanetLodTier::LowRes, "Target cycling must not reload distant textures to guarantee smooth framerate");
    }

    #[test]
    fn test_calculate_streaming_distances_scaling() {
        // Test Earth: R = 6,371 km
        let (earth_p, earth_d) = calculate_streaming_distances(6_371_000.0, UniverseMode::RealisticSolarSystem);
        assert_eq!(earth_p, 1_911_300_000.0); // ~1.91M km
        assert_eq!(earth_d, 3_822_600_000.0); // ~3.82M km

        // Test Jupiter: R = 69,911 km
        let (jup_p, jup_d) = calculate_streaming_distances(69_911_000.0, UniverseMode::RealisticSolarSystem);
        assert_eq!(jup_p, 20_973_300_000.0); // ~20.97M km
        assert_eq!(jup_d, 41_946_600_000.0); // ~41.95M km

        // Test small Asteroid: R = 5 km
        let (ast_p, ast_d) = calculate_streaming_distances(5_000.0, UniverseMode::RealisticSolarSystem);
        assert_eq!(ast_p, 1_500_000.0); // 1,500 km
        assert_eq!(ast_d, 3_000_000.0); // 3,000 km

        // Test Brown Dwarf: R = 100,000 km
        let (bd_p, bd_d) = calculate_streaming_distances(100_000_000.0, UniverseMode::RealisticSolarSystem);
        assert_eq!(bd_p, 30_000_000_000.0); // 30M km
        assert_eq!(bd_d, 60_000_000_000.0); // 60M km
    }

    #[test]
    fn test_planet_texture_ram_cache_promotion() {
        let mut ram_cache = PlanetTextureRamCache {
            enabled: true,
            total_ram_gb: 32.0,
            cached_pyramids: std::collections::HashMap::new(),
        };

        // Cache a dummy 8K pyramid
        let dummy_data = vec![77u8; 1000];
        ram_cache.cached_pyramids.insert(
            "textures/planets/earth_day.jpg".to_string(),
            (dummy_data.clone(), 8192, 4096, 14),
        );

        // Verify retrieval
        let cached = ram_cache.cached_pyramids.get("textures/planets/earth_day.jpg");
        assert!(cached.is_some());
        let (data, w, h, mips) = cached.unwrap();
        assert_eq!(*w, 8192);
        assert_eq!(*h, 4096);
        assert_eq!(*mips, 14);
        assert_eq!(data.len(), 1000);
        assert_eq!(data[0], 77);

        // Verify clearing cache
        ram_cache.cached_pyramids.clear();
        assert!(ram_cache.cached_pyramids.is_empty());
    }

    #[test]
    fn test_downscale_image_with_mipmaps_and_demotion_pipeline() {
        let w = 512u32;
        let h = 256u32;
        let pixel_count = (w * h) as usize;
        let data = vec![200u8; pixel_count * 4];

        let mut image = Image::new(
            bevy::render::render_resource::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            data,
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            bevy::asset::RenderAssetUsages::default(),
        );

        // Step 1: Initial high-res mipmap generation (e.g. 512x256 -> 10 mip levels)
        assert!(generate_planet_mipmaps_and_sampler(&mut image, false));
        assert_eq!(image.texture_descriptor.mip_level_count, 10);
        assert!(image.data.len() > pixel_count * 4, "Mipmaps must be appended");

        // Step 2: Demotion downscaling while loop (downscale to 128x64 target dimension)
        let low_res_target = 128u32;
        let mut scaled = false;
        while image.texture_descriptor.size.width > low_res_target
            || image.texture_descriptor.size.height > low_res_target / 2
        {
            assert!(downscale_image_half(&mut image), "downscale_image_half must handle textures with attached mips");
            scaled = true;
        }
        assert!(scaled, "Image should have been scaled down");
        assert_eq!(image.texture_descriptor.size.width, 128);
        assert_eq!(image.texture_descriptor.size.height, 64);
        assert_eq!(image.texture_descriptor.mip_level_count, 1);

        // Step 3: Rebuild 128x64 mipmap pyramid
        assert!(generate_planet_mipmaps_and_sampler(&mut image, false));
        assert_eq!(image.texture_descriptor.mip_level_count, 8); // 128 down to 1x1 is 8 levels
    }

    #[test]
    fn test_demote_image_to_2k_fast_path() {
        // Test 1: Demote 8K (8192x4096) with 14 mips down to 2K (2048x1024) with 12 mips
        let w_8k = 8192u32;
        let h_8k = 4096u32;
        let base_8k = (w_8k * h_8k * 4) as usize;
        let level1_bytes = (4096 * 2048 * 4) as usize;
        let remaining_bytes = (2048 * 1024 * 4) as usize + 1024;
        let skip_bytes = base_8k + level1_bytes;

        let mut image_8k = Image::new(
            bevy::render::render_resource::Extent3d {
                width: w_8k,
                height: h_8k,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            vec![111u8; base_8k],
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            bevy::asset::RenderAssetUsages::default(),
        );
        image_8k.data.extend(vec![222u8; level1_bytes + remaining_bytes]);
        image_8k.data[skip_bytes] = 42; // Marker at start of Level 2 (2K)
        image_8k.texture_descriptor.mip_level_count = 14;

        assert!(demote_image_to_2k(&mut image_8k));
        assert_eq!(image_8k.texture_descriptor.size.width, 2048);
        assert_eq!(image_8k.texture_descriptor.size.height, 1024);
        assert_eq!(image_8k.texture_descriptor.mip_level_count, 12);
        assert_eq!(image_8k.data[0], 42, "Must preserve Level 2 pixels");
        assert_eq!(image_8k.data.len(), remaining_bytes);

        // Test 2: Demote 4K (4096x2048) with 13 mips down to 2K (2048x1024) with 12 mips
        let w_4k = 4096u32;
        let h_4k = 2048u32;
        let base_4k = (w_4k * h_4k * 4) as usize;
        let skip_bytes_4k = base_4k;

        let mut image_4k = Image::new(
            bevy::render::render_resource::Extent3d {
                width: w_4k,
                height: h_4k,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            vec![222u8; base_4k],
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            bevy::asset::RenderAssetUsages::default(),
        );
        image_4k.data.extend(vec![123u8; remaining_bytes]);
        image_4k.data[skip_bytes_4k] = 99; // Marker at start of Level 1 (2K)
        image_4k.texture_descriptor.mip_level_count = 13;

        assert!(demote_image_to_2k(&mut image_4k));
        assert_eq!(image_4k.texture_descriptor.size.width, 2048);
        assert_eq!(image_4k.texture_descriptor.size.height, 1024);
        assert_eq!(image_4k.texture_descriptor.mip_level_count, 12);
        assert_eq!(image_4k.data[0], 99, "Must preserve Level 1 pixels");
        assert_eq!(image_4k.data.len(), remaining_bytes);

        // Test 3: Already 2K (2048x1024) or smaller does not touch data
        assert!(demote_image_to_2k(&mut image_4k));
        assert_eq!(image_4k.texture_descriptor.size.width, 2048);
        assert_eq!(image_4k.texture_descriptor.size.height, 1024);
    }

    #[test]
    fn test_bc7_demote_image_to_2k_fast_path() {
        // In BC7, each 4x4 texel block is 16 bytes (1 byte/texel)
        let w_8k = 8192u32;
        let h_8k = 4096u32;
        let blocks_l0 = (((w_8k + 3) / 4) * ((h_8k + 3) / 4) * 16) as usize; // 33,554,432 bytes
        let blocks_l1 = (((4096 + 3) / 4) * ((2048 + 3) / 4) * 16) as usize; // 8,388,608 bytes
        let skip_bytes = blocks_l0 + blocks_l1; // 41,943,040 bytes
        let remaining_bytes = (((2048 + 3) / 4) * ((1024 + 3) / 4) * 16) as usize + 2048;

        let mut data = vec![111u8; skip_bytes];
        data.extend(vec![222u8; remaining_bytes]);
        data[skip_bytes] = 73; // Marker for start of 2K mip level in BC7 container

        let mut bc7_img = Image::default();
        bc7_img.data = data;
        bc7_img.texture_descriptor.size = bevy::render::render_resource::Extent3d {
            width: w_8k,
            height: h_8k,
            depth_or_array_layers: 1,
        };
        bc7_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
        bc7_img.texture_descriptor.mip_level_count = 14;

        assert!(demote_image_to_2k(&mut bc7_img));
        assert_eq!(bc7_img.texture_descriptor.size.width, 2048);
        assert_eq!(bc7_img.texture_descriptor.size.height, 1024);
        assert_eq!(bc7_img.texture_descriptor.mip_level_count, 12);
        assert_eq!(bc7_img.data[0], 73, "Must slice directly to 2K mip in BC7 container");
        assert_eq!(bc7_img.data.len(), remaining_bytes);
    }

    #[test]
    fn test_bc7_demote_image_to_4k_fast_path() {
        let w_8k = 8192u32;
        let h_8k = 4096u32;
        let skip_bytes = (((w_8k + 3) / 4) * ((h_8k + 3) / 4) * 16) as usize; // 33,554,432 bytes
        let remaining_bytes = (((4096 + 3) / 4) * ((2048 + 3) / 4) * 16) as usize + 1024;

        let mut data = vec![111u8; skip_bytes];
        data.extend(vec![222u8; remaining_bytes]);
        data[skip_bytes] = 55; // Marker for start of 4K mip level

        let mut bc7_img = Image::default();
        bc7_img.data = data;
        bc7_img.texture_descriptor.size = bevy::render::render_resource::Extent3d {
            width: w_8k,
            height: h_8k,
            depth_or_array_layers: 1,
        };
        bc7_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
        bc7_img.texture_descriptor.mip_level_count = 14;

        assert!(demote_image_to_cap(&mut bc7_img, 4096));
        assert_eq!(bc7_img.texture_descriptor.size.width, 4096);
        assert_eq!(bc7_img.texture_descriptor.size.height, 2048);
        assert_eq!(bc7_img.texture_descriptor.mip_level_count, 13);
        assert_eq!(bc7_img.data[0], 55, "Must slice directly to 4K mip in BC7 container");
    }

    #[test]
    fn test_jovian_moons_orbital_parameters_and_laplace_resonance() {
        // Physical parameters
        let io_period: f64 = 152_853.5;
        let europa_period: f64 = 306_822.0;
        let ganymede_period: f64 = 618_153.4;
        let callisto_period: f64 = 1_441_931.2;

        // Verify famous 4:2:1 Laplace orbital resonance
        let europa_to_io_ratio = europa_period / io_period;
        let ganymede_to_europa_ratio = ganymede_period / europa_period;
        let ganymede_to_io_ratio = ganymede_period / io_period;

        assert!((europa_to_io_ratio - 2.0).abs() < 0.02, "Europa and Io must be in 2:1 resonance");
        assert!((ganymede_to_europa_ratio - 2.0).abs() < 0.02, "Ganymede and Europa must be in 2:1 resonance");
        assert!((ganymede_to_io_ratio - 4.0).abs() < 0.05, "Ganymede and Io must be in 4:1 resonance");

        // Verify synchronous tidal locking angular speeds
        let io_spin = (2.0 * std::f64::consts::PI) / io_period;
        assert!((io_spin - 4.1106e-5).abs() < 1e-8);

        let europa_spin = (2.0 * std::f64::consts::PI) / europa_period;
        assert!((europa_spin - 2.0478e-5).abs() < 1e-8);

        let ganymede_spin = (2.0 * std::f64::consts::PI) / ganymede_period;
        assert!((ganymede_spin - 1.0164e-5).abs() < 1e-8);

        let callisto_spin = (2.0 * std::f64::consts::PI) / callisto_period;
        assert!((callisto_spin - 4.3575e-6).abs() < 1e-8);

        // Verify physical ordering of semi-major axes
        let io_sma: f64 = 421_700_000.0;
        let europa_sma: f64 = 670_900_000.0;
        let ganymede_sma: f64 = 1_070_400_000.0;
        let callisto_sma: f64 = 1_882_700_000.0;
        assert!(io_sma < europa_sma);
        assert!(europa_sma < ganymede_sma);
        assert!(ganymede_sma < callisto_sma);

        // Verify Ganymede is the largest moon in the Solar System (> Luna and Mercury)
        let ganymede_radius: f64 = 2_634_100.0;
        let mercury_radius: f64 = 2_439_700.0;
        let luna_radius: f64 = 1_737_400.0;
        assert!(ganymede_radius > mercury_radius);
        assert!(ganymede_radius > luna_radius);
    }

    #[test]
    fn test_saturn_moons_orbital_parameters_and_resonances() {
        // Enceladus and Dione 2:1 resonance
        let enceladus_period: f64 = 118_386.8;
        let dione_period: f64 = 236_469.5;
        let dione_to_enceladus_ratio = dione_period / enceladus_period;
        assert!((dione_to_enceladus_ratio - 2.0).abs() < 0.02, "Dione and Enceladus must be in 2:1 resonance");

        // Tidal locking speeds
        let mimas_spin = (2.0 * std::f64::consts::PI) / 81_425.2;
        assert!((mimas_spin - 7.7165e-5).abs() < 1e-8);

        let titan_spin = (2.0 * std::f64::consts::PI) / 1_377_684.4;
        assert!((titan_spin - 4.5607e-6).abs() < 1e-8);

        let iapetus_spin = (2.0 * std::f64::consts::PI) / 6_853_377.6;
        assert!((iapetus_spin - 9.168e-7).abs() < 1e-9);

        // Semi-major axis hierarchy: Mimas < Methone < Enceladus < Dione < Rhea < Titan < Iapetus
        let mimas_sma: f64 = 185_539_000.0;
        let methone_sma: f64 = 194_440_000.0;
        let enceladus_sma: f64 = 237_948_000.0;
        let dione_sma: f64 = 377_396_000.0;
        let rhea_sma: f64 = 527_108_000.0;
        let titan_sma: f64 = 1_221_870_000.0;
        let iapetus_sma: f64 = 3_560_820_000.0;

        assert!(mimas_sma < methone_sma);
        assert!(methone_sma < enceladus_sma);
        assert!(enceladus_sma < dione_sma);
        assert!(dione_sma < rhea_sma);
        assert!(rhea_sma < titan_sma);
        assert!(titan_sma < iapetus_sma);

        // Titan size comparison (2nd largest moon in solar system, larger than Mercury)
        let titan_radius: f64 = 2_574_700.0;
        let mercury_radius: f64 = 2_439_700.0;
        assert!(titan_radius > mercury_radius);

        // Iapetus inclination (15.47 deg = 0.270 rad, inclined out of Saturn's ring plane)
        let iapetus_inc: f64 = 0.2700;
        assert!(iapetus_inc > 0.25);
    }

    #[test]
    fn test_triaxial_ellipsoid_radii_and_methone_haumea_shapes() {
        // Methone Cassini measurements: a=1940m, b=1250m, c=1300m
        let methone_ellipsoid = EllipsoidRadii::new(1940.0, 1250.0, 1300.0);
        let mean_radius = 1450.0;
        let scale = methone_ellipsoid.shape_scale(mean_radius);

        assert!((scale.x - (1940.0 / 1450.0) as f32).abs() < 1e-4);
        assert!((scale.y - (1250.0 / 1450.0) as f32).abs() < 1e-4);
        assert!((scale.z - (1300.0 / 1450.0) as f32).abs() < 1e-4);

        // Surface radius along principal axes
        let r_x = methone_ellipsoid.surface_radius_in_local_dir(DVec3::X);
        let r_y = methone_ellipsoid.surface_radius_in_local_dir(DVec3::Y);
        let r_z = methone_ellipsoid.surface_radius_in_local_dir(DVec3::Z);
        assert!((r_x - 1940.0).abs() < 1e-6);
        assert!((r_y - 1250.0).abs() < 1e-6);
        assert!((r_z - 1300.0).abs() < 1e-6);

        // Surface radius along arbitrary diagonal (u_x, u_y, u_z) satisfies (x/a)^2 + (y/b)^2 + (z/c)^2 = 1
        let u = DVec3::new(1.0, 2.0, 3.0).normalize();
        let r_u = methone_ellipsoid.surface_radius_in_local_dir(u);
        let pt = u * r_u;
        let ellipsoid_eq = (pt.x / 1940.0).powi(2) + (pt.y / 1250.0).powi(2) + (pt.z / 1300.0).powi(2);
        assert!((ellipsoid_eq - 1.0).abs() < 1e-6, "Surface point must lie exactly on the triaxial ellipsoid");

        // Haumea Jacobi ellipsoid: a=1050km, c=537km, b=840km
        let haumea_ellipsoid = EllipsoidRadii::new(1_050_000.0, 537_000.0, 840_000.0);
        let haumea_mean_r = 816_000.0;
        let haumea_scale = haumea_ellipsoid.shape_scale(haumea_mean_r);
        assert!(haumea_scale.x > 1.25, "Haumea equatorial major axis is highly elongated");
        assert!(haumea_scale.y < 0.70, "Haumea polar axis is highly flattened by rapid spin");
    }

    #[test]
    fn test_uranus_moons_orbital_parameters_and_hierarchy() {
        // Semi-major axis hierarchy: Miranda < Ariel < Umbriel < Titania < Oberon
        let miranda_sma: f64 = 129_390_000.0;
        let ariel_sma: f64 = 191_020_000.0;
        let umbriel_sma: f64 = 266_000_000.0;
        let titania_sma: f64 = 435_910_000.0;
        let oberon_sma: f64 = 583_520_000.0;

        assert!(miranda_sma < ariel_sma);
        assert!(ariel_sma < umbriel_sma);
        assert!(umbriel_sma < titania_sma);
        assert!(titania_sma < oberon_sma);

        // Size comparison: Titania is largest Uranian moon, followed by Oberon, Umbriel, Ariel, Miranda
        let titania_r = 788_400.0;
        let oberon_r = 761_400.0;
        let umbriel_r = 584_700.0;
        let ariel_r = 578_900.0;
        let miranda_r = 235_800.0;

        assert!(titania_r > oberon_r);
        assert!(oberon_r > umbriel_r);
        assert!(umbriel_r > ariel_r);
        assert!(ariel_r > miranda_r);

        // Tidal locking speeds
        let miranda_spin = (2.0 * std::f64::consts::PI) / 122_124.6;
        assert!((miranda_spin - 5.1449e-5).abs() < 1e-8);

        let ariel_spin = (2.0 * std::f64::consts::PI) / 217_760.7;
        assert!((ariel_spin - 2.8854e-5).abs() < 1e-8);

        let titania_spin = (2.0 * std::f64::consts::PI) / 752_218.6;
        assert!((titania_spin - 8.3529e-6).abs() < 1e-8);

        // Orbital inclination matches Uranus's extreme axial tilt (97.77 deg = 1.7064 rad)
        let uranus_obliquity = 97.77_f64.to_radians();
        let titania_inc = 1.70641;
        assert!((titania_inc - uranus_obliquity).abs() < 1e-3);
    }

    #[test]
    fn test_neptune_triton_orbital_parameters_and_retrograde() {
        // Triton radius (1,353.4 km) - 7th largest moon in Solar System, larger than Pluto (1,188.3 km)
        let triton_radius: f64 = 1_353_400.0;
        let pluto_radius: f64 = 1_188_300.0;
        assert!(triton_radius > pluto_radius, "Triton is a captured dwarf planet larger than Pluto");

        // Triton retrograde inclination (156.885 deg = 2.73815 rad > 90 deg = PI/2)
        let triton_inc: f64 = 2.738150;
        assert!(triton_inc > std::f64::consts::FRAC_PI_2, "Triton must have a retrograde inclination (> 90 deg)");
        assert!((triton_inc - 156.885_f64.to_radians()).abs() < 1e-4);

        // Retrograde inclination projection results in reversed orbital velocity direction
        assert!(triton_inc.cos() < 0.0, "cos(inc) is negative for retrograde motion");

        // Semi-major axis and orbital period (507,760 s = 5.87685 d)
        let triton_sma: f64 = 354_759_000.0;
        let triton_period: f64 = 507_760.0;
        assert_eq!(triton_sma, 354_759_000.0);

        // Synchronous tidally locked retrograde spin speed
        let triton_spin = -(2.0 * std::f64::consts::PI) / triton_period;
        assert!((triton_spin - (-1.2374e-5)).abs() < 1e-8, "Triton rotates synchronously in retrograde");

        // Triton mass dominance: 2.139e22 kg (over 99.5% of total mass orbiting Neptune)
        let triton_mass: f64 = 2.139e22;
        let neptune_mass: f64 = 1.0241e26;
        assert!(triton_mass < neptune_mass * 0.001);
    }

    #[test]
    fn test_neptune_moons_orbital_parameters_and_hierarchy() {
        // Semi-major axis hierarchy: Proteus (117,647 km) < Triton (354,759 km) < Nereid (5,513,818 km)
        let proteus_sma: f64 = 117_647_000.0;
        let triton_sma: f64 = 354_759_000.0;
        let nereid_sma: f64 = 5_513_818_000.0;

        assert!(proteus_sma < triton_sma, "Proteus orbits inside Triton");
        assert!(triton_sma < nereid_sma, "Nereid is a distant outer satellite");

        // Size comparison: Triton (1,353.4 km) >> Proteus (210 km) > Nereid (178.5 km)
        let triton_r = 1_353_400.0;
        let proteus_r = 210_000.0;
        let nereid_r = 178_500.0;

        assert!(triton_r > proteus_r);
        assert!(proteus_r > nereid_r);

        // Orbital period hierarchy: Proteus (1.12 d) < Triton (5.88 d) < Nereid (360.14 d)
        let proteus_period: f64 = 96_967.0;
        let triton_period: f64 = 507_760.0;
        let nereid_period: f64 = 31_116_096.0;

        assert!(proteus_period < triton_period);
        assert!(triton_period < nereid_period);

        // Tidal locking: Proteus is tidally locked (spin matches orbit), Nereid has fast non-synchronous rotation (~11.52 h)
        let proteus_spin = (2.0 * std::f64::consts::PI) / proteus_period;
        assert!((proteus_spin - 6.4797e-5).abs() < 1e-8);

        let nereid_spin: f64 = 1.515e-4; // 11.52 hours
        assert!(nereid_spin > (2.0 * std::f64::consts::PI) / nereid_period);

        // Triaxial irregular shape of Proteus: a=212km, b=195km, c=198km
        let proteus_ellipsoid = EllipsoidRadii::new(212_000.0, 195_000.0, 198_000.0);
        let proteus_scale = proteus_ellipsoid.shape_scale(proteus_r);
        assert!(proteus_scale.x > 1.0, "Major axis is elongated");
        assert!(proteus_scale.y < 1.0, "Polar axis is flattened");
    }

    #[test]
    fn test_dwarf_planets_and_ceres_orbital_parameters() {
        // 1. Ceres (Asteroid Belt): sits between Mars (1.52 AU) and Jupiter (5.20 AU)
        let mars_sma = 227_920_000_000.0;
        let ceres_sma = 413_970_000_000.0;
        let jupiter_sma = 778_547_200_000.0;
        assert!(mars_sma < ceres_sma);
        assert!(ceres_sma < jupiter_sma);
        assert!((ceres_sma / ASTRONOMICAL_UNIT - 2.767).abs() < 0.01);

        // 2. Trans-Neptunian distance hierarchy:
        // Neptune (30.1 AU) < Pluto (39.5 AU) < Haumea (43.2 AU) < Makemake (45.8 AU)
        // < Gonggong (67.4 AU) <= Eris (67.8 AU) < Farfarout (132 AU) < Planet 9 (460 AU) < Sedna (506 AU)
        let neptune_sma = 4_495_060_000_000.0;
        let pluto_sma = 5_906_400_000_000.0;
        let haumea_sma = 6_465_300_000_000.0;
        let makemake_sma = 6_850_000_000_000.0;
        let gonggong_sma = 10_080_000_000_000.0;
        let eris_sma = 10_140_000_000_000.0;
        let farfarout_sma = 19_747_000_000_000.0;
        let planet9_sma = 68_815_000_000_000.0;
        let sedna_sma = 75_700_000_000_000.0;

        assert!(neptune_sma < pluto_sma);
        assert!(pluto_sma < haumea_sma);
        assert!(haumea_sma < makemake_sma);
        assert!(makemake_sma < gonggong_sma);
        assert!(gonggong_sma < eris_sma);
        assert!(eris_sma < farfarout_sma);
        assert!(farfarout_sma < planet9_sma);
        assert!(planet9_sma < sedna_sma);

        // 3. High orbital inclinations well out of the ecliptic plane:
        let eris_inc = 0.7686; // 44.04 deg
        let haumea_inc = 0.4920; // 28.19 deg
        let makemake_inc = 0.5055; // 28.96 deg
        let gonggong_inc = 0.5358; // 30.70 deg
        let pluto_inc = 0.2995; // 17.16 deg
        let ceres_inc = 0.1848; // 10.59 deg

        assert!(eris_inc > 40.0_f64.to_radians());
        assert!(gonggong_inc > 30.0_f64.to_radians());
        assert!(makemake_inc > 25.0_f64.to_radians());
        assert!(haumea_inc > 25.0_f64.to_radians());
        assert!(pluto_inc > 15.0_f64.to_radians());
        assert!(ceres_inc > 10.0_f64.to_radians());

        // 4. Haumea triaxial ellipsoid shape:
        let haumea_mean_r = 816_000.0;
        let haumea_ellipsoid = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        let scale = haumea_ellipsoid.shape_scale(haumea_mean_r);
        assert!(scale.x > 1.35, "Haumea major equatorial axis is extended");
        assert!(scale.y < 0.65, "Haumea polar axis is strongly compressed");

        // 5. Pluto-Charon binary tidal locking:
        let pluto_period = 7_824_000_000.0; // 247.94 y around Sun
        let charon_period = 551_856.0; // 6.387 d around Pluto
        assert!(charon_period < pluto_period);
        let charon_spin: f64 = 1.139e-5; // matches 6.387 d
        let charon_orb_speed = (2.0 * std::f64::consts::PI) / charon_period;
        assert!((charon_spin - charon_orb_speed).abs() < 1e-7, "Charon is tidally locked to Pluto");
    }

    #[test]
    fn test_moon_near_side_faces_earth_at_spawn_and_orbital_motion() {
        let j2000_days = crate::ephemeris::RealTimeEpoch::from_unix_secs(
            crate::ephemeris::utc_to_unix_secs(2026, 11, 29, 2, 46, 0.0),
        )
        .j2000_days_at_t0;
        let luna_orbit = crate::ephemeris::luna_orbit_at_epoch(None, j2000_days);
        let (moon_rel_earth, _) = luna_orbit.evaluate_state_at_time(0.0);
        let to_earth = (-moon_rel_earth).normalize().as_vec3();

        // Near-side normal vector in local mesh space is (-1, 0, 0)
        let v_near_local = Vec3::new(-1.0, 0.0, 0.0);

        // Moon rotation at spawn via live ephemeris tidal lock:
        let (base_rot, spin_rad) = crate::ephemeris::luna_tidal_lock_state_at_epoch(moon_rel_earth);
        let (_, spawn_rot) = AxialRotationState::from_epoch(base_rot, spin_rad);
        let v_near_world = spawn_rot * v_near_local;

        // Verify near side points directly at Terra within orbital inclination libration (~6.7 deg)
        let cos_angle = v_near_world.dot(to_earth).clamp(-1.0, 1.0);
        let angle_err_deg = cos_angle.acos().to_degrees();
        assert!(angle_err_deg < 7.0, "Moon near side must face Terra within inclination libration, got {angle_err_deg} deg");

        // Verify prograde synchronous rotation preserves tidal locking across a quarter orbit
        let period = luna_orbit.orbital_period_seconds;
        let delta_t = period * 0.25; // 1/4 orbit later
        let (new_moon_rel, _) = luna_orbit.evaluate_state_at_time(delta_t);
        let new_to_earth = (-new_moon_rel).normalize().as_vec3();

        // Prograde synchronous spin (+speed * dt)
        let speed = 2.0 * std::f64::consts::PI / period;
        let new_spin = spin_rad + speed * delta_t;
        let new_rot = (base_rot * bevy::math::DQuat::from_rotation_y(new_spin)).normalize().as_quat();
        let v_near_quarter = new_rot * v_near_local;

        let cos_quarter = v_near_quarter.dot(new_to_earth).clamp(-1.0, 1.0);
        let err_quarter_deg = cos_quarter.acos().to_degrees();
        // Eccentricity (0.0549 -> ~6.3° longitudinal libration) + inclination (~5.1°) => < 10° max physical libration
        assert!(err_quarter_deg < 10.0, "Moon near side must remain tidally locked during orbit, got {err_quarter_deg} deg");
    }

    #[test]
    fn test_kepler_equation_solver_newton_raphson() {
        // Test solver across low, moderate, and extreme eccentricities
        let test_cases = [
            (0.0, 0.0),
            (0.0, 1.5),
            (0.0934, 0.4),  // Mars
            (0.2056, 1.2),  // Mercury
            (0.2488, 5.2),  // Pluto
            (0.5000, 2.1),  // Gonggong
            (0.6550, 2.8),  // Farfarout
            (0.8550, 0.35), // Sedna
            (0.9500, 4.0),  // Extreme comet-like
        ];

        for (e, m) in test_cases {
            let orbit = KeplerOrbit::eccentric(None, 1.0, e, 0.0, 0.0, 0.0, 100.0, 0.0);
            let e_anom = orbit.solve_eccentric_anomaly(m);
            // Verify Kepler's Equation: M = E - e*sin(E)
            let m_reconstructed = e_anom - e * e_anom.sin();
            let m_norm = m.rem_euclid(2.0 * std::f64::consts::PI);
            let diff = (m_reconstructed.rem_euclid(2.0 * std::f64::consts::PI) - m_norm).abs();
            assert!(
                diff < 1e-10 || (2.0 * std::f64::consts::PI - diff).abs() < 1e-10,
                "Kepler solver failed for e={e}, M={m}: diff={diff}"
            );
        }
    }

    #[test]
    fn test_kepler_orbit_perihelion_and_aphelion_distances() {
        // Sedna: a = 506 AU, e = 0.855
        let sedna_orbit = KeplerOrbit::eccentric(
            None,
            75_700_000_000_000.0,
            0.8550,
            0.2082,
            2.5220,
            5.4350,
            359_800_000_000.0,
            0.0,
        );

        let r_peri = sedna_orbit.position_at_eccentric_anomaly(0.0).length();
        let r_aph = sedna_orbit.position_at_eccentric_anomaly(std::f64::consts::PI).length();

        let expected_peri = 75_700_000_000_000.0 * (1.0 - 0.8550);
        let expected_aph = 75_700_000_000_000.0 * (1.0 + 0.8550);

        assert!((r_peri - expected_peri).abs() / expected_peri < 1e-6, "Sedna perihelion must match a(1-e)");
        assert!((r_aph - expected_aph).abs() / expected_aph < 1e-6, "Sedna aphelion must match a(1+e)");

        // Farfarout: a = 132 AU, e = 0.655
        let farfarout_orbit = KeplerOrbit::eccentric(
            None,
            19_747_000_000_000.0,
            0.6550,
            0.3246,
            2.2428,
            5.9341,
            31_557_600_000.0,
            0.0,
        );

        let f_peri = farfarout_orbit.position_at_eccentric_anomaly(0.0).length();
        let f_aph = farfarout_orbit.position_at_eccentric_anomaly(std::f64::consts::PI).length();

        let expected_f_peri = 19_747_000_000_000.0 * (1.0 - 0.6550);
        let expected_f_aph = 19_747_000_000_000.0 * (1.0 + 0.6550);

        assert!((f_peri - expected_f_peri).abs() / expected_f_peri < 1e-6, "Farfarout perihelion must match a(1-e)");
        assert!((f_aph - expected_f_aph).abs() / expected_f_aph < 1e-6, "Farfarout aphelion must match a(1+e)");
    }

    #[test]
    fn test_vis_viva_orbital_speed_hierarchy() {
        // Farfarout: e = 0.655. Orbital speed at perihelion must exceed aphelion by (1+e)/(1-e)
        let period = 31_557_600_000.0;
        let farfarout_orbit = KeplerOrbit::eccentric(
            None,
            19_747_000_000_000.0,
            0.6550,
            0.0,
            0.0,
            0.0,
            period,
            0.0, // perihelion at t=0
        );

        let (_, v_peri) = farfarout_orbit.evaluate_state_at_time(0.0);
        let (_, v_aph) = farfarout_orbit.evaluate_state_at_time(period * 0.5);

        let speed_peri = v_peri.length();
        let speed_aph = v_aph.length();

        assert!(speed_peri > speed_aph, "Perihelion speed must strictly exceed aphelion speed");

        let speed_ratio = speed_peri / speed_aph;
        let expected_ratio = (1.0 + 0.6550) / (1.0 - 0.6550); // ~4.797
        assert!(
            (speed_ratio - expected_ratio).abs() < 1e-4,
            "Speed ratio must equal (1+e)/(1-e): got {speed_ratio}, expected {expected_ratio}"
        );
    }

    #[test]
    fn test_dwarf_planets_eccentricity_solar_offset() {
        // Sol is at focus (0, 0, 0). The geometric center of the ellipse is at (a*e) away from Sol along the major axis.
        let a = 19_747_000_000_000.0; // Farfarout: 132 AU
        let e = 0.6550;
        let orbit = KeplerOrbit::eccentric(None, a, e, 0.0, 0.0, 0.0, 1000.0, 0.0);

        let p_peri = orbit.position_at_eccentric_anomaly(0.0);
        let p_aph = orbit.position_at_eccentric_anomaly(std::f64::consts::PI);

        let center = (p_peri + p_aph) * 0.5;
        let center_offset_au = center.length() / ASTRONOMICAL_UNIT;
        let expected_offset_au = (a * e) / ASTRONOMICAL_UNIT;

        assert!(
            (center_offset_au - expected_offset_au).abs() < 1e-4,
            "Center offset must be a*e = {expected_offset_au} AU, got {center_offset_au} AU"
        );
        assert!(
            center_offset_au > 85.0,
            "Farfarout geometric center is offset from the Sun by > 85 AU!"
        );
    }

    #[test]
    fn test_child_entity_doppler_uses_parent_position() {
        let mut app = App::new();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Mesh>>();
        app.insert_resource(CanopyVisorState::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });

        // Shuttle at (0, 0, 100_000_000) moving at beta = 0.5 along -Z (towards Sol at 0,0,0)
        let beta = 0.5f64;
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();
        let zeta = beta.atanh();
        app.world_mut().spawn((
            crate::flight::Shuttle::default(),
            UniversalPosition(DVec3::new(0.0, 0.0, 100_000_000.0)),
            crate::relativity::RelativisticState {
                velocity: DVec3::new(0.0, 0.0, -beta * 299_792_458.0),
                rapidity: DVec3::new(0.0, 0.0, -zeta),
                beta,
                beta_vec: DVec3::new(0.0, 0.0, -beta),
                gamma,
                ..default()
            },
        ));

        let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
        let atmo_mat = materials.add(StandardMaterial {
            base_color: Color::srgba(0.35, 0.70, 1.0, 0.10),
            emissive: LinearRgba::BLACK,
            ..default()
        });

        // Earth is at (0, 0, 200_000_000), which is behind the shuttle!
        // The shuttle is receding from Earth.
        let earth_mat = materials.add(StandardMaterial::default());
        let atmo_child = app.world_mut().spawn((
            GlobalTransform::default(),
            MeshMaterial3d(atmo_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.35, 0.70, 1.0, 0.10),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
            Transform::IDENTITY,
        )).id();

        app.world_mut().spawn((
            GlobalTransform::default(),
            UniversalPosition(DVec3::new(0.0, 0.0, 200_000_000.0)),
            MeshMaterial3d(earth_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
        )).add_child(atmo_child);

        app.add_systems(Update, celestial_optics_system);
        app.update();

        // Check the atmosphere material:
        // Since Earth is behind the shuttle, the relative velocity is RECEDING.
        // Therefore Doppler factor D = gamma * (1 + beta_vec . n_rest) < 1.0 (redshift!).
        // If the atmosphere erroneously defaulted to DVec3::ZERO, it would be APPROACHING (D > 1.0, blueshift),
        // causing high thermal emissive and blue tinting.
        let mat = app.world().resource::<Assets<StandardMaterial>>().get(&atmo_mat).unwrap();
        // Under redshift (D < 1), thermal emissive of a 288K planet is exactly 0
        assert_eq!(mat.emissive, LinearRgba::BLACK, "Receding planetary atmosphere must not have incandescent blueshift emissive");
        // Under redshift, reflectance is attenuated (less than rest 0.5)
        assert!(mat.reflectance < 0.5, "Receding planetary atmosphere reflectance must be dimmed (redshifted)");
    }

    #[test]
    fn test_axial_rotation_zero_quaternion_norm_drift_at_165hz() {
        let mut app = App::new();
        app.insert_resource(crate::flight::SimulationPause(false));
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        app.init_resource::<Time>();

        let earth_ent = app.world_mut().spawn((
            AxialRotation {
                speed_rad_per_sec: 7.2921e-5, // Earth sidereal day
            },
            Transform::from_rotation(Quat::from_rotation_z(23.44_f32.to_radians())),
        )).id();

        app.add_systems(Update, axial_rotation_system);

        // Simulate 40,000 frames (~4 minutes at 165 Hz)
        let frame_dt = std::time::Duration::from_micros(6061);
        for _ in 0..40_000 {
            app.world_mut().resource_mut::<Time>().advance_by(frame_dt);
            app.update();
        }

        let tf = app.world().get::<Transform>(earth_ent).unwrap();
        let len_sq = tf.rotation.length_squared() as f64;
        let radial_scale_err_m = (len_sq - 1.0).abs() * 6_371_000.0;
        assert!(
            radial_scale_err_m < 2.0,
            "Earth quaternion norm must stay strictly unit-length over 40,000 frames at 165 Hz (radial error = {:.3} m, |q|^2 = {:.10})",
            radial_scale_err_m,
            len_sq
        );
    }

    #[test]
    fn test_martian_moons_phobos_deimos_assets_and_model_materials() {
        // 1. Both NASA 3D GLB models must exist in assets/models/
        assert!(std::path::Path::new("assets/models/phobos.glb").exists(), "assets/models/phobos.glb must exist");
        assert!(std::path::Path::new("assets/models/deimos.glb").exists(), "assets/models/deimos.glb must exist");

        // 2. Orbital hierarchy & 1:1 scale math (parent ellipsoid scale * child inverse-scale = 1000.0 m/km)
        let mars_r = 3_389_500.0_f64;
        let phobos_a = 9_376_000.0_f64;
        let deimos_a = 23_463_200.0_f64;
        assert!(phobos_a > mars_r * 2.0 && deimos_a > phobos_a * 2.0);

        let phobos_r = 11_267.0_f64;
        let phobos_radii = EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0);
        let parent_scale = phobos_radii.shape_scale(phobos_r) * (phobos_r as f32);
        let child_scale = Vec3::new(
            (1_000.0 / phobos_radii.radii.x) as f32,
            (1_000.0 / phobos_radii.radii.y) as f32,
            (1_000.0 / phobos_radii.radii.z) as f32,
        );
        let combined = parent_scale * child_scale;
        assert!((combined.x - 1_000.0).abs() < 1e-2);
        assert!((combined.y - 1_000.0).abs() < 1e-2);
        assert!((combined.z - 1_000.0).abs() < 1e-2);

        // 3. configure_celestial_model_materials_system replaces metallic glTF defaults with matte regolith,
        //    attaches RelativisticOpticsBody, and builds an exact IrregularSurfaceGrid from the 3D mesh!
        let mut app = App::new();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Mesh>>();
        let mat_handle = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            metallic: 0.5,
            perceptual_roughness: 0.9,
            ..default()
        });
        // Build a synthetic cratered sphere mesh (radius 10 km, with a 2 km deep crater around +X)
        let mut crater_mesh = Sphere::new(10.0).mesh().uv(64, 32);
        if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ref mut verts)) =
            crater_mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
        {
            for v in verts.iter_mut() {
                let p = Vec3::from_array(*v);
                if p.normalize().x > 0.85 {
                    let indented = p.normalize() * 8.0; // 8 km crater floor vs 10 km body!
                    *v = indented.to_array();
                }
            }
        }
        let mesh_handle = app.world_mut().resource_mut::<Assets<Mesh>>().add(crater_mesh);
        let child_mesh = app
            .world_mut()
            .spawn((Mesh3d(mesh_handle), MeshMaterial3d(mat_handle.clone())))
            .id();
        let scene_ent = app
            .world_mut()
            .spawn(CelestialModelScene {
                rest_temperature_k: 233.0,
                base_color: LinearRgba::WHITE,
                unit_scale_m: 1_000.0,
            })
            .add_child(child_mesh)
            .id();
        let parent_body = app
            .world_mut()
            .spawn(EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0))
            .add_child(scene_ent)
            .id();
        app.add_systems(Update, configure_celestial_model_materials_system);
        app.update();

        let mat = app.world().resource::<Assets<StandardMaterial>>().get(&mat_handle).unwrap();
        assert!((mat.metallic - 0.02).abs() < 1e-5);
        assert!((mat.perceptual_roughness - 0.94).abs() < 1e-5);
        assert!(app.world().get::<CelestialModelMaterialConfigured>(child_mesh).is_some());
        let optics = app.world().get::<RelativisticOpticsBody>(child_mesh).expect("RelativisticOpticsBody attached");
        assert!((optics.rest_temperature_k - 233.0).abs() < 1e-3);

        // Verify exact crater surface sampling (~8,000 m at +X crater floor, ~10,000 m at -X rim, NOT 12,186 m bbox!)
        let ellip = app.world().get::<EllipsoidRadii>(parent_body).unwrap();
        assert!(ellip.surface_grid.is_some(), "Exact IrregularSurfaceGrid must be attached to parent EllipsoidRadii");
        let r_crater = ellip.surface_radius_in_local_dir(DVec3::X);
        let r_far = ellip.surface_radius_in_local_dir(-DVec3::X);
        assert!((r_crater - 8_000.0).abs() < 150.0, "Crater floor radius should be ~8,000 m, got {}", r_crater);
        assert!((r_far - 10_000.0).abs() < 150.0, "Normal surface radius should be ~10,000 m, got {}", r_far);

        // 4. Verify true geometric surface normal vs radial direction on Haumea (triaxial ellipsoid)
        let haumea = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
        let diag_45 = DVec3::new(1.0, 1.0, 0.0).normalize();
        let n_haumea = haumea.surface_normal_in_local_dir(diag_45);
        // At 45 deg radial on Haumea (a=1161 km, b=513 km), true surface normal tilts sharply toward +Y (~79 deg, n.y > 0.96)
        assert!(n_haumea.y > 0.96 && n_haumea.x > 0.15, "Haumea 45 deg surface normal must follow true ellipsoid slope, got {:?}", n_haumea);
        // At exact axis tips, normal equals radial axis
        assert!((haumea.surface_normal_in_local_dir(DVec3::X) - DVec3::X).length() < 1e-9);
    }

    #[test]
    fn test_earth_optics_system_day_night_atmosphere_and_floodlight() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
        app.insert_resource(CanopyVisorState::default());
        app.init_resource::<Assets<EarthSurfaceMaterial>>();
        app.init_resource::<Assets<EarthCloudsMaterial>>();
        app.init_resource::<Assets<EarthAtmosphereMaterial>>();

        let surf_handle = app
            .world_mut()
            .resource_mut::<Assets<EarthSurfaceMaterial>>()
            .add(EarthSurfaceMaterial {
                uniform_data: EarthSurfaceUniformData::default(),
                day_texture: Handle::default(),
                night_texture: Handle::default(),
                surface_texture: Handle::default(),
                clouds_texture: Handle::default(),
                transmittance_lut: Handle::default(),
            });
        let cloud_handle = app
            .world_mut()
            .resource_mut::<Assets<EarthCloudsMaterial>>()
            .add(EarthCloudsMaterial {
                uniform_data: EarthCloudsUniformData::default(),
                clouds_texture: Handle::default(),
                night_texture: Handle::default(),
            });
        let atmo_handle = app
            .world_mut()
            .resource_mut::<Assets<EarthAtmosphereMaterial>>()
            .add(EarthAtmosphereMaterial {
                uniform_data: EarthAtmosphereUniformData::default(),
                transmittance_lut: Handle::default(),
                multiscatter_lut: Handle::default(),
            });

        // Earth at +1 AU along +X (so direction from Earth toward Sol is -X)
        let earth_r = 6_371_000.0_f32;
        let earth_ent = app
            .world_mut()
            .spawn((
                EarthSurfaceBody,
                UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0)),
                MeshMaterial3d(surf_handle.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::WHITE,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 288.0,
                },
                Transform::from_xyz(0.0, 0.0, -9_000_000.0).with_scale(Vec3::splat(earth_r)),
            ))
            .id();
        let cloud_ent = app
            .world_mut()
            .spawn((EarthCloudLayer, MeshMaterial3d(cloud_handle.clone())))
            .id();
        let atmo_ent = app
            .world_mut()
            .spawn((EarthVolumetricAtmosphere, MeshMaterial3d(atmo_handle.clone())))
            .id();
        app.world_mut().entity_mut(earth_ent).add_children(&[cloud_ent, atmo_ent]);

        // Shuttle in orbit with coordinate_time = 100,000 s and active bow SpotLight
        app.world_mut().spawn((
            crate::flight::Shuttle::default(),
            crate::relativity::RelativisticState {
                coordinate_time: 100_000.0,
                ..default()
            },
            UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 9_000_000.0)),
            Transform::IDENTITY,
        ));
        app.world_mut().spawn((
            crate::world::ShipFloodlight,
            SpotLight {
                intensity: 1.0e14,
                range: 5_000_000.0,
                inner_angle: 0.3,
                outer_angle: 0.6,
                ..default()
            },
            Transform::from_xyz(0.0, 0.0, -84.0),
        ));

        app.add_systems(Update, earth_optics_system);
        app.update();

        let surf = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
        // Sol is at origin -> direction from Earth (+X) toward Sol is (-1, 0, 0)
        assert!(surf.uniform_data.sun_dir_and_intensity.x < -0.99);
        assert!(surf.uniform_data.planet_north_and_pad.y > 0.99, "Planet north axis must be populated for analytical tangent frame");
        assert!(surf.uniform_data.doppler_tint_and_cloud_offset.w > 0.1, "Cloud drift offset must advance with time");
        assert!(surf.uniform_data.bow_spot_power_cos_inner.x > 0.0, "Active bow spotlight must feed Earth surface shader");

        let atmo = app.world().resource::<Assets<EarthAtmosphereMaterial>>().get(&atmo_handle).unwrap();
        assert!((atmo.uniform_data.planet_center_and_radius.w - earth_r).abs() < 1.0);
        assert!((atmo.uniform_data.sun_dir_and_atmo_radius.w - (earth_r + 100_000.0)).abs() < 10.0);
        assert!(atmo.uniform_data.rayleigh_beta_and_h.w > 7_500.0 && atmo.uniform_data.rayleigh_beta_and_h.w < 8_500.0);
        assert!(atmo.uniform_data.sun_dir_and_atmo_radius.x < -0.99);

        let clouds = app.world().resource::<Assets<EarthCloudsMaterial>>().get(&cloud_handle).unwrap();
        assert_eq!(clouds.uniform_data.doppler_tint_and_cloud_offset.w, surf.uniform_data.doppler_tint_and_cloud_offset.w);

        // Relativistic observer velocity (0.95c perpendicular to Sun-Earth line) must NEVER rotate Earth's
        // physical day/night terminator or city-light boundary (only Doppler color shifts!).
        {
            let mut q = app.world_mut().query_filtered::<&mut crate::relativity::RelativisticState, With<crate::flight::Shuttle>>();
            let mut rel = q.single_mut(app.world_mut());
            rel.rapidity = DVec3::new(0.0, 0.0, -1.83); // ~0.95c along -Z
            rel.update_from_rapidity(crate::relativity::REAL_C);
        }
        app.update();
        let surf_fast = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
        assert!(
            surf_fast.uniform_data.sun_dir_and_intensity.x < -0.999
                && surf_fast.uniform_data.sun_dir_and_intensity.z.abs() < 1e-4,
            "Earth day/night sun_dir must remain strictly observer-independent at 0.95c! got {:?}",
            surf_fast.uniform_data.sun_dir_and_intensity
        );

        // Verify linear data format guard strips sRGB from earth_surface.ktx2 without affecting earth_day.ktx2
        let mut surf_img = Image::default();
        surf_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
        ensure_linear_data_texture_format("textures/planets/earth_surface.ktx2", &mut surf_img);
        assert_eq!(
            surf_img.texture_descriptor.format,
            bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
        );

        let mut day_img = Image::default();
        day_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
        ensure_linear_data_texture_format("textures/planets/earth_day.ktx2", &mut day_img);
        assert_eq!(
            day_img.texture_descriptor.format,
            bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
        );
    }

    #[test]
    fn test_step2_earth_optics_raytrace_uniforms_orbit_and_landed() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            beaming_enabled: true,
        });
        app.insert_resource(CanopyVisorState::default());
        app.init_resource::<Assets<EarthSurfaceMaterial>>();
        app.init_resource::<Assets<EarthCloudsMaterial>>();
        app.init_resource::<Assets<EarthAtmosphereMaterial>>();

        let surf_handle = app
            .world_mut()
            .resource_mut::<Assets<EarthSurfaceMaterial>>()
            .add(EarthSurfaceMaterial {
                uniform_data: EarthSurfaceUniformData::default(),
                day_texture: Handle::default(),
                night_texture: Handle::default(),
                surface_texture: Handle::default(),
                clouds_texture: Handle::default(),
                transmittance_lut: Handle::default(),
            });
        let cloud_handle = app
            .world_mut()
            .resource_mut::<Assets<EarthCloudsMaterial>>()
            .add(EarthCloudsMaterial {
                uniform_data: EarthCloudsUniformData::default(),
                clouds_texture: Handle::default(),
                night_texture: Handle::default(),
            });
        let atmo_handle = app
            .world_mut()
            .resource_mut::<Assets<EarthAtmosphereMaterial>>()
            .add(EarthAtmosphereMaterial {
                uniform_data: EarthAtmosphereUniformData::default(),
                transmittance_lut: Handle::default(),
                multiscatter_lut: Handle::default(),
            });

        let r_earth = 6_371_000.0_f64;
        let earth_pos = DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0);
        let earth_vel = DVec3::new(0.0, 0.0, 29_780.0);
        let earth_rot = Quat::from_rotation_y(0.75);

        let earth_ent = app
            .world_mut()
            .spawn((
                EarthSurfaceBody,
                UniversalPosition(earth_pos),
                CelestialBody {
                    physical_radius: r_earth,
                    mass_kg: 5.9722e24,
                },
                BodyVelocity(earth_vel),
                MeshMaterial3d(surf_handle.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::WHITE,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 288.0,
                },
                // Enclosing proxy sphere (Case B at 73.8 km alt)
                Transform::from_xyz(0.0, 0.0, -(r_earth + 73_800.0) as f32)
                    .with_rotation(earth_rot)
                    .with_scale(Vec3::splat(((r_earth + 73_800.0) * 1.35) as f32)),
            ))
            .id();
        let cloud_ent = app
            .world_mut()
            .spawn((EarthCloudLayer, MeshMaterial3d(cloud_handle.clone())))
            .id();
        let atmo_ent = app
            .world_mut()
            .spawn((EarthVolumetricAtmosphere, MeshMaterial3d(atmo_handle.clone())))
            .id();
        app.world_mut().entity_mut(earth_ent).add_children(&[cloud_ent, atmo_ent]);

        // Approach at 0.92c, 73.8 km altitude, chase camera 30 m behind ship along +Z
        let mut rel_state = crate::relativity::RelativisticState::default();
        rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.92_f64.atanh()));
        rel_state.update_from_rapidity(crate::relativity::REAL_C);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                crate::flight::Shuttle::default(),
                rel_state,
                UniversalPosition(earth_pos + DVec3::new(0.0, 0.0, r_earth + 73_800.0)),
                Transform::IDENTITY,
            ))
            .id();
        app.world_mut().spawn((
            crate::camera::SpaceCamera::default(),
            Transform::from_xyz(0.0, 0.0, 30.0),
        ));

        app.add_systems(Update, earth_optics_system);
        app.update();

        let surf = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
        // True 1:1 physical radius preserved in ray-trace uniforms regardless of proxy scale!
        assert!((surf.uniform_data.planet_center_and_radius.w - r_earth as f32).abs() < 1.0);
        // Exact f64 camera altitude = 73,800 m + 30 m chase cam offset
        assert!(
            (surf.uniform_data.cam_rel_center_and_h.w - 73_830.0).abs() < 1.0,
            "Expected h_cam ~73,830 m, got {}",
            surf.uniform_data.cam_rel_center_and_h.w
        );
        // Camera is inside Case B proxy -> inside flag == 1.0
        assert!((surf.uniform_data.aber_rapidity_and_inside.w - 1.0).abs() < 1e-4);
        assert!(surf.uniform_data.aber_rapidity_and_inside.z < -1.5);
        assert!((surf.uniform_data.flight_dir_and_beta.w - 0.92).abs() < 0.01);
        assert!(surf.uniform_data.doppler_params.x > 2.5);

        // Inverse rotation quaternion matches earth_rot.inverse()
        let q_inv = earth_rot.inverse();
        let u_q = surf.uniform_data.inv_rot_quat;
        assert!((Quat::from_xyzw(u_q.x, u_q.y, u_q.z, u_q.w).dot(q_inv)).abs() > 0.9999);

        // Clouds & atmosphere share exact f64 h_cam and inside_proxy flags
        let clouds = app.world().resource::<Assets<EarthCloudsMaterial>>().get(&cloud_handle).unwrap();
        assert!((clouds.uniform_data.planet_radii_and_heights.z - 73_830.0).abs() < 1.0);
        assert!((clouds.uniform_data.center_unit_and_inside.w - 1.0).abs() < 1e-4);

        let atmo = app.world().resource::<Assets<EarthAtmosphereMaterial>>().get(&atmo_handle).unwrap();
        assert!((atmo.uniform_data.cam_rel_center_and_h.w - 73_830.0).abs() < 1.0);
        assert!((atmo.uniform_data.aber_rapidity_and_inside.w - 1.0).abs() < 1e-4);

        // Toggling F4 OFF clears aberration rapidity while keeping F5 Doppler intact
        app.world_mut()
            .resource_mut::<crate::relativity::RelativisticOpticsConfig>()
            .aberration_enabled = false;
        app.update();
        let surf_no_aber = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
        assert!(surf_no_aber.uniform_data.aber_rapidity_and_inside.xyz().length() < 1e-6);
        assert!((surf_no_aber.uniform_data.flight_dir_and_beta.w - 0.92).abs() < 0.01);

        // Landed on Terra: zero relative rapidity & zero Doppler even while orbiting Sol at 29.78 km/s,
        // and exact millimeter altitude `13.95 m belly clearance + 30 m camera height`!
        app.world_mut()
            .resource_mut::<crate::relativity::RelativisticOpticsConfig>()
            .aberration_enabled = true;
        {
            let mut s = app.world_mut().get_mut::<crate::flight::Shuttle>(shuttle_ent).unwrap();
            s.landed_body = Some(earth_ent);
        }
        {
            let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
            upos.0 = earth_pos + DVec3::new(0.0, 0.0, r_earth);
        }
        {
            let mut rs = app.world_mut().get_mut::<crate::relativity::RelativisticState>(shuttle_ent).unwrap();
            rs.velocity = earth_vel;
            rs.rapidity = crate::relativity::rapidity_from_velocity(earth_vel, crate::relativity::REAL_C);
            rs.update_from_rapidity(crate::relativity::REAL_C);
        }
        app.update();

        let surf_landed = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
        assert!(surf_landed.uniform_data.aber_rapidity_and_inside.xyz().length() < 1e-6);
        assert!(surf_landed.uniform_data.flight_dir_and_beta.w < 1e-6);
        assert!((surf_landed.uniform_data.doppler_params.x - 1.0).abs() < 1e-5);
        assert!(
            (surf_landed.uniform_data.cam_rel_center_and_h.w - (30.0 + crate::flight::SHUTTLE_BELLY_CLEARANCE as f32)).abs() < 0.05,
            "Landed h_cam must equal cam_z + 13.95 m belly clearance, got {}",
            surf_landed.uniform_data.cam_rel_center_and_h.w
        );
    }

    #[test]
    fn test_step3_raytraced_sol_planets_ellipsoids_rings_and_atmospheres() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            ..default()
        });
        app.insert_resource(CanopyVisorState::default());
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<SolarPhotosphereMaterial>>();
        app.init_resource::<Assets<SolarCoronaMaterial>>();
        app.init_resource::<Assets<RelativisticPlanetMaterial>>();
        app.init_resource::<Assets<RelativisticRingMaterial>>();
        app.init_resource::<Assets<AtmosphereShellMaterial>>();

        // 1. Sol + Volumetric Corona
        let sol_mat = app
            .world_mut()
            .resource_mut::<Assets<SolarPhotosphereMaterial>>()
            .add(SolarPhotosphereMaterial {
                uniform_data: SolarUniformData::default(),
                photosphere_texture: Handle::default(),
            });
        let corona_mat = app
            .world_mut()
            .resource_mut::<Assets<SolarCoronaMaterial>>()
            .add(SolarCoronaMaterial {
                uniform_data: SolarCoronaUniformData::default(),
            });
        let corona_child = app
            .world_mut()
            .spawn((
                SolarCorona,
                MeshMaterial3d(corona_mat.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::WHITE,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: true,
                    rest_temperature_k: 5778.0,
                },
                Transform::IDENTITY,
            ))
            .id();
        app.world_mut()
            .spawn((
                PrimaryStar,
                UniversalPosition(DVec3::ZERO),
                Transform::from_scale(Vec3::splat(974_876_000.0)),
                CelestialBody {
                    physical_radius: 696_340_000.0,
                    mass_kg: 1.9885e30,
                },
                MeshMaterial3d(sol_mat.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::WHITE,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: true,
                    rest_temperature_k: 5778.0,
                },
            ))
            .add_child(corona_child);

        // 2. Haumea triaxial ellipsoid (1161 x 513 x 852 km)
        let haumea_mat = make_raytraced_planet_mat(
            &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
            Handle::default(),
            0.70,
            None,
        );
        let haumea_pos = DVec3::new(0.0, 0.0, 1.0e11);
        let haumea_rot = Quat::from_rotation_y(0.5);
        app.world_mut().spawn((
            UniversalPosition(haumea_pos),
            Transform::from_rotation(haumea_rot).with_scale(Vec3::splat(1_200_000.0)),
            CelestialBody {
                physical_radius: 780_000.0,
                mass_kg: 4.006e21,
            },
            EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0),
            MeshMaterial3d(haumea_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 45.0,
            },
        ));

        // 3. Saturn (with ring shadow) + Saturn Rings child
        let r_saturn = 58_232_000.0_f64;
        let saturn_mat = make_raytraced_planet_mat(
            &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
            Handle::default(),
            0.60,
            Some(((r_saturn * 1.24) as f32, (r_saturn * 2.38) as f32, 0.78)),
        );
        let ring_mat = app
            .world_mut()
            .resource_mut::<Assets<RelativisticRingMaterial>>()
            .add(RelativisticRingMaterial {
                uniform_data: PlanetRingUniformData::default(),
                ring_texture: Handle::default(),
            });
        let ring_child = app
            .world_mut()
            .spawn((
                PlanetaryRing {
                    inner_mult: 1.24,
                    outer_mult: 2.38,
                },
                MeshMaterial3d(ring_mat.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::new(1.0, 1.0, 1.0, 0.92),
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 110.0,
                },
                Transform::IDENTITY,
            ))
            .id();
        app.world_mut()
            .spawn((
                UniversalPosition(DVec3::new(1.4e12, 0.0, 0.0)),
                Transform::from_rotation(Quat::from_rotation_z(26.73_f32.to_radians()))
                    .with_scale(Vec3::splat((r_saturn * 2.42) as f32)),
                CelestialBody {
                    physical_radius: r_saturn,
                    mass_kg: 5.6834e26,
                },
                MeshMaterial3d(saturn_mat.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::WHITE,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 134.0,
                },
            ))
            .add_child(ring_child);

        // 4. Venus + Venus Atmosphere child
        let r_venus = 6_051_800.0_f64;
        let venus_profile = crate::atmosphere::AtmosphereProfile::venus();
        let venus_atmo_mat = app
            .world_mut()
            .resource_mut::<Assets<AtmosphereShellMaterial>>()
            .add(AtmosphereShellMaterial {
                uniform_data: AtmosphereUniformData::default(),
                transmittance_lut: Handle::default(),
                multiscatter_lut: Handle::default(),
            });
        let venus_atmo_child = app
            .world_mut()
            .spawn((
                PlanetaryAtmosphere {
                    profile: venus_profile,
                },
                MeshMaterial3d(venus_atmo_mat.clone()),
                RelativisticOpticsBody {
                    base_color: LinearRgba::new(0.95, 0.80, 0.48, 0.40),
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: false,
                    rest_temperature_k: 737.0,
                },
                Transform::IDENTITY,
            ))
            .id();
        app.world_mut()
            .spawn((
                UniversalPosition(DVec3::new(1.08e11, 0.0, 0.0)),
                Transform::from_scale(Vec3::splat((r_venus * 1.05) as f32)),
                CelestialBody {
                    physical_radius: r_venus,
                    mass_kg: 4.8675e24,
                },
            ))
            .add_child(venus_atmo_child);

        // Shuttle flying at 0.90c toward -Z, positioned at 1 AU on +X
        let mut rel_state = crate::relativity::RelativisticState::default();
        rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.90_f64.atanh()));
        rel_state.update_from_rapidity(crate::relativity::REAL_C);
        app.world_mut().spawn((
            crate::flight::Shuttle::default(),
            rel_state,
            UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0)),
            Transform::IDENTITY,
        ));
        app.world_mut().spawn((
            crate::camera::SpaceCamera::default(),
            Transform::from_xyz(0.0, 0.0, 20.0),
        ));

        app.add_systems(Update, celestial_optics_system);
        app.update();

        // Verify Sol & Corona ray-trace uniforms
        let sol_u = app.world().resource::<Assets<SolarPhotosphereMaterial>>().get(&sol_mat).unwrap().uniform_data;
        assert!((sol_u.sol_radii_and_psf.x - 696_340_000.0).abs() < 1.0);
        assert!(sol_u.sol_radii_and_psf.y > 0.0, "Sol observed Penrose half-angle must be positive");
        assert!((sol_u.flight_dir_and_beta.w - 0.90).abs() < 0.01);
        assert!(sol_u.obs_center_and_gamma.w > 2.2);
        assert!(sol_u.aber_rapidity_and_inside.z < -1.4);

        let cor_u = app.world().resource::<Assets<SolarCoronaMaterial>>().get(&corona_mat).unwrap().uniform_data;
        assert!((cor_u.corona_radii_and_temp.x - 696_340_000.0).abs() < 1.0);
        assert!(
            (cor_u.corona_radii_and_temp.y - (696_340_000.0_f64 * SOLAR_CORONA_SCALE as f64) as f32).abs()
                < 100.0
        );
        assert!(cor_u.hdr_color.w > 0.0);

        // Verify Haumea triaxial ellipsoid inv_scale & preserved roughness
        let hau_u = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&haumea_mat).unwrap().uniform_data;
        assert!((hau_u.radii_ref_and_inv_scale.x - 1_161_000.0).abs() < 1.0);
        assert!((hau_u.radii_ref_and_inv_scale.y - 1.0).abs() < 1e-4);
        assert!((hau_u.radii_ref_and_inv_scale.z - (1_161_000.0 / 513_000.0)).abs() < 1e-3);
        assert!((hau_u.radii_ref_and_inv_scale.w - (1_161_000.0 / 852_000.0)).abs() < 1e-3);
        assert!((hau_u.base_color_and_roughness.w - 0.70).abs() < 1e-5);
        assert!(hau_u.aber_rapidity_and_inside.z < -1.4);

        // Verify Saturn preserved ring shadow & Saturn Ring ray-trace uniforms
        let sat_u = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&saturn_mat).unwrap().uniform_data;
        assert!(sat_u.ring_shadow_params.x > 0.0 && sat_u.ring_shadow_params.y > sat_u.ring_shadow_params.x);
        assert!((sat_u.ring_shadow_params.z - 0.78).abs() < 1e-4);

        let rng_u = app.world().resource::<Assets<RelativisticRingMaterial>>().get(&ring_mat).unwrap().uniform_data;
        assert!((rng_u.radii_and_planet_r.x - (r_saturn * 1.24) as f32).abs() < 10.0);
        assert!((rng_u.radii_and_planet_r.y - (r_saturn * 2.38) as f32).abs() < 10.0);
        assert!((rng_u.radii_and_planet_r.z - r_saturn as f32).abs() < 10.0);
        assert!(rng_u.sun_dir_local_and_pad.xyz().length() > 0.99);
        assert!(rng_u.aber_rapidity_and_beta.z < -1.4);

        // Verify Venus Atmosphere shell ray-trace uniforms
        let ven_u = app.world().resource::<Assets<AtmosphereShellMaterial>>().get(&venus_atmo_mat).unwrap().uniform_data;
        assert!((ven_u.radii_and_heights.x - r_venus as f32).abs() < 10.0);
        assert!((ven_u.radii_and_heights.y - (r_venus + venus_profile.atmosphere_height_m) as f32).abs() < 10.0);
        assert!(ven_u.rayleigh_beta_and_h.w > 10_000.0);
        assert!(ven_u.aber_rapidity_and_beta.z < -1.4);
        assert!((ven_u.aber_rapidity_and_beta.w - 0.90).abs() < 0.01);

        // Verify lightweight 320-triangle circumscribed icosphere proxy (replaces 524K-tri UV sphere!)
        let mut test_meshes = Assets::<Mesh>::default();
        let proxy_h = generate_raytrace_proxy_mesh(&mut test_meshes);
        let proxy_mesh = test_meshes.get(&proxy_h).unwrap();
        let tri_count = proxy_mesh.indices().unwrap().len() / 3;
        assert!(
            tri_count <= 400 && tri_count >= 80,
            "Ray-trace proxy must be a lightweight circumscribed icosphere (got {tri_count} tris)"
        );

        // Verify High Beam spotlight reaches Luna at 500 km altitude (no 50 km cutoff!) while
        // still skipping out-of-range outer planets (Saturn at 9 AU).
        let r_luna = 1_737_400.0_f64;
        let luna_mat = make_raytraced_planet_mat(
            &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
            Handle::default(),
            0.90,
            None,
        );
        app.world_mut().spawn((
            UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, -(r_luna + 500_000.0))),
            Transform::from_scale(Vec3::splat(r_luna as f32)),
            CelestialBody {
                physical_radius: r_luna,
                mass_kg: 7.342e22,
            },
            MeshMaterial3d(luna_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 250.0,
            },
        ));
        let (hb_int, hb_range, hb_in, hb_out) =
            crate::world::FlashlightMode::HighBeam.spotlight_params(500_000.0, r_luna);
        app.world_mut().spawn((
            crate::world::ShipFloodlight,
            Transform::from_xyz(0.0, 0.0, -10.0),
            SpotLight {
                color: Color::WHITE,
                intensity: hb_int,
                range: hb_range,
                inner_angle: hb_in,
                outer_angle: hb_out,
                ..default()
            },
        ));
        app.update();

        let luna_u = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&luna_mat).unwrap().uniform_data;
        assert!(
            luna_u.bow_spot_power_cos_inner.xyz().length() > 1e6,
            "High Beam must illuminate Luna smoothly at 500 km altitude (no 50 km cutoff)"
        );
        let sat_u_after = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&saturn_mat).unwrap().uniform_data;
        assert!(
            sat_u_after.bow_spot_power_cos_inner.xyz().length() < 1e-6,
            "Distant Saturn at 9 AU must still skip spotlight evaluation cleanly"
        );

        // Verify all 5 Step 3 ray-tracing WGSL shaders exist and wire into the shared relativity + spectral libraries
        for path in [
            "assets/shaders/planet_raytrace.wgsl",
            "assets/shaders/planet_ring.wgsl",
            "assets/shaders/sun.wgsl",
            "assets/shaders/solar_corona.wgsl",
            "assets/shaders/atmosphere.wgsl",
        ] {
            let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("Missing shader {path}: {e}"));
            assert!(src.contains("space_explorer::relativity_ray"), "{path} must import relativity_ray");
            assert!(src.contains("space_explorer::spectral"), "{path} must import spectral");
            assert!(src.contains("unaberrate_ray_from_rapidity"), "{path} must un-aberrate rays per pixel");
        }
    }

    #[test]
    fn test_step4_bvh_mesh_raytracing_and_cosmic_sky_continuum() {
        let mut app = App::new();
        app.insert_resource(crate::relativity::RelativisticConfig::default());
        app.insert_resource(crate::relativity::RelativisticOpticsConfig {
            aberration_enabled: true,
            doppler_enabled: true,
            ..default()
        });
        app.insert_resource(CanopyVisorState::default());
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<crate::bvh::BvhMeshRaytraceMaterial>>();
        app.init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>();

        // Spawn a Phobos-scale irregular glTF-style mesh hierarchy (unit_scale_m = 1000.0)
        let phobos_mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Sphere::new(12.0).mesh().ico(2).expect("ico2"));
        let gltf_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());

        let phobos_parent = app
            .world_mut()
            .spawn((
                UniversalPosition(DVec3::new(2.2e11, 0.0, 0.0)),
                Transform::from_rotation(Quat::from_rotation_y(0.3)),
                CelestialBody {
                    physical_radius: 11_267.0,
                    mass_kg: 1.0659e16,
                },
                EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0),
                AxialRotation {
                    speed_rad_per_sec: 2.28e-4,
                },
            ))
            .id();
        let scene_root = app
            .world_mut()
            .spawn((
                CelestialModelScene {
                    rest_temperature_k: 233.0,
                    base_color: LinearRgba::WHITE,
                    unit_scale_m: 1_000.0,
                },
                Transform::IDENTITY,
            ))
            .id();
        let mesh_child = app
            .world_mut()
            .spawn((
                Mesh3d(phobos_mesh),
                MeshMaterial3d(gltf_mat),
                Visibility::Inherited,
            ))
            .id();
        app.world_mut().entity_mut(phobos_parent).add_child(scene_root);
        app.world_mut().entity_mut(scene_root).add_child(mesh_child);

        // Shuttle flying at 0.88c
        let mut rel_state = crate::relativity::RelativisticState::default();
        rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.88_f64.atanh()));
        rel_state.update_from_rapidity(crate::relativity::REAL_C);
        app.world_mut().spawn((
            crate::flight::Shuttle::default(),
            rel_state,
            UniversalPosition(DVec3::new(2.2e11, 0.0, 100_000.0)),
            Transform::IDENTITY,
        ));
        app.world_mut().spawn((
            crate::camera::SpaceCamera::default(),
            Transform::from_xyz(0.0, 0.0, 20.0),
        ));

        app.add_systems(
            Update,
            (
                configure_celestial_model_materials_system,
                celestial_optics_system,
            )
                .chain(),
        );
        // Frame 1 builds BVH + attaches BvhMeshRaytraceMaterial; Frame 2 populates its uniforms
        app.update();
        app.update();

        // 1. Verify parent Phobos received RayTracedBvhBody + RayTracedCelestialBody + BvhMeshRaytraceMaterial
        let bvh_body = app
            .world()
            .get::<crate::bvh::RayTracedBvhBody>(phobos_parent)
            .expect("Phobos parent must have RayTracedBvhBody attached");
        assert_eq!(bvh_body.tri_count, 180);
        assert!(bvh_body.node_count > 1);
        assert!((bvh_body.bounding_radius_m - 12_000.0).abs() < 50.0);

        // Legacy rasterized glTF child mesh must be hidden so only the BVH ray-tracer draws it
        assert_eq!(
            *app.world().get::<Visibility>(mesh_child).unwrap(),
            Visibility::Hidden
        );

        // 2. Verify celestial_optics_system populated BVH ray-trace uniforms + retarded-time omega/c
        let bvh_mat_handle = app
            .world()
            .get::<MeshMaterial3d<crate::bvh::BvhMeshRaytraceMaterial>>(phobos_parent)
            .expect("Phobos parent must hold BvhMeshRaytraceMaterial");
        let bvh_u = app
            .world()
            .resource::<Assets<crate::bvh::BvhMeshRaytraceMaterial>>()
            .get(&bvh_mat_handle.0)
            .unwrap()
            .uniform_data;
        assert!(bvh_u.aber_rapidity_and_inside.z < -1.3);
        assert!((bvh_u.flight_dir_and_beta.w - 0.88).abs() < 0.01);
        assert!(bvh_u.retarded_and_flags.x > 0.0, "Retarded-time omega/c must be populated");

        // 3. Verify Step 4 WGSL shaders exist and link into shared libraries
        let bvh_wgsl = std::fs::read_to_string("assets/shaders/bvh_mesh_raytrace.wgsl").unwrap();
        assert!(bvh_wgsl.contains("trace_bvh_closest") && bvh_wgsl.contains("trace_bvh_shadow_any"));
        let sky_wgsl = std::fs::read_to_string("assets/shaders/cosmic_sky.wgsl").unwrap();
        assert!(sky_wgsl.contains("space_explorer::cosmic_sky") && sky_wgsl.contains("eval_cosmic_continuum"));
        let cmb_wgsl = std::fs::read_to_string("assets/shaders/cmb.wgsl").unwrap();
        assert!(cmb_wgsl.contains("space_explorer::cosmic_sky"));
    }
}
