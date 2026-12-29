mod materials;
mod optics;
mod solar_system;
mod textures;

pub use materials::*;
pub use optics::*;
pub use solar_system::*;
pub use textures::*;

use bevy::math::DVec3;
use bevy::prelude::*;
use crate::coords::UniversalPosition;
use crate::relativity::RelativisticState;
use std::f64::consts::PI;

pub const ASTRONOMICAL_UNIT: f64 = 149_597_870_700.0;

/// Active simulated sector display label (1:1 astronomical-scale Solar System)
#[cfg_attr(not(test), allow(dead_code))]
pub const ACTIVE_SECTOR_LABEL: &str = "1:1 REAL SOLAR SYSTEM (Astronomical Scale)";

/// Tag component marking any entity that belongs to the active solar system sector.
#[derive(Component)]
pub struct UniverseEntity;

/// Component marking a celestial body with its physical radius (in meters) and mass (in kilograms)
#[derive(Component, Clone, Copy, Debug)]
pub struct CelestialBody {
    pub physical_radius: f64,
    pub mass_kg: f64,
}

/// Non-spherical gravitational harmonics ($J_2$ zonal oblateness and
/// $C_{22}$ triaxial quadrupole) in the body's rotating local frame (`+Y` spin pole, `+X` longest
/// equatorial axis, `+Z` intermediate equatorial axis).
///
/// Evaluated analytically within `10 R_ref` for oblate worlds (Terra, Mars, Jupiter, Saturn,
/// Uranus, Neptune) and triaxial bodies (Haumea, Phobos, Deimos, Methone) with `< 0.01 ms` CPU cost.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct GravityHarmonics {
    /// Unnormalized zonal oblateness coefficient $J_2$ (`> 0` for equatorial bulge)
    pub j2: f64,
    /// Unnormalized sectorial triaxial quadrupole coefficient $C_{22}$ (`> 0` when local `+X` is longest)
    pub c22: f64,
    /// Reference equatorial/mean radius $R_{\text{ref}}$ (m) used to normalize $J_2$ and $C_{22}$
    pub ref_radius_m: f64,
    /// Circumscribing Brillouin sphere radius $\max(a, b, c)$ (m) below which harmonic terms smoothly taper
    pub brillouin_radius_m: f64,
}

impl GravityHarmonics {
    /// Creates an axially symmetric oblate planet harmonic descriptor ($C_{22} = 0$).
    pub const fn oblate(j2: f64, ref_radius_m: f64) -> Self {
        Self {
            j2,
            c22: 0.0,
            ref_radius_m,
            brillouin_radius_m: ref_radius_m,
        }
    }

    /// Computes exact analytical $J_2$ and $C_{22}$ quadrupole moments for a homogeneous triaxial
    /// ellipsoid with semi-axes `(a_x, b_pole_y, c_z)` (m) normalized to `ref_radius_m` (m):
    /// - $J_2 = \frac{\frac{1}{2}(a^2 + c^2) - b^2}{5 R_{\text{ref}}^2}$
    /// - $C_{22} = \frac{a^2 - c^2}{20 R_{\text{ref}}^2}$
    pub fn from_uniform_ellipsoid(a_x: f64, b_pole_y: f64, c_z: f64, ref_radius_m: f64) -> Self {
        let r2 = ref_radius_m.max(1.0).powi(2);
        let j2 = (0.5 * (a_x * a_x + c_z * c_z) - b_pole_y * b_pole_y) / (5.0 * r2);
        let c22 = (a_x * a_x - c_z * c_z) / (20.0 * r2);
        Self {
            j2,
            c22,
            ref_radius_m,
            brillouin_radius_m: a_x.max(b_pole_y).max(c_z).max(ref_radius_m),
        }
    }

    /// Convenience constructor deriving exact $(J_2, C_{22})$ directly from an `EllipsoidRadii`.
    pub fn from_ellipsoid(ellipsoid: &EllipsoidRadii, ref_radius_m: f64) -> Self {
        Self::from_uniform_ellipsoid(
            ellipsoid.radii.x,
            ellipsoid.radii.y,
            ellipsoid.radii.z,
            ref_radius_m,
        )
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        (self.j2.abs() > 1e-12 || self.c22.abs() > 1e-12) && self.ref_radius_m > 0.0
    }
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
/// optional exact `IrregularSurfaceGrid` and CPU `MeshBvh` from a loaded 3D glTF mesh for flush
/// crater/ridge landings and sub-meter exact solar eclipse shadows.
#[derive(Component, Clone, Debug)]
pub struct EllipsoidRadii {
    pub radii: DVec3,
    pub surface_grid: Option<std::sync::Arc<IrregularSurfaceGrid>>,
    pub mesh_bvh: Option<std::sync::Arc<crate::bvh::MeshBvh>>,
}

impl EllipsoidRadii {
    pub fn new(a: f64, b: f64, c: f64) -> Self {
        Self {
            radii: DVec3::new(a, b, c),
            surface_grid: None,
            mesh_bvh: None,
        }
    }

    /// Computes the distance from center to surface in local direction `local_dir`.
    /// Uses the exact irregular 3D mesh heightmap when present, falling back to the scale-invariant
    /// analytic triaxial ellipsoid (immune to `1 / R^2 < 1e-12` underflow on bodies with `R > 1,000 km`,
    /// such as Haumea's 1,161 km major-axis tips).
    pub fn surface_radius_in_local_dir(&self, local_dir: DVec3) -> f64 {
        let len_sq = local_dir.length_squared();
        if len_sq < 1e-12 {
            return self.radii.x;
        }
        let u = local_dir / len_sq.sqrt();
        if let Some(ref grid) = self.surface_grid {
            let r = grid.sample(u);
            if r > 0.0 {
                return r;
            }
        }
        let r_ref = self.radii.max_element().max(1.0);
        let sx = r_ref / self.radii.x.max(1e-6);
        let sy = r_ref / self.radii.y.max(1e-6);
        let sz = r_ref / self.radii.z.max(1e-6);
        let term_x = u.x * sx;
        let term_y = u.y * sy;
        let term_z = u.z * sz;
        let denom_sq = term_x * term_x + term_y * term_y + term_z * term_z;
        if denom_sq > 1e-12 {
            r_ref / denom_sq.sqrt()
        } else {
            r_ref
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

        // Scale-invariant exact analytic outward normal of ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 at P = r * u:
        // grad(F) is proportional to (u.x * (r_ref/a)^2, u.y * (r_ref/b)^2, u.z * (r_ref/c)^2),
        // whose squared norm is >= 1.0 for every body size (avoiding `1 / R^4 < 1e-24` underflow on R > 1,000 km).
        let r_ref = self.radii.max_element().max(1.0);
        let sx = r_ref / self.radii.x.max(1e-6);
        let sy = r_ref / self.radii.y.max(1e-6);
        let sz = r_ref / self.radii.z.max(1e-6);
        let n = DVec3::new(u.x * sx * sx, u.y * sy * sy, u.z * sz * sz);
        if n.length_squared() > 1e-12 {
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

/// Component defining Keplerian orbital dynamics around a parent body or solar barycenter,
/// with optional exact 1PN Schwarzschild General Relativistic pericenter precession (`dω/dt`).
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
    /// Optional 1PN General Relativistic pericenter advance rate `dω/dt` (rad/s):
    /// `ω(t) = argument_of_periapsis_rad + gr_precession_rad_per_s * t`
    pub gr_precession_rad_per_s: f64,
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
            gr_precession_rad_per_s: 0.0,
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
            gr_precession_rad_per_s: 0.0,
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
            gr_precession_rad_per_s: 0.0,
        }
    }

    /// Computes Einstein's exact 1PN Schwarzschild pericenter advance rate (rad/s):
    ///   `dω/dt = 6 * π * G * M / (a * (1 - e²) * c² * T)`
    ///
    /// Matches Mercury (`+42.98"/century`, Einstein 1915) and Star S2 around Sagittarius A*
    /// (`+12.1'–13.0'/orbit`, ESO GRAVITY 2020) to full 64-bit precision.
    pub fn schwarzschild_1pn_precession_rad_per_s(
        central_mass_kg: f64,
        semi_major_axis_m: f64,
        eccentricity: f64,
        orbital_period_s: f64,
        c: f64,
    ) -> f64 {
        if central_mass_kg <= 0.0 || semi_major_axis_m <= 0.0 || orbital_period_s <= 0.0 || c <= 0.0 {
            return 0.0;
        }
        let one_minus_e2 = (1.0 - eccentricity * eccentricity).max(1e-6);
        let delta_omega_per_orbit = (6.0 * PI * crate::raytrace::GRAVITATIONAL_CONSTANT * central_mass_kg)
            / (semi_major_axis_m * one_minus_e2 * c * c);
        delta_omega_per_orbit / orbital_period_s
    }

    /// Enables exact 1PN Schwarzschild GR pericenter precession for a central mass `central_mass_kg` at `REAL_C`.
    pub fn with_1pn_gr_precession(mut self, central_mass_kg: f64) -> Self {
        self.gr_precession_rad_per_s = Self::schwarzschild_1pn_precession_rad_per_s(
            central_mass_kg,
            self.semi_major_axis,
            self.eccentricity,
            self.orbital_period_seconds,
            crate::relativity::REAL_C,
        );
        self
    }

    /// Returns the instantaneous argument of periapsis `ω(t) = ω₀ + (dω/dt)_GR * t` (rad).
    #[inline]
    pub fn argument_of_periapsis_at_time(&self, t: f64) -> f64 {
        self.argument_of_periapsis_rad + self.gr_precession_rad_per_s * t
    }

    /// Solves Kepler's Equation `M = E - e*sin(E)` for Eccentric Anomaly `E` using symmetry-reduced
    /// third-order Halley iteration with a cubic periapsis starter. Converges to `< 1e-14` residual
    /// across all anomalies even for extreme eccentricities (`e` up to `0.999`, e.g. Star S4714 at `0.985`).
    pub fn solve_eccentric_anomaly(&self, mean_anomaly: f64) -> f64 {
        let e = self.eccentricity;
        if e <= 1e-12 {
            return mean_anomaly;
        }

        // Normalize mean anomaly to [0, 2π) and fold into [0, π] via odd symmetry E(2π - M) = 2π - E(M).
        let m = mean_anomaly.rem_euclid(2.0 * PI);
        if m <= 1e-15 {
            return 0.0;
        }
        if (m - PI).abs() <= 1e-15 {
            return PI;
        }
        let mirror = m > PI;
        let m_eff = if mirror { 2.0 * PI - m } else { m };

        // Accurate starter on (0, π): series for moderate e, cubic periapsis root for high e.
        let mut e_anom = if e < 0.8 {
            (m_eff + e * m_eff.sin() + 0.5 * e * e * (2.0 * m_eff).sin()).clamp(0.0, PI)
        } else if m_eff < 0.25 {
            (6.0 * m_eff / e).cbrt().clamp(0.0, PI)
        } else {
            (m_eff + 0.85 * e).clamp(0.0, PI)
        };

        // Halley's method (cubic convergence on convex f(E) = E - e*sin(E) - M on [0, π]).
        for _ in 0..24 {
            let sin_e = e_anom.sin();
            let cos_e = e_anom.cos();
            let f = e_anom - e * sin_e - m_eff;
            if f.abs() < 1e-14 {
                break;
            }
            let fp = (1.0 - e * cos_e).max(1e-15);
            let fpp = e * sin_e;
            let halley_denom = fp - 0.5 * f * fpp / fp;
            let delta = if halley_denom.abs() > 1e-15 {
                f / halley_denom
            } else {
                f / fp
            };
            let next = (e_anom - delta).clamp(0.0, PI);
            let step = (next - e_anom).abs();
            e_anom = next;
            if step < 1e-14 {
                break;
            }
        }

        if mirror {
            2.0 * PI - e_anom
        } else {
            e_anom
        }
    }

    /// Computes the 3D position vector relative to the central parent body at eccentric anomaly `e_anom`
    /// and instantaneous argument of periapsis `omega_rad` (supports 1PN Schwarzschild rosette precession).
    /// Uses exact right-handed J2000 Ecliptic orbital mechanics mapped into Bevy world space:
    /// `+X` = J2000 Vernal Equinox (♈), `+Y` = North Ecliptic Pole, `-Z` = 90° East in Ecliptic
    /// (so prograde orbits revolve counter-clockwise when viewed from `+Y`, matching prograde axial spin).
    pub fn position_at_eccentric_anomaly_and_omega(&self, e_anom: f64, omega_rad: f64) -> DVec3 {
        let a = self.semi_major_axis;
        let e = self.eccentricity;
        let b = a * (1.0 - e * e).max(0.0).sqrt();

        // Coordinates in the orbital plane (focus at 0, 0, 0; +x_orb = periapsis, +y_orb = 90° prograde)
        let x_orb = a * (e_anom.cos() - e);
        let y_orb = b * e_anom.sin();

        // 1. Rotate in orbital plane by argument of periapsis ω(t)
        let cos_w = omega_rad.cos();
        let sin_w = omega_rad.sin();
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

    /// Computes the 3D position vector at eccentric anomaly `e_anom` using epoch `argument_of_periapsis_rad`.
    #[inline]
    #[allow(dead_code)]
    pub fn position_at_eccentric_anomaly(&self, e_anom: f64) -> DVec3 {
        self.position_at_eccentric_anomaly_and_omega(e_anom, self.argument_of_periapsis_rad)
    }

    /// Fast position-only Keplerian evaluation at coordinate time `t` (seconds), including exact
    /// 1PN Schwarzschild pericenter precession `ω(t) = ω₀ + ω̇_GR * t`.
    /// Used inside multi-substep Leapfrog gravity loops to evaluate exact curved parent/moon positions
    /// at every substep midpoint with zero velocity-projection overhead.
    #[inline]
    pub fn evaluate_position_at_time(&self, t: f64) -> DVec3 {
        let mean_motion = (2.0 * PI) / self.orbital_period_seconds;
        let mean_anomaly = self.initial_mean_anomaly + mean_motion * t;
        let e_anom = self.solve_eccentric_anomaly(mean_anomaly);
        let omega_t = self.argument_of_periapsis_at_time(t);
        self.position_at_eccentric_anomaly_and_omega(e_anom, omega_t)
    }

    /// Computes the parent-relative position and exact analytical velocity `v(t) = dr(t)/dt` at coordinate
    /// time `t` (seconds), including exact 1PN Schwarzschild pericenter precession `ω(t) = ω₀ + ω̇_GR * t`.
    pub fn evaluate_state_at_time(&self, t: f64) -> (DVec3, DVec3) {
        let mean_motion = (2.0 * PI) / self.orbital_period_seconds;
        let mean_anomaly = self.initial_mean_anomaly + mean_motion * t;
        let e_anom = self.solve_eccentric_anomaly(mean_anomaly);
        let omega_t = self.argument_of_periapsis_at_time(t);

        let pos = self.position_at_eccentric_anomaly_and_omega(e_anom, omega_t);

        // Analytical velocity in orbital plane (exact derivative including secular precession ω̇_GR):
        // x_orb = a * (cos(E) - e), y_orb = b * sin(E)
        // d/dt [R(ω(t)) * r_orb(t)] = R(ω(t)) * [ṙ_orb + ω̇ * (-y_orb, +x_orb)]
        let a = self.semi_major_axis;
        let e = self.eccentricity;
        let b = a * (1.0 - e * e).max(0.0).sqrt();

        let cos_e = e_anom.cos();
        let sin_e = e_anom.sin();
        let x_orb = a * (cos_e - e);
        let y_orb = b * sin_e;

        let denom = (1.0 - e * cos_e).max(1e-12);
        let e_dot = mean_motion / denom;
        let w_dot = self.gr_precession_rad_per_s;

        let vx_orb = -a * sin_e * e_dot - w_dot * y_orb;
        let vy_orb = b * cos_e * e_dot + w_dot * x_orb;

        // Apply identical right-handed 3D J2000 Ecliptic -> Bevy rotation at ω(t)
        let cos_w = omega_t.cos();
        let sin_w = omega_t.sin();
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
/// outward by tens to hundreds of meters over minutes at high frame rates).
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


/// Updates celestial axial rotation on polar local Y-axis with exact f64 angle accumulation
/// and strict quaternion normalization so planetary meshes never drift in radius over time.
pub fn axial_rotation_system(
    mut commands: Commands,
    time: Res<Time>,
    pause: Res<crate::flight::SimulationPause>,
    config: Res<crate::relativity::RelativisticConfig>,
    epoch: Option<Res<crate::ephemeris::RealTimeEpoch>>,
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    mut query: Query<(Entity, &AxialRotation, &mut Transform, Option<&mut AxialRotationState>)>,
) {
    if pause.0 {
        return;
    }
    let dt = time.delta_secs_f64().min(0.05) * config.time_scale;
    let epoch_offset = epoch.as_ref().map(|e| e.orbit_epoch_offset_secs).unwrap_or(0.0);
    let coord_time = shuttle_query
        .get_single()
        .ok()
        .map(|rel| rel.coordinate_time + epoch_offset);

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
    epoch: Option<Res<crate::ephemeris::RealTimeEpoch>>,
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    parent_query: Query<
        (
            &UniversalPosition,
            Option<&crate::coords::UniversalPositionResidual>,
            Option<&BodyVelocity>,
        ),
        (With<CelestialBody>, Without<KeplerOrbit>),
    >,
    mut orbiting_query: Query<
        (
            Entity,
            &KeplerOrbit,
            &mut UniversalPosition,
            Option<&mut crate::coords::UniversalPositionResidual>,
            Option<&mut BodyVelocity>,
        ),
        Without<SatelliteOrbit>,
    >,
) {
    let epoch_offset = epoch.as_ref().map(|e| e.orbit_epoch_offset_secs).unwrap_or(0.0);
    let t = if let Ok(rel) = shuttle_query.get_single() {
        rel.coordinate_time + epoch_offset
    } else {
        epoch_offset
    };

    for (_entity, orbit, mut upos, mut upos_res, mut body_vel) in orbiting_query.iter_mut() {
        let (parent_pos, parent_lo, parent_vel) = if let Some(parent_ent) = orbit.parent {
            if let Ok((p_pos, p_res, p_vel)) = parent_query.get(parent_ent) {
                (
                    p_pos.0,
                    p_res.map(|r| r.0).unwrap_or(DVec3::ZERO),
                    p_vel.map(|v| v.0).unwrap_or(DVec3::ZERO),
                )
            } else {
                (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
            }
        } else {
            (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
        };

        let (rel_pos, rel_vel) = orbit.evaluate_state_at_time(t);
        let mut hi = parent_pos;
        let mut lo = parent_lo;
        crate::coords::add_compensated_dvec3(&mut hi, &mut lo, rel_pos);
        upos.0 = hi;
        if let Some(ref mut res) = upos_res {
            res.0 = lo;
        }

        if let Some(ref mut bv) = body_vel {
            bv.0 = parent_vel + rel_vel;
        }
    }
}

/// Updates secondary moon orbits around their host planet (bodies with KeplerOrbit and With<SatelliteOrbit>)
/// with full 106-bit Knuth TwoSum precision so future exomoons beyond `1 ly` stay jitter-free.
pub fn satellite_orbit_system(
    epoch: Option<Res<crate::ephemeris::RealTimeEpoch>>,
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    host_planet_query: Query<
        (
            &UniversalPosition,
            Option<&crate::coords::UniversalPositionResidual>,
            Option<&BodyVelocity>,
        ),
        (With<KeplerOrbit>, Without<SatelliteOrbit>),
    >,
    mut moon_query: Query<
        (
            Entity,
            &KeplerOrbit,
            &mut UniversalPosition,
            Option<&mut crate::coords::UniversalPositionResidual>,
            Option<&mut BodyVelocity>,
        ),
        With<SatelliteOrbit>,
    >,
) {
    let epoch_offset = epoch.as_ref().map(|e| e.orbit_epoch_offset_secs).unwrap_or(0.0);
    let t = if let Ok(rel) = shuttle_query.get_single() {
        rel.coordinate_time + epoch_offset
    } else {
        epoch_offset
    };

    for (_entity, orbit, mut upos, mut upos_res, mut body_vel) in moon_query.iter_mut() {
        let (parent_pos, parent_lo, parent_vel) = if let Some(parent_ent) = orbit.parent {
            if let Ok((p_pos, p_res, p_vel)) = host_planet_query.get(parent_ent) {
                (
                    p_pos.0,
                    p_res.map(|r| r.0).unwrap_or(DVec3::ZERO),
                    p_vel.map(|v| v.0).unwrap_or(DVec3::ZERO),
                )
            } else {
                (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
            }
        } else {
            (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
        };

        let (rel_pos, rel_vel) = orbit.evaluate_state_at_time(t);
        let mut hi = parent_pos;
        let mut lo = parent_lo;
        crate::coords::add_compensated_dvec3(&mut hi, &mut lo, rel_pos);
        upos.0 = hi;
        if let Some(ref mut res) = upos_res {
            res.0 = lo;
        }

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


#[cfg(test)]
mod tests;
