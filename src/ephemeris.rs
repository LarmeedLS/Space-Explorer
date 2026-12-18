//! Offline NASA JPL J2000.0 Ephemeris & IAU Planetary Rotation Engine.
//!
//! Computes authentic real-time planetary orbital states, Lunar phase, Greenwich Mean Sidereal Time
//! (GMST), axial obliquities, and IAU prime-meridian rotations directly from the local OS UTC clock
//! (`SystemTime::now()`) using closed-form analytical equations — requiring zero internet connection
//! and zero external crates.
//!
//! ## Coordinate Frame (Right-Handed J2000 Ecliptic → Bevy World)
//! - `+X` : J2000 Vernal Equinox (♈)
//! - `+Y` : North Ecliptic Pole (`+Z_ecl`)
//! - `-Z` : 90° East in the J2000 Ecliptic (`+Y_ecl`), so prograde orbits move counter-clockwise
//!          when viewed from `+Y`, matching prograde axial spin (`DQuat::from_rotation_y(+θ)`).

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use std::f64::consts::{PI, TAU};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::celestial::{KeplerOrbit, ASTRONOMICAL_UNIT};

/// Unix timestamp (seconds since 1970-01-01 00:00:00 UTC) of the J2000.0 epoch (2000-01-01 12:00:00 UTC).
pub const UNIX_AT_J2000: f64 = 946_728_000.0;

/// Julian Date of the J2000.0 epoch.
pub const JD_AT_J2000: f64 = 2_451_545.0;

/// Seconds per Julian day.
pub const SECONDS_PER_DAY: f64 = 86_400.0;

/// Days per Julian century.
pub const DAYS_PER_CENTURY: f64 = 36_525.0;

/// Converts ICRS J2000.0 Equatorial spherical coordinates (`ra_deg`, `dec_deg`, `distance_m`)
/// into exact Space-Explorer heliocentric J2000 Ecliptic Bevy world coordinates (`UniversalPosition`):
/// - `+X` : J2000 Vernal Equinox (RA 0h, Dec 0°)
/// - `+Y` : North Ecliptic Pole (RA 18h, Dec +66.56°)
/// - `-Z` : 90° East in the J2000 Ecliptic (RA 6h, Dec +23.44°, Summer Solstice)
pub fn icrs_j2000_to_bevy_position(ra_deg: f64, dec_deg: f64, distance_m: f64) -> DVec3 {
    let alpha = ra_deg.to_radians();
    let delta = dec_deg.to_radians();

    let x_eq = delta.cos() * alpha.cos();
    let y_eq = delta.cos() * alpha.sin();
    let z_eq = delta.sin();

    let cos_e = J2000_OBLIQUITY_RAD.cos();
    let sin_e = J2000_OBLIQUITY_RAD.sin();
    let x_ecl = x_eq;
    let y_ecl = y_eq * cos_e + z_eq * sin_e;
    let z_ecl = -y_eq * sin_e + z_eq * cos_e;

    DVec3::new(x_ecl, z_ecl, -y_ecl) * distance_m
}

/// Mean obliquity of the J2000.0 ecliptic in radians (23.4392911°).
pub const J2000_OBLIQUITY_RAD: f64 = 23.439_291_1 * PI / 180.0;

/// Resource storing the real-world UTC epoch captured when the simulation started (or reset).
/// `coordinate_time == 0.0` corresponds to `unix_secs_at_t0` / `j2000_days_at_t0`, so mission clocks
/// (`τ`, `t`) remain zero-based for clean relativistic time-dilation comparison while the Solar System
/// initializes at authentic real-world positions and rotations.
#[derive(Resource, Debug, Clone, Copy)]
pub struct RealTimeEpoch {
    /// Real-world UTC Unix timestamp (seconds since 1970-01-01 00:00:00 UTC) at `coordinate_time = 0`.
    pub unix_secs_at_t0: f64,
    /// Days since J2000.0 (2000-01-01 12:00:00 UTC) at `coordinate_time = 0`.
    pub j2000_days_at_t0: f64,
    /// Original startup UTC Unix timestamp used when `KeplerOrbit` & `AxialRotationState` components were spawned.
    pub startup_unix_secs: f64,
    /// Original startup J2000 days used when `KeplerOrbit` & `AxialRotationState` components were spawned.
    pub startup_j2000_days: f64,
    /// Seconds elapsed between startup epoch and the latest respawn reset (`unix_secs_at_t0 - startup_unix_secs`).
    /// Added to `coordinate_time` when evaluating live orbits & axial rotations so respawning jumps all bodies
    /// cleanly to the current real-world wall-clock time while resetting mission clocks (`τ`, `t`) to `00:00.00`.
    pub orbit_epoch_offset_secs: f64,
}

impl RealTimeEpoch {
    /// Captures the current OS UTC clock (offline, zero network).
    pub fn now() -> Self {
        let unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(UNIX_AT_J2000);
        Self::from_unix_secs(unix_secs)
    }

    /// Constructs an epoch from a specific UTC Unix timestamp (useful for deterministic unit tests).
    pub fn from_unix_secs(unix_secs: f64) -> Self {
        let j2000_days = (unix_secs - UNIX_AT_J2000) / SECONDS_PER_DAY;
        Self {
            unix_secs_at_t0: unix_secs,
            j2000_days_at_t0: j2000_days,
            startup_unix_secs: unix_secs,
            startup_j2000_days: j2000_days,
            orbit_epoch_offset_secs: 0.0,
        }
    }

    /// Constructs an epoch from days since J2000.0.
    #[allow(dead_code)]
    pub fn from_j2000_days(j2000_days: f64) -> Self {
        let unix_secs = UNIX_AT_J2000 + j2000_days * SECONDS_PER_DAY;
        Self {
            unix_secs_at_t0: unix_secs,
            j2000_days_at_t0: j2000_days,
            startup_unix_secs: unix_secs,
            startup_j2000_days: j2000_days,
            orbit_epoch_offset_secs: 0.0,
        }
    }

    /// Updates `t = 0` to a new real-world UTC timestamp (e.g. on `[Shift+R]` respawn), preserving
    /// `startup_unix_secs` so live Kepler orbits & axial rotations stay seamlessly aligned without drift.
    pub fn reset_to_unix_secs(&mut self, new_unix_secs: f64) {
        self.unix_secs_at_t0 = new_unix_secs;
        self.j2000_days_at_t0 = (new_unix_secs - UNIX_AT_J2000) / SECONDS_PER_DAY;
        self.orbit_epoch_offset_secs = new_unix_secs - self.startup_unix_secs;
    }

    /// Updates `t = 0` to the current OS wall-clock UTC time (called on `[Shift+R]` respawn).
    pub fn reset_to_now(&mut self) {
        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(self.unix_secs_at_t0);
        self.reset_to_unix_secs(now_unix);
    }

    /// Effective ephemeris time (seconds since startup `KeplerOrbit` epoch) for a mission `coordinate_time`.
    #[inline]
    pub fn ephemeris_time(&self, coordinate_time_secs: f64) -> f64 {
        coordinate_time_secs + self.orbit_epoch_offset_secs
    }

    /// Returns the simulated UTC Unix timestamp at a given elapsed `coordinate_time` (seconds).
    pub fn simulated_unix_secs(&self, coordinate_time_secs: f64) -> f64 {
        self.unix_secs_at_t0 + coordinate_time_secs
    }

    /// Returns the Julian Date at `coordinate_time = 0`.
    #[allow(dead_code)]
    pub fn julian_date_at_t0(&self) -> f64 {
        JD_AT_J2000 + self.j2000_days_at_t0
    }
}

impl Default for RealTimeEpoch {
    fn default() -> Self {
        Self::now()
    }
}

/// Converts a UTC calendar date/time (`year`, `month` 1..=12, `day` 1..=31, `hour`, `min`, `sec`)
/// into a UTC Unix timestamp (seconds since 1970-01-01 00:00:00 UTC) using Howard Hinnant's
/// exact proleptic Gregorian algorithm.
#[cfg(test)]
pub fn utc_to_unix_secs(year: i64, month: u32, day: u32, hour: u32, minute: u32, second: f64) -> f64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64; // [0, 399]
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    let days_since_unix = era * 146_097 + (doe as i64) - 719_468;
    (days_since_unix as f64) * SECONDS_PER_DAY
        + (hour as f64) * 3600.0
        + (minute as f64) * 60.0
        + second
}

/// Converts a UTC Unix timestamp into a formatted `YYYY-MM-DD HH:MM:SS UTC` string.
/// Falls back cleanly to Julian-year display if relativistic travel pushes the date past year 9999.
pub fn format_utc_timestamp(unix_secs: f64) -> String {
    if !unix_secs.is_finite() {
        return "UTC OVERFLOW".to_string();
    }
    let total_secs = unix_secs.floor();
    let days_since_unix_f = (total_secs / SECONDS_PER_DAY).floor();
    // Beyond ±1e11 days (~270 million years), show Julian year to prevent i64 overflow
    if days_since_unix_f.abs() > 3.65e9 {
        let approx_year = 1970.0 + unix_secs / 31_557_600.0;
        if approx_year.abs() >= 1e6 {
            return format!("YEAR {:.2e} UTC", approx_year);
        }
        return format!("YEAR {:+.0} UTC", approx_year);
    }

    let days_since_unix = days_since_unix_f as i64;
    let sec_of_day = (total_secs - days_since_unix_f * SECONDS_PER_DAY).clamp(0.0, 86_399.0) as u32;
    let hour = sec_of_day / 3600;
    let minute = (sec_of_day % 3600) / 60;
    let second = sec_of_day % 60;

    // Howard Hinnant civil_from_days
    let z = days_since_unix + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };

    if (0..=9999).contains(&year) {
        format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC", year, m, d, hour, minute, second)
    } else {
        format!("{:+}-{:02}-{:02} {:02}:{:02}:{:02} UTC", year, m, d, hour, minute, second)
    }
}

/// NASA JPL Table 1 J2000.0 Keplerian elements with secular rates per Julian century (`T = d / 36525`).
#[derive(Debug, Clone, Copy)]
pub struct JplElements {
    pub a0_au: f64,
    pub a_dot_au: f64,
    pub e0: f64,
    pub e_dot: f64,
    pub i0_deg: f64,
    pub i_dot_deg: f64,
    pub l0_deg: f64,
    pub l_dot_deg: f64,
    pub w_bar0_deg: f64,
    pub w_bar_dot_deg: f64,
    pub omega0_deg: f64,
    pub omega_dot_deg: f64,
    pub sidereal_period_secs: f64,
}

impl JplElements {
    /// Evaluates the osculating `KeplerOrbit` at `j2000_days` (days since J2000.0) so that
    /// `orbit.evaluate_state_at_time(0.0)` gives the exact heliocentric state at `j2000_days`.
    pub fn to_kepler_orbit(&self, parent: Option<Entity>, j2000_days: f64) -> KeplerOrbit {
        let t = j2000_days / DAYS_PER_CENTURY;

        let a_m = (self.a0_au + self.a_dot_au * t).max(0.01) * ASTRONOMICAL_UNIT;
        let e = (self.e0 + self.e_dot * t).clamp(0.0, 0.999);
        let inc_rad = (self.i0_deg + self.i_dot_deg * t).to_radians();
        let l_deg = self.l0_deg + self.l_dot_deg * t;
        let w_bar_deg = self.w_bar0_deg + self.w_bar_dot_deg * t;
        let omega_deg = self.omega0_deg + self.omega_dot_deg * t;

        let arg_peri_rad = (w_bar_deg - omega_deg).to_radians().rem_euclid(TAU);
        let mean_anom_rad = (l_deg - w_bar_deg).to_radians().rem_euclid(TAU);
        let omega_rad = omega_deg.to_radians().rem_euclid(TAU);

        KeplerOrbit::eccentric(
            parent,
            a_m,
            e,
            inc_rad,
            omega_rad,
            arg_peri_rad,
            self.sidereal_period_secs,
            mean_anom_rad,
        )
    }
}

/// NASA JPL Standish Table 1 (1800–2050 AD) J2000.0 elements for the 8 major planets + Pluto.
pub const MERCURY_JPL: JplElements = JplElements {
    a0_au: 0.387_099_27,
    a_dot_au: 0.000_000_37,
    e0: 0.205_635_93,
    e_dot: 0.000_019_06,
    i0_deg: 7.004_979_02,
    i_dot_deg: -0.005_947_49,
    l0_deg: 252.250_323_50,
    l_dot_deg: 149_472.674_111_75,
    w_bar0_deg: 77.457_796_28,
    w_bar_dot_deg: 0.160_476_89,
    omega0_deg: 48.330_765_93,
    omega_dot_deg: -0.125_340_81,
    sidereal_period_secs: 7_600_543.8,
};

pub const VENUS_JPL: JplElements = JplElements {
    a0_au: 0.723_335_66,
    a_dot_au: 0.000_003_90,
    e0: 0.006_776_72,
    e_dot: -0.000_041_07,
    i0_deg: 3.394_676_05,
    i_dot_deg: -0.000_788_90,
    l0_deg: 181.979_099_50,
    l_dot_deg: 58_517.815_387_29,
    w_bar0_deg: 131.602_467_18,
    w_bar_dot_deg: 0.002_683_29,
    omega0_deg: 76.679_842_55,
    omega_dot_deg: -0.277_694_18,
    sidereal_period_secs: 19_414_149.0,
};

pub const TERRA_JPL: JplElements = JplElements {
    a0_au: 1.000_002_61,
    a_dot_au: 0.000_005_62,
    e0: 0.016_711_23,
    e_dot: -0.000_043_92,
    i0_deg: -0.000_015_31,
    i_dot_deg: -0.012_946_68,
    l0_deg: 100.464_571_66,
    l_dot_deg: 35_999.372_449_81,
    w_bar0_deg: 102.937_681_93,
    w_bar_dot_deg: 0.323_273_64,
    omega0_deg: 0.0,
    omega_dot_deg: 0.0,
    sidereal_period_secs: 31_558_149.8,
};

pub const MARS_JPL: JplElements = JplElements {
    a0_au: 1.523_710_34,
    a_dot_au: 0.000_018_47,
    e0: 0.093_394_10,
    e_dot: 0.000_078_82,
    i0_deg: 1.849_691_42,
    i_dot_deg: -0.008_131_31,
    l0_deg: -4.553_432_05,
    l_dot_deg: 19_140.302_684_99,
    w_bar0_deg: -23.943_629_59,
    w_bar_dot_deg: 0.444_410_88,
    omega0_deg: 49.559_538_91,
    omega_dot_deg: -0.292_573_43,
    sidereal_period_secs: 59_355_072.0,
};

pub const JUPITER_JPL: JplElements = JplElements {
    a0_au: 5.202_887_00,
    a_dot_au: -0.000_116_07,
    e0: 0.048_386_24,
    e_dot: -0.000_132_53,
    i0_deg: 1.304_396_95,
    i_dot_deg: -0.001_837_14,
    l0_deg: 34.396_440_51,
    l_dot_deg: 3_034.746_127_75,
    w_bar0_deg: 14.728_479_83,
    w_bar_dot_deg: 0.212_526_68,
    omega0_deg: 100.473_909_09,
    omega_dot_deg: 0.204_691_06,
    sidereal_period_secs: 374_335_690.0,
};

pub const SATURN_JPL: JplElements = JplElements {
    a0_au: 9.536_675_94,
    a_dot_au: -0.001_250_60,
    e0: 0.053_861_79,
    e_dot: -0.000_509_91,
    i0_deg: 2.485_991_87,
    i_dot_deg: 0.001_936_09,
    l0_deg: 49.954_244_23,
    l_dot_deg: 1_222.493_622_01,
    w_bar0_deg: 92.598_878_31,
    w_bar_dot_deg: -0.418_972_16,
    omega0_deg: 113.662_424_48,
    omega_dot_deg: -0.288_677_94,
    sidereal_period_secs: 929_596_608.0,
};

pub const URANUS_JPL: JplElements = JplElements {
    a0_au: 19.189_164_64,
    a_dot_au: -0.001_961_76,
    e0: 0.047_257_44,
    e_dot: -0.000_043_97,
    i0_deg: 0.772_637_83,
    i_dot_deg: -0.002_429_39,
    l0_deg: 313.238_104_51,
    l_dot_deg: 428.482_027_85,
    w_bar0_deg: 170.954_276_30,
    w_bar_dot_deg: 0.408_052_81,
    omega0_deg: 74.016_925_03,
    omega_dot_deg: 0.042_405_89,
    sidereal_period_secs: 2_651_218_560.0,
};

pub const NEPTUNE_JPL: JplElements = JplElements {
    a0_au: 30.069_922_76,
    a_dot_au: 0.000_262_91,
    e0: 0.008_590_48,
    e_dot: 0.000_051_05,
    i0_deg: 1.770_043_47,
    i_dot_deg: 0.000_353_72,
    l0_deg: -55.120_029_69,
    l_dot_deg: 218.459_453_25,
    w_bar0_deg: 44.964_762_27,
    w_bar_dot_deg: -0.322_414_64,
    omega0_deg: 131.784_225_74,
    omega_dot_deg: -0.005_086_64,
    sidereal_period_secs: 5_200_329_600.0,
};

pub const PLUTO_JPL: JplElements = JplElements {
    a0_au: 39.482_116_75,
    a_dot_au: -0.000_315_96,
    e0: 0.248_827_30,
    e_dot: 0.000_051_70,
    i0_deg: 17.140_012_06,
    i_dot_deg: 0.000_048_18,
    l0_deg: 238.929_038_33,
    l_dot_deg: 145.207_805_15,
    w_bar0_deg: 224.068_916_29,
    w_bar_dot_deg: -0.040_629_42,
    omega0_deg: 110.303_936_84,
    omega_dot_deg: -0.011_834_82,
    sidereal_period_secs: 7_824_384_000.0,
};

/// Advances a J2000 mean anomaly (`m0_deg`) forward by `j2000_days` using the body's sidereal period.
/// Useful for dwarf planets (Ceres, Haumea, Makemake, Eris, Gonggong, Sedna) with J2000 osculating elements.
pub fn propagate_j2000_mean_anomaly_rad(m0_deg: f64, sidereal_period_secs: f64, j2000_days: f64) -> f64 {
    let dt_secs = j2000_days * SECONDS_PER_DAY;
    let m_rad = m0_deg.to_radians() + (TAU / sidereal_period_secs) * dt_secs;
    m_rad.rem_euclid(TAU)
}

/// Evaluates Luna's osculating geocentric Keplerian orbit at `j2000_days`, including the real
/// 18.6-year retrograde nodal precession (`Ω̇`) and 8.85-year prograde apsidal precession (`ω̇`).
/// Produces accurate real-world lunar phase (within ~1°) and ecliptic latitude.
pub fn luna_orbit_at_epoch(earth_entity: Option<Entity>, j2000_days: f64) -> KeplerOrbit {
    // Meeus / JPL low-precision lunar elements (degrees at J2000.0 + daily rates)
    let l_deg = 218.316_447_7 + 13.176_396_48 * j2000_days;
    let m_deg = 134.963_396_4 + 13.064_992_95 * j2000_days;
    let omega_deg = 125.044_52 - 0.052_953_77 * j2000_days;
    let arg_peri_deg = l_deg - omega_deg - m_deg;

    KeplerOrbit::eccentric(
        earth_entity,
        384_400_000.0,
        0.0549,
        5.145_f64.to_radians(),
        omega_deg.to_radians().rem_euclid(TAU),
        arg_peri_deg.to_radians().rem_euclid(TAU),
        2_360_591.5, // 27.321661 days sidereal month
        m_deg.to_radians().rem_euclid(TAU),
    )
}

/// Computes Greenwich Mean Sidereal Time (GMST) in radians `[0, 2π)` at `j2000_days` (IAU 1982/2006 formula).
pub fn greenwich_mean_sidereal_time_rad(j2000_days: f64) -> f64 {
    let t = j2000_days / DAYS_PER_CENTURY;
    let gmst_deg = 280.460_618_37
        + 360.985_647_366_29 * j2000_days
        + 0.000_387_933 * t * t
        - (t * t * t) / 38_710_000.0;
    gmst_deg.to_radians().rem_euclid(TAU)
}

/// Computes Earth's mean obliquity of the ecliptic (`ε`, radians) at `j2000_days`.
pub fn earth_obliquity_rad(j2000_days: f64) -> f64 {
    let t = j2000_days / DAYS_PER_CENTURY;
    let eps_deg = 23.439_291_1 - 0.013_004_2 * t;
    eps_deg.to_radians()
}

/// Computes Terra's `(base_obliquity_rotation, spin_angle_rad)` at `j2000_days` for `AxialRotationState`:
/// - `base_rotation` tilts Terra's North Pole (`+Y`) by `23.439°` toward `-Z_bevy` (`+Y_ecl`),
///   producing authentic Northern/Southern seasons (e.g., Northern summer in June, Arctic polar night in December).
/// - `spin_angle_rad = GMST + π` aligns Terra's equirectangular Prime Meridian (`u = 0.5`, local `-X`)
///   with Greenwich Mean Sidereal Time so live day/night zones match real-world UTC time zones.
pub fn terra_axial_state_at_epoch(j2000_days: f64) -> (DQuat, f64) {
    let eps = earth_obliquity_rad(j2000_days);
    let base_rotation = DQuat::from_rotation_x(-eps).normalize();
    let spin_angle_rad = (greenwich_mean_sidereal_time_rad(j2000_days) + PI).rem_euclid(TAU);
    (base_rotation, spin_angle_rad)
}

/// Computes Luna's tidally locked `(base_rotation, spin_angle_rad)` at `j2000_days` so its near side
/// (`u = 0.5`, local `-X`) points directly toward Terra at `t = 0` and stays locked as Luna orbits prograde.
pub fn luna_tidal_lock_state_at_epoch(luna_rel_pos_from_earth: DVec3) -> (DQuat, f64) {
    // Geocentric ecliptic longitude of Luna in Bevy coords: pos = (r cos L, y, -r sin L)
    let ecl_lon = (-luna_rel_pos_from_earth.z).atan2(luna_rel_pos_from_earth.x).rem_euclid(TAU);
    // Moon's polar axis has 1.54° obliquity to the ecliptic; keep near side (-X local) facing Terra (-cos L, 0, +sin L)
    // Since R_y(+L) * (-1, 0, 0) = (-cos L, 0, +sin L), spin_angle_rad = ecl_lon!
    let base_rotation = DQuat::from_rotation_x(-1.54_f64.to_radians()).normalize();
    (base_rotation, ecl_lon)
}

/// Converts an IAU J2000 Equatorial North Pole (`ra_deg`, `dec_deg`) and prime-meridian rotation
/// `W(d) = w0_deg + w_dot_deg_per_day * d` into Space-Explorer's Bevy world `(base_rotation, spin_angle_rad)`.
///
/// The returned `base_rotation` maps local `+Y` (mesh North Pole) onto the planet's true 3D IAU North Pole
/// in J2000 Ecliptic/Bevy space (automatically orienting Saturn's rings, Uranus's 97.8° tilt, Mars's seasons, etc.)
/// while aligning the equatorial node (`+X_local`) with the IAU ascending node of the planet's equator.
pub fn iau_planet_axial_state_at_epoch(
    ra0_deg: f64,
    dec0_deg: f64,
    w0_deg: f64,
    w_dot_deg_per_day: f64,
    j2000_days: f64,
) -> (DQuat, f64) {
    let alpha = ra0_deg.to_radians();
    let delta = dec0_deg.to_radians();

    // Unit North Pole in J2000 Equatorial frame (X = Vernal Equinox, Z = Celestial North Pole)
    let p_eq = DVec3::new(
        delta.cos() * alpha.cos(),
        delta.cos() * alpha.sin(),
        delta.sin(),
    );

    // IAU ascending node Q of the planet's equator on the J2000 Earth equator: RA = alpha + 90°, Dec = 0
    let q_eq = DVec3::new(-alpha.sin(), alpha.cos(), 0.0);

    // Convert J2000 Equatorial → J2000 Ecliptic (rotate by +ε around X_eq) → Bevy (X=X_ecl, Y=Z_ecl, Z=-Y_ecl)
    let eq_to_bevy = |v: DVec3| -> DVec3 {
        let cos_e = J2000_OBLIQUITY_RAD.cos();
        let sin_e = J2000_OBLIQUITY_RAD.sin();
        let x_ecl = v.x;
        let y_ecl = v.y * cos_e + v.z * sin_e;
        let z_ecl = -v.y * sin_e + v.z * cos_e;
        DVec3::new(x_ecl, z_ecl, -y_ecl)
    };

    let y_axis = eq_to_bevy(p_eq).normalize(); // Local +Y = Planet North Pole
    let x_axis = eq_to_bevy(q_eq).normalize(); // Local +X = IAU Node Q (W = 0° direction for +X)
    let z_axis = x_axis.cross(y_axis).normalize(); // Right-handed orthonormal basis (X × Y = Z)
    let x_ortho = y_axis.cross(z_axis).normalize();

    let basis = bevy::math::DMat3::from_cols(x_ortho, y_axis, z_axis);
    let base_rotation = DQuat::from_mat3(&basis).normalize();

    // On our UV sphere, Prime Meridian (0° longitude, u = 0.5) lies at local -X, so add π to align with W(d)
    let w_deg = w0_deg + w_dot_deg_per_day * j2000_days;
    let spin_angle_rad = (w_deg.to_radians() + PI).rem_euclid(TAU);

    (base_rotation, spin_angle_rad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utc_calendar_roundtrip_and_j2000_epoch() {
        // J2000.0 exact epoch: 2000-01-01 12:00:00 UTC
        let j2000_unix = utc_to_unix_secs(2000, 1, 1, 12, 0, 0.0);
        assert!((j2000_unix - UNIX_AT_J2000).abs() < 1e-6);
        let epoch = RealTimeEpoch::from_unix_secs(j2000_unix);
        assert!(epoch.j2000_days_at_t0.abs() < 1e-9);
        assert_eq!(format_utc_timestamp(j2000_unix), "2000-01-01 12:00:00 UTC");

        // Verify 2026-11-29 02:46:12 UTC round-trip
        let nov_unix = utc_to_unix_secs(2026, 11, 29, 2, 46, 12.0);
        assert_eq!(format_utc_timestamp(nov_unix), "2026-11-29 02:46:12 UTC");
    }

    #[test]
    fn test_terra_day_night_timezones_and_seasons_real_world() {
        // Test 1: 2026-11-29 02:46:00 UTC (~03:46 CET Europe night, ~11:46 KST Korea near noon, Northern Winter)
        let unix = utc_to_unix_secs(2026, 11, 29, 2, 46, 0.0);
        let epoch = RealTimeEpoch::from_unix_secs(unix);
        let terra_orbit = TERRA_JPL.to_kepler_orbit(None, epoch.j2000_days_at_t0);
        let (terra_pos, _) = terra_orbit.evaluate_state_at_time(0.0);
        let sun_dir = (-terra_pos).normalize();

        let (base_rot, spin_rad) = terra_axial_state_at_epoch(epoch.j2000_days_at_t0);
        let terra_rot = (base_rot * DQuat::from_rotation_y(spin_rad)).normalize();

        // Helper: local surface normal on our UV sphere for (lat_deg, lon_deg East)
        let geo_normal_world = |lat_deg: f64, lon_deg: f64| -> DVec3 {
            let lat = lat_deg.to_radians();
            let lon = lon_deg.to_radians();
            // On generate_planet_sphere_mesh: u=(lon+180)/360 -> local=(-cos(lat)*cos(lon), sin(lat), +cos(lat)*sin(lon))
            let local = DVec3::new(-lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin());
            (terra_rot * local).normalize()
        };

        // Paris / Central Europe (~48.8° N, 2.3° E) must be in deep night (< -0.4)
        let paris_ndotl = geo_normal_world(48.8, 2.3).dot(sun_dir);
        assert!(
            paris_ndotl < -0.5,
            "Paris at 02:46 UTC in late November must be in deep night, got N·L = {paris_ndotl:.3}"
        );

        // Seoul, Korea (~37.5° N, 127.0° E) must be bright near solar noon (> 0.45)
        let seoul_ndotl = geo_normal_world(37.5, 127.0).dot(sun_dir);
        assert!(
            seoul_ndotl > 0.45,
            "Seoul at 02:46 UTC (11:46 KST) must be near solar noon, got N·L = {seoul_ndotl:.3}"
        );

        // Northern Winter season check: North Pole must tilt away from Sol (polar night, N·L < -0.3)
        let north_pole_ndotl = geo_normal_world(90.0, 0.0).dot(sun_dir);
        assert!(
            north_pole_ndotl < -0.30,
            "North Pole on Nov 29 must be in Arctic polar night, got N·L = {north_pole_ndotl:.3}"
        );

        // Test 2: June 21 Summer Solstice 12:00 UTC -> Greenwich noon & Arctic midnight sun
        let jun_unix = utc_to_unix_secs(2026, 6, 21, 12, 0, 0.0);
        let jun_epoch = RealTimeEpoch::from_unix_secs(jun_unix);
        let (jun_pos, _) = TERRA_JPL
            .to_kepler_orbit(None, jun_epoch.j2000_days_at_t0)
            .evaluate_state_at_time(0.0);
        let jun_sun = (-jun_pos).normalize();
        let (jun_base, jun_spin) = terra_axial_state_at_epoch(jun_epoch.j2000_days_at_t0);
        let jun_rot = (jun_base * DQuat::from_rotation_y(jun_spin)).normalize();

        let greenwich_eq_jun = (jun_rot * DVec3::new(-1.0, 0.0, 0.0)).normalize();
        assert!(
            greenwich_eq_jun.dot(jun_sun) > 0.85,
            "Greenwich meridian at 12:00 UTC on June 21 must face Sol (noon), got {}",
            greenwich_eq_jun.dot(jun_sun)
        );
        let north_pole_jun = (jun_rot * DVec3::Y).normalize();
        assert!(
            north_pole_jun.dot(jun_sun) > 0.35,
            "North Pole on June 21 must tilt toward Sol (midnight sun), got {}",
            north_pole_jun.dot(jun_sun)
        );
    }

    #[test]
    fn test_luna_real_phase_and_tidal_lock() {
        // 2026-11-29 02:46 UTC: ~5 days past Nov 24 Full Moon -> Waning Gibbous (elongation ~220°..260°)
        let unix = utc_to_unix_secs(2026, 11, 29, 2, 46, 0.0);
        let epoch = RealTimeEpoch::from_unix_secs(unix);
        let (terra_pos, _) = TERRA_JPL
            .to_kepler_orbit(None, epoch.j2000_days_at_t0)
            .evaluate_state_at_time(0.0);
        let luna_orbit = luna_orbit_at_epoch(None, epoch.j2000_days_at_t0);
        let (luna_rel, _) = luna_orbit.evaluate_state_at_time(0.0);

        let sun_lon = (-(-terra_pos).z).atan2((-terra_pos).x).rem_euclid(TAU);
        let moon_lon = (-luna_rel.z).atan2(luna_rel.x).rem_euclid(TAU);
        let elong_deg = (moon_lon - sun_lon).rem_euclid(TAU).to_degrees();
        assert!(
            (215.0..=265.0).contains(&elong_deg),
            "Luna on 2026-11-29 should be Waning Gibbous (~238° elongation), got {elong_deg:.1}°"
        );

        // Verify tidal lock points Moon's near side (-X local) directly at Terra
        let (base_rot, spin_rad) = luna_tidal_lock_state_at_epoch(luna_rel);
        let moon_rot = (base_rot * DQuat::from_rotation_y(spin_rad)).normalize();
        let near_side_world = (moon_rot * DVec3::new(-1.0, 0.0, 0.0)).normalize();
        let to_terra = (-luna_rel).normalize();
        let err_deg = near_side_world.dot(to_terra).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            err_deg < 7.0,
            "Luna near side must face Terra within orbital inclination libration (<7°), got {err_deg:.2}°"
        );
    }

    #[test]
    fn test_icrs_j2000_to_bevy_position_landmarks_and_compact_objects() {
        // 1. Vernal Equinox (RA 0°, Dec 0°) -> +X
        let vernal = icrs_j2000_to_bevy_position(0.0, 0.0, 1.0);
        assert!((vernal - DVec3::X).length() < 1e-12);

        // 2. North Ecliptic Pole (RA 270°, Dec +90° - ε) -> +Y
        let nep = icrs_j2000_to_bevy_position(270.0, 90.0 - 23.439_291_1, 1.0);
        assert!((nep - DVec3::Y).length() < 1e-10, "NEP must map to +Y, got {:?}", nep);

        // 3. Summer Solstice (RA 90°, Dec +ε) -> -Z (90° East in J2000 Ecliptic)
        let solstice = icrs_j2000_to_bevy_position(90.0, 23.439_291_1, 1.0);
        assert!((solstice - DVec3::NEG_Z).length() < 1e-10, "Summer solstice must map to -Z, got {:?}", solstice);

        // 4. RX J1856.5-3754 (Corona Australis, 401.17 ly): ecliptic lat ≈ -15.3°, lon ≈ 281.5°
        let ly = crate::gr::LIGHT_YEAR_METERS;
        let rxj = icrs_j2000_to_bevy_position(284.14754, -37.90994, 401.17 * ly);
        assert!((rxj.length() / ly - 401.17).abs() < 1e-6);
        let rxj_lat_deg = (rxj.y / rxj.length()).asin().to_degrees();
        assert!(
            (-16.0..=-14.5).contains(&rxj_lat_deg),
            "RX J1856.5-3754 ecliptic latitude must be ~-15.3°, got {:.2}°",
            rxj_lat_deg
        );

        // 5. Gaia BH1 (Ophiuchus, 1,558 ly): ecliptic lat ≈ +22.7°, lon ≈ 261.6°
        let gaia = icrs_j2000_to_bevy_position(262.17121, -0.58097, 1_558.0 * ly);
        assert!((gaia.length() / ly - 1_558.0).abs() < 1e-6);
        let gaia_lat_deg = (gaia.y / gaia.length()).asin().to_degrees();
        assert!(
            (22.0..=23.4).contains(&gaia_lat_deg),
            "Gaia BH1 ecliptic latitude must be ~+22.7°, got {:.2}°",
            gaia_lat_deg
        );
    }

    #[test]
    fn test_real_time_epoch_respawn_clock_resync() {
        let t_start = utc_to_unix_secs(2026, 12, 18, 13, 47, 0.0);
        let t_respawn = utc_to_unix_secs(2026, 12, 18, 13, 51, 30.0); // 4m 30s later
        let mut epoch = RealTimeEpoch::from_unix_secs(t_start);
        assert_eq!(epoch.orbit_epoch_offset_secs, 0.0);

        epoch.reset_to_unix_secs(t_respawn);
        assert!((epoch.unix_secs_at_t0 - t_respawn).abs() < 1e-6);
        assert!((epoch.startup_unix_secs - t_start).abs() < 1e-6);
        assert!((epoch.orbit_epoch_offset_secs - 270.0).abs() < 1e-6);
        assert_eq!(
            format_utc_timestamp(epoch.simulated_unix_secs(0.0)),
            "2026-12-18 13:51:30 UTC"
        );
        assert!((epoch.ephemeris_time(10.0) - 280.0).abs() < 1e-6);

        // Second respawn 30 minutes after startup must NOT double-accumulate offset
        let t_respawn2 = utc_to_unix_secs(2026, 12, 18, 14, 17, 0.0);
        epoch.reset_to_unix_secs(t_respawn2);
        assert!((epoch.orbit_epoch_offset_secs - 1800.0).abs() < 1e-6);
        assert_eq!(
            format_utc_timestamp(epoch.simulated_unix_secs(0.0)),
            "2026-12-18 14:17:00 UTC"
        );
    }
}
