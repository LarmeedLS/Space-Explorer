/// Compact human-readable duration for predictive autopilot flight plans (seconds → years)
pub fn format_autopilot_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "—".to_string();
    }
    if seconds < 60.0 {
        format!("{:.1}s", seconds)
    } else if seconds < 3600.0 {
        let mins = (seconds / 60.0).floor();
        let secs = seconds - mins * 60.0;
        format!("{}m {:02.0}s", mins as u64, secs)
    } else if seconds < 86_400.0 {
        let hrs = (seconds / 3600.0).floor();
        let mins = ((seconds - hrs * 3600.0) / 60.0).floor();
        format!("{}h {:02}m", hrs as u64, mins as u64)
    } else if seconds < 31_557_600.0 {
        let days = seconds / 86_400.0;
        format!("{:.1}d", days)
    } else {
        let years = seconds / 31_557_600.0;
        format!("{:.2} yr", years)
    }
}

/// Compact proper-acceleration formatting for the predictive autopilot readout
pub fn format_autopilot_accel(accel_m_s2: f64) -> String {
    if accel_m_s2 >= 1.0e12 {
        format!("{:.2} Tm/s²", accel_m_s2 / 1.0e12)
    } else if accel_m_s2 >= 1.0e9 {
        format!("{:.2} Gm/s²", accel_m_s2 / 1.0e9)
    } else if accel_m_s2 >= 1.0e6 {
        format!("{:.1} Mm/s²", accel_m_s2 / 1.0e6)
    } else if accel_m_s2 >= 1.0e3 {
        format!("{:.1} km/s²", accel_m_s2 / 1.0e3)
    } else {
        format!("{:.0} m/s²", accel_m_s2)
    }
}

/// Formats Schwarzschild radius ratio `r / r_s` with adaptive precision so pilots skimming close
/// to an Event Horizon (`1.00 .. 1.10 r_s`) can read fine altitude changes directly in `r_s` units.
pub fn format_rs_ratio(r_over_rs: f64) -> String {
    if !r_over_rs.is_finite() {
        return "∞".to_string();
    }
    if r_over_rs >= 10.0 {
        format!("{:.1}", r_over_rs)
    } else if r_over_rs >= 1.1 {
        format!("{:.2}", r_over_rs)
    } else if r_over_rs >= 1.01 {
        format!("{:.3}", r_over_rs)
    } else if r_over_rs >= 0.99 {
        format!("{:.4}", r_over_rs)
    } else {
        format!("{:.3}", r_over_rs)
    }
}

/// Consistent SI-prefixed acceleration + g-force formatter (`[Number] [Prefix][unit]`)
/// used across Full HUD `ACCEL`, `GRAVITY`, `TIDAL`, and F9 MFD telemetry.
pub fn format_accel_with_g(a: f64) -> String {
    let g = a / 9.80665;
    let a_str = if a >= 1.0e12 {
        format!("{:.2} Tm/s²", a / 1.0e12)
    } else if a >= 1.0e9 {
        format!("{:.2} Gm/s²", a / 1.0e9)
    } else if a >= 1.0e6 {
        format!("{:.1} Mm/s²", a / 1.0e6)
    } else if a >= 1.0e3 {
        format!("{:.1} km/s²", a / 1.0e3)
    } else {
        format!("{:.2} m/s²", a)
    };
    let g_str = if g >= 1.0e12 {
        format!("{:.2} Tg", g / 1.0e12)
    } else if g >= 1.0e9 {
        format!("{:.2} Gg", g / 1.0e9)
    } else if g >= 1.0e6 {
        format!("{:.2} Mg", g / 1.0e6)
    } else if g >= 1.0e3 {
        format!("{:.1} kg", g / 1.0e3)
    } else {
        format!("{:.2} g", g)
    };
    format!("{} ({})", a_str, g_str)
}


/// Robust floating point formatter with 2 decimals that correctly rounds without wrapping overflow
pub(crate) fn format_number_with_commas_2(n: f64) -> String {
    let formatted = format!("{:.2}", n);
    let mut parts = formatted.split('.');
    let int_str = parts.next().unwrap_or("0");
    let fract_str = parts.next().unwrap_or("00");

    let mut result = String::new();
    let len = int_str.len();
    for (i, c) in int_str.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    format!("{}.{}", result, fract_str)
}

/// Robust floating point formatter with 3 decimals
pub(crate) fn format_number_with_commas_3(n: f64) -> String {
    let formatted = format!("{:.3}", n);
    let mut parts = formatted.split('.');
    let int_str = parts.next().unwrap_or("0");
    let fract_str = parts.next().unwrap_or("000");

    let mut result = String::new();
    let len = int_str.len();
    for (i, c) in int_str.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    format!("{}.{}", result, fract_str)
}

/// Exact relativistic forward-hemisphere aberration cone aperture in degrees from rapidity magnitude `zeta`:
///   theta_half = 2 * atan(exp(-zeta))  =>  total_cone = 4 * atan(exp(-zeta))
/// Immune to `beta` clamping/saturation near 1.0 (previously stuck at 0.2° when beta was clamped to 0.999999).
pub fn exact_aberration_cone_deg(zeta: f64) -> f64 {
    let z = zeta.max(0.0);
    if z < 1e-12 {
        return 180.0;
    }
    4.0 * (-z).exp().atan().to_degrees()
}

/// Formats the aberration cone aperture in degrees with adaptive precision down to ultra-relativistic micro-degrees.
pub fn format_aberration_cone_deg(deg: f64) -> String {
    if deg >= 1.0 {
        format!("{:>5.1}°", deg)
    } else if deg >= 0.01 {
        format!("{:>5.2}°", deg)
    } else if deg >= 0.0001 {
        format!("{:>6.4}°", deg)
    } else if deg > 0.0 {
        format!("{:.2e}°", deg)
    } else {
        " 0.00°".to_string()
    }
}

/// Fixed-width 9-character `% c` readout for the Simplified/Minimal HUD that never falsely prints `100.00% c`.
pub fn format_minimal_beta_pct(beta: f64, gamma: f64) -> String {
    let one_minus_beta = if beta > 0.0 && gamma > 1.0 {
        1.0 / (gamma * gamma * (1.0 + beta))
    } else {
        1.0
    };
    if one_minus_beta < 1e-4 {
        ">99.99% c".to_string()
    } else {
        format!("{:>6.2}% c", beta * 100.0)
    }
}

pub fn format_time_scale(scale: f64) -> String {
    if !scale.is_finite() || scale <= 0.0 {
        return "0.0×".to_string();
    }
    if scale >= 1.0 {
        if (scale - scale.round()).abs() < 1e-4 {
            return format!("{:.1}×", scale);
        }
        return format!("{:.2}×", scale);
    }
    if scale >= 0.01 {
        return format!("{:.2}×", scale);
    }
    // Automatically compute the exact number of decimals needed so the leading non-zero digit
    // (and any second significant digit like 0.00025) is always visible for any slow-mo preset.
    let leading_decimals = (-scale.log10()).ceil().max(2.0) as usize;
    if leading_decimals <= 9 {
        let scaled = scale * 10_f64.powi(leading_decimals as i32);
        let decimals = if (scaled - scaled.round()).abs() > 1e-4 {
            leading_decimals + 1
        } else {
            leading_decimals
        };
        format!("{:.*}×", decimals, scale)
    } else {
        format!("{:.1e}×", scale)
    }
}

/// Analytically computes `c - v = c * (1 - beta) = c / (gamma^2 * (1 + beta))`,
/// preserving full 15-digit `f64` precision even when `v` rounds to `c` in raw floating-point subtraction.
pub fn exact_delta_to_c(c: f64, gamma: f64, beta: f64) -> f64 {
    if beta <= 0.0 || gamma <= 1.0 {
        return c.max(0.0);
    }
    let denom = gamma * gamma * (1.0 + beta);
    if denom.is_finite() && denom > 0.0 {
        (c / denom).max(0.0)
    } else {
        0.0
    }
}

/// Formats `Δ to c` dynamically: keeps current precision down to 0.0010 m/s, then expands
/// to 6 decimals (`1e-5..1e-3`) and scientific notation (`< 1e-5 m/s`) so it never clips to `-0.0000 m/s`.
pub fn format_delta_to_c(delta_c: f64) -> String {
    if delta_c >= 10_000.0 {
        format!("-{} m/s", format_number_with_commas_2(delta_c))
    } else if delta_c >= 10.0 {
        format!("-{:.1} m/s", delta_c)
    } else if delta_c >= 0.1 {
        format!("-{:.3} m/s", delta_c)
    } else if delta_c >= 0.001 {
        format!("-{:.4} m/s", delta_c)
    } else if delta_c >= 1e-5 {
        format!("-{:.6} m/s", delta_c)
    } else if delta_c > 0.0 {
        format!("-{:.3e} m/s", delta_c)
    } else {
        "-0.0000 m/s".to_string()
    }
}

/// Formats integer part with thousands commas.
pub(crate) fn format_u64_with_commas(n: u64) -> String {
    let int_str = n.to_string();
    let mut result = String::new();
    let len = int_str.len();
    for (i, c) in int_str.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    result
}

/// Formats `SPEED` (m/s and km/s): preserves standard 2/3-decimal formatting until `delta_c < 0.001 m/s`,
/// then switches to exact subtraction from `c` (up to 9 decimals) so speed never falsely rounds up to `c`.
pub fn format_speed_near_c(c: f64, speed: f64, delta_c: f64) -> (String, String) {
    if delta_c >= 10.0 {
        (format_number_with_commas_2(speed), format!("{:.5}", speed / 1000.0))
    } else if delta_c >= 0.001 {
        (format_number_with_commas_3(speed), format!("{:.5}", speed / 1000.0))
    } else {
        // High-precision near-c decomposition: avoid f64 rounding `c - delta_c` up to `c`
        let (decimals, suffix) = if delta_c >= 1e-6 {
            (7usize, "")
        } else if delta_c >= 1e-9 {
            (9usize, "")
        } else {
            (9usize, "+")
        };

        let c_floor = c.floor();
        let c_frac = c - c_floor;
        let (int_part, frac_part) = if c_frac >= delta_c {
            (c_floor.max(0.0) as u64, (c_frac - delta_c).clamp(0.0, 1.0))
        } else {
            ((c_floor - 1.0).max(0.0) as u64, (1.0 + c_frac - delta_c).clamp(0.0, 1.0))
        };

        let scale = 10_u64.pow(decimals as u32);
        let max_frac = if delta_c > 0.0 { scale - 1 } else { scale };
        let frac_int = ((frac_part * scale as f64).floor() as u64).min(max_frac);
        let speed_ms = format!(
            "{}.{:0width$}{}",
            format_u64_with_commas(int_part),
            frac_int,
            suffix,
            width = decimals
        );

        // Exact km/s string derived by shifting the decimal point 3 places left on `int_part.frac_int`
        let km_int = int_part / 1000;
        let km_rem = int_part % 1000;
        let speed_kms = format!(
            "{}.{:03}{:0width$}{}",
            km_int,
            km_rem,
            frac_int,
            suffix,
            width = decimals
        );

        (speed_ms, speed_kms)
    }
}

/// Formats the top-left `VELOCITY / c` beta tape header without ever claiming `100.00% c` while `beta < 1`.
pub fn format_beta_tape_readout(beta: f64, gamma: f64) -> String {
    let one_minus_beta = if beta > 0.0 && gamma > 1.0 {
        1.0 / (gamma * gamma * (1.0 + beta))
    } else {
        1.0
    };
    if one_minus_beta < 5e-5 {
        if one_minus_beta >= 1e-6 {
            let pct = (100.0 - one_minus_beta * 100.0).min(99.9999);
            format!("VELOCITY / c: β = {:.7} ({:.4}% c)", (1.0 - one_minus_beta).min(0.9999999), pct)
        } else if one_minus_beta >= 1e-8 {
            let pct = (100.0 - one_minus_beta * 100.0).min(99.999999);
            format!("VELOCITY / c: β = {:.8} ({:.6}% c)", (1.0 - one_minus_beta).min(0.99999999), pct)
        } else {
            "VELOCITY / c: β > 0.99999999 (>99.999999% c)".to_string()
        }
    } else {
        format!("VELOCITY / c: β = {:<8.6} ({:>5.2}% c)", beta, beta * 100.0)
    }
}

/// Formats a clock timestamp with fixed-width space-padded internal columns so rapidly changing
/// days/years (`  1d` -> ` 16d` -> `179d`) never shift surrounding digits horizontally.
pub(crate) fn format_timestamp(seconds: f64) -> String {
    let clamped = seconds.max(0.0);
    let sec_per_year = crate::navigation::SECONDS_PER_JULIAN_YEAR;
    let years = (clamped / sec_per_year).floor() as u64;
    let rem_after_years = (clamped - (years as f64) * sec_per_year).max(0.0);
    let days = (rem_after_years / 86400.0).floor() as u64;
    let hours = ((rem_after_years % 86400.0) / 3600.0).floor() as u64;
    let mins = ((rem_after_years % 3600.0) / 60.0).floor() as u64;
    let secs = (rem_after_years % 60.0).floor() as u64;
    let centis = ((rem_after_years % 1.0) * 100.0).floor() as u64;

    if years > 0 {
        format!("{:>4}y {:>3}d {:02}:{:02}:{:02}.{:02}", years, days, hours, mins, secs, centis)
    } else if days > 0 {
        format!("{:>3}d {:02}:{:02}:{:02}.{:02}", days, hours, mins, secs, centis)
    } else if hours > 0 {
        format!("{:>2}:{:02}:{:02}.{:02}", hours, mins, secs, centis)
    } else {
        format!("{:02}:{:02}.{:02}", mins, secs, centis)
    }
}

/// Digital-clock column-aligned timestamp (fixed 22-char minimum width: `   1y   9d 05:25:10.42`)
/// so stacked `SHIP CLOCK (τ)` and `UNIVERSE CLOCK (t)` lines align digit-for-digit and never shift
/// when new units (hours, days, years) appear.
pub(crate) fn format_timestamp_aligned(seconds: f64) -> String {
    format!("{:>22}", format_timestamp(seconds))
}

