# Full Cockpit HUD Reference Guide

This guide explains every panel, line, abbreviation, symbol, and unit displayed when the **Full HUD** is active (press `I` / `Shift+I` to cycle between **Minimal**, **Hidden**, and **Full** HUD, or `Ctrl+I` to quickly toggle HUD visibility).

---

## Quick SI Prefix & Unit Legend

Throughout the HUD, distances, speeds, accelerations, and times automatically scale using standard astronomical & SI prefixes:

| Category | Units & Meanings |
| :--- | :--- |
| **Distance** | `m` (meters), `km` (kilometers), `M km` (million km), `ls` (light-seconds, `~299,792 km`), `lm` (light-minutes), `lh` (light-hours), `AU` (Astronomical Units, `149.6M km`), `ld` (light-days), `ly` (light-years), `kly` (thousand light-years) |
| **Acceleration** | `m/s²`, `km/s²` (`10³`), `Mm/s²` (`10⁶`), `Gm/s²` (`10⁹`), `Tm/s²` (`10¹²`) |
| **G-Force** | `g` (`9.80665 m/s²`), `kg` (`10³ g` — *kilo-g*, **not** kilograms!), `Mg` (`10⁶ g`), `Gg` (`10⁹ g`), `Tg` (`10¹² g`) |
| **Angular Rate** | `°/s` (degrees per second), `°/m` (degrees per minute), `rot/s` (full `360°` rotations per second) |
| **Temperature** | `K` (Kelvin — absolute thermodynamic / blackbody color temperature) |

---

## 1. Top-Left Panel — `RELATIVISTIC AVIONICS & KINEMATICS`

### `VELOCITY / c: β = 0.000000 (0.00% c)` & Progress Bar (`0c` – `1.0c`)
- **`β` (beta):** Your speed as a fraction of the active speed of light (`v / c`).
- Near the speed of light (`β > 0.999999`), displays exact `9`s or `1 - ε` precision rather than falsely rounding to `100.00% c`.
- **Bar color:** Transitions cyan (`< 0.50c`) → amber (`0.50c–0.85c`) → pulsing red (`>= 0.95c`).

### Telemetry Block
| Field | Meaning |
| :--- | :--- |
| **`REGION:`** | Current region of space based on your 3D coordinates (e.g., `INNER SOLAR SYSTEM (TERRESTRIAL)`, `OUTER SOLAR SYSTEM (GAS GIANTS)`, `KUIPER BELT / SCATTERED DISK`, `INTERSTELLAR SPACE`, `GALACTIC CENTER (SAGITTARIUS A*)`). |
| **`SPEED:`** | Your current coordinate speed in the Solar rest frame (`m/s`, plus `km/s` when `c >= 1,000 km/s`). |
| **`TGT REL:`** | Exact 3D Special-Relativistic speed **relative to your locked target** (shown whenever a target is selected). |
| **`ALT (SURF):`** / **`ALT (TGT):`** / **`ALT (<BODY>):`** | Height above the physical surface (or Event Horizon radius $r_s$ for Black Holes). When your closest body differs from your locked target, both altitudes are shown. Displays `0 m [TOUCHDOWN]` when landed, or `INSIDE HORIZON` inside a Black Hole. |
| **`Δ to c:`** | Exact analytical gap between your speed and the speed of light: $c - v = \frac{c}{\gamma^2(1 + \beta)}$ (negative sign shows how far below $c$ you are). Stays exact even at $\gamma > 10^9$. |
| **`ANGULAR:`** | Ship's live rotational spin rate in `°/s` and `rot/s`. Shows `[FROZEN]` when paused (`F1`). |
| **`COORDS:`** | 3D heliocentric J2000 Ecliptic position (`X`, `Y`, `Z`) relative to Sol (`0, 0, 0`). Auto-scales from `m` up to `kly`. |
| **`THRUST:`** | Active propulsion state: `STATIONARY AT REST`, `RELATIVISTIC COASTING`, `MAIN BURN [Z / L-Click]`, `RETRO BURN [S / R-Click]`, `RCS MANEUVERING`, `RELATIVISTIC IMPULSE DRIVE` (boost), `TARGET RETRO BRAKE [X]`, `SOLAR RETRO BRAKE [Shift+X]`, `AUTOPILOT: LOCKED ...` (`Ctrl+Z`/`Ctrl+S`), `TOUCHDOWN - LANDED ON SURFACE`, or `SIMULATION PAUSED`. |
| **`ACCEL:`** | Live **proper acceleration** felt inside the ship in SI units and `g`-force (including active `[X]` anti-gravity hover thrust). `[INERTIAL]` means free-fall (`0 g` inside the cabin); `[FROZEN]` means paused; `[BOOST ...]` shows your currently configured `Shift` boost acceleration (adjustable via `1`/`2` or `&`/`é`). |
| **`GRAVITY:`** | Local gravitational acceleration at your position. Shows `[SURFACE]` when landed and `[FREE-FALL]` when `< 0.01 m/s²`. Near Black Holes and Neutron Stars, displays true General Relativistic **proper hover gravity** ($\gamma_{\text{grav}} \cdot GM/r^2$) — the exact proper thrust needed to hold constant altitude. |

### `GR FIELD:` Line (Appears within `250 r_s` of a Compact Object)
Only shown near **RX J1856.5-3754** (Neutron Star), **Gaia BH1**, or **Sagittarius A\*** (Black Holes):

| Token | Meaning |
| :--- | :--- |
| **`r=<N> r_s`** | Your distance from the object's center measured in multiples of its **Schwarzschild radius** ($r_s = 2GM/c^2$), with adaptive precision as you approach the horizon (`1` decimal `>= 10 r_s`, `2` decimals `1.1–10 r_s`, `3` decimals `1.01–1.1 r_s`, and `4` decimals within `0.99–1.01 r_s`, e.g. `r=1.0016 r_s`). `r = 1.0 r_s` is the Event Horizon; `r = 1.5 r_s` is the Schwarzschild Photon Sphere; `r = 3.0 r_s` is the Schwarzschild ISCO. |
| **`v_esc=<P>%c`** | Local escape velocity / Gullstrand–Painlevé radial spacetime river inflow speed: $v_{\text{esc}} = c\sqrt{r_s / r}$. Reaches `100% c` at the Event Horizon (`r = 1.0 r_s`) and exceeds `100% c` inside it (`v_river=<P>%c`). Note: even outside the horizon, because your rocket cannot exceed $c$, escaping requires aiming within the **radial escape cone** $\theta < \arccos(v_{\text{esc}}/c)$ of straight radially outward! |
| **`LT:<P>%c`** | **Lense–Thirring frame-dragging speed** (percentage of $c$) caused by a spinning Kerr Black Hole twisting spacetime around its spin axis. Shown when `>= 0.2% c`. Inside the **Kerr Ergosphere** ($\sqrt{v_{\text{esc}}^2 + v_{\text{LT}}^2} \ge c$), nothing can stay static relative to distant stars — `[X]` dampers smoothly transition into the minimum-thrust **ZAMO** (Zero Angular Momentum Observer) frame, halting radial infall while co-rotating with frame-dragging so `ACCEL` matches `GRAVITY`. |
| **`GYRO:<rate>`** | **Schiff gyroscopic precession rate** (`°/s` or `°/m`) combining geodetic (de Sitter) precession and Lense–Thirring frame-dragging torque twisting the ship's inertial orientation. Shown when `>= 0.0005°/s`. |
| **`TIDAL:<accel>`** | **Gravity-gradient tidal acceleration** across the ship's length ($\Delta g \propto 2GM\,L / r^3$, in `m/s²` and `g`). Shown when `>= 0.05 m/s²`. |
| **`EVENT HORIZON CROSSED`** | Appears when `r < 1.0 r_s` inside a Black Hole. Spacetime flows inward faster than $c$ (`v_river > 100% c`), so escape is physically impossible — press `Shift+R` to reset to Terra orbit. |
| **`SINGULARITY TIDAL LIMIT`** | Appears at the inner numerical core floor (`r <= 0.05 r_s`). Press `Shift+R` to reset. |

### `LORENTZ γ PROGRESSION:` Bar & Badge
- **Bar:** Logarithmic meter of your Special Relativistic Lorentz factor $\gamma = \cosh(\zeta)$ from `1×` to `16×+`.
- **Badge:** Live numerical $\gamma$ and dilation severity state:
  - `[REST]` (`γ < 1.10`) — green
  - `[MODERATE DILATION]` (`1.10 <= γ < 2.0`) — cyan
  - `[HIGH DILATION >2×]` (`2.0 <= γ < 5.0`) — amber
  - `[CRITICAL DILATION >5×]` (`5.0 <= γ < 10.0`) — orange
  - `[TEMPORAL ANOMALY >10×]` (`γ >= 10.0`) — pulsing red

### Status Lines (Bottom of Top-Left Panel)
1. **Flight Assist / Autopilot / Alert Line:**
   - `ROTATIONAL SAS: [ACTIVE]` / `[OFF - RAW TUMBLE]` (`W` to toggle), plus `• [FREE-LOOK ACTIVE]` when looking around (`Alt` / `F3` / Numpad).
   - Active autopilot mode & phase (`[AIM/F]`, `[FORCE AIM/Ctrl+F]`, `[RETRO AIM/Alt+F]`, `[ORBIT/J]` with remaining `Δv`, `[WARP/H]`, `[LORENTZ/L]`).
   - Pause banner (`SIMULATION: [PAUSED ...]`), wormhole traversal notice, line-of-sight occlusion warning, orbit-insert warning, or red Event Horizon / Singularity warnings.
2. **`CANOPY VISOR:`** Current visor transmittance mode (`CLEAR 100%`, `POLARIZED 25%`, or `SOLAR FILTER 1% H-ALPHA`, cycled via `K`).
3. **`BOW FLOODLIGHTS:`** Current hull searchlight / landing-light state (`OFF`, `FLOOD`, or `HIGH BEAM`, cycled via `B`).

---

## 2. Left Docked Panel — `UNIVERSAL ORBITAL RADAR` (`N` to toggle)

- **Top-down 2D map** of the ecliptic `(X, Z)` plane with zoom from inner planets up to `40 kly` (`Shift+N` cycles radar zoom/mode; **Right-Click** on the radar toggles centering between the active body/ship and Sol).
- **True-Scale Disks, Silhouettes & Live Ship Orbit:** Zooming in resolves planets, moons, rotating non-spherical silhouettes (**Haumea**, **Methone**, **Phobos**, **Deimos**), and Black Hole Event Horizons (with photon-sphere ring, translucent accretion annulus, and central white-magenta `r = 0` singularity pinpoint) at true scale, alongside your ship's live osculating orbit (hidden inside Event Horizons).
- **`SCALE:`** Current map radius (e.g., `2.20 AU`, `2285.08 AU`, `30.0 kly`) and auto/manual zoom tier tag.
- **`CENTER:`** Object currently centered on the radar (e.g., `SOL`, `TERRA`, `SAGITTARIUS A*`).
- **`CTR:` / `SOL:` & `SHIP:`** Your distance from the radar center and `(X, Z)` offset on the ecliptic plane.

---

## 3. Top-Center Panel — `TARGETING & NAVIGATION COMPUTER`

### Target Lock Header (`<` `LOCK: Name [Class]` `>`)
- Displays the locked body's name and physical classification (clickable `<` / `>` buttons or `T` / `Y` / `G` to change targets).

### Navigation Telemetry Lines
| Field | Meaning |
| :--- | :--- |
| **`RANGE:`** | Center-to-center distance to the locked target. |
| **`(BRG: ±N°)`** | **Bearing angle** between your ship's nose and the target (`+0°` = dead ahead, `±90°` = abeam, `±180°` = directly behind your tail). Useful when aligning strictly outward (`±180°`) to escape a Black Hole's gravity well! |
| **`ALT:`** | Altitude above the target's physical surface (or Event Horizon). Shows `0 m [TOUCHDOWN]` when landed or `[INSIDE HORIZON]` inside a Black Hole. |
| **`PROXIMITY:`** | Appears on a separate line when another body is closer to you than your locked target, showing that nearest body's name and surface altitude. |
| **`REL SPD:`** | Your exact 3D relativistic speed relative to the locked target. |
| **`TGT:`** | The locked target's own orbital speed in the Solar rest frame (`0.0 m/s` for Sol and Sagittarius A\*). |
| **`RADIAL:`** | Component of relative velocity straight along the line between you and the target: negative (`[CLOSING]`) means approaching, positive (`[OPENING]`) means receding, `< 1 m/s` shows `[STATIONARY]`. |
| **`LAT:`** | **Lateral (tangential) speed** perpendicular to the line to the target (for a circular orbit, `RADIAL ≈ 0` and `LAT ≈ v_orbit`). |
| **`TEMP:`** | Target's rest blackbody surface temperature in Kelvin (`[REST]`). When moving relativistically with Doppler enabled (`F5`), shows `T_rest -> T_perceived [Dx BLUE/RED]` where $T_{\text{perceived}} = D \cdot T_{\text{rest}}$. Shows `N/A` for dark/non-thermal targets like Black Holes. |
| **`ETA (t): ... [UNIV]`** | Estimated arrival time at current closing speed measured on the **Universe clock** ($t$). Only shown while closing. |
| **`ETA (τ): ... [SHIP]`** | Same arrival time measured on your **Ship proper clock** ($\tau = t / \gamma$). |
| **`WARN:`** | Appears if another celestial body blocks your straight line of sight to the locked target (blocks `H`/`L` autopilot launch until cleared). |

---

## 4. Top-Right Panel — `SPACETIME METRICS & RELATIVISTIC CONE`

| Field | Meaning |
| :--- | :--- |
| **`FPS:`** | Smoothed framerate and frame time in milliseconds (`ms`). |
| **`VSYNC:`** | Vertical sync state (`ON [165Hz]` / `ON [SYNCED]` or `OFF [UNCAPPED]`, toggled via `F2`). |
| **`SIMULATED UTC:`** | Live simulated calendar date & UTC clock initialized from your OS time (or J2000 epoch) and advanced by **Universe Clock ($t$)** — can run centuries or millennia into the future during high-$\gamma$ interstellar trips! |
| **`SHIP CLOCK (τ):`** | Elapsed **proper time** experienced aboard the ship (`HH:MM:SS.cc`, scaling to days/years). |
| **`UNIVERSE CLOCK (t):`** | Elapsed **coordinate time** in the external rest frame ($dt = \gamma_{\text{total}}\,d\tau$). |
| **`TIME DILATION (γ):`** | Instantaneous ratio `dt : dτ` between Universe time and Ship time, plus a breakdown tag when relativistic gravity is active:<br>• Plain `1.000 : 1` — flat space (pure Special Relativity $\gamma_{\text{SR}}$).<br>• `[SR A× • GR B×]` — weak/moderate gravity well outside GP chart (combined $\gamma_{\text{SR}} \cdot \gamma_{\text{GR}}$).<br>• `[GP • GR B×]` — inside a compact object's **Gullstrand–Painlevé (`GP`) strong-field chart** (`r < 100 r_s`), where the main ratio is the exact local raindrop-frame $\gamma_{\text{loc}}$ (stays finite even when crossing an Event Horizon!), and `GR B×` is the static Schwarzschild gravitational dilation $\gamma_{\text{GR}} = 1/\sqrt{1 - r_s/r}$ (`GR ∞` inside the horizon). |
| **`TIME SCALE:`** | Simulation time multiplier (`1.00x`, `[SLOW-MO]` down to `0.0001×`, or `[FAST-FWD]` up to `1000×`, controlled by `F6` / `F7` / `F8`). |
| **`SPEED OF LIGHT (c):`** | Active light speed constant (`299,792,458 m/s [REAL c]`, or `[CUSTOM c]` when adjusted with `O` / `P`). |
| **`ABERRATION:`** | Relativistic light aberration toggle state (`ON` / `OFF`, `F4`). |
| **`DOPPLER:`** | Forward-gaze relativistic Doppler factor along your ship's nose (`1.00x [REST]`, `Dx [BLUE]`, `Dx [RED]`, or `OFF`, `F5`). |
| **`VIEW:`** | Active camera mode (`COCKPIT [V]` or `CHASE [V] (dist)`), `[LOOK]` / `[ORBIT]` when free-looking, and `[N× ZOOM]` whenever optical telephoto zoom (`1×–500×`) is active. |
| **`MOUSE:`** | Cursor grab state (`LOCKED [Tab] (sensitivity)` or `FREE`). |
| **`PITCH / YAW / ROLL:`** | Ship's 3D Euler orientation in degrees in the universal ecliptic frame. |

### `ABERRATION:` Cone Readout & Bar
Shows how relativistic aberration compresses the forward hemisphere (`180°` at rest) into a narrowing searchlight cone $\theta_{\text{cone}} = 4\arctan(e^{-\zeta})$:
- **`[REST FRAME - WIDE VIEW]`:** `180.0°` when `β < 0.5%`.
- **`[FWD SEARCHLIGHT - IN FOV / COMPRESSION / BEAM / N° OFF-AXIS]`:** Looking forward along your flight vector as the sky squeezes ahead of you.
- **`[DRIFT: N° PORT / STBD / DORSAL / VENTRAL]`:** Looking sideways relative to your velocity vector (shows which flank the searchlight beam sits on).
- **`[AFT BEAM - FORWARD EXPANSION VOID]`:** Looking backward away from your velocity vector, where stars stretch apart and redshift into darkness.
- **`[DISABLED (F4 to toggle)]`:** When aberration is turned off.

---

## 5. On-Screen Reticles, Crosshair & Bottom Bar

- **Center Crosshair (`+`):** Shown in Cockpit mode, during Free-Look, or while Paused. Hovering over any unlocked celestial body displays `>> NAME << [DISTANCE]` so you can lock it with `G` or Middle-Click. Within `30 r_s` of an unlocked Black Hole, hovering its accretion disk or Event Horizon shows `>> NAME << [dist • r=... r_s]`, while hovering directly over the central singularity dot (`≤ 24 px`) shows `>> NAME SINGULARITY <<` (or `INSIDE HORIZON`).
- **Close-Range Singularity Pinpoint:** Within `30 r_s` of any Black Hole, a subtle magenta ring and center dot marks the exact apparent `r = 0` singularity even when the Black Hole is not targeted (hides automatically when the HUD is hidden).
- **Cyan/Green Target Bracket (`[APPARENT]`):** Marks where your locked target **visually appears** in your camera (including relativistic aberration).
- **Amber Target Bracket (`[TRUE]`):** Appears automatically whenever aberration shifts a target by `>= 50 px` (or `>= 0.8°`), showing where the target **physically is** in the rest frame compared to its aberrated mirage.
- **Autopilot Center Banner:** Appears during active `H` (Warp) or `L` (Lorentz) flights summarizing the pre-calculated flight plan (peak $\gamma$, planned acceleration, estimated $\Delta\tau$ and $\Delta t$).
- **Bottom Shortcut Strip:** Compact keybind reminder across the bottom of the screen (full interactive reference & live diagnostics are always available via `F9`).

---

## Related Documentation
- [Physics & Relativity Guide](PHYSICS_AND_RELATIVITY.md) — Mathematical formulas for SR/GR, optics, atmospheres, and coordinate precision.
- [Celestial Objects Catalog](CELESTIAL_OBJECTS.md) — All 47 navigable bodies, S-stars, and compact objects.
- [Collision & Boundary Debug Overlay](DEBUG_COLLISIONS.md) — `[F10]` / `--debug-collisions` 3D wireframe colors and physical layers.
