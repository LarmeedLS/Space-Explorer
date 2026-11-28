# Changelog

All notable changes to **Space-Explorer** are documented in this file.
Each version section (`## [vX.Y.Z]`) is automatically published as the GitHub Release notes when pushing a new version.

## [v0.6.31] - 2026-11-28

### Features
- **GPU HDR Cosmic Microwave Background (`cmb.wgsl`)**: Replaced the flat CMB dome with a per-pixel GPU blackbody shader featuring solar-calibrated HDR Bloom, electric sapphire-blue hot chromaticity (`> 6,500 K`), exact Einstein relativistic aberration physics, infinite-depth occlusion behind planets and the ship, and Canopy Visor (`K`) scaling.
- **HUD Display Modes (`I` / `Shift+I`)**: Added `Full`, `Minimal` (compact floating telemetry pills), and `Hidden` UI modes, plus fixed-width digital-clock columns for Ship/Universe clocks and ETAs so digits never shift horizontally.
- **Bow Floodlights & Orbital High Beam (`B`)**: Added toggleable `Off → Landing Flood → Adaptive Orbital High Beam` illumination with visible emissive hull LEDs and HUD status indicators.
- **Interstellar Units & High-Precision Near-c Telemetry**:
  - Added light-years (`ly` / `kly`) and Julian years (`y`) across HUD panels, clocks, ETAs, and the Orbital Radar (including `OORT CLOUD` and `INTERSTELLAR SPACE` zoom tiers).
  - Added cancellation-free analytical `Δ to c`, up to 9-decimal near-$c$ `SPEED`, and high-precision `β` readouts that never falsely round up to `c` or `100.00% c`.
- **Application Icon & Linux Desktop Integration**: Added an embedded Windows `.exe` icon (`build.rs` + `icon.ico`), X11 runtime PNG window icon, and `./run.sh desktop` (plus bundled `install_desktop.sh` in Linux releases) for Wayland taskbar/titlebar icons and app menu entries.
- **Unified Time-Scale Presets**: Consolidated slow-motion and fast-forward presets into a single canonical `0.005×`–`5.0×` table (`F6`/`F7` or `[`/`]`, reset with `F8`/`\`).

### Bug Fixes
- **Window Close Crash & Alt+Tab Free-Look**: Fixed a panic when closing the window via the titlebar `X` button or `Alt+F4`, and prevented `Alt+Tab` from resetting `F3` permanent free-look camera orientation.
- **Extreme Relativistic & Interstellar Precision (`> 1 kly`, `γ > 10⁷`)**:
  - Replaced `f32` Doppler math with exact cancellation-free `f64` rapidity formulas, eliminating erratic target temperature spikes behind the ship and white/blue starfield strobing when accelerating near $c$.
  - Eliminated aberrated target and reticle left/right jitter while accelerating at extreme speeds by preserving exact `f64` rapidity and vector half-angle aberration.
  - Fixed false `LINE OF SIGHT BLOCKED` planet warnings and disappearing target reticles at kilolight-year distances (`> 1.95 kly`) caused by `f64` cancellation and `f32::MAX` overflow.
  - Fixed the Amber `[TRUE]` rest-frame target reticle hiding when aberration pulled the `[APPARENT]` mirage into the opposite hemisphere, and hid `[Δ0px]` when the apparent reticle is off-screen.
  - Added smooth inverse-square interstellar falloff to Sol's directional light beyond the Kuiper Belt so Sol no longer lights up the spacecraft light-years away.
- **Pause, Packaging & Build Stability**: Fixed slight altitude shift on pause, prevented floodlight toggling while paused, fixed unnecessary Linux `build.rs` recompiles, and fixed Linux `mold` linker flags leaking into Windows MinGW packaging (`./run.sh package windows`).

## [v0.6.30] - 2026-11-21

### Features
- **True 1:1 Astronomical Scale**: Replaced compressed scaling with true 1:1 Euclidean floating-origin coordinates across the Solar System (accurate 168 m spacecraft scale against real planetary radii and AU distances), paired with a `1.0e16 m` Reversed-Z far plane and infinite-depth starfield occlusion.
- **Higher-Detail Planetary Geometry**: Increased planetary equirectangular UV sphere resolution from 256 to 512 subdivisions and added exact polygon sagitta elevation compensation near planetary surfaces.

### Bug Fixes
- **Relative Relativistic Aberration**: Fixed relativistic aberration and Penrose apparent angular size to compute strictly from relative velocity (`v_shuttle - v_body`) rather than heliocentric velocity, preventing planets from visually shifting when orbiting or landed.
- **Pause/Unpause Frame Synchronization**: Fixed a 1-frame orbital and visual jump when toggling pause by synchronizing simulation time (`shuttle_time_system`) ahead of orbital, rotation, and flight updates.
- **Planetary Rotation Precision & Ground Clipping**: Fixed `f32` quaternion norm drift in planetary axial rotation by accumulating spin angles in `f64` with strict normalization, stopping planet meshes from gradually inflating and swallowing landed ships over time.
- **Surface Touchdown & Liftoff**:
  - Automatically align the ship flat on its landing skids upon touchdown (`-13.95 m` clearance) and lock ground pitch/roll while keeping 360° yaw steering active.
  - Fixed surface liftoff so pressing `Space` or `W` lifts off cleanly at any framerate without requiring `Shift` boost.
- **Camera & Flight Controls**:
  - Decoupled camera orbit, pan, and zoom speed from simulation slow-motion and pause.
  - Raised and normal-aligned the landed chase camera elevation clamp so free-look no longer clips below the terrain.
  - Replaced rotational SAS braking with monotonic exponential decay (eliminating rotation rebound/bounce-back when releasing arrow/roll keys) and rate-limited mouse steering by simulation `dt` during slow motion.

### Miscellaneous
- Updated `run.sh` to respect an explicitly unset/empty `RUSTC_WRAPPER`.
- Cleaned up outdated items in `README.md`.

## [v0.6.29] - 2026-11-14

- Initial public release of **Space-Explorer**.
