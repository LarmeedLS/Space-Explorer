# Space-Explorer: Real-Time Relativistic Space Simulator

[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange.svg)](https://www.rust-lang.org/)
[![Engine](https://img.shields.io/badge/Bevy-0.15-blue.svg)](https://bevyengine.org/)
[![Graphics](https://img.shields.io/badge/Vulkan-1.3%20%7C%20DX12-red.svg)](https://www.vulkan.org/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-green.svg)](https://github.com/)
[![License](https://img.shields.io/badge/License-MIT%2FApache--2.0-lightgrey.svg)](LICENSE)

**Space-Explorer** is an interactive, physically grounded space simulator built in **Rust** with **Bevy**. It combines 6-DOF Newtonian flight, planetary surface landings, and **Einstein's Special & General Relativity** — letting you fly across a real-time 1:1 Solar System all the way to the Galactic Center (**Sagittarius A\***) while experiencing time dilation, exact 3D Lorentz boost composition & Thomas–Wigner rotation, relativistic light aberration, CIE 1931 Planckian spectral Doppler shifts, precomputed planetary atmospheres, cosmic background radiation, real 3D stellar parallax, horizon-penetrating Kerr/Schwarzschild gravity, and curved-spacetime gravitational lensing.

> [!NOTE]
> This project is developed with AI coding assistance (Antigravity-cli with models Gemini 3.8 and 4 Neon).
> It is guided, tested, and verified by the author.

---

## Key Highlights

- **Special & General Relativity Kinematics and Optics**:
  - **Proper Acceleration, Rapidity & Exact 3D Lorentz Boosts**: Velocity integrates via rapidity $\boldsymbol{\zeta}$ so $\boldsymbol{\beta} = \mathbf{v}/c = \tanh(\boldsymbol{\zeta}) < 1$, with exact 3D Lorentz boost composition, Thomas–Wigner spatial rotation, and a shared `RelativisticKinematics` component for arbitrary dynamic entities.
  - **Dual Relativistic Time Dilation**: Tracks Ship Proper Time ($\tau$) vs. Universe Coordinate Time ($t$) combining kinematic Lorentz dilation ($\gamma = \cosh(\|\boldsymbol{\zeta}\|)$) and gravitational time dilation ($\gamma_{\text{grav}} = 1/\sqrt{1 - r_s/r}$), transitioning smoothly into Gullstrand–Painlevé proper time across Black Hole Event Horizons.
  - **Unified CIE 1931 Planckian Spectral LUT & Exact $D^3$ Liouville Beaming**: Startup-baked `256×1` (`4 KB` VRAM) Planckian chromaticity & visible-band radiance LUT, localized per-pixel planetary surface temperatures (deserts, rainforests, high plateaus, polar ice, warm/cold ocean currents, Mercury/Luna thermal gradients, Jupiter bands, Io lava hotspots), exact relativistic light aberration, per-pixel Lorentz contraction & Terrell–Penrose rotation on 3D BVH meshes, and a unified 3-band cosmic continuum (**20 K–48 K Galactic & CMZ Dust**, **2.7255 K CMB**, and broadband **Milky Way Synchrotron Radio** up to $\gamma = 10^{12}$).
  - **Horizon-Penetrating Kerr/Schwarzschild GR & Unified Curved Sky (`unified_sky_curved.wgsl`)**: Gullstrand–Painlevé / Kerr–Schild "River Model" RK4 gravity with smooth Event Horizon crossing, genuine interior trapping (`r < r_s`), Lense–Thirring & geodetic (Schiff) gyroscopic precession, gravity-gradient tidal torque, and boundary-free RK4 Kerr null-geodesic ray-marching around **RX J1856.5-3754** (`401 ly`), **Gaia BH1** (`1,558 ly`), and **Sagittarius A\*** (`4.30M M☉`, `26,670 ly`, with a 3D volumetric flared ADAF accretion torus and gravitationally lensed **Star S2** & **Star S4714** bending into double images / Einstein arcs) at real **ICRS J2000** coordinates.

- **Per-Pixel Relativistic Ray-Tracing & 1:1 Floating-Origin Engine**:
  - 64-bit double-precision universal coordinates (`UniversalPosition(DVec3)`) with automatic 106-bit Knuth TwoSum residual compensation for all entities beyond `1 ly` from Sol, 1PN General Relativistic perihelion precession in `KeplerOrbit` (Star S2, Star S4714 & Mercury), non-spherical $J_2$ oblateness & Haumea triaxial $C_{22}$ gravity harmonics, and exact curved `KeplerOrbit` substep midpoint synchronization across Leapfrog substeps.
  - Unified physical solar/stellar ray-tracing (`lighting.rs`) with analytical finite-disk eclipses, continuous irregular-moon shadow terminators (**Phobos** & **Deimos**), Bruneton–Hillaire atmospheric sunset/sunrise RGB reddening, planetary ring shadows, local **Station Alpha** & asteroid shadows, multi-star hull illumination (Sol, Star S2, Star S4714, Neutron Stars, accreting BH disks), per-pixel stackless SAH BVH2 ray-traced ship self-shadows (`200,929` triangles, toggleable with raster cascades in `[F9]`), and per-pixel GPU ray-traced ship hull sky & planetshine reflections (`ship_sky_ibl.wgsl`).
  - Per-pixel analytical ray-tracing for **Sol**, **Star S2** & **Star S4714**, **Terra** (16K day/night dusk/dawn city lights, clouds, ocean glint, mountain relief), all planets, moons, rings, and GPU software-BVH ray-tracing for irregular 3D moon meshes (**Phobos** & **Deimos**).
  - Physically precomputed 2D transmittance & multi-scattering Rayleigh/Mie atmospheric LUTs (`atmosphere.rs`) for **Terra**, **Venus**, **Mars**, **Titan**, **Uranus**, and **Neptune**, with directional twilight/daytime-sky star visibility masking, far-field high-$\gamma$ atmospheric precision, and smooth surface touchdown/liftoff.

- **Real-Time J2000 Cosmos & Hardware Scaling**:
  - **Live J2000 Solar System & Galactic Landmarks (47 Targets)**: Offline analytical ephemeris initialized (and resynced on respawn) from your system UTC clock — Sol, Mercury, Venus, Terra & Luna, Mars (Phobos & Deimos), Ceres, Jupiter & Galilean moons, Saturn & Cassini-division rings/moons, Uranus, Neptune, Pluto/Charon, Haumea (ringed triaxial ellipsoid), Eris, Planet Nine, Sedna, **RX J1856.5-3754**, **Gaia BH1**, **Sagittarius A\***, **Star S2**, and **Star S4714** (`8.12% c`, `e = 0.985`).
  - **Pre-Upload VRAM Auto-Gating & Viewport-Gated Dynamic Texture Streaming (<kbd>F12</kbd> / <kbd>Shift+F12</kbd>)**: Automatically probes GPU limits to scale textures (`16K` / `8K` / `4K` / `2K`) and stream in-view planetary maps on demand so the simulation runs smoothly on both high-end rigs and lower-tier hardware (`< 16 GB` RAM, `< 4 GB` VRAM, integrated GPUs).
  - **Real 3D Hipparcos, Milky Way & Constellation Overlay (`24,000 + 4,000` Stars)**: Combines ~9,250 real Hipparcos/HYG/Gliese stars (authentic constellations with toggleable 3D lines & famous star labels via <kbd>U</kbd> / <kbd>Shift+U</kbd>), a 3D Milky Way disk/spiral-arms/bulge aligned to the true `60.2°` galactic plane, a diffuse Milky Way band with Great Rift dust lane, and a 4,000-star Nuclear Star Cluster around Sagittarius A\* — featuring real-time 3D light-year parallax and non-blocking async GPU spatial re-bucketing for seamless Einstein rings anywhere in the galaxy.

- **Flight Dynamics, Autopilots & Cockpit Avionics**:
  - True 6-DOF vacuum flight with toggleable Rotational SAS damping, **22 model-aligned 3D volumetric RCS thruster plumes** (`rcs_plume.wgsl`) with Newtonian puff inertia, **3D volumetric ray-marched main engine plumes** (`main_engine_plume.wgsl`) with relativistic spectral color shifting, BVH-shadowed hull & planetary surface firelight, and radial ground-impingement flame spreading, continuously tunable manual boost acceleration (<kbd>1</kbd> / <kbd>2</kbd> or <kbd>&amp;</kbd> / <kbd>é</kbd>), `0.0001×–1000×` time scale, emergency retro-braking, and line-of-sight adaptive bow floodlights / belly landing light (<kbd>B</kbd>).
  - **Autopilot Modes**: Target Focus (<kbd>F</kbd>), Force-Focus with free roll (<kbd>Ctrl+F</kbd>), **Retro-Focus / tail-to-target lock (<kbd>Alt+F</kbd>)**, momentum-preserving release (<kbd>Shift+F</kbd>), physical **Circular Orbit Insertion (<kbd>J</kbd>)**, predictive **Hyperdrive Warp (<kbd>H</kbd>)**, and **Lorentz Brachistochrone (<kbd>L</kbd>)**.
  - **Cockpit HUD, Diagnostics & Instruments**: Minimal HUD by default (<kbd>I</kbd> / <kbd>Shift+I</kbd> / <kbd>Ctrl+I</kbd>), $\beta$ velocity tape, logarithmic $\gamma$ meter, aberration cone indicator, interactive **Universal Orbital Radar (<kbd>N</kbd>)** with true-scale celestial disks, rotating non-spherical silhouettes, live ship orbit, Black Hole singularity pinpoints & `40 kly` zoom, close-range 3D Black Hole singularity HUD markers, **Variable Canopy Visor & Solar Filter (<kbd>K</kbd>)**, scrollable in-cockpit **MFD Settings & Help Overlay (<kbd>F9</kbd>)**, and opt-in **3D Collision & GR Boundary Wireframes (<kbd>F10</kbd> / `--debug-collisions`)**.
  - **Dual Camera System & Optical Telephoto Zoom (<kbd>V</kbd>)**: First-person Cockpit and Third-person Chase cameras with unrestricted 360° zero-roll free-look orbit, distance zoom, **`1×–500×` optical telephoto zoom** (<kbd>Shift+Scroll</kbd> / <kbd>Shift/Ctrl+Numpad5</kbd>), and terrain ground-clearance protection.

---

## System Requirements & Prerequisites

- **Operating System:** Linux (64-bit) or Windows 10/11 (64-bit).
- **GPU:** Dedicated or integrated GPU supporting **Vulkan 1.3** or **DirectX 12**.
- **CPU:** Multi-core x86_64 processor.

### Recommended Build Tools (Linux)
For fast incremental compilation, [`run.sh`](run.sh) automatically uses `mold` (or `lld`), `clang`, and `sccache` when installed:

```bash
# CachyOS / Arch Linux
sudo pacman -Syu --needed rust clang mold sccache
```

### On Windows
1. Install Rust via [rustup.rs](https://rustup.rs/) (with the default MSVC toolchain).
2. Ensure your GPU drivers are up to date.

---

## Quick Start: Build & Run

### Linux
```bash
# Launch optimized native release build (default)
./run.sh

# Fast development build
./run.sh dev

# Run unit, physics, asset & Naga WGSL shader tests
./run.sh test

# Run windowless real-GPU startup & frame-rendering self-test
./run.sh self-test

# Launch with 3D collision & GR boundary debug wireframes enabled
./run.sh --debug-collisions

# Register Linux desktop entry (titlebar/taskbar icon on Wayland & launcher shortcut)
./run.sh desktop

# Bump version, update CHANGELOG.md, and interactively commit/push
./run.sh version patch   # or minor / major / <X.Y.Z>
```

### Windows
- **GUI:** Double-click [`run.bat`](run.bat) in File Explorer.
- **Terminal:** Run `.\run.ps1` or `cargo run --release`.

### Standard Cargo Commands
```bash
cargo run            # Fast dev build
cargo run --release  # Optimized release build (O3 + ThinLTO)
cargo test           # Run all automated tests
```

> [!TIP]
> On Linux systems with plenty of RAM or `tmpfs` `/tmp`, `run.sh` automatically sets `CARGO_TARGET_DIR=/tmp/cargo-target` for faster builds and zero SSD wear.

---

## Flight Controls & Hotkeys

Supports both **QWERTY** and **AZERTY** physical keyboard layouts:

### 1. Flight Dynamics & Surface Controls
| Action | Key / Input | Notes |
| :--- | :--- | :--- |
| **Forward Thrusters / Takeoff** | `W` (QWERTY) / `Z` (AZERTY) or `Left Click` | Linear thrust; also lifts off smoothly when landed |
| **Reverse / Retro-Burn** | `S` or `Right Click` | Reverse linear thrust |
| **Lateral Strafe** | `A` / `D` (`Q` / `D` on AZERTY) | Port / starboard translation thrusters |
| **Vertical Thrusters / Liftoff** | `Space` / `C` | Dorsal / ventral thrust; `Space` lifts straight off surfaces |
| **Boost (Afterburner)** | `Left Shift` | High-acceleration impulse burn (tunable via `1`/`2` or `&`/`é`) |
| **Target / Local Retro-Brake** | `X` | Cancels spin and matches velocity with closest dominant body (or station within 130 km) |
| **Universal Solar Brake** | `Shift + X` | Brakes to 0 m/s in the Solar rest frame |
| **Pitch & Yaw Steering** | `Mouse` or `Arrow Keys` | Attitude control (yaw steering remains active while landed) |
| **Roll Steering** | `Q` / `E` (`A` / `E` on AZERTY) | Axial roll rotation |
| **Bow Floodlights / Searchlight** | `B` | Cycles `Off → Landing Flood (Close) → High Beam (Adaptive Orbital)` |

### 2. Cruise Control & Autopilot
| Action | Key / Input | Notes |
| :--- | :--- | :--- |
| **Forward / Reverse Cruise Lock** | `Ctrl + W/S` (`Ctrl + Z/S`) or `Ctrl + Click` | Locks continuous thrust (add `Shift` for boosted cruise) |
| **Target Focus / Release** | `F` / `Shift + F` | Smoothly aligns nose to target (`Shift + F` preserves orbital spin on release) |
| **Force-Focus (Free Roll)** | `Ctrl + F` | Keeps pitch/yaw locked dead-center while allowing unbraked `Q`/`E` (`A`/`E`) roll |
| **Retro-Focus (Tail Lock)** | `Alt + F` | Locks ship tail (`+Z`) onto target & nose radially outward for full main-engine hovers / escapes |
| **Circular Orbit Insertion** | `J` | Physically slews & burns into a circular orbit (prograde when facing center, directional otherwise) |
| **Hyperdrive Warp Autopilot** | `H` | Predictive high-speed warp autopilot with arrival braking |
| **Lorentz Brachistochrone** | `L` | Predictive relativistic accelerate → flip → retro-burn trajectory |
| **Toggle Flight Assist (SAS)** | `Z` (`W` on AZERTY) | Toggles smooth attitude damping vs raw Newtonian tumble |

### 3. Navigation, Targeting & Radar
| Action | Key / Input | Notes |
| :--- | :--- | :--- |
| **Cycle Target** | `T` / `Shift + T` | Cycles celestial bodies & compact objects in astronomical order |
| **Target Nearest Body** | `Y` | Locks the closest celestial body |
| **Point & Select / Clear Target** | `G` / `Middle Click` (`Shift + G` to clear) | Locks the body under the reticle or clears lock |
| **Orbital Radar** | `N` / `Shift + N` / `Right-Click` | Toggles radar / cycles zoom (scroll up to `40 kly`) / right-click centers map on target or Sol |

### 4. Camera & View Modes
| Action | Key / Input | Notes |
| :--- | :--- | :--- |
| **Toggle Camera View** | `V` | Switches between First-Person Cockpit and Third-Person Chase |
| **Free-Look Orbit** | Hold `Alt` / `F3` / `Numpad 2,4,6,8` (`5` resets) | Unrestricted 360° vertical & horizontal zero-roll orbit around the ship |
| **Chase Camera Distance** | `Scroll Wheel` | Smoothly moves chase camera closer / farther |
| **Optical Telephoto Zoom** | `Shift + Scroll` or `Shift/Ctrl + Numpad 5` | Smooth `1×–500×` optical zoom (`Numpad 5` or `Shift + Middle Click` resets) |
| **Unlock / Lock Mouse Cursor** | `Tab` | Releases cursor for radar interaction or window management |
| **Mouse Sensitivity** | `Ctrl + Scroll` or `Numpad +` / `Numpad -` | Tunes steering & orbit sensitivity ($\pm 20\%$, auto-scales with optical zoom) |

### 5. Spacetime, Optics & System
| Action | Key / Input | Notes |
| :--- | :--- | :--- |
| **HUD Display Mode / Hide UI** | `I` / `Shift + I` / `Ctrl + I` | Cycles `Minimal → Hidden → Full` / reverse / instant Hide-Show toggle |
| **3D Constellations & Star Labels** | `U` / `Shift + U` | Cycles `Off → 3D Lines + Star Labels → 3D Lines Only` (reverse with `Shift + U`) |
| **Cockpit MFD Menu & Help** | `F9` | Toggles scrollable live telemetry, space-region & keybinding reference modal |
| **Collision & GR Debug Wireframes** | `F10` | Toggles 3D collision shells, Event Horizons, Photon Spheres, ISCOs & atmospheres |
| **Canopy Visor / Solar Filter** | `K` | Cycles `CLEAR 100%` → `POLARIZED 25%` → `SOLAR FILTER 1.5%` |
| **Pause / Resume** | `F1` or `Enter` | Freezes simulation; camera free-look remains active |
| **Toggle VSync / Fullscreen** | `F2` / `F11` | Toggles VSync / Borderless Fullscreen |
| **Texture Quality / Streaming** | `F12` / `Shift + F12` | Cycles `16K/8K/4K/2K` textures / toggles dynamic proximity LOD |
| **Toggle Aberration / Doppler** | `F4` / `F5` | Toggles relativistic aberration / Doppler shift & beaming |
| **Time Scale (Slow-Mo / Warp)** | `F6` / `F7` (or `[` / `]`), `F8` / `\` resets | Adjusts simulation speed ($0.0001\times \to 1000\times$) |
| **Speed of Light Tune** | `O` / `P` | Continuously lowers / raises $c$ |
| **Boost Acceleration Tune** | `1` / `2` (`&` / `é`) | Continuously decreases / increases manual boost acceleration (`2.0 km/s²` – `10 Gm/s²`) |
| **Mute Soundtrack / Reset Ship** | `M` / `Shift + R` (or `Numpad .`) | Toggles audio mute / resets shuttle to Terra orbit & resyncs clocks to live UTC |
| **Exit / Dismiss Overlay** | `Escape` | Closes MFD menu or exits cleanly |

---

## Relativistic Physics Summary

- **Rapidity, Speed Limit & Boost Composition:** Proper acceleration $\boldsymbol{\alpha}$ integrates into rapidity $\boldsymbol{\zeta}(t) = \int_0^t \frac{\boldsymbol{\alpha}(\tau)}{c}\,d\tau$, giving velocity $\mathbf{v} = c\tanh(\|\boldsymbol{\zeta}\|)\hat{\boldsymbol{\zeta}}$ strictly bounded below $c$, with exact 3D Lorentz boost composition and Thomas–Wigner rotation between moving frames.
- **Kinematic & Gravitational Time Dilation:** $\gamma = \cosh(\|\boldsymbol{\zeta}\|) = \frac{1}{\sqrt{1 - \beta^2}}$ and $\gamma_{\text{grav}} = \frac{1}{\sqrt{1 - r_s/r}}$, advancing coordinate time as $dt = \gamma\,\gamma_{\text{grav}}\,d\tau$ outside strong fields and seamlessly switching to Gullstrand–Painlevé proper time $dT_{\text{GP}} = \gamma_{\text{loc}}\,d\tau$ across Event Horizons.
- **Strong-Field Gravity, Harmonics & Curved Geodesics:** Gullstrand–Painlevé / Kerr–Schild RK4 integration inside $100\,r_s$ (with Schiff gyroscopic precession and gravity-gradient tidal torque), Paczyński–Wiita + $J_2 / C_{22}$ non-spherical harmonics + 1PN perihelion precession with Kepler-synchronized symplectic Leapfrog substepping in weak fields, and per-pixel RK4 Kerr null-geodesic ray-marching for gravitational lensing around compact objects.

---

## Project Structure

```text
Space-Explorer/
├── .github/workflows/
│   └── release.yml          # Automated Linux/Windows 7z builds & CHANGELOG release publishing
├── assets/
│   ├── audio/               # Looping soundtrack (scienceclic.ogg)
│   ├── data/                # Real Hipparcos/HYG/Gliese binary star catalog (real_stars.bin)
│   ├── fonts/               # UI fonts (DejaVu Sans & Mono)
│   ├── icons/               # Window/taskbar PNG icon & Windows .exe ICO resource
│   ├── models/              # Spacecraft & irregular moon 3D glTF models (ship, phobos, deimos)
│   ├── shaders/             # Per-pixel ray-tracing, CIE 1931 spectral, ship sky IBL/BVH shadows, volumetric RCS & main engine plumes, LUT atmosphere, unified sky & 3D volumetric GR WGSL shaders
│   └── textures/planets/    # High-resolution planetary KTX2 textures & ring maps
├── docs/
│   ├── CELESTIAL_OBJECTS.md # Catalog of all 47 navigable celestial bodies, S-stars & compact objects
│   ├── HUD_GUIDE.md         # Full Cockpit HUD panel-by-panel telemetry, symbol & GR field reference
│   ├── PHYSICS_AND_RELATIVITY.md # Special & General Relativity, atmospheres & coordinate precision guide
│   └── DEBUG_COLLISIONS.md  # `[F10]` / `--debug-collisions` 3D wireframe color & physics reference
├── src/
│   ├── main.rs              # App entry, parallel Update/PostUpdate DAGs, Reversed-Z HDR camera
│   ├── flight.rs            # 6-DOF flight root module, time-stepping, FPS/VSync & engine plumes
│   ├── flight/              # autopilot.rs (H/L/J), attitude.rs (SAS/F/Schiff/tidal), gravity.rs (GP-RK4/Leapfrog/J2-C22/landing), tests.rs
│   ├── relativity.rs        # Rapidity, 3D Lorentz boosts, Planckian LUT, GP/Kerr-Schild river gravity & J2/C22 math
│   ├── gr.rs                # General Relativity telemetry, Schiff precession, tidal torque, foreground lensing & wormholes
│   ├── raytrace.rs          # Shared ray-proxy culling, offscreen/uniform helpers & compact-object metadata
│   ├── bvh.rs               # Software SAH BVH2 builder & GPU storage buffers for irregular 3D moons & ship hull shadows/occlusion
│   ├── atmosphere.rs        # Precomputed 2D Rayleigh + Mie transmittance & multi-scattering LUTs
│   ├── lighting.rs          # Unified physical solar/stellar ray engine, eclipses, ring shadows & ship sky IBL
│   ├── ephemeris.rs         # Offline J2000 planetary ephemeris & ICRS coordinate transforms
│   ├── coords.rs            # 64-bit UniversalPosition, universal 106-bit TwoSum residuals & 1:1 floating origin
│   ├── celestial.rs         # Celestial root module, 1PN Kepler orbits, J2/C22 harmonics, ellipsoid geometry & axial rotation
│   ├── celestial/           # materials.rs, optics.rs, solar_system.rs, textures.rs, tests.rs
│   ├── constellations.rs    # 3D IAU constellation stick figures & famous star labels ([U] / [Shift+U])
│   ├── debug_collisions.rs  # Opt-in 3D collision & GR boundary wireframe overlay (`[F10]` / `--debug-collisions`)
│   ├── camera.rs            # Cockpit & Chase cameras, optical telephoto zoom (`1×–500×`) & ground clamp
│   ├── navigation.rs        # Targeting computer, local reference selection & HUD reticle
│   ├── radar.rs             # Cached, throttled 2D Solar System & galactic orbital radar (up to 40 kly, R-Click center)
│   ├── stars.rs             # Unified Relativistic Sky & Geodesic Pass, 24k+4k 3D Hipparcos/Milky Way catalog & async re-bucketing
│   ├── self_test.rs         # Windowless real-GPU self-test runner (`--self-test`) & Naga WGSL / headless boot tests
│   ├── ui.rs                # UI root module, HUD state/markers & change-gated mutation helpers
│   ├── ui/                  # hud_full.rs, hud_minimal.rs, settings_overlay.rs, update_prompt.rs, loading.rs, formatting.rs, tests.rs
│   ├── updater.rs           # Background GitHub Release update checker & detached updater handoff
│   ├── perf.rs              # Opt-in benchmark telemetry (FPS, 1% lows, frametimes, CPU/RAM/VRAM)
│   └── world.rs             # Spacecraft scene assembly, line-of-sight floodlights & multi-star/sky lighting
├── tools/
│   ├── build_star_catalog.py# Offline Hipparcos/HYG/Gliese -> assets/data/real_stars.bin generator
│   ├── install_desktop.sh   # Linux .desktop & Wayland taskbar icon installer
│   ├── update.sh            # Portable Linux auto-updater (GitHub Releases + SHA256.txt + atomic swap)
│   ├── update.ps1 / .bat    # Portable Windows auto-updater (7-Zip / Win11 tar + SHA256.txt + atomic swap)
│   ├── version.sh           # Version bump, CHANGELOG editor & interactive Git release workflow
│   ├── package.sh           # Standalone Linux/Windows 7z release bundler
│   ├── compare_perf.py      # Side-by-side FPS, 1% low & frametime benchmark comparison table
│   ├── compress_textures_ktx2.sh
│   └── convert_skins.sh
├── CHANGELOG.md             # Version history (source for GitHub Release notes)
├── ROADMAP.md               # Completed milestones & planned future features
├── Cargo.toml               # Crate manifest, dependencies & release LTO profile
├── run.sh / run.bat / run.ps1
```

---

## Releases & Changelog

See [CHANGELOG.md](CHANGELOG.md) for release history. Pushing a new version bumped with `./run.sh version patch|minor|major` automatically builds Linux and Windows `.7z` archives (with `VERSION.txt`, `SHA256.txt`, and bundled `update.sh` / `update.bat` auto-updaters) via GitHub Actions and publishes the matching `CHANGELOG.md` section on the GitHub Releases page.

Portable releases automatically check GitHub Releases in the background on startup and display an in-game update confirmation panel (with automatic exit, verified atomic swap, and relaunch). You can also update without launching the game by running `./update.sh` (Linux) or double-clicking `update.bat` (Windows). Session logs are automatically exported to `space_explorer.log` alongside the executable (or in the OS temp directory when launched from a read-only folder or `cargo run`).

---

## Inspiration & Credits

- **Concept & Visual Inspiration:** [ScienceClic](https://www.youtube.com/@ScienceClic) — [*Que verrait-on à la vitesse de la lumière ?*](https://www.youtube.com/watch?v=rrreYWD5_z8)
- **Soundtrack:** *"ScienceClic (Musique mystérieuse)"* by Alessandro Roussel ([YouTube](https://www.youtube.com/watch?v=DBqgHwd4QYo))
- **Ship Model:** Originally From the game `Elite Dangerous` named `Federal Corvette` ([From andreas9349 at sketchfab.com](https://sketchfab.com/3d-models/federal-corvette-53be2398eed14a6ab9a9195de98ff134))
- **Terra Model:** Realistic Earth Free low-poly 3D model [From archmark25 at cgtrader.com](https://www.cgtrader.com/free-3d-models/space/planet/realistic-earth-e9d54965-b66f-4171-ac69-8b8734e7e7f3)
- **Marsian Moons Models:** NASA [Phobos](https://science.nasa.gov/resource/phobos-mars-moon-3d-model/) and [Deimos](https://science.nasa.gov/resource/deimos-mars-moon-3d-model/)
- **Other Objects Models:** From [Planet Texture Maps Wiki](https://planet-texture-maps.fandom.com/wiki/Category:Celestial_Objects) and [Solar System Scope](https://www.solarsystemscope.com/textures/)
