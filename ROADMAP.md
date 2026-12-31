# Space-Explorer — Development Roadmap

This roadmap tracks completed milestones and planned future features for **Space-Explorer**, a real-time Special & General Relativity space simulator built in **Rust** and **Bevy**, designed to run smoothly on both high-end hardware (`165 Hz+`) and lower-tier systems (`< 16 GB RAM`, `< 4 GB VRAM`, integrated GPUs).

---

## Completed Foundation (`v0.1` – `v0.7.7`)

- [x] **6-DOF Relativistic Flight & Autopilot**: Rapidity-based proper acceleration ($\beta < 1$), exact 3D Lorentz boost composition & Thomas–Wigner rotation, continuously tunable boost acceleration (`1`/`2` or `&`/`é`), dual Ship ($\tau$) / Universe ($t$) clocks with live UTC respawn resync, `0.0001×–1000×` time scale, predictive `[H]` Hyperdrive & `[L]` Lorentz Brachistochrone autopilots, physical `[J]` circular orbit insertion, `[Ctrl+F]` Force-Focus with fast-forward roll sync, and `[Shift+F]` momentum-preserving release.
- [x] **True 1:1 Floating-Origin Solar System & Galactic Landmarks (`47` Targets)**: Real-time J2000 ephemeris, all planets, major moons, 1PN General Relativistic perihelion precession (Mercury, Star S2 & Star S4714), $J_2$ oblateness & Haumea triaxial $C_{22}$ gravity harmonics, ringed triaxial ellipsoid **Haumea** (`2,287 km` crystalline water-ice ring), irregular 3D moon landing (Phobos & Deimos via GPU BVH ray-tracing), smooth planetary touchdown/liftoff, and automatic 106-bit TwoSum residual coordinates out to `26.7 kly`.
- [x] **Per-Pixel Relativistic Ray-Tracing, Unified Shadows & Surface Thermal Maps (`v0.7.0` – `v0.7.7`)**: Startup-baked `256×1` CIE 1931 Planckian Spectral LUT & exact $D^3$ Liouville beaming, regional planetary surface temperature profiles (deserts, rainforests, high plateaus, polar caps, ocean currents, thermal gradients, lava hotspots), dusk/dawn Terra city lights, per-pixel Lorentz contraction & Terrell–Penrose rotation on 3D BVH meshes, 2D transmittance + multi-scattering Rayleigh/Mie atmospheric LUTs with directional twilight star visibility & far-field high-$\gamma$ precision, unified physical eclipses (smooth irregular-moon terminators, Station Alpha & asteroids) & ring shadows (`lighting.rs`), per-pixel stackless SAH BVH2 ray-traced ship self-shadows (`200,929` triangles), per-pixel GPU ray-traced ship hull sky & planetshine reflections (`ship_sky_ibl.wgsl`), **22 model-aligned 3D volumetric RCS thruster plumes** (`rcs_plume.wgsl`) & **3D volumetric ray-marched main engine plumes** (`main_engine_plume.wgsl`) with BVH-shadowed hull firelight, planetary ground firelight & radial ground-impingement flame spreading, Canopy Visor (`[K]`), `1×–500×` optical telephoto zoom (`Shift+Scroll`), and 3-band cosmic continuum (**20 K–48 K ISM/CMZ Dust**, **2.7255 K CMB**, synchrotron radio) up to $\gamma = 10^{12}$.
- [x] **Horizon-Penetrating Kerr GR, Unified Sky, 3D Milky Way & Sagittarius A\* (`v0.7.0` – `v0.7.6`)**: Closest real Neutron Star (**RX J1856.5-3754**, `401 ly`), closest Black Hole (**Gaia BH1**, `1,558 ly`), **Sagittarius A\*** (`4.30M M☉`, `26,670 ly`, 3D volumetric flared ADAF accretion torus), orbiting **Star S2** (`16.05 yr`, `2.55% c`) & **Star S4714** (`12.0 yr`, `e = 0.985`, `8.12% c`), Gullstrand–Painlevé / Kerr–Schild Event Horizon crossing (`r < r_s`), Lense–Thirring & geodetic (Schiff) gyroscopic precession, gravity-gradient tidal torque, a **24,000-star** real Hipparcos + 3D Milky Way catalog with 3D light-year parallax, diffuse Milky Way/Great Rift dust lane, toggleable `[U]`/`[Shift+U]` 3D constellation lines & famous star labels, a **4,000-star** Nuclear Star Cluster with non-blocking async GR lensing re-bucketing, a Single Unified Relativistic Sky & Geodesic Pass (`unified_sky_*.wgsl`), and galactic Orbital Radar zoom (`40 kly`, right-click target centering).
- [x] **GPU/CPU Performance, Diagnostics, Modular Architecture & Auto-Updater (`v0.7.1` – `v0.7.6`)**: Back-face proxy culling, viewport FOV-gated dynamic texture streaming, change-gated GPU uniform updates, parallel `Update`/`PostUpdate` ECS DAGs, cached radar & guarded Full HUD, low-VRAM/iGPU Bloom mip cap, scrollable `[F9]` MFD overlay, opt-in `[F10]` / `--debug-collisions` 3D collision & GR boundary wireframes, windowless real-GPU `--self-test` runner, modular `flight/`/`celestial/`/`ui/` splits, reference guides under `docs/`, and cross-platform GitHub Release auto-updater (`update.sh` / `update.bat` + in-game update panel).

---

## Planned Features & Future Exploration

### 1. Interstellar & Galactic Scale
- [x] **Physical 3D Parallax Starfield & Galactic Center (`Sagittarius A*`) (`v0.7.3`)**:
  - Real Hipparcos/HYG/Gliese star catalog + 3D Milky Way spiral arms/bulge (`24,000` stars), diffuse Milky Way band & Great Rift dust lane, real-time 3D light-year parallax, dynamic GR lensing re-bucketing, **Sagittarius A\*** (`26,670 ly`), **Star S2**, and a 4,000-star Nuclear Star Cluster.
- [x] **3D Volumetric Flared Relativistic Accretion Disk (`v0.7.4`)**:
  - Upgraded Sagittarius A\*'s flat equatorial disk into a geometrically thick 3D volumetric flared plasma torus ($H/R \approx 0.22$) integrating turbulent glowing plasma clumps and cooler self-absorbing midplane knots directly along curved RK4 geodesics.
- [x] **Optional 3D Constellation Lines & Famous Star Labels Toggle (`v0.7.4`)**:
  - Toggleable `[U]` / `[Shift+U]` HUD overlay projecting 10 real IAU constellation stick figures from 3D star coordinates (distorting live as you travel light-years from Earth) plus labels & live distances for 28 famous stars.
- [x] **Single Unified Relativistic Sky & Geodesic Pass (`v0.7.4`)**:
  - Unified background stars, diffuse Milky Way, CMB, and compact-object gravitational lensing into a single sky rendering architecture (`unified_sky_flat.wgsl` / `unified_sky_curved.wgsl`), eliminating all two-layer handoff boundaries permanently.
- [ ] **Visitable Neighboring Star Systems**:
  - Add nearby real star systems (e.g., **Proxima / Alpha Centauri**, **Sirius**) with navigable exoplanets at true astronomical coordinates.
- [ ] **Traversable Wormholes**:
  - Expand the existing Ellis–Morris–Thorne geodesic shader foundation into explorable inter-system wormhole portals.

### 2. Advanced General & Special Relativity Physics
- [x] **Lense–Thirring Frame Dragging (`v0.7.5`)**:
  - Physically drags spacecraft orbits and gyroscopic orientation (Schiff precession) around fast-spinning Black Holes and Neutron Stars.
- [x] **Gravity-Gradient Tidal Torque (`v0.7.5`)**:
  - Applies differential tidal torque across the spacecraft hull near compact objects so an off-axis nose naturally pulls toward radial alignment.
- [ ] **Atmospheric Entry Friction & Plasma Heating**:
  - Model aerodynamic drag, incandescent hull plasma glow, and glowing re-entry trails when diving into planetary atmospheres at high speed.
- [ ] **Terrell–Penrose Retarded-Time Visual Rotation on Extended Ships & Stations**:
  - Expand the existing per-pixel Lorentz contraction & retarded-time Terrell–Penrose rotation (`v0.7.5` on 3D BVH moons) to extended 3D spacecraft and stations passing near $c$.

### 3. Spacecraft, Probes & Living Solar System
- [ ] **Historic Earth-Orbiting & Deep-Space Probes**:
  - Add **ISS**, **Hubble**, **James Webb Space Telescope (JWST)**, and **Voyager 1 & 2** with a specialized gentle close-approach autopilot profile for tiny low-Earth-orbit targets.
- [ ] **Relativistic AI / NPC Ships**:
  - Add fast-moving autonomous ships flying at relativistic speeds so players can directly observe Doppler color shifting, beaming, and aberration on moving vessels.
- [ ] **Auto-Hover & Belly-Aligned Landing Assist**:
  - Automatic low-speed stabilization (`< 70 m/s`) that hovers safely above terrain clearance, aligns the ship belly to the true local surface normal (including irregular/triaxial worlds like **Haumea** and **Phobos**), and guides a gentle touchdown.

### 4. HUD, Controls & Educational Tools
- [ ] **Picture-in-Picture (PiP) Object POV Camera**:
  - Optional secondary live camera feed docked beneath the Spacetime Metrics panel to watch a target body (e.g., **Terra**) spin faster in real time under relativistic time dilation across light-hours or light-years.
- [ ] **Gamepad / Controller Support**:
  - Full analog stick & trigger mapping for 6-DOF flight, camera free-look, and autopilot shortcuts.
- [ ] **Interactive Relativistic Tutorial**:
  - Guided in-game explanations and demonstrations of aberration, Doppler shift, beaming, time dilation, CMB, and gravitational lensing.

### 5. Performance & High-Detail Visual Scaling
- [x] **Post-`v0.7.0` GPU & CPU Optimization Pass (`v0.7.1`)**:
  - Profiled and optimized per-pixel ray-tracing, atmosphere marching, GR geodesics, ECS parallelism, and low-VRAM / integrated-GPU scaling.
- [ ] **GPU Compute Particle Systems**:
  - Simulate `50,000+` physical chunks in **Saturn's Rings** and the **Asteroid Belt**, plus relativistic thruster exhaust plasma plumes via GPU compute shaders or parallel CPU workers.
- [ ] **Streamed Quadtree / Cubemap Planetary Tiles (`21K+`)**:
  - Stream localized high-resolution surface tiles beneath the ship to exceed the hardware `16K` single-texture limit for razor-sharp orbital-to-ground detail.

---

## Known Polish & Bug Backlog
- [x] Replace Paczyński–Wiita near-horizon singularity with smooth Gullstrand–Painlevé Event Horizon crossing physics (`v0.7.5`).
- [x] Sync `Ctrl+F` manual roll (`A`/`E`) integration with simulation speed at `10×–1000×` fast-forward (`v0.7.6`).
- [x] Re-balance `20 K`–`48 K` Warm Galactic & CMZ Dust visibility alongside heavily blueshifted aberrated stars (`v0.7.6`).
