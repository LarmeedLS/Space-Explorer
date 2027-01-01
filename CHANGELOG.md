# Changelog

All notable changes to **Space-Explorer** are documented in this file.
Each version section (`## [vX.Y.Z]`) is automatically published as the GitHub Release notes when pushing a new version.

## [v0.7.8] - 2027-01-01

### Features
- **Universal Orbital Radar True-Scale Overhaul (`src/radar.rs`)**:
  - Upgraded close-range radar markers into true-scale anti-aliased celestial disks when zoomed in, including Event Horizon disks, photon-sphere rings, translucent accretion-disk annuli, and a crisp white-magenta central singularity pinpoint (`r = 0`) for resolved Black Holes.
  - Added live rotating non-spherical silhouettes for triaxial ellipsoids (**Haumea**, **Methone**) and irregular 3D heightmap moons (**Phobos**, **Deimos**).
  - Added live ship osculating orbit plotting (shown automatically in orbit or after `[J]`, and cleanly suppressed when inside a Black Hole Event Horizon) plus zero-sagitta adaptive orbit subdivision eliminating body-to-line offset and "bouncing" on eccentric or zoomed orbits (Mercury, Terra, Saturn, Methone, S-stars, and GR-precessing orbits near Sagittarius A\*).
- **Retro-Focus / Anti-Focus Mode (`Alt + F`) (`src/flight.rs`, `src/flight/attitude.rs`, `src/ui/hud_full.rs`, `src/ui/hud_minimal.rs`)**:
  - Added **`Alt + F`** target lock that aligns the ship's **tail (`+Z`)** directly onto the locked target and nose (`-Z`) straight radially outward toward the Universe — enabling full main-engine hovers and escape burns above a Black Hole Event Horizon without flying in reverse.
- **Unrestricted 360° Camera Orbit with Zero Parasitic Roll (`src/camera.rs`, `src/flight.rs`, `src/ui/hud_full.rs`)**:
  - Removed the $\pm 89^\circ$ vertical pitch lock in Chase and Free-Look orbit so mouse and Numpad camera orbiting revolves freely 360° over the poles and underneath the ship while preserving a level horizon (zero spherical holonomy roll drift) and shortest-arc recentering (`Numpad 5`).
- **Close-Range Black Hole Singularity Markers & Two-Tier Crosshair Hover (`src/navigation.rs`, `src/ui/hud_full.rs`, `src/main.rs`)**:
  - Added a subtle close-range (`r ≤ 30 r_s`) 3D HUD pinpoint (`SingularityMarkerUi`) marking the apparent singularity center (`r = 0`) of any nearby Black Hole even when untargeted (hides cleanly when HUD is hidden).
  - Upgraded untargeted Black Hole crosshair hover to use true visible accretion-disk / Event Horizon angular radii instead of the ray-tracing bounding envelope: hovering the accretion disk or horizon shows `>> <NAME> << [dist • r=... r_s]`, while hovering within `24 px` of the singularity dot shows `>> <NAME> SINGULARITY <<` (or `INSIDE HORIZON`).
- **Singularity-Free Finite-Thrust `[X]` Retro-Braking Across & Inside Event Horizons (`src/relativity.rs`, `src/flight/gravity.rs`, `src/flight.rs`)**:
  - Replaced the hard near-horizon brake cutoff (`1.005 r_s`) with a singularity-free local 4-velocity RK4 damper (`gp_step_rk4_with_proper_accel`) governed by finite maximum damper proper acceleration: holds exact static / Kerr ZAMO hover wherever thrust suffices, smoothly saturates at 100% thrust across `r = r_s` with zero cutoff cliff or `atanh` divergence, and actively fires outward at full damper `ACCEL` matching the thruster plumes inside `r < r_s` (while superluminal spacetime inflow still guarantees inescapable infall).

### Bug Fixes
- **Circular Aberrated Star Glow & Near-Horizon Star / Einstein-Ring Optics (`assets/shaders/starfield.wgsl`, `assets/shaders/unified_sky_common.wgsl`, `src/celestial/textures.rs`, `src/main.rs`)**:
  - Replaced square high-$\gamma$ aberrated star glow boxes with isotropic circular Gaussian PSFs and tightened Bloom thresholds.
  - Scaled gravitational-lensing step size by `optical_zoom` so zooming into Einstein rings and gravitationally distorted stars keeps them crisp instead of fading out, and tightened close-horizon star PSFs to eliminate dark overlap borders between tightly packed stars.
- **Black Hole Horizon Lighting, 360° Lensed Accretion Reflections & RK4 Horizon Seam Fixes (`assets/shaders/ship_sky_ibl.wgsl`, `assets/shaders/unified_sky_common.wgsl`, `src/lighting.rs`, `src/world.rs`)**:
  - Eliminated false warm hull reflections originating from behind an expanded Black Hole shadow, calibrated the ADAF accretion torus to a physical `2,650 K` bulk temperature with radial cooling and 360° lensed annular hull lighting, removed the `300 km/s` reflection brightness jump, unified $C^1$ smooth disk width across `1.5 r_s`, and tuned specular response to prevent a liquid-chrome mirror look under extreme aberration.
  - Used the exact uncapped Schwarzschild shadow half-angle (`178.5°` at `1.0001 r_s`) and escape-cone solid-angle scaling to eliminate stray background-star wing glints and wrong-side accretion reflections right above the Event Horizon.
  - Fixed close-range horizon RK4 step-count seam lines, screen-space checkerboard artifacts, and photon-ring dents inside Sagittarius A\*'s accretion torus.
- **Ray-Traced BVH Ship Shadow Stability (`assets/shaders/ship_sky_ibl.wgsl`, `assets/shaders/main_engine_plume.wgsl`, `src/bvh.rs`)**:
  - Fixed axis-aligned BVH ray-box precision flicker on Corvette self-shadows during high-$\gamma$ CMB glow and near Sagittarius A\*.

## [v0.7.7] - 2026-12-30

### Features
- **Volumetric 3D Main Engine Plumes, Hull Firelight & Ground-Impingement Spreading (`assets/shaders/main_engine_plume.wgsl`, `src/flight.rs`, `src/world.rs`, `assets/shaders/relativity_ray.wgsl`, `assets/shaders/earth_surface.wgsl`, `assets/shaders/planet_raytrace.wgsl`, `assets/shaders/bvh_mesh_raytrace.wgsl`)**:
  - Added a 36-step ray-marched 3D volumetric main-engine fire & plasma shader with rotated-octave 3D fBm turbulence, Mach shock diamonds, smooth $C^1$ relativistic spectral color progression (amber → cyan → magenta → hottest blackbody blue-white), dual-sided inside/outside volume rendering, and pixel-exact occlusion against the 200,929-triangle Corvette BVH2 so metal tail wings and shrouds strictly occlude flames behind them.
  - Added simulation-time-scaled ignition, monotonically integrated slow-motion fluid advection, physical `~0.15 s` attached vacuum blowdown cooling & rounded lateral expansion, and Equivalence-Principle-exact proper-thrust-driven inertial trailing puffs via a dynamic GPU `ShaderStorageBuffer` (unlimited on discrete GPUs, hardware-capped to 12 on low-tier/integrated GPUs; never falsely detached by gravitational free-fall near Black Holes) with clean reset on `[Shift+R]` respawn.
  - Added Corvette-BVH-shadowed twin engine PBR firelight on the rear hull (`ship_sky_ibl.wgsl`, zero phantom glow leaking through the hull onto the bridge), smooth 8-tap twin line-segment planetary surface firelights with subtle per-tap ocean glint, and supersonic radial ground-impingement flame spreading with physical exhaust transit-time delay after cutoff.
  - Wired `[X]` retro-brake and autopilot braking to fire the twin main engines when cancelling backward velocity.
- **Per-Pixel Software Ray-Traced Ship Self-Shadows & Local Structure Shadows (`src/bvh.rs`, `src/world.rs`, `src/lighting.rs`, `assets/shaders/ship_sky_ibl.wgsl`, `src/ui/settings_overlay.rs`)**:
  - Implemented stackless SAH BVH2 ray-traced ship self-shadows across all `200,929` Corvette hull triangles (`~12.1 MB` VRAM, built asynchronously on a background thread at startup) supporting Sol, Star S2, Star S4714, Neutron Stars, accreting Black Hole disks, aberrated stars, and CMB — eliminating shadow-map sawtooth at any optical zoom (`1×–500×`), cascade seams, camera-distance shadow popping, and hull light leaks while shrinking the raster shadow map to save VRAM.
  - Auto-selects Ray-Traced BVH shadows on discrete GPUs (`>= 4 GB VRAM`) and dynamic multi-cascade raster shadows on lower-tier / integrated GPUs, with a live `SHIP SHADOWS: RAY-TRACED / RASTER` toggle in `[F9]` Settings.
  - Added analytical shadow casting from **Station Alpha** (hub, rotating ring, solar wings) and its **20 orbiting asteroids** onto the Corvette hull, plus continuous 61-ray Vogel-spiral + 10-step bisection eclipse terminators (`~0.23 m` edge precision) for smooth shadow glides behind irregular 3D moons (**Phobos** & **Deimos**).
- **Exact Model-Aligned 3D Volumetric RCS Thruster Plumes (`src/world.rs`, `src/flight.rs`, `src/flight/attitude.rs`, `assets/shaders/rcs_plume.wgsl`)**:
  - Mapped all **22 modeled thruster ports** directly from `assets/models/ship.glb` (`8` dorsal circular dishes, `12` ventral circular dishes, `2` diagonal bow retro/braking louvers) with exact aperture geometry and outward normals — every thruster fires in real time across pitch, yaw, roll, SAS damping, autopilot slews/flips, strafe (`Q`/`D`), vertical lift (`Space`/`C`), reverse (`S`), and braking (`X`).
  - Built a single-draw-call physical 3D volumetric gas puff particle cloud (`RcsParticleCloud`) with independent Newtonian inertia per puff (100% comoving at relativistic speeds, natural curvature under acceleration/spin, 360° volumetric rendering while paused, simulation-speed invariance, and dynamic local RCS hull lighting).

### Bug Fixes
- **Station Alpha Orbit, Beacons, Local Brake Sphere & `[F10]` Close-Approach Crash Fix (`src/world.rs`, `src/flight.rs`, `src/debug_collisions.rs`)**:
  - Fixed Station Alpha's habitat ring spin axis, restored visibility of Station Alpha's orange navigation beacons, and expanded Station Alpha's local `[X]` retro-brake capture radius to `130 km` so braking near the outer ring stays locked to the station's orbital frame.
  - Fixed a panic (`min > max` in `f64::clamp`) when approaching small bodies (`r < 1,945 m`, such as **Station Alpha** or **Methone**) within `2.5 km` with `[F10]` collision debug wireframes enabled.
  - Fixed an interstellar eclipse ray-clamp panic (`t_enter > t_exit`) in `lighting.rs` when triaxial occluders (Haumea / Methone) aligned behind Sol during deep-space flights (`3.4+ kly`).
  - Fixed Lorentz deceleration overshoot during `20×+` fast-forward / frame hitches (`shuttle_time_system` rapidity-step cap `Δθ <= 0.006`), and eliminated the curved-sky GPU stall during relativistic Galactic Center deceleration (`stars.rs`, `unified_sky_common.wgsl`) by capping perspective-collapsed star cells (`MAX_STARS_PER_CELL = 256`, brightest first), adding exact pre-transcendental angular star culling before 2×2 Woodbury math, and coarsening distant redshifted Kerr RK4 disk steps.
  - Fixed `[X]` retro-braking inside a spinning Black Hole's **Kerr Ergosphere** (`flight/gravity.rs`, `relativity.rs`): dampers now arrest radial infall anywhere outside the horizon (`r > 1.005 r_s`) and transition smoothly into the exact minimum-thrust Kerr **ZAMO** co-rotating hover frame (`ACCEL ≈ GRAVITY`, zero artificial `γ` spike), eliminated observed-velocity discontinuities when pressing/releasing `[X]` inside the ergosphere, updated `GRAVITY:` near compact objects to display true General Relativistic proper hover gravity ($\gamma_{\text{grav}} GM/r^2$), added adaptive `r=` horizon precision (`1–4` decimals down to `0.0001 r_s`), renamed the orbital radar header to **UNIVERSAL ORBITAL RADAR**, and wired proportional anti-gravity hover thrusters & `ACCEL:` readouts while holding `[X]` against planets, stars, or black holes.
  - Upgraded `[PerfAlert]` hitch alerts and 5-second `[PERF]` summaries (`perf.rs`, `flight.rs`, `stars.rs`, `world.rs`) to report GPU vs CPU bottleneck classification, active sky pass (`Curved` / `Flat`, `max_cell`), shadow mode (`RT-BVH` / `Raster`), active engine/RCS plumes, camera zoom, Lorentz `γ`, and recent texture or starfield re-bucket events, and added the complete Full Cockpit HUD reference guide (`docs/HUD_GUIDE.md`).
- **Paused HUD Acceleration Telemetry & Attitude Tuning (`src/ui/hud_full.rs`, `src/flight.rs`, `src/flight/attitude.rs`)**:
  - Preserved the live frozen `ACCEL:` readout alongside `[FROZEN]` when pausing (`[F1]`) during thrust/braking instead of displaying `0.00 m/s²`, and unified manual/autopilot roll & attitude rate constants.

## [v0.7.6] - 2026-12-27

### Features
- **Optical Telephoto Camera Zoom (`camera.rs`, `flight.rs`, `navigation.rs`, `ui/hud_full.rs`)**:
  - Added smooth `1×` to `500×` optical zoom via `Shift + Scroll` and `Shift/Ctrl + Numpad 5` (syncing `PerspectiveProjection::fov` across `SpaceCamera` and `ShipOverlayCamera`), proportional `1 / zoom` mouse and Numpad sensitivity scaling tied to `Ctrl + Scroll`, live HUD magnification readout, and instant reset via plain `Numpad 5` or `Shift + Middle-Click`.
- **Fastest Known S-Star Around Sagittarius A\* (`Star S4714`) (`celestial/solar_system.rs`, `celestial.rs`, `coords.rs`, `radar.rs`)**:
  - Added **Star S4714** (Peißker et al. 2020: `P = 12.0 yr`, `a = 852.14 AU`, `e = 0.985`, `r_p ≈ 12.78 AU ≈ 150.7 r_s`, peak pericenter speed `~24,335 km/s ≈ 8.12% c`, `+1.81°/orbit` 1PN Schwarzschild GR precession, `2 R☉`, `10,500 K` A0V/B9V) with symmetry-reduced Halley Kepler iteration (accurate up to `e = 0.999`) and 2-slot curved-geodesic foreground lensing alongside Star S2.
- **3D Collision & Physical Boundary Debug Wireframes (`[F10]` / `--debug-collisions`) (`debug_collisions.rs`, `main.rs`, `run.sh`)**:
  - Added an opt-in 3D wireframe overlay (`--debug-collisions`, `SPACE_DEBUG_COLLISIONS=1`, or live `[F10]` toggle, zero cost when off) visualizing spherical solids, Haumea/Methone triaxial ellipsoids & principal semi-axes, Phobos/Deimos 3D heightmaps, Black Hole / Neutron Star Event Horizons (`r_s`), Photon Spheres (`1.5 r_s`), prograde ISCO rings, Singularity Core floors, planetary atmospheres, wormhole throats, fine local landing patches, and live contact normals.
- **Scrollable `F9` Cockpit MFD Menu, Live Region Readout & Reference Docs (`ui.rs`, `ui/settings_overlay.rs`, `docs/`)**:
  - Upgraded `F9` with scrollable columns, vertical scrollbar tracks with sliding thumbs and clickable `▲`/`▼` indicators, a live space-region indicator (matching the radar and Full HUD), an `[F10]` toggle button with a live Color Legend side panel, and full reference documentation in `docs/CELESTIAL_OBJECTS.md`, `docs/PHYSICS_AND_RELATIVITY.md`, and `docs/DEBUG_COLLISIONS.md`.
- **Terra Dusk/Dawn City Lights & Regional Surface Temperatures (`earth_surface.wgsl`, `spectral.wgsl`)**:
  - Widened Terra's solar terminator smoothstep so city lights illuminate during civil/nautical dusk and linger slightly past dawn.
  - Refined `eval_terra_local_temperature` to differentiate deserts, rainforests, tundra/poles, high plateaus, continental winter cold poles, and major warm/cold ocean currents for more realistic blueshifted thermal emission.

### Bug Fixes
- **Telescope Optics & Galactic Center CMZ Space Dust (`starfield.wgsl`, `unified_sky_common.wgsl`, `cosmic_sky.wgsl`, `sun.wgsl`, `solar_corona.wgsl`, `coords.rs`)**:
  - Kept distant background stars and the Nuclear Star Cluster as crisp zoom-invariant optical pinpoints at up to `500×` telephoto zoom, removed abrupt outer glare rings on Sol and S-stars, and eliminated false rest-frame aberration on bound orbiting stars (Star S2 & Star S4714).
  - Replaced the abrupt Milky Way beaming cliff in the Galactic Core with a smooth bloom-safe Planckian UV-rolloff envelope and added a physically grounded `20 K` (outer ISM/CIB) to `48 K` (Galactic Center CMZ) space dust temperature gradient with 3D molecular-cloud filament modulation.
- **Far-Field High-`γ` / Telephoto Planet Precision, Atmospheres & Frustum-Gated Texture Streaming (`relativity_ray.wgsl`, `earth_surface.wgsl`, `earth_clouds.wgsl`, `atmosphere.wgsl`, `planet_raytrace.wgsl`, `celestial/textures.rs`)**:
  - Eliminated far-field planet jitter, flickering scanlines, and dark concentric atmosphere rings at extreme Lorentz factors and high optical zoom (`> 10 AU`, `γ ~ 10⁶`) via cancellation-free `f64` boost-pole differentials, closest-approach atmosphere ray-marching, and Reversed-Z depth biasing.
  - Gated optical-zoom and aberration texture promotions to the camera's active FOV cone so off-screen planets no longer spike VRAM or stall frames while zooming in on distant targets.
- **Reflections, Attitude, Landed Telemetry & Controls (`relativity.rs`, `world.rs`, `flight/attitude.rs`, `flight/gravity.rs`, `ui/formatting.rs`, `unified_sky_common.wgsl`)**:
  - Aligned Sol and Star S2 hull reflection Doppler brightness and color 1:1 with the CIE 1931 Planckian Spectral LUT so receding reflections dim and extinguish in sync with the visible star.
  - Fixed `Ctrl+F` manual roll (`A`/`E`) stalling at `≥ 10×` fast-forward.
  - Preserved belly-aligned landing orientation on surface liftoff, fixed landed HUD gravity displaying `FREE-FALL` instead of real surface gravity (`[SURFACE]`), and unified SI acceleration/gravity units across the HUD.
  - Fixed smooth Black Hole Event Horizon crossing with `[F4]` Aberration disabled and removed close-surface grazing star-popping around Neutron Stars.
  - Removed `Numpad +/-` / `-` / `=` from speed-of-light `c` tuning so `Numpad +/-` exclusively adjusts mouse sensitivity (`O`/`P` tunes `c`).

## [v0.7.5] - 2026-12-24

> [!IMPORTANT]
> Merry Christmas if you celebrate it. Wanted to make a release before the end of the year.
> (I actually do not care about christmas and new year, which are not special to me. But lots of people celebrate them, so I had to blend in)
>
> There are a lot of changes in physics, which can impact negatively in performance.

### Features
- **Horizon-Penetrating General Relativity & Spinning Kerr Spacetime (`relativity.rs`, `flight/gravity.rs`, `gr.rs`, `unified_sky_common.wgsl`, `gr_geodesic.wgsl`)**:
  - Replaced the weak-field strong-gravity cutoff with an exact **Gullstrand–Painlevé / Kerr–Schild "River Model" RK4 integrator** inside `100 r_s`, enabling smooth Event Horizon crossings with zero bounce at `r = r_s`, genuine interior trapping (`r < r_s`), Kerr Lense–Thirring azimuthal frame dragging, river-aware retro-braking (`[X]`), and singularity core handling.
  - Upgraded curved-spacetime null geodesics with exact Boyer–Lindquist Kerr frame dragging (`ω_Kerr`), asymmetric Kerr D-shadows, prograde/retrograde ISCO scaling, and continuous horizon-penetrating interior optics down to `r = 0.02 r_s`.
  - Added **Lense–Thirring & Geodetic (Schiff) gyroscopic precession** and **gravity-gradient tidal torque** (`gr.rs`, `flight/attitude.rs`), plus directional/prograde tangent selection for **Circular Orbit Insertion (`[J]`)**.
  - Added **curved-geodesic gravitational lensing of foreground stars** inside `unified_sky_curved.wgsl`, bending **Star S2** into genuine double images and Einstein arcs behind **Sagittarius A\*** while suppressing flat-space double rendering.
- **Exact Special Relativity, Shared Kinematics & High-Precision Orbits (`relativity.rs`, `celestial.rs`, `coords.rs`, `bvh_mesh_raytrace.wgsl`)**:
  - Implemented exact **3D Lorentz boost composition & Thomas–Wigner rotation**, ensuring relative velocities, Doppler shifts, aberration, and autopilots stay physically exact at arbitrary velocities and lowered custom `c`.
  - Added a shared **`RelativisticKinematics` component** unifying proper time, rapidity, 106-bit TwoSum coordinates, and GR/Leapfrog dynamics for arbitrary dynamic entities (future NPC ships and probes).
  - Added per-pixel **Lorentz contraction, retarded-time emission, Terrell–Penrose rotation, and gravitational emission redshift (`g_emit`)** on 3D BVH meshes (`bvh_mesh_raytrace.wgsl`).
  - Added **1PN General Relativistic perihelion precession** to `KeplerOrbit` (producing Star S2's `0.20°/orbit` and Mercury's `43"/century` rosette orbits).
  - Added **non-spherical gravity harmonics**: NASA/JPL $J_2$ oblateness on Terra, Mars, Jupiter, Saturn, Uranus, and Neptune, plus rotating triaxial $C_{22}$ quadrupole gravity on **Haumea**.
  - Upgraded multi-substep Leapfrog integration with **exact curved `KeplerOrbit` midpoint evaluation** (1-level and 2-level moon hierarchies such as Phobos/Io) and **automatic 106-bit Knuth TwoSum residual attachment** (`auto_attach_deep_space_residuals_system`) for all entities beyond `1 ly` from Sol.
- **Unified Spectral LUT, Radar Centering & Automated Self-Test (`spectral.wgsl`, `radar.rs`, `self_test.rs`)**:
  - Replaced per-pixel 16-band Planck loops with a startup-baked `256×1` `Rgba32Float` (`4 KB` VRAM) **CIE 1931 Planckian Spectral LUT** and exact $D^3$ Liouville beaming across stars, coronas, planets, and sky continua.
  - Added **Right-Click target centering** on the Orbital Radar (toggleable back to Sol) to zoom cleanly into distant orbits such as Star S2 around Sagittarius A\*.
  - Added a windowless real-GPU **self-test runner** (`./run.sh self-test`, `--self-test`) and full Naga WGSL shader validation suite (`./run.sh test`).

### Bug Fixes
- **Haumea Triaxial Landing & Spotlights**: Fixed a dimensional underflow (`1/r² < 1e-12`, `1/r⁴ < 1e-24`) in `EllipsoidRadii` (`celestial.rs`) that returned a flat `1,161 km` fallback sphere anywhere `r > 1,000 km` and caused ships to float above Haumea's `±X` tips; fixed polar spotlight altitude gating and waist floodlight glare (`celestial/optics.rs`, `world.rs`).
- **Autopilots, Custom `c` & Extreme-`γ` Stability**: Fixed Hyperdrive and Lorentz autopilot acceleration/standoff scaling under lowered custom `c`, fixed Lorentz flip stalls on interstellar trips to Star S2, prevented HUD relative speed from exceeding `c`, fixed high-velocity respawn offsets, fixed receding Sol radial slicing at extreme `γ`, and ensured accretion disk Doppler honors `[F5]`.
- **Orbital Radar, Lensing Transitions & Reflections**: Fixed FPS drops when zooming into planets with moons on the radar (`radar.rs`), eliminated outer lensing transition jumps and near-horizon star flickering, and smoothed galactic center star reflections on the ship hull (`ship_sky_ibl.wgsl`).

### Codebase & Architecture
- Retired legacy duplicate sky/GR shaders and dead code paths (`gr_compact.wgsl`, `cmb.wgsl`, `GrCompactObjectMaterial`, `RealCmbMaterial`, `starfield_optics_system`) so all flat and curved relativistic sky rendering runs on one unified codebase.
- Cleaned inline and doc comments across Rust modules and WGSL shaders to remove sprint/phase notes, hardware-specific references, and informal punctuation.

## [v0.7.4] - 2026-12-18

### Features
- **Single Unified Relativistic Sky & Geodesic Pass (`unified_sky_flat.wgsl`, `unified_sky_curved.wgsl`, `unified_sky_common.wgsl`)**:
  - Unified background stars, diffuse Milky Way, 3-band cosmic continuum (20 K CIB dust, 2.7255 K CMB, synchrotron radio), and curved-spacetime gravitational lensing into a single sky architecture: hardware Early-Z diffuse continuum + crisp `starfield.wgsl` pinpoint stars in flat space, switching atomically to ONE seamless curved-spacetime pass near compact objects with zero two-layer `r_bound` seams, live per-frame 3D parallax, non-blocking background spatial re-bucketing (`AsyncComputeTaskPool`), and startup shader pre-warming behind the loading screen.
- **3D Volumetric Flared Relativistic Accretion Torus**:
  - Upgraded Sagittarius A\*'s flat accretion ring into a geometrically thick 3D flared RIAF/ADAF plasma torus (`H(r)` scale height, 3D sheared Keplerian turbulent clumps, cooler self-absorbing midplane knots, interleaved gradient noise jittering, and Beer–Lambert radiative transfer integrated directly along curved RK4 geodesics — zero extra VRAM, iGPU-friendly).
- **3D Constellation Lines & Famous Star Labels (`[U]` / `[Shift+U]`, `src/constellations.rs`)**:
  - Added a toggleable 3D astronomical overlay (`OFF → 3D LINES + STAR LABELS → 3D LINES ONLY → OFF`, reverse with `[Shift+U]`) projecting 10 real IAU constellations and 28 famous stars directly from their 3D J2000 coordinates with live light-year distances, real-time 3D parallax distortion, curved SR aberration arcs, planet/ship depth occlusion, and directional twilight fading.
- **Haumea's Ring System**:
  - Added Haumea's real narrow crystalline water-ice ring (`2,287 km` equatorial radius, `70 km` core at the 3:1 spin-orbit resonance, `planet_ring.wgsl`) with Haumea's tilted spin pole, rotating egg-shaped triaxial ellipsoid shadow across the ring, and continuous narrow ring shadows on Haumea and the spacecraft.
- **Directional Twilight & Daytime Atmospheric Star Visibility**:
  - Upgraded planetary atmospheric star and Milky Way masking (`starfield.wgsl`, `unified_sky_common.wgsl`, `constellations.rs`) from a global sky-wide cutoff to physical per-direction Weber–Fechner contrast masking — hiding stars in broad noon daylight and inside bright sunset/twilight horizon glows while revealing the brightest stars first overhead and in the dark anti-solar sky.
- **Continuous Manual Boost Acceleration Tuning (`1` / `2` or `&` / `é`)**:
  - Removed the instant speed-of-light preset hotkeys (`1` / `2`) while keeping continuous `c` tuning (`O` / `P`, `-` / `+`), and repurposed holding `1` (`&`) / `2` (`é`) to smoothly decrease or increase manual boost proper acceleration (`2.0 km/s²` – `10 Gm/s²`, shown live on the HUD `ACCEL:` line).

### Bug Fixes
- **Real-Time UTC Clock Resync on Respawn (`[Shift+R]` / `Numpad .`)**:
  - Respawning now resynchronizes `RealTimeEpoch` (`ephemeris.rs`) to the current wall-clock UTC time and advances all planetary/lunar orbits, axial rotations, autopilot predictions, and Terra orbital spawn cleanly to the live timestamp while resetting mission clocks (`τ`, `t`) to `00:00.00`.
- **Curved-Spacetime Lensing, High-`γ` Performance & Arrival Stability**:
  - Eliminated Einstein ring radial cracks, inner/outer boundary spheres on RX J1856, Gaia BH1, and Sagittarius A\*, close-range event horizon pulsing, and stretched/blueshifted aft stars when fleeing a Black Hole via exact finite-distance Schwarzschild deflection + RK4 entry/exit tail integrals, a smooth $C^1$ collar, and local arrival-ray SR aberration/Doppler evaluation.
  - Eliminated ultra-relativistic Hyperdrive FPS drops through the Galactic Bulge (`γ ~ 70 billion`) with invisible-star/disk early-outs, removed blurry high-$\gamma$ star aberration blobs, fixed aberrated Sgr A\* far-field fog, and eliminated the brief empty-space flash on first Hyperdrive arrival at Star S2 by pre-warming `unified_sky_curved.wgsl` during startup loading.
- **Star S2 Corona & Relativistic Blueshift**:
  - Spawned a dedicated volumetric `SolarCorona` on Star S2, fixed sudden corona dimming when accelerating past `30 km/s` (`solar_corona.wgsl`), tightened close-up `optical_glare` (`sun.wgsl`) to remove the diffuse cloud look at `0.78 AU`, and scaled blueshift HDR caps above each star's rest luminosity so blueshifting Star S2 genuinely brightens it into vivid electric sapphire-blue.

## [v0.7.3] - 2026-12-16

### Features
- **Sagittarius A\*, Star S2 & Galactic Center Nuclear Star Cluster**:
  - Added **Sagittarius A\*** (`4.30 × 10⁶ M☉`, `r_s ≈ 12.7M km`, Kerr spin `a* = 0.90`) at true ICRS J2000 coordinates (`26,670 ly`), featuring an Event Horizon Telescope (EHT) / GRAVITY-scaled quiescent ADAF relativistic accretion torus (`1.55–12.0 r_s`, Keplerian orbital Doppler beaming & gravitational redshift), a solid-angle flux-conserving far-field optical PSF, and a **4,000-star Bahcall–Wolf Nuclear Star Cluster**.
  - Added **Star S2** (`14 M☉`, `7 R☉`, `28,500 K` B0V star) on its real `16.05 yr` eccentric Keplerian orbit (`a = 970 AU`, `e = 0.8846`, reaching `2.55% c` at pericenter) with Planck visible-band luminosity scaling (`~3,000 L_V,☉`), a CIE inverse-square optical diffraction glare halo, 106-bit Knuth TwoSum residual coordinates for millimeter-smooth tracking at `26.7 kly`, and full spacecraft illumination + black-hole eclipse shadows.
  - Expanded manual Orbital Radar zoom from `3,000 ly` up to **`40 kly`** with parented orbit rendering so Sagittarius A\* and Star S2 can be inspected across the galaxy.
- **Real 3D Hipparcos Star Catalog, 3D Interstellar Parallax & Diffuse Milky Way Band**:
  - Built an offline real-star catalog (`assets/data/real_stars.bin`, `tools/build_star_catalog.py`) combining ~9,250 real Hipparcos/HYG/Gliese stars (authentic real constellations & famous stars like Sirius, Rigel, Polaris, Betelgeuse, and the Southern Cross) with a 3D Milky Way disk, spiral arms, and galactic bulge (`24,000` stars total) aligned to the exact `60.2°` real galactic plane (`GALACTIC_NORTH`).
  - Upgraded `starfield.wgsl` to real-time 3D light-year vertex parallax and $1/d^2$ Pogson flux so constellations visibly deform and stars brighten as you travel light-years across the galaxy, paired with event-driven GPU spatial re-bucketing (`star_catalog_lensing_rebucket_system`) so Einstein rings around RX J1856, Gaia BH1, and Sagittarius A\* bend the exact local 3D sky.
  - Added a 3D-aware diffuse **Milky Way band and Great Rift dark dust lane** (`cosmic_sky.wgsl`, `cmb.wgsl`, `gr_compact.wgsl`) with continuous Planckian Doppler shifting.
- **Unified Physical Solar/Stellar Ray-Tracing, Ship Sky Reflections & Surface Thermal Maps**:
  - Replaced separate solar light sources with a single unified physical ray engine (`lighting.rs`) supporting exact finite-disk eclipses (Luna on Terra, Galilean moons on Jupiter, Sagittarius A\* on Star S2), Bruneton–Hillaire atmospheric sunset/sunrise RGB reddening on both Sol and the spacecraft hull, Saturn/Uranus ring shadows, and sharper local hull self-shadows.
  - Generalized stellar illumination (`sun_light_tracking_system`) to dynamically light the spacecraft from **Sol**, **Star S2**, **Neutron Stars**, and close-range **accreting Black Hole disks**.
  - Added planet-occluded relativistic sky illumination and per-pixel GPU ray-traced star, CMB, and sunlit planetshine hull reflections (`ship_sky_ibl.wgsl`), removing unoccluded front-cone blue reflections when hiding behind planets.
  - Added per-pixel physical surface temperature models across all planets and moons (cold polar caps vs. warm equatorial deserts on Terra, smooth day-to-night thermal gradients on Mercury and Luna, warm gas-giant bands on Jupiter, and faint lava hotspots on Io) for realistic localized thermal blueshifting.

### Bug Fixes
- **Black Holes, Neutron Stars & Custom Speed of Light (`c`)**:
  - Fixed dynamic `r_s(c)` geometry so lowering `c` smoothly scales Black Hole horizons and collapses Neutron Stars inside their own Event Horizons without clipping against static proxy meshes or losing Einstein rings.
  - Unified null-geodesic RK4 integration continuously across `r = 1.0 r_s`, removing event-horizon crossing blackouts, artificial blue halos, and stretched background stars.
  - Fixed accretion disk depth projection so plasma never clips in front of the ship hull at close range, and eliminated `r_bound` brightness jumps, visible lensing spheres, sub-pixel star flickering, and double-star duplication using exact SR aberration Jacobians and a strict 2-stage alpha/deflection handoff.
- **Relativistic Optics, Starfield Anti-Aliasing & Proxy Geometry**:
  - Fixed premature darkening of blueshifted reflected sunlight on planets (e.g., Jupiter), removed the artificial `#0000FF` cobalt override on CMB so heavily blueshifted CMB matches true CIE 1931 icy blue-white, and smoothed Doppler saturation ramps to fix color pops at `450 km/s` (Milky Way stars) and `30 km/s` (Star S2) as well as photosphere stripe artifacts.
  - Added Nyquist `1.40 px` screen-space anti-aliasing in `starfield.wgsl` and `gr_compact.wgsl` (with expanded `0.0155 rad` cube-map padding) to stop star flickering at high Lorentz factors.
  - Fixed diagonal shadow acne lines on the ship hull, lowered the exterior ray-proxy switchover threshold to `58°` to prevent low-poly silhouette clipping on rapidly receding stars (e.g., Star S2 at `0.96c`), and made extreme slow-motion HUD precision scale automatically.

## [v0.7.2] - 2026-12-11

### Features
- **Updater**:
  - Added scripts (update.*) to update the game without going manually to the GitHub release page.
  - In game update pannel to update it from there.

## [v0.7.1] - 2026-12-10

### Performance & Optimizations
- **Ray-Tracing & GPU Shader Speedups**:
  - Enabled unconditional hardware front-face culling (back-face-only proxy rendering) across all ray-traced celestial materials, cutting proxy fragment overdraw roughly in half with a single startup render pipeline per material.
  - Disabled unused shadow and prepass pipeline hooks on all custom `MaterialPlugin`s, added camera-cone offscreen proxy culling, far-field visibility hides for sub-pixel shells/compact objects, and change-gated GPU uniform updates to eliminate per-frame Vulkan buffer and bind-group churn.
  - Added zero-trig algebraic Lorentz aberration (`ζ < 6.0`), precomputed LUT-based spectral Doppler weights, and raised the sub-perceptual Doppler deadband (`β ≤ 1.5e-3`) to avoid unnecessary transcendentals at orbital speeds.
  - Optimized Bruneton–Hillaire atmosphere ray-marching (`atmosphere_common.wgsl`) with carried step coordinates, night-side transmittance fetch skipping, and distance-adaptive step counts.
  - Gated Terra's 16K night-light and 8K cloud-shadow fetches plus round-trip `D²` spotlight spectral math outside the flashlight cone, and precomputed Terra's `t_noon` transmittance on the CPU.
  - Sped up Black Hole & Neutron Star curved-spacetime ray-marching (`gr_compact.wgsl` + `gr_geodesic.wgsl`) with `inverseSqrt`, removal of redundant RK4 normalizations, smooth weak-field adaptive stepping, and an analytical weak-field Einstein deflection fast path for outer lensing halos.
  - Added aft/lateral pixel early-out (`D ≤ 24`) and CPU-precomputed forward-apex radiance in `cmb.wgsl`.
  - Automatically capped `Bloom::max_mip_dimension` to `256` on integrated GPUs and `< 4 GB` VRAM hardware to reduce HDR post-processing memory bandwidth.
- **CPU, Multi-Core ECS & Streaming Responsiveness**:
  - Cached the static Orbital Radar background buffer (`radar.rs`) and throttled rasterization to 30–60 Hz (skipping completely when hidden).
  - Guarded hidden Full-HUD text formatting and gauge mutations while in Minimal or Hidden HUD mode, throttled telemetry formatting to 30 Hz, and change-gated UI text/color/layout writes.
  - Replaced monolithic single-threaded `Update` and `PostUpdate` chains with parallel `UpdateSimSet` and `PostSimSet` DAGs so celestial dynamics, optics, and HUD systems run concurrently across CPU cores.
  - Parallelized startup atmosphere LUT baking across CPU cores via `ComputeTaskPool` and staggered 16K Terra auxiliary RAM texture restores (1 per 100 ms), reducing return-to-Terra frame hitches by ~3×.

### Features
- **Line-of-Sight Bow Floodlight Auto-Ranging**:
  - Rewrote bow searchlight auto-ranging (`ship_flashlight_update_system`) to dynamically range and scale beam power to whatever planet, moon, or station is actually in front of the ship — independent of `[T]` navigation target locks.
- **Developer Performance Profiling Tools**:
  - Added lightweight frame/hardware benchmark logging (`perf.rs`) and a side-by-side comparison script (`tools/compare_perf.py`) for tracking FPS, 1% lows, frametimes, and memory usage across builds.

### Bug Fixes
- **Local Brake (`[X]`) Reference-Body Hijacking Near Terra**:
  - Fixed holding `[X]` (and autopilot `PreBraking`) near Terra — both when hovering at low altitude and when holding `[X]` at Terra spawn in `100×+` fast-forward — unexpectedly locking onto orbiting **Station Alpha** (`7.26 km/s`) and accelerating sideways/away from Terra.
  - Local reference-body selection (`local_reference_priority_distance`) now ranks bodies by **surface altitude** instead of center-to-center distance and restricts tiny low-mass stations/moons (`R < 50 km`, `M < 10²⁰ kg`) to their local close-approach/docking zone (`20–100 km`), while always keeping stellar-mass compact objects (`RX J1856` & `Gaia BH1`) dominant.
- **Bow Floodlights Turning Off When Targeting Station Alpha**:
  - Fixed Terra's night side suddenly going unlit below `~26,500 km` when `[T]` was locked onto Station Alpha by decoupling beam auto-ranging from navigation target selection.
- **Brief Black Frame on Planet Approach**:
  - Fixed a momentary single-frame black blink when approaching planets and rings (Terra, Mars, Saturn) by unifying all ray-traced proxy materials onto a single back-face pipeline (eliminating mid-flight async pipeline specialization) and ordering `PostUpdate` optics before `TransformPropagate`.

### Codebase & Architecture
- Removed dead/legacy systems and code (`UnifiedRayScene`, disabled neon rainbow dust halo, obsolete `UniverseMode` switching and `[U/F10]` UI button, dead star/corona branches in the `StandardMaterial` Doppler fallback, and unused WGSL helpers).
- Merged `earth_atmosphere.wgsl` and `EarthAtmosphereMaterial` into the unified `AtmosphereShellMaterial` (`atmosphere.wgsl`), and deduplicated shared UV-gradient, spotlight, Reversed-Z depth projection, star beaming, and solar chromaticity helpers into `relativity_ray.wgsl` and `spectral.wgsl`.
- Split the three largest Rust modules into clean submodules (`src/flight/`, `src/celestial/`, and `src/ui/`).

## [v0.7.0] - 2026-12-05

> [!NOTE]
> **Major Physics & Rendering Overhaul — Performance & Stability Notice:**
> Version **0.7.0** is a massive rewrite of Space-Explorer's rendering and physics pipelines (switching to full per-pixel relativistic ray-tracing, physically precomputed planetary atmospheres, General Relativity curved-spacetime geodesics, and new compact objects).
> Because of how much changed under the hood:
> - **Lower uncapped FPS is expected** compared to `v0.6.34` (for example, uncapped framerates around ~500–600 FPS previously now run closer to ~300 FPS on the same hardware) due to per-pixel relativistic ray-tracing and GR geodesic integration. Performance remains tuned to stay playable on lower-tier GPUs and `< 4 GB` VRAM hardware, and further optimizations are planned.
> - **New undiscovered bugs or edge cases may exist** across the new physics, optics, and autopilot systems. If you spot anything unusual, please report it!

### Features
- **General Relativity Compact Objects (`RX J1856.5-3754` & `Gaia BH1`)**:
  - Added the closest confirmed **Neutron Star** (**RX J1856.5-3754**, `1.40 M☉`, `11.5 km` radius, `7.055 s` rotation period, `401.17 ly` in Corona Australis) and the closest confirmed **Black Hole** (**Gaia BH1**, `9.62 M☉`, `r_s = 28.41 km`, `1,558 ly` in Ophiuchus) at real astronomical **ICRS J2000** coordinates.
  - Added per-pixel 4th-order Runge-Kutta (RK4) Schwarzschild & Kerr curved-spacetime geodesic ray-marching (`gr_compact.wgsl` + `gr_geodesic.wgsl`) featuring exact Event Horizon shadows, photon spheres (`1.5 r_s`), multi-order photon rings, `> 210°` curved Neutron Star crust visibility, tilted sweeping magnetospheric polar beams, close-range CIE optical glare, and a 360° Black Hole bow-headlight boomerang glint around the photon ring.
  - Added live General Relativity physics and HUD telemetry (`gr.rs`): Paczyński–Wiita strong-field gravity, gravitational time dilation (`γ_grav`), tidal spaghettification gradient (`2GML / r³`), gravitational sky blueshift, and horizon-crossing physics.
- **Full Per-Pixel Relativistic Ray-Tracing & Wavelength-Spectral Optics**:
  - Built a shared GPU relativistic ray and 16-band CIE 1931 wavelength-spectral library (`spectral.wgsl` + `relativity_ray.wgsl`) used across the entire universe.
  - Upgraded **Terra**, **Sol** (photosphere & volumetric corona), all planets, moons, planetary rings, and irregular 3D moon meshes (**Phobos** & **Deimos** via GPU software-BVH ray-tracing in `bvh.rs`) to per-pixel relativistic ray-tracing with exact Penrose apparent geometry, per-pixel Doppler chromaticity, and zero mesh sagitta artifacts.
- **Physically Precomputed Planetary Atmospheres (`atmosphere.rs`)**:
  - Replaced simplified atmospheric shells with precomputed 2D transmittance and multi-scattering Rayleigh + Mie scattering LUTs for **Terra**, **Venus**, **Mars**, **Titan**, **Uranus**, and **Neptune**, paired with realistic daytime-sky star visibility masking during atmospheric descent.
- **Unified 12,000-Star GPU Spatial Catalog & 3-Band Cosmic Continuum**:
  - Packed the 12,000-star Milky Way + halo catalog into a compact `~0.5 MB` border-safe cube-map GPU buffer shared 1:1 between the open-sky additive starfield (`starfield.wgsl`) and GR lenses (`gr_compact.wgsl`), so real background stars bend seamlessly into Einstein arcs and rings with zero two-layer fade.
  - Added a unified 3-band relativistic cosmic continuum (`cosmic_sky.wgsl` + `cmb.wgsl`) combining **20 K Warm Galactic Dust (CIB)**, **2.7255 K CMB**, and broadband **Milky Way Synchrotron Radio** (`I_ν ∝ ν^-0.7`) with overflow-safe math up to `γ = 10¹²`, plus forward optical diffraction glare and continuous relativistic star blueshift/beaming.
- **Physical Circular Orbit Insertion (`J`) & Upgraded Focus Controls (`Ctrl+F` / `Shift+F`)**:
  - Added **`[J]` Circular Orbit Insertion** autopilot, physically slewing and burning at your current altitude to establish stable circular orbits around planets, moons, Neutron Stars, and Black Holes (with photon-sphere safety warnings inside `1.55 r_s`).
  - Added **`[Ctrl+F]` Force-Focus** (locks pitch/yaw dead-center onto the target while preserving unbraked manual `A`/`E` roll momentum), **`[Shift+F]` Momentum-Preserving Focus Release**, and orbital-spin preservation when overriding `[F]` with manual arrow keys in `SAS OFF`.
- **Interstellar Orbital Radar Zoom**:
  - Expanded manual Orbital Radar scroll zoom (`[Tab]` + scroll wheel) from `1,000 AU` up to **`3,000 ly`** with `OORT CLOUD` and `INTERSTELLAR` manual zoom tiers so you can inspect **RX J1856** and **Gaia BH1** directly on the minimap.

### Bug Fixes
- **High-Speed Compact-Object Orbit & Autopilot Stability**:
  - Fixed tight compact-object orbits (e.g., `0.05–0.11 s` periods around `RX J1856` and `Gaia BH1`) destabilizing and ejecting at `20×–50×` fast-forward by computing Leapfrog substep requirements from the true start-of-step gravity/angular rate instead of the straight-line midpoint, raising the substep cap to `2,048` over active gravitating bodies.
  - Fixed `[J]` Orbit Insertion getting stuck in spin-braking after high-spin `Shift+F` releases or drifting outward when engaged at `100×` fast-forward, and prevented Hyperdrive false-overshoot loops when launching out of compact-object gravity wells.
  - Fixed `f64::clamp` panics under reduced speed of light (`c`), made `[Shift+R]` reset safe against accidental keypresses, and prevented landed Chase cameras on ultra-compact Neutron Stars from clipping underground.
- **Focus Tracking, Ship Reflections & Time-Scale Synchronization**:
  - Fixed HUD angular speed (`°/s`) scaling with simulation speed, eliminated end-of-slew snapping and sluggish tracking during tight orbits in slow-motion or `1000×` fast-forward, and added early spin-braking exit when an orbiting target swings within `< 15°` of the nose.
  - Moved `sun_light_tracking_system` into the ordered `PostUpdate` chain so Neutron Star / Sol hull reflections stay locked to the exact same-frame light direction at every simulation speed instead of shifting backward at high orbital velocities.
  - Added Neutron Star sapphire-blue hull illumination with smooth rest-to-motion continuity.
- **Sol & Distant Compact-Object Visibility**:
  - Switched `SolarPhotosphereMaterial` to `AlphaMode::Premultiplied` with far-plane depth (`0.0`) on its optical PSF so Sol no longer punches a dark ring out of the bright CMB during high-`γ` maneuvers, and tightened its far-field pinpoint size (`0.00145 rad`) so Sol shrinks naturally into a bright star from Saturn, Planet Nine, and Sedna.
  - Added physical interstellar naked-eye visibility cutoffs so **Sol** (`M_V = +4.83`) fades out beyond `~75 ly` and **RX J1856** (`M_V = +20.1`) is invisible beyond `~30 AU` instead of rendering as artificial distant spheres.

## [v0.6.34] - 2026-12-02

### Features
- **Minimal HUD by Default & Updated Mode Controls**:
  - Set the **Minimal** (Simplified) HUD as the default startup layout with zero 1-frame flicker so new players launch into a clean, uncluttered view.
  - Updated HUD display hotkeys and cycling order: **`I`** cycles forward (`Minimal → Hidden → Full → Minimal`), **`Shift+I`** cycles backward (`Minimal → Full → Hidden → Minimal`), and **`Ctrl+I`** toggles Hide/Show while remembering the last visible mode.
- **Expanded Time-Scale Range (`0.0001×` – `1000×`)**:
  - Added extreme slow-motion presets down to **`0.0001×`** and fast-forward presets up to **`1000×`** (`F6`/`F7`/`F8` or `[`/`]`/`\`), with dynamic 4–5 decimal precision formatting in extreme slow-motion across Full HUD, Minimal HUD, and the F9 menu.

### Bug Fixes
- **Relativistic Brightness When Approaching Planets & Moons**:
  - Fixed Layer 0 planetary sunlight (`SunDirectionalLight`) to remain strictly rest-frame white instead of applying Sol's ship-relative Doppler shift and beaming. Approaching sunlit planets and moons (even with Sol directly behind you) now brighten and blueshift accurately via each body's own reflected-sunlight Doppler optics rather than dimming toward darkness, while Layer 1 (`ShipSunDirectionalLight`) preserves Sol's direct Doppler color, beaming, aberration, and planetary eclipse shadows on the spacecraft hull.
- **Circular Orbit Stability at Spawn & Extreme Fast-Forward (`100×` – `1000×`)**:
  - Paused simulation time stepping (`shuttle_time_system`) during the startup asset loading screen so Terra no longer drifts ~100 km along its orbit before gameplay begins.
  - Upgraded free-fall gravitational integration (including `AlignOnly` / `F` tracking) to synchronized 2nd-order symplectic Drift-Kick-Drift Leapfrog, eliminating the 1-frame heliocentric gravity offset and inward spiral so circular orbits remain stable even at `100×`–`1000×` simulation speed.

## [v0.6.33] - 2026-12-01

### Features
- **Real-Time J2000 Ephemeris & IAU Planetary Orientation (`ephemeris.rs`)**:
  - Initializes all planets, moons, Lunar phase, axial tilts, and prime-meridian rotations (including accurate real-world timezones, seasons, and solar terminator on Terra) offline directly from the system UTC clock using analytical NASA JPL J2000.0 & IAU equations.
- **Predictive, Time-Scale-Invariant Autopilot (`H` Hyperdrive & `L` Lorentz)**:
  - Added a universal predictive orbital-intercept solver that evaluates moving targets along arbitrary `KeplerOrbit` parent chains after pre-braking to full stop, computing orbital lead, adaptive proper acceleration, peak Lorentz factor `γ`, and ship/universe ETAs (`Δτ` / `Δt`).
  - Synchronized proper-time stepping (`SimulationStepState`) with automatic boundary throttling so Hyperdrive and Lorentz trajectories remain 100% consistent across every time scale (`0.005×`–`5.0×`) and extreme Lorentz factors (`γ > 28,000`).
  - Enabled smooth single-shot orbit insertions across all scales — from `100 km` rendezvous at **Station Alpha** to moons (**Luna, Europa, Titan, Io**), **Sol**, and **`685 AU` flights to Planet Nine and Mercury**.
- **Autopilot Banners, Occlusion Warnings & Crosshair UX**:
  - Added a dedicated Autopilot HUD banner in **Full HUD** (live phase, predicted `Peak γ`, `Δτ` / `Δt`) and a compact docked banner directly beneath the top-center target pill in **Minimal HUD** (`I`).
  - Automatically turns the Full HUD top-center target panel border warning orange when a target is occluded (matching Minimal HUD), displays the centered occlusion warning pill in Minimal HUD without duplicating it in Full HUD, and hides redundant crosshair hover text when pointing directly at the already-locked target while keeping the target square visible.

### Bug Fixes
- **Terra Surface Texture, Twilight & Observer-Independent Planetary Shadows**:
  - Forced `earth_surface.ktx2` to linear `Unorm` GPU format and switched `earth_surface.wgsl` to an analytical spherical tangent frame, fixing darkened sunlit continents and low-altitude UV derivative artifacts.
  - Recalibrated Terra's sunset twilight ramp and 16K night city-light threshold so dusk and city lights align accurately with real-world local solar time.
  - Removed spacecraft-velocity aberration from planetary and lunar sun directions (`earth_optics_system`, `celestial_optics_system`, and Layer 0 `SunDirectionalLight`), ensuring planetary shadows and Terra's night-light terminator no longer shift when accelerating or braking while preserving aberrated sunlight on the ship hull.
- **Ultra-Relativistic Autopilot Stability & Single-Shot Precision**:
  - Eliminated violent top-to-bottom nose oscillation and misses at extreme Lorentz factors (`γ = 12,000–28,500`, e.g., Planet Nine and Mercury) by replacing `γ`-amplified steering gains and live velocity feedback with a `γ`-invariant linear cross-track trim and constant launch-velocity feedforward.
  - Fixed high-`γ` Hyperdrive overshoot/collisions on moons (e.g., Europa) using exact continuous stopping distance `(c/4)·atan(sinh(θ))` with high-`γ` step capping, fixed a 1-frame Lorentz midcourse `Flipping` skip bug, and capped large-body/Sol warp-drop step floors to prevent short second hops.
  - Fixed Station Alpha multi-hop approach jumps via orbital timestamp synchronization, pre-braking before flight-plan calculation, and discrete-matched sublight stopping at `100 km`.
- **Streamlined Real-Scale Solar System**: Removed the legacy compressed Demo Universe mode so the simulation runs exclusively in the true 1:1 Solar System.

## [v0.6.32] - 2026-11-29

### Features
- **Multi-Layer Realistic Terra (16K Surface & City Lights)**:
  - Renamed **Earth** to **Terra** across the simulation for consistent Latin naming alongside **Sol** and **Luna**.
  - Added a custom 3-layer Terra rendering stack:
    - **Surface Shader (`earth_surface.wgsl`)**: Day albedo, live solar-terminator **16K** NASA Black Marble night city lights, ocean specular sun-glint, **16K** Sobel topographic mountain relief, 3D parallax cloud drop-shadows, ship floodlight illumination, and relativistic Doppler + 288 K thermal blueshift.
    - **Drifting Cloud Deck (`earth_clouds.wgsl`)**: Independent 8K cloud layer with seamless horizontal wrapping, sunset warmth, and subtle city under-glow visible from both orbit and the ground.
    - **Volumetric Atmosphere (`earth_atmosphere.wgsl`)**: 6-sample Rayleigh + Mie scattering shell that transitions smoothly between orbital limb glow and a full surface sky dome (blue daytime sky, warm sunsets, and starry night).
- **Pre-Upload GPU Hardware & VRAM Auto-Gating (`16K / 8K / 4K / 2K`)**:
  - Probes the GPU driver's `max_texture_dimension_2d` limit and dedicated VRAM before planet textures are uploaded, unlocking **16K Extreme** on capable `≥ 8 GB` discrete GPUs while safely downscaling in CPU memory to 8K / 4K / 2K on mid-range, `< 4 GB` VRAM, or integrated GPUs.
  - Added lockstep proximity LOD streaming for Terra's auxiliary maps (`earth_night`, `earth_surface`, `earth_clouds`), hardware-safe `[F12]` profile cycling, and VRAM / max-texture diagnostics in the `[F9]` menu.
- **Martian Moons (Phobos & Deimos)**: Added authentic NASA 3D `.glb` models for **Phobos** and **Deimos** in Mars orbit with high-resolution `512 × 256` irregular surface collision grids for accurate terrain landing.
- **Size-Adaptive Bow Floodlights & Belly Landing Light**:
  - Upgraded **Orbital High Beam** (`B`) to scale dynamically with target body radius while preserving a minimum illumination floor for small asteroids and moons.
  - Tuned close-range **Landing Flood** intensity and added a ventral belly floodlight for low-altitude night approaches without excessive nose LED bloom.
- **Sun-Only Planetary Atmosphere Shaders (`atmosphere.wgsl`)**: Upgraded atmospheres on Venus, Mars, Titan, Uranus, and Neptune to sun-only Rayleigh limb scattering immune to artificial spotlight glare.

### Bug Fixes
- **Planetary Eclipse & Dual-Sun Ship Lighting**: Replaced global directional-light dimming with a synced 2-camera shared-HDR/depth pipeline (`SpaceCamera` + `ShipOverlayCamera`), so flying into a planet's shadow eclipses sunlight on the spacecraft without darkening Luna or other bodies and without double-lighting the ship.
- **Irregular & Fast-Spinning Surface Landing (Phobos, Deimos, Haumea)**:
  - Aligned the ship's belly and clearance footprint to the true geometric surface normal rather than the body center, eliminating mesh clipping on irregular moons and ellipsoids like Phobos and Haumea.
  - Changed emergency retro-braking (`X`) and landing touchdown speed checks to measure velocity relative to the co-rotating local ground, making landings smooth on fast-spinning bodies like Haumea.
  - Fixed stretched ellipsoid UV sagitta compensation so Haumea's Landing Flood beam illuminates the surface cleanly down to touchdown.
- **Sol Appearance & Minimal HUD Polish**:
  - Fixed Sol's photosphere blinking at extreme interstellar distances and calibrated near-Sol color and corona brightness.
  - Fixed the relativistic aberration cone aperture angle calculation, moved target altitude into the top-center target pill, and docked the Orbital Radar Map (`N`) cleanly in Minimal HUD mode (`I`).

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
