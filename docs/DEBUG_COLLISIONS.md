# Collision & Physical Boundary Debug Wireframes

Space-Explorer includes an opt-in 3D collision-model and physical boundary debug overlay rendered directly from the active physics collision functions and General Relativity metric radii.

## How to Enable / Toggle

- **In-game hotkey:** Press **`F10`** at any time to toggle the wireframes on or off.
- **In-game `F9` MFD menu:** Click **`COLLISION DEBUG: OFF/ON [F10]`** in the bottom bar of the `F9` Cockpit MFD menu. Click **`COLOR LEGEND ▸`** right beside it to open the live color legend side panel.
- **CLI flag:** Launch with `--debug-collisions` (or `./run.sh --debug-collisions`). Use `--no-debug-collisions` to override an environment variable.
- **Environment variable:** Set `SPACE_DEBUG_COLLISIONS=1` (accepts `1`, `true`, `yes`, or `on`).

## Wireframe Color Reference

| Color | RGBA (Linear-sRGB) | Represents | Notes |
| :--- | :--- | :--- | :--- |
| **Cyan** | `(0.20, 0.90, 1.00)` | Spherical solid surface | Planets, spherical moons, stars, Station Alpha, and Neutron Star solid crust (`r = R_crust`, brighter cyan `(0.45, 0.95, 1.00)`). |
| **Mint-Teal** | `(0.15, 0.95, 0.68)` | Triaxial ellipsoid surface | Analytic 3-axis collision shell used for **Haumea** (`1,161 × 513 × 852 km`) and **Methone**. |
| **Red / Blue / Yellow Lines** | `(1.00, 0.35, 0.35)` / `(0.35, 0.60, 1.00)` / `(1.00, 0.90, 0.30)` | Ellipsoid principal semi-axes | Drawn inside triaxial ellipsoids: **Red = X** (major axis), **Blue = Y** (polar spin axis), **Yellow = Z** (equatorial waist axis). |
| **Lime Green** | `(0.55, 1.00, 0.25)` | Irregular 3D glTF heightmap | Sampled directly from the baked `IrregularSurfaceGrid` collision model used for **Phobos** and **Deimos**. |
| **Soft Sky Blue** | `(0.35, 0.72, 1.00)` | Planetary atmosphere shell | Three orthogonal great-circle rings at `R_planet + H_atmosphere` for bodies with atmospheres. |
| **Crimson Red** | `(1.00, 0.16, 0.22)` | Event Horizon (`r = r_s`) | Schwarzschild radius `r_s = 2GM / c²` for Black Holes (and collapsed Neutron Stars under lowered `c`). Also shown inside a non-collapsed Neutron Star as a live `r_s` preview. |
| **Electric Indigo** | `(0.48, 0.52, 1.00)` | Kerr Ergosphere (`\|v_river\| = c`) | Oblate static-limit wireframe around spinning Black Holes (**Sagittarius A\***, **Gaia BH1**): touches the crimson Event Horizon at the spin poles and bulges outward at the equator (`~1.086 r_s` for Sgr A\* at `a* = 0.90`), marking where frame-dragging prevents any static rest frame. |
| **Amber Gold** | `(1.00, 0.80, 0.22)` | Photon Sphere (`r = 1.5 r_s`) | Three orthogonal rings marking the unstable circular photon orbit radius around black holes. |
| **Deep Orange** | `(1.00, 0.48, 0.12)` | Prograde ISCO Ring | Equatorial ring at the Innermost Stable Circular Orbit: exact Kerr prograde ISCO for spinning accreting black holes (e.g. `~1.16 r_s` for Sagittarius A\* at `a* = 0.90`), or `3.0 r_s` for Schwarzschild / dormant black holes (e.g. Gaia BH1). |
| **Magenta** | `(1.00, 0.15, 0.95)` | Singularity Core Floor | Inner numerical infall cutoff (`0.02 r_s`) where tidal divergence halts further infall inside an Event Horizon. |
| **Violet** | `(0.75, 0.35, 1.00)` | Traversable Wormhole Throat | Throat radius `b_0` of an Ellis-Morris-Thorne traversable wormhole portal. |
| **Aqua Grid** | `(0.30, 1.00, 0.85)` | Fine local landing patch | High-density tangent terrain mesh drawn directly beneath the shuttle during low-altitude flight and landing approach. |
| **Bright Yellow** | `(1.00, 0.95, 0.20)` | Contact point & surface normal | Cross marker at the exact collision touchdown point plus an outward surface-normal vector arrow. |

## Why Black Hole & Neutron Star Wireframes Look Smaller Than the Visual Disk

The debug wireframes are drawn in **flat coordinate space** (exact geometric radii used by physics and collision checks), whereas light rays rendered by the shader follow **curved General Relativity null geodesics**:

1. **Black Holes (Gaia BH1, Sagittarius A\*, or a Neutron Star collapsed via lowered `c`):**
   - The **crimson wireframe** sits at the true Event Horizon radius `r = 1.0 r_s`.
   - The **amber gold rings** sit at the Photon Sphere `r = 1.5 r_s`.
   - Any light ray with impact parameter `b < (3√3 / 2) r_s ≈ 2.598 r_s` is bent inward and captured by the photon sphere into the horizon. Because of this gravitational lensing magnification, the dark visual shadow appears **`~2.60×` wider** than the red `1.0 r_s` Event Horizon wireframe — nearly filling the **orange `3.0 r_s` ISCO ring** for a non-spinning black hole like Gaia BH1.
2. **Neutron Stars (RX J1856.5-3754):**
   - Even at real `c` (`R_crust ≈ 2.78 r_s`), gravitational light bending makes more than a full hemisphere (`> 210°`) of the crust visible at once, making the apparent visual disk noticeably wider than the cyan `11.5 km` coordinate crust wireframe.
   - Lowering `c` shrinks `R_crust / r_s` toward `1.0`, amplifying gravitational lensing up to `~2.6×` before the star collapses into a black hole when `r_s >= R_crust`.
3. **Relativistic Aberration (`F4`):**
   - At high speeds (`v` approaching `c`), visual rays are Lorentz-aberrated while debug wireframes remain anchored to instantaneous coordinate positions. Disable aberration (`F4`) or come to rest relative to the target (`X`) when comparing wireframe alignment against solid terrain.
