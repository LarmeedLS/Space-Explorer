# Physics & Relativity Guide

Space-Explorer integrates Special Relativity (SR), General Relativity (GR), celestial mechanics, and physical optics in real time. This document summarizes the core physics concepts simulated in the engine and displayed on the cockpit HUD.

---

## 1. Special Relativity (SR)

### Velocity Ratio ($\beta$), Rapidity ($\zeta$), and Lorentz Factor ($\gamma$)
- **$\beta = v / c$:** Your speed as a fraction of the speed of light ($c = 299{,}792{,}458\text{ m/s}$, or your custom $c$ adjusted via `O` / `P`).
- **Rapidity ($\vec{\zeta}$):** Instead of clamping velocity at $c$, the engine integrates 3D **rapidity**, where $\beta = \tanh(\zeta)$ and $\gamma = \cosh(\zeta)$. This guarantees your ship can never exceed $c$ even at extreme acceleration ($\gamma > 10^6$) and avoids floating-point precision loss when $1 - \beta < 10^{-12}$.
- **Lorentz Factor ($\gamma$):**
  $$\gamma = \frac{1}{\sqrt{1 - \beta^2}} = \cosh(\zeta)$$
  At rest, $\gamma = 1$. At $0.866c$, $\gamma = 2$. At $0.9999c$, $\gamma \approx 70.7$.
- **Exact 3D Relativistic Velocity Addition:** Relative speeds between your ship and moving targets (planets, moons, S-stars) use the exact 3D Lorentz boost composition formula rather than Newtonian subtraction, so no relative speed ever exceeds $c$.

### Time Dilation (Ship Proper Time $\tau$ vs. Universe Coordinate Time $t$)
- **Ship Clock ($\tau$):** Proper time experienced aboard your shuttle.
- **Universe Clock ($t$):** Coordinate time elapsed in the external rest frame (used to advance planetary orbits and the simulated UTC calendar).
- The two clocks relate via $dt = \gamma_{\text{total}}\,d\tau$, combining both Special Relativistic speed dilation ($\gamma_{\text{SR}}$) and General Relativistic gravitational dilation ($\gamma_{\text{GR}}$). Accelerating to high $\gamma$ lets you cross thousands of light-years in minutes of ship time while millennia pass in the universe.

### Relativistic Aberration (`F4`)
When moving at relativistic speeds, incoming light rays bunch toward your direction of travel:
$$\cos\theta_{\text{obs}} = \frac{\cos\theta_{\text{rest}} + \beta}{1 + \beta\cos\theta_{\text{rest}}}$$
- Objects ahead appear squeezed into a smaller forward cone (the **searchlight cone** shown on the top-right HUD gauge) and look **further away / smaller** while you accelerate toward them.
- Objects to your side and even behind you swing forward into your field of view.
- At rest relative to a target (`X`), aberration relative to that target vanishes.

### Relativistic Doppler Shift & Headlight Beaming (`F5`)
Incoming photon frequencies shift by the exact relativistic Doppler factor:
$$D = \frac{f_{\text{obs}}}{f_{\text{emit}}} = \frac{1}{\gamma(1 - \vec{\beta}\cdot\hat{n}_{\text{obs}})}$$
- **Blueshift ($D > 1$, looking forward):** Light shifts toward higher frequencies (red → yellow → white → blue-violet → ultraviolet). Stars normally glowing in infrared brighten into visible light, while hot stars eventually shift past violet into UV and dim visually.
- **Redshift ($D < 1$, looking backward):** Light shifts toward lower frequencies (blue → white → orange → deep red → invisible infrared).
- **CIE 1931 Planckian Blackbody Rendering:** Rather than applying a fake tint, stars, planetary thermal emission, reflected sunlight, and cosmic backgrounds are evaluated against a precomputed CIE 1931 spectral blackbody LUT across $300\text{ K}$–$200{,}000\text{ K}$.
- **Relativistic Headlight Beaming:** Photon arrival rate and energy intensify forward radiation by $D^3$ (specific intensity $I_\nu / \nu^3$ invariance), while attenuating trailing radiation.
- **Shifted Cosmic Backgrounds:**
  - **Interstellar Dust (`20 K`–`48 K`):** Becomes visibly glowing warm-orange/beige ahead around $\gamma \gtrsim 12$.
  - **Cosmic Microwave Background (`2.725 K`):** Blueshifts into a visible forward thermal disk around $\gamma \gtrsim 180$, then narrows into an intense UV/X-ray pinpoint at higher $\gamma$.
  - **Galactic Synchrotron Radio (`0.08 K`):** Blueshifts into visible light at ultra-relativistic $\gamma \gtrsim 6{,}000$.

### Lorentz Contraction, Retarded Time & Terrell–Penrose Rotation
- Solid planets, moons, and ellipsoids are rendered via per-pixel raytracing in their rest frame using **exact Lorentz contraction** along the relative velocity axis and **retarded light-travel time** ($t_{\text{ret}} = t - r/c$).
- Because light from the far side of a fast-moving object left earlier than light from the near side, fast flybys exhibit authentic **Terrell–Penrose apparent rotation** (you see around the side/back of a sphere or irregular moon as you zip past it, while spheres maintain a circular silhouette!).

---

## 2. General Relativity (GR)

### Schwarzschild Radius ($r_s$) & Event Horizon
Every gravitating mass $M$ defines a Schwarzschild radius:
$$r_s = \frac{2GM}{c^2}$$
- For **Gaia BH1** ($9.62\,M_\odot$), $r_s \approx 28.41\text{ km}$.
- For **Sagittarius A\*** ($4.30 \times 10^6\,M_\odot$), $r_s \approx 12.69\text{ million km}$.
- For **RX J1856.5-3754** ($1.40\,M_\odot$), $r_s \approx 4.13\text{ km}$ — smaller than its $11.5\text{ km}$ solid crust at real $c$. Lowering $c$ with `O` expands $r_s \propto 1/c^2$; once $r_s \ge 11.5\text{ km}$, the neutron star dynamically collapses into a black hole!

### Gravitational Time Dilation & Gravitational Redshift
Deep inside a gravity well outside a horizon ($r > r_s$), static clocks tick slower by:
$$\gamma_{\text{GR}} = \frac{1}{\sqrt{1 - r_s / r}}$$
Photons climbing out of the gravity well lose energy (gravitational redshift), while photons falling in gain energy (gravitational blueshift), multiplying directly into the Doppler factor.

### Curved Null Geodesics, Photon Sphere & the $2.60\,r_s$ Shadow
Near Black Holes and Neutron Stars, a unified GPU curved-sky pass integrates 4th-order Runge–Kutta (RK4) null geodesics directly through the curved spacetime metric:
- **Photon Sphere ($r = 1.5\,r_s$):** Unstable circular orbit for light. Rays grazing it can wrap partially or fully around the black hole, forming bright **photon rings** and secondary lensed images of the accretion disk and background stars (including **Star S2** and **Star S4714**).
- **Apparent Shadow ($b_{\text{crit}} = \frac{3\sqrt{3}}{2}\,r_s \approx 2.598\,r_s$):** Because inward light bending captures any ray approaching closer than $2.598\,r_s$, a black hole's visual shadow looks **~2.6× wider** than its true `1.0 r_s` Event Horizon (visible directly when enabling `[F10]` collision wireframes).
- **Kerr Spin ($a^*$):** Spinning black holes like Sagittarius A\* ($a^* = 0.90$) exhibit an asymmetric D-shaped shadow, a tighter prograde ISCO ($\approx 1.16\,r_s$ vs. $3.0\,r_s$ for non-spinning), and Doppler-brightened approaching accretion plasma.

### Gullstrand–Painlevé Horizon Crossing
Standard Schwarzschild coordinates blow up at $r = r_s$. Inside $r < 100\,r_s$, Space-Explorer smoothly transitions ship motion and camera rays into **Gullstrand–Painlevé ("river model")** horizon-penetrating coordinates:
- Space flows inward at the local escape speed $v_{\text{river}} = c\sqrt{r_s / r}$ (reaching $c$ at $r = r_s$ and exceeding $c$ inside).
- You can smoothly fall **across the Event Horizon** ($r \le r_s$) with finite proper time, continuous curved-sky optics, and no artificial bounce — until infall terminates at the inner numerical tidal limit (`0.08 r_s`).

### Frame Dragging, Precession & Tidal Forces
- **Lense–Thirring Frame Dragging (`LT:`):** A spinning compact object drags local inertial frames around its spin axis, swirling infalling trajectories and orbits prograde.
- **Schiff Gyroscopic Precession (`GYRO:`):** Combines de Sitter geodetic precession and Lense–Thirring spin-orbit precession to slowly twist your ship's inertial gyroscope near massive/spinning bodies (even with SAS enabled).
- **Tidal Acceleration (`TIDAL:`):** Radial stretching / lateral compression gradient $\propto GM / r^3$ displayed on the HUD near compact objects.
- **1PN Pericenter Precession:** Relativistic orbital precession $\Delta\omega = \frac{6\pi GM}{c^2 a (1 - e^2)}$ per orbit is applied to **Mercury**, **Star S2**, and **Star S4714**.

---

## 3. Celestial Mechanics, Atmospheres & Precision

- **Keplerian & Symplectic Leapfrog Integration:** All planets and moons follow real J2000 Keplerian elements (solved with 3rd-order Halley iteration for extreme eccentricities up to $e = 0.985$). Ship gravity uses adaptive symplectic Leapfrog substepping (up to 2,048 substeps/frame) so tight orbits remain stable even at `1000×` fast-forward.
- **Non-Spherical Gravity Harmonics ($J_2$ & $C_{22}$):** Oblate planets (Terra, Mars, Jupiter, Saturn, Uranus, Neptune) include zonal $J_2$ quadrupole gravity, while triaxial bodies (Haumea, Methone, Phobos, Deimos) include sectorial $C_{22}$ triaxial gravity.
- **Physical Atmospheres:** Six worlds (Terra, Venus, Mars, Titan, Uranus, Neptune) use precomputed multi-scattering **Bruneton/Hillaire atmospheric LUTs** (transmittance, Rayleigh + Mie scattering, sunset reddening, twilight sky fade).
- **106-Bit Floating-Origin Coordinates:** Ship and body positions use Knuth `TwoSum` compensated double-double precision (`f64 + f64` residual), preserving sub-millimeter collision and orbit stability even at Sagittarius A\* (`26,670 ly ≈ 2.52 × 10²⁰ m` from Sol, where standard `f64` precision alone degrades to `~56 km`).
