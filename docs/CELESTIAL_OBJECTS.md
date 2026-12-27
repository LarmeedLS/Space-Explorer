# Celestial Objects Catalog

Space-Explorer models a 1:1 astronomical-scale Solar System embedded in a 3D Milky Way starfield extending out to the Galactic Center (`26,670 ly`). All **47 navigable targets** (planets, moons, dwarf planets, stars, compact objects, and Station Alpha) use real-world J2000 orbital ephemerides, physical radii, masses, axial tilts, rotation periods, and surface thermal profiles.

## 1. Solar System Stars & Orbital Landmarks

| Object | Classification | Physical Radius | Notes |
| :--- | :--- | :--- | :--- |
| **Sol** | G2V Main-Sequence Star | `696,340 km` | `5,778 K` effective temperature, limb darkening, animated solar granulation, corona glow, and dynamic eclipse shadow casting onto planets, moons, rings, and the player ship. |
| **Station Alpha** | Orbital Hub & Slalom Park | `80 m` | Legacy demo sector hub placed in low Terra orbit with 15 neon slalom gates, runway beacons, and negligible gravity (`450 tonnes`). |

## 2. Inner Solar System (Terrestrial Planets & Moons)

| Object | Parent | Classification | Highlights |
| :--- | :--- | :--- | :--- |
| **Mercury** | Sol | Cratered Terrestrial | Includes **1PN General Relativity perihelion precession** (`+43″/century`) on its eccentric orbit (`e = 0.2056`). |
| **Venus** | Sol | Dense Atmosphere Terrestrial | Thick multi-scattering atmosphere LUT, retrograde rotation, and hot thermal surface profile. |
| **Terra** | Sol | Habitable Ocean Terrestrial | Real-time UTC day/night rotation, axial tilt (`23.44°`) seasons, Bruneton/Hillaire atmospheric scattering, dusk/dawn city lights, regional land/ocean/mountain surface temperature model, oblate `$J_2$` gravity, and dynamic clouds. |
| **Luna** | Terra | Tidally Locked Major Moon | Real J2000 lunar phase and tidal lock (near side faces Terra); casts real solar eclipses on Terra. |
| **Mars** | Sol | Desert Terrestrial Planet | Thin dusty red atmosphere LUT, oblate `$J_2$` gravity, and real-scale orbital geometry. |
| **Phobos** | Mars | Irregular Martian Inner Moon | True 3D glTF terrain mesh (`IrregularSurfaceGrid` heightmap) with exact crater/ridge collision and triaxial gravity harmonics. |
| **Deimos** | Mars | Irregular Martian Outer Moon | True 3D glTF terrain mesh (`IrregularSurfaceGrid` heightmap) and triaxial gravity harmonics. |

## 3. Asteroid Belt & Gas Giants

| Object | Parent | Classification | Highlights |
| :--- | :--- | :--- | :--- |
| **Ceres** | Sol | Asteroid Belt Dwarf Planet | Largest body in the main asteroid belt (`2.77 AU`). |
| **Jupiter** | Sol | Gas Giant (Jovian Primary) | Strong oblate `$J_2$` gravity (`1.47 × 10⁻²`), rapid ~9.9 h rotation, and 4 Galilean moons in Laplace orbital resonance. |
| **Io** | Jupiter | Volcanic Galilean Moon | Innermost Galilean moon (`1:2:4` Laplace resonance with Europa & Ganymede). |
| **Europa** | Jupiter | Subsurface Ocean Moon | Fractured water-ice crust in resonant Jovian orbit. |
| **Ganymede** | Jupiter | Magnetic Giant Moon | Largest moon in the Solar System. |
| **Callisto** | Jupiter | Ancient Cratered Moon | Outermost Galilean moon. |
| **Saturn** | Sol | Ringed Gas Giant | Strong oblate `$J_2$` gravity (`1.63 × 10⁻²`), analytical planetary ring system with **Cassini Division**, and real-time ring shadow projection onto Saturn and the ship. |
| **Mimas** | Saturn | Cratered Icy Moon | Features Herschel impact basin. |
| **Methone** | Saturn | Triaxial Albedo Egg Moon | Analytic triaxial ellipsoid (`1.94 × 1.25 × 1.30 km`) with non-spherical `$J_2`/`C_{22}`$ gravity harmonics. |
| **Enceladus** | Saturn | Cryovolcanic Ocean Moon | Bright icy shell with south-polar tiger stripes. |
| **Dione** | Saturn | Fractured Ice Chasm Moon | Mid-sized icy Saturnian moon. |
| **Rhea** | Saturn | Cratered Ice Giant Moon | Second-largest moon of Saturn. |
| **Titan** | Saturn | Dense Atmosphere Moon | Thick orange-amber nitrogen/methane atmosphere LUT. |
| **Iapetus** | Saturn | Two-Tone Yin-Yang Moon | High-contrast dark/bright hemispheres and equatorial ridge. |

## 4. Ice Giants & Outer Moons

| Object | Parent | Classification | Highlights |
| :--- | :--- | :--- | :--- |
| **Uranus** | Sol | Tilted Ice Giant | Extreme `97.8°` axial tilt, cyan-methane atmosphere LUT, and oblate `$J_2$` gravity. |
| **Miranda, Ariel, Umbriel, Titania, Oberon** | Uranus | Major Uranian Ice Moons | Five classical moons orbiting in Uranus's tilted equatorial plane. |
| **Neptune** | Sol | Deep Azure Ice Giant | Deep blue Rayleigh/methane atmosphere LUT and oblate `$J_2$` gravity. |
| **Proteus** | Neptune | Irregular Dark Inner Moon | Triaxial ellipsoid shape (`212 × 195 × 198 km`). |
| **Triton** | Neptune | Captured Retrograde Moon | Large nitrogen-ice moon on an inclined **retrograde** orbit. |
| **Nereid** | Neptune | Eccentric Outer Moon | Highly eccentric outer Neptunian orbit (`e ≈ 0.75`). |

## 5. Kuiper Belt, Scattered Disc & Trans-Neptunian Objects

| Object | Classification | Highlights |
| :--- | :--- | :--- |
| **Pluto & Charon** | Binary Dwarf Planet System | Eccentric, inclined Kuiper Belt orbit with Charon as Pluto's massive binary companion. |
| **Haumea** | Ringed Triaxial Dwarf Planet | Rapidly spinning (~3.9 h) triaxial egg (`1,161 × 513 × 852 km`), triaxial `$J_2`/`C_{22}`$ gravity harmonics, and a real icy equatorial ring. |
| **Makemake** | Kuiper Belt Dwarf Planet | Bright classical Kuiper Belt dwarf planet. |
| **Eris** | Scattered Disc Dwarf Planet | Massive, high-inclination scattered-disc dwarf planet. |
| **Gonggong** | Scattered Disc Dwarf Planet | Reddish distant scattered-disc dwarf planet. |
| **Sedna** | Detached TNO Dwarf Planet | Extremely elongated detached orbit reaching hundreds of AU. |
| **Farfarout** | Extreme TNO | One of the most distant known Solar System objects (`~132 AU`). |
| **Planet Nine** | Hypothetical Outer Ice Giant | Distant eccentric ice giant included as a long-range relativistic test target. |

## 6. Interstellar Compact Objects & Galactic Center

All interstellar landmarks are placed at their real **ICRS J2000** right ascension, declination, and parallax distance in 3D space:

| Object | Distance | Mass & Scale | Highlights |
| :--- | :--- | :--- | :--- |
| **RX J1856.5-3754** | `401.2 ly` (Corona Australis) | `1.40 M☉`, `R = 11.5 km`, `r_s = 4.13 km`, `P = 7.055 s` | Closest confirmed isolated neutron star. Strong gravitational light bending exposes `>210°` of its `700,000 K` crust at once; subtle magnetic polar beams; collapses dynamically into a black hole if custom `c` is lowered until `r_s >= R`. |
| **Gaia BH1** | `1,558 ly` (Ophiuchus) | `9.62 M☉`, `r_s = 28.41 km`, shadow `73.8 km` | Closest confirmed stellar-mass black hole (dormant, no accretion disk). Pure dark shadow, crisp Einstein lensing ring, photon ring, tidal gravity, and smooth Event Horizon crossing. |
| **Sagittarius A\*** | `26,670 ly` (Galactic Center) | `4.297 × 10⁶ M☉`, `r_s = 12.69M km`, `a* = 0.90` | Supermassive Kerr black hole with a warm golden-amber 3D ADAF accretion torus, asymmetric D-shaped spinning shadow, relativistic Doppler beaming across the disk, Lense-Thirring frame dragging, and a surrounding 4,000-star Nuclear Star Cluster. |
| **Star S2 (S0-2)** | Orbiting Sgr A\* (`a = 970 AU`, `e = 0.885`) | `14 M☉`, `7.0 R☉`, `28,500 K` | Real-epoch GRAVITY (2018/2020) B-type star reaching `~2.55% c` at pericenter with **1PN GR rosette precession** (`+13′/orbit`). Gravitationally lensed into Einstein arcs when passing behind Sgr A\*. |
| **Star S4714** | Orbiting Sgr A\* (`a = 852 AU`, `e = 0.985`) | `2.0 M☉`, `2.0 R☉`, `10,500 K` | Extreme-eccentricity S-star plunging to `~12.8 AU` from Sgr A\* at **`~8.12% c`** (`~24,350 km/s`) with `+1.81°/orbit` 1PN GR precession. |

## 7. Background Universe & Sky Systems

- **Unified 3D Milky Way Star Catalog (24,000 stars):** Real Hipparcos / HYG / Gliese stars plus 3D spiral-arm and Galactic Bulge populations, exhibiting true **3D interstellar parallax** and inverse-square brightness changes as you travel across the galaxy.
- **Nuclear Star Cluster:** 4,000 dense central stars orbiting near Sagittarius A\*, individually lensed by the black hole's Kerr metric.
- **3D Constellations (`U`):** Real catalog constellation stick figures that distort naturally in 3D as you leave the Solar System.
- **Continuous Cosmic Sky:** Multi-band Milky Way starlight, `20 K` outer interstellar dust warming to `48 K` in the Galactic Center CMZ, `2.725 K` Cosmic Microwave Background (CMB), and `0.08 K` synchrotron radio background — all shifting seamlessly into visible wavelengths at ultra-relativistic Lorentz factors.
