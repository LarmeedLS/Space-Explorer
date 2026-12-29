use bevy::math::DVec3;
use bevy::prelude::*;
use crate::coords::UniversalPosition;
use crate::relativity::REAL_C;

use super::{
    AtmosphereShellMaterial, AtmosphereUniformData, AxialRotation, AxialRotationState,
    BodyTextureStreamable, BodyVelocity, CelestialBody, CelestialMaterialAssets,
    CelestialModelMaterialConfigured, CelestialModelScene, EarthCloudLayer, EarthCloudsMaterial,
    EarthCloudsUniformData, EarthSurfaceBody, EarthSurfaceMaterial, EarthSurfaceUniformData,
    EarthVolumetricAtmosphere, EllipsoidRadii, GravityHarmonics, IrregularSurfaceGrid, KeplerOrbit, NavTarget,
    PlanetLodTier, PlanetRaytraceUniformData, PlanetRingUniformData, PlanetaryAtmosphere,
    PlanetaryRing, PrimaryStar, RayTracedCelestialBody, RelativisticOpticsBody,
    RelativisticPlanetMaterial, RelativisticRingMaterial, SatelliteOrbit, SolarCorona,
    SolarCoronaMaterial, SolarCoronaUniformData, SolarPhotosphereMaterial, SolarUniformData,
    UniverseEntity, SOLAR_CORONA_SCALE,
    resolve_planet_texture_path, sol_corona_visor_base_hdr, sol_visor_base_hdr,
    CanopyVisorMode,
};

/// Configures materials, exact surface collision heightmaps, and software SAH BVH2
/// ray-tracing storage buffers on loaded 3D celestial models (such as NASA's Phobos & Deimos `.glb`):
/// - Builds a 256x128 `IrregularSurfaceGrid` from the actual mesh triangles and binds it to the parent body's
///   `EllipsoidRadii` so ship collision & landing skids touch real crater floors and ridges flush
/// - Builds a flat Jacco Bikker SAH BVH2 (`MeshBvh`), uploads nodes & precomputed Möller–Trumbore
///   triangles to GPU `ShaderStorageBuffer`s (~3.7 MB VRAM, zero RTX required), attaches a 320-triangle
///   Penrose bounding proxy with `BvhMeshRaytraceMaterial` to the parent body, and hides the legacy
///   rasterized child mesh so Phobos & Deimos render with full per-pixel relativistic ray-tracing,
///   crater self-shadowing, CIE 1931 spectral Doppler, and D² ship spotlights.
pub fn configure_celestial_model_materials_system(
    mut commands: Commands,
    model_roots: Query<(Entity, &CelestialModelScene, Option<&Parent>)>,
    children_query: Query<&Children>,
    unconfigured_meshes: Query<
        (Entity, &MeshMaterial3d<StandardMaterial>, Option<&Mesh3d>),
        Without<CelestialModelMaterialConfigured>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    mut bvh_materials: Option<ResMut<Assets<crate::bvh::BvhMeshRaytraceMaterial>>>,
    mut storage_buffers: Option<ResMut<Assets<bevy::render::storage::ShaderStorageBuffer>>>,
    mut ellipsoids: Query<&mut EllipsoidRadii>,
) {
    for (root, scene_cfg, parent_opt) in model_roots.iter() {
        let mut stack = vec![root];
        while let Some(entity) = stack.pop() {
            if let Ok(children) = children_query.get(entity) {
                for &child in children.iter() {
                    stack.push(child);
                }
            }

            if let Ok((mesh_entity, mat_handle, mesh3d_opt)) = unconfigured_meshes.get(entity) {
                let mut extracted_tex: Option<Handle<Image>> = None;
                if let Some(mat) = materials.get_mut(&mat_handle.0) {
                    extracted_tex = mat.base_color_texture.clone();
                    mat.base_color = Color::LinearRgba(scene_cfg.base_color);
                    mat.metallic = 0.02;
                    mat.perceptual_roughness = 0.94;
                    mat.reflectance = 0.12;
                    mat.emissive = LinearRgba::BLACK;
                }

                let mut built_bvh_raytraced = false;
                if let (Some(parent), Some(mesh3d), Some(ref mut mesh_assets)) =
                    (parent_opt, mesh3d_opt, meshes.as_mut())
                {
                    let parent_ent = parent.get();
                    if let Some(mesh_cloned) = mesh_assets.get(&mesh3d.0).cloned() {
                        if let Ok(mut ellipsoid) = ellipsoids.get_mut(parent_ent) {
                            if ellipsoid.surface_grid.is_none() {
                                if let Some(grid) = IrregularSurfaceGrid::from_mesh(
                                    &mesh_cloned,
                                    scene_cfg.unit_scale_m,
                                ) {
                                    ellipsoid.surface_grid = Some(std::sync::Arc::new(grid));
                                }
                            }
                        }

                        // Build flat SAH BVH2 on CPU and attach GPU software-BVH ray-tracer.
                        if let (Some(ref mut bvh_mats), Some(ref mut bufs)) =
                            (bvh_materials.as_mut(), storage_buffers.as_mut())
                        {
                            if let Some(bvh) =
                                crate::bvh::MeshBvh::from_bevy_mesh(&mesh_cloned, scene_cfg.unit_scale_m)
                            {
                                let tri_count = bvh.tris.len();
                                let node_count = bvh.nodes.len();
                                let bound_r = bvh.bounding_radius_m;
                                let max_d = bvh.max_depth;
                                info!(
                                    "[BVH] Built flat SAH BVH2 for irregular celestial mesh: {} tris, {} nodes, depth {}, r_bound={:.1} m",
                                    tri_count, node_count, max_d, bound_r
                                );
                                let nodes_handle = bufs.add(
                                    bevy::render::storage::ShaderStorageBuffer::from(
                                        bvh.nodes.clone(),
                                    ),
                                );
                                let tris_handle = bufs.add(
                                    bevy::render::storage::ShaderStorageBuffer::from(
                                        bvh.tris.clone(),
                                    ),
                                );
                                // Retain the CPU BVH on `EllipsoidRadii` (~3.7 MB RAM per moon) so solar
                                // eclipse occlusion matches the rendered 3D craters to sub-meter precision.
                                if let Ok(mut ellipsoid) = ellipsoids.get_mut(parent_ent) {
                                    ellipsoid.mesh_bvh = Some(std::sync::Arc::new(bvh));
                                }
                                let has_texture = extracted_tex.is_some();
                                let albedo_texture = extracted_tex.unwrap_or_default();
                                let bvh_mat = bvh_mats.add(crate::bvh::BvhMeshRaytraceMaterial {
                                    uniform_data: crate::bvh::BvhRaytraceUniformData {
                                        sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
                                        base_color_and_roughness: Vec4::new(
                                            scene_cfg.base_color.red,
                                            scene_cfg.base_color.green,
                                            scene_cfg.base_color.blue,
                                            0.92,
                                        ),
                                        inv_rot_quat: Vec4::W,
                                        rot_quat: Vec4::W,
                                        doppler_params: Vec4::new(
                                            1.0,
                                            scene_cfg.rest_temperature_k,
                                            1.0,
                                            0.0045,
                                        ),
                                        retarded_and_flags: Vec4::new(
                                            0.0,
                                            0.0,
                                            if has_texture { 1.0 } else { 0.0 },
                                            0.82,
                                        ),
                                        ..default()
                                    },
                                    bvh_nodes: nodes_handle,
                                    bvh_tris: tris_handle,
                                    albedo_texture,
                                });
                                let proxy_mesh = generate_raytrace_proxy_mesh(mesh_assets);
                                commands.entity(parent_ent).insert((
                                    Mesh3d(proxy_mesh),
                                    MeshMaterial3d(bvh_mat),
                                    crate::bvh::RayTracedBvhBody {
                                        bounding_radius_m: bound_r,
                                        tri_count,
                                        node_count,
                                        has_texture,
                                    },
                                    RayTracedCelestialBody {
                                        envelope_multiplier: 1.05,
                                    },
                                    RelativisticOpticsBody {
                                        base_color: scene_cfg.base_color,
                                        base_emissive: LinearRgba::BLACK,
                                        is_emissive_star: false,
                                        rest_temperature_k: scene_cfg.rest_temperature_k,
                                    },
                                ));
                                // Hide raw rasterized glTF mesh now that the BVH ray-tracer renders it.
                                commands.entity(mesh_entity).insert(Visibility::Hidden);
                                built_bvh_raytraced = true;
                            }
                        }
                    }
                }

                if built_bvh_raytraced {
                    commands
                        .entity(mesh_entity)
                        .insert(CelestialModelMaterialConfigured);
                } else {
                    commands.entity(mesh_entity).insert((
                        CelestialModelMaterialConfigured,
                        RelativisticOpticsBody {
                            base_color: scene_cfg.base_color,
                            base_emissive: LinearRgba::BLACK,
                            is_emissive_star: false,
                            rest_temperature_k: scene_cfg.rest_temperature_k,
                        },
                    ));
                }
            }
        }
    }
}

/// Creates an equirectangular UV sphere mesh properly oriented so that:
/// - North pole is at +Y
/// - South pole is at -Y
/// - Equator is in the XZ plane
/// (Bevy's raw uv sphere has North pole at +Z; rotating by -90 deg around X aligns +Z to +Y)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn generate_planet_sphere_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let mut mesh = Sphere::new(1.0).mesh().uv(
        crate::coords::UV_SPHERE_SUBDIVISIONS as u32,
        crate::coords::UV_SPHERE_SUBDIVISIONS as u32,
    );
    let rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);

    if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ref mut positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for pos in positions.iter_mut() {
            let v = rot * Vec3::from_array(*pos);
            *pos = v.to_array();
        }
    }
    if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ref mut normals)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    {
        for norm in normals.iter_mut() {
            let v = rot * Vec3::from_array(*norm);
            *norm = v.to_array();
        }
    }
    meshes.add(mesh)
}

/// Generates a lightweight 320-triangle circumscribed icosphere proxy cage for per-pixel
/// relativistic ray-traced celestial bodies (Sol, Terra, planets, moons, rings, atmospheres).
/// - Radius `1.035` ensures every flat triangle face sits strictly outside the unit sphere
///   (`inradius = 1.035 * cos(9.5 deg) = 1.020 > 1.0`) so ZERO silhouette pixels are ever clipped.
/// - Replaces the legacy 512x512 UV sphere (524,288 triangles per body = 25M triangles/frame)
///   with 320 triangles per body (15,040 triangles across the entire Solar System — a 1,638x
///   reduction in geometry & GPU 2x2 quad-helper overshading with 100% identical ray-traced visuals).
pub(crate) fn generate_raytrace_proxy_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let mesh = Sphere::new(1.035)
        .mesh()
        .ico(2)
        .expect("level-2 icosphere proxy must build");
    meshes.add(mesh)
}

/// Helper loading a planetary texture with horizontal Repeat wrapping (seamless longitudinal UV scroll for clouds)
fn load_repeating_planet_texture(asset_server: &Res<AssetServer>, path: &str) -> Handle<Image> {
    asset_server.load_with_settings(
        path.to_string(),
        |settings: &mut bevy::image::ImageLoaderSettings| {
            settings.sampler = bevy::image::ImageSampler::Descriptor(
                bevy::image::ImageSamplerDescriptor {
                    address_mode_u: bevy::image::ImageAddressMode::Repeat,
                    address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
                    mag_filter: bevy::image::ImageFilterMode::Linear,
                    min_filter: bevy::image::ImageFilterMode::Linear,
                    mipmap_filter: bevy::image::ImageFilterMode::Linear,
                    ..default()
                },
            );
        },
    )
}

/// Helper loading a linear non-color data map (such as `earth_surface.ktx2` packed normals + ocean mask)
/// with `is_srgb = false` so hardware sRGB decoding never distorts flat normal `(0.5, 0.5)` into `(0.21, 0.21)`.
fn load_linear_planet_texture(asset_server: &Res<AssetServer>, path: &str) -> Handle<Image> {
    asset_server.load_with_settings(
        path.to_string(),
        |settings: &mut bevy::image::ImageLoaderSettings| {
            settings.is_srgb = false;
            settings.sampler = bevy::image::ImageSampler::Descriptor(
                bevy::image::ImageSamplerDescriptor {
                    address_mode_u: bevy::image::ImageAddressMode::Repeat,
                    address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
                    mag_filter: bevy::image::ImageFilterMode::Linear,
                    min_filter: bevy::image::ImageFilterMode::Linear,
                    mipmap_filter: bevy::image::ImageFilterMode::Linear,
                    ..default()
                },
            );
        },
    )
}

/// Returns the starting spawn coordinates, orientation, and orbital velocity for the player's shuttle
/// in 1:1 Solar System mode at a specific J2000 ephemeris epoch (`j2000_days`):
/// - In circular orbit around Terra at 3,500 km altitude (orbital radius 9,871 km).
/// - Placed near Terra's dawn/dusk terminator so Terra is framed in the forward-right canopy (showing
///   both the sunlit side and live night-side city lights) and Sol's radiant glow is in the forward-left.
/// - Possesses Terra's exact heliocentric orbital velocity at `j2000_days` plus circular orbital velocity around Terra.
pub fn realistic_earth_orbital_spawn_from_earth_state(
    earth_pos: DVec3,
    v_earth_sol: DVec3,
) -> (DVec3, Quat, DVec3) {
    let earth_radius = 6_371_000.0;
    let orbit_radius = earth_radius + 3_500_000.0; // 9,871 km orbital radius

    // Build a Terra-local heliocentric frame that rotates around Sol with Terra across all seasons:
    // sun_dir = toward Sol, up = Ecliptic North (+Y), side = up × sun_dir (tangent in ecliptic plane)
    let sun_dir = (-earth_pos).normalize();
    let up = DVec3::Y;
    let side = up.cross(sun_dir).normalize();

    // Relative offset from Terra center to shuttle:
    // Placed in the sunward/terminator quadrant so Terra sits on the forward-right and Sol on the forward-left
    let r_dir = (-0.35 * sun_dir + 0.18 * up - 0.92 * side).normalize();
    let spawn_pos = earth_pos + r_dir * orbit_radius;

    // Forward direction: angled forward-left (~35° towards Sol, leaving Terra on the right)
    let forward = (0.82 * sun_dir + 0.04 * up + 0.57 * side).normalize();
    let forward_f32 = forward.as_vec3();
    let right = forward_f32.cross(Vec3::Y).normalize();
    let up_cam = right.cross(forward_f32).normalize();
    let spawn_rot = Quat::from_mat3(&Mat3::from_cols(right, up_cam, -forward_f32)).normalize();

    // Circular orbital speed around Terra: v_circ = sqrt(G * M / r)
    let earth_mass = 5.9722e24;
    let g = crate::relativity::GRAVITATIONAL_CONSTANT;
    let v_circ = (g * earth_mass / orbit_radius).sqrt(); // ~6,354.5 m/s

    // Tangent orbital velocity perpendicular to r_dir
    let tangent_dir = (forward - r_dir * forward.dot(r_dir)).normalize();
    let v_orbit_earth = tangent_dir * v_circ;

    let total_velocity = v_earth_sol + v_orbit_earth;

    (spawn_pos, spawn_rot, total_velocity)
}

pub fn realistic_earth_orbital_spawn_at_epoch(j2000_days: f64) -> (DVec3, Quat, DVec3) {
    let terra_orbit = crate::ephemeris::TERRA_JPL.to_kepler_orbit(None, j2000_days);
    let (earth_pos, v_earth_sol) = terra_orbit.evaluate_state_at_time(0.0);
    realistic_earth_orbital_spawn_from_earth_state(earth_pos, v_earth_sol)
}

/// Evaluates Terra's orbital spawn at `startup_j2000_days` advanced by `offset_secs`, matching Terra's
/// live `KeplerOrbit` component to 0.000 mm after a real-time `[Shift+R]` respawn.
pub fn realistic_earth_orbital_spawn_at_epoch_with_offset(
    startup_j2000_days: f64,
    offset_secs: f64,
) -> (DVec3, Quat, DVec3) {
    let terra_orbit = crate::ephemeris::TERRA_JPL.to_kepler_orbit(None, startup_j2000_days);
    let (earth_pos, v_earth_sol) = terra_orbit.evaluate_state_at_time(offset_secs);
    realistic_earth_orbital_spawn_from_earth_state(earth_pos, v_earth_sol)
}

/// Convenience wrapper evaluating Terra's orbital spawn at the current real-world UTC epoch.
pub fn realistic_earth_orbital_spawn() -> (DVec3, Quat, DVec3) {
    let epoch = crate::ephemeris::RealTimeEpoch::now();
    realistic_earth_orbital_spawn_at_epoch(epoch.j2000_days_at_t0)
}

/// Returns the starting spawn coordinates for the player's shuttle in 1:1 Solar System mode
#[allow(dead_code)]
pub fn realistic_earth_orbital_spawn_position() -> DVec3 {
    realistic_earth_orbital_spawn().0
}

/// Helper creating a per-pixel relativistic ray-traced planetary material (`RelativisticPlanetMaterial`)
/// with exact resting roughness, starlight ambient floor, and optional host-planet ring shadow.
pub(crate) fn make_raytraced_planet_mat(
    planet_materials: &mut Assets<RelativisticPlanetMaterial>,
    albedo_texture: Handle<Image>,
    roughness: f32,
    ring_shadow: Option<(f32, f32, f32)>,
) -> Handle<RelativisticPlanetMaterial> {
    planet_materials.add(RelativisticPlanetMaterial {
        uniform_data: PlanetRaytraceUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            base_color_and_roughness: Vec4::new(1.0, 1.0, 1.0, roughness),
            radii_ref_and_inv_scale: Vec4::new(1_000_000.0, 1.0, 1.0, 1.0),
            inv_rot_quat: Vec4::W,
            rot_quat: Vec4::W,
            doppler_params: Vec4::new(1.0, 200.0, 1.0, 0.0045),
            ring_shadow_params: ring_shadow
                .map(|(ri, ro, s)| Vec4::new(ri, ro, s, 0.0))
                .unwrap_or(Vec4::ZERO),
            ..default()
        },
        albedo_texture,
    })
}

/// Spawns the 1:1 Scale Authentic Solar System at the specified J2000 ephemeris epoch (`j2000_days`):
/// Sol, Mercury, Venus, Terra (+ Luna), Mars (+ Phobos/Deimos), Ceres, Jupiter, Saturn (+ Rings),
/// Uranus, Neptune, Pluto (+ Charon), and outer dwarf planets.
pub fn spawn_realistic_solar_system(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    celestial_mats: &mut CelestialMaterialAssets,
    earth_surface_materials: &mut ResMut<Assets<EarthSurfaceMaterial>>,
    earth_clouds_materials: &mut ResMut<Assets<EarthCloudsMaterial>>,
    atmo_luts: &crate::atmosphere::AtmosphereLutBank,
    planck_lut: &crate::relativity::PlanckSpectralLut,
    _star_catalog_gpu: &crate::stars::StarCatalogGpuBuffers,
    asset_server: &Res<AssetServer>,
    mut loading_tracker: Option<&mut crate::ui::StartupLoadingTracker>,
    j2000_days: f64,
) {
    let sphere_mesh = generate_raytrace_proxy_mesh(meshes);

    let sun_path = resolve_planet_texture_path("sun");
    let earth_path = resolve_planet_texture_path("earth_day");
    let earth_night_path = resolve_planet_texture_path("earth_night");
    let earth_clouds_path = resolve_planet_texture_path("earth_clouds");
    let earth_surface_path = resolve_planet_texture_path("earth_surface");
    let moon_path = resolve_planet_texture_path("moon");
    let mars_path = resolve_planet_texture_path("mars");
    let jupiter_path = resolve_planet_texture_path("jupiter");
    let saturn_path = resolve_planet_texture_path("saturn");
    let ring_path = resolve_planet_texture_path("saturn_ring_alpha");
    let mercury_path = resolve_planet_texture_path("mercury");
    let venus_path = resolve_planet_texture_path("venus");
    let uranus_path = resolve_planet_texture_path("uranus");
    let neptune_path = resolve_planet_texture_path("neptune");
    let io_path = resolve_planet_texture_path("io");
    let europa_path = resolve_planet_texture_path("europa");
    let ganymede_path = resolve_planet_texture_path("ganymede");
    let callisto_path = resolve_planet_texture_path("callisto");
    let mimas_path = resolve_planet_texture_path("mimas");
    let methone_path = resolve_planet_texture_path("methone");
    let enceladus_path = resolve_planet_texture_path("enceladus");
    let dione_path = resolve_planet_texture_path("dione");
    let rhea_path = resolve_planet_texture_path("rhea");
    let titan_path = resolve_planet_texture_path("titan");
    let iapetus_path = resolve_planet_texture_path("iapetus");
    let miranda_path = resolve_planet_texture_path("miranda");
    let ariel_path = resolve_planet_texture_path("ariel");
    let umbriel_path = resolve_planet_texture_path("umbriel");
    let titania_path = resolve_planet_texture_path("titania");
    let oberon_path = resolve_planet_texture_path("oberon");
    let proteus_path = resolve_planet_texture_path("proteus");
    let triton_path = resolve_planet_texture_path("triton");
    let nereid_path = resolve_planet_texture_path("nereid");
    let ceres_path = resolve_planet_texture_path("ceres");
    let pluto_path = resolve_planet_texture_path("pluto");
    let charon_path = resolve_planet_texture_path("charon");
    let haumea_path = resolve_planet_texture_path("haumea");
    let makemake_path = resolve_planet_texture_path("makemake");
    let eris_path = resolve_planet_texture_path("eris");
    let gonggong_path = resolve_planet_texture_path("gonggong");
    let sedna_path = resolve_planet_texture_path("sedna");
    let farfarout_path = resolve_planet_texture_path("farfarout");
    let planet9_path = resolve_planet_texture_path("planet9");

    let sun_texture = asset_server.load::<Image>(sun_path.as_ref());
    let earth_texture = asset_server.load(earth_path.as_ref());
    let earth_night_texture = asset_server.load(earth_night_path.as_ref());
    let earth_clouds_texture = load_repeating_planet_texture(asset_server, earth_clouds_path.as_ref());
    let earth_surface_texture = load_linear_planet_texture(asset_server, earth_surface_path.as_ref());
    let moon_texture = asset_server.load(moon_path.as_ref());
    let mars_texture = asset_server.load(mars_path.as_ref());
    let jupiter_texture = asset_server.load(jupiter_path.as_ref());
    let saturn_texture = asset_server.load(saturn_path.as_ref());
    let ring_texture = asset_server.load(ring_path.as_ref());
    let mercury_texture = asset_server.load(mercury_path.as_ref());
    let venus_texture = asset_server.load(venus_path.as_ref());
    let uranus_texture = asset_server.load(uranus_path.as_ref());
    let neptune_texture = asset_server.load(neptune_path.as_ref());
    let io_texture = asset_server.load(io_path.as_ref());
    let europa_texture = asset_server.load(europa_path.as_ref());
    let ganymede_texture = asset_server.load(ganymede_path.as_ref());
    let callisto_texture = asset_server.load(callisto_path.as_ref());
    let mimas_texture = asset_server.load(mimas_path.as_ref());
    let methone_texture = asset_server.load(methone_path.as_ref());
    let enceladus_texture = asset_server.load(enceladus_path.as_ref());
    let dione_texture = asset_server.load(dione_path.as_ref());
    let rhea_texture = asset_server.load(rhea_path.as_ref());
    let titan_texture = asset_server.load(titan_path.as_ref());
    let iapetus_texture = asset_server.load(iapetus_path.as_ref());
    let miranda_texture = asset_server.load(miranda_path.as_ref());
    let ariel_texture = asset_server.load(ariel_path.as_ref());
    let umbriel_texture = asset_server.load(umbriel_path.as_ref());
    let titania_texture = asset_server.load(titania_path.as_ref());
    let oberon_texture = asset_server.load(oberon_path.as_ref());
    let proteus_texture = asset_server.load(proteus_path.as_ref());
    let triton_texture = asset_server.load(triton_path.as_ref());
    let nereid_texture = asset_server.load(nereid_path.as_ref());
    let ceres_texture = asset_server.load(ceres_path.as_ref());
    let pluto_texture = asset_server.load(pluto_path.as_ref());
    let charon_texture = asset_server.load(charon_path.as_ref());
    let haumea_texture = asset_server.load(haumea_path.as_ref());
    let makemake_texture = asset_server.load(makemake_path.as_ref());
    let eris_texture = asset_server.load(eris_path.as_ref());
    let gonggong_texture = asset_server.load(gonggong_path.as_ref());
    let sedna_texture = asset_server.load(sedna_path.as_ref());
    let farfarout_texture = asset_server.load(farfarout_path.as_ref());
    let planet9_texture = asset_server.load(planet9_path.as_ref());

    if let Some(ref mut tracker) = loading_tracker {
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Day Surface Map".to_string(),
            id: earth_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Night City Lights".to_string(),
            id: earth_night_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Global Cloud Deck".to_string(),
            id: earth_clouds_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Terra Topography & Ocean Mask".to_string(),
            id: earth_surface_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Luna (Moon) Near-Side Surface Map".to_string(),
            id: moon_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Sol Photosphere Emissive Map".to_string(),
            id: sun_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Mars Surface Map".to_string(),
            id: mars_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Jupiter Atmospheric Banding Map".to_string(),
            id: jupiter_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Saturn Atmosphere Map".to_string(),
            id: saturn_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Saturn Ring Alpha Map".to_string(),
            id: ring_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Venus Cloud Deck".to_string(),
            id: venus_texture.id().untyped(),
        });
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Mercury Cratered Surface".to_string(),
            id: mercury_texture.id().untyped(),
        });
    }

    // 1. SOL (The Sun) - 696,340 km radius at Barycenter (0, 0, 0)
    let sol_radius = 696_340_000.0;
    let sol_clear_hdr = sol_visor_base_hdr(CanopyVisorMode::Clear);
    let sol_mat = celestial_mats.sun.add(SolarPhotosphereMaterial {
        uniform_data: SolarUniformData {
            hdr_color: Vec4::new(sol_clear_hdr.red, sol_clear_hdr.green, sol_clear_hdr.blue, 0.0),
            sol_radii_and_psf: Vec4::new(sol_radius as f32, 0.00465, 5778.0, 0.0028),
            inv_rot_quat: Vec4::W,
            obs_center_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            ..default()
        },
        photosphere_texture: sun_texture.clone(),
        atmo_transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        planck_lut: planck_lut.image.clone(),
    });

    let corona_clear_hdr = sol_corona_visor_base_hdr(CanopyVisorMode::Clear);
    let sol_corona_mat = celestial_mats.corona.add(SolarCoronaMaterial {
        uniform_data: SolarCoronaUniformData {
            hdr_color: Vec4::new(corona_clear_hdr.red, corona_clear_hdr.green, corona_clear_hdr.blue, 1.0),
            corona_radii_and_temp: Vec4::new(
                sol_radius as f32,
                (sol_radius as f32) * SOLAR_CORONA_SCALE,
                0.0,
                5778.0,
            ),
            doppler_params: Vec4::new(1.0, 0.0, 0.0, 0.0),
            ..default()
        },
        atmo_transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        planck_lut: planck_lut.image.clone(),
    });

    let sol_entity = commands
        .spawn((
            UniverseEntity,
            PrimaryStar,
            RayTracedCelestialBody {
                envelope_multiplier: 1.40,
            },
            UniversalPosition(DVec3::ZERO),
            BodyVelocity(DVec3::ZERO),
            CelestialBody {
                physical_radius: sol_radius,
                mass_kg: 1.9885e30,
            },
            NavTarget {
                name: "Sol",
                classification: "G2V White Main-Sequence Star",
                radius_m: sol_radius,
            },
            AxialRotation {
                speed_rad_per_sec: 2.865e-6, // 25.38 days sidereal period
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(sol_mat),
            RelativisticOpticsBody {
                base_color: sol_clear_hdr,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 5778.0,
            },
            Transform::from_xyz(0.0, 0.0, 0.0).with_scale(Vec3::splat(sol_radius as f32)),
        ))
        .with_children(|parent| {
            parent.spawn((
                SolarCorona,
                Mesh3d(sphere_mesh.clone()),
                MeshMaterial3d(sol_corona_mat),
                RelativisticOpticsBody {
                    base_color: corona_clear_hdr,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: true,
                    rest_temperature_k: 5778.0,
                },
                Transform::IDENTITY,
            ));
        })
        .id();

    // 2. MERCURY (with exact Einstein 1915 1PN Schwarzschild perihelion precession: +42.98"/century)
    let sol_mass_kg = 1.9885e30;
    let mercury_radius = 2_439_700.0;
    let mercury_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, mercury_texture, 0.90, None);
    let mercury_orbit = crate::ephemeris::MERCURY_JPL
        .to_kepler_orbit(Some(sol_entity), j2000_days)
        .with_1pn_gr_precession(sol_mass_kg);
    let (mercury_pos, mercury_vel) = mercury_orbit.evaluate_state_at_time(0.0);
    let (mercury_base_rot, mercury_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(281.01, 61.45, 329.5988, 6.138_510_8, j2000_days);
    let (mercury_rot_state, mercury_init_rot) = AxialRotationState::from_epoch(mercury_base_rot, mercury_spin_rad);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(mercury_pos),
        BodyVelocity(mercury_vel),
        CelestialBody {
            physical_radius: mercury_radius,
            mass_kg: 3.3011e23,
        },
        mercury_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.240e-6, // 58.646 days sidereal period
        },
        mercury_rot_state,
        NavTarget {
            name: "Mercury",
            classification: "Cratered Terrestrial",
            radius_m: mercury_radius,
        },
        BodyTextureStreamable {
            texture_path: mercury_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(mercury_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 440.0,
        },
        Transform::from_xyz(mercury_pos.x as f32, mercury_pos.y as f32, mercury_pos.z as f32)
            .with_rotation(mercury_init_rot)
            .with_scale(Vec3::splat(mercury_radius as f32)),
    ));

    // 3. VENUS
    let venus_radius = 6_051_800.0;
    let venus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, venus_texture, 0.65, None);
    let venus_orbit = crate::ephemeris::VENUS_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (venus_pos, venus_vel) = venus_orbit.evaluate_state_at_time(0.0);
    let (venus_base_rot, venus_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(272.76, 67.16, 160.20, -1.481_368_8, j2000_days);
    let (venus_rot_state, venus_init_rot) = AxialRotationState::from_epoch(venus_base_rot, venus_spin_rad);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(venus_pos),
        BodyVelocity(venus_vel),
        CelestialBody {
            physical_radius: venus_radius,
            mass_kg: 4.8675e24,
        },
        venus_orbit,
        AxialRotation {
            speed_rad_per_sec: -2.992e-7, // 243.02 days retrograde period
        },
        venus_rot_state,
        NavTarget {
            name: "Venus",
            classification: "Dense Atmosphere Terrestrial",
            radius_m: venus_radius,
        },
        BodyTextureStreamable {
            texture_path: venus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(venus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 737.0,
        },
        Transform::from_xyz(venus_pos.x as f32, venus_pos.y as f32, venus_pos.z as f32)
            .with_rotation(venus_init_rot)
            .with_scale(Vec3::splat(venus_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let venus_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.venus.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.95, 0.84, 0.55, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: venus_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: venus_gpu.mie_scatter_and_h,
                mie_ext_and_g: venus_gpu.mie_ext_and_g,
                abs_beta_and_center: venus_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: venus_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.venus.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.venus.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.venus.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.95, 0.84, 0.55, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 737.0,
            },
            Transform::IDENTITY,
        ));
    });

    // 4. TERRA (Home World — Multi-Layer Day/Night City Lights, Ocean Glint, Topography, Clouds & Physical Bruneton/Hillaire Atmosphere)
    let earth_radius = 6_371_000.0;
    let terra_profile = atmo_luts.terra.profile;
    let terra_gpu = crate::atmosphere::AtmosphereGpuProfile::from(terra_profile);
    let terra_t_noon = terra_profile
        .integrate_transmittance(terra_profile.planet_radius_m, 1.0, 64)
        .as_vec3()
        .max(Vec3::splat(0.05));
    let earth_mat = earth_surface_materials.add(EarthSurfaceMaterial {
        uniform_data: EarthSurfaceUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            doppler_tint_and_cloud_offset: Vec4::new(1.0, 1.0, 1.0, 0.0),
            thermal_and_night_scale: Vec4::new(0.0, 0.0, 0.0, 1.0),
            inv_rot_quat: Vec4::W,
            doppler_params: Vec4::new(1.0, 288.0, 1.0, 0.0),
            t_noon_and_pad: Vec4::new(terra_t_noon.x, terra_t_noon.y, terra_t_noon.z, 0.0),
            ..default()
        },
        day_texture: earth_texture,
        night_texture: earth_night_texture.clone(),
        surface_texture: earth_surface_texture,
        clouds_texture: earth_clouds_texture.clone(),
        transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
    });
    let earth_clouds_mat = earth_clouds_materials.add(EarthCloudsMaterial {
        uniform_data: EarthCloudsUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            doppler_tint_and_cloud_offset: Vec4::new(1.0, 1.0, 1.0, 0.0),
            thermal_and_night_scale: Vec4::new(0.0, 0.0, 0.0, 1.0),
            inv_rot_quat: Vec4::W,
            flight_dir_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            ..default()
        },
        clouds_texture: earth_clouds_texture,
        night_texture: earth_night_texture,
    });
    let earth_atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
        uniform_data: AtmosphereUniformData {
            color_and_alpha: Vec4::new(1.0, 1.0, 1.0, 1.0),
            sun_dir_and_twilight: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            radii_and_heights: Vec4::new(
                earth_radius as f32,
                terra_profile.outer_radius_m() as f32,
                0.0,
                0.0,
            ),
            rayleigh_beta_and_h: terra_gpu.rayleigh_beta_and_h,
            mie_scatter_and_h: terra_gpu.mie_scatter_and_h,
            mie_ext_and_g: terra_gpu.mie_ext_and_g,
            abs_beta_and_center: terra_gpu.abs_beta_and_center,
            abs_width_sun_rad_scale: terra_gpu.abs_width_sun_rad_scale,
            ..default()
        },
        transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        multiscatter_lut: atmo_luts.terra.multiscatter_lut.clone(),
    });
    let earth_orbit = crate::ephemeris::TERRA_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (earth_pos, earth_vel) = earth_orbit.evaluate_state_at_time(0.0);
    let (earth_base_rot, earth_spin_rad) = crate::ephemeris::terra_axial_state_at_epoch(j2000_days);
    let (earth_rot_state, earth_init_rot) = AxialRotationState::from_epoch(earth_base_rot, earth_spin_rad);
    let earth_entity = commands.spawn((
        UniverseEntity,
        EarthSurfaceBody,
        UniversalPosition(earth_pos),
        BodyVelocity(earth_vel),
        CelestialBody {
            physical_radius: earth_radius,
            mass_kg: 5.9722e24,
        },
        earth_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.292115e-5, // 23h 56m 4.09s (86,164.09 s) sidereal day
        },
        earth_rot_state,
        NavTarget {
            name: "Terra",
            classification: "Habitable Ocean Terrestrial",
            radius_m: earth_radius,
        },
        BodyTextureStreamable {
            texture_path: earth_path,
            current_tier: PlanetLodTier::HighRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(earth_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 288.0,
        },
        Transform::from_xyz(earth_pos.x as f32, earth_pos.y as f32, earth_pos.z as f32)
            .with_rotation(earth_init_rot)
            .with_scale(Vec3::splat(earth_radius as f32)),
    )).with_children(|parent| {
        // Independent drifting tropospheric cloud deck (~14 km altitude above Earth's surface)
        // Uses Transform::IDENTITY because parent Terra's 1.03 Penrose proxy already encloses 1.0022.
        parent.spawn((
            EarthCloudLayer,
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(earth_clouds_mat),
            Transform::IDENTITY,
        ));
        // Volumetric Rayleigh + Mie atmosphere (~100 km Kármán line, works from orbit & surface sky)
        // Uses unified `AtmosphereShellMaterial` (`assets/shaders/atmosphere.wgsl`) + `PlanetaryAtmosphere`
        // so `celestial_optics_system` updates Terra's atmosphere alongside Mars/Venus/Titan/Uranus/Neptune.
        parent.spawn((
            EarthVolumetricAtmosphere,
            PlanetaryAtmosphere {
                profile: terra_profile,
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(earth_atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 4a. STATION ALPHA (Legacy Hub Easter Egg orbiting Terra at 1,200 km altitude, 51.6° inclination)
    crate::world::spawn_terra_orbital_hub(
        commands,
        meshes,
        materials,
        earth_entity,
        earth_pos,
        earth_vel,
        j2000_days,
    );

    // 4b. MOON (LUNA — Real Lunar Phase + Nodal/Apsidal Precession + Prograde Tidal Lock)
    let luna_radius = 1_737_400.0;
    let luna_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, moon_texture.clone(), 0.90, None);
    let luna_orbit = crate::ephemeris::luna_orbit_at_epoch(Some(earth_entity), j2000_days);
    let (luna_rel_pos, luna_rel_vel) = luna_orbit.evaluate_state_at_time(0.0);
    let luna_pos = earth_pos + luna_rel_pos;
    let luna_vel = earth_vel + luna_rel_vel;
    let (luna_base_rot, luna_spin_rad) = crate::ephemeris::luna_tidal_lock_state_at_epoch(luna_rel_pos);
    let (luna_rot_state, luna_init_rot) = AxialRotationState::from_epoch(luna_base_rot, luna_spin_rad);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(luna_pos),
        BodyVelocity(luna_vel),
        CelestialBody {
            physical_radius: luna_radius,
            mass_kg: 7.342e22,
        },
        luna_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.6617e-6, // Prograde tidally locked: 2,360,591.5 s (27.3217 days)
        },
        luna_rot_state,
        NavTarget {
            name: "Luna",
            classification: "Tidally Locked Major Moon",
            radius_m: luna_radius,
        },
        BodyTextureStreamable {
            texture_path: moon_path,
            current_tier: PlanetLodTier::HighRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(luna_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 250.0,
        },
        Transform::from_xyz(luna_pos.x as f32, luna_pos.y as f32, luna_pos.z as f32)
            .with_rotation(luna_init_rot)
            .with_scale(Vec3::splat(luna_radius as f32)),
    ));

    // 5. MARS
    let mars_radius = 3_389_500.0;
    let mars_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, mars_texture, 0.85, None);
    let mars_orbit = crate::ephemeris::MARS_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (mars_pos, mars_vel) = mars_orbit.evaluate_state_at_time(0.0);
    let (mars_base_rot, mars_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(317.68143, 52.88650, 176.630, 350.891_982_26, j2000_days);
    let (mars_rot_state, mars_init_rot) = AxialRotationState::from_epoch(mars_base_rot, mars_spin_rad);
    let mars_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(mars_pos),
        BodyVelocity(mars_vel),
        CelestialBody {
            physical_radius: mars_radius,
            mass_kg: 6.4171e23,
        },
        mars_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.0882e-5, // 24h 37m 23s (88,642.7 s) sidereal sol
        },
        mars_rot_state,
        NavTarget {
            name: "Mars",
            classification: "Desert Terrestrial Planet",
            radius_m: mars_radius,
        },
        BodyTextureStreamable {
            texture_path: mars_path.clone(),
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(mars_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 210.0,
        },
        Transform::from_xyz(mars_pos.x as f32, mars_pos.y as f32, mars_pos.z as f32)
            .with_rotation(mars_init_rot)
            .with_scale(Vec3::splat(mars_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let mars_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.mars.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.88, 0.55, 0.36, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: mars_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: mars_gpu.mie_scatter_and_h,
                mie_ext_and_g: mars_gpu.mie_ext_and_g,
                abs_beta_and_center: mars_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: mars_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.mars.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.mars.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.mars.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.88, 0.55, 0.36, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 210.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 5a. PHOBOS (Mars I - Inner Captured Irregular Moon, real NASA 1:1000 3D glTF model)
    // NASA GLB bounds: X [-12.317, 12.054] km, Y [-9.982, 10.539] km, Z [-14.236, 12.802] km (1 unit = 1,000 m)
    let phobos_radius = 11_267.0;
    let phobos_axes = DVec3::new(12_186.0, 10_260.0, 13_519.0);
    let phobos_radii = EllipsoidRadii::new(phobos_axes.x, phobos_axes.y, phobos_axes.z);
    let phobos_init_scale = phobos_radii.shape_scale(phobos_radius) * (phobos_radius as f32);
    let phobos_semi_major = 9_376_000.0; // 9,376 km from Mars center (~5,986 km altitude)
    let phobos_orbit = KeplerOrbit::eccentric(
        Some(mars_entity),
        phobos_semi_major,
        0.0151,
        0.01908, // 1.093 deg to Mars equator
        0.85,
        2.62,
        27_553.84, // 7h 39m 12s (faster than Mars rotation)
        0.80,
    );
    let (phobos_rel_pos, phobos_rel_vel) = phobos_orbit.evaluate_state_at_time(0.0);
    let phobos_pos = mars_pos + phobos_rel_pos;
    let phobos_vel = mars_vel + phobos_rel_vel;
    let phobos_scene: Handle<Scene> = asset_server.load("models/phobos.glb#Scene0");
    if let Some(ref mut tracker) = loading_tracker {
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Phobos 3D Model (models/phobos.glb)".to_string(),
            id: phobos_scene.id().untyped(),
        });
    }
    let phobos_harmonics = GravityHarmonics::from_ellipsoid(&phobos_radii, phobos_radius);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(phobos_pos),
        BodyVelocity(phobos_vel),
        CelestialBody {
            physical_radius: phobos_radius,
            mass_kg: 1.0659e16,
        },
        phobos_radii,
        phobos_harmonics,
        phobos_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.2803e-4, // Tidally locked (7h 39m 12s)
        },
        NavTarget {
            name: "Phobos",
            classification: "Martian Inner Moon (Irregular)",
            radius_m: phobos_radius,
        },
        Transform::from_xyz(phobos_pos.x as f32, phobos_pos.y as f32, phobos_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(phobos_init_scale),
        Visibility::default(),
    )).with_children(|parent| {
        // Parent scales by (rx, ry, rz) * penrose_ratio; child inverse-normalizes to exact 1,000 m/unit (1 km/unit)
        // so NASA's irregular 3D cratered mesh renders at true 1:1 scale without ellipsoid distortion.
        parent.spawn((
            CelestialModelScene {
                rest_temperature_k: 233.0,
                base_color: LinearRgba::WHITE,
                unit_scale_m: 1_000.0,
            },
            SceneRoot(phobos_scene),
            Transform::from_scale(Vec3::new(
                (1_000.0 / phobos_axes.x) as f32,
                (1_000.0 / phobos_axes.y) as f32,
                (1_000.0 / phobos_axes.z) as f32,
            )),
        ));
    });

    // 5b. DEIMOS (Mars II - Outer Captured Irregular Moon, real NASA 1:1000 3D glTF model)
    // NASA GLB bounds: X [-7.232, 7.781] km, Y [-6.288, 5.582] km, Z [-5.431, 5.074] km (1 unit = 1,000 m)
    let deimos_radius = 6_200.0;
    let deimos_axes = DVec3::new(7_506.0, 5_935.0, 5_253.0);
    let deimos_radii = EllipsoidRadii::new(deimos_axes.x, deimos_axes.y, deimos_axes.z);
    let deimos_init_scale = deimos_radii.shape_scale(deimos_radius) * (deimos_radius as f32);
    let deimos_semi_major = 23_463_200.0; // 23,463.2 km from Mars center
    let deimos_orbit = KeplerOrbit::eccentric(
        Some(mars_entity),
        deimos_semi_major,
        0.00033,
        0.01623, // 0.93 deg to Mars equator
        1.38,
        4.55,
        109_123.2, // 30h 18m 43s
        3.60,
    );
    let (deimos_rel_pos, deimos_rel_vel) = deimos_orbit.evaluate_state_at_time(0.0);
    let deimos_pos = mars_pos + deimos_rel_pos;
    let deimos_vel = mars_vel + deimos_rel_vel;
    let deimos_scene: Handle<Scene> = asset_server.load("models/deimos.glb#Scene0");
    if let Some(ref mut tracker) = loading_tracker {
        tracker.tracked_assets.push(crate::ui::TrackedLoadingAsset {
            label: "Deimos 3D Model (models/deimos.glb)".to_string(),
            id: deimos_scene.id().untyped(),
        });
    }
    let deimos_harmonics = GravityHarmonics::from_ellipsoid(&deimos_radii, deimos_radius);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(deimos_pos),
        BodyVelocity(deimos_vel),
        CelestialBody {
            physical_radius: deimos_radius,
            mass_kg: 1.4762e15,
        },
        deimos_radii,
        deimos_harmonics,
        deimos_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.7579e-5, // Tidally locked (30h 18m 43s)
        },
        NavTarget {
            name: "Deimos",
            classification: "Martian Outer Moon (Irregular)",
            radius_m: deimos_radius,
        },
        Transform::from_xyz(deimos_pos.x as f32, deimos_pos.y as f32, deimos_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(deimos_init_scale),
        Visibility::default(),
    )).with_children(|parent| {
        parent.spawn((
            CelestialModelScene {
                rest_temperature_k: 233.0,
                base_color: LinearRgba::WHITE,
                unit_scale_m: 1_000.0,
            },
            SceneRoot(deimos_scene),
            Transform::from_scale(Vec3::new(
                (1_000.0 / deimos_axes.x) as f32,
                (1_000.0 / deimos_axes.y) as f32,
                (1_000.0 / deimos_axes.z) as f32,
            )),
        ));
    });

    // 5c. CERES (Dwarf Planet of the Asteroid Belt)
    let ceres_radius = 473_000.0;
    let ceres_semi_major = 413_970_000_000.0; // 2.7675 AU
    let ceres_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, ceres_texture, 0.88, None);
    let ceres_inc: f64 = 0.1848; // 10.59 deg inclination to ecliptic
    let ceres_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(95.989, 145_324_800.0, j2000_days);
    let ceres_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        ceres_semi_major,
        0.0758, // Ceres eccentricity
        ceres_inc,
        1.4020, // Longitude of ascending node (80.33 deg)
        1.2845, // Argument of periapsis (73.6 deg)
        145_324_800.0, // 1,682 d (4.60 y)
        ceres_mean_anomaly,
    );
    let (ceres_pos, ceres_vel) = ceres_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(ceres_pos),
        BodyVelocity(ceres_vel),
        CelestialBody {
            physical_radius: ceres_radius,
            mass_kg: 9.3835e20,
        },
        ceres_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.923e-4, // 9.074 hours
        },
        NavTarget {
            name: "Ceres",
            classification: "Dwarf Planet (Asteroid Belt)",
            radius_m: ceres_radius,
        },
        BodyTextureStreamable {
            texture_path: ceres_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(ceres_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 168.0,
        },
        Transform::from_xyz(ceres_pos.x as f32, ceres_pos.y as f32, ceres_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(ceres_radius as f32)),
    ));

    // 6. JUPITER (King of Planets)
    let jupiter_radius = 69_911_000.0;
    let jupiter_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, jupiter_texture, 0.55, None);
    let jupiter_orbit = crate::ephemeris::JUPITER_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (jupiter_pos, jupiter_vel) = jupiter_orbit.evaluate_state_at_time(0.0);
    let (jup_base_rot, jup_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(268.056595, 64.495303, 284.95, 870.536, j2000_days);
    let (jup_rot_state, jup_init_rot) = AxialRotationState::from_epoch(jup_base_rot, jup_spin_rad);
    let jupiter_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(jupiter_pos),
        BodyVelocity(jupiter_vel),
        CelestialBody {
            physical_radius: jupiter_radius,
            mass_kg: 1.8982e27,
        },
        jupiter_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.7585e-4, // 9h 55m 30s (35,730 s) Jovian day
        },
        jup_rot_state,
        NavTarget {
            name: "Jupiter",
            classification: "Gas Giant (Jovian Primary)",
            radius_m: jupiter_radius,
        },
        BodyTextureStreamable {
            texture_path: jupiter_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(jupiter_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 165.0,
        },
        Transform::from_xyz(jupiter_pos.x as f32, jupiter_pos.y as f32, jupiter_pos.z as f32)
            .with_rotation(jup_init_rot)
            .with_scale(Vec3::splat(jupiter_radius as f32)),
    )).id();

    // 6a. IO (Jupiter I - Volcanic Moon)
    let io_radius = 1_821_600.0;
    let io_semi_major = 421_700_000.0;
    let io_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, io_texture, 0.85, None);
    let io_inc: f64 = 0.00087266; // 0.05 deg inclination to Jupiter equator
    let io_mean_anomaly: f64 = 0.80;
    let io_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        io_semi_major,
        io_inc,
        152_853.5, // 1.7691 d (4:2:1 Laplace resonance)
        io_mean_anomaly,
    );
    let (io_rel_pos, io_rel_vel) = io_orbit.evaluate_state_at_time(0.0);
    let io_pos = jupiter_pos + io_rel_pos;
    let io_vel = jupiter_vel + io_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(io_pos),
        BodyVelocity(io_vel),
        CelestialBody {
            physical_radius: io_radius,
            mass_kg: 8.9319e22,
        },
        io_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -4.1106e-5, // Tidally locked
        },
        NavTarget {
            name: "Io",
            classification: "Volcanic Galilean Moon",
            radius_m: io_radius,
        },
        BodyTextureStreamable {
            texture_path: io_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(io_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 130.0,
        },
        Transform::from_xyz(io_pos.x as f32, io_pos.y as f32, io_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-io_mean_anomaly as f32))
            .with_scale(Vec3::splat(io_radius as f32)),
    ));

    // 6b. EUROPA (Jupiter II - Subsurface Ocean Moon)
    let europa_radius = 1_560_800.0;
    let europa_semi_major = 670_900_000.0;
    let europa_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, europa_texture, 0.35, None);
    let europa_inc: f64 = 0.008203; // 0.47 deg inclination
    let europa_mean_anomaly: f64 = 2.40;
    let europa_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        europa_semi_major,
        europa_inc,
        306_822.0, // 3.5512 d (2:1 Laplace resonance with Io)
        europa_mean_anomaly,
    );
    let (europa_rel_pos, europa_rel_vel) = europa_orbit.evaluate_state_at_time(0.0);
    let europa_pos = jupiter_pos + europa_rel_pos;
    let europa_vel = jupiter_vel + europa_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(europa_pos),
        BodyVelocity(europa_vel),
        CelestialBody {
            physical_radius: europa_radius,
            mass_kg: 4.7998e22,
        },
        europa_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -2.0478e-5, // Tidally locked
        },
        NavTarget {
            name: "Europa",
            classification: "Subsurface Ocean Galilean Moon",
            radius_m: europa_radius,
        },
        BodyTextureStreamable {
            texture_path: europa_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(europa_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.98, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 102.0,
        },
        Transform::from_xyz(europa_pos.x as f32, europa_pos.y as f32, europa_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-europa_mean_anomaly as f32))
            .with_scale(Vec3::splat(europa_radius as f32)),
    ));

    // 6c. GANYMEDE (Jupiter III - Magnetic Giant Moon)
    let ganymede_radius = 2_634_100.0;
    let ganymede_semi_major = 1_070_400_000.0;
    let ganymede_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, ganymede_texture, 0.75, None);
    let ganymede_inc: f64 = 0.0034907; // 0.20 deg inclination
    let ganymede_mean_anomaly: f64 = 4.10;
    let ganymede_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        ganymede_semi_major,
        ganymede_inc,
        618_153.4, // 7.1546 d (4:1 Laplace resonance with Io)
        ganymede_mean_anomaly,
    );
    let (ganymede_rel_pos, ganymede_rel_vel) = ganymede_orbit.evaluate_state_at_time(0.0);
    let ganymede_pos = jupiter_pos + ganymede_rel_pos;
    let ganymede_vel = jupiter_vel + ganymede_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(ganymede_pos),
        BodyVelocity(ganymede_vel),
        CelestialBody {
            physical_radius: ganymede_radius,
            mass_kg: 1.4819e23,
        },
        ganymede_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -1.0164e-5, // Tidally locked
        },
        NavTarget {
            name: "Ganymede",
            classification: "Magnetic Giant Galilean Moon",
            radius_m: ganymede_radius,
        },
        BodyTextureStreamable {
            texture_path: ganymede_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(ganymede_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.9, 0.9, 0.9, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 110.0,
        },
        Transform::from_xyz(ganymede_pos.x as f32, ganymede_pos.y as f32, ganymede_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-ganymede_mean_anomaly as f32))
            .with_scale(Vec3::splat(ganymede_radius as f32)),
    ));

    // 6d. CALLISTO (Jupiter IV - Ancient Cratered Moon)
    let callisto_radius = 2_410_300.0;
    let callisto_semi_major = 1_882_700_000.0;
    let callisto_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, callisto_texture, 0.90, None);
    let callisto_inc: f64 = 0.0048869; // 0.28 deg inclination
    let callisto_mean_anomaly: f64 = 5.60;
    let callisto_orbit = KeplerOrbit::circular(
        Some(jupiter_entity),
        callisto_semi_major,
        callisto_inc,
        1_441_931.2, // 16.689 d
        callisto_mean_anomaly,
    );
    let (callisto_rel_pos, callisto_rel_vel) = callisto_orbit.evaluate_state_at_time(0.0);
    let callisto_pos = jupiter_pos + callisto_rel_pos;
    let callisto_vel = jupiter_vel + callisto_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(callisto_pos),
        BodyVelocity(callisto_vel),
        CelestialBody {
            physical_radius: callisto_radius,
            mass_kg: 1.0759e23,
        },
        callisto_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -4.3575e-6, // Tidally locked
        },
        NavTarget {
            name: "Callisto",
            classification: "Ancient Cratered Galilean Moon",
            radius_m: callisto_radius,
        },
        BodyTextureStreamable {
            texture_path: callisto_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(callisto_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 134.0,
        },
        Transform::from_xyz(callisto_pos.x as f32, callisto_pos.y as f32, callisto_pos.z as f32)
            .with_rotation(Quat::from_rotation_y(-callisto_mean_anomaly as f32))
            .with_scale(Vec3::splat(callisto_radius as f32)),
    ));

    // 7. SATURN (Ringed Giant — Per-Pixel Ray-Traced Globe + Analytical Relativistic Rings + Ring Shadow)
    let saturn_radius = 58_232_000.0;
    let ring_mat = celestial_mats.ring.add(RelativisticRingMaterial {
        uniform_data: PlanetRingUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            radii_and_planet_r: Vec4::new(
                (saturn_radius * 1.25) as f32,
                (saturn_radius * 2.35) as f32,
                saturn_radius as f32,
                0.92,
            ),
            inv_rot_quat: Vec4::W,
            flight_dir_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            doppler_params: Vec4::new(110.0, 1.0, 0.0, 0.0),
            sun_dir_local_and_pad: Vec4::new(-1.0, 0.0, 0.0, 0.0),
            ellipsoid_inv_scale_and_pad: Vec4::new(1.0, 1.0, 1.0, 0.0),
            ..default()
        },
        ring_texture: ring_texture.clone(),
    });
    let saturn_mat = make_raytraced_planet_mat(
        &mut celestial_mats.planet,
        saturn_texture,
        0.55,
        Some(((saturn_radius * 1.25) as f32, (saturn_radius * 2.35) as f32, 0.85)),
    );
    let saturn_orbit = crate::ephemeris::SATURN_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (saturn_pos, saturn_vel) = saturn_orbit.evaluate_state_at_time(0.0);
    let (sat_base_rot, sat_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(40.589, 83.537, 38.90, 810.793_902_4, j2000_days);
    let (sat_rot_state, sat_init_rot) = AxialRotationState::from_epoch(sat_base_rot, sat_spin_rad);
    let saturn_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(saturn_pos),
        BodyVelocity(saturn_vel),
        CelestialBody {
            physical_radius: saturn_radius,
            mass_kg: 5.6834e26,
        },
        saturn_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.6544e-4, // 10h 33m (37,978 s) Saturnian day
        },
        sat_rot_state,
        NavTarget {
            name: "Saturn",
            classification: "Ringed Gas Giant",
            radius_m: saturn_radius,
        },
        BodyTextureStreamable {
            texture_path: saturn_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(saturn_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 134.0,
        },
        Transform::from_xyz(saturn_pos.x as f32, saturn_pos.y as f32, saturn_pos.z as f32)
            .with_rotation(sat_init_rot)
            .with_scale(Vec3::splat(saturn_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 2.42 }).with_children(|parent| {
        parent.spawn((
            PlanetaryRing {
                inner_mult: 1.25,
                outer_mult: 2.35,
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(ring_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(1.0, 1.0, 1.0, 0.92),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 110.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 7a. MIMAS (Saturn I - Cratered Icy Moon)
    let mimas_radius = 198_200.0;
    let mimas_semi_major = 185_539_000.0;
    let mimas_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, mimas_texture, 0.80, None);
    let mimas_inc: f64 = 0.02733; // 1.566 deg
    let mimas_mean_anomaly: f64 = 0.50;
    let mimas_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        mimas_semi_major,
        mimas_inc,
        81_425.2, // 0.9424 d (clears Cassini division)
        mimas_mean_anomaly,
    );
    let (mimas_rel_pos, mimas_rel_vel) = mimas_orbit.evaluate_state_at_time(0.0);
    let mimas_pos = saturn_pos + mimas_rel_pos;
    let mimas_vel = saturn_vel + mimas_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(mimas_pos),
        BodyVelocity(mimas_vel),
        CelestialBody {
            physical_radius: mimas_radius,
            mass_kg: 3.7493e19,
        },
        mimas_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 7.7165e-5, // Tidally locked
        },
        NavTarget {
            name: "Mimas",
            classification: "Cratered Icy Moon (Herschel Basin)",
            radius_m: mimas_radius,
        },
        BodyTextureStreamable {
            texture_path: mimas_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(mimas_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.9, 0.9, 0.9, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 73.0,
        },
        Transform::from_xyz(mimas_pos.x as f32, mimas_pos.y as f32, mimas_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(mimas_radius as f32)),
    ));

    // 7b. METHONE (Saturn XXXII - Albedo Egg Moon, Triaxial Ellipsoid)
    // Cassini measurements: 3.88 km x 2.58 km x 2.42 km (semi-axes a=1940m, b=1250m, c=1300m)
    let methone_radius = 1_450.0;
    let methone_radii = EllipsoidRadii::new(1_940.0, 1_250.0, 1_300.0);
    let methone_semi_major = 194_440_000.0;
    let methone_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, methone_texture, 0.60, None);
    let methone_inc: f64 = 0.00012; // 0.007 deg
    let methone_mean_anomaly: f64 = 1.20;
    let methone_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        methone_semi_major,
        methone_inc,
        87_189.7, // 1.0091 d
        methone_mean_anomaly,
    );
    let (methone_rel_pos, methone_rel_vel) = methone_orbit.evaluate_state_at_time(0.0);
    let methone_pos = saturn_pos + methone_rel_pos;
    let methone_vel = saturn_vel + methone_rel_vel;
    let methone_harmonics = GravityHarmonics::from_ellipsoid(&methone_radii, methone_radius);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(methone_pos),
        BodyVelocity(methone_vel),
        CelestialBody {
            physical_radius: methone_radius,
            mass_kg: 1.85e13,
        },
        methone_radii,
        methone_harmonics,
        methone_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 7.2063e-5, // Tidally locked
        },
        NavTarget {
            name: "Methone",
            classification: "Albedo Egg Moon (Triaxial Ellipsoid)",
            radius_m: methone_radius,
        },
        BodyTextureStreamable {
            texture_path: methone_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(methone_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 75.0,
        },
        Transform::from_xyz(methone_pos.x as f32, methone_pos.y as f32, methone_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(methone_radius as f32)),
    ));

    // 7c. ENCELADUS (Saturn II - Cryovolcanic Ocean Moon)
    let enceladus_radius = 252_100.0;
    let enceladus_semi_major = 237_948_000.0;
    let enceladus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, enceladus_texture, 0.25, None);
    let enceladus_inc: f64 = 0.000157; // 0.009 deg
    let enceladus_mean_anomaly: f64 = 2.10;
    let enceladus_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        enceladus_semi_major,
        enceladus_inc,
        118_386.8, // 1.3702 d (2:1 resonance with Dione)
        enceladus_mean_anomaly,
    );
    let (enceladus_rel_pos, enceladus_rel_vel) = enceladus_orbit.evaluate_state_at_time(0.0);
    let enceladus_pos = saturn_pos + enceladus_rel_pos;
    let enceladus_vel = saturn_vel + enceladus_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(enceladus_pos),
        BodyVelocity(enceladus_vel),
        CelestialBody {
            physical_radius: enceladus_radius,
            mass_kg: 1.08022e20,
        },
        enceladus_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.3073e-5, // Tidally locked
        },
        NavTarget {
            name: "Enceladus",
            classification: "Cryovolcanic Ocean Moon (Tiger Stripes)",
            radius_m: enceladus_radius,
        },
        BodyTextureStreamable {
            texture_path: enceladus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(enceladus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 75.0,
        },
        Transform::from_xyz(enceladus_pos.x as f32, enceladus_pos.y as f32, enceladus_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(enceladus_radius as f32)),
    ));

    // 7d. DIONE (Saturn IV - Fractured Ice Chasm Moon)
    let dione_radius = 561_400.0;
    let dione_semi_major = 377_396_000.0;
    let dione_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, dione_texture, 0.65, None);
    let dione_inc: f64 = 0.00033; // 0.019 deg
    let dione_mean_anomaly: f64 = 3.40;
    let dione_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        dione_semi_major,
        dione_inc,
        236_469.5, // 2.7369 d (2:1 resonance with Enceladus)
        dione_mean_anomaly,
    );
    let (dione_rel_pos, dione_rel_vel) = dione_orbit.evaluate_state_at_time(0.0);
    let dione_pos = saturn_pos + dione_rel_pos;
    let dione_vel = saturn_vel + dione_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(dione_pos),
        BodyVelocity(dione_vel),
        CelestialBody {
            physical_radius: dione_radius,
            mass_kg: 1.0955e21,
        },
        dione_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.6571e-5, // Tidally locked
        },
        NavTarget {
            name: "Dione",
            classification: "Fractured Ice Chasm Moon",
            radius_m: dione_radius,
        },
        BodyTextureStreamable {
            texture_path: dione_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(dione_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 87.0,
        },
        Transform::from_xyz(dione_pos.x as f32, dione_pos.y as f32, dione_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(dione_radius as f32)),
    ));

    // 7e. RHEA (Saturn V - Cratered Ice Giant Moon)
    let rhea_radius = 763_800.0;
    let rhea_semi_major = 527_108_000.0;
    let rhea_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, rhea_texture, 0.80, None);
    let rhea_inc: f64 = 0.00602; // 0.345 deg
    let rhea_mean_anomaly: f64 = 4.30;
    let rhea_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        rhea_semi_major,
        rhea_inc,
        390_373.5, // 4.5182 d
        rhea_mean_anomaly,
    );
    let (rhea_rel_pos, rhea_rel_vel) = rhea_orbit.evaluate_state_at_time(0.0);
    let rhea_pos = saturn_pos + rhea_rel_pos;
    let rhea_vel = saturn_vel + rhea_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(rhea_pos),
        BodyVelocity(rhea_vel),
        CelestialBody {
            physical_radius: rhea_radius,
            mass_kg: 2.3065e21,
        },
        rhea_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.6095e-5, // Tidally locked
        },
        NavTarget {
            name: "Rhea",
            classification: "Cratered Ice Giant Moon",
            radius_m: rhea_radius,
        },
        BodyTextureStreamable {
            texture_path: rhea_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(rhea_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.9, 0.9, 0.9, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 76.0,
        },
        Transform::from_xyz(rhea_pos.x as f32, rhea_pos.y as f32, rhea_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(rhea_radius as f32)),
    ));

    // 7f. TITAN (Saturn VI - Hydrocarbon Atmosphere Giant Moon)
    let titan_radius = 2_574_700.0;
    let titan_semi_major = 1_221_870_000.0;
    let titan_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, titan_texture, 0.70, None);
    let titan_inc: f64 = 0.00608; // 0.3485 deg
    let titan_mean_anomaly: f64 = 5.20;
    let titan_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        titan_semi_major,
        titan_inc,
        1_377_684.4, // 15.945 d
        titan_mean_anomaly,
    );
    let (titan_rel_pos, titan_rel_vel) = titan_orbit.evaluate_state_at_time(0.0);
    let titan_pos = saturn_pos + titan_rel_pos;
    let titan_vel = saturn_vel + titan_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(titan_pos),
        BodyVelocity(titan_vel),
        CelestialBody {
            physical_radius: titan_radius,
            mass_kg: 1.3452e23,
        },
        titan_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 4.5607e-6, // Tidally locked
        },
        NavTarget {
            name: "Titan",
            classification: "Dense Atmosphere Hydrocarbon Moon",
            radius_m: titan_radius,
        },
        BodyTextureStreamable {
            texture_path: titan_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(titan_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.98, 0.85, 0.55, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 94.0,
        },
        Transform::from_xyz(titan_pos.x as f32, titan_pos.y as f32, titan_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(titan_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.09 }).with_children(|parent| {
        let titan_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.titan.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.95, 0.65, 0.22, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: titan_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: titan_gpu.mie_scatter_and_h,
                mie_ext_and_g: titan_gpu.mie_ext_and_g,
                abs_beta_and_center: titan_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: titan_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.titan.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.titan.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.titan.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.95, 0.65, 0.22, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 94.0,
            },
            Transform::IDENTITY,
        ));
    });

    // 7g. IAPETUS (Saturn VIII - Two-Tone Yin-Yang Ridge Moon)
    let iapetus_radius = 734_500.0;
    let iapetus_semi_major = 3_560_820_000.0;
    let iapetus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, iapetus_texture, 0.85, None);
    let iapetus_inc: f64 = 0.2700; // 15.47 deg (high inclination)
    let iapetus_mean_anomaly: f64 = 0.90;
    let iapetus_orbit = KeplerOrbit::circular(
        Some(saturn_entity),
        iapetus_semi_major,
        iapetus_inc,
        6_853_377.6, // 79.3215 d
        iapetus_mean_anomaly,
    );
    let (iapetus_rel_pos, iapetus_rel_vel) = iapetus_orbit.evaluate_state_at_time(0.0);
    let iapetus_pos = saturn_pos + iapetus_rel_pos;
    let iapetus_vel = saturn_vel + iapetus_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(iapetus_pos),
        BodyVelocity(iapetus_vel),
        CelestialBody {
            physical_radius: iapetus_radius,
            mass_kg: 1.8056e21,
        },
        iapetus_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 9.168e-7, // Tidally locked
        },
        NavTarget {
            name: "Iapetus",
            classification: "Two-Tone Yin-Yang Ridge Moon",
            radius_m: iapetus_radius,
        },
        BodyTextureStreamable {
            texture_path: iapetus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(iapetus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 100.0,
        },
        Transform::from_xyz(iapetus_pos.x as f32, iapetus_pos.y as f32, iapetus_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(iapetus_radius as f32)),
    ));

    // 8. URANUS
    let uranus_radius = 25_362_000.0;
    let uranus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, uranus_texture, 0.55, None);
    let uranus_orbit = crate::ephemeris::URANUS_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (uranus_pos, uranus_vel) = uranus_orbit.evaluate_state_at_time(0.0);
    let (ur_base_rot, ur_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(257.311, -15.175, 203.81, -501.160_092_8, j2000_days);
    let (ur_rot_state, ur_init_rot) = AxialRotationState::from_epoch(ur_base_rot, ur_spin_rad);
    let uranus_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(uranus_pos),
        BodyVelocity(uranus_vel),
        CelestialBody {
            physical_radius: uranus_radius,
            mass_kg: 8.6810e25,
        },
        uranus_orbit,
        AxialRotation {
            speed_rad_per_sec: -1.0124e-4, // 17h 14m (62,064 s) retrograde rotation
        },
        ur_rot_state,
        NavTarget {
            name: "Uranus",
            classification: "Tilted Ice Giant",
            radius_m: uranus_radius,
        },
        BodyTextureStreamable {
            texture_path: uranus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(uranus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 76.0,
        },
        Transform::from_xyz(uranus_pos.x as f32, uranus_pos.y as f32, uranus_pos.z as f32)
            .with_rotation(ur_init_rot)
            .with_scale(Vec3::splat(uranus_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let uranus_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.uranus.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.50, 0.85, 0.95, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: uranus_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: uranus_gpu.mie_scatter_and_h,
                mie_ext_and_g: uranus_gpu.mie_ext_and_g,
                abs_beta_and_center: uranus_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: uranus_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.uranus.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.uranus.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.uranus.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.50, 0.85, 0.95, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 76.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 8a. MIRANDA (Uranus V - Chaotic Verona Rupes Ice Moon)
    let miranda_radius = 235_800.0;
    let miranda_semi_major = 129_390_000.0;
    let miranda_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, miranda_texture, 0.85, None);
    let miranda_inc: f64 = 1.78028; // Uranus axial tilt 97.77 deg + 4.232 deg orbital inclination
    let miranda_mean_anomaly: f64 = 0.85;
    let miranda_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        miranda_semi_major,
        miranda_inc,
        122_124.6, // 1.4135 d
        miranda_mean_anomaly,
    );
    let (miranda_rel_pos, miranda_rel_vel) = miranda_orbit.evaluate_state_at_time(0.0);
    let miranda_pos = uranus_pos + miranda_rel_pos;
    let miranda_vel = uranus_vel + miranda_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(miranda_pos),
        BodyVelocity(miranda_vel),
        CelestialBody {
            physical_radius: miranda_radius,
            mass_kg: 6.40e19,
        },
        miranda_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.1449e-5, // Tidally locked
        },
        NavTarget {
            name: "Miranda",
            classification: "Chaotic Fractured Ice Moon (Verona Rupes)",
            radius_m: miranda_radius,
        },
        BodyTextureStreamable {
            texture_path: miranda_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(miranda_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(miranda_pos.x as f32, miranda_pos.y as f32, miranda_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(miranda_radius as f32)),
    ));

    // 8b. ARIEL (Uranus I - Faulted Graben Rift Valley Moon)
    let ariel_radius = 578_900.0;
    let ariel_semi_major = 191_020_000.0;
    let ariel_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, ariel_texture, 0.80, None);
    let ariel_inc: f64 = 1.70641; // Coplanar with Uranus equator (97.77 deg)
    let ariel_mean_anomaly: f64 = 2.10;
    let ariel_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        ariel_semi_major,
        ariel_inc,
        217_760.7, // 2.5204 d
        ariel_mean_anomaly,
    );
    let (ariel_rel_pos, ariel_rel_vel) = ariel_orbit.evaluate_state_at_time(0.0);
    let ariel_pos = uranus_pos + ariel_rel_pos;
    let ariel_vel = uranus_vel + ariel_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(ariel_pos),
        BodyVelocity(ariel_vel),
        CelestialBody {
            physical_radius: ariel_radius,
            mass_kg: 1.29e21,
        },
        ariel_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 2.8854e-5, // Tidally locked
        },
        NavTarget {
            name: "Ariel",
            classification: "Faulted Graben Rift Valley Moon",
            radius_m: ariel_radius,
        },
        BodyTextureStreamable {
            texture_path: ariel_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(ariel_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.90, 0.90, 0.90, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(ariel_pos.x as f32, ariel_pos.y as f32, ariel_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(ariel_radius as f32)),
    ));

    // 8c. UMBRIEL (Uranus II - Ancient Dark Cratered Moon)
    let umbriel_radius = 584_700.0;
    let umbriel_semi_major = 266_000_000.0;
    let umbriel_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, umbriel_texture, 0.90, None);
    let umbriel_inc: f64 = 1.70641;
    let umbriel_mean_anomaly: f64 = 3.45;
    let umbriel_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        umbriel_semi_major,
        umbriel_inc,
        358_056.9, // 4.1442 d
        umbriel_mean_anomaly,
    );
    let (umbriel_rel_pos, umbriel_rel_vel) = umbriel_orbit.evaluate_state_at_time(0.0);
    let umbriel_pos = uranus_pos + umbriel_rel_pos;
    let umbriel_vel = uranus_vel + umbriel_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(umbriel_pos),
        BodyVelocity(umbriel_vel),
        CelestialBody {
            physical_radius: umbriel_radius,
            mass_kg: 1.27e21,
        },
        umbriel_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.7548e-5, // Tidally locked
        },
        NavTarget {
            name: "Umbriel",
            classification: "Ancient Cratered Low-Albedo Dark Moon",
            radius_m: umbriel_radius,
        },
        BodyTextureStreamable {
            texture_path: umbriel_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(umbriel_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.65, 0.65, 0.65, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(umbriel_pos.x as f32, umbriel_pos.y as f32, umbriel_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(umbriel_radius as f32)),
    ));

    // 8d. TITANIA (Uranus III - Giant Fault Canyon Moon, Largest Uranian Satellite)
    let titania_radius = 788_400.0;
    let titania_semi_major = 435_910_000.0;
    let titania_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, titania_texture, 0.80, None);
    let titania_inc: f64 = 1.70641;
    let titania_mean_anomaly: f64 = 4.70;
    let titania_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        titania_semi_major,
        titania_inc,
        752_218.6, // 8.7062 d
        titania_mean_anomaly,
    );
    let (titania_rel_pos, titania_rel_vel) = titania_orbit.evaluate_state_at_time(0.0);
    let titania_pos = uranus_pos + titania_rel_pos;
    let titania_vel = uranus_vel + titania_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(titania_pos),
        BodyVelocity(titania_vel),
        CelestialBody {
            physical_radius: titania_radius,
            mass_kg: 3.40e21,
        },
        titania_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 8.3529e-6, // Tidally locked
        },
        NavTarget {
            name: "Titania",
            classification: "Giant Fault Canyon Moon (Largest Uranian Satellite)",
            radius_m: titania_radius,
        },
        BodyTextureStreamable {
            texture_path: titania_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(titania_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.88, 0.88, 0.88, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(titania_pos.x as f32, titania_pos.y as f32, titania_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(titania_radius as f32)),
    ));

    // 8e. OBERON (Uranus IV - Heavily Impacted Outermost Major Moon)
    let oberon_radius = 761_400.0;
    let oberon_semi_major = 583_520_000.0;
    let oberon_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, oberon_texture, 0.85, None);
    let oberon_inc: f64 = 1.70641;
    let oberon_mean_anomaly: f64 = 5.95;
    let oberon_orbit = KeplerOrbit::circular(
        Some(uranus_entity),
        oberon_semi_major,
        oberon_inc,
        1_163_223.9, // 13.4632 d
        oberon_mean_anomaly,
    );
    let (oberon_rel_pos, oberon_rel_vel) = oberon_orbit.evaluate_state_at_time(0.0);
    let oberon_pos = uranus_pos + oberon_rel_pos;
    let oberon_vel = uranus_vel + oberon_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(oberon_pos),
        BodyVelocity(oberon_vel),
        CelestialBody {
            physical_radius: oberon_radius,
            mass_kg: 3.01e21,
        },
        oberon_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 5.4015e-6, // Tidally locked
        },
        NavTarget {
            name: "Oberon",
            classification: "Heavily Impacted Outer Ice Moon",
            radius_m: oberon_radius,
        },
        BodyTextureStreamable {
            texture_path: oberon_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(oberon_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.80, 0.80, 0.80, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 60.0,
        },
        Transform::from_xyz(oberon_pos.x as f32, oberon_pos.y as f32, oberon_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(oberon_radius as f32)),
    ));

    // 9. NEPTUNE
    let neptune_radius = 24_622_000.0;
    let neptune_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, neptune_texture, 0.50, None);
    let neptune_orbit = crate::ephemeris::NEPTUNE_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (neptune_pos, neptune_vel) = neptune_orbit.evaluate_state_at_time(0.0);
    let (nep_base_rot, nep_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(299.36, 43.46, 253.18, 536.312_849_2, j2000_days);
    let (nep_rot_state, nep_init_rot) = AxialRotationState::from_epoch(nep_base_rot, nep_spin_rad);
    let neptune_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(neptune_pos),
        BodyVelocity(neptune_vel),
        CelestialBody {
            physical_radius: neptune_radius,
            mass_kg: 1.0241e26,
        },
        neptune_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.0834e-4, // 16h 6m (57,996 s) Neptunian day
        },
        nep_rot_state,
        NavTarget {
            name: "Neptune",
            classification: "Deep Azure Ice Giant",
            radius_m: neptune_radius,
        },
        BodyTextureStreamable {
            texture_path: neptune_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(neptune_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(1.0, 1.0, 1.0, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 72.0,
        },
        Transform::from_xyz(neptune_pos.x as f32, neptune_pos.y as f32, neptune_pos.z as f32)
            .with_rotation(nep_init_rot)
            .with_scale(Vec3::splat(neptune_radius as f32)),
    )).insert(RayTracedCelestialBody { envelope_multiplier: 1.05 }).with_children(|parent| {
        let neptune_gpu = crate::atmosphere::AtmosphereGpuProfile::from(atmo_luts.neptune.profile);
        let atmo_mat = celestial_mats.atmosphere.add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData {
                color_and_alpha: Vec4::new(0.20, 0.45, 1.0, 1.0),
                sun_dir_and_twilight: Vec4::new(0.0, 0.0, 1.0, 1.0),
                rayleigh_beta_and_h: neptune_gpu.rayleigh_beta_and_h,
                mie_scatter_and_h: neptune_gpu.mie_scatter_and_h,
                mie_ext_and_g: neptune_gpu.mie_ext_and_g,
                abs_beta_and_center: neptune_gpu.abs_beta_and_center,
                abs_width_sun_rad_scale: neptune_gpu.abs_width_sun_rad_scale,
                ..default()
            },
            transmittance_lut: atmo_luts.neptune.transmittance_lut.clone(),
            multiscatter_lut: atmo_luts.neptune.multiscatter_lut.clone(),
        });
        parent.spawn((
            PlanetaryAtmosphere { profile: atmo_luts.neptune.profile },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(atmo_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.20, 0.45, 1.0, 1.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 72.0,
            },
            Transform::IDENTITY,
        ));
    }).id();

    // 9a. PROTEUS (Neptune VIII - Heavily Cratered Irregular Inner Moon)
    let proteus_radius = 210_000.0;
    let proteus_semi_major = 117_647_000.0;
    let proteus_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, proteus_texture, 0.90, None);
    // Triaxial dimensions: 424 x 390 x 396 km (semi-axes: a=212km, b=195km, c=198km)
    let proteus_ellipsoid = EllipsoidRadii::new(212_000.0, 195_000.0, 198_000.0);
    let proteus_scale = proteus_ellipsoid.shape_scale(proteus_radius) * (proteus_radius as f32);
    let proteus_inc: f64 = 0.009145; // 0.524 deg
    let proteus_mean_anomaly: f64 = 0.45;
    let proteus_orbit = KeplerOrbit::circular(
        Some(neptune_entity),
        proteus_semi_major,
        proteus_inc,
        96_967.0, // 1.1223 d
        proteus_mean_anomaly,
    );
    let (proteus_rel_pos, proteus_rel_vel) = proteus_orbit.evaluate_state_at_time(0.0);
    let proteus_pos = neptune_pos + proteus_rel_pos;
    let proteus_vel = neptune_vel + proteus_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(proteus_pos),
        BodyVelocity(proteus_vel),
        CelestialBody {
            physical_radius: proteus_radius,
            mass_kg: 4.4e19,
        },
        proteus_ellipsoid,
        proteus_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 6.4797e-5, // Tidally locked
        },
        NavTarget {
            name: "Proteus",
            classification: "Massive Irregular Dark Inner Moon",
            radius_m: proteus_radius,
        },
        BodyTextureStreamable {
            texture_path: proteus_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(proteus_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.60, 0.60, 0.60, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 51.0,
        },
        Transform::from_xyz(proteus_pos.x as f32, proteus_pos.y as f32, proteus_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(proteus_scale),
    ));

    // 9b. TRITON (Neptune I - Captured Kuiper Belt Dwarf Planet & Nitrogen Geyser Moon)
    let triton_radius = 1_353_400.0;
    let triton_semi_major = 354_759_000.0;
    let triton_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, triton_texture, 0.70, None);
    // Triton has a famous retrograde orbit inclined at 156.885 degrees (2.73815 rad) relative to Neptune's orbital plane
    let triton_inc: f64 = 2.738150;
    let triton_mean_anomaly: f64 = 1.25;
    let triton_orbit = KeplerOrbit::circular(
        Some(neptune_entity),
        triton_semi_major,
        triton_inc,
        507_760.0, // 5.87685 d (Retrograde orbit)
        triton_mean_anomaly,
    );
    let (triton_rel_pos, triton_rel_vel) = triton_orbit.evaluate_state_at_time(0.0);
    let triton_pos = neptune_pos + triton_rel_pos;
    let triton_vel = neptune_vel + triton_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(triton_pos),
        BodyVelocity(triton_vel),
        CelestialBody {
            physical_radius: triton_radius,
            mass_kg: 2.139e22,
        },
        triton_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: -1.2374e-5, // Synchronous tidally locked retrograde rotation
        },
        NavTarget {
            name: "Triton",
            classification: "Cryovolcanic Nitrogen Ice Moon (Captured Dwarf Planet)",
            radius_m: triton_radius,
        },
        BodyTextureStreamable {
            texture_path: triton_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(triton_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.92, 0.90, 0.88, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 38.0,
        },
        Transform::from_xyz(triton_pos.x as f32, triton_pos.y as f32, triton_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(triton_radius as f32)),
    ));

    // 9c. NEREID (Neptune II - Highly Eccentric Outer Ocean-Ice Moon)
    let nereid_radius = 178_500.0;
    let nereid_semi_major = 5_513_818_000.0;
    let nereid_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, nereid_texture, 0.85, None);
    let nereid_inc: f64 = 0.1262; // 7.23 deg relative to Neptune's orbit
    let nereid_mean_anomaly: f64 = 2.15;
    let nereid_orbit = KeplerOrbit::eccentric(
        Some(neptune_entity),
        nereid_semi_major,
        0.7507, // Highly eccentric outer moon (e = 0.75).
        nereid_inc,
        0.0,
        0.0,
        31_116_096.0, // 360.14 d
        nereid_mean_anomaly,
    );
    let (nereid_rel_pos, nereid_rel_vel) = nereid_orbit.evaluate_state_at_time(0.0);
    let nereid_pos = neptune_pos + nereid_rel_pos;
    let nereid_vel = neptune_vel + nereid_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(nereid_pos),
        BodyVelocity(nereid_vel),
        CelestialBody {
            physical_radius: nereid_radius,
            mass_kg: 2.7e19,
        },
        nereid_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.515e-4, // Fast non-synchronous rotation (~11.52 hours)
        },
        NavTarget {
            name: "Nereid",
            classification: "Highly Eccentric Outer Ocean-Ice Moon",
            radius_m: nereid_radius,
        },
        BodyTextureStreamable {
            texture_path: nereid_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(nereid_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 50.0,
        },
        Transform::from_xyz(nereid_pos.x as f32, nereid_pos.y as f32, nereid_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(nereid_radius as f32)),
    ));

    // 10. PLUTO & CHARON BINARY DWARF PLANET SYSTEM
    let pluto_radius = 1_188_300.0;
    let pluto_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, pluto_texture, 0.80, None);
    let pluto_orbit = crate::ephemeris::PLUTO_JPL.to_kepler_orbit(Some(sol_entity), j2000_days);
    let (pluto_pos, pluto_vel) = pluto_orbit.evaluate_state_at_time(0.0);
    let (pluto_base_rot, pluto_spin_rad) =
        crate::ephemeris::iau_planet_axial_state_at_epoch(132.993, -6.163, 302.695, 56.362_522_5, j2000_days);
    let (pluto_rot_state, pluto_init_rot) = AxialRotationState::from_epoch(pluto_base_rot, pluto_spin_rad);
    let pluto_entity = commands.spawn((
        UniverseEntity,
        UniversalPosition(pluto_pos),
        BodyVelocity(pluto_vel),
        CelestialBody {
            physical_radius: pluto_radius,
            mass_kg: 1.303e22,
        },
        pluto_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.139e-5, // 6.387 d
        },
        pluto_rot_state,
        NavTarget {
            name: "Pluto",
            classification: "Dwarf Planet (Kuiper Belt)",
            radius_m: pluto_radius,
        },
        BodyTextureStreamable {
            texture_path: pluto_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(pluto_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.90, 0.85, 0.80, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 44.0,
        },
        Transform::from_xyz(pluto_pos.x as f32, pluto_pos.y as f32, pluto_pos.z as f32)
            .with_rotation(pluto_init_rot)
            .with_scale(Vec3::splat(pluto_radius as f32)),
    )).id();

    // 10b. CHARON (Major Moon & Binary Companion of Pluto)
    let charon_radius = 606_000.0;
    let charon_semi_major = 19_591_000.0; // 19,591 km
    let charon_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, charon_texture, 0.82, None);
    let charon_inc: f64 = 0.001;
    let charon_mean_anomaly: f64 = 0.80;
    let charon_orbit = KeplerOrbit::circular(
        Some(pluto_entity),
        charon_semi_major,
        charon_inc,
        551_856.0, // 6.387 d
        charon_mean_anomaly,
    );
    let (charon_rel_pos, charon_rel_vel) = charon_orbit.evaluate_state_at_time(0.0);
    let charon_pos = pluto_pos + charon_rel_pos;
    let charon_vel = pluto_vel + charon_rel_vel;
    commands.spawn((
        UniverseEntity,
        UniversalPosition(charon_pos),
        BodyVelocity(charon_vel),
        CelestialBody {
            physical_radius: charon_radius,
            mass_kg: 1.586e21,
        },
        charon_orbit,
        SatelliteOrbit,
        AxialRotation {
            speed_rad_per_sec: 1.139e-5, // Tidally locked
        },
        NavTarget {
            name: "Charon",
            classification: "Binary Companion Moon of Pluto",
            radius_m: charon_radius,
        },
        BodyTextureStreamable {
            texture_path: charon_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(charon_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 40.0,
        },
        Transform::from_xyz(charon_pos.x as f32, charon_pos.y as f32, charon_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(charon_radius as f32)),
    ));

    // Attach NASA/JPL zonal J2 oblateness harmonics to oblate planets
    // (evaluated analytically within 10 R_ref -> authentic nodal precession in low planetary orbits)
    commands
        .entity(earth_entity)
        .insert(GravityHarmonics::oblate(1.082_626_7e-3, 6_378_137.0));
    commands
        .entity(mars_entity)
        .insert(GravityHarmonics::oblate(1.960_45e-3, 3_396_190.0));
    commands
        .entity(jupiter_entity)
        .insert(GravityHarmonics::oblate(1.469_66e-2, 71_492_000.0));
    commands
        .entity(saturn_entity)
        .insert(GravityHarmonics::oblate(1.629_07e-2, 60_268_000.0));
    commands
        .entity(uranus_entity)
        .insert(GravityHarmonics::oblate(3.510_7e-3, 25_559_000.0));
    commands
        .entity(neptune_entity)
        .insert(GravityHarmonics::oblate(3.536e-3, 24_764_000.0));

    // 11. HAUMEA (Fast-Spinning Ringed Triaxial Ellipsoid Dwarf Planet — Ortiz et al. 2017 ring at 2,287 km)
    let haumea_mean_r = 816_000.0;
    let haumea_ellipsoid = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
    // Exact uniform-ellipsoid quadrupole harmonics: J2 ~ 0.2324, C22 ~ 0.04671 (Ortiz et al. 2017 / Winter et al. 2019)
    let haumea_harmonics = GravityHarmonics::from_ellipsoid(&haumea_ellipsoid, haumea_mean_r);
    let haumea_scale = haumea_ellipsoid.shape_scale(haumea_mean_r) * (haumea_mean_r as f32);
    let haumea_semi_major = 6_465_300_000_000.0; // 43.218 AU
    // Real Haumea ring (Ortiz et al. 2017, Nature): 70 km dense crystalline water-ice ring centered at 2,287 km
    // in the equatorial plane (3:1 spin-orbit resonance, tau ~ 0.50), with soft icy dust skirts spanning 2,210..2,364 km.
    let haumea_ring_in_m = 2_210_000.0_f64;
    let haumea_ring_out_m = 2_364_000.0_f64;
    let haumea_ring_in_mult = (haumea_ring_in_m / haumea_mean_r) as f32;
    let haumea_ring_out_mult = (haumea_ring_out_m / haumea_mean_r) as f32;
    let haumea_ell_inv = (DVec3::splat(haumea_mean_r) / haumea_ellipsoid.radii).as_vec3();
    let haumea_ring_mat = celestial_mats.ring.add(RelativisticRingMaterial {
        uniform_data: PlanetRingUniformData {
            sun_dir_and_intensity: Vec4::new(-1.0, 0.0, 0.0, 1.0),
            radii_and_planet_r: Vec4::new(
                haumea_ring_in_m as f32,
                haumea_ring_out_m as f32,
                haumea_mean_r as f32,
                0.88,
            ),
            inv_rot_quat: Vec4::W,
            flight_dir_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            doppler_params: Vec4::new(32.0, 1.0, 1.0, 0.0), // style = 1.0 -> crystalline water-ice ring
            sun_dir_local_and_pad: Vec4::new(-1.0, 0.0, 0.0, 0.0),
            ellipsoid_inv_scale_and_pad: haumea_ell_inv.extend(0.0),
            ..default()
        },
        ring_texture,
    });
    let haumea_mat = make_raytraced_planet_mat(
        &mut celestial_mats.planet,
        haumea_texture,
        0.70,
        Some((haumea_ring_in_m as f32, haumea_ring_out_m as f32, 0.55)),
    );
    let haumea_inc: f64 = 0.4920; // 28.19 deg inclination
    let haumea_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(205.5, 8_966_000_000.0, j2000_days);
    let haumea_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        haumea_semi_major,
        0.1912, // High eccentricity (perihelion 34.95 AU, aphelion 51.48 AU)
        haumea_inc,
        2.1275, // Longitude of ascending node (121.90 deg)
        4.1923, // Argument of periapsis (240.21 deg)
        8_966_000_000.0, // 284.12 y
        haumea_mean_anomaly,
    );
    let (haumea_pos, haumea_vel) = haumea_orbit.evaluate_state_at_time(0.0);
    // Authentic tilted spin pole (coplanar with Hi'iaka & Haumea's ring plane)
    let haumea_base_rot = bevy::math::DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.48, 0.0, 0.22);
    let (haumea_rot_state, haumea_init_rot) = AxialRotationState::from_epoch(haumea_base_rot, 0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(haumea_pos),
        BodyVelocity(haumea_vel),
        CelestialBody {
            physical_radius: haumea_mean_r,
            mass_kg: 4.006e21,
        },
        haumea_ellipsoid,
        haumea_orbit,
        AxialRotation {
            speed_rad_per_sec: 4.456e-4, // Rapid 3.9155 hours spin
        },
        haumea_rot_state,
        NavTarget {
            name: "Haumea",
            classification: "Ringed Triaxial Dwarf Planet",
            radius_m: haumea_mean_r,
        },
        BodyTextureStreamable {
            texture_path: haumea_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(haumea_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.98, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 32.0,
        },
        Transform::from_xyz(haumea_pos.x as f32, haumea_pos.y as f32, haumea_pos.z as f32)
            .with_rotation(haumea_init_rot)
            .with_scale(haumea_scale),
    )).insert((
        RayTracedCelestialBody { envelope_multiplier: 2.15 },
        haumea_harmonics,
    )).with_children(|parent| {
        parent.spawn((
            PlanetaryRing {
                inner_mult: haumea_ring_in_mult,
                outer_mult: haumea_ring_out_mult,
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(haumea_ring_mat),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.92, 0.96, 1.0, 0.88),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 32.0,
            },
            Transform::IDENTITY,
        ));
    });

    // 12. MAKEMAKE (Classical Kuiper Belt Dwarf Planet)
    let makemake_radius = 715_000.0;
    let makemake_semi_major = 6_850_000_000_000.0; // 45.79 AU
    let makemake_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, makemake_texture, 0.85, None);
    let makemake_inc: f64 = 0.5055; // 28.96 deg inclination
    let makemake_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(152.9, 9_779_000_000.0, j2000_days);
    let makemake_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        makemake_semi_major,
        0.1613, // Moderate-high eccentricity (perihelion 38.40 AU, aphelion 53.18 AU)
        makemake_inc,
        1.3893, // Longitude of ascending node (79.60 deg)
        5.1836, // Argument of periapsis (297.00 deg)
        9_779_000_000.0, // 309.88 y
        makemake_mean_anomaly,
    );
    let (makemake_pos, makemake_vel) = makemake_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(makemake_pos),
        BodyVelocity(makemake_vel),
        CelestialBody {
            physical_radius: makemake_radius,
            mass_kg: 3.1e21,
        },
        makemake_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.64e-5, // 22.83 hours
        },
        NavTarget {
            name: "Makemake",
            classification: "Dwarf Planet (Kuiper Belt)",
            radius_m: makemake_radius,
        },
        BodyTextureStreamable {
            texture_path: makemake_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(makemake_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.92, 0.82, 0.75, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 30.0,
        },
        Transform::from_xyz(makemake_pos.x as f32, makemake_pos.y as f32, makemake_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(makemake_radius as f32)),
    ));

    // 13. ERIS (Most Massive Scattered Disc Dwarf Planet)
    let eris_radius = 1_163_000.0;
    let eris_semi_major = 10_140_000_000_000.0; // 67.78 AU
    let eris_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, eris_texture, 0.75, None);
    let eris_inc: f64 = 0.7686; // 44.04 deg high inclination
    let eris_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(197.6, 17_610_000_000.0, j2000_days);
    let eris_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        eris_semi_major,
        0.4407, // Extreme eccentricity (perihelion 37.91 AU, aphelion 97.65 AU)
        eris_inc,
        0.6274, // Longitude of ascending node (35.95 deg)
        2.6459, // Argument of periapsis (151.60 deg)
        17_610_000_000.0, // 558.04 y
        eris_mean_anomaly,
    );
    let (eris_pos, eris_vel) = eris_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(eris_pos),
        BodyVelocity(eris_vel),
        CelestialBody {
            physical_radius: eris_radius,
            mass_kg: 1.66e22,
        },
        eris_orbit,
        AxialRotation {
            speed_rad_per_sec: 2.808e-6, // 25.9 d
        },
        NavTarget {
            name: "Eris",
            classification: "Scattered Disc Dwarf Planet",
            radius_m: eris_radius,
        },
        BodyTextureStreamable {
            texture_path: eris_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(eris_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.95, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 30.0,
        },
        Transform::from_xyz(eris_pos.x as f32, eris_pos.y as f32, eris_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(eris_radius as f32)),
    ));

    // 14. GONGGONG (Resonant Trans-Neptunian Dwarf Planet)
    let gonggong_radius = 615_000.0;
    let gonggong_semi_major = 10_080_000_000_000.0; // 67.38 AU
    let gonggong_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, gonggong_texture, 0.88, None);
    let gonggong_inc: f64 = 0.5358; // 30.70 deg inclination
    let gonggong_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(105.0, 17_450_000_000.0, j2000_days);
    let gonggong_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        gonggong_semi_major,
        0.5000, // Very high eccentricity (perihelion 33.69 AU, aphelion 101.07 AU)
        gonggong_inc,
        5.8783, // Longitude of ascending node (336.80 deg)
        3.6163, // Argument of periapsis (207.20 deg)
        17_450_000_000.0, // 553.1 y
        gonggong_mean_anomaly,
    );
    let (gonggong_pos, gonggong_vel) = gonggong_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(gonggong_pos),
        BodyVelocity(gonggong_vel),
        CelestialBody {
            physical_radius: gonggong_radius,
            mass_kg: 1.75e21,
        },
        gonggong_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.79e-5, // 22.4 hours
        },
        NavTarget {
            name: "Gonggong",
            classification: "Scattered Disc Dwarf Planet",
            radius_m: gonggong_radius,
        },
        BodyTextureStreamable {
            texture_path: gonggong_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(gonggong_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.92, 0.65, 0.60, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 30.0,
        },
        Transform::from_xyz(gonggong_pos.x as f32, gonggong_pos.y as f32, gonggong_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(gonggong_radius as f32)),
    ));

    // 15. SEDNA (Detached Inner Oort Cloud Dwarf Planet)
    let sedna_radius = 498_000.0;
    let sedna_semi_major = 75_700_000_000_000.0; // 506 AU
    let sedna_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, sedna_texture, 0.85, None);
    let sedna_inc: f64 = 0.2082; // 11.93 deg inclination
    let sedna_mean_anomaly: f64 =
        crate::ephemeris::propagate_j2000_mean_anomaly_rad(357.6, 359_800_000_000.0, j2000_days);
    let sedna_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        sedna_semi_major,
        0.8550, // Ultra-high eccentricity (perihelion 73.37 AU, aphelion 938.63 AU)
        sedna_inc,
        2.5220, // Longitude of ascending node (144.50 deg)
        5.4350, // Argument of periapsis (311.40 deg)
        359_800_000_000.0, // 11,400 y
        sedna_mean_anomaly,
    );
    let (sedna_pos, sedna_vel) = sedna_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(sedna_pos),
        BodyVelocity(sedna_vel),
        CelestialBody {
            physical_radius: sedna_radius,
            mass_kg: 2.0e21,
        },
        sedna_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.699e-4, // 10.27 hours
        },
        NavTarget {
            name: "Sedna",
            classification: "Detached Trans-Neptunian Dwarf Planet",
            radius_m: sedna_radius,
        },
        BodyTextureStreamable {
            texture_path: sedna_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(sedna_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.95, 0.55, 0.45, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 12.0,
        },
        Transform::from_xyz(sedna_pos.x as f32, sedna_pos.y as f32, sedna_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(sedna_radius as f32)),
    ));

    // 16. FARFAROUT (Farthest Observed Solar System Body)
    let farfarout_radius = 200_000.0;
    let farfarout_semi_major = 19_747_000_000_000.0; // 132 AU
    let farfarout_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, farfarout_texture, 0.90, None);
    let farfarout_inc: f64 = 0.3246; // 18.6 deg inclination
    let farfarout_mean_anomaly: f64 = 2.80;
    let farfarout_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        farfarout_semi_major,
        0.6550, // Extreme eccentricity (perihelion 45.54 AU, aphelion 218.46 AU)
        farfarout_inc,
        2.2428, // Longitude of ascending node (128.50 deg)
        5.9341, // Argument of periapsis (340.00 deg)
        31_557_600_000.0, // ~1000 y
        farfarout_mean_anomaly,
    );
    let (farfarout_pos, farfarout_vel) = farfarout_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(farfarout_pos),
        BodyVelocity(farfarout_vel),
        CelestialBody {
            physical_radius: farfarout_radius,
            mass_kg: 3.0e19,
        },
        farfarout_orbit,
        AxialRotation {
            speed_rad_per_sec: 7.272e-5, // 24.0 hours
        },
        NavTarget {
            name: "Farfarout",
            classification: "Extreme Trans-Neptunian Object",
            radius_m: farfarout_radius,
        },
        BodyTextureStreamable {
            texture_path: farfarout_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(farfarout_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.85, 0.85, 0.85, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 20.0,
        },
        Transform::from_xyz(farfarout_pos.x as f32, farfarout_pos.y as f32, farfarout_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(farfarout_radius as f32)),
    ));

    // 17. PLANET NINE (Hypothetical Outer Ice Giant)
    let planet9_radius = 15_000_000.0; // ~2.35 Earth radii
    let planet9_semi_major = 68_815_000_000_000.0; // 460 AU
    let planet9_mat = make_raytraced_planet_mat(&mut celestial_mats.planet, planet9_texture, 0.65, None);
    let planet9_inc: f64 = 0.3491; // 20.0 deg inclination
    let planet9_mean_anomaly: f64 = 4.10;
    let planet9_orbit = KeplerOrbit::eccentric(
        Some(sol_entity),
        planet9_semi_major,
        0.6000, // High eccentricity (perihelion 184 AU, aphelion 736 AU)
        planet9_inc,
        1.8326, // Longitude of ascending node (105.00 deg)
        2.6180, // Argument of periapsis (150.00 deg)
        309_260_000_000.0, // ~9,800 y
        planet9_mean_anomaly,
    );
    let (planet9_pos, planet9_vel) = planet9_orbit.evaluate_state_at_time(0.0);
    commands.spawn((
        UniverseEntity,
        UniversalPosition(planet9_pos),
        BodyVelocity(planet9_vel),
        CelestialBody {
            physical_radius: planet9_radius,
            mass_kg: 3.0e25, // ~5 Earth masses
        },
        planet9_orbit,
        AxialRotation {
            speed_rad_per_sec: 1.09e-4, // 16 hours
        },
        NavTarget {
            name: "Planet Nine",
            classification: "Hypothetical Outer Ice Giant",
            radius_m: planet9_radius,
        },
        BodyTextureStreamable {
            texture_path: planet9_path,
            current_tier: PlanetLodTier::LowRes,
        },
        Mesh3d(sphere_mesh.clone()),
        MeshMaterial3d(planet9_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.55, 0.75, 0.95, 1.0),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 25.0,
        },
        Transform::from_xyz(planet9_pos.x as f32, planet9_pos.y as f32, planet9_pos.z as f32)
            .with_rotation(Quat::IDENTITY)
            .with_scale(Vec3::splat(planet9_radius as f32)),
    ));

    // =========================================================================
    // NEAREST CONFIRMED REAL COMPACT OBJECTS (ICRS J2000 -> J2000 ECLIPTIC)
    // Positioned at their authentic real-world astronomical coordinates & distances
    // relative to the Solar System (Sol at origin, +X Vernal Equinox, +Y North Ecliptic Pole).
    // =========================================================================
    let ly = crate::gr::LIGHT_YEAR_METERS;

    // 18. RX J1856.5-3754 — Closest Confirmed Neutron Star (~401.2 ly / 123 pc, Corona Australis)
    //     ICRS J2000: RA 18h 56m 35.41s (284.14754°), Dec -37° 54' 35.8" (-37.90994°)
    //     Walter et al. (2010) HST parallax; Tiengo & Mereghetti (2007) XMM-Newton period P = 7.055 s
    //     Mass ~1.40 M_sun (r_s = 4.13 km), R = 11.5 km (r_s/R = 0.360 -> >210° bent crust visibility)
    //     Rendered seamlessly inside the Single Unified Relativistic Sky & Geodesic Pass (`UnifiedSkyCurvedDome`).
    let rxj_pos = crate::ephemeris::icrs_j2000_to_bevy_position(284.14754, -37.90994, 401.17 * ly);
    let rxj_mass = 1.40 * crate::gr::SOLAR_MASS_KG;
    let rxj_radius = 11_500.0; // 11.5 km
    commands.spawn((
        UniverseEntity,
        UniversalPosition(rxj_pos),
        BodyVelocity(DVec3::ZERO),
        CelestialBody {
            physical_radius: rxj_radius,
            mass_kg: rxj_mass,
        },
        AxialRotation {
            speed_rad_per_sec: (std::f64::consts::TAU / 7.055) as f32, // Real 7.055 s rotation period
        },
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::NeutronStar,
            mass_kg: rxj_mass,
            kerr_spin: 0.08, // Isolated cooling thermal neutron star (subtle polar glow, 700,000 K crust)
            accretion_inner_m: 0.0,
            accretion_outer_m: 0.0,
        },
        RayTracedCelestialBody {
            envelope_multiplier: 16.5,
        },
        NavTarget {
            name: "RX J1856.5-3754",
            classification: "Closest Neutron Star (1.40 M☉ • 401 ly)",
            radius_m: rxj_radius,
        },
        Transform::from_rotation(Quat::from_rotation_z(0.24)).with_scale(Vec3::splat(rxj_radius as f32)),
    ));

    // 19. GAIA BH1 — Closest Confirmed Black Hole (~1,558 ly / 477.6 pc, Ophiuchus)
    //     ICRS J2000: RA 17h 28m 41.09s (262.17121°), Dec -00° 34' 51.5" (-0.58097°)
    //     El-Badry et al. (2023) Gaia DR3 astrometry: M = 9.62 M_sun -> r_s = 28.41 km, shadow = 73.8 km.
    //     Truly dormant stellar-mass black hole (no luminous accretion disk): pure Event Horizon shadow,
    //     Einstein gravitational lensing ring, extreme tidal gradient, & real horizon crossing.
    //     Rendered seamlessly inside `UnifiedSkyCurvedDome` (zero two-layer boundary).
    let gaia_bh1_pos = crate::ephemeris::icrs_j2000_to_bevy_position(262.17121, -0.58097, 1_558.0 * ly);
    let gaia_bh1_mass = 9.62 * crate::gr::SOLAR_MASS_KG;
    let gaia_bh1_rs = crate::gr::schwarzschild_radius_m(gaia_bh1_mass, REAL_C); // 28.41 km
    commands.spawn((
        UniverseEntity,
        UniversalPosition(gaia_bh1_pos),
        BodyVelocity(DVec3::ZERO),
        CelestialBody {
            physical_radius: gaia_bh1_rs,
            mass_kg: gaia_bh1_mass,
        },
        crate::raytrace::GravitatingCompactObject {
            kind: crate::gr::CompactObjectKind::BlackHole,
            mass_kg: gaia_bh1_mass,
            kerr_spin: 0.15,
            accretion_inner_m: 0.0, // Dormant detached binary black hole (no active accretion disk)
            accretion_outer_m: 0.0,
        },
        RayTracedCelestialBody {
            envelope_multiplier: 24.5,
        },
        NavTarget {
            name: "Gaia BH1",
            classification: "Closest Black Hole (9.62 M☉ • 1,558 ly)",
            radius_m: gaia_bh1_rs,
        },
        Transform::from_scale(Vec3::splat(gaia_bh1_rs as f32)),
    ));

    // 20. SAGITTARIUS A* — Supermassive Black Hole at the Milky Way Galactic Center (26,670 ly / 8,178 pc)
    //     ICRS J2000: RA 17h 45m 40.04s (266.41683°), Dec -29° 00' 28.1" (-29.00781°)
    //     GRAVITY Collaboration (2022): M = 4.297 × 10^6 M_sun -> r_s = 12.69 million km (~18.2 R_sun),
    //     shadow diameter ~66 million km (~0.44 AU). EHT (2022) favored high prograde Kerr spin (a* ~ 0.90)
    //     with a warm golden-amber Advection-Dominated Accretion Flow (ADAF) 3D torus, surrounded by our
    //     4,000-star Bahcall-Wolf Nuclear Star Cluster — all rendered in ONE unified curved-sky pass.
    let sgra_pos = crate::stars::sgra_universal_position_m();
    let sgra_mass = 4.297e6 * crate::gr::SOLAR_MASS_KG;
    let sgra_rs = crate::gr::schwarzschild_radius_m(sgra_mass, REAL_C); // ~12.69M km
    // Orient Sgr A*'s accretion disk at a dramatic ~32 deg viewing inclination from Sol's approach vector
    let sgra_rot = Quat::from_euler(EulerRot::XYZ, 0.56, 0.35, -0.28);
    let sgra_entity = commands
        .spawn((
            UniverseEntity,
            UniversalPosition(sgra_pos),
            BodyVelocity(DVec3::ZERO),
            CelestialBody {
                physical_radius: sgra_rs,
                mass_kg: sgra_mass,
            },
            crate::raytrace::GravitatingCompactObject {
                kind: crate::gr::CompactObjectKind::BlackHole,
                mass_kg: sgra_mass,
                kerr_spin: 0.90,
                // Exact Bardeen-Press-Teukolsky (1972) Kerr prograde ISCO for a* = 0.90 (~1.1604 r_s).
                accretion_inner_m: sgra_rs * crate::gr::kerr_prograde_isco_rs(0.90),
                // Authentic EHT (2022) & VLT GRAVITY luminous RIAF/ADAF plasma zone (~2.3..24 r_g = 1.16..12 r_s):
                // inner glowing torus peaks near the Kerr ISCO and fades smoothly by ~12 r_s (1.02 AU).
                accretion_outer_m: sgra_rs * 12.0,
            },
            RayTracedCelestialBody {
                envelope_multiplier: 25.0,
            },
            NavTarget {
                name: "Sagittarius A*",
                classification: "Supermassive Black Hole (4.30M M☉ • 26.7 kly)",
                radius_m: sgra_rs,
            },
            Transform::from_rotation(sgra_rot).with_scale(Vec3::splat(sgra_rs as f32)),
        ))
        .id();

    // 21. STAR S2 (S0-2) — Relativistic B0-2V Star Orbiting Sagittarius A*.
    //     GRAVITY Collaboration (2018/2020, A&A 636, L5): P = 16.0518 yr, a = 970 AU, e = 0.8846
    //     (pericenter ~112 AU at ~7,650 km/s = 2.55% c), last pericenter t_p = 2018.379
    //     (May 19, 2018 UTC, JD 2458257.9 = J2000 + 6712.9 d), M ~ 14 M_sun, R ~ 7.0 R_sun, T_eff ~ 28,500 K.
    let s2_radius = 7.0 * sol_radius; // ~4.87 million km B0V blue-white supergiant
    let s2_mass = 14.0 * crate::gr::SOLAR_MASS_KG;
    let s2_period_days = 16.0518 * 365.25;
    let s2_m0 = (((j2000_days - 6_712.9) / s2_period_days) * std::f64::consts::TAU)
        .rem_euclid(std::f64::consts::TAU);
    let s2_orbit = KeplerOrbit::eccentric(
        Some(sgra_entity),
        970.0 * super::ASTRONOMICAL_UNIT,
        0.8846,
        134.57_f64.to_radians(),
        228.17_f64.to_radians(),
        66.26_f64.to_radians(),
        s2_period_days * 86_400.0,
        s2_m0,
    )
    // Exact 1PN Schwarzschild GR pericenter advance around Sagittarius A* (~13.0'/orbit, GRAVITY 2020 rosette)
    .with_1pn_gr_precession(sgra_mass);
    let (s2_rel_pos, s2_rel_vel) = s2_orbit.evaluate_state_at_time(0.0);
    let (s2_pos_hi, s2_pos_lo) = crate::coords::two_sum_dvec3(sgra_pos, s2_rel_pos);
    let s2_mat = celestial_mats.sun.add(SolarPhotosphereMaterial {
        uniform_data: SolarUniformData {
            hdr_color: Vec4::new(14.0, 20.0, 42.0, 0.0),
            sol_radii_and_psf: Vec4::new(s2_radius as f32, 0.001, 28_500.0, 0.0020),
            inv_rot_quat: Vec4::W,
            obs_center_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            ..default()
        },
        photosphere_texture: sun_texture.clone(),
        atmo_transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        planck_lut: planck_lut.image.clone(),
    });
    let s2_corona_bb = crate::relativity::blackbody_temperature_to_linear_rgb(28_500.0);
    let s2_corona_hdr = LinearRgba::new(
        s2_corona_bb.red * 2.4,
        s2_corona_bb.green * 2.4,
        s2_corona_bb.blue * 2.4,
        1.0,
    );
    let s2_corona_mat = celestial_mats.corona.add(SolarCoronaMaterial {
        uniform_data: SolarCoronaUniformData {
            hdr_color: Vec4::new(s2_corona_hdr.red, s2_corona_hdr.green, s2_corona_hdr.blue, 1.0),
            corona_radii_and_temp: Vec4::new(
                s2_radius as f32,
                (s2_radius as f32) * SOLAR_CORONA_SCALE,
                0.0,
                28_500.0,
            ),
            doppler_params: Vec4::new(1.0, 0.0, 0.0, 0.0),
            ..default()
        },
        atmo_transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        planck_lut: planck_lut.image.clone(),
    });
    commands
        .spawn((
            UniverseEntity,
            UniversalPosition(s2_pos_hi),
            crate::coords::UniversalPositionResidual(s2_pos_lo),
            BodyVelocity(s2_rel_vel),
            s2_orbit,
            CelestialBody {
                physical_radius: s2_radius,
                mass_kg: s2_mass,
            },
            AxialRotation {
                speed_rad_per_sec: (std::f64::consts::TAU / (2.5 * 86_400.0)) as f32,
            },
            RayTracedCelestialBody {
                envelope_multiplier: 1.40,
            },
            RelativisticOpticsBody {
                base_color: LinearRgba::rgb(14.0, 20.0, 42.0),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 28_500.0,
            },
            NavTarget {
                name: "Star S2",
                classification: "B0V Star (Sgr A* Orbit • e=0.885 • 2.55% c)",
                radius_m: s2_radius,
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(s2_mat),
            Transform::from_scale(Vec3::splat(s2_radius as f32)),
        ))
        .with_children(|parent| {
            parent.spawn((
                SolarCorona,
                Mesh3d(sphere_mesh.clone()),
                MeshMaterial3d(s2_corona_mat),
                RelativisticOpticsBody {
                    base_color: s2_corona_hdr,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: true,
                    rest_temperature_k: 28_500.0,
                },
                Transform::IDENTITY,
            ));
        });

    // 22. STAR S4714 — Fastest Known Star Ever Discovered, Orbiting Sagittarius A*.
    //     Peißker et al. (2020, ApJ 899, 50, Table 1): P = 12.0 yr, a = 852.14 AU (Kepler-consistent with
    //     4.297M M_sun Sgr A*), e = 0.985 -> pericenter r_p = 12.78 AU (~150.7 r_s) at
    //     ~24,335 km/s (~8.12% c), i = 127.7 deg, Omega = 129.3 deg, omega = 357.2 deg,
    //     published pericenter epoch t_p = 2017.29 (April 16, 2017 UTC, JD 2457860.1 = J2000 + 6315.1 d).
    //     Exact 1PN Schwarzschild GR pericenter advance: +1.81 deg/orbit (+108.3 arcmin/orbit).
    //     M ~ 2.0 M_sun, R ~ 2.0 R_sun (~1.39M km), T_eff ~ 10,500 K (diamond blue-white A0V/B9V).
    let s4714_radius = 2.0 * sol_radius;
    let s4714_mass = 2.0 * crate::gr::SOLAR_MASS_KG;
    let s4714_period_days = 12.0 * 365.25;
    let s4714_m0 = (((j2000_days - 6_315.1) / s4714_period_days) * std::f64::consts::TAU)
        .rem_euclid(std::f64::consts::TAU);
    let s4714_orbit = KeplerOrbit::eccentric(
        Some(sgra_entity),
        852.14 * super::ASTRONOMICAL_UNIT,
        0.985,
        127.7_f64.to_radians(),
        129.3_f64.to_radians(),
        357.2_f64.to_radians(),
        s4714_period_days * 86_400.0,
        s4714_m0,
    )
    .with_1pn_gr_precession(sgra_mass);
    let (s4714_rel_pos, s4714_rel_vel) = s4714_orbit.evaluate_state_at_time(0.0);
    let (s4714_pos_hi, s4714_pos_lo) = crate::coords::two_sum_dvec3(sgra_pos, s4714_rel_pos);
    let s4714_bb = crate::relativity::blackbody_temperature_to_linear_rgb(10_500.0);
    let s4714_hdr = Vec4::new(
        s4714_bb.red * 28.0,
        s4714_bb.green * 28.0,
        s4714_bb.blue * 28.0,
        0.0,
    );
    let s4714_mat = celestial_mats.sun.add(SolarPhotosphereMaterial {
        uniform_data: SolarUniformData {
            hdr_color: s4714_hdr,
            sol_radii_and_psf: Vec4::new(s4714_radius as f32, 0.001, 10_500.0, 0.0020),
            inv_rot_quat: Vec4::W,
            obs_center_and_gamma: Vec4::new(0.0, 0.0, -1.0, 1.0),
            ..default()
        },
        photosphere_texture: sun_texture.clone(),
        atmo_transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        planck_lut: planck_lut.image.clone(),
    });
    let s4714_corona_hdr = LinearRgba::new(
        s4714_bb.red * 2.1,
        s4714_bb.green * 2.1,
        s4714_bb.blue * 2.1,
        1.0,
    );
    let s4714_corona_mat = celestial_mats.corona.add(SolarCoronaMaterial {
        uniform_data: SolarCoronaUniformData {
            hdr_color: Vec4::new(
                s4714_corona_hdr.red,
                s4714_corona_hdr.green,
                s4714_corona_hdr.blue,
                1.0,
            ),
            corona_radii_and_temp: Vec4::new(
                s4714_radius as f32,
                (s4714_radius as f32) * SOLAR_CORONA_SCALE,
                0.0,
                10_500.0,
            ),
            doppler_params: Vec4::new(1.0, 0.0, 0.0, 0.0),
            ..default()
        },
        atmo_transmittance_lut: atmo_luts.terra.transmittance_lut.clone(),
        planck_lut: planck_lut.image.clone(),
    });
    commands
        .spawn((
            UniverseEntity,
            UniversalPosition(s4714_pos_hi),
            crate::coords::UniversalPositionResidual(s4714_pos_lo),
            BodyVelocity(s4714_rel_vel),
            s4714_orbit,
            CelestialBody {
                physical_radius: s4714_radius,
                mass_kg: s4714_mass,
            },
            AxialRotation {
                speed_rad_per_sec: (std::f64::consts::TAU / (1.2 * 86_400.0)) as f32,
            },
            RayTracedCelestialBody {
                envelope_multiplier: 1.40,
            },
            RelativisticOpticsBody {
                base_color: LinearRgba::rgb(s4714_hdr.x, s4714_hdr.y, s4714_hdr.z),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 10_500.0,
            },
            NavTarget {
                name: "Star S4714",
                classification: "A0V/B9V Star (Sgr A* Orbit • e=0.985 • 8.12% c)",
                radius_m: s4714_radius,
            },
            Mesh3d(sphere_mesh.clone()),
            MeshMaterial3d(s4714_mat),
            Transform::from_scale(Vec3::splat(s4714_radius as f32)),
        ))
        .with_children(|parent| {
            parent.spawn((
                SolarCorona,
                Mesh3d(sphere_mesh.clone()),
                MeshMaterial3d(s4714_corona_mat),
                RelativisticOpticsBody {
                    base_color: s4714_corona_hdr,
                    base_emissive: LinearRgba::BLACK,
                    is_emissive_star: true,
                    rest_temperature_k: 10_500.0,
                },
                Transform::IDENTITY,
            ));
        });
}

/// Generates a flat ring annulus mesh with inner and outer radii multipliers
#[allow(dead_code)]
pub(crate) fn generate_planetary_ring_mesh(
    meshes: &mut ResMut<Assets<Mesh>>,
    inner_mult: f32,
    outer_mult: f32,
    segments: usize,
) -> Handle<Mesh> {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;

    let mut positions = Vec::with_capacity(segments * 2);
    let mut normals = Vec::with_capacity(segments * 2);
    let mut uvs = Vec::with_capacity(segments * 2);
    let mut colors = Vec::with_capacity(segments * 2);
    let mut indices = Vec::with_capacity(segments * 6);

    for i in 0..segments {
        let frac = i as f32 / segments as f32;
        let angle = frac * 2.0 * std::f32::consts::PI;
        let cos = angle.cos();
        let sin = angle.sin();

        // Inner vertex (maps to U=0.0 in radial alpha texture)
        positions.push([cos * inner_mult, 0.0, sin * inner_mult]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.0, 0.5]);
        colors.push([1.0, 1.0, 1.0, 1.0]);

        // Outer vertex (maps to U=1.0 in radial alpha texture)
        positions.push([cos * outer_mult, 0.0, sin * outer_mult]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([1.0, 0.5]);
        colors.push([1.0, 1.0, 1.0, 1.0]);

        let curr_inner = (i * 2) as u32;
        let curr_outer = curr_inner + 1;
        let next_inner = (((i + 1) % segments) * 2) as u32;
        let next_outer = next_inner + 1;

        indices.push(curr_inner);
        indices.push(curr_outer);
        indices.push(next_outer);

        indices.push(curr_inner);
        indices.push(next_outer);
        indices.push(next_inner);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));

    meshes.add(mesh)
}

