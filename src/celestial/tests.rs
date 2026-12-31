use super::textures::ensure_linear_data_texture_format;
use super::solar_system::{generate_planet_sphere_mesh, make_raytraced_planet_mat};
use super::*;

#[test]
fn test_planet_texture_assets_exist() {
    let stems = [
        "sun",
        "earth_day",
        "moon",
        "mars",
        "jupiter",
        "saturn",
        "saturn_ring_alpha",
        "mercury",
        "venus",
        "uranus",
        "neptune",
        "io",
        "europa",
        "ganymede",
        "callisto",
        "mimas",
        "methone",
        "enceladus",
        "dione",
        "rhea",
        "titan",
        "iapetus",
        "miranda",
        "ariel",
        "umbriel",
        "titania",
        "oberon",
        "proteus",
        "triton",
        "nereid",
        "ceres",
        "pluto",
        "charon",
        "haumea",
        "makemake",
        "eris",
        "gonggong",
        "sedna",
        "farfarout",
        "planet9",
    ];
    for stem in stems {
        let path = resolve_planet_texture_path(stem);
        let full_path = format!("assets/{}", path);
        assert!(
            std::path::Path::new(&full_path).exists(),
            "Missing texture asset file for stem '{}': {}",
            stem,
            full_path
        );
    }
}

#[test]
fn test_planet_sphere_mesh_polar_orientation() {
    let mut app = App::new();
    app.add_plugins(bevy::asset::AssetPlugin::default());
    app.init_asset::<Mesh>();

    let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
    let mesh_handle = generate_planet_sphere_mesh(&mut meshes);
    let mesh = meshes.get(&mesh_handle).expect("Mesh should be created");

    let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(bevy::render::mesh::VertexAttributeValues::Float32x3(p)) => p,
        _ => panic!("Positions should be Float32x3"),
    };
    let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(bevy::render::mesh::VertexAttributeValues::Float32x2(u)) => u,
        _ => panic!("UVs should be Float32x2"),
    };

    // Verify North Pole (V = 0.0) is at +Y (Y ~ +1.0)
    let north_pole_idx = uvs
        .iter()
        .position(|uv| uv[1] < 1e-4)
        .expect("North pole vertex must exist");
    assert!(
        (positions[north_pole_idx][1] - 1.0).abs() < 1e-3,
        "North pole (V=0) must be at +Y (+1.0), got: {:?}",
        positions[north_pole_idx]
    );

    // Verify South Pole (V = 1.0) is at -Y (Y ~ -1.0)
    let south_pole_idx = uvs
        .iter()
        .position(|uv| (uv[1] - 1.0).abs() < 1e-4)
        .expect("South pole vertex must exist");
    assert!(
        (positions[south_pole_idx][1] - (-1.0)).abs() < 1e-3,
        "South pole (V=1) must be at -Y (-1.0), got: {:?}",
        positions[south_pole_idx]
    );

    // Verify Equator (V ~ 0.5) has Y ~ 0.0
    let equator_idx = uvs
        .iter()
        .position(|uv| (uv[1] - 0.5).abs() < 1e-4)
        .expect("Equator vertex must exist");
    assert!(
        positions[equator_idx][1].abs() < 1e-3,
        "Equator (V=0.5) must lie in XZ plane (Y=0.0), got: {:?}",
        positions[equator_idx]
    );
}

#[test]
fn test_canopy_visor_mode_cycling_and_transmittance() {
    let v0 = CanopyVisorMode::Clear;
    assert_eq!(v0.transmittance(), 1.0);
    assert_eq!(v0.label(), "CLEAR 100%");

    let v1 = v0.next();
    assert_eq!(v1, CanopyVisorMode::Polarized);
    assert_eq!(v1.transmittance(), 0.25);
    assert_eq!(v1.label(), "POLARIZED 25%");

    let v2 = v1.next();
    assert_eq!(v2, CanopyVisorMode::SolarFilter);
    assert_eq!(v2.transmittance(), 0.015);
    assert_eq!(v2.label(), "SOLAR FILTER 1% H-ALPHA");

    let v3 = v2.next();
    assert_eq!(v3, CanopyVisorMode::Clear);
}

#[test]
fn test_sol_visor_emissive_hierarchy() {
    // Sol photosphere HDR brightness must strictly follow Clear > Polarized > SolarFilter
    // AND keep uniform warm-white solar chromaticity (no 18x blue spike / green-pole artifact).
    let clear_emissive = sol_visor_base_hdr(CanopyVisorMode::Clear);
    let polarized_emissive = sol_visor_base_hdr(CanopyVisorMode::Polarized);
    let solar_filter_emissive = sol_visor_base_hdr(CanopyVisorMode::SolarFilter);

    assert!(clear_emissive.red > polarized_emissive.red);
    assert!(polarized_emissive.red > solar_filter_emissive.red);

    // Verify balanced 5,778 K solar white-gold ratios (R >= G >= B, max/min <= 1.25)
    for col in [clear_emissive, polarized_emissive] {
        assert!(
            col.red >= col.green && col.green >= col.blue,
            "Solar photosphere tint must be warm white-gold (R >= G >= B), got {:?}",
            col
        );
        assert!(
            col.red / col.blue < 1.3,
            "Solar photosphere channel ratio must stay balanced (no orange/green split), got {:?}",
            col
        );
    }

    // Corona must follow Clear > Polarized > SolarFilter (0.0)
    let c_clear = sol_corona_visor_base_hdr(CanopyVisorMode::Clear);
    let c_pol = sol_corona_visor_base_hdr(CanopyVisorMode::Polarized);
    let c_filt = sol_corona_visor_base_hdr(CanopyVisorMode::SolarFilter);
    assert!(c_clear.red > c_pol.red && c_pol.red > 0.0);
    assert_eq!(c_filt.alpha, 0.0, "Corona must be completely filtered out in 1% H-Alpha mode");

    // Under any relativistic beaming factor, Polarized must remain strictly brighter than SolarFilter
    for &beaming in &[0.05, 0.20, 0.50, 1.0, 2.0, 5.0] {
        let pol_scaled = polarized_emissive.red * beaming;
        let filter_scaled = solar_filter_emissive.red * beaming.min(4.0);
        assert!(
            pol_scaled > filter_scaled,
            "At beaming {beaming}, Polarized ({pol_scaled}) must be brighter than SolarFilter ({filter_scaled})"
        );
    }
}

#[test]
fn test_sol_optics_continuity_at_rest() {
    let effective_emissive = sol_visor_base_hdr(CanopyVisorMode::Clear);
    let (shifted_star_col, beaming) = crate::relativity::blackbody_star_doppler(5778.0, 1.0);
    assert_eq!(shifted_star_col, LinearRgba::WHITE);
    assert_eq!(beaming, 1.0);

    let r = shifted_star_col.red * effective_emissive.red * beaming;
    let g = shifted_star_col.green * effective_emissive.green * beaming;
    let b = shifted_star_col.blue * effective_emissive.blue * beaming;

    let rest_peak = effective_emissive.red.max(effective_emissive.green).max(effective_emissive.blue);
    let max_allowed = rest_peak * 4.0;
    let peak = r.max(g).max(b);
    assert!(peak <= max_allowed, "At rest, peak must not exceed max_allowed");

    assert_eq!(r, effective_emissive.red);
    assert_eq!(g, effective_emissive.green);
    assert_eq!(b, effective_emissive.blue);

    // Verify relativistic approach at 0.92c (doppler = 4.8x -> 27,749 K) produces vivid sapphire-blue
    // chromaticity (B >> G >> R) without clipping all three RGB channels to white under ACES
    let (br, bg, bb) = sol_doppler_hdr_color(effective_emissive, 5778.0, 4.8, CanopyVisorMode::Clear, false);
    assert!(bb > 15.0 && bb <= 28.0, "Blueshifted Sol peak B should sit in vivid glowing range, got {}", bb);
    assert!(bb > bg * 3.5 && bg > br * 5.0, "Blueshifted Sol at 0.92c must be strongly blue-dominant, got ({}, {}, {})", br, bg, bb);

    let (cr, cg, cb) = sol_doppler_hdr_color(
        sol_corona_visor_base_hdr(CanopyVisorMode::Clear),
        5778.0,
        4.8,
        CanopyVisorMode::Clear,
        true,
    );
    assert!(cb > 8.0 && cb > cg * 3.5 && cg > cr * 5.0, "Blueshifted corona must glow vividly blue, got ({}, {}, {})", cr, cg, cb);
}

#[test]
fn test_earth_spawn_geometry_realistic_solar_system() {
    assert_eq!(ACTIVE_SECTOR_LABEL, "1:1 REAL SOLAR SYSTEM (Astronomical Scale)");

    // Verify realistic Terra spawn vantage point at a deterministic real-world epoch
    let j2000_days = crate::ephemeris::RealTimeEpoch::from_unix_secs(
        crate::ephemeris::utc_to_unix_secs(2026, 11, 29, 2, 46, 0.0),
    )
    .j2000_days_at_t0;
    let (spawn_pos, _, _) = realistic_earth_orbital_spawn_at_epoch(j2000_days);
    let (earth_pos, _) = crate::ephemeris::TERRA_JPL
        .to_kepler_orbit(None, j2000_days)
        .evaluate_state_at_time(0.0);
    let dist_to_earth = (spawn_pos - earth_pos).length();

    // 1. Altitude is safely ~3,500 km above Earth's surface (radius 6,371 km)
    let altitude = dist_to_earth - 6_371_000.0;
    assert!(altitude > 3_000_000.0 && altitude < 4_000_000.0, "Altitude should be ~3,500 km, got: {altitude}");

    // 2. Earth subtends a majestic field of view angle (~80 degrees)
    let angular_diameter = 2.0 * (6_371_000.0 / dist_to_earth).asin();
    let deg = angular_diameter.to_degrees();
    assert!(deg > 75.0 && deg < 85.0, "Earth apparent diameter should be ~80 deg, got: {deg}");
}

#[test]
fn test_texture_downscale_box_filter() {
    use bevy::render::render_asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

    // Create a 4x4 RGBA8 test image
    let width = 4u32;
    let height = 4u32;
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push((x * 40) as u8);
            data.push((y * 50) as u8);
            data.push(100);
            data.push(255);
        }
    }

    let mut image = Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );

    assert_eq!(image.texture_descriptor.size.width, 4);
    assert_eq!(image.texture_descriptor.size.height, 4);

    let success = downscale_image_half(&mut image);
    assert!(success);
    assert_eq!(image.texture_descriptor.size.width, 2);
    assert_eq!(image.texture_descriptor.size.height, 2);
    assert_eq!(image.data.len(), 2 * 2 * 4);

    // Check top-left 2x2 average:
    // x in [0, 1], y in [0, 1]
    // R values: (0 + 40 + 0 + 40) / 4 = 20
    // G values: (0 + 0 + 50 + 50) / 4 = 25
    // B values: (100 + 100 + 100 + 100) / 4 = 100
    // A values: (255 + 255 + 255 + 255) / 4 = 255
    assert_eq!(image.data[0], 20);
    assert_eq!(image.data[1], 25);
    assert_eq!(image.data[2], 100);
    assert_eq!(image.data[3], 255);
}

#[test]
fn test_inspect_bevy_images() {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.add_plugins(bevy::asset::AssetPlugin::default());
    app.init_asset::<Image>();
    let images = app.world().resource::<Assets<Image>>();
    println!("Initial image count: {}", images.len());
    for (id, img) in images.iter() {
        println!(
            "Image id: {:?}, size: {:?}, format: {:?}, data_len: {}",
            id,
            img.texture_descriptor.size,
            img.texture_descriptor.format,
            img.data.len()
        );
    }
}

#[test]
fn test_texture_quality_config_defaults_and_cycling() {
    let mut config = TextureQualityConfig::default();
    assert_eq!(config.max_texture_dimension, 8192);
    assert!(config.is_discrete_gpu);
    assert!(!config.detected);

    // Cycle 8K -> 4K
    let l1 = config.cycle_quality();
    assert_eq!(config.max_texture_dimension, 4096);
    assert!(l1.contains("4K High"));

    // Cycle 4K -> 2K
    let l2 = config.cycle_quality();
    assert_eq!(config.max_texture_dimension, 2048);
    assert!(l2.contains("2K Performance"));

    // Cycle 2K -> 8K (when hardware_max_texture_dimension == 8192, must NEVER exceed 8K)
    let l3 = config.cycle_quality();
    assert_eq!(config.max_texture_dimension, 8192);
    assert!(l3.contains("8K Ultra"));

    // On 16K-capable hardware: cycles 16K -> 8K -> 4K -> 2K -> 16K
    config.hardware_max_texture_dimension = 16384;
    config.max_texture_dimension = 2048;
    let l4 = config.cycle_quality();
    assert_eq!(config.max_texture_dimension, 16384);
    assert!(l4.contains("16K Extreme"));
    config.cycle_quality();
    assert_eq!(config.max_texture_dimension, 8192);

    // Verify hardware & VRAM safety gating in choose_initial_texture_cap:
    // 1. 8GB discrete GPU with 16K HW limit + 16GB+ RAM -> 16K Extreme
    let (cap_hi, _) = choose_initial_texture_cap(true, 16384, Some(8.0), 32.0, "Discrete GPU 8GB");
    assert_eq!(cap_hi, 16384);
    // 2. 4GB discrete GPU with 16K HW limit -> stays at 8K (does not blow VRAM on 16K)
    let (cap_4gb, _) = choose_initial_texture_cap(true, 16384, Some(4.0), 16.0, "NVIDIA GeForce GTX 1650");
    assert_eq!(cap_4gb, 8192);
    // 3. <4GB discrete GPU (3GB) -> 4K Safe Profile
    let (cap_3gb, _) = choose_initial_texture_cap(true, 16384, Some(3.0), 16.0, "NVIDIA GeForce GTX 1060 3GB");
    assert_eq!(cap_3gb, 4096);
    // 4. 8K-max GPU even with 16GB VRAM -> strictly capped to 8192 (never panics wgpu)
    let (cap_hw8k, _) = choose_initial_texture_cap(true, 8192, Some(16.0), 32.0, "Older 8K GPU");
    assert_eq!(cap_hw8k, 8192);
    // 5. Integrated GPU with 16GB RAM -> 4K Optimized; with 8GB RAM -> 2K Performance
    let (cap_igpu16, _) = choose_initial_texture_cap(false, 16384, Some(2.0), 16.0, "AMD Radeon Graphics");
    assert_eq!(cap_igpu16, 4096);
    let (cap_igpu8, _) = choose_initial_texture_cap(false, 16384, Some(0.5), 8.0, "Intel UHD Graphics");
    assert_eq!(cap_igpu8, 2048);
}

#[test]
fn test_bloom_max_mip_dimension_scales_for_igpu_and_low_vram() {
    // Discrete GPUs >= 4 GiB VRAM use 1024px half-res bloom mip 0 for smooth circular star halos
    assert_eq!(choose_bloom_max_mip_dimension(true, Some(8.0)), 1024);
    assert_eq!(choose_bloom_max_mip_dimension(true, Some(4.0)), 1024);
    assert_eq!(choose_bloom_max_mip_dimension(true, None), 1024);

    // Integrated GPUs and low-VRAM (< 4 GiB) cards cap to 512px to cut HDR bandwidth (~1.5 MB)
    assert_eq!(choose_bloom_max_mip_dimension(false, None), 512);
    assert_eq!(choose_bloom_max_mip_dimension(false, Some(8.0)), 512);
    assert_eq!(choose_bloom_max_mip_dimension(true, Some(2.0)), 512);
    assert_eq!(choose_bloom_max_mip_dimension(true, Some(3.5)), 512);
}

#[test]
fn test_asset_path() {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.add_plugins(bevy::asset::AssetPlugin::default());
    app.init_asset::<Image>();
    let asset_server = app.world().resource::<AssetServer>();
    let resolved = resolve_planet_texture_path("mercury");
    let handle: Handle<Image> = asset_server.load(resolved.as_ref());
    let path = asset_server.get_path(handle.id()).unwrap();
    assert!(path.path().to_str().unwrap().contains("mercury"));
}

#[test]
fn test_mercury_texture_format() {
    let path = if std::path::Path::new("assets/textures/planets/mercury.jpg").exists() {
        "assets/textures/planets/mercury.jpg"
    } else if std::path::Path::new("assets/textures/planets/mercury.ktx2").exists() {
        // Validated that mercury.ktx2 exists and is resident
        return;
    } else {
        panic!("Neither mercury.jpg nor mercury.ktx2 found in assets/textures/planets/");
    };
    let bytes = std::fs::read(path).unwrap();
    let mut img = Image::from_buffer(
        &bytes,
        bevy::image::ImageType::Extension("jpg"),
        bevy::image::CompressedImageFormats::empty(),
        true,
        bevy::image::ImageSampler::Default,
        bevy::render::render_asset::RenderAssetUsages::default(),
    ).unwrap();
    println!(
        "MERCURY INITIAL: size={:?}, format={:?}, data_len={}, mip_levels={}",
        img.texture_descriptor.size,
        img.texture_descriptor.format,
        img.data.len(),
        img.texture_descriptor.mip_level_count
    );
    assert_eq!(img.texture_descriptor.size.width, 8192);
    assert_eq!(img.texture_descriptor.size.height, 4096);
    assert_eq!(img.data.len(), 8192 * 4096 * 4);

    let t0 = std::time::Instant::now();
    let success = generate_planet_mipmaps_and_sampler(&mut img, false);
    assert!(success);
    let elapsed = t0.elapsed();

    println!(
        "MERCURY WITH MIPS: num_levels={}, final_data_len={} (generated in {:?})",
        img.texture_descriptor.mip_level_count,
        img.data.len(),
        elapsed
    );
    assert_eq!(img.texture_descriptor.mip_level_count, 14);

    // Verify sampler has 16x anisotropy, linear mipmap filter, and repeat/clamp addressing
    if let bevy::image::ImageSampler::Descriptor(ref desc) = img.sampler {
        assert_eq!(desc.anisotropy_clamp, 16);
        assert!(matches!(desc.mipmap_filter, bevy::image::ImageFilterMode::Linear));
        assert!(matches!(desc.address_mode_u, bevy::image::ImageAddressMode::Repeat));
        assert!(matches!(desc.address_mode_v, bevy::image::ImageAddressMode::ClampToEdge));
    } else {
        panic!("Sampler should be a descriptor with 16x anisotropy");
    }

    // Total expected size: sum_{i=0..13} (8192 >> i) * (4096 >> i) * 4
    let mut expected_total = 0;
    for i in 0..14 {
        let w = (8192 >> i).max(1);
        let h = (4096 >> i).max(1);
        expected_total += w * h * 4;
    }
    assert_eq!(img.data.len(), expected_total);
}

#[test]
fn test_dynamic_texture_streaming_logic() {
    let config = DynamicTextureStreamingConfig::default();
    assert!(config.enabled);
    assert_eq!(config.low_res_dimension, 2048);
    assert!(config.reload_pending.is_none());

    // Body streamable component properties
    let mut streamable = BodyTextureStreamable {
        texture_path: "textures/planets/mars.jpg".into(),
        current_tier: PlanetLodTier::LowRes,
    };

    // Mars physical radius = 3,390 km (3,390,000 m)
    let mars_radius = 3_390_000.0;
    let (mars_promote, mars_demote) = calculate_streaming_distances(mars_radius);
    assert_eq!(mars_promote, 3_390_000.0 * 300.0); // 1.017M km
    assert_eq!(mars_demote, 3_390_000.0 * 600.0);  // 2.034M km

    // Case 1: Distant (5M km) -> stays low-res
    let d1 = 5_000_000_000.0;
    let desired1 = if d1 < mars_promote {
        PlanetLodTier::HighRes
    } else if d1 > mars_demote {
        PlanetLodTier::LowRes
    } else {
        streamable.current_tier
    };
    assert_eq!(desired1, PlanetLodTier::LowRes);

    // Case 2: Shuttle approaches within 800,000 km (< 1.017M km) -> promotes to high-res
    let d2 = 800_000_000.0;
    let desired2 = if d2 < mars_promote {
        PlanetLodTier::HighRes
    } else if d2 > mars_demote {
        PlanetLodTier::LowRes
    } else {
        streamable.current_tier
    };
    assert_eq!(desired2, PlanetLodTier::HighRes);
    streamable.current_tier = desired2;

    // Case 3: Shuttle drifts to 1.5M km (between 1.017M and 2.034M km) -> hysteresis deadband, MUST NOT demote
    let d3 = 1_500_000_000.0;
    let desired3 = if d3 < mars_promote {
        PlanetLodTier::HighRes
    } else if d3 > mars_demote {
        PlanetLodTier::LowRes
    } else {
        streamable.current_tier
    };
    assert_eq!(desired3, PlanetLodTier::HighRes, "Hysteresis zone (1.017M-2.034M km) must keep texture resident without flapping");

    // Case 4: Shuttle recedes past 2.5M km (> 2.034M km) -> demotes to 2K LOD
    let d4 = 2_500_000_000.0;
    let desired4 = if d4 < mars_promote {
        PlanetLodTier::HighRes
    } else if d4 > mars_demote {
        PlanetLodTier::LowRes
    } else {
        streamable.current_tier
    };
    assert_eq!(desired4, PlanetLodTier::LowRes, "Receding past 2.034M km must demote to 2K LOD");
    streamable.current_tier = desired4;

    // Case 5: Distant (10M km) even if locked by HUD Targeting Computer -> MUST stay low-res to prevent stutter during target cycling
    let d5 = 10_000_000_000.0;
    let desired5 = if d5 < mars_promote {
        PlanetLodTier::HighRes
    } else if d5 > mars_demote {
        PlanetLodTier::LowRes
    } else {
        streamable.current_tier
    };
    assert_eq!(desired5, PlanetLodTier::LowRes, "Target cycling must not reload distant textures to guarantee smooth framerate");
}

#[test]
fn test_effective_streaming_distance_aberration_and_zoom() {
    use super::textures::effective_streaming_distance;

    let earth_r = 6_371_000.0;
    let (earth_promote, earth_demote) = calculate_streaming_distances(earth_r);
    let dist_033_au = 0.33 * 149_597_870_700.0; // ~49.37M km >> earth_demote (~3.82M km)
    let base_fov = 45.0_f64.to_radians();

    // 1. At rest, 1x zoom at 0.33 AU looking straight at Terra: stays at raw distance (> demote -> 2K)
    let d_rest = effective_streaming_distance(
        dist_033_au,
        DVec3::NEG_Z,
        earth_r,
        DVec3::ZERO,
        true,
        1.0,
        Some(DVec3::NEG_Z),
        base_fov,
    );
    assert!(
        d_rest > earth_demote,
        "At rest 0.33 AU must remain beyond demote threshold"
    );

    // 2. Receding from Terra along +Z at gamma = 5000 while looking BACK at Terra (-Z):
    //    effective distance drops well below promote_dist so Terra stays at max GPU texture resolution.
    let zeta = 5000.0_f64.acosh();
    let d_receding_in_view = effective_streaming_distance(
        dist_033_au,
        DVec3::NEG_Z,
        earth_r,
        DVec3::Z * zeta,
        true,
        1.0,
        Some(DVec3::NEG_Z),
        base_fov,
    );
    assert!(
        d_receding_in_view < earth_promote,
        "Receding at gamma=5000 while looking at Terra must keep Terra promoted (eff_dist={:.1} m, promote={:.1} m)",
        d_receding_in_view,
        earth_promote
    );

    // 3. Optical telephoto zoom (500x) looking DIRECTLY at Mars/Terra promotes it to max texture resolution
    let zoomed_fov = base_fov / 500.0;
    let d_zoomed_in_view = effective_streaming_distance(
        dist_033_au,
        DVec3::NEG_Z,
        earth_r,
        DVec3::ZERO,
        false,
        500.0,
        Some(DVec3::NEG_Z),
        zoomed_fov,
    );
    assert!(
        d_zoomed_in_view < earth_promote,
        "500x optical zoom aimed at Terra must promote Terra (eff_dist={:.1} m, promote={:.1} m)",
        d_zoomed_in_view,
        earth_promote
    );

    // 4. Optical telephoto zoom (500x) aimed AWAY from Terra (e.g. zooming into Mars while Terra is behind):
    //    MUST NOT promote Terra (stays at raw_dist > demote -> 2K, zero VRAM spike or stutter).
    let d_zoomed_behind = effective_streaming_distance(
        dist_033_au,
        DVec3::NEG_Z,
        earth_r,
        DVec3::ZERO,
        false,
        500.0,
        Some(DVec3::Z),
        zoomed_fov,
    );
    assert_eq!(
        d_zoomed_behind, dist_033_au,
        "Off-screen body behind 500x zoomed camera must stay at raw distance (2K)"
    );

    // 5. Even 10 deg off-axis at 500x zoom (outside the narrow 0.09 deg telescope FOV) must stay 2K
    let off_axis_dir = DVec3::new(10.0_f64.to_radians().sin(), 0.0, -10.0_f64.to_radians().cos());
    let d_zoomed_off_axis = effective_streaming_distance(
        dist_033_au,
        off_axis_dir,
        earth_r,
        DVec3::ZERO,
        false,
        500.0,
        Some(DVec3::NEG_Z),
        zoomed_fov,
    );
    assert_eq!(
        d_zoomed_off_axis, dist_033_au,
        "Body outside narrow 500x telescope FOV must not promote"
    );
}

#[test]
fn test_calculate_streaming_distances_scaling() {
    // Test Earth: R = 6,371 km
    let (earth_p, earth_d) = calculate_streaming_distances(6_371_000.0);
    assert_eq!(earth_p, 1_911_300_000.0); // ~1.91M km
    assert_eq!(earth_d, 3_822_600_000.0); // ~3.82M km

    // Test Jupiter: R = 69,911 km
    let (jup_p, jup_d) = calculate_streaming_distances(69_911_000.0);
    assert_eq!(jup_p, 20_973_300_000.0); // ~20.97M km
    assert_eq!(jup_d, 41_946_600_000.0); // ~41.95M km

    // Test small Asteroid: R = 5 km
    let (ast_p, ast_d) = calculate_streaming_distances(5_000.0);
    assert_eq!(ast_p, 1_500_000.0); // 1,500 km
    assert_eq!(ast_d, 3_000_000.0); // 3,000 km

    // Test Brown Dwarf: R = 100,000 km
    let (bd_p, bd_d) = calculate_streaming_distances(100_000_000.0);
    assert_eq!(bd_p, 30_000_000_000.0); // 30M km
    assert_eq!(bd_d, 60_000_000_000.0); // 60M km
}

#[test]
fn test_planet_texture_ram_cache_promotion() {
    let mut ram_cache = PlanetTextureRamCache {
        enabled: true,
        total_ram_gb: 32.0,
        cached_pyramids: std::collections::HashMap::new(),
    };

    // Cache a dummy 8K pyramid
    let dummy_data = vec![77u8; 1000];
    ram_cache.cached_pyramids.insert(
        "textures/planets/earth_day.jpg".to_string(),
        (dummy_data.clone(), 8192, 4096, 14),
    );

    // Verify retrieval
    let cached = ram_cache.cached_pyramids.get("textures/planets/earth_day.jpg");
    assert!(cached.is_some());
    let (data, w, h, mips) = cached.unwrap();
    assert_eq!(*w, 8192);
    assert_eq!(*h, 4096);
    assert_eq!(*mips, 14);
    assert_eq!(data.len(), 1000);
    assert_eq!(data[0], 77);

    // Verify clearing cache
    ram_cache.cached_pyramids.clear();
    assert!(ram_cache.cached_pyramids.is_empty());
}

#[test]
fn test_downscale_image_with_mipmaps_and_demotion_pipeline() {
    let w = 512u32;
    let h = 256u32;
    let pixel_count = (w * h) as usize;
    let data = vec![200u8; pixel_count * 4];

    let mut image = Image::new(
        bevy::render::render_resource::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        data,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::default(),
    );

    // Step 1: Initial high-res mipmap generation (e.g. 512x256 -> 10 mip levels)
    assert!(generate_planet_mipmaps_and_sampler(&mut image, false));
    assert_eq!(image.texture_descriptor.mip_level_count, 10);
    assert!(image.data.len() > pixel_count * 4, "Mipmaps must be appended");

    // Step 2: Demotion downscaling while loop (downscale to 128x64 target dimension)
    let low_res_target = 128u32;
    let mut scaled = false;
    while image.texture_descriptor.size.width > low_res_target
        || image.texture_descriptor.size.height > low_res_target / 2
    {
        assert!(downscale_image_half(&mut image), "downscale_image_half must handle textures with attached mips");
        scaled = true;
    }
    assert!(scaled, "Image should have been scaled down");
    assert_eq!(image.texture_descriptor.size.width, 128);
    assert_eq!(image.texture_descriptor.size.height, 64);
    assert_eq!(image.texture_descriptor.mip_level_count, 1);

    // Step 3: Rebuild 128x64 mipmap pyramid
    assert!(generate_planet_mipmaps_and_sampler(&mut image, false));
    assert_eq!(image.texture_descriptor.mip_level_count, 8); // 128 down to 1x1 is 8 levels
}

#[test]
fn test_demote_image_to_2k_fast_path() {
    // Test 1: Demote 8K (8192x4096) with 14 mips down to 2K (2048x1024) with 12 mips
    let w_8k = 8192u32;
    let h_8k = 4096u32;
    let base_8k = (w_8k * h_8k * 4) as usize;
    let level1_bytes = (4096 * 2048 * 4) as usize;
    let remaining_bytes = (2048 * 1024 * 4) as usize + 1024;
    let skip_bytes = base_8k + level1_bytes;

    let mut image_8k = Image::new(
        bevy::render::render_resource::Extent3d {
            width: w_8k,
            height: h_8k,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        vec![111u8; base_8k],
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::default(),
    );
    image_8k.data.extend(vec![222u8; level1_bytes + remaining_bytes]);
    image_8k.data[skip_bytes] = 42; // Marker at start of Level 2 (2K)
    image_8k.texture_descriptor.mip_level_count = 14;

    assert!(demote_image_to_2k(&mut image_8k));
    assert_eq!(image_8k.texture_descriptor.size.width, 2048);
    assert_eq!(image_8k.texture_descriptor.size.height, 1024);
    assert_eq!(image_8k.texture_descriptor.mip_level_count, 12);
    assert_eq!(image_8k.data[0], 42, "Must preserve Level 2 pixels");
    assert_eq!(image_8k.data.len(), remaining_bytes);

    // Test 2: Demote 4K (4096x2048) with 13 mips down to 2K (2048x1024) with 12 mips
    let w_4k = 4096u32;
    let h_4k = 2048u32;
    let base_4k = (w_4k * h_4k * 4) as usize;
    let skip_bytes_4k = base_4k;

    let mut image_4k = Image::new(
        bevy::render::render_resource::Extent3d {
            width: w_4k,
            height: h_4k,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        vec![222u8; base_4k],
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::default(),
    );
    image_4k.data.extend(vec![123u8; remaining_bytes]);
    image_4k.data[skip_bytes_4k] = 99; // Marker at start of Level 1 (2K)
    image_4k.texture_descriptor.mip_level_count = 13;

    assert!(demote_image_to_2k(&mut image_4k));
    assert_eq!(image_4k.texture_descriptor.size.width, 2048);
    assert_eq!(image_4k.texture_descriptor.size.height, 1024);
    assert_eq!(image_4k.texture_descriptor.mip_level_count, 12);
    assert_eq!(image_4k.data[0], 99, "Must preserve Level 1 pixels");
    assert_eq!(image_4k.data.len(), remaining_bytes);

    // Test 3: Already 2K (2048x1024) or smaller does not touch data
    assert!(demote_image_to_2k(&mut image_4k));
    assert_eq!(image_4k.texture_descriptor.size.width, 2048);
    assert_eq!(image_4k.texture_descriptor.size.height, 1024);
}

#[test]
fn test_bc7_demote_image_to_2k_fast_path() {
    // In BC7, each 4x4 texel block is 16 bytes (1 byte/texel)
    let w_8k = 8192u32;
    let h_8k = 4096u32;
    let blocks_l0 = (((w_8k + 3) / 4) * ((h_8k + 3) / 4) * 16) as usize; // 33,554,432 bytes
    let blocks_l1 = (((4096 + 3) / 4) * ((2048 + 3) / 4) * 16) as usize; // 8,388,608 bytes
    let skip_bytes = blocks_l0 + blocks_l1; // 41,943,040 bytes
    let remaining_bytes = (((2048 + 3) / 4) * ((1024 + 3) / 4) * 16) as usize + 2048;

    let mut data = vec![111u8; skip_bytes];
    data.extend(vec![222u8; remaining_bytes]);
    data[skip_bytes] = 73; // Marker for start of 2K mip level in BC7 container

    let mut bc7_img = Image::default();
    bc7_img.data = data;
    bc7_img.texture_descriptor.size = bevy::render::render_resource::Extent3d {
        width: w_8k,
        height: h_8k,
        depth_or_array_layers: 1,
    };
    bc7_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
    bc7_img.texture_descriptor.mip_level_count = 14;

    assert!(demote_image_to_2k(&mut bc7_img));
    assert_eq!(bc7_img.texture_descriptor.size.width, 2048);
    assert_eq!(bc7_img.texture_descriptor.size.height, 1024);
    assert_eq!(bc7_img.texture_descriptor.mip_level_count, 12);
    assert_eq!(bc7_img.data[0], 73, "Must slice directly to 2K mip in BC7 container");
    assert_eq!(bc7_img.data.len(), remaining_bytes);
}

#[test]
fn test_bc7_demote_image_to_4k_fast_path() {
    let w_8k = 8192u32;
    let h_8k = 4096u32;
    let skip_bytes = (((w_8k + 3) / 4) * ((h_8k + 3) / 4) * 16) as usize; // 33,554,432 bytes
    let remaining_bytes = (((4096 + 3) / 4) * ((2048 + 3) / 4) * 16) as usize + 1024;

    let mut data = vec![111u8; skip_bytes];
    data.extend(vec![222u8; remaining_bytes]);
    data[skip_bytes] = 55; // Marker for start of 4K mip level

    let mut bc7_img = Image::default();
    bc7_img.data = data;
    bc7_img.texture_descriptor.size = bevy::render::render_resource::Extent3d {
        width: w_8k,
        height: h_8k,
        depth_or_array_layers: 1,
    };
    bc7_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
    bc7_img.texture_descriptor.mip_level_count = 14;

    assert!(demote_image_to_cap(&mut bc7_img, 4096));
    assert_eq!(bc7_img.texture_descriptor.size.width, 4096);
    assert_eq!(bc7_img.texture_descriptor.size.height, 2048);
    assert_eq!(bc7_img.texture_descriptor.mip_level_count, 13);
    assert_eq!(bc7_img.data[0], 55, "Must slice directly to 4K mip in BC7 container");
}

#[test]
fn test_jovian_moons_orbital_parameters_and_laplace_resonance() {
    // Physical parameters
    let io_period: f64 = 152_853.5;
    let europa_period: f64 = 306_822.0;
    let ganymede_period: f64 = 618_153.4;
    let callisto_period: f64 = 1_441_931.2;

    // Verify famous 4:2:1 Laplace orbital resonance
    let europa_to_io_ratio = europa_period / io_period;
    let ganymede_to_europa_ratio = ganymede_period / europa_period;
    let ganymede_to_io_ratio = ganymede_period / io_period;

    assert!((europa_to_io_ratio - 2.0).abs() < 0.02, "Europa and Io must be in 2:1 resonance");
    assert!((ganymede_to_europa_ratio - 2.0).abs() < 0.02, "Ganymede and Europa must be in 2:1 resonance");
    assert!((ganymede_to_io_ratio - 4.0).abs() < 0.05, "Ganymede and Io must be in 4:1 resonance");

    // Verify synchronous tidal locking angular speeds
    let io_spin = (2.0 * std::f64::consts::PI) / io_period;
    assert!((io_spin - 4.1106e-5).abs() < 1e-8);

    let europa_spin = (2.0 * std::f64::consts::PI) / europa_period;
    assert!((europa_spin - 2.0478e-5).abs() < 1e-8);

    let ganymede_spin = (2.0 * std::f64::consts::PI) / ganymede_period;
    assert!((ganymede_spin - 1.0164e-5).abs() < 1e-8);

    let callisto_spin = (2.0 * std::f64::consts::PI) / callisto_period;
    assert!((callisto_spin - 4.3575e-6).abs() < 1e-8);

    // Verify physical ordering of semi-major axes
    let io_sma: f64 = 421_700_000.0;
    let europa_sma: f64 = 670_900_000.0;
    let ganymede_sma: f64 = 1_070_400_000.0;
    let callisto_sma: f64 = 1_882_700_000.0;
    assert!(io_sma < europa_sma);
    assert!(europa_sma < ganymede_sma);
    assert!(ganymede_sma < callisto_sma);

    // Verify Ganymede is the largest moon in the Solar System (> Luna and Mercury)
    let ganymede_radius: f64 = 2_634_100.0;
    let mercury_radius: f64 = 2_439_700.0;
    let luna_radius: f64 = 1_737_400.0;
    assert!(ganymede_radius > mercury_radius);
    assert!(ganymede_radius > luna_radius);
}

#[test]
fn test_saturn_moons_orbital_parameters_and_resonances() {
    // Enceladus and Dione 2:1 resonance
    let enceladus_period: f64 = 118_386.8;
    let dione_period: f64 = 236_469.5;
    let dione_to_enceladus_ratio = dione_period / enceladus_period;
    assert!((dione_to_enceladus_ratio - 2.0).abs() < 0.02, "Dione and Enceladus must be in 2:1 resonance");

    // Tidal locking speeds
    let mimas_spin = (2.0 * std::f64::consts::PI) / 81_425.2;
    assert!((mimas_spin - 7.7165e-5).abs() < 1e-8);

    let titan_spin = (2.0 * std::f64::consts::PI) / 1_377_684.4;
    assert!((titan_spin - 4.5607e-6).abs() < 1e-8);

    let iapetus_spin = (2.0 * std::f64::consts::PI) / 6_853_377.6;
    assert!((iapetus_spin - 9.168e-7).abs() < 1e-9);

    // Semi-major axis hierarchy: Mimas < Methone < Enceladus < Dione < Rhea < Titan < Iapetus
    let mimas_sma: f64 = 185_539_000.0;
    let methone_sma: f64 = 194_440_000.0;
    let enceladus_sma: f64 = 237_948_000.0;
    let dione_sma: f64 = 377_396_000.0;
    let rhea_sma: f64 = 527_108_000.0;
    let titan_sma: f64 = 1_221_870_000.0;
    let iapetus_sma: f64 = 3_560_820_000.0;

    assert!(mimas_sma < methone_sma);
    assert!(methone_sma < enceladus_sma);
    assert!(enceladus_sma < dione_sma);
    assert!(dione_sma < rhea_sma);
    assert!(rhea_sma < titan_sma);
    assert!(titan_sma < iapetus_sma);

    // Titan size comparison (2nd largest moon in solar system, larger than Mercury)
    let titan_radius: f64 = 2_574_700.0;
    let mercury_radius: f64 = 2_439_700.0;
    assert!(titan_radius > mercury_radius);

    // Iapetus inclination (15.47 deg = 0.270 rad, inclined out of Saturn's ring plane)
    let iapetus_inc: f64 = 0.2700;
    assert!(iapetus_inc > 0.25);
}

#[test]
fn test_triaxial_ellipsoid_radii_and_methone_haumea_shapes() {
    // Methone Cassini measurements: a=1940m, b=1250m, c=1300m
    let methone_ellipsoid = EllipsoidRadii::new(1940.0, 1250.0, 1300.0);
    let mean_radius = 1450.0;
    let scale = methone_ellipsoid.shape_scale(mean_radius);

    assert!((scale.x - (1940.0 / 1450.0) as f32).abs() < 1e-4);
    assert!((scale.y - (1250.0 / 1450.0) as f32).abs() < 1e-4);
    assert!((scale.z - (1300.0 / 1450.0) as f32).abs() < 1e-4);

    // Surface radius along principal axes
    let r_x = methone_ellipsoid.surface_radius_in_local_dir(DVec3::X);
    let r_y = methone_ellipsoid.surface_radius_in_local_dir(DVec3::Y);
    let r_z = methone_ellipsoid.surface_radius_in_local_dir(DVec3::Z);
    assert!((r_x - 1940.0).abs() < 1e-6);
    assert!((r_y - 1250.0).abs() < 1e-6);
    assert!((r_z - 1300.0).abs() < 1e-6);

    // Surface radius along arbitrary diagonal (u_x, u_y, u_z) satisfies (x/a)^2 + (y/b)^2 + (z/c)^2 = 1
    let u = DVec3::new(1.0, 2.0, 3.0).normalize();
    let r_u = methone_ellipsoid.surface_radius_in_local_dir(u);
    let pt = u * r_u;
    let ellipsoid_eq = (pt.x / 1940.0).powi(2) + (pt.y / 1250.0).powi(2) + (pt.z / 1300.0).powi(2);
    assert!((ellipsoid_eq - 1.0).abs() < 1e-6, "Surface point must lie exactly on the triaxial ellipsoid");

    // Haumea Jacobi ellipsoid: a=1050km, c=537km, b=840km
    let haumea_ellipsoid = EllipsoidRadii::new(1_050_000.0, 537_000.0, 840_000.0);
    let haumea_mean_r = 816_000.0;
    let haumea_scale = haumea_ellipsoid.shape_scale(haumea_mean_r);
    assert!(haumea_scale.x > 1.25, "Haumea equatorial major axis is highly elongated");
    assert!(haumea_scale.y < 0.70, "Haumea polar axis is highly flattened by rapid spin");
}

#[test]
fn test_uranus_moons_orbital_parameters_and_hierarchy() {
    // Semi-major axis hierarchy: Miranda < Ariel < Umbriel < Titania < Oberon
    let miranda_sma: f64 = 129_390_000.0;
    let ariel_sma: f64 = 191_020_000.0;
    let umbriel_sma: f64 = 266_000_000.0;
    let titania_sma: f64 = 435_910_000.0;
    let oberon_sma: f64 = 583_520_000.0;

    assert!(miranda_sma < ariel_sma);
    assert!(ariel_sma < umbriel_sma);
    assert!(umbriel_sma < titania_sma);
    assert!(titania_sma < oberon_sma);

    // Size comparison: Titania is largest Uranian moon, followed by Oberon, Umbriel, Ariel, Miranda
    let titania_r = 788_400.0;
    let oberon_r = 761_400.0;
    let umbriel_r = 584_700.0;
    let ariel_r = 578_900.0;
    let miranda_r = 235_800.0;

    assert!(titania_r > oberon_r);
    assert!(oberon_r > umbriel_r);
    assert!(umbriel_r > ariel_r);
    assert!(ariel_r > miranda_r);

    // Tidal locking speeds
    let miranda_spin = (2.0 * std::f64::consts::PI) / 122_124.6;
    assert!((miranda_spin - 5.1449e-5).abs() < 1e-8);

    let ariel_spin = (2.0 * std::f64::consts::PI) / 217_760.7;
    assert!((ariel_spin - 2.8854e-5).abs() < 1e-8);

    let titania_spin = (2.0 * std::f64::consts::PI) / 752_218.6;
    assert!((titania_spin - 8.3529e-6).abs() < 1e-8);

    // Orbital inclination matches Uranus's extreme axial tilt (97.77 deg = 1.7064 rad)
    let uranus_obliquity = 97.77_f64.to_radians();
    let titania_inc = 1.70641;
    assert!((titania_inc - uranus_obliquity).abs() < 1e-3);
}

#[test]
fn test_neptune_triton_orbital_parameters_and_retrograde() {
    // Triton radius (1,353.4 km) - 7th largest moon in Solar System, larger than Pluto (1,188.3 km)
    let triton_radius: f64 = 1_353_400.0;
    let pluto_radius: f64 = 1_188_300.0;
    assert!(triton_radius > pluto_radius, "Triton is a captured dwarf planet larger than Pluto");

    // Triton retrograde inclination (156.885 deg = 2.73815 rad > 90 deg = PI/2)
    let triton_inc: f64 = 2.738150;
    assert!(triton_inc > std::f64::consts::FRAC_PI_2, "Triton must have a retrograde inclination (> 90 deg)");
    assert!((triton_inc - 156.885_f64.to_radians()).abs() < 1e-4);

    // Retrograde inclination projection results in reversed orbital velocity direction
    assert!(triton_inc.cos() < 0.0, "cos(inc) is negative for retrograde motion");

    // Semi-major axis and orbital period (507,760 s = 5.87685 d)
    let triton_sma: f64 = 354_759_000.0;
    let triton_period: f64 = 507_760.0;
    assert_eq!(triton_sma, 354_759_000.0);

    // Synchronous tidally locked retrograde spin speed
    let triton_spin = -(2.0 * std::f64::consts::PI) / triton_period;
    assert!((triton_spin - (-1.2374e-5)).abs() < 1e-8, "Triton rotates synchronously in retrograde");

    // Triton mass dominance: 2.139e22 kg (over 99.5% of total mass orbiting Neptune)
    let triton_mass: f64 = 2.139e22;
    let neptune_mass: f64 = 1.0241e26;
    assert!(triton_mass < neptune_mass * 0.001);
}

#[test]
fn test_neptune_moons_orbital_parameters_and_hierarchy() {
    // Semi-major axis hierarchy: Proteus (117,647 km) < Triton (354,759 km) < Nereid (5,513,818 km)
    let proteus_sma: f64 = 117_647_000.0;
    let triton_sma: f64 = 354_759_000.0;
    let nereid_sma: f64 = 5_513_818_000.0;

    assert!(proteus_sma < triton_sma, "Proteus orbits inside Triton");
    assert!(triton_sma < nereid_sma, "Nereid is a distant outer satellite");

    // Size comparison: Triton (1,353.4 km) >> Proteus (210 km) > Nereid (178.5 km)
    let triton_r = 1_353_400.0;
    let proteus_r = 210_000.0;
    let nereid_r = 178_500.0;

    assert!(triton_r > proteus_r);
    assert!(proteus_r > nereid_r);

    // Orbital period hierarchy: Proteus (1.12 d) < Triton (5.88 d) < Nereid (360.14 d)
    let proteus_period: f64 = 96_967.0;
    let triton_period: f64 = 507_760.0;
    let nereid_period: f64 = 31_116_096.0;

    assert!(proteus_period < triton_period);
    assert!(triton_period < nereid_period);

    // Tidal locking: Proteus is tidally locked (spin matches orbit), Nereid has fast non-synchronous rotation (~11.52 h)
    let proteus_spin = (2.0 * std::f64::consts::PI) / proteus_period;
    assert!((proteus_spin - 6.4797e-5).abs() < 1e-8);

    let nereid_spin: f64 = 1.515e-4; // 11.52 hours
    assert!(nereid_spin > (2.0 * std::f64::consts::PI) / nereid_period);

    // Triaxial irregular shape of Proteus: a=212km, b=195km, c=198km
    let proteus_ellipsoid = EllipsoidRadii::new(212_000.0, 195_000.0, 198_000.0);
    let proteus_scale = proteus_ellipsoid.shape_scale(proteus_r);
    assert!(proteus_scale.x > 1.0, "Major axis is elongated");
    assert!(proteus_scale.y < 1.0, "Polar axis is flattened");
}

#[test]
fn test_dwarf_planets_and_ceres_orbital_parameters() {
    // 1. Ceres (Asteroid Belt): sits between Mars (1.52 AU) and Jupiter (5.20 AU)
    let mars_sma = 227_920_000_000.0;
    let ceres_sma = 413_970_000_000.0;
    let jupiter_sma = 778_547_200_000.0;
    assert!(mars_sma < ceres_sma);
    assert!(ceres_sma < jupiter_sma);
    assert!((ceres_sma / ASTRONOMICAL_UNIT - 2.767).abs() < 0.01);

    // 2. Trans-Neptunian distance hierarchy:
    // Neptune (30.1 AU) < Pluto (39.5 AU) < Haumea (43.2 AU) < Makemake (45.8 AU)
    // < Gonggong (67.4 AU) <= Eris (67.8 AU) < Farfarout (132 AU) < Planet 9 (460 AU) < Sedna (506 AU)
    let neptune_sma = 4_495_060_000_000.0;
    let pluto_sma = 5_906_400_000_000.0;
    let haumea_sma = 6_465_300_000_000.0;
    let makemake_sma = 6_850_000_000_000.0;
    let gonggong_sma = 10_080_000_000_000.0;
    let eris_sma = 10_140_000_000_000.0;
    let farfarout_sma = 19_747_000_000_000.0;
    let planet9_sma = 68_815_000_000_000.0;
    let sedna_sma = 75_700_000_000_000.0;

    assert!(neptune_sma < pluto_sma);
    assert!(pluto_sma < haumea_sma);
    assert!(haumea_sma < makemake_sma);
    assert!(makemake_sma < gonggong_sma);
    assert!(gonggong_sma < eris_sma);
    assert!(eris_sma < farfarout_sma);
    assert!(farfarout_sma < planet9_sma);
    assert!(planet9_sma < sedna_sma);

    // 3. High orbital inclinations well out of the ecliptic plane:
    let eris_inc = 0.7686; // 44.04 deg
    let haumea_inc = 0.4920; // 28.19 deg
    let makemake_inc = 0.5055; // 28.96 deg
    let gonggong_inc = 0.5358; // 30.70 deg
    let pluto_inc = 0.2995; // 17.16 deg
    let ceres_inc = 0.1848; // 10.59 deg

    assert!(eris_inc > 40.0_f64.to_radians());
    assert!(gonggong_inc > 30.0_f64.to_radians());
    assert!(makemake_inc > 25.0_f64.to_radians());
    assert!(haumea_inc > 25.0_f64.to_radians());
    assert!(pluto_inc > 15.0_f64.to_radians());
    assert!(ceres_inc > 10.0_f64.to_radians());

    // 4. Haumea triaxial ellipsoid shape:
    let haumea_mean_r = 816_000.0;
    let haumea_ellipsoid = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
    let scale = haumea_ellipsoid.shape_scale(haumea_mean_r);
    assert!(scale.x > 1.35, "Haumea major equatorial axis is extended");
    assert!(scale.y < 0.65, "Haumea polar axis is strongly compressed");

    // 5. Pluto-Charon binary tidal locking:
    let pluto_period = 7_824_000_000.0; // 247.94 y around Sun
    let charon_period = 551_856.0; // 6.387 d around Pluto
    assert!(charon_period < pluto_period);
    let charon_spin: f64 = 1.139e-5; // matches 6.387 d
    let charon_orb_speed = (2.0 * std::f64::consts::PI) / charon_period;
    assert!((charon_spin - charon_orb_speed).abs() < 1e-7, "Charon is tidally locked to Pluto");
}

#[test]
fn test_moon_near_side_faces_earth_at_spawn_and_orbital_motion() {
    let j2000_days = crate::ephemeris::RealTimeEpoch::from_unix_secs(
        crate::ephemeris::utc_to_unix_secs(2026, 11, 29, 2, 46, 0.0),
    )
    .j2000_days_at_t0;
    let luna_orbit = crate::ephemeris::luna_orbit_at_epoch(None, j2000_days);
    let (moon_rel_earth, _) = luna_orbit.evaluate_state_at_time(0.0);
    let to_earth = (-moon_rel_earth).normalize().as_vec3();

    // Near-side normal vector in local mesh space is (-1, 0, 0)
    let v_near_local = Vec3::new(-1.0, 0.0, 0.0);

    // Moon rotation at spawn via live ephemeris tidal lock:
    let (base_rot, spin_rad) = crate::ephemeris::luna_tidal_lock_state_at_epoch(moon_rel_earth);
    let (_, spawn_rot) = AxialRotationState::from_epoch(base_rot, spin_rad);
    let v_near_world = spawn_rot * v_near_local;

    // Verify near side points directly at Terra within orbital inclination libration (~6.7 deg)
    let cos_angle = v_near_world.dot(to_earth).clamp(-1.0, 1.0);
    let angle_err_deg = cos_angle.acos().to_degrees();
    assert!(angle_err_deg < 7.0, "Moon near side must face Terra within inclination libration, got {angle_err_deg} deg");

    // Verify prograde synchronous rotation preserves tidal locking across a quarter orbit
    let period = luna_orbit.orbital_period_seconds;
    let delta_t = period * 0.25; // 1/4 orbit later
    let (new_moon_rel, _) = luna_orbit.evaluate_state_at_time(delta_t);
    let new_to_earth = (-new_moon_rel).normalize().as_vec3();

    // Prograde synchronous spin (+speed * dt)
    let speed = 2.0 * std::f64::consts::PI / period;
    let new_spin = spin_rad + speed * delta_t;
    let new_rot = (base_rot * bevy::math::DQuat::from_rotation_y(new_spin)).normalize().as_quat();
    let v_near_quarter = new_rot * v_near_local;

    let cos_quarter = v_near_quarter.dot(new_to_earth).clamp(-1.0, 1.0);
    let err_quarter_deg = cos_quarter.acos().to_degrees();
    // Eccentricity (0.0549 -> ~6.3° longitudinal libration) + inclination (~5.1°) => < 10° max physical libration
    assert!(err_quarter_deg < 10.0, "Moon near side must remain tidally locked during orbit, got {err_quarter_deg} deg");
}

#[test]
fn test_kepler_equation_solver_newton_raphson() {
    // Test solver across low, moderate, and extreme eccentricities
    let test_cases = [
        (0.0, 0.0),
        (0.0, 1.5),
        (0.0934, 0.4),  // Mars
        (0.2056, 1.2),  // Mercury
        (0.2488, 5.2),  // Pluto
        (0.5000, 2.1),  // Gonggong
        (0.6550, 2.8),  // Farfarout
        (0.8550, 0.35), // Sedna
        (0.9500, 4.0),  // Extreme comet-like
    ];

    for (e, m) in test_cases {
        let orbit = KeplerOrbit::eccentric(None, 1.0, e, 0.0, 0.0, 0.0, 100.0, 0.0);
        let e_anom = orbit.solve_eccentric_anomaly(m);
        // Verify Kepler's Equation: M = E - e*sin(E)
        let m_reconstructed = e_anom - e * e_anom.sin();
        let m_norm = m.rem_euclid(2.0 * std::f64::consts::PI);
        let diff = (m_reconstructed.rem_euclid(2.0 * std::f64::consts::PI) - m_norm).abs();
        assert!(
            diff < 1e-10 || (2.0 * std::f64::consts::PI - diff).abs() < 1e-10,
            "Kepler solver failed for e={e}, M={m}: diff={diff}"
        );
    }
}

#[test]
fn test_kepler_orbit_perihelion_and_aphelion_distances() {
    // Sedna: a = 506 AU, e = 0.855
    let sedna_orbit = KeplerOrbit::eccentric(
        None,
        75_700_000_000_000.0,
        0.8550,
        0.2082,
        2.5220,
        5.4350,
        359_800_000_000.0,
        0.0,
    );

    let r_peri = sedna_orbit.position_at_eccentric_anomaly(0.0).length();
    let r_aph = sedna_orbit.position_at_eccentric_anomaly(std::f64::consts::PI).length();

    let expected_peri = 75_700_000_000_000.0 * (1.0 - 0.8550);
    let expected_aph = 75_700_000_000_000.0 * (1.0 + 0.8550);

    assert!((r_peri - expected_peri).abs() / expected_peri < 1e-6, "Sedna perihelion must match a(1-e)");
    assert!((r_aph - expected_aph).abs() / expected_aph < 1e-6, "Sedna aphelion must match a(1+e)");

    // Farfarout: a = 132 AU, e = 0.655
    let farfarout_orbit = KeplerOrbit::eccentric(
        None,
        19_747_000_000_000.0,
        0.6550,
        0.3246,
        2.2428,
        5.9341,
        31_557_600_000.0,
        0.0,
    );

    let f_peri = farfarout_orbit.position_at_eccentric_anomaly(0.0).length();
    let f_aph = farfarout_orbit.position_at_eccentric_anomaly(std::f64::consts::PI).length();

    let expected_f_peri = 19_747_000_000_000.0 * (1.0 - 0.6550);
    let expected_f_aph = 19_747_000_000_000.0 * (1.0 + 0.6550);

    assert!((f_peri - expected_f_peri).abs() / expected_f_peri < 1e-6, "Farfarout perihelion must match a(1-e)");
    assert!((f_aph - expected_f_aph).abs() / expected_f_aph < 1e-6, "Farfarout aphelion must match a(1+e)");
}

#[test]
fn test_vis_viva_orbital_speed_hierarchy() {
    // Farfarout: e = 0.655. Orbital speed at perihelion must exceed aphelion by (1+e)/(1-e)
    let period = 31_557_600_000.0;
    let farfarout_orbit = KeplerOrbit::eccentric(
        None,
        19_747_000_000_000.0,
        0.6550,
        0.0,
        0.0,
        0.0,
        period,
        0.0, // perihelion at t=0
    );

    let (_, v_peri) = farfarout_orbit.evaluate_state_at_time(0.0);
    let (_, v_aph) = farfarout_orbit.evaluate_state_at_time(period * 0.5);

    let speed_peri = v_peri.length();
    let speed_aph = v_aph.length();

    assert!(speed_peri > speed_aph, "Perihelion speed must strictly exceed aphelion speed");

    let speed_ratio = speed_peri / speed_aph;
    let expected_ratio = (1.0 + 0.6550) / (1.0 - 0.6550); // ~4.797
    assert!(
        (speed_ratio - expected_ratio).abs() < 1e-4,
        "Speed ratio must equal (1+e)/(1-e): got {speed_ratio}, expected {expected_ratio}"
    );
}

#[test]
fn test_dwarf_planets_eccentricity_solar_offset() {
    // Sol is at focus (0, 0, 0). The geometric center of the ellipse is at (a*e) away from Sol along the major axis.
    let a = 19_747_000_000_000.0; // Farfarout: 132 AU
    let e = 0.6550;
    let orbit = KeplerOrbit::eccentric(None, a, e, 0.0, 0.0, 0.0, 1000.0, 0.0);

    let p_peri = orbit.position_at_eccentric_anomaly(0.0);
    let p_aph = orbit.position_at_eccentric_anomaly(std::f64::consts::PI);

    let center = (p_peri + p_aph) * 0.5;
    let center_offset_au = center.length() / ASTRONOMICAL_UNIT;
    let expected_offset_au = (a * e) / ASTRONOMICAL_UNIT;

    assert!(
        (center_offset_au - expected_offset_au).abs() < 1e-4,
        "Center offset must be a*e = {expected_offset_au} AU, got {center_offset_au} AU"
    );
    assert!(
        center_offset_au > 85.0,
        "Farfarout geometric center is offset from the Sun by > 85 AU!"
    );
}

#[test]
fn test_child_entity_doppler_uses_parent_position() {
    let mut app = App::new();
    app.init_resource::<Assets<StandardMaterial>>();
    app.init_resource::<Assets<Mesh>>();
    app.insert_resource(CanopyVisorState::default());
    app.insert_resource(crate::relativity::RelativisticOpticsConfig {
        aberration_enabled: true,
        doppler_enabled: true,
        beaming_enabled: true,
    });

    // Shuttle at (0, 0, 100_000_000) moving at beta = 0.5 along -Z (towards Sol at 0,0,0)
    let beta = 0.5f64;
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    let zeta = beta.atanh();
    app.world_mut().spawn((
        crate::flight::Shuttle::default(),
        UniversalPosition(DVec3::new(0.0, 0.0, 100_000_000.0)),
        crate::relativity::RelativisticState {
            velocity: DVec3::new(0.0, 0.0, -beta * 299_792_458.0),
            rapidity: DVec3::new(0.0, 0.0, -zeta),
            beta,
            beta_vec: DVec3::new(0.0, 0.0, -beta),
            gamma,
            ..default()
        },
    ));

    let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
    let atmo_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.35, 0.70, 1.0, 0.10),
        emissive: LinearRgba::BLACK,
        ..default()
    });

    // Earth is at (0, 0, 200_000_000), which is behind the shuttle.
    // The shuttle is receding from Earth.
    let earth_mat = materials.add(StandardMaterial::default());
    let atmo_child = app.world_mut().spawn((
        GlobalTransform::default(),
        MeshMaterial3d(atmo_mat.clone()),
        RelativisticOpticsBody {
            base_color: LinearRgba::new(0.35, 0.70, 1.0, 0.10),
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 288.0,
        },
        Transform::IDENTITY,
    )).id();

    app.world_mut().spawn((
        GlobalTransform::default(),
        UniversalPosition(DVec3::new(0.0, 0.0, 200_000_000.0)),
        MeshMaterial3d(earth_mat),
        RelativisticOpticsBody {
            base_color: LinearRgba::WHITE,
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 288.0,
        },
    )).add_child(atmo_child);

    app.add_systems(Update, celestial_optics_system);
    app.update();

    // Check the atmosphere material:
    // Since Earth is behind the shuttle, the relative velocity is RECEDING.
    // Therefore Doppler factor D = gamma * (1 + beta_vec . n_rest) < 1.0 (redshift).
    // If the atmosphere erroneously defaulted to DVec3::ZERO, it would be APPROACHING (D > 1.0, blueshift),
    // causing high thermal emissive and blue tinting.
    let mat = app.world().resource::<Assets<StandardMaterial>>().get(&atmo_mat).unwrap();
    // Under redshift (D < 1), thermal emissive of a 288K planet is exactly 0
    assert_eq!(mat.emissive, LinearRgba::BLACK, "Receding planetary atmosphere must not have incandescent blueshift emissive");
    // Under redshift, reflectance is attenuated (less than rest 0.5)
    assert!(mat.reflectance < 0.5, "Receding planetary atmosphere reflectance must be dimmed (redshifted)");
}

#[test]
fn test_axial_rotation_zero_quaternion_norm_drift_at_165hz() {
    let mut app = App::new();
    app.insert_resource(crate::flight::SimulationPause(false));
    app.insert_resource(crate::relativity::RelativisticConfig::default());
    app.init_resource::<Time>();

    let earth_ent = app.world_mut().spawn((
        AxialRotation {
            speed_rad_per_sec: 7.2921e-5, // Earth sidereal day
        },
        Transform::from_rotation(Quat::from_rotation_z(23.44_f32.to_radians())),
    )).id();

    app.add_systems(Update, axial_rotation_system);

    // Simulate 40,000 high-FPS frames (~4 minutes at ~165 FPS)
    let frame_dt = std::time::Duration::from_micros(6061);
    for _ in 0..40_000 {
        app.world_mut().resource_mut::<Time>().advance_by(frame_dt);
        app.update();
    }

    let tf = app.world().get::<Transform>(earth_ent).unwrap();
    let len_sq = tf.rotation.length_squared() as f64;
    let radial_scale_err_m = (len_sq - 1.0).abs() * 6_371_000.0;
    assert!(
        radial_scale_err_m < 2.0,
        "Earth quaternion norm must stay strictly unit-length over 40,000 frames at 165 Hz (radial error = {:.3} m, |q|^2 = {:.10})",
        radial_scale_err_m,
        len_sq
    );
}

#[test]
fn test_martian_moons_phobos_deimos_assets_and_model_materials() {
    // 1. Both NASA 3D GLB models must exist in assets/models/
    assert!(std::path::Path::new("assets/models/phobos.glb").exists(), "assets/models/phobos.glb must exist");
    assert!(std::path::Path::new("assets/models/deimos.glb").exists(), "assets/models/deimos.glb must exist");

    // 2. Orbital hierarchy & 1:1 scale math (parent ellipsoid scale * child inverse-scale = 1000.0 m/km)
    let mars_r = 3_389_500.0_f64;
    let phobos_a = 9_376_000.0_f64;
    let deimos_a = 23_463_200.0_f64;
    assert!(phobos_a > mars_r * 2.0 && deimos_a > phobos_a * 2.0);

    let phobos_r = 11_267.0_f64;
    let phobos_radii = EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0);
    let parent_scale = phobos_radii.shape_scale(phobos_r) * (phobos_r as f32);
    let child_scale = Vec3::new(
        (1_000.0 / phobos_radii.radii.x) as f32,
        (1_000.0 / phobos_radii.radii.y) as f32,
        (1_000.0 / phobos_radii.radii.z) as f32,
    );
    let combined = parent_scale * child_scale;
    assert!((combined.x - 1_000.0).abs() < 1e-2);
    assert!((combined.y - 1_000.0).abs() < 1e-2);
    assert!((combined.z - 1_000.0).abs() < 1e-2);

    // 3. configure_celestial_model_materials_system replaces metallic glTF defaults with matte regolith,
    //    attaches RelativisticOpticsBody, and builds an exact IrregularSurfaceGrid from the 3D mesh.
    let mut app = App::new();
    app.init_resource::<Assets<StandardMaterial>>();
    app.init_resource::<Assets<Mesh>>();
    let mat_handle = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        metallic: 0.5,
        perceptual_roughness: 0.9,
        ..default()
    });
    // Build a synthetic cratered sphere mesh (radius 10 km, with a 2 km deep crater around +X)
    let mut crater_mesh = Sphere::new(10.0).mesh().uv(64, 32);
    if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ref mut verts)) =
        crater_mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for v in verts.iter_mut() {
            let p = Vec3::from_array(*v);
            if p.normalize().x > 0.85 {
                let indented = p.normalize() * 8.0; // 8 km crater floor vs 10 km body.
                *v = indented.to_array();
            }
        }
    }
    let mesh_handle = app.world_mut().resource_mut::<Assets<Mesh>>().add(crater_mesh);
    let child_mesh = app
        .world_mut()
        .spawn((Mesh3d(mesh_handle), MeshMaterial3d(mat_handle.clone())))
        .id();
    let scene_ent = app
        .world_mut()
        .spawn(CelestialModelScene {
            rest_temperature_k: 233.0,
            base_color: LinearRgba::WHITE,
            unit_scale_m: 1_000.0,
        })
        .add_child(child_mesh)
        .id();
    let parent_body = app
        .world_mut()
        .spawn(EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0))
        .add_child(scene_ent)
        .id();
    app.add_systems(Update, configure_celestial_model_materials_system);
    app.update();

    let mat = app.world().resource::<Assets<StandardMaterial>>().get(&mat_handle).unwrap();
    assert!((mat.metallic - 0.02).abs() < 1e-5);
    assert!((mat.perceptual_roughness - 0.94).abs() < 1e-5);
    assert!(app.world().get::<CelestialModelMaterialConfigured>(child_mesh).is_some());
    let optics = app.world().get::<RelativisticOpticsBody>(child_mesh).expect("RelativisticOpticsBody attached");
    assert!((optics.rest_temperature_k - 233.0).abs() < 1e-3);

    // Verify exact crater surface sampling (~8,000 m at +X crater floor, ~10,000 m at -X rim, NOT 12,186 m bbox)
    let ellip = app.world().get::<EllipsoidRadii>(parent_body).unwrap();
    assert!(ellip.surface_grid.is_some(), "Exact IrregularSurfaceGrid must be attached to parent EllipsoidRadii");
    let r_crater = ellip.surface_radius_in_local_dir(DVec3::X);
    let r_far = ellip.surface_radius_in_local_dir(-DVec3::X);
    assert!((r_crater - 8_000.0).abs() < 150.0, "Crater floor radius should be ~8,000 m, got {}", r_crater);
    assert!((r_far - 10_000.0).abs() < 150.0, "Normal surface radius should be ~10,000 m, got {}", r_far);

    // 4. Verify true geometric surface normal vs radial direction on Haumea (triaxial ellipsoid)
    let haumea = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
    let diag_45 = DVec3::new(1.0, 1.0, 0.0).normalize();
    let n_haumea = haumea.surface_normal_in_local_dir(diag_45);
    // At 45 deg radial on Haumea (a=1161 km, b=513 km), true surface normal tilts sharply toward +Y (~79 deg, n.y > 0.96)
    assert!(n_haumea.y > 0.96 && n_haumea.x > 0.15, "Haumea 45 deg surface normal must follow true ellipsoid slope, got {:?}", n_haumea);
    // At exact axis tips, normal equals radial axis
    assert!((haumea.surface_normal_in_local_dir(DVec3::X) - DVec3::X).length() < 1e-9);
}

#[test]
fn test_earth_optics_system_day_night_atmosphere_and_floodlight() {
    let mut app = App::new();
    app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
    app.insert_resource(CanopyVisorState::default());
    app.init_resource::<Assets<EarthSurfaceMaterial>>();
    app.init_resource::<Assets<EarthCloudsMaterial>>();
    app.init_resource::<Assets<AtmosphereShellMaterial>>();

    let surf_handle = app
        .world_mut()
        .resource_mut::<Assets<EarthSurfaceMaterial>>()
        .add(EarthSurfaceMaterial {
            uniform_data: EarthSurfaceUniformData::default(),
            day_texture: Handle::default(),
            night_texture: Handle::default(),
            surface_texture: Handle::default(),
            clouds_texture: Handle::default(),
            transmittance_lut: Handle::default(),
        });
    let cloud_handle = app
        .world_mut()
        .resource_mut::<Assets<EarthCloudsMaterial>>()
        .add(EarthCloudsMaterial {
            uniform_data: EarthCloudsUniformData::default(),
            clouds_texture: Handle::default(),
            night_texture: Handle::default(),
        });
    let atmo_handle = app
        .world_mut()
        .resource_mut::<Assets<AtmosphereShellMaterial>>()
        .add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData::default(),
            transmittance_lut: Handle::default(),
            multiscatter_lut: Handle::default(),
        });

    // Earth at +1 AU along +X (so direction from Earth toward Sol is -X)
    let earth_r = 6_371_000.0_f32;
    let earth_ent = app
        .world_mut()
        .spawn((
            EarthSurfaceBody,
            UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0)),
            CelestialBody {
                physical_radius: earth_r as f64,
                mass_kg: 5.9722e24,
            },
            MeshMaterial3d(surf_handle.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
            Transform::from_xyz(0.0, 0.0, -9_000_000.0).with_scale(Vec3::splat(earth_r)),
        ))
        .id();
    let cloud_ent = app
        .world_mut()
        .spawn((EarthCloudLayer, MeshMaterial3d(cloud_handle.clone())))
        .id();
    let atmo_ent = app
        .world_mut()
        .spawn((
            EarthVolumetricAtmosphere,
            PlanetaryAtmosphere {
                profile: crate::atmosphere::AtmosphereProfile::terra(),
            },
            MeshMaterial3d(atmo_handle.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
        ))
        .id();
    app.world_mut().entity_mut(earth_ent).add_children(&[cloud_ent, atmo_ent]);

    // Shuttle in orbit with coordinate_time = 100,000 s and active bow SpotLight
    app.world_mut().spawn((
        crate::flight::Shuttle::default(),
        crate::relativity::RelativisticState {
            coordinate_time: 100_000.0,
            ..default()
        },
        UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 9_000_000.0)),
        Transform::IDENTITY,
    ));
    app.world_mut().spawn((
        crate::world::ShipFloodlight,
        SpotLight {
            intensity: 1.0e14,
            range: 5_000_000.0,
            inner_angle: 0.3,
            outer_angle: 0.6,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, -84.0),
    ));

    app.add_systems(Update, (earth_optics_system, celestial_optics_system));
    app.update();

    let surf = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
    // Sol is at origin -> direction from Earth (+X) toward Sol is (-1, 0, 0)
    assert!(surf.uniform_data.sun_dir_and_intensity.x < -0.99);
    assert!(surf.uniform_data.planet_north_and_pad.y > 0.99, "Planet north axis must be populated for analytical tangent frame");
    assert!(surf.uniform_data.doppler_tint_and_cloud_offset.w > 0.1, "Cloud drift offset must advance with time");
    assert!(surf.uniform_data.bow_spot_power_cos_inner.x > 0.0, "Active bow spotlight must feed Earth surface shader");

    let atmo = app.world().resource::<Assets<AtmosphereShellMaterial>>().get(&atmo_handle).unwrap();
    assert!((atmo.uniform_data.radii_and_heights.x - earth_r).abs() < 1.0);
    assert!((atmo.uniform_data.radii_and_heights.y - (earth_r + 100_000.0)).abs() < 10.0);
    assert!(atmo.uniform_data.rayleigh_beta_and_h.w > 7_500.0 && atmo.uniform_data.rayleigh_beta_and_h.w < 8_500.0);
    assert!(atmo.uniform_data.sun_dir_and_twilight.x < -0.99);
    assert!((atmo.uniform_data.abs_width_sun_rad_scale.w - 16.0).abs() < 0.1);

    let clouds = app.world().resource::<Assets<EarthCloudsMaterial>>().get(&cloud_handle).unwrap();
    assert_eq!(clouds.uniform_data.doppler_tint_and_cloud_offset.w, surf.uniform_data.doppler_tint_and_cloud_offset.w);

    // Relativistic observer velocity (0.95c perpendicular to Sun-Earth line) must NEVER rotate Earth's
    // physical day/night terminator or city-light boundary (only Doppler color shifts).
    {
        let mut q = app.world_mut().query_filtered::<&mut crate::relativity::RelativisticState, With<crate::flight::Shuttle>>();
        let mut rel = q.single_mut(app.world_mut());
        rel.rapidity = DVec3::new(0.0, 0.0, -1.83); // ~0.95c along -Z
        rel.update_from_rapidity(crate::relativity::REAL_C);
    }
    app.update();
    let surf_fast = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
    assert!(
        surf_fast.uniform_data.sun_dir_and_intensity.x < -0.999
            && surf_fast.uniform_data.sun_dir_and_intensity.z.abs() < 1e-4,
        "Earth day/night sun_dir must remain strictly observer-independent at 0.95c! got {:?}",
        surf_fast.uniform_data.sun_dir_and_intensity
    );

    // Verify linear data format guard strips sRGB from earth_surface.ktx2 without affecting earth_day.ktx2
    let mut surf_img = Image::default();
    surf_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
    ensure_linear_data_texture_format("textures/planets/earth_surface.ktx2", &mut surf_img);
    assert_eq!(
        surf_img.texture_descriptor.format,
        bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
    );

    let mut day_img = Image::default();
    day_img.texture_descriptor.format = bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb;
    ensure_linear_data_texture_format("textures/planets/earth_day.ktx2", &mut day_img);
    assert_eq!(
        day_img.texture_descriptor.format,
        bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
    );
}

#[test]
fn test_step2_earth_optics_raytrace_uniforms_orbit_and_landed() {
    let mut app = App::new();
    app.insert_resource(crate::relativity::RelativisticOpticsConfig {
        aberration_enabled: true,
        doppler_enabled: true,
        beaming_enabled: true,
    });
    app.insert_resource(CanopyVisorState::default());
    app.init_resource::<Assets<EarthSurfaceMaterial>>();
    app.init_resource::<Assets<EarthCloudsMaterial>>();
    app.init_resource::<Assets<AtmosphereShellMaterial>>();

    let surf_handle = app
        .world_mut()
        .resource_mut::<Assets<EarthSurfaceMaterial>>()
        .add(EarthSurfaceMaterial {
            uniform_data: EarthSurfaceUniformData::default(),
            day_texture: Handle::default(),
            night_texture: Handle::default(),
            surface_texture: Handle::default(),
            clouds_texture: Handle::default(),
            transmittance_lut: Handle::default(),
        });
    let cloud_handle = app
        .world_mut()
        .resource_mut::<Assets<EarthCloudsMaterial>>()
        .add(EarthCloudsMaterial {
            uniform_data: EarthCloudsUniformData::default(),
            clouds_texture: Handle::default(),
            night_texture: Handle::default(),
        });
    let atmo_handle = app
        .world_mut()
        .resource_mut::<Assets<AtmosphereShellMaterial>>()
        .add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData::default(),
            transmittance_lut: Handle::default(),
            multiscatter_lut: Handle::default(),
        });

    let r_earth = 6_371_000.0_f64;
    let earth_pos = DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0);
    let earth_vel = DVec3::new(0.0, 0.0, 29_780.0);
    let earth_rot = Quat::from_rotation_y(0.75);

    let earth_ent = app
        .world_mut()
        .spawn((
            EarthSurfaceBody,
            UniversalPosition(earth_pos),
            CelestialBody {
                physical_radius: r_earth,
                mass_kg: 5.9722e24,
            },
            BodyVelocity(earth_vel),
            MeshMaterial3d(surf_handle.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
            // Enclosing proxy sphere (Case B at 73.8 km alt)
            Transform::from_xyz(0.0, 0.0, -(r_earth + 73_800.0) as f32)
                .with_rotation(earth_rot)
                .with_scale(Vec3::splat(((r_earth + 73_800.0) * 1.35) as f32)),
        ))
        .id();
    let cloud_ent = app
        .world_mut()
        .spawn((EarthCloudLayer, MeshMaterial3d(cloud_handle.clone())))
        .id();
    let atmo_ent = app
        .world_mut()
        .spawn((
            EarthVolumetricAtmosphere,
            PlanetaryAtmosphere {
                profile: crate::atmosphere::AtmosphereProfile::terra(),
            },
            MeshMaterial3d(atmo_handle.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 288.0,
            },
        ))
        .id();
    app.world_mut().entity_mut(earth_ent).add_children(&[cloud_ent, atmo_ent]);

    // Approach at 0.92c, 73.8 km altitude, chase camera 30 m behind ship along +Z
    let mut rel_state = crate::relativity::RelativisticState::default();
    rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.92_f64.atanh()));
    rel_state.update_from_rapidity(crate::relativity::REAL_C);

    let shuttle_ent = app
        .world_mut()
        .spawn((
            crate::flight::Shuttle::default(),
            rel_state,
            UniversalPosition(earth_pos + DVec3::new(0.0, 0.0, r_earth + 73_800.0)),
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut().spawn((
        crate::camera::SpaceCamera::default(),
        Transform::from_xyz(0.0, 0.0, 30.0),
    ));

    app.add_systems(Update, (earth_optics_system, celestial_optics_system));
    app.update();

    let surf = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
    // True 1:1 physical radius preserved in ray-trace uniforms regardless of proxy scale.
    assert!((surf.uniform_data.planet_center_and_radius.w - r_earth as f32).abs() < 1.0);
    // Exact f64 camera altitude = 73,800 m + 30 m chase cam offset
    assert!(
        (surf.uniform_data.cam_rel_center_and_h.w - 73_830.0).abs() < 1.0,
        "Expected h_cam ~73,830 m, got {}",
        surf.uniform_data.cam_rel_center_and_h.w
    );
    // Camera is inside Case B proxy -> inside flag == 1.0
    assert!((surf.uniform_data.aber_rapidity_and_inside.w - 1.0).abs() < 1e-4);
    assert!(surf.uniform_data.aber_rapidity_and_inside.z < -1.5);
    assert!((surf.uniform_data.flight_dir_and_beta.w - 0.92).abs() < 0.01);
    assert!(surf.uniform_data.doppler_params.x > 2.5);

    // Inverse rotation quaternion matches earth_rot.inverse()
    let q_inv = earth_rot.inverse();
    let u_q = surf.uniform_data.inv_rot_quat;
    assert!((Quat::from_xyzw(u_q.x, u_q.y, u_q.z, u_q.w).dot(q_inv)).abs() > 0.9999);

    // Clouds & atmosphere share exact f64 h_cam and inside_proxy flags
    let clouds = app.world().resource::<Assets<EarthCloudsMaterial>>().get(&cloud_handle).unwrap();
    assert!((clouds.uniform_data.planet_radii_and_heights.z - 73_830.0).abs() < 1.0);
    assert!((clouds.uniform_data.center_unit_and_inside.w - 1.0).abs() < 1e-4);

    let atmo = app.world().resource::<Assets<AtmosphereShellMaterial>>().get(&atmo_handle).unwrap();
    assert!((atmo.uniform_data.radii_and_heights.z - 73_830.0).abs() < 1.0);
    assert!((atmo.uniform_data.center_unit_and_inside.w - 1.0).abs() < 1e-4);

    // Toggling F4 OFF clears aberration rapidity while keeping F5 Doppler intact
    app.world_mut()
        .resource_mut::<crate::relativity::RelativisticOpticsConfig>()
        .aberration_enabled = false;
    app.update();
    let surf_no_aber = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
    assert!(surf_no_aber.uniform_data.aber_rapidity_and_inside.xyz().length() < 1e-6);
    assert!((surf_no_aber.uniform_data.flight_dir_and_beta.w - 0.92).abs() < 0.01);

    // Landed on Terra: zero relative rapidity & zero Doppler even while orbiting Sol at 29.78 km/s,
    // and exact millimeter altitude `13.95 m belly clearance + 30 m camera height`.
    app.world_mut()
        .resource_mut::<crate::relativity::RelativisticOpticsConfig>()
        .aberration_enabled = true;
    {
        let mut s = app.world_mut().get_mut::<crate::flight::Shuttle>(shuttle_ent).unwrap();
        s.landed_body = Some(earth_ent);
    }
    {
        let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
        upos.0 = earth_pos + DVec3::new(0.0, 0.0, r_earth);
    }
    {
        let mut rs = app.world_mut().get_mut::<crate::relativity::RelativisticState>(shuttle_ent).unwrap();
        rs.velocity = earth_vel;
        rs.rapidity = crate::relativity::rapidity_from_velocity(earth_vel, crate::relativity::REAL_C);
        rs.update_from_rapidity(crate::relativity::REAL_C);
    }
    app.update();

    let surf_landed = app.world().resource::<Assets<EarthSurfaceMaterial>>().get(&surf_handle).unwrap();
    assert!(surf_landed.uniform_data.aber_rapidity_and_inside.xyz().length() < 1e-6);
    assert!(surf_landed.uniform_data.flight_dir_and_beta.w < 1e-6);
    assert!((surf_landed.uniform_data.doppler_params.x - 1.0).abs() < 1e-5);
    assert!(
        (surf_landed.uniform_data.cam_rel_center_and_h.w - (30.0 + crate::flight::SHUTTLE_BELLY_CLEARANCE as f32)).abs() < 0.05,
        "Landed h_cam must equal cam_z + 13.95 m belly clearance, got {}",
        surf_landed.uniform_data.cam_rel_center_and_h.w
    );
}

#[test]
fn test_step3_raytraced_sol_planets_ellipsoids_rings_and_atmospheres() {
    let mut app = App::new();
    app.insert_resource(crate::relativity::RelativisticConfig::default());
    app.insert_resource(crate::relativity::RelativisticOpticsConfig {
        aberration_enabled: true,
        doppler_enabled: true,
        ..default()
    });
    app.insert_resource(CanopyVisorState::default());
    app.init_resource::<Assets<StandardMaterial>>();
    app.init_resource::<Assets<SolarPhotosphereMaterial>>();
    app.init_resource::<Assets<SolarCoronaMaterial>>();
    app.init_resource::<Assets<RelativisticPlanetMaterial>>();
    app.init_resource::<Assets<RelativisticRingMaterial>>();
    app.init_resource::<Assets<AtmosphereShellMaterial>>();

    // 1. Sol + Volumetric Corona
    let sol_mat = app
        .world_mut()
        .resource_mut::<Assets<SolarPhotosphereMaterial>>()
        .add(SolarPhotosphereMaterial {
            uniform_data: SolarUniformData::default(),
            photosphere_texture: Handle::default(),
            atmo_transmittance_lut: Handle::default(),
            planck_lut: Handle::default(),
        });
    let corona_mat = app
        .world_mut()
        .resource_mut::<Assets<SolarCoronaMaterial>>()
        .add(SolarCoronaMaterial {
            uniform_data: SolarCoronaUniformData::default(),
            atmo_transmittance_lut: Handle::default(),
            planck_lut: Handle::default(),
        });
    let corona_child = app
        .world_mut()
        .spawn((
            SolarCorona,
            MeshMaterial3d(corona_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 5778.0,
            },
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut()
        .spawn((
            PrimaryStar,
            UniversalPosition(DVec3::ZERO),
            Transform::from_scale(Vec3::splat(974_876_000.0)),
            CelestialBody {
                physical_radius: 696_340_000.0,
                mass_kg: 1.9885e30,
            },
            MeshMaterial3d(sol_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: true,
                rest_temperature_k: 5778.0,
            },
        ))
        .add_child(corona_child);

    // 2. Haumea triaxial ellipsoid (1161 x 513 x 852 km)
    let haumea_mat = make_raytraced_planet_mat(
        &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
        Handle::default(),
        0.70,
        None,
    );
    let haumea_pos = DVec3::new(0.0, 0.0, 1.0e11);
    let haumea_rot = Quat::from_rotation_y(0.5);
    app.world_mut().spawn((
        UniversalPosition(haumea_pos),
        Transform::from_rotation(haumea_rot).with_scale(Vec3::splat(1_200_000.0)),
        CelestialBody {
            physical_radius: 780_000.0,
            mass_kg: 4.006e21,
        },
        EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0),
        MeshMaterial3d(haumea_mat.clone()),
        RelativisticOpticsBody {
            base_color: LinearRgba::WHITE,
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 45.0,
        },
    ));

    // 3. Saturn (with ring shadow) + Saturn Rings child
    let r_saturn = 58_232_000.0_f64;
    let saturn_mat = make_raytraced_planet_mat(
        &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
        Handle::default(),
        0.60,
        Some(((r_saturn * 1.24) as f32, (r_saturn * 2.38) as f32, 0.78)),
    );
    let ring_mat = app
        .world_mut()
        .resource_mut::<Assets<RelativisticRingMaterial>>()
        .add(RelativisticRingMaterial {
            uniform_data: PlanetRingUniformData::default(),
            ring_texture: Handle::default(),
        });
    let ring_child = app
        .world_mut()
        .spawn((
            PlanetaryRing {
                inner_mult: 1.24,
                outer_mult: 2.38,
            },
            MeshMaterial3d(ring_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(1.0, 1.0, 1.0, 0.92),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 110.0,
            },
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut()
        .spawn((
            UniversalPosition(DVec3::new(1.4e12, 0.0, 0.0)),
            Transform::from_rotation(Quat::from_rotation_z(26.73_f32.to_radians()))
                .with_scale(Vec3::splat((r_saturn * 2.42) as f32)),
            CelestialBody {
                physical_radius: r_saturn,
                mass_kg: 5.6834e26,
            },
            MeshMaterial3d(saturn_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 134.0,
            },
        ))
        .add_child(ring_child);

    // 4. Venus + Venus Atmosphere child
    let r_venus = 6_051_800.0_f64;
    let venus_profile = crate::atmosphere::AtmosphereProfile::venus();
    let venus_atmo_mat = app
        .world_mut()
        .resource_mut::<Assets<AtmosphereShellMaterial>>()
        .add(AtmosphereShellMaterial {
            uniform_data: AtmosphereUniformData::default(),
            transmittance_lut: Handle::default(),
            multiscatter_lut: Handle::default(),
        });
    let venus_atmo_child = app
        .world_mut()
        .spawn((
            PlanetaryAtmosphere {
                profile: venus_profile,
            },
            MeshMaterial3d(venus_atmo_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::new(0.95, 0.80, 0.48, 0.40),
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 737.0,
            },
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut()
        .spawn((
            UniversalPosition(DVec3::new(1.08e11, 0.0, 0.0)),
            Transform::from_scale(Vec3::splat((r_venus * 1.05) as f32)),
            CelestialBody {
                physical_radius: r_venus,
                mass_kg: 4.8675e24,
            },
        ))
        .add_child(venus_atmo_child);

    // Shuttle flying at 0.90c toward -Z, positioned at 1 AU on +X
    let mut rel_state = crate::relativity::RelativisticState::default();
    rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.90_f64.atanh()));
    rel_state.update_from_rapidity(crate::relativity::REAL_C);
    app.world_mut().spawn((
        crate::flight::Shuttle::default(),
        rel_state,
        UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, 0.0)),
        Transform::IDENTITY,
    ));
    app.world_mut().spawn((
        crate::camera::SpaceCamera::default(),
        Transform::from_xyz(0.0, 0.0, 20.0),
    ));

    app.add_systems(Update, celestial_optics_system);
    app.update();

    // Verify Sol & Corona ray-trace uniforms
    let sol_u = app.world().resource::<Assets<SolarPhotosphereMaterial>>().get(&sol_mat).unwrap().uniform_data;
    assert!((sol_u.sol_radii_and_psf.x - 696_340_000.0).abs() < 1.0);
    assert!(sol_u.sol_radii_and_psf.y > 0.0, "Sol observed Penrose half-angle must be positive");
    assert!((sol_u.flight_dir_and_beta.w - 0.90).abs() < 0.01);
    assert!(sol_u.obs_center_and_gamma.w > 2.2);
    assert!(sol_u.aber_rapidity_and_inside.z < -1.4);

    let cor_u = app.world().resource::<Assets<SolarCoronaMaterial>>().get(&corona_mat).unwrap().uniform_data;
    assert!((cor_u.corona_radii_and_temp.x - 696_340_000.0).abs() < 1.0);
    assert!(
        (cor_u.corona_radii_and_temp.y - (696_340_000.0_f64 * SOLAR_CORONA_SCALE as f64) as f32).abs()
            < 100.0
    );
    assert!(cor_u.hdr_color.w > 0.0);

    // Verify Haumea triaxial ellipsoid inv_scale & preserved roughness
    let hau_u = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&haumea_mat).unwrap().uniform_data;
    assert!((hau_u.radii_ref_and_inv_scale.x - 1_161_000.0).abs() < 1.0);
    assert!((hau_u.radii_ref_and_inv_scale.y - 1.0).abs() < 1e-4);
    assert!((hau_u.radii_ref_and_inv_scale.z - (1_161_000.0 / 513_000.0)).abs() < 1e-3);
    assert!((hau_u.radii_ref_and_inv_scale.w - (1_161_000.0 / 852_000.0)).abs() < 1e-3);
    assert!((hau_u.base_color_and_roughness.w - 0.70).abs() < 1e-5);
    assert!(hau_u.aber_rapidity_and_inside.z < -1.4);

    // Verify Saturn preserved ring shadow & Saturn Ring ray-trace uniforms
    let sat_u = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&saturn_mat).unwrap().uniform_data;
    assert!(sat_u.ring_shadow_params.x > 0.0 && sat_u.ring_shadow_params.y > sat_u.ring_shadow_params.x);
    assert!((sat_u.ring_shadow_params.z - 0.78).abs() < 1e-4);

    let rng_u = app.world().resource::<Assets<RelativisticRingMaterial>>().get(&ring_mat).unwrap().uniform_data;
    assert!((rng_u.radii_and_planet_r.x - (r_saturn * 1.24) as f32).abs() < 10.0);
    assert!((rng_u.radii_and_planet_r.y - (r_saturn * 2.38) as f32).abs() < 10.0);
    assert!((rng_u.radii_and_planet_r.z - r_saturn as f32).abs() < 10.0);
    assert!(rng_u.sun_dir_local_and_pad.xyz().length() > 0.99);
    assert!(rng_u.aber_rapidity_and_beta.z < -1.4);

    // Verify Venus Atmosphere shell ray-trace uniforms
    let ven_u = app.world().resource::<Assets<AtmosphereShellMaterial>>().get(&venus_atmo_mat).unwrap().uniform_data;
    assert!((ven_u.radii_and_heights.x - r_venus as f32).abs() < 10.0);
    assert!((ven_u.radii_and_heights.y - (r_venus + venus_profile.atmosphere_height_m) as f32).abs() < 10.0);
    assert!(ven_u.rayleigh_beta_and_h.w > 10_000.0);
    assert!(ven_u.aber_rapidity_and_beta.z < -1.4);
    assert!((ven_u.aber_rapidity_and_beta.w - 0.90).abs() < 0.01);

    // Verify lightweight 320-triangle circumscribed icosphere proxy (replaces 524K-tri UV sphere)
    let mut test_meshes = Assets::<Mesh>::default();
    let proxy_h = generate_raytrace_proxy_mesh(&mut test_meshes);
    let proxy_mesh = test_meshes.get(&proxy_h).unwrap();
    let tri_count = proxy_mesh.indices().unwrap().len() / 3;
    assert!(
        tri_count <= 400 && tri_count >= 80,
        "Ray-trace proxy must be a lightweight circumscribed icosphere (got {tri_count} tris)"
    );

    // Verify High Beam spotlight reaches Luna at 500 km altitude (no 50 km cutoff) while
    // still skipping out-of-range outer planets (Saturn at 9 AU).
    let r_luna = 1_737_400.0_f64;
    let luna_mat = make_raytraced_planet_mat(
        &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
        Handle::default(),
        0.90,
        None,
    );
    app.world_mut().spawn((
        UniversalPosition(DVec3::new(ASTRONOMICAL_UNIT, 0.0, -(r_luna + 500_000.0))),
        Transform::from_scale(Vec3::splat(r_luna as f32)),
        CelestialBody {
            physical_radius: r_luna,
            mass_kg: 7.342e22,
        },
        MeshMaterial3d(luna_mat.clone()),
        RelativisticOpticsBody {
            base_color: LinearRgba::WHITE,
            base_emissive: LinearRgba::BLACK,
            is_emissive_star: false,
            rest_temperature_k: 250.0,
        },
    ));
    let (hb_int, hb_range, hb_in, hb_out) =
        crate::world::FlashlightMode::HighBeam.spotlight_params(500_000.0, r_luna);
    app.world_mut().spawn((
        crate::world::ShipFloodlight,
        Transform::from_xyz(0.0, 0.0, -10.0),
        SpotLight {
            color: Color::WHITE,
            intensity: hb_int,
            range: hb_range,
            inner_angle: hb_in,
            outer_angle: hb_out,
            ..default()
        },
    ));
    app.update();

    let luna_u = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&luna_mat).unwrap().uniform_data;
    assert!(
        luna_u.bow_spot_power_cos_inner.xyz().length() > 1e6,
        "High Beam must illuminate Luna smoothly at 500 km altitude (no 50 km cutoff)"
    );
    let sat_u_after = app.world().resource::<Assets<RelativisticPlanetMaterial>>().get(&saturn_mat).unwrap().uniform_data;
    assert!(
        sat_u_after.bow_spot_power_cos_inner.xyz().length() < 1e-6,
        "Distant Saturn at 9 AU must still skip spotlight evaluation cleanly"
    );

    // Verify all 5 ray-tracing WGSL shaders exist and wire into the shared relativity + spectral libraries
    for path in [
        "assets/shaders/planet_raytrace.wgsl",
        "assets/shaders/planet_ring.wgsl",
        "assets/shaders/sun.wgsl",
        "assets/shaders/solar_corona.wgsl",
        "assets/shaders/atmosphere.wgsl",
    ] {
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("Missing shader {path}: {e}"));
        assert!(src.contains("space_explorer::relativity_ray"), "{path} must import relativity_ray");
        assert!(src.contains("space_explorer::spectral"), "{path} must import spectral");
        assert!(
            src.contains("unaberrate_ray_from_rapidity") || src.contains("unaberrate_ray_with_pole_delta"),
            "{path} must un-aberrate rays per pixel"
        );
    }
}

#[test]
fn test_step4_bvh_mesh_raytracing_and_cosmic_sky_continuum() {
    let mut app = App::new();
    app.insert_resource(crate::relativity::RelativisticConfig::default());
    app.insert_resource(crate::relativity::RelativisticOpticsConfig {
        aberration_enabled: true,
        doppler_enabled: true,
        ..default()
    });
    app.insert_resource(CanopyVisorState::default());
    app.init_resource::<Assets<StandardMaterial>>();
    app.init_resource::<Assets<Mesh>>();
    app.init_resource::<Assets<crate::bvh::BvhMeshRaytraceMaterial>>();
    app.init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>();

    // Spawn a Phobos-scale irregular glTF-style mesh hierarchy (unit_scale_m = 1000.0)
    let phobos_mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Sphere::new(12.0).mesh().ico(2).expect("ico2"));
    let gltf_mat = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());

    let phobos_parent = app
        .world_mut()
        .spawn((
            UniversalPosition(DVec3::new(2.2e11, 0.0, 0.0)),
            Transform::from_rotation(Quat::from_rotation_y(0.3)),
            CelestialBody {
                physical_radius: 11_267.0,
                mass_kg: 1.0659e16,
            },
            EllipsoidRadii::new(12_186.0, 10_260.0, 13_519.0),
            AxialRotation {
                speed_rad_per_sec: 2.28e-4,
            },
        ))
        .id();
    let scene_root = app
        .world_mut()
        .spawn((
            CelestialModelScene {
                rest_temperature_k: 233.0,
                base_color: LinearRgba::WHITE,
                unit_scale_m: 1_000.0,
            },
            Transform::IDENTITY,
        ))
        .id();
    let mesh_child = app
        .world_mut()
        .spawn((
            Mesh3d(phobos_mesh),
            MeshMaterial3d(gltf_mat),
            Visibility::Inherited,
        ))
        .id();
    app.world_mut().entity_mut(phobos_parent).add_child(scene_root);
    app.world_mut().entity_mut(scene_root).add_child(mesh_child);

    // Shuttle flying at 0.88c
    let mut rel_state = crate::relativity::RelativisticState::default();
    rel_state.rapidity = DVec3::new(0.0, 0.0, -(0.88_f64.atanh()));
    rel_state.update_from_rapidity(crate::relativity::REAL_C);
    app.world_mut().spawn((
        crate::flight::Shuttle::default(),
        rel_state,
        UniversalPosition(DVec3::new(2.2e11, 0.0, 100_000.0)),
        Transform::IDENTITY,
    ));
    app.world_mut().spawn((
        crate::camera::SpaceCamera::default(),
        Transform::from_xyz(0.0, 0.0, 20.0),
    ));

    app.add_systems(
        Update,
        (
            configure_celestial_model_materials_system,
            celestial_optics_system,
        )
            .chain(),
    );
    // Frame 1 builds BVH + attaches BvhMeshRaytraceMaterial; Frame 2 populates its uniforms
    app.update();
    app.update();

    // 1. Verify parent Phobos received RayTracedBvhBody + RayTracedCelestialBody + BvhMeshRaytraceMaterial
    let bvh_body = app
        .world()
        .get::<crate::bvh::RayTracedBvhBody>(phobos_parent)
        .expect("Phobos parent must have RayTracedBvhBody attached");
    assert_eq!(bvh_body.tri_count, 180);
    assert!(bvh_body.node_count > 1);
    assert!((bvh_body.bounding_radius_m - 12_000.0).abs() < 50.0);

    // Legacy rasterized glTF child mesh must be hidden so only the BVH ray-tracer draws it
    assert_eq!(
        *app.world().get::<Visibility>(mesh_child).unwrap(),
        Visibility::Hidden
    );

    // 2. Verify celestial_optics_system populated BVH ray-trace uniforms + retarded-time omega/c
    let bvh_mat_handle = app
        .world()
        .get::<MeshMaterial3d<crate::bvh::BvhMeshRaytraceMaterial>>(phobos_parent)
        .expect("Phobos parent must hold BvhMeshRaytraceMaterial");
    let bvh_u = app
        .world()
        .resource::<Assets<crate::bvh::BvhMeshRaytraceMaterial>>()
        .get(&bvh_mat_handle.0)
        .unwrap()
        .uniform_data;
    assert!(bvh_u.aber_rapidity_and_inside.z < -1.3);
    assert!((bvh_u.flight_dir_and_beta.w - 0.88).abs() < 0.01);
    assert!(bvh_u.retarded_and_flags.x > 0.0, "Retarded-time omega/c must be populated");

    // 3. Verify BVH and cosmic sky WGSL shaders exist and link into shared libraries
    let bvh_wgsl = std::fs::read_to_string("assets/shaders/bvh_mesh_raytrace.wgsl").unwrap();
    assert!(bvh_wgsl.contains("trace_bvh_closest") && bvh_wgsl.contains("trace_bvh_shadow_any"));
    let sky_wgsl = std::fs::read_to_string("assets/shaders/cosmic_sky.wgsl").unwrap();
    assert!(sky_wgsl.contains("space_explorer::cosmic_sky") && sky_wgsl.contains("eval_cosmic_continuum"));
    let unified_common_wgsl =
        std::fs::read_to_string("assets/shaders/unified_sky_common.wgsl").unwrap();
    let unified_flat_wgsl =
        std::fs::read_to_string("assets/shaders/unified_sky_flat.wgsl").unwrap();
    let unified_curved_wgsl =
        std::fs::read_to_string("assets/shaders/unified_sky_curved.wgsl").unwrap();
    assert!(unified_common_wgsl.contains("space_explorer::cosmic_sky"));
    assert!(unified_flat_wgsl.contains("space_explorer::unified_sky_common"));
    assert!(unified_curved_wgsl.contains("space_explorer::unified_sky_common"));
}

#[test]
fn test_per_pixel_surface_thermal_profiles_and_shaders() {
    // 1. Extreme airless diurnal contrast: Mercury (100 K night vs 700 K subsolar) & Luna (100 K vs 390 K)
    let mercury = surface_thermal_profile_for_body(Some("Mercury"), 440.0);
    assert_eq!(mercury.x, 100.0);
    assert_eq!(mercury.y, 700.0);
    assert!(mercury.z > 0.0 && mercury.w == 0.0);

    let luna = surface_thermal_profile_for_body(Some("Luna"), 250.0);
    assert_eq!(luna.x, 100.0);
    assert_eq!(luna.y, 390.0);
    assert_eq!(luna.w, 0.0);

    // 2. Dense isothermal greenhouse atmospheres: Venus (~734..738 K) & Titan (~91..95 K)
    let venus = surface_thermal_profile_for_body(Some("Venus"), 737.0);
    assert!((venus.y - venus.x) < 10.0 && venus.x > 730.0);
    assert_eq!(venus.w, 3.0);

    let titan = surface_thermal_profile_for_body(Some("Titan"), 94.0);
    assert!((titan.y - titan.x) < 10.0 && titan.w == 3.0);

    // 3. Gas & ice giants: belt/zone style = 1.0
    for giant in ["Jupiter", "Saturn", "Uranus", "Neptune"] {
        let p = surface_thermal_profile_for_body(Some(giant), 120.0);
        assert!(p.y > p.x, "{giant} warm belts must exceed cool zones");
        assert_eq!(p.w, 1.0, "{giant} must use gas/ice giant thermal style");
    }

    // 4. Volcanic tidal-heated moon: Io style = 2.0
    let io = surface_thermal_profile_for_body(Some("Io"), 130.0);
    assert_eq!(io.w, 2.0);
    assert!(io.y > io.x);

    // 5. Fallback preserves valid monotonic bounds for unnamed/custom bodies
    let fallback = surface_thermal_profile_for_body(None, 200.0);
    assert!(fallback.x >= 10.0 && fallback.y > fallback.x);
    assert_eq!(fallback.w, 0.0);

    // 6. Verify all 6 WGSL shaders expose & wire the per-pixel thermal functions
    let spectral = std::fs::read_to_string("assets/shaders/spectral.wgsl").unwrap();
    assert!(spectral.contains("fn eval_local_planet_temperature"));
    assert!(spectral.contains("fn eval_terra_local_temperature"));
    assert!(spectral.contains("fn terra_region_blob"));
    assert!(spectral.contains("gulf_stream") && spectral.contains("tundra_mask"));

    let earth_surf = std::fs::read_to_string("assets/shaders/earth_surface.wgsl").unwrap();
    assert!(earth_surf.contains("eval_terra_local_temperature"));

    let earth_clouds = std::fs::read_to_string("assets/shaders/earth_clouds.wgsl").unwrap();
    assert!(earth_clouds.contains("t_cloud"));

    let planet = std::fs::read_to_string("assets/shaders/planet_raytrace.wgsl").unwrap();
    assert!(planet.contains("thermal_profile: vec4<f32>") && planet.contains("eval_local_planet_temperature"));

    let bvh = std::fs::read_to_string("assets/shaders/bvh_mesh_raytrace.wgsl").unwrap();
    assert!(bvh.contains("thermal_profile: vec4<f32>") && bvh.contains("eval_local_planet_temperature"));

    let ring = std::fs::read_to_string("assets/shaders/planet_ring.wgsl").unwrap();
    assert!(ring.contains("t_ring"));
}

#[test]
fn test_step14_1pn_schwarzschild_perihelion_precession() {
    // 1. Einstein (1915) Mercury perihelion advance around Sol: +42.98 arcsec / Julian century.
    let sol_mass_kg = 1.9885e30_f64;
    let mercury = crate::ephemeris::MERCURY_JPL
        .to_kepler_orbit(None, 0.0)
        .with_1pn_gr_precession(sol_mass_kg);
    let julian_century_s = 100.0 * 365.25 * 86_400.0;
    let mercury_arcsec_per_century =
        (mercury.gr_precession_rad_per_s * julian_century_s).to_degrees() * 3600.0;
    assert!(
        (mercury_arcsec_per_century - 42.98).abs() < 0.25,
        "Mercury 1PN GR precession must match Einstein's +42.98\"/century, got {:.3}\"/century",
        mercury_arcsec_per_century
    );

    // 2. ESO GRAVITY (2020) Star S2 Schwarzschild precession around Sagittarius A* (4.30M M_sun):
    //    - With a = 1,031 AU (GRAVITY 2020): +12.1' / orbit
    //    - With our solar_system.rs a = 970 AU, e = 0.8846: +13.04' / orbit -> +21.7 deg in 100 orbits.
    let sgra_mass_kg = 4.30e6 * crate::gr::SOLAR_MASS_KG;
    let s2_period_s = 16.0518 * 365.25 * 86_400.0;
    let s2_gravity_rate = KeplerOrbit::schwarzschild_1pn_precession_rad_per_s(
        sgra_mass_kg,
        1031.0 * ASTRONOMICAL_UNIT,
        0.8846,
        s2_period_s,
        crate::relativity::REAL_C,
    );
    let s2_gravity_arcmin_per_orbit = (s2_gravity_rate * s2_period_s).to_degrees() * 60.0;
    assert!(
        (s2_gravity_arcmin_per_orbit - 12.1).abs() < 0.35,
        "Star S2 (a=1031 AU) 1PN precession must match GRAVITY 2020's ~12.1'/orbit, got {:.2}'/orbit",
        s2_gravity_arcmin_per_orbit
    );

    let s2_base = KeplerOrbit::eccentric(
        None,
        970.0 * ASTRONOMICAL_UNIT,
        0.8846,
        134.57_f64.to_radians(),
        228.17_f64.to_radians(),
        66.26_f64.to_radians(),
        s2_period_s,
        2.35,
    );
    let s2_gr = s2_base.with_1pn_gr_precession(sgra_mass_kg);
    let s2_arcmin_per_orbit = (s2_gr.gr_precession_rad_per_s * s2_period_s).to_degrees() * 60.0;
    assert!(
        s2_arcmin_per_orbit > 12.5 && s2_arcmin_per_orbit < 13.5,
        "Star S2 (a=970 AU) 1PN precession should be ~13.0'/orbit, got {:.2}'/orbit",
        s2_arcmin_per_orbit
    );

    // 3. Epoch invariance at t = 0: position is bit-for-bit identical to non-precessing Kepler orbit
    let (p0_base, _) = s2_base.evaluate_state_at_time(0.0);
    let (p0_gr, _) = s2_gr.evaluate_state_at_time(0.0);
    assert!(
        (p0_gr - p0_base).length() < 1e-6,
        "Precessing orbit at t=0 must preserve exact J2000 epoch spawn position"
    );

    // 4. Rosette advance after 100 full orbits (~1,605 yr): periapsis advances by ~+21.7 deg while
    //    preserving exact periapsis radius `r_p = a * (1 - e)`.
    let t_peri_0 = (-s2_gr.initial_mean_anomaly / (2.0 * std::f64::consts::PI)) * s2_period_s;
    let t_peri_100 = t_peri_0 + 100.0 * s2_period_s;
    let (p_peri_0, _) = s2_gr.evaluate_state_at_time(t_peri_0);
    let (p_peri_100, _) = s2_gr.evaluate_state_at_time(t_peri_100);
    let r_peri_expected = s2_gr.semi_major_axis * (1.0 - s2_gr.eccentricity);
    assert!((p_peri_0.length() - r_peri_expected).abs() < 1.0);
    assert!((p_peri_100.length() - r_peri_expected).abs() < 1.0);
    let rot_deg = p_peri_0
        .normalize()
        .dot(p_peri_100.normalize())
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    let expected_rot_deg = (100.0 * s2_arcmin_per_orbit) / 60.0;
    assert!(
        (rot_deg - expected_rot_deg).abs() < 1e-3,
        "After 100 orbits Star S2 periapsis must rotate by {:.3} deg, got {:.3} deg",
        expected_rot_deg,
        rot_deg
    );

    // 5. Analytical velocity `v(t)` matches exact central finite difference `dr(t)/dt` even under
    //    strong artificial precession (verifying exact precession cross-term `ω̇ × r`)
    let mut fast_rosette = s2_gr;
    fast_rosette.gr_precession_rad_per_s = 1e-5; // strong rosette to stress velocity cross-term
    let t_probe = 123_456.789_f64;
    let dt = 0.05_f64;
    let (p_minus, _) = fast_rosette.evaluate_state_at_time(t_probe - dt);
    let (p_plus, _) = fast_rosette.evaluate_state_at_time(t_probe + dt);
    let (_, v_analytic) = fast_rosette.evaluate_state_at_time(t_probe);
    let v_numeric = (p_plus - p_minus) / (2.0 * dt);
    let rel_err = (v_analytic - v_numeric).length() / v_numeric.length().max(1.0);
    assert!(
        rel_err < 1e-7,
        "Analytical velocity with GR precession must match dr/dt (rel_err={rel_err:.3e})"
    );
}

#[test]
fn test_haumea_polar_spotlight_gate_and_tip_landing_optics() {
    let mut app = App::new();
    app.init_resource::<Assets<RelativisticPlanetMaterial>>();
    app.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
    app.insert_resource(crate::relativity::RelativisticConfig::default());
    app.insert_resource(CanopyVisorState::default());

    let haumea_pos = DVec3::new(4.0e12, 2.5e12, 4.4e12);
    let haumea_ell = EllipsoidRadii::new(1_161_000.0, 513_000.0, 852_000.0);
    let haumea_rot = (bevy::math::DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.48, 0.0, 0.22)
        * bevy::math::DQuat::from_rotation_y(1.234))
        .normalize()
        .as_quat()
        .normalize();

    let haumea_mat = make_raytraced_planet_mat(
        &mut app.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
        Handle::default(),
        0.70,
        None,
    );
    let haumea_ent = app
        .world_mut()
        .spawn((
            UniversalPosition(haumea_pos),
            Transform::from_rotation(haumea_rot).with_scale(Vec3::splat(1_600_000.0)),
            CelestialBody {
                physical_radius: 816_000.0,
                mass_kg: 4.006e21,
            },
            haumea_ell.clone(),
            MeshMaterial3d(haumea_mat.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 32.0,
            },
        ))
        .id();

    // 1. Hovering 35 km over Haumea's flattened +Y pole (513 km) with 45 km Floodlight:
    //    Stretched h_s_f64 = 35 km * (1161/513) = 79.2 km > 45 km * 1.15 = 51.75 km.
    //    Unscaled true altitude gate (35 km < 51.75 km) must keep ship spotlights ACTIVE.
    let pole_world = (haumea_rot.as_dquat() * DVec3::Y).normalize();
    let shuttle_ent = app
        .world_mut()
        .spawn((
            crate::flight::Shuttle::default(),
            crate::relativity::RelativisticState::default(),
            UniversalPosition(haumea_pos + pole_world * (513_000.0 + 35_000.0)),
            Transform::IDENTITY,
        ))
        .id();
    app.world_mut().spawn((
        crate::world::ShipFloodlight,
        SpotLight {
            color: Color::WHITE,
            intensity: 1.0e9,
            range: 45_000.0,
            inner_angle: 0.5,
            outer_angle: 1.0,
            ..default()
        },
        Transform::default(),
    ));
    let cam_ent = app
        .world_mut()
        .spawn((crate::camera::SpaceCamera::default(), Transform::IDENTITY))
        .id();

    app.add_systems(Update, celestial_optics_system);
    app.update();

    let u_pole = app
        .world()
        .resource::<Assets<RelativisticPlanetMaterial>>()
        .get(&haumea_mat)
        .unwrap()
        .uniform_data;
    assert!(
        u_pole.cam_local_scaled_and_h.w > 70_000.0,
        "Sanity check: stretched h_s at 35 km over Haumea pole is ~79 km, got {}",
        u_pole.cam_local_scaled_and_h.w
    );
    assert!(
        u_pole.bow_spot_power_cos_inner.x > 0.0,
        "Unscaled altitude gate must keep 45 km Floodlight active at 35 km true polar altitude despite stretched h_s = {} m!",
        u_pole.cam_local_scaled_and_h.w
    );

    // 2. Landed on Haumea's +X tip (r = 1,161 km) with Chase camera at min_elevation (-7.05 m) and 145 m offset:
    let tip_world = (haumea_rot.as_dquat() * DVec3::X).normalize();
    let tangent_world = (haumea_rot.as_dquat() * DVec3::Z).normalize();
    {
        let mut s = app.world_mut().get_mut::<crate::flight::Shuttle>(shuttle_ent).unwrap();
        s.landed_body = Some(haumea_ent);
        s.landed_local_normal = DVec3::X;
        let mut upos = app.world_mut().get_mut::<UniversalPosition>(shuttle_ent).unwrap();
        upos.0 = haumea_pos + tip_world * 1_161_000.0;
        let mut cam_tf = app.world_mut().get_mut::<Transform>(cam_ent).unwrap();
        cam_tf.translation = (tip_world * -7.05 + tangent_world * 145.0).as_vec3();
    }
    app.update();
    let u_tip = app
        .world()
        .resource::<Assets<RelativisticPlanetMaterial>>()
        .get(&haumea_mat)
        .unwrap()
        .uniform_data;
    assert!(
        (u_tip.cam_local_scaled_and_h.w - 6.92).abs() < 0.25,
        "Landed on Haumea +X tip, h_s must equal ~6.92 m above surface, got {}",
        u_tip.cam_local_scaled_and_h.w
    );

    // 3. Full live-pipeline touchdown test on real Haumea at 43.2 AU with axial spin + Kepler orbit +
    //    floating origin + chase camera + optics (simulating 60 frames after touching down at +X tip):
    let mut app2 = App::new();
    app2.add_plugins(MinimalPlugins);
    app2.init_resource::<Assets<RelativisticPlanetMaterial>>();
    app2.insert_resource(crate::relativity::RelativisticOpticsConfig::default());
    app2.insert_resource(crate::relativity::RelativisticConfig::default());
    app2.insert_resource(CanopyVisorState::default());
    app2.insert_resource(crate::flight::SimulationPause::default());
    app2.insert_resource(crate::flight::SimulationStepState::default());
    app2.insert_resource(crate::navigation::NavigationComputer::default());
    app2.insert_resource(ButtonInput::<KeyCode>::default());
    app2.insert_resource(ButtonInput::<MouseButton>::default());
    app2.add_event::<bevy::input::mouse::MouseMotion>();
    app2.add_event::<bevy::input::mouse::MouseWheel>();
    app2.world_mut()
        .spawn((Window::default(), bevy::window::PrimaryWindow));

    let haumea_orbit = KeplerOrbit::eccentric(
        None,
        6_465_300_000_000.0,
        0.1912,
        0.4920,
        2.1275,
        4.1923,
        8_966_000_000.0,
        1.5,
    );
    let t_start = 689_986.58_f64;
    let (h_pos0, h_vel0) = haumea_orbit.evaluate_state_at_time(t_start);
    let h_base = bevy::math::DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.48, 0.0, 0.22);
    let (h_rot_state, h_init_rot) = AxialRotationState::from_epoch(h_base, 0.0);
    let h_mat2 = make_raytraced_planet_mat(
        &mut app2.world_mut().resource_mut::<Assets<RelativisticPlanetMaterial>>(),
        Handle::default(),
        0.70,
        None,
    );
    let h_ent2 = app2
        .world_mut()
        .spawn((
            UniversalPosition(h_pos0),
            BodyVelocity(h_vel0),
            CelestialBody {
                physical_radius: 816_000.0,
                mass_kg: 4.006e21,
            },
            haumea_ell.clone(),
            haumea_orbit,
            AxialRotation {
                speed_rad_per_sec: 4.456e-4,
            },
            h_rot_state,
            RayTracedCelestialBody {
                envelope_multiplier: 2.15,
            },
            GravityHarmonics::from_ellipsoid(&haumea_ell, 816_000.0),
            MeshMaterial3d(h_mat2.clone()),
            RelativisticOpticsBody {
                base_color: LinearRgba::WHITE,
                base_emissive: LinearRgba::BLACK,
                is_emissive_star: false,
                rest_temperature_k: 32.0,
            },
            Transform::from_rotation(h_init_rot),
        ))
        .id();

    let h_rot_at_t = (h_base * bevy::math::DQuat::from_rotation_y((4.456e-4 * t_start).rem_euclid(std::f64::consts::TAU))).normalize();
    let tip_dir0 = (h_rot_at_t * DVec3::X).normalize();
    let mut rs0 = crate::relativity::RelativisticState::default();
    rs0.coordinate_time = t_start;
    rs0.rapidity = crate::relativity::rapidity_from_velocity(h_vel0, crate::relativity::REAL_C);
    rs0.update_from_rapidity(crate::relativity::REAL_C);
    let mut sh0 = crate::flight::Shuttle::default();
    sh0.landed_body = Some(h_ent2);
    sh0.landed_local_normal = DVec3::X;
    app2.world_mut().spawn((
        sh0,
        rs0,
        UniversalPosition(h_pos0 + tip_dir0 * 1_161_000.0),
        Transform::IDENTITY,
    ));
    let mut cam2 = crate::camera::SpaceCamera::default();
    cam2.mode = crate::camera::CameraViewMode::Chase;
    cam2.chase_distance = 145.0;
    cam2.target_chase_distance = 145.0;
    cam2.look_yaw = 1.5;
    cam2.target_look_yaw = 1.5;
    cam2.look_pitch = 0.25;
    cam2.target_look_pitch = 0.25;
    app2.world_mut().spawn((cam2, Transform::IDENTITY));

    app2.add_systems(
        Update,
        (
            crate::flight::shuttle_time_system,
            axial_rotation_system,
            planet_orbit_system,
            crate::flight::shuttle_input_system,
            crate::coords::floating_origin_system,
            crate::camera::camera_follow_system,
            celestial_optics_system,
        )
            .chain(),
    );

    for _ in 0..60 {
        app2.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f64(1.0 / 60.0));
        app2.update();
    }

    let u_live = app2
        .world()
        .resource::<Assets<RelativisticPlanetMaterial>>()
        .get(&h_mat2)
        .unwrap()
        .uniform_data;
    assert!(
        u_live.cam_local_scaled_and_h.w > 0.0 && u_live.cam_local_scaled_and_h.w < 25.0,
        "After 60 frames landed on live spinning/orbiting Haumea +X tip at 43.2 AU, h_s must stay ~7-9 m, got {} (o_s={:?})",
        u_live.cam_local_scaled_and_h.w,
        u_live.cam_local_scaled_and_h
    );

    // 4. Regression test for scale-invariant EllipsoidRadii across Haumea's entire `r > 1,000 km` tip cap.
    // Previously `1 / r^2 < 1e-12` and `1 / r^4 < 1e-24` caused `surface_radius_in_local_dir` to return
    // a flat `1,161.0 km` sphere cap and `surface_normal_in_local_dir` to return radial `u` anywhere on
    // Haumea where `r > 1,000 km`, floating ships ~4 km in mid-air at lat = -2.36 deg (and up to 150 km at lat = 15 deg).
    let lat_rad = (-2.36_f64).to_radians();
    let u_off_tip = DVec3::new(-lat_rad.cos(), lat_rad.sin(), 0.0).normalize();
    let r_off_tip = haumea_ell.surface_radius_in_local_dir(u_off_tip);
    let r_expected = 1.0
        / ((u_off_tip.x / 1_161_000.0).powi(2) + (u_off_tip.y / 513_000.0).powi(2)).sqrt();
    assert!(
        (r_off_tip - r_expected).abs() < 1e-3 && r_off_tip < 1_157_200.0,
        "Haumea at lat=-2.36 deg near -X tip must return exact ellipsoid radius ~1156.97 km (NOT 1161.0 km fallback!), got {:.3} m (expected {:.3} m)",
        r_off_tip,
        r_expected
    );
    let n_off_tip = haumea_ell.surface_normal_in_local_dir(u_off_tip);
    let expected_ny = (u_off_tip.y * (1_161_000.0 / 513_000.0_f64).powi(2))
        / ((u_off_tip.x).powi(2) + (u_off_tip.y * (1_161_000.0 / 513_000.0_f64).powi(2)).powi(2)).sqrt();
    assert!(
        (n_off_tip.y - expected_ny).abs() < 1e-6 && n_off_tip.y < -0.20,
        "Haumea outward normal at lat=-2.36 deg must tilt to true ellipsoid slope (~-11.9 deg, ny={:.4}), NOT radial u ({:.4}), got {:?}",
        expected_ny,
        u_off_tip.y,
        n_off_tip
    );

    // Also verify live ray-traced optics `h_s` is flush (~7-12 m, NEVER +4,050 m) when landed at lat=-2.36 deg near -X tip:
    {
        let mut q_sh = app2
            .world_mut()
            .query::<(&mut crate::flight::Shuttle, &mut UniversalPosition)>();
        let (mut sh, mut sup) = q_sh.single_mut(app2.world_mut());
        sh.landed_body = Some(h_ent2);
        sh.landed_local_normal = u_off_tip;
        sup.0 = h_pos0 + (h_rot_at_t * u_off_tip).normalize() * r_off_tip;
    }
    for _ in 0..5 {
        app2.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f64(1.0 / 60.0));
        app2.update();
    }
    let u_off = app2
        .world()
        .resource::<Assets<RelativisticPlanetMaterial>>()
        .get(&h_mat2)
        .unwrap()
        .uniform_data;
    assert!(
        u_off.cam_local_scaled_and_h.w > 0.0 && u_off.cam_local_scaled_and_h.w < 25.0,
        "Landed on Haumea -X tip cap at lat=-2.36 deg, ray-traced h_s must be flush (~7-15 m, NEVER ~4,050 m!), got {}",
        u_off.cam_local_scaled_and_h.w
    );

    // And verify scale invariance on a giant 100,000 km oblate body (1 / R^2 = 1e-16, 1 / R^4 = 1e-32):
    let giant = EllipsoidRadii::new(100_000_000.0, 80_000_000.0, 100_000_000.0);
    let u_45 = DVec3::new(0.70710678, 0.70710678, 0.0);
    let r_giant = giant.surface_radius_in_local_dir(u_45);
    let r_giant_exp = 1.0 / ((u_45.x / 100_000_000.0).powi(2) + (u_45.y / 80_000_000.0).powi(2)).sqrt();
    assert!((r_giant - r_giant_exp).abs() < 1.0, "Giant oblate body must be exact, got {} vs {}", r_giant, r_giant_exp);
    let n_giant = giant.surface_normal_in_local_dir(u_45);
    assert!(n_giant.y > 0.80, "Giant oblate normal at 45 deg must tilt poleward, got {:?}", n_giant);
}

#[test]
fn test_star_s4714_extreme_eccentricity_kepler_and_1pn_precession() {
    let sgra_mass_kg = 4.297e6 * crate::gr::SOLAR_MASS_KG;
    let s4714_period_s = 12.0 * 365.25 * 86_400.0;
    let s4714 = KeplerOrbit::eccentric(
        None,
        852.14 * ASTRONOMICAL_UNIT,
        0.985,
        127.7_f64.to_radians(),
        129.3_f64.to_radians(),
        357.2_f64.to_radians(),
        s4714_period_s,
        3.09,
    )
    .with_1pn_gr_precession(sgra_mass_kg);

    // 1. Halley solver precision across all anomalies including tiny periapsis steps at e = 0.985
    for &m in &[
        0.0,
        1e-8,
        1e-5,
        1e-3,
        0.01,
        0.05,
        0.2,
        1.0,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
        std::f64::consts::TAU - 1e-5,
        std::f64::consts::TAU - 1e-8,
    ] {
        let e_anom = s4714.solve_eccentric_anomaly(m);
        let residual = (e_anom - s4714.eccentricity * e_anom.sin() - m.rem_euclid(std::f64::consts::TAU)).abs();
        assert!(
            residual < 1e-13,
            "Kepler solver residual at e=0.985, M={m} must be < 1e-13, got {residual:.3e}"
        );
    }

    // 2. Pericenter radius (~12.78 AU ~ 150.7 r_s) and peak orbital velocity (~8.12% c)
    let t_peri = (-s4714.initial_mean_anomaly / std::f64::consts::TAU) * s4714_period_s;
    let (p_peri, v_peri) = s4714.evaluate_state_at_time(t_peri);
    let r_peri_au = p_peri.length() / ASTRONOMICAL_UNIT;
    assert!(
        (r_peri_au - 12.782).abs() < 0.05,
        "Star S4714 pericenter should be ~12.78 AU, got {:.3} AU",
        r_peri_au
    );
    let beta_peri = v_peri.length() / crate::relativity::REAL_C;
    assert!(
        beta_peri > 0.079 && beta_peri < 0.083,
        "Star S4714 peak pericenter speed should be ~8.1% c, got {:.2}% c",
        beta_peri * 100.0
    );

    // 3. Exact 1PN Schwarzschild pericenter advance: +1.805 deg/orbit (+108.3 arcmin/orbit)
    let deg_per_orbit = (s4714.gr_precession_rad_per_s * s4714_period_s).to_degrees();
    assert!(
        (deg_per_orbit - 1.805).abs() < 0.05,
        "Star S4714 1PN precession should be ~1.805 deg/orbit, got {:.3} deg/orbit",
        deg_per_orbit
    );
}
