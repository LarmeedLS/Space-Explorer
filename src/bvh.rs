//! Software Flat BVH2 Engine for Per-Pixel Relativistic Ray-Tracing of Irregular 3D Meshes
//! (Zero hardware ray-tracing required; runs on any Vulkan / WebGPU / Metal / DX12 iGPU).
//!
//! Builds a cache-friendly Jacco Bikker 32-byte flat BVH2 using 8-bin Surface Area Heuristic (SAH)
//! on the CPU when irregular `.glb` models (such as NASA's 32,040-triangle Phobos and
//! 32,512-triangle Deimos) finish loading, uploads nodes & precomputed Möller–Trumbore triangles
//! into Bevy `ShaderStorageBuffer`s (~3.7 MB VRAM per moon), and renders them through
//! `assets/shaders/bvh_mesh_raytrace.wgsl` with exact per-pixel aberration, Terrell–Penrose
//! retarded-time spin delay, real ray-traced crater self-shadowing, 16-band CIE 1931 spectral
//! Doppler, exact D² ship spotlights, and Reversed-Z `@builtin(frag_depth)`.

use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, MeshVertexBufferLayoutRef, VertexAttributeValues};
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
};
use bevy::render::storage::ShaderStorageBuffer;

/// Maximum triangles stored per BVH2 leaf node (balances memory vs. traversal speed)
const MAX_LEAF_TRIS: usize = 4;
/// Number of SAH evaluation bins per split axis
const SAH_BINS: usize = 8;

#[allow(dead_code)]
mod gpu_bvh_types {
    use super::*;

    /// 32-byte flat BVH2 node (16-byte aligned for WGSL storage buffers):
    /// - If `tri_count == 0`: internal node whose two children live at `left_first` and `left_first + 1`.
    /// - If `tri_count > 0`: leaf node whose triangles live contiguously at `tris[left_first .. left_first + tri_count]`.
    #[derive(Clone, Copy, Debug, Default, ShaderType)]
    pub struct GpuBvhNode {
        pub aabb_min: Vec3,
        pub left_first: u32,
        pub aabb_max: Vec3,
        pub tri_count: u32,
    }

    /// 96-byte precomputed Möller–Trumbore triangle with smooth vertex normals & UVs (6 × `vec4<f32>`):
    /// - `v0_u0 = (v0.x, v0.y, v0.z, uv0.x)`
    /// - `e1_v0 = (e1.x, e1.y, e1.z, uv0.y)` where `e1 = v1 - v0`
    /// - `e2_u1 = (e2.x, e2.y, e2.z, uv1.x)` where `e2 = v2 - v0`
    /// - `n0_v1 = (n0.x, n0.y, n0.z, uv1.y)`
    /// - `n1_u2 = (n1.x, n1.y, n1.z, uv2.x)`
    /// - `n2_v2 = (n2.x, n2.y, n2.z, uv2.y)`
    #[derive(Clone, Copy, Debug, Default, ShaderType)]
    pub struct GpuBvhTriangle {
        pub v0_u0: Vec4,
        pub e1_v0: Vec4,
        pub e2_u1: Vec4,
        pub n0_v1: Vec4,
        pub n1_u2: Vec4,
        pub n2_v2: Vec4,
    }

    /// 48-byte shadow-only Möller–Trumbore triangle (`v0`, `e1 = v1 - v0`, `e2 = v2 - v0`, 3 × `vec4<f32>`).
    /// Half the VRAM footprint of `GpuBvhTriangle` (~9.6 MB for all 200,952 Corvette triangles).
    #[derive(Clone, Copy, Debug, Default, ShaderType)]
    pub struct GpuShadowTriangle {
        pub v0: Vec4,
        pub e1: Vec4,
        pub e2: Vec4,
    }

    /// GPU Uniform data for per-pixel software-BVH relativistic ray-traced irregular meshes
    /// (`assets/shaders/bvh_mesh_raytrace.wgsl` — Phobos, Deimos, and future `.glb` bodies).
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct BvhRaytraceUniformData {
        /// XYZ = unit world-space direction from body toward Sol, W = solar illuminance scale
        pub sun_dir_and_intensity: Vec4,
        /// RGB = rest-frame material tint, A = perceptual roughness
        pub base_color_and_roughness: Vec4,
        /// XYZ = body-local camera position relative to mesh origin (`inv_rot * ro`, meters),
        /// W = exact f64 distance `|ro|` (meters)
        pub cam_local_and_dist: Vec4,
        /// XYZ = body-local unit vector from camera toward mesh origin (`-ro_local / |ro|`),
        /// W = bounding sphere radius (meters)
        pub center_unit_local_and_bound: Vec4,
        /// Inverse axial rotation quaternion (world -> body-local)
        pub inv_rot_quat: Vec4,
        /// Forward axial rotation quaternion (body-local -> world)
        pub rot_quat: Vec4,
        /// XYZ = relative rapidity for per-pixel ray un-aberration, W = 1.0 if camera inside proxy
        pub aber_rapidity_and_inside: Vec4,
        /// XYZ = unit relative flight direction, W = relative beta (0 if F5 OFF)
        pub flight_dir_and_beta: Vec4,
        /// X = relative gamma (>= 1.0), Y = rest temperature (K), Z = canopy visor tint, W = starlight floor
        pub doppler_params: Vec4,
        /// X = omega_rad_s / c (rad/m for exact Terrell-Penrose retarded-time spin twist),
        /// Y = t_ref_m (closest-surface reference distance), Z = has_texture (1.0 or 0.0), W = shadow_strength
        pub retarded_and_flags: Vec4,
        /// Ship bow spotlights (with exact round-trip D^2 Doppler)
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        /// Ship ventral belly landing floodlight
        pub belly_spot_pos_inv_range_sq: Vec4,
        pub belly_spot_dir_cos_outer: Vec4,
        pub belly_spot_power_cos_inner: Vec4,
        /// Primary analytical eclipse occluder (e.g. Mars eclipsing Phobos & Deimos)
        pub eclipse_occ0_rel_and_r: Vec4,
        pub eclipse_occ0_params: Vec4,
        /// Secondary analytical eclipse occluder
        pub eclipse_occ1_rel_and_r: Vec4,
        pub eclipse_occ1_params: Vec4,
        /// Per-pixel surface thermal profile: x = t_night_k, y = t_subsolar_k, z = afternoon lag (rad), w = style
        pub thermal_profile: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion mapping observer-frame un-aberrated rays into
        /// the body's proper rest-frame axes (`(0,0,0,1)` for collinear boosts)
        pub wigner_quat: Vec4,
        /// Effective body velocity boost for exact universal-frame retarded depth conversion:
        /// XYZ = `beta_body`, W = `gamma_body` (`<= 1.0` fast-out for slow/stationary bodies)
        pub body_beta_and_gamma: Vec4,
        /// Per-object General Relativistic frequency shift & flags:
        /// X = `g_emit * g_obs` (`<= 0.0` defaults to `1.0`), Y/Z/W = reserved
        pub rel_gr_params: Vec4,
        /// Ship main-engine firelight: XYZ = midpoint of Left & Right nozzles in world space (m), W = 1 / range^2
        pub engine_light_pos_inv_range_sq: Vec4,
        /// Ship main-engine firelight: XYZ = unit exhaust direction (+Z_ship) in world space, W = glowing flame length (m)
        pub engine_light_axis_and_len: Vec4,
        /// Ship main-engine firelight: XYZ = unit ship-right (+X_ship) in world space, W = half-separation between nozzles (18.45 m)
        pub engine_light_right_and_sep: Vec4,
        /// Ship main-engine firelight: RGB = per-engine candela * linear hue, W = pad
        pub engine_light_power_and_pad: Vec4,
    }
}

pub use gpu_bvh_types::{BvhRaytraceUniformData, GpuBvhNode, GpuBvhTriangle, GpuShadowTriangle};

/// Axis-aligned bounding box helper for SAH BVH construction
#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    fn grow_aabb(&mut self, other: Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    #[inline]
    fn half_area(&self) -> f32 {
        let e = (self.max - self.min).max(Vec3::ZERO);
        e.x * e.y + e.y * e.z + e.z * e.x
    }
}

#[derive(Clone, Copy)]
struct BuildTri {
    gpu: GpuBvhTriangle,
    aabb: Aabb,
    centroid: Vec3,
}

/// Built CPU/GPU flat BVH2 for any triangle mesh scaled into physical meters
#[derive(Clone, Debug)]
pub struct MeshBvh {
    pub nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuBvhTriangle>,
    /// Maximum Euclidean vertex distance from body-local origin (meters)
    pub bounding_radius_m: f64,
    /// Maximum depth reached during construction (verified <= 32 for WGSL fixed stack)
    pub max_depth: usize,
}

/// CPU ray-hit result returned by `MeshBvh::trace_ray` (used by unit tests & diagnostics)
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct BvhRayHit {
    pub t: f32,
    pub normal: Vec3,
    pub uv: Vec2,
    pub tri_index: usize,
}

impl MeshBvh {
    /// Builds a flat SAH BVH2 directly from a Bevy `Mesh` scaled by `unit_scale_m` into meters.
    pub fn from_bevy_mesh(mesh: &Mesh, unit_scale_m: f64) -> Option<Self> {
        let positions: Vec<Vec3> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION)? {
            VertexAttributeValues::Float32x3(v) => v
                .iter()
                .map(|p| {
                    Vec3::new(
                        (p[0] as f64 * unit_scale_m) as f32,
                        (p[1] as f64 * unit_scale_m) as f32,
                        (p[2] as f64 * unit_scale_m) as f32,
                    )
                })
                .collect(),
            _ => return None,
        };
        if positions.len() < 3 {
            return None;
        }

        let normals: Option<Vec<Vec3>> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(n)) if n.len() == positions.len() => Some(
                n.iter()
                    .map(|v| Vec3::from_array(*v).normalize_or_zero())
                    .collect(),
            ),
            _ => None,
        };

        let uvs: Option<Vec<Vec2>> = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(u)) if u.len() == positions.len() => {
                Some(u.iter().map(|v| Vec2::from_array(*v)).collect())
            }
            _ => None,
        };

        let raw_indices: Vec<usize> = match mesh.indices() {
            Some(Indices::U32(idx)) => idx.iter().map(|&i| i as usize).collect(),
            Some(Indices::U16(idx)) => idx.iter().map(|&i| i as usize).collect(),
            None => (0..positions.len()).collect(),
        };

        let mut build_tris = Vec::with_capacity(raw_indices.len() / 3);
        let mut max_r_sq = 0.0_f64;
        for chunk in raw_indices.chunks_exact(3) {
            let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
            if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                continue;
            }
            let v0 = positions[i0];
            let v1 = positions[i1];
            let v2 = positions[i2];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let face_n = e1.cross(e2);
            if face_n.length_squared() <= 1e-12 {
                continue;
            }
            let face_unit = face_n.normalize();

            for v in [v0, v1, v2] {
                let r2 = (v.x as f64).powi(2) + (v.y as f64).powi(2) + (v.z as f64).powi(2);
                if r2 > max_r_sq {
                    max_r_sq = r2;
                }
            }

            let n0 = normals
                .as_ref()
                .map(|ns| if ns[i0].length_squared() > 1e-6 { ns[i0] } else { face_unit })
                .unwrap_or(face_unit);
            let n1 = normals
                .as_ref()
                .map(|ns| if ns[i1].length_squared() > 1e-6 { ns[i1] } else { face_unit })
                .unwrap_or(face_unit);
            let n2 = normals
                .as_ref()
                .map(|ns| if ns[i2].length_squared() > 1e-6 { ns[i2] } else { face_unit })
                .unwrap_or(face_unit);

            let uv0 = uvs.as_ref().map(|us| us[i0]).unwrap_or(Vec2::ZERO);
            let uv1 = uvs.as_ref().map(|us| us[i1]).unwrap_or(Vec2::ZERO);
            let uv2 = uvs.as_ref().map(|us| us[i2]).unwrap_or(Vec2::ZERO);

            let mut aabb = Aabb::EMPTY;
            aabb.grow_point(v0);
            aabb.grow_point(v1);
            aabb.grow_point(v2);
            // Tiny padding guarantees zero-thickness axis-aligned triangles never fail slab tests
            let pad = Vec3::splat((aabb.max - aabb.min).max_element().max(1.0) * 1e-4);
            aabb.min -= pad;
            aabb.max += pad;

            build_tris.push(BuildTri {
                gpu: GpuBvhTriangle {
                    v0_u0: Vec4::new(v0.x, v0.y, v0.z, uv0.x),
                    e1_v0: Vec4::new(e1.x, e1.y, e1.z, uv0.y),
                    e2_u1: Vec4::new(e2.x, e2.y, e2.z, uv1.x),
                    n0_v1: Vec4::new(n0.x, n0.y, n0.z, uv1.y),
                    n1_u2: Vec4::new(n1.x, n1.y, n1.z, uv2.x),
                    n2_v2: Vec4::new(n2.x, n2.y, n2.z, uv2.y),
                },
                aabb,
                centroid: (v0 + v1 + v2) * (1.0 / 3.0),
            });
        }

        if build_tris.is_empty() {
            return None;
        }

        Some(Self::build_from_tris(build_tris, max_r_sq.sqrt()))
    }

    fn build_from_tris(mut tris: Vec<BuildTri>, bounding_radius_m: f64) -> Self {
        let count = tris.len();
        let mut nodes = Vec::with_capacity(count * 2);
        // Root node sits at index 0
        nodes.push(GpuBvhNode {
            aabb_min: Vec3::ZERO,
            left_first: 0,
            aabb_max: Vec3::ZERO,
            tri_count: count as u32,
        });

        let mut max_depth = 1usize;
        Self::subdivide(&mut nodes, &mut tris, 0, 0, count, 1, &mut max_depth);

        let gpu_tris = tris.into_iter().map(|t| t.gpu).collect();
        Self {
            nodes,
            tris: gpu_tris,
            bounding_radius_m,
            max_depth,
        }
    }

    fn update_bounds(tris: &[BuildTri], start: usize, count: usize) -> (Aabb, Aabb) {
        let mut bounds = Aabb::EMPTY;
        let mut centroid_bounds = Aabb::EMPTY;
        for t in &tris[start..start + count] {
            bounds.grow_aabb(t.aabb);
            centroid_bounds.grow_point(t.centroid);
        }
        (bounds, centroid_bounds)
    }

    fn subdivide(
        nodes: &mut Vec<GpuBvhNode>,
        tris: &mut [BuildTri],
        node_idx: usize,
        start: usize,
        count: usize,
        depth: usize,
        max_depth: &mut usize,
    ) {
        if depth > *max_depth {
            *max_depth = depth;
        }
        let (bounds, centroid_bounds) = Self::update_bounds(tris, start, count);
        nodes[node_idx].aabb_min = bounds.min;
        nodes[node_idx].aabb_max = bounds.max;
        nodes[node_idx].left_first = start as u32;
        nodes[node_idx].tri_count = count as u32;

        // Cap tree depth at 28 so a 32-entry WGSL traversal stack can NEVER overflow
        if count <= MAX_LEAF_TRIS || depth >= 28 {
            return;
        }

        // Evaluate 8-bin Surface Area Heuristic (SAH) across all 3 axes
        let parent_area = bounds.half_area().max(1e-6);
        let leaf_cost = count as f32;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0_f32;

        for axis in 0..3 {
            let c_min = centroid_bounds.min[axis];
            let c_max = centroid_bounds.max[axis];
            let span = c_max - c_min;
            if span <= 1e-6 {
                continue;
            }

            let mut bin_bounds = [Aabb::EMPTY; SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            let scale = (SAH_BINS as f32) / span;

            for t in &tris[start..start + count] {
                let b = (((t.centroid[axis] - c_min) * scale) as usize).min(SAH_BINS - 1);
                bin_counts[b] += 1;
                bin_bounds[b].grow_aabb(t.aabb);
            }

            let mut left_areas = [0.0_f32; SAH_BINS - 1];
            let mut left_counts = [0usize; SAH_BINS - 1];
            let mut acc_box = Aabb::EMPTY;
            let mut acc_count = 0usize;
            for i in 0..(SAH_BINS - 1) {
                acc_count += bin_counts[i];
                acc_box.grow_aabb(bin_bounds[i]);
                left_counts[i] = acc_count;
                left_areas[i] = acc_box.half_area();
            }

            acc_box = Aabb::EMPTY;
            acc_count = 0;
            for i in (1..SAH_BINS).rev() {
                acc_count += bin_counts[i];
                acc_box.grow_aabb(bin_bounds[i]);
                let split_idx = i - 1;
                let lc = left_counts[split_idx];
                let rc = acc_count;
                if lc == 0 || rc == 0 {
                    continue;
                }
                let cost = 1.0
                    + (lc as f32 * left_areas[split_idx] + rc as f32 * acc_box.half_area())
                        / parent_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = c_min + (i as f32) * (span / SAH_BINS as f32);
                }
            }
        }

        // Partition triangles in-place around best SAH split (or median fallback when cost is tied)
        let mut mid = start;
        if best_cost < leaf_cost {
            let mut i = start;
            let mut j = start + count;
            while i < j {
                if tris[i].centroid[best_axis] < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    tris.swap(i, j);
                }
            }
            mid = i;
        }

        // Fallback to exact median split along longest centroid axis if SAH partition was empty
        if mid == start || mid == start + count {
            let ext = centroid_bounds.max - centroid_bounds.min;
            let axis = if ext.y > ext.x && ext.y >= ext.z {
                1
            } else if ext.z > ext.x && ext.z > ext.y {
                2
            } else {
                0
            };
            let slice = &mut tris[start..start + count];
            let half = count / 2;
            slice.select_nth_unstable_by(half, |a, b| {
                a.centroid[axis].total_cmp(&b.centroid[axis])
            });
            mid = start + half;
        }

        let left_count = mid - start;
        let right_count = count - left_count;
        if left_count == 0 || right_count == 0 {
            return;
        }

        // Allocate sibling pair consecutively: left = left_idx, right = left_idx + 1
        let left_idx = nodes.len();
        nodes.push(GpuBvhNode::default());
        nodes.push(GpuBvhNode::default());

        nodes[node_idx].left_first = left_idx as u32;
        nodes[node_idx].tri_count = 0;

        Self::subdivide(nodes, tris, left_idx, start, left_count, depth + 1, max_depth);
        Self::subdivide(
            nodes,
            tris,
            left_idx + 1,
            mid,
            right_count,
            depth + 1,
            max_depth,
        );
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn intersect_aabb(ro: Vec3, inv_rd: Vec3, aabb_min: Vec3, aabb_max: Vec3, t_max: f32) -> f32 {
        let t0 = (aabb_min - ro) * inv_rd;
        let t1 = (aabb_max - ro) * inv_rd;
        let tmin = t0.min(t1).max_element().max(0.0);
        let tmax = t0.max(t1).min_element().min(t_max);
        if tmax >= tmin {
            tmin
        } else {
            f32::INFINITY
        }
    }

    /// CPU reference BVH2 closest-hit ray tracer (exact match to `bvh_mesh_raytrace.wgsl`)
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn trace_ray(&self, ro: Vec3, rd: Vec3) -> Option<BvhRayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_rd = Vec3::new(
            if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e8_f32.copysign(rd.x) },
            if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e8_f32.copysign(rd.y) },
            if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e8_f32.copysign(rd.z) },
        );

        let mut best_t = f32::INFINITY;
        let mut best_u = 0.0_f32;
        let mut best_v = 0.0_f32;
        let mut best_tri = usize::MAX;

        if Self::intersect_aabb(ro, inv_rd, self.nodes[0].aabb_min, self.nodes[0].aabb_max, best_t)
            == f32::INFINITY
        {
            return None;
        }

        let mut stack = [0u32; 32];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node.tri_count > 0 {
                let first = node.left_first as usize;
                let end = first + node.tri_count as usize;
                for ti in first..end {
                    let tri = self.tris[ti];
                    let v0 = tri.v0_u0.truncate();
                    let e1 = tri.e1_v0.truncate();
                    let e2 = tri.e2_u1.truncate();
                    let pvec = rd.cross(e2);
                    let det = e1.dot(pvec);
                    if det.abs() <= 1e-8 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let tvec = ro - v0;
                    let u = tvec.dot(pvec) * inv_det;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let qvec = tvec.cross(e1);
                    let v = rd.dot(qvec) * inv_det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = e2.dot(qvec) * inv_det;
                    if t > 1e-4 && t < best_t {
                        best_t = t;
                        best_u = u;
                        best_v = v;
                        best_tri = ti;
                    }
                }
            } else {
                let left = node.left_first as usize;
                let right = left + 1;
                let d_l = Self::intersect_aabb(
                    ro,
                    inv_rd,
                    self.nodes[left].aabb_min,
                    self.nodes[left].aabb_max,
                    best_t,
                );
                let d_r = Self::intersect_aabb(
                    ro,
                    inv_rd,
                    self.nodes[right].aabb_min,
                    self.nodes[right].aabb_max,
                    best_t,
                );
                // Ordered near-child-first push (far child pushed first so near child pops first)
                if d_l < d_r {
                    if d_r < best_t && sp < 32 {
                        stack[sp] = right as u32;
                        sp += 1;
                    }
                    if d_l < best_t && sp < 32 {
                        stack[sp] = left as u32;
                        sp += 1;
                    }
                } else {
                    if d_l < best_t && sp < 32 {
                        stack[sp] = left as u32;
                        sp += 1;
                    }
                    if d_r < best_t && sp < 32 {
                        stack[sp] = right as u32;
                        sp += 1;
                    }
                }
            }
        }

        if best_tri == usize::MAX {
            return None;
        }
        let tri = self.tris[best_tri];
        let w = 1.0 - best_u - best_v;
        let normal = (tri.n0_v1.truncate() * w
            + tri.n1_u2.truncate() * best_u
            + tri.n2_v2.truncate() * best_v)
            .normalize_or_zero();
        let uv = Vec2::new(
            tri.v0_u0.w * w + tri.e2_u1.w * best_u + tri.n1_u2.w * best_v,
            tri.e1_v0.w * w + tri.n0_v1.w * best_u + tri.n2_v2.w * best_v,
        );
        Some(BvhRayHit {
            t: best_t,
            normal,
            uv,
            tri_index: best_tri,
        })
    }

    /// Fast early-out shadow/occlusion ray query against the exact 32k-triangle BVH2
    /// (`true` as soon as ANY triangle is hit within `(1e-4, max_t)`).
    pub fn trace_any_hit(&self, ro: Vec3, rd: Vec3, max_t: f32) -> bool {
        if self.nodes.is_empty() || max_t <= 1e-4 {
            return false;
        }
        let inv_rd = Vec3::new(
            if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e8_f32.copysign(rd.x) },
            if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e8_f32.copysign(rd.y) },
            if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e8_f32.copysign(rd.z) },
        );

        if Self::intersect_aabb(ro, inv_rd, self.nodes[0].aabb_min, self.nodes[0].aabb_max, max_t)
            == f32::INFINITY
        {
            return false;
        }

        let mut stack = [0u32; 32];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node.tri_count > 0 {
                let first = node.left_first as usize;
                let end = first + node.tri_count as usize;
                for ti in first..end {
                    let tri = self.tris[ti];
                    let v0 = tri.v0_u0.truncate();
                    let e1 = tri.e1_v0.truncate();
                    let e2 = tri.e2_u1.truncate();
                    let pvec = rd.cross(e2);
                    let det = e1.dot(pvec);
                    if det.abs() <= 1e-8 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let tvec = ro - v0;
                    let u = tvec.dot(pvec) * inv_det;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let qvec = tvec.cross(e1);
                    let v = rd.dot(qvec) * inv_det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = e2.dot(qvec) * inv_det;
                    if t > 1e-4 && t < max_t {
                        return true;
                    }
                }
            } else {
                let left = node.left_first as usize;
                let right = left + 1;
                let d_l = Self::intersect_aabb(
                    ro,
                    inv_rd,
                    self.nodes[left].aabb_min,
                    self.nodes[left].aabb_max,
                    max_t,
                );
                let d_r = Self::intersect_aabb(
                    ro,
                    inv_rd,
                    self.nodes[right].aabb_min,
                    self.nodes[right].aabb_max,
                    max_t,
                );
                if d_l < d_r {
                    if d_r < max_t && sp < 32 {
                        stack[sp] = right as u32;
                        sp += 1;
                    }
                    if d_l < max_t && sp < 32 {
                        stack[sp] = left as u32;
                        sp += 1;
                    }
                } else {
                    if d_l < max_t && sp < 32 {
                        stack[sp] = left as u32;
                        sp += 1;
                    }
                    if d_r < max_t && sp < 32 {
                        stack[sp] = right as u32;
                        sp += 1;
                    }
                }
            }
        }
        false
    }
}

/// Compact shadow-only flat SAH BVH2 built once in ship-local meters for per-pixel ray-traced
/// self-shadows on the 200k-triangle Federal Corvette (`~13.7 MB` VRAM total).
#[derive(Clone, Debug)]
pub struct ShadowBvh {
    pub nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuShadowTriangle>,
    pub max_depth: usize,
}

impl ShadowBvh {
    /// Extracts transformed world/ship-local triangle triplets `[v0, v1, v2]` from a Bevy `Mesh`
    /// so the SAH BVH2 builder can execute asynchronously on a background worker thread.
    pub fn extract_transformed_triangles(mesh: &Mesh, xform: Mat4, out: &mut Vec<[Vec3; 3]>) {
        let Some(VertexAttributeValues::Float32x3(pos_raw)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return;
        };
        if pos_raw.len() < 3 {
            return;
        }
        let positions: Vec<Vec3> = pos_raw
            .iter()
            .map(|p| xform.transform_point3(Vec3::from_array(*p)))
            .collect();
        let raw_indices: Vec<usize> = match mesh.indices() {
            Some(Indices::U32(idx)) => idx.iter().map(|&i| i as usize).collect(),
            Some(Indices::U16(idx)) => idx.iter().map(|&i| i as usize).collect(),
            None => (0..positions.len()).collect(),
        };
        out.reserve(raw_indices.len() / 3);
        for chunk in raw_indices.chunks_exact(3) {
            let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
            if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                continue;
            }
            let v0 = positions[i0];
            let v1 = positions[i1];
            let v2 = positions[i2];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            if e1.cross(e2).length_squared() > 1e-12 {
                out.push([v0, v1, v2]);
            }
        }
    }

    /// Builds a cache-friendly flat SAH BVH2 directly from raw `[v0, v1, v2]` triangles.
    pub fn from_triangles(raw_tris: &[[Vec3; 3]]) -> Option<Self> {
        if raw_tris.is_empty() {
            return None;
        }
        struct ShadowBuildTri {
            gpu: GpuShadowTriangle,
            bounds: Aabb,
            centroid: Vec3,
        }
        let mut build_tris: Vec<ShadowBuildTri> = Vec::with_capacity(raw_tris.len());
        for &[v0, v1, v2] in raw_tris {
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let mut bounds = Aabb::EMPTY;
            bounds.grow_point(v0);
            bounds.grow_point(v1);
            bounds.grow_point(v2);
            build_tris.push(ShadowBuildTri {
                gpu: GpuShadowTriangle {
                    v0: v0.extend(0.0),
                    e1: e1.extend(0.0),
                    e2: e2.extend(0.0),
                },
                bounds,
                centroid: (v0 + v1 + v2) * (1.0 / 3.0),
            });
        }

        let tri_count = build_tris.len();
        let mut tri_indices: Vec<usize> = (0..tri_count).collect();
        let mut nodes: Vec<GpuBvhNode> = Vec::with_capacity(tri_count * 2);

        const SHADOW_MAX_LEAF_TRIS: usize = 6;

        fn compute_bounds(tris: &[ShadowBuildTri], indices: &[usize]) -> Aabb {
            let mut b = Aabb::EMPTY;
            for &idx in indices {
                b.grow_aabb(tris[idx].bounds);
            }
            b
        }

        // Builds a stackless DFS-preorder threaded BVH2:
        // - Internal node (`tri_count == 0`): left child is always `my_idx + 1`; `left_first` stores
        //   `miss_idx` (the node index immediately after this entire subtree).
        // - Leaf node (`tri_count > 0`): `left_first` stores `first_tri`, and after testing triangles
        //   traversal simply advances to `my_idx + 1`.
        // This eliminates runtime traversal stacks (`var stack: array<u32, 32>`) in WGSL so GPU
        // shaders avoid local-memory spilling while keeping exact triangle intersections.
        fn build_dfs(
            first: usize,
            count: usize,
            depth: usize,
            tris: &[ShadowBuildTri],
            indices: &mut [usize],
            nodes: &mut Vec<GpuBvhNode>,
            max_depth: &mut usize,
        ) {
            if depth > *max_depth {
                *max_depth = depth;
            }
            let my_idx = nodes.len();
            nodes.push(GpuBvhNode::default());

            let node_aabb = compute_bounds(tris, &indices[first..first + count]);
            nodes[my_idx].aabb_min = node_aabb.min;
            nodes[my_idx].aabb_max = node_aabb.max;

            if count <= SHADOW_MAX_LEAF_TRIS || depth >= 28 {
                nodes[my_idx].left_first = first as u32;
                nodes[my_idx].tri_count = count as u32;
                return;
            }

            let mut centroid_aabb = Aabb::EMPTY;
            for &idx in &indices[first..first + count] {
                centroid_aabb.grow_point(tris[idx].centroid);
            }
            let c_ext = centroid_aabb.max - centroid_aabb.min;

            let parent_cost = (count as f32) * node_aabb.half_area();
            let mut best_axis = 0usize;
            let mut best_split = 0.0_f32;
            let mut best_cost = parent_cost;
            let mut found_split = false;

            for axis in 0..3 {
                let axis_len = c_ext[axis];
                if axis_len <= 1e-6 {
                    continue;
                }
                let mut bin_bounds = [Aabb::EMPTY; SAH_BINS];
                let mut bin_counts = [0usize; SAH_BINS];
                let scale = (SAH_BINS as f32) / axis_len;
                let c_min = centroid_aabb.min[axis];

                for &idx in &indices[first..first + count] {
                    let b = (((tris[idx].centroid[axis] - c_min) * scale) as usize)
                        .min(SAH_BINS - 1);
                    bin_counts[b] += 1;
                    bin_bounds[b].grow_aabb(tris[idx].bounds);
                }

                let mut left_area = [0.0_f32; SAH_BINS - 1];
                let mut left_count = [0usize; SAH_BINS - 1];
                let mut run_box = Aabb::EMPTY;
                let mut run_cnt = 0usize;
                for i in 0..(SAH_BINS - 1) {
                    run_cnt += bin_counts[i];
                    run_box.grow_aabb(bin_bounds[i]);
                    left_count[i] = run_cnt;
                    left_area[i] = run_box.half_area();
                }

                let mut right_box = Aabb::EMPTY;
                let mut right_cnt = 0usize;
                for i in (0..(SAH_BINS - 1)).rev() {
                    right_cnt += bin_counts[i + 1];
                    right_box.grow_aabb(bin_bounds[i + 1]);
                    let l_cnt = left_count[i];
                    if l_cnt == 0 || right_cnt == 0 {
                        continue;
                    }
                    let cost =
                        (l_cnt as f32) * left_area[i] + (right_cnt as f32) * right_box.half_area();
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split = c_min + ((i + 1) as f32) * (axis_len / (SAH_BINS as f32));
                        found_split = true;
                    }
                }
            }

            let mid_local = if found_split {
                let mut i = first;
                let mut j = first + count;
                while i < j {
                    if tris[indices[i]].centroid[best_axis] < best_split {
                        i += 1;
                    } else {
                        j -= 1;
                        indices.swap(i, j);
                    }
                }
                i - first
            } else {
                0
            };

            let left_count = if mid_local == 0 || mid_local == count {
                let axis = if c_ext.x >= c_ext.y && c_ext.x >= c_ext.z {
                    0
                } else if c_ext.y >= c_ext.z {
                    1
                } else {
                    2
                };
                if c_ext[axis] <= 1e-6 {
                    nodes[my_idx].left_first = first as u32;
                    nodes[my_idx].tri_count = count as u32;
                    return;
                }
                let mid = count / 2;
                indices[first..first + count].select_nth_unstable_by(mid, |&a, &b| {
                    tris[a].centroid[axis].total_cmp(&tris[b].centroid[axis])
                });
                mid
            } else {
                mid_local
            };

            build_dfs(first, left_count, depth + 1, tris, indices, nodes, max_depth);
            build_dfs(
                first + left_count,
                count - left_count,
                depth + 1,
                tris,
                indices,
                nodes,
                max_depth,
            );

            // Store subtree exit index as `miss_idx` for stackless O(1) subtree skip
            nodes[my_idx].left_first = nodes.len() as u32;
            nodes[my_idx].tri_count = 0;
        }

        let mut max_depth = 0usize;
        build_dfs(0, tri_count, 0, &build_tris, &mut tri_indices, &mut nodes, &mut max_depth);

        let tris: Vec<GpuShadowTriangle> =
            tri_indices.iter().map(|&idx| build_tris[idx].gpu).collect();
        Some(Self {
            nodes,
            tris,
            max_depth,
        })
    }

    /// CPU reference stackless early-out shadow ray test (exact match to `ship_sky_ibl.wgsl`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn trace_any_hit(&self, ro: Vec3, rd: Vec3) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_rd = Vec3::new(
            if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e8_f32.copysign(rd.x) },
            if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e8_f32.copysign(rd.y) },
            if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e8_f32.copysign(rd.z) },
        );
        let node_count = self.nodes.len();
        let mut idx = 0usize;
        while idx < node_count {
            let node = self.nodes[idx];
            let hit_box = MeshBvh::intersect_aabb(
                ro,
                inv_rd,
                node.aabb_min,
                node.aabb_max,
                f32::INFINITY,
            ) < f32::INFINITY;
            if node.tri_count == 0 {
                idx = if hit_box { idx + 1 } else { node.left_first as usize };
            } else {
                if hit_box {
                    let first = node.left_first as usize;
                    let end = first + node.tri_count as usize;
                    for ti in first..end {
                        let tri = self.tris[ti];
                        let v0 = tri.v0.truncate();
                        let e1 = tri.e1.truncate();
                        let e2 = tri.e2.truncate();
                        let pvec = rd.cross(e2);
                        let det = e1.dot(pvec);
                        if det.abs() <= 1e-8 {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let tvec = ro - v0;
                        let u = tvec.dot(pvec) * inv_det;
                        if !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let qvec = tvec.cross(e1);
                        let v = rd.dot(qvec) * inv_det;
                        if v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        let t = e2.dot(qvec) * inv_det;
                        if t > 0.005 {
                            return true;
                        }
                    }
                }
                idx += 1;
            }
        }
        false
    }
}

/// Custom Bevy Material for per-pixel software-BVH relativistic ray-tracing of irregular 3D meshes
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct BvhMeshRaytraceMaterial {
    #[uniform(0)]
    pub uniform_data: BvhRaytraceUniformData,
    #[storage(1, read_only)]
    pub bvh_nodes: Handle<ShaderStorageBuffer>,
    #[storage(2, read_only)]
    pub bvh_tris: Handle<ShaderStorageBuffer>,
    #[texture(3)]
    #[sampler(4)]
    pub albedo_texture: Handle<Image>,
}

impl Material for BvhMeshRaytraceMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/bvh_mesh_raytrace.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
        Ok(())
    }
}

/// Component attached to entities rendered via `BvhMeshRaytraceMaterial`
#[derive(Component, Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct RayTracedBvhBody {
    pub bounding_radius_m: f64,
    pub tri_count: usize,
    pub node_count: usize,
    pub has_texture: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bvh_builder_exact_ray_hits_on_icosphere_and_cuboid() {
        // 1. Build a software BVH2 for a 10 km-scale Cuboid (12 triangles)
        let cube = Mesh::from(Cuboid::new(2.0, 4.0, 6.0));
        let bvh = MeshBvh::from_bevy_mesh(&cube, 1_000.0).expect("Cuboid BVH must build");
        assert_eq!(bvh.tris.len(), 12);
        assert!(bvh.max_depth <= 28);
        assert!((bvh.bounding_radius_m - (1.0_f64 + 4.0 + 9.0).sqrt() * 1_000.0).abs() < 1.0);

        // Ray straight along -Z from z = +10,000 m must hit the +Z face at z = +3,000 m (t = 7,000 m)
        let hit = bvh
            .trace_ray(Vec3::new(0.0, 0.0, 10_000.0), Vec3::NEG_Z)
            .expect("Center ray must hit cuboid");
        assert!((hit.t - 7_000.0).abs() < 1e-2, "Expected t=7000 m, got {}", hit.t);
        assert!((hit.normal - Vec3::Z).length() < 1e-3);

        // Off-axis miss ray must return None
        assert!(bvh.trace_ray(Vec3::new(5_000.0, 0.0, 10_000.0), Vec3::NEG_Z).is_none());

        // 2. Build a software BVH2 for a 320-triangle Icosphere (`ico(3)` = 20 * 4^2 = 320 tris, radius 10 km)
        //    and verify BVH ray-hits agree with analytical sphere hits across 64 directions.
        let ico = Sphere::new(10.0).mesh().ico(3).expect("ico3");
        let ico_bvh = MeshBvh::from_bevy_mesh(&ico, 1_000.0).expect("Icosphere BVH must build");
        assert_eq!(ico_bvh.tris.len(), 320);
        assert!(ico_bvh.max_depth <= 24, "SAH BVH depth must stay shallow, got {}", ico_bvh.max_depth);

        for i in 0..64 {
            let phi = (i as f32) * 0.37;
            let cos_t = -0.9 + 1.8 * (i as f32 / 63.0);
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize();
            let ro = -dir * 50_000.0;
            let hit = ico_bvh.trace_ray(ro, dir).expect("Ray aimed at center must hit icosphere");
            // Inscribed radius of level-3 icosphere (radius 10,000 m) is ~9,860 m -> t in [40,000..40,200]
            assert!(
                hit.t >= 39_999.0 && hit.t <= 40_200.0,
                "Expected t ~40,000 m, got {}",
                hit.t
            );
            assert!(hit.normal.dot(-dir) > 0.99, "Outward normal must face incoming ray");
        }
    }

    #[test]
    fn test_shadow_bvh_extract_and_any_hit() {
        let cube = Mesh::from(Cuboid::new(2.0, 2.0, 2.0));
        let mut tris = Vec::new();
        ShadowBvh::extract_transformed_triangles(
            &cube,
            Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)),
            &mut tris,
        );
        assert_eq!(tris.len(), 12);

        let bvh = ShadowBvh::from_triangles(&tris).expect("ShadowBvh must build");
        assert_eq!(bvh.tris.len(), 12);
        assert!(bvh.max_depth <= 28);

        // Ray straight up from origin hits the cube centered at Y = +5 m
        assert!(bvh.trace_any_hit(Vec3::ZERO, Vec3::Y));
        // Ray straight down misses
        assert!(!bvh.trace_any_hit(Vec3::ZERO, Vec3::NEG_Y));
        // Ray past the side misses
        assert!(!bvh.trace_any_hit(Vec3::new(3.0, 0.0, 0.0), Vec3::Y));

        // Guard WGSL BVH/AABB shaders against `sign(rd.x) * 1e8` (where WGSL `sign(0.0) == 0.0`
        // zeroes `inv_rd` and drops 100% of self-shadows whenever a light aligns with a ship axis)
        for shader_src in [
            include_str!("../assets/shaders/ship_sky_ibl.wgsl"),
            include_str!("../assets/shaders/main_engine_plume.wgsl"),
            include_str!("../assets/shaders/bvh_mesh_raytrace.wgsl"),
        ] {
            assert!(
                !shader_src.contains("sign(rd") && !shader_src.contains("sign(rd_s"),
                "BVH/AABB shader must use `safe_inv_dir` (never `sign(rd) * 1e8`, which breaks on 0.0)"
            );
            assert!(
                shader_src.contains("fn safe_inv_dir("),
                "BVH/AABB shader must define `safe_inv_dir`"
            );
        }
    }
}
