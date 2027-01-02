use physalis_math::{
    Aabb, DVec3, Normal3, Point3, Ray, RaySlabs, Transform, Vec2, Vec3, next_down,
};

use crate::{MeshError, TriangleMesh};

const BINS: usize = 16;
const MAX_DEPTH: usize = 48;
const SMALL_LEAF: usize = 4;

/// A world-space ray-triangle intersection.
///
/// [Bvh::closest_hit_with_tangent] can also supply a tangent direction.
/// Project it into the shading normal plane and normalize it before
/// reconstructing the right-handed bitangent as normal crossed with tangent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Parameter along the input ray, rounded to single precision.
    pub t: f32,
    /// Double-precision ray parameter for ordering hits across hierarchies.
    pub t_exact: f64,
    /// World-space position.
    pub position: Point3,
    /// Componentwise world-space error bound for the reconstructed position.
    pub position_error: DVec3,
    /// Unit winding normal, oriented against the incident ray.
    pub geometric_normal: Normal3,
    /// Unit interpolated normal in the geometric normal's hemisphere.
    pub shading_normal: Normal3,
    /// Interpolated texture coordinate, or zero if the mesh has no UVs.
    pub uv: Vec2,
    /// Index of the source mesh.
    pub mesh_index: usize,
    /// Index of the triangle in its source mesh.
    pub primitive_index: usize,
    /// Index of the assigned material.
    pub material_index: usize,
    /// Index in the scene's instance list, if the mesh was explicitly instanced.
    pub instance_index: Option<usize>,
    /// Whether the winding normal faces the ray.
    pub front_face: bool,
    triangle_positions: [Point3; 3],
}

impl Hit {
    /// Returns whether this hit sorts before another hit from the same hierarchy and ray.
    #[must_use]
    pub fn precedes(self, other: Self) -> bool {
        self.order_key() < other.order_key()
    }

    fn order_key(self) -> (f64, TriangleKey) {
        (
            self.t_exact,
            (self.instance_index, self.mesh_index, self.primitive_index),
        )
    }

    /// Tests whether the hit triangles lie in the same plane.
    ///
    /// The tolerance bounds arithmetic error in the scalar triple product
    /// using the input vertices. It does not use ray distance or a world-space epsilon.
    #[must_use]
    pub fn is_coplanar_with(self, other: Self) -> bool {
        fn contains(plane: [Point3; 3], points: [Point3; 3]) -> bool {
            let [a, b, c] = plane.map(|p| p.as_dvec3());
            let u = b - a;
            let v = c - a;
            let normal = u.cross(v);
            let u = u.abs();
            let v = v.abs();
            let magnitude = DVec3::new(
                u.y * v.z + u.z * v.y,
                u.z * v.x + u.x * v.z,
                u.x * v.y + u.y * v.x,
            );
            points.into_iter().all(|p| {
                let offset = p.as_dvec3() - a;
                normal.dot(offset).abs() <= (16.0 * f64::EPSILON) * magnitude.dot(offset.abs())
            })
        }

        contains(self.triangle_positions, other.triangle_positions)
            && contains(other.triangle_positions, self.triangle_positions)
    }
}

type TriangleKey = (Option<usize>, usize, usize);

/// A flat, binned surface area heuristic hierarchy over triangles.
#[derive(Debug, Default)]
pub struct Bvh {
    nodes: Vec<Node>,
    triangles: Vec<Triangle>,
    tangents: Vec<[DVec3; 3]>,
}

/// World-space geometry and source indices of one nondegenerate BVH triangle.
#[derive(Debug, Clone, Copy)]
pub struct BvhTriangle {
    /// World-space positions in winding order.
    pub positions: [Point3; 3],
    /// Index of the assigned material.
    pub material_index: usize,
    /// Index of the source mesh.
    pub mesh_index: usize,
    /// Index of the triangle within the source mesh.
    pub primitive_index: usize,
    /// Index of the instance, if explicitly placed.
    pub instance_index: Option<usize>,
}

#[derive(Debug)]
struct Node {
    bounds: Aabb,
    kind: NodeKind,
}

#[derive(Debug)]
enum NodeKind {
    Leaf { start: usize, end: usize },
    Branch { right: usize },
}

#[derive(Debug)]
struct Triangle {
    positions: [Point3; 3],
    normals: Option<[DVec3; 3]>,
    uvs: Option<[Vec2; 3]>,
    winding_normal: Normal3,
    mesh_index: usize,
    primitive_index: usize,
    material_index: usize,
    instance_index: Option<usize>,
}

struct BuildPrimitive {
    bounds: Aabb,
    center: Point3,
    triangle: Triangle,
    tangents: [DVec3; 3],
}

impl Bvh {
    /// Iterates over triangles in the hierarchy's internal order.
    pub fn triangles(&self) -> impl ExactSizeIterator<Item = BvhTriangle> + '_ {
        self.triangles.iter().map(|triangle| BvhTriangle {
            positions: triangle.positions,
            material_index: triangle.material_index,
            mesh_index: triangle.mesh_index,
            primitive_index: triangle.primitive_index,
            instance_index: triangle.instance_index,
        })
    }

    /// Resolves a ray on the triangle at the given index in [Self::triangles].
    /// This ignores other triangles and can resolve the tangent for shading a sampled emitter.
    #[must_use]
    pub fn hit_triangle(
        &self,
        index: usize,
        ray: &Ray,
        tangent: bool,
    ) -> Option<(Hit, Option<Vec3>)> {
        let triangle = self.triangles.get(index)?;
        if !ray.is_valid() {
            return None;
        }
        let intersection =
            TriangleRay::new(ray).intersect(triangle.positions, f64::from(ray.tmax))?;
        let tangent = tangent.then(|| self.tangent(index, intersection));
        Some((triangle.hit(ray, intersection), tangent))
    }

    /// Builds the hierarchy from meshes already positioned in world space.
    ///
    /// # Errors
    ///
    /// Returns a mesh error if the vertices, attributes, or indices are invalid.
    pub fn build(meshes: &[TriangleMesh]) -> Result<Self, MeshError> {
        Self::build_placed(
            meshes
                .iter()
                .enumerate()
                .map(|(index, mesh)| (index, mesh, None, Transform::IDENTITY)),
        )
    }

    pub(crate) fn build_placed<'a>(
        meshes: impl IntoIterator<Item = (usize, &'a TriangleMesh, Option<usize>, Transform)>,
    ) -> Result<Self, MeshError> {
        let mut primitives = Vec::new();
        for (mesh_index, mesh, instance_index, transform) in meshes {
            mesh.validate()?;
            let generated;
            let tangents = if let Some(tangents) = &mesh.tangents {
                tangents
            } else {
                generated = mesh.compute_tangents();
                &generated
            };
            let vector_matrix = transform.matrix().as_dmat4();
            let normal_matrix = transform.inverse().matrix().as_dmat4().transpose();
            for (primitive_index, vertex_indices) in mesh.indices.iter().enumerate() {
                let indices = vertex_indices.map(|i| i as usize);
                let positions = indices.map(|i| transform.transform_point(mesh.positions[i]));
                if !positions.iter().all(|point| point.is_finite()) {
                    return Err(MeshError::Invalid(
                        "transformed positions must contain only finite floats",
                    ));
                }
                let [a, b, c] = positions.map(|v| v.as_dvec3());
                let Some(winding_normal) = (b - a).cross(c - a).try_normalize() else {
                    continue;
                };
                let normals = mesh.normals.as_ref().map(|normals| {
                    indices.map(|i| normal_matrix.transform_vector3(normals[i].as_dvec3()))
                });
                let uvs = mesh.uvs.as_ref().map(|uvs| indices.map(|i| uvs[i]));
                let bounds = positions
                    .into_iter()
                    .map(Aabb::from_point)
                    .fold(Aabb::EMPTY, Aabb::union);
                primitives.push(BuildPrimitive {
                    bounds,
                    center: bounds.centroid(),
                    tangents: indices
                        .map(|i| vector_matrix.transform_vector3(tangents[i].as_dvec3())),
                    triangle: Triangle {
                        positions,
                        normals,
                        uvs,
                        winding_normal: winding_normal.as_vec3(),
                        mesh_index,
                        primitive_index,
                        material_index: mesh.material_index,
                        instance_index,
                    },
                });
            }
        }
        let mut nodes = Vec::new();
        if !primitives.is_empty() {
            build_node(&mut primitives, &mut nodes, 0, 0);
        }
        let (triangles, tangents) = primitives
            .into_iter()
            .map(|primitive| (primitive.triangle, primitive.tangents))
            .unzip();
        Ok(Self {
            nodes,
            triangles,
            tangents,
        })
    }

    /// Returns the nearest hit on the ray's inclusive interval.
    #[must_use]
    pub fn closest_hit(&self, ray: &Ray) -> Option<Hit> {
        let (triangle, intersection) = self.trace::<false>(ray, ray.tmax, None)?;
        Some(triangle.hit(ray, intersection))
    }

    /// Returns the nearest hit and resolves its tangent only when requested for its material.
    ///
    /// The tangent preserves the interpolated direction, with its magnitude
    /// rescaled for single precision. Use it with
    /// [physalis_math::Onb::from_normal_and_tangent] to build a shading frame.
    #[must_use]
    pub fn closest_hit_with_tangent(
        &self,
        ray: &Ray,
        needs_tangent: impl FnOnce(usize) -> bool,
    ) -> Option<(Hit, Option<Vec3>)> {
        self.closest_hit_after(ray, None, needs_tangent)
    }

    /// Returns the first hit strictly after the cursor on the same ray.
    ///
    /// Use a hit from this hierarchy as the cursor. Full-precision ray parameters
    /// and source triangle indices order distinct and exactly coincident hits.
    #[must_use]
    pub fn closest_hit_after(
        &self,
        ray: &Ray,
        after: Option<Hit>,
        needs_tangent: impl FnOnce(usize) -> bool,
    ) -> Option<(Hit, Option<Vec3>)> {
        let (triangle, intersection) =
            self.trace::<false>(ray, ray.tmax, after.map(Hit::order_key))?;
        let tangent = needs_tangent(triangle.material_index).then(|| {
            // Trace borrows this triangle from the same array that indexes the
            // tangent buffer. Compute the index only when that buffer is needed.
            let index = (std::ptr::from_ref(triangle).addr() - self.triangles.as_ptr().addr())
                / size_of::<Triangle>();
            self.tangent(index, intersection)
        });
        Some((triangle.hit(ray, intersection), tangent))
    }

    #[inline]
    fn tangent(&self, index: usize, intersection: Intersection) -> Vec3 {
        let [a, b, c] = intersection.barycentric;
        let [p, q, r] = self.tangents[index];
        let tangent = a * p + b * q + c * r;
        let scale = tangent.abs().max_element();
        if scale > 0.0 {
            (tangent / scale).as_vec3()
        } else {
            Vec3::ZERO
        }
    }

    /// Checks visibility up to the smaller of `max_t` and the ray's upper bound.
    #[must_use]
    pub fn any_hit(&self, ray: &Ray, max_t: f32) -> bool {
        self.trace::<true>(ray, max_t, None).is_some()
    }

    fn trace<const ANY: bool>(
        &self,
        ray: &Ray,
        max_t: f32,
        after: Option<(f64, TriangleKey)>,
    ) -> Option<(&Triangle, Intersection)> {
        // Use a conservative bound for box pruning. Triangle ordering still
        // uses the original interval and the exclusive double-precision cursor.
        let slab_ray = Ray {
            tmin: after.map_or(ray.tmin, |(t, _)| ray.tmin.max(next_down(t as f32))),
            ..*ray
        };
        let slabs = RaySlabs::new(&slab_ray)?;
        let (enter, _) = slabs.intersect(self.nodes.first()?.bounds, max_t)?;
        let tmax = ray.tmax.min(max_t);
        let triangle_ray = TriangleRay::new(&Ray { tmax, ..*ray });
        let mut limit = f64::from(tmax);
        let mut best: Option<(&Triangle, Intersection)> = None;

        // At most one sibling per level is deferred. Construction bounds the depth.
        let mut stack = [(0, 0.0); MAX_DEPTH + 1];
        let mut count = 1;
        stack[0] = (0, enter);
        while count != 0 {
            count -= 1;
            let (index, enter) = stack[count];
            if enter > limit as f32 {
                continue;
            }
            match self.nodes[index].kind {
                NodeKind::Leaf { start, end } => {
                    for triangle in &self.triangles[start..end] {
                        let Some(hit) = triangle_ray.intersect(triangle.positions, limit) else {
                            continue;
                        };
                        if !(hit.t as f32).is_finite() {
                            continue;
                        }
                        if ANY {
                            return Some((triangle, hit));
                        }
                        let key = (hit.t_exact, triangle.key());
                        if after.is_some_and(|cursor| key <= cursor) {
                            continue;
                        }
                        if best.is_none_or(|(other, best)| key < (best.t_exact, other.key())) {
                            limit = hit.t;
                            best = Some((triangle, hit));
                        }
                    }
                }
                NodeKind::Branch { right } => {
                    let left = index + 1;
                    let left_hit = slabs.intersect(self.nodes[left].bounds, limit as f32);
                    let right_hit = slabs.intersect(self.nodes[right].bounds, limit as f32);
                    match (left_hit, right_hit) {
                        (Some((l, _)), Some((r, _))) => {
                            let (near, far) = if l <= r {
                                ((left, l), (right, r))
                            } else {
                                ((right, r), (left, l))
                            };
                            stack[count] = far;
                            stack[count + 1] = near;
                            count += 2;
                        }
                        (Some((l, _)), None) => {
                            stack[count] = (left, l);
                            count += 1;
                        }
                        (None, Some((r, _))) => {
                            stack[count] = (right, r);
                            count += 1;
                        }
                        (None, None) => {}
                    }
                }
            }
        }
        best
    }
}

fn build_node(
    primitives: &mut [BuildPrimitive],
    nodes: &mut Vec<Node>,
    start: usize,
    depth: usize,
) {
    let bounds = primitives
        .iter()
        .map(|p| p.bounds)
        .fold(Aabb::EMPTY, Aabb::union);
    let node_index = nodes.len();
    nodes.push(Node {
        bounds,
        kind: NodeKind::Leaf {
            start,
            end: start + primitives.len(),
        },
    });
    if depth == MAX_DEPTH || primitives.len() <= SMALL_LEAF {
        return;
    }
    let Some(split) = best_split(primitives, bounds) else {
        return;
    };
    let mut mid = 0;
    for i in 0..primitives.len() {
        if split.bin(primitives[i].center) <= split.last_left_bin {
            primitives.swap(mid, i);
            mid += 1;
        }
    }
    let (left, right) = primitives.split_at_mut(mid);
    build_node(left, nodes, start, depth + 1);
    let right_index = nodes.len();
    build_node(right, nodes, start + mid, depth + 1);
    nodes[node_index].kind = NodeKind::Branch { right: right_index };
}

#[derive(Clone, Copy)]
struct Bucket {
    count: usize,
    bounds: Aabb,
}

impl Bucket {
    const EMPTY: Self = Self {
        count: 0,
        bounds: Aabb::EMPTY,
    };

    fn union(self, other: Self) -> Self {
        Self {
            count: self.count + other.count,
            bounds: self.bounds.union(other.bounds),
        }
    }

    fn cost(self) -> f64 {
        self.count as f64 * self.bounds.surface_area_f64()
    }
}

#[derive(Clone, Copy)]
struct Split {
    axis: usize,
    min: f64,
    scale: f64,
    last_left_bin: usize,
}

impl Split {
    fn bin(self, center: Point3) -> usize {
        (((f64::from(center[self.axis]) - self.min) * self.scale) as usize).min(BINS - 1)
    }
}

fn best_split(primitives: &[BuildPrimitive], bounds: Aabb) -> Option<Split> {
    let centroid_bounds = primitives
        .iter()
        .map(|p| Aabb::from_point(p.center))
        .fold(Aabb::EMPTY, Aabb::union);
    let parent_area = bounds.surface_area_f64();
    let mut lowest_cost = primitives.len() as f64 * parent_area;
    let mut best = None;
    for axis in 0..3 {
        let min = f64::from(centroid_bounds.min[axis]);
        let extent = f64::from(centroid_bounds.max[axis]) - min;
        if extent == 0.0 {
            continue;
        }
        let split = Split {
            axis,
            min,
            scale: BINS as f64 / extent,
            last_left_bin: 0,
        };
        let mut bins = [Bucket::EMPTY; BINS];
        for primitive in primitives {
            let bucket = &mut bins[split.bin(primitive.center)];
            bucket.count += 1;
            bucket.bounds = bucket.bounds.union(primitive.bounds);
        }
        let mut suffix = [Bucket::EMPTY; BINS];
        suffix[BINS - 1] = bins[BINS - 1];
        for i in (0..BINS - 1).rev() {
            suffix[i] = bins[i].union(suffix[i + 1]);
        }
        let mut left = Bucket::EMPTY;
        for i in 0..BINS - 1 {
            left = left.union(bins[i]);
            let right = suffix[i + 1];
            if left.count == 0 || right.count == 0 {
                continue;
            }
            // Compare unnormalized costs with unit traversal and intersection costs.
            let cost = parent_area + left.cost() + right.cost();
            if cost < lowest_cost {
                lowest_cost = cost;
                best = Some(Split {
                    last_left_bin: i,
                    ..split
                });
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Intersection {
    t: f64,
    t_exact: f64,
    barycentric: [f64; 3],
}

struct TriangleRay {
    origin: [f64; 3],
    axes: [usize; 3],
    shear: [f64; 2],
    depth_direction: f64,
    tmin: f64,
    tmax: f64,
}

pub(crate) fn triangle_parameter(ray: &Ray, positions: [Point3; 3]) -> Option<f64> {
    if !ray.is_valid() {
        return None;
    }
    TriangleRay::new(ray)
        .intersect(positions, f64::from(ray.tmax))
        .map(|intersection| intersection.t)
}

impl TriangleRay {
    fn new(ray: &Ray) -> Self {
        let direction = ray.direction.to_array().map(f64::from);
        let absolute = ray.direction.abs();
        let kz = if absolute.x >= absolute.y && absolute.x >= absolute.z {
            0
        } else if absolute.y >= absolute.z {
            1
        } else {
            2
        };
        let mut kx = (kz + 1) % 3;
        let mut ky = (kx + 1) % 3;
        if direction[kz] < 0.0 {
            std::mem::swap(&mut kx, &mut ky);
        }
        Self {
            origin: ray.origin.to_array().map(f64::from),
            axes: [kx, ky, kz],
            shear: [
                -direction[kx] / direction[kz],
                -direction[ky] / direction[kz],
            ],
            depth_direction: direction[kz],
            tmin: f64::from(ray.tmin),
            tmax: f64::from(ray.tmax),
        }
    }

    // Watertight projection and edge functions after Woop, Benthin, and Wald.
    // Shared vertices are projected identically, including for unnormalized rays.
    fn intersect(&self, positions: [Point3; 3], limit: f64) -> Option<Intersection> {
        let [kx, ky, kz] = self.axes;
        let [sx, sy] = self.shear;
        let [a, b, c] = positions.map(|p| {
            let z = f64::from(p[kz]) - self.origin[kz];
            [
                (f64::from(p[kx]) - self.origin[kx]) + sx * z,
                (f64::from(p[ky]) - self.origin[ky]) + sy * z,
                z,
            ]
        });
        let edge = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
        let weights = [edge(b, c), edge(c, a), edge(a, b)];
        if weights.iter().any(|&e| e < 0.0) && weights.iter().any(|&e| e > 0.0) {
            return None;
        }
        // Sum coincident triangles in the same vertex order so cyclic
        // permutations produce identical hit distances. Keep each weight
        // associated with its original vertex and preserve winding.
        // Adding positive zero gives both signs of zero the same sort key.
        let keys = positions.map(|p| (p + Point3::ZERO).to_array());
        let mut order = [0, 1, 2];
        order.sort_unstable_by(|&i, &j| {
            let [ax, ay, az] = keys[i];
            let [bx, by, bz] = keys[j];
            ax.total_cmp(&bx)
                .then_with(|| ay.total_cmp(&by))
                .then_with(|| az.total_cmp(&bz))
        });
        let determinant = order.map(|i| weights[i]).iter().sum::<f64>();
        if determinant == 0.0 {
            return None;
        }
        // Divide once after interpolation so an exact endpoint is not displaced
        // by a rounded reciprocal of the dominant direction.
        let z = [a[2], b[2], c[2]];
        let depths = order.map(|i| weights[i] * z[i]);
        let denominator = determinant * self.depth_direction;
        let t = if a[2] == b[2] && a[2] == c[2] {
            // A constant-depth plane has the same parameter for every triangle on it.
            a[2] / self.depth_direction
        } else {
            depths.iter().sum::<f64>() / denominator
        };
        if !t.is_finite() {
            return None;
        }
        let clamped = t.clamp(self.tmin, self.tmax);
        if t != clamped {
            // Bound rounding of the weighted depth sum, denominator, and
            // division. Never accept a neighboring f32 parameter outside the
            // ray interval even if the bound grows under cancellation.
            let magnitude = depths.iter().map(|value| value.abs()).sum::<f64>();
            let tolerance = (8.0 * f64::EPSILON) * magnitude / denominator.abs();
            if t as f32 != clamped as f32 || (t - clamped).abs() > tolerance {
                return None;
            }
        }
        // Keep comparisons against an earlier triangle hit strict.
        if clamped > limit {
            return None;
        }
        Some(Intersection {
            t: clamped,
            t_exact: t,
            barycentric: weights.map(|weight| weight / determinant),
        })
    }
}

impl Triangle {
    fn key(&self) -> TriangleKey {
        (self.instance_index, self.mesh_index, self.primitive_index)
    }

    #[inline]
    fn hit(&self, ray: &Ray, intersection: Intersection) -> Hit {
        let [a, b, c] = intersection.barycentric;
        let [p, q, r] = self.positions.map(|v| v.as_dvec3());
        let [ap, bq, cr] = [a * p, b * q, c * r];
        let reconstructed = ap + bq + cr;
        let position = reconstructed.as_vec3();
        // Bound f64 barycentric reconstruction error before accounting for the
        // actual f32 conversion error. The magnitude sum retains cancellation
        // error from large vertices even when the reconstructed point is small.
        // Use its largest component to cover error in the ray projection across axes.
        let reconstruction_error =
            (16.0 * f64::EPSILON) * (ap.abs() + bq.abs() + cr.abs()).max_element();
        let position_error =
            DVec3::splat(reconstruction_error) + (reconstructed - position.as_dvec3()).abs();
        let front_face = ray.direction.as_dvec3().dot(self.winding_normal.as_dvec3()) < 0.0;
        let geometric_normal = if front_face {
            self.winding_normal
        } else {
            -self.winding_normal
        };
        let mut shading_normal = self
            .normals
            .and_then(|[p, q, r]| (a * p + b * q + c * r).try_normalize().map(|n| n.as_vec3()))
            .unwrap_or(geometric_normal);
        if shading_normal.dot(geometric_normal) < 0.0 {
            shading_normal = -shading_normal;
        }
        let uv = self.uvs.map_or(Vec2::ZERO, |vertices| {
            let [p, q, r] = vertices.map(|v| v.as_dvec2());
            (a * p + b * q + c * r).as_vec2()
        });
        Hit {
            t: intersection.t as f32,
            t_exact: intersection.t_exact,
            position,
            position_error,
            geometric_normal,
            shading_normal,
            uv,
            mesh_index: self.mesh_index,
            primitive_index: self.primitive_index,
            material_index: self.material_index,
            instance_index: self.instance_index,
            front_face,
            triangle_positions: self.positions,
        }
    }
}

#[cfg(test)]
mod tests {
    use physalis_math::{IndependentSampler, Sampler, Vec3};

    use super::*;

    fn hit_with_frame(bvh: &Bvh, ray: &Ray) -> (Hit, physalis_math::Onb) {
        let (hit, tangent) = bvh.closest_hit_with_tangent(ray, |_| true).unwrap();
        let frame =
            physalis_math::Onb::from_normal_and_tangent(hit.shading_normal, tangent.unwrap());
        (hit, frame)
    }

    #[test]
    fn sampled_triangle_hit_uses_the_same_shading_frame_and_instance_as_traversal() {
        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![[0, 1, 2]],
            normals: Some(vec![Vec3::Z, Vec3::new(0.25, 0.0, 1.0), Vec3::Z]),
            tangents: Some(vec![Vec3::X, Vec3::Y, Vec3::X]),
            ..TriangleMesh::default()
        };
        let transform = Transform::from_scale(Vec3::new(-2.0, 3.0, 1.0)).unwrap();
        let bvh = Bvh::build_placed([(4, &mesh, Some(7), transform)]).unwrap();
        let info = bvh.triangles().next().unwrap();
        assert_eq!(info.positions, [Vec3::ZERO, -2.0 * Vec3::X, 3.0 * Vec3::Y]);
        assert_eq!(info.mesh_index, 4);
        assert_eq!(info.instance_index, Some(7));
        for side in [-1.0, 1.0] {
            let ray = Ray::new(Vec3::new(-0.8, 0.4, side), -side * Vec3::Z);
            assert_eq!(
                bvh.hit_triangle(0, &ray, true),
                bvh.closest_hit_with_tangent(&ray, |_| true)
            );
            assert!(bvh.hit_triangle(0, &ray, true).unwrap().1.is_some());
            assert!(bvh.hit_triangle(1, &ray, true).is_none());
        }
    }

    #[test]
    fn transformed_tangents_keep_relative_lengths_until_interpolation() {
        let source_normal = Vec3::new(0.25, -0.125, 1.0).normalize();
        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![[0, 1, 2]],
            normals: Some(vec![source_normal; 3]),
            tangents: Some(vec![Vec3::X, Vec3::Y, Vec3::Y]),
            ..TriangleMesh::default()
        };
        for scale in [4.0, -4.0] {
            let transform = Transform::from_scale(Vec3::new(scale, 1.0, 1.0)).unwrap();
            let bvh = Bvh::build_placed([(0, &mesh, None, transform)]).unwrap();
            let ray = Ray::new(Vec3::new(scale * 0.25, 0.25, 1.0), Vec3::NEG_Z);
            let (hit, frame) = hit_with_frame(&bvh, &ray);
            let normal =
                Vec3::new(source_normal.x / scale, source_normal.y, source_normal.z).normalize();
            let tangent = Vec3::new(scale, 1.0, 0.0);
            let expected = (tangent - normal * tangent.dot(normal)).normalize();
            assert!(hit.shading_normal.abs_diff_eq(normal, 1e-6));
            assert!(frame.to_world(Vec3::X).abs_diff_eq(expected, 1e-6));
            assert!(
                frame
                    .to_world(Vec3::Y)
                    .abs_diff_eq(normal.cross(expected), 1e-6)
            );
            assert!(
                frame
                    .to_world(Vec3::X)
                    .cross(frame.to_world(Vec3::Y))
                    .dot(normal)
                    > 1.0 - 1e-6
            );
        }
    }

    #[test]
    fn isotropic_hit_never_reads_tangents() {
        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![[0, 1, 2]],
            ..TriangleMesh::default()
        };
        let mut bvh = Bvh::build(&[mesh]).unwrap();
        let ray = Ray::new(Vec3::new(0.2, 0.35, 1.0), Vec3::NEG_Z);
        let expected = bvh.closest_hit(&ray).unwrap();
        // The ordinary and tangent-deferred paths must both work with no tangent data.
        bvh.tangents.clear();
        assert_eq!(bvh.closest_hit(&ray), Some(expected));
        assert_eq!(
            bvh.closest_hit_with_tangent(&ray, |_| false),
            Some((expected, None))
        );
    }

    #[test]
    fn hit_tangents_follow_uvs_and_instances() {
        let mesh = TriangleMesh::quad(Vec3::ZERO, Vec3::Y, Vec3::NEG_X, 0);
        assert!(
            mesh.vertex_tangents()
                .unwrap()
                .iter()
                .all(|t| *t == Vec3::Y)
        );
        let ray = Ray::new(Vec3::new(-0.25, 0.25, 1.0), Vec3::NEG_Z);
        let bvh = Bvh::build(std::slice::from_ref(&mesh)).unwrap();
        assert_eq!(hit_with_frame(&bvh, &ray).1.to_world(Vec3::X), Vec3::Y);

        let explicit = TriangleMesh {
            tangents: Some(vec![Vec3::new(0.0, 1.0, 0.25); mesh.positions.len()]),
            ..mesh.clone()
        };
        let transform = Transform::from_matrix(physalis_math::Mat4::from_rotation_z(
            std::f32::consts::FRAC_PI_2,
        ))
        .unwrap();
        let placed = Bvh::build_placed([(0, &explicit, Some(0), transform)]).unwrap();
        let ray = transform.transform_ray(ray);
        let (hit, frame) = hit_with_frame(&placed, &ray);
        assert!(frame.to_world(Vec3::X).abs_diff_eq(Vec3::NEG_X, 1e-6));
        assert!(frame.to_world(Vec3::X).dot(hit.shading_normal).abs() < 1e-6);

        for uvs in [None, Some(vec![Vec2::ZERO; 4])] {
            let mesh = TriangleMesh {
                uvs,
                ..mesh.clone()
            };
            assert!(
                mesh.vertex_tangents()
                    .unwrap()
                    .iter()
                    .all(|t| *t == Vec3::X)
            );
            let bvh = Bvh::build(&[mesh]).unwrap();
            let ray = Ray::new(Vec3::new(-0.25, 0.25, -1.0), Vec3::Z);
            let (hit, frame) = hit_with_frame(&bvh, &ray);
            assert_eq!(frame.to_world(Vec3::X), Vec3::X);
            assert_eq!(hit.shading_normal, Vec3::NEG_Z);
        }
    }

    #[test]
    fn sah_bvh_agrees_with_a_linear_triangle_scan() {
        let mut rng = IndependentSampler::new([3, 45], 19, 23);
        let mut random = || Vec3::new(rng.next_1d(), rng.next_1d(), rng.next_1d());
        let mut meshes = vec![TriangleMesh::default()];
        for _ in 0..60 {
            let min = random() * 6.0 - Vec3::splat(3.0);
            let max = min + random() * 0.8 + Vec3::splat(0.1);
            let mut mesh = TriangleMesh::box_mesh(min, max, meshes.len());
            mesh.indices.push([0; 3]);
            meshes.push(mesh);
        }
        let bvh = Bvh::build(&meshes).unwrap();
        assert!(bvh.nodes.len() > 1);
        assert_eq!(bvh.triangles.len(), 60 * 12);
        let mut hits = 0;
        for i in 0..750 {
            let origin = random() * 9.0 - Vec3::splat(4.5);
            let direction = if i % 3 == 0 {
                // Include rays aimed at a randomly generated box from outside.
                let mesh = &meshes[1 + i % (meshes.len() - 1)];
                Vec3::midpoint(mesh.positions[0], mesh.positions[6]) - origin
            } else {
                random() * 2.0 - Vec3::ONE
            };
            let ray =
                Ray::with_interval(origin, direction, if i % 2 == 0 { 0.0 } else { 0.2 }, 11.0);
            let cutoff = 6.0 * random().x;
            let test_ray = TriangleRay::new(&ray);
            let mut expected: Option<(&Triangle, Intersection)> = None;
            let mut any = false;
            for triangle in &bvh.triangles {
                if let Some(hit) = test_ray.intersect(triangle.positions, f64::from(ray.tmax)) {
                    any |= hit.t <= f64::from(cutoff);
                    if expected.is_none_or(|(other, previous)| {
                        hit.t < previous.t || (hit.t == previous.t && triangle.key() < other.key())
                    }) {
                        expected = Some((triangle, hit));
                    }
                }
            }
            let closest = bvh.closest_hit(&ray);
            hits += usize::from(closest.is_some());
            assert_eq!(
                closest,
                expected.map(|(triangle, hit)| triangle.hit(&ray, hit))
            );
            assert_eq!(bvh.any_hit(&ray, cutoff), any);
        }
        assert!(hits > 100);
    }

    #[test]
    fn shared_edges_intervals_and_both_winding_sides_are_supported() {
        let mesh = TriangleMesh::quad(Vec3::ZERO, Vec3::X, Vec3::Y, 7);
        let bvh = Bvh::build(&[mesh]).unwrap();
        for sign in [1.0, -1.0] {
            let ray = Ray::with_interval(Vec3::new(0.25, 0.25, sign), sign * Vec3::NEG_Z, 1.0, 1.0);
            let hit = bvh.closest_hit(&ray).unwrap();
            assert_eq!(hit.position, Vec3::new(0.25, 0.25, 0.0));
            assert_eq!(hit.uv, Vec2::splat(0.25));
            assert_eq!(hit.geometric_normal, sign * Vec3::Z);
            assert_eq!(hit.shading_normal, hit.geometric_normal);
            assert_eq!(hit.material_index, 7);
            assert_eq!(hit.primitive_index, 0);
            assert_eq!(hit.front_face, sign > 0.0);
            assert!(bvh.any_hit(&ray, 1.0));
            assert!(!bvh.any_hit(&ray, 0.99));
        }
    }

    #[test]
    fn non_unit_direction_hits_inclusive_planar_interval() {
        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![[0, 1, 2]],
            ..TriangleMesh::default()
        };
        let bvh = Bvh::build(&[mesh]).unwrap();
        for tmin in [0.0, 1.0] {
            let ray = Ray::with_interval(
                Vec3::new(0.25, 0.25, 49.0),
                Vec3::new(0.0, 0.0, -49.0),
                tmin,
                1.0,
            );
            assert_eq!(bvh.closest_hit(&ray).unwrap().t, 1.0);
            assert!(bvh.any_hit(&ray, 1.0));
            assert!(!bvh.any_hit(&ray, f32::from_bits(1.0_f32.to_bits() - 1)));
        }
    }

    #[test]
    fn triangle_depth_rounding_respects_inclusive_endpoints() {
        let positions = [Vec3::ZERO, 1.3 * Vec3::X, 1.3 * Vec3::Y];
        let bvh = Bvh::build(&[TriangleMesh {
            positions: positions.to_vec(),
            indices: vec![[0, 1, 2]],
            ..TriangleMesh::default()
        }])
        .unwrap();
        let ray = Ray::with_interval(
            Vec3::new(0.1, 0.2, 13.0),
            Vec3::new(0.0, 0.0, -13.0),
            0.0,
            1.0,
        );
        assert_eq!(bvh.closest_hit(&ray).unwrap().t, 1.0);
        assert!(bvh.any_hit(&ray, 1.0));

        let reversed = Ray::with_interval(ray.origin, -ray.direction, -1.0, 0.0);
        assert_eq!(bvh.closest_hit(&reversed).unwrap().t, -1.0);
        assert!(bvh.any_hit(&reversed, 0.0));

        let next = f32::from_bits(1.0_f32.to_bits() + 1);
        let outside = Ray::with_interval(Vec3::new(0.1, 0.2, next), Vec3::NEG_Z, 0.0, 1.0);
        assert!(triangle_parameter(&outside, positions).is_none());
        assert!(bvh.closest_hit(&outside).is_none());
        assert!(!bvh.any_hit(&outside, 1.0));
        let extended = Ray {
            tmax: next,
            ..outside
        };
        assert_eq!(bvh.closest_hit(&extended).unwrap().t, next);
        assert!(!bvh.any_hit(&extended, 1.0));
        assert!(bvh.any_hit(&extended, next));
    }

    #[test]
    fn cursor_orders_exact_ties_and_separate_surfaces_in_one_float_bin() {
        let triangle = |z| TriangleMesh {
            positions: vec![
                Vec3::new(-1.0, -1.0, z),
                Vec3::new(1.0, -1.0, z),
                Vec3::new(0.0, 1.0, z),
            ],
            indices: vec![[0, 1, 2]],
            ..TriangleMesh::default()
        };
        let bvh = Bvh::build(&[triangle(-1e-8), triangle(0.0), triangle(0.0)]).unwrap();
        let ray = Ray::new(Vec3::Z, -Vec3::Z);
        let first = bvh.closest_hit(&ray).unwrap();
        let (second, _) = bvh.closest_hit_after(&ray, Some(first), |_| false).unwrap();
        let (third, _) = bvh
            .closest_hit_after(&ray, Some(second), |_| false)
            .unwrap();
        assert_eq!(
            [first.mesh_index, second.mesh_index, third.mesh_index],
            [1, 2, 0]
        );
        assert_eq!([first.t, second.t, third.t], [1.0; 3]);
        assert_eq!(first.t_exact, second.t_exact);
        assert!(second.t_exact < third.t_exact);
        assert!(first.is_coplanar_with(second));
        assert!(!first.is_coplanar_with(third));
        assert!(
            bvh.closest_hit_after(&ray, Some(third), |_| false)
                .is_none()
        );
    }

    #[test]
    fn empty_and_degenerate_meshes_have_no_hits() {
        let ray = Ray::new(Vec3::Z, Vec3::NEG_Z);
        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO],
            indices: vec![[0; 3]],
            ..TriangleMesh::default()
        };
        for bvh in [Bvh::build(&[]).unwrap(), Bvh::build(&[mesh]).unwrap()] {
            assert!(bvh.closest_hit(&ray).is_none());
            assert!(!bvh.any_hit(&ray, f32::INFINITY));
        }
        let invalid = TriangleMesh {
            indices: vec![[0; 3]],
            ..TriangleMesh::default()
        };
        assert!(Bvh::build(&[invalid]).is_err());
    }
}
