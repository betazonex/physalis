use std::f32::consts::{PI, TAU};
use std::fmt;
use std::io::{BufRead, BufReader};
use std::path::Path;

use physalis_math::{Normal3, Onb, Point3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// An indexed triangle mesh with one material and optional per-vertex attributes.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriangleMesh {
    /// Vertex positions in object space.
    pub positions: Vec<Point3>,
    /// Per-vertex shading normals, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normals: Option<Vec<Normal3>>,
    /// Per-vertex texture coordinates, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uvs: Option<Vec<Vec2>>,
    /// Optional per-vertex direction of increasing U in object space.
    ///
    /// The shading frame reconstructs a right-handed bitangent from the normal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangents: Option<Vec<Vec3>>,
    /// Counterclockwise index triples as seen from the front.
    pub indices: Vec<[u32; 3]>,
    /// Index in the scene's material list.
    pub material_index: usize,
}

/// A mesh validation or import error.
#[derive(Debug)]
pub enum MeshError {
    /// Invalid vertex data, attributes, or indices.
    Invalid(&'static str),
    /// Could not open the requested file.
    Io(std::io::Error),
    /// Could not parse the OBJ geometry.
    Obj(tobj::LoadError),
}

impl fmt::Display for MeshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => formatter.write_str(message),
            Self::Io(error) => error.fmt(formatter),
            Self::Obj(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for MeshError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid(_) => None,
            Self::Io(error) => Some(error),
            Self::Obj(error) => Some(error),
        }
    }
}

impl TriangleMesh {
    /// Checks for finite attributes and consistent vertex indexing.
    ///
    /// # Errors
    ///
    /// Returns an error for non-finite data, mismatched attribute counts, or invalid indices.
    pub fn validate(&self) -> Result<(), MeshError> {
        if !self.positions.iter().all(|p| p.is_finite())
            || self.normals.iter().flatten().any(|n| !n.is_finite())
            || self.tangents.iter().flatten().any(|t| !t.is_finite())
            || self.uvs.iter().flatten().any(|uv| !uv.is_finite())
        {
            return Err(MeshError::Invalid(
                "mesh attributes must contain only finite floats",
            ));
        }
        if self
            .normals
            .as_ref()
            .is_some_and(|n| n.len() != self.positions.len())
            || self
                .tangents
                .as_ref()
                .is_some_and(|t| t.len() != self.positions.len())
            || self
                .uvs
                .as_ref()
                .is_some_and(|uv| uv.len() != self.positions.len())
        {
            return Err(MeshError::Invalid(
                "mesh attribute counts must match its vertex count",
            ));
        }
        if self
            .indices
            .iter()
            .flatten()
            .any(|&i| i as usize >= self.positions.len())
        {
            return Err(MeshError::Invalid("mesh vertex index is out of bounds"));
        }
        Ok(())
    }

    /// Returns area-weighted UV tangents with a normal-based geometric fallback.
    ///
    /// Vertices shared across mirrored UV islands should be split at the seam.
    /// Supplied tangents take precedence and are orthogonalized against the
    /// interpolated shading normal at the hit.
    ///
    /// # Errors
    ///
    /// Returns a mesh error if any vertex attribute or index is invalid.
    pub fn vertex_tangents(&self) -> Result<Vec<Vec3>, MeshError> {
        self.validate()?;
        Ok(self
            .tangents
            .clone()
            .unwrap_or_else(|| self.compute_tangents()))
    }

    pub(crate) fn compute_tangents(&self) -> Vec<Vec3> {
        use physalis_math::DVec3;

        let mut sums = vec![(DVec3::ZERO, DVec3::ZERO); self.positions.len()];
        for indices in &self.indices {
            let indices = indices.map(|i| i as usize);
            let [a, b, c] = indices.map(|i| self.positions[i].as_dvec3());
            let edges = [b - a, c - a];
            let normal = edges[0].cross(edges[1]);
            let mut tangent = DVec3::ZERO;
            if let Some(uvs) = &self.uvs {
                let [a, b, c] = indices.map(|i| uvs[i].as_dvec2());
                let [u, v] = [b - a, c - a];
                let det = u.perp_dot(v);
                if det.abs() > f64::from(f32::EPSILON) * u.length() * v.length() {
                    tangent = (v.y * edges[0] - u.y * edges[1]).normalize_or_zero()
                        * det.signum()
                        * normal.length();
                }
            }
            for i in indices {
                sums[i].0 += normal;
                sums[i].1 += tangent;
            }
        }
        sums.into_iter()
            .enumerate()
            .map(|(i, (normal, tangent))| {
                let normal = self
                    .normals
                    .as_ref()
                    .and_then(|n| n[i].as_dvec3().try_normalize())
                    .or_else(|| normal.try_normalize())
                    .unwrap_or(DVec3::Z);
                let tangent = tangent.normalize_or_zero().as_vec3();
                Onb::from_normal_and_tangent(normal.as_vec3(), tangent).to_world(Vec3::X)
            })
            .collect()
    }

    /// Builds a parallelogram with normal along `edge_u.cross(edge_v)`.
    #[must_use]
    pub fn quad(origin: Point3, edge_u: Vec3, edge_v: Vec3, material_index: usize) -> Self {
        Self {
            positions: vec![
                origin,
                origin + edge_u,
                origin + edge_u + edge_v,
                origin + edge_v,
            ],
            normals: Some(vec![edge_u.cross(edge_v).normalize_or_zero(); 4]),
            uvs: Some(vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]),
            tangents: None,
            indices: vec![[0, 1, 2], [0, 2, 3]],
            material_index,
        }
    }

    /// Builds a box with flat outward normals and separate UVs on each face.
    ///
    /// Supply ordered corners with positive extent along every axis.
    #[must_use]
    pub fn box_mesh(min: Point3, max: Point3, material_index: usize) -> Self {
        let mut mesh = Self {
            normals: Some(Vec::with_capacity(24)),
            uvs: Some(Vec::with_capacity(24)),
            material_index,
            ..Self::default()
        };
        let center = (min + max) * 0.5;
        let size = max - min;
        for normal in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ] {
            let basis = Onb::from_normal(normal);
            let u = basis.to_world(Vec3::X) * size;
            let v = basis.to_world(Vec3::Y) * size;
            let face = Self::quad(center + (normal * size - u - v) * 0.5, u, v, material_index);
            let base = mesh.positions.len() as u32;
            mesh.positions.extend(face.positions);
            mesh.normals.as_mut().unwrap().extend([normal; 4]);
            mesh.uvs.as_mut().unwrap().extend(face.uvs.unwrap());
            mesh.indices
                .extend(face.indices.into_iter().map(|tri| tri.map(|i| i + base)));
        }
        mesh
    }

    /// Builds a latitude-longitude sphere with a duplicated UV seam.
    ///
    /// # Errors
    ///
    /// Returns an error if the radius, center, or tessellation size is invalid.
    pub fn uv_sphere(
        center: Point3,
        radius: f32,
        sectors: u32,
        stacks: u32,
        material_index: usize,
    ) -> Result<Self, MeshError> {
        let invalid = MeshError::Invalid("invalid UV sphere dimensions");
        if sectors < 3 || stacks < 2 || !radius.is_finite() || radius <= 0.0 || !center.is_finite()
        {
            return Err(invalid);
        }
        let stride = sectors
            .checked_add(1)
            .ok_or(MeshError::Invalid("UV sphere is too large"))?;
        let vertex_count = stacks
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(stride))
            .ok_or(MeshError::Invalid("UV sphere is too large"))?;
        let mut positions = Vec::with_capacity(vertex_count as usize);
        let mut normals = Vec::with_capacity(vertex_count as usize);
        let mut uvs = Vec::with_capacity(vertex_count as usize);
        let mut tangents = Vec::with_capacity(vertex_count as usize);
        let mut indices = Vec::new();
        for row in 0..=stacks {
            let v = row as f32 / stacks as f32;
            let (sin_theta, cos_theta) = (PI * v).sin_cos();
            for column in 0..=sectors {
                let u = column as f32 / sectors as f32;
                let (sin_phi, cos_phi) = if column == sectors {
                    (0.0, 1.0)
                } else {
                    (TAU * u).sin_cos()
                };
                let normal = match row {
                    0 => Vec3::Y,
                    row if row == stacks => Vec3::NEG_Y,
                    _ => Vec3::new(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi),
                };
                positions.push(center + radius * normal);
                normals.push(normal);
                uvs.push(Vec2::new(u, v));
                tangents.push(Vec3::new(-sin_phi, 0.0, cos_phi));
                if row < stacks && column < sectors {
                    let top = row * stride + column;
                    let bottom = top + stride;
                    if row > 0 {
                        indices.push([top, top + 1, bottom]);
                    }
                    if row + 1 < stacks {
                        indices.push([top + 1, bottom + 1, bottom]);
                    }
                }
            }
        }
        let mesh = Self {
            positions,
            normals: Some(normals),
            uvs: Some(uvs),
            tangents: Some(tangents),
            indices,
            material_index,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Imports OBJ geometry from a file, assigning each mesh the given native material.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened or its geometry is invalid.
    pub fn load_obj(path: impl AsRef<Path>, material_index: usize) -> Result<Vec<Self>, MeshError> {
        let file = std::fs::File::open(path).map_err(MeshError::Io)?;
        Self::read_obj(&mut BufReader::new(file), material_index)
    }

    /// Imports OBJ geometry from a buffered reader, triangulating polygon faces.
    ///
    /// OBJ material libraries are ignored. A partially specified attribute in a
    /// model is discarded so the remaining attributes stay aligned with vertices.
    ///
    /// # Errors
    ///
    /// Returns an error if OBJ parsing fails or the imported mesh is invalid.
    pub fn read_obj(
        reader: &mut impl BufRead,
        material_index: usize,
    ) -> Result<Vec<Self>, MeshError> {
        let options = tobj::LoadOptions {
            single_index: true,
            triangulate: true,
            ignore_points: true,
            ignore_lines: true,
        };
        let mut source = String::new();
        reader.read_to_string(&mut source).map_err(MeshError::Io)?;
        validate_obj_indices(&source).map_err(MeshError::Obj)?;
        let (models, _) =
            tobj::load_obj_buf(&mut source.as_bytes(), &options, |_| Ok(Default::default()))
                .map_err(MeshError::Obj)?;
        models
            .into_iter()
            .filter(|model| !model.mesh.indices.is_empty())
            .map(|model| {
                let mesh = model.mesh;
                if mesh
                    .normals
                    .iter()
                    .chain(&mesh.texcoords)
                    .any(|value| !value.is_finite())
                {
                    return Err(MeshError::Invalid(
                        "OBJ attributes must contain only finite floats",
                    ));
                }
                let positions: Vec<_> = mesh
                    .positions
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .copied()
                    .map(Vec3::from_array)
                    .collect();
                let normals = (mesh.normals.len() == positions.len() * 3).then(|| {
                    mesh.normals
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .copied()
                        .map(Vec3::from_array)
                        .collect()
                });
                let uvs = (mesh.texcoords.len() == positions.len() * 2).then(|| {
                    mesh.texcoords
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(Vec2::from_array)
                        .collect()
                });
                let indices = mesh.indices.as_chunks::<3>().0.to_vec();
                let mesh = Self {
                    positions,
                    normals,
                    uvs,
                    tangents: None,
                    indices,
                    material_index,
                };
                mesh.validate()?;
                Ok(mesh)
            })
            .collect()
    }
}

fn validate_obj_indices(source: &str) -> Result<(), tobj::LoadError> {
    use tobj::LoadError;

    const ATTRIBUTES: [&str; 3] = ["v", "vt", "vn"];
    const OUT_OF_BOUNDS: [LoadError; 3] = [
        LoadError::FaceVertexOutOfBounds,
        LoadError::FaceTexCoordOutOfBounds,
        LoadError::FaceNormalOutOfBounds,
    ];
    let mut total = [0; 3];
    for tag in source
        .lines()
        .filter_map(|line| line.split_whitespace().next())
    {
        if let Some(kind) = ATTRIBUTES.iter().position(|&attribute| tag == attribute) {
            total[kind] += 1;
        }
    }

    let mut seen = [0; 3];
    for line in source.lines() {
        let mut words = line.split_whitespace();
        let Some(tag) = words.next() else {
            continue;
        };
        if let Some(kind) = ATTRIBUTES.iter().position(|&attribute| tag == attribute) {
            seen[kind] += 1;
        } else if matches!(tag, "f" | "l") {
            for vertex in words {
                for (kind, field) in vertex.split('/').enumerate() {
                    if kind >= ATTRIBUTES.len() || (kind == 0 && field.is_empty()) {
                        return Err(LoadError::FaceParseError);
                    }
                    if field.is_empty() {
                        continue;
                    }
                    let index = field
                        .parse::<isize>()
                        .map_err(|_| LoadError::FaceParseError)?;
                    // Absolute indices refer to the file's arrays. Relative
                    // indices count backward from this statement.
                    let count = if index < 0 { seen[kind] } else { total[kind] };
                    if index == 0 || index.unsigned_abs() > count {
                        return Err(OUT_OF_BOUNDS[kind]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_closed_meshes_have_outward_winding() {
        for mesh in [
            TriangleMesh::box_mesh(-Vec3::ONE, Vec3::ONE, 0),
            TriangleMesh::uv_sphere(Vec3::ZERO, 1.0, 16, 8, 0).unwrap(),
        ] {
            mesh.validate().unwrap();
            for triangle in mesh.indices {
                let [a, b, c] = triangle.map(|i| mesh.positions[i as usize]);
                assert!((b - a).cross(c - a).dot(a + b + c) > 0.0);
            }
        }
    }

    #[test]
    fn obj_triangulates_faces_and_preserves_complete_attributes() {
        let source = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n";
        let meshes = TriangleMesh::read_obj(&mut &source[..], 2).unwrap();
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].indices.len(), 2);
        assert_eq!(meshes[0].normals.as_deref(), Some([Vec3::Z; 4].as_slice()));
        assert_eq!(meshes[0].uvs.as_ref().unwrap().len(), 4);
        assert_eq!(meshes[0].material_index, 2);
    }

    #[test]
    fn obj_rejects_invalid_signed_face_indices() {
        let attributes = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n";
        for face in [
            "f 1/-3 2/1 3/1",
            "f -4 2 3",
            "f 1//-2 2//1 3//1",
            "f 0 2 3",
            "f 1/0 2/1 3/1",
            "f 1//0 2//1 3//1",
            "f 1 2 4",
            "f 1/2 2/1 3/1",
            "f 1//2 2//1 3//1",
        ] {
            let source = format!("{attributes}{face}\n");
            assert!(
                TriangleMesh::read_obj(&mut source.as_bytes(), 0).is_err(),
                "{face}"
            );
        }
        let source = format!("{attributes}f -3/-1/-1 -2/-1/-1 -1/-1/-1\n");
        assert_eq!(
            TriangleMesh::read_obj(&mut source.as_bytes(), 0)
                .unwrap()
                .len(),
            1
        );
    }
}
