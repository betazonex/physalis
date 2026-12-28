//! Little-endian packing for WGSL vectors and matrices.

use physalis_math::Mat4;

/// Byte alignment of a WGSL `vec4<f32>` or `mat4x4<f32>` member in a GPU buffer.
/// Place the returned bytes at an offset that is a multiple of this alignment.
pub const ALIGNMENT: usize = 16;

/// Packs one WGSL `vec4<f32>` into four consecutive little-endian floats.
#[must_use]
pub fn pack_vec4(value: [f32; 4]) -> [u8; ALIGNMENT] {
    let mut packed = [0; ALIGNMENT];
    for (dst, channel) in packed.as_chunks_mut::<4>().0.iter_mut().zip(value) {
        *dst = channel.to_le_bytes();
    }
    packed
}

/// Packs one WGSL `mat4x4<f32>` in column-major order with a 16-byte column stride.
#[must_use]
pub fn pack_mat4(value: Mat4) -> [u8; 4 * ALIGNMENT] {
    let mut packed = [0; 4 * ALIGNMENT];
    for (dst, column) in packed
        .as_chunks_mut::<ALIGNMENT>()
        .0
        .iter_mut()
        .zip(value.to_cols_array_2d())
    {
        *dst = pack_vec4(column);
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_uses_little_endian_f32_components() {
        assert_eq!(ALIGNMENT, 16);
        let bytes = pack_vec4([1.0, -2.0, 0.5, 0.0]);
        assert_eq!(
            bytes,
            [0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 0, 63, 0, 0, 0, 0],
        );
    }

    #[test]
    fn matrix_has_aligned_column_offsets() {
        let columns = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ];
        let bytes = pack_mat4(Mat4::from_cols_array_2d(&columns));
        assert_eq!(bytes.len(), 64);
        for (offset, column) in [0, 16, 32, 48].into_iter().zip(columns) {
            assert_eq!(&bytes[offset..offset + 16], &pack_vec4(column));
        }
    }
}
