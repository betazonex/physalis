/// A stream of samples in the half-open interval `[0, 1)`.
pub trait Sampler {
    /// Returns the next scalar sample.
    fn next_1d(&mut self) -> f32;

    /// Returns the next discrete sample over all 32-bit integers.
    ///
    /// The built-in samplers use all bits of one sample dimension.
    fn next_u32(&mut self) -> u32 {
        let high = (self.next_1d() * 16_777_216.0) as u32;
        let low = (self.next_1d() * 256.0) as u32;
        (high << 8) | low
    }

    /// Draws a Bernoulli event with the given probability in `[0, 1]`.
    fn bernoulli(&mut self, mut probability: f32) -> bool {
        if probability <= 0.0 || probability >= 1.0 {
            return probability >= 1.0;
        }
        // Compare successive blocks of the binary fraction. Only a draw
        // equal to the current block can require another sample dimension.
        loop {
            let scaled = f64::from(probability) * 4_294_967_296.0;
            let threshold = scaled as u32;
            let draw = self.next_u32();
            if draw != threshold {
                return draw < threshold;
            }
            probability = (scaled - f64::from(threshold)) as f32;
            if probability == 0.0 {
                return false;
            }
        }
    }

    /// Returns two consecutive scalar samples.
    fn next_2d(&mut self) -> [f32; 2] {
        [self.next_1d(), self.next_1d()]
    }
}

/// Independent per-pixel, per-sample PCG random streams.
#[derive(Debug, Clone)]
pub struct IndependentSampler {
    state: u64,
}

impl IndependentSampler {
    /// Starts a stream independently of traversal order or frame size.
    #[must_use]
    pub fn new(pixel: [u32; 2], sample_index: u32, seed: u64) -> Self {
        Self {
            state: mix(pixel_seed(pixel, seed) ^ u64::from(sample_index)),
        }
    }
}

impl Sampler for IndependentSampler {
    fn next_1d(&mut self) -> f32 {
        unit_float(self.next_u32())
    }

    fn next_u32(&mut self) -> u32 {
        let state = self.state;
        self.state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (((state >> 18) ^ state) >> 27) as u32;
        bits.rotate_right((state >> 59) as u32)
    }
}

/// Owen-scrambled Sobol samples with 16 stratified dimensions.
///
/// Dimensions after the first 16 use the independent stream seeded by the same
/// pixel and sample index. Start a fresh sampler for each pixel sample.
#[derive(Debug, Clone)]
pub struct SobolSampler {
    index: u32,
    dimension: usize,
    seed: u64,
    fallback: IndependentSampler,
}

impl SobolSampler {
    /// Starts at dimension zero of the specified pixel's sample.
    #[must_use]
    pub fn new(pixel: [u32; 2], sample_index: u32, seed: u64) -> Self {
        Self {
            index: sample_index,
            dimension: 0,
            seed: pixel_seed(pixel, seed),
            fallback: IndependentSampler::new(pixel, sample_index, seed),
        }
    }
}

impl Sampler for SobolSampler {
    fn next_1d(&mut self) -> f32 {
        unit_float(self.next_u32())
    }

    fn next_u32(&mut self) -> u32 {
        let Some(directions) = DIRECTIONS.get(self.dimension) else {
            return self.fallback.next_u32();
        };
        let seed = mix(self.seed.wrapping_add(self.dimension as u64)) as u32;
        self.dimension += 1;
        let mut index = self.index;
        let mut value = 0;
        while index != 0 {
            value ^= directions[index.trailing_zeros() as usize];
            index &= index - 1;
        }
        owen_scramble(value, seed)
    }
}

fn pixel_seed([x, y]: [u32; 2], seed: u64) -> u64 {
    mix(seed ^ mix((u64::from(x) << 32) | u64::from(y)))
}

fn mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn unit_float(bits: u32) -> f32 {
    (bits >> 8) as f32 * (1.0 / 16_777_216.0)
}

// Burley's hash-based Owen scramble. Even multipliers preserve nested binary
// permutations in reversed bit order.
fn owen_scramble(value: u32, seed: u32) -> u32 {
    let mut value = value.reverse_bits().wrapping_add(seed);
    for multiplier in [0x6c50b47c, 0xb82f1e52, 0xc7afe638, 0x8d22f6e6] {
        value ^= value.wrapping_mul(multiplier);
    }
    value.reverse_bits()
}

// Initial direction numbers and primitive polynomial coefficients for the first
// Sobol dimensions from Joe and Kuo's D(6) construction.
const PARAMETERS: [(u32, &[u32]); 15] = [
    (0, &[1]),
    (1, &[1, 3]),
    (1, &[1, 3, 1]),
    (2, &[1, 1, 1]),
    (1, &[1, 1, 3, 3]),
    (4, &[1, 3, 5, 13]),
    (2, &[1, 1, 5, 5, 17]),
    (4, &[1, 1, 5, 5, 5]),
    (7, &[1, 1, 7, 11, 19]),
    (11, &[1, 1, 5, 1, 1]),
    (13, &[1, 1, 1, 3, 11]),
    (14, &[1, 3, 5, 5, 31]),
    (1, &[1, 3, 3, 9, 7, 49]),
    (13, &[1, 1, 1, 15, 21, 21]),
    (16, &[1, 3, 1, 13, 27, 49]),
];

const DIRECTIONS: [[u32; 32]; 16] = direction_numbers();

const fn direction_numbers() -> [[u32; 32]; 16] {
    let mut result = [[0; 32]; 16];
    let mut bit = 0;
    while bit < 32 {
        result[0][bit] = 1 << (31 - bit);
        bit += 1;
    }
    let mut dim = 1;
    while dim < result.len() {
        let (polynomial, initial) = PARAMETERS[dim - 1];
        let degree = initial.len();
        bit = 0;
        while bit < degree {
            result[dim][bit] = initial[bit] << (31 - bit);
            bit += 1;
        }
        while bit < 32 {
            let past = result[dim][bit - degree];
            let mut direction = past ^ (past >> degree);
            let mut j = 1;
            while j < degree {
                if polynomial & (1 << (degree - 1 - j)) != 0 {
                    direction ^= result[dim][bit - j];
                }
                j += 1;
            }
            result[dim][bit] = direction;
            bit += 1;
        }
        dim += 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bernoulli_resolves_probabilities_below_float_sample_resolution() {
        struct Draws(std::array::IntoIter<u32, 5>);

        impl Sampler for Draws {
            fn next_1d(&mut self) -> f32 {
                unit_float(self.next_u32())
            }

            fn next_u32(&mut self) -> u32 {
                self.0.next().unwrap()
            }
        }

        for (probability, bits, expected, remaining) in [
            (0.5, [1 << 31, 0, 0, 0, 0], false, 4),
            (2.0_f32.powi(-25), [127, 0, 0, 0, 0], true, 4),
            (2.0_f32.powi(-25), [128, 0, 0, 0, 0], false, 4),
            (f32::from_bits(1), [0, 0, 0, 0, 2047], true, 0),
            (f32::from_bits(1), [0, 0, 0, 0, 2048], false, 0),
            (0.0, [0; 5], false, 5),
            (1.0, [u32::MAX; 5], true, 5),
        ] {
            let mut sampler = Draws(bits.into_iter());
            assert_eq!(sampler.bernoulli(probability), expected);
            assert_eq!(sampler.0.len(), remaining);
        }
    }

    #[test]
    fn streams_are_reproducible_and_half_open() {
        for index in [0, 1, 19, u32::MAX] {
            let mut independent = IndependentSampler::new([13, 27], index, u64::MAX);
            let mut sobol = SobolSampler::new([13, 27], index, u64::MAX);
            for stream in [&mut independent as &mut dyn Sampler, &mut sobol] {
                for _ in 0..128 {
                    assert!(
                        stream
                            .next_2d()
                            .into_iter()
                            .all(|u| (0.0..1.0).contains(&u))
                    );
                }
            }
            for (mut first, mut second) in [
                (
                    Box::new(independent.clone()) as Box<dyn Sampler>,
                    Box::new(independent) as Box<dyn Sampler>,
                ),
                (
                    Box::new(SobolSampler::new([13, 27], index, u64::MAX)),
                    Box::new(SobolSampler::new([13, 27], index, u64::MAX)),
                ),
                (
                    Box::new(IndependentSampler::new([13, 27], index, u64::MAX)),
                    Box::new(IndependentSampler::new([13, 27], index, u64::MAX)),
                ),
            ] {
                for _ in 0..100 {
                    assert_eq!(first.next_2d(), second.next_2d());
                }
            }
        }
        assert_ne!(
            SobolSampler::new([13, 27], 0, 0).next_2d(),
            SobolSampler::new([14, 27], 0, 0).next_2d()
        );
        assert_eq!(unit_float(u32::MAX), 1.0 - 2.0_f32.powi(-24));
    }

    #[test]
    fn sobol_is_stratified_in_all_dyadic_elementary_intervals_in_two_dimensions() {
        for pixel in [[0, 0], [13, 42]] {
            for x_bits in 0..=8 {
                let mut count = [0; 256];
                let width = 1 << x_bits;
                let height = 256 / width;
                for index in 0..256 {
                    let [x, y] = SobolSampler::new(pixel, index, 3356).next_2d();
                    count[(y * height as f32) as usize * width + (x * width as f32) as usize] += 1;
                }
                assert_eq!(count, [1; 256]);
            }
        }
    }
}
