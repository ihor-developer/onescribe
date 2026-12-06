use std::f64::consts::PI;

pub const RATE: u32 = 16_000;

/// Band-limited conversion from the microphone's native sample rate.
pub fn resample(samples: Vec<f32>, input_rate: u32) -> Vec<f32> {
    if input_rate == RATE || input_rate == 0 || samples.is_empty() {
        return samples;
    }

    const HALF: isize = 24;
    let cutoff = (RATE as f64 / input_rate as f64).min(1.0) * 0.94;
    let mut gcd = input_rate;
    let mut rest = RATE;
    while rest != 0 {
        (gcd, rest) = (rest, gcd % rest);
    }
    let phases = (RATE / gcd) as usize;
    let stride = (input_rate / gcd) as usize;
    let kernels: Vec<_> = (0..phases)
        .map(|phase| {
            let fraction = phase as f64 / phases as f64;
            let mut kernel: [f32; (2 * HALF) as usize] = std::array::from_fn(|tap| {
                let distance = tap as f64 - (HALF - 1) as f64 - fraction;
                let angle = PI * distance;
                let sinc = if angle == 0.0 {
                    cutoff
                } else {
                    (cutoff * angle).sin() / angle
                };
                let window = 0.5 + 0.5 * (angle / HALF as f64).cos();
                (sinc * window) as f32
            });
            let sum: f32 = kernel.iter().sum();
            for weight in &mut kernel {
                *weight /= sum;
            }
            kernel
        })
        .collect();

    let output_len = (samples.len() * phases).div_ceil(stride);
    (0..output_len)
        .map(|index| {
            let position = index * stride;
            let start = (position / phases) as isize - (HALF - 1);
            let kernel = &kernels[position % phases];
            if start >= 0 && start as usize + kernel.len() <= samples.len() {
                samples[start as usize..]
                    .iter()
                    .zip(kernel)
                    .map(|(sample, weight)| sample * weight)
                    .sum()
            } else {
                kernel
                    .iter()
                    .enumerate()
                    .map(|(tap, weight)| {
                        samples
                            .get((start + tap as isize) as usize)
                            .copied()
                            .unwrap_or(0.0)
                            * weight
                    })
                    .sum()
            }
        })
        .collect()
}
