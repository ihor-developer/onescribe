use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{array, f32::consts::TAU, sync::Arc};

pub(super) const MEL_BINS: usize = 128;
pub(super) const HOP: usize = 160;
const FFT: usize = 512;

pub(super) struct Features {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; FFT],
    bands: [(usize, Vec<f32>); MEL_BINS],
}

impl Features {
    pub(super) fn new() -> Self {
        // Slaney-scale mel filters with area normalization, matching the reference runner.
        let log_step = 6.4_f64.ln() / 27.0;
        let top = 15.0 + 8.0_f64.ln() / log_step;
        let edges: [f64; MEL_BINS + 2] = array::from_fn(|i| {
            let mel = i as f64 * top / (MEL_BINS + 1) as f64;
            if mel < 15.0 {
                mel * (200.0 / 3.0)
            } else {
                1000.0 * ((mel - 15.0) * log_step).exp()
            }
        });
        let hz_per_bin = 16_000.0 / FFT as f64;
        let bands = array::from_fn(|i| {
            let (low, center, high) = (edges[i], edges[i + 1], edges[i + 2]);
            let start = (low / hz_per_bin).ceil() as usize;
            let end = ((high / hz_per_bin).floor() as usize).min(FFT / 2);
            let weights = (start..=end)
                .map(|bin| {
                    let hz = bin as f64 * hz_per_bin;
                    let weight = ((hz - low) / (center - low)).min((high - hz) / (high - center));
                    (weight.max(0.0) * 2.0 / (high - low)) as f32
                })
                .collect();
            (start, weights)
        });
        let window = array::from_fn(|i| match i {
            56..456 => 0.5 - 0.5 * (TAU * (i - 56) as f32 / 399.0).cos(),
            _ => 0.0,
        });
        Self {
            fft: FftPlanner::new().plan_fft_forward(FFT),
            window,
            bands,
        }
    }

    pub(super) fn extract(&self, audio: &[f32]) -> Vec<f32> {
        let frames = (audio.len() / HOP).max(1);
        let mut emphasized = Vec::with_capacity(audio.len());
        let mut previous = 0.0;
        for &sample in audio {
            emphasized.push(sample - 0.97 * previous);
            previous = sample;
        }
        let mut fft = [Complex32::default(); FFT];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        let mut features = vec![0.0; frames * MEL_BINS];
        let mut means = [0.0; MEL_BINS];
        for (frame, row) in features.chunks_exact_mut(MEL_BINS).enumerate() {
            let center = frame * HOP;
            for (i, sample) in fft.iter_mut().enumerate() {
                let value = (center + i)
                    .checked_sub(FFT / 2)
                    .and_then(|index| emphasized.get(index))
                    .copied()
                    .unwrap_or(0.0);
                *sample = Complex32::new(value * self.window[i], 0.0);
            }
            self.fft.process_with_scratch(&mut fft, &mut scratch);
            let power: [f32; FFT / 2 + 1] = array::from_fn(|i| fft[i].norm_sqr());
            for (band, (start, weights)) in self.bands.iter().enumerate() {
                let energy = weights
                    .iter()
                    .zip(&power[*start..])
                    .map(|(w, p)| w * p)
                    .sum::<f32>();
                row[band] = (energy + 1.0 / 16_777_216.0).ln();
                means[band] += row[band];
            }
        }
        for mean in &mut means {
            *mean /= frames as f32;
        }
        let mut sums = [0.0; MEL_BINS];
        for row in features.chunks_exact_mut(MEL_BINS) {
            for ((value, mean), sum) in row.iter_mut().zip(means).zip(&mut sums) {
                *value -= mean;
                *sum += *value * *value;
            }
        }
        let scales =
            sums.map(|sum| 1.0 / ((sum / frames.saturating_sub(1).max(1) as f32).sqrt() + 1e-5));
        for row in features.chunks_exact_mut(MEL_BINS) {
            for (value, scale) in row.iter_mut().zip(scales) {
                *value *= scale;
            }
        }
        features
    }
}
