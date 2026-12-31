//! Reject noise-only utterances before decoding. The amplitude detector in
//! vad.rs still determines the boundaries. A pass keeps every original sample.
use std::{f32::consts::TAU, ops::Range, sync::Arc};

use anyhow::Result;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};

use super::RATE;

const FRAME: usize = RATE * 40 / 1000;
const HOP: usize = RATE / 100;
const BINS: usize = FRAME / 2 + 1;

pub(super) struct Voice {
    hann: [f32; FRAME],
    short: Transform,
    padded: Transform,
}

impl Voice {
    pub fn new() -> Self {
        Self {
            hann: std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f32 / (FRAME - 1) as f32).cos()),
            short: Transform::new(FRAME),
            padded: Transform::new(2 * FRAME),
        }
    }

    pub fn present(&mut self, pcm: &[f32]) -> Result<bool> {
        let frames = pcm.windows(FRAME + 1).step_by(HOP);
        let mut recent = 0u16;
        for frame in frames.clone() {
            recent = ((recent << 1) | self.voiced(frame)? as u16) & 0xfff;
            // Seven overlapping frames in 120 ms reject brief ringing clicks.
            if recent.count_ones() >= 7 {
                return Ok(true);
            }
        }

        // A short answer can lose its higher harmonics in broadband noise.
        // Check periodicity in the lower bands against this utterance's floor.
        // No history or noise estimate carries over to the next utterance.
        let mut levels = Vec::with_capacity(pcm.len() / HOP);
        for frame in frames {
            let power = self.spectrum(frame)?;
            let low = power[6..70].iter().sum::<f32>();
            let high = power[180..300].iter().sum::<f32>();
            let (pitch, _) = self.short.periodicity(5..90)?;
            levels.push((low, high, pitch));
        }
        if levels.len() < 6 {
            return Ok(false);
        }
        let low_floor = percentile20(levels.iter().map(|r| r.0).collect());
        let high_floor = percentile20(levels.iter().map(|r| r.1).collect());
        recent = 0;
        for (low, high, pitch) in levels {
            let voiced = low > (2.2 * low_floor).max(2e-5)
                && high < 4. * high_floor
                && high > 0.08 * low
                && pitch > 0.35;
            recent = ((recent << 1) | voiced as u16) & 0x7fff;
            if recent.count_ones() >= 6 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn spectrum(&mut self, frame: &[f32]) -> Result<[f32; BINS]> {
        for ((dst, x), w) in self.short.input.iter_mut().zip(frame).zip(&self.hann) {
            *dst = x * w;
        }
        self.short.forward()?;
        Ok(std::array::from_fn(|i| self.short.bins[i].norm_sqr()))
    }

    fn voiced(&mut self, frame: &[f32]) -> Result<bool> {
        // Pre-emphasis reduces fan rumble. This copy never goes to GigaAM.
        let mut signal = [0.; FRAME];
        for (v, pair) in signal.iter_mut().zip(frame.windows(2)) {
            *v = pair[1] - 0.9 * pair[0];
        }
        let mean = signal.iter().sum::<f32>() / FRAME as f32;
        for x in &mut signal {
            *x -= mean;
        }
        if signal.iter().map(|x| x * x).sum::<f32>() <= FRAME as f32 * 1e-11 {
            return Ok(false);
        }
        // 25 Hz bins. Require low voice energy and several bands, and
        // exclude chimes with almost all their energy in a single peak.
        let power = self.spectrum(&signal)?;
        let total = power.iter().sum::<f32>();
        let voice = power[7..161].iter().sum::<f32>();
        if voice <= 0.10 * total || power[5..22].iter().sum::<f32>() <= 0.018 * voice {
            return Ok(false);
        }
        let mut bands = power[7..161]
            .as_chunks::<7>()
            .0
            .iter()
            .map(|b| b.iter().sum::<f32>());
        let first = bands.next().unwrap();
        let rest = bands.fold(0., f32::max);
        if rest <= 0.03 * voice
            || rest.max(first) >= 0.97 * voice
            || power
                .windows(7)
                .any(|b| b.iter().sum::<f32>() >= 0.88 * total)
        {
            return Ok(false);
        }
        self.padded.input[..FRAME].copy_from_slice(&signal);
        self.padded.input[FRAME..].fill(0.);
        self.padded.forward()?;
        let (pitch, fast) = self.padded.periodicity(11..201)?;
        Ok(pitch > 0.35 && pitch > fast - 0.03)
    }
}

fn percentile20(mut values: Vec<f32>) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    let n = values.len() - 1;
    let left = values[n / 5];
    left + (values[n.div_ceil(5)] - left) * (n % 5) as f32 / 5.
}

// Reuse the FFT plans and scratch space on the recognition worker.
struct Transform {
    fft: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    input: Vec<f32>,
    bins: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

impl Transform {
    fn new(size: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        let fft = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let scratch =
            vec![Complex32::default(); fft.get_scratch_len().max(inverse.get_scratch_len())];
        Self {
            input: fft.make_input_vec(),
            bins: fft.make_output_vec(),
            fft,
            inverse,
            scratch,
        }
    }
    fn forward(&mut self) -> Result<()> {
        self.fft
            .process_with_scratch(&mut self.input, &mut self.bins, &mut self.scratch)?;
        Ok(())
    }

    /// Invert the band-limited power spectrum to obtain autocorrelation.
    /// Compare the voice pitch range (roughly 67–400 Hz) with faster ringing.
    fn periodicity(&mut self, keep: Range<usize>) -> Result<(f32, f32)> {
        self.bins[..keep.start].fill(Complex32::default());
        self.bins[keep.end..].fill(Complex32::default());
        for bin in &mut self.bins[keep] {
            *bin = Complex32::new(bin.norm_sqr(), 0.);
        }
        self.inverse
            .process_with_scratch(&mut self.bins, &mut self.input, &mut self.scratch)?;
        let zero = self.input[0].max(1e-12);
        let peak =
            |range: Range<usize>| self.input[range].iter().copied().fold(0., f32::max) / zero;
        Ok((peak(40..240), peak(7..40)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_clicks_and_chimes_do_not_make_a_word() -> Result<()> {
        let mut detector = Voice::new();
        let mut state = 17u32;
        for len in [0, 641, RATE / 2, RATE, 3 * RATE] {
            let mut sound = vec![0.; len];
            assert!(!detector.present(&sound)?);
            for (i, x) in sound.iter_mut().enumerate() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let t = i as f32 / RATE as f32;
                *x = (state as i32 as f32) / i32::MAX as f32 * 0.0007
                    + 0.0004 * (TAU * 100. * t).sin();
            }
            assert!(!detector.present(&sound)?);
            for start in [
                RATE / 20,
                len.saturating_sub(RATE / 5),
                len.saturating_sub(RATE / 12),
            ] {
                for (i, x) in sound.iter_mut().skip(start).enumerate() {
                    let t = i as f32 / RATE as f32;
                    *x += 0.01 * (-120. * t).exp() * (TAU * 700. * t).sin();
                }
            }
            assert!(!detector.present(&sound)?);
        }
        Ok(())
    }

    #[test]
    fn low_level_voice_is_independent_of_previous_calls() -> Result<()> {
        let mut detector = Voice::new();
        let voiced: Vec<f32> = (0..RATE / 5)
            .map(|i| {
                let phase = TAU * 180. * i as f32 / RATE as f32;
                0.0002 * (phase.sin() + 0.65 * (2. * phase).sin() + 0.3 * (5. * phase).sin())
            })
            .collect();
        assert!(detector.present(&voiced)?);
        assert!(!detector.present(&vec![0.; RATE])?);
        assert!(detector.present(&voiced)?);
        Ok(())
    }
}
