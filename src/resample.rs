//! One continuous resampler per recording. Trim the FFT delay only once.
//! A short fragment at the end is padded and flushed exactly once at stop.
use anyhow::{Result, ensure};
use rubato::{FftFixedInOut, Resampler};

use crate::audio::RATE;

pub struct Converter {
    rate: usize,
    filter: Option<FftFixedInOut<f32>>,
    pending: Vec<f32>,
    block: Vec<Vec<f32>>,
    skip: usize,
    received: u64,
    produced: u64,
}
impl Converter {
    pub fn new(rate: usize) -> Result<Self> {
        ensure!((8000..=384000).contains(&rate), "Неверная частота звука");
        let filter = if rate == RATE {
            None
        } else {
            Some(FftFixedInOut::<f32>::new(rate, RATE, 2048, 1)?)
        };
        let skip = filter.as_ref().map_or(0, Resampler::output_delay);
        let block = filter
            .as_ref()
            .map(|f| f.output_buffer_allocate(true))
            .unwrap_or_default();
        Ok(Self {
            rate,
            filter,
            pending: Vec::new(),
            block,
            skip,
            received: 0,
            produced: 0,
        })
    }

    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.received += input.len() as u64;
        let Some(filter) = self.filter.as_mut() else {
            out.extend_from_slice(input);
            self.produced += input.len() as u64;
            return Ok(());
        };
        self.pending.extend_from_slice(input);
        let size = filter.input_frames_next();
        let mut used = 0;
        for block in self.pending.chunks_exact(size) {
            let (_, n) = filter.process_into_buffer(&[block], &mut self.block, None)?;
            let skip = self.skip.min(n);
            self.skip -= skip;
            out.extend_from_slice(&self.block[0][skip..n]);
            used += size;
            self.produced += (n - skip) as u64;
        }
        self.pending.drain(..used);
        Ok(())
    }

    pub fn finish(mut self, out: &mut Vec<f32>) -> Result<()> {
        let wanted = (self.received * RATE as u64 + self.rate as u64 / 2) / self.rate as u64;
        if let Some(f) = &self.filter {
            let remaining = wanted
                .checked_sub(self.produced)
                .ok_or_else(|| anyhow::anyhow!("Неверная задержка фильтра"))?
                as usize;
            let end = out.len() + remaining;
            let padding = f.input_frames_next() * 2 - self.pending.len();
            self.push(&vec![0.; padding], out)?;
            ensure!(out.len() >= end, "Не удалось получить конец записи");
            out.truncate(end);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Audio;
    #[test]
    fn irregular_packets_match_whole_file_sample_for_sample() -> Result<()> {
        for rate in [8000, 16000, 22050, 44100, 48000, 96000] {
            let samples: Vec<_> = (0..2 * rate + 137)
                .map(|i| (i as f32 * 0.14).sin())
                .collect();
            let mut c = Converter::new(rate)?;
            let mut out = Vec::new();
            for chunk in samples.chunks(713) {
                c.push(chunk, &mut out)?;
            }
            c.finish(&mut out)?;
            let expected = Audio { samples, rate }.at_16k()?;
            assert_eq!(out.len(), expected.len());
            assert!(out == expected);
        }
        Ok(())
    }
}
