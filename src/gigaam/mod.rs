//! GigaAM v4 E2E RNN-T. The dedicated MLX process owns the Metal context.
//! Dropping the model on idle releases all model buffers and GPU caches.
mod features;
mod vad;
mod voice;

use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{Read, Write},
    ops::Range,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

use crate::{
    audio::{Audio, RATE},
    speech::{model_path, normalize, suspicious},
};
use features::Features;

const MAX_SEGMENT: usize = 24 * RATE;
const BLANK: usize = 1024;
const VOCABULARY: &str = include_str!("../../assets/pieces.txt");

// These values are the top half of the native helper's packet header.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Pass {
    File,
    Draft,
    Final,
    Discard,
}

pub struct GigaAm {
    features: Features,
    voice: voice::Voice,
    helper: Child,
    pieces: Vec<String>,
}

impl Drop for GigaAm {
    fn drop(&mut self) {
        drop(self.helper.stdin.take());
        let _ = self.helper.kill();
        let _ = self.helper.wait();
    }
}

impl GigaAm {
    pub fn load() -> Result<Self> {
        let exe = env::current_exe()?;
        let (helper, shaders) =
            if let Some(dir) = exe.parent().filter(|d| d.ends_with("Contents/MacOS")) {
                (
                    dir.join("../Helpers/rnnt-mlx"),
                    dir.join("../Resources/mlx.metallib"),
                )
            } else {
                let sdk = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/mlx");
                (
                    sdk.join("Helpers/rnnt-mlx"),
                    sdk.join("mlx/lib/mlx.metallib"),
                )
            };
        let weights = model_path("gigaam-mlx/weights.safetensors")?;
        let pieces: Vec<_> = VOCABULARY.lines().map(|p| p.replace('▁', " ")).collect();
        ensure!(pieces.len() == BLANK, "Неизвестный словарь GigaAM");
        let helper = Command::new(helper)
            .args([weights, shaders])
            // A small, fixed environment for the signed helper. No app secrets
            // or alternate dynamic library search paths are needed.
            .env_clear()
            .env("HOME", env::var_os("HOME").unwrap_or_default())
            .env("TMPDIR", env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("Не удалось запустить MLX. Проверьте сборку FnType")?;
        let mut model = Self {
            helper,
            features: Features::new(),
            voice: voice::Voice::new(),
            pieces,
        };
        ensure!(
            model
                .read_u32()
                .context("Не удалось загрузить GigaAM в MLX")?
                == 0,
            "Неизвестная версия MLX"
        );
        Ok(model)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.helper
            .stdout
            .as_mut()
            .context("Нет ответа MLX")?
            .read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn decode(&mut self, pcm: &[f32], pass: Pass) -> Result<String> {
        // All paths, including reusable drafts, check the same audio span.
        // An empty draft remains provisional until its boundaries stop changing.
        if !self.voice.present(pcm)? {
            return Ok(String::new());
        }
        self.decode_voice(pcm, pass)
    }

    fn decode_voice(&mut self, pcm: &[f32], pass: Pass) -> Result<String> {
        let (features, frames) = self.features.extract(pcm)?;
        ensure!((1..=2400).contains(&frames), "Неверная длина фразы");
        // Single bounded request. MLX consumes only valid rows, with no tail padding.
        let mut packet = Vec::with_capacity(4 + frames * features::BANDS * 4);
        packet.extend_from_slice(&((pass as u32) << 16 | frames as u32).to_le_bytes());
        let stride = frames.next_multiple_of(4);
        for t in 0..frames {
            for band in 0..features::BANDS {
                packet.extend_from_slice(&features[band * stride + t].to_le_bytes());
            }
        }
        self.helper
            .stdin
            .as_mut()
            .context("Нет входа MLX")?
            .write_all(&packet)?;
        let count = self.read_u32()? as usize;
        ensure!(
            count <= frames.div_ceil(4) * 10,
            "Неверное число токенов MLX"
        );
        let mut text = String::new();
        for _ in 0..count {
            let id = self.read_u32()? as usize;
            if id != 0 {
                text.push_str(self.pieces.get(id).context("Неизвестный токен GigaAM")?);
            }
        }
        Ok(text)
    }

    pub fn transcribe(&mut self, audio: Audio, cancel: &AtomicBool) -> Result<String> {
        let pcm = audio.at_16k()?;
        self.recognize(&pcm, cancel, Pass::File)
    }

    fn recognize(&mut self, pcm: &[f32], cancel: &AtomicBool, pass: Pass) -> Result<String> {
        if pcm.len() < RATE / 10 || cancel.load(Relaxed) {
            return Ok(String::new());
        }
        let speech = vad::ranges(pcm);
        let mut text = String::new();
        for range in utterances(pcm, &speech) {
            if cancel.load(Relaxed) {
                return Ok(String::new());
            }
            let part = self.decode(&pcm[range.clone()], pass)?;
            if cancel.load(Relaxed) {
                return Ok(String::new());
            }
            ensure!(
                !suspicious(&part, range.len()),
                "Не удалось надёжно распознать речь"
            );
            text.push(' ');
            text.push_str(&part);
        }
        Ok(normalize(&text))
    }
}

/// A draft is private to one recording. No intermediate result is ever
/// posted to AppKit, the clipboard or history.
pub struct Live<'a> {
    model: &'a mut GigaAm,
    last: Option<(Range<usize>, String)>,
    next: Option<usize>,
    dirty: bool,
    disabled: bool,
}
const INTERVAL: usize = RATE * 24 / 10;

impl<'a> Live<'a> {
    pub fn new(model: &'a mut GigaAm) -> Self {
        Self {
            model,
            last: None,
            next: Some(INTERVAL),
            dirty: false,
            disabled: false,
        }
    }

    pub fn limit_to_pauses(&mut self) {
        self.next = None;
    }

    /// Return a safe cut when the same pause rule used at stop has
    /// separated the first utterance. Only the caller owns the PCM.
    pub fn revise(&mut self, pcm: &[f32]) -> Result<Option<usize>> {
        if self.disabled {
            return Ok(None);
        }
        let due = self.next.is_some_and(|due| pcm.len() >= due);
        if !due
            && (pcm.len() < RATE / 2
                || pcm[pcm.len() - RATE / 5..]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    > (RATE / 5) as f32 * 1e-8)
        {
            return Ok(None);
        }
        let spans = utterances(pcm, &vad::ranges(pcm));
        if due {
            // Re-encoding long, unbroken speech is more expensive.
            self.next = Some(
                pcm.len()
                    + if pcm.len() >= 10 * RATE {
                        2 * INTERVAL
                    } else {
                        INTERVAL
                    },
            );
        }
        let Some(span) = spans.first() else {
            return Ok(None);
        };
        // Leave at least 240 ms of context and three VAD frames for
        // the next word. Preserve the frame grid when draining the PCM.
        if spans.len() > 1 || pcm.len() > span.end + RATE * 24 / 10 {
            return Ok(Some((span.end + RATE) / vad::FRAME * vad::FRAME));
        }
        if (!due && span.end == pcm.len())
            || self.last.as_ref().is_some_and(|(prev, _)| prev == span)
        {
            return Ok(None);
        }
        self.dirty = true;
        match self.model.decode(&pcm[span.clone()], Pass::Draft) {
            Ok(text) => self.last = Some((span.clone(), text)),
            Err(_) => {
                // Recover once without speculative work. The complete
                // recording is still available to the normal decoder.
                self.last = None;
                self.disabled = true;
                self.dirty = false;
                *self.model = GigaAm::load()?;
            }
        }
        Ok(None)
    }

    #[cfg(test)]
    pub fn has_draft(&self) -> bool {
        self.last.as_ref().is_some_and(|(_, s)| !s.is_empty())
    }

    pub fn finish(&mut self, pcm: &[f32], cancel: &AtomicBool) -> Result<String> {
        self.next = self.next.map(|_| INTERVAL);
        if let Some((range, text)) = self.last.take() {
            // The buffer only grows. An unchanged span after a pause has
            // exactly the same samples, including VAD padding.
            if utterances(pcm, &vad::ranges(pcm)) == [range.clone()]
                && !suspicious(&text, range.len())
            {
                self.discard()?;
                return Ok(normalize(&text));
            }
        }
        let result = self.model.recognize(pcm, cancel, Pass::Final);
        self.discard()?;
        result
    }

    fn discard(&mut self) -> Result<()> {
        if std::mem::take(&mut self.dirty) {
            self.model
                .helper
                .stdin
                .as_mut()
                .context("Нет входа MLX")?
                .write_all(&((Pass::Discard as u32) << 16).to_le_bytes())?;
            ensure!(self.model.read_u32()? == 0, "Ошибка очистки MLX");
        }
        Ok(())
    }
}

impl Drop for Live<'_> {
    fn drop(&mut self) {
        let _ = self.discard();
    }
}

/// Keep pauses within a sentence. Bound quadratic attention on long notes,
/// preferring VAD boundaries and then a low-energy 40 ms region.
fn utterances(pcm: &[f32], speech: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let Some(first) = speech.first() else {
        return parts;
    };
    let mut start = first.start;
    let mut end = start;
    for voice in speech {
        if end > start && (voice.end - start > MAX_SEGMENT || voice.start - end > 2 * RATE) {
            parts.push(start..end);
            start = voice.start;
        }
        end = voice.end;
        while end - start > MAX_SEGMENT {
            let from = start + MAX_SEGMENT - 4 * RATE;
            let block = RATE / 25;
            let i = pcm[from..start + MAX_SEGMENT]
                .chunks_exact(block)
                .enumerate()
                .min_by_key(|(_, w)| w.iter().map(|x| x * x).sum::<f32>().to_bits())
                .map_or(0, |(i, _)| i);
            let split = from + i * block + block / 2;
            parts.push(start..split);
            start = split;
        }
    }
    if end > start {
        parts.push(start..end);
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocabulary_matches_the_rnnt_output() {
        let tokens: Vec<_> = VOCABULARY.lines().collect();
        assert_eq!(tokens.len(), BLANK);
        assert!(tokens.iter().any(|t| t.starts_with('▁')));
    }

    #[test]
    #[ignore = "requires local MLX and the GigaAM weights"]
    fn failed_helper_cannot_produce_a_transcript() -> Result<()> {
        let mut model = GigaAm::load()?;
        model.helper.kill()?;
        model.helper.wait()?;
        assert!(model.decode_voice(&vec![0.; RATE], Pass::File).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires scripts/test.sh speech fixture"]
    fn noise_draft_stays_empty_and_later_speech_is_retained() -> Result<()> {
        let path = env::var_os("FNTYPE_TEST_WAV").unwrap();
        let speech = Audio::read(std::path::Path::new(&path))?.at_16k()?;
        let mut model = GigaAm::load()?;
        let cancel = AtomicBool::new(false);
        let mut samples: Vec<f32> = (0..INTERVAL)
            .map(|i| 0.001 * (std::f32::consts::TAU * 110. * i as f32 / RATE as f32).sin())
            .collect();
        assert!(!vad::ranges(&samples).is_empty());
        assert!(model.recognize(&samples, &cancel, Pass::File)?.is_empty());
        let mut live = Live::new(&mut model);
        live.revise(&samples)?;
        assert!(live.last.as_ref().is_some_and(|(_, text)| text.is_empty()));
        assert!(live.finish(&samples, &cancel)?.is_empty());
        live.revise(&samples)?;
        samples.extend(speech);
        assert!(live.finish(&samples, &cancel)?.contains("голосового ввода"));
        Ok(())
    }

    #[test]
    #[ignore = "requires scripts/test.sh speech fixture"]
    fn broken_draft_falls_back_to_the_complete_audio() -> Result<()> {
        let path = env::var_os("FNTYPE_TEST_WAV").unwrap();
        let pcm = Audio::read(std::path::Path::new(&path))?.at_16k()?;
        let mut model = GigaAm::load()?;
        let cancel = AtomicBool::new(false);
        let reference = model.recognize(&pcm, &cancel, Pass::File)?;
        model.helper.kill()?;
        model.helper.wait()?;
        let mut live = Live::new(&mut model);
        live.revise(&pcm[..INTERVAL])?;
        assert!(live.disabled);
        assert_eq!(live.finish(&pcm, &cancel)?, reference);
        Ok(())
    }

    #[test]
    fn long_notes_use_pauses_or_quiet_splits_without_overlapping() {
        let pcm = vec![0.; RATE * 62];
        let parts = utterances(
            &pcm,
            &[0..12 * RATE, 13 * RATE..23 * RATE, 24 * RATE..62 * RATE],
        );
        assert_eq!(parts[0], 0..23 * RATE);
        assert_eq!(parts[1].start, 24 * RATE);
        assert_eq!(parts[1].end, parts[2].start);
        assert_eq!(parts[2].end, pcm.len());
        assert!(parts.iter().all(|part| part.len() <= MAX_SEGMENT));
        assert!(utterances(&pcm, &[]).is_empty());
    }
}
