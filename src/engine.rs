//! Capture runs independently of inference. Only text grows with session length.
use crate::{
    audio::{Audio, Meter, Microphone, RATE},
    gigaam::{GigaAm, Live},
    resample::Converter,
};
use anyhow::{Result, ensure};
use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{self, Receiver, RecvTimeoutError, Sender, TrySendError},
    },
    thread,
    time::{Duration, Instant},
};

pub enum Update {
    Listening(u64),
    Interrupted(u64),
    Finished(u64, Result<Transcript>),
}

#[derive(Default)]
pub struct Transcript {
    pub text: String,
    pub incomplete: bool,
}

type Notify = fn(Update);

struct Request {
    id: u64,
    cancel: Arc<AtomicBool>,
    packets: Receiver<Audio>,
    pauses_only: bool,
    interrupted: Arc<AtomicBool>,
}

enum Job {
    Prepare,
    Record(Request),
}

pub struct Engine {
    tx: Sender<Job>,
    notify: Notify,
}

pub struct Session {
    pub id: u64,
    pub meter: Arc<Meter>,
    cancel: Arc<AtomicBool>,
    stop: Sender<()>,
}

impl Session {
    pub fn stop(&self) {
        let _ = self.stop.send(());
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        self.cancel.store(true, Relaxed);
        self.stop();
    }
}

// Cut at a quiet 80 ms interval, leaving at least two seconds for the next
// utterance. Use exact source indices so even 44.1 kHz input has no gaps.
fn split(samples: &mut Vec<f32>, rate: usize) -> Option<Audio> {
    if samples.len() < 24 * rate {
        return None;
    }
    let from = 18 * rate;
    let size = rate * 80 / 1000;
    let index = samples[from..22 * rate]
        .chunks_exact(size)
        .enumerate()
        .min_by_key(|(_, part)| part.iter().map(|x| x * x).sum::<f32>().to_bits())?
        .0;
    let rest = samples.split_off(from + index * size + size / 2);
    Some(Audio {
        samples: std::mem::replace(samples, rest),
        rate,
    })
}

fn append(transcript: &mut Transcript, part: Result<String>) {
    match part {
        Ok(text) if !text.is_empty() => {
            if !transcript.text.is_empty() {
                transcript.text.push(' ');
            }
            transcript.text.push_str(&text);
        }
        Err(_) => transcript.incomplete = true,
        _ => {}
    }
}

struct Recording<'a> {
    live: Live<'a>,
    rate: usize,
    converter: Converter,
    pcm: Vec<f32>,
    result: Transcript,
}

impl<'a> Recording<'a> {
    fn new(model: &'a mut GigaAm, rate: usize) -> Result<Self> {
        Ok(Self {
            live: Live::new(model),
            rate,
            converter: Converter::new(rate)?,
            pcm: Vec::with_capacity(25 * RATE),
            result: Transcript::default(),
        })
    }
    fn push(&mut self, samples: &[f32], cancel: &AtomicBool, revise: bool) -> Result<()> {
        self.converter.push(samples, &mut self.pcm)?;
        while let Some(block) = split(&mut self.pcm, RATE) {
            append(&mut self.result, self.live.finish(&block.samples, cancel));
        }
        while revise && !cancel.load(Relaxed) {
            let Some(cut) = self.live.revise(&self.pcm)? else {
                break;
            };
            append(&mut self.result, self.live.finish(&self.pcm[..cut], cancel));
            self.pcm.drain(..cut);
        }
        Ok(())
    }
    fn finish(mut self, cancel: &AtomicBool) -> Result<Transcript> {
        self.converter.finish(&mut self.pcm)?;
        if cancel.load(Relaxed) {
            return Ok(Transcript::default());
        }
        append(&mut self.result, self.live.finish(&self.pcm, cancel));
        Ok(if cancel.load(Relaxed) {
            Transcript::default()
        } else {
            self.result
        })
    }
}

fn process(request: &Request, model: &mut GigaAm) -> Result<Transcript> {
    let mut packets = request.packets.iter();
    let first = packets.next();
    let mut recording = first
        .as_ref()
        .map(|a| Recording::new(model, a.rate))
        .transpose()?;
    if request.pauses_only
        && let Some(session) = &mut recording
    {
        session.live.limit_to_pauses();
    }
    for mut audio in first.into_iter().chain(packets) {
        if request.cancel.load(Relaxed) {
            return Ok(Transcript::default());
        }
        // Drain backlog before speculative work. Never wait for more sound
        // when the device is closed and only the final result is needed.
        let mut closed = false;
        while audio.samples.len() < audio.rate * 2 {
            match request.packets.try_recv() {
                Ok(extra) => {
                    ensure!(audio.rate == extra.rate, "Изменилась частота устройства");
                    audio.samples.extend(extra.samples);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
            }
        }
        let session = recording.as_mut().unwrap();
        ensure!(session.rate == audio.rate, "Изменилась частота устройства");
        session.push(&audio.samples, &request.cancel, !closed)?;
    }
    if request.cancel.load(Relaxed) {
        return Ok(Transcript::default());
    }
    let mut result = match recording {
        Some(session) => session.finish(&request.cancel)?,
        None => Transcript::default(),
    };
    result.incomplete |= request.interrupted.load(Relaxed);
    if result.incomplete && result.text.is_empty() {
        anyhow::bail!("Запись прервана · текст не распознан");
    }
    Ok(result)
}

fn worker(rx: Receiver<Job>, notify: Notify) {
    let mut cached = None;
    loop {
        let job = match rx.recv_timeout(Duration::from_secs(120)) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => {
                cached = None;
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if cached.is_none() {
            crate::diagnostics::status("model loading");
            cached = Some(GigaAm::load());
            crate::diagnostics::status("model load finished");
        }
        let Job::Record(request) = job else { continue };
        if request.cancel.load(Relaxed) {
            continue;
        }
        let result = match cached.take().unwrap() {
            Ok(mut model) => {
                let result = process(&request, &mut model);
                if result.as_ref().is_ok_and(|r| !r.incomplete) {
                    cached = Some(Ok(model));
                }
                result
            }
            Err(e) => Err(e),
        };
        if !request.cancel.load(Relaxed) {
            notify(Update::Finished(request.id, result));
        }
    }
}

impl Engine {
    pub fn new(notify: Notify) -> Result<Self> {
        let (tx, rx) = mpsc::channel();
        thread::Builder::new()
            .name("FnType ASR".into())
            .spawn(move || worker(rx, notify))?;
        Ok(Self { tx, notify })
    }

    pub fn start(&self, id: u64) -> Result<Session> {
        // Overlap a cold load with opening the microphone. An idle launch
        // never reserves memory for the model or starts a Metal context.
        let _ = self.tx.send(Job::Prepare);
        let system = NSProcessInfo::processInfo();
        let pauses_only = system.isLowPowerModeEnabled()
            || system.thermalState() >= NSProcessInfoThermalState::Serious;
        let (stop, rx) = mpsc::channel();
        let meter = Arc::new(Meter::default());
        let cancel = Arc::new(AtomicBool::new(false));
        let session = Session {
            id,
            meter: meter.clone(),
            cancel: cancel.clone(),
            stop,
        };
        let tx = self.tx.clone();
        let notify = self.notify;
        thread::Builder::new()
            .name("Microphone".into())
            .spawn(move || {
                if cancel.load(Relaxed) {
                    return;
                }
                let mut mic = match Microphone::open(meter.clone()) {
                    Ok(mic) => mic,
                    Err(err) => {
                        notify(Update::Finished(id, Err(err)));
                        return;
                    }
                };
                let rate = mic.rate();
                let mut samples = Vec::with_capacity(rate / 8);
                // Bounded to roughly twenty seconds of normal input.
                let (feed, packets) = mpsc::sync_channel(256);
                let interrupted = Arc::new(AtomicBool::new(false));
                if tx
                    .send(Job::Record(Request {
                        pauses_only,
                        id,
                        packets,
                        cancel: cancel.clone(),
                        interrupted: interrupted.clone(),
                    }))
                    .is_err()
                {
                    notify(Update::Finished(
                        id,
                        Err(anyhow::anyhow!("Модуль распознавания недоступен")),
                    ));
                    return;
                }
                let mut last_change = Instant::now();
                let mut listening = false;
                let mut pending = None;
                let failed = loop {
                    if rx.recv_timeout(Duration::from_millis(40)) != Err(RecvTimeoutError::Timeout)
                    {
                        break false;
                    }
                    if meter.failed.load(Relaxed) {
                        break true;
                    }
                    let before = samples.len();
                    mic.drain(&mut samples);
                    if samples.len() > before {
                        last_change = Instant::now();
                        if !listening {
                            listening = true;
                            notify(Update::Listening(id));
                        }
                    } else if last_change.elapsed() > Duration::from_secs(3) {
                        break true;
                    }
                    if samples.len() >= rate * 8 / 100 {
                        let block = Audio {
                            rate,
                            samples: std::mem::replace(&mut samples, Vec::with_capacity(rate / 8)),
                        };
                        match feed.try_send(block) {
                            Ok(()) => {}
                            Err(TrySendError::Disconnected(_)) => return,
                            Err(TrySendError::Full(block)) => {
                                pending = Some(block);
                                break true;
                            }
                        }
                    }
                };
                if cancel.load(Relaxed) {
                    return;
                }
                mic.finish(&mut samples);
                if failed || meter.failed.load(Relaxed) {
                    interrupted.store(true, Relaxed);
                    notify(Update::Interrupted(id));
                }
                // Drop the stream before any blocking sends. Closing feed after
                // the tail commits this session, even after a device disconnect.
                if let Some(block) = pending {
                    let _ = feed.send(block);
                }
                if !samples.is_empty() {
                    let _ = feed.send(Audio { samples, rate });
                }
            })?;
        Ok(session)
    }
}

/// Benchmark the real recognition path with a WAV instead of the microphone.
/// Only the final transcript is returned. The destination and clipboard stay untouched.
pub fn replay(model: &mut GigaAm, audio: Audio) -> Result<(String, Duration)> {
    let (tx, packets) = mpsc::sync_channel(256);
    let request = Request {
        pauses_only: false,
        id: 0,
        cancel: Arc::new(false.into()),
        packets,
        interrupted: Arc::new(false.into()),
    };
    let producer = thread::spawn(move || {
        let start = Instant::now();
        let mut fed = 0;
        for block in audio.samples.chunks(audio.rate * 8 / 100) {
            fed += block.len();
            let due = Duration::from_secs_f64(fed as f64 / audio.rate as f64);
            thread::sleep(due.saturating_sub(start.elapsed()));
            if tx
                .send(Audio {
                    rate: audio.rate,
                    samples: block.to_vec(),
                })
                .is_err()
            {
                break;
            }
        }
        Instant::now()
    });
    let result = process(&request, model);
    // A failed recording must unblock a producer waiting on a full channel.
    drop(request);
    let stop = producer
        .join()
        .map_err(|_| anyhow::anyhow!("Прерван тест потока"))?;
    let output = result?;
    ensure!(
        !output.incomplete,
        "Тестовая запись распознана не полностью"
    );
    Ok((output.text, stop.elapsed()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires scripts/test.sh speech fixture"]
    fn drafts_are_private_and_cancellation_isolated() -> Result<()> {
        let path = std::env::var_os("FNTYPE_TEST_WAV").unwrap();
        let data = Audio::read(std::path::Path::new(&path))?;
        let mut model = GigaAm::load()?;
        let cancel = AtomicBool::new(false);
        let reference = model.transcribe(Audio::read(std::path::Path::new(&path))?, &cancel)?;
        let mut live = Recording::new(&mut model, data.rate)?;
        for part in data.samples.chunks(data.rate * 8 / 100) {
            live.push(part, &cancel, true)?;
        }
        assert!(live.live.has_draft());
        assert!(live.result.text.is_empty());
        cancel.store(true, Relaxed);
        assert!(live.finish(&cancel)?.text.is_empty());
        cancel.store(false, Relaxed);
        let mut silence = Recording::new(&mut model, data.rate)?;
        silence.push(&vec![0.; data.rate * 4], &cancel, true)?;
        assert!(silence.finish(&cancel)?.text.is_empty());
        let mut again = Recording::new(&mut model, data.rate)?;
        for part in data.samples.chunks(1547) {
            again.push(part, &cancel, true)?;
        }
        assert_eq!(again.finish(&cancel)?.text, reference);
        Ok(())
    }

    #[test]
    #[ignore = "requires scripts/test.sh speech fixture"]
    fn power_saving_waits_for_a_pause_or_stop() -> Result<()> {
        let path = std::env::var_os("FNTYPE_TEST_WAV").unwrap();
        let data = Audio::read(std::path::Path::new(&path))?;
        let mut model = GigaAm::load()?;
        let cancel = AtomicBool::new(false);
        let mut live = Recording::new(&mut model, data.rate)?;
        live.live.limit_to_pauses();
        let mut continuous = data.samples.clone();
        continuous.extend(vec![0.003; data.rate / 4]);
        live.push(&continuous, &cancel, true)?;
        assert!(!live.live.has_draft());
        live.push(&vec![0.; data.rate], &cancel, true)?;
        assert!(live.live.has_draft());
        assert!(live.finish(&cancel)?.text.contains("голосового ввода"));
        Ok(())
    }

    #[test]
    #[ignore = "requires scripts/test.sh speech fixture"]
    fn long_pause_keeps_text_private_until_stop_and_cancel_discards_it() -> Result<()> {
        let path = std::env::var_os("FNTYPE_TEST_WAV").unwrap();
        let data = Audio::read(std::path::Path::new(&path))?;
        let mut model = GigaAm::load()?;
        let cancel = AtomicBool::new(false);
        for abort in [false, true] {
            let mut live = Recording::new(&mut model, data.rate)?;
            live.push(&data.samples, &cancel, true)?;
            live.push(&vec![0.; data.rate * 3], &cancel, true)?;
            assert_eq!(live.result.text.matches("голосового ввода").count(), 1);
            assert!(live.pcm.len() < 3 * RATE);
            live.push(&data.samples, &cancel, true)?;
            cancel.store(abort, Relaxed);
            let result = live.finish(&cancel)?;
            assert!(!result.incomplete);
            if abort {
                assert!(result.text.is_empty());
            } else {
                assert_eq!(result.text.matches("голосового ввода").count(), 2);
                assert_eq!(result.text.matches("открытом окне").count(), 2);
            }
        }
        Ok(())
    }

    #[test]
    fn hour_of_audio_has_no_lost_or_repeated_samples() {
        let rate = 8000;
        let mut samples = vec![];
        let mut consumed = 0;
        let mut verify = |data: Vec<f32>| {
            for value in data {
                assert_eq!(value, (consumed % 65521) as f32);
                consumed += 1;
            }
        };
        for second in 0..3601 {
            samples.extend((second * rate..(second + 1) * rate).map(|n| (n % 65521) as f32));
            if let Some(part) = split(&mut samples, rate) {
                verify(part.samples);
            }
            assert!(samples.len() < 24 * rate);
        }
        verify(samples);
        assert_eq!(consumed, 3601 * rate);
    }

    #[test]
    #[ignore = "requires the local recognition models"]
    fn silent_stops_are_empty_but_a_disconnected_microphone_is_an_error() -> Result<()> {
        let mut model = GigaAm::load()?;
        for (id, count) in [0, 1, 1920, 4800, 48000, 144000].into_iter().enumerate() {
            let (tx, packets) = mpsc::channel();
            if count > 0 {
                tx.send(Audio {
                    rate: 48000,
                    samples: vec![0.; count],
                })
                .unwrap();
            }
            drop(tx);
            let request = Request {
                pauses_only: false,
                id: id as u64,
                cancel: Arc::new(false.into()),
                interrupted: Arc::new(false.into()),
                packets,
            };
            let result = process(&request, &mut model)?;
            assert!(!result.incomplete && result.text.is_empty());
            request.interrupted.store(true, Relaxed);
            assert!(process(&request, &mut model).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires scripts/test.sh speech fixture"]
    fn interrupted_recording_keeps_previous_segments_and_tail() -> Result<()> {
        use anyhow::Context;
        use std::path::Path;
        let path = std::env::var_os("FNTYPE_TEST_WAV").context("missing fixture")?;
        let (tx, packets) = mpsc::channel();
        for _ in 0..2 {
            tx.send(Audio::read(Path::new(&path))?).unwrap();
        }
        drop(tx);
        let request = Request {
            pauses_only: false,
            id: 1,
            cancel: Arc::new(false.into()),
            interrupted: Arc::new(true.into()),
            packets,
        };
        let mut model = GigaAm::load()?;
        let result = process(&request, &mut model)?;
        assert!(result.incomplete);
        assert_eq!(result.text.matches("голосового ввода").count(), 2);
        Ok(())
    }

    #[test]
    #[ignore = "six minutes of synthetic microphone input, uses scripts/test.sh"]
    fn six_minutes_with_pauses_and_a_final_word() -> Result<()> {
        repeat_fixture(37, true)
    }

    #[test]
    #[ignore = "continuous speech using scripts/test.sh"]
    fn back_to_back_phrases_past_five_minutes() -> Result<()> {
        repeat_fixture(54, false)
    }

    fn repeat_fixture(repeats: usize, pad: bool) -> Result<()> {
        use anyhow::Context;
        let path = std::env::var_os("FNTYPE_TEST_WAV").context("missing fixture")?;
        let audio = Audio::read(std::path::Path::new(&path))?;
        let rate = audio.rate;
        let (tx, packets) = mpsc::sync_channel(2);
        let request = Request {
            pauses_only: false,
            id: 2,
            cancel: Arc::new(false.into()),
            interrupted: Arc::new(false.into()),
            packets,
        };
        let mut model = GigaAm::load()?;
        let producer = thread::spawn(move || {
            let mut phrase = audio.samples;
            assert!(phrase.len() < 10 * rate);
            let last = phrase.len();
            if pad {
                phrase.resize(10 * rate, 0.);
            }
            assert!(phrase.len() * (repeats - 1) + last > 300 * rate);
            let mut samples = vec![];
            for i in 0..repeats {
                if i + 1 == repeats {
                    phrase.truncate(last);
                }
                for chunk in phrase.chunks(rate / 25) {
                    samples.extend_from_slice(chunk);
                    if let Some(part) = split(&mut samples, rate) {
                        tx.send(part).unwrap();
                    }
                }
            }
            tx.send(Audio { rate, samples }).unwrap();
        });
        let result = process(&request, &mut model)?;
        producer.join().unwrap();
        assert!(!result.incomplete);
        assert_eq!(result.text.matches("голосового ввода").count(), repeats);
        assert_eq!(result.text.matches("открытом окне").count(), repeats);
        Ok(())
    }
}
