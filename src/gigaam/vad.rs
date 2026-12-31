//! Locate quiet gaps without loading a second model.
use super::RATE;
use std::ops::Range;

pub(super) const FRAME: usize = 512;

pub(super) fn ranges(pcm: &[f32]) -> Vec<Range<usize>> {
    let power: Vec<f32> = pcm
        .chunks(FRAME)
        .map(|frame| frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32)
        .collect();
    // Cap the threshold so a loud transient cannot mask quiet speech.
    let threshold = (power.iter().copied().fold(0.0, f32::max) * 0.0001).clamp(1e-10, 1e-8);
    let flags: Vec<_> = power.iter().map(|&v| v > threshold).collect();
    regions(&flags, pcm.len())
}

#[test]
fn quiet_words_survive_a_loud_peak() {
    let mut pcm = vec![0.; RATE * 5];
    assert!(ranges(&pcm).is_empty());
    pcm[..RATE].fill(0.0002);
    pcm[4 * RATE..].fill(0.9);
    let spans = ranges(&pcm);
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].start, 0);
    assert_eq!(spans[1].end, pcm.len());
}

fn regions(voiced: &[bool], len: usize) -> Vec<Range<usize>> {
    // Require 96 ms of speech. Keep 240 ms of context on either side.
    const PAD: usize = RATE * 240 / 1000;
    let mut ranges: Vec<Range<usize>> = vec![];
    for (i, window) in voiced.windows(3).enumerate() {
        if !window.iter().all(|&x| x) {
            continue;
        }
        let start = (i * FRAME).saturating_sub(PAD);
        let end = ((i + 3) * FRAME + PAD).min(len);
        if let Some(last) = ranges.last_mut()
            && last.end >= start
        {
            last.end = end;
        } else {
            ranges.push(start..end);
        }
    }
    ranges
}

#[test]
fn padding_is_clipped_and_never_duplicates_speech() {
    let mut flags = [false; 50];
    flags[..3].fill(true);
    flags[6..10].fill(true);
    flags[47..].fill(true);
    let ranges = regions(&flags, 49 * FRAME + 1);
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0].start, 0);
    assert_eq!(ranges[1].end, 49 * FRAME + 1);
    assert!(regions(&[true, false, true, true], 4 * FRAME).is_empty());
}
