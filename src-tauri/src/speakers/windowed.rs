use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{cosine, ms_to_samples, Embedder, SpeakerTurn, MIN_EMBED_MS};

pub(crate) const DIARIZATION_WINDOW_MS: i64 = 5 * 60 * 1000;
const OVERLAP_MS: i64 = 15 * 1000;
const MIN_MATCH_MS: i64 = 250;
const MAX_VOICE_REFERENCES: usize = 128;

pub(crate) fn diarize_windows(
    end_ms: i64,
    mut read: impl FnMut(i64, i64) -> Result<Vec<f32>, String>,
    mut detect: impl FnMut(&[f32]) -> Result<Vec<SpeakerTurn>, String>,
    mut embed: impl FnMut(&[f32]) -> Option<Vec<f32>>,
    threshold: f32,
) -> Result<Vec<SpeakerTurn>, String> {
    let mut output: Vec<SpeakerTurn> = Vec::new();
    let mut next_key = 0;
    let mut voices: VecDeque<(usize, Vec<f32>)> = VecDeque::new();
    let mut boundary = BTreeMap::<usize, usize>::new();
    let mut previous: Vec<SpeakerTurn> = Vec::new();
    let mut start = 0i64;
    while start < end_ms {
        let end = start.saturating_add(DIARIZATION_WINDOW_MS).min(end_ms);
        let samples = read(start, end)?;
        let mut turns = detect(&samples)?;
        let count = turns.iter().map(|turn| turn.speaker + 1).max().unwrap_or(0);
        let mut embeddings = vec![None; count];
        if start > 0 || end < end_ms {
            for (speaker, embedding) in embeddings.iter_mut().enumerate() {
                if let Some(turn) = turns
                    .iter()
                    .filter(|turn| turn.speaker == speaker)
                    .max_by_key(|turn| turn.end_ms - turn.start_ms)
                {
                    let from = ms_to_samples(turn.start_ms).min(samples.len());
                    let to = ms_to_samples(turn.end_ms).min(samples.len());
                    if to.saturating_sub(from) >= ms_to_samples(MIN_EMBED_MS) {
                        *embedding = Embedder::window(&samples[from..to]).and_then(&mut embed);
                    }
                }
            }
        }
        for turn in &mut turns {
            turn.start_ms = start + turn.start_ms.clamp(0, end - start);
            turn.end_ms = start + turn.end_ms.clamp(0, end - start);
        }
        let overlap_end = start + OVERLAP_MS;
        let mut keys = vec![None; count];
        let mut used = BTreeSet::new();
        let mut overlap = BTreeMap::<(usize, usize), i64>::new();
        for turn in turns.iter().filter(|turn| turn.start_ms < overlap_end) {
            for prior in &previous {
                let duration = turn.end_ms.min(prior.end_ms) - turn.start_ms.max(prior.start_ms);
                if duration > 0 {
                    *overlap.entry((turn.speaker, prior.speaker)).or_default() += duration;
                }
            }
        }
        match_pairs(
            &mut keys,
            &mut used,
            overlap
                .into_iter()
                .filter(|(_, duration)| *duration >= MIN_MATCH_MS)
                .map(|((local, global), duration)| (duration as f32, local, global)),
        );
        match_pairs(
            &mut keys,
            &mut used,
            embeddings
                .iter()
                .enumerate()
                .flat_map(|(local, embedding)| {
                    voices.iter().filter_map(move |(global, voice)| {
                        let score = cosine(embedding.as_deref()?, voice);
                        (score >= threshold).then_some((score, local, *global))
                    })
                }),
        );
        let keep_from = if start == 0 {
            0
        } else {
            start + OVERLAP_MS / 2
        };
        let keep_until = if end == end_ms {
            end
        } else {
            end - OVERLAP_MS / 2
        };
        previous.clear();
        let mut next_boundary = BTreeMap::new();
        for mut turn in turns {
            let local = turn.speaker;
            turn.speaker = *keys[local].get_or_insert_with(|| {
                let key = next_key;
                next_key += 1;
                key
            });
            if let Some(embedding) = embeddings[local].take() {
                if let Some(index) = voices.iter().position(|(key, _)| *key == turn.speaker) {
                    voices.remove(index);
                } else if voices.len() == MAX_VOICE_REFERENCES {
                    voices.pop_front();
                }
                voices.push_back((turn.speaker, embedding));
            }
            if turn.end_ms > end - OVERLAP_MS {
                previous.push(turn.clone());
            }
            turn.start_ms = turn.start_ms.max(keep_from);
            turn.end_ms = turn.end_ms.min(keep_until);
            if turn.end_ms <= turn.start_ms {
                continue;
            }
            let index = if let Some(index) = boundary
                .remove(&turn.speaker)
                .filter(|&index| output[index].end_ms == turn.start_ms)
            {
                output[index].end_ms = turn.end_ms;
                index
            } else {
                output.push(turn);
                output.len() - 1
            };
            if output[index].end_ms == keep_until {
                next_boundary.insert(output[index].speaker, index);
            }
        }
        boundary = next_boundary;
        if end == end_ms {
            break;
        }
        start = end - OVERLAP_MS;
    }

    // Restore chronological keys after discarding context at window boundaries.
    Ok(super::normalize_turns(
        output
            .into_iter()
            .map(|turn| (turn.start_ms, turn.end_ms, turn.speaker as i32))
            .collect(),
    ))
}

fn match_pairs(
    keys: &mut [Option<usize>],
    used: &mut BTreeSet<usize>,
    candidates: impl Iterator<Item = (f32, usize, usize)>,
) {
    let mut candidates: Vec<_> = candidates.collect();
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, local, global) in candidates {
        if keys[local].is_none() && used.insert(global) {
            keys[local] = Some(global);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(start_ms: i64, end_ms: i64, speaker: usize) -> SpeakerTurn {
        SpeakerTurn {
            start_ms,
            end_ms,
            speaker,
        }
    }

    #[test]
    fn joins_swapped_window_labels_without_duplicate_boundary_audio() {
        let end = DIARIZATION_WINDOW_MS + 30_000;
        let mut reads = Vec::new();
        let mut detections = [
            vec![
                turn(0, 1_000, 0),
                turn(DIARIZATION_WINDOW_MS - 10_000, DIARIZATION_WINDOW_MS, 1),
            ],
            vec![turn(5_000, 30_000, 0)],
        ]
        .into_iter();
        let actual = diarize_windows(
            end,
            |start, end| {
                reads.push((start, end));
                Ok(Vec::new())
            },
            |_| Ok(detections.next().unwrap()),
            |_| None,
            0.5,
        )
        .unwrap();
        assert_eq!(
            reads,
            [
                (0, DIARIZATION_WINDOW_MS),
                (DIARIZATION_WINDOW_MS - OVERLAP_MS, end)
            ]
        );
        assert_eq!(
            actual,
            [
                turn(0, 1_000, 0),
                turn(
                    DIARIZATION_WINDOW_MS - 10_000,
                    DIARIZATION_WINDOW_MS + 15_000,
                    1
                ),
            ]
        );
    }

    #[test]
    fn recognizes_a_returning_voice_after_a_silent_boundary() {
        let mut detections = [vec![turn(0, 1_000, 0)], vec![turn(20_000, 22_000, 0)]].into_iter();
        let actual = diarize_windows(
            DIARIZATION_WINDOW_MS + 30_000,
            |_, _| Ok(vec![0.0; ms_to_samples(22_000)]),
            |_| Ok(detections.next().unwrap()),
            |_| Some(vec![1.0, 0.0]),
            0.5,
        )
        .unwrap();
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0].speaker, actual[1].speaker);
    }
}
