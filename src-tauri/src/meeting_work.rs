//! Durable transcription work. Audio ranges stay on disk; one worker reads one
//! bounded range at a time. A result and its completion marker commit together.
use crate::store::{Db, Segment};
use rusqlite::{params, OptionalExtension};
use serde::Serialize;
use std::path::Path;

pub const MAX_SAMPLES: i64 = 25 * 16_000;
/// A forced split looks this far back from the limit for a quiet moment.
const CUT_SEARCH_SAMPLES: i64 = 3 * 16_000;
const CUT_WINDOW: usize = 1_600; // 100 ms
const CUT_HOP: usize = 160; // 10 ms

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub meeting_id: String,
    pub state: String,
    pub stage: String,
    pub error: String,
    pub warning: String,
    pub mic_samples: i64,
    pub system_samples: i64,
    pub pending: i64,
    pub pending_audio_ms: i64,
    pub recording: bool,
}

pub struct Job {
    pub id: i64,
    pub source: String,
    pub speaker: String,
    pub start: i64,
    pub end: i64,
    pub queued_at_ms: i64,
}

pub fn begin(
    db: &Db,
    id: &str,
    model: &str,
    language: Option<&str>,
    embedding: &str,
) -> Result<(), String> {
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    tx.execute(
        "INSERT INTO meeting_work(meeting_id,state,embedding_model) VALUES (?1,'recording',?2)",
        params![id, embedding],
    )
    .map_err(|e| e.to_string())?;
    tx.execute(
        "UPDATE meetings SET stt_model=?2,lang=?3 WHERE id=?1",
        params![id, model, language],
    )
    .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())
}

/// Reset a finished meeting's transcript, extraction chunks, speaker centroids,
/// and transcription jobs atomically so saved audio can be re-transcribed with
/// a different speech model or language.
pub fn reset_for_retranscribe(
    db: &Db,
    id: &str,
    model: &str,
    language: Option<&str>,
    embedding: &str,
) -> Result<(), String> {
    restart_transcription(db, id, model, language, embedding, false)
}

/// Start an accuracy pass while keeping the published transcript available.
pub fn begin_accuracy(
    db: &Db,
    id: &str,
    model: &str,
    language: Option<&str>,
    embedding: &str,
) -> Result<(), String> {
    restart_transcription(db, id, model, language, embedding, true)
}

fn clear_transcript(tx: &rusqlite::Transaction<'_>, id: &str) -> Result<(), String> {
    tx.execute("DELETE FROM segments WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM meeting_chunks WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM meeting_speakers WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute(
        "DELETE FROM speaker_names WHERE meeting_id=?1 AND speaker != 'me'",
        [id],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn restart_transcription(
    db: &Db,
    id: &str,
    model: &str,
    language: Option<&str>,
    embedding: &str,
    accuracy: bool,
) -> Result<(), String> {
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    if !accuracy {
        clear_transcript(&tx, id)?;
    }
    tx.execute("DELETE FROM accuracy_segments WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM meeting_scans WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM transcription_jobs WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute(
        "UPDATE meetings SET stt_model=?2, lang=?3 WHERE id=?1",
        params![id, model, language],
    )
    .map_err(|e| e.to_string())?;
    tx.execute(
        "INSERT INTO meeting_work(meeting_id,state,embedding_model,error,warning,accuracy)
         VALUES (?1,'finishing',?2,'','',?3)
         ON CONFLICT(meeting_id) DO UPDATE SET
            state='finishing',
            embedding_model=excluded.embedding_model,
            error='',
            warning='',
            accuracy=excluded.accuracy",
        params![id, embedding, accuracy],
    )
    .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())
}

pub fn is_accuracy(db: &Db, id: &str) -> Result<bool, String> {
    accuracy_on(&db.0.lock().unwrap(), id)
}

fn accuracy_on(conn: &rusqlite::Connection, id: &str) -> Result<bool, String> {
    conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM meeting_work WHERE meeting_id=?1 AND accuracy=1)",
        [id],
        |r| r.get(0),
    )
    .map_err(|e| e.to_string())
}

/// Publish a completed accuracy pass. An empty pass keeps the original transcript.
pub fn publish_accuracy(db: &Db, id: &str) -> Result<(), String> {
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    if !accuracy_on(&tx, id)? {
        return Ok(());
    }
    let pending: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM transcription_jobs WHERE meeting_id=?1 AND done=0)",
        [id],
        |r| r.get(0),
    ).map_err(|e| e.to_string())?;
    if pending {
        return Err("Accuracy pass still has pending transcription jobs.".into());
    }
    let has_text: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM accuracy_segments WHERE meeting_id=?1 AND trim(text) != '')",
        [id],
        |r| r.get(0),
    ).map_err(|e| e.to_string())?;
    // Accuracy results can have different line boundaries and speaker IDs.
    // Never guess how a correction maps onto a replacement transcript.
    let corrected: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM segments WHERE meeting_id=?1
                       AND (corrected=1 OR speaker LIKE 'manual:%'))
             OR EXISTS(SELECT 1 FROM speaker_names WHERE meeting_id=?1
                       AND source='user' AND speaker!='me')",
        [id],
        |r| r.get(0),
    ).map_err(|e| e.to_string())?;
    if has_text && corrected {
        tx.execute(
            "UPDATE meeting_work SET warning=trim(warning || ' Kept your edited transcript instead of replacing it with the accuracy pass.') WHERE meeting_id=?1",
            [id],
        ).map_err(|e| e.to_string())?;
    } else if has_text {
        clear_transcript(&tx, id)?;
        tx.execute(
            "INSERT INTO segments(meeting_id,speaker,source,start_ms,end_ms,text,words)
             SELECT meeting_id,speaker,source,start_ms,end_ms,text,words
             FROM accuracy_segments WHERE meeting_id=?1 ORDER BY id",
            [id],
        ).map_err(|e| e.to_string())?;
    }
    tx.execute("DELETE FROM accuracy_segments WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.execute("UPDATE meeting_work SET accuracy=0 WHERE meeting_id=?1", [id])
        .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())
}

pub fn embedding_model(db: &Db, id: &str) -> Result<String, String> {
    db.0.lock()
        .unwrap()
        .query_row(
            "SELECT embedding_model FROM meeting_work WHERE meeting_id=?1",
            [id],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())
}

pub fn state(db: &Db, id: &str, state: &str, error: &str) -> Result<(), String> {
    db.0.lock()
        .unwrap()
        .execute(
            "UPDATE meeting_work SET state=?2,error=?3 WHERE meeting_id=?1",
            params![id, state, error],
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
}

pub fn warning(db: &Db, id: &str, message: &str) -> Result<(), String> {
    db.0.lock()
        .unwrap()
        .execute(
            "UPDATE meeting_work SET warning=?2 WHERE meeting_id=?1",
            params![id, message],
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
}

pub fn statuses(db: &Db) -> Result<Vec<Status>, String> {
    let conn = db.0.lock().unwrap();
    let mut q = conn
        .prepare(
            "SELECT w.meeting_id,w.state,w.error,w.warning,w.mic_samples,w.system_samples,
        (SELECT COUNT(*) FROM transcription_jobs j WHERE j.meeting_id=w.meeting_id AND done=0),
        (SELECT COALESCE(SUM(end_sample-start_sample),0)/16 FROM transcription_jobs j WHERE j.meeting_id=w.meeting_id AND done=0),
        CASE WHEN w.state='complete' AND e.stage IS NOT NULL THEN 'Preparing transcript updates' ELSE '' END
        FROM meeting_work w LEFT JOIN meeting_enrichment e USING(meeting_id) ORDER BY w.rowid DESC",
        )
        .map_err(|e| e.to_string())?;
    let rows = q
        .query_map([], |r| {
            Ok(Status {
                meeting_id: r.get(0)?,
                state: r.get(1)?,
                stage: r.get(8)?,
                error: r.get(2)?,
                warning: r.get(3)?,
                mic_samples: r.get(4)?,
                system_samples: r.get(5)?,
                pending: r.get(6)?,
                pending_audio_ms: r.get(7)?,
                recording: false,
            })
        })
        .map_err(|e| e.to_string())?;
    rows.collect::<Result<_, _>>().map_err(|e| e.to_string())
}

// Saved PCM can extend past the last VAD decision. Only record a scan
// after every speech range has been durably queued, including a silent tail.
pub fn mark_scanned(db: &Db, id: &str, source: &str, samples: i64) -> Result<(), String> {
    db.0.lock().unwrap().execute(
        "INSERT OR REPLACE INTO meeting_scans(meeting_id,source,samples) VALUES(?1,?2,?3)",
        params![id, source, samples],
    ).map(|_| ()).map_err(|e| e.to_string())
}

pub fn scanned(db: &Db, id: &str, source: &str, samples: i64) -> Result<bool, String> {
    db.0.lock().unwrap().query_row(
        "SELECT EXISTS(SELECT 1 FROM meeting_scans WHERE meeting_id=?1 AND source=?2 AND samples=?3)",
        params![id, source, samples], |row| row.get(0),
    ).map_err(|e| e.to_string())
}

pub fn saved(db: &Db, id: &str, source: &str, samples: i64) -> Result<(), String> {
    let column = if source == "mic" {
        "mic_samples"
    } else {
        "system_samples"
    };
    db.0.lock()
        .unwrap()
        .execute(
            &format!("UPDATE meeting_work SET {column}=?2 WHERE meeting_id=?1"),
            params![id, samples],
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
}

pub fn enqueue(
    db: &Db,
    id: &str,
    source: &str,
    speaker: &str,
    start: i64,
    end: i64,
    skipped: bool,
) -> Result<(), String> {
    enqueue_split(db, id, source, speaker, start, end, skipped, None)
}

/// `enqueue`, cutting a range longer than `MAX_SAMPLES` at the quietest moment
/// of the saved audio shortly before each limit rather than mid-word.
#[allow(clippy::too_many_arguments)]
fn enqueue_split(
    db: &Db,
    id: &str,
    source: &str,
    speaker: &str,
    start: i64,
    end: i64,
    skipped: bool,
    audio: Option<&Path>,
) -> Result<(), String> {
    if start < 0 || end < start {
        return Err("invalid audio range".into());
    }
    let ranges = split_range(start, end, |from, to| {
        let samples = crate::audio_store::read_samples(audio?, from, to).ok()?;
        quietest_point(&samples).map(|offset| from + offset as i64)
    });
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    for (from, to) in ranges {
        tx.execute("INSERT OR IGNORE INTO transcription_jobs(meeting_id,source,speaker,start_sample,end_sample,done,queued_at_ms)
            VALUES (?1,?2,?3,?4,?5,?6,?7)", params![id,source,speaker,from,to,skipped,crate::meeting_metrics::unix_ms()])
            .map_err(|e|e.to_string())?;
    }
    tx.commit().map_err(|e| e.to_string())
}

/// Contiguous, non-overlapping pieces of `[start, end)`, each at most
/// `MAX_SAMPLES`. `cut(from, to)` may pick a split inside the last
/// `CUT_SEARCH_SAMPLES` before a limit; otherwise the piece ends at the limit.
fn split_range(start: i64, end: i64, mut cut: impl FnMut(i64, i64) -> Option<i64>) -> Vec<(i64, i64)> {
    let mut ranges = Vec::new();
    let mut pos = start;
    while pos < end {
        let limit = pos + MAX_SAMPLES;
        let next = if limit >= end {
            end
        } else {
            cut(limit - CUT_SEARCH_SAMPLES, limit)
                .filter(|c| *c > pos && *c <= limit)
                .unwrap_or(limit)
        };
        ranges.push((pos, next));
        pos = next;
    }
    ranges
}

/// Offset of the centre of the lowest-energy `CUT_WINDOW` in `samples`; the
/// later window wins a tie, keeping pieces close to full length.
fn quietest_point(samples: &[f32]) -> Option<usize> {
    if samples.len() < CUT_WINDOW {
        return None;
    }
    let mut energy = vec![0f64; samples.len() + 1];
    for (i, s) in samples.iter().enumerate() {
        energy[i + 1] = energy[i] + (*s as f64) * (*s as f64);
    }
    let mut best: Option<(f64, usize)> = None;
    for at in (0..=samples.len() - CUT_WINDOW).step_by(CUT_HOP) {
        let e = energy[at + CUT_WINDOW] - energy[at];
        if best.is_none_or(|(b, _)| e <= b) {
            best = Some((e, at));
        }
    }
    best.map(|(_, at)| at + CUT_WINDOW / 2)
}

pub fn next(db: &Db, id: &str) -> Result<Option<Job>, String> {
    db.0.lock()
        .unwrap()
        .query_row(
            "SELECT j.id,j.source,j.speaker,j.start_sample,j.end_sample,j.queued_at_ms FROM transcription_jobs j
         JOIN meeting_work w ON w.meeting_id=j.meeting_id WHERE j.meeting_id=?1 AND j.done=0
         AND w.state IN ('recording','finishing') ORDER BY j.start_sample,j.id LIMIT 1",
            [id],
            |r| {
                Ok(Job {
                    id: r.get(0)?,
                    source: r.get(1)?,
                    speaker: r.get(2)?,
                    start: r.get(3)?,
                    end: r.get(4)?,
                    queued_at_ms: r.get(5)?,
                })
            },
        )
        .optional()
        .map_err(|e| e.to_string())
}

/// Do not glue two Whisper turns together across a real silence longer than
/// 3 seconds (prevents unrelated moments from sharing one decoder window).
const MAX_BATCH_GAP_SAMPLES: i64 = 3 * 16_000;

/// Fetch only bounded metadata; preserve Whisper batching without loading a
/// backlog into memory. Other engines request a single job.
pub fn next_batch(db: &Db, id: &str, batch: bool, gap: i64) -> Result<Vec<Job>, String> {
    let conn = db.0.lock().unwrap();
    let mut q = conn
        .prepare(
            "SELECT j.id,j.source,j.speaker,j.start_sample,j.end_sample,j.queued_at_ms FROM transcription_jobs j
        JOIN meeting_work w ON w.meeting_id=j.meeting_id WHERE j.meeting_id=?1 AND done=0
        AND w.state IN ('recording','finishing') ORDER BY j.start_sample,j.id LIMIT 32",
        )
        .map_err(|e| e.to_string())?;
    let rows = q
        .query_map([id], |r| {
            Ok(Job {
                id: r.get(0)?,
                source: r.get(1)?,
                speaker: r.get(2)?,
                start: r.get(3)?,
                end: r.get(4)?,
                    queued_at_ms: r.get(5)?,
            })
        })
        .map_err(|e| e.to_string())?;
    let mut jobs: Vec<Job> = Vec::new();
    let mut total = 0;
    for row in rows {
        let job = row.map_err(|e| e.to_string())?;
        let size = job.end - job.start;
        if let Some(prev) = jobs.last() {
            if !batch
                || job.source != prev.source
                || job.start - prev.end > MAX_BATCH_GAP_SAMPLES
                || total + size + gap > MAX_SAMPLES
            {
                break;
            }
            total += gap;
        }
        total += size;
        jobs.push(job);
    }
    Ok(jobs)
}

#[cfg(test)]
pub fn complete(db: &Db, id: &str, job: i64, segments: &[Segment]) -> Result<bool, String> {
    complete_batch(db, id, &[job], segments)
}

/// Return false for a canceled or already committed result. Never emit it as saved.
pub fn complete_batch(
    db: &Db,
    id: &str,
    jobs: &[i64],
    segments: &[Segment],
) -> Result<bool, String> {
    if jobs.is_empty() {
        return Ok(false);
    }
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    for job in jobs {
        let changed = tx.execute("UPDATE transcription_jobs SET done=1 WHERE id=?1 AND meeting_id=?2 AND done=0
        AND EXISTS (SELECT 1 FROM meeting_work WHERE meeting_id=?2 AND state IN ('recording','finishing'))",
        params![job,id]).map_err(|e|e.to_string())?;
        if changed == 0 {
            return Ok(false);
        }
    }
    let table = if accuracy_on(&tx, id)? { "accuracy_segments" } else { "segments" };
    let insert = format!("INSERT INTO {table}(meeting_id,speaker,source,start_ms,end_ms,text,words) VALUES (?1,?2,?3,?4,?5,?6,?7)");
    for s in segments {
        let words_json = crate::store::encode_words(&s.words);
        tx.execute(&insert,
            params![id,s.speaker,s.source,s.start_ms,s.end_ms,s.text,words_json]).map_err(|e|e.to_string())?;
    }
    tx.commit().map_err(|e| e.to_string())?;
    Ok(true)
}

pub fn exclusion(db: &Db, id: &str, start_ms: i64, end_ms: Option<i64>) -> Result<(), String> {
    db.0.lock()
        .unwrap()
        .execute(
            "INSERT INTO transcription_exclusions(meeting_id,start_ms,end_ms) VALUES (?1,?2,?3)
        ON CONFLICT(meeting_id,start_ms) DO UPDATE SET end_ms=excluded.end_ms",
            params![id, start_ms, end_ms],
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Apply persisted tap exclusions even to a job queued before the tap ended.
/// Keep the sample count unchanged so transcript timestamps stay on the clock.
pub fn mask_private_audio(
    db: &Db,
    id: &str,
    source: &str,
    start: i64,
    samples: &mut [f32],
) -> Result<(), String> {
    if source != "mic" {
        return Ok(());
    }
    let end = start + samples.len() as i64;
    let conn = db.0.lock().unwrap();
    let mut q = conn.prepare("SELECT start_ms*16,COALESCE(end_ms*16,?2) FROM transcription_exclusions WHERE meeting_id=?1")
        .map_err(|e|e.to_string())?;
    let ranges = q
        .query_map(params![id, end], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        })
        .map_err(|e| e.to_string())?;
    for range in ranges {
        let (a, b) = range.map_err(|e| e.to_string())?;
        let from = (a.max(start) - start).clamp(0, samples.len() as i64) as usize;
        let to = (b.min(end) - start).clamp(0, samples.len() as i64) as usize;
        if from < to {
            samples[from..to].fill(0.0);
        }
    }
    Ok(())
}

/// Sample ranges in `[0, total)` not yet covered by any transcription job or
/// (for the mic) private exclusion window.
pub fn uncovered_ranges(
    db: &Db,
    id: &str,
    source: &str,
    total: i64,
) -> Result<Vec<(i64, i64)>, String> {
    if total <= 0 {
        return Ok(Vec::new());
    }
    let mut covered: Vec<(i64, i64)> = {
        let conn = db.0.lock().unwrap();
        let mut q = conn.prepare("SELECT start_sample,end_sample FROM transcription_jobs WHERE meeting_id=?1 AND source=?2")
            .map_err(|e|e.to_string())?;
        let rows = q
            .query_map(params![id, source], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(|e| e.to_string())?;
        let mut ranges = rows
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        if source == "mic" {
            let mut q = conn.prepare("SELECT start_ms*16,COALESCE(end_ms*16,?2) FROM transcription_exclusions WHERE meeting_id=?1")
                .map_err(|e|e.to_string())?;
            let rows = q
                .query_map(params![id, total], |r| Ok((r.get(0)?, r.get(1)?)))
                .map_err(|e| e.to_string())?;
            ranges.extend(
                rows.collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?,
            );
        }
        ranges
    };
    covered.sort_unstable();
    let mut gaps = Vec::new();
    let mut cursor = 0;
    for (start, end) in covered {
        if start > cursor {
            gaps.push((cursor, start.min(total)));
        }
        cursor = cursor.max(end).min(total);
        if cursor == total {
            break;
        }
    }
    if cursor < total {
        gaps.push((cursor, total));
    }
    Ok(gaps)
}

/// Fill gaps, including speech still inside VAD when the process died. Completed
/// and deliberately excluded ranges are coverage too, so replay cannot duplicate
/// transcript or expose a dictation/command tap. Called only after capture stops.
pub fn recover_channel(
    db: &Db,
    id: &str,
    source: &str,
    total: i64,
    audio: Option<&Path>,
) -> Result<(), String> {
    let speaker = if source == "mic" { "me" } else { "them" };
    for (start, end) in uncovered_ranges(db, id, source, total)? {
        enqueue_split(db, id, source, speaker, start, end, false, audio)?;
    }
    saved(db, id, source, total)
}

#[cfg(test)]
mod reliability_tests {
    use super::*;
    use crate::store;
    use serde_json::json;

    fn fixture() -> (tempfile::TempDir, Db) {
        let dir = tempfile::tempdir().unwrap();
        let db = store::open_path(&dir.path().join("db")).unwrap();
        store::create_meeting(
            &db,
            &serde_json::from_value(json!({"id":"m","startedAt":"2026-01-01T00:00:00Z"})).unwrap(),
        )
        .unwrap();
        begin(&db, "m", "test-model", None, "").unwrap();
        (dir, db)
    }
    fn segment(text: &str) -> Segment {
        serde_json::from_value(json!({"text":text,"endMs":1000})).unwrap()
    }

    #[test]
    fn storage_interrupt_rolls_back_result_and_completion_together() {
        let (_dir, db) = fixture();
        enqueue(&db, "m", "mic", "me", 0, 16_000, false).unwrap();
        let job = next(&db, "m").unwrap().unwrap();
        db.0.lock()
            .unwrap()
            .execute_batch(
                "CREATE TEMP TRIGGER fail_result BEFORE INSERT ON segments
            WHEN NEW.text='second' BEGIN SELECT RAISE(ABORT,'storage interrupted'); END;",
            )
            .unwrap();
        let result = [segment("first"), segment("second")];
        assert!(complete(&db, "m", job.id, &result).is_err());
        assert_eq!(next(&db, "m").unwrap().unwrap().id, job.id);
        assert!(store::get_meeting(&db, "m")
            .unwrap()
            .unwrap()
            .segments
            .is_empty());
        db.0.lock()
            .unwrap()
            .execute_batch("DROP TRIGGER fail_result")
            .unwrap();
        assert!(complete(&db, "m", job.id, &result).unwrap());
        assert!(!complete(&db, "m", job.id, &result).unwrap());
        assert_eq!(
            store::get_meeting(&db, "m")
                .unwrap()
                .unwrap()
                .segments
                .len(),
            2
        );
        assert!(next(&db, "m").unwrap().is_none());
    }

    #[test]
    fn canceled_inference_cannot_commit_late_and_can_be_retried() {
        let (_dir, db) = fixture();
        enqueue(&db, "m", "mic", "me", 0, 16_000, false).unwrap();
        let job = next(&db, "m").unwrap().unwrap();
        state(&db, "m", "paused", "").unwrap();
        assert!(!complete(&db, "m", job.id, &[segment("late")]).unwrap());
        assert_eq!(statuses(&db).unwrap()[0].pending, 1);
        assert!(next(&db, "m").unwrap().is_none());
        state(&db, "m", "finishing", "").unwrap();
        assert!(complete(&db, "m", job.id, &[segment("retried")]).unwrap());
        assert_eq!(
            store::get_meeting(&db, "m").unwrap().unwrap().segments[0].text,
            "retried"
        );
    }

    #[test]
    fn reset_for_retranscribe_clears_old_segments_and_jobs_atomically() {
        let (_dir, db) = fixture();
        enqueue(&db, "m", "system", "them", 0, 16_000, false).unwrap();
        let job = next(&db, "m").unwrap().unwrap();
        assert!(complete(&db, "m", job.id, &[segment("old line")]).unwrap());
        store::set_speaker_name(&db, "m", "me", "Adnan").unwrap();
        store::set_speaker_name(&db, "m", "them:0", "Priya").unwrap();

        reset_for_retranscribe(&db, "m", "qwen3-asr-1.7b", Some("en"), "diarize-embedding").unwrap();
        let m = store::get_meeting(&db, "m").unwrap().unwrap();
        assert!(m.segments.is_empty());
        assert_eq!(m.stt_model, "qwen3-asr-1.7b");
        assert_eq!(m.lang.as_deref(), Some("en"));
        assert_eq!(m.speaker_names.get("me").map(String::as_str), Some("Adnan"));
        assert!(!m.speaker_names.contains_key("them:0"));
        assert!(next(&db, "m").unwrap().is_none());
        let st = statuses(&db).unwrap();
        assert_eq!(st[0].state, "finishing");
    }

    #[test]
    fn completed_scan_survives_restart_but_not_new_audio_or_an_accuracy_pass() {
        let (dir, db) = fixture();
        saved(&db, "m", "mic", 16000).unwrap();
        assert!(!scanned(&db, "m", "mic", 16000).unwrap());
        mark_scanned(&db, "m", "mic", 16000).unwrap();
        drop(db);
        let db = store::open_path(&dir.path().join("db")).unwrap();
        assert!(scanned(&db, "m", "mic", 16000).unwrap());
        assert!(!scanned(&db, "m", "system", 16000).unwrap());
        assert!(!scanned(&db, "m", "mic", 32000).unwrap());
        begin_accuracy(&db, "m", "accuracy-model", None, "").unwrap();
        assert!(!scanned(&db, "m", "mic", 16000).unwrap());
    }

    #[test]
    fn accuracy_staging_survives_reopen_and_recovers_partial_enqueue() {
        let (dir, db) = fixture();
        store::add_segments(&db, "m", &[segment("original")]).unwrap();
        enqueue(&db, "m", "system", "them", 0, 32_000, false).unwrap();
        begin_accuracy(&db, "m", "accuracy-model", Some("en"), "").unwrap();
        enqueue(&db, "m", "system", "them", 0, 16_000, false).unwrap();
        let first = next(&db, "m").unwrap().unwrap();
        assert!(complete(&db, "m", first.id, &[segment("staged")]).unwrap());
        drop(db);

        let db = store::open_path(&dir.path().join("db")).unwrap();
        assert!(is_accuracy(&db, "m").unwrap());
        assert_eq!(uncovered_ranges(&db, "m", "system", 32_000).unwrap(), vec![(16_000, 32_000)]);
        assert_eq!(store::get_meeting(&db, "m").unwrap().unwrap().segments[0].text, "original");
        recover_channel(&db, "m", "system", 32_000, None).unwrap();
        assert!(publish_accuracy(&db, "m").is_err());
        let tail = next(&db, "m").unwrap().unwrap();
        assert!(complete(&db, "m", tail.id, &[]).unwrap());
        db.0.lock().unwrap().execute_batch(
            "CREATE TEMP TRIGGER block_accuracy_publish BEFORE INSERT ON segments
             BEGIN SELECT RAISE(ABORT, 'interrupted publish'); END;",
        ).unwrap();
        assert!(publish_accuracy(&db, "m").is_err());
        assert!(is_accuracy(&db, "m").unwrap());
        assert_eq!(store::get_meeting(&db, "m").unwrap().unwrap().segments[0].text, "original");
        db.0.lock().unwrap().execute_batch("DROP TRIGGER block_accuracy_publish").unwrap();
        publish_accuracy(&db, "m").unwrap();
        publish_accuracy(&db, "m").unwrap();
        assert!(!is_accuracy(&db, "m").unwrap());
        let meeting = store::get_meeting(&db, "m").unwrap().unwrap();
        assert_eq!(meeting.segments.len(), 1);
        assert_eq!(meeting.segments[0].text, "staged");
    }

    #[test]
    fn accuracy_preserves_user_corrections_across_restart() {
        for speaker in [false, true] {
            let (dir, db) = fixture();
            store::add_segments(&db, "m", &[segment("original")]).unwrap();
            let id = store::get_meeting(&db, "m").unwrap().unwrap().segments[0].id;
            if speaker {
                store::correct_speaker(&db, "m", id, None, "Sam", false).unwrap();
            }
            begin_accuracy(&db, "m", "accuracy-model", None, "").unwrap();
            enqueue(&db, "m", "system", "them", 0, 16_000, false).unwrap();
            let job = next(&db, "m").unwrap().unwrap();
            complete(&db, "m", job.id, &[segment("replacement")]).unwrap();
            if !speaker {
                store::update_segment_text(&db, id, "correction").unwrap();
            }
            drop(db);
            let db = store::open_path(&dir.path().join("db")).unwrap();
            publish_accuracy(&db, "m").unwrap();
            assert!(!is_accuracy(&db, "m").unwrap());
            let m = store::get_meeting(&db, "m").unwrap().unwrap();
            assert_eq!(m.segments[0].id, id);
            if speaker {
                assert_eq!(m.speaker_names[&m.segments[0].speaker], "Sam");
            } else {
                assert_eq!(m.segments[0].text, "correction");
            }
        }
    }

    #[test]
    fn empty_accuracy_pass_preserves_published_transcript() {
        let (_dir, db) = fixture();
        store::add_segments(&db, "m", &[segment("original")]).unwrap();
        begin_accuracy(&db, "m", "accuracy-model", Some("en"), "").unwrap();
        enqueue(&db, "m", "system", "them", 0, 16_000, false).unwrap();
        let job = next(&db, "m").unwrap().unwrap();
        assert!(complete(&db, "m", job.id, &[]).unwrap());
        publish_accuracy(&db, "m").unwrap();
        assert!(!is_accuracy(&db, "m").unwrap());
        assert_eq!(store::get_meeting(&db, "m").unwrap().unwrap().segments[0].text, "original");
    }

    #[test]
    fn restart_fills_tail_and_gaps_without_repeating_completed_or_private_audio() {
        let (dir, db) = fixture();
        enqueue(&db, "m", "mic", "me", 16_000, 32_000, false).unwrap();
        let first = next(&db, "m").unwrap().unwrap();
        complete(&db, "m", first.id, &[segment("already saved")]).unwrap();
        exclusion(&db, "m", 2000, Some(3000)).unwrap();
        exclusion(&db, "m", 4000, None).unwrap(); // command still held at crash
        drop(db);
        let db = store::open_path(&dir.path().join("db")).unwrap();
        recover_channel(&db, "m", "mic", 80_000, None).unwrap();
        recover_channel(&db, "m", "mic", 80_000, None).unwrap();
        assert_eq!(statuses(&db).unwrap()[0].pending, 2);
        let j = next(&db, "m").unwrap().unwrap();
        assert_eq!((j.start, j.end), (0, 16_000));
        complete(&db, "m", j.id, &[]).unwrap(); // recognized silence is a completed job
        let j = next(&db, "m").unwrap().unwrap();
        assert_eq!((j.start, j.end), (48_000, 64_000));
        complete(&db, "m", j.id, &[segment("tail")]).unwrap();
        assert!(next(&db, "m").unwrap().is_none());
        assert_eq!(
            store::get_meeting(&db, "m")
                .unwrap()
                .unwrap()
                .segments
                .len(),
            2
        );
    }

    #[test]
    fn uncovered_ranges_skips_jobs_and_mic_exclusions_only() {
        let (_dir, db) = fixture();
        enqueue(&db, "m", "mic", "me", 16_000, 32_000, false).unwrap();
        exclusion(&db, "m", 2_500, Some(3_500)).unwrap(); // 40_000..56_000
        assert_eq!(
            uncovered_ranges(&db, "m", "mic", 80_000).unwrap(),
            vec![(0, 16_000), (32_000, 40_000), (56_000, 80_000)]
        );
        // Mic exclusions must not hide system audio.
        assert_eq!(
            uncovered_ranges(&db, "m", "system", 80_000).unwrap(),
            vec![(0, 80_000)]
        );
    }

    #[test]
    fn arbitrarily_long_backlog_is_split_into_bounded_disk_ranges() {
        let (_dir, db) = fixture();
        recover_channel(&db, "m", "system", MAX_SAMPLES * 1000 + 53, None).unwrap();
        assert_eq!(statuses(&db).unwrap()[0].pending, 1001);
        let mut cursor = 0;
        while let Some(job) = next(&db, "m").unwrap() {
            assert_eq!(job.start, cursor);
            assert!(job.end - job.start <= MAX_SAMPLES);
            cursor = job.end;
            complete(&db, "m", job.id, &[]).unwrap();
        }
        assert_eq!(cursor, MAX_SAMPLES * 1000 + 53);
    }

    /// A loud tone with silence over `quiet` (sample range).
    fn tone_with_gap(len: usize, quiet: std::ops::Range<usize>) -> Vec<f32> {
        (0..len)
            .map(|i| if quiet.contains(&i) { 0.0 } else { 0.5 * ((i as f32) * 0.07).sin() })
            .collect()
    }

    #[test]
    fn quietest_point_finds_the_pause() {
        let samples = tone_with_gap(48_000, 20_000..23_200);
        let at = quietest_point(&samples).unwrap();
        assert!((20_000 + CUT_WINDOW / 2..=23_200 - CUT_WINDOW / 2).contains(&at), "{at}");
        assert_eq!(quietest_point(&samples[..CUT_WINDOW - 1]), None);
    }

    #[test]
    fn split_range_uses_valid_cuts_and_stays_contiguous() {
        let ranges = split_range(100, 100 + MAX_SAMPLES * 3, |from, to| {
            assert_eq!(to - from, CUT_SEARCH_SAMPLES);
            Some(to - 8_000)
        });
        assert_eq!(ranges.len(), 4);
        assert_eq!(ranges[0], (100, 100 + MAX_SAMPLES - 8_000));
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
        assert!(ranges.iter().all(|(a, b)| a < b && b - a <= MAX_SAMPLES));
        assert_eq!(ranges.last().unwrap().1, 100 + MAX_SAMPLES * 3);
        // A cut outside the piece falls back to the fixed limit.
        let fixed = split_range(0, MAX_SAMPLES * 2, |_, to| Some(to + 1));
        assert_eq!(fixed, [(0, MAX_SAMPLES), (MAX_SAMPLES, MAX_SAMPLES * 2)]);
        assert!(split_range(5, 5, |_, _| None).is_empty());
    }

    #[test]
    fn recovery_splits_long_gaps_at_pauses_deterministically() {
        let (dir, db) = fixture();
        let wav = dir.path().join("system.wav");
        let total = 60 * 16_000;
        let pause = 360_000..363_200; // 22.5-22.7 s
        let mut writer = crate::audio_store::WavWriter::create(&wav).unwrap();
        writer.append(&tone_with_gap(total, pause.clone())).unwrap();
        writer.finish().unwrap();
        let jobs = |db: &Db| {
            let mut out = Vec::new();
            while let Some(job) = next(db, "m").unwrap() {
                out.push((job.start, job.end));
                complete(db, "m", job.id, &[]).unwrap();
            }
            out
        };
        recover_channel(&db, "m", "system", total as i64, Some(&wav)).unwrap();
        recover_channel(&db, "m", "system", total as i64, Some(&wav)).unwrap();
        let first = jobs(&db);
        assert!(pause.contains(&(first[0].1 as usize)), "{first:?}");
        assert_eq!(first[0].0, 0);
        for pair in first.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
        assert!(first.iter().all(|(a, b)| b - a <= MAX_SAMPLES));
        assert_eq!(first.last().unwrap().1, total as i64);

        let other = tempfile::tempdir().unwrap();
        let db2 = store::open_path(&other.path().join("db")).unwrap();
        store::create_meeting(
            &db2,
            &serde_json::from_value(json!({"id":"m","startedAt":"2026-01-01T00:00:00Z"})).unwrap(),
        )
        .unwrap();
        begin(&db2, "m", "test-model", None, "").unwrap();
        recover_channel(&db2, "m", "system", total as i64, Some(&wav)).unwrap();
        assert_eq!(jobs(&db2), first);
    }

    #[test]
    fn whisper_batches_short_turns_with_a_bound_and_commits_all_markers_atomically() {
        let (_dir, db) = fixture();
        for n in 0..20 {
            enqueue(&db, "m", "mic", "me", n * 32_000, (n + 1) * 32_000, false).unwrap();
        }
        let jobs = next_batch(&db, "m", true, 4800).unwrap();
        assert!(jobs.len() > 1);
        assert!(
            jobs.iter().map(|j| j.end - j.start).sum::<i64>() + (jobs.len() as i64 - 1) * 4800
                <= MAX_SAMPLES
        );
        assert_eq!(next_batch(&db, "m", false, 4800).unwrap().len(), 1);
        let ids: Vec<_> = jobs.iter().map(|j| j.id).collect();
        db.0.lock()
            .unwrap()
            .execute_batch(
                "CREATE TEMP TRIGGER fail_batch BEFORE INSERT ON segments
            BEGIN SELECT RAISE(ABORT,'storage interrupted'); END;",
            )
            .unwrap();
        assert!(complete_batch(&db, "m", &ids, &[segment("batch")]).is_err());
        assert_eq!(statuses(&db).unwrap()[0].pending, 20);
        db.0.lock()
            .unwrap()
            .execute_batch("DROP TRIGGER fail_batch")
            .unwrap();
        assert!(complete_batch(&db, "m", &ids, &[segment("batch")]).unwrap());
        assert!(!complete_batch(&db, "m", &ids, &[segment("duplicate")]).unwrap());
        assert_eq!(statuses(&db).unwrap()[0].pending, 20 - ids.len() as i64);
        assert_eq!(
            store::get_meeting(&db, "m")
                .unwrap()
                .unwrap()
                .segments
                .len(),
            1
        );
    }

    #[test]
    fn whisper_batch_breaks_across_long_silence_gap() {
        let (_dir, db) = fixture();
        // Turn 1: 0..2s, Turn 2: 3..5s (1s gap -> batch together), Turn 3: 10..12s (5s gap -> new batch).
        enqueue(&db, "m", "mic", "me", 0, 32_000, false).unwrap();
        enqueue(&db, "m", "mic", "me", 48_000, 80_000, false).unwrap();
        enqueue(&db, "m", "mic", "me", 160_000, 192_000, false).unwrap();

        let batch = next_batch(&db, "m", true, 4800).unwrap();
        assert_eq!(batch.len(), 2, "turns separated by 1s should batch, 5s gap must break");
        assert_eq!(batch[0].start, 0);
        assert_eq!(batch[1].start, 48_000);
    }

    #[test]
    fn pending_audio_cannot_replay_private_taps() {
        let (_dir, db) = fixture();
        enqueue(&db, "m", "mic", "me", 0, 16_000, false).unwrap();
        exclusion(&db, "m", 500, Some(750)).unwrap();
        exclusion(&db, "m", 900, None).unwrap();
        let mut samples = vec![0.5; 16_000];
        mask_private_audio(&db, "m", "mic", 0, &mut samples).unwrap();
        assert!(samples[..8000].iter().all(|s| *s == 0.5));
        assert!(samples[8000..12000].iter().all(|s| *s == 0.0));
        assert!(samples[12000..14400].iter().all(|s| *s == 0.5));
        assert!(samples[14400..].iter().all(|s| *s == 0.0));
        let mut remote = vec![0.5; 16_000];
        mask_private_audio(&db, "m", "system", 0, &mut remote).unwrap();
        assert!(remote.iter().all(|s| *s == 0.5));
    }

    #[test]
    fn pending_work_and_failures_survive_reopen_and_delete_cascades() {
        let (dir, db) = fixture();
        enqueue(&db, "m", "mic", "me", 0, 16_000, false).unwrap();
        saved(&db, "m", "mic", 16_000).unwrap();
        state(&db, "m", "error", "disk full after 1 second").unwrap();
        drop(db);
        let db = store::open_path(&dir.path().join("db")).unwrap();
        let status = statuses(&db).unwrap().remove(0);
        assert_eq!((status.pending, status.mic_samples), (1, 16_000));
        assert_eq!(status.error, "disk full after 1 second");
        store::delete_meeting(&db, "m").unwrap();
        assert!(statuses(&db).unwrap().is_empty());
        assert!(next(&db, "m").unwrap().is_none());
    }
}
