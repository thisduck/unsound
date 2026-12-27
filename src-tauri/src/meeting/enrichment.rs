//! Optional work never owns the transcription slot. Persist the next stage
//! together with readiness, so a restart cannot strand a finished transcript.
use super::*;
use rusqlite::OptionalExtension;

pub(super) fn ready(db: &Db, id: &str) -> Result<bool, String> {
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    let changed = tx
        .execute(
            "UPDATE meeting_work SET state='complete',error=''
        WHERE meeting_id=?1 AND state='finishing'
        AND NOT EXISTS(SELECT 1 FROM transcription_jobs WHERE meeting_id=?1 AND done=0)",
            [id],
        )
        .map_err(|e| e.to_string())?;
    if changed == 0 {
        return Ok(false);
    }
    tx.execute(
        "INSERT OR REPLACE INTO meeting_enrichment(meeting_id,stage) VALUES(?1,'speakers')",
        [id],
    )
    .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())?;
    Ok(true)
}

fn next(db: &Db) -> Result<Option<(String, String, i64)>, String> {
    db.0.lock().unwrap().query_row("SELECT e.meeting_id,e.stage,e.attempts FROM meeting_enrichment e JOIN meeting_work w USING(meeting_id) WHERE w.state='complete' ORDER BY e.rowid LIMIT 1",[],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))).optional().map_err(|e|e.to_string())
}

fn advance(db: &Db, id: &str, stage: &str, error: Option<&str>) -> Result<(), String> {
    let mut conn = db.0.lock().unwrap();
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    if let Some(error) = error {
        tx.execute("UPDATE meeting_work SET warning=trim(warning || ' ' || ?2) WHERE meeting_id=?1 AND state='complete'",[id,error]).map_err(|e|e.to_string())?;
    }
    if stage == "speakers" {
        tx.execute(
            "UPDATE meeting_enrichment SET stage='polish', attempts=0 WHERE meeting_id=?1",
            [id],
        )
    } else {
        tx.execute("DELETE FROM meeting_enrichment WHERE meeting_id=?1", [id])
    }
    .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())
}

fn identify(app: &AppHandle, id: &str) -> Result<(), String> {
    let db = app.state::<Db>();
    let emb = meeting_work::embedding_model(&db, id)?;
    let neural = models::downloaded_model_path(app, "diarize-sortformer").is_ok()
        || (models::downloaded_model_path(app, "diarize-segmentation").is_ok() && !emb.is_empty());
    if neural {
        let m = store::get_meeting(&db, id)?.ok_or("meeting deleted")?;
        if m.segments.iter().any(|s| s.source == "system")
            || m.segments
                .iter()
                .filter(|s| s.source == "mic")
                .map(|s| (s.end_ms - s.start_ms).max(0))
                .sum::<i64>()
                >= 20_000
        {
            redetect_speakers(app, id, &emb, None)?;
            crate::participants::name_speakers(app, id, true);
        }
    }
    Ok(())
}

fn run_one(app: &AppHandle, failed_live: &mut Option<String>) -> Result<(), String> {
    let db = app.state::<Db>();
    let st = app.state::<AppState>();
    let mut current = st.meeting.enriching.lock().unwrap();
    let task = next(&db)?;
    let (id, stage, attempts) = match task {
        Some(v) => v,
        None => {
            let Some(id) = active_meeting(app) else {
                return Ok(());
            };
            if failed_live.as_ref() == Some(&id) || !settings::load(app).meetings.polish_transcript
            {
                return Ok(());
            }
            (id, "live".into(), 0)
        }
    };
    let speakers = stage == "speakers";
    let recording = stage == "live";
    let label = if speakers {
        "Identifying speakers"
    } else {
        "Polishing transcript"
    };
    *current = Some((id.clone(), label.into()));
    drop(current);
    if !recording {
        db.0.lock()
            .unwrap()
            .execute(
                "UPDATE meeting_enrichment SET attempts=attempts+1 WHERE meeting_id=?1",
                [&id],
            )
            .map_err(|e| e.to_string())?;
    }
    let result = if attempts >= 2 {
        Err("interrupted twice".into())
    } else if speakers {
        identify(app, &id)
    } else {
        maybe_polish_meeting(app, &id, recording)
    };
    if recording && result.is_err() {
        // Defer another attempt until the durable final pass.
        *failed_live = Some(id.clone());
    }
    if !recording && (result.is_ok() || attempts >= 1) {
        let warning = result
            .err()
            .map(|e| format!("{label} failed. Transcript saved. {e}"));
        advance(&db, &id, &stage, warning.as_deref())?;
    }
    Ok(())
}

pub(super) fn start(app: AppHandle) {
    let mut failed_live = None;
    std::thread::spawn(move || loop {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_one(&app, &mut failed_live)
        }));
        if let Ok(Err(e)) = result {
            eprintln!("[meeting] enrichment: {e}");
        }
        let last = app
            .state::<AppState>()
            .meeting
            .enriching
            .lock()
            .unwrap()
            .take();
        if let Some((id, _)) = last {
            let _ = app.emit("meeting-work-changed", &id);
        }
        std::thread::sleep(Duration::from_secs(if is_recording(&app) { 5 } else { 1 }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_meeting_ready_before_optional_work_and_resumes_after_restart() {
        let dir = tempfile::tempdir().unwrap();
        let open = || store::open_path(&dir.path().join("test.db")).unwrap();
        let db = open();
        db.0.lock()
            .unwrap()
            .execute(
                "INSERT INTO meetings(id,started_at) VALUES('long','2026-12-22T20:03:13Z')",
                [],
            )
            .unwrap();
        meeting_work::begin(&db, "long", "test", None, "").unwrap();
        for i in 0..510 {
            meeting_work::enqueue(
                &db,
                "long",
                "mic",
                "me",
                i * 16_000,
                (i + 1) * 16_000,
                false,
            )
            .unwrap();
        }
        meeting_work::state(&db, "long", "finishing", "").unwrap();
        assert!(!ready(&db, "long").unwrap());
        db.0.lock()
            .unwrap()
            .execute("UPDATE transcription_jobs SET done=1", [])
            .unwrap();
        assert!(ready(&db, "long").unwrap());
        assert_eq!(next(&db).unwrap().unwrap().1, "speakers");
        advance(&db, "long", "speakers", None).unwrap();
        drop(db);
        let db = open();
        assert_eq!(next(&db).unwrap().unwrap().1, "polish");
        advance(&db, "long", "polish", Some("Polishing failed")).unwrap();
        assert!(next(&db).unwrap().is_none());
        assert_eq!(
            db.0.lock()
                .unwrap()
                .query_row("SELECT state||warning FROM meeting_work", [], |r| r
                    .get::<_, String>(0))
                .unwrap(),
            "completePolishing failed"
        );
    }
}
