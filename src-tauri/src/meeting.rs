//! Live capture writes checkpointed audio and durable transcription ranges.
//! Capture never waits for inference. A single supervised worker reads bounded
//! ranges from disk; a result and its completion marker commit atomically.
//! Startup requeues saved ranges that were still inside VAD when the app stopped.

mod enrichment;
use crate::audio_store::{self, WavWriter};
use crate::meeting_work;
use crate::store::{self, Db, Segment};
use crate::{agent, asr, audio, live_agreement, models, settings, speakers, stt, summary, AppState};
use sherpa_rs::silero_vad::{SileroVad, SileroVadConfig};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

/// How often the capture thread pulls new audio and lets the VADs emit
/// finished speech segments. 250 ms keeps live captions responsive while
/// staying well below audio-buffer wrap windows.
const POLL_MS: u64 = 250;
/// Speech padding added around each Silero VAD segment on the saved audio clock
/// so opening and closing syllables are not clipped.
const VAD_PRE_PAD_SAMPLES: i64 = 4_800; // 300 ms at 16 kHz
const VAD_POST_PAD_SAMPLES: i64 = 6_400; // 400 ms at 16 kHz
const RATE: i64 = audio::WHISPER_SAMPLE_RATE as i64;
/// Minimum in-progress audio before we bother emitting a partial (1s).
const PARTIAL_MIN_SAMPLES: usize = audio::WHISPER_SAMPLE_RATE as usize;
/// When behind, consecutive segments of one channel are transcribed together
/// up to this long — one Whisper encoder pass instead of several (its encoder
/// costs the same for 3 s of audio as for 30 s). See `asr::Engine::batches`.
const BATCH_MAX_SAMPLES: usize = 25 * audio::WHISPER_SAMPLE_RATE as usize;
/// After a bare "unsound", the next line within this long is the request.
const ARMED_MS: i64 = 12_000;

/// A unit of work for the transcription thread.
enum Job {
    /// The in-progress utterance, shown tentatively and not persisted.
    Partial {
        samples: Vec<f32>,
        /// Channel-clock sample of `samples[0]`.
        start: i64,
        /// Identifies the utterance (see `live_agreement`).
        utterance: i64,
        speaker: &'static str,
    },
    /// A request spoken while holding the command key.
    Command { samples: Vec<f32>, at_ms: i64 },
}

#[derive(Default)]
pub struct MeetingState {
    active: Mutex<Option<Handle>>,
    enriching: Mutex<Option<(String, String)>>,
    /// Whether a meeting is currently recording — drives the tray label.
    pub recording: Mutex<bool>,
    worker: Mutex<Option<Worker>>,
    faults: Mutex<HashMap<String, String>>,
    pub metrics: crate::meeting_metrics::Metrics,
    /// The live echo canceller as dictation/command taps see it.
    pub echo: Arc<crate::echo::Shared>,
}

struct Worker {
    id: String,
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<Instant>>,
    pending: i64,
    join: JoinHandle<()>,
}

#[derive(Default, Clone, Copy, Debug)]
struct CaptureOutcome {
    /// True when live Silero VAD processed every saved sample of the channel
    /// and flushed cleanly on stop — no uncovered speech remains on disk.
    mic_vad_complete: bool,
    sys_vad_complete: bool,
}

impl MeetingState {
    /// Reserve the recorder until capture has released the devices. The old
    /// transcriber may finish later, but must no longer change recording state.
    fn release_capture(&self, expected_id: Option<&str>) -> Option<(Handle, CaptureOutcome)> {
        let mut active = self.active.lock().unwrap();
        // A delayed click on an old indicator cannot stop the next meeting.
        if expected_id.is_some_and(|id| active.as_ref().is_none_or(|h| h.meeting_id != id)) {
            return None;
        }
        let mut handle = active.take()?;
        handle.stop.store(true, Ordering::Relaxed);
        let outcome = handle
            .capture
            .take()
            .and_then(|capture| capture.join().ok())
            .unwrap_or_default();
        *self.recording.lock().unwrap() = false;
        Some((handle, outcome))
    }
}

struct Handle {
    meeting_id: String,
    started: Instant,
    stop: Arc<AtomicBool>,
    capture: Option<JoinHandle<CaptureOutcome>>,
    rx: Option<mpsc::Receiver<Job>>,
    /// Outstanding jobs in the queue (throttles partials; "is it idle?").
    depth: Arc<AtomicI64>,
    tx: mpsc::SyncSender<Job>,
    /// Mic-timeline windows (ms) claimed by dictation or the command key,
    /// kept out of the transcript. `i64::MAX` end = still open.
    exclusions: Arc<Mutex<Vec<(i64, i64)>>>,
    /// The command key's tap on the mic: (tap id, start ms).
    command_tap: Option<(u64, i64)>,
}

/// Everything a meeting needs to start.
pub struct StartOptions {
    pub meeting_id: String,
    pub stt_model: String,
    pub language: Option<String>,
    /// Summary model for background note extraction (None: skip).
    pub llm_model: Option<String>,
    /// Speaker-embedding model for live speaker labels (None: default).
    pub embedding_model: Option<String>,
}

/// Validate models are present and start a meeting (used by the command layer).
pub fn start_with_options(app: &AppHandle, opts: StartOptions) -> Result<(), String> {
    #[cfg(feature = "automation")]
    if crate::meeting_fixture::valid_id(&opts.meeting_id)
        && opts.stt_model == format!("{}{}", crate::meeting_fixture::MODEL_PREFIX, opts.meeting_id)
    {
        return start(app, opts, PathBuf::new());
    }
    let vad_path = models::downloaded_model_path(app, "vad-silero")?;
    // Surface a missing speech model, or a language nothing downloaded can
    // transcribe, before recording; the engine itself is built on the
    // transcription thread (Moonshine is !Send).
    let mut opts = opts;
    models::downloaded_model_path(app, &opts.stt_model)?;
    let selection = asr::Selection::load(app, &opts.stt_model)?;
    if let Some(lang) = opts.language.as_deref() {
        if selection.route(asr::Heard::Known(lang)) == asr::Route::Refuse {
            return Err(asr::refusal(&selection.info, Some(lang)));
        }
    }
    opts.stt_model = selection.info.id;
    let id = opts.meeting_id.clone();
    start(app, opts, vad_path).map_err(|e| {
        if active_meeting(app).as_deref() != Some(&id) {
            fail(app, &id, &e);
        }
        e
    })
}

#[cfg(feature="automation")]
pub fn start_benchmark(app:&AppHandle,id:&str,model:&str)->Result<(),String> {
    if app.config().identifier!="com.unsound.e2e" || !crate::meeting_fixture::valid_id(id) {return Err("benchmark requires an isolated fixture".into());}
    crate::meeting_fixture::get(app,id).system_audio.store(true,Ordering::SeqCst);
    start(app,StartOptions{meeting_id:id.into(),stt_model:format!("e2e-real:{model}"),language:Some("en".into()),llm_model:None,embedding_model:Some(String::new())},PathBuf::new())
}

fn start(app: &AppHandle, opts: StartOptions, vad_path: PathBuf) -> Result<(), String> {
    let _permit = crate::updates::capture_permit()?;
    let st = app.state::<AppState>();
    let mut active = st.meeting.active.lock().unwrap();
    if active.is_some() {
        return Err("a meeting is already recording".into());
    }
    let s = settings::load(app);
    st.meeting.metrics.begin(&opts.meeting_id,false);

    let mic_file = audio_store::mic_path(app, &opts.meeting_id)?;
    let sys_file = audio_store::system_path(app, &opts.meeting_id)?;

    let emb_model = match opts.embedding_model.as_deref() {
        Some(explicit) => explicit.to_string(),
        None => models::resolve_embedding_model(app, &s.meetings.embedding_model),
    };
    meeting_work::begin(
        &app.state::<Db>(),
        &opts.meeting_id,
        &opts.stt_model,
        opts.language.as_deref(),
        &emb_model,
    )?;
    let mic_writer = WavWriter::create(&mic_file)?;
    let sys_writer = WavWriter::create(&sys_file)?;

    #[cfg(feature = "automation")]
    let fixture = if vad_path.as_os_str().is_empty() { Some(crate::meeting_fixture::get(app,&opts.meeting_id)) } else { None };
    #[cfg(feature = "automation")]
    let synthetic = fixture.is_some();
    #[cfg(not(feature = "automation"))]
    let synthetic = false;

    // The mic defines the meeting clock; system audio starts a moment later
    // and is offset onto it.
    if !synthetic {
        audio::start_recording(
            app.clone(),
            &st.audio,
            s.mic_device.clone(),
            audio::Owner::Meeting,
        )?;
    }
    let mic_started = Instant::now();
    #[cfg(target_os = "macos")]
    let sys_ok = if synthetic {
        #[cfg(feature = "automation")]
        { fixture.as_ref().is_some_and(|f|f.system_audio.load(Ordering::SeqCst)) }
        #[cfg(not(feature = "automation"))]
        { false }
    } else {
        match crate::syscapture::start(&st.sys) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("[meeting] system audio unavailable, mic only: {e}");
                let _ = app.emit(
                    "meeting-warning",
                    format!("System audio unavailable — recording your mic only ({e})."),
                );
                false
            }
        }
    };
    #[cfg(not(target_os = "macos"))]
    let sys_ok = false;
    let sys_offset = if synthetic {0} else {(mic_started.elapsed().as_millis() as i64 * RATE / 1000) as u64};

    let stop = Arc::new(AtomicBool::new(false));
    let depth = Arc::new(AtomicI64::new(0));
    let exclusions: Arc<Mutex<Vec<(i64, i64)>>> = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::sync_channel::<Job>(4);

    let capture = {
        let app = app.clone();
        let stop = stop.clone();
        let depth = depth.clone();
        let exclusions = exclusions.clone();
        let tx = tx.clone();
        let id = opts.meeting_id.clone();
        std::thread::spawn(move || {
            run_capture(
                app, id, vad_path, stop, tx, depth, exclusions, mic_writer, sys_writer, sys_ok,
                sys_offset,
                #[cfg(feature = "automation")]
                fixture,
            )
        })
    };
    // Background notes: detached; it exits on `stop` and the final summary
    // waits for any extraction in flight (LLM turn).
    if let Some(llm) = opts.llm_model.clone().filter(|m| !m.is_empty()) {
        if let Ok(model) = models::llm_model(app, &llm) {
            let app = app.clone();
            let stop = stop.clone();
            let depth = depth.clone();
            let meeting_id = opts.meeting_id.clone();
            std::thread::spawn(move || run_notes(app, meeting_id, model, stop, depth));
        }
    }
    // Who is on the call, from the call app's participant list (read only).
    if !synthetic {
        crate::roster::spawn(app.clone(), opts.meeting_id.clone(), stop.clone());
    }

    *active = Some(Handle {
        meeting_id: opts.meeting_id,
        started: mic_started,
        stop,
        capture: Some(capture),
        rx: Some(rx),
        depth,
        tx,
        exclusions,
        command_tap: None,
    });
    *st.meeting.recording.lock().unwrap() = true;
    drop(active);
    crate::meeting_indicator::refresh(app);
    crate::tray::refresh_menu(app);
    Ok(())
}

/// Release capture promptly. Durable work continues in the single background worker.
pub fn stop(app: &AppHandle) -> Result<Option<String>, String> {
    stop_if_current(app, None)
}

pub fn stop_if_current(app: &AppHandle, expected_id: Option<&str>) -> Result<Option<String>, String> {
    let started=Instant::now();
    let st = app.state::<AppState>();
    let Some((h, outcome)) = st.meeting.release_capture(expected_id) else {
        return Ok(None);
    };
    crate::meeting_indicator::refresh(app);
    crate::tray::refresh_menu(app);
    let id = h.meeting_id.clone();
    drop(h);
    let db = app.state::<Db>();
    if let Err(e) = store::set_meeting_ended(&db, &id, &crate::util::now_iso())
        .and_then(|_| recover_audio_with_vad(app, &id, outcome))
    {
        fail(
            app,
            &id,
            &format!("Recording stopped, but recovery could not finish: {e}"),
        );
    }
    st.meeting.metrics.stopped(&id,started.elapsed().as_millis() as u64);
    if !st.meeting.faults.lock().unwrap().contains_key(&id) {
        if let Err(e) = meeting_work::state(&db, &id, "finishing", "") {
            fail(app, &id, &e);
        }
    }
    Ok(Some(id))
}

pub fn statuses(app: &AppHandle) -> Result<Vec<meeting_work::Status>, String> {
    let mut rows = meeting_work::statuses(&app.state::<Db>())?;
    let st = app.state::<AppState>();
    let active_id = active_meeting(app);
    let current = st.meeting.enriching.lock().unwrap().clone();
    let db = app.state::<Db>();
    let faults = st.meeting.faults.lock().unwrap();
    for row in &mut rows {
        row.recording = active_id.as_deref() == Some(&row.meeting_id);
        if row.state == "complete" || row.recording {
            if let Some((_, label)) = current.as_ref().filter(|(id, _)| id == &row.meeting_id) {
                row.stage = label.clone();
            }
        } else if matches!(row.state.as_str(), "finishing" | "error") {
            row.stage = match (meeting_work::is_accuracy(&db, &row.meeting_id)?, row.state.as_str()) {
                (true, "error") => "Accuracy pass stopped. The previous transcript is available.",
                (true, _) => "Improving accuracy",
                (_, "error") => "Transcription stopped. Your audio is saved.",
                _ => "Transcribing",
            }.into();
        }
        if let Some(error) = faults.get(&row.meeting_id) {
            row.error = error.clone();
            row.state = "error".into();
        }
    }
    Ok(rows)
}

fn fail(app: &AppHandle, id: &str, error: &str) {
    app.state::<AppState>()
        .meeting
        .faults
        .lock()
        .unwrap()
        .insert(id.into(), error.into());
    let _ = meeting_work::state(&app.state::<Db>(), id, "error", error);
    let _ = app.emit("meeting-work-changed", id);
    eprintln!("[meeting {id}] {error}");
}

fn recover_audio(app: &AppHandle, id: &str) -> Result<(), String> {
    recover_audio_with_vad(app, id, CaptureOutcome::default())
}

fn recover_audio_with_vad(
    app: &AppHandle,
    id: &str,
    outcome: CaptureOutcome,
) -> Result<(), String> {
    let db = app.state::<Db>();
    let is_fixture = {
        #[cfg(feature = "automation")]
        {
            store::get_meeting(&db, id)?
                .is_some_and(|m| crate::meeting_fixture::for_model(app, &m.stt_model).is_some())
        }
        #[cfg(not(feature = "automation"))]
        {
            false
        }
    };
    let vad_path = if is_fixture {
        None
    } else {
        models::downloaded_model_path(app, "vad-silero").ok()
    };
    let mut total = 0;
    for (source, speaker, path, vad_complete) in [
        ("mic", "me", audio_store::mic_path(app, id)?, outcome.mic_vad_complete),
        ("system", "them", audio_store::system_path(app, id)?, outcome.sys_vad_complete),
    ] {
        audio_store::repair(&path)?;
        let samples = audio_store::sample_count(&path)?;
        total = total.max(samples);
        if meeting_work::scanned(&db, id, source, samples)? {
            continue;
        }
        if vad_complete {
            // Live Silero VAD already scanned and flushed every saved sample of
            // this channel; do not force-enqueue VAD-rejected silence gaps.
            meeting_work::saved(&db, id, source, samples)?;
        } else if samples > 0 {
            if let Some(vp) = vad_path.as_ref() {
                recover_channel_with_vad(&db, id, source, speaker, samples, &path, vp)?;
            } else {
                meeting_work::recover_channel(&db, id, source, samples, Some(&path))?;
            }
        } else {
            meeting_work::saved(&db, id, source, samples)?;
        }
        meeting_work::mark_scanned(&db, id, source, samples)?;
    }
    if let Some(m) = store::get_meeting(&db, id)? {
        if let Some(start) = crate::util::unix_ms_from_iso(&m.started_at) {
            let saved_end = start + total / 16;
            let old_end = m
                .ended_at
                .as_deref()
                .and_then(crate::util::unix_ms_from_iso)
                .unwrap_or(start);
            if saved_end > old_end {
                store::set_meeting_ended(
                    &db,
                    id,
                    &crate::util::iso_from_unix_ms(saved_end),
                )?;
            }
        }
    }
    Ok(())
}

pub fn pause(app: &AppHandle, id: &str) -> Result<(), String> {
    if active_meeting(app).as_deref() == Some(id) {
        return Err("Stop recording before pausing transcription.".into());
    }
    // The database gate prevents a late result from committing, even if its
    // native model cannot immediately honor cancellation.
    meeting_work::state(&app.state::<Db>(), id, "paused", "")?;
    if let Some(w) = app
        .state::<AppState>()
        .meeting
        .worker
        .lock()
        .unwrap()
        .as_ref()
        .filter(|w| w.id == id)
    {
        w.cancel.store(true, Ordering::Relaxed);
    }
    Ok(())
}

pub fn retry(app: &AppHandle, id: &str) -> Result<(), String> {
    if active_meeting(app).as_deref() == Some(id) {
        return Err("Stop recording before retrying transcription.".into());
    }
    let st = app.state::<AppState>();
    if st
        .meeting
        .worker
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|w| w.id == id && !w.join.is_finished())
    {
        return Err("The previous inference call is still stopping. If it remains stuck, restart the app; saved audio will remain available.".into());
    }
    recover_audio(app, id)?;
    if let Some(row) = statuses(app)?
        .into_iter()
        .find(|r| r.meeting_id == id && !r.error.is_empty())
    {
        meeting_work::warning(
            &app.state::<Db>(),
            id,
            &format!(
                "Earlier interruption: {} Recovery covers only audio saved on disk.",
                row.error
            ),
        )?;
    }
    meeting_work::state(&app.state::<Db>(), id, "finishing", "")?;
    st.meeting.faults.lock().unwrap().remove(id);
    Ok(())
}

fn stall_timeout(_app: &AppHandle, _id: &str) -> Duration {
    #[cfg(feature = "automation")]
    {
        crate::meeting_fixture::timeout(_app, _id)
    }
    #[cfg(not(feature = "automation"))]
    {
        Duration::from_secs(90)
    }
}

/// One meeting transcription worker for the app. A non-cooperative native call can
/// occupy this slot, but cannot spawn an unbounded number of replacement calls.
/// Capture and stop never join this worker.
pub fn start_recovery(app: AppHandle) {
    enrichment::start(app.clone());
    if let Ok(rows) = meeting_work::statuses(&app.state::<Db>()) {
        for row in rows.into_iter().filter(|r| r.state != "complete") {
            app.state::<AppState>().meeting.metrics.begin(&row.meeting_id,true);
            if let Err(e) = recover_audio(&app, &row.meeting_id) {
                fail(&app, &row.meeting_id, &e);
                continue;
            }
            if row.state == "recording" {
                let _ = meeting_work::warning(&app.state::<Db>(),&row.meeting_id,
                        "Recording was interrupted. Saved audio is being recovered; audio after the last save may be missing.");
                let _ = meeting_work::state(&app.state::<Db>(), &row.meeting_id, "finishing", "");
            }
        }
    }
    std::thread::spawn(move || {
        let mut retries = HashMap::new();
        loop {
            let st = app.state::<AppState>();
            let stopped = st
                .meeting
                .active
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|h| h.capture.as_ref().is_some_and(|t| t.is_finished()));
            if stopped {
                let _ = stop(&app);
            }
            let rows=meeting_work::statuses(&app.state::<Db>()).ok();
            if let Some(rows)=&rows {
                for row in rows.iter().filter(|r|r.state=="recording" || r.state=="finishing") {
                    st.meeting.metrics.backlog(&row.meeting_id,row.pending,row.pending_audio_ms);
                }
            }
            {
                let mut slot = st.meeting.worker.lock().unwrap();
                if slot.as_ref().is_some_and(|w| w.join.is_finished()) {
                    let worker = slot.take().unwrap();
                    if worker.join.join().is_err() {
                        fail(
                            &app,
                            &worker.id,
                            "Transcription crashed. Saved audio can be retried.",
                        );
                    }
                    // A worker may have queued the accuracy pass since this snapshot.
                    // Never publish from a pre-exit zero-pending count.
                    continue;
                }
                if let Some(w) = slot.as_mut() {
                    // The offline voice detector creates jobs before any can be decoded.
                    // A rising count here is real progress, just like a committed batch.
                    if let Some(row) = rows.as_ref().and_then(|rows| rows.iter().find(|r| r.meeting_id == w.id && r.state == "finishing")) {
                        if row.pending != w.pending {
                            w.pending = row.pending;
                            *w.progress.lock().unwrap() = Instant::now();
                        }
                    }
                    if !w.cancel.load(Ordering::Relaxed)
                        && w.progress.lock().unwrap().elapsed() > stall_timeout(&app, &w.id)
                    {
                        w.cancel.store(true, Ordering::Relaxed);
                        let pending = rows.as_ref().and_then(|rows| rows.iter().find(|r| r.meeting_id == w.id && r.state == "finishing" && r.pending > 0));
                        if pending.is_none_or(|r| retries.insert(w.id.clone(), r.pending) == Some(r.pending)) {
                            fail(&app,&w.id,"Transcription stopped making progress. Saved audio can be retried.");
                        }
                    }
                } else if let Some(mut rows) = rows {
                    rows.sort_by_key(|row| row.state != "recording");
                    for row in rows {
                        // If SQLite could not persist the error, the in-memory
                        // fault must still prevent an automatic retry loop.
                        if st.meeting.faults.lock().unwrap().contains_key(&row.meeting_id) { continue; }
                        if row.state != "recording" && row.state != "finishing" {
                            continue;
                        }
                        if row.state == "finishing" && row.pending == 0 {
                            let db = app.state::<Db>();
                            let result = meeting_work::publish_accuracy(&db, &row.meeting_id)
                                .and_then(|_| enrichment::ready(&db, &row.meeting_id));
                            if let Err(e) = &result {
                                fail(&app, &row.meeting_id, e);
                            }
                            if matches!(result, Ok(true)) {
                                retries.remove(&row.meeting_id);
                                st.meeting.metrics.complete(&row.meeting_id);
                                if !cfg!(feature = "automation") {
                                    agent::on_meeting_ended(&app, &row.meeting_id);
                                }
                                let _ = app.emit("meeting-work-changed", &row.meeting_id);
                            }
                            continue;
                        }
                        let id = row.meeting_id;
                        let (rx, depth) = {
                            let mut active = st.meeting.active.lock().unwrap();
                            if let Some(h) = active.as_mut().filter(|h| h.meeting_id == id) {
                                if let Some(rx) = h.rx.take() {
                                    (rx, h.depth.clone())
                                } else {
                                    // Only needed if a previous consumer exited while capture remained active.
                                    let (tx, rx) = mpsc::sync_channel(4);
                                    h.tx = tx;
                                    h.depth.store(0, Ordering::Relaxed);
                                    (rx, h.depth.clone())
                                }
                            } else {
                                let (_, rx) = mpsc::sync_channel(4);
                                (rx, Arc::new(AtomicI64::new(0)))
                            }
                        };
                        let cancel = Arc::new(AtomicBool::new(false));
                        let progress = Arc::new(Mutex::new(Instant::now()));
                        let (a, i, c, p) =
                            (app.clone(), id.clone(), cancel.clone(), progress.clone());
                        let join = std::thread::spawn(move || {
                            let result =
                                run_transcribe(a.clone(), i.clone(), rx, depth, c.clone(), p);
                            if let Err(e) = result {
                                if !c.load(Ordering::Relaxed) {
                                    fail(&a, &i, &e);
                                }
                            }
                        });
                        *slot = Some(Worker {
                            id,
                            cancel,
                            progress,
                            pending: row.pending,
                            join,
                        });
                        break;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    });
}

pub fn is_recording(app: &AppHandle) -> bool {
    *app.state::<AppState>().meeting.recording.lock().unwrap()
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordingStatus {
    pub meeting_id: String,
    pub elapsed_ms: u64,
}

/// Capture state, independent of the main webview and transcription backlog.
pub fn recording_status(app: &AppHandle) -> Option<RecordingStatus> {
    app.state::<AppState>().meeting.active.lock().unwrap().as_ref().map(|h| RecordingStatus {
        meeting_id: h.meeting_id.clone(),
        elapsed_ms: h.started.elapsed().as_millis() as u64,
    })
}

/// The id of the meeting being recorded, if any.
pub fn active_meeting(app: &AppHandle) -> Option<String> {
    app.state::<AppState>()
        .meeting
        .active
        .lock()
        .unwrap()
        .as_ref()
        .map(|h| h.meeting_id.clone())
}

/// True when nothing is waiting to be transcribed (also true with no meeting).
pub fn transcriber_idle(app: &AppHandle) -> bool {
    app.state::<AppState>()
        .meeting
        .active
        .lock()
        .unwrap()
        .as_ref()
        .is_none_or(|h| h.depth.load(Ordering::Relaxed) <= 0)
}

/// Where the meeting is now, in ms on its clock.
pub fn position_ms(app: &AppHandle) -> Option<i64> {
    audio::position_ms(&app.state::<AppState>().audio)
}

/// Keep `[start_ms, …)` of the mic out of the transcript (dictation, the
/// command key). Returns false when no meeting is recording.
pub fn exclude_from(app: &AppHandle, start_ms: i64) -> bool {
    let st = app.state::<AppState>();
    let active = st.meeting.active.lock().unwrap();
    let Some(h) = active.as_ref() else {
        return false;
    };
    if let Err(e) = meeting_work::exclusion(&app.state::<Db>(), &h.meeting_id, start_ms, None) {
        fail(
            app,
            &h.meeting_id,
            &format!("Could not save the dictation exclusion: {e}"),
        );
        h.stop.store(true, Ordering::Relaxed);
        return false;
    }
    h.exclusions.lock().unwrap().push((start_ms, i64::MAX));
    true
}

/// Close the exclusion window that started at `start_ms`.
pub fn exclude_until(app: &AppHandle, start_ms: i64, end_ms: i64) {
    let st = app.state::<AppState>();
    let active = st.meeting.active.lock().unwrap();
    if let Some(h) = active.as_ref() {
        if let Err(e) =
            meeting_work::exclusion(&app.state::<Db>(), &h.meeting_id, start_ms, Some(end_ms))
        {
            fail(
                app,
                &h.meeting_id,
                &format!("Could not save the dictation exclusion: {e}"),
            );
            h.stop.store(true, Ordering::Relaxed);
        }
        for w in h.exclusions.lock().unwrap().iter_mut() {
            if w.0 == start_ms && w.1 == i64::MAX {
                w.1 = end_ms;
            }
        }
    }
}

/// Command key pressed during a meeting: claim the mic from now on.
pub fn command_begin(app: &AppHandle) -> Result<(), String> {
    let st = app.state::<AppState>();
    let (tap, start) = audio::tap_begin(&st.audio)?;
    {
        let mut active = st.meeting.active.lock().unwrap();
        let Some(h) = active.as_mut() else {
            drop(active);
            let _ = audio::tap_end(&st.audio, tap);
            return Err("no meeting is recording".into());
        };
        h.command_tap = Some((tap, start));
    }
    exclude_from(app, start);
    Ok(())
}

/// Command key released: queue what was said as a request (ahead of any
/// transcription backlog).
pub fn command_end(app: &AppHandle) -> Result<(), String> {
    let st = app.state::<AppState>();
    let (tap, start, tx, depth) = {
        let mut active = st.meeting.active.lock().unwrap();
        let h = active.as_mut().ok_or("no meeting is recording")?;
        let (tap, start) = h.command_tap.take().ok_or("the command key wasn't held")?;
        (tap, start, h.tx.clone(), h.depth.clone())
    };
    let (samples, end) = audio::tap_end(&st.audio, tap)?;
    let samples = crate::echo::clean_meeting_tap(app, start, samples);
    exclude_until(app, start, end);
    if samples.len() < audio::WHISPER_SAMPLE_RATE as usize / 3 {
        return Err("that was too short to hear a request".into());
    }
    depth.fetch_add(1, Ordering::Relaxed);
    if samples.len() > BATCH_MAX_SAMPLES {
        depth.fetch_sub(1, Ordering::Relaxed);
        return Err("Keep spoken requests under 25 seconds.".into());
    }
    tx.try_send(Job::Command {
        samples,
        at_ms: end,
    })
    .map_err(|_| {
        depth.fetch_sub(1, Ordering::Relaxed);
        "Transcription is busy; try the request again later.".to_string()
    })
}

pub fn command_active(app: &AppHandle) -> bool {
    app.state::<AppState>()
        .meeting
        .active
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|h| h.command_tap.is_some())
}

fn make_vad(vad_path: &PathBuf) -> Option<SileroVad> {
    make_vad_with_silence(vad_path, 0.5)
}

pub(crate) fn make_vad_with_silence(vad_path: &PathBuf, min_silence_duration: f32) -> Option<SileroVad> {
    #[cfg(feature = "automation")]
    if vad_path.as_os_str().is_empty() {
        return None;
    }
    let config = SileroVadConfig {
        model: vad_path.to_string_lossy().to_string(),
        // Live capture ends a segment after 0.5s of silence; offline passes use
        // 1.0s so natural mid-sentence pauses stay intact. Ignore <0.25s blips;
        // cap a single segment at 20s so a long monologue is still fed in pieces.
        // Slightly lower threshold (0.42) paired with StreamNormalizer catches
        // quiet remote participants reliably.
        min_silence_duration,
        min_speech_duration: 0.25,
        max_speech_duration: 20.0,
        threshold: 0.42,
        sample_rate: audio::WHISPER_SAMPLE_RATE,
        window_size: 512,
        provider: None,
        num_threads: Some(1),
        debug: false,
    };
    match SileroVad::new(config, 30.0) {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("[meeting] failed to init VAD: {e}");
            None
        }
    }
}

// ---- capture thread (producer) ---------------------------------------------

/// One channel's VAD plus where its fed audio sits on the meeting clock.
struct Channel {
    vad: Option<SileroVad>,
    /// Gentle live loudness tracker so quiet voices trigger Silero VAD cleanly
    /// without mutating the saved WAV audio.
    normalizer: crate::audio_prep::StreamNormalizer,
    /// Audio since the last finalized segment (the in-progress utterance).
    pending: Vec<f32>,
    /// Meeting-clock sample index of the first sample fed to this VAD.
    offset: u64,
    /// End sample of the most recently enqueued VAD segment (prevents overlap
    /// when pre/post padding expands adjacent segments).
    last_enqueued_end: i64,
    speaker: &'static str,
    source: &'static str,
    fed: u64,
}

#[allow(clippy::too_many_arguments)]
fn run_capture(
    app: AppHandle,
    meeting_id: String,
    vad_path: PathBuf,
    stop: Arc<AtomicBool>,
    tx: mpsc::SyncSender<Job>,
    depth: Arc<AtomicI64>,
    exclusions: Arc<Mutex<Vec<(i64, i64)>>>,
    mut mic_writer: WavWriter,
    mut sys_writer: WavWriter,
    #[allow(unused_mut)] mut sys_ok: bool,
    sys_offset: u64,
    #[cfg(feature = "automation")] fixture: Option<Arc<crate::meeting_fixture::Fixture>>,
) -> CaptureOutcome {
    let st = app.state::<AppState>();
    let mut storage_failed = false;
    let mut mic = Channel {
        vad: make_vad(&vad_path),
        normalizer: crate::audio_prep::StreamNormalizer::new(),
        pending: Vec::new(),
        fed: 0,
        offset: 0,
        last_enqueued_end: 0,
        speaker: "me",
        source: "mic",
    };
    #[allow(unused_mut, unused_variables)]
    let mut sys = Channel {
        vad: make_vad(&vad_path),
        normalizer: crate::audio_prep::StreamNormalizer::new(),
        pending: Vec::new(),
        fed: 0,
        offset: sys_offset,
        last_enqueued_end: sys_offset as i64,
        speaker: "them",
        source: "system",
    };
    let mic_vad_complete = mic.vad.is_some();
    #[allow(unused_mut)]
    let mut sys_vad_complete = sys_ok && sys.vad.is_some();
    if mic.vad.is_none() || (sys_ok && sys.vad.is_none()) {
        let warning = "Live speech detection is unavailable. Audio is still being saved and will be transcribed after recording stops.";
        let _ = meeting_work::warning(&app.state::<Db>(), &meeting_id, warning);
        let _ = app.emit("meeting-warning", warning);
    }
    let mut mic_pos: u64 = 0;
    #[allow(unused_mut, unused_variables)]
    let mut sys_fed: u64 = 0;
    let mut last_status = Instant::now();
    // Speaker leak: the mic is cleaned against system audio before it is
    // saved or segmented, so live, recovered and re-run transcripts agree.
    let mut echo = crate::echo::MicCleaner::new(st.meeting.echo.clone());
    if sys_ok {
        echo.system_started(sys.offset);
    }

    loop {
        let mut waited = 0;
        while waited < POLL_MS / 50 && !stop.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(50));
            waited += 1;
        }
        #[cfg(feature = "automation")]
        let fixture_input = fixture.as_ref().map(|f| f.capture_input());
        #[cfg(feature = "automation")]
        if fixture_input.as_ref().is_some_and(|(disconnected, _, _)| *disconnected) {
            *st.audio.capture_error.lock().unwrap() = Some("injected audio disconnect".into());
        }
        if let Some(error) = st.audio.capture_error.lock().unwrap().take() {
            fail(&app,&meeting_id,&format!("Microphone capture was interrupted: {error}. Recording has stopped; saved audio is available for recovery."));
            stop.store(true, Ordering::Relaxed);
        }
        let stopping = stop.load(Ordering::Relaxed);

        // Mic: on the final pass, stopping the device also returns the tail
        // still inside the resampler.
        #[cfg(feature = "automation")]
        let (synthetic_audio,mut synthetic_system) = match fixture_input {
            Some((_,mic,system))=>(Some(mic),Some(system)),None=>(None,None)
        };
        #[cfg(not(feature = "automation"))]
        let mut synthetic_system:Option<Vec<f32>>=None;
        #[cfg(not(feature = "automation"))]
        let synthetic_audio: Option<Vec<f32>> = None;
        // System audio first: it is the echo reference for this mic chunk.
        #[cfg(target_os = "macos")]
        let new_sys = if !sys_ok {
            Vec::new()
        } else if let Some(samples)=synthetic_system.take() {samples} else if stopping {
            match crate::syscapture::stop(&st.sys) {
                Ok(_) => std::mem::take(&mut *st.sys.last.lock().unwrap()),
                Err(e) => {
                    fail(
                        &app,
                        &meeting_id,
                        &format!("System capture did not stop cleanly: {e}"),
                    );
                    Vec::new()
                }
            }
        } else {
            crate::syscapture::drain(&st.sys)
        };
        #[cfg(target_os = "macos")]
        echo.reference(sys.offset + sys_fed, &new_sys);
        let raw_mic = if let Some(samples) = synthetic_audio {
            samples
        } else if stopping {
            audio::stop_meeting_recording(&st.audio)
        } else {
            audio::drain_16k(&st.audio)
        };
        let new_mic = echo.process(&raw_mic, stopping);
        if !storage_failed {
            #[cfg(feature = "automation")]
            let writable = fixture.as_ref()
                .filter(|_| !new_mic.is_empty())
                .map(|f| f.check_save())
                .unwrap_or(Ok(()));
            #[cfg(not(feature = "automation"))]
            let writable: Result<(), String> = Ok(());
            let checkpoint_started=Instant::now();
            let save = writable
                .and_then(|_| mic_writer.append(&new_mic))
                .and_then(|_| mic_writer.checkpoint())
                .and_then(|n| {
                    meeting_work::saved(&app.state::<Db>(), &meeting_id, "mic", n as i64)
                });
            if !new_mic.is_empty() { st.meeting.metrics.checkpoint(&meeting_id,checkpoint_started.elapsed().as_millis() as u64); }
            if let Err(e) = save {
                fail(
                    &app,
                    &meeting_id,
                    &format!("Microphone audio stopped saving: {e}"),
                );
                storage_failed = true;
                stop.store(true, Ordering::Relaxed);
            }
        }
        mic_pos += new_mic.len() as u64;
        let excluded = exclusions.lock().unwrap().clone();
        if !storage_failed {
            #[cfg(feature = "automation")]
            if fixture.is_some() && !new_mic.is_empty() {
                // Deterministic speech boundaries replace VAD only for fixture audio.
                if let Err(e) = meeting_work::enqueue(
                    &app.state::<Db>(), &meeting_id, "mic", "me",
                    (mic_pos - new_mic.len() as u64) as i64, mic_pos as i64, false,
                ) {
                    fail(&app, &meeting_id, &e);
                    storage_failed = true;
                    stop.store(true, Ordering::Relaxed);
                }
            }
            if let Err(e) = handle_channel(
                &app.state::<Db>(),
                &meeting_id,
                &tx,
                &depth,
                &mut mic,
                new_mic,
                stopping,
                &excluded,
            ) {
                fail(
                    &app,
                    &meeting_id,
                    &format!("Transcription work stopped saving: {e}"),
                );
                storage_failed = true;
                stop.store(true, Ordering::Relaxed);
            }
        }

        #[cfg(target_os = "macos")]
        if sys_ok {
            if !storage_failed {
                let checkpoint_started=Instant::now();
                let save = sys_writer
                    .pad_to(sys.offset + sys_fed)
                    .and_then(|_| sys_writer.append(&new_sys))
                    .and_then(|_| sys_writer.checkpoint())
                    .and_then(|n| {
                        meeting_work::saved(&app.state::<Db>(), &meeting_id, "system", n as i64)
                    });
                if !new_sys.is_empty() {st.meeting.metrics.checkpoint(&meeting_id,checkpoint_started.elapsed().as_millis() as u64);}
                if let Err(e) = save {
                    fail(
                        &app,
                        &meeting_id,
                        &format!("System audio stopped saving: {e}"),
                    );
                    storage_failed = true;
                    stop.store(true, Ordering::Relaxed);
                }
            }
            sys_fed += new_sys.len() as u64;
            if !storage_failed {
                #[cfg(feature = "automation")]
                if fixture.is_some() && !new_sys.is_empty() {
                    if let Err(e)=meeting_work::enqueue(&app.state::<Db>(),&meeting_id,"system","them",(sys.offset+sys_fed-new_sys.len() as u64) as i64,(sys.offset+sys_fed) as i64,false) {
                        fail(&app,&meeting_id,&e);storage_failed=true;stop.store(true,Ordering::Relaxed);
                    }
                }
                if let Err(e) = handle_channel(
                    &app.state::<Db>(),
                    &meeting_id,
                    &tx,
                    &depth,
                    &mut sys,
                    new_sys,
                    stopping,
                    &[],
                ) {
                    fail(
                        &app,
                        &meeting_id,
                        &format!("Transcription work stopped saving: {e}"),
                    );
                    storage_failed = true;
                    stop.store(true, Ordering::Relaxed);
                }
            }

            // macOS can stop the stream on its own (display change, sleep):
            // restart it and carry on at the current point of the meeting.
            if let Some(err) = crate::syscapture::take_stop_error(&st.sys) {
                if !stopping {
                    // The previous VAD instance was replaced/stopped before flushing;
                    // let stop-time VAD recovery scan any unflushed tail.
                    sys_vad_complete = false;
                    let _ = crate::syscapture::stop(&st.sys);
                    match crate::syscapture::start(&st.sys) {
                        Ok(()) => {
                            let _ = app.emit(
                                "meeting-warning",
                                format!("System audio was interrupted ({err}) and has resumed."),
                            );
                            // "Now" includes mic audio the canceller still holds.
                            echo.system_lost();
                            sys = Channel {
                                vad: make_vad(&vad_path),
                                normalizer: crate::audio_prep::StreamNormalizer::new(),
                                pending: Vec::new(),
                                fed: 0,
                                offset: mic_pos + echo.held(),
                                last_enqueued_end: (mic_pos + echo.held()) as i64,
                                speaker: "them",
                                source: "system",
                            };
                            sys_fed = 0;
                            echo.system_started(sys.offset);
                        }
                        Err(e) => {
                            sys_ok = false;
                            echo.system_lost();
                            let _ = app.emit(
                                "meeting-warning",
                                format!("System audio stopped ({err}) and couldn't restart ({e}) — recording your mic only."),
                            );
                        }
                    }
                }
            }
        }

        if last_status.elapsed() >= Duration::from_secs(2) || stopping {
            last_status = Instant::now();
            let _ = app.emit(
                "meeting-status",
                serde_json::json!({
                    "positionMs": mic_pos as i64 * 1000 / RATE,
                    "pending": meeting_work::statuses(&app.state::<Db>()).ok().and_then(|rows| rows.into_iter().find(|r| r.meeting_id == meeting_id)).map(|r| r.pending).unwrap_or(0),
                    "systemAudio": sys_ok,
                }),
            );
        }
        if stopping {
            break;
        }
    }
    for (source, writer) in [("microphone", mic_writer), ("system", sys_writer)] {
        if let Err(e) = writer.finish() {
            fail(
                &app,
                &meeting_id,
                &format!("Could not finish saving {source} audio: {e}"),
            );
        }
    }
    // `tx` drops here; the handle's clone goes in `stop`, ending transcription.
    CaptureOutcome {
        mic_vad_complete: mic_vad_complete && !storage_failed,
        sys_vad_complete: sys_vad_complete && !storage_failed,
    }
}

/// Feed a channel's new audio to its VAD, push any finished segments, and —
/// when the transcriber is idle and we're mid-utterance — push a partial.
/// Mic segments mostly inside an exclusion window (dictation, command key)
/// are dropped.
fn handle_channel(
    db: &Db,
    meeting_id: &str,
    tx: &mpsc::SyncSender<Job>,
    depth: &Arc<AtomicI64>,
    ch: &mut Channel,
    new: Vec<f32>,
    stopping: bool,
    exclusions: &[(i64, i64)],
) -> Result<(), String> {
    let Some(vad) = ch.vad.as_mut() else {
        return Ok(());
    };
    if !new.is_empty() {
        ch.fed += new.len() as u64;
        let conditioned = ch.normalizer.process(&new);
        ch.pending.extend_from_slice(&conditioned);
        // Partials are disposable previews. Keep their memory bounded even
        // during long silence or uninterrupted speech; VAD owns final audio.
        let excess = ch.pending.len().saturating_sub(BATCH_MAX_SAMPLES);
        ch.pending.drain(..excess);
        vad.accept_waveform(conditioned);
    }
    if stopping {
        vad.flush();
    }

    let mut had_final = false;
    let max_end = (ch.offset + ch.fed) as i64;
    while !vad.is_empty() {
        let seg = vad.front();
        vad.pop();
        // seg.start indexes everything fed to this VAD; shift onto the clock
        // and pad 300ms before / 400ms after so opening & closing syllables
        // aren't clipped, without overlapping the previously enqueued range.
        let raw_start = ch.offset as i64 + seg.start as i64;
        let raw_end = raw_start + seg.samples.len() as i64;
        let start = (raw_start - VAD_PRE_PAD_SAMPLES)
            .max(ch.offset as i64)
            .max(ch.last_enqueued_end);
        let end = (raw_end + VAD_POST_PAD_SAMPLES).min(max_end).max(start);
        ch.last_enqueued_end = end;
        let base_ms = start * 1000 / RATE;
        let end_ms = end * 1000 / RATE;
        had_final = true;
        let dur = (end_ms - base_ms).max(1);
        let hidden: i64 = exclusions
            .iter()
            .map(|(a, b)| (end_ms.min(*b) - base_ms.max(*a)).max(0))
            .sum();
        meeting_work::enqueue(
            db,
            meeting_id,
            ch.source,
            ch.speaker,
            start,
            end,
            hidden * 2 >= dur,
        )?;
    }

    if had_final {
        ch.pending.clear();
        return Ok(());
    }

    // Only emit a partial when the transcriber is idle (keeps partials fresh
    // and never lets them pile up behind finals), we're clearly mid-utterance,
    // and nobody has claimed the mic.
    let claimed = exclusions.iter().any(|(_, b)| *b == i64::MAX);
    if depth.load(Ordering::Relaxed) == 0
        && ch.pending.len() >= PARTIAL_MIN_SAMPLES
        && vad.is_speech()
        && !claimed
    {
        let pending_start = (ch.offset + ch.fed) as i64 - ch.pending.len() as i64;
        // A final clears `pending` and moves `last_enqueued_end`, so the end
        // of the last final identifies the utterance in progress.
        enqueue_partial(tx, depth, &ch.pending, pending_start, ch.last_enqueued_end, ch.speaker);
    }
    Ok(())
}

fn enqueue_partial(
    tx: &mpsc::SyncSender<Job>,
    depth: &AtomicI64,
    samples: &[f32],
    start: i64,
    utterance: i64,
    speaker: &'static str,
) -> bool {
    if depth
        .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    let skip = samples.len().saturating_sub(BATCH_MAX_SAMPLES);
    if tx
        .try_send(Job::Partial {
            samples: samples[skip..].to_vec(),
            start: start + skip as i64,
            utterance,
            speaker,
        })
        .is_err()
    {
        depth.fetch_sub(1, Ordering::Relaxed);
        return false;
    }
    true
}

/// Keep the queue reservation throughout inference, including error unwinding.
fn complete_partial<T>(depth: &AtomicI64, infer: impl FnOnce() -> T) -> T {
    struct Completion<'a>(&'a AtomicI64);
    impl Drop for Completion<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let _completion = Completion(depth);
    infer()
}

// ---- transcription thread (consumer) ---------------------------------------

/// A finished segment waiting to be transcribed.
struct Piece {
    samples: Vec<f32>,
    base_ms: i64,
    speaker: &'static str,
    source: &'static str,
}

/// Live state the transcription thread keeps.
struct Live {
    meeting_id: String,
    language: Option<String>,
    /// On auto: detect the language once from the first speech, then lock it
    /// (auto-detect per segment costs Whisper a second encoder pass each time
    /// and can flip languages on short lines).
    detect_with: Option<Detector>,
    detect_buf: Vec<f32>,
    /// A detector existed: an unlocked language means "not sure (yet)".
    could_detect: bool,
    embedder: Option<speakers::IsolatedEmbedder>,
    tracker: speakers::SpeakerTracker,
    emb_model: String,
    named: std::collections::HashSet<usize>,
    dictionary: Vec<(String, String)>,
    wake_word: Option<String>,
    armed_until: Option<i64>,
    /// Trailing ~220 chars of recently committed transcript text, fed as
    /// rolling context to prompt-capable models (Whisper, Qwen3-ASR) so domain
    /// terms and ongoing sentences stay coherent across chunk boundaries.
    recent_context: String,
}

fn run_transcribe(
    app: AppHandle,
    meeting_id: String,
    rx: mpsc::Receiver<Job>,
    depth: Arc<AtomicI64>,
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<Instant>>,
) -> Result<(), String> {
    let model_started=Instant::now();
    let meeting =
        store::get_meeting(&app.state::<Db>(), &meeting_id)?.ok_or("meeting was deleted")?;
    let model_id = meeting.stt_model;
    let language = meeting.lang;
    let settings = settings::load(&app);
    let emb_model = meeting_work::embedding_model(&app.state::<Db>(), &meeting_id)?;
    // Dictionary plus the people on the call, refreshed as they appear.
    let mut people = crate::participants::Live::new(&settings);
    let recovering = active_meeting(&app).as_deref() != Some(&meeting_id);
    // Build the engine on this thread (Moonshine is !Send).
    let mut engine = asr::resolve(&app, &model_id)?;
    // Only models with some languages are routed (fixtures have no entry).
    let selection = asr::Selection::load(&app, &model_id).ok().filter(|s| s.is_limited());
    // Whisper hears what the selected model has no language for.
    let mut fallback = selection
        .as_ref()
        .and_then(|s| s.fallback.clone())
        .map(|(_, path)| asr::Engine::Whisper(path));
    let mut worker = crate::asr_worker::Worker::default();
    let mut detect_with = None;
    if language.is_none() {
        if let asr::Engine::Whisper(path) = &engine {
            detect_with = Some(Detector::Whisper(path.clone()));
        }
        if let Some(path) = selection.as_ref().and_then(|s| s.detector()) {
            detect_with = Some(Detector::Whisper(path.to_path_buf()));
        }
        if let (None, asr::Engine::Qwen3Asr(path)) = (&detect_with, &engine) {
            detect_with = Some(Detector::Qwen3Asr(path.clone()));
        }
    }
    let s = settings::load(&app);
    let db = app.state::<Db>();
    let voiceprints: Vec<speakers::Voiceprint> = store::voiceprints(&db, &emb_model)
        .unwrap_or_default()
        .into_iter()
        .map(|v| speakers::Voiceprint {
            name: v.name,
            embedding: speakers::decode(&v.embedding),
        })
        .collect();
    let embedder = if recovering {
        None
    } else {
        models::downloaded_model_path(&app, &emb_model)
            .and_then(|p| speakers::IsolatedEmbedder::new_with_cancel(&p, &cancel))
            .map_err(|e| eprintln!("[meeting] live speaker labels unavailable: {e}"))
            .ok()
    };
    // Each embedding model has its own tuned thresholds.
    let tracker = match embedder.as_ref() {
        Some(e) => speakers::SpeakerTracker::with_params(voiceprints, e.params()),
        None => speakers::SpeakerTracker::new(voiceprints),
    };
    let mut live = Live {
        meeting_id: meeting_id.clone(),
        language,
        could_detect: detect_with.is_some(),
        detect_with,
        detect_buf: Vec::new(),
        embedder,
        tracker,
        emb_model,
        named: Default::default(),
        dictionary: s
            .dictionary
            .iter()
            .filter(|e| !e.from.trim().is_empty() && !e.to.trim().is_empty())
            .map(|e| (e.from.trim().to_string(), e.to.trim().to_string()))
            .collect(),
        wake_word: (!recovering && s.assistant.enabled && s.assistant.listen_for_wake_word)
            .then(|| s.assistant.wake_word.trim().to_string())
            .filter(|w| !w.is_empty()),
        armed_until: None,
        recent_context: String::new(),
    };
    app.state::<AppState>().meeting.metrics.model_ready(&meeting_id,model_started.elapsed().as_millis() as u64);
    let mut prompt: Option<String> = people.prompt(&db, &meeting_id).map(Into::into);
    // Live preview state per channel ("me", "them").
    let mut previews: HashMap<&'static str, live_agreement::Agreement> = HashMap::new();

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        *progress.lock().unwrap() = Instant::now();
        let row = meeting_work::statuses(&db)?
            .into_iter()
            .find(|r| r.meeting_id == meeting_id);
        let Some(row) = row else { return Ok(()) };
        if row.state != "recording" && row.state != "finishing" {
            return Ok(());
        }
        // Yield offline inference at a durable boundary when a new call starts.
        if recovering && active_meeting(&app).is_some_and(|id| id != meeting_id) {
            return Ok(());
        }
        // At most four disposable previews/commands are in memory. Durable
        // final work is fetched in bounded batches, never as the whole backlog.
        if let Ok(job) = rx.try_recv() {
            match job {
                Job::Command { samples, at_ms } => {
                    let text = complete_partial(&depth, || {
                        let engine = pick_engine(&mut engine, &mut fallback, selection.as_ref(), &live)?;
                        worker.transcribe_preview(
                            engine,
                            &samples,
                            live.language.as_deref(),
                            prompt.as_deref(),
                            cancel.clone(),
                        )
                    })?;
                    let text = apply_dictionary(&text, &live.dictionary);
                    if !text.trim().is_empty()
                        && !cancel.load(Ordering::Relaxed)
                        && active_meeting(&app).as_deref() == Some(&meeting_id)
                    {
                        agent::on_request(
                            &app,
                            Some(meeting_id.clone()),
                            Some(at_ms),
                            &text,
                            "hotkey",
                        );
                    }
                }
                Job::Partial { samples, start, utterance, speaker } => {
                    let text = complete_partial(&depth, || {
                        let engine = pick_engine(&mut engine, &mut fallback, selection.as_ref(), &live)?;
                        if !engine.times_words() {
                            return worker.transcribe_preview(
                                engine,
                                &samples,
                                live.language.as_deref(),
                                prompt.as_deref(),
                                cancel.clone(),
                            );
                        }
                        let agreement = previews.entry(speaker).or_default();
                        let skip = ((agreement.begin(utterance, start) - start) as usize).min(samples.len());
                        let origin = start + skip as i64;
                        let heard = worker.preview_words( engine, &samples[skip..], cancel.clone())?
                            .into_iter()
                            .map(|w| live_agreement::TimedWord {
                                start: origin + w.start_ms * RATE / 1000,
                                end: origin + w.end_ms * RATE / 1000,
                                text: w.text,
                            })
                            .collect();
                        Ok(stt::sanitize_unscored(&agreement.update(heard)).trim().to_string())
                    })?;
                    if !cancel.load(Ordering::Relaxed) {
                        let _ = app.emit("meeting-partial",serde_json::json!({"meetingId":meeting_id,"speaker":speaker,"text":text}));
                    }
                }
            }
        }
        let batches = pick_engine(&mut engine, &mut fallback, selection.as_ref(), &live)?.batches();
        let jobs = meeting_work::next_batch(
            &db,
            &meeting_id,
            batches,
            asr::PIECE_GAP_SAMPLES as i64,
        )?;
        if !jobs.is_empty() {
            let queued_at=jobs.iter().map(|j|j.queued_at_ms).filter(|t|*t>0).min().unwrap_or(0);
            let audio_ms=jobs.iter().map(|j|(j.end-j.start) as u64/16).sum();
            let batch_started=Instant::now();
            let mut pieces = Vec::new();
            let mut ids = Vec::new();
            for job in jobs {
                let path = if job.source == "mic" {
                    audio_store::mic_path(&app, &meeting_id)?
                } else {
                    audio_store::system_path(&app, &meeting_id)?
                };
                let mut samples = audio_store::read_samples(&path, job.start, job.end)?;
                meeting_work::mask_private_audio(
                    &db,
                    &meeting_id,
                    &job.source,
                    job.start,
                    &mut samples,
                )?;
                let source = if job.source == "mic" { "mic" } else { "system" };
                let speaker = if job.speaker == "me" { "me" } else { "them" };
                pieces.push(Piece {
                    samples,
                    base_ms: job.start / 16,
                    speaker,
                    source,
                });
                ids.push(job.id);
            }
            prompt = people.prompt(&db, &meeting_id).map(Into::into);
            depth.fetch_add(1, Ordering::Relaxed);
            let committed=complete_partial(&depth, || {
                process_finals(
                    &app,
                    &mut worker,
                    &mut engine,
                    &mut fallback,
                    selection.as_ref(),
                    &mut live,
                    pieces,
                    prompt.as_deref(),
                    &ids,
                    cancel.clone(),
                )
            })?;
            if committed {
                app.state::<AppState>().meeting.metrics.batch(&meeting_id,batch_started.elapsed().as_millis() as u64,audio_ms,queued_at);
                people.after_batch(&app, &meeting_id);
            }
        } else if row.state == "finishing" {
            finish_speakers(&app, &mut live);
            if !recovering && !cancel.load(Ordering::Relaxed) {
                maybe_queue_accuracy_pass(&app, &meeting_id, &model_id, &live);
            }
            return Ok(()); // scheduler publishes completion on its next pass
        } else {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// The engine for the language as now known: the selected one, or Whisper
/// for speech the selected model has no language for (and, on auto, until
/// detection is sure).
fn pick_engine<'a>(
    engine: &'a mut asr::Engine,
    fallback: &'a mut Option<asr::Engine>,
    selection: Option<&asr::Selection>,
    live: &Live,
) -> Result<&'a mut asr::Engine, String> {
    let Some(selection) = selection else { return Ok(engine) };
    let heard = match live.language.as_deref() {
        Some(lang) => asr::Heard::Known(lang),
        None if live.could_detect => asr::Heard::Unsure,
        None => asr::Heard::Unknown,
    };
    match selection.route(heard) {
        asr::Route::Selected => Ok(engine),
        asr::Route::Fallback => fallback.as_mut().ok_or_else(|| "no Whisper model to fall back on".to_string()),
        asr::Route::Refuse => Err(asr::refusal(&selection.info, live.language.as_deref())),
    }
}

const RECENT_CONTEXT_MAX_CHARS: usize = 220;

/// Combine static attendee/glossary prompt with trailing committed transcript
/// context so prompt-capable models (Whisper, Qwen3-ASR) preserve domain terms
/// and ongoing sentences across chunk boundaries.
fn build_live_prompt(base_prompt: Option<&str>, recent_context: &str) -> Option<String> {
    let base = base_prompt.map(str::trim).filter(|s| !s.is_empty());
    let ctx = recent_context.trim();
    match (base, ctx.is_empty()) {
        (Some(b), true) => Some(b.to_string()),
        (None, false) => Some(ctx.to_string()),
        (Some(b), false) => Some(format!("{b}\n{ctx}")),
        (None, true) => None,
    }
}

/// Append newly committed segments to the rolling transcript context buffer,
/// keeping at most `RECENT_CONTEXT_MAX_CHARS` trimmed cleanly on a word boundary.
fn append_recent_context(buf: &mut String, segs: &[Segment]) {
    for seg in segs {
        let t = seg.text.trim();
        if t.is_empty() {
            continue;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(t);
    }
    let char_count = buf.chars().count();
    if char_count > RECENT_CONTEXT_MAX_CHARS {
        let drop_chars = char_count - RECENT_CONTEXT_MAX_CHARS;
        if let Some((byte_idx, _)) = buf.char_indices().nth(drop_chars) {
            let tail = &buf[byte_idx..];
            // Advance past any partial leading word so the decoder never sees a cut token.
            let clean = tail
                .find(char::is_whitespace)
                .map(|ws| tail[ws..].trim_start())
                .filter(|s| !s.is_empty())
                .unwrap_or(tail);
            *buf = clean.to_string();
        }
    }
}

/// Transcribe a batch of segments (one Whisper pass, or one Parakeet piece),
/// then label, correct, scan for the wake word, persist and emit each line.
#[allow(clippy::too_many_arguments)]
fn process_finals(
    app: &AppHandle,
    worker: &mut crate::asr_worker::Worker,
    engine: &mut asr::Engine,
    fallback: &mut Option<asr::Engine>,
    selection: Option<&asr::Selection>,
    live: &mut Live,
    batch: Vec<Piece>,
    prompt: Option<&str>,
    job_ids: &[i64],
    cancel: Arc<AtomicBool>,
) -> Result<bool, String> {
    maybe_lock_language(worker, cancel.clone(), live, &batch);
    let engine = pick_engine(engine, fallback, selection, live)?;
    let pieces: Vec<&[f32]> = batch.iter().map(|p| p.samples.as_slice()).collect();
    let effective_prompt = build_live_prompt(prompt, &live.recent_context);
    let parts = worker.transcribe_pieces(
        engine,
        &pieces,
        live.language.as_deref(),
        effective_prompt.as_deref(),
        cancel.clone(),
    )?;
    if cancel.load(Ordering::Relaxed) {
        return Ok(false);
    }

    // Speaker per piece (remote channel), from its voice.
    let labels: Vec<String> = batch
        .iter()
        .map(|p| {
            if p.source != "system" {
                return p.speaker.to_string();
            }
            let Some(embedder) = live.embedder.as_mut() else {
                return p.speaker.to_string();
            };
            let emb = embedder.try_embed_with_cancel(&p.samples, &cancel).unwrap_or_else(|err| {
                if !cancel.load(Ordering::Relaxed) {
                    eprintln!("[speakers] Live embedding failed: {err}");
                }
                None
            });
            let end_ms = p.base_ms + p.samples.len() as i64 * 1000 / RATE;
            let key = live.tracker.assign(emb.as_deref(), p.base_ms, end_ms);
            note_voice_name(app, live, key);
            format!("them:{key}")
        })
        .collect();

    let mut segs: Vec<Segment> = parts
        .into_iter()
        .map(|part| {
            let p = &batch[part.piece];
            let words: Vec<store::WordSpan> = part
                .words
                .into_iter()
                .map(|w| store::WordSpan {
                    start_ms: p.base_ms + w.start_ms,
                    end_ms: p.base_ms + w.end_ms,
                    text: apply_dictionary(&w.text, &live.dictionary),
                })
                .collect();
            Segment {
                id: 0,
                speaker: labels[part.piece].clone(),
                source: p.source.to_string(),
                start_ms: p.base_ms + part.start_ms,
                end_ms: p.base_ms + part.end_ms,
                text: apply_dictionary(&part.text, &live.dictionary),
                words,
            }
        })
        .collect();
    if cancel.load(Ordering::Relaxed) {
        return Ok(false);
    }
    crate::echo::guard::drop_leaked_lines(app, &live.meeting_id, &mut segs);
    let db = app.state::<Db>();
    let committed=meeting_work::complete_batch(&db, &live.meeting_id, job_ids, &segs)?;
    if committed {
        append_recent_context(&mut live.recent_context, &segs);
        if !meeting_work::is_accuracy(&db, &live.meeting_id)? {
            let _ = app.emit("meeting-segments",
                serde_json::json!({"meetingId":live.meeting_id,"segments":segs}));
        }
        // Only a newly committed live result may trigger the assistant. Replay
        // after restart must never repeat an external action.
        if active_meeting(app).as_deref() == Some(&live.meeting_id) {
            for s in &segs {
                if s.source == "mic" {
                    scan_wake(app, live, &s.text, s.end_ms);
                }
            }
        }
    }
    Ok(committed)
}

/// Handle the wake word in one of the user's lines. Returns the text to keep
/// in the transcript (the request itself is lifted out), or `None` to drop
/// the line entirely (it was all request).
fn scan_wake(app: &AppHandle, live: &mut Live, text: &str, end_ms: i64) -> Option<String> {
    let Some(wake) = live.wake_word.clone() else {
        return Some(text.to_string());
    };
    // The line right after a bare "unsound" is the request.
    if let Some(until) = live.armed_until.take() {
        if end_ms <= until && !text.trim().is_empty() {
            agent::on_request(
                app,
                Some(live.meeting_id.clone()),
                Some(end_ms),
                text,
                "wake",
            );
            return None;
        }
    }
    let Some(hit) = agent::detect_wake(text, &wake) else {
        return Some(text.to_string());
    };
    if hit.request.split_whitespace().count() >= 2 {
        agent::on_request(
            app,
            Some(live.meeting_id.clone()),
            Some(end_ms),
            &hit.request,
            "wake",
        );
    } else {
        live.armed_until = Some(end_ms + ARMED_MS);
        crate::overlay_toast(app, "Listening…");
    }
    Some(hit.before)
}

/// What detects an auto meeting's language.
enum Detector {
    /// The selected Whisper model, or the fallback of a model with only some
    /// languages.
    Whisper(PathBuf),
    /// Qwen3-ASR itself, when no Whisper is downloaded. Left on auto for every
    /// line it can switch language between lines on accented speech.
    Qwen3Asr(PathBuf),
}

fn maybe_lock_language(worker: &mut crate::asr_worker::Worker, cancel: Arc<AtomicBool>, live: &mut Live, batch: &[Piece]) {
    let Some(detector) = live.detect_with.as_ref() else {
        return;
    };
    for p in batch {
        live.detect_buf.extend_from_slice(&p.samples);
    }
    // Enough speech to judge (a few seconds); give up after ~40 s of it.
    if live.detect_buf.len() < 6 * audio::WHISPER_SAMPLE_RATE as usize {
        return;
    }
    let heard = match detector {
        Detector::Whisper(path) => worker.detect_language(path, false, &live.detect_buf, cancel),
        Detector::Qwen3Asr(path) => worker.detect_language(path, true, &live.detect_buf, cancel),
    };
    match heard {
        Ok(Some(lang)) => {
            eprintln!("[meeting] language locked to {lang}");
            live.language = Some(lang);
            live.detect_with = None;
            live.detect_buf = Vec::new();
        }
        Ok(None) if live.detect_buf.len() < 40 * audio::WHISPER_SAMPLE_RATE as usize => {}
        _ => {
            live.detect_with = None;
            live.detect_buf = Vec::new();
        }
    }
}

/// A live cluster matched a remembered voice: name it for this meeting.
fn note_voice_name(app: &AppHandle, live: &mut Live, key: usize) {
    if live.named.contains(&key) {
        return;
    }
    if let Some(name) = live.tracker.cluster_name(key) {
        live.named.insert(key);
        let speaker = format!("them:{key}");
        let db = app.state::<Db>();
        // A voice match replaces only a roster guess, never your own name.
        use crate::participants::{SOURCE_ROSTER, SOURCE_VOICE};
        if store::set_speaker_name_auto(&db, &live.meeting_id, &speaker, &name, SOURCE_VOICE, &[SOURCE_ROSTER])
            .unwrap_or(false)
        {
            let _ = app.emit(
                "meeting-speaker-named",
                serde_json::json!({ "meetingId": live.meeting_id, "speaker": speaker, "name": name }),
            );
        }
    }
}

/// Consolidate incremental labels before handing off optional neural refinement.
fn finish_speakers(app: &AppHandle, live: &mut Live) {
    let db = app.state::<Db>();
    if live.embedder.is_none() {
        return;
    }
    let remap = live.tracker.consolidate();
    if !remap.is_empty() {
        let pairs: Vec<(String, String)> = remap
            .iter()
            .map(|(a, b)| (format!("them:{a}"), format!("them:{b}")))
            .collect();
        let _ = store::remap_speakers(&db, &live.meeting_id, &pairs);
    }
    let rows: Vec<store::SpeakerCentroid> = live
        .tracker
        .centroids()
        .into_iter()
        .map(|(k, c, n, ms)| {
            (
                format!("them:{k}"),
                live.emb_model.clone(),
                speakers::encode(&c),
                n as i64,
                ms,
            )
        })
        .collect();
    let _ = store::set_meeting_speakers(&db, &live.meeting_id, &rows);
    // Clusters are final now: re-derive names from the call's roster.
    crate::participants::name_speakers(app, &live.meeting_id, true);
}

/// Optional local transcript polish pass when enabled in
/// Meeting Settings. Never sends meeting audio/transcript to a cloud provider.
fn maybe_polish_meeting(app: &AppHandle, meeting_id: &str, recording: bool) -> Result<(), String> {
    let s = settings::load(app);
    if !s.meetings.polish_transcript {
        return Ok(());
    }
    let all = models::all_models(app)?;
    let chosen_id = if !s.meetings.summary_model.is_empty() {
        all.iter()
            .find(|m| m.id == s.meetings.summary_model && m.downloaded && m.provider.is_none())
            .map(|m| m.id.clone())
    } else {
        None
    }
    .or_else(|| {
        all.iter()
            .find(|m| m.kind == models::ModelKind::Llm && m.downloaded && m.provider.is_none() && m.recommended)
            .or_else(|| all.iter().find(|m| m.kind == models::ModelKind::Llm && m.downloaded && m.provider.is_none()))
            .map(|m| m.id.clone())
    });
    let Some(id) = chosen_id else {
        return Ok(());
    };
    let Ok(model) = models::llm_model(app, &id) else {
        return Ok(());
    };
    use crate::transcript_polish::Mode;
    let mode = if recording { Mode::Live } else { Mode::Final };
    crate::transcript_polish::polish_meeting(app, meeting_id, &model, mode, |batch| {
        if recording && active_meeting(app).as_deref() != Some(meeting_id) {
            return false;
        }
        let st = app.state::<AppState>();
        *st.meeting.enriching.lock().unwrap() = Some((meeting_id.into(), format!("Polishing transcript · batch {batch}")));
        true
    }).map(|_| ())
}

/// Apply the user's learned corrections ("pria" → "Priya") to meeting text:
/// whole words, case-insensitive.
pub(crate) fn apply_dictionary(text: &str, dict: &[(String, String)]) -> String {
    let mut out = text.to_string();
    for (from, to) in dict {
        out = store::replace_words(&out, from, to);
    }
    out
}

// ---- notes thread -----------------------------------------------------------

/// Extract each five-minute stretch soon after it completes, in the gaps
/// between transcription work, so the final summary has little left to do.
fn run_notes(
    app: AppHandle,
    meeting_id: String,
    model: crate::llm::Model,
    stop: Arc<AtomicBool>,
    depth: Arc<AtomicI64>,
) {
    let mut next_check = Instant::now() + Duration::from_secs(60);
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(500));
        if Instant::now() < next_check
            || depth.load(Ordering::Relaxed) > 0
            || meeting_work::next(&app.state::<Db>(), &meeting_id)
                .ok()
                .flatten()
                .is_some()
        {
            continue;
        }
        next_check = Instant::now() + Duration::from_secs(30);
        let Some(pos) = position_ms(&app) else {
            continue;
        };
        if pos < summary::CHUNK_MS {
            continue;
        }
        if let Err(e) = summary::ensure_chunks(&app, &meeting_id, &model, Some(pos)) {
            eprintln!("[meeting] background notes failed: {e}");
            next_check = Instant::now() + Duration::from_secs(120);
        }
    }
}

// ---- after the meeting --------------------------------------------------------

/// Re-detect speakers for a finished meeting from its saved audio (optionally
/// with a known count), relabel the transcript, and refresh stored voice
/// centroids. Supports both remote calls (system channel) and in-person
/// meetings (mic-only fallback), preferring neural frame-level diarization
/// (Sortformer or Pyannote) whenever installed.
pub fn redetect_speakers(
    app: &AppHandle,
    meeting_id: &str,
    emb_model: &str,
    num_speakers: Option<usize>,
) -> Result<(), String> {
    let db = app.state::<Db>();
    let meeting = store::get_meeting(&db, meeting_id)?.ok_or("meeting not found")?;
    let sys_path = audio_store::system_path(app, meeting_id)?;
    let mic_path = audio_store::mic_path(app, meeting_id)?;
    let has_sys_segs = meeting.segments.iter().any(|s| s.source == "system");
    let has_mic_segs = meeting.segments.iter().any(|s| s.source == "mic");

    // Pick system channel for remote calls; fall back to mic channel for
    // in-person meetings where no system audio was captured.
    let (target_source, path) = if has_sys_segs && sys_path.exists() {
        ("system", sys_path)
    } else if has_mic_segs && mic_path.exists() {
        ("mic", mic_path)
    } else {
        return Err("no saved audio was found for this meeting".into());
    };

    let target_segs: Vec<&Segment> = meeting
        .segments
        .iter()
        .filter(|s| s.source == target_source)
        .collect();
    if target_segs.is_empty() {
        return Ok(());
    }
    let spans: Vec<(i64, i64)> = target_segs.iter().map(|s| (s.start_ms, s.end_ms)).collect();
    let emb_id_owned = models::resolve_embedding_model(app, emb_model);
    let emb_id = emb_id_owned.as_str();
    let voiceprints: Vec<speakers::Voiceprint> = store::voiceprints(&db, emb_id)?
        .into_iter()
        .map(|v| speakers::Voiceprint {
            name: v.name,
            embedding: speakers::decode(&v.embedding),
        })
        .collect();
    let emb_path = models::downloaded_model_path(app, emb_id).ok();
    let sortformer_path = models::downloaded_model_path(app, "diarize-sortformer").ok();
    let pyannote_path = models::downloaded_model_path(app, "diarize-segmentation").ok();

    let total_samples = audio_store::sample_count(&path)?;
    let total_ms = total_samples * 1000 / RATE;

    let mut worker = crate::asr_worker::Worker::default();
    let mut neural_turns = None;

    // Tier 1: NVIDIA Sortformer v2.1 GGUF (GPU neural frame diarizer, up to 4 speakers).
    if let Some(sf_path) = sortformer_path.filter(|_| num_speakers.is_none_or(|n| n <= 4) && total_ms > 0) {
        match worker.speakers(&sf_path, &path, total_ms, None, emb_path.as_deref(), num_speakers) {
            Ok(turns) if !turns.is_empty() => {
                eprintln!("[speakers] Sortformer found {} turns on {target_source}", turns.len());
                neural_turns = Some(turns);
            }
            Ok(_) => {}
            Err(e) => eprintln!("[speakers] Sortformer failed, falling back: {e}"),
        }
    }

    // Tier 2: Offline Pyannote Segmentation 3.0 + embedding model (arbitrary speaker count).
    if neural_turns.is_none() {
        if let (Some(seg_p), Some(ep)) = (pyannote_path.as_deref(), emb_path.as_deref()) {
            if total_ms > 0 {
                match worker.speakers(seg_p, &path, total_ms, Some(ep), Some(ep), num_speakers) {
                    Ok(turns) if !turns.is_empty() => {
                        eprintln!("[speakers] Pyannote found {} turns on {target_source}", turns.len());
                        neural_turns = Some(turns);
                    }
                    Ok(_) => {}
                    Err(e) => eprintln!("[speakers] Pyannote failed, falling back: {e}"),
                }
            }
        }
    }

    drop(worker);
    let centroids = if let Some(turns) = neural_turns {
        let mut relabels: Vec<(i64, String)> = Vec::new();
        let mut splits: Vec<(i64, &str, Vec<Segment>)> = Vec::new();
        let mut centroid_keys: Vec<Option<usize>> = Vec::new();
        let mut centroid_spans: Vec<(i64, i64)> = Vec::new();

        for seg in &target_segs {
            match speakers::align_or_split_segment(seg, &turns) {
                speakers::SegmentSplit::Single(Some(k)) => {
                    relabels.push((seg.id, format!("them:{k}")));
                    centroid_keys.push(Some(k));
                    centroid_spans.push((seg.start_ms, seg.end_ms));
                }
                speakers::SegmentSplit::Single(None) => {}
                speakers::SegmentSplit::Split(parts) => {
                    let mut replacements = Vec::with_capacity(parts.len());
                    for (k, start_ms, end_ms, text, words) in parts {
                        centroid_keys.push(Some(k));
                        centroid_spans.push((start_ms, end_ms));
                        replacements.push(Segment {
                            id: 0,
                            speaker: format!("them:{k}"),
                            source: seg.source.clone(),
                            start_ms,
                            end_ms,
                            text,
                            words,
                        });
                    }
                    splits.push((seg.id, &seg.text, replacements));
                }
            }
        }
        store::apply_speaker_splits(&db, meeting_id, &relabels, &splits)?;
        if let Some(ep) = emb_path.as_deref() {
            speakers::IsolatedEmbedder::new(ep)
                .and_then(|mut emb| {
                    speakers::collect_span_centroids(&centroid_keys, &centroid_spans, |start, end| {
                        let end = end.min(total_ms);
                        let start = start.max(0);
                        let middle = start + (end - start).saturating_sub(speakers::MAX_EMBED_MS).max(0) / 2;
                        let pcm = audio_store::read_range(&path, middle, end.min(middle + speakers::MAX_EMBED_MS))?;
                        emb.try_embed(&crate::audio_prep::condition_speech(&pcm))
                    })
                })
                .unwrap_or_else(|err| {
                    eprintln!("[speakers] Could not compute centroids: {err}");
                    Vec::new()
                })
        } else {
            Vec::new()
        }
    } else {
        // Tier 3: Per-segment embedding clustering (conditioned speech).
        let ep = emb_path.ok_or("Download a speaker model in Settings › Models first.")?;
        let mut embedder = speakers::IsolatedEmbedder::new(&ep)?;
        let mut embeddings = Vec::with_capacity(spans.len());
        for &(start, end) in &spans {
            // The embedder needs at most ten seconds. Keep long recordings on disk.
            let end = end.min(start + 10_000);
            let pcm = audio_store::read_samples(&path, start * 16, end * 16)?;
            let conditioned = crate::audio_prep::condition_speech(&pcm);
            embeddings.push(embedder.try_embed(&conditioned)?);
        }
        let (keys, centroids) = speakers::cluster_embeddings_with(
            &embeddings,
            &spans,
            num_speakers,
            &voiceprints,
            embedder.params(),
        );
        let updates: Vec<(i64, String)> = target_segs
            .iter()
            .zip(&keys)
            .filter_map(|(s, k)| k.map(|k| (s.id, format!("them:{k}"))))
            .collect();
        store::update_segment_speakers(&db, &updates)?;
        centroids
    };
    // Old names referred to old clusters; keep only names matched by voice.
    for sp in meeting
        .speaker_names
        .keys()
        .filter(|k| k.starts_with("them"))
    {
        let _ = store::set_speaker_name(&db, meeting_id, sp, "");
    }
    let rows: Vec<store::SpeakerCentroid> = centroids
        .iter()
        .map(|(k, c, n, ms)| {
            (
                format!("them:{k}"),
                emb_id.to_string(),
                speakers::encode(c),
                *n as i64,
                *ms,
            )
        })
        .collect();
    store::set_meeting_speakers(&db, meeting_id, &rows)?;
    for (k, c, _, _) in &centroids {
        if let Some(name) = speakers::match_voiceprint(c, &voiceprints) {
            let _ = store::set_speaker_name_auto(&db, meeting_id, &format!("them:{k}"), &name, crate::participants::SOURCE_VOICE, &[]);
        }
    }
    let _ = crate::participants::apply(&db, meeting_id, true);
    Ok(())
}

/// Remember a named speaker's voice (from this meeting's centroid), so future
/// meetings label them automatically. False when no voice was captured.
pub fn remember_voice(
    app: &AppHandle,
    meeting_id: &str,
    speaker: &str,
    name: &str,
) -> Result<bool, String> {
    let db = app.state::<Db>();
    let row = store::meeting_speaker(&db, meeting_id, speaker)?;
    let (_, model, emb, segs, speech_ms) = match row {
        Some(row) => row,
        None if speaker.starts_with("manual:") => {
            // Rebuild from the corrected utterances, never from the old mixed cluster.
            let m=store::get_meeting(&db,meeting_id)?.ok_or("meeting not found")?;
            let raw_model=meeting_work::embedding_model(&db,meeting_id).unwrap_or_else(|_|settings::load(app).meetings.embedding_model);
            let model=models::resolve_embedding_model(app,&raw_model);
            let mut embedder=speakers::IsolatedEmbedder::new(&models::downloaded_model_path(app,&model)?)?;
            let mut centroid=Vec::new(); let mut count=0; let mut speech=0;
            for s in m.segments.iter().filter(|s|s.speaker==speaker && s.end_ms-s.start_ms>=2000).take(15) {
                let end=s.end_ms.min(s.start_ms+10_000);
                let path=if s.source=="mic" { audio_store::mic_path(app,meeting_id)? } else { audio_store::system_path(app,meeting_id)? };
                let pcm=audio_store::read_samples(&path,s.start_ms*16,end*16)?;
                if let Some(embedding)=embedder.try_embed(&pcm)? {
                    centroid=speakers::blend_weighted(&centroid,count,&embedding,1);
                    count+=1; speech+=end-s.start_ms;
                }
            }
            (speaker.to_string(),model,speakers::encode(&centroid),count as i64,speech)
        }
        None => return Ok(false),
    };
    if segs<2 || speech_ms<6000 { return Ok(false); }
    let new = speakers::decode(&emb);
    if new.is_empty() || new.iter().any(|x|!x.is_finite()) { return Ok(false); }
    let existing = store::voiceprints(&db, &model)?.into_iter().find(|v| v.name.eq_ignore_ascii_case(name));
    let (embedding, samples) = match existing {
        Some(v) => {
            let old=speakers::decode(&v.embedding);
            let similarity=speakers::cosine(&old,&new);
            // Re-saving an unchanged name must not give one meeting more weight.
            if similarity>0.9999 { return Ok(true); }
            if old.len()!=new.len() || similarity<0.55 {
                return Err("Name saved, but this voice differs from the remembered voice. Forget the old voice in settings before replacing it.".into());
            }
            (speakers::blend_weighted(&old,v.samples.max(1) as u32,&new,segs as u32),v.samples+segs)
        }
        None => (new,segs),
    };
    store::save_voiceprint(
        &db,
        &store::VoiceprintRow {
            name: name.to_string(),
            model,
            embedding: speakers::encode(&embedding),
            samples,
        },
    )?;
    Ok(true)
}

/// Minimum uncovered gap worth feeding through Silero VAD (250 ms — matches
/// `min_speech_duration` so tiny slivers between padded live VAD turns are skipped).
const MIN_RECOVERY_GAP_SAMPLES: i64 = 4_000;

/// Run Silero VAD over `[gap_start, gap_end)` of `wav_path` in bounded 30-second
/// slices, enqueueing only detected speech segments (padded and clamped to the gap).
/// Returns `Ok(None)` if Silero VAD could not be initialized.
fn enqueue_wav_range_with_vad(
    db: &Db,
    meeting_id: &str,
    source: &str,
    speaker: &str,
    wav_path: &std::path::Path,
    gap_start: i64,
    gap_end: i64,
    vad_path: &PathBuf,
    min_silence_duration: f32,
) -> Result<Option<usize>, String> {
    if gap_end - gap_start < MIN_RECOVERY_GAP_SAMPLES {
        return Ok(Some(0));
    }
    let Some(mut vad) = make_vad_with_silence(vad_path, min_silence_duration) else {
        return Ok(None);
    };
    let mut norm = crate::audio_prep::StreamNormalizer::new();
    let mut last_end = gap_start;
    let mut enqueued = 0usize;
    const SLICE_SAMPLES: i64 = meeting_work::MAX_SAMPLES;
    const FEED_CHUNK_SAMPLES: usize = (RATE / 4) as usize; // 250 ms, matching live capture
    let mut cur = gap_start;
    while cur < gap_end {
        let next = (cur + SLICE_SAMPLES).min(gap_end);
        let slice = audio_store::read_samples(wav_path, cur, next)?;
        for chunk in slice.chunks(FEED_CHUNK_SAMPLES) {
            vad.accept_waveform(norm.process(chunk));
            while !vad.is_empty() {
                let seg = vad.front();
                vad.pop();
                let raw_start = gap_start + seg.start as i64;
                let raw_end = raw_start + seg.samples.len() as i64;
                let start = (raw_start - VAD_PRE_PAD_SAMPLES)
                    .max(gap_start)
                    .max(last_end);
                let end = (raw_end + VAD_POST_PAD_SAMPLES).min(gap_end).max(start);
                if end > start {
                    last_end = end;
                    meeting_work::enqueue(db, meeting_id, source, speaker, start, end, false)?;
                    enqueued += 1;
                }
            }
        }
        cur = next;
    }
    vad.flush();
    while !vad.is_empty() {
        let seg = vad.front();
        vad.pop();
        let raw_start = gap_start + seg.start as i64;
        let raw_end = raw_start + seg.samples.len() as i64;
        let start = (raw_start - VAD_PRE_PAD_SAMPLES)
            .max(gap_start)
            .max(last_end);
        let end = (raw_end + VAD_POST_PAD_SAMPLES).min(gap_end).max(start);
        if end > start {
            last_end = end;
            meeting_work::enqueue(db, meeting_id, source, speaker, start, end, false)?;
            enqueued += 1;
        }
    }
    Ok(Some(enqueued))
}

/// Recover uncovered sample ranges of one channel after a crash, retry, or
/// VAD-less capture. Uses Silero VAD so silence gaps (or a completely silent mic
/// track) never get force-enqueued as transcription jobs; falls back to raw
/// quiet-cut windowing only if Silero VAD cannot be loaded.
fn recover_channel_with_vad(
    db: &Db,
    meeting_id: &str,
    source: &str,
    speaker: &str,
    total: i64,
    wav_path: &std::path::Path,
    vad_path: &PathBuf,
) -> Result<usize, String> {
    let gaps = meeting_work::uncovered_ranges(db, meeting_id, source, total)?;
    let mut enqueued = 0usize;
    for (gap_start, gap_end) in gaps {
        match enqueue_wav_range_with_vad(
            db,
            meeting_id,
            source,
            speaker,
            wav_path,
            gap_start,
            gap_end,
            vad_path,
            0.5,
        )? {
            Some(n) => enqueued += n,
            None => {
                // Silero VAD failed to initialize — preserve recovery guarantee.
                meeting_work::recover_channel(db, meeting_id, source, total, Some(wav_path))?;
                return Ok(enqueued.max(1));
            }
        }
    }
    meeting_work::saved(db, meeting_id, source, total)?;
    Ok(enqueued)
}

/// Segment a saved 16 kHz mono WAV file using Silero VAD + speech conditioning
/// and 300ms/400ms padding, enqueueing durable `transcription_jobs`. Falls back
/// to quiet-cut windowing only when Silero VAD is unavailable — a clean VAD pass
/// that detects zero speech (e.g. an unused mic channel) stays empty.
fn enqueue_wav_with_vad(
    db: &Db,
    meeting_id: &str,
    source: &str,
    speaker: &str,
    wav_path: &std::path::Path,
    vad_path: Option<&PathBuf>,
) -> Result<usize, String> {
    let total = audio_store::sample_count(wav_path)?;
    if total <= 0 {
        return Ok(0);
    }
    meeting_work::saved(db, meeting_id, source, total)?;

    let Some(vp) = vad_path else {
        meeting_work::recover_channel(db, meeting_id, source, total, Some(wav_path))?;
        return Ok(1);
    };

    let gaps = meeting_work::uncovered_ranges(db, meeting_id, source, total)?;
    let mut enqueued = 0usize;
    for (gap_start, gap_end) in gaps {
        match enqueue_wav_range_with_vad(
            db,
            meeting_id,
            source,
            speaker,
            wav_path,
            gap_start,
            gap_end,
            vp,
            1.0,
        )? {
            Some(n) => enqueued += n,
            None => {
                meeting_work::recover_channel(db, meeting_id, source, total, Some(wav_path))?;
                return Ok(enqueued.max(1));
            }
        }
    }
    meeting_work::mark_scanned(db, meeting_id, source, total)?;
    Ok(enqueued)
}

/// Pure eligibility guard for the automatic two-stage "fast live, accurate
/// final" post-pass. Prevents loops (when the meeting already used `post_id`),
/// refuses cloud models, and skips when the detected language isn't supported
/// by the configured accuracy model.
fn should_run_accuracy_pass(
    current_model_id: &str,
    post_model_id: &str,
    post_info: &models::ModelInfo,
    detected_lang: Option<&str>,
) -> bool {
    let post = models::migrate_id(post_model_id.trim());
    if post.is_empty() || models::migrate_id(current_model_id.trim()) == post {
        return false;
    }
    if current_model_id.starts_with("e2e-real:")
        || post_info.kind != models::ModelKind::Stt
        || post_info.provider.is_some()
    {
        return false;
    }
    if let Some(lang) = detected_lang.map(str::trim).filter(|l| !l.is_empty()) {
        if !post_info.supported_languages.is_empty() {
            let base = lang.split(['-', '_']).next().unwrap_or(lang);
            if !post_info.supported_languages.iter().any(|l| l == base) {
                return false;
            }
        }
    }
    true
}

/// If the user configured a local post-meeting accuracy model different from
/// the live model, stage a new set of jobs with 1.0s-silence offline VAD so
/// the scheduler immediately runs the higher-accuracy pass before diarization
/// and local transcript polish.
fn maybe_queue_accuracy_pass(
    app: &AppHandle,
    meeting_id: &str,
    current_model_id: &str,
    live: &Live,
) -> bool {
    #[cfg(feature = "automation")]
    if crate::meeting_fixture::for_model(app, current_model_id).is_some() {
        return false;
    }
    let s = settings::load(app);
    let post_id = models::migrate_id(s.meetings.post_speech_model.trim());
    if post_id.is_empty() {
        return false;
    }
    let Ok(post_info) = models::find_model(app, post_id) else {
        return false;
    };
    if !should_run_accuracy_pass(current_model_id, post_id, &post_info, live.language.as_deref()) {
        return false;
    }
    if models::downloaded_model_path(app, post_id).is_err() {
        return false;
    }
    match queue_retranscribe_jobs(
        app,
        meeting_id,
        post_id,
        live.language.clone(),
        Some(live.emb_model.clone()),
        true,
    ) {
        Ok(()) => {
            eprintln!("[meeting] queued post-meeting accuracy pass for {meeting_id} using {post_id}");
            true
        }
        Err(e) => {
            fail(app, meeting_id, &format!("Could not queue the accuracy pass. Previous transcript saved. {e}"));
            false
        }
    }
}

/// Shared helper that resets segments/jobs and queues offline 1.0s-VAD jobs
/// from the saved WAV files for `model_id`.
fn queue_retranscribe_jobs(
    app: &AppHandle,
    meeting_id: &str,
    model_id: &str,
    language: Option<String>,
    embedding_model: Option<String>,
    automatic: bool,
) -> Result<(), String> {
    let model_id = models::migrate_id(model_id);
    let info = models::find_model(app, model_id)?;
    if info.provider.is_some() {
        return Err("Meeting transcription must use a local speech model.".into());
    }
    models::downloaded_model_path(app, model_id)?;

    let mic_path = audio_store::mic_path(app, meeting_id)?;
    let sys_path = audio_store::system_path(app, meeting_id)?;
    let has_mic = audio_store::sample_count(&mic_path)? > 0;
    let has_sys = audio_store::sample_count(&sys_path)? > 0;
    if !has_mic && !has_sys {
        return Err("No saved audio was found for this meeting.".into());
    }

    let db = app.state::<Db>();
    let emb = embedding_model
        .filter(|e| !e.is_empty())
        .or_else(|| meeting_work::embedding_model(&db, meeting_id).ok().filter(|e| !e.is_empty()))
        .unwrap_or_else(|| models::resolve_embedding_model(app, &settings::load(app).meetings.embedding_model));
    let lang = language.filter(|l| !l.trim().is_empty());

    let reset = if automatic { meeting_work::begin_accuracy } else { meeting_work::reset_for_retranscribe };
    reset(&db, meeting_id, model_id, lang.as_deref(), &emb)?;
    let vad_path = models::downloaded_model_path(app, "vad-silero").ok();

    if has_mic {
        let _ = audio_store::repair(&mic_path);
        enqueue_wav_with_vad(&db, meeting_id, "mic", "me", &mic_path, vad_path.as_ref())?;
    }
    if has_sys {
        let _ = audio_store::repair(&sys_path);
        enqueue_wav_with_vad(&db, meeting_id, "system", "them", &sys_path, vad_path.as_ref())?;
    }

    app.state::<AppState>().meeting.faults.lock().unwrap().remove(meeting_id);
    let _ = app.emit("meeting-work-changed", meeting_id);
    Ok(())
}

/// Re-transcribe a finished meeting from its saved WAV files using a chosen
/// local speech model and optional language. Clears old segments atomically and
/// queues durable work for the background worker (which also re-runs speaker
/// diarization on completion).
pub fn retranscribe(
    app: &AppHandle,
    meeting_id: &str,
    model_id: &str,
    language: Option<String>,
    embedding_model: Option<String>,
) -> Result<(), String> {
    if active_meeting(app).as_deref() == Some(meeting_id) {
        return Err("Stop recording before re-transcribing this meeting.".into());
    }
    let st = app.state::<AppState>();
    if st
        .meeting
        .worker
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|w| w.id == meeting_id && !w.join.is_finished())
    {
        return Err("This meeting is already being transcribed.".into());
    }
    let current = st.meeting.enriching.lock().unwrap();
    if current.as_ref().is_some_and(|(id, _)| id == meeting_id) {
        return Err("Wait for speaker identification or polishing to finish.".into());
    }
    queue_retranscribe_jobs(app, meeting_id, model_id, language, embedding_model, false)
}

/// Import a local audio file (WAV, MP3, M4A, AAC, FLAC, OGG/Opus, MP4) as a
/// meeting, save it on disk as 16 kHz mono WAV, and queue it for local
/// transcription and speaker diarization.
pub fn import_audio(
    app: &AppHandle,
    meeting_id: &str,
    file_path: &std::path::Path,
    model_id: &str,
    language: Option<String>,
    llm_model: Option<String>,
    embedding_model: Option<String>,
) -> Result<store::Meeting, String> {
    let model_id = models::migrate_id(model_id);
    let info = models::find_model(app, model_id)?;
    if info.provider.is_some() {
        return Err("Meeting transcription must use a local speech model.".into());
    }
    models::downloaded_model_path(app, model_id)?;

    let samples = crate::audiofile::decode_to_samples(file_path)?;
    if samples.len() < 1600 {
        return Err("This audio file is too short to transcribe.".into());
    }

    let title = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.replace(['_', '-'], " ").split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Imported audio".into());
    let now = crate::util::now_ms();
    let duration_ms = samples.len() as i64 * 1000 / RATE;
    let started_at = crate::util::iso_from_unix_ms(now - duration_ms);
    let ended_at = crate::util::iso_from_unix_ms(now);
    let lang = language.filter(|l| !l.trim().is_empty());

    let db = app.state::<Db>();
    let meeting = store::Meeting {
        id: meeting_id.to_string(),
        title,
        started_at,
        ended_at: Some(ended_at),
        summary: String::new(),
        content_revision: 0,
        summary_stale: false,
        notes: String::new(),
        stt_model: info.name,
        llm_model: llm_model.unwrap_or_default(),
        lang: lang.clone(),
        segments: Vec::new(),
        segment_count: 0,
        speaker_names: Default::default(),
        attendees: Vec::new(),
        participants: Default::default(),
        marks: Vec::new(),
        action_items: Vec::new(),
        has_audio: true,
    };
    store::create_meeting(&db, &meeting)?;
    if let Some(end) = meeting.ended_at.as_deref() {
        store::set_meeting_ended(&db, meeting_id, end)?;
    }

    // Store imported audio as system audio so speaker diarization automatically
    // separates every voice in the recording.
    let sys_path = audio_store::system_path(app, meeting_id)?;
    let mut writer = WavWriter::create(&sys_path)?;
    writer.append(&samples)?;
    writer.finish()?;

    let emb = embedding_model
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| models::resolve_embedding_model(app, &settings::load(app).meetings.embedding_model));
    meeting_work::begin(&db, meeting_id, model_id, lang.as_deref(), &emb)?;
    let vad_path = models::downloaded_model_path(app, "vad-silero").ok();
    enqueue_wav_with_vad(&db, meeting_id, "system", "them", &sys_path, vad_path.as_ref())?;
    meeting_work::state(&db, meeting_id, "finishing", "")?;

    app.state::<AppState>().meeting.faults.lock().unwrap().remove(meeting_id);
    let _ = app.emit("meeting-work-changed", meeting_id);
    store::get_meeting(&db, meeting_id)?.ok_or_else(|| "imported meeting disappeared".into())
}

#[cfg(test)]
mod reliability_tests {
    use super::*;

    #[test]
    fn stalled_partial_inference_does_not_block_audio_or_accumulate_previews() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stalled.wav");
        let mut wav = WavWriter::create(&path).unwrap();
        let (tx, rx) = mpsc::sync_channel(4);
        let depth = Arc::new(AtomicI64::new(0));
        let samples = vec![0.25; BATCH_MAX_SAMPLES * 2];
        assert!(enqueue_partial(&tx, &depth, &samples, 1_000, 0, "me"));
        let (entered, wait_entered) = mpsc::channel();
        let (resume, wait_resume) = mpsc::channel();
        let worker_depth = depth.clone();
        let worker = std::thread::spawn(move || {
            let Job::Partial {
                samples: queued, start, ..
            } = rx.recv_timeout(Duration::from_secs(1)).unwrap()
            else {
                panic!("expected partial");
            };
            assert_eq!(queued.len(), BATCH_MAX_SAMPLES);
            // The newest audio is kept, and its position moves with it.
            assert_eq!(start, 1_000 + BATCH_MAX_SAMPLES as i64);
            complete_partial(&worker_depth, || {
                entered.send(()).unwrap();
                wait_resume.recv_timeout(Duration::from_secs(5)).unwrap();
            });
            rx
        });
        wait_entered.recv_timeout(Duration::from_secs(5)).unwrap();
        for _ in 0..120 {
            wav.append(&[0.25; 1600]).unwrap();
            assert!(!enqueue_partial(&tx, &depth, &samples, 0, 0, "me"));
        }
        assert_eq!(depth.load(Ordering::Relaxed), 1);
        assert_eq!(wav.finish().unwrap(), 192_000);
        assert_eq!(
            audio_store::read_range(&path, 0, 12_000).unwrap().len(),
            192_000
        );
        // Model returns; previews can resume.
        resume.send(()).unwrap();
        let rx = worker.join().unwrap();
        assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(depth.load(Ordering::Relaxed), 0);
        assert!(enqueue_partial(&tx, &depth, &[0.5; 1600], 0, 0, "me"));
    }

    #[test]
    fn disconnected_inference_worker_releases_partial_reservation() {
        let (tx, rx) = mpsc::sync_channel(4);
        let depth = AtomicI64::new(0);
        drop(rx);
        assert!(!enqueue_partial(&tx, &depth, &[0.25; 1600], 0, 0, "me"));
        assert_eq!(depth.load(Ordering::Relaxed), 0);
    }

    fn handle(id: &str) -> Handle {
        let (tx, _) = mpsc::sync_channel(4);
        Handle {
            meeting_id: id.into(),
            started: Instant::now(),
            stop: Arc::new(AtomicBool::new(false)),
            capture: None,
            rx: None,
            depth: Arc::new(AtomicI64::new(0)),
            tx,
            exclusions: Default::default(),
            command_tap: None,
        }
    }

    #[test]
    fn next_session_waits_for_capture_but_not_previous_transcription() {
        let state = Arc::new(MeetingState::default());
        let mut old = handle("old");
        let stop = old.stop.clone();
        let (capture_done, wait_capture) = mpsc::channel();
        let (inference_done, wait_inference) = mpsc::channel();
        old.capture = Some(std::thread::spawn(move || {
            wait_capture.recv_timeout(Duration::from_secs(5)).unwrap();
            CaptureOutcome::default()
        }));
        let inference = std::thread::spawn(move || {
            wait_inference.recv_timeout(Duration::from_secs(5)).unwrap();
        });
        *state.active.lock().unwrap() = Some(old);
        *state.recording.lock().unwrap() = true;
        let (released, wait_released) = mpsc::channel();
        let stopping = state.clone();
        let finalizer = std::thread::spawn(move || {
            let (old, _) = stopping.release_capture(None).unwrap();
            released.send(()).unwrap();
            inference.join().unwrap();
            // Mirrors stop: after release, only the old meeting's metadata
            // can change, never the shared recorder or recording flag.
            old.meeting_id
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while !stop.load(Ordering::Relaxed) {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(
            state.active.try_lock().is_err(),
            "capture still owns the recorder slot"
        );
        capture_done.send(()).unwrap();
        wait_released.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!*state.recording.lock().unwrap());
        // Install the next session while old inference is deliberately held.
        *state.active.lock().unwrap() = Some(handle("new"));
        *state.recording.lock().unwrap() = true;
        assert!(!finalizer.is_finished());
        inference_done.send(()).unwrap();
        assert_eq!(finalizer.join().unwrap(), "old");
        assert!(*state.recording.lock().unwrap());
        assert_eq!(
            state.active.lock().unwrap().as_ref().unwrap().meeting_id,
            "new"
        );
        state.release_capture(None);
    }

    #[test]
    fn stale_indicator_stop_does_not_release_a_new_recording() {
        let state = MeetingState::default();
        *state.active.lock().unwrap() = Some(handle("new"));
        *state.recording.lock().unwrap() = true;
        assert!(state.release_capture(Some("old")).is_none());
        assert!(*state.recording.lock().unwrap());
        assert_eq!(state.active.lock().unwrap().as_ref().unwrap().meeting_id, "new");
        assert_eq!(state.release_capture(Some("new")).unwrap().0.meeting_id, "new");
        assert!(!*state.recording.lock().unwrap());
        assert!(state.release_capture(Some("new")).is_none());
    }

    #[test]
    fn rolling_live_prompt_combines_glossary_and_trims_cleanly() {
        assert_eq!(build_live_prompt(None, ""), None);
        assert_eq!(
            build_live_prompt(Some("Attendees: Priya, Adnan."), ""),
            Some("Attendees: Priya, Adnan.".into())
        );

        let mut ctx = String::new();
        let seg = |text: &str| Segment {
            id: 0,
            speaker: "them:0".into(),
            source: "system".into(),
            start_ms: 0,
            end_ms: 1000,
            text: text.into(),
            words: Vec::new(),
        };
        let long_text = "We are migrating the Kubernetes cluster from us-east-1 to eu-central-1 \
            and verifying Sortformer diarization alongside Parakeet Unified and Cohere Transcribe \
            with Café résumé UTF-8 terms across every meeting channel.";
        append_recent_context(&mut ctx, &[seg(long_text), seg("Next step is latency testing.")]);
        assert!(ctx.chars().count() <= RECENT_CONTEXT_MAX_CHARS);
        assert!(ctx.ends_with("Next step is latency testing."));
        // Should never start mid-word.
        assert!(!ctx.starts_with(' '));
        let combined = build_live_prompt(Some("Glossary: Sortformer."), &ctx).unwrap();
        assert!(combined.starts_with("Glossary: Sortformer.\n"));
        assert!(combined.ends_with("Next step is latency testing."));
    }

    #[test]
    fn accuracy_pass_guard_prevents_loops_cloud_and_language_mismatch() {
        let reg = models::builtin_registry();
        let cohere = reg
            .iter()
            .find(|m| m.id == "cohere-transcribe-03-2026")
            .unwrap()
            .clone();
        // Normal fast-live -> accurate-final upgrade.
        assert!(should_run_accuracy_pass(
            "parakeet-tdt-0.6b-v3",
            "cohere-transcribe-03-2026",
            &cohere,
            Some("en-US")
        ));
        // Same model must NOT re-trigger (prevents infinite loop).
        assert!(!should_run_accuracy_pass(
            "cohere-transcribe-03-2026",
            "cohere-transcribe-03-2026",
            &cohere,
            Some("en")
        ));
        // Empty setting -> off.
        assert!(!should_run_accuracy_pass("parakeet-tdt-0.6b-v3", "", &cohere, Some("en")));
        // Unsupported language (Hindi not in Cohere's 14 languages) -> skip.
        assert!(!should_run_accuracy_pass(
            "parakeet-tdt-0.6b-v3",
            "cohere-transcribe-03-2026",
            &cohere,
            Some("hi")
        ));
        // Cloud model -> never allowed for meetings.
        let mut cloud = cohere.clone();
        cloud.provider = Some("groq".into());
        assert!(!should_run_accuracy_pass(
            "parakeet-tdt-0.6b-v3",
            "cohere-transcribe-03-2026",
            &cloud,
            Some("en")
        ));
    }

    #[test]
    fn release_capture_propagates_clean_vad_completion() {
        let state = MeetingState::default();
        let mut h = handle("m1");
        h.capture = Some(std::thread::spawn(|| CaptureOutcome {
            mic_vad_complete: true,
            sys_vad_complete: true,
        }));
        *state.active.lock().unwrap() = Some(h);
        *state.recording.lock().unwrap() = true;
        let (released, outcome) = state.release_capture(Some("m1")).unwrap();
        assert_eq!(released.meeting_id, "m1");
        assert!(outcome.mic_vad_complete);
        assert!(outcome.sys_vad_complete);
    }

    #[test]
    fn enqueue_wav_with_vad_falls_back_only_when_vad_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        let db = store::open_path(&dir.path().join("db")).unwrap();
        store::create_meeting(
            &db,
            &serde_json::from_value(serde_json::json!({"id":"m","startedAt":"2026-01-01T00:00:00Z"})).unwrap(),
        )
        .unwrap();
        meeting_work::begin(&db, "m", "test-model", None, "").unwrap();
        let wav = dir.path().join("mic.wav");
        let mut writer = WavWriter::create(&wav).unwrap();
        // 4 seconds of quiet room tone (~-56 dBFS)
        let noise: Vec<f32> = (0..64_000)
            .map(|i| 0.002 * ((i as f32) * 0.13).sin())
            .collect();
        writer.append(&noise).unwrap();
        writer.finish().unwrap();

        // Without a VAD model, fallback must still queue the audio.
        let n = enqueue_wav_with_vad(&db, "m", "mic", "me", &wav, None).unwrap();
        assert!(n >= 1);
        assert!(meeting_work::next(&db, "m").unwrap().is_some());

        // When Silero VAD is present on the machine, a silent/room-noise mic
        // file must enqueue zero jobs instead of falling back to recover_channel.
        if let Some(home) = std::env::var_os("HOME") {
            let vad = PathBuf::from(home)
                .join("Library/Application Support/com.unsound.app/models/silero_vad.onnx");
            if vad.exists() {
                meeting_work::reset_for_retranscribe(&db, "m", "test-model", None, "").unwrap();
                let n = enqueue_wav_with_vad(&db, "m", "mic", "me", &wav, Some(&vad)).unwrap();
                assert_eq!(n, 0, "silent room-noise WAV must not enqueue phantom mic jobs");
                assert!(meeting_work::next(&db, "m").unwrap().is_none());

                // Same guarantee for crash/retry VAD recovery.
                let n = recover_channel_with_vad(&db, "m", "mic", "me", 64_000, &wav, &vad).unwrap();
                assert_eq!(n, 0);
                assert!(meeting_work::next(&db, "m").unwrap().is_none());
            }
        }
    }
}
