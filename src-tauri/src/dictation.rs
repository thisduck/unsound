//! Background work while a dictation take is recording:
//!  • **live captions**: periodically re-transcribe the whole take-so-far and
//!    emit it on `dictation-live`, so the words appear as you speak — in the
//!    window, or the overlay bubble for hotkey takes;
//!  • **language detection** (spoken language on auto): name the language
//!    from the first few seconds, so the final transcription can skip
//!    Whisper's own detection — a second full encoder pass that roughly
//!    doubles the time on a short take — and, for a model with only some
//!    languages (Parakeet), so speech in others goes to Whisper.
//!  • **stretches**: once the engine is settled, each stretch of speech that
//!    ends in a pause is transcribed for good, so at stop only the audio after
//!    the last pause is left to transcribe (see `Stretches`).
//! Cleanup still happens once at stop.

use crate::{asr, audio, llm, models, settings, stt, AppState};
use sherpa_rs::silero_vad::{SileroVad, SileroVadConfig};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

/// Minimum gap between caption passes. Each pass re-reads the whole take, so
/// the gap also stretches to twice the last pass, keeping the GPU at most half
/// busy on long takes.
const CAPTION_GAP_MS: u64 = 600;
const FIRST_CAPTION_MS: u64 = 320;
/// Voiced audio needed before trying to detect the language — judging a
/// silent lead-in or room noise gives a confident but meaningless guess.
const DETECT_MIN_VOICED_SECS: f32 = 1.5;
/// How often to re-check for enough speech, and how long to wait for more
/// audio before retrying after an unsure guess.
const DETECT_POLL_MS: u64 = 250;
const DETECT_RETRY_MS: u64 = 1000;
/// A 30 ms frame counts as voiced above this RMS (mic noise sits well below).
const VOICED_FRAME: usize = 480;
const VOICED_RMS: f32 = 0.01;
/// A frame only counts toward a cuttable pause when its AC RMS sits below this
/// threshold (~-47 dBFS): well above steady laptop room tone (~0.0012–0.0027),
/// but below soft unstressed words ("what", "the", "to" ~0.006–0.009) so we
/// never slice right through a quiet word.
const PAUSE_QUIET_RMS: f32 = 0.0045;
const TICK_MS: u64 = 40;
/// A stretch ends only in a genuine end-of-sentence / thought pause (750 ms),
/// cut in its middle so both stretches keep ~375 ms of clean silence at the
/// edge. Natural mid-clause breaths and hesitations run 200–500 ms and must
/// not split a sentence into disconnected fragments.
const PAUSE_MS: usize = 750;
/// Only split genuinely long dictations into background stretches; normal
/// 1–2 sentence takes transcribe in one pass with full sentence context.
const MIN_STRETCH_SECS: f32 = 6.0;
const MIN_STRETCH_SECS_LINEAR: f32 = 5.0;
/// How often to look for a new pause.
const CUT_POLL_MS: u64 = 100;
/// The longest the final pass waits for a stretch still being transcribed.
const SETTLE_TIMEOUT: Duration = Duration::from_secs(10);

/// Longest the final cleanup pass waits for a cancelled background pre-clean to
/// finish unwinding its current decode step and release its partial draft.
const PRECLEAN_SETTLE_TIMEOUT: Duration = Duration::from_millis(250);

/// Local cleanup configuration captured at take start so landed stretches can
/// be pre-cleaned while the user is still speaking.
#[derive(Clone)]
pub struct PrecleanConfig {
    pub config_key: String,
    pub model: llm::Model,
    pub system_prompt: String,
    pub style: Option<settings::Style>,
    pub target_lang: Option<String>,
    pub transliterate: bool,
}

/// Cleaned text produced from stretches while recording. If `complete` and
/// `raw` matches the final transcript, cleanup is already done; otherwise
/// `cleaned` accelerates the full-take cleanup as a lossless speculative draft.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Precleaned {
    pub config_key: String,
    pub raw: String,
    pub cleaned: String,
    pub complete: bool,
}

#[derive(Default)]
struct PrecleanInner {
    result: Option<Precleaned>,
    busy: bool,
}

#[derive(Default)]
pub struct PrecleanSlot {
    state: Mutex<PrecleanInner>,
    done: Condvar,
}

impl PrecleanSlot {
    fn begin(&self) -> Option<Option<String>> {
        let mut s = self.state.lock().unwrap();
        if s.busy {
            return None;
        }
        s.busy = true;
        Some(s.result.as_ref().map(|r| r.cleaned.clone()))
    }

    fn land(&self, config_key: String, raw: String, cleaned: String, complete: bool) {
        let mut s = self.state.lock().unwrap();
        if !cleaned.is_empty() {
            s.result = Some(Precleaned { config_key, raw, cleaned, complete });
        }
        s.busy = false;
        self.done.notify_all();
    }

    fn cancel_or_fail(&self) {
        let mut s = self.state.lock().unwrap();
        s.busy = false;
        self.done.notify_all();
    }

    pub fn settle(&self) -> Option<Precleaned> {
        let s = self.state.lock().unwrap();
        let (s, _) = self
            .done
            .wait_timeout_while(s, PRECLEAN_SETTLE_TIMEOUT, |s| s.busy)
            .unwrap();
        s.result.clone()
    }
}

#[derive(Default)]
pub struct PendingPrecleans(Mutex<HashMap<String, Arc<PrecleanSlot>>>);

impl PendingPrecleans {
    pub fn insert(&self, id: String, slot: Arc<PrecleanSlot>) {
        self.0.lock().unwrap().insert(id, slot);
    }

    pub fn take(&self, id: &str) -> Option<Arc<PrecleanSlot>> {
        self.0.lock().unwrap().remove(id)
    }
}

/// Completed takes own their audio and detected language until their turn in
/// the processing queue. A later recording must never replace either one.
pub struct RecordedTake {
    pub samples: Vec<f32>,
    pub language: Option<String>,
    /// What was transcribed while it recorded, when anything was.
    pub stretches: Option<Arc<Stretches>>,
}

#[derive(Default)]
pub struct PendingTakes(Mutex<HashMap<String, RecordedTake>>);

impl PendingTakes {
    pub fn insert(&self, id: String, take: RecordedTake) {
        self.0.lock().unwrap().insert(id, take);
    }

    pub fn take(&self, id: &str) -> Result<RecordedTake, String> {
        self.0.lock().unwrap().remove(id).ok_or_else(|| "recording is no longer available".into())
    }
}

/// A take's speech up to its last pause, transcribed while it recorded with
/// the engine and language the final pass uses. Owned by the take, so a stretch
/// still in flight when it ends is waited for rather than lost.
#[derive(Default)]
pub struct Stretches {
    state: Mutex<StretchState>,
    landed: Condvar,
}

#[derive(Default)]
struct StretchState {
    /// Samples (16 kHz) before this are transcribed.
    cut: usize,
    text: Vec<String>,
    preview: Option<asr::Preview>,
    busy: bool,
    /// The take ended, or a stretch failed: start no more.
    closed: bool,
}

impl Stretches {
    /// Claim the next stretch; returns where it starts.
    fn begin(&self) -> Option<usize> {
        let mut s = self.state.lock().unwrap();
        if s.closed || s.busy {
            return None;
        }
        s.busy = true;
        Some(s.cut)
    }

    /// Land the claimed stretch, which ends at `end`. On failure the final
    /// pass hears that audio instead, and no more stretches start.
    fn land(&self, end: usize, text: Result<String, String>) {
        let mut s = self.state.lock().unwrap();
        match text {
            Ok(t) => {
                if !t.is_empty() {
                    s.text.push(t);
                }
                s.preview = None;
                s.cut = end;
            }
            Err(e) => {
                eprintln!("[dictation] stretch failed, leaving it to the final pass: {e}");
                s.closed = true;
            }
        }
        s.busy = false;
        self.landed.notify_all();
    }

    fn remember(&self, preview: Option<asr::Preview>) {
        let mut s = self.state.lock().unwrap();
        if !s.closed && s.cut == 0 {
            s.preview = preview;
        }
    }

    pub fn take_preview(&self) -> Option<asr::Preview> {
        self.state.lock().unwrap().preview.take()
    }

    fn close(&self) {
        self.state.lock().unwrap().closed = true;
    }

    fn cut(&self) -> usize {
        self.state.lock().unwrap().cut
    }

    fn text(&self) -> String {
        self.state.lock().unwrap().text.join(" ")
    }

    /// Where the transcribed audio ends and what it said, once a stretch in
    /// flight has landed.
    pub fn settle(&self) -> (usize, String) {
        let s = self.state.lock().unwrap();
        let (s, _) = self.landed.wait_timeout_while(s, SETTLE_TIMEOUT, |s| s.busy).unwrap();
        // Timed out: what has landed is still consistent; the rest is the tail.
        (s.cut, s.text.join(" "))
    }
}

/// Scan each complete frame once. A partial frame stays in the recording
/// and is included again at the next poll.
#[derive(Default)]
struct PauseScan {
    cursor: usize,
    quiet: usize,
    voiced: bool,
}

impl PauseScan {
    fn advance(&mut self, fresh: &[f32], from: usize, min_secs: f32) -> Option<usize> {
        let rate = audio::WHISPER_SAMPLE_RATE as usize;
        let pause_frames = PAUSE_MS * rate / 1000 / VOICED_FRAME;
        let min_len = (min_secs * rate as f32) as usize;
        for frame in fresh.chunks_exact(VOICED_FRAME) {
            self.cursor += VOICED_FRAME;
            let rms = frame_ac_rms(frame);
            self.voiced |= rms >= VOICED_RMS;
            if rms >= PAUSE_QUIET_RMS {
                self.quiet = 0;
                continue;
            }
            self.quiet += 1;
            let pause_start = self.cursor - self.quiet * VOICED_FRAME;
            if self.quiet == pause_frames && self.voiced && pause_start >= from + min_len {
                return Some(pause_start + pause_frames * VOICED_FRAME / 2);
            }
        }
        None
    }
}

#[cfg(test)]
fn next_cut(samples: &[f32], from: usize) -> Option<usize> {
    PauseScan { cursor: from, ..Default::default() }.advance(samples.get(from..)?, from, MIN_STRETCH_SECS)
}

#[derive(Default)]
pub struct LiveState {
    active: Mutex<Option<Handle>>,
}

struct Handle {
    stop: Arc<AtomicBool>,
    /// Owned by this take, including after its worker has been stopped.
    detected: Arc<Mutex<Option<String>>>,
    stretches: Option<Arc<Stretches>>,
    preclean: Option<Arc<PrecleanSlot>>,
}

/// What a take's background work hands over when the take ends.
#[derive(Default)]
pub struct Finished {
    pub language: Option<String>,
    pub stretches: Option<Arc<Stretches>>,
    pub preclean: Option<Arc<PrecleanSlot>>,
}

impl LiveState {
    fn finish(&self) -> Finished {
        let Some(handle) = self.active.lock().unwrap().take() else {
            return Finished::default();
        };
        handle.stop.store(true, Ordering::Relaxed);
        // Native inference can take time to notice cancellation. Capture must
        // not join it; a late detection stays with the retired take instead.
        // A stretch in flight is waited for by the final pass, not here.
        let language = handle.detected.lock().unwrap().take();
        if let Some(s) = &handle.stretches {
            s.close();
        }
        Finished { language, stretches: handle.stretches, preclean: handle.preclean }
    }
}

pub fn start(
    app: &AppHandle,
    take_id: String,
    model_id: String,
    language: Option<String>,
    initial_prompt: Option<String>,
    preclean_cfg: Option<PrecleanConfig>,
) -> Result<(), String> {
    // A fresh take: retire the previous preview without waiting on inference.
    stop(app);
    let st = app.state::<AppState>();
    let selection = asr::Selection::load(app, &model_id)?;
    // A hosted model only hears the finished take: previews would send the
    // audio again every second.
    if selection.info.provider.is_some() {
        return Ok(());
    }
    // A Whisper model detects with itself; a model with only some languages
    // with the fallback Whisper model, when there is one.
    let detect_with = match language {
        Some(_) => None,
        None if selection.is_limited() => selection.detector().map(PathBuf::from),
        None if selection.info.engine == crate::models::SttEngine::Whisper => {
            Some(crate::models::downloaded_model_path(app, &model_id)?)
        }
        None => None,
    };
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_thread = stop_flag.clone();
    let detected = Arc::new(Mutex::new(None));
    let detected_thread = detected.clone();
    // Dictating during a meeting, the final audio has the call's echo removed,
    // so stretches heard from the raw tap would not match it.
    let stretches = st.audio.dictation_tap.lock().unwrap().is_none().then(|| Arc::new(Stretches::default()));
    let stretches_thread = stretches.clone();
    // Only pre-clean locally (never spend cloud API calls on in-flight audio),
    // and only when stretches are enabled.
    let preclean_cfg = preclean_cfg.filter(|c| stretches.is_some() && matches!(c.model, llm::Model::Local(_)));
    let preclean = preclean_cfg.as_ref().map(|_| Arc::new(PrecleanSlot::default()));
    let preclean_thread = preclean.clone();
    let app_thread = app.clone();
    std::thread::spawn(move || {
        run_live(
            app_thread,
            take_id,
            selection,
            language,
            initial_prompt,
            detect_with,
            stop_thread,
            detected_thread,
            stretches_thread,
            preclean_cfg,
            preclean_thread,
        )
    });
    *st.live.active.lock().unwrap() = Some(Handle {
        stop: stop_flag,
        detected,
        stretches,
        preclean,
    });
    Ok(())
}

pub fn stop(app: &AppHandle) {
    finish(app);
}

/// Stop the take's background work and hand over the language it detected
/// and the stretches it transcribed. Taken, not copied: re-running
/// transcription later starts afresh.
pub fn finish(app: &AppHandle) -> Finished {
    app.state::<AppState>().live.finish()
}

/// The caption engine, picked once the spoken language is settled.
enum Captions {
    Pending,
    Ready(asr::Engine),
    Off,
}

#[allow(clippy::too_many_arguments)]
fn run_live(
    app: AppHandle,
    take_id: String,
    selection: asr::Selection,
    language: Option<String>,
    initial_prompt: Option<String>,
    mut detect_with: Option<PathBuf>,
    stop: Arc<AtomicBool>,
    detected: Arc<Mutex<Option<String>>>,
    stretches: Option<Arc<Stretches>>,
    preclean_cfg: Option<PrecleanConfig>,
    preclean_slot: Option<Arc<PrecleanSlot>>,
) {
    if stop.load(Ordering::Relaxed) { return; }
    let could_detect = detect_with.is_some();
    let mut captions = Captions::Pending;
    let mut language = language;
    let prompt = initial_prompt.as_deref();
    let mut next_detect = Instant::now();
    let mut next_caption = Instant::now() + Duration::from_millis(FIRST_CAPTION_MS);
    let mut next_cut_check = Instant::now();
    let mut scan = PauseScan::default();
    while !stop.load(Ordering::Relaxed) && (!matches!(captions, Captions::Off) || detect_with.is_some()) {
        std::thread::sleep(Duration::from_millis(TICK_MS));
        if stop.load(Ordering::Relaxed) { break; }
        let now = Instant::now();
        if let Some(path) = detect_with.clone().filter(|_| now >= next_detect) {
            let st = app.state::<AppState>();
            let samples = audio::snapshot_16k(&st.audio);
            if voiced_secs(&samples) < DETECT_MIN_VOICED_SECS {
                next_detect = now + Duration::from_millis(DETECT_POLL_MS);
            } else {
                match stt::detect_language(&st.stt, &path, &samples) {
                    Ok(Some(lang)) => {
                        *detected.lock().unwrap() = Some(lang.clone());
                        language = Some(lang);
                        detect_with = None;
                    }
                    Ok(None) => next_detect = now + Duration::from_millis(DETECT_RETRY_MS),
                    Err(e) => {
                        eprintln!("[dictation] language detection failed: {e}");
                        detect_with = None;
                    }
                }
            }
        }
        if stop.load(Ordering::Relaxed) || detect_with.is_some() { continue; }
        // With the language on auto, wait for it: Whisper's own guess on the
        // first second or two is unreliable and would caption another language.
        if matches!(captions, Captions::Pending) {
            // Built on this thread (Moonshine is !Send).
            captions = match caption_engine(&app, &selection, language.as_deref(), could_detect) {
                Ok(engine) => Captions::Ready(engine),
                Err(e) => {
                    eprintln!("[dictation] live captions unavailable: {e}");
                    Captions::Off
                }
            };
        }
        let Captions::Ready(engine) = &mut captions else { continue };
        let st = app.state::<AppState>();
        // Stretches use the engine the final pass routes to, which is only
        // certain once the language is known (or the model never detects).
        let settled = language.is_some() || !could_detect;
        if let Some(stretches) = stretches.as_ref().filter(|_| settled && now >= next_cut_check) {
            next_cut_check = now + Duration::from_millis(CUT_POLL_MS);
            let fresh = audio::snapshot_from(&st.audio, scan.cursor);
            // Only this thread moves the cut, so it can't change before `begin`.
            let from = stretches.cut();
            let min_secs = if matches!(engine, asr::Engine::Parakeet(_)) {
                MIN_STRETCH_SECS_LINEAR
            } else {
                MIN_STRETCH_SECS
            };
            if let Some(end) = scan.advance(&fresh, from, min_secs) {
                let samples = audio::snapshot_from(&st.audio, from);
                let Some(segment) = samples.get(..end - from) else { continue };
                if stretches.begin().is_none() { continue; }
                scan = PauseScan { cursor: end, ..Default::default() };
                let text = asr::transcribe_text(asr::Caches::of(&st), engine, segment, language.as_deref(), prompt);
                let ok = text.is_ok();
                stretches.land(end, text);
                // Show the landed stretch right away instead of waiting for the next caption poll.
                let heard = stretches.text();
                if !heard.is_empty() && !stop.load(Ordering::Relaxed) {
                    let _ = app.emit("dictation-live", serde_json::json!({ "takeId": take_id, "text": heard }));
                    // Pre-clean the stretches so far on the local LLM (abortable
                    // within one decode step on key release) so the final pass
                    // either hits 0 ms (no tail) or verifies this draft in giant
                    // speculative batches.
                    if ok {
                        if let (Some(cfg), Some(slot)) = (&preclean_cfg, &preclean_slot) {
                            if let Some(prior) = slot.begin() {
                                let res = llm::cleanup(
                                    &mut |_| {},
                                    &st.llm,
                                    &cfg.model,
                                    &cfg.system_prompt,
                                    &heard,
                                    cfg.style.as_ref(),
                                    cfg.target_lang.as_deref(),
                                    cfg.transliterate,
                                    prior.as_deref(),
                                    Some(&stop),
                                );
                                match res {
                                    Ok(cleaned) => {
                                        let complete = !stop.load(Ordering::Relaxed);
                                        slot.land(cfg.config_key.clone(), heard, cleaned, complete);
                                    }
                                    Err(_) => slot.cancel_or_fail(),
                                }
                            }
                        }
                    }
                }
                continue;
            }
        }
        if now < next_caption { continue; }
        next_caption = now + Duration::from_millis(CAPTION_GAP_MS);
        // Only the audio after the last stretch is new; the rest is settled.
        let (cut, heard) = stretches.as_ref().map_or((0, String::new()), |s| (s.cut(), s.text()));
        let samples = audio::snapshot_from(&st.audio, cut);
        let tail = samples.as_slice();
        if tail.len() < 1600 || !crate::audio_prep::has_speech_energy(tail) {
            continue;
        }
        // Abandoned when the take ends, so the final pass never waits on it.
        let cacheable = cut == 0 && settled && stretches.is_some() && tail.len() <= 16_000 * 6;
        let input = if cacheable { asr::caption_input(tail) } else { tail };
        let result = asr::transcribe_preview(asr::Caches::of(&st), engine, input, language.as_deref(), prompt, stop.clone());
        next_caption = next_caption.max(Instant::now() + now.elapsed() * 2);
        if let Ok(text) = result {
            if cacheable && !text.is_empty() && !stop.load(Ordering::Relaxed) {
                if let Some(s) = &stretches {
                    s.remember(asr::Preview::new(engine, language.as_deref(), prompt, input.to_vec(), text.clone()));
                }
            }
            let text = join_heard(&heard, &text);
            if !text.is_empty() && !stop.load(Ordering::Relaxed) {
                let _ = app.emit("dictation-live", serde_json::json!({ "takeId": take_id, "text": text }));
            }
        }
    }
}

/// Speech heard before a cut, then after it.
pub fn join_heard(before: &str, after: &str) -> String {
    match (before.is_empty(), after.is_empty()) {
        (true, _) => after.to_string(),
        (_, true) => before.to_string(),
        _ => format!("{before} {after}"),
    }
}

/// The engine captions use, given what is known about the language. Speech the
/// selected model can't transcribe gets the fallback Whisper model, or none.
fn caption_engine(
    app: &AppHandle,
    selection: &asr::Selection,
    language: Option<&str>,
    could_detect: bool,
) -> Result<asr::Engine, String> {
    let heard = match language {
        Some(lang) => asr::Heard::Known(lang),
        None if could_detect => asr::Heard::Unsure,
        None => asr::Heard::Unknown,
    };
    match selection.route(heard) {
        asr::Route::Selected => asr::resolve(app, &selection.info.id),
        asr::Route::Fallback => {
            Ok(asr::Engine::Whisper(selection.fallback.clone().map(|(_, p)| p).unwrap_or_default()))
        }
        asr::Route::Refuse => Err(asr::refusal(&selection.info, language)),
    }
}

fn frame_ac_rms(frame: &[f32]) -> f32 {
    let mean = frame.iter().map(|&s| s as f64).sum::<f64>() / frame.len().max(1) as f64;
    let var = frame
        .iter()
        .map(|&s| {
            let d = s as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / frame.len().max(1) as f64;
    var.sqrt() as f32
}

fn is_voiced(frame: &[f32]) -> bool {
    (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt() >= VOICED_RMS
}

/// Seconds of `samples` (16 kHz) that carry speech-level energy.
fn voiced_secs(samples: &[f32]) -> f32 {
    let voiced = samples.chunks_exact(VOICED_FRAME).filter(|f| is_voiced(f)).count();
    (voiced * VOICED_FRAME) as f32 / audio::WHISPER_SAMPLE_RATE as f32
}

/// Check whether a dictation recording actually contains speech before sending
/// it to local Whisper / Cohere / Qwen3-ASR or a cloud speech API.
///
/// Combines a sub-millisecond speech-band energy check with dictation-tuned
/// Silero VAD (when downloaded) so room tone, fan hum, and keyboard/desk clicks
/// never turn into `"Thank you."` / `"You"` hallucinations, while short spoken
/// words (`"Hi"`, `"No"`, `"Thank you"`) still pass cleanly.
pub fn has_speech(app: &AppHandle, samples: &[f32]) -> bool {
    let vad_path = models::downloaded_model_path(app, "vad-silero").ok();
    has_speech_with_vad(samples, vad_path.as_deref())
}

pub fn has_speech_with_vad(samples: &[f32], vad_path: Option<&Path>) -> bool {
    if samples.len() < 1600
        || stt::is_effectively_silent(samples)
        || !crate::audio_prep::has_speech_energy(samples)
    {
        return false;
    }
    let Some(path) = vad_path else {
        return true;
    };
    let config = SileroVadConfig {
        model: path.to_string_lossy().to_string(),
        min_silence_duration: 0.3,
        // Dictation clips can be single short words ("Hi", "No", "Yes").
        min_speech_duration: 0.08,
        max_speech_duration: 30.0,
        threshold: 0.35,
        sample_rate: audio::WHISPER_SAMPLE_RATE,
        window_size: 512,
        provider: None,
        num_threads: Some(1),
        debug: false,
    };
    let Ok(mut vad) = SileroVad::new(config, 30.0) else {
        return true;
    };
    let mut norm = crate::audio_prep::StreamNormalizer::new();
    const CHUNK: usize = audio::WHISPER_SAMPLE_RATE as usize / 4; // 250 ms
    for chunk in samples.chunks(CHUNK) {
        vad.accept_waveform(norm.process(chunk));
        if !vad.is_empty() {
            return true;
        }
    }
    vad.flush();
    !vad.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finishing_does_not_wait_for_or_adopt_an_older_detection() {
        let live = LiveState::default();
        let old_stop = Arc::new(AtomicBool::new(false));
        let old_language = Arc::new(Mutex::new(None));
        *live.active.lock().unwrap() = Some(Handle {
            stop: old_stop.clone(), detected: old_language.clone(), stretches: None, preclean: None,
        });
        // The old native inference has not returned. Finish still releases it.
        assert_eq!(live.finish().language, None);
        assert!(old_stop.load(Ordering::Relaxed));
        *live.active.lock().unwrap() = Some(Handle {
            stop: Arc::new(AtomicBool::new(false)),
            detected: Arc::new(Mutex::new(Some("fr".into()))),
            stretches: None,
            preclean: None,
        });
        // A late result cannot supply the language of the new take.
        *old_language.lock().unwrap() = Some("en".into());
        assert_eq!(live.finish().language.as_deref(), Some("fr"));
        assert_eq!(live.finish().language, None);
    }

    fn speech(secs: f32) -> Vec<f32> {
        (0..(secs * 16_000.0) as usize).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect()
    }

    fn quiet(secs: f32) -> Vec<f32> {
        vec![0.002; (secs * 16_000.0) as usize]
    }

    fn soft_word(secs: f32) -> Vec<f32> {
        (0..(secs * 16_000.0) as usize)
            .map(|i| if i % 2 == 0 { 0.007 } else { -0.007 })
            .collect()
    }

    #[test]
    fn cuts_inside_the_first_long_pause_after_enough_speech() {
        // A long pause before 6 s of audio is skipped; the pause after 7 s cuts cleanly.
        let take = [speech(3.0), quiet(0.9), speech(3.1), quiet(1.0), speech(2.0)].concat();
        let cut = next_cut(&take, 0).expect("a pause after 7 s");
        let mut scan = PauseScan::default();
        let streamed = (0..take.len()).step_by(997).find_map(|end| {
            scan.advance(&take[scan.cursor..end], 0, MIN_STRETCH_SECS)
        });
        assert_eq!(streamed, Some(cut));
        let pause = (7.0 * 16_000.0) as usize..(8.0 * 16_000.0) as usize;
        assert!(pause.contains(&cut), "cut {cut} outside the pause {pause:?}");
        // Generous silence is left on both sides of the cut, so no word is split.
        assert!(cut - pause.start >= 4_800 && pause.end - cut >= 4_800, "cut {cut} too near an edge");
        // From there, the last two seconds are too short to be a stretch.
        assert_eq!(next_cut(&take, cut), None);
    }

    #[test]
    fn does_not_cut_too_early_too_short_or_in_silence() {
        // A long pause after only 3 s of audio isn't a stretch yet…
        assert_eq!(next_cut(&[speech(3.0), quiet(1.0)].concat(), 0), None);
        // …a natural mid-sentence breath (450 ms) is not a break…
        assert_eq!(next_cut(&[speech(7.0), quiet(0.45), speech(2.0)].concat(), 0), None);
        // …a soft unstressed word ("what", rms 0.007) between two short pauses is never cut through…
        assert_eq!(
            next_cut(&[speech(7.0), quiet(0.4), soft_word(0.2), quiet(0.4), speech(2.0)].concat(), 0),
            None
        );
        // …and audio with no speech in it is never sent alone.
        assert_eq!(next_cut(&quiet(9.0), 0), None);
        // Pauses before `from` don't count.
        let take = [speech(7.0), quiet(1.0), speech(1.0)].concat();
        assert_eq!(next_cut(&take, 120_000), None);
    }

    #[test]
    fn the_final_pass_waits_for_a_stretch_in_flight_then_takes_the_rest() {
        let stretches = Arc::new(Stretches::default());
        assert_eq!(stretches.begin(), Some(0));
        assert_eq!(stretches.begin(), None, "one stretch at a time");
        stretches.close();
        let settled = {
            let s = stretches.clone();
            std::thread::spawn(move || s.settle())
        };
        std::thread::sleep(Duration::from_millis(50));
        assert!(!settled.is_finished(), "settle must wait for the stretch in flight");
        stretches.land(48_000, Ok("Move the launch to Thursday.".into()));
        assert_eq!(settled.join().unwrap(), (48_000, "Move the launch to Thursday.".to_string()));
        assert_eq!(stretches.begin(), None, "no stretch starts after the take ended");
    }

    #[test]
    fn closed_take_rejects_late_captions_and_keeps_one_completed_result() {
        let stretches = Stretches::default();
        let engine = asr::Engine::Whisper("a".into());
        let preview = |text: &str| asr::Preview::new(&engine, None, None, vec![0.1; 1600], text.into());
        stretches.remember(preview("ready"));
        stretches.close();
        stretches.remember(preview("late"));
        let saved = stretches.take_preview().unwrap();
        assert_eq!(saved.verified(&engine, None, None, &[0.1; 1600]).as_deref(), Some("ready"));
        assert!(stretches.take_preview().is_none());
    }

    #[test]
    fn a_failed_stretch_is_left_to_the_final_pass() {
        let stretches = Stretches::default();
        stretches.begin();
        stretches.land(40_000, Ok("First part.".into()));
        assert_eq!(stretches.begin(), Some(40_000));
        stretches.land(90_000, Err("engine busy".into()));
        assert_eq!(stretches.settle(), (40_000, "First part.".to_string()));
        assert_eq!(stretches.begin(), None);
    }

    #[test]
    fn counts_only_frames_with_speech_energy() {
        let quiet = vec![0.003f32; 16_000];
        let loud: Vec<f32> = (0..16_000).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
        assert_eq!(voiced_secs(&quiet), 0.0);
        let mixed = [quiet.clone(), loud.clone()].concat();
        assert!((voiced_secs(&mixed) - 0.99).abs() < 0.01);
    }

    #[test]
    fn preclean_slot_settles_in_flight_work_and_hands_over_prior_draft() {
        let slot = Arc::new(PrecleanSlot::default());
        assert_eq!(slot.begin(), Some(None));
        assert_eq!(slot.begin(), None, "one preclean at a time");
        let waiter = {
            let s = slot.clone();
            std::thread::spawn(move || s.settle())
        };
        std::thread::sleep(Duration::from_millis(20));
        assert!(!waiter.is_finished(), "settle must wait while busy");
        slot.land("k".into(), "first part".into(), "First part.".into(), true);
        let res = waiter.join().unwrap().unwrap();
        assert_eq!(res.cleaned, "First part.");
        assert!(res.complete);
        // Next stretch receives the previous cleaned text as its prior draft.
        assert_eq!(slot.begin(), Some(Some("First part.".into())));
        slot.cancel_or_fail();
    }

    #[test]
    fn has_speech_with_vad_rejects_silence_and_room_noise_and_passes_short_words() {
        let room_noise: Vec<f32> = (0..32_000)
            .map(|i| 0.0025 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        assert!(!has_speech_with_vad(&[0.0; 32_000], None));
        assert!(!has_speech_with_vad(&room_noise, None));

        // Without VAD, sustained speech-band energy passes.
        let tone: Vec<f32> = (0..16_000)
            .map(|i| 0.02 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
            .collect();
        assert!(has_speech_with_vad(&tone, None));

        // With Silero VAD on disk, non-speech noise (even loud periodic tones)
        // is rejected while real short spoken words pass.
        if let Some(home) = std::env::var_os("HOME") {
            let vad = PathBuf::from(home)
                .join("Library/Application Support/com.unsound.app/models/silero_vad.onnx");
            if vad.exists() {
                assert!(!has_speech_with_vad(&room_noise, Some(&vad)));
                assert!(!has_speech_with_vad(&tone, Some(&vad)));

                #[cfg(target_os = "macos")]
                {
                    let tmp = tempfile::tempdir().unwrap();
                    let aiff = tmp.path().join("w.aiff");
                    let wav = tmp.path().join("w.wav");
                    let ok = std::process::Command::new("say")
                        .args(["-o", aiff.to_str().unwrap(), "Thank you."])
                        .status()
                        .is_ok_and(|s| s.success())
                        && std::process::Command::new("afconvert")
                            .args([
                                "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                                aiff.to_str().unwrap(),
                                wav.to_str().unwrap(),
                            ])
                            .status()
                            .is_ok_and(|s| s.success());
                    if ok {
                        let spoken = crate::audiofile::decode_to_samples(&wav).unwrap();
                        assert!(has_speech_with_vad(&spoken, Some(&vad)));
                        let quiet_spoken: Vec<f32> = spoken.iter().map(|&x| x * 0.08).collect();
                        assert!(has_speech_with_vad(&quiet_spoken, Some(&vad)));
                    }
                }
            }
        }
    }
}
