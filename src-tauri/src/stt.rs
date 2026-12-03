use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

mod filter;
pub(crate) use filter::{drop_wrong_script_fragment, sanitize_unscored};
use filter::{collapse_repetitions, sanitize_segment};

const SILENCE_PEAK_THRESHOLD: f32 = 0.002;
/// Below this, a background language guess is discarded and the final
/// transcription detects the language itself, as it would without one.
const LANGUAGE_MIN_PROBABILITY: f32 = 0.5;

/// Whisper is prone to dropping the first word when speech starts at sample
/// zero. A short quiet lead-in gives its speech detector enough context without
/// delaying capture or changing the duration reported to the UI.
const LEADING_SILENCE_SAMPLES: usize = 8_000; // 500 ms at 16 kHz

pub(crate) fn is_effectively_silent(samples: &[f32]) -> bool {
    samples
        .iter()
        .all(|sample| sample.abs() < SILENCE_PEAK_THRESHOLD)
}

/// Whisper's abort hook: give up once the `AtomicBool` behind `flag` is set.
unsafe extern "C" fn abort_when_set(flag: *mut std::ffi::c_void) -> bool {
    (*(flag as *const AtomicBool)).load(Ordering::Relaxed)
}

fn n_threads() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(4)
        .min(8)
}

fn configure_common_params<'a, 'b>(
    mut params: FullParams<'a, 'b>,
    n_threads: i32,
    language: Option<&'a str>,
) -> FullParams<'a, 'b> {
    params.set_n_threads(n_threads);
    params.set_language(language);
    params.set_translate(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_suppress_blank(true);
    // Suppress symbol and annotation tokens (♪, [, (...), as openai-whisper
    // does by default; cuts "[Music]"-style output on noise.
    params.set_suppress_nst(true);
    params
}

/// Decoding parameters shared by dictation calls (and `examples/stt_bench`),
/// so they cannot drift apart. Greedy, no conditioning on previous text.
pub fn decode_params<'a, 'b>(n_threads: i32, language: Option<&'a str>) -> FullParams<'a, 'b> {
    configure_common_params(
        FullParams::new(SamplingStrategy::Greedy { best_of: 1 }),
        n_threads,
        language,
    )
}

/// Meeting Whisper decoding parameters: uses lightweight beam search (beam=2)
/// for noticeably higher conversational accuracy on Metal without hurting
/// real-time speed, plus entropy/logprob/no-speech thresholds and temperature
/// fallback so noisy or muffled call segments retry instead of emitting loops
/// or silence hallucinations.
pub fn meeting_decode_params<'a, 'b>(n_threads: i32, language: Option<&'a str>) -> FullParams<'a, 'b> {
    let mut params = configure_common_params(
        FullParams::new(SamplingStrategy::BeamSearch {
            beam_size: 2,
            patience: -1.0,
        }),
        n_threads,
        language,
    );
    params.set_temperature(0.0);
    params.set_temperature_inc(0.2);
    params.set_entropy_thold(2.4);
    params.set_logprob_thold(-1.0);
    params.set_no_speech_thold(0.55);
    params
}
/// Abort `full` soon after `stop` is set. Wired directly: whisper-rs 0.16's
/// set_abort_callback_safe hands its trampoline the wrong pointer type, so the
/// closure reads garbage and aborts at once.
///
/// SAFETY: the caller keeps `stop` alive until `full` returns.
unsafe fn set_abort(params: &mut FullParams, stop: &Arc<AtomicBool>) {
    params.set_abort_callback(Some(abort_when_set));
    params.set_abort_callback_user_data(Arc::as_ptr(stop) as *mut std::ffi::c_void);
}

fn with_leading_silence(samples: &[f32]) -> Vec<f32> {
    let mut padded = Vec::with_capacity(LEADING_SILENCE_SAMPLES + samples.len());
    padded.resize(LEADING_SILENCE_SAMPLES, 0.0);
    padded.extend_from_slice(samples);
    padded
}

/// Size Whisper's encoder context to the clip length in clean multiples of 256
/// frames (so Metal keeps one compiled graph per bucket). Below 512 frames
/// (~10.2 s), Whisper Large v3 Turbo loses its end-of-speech anchor and loops.
fn dictation_audio_ctx(ctx: &WhisperContext, padded_samples: usize) -> Option<i32> {
    if ctx.n_audio_ctx() != 1500 {
        return None;
    }
    let secs = padded_samples as f64 / 16_000.0;
    if secs <= 8.5 {
        Some(512)
    } else if secs <= 13.5 {
        Some(768)
    } else if secs <= 18.5 {
        Some(1024)
    } else {
        None
    }
}

struct LoadedWhisper {
    path: String,
    /// Declared before `ctx`: cached state is dropped before its context.
    /// Holds one reusable state for sequential calls; concurrent callers
    /// allocate a fresh state instead of blocking.
    state: Mutex<Option<WhisperState>>,
    ctx: Arc<WhisperContext>,
}

struct CachedState {
    owner: Arc<LoadedWhisper>,
    state: Option<WhisperState>,
}

impl std::ops::Deref for CachedState {
    type Target = WhisperState;
    fn deref(&self) -> &Self::Target {
        self.state.as_ref().expect("state held until drop")
    }
}

impl std::ops::DerefMut for CachedState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.state.as_mut().expect("state held until drop")
    }
}

impl Drop for CachedState {
    fn drop(&mut self) {
        if let Some(ws) = self.state.take() {
            if let Ok(mut slot) = self.owner.state.lock() {
                if slot.is_none() {
                    *slot = Some(ws);
                }
            }
        }
    }
}

/// Caches the most recently used whisper model and one reusable state so
/// back-to-back dictations don't reload weights or reallocate Metal scratch
/// buffers (`create_state` costs 15–70 ms per call).
#[derive(Default)]
pub struct SttState {
    loaded: Mutex<Option<Arc<LoadedWhisper>>>,
}

impl SttState {
    /// Drop the cached model so its Metal buffers are released before
    /// ggml's static destructors run at process exit.
    pub fn clear(&self) {
        *self.loaded.lock().unwrap() = None;
    }

    fn loaded_for(&self, model_path: &Path) -> Result<Arc<LoadedWhisper>, String> {
        let key = model_path.to_string_lossy().to_string();
        let mut loaded = self.loaded.lock().unwrap();
        if let Some(entry) = loaded.as_ref() {
            if entry.path == key {
                return Ok(entry.clone());
            }
        }
        // Drop old model + state before loading another.
        *loaded = None;
        // whisper-rs defaults flash attention off (whisper.cpp itself defaults
        // it on); with Metal it cuts transcription time by 15-40%.
        let mut params = WhisperContextParameters::default();
        params.flash_attn(true);
        let ctx = WhisperContext::new_with_params(&key, params)
            .map_err(|e| format!("failed to load whisper model: {e}"))?;
        let entry = Arc::new(LoadedWhisper {
            path: key,
            state: Mutex::new(None),
            ctx: Arc::new(ctx),
        });
        *loaded = Some(entry.clone());
        Ok(entry)
    }

    fn acquire_state(&self, model_path: &Path) -> Result<(Arc<WhisperContext>, CachedState), String> {
        let owner = self.loaded_for(model_path)?;
        let ws = match owner.state.lock().unwrap().take() {
            Some(ws) => ws,
            None => owner
                .ctx
                .create_state()
                .map_err(|e| format!("failed to create whisper state: {e}"))?,
        };
        let ctx = owner.ctx.clone();
        Ok((ctx, CachedState { owner, state: Some(ws) }))
    }

    /// Preload the model and compile its Metal kernels by running one throwaway
    /// decode (at the short dictation `audio_ctx` bucket), so the first real
    /// take isn't slow.
    pub fn warmup(&self, model_path: &Path) -> Result<(), String> {
        let (ctx, mut ws) = self.acquire_state(model_path)?;
        let mut params = decode_params(1, Some("en"));
        // ~0.3s of silence is enough to build the graph and compile kernels.
        let warm = vec![0.0f32; 4800];
        if let Some(a) = dictation_audio_ctx(&ctx, warm.len()) {
            params.set_audio_ctx(a);
        }
        let _ = ws.full(params, &warm);
        Ok(())
    }
}

/// Identify the spoken language of `samples` (the first 30 s are used), for
/// passing to `transcribe` in place of auto-detection, which otherwise costs
/// Whisper a second full encoder pass on every take. `None` when the guess
/// isn't confident enough to trust.
pub fn detect_language(
    state: &SttState,
    model_path: &Path,
    samples: &[f32],
) -> Result<Option<String>, String> {
    let (ctx, mut ws) = state.acquire_state(model_path)?;
    // English-only models ignore the language anyway.
    if !ctx.is_multilingual() {
        return Ok(Some("en".into()));
    }
    // Match what `transcribe` feeds Whisper, whose own detection this replaces.
    let window = &samples[..samples.len().min(30 * 16_000)];
    let threads = n_threads() as usize;
    ws.pcm_to_mel(&with_leading_silence(window), threads)
        .map_err(|e| format!("failed to compute mel: {e}"))?;
    let (id, probs) = ws
        .lang_detect(0, threads)
        .map_err(|e| format!("language detection failed: {e}"))?;
    let p = probs.get(id as usize).copied().unwrap_or(0.0);
    let lang = whisper_rs::get_lang_str(id).map(str::to_string);
    eprintln!("[stt] detected language {lang:?} (p = {p:.2})");
    Ok(lang.filter(|_| p >= LANGUAGE_MIN_PROBABILITY))
}

pub fn transcribe(
    state: &SttState,
    model_path: &Path,
    samples: &[f32],
    language: Option<&str>,
    initial_prompt: Option<&str>,
) -> Result<String, String> {
    transcribe_until(state, model_path, samples, language, initial_prompt, None)
}

/// `transcribe`, giving up with an error soon after `stop` is set — for live
/// previews, which mustn't hold up the final pass when a take ends.
pub fn transcribe_until(
    state: &SttState,
    model_path: &Path,
    samples: &[f32],
    language: Option<&str>,
    initial_prompt: Option<&str>,
    stop: Option<Arc<AtomicBool>>,
) -> Result<String, String> {
    if samples.len() < 1600 {
        return Err("recording is too short to transcribe".into());
    }
    if is_effectively_silent(samples) {
        return Ok(String::new());
    }
    let (ctx, mut ws) = state.acquire_state(model_path)?;

    let mut params = decode_params(n_threads(), language.or(Some("auto")));
    // Bias recognition toward the user's vocabulary (names, jargon).
    if let Some(p) = initial_prompt {
        params.set_initial_prompt(p);
    }
    if let Some(stop) = stop.as_ref() {
        // SAFETY: `stop` is alive until this function returns, after `full`.
        unsafe { set_abort(&mut params, stop) };
    }

    // Dictation often begins immediately after push-to-talk is pressed. Keep
    // the captured speech intact, but move it away from the decoder's absolute
    // start boundary so the opening phonemes are not mistaken for noise.
    let padded = with_leading_silence(samples);
    if let Some(a) = dictation_audio_ctx(&ctx, padded.len()) {
        params.set_audio_ctx(a);
    }
    ws.full(params, &padded)
        .map_err(|e| format!("transcription failed: {e}"))?;

    let n = ws.full_n_segments();
    let mut text = String::new();
    for i in 0..n {
        if let Some(segment) = ws.get_segment(i) {
            let piece = segment
                .to_str_lossy()
                .map_err(|e| format!("failed to read segment {i}: {e}"))?;
            text.push_str(&sanitize_segment(&piece, segment.no_speech_probability()));
        }
    }
    // A loop can also span Whisper's segment boundaries.
    Ok(collapse_repetitions(text.trim()))
}

/// Like `transcribe`, but keeps Whisper's per-segment timestamps — the shape a
/// meeting transcript needs so the two channels (mic/system) can be interleaved
/// on a timeline. Returns `(start_ms, end_ms, text)` per non-empty segment. An
/// empty/near-silent channel yields an empty vec rather than an error.
pub fn transcribe_segments_until(
    state: &SttState, model_path: &Path, samples: &[f32], language: Option<&str>,
    initial_prompt: Option<&str>, stop: Option<Arc<AtomicBool>>,
) -> Result<Vec<(i64, i64, String)>, String> {
    if stop.as_ref().is_some_and(|s| s.load(Ordering::Relaxed)) { return Err("transcription paused".into()); }
    if samples.len() < 1600 {
        return Ok(Vec::new());
    }
    // Whisper hallucinates a repeated phrase (often in a wrong auto-detected
    // language) when fed near-silence. Skip a channel that carries no real
    // signal — e.g. a system-audio capture that didn't actually receive the
    // call — rather than emit that garbage. Real speech peaks well above this.
    let peak = samples.iter().fold(0f32, |m, &s| m.max(s.abs()));
    eprintln!("[stt] segments: {} samples, peak {peak:.4}", samples.len());
    if is_effectively_silent(samples) {
        eprintln!("[stt] channel is effectively silent — skipping to avoid hallucination");
        return Ok(Vec::new());
    }
    let (_ctx, mut ws) = state.acquire_state(model_path)?;

    let mut params = meeting_decode_params(n_threads(), language.or(Some("auto")));
    if let Some(p) = initial_prompt {
        params.set_initial_prompt(p);
    }

    if let Some(stop) = stop.as_ref() {
        // SAFETY: `stop` is alive until this function returns, after `full`.
        unsafe { set_abort(&mut params, stop) };
    }

    ws.full(params, samples)
        .map_err(|e| format!("transcription failed: {e}"))?;

    let n = ws.full_n_segments();
    let mut out = Vec::new();
    for i in 0..n {
        if let Some(segment) = ws.get_segment(i) {
            let text = sanitize_segment(
                &segment
                    .to_str_lossy()
                    .map_err(|e| format!("failed to read segment {i}: {e}"))?,
                segment.no_speech_probability(),
            );
            let text = drop_wrong_script_fragment(&text, language).trim().to_string();
            if text.is_empty() {
                continue;
            }
            // Whisper timestamps are in centiseconds (1/100 s).
            let start_ms = segment.start_timestamp() * 10;
            let end_ms = segment.end_timestamp() * 10;
            out.push((start_ms, end_ms, text));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_word_boundaries_between_segments() {
        let mut transcript = sanitize_segment(" Hello", 0.0);
        transcript.push_str(&sanitize_segment(" world", 0.0));
        assert_eq!(transcript, " Hello world");
    }

    #[test]
    fn detects_effectively_silent_audio() {
        assert!(is_effectively_silent(&[0.0, 0.001, -0.0019]));
        assert!(!is_effectively_silent(&[0.0, 0.002, -0.0019]));
    }

    #[test]
    fn dictation_padding_preserves_every_captured_sample() {
        let speech = [0.25, -0.5, 0.75];
        let padded = with_leading_silence(&speech);

        assert_eq!(padded.len(), LEADING_SILENCE_SAMPLES + speech.len());
        assert!(padded[..LEADING_SILENCE_SAMPLES]
            .iter()
            .all(|sample| *sample == 0.0));
        assert_eq!(&padded[LEADING_SILENCE_SAMPLES..], speech);
    }
}
