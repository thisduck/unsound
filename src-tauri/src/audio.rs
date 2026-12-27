use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter};

/// Whisper expects 16 kHz mono f32 samples.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordingResult {
    pub duration_secs: f32,
    pub sample_count: usize,
}

struct ActiveRecording {
    stop_tx: mpsc::Sender<()>,
    done_rx: mpsc::Receiver<()>,
    /// Set before sending `stop_tx` so the audio callback stops appending
    /// immediately without `stop_recording` blocking on CoreAudio teardown.
    stopped: Arc<AtomicBool>,
    buffer: Arc<Mutex<Vec<f32>>>,
    sample_rate: u32,
    channels: u16,
    /// Absolute raw-sample index of `buffer[0]`. Meeting recordings drop audio
    /// once it's been drained (it's on disk by then), so indices into the
    /// buffer are offset by what's been trimmed — memory stays flat for hours.
    base: usize,
    /// Absolute raw index already handed out by `drain_16k` (or incrementally
    /// resampled into `resampled_16k` for dictation).
    drained: usize,
    /// Streaming resampler for `drain_16k` and incremental dictation resampling:
    /// one continuous filter across calls, so chunk boundaries add no padding
    /// and dictation stop only processes the last few milliseconds.
    stream: Option<StreamResampler>,
    /// Incrementally resampled 16 kHz mono audio for dictation takes, so live
    /// polls and `stop_recording` never re-resample from sample zero.
    resampled_16k: Vec<f32>,
    owner: Owner,
    /// Open taps: id → absolute raw start index (frame-aligned). A tap is a
    /// slice of the running recording claimed by someone else — dictation or
    /// a spoken command during a meeting — so both can share the one mic.
    taps: Vec<(u64, usize)>,
    next_tap: u64,
}

/// Who started the recording (and so who may stop it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    Dictation,
    Meeting,
}

#[derive(Default)]
pub struct AudioState {
    active: Mutex<Option<ActiveRecording>>,
    /// CoreAudio stream teardown from the previous dictation take, awaited
    /// before opening a fresh stream so teardown stays off the stop path.
    closing: Mutex<Option<mpsc::Receiver<()>>>,
    /// The last finished recording, as 16 kHz mono samples ready for whisper.
    pub last_recording: Mutex<Vec<f32>>,
    /// A dictation take running as a tap on a meeting's recording.
    pub dictation_tap: Mutex<Option<u64>>,
    pub capture_error: Arc<Mutex<Option<String>>>,
}

/// 21-tap Blackman-windowed low-pass FIR for exact 48 kHz → 16 kHz (3:1)
/// decimation (cutoff 7.44 kHz, unity DC gain, zero table-init overhead).
const DECIM3_TAPS: [f32; 21] = [
    -0.000_074_31,
     0.000_706_88,
     0.003_224_13,
     0.003_701_70,
    -0.006_146_43,
    -0.026_058_88,
    -0.031_342_95,
     0.017_037_78,
     0.129_323_83,
     0.254_614_68,
     0.310_027_13,
     0.254_614_68,
     0.129_323_83,
     0.017_037_78,
    -0.031_342_95,
    -0.026_058_88,
    -0.006_146_43,
     0.003_701_70,
     0.003_224_13,
     0.000_706_88,
    -0.000_074_31,
];

/// Fast exact 3:1 decimator (48 kHz → 16 kHz) with continuous overlap state.
struct Decimator3 {
    /// Holds 10 samples of leading history + unprocessed input.
    buf: Vec<f32>,
}

impl Decimator3 {
    const HALF: usize = DECIM3_TAPS.len() / 2; // 10

    fn new() -> Self {
        Self { buf: vec![0.0; Self::HALF] }
    }

    fn push(&mut self, mono: &[f32]) -> Vec<f32> {
        self.buf.extend_from_slice(mono);
        let taps = DECIM3_TAPS.len();
        if self.buf.len() < taps {
            return Vec::new();
        }
        let n_out = (self.buf.len() - taps) / 3 + 1;
        let mut out = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let s = &self.buf[i * 3..i * 3 + taps];
            let mut acc = 0.0f32;
            for k in 0..taps {
                acc += s[k] * DECIM3_TAPS[k];
            }
            out.push(acc);
        }
        self.buf.drain(..n_out * 3);
        out
    }

    fn flush(&mut self) -> Vec<f32> {
        let tail = self.buf.len().saturating_sub(Self::HALF);
        if tail == 0 {
            return Vec::new();
        }
        let keep = tail / 3;
        if keep == 0 {
            self.buf.truncate(Self::HALF);
            return Vec::new();
        }
        let pad = vec![0.0f32; Self::HALF + 3];
        let mut out = self.push(&pad);
        out.truncate(keep);
        out
    }
}

enum ResamplerKind {
    PassThrough,
    Decim3(Decimator3),
    Sinc(rubato::SincFixedIn<f32>),
}

/// A continuous downmix + resample to 16 kHz mono. Input that doesn't fill a
/// whole resampler chunk waits for the next call instead of being padded.
struct StreamResampler {
    kind: ResamplerKind,
    pending: Vec<f32>,
}

const STREAM_CHUNK: usize = 1024;

impl StreamResampler {
    fn new(from: u32) -> Result<Self, String> {
        let kind = if from == WHISPER_SAMPLE_RATE {
            ResamplerKind::PassThrough
        } else if from == WHISPER_SAMPLE_RATE * 3 {
            ResamplerKind::Decim3(Decimator3::new())
        } else {
            ResamplerKind::Sinc(new_resampler(from, WHISPER_SAMPLE_RATE, STREAM_CHUNK)?)
        };
        Ok(Self {
            kind,
            pending: Vec::new(),
        })
    }

    fn push(&mut self, mono: &[f32]) -> Vec<f32> {
        use rubato::Resampler;
        match &mut self.kind {
            ResamplerKind::PassThrough => mono.to_vec(),
            ResamplerKind::Decim3(d) => d.push(mono),
            ResamplerKind::Sinc(r) => {
                self.pending.extend_from_slice(mono);
                let mut out = Vec::new();
                let mut pos = 0;
                while pos + STREAM_CHUNK <= self.pending.len() {
                    match r.process(&[&self.pending[pos..pos + STREAM_CHUNK]], None) {
                        Ok(frames) => out.extend_from_slice(&frames[0]),
                        Err(e) => eprintln!("[audio] resample failed: {e}"),
                    }
                    pos += STREAM_CHUNK;
                }
                self.pending.drain(..pos);
                out
            }
        }
    }
}

/// Names of available input devices, for the microphone picker.
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    host.input_devices()
        .map(|devices| devices.filter_map(|d| d.description().ok().map(|desc| desc.name().to_string())).collect())
        .unwrap_or_default()
}

/// Resolve a device by name, falling back to the system default when the
/// name is empty or no longer present (e.g. an unplugged USB mic).
fn input_device(host: &cpal::Host, name: &str) -> Option<cpal::Device> {
    if !name.is_empty() {
        if let Ok(mut devices) = host.input_devices() {
            if let Some(d) = devices.find(|d| d.description().map(|desc| desc.name() == name).unwrap_or(false)) {
                return Some(d);
            }
        }
    }
    host.default_input_device()
}

pub fn start_recording(
    app: AppHandle,
    state: &AudioState,
    device_name: String,
    owner: Owner,
) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    if owner == Owner::Dictation {
        crate::personal::cancel();
    }
    // Wait for any previous dictation stream to finish tearing down on
    // CoreAudio before opening a fresh one.
    if let Some(prev) = state.closing.lock().unwrap().take() {
        let _ = prev.recv_timeout(std::time::Duration::from_secs(2));
    }
    let mut active = state.active.lock().unwrap();
    if active.is_some() {
        return Err("already recording".into());
    }

    let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let stopped = Arc::new(AtomicBool::new(false));
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    // The cpal stream is !Send, so it lives on its own thread; this channel
    // reports the negotiated stream config (or an error) back to us.
    let (config_tx, config_rx) = mpsc::channel::<Result<(u32, u16), String>>();

    let thread_buffer = buffer.clone();
    let thread_stopped = stopped.clone();
    let failure = state.capture_error.clone();
    *failure.lock().unwrap() = None;
    std::thread::spawn(move || {
        let build = || -> Result<(cpal::Stream, u32, u16), String> {
            let host = cpal::default_host();
            let device = input_device(&host, &device_name)
                .ok_or("no microphone found (check input devices and permissions)")?;
            let config = device.default_input_config().map_err(|e| e.to_string())?;
            let sample_rate = config.sample_rate();
            let channels = config.channels();
            let failure = failure.clone();
            let err_fn = move |e| { *failure.lock().unwrap() = Some(format!("{e}")); };

            // Emit a level event roughly every 50 ms so the UI can show a meter.
            let emit_every = (sample_rate as usize * channels as usize) / 20;
            let mut since_emit = 0usize;
            let app = app.clone();
            let buf = thread_buffer.clone();
            let stp = thread_stopped.clone();

            let stream = match config.sample_format() {
                cpal::SampleFormat::F32 => device
                    .build_input_stream(
                        config.clone().into(),
                        move |data: &[f32], _: &_| {
                            if stp.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut buf = buf.lock().unwrap();
                            buf.extend_from_slice(data);
                            since_emit += data.len();
                            if since_emit >= emit_every {
                                since_emit = 0;
                                let rms = (data.iter().map(|s| s * s).sum::<f32>()
                                    / data.len().max(1) as f32)
                                    .sqrt();
                                let _ = app.emit("audio-level", rms);
                            }
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())?,
                cpal::SampleFormat::I16 => device
                    .build_input_stream(
                        config.clone().into(),
                        move |data: &[i16], _: &_| {
                            if stp.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut buf = buf.lock().unwrap();
                            buf.extend(data.iter().map(|&s| s as f32 / i16::MAX as f32));
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())?,
                cpal::SampleFormat::U16 => device
                    .build_input_stream(
                        config.clone().into(),
                        move |data: &[u16], _: &_| {
                            if stp.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut buf = buf.lock().unwrap();
                            buf.extend(
                                data.iter()
                                    .map(|&s| (s as f32 - 32768.0) / 32768.0),
                            );
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())?,
                other => return Err(format!("unsupported sample format: {other:?}")),
            };
            stream.play().map_err(|e| e.to_string())?;
            Ok((stream, sample_rate, channels))
        };

        match build() {
            Ok((stream, sample_rate, channels)) => {
                let _ = config_tx.send(Ok((sample_rate, channels)));
                // Keep the stream alive until stop is requested.
                let _ = stop_rx.recv();
                drop(stream);
                let _ = done_tx.send(());
            }
            Err(e) => {
                let _ = config_tx.send(Err(e));
            }
        }
    });

    let (sample_rate, channels) = config_rx
        .recv()
        .map_err(|_| "audio thread died before reporting a config".to_string())??;

    *active = Some(ActiveRecording {
        stop_tx,
        done_rx,
        stopped,
        buffer,
        sample_rate,
        channels,
        base: 0,
        drained: 0,
        stream: None,
        resampled_16k: Vec::new(),
        owner,
        taps: Vec::new(),
        next_tap: 1,
    });
    Ok(())
}

/// Who owns the running recording, if any.
pub fn owner(state: &AudioState) -> Option<Owner> {
    state.active.lock().unwrap().as_ref().map(|r| r.owner)
}

/// Pull the audio captured since the last call, as 16 kHz mono ready for
/// Whisper — the mic side of live meeting transcription. Returns empty when
/// not recording or nothing new has arrived. Resampling is continuous across
/// calls, so the returned stream has exactly the recording's timeline.
/// Meeting recordings then forget the drained audio (unless a tap still
/// needs it), keeping memory flat however long the meeting runs.
pub fn drain_16k(state: &AudioState) -> Vec<f32> {
    let mut active = state.active.lock().unwrap();
    let Some(rec) = active.as_mut() else {
        return Vec::new();
    };
    drain_recording(rec)
}

fn drain_recording(rec: &mut ActiveRecording) -> Vec<f32> {
    let mut raw = rec.buffer.lock().unwrap();
    let end = rec.base + raw.len();
    if end <= rec.drained {
        return Vec::new();
    }
    // cpal callback buffers are frame-aligned, so `raw.len()` is always a whole
    // number of frames — no mid-frame split to worry about.
    let slice = raw[rec.drained - rec.base..].to_vec();
    rec.drained = end;
    if rec.owner == Owner::Meeting {
        let keep_from = rec
            .taps
            .iter()
            .map(|(_, start)| *start)
            .min()
            .unwrap_or(rec.drained)
            .min(rec.drained);
        if keep_from > rec.base {
            raw.drain(..keep_from - rec.base);
            rec.base = keep_from;
        }
    }
    drop(raw);
    let channels = rec.channels;
    if rec.stream.is_none() {
        match StreamResampler::new(rec.sample_rate) {
            Ok(s) => rec.stream = Some(s),
            Err(e) => {
                eprintln!("[audio] {e}");
                return Vec::new();
            }
        }
    }
    let mono = downmix(&slice, channels);
    rec.stream.as_mut().map(|s| s.push(&mono)).unwrap_or_default()
}

/// Claim the audio from now on as a separate take while the recording keeps
/// running (dictation or a spoken command during a meeting). Returns the tap
/// id and where it starts on the 16 kHz timeline, in ms.
pub fn tap_begin(state: &AudioState) -> Result<(u64, i64), String> {
    let mut active = state.active.lock().unwrap();
    let rec = active.as_mut().ok_or("not recording")?;
    let len = rec.buffer.lock().unwrap().len();
    let start = rec.base + len;
    let id = rec.next_tap;
    rec.next_tap += 1;
    rec.taps.push((id, start));
    let ms = frames_to_ms(start / rec.channels.max(1) as usize, rec.sample_rate);
    Ok((id, ms))
}

/// The tap's audio so far (16 kHz mono) without ending it — live captions.
pub fn tap_snapshot(state: &AudioState, id: u64) -> Vec<f32> {
    let active = state.active.lock().unwrap();
    let Some(rec) = active.as_ref() else {
        return Vec::new();
    };
    let Some((_, start)) = rec.taps.iter().find(|(t, _)| *t == id).copied() else {
        return Vec::new();
    };
    let raw = rec.buffer.lock().unwrap();
    let slice = raw[start.saturating_sub(rec.base).min(raw.len())..].to_vec();
    let (rate, channels) = (rec.sample_rate, rec.channels);
    drop(raw);
    drop(active);
    resample(&downmix(&slice, channels), rate, WHISPER_SAMPLE_RATE).unwrap_or_default()
}

/// End a tap: its audio as 16 kHz mono, plus where it ended (ms on the
/// recording's timeline).
pub fn tap_end(state: &AudioState, id: u64) -> Result<(Vec<f32>, i64), String> {
    let mut active = state.active.lock().unwrap();
    let rec = active.as_mut().ok_or("not recording")?;
    let idx = rec
        .taps
        .iter()
        .position(|(t, _)| *t == id)
        .ok_or("that take already ended")?;
    let (_, start) = rec.taps.remove(idx);
    let raw = rec.buffer.lock().unwrap();
    let end = rec.base + raw.len();
    let slice = raw[start.saturating_sub(rec.base).min(raw.len())..].to_vec();
    let (rate, channels) = (rec.sample_rate, rec.channels);
    drop(raw);
    let end_ms = frames_to_ms(end / channels.max(1) as usize, rate);
    drop(active);
    let samples = resample(&downmix(&slice, channels), rate, WHISPER_SAMPLE_RATE)?;
    Ok((samples, end_ms))
}

/// Where the recording is now on its 16 kHz timeline, in ms.
pub fn position_ms(state: &AudioState) -> Option<i64> {
    let active = state.active.lock().unwrap();
    let rec = active.as_ref()?;
    let len = rec.buffer.lock().unwrap().len();
    Some(frames_to_ms((rec.base + len) / rec.channels.max(1) as usize, rec.sample_rate))
}

fn frames_to_ms(frames: usize, rate: u32) -> i64 {
    (frames as i64 * 1000) / rate.max(1) as i64
}

/// Hand a meeting's recording over to the dictation take tapping it: the
/// meeting is ending, but the take isn't, so the stream keeps running and the
/// take's later `stop_recording` ends it normally, from where the tap began.
/// Returns false when there's no dictation tap to hand over to.
pub fn hand_over_to_dictation(state: &AudioState) -> bool {
    let Some(tap) = state.dictation_tap.lock().unwrap().take() else {
        return false;
    };
    let mut active = state.active.lock().unwrap();
    let Some(rec) = active.as_mut() else {
        return false;
    };
    let Some(idx) = rec.taps.iter().position(|(t, _)| *t == tap) else {
        return false;
    };
    let (_, start) = rec.taps.remove(idx);
    let mut raw = rec.buffer.lock().unwrap();
    let cut = start.saturating_sub(rec.base).min(raw.len());
    raw.drain(..cut);
    drop(raw);
    rec.base = 0;
    rec.drained = 0;
    rec.stream = None;
    rec.resampled_16k.clear();
    rec.owner = Owner::Dictation;
    rec.taps.clear();
    true
}

/// A copy of the *entire* audio captured so far, as 16 kHz mono — for live
/// dictation captions and stretch cutting. Incrementally resamples only newly
/// arrived audio so neither live polls nor `stop_recording` re-process the
/// recording from sample zero. Empty when not recording.
pub fn snapshot_16k(state: &AudioState) -> Vec<f32> {
    snapshot_from(state, 0)
}

/// Copy only the unprocessed suffix for the live worker.
pub fn snapshot_from(state: &AudioState, from: usize) -> Vec<f32> {
    // Dictating during a meeting: the take is just the tapped slice.
    if let Some(tap) = *state.dictation_tap.lock().unwrap() {
        let samples = tap_snapshot(state, tap);
        return if from == 0 { samples } else { samples.get(from..).unwrap_or_default().to_vec() };
    }
    let mut active = state.active.lock().unwrap();
    let Some(rec) = active.as_mut() else {
        return Vec::new();
    };
    let newly_resampled = drain_recording(rec);
    rec.resampled_16k.extend_from_slice(&newly_resampled);
    rec.resampled_16k.get(from..).unwrap_or_default().to_vec()
}

/// Normal minimum time to keep the mic open after a non-cancelled dictation stop so
/// CoreAudio's in-flight hardware/HAL buffer and the user's release syllable
/// arrive before the callback stops.
const STOP_TAIL_MIN: std::time::Duration = std::time::Duration::from_millis(180);
/// Maximum trailing window when speech is still active as the user lifts the key.
const STOP_TAIL_MAX: std::time::Duration = std::time::Duration::from_millis(450);
const STOP_TAIL_POLL: std::time::Duration = std::time::Duration::from_millis(25);
const STOP_TAIL_WINDOW_MS: usize = 100;
/// AC RMS threshold above steady laptop room tone (~0.0012–0.0027) so trailing
/// silence stops at `STOP_TAIL_MIN` while active final words extend smoothly.
const STOP_TAIL_VOICE_RMS: f32 = 0.006;

/// Briefly keep the microphone open after a non-cancelled dictation stop so
/// CoreAudio's in-flight buffer and any final syllable spoken as the user lifts
/// their thumb arrive before `stop_recording` / `tap_end` drains the buffer.
pub fn wait_for_trailing_audio(state: &AudioState) {
    wait_for_trailing_audio_with(state, STOP_TAIL_MIN, STOP_TAIL_MAX, STOP_TAIL_POLL);
}

fn trailing_audio_snapshot(state: &AudioState, release: Option<usize>) -> Option<(usize, usize, f32, bool)> {
    let active = state.active.lock().unwrap();
    let rec = active.as_ref()?;
    let raw = rec.buffer.lock().unwrap();
    let total = rec.base + raw.len();
    let window = (rec.sample_rate as usize * STOP_TAIL_WINDOW_MS / 1000)
        * rec.channels.max(1) as usize;
    let slice = if window == 0 || raw.is_empty() {
        &[][..]
    } else {
        let start = raw.len().saturating_sub(window);
        &raw[start..]
    };
    let rms = if slice.is_empty() {
        0.0
    } else {
        let mean = slice.iter().map(|&s| s as f64).sum::<f64>() / slice.len() as f64;
        let var = slice
            .iter()
            .map(|&s| {
                let d = s as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / slice.len() as f64;
        var.sqrt() as f32
    };
    // Only shorten the hold after 300 ms of silence before release and
    // a full fresh hardware window afterwards. Check every intervening sample.
    let silent = rec.owner == Owner::Dictation && window > 0 && release.is_some_and(|start| {
        start >= rec.base + 3 * window && total >= start + window
            && crate::stt::is_effectively_silent(&raw[start - rec.base - 3 * window..])
    });
    Some((total, window, rms, silent))
}

fn wait_for_trailing_audio_with(
    state: &AudioState,
    min_tail: std::time::Duration,
    max_tail: std::time::Duration,
    poll: std::time::Duration,
) {
    let started = std::time::Instant::now();
    poll_trailing_audio(state, min_tail, max_tail, poll, || started.elapsed(), std::thread::sleep);
}

fn poll_trailing_audio(
    state: &AudioState,
    min_tail: std::time::Duration,
    max_tail: std::time::Duration,
    poll: std::time::Duration,
    elapsed: impl Fn() -> std::time::Duration,
    mut wait: impl FnMut(std::time::Duration),
) {
    let Some((start_len, window, _, _)) = trailing_audio_snapshot(state, None) else {
        return;
    };
    loop {
        if state.capture_error.lock().unwrap().is_some() {
            return;
        }
        let elapsed = elapsed();
        let Some((len, _, rms, silent)) = trailing_audio_snapshot(state, Some(start_len)) else {
            return;
        };
        if elapsed >= max_tail || (silent && elapsed >= std::time::Duration::from_millis(STOP_TAIL_WINDOW_MS as u64)) {
            return;
        }
        // A delayed callback can leave only pre-release silence in the buffer.
        // Require a fresh quiet window before ending early.
        if elapsed >= min_tail && len >= start_len + window && rms < STOP_TAIL_VOICE_RMS {
            return;
        }
        let remaining = if elapsed < min_tail {
            (min_tail - elapsed).min(poll)
        } else {
            (max_tail - elapsed).min(poll)
        };
        wait(remaining);
    }
}

pub fn stop_recording(state: &AudioState) -> Result<RecordingResult, String> {
    let mut rec = {
        let mut active = state.active.lock().unwrap();
        match active.as_ref().map(|r| r.owner) {
            None => return Err("not recording".into()),
            // Never let a dictation stop end a meeting's capture.
            Some(Owner::Meeting) => return Err("the microphone is recording a meeting".into()),
            Some(Owner::Dictation) => active.take().expect("checked above"),
        }
    };

    // Stop the callback immediately and let CoreAudio tear down the stream off
    // the critical path (`start_recording` awaits it before opening another).
    rec.stopped.store(true, Ordering::Relaxed);
    let _ = rec.stop_tx.send(());

    let tail = drain_recording(&mut rec);
    let mut samples = std::mem::take(&mut rec.resampled_16k);
    samples.extend_from_slice(&tail);
    if let Some(rest) = flush_recording(&mut rec) {
        samples.extend_from_slice(&rest);
    }
    *state.closing.lock().unwrap() = Some(rec.done_rx);

    let result = RecordingResult {
        duration_secs: samples.len() as f32 / WHISPER_SAMPLE_RATE as f32,
        sample_count: samples.len(),
    };
    *state.last_recording.lock().unwrap() = samples;
    Ok(result)
}

/// End a meeting's mic capture, returning the last undrained audio (16 kHz,
/// including what was waiting inside the resampler) for the final VAD flush.
/// If a dictation take is tapping the mic, the stream is handed to it instead
/// of stopped, so the take can finish.
pub fn stop_meeting_recording(state: &AudioState) -> Vec<f32> {
    if owner(state) != Some(Owner::Meeting) {
        return Vec::new();
    }
    let mut tail = Vec::new();
    if state.dictation_tap.lock().unwrap().is_some() {
        tail = drain_16k(state);
        if let Some(rest) = flush_stream(state) { tail.extend(rest); }
        if hand_over_to_dictation(state) { return tail; }
    }
    let mut active = state.active.lock().unwrap();
    let Some(rec) = active.as_mut().filter(|r|r.owner == Owner::Meeting) else { return tail };
    let _ = rec.stop_tx.send(());
    let _ = rec.done_rx.recv_timeout(std::time::Duration::from_secs(5));
    // Drain AFTER the producer stops: its final callback may arrive while
    // shutdown is in progress. Keep the recorder slot reserved through this.
    tail.extend(drain_recording(rec));
    if let Some(rest) = flush_recording(rec) { tail.extend(rest); }
    active.take();
    tail
}

#[cfg(test)]
mod reliability_tests {
    use super::*;

    // Inject the same buffer/channels used by CPAL, with its producer gone.
    // These tests do not pretend to emulate a physical USB device reconnect.
    fn disconnected(state: &AudioState) -> Arc<Mutex<Vec<f32>>> {
        let (stop_tx, _) = mpsc::channel();
        let (_, done_rx) = mpsc::channel();
        let buffer = Arc::new(Mutex::new(Vec::new()));
        *state.active.lock().unwrap() = Some(ActiveRecording {
            stop_tx,
            done_rx,
            stopped: Arc::new(AtomicBool::new(false)),
            buffer: buffer.clone(),
            sample_rate: 16_000,
            channels: 1,
            base: 0,
            drained: 0,
            stream: None,
            resampled_16k: Vec::new(),
            owner: Owner::Meeting,
            taps: Vec::new(),
            next_tap: 0,
        });
        buffer
    }

    #[test]
    fn queued_dictations_keep_their_audio_when_the_next_recording_finishes() {
        use crate::dictation::{PendingTakes, RecordedTake};
        let state = AudioState::default();
        let pending = PendingTakes::default();
        for (id, sample, language) in [("first", 0.25, "en"), ("second", 0.5, "fr")] {
            let buffer = disconnected(&state);
            state.active.lock().unwrap().as_mut().unwrap().owner = Owner::Dictation;
            buffer.lock().unwrap().extend([sample; 8000]);
            assert_eq!(stop_recording(&state).unwrap().sample_count, 8000);
            pending.insert(id.into(), RecordedTake {
                samples: state.last_recording.lock().unwrap().clone(),
                language: Some(language.into()),
                stretches: None,
            });
        }
        // The shared replay buffer now holds the second take. The queued
        // first take must still transcribe its own audio and language.
        assert_eq!(*state.last_recording.lock().unwrap(), vec![0.5; 8000]);
        let first = pending.take("first").unwrap();
        assert_eq!(first.samples, vec![0.25; 8000]);
        assert_eq!(first.language.as_deref(), Some("en"));
        let second = pending.take("second").unwrap();
        assert_eq!(second.samples, vec![0.5; 8000]);
        assert_eq!(second.language.as_deref(), Some("fr"));
        assert!(pending.take("first").is_err());
    }

    #[test]
    fn caption_reuse_checks_the_drained_recording_including_late_audio() {
        use crate::asr::{caption_input, Engine, Preview};
        let engine = Engine::Whisper("model".into());
        for (late, expected) in [(0.0, Some("hello")), (0.01, None)] {
            let state = AudioState::default();
            let buffer = disconnected(&state);
            state.active.lock().unwrap().as_mut().unwrap().owner = Owner::Dictation;
            buffer.lock().unwrap().extend([0.1, -0.1].repeat(4000));
            buffer.lock().unwrap().extend([0.; 3200]);
            let live = snapshot_16k(&state);
            let preview = Preview::new(&engine, None, None, caption_input(&live).to_vec(), "hello".into()).unwrap();
            buffer.lock().unwrap().extend([late; 1600]);
            assert_eq!(snapshot_from(&state, live.len()), vec![late; 1600]);
            stop_recording(&state).unwrap();
            let saved = state.last_recording.lock().unwrap();
            assert_eq!(saved.len(), 12800);
            assert_eq!(preview.verified(&engine, None, None, caption_input(&saved)).as_deref(), expected);
        }
    }

    #[test]
    fn shutdown_keeps_samples_from_the_final_device_callback() {
        let state = AudioState::default();
        let buffer = disconnected(&state);
        let (stop_tx, stop_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        {
            let mut active = state.active.lock().unwrap();
            let rec = active.as_mut().unwrap();
            rec.stop_tx = stop_tx;
            rec.done_rx = done_rx;
        }
        let producer = std::thread::spawn(move || {
            stop_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
            buffer.lock().unwrap().extend([0.75; 160]);
            done_tx.send(()).unwrap();
        });
        assert_eq!(stop_meeting_recording(&state), vec![0.75;160]);
        producer.join().unwrap();
        assert!(stop_meeting_recording(&state).is_empty());
    }

    #[test]
    fn disconnected_producer_drains_tail_once_and_releases_recording() {
        let state = AudioState::default();
        let buffer = disconnected(&state);
        buffer.lock().unwrap().extend([0.25; 1600]);
        assert_eq!(drain_16k(&state), vec![0.25; 1600]);
        buffer.lock().unwrap().extend([0.5; 800]);
        assert_eq!(stop_meeting_recording(&state), vec![0.5; 800]);
        assert!(stop_meeting_recording(&state).is_empty());
        assert_eq!(owner(&state), None);
        let next = disconnected(&state);
        next.lock().unwrap().extend([0.75; 400]);
        assert_eq!(stop_meeting_recording(&state), vec![0.75; 400]);
    }

    #[test]
    fn capture_buffer_is_trimmed_and_dictation_cannot_stop_a_meeting() {
        let state = AudioState::default();
        let buffer = disconnected(&state);
        for _ in 0..120 {
            buffer.lock().unwrap().extend([0.25; 16_000]);
            assert_eq!(drain_16k(&state).len(), 16_000);
            assert!(buffer.lock().unwrap().is_empty());
        }
        assert_eq!(position_ms(&state), Some(120_000));
        assert!(stop_recording(&state).is_err());
        assert_eq!(owner(&state), Some(Owner::Meeting));
        stop_meeting_recording(&state);
    }

    #[test]
    fn meeting_stop_preserves_an_active_dictation_tap_after_disconnect() {
        let state = AudioState::default();
        let buffer = disconnected(&state);
        buffer.lock().unwrap().extend([0.25; 1600]);
        drain_16k(&state);
        let (tap, _) = tap_begin(&state).unwrap();
        *state.dictation_tap.lock().unwrap() = Some(tap);
        buffer.lock().unwrap().extend([0.5; 800]);
        assert_eq!(stop_meeting_recording(&state), vec![0.5; 800]);
        assert_eq!(owner(&state), Some(Owner::Dictation));
        assert_eq!(stop_recording(&state).unwrap().sample_count, 800);
        assert_eq!(*state.last_recording.lock().unwrap(), vec![0.5; 800]);
    }

    #[test]
    fn early_stop_requires_silence_across_release_and_fresh_audio() {
        use std::time::Duration;
        for (before, after, expected_ms) in [(0., 0., 100), (0.01, 0., 180), (0., 0.01, 180)] {
            let state = AudioState::default();
            let buffer = disconnected(&state);
            state.active.lock().unwrap().as_mut().unwrap().owner = Owner::Dictation;
            buffer.lock().unwrap().extend([before; 4800]);
            let clock = std::cell::Cell::new(Duration::ZERO);
            poll_trailing_audio(&state, STOP_TAIL_MIN, STOP_TAIL_MAX, STOP_TAIL_POLL, || clock.get(), |dt| {
                clock.set(clock.get() + dt);
                buffer.lock().unwrap().extend([after; 400]);
            });
            assert_eq!(clock.get(), Duration::from_millis(expected_ms));
        }
    }

    #[test]
    fn delayed_final_callback_reaches_the_saved_dictation() {
        let state = AudioState::default();
        let buffer = disconnected(&state);
        state.active.lock().unwrap().as_mut().unwrap().owner = Owner::Dictation;
        buffer.lock().unwrap().extend([0.0; 1600]);
        let clock = std::cell::Cell::new(std::time::Duration::ZERO);
        poll_trailing_audio(&state, STOP_TAIL_MIN, STOP_TAIL_MAX, STOP_TAIL_POLL, || clock.get(), |dt| {
            let now = clock.get() + dt;
            clock.set(now);
            if now == STOP_TAIL_MIN + STOP_TAIL_POLL {
                buffer.lock().unwrap().extend([0.1, -0.1].repeat(800));
            } else if now > STOP_TAIL_MIN + STOP_TAIL_POLL {
                buffer.lock().unwrap().extend([0.0; 1600]);
            }
            assert!(now <= STOP_TAIL_MAX);
        });
        stop_recording(&state).unwrap();
        assert!(state.last_recording.lock().unwrap().contains(&0.1));
        assert!(clock.get() < STOP_TAIL_MAX);
    }

    #[test]
    fn trailing_audio_wait_stops_at_min_when_quiet_and_extends_while_speaking() {
        use std::time::{Duration, Instant};

        // Case 1: trailing audio is quiet -> stops right around min_tail.
        let state = Arc::new(AudioState::default());
        let buffer = disconnected(&state);
        state.active.lock().unwrap().as_mut().unwrap().owner = Owner::Dictation;
        let stop_feed = Arc::new(AtomicBool::new(false));
        let (b, sf) = (buffer.clone(), stop_feed.clone());
        let feeder = std::thread::spawn(move || {
            while !sf.load(Ordering::Relaxed) {
                b.lock().unwrap().extend([0.001; 400]); // room noise
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let t0 = Instant::now();
        wait_for_trailing_audio_with(
            &state,
            Duration::from_millis(40),
            Duration::from_millis(200),
            Duration::from_millis(10),
        );
        let quiet_elapsed = t0.elapsed();
        stop_feed.store(true, Ordering::Relaxed);
        feeder.join().unwrap();
        assert!(
            quiet_elapsed >= Duration::from_millis(35) && quiet_elapsed < Duration::from_millis(120),
            "quiet stop should finish near min_tail, took {quiet_elapsed:?}"
        );

        // Case 2: active speech continues past min_tail, then goes quiet -> captures
        // the trailing speech and exits before max_tail.
        let state2 = Arc::new(AudioState::default());
        let buffer2 = disconnected(&state2);
        state2.active.lock().unwrap().as_mut().unwrap().owner = Owner::Dictation;
        let stop_feed2 = Arc::new(AtomicBool::new(false));
        let (b2, sf2) = (buffer2.clone(), stop_feed2.clone());
        let feeder2 = std::thread::spawn(move || {
            let start = Instant::now();
            while !sf2.load(Ordering::Relaxed) {
                if start.elapsed() < Duration::from_millis(90) {
                    // Alternating +/-0.1 speech-level energy.
                    let chunk: Vec<f32> = (0..400).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
                    b2.lock().unwrap().extend(chunk);
                } else {
                    b2.lock().unwrap().extend([0.001; 400]);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let t1 = Instant::now();
        wait_for_trailing_audio_with(
            &state2,
            Duration::from_millis(40),
            Duration::from_millis(350),
            Duration::from_millis(10),
        );
        let speech_elapsed = t1.elapsed();
        stop_feed2.store(true, Ordering::Relaxed);
        feeder2.join().unwrap();
        assert!(
            speech_elapsed >= Duration::from_millis(90) && speech_elapsed < Duration::from_millis(300),
            "active speech should extend past min_tail and stop once quiet, took {speech_elapsed:?}"
        );
        let res = stop_recording(&state2).unwrap();
        assert!(res.sample_count > 3_200, "trailing speech samples must be retained");
    }
}

/// Push the resampler's held-back input through (zero-padded) at the end.
fn flush_stream(state: &AudioState) -> Option<Vec<f32>> {
    let mut active = state.active.lock().unwrap();
    let rec = active.as_mut()?;
    flush_recording(rec)
}

fn flush_recording(rec: &mut ActiveRecording) -> Option<Vec<f32>> {
    use rubato::Resampler;
    let rate = rec.sample_rate;
    let stream = rec.stream.as_mut()?;
    match &mut stream.kind {
        ResamplerKind::PassThrough => None,
        ResamplerKind::Decim3(d) => {
            let out = d.flush();
            (!out.is_empty()).then_some(out)
        }
        ResamplerKind::Sinc(r) => {
            let pending = std::mem::take(&mut stream.pending);
            if pending.is_empty() {
                return None;
            }
            let out = r.process_partial(Some(&[&pending[..]]), None).ok()?;
            // Padding produced output past the real input; keep only its share.
            let keep = pending.len() * WHISPER_SAMPLE_RATE as usize / rate.max(1) as usize;
            Some(out[0][..keep.min(out[0].len())].to_vec())
        }
    }
}

fn downmix(samples: &[f32], channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    let ch = channels as usize;
    samples
        .chunks_exact(ch)
        .map(|frame| frame.iter().sum::<f32>() / ch as f32)
        .collect()
}

fn resample(input: &[f32], from: u32, to: u32) -> Result<Vec<f32>, String> {
    if from == to || input.is_empty() {
        return Ok(input.to_vec());
    }
    if from == to * 3 {
        let mut d = Decimator3::new();
        let mut out = d.push(input);
        out.extend_from_slice(&d.flush());
        return Ok(out);
    }
    use rubato::Resampler;
    let chunk = 1024;
    let mut resampler = new_resampler(from, to, chunk)?;

    let mut out = Vec::with_capacity(input.len() * to as usize / from as usize + chunk);
    let mut pos = 0;
    while pos + chunk <= input.len() {
        let frames = resampler
            .process(&[&input[pos..pos + chunk]], None)
            .map_err(|e| e.to_string())?;
        out.extend_from_slice(&frames[0]);
        pos += chunk;
    }
    if pos < input.len() {
        let frames = resampler
            .process_partial(Some(&[&input[pos..]]), None)
            .map_err(|e| e.to_string())?;
        out.extend_from_slice(&frames[0]);
    }
    Ok(out)
}

fn new_resampler(from: u32, to: u32, chunk: usize) -> Result<rubato::SincFixedIn<f32>, String> {
    use rubato::{SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    SincFixedIn::<f32>::new(to as f64 / from as f64, 2.0, params, chunk, 1).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draining in uneven pieces must produce the same timeline as one pass:
    /// no padding at chunk boundaries (the old per-drain resampler added
    /// ~0.12%, i.e. seconds per hour).
    #[test]
    fn stream_resampler_keeps_the_timeline() {
        let mut s = StreamResampler::new(48_000).unwrap();
        let mut out = 0usize;
        let mut fed = 0usize;
        for i in 0..600 {
            // Irregular drain sizes, like 1 s polls of 512-frame callbacks.
            let n = if i % 2 == 0 { 48_512 } else { 47_488 };
            out += s.push(&vec![0.1; n]).len();
            fed += n;
        }
        let expected = fed / 3;
        let diff = expected as i64 - out as i64;
        // Only what's still waiting inside the filter may be missing.
        assert!((0..=STREAM_CHUNK as i64).contains(&diff), "diff {diff}");
    }

    #[test]
    fn decimator3_preserves_dc_and_speech_sine_and_streaming_matches_oneshot() {
        let input: Vec<f32> = (0..48_000)
            .map(|i| 0.3 + 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin())
            .collect();
        let oneshot = resample(&input, 48_000, 16_000).unwrap();
        assert_eq!(oneshot.len(), 16_000);
        // Steady state preserves 440 Hz sine + 0.3 DC offset cleanly.
        for i in 100..15_900 {
            let expected = 0.3 + 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin();
            assert!((oneshot[i] - expected).abs() < 1e-3, "sample {i}: got {}, expected {expected}", oneshot[i]);
        }
        // Streaming in irregular chunks matches one-shot exactly.
        let mut s = StreamResampler::new(48_000).unwrap();
        let mut streamed = Vec::new();
        let mut pos = 0;
        for step in [512, 1024, 333, 4096, 17, 12000] {
            let end = (pos + step).min(input.len());
            streamed.extend_from_slice(&s.push(&input[pos..end]));
            pos = end;
        }
        streamed.extend_from_slice(&s.push(&input[pos..]));
        if let ResamplerKind::Decim3(d) = &mut s.kind {
            streamed.extend_from_slice(&d.flush());
        }
        assert_eq!(streamed.len(), oneshot.len());
        for (a, b) in streamed.iter().zip(&oneshot) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
