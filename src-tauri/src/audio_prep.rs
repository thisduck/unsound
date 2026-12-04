//! Lightweight local speech conditioning for meeting VAD and ASR.
//!
//! Remote call audio and quiet microphones frequently arrive 15–25 dB below
//! nominal speech levels, causing Silero VAD to miss soft voices and ASR models
//! to drop opening syllables. Low-frequency desk rumble, HVAC hum, and laptop
//! fan vibration also inflate RMS and trick VAD. This module applies an 80 Hz
//! 2nd-order Butterworth high-pass filter, DC removal, and bounded RMS loudness
//! normalization (targeting -20 dBFS with a soft true-peak limiter so quiet
//! speech rises cleanly without amplifying silence or clipping peaks).

/// Target RMS level for conditioned speech (~-20 dBFS).
const TARGET_RMS: f32 = 0.10;
/// Minimum active RMS before applying gain (~-50.5 dBFS; keeps steady laptop
/// room noise flat while still lifting quiet speech below -40 dBFS).
const NOISE_FLOOR_RMS: f32 = 0.003;
/// Minimum peak amplitude before applying gain (~-42 dBFS).
const NOISE_FLOOR_PEAK: f32 = 0.008;
/// Speech-band (post-80 Hz HPF) frame thresholds for fast dictation silence gating.
/// Steady laptop room tone sits around -58..-52 dBFS (rms 0.0012..0.0026); even
/// soft spoken words produce >= 60 ms (3 x 20 ms frames) above -48 dBFS.
const SPEECH_ENERGY_RMS: f32 = 0.004;
const SPEECH_ENERGY_PEAK: f32 = 0.01;
const MIN_SPEECH_ENERGY_FRAMES: usize = 3;
/// Maximum boost factor (+18 dB).
const MAX_GAIN: f32 = 8.0;
/// Soft limiter knee start; samples above this smoothly compress below 0.98.
const LIMITER_KNEE: f32 = 0.85;
const LIMITER_HEADROOM: f32 = 0.13;

/// 2nd-order Butterworth high-pass filter at 80 Hz for 16 kHz mono audio
/// (Q = 1/sqrt(2), Direct Form II Transposed in f64 for pole stability).
struct HighPass80Hz {
    z1: f64,
    z2: f64,
}

impl Default for HighPass80Hz {
    fn default() -> Self {
        Self { z1: 0.0, z2: 0.0 }
    }
}

impl HighPass80Hz {
    // Precomputed for fs = 16_000 Hz, fc = 80 Hz, Q = 1 / sqrt(2):
    // w0 = 2*pi*80/16000, alpha = sin(w0) / sqrt(2), a0 = 1 + alpha.
    const B0: f64 = 0.9780304792065596;
    const B1: f64 = -1.9560609584131192;
    const B2: f64 = 0.9780304792065596;
    const A1: f64 = -1.9555782403150354;
    const A2: f64 = 0.9565436765112034;

    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let x = x as f64;
        let y = Self::B0 * x + self.z1;
        self.z1 = Self::B1 * x - Self::A1 * y + self.z2;
        self.z2 = Self::B2 * x - Self::A2 * y;
        y as f32
    }
}

/// Smooth soft-clipping limiter: transparent below `LIMITER_KNEE`, bounded below 0.98.
#[inline]
fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= LIMITER_KNEE {
        x
    } else {
        let excess = (a - LIMITER_KNEE) / LIMITER_HEADROOM;
        let shaped = LIMITER_KNEE + LIMITER_HEADROOM * excess.tanh();
        x.signum() * shaped
    }
}

/// Condition one speech chunk (16 kHz mono) before ASR inference:
/// 1. Remove DC offset and strip <80 Hz rumble/hum via a 2nd-order Butterworth HPF.
/// 2. Measure active-frame RMS (top frames above noise floor) so leading/trailing
///    silence doesn't cause over-amplification.
/// 3. Apply bounded gain toward `TARGET_RMS` + soft peak limiter.
///
/// Pure silence is returned unchanged (zero-centered) without boosting noise.
pub fn condition_speech(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mean = (samples.iter().map(|&s| s as f64).sum::<f64>() / samples.len() as f64) as f32;
    let mut hp = HighPass80Hz::new();
    let mut filtered: Vec<f32> = samples.iter().map(|&raw| hp.step(raw - mean)).collect();

    let mut peak = 0.0f32;
    let mut active_energy = 0.0f64;
    let mut active_count = 0usize;

    // Measure RMS in 20 ms frames (320 samples at 16 kHz) so leading/trailing
    // VAD padding does not dilute the measured speech loudness.
    const FRAME: usize = 320;
    for chunk in filtered.chunks(FRAME) {
        let mut frame_sum = 0.0f64;
        for &s in chunk {
            peak = peak.max(s.abs());
            frame_sum += (s as f64) * (s as f64);
        }
        let frame_rms = (frame_sum / chunk.len() as f64).sqrt() as f32;
        if frame_rms >= NOISE_FLOOR_RMS {
            active_energy += frame_sum;
            active_count += chunk.len();
        }
    }

    let gain = if peak < NOISE_FLOOR_PEAK || active_count == 0 {
        1.0
    } else {
        let rms = (active_energy / active_count as f64).sqrt() as f32;
        if rms < NOISE_FLOOR_RMS {
            1.0
        } else {
            // Also keep strong signals from getting attenuated below 0.5x;
            // primarily lift quiet speakers and gently tame clipped hot mics.
            (TARGET_RMS / rms).clamp(0.5, MAX_GAIN)
        }
    };

    for s in &mut filtered {
        *s = soft_limit(*s * gain);
    }
    filtered
}

/// Fast speech-band energy check for dictation silence gating (16 kHz mono).
/// Strips DC offset and <80 Hz fan/desk rumble, then requires at least 60 ms
/// (3 x 20 ms frames) above room-noise levels so steady hiss and isolated
/// key-press clicks do not reach ASR.
pub fn has_speech_energy(samples: &[f32]) -> bool {
    const FRAME: usize = 320; // 20 ms at 16 kHz
    if samples.len() < FRAME * MIN_SPEECH_ENERGY_FRAMES {
        return false;
    }
    let mean = (samples.iter().map(|&s| s as f64).sum::<f64>() / samples.len() as f64) as f32;
    let mut hp = HighPass80Hz::new();
    let mut active_frames = 0usize;
    for chunk in samples.chunks_exact(FRAME) {
        let mut energy = 0.0f64;
        let mut peak = 0.0f32;
        for &raw in chunk {
            let y = hp.step(raw - mean);
            peak = peak.max(y.abs());
            energy += (y as f64) * (y as f64);
        }
        let rms = (energy / FRAME as f64).sqrt() as f32;
        if rms >= SPEECH_ENERGY_RMS && peak >= SPEECH_ENERGY_PEAK {
            active_frames += 1;
            if active_frames >= MIN_SPEECH_ENERGY_FRAMES {
                return true;
            }
        }
    }
    false
}

/// Stateful per-channel automatic gain normalizer for live VAD feeding.
///
/// Strips DC and <80 Hz rumble continuously across chunk boundaries, tracks a
/// smoothed RMS envelope over active speech frames, and applies gentle gain so
/// quiet remote participants reliably cross Silero VAD's speech threshold
/// without amplifying silent periods. Saved WAV audio is never mutated — only
/// the copy fed to VAD is normalized.
pub struct StreamNormalizer {
    hp: HighPass80Hz,
    smoothed_rms: Option<f32>,
    gain: f32,
}

impl Default for StreamNormalizer {
    fn default() -> Self {
        Self {
            hp: HighPass80Hz::new(),
            smoothed_rms: None,
            gain: 1.0,
        }
    }
}

impl StreamNormalizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a filtered, gain-normalized copy of `samples` for VAD ingestion.
    pub fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let mut filtered: Vec<f32> = samples.iter().map(|&raw| self.hp.step(raw)).collect();
        let mut peak = 0.0f32;
        let mut energy = 0.0f64;
        for &s in &filtered {
            peak = peak.max(s.abs());
            energy += (s as f64) * (s as f64);
        }
        let rms = (energy / filtered.len() as f64).sqrt() as f32;

        if peak >= NOISE_FLOOR_PEAK && rms >= NOISE_FLOOR_RMS {
            let smoothed = match self.smoothed_rms {
                // Seed directly on the first active chunk so a quiet speaker is
                // lifted immediately rather than waiting seconds to converge.
                None => rms,
                Some(prev) => {
                    let alpha = if rms > prev { 0.35 } else { 0.2 };
                    prev * (1.0 - alpha) + rms * alpha
                }
            };
            self.smoothed_rms = Some(smoothed);
            let desired = (TARGET_RMS / smoothed.max(NOISE_FLOOR_RMS)).clamp(0.5, MAX_GAIN);
            self.gain = self.gain * 0.5 + desired * 0.5;
        } else {
            // Slowly relax gain toward 1.0 during silence so background hiss stays quiet.
            self.gain = self.gain * 0.9 + 0.1;
        }

        let g = self.gain;
        for s in &mut filtered {
            *s = soft_limit(*s * g);
        }
        filtered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| amp * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        let e: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (e / samples.len().max(1) as f64).sqrt() as f32
    }

    #[test]
    fn boosts_quiet_speech_without_clipping() {
        let quiet = sine(16_000, 0.02); // ~-37 dBFS
        let out = condition_speech(&quiet);
        assert!(rms(&out) > rms(&quiet) * 4.0, "quiet speech should be lifted");
        assert!(out.iter().all(|s| s.abs() < 0.99), "output must not clip");
    }

    #[test]
    fn leaves_silence_unboosted() {
        let silence = vec![0.0002f32; 8_000];
        let out = condition_speech(&silence);
        assert!(out.iter().all(|s| s.abs() < 0.001));
    }

    #[test]
    fn leaves_room_noise_unboosted_while_lifting_quiet_speech() {
        // Realistic laptop room tone (~-55 dBFS, rms ~0.0018, peak ~0.0025).
        let room_noise = sine(16_000, 0.0025);
        let cond = condition_speech(&room_noise);
        assert!(
            rms(&cond) <= rms(&room_noise) * 1.1,
            "room noise should not be amplified, got {:.5} from {:.5}",
            rms(&cond),
            rms(&room_noise)
        );
        let mut norm = StreamNormalizer::new();
        for _ in 0..8 {
            let chunk = norm.process(&room_noise[..4_000]);
            assert!(
                rms(&chunk) <= rms(&room_noise[..4_000]) * 1.1,
                "StreamNormalizer should not amplify room noise"
            );
        }
        // Quiet speech (~-44 dBFS, amp 0.009, rms ~0.0064) should still be lifted.
        let quiet_speech = sine(16_000, 0.009);
        let lifted = condition_speech(&quiet_speech);
        assert!(
            rms(&lifted) > rms(&quiet_speech) * 4.0,
            "quiet speech at -44 dBFS should still be boosted"
        );
    }

    #[test]
    fn removes_dc_offset() {
        let mut sig = sine(4_000, 0.15);
        for s in &mut sig {
            *s += 0.25;
        }
        let out = condition_speech(&sig);
        let mean: f32 = out.iter().sum::<f32>() / out.len() as f32;
        assert!(mean.abs() < 0.01, "DC offset should be removed, got {mean}");
    }

    #[test]
    fn stream_normalizer_adapts_to_quiet_speaker_and_relaxes_in_silence() {
        let mut norm = StreamNormalizer::new();
        let quiet = sine(4_000, 0.02);
        let mut last_rms = 0.0;
        for _ in 0..8 {
            last_rms = rms(&norm.process(&quiet));
        }
        assert!(last_rms > rms(&quiet) * 2.5, "stream should boost sustained quiet speech");
        let silence = vec![0.0001f32; 4_000];
        for _ in 0..40 {
            let _ = norm.process(&silence);
        }
        assert!(norm.gain < 1.25, "gain should relax during silence, got {}", norm.gain);
    }

    #[test]
    fn high_pass_attenuates_rumble_and_preserves_speech_band() {
        let freq_sine = |hz: f32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| 0.2 * (2.0 * std::f32::consts::PI * hz * i as f32 / 16_000.0).sin())
                .collect()
        };
        let rumble = freq_sine(30.0, 16_000);
        let speech = freq_sine(440.0, 16_000);

        let mut hp_rumble = HighPass80Hz::new();
        let out_rumble: Vec<f32> = rumble.iter().map(|&s| hp_rumble.step(s)).collect();
        let mut hp_speech = HighPass80Hz::new();
        let out_speech: Vec<f32> = speech.iter().map(|&s| hp_speech.step(s)).collect();

        // Measure steady-state second half after filter settles.
        let rumble_ratio = rms(&out_rumble[8_000..]) / rms(&rumble[8_000..]);
        let speech_ratio = rms(&out_speech[8_000..]) / rms(&speech[8_000..]);

        assert!(
            rumble_ratio < 0.20,
            "30 Hz rumble should be attenuated >14 dB, got ratio {rumble_ratio:.3}"
        );
        assert!(
            speech_ratio > 0.96,
            "440 Hz speech band should be preserved, got ratio {speech_ratio:.3}"
        );
    }

    #[test]
    fn speech_energy_rejects_room_noise_rumble_and_clicks_but_passes_quiet_speech() {
        // Steady room tone (~-55 dBFS).
        let room_noise = sine(16_000, 0.0025);
        assert!(!has_speech_energy(&room_noise));

        // Room tone with a sharp 15 ms key-press click (only 1-2 frames).
        let mut with_click = room_noise.clone();
        for s in &mut with_click[4_000..4_240] {
            *s = 0.06;
        }
        assert!(!has_speech_energy(&with_click));

        // 30 Hz laptop fan / desk vibration (~-37 dBFS — would trigger without HPF).
        let rumble: Vec<f32> = (0..16_000)
            .map(|i| 0.02 * (2.0 * std::f32::consts::PI * 30.0 * i as f32 / 16_000.0).sin())
            .collect();
        assert!(!has_speech_energy(&rumble));

        // Quiet short speech (~-41 dBFS, 120 ms).
        let quiet_word = sine(1_920, 0.012);
        assert!(has_speech_energy(&quiet_word));
    }
}
