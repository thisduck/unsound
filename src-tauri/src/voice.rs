use crate::{audio, meeting, models, speakers};
use std::path::PathBuf;
use tauri::{AppHandle, Manager};

const RATE: usize = audio::WHISPER_SAMPLE_RATE as usize;

struct Matcher {
    vad: PathBuf,
    model: speakers::Embedder,
}

impl Matcher {
    fn new(app: &AppHandle) -> Result<Self, String> {
        Ok(Self {
            vad: models::downloaded_model_path(app, "vad-silero")?,
            model: speakers::Embedder::new(&models::downloaded_model_path(
                app,
                models::DEFAULT_EMBEDDING_MODEL,
            )?)?,
        })
    }

    fn segments(&self, samples: &[f32]) -> Result<Vec<std::ops::Range<usize>>, String> {
        let mut vad = meeting::make_vad_with_silence(&self.vad, 0.25)
            .ok_or("Could not start voice detection.")?;
        let mut norm = crate::audio_prep::StreamNormalizer::new();
        let mut spans = Vec::new();
        let mut chunks = samples.chunks(RATE / 4).peekable();
        while let Some(chunk) = chunks.next() {
            vad.accept_waveform(norm.process(chunk));
            if chunks.peek().is_none() {
                vad.flush();
            }
            while !vad.is_empty() {
                let segment = vad.front();
                vad.pop();
                let start = segment.start as usize;
                let end = (start + segment.samples.len()).min(samples.len());
                if start >= end {
                    continue;
                }
                // Bound speaker changes inside uninterrupted speech without a tiny final window.
                let count = (end - start).div_ceil(2 * RATE);
                for i in 0..count {
                    spans.push(
                        start + i * (end - start) / count..start + (i + 1) * (end - start) / count,
                    );
                }
            }
        }
        Ok(spans)
    }

    fn enroll(&mut self, samples: &[f32]) -> Result<Vec<f32>, String> {
        let mut embeddings = Vec::new();
        for span in self.segments(samples)? {
            if let Some(v) = self.model.embed(&samples[span.clone()]) {
                embeddings.push((v, span.len()));
            }
        }
        if embeddings.iter().map(|(_, n)| n).sum::<usize>() < 8 * RATE {
            return Err("Too little clear speech. Read the whole passage in a quiet room.".into());
        }
        let mut profile = embeddings[0].0.clone();
        for (i, (v, _)) in embeddings.iter().enumerate().skip(1) {
            profile = speakers::blend_weighted(&profile, i as u32, v, 1);
        }
        if embeddings
            .iter()
            .filter(|(v, _)| !matches_voice(v, &profile))
            .count()
            * 3
            > embeddings.len()
        {
            return Err("The sample was inconsistent. Try again with only your voice.".into());
        }
        Ok(profile)
    }

    fn filter(&mut self, samples: &mut [f32], profile: &[f32]) -> Result<bool, String> {
        let mut cursor = 0;
        let mut heard = false;
        for span in self.segments(samples)? {
            if self
                .model
                .embed(&samples[span.clone()])
                .is_some_and(|v| matches_voice(&v, profile))
            {
                samples[cursor..span.start].fill(0.);
                cursor = span.end;
                heard = true;
            }
        }
        samples[cursor..].fill(0.);
        Ok(heard)
    }
}

fn matches_voice(v: &[f32], profile: &[f32]) -> bool {
    v.len() == profile.len()
        && speakers::cosine(v, profile) >= speakers::SEGMENT_VOICEPRINT_THRESHOLD
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Profile {
    enabled: bool,
    embedding: Vec<f32>,
}

fn path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("dictation-voice.json"))
}

fn read(path: &std::path::Path) -> Result<Option<Profile>, String> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|_| "Cannot read your voice profile. Delete it and set it up again.".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn save(path: &std::path::Path, profile: &Profile) -> Result<(), String> {
    use std::io::Write;
    let mut file =
        tempfile::NamedTempFile::new_in(path.parent().unwrap()).map_err(|e| e.to_string())?;
    file.write_all(&serde_json::to_vec(profile).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    file.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn active(app: &AppHandle) -> Result<Option<Vec<f32>>, String> {
    Ok(read(&path(app)?)?
        .filter(|p| p.enabled)
        .map(|p| p.embedding))
}

pub fn filter(app: &AppHandle, samples: &mut [f32], profile: &[f32]) -> Result<(), String> {
    if !Matcher::new(app)?.filter(samples, profile)? {
        return Err("No matching voice detected. Try speaking a longer phrase.".into());
    }
    Ok(())
}

#[tauri::command]
pub fn voice_status(app: AppHandle) -> Result<Option<bool>, String> {
    Ok(read(&path(&app)?)?.map(|p| p.enabled))
}

#[tauri::command]
pub fn set_voice_enabled(app: AppHandle, enabled: bool) -> Result<(), String> {
    let path = path(&app)?;
    let mut profile = read(&path)?.ok_or("Set up your voice first.")?;
    profile.enabled = enabled;
    save(&path, &profile)
}

#[tauri::command]
pub fn delete_dictation_voice(app: AppHandle) -> Result<(), String> {
    std::fs::remove_file(path(&app)?).map_err(|e| e.to_string())
}

// Keep enrollment out of the dictation queue and its retry buffer.
#[derive(Default)]
pub struct Enrollment(std::sync::Mutex<Option<(String, audio::AudioState)>>);

impl Enrollment {
    fn take(&self, id: &str) -> Option<audio::AudioState> {
        let mut slot = self.0.lock().unwrap();
        if slot.as_ref()?.0 != id {
            return None;
        }
        slot.take().map(|(_, audio)| audio)
    }
}

#[tauri::command]
pub async fn start_voice_sample(app: AppHandle, id: String) -> Result<(), String> {
    let _permit = crate::updates::capture_permit()?;
    let state = app.state::<crate::AppState>();
    let mut slot = state.enrollment.0.lock().unwrap();
    if slot.is_some() || audio::owner(&state.audio).is_some() {
        return Err("Finish recording before setting up your voice.".into());
    }
    let mic = audio::AudioState::default();
    audio::start_recording(
        app.clone(),
        &mic,
        crate::settings::load(&app).mic_device,
        audio::Owner::Dictation,
    )?;
    *slot = Some((id.clone(), mic));
    // Bound capture even if the webview closes unexpectedly.
    let handle = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(30));
        if let Some(mic) = handle.state::<crate::AppState>().enrollment.take(&id) {
            let _ = audio::stop_recording(&mic);
        }
    });
    Ok(())
}

#[tauri::command]
pub async fn finish_voice_sample(app: AppHandle, id: String, keep: bool) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mic = app
            .state::<crate::AppState>()
            .enrollment
            .take(&id)
            .ok_or("Recording expired. Please try again.")?;
        audio::stop_recording(&mic)?;
        if !keep {
            return Ok(());
        }
        let embedding = Matcher::new(&app)?.enroll(&mic.last_recording.lock().unwrap())?;
        save(
            &path(&app)?,
            &Profile {
                enabled: true,
                embedding,
            },
        )
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unrelated_or_incompatible_profiles() {
        assert!(matches_voice(&[1., 0.], &[1., 0.]));
        assert!(!matches_voice(&[0., 1.], &[1., 0.]));
        assert!(!matches_voice(&[1.], &[1., 0.]));
    }
    #[test]
    fn profile_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile.json");
        assert!(read(&path).unwrap().is_none());
        for enabled in [true, false] {
            save(
                &path,
                &Profile {
                    enabled,
                    embedding: vec![1., 0.],
                },
            )
            .unwrap();
            let p = read(&path).unwrap().unwrap();
            assert_eq!(p.enabled, enabled);
            assert_eq!(p.embedding, vec![1., 0.]);
        }
        std::fs::write(&path, "broken").unwrap();
        assert!(read(&path).is_err());
    }

    #[test]
    fn speaker_turns() {
        let Some(dir) = std::env::var_os("VOICE_FIXTURES").map(PathBuf::from) else {
            return;
        };
        let file = |s: &str| dir.join(format!("voice-test-{s}"));
        let mut matcher = Matcher {
            vad: file("vad.onnx"),
            model: speakers::Embedder::new(&file("eres2net.onnx")).unwrap(),
        };
        let read = |name: &str| crate::audiofile::decode_to_samples(&file(name)).unwrap();
        let me = read("Samantha.wav");
        let other = read("Daniel.wav");
        assert!(matcher.enroll(&vec![0.; RATE * 15]).is_err());
        let profile = matcher.enroll(&read("Enrollment.wav")).unwrap();
        let mut take = [other.as_slice(), &vec![0.; RATE], me.as_slice()].concat();
        assert!(matcher.filter(&mut take, &profile).unwrap());
        assert!(take[..other.len()].iter().all(|x| *x == 0.));
        assert!(take[other.len() + RATE..].iter().any(|x| *x != 0.));
        assert!(!matcher.filter(&mut other.clone(), &profile).unwrap());
    }
}
