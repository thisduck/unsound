//! Hosted models offered beside the downloaded ones, through each provider's
//! OpenAI-compatible API with the user's key from the Keychain. Language
//! models clean up dictations and write meeting notes (text leaves the Mac);
//! speech models transcribe finished dictation takes (that take's audio
//! leaves the Mac; meeting audio never does).

use crate::{brain, secrets, settings};
use serde_json::{json, Value};

pub struct Provider {
    pub id: &'static str,
    pub name: &'static str,
    base: &'static str,
    key: &'static str,
    /// The reply-length field. OpenAI's newer models reject `max_tokens`;
    /// Fireworks accepts `max_completion_tokens` but then ignores
    /// `reasoning_effort: "none"` on Inkling 2.
    max_tokens_field: &'static str,
}

const PROVIDERS: &[Provider] = &[
    Provider {
        id: "fireworks",
        name: "Fireworks",
        base: "https://api.fireworks.ai/inference/v1",
        key: settings::FIREWORKS_KEY,
        max_tokens_field: "max_tokens",
    },
    Provider {
        id: "groq",
        name: "Groq",
        base: "https://api.groq.com/openai/v1",
        key: settings::GROQ_KEY,
        max_tokens_field: "max_tokens",
    },
    // The same key the assistant's OpenAI backend uses.
    Provider {
        id: "openai",
        name: "OpenAI",
        base: "https://api.openai.com/v1",
        key: settings::OPENAI_KEY,
        max_tokens_field: "max_completion_tokens",
    },
];

/// A hosted model, as a request needs it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CloudModel {
    /// Registry id, shared with the model pickers.
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub languages: &'static str,
    pub provider: &'static str,
    /// The provider's model name.
    pub model: &'static str,
    /// Reasoning for plain replies (dictation cleanup waits on every token):
    /// the least the model accepts. GLM 5.3 is thinking-only and rejects
    /// "none"; "low" skips its reasoning in practice.
    pub chat_effort: &'static str,
    /// Reasoning for structured work (meeting notes, research, the
    /// assistant); `None` leaves the model's default. Inkling 2 Mini keeps
    /// owners and deadlines in meeting notes only when it reasons; GLM 5.3
    /// gains nothing from it but time.
    pub json_effort: Option<&'static str>,
}

pub const MODELS: &[CloudModel] = &[
    CloudModel {
        id: "fireworks-glm-5.3-flash",
        name: "GLM 5.3 Flash (Fireworks)",
        description: "The fastest and cheapest, for dictation cleanup. Inkling 2 writes more reliable meeting notes. Text is sent to Fireworks, which doesn't store it.",
        languages: "Multilingual",
        provider: "fireworks",
        model: "accounts/fireworks/models/glm-5p3-flash",
        chat_effort: "low",
        json_effort: Some("low"),
    },
    CloudModel {
        id: "fireworks-inkling-2-mini",
        name: "Inkling 2 Mini (Fireworks)",
        description: "The same model as the downloadable Inkling 2 Mini, without using this Mac's memory. Text is sent to Fireworks, which doesn't store it.",
        languages: "English-first, general multilingual",
        provider: "fireworks",
        model: "accounts/fireworks/models/inkling-2-mini",
        chat_effort: "none",
        json_effort: None,
    },
    CloudModel {
        id: "fireworks-inkling-2-small",
        name: "Inkling 2 Small (Fireworks)",
        description: "The larger Inkling 2, too big to run on a Mac. Stronger notes and drafts. Text is sent to Fireworks, which doesn't store it.",
        languages: "English-first, general multilingual",
        provider: "fireworks",
        model: "accounts/fireworks/models/inkling-2-small",
        chat_effort: "none",
        json_effort: Some("none"),
    },
    CloudModel {
        id: "openai-gpt-6-luna",
        name: "GPT-6 Luna (OpenAI)",
        description: "OpenAI's small, fast model, for cleanup and meeting notes. Text is sent to OpenAI, which keeps it up to 30 days to check for abuse.",
        languages: "Multilingual",
        provider: "openai",
        model: "gpt-6-luna",
        chat_effort: "none",
        json_effort: Some("low"),
    },
];

/// A hosted speech-to-text model.
#[derive(Debug, PartialEq, Eq)]
pub struct SpeechModel {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub languages: &'static str,
    pub provider: &'static str,
    pub model: &'static str,
}

pub const SPEECH_MODELS: &[SpeechModel] = &[
    SpeechModel {
        id: "groq-whisper-large-v3-turbo",
        name: "Whisper Large v3 Turbo (Groq)",
        description: "Whisper on Groq: about 0.3 s for a short take. Each take's audio is sent to Groq.",
        languages: "Multilingual · 99 languages",
        provider: "groq",
        model: "whisper-large-v3-turbo",
    },
    SpeechModel {
        id: "groq-whisper-large-v3",
        name: "Whisper Large v3 (Groq)",
        description: "The full Whisper Large v3, slightly more accurate than Turbo. Each take's audio is sent to Groq.",
        languages: "Multilingual · 99 languages",
        provider: "groq",
        model: "whisper-large-v3",
    },
    SpeechModel {
        id: "openai-gpt-transcribe",
        name: "GPT Transcribe (OpenAI)",
        description: "OpenAI's transcription model, which stores nothing. Slower than Whisper on Groq. Each take's audio is sent to OpenAI.",
        languages: "Multilingual",
        provider: "openai",
        model: "gpt-transcribe",
    },
];

pub fn find_speech(id: &str) -> Option<&'static SpeechModel> {
    SPEECH_MODELS.iter().find(|m| m.id == id)
}

pub fn find(id: &str) -> Option<&'static CloudModel> {
    MODELS.iter().find(|m| m.id == id)
}

pub fn provider(id: &str) -> Option<&'static Provider> {
    PROVIDERS.iter().find(|p| p.id == id)
}

/// Whether the user has saved a key for `provider`.
pub fn has_key(provider: &str) -> bool {
    self::provider(provider).is_some_and(|p| secrets::get(p.key).is_some_and(|k| !k.trim().is_empty()))
}

fn key_for(provider_id: &str) -> Result<(&'static Provider, String), String> {
    let p = provider(provider_id).ok_or_else(|| format!("unknown provider '{provider_id}'"))?;
    let key = secrets::get(p.key)
        .filter(|k| !k.trim().is_empty())
        .ok_or_else(|| format!("add your {} API key in Settings → Models", p.name))?;
    Ok((p, key))
}

/// A chat completion, streaming the reply's text to `on_token` as it arrives.
pub fn chat(
    m: &CloudModel,
    messages: &[(&str, String)],
    temperature: f32,
    max_tokens: usize,
    on_token: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let (p, key) = key_for(m.provider)?;
    stream_chat(p, &key, m, messages, temperature, max_tokens, on_token)
}

/// A JSON object matching `schema`.
pub fn json(m: &CloudModel, messages: &[(&str, String)], schema: &Value, max_tokens: usize) -> Result<Value, String> {
    let (p, key) = key_for(m.provider)?;
    json_with(p.base, &key, m, messages, schema, max_tokens)
}

fn json_with(
    base: &str,
    key: &str,
    m: &CloudModel,
    messages: &[(&str, String)],
    schema: &Value,
    max_tokens: usize,
) -> Result<Value, String> {
    let extra = m.json_effort.map(|e| json!({"reasoning_effort": e}));
    match brain::openai_chat(base, Some(key), m.model, messages, schema, false, max_tokens, extra.as_ref())? {
        Value::String(text) => crate::llm::parse_json_reply(&text),
        v => Ok(v),
    }
}

fn stream_chat(
    p: &Provider,
    key: &str,
    m: &CloudModel,
    messages: &[(&str, String)],
    temperature: f32,
    max_tokens: usize,
    on_token: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let url = format!("{}/chat/completions", p.base);
    let msgs: Vec<Value> = messages.iter().map(|(r, c)| json!({"role": r, "content": c})).collect();
    let mut body = json!({
        "model": m.model,
        "messages": msgs,
        "temperature": temperature,
        "reasoning_effort": m.chat_effort,
        "stream": true,
    });
    body[p.max_tokens_field] = json!(max_tokens);
    tauri::async_runtime::block_on(async move {
        let mut resp = brain::http()?
            .post(&url)
            .bearer_auth(key)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("couldn't reach {url}: {e}"))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let text = resp.text().await.unwrap_or_default();
            let short: String = text.chars().take(400).collect();
            return Err(format!("model server error {status}: {short}"));
        }
        // Server-sent events: `data: {json}` lines; the reasoning (if any)
        // arrives in `reasoning_content` and is not part of the reply.
        let mut pending: Vec<u8> = Vec::new();
        let mut out = String::new();
        while let Some(bytes) = resp.chunk().await.map_err(|e| format!("the model's reply broke off: {e}"))? {
            pending.extend_from_slice(&bytes);
            while let Some(nl) = pending.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = pending.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    return Ok(out);
                }
                let event: Value = serde_json::from_str(data).map_err(|e| format!("bad reply: {e}"))?;
                if let Some(err) = event.get("error") {
                    return Err(format!("model server error: {err}"));
                }
                if let Some(text) = event["choices"][0]["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                    on_token(text);
                    out.push_str(text);
                }
            }
        }
        Ok(out)
    })
}

/// Transcribe a finished take (16 kHz mono). `language` is an ISO 639-1
/// code (None: the model detects it); `prompt` biases it toward the user's
/// vocabulary. Silence is never sent: Whisper invents text for it.
pub fn transcribe(m: &SpeechModel, samples: &[f32], language: Option<&str>, prompt: Option<&str>) -> Result<String, String> {
    if samples.len() < 1600
        || crate::stt::is_effectively_silent(samples)
        || !crate::audio_prep::has_speech_energy(samples)
    {
        return Ok(String::new());
    }
    let (p, key) = key_for(m.provider)?;
    transcribe_with(p.base, &key, m, samples, language, prompt)
}

fn transcribe_with(
    base: &str,
    key: &str,
    m: &SpeechModel,
    samples: &[f32],
    language: Option<&str>,
    prompt: Option<&str>,
) -> Result<String, String> {
    let wav = crate::syscapture::wav_16(samples, crate::audio::WHISPER_SAMPLE_RATE);
    let boundary = format!("unsound-{:016x}", rand_boundary());
    let mut body = Vec::with_capacity(wav.len() + 1024);
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes(),
        );
    };
    field("model", m.model);
    field("response_format", "json");
    if let Some(lang) = language {
        field("language", lang.split(['-', '_']).next().unwrap_or(lang));
    }
    if let Some(prompt) = prompt.filter(|p| !p.trim().is_empty()) {
        field("prompt", prompt);
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"take.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let url = format!("{base}/audio/transcriptions");
    let reply: Value = tauri::async_runtime::block_on(async move {
        let resp = brain::http()?
            .post(&url)
            .bearer_auth(key)
            .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
            .body(body)
            .send()
            .await
            .map_err(|e| format!("couldn't reach {url}: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.map_err(|e| e.to_string())?;
        if !(200..300).contains(&status) {
            let short: String = text.chars().take(400).collect();
            return Err(format!("speech server error {status}: {short}"));
        }
        serde_json::from_str(&text).map_err(|e| format!("bad reply: {e}"))
    })?;
    let text = reply["text"].as_str().ok_or("the speech server sent no text")?;
    Ok(crate::stt::sanitize_unscored(text).trim().to_string())
}

/// A multipart boundary that won't occur in the audio.
fn rand_boundary() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(std::time::SystemTime::now())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key a live test uses for `provider`, from the environment.
    fn env_key(provider: &str) -> String {
        let var = format!("{}_API_KEY", provider.to_uppercase());
        std::env::var(&var).unwrap_or_else(|_| panic!("set {var}"))
    }

    /// Needs provider keys: `FIREWORKS_API_KEY=… OPENAI_API_KEY=… cargo test --lib -- --ignored hosted --nocapture`
    #[test]
    #[ignore]
    fn hosted_models_stream_text_and_return_json() {
        let schema = json!({
            "type": "object",
            "properties": {"owner": {"type": "string"}, "due": {"type": "string"}},
            "required": ["owner", "due"]
        });
        for m in MODELS {
            let p = provider(m.provider).unwrap();
            let key = env_key(m.provider);
            let mut streamed = String::new();
            let text = stream_chat(
                p,
                &key,
                m,
                &[("user", "Reply with exactly: ready".to_string())],
                0.0,
                200,
                &mut |t| streamed.push_str(t),
            )
            .unwrap();
            assert_eq!(text, streamed, "{}", m.id);
            assert!(text.to_lowercase().contains("ready"), "{}: {text}", m.id);
            let v = json_with(
                p.base,
                &key,
                m,
                &[("user", "Priya will send the pricing by Friday. Who owns it and when is it due?".to_string())],
                &schema,
                400,
            )
            .unwrap();
            assert!(v["owner"].as_str().unwrap().contains("Priya"), "{}: {v}", m.id);
        }
    }

    #[test]
    fn silence_is_not_sent() {
        // No key is saved in tests, so reaching the provider would fail.
        let room_noise: Vec<f32> = (0..32_000)
            .map(|i| 0.0025 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        for m in SPEECH_MODELS {
            assert_eq!(transcribe(m, &[0.0; 32_000], None, None).unwrap(), "");
            assert_eq!(transcribe(m, &room_noise, None, None).unwrap(), "");
        }
    }

    /// Speech synthesized with macOS `say`, as 16 kHz mono samples.
    fn spoken(text: &str) -> Vec<f32> {
        let dir = tempfile::tempdir().unwrap();
        let (aiff, wav) = (dir.path().join("s.aiff"), dir.path().join("s.wav"));
        assert!(std::process::Command::new("say").arg("-o").arg(&aiff).arg(text).status().unwrap().success());
        assert!(std::process::Command::new("afconvert")
            .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
            .arg(&aiff)
            .arg(&wav)
            .status()
            .unwrap()
            .success());
        let bytes = std::fs::read(&wav).unwrap();
        let data = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
        bytes[data..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
    }

    /// Needs provider keys: `GROQ_API_KEY=… OPENAI_API_KEY=… cargo test --lib -- --ignored hosted_speech --nocapture`
    #[test]
    #[ignore]
    fn hosted_speech_models_transcribe_a_take() {
        let samples = spoken("Can you send me the notes from yesterday's call before Friday?");
        for m in SPEECH_MODELS {
            let p = provider(m.provider).unwrap();
            let t = std::time::Instant::now();
            let text = transcribe_with(p.base, &env_key(m.provider), m, &samples, Some("en"), Some("unsound, Gently"))
                .unwrap();
            println!("{} {:.2}s: {text}", m.id, t.elapsed().as_secs_f32());
            let lower = text.to_lowercase();
            assert!(lower.contains("notes") && lower.contains("friday"), "{}: {text}", m.id);
        }
    }
}
