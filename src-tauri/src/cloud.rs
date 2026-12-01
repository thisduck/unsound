//! Hosted language models offered beside the downloaded ones: they clean up
//! dictations and write meeting notes through the provider's OpenAI-compatible
//! API, with the user's key from the Keychain. Text leaves the Mac; audio
//! does not.

use crate::{brain, secrets, settings};
use serde_json::{json, Value};

pub struct Provider {
    pub id: &'static str,
    pub name: &'static str,
    base: &'static str,
    key: &'static str,
}

const PROVIDERS: &[Provider] = &[Provider {
    id: "fireworks",
    name: "Fireworks",
    base: "https://api.fireworks.ai/inference/v1",
    key: settings::FIREWORKS_KEY,
}];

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
];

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

fn key_for(m: &CloudModel) -> Result<(&'static Provider, String), String> {
    let p = provider(m.provider).ok_or_else(|| format!("unknown provider '{}'", m.provider))?;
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
    let (p, key) = key_for(m)?;
    stream_chat(p.base, &key, m, messages, temperature, max_tokens, on_token)
}

/// A JSON object matching `schema`.
pub fn json(m: &CloudModel, messages: &[(&str, String)], schema: &Value, max_tokens: usize) -> Result<Value, String> {
    let (p, key) = key_for(m)?;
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
    base: &str,
    key: &str,
    m: &CloudModel,
    messages: &[(&str, String)],
    temperature: f32,
    max_tokens: usize,
    on_token: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let url = format!("{base}/chat/completions");
    let msgs: Vec<Value> = messages.iter().map(|(r, c)| json!({"role": r, "content": c})).collect();
    let body = json!({
        "model": m.model,
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": m.chat_effort,
        "stream": true,
    });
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a Fireworks key: `FIREWORKS_API_KEY=… cargo test --lib -- --ignored fireworks --nocapture`
    #[test]
    #[ignore]
    fn fireworks_models_stream_text_and_return_json() {
        let key = std::env::var("FIREWORKS_API_KEY").expect("set FIREWORKS_API_KEY");
        let base = provider("fireworks").unwrap().base;
        let schema = json!({
            "type": "object",
            "properties": {"owner": {"type": "string"}, "due": {"type": "string"}},
            "required": ["owner", "due"]
        });
        for m in MODELS {
            let mut streamed = String::new();
            let text = stream_chat(
                base,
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
                base,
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
}
