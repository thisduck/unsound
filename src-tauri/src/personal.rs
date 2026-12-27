use crate::settings::{self, DictEntry, Settings};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};
use tauri::{AppHandle, Emitter};

// A new delivery or preference change invalidates any previous observation.
static GENERATION: AtomicU64 = AtomicU64::new(0);
static PENDING: Mutex<Vec<DictEntry>> = Mutex::new(Vec::new());

pub fn cancel() {
    GENERATION.fetch_add(1, Ordering::SeqCst);
}

pub fn reset() {
    cancel();
    PENDING.lock().unwrap().clear();
}

// Only confirmed pairs reach disk. Each observation yields at most one pair.
fn confirm(s: &mut Settings, pending: &mut Vec<DictEntry>, pair: DictEntry) -> bool {
    if !s.learn_edits
        || s.dictionary
            .iter()
            .chain(&s.learned)
            .any(|e| e.from.eq_ignore_ascii_case(&pair.from))
    {
        return false;
    }
    if let Some(i) = pending
        .iter()
        .position(|e| e.from.eq_ignore_ascii_case(&pair.from))
    {
        if pending.remove(i).to == pair.to {
            s.learned.push(pair);
            return true;
        }
    }
    if pending.len() >= 64 {
        pending.remove(0);
    }
    pending.push(pair);
    false
}

pub fn observe(app: &AppHandle, watch: crate::learning::Watch, typed: &str, generation: u64) {
    let app = app.clone();
    let active = move || GENERATION.load(Ordering::SeqCst) == generation;
    watch.finish(typed, active, move |from, to| {
        // Serialize with the synchronous dictionary commands on the main thread.
        let handle = app.clone();
        let _ = app.run_on_main_thread(move || {
            if !active() {
                return;
            }
            let mut s = settings::load(&handle);
            if confirm(&mut s, &mut PENDING.lock().unwrap(), DictEntry { from, to }) {
                match settings::save(&handle, &s) {
                    Ok(()) => {
                        let _ = handle.emit("settings-changed", ());
                    }
                    Err(e) => eprintln!("Could not save learned correction: {e}"),
                }
            }
        });
    });
}

pub fn generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflicting_edits_restart_confirmation_and_manual_entries_win() {
        let mut s = Settings::default();
        let mut pending = vec![];
        let pair = |to: &str| DictEntry {
            from: "use deep seek".into(),
            to: to.into(),
        };
        assert!(!confirm(&mut s, &mut pending, pair("use DeepSeek")));
        assert!(pending.is_empty());
        s.learn_edits = true;
        for to in ["use DeepSeek", "use DeepSea", "use DeepSeek"] {
            assert!(!confirm(&mut s, &mut pending, pair(to)));
        }
        assert!(confirm(&mut s, &mut pending, pair("use DeepSeek")));
        assert_eq!(
            crate::corrections::apply("use deep seek now", &[], &s.learned),
            "use DeepSeek now"
        );
        s.dictionary.append(&mut s.learned);
        assert!(!confirm(&mut s, &mut pending, pair("use DeepSea")));
        assert!(pending.is_empty());
    }
}
