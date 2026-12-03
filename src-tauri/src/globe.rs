//! Holds macOS's "Press 🌐 key to" setting at Do Nothing while an unsound
//! shortcut uses fn, and gives it back afterwards.
//!
//! macOS runs the standalone Globe action (emoji picker, input-source switch,
//! dictation) in WindowServer ahead of every event tap, so the hotkey
//! listener cannot swallow a quick fn tap. `TISUpdateFnUsageType` is what
//! System Settings itself calls: it persists the value and applies it live.
//! Writing `AppleFnUsageType` with `defaults` only takes effect at next login.
//! The calls are private, so they are looked up at runtime: if a future macOS
//! drops them, the setting is simply left alone.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{AppHandle, Manager};

const DO_NOTHING: i32 = 0;

/// The user's own setting, saved to disk before we change it so a crash
/// can be undone on the next launch.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Owned {
    original: i32,
    /// False when macOS was computing the value itself (no stored key).
    key_existed: bool,
}

static OWNED: Mutex<Option<Owned>> = Mutex::new(None);

/// Take the Globe key while `want` is true; give it back when false.
pub fn sync(app: &AppHandle, want: bool) {
    let Some(tis) = entry_points() else { return };
    let Some(marker) = marker_path(app) else { return };
    let mut owned = OWNED.lock().unwrap();
    if owned.is_none() {
        // Left over from a run that ended without restoring.
        *owned = std::fs::read(&marker)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
    }

    match (want, *owned) {
        (true, None) => {
            let original = unsafe { (tis.get)() };
            if original == DO_NOTHING {
                return;
            }
            let state = Owned {
                original,
                key_existed: key_exists(),
            };
            let Ok(json) = serde_json::to_vec(&state) else { return };
            if std::fs::write(&marker, json).is_err() {
                return;
            }
            *owned = Some(state);
            unsafe { (tis.update)(DO_NOTHING) };
            eprintln!("[globe] set \"Press 🌐 key to\" to Do Nothing (was {original})");
        }
        (false, Some(state)) => {
            // Only restore while the value is still ours: a choice the user
            // made in System Settings meanwhile wins.
            if unsafe { (tis.get)() } == DO_NOTHING {
                unsafe { (tis.update)(state.original) };
                if !state.key_existed {
                    // Let macOS go back to computing the default from the
                    // keyboard and input sources.
                    let _ = std::process::Command::new("defaults")
                        .args(["delete", "com.apple.HIToolbox", "AppleFnUsageType"])
                        .output();
                }
                eprintln!("[globe] restored \"Press 🌐 key to\" ({})", state.original);
            }
            let _ = std::fs::remove_file(&marker);
            *owned = None;
        }
        _ => {}
    }
}

fn marker_path(app: &AppHandle) -> Option<PathBuf> {
    let dir = app.path().app_data_dir().ok()?;
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("globe-key.json"))
}

fn key_exists() -> bool {
    std::process::Command::new("defaults")
        .args(["read", "com.apple.HIToolbox", "AppleFnUsageType"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

struct Tis {
    get: unsafe extern "C" fn() -> i32,
    update: unsafe extern "C" fn(i32),
}

fn entry_points() -> Option<&'static Tis> {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_LAZY: c_int = 1;
    static TIS: OnceLock<Option<Tis>> = OnceLock::new();
    TIS.get_or_init(|| unsafe {
        let carbon = dlopen(
            c"/System/Library/Frameworks/Carbon.framework/Carbon".as_ptr(),
            RTLD_LAZY,
        );
        if carbon.is_null() {
            return None;
        }
        let get = dlsym(carbon, c"TISGetFnUsageType".as_ptr());
        let update = dlsym(carbon, c"TISUpdateFnUsageType".as_ptr());
        if get.is_null() || update.is_null() {
            eprintln!("[globe] TISUpdateFnUsageType unavailable; leaving the Globe key setting alone");
            return None;
        }
        Some(Tis {
            get: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(get),
            update: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i32)>(update),
        })
    })
    .as_ref()
}
