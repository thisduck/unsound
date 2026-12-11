//! Credentials the assistant needs (Jira API token, endpoint keys) live in the
//! macOS Keychain in release builds, never in settings.json — that file is plain
//! text and easy to paste into a bug report.
//!
//! In debug builds (`npm run tauri dev`, `cargo test`), the ad-hoc binary's
//! code-signature hash (CDHash) changes on every recompile, which invalidates
//! macOS Login Keychain's "Always Allow" ACL and re-prompts for the login
//! password on every run. Debug builds therefore store secrets in a `0600`
//! dev-only file (`dev-secrets.json`) instead of touching the production
//! Keychain (set `UNSOUND_USE_KEYCHAIN=1` to opt into Keychain during dev).
//!
//! All reads are cached in memory for the lifetime of the process so even in
//! release builds each secret is fetched from the Keychain at most once.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[cfg(all(target_os = "macos", not(feature = "automation")))]
const SERVICE: &str = "com.unsound.app";
#[cfg(all(target_os = "macos", feature = "automation"))]
const SERVICE: &str = "com.unsound.e2e";

fn cache() -> &'static Mutex<HashMap<String, Option<String>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(all(target_os = "macos", debug_assertions))]
fn use_dev_file() -> bool {
    std::env::var("UNSOUND_USE_KEYCHAIN").ok().as_deref() != Some("1")
}

#[cfg(all(target_os = "macos", not(debug_assertions)))]
fn use_dev_file() -> bool {
    false
}

#[cfg(all(target_os = "macos", debug_assertions))]
mod dev_file {
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    fn io_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    pub(super) fn path() -> Option<PathBuf> {
        #[cfg(test)]
        {
            static TEST_PATH: OnceLock<PathBuf> = OnceLock::new();
            return Some(
                TEST_PATH
                    .get_or_init(|| {
                        std::env::temp_dir()
                            .join(format!("unsound-dev-secrets-test-{}.json", std::process::id()))
                    })
                    .clone(),
            );
        }
        #[cfg(not(test))]
        {
            let home = std::env::var_os("HOME")?;
            let dir = PathBuf::from(home)
                .join("Library/Application Support")
                .join(super::SERVICE);
            Some(dir.join("dev-secrets.json"))
        }
    }

    fn read_map() -> BTreeMap<String, String> {
        let Some(p) = path() else {
            return BTreeMap::new();
        };
        let Ok(raw) = fs::read_to_string(&p) else {
            return BTreeMap::new();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    fn write_map(map: &BTreeMap<String, String>) -> Result<(), String> {
        let p = path().ok_or_else(|| "could not resolve dev secrets path".to_string())?;
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let body = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
        let tmp = p.with_extension("json.tmp");
        fs::write(&tmp, body).map_err(|e| e.to_string())?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
        fs::rename(&tmp, &p).map_err(|e| e.to_string())
    }

    pub(super) fn get(key: &str) -> Option<String> {
        let _g = io_lock().lock().unwrap_or_else(|e| e.into_inner());
        read_map().remove(key)
    }

    pub(super) fn set(key: &str, value: &str) -> Result<(), String> {
        let _g = io_lock().lock().unwrap_or_else(|e| e.into_inner());
        let mut map = read_map();
        map.insert(key.to_string(), value.to_string());
        write_map(&map)
    }

    pub(super) fn delete(key: &str) -> Result<(), String> {
        let _g = io_lock().lock().unwrap_or_else(|e| e.into_inner());
        let mut map = read_map();
        if map.remove(key).is_some() {
            write_map(&map)?;
        }
        Ok(())
    }
}

/// The stored secret, or `None` when absent (or the Keychain is unavailable).
#[cfg(target_os = "macos")]
pub fn get(key: &str) -> Option<String> {
    if let Some(cached) = cache().lock().unwrap_or_else(|e| e.into_inner()).get(key) {
        return cached.clone();
    }
    let val = if use_dev_file() {
        #[cfg(debug_assertions)]
        {
            dev_file::get(key)
        }
        #[cfg(not(debug_assertions))]
        {
            None
        }
    } else {
        let entry = keyring::Entry::new(SERVICE, key).ok()?;
        match entry.get_password() {
            Ok(v) => Some(v),
            Err(keyring::Error::NoEntry) => None,
            Err(e) => {
                eprintln!("[secrets] reading '{key}' failed: {e}");
                None
            }
        }
    };
    cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key.to_string(), val.clone());
    val
}

/// Store (or replace) a secret. An empty value deletes it instead.
#[cfg(target_os = "macos")]
pub fn set(key: &str, value: &str) -> Result<(), String> {
    if value.is_empty() {
        return delete(key);
    }
    if use_dev_file() {
        #[cfg(debug_assertions)]
        dev_file::set(key, value)?;
    } else {
        keyring::Entry::new(SERVICE, key)
            .and_then(|e| e.set_password(value))
            .map_err(|e| format!("could not save to the Keychain: {e}"))?;
    }
    cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key.to_string(), Some(value.to_string()));
    Ok(())
}

/// Remove a secret; removing one that isn't there is not an error.
#[cfg(target_os = "macos")]
pub fn delete(key: &str) -> Result<(), String> {
    if use_dev_file() {
        #[cfg(debug_assertions)]
        dev_file::delete(key)?;
    } else {
        let entry = keyring::Entry::new(SERVICE, key).map_err(|e| e.to_string())?;
        match entry.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => {}
            Err(e) => return Err(format!("could not remove from the Keychain: {e}")),
        }
    }
    cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key.to_string(), None);
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn get(_key: &str) -> Option<String> {
    None
}

#[cfg(not(target_os = "macos"))]
pub fn set(_key: &str, _value: &str) -> Result<(), String> {
    Err("secure credential storage is only available on macOS".into())
}

#[cfg(not(target_os = "macos"))]
pub fn delete(_key: &str) -> Result<(), String> {
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn round_trips_a_throwaway_key() {
        let key = "unsound-test-key";
        set(key, "s3cret").unwrap();
        assert_eq!(get(key).as_deref(), Some("s3cret"));
        // Verify dev file is created with owner-only 0600 permissions.
        #[cfg(debug_assertions)]
        if use_dev_file() {
            let p = dev_file::path().unwrap();
            let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        // Clear in-memory cache to verify persistence on disk.
        cache().lock().unwrap().clear();
        assert_eq!(get(key).as_deref(), Some("s3cret"));
        set(key, "").unwrap(); // empty deletes
        assert_eq!(get(key), None);
        delete(key).unwrap(); // deleting a missing key is fine
        #[cfg(debug_assertions)]
        if use_dev_file() {
            if let Some(p) = dev_file::path() {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}
