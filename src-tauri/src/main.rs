// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    if let Some(code) = unsound_lib::dispatch_asr_worker() {
        std::process::exit(code);
    }
    unsound_lib::run()
}
