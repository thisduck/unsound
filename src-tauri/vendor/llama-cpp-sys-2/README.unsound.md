# llama-cpp-sys-2 and llama-cpp-2 (patched)

llama-cpp-rs 0.1.161 (crates.io tarballs of `llama-cpp-sys-2` and
`llama-cpp-2`), wired in by `[patch.crates-io]` in `src-tauri/Cargo.toml`.
No crate release ships a llama.cpp that loads Inkling 2 (`inkling2`,
`inkling2_loop`), so both are vendored:

1. **llama.cpp b12611** in `llama.cpp/` (the release after b12600, which added
   Inkling 2; b12611 reads the per-expert NVFP4 scales some Inkling GGUFs use).
   Only the paths the crate's `include` list names are kept. It ships ggml
   1.0.0 (0.1.161 shipped 0.26.0).
2. **`wrapper_common.cpp`**: `common_fit_params` takes a list of model paths
   (split GGUFs); the single path is passed as a one-element list. Marked
   `unsound:`.
3. **`../llama-cpp-2`** ported to the llama.cpp 1.0 API, which dropped the
   deprecated names: `llama_model_load_from_file`, `llama_init_from_model`,
   `llama_model_free`, `llama_model_n_ctx_train`, `llama_model_n_embd`, and the
   `llama_state_*` session/state calls. `with_defrag_thold`/`defrag_thold` are
   gone (llama.cpp removed the field); `llama_perf_context_data` gained
   `n_reallocs_same`/`n_reallocs_diff`, zeroed in `PerfContextData::new`.

The ggml from this build is also what whisper.cpp (`../whisper-rs-sys`, moved
to v1.9.6, which ships the same ggml 1.0.0) and transcribe.cpp
(`../transcribe-cpp-sys`) run on.

## Updating

When a llama-cpp-rs release ships a llama.cpp at or past b12611, drop both
vendored crates and the two `[patch.crates-io]` lines, and port `src/llm.rs`
and `examples/three_engines.rs` to that release's API. Moving llama.cpp in
either case changes the ggml under all three engines: follow "Updating" in
`../whisper-rs-sys/README.md` and `../transcribe-cpp-sys/README.md`, and load
every assistant-grade model in the catalog (`src/models.rs`) once.
