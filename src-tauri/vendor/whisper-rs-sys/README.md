# whisper-rs-sys (patched)

whisper-rs-sys 0.15.0 with these changes, wired in by `[patch.crates-io]` in
`src-tauri/Cargo.toml`:

1. **One ggml.** whisper.cpp and llama.cpp each bundle ggml, the tensor
   library under both. Linked statically into one binary, only one copy of each
   ggml symbol survives, so one engine silently ran on the other's ggml version
   (whisper's 0.9 had won, leaving llama.cpp on a ggml older than its own and
   the M5 GPU's neural accelerators disabled for both). Here whisper.cpp builds
   with `WHISPER_USE_SYSTEM_GGML` against the ggml llama-cpp-sys-2 installs and
   exports (`DEP_LLAMA_GGML_CMAKE_DIR`), and links no ggml of its own.
2. **whisper.cpp v1.9.6** (was 1.9.4), the release built for ggml 1.0.0, the
   same ggml as the vendored llama.cpp b12611 (`../llama-cpp-sys-2`).
   `include/` is unchanged from 1.9.4, so whisper-rs 0.16 is unchanged.
3. **Parakeet exposed** (spike). whisper.cpp ships its own Parakeet TDT
   engine (`include/parakeet.h`, `src/parakeet.cpp`), built by the same CMake
   run on the same ggml. `wrapper.h` adds it to the bindings and `build.rs`
   links `libparakeet`, so `whisper_rs_sys::parakeet_*` is callable (used by
   `examples/asr_eval.rs` and `examples/three_engines.rs`; not by the app,
   which runs Parakeet through transcribe.cpp).
   Models: `ggml-org/parakeet-GGUF` (`ggml-parakeet-tdt-0.6b-v3-*.bin`).
   The fallback `src/bindings.rs` predates this and has no `parakeet_*`.
4. **`extern crate llama_cpp_sys_2`** in `src/lib.rs`, so a binary that uses
   whisper-rs but never touches llama-cpp-2 still links the ggml archives
   (before, such a binary failed with undefined `ggml_*`).

`whisper.cpp/` holds only what the build needs from the v1.9.6 tag: `src/`,
`cmake/`, `include/`, `CMakeLists.txt`, `LICENSE` (MIT), and
`bindings/javascript/package-tmpl.json` (read by its CMake configure).
`src/bindings.rs` is the crate's fallback, used only if bindgen fails.

## Updating llama-cpp-2

The ggml comes from llama-cpp-sys-2, so bumping llama-cpp-2 changes the ggml
whisper.cpp runs on. Bump `llama-cpp-sys-2` in `Cargo.toml` here to match, and
move `whisper.cpp/` to the whisper.cpp release whose bundled ggml
(`ggml/CMakeLists.txt`, `GGML_VERSION_MINOR`) is nearest. Then check
transcription still produces text: a mismatched ggml can fail silently — e.g.
llama-cpp-sys-2 0.1.150's ggml had a Metal im2col bug that made Whisper's
encoder output NaN (empty transcripts).

transcribe.cpp (Parakeet, `vendor/transcribe-cpp-sys`) runs on the same ggml,
so a bump must re-verify all three engines — Whisper, Parakeet and the LLM —
with the checks listed in that crate's README.
