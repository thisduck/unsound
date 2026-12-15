#[cfg(not(target_os = "macos"))]
use enigo::{Enigo, Keyboard, Settings as EnigoSettings};
use std::sync::mpsc;
use std::thread::JoinHandle;
use tauri::AppHandle;

/// Type `text` into the frontmost app as synthesized keystrokes. The
/// clipboard is deliberately never touched — only the explicit copy buttons
/// in the UI use it. Requires the Accessibility permission on macOS.
pub fn deliver_text(app: &AppHandle, text: &str) -> Result<(), String> {
    type_on_main(app, Input::Text(with_trailing_space(&inline_text(text))))
}

/// Trail a space so back-to-back dictations don't run their words together
/// ("hello" + "world" → "hello world"). Skip if empty or already spaced.
fn with_trailing_space(text: &str) -> String {
    if text.is_empty() || text.ends_with(char::is_whitespace) {
        text.to_string()
    } else {
        format!("{text} ")
    }
}

/// Press Return in the frontmost app (sends a dictated message).
pub fn press_return(app: &AppHandle) -> Result<(), String> {
    type_on_main(app, Input::Return)
}

enum Input {
    Text(String),
    Return,
}

// Chat apps can submit on Return or move focus on Tab. Keep formatting in
// history, but collapse runs of these separators when typing into another app.
fn inline_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut separator = false;
    for ch in text.chars() {
        if matches!(ch, '\r' | '\n' | '\t') {
            if !separator {
                out.push(' ');
            }
            separator = true;
        } else {
            out.push(ch);
            separator = false;
        }
    }
    out
}

fn type_on_main(app: &AppHandle, input: Input) -> Result<(), String> {
    // Run on the main thread (matches macOS 26 input-API expectations and keeps
    // our thread-local CGEventSource alive across calls without Send unsafety).
    let (tx, rx) = mpsc::channel::<Result<(), String>>();
    app.run_on_main_thread(move || {
        let _ = tx.send(type_input(input));
    })
    .map_err(|e| e.to_string())?;
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .map_err(|_| "typing the text timed out".to_string())?
}

/// Split Unicode text at the macOS event limit without splitting surrogate pairs.
#[cfg(any(target_os = "macos", test))]
fn unicode_chunks(text: &str) -> Vec<Vec<u16>> {
    const MAX_UTF16: usize = 20;
    let mut chunks = Vec::new();
    let mut buf = Vec::with_capacity(MAX_UTF16);
    for ch in text.chars() {
        let mut enc = [0u16; 2];
        let units = ch.encode_utf16(&mut enc);
        if buf.len() + units.len() > MAX_UTF16 {
            chunks.push(std::mem::take(&mut buf));
        }
        buf.extend_from_slice(units);
    }
    if !buf.is_empty() {
        chunks.push(buf);
    }
    chunks
}

/// Post synthesized Unicode keystrokes directly via Quartz `CGEvent`, reusing
/// one persistent `CGEventSource` on the main thread. Avoids `enigo`'s
/// `Drop` handler, which slept 20 ms per 20-char chunk on the main thread
/// (480 ms+ on a paragraph, and 20 ms on every streamed token batch).
#[cfg(target_os = "macos")]
fn type_input(input: Input) -> Result<(), String> {
    use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation, KeyCode};
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
    use std::cell::RefCell;
    use std::time::Duration;

    thread_local! {
        static EVENT_SOURCE: RefCell<Option<CGEventSource>> = const { RefCell::new(None) };
    }

    EVENT_SOURCE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let src = CGEventSource::new(CGEventSourceStateID::HIDSystemState)
                .map_err(|()| "keystroke synthesis unavailable (is Accessibility allowed?)".to_string())?;
            *slot = Some(src);
        }
        let source = slot.as_ref().unwrap();
        let Input::Text(text) = input else {
            return post_keycode(source, KeyCode::RETURN);
        };
        let chunks = unicode_chunks(&text);
        for (i, units) in chunks.iter().enumerate() {
            let event = CGEvent::new_keyboard_event(source.clone(), 0, true)
                .map_err(|()| "typing failed (is Accessibility allowed?)".to_string())?;
            event.set_string_from_utf16_unchecked(units);
            event.set_flags(CGEventFlags::CGEventFlagNull);
            event.post(CGEventTapLocation::HID);
            // Brief spacing only between consecutive chunks of a multi-chunk
            // burst so Chromium/Electron HID queues keep exact order; single
            // streaming batches pay 0 µs.
            if i + 1 < chunks.len() {
                std::thread::sleep(Duration::from_micros(500));
            }
        }
        Ok(())
    })
}

#[cfg(target_os = "macos")]
fn post_keycode(
    source: &core_graphics::event_source::CGEventSource,
    keycode: core_graphics::event::CGKeyCode,
) -> Result<(), String> {
    use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation};
    for down in [true, false] {
        let event = CGEvent::new_keyboard_event(source.clone(), keycode, down)
            .map_err(|()| "typing failed (is Accessibility allowed?)".to_string())?;
        event.set_flags(CGEventFlags::CGEventFlagNull);
        event.post(CGEventTapLocation::HID);
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn type_input(input: Input) -> Result<(), String> {
    let mut enigo = Enigo::new(&EnigoSettings::default())
        .map_err(|e| format!("keystroke synthesis unavailable: {e}"))?;
    match input {
        Input::Text(text) => enigo.text(&text),
        Input::Return => enigo.key(enigo::Key::Return, enigo::Direction::Click),
    }
    .map_err(|e| format!("typing failed (is Accessibility allowed?): {e}"))
}

// ---- typing a reply while it streams ---------------------------------------

/// How much of a streaming cleanup reply can be typed already: the part the
/// finished reply is sure to start with. `llm::cleanup` trims the reply and
/// drops a `<transcript>` wrapper; local models also cut at stop markers. So
/// hold back leading space and the opening wrapper, an unfinished `<…` (a
/// marker or the closing wrapper may be arriving), a `<…>` that ends the text
/// so far, and trailing space.
fn committable(acc: &str) -> &str {
    let s = acc.trim_start();
    let mut s = s.strip_prefix("<transcript>").unwrap_or(s).trim_start();
    if let Some(lt) = s.rfind('<') {
        let tail = &s[lt..];
        if !tail.contains('>') || tail.ends_with('>') {
            s = &s[..lt];
        }
    }
    s.trim_end()
}

enum Msg {
    /// The reply so far.
    Partial(String),
    /// The finished reply, or `None` when cleanup failed.
    Done(Option<String>),
}

/// What a `StreamTyper` typed, and why it stopped early (if it did).
pub struct Typed {
    pub text: String,
    pub stopped: Option<String>,
}

/// Types a cleanup reply into the front app as it streams, so text appears
/// at the reply's first words instead of after the last. A worker does the
/// typing, so generation never waits on keystrokes, and bursts of tokens
/// become one keystroke batch.
///
/// Only text the finished reply is sure to start with is typed, and typed
/// text is never taken back. Typing stops for good if another app comes to
/// the front: keystrokes meant for one app must not land in another.
pub struct StreamTyper {
    tx: mpsc::Sender<Msg>,
    reply: String,
    worker: JoinHandle<Typed>,
}

impl StreamTyper {
    /// Start typing into the app that is in front now.
    pub fn start(app: &AppHandle, target: Option<String>) -> Self {
        let app = app.clone();
        Self::spawn(move |text| type_on_main(&app, Input::Text(text.to_string())), crate::frontapp::frontmost_app, target)
    }

    fn spawn(
        mut type_fn: impl FnMut(&str) -> Result<(), String> + Send + 'static,
        front: impl Fn() -> Option<String> + Send + 'static,
        target: Option<String>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<Msg>();
        let worker = std::thread::spawn(move || {
            let mut typed = String::new();
            let stop = |typed: String, why: String| Typed { text: typed, stopped: Some(why) };
            while let Ok(mut msg) = rx.recv() {
                // Only the latest reply matters; `Done` is always sent last.
                while let Ok(next) = rx.try_recv() {
                    msg = next;
                }
                let (want, last) = match msg {
                    Msg::Partial(reply) => (inline_text(committable(&reply)), false),
                    Msg::Done(Some(reply)) => (with_trailing_space(&inline_text(&reply)), true),
                    Msg::Done(None) => break,
                };
                let Some(rest) = want.strip_prefix(typed.as_str()) else {
                    return stop(typed, "The cleaned-up text changed after part of it was typed, so the rest wasn't.".into());
                };
                if !rest.is_empty() {
                    if front() != target {
                        let other = front().unwrap_or_else(|| "another app".into());
                        return stop(typed, format!("Stopped typing because {other} came to the front."));
                    }
                    if let Err(e) = type_fn(rest) {
                        return stop(typed, e);
                    }
                    typed.push_str(rest);
                }
                if last {
                    break;
                }
            }
            Typed { text: typed, stopped: None }
        });
        StreamTyper { tx, reply: String::new(), worker }
    }

    /// The next piece of the reply.
    pub fn push(&mut self, chunk: &str) {
        self.reply.push_str(chunk);
        let _ = self.tx.send(Msg::Partial(self.reply.clone()));
    }

    /// Type the rest of the finished reply (and a trailing space).
    pub fn finish(self, reply: &str) -> Typed {
        let _ = self.tx.send(Msg::Done(Some(reply.to_string())));
        self.worker.join().unwrap_or_else(|_| Typed { text: String::new(), stopped: Some("typing failed".into()) })
    }

    /// Stop after whatever has been typed (cleanup failed).
    pub fn abort(self) -> Typed {
        let _ = self.tx.send(Msg::Done(None));
        self.worker.join().unwrap_or_else(|_| Typed { text: String::new(), stopped: Some("typing failed".into()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn holds_back_what_the_finished_reply_may_drop() {
        assert_eq!(committable("  Hello there "), "Hello there");
        assert_eq!(committable("<trans"), "");
        assert_eq!(committable("<transcript>"), "");
        assert_eq!(committable("<transcript>Hello, wor"), "Hello, wor");
        assert_eq!(committable("Send it Friday.</tra"), "Send it Friday.");
        assert_eq!(committable("Send it Friday.</transcript>"), "Send it Friday.");
        assert_eq!(committable("Send it Friday.<|im_"), "Send it Friday.");
        // A literal angle bracket is typed once text follows it.
        assert_eq!(committable("if a < b"), "if a");
        assert_eq!(committable("use <b> tags"), "use <b> tags");
    }

    /// A typer whose keystrokes land in `screen`, with `front` as the app in front.
    fn typer(screen: &Arc<Mutex<String>>, front: &Arc<Mutex<&'static str>>) -> StreamTyper {
        let (screen, front) = (screen.clone(), front.clone());
        StreamTyper::spawn(
            move |t| {
                screen.lock().unwrap().push_str(t);
                Ok(())
            },
            move || Some(front.lock().unwrap().to_string()),
            Some("Notes".into()),
        )
    }

    #[test]
    fn types_the_reply_as_it_streams_then_the_rest() {
        let screen = Arc::new(Mutex::new(String::new()));
        let front = Arc::new(Mutex::new("Notes"));
        let mut t = typer(&screen, &front);
        for chunk in ["<transcript>", "Can you send", " the notes", " by Friday?", "</transcript>"] {
            t.push(chunk);
        }
        // Wait for the worker to catch up, to show typing starts before the end.
        let start = std::time::Instant::now();
        while !screen.lock().unwrap().contains("Friday?") {
            assert!(start.elapsed().as_secs() < 2, "typed {:?}", screen.lock().unwrap());
            std::thread::yield_now();
        }
        let typed = t.finish("Can you send the notes by Friday?");
        assert_eq!(*screen.lock().unwrap(), "Can you send the notes by Friday? ");
        assert_eq!(typed.text, "Can you send the notes by Friday? ");
        assert!(typed.stopped.is_none());
    }

    #[test]
    fn stops_for_good_when_another_app_comes_to_the_front() {
        let screen = Arc::new(Mutex::new(String::new()));
        let front = Arc::new(Mutex::new("Notes"));
        let mut t = typer(&screen, &front);
        t.push("First part, ");
        while screen.lock().unwrap().is_empty() {
            std::thread::yield_now();
        }
        *front.lock().unwrap() = "Slack";
        t.push("second part.");
        let typed = t.finish("First part, second part.");
        assert_eq!(*screen.lock().unwrap(), "First part,");
        assert_eq!(typed.stopped.as_deref(), Some("Stopped typing because Slack came to the front."));
    }

    #[test]
    fn never_types_text_the_finished_reply_does_not_start_with() {
        let screen = Arc::new(Mutex::new(String::new()));
        let front = Arc::new(Mutex::new("Notes"));
        let mut t = typer(&screen, &front);
        t.push("Hello there");
        while screen.lock().unwrap().is_empty() {
            std::thread::yield_now();
        }
        let typed = t.finish("Hi there");
        assert_eq!(*screen.lock().unwrap(), "Hello there");
        assert!(typed.stopped.is_some());
    }

    #[test]
    fn aborting_keeps_what_was_typed() {
        let screen = Arc::new(Mutex::new(String::new()));
        let front = Arc::new(Mutex::new("Notes"));
        let mut t = typer(&screen, &front);
        t.push("Half a sentence ");
        let typed = t.abort();
        assert_eq!(typed.text, *screen.lock().unwrap());
        assert!(typed.stopped.is_none());
    }

    #[test]
    fn unicode_chunks_never_split_surrogate_pairs() {
        let s = format!("{}🚀hi", "a".repeat(19));
        assert_eq!(
            unicode_chunks(&s),
            vec![
                "a".repeat(19).encode_utf16().collect::<Vec<_>>(),
                "🚀hi".encode_utf16().collect(),
            ]
        );
    }

    #[test]
    fn dictation_separators_cannot_send_or_change_focus() {
        for separator in ["\r", "\n", "\r\n", "\n\n", "\t"] {
            assert_eq!(inline_text(&format!("First.{separator}Second.")), "First. Second.");
        }
    }

    #[test]
    fn streamed_paragraphs_keep_all_sentences_without_return() {
        let (tx, rx) = mpsc::channel();
        let mut t = StreamTyper::spawn(move |s| {
            tx.send(s.to_owned()).unwrap();
            Ok(())
        }, || None, None);
        t.push("First.\r");
        let next = || rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert_eq!(next(), "First.");
        t.push("\n\nSecond.");
        assert_eq!(next(), " Second.");
        let typed = t.finish("First.\r\n\nSecond.\nThird.");
        assert_eq!(next(), " Third. ");
        assert_eq!(typed.text, "First. Second. Third. ");
        assert!(typed.stopped.is_none());
    }
}
