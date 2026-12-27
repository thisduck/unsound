//! Opt-in, short-lived observation of a single delivered dictation.
//! Never read AXValue or fall back to clipboard or whole-field diffs.

#[cfg(target_os = "macos")]
pub use mac::{start, Watch};

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Field {
    count: usize,
    start: usize,
    selected: usize,
}

#[cfg(any(target_os = "macos", test))]
impl Field {
    // AX counts and offsets are UTF-16 code units, including the trailing space.
    fn span(self, now: Self, original: usize) -> Option<usize> {
        let outside = self.count.checked_sub(self.selected)?;
        let len = now.count.checked_sub(outside)?;
        if self.start > outside
            || len == 0
            || len.abs_diff(original) > 32
            || now.start < self.start
            || now.start.checked_add(now.selected)? > self.start + len
        {
            return None;
        }
        Some(len)
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::{correction, Field};
    use crate::ax;
    use core_foundation::{
        base::{CFRange, CFType, CFTypeID, CFTypeRef, TCFType},
        number::CFNumber,
        string::{CFString, CFStringRef},
    };
    use objc2_app_kit::NSWorkspace;
    use std::time::{Duration, Instant};

    const TIMEOUT: f32 = 0.05;
    const RANGE: u32 = 4; // kAXValueCFRangeType

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXValueGetTypeID() -> CFTypeID;
        fn AXValueGetValue(value: CFTypeRef, kind: u32, out: *mut CFRange) -> bool;
        fn AXValueCreate(kind: u32, range: *const CFRange) -> CFTypeRef;
        fn AXUIElementCopyParameterizedAttributeValue(
            element: CFTypeRef,
            key: CFStringRef,
            parameter: CFTypeRef,
            out: *mut CFTypeRef,
        ) -> i32;
    }

    fn foreground() -> Option<i32> {
        Some(
            NSWorkspace::sharedWorkspace()
                .frontmostApplication()?
                .processIdentifier(),
        )
    }

    fn focused(pid: i32) -> Option<CFType> {
        if foreground()? != pid {
            return None;
        }
        let field = ax::attribute(&ax::application(pid)?, "AXFocusedUIElement", TIMEOUT)?;
        let role = ax::string(ax::attribute(&field, "AXRole", TIMEOUT)?)?;
        if !matches!(role.as_str(), "AXTextField" | "AXTextArea") {
            return None;
        }
        match ax::copy(&field, "AXSubrole", TIMEOUT) {
            Ok(subrole)
                if matches!(
                    ax::string(subrole.clone()).as_deref(),
                    Some("AXSearchField" | "AXUnknown")
                ) => {}
            // Ordinary text controls often have no subrole.
            Err(-25205 | -25212) => {}
            _ => return None, // including AXSecureTextField and IPC failures
        }
        Some(field)
    }

    fn state(field: &CFType) -> Option<Field> {
        // ax::attributes filters AXValue objects, including valid ranges.
        let count = ax::attribute(field, "AXNumberOfCharacters", TIMEOUT)?
            .downcast::<CFNumber>()?
            .to_i64()?
            .try_into()
            .ok()?;
        let selection = ax::attribute(field, "AXSelectedTextRange", TIMEOUT)?;
        let mut range = CFRange {
            location: 0,
            length: 0,
        };
        // SAFETY: check the CF type first. AX checks the requested range type.
        unsafe {
            if selection.type_of() != AXValueGetTypeID()
                || !AXValueGetValue(selection.as_CFTypeRef(), RANGE, &mut range)
            {
                return None;
            }
        }
        let start = usize::try_from(range.location).ok()?;
        let selected = usize::try_from(range.length).ok()?;
        (start.checked_add(selected)? <= count).then_some(Field {
            count,
            start,
            selected,
        })
    }

    fn read(field: &CFType, start: usize, len: usize) -> Option<String> {
        let range = CFRange {
            location: start.try_into().ok()?,
            length: len.try_into().ok()?,
        };
        let key = CFString::new("AXStringForRange");
        let mut out = std::ptr::null();
        // SAFETY: focused() validated the AX element. Both Create and Copy
        // return owned references. state() set the timeout on this element.
        let text = unsafe {
            let ptr = AXValueCreate(RANGE, &range);
            if ptr.is_null() {
                return None;
            }
            let arg = CFType::wrap_under_create_rule(ptr);
            if AXUIElementCopyParameterizedAttributeValue(
                field.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                arg.as_CFTypeRef(),
                &mut out,
            ) != 0
                || out.is_null()
            {
                return None;
            }
            CFType::wrap_under_create_rule(out)
                .downcast::<CFString>()?
                .to_string()
        };
        (text.encode_utf16().count() == len).then_some(text)
    }

    // SAFETY: only holds a retained AXUIElement (checked by ax::copy).
    // Transfer ownership to one worker, never share concurrent access.
    struct Element(CFType);
    unsafe impl Send for Element {}

    pub struct Watch {
        pid: i32,
        field: Element,
        before: Field,
    }

    pub fn start() -> Option<Watch> {
        let pid = foreground()?;
        let field = focused(pid)?;
        let before = state(&field)?;
        // A suffix could drift into the observed range during an edit.
        if before.start + before.selected != before.count {
            return None;
        }
        Some(Watch {
            pid,
            field: Element(field),
            before,
        })
    }

    impl Watch {
        fn sample(&self, original: usize, delivery: bool) -> Option<String> {
            let field = focused(self.pid)?;
            if field != self.field.0 {
                return None;
            }
            let now = state(&field)?;
            let len = self.before.span(now, original)?;
            if delivery
                && (len != original || now.selected != 0 || now.start != self.before.start + len)
            {
                return None;
            }
            // A caret at the new end after growth is likely continued typing.
            // A correction must leave the delivered space after the edit.
            if !delivery && len != original && now.start >= self.before.start + len {
                return None;
            }
            let text = read(&field, self.before.start, len)?;
            // Do not combine observations from different edits or controls.
            if !text.ends_with(' ') || state(&field)? != now || focused(self.pid)? != field {
                return None;
            }
            Some(text)
        }

        pub fn finish(
            self,
            typed: &str,
            active: impl Fn() -> bool + Send + 'static,
            learn: impl FnOnce(String, String) + Send + 'static,
        ) {
            if !active() || !typed.ends_with(' ') || typed.len() > 8192 || typed.trim().is_empty() {
                return;
            }
            let typed = typed.to_owned();
            let original = typed.encode_utf16().count();
            let deadline = Instant::now() + Duration::from_secs(15);
            let _ = std::thread::Builder::new()
                .name("dictation-edit".into())
                .spawn(move || {
                    // Posted keyboard events are asynchronous.
                    std::thread::sleep(Duration::from_millis(100));
                    if Instant::now() >= deadline
                        || !active()
                        || self.sample(original, true).as_deref() != Some(&typed)
                    {
                        return;
                    }
                    let mut last = typed.clone();
                    let mut changed = Instant::now();
                    while Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(200));
                        if Instant::now() >= deadline || !active() {
                            return;
                        }
                        let Some(current) = self.sample(original, false) else {
                            return;
                        };
                        if current != last {
                            last = current;
                            changed = Instant::now();
                        } else if last != typed && changed.elapsed() >= Duration::from_millis(1200)
                        {
                            if let Some((from, to)) = correction(&typed, &last) {
                                if active() && Instant::now() < deadline {
                                    learn(from, to);
                                }
                            }
                            return;
                        }
                    }
                });
        }
    }
}

// Require one small, similar-sounding substitution surrounded by unchanged
// words. Keep up to two words per side to disambiguate future occurrences.
#[cfg(any(target_os = "macos", test))]
fn correction(old: &str, new: &str) -> Option<(String, String)> {
    let a: Vec<_> = old.split_whitespace().collect();
    let b: Vec<_> = new.split_whitespace().collect();
    let left = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let right = a[left..]
        .iter()
        .rev()
        .zip(b[left..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let x = &a[left..a.len() - right];
    let y = &b[left..b.len() - right];
    if left + right < 2 || x.len().min(y.len()) != 1 || x.len().max(y.len()) > 2 {
        return None;
    }
    fn sound(words: &[&str]) -> Option<String> {
        let s = words.concat().to_ascii_lowercase();
        if !(4..=24).contains(&s.len()) || !s.bytes().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        Some(
            s.replace("ph", "f")
                .replace('d', "t")
                .replace('k', "c")
                .replace('z', "s"),
        )
    }
    let from = sound(x)?;
    let to = sound(y)?;
    if from != to {
        // Permit one spelling difference in longer words.
        let (short, long) = if from.len() <= to.len() {
            (&from, &to)
        } else {
            (&to, &from)
        };
        let i = short
            .bytes()
            .zip(long.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        if short.len() < 5
            || i == 0
            || long.len() - short.len() > 1
            || short.get(i + usize::from(short.len() == long.len())..)? != long.get(i + 1..)?
        {
            return None;
        }
    }
    let phrase = |words: &[&str]| {
        let slice = &words[left.saturating_sub(2)..words.len() - right.saturating_sub(2)];
        let s = slice.join(" ");
        (s.len() <= 96
            && s.chars()
                .all(|c| c.is_alphabetic() || " '-.,!?".contains(c)))
        .then_some(s)
    };
    Some((phrase(&a)?, phrase(&b)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_context_for_a_word_split() {
        assert_eq!(
            correction(
                "please now commit domain and push changes ",
                "please now commit to main and push changes "
            ),
            Some((
                "now commit domain and push".into(),
                "now commit to main and push".into()
            ))
        );
        assert_eq!(
            correction("commit domain and push ", "commit to main and push "),
            Some((
                "commit domain and push".into(),
                "commit to main and push".into()
            ))
        );
    }

    #[test]
    fn rejects_rewrites_and_ambiguous_edits() {
        for edited in [
            "commit domain and push ",
            "commit this and push ",
            "commit and push ",
            "commit domain then push it ",
            "commit domain and push later ",
            "commit to main and pull ",
            "commit domain and push! ",
        ] {
            assert!(
                correction("commit domain and push ", edited).is_none(),
                "{edited}"
            );
        }
        assert!(correction("domain ", "to main ").is_none());
    }

    #[test]
    fn tracks_utf16_replacement_and_rejects_outside_caret() {
        // Replace two units after an astral character, leaving a three-unit suffix.
        let before = Field {
            count: 7,
            start: 2,
            selected: 2,
        };
        let len = "🎤 domain ".encode_utf16().count();
        let now = Field {
            count: 5 + len,
            start: 2 + len,
            selected: 0,
        };
        assert_eq!(before.span(now, len), Some(10));
        assert_eq!(
            before.span(
                Field {
                    count: now.count + 1,
                    ..now
                },
                len
            ),
            Some(11)
        );
        assert_eq!(before.span(Field { start: 1, ..now }, len), None);
        assert_eq!(before.span(Field { selected: 1, ..now }, len), None);
        assert_eq!(before.span(Field { count: 4, ..now }, len), None);
        assert_eq!(before.span(Field { count: 500, ..now }, len), None);
    }
}
