//! Conservative checks on dictated text before delivering a model's cleanup.
//! The streaming caller must decide whether to buffer using the same rules.

#[derive(Debug, PartialEq)]
enum Anchor<'a> {
    Negative(&'a str),
    Condition(&'a str),
    Literal(&'a str),
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_whitespace() || matches!(c, '—' | '–'))
        .map(|s| {
            let s = s.trim_end_matches(['.', ',', ':', ';', '!', '?']);
            let s = s
                .strip_prefix("**")
                .and_then(|inner| inner.strip_suffix("**"))
                .unwrap_or(s);
            s.trim_matches(
                &[
                    '"', '`', '“', '”', '‘', '’', '\'', '(', ')', '[', ']', '<', '>', ',', ';',
                    '!', '?', ':',
                ][..],
            )
        })
        .map(|s| s.trim_end_matches('.'))
        .filter(|s| !s.is_empty())
}

fn anchor(word: &str) -> Option<Anchor<'_>> {
    let lower = word.to_ascii_lowercase().replace('’', "'");
    match lower.as_str() {
        "ok" => return None,
        "cannot" | "not" | "don't" | "dont" | "can't" | "cant" | "won't" | "wont" | "isn't"
        | "isnt" | "wasn't" | "wasnt" | "aren't" | "arent" | "weren't" | "werent" | "didn't"
        | "didnt" | "doesn't" | "doesnt" | "shouldn't" | "shouldnt" | "wouldn't" | "wouldnt"
        | "couldn't" | "couldnt" | "hasn't" | "hasnt" | "haven't" | "havent" | "hadn't"
        | "hadnt" | "mustn't" | "mustnt" | "needn't" | "ain't" => {
            return Some(Anchor::Negative("not"))
        }
        "no" | "never" | "without" | "nothing" | "neither" | "nor" | "none" | "nobody"
        | "nowhere" => return Some(Anchor::Negative(word)),
        "if" | "unless" | "until" | "except" | "only" | "provided" | "assuming" | "before"
        | "after" | "when" | "otherwise" | "whether" => return Some(Anchor::Condition(word)),
        _ => {}
    }

    let mut chars = word.chars();
    chars.next()?;
    let mixed_case = chars.any(|c| c.is_ascii_uppercase());
    let technical = word.contains(['/', '\\', '_', '@', '=', '#', '+', '%'])
        || word.contains("::")
        || word.starts_with("--")
        || word.contains('.')
        || word.contains('-') && word.len() > 1
        || mixed_case && word.len() > 1;
    (technical || word.chars().any(char::is_numeric)).then_some(Anchor::Literal(word))
}

pub fn risky(raw: &str) -> bool {
    words(raw).any(|word| anchor(word).is_some())
}

#[derive(PartialEq)]
enum Kind {
    Url,
    Number,
    Identifier,
}

fn literal_kind(s: &str) -> Kind {
    if s.contains("://") || s.starts_with("www.") {
        Kind::Url
    } else if s.chars().any(char::is_numeric) && !s.chars().any(char::is_alphabetic) {
        Kind::Number
    } else {
        Kind::Identifier
    }
}

fn grouped_number(s: &str) -> bool {
    if !s.contains(',') {
        return s.bytes().all(|c| c.is_ascii_digit());
    }
    let mut parts = s.split(',');
    let first = parts.next().unwrap_or_default();
    (1..=3).contains(&first.len())
        && first.bytes().all(|c| c.is_ascii_digit())
        && parts.all(|p| p.len() == 3 && p.bytes().all(|c| c.is_ascii_digit()))
}

fn matches_anchor(expected: &Anchor<'_>, actual: &Anchor<'_>) -> bool {
    match (expected, actual) {
        (Anchor::Negative(a), Anchor::Negative(b))
        | (Anchor::Condition(a), Anchor::Condition(b)) => a.eq_ignore_ascii_case(b),
        (Anchor::Literal(a), Anchor::Literal(b)) => {
            a == b
                || grouped_number(a)
                    && grouped_number(b)
                    && a.replace(',', "") == b.replace(',', "")
        }
        _ => false,
    }
}

fn phrase(words: &[&str], expected: &[&str]) -> bool {
    words.len() >= expected.len()
        && words
            .iter()
            .zip(expected)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

// Exempt only the abandoned part of a local repair. Never disable the whole
// guard because a speaker said "actually" somewhere in the utterance.
fn repaired(raw: &[&str], i: usize, cleaned: &[&str]) -> bool {
    let rest = &raw[i + 1..];
    let present = |word: &str| cleaned.iter().any(|w| w.eq_ignore_ascii_case(word));
    // A "no" between corrected values is part of the repair cue.
    let start = if raw[i].eq_ignore_ascii_case("no") {
        if i > 1 && raw[i - 1].eq_ignore_ascii_case("sorry") {
            i - 2
        } else {
            i.saturating_sub(1)
        }
    } else {
        i
    };
    if let Some(Anchor::Literal(old)) = anchor(raw[start]) {
        let tail = &raw[start + 1..];
        for cue in [
            &["actually"][..],
            &["sorry"],
            &["no"],
            &["wait"],
            &["i", "mean"],
            &["i", "meant"],
            &["sorry", "no"],
            &["no", "actually"],
            &["sorry", "i", "meant"],
            &["no", "i", "mean"],
        ] {
            if phrase(tail, cue) {
                if let Some(Anchor::Literal(new)) = tail.get(cue.len()).and_then(|w| anchor(w)) {
                    if literal_kind(old) == literal_kind(new) {
                        return true;
                    }
                }
            }
        }
    }
    // "Delete the file, wait don't delete it, rename it."
    if i > 0
        && raw[i - 1].eq_ignore_ascii_case("wait")
        && matches!(anchor(raw[i]), Some(Anchor::Negative("not")))
        && rest.len() >= 3
    {
        return raw[..i - 1].iter().any(|w| w.eq_ignore_ascii_case(rest[0]))
            && !present(rest[0])
            && present(rest[2]);
    }
    // "Sorry, no, not removing. I meant enhancing ..."
    if raw[i].eq_ignore_ascii_case("no") || raw[i].eq_ignore_ascii_case("not") {
        let start = if raw[i].eq_ignore_ascii_case("no") {
            i
        } else {
            i.saturating_sub(1)
        };
        let correction = &raw[start..];
        return phrase(correction, &["no", "not"])
            && correction.len() >= 6
            && phrase(&correction[3..], &["i", "meant"])
            && present(correction[5])
            && !present(correction[2]);
    }
    false
}

/// Require the protected details in order, including repeated occurrences.
/// Inserted list markers and other extra text don't consume a required detail.
pub fn validate(raw: &str, cleaned: String, lowercase: bool) -> String {
    if !risky(raw) {
        return cleaned;
    }
    let source: Vec<_> = words(raw).collect();
    let output: Vec<_> = words(&cleaned).collect();
    let negatives = |tokens: &[&str]| {
        tokens
            .iter()
            .filter(|w| matches!(anchor(w), Some(Anchor::Negative(_))))
            .count()
    };
    if negatives(&output) > negatives(&source) {
        return raw.to_owned();
    }
    let mut remaining = output.iter();
    for (i, word) in source.iter().enumerate() {
        if let Some(expected) = anchor(word) {
            if matches!(expected, Anchor::Condition(_) | Anchor::Negative(_))
                && i > 0
                && source[i - 1].eq_ignore_ascii_case(word)
            {
                continue;
            }
            if repaired(&source, i, &output) {
                continue;
            }
            let folded = lowercase
                && matches!(expected, Anchor::Literal(_))
                && !word.contains(['/', '\\', '@', '=', '_', '.']);
            if !remaining.any(|w| {
                (folded && w.eq_ignore_ascii_case(word))
                    || anchor(w).is_some_and(|a| matches_anchor(&expected, &a))
            }) {
                return raw.to_owned();
            }
        }
    }
    cleaned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lost_or_changed_details_revert_to_verbatim() {
        for (raw, bad) in [
            ("deploy if ready", "Don’t deploy if ready."),
            ("um don't deploy", "Deploy."),
            ("Never push without approval", "Never push."),
            ("Only if ready", "If ready."),
            ("Unless it fails", "If it fails."),
            ("wait until Monday", "Wait Monday."),
            ("pay 12.50%", "Pay 12.50."),
            ("use v1.2.3", "Use v1.2.4."),
            (
                "visit https://example.org/Foo?x=2",
                "Visit https://example.org/foo?x=2.",
            ),
            ("open src/lib.rs", "Open lib.rs."),
            ("call fetchData", "Call fetchdata."),
            ("git push --force-with-lease", "Git push --force."),
            ("use user_id and user_id", "Use user_id."),
            ("if 10 then 20 actually 30", "If 10 then 20."),
            ("if 10 then 20 actually 30", "If 30."),
            ("Don't remove the voice feature; enhance it", "Enhance it."),
        ] {
            assert!(risky(raw), "{raw}");
            assert_eq!(validate(raw, bad.into(), false), raw);
        }
    }

    #[test]
    fn preserves_formatting_and_explicit_repairs() {
        for (raw, good) in [
            (
                "um don’t use v1.2.3 unless ready",
                "Do not use `v1.2.3` unless ready.",
            ),
            ("OK if, if ready", "If ready."),
            ("if ready pay 1000", "If ready, pay 1,000."),
            ("don't touch user_id", "Don't touch `user_id`."),
            ("never deploy v1.2", "**Never** deploy **v1.2**."),
            ("if 10 then 20 actually 30", "If 10 then 30."),
            ("make it 15, no, 50", "Make it 50."),
            ("use v1.0 sorry I meant v2.0", "Use v2.0."),
            (
                "Delete the file, wait don't delete it, rename it.",
                "Rename the file.",
            ),
            (
                "Sorry, no, not removing. I meant enhancing the voice feature.",
                "Enhancing the voice feature.",
            ),
        ] {
            assert!(risky(raw));
            assert_eq!(validate(raw, good.into(), false), good);
        }
    }

    #[test]
    fn lowercase_style_preserves_cleanup_but_protects_paths() {
        assert_eq!(
            validate("Um call the API", "call the api".into(), true),
            "call the api"
        );
        let path = "Open src/Foo.rs";
        assert_eq!(validate(path, "open src/foo.rs".into(), true), path);
    }

    #[test]
    fn unbuffered_text_passes_through() {
        let raw = "um hello there";
        assert!(!risky(raw));
        assert_eq!(validate(raw, "Hello!".into(), false), "Hello!");
    }
}
