//! Conservative checks on dictated text before delivering a model's cleanup.
//! The streaming caller must decide whether to buffer using the same rules.

#[derive(Debug, PartialEq)]
enum Anchor<'a> {
    Negative(&'a str),
    Condition(&'a str),
    Literal(&'a str),
}

fn strip_word(token: &str) -> &str {
    let s = token.trim_end_matches(['.', ',', ':', ';', '!', '?']);
    let s = s
        .strip_prefix("**")
        .and_then(|inner| inner.strip_suffix("**"))
        .unwrap_or(s);
    s.trim_matches(
        &[
            '"', '`', '“', '”', '‘', '’', '\'', '(', ')', '[', ']', '<', '>', ',', ';', '!', '?',
            ':',
        ][..],
    )
    .trim_end_matches('.')
}

fn raw_tokens(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.split(|c: char| c.is_whitespace() || matches!(c, '—' | '–'))
        .filter_map(|raw| {
            let word = strip_word(raw);
            (!word.is_empty()).then_some((raw, word))
        })
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    raw_tokens(text).map(|(_, word)| word)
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
        || word.starts_with('-') && word.chars().any(char::is_alphanumeric)
        || word.contains('.')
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

fn ordinal_value(word: &str) -> Option<u32> {
    let lower = word.to_ascii_lowercase();
    let digits = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u32>().ok().filter(|n| (1..=20).contains(n))
}

fn list_marker_value(word: &str) -> Option<(u32, bool)> {
    if let Some(n) = ordinal_value(word) {
        return Some((n, true));
    }
    if !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()) {
        let n = word.parse::<u32>().ok().filter(|n| (1..=20).contains(n))?;
        return Some((n, false));
    }
    None
}

fn strip_markdown_list_marker(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    for bullet in ["- ", "* ", "• "] {
        if let Some(rest) = trimmed.strip_prefix(bullet) {
            return Some(rest);
        }
    }
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len > 0 {
        let rest = &trimmed[digits_len..];
        if let Some(body) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
            return Some(body);
        }
    }
    None
}

fn markdown_list_bodies(cleaned: &str) -> (usize, Vec<&str>) {
    let mut items = 0usize;
    let mut lines = Vec::new();
    for line in cleaned.lines() {
        if let Some(body) = strip_markdown_list_marker(line) {
            items += 1;
            lines.push(body);
        } else {
            lines.push(line);
        }
    }
    (items, lines)
}

/// Spoken numeric or ordinal list markers ("1,", "2nd,", "number 1") that
/// cleanup may replace with Markdown list markers ("1.", "2.", "-").
fn spoken_list_marker(
    source: &[(&str, &str)],
    i: usize,
    last_marker: Option<u32>,
) -> Option<u32> {
    let (raw_tok, word) = source[i];
    let (value, is_ordinal) = list_marker_value(word)?;
    let has_delimiter = raw_tok.ends_with([',', '.', ':', ')']);
    let prev = i.checked_sub(1).map(|p| source[p]);
    let after_sentence = prev.is_none_or(|(r, _)| r.ends_with(['.', ':', '!', '?']));
    let after_boundary = after_sentence
        || prev.is_some_and(|(r, w)| {
            r.ends_with([',', ';', ')'])
                || matches!(
                    w.to_ascii_lowercase().as_str(),
                    "and" | "then" | "also" | "number" | "item" | "point" | "step" | "option"
                )
        });
    if !after_boundary {
        return None;
    }
    let after_number_word = prev.is_some_and(|(_, w)| w.eq_ignore_ascii_case("number"));
    let sequential_bare = after_sentence && (value == 1 || last_marker.is_some_and(|p| value == p + 1));
    (is_ordinal || has_delimiter || after_number_word || sequential_bare).then_some(value)
}

/// Require the protected details in order, including repeated occurrences.
/// Inserted list markers and other extra text don't consume a required detail.
pub fn validate(raw: &str, cleaned: String, lowercase: bool) -> String {
    if !risky(raw) {
        return cleaned;
    }
    let source_raw: Vec<_> = raw_tokens(raw).collect();
    let source: Vec<_> = source_raw.iter().map(|&(_, w)| w).collect();
    let (list_items, list_lines) = markdown_list_bodies(&cleaned);
    let output: Vec<_> = if list_items >= 2 {
        list_lines.into_iter().flat_map(words).collect()
    } else {
        words(&cleaned).collect()
    };
    let negatives = |tokens: &[&str]| {
        tokens
            .iter()
            .filter(|w| matches!(anchor(w), Some(Anchor::Negative(_))))
            .count()
    };
    if negatives(&output) > negatives(&source) {
        return raw.to_owned();
    }
    let mut exempted_list_markers = 0usize;
    let mut last_list_marker = None;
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
            if list_items >= 2 && exempted_list_markers < list_items {
                if let Some(n) = spoken_list_marker(&source_raw, i, last_list_marker) {
                    exempted_list_markers += 1;
                    last_list_marker = Some(n);
                    continue;
                }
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

    #[test]
    fn markdown_lists_preserve_spoken_markers_and_still_protect_body_numbers() {
        for (raw, good) in [
            (
                "A few issues. 1, fix the lag. 2nd, clean up the layout. C, add anti-gravity.",
                "A few issues:\n\n1. Fix the lag.\n2. Clean up the layout.\n3. Add Antigravity.",
            ),
            (
                "A few issues. 1, fix the lag. 2, clean up the layout. 3, add anti-gravity.",
                "A few issues:\n\n- Fix the lag.\n- Clean up the layout.\n- Add Antigravity.",
            ),
            (
                "1st, update the changelog. 2nd, bump the version. 3rd, tag the commit.",
                "- Update the changelog.\n- Bump the version.\n- Tag the commit.",
            ),
            (
                "Two bugs. 1, pay 2 dollars. 2, pay 3 dollars.",
                "Two bugs:\n\n1. Pay 2 dollars.\n2. Pay 3 dollars.",
            ),
            (
                "A few issues with CLI. One, when I type slash usage it hangs, and 2nd let's clean this up, and then C let's add anti-gravity.",
                "A few issues with the CLI:\n\n1. When I type `/usage`, it hangs.\n2. Let's clean this up.\n3. Let's add Antigravity.",
            ),
            (
                "A few issues. 1 fix the lag. 2 clean up the UI.",
                "A few issues:\n\n- Fix the lag.\n- Clean up the UI.",
            ),
        ] {
            assert_eq!(validate(raw, good.into(), false), good, "raw={raw}");
        }

        // Body numbers must still be protected even when list markers are present.
        let dropped_body_num = "Two bugs. 1, pay 2 dollars. 2, pay 3 dollars.";
        assert_eq!(
            validate(
                dropped_body_num,
                "Two bugs:\n\n1. Pay dollars.\n2. Pay 3 dollars.".into(),
                false
            ),
            dropped_body_num
        );
        let dropped_flag = "Run git push -f now.";
        assert_eq!(
            validate(dropped_flag, "Run git push now.".into(), false),
            dropped_flag
        );
    }
}
