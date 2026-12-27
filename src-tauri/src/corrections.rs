//! Local, single-pass corrections for raw dictation before model cleanup.
use crate::settings::DictEntry;

fn word_ranges(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut cursor = 0;
    text.split_whitespace()
        .map(|word| {
            let start = cursor + text[cursor..].find(word).unwrap();
            cursor = start + word.len();
            start..cursor
        })
        .collect()
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Apply literal dictionary phrases first. Process only the gaps so a user's
/// replacement can neither be overridden nor trigger a cascade.
pub fn apply(text: &str, entries: &[DictEntry], learned: &[DictEntry]) -> String {
    let lower = text.to_ascii_lowercase();
    let mut matches = Vec::new();
    let mut terms = Vec::new();
    for entry in entries {
        let to = entry.to.trim();
        if to.is_empty() {
            continue;
        }
        if eligible(to) {
            terms.push((to, sound(to)));
        }
        let from = entry.from.trim();
        if from.is_empty() {
            continue;
        }
        // ASCII folding preserves byte offsets, including around Unicode.
        for (start, _) in lower.match_indices(&from.to_ascii_lowercase()) {
            let end = start + from.len();
            if !text[..start].ends_with(word) && !text[end..].starts_with(word) {
                matches.push((start, end, to));
            }
        }
    }
    if !learned.is_empty() {
        // Learned pairs include unchanged context. Match that context without
        // copying its capitalization or punctuation into the next take.
        let tokens = |s: &str| {
            s.split_whitespace()
                .map(|w| w.trim_matches([',', '.', '?', '!']).to_ascii_lowercase())
                .collect::<Vec<_>>()
        };
        let words = tokens(text);
        let original = word_ranges(text);
        for pair in learned {
            let from = tokens(&pair.from);
            let to = tokens(&pair.to);
            let left = from.iter().zip(&to).take_while(|(a, b)| a == b).count();
            let right = from[left..]
                .iter()
                .rev()
                .zip(to[left..].iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            if left + right >= from.len().min(to.len()) {
                continue;
            }
            let target = word_ranges(&pair.to);
            let replacement = pair.to[target[left].start..target[to.len() - right - 1].end]
                .trim_matches([',', '.', '?', '!']);
            for (i, window) in words.windows(from.len()).enumerate() {
                if window != from
                    || original[i..i + from.len() - 1]
                        .iter()
                        .any(|w| text[w.clone()].ends_with(['.', '?', '!']))
                {
                    continue;
                }
                let start = original[i + left].start;
                let end = original[i + from.len() - right - 1].end;
                let end = start
                    + text[start..end]
                        .trim_end_matches([',', '.', '?', '!'])
                        .len();
                if start < end && !matches.iter().any(|&(a, b, _)| a < end && b > start) {
                    matches.push((start, end, replacement));
                }
            }
        }
    }
    // Leftmost, then longest. Keep dictionary order on ties.
    matches.sort_by_key(|&(start, end, _)| (start, std::cmp::Reverse(end)));
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end, to) in matches {
        if start >= cursor {
            correct_gap(&text[cursor..start], &terms, &mut out);
            out.push_str(to);
            cursor = end;
        }
    }
    correct_gap(&text[cursor..], &terms, &mut out);
    out
}

fn correct_gap(text: &str, terms: &[(&str, String)], out: &mut String) {
    // Match on words but splice by byte range to retain punctuation, case
    // and whitespace outside the corrected words.
    let lower = text.to_ascii_lowercase();
    let mut words = Vec::new();
    let mut offset = 0;
    for token in lower.split(|c| !word(c)).filter(|s| !s.is_empty()) {
        let start = offset + lower[offset..].find(token).unwrap();
        offset = start + token.len();
        words.push((start, offset, token));
    }
    let mut cursor = 0;
    for (i, &(start, end, token)) in words.iter().enumerate() {
        if start < cursor {
            continue;
        }
        let at = |j| words.get(j).map_or("", |&(_, _, s)| s);
        let space = |j: usize| {
            words.get(j + 1).is_some_and(|next| {
                text[words[j].1..next.0]
                    .chars()
                    .all(|c| matches!(c, ' ' | '\t'))
            })
        };
        let next = at(i + 1);
        if token == "commit" && space(i) {
            let width = match (next, at(i + 2)) {
                ("domain", _) => 1,
                ("the" | "a", "main") | ("to", "mean" | "bain" | "being") if space(i + 1) => 2,
                _ => continue,
            };
            let last = i + width;
            let gap = words
                .get(last + 1)
                .map(|w| text[words[last].1..w.0].trim_matches([' ', '\t']));
            if matches!(gap, Some("" | ","))
                && (at(last + 1) == "push"
                    || (at(last + 1) == "and" && space(last + 1) && at(last + 2) == "push"))
            {
                out.push_str(&text[cursor..words[i + 1].0]);
                out.push_str("to main");
                cursor = words[last].1;
            }
        } else if token == "deep"
            && next == "sea"
            && at(i + 2) == "1214"
            && space(i)
            && space(i + 1)
        {
            out.push_str(&text[cursor..start]);
            out.push_str("DeepSeek");
            cursor = words[i + 1].1;
        } else if !terms.is_empty()
            && eligible(token)
            && ((space(i)
                && matches!(
                    next,
                    "api" | "sdk" | "cli" | "model" | "plugin" | "repository"
                ))
                || (i > 0
                    && space(i - 1)
                    && matches!(at(i - 1), "install" | "uninstall" | "import" | "deploy")))
        {
            if let Some(replacement) = similar(token, terms) {
                out.push_str(&text[cursor..start]);
                out.push_str(replacement);
                cursor = end;
            }
        }
    }
    out.push_str(&text[cursor..]);
}

fn eligible(s: &str) -> bool {
    (6..=48).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphabetic())
}

// A lightweight English consonant key. Require spelling agreement too,
// since many unrelated words share the same key.
fn sound(s: &str) -> String {
    let mut key = String::new();
    for c in s.to_ascii_lowercase().replace("ph", "f").chars() {
        let c = match c {
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' if !key.is_empty() => continue,
            'c' | 'q' => 'k',
            'z' => 's',
            c => c,
        };
        if !key.ends_with(c) {
            key.push(c);
        }
    }
    key
}

fn similar<'a>(token: &str, terms: &[(&'a str, String)]) -> Option<&'a str> {
    let key = sound(token);
    let mut candidate = None;
    for (term, other) in terms {
        if term.eq_ignore_ascii_case(token) {
            return None;
        }
        if key == *other && one_edit(token.as_bytes(), term.as_bytes()) {
            if candidate.is_some_and(|prior| prior != *term) {
                return None;
            }
            candidate = Some(*term);
        }
    }
    candidate
}

// ASCII only. Skip the common prefix, then allow exactly one insertion,
// deletion or substitution.
fn one_edit(a: &[u8], b: &[u8]) -> bool {
    let (a, b) = if a.len() > b.len() { (b, a) } else { (a, b) };
    if b.len() - a.len() > 1 {
        return false;
    }
    let n = a
        .iter()
        .zip(b)
        .take_while(|(x, y)| x.eq_ignore_ascii_case(y))
        .count();
    n < b.len() && a[n + usize::from(a.len() == b.len())..].eq_ignore_ascii_case(&b[n + 1..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(text: &str, entries: &[DictEntry]) -> String {
        super::apply(text, entries, &[])
    }

    #[test]
    fn learned_context_is_not_retyped() {
        let pairs = [entry(
            "Please use deep seek, now.",
            "Please use DeepSeek, now.",
        )];
        assert_eq!(
            super::apply("please USE deep seek now!", &[], &pairs),
            "please USE DeepSeek now!"
        );
        assert_eq!(
            super::apply("please use deep seek. Now!", &[], &pairs),
            "please use deep seek. Now!"
        );
    }

    fn entry(from: &str, to: &str) -> DictEntry {
        DictEntry {
            from: from.into(),
            to: to.into(),
        }
    }

    #[test]
    fn git_requires_push() {
        for phrase in [
            "domain", "the main", "to mean", "to bain", "to being", "a main",
        ] {
            for suffix in [" push", " and push", ", and push"] {
                assert_eq!(
                    apply(&format!("Commit {phrase}{suffix}."), &[]),
                    format!("Commit to main{suffix}.")
                );
            }
        }
    }

    #[test]
    fn multiple_spans_preserve_surroundings() {
        let output = apply("🎙 Commit DOMAIN and push. Try Deep sea 1214!", &[]);
        assert_eq!(output, "🎙 Commit to main and push. Try DeepSeek 1214!");
        assert_eq!(apply(&output, &[]), output);
    }

    #[test]
    fn leaves_ordinary_speech_and_boundaries_alone() {
        for s in [
            "commit domain changes and push",
            "commit to being kind",
            "commit the main file",
            "commit domain. Push",
            "recommit domain and push",
            "commit domain pushups",
            "Deep sea diving",
            "Deep sea 12140",
            "deep sea. 1214",
        ] {
            assert_eq!(apply(s, &[]), s);
        }
    }

    #[test]
    fn dictionary_wins_without_cascading() {
        let entries = [
            entry("deep sea", "Ocean"),
            entry("Deep sea 1214", "Blue"),
            entry("domain", "branch"),
            entry("branch", "trunk"),
        ];
        assert_eq!(
            apply("DEEP SEA 1214, commit domain and push domains", &entries),
            "Blue, commit branch and push domains"
        );
    }

    #[test]
    fn fuzzy_needs_context_sound_spelling_and_unique_answer() {
        let entries = [
            entry("deep seek", "DeepSeek"),
            entry("deep sic", "DeepSeak"),
        ];
        for word in ["DeepSeec", "DeepSek", "DeepSeekk"] {
            let s = format!("The {word} API");
            assert_eq!(apply(&s, &entries[..1]), "The DeepSeek API");
        }
        for s in [
            "DeepSek is here",
            "DeepSek. API",
            "DeepSeed API",
            "DapSik API",
            "DeepSeek API",
        ] {
            assert_eq!(apply(s, &entries[..1]), s);
        }
        assert_eq!(apply("install DeepSek", &entries), "install DeepSek");
        assert_eq!(apply("install DeepSek", &entries[..1]), "install DeepSeek");
    }

    #[test]
    #[ignore = "manual latency benchmark, run in release mode with --ignored --nocapture"]
    fn correction_latency() {
        let mut entries: Vec<_> = (0..100)
            .map(|i| {
                let suffix = format!("{}{}", char::from(b'a' + i / 10), char::from(b'a' + i % 10));
                entry(&format!("alias {suffix}"), &format!("Product{suffix}"))
            })
            .collect();
        entries.push(entry("deep seek", "DeepSeek"));
        let text = "Commit domain and push. Try Deep sea 1214 with the DeepSek API. ".repeat(8);
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            std::hint::black_box(apply(&text, &entries));
        }
        eprintln!(
            "{} bytes, {} entries: {:?} per call",
            text.len(),
            entries.len(),
            start.elapsed() / 1000
        );
    }
}
