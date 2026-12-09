//! LocalAgreement for live meeting previews (as in whisper_streaming and
//! WhisperLiveKit): words that two consecutive previews of one utterance agree
//! on are settled, and later previews decode only the audio after them, plus
//! a little context. A preview then costs the unsettled tail, not the whole
//! utterance, so it holds the transcription thread briefly and finals wait
//! less behind it. Settled words also stop flickering. Previews only: the
//! durable final pass still transcribes each whole VAD segment.

/// Audio decoded before the cut. Without it the tail reads as a new sentence
/// (capitalized, and misheard more often: "integration" for "migration").
const LEFT_CONTEXT: i64 = 24_000; // 1.5 s at 16 kHz
/// A heard word repeating the last settled words this close to the cut is the
/// same speech heard again: word end times are approximate.
const REPEAT_WINDOW: i64 = 16_000; // 1 s
const MAX_REPEAT_WORDS: usize = 5;

/// A recognized word on the channel clock, in samples.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedWord {
    pub start: i64,
    pub end: i64,
    pub text: String,
}

/// One channel's preview state for its in-progress utterance.
#[derive(Default)]
pub struct Agreement {
    /// Identifies the utterance; a new one starts from nothing.
    utterance: Option<i64>,
    settled: Vec<String>,
    /// Channel-clock sample after the settled words.
    until: i64,
    /// The unsettled words of the last preview.
    previous: Vec<TimedWord>,
}

impl Agreement {
    /// Where to start decoding a preview of utterance `utterance` whose
    /// buffered audio begins at sample `start`.
    pub fn begin(&mut self, utterance: i64, start: i64) -> i64 {
        if self.utterance != Some(utterance) {
            *self = Agreement {
                utterance: Some(utterance),
                until: start,
                ..Default::default()
            };
        }
        (self.until - LEFT_CONTEXT).max(start)
    }

    /// Fold in the words heard from `begin`'s position on; returns the preview.
    pub fn update(&mut self, heard: Vec<TimedWord>) -> String {
        let heard = self.after_cut(heard);
        // Nothing heard (a tail too short or quiet to decode) is no evidence
        // against the last preview.
        if !heard.is_empty() {
            self.fold(heard);
        }
        self.settled
            .iter()
            .map(String::as_str)
            .chain(self.previous.iter().map(|w| w.text.as_str()))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The heard words that belong after the settled ones.
    fn after_cut(&self, mut heard: Vec<TimedWord>) -> Vec<TimedWord> {
        heard.retain(|w| (w.start + w.end) / 2 >= self.until);
        if heard.first().is_some_and(|w| w.start - self.until < REPEAT_WINDOW) {
            let most = MAX_REPEAT_WORDS.min(self.settled.len()).min(heard.len());
            if let Some(k) = (1..=most).rev().find(|&k| {
                self.settled[self.settled.len() - k..]
                    .iter()
                    .zip(&heard[..k])
                    .all(|(a, b)| same_word(a, &b.text))
            }) {
                heard.drain(..k);
            }
        }
        heard
    }

    fn fold(&mut self, heard: Vec<TimedWord>) {
        let agreed = self
            .previous
            .iter()
            .zip(&heard)
            .take_while(|(a, b)| same_word(&a.text, &b.text))
            .count();
        // Settle only words with a later word after them, so the cut falls in
        // the gap between two recognized words, never inside an unheard one.
        let n = agreed.min(heard.len() - 1);
        if n > 0 {
            let (last, next) = (&heard[n - 1], &heard[n]);
            self.until = (last.end + next.start.max(last.end)) / 2;
            self.settled.extend(heard[..n].iter().map(|w| w.text.clone()));
        }
        self.previous = heard[n..].to_vec();
    }
}

/// Words match ignoring case and punctuation: a later preview, with more
/// audio after it, often re-punctuates the same word ("on" → "on,").
fn same_word(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    norm(a) == norm(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 16; // samples per ms

    /// Words timed in ms.
    fn words(spec: &[(&str, i64, i64)]) -> Vec<TimedWord> {
        spec.iter()
            .map(|&(t, s, e)| TimedWord { start: s * MS, end: e * MS, text: t.into() })
            .collect()
    }

    #[test]
    fn settles_agreed_words_and_decodes_from_just_before_them() {
        let mut a = Agreement::default();
        assert_eq!(a.begin(1, 0), 0);
        assert_eq!(a.update(words(&[("We", 100, 400), ("should", 500, 900)])), "We should");
        // Nothing agreed yet: the next preview still covers the whole utterance.
        assert_eq!(a.begin(1, 0), 0);
        let text = a.update(words(&[
            ("We", 100, 400),
            ("should,", 500, 900),
            ("ship", 3100, 3500),
        ]));
        assert_eq!(text, "We should, ship");
        // "We should" agreed and is followed by "ship": the cut is mid-gap at
        // 2.0 s, and the next preview starts 1.5 s before it.
        assert_eq!(a.begin(1, 0), 500 * MS);
        // The context is heard again; only words after the cut count, and
        // settled words stay put.
        let text = a.update(words(&[
            ("should", 500, 900),
            ("shipping", 3100, 3600),
            ("it", 3700, 3900),
        ]));
        assert_eq!(text, "We should, shipping it");
        // A buffer that starts later bounds the context.
        assert_eq!(a.begin(1, 1_000 * MS), 1_000 * MS);
    }

    #[test]
    fn drops_settled_words_heard_again_at_the_cut() {
        let mut a = Agreement::default();
        let first = words(&[("design", 0, 400), ("review", 500, 900), ("and", 1000, 1100), ("Marcus", 1300, 1700)]);
        a.begin(1, 0);
        a.update(first.clone());
        a.begin(1, 0);
        a.update(first);
        // Settled "design review and"; the cut (1.2 s) landed before the end
        // of "and" as the model times it on the next pass.
        let text = a.update(words(&[("And", 1150, 1300), ("Marcus", 1350, 1700), ("will", 1800, 2000)]));
        assert_eq!(text, "design review and Marcus will");
    }

    #[test]
    fn never_settles_the_last_heard_word() {
        let mut a = Agreement::default();
        a.begin(1, 0);
        a.update(words(&[("hello", 100, 400)]));
        a.begin(1, 0);
        assert_eq!(a.update(words(&[("hello", 100, 400)])), "hello");
        // Its end could still grow into a longer word: keep decoding from 0.
        assert_eq!(a.begin(1, 0), 0);
    }

    #[test]
    fn a_new_utterance_starts_over() {
        let mut a = Agreement::default();
        let spoken = words(&[("one", 3000, 3200), ("two", 3400, 3600)]);
        a.begin(1, 0);
        a.update(spoken.clone());
        a.begin(1, 0);
        a.update(spoken);
        assert_eq!(a.begin(1, 0), 3_300 * MS - LEFT_CONTEXT);
        assert_eq!(a.begin(2, 5_000 * MS), 5_000 * MS);
        assert_eq!(a.update(words(&[("three", 5100, 5300)])), "three");
    }

    #[test]
    fn an_empty_preview_keeps_the_last_one() {
        let mut a = Agreement::default();
        let spoken = words(&[("one", 0, 100), ("two", 200, 300)]);
        a.begin(1, 0);
        a.update(spoken.clone());
        a.begin(1, 0);
        a.update(spoken);
        a.begin(1, 0);
        assert_eq!(a.update(Vec::new()), "one two");
    }
}
