//! chrF statistics, matching sacreBLEU `chrf.py`.
//!
//! The n-grams of the hypothesis form a trie. Walking a reference through it counts the matches
//! of all orders at once, and stops at the first order that has none.

use crate::tokens::{decode, hash_token, split_words};
use hashbrown::{HashMap, HashTable};

pub struct Options {
    pub char_order: usize,
    pub word_order: usize,
    pub whitespace: bool,
    /// `beta ** 2`
    pub factor: f64,
    pub eps_smoothing: bool,
}

/// Trie over the n-grams of one sequence. Node 0 is the root.
#[derive(Default)]
struct Trie {
    children: HashMap<(u32, u32), u32>,
    counts: Vec<u32>,
    /// Counts not yet matched by the current reference.
    left: Vec<u32>,
}

impl Trie {
    fn build(&mut self, sequence: &[u32], order: usize) {
        self.children.clear();
        self.counts.clear();
        self.counts.push(0);
        for start in 0..sequence.len() {
            let mut node = 0;
            for &item in sequence[start..].iter().take(order) {
                let next = self.counts.len() as u32;
                node = *self.children.entry((node, item)).or_insert(next);
                if node == next {
                    self.counts.push(0);
                }
                self.counts[node as usize] += 1;
            }
        }
    }

    /// Appends [hypothesis count, reference count, matches] for each order.
    fn compare(&mut self, hyp_len: usize, reference: &[u32], order: usize, stats: &mut Vec<u64>) {
        let base = stats.len();
        for n in 1..=order {
            let ref_count = (reference.len() + 1).saturating_sub(n);
            let hyp_count = if ref_count > 0 {
                (hyp_len + 1).saturating_sub(n)
            } else {
                0
            };
            stats.extend([hyp_count as u64, ref_count as u64, 0]);
        }
        self.left.clear();
        self.left.extend_from_slice(&self.counts);
        for start in 0..reference.len() {
            let mut node = 0;
            for (n, &item) in reference[start..].iter().take(order).enumerate() {
                let Some(&next) = self.children.get(&(node, item)) else {
                    break;
                };
                node = next;
                if self.left[node as usize] > 0 {
                    self.left[node as usize] -= 1;
                    stats[base + 3 * n + 2] += 1;
                }
            }
        }
    }
}

/// Buffers reused between segments.
#[derive(Default)]
pub struct Workspace {
    chars: Trie,
    words: Trie,
    hyp_chars: Vec<u32>,
    hyp_words: Vec<u32>,
    ref_chars: Vec<u32>,
    ref_words: Vec<u32>,
    vocab: HashTable<(u64, u32)>,
    /// Text of the words in `vocab`, by id.
    vocab_text: Vec<Vec<u8>>,
}

impl Workspace {
    /// Statistics of the reference with the best F-score, empty without references.
    pub fn statistics<'a>(
        &mut self,
        hyp: &[u8],
        references: impl Iterator<Item = &'a [u8]>,
        options: &Options,
    ) -> Vec<u64> {
        let &Options {
            char_order,
            word_order,
            ..
        } = options;
        read_chars(hyp, options.whitespace, &mut self.hyp_chars);
        self.chars.build(&self.hyp_chars, char_order);
        self.vocab.clear();
        self.vocab_text.clear();
        if word_order > 0 {
            read_words(
                hyp,
                &mut self.vocab,
                &mut self.vocab_text,
                &mut self.hyp_words,
            );
            self.words.build(&self.hyp_words, word_order);
        }

        let mut best = Vec::new();
        let mut best_score = -1.0;
        for reference in references {
            let mut stats = Vec::with_capacity(3 * (char_order + word_order));
            read_chars(reference, options.whitespace, &mut self.ref_chars);
            self.chars.compare(
                self.hyp_chars.len(),
                &self.ref_chars,
                char_order,
                &mut stats,
            );
            if word_order > 0 {
                read_words(
                    reference,
                    &mut self.vocab,
                    &mut self.vocab_text,
                    &mut self.ref_words,
                );
                self.words.compare(
                    self.hyp_words.len(),
                    &self.ref_words,
                    word_order,
                    &mut stats,
                );
            }
            let score = f_score(&stats, options);
            if score > best_score {
                best_score = score;
                best = stats;
            }
        }
        best
    }
}

/// Repeats the floating point operations of sacreBLEU in the same order, so that the same
/// reference wins.
fn f_score(stats: &[u64], options: &Options) -> f64 {
    const EPS: f64 = 1e-16;
    let factor = options.factor;
    let (mut score, mut avg_prec, mut avg_rec, mut effective_order) = (0.0, 0.0, 0.0, 0.0);
    for order in stats.as_chunks::<3>().0 {
        let [n_hyp, n_ref, n_match] = [order[0] as f64, order[1] as f64, order[2] as f64];
        let prec = if n_hyp > 0.0 { n_match / n_hyp } else { EPS };
        let rec = if n_ref > 0.0 { n_match / n_ref } else { EPS };
        let denom = factor * prec + rec;
        score += if denom > 0.0 {
            (1.0 + factor) * prec * rec / denom
        } else {
            EPS
        };
        if n_hyp > 0.0 && n_ref > 0.0 {
            avg_prec += prec;
            avg_rec += rec;
            effective_order += 1.0;
        }
    }
    if options.eps_smoothing {
        return 100.0 * score / (stats.len() / 3) as f64;
    }
    if effective_order == 0.0 {
        return 0.0;
    }
    avg_prec /= effective_order;
    avg_rec /= effective_order;
    if avg_prec + avg_rec == 0.0 {
        return 0.0;
    }
    100.0 * ((1.0 + factor) * avg_prec * avg_rec / (factor * avg_prec + avg_rec))
}

fn read_chars(text: &[u8], whitespace: bool, out: &mut Vec<u32>) {
    out.clear();
    let mut read = |mut text: &[u8]| {
        while !text.is_empty() {
            let (c, len) = decode(text);
            out.push(c);
            text = &text[len..];
        }
    };
    if whitespace {
        read(text);
    } else {
        split_words(text, |range| read(&text[range]));
    }
}

/// Reads the ids of the words, with one punctuation character split off each.
fn read_words(
    text: &[u8],
    vocab: &mut HashTable<(u64, u32)>,
    vocab_text: &mut Vec<Vec<u8>>,
    out: &mut Vec<u32>,
) {
    out.clear();
    let mut push = |word: &[u8]| {
        let hash = hash_token(word);
        let new_id = vocab_text.len() as u32;
        let id = vocab
            .entry(
                hash,
                |&(_, id)| vocab_text[id as usize] == word,
                |&(hash, _)| hash,
            )
            .or_insert((hash, new_id))
            .get()
            .1;
        if id == new_id {
            vocab_text.push(word.to_vec());
        }
        out.push(id);
    };
    split_words(text, |range| {
        let word = &text[range];
        let single = decode(word).1 == word.len();
        let last = word.len() - 1;
        if !single && word[last].is_ascii_punctuation() {
            push(&word[..last]);
            push(&word[last..]);
        } else if !single && word[0].is_ascii_punctuation() {
            push(&word[..1]);
            push(&word[1..]);
        } else {
            push(word);
        }
    });
}
