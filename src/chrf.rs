//! chrF statistics, matching sacreBLEU `chrf.py`.
//!
//! Short segments are compared with bit masks of the positions of each item, long ones with a hash
//! table for each order.

use crate::tokens::{decode, hash_token, is_space, split_words};
use hashbrown::HashTable;
use std::array::from_fn;
use std::ops::Range;

pub struct Options {
    pub char_order: usize,
    pub word_order: usize,
    pub whitespace: bool,
    /// `beta ** 2`
    pub factor: f64,
    pub eps_smoothing: bool,
}

/// Longest hypothesis compared with bit masks: that time grows with the square of the length.
const MAX_MASK_LEN: usize = 512;
/// Highest order compared with bit masks. All are computed at once, as the compiler can use SIMD
/// instructions for a fixed number.
const LANES: usize = 6;

const EMPTY: u64 = u64::MAX;

/// Slot that holds the n-gram, or the empty one where it belongs. An n-gram is known by the slot
/// of its first n - 1 items in the table of that order, and its last item.
#[inline(always)]
fn find_slot(table: &[u64], prefix: u32, item: u32) -> (usize, u64) {
    let key = u64::from(prefix) << 32 | u64::from(item);
    let hash = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut slot = (hash >> 32) as usize & (table.len() - 1);
    while table[slot] != key && table[slot] != EMPTY {
        slot = (slot + 1) & (table.len() - 1);
    }
    (slot, key)
}

/// Counts the n-grams that a hypothesis shares with its references.
#[derive(Default)]
struct Matcher {
    table: Vec<u64>,
    /// For each reference, the matches of each order.
    matches: Vec<u64>,

    /// For each block of 64 hypothesis positions and each slot, a bit per position of that item.
    masks: Vec<u64>,
    slots: Vec<u32>,
    /// For each reference position and order, whether the n-gram ending there also ends at the
    /// last position of the block, and a mask that is set once the n-gram is matched.
    links: Vec<[[u64; LANES]; 2]>,

    counts: Vec<u32>,
    left: Vec<u32>,
    /// Slot of the n-gram at each hypothesis position.
    prefixes: Vec<u32>,
    /// Reference positions where the n-gram is known, and its slot.
    found: Vec<Vec<(u32, u32)>>,
}

impl Matcher {
    fn compare(&mut self, hyp: &[u32], references: &[Vec<u32>], order: usize) {
        self.matches.clear();
        self.matches.resize(references.len() * order, 0);
        if order == 0 {
            return;
        }
        self.table.clear();
        self.table
            .resize((2 * hyp.len() + 1).next_power_of_two(), EMPTY);
        if hyp.len() <= MAX_MASK_LEN && order <= LANES {
            self.build_masks(hyp);
            for (i, reference) in references.iter().enumerate() {
                let matches = self.compare_masks(reference);
                self.matches[i * order..][..order].copy_from_slice(&matches[..order]);
            }
        } else {
            self.compare_tables(hyp, references, order);
        }
    }

    fn build_masks(&mut self, hyp: &[u32]) {
        let size = self.table.len();
        self.masks.clear();
        self.masks.resize(size * hyp.len().div_ceil(64), 0);
        for (at, &item) in hyp.iter().enumerate() {
            let (slot, key) = find_slot(&self.table, 0, item);
            self.table[slot] = key;
            self.masks[at / 64 * size + slot] |= 1 << (at % 64);
        }
    }

    /// Bit `k` of `ends[n]` tells whether the n-gram of order `n + 1` that ends at the current
    /// reference position also ends at hypothesis position `k`. Each n-gram uses up the first such
    /// position that is still free.
    fn compare_masks(&mut self, reference: &[u32]) -> [u64; LANES] {
        let slot = |&item: &u32| find_slot(&self.table, 0, item).0 as u32;
        self.slots.clear();
        self.slots.extend(reference.iter().map(slot));
        self.links.clear();
        self.links.resize(reference.len(), Default::default());
        let mut matches = [0; LANES];
        for masks in self.masks.chunks_exact(self.table.len()) {
            let mut used = [0u64; LANES];
            // Where the current item would continue an n-gram.
            let mut next: [u64; LANES] = from_fn(|n| if n == 0 { !0 } else { 0 });
            for (&slot, [last, done]) in self.slots.iter().zip(&mut self.links) {
                let mask = masks[slot as usize];
                let ends = next.map(|next| next & mask);
                for n in 0..LANES {
                    let free = ends[n] & !used[n] & !done[n];
                    let first = free & free.wrapping_neg();
                    used[n] |= first;
                    done[n] |= 0u64.wrapping_sub((first | first.wrapping_neg()) >> 63);
                }
                let moved: [u64; LANES] = from_fn(|n| ends[n] << 1 | last[n]);
                *last = ends.map(|ends| ends >> 63);
                next = from_fn(|n| if n == 0 { !0 } else { moved[n - 1] });
            }
            for (matches, used) in matches.iter_mut().zip(used) {
                *matches += u64::from(used.count_ones());
            }
        }
        matches
    }

    /// Looks up all positions for one order before the next. Following one position through the
    /// orders is slower, as each lookup then has to wait for the previous one.
    fn compare_tables(&mut self, hyp: &[u32], references: &[Vec<u32>], order: usize) {
        self.prefixes.clear();
        self.prefixes.resize(hyp.len(), 0);
        self.found
            .resize_with(references.len().max(self.found.len()), Vec::new);
        for (found, reference) in self.found.iter_mut().zip(references) {
            found.clear();
            found.extend((0..reference.len() as u32).map(|at| (at, 0)));
        }
        for n in 0..order.min(hyp.len()) {
            self.table.fill(EMPTY);
            self.counts.clear();
            self.counts.resize(self.table.len(), 0);
            for (prefix, &item) in self.prefixes.iter_mut().zip(&hyp[n..]) {
                let (slot, key) = find_slot(&self.table, *prefix, item);
                self.table[slot] = key;
                self.counts[slot] += 1;
                *prefix = slot as u32;
            }
            for (i, (reference, found)) in references.iter().zip(&mut self.found).enumerate() {
                self.left.clone_from(&self.counts);
                let (mut matches, mut kept) = (0, 0);
                for k in 0..found.len() {
                    let (at, prefix) = found[k];
                    let Some(&item) = reference.get(at as usize + n) else {
                        break;
                    };
                    let (slot, key) = find_slot(&self.table, prefix, item);
                    let matched = u32::from(self.left[slot] > 0);
                    self.left[slot] -= matched;
                    matches += u64::from(matched);
                    found[kept] = (at, slot as u32);
                    kept += usize::from(self.table[slot] == key);
                }
                found.truncate(kept);
                self.matches[i * order + n] = matches;
            }
        }
    }
}

/// Buffers reused between segments.
#[derive(Default)]
pub struct Workspace {
    chars: Matcher,
    words: Matcher,
    hyp_chars: Vec<u32>,
    hyp_words: Vec<u32>,
    ref_chars: Vec<Vec<u32>>,
    ref_words: Vec<Vec<u32>>,
    /// Hash and position of the distinct words of the hypothesis.
    vocab: HashTable<(u64, usize, usize)>,
}

impl Workspace {
    /// Statistics of the reference with the best F-score, empty without references.
    pub fn statistics<'a>(
        &mut self,
        hyp: &[u8],
        references: impl ExactSizeIterator<Item = &'a [u8]>,
        options: &Options,
    ) -> Vec<u64> {
        let n_refs = references.len();
        for buffers in [&mut self.ref_chars, &mut self.ref_words] {
            buffers.resize_with(n_refs.max(buffers.len()), Vec::new);
        }
        read_chars(hyp, options.whitespace, &mut self.hyp_chars);
        if options.word_order > 0 {
            self.read_hyp_words(hyp);
        }
        for (i, reference) in references.enumerate() {
            read_chars(reference, options.whitespace, &mut self.ref_chars[i]);
            if options.word_order > 0 {
                self.read_ref_words(hyp, reference, i);
            }
        }
        let refs = &self.ref_chars[..n_refs];
        self.chars
            .compare(&self.hyp_chars, refs, options.char_order);
        let refs = &self.ref_words[..n_refs];
        self.words
            .compare(&self.hyp_words, refs, options.word_order);

        let mut best = Vec::new();
        let mut best_score = -1.0;
        for i in 0..n_refs {
            let mut stats = Vec::with_capacity(3 * (options.char_order + options.word_order));
            for (matcher, order, hyp, reference) in [
                (
                    &self.chars,
                    options.char_order,
                    &self.hyp_chars,
                    &self.ref_chars[i],
                ),
                (
                    &self.words,
                    options.word_order,
                    &self.hyp_words,
                    &self.ref_words[i],
                ),
            ] {
                for (n, &matches) in matcher.matches[i * order..][..order].iter().enumerate() {
                    let ref_count = reference.len().saturating_sub(n);
                    let hyp_count = if ref_count > 0 {
                        hyp.len().saturating_sub(n)
                    } else {
                        0
                    };
                    stats.extend([hyp_count as u64, ref_count as u64, matches]);
                }
            }
            let score = f_score(&stats, options);
            if score > best_score {
                best_score = score;
                best = stats;
            }
        }
        best
    }

    /// Numbers each word by where it first occurs in the hypothesis.
    fn read_hyp_words(&mut self, hyp: &[u8]) {
        self.vocab.clear();
        self.hyp_words.clear();
        split_punctuation(hyp, |start, end| {
            let hash = hash_token(&hyp[start..end]);
            let known = self.vocab.entry(
                hash,
                |&(_, s, e)| hyp[s..e] == hyp[start..end],
                |&(hash, ..)| hash,
            );
            let first = known.or_insert((hash, start, end)).get().1;
            self.hyp_words.push(first as u32);
        });
    }

    fn read_ref_words(&mut self, hyp: &[u8], reference: &[u8], i: usize) {
        let words = &mut self.ref_words[i];
        words.clear();
        split_punctuation(reference, |start, end| {
            let word = &reference[start..end];
            let known = self
                .vocab
                .find(hash_token(word), |&(_, s, e)| hyp[s..e] == *word);
            words.push(known.map_or(u32::MAX, |known| known.1 as u32));
        });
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

fn read_chars(mut text: &[u8], whitespace: bool, out: &mut Vec<u32>) {
    out.clear();
    out.reserve(text.len());
    while !text.is_empty() {
        let (c, len) = decode(text);
        if whitespace || !is_space(c) {
            out.push(c);
        }
        text = &text[len..];
    }
}

/// Calls `visit` with the bounds of the words, with one punctuation character split off each.
fn split_punctuation(text: &[u8], mut visit: impl FnMut(usize, usize)) {
    split_words(text, |Range { start, end }| {
        let single = decode(&text[start..]).1 == end - start;
        if !single && text[end - 1].is_ascii_punctuation() {
            visit(start, end - 1);
            visit(end - 1, end);
        } else if !single && text[start].is_ascii_punctuation() {
            visit(start, start + 1);
            visit(start + 1, end);
        } else {
            visit(start, end);
        }
    });
}
