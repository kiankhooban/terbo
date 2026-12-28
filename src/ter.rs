//! Translation edit rate, matching sacreBLEU `lib_ter.py` (itself modelled on Tercom).
//!
//! sacreBLEU fills a beam-limited edit distance matrix cell by cell for every candidate shift.
//! Here a matrix row is two 64-bit masks holding the +1/-1 differences between neighbouring
//! cells (Hyyrö 2003), so a row costs a few instructions. The beam is at most 50 columns wide,
//! so a 64-column window that slides with it is enough for a reference of any length.

use crate::tokens::{Tokens, hash_token};
use hashbrown::HashTable;

const MAX_SHIFT_SIZE: usize = 10;
const MAX_SHIFT_DIST: usize = 50;
const BEAM_WIDTH: usize = 25;
const MAX_SHIFT_CANDIDATES: usize = 1000;

/// Above this many reference words, match masks are computed on demand: a precomputed table
/// grows with the square of the length.
const MAX_TABLE_WORDS: usize = 4096;

const INF: u32 = u32::MAX / 2;

/// Beam limits for one hypothesis position. Column `c` is bit `c - lo` of the row masks.
#[derive(Clone, Copy, Default)]
struct Band {
    min_col: usize,
    max_col: usize,
    lo: usize,
    /// How far the window moved since the previous row.
    shift: u32,
    /// How far `max_col` moved since the previous row.
    advance: u32,
    /// Bit of `max_col`.
    top: u32,
    /// Bits above `max_col`.
    above: u64,
    /// Columns whose diagonal predecessor is inside the previous row beam.
    diag: u64,
    /// The cell left of the window is outside the beam in this row and the previous one.
    closed_left: bool,
}

/// Matrix row `D[i][..]`, plus the bits needed to walk back through it.
#[derive(Clone, Copy, Default)]
struct Row {
    /// Bit set where `D[i][c] == D[i][c-1] + 1`.
    pos: u64,
    /// Bit set where `D[i][c] == D[i][c-1] - 1`.
    neg: u64,
    /// Bit set where `D[i][c] == D[i-1][c-1]`.
    diag_zero: u64,
    /// Bit set where `D[i][c] == D[i-1][c] + 1`.
    down_pos: u64,
    /// `D[i][max_col]`.
    value: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Beam {
    /// Every cell is inside the beam.
    Full,
    /// The beam fits the 64-column window.
    Window,
    /// Reference over 50 times longer than the hypothesis: the beam can outgrow the window.
    Wide,
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Match,
    Sub,
    /// Drop a hypothesis word.
    Del,
    /// Add a reference word.
    Ins,
}

#[derive(Clone, Copy)]
struct Candidate {
    start: usize,
    target: usize,
}

/// `words[start..start + len]` moved to `target`, seen as two adjacent blocks changing places.
struct Rotation {
    begin: usize,
    mid: usize,
    end: usize,
}

impl Rotation {
    fn new(c: Candidate, len: usize, n: usize) -> Self {
        let Candidate { start, target } = c;
        if target < start {
            Self { begin: target, mid: start, end: start + len }
        } else if target > start + len {
            Self { begin: start, mid: start + len, end: target }
        } else {
            Self { begin: start, mid: start + len, end: (target + len).min(n) }
        }
    }

    /// Upper bound on how much the exact edit distance can change: moving either block past the
    /// other is at most one deletion and one insertion per word.
    fn max_gain(&self) -> u32 {
        2 * (self.mid - self.begin).min(self.end - self.mid) as u32
    }
}

/// Buffers reused between sentence pairs.
#[derive(Default)]
pub struct Workspace {
    vocab: HashTable<(u32, u32)>,
    hyp: Vec<u32>,
    reference: Vec<u32>,
    /// `first[id]` is the first reference position of a word, `next[pos]` the following one.
    first: Vec<u32>,
    next: Vec<u32>,
    counts: Vec<u32>,
    masks: Vec<u64>,
    stride: usize,
    bands: Vec<Band>,
    rows: Vec<Row>,
    ops: Vec<Op>,
    /// For each reference position, how many hypothesis words are aligned at or before it.
    align: Vec<usize>,
    /// Prefix sums of the error positions.
    ref_err: Vec<u32>,
    hyp_err: Vec<u32>,
    candidates: [Vec<Candidate>; MAX_SHIFT_SIZE],
    shifted: Vec<u32>,
}

const NO_POS: u32 = u32::MAX;

impl Workspace {
    /// Returns (number of edits, reference length).
    pub fn translation_edit_rate(&mut self, hyp: &Tokens, reference: &Tokens) -> (usize, usize) {
        let (n_h, n_r) = (hyp.len(), reference.len());
        if n_r == 0 {
            return (n_h, 0);
        }
        if n_h == 0 {
            return (n_r, n_r);
        }
        let floor = self.load(hyp, reference);
        let edits = match self.prepare_bands() {
            Beam::Full => self.search::<{ Beam::Full as u8 }>(floor),
            Beam::Window => self.search::<{ Beam::Window as u8 }>(floor),
            Beam::Wide => self.search::<{ Beam::Wide as u8 }>(floor),
        };
        (edits as usize, n_r)
    }

    /// Replaces words by ids and returns a lower bound on the edit distance that holds for every
    /// ordering of the hypothesis: words without a counterpart must be edited.
    fn load(&mut self, hyp: &Tokens, reference: &Tokens) -> u32 {
        self.vocab.clear();
        self.reference.clear();
        self.counts.clear();
        for (i, (word, hash)) in reference.iter().enumerate() {
            let new_id = self.counts.len() as u32;
            let id = self
                .vocab
                .entry(hash, |&(at, _)| reference.get(at as usize) == word, |&(at, _)| {
                    hash_token(reference.get(at as usize))
                })
                .or_insert((i as u32, new_id))
                .get()
                .1;
            if id == new_id {
                self.counts.push(0);
            }
            self.counts[id as usize] += 1;
            self.reference.push(id);
        }

        let n_r = self.reference.len();
        let unknown = self.counts.len() as u32;
        self.first.clear();
        self.first.resize(unknown as usize + 1, NO_POS);
        self.next.clear();
        self.next.resize(n_r, NO_POS);
        for (pos, &id) in self.reference.iter().enumerate().rev() {
            self.next[pos] = self.first[id as usize];
            self.first[id as usize] = pos as u32;
        }

        self.masks.clear();
        if n_r <= MAX_TABLE_WORDS {
            self.stride = n_r / 64 + 2;
            self.masks.resize((unknown as usize + 1) * self.stride, 0);
            for (pos, &id) in self.reference.iter().enumerate() {
                self.masks[id as usize * self.stride + pos / 64] |= 1 << (pos % 64);
            }
        }

        self.hyp.clear();
        let mut common = 0;
        for (word, hash) in hyp.iter() {
            let found = self.vocab.find(hash, |&(at, _)| reference.get(at as usize) == word);
            let id = found.map_or(unknown, |&(_, id)| id);
            if let Some(left) = self.counts.get_mut(id as usize)
                && *left > 0
            {
                *left -= 1;
                common += 1;
            }
            self.hyp.push(id);
        }
        (self.hyp.len().max(n_r) - common) as u32
    }

    fn prepare_bands(&mut self) -> Beam {
        let (n_h, n_r) = (self.hyp.len(), self.reference.len());
        let ratio = n_r as f64 / n_h as f64;
        if ratio / 2.0 > BEAM_WIDTH as f64 {
            return Beam::Wide;
        }
        self.bands.clear();
        let mut prev = Band { lo: 1, ..Band::default() };
        for i in 0..=n_h {
            if i == 0 {
                self.bands.push(prev);
                continue;
            }
            let center = (i as f64 * ratio).floor() as usize;
            let min_col = center.saturating_sub(BEAM_WIDTH);
            let max_col = if i == n_h { n_r } else { n_r.min(center + BEAM_WIDTH - 1) };
            let lo = min_col.max(1);
            let top = (max_col - lo) as u32;
            let band = Band {
                min_col,
                max_col,
                lo,
                shift: (lo - prev.lo) as u32,
                advance: if i == 1 { 0 } else { (max_col - prev.max_col) as u32 },
                top,
                above: (!0u64 << top) << 1,
                diag: if i == 1 { !0 } else { low_bits(prev.max_col + 2 - lo) },
                closed_left: min_col > 0 && min_col == prev.min_col,
            };
            self.bands.push(band);
            prev = band;
        }
        if n_r < BEAM_WIDTH { Beam::Full } else { Beam::Window }
    }

    /// Bit `k` is set where reference word `lo - 1 + k` equals `word`.
    #[inline(always)]
    fn match_mask(&self, word: u32, lo: usize) -> u64 {
        let at = lo - 1;
        if self.reference.len() <= MAX_TABLE_WORDS {
            let base = word as usize * self.stride + at / 64;
            let bit = at % 64;
            (self.masks[base] >> bit) | ((self.masks[base + 1] << 1) << (63 - bit))
        } else {
            let end = self.reference.len().min(at + 64);
            self.reference[at..end]
                .iter()
                .enumerate()
                .fold(0, |mask, (k, &w)| mask | (u64::from(w == word) << k))
        }
    }

    /// Computes row `i` from row `i - 1`.
    ///
    /// Cells outside the beam count as infinite in sacreBLEU. Differences of +1 and -1 cannot
    /// express that, so each such cell instead gets a finite value too high to win a minimum
    /// against a cell inside the beam: `D + distance` from the nearest cell of its row.
    #[inline(always)]
    fn step<const BEAM: u8>(&self, prev: &Row, i: usize, word: u32) -> Row {
        let (mut pos, mut neg) = (prev.pos, prev.neg);
        let windowed = BEAM == Beam::Window as u8;
        let band = &self.bands[i];
        let mut eq;
        if windowed {
            pos = !(!pos >> band.shift);
            neg >>= band.shift;
            pos &= !u64::from(band.closed_left);
            neg |= u64::from(band.closed_left);
            eq = self.match_mask(word, band.lo) & band.diag;
        } else {
            eq = self.masks[word as usize * self.stride];
        }
        eq |= neg;
        let diag_zero = ((eq & pos).wrapping_add(pos) ^ pos) | eq;
        let down_pos = neg | !(diag_zero | pos);
        let down_neg = diag_zero & pos;
        let value = prev.value + band.advance + (down_pos >> band.top & 1) as u32
            - (down_neg >> band.top & 1) as u32;
        let down = (down_pos << 1) | 1;
        let mut new_pos = (down_neg << 1) | !(diag_zero | down);
        let mut new_neg = down & diag_zero;
        if windowed {
            new_pos |= band.above;
            new_neg &= !band.above;
        }
        Row { pos: new_pos, neg: new_neg, diag_zero, down_pos, value }
    }

    fn fill_rows<const BEAM: u8>(&mut self, from: usize) {
        let n_h = self.hyp.len();
        self.rows.truncate(from + 1);
        if from == 0 {
            self.rows.clear();
            self.rows.push(Row { pos: !0, value: self.bands[1].max_col as u32, ..Row::default() });
        }
        for i in from + 1..=n_h {
            let row = self.step::<BEAM>(&self.rows[i - 1], i, self.hyp[i - 1]);
            self.rows.push(row);
        }
    }

    fn trace_op<const BEAM: u8>(&self, i: usize, col: usize) -> Op {
        if i == 0 {
            return Op::Ins;
        }
        if col == 0 {
            return Op::Del;
        }
        let band = &self.bands[i];
        if BEAM == Beam::Window as u8 {
            if i > 1 && col > self.bands[i - 1].max_col + 1 {
                return Op::Ins;
            }
            if band.closed_left && col == band.min_col {
                return Op::Del;
            }
        }
        let (row, bit) = (&self.rows[i], col - band.lo);
        if self.hyp[i - 1] == self.reference[col - 1] {
            Op::Match
        } else if row.diag_zero >> bit & 1 == 0 {
            Op::Sub
        } else if row.down_pos >> bit & 1 == 1 {
            Op::Del
        } else {
            Op::Ins
        }
    }

    fn trace<const BEAM: u8>(&mut self) {
        self.ops.clear();
        let (mut i, mut col) = (self.hyp.len(), self.reference.len());
        while i > 0 || col > 0 {
            let op = self.trace_op::<BEAM>(i, col);
            i -= usize::from(op != Op::Ins);
            col -= usize::from(op != Op::Del);
            self.ops.push(op);
        }
    }

    fn align_from_ops(&mut self) {
        self.align.clear();
        self.ref_err.clear();
        self.hyp_err.clear();
        self.ref_err.push(0);
        self.hyp_err.push(0);
        let (mut hyp_errors, mut ref_errors) = (0, 0);
        for &op in self.ops.iter().rev() {
            let error = u32::from(op != Op::Match);
            if op != Op::Ins {
                hyp_errors += error;
                self.hyp_err.push(hyp_errors);
            }
            if op != Op::Del {
                ref_errors += error;
                self.ref_err.push(ref_errors);
                self.align.push(self.hyp_err.len() - 1);
            }
        }
    }

    /// Lists candidate shifts by length. Returns false once the candidate limit is reached.
    fn collect_candidates(&mut self, checked: &mut usize) -> bool {
        self.candidates.iter_mut().for_each(Vec::clear);
        let (n_h, n_r) = (self.hyp.len(), self.reference.len());
        for start_h in 0..n_h {
            let mut at = self.first[self.hyp[start_h] as usize];
            while at != NO_POS {
                let start_r = at as usize;
                at = self.next[start_r];
                if start_r + MAX_SHIFT_DIST < start_h {
                    continue;
                }
                if start_r > start_h + MAX_SHIFT_DIST {
                    break;
                }
                let longest = MAX_SHIFT_SIZE.min(n_h - start_h).min(n_r - start_r);
                let hyp_base = self.hyp_err[start_h];
                let ref_base = self.ref_err[start_r];
                let aligned = self.align[start_r];
                for len in 1..=longest {
                    if self.hyp[start_h + len - 1] != self.reference[start_r + len - 1] {
                        break;
                    }
                    if self.hyp_err[start_h + len] == hyp_base
                        || self.ref_err[start_r + len] == ref_base
                        || (start_h < aligned && aligned <= start_h + len)
                    {
                        continue;
                    }
                    let mut prev = usize::MAX;
                    let first = if start_r == 0 { 0 } else { self.align[start_r - 1] };
                    let targets = std::iter::once(first)
                        .chain(self.align[start_r..start_r + len].iter().copied());
                    for target in targets {
                        if target != prev {
                            prev = target;
                            *checked += 1;
                            self.candidates[len - 1].push(Candidate { start: start_h, target });
                        }
                    }
                    if *checked >= MAX_SHIFT_CANDIDATES {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Edit distance after applying a shift, reusing the rows it leaves unchanged.
    #[inline]
    fn shifted_distance<const BEAM: u8>(&self, shift: &Rotation, current: u32) -> u32 {
        let mut row = self.rows[shift.begin];
        let mut i = shift.begin;
        let moved = [&self.hyp[shift.mid..shift.end], &self.hyp[shift.begin..shift.mid]];
        for &word in moved.into_iter().flatten() {
            i += 1;
            row = self.step::<BEAM>(&row, i, word);
        }
        for &word in &self.hyp[shift.end..] {
            let old = &self.rows[i];
            if row.pos == old.pos && row.neg == old.neg {
                return current + row.value - old.value;
            }
            i += 1;
            row = self.step::<BEAM>(&row, i, word);
        }
        row.value
    }

    fn search<const BEAM: u8>(&mut self, floor: u32) -> u32 {
        let wide = BEAM == Beam::Wide as u8;
        let (n_h, n_r) = (self.hyp.len(), self.reference.len());
        let (mut shifts, mut checked, mut dirty_from) = (0, 0, 0);
        loop {
            let current = if wide {
                self.ops.clear();
                wide_distance(&self.hyp, &self.reference, Some(&mut self.ops))
            } else {
                self.fill_rows::<BEAM>(dirty_from);
                self.rows[n_h].value
            };
            if current == floor {
                return shifts + current;
            }
            if !wide {
                self.trace::<BEAM>();
            }
            self.align_from_ops();
            if !self.collect_candidates(&mut checked) {
                return shifts + current;
            }

            // The gain bound of a shift holds for the exact distance. A path of this cost cannot
            // leave the beam, so the beam distance is exact.
            let exact = BEAM == Beam::Full as u8
                || (!wide && current as usize + n_h.abs_diff(n_r) < 2 * BEAM_WIDTH - 2);
            let max_gain = current - floor;
            let mut best: Option<(u32, Candidate, usize)> = None;
            for len in (1..=MAX_SHIFT_SIZE).rev() {
                for &c in &self.candidates[len - 1] {
                    let shift = Rotation::new(c, len, n_h);
                    let bound = if exact { max_gain.min(shift.max_gain()) } else { max_gain };
                    // sacreBLEU prefers the largest gain, then the longest, earliest shift with
                    // the earliest target. Lengths are visited in decreasing order.
                    let wins = |gain: u32| match best {
                        None => gain > 0,
                        Some((g, b, l)) => {
                            gain > g
                                || (gain == g
                                    && l == len
                                    && (c.start, c.target) < (b.start, b.target))
                        }
                    };
                    if !wins(bound) {
                        continue;
                    }
                    let distance = if wide {
                        self.shifted.clear();
                        self.shifted.extend_from_slice(&self.hyp);
                        self.shifted[shift.begin..shift.end].rotate_left(shift.mid - shift.begin);
                        wide_distance(&self.shifted, &self.reference, None)
                    } else {
                        self.shifted_distance::<BEAM>(&shift, current)
                    };
                    let gain = current.saturating_sub(distance);
                    if wins(gain) {
                        best = Some((gain, c, len));
                    }
                }
            }
            let Some((_, c, len)) = best else {
                return shifts + current;
            };
            let shift = Rotation::new(c, len, n_h);
            self.hyp[shift.begin..shift.end].rotate_left(shift.mid - shift.begin);
            dirty_from = shift.begin;
            shifts += 1;
        }
    }
}

fn low_bits(n: usize) -> u64 {
    if n >= 64 { !0 } else { (1 << n) - 1 }
}

/// Cell-by-cell beam edit distance for beams wider than the 64-column window. Appends the
/// operations, last first, when `ops` is given.
fn wide_distance(hyp: &[u32], reference: &[u32], ops: Option<&mut Vec<Op>>) -> u32 {
    let (n_h, n_r) = (hyp.len(), reference.len());
    let width = n_r + 1;
    let ratio = n_r as f64 / n_h as f64;
    let beam = (ratio / 2.0 + BEAM_WIDTH as f64).ceil() as usize;
    let mut dist = vec![(INF, Op::Ins); width * (n_h + 1)];
    for (col, cell) in dist[..width].iter_mut().enumerate() {
        *cell = (col as u32, Op::Ins);
    }
    for i in 1..=n_h {
        let center = (i as f64 * ratio).floor() as usize;
        let end = if i == n_h { width } else { width.min(center + beam) };
        for col in center.saturating_sub(beam)..end {
            let up = dist[(i - 1) * width + col].0 + 1;
            let mut cell = (INF, Op::Ins);
            if col == 0 {
                cell = (up, Op::Del);
            } else {
                let diag = dist[(i - 1) * width + col - 1].0;
                let left = dist[i * width + col - 1].0 + 1;
                let first = if hyp[i - 1] == reference[col - 1] {
                    (diag, Op::Match)
                } else {
                    (diag + 1, Op::Sub)
                };
                for option in [first, (up, Op::Del), (left, Op::Ins)] {
                    if cell.0 > option.0 {
                        cell = option;
                    }
                }
            }
            dist[i * width + col] = cell;
        }
    }
    if let Some(ops) = ops {
        let (mut i, mut col) = (n_h, n_r);
        while i > 0 || col > 0 {
            let op = dist[i * width + col].1;
            i -= usize::from(op != Op::Ins);
            col -= usize::from(op != Op::Del);
            ops.push(op);
        }
    }
    dist[width * (n_h + 1) - 1].0
}
