//! Port of the sacreBLEU `TercomTokenizer`.
//!
//! Text is UTF-8 bytes. Lone surrogates, which Python strings may contain, arrive in their
//! three-byte encoding, so the input is not always valid UTF-8.

use hashbrown::DefaultHashBuilder;
use std::hash::BuildHasher;
use std::sync::OnceLock;

/// Hash of a token. All tokens share one seed so stored hashes stay comparable.
pub fn hash_token(word: &[u8]) -> u64 {
    static STATE: OnceLock<DefaultHashBuilder> = OnceLock::new();
    STATE.get_or_init(DefaultHashBuilder::default).hash_one(word)
}

#[derive(Default)]
pub struct Tokens {
    text: Vec<u8>,
    /// End offset and hash of each token.
    ends: Vec<(usize, u64)>,
}

impl Tokens {
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    #[inline]
    pub fn get(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends[i - 1].0 };
        &self.text[start..self.ends[i].0]
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], u64)> {
        (0..self.len()).map(|i| (self.get(i), self.ends[i].1))
    }

    pub fn push(&mut self, word: &[u8]) {
        self.text.extend_from_slice(word);
        self.ends.push((self.text.len(), hash_token(word)));
    }

    fn clear(&mut self) {
        self.text.clear();
        self.ends.clear();
    }

    fn finish_word(&mut self) {
        let start = self.ends.last().map_or(0, |e| e.0);
        if self.text.len() > start {
            self.ends.push((self.text.len(), hash_token(&self.text[start..])));
        }
    }
}

#[derive(Clone, Copy)]
pub struct Tokenizer {
    pub normalized: bool,
    pub no_punct: bool,
    pub asian_support: bool,
    pub case_sensitive: bool,
}

/// Buffers for the normalization passes.
#[derive(Default)]
pub struct Scratch(Vec<u8>, Vec<u8>);

impl Tokenizer {
    /// Tokenizes `text` into `out`. Lowercases ASCII only: the caller lowercases other text.
    pub fn tokenize(&self, text: &[u8], scratch: &mut Scratch, out: &mut Tokens) {
        out.clear();
        if self.normalized {
            normalize(text, !self.case_sensitive, self.asian_support, scratch);
            self.split(&scratch.0, false, out);
        } else {
            self.split(text, !self.case_sensitive, out);
        }
    }

    /// sacreBLEU tokenizes references twice, and normalizing already normalized text can split it
    /// further. Scores only match if that is repeated here.
    pub fn tokenize_reference(&self, text: &[u8], scratch: &mut Scratch, out: &mut Tokens) {
        self.tokenize(text, scratch, out);
        if self.normalized {
            let words: Vec<&[u8]> = (0..out.len()).map(|i| out.get(i)).collect();
            let joined = words.join(&b' ');
            self.tokenize(&joined, scratch, out);
        }
    }

    fn split(&self, text: &[u8], lower: bool, out: &mut Tokens) {
        let mut i = 0;
        while i < text.len() {
            let b = text[i];
            if b < 0x80 {
                i += 1;
                if is_ascii_space(b) {
                    out.finish_word();
                } else if !(self.no_punct && is_punct(b)) {
                    out.text.push(if lower { b.to_ascii_lowercase() } else { b });
                }
                continue;
            }
            let (c, len) = decode(&text[i..]);
            if is_wide_space(c) {
                out.finish_word();
            } else if !(self.no_punct && self.asian_support && is_asian_punct(c)) {
                out.text.extend_from_slice(&text[i..i + len]);
            }
            i += len;
        }
        out.finish_word();
    }
}

/// Leaves the normalized text in `scratch.0`.
fn normalize(text: &[u8], lower: bool, asian: bool, scratch: &mut Scratch) {
    let Scratch(a, b) = scratch;

    // Join lines and decode the XML entities, `&amp;` before `&lt;` and `&gt;`.
    a.clear();
    a.push(b' ');
    let mut rest = trim_end(text);
    while let [first, tail @ ..] = rest {
        rest = tail;
        match *first {
            b'\n' => match tail {
                [b'-', after @ ..] => rest = after,
                _ => a.push(b' '),
            },
            c => a.push(if lower { c.to_ascii_lowercase() } else { c }),
        }
    }
    a.push(b' ');

    b.clear();
    let mut i = 0;
    while i < a.len() {
        let tail = &a[i..];
        let (c, len) = if tail[0] != b'&' {
            (tail[0], 1)
        } else if tail.starts_with(b"&quot;") {
            (b'"', 6)
        } else if tail.starts_with(b"&lt;") {
            (b'<', 4)
        } else if tail.starts_with(b"&gt;") {
            (b'>', 4)
        } else if tail.starts_with(b"&amp;lt;") {
            (b'<', 8)
        } else if tail.starts_with(b"&amp;gt;") {
            (b'>', 8)
        } else if tail.starts_with(b"&amp;") {
            (b'&', 5)
        } else {
            (b'&', 1)
        };
        if is_separator(c) {
            b.extend_from_slice(&[b' ', c, b' ']);
        } else {
            b.push(c);
        }
        i += len;
    }

    // "'s " -> " 's "
    a.clear();
    for (i, &c) in b.iter().enumerate() {
        if c == b'\'' && b[i + 1..].starts_with(b"s ") {
            a.push(b' ');
        }
        a.push(c);
    }

    // The three passes below mirror `re.sub`: matches do not overlap, hence `free`, the end of
    // the previous match.
    b.clear();
    let mut free = 0;
    for (i, &c) in a.iter().enumerate() {
        if is_stop(c) && i > free && !a[i - 1].is_ascii_digit() {
            b.extend_from_slice(&[b' ', c, b' ']);
            free = i + 1;
        } else {
            b.push(c);
        }
    }

    a.clear();
    free = 0;
    for (i, &c) in b.iter().enumerate() {
        if is_stop(c) && i >= free && b.get(i + 1).is_some_and(|n| !n.is_ascii_digit()) {
            a.extend_from_slice(&[b' ', c, b' ']);
            free = i + 2;
        } else {
            a.push(c);
        }
    }

    b.clear();
    let mut i = 0;
    while i < a.len() {
        let c = a[i];
        if c == b'-' && a[i - 1].is_ascii_digit() {
            b.extend_from_slice(b" - ");
            i += 1;
        } else if asian && c >= 0x80 {
            let (code, len) = decode(&a[i..]);
            let split = is_split_asian(code) || is_asian_punct(code);
            if split {
                b.push(b' ');
            }
            b.extend_from_slice(&a[i..i + len]);
            if split {
                b.push(b' ');
            }
            i += len;
        } else {
            b.push(c);
            i += 1;
        }
    }
    std::mem::swap(a, b);
}

/// Strips what `str.rstrip` strips.
fn trim_end(mut text: &[u8]) -> &[u8] {
    while let Some(&last) = text.last() {
        let len = if last < 0x80 {
            if !is_ascii_space(last) {
                break;
            }
            1
        } else {
            let start = text.iter().rposition(|b| b & 0xC0 != 0x80).unwrap_or(0);
            if !is_wide_space(decode(&text[start..]).0) {
                break;
            }
            text.len() - start
        };
        text = &text[..text.len() - len];
    }
    text
}

/// Decodes the multi-byte character at the start of `s`, surrogates included.
#[inline]
fn decode(s: &[u8]) -> (u32, usize) {
    let low = |i: usize| u32::from(s[i] & 0x3F);
    match s[0] {
        ..0xE0 => (u32::from(s[0] & 0x1F) << 6 | low(1), 2),
        0xE0..0xF0 => (u32::from(s[0] & 0x0F) << 12 | low(1) << 6 | low(2), 3),
        _ => (u32::from(s[0] & 0x07) << 18 | low(1) << 12 | low(2) << 6 | low(3), 4),
    }
}

/// ASCII characters for which Python `str.isspace` is true.
#[inline(always)]
fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | 0x09..=0x0D | 0x1C..=0x1F)
}

/// Non-ASCII characters for which Python `str.isspace` is true.
#[inline]
fn is_wide_space(c: u32) -> bool {
    matches!(c, 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
}

fn is_stop(b: u8) -> bool {
    matches!(b, b'.' | b',')
}

fn is_punct(b: u8) -> bool {
    matches!(b, b'.' | b',' | b'?' | b':' | b';' | b'!' | b'"' | b'(' | b')')
}

/// `[{-~[-` -&(-+:-@/]`
fn is_separator(b: u8) -> bool {
    matches!(b, b'{'..=b'~' | b'['..=b'`' | b' '..=b'&' | b'('..=b'+' | b':'..=b'@' | b'/')
}

/// Upper limit 0x3F22 as in sacreBLEU, although the block it names ends at 0x32FF.
fn is_split_asian(c: u32) -> bool {
    matches!(c, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x31C0..=0x31EF | 0x2E80..=0x2EFF
        | 0x3300..=0x33FF | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0x3200..=0x3F22)
}

fn is_asian_punct(c: u32) -> bool {
    matches!(c, 0x3001 | 0x3002 | 0x3008..=0x3011 | 0x3014..=0x301F | 0xFF61..=0xFF65 | 0x30FB
        | 0xFF0E | 0xFF0C | 0xFF1F | 0xFF1A | 0xFF1B | 0xFF01 | 0xFF02 | 0xFF08 | 0xFF09)
}
