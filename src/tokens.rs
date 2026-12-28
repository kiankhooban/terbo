// Copyright 2020 Memsource (the sacreBLEU implementation)
// Copyright 2026 Kian Khooban
// Licensed under the Apache License, Version 2.0. Rewritten in Rust and modified from
// sacreBLEU `tokenizers/tokenizer_ter.py`.

//! Port of the sacreBLEU `TercomTokenizer`.
//!
//! Text is UTF-8 bytes. Lone surrogates, which Python strings may contain, arrive in their
//! three-byte encoding, so the input is not always valid UTF-8.

use hashbrown::DefaultHashBuilder;
use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::OnceLock;

/// Hash of a token. All tokens share one seed so stored hashes stay comparable.
pub fn hash_token(word: &[u8]) -> u64 {
    static STATE: OnceLock<DefaultHashBuilder> = OnceLock::new();
    STATE
        .get_or_init(DefaultHashBuilder::default)
        .hash_one(word)
}

struct Word {
    start: usize,
    end: usize,
    hash: u64,
}

#[derive(Default)]
pub struct Tokens {
    text: Vec<u8>,
    words: Vec<Word>,
}

impl Tokens {
    pub fn len(&self) -> usize {
        self.words.len()
    }

    #[inline]
    pub fn get(&self, i: usize) -> &[u8] {
        let word = &self.words[i];
        &self.text[word.start..word.end]
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], u64)> {
        self.words
            .iter()
            .map(|w| (&self.text[w.start..w.end], w.hash))
    }

    pub fn push(&mut self, word: &[u8]) {
        let start = self.text.len();
        self.text.extend_from_slice(word);
        self.words.push(Word {
            start,
            end: self.text.len(),
            hash: hash_token(word),
        });
    }

    fn clear(&mut self) {
        self.text.clear();
        self.words.clear();
    }
}

#[derive(Clone, Copy)]
pub struct Tokenizer {
    pub normalized: bool,
    pub no_punct: bool,
    pub asian_support: bool,
    pub case_sensitive: bool,
    /// Follow Tercom where sacreBLEU normalizes differently.
    pub fixed: bool,
}

/// Buffers for the normalization passes.
#[derive(Default)]
pub struct Scratch {
    current: Vec<u8>,
    other: Vec<u8>,
    lowered: Vec<u8>,
}

impl Tokenizer {
    /// Tokenizes `text` into `out`. Text that fails `can_lowercase` must already be lowercase if
    /// this tokenizer is case-insensitive.
    pub fn tokenize(&self, text: &[u8], scratch: &mut Scratch, out: &mut Tokens) {
        out.clear();
        if self.normalized {
            let mut text = if self.fixed { text } else { trim_end(text) };
            let mut lowered = std::mem::take(&mut scratch.lowered);
            if !self.case_sensitive {
                lowercase(text, &mut lowered);
                text = &lowered;
            }
            normalize(text, self.asian_support, self.fixed, scratch);
            scratch.lowered = lowered;
            self.split(&scratch.current, false, out);
        } else {
            self.split(text, !self.case_sensitive, out);
        }
    }

    /// sacreBLEU tokenizes references twice, and normalizing already normalized text can split it
    /// further. Unless `fixed` is set, that is repeated here so that scores match.
    pub fn tokenize_reference(&self, text: &[u8], scratch: &mut Scratch, out: &mut Tokens) {
        self.tokenize(text, scratch, out);
        if self.normalized && !self.fixed && out.iter().any(|(word, _)| normalization_splits(word))
        {
            let words: Vec<&[u8]> = out.iter().map(|(word, _)| word).collect();
            let joined = words.join(&b' ');
            self.tokenize(&joined, scratch, out);
        }
    }

    fn split(&self, text: &[u8], lower: bool, out: &mut Tokens) {
        if self.no_punct {
            out.text.reserve(text.len());
            let mut i = 0;
            while i < text.len() {
                let (c, len) = decode(&text[i..]);
                if lower && c < LOWERCASE_LIMIT {
                    if !is_punct(c) {
                        push_lowercase(c, &mut out.text);
                    }
                } else if !(is_punct(c) || self.asian_support && is_asian_punct(c)) {
                    out.text.extend_from_slice(&text[i..i + len]);
                }
                i += len;
            }
        } else if lower {
            lowercase(text, &mut out.text);
        } else {
            out.text.extend_from_slice(text);
        }
        out.words.reserve(out.text.len() / 5 + 1);
        let words = &mut out.words;
        split_words(&out.text, |range| {
            words.push(Word {
                start: range.start,
                end: range.end,
                hash: hash_token(&out.text[range]),
            });
        });
    }
}

/// Calls `visit` with the position of each word, split like Python `str.split`.
#[inline]
pub fn split_words(text: &[u8], mut visit: impl FnMut(Range<usize>)) {
    let (mut start, mut i) = (0, 0);
    while i < text.len() {
        if !MAY_START_SPACE[text[i] as usize] {
            i += 1;
            continue;
        }
        let (c, len) = decode(&text[i..]);
        if is_space(c) {
            if i > start {
                visit(start..i);
            }
            start = i + len;
        }
        i += len;
    }
    if text.len() > start {
        visit(start..text.len());
    }
}

/// First bytes of the encoded whitespace characters.
const MAY_START_SPACE: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0;
    while b < 0x80 {
        table[b] = is_space(b as u32);
        b += 1;
    }
    table[0xC2] = true;
    table[0xE1] = true;
    table[0xE2] = true;
    table[0xE3] = true;
    table
};

/// Characters from here on are left unchanged by `lowercase`.
const LOWERCASE_LIMIT: u32 = 0x530;

/// Whether `lowercase` gives the same result as Python `str.lower`.
///
/// Covers common Latin, Greek and Cyrillic, scripts without case, punctuation and CJK. Everything
/// else is left to Python, although not all of it needs that. A capital sigma is only covered
/// directly before a letter: elsewhere it may be word-final, which changes its lowercase form.
pub fn can_lowercase(text: &str) -> bool {
    if text.is_ascii() {
        return true;
    }
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c.is_ascii() {
            let rest = chars.as_str();
            chars = rest[ascii_prefix(rest.as_bytes()).len()..].chars();
            continue;
        }
        let covered = match c {
            'Σ' => chars.clone().next().is_some_and(
                |n| matches!(n, 'a'..='z' | 'A'..='Z' | 'Α'..='Ρ' | 'Σ'..='Ω' | 'ά'..='ώ'),
            ),
            '\0'..='\u{12F}' | '\u{131}'..='\u{24F}' | '\u{370}'..='\u{52F}' => true,
            '\u{590}'..='\u{109F}' | '\u{2000}'..='\u{20FF}' | '\u{2E80}'..='\u{A3FF}' => true,
            '\u{AC00}'..='\u{D7A3}' | '\u{FF00}'..='\u{FF20}' | '\u{FF3B}'..='\u{FFEF}' => true,
            _ => false,
        };
        if !covered {
            return false;
        }
    }
    true
}

fn ascii_prefix(text: &[u8]) -> &[u8] {
    let end = text.iter().position(|b| !b.is_ascii());
    &text[..end.unwrap_or(text.len())]
}

fn push_lowercase(c: u32, out: &mut Vec<u8>) {
    if c < 0x80 {
        out.push((c as u8).to_ascii_lowercase());
        return;
    }
    for lower in char::from_u32(c).into_iter().flat_map(char::to_lowercase) {
        out.extend_from_slice(lower.encode_utf8(&mut [0; 4]).as_bytes());
    }
}

pub fn lowercase(text: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(text.len());
    let mut i = 0;
    while i < text.len() {
        if text[i].is_ascii() {
            let ascii = ascii_prefix(&text[i..]);
            let start = out.len();
            out.extend_from_slice(ascii);
            out[start..].make_ascii_lowercase();
            i += ascii.len();
            continue;
        }
        let (c, len) = decode(&text[i..]);
        if c < LOWERCASE_LIMIT {
            push_lowercase(c, out);
        } else {
            out.extend_from_slice(&text[i..i + len]);
        }
        i += len;
    }
}

/// Whether normalizing a token again can split it. Separators, entities and split characters are
/// tokens of their own after the first time.
fn normalization_splits(word: &[u8]) -> bool {
    let digit = |i: usize| word.get(i).is_some_and(u8::is_ascii_digit);
    word.len() > 1
        && (word.ends_with(b"'s")
            || word.iter().enumerate().any(|(i, &b)| match b {
                b'.' | b',' => i == 0 || !digit(i - 1) || !digit(i + 1),
                b'-' => i > 0 && digit(i - 1),
                _ => false,
            }))
}

/// Leaves the normalized text in `scratch.current`.
fn normalize(text: &[u8], asian: bool, fixed: bool, scratch: &mut Scratch) {
    let Scratch {
        current: a,
        other: b,
        ..
    } = scratch;

    // Join lines. Tercom drops a hyphen that ends a line, sacreBLEU one that starts a line.
    a.clear();
    a.push(b' ');
    a.extend_from_slice(text);
    a.push(b' ');
    if fixed {
        remove(a, b, b"<skipped>");
        remove(a, b, b"-\n");
    } else {
        remove(a, b, b"\n-");
    }
    replace(a, b, |s, i| (s[i] == b'\n').then_some((" ", 1)));

    // Decode the XML entities, `&amp;` before `&lt;` and `&gt;`, and pad separators.
    b.clear();
    let mut copied = 0;
    let mut i = 0;
    while i < a.len() {
        if !is_separator(a[i]) {
            i += 1;
            continue;
        }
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
        b.extend_from_slice(&a[copied..i]);
        b.extend_from_slice(&[b' ', c, b' ']);
        i += len;
        copied = i;
    }
    b.extend_from_slice(&a[copied..]);
    std::mem::swap(a, b);

    // "'s " -> " 's "
    replace(a, b, |s, i| {
        (s[i] == b'\'' && s[i + 1..].starts_with(b"s ")).then_some((" '", 1))
    });

    // The passes below mirror `re.sub`: matches do not overlap, hence `free`, the end of the
    // previous match.
    let mut free = 0;
    replace(a, b, |s, i| {
        let split = is_stop(s[i]) && i > free && !s[i - 1].is_ascii_digit();
        split.then(|| {
            free = i + 1;
            (pad_stop(s[i]), 1)
        })
    });
    free = 0;
    replace(a, b, |s, i| {
        let split = is_stop(s[i]) && i >= free && s.get(i + 1).is_some_and(|n| !n.is_ascii_digit());
        split.then(|| {
            // The match includes the next character. Its further bytes are never a stop.
            free = i + 2;
            (pad_stop(s[i]), 1)
        })
    });
    replace(a, b, |s, i| {
        (s[i] == b'-' && s[i - 1].is_ascii_digit()).then_some((" - ", 1))
    });

    if asian {
        b.clear();
        let mut previous = None;
        let mut i = 0;
        while i < a.len() {
            let (c, len) = decode(&a[i..]);
            let split = is_split_asian(c) || is_asian_punct(c);
            let script = if fixed { kana_script(c) } else { None };
            if split || script != previous {
                b.push(b' ');
            }
            b.extend_from_slice(&a[i..i + len]);
            if split {
                b.push(b' ');
            }
            previous = script;
            i += len;
        }
        std::mem::swap(a, b);
    }
}

fn remove(text: &mut Vec<u8>, other: &mut Vec<u8>, pattern: &[u8]) {
    let mut free = 0;
    replace(text, other, |s, i| {
        let found = s[i] == pattern[0] && i >= free && s[i..].starts_with(pattern);
        found.then(|| {
            free = i + pattern.len();
            ("", pattern.len())
        })
    });
}

/// Rewrites `text`. `edit` returns the replacement for the bytes at a position and their number.
#[inline(always)]
fn replace(
    text: &mut Vec<u8>,
    other: &mut Vec<u8>,
    mut edit: impl FnMut(&[u8], usize) -> Option<(&'static str, usize)>,
) {
    other.clear();
    let mut copied = 0;
    for i in 0..text.len() {
        if let Some((new, len)) = edit(text, i) {
            other.extend_from_slice(&text[copied..i]);
            other.extend_from_slice(new.as_bytes());
            copied = i + len;
        }
    }
    if copied > 0 {
        other.extend_from_slice(&text[copied..]);
        std::mem::swap(text, other);
    }
}

fn pad_stop(b: u8) -> &'static str {
    if b == b'.' { " . " } else { " , " }
}

/// Strips what `str.rstrip` strips.
fn trim_end(mut text: &[u8]) -> &[u8] {
    while let Some(&last) = text.last() {
        let start = if last < 0x80 {
            text.len() - 1
        } else {
            text.iter().rposition(|b| b & 0xC0 != 0x80).unwrap_or(0)
        };
        if !is_space(decode(&text[start..]).0) {
            break;
        }
        text = &text[..start];
    }
    text
}

/// Decodes the character at the start of `s`, surrogates included.
#[inline]
pub fn decode(s: &[u8]) -> (u32, usize) {
    let low = |i: usize| u32::from(s[i] & 0x3F);
    match s[0] {
        ..0x80 => (u32::from(s[0]), 1),
        0x80..0xE0 => (u32::from(s[0] & 0x1F) << 6 | low(1), 2),
        0xE0..0xF0 => (u32::from(s[0] & 0x0F) << 12 | low(1) << 6 | low(2), 3),
        _ => (
            u32::from(s[0] & 0x07) << 18 | low(1) << 12 | low(2) << 6 | low(3),
            4,
        ),
    }
}

/// Characters for which Python `str.isspace` is true.
#[inline]
pub const fn is_space(c: u32) -> bool {
    matches!(c, 0x20 | 0x09..=0x0D | 0x1C..=0x1F | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028
        | 0x2029 | 0x202F | 0x205F | 0x3000)
}

fn is_stop(b: u8) -> bool {
    matches!(b, b'.' | b',')
}

fn is_punct(c: u32) -> bool {
    u8::try_from(c).is_ok_and(|b| b".,?:;!\"()".contains(&b))
}

/// `[{-~[-` -&(-+:-@/]`, except for the space: padding it changes no token.
fn is_separator(b: u8) -> bool {
    matches!(b, b'{'..=b'~' | b'['..=b'`' | b'!'..=b'&' | b'('..=b'+' | b':'..=b'@' | b'/')
}

/// Tercom separates runs of these scripts from their surroundings. The patterns for this in
/// sacreBLEU never match, so only `fixed` tokenizers use it.
fn kana_script(c: u32) -> Option<u8> {
    match c {
        0x3040..=0x309F => Some(0),
        0x30A0..=0x30FF => Some(1),
        0x31F0..=0x31FF => Some(2),
        _ => None,
    }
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
