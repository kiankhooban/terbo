mod chrf;
mod ter;
mod tokens;

use pyo3::exceptions::{PyUnicodeEncodeError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBytes, PyList, PyString};
use pyo3::{IntoPyObjectExt, intern};
use std::ops::Deref;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use ter::Workspace;
use tokens::{Scratch, Tokenizer, Tokens, can_lowercase};

/// Segments handed to a thread at a time.
const CHUNK: usize = 16;
/// Time between checks for Python signals.
const SIGNAL_INTERVAL: Duration = Duration::from_millis(50);
/// Input size that justifies one more thread.
const BYTES_PER_THREAD: usize = 16 * 1024;

/// String contents that can be read without holding the GIL.
enum Text {
    Shared(PyBackedStr),
    Copied(Vec<u8>),
}

impl Deref for Text {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Text::Shared(s) => s.as_bytes(),
            Text::Copied(b) => b,
        }
    }
}

impl Text {
    /// With `lower`, text the tokenizer cannot lowercase itself is lowercased by Python.
    fn new(s: &Bound<'_, PyAny>, lower: bool) -> PyResult<Self> {
        let py = s.py();
        let mut s = s.cast::<PyString>()?.clone();
        match s.to_str() {
            Ok(text) if !lower || can_lowercase(text) => return Ok(Self::Shared(s.try_into()?)),
            Err(e) if !e.is_instance_of::<PyUnicodeEncodeError>(py) => return Err(e),
            _ => {}
        }
        if lower {
            // Not `s.lower()`: sacreBLEU drops the type of `str` subclasses before lowercasing.
            s = py
                .get_type::<PyString>()
                .call_method1(intern!(py, "lower"), (&s,))?
                .cast_into()?;
        }
        if s.to_str().is_ok() {
            return Ok(Self::Shared(s.try_into()?));
        }
        // Lone surrogates have no UTF-8 form.
        let encoded = s.call_method1(
            intern!(py, "encode"),
            (intern!(py, "utf-8"), intern!(py, "surrogatepass")),
        )?;
        Ok(Self::Copied(encoded.cast::<PyBytes>()?.as_bytes().to_vec()))
    }
}

/// Runs `job` on every index below `n` and returns the results in order. Stops early if a Python
/// signal handler raises, as for Ctrl-C.
///
/// Threads end with the call: sacreBLEU forks worker processes, and a thread pool does not
/// survive a fork. If the system refuses to start a thread, the others do its share.
fn parallel<T: Send, S>(
    n: usize,
    threads: usize,
    state: impl Fn() -> S + Sync,
    job: impl Fn(&mut S, usize) -> T + Sync,
) -> PyResult<Vec<T>> {
    let next = AtomicUsize::new(0);
    let work = |poll: &mut dyn FnMut() -> bool| {
        let mut state = state();
        let mut done = Vec::new();
        while poll() {
            let start = next.fetch_add(CHUNK, Ordering::Relaxed);
            if start >= n {
                break;
            }
            let end = n.min(start + CHUNK);
            let results: Vec<T> = (start..end).map(|i| job(&mut state, i)).collect();
            done.push((start, results));
        }
        done
    };
    let mut signals = Ok(());
    let mut last_check = Instant::now();
    let mut check_signals = || {
        if last_check.elapsed() >= SIGNAL_INTERVAL {
            last_check = Instant::now();
            signals = Python::attach(|py| py.check_signals());
            if signals.is_err() {
                next.store(n, Ordering::Relaxed);
            }
        }
        signals.is_ok()
    };
    let mut chunks = thread::scope(|scope| {
        let helpers: Vec<_> = (1..threads.min(n.div_ceil(CHUNK)))
            .map_while(|_| {
                thread::Builder::new()
                    .spawn_scoped(scope, || work(&mut || true))
                    .ok()
            })
            .collect();
        let mut chunks = work(&mut check_signals);
        for helper in helpers {
            chunks.extend(
                helper
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
            );
        }
        chunks
    });
    signals?;
    chunks.sort_unstable_by_key(|c| c.0);
    Ok(chunks.into_iter().flat_map(|c| c.1).collect())
}

fn thread_count(requested: Option<usize>, bytes: usize) -> usize {
    // Finding out the CPU count reads files, which takes longer than scoring a few segments.
    static CPUS: OnceLock<usize> = OnceLock::new();
    requested.unwrap_or_else(|| {
        let useful = bytes / BYTES_PER_THREAD + 1;
        if useful == 1 {
            1
        } else {
            useful.min(*CPUS.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get())))
        }
    })
}

/// Reference strings of each segment, lowercased if asked for.
#[pyclass(frozen, module = "terbo._core")]
struct ChrfReferences {
    segments: Vec<Vec<Text>>,
    lowercase: bool,
}

#[pymethods]
impl ChrfReferences {
    #[new]
    fn new(segments: Vec<Vec<Bound<'_, PyAny>>>, lowercase: bool) -> PyResult<Self> {
        let prepare = |text: &Bound<'_, PyAny>| {
            let text = Text::new(text, lowercase)?;
            if !lowercase {
                return Ok(text);
            }
            let mut lowered = Vec::new();
            tokens::lowercase(&text, &mut lowered);
            Ok(Text::Copied(lowered))
        };
        let segments = segments
            .iter()
            .map(|refs| refs.iter().map(prepare).collect())
            .collect::<PyResult<_>>()?;
        Ok(Self {
            segments,
            lowercase,
        })
    }

    fn __len__(&self) -> usize {
        self.segments.len()
    }

    /// [hypothesis count, reference count, matches] of each n-gram order, for each hypothesis.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (hypotheses, char_order, word_order, whitespace, factor, eps_smoothing, threads=None))]
    fn score(
        &self,
        py: Python<'_>,
        hypotheses: Vec<Bound<'_, PyAny>>,
        char_order: usize,
        word_order: usize,
        whitespace: bool,
        factor: f64,
        eps_smoothing: bool,
        threads: Option<usize>,
    ) -> PyResult<Vec<Vec<u64>>> {
        let options = chrf::Options {
            char_order,
            word_order,
            whitespace,
            factor,
            eps_smoothing,
        };
        let texts = hypotheses
            .iter()
            .take(self.segments.len())
            .map(|h| Text::new(h, self.lowercase))
            .collect::<PyResult<Vec<Text>>>()?;
        let bytes = self
            .segments
            .iter()
            .flatten()
            .map(|r| r.len())
            .sum::<usize>()
            + texts.iter().map(|t| t.len()).sum::<usize>();
        py.detach(|| {
            parallel(
                texts.len(),
                thread_count(threads, bytes),
                || (chrf::Workspace::default(), Vec::new()),
                |(workspace, lowered), i| {
                    let mut hyp: &[u8] = &texts[i];
                    if self.lowercase {
                        tokens::lowercase(hyp, lowered);
                        hyp = lowered;
                    }
                    let refs = self.segments[i].iter().map(|r| &**r);
                    workspace.statistics(hyp, refs, &options)
                },
            )
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (py, this) = (slf.py(), slf.get());
        let segments: Vec<Vec<Bound<'py, PyBytes>>> = this
            .segments
            .iter()
            .map(|refs| refs.iter().map(|r| PyBytes::new(py, r)).collect())
            .collect();
        let args = (segments, this.lowercase).into_bound_py_any(py)?;
        Ok((slf.get_type().getattr(intern!(py, "_restore"))?, args))
    }

    #[staticmethod]
    fn _restore(segments: Vec<Vec<Bound<'_, PyBytes>>>, lowercase: bool) -> Self {
        let segments = segments
            .iter()
            .map(|refs| {
                refs.iter()
                    .map(|r| Text::Copied(r.as_bytes().to_vec()))
                    .collect()
            })
            .collect();
        Self {
            segments,
            lowercase,
        }
    }
}

/// Tokenized references, one list per segment.
#[pyclass(frozen, module = "terbo._core")]
struct References {
    segments: Vec<Vec<Tokens>>,
    tokenizer: Tokenizer,
    bytes: usize,
}

#[pymethods]
impl References {
    /// `segments` holds the reference strings of each segment.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (segments, normalized, no_punct, asian_support, case_sensitive, fixed=false, threads=None))]
    fn new(
        py: Python<'_>,
        segments: Vec<Vec<Bound<'_, PyAny>>>,
        normalized: bool,
        no_punct: bool,
        asian_support: bool,
        case_sensitive: bool,
        fixed: bool,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let tokenizer = Tokenizer {
            normalized,
            no_punct,
            asian_support,
            case_sensitive,
            fixed,
        };
        let texts = segments
            .iter()
            .map(|refs| refs.iter().map(|r| Text::new(r, !case_sensitive)).collect())
            .collect::<PyResult<Vec<Vec<Text>>>>()?;
        let bytes = texts.iter().flatten().map(|t| t.len()).sum();
        let segments = py.detach(|| {
            parallel(
                texts.len(),
                thread_count(threads, bytes),
                Scratch::default,
                |scratch, i| {
                    texts[i]
                        .iter()
                        .map(|text| {
                            let mut tokens = Tokens::default();
                            tokenizer.tokenize_reference(text, scratch, &mut tokens);
                            tokens
                        })
                        .collect()
                },
            )
        })?;
        Ok(Self {
            segments,
            tokenizer,
            bytes,
        })
    }

    fn __len__(&self) -> usize {
        self.segments.len()
    }

    /// Edit count and average reference length of each hypothesis.
    #[pyo3(signature = (hypotheses, threads=None))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        hypotheses: Vec<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyList>>> {
        let n = hypotheses.len().min(self.segments.len());
        if self.segments[..n].iter().any(Vec::is_empty) {
            return Err(PyZeroDivisionError::new_err("segment without references"));
        }
        let texts = hypotheses[..n]
            .iter()
            .map(|h| Text::new(h, !self.tokenizer.case_sensitive))
            .collect::<PyResult<Vec<Text>>>()?;
        let bytes = self.bytes + texts.iter().map(|t| t.len()).sum::<usize>();
        let stats = py.detach(|| {
            parallel(
                n,
                thread_count(threads, bytes),
                || (Workspace::default(), Scratch::default(), Tokens::default()),
                |(workspace, scratch, hyp), i| {
                    self.tokenizer.tokenize(&texts[i], scratch, hyp);
                    let refs = &self.segments[i];
                    let (mut edits, mut ref_len) = (usize::MAX, 0);
                    for reference in refs {
                        let (e, len) = workspace.translation_edit_rate(hyp, reference);
                        edits = edits.min(e);
                        ref_len += len;
                    }
                    (edits, ref_len as f64 / refs.len() as f64)
                },
            )
        })?;
        stats
            .into_iter()
            .map(|(edits, ref_len)| {
                PyList::new(
                    py,
                    [edits.into_bound_py_any(py)?, ref_len.into_bound_py_any(py)?],
                )
            })
            .collect()
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (py, this) = (slf.py(), slf.get());
        let t = this.tokenizer;
        let segments: Vec<Vec<Vec<Bound<'py, PyBytes>>>> = this
            .segments
            .iter()
            .map(|refs| {
                refs.iter()
                    .map(|r| r.iter().map(|(w, _)| PyBytes::new(py, w)).collect())
                    .collect()
            })
            .collect();
        let options = (
            t.normalized,
            t.no_punct,
            t.asian_support,
            t.case_sensitive,
            t.fixed,
        );
        let args = (segments, options, this.bytes).into_bound_py_any(py)?;
        Ok((slf.get_type().getattr(intern!(py, "_restore"))?, args))
    }

    #[staticmethod]
    fn _restore(
        segments: Vec<Vec<Vec<Bound<'_, PyBytes>>>>,
        options: (bool, bool, bool, bool, bool),
        bytes: usize,
    ) -> Self {
        let (normalized, no_punct, asian_support, case_sensitive, fixed) = options;
        let segments = segments
            .iter()
            .map(|refs| {
                refs.iter()
                    .map(|words| collect_tokens(words.iter().map(|w| w.as_bytes())))
                    .collect()
            })
            .collect();
        let tokenizer = Tokenizer {
            normalized,
            no_punct,
            asian_support,
            case_sensitive,
            fixed,
        };
        Self {
            segments,
            tokenizer,
            bytes,
        }
    }
}

fn collect_tokens<'a>(words: impl Iterator<Item = &'a [u8]>) -> Tokens {
    let mut tokens = Tokens::default();
    words.for_each(|w| tokens.push(w));
    tokens
}

/// Number of edits and reference length for two lists of words, which must be strings.
#[pyfunction]
fn translation_edit_rate(
    words_hyp: Vec<Bound<'_, PyAny>>,
    words_ref: Vec<Bound<'_, PyAny>>,
) -> PyResult<(usize, usize)> {
    let load = |words: &[Bound<'_, PyAny>]| -> PyResult<Tokens> {
        let words = words
            .iter()
            .map(|w| Text::new(w, false))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(collect_tokens(words.iter().map(|w| &**w)))
    };
    Ok(Workspace::default().translation_edit_rate(&load(&words_hyp)?, &load(&words_ref)?))
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{ChrfReferences, References, translation_edit_rate};
}
