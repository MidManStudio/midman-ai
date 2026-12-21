// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "synth.rs"
// ============================================================================
//! The in-house corpus: short, correct Rust made by a program.
//!
//! Each function comes from a family (`families.rs`): a template that picks names, types and
//! constants at random, writes the function in one of several styles, and works out by itself
//! what the function must return for a few inputs. A document is a handful of such functions
//! in one file, written the way the compile-rate prompts are (a comment line, a signature, a
//! body), so that what the model reads in training is what it is asked to continue.
//!
//! Nothing here is written by another model: the text is made by this program from
//! templates, and `verify.rs` compiles and runs it to show that it is correct.

use crate::families::{Family, FAMILIES, GROUP_WEIGHTS};
use crate::requests::guarded;
use midman_foundation::Rng;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// One function: the pieces of its text and the checks that show it is right.
#[derive(Debug, Clone)]
pub struct Func {
    /// The family that made it.
    pub family: &'static str,
    /// The comment line, without the leading slashes.
    pub comment: String,
    /// The function's name.
    pub name: String,
    /// The parameters as written between the parentheses.
    pub params: String,
    /// The return type, or empty for none.
    pub ret: String,
    /// The body without its braces and without indentation (lines may be indented relative to
    /// each other).
    pub body: String,
    /// Statements for a test: each is an `assert_eq!` or `assert!` on this function (or on a
    /// function written before it in the same document).
    pub tests: Vec<String>,
}

impl Func {
    /// The function as source: the comment (`//` or `///`), the signature, the body indented by
    /// four spaces, and the closing brace, each line ending in a line break.
    pub fn render(&self, public: bool, slashes: &str) -> String {
        let mut out = format!("{slashes} {}\n", self.comment);
        out.push_str(if public { "pub fn " } else { "fn " });
        out.push_str(&self.name);
        out.push('(');
        out.push_str(&self.params);
        out.push(')');
        if !self.ret.is_empty() {
            out.push_str(" -> ");
            out.push_str(&self.ret);
        }
        out.push_str(" {\n");
        for line in self.body.lines() {
            if !line.is_empty() {
                out.push_str("    ");
                out.push_str(line);
            }
            out.push('\n');
        }
        out.push_str("}\n");
        out
    }

    /// A hash of the parts that make the function what it is (not whether it is `pub`, and not
    /// the slashes), used to avoid writing the same function twice.
    fn fingerprint(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for part in [&self.comment, &self.name, &self.params, &self.ret, &self.body] {
            for byte in part.bytes().chain(std::iter::once(0)) {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }
}

/// A file of the corpus: functions one after another, and the checks that go with them.
#[derive(Debug, Clone)]
pub struct Doc {
    /// The source text.
    pub text: String,
    /// The statements of the test of the whole file, one per line.
    pub checks: Vec<String>,
    /// How many functions the file holds.
    pub functions: usize,
    /// The family of each function, in order.
    pub families: Vec<&'static str>,
}

/// The seeded choices every family makes. One generator makes one document at a time:
/// [`Gen::begin`] clears the function names already taken in the file.
pub struct Gen {
    rng: Rng,
    used: Vec<String>,
}

/// Names of numbers.
pub(crate) const NUM: [&str; 14] =
    ["a", "b", "c", "x", "y", "n", "m", "p", "q", "left", "right", "first", "second", "value"];
/// Names of slices of numbers.
pub(crate) const SLICES: [&str; 10] =
    ["values", "nums", "numbers", "items", "data", "xs", "list", "samples", "scores", "readings"];
/// Names of text.
pub(crate) const TEXTS: [&str; 10] =
    ["text", "s", "word", "line", "input", "sentence", "name", "phrase", "title", "message"];
const WORDS: [&str; 12] = [
    "apple", "banana", "cherry", "hello", "world", "rust", "ocean", "sunny", "plank", "green",
    "Hello", "Rust",
];
const PHRASES: [&str; 10] = [
    "hello world",
    "the quick brown fox",
    "Rust is fun",
    "one two three",
    "a b c",
    "  padded  text ",
    "Sky is blue",
    " leading space",
    "trailing space ",
    "x",
];
const INTS: [&str; 6] = ["i32", "i32", "i64", "u32", "u64", "usize"];

/// Whether an integer type name is signed.
pub(crate) fn is_signed(t: &str) -> bool {
    t.starts_with('i')
}

impl Gen {
    /// A generator with this seed.
    pub fn new(seed: u64) -> Gen {
        Gen { rng: Rng::seed_from_u64(seed), used: Vec::new() }
    }

    /// Starts a document: no function name is taken yet.
    pub fn begin(&mut self) {
        self.used.clear();
    }

    /// A number from 0 to `n - 1` (`n` at least 1).
    pub fn below(&mut self, n: usize) -> usize {
        self.rng.below(n)
    }

    /// True in `percent` of the calls out of a hundred.
    pub fn chance(&mut self, percent: usize) -> bool {
        self.rng.below(100) < percent
    }

    /// A whole number from `lo` to `hi`, both included.
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.rng.below(usize::try_from(hi - lo + 1).unwrap_or(1)) as i64
    }

    /// One of the items.
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.rng.below(items.len())]
    }

    /// One of the strings (a comment, a name): the string itself, not a reference to it, so it
    /// can be handed on where a string is expected.
    pub fn say(&mut self, items: &[&'static str]) -> &'static str {
        items[self.rng.below(items.len())]
    }

    /// `n` different items of the pool, in random order.
    pub fn distinct(&mut self, pool: &[&'static str], n: usize) -> Vec<&'static str> {
        let mut rest: Vec<&'static str> = pool.to_vec();
        self.rng.shuffle(&mut rest);
        rest.truncate(n);
        rest
    }

    /// An integer type name (`i32` twice as likely as the others).
    pub fn int(&mut self) -> &'static str {
        INTS[self.rng.below(INTS.len())]
    }

    /// An unsigned integer type name.
    pub fn unsigned(&mut self) -> &'static str {
        self.say(&["u32", "u64", "usize"])
    }

    /// A signed integer type name.
    pub fn signed(&mut self) -> &'static str {
        self.say(&["i32", "i32", "i64"])
    }

    /// The name of a number.
    pub fn num_name(&mut self) -> &'static str {
        self.say(&NUM)
    }

    /// The name of a slice.
    pub fn slice_name(&mut self) -> &'static str {
        self.say(&SLICES)
    }

    /// The name of a piece of text.
    pub fn text_name(&mut self) -> &'static str {
        self.say(&TEXTS)
    }

    /// A word.
    pub fn word(&mut self) -> &'static str {
        self.say(&WORDS)
    }

    /// A few words, sometimes with odd spacing.
    pub fn phrase(&mut self) -> &'static str {
        self.say(&PHRASES)
    }

    /// `n` numbers from `lo` to `hi`.
    pub fn values(&mut self, n: usize, lo: i64, hi: i64) -> Vec<i64> {
        (0..n).map(|_| self.range(lo, hi)).collect()
    }

    /// A list of between `len_lo` and `len_hi` numbers that fit the type: from -9 to 30 for a
    /// signed type, from 0 to 30 for an unsigned one.
    pub fn nums(&mut self, t: &str, len_lo: usize, len_hi: usize) -> Vec<i64> {
        let len = len_lo + self.rng.below(len_hi - len_lo + 1);
        let lo = if is_signed(t) { -9 } else { 0 };
        self.values(len, lo, 30)
    }

    /// A function name from the stems that is not taken in this document. If every stem is
    /// taken, the first gets a number.
    pub fn fname(&mut self, stems: &[&str]) -> String {
        let start = self.rng.below(stems.len());
        for step in 0..stems.len() {
            let candidate = stems[(start + step) % stems.len()];
            if !self.used.iter().any(|u| u == candidate) {
                self.used.push(candidate.to_string());
                return candidate.to_string();
            }
        }
        let mut n = 2;
        loop {
            let candidate = format!("{}_{n}", stems[start]);
            if !self.used.contains(&candidate) {
                self.used.push(candidate.clone());
                return candidate;
            }
            n += 1;
        }
    }

    fn mark(&self) -> usize {
        self.used.len()
    }

    fn rewind(&mut self, mark: usize) {
        self.used.truncate(mark);
    }
}

/// The normal form of a body: whitespace gone, each parameter named `p0`, `p1`, ...; two
/// functions with the same normal form are the same function written with other names.
fn normal_form(body: &str, params: &[String]) -> String {
    let mut out: Vec<String> = Vec::new();
    let chars: Vec<char> = body.chars().collect();
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        if c.is_whitespace() {
            at += 1;
        } else if c.is_alphanumeric() || c == '_' {
            let start = at;
            while at < chars.len() && (chars[at].is_alphanumeric() || chars[at] == '_') {
                at += 1;
            }
            let word: String = chars[start..at].iter().collect();
            match params.iter().position(|p| *p == word) {
                Some(i) => out.push(format!("p{i}")),
                None => out.push(word),
            }
        } else {
            out.push(c.to_string());
            at += 1;
        }
    }
    out.join(" ")
}

/// The names of the parameters in a parameter list like `a: i32, mut b: i32`.
fn param_names(params: &str) -> Vec<String> {
    params
        .split(',')
        .filter_map(|p| p.split(':').next())
        .map(|p| p.trim().trim_start_matches("mut ").trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

/// The normal forms of the reference bodies of the compile-rate tasks.
fn reference_forms() -> &'static Vec<String> {
    static FORMS: OnceLock<Vec<String>> = OnceLock::new();
    FORMS.get_or_init(|| {
        guarded()
            .map(|task| {
                let open = task.prompt.find('(').unwrap_or(0);
                let close = task.prompt.find(')').unwrap_or(open);
                let params = param_names(&task.prompt[open + 1..close]);
                let mut form = normal_form(task.reference, &params);
                // The reference ends with the function's closing brace; a body here does not.
                if form.ends_with(" }") {
                    form.truncate(form.len() - 2);
                } else if form == "}" {
                    form.clear();
                }
                form
            })
            .collect()
    })
}

/// Whether a function's body is a body of a compile-rate task, written with other names.
/// Those functions are the test, so the corpus leaves them out.
pub fn is_task_copy(f: &Func) -> bool {
    let form = normal_form(&f.body, &param_names(&f.params));
    reference_forms().contains(&form)
}

/// What to make.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The seed: the same seed and sizes give the same corpus.
    pub seed: u64,
    /// About how many bytes of training text.
    pub train_bytes: usize,
    /// About how many bytes of held-out text from the same families as the training text.
    pub held_in_bytes: usize,
    /// About how many bytes of held-out text from families the training text never has.
    pub held_out_bytes: usize,
}

/// The corpus and how it came out.
#[derive(Debug, Clone)]
pub struct Corpus {
    /// Training files.
    pub train: Vec<Doc>,
    /// Held-out files from the training families (different functions).
    pub held_in: Vec<Doc>,
    /// Held-out files from families that are not in the training files.
    pub held_out: Vec<Doc>,
    /// Functions written.
    pub functions: usize,
    /// How many times a family's result was accepted although it had already been written as
    /// often as it may be (after the retries ran out).
    pub repeated: usize,
    /// Functions left out because they were a compile-rate task with other names.
    pub task_copies: usize,
    /// How many functions each family made, in the order of `FAMILIES`.
    pub per_family: Vec<usize>,
}

/// How many times the same function (or the same helper and caller) may appear in the
/// training files.
pub const MAX_COPIES: u8 = 6;

/// Times a family is asked again, after a task copy or a result that has been written too
/// often, before the result is taken anyway.
const ATTEMPTS: usize = 24;

/// One number for the whole result of a family: the helper and the function that calls it
/// count as one thing, so a helper that many functions share is not a repeat.
fn result_fingerprint(funcs: &[Func]) -> u64 {
    funcs.iter().fold(0x9e37_79b9_7f4a_7c15, |acc, f| {
        (acc.rotate_left(23) ^ f.fingerprint()).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

struct Maker<'a> {
    gen: Gen,
    seen: HashMap<u64, u8>,
    functions: usize,
    repeated: usize,
    task_copies: usize,
    per_family: Vec<usize>,
    families: &'a [Family],
}

impl Maker<'_> {
    /// A family of the pool: a kind first, by the weights of the kinds the pool has, then one
    /// of that kind's families.
    fn pick_family(&mut self, pool: &[usize]) -> usize {
        let present: Vec<(&str, usize)> = GROUP_WEIGHTS
            .iter()
            .copied()
            .filter(|(group, _)| pool.iter().any(|&i| self.families[i].group == *group))
            .collect();
        let total: usize = present.iter().map(|(_, w)| w).sum();
        let mut roll = self.gen.below(total.max(1));
        let mut chosen = present.first().map_or("", |(group, _)| *group);
        for (group, weight) in &present {
            if roll < *weight {
                chosen = group;
                break;
            }
            roll -= weight;
        }
        let of_kind: Vec<usize> =
            pool.iter().copied().filter(|&i| self.families[i].group == chosen).collect();
        if of_kind.is_empty() {
            pool[self.gen.below(pool.len())]
        } else {
            of_kind[self.gen.below(of_kind.len())]
        }
    }

    /// One family's functions, tried again (a different family each time) if one of them is a
    /// task copy or the result has already been written `max_copies` times.
    fn family_funcs(&mut self, pool: &[usize], max_copies: u8) -> (usize, Vec<Func>) {
        let mut last = None;
        for attempt in 0..ATTEMPTS {
            let which = self.pick_family(pool);
            let mark = self.gen.mark();
            let funcs = (self.families[which].make)(&mut self.gen);
            if funcs.iter().any(is_task_copy) {
                self.task_copies += 1;
                self.gen.rewind(mark);
                continue;
            }
            let key = result_fingerprint(&funcs);
            let written = self.seen.get(&key).copied().unwrap_or(0);
            if written < max_copies || attempt == ATTEMPTS - 1 {
                if written >= max_copies {
                    self.repeated += 1;
                }
                self.seen.insert(key, written.saturating_add(1));
                return (which, funcs);
            }
            self.gen.rewind(mark);
            last = Some(which);
        }
        // Every attempt was a task copy: take what the last family gives (the families are
        // written so that this does not happen, and the tests look for it).
        let which = last.unwrap_or_else(|| pool[0]);
        (which, (self.families[which].make)(&mut self.gen))
    }

    fn doc(&mut self, pool: &[usize], max_copies: u8) -> Doc {
        self.gen.begin();
        let count = 4 + self.gen.below(7);
        let public = self.gen.chance(85);
        let slashes = if self.gen.chance(30) { "///" } else { "//" };
        let mut text = String::new();
        let mut checks = Vec::new();
        let mut made = Vec::new();
        let mut functions = 0;
        while functions < count {
            let (which, funcs) = self.family_funcs(pool, max_copies);
            for f in funcs {
                if functions > 0 {
                    text.push('\n');
                }
                text.push_str(&f.render(public, slashes));
                checks.extend(f.tests.iter().cloned());
                made.push(f.family);
                functions += 1;
                self.per_family[which] += 1;
                self.functions += 1;
            }
        }
        Doc { text, checks, functions, families: made }
    }

    fn docs(&mut self, pool: &[usize], bytes: usize, max_copies: u8) -> Vec<Doc> {
        let mut out = Vec::new();
        let mut size = 0;
        while size < bytes {
            let doc = self.doc(pool, max_copies);
            size += doc.text.len();
            out.push(doc);
        }
        out
    }
}

/// Makes the corpus.
pub fn generate(config: &Config) -> Corpus {
    let families: &[Family] = &FAMILIES;
    let train_pool: Vec<usize> = (0..families.len()).filter(|&i| !families[i].held_out).collect();
    let held_pool: Vec<usize> = (0..families.len()).filter(|&i| families[i].held_out).collect();
    let mut maker = Maker {
        gen: Gen::new(config.seed),
        seen: HashMap::new(),
        functions: 0,
        repeated: 0,
        task_copies: 0,
        per_family: vec![0; families.len()],
        families,
    };
    let train = maker.docs(&train_pool, config.train_bytes, MAX_COPIES);
    // The held-out files from the training families come after the training files and may
    // not repeat anything written before them: a held-out function that is a training function
    // would measure memory, not what was learned.
    let held_in = maker.docs(&train_pool, config.held_in_bytes, 1);
    let held_out = maker.docs(&held_pool, config.held_out_bytes, 1);
    Corpus {
        train,
        held_in,
        held_out,
        functions: maker.functions,
        repeated: maker.repeated,
        task_copies: maker.task_copies,
        per_family: maker.per_family,
    }
}

/// Writes the files of `docs` into `dir` (`000000.rs`, `000001.rs`, ...) and the list of their
/// paths, one a line, into `list`. Returns the bytes written.
///
/// # Errors
///
/// The error of the file system, with the path.
pub fn write_docs(dir: &Path, docs: &[Doc], list: &Path) -> Result<usize, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let mut paths = String::new();
    let mut bytes = 0;
    for (i, doc) in docs.iter().enumerate() {
        let path = dir.join(format!("{i:06}.rs"));
        std::fs::write(&path, &doc.text)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        paths.push_str(&path.display().to_string());
        paths.push('\n');
        bytes += doc.text.len();
    }
    std::fs::write(list, paths).map_err(|e| format!("cannot write {}: {e}", list.display()))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::{FAMILIES, GROUP_WEIGHTS};

    fn func(params: &str, body: &str) -> Func {
        Func {
            family: "t",
            comment: "c".to_string(),
            name: "f".to_string(),
            params: params.to_string(),
            ret: "i32".to_string(),
            body: body.to_string(),
            tests: Vec::new(),
        }
    }

    /// The function a rendered chunk of a file holds, as far as the guard needs it.
    fn parse(chunk: &str) -> Func {
        let lines: Vec<&str> = chunk.lines().collect();
        let sig = lines[1];
        let open = sig.find('(').unwrap();
        let close = sig.find(')').unwrap();
        let body: Vec<&str> =
            lines[2..lines.len() - 1].iter().map(|l| l.strip_prefix("    ").unwrap_or(l)).collect();
        Func { params: sig[open + 1..close].to_string(), body: body.join("\n"), ..func("", "") }
    }

    /// The text of a function without `pub` and with `//` for the comment, so that two
    /// functions written with other visibility or comment style compare equal.
    fn plain(chunk: &str) -> String {
        chunk.replacen("///", "//", 1).replacen("pub fn", "fn", 1)
    }

    fn small(seed: u64) -> Corpus {
        generate(&Config {
            seed,
            train_bytes: 120_000,
            held_in_bytes: 20_000,
            held_out_bytes: 20_000,
        })
    }

    #[test]
    fn render_writes_the_comment_the_signature_the_indented_body_and_the_brace() {
        let f = Func {
            comment: "Adds.".to_string(),
            name: "add".to_string(),
            params: "a: i32, b: i32".to_string(),
            body: "if a > b {\n    a\n} else {\n    b\n}".to_string(),
            ..func("", "")
        };
        assert_eq!(
            f.render(true, "//"),
            "// Adds.\npub fn add(a: i32, b: i32) -> i32 {\n    if a > b {\n        a\n    } else {\n        b\n    }\n}\n"
        );
        assert!(f.render(false, "///").starts_with("/// Adds.\nfn add(a: i32, b: i32) -> i32 {\n"));
        let unit = Func { ret: String::new(), ..f };
        assert!(unit.render(true, "//").contains("pub fn add(a: i32, b: i32) {\n"));
    }

    #[test]
    fn parameter_names_are_read_from_a_parameter_list() {
        assert_eq!(param_names("mut a: i32, b: &[i32], c: &str"), ["a", "b", "c"]);
        assert_eq!(param_names(""), Vec::<String>::new());
    }

    #[test]
    fn a_task_body_with_other_names_is_a_task_copy_and_nothing_else_is() {
        // `add` in the task list is `a + b`.
        assert!(is_task_copy(&func("x: u64, y: u64", "x + y")));
        assert!(is_task_copy(&func("left: i64, right: i64", "left + right")));
        assert!(!is_task_copy(&func("x: u64, y: u64", "x + y + 1")));
        assert!(!is_task_copy(&func("x: u64, y: u64", "x * y")));
        // The same names in the other order is another function.
        assert!(!is_task_copy(&func("x: u64, y: u64", "y + x")));
        assert!(!is_task_copy(&func("x: u64", "x + x")));
    }

    #[test]
    fn the_bodies_of_the_request_suite_are_task_copies_too() {
        // `triple` is `x * 3`, `is_positive` is `n > 0`, `repeat_text` is `text.repeat(times)`.
        assert!(is_task_copy(&func("value: i32", "value * 3")));
        assert!(is_task_copy(&func("m: i32", "m > 0")));
        assert!(is_task_copy(&func("s: &str, k: usize", "s.repeat(k)")));
        assert!(!is_task_copy(&func("value: i32", "value * 4")));
        assert!(!is_task_copy(&func("s: &str, k: usize", "s.repeat(k + 1)")));
    }

    #[test]
    fn the_same_seed_gives_the_same_corpus_and_another_seed_another() {
        let (a, b, c) = (small(5), small(5), small(6));
        let texts = |c: &Corpus| c.train.iter().map(|d| d.text.clone()).collect::<Vec<_>>();
        assert_eq!(texts(&a), texts(&b));
        assert_ne!(texts(&a), texts(&c));
        assert_eq!(a.functions, b.functions);
    }

    #[test]
    fn the_sets_have_the_sizes_asked_for_and_the_right_families() {
        let corpus = small(2);
        let bytes = |docs: &[Doc]| docs.iter().map(|d| d.text.len()).sum::<usize>();
        assert!((120_000..130_000).contains(&bytes(&corpus.train)));
        assert!((20_000..30_000).contains(&bytes(&corpus.held_in)));
        assert!((20_000..30_000).contains(&bytes(&corpus.held_out)));
        let held: Vec<&str> = FAMILIES.iter().filter(|f| f.held_out).map(|f| f.name).collect();
        assert!(!held.is_empty());
        for doc in corpus.train.iter().chain(&corpus.held_in) {
            assert!(doc.families.iter().all(|f| !held.contains(f)), "{:?}", doc.families);
        }
        for doc in &corpus.held_out {
            assert!(doc.families.iter().all(|f| held.contains(f)), "{:?}", doc.families);
        }
        assert_eq!(corpus.per_family.iter().sum::<usize>(), corpus.functions);
    }

    #[test]
    fn every_file_reads_like_a_compile_rate_prompt_with_unique_names() {
        for doc in &small(3).train {
            assert!(doc.text.starts_with("// ") || doc.text.starts_with("/// "));
            let chunks: Vec<&str> = doc.text.split("\n\n").collect();
            assert_eq!(chunks.len(), doc.functions);
            assert_eq!(doc.families.len(), doc.functions);
            let mut names = Vec::new();
            for chunk in &chunks {
                let sig = chunk.lines().nth(1).unwrap();
                assert!(sig.starts_with("pub fn ") || sig.starts_with("fn "), "{sig}");
                assert!(sig.ends_with(" {"), "{sig}");
                let at = sig.find("fn ").unwrap() + 3;
                names.push(sig[at..sig.find('(').unwrap()].to_string());
                assert!(chunk.ends_with("}\n") || chunk.ends_with('}'));
            }
            let mut sorted = names.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), names.len(), "{names:?}");
            assert!(doc.text.ends_with("}\n"));
        }
    }

    #[test]
    fn no_function_of_the_corpus_is_a_compile_rate_task_with_other_names() {
        for seed in 1..=3 {
            let corpus = small(seed);
            for doc in corpus.train.iter().chain(&corpus.held_in).chain(&corpus.held_out) {
                for chunk in doc.text.split("\n\n") {
                    assert!(!is_task_copy(&parse(chunk)), "{chunk}");
                }
            }
        }
    }

    #[test]
    fn held_in_files_repeat_no_function_of_the_training_files() {
        // Large enough that the small families are partly used up by the training files, so a
        // held-out function could be one of them if the rule were not kept.
        let corpus = generate(&Config {
            seed: 4,
            train_bytes: 3_000_000,
            held_in_bytes: 300_000,
            held_out_bytes: 20_000,
        });
        let key = |doc: &Doc| -> Vec<String> {
            doc.text
                .split("\n\n")
                .zip(&doc.families)
                .filter(|(_, family)| !family.starts_with("with_helper"))
                .map(|(chunk, _)| plain(chunk))
                .collect()
        };
        let train: std::collections::HashSet<String> = corpus.train.iter().flat_map(key).collect();
        assert!(train.len() > 100);
        let held: Vec<String> = corpus.held_in.iter().flat_map(key).collect();
        assert!(held.len() > 20);
        for function in held {
            assert!(!train.contains(&function), "{function}");
        }
    }

    #[test]
    fn no_function_is_written_more_often_than_the_cap() {
        let corpus = small(7);
        assert_eq!(corpus.repeated, 0);
        let mut counts = std::collections::HashMap::new();
        for doc in &corpus.train {
            for (chunk, family) in doc.text.split("\n\n").zip(&doc.families) {
                if !family.starts_with("with_helper") {
                    *counts.entry(plain(chunk)).or_insert(0usize) += 1;
                }
            }
        }
        let most = counts.values().copied().max().unwrap();
        assert!(most <= usize::from(MAX_COPIES), "{most}");
        // The cap is reached by some function, so the test would notice a cap that stopped
        // counting.
        assert!(most >= 2);
    }

    #[test]
    fn every_family_makes_checked_functions_with_nothing_left_unfilled() {
        for family in &FAMILIES {
            for seed in 0..60 {
                let mut gen = Gen::new(seed);
                gen.begin();
                let funcs = (family.make)(&mut gen);
                assert!(!funcs.is_empty() && funcs.len() <= 2, "{}", family.name);
                for f in &funcs {
                    assert_eq!(f.family, family.name);
                    assert!(!f.body.is_empty() && !f.name.is_empty() && !f.comment.is_empty());
                    assert!(!f.body.contains('$') && !f.comment.contains('$'), "{}", family.name);
                    // A comment that ended up in a signature would show here.
                    let word = |c: char| c.is_alphanumeric() || c == '_';
                    assert!(f.name.chars().all(word), "{}: {}", family.name, f.name);
                    assert!(
                        f.params.chars().all(|c| word(c) || " :,&[]'".contains(c)),
                        "{}: {}",
                        family.name,
                        f.params
                    );
                    assert!(
                        f.ret.chars().all(|c| word(c) || " <>,()&'[]".contains(c)),
                        "{}: {}",
                        family.name,
                        f.ret
                    );
                    assert!(f.comment.ends_with('.'), "{}: {}", family.name, f.comment);
                    assert!(!f.tests.is_empty(), "{}", family.name);
                    assert!(f.tests.iter().all(|t| t.contains(&f.name)), "{}", family.name);
                }
            }
        }
    }

    #[test]
    fn every_kind_has_a_weight_and_a_training_family() {
        for family in &FAMILIES {
            assert!(GROUP_WEIGHTS.iter().any(|(g, _)| *g == family.group), "{}", family.name);
        }
        for (group, weight) in GROUP_WEIGHTS {
            assert!(weight > 0);
            assert!(FAMILIES.iter().any(|f| f.group == group && !f.held_out), "{group}");
        }
        assert_eq!(GROUP_WEIGHTS.iter().map(|(_, w)| w).sum::<usize>(), 100);
    }

    fn new_maker(families: &[Family]) -> Maker<'_> {
        Maker {
            gen: Gen::new(3),
            seen: HashMap::new(),
            functions: 0,
            repeated: 0,
            task_copies: 0,
            per_family: vec![0; families.len()],
            families,
        }
    }

    #[test]
    fn a_family_is_asked_for_by_the_weight_of_its_kind() {
        let families: &[Family] = &FAMILIES;
        let index = |name: &str| families.iter().position(|f| f.name == name).unwrap();
        let pool = [index("sum_slice"), index("result_parse")];
        let mut maker = new_maker(families);
        let slices = (0..2000)
            .filter(|_| families[maker.family_funcs(&pool, u8::MAX).0].name == "sum_slice")
            .count();
        // A slice family against an option family: 31 to 8, so 79 of every 100 draws, less the
        // quarter of its results that are a task copy and are asked for again (about 1500 of
        // 2000), and not half.
        assert!((1350..1650).contains(&slices), "{slices}");
    }

    #[test]
    fn kinds_are_drawn_by_their_weights_among_the_kinds_the_pool_has() {
        let families: &[Family] = &FAMILIES;
        let mut maker = new_maker(families);
        let share = |maker: &mut Maker, pool: &[usize], group: &str| -> f64 {
            let hits = (0..20_000).filter(|_| families[maker.pick_family(pool)].group == group);
            hits.count() as f64 / 20_000.0
        };
        let train: Vec<usize> = (0..families.len()).filter(|&i| !families[i].held_out).collect();
        for (group, weight) in GROUP_WEIGHTS {
            let got = share(&mut maker, &train, group);
            assert!((got - weight as f64 / 100.0).abs() < 0.02, "{group}: {got}");
        }
        // The held-out families have no helper pair: the other weights count out of what is left.
        let held: Vec<usize> = (0..families.len()).filter(|&i| families[i].held_out).collect();
        assert_eq!(share(&mut maker, &held, "helper"), 0.0);
        for (group, weight) in GROUP_WEIGHTS.iter().filter(|(g, _)| *g != "helper") {
            let got = share(&mut maker, &held, group);
            assert!((got - *weight as f64 / 92.0).abs() < 0.02, "{group}: {got}");
        }
    }

    #[test]
    fn function_names_are_not_taken_twice_in_a_document() {
        let mut gen = Gen::new(1);
        gen.begin();
        let names: Vec<String> = (0..3).map(|_| gen.fname(&["total"])).collect();
        assert_eq!(names, ["total", "total_2", "total_3"]);
        gen.begin();
        assert_eq!(gen.fname(&["total"]), "total");
        // Two stems: both are used before a number is added.
        let (a, b) = (gen.fname(&["x", "y"]), gen.fname(&["x", "y"]));
        assert_ne!(a, b);
        assert!(a.len() == 1 && b.len() == 1 || a == "total" || b == "total");
    }

    #[test]
    fn ranges_include_both_ends_and_lists_fit_their_type() {
        let mut gen = Gen::new(9);
        let seen: std::collections::BTreeSet<i64> = (0..300).map(|_| gen.range(2, 4)).collect();
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [2, 3, 4]);
        assert!((0..20).all(|_| gen.range(5, 5) == 5));
        assert!((0..20).all(|_| gen.range(-3, -3) == -3));
        let signed: Vec<i64> = (0..100).flat_map(|_| gen.nums("i32", 3, 6)).collect();
        assert!(signed.iter().any(|&v| v < 0) && signed.iter().all(|v| (-9..=30).contains(v)));
        assert!(signed.contains(&-9) && signed.contains(&30));
        let unsigned: Vec<i64> = (0..100).flat_map(|_| gen.nums("u64", 3, 6)).collect();
        assert!(unsigned.iter().all(|v| (0..=30).contains(v)));
        let lengths: std::collections::BTreeSet<usize> =
            (0..200).map(|_| gen.nums("i32", 2, 4).len()).collect();
        assert_eq!(lengths.into_iter().collect::<Vec<_>>(), [2, 3, 4]);
        assert!(is_signed("i64") && !is_signed("usize") && !is_signed("u32"));
    }

    #[test]
    fn files_hold_four_to_eleven_functions_and_every_kind_is_drawn() {
        let corpus = small(10);
        let sizes: std::collections::BTreeSet<usize> =
            corpus.train.iter().map(|d| d.functions).collect();
        assert!(sizes.iter().all(|n| (4..=11).contains(n)), "{sizes:?}");
        assert!(sizes.len() >= 6, "{sizes:?}");
        let total = corpus.functions as f64;
        for (group, least) in
            [("number", 0.15), ("slice", 0.15), ("text", 0.08), ("option", 0.04), ("helper", 0.08)]
        {
            let made: usize = FAMILIES
                .iter()
                .zip(&corpus.per_family)
                .filter(|(f, _)| f.group == group)
                .map(|(_, n)| n)
                .sum();
            assert!(made as f64 / total >= least, "{group}: {made} of {total}");
        }
    }

    #[test]
    fn write_docs_writes_every_file_and_the_list_of_their_paths() {
        let dir = std::env::temp_dir().join(format!("midman-synth-write-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let docs = small(8).held_in;
        let list = dir.join("held.txt");
        let bytes = write_docs(&dir.join("files"), &docs, &list).unwrap();
        assert_eq!(bytes, docs.iter().map(|d| d.text.len()).sum::<usize>());
        let paths = std::fs::read_to_string(&list).unwrap();
        let paths: Vec<&str> = paths.lines().collect();
        assert_eq!(paths.len(), docs.len());
        assert!(paths[0].ends_with("files/000000.rs"));
        for (path, doc) in paths.iter().zip(&docs) {
            assert_eq!(std::fs::read_to_string(path).unwrap(), doc.text);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
