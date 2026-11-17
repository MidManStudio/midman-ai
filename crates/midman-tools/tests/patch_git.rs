// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/patch_git.rs"
// ============================================================================
//! `apply_patch` against `git apply`, on patches that `git diff` writes for generated files.
//!
//! Each case makes a few files and a changed version of each, takes the patch from `git diff`
//! (with 0 to 5 lines of context), and applies it to the old files, to changed versions of
//! them (so hunks have to be found at another line, or not at all) and to the new files
//! (where it is already applied). Both programs must agree on whether the patch applies, and
//! on every byte of the result when it does. Where `git` is missing the tests say "skipped"
//! and pass, unless `MIDMAN_REQUIRE_GIT` is set. `MIDMAN_GIT_CASES` sets how many cases and `MIDMAN_GIT_SEED` the seed.
#![cfg(target_os = "linux")]

use midman_foundation::Result as ToolsResult;
use midman_foundation::Rng;
use midman_sandbox::EntryKind;
use midman_tools::patch::{apply, parse, Files, Options};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

type Tree = BTreeMap<String, Option<Vec<u8>>>;
/// A file as a target: its path and its bytes, if it is there.
type Target = Vec<(String, Option<Vec<u8>>)>;
/// A generated file: path, lines before and whether they end in a line break, lines after and
/// the same.
type Generated = (String, Vec<String>, bool, Vec<String>, bool);

/// Files in memory.
struct MemFiles {
    files: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl Files for MemFiles {
    fn kind(&self, path: &str) -> ToolsResult<Option<EntryKind>> {
        let files = self.files.borrow();
        if files.contains_key(path) {
            return Ok(Some(EntryKind::File));
        }
        let dir = format!("{path}/");
        Ok(files.keys().any(|k| k.starts_with(&dir)).then_some(EntryKind::Dir))
    }
    fn read(&self, path: &str) -> ToolsResult<Vec<u8>> {
        self.files
            .borrow()
            .get(path)
            .cloned()
            .ok_or_else(|| midman_foundation::Error::Io(format!("no {path}")))
    }
    fn write(&self, path: &str, data: &[u8]) -> ToolsResult<()> {
        self.files.borrow_mut().insert(path.to_string(), data.to_vec());
        Ok(())
    }
    fn remove(&self, path: &str) -> ToolsResult<()> {
        self.files
            .borrow_mut()
            .remove(path)
            .map(|_| ())
            .ok_or_else(|| midman_foundation::Error::Io(format!("no {path}")))
    }
}

fn git_here() -> bool {
    Command::new("git").arg("--version").output().map(|o| o.status.success()).unwrap_or(false)
}

/// Whether to run: false (after saying so) where `git` is missing.
fn have_git() -> bool {
    if git_here() {
        return true;
    }
    assert!(
        std::env::var_os("MIDMAN_REQUIRE_GIT").is_none(),
        "git is required here but is not installed"
    );
    eprintln!("skipped: git is not installed");
    false
}

fn git(dir: &Path) -> Command {
    let mut c = Command::new("git");
    c.current_dir(dir)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_SYSTEM", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("HOME", dir)
        .env("LC_ALL", "C")
        .args(["-c", "core.autocrlf=false", "-c", "core.quotepath=false"]);
    c
}

fn run(mut c: Command) -> std::process::Output {
    c.output().expect("git runs")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("midman-patch-git-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(dir: &Path, path: &str, data: &[u8]) {
    let full = dir.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, data).unwrap();
}

const VOCAB: &[&str] = &[
    "",
    "a",
    "b",
    "c",
    "}",
    "{",
    "fn f() {",
    "    return;",
    "\t",
    "  ",
    "same",
    "x = 1;",
    "cr\r",
    "\r",
    "é ü",
];

struct Gen {
    rng: Rng,
}

impl Gen {
    fn line(&mut self) -> String {
        if self.rng.below(100) < 55 {
            VOCAB[self.rng.below(VOCAB.len())].to_string()
        } else {
            format!("unique {}", self.rng.below(100_000))
        }
    }

    fn file(&mut self) -> Vec<String> {
        let n = self.rng.below(41);
        (0..n).map(|_| self.line()).collect()
    }

    fn edit(&mut self, lines: &mut Vec<String>, ops: usize) {
        for _ in 0..ops {
            match self.rng.below(3) {
                0 if !lines.is_empty() => {
                    let at = self.rng.below(lines.len());
                    lines.remove(at);
                }
                1 => {
                    let at = self.rng.below(lines.len() + 1);
                    let count = 1 + self.rng.below(3);
                    for k in 0..count {
                        let l = self.line();
                        lines.insert(at + k, l);
                    }
                }
                _ if !lines.is_empty() => {
                    let at = self.rng.below(lines.len());
                    lines[at] = self.line();
                }
                _ => {}
            }
        }
    }

    fn flag(&mut self, percent: usize) -> bool {
        self.rng.below(100) < percent
    }
}

fn render(lines: &[String], final_newline: bool) -> Vec<u8> {
    let mut text = lines.join("\n");
    if final_newline && !lines.is_empty() {
        text.push('\n');
    }
    text.into_bytes()
}

enum Outcome {
    Applied(Tree),
    Refused(String),
}

fn show(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Refused(why) => format!("refused: {why}"),
        Outcome::Applied(tree) => {
            let parts: Vec<String> = tree
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{k} = {:?}",
                        v.as_ref().map(|b| String::from_utf8_lossy(b).into_owned())
                    )
                })
                .collect();
            format!("applied: {}", parts.join("; "))
        }
    }
}

/// Where the tool is stricter than `git apply` on purpose, and says so in its refusal: a last
/// line that has no line break matching a line that has one (`git` compares bytes, so the
/// shorter text matches the start of the longer line), hunks out of the order of the file, and
/// a hunk that only adds lines and has no context (`git` puts it at the end of the file
/// whatever its header says).
fn stricter(git: &Outcome, tool: &Outcome) -> bool {
    match (git, tool) {
        (Outcome::Applied(_), Outcome::Refused(why)) => [
            "line break at its end",
            "must come in the order of the file",
            "nothing says where it goes",
        ]
        .iter()
        .any(|phrase| why.contains(phrase)),
        _ => false,
    }
}

fn same(a: &Outcome, b: &Outcome) -> bool {
    match (a, b) {
        (Outcome::Applied(x), Outcome::Applied(y)) => x == y,
        (Outcome::Refused(_), Outcome::Refused(_)) => true,
        _ => false,
    }
}

/// What `git apply` makes of the patch on these files.
fn by_git(
    dir: &Path,
    patch: &[u8],
    files: &[(String, Option<Vec<u8>>)],
    extra: &[&str],
) -> Outcome {
    let work = dir.join("target");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    for (path, data) in files {
        if let Some(data) = data {
            write(&work, path, data);
        }
    }
    let patch_file = dir.join("p.diff");
    std::fs::write(&patch_file, patch).unwrap();
    let mut c = git(&work);
    c.args(["apply", "--whitespace=nowarn"]).args(extra).arg(&patch_file);
    let out = run(c);
    if !out.status.success() {
        return Outcome::Refused(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let tree =
        files.iter().map(|(path, _)| (path.clone(), std::fs::read(work.join(path)).ok())).collect();
    Outcome::Applied(tree)
}

/// What the tool makes of it; with the number of hunks that went in away from their line.
fn by_tool(
    patch: &[u8],
    files: &[(String, Option<Vec<u8>>)],
    zero_context: bool,
) -> (Outcome, usize) {
    let mem = MemFiles { files: RefCell::new(BTreeMap::new()) };
    for (path, data) in files {
        if let Some(data) = data {
            mem.files.borrow_mut().insert(path.clone(), data.clone());
        }
    }
    let text = String::from_utf8(patch.to_vec()).expect("a patch from git diff is text");
    let parsed = match parse(&text) {
        Ok(p) => p,
        Err(e) => return (Outcome::Refused(format!("parse: {e}")), 0),
    };
    match apply(&mem, &parsed, &Options { write: true, zero_context }) {
        Ok(report) => {
            let moved =
                report.files.iter().flat_map(|f| f.hunks.iter()).filter(|h| h.offset != 0).count();
            let tree = files
                .iter()
                .map(|(path, _)| (path.clone(), mem.files.borrow().get(path).cloned()))
                .collect();
            (Outcome::Applied(tree), moved)
        }
        Err(problems) => (Outcome::Refused(format!("{problems:?}")), 0),
    }
}

fn seed() -> u64 {
    std::env::var("MIDMAN_GIT_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x6d69_646d_616e)
}

fn cases() -> usize {
    std::env::var("MIDMAN_GIT_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(150)
}

#[test]
fn the_tool_and_git_apply_agree_on_generated_patches() {
    if !have_git() {
        return;
    }
    let dir = scratch("agree");
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    assert!(run({
        let mut c = git(&repo);
        c.arg("init").arg("-q");
        c
    })
    .status
    .success());
    let mut g = Gen { rng: Rng::seed_from_u64(seed()) };
    let (mut both_applied, mut both_refused, mut moved, mut made, mut stricter_count) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut divergences: Vec<String> = Vec::new();
    for case in 0..cases() {
        // One to three files, some in a directory.
        let count = 1 + g.rng.below(3);
        let mut files: Vec<Generated> = Vec::new();
        for k in 0..count {
            let path = if k == 1 { "dir/f1".to_string() } else { format!("f{k}") };
            let old = g.file();
            let old_nl = g.flag(80);
            let mut new = old.clone();
            let ops = 1 + g.rng.below(4);
            g.edit(&mut new, ops);
            let new_nl = if g.flag(10) { !old_nl } else { old_nl };
            files.push((path, old, old_nl, new, new_nl));
        }
        // Texts, and only the files that differ go in the diff.
        let mut changed = Vec::new();
        for (path, old, old_nl, new, new_nl) in &files {
            let (o, n) = (render(old, *old_nl), render(new, *new_nl));
            if o != n {
                changed.push((path.clone(), o, n, old.clone(), *old_nl));
            }
        }
        if changed.is_empty() {
            continue;
        }
        let context = g.rng.below(6);
        for (path, old, _, _, _) in &changed {
            write(&repo, path, old);
        }
        assert!(run({
            let mut c = git(&repo);
            c.args(["add", "-A"]);
            c
        })
        .status
        .success());
        for (path, _, new, _, _) in &changed {
            write(&repo, path, new);
        }
        let diff = run({
            let mut c = git(&repo);
            c.args(["diff", "--no-color", "--no-ext-diff", &format!("-U{context}")]);
            c
        });
        assert!(diff.status.success());
        let patch = diff.stdout;
        if patch.is_empty() {
            continue;
        }
        let extra: Vec<&str> = if context == 0 { vec!["--unidiff-zero"] } else { vec![] };
        // The target variants.
        let mut variants: Vec<(&str, Target)> = Vec::new();
        variants.push((
            "old",
            changed.iter().map(|(p, o, _, _, _)| (p.clone(), Some(o.clone()))).collect(),
        ));
        for name in ["shifted", "shifted-again"] {
            let mut tree = Vec::new();
            for (path, o, _, old_lines, old_nl) in &changed {
                if g.flag(25) {
                    tree.push((path.clone(), Some(o.clone())));
                    continue;
                }
                let mut lines = old_lines.clone();
                let ops = 1 + g.rng.below(4);
                g.edit(&mut lines, ops);
                let nl = if g.flag(10) { !*old_nl } else { *old_nl };
                tree.push((path.clone(), Some(render(&lines, nl))));
            }
            variants.push((name, tree));
        }
        variants.push((
            "new",
            changed.iter().map(|(p, _, n, _, _)| (p.clone(), Some(n.clone()))).collect(),
        ));
        for (name, tree) in variants {
            let theirs = by_git(&dir, &patch, &tree, &extra);
            let (ours, hunks_moved) = by_tool(&patch, &tree, context == 0);
            if name == "old" {
                // A patch applies to the files it was made from, and gives the new ones.
                let wanted: Tree =
                    changed.iter().map(|(p, _, n, _, _)| (p.clone(), Some(n.clone()))).collect();
                match &ours {
                    Outcome::Applied(t) => assert_eq!(t, &wanted, "case {case}: the round trip"),
                    Outcome::Refused(why) => panic!(
                        "case {case}: the patch git wrote for these files was refused: {why}\n{}",
                        String::from_utf8_lossy(&patch)
                    ),
                }
            }
            match (&theirs, &ours) {
                (Outcome::Applied(_), Outcome::Applied(_)) => {
                    both_applied += 1;
                    moved += hunks_moved;
                }
                (Outcome::Refused(_), Outcome::Refused(_)) => both_refused += 1,
                _ => {}
            }
            if stricter(&theirs, &ours) {
                stricter_count += 1;
            } else if !same(&theirs, &ours) {
                made += 1;
                if divergences.len() < 3 {
                    divergences.push(format!(
                        "case {case}, target `{name}`, context {context}\n--- patch\n{}\n--- git\n{}\n--- tool\n{}\n--- target\n{:?}",
                        String::from_utf8_lossy(&patch),
                        show(&theirs),
                        show(&ours),
                        tree.iter().map(|(p, d)| (p.clone(), d.as_ref().map(|b| String::from_utf8_lossy(b).into_owned()))).collect::<Vec<_>>()
                    ));
                }
            }
        }
    }
    eprintln!("patch_git: both applied {both_applied}, both refused {both_refused}, hunks that went in away from their line {moved}, refused by the tool only (stricter, and it says so) {stricter_count}, disagreements {made}");
    assert!(
        divergences.is_empty(),
        "{made} disagreements with git apply; the first:\n{}",
        divergences.join("\n=========\n")
    );
    if cases() >= 100 {
        assert!(
            both_applied >= 100 && both_refused >= 20 && moved >= 20,
            "the cases do too little: {both_applied} {both_refused} {moved}"
        );
    }
}

#[test]
fn files_that_are_made_and_removed_are_read_and_applied_as_git_does() {
    if !have_git() {
        return;
    }
    let dir = scratch("makegone");
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    run({
        let mut c = git(&repo);
        c.arg("init").arg("-q");
        c
    });
    let mut g = Gen { rng: Rng::seed_from_u64(77) };
    let mut n = 0usize;
    for case in 0..40 {
        let path = if case % 2 == 0 { "made.txt" } else { "d/e/made.txt" };
        let lines = if case % 5 == 0 { Vec::new() } else { g.file() };
        let text = render(&lines, g.flag(80));
        let other = render(&g.file(), true);
        // Made: the file is new and (intent to add) shows as a new file.
        write(&repo, path, &text);
        run({
            let mut c = git(&repo);
            c.args(["add", "-N", path]);
            c
        });
        let made = run({
            let mut c = git(&repo);
            c.args(["diff", "--no-color", "--", path]);
            c
        })
        .stdout;
        assert!(!made.is_empty(), "case {case}: no diff for a new file");
        for (label, tree) in [
            ("absent", vec![(path.to_string(), None)]),
            ("present", vec![(path.to_string(), Some(other.clone()))]),
        ] {
            let (theirs, ours) = (by_git(&dir, &made, &tree, &[]), by_tool(&made, &tree, false).0);
            assert!(
                same(&theirs, &ours),
                "case {case} made, file {label}\n{}\ngit: {}\ntool: {}",
                String::from_utf8_lossy(&made),
                show(&theirs),
                show(&ours)
            );
            if label == "absent" {
                match &ours {
                    Outcome::Applied(t) => {
                        assert_eq!(t[path].as_deref(), Some(text.as_slice()), "case {case}")
                    }
                    Outcome::Refused(why) => panic!("case {case}: a new file was refused: {why}"),
                }
            }
        }
        // Removed: commit it to the index, then take it from the work tree.
        run({
            let mut c = git(&repo);
            c.args(["add", "-A"]);
            c
        });
        std::fs::remove_file(repo.join(path)).unwrap();
        let gone = run({
            let mut c = git(&repo);
            c.args(["diff", "--no-color", "--", path]);
            c
        })
        .stdout;
        assert!(!gone.is_empty(), "case {case}: no diff for a removed file");
        for (label, tree) in [
            ("same", vec![(path.to_string(), Some(text.clone()))]),
            ("different", vec![(path.to_string(), Some(other.clone()))]),
            ("absent", vec![(path.to_string(), None)]),
        ] {
            let (theirs, ours) = (by_git(&dir, &gone, &tree, &[]), by_tool(&gone, &tree, false).0);
            assert!(
                same(&theirs, &ours),
                "case {case} removed, file {label}\n{}\ngit: {}\ntool: {}",
                String::from_utf8_lossy(&gone),
                show(&theirs),
                show(&ours)
            );
            n += 1;
        }
        run({
            let mut c = git(&repo);
            c.args(["rm", "-q", "--cached", "-r", "--ignore-unmatch", path]);
            c
        });
    }
    assert!(n >= 100);
}

#[test]
fn a_patch_without_the_a_and_b_prefixes_is_read_as_git_apply_with_p0_reads_it() {
    if !have_git() {
        return;
    }
    let dir = scratch("noprefix");
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    run({
        let mut c = git(&repo);
        c.arg("init").arg("-q");
        c
    });
    write(&repo, "src/lib.txt", b"one\ntwo\nthree\nfour\n");
    run({
        let mut c = git(&repo);
        c.args(["add", "-A"]);
        c
    });
    write(&repo, "src/lib.txt", b"one\n2\nthree\nfour\nfive\n");
    let patch = run({
        let mut c = git(&repo);
        c.args(["diff", "--no-color", "--no-prefix"]);
        c
    })
    .stdout;
    let tree = vec![("src/lib.txt".to_string(), Some(b"one\ntwo\nthree\nfour\n".to_vec()))];
    let (theirs, ours) = (by_git(&dir, &patch, &tree, &["-p0"]), by_tool(&patch, &tree, false).0);
    assert!(
        same(&theirs, &ours),
        "{}\ngit: {}\ntool: {}",
        String::from_utf8_lossy(&patch),
        show(&theirs),
        show(&ours)
    );
    match ours {
        Outcome::Applied(t) => {
            assert_eq!(t["src/lib.txt"].as_deref(), Some(&b"one\n2\nthree\nfour\nfive\n"[..]))
        }
        Outcome::Refused(why) => panic!("{why}"),
    }
}
