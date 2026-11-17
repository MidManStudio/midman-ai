// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "patch.rs"
// ============================================================================
//! Applying a patch in unified diff format to the files of a workspace.
//!
//! [`parse`] reads the text of a patch into a [`Patch`] and [`apply`] puts it on files behind
//! the [`Files`] trait, all or nothing. [`ApplyPatch`] is the tool a model calls. Where a
//! patch is read and placed, this follows what `git apply` does (the tests compare the two on
//! generated diffs), and where it is stricter, the message says what to change.

use crate::builtin::{need, MAX_FILE_BYTES};
use crate::json::Value;
use crate::schema::{Args, Kind, Param, Schema};
use crate::tool::{Env, Tool, ToolResult, ToolSpec};
use midman_foundation::Result;
use midman_sandbox::{EntryKind, Workspace};
use std::fmt::Write as _;

/// The longest patch `apply_patch` takes.
pub const MAX_PATCH_BYTES: usize = 256 * 1024;

/// How many problems a reply lists before it says that there are more.
const MAX_PROBLEMS_SHOWN: usize = 10;

/// What a patch looks like, for a reply to a model that did not write one.
const FORMAT_HELP: &str = "A patch looks like this (the lines of a hunk start with a space, `-` or `+`):\n\
--- a/src/main.rs\n\
+++ b/src/main.rs\n\
@@ -1,3 +1,3 @@\n \
fn main() {\n\
-    println!(\"old\");\n\
+    println!(\"new\");\n \
}\n\
The hunk header `@@ -OLDSTART,OLDCOUNT +NEWSTART,NEWCOUNT @@` counts the lines of the hunk: OLDCOUNT is the context and `-` lines, NEWCOUNT the context and `+` lines.";

// ---------------------------------------------------------------------------------------
// The patch
// ---------------------------------------------------------------------------------------

/// One line of text and whether a line break ends it. Only the last line of a file can be
/// without one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    /// The text of the line, without its line break (a carriage return stays in it).
    pub text: String,
    /// Whether a line feed ends the line.
    pub nl: bool,
}

/// A line of a hunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HunkLine {
    /// A line that is in the file before and after (a space in the patch).
    Context(Line),
    /// A line that goes (`-`).
    Remove(Line),
    /// A line that comes (`+`).
    Add(Line),
}

/// A hunk: a place in a file and the lines that change there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hunk {
    /// The first line of the hunk in the old file, counting from 1 (the line after which the
    /// hunk inserts when `old_count` is 0).
    pub old_start: usize,
    /// How many lines of the old file the hunk covers (context and removed lines).
    pub old_count: usize,
    /// The first line of the hunk in the new file.
    pub new_start: usize,
    /// How many lines of the new file the hunk covers (context and added lines).
    pub new_count: usize,
    /// The line of the patch text that has the header, counting from 1.
    pub line: usize,
    /// The lines.
    pub lines: Vec<HunkLine>,
}

/// What a patch does to one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Changes a file that is there.
    Modify,
    /// Makes a file that is not there (`--- /dev/null`).
    Create,
    /// Removes a file (`+++ /dev/null`).
    Delete,
}

/// The changes to one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilePatch {
    /// The path, relative to the workspace, with a leading `a/` or `b/` removed.
    pub path: String,
    /// What is done to it.
    pub change: Change,
    /// The hunks, in the order of the patch.
    pub hunks: Vec<Hunk>,
    /// The line of the patch text where the entry starts, counting from 1.
    pub line: usize,
}

/// A patch: changes to one or more files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Patch {
    /// The files, in the order of the patch.
    pub files: Vec<FilePatch>,
}

/// Why a text is not a patch this tool can read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// The line of the patch text, counting from 1.
    pub line: usize,
    /// What is wrong and what to write instead.
    pub message: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

fn error(line: usize, message: impl Into<String>) -> ParseError {
    ParseError { line, message: message.into() }
}

/// A piece of text for a message: quoted, cut at 100 characters, with carriage returns and
/// tabs made visible.
fn show(text: &str) -> String {
    let mut out = String::new();
    for (n, c) in text.chars().enumerate() {
        if n >= 100 {
            out.push_str("...");
            break;
        }
        match c {
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push('?'),
            c => out.push(c),
        }
    }
    format!("`{out}`")
}

fn is_blank(line: &str) -> bool {
    line.trim().is_empty()
}

/// A header line that ends with a carriage return comes from a patch written with Windows
/// line endings, which this does not read.
fn header_ok(line: &str, number: usize) -> std::result::Result<(), ParseError> {
    if line.ends_with('\r') {
        return Err(error(
            number,
            "this line ends with a carriage return: the patch has Windows line endings. Write it with plain line feeds.",
        ));
    }
    Ok(())
}

/// `a/x` and `b/x` are `x`, as `git apply` reads them.
fn strip_ab(name: &str) -> &str {
    name.strip_prefix("a/").or_else(|| name.strip_prefix("b/")).unwrap_or(name)
}

/// The file name on a `---` or `+++` line: up to a tab (where `diff -u` puts a time), without
/// trailing spaces.
fn parse_name(rest: &str, number: usize) -> std::result::Result<String, ParseError> {
    let name = rest.split('\t').next().unwrap_or("").trim();
    if name.is_empty() {
        return Err(error(number, "there is no file name on this line"));
    }
    if name.starts_with('"') {
        return Err(error(
            number,
            "file names in quotes (names with special characters) are not supported; use `shell` for such a file",
        ));
    }
    Ok(name.to_string())
}

/// The path of a `diff --git a/P b/P` line, when both names are the same (the only case
/// without a rename); the names may have spaces.
fn git_header_path(rest: &str) -> Option<String> {
    let rest = rest.trim_end();
    let total = rest.len();
    if total < 6 || total & 1 == 0 {
        return None;
    }
    let n = (total - 5) / 2;
    let first = rest.get(..2 + n)?;
    let middle = rest.get(2 + n..3 + n)?;
    let second = rest.get(3 + n..)?;
    let prefixed = |s: &str| s.starts_with("a/") || s.starts_with("b/");
    if middle != " " || !prefixed(first) || !prefixed(second) || first[2..] != second[2..] {
        return None;
    }
    Some(first[2..].to_string())
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `12,3` or `12` (which is `12,1`).
fn parse_range(s: &str) -> Option<(usize, usize)> {
    let (start, count) = s.split_once(',').unwrap_or((s, "1"));
    if !all_digits(start) || !all_digits(count) {
        return None;
    }
    Some((start.parse().ok()?, count.parse().ok()?))
}

/// `@@ -a,b +c,d @@` and anything after it.
fn parse_hunk_header(line: &str) -> Option<(usize, usize, usize, usize)> {
    let rest = line.strip_prefix("@@ -")?;
    let (ranges, _section) = rest.split_once(" @@")?;
    let (old, new) = ranges.split_once(" +")?;
    let (old_start, old_count) = parse_range(old)?;
    let (new_start, new_count) = parse_range(new)?;
    Some((old_start, old_count, new_start, new_count))
}

fn line_of(text: &str) -> Line {
    Line { text: text.to_string(), nl: true }
}

/// Reads the hunk whose header is `lines[at]`. The header's counts decide where the hunk ends.
fn parse_hunk(lines: &[&str], at: usize) -> std::result::Result<(Hunk, usize), ParseError> {
    let number = at + 1;
    header_ok(lines[at], number)?;
    let Some((old_start, old_count, new_start, new_count)) = parse_hunk_header(lines[at]) else {
        return Err(error(
            number,
            format!(
                "{} is not a hunk header. It must look like `@@ -12,7 +12,8 @@` (the line and the count of lines in the old file, then in the new file).",
                show(lines[at])
            ),
        ));
    };
    if old_count == 0 && new_count == 0 {
        return Err(error(number, "this hunk has no lines: both counts are 0"));
    }
    if (old_count > 0 && old_start == 0) || (new_count > 0 && new_start == 0) {
        return Err(error(
            number,
            "line numbers count from 1; only a hunk with 0 lines on a side may start at 0",
        ));
    }
    let counts = format!("`-{old_start},{old_count} +{new_start},{new_count}`");
    let (mut old_seen, mut new_seen) = (0usize, 0usize);
    let mut body: Vec<HunkLine> = Vec::new();
    let mut marked_last = false;
    let mut i = at + 1;
    loop {
        // `\ No newline at end of file` belongs to the line before it, and is no line itself.
        if i < lines.len() && lines[i].starts_with('\\') {
            match body.last_mut() {
                None => {
                    return Err(error(
                        i + 1,
                        "a `\\ No newline at end of file` line must follow a line of the hunk",
                    ))
                }
                Some(_) if marked_last => {
                    return Err(error(i + 1, "two `\\ No newline at end of file` lines in a row"))
                }
                Some(HunkLine::Context(l) | HunkLine::Remove(l) | HunkLine::Add(l)) => l.nl = false,
            }
            marked_last = true;
            i += 1;
            continue;
        }
        if old_seen == old_count && new_seen == new_count {
            break;
        }
        if i >= lines.len() {
            return Err(error(
                number,
                format!(
                    "the patch ends inside this hunk: the header {counts} says {old_count} old and {new_count} new lines, and only {old_seen} and {new_seen} follow. Fix the counts or add the missing lines."
                ),
            ));
        }
        let l = lines[i];
        let too_many = |what: &str| {
            error(
                i + 1,
                format!(
                    "{} is one {what} line more than the header {counts} of the hunk at line {number} allows. Fix the counts of the header or remove the line.",
                    show(l)
                ),
            )
        };
        match l.as_bytes().first() {
            // A line that is empty altogether is an empty context line whose space was lost.
            Some(b' ') | None => {
                if old_seen >= old_count || new_seen >= new_count {
                    return Err(too_many("context"));
                }
                body.push(HunkLine::Context(line_of(l.get(1..).unwrap_or(""))));
                old_seen += 1;
                new_seen += 1;
            }
            Some(b'-') => {
                if old_seen >= old_count {
                    return Err(too_many("removed"));
                }
                body.push(HunkLine::Remove(line_of(&l[1..])));
                old_seen += 1;
            }
            Some(b'+') => {
                if new_seen >= new_count {
                    return Err(too_many("added"));
                }
                body.push(HunkLine::Add(line_of(&l[1..])));
                new_seen += 1;
            }
            Some(_) => {
                return Err(error(
                    i + 1,
                    format!(
                        "{} is inside the hunk at line {number} but does not start with a space, `-` or `+`. A line of the file that does not change starts with a space.",
                        show(l)
                    ),
                ))
            }
        }
        marked_last = false;
        i += 1;
    }
    // A line without its line break has to be the last of its side.
    let old_side: Vec<&Line> = body
        .iter()
        .filter_map(|l| match l {
            HunkLine::Context(x) | HunkLine::Remove(x) => Some(x),
            HunkLine::Add(_) => None,
        })
        .collect();
    let new_side: Vec<&Line> = body
        .iter()
        .filter_map(|l| match l {
            HunkLine::Context(x) | HunkLine::Add(x) => Some(x),
            HunkLine::Remove(_) => None,
        })
        .collect();
    for on_side in [old_side, new_side] {
        let last = on_side.len().saturating_sub(1);
        if on_side.iter().enumerate().any(|(k, l)| !l.nl && k != last) {
            return Err(error(
                number,
                "a line marked `\\ No newline at end of file` has more lines after it on its side of the hunk",
            ));
        }
    }
    Ok((Hunk { old_start, old_count, new_start, new_count, line: number, lines: body }, i))
}

/// What the lines under a `diff --git` line say about the file.
struct Extended {
    new_file: bool,
    deleted_file: bool,
}

/// The extended header lines of a `diff --git` entry, from `lines[i]` on. Returns where they
/// end.
fn parse_extended(
    lines: &[&str],
    mut i: usize,
) -> std::result::Result<(Extended, usize), ParseError> {
    let mut ext = Extended { new_file: false, deleted_file: false };
    while i < lines.len() {
        let l = lines[i];
        let number = i + 1;
        if l.starts_with("--- ")
            || l.starts_with("diff --git ")
            || l.starts_with("@@")
            || is_blank(l)
        {
            break;
        }
        header_ok(l, number)?;
        if l.starts_with("index ")
            || l.starts_with("similarity index ")
            || l.starts_with("dissimilarity index ")
        {
            // Nothing to do: the object names say nothing about the text.
        } else if let Some(mode) = l.strip_prefix("new file mode ") {
            if mode.trim() != "100644" {
                return Err(error(
                    number,
                    format!(
                        "a new file with the mode {} cannot be made: this tool cannot set a mode. Make it with mode 100644 and use `shell` to run `chmod`.",
                        show(mode.trim())
                    ),
                ));
            }
            ext.new_file = true;
        } else if l.starts_with("deleted file mode ") {
            ext.deleted_file = true;
        } else if l.starts_with("old mode ") || l.starts_with("new mode ") {
            return Err(error(
                number,
                "mode changes are not supported; use `shell` to run `chmod`",
            ));
        } else if l.starts_with("rename ") || l.starts_with("copy ") {
            return Err(error(number, "renames and copies are not supported; use `shell` (`mv`, `cp`) for the file and a patch for its text"));
        } else if l.starts_with("Binary files ") || l.starts_with("GIT binary patch") {
            return Err(error(number, "binary patches are not supported"));
        } else {
            return Err(error(
                number,
                format!("{} is not a line that belongs under `diff --git`", show(l)),
            ));
        }
        i += 1;
    }
    Ok((ext, i))
}

/// Reads the entry of one file that starts at `lines[start]`.
fn parse_file(lines: &[&str], start: usize) -> std::result::Result<(FilePatch, usize), ParseError> {
    let first = start + 1;
    let mut i = start;
    let mut git_path = None;
    let mut ext = Extended { new_file: false, deleted_file: false };
    let git = lines[start].starts_with("diff --git ");
    if git {
        header_ok(lines[start], first)?;
        git_path = git_header_path(&lines[start]["diff --git ".len()..]);
        i += 1;
        let (found, next) = parse_extended(lines, i)?;
        ext = found;
        i = next;
    }
    if !(i < lines.len() && lines[i].starts_with("--- ")) {
        // An entry with no `---` and `+++` lines: a new or deleted file with no lines.
        if !git {
            return Err(error(
                first,
                format!(
                    "{} does not start a file's changes: expected `diff --git ` or `--- `",
                    show(lines[start])
                ),
            ));
        }
        let Some(path) = git_path else {
            return Err(error(first, "the file name cannot be read from this `diff --git` line"));
        };
        let change = if ext.new_file {
            Change::Create
        } else if ext.deleted_file {
            Change::Delete
        } else {
            return Err(error(first, "this `diff --git` entry has no `---` and `+++` lines and is not a new or a deleted file, so it changes nothing"));
        };
        return Ok((FilePatch { path, change, hunks: Vec::new(), line: first }, i));
    }
    let names_at = i;
    header_ok(lines[i], i + 1)?;
    let old_raw = parse_name(&lines[i][4..], i + 1)?;
    if !(i + 1 < lines.len() && lines[i + 1].starts_with("+++ ")) {
        return Err(error(i + 1, "a `--- ` line must be followed by a `+++ ` line"));
    }
    header_ok(lines[i + 1], i + 2)?;
    let new_raw = parse_name(&lines[i + 1][4..], i + 2)?;
    i += 2;
    let (change, path) = match (old_raw == "/dev/null", new_raw == "/dev/null") {
        (true, true) => return Err(error(names_at + 1, "both file names are /dev/null")),
        (true, false) => (Change::Create, strip_ab(&new_raw)),
        (false, true) => (Change::Delete, strip_ab(&old_raw)),
        (false, false) => {
            let (old, new) = (strip_ab(&old_raw), strip_ab(&new_raw));
            if old != new {
                return Err(error(
                    names_at + 1,
                    format!("the patch changes the name of a file, {} to {}: renames are not supported; use `shell` (`mv`)", show(old), show(new)),
                ));
            }
            (Change::Modify, old)
        }
    };
    if (ext.new_file && change != Change::Create) || (ext.deleted_file && change != Change::Delete)
    {
        return Err(error(names_at + 1, "the `new file mode` or `deleted file mode` line does not agree with the `---` and `+++` lines"));
    }
    if path.is_empty() {
        return Err(error(names_at + 1, "there is no file name"));
    }
    let path = path.to_string();
    let mut hunks = Vec::new();
    loop {
        let mut j = i;
        while j < lines.len() && is_blank(lines[j]) {
            j += 1;
        }
        if j < lines.len() && lines[j].starts_with("@@") {
            let (hunk, next) = parse_hunk(lines, j)?;
            hunks.push(hunk);
            i = next;
        } else {
            break;
        }
    }
    if hunks.is_empty() && change == Change::Modify {
        return Err(error(
            names_at + 1,
            format!("the patch for {} has no hunks, so it changes nothing", show(&path)),
        ));
    }
    while i < lines.len() && is_blank(lines[i]) {
        i += 1;
    }
    if i < lines.len() && !(lines[i].starts_with("diff --git ") || lines[i].starts_with("--- ")) {
        let after = match hunks.last() {
            Some(h) => format!(
                " The hunk at line {} ends after {} old and {} new lines, as its header says; if it has more lines, its counts are wrong.",
                h.line, h.old_count, h.new_count
            ),
            None => String::new(),
        };
        return Err(error(
            i + 1,
            format!("{} is not part of any hunk or file header.{after}", show(lines[i])),
        ));
    }
    Ok((FilePatch { path, change, hunks, line: first }, i))
}

/// Reads a patch: one or more files, each with `---` and `+++` lines (or `/dev/null` for a
/// file that is made or removed) and hunks, optionally under the `diff --git` lines that
/// `git diff` writes. Leading `a/` and `b/` are removed from names, as `git apply` does.
///
/// A hunk is as long as its header says. A hunk header whose counts do not fit its lines is
/// an error, and so is any line that is not part of the patch: a miscounted hunk is never
/// applied in part.
///
/// # Errors
///
/// Returns where the text is not a patch, or a patch of a kind that is not supported
/// (renames, mode changes, binary patches).
pub fn parse(text: &str) -> std::result::Result<Patch, ParseError> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }
    let mut files = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if is_blank(lines[i]) {
            i += 1;
            continue;
        }
        let (file, next) = parse_file(&lines, i)?;
        files.push(file);
        i = next;
    }
    if files.is_empty() {
        return Err(error(
            1,
            "the patch is empty: it has no file with `---` and `+++` lines and hunks",
        ));
    }
    Ok(Patch { files })
}

// ---------------------------------------------------------------------------------------
// The files a patch is put on
// ---------------------------------------------------------------------------------------

/// What [`apply`] needs of a set of files: look at a path, read it, write it, remove it.
/// A path is relative and the implementation decides what it refuses.
pub trait Files {
    /// What the path is, or `None` if nothing is there.
    ///
    /// # Errors
    ///
    /// Returns an error for a path that is not allowed.
    fn kind(&self, path: &str) -> Result<Option<EntryKind>>;
    /// The bytes of a regular file.
    ///
    /// # Errors
    ///
    /// Returns an error if it cannot be read.
    fn read(&self, path: &str) -> Result<Vec<u8>>;
    /// Writes a file, making its directories.
    ///
    /// # Errors
    ///
    /// Returns an error if it cannot be written.
    fn write(&self, path: &str, data: &[u8]) -> Result<()>;
    /// Removes a regular file.
    ///
    /// # Errors
    ///
    /// Returns an error if it cannot be removed.
    fn remove(&self, path: &str) -> Result<()>;
}

/// The files of a [`Workspace`], which refuses every path through a link.
#[derive(Debug, Clone, Copy)]
pub struct WorkspaceFiles<'a> {
    workspace: &'a Workspace,
}

impl<'a> WorkspaceFiles<'a> {
    /// The files of `workspace`.
    pub fn new(workspace: &'a Workspace) -> WorkspaceFiles<'a> {
        WorkspaceFiles { workspace }
    }
}

impl Files for WorkspaceFiles<'_> {
    fn kind(&self, path: &str) -> Result<Option<EntryKind>> {
        self.workspace.kind(path)
    }
    fn read(&self, path: &str) -> Result<Vec<u8>> {
        self.workspace.read_file(path, MAX_FILE_BYTES)
    }
    fn write(&self, path: &str, data: &[u8]) -> Result<()> {
        self.workspace.write_file(path, data)
    }
    fn remove(&self, path: &str) -> Result<()> {
        self.workspace.remove_file(path)
    }
}

// ---------------------------------------------------------------------------------------
// Placing hunks
// ---------------------------------------------------------------------------------------

fn split_lines(text: &str) -> Vec<Line> {
    text.split_inclusive('\n')
        .map(|piece| match piece.strip_suffix('\n') {
            Some(text) => Line { text: text.to_string(), nl: true },
            None => Line { text: piece.to_string(), nl: false },
        })
        .collect()
}

fn join_lines(lines: &[Line]) -> Vec<u8> {
    let mut out = Vec::new();
    for line in lines {
        out.extend_from_slice(line.text.as_bytes());
        if line.nl {
            out.push(b'\n');
        }
    }
    out
}

fn matches_at(image: &[Line], pre: &[&Line], at: usize) -> bool {
    at + pre.len() <= image.len() && pre.iter().enumerate().all(|(k, l)| image[at + k] == **l)
}

/// Whether `git apply` takes the lines `pre` to be at `at`. It compares bytes, so a last line
/// without a line break matches the start of any line of the file, which is longer or has a
/// line break; with `end_only` the bytes must end where the file does, and then it is exact.
fn matches_git(image: &[Line], pre: &[&Line], at: usize, end_only: bool) -> bool {
    let Some((last, before)) = pre.split_last() else {
        return at <= image.len();
    };
    if at + pre.len() > image.len() || !before.iter().enumerate().all(|(k, l)| image[at + k] == **l)
    {
        return false;
    }
    let line = &image[at + before.len()];
    if last.nl {
        line == *last
    } else if end_only {
        line.text == last.text && !line.nl
    } else {
        line.text.starts_with(&last.text)
    }
}

/// Where the lines `pre` are in `image`: at `expected` if they are, else as near to it as
/// possible, looking one line after, one before, two after, two before and so on, as `git
/// apply` does. `begin_only` and `end_only` allow the very start or the very end of the file
/// and nothing else. With `strict` a line is only where it is whole, not where it is the
/// start of a longer line, as `git apply` has it.
fn find(
    image: &[Line],
    pre: &[&Line],
    expected: usize,
    begin_only: bool,
    end_only: bool,
    strict: bool,
) -> Option<usize> {
    if pre.len() > image.len() {
        return None;
    }
    let last = image.len() - pre.len();
    let fits = |at: usize| {
        at <= last
            && (!begin_only || at == 0)
            && (!end_only || at == last)
            && if strict {
                matches_at(image, pre, at)
            } else {
                matches_git(image, pre, at, end_only)
            }
    };
    if begin_only || end_only {
        let at = if begin_only { 0 } else { last };
        return fits(at).then_some(at);
    }
    let start = expected.min(image.len());
    if fits(start) {
        return Some(start);
    }
    for d in 1.. {
        let after = start + d;
        let before = start.checked_sub(d);
        if after > last && before.is_none() {
            break;
        }
        if after <= last && fits(after) {
            return Some(after);
        }
        if let Some(b) = before {
            if b <= last && fits(b) {
                return Some(b);
            }
        }
    }
    None
}

/// The same text apart from spaces, tabs and carriage returns.
fn same_but_space(a: &str, b: &str) -> bool {
    let strip = |s: &str| s.chars().filter(|c| !matches!(c, ' ' | '\t' | '\r')).collect::<String>();
    a != b && strip(a) == strip(b)
}

/// Why a hunk did not fit: where it may go and its lines are not, or where its lines are and
/// it may not go, or else the nearest place and where it stops agreeing.
fn explain(
    image: &[Line],
    pre: &[&Line],
    hunk: &Hunk,
    expected: usize,
    begin_only: bool,
    end_only: bool,
) -> String {
    if begin_only || end_only {
        if let Some(free) = find(image, pre, expected, false, false, true) {
            let mut parts: Vec<String> = Vec::new();
            if begin_only {
                parts.push(format!(
                    "the header starts it at line {}, and a hunk that starts at line 0 or 1 only goes at the very start of the file (correct the line number in the header)",
                    hunk.old_start
                ));
            }
            if end_only {
                parts.push("it has no line of context after its last change, and such a hunk only goes at the very end of the file, as `git apply` places it (add the lines that follow the change as context; a patch made with no context at all, `git diff -U0`, needs `zero_context` set to true)".to_string());
            }
            let why = format!(
                "its lines are in the file, at line {}, but the hunk may not go there: {}.",
                free + 1,
                parts.join("; and ")
            );
            return why;
        }
    }
    let mut best: Option<(usize, usize)> = None;
    for at in 0..=image.len() {
        let mut k = 0;
        while k < pre.len() && at + k < image.len() && image[at + k] == *pre[k] {
            k += 1;
        }
        let better = match best {
            None => true,
            Some((best_k, best_at)) => {
                k > best_k || (k == best_k && at.abs_diff(expected) < best_at.abs_diff(expected))
            }
        };
        if better {
            best = Some((k, at));
        }
    }
    let Some((k, at)) = best else {
        return "the file has no place for this hunk".to_string();
    };
    if k >= pre.len() {
        return "the file has no place for this hunk".to_string();
    }
    let want = pre[k];
    if k == 0 {
        let mut text = format!(
            "its lines are not in the file: nothing is equal to the first line it expects, {}.",
            show(&want.text)
        );
        if let Some(n) = (0..image.len()).find(|&n| image[n].text == want.text) {
            let _ = write!(
                text,
                " Line {} has the same text, but {}.",
                n + 1,
                if image[n].nl {
                    "it has a line break at its end and the hunk's line is the last of the file, without one"
                } else {
                    "it is the last line of the file, without a line break at its end"
                }
            );
        } else if let Some(n) =
            (0..image.len()).find(|&n| same_but_space(&image[n].text, &want.text))
        {
            let _ = write!(
                text,
                " Line {} has the same text apart from spaces, tabs or a carriage return.",
                n + 1
            );
        }
        return text;
    }
    let found = match image.get(at + k) {
        Some(line) => {
            let mut text = show(&line.text);
            if line.text == want.text {
                text.push_str(if line.nl {
                    " (the file's line has a line break at its end; the hunk's line is the last of the file, without one)"
                } else {
                    " (the file's line is the last of the file, without a line break at its end)"
                });
            } else if same_but_space(&line.text, &want.text) {
                text.push_str(" (the same apart from spaces, tabs or a carriage return)");
            }
            text
        }
        None => "the end of the file".to_string(),
    };
    format!(
        "its lines are not in the file. The nearest place is line {}: its first {k} of {} lines agree, then line {} of the hunk expects {} where the file has {found}.",
        at + 1,
        pre.len(),
        k + 1,
        show(&want.text)
    )
}

/// What one hunk did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunkReport {
    /// The hunk's number in its file, counting from 1.
    pub index: usize,
    /// The line of the file, as it was before the patch, where the hunk went in.
    pub at: usize,
    /// How many lines away from the place its header names (negative: earlier).
    pub offset: i64,
    /// Lines removed.
    pub removed: usize,
    /// Lines added.
    pub added: usize,
}

/// Puts one hunk in `image`. `shift` is how many lines the hunks before it added (negative:
/// removed), for the line numbers in the report, and `prev_end` is where the hunk before it
/// ended in `image`; both are updated.
fn apply_hunk(
    image: &mut Vec<Line>,
    hunk: &Hunk,
    index: usize,
    shift: &mut isize,
    prev_end: &mut usize,
    zero_context: bool,
) -> std::result::Result<HunkReport, String> {
    let mut pre: Vec<&Line> = Vec::new();
    let mut post: Vec<Line> = Vec::new();
    let (mut removed, mut added) = (0, 0);
    for line in &hunk.lines {
        match line {
            HunkLine::Context(l) => {
                pre.push(l);
                post.push(l.clone());
            }
            HunkLine::Remove(l) => {
                pre.push(l);
                removed += 1;
            }
            HunkLine::Add(l) => {
                post.push(l.clone());
                added += 1;
            }
        }
    }
    let trailing =
        hunk.lines.iter().rev().take_while(|l| matches!(l, HunkLine::Context(_))).count();
    // Where `git apply` looks first: the line the new text starts at, in `image` as the hunks
    // before this one left it.
    let expected = hunk.new_start.saturating_sub(1);
    // As `git apply` does without `--unidiff-zero`: a hunk that starts at line 0 or 1 goes at
    // the start of the file and one without a line of context after it at the end, and
    // nowhere else.
    let begin_only = hunk.old_start == 0 || (hunk.old_start == 1 && !zero_context);
    let end_only = !zero_context && trailing == 0;
    let Some(at) = find(image, &pre, expected, begin_only, end_only, false) else {
        return Err(explain(image, &pre, hunk, expected, begin_only, end_only));
    };
    let line_before = (at as isize - *shift + 1).max(1) as usize;
    // `git apply` takes a last line without a line break for the start of a longer line; this
    // tool does not take a part of a line for a line.
    if !matches_at(image, &pre, at) {
        let (found, want) = (&image[at + pre.len() - 1], pre[pre.len() - 1]);
        let why = if found.text == want.text {
            format!(
                "its last line, {}, is marked as having no line break at its end, but the file's line has one",
                show(&want.text)
            )
        } else {
            format!(
                "its last line, {}, is marked as having no line break at its end, and is only the start of the file's line, {}",
                show(&want.text),
                show(&found.text)
            )
        };
        return Err(format!(
            "its lines are at line {line_before}, but {why}. `git apply` takes such a line for a part of the line; this tool matches whole lines only"
        ));
    }
    // `git apply` puts a hunk that has no line to match at the end of the file, wherever its
    // header says: nothing says where such a hunk goes, so this does not do that.
    if pre.is_empty() && !zero_context && at != expected {
        return Err(format!(
            "it only adds lines and has no line of context, so nothing says where it goes but its line number; it would go at the end of the file, at line {}, and not at line {}. Add the lines around the place as context, or, for a patch made with no context at all (`git diff -U0`), set `zero_context` to true",
            at + 1,
            expected + 1
        ));
    }
    if at < *prev_end {
        return Err(format!(
            "its lines are in the file at line {line_before}, which is before the end of the hunk before it: hunks must come in the order of the file and must not overlap"
        ));
    }
    let offset = at as i64 - expected as i64;
    let (old_len, new_len) = (pre.len(), post.len());
    image.splice(at..at + old_len, post);
    *shift += new_len as isize - old_len as isize;
    *prev_end = at + new_len;
    Ok(HunkReport { index, at: line_before, offset, removed, added })
}

// ---------------------------------------------------------------------------------------
// Applying
// ---------------------------------------------------------------------------------------

/// What was done to one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileReport {
    /// The path.
    pub path: String,
    /// What was done.
    pub change: Change,
    /// The hunks.
    pub hunks: Vec<HunkReport>,
    /// Lines in the file before.
    pub lines_before: usize,
    /// Lines in the file after (0 for a file that was removed).
    pub lines_after: usize,
}

/// What a patch did, or would do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// The files, in the order of the patch.
    pub files: Vec<FileReport>,
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

impl Report {
    /// How many hunks went in.
    pub fn hunk_count(&self) -> usize {
        self.files.iter().map(|f| f.hunks.len()).sum()
    }

    /// The report as text for a model. `written` says whether the files were changed or only
    /// checked.
    pub fn describe(&self, written: bool) -> String {
        let counts = format!(
            "{}, {}",
            plural(self.files.len(), "file", "files"),
            plural(self.hunk_count(), "hunk", "hunks")
        );
        let mut out = if written {
            format!("applied the patch: {counts}.\n")
        } else {
            format!("the patch applies cleanly ({counts}); nothing was written.\n")
        };
        let would = if written { "" } else { "would be " };
        for file in &self.files {
            match file.change {
                Change::Modify => {
                    let added: usize = file.hunks.iter().map(|h| h.added).sum();
                    let removed: usize = file.hunks.iter().map(|h| h.removed).sum();
                    let _ = writeln!(
                        out,
                        "{}: {would}modified ({}, +{added} -{removed} lines)",
                        file.path,
                        plural(file.hunks.len(), "hunk", "hunks")
                    );
                }
                Change::Create => {
                    let _ = writeln!(
                        out,
                        "{}: {would}created ({})",
                        file.path,
                        plural(file.lines_after, "line", "lines")
                    );
                }
                Change::Delete => {
                    let _ = writeln!(out, "{}: {would}deleted", file.path);
                }
            }
            for hunk in file.hunks.iter().filter(|h| h.offset != 0) {
                let _ = writeln!(
                    out,
                    "  hunk {} {} at line {}, {} {} than its header says",
                    hunk.index,
                    if written { "went in" } else { "would go in" },
                    hunk.at,
                    plural(hunk.offset.unsigned_abs() as usize, "line", "lines"),
                    if hunk.offset > 0 { "later" } else { "earlier" }
                );
            }
        }
        out
    }
}

/// Why a file of a patch was not patched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// The path.
    pub path: String,
    /// The hunk, counting from 1, if the problem is in one.
    pub hunk: Option<usize>,
    /// What is wrong.
    pub message: String,
}

/// The problems of a patch as text for a model.
pub fn describe_problems(problems: &[Problem]) -> String {
    let mut out = String::from("The patch was not applied and nothing was changed.");
    let numbered = problems.len() > 1;
    for (n, p) in problems.iter().take(MAX_PROBLEMS_SHOWN).enumerate() {
        let place = match p.hunk {
            Some(h) => format!("{}, hunk {h}", p.path),
            None => p.path.clone(),
        };
        let prefix = if numbered { format!("{}. ", n + 1) } else { String::new() };
        let _ = write!(out, "\n{prefix}{place}: {}", p.message);
    }
    if problems.len() > MAX_PROBLEMS_SHOWN {
        let _ = write!(out, "\n... and {} more", problems.len() - MAX_PROBLEMS_SHOWN);
    }
    out
}

/// What is to be written for one file.
struct Planned {
    path: String,
    /// `None` for a file that is removed.
    result: Option<Vec<u8>>,
    /// What was there before; `None` for a file that was not.
    original: Option<Vec<u8>>,
    report: FileReport,
}

fn problem(path: &str, hunk: Option<usize>, message: impl Into<String>) -> Problem {
    Problem { path: path.to_string(), hunk, message: message.into() }
}

/// Works out what one file becomes, without writing anything.
fn plan_file(
    files: &dyn Files,
    fp: &FilePatch,
    zero_context: bool,
) -> std::result::Result<Planned, Problem> {
    let path = fp.path.as_str();
    let kind = files.kind(path).map_err(|e| problem(path, None, e.to_string()))?;
    let original = match (fp.change, kind) {
        (Change::Create, None) => None,
        (Change::Create, Some(_)) => {
            return Err(problem(path, None, "the patch makes this file, but it is there already. To replace a file, change it with a patch against its lines or use write_file."));
        }
        (Change::Modify | Change::Delete, None) => {
            let hint = if fp.change == Change::Modify {
                " A patch that makes a file has `--- /dev/null` as its first header line."
            } else {
                ""
            };
            return Err(problem(path, None, format!("this file does not exist.{hint}")));
        }
        (_, Some(EntryKind::File)) => {
            Some(files.read(path).map_err(|e| problem(path, None, e.to_string()))?)
        }
        (_, Some(EntryKind::Dir)) => {
            return Err(problem(path, None, "this is a directory, not a file"))
        }
        (_, Some(_)) => {
            return Err(problem(path, None, "this is not a regular file (a link is not followed)"))
        }
    };
    let text = match &original {
        Some(bytes) => match String::from_utf8(bytes.clone()) {
            Ok(text) => text,
            Err(_) => {
                return Err(problem(
                    path,
                    None,
                    "this file is not valid UTF-8 text, so it is not patched",
                ))
            }
        },
        None => String::new(),
    };
    let mut image = split_lines(&text);
    let lines_before = image.len();
    let (mut shift, mut prev_end) = (0isize, 0usize);
    let mut hunks = Vec::new();
    for (k, hunk) in fp.hunks.iter().enumerate() {
        let header = format!(
            "`@@ -{},{} +{},{} @@`",
            hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count
        );
        match apply_hunk(&mut image, hunk, k + 1, &mut shift, &mut prev_end, zero_context) {
            Ok(report) => hunks.push(report),
            Err(why) => {
                return Err(problem(
                    path,
                    Some(k + 1),
                    format!(
                        "the hunk {header} at line {} of the patch does not fit: {why}",
                        hunk.line
                    ),
                ));
            }
        }
    }
    if image.iter().rev().skip(1).any(|l| !l.nl) {
        return Err(problem(path, None, "the patch would put lines after the last line of the file, which has no line break at its end. Replace that line instead: a `-` line and a `+` line for it, each followed by `\\ No newline at end of file`, then the new lines."));
    }
    let result = if fp.change == Change::Delete {
        if !image.is_empty() {
            return Err(problem(path, None, format!("the patch removes this file, but {} would be left in it. A patch that removes a file has to remove every line.", plural(image.len(), "line", "lines"))));
        }
        None
    } else {
        let bytes = join_lines(&image);
        if bytes.len() > MAX_FILE_BYTES {
            return Err(problem(
                path,
                None,
                format!(
                    "the file would be {} bytes, over the {MAX_FILE_BYTES} the file tools handle",
                    bytes.len()
                ),
            ));
        }
        Some(bytes)
    };
    let lines_after = image.len();
    Ok(Planned {
        path: path.to_string(),
        result,
        original,
        report: FileReport {
            path: path.to_string(),
            change: fp.change,
            hunks,
            lines_before,
            lines_after,
        },
    })
}

/// Puts back what was there before, as far as it can; returns the paths it could not.
fn roll_back(files: &dyn Files, undo: &[&Planned]) -> Vec<String> {
    let mut failed = Vec::new();
    for planned in undo.iter().rev() {
        let outcome = match &planned.original {
            Some(bytes) => files.write(&planned.path, bytes),
            // A file that did not exist: remove what was made, if anything is there.
            None => match files.kind(&planned.path) {
                Ok(Some(EntryKind::File)) => files.remove(&planned.path),
                Ok(_) => Ok(()),
                Err(e) => Err(e),
            },
        };
        if outcome.is_err() {
            failed.push(planned.path.clone());
        }
    }
    failed
}

/// How [`apply`] works.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Whether to change the files. If false nothing is written and the result says what would
    /// happen.
    pub write: bool,
    /// Whether the patch has no lines of context (`git diff -U0`), as `git apply
    /// --unidiff-zero` is told: hunks are then not held to the start or the end of the file.
    pub zero_context: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { write: true, zero_context: false }
    }
}

/// Applies a patch to `files`: all of it or none of it. Every file is worked out first, in
/// memory, and a problem in any of them leaves everything as it was; all the problems are
/// returned, one for each file at most. With `write` false in the options nothing is written and
/// the result says what would happen.
///
/// # Errors
///
/// Returns the problems: a file that is not there or is there already, a hunk that does not
/// fit, a file that is not text, a file named twice, or a write that failed (after which the
/// files already written were put back).
pub fn apply(
    files: &dyn Files,
    patch: &Patch,
    options: &Options,
) -> std::result::Result<Report, Vec<Problem>> {
    let mut problems = Vec::new();
    let mut planned: Vec<Planned> = Vec::new();
    for (n, fp) in patch.files.iter().enumerate() {
        if patch.files[..n].iter().any(|earlier| earlier.path == fp.path) {
            problems.push(problem(&fp.path, None, "the patch has more than one entry for this file. Put all its hunks under one `---` and `+++` header."));
            continue;
        }
        match plan_file(files, fp, options.zero_context) {
            Ok(p) => planned.push(p),
            Err(p) => problems.push(p),
        }
    }
    if !problems.is_empty() {
        return Err(problems);
    }
    if options.write {
        let mut done: Vec<&Planned> = Vec::new();
        for p in &planned {
            let outcome = match &p.result {
                Some(bytes) => files.write(&p.path, bytes),
                None => files.remove(&p.path),
            };
            done.push(p);
            if let Err(e) = outcome {
                let failed = roll_back(files, &done);
                let tail = if failed.is_empty() {
                    "The files already written were put back.".to_string()
                } else {
                    format!(
                        "The files already written could not all be put back: {}.",
                        failed.join(", ")
                    )
                };
                return Err(vec![problem(&p.path, None, format!("writing failed: {e}. {tail}"))]);
            }
        }
    }
    Ok(Report { files: planned.into_iter().map(|p| p.report).collect() })
}

// ---------------------------------------------------------------------------------------
// The tool
// ---------------------------------------------------------------------------------------

/// Applies a patch to the files of the workspace.
pub struct ApplyPatch {
    spec: ToolSpec,
}

impl ApplyPatch {
    /// The tool.
    pub fn new() -> ApplyPatch {
        let schema = Schema::new(vec![
            Param::required(
                "patch",
                "The patch, in unified diff format (what `git diff` writes). Paths are relative to the workspace and may start with a/ and b/. A file that is made has `--- /dev/null`, one that is removed has `+++ /dev/null`.",
                Kind::non_empty_string(MAX_PATCH_BYTES),
            ),
            Param::optional(
                "check_only",
                "If true, nothing is changed and the reply says whether the patch would apply.",
                Kind::Boolean,
                Some(Value::Bool(false)),
            ),
            Param::optional(
                "zero_context",
                "Set to true only for a patch that has no lines of context at all (`git diff -U0`): its hunks are then not held to the start or the end of the file.",
                Kind::Boolean,
                Some(Value::Bool(false)),
            ),
        ])
        .expect("the schema of `apply_patch` is valid");
        let description = "Apply a patch in unified diff format to files of the workspace. All of it is applied or none of it: if a hunk does not fit, nothing is changed and the reply says where the file and the hunk disagree. \
                           The header of a hunk, `@@ -OLDSTART,OLDCOUNT +NEWSTART,NEWCOUNT @@`, must count its lines: OLDCOUNT is the context and `-` lines, NEWCOUNT the context and `+` lines. \
                           Lines of the file that do not change start with a space.";
        ApplyPatch {
            spec: ToolSpec::new("apply_patch", description, schema)
                .expect("the name `apply_patch` is valid"),
        }
    }
}

impl Default for ApplyPatch {
    fn default() -> ApplyPatch {
        ApplyPatch::new()
    }
}

impl Tool for ApplyPatch {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let text = match need(args, "patch") {
            Ok(t) => t,
            Err(result) => return result,
        };
        let options = Options {
            write: !args.boolean("check_only").unwrap_or(false),
            zero_context: args.boolean("zero_context").unwrap_or(false),
        };
        let patch = match parse(text) {
            Ok(patch) => patch,
            Err(e) => {
                return ToolResult::invalid(format!(
                    "The patch is not a unified diff this tool can read: {e}\n{FORMAT_HELP}"
                ));
            }
        };
        let files = WorkspaceFiles::new(env.workspace);
        match apply(&files, &patch, &options) {
            Ok(report) => ToolResult::ok(report.describe(options.write)),
            Err(problems) => ToolResult::failed(describe_problems(&problems)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Error;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    /// Files in memory, with a failure that can be switched on.
    #[derive(Default)]
    struct MemFs {
        files: RefCell<BTreeMap<String, Vec<u8>>>,
        dirs: Vec<String>,
        fail_write: RefCell<Option<String>>,
        fail_remove: RefCell<Option<String>>,
        writes: RefCell<Vec<String>>,
    }

    impl MemFs {
        fn with(files: &[(&str, &str)]) -> MemFs {
            let fs = MemFs::default();
            for (path, text) in files {
                fs.files.borrow_mut().insert((*path).to_string(), text.as_bytes().to_vec());
            }
            fs
        }
        fn text(&self, path: &str) -> Option<String> {
            self.files.borrow().get(path).map(|b| String::from_utf8_lossy(b).into_owned())
        }
        fn snapshot(&self) -> BTreeMap<String, Vec<u8>> {
            self.files.borrow().clone()
        }
    }

    impl Files for MemFs {
        fn kind(&self, path: &str) -> Result<Option<EntryKind>> {
            if path.starts_with("../") || path.starts_with('/') {
                return Err(Error::invalid(format!(
                    "file path \"{path}\" leaves the scratch directory"
                )));
            }
            if self.files.borrow().contains_key(path) {
                return Ok(Some(EntryKind::File));
            }
            if self.dirs.iter().any(|d| d == path) {
                return Ok(Some(EntryKind::Dir));
            }
            if path == "a-link" {
                return Ok(Some(EntryKind::Link));
            }
            Ok(None)
        }
        fn read(&self, path: &str) -> Result<Vec<u8>> {
            self.files.borrow().get(path).cloned().ok_or_else(|| Error::Io(format!("no {path}")))
        }
        fn write(&self, path: &str, data: &[u8]) -> Result<()> {
            self.writes.borrow_mut().push(path.to_string());
            if self.fail_write.borrow().as_deref() == Some(path) {
                self.files.borrow_mut().insert(path.to_string(), b"PARTIAL".to_vec());
                return Err(Error::Io("disk full".to_string()));
            }
            self.files.borrow_mut().insert(path.to_string(), data.to_vec());
            Ok(())
        }
        fn remove(&self, path: &str) -> Result<()> {
            if self.fail_remove.borrow().as_deref() == Some(path) {
                return Err(Error::Io("cannot remove".to_string()));
            }
            self.files
                .borrow_mut()
                .remove(path)
                .map(|_| ())
                .ok_or_else(|| Error::Io(format!("no {path}")))
        }
    }

    fn text(lines: &[&str]) -> String {
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }

    fn patch(lines: &[&str]) -> Patch {
        parse(&text(lines)).unwrap()
    }

    fn applied(fs: &MemFs, lines: &[&str]) -> Report {
        apply(fs, &patch(lines), &Options::default()).unwrap()
    }

    const CHECK: Options = Options { write: false, zero_context: false };
    const ZERO: Options = Options { write: true, zero_context: true };

    fn applied_zero(fs: &MemFs, lines: &[&str]) -> Report {
        apply(fs, &patch(lines), &ZERO).unwrap()
    }

    fn refused(fs: &MemFs, lines: &[&str]) -> Vec<Problem> {
        apply(fs, &patch(lines), &Options::default()).unwrap_err()
    }

    // ----------------------------------------------------------------------------- parsing

    #[test]
    fn a_plain_patch_is_read_into_its_parts() {
        let p = patch(&[
            "--- a/src/x.rs",
            "+++ b/src/x.rs",
            "@@ -3,4 +3,5 @@ fn main() {",
            " keep",
            "-gone",
            "+new1",
            "+new2",
            " end",
            " tail",
        ]);
        assert_eq!(p.files.len(), 1);
        let f = &p.files[0];
        assert_eq!(
            (f.path.as_str(), f.change, f.line, f.hunks.len()),
            ("src/x.rs", Change::Modify, 1, 1)
        );
        let h = &f.hunks[0];
        assert_eq!((h.old_start, h.old_count, h.new_start, h.new_count, h.line), (3, 4, 3, 5, 3));
        let l = |t: &str| Line { text: t.to_string(), nl: true };
        assert_eq!(
            h.lines,
            vec![
                HunkLine::Context(l("keep")),
                HunkLine::Remove(l("gone")),
                HunkLine::Add(l("new1")),
                HunkLine::Add(l("new2")),
                HunkLine::Context(l("end")),
                HunkLine::Context(l("tail")),
            ]
        );
    }

    #[test]
    fn counts_default_to_one_and_names_lose_a_or_b_and_a_time_after_a_tab() {
        let p = patch(&[
            "--- a/x\t2024-01-01 10:00:00",
            "+++ b/x\t2024-01-02 10:00:00",
            "@@ -5 +5 @@",
            "-a",
            "+b",
        ]);
        let h = &p.files[0].hunks[0];
        assert_eq!((h.old_start, h.old_count, h.new_start, h.new_count), (5, 1, 5, 1));
        assert_eq!(p.files[0].path, "x");
        // No prefix: the name stays as it is, also when it starts with something else.
        let p = patch(&["--- src/x", "+++ src/x", "@@ -1 +1 @@", "-a", "+b"]);
        assert_eq!(p.files[0].path, "src/x");
        // A name with spaces.
        let p = patch(&["--- a/my file.txt\t", "+++ b/my file.txt\t", "@@ -1 +1 @@", "-a", "+b"]);
        assert_eq!(p.files[0].path, "my file.txt");
    }

    #[test]
    fn the_lines_git_diff_writes_before_the_names_are_read() {
        let p = patch(&[
            "diff --git a/one.txt b/one.txt",
            "index 83db48f..bf2a1d3 100644",
            "--- a/one.txt",
            "+++ b/one.txt",
            "@@ -1 +1 @@",
            "-a",
            "+b",
            "diff --git a/two.txt b/two.txt",
            "index 1111111..2222222 100644",
            "--- a/two.txt",
            "+++ b/two.txt",
            "@@ -1 +1 @@",
            "-c",
            "+d",
        ]);
        let names: Vec<&str> = p.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(names, ["one.txt", "two.txt"]);
        assert_eq!((p.files[0].line, p.files[1].line), (1, 8));
    }

    #[test]
    fn files_that_are_made_and_removed_have_dev_null_or_a_mode_line_and_no_hunks() {
        let p = patch(&["--- /dev/null", "+++ b/new.txt", "@@ -0,0 +1,2 @@", "+a", "+b"]);
        assert_eq!((p.files[0].path.as_str(), p.files[0].change), ("new.txt", Change::Create));
        let p = patch(&["--- a/old.txt", "+++ /dev/null", "@@ -1,2 +0,0 @@", "-a", "-b"]);
        assert_eq!((p.files[0].path.as_str(), p.files[0].change), ("old.txt", Change::Delete));
        // The entries `git diff` writes for an empty file have no `---` line at all.
        let p = patch(&[
            "diff --git a/empty.txt b/empty.txt",
            "new file mode 100644",
            "index 0000000..e69de29",
        ]);
        assert_eq!(
            (p.files[0].path.as_str(), p.files[0].change, p.files[0].hunks.len()),
            ("empty.txt", Change::Create, 0)
        );
        let p = patch(&[
            "diff --git a/my empty.txt b/my empty.txt",
            "deleted file mode 100644",
            "index e69de29..0000000",
        ]);
        assert_eq!((p.files[0].path.as_str(), p.files[0].change), ("my empty.txt", Change::Delete));
    }

    #[test]
    fn a_missing_line_break_at_the_end_marks_the_line_before_the_marker() {
        let p = patch(&[
            "--- a/x",
            "+++ b/x",
            "@@ -1,2 +1,2 @@",
            " keep",
            "-old",
            "\\ No newline at end of file",
            "+new",
            "\\ No newline at end of file",
        ]);
        let h = &p.files[0].hunks[0];
        assert_eq!(h.old_count + h.new_count, 4);
        let flags: Vec<bool> = h
            .lines
            .iter()
            .map(|l| match l {
                HunkLine::Context(x) | HunkLine::Remove(x) | HunkLine::Add(x) => x.nl,
            })
            .collect();
        assert_eq!(flags, [true, false, false]);
        // A marker after a context line is on both sides.
        let p = patch(&[
            "--- a/x",
            "+++ b/x",
            "@@ -1,2 +1,3 @@",
            "+first",
            " keep",
            " last",
            "\\ No newline at end of file",
        ]);
        match &p.files[0].hunks[0].lines[2] {
            HunkLine::Context(l) => assert!(!l.nl),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_empty_line_inside_a_hunk_is_an_empty_context_line_and_blank_lines_between_are_skipped() {
        let p =
            parse("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n\n-c\n+d\n\n\n@@ -9 +9 @@\n-e\n+f\n\n")
                .unwrap();
        let h = &p.files[0].hunks;
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].lines[1], HunkLine::Context(Line { text: String::new(), nl: true }));
        assert_eq!(h[1].old_start, 9);
        // A line with only a space is a context line with an empty text too, and one with more
        // spaces keeps them.
        let p = parse("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n \n   x\n").unwrap();
        assert_eq!(
            p.files[0].hunks[0].lines[0],
            HunkLine::Context(Line { text: String::new(), nl: true })
        );
        assert_eq!(
            p.files[0].hunks[0].lines[1],
            HunkLine::Context(Line { text: "  x".to_string(), nl: true })
        );
    }

    #[test]
    fn a_patch_without_a_final_line_feed_is_read() {
        let p = parse("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b").unwrap();
        assert_eq!(p.files[0].hunks[0].lines.len(), 2);
    }

    #[test]
    fn text_that_is_not_a_patch_is_refused_with_the_line_and_what_to_do() {
        let cases: Vec<(String, usize, &str)> = vec![
            (String::new(), 1, "the patch is empty"),
            ("\n  \n".to_string(), 1, "the patch is empty"),
            ("just some words\n".to_string(), 1, "does not start a file's changes"),
            (text(&["--- a/x", "@@ -1 +1 @@", "-a", "+b"]), 1, "must be followed by a `+++ ` line"),
            (text(&["--- a/x", "+++ b/x"]), 1, "has no hunks"),
            (
                text(&["--- a/x", "+++ b/y", "@@ -1 +1 @@", "-a", "+b"]),
                1,
                "renames are not supported",
            ),
            (text(&["--- /dev/null", "+++ /dev/null"]), 1, "both file names are /dev/null"),
            (
                text(&["--- a/x\r", "+++ b/x\r", "@@ -1 +1 @@\r", "-a", "+b"]),
                1,
                "Windows line endings",
            ),
            (text(&["--- \"a/\\303\\244\"", "+++ b/x"]), 1, "in quotes"),
            (text(&["--- ", "+++ b/x"]), 1, "no file name"),
            (text(&["--- a/x", "+++ b/x", "@@ nonsense @@", "-a"]), 3, "not a hunk header"),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1,2 +1,2 @@"]),
                3,
                "the patch ends inside this hunk",
            ),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1,2 +1,2 @@", " a", "-b"]),
                3,
                "only 2 and 1 follow",
            ),
            (text(&["--- a/x", "+++ b/x", "@@ -0,3 +1 @@", "-a"]), 3, "count from 1"),
            (text(&["--- a/x", "+++ b/x", "@@ -1,0 +0,0 @@"]), 3, "no lines"),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1,2 +1,2 @@", " a", "x b", " c"]),
                5,
                "does not start with a space",
            ),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1 +1 @@", "-a", "-b", "+c"]),
                5,
                "one removed line more than the header",
            ),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1,2 +1,1 @@", "-a", "+b", "+c"]),
                6,
                "one added line more than the header",
            ),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1,2 +1,1 @@", " a", " b"]),
                5,
                "one context line more than the header",
            ),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1 +1 @@", "-a", "+b", "+c"]),
                6,
                "if it has more lines, its counts are wrong",
            ),
            (
                text(&[
                    "--- a/x",
                    "+++ b/x",
                    "@@ -1 +1 @@",
                    "\\ No newline at end of file",
                    "-a",
                    "+b",
                ]),
                4,
                "must follow a line",
            ),
            (
                text(&[
                    "--- a/x",
                    "+++ b/x",
                    "@@ -1 +1 @@",
                    "-a",
                    "\\ No newline at end of file",
                    "\\ No newline at end of file",
                    "+b",
                ]),
                6,
                "two `\\ No newline",
            ),
            (
                text(&[
                    "--- a/x",
                    "+++ b/x",
                    "@@ -1,2 +1,2 @@",
                    "-a",
                    "\\ No newline at end of file",
                    "-b",
                    "+c",
                    "+d",
                ]),
                3,
                "has more lines after it",
            ),
            (
                text(&["--- a/x", "+++ b/x", "@@ -1 +1 @@", "-a", "+b", "stray words"]),
                6,
                "is not part of any hunk or file header",
            ),
            (
                text(&["diff --git a/x b/x", "old mode 100644", "new mode 100755"]),
                2,
                "mode changes are not supported",
            ),
            (
                text(&[
                    "diff --git a/x b/y",
                    "similarity index 100%",
                    "rename from x",
                    "rename to y",
                ]),
                3,
                "renames and copies",
            ),
            (
                text(&[
                    "diff --git a/x b/x",
                    "index 1..2 100644",
                    "Binary files a/x and b/x differ",
                ]),
                3,
                "binary patches",
            ),
            (
                text(&[
                    "diff --git a/x b/x",
                    "new file mode 100755",
                    "--- /dev/null",
                    "+++ b/x",
                    "@@ -0,0 +1 @@",
                    "+a",
                ]),
                2,
                "cannot set a mode",
            ),
            (text(&["diff --git a/x b/x", "index 1..2 100644"]), 1, "changes nothing"),
            (
                text(&[
                    "diff --git a/x b/x",
                    "new file mode 100644",
                    "--- a/x",
                    "+++ b/x",
                    "@@ -1 +1 @@",
                    "-a",
                    "+b",
                ]),
                3,
                "does not agree",
            ),
            (
                text(&["diff --git a/x b/x", "some other line", "--- a/x", "+++ b/x"]),
                2,
                "is not a line that belongs under `diff --git`",
            ),
            (text(&["diff --git a/x b/y", "new file mode 100644"]), 1, "cannot be read"),
        ];
        for (input, line, wanted) in cases {
            let err = parse(&input).unwrap_err();
            assert!(err.message.contains(wanted), "{input:?}: {err}");
            assert_eq!(err.line, line, "{input:?}: {err}");
        }
    }

    #[test]
    fn the_name_of_a_git_header_with_two_equal_names_is_found_even_with_spaces() {
        assert_eq!(git_header_path("a/x b/x").as_deref(), Some("x"));
        assert_eq!(
            git_header_path("a/dir/my file.txt b/dir/my file.txt").as_deref(),
            Some("dir/my file.txt")
        );
        assert_eq!(git_header_path("a/x b/y"), None);
        assert_eq!(git_header_path("x y"), None);
        assert_eq!(git_header_path("a/ b/"), None);
        assert_eq!(git_header_path("a/é b/é").as_deref(), Some("é"));
        assert_eq!(git_header_path("ééé"), None);
    }

    #[test]
    fn a_leading_a_or_b_is_taken_off_names_once() {
        assert_eq!(strip_ab("a/x"), "x");
        assert_eq!(strip_ab("b/x"), "x");
        assert_eq!(strip_ab("a/b/x"), "b/x");
        assert_eq!(strip_ab("ab/x"), "ab/x");
        assert_eq!(strip_ab("a"), "a");
    }

    // --------------------------------------------------------------------------- applying

    const FIVE: &str = "one\ntwo\nthree\nfour\nfive\n";

    #[test]
    fn a_hunk_changes_the_lines_it_names_and_nothing_else() {
        let fs = MemFs::with(&[("f", FIVE)]);
        let r = applied(
            &fs,
            &["--- a/f", "+++ b/f", "@@ -2,3 +2,4 @@", " two", "-three", "+3", "+3b", " four"],
        );
        assert_eq!(fs.text("f").unwrap(), "one\ntwo\n3\n3b\nfour\nfive\n");
        assert_eq!(r.files.len(), 1);
        let f = &r.files[0];
        assert_eq!((f.change, f.lines_before, f.lines_after), (Change::Modify, 5, 6));
        assert_eq!(f.hunks, vec![HunkReport { index: 1, at: 2, offset: 0, removed: 1, added: 2 }]);
        assert_eq!(r.hunk_count(), 1);
    }

    #[test]
    fn hunks_go_in_one_after_the_other_and_later_ones_count_the_lines_earlier_ones_added() {
        let mut file = String::new();
        for n in 1..=20 {
            writeln!(file, "l{n}").unwrap();
        }
        let fs = MemFs::with(&[("f", &file)]);
        let r = applied(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -2,3 +2,5 @@",
                " l2",
                "+x",
                "+y",
                " l3",
                " l4",
                "@@ -10,3 +12,2 @@",
                " l10",
                "-l11",
                " l12",
                "@@ -19,2 +20,3 @@",
                " l19",
                " l20",
                "+end",
            ],
        );
        let got = fs.text("f").unwrap();
        assert!(got.starts_with("l1\nl2\nx\ny\nl3\nl4\n"), "{got}");
        assert!(got.contains("l10\nl12\n") && !got.contains("l11"), "{got}");
        assert!(got.ends_with("l19\nl20\nend\n"), "{got}");
        let at: Vec<(usize, i64)> = r.files[0].hunks.iter().map(|h| (h.at, h.offset)).collect();
        assert_eq!(
            at,
            [(2, 0), (10, 0), (19, 0)],
            "positions are lines of the file before the patch"
        );
    }

    #[test]
    fn a_hunk_that_is_not_where_its_header_says_goes_where_its_lines_are() {
        let fs = MemFs::with(&[("f", "new top 1\nnew top 2\nnew top 3\none\ntwo\nthree\nfour\n")]);
        let r = applied(
            &fs,
            &["--- a/f", "+++ b/f", "@@ -2,4 +2,4 @@", " one", "-two", "+2", " three", " four"],
        );
        assert_eq!(fs.text("f").unwrap(), "new top 1\nnew top 2\nnew top 3\none\n2\nthree\nfour\n");
        let h = &r.files[0].hunks[0];
        assert_eq!((h.at, h.offset), (4, 2));
        assert_eq!(
            r.describe(true),
            "applied the patch: 1 file, 1 hunk.\nf: modified (1 hunk, +1 -1 lines)\n  hunk 1 went in at line 4, 2 lines later than its header says\n"
        );
        // And the other way.
        let fs = MemFs::with(&[("f", "one\ntwo\nthree\nfour\n")]);
        let r = applied(
            &fs,
            &["--- a/f", "+++ b/f", "@@ -6,4 +6,4 @@", " one", "-two", "+2", " three", " four"],
        );
        assert_eq!(r.files[0].hunks[0].offset, -5);
        assert!(r
            .describe(false)
            .contains("hunk 1 would go in at line 1, 5 lines earlier than its header says"));
        assert!(r.describe(true).contains("5 lines earlier"));
    }

    #[test]
    fn of_two_places_at_the_same_distance_the_later_one_is_taken_first() {
        // `x` is at lines 2 and 4; the header says line 3, so both are one line away.
        let fs = MemFs::with(&[("f", "a\nx\nb\nx\nc\n")]);
        applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -3,1 +3,1 @@", "-x", "+Y"]);
        assert_eq!(fs.text("f").unwrap(), "a\nx\nb\nY\nc\n");
        // Closer wins over later.
        let fs = MemFs::with(&[("f", "x\na\nb\nx\nc\nd\ne\nx\n")]);
        applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -3,1 +3,1 @@", "-x", "+Y"]);
        assert_eq!(fs.text("f").unwrap(), "x\na\nb\nY\nc\nd\ne\nx\n", "two lines away beats five");
    }

    #[test]
    fn a_hunk_that_starts_at_line_one_goes_at_the_start_of_the_file_and_nowhere_else() {
        // The four lines are at 0 and at 5; the header says line 1, the start wins.
        let fs = MemFs::with(&[("f", "p\nq\nr\ns\nt\np\nq\nr\ns\n")]);
        applied(&fs, &["--- a/f", "+++ b/f", "@@ -1,4 +1,4 @@", " p", "-q", "+Q", " r", " s"]);
        assert_eq!(fs.text("f").unwrap(), "p\nQ\nr\ns\nt\np\nq\nr\ns\n");
        // Not at the start: refused, though the lines are in the file, and the message says why.
        let fs = MemFs::with(&[("f", "s\nt\np\nq\nr\ns\n")]);
        let p =
            &refused(&fs, &["--- a/f", "+++ b/f", "@@ -1,4 +1,4 @@", " p", "-q", "+Q", " r", " s"])
                [0];
        assert!(
            p.message.contains("its lines are in the file, at line 3, but the hunk may not go there: the header starts it at line 1, and a hunk that starts at line 0 or 1 only goes at the very start of the file (correct the line number in the header)."),
            "{}",
            p.message
        );
        assert!(!p.message.contains("no line of context"), "{}", p.message);
        // With zero_context the rule is off.
        let fs = MemFs::with(&[("f", "s\nt\np\nq\nr\ns\n")]);
        applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -1,4 +1,4 @@", " p", "-q", "+Q", " r", " s"]);
        assert_eq!(fs.text("f").unwrap(), "s\nt\np\nQ\nr\ns\n");
    }

    #[test]
    fn a_hunk_without_context_after_it_goes_at_the_end_of_the_file_and_nowhere_else() {
        // `p q` is in the middle (near the header's line) and at the end: the end is the place.
        let fs = MemFs::with(&[("f", "a\np\nq\nb\nc\nd\np\nq\n")]);
        applied(&fs, &["--- a/f", "+++ b/f", "@@ -2,2 +2,3 @@", " p", " q", "+added"]);
        assert_eq!(fs.text("f").unwrap(), "a\np\nq\nb\nc\nd\np\nq\nadded\n");
        // Not at the end: refused, with the way out.
        let fs = MemFs::with(&[("f", "a\np\nq\nb\nc\n")]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -2,2 +2,3 @@", " p", " q", "+added"])[0];
        assert!(
            p.message.contains("its lines are in the file, at line 2, but the hunk may not go there: it has no line of context after its last change, and such a hunk only goes at the very end of the file, as `git apply` places it (add the lines that follow the change as context; a patch made with no context at all, `git diff -U0`, needs `zero_context` set to true)."),
            "{}",
            p.message
        );
        assert!(!p.message.contains("starts at line 0 or 1"), "{}", p.message);
        assert_eq!(fs.text("f").unwrap(), "a\np\nq\nb\nc\n");
        // A hunk that is both: both are said.
        let fs = MemFs::with(&[("f", "z\np\nq\nb\n")]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -1,2 +1,3 @@", " p", " q", "+added"])[0];
        assert!(
            p.message.contains("starts at line 0 or 1") && p.message.contains("no line of context"),
            "{}",
            p.message
        );
        assert!(
            p.message.contains("(correct the line number in the header); and it has no line"),
            "{}",
            p.message
        );
    }

    #[test]
    fn a_hunk_without_context_needs_zero_context_and_is_then_trusted_at_its_line() {
        let fs = MemFs::with(&[("f", FIVE)]);
        applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -2,0 +3 @@", "+after two"]);
        assert_eq!(fs.text("f").unwrap(), "one\ntwo\nafter two\nthree\nfour\nfive\n");
        let fs = MemFs::with(&[("f", FIVE)]);
        applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -0,0 +1 @@", "+first"]);
        assert_eq!(fs.text("f").unwrap().lines().next(), Some("first"));
        let fs = MemFs::with(&[("f", FIVE)]);
        applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -3,2 +2,0 @@", "-three", "-four"]);
        assert_eq!(fs.text("f").unwrap(), "one\ntwo\nfive\n");
        // Without it an insertion that is not at the end is refused: git would put it at the
        // end of the file whatever its header says.
        let fs = MemFs::with(&[("f", FIVE)]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -2,0 +3 @@", "+after two"])[0];
        assert!(
            p.message.contains("nothing says where it goes but its line number; it would go at the end of the file, at line 6, and not at line 3"),
            "{}",
            p.message
        );
        assert!(p.message.contains("`zero_context`"), "{}", p.message);
        assert_eq!(fs.text("f").unwrap(), FIVE);
        // Where the header does say the end, it is the end.
        let fs = MemFs::with(&[("f", FIVE)]);
        applied(&fs, &["--- a/f", "+++ b/f", "@@ -5,0 +6 @@", "+last"]);
        assert_eq!(fs.text("f").unwrap(), "one\ntwo\nthree\nfour\nfive\nlast\n");
        // A removal with no context is held to the end, as git holds it.
        let fs = MemFs::with(&[("f", FIVE)]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -3 +2,0 @@", "-three"])[0];
        assert!(p.message.contains("only goes at the very end of the file"), "{}", p.message);
        // A new file has no lines to be near: it works with no option.
        let fs = MemFs::with(&[]);
        applied(&fs, &["--- /dev/null", "+++ b/n", "@@ -0,0 +1,2 @@", "+a", "+b"]);
        assert_eq!(fs.text("n").unwrap(), "a\nb\n");
    }

    #[test]
    fn a_hunk_that_does_not_fit_says_where_it_stops_agreeing() {
        let fs = MemFs::with(&[("f", "alpha\nbeta\ngamma\ndelta\n")]);
        let before = fs.snapshot();
        let problems = refused(
            &fs,
            &["--- a/f", "+++ b/f", "@@ -1,3 +1,3 @@", " alpha", "-bravo", "+B", " gamma"],
        );
        assert_eq!(problems.len(), 1);
        let p = &problems[0];
        assert_eq!((p.path.as_str(), p.hunk), ("f", Some(1)));
        assert_eq!(
            p.message,
            "the hunk `@@ -1,3 +1,3 @@` at line 3 of the patch does not fit: its lines are not in the file. The nearest place is line 1: its first 1 of 3 lines agree, then line 2 of the hunk expects `bravo` where the file has `beta`."
        );
        assert_eq!(fs.snapshot(), before, "nothing was written");
    }

    #[test]
    fn the_message_names_a_difference_in_spaces_and_in_the_last_line_break() {
        let fs = MemFs::with(&[("f", "keep\n  indented\r\nend")]);
        let p = &refused(
            &fs,
            &["--- a/f", "+++ b/f", "@@ -1,2 +1,2 @@", " keep", "-    indented", "+x"],
        )[0];
        assert!(p.message.contains("expects `    indented` where the file has `  indented\\r` (the same apart from spaces, tabs or a carriage return)"), "{}", p.message);
        // The hunk's last line has a line break and the file's has none.
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -3 +3 @@", "-end", "+END"])[0];
        assert!(p.message.contains("Line 3 has the same text, but it is the last line of the file, without a line break at its end."), "{}", p.message);
        // The other way round.
        let fs = MemFs::with(&[("f", "end\nmore\n")]);
        let p = &refused(
            &fs,
            &["--- a/f", "+++ b/f", "@@ -1 +1 @@", "-end", "\\ No newline at end of file", "+END"],
        )[0];
        assert!(p.message.contains("Line 1 has the same text, but it has a line break at its end and the hunk's line is the last of the file, without one."), "{}", p.message);
    }

    #[test]
    fn a_first_line_that_is_nowhere_is_named_and_so_is_a_line_that_differs_in_spaces() {
        let fs = MemFs::with(&[("f", "a\n\tb\nc\n")]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -1 +1 @@", "-zzz", "+y"])[0];
        assert!(
            p.message.contains("nothing is equal to the first line it expects, `zzz`."),
            "{}",
            p.message
        );
        assert!(!p.message.contains("apart from"), "{}", p.message);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -1 +1 @@", "-  b", "+y"])[0];
        assert!(
            p.message
                .contains("Line 2 has the same text apart from spaces, tabs or a carriage return."),
            "{}",
            p.message
        );
        // A hunk longer than what is left of the file.
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -2,3 +2,3 @@", " \tb", " c", " d"])[0];
        assert!(
            p.message.contains(
                "then line 3 of the hunk expects `d` where the file has the end of the file"
            ),
            "{}",
            p.message
        );
    }

    #[test]
    fn long_lines_in_a_message_are_cut_and_control_characters_shown() {
        let long = "x".repeat(300);
        let fs = MemFs::with(&[("f", "a\n")]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -1 +1 @@", &format!("-{long}"), "+y"])[0];
        assert!(p.message.contains(&format!("`{}...`", "x".repeat(100))), "{}", p.message);
        assert!(p.message.len() < 600, "{}", p.message.len());
        assert_eq!(show("a\tb\r\u{7}"), "`a\\tb\\r?`");
        assert_eq!(show(&"é".repeat(100)), format!("`{}`", "é".repeat(100)));
        assert_eq!(show(&"é".repeat(101)), format!("`{}...`", "é".repeat(100)));
    }

    #[test]
    fn a_second_hunk_may_not_land_before_the_end_of_the_first() {
        // The second hunk's lines are in the file only above the first hunk's place.
        let fs = MemFs::with(&[("f", "a\nb\nc\nd\ne\nf\n")]);
        let before = fs.snapshot();
        let problems = refused(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -4,3 +4,3 @@",
                " d",
                "-e",
                "+E",
                " f",
                "@@ -1,3 +1,3 @@",
                " a",
                "-b",
                "+B",
                " c",
            ],
        );
        assert_eq!(problems[0].hunk, Some(2));
        assert_eq!(
            problems[0].message,
            "the hunk `@@ -1,3 +1,3 @@` at line 8 of the patch does not fit: its lines are in the file at line 1, which is before the end of the hunk before it: hunks must come in the order of the file and must not overlap"
        );
        assert_eq!(fs.snapshot(), before);
    }

    #[test]
    fn all_of_a_patch_is_applied_or_none_and_every_file_that_fails_is_reported() {
        let fs = MemFs::with(&[("a", "1\n2\n"), ("b", "1\n2\n"), ("c", "1\n2\n")]);
        let before = fs.snapshot();
        let p = patch(&[
            "--- a/a",
            "+++ b/a",
            "@@ -1,2 +1,2 @@",
            " 1",
            "-2",
            "+two", //
            "--- a/b",
            "+++ b/b",
            "@@ -1,2 +1,2 @@",
            " 1",
            "-nope",
            "+x", //
            "--- a/missing",
            "+++ b/missing",
            "@@ -1 +1 @@",
            "-1",
            "+2", //
            "--- a/c",
            "+++ b/c",
            "@@ -1,2 +1,2 @@",
            " 1",
            "-2",
            "+deux",
        ]);
        let problems = apply(&fs, &p, &Options::default()).unwrap_err();
        let which: Vec<(&str, Option<usize>)> =
            problems.iter().map(|p| (p.path.as_str(), p.hunk)).collect();
        assert_eq!(which, [("b", Some(1)), ("missing", None)]);
        assert_eq!(fs.snapshot(), before, "the files that would have applied were left alone");
        assert!(fs.writes.borrow().is_empty());
        let text = describe_problems(&problems);
        assert!(
            text.starts_with(
                "The patch was not applied and nothing was changed.\n1. b, hunk 1: the hunk"
            ),
            "{text}"
        );
        assert!(text.contains("\n2. missing: this file does not exist. A patch that makes a file has `--- /dev/null`"), "{text}");
    }

    #[test]
    fn a_single_problem_is_not_numbered_and_a_long_list_is_cut() {
        let one = [problem("f", Some(2), "bad")];
        assert_eq!(
            describe_problems(&one),
            "The patch was not applied and nothing was changed.\nf, hunk 2: bad"
        );
        let many: Vec<Problem> = (1..=13).map(|n| problem(&format!("f{n}"), None, "bad")).collect();
        let text = describe_problems(&many);
        assert!(text.contains("\n10. f10: bad") && !text.contains("f11"), "{text}");
        assert!(text.ends_with("\n... and 3 more"), "{text}");
        let ten: Vec<Problem> = (1..=10).map(|n| problem(&format!("f{n}"), None, "bad")).collect();
        assert!(!describe_problems(&ten).contains("more"));
    }

    #[test]
    fn a_file_is_made_removed_or_refused() {
        let fs = MemFs::with(&[("old", "a\nb\n"), ("full", "x\n")]);
        let r = applied(
            &fs,
            &[
                "--- /dev/null",
                "+++ b/dir/new",
                "@@ -0,0 +1,2 @@",
                "+n1",
                "+n2",
                "--- a/old",
                "+++ /dev/null",
                "@@ -1,2 +0,0 @@",
                "-a",
                "-b",
            ],
        );
        assert_eq!(fs.text("dir/new").unwrap(), "n1\nn2\n");
        assert_eq!(fs.text("old"), None);
        assert_eq!(r.files[0].lines_after, 2);
        assert_eq!(
            r.describe(true),
            "applied the patch: 2 files, 2 hunks.\ndir/new: created (2 lines)\nold: deleted\n"
        );
        assert!(r
            .describe(false)
            .contains("dir/new: would be created (2 lines)\nold: would be deleted\n"));
        // Made, but there already.
        let p = &refused(&fs, &["--- /dev/null", "+++ b/full", "@@ -0,0 +1 @@", "+y"])[0];
        assert!(
            p.message.starts_with("the patch makes this file, but it is there already."),
            "{}",
            p.message
        );
    }

    #[test]
    fn removing_a_file_needs_every_line_to_go() {
        // The last two of three lines go, as the end of the file is where such a hunk is held.
        let fs = MemFs::with(&[("f", "a\nb\nc\n")]);
        let p = &refused(&fs, &["--- a/f", "+++ /dev/null", "@@ -2,2 +0,0 @@", "-b", "-c"])[0];
        assert!(p.message.contains("1 line would be left in it"), "{}", p.message);
        assert!(fs.text("f").is_some());
        // Not all of them, and the hunk is not where git would put it: it is refused for that.
        let p = &refused(&fs, &["--- a/f", "+++ /dev/null", "@@ -1,2 +0,0 @@", "-a", "-b"])[0];
        assert!(p.message.contains("only goes at the very end of the file"), "{}", p.message);
        let fs = MemFs::with(&[("f", "a\nb\n")]);
        applied(&fs, &["--- a/f", "+++ /dev/null", "@@ -1,2 +0,0 @@", "-a", "-b"]);
        assert_eq!(fs.text("f"), None);
    }

    #[test]
    fn empty_files_are_made_and_removed_by_entries_with_no_hunks() {
        let fs = MemFs::with(&[("gone", ""), ("full", "x\n")]);
        let r = applied(
            &fs,
            &[
                "diff --git a/blank b/blank",
                "new file mode 100644",
                "index 0000000..e69de29",
                "diff --git a/gone b/gone",
                "deleted file mode 100644",
                "index e69de29..0000000",
            ],
        );
        assert_eq!(fs.text("blank").as_deref(), Some(""));
        assert_eq!(fs.text("gone"), None);
        assert_eq!(r.files[0].lines_after, 0);
        let p = &refused(
            &fs,
            &["diff --git a/full b/full", "deleted file mode 100644", "index 1..0000000"],
        )[0];
        assert!(p.message.contains("1 line would be left in it"), "{}", p.message);
    }

    #[test]
    fn a_file_that_cannot_be_patched_says_why() {
        let mut fs = MemFs::with(&[("f", "a\n")]);
        fs.dirs.push("d".to_string());
        fs.files.borrow_mut().insert("bin".to_string(), vec![0xff, 0xfe, b'\n']);
        let one = |name: &str| -> Problem {
            refused(
                &fs,
                &[&format!("--- a/{name}"), &format!("+++ b/{name}"), "@@ -1 +1 @@", "-a", "+b"],
            )
            .remove(0)
        };
        assert!(
            one("nope").message.starts_with("this file does not exist. A patch that makes a file"),
            "{}",
            one("nope").message
        );
        assert_eq!(one("d").message, "this is a directory, not a file");
        assert_eq!(one("a-link").message, "this is not a regular file (a link is not followed)");
        assert_eq!(one("bin").message, "this file is not valid UTF-8 text, so it is not patched");
        assert!(
            one("../x").message.contains("leaves the scratch directory"),
            "{}",
            one("../x").message
        );
        // Removing a file that is not there has no hint about making files.
        let p = &refused(&fs, &["--- a/nope", "+++ /dev/null", "@@ -1 +0,0 @@", "-a"])[0];
        assert_eq!(p.message, "this file does not exist.");
    }

    #[test]
    fn a_file_named_twice_is_refused() {
        let fs = MemFs::with(&[("f", "a\nb\nc\n")]);
        let problems = refused(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -1,2 +1,2 @@",
                "-a",
                "+A",
                " b",
                "--- a/f",
                "+++ b/f",
                "@@ -2,2 +2,2 @@",
                " b",
                "-c",
                "+C",
            ],
        );
        assert_eq!(problems.len(), 1);
        assert!(
            problems[0].message.contains("more than one entry for this file"),
            "{}",
            problems[0].message
        );
        assert_eq!(fs.text("f").unwrap(), "a\nb\nc\n");
    }

    #[test]
    fn check_only_writes_nothing_and_says_what_would_happen() {
        let fs = MemFs::with(&[("f", FIVE)]);
        let p = patch(&["--- a/f", "+++ b/f", "@@ -1,3 +1,3 @@", " one", "-two", "+2", " three"]);
        let r = apply(&fs, &p, &CHECK).unwrap();
        assert_eq!(fs.text("f").unwrap(), FIVE);
        assert!(fs.writes.borrow().is_empty());
        assert_eq!(
            r.describe(false),
            "the patch applies cleanly (1 file, 1 hunk); nothing was written.\nf: would be modified (1 hunk, +1 -1 lines)\n"
        );
        // A patch that does not apply is refused the same way when only checked.
        let bad = patch(&["--- a/f", "+++ b/f", "@@ -1 +1 @@", "-zzz", "+y"]);
        assert!(apply(&fs, &bad, &CHECK).is_err());
    }

    #[test]
    fn a_last_line_without_a_line_break_is_replaced_by_a_hunk_that_says_so() {
        let fs = MemFs::with(&[("f", "a\nb")]);
        applied(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -1,2 +1,2 @@",
                " a",
                "-b",
                "\\ No newline at end of file",
                "+B",
                "\\ No newline at end of file",
            ],
        );
        assert_eq!(fs.text("f").unwrap(), "a\nB");
        // It gets its line break, and more lines.
        let fs = MemFs::with(&[("f", "a\nb")]);
        applied(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -1,2 +1,3 @@",
                " a",
                "-b",
                "\\ No newline at end of file",
                "+b",
                "+c",
            ],
        );
        assert_eq!(fs.text("f").unwrap(), "a\nb\nc\n");
        // It loses its line break.
        let fs = MemFs::with(&[("f", "a\nb\n")]);
        applied(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -1,2 +1,2 @@",
                " a",
                "-b",
                "+b",
                "\\ No newline at end of file",
            ],
        );
        assert_eq!(fs.text("f").unwrap(), "a\nb");
        // A context line without a line break matches only a last line without one.
        let fs = MemFs::with(&[("f", "a\nb")]);
        applied(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -1,2 +1,3 @@",
                "+first",
                " a",
                " b",
                "\\ No newline at end of file",
            ],
        );
        assert_eq!(fs.text("f").unwrap(), "first\na\nb");
        let fs = MemFs::with(&[("f", "a\nb\n")]);
        assert!(apply(
            &fs,
            &patch(&[
                "--- a/f",
                "+++ b/f",
                "@@ -1,2 +1,3 @@",
                "+first",
                " a",
                " b",
                "\\ No newline at end of file"
            ]),
            &Options::default()
        )
        .is_err());
        let fs = MemFs::with(&[("f", "a\nb")]);
        assert!(apply(
            &fs,
            &patch(&["--- a/f", "+++ b/f", "@@ -1,2 +1,3 @@", "+first", " a", " b"]),
            &Options::default()
        )
        .is_err());
    }

    #[test]
    fn lines_cannot_be_put_after_a_last_line_that_has_no_line_break() {
        let fs = MemFs::with(&[("f", "a\nb")]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -2,0 +3 @@", "+c"])[0];
        assert!(
            p.message
                .contains("after the last line of the file, which has no line break at its end"),
            "{}",
            p.message
        );
        assert_eq!(fs.text("f").unwrap(), "a\nb");
    }

    #[test]
    fn a_result_over_the_size_the_file_tools_handle_is_refused_and_one_at_the_limit_is_not() {
        let big = "aaaaaaaaa\n".repeat(104_857); // 1,048,570 bytes
        let fs = MemFs::with(&[("f", &big)]);
        applied(&fs, &["--- a/f", "+++ b/f", "@@ -104857,0 +104858 @@", "+bbbbb"]);
        assert_eq!(fs.text("f").unwrap().len(), 1_048_576);
        let fs = MemFs::with(&[("f", &big)]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -104857,0 +104858 @@", "+bbbbbb"])[0];
        assert!(
            p.message.contains("the file would be 1048577 bytes, over the 1048576"),
            "{}",
            p.message
        );
    }

    #[test]
    fn a_failed_write_puts_back_the_files_already_written() {
        let fs = MemFs::with(&[("a", "1\n"), ("b", "1\n"), ("gone", "x\n")]);
        let before = fs.snapshot();
        *fs.fail_write.borrow_mut() = Some("c".to_string());
        let p = patch(&[
            "--- a/a",
            "+++ b/a",
            "@@ -1 +1 @@",
            "-1",
            "+one", //
            "--- a/gone",
            "+++ /dev/null",
            "@@ -1 +0,0 @@",
            "-x", //
            "--- /dev/null",
            "+++ b/c",
            "@@ -0,0 +1 @@",
            "+new", //
            "--- a/b",
            "+++ b/b",
            "@@ -1 +1 @@",
            "-1",
            "+uno",
        ]);
        let problems = apply(&fs, &p, &Options::default()).unwrap_err();
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0].path, "c");
        assert_eq!(
            problems[0].message,
            "writing failed: I/O error: disk full. The files already written were put back."
        );
        assert_eq!(
            fs.snapshot(),
            before,
            "a, the removed file and the half-written one are as they were"
        );
        assert!(
            !fs.writes.borrow().contains(&"b".to_string()),
            "the file after the failure was never touched"
        );
    }

    #[test]
    fn a_failed_removal_and_a_rollback_that_fails_too_are_said() {
        let fs = MemFs::with(&[("a", "1\n"), ("gone", "x\n")]);
        *fs.fail_remove.borrow_mut() = Some("gone".to_string());
        let p = patch(&[
            "--- a/a",
            "+++ b/a",
            "@@ -1 +1 @@",
            "-1",
            "+one",
            "--- a/gone",
            "+++ /dev/null",
            "@@ -1 +0,0 @@",
            "-x",
        ]);
        let problems = apply(&fs, &p, &Options::default()).unwrap_err();
        assert_eq!(
            problems[0].message,
            "writing failed: I/O error: cannot remove. The files already written were put back."
        );
        assert_eq!(fs.text("a").unwrap(), "1\n");
        // Now the put-back of `a` fails as well, and the put-back of the half-written `b` (the
        // disk is still full).
        let fs = MemFs::with(&[("a", "1\n"), ("b", "1\n")]);
        let p = patch(&[
            "--- a/a",
            "+++ b/a",
            "@@ -1 +1 @@",
            "-1",
            "+one",
            "--- a/b",
            "+++ b/b",
            "@@ -1 +1 @@",
            "-1",
            "+uno",
        ]);
        *fs.fail_write.borrow_mut() = Some("b".to_string());
        let rolled = RefCell::new(0);
        struct FlakyBack<'a> {
            inner: &'a MemFs,
            rolled: &'a RefCell<i32>,
        }
        impl Files for FlakyBack<'_> {
            fn kind(&self, p: &str) -> Result<Option<EntryKind>> {
                self.inner.kind(p)
            }
            fn read(&self, p: &str) -> Result<Vec<u8>> {
                self.inner.read(p)
            }
            fn write(&self, p: &str, d: &[u8]) -> Result<()> {
                // The write that puts `a` back is the second write of `a`.
                if p == "a" && d == b"1\n" {
                    *self.rolled.borrow_mut() += 1;
                    return Err(Error::Io("still full".to_string()));
                }
                self.inner.write(p, d)
            }
            fn remove(&self, p: &str) -> Result<()> {
                self.inner.remove(p)
            }
        }
        let flaky = FlakyBack { inner: &fs, rolled: &rolled };
        let problems = apply(&flaky, &p, &Options::default()).unwrap_err();
        assert_eq!(*rolled.borrow(), 1);
        assert_eq!(problems[0].path, "b");
        assert_eq!(problems[0].message, "writing failed: I/O error: disk full. The files already written could not all be put back: b, a.");
    }

    #[test]
    fn describe_counts_in_the_singular_and_the_plural() {
        assert_eq!(plural(1, "file", "files"), "1 file");
        assert_eq!(plural(0, "file", "files"), "0 files");
        assert_eq!(plural(2, "line", "lines"), "2 lines");
        let r = Report {
            files: vec![
                FileReport {
                    path: "a".into(),
                    change: Change::Modify,
                    hunks: vec![HunkReport { index: 1, at: 5, offset: -1, removed: 2, added: 0 }],
                    lines_before: 9,
                    lines_after: 7,
                },
                FileReport {
                    path: "b".into(),
                    change: Change::Create,
                    hunks: vec![],
                    lines_before: 0,
                    lines_after: 1,
                },
            ],
        };
        assert_eq!(
            r.describe(true),
            "applied the patch: 2 files, 1 hunk.\na: modified (1 hunk, +0 -2 lines)\n  hunk 1 went in at line 5, 1 line earlier than its header says\nb: created (1 line)\n"
        );
    }

    #[test]
    fn find_looks_forward_first_and_honours_its_limits() {
        let img: Vec<Line> = ["x", "a", "x", "a", "x"]
            .iter()
            .map(|t| Line { text: (*t).to_string(), nl: true })
            .collect();
        let pre = [Line { text: "x".to_string(), nl: true }];
        let pre: Vec<&Line> = pre.iter().collect();
        assert_eq!(
            find(&img, &pre, 1, false, false, false),
            Some(2),
            "line 1 is `a`; 0 and 2 are one away, the later is first"
        );
        assert_eq!(find(&img, &pre, 3, false, false, false), Some(4));
        assert_eq!(find(&img, &pre, 2, false, false, false), Some(2));
        assert_eq!(
            find(&img, &pre, 99, false, false, false),
            Some(4),
            "an expected line past the end is clamped"
        );
        assert_eq!(find(&img, &pre, 2, true, false, false), Some(0));
        assert_eq!(find(&img, &pre, 2, false, true, false), Some(4));
        assert_eq!(
            find(&img, &pre, 2, true, true, false),
            None,
            "start and end are not the same place"
        );
        let one = [Line { text: "a".to_string(), nl: true }];
        let one: Vec<&Line> = one.iter().collect();
        assert_eq!(find(&img, &one, 0, true, false, false), None, "`a` is not the first line");
        assert_eq!(find(&img, &one, 0, false, true, false), None, "`a` is not the last line");
        assert_eq!(
            find(&img, &one, 4, false, false, false),
            Some(3),
            "the nearest of 1 and 3 to line 4"
        );
        let long: Vec<&Line> = img.iter().chain(img.iter()).collect();
        assert_eq!(find(&img, &long, 0, false, false, false), None);
        assert_eq!(
            find(&[], &[], 0, true, true, false),
            Some(0),
            "an empty hunk fits an empty file at its start and end"
        );
    }

    #[test]
    fn a_last_line_that_is_only_the_start_of_a_longer_line_is_found_as_git_finds_it_and_refused() {
        // `git apply` compares bytes: `tail` without a line break is the start of `tail end\n`
        // and of `tail\n`. The tool finds the place and says no.
        let hunk = [
            "--- a/f",
            "+++ b/f",
            "@@ -2,2 +2,2 @@",
            "-b",
            "+B",
            " tail",
            "\\ No newline at end of file",
        ];
        let fs = MemFs::with(&[("f", "a\nb\ntail end\n")]);
        let p = &refused(&fs, &hunk)[0];
        assert!(
            p.message.contains("its lines are at line 2, but its last line, `tail`, is marked as having no line break at its end, and is only the start of the file's line, `tail end`. `git apply` takes such a line for a part of the line; this tool matches whole lines only"),
            "{}",
            p.message
        );
        assert_eq!(fs.text("f").unwrap(), "a\nb\ntail end\n");
        let fs = MemFs::with(&[("f", "a\nb\ntail\n")]);
        let p = &refused(&fs, &hunk)[0];
        assert!(
            p.message.contains(
                "`tail`, is marked as having no line break at its end, but the file's line has one"
            ),
            "{}",
            p.message
        );
        // The exact line is applied.
        let fs = MemFs::with(&[("f", "a\nb\ntail")]);
        applied(&fs, &hunk);
        assert_eq!(fs.text("f").unwrap(), "a\nB\ntail");
    }

    #[test]
    fn an_expected_line_far_past_the_end_is_found_at_once() {
        // A header can say any line number; the search must not walk to it.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let fs = MemFs::with(&[("f", "a\nb\nc\nd\n")]);
            let p = patch(&["--- a/f", "+++ b/f", "@@ -2,3 +2,3 @@", " b", "-c", "+C", " d"]);
            let mut p2 = p.clone();
            p2.files[0].hunks[0].new_start = usize::MAX / 2;
            let r = apply(&fs, &p2, &Options::default()).map(|r| r.files[0].hunks[0].at);
            tx.send((r, fs.text("f"))).unwrap();
        });
        let (r, text) =
            rx.recv_timeout(std::time::Duration::from_secs(5)).expect("the search ended");
        assert_eq!(r.unwrap(), 2);
        assert_eq!(text.unwrap(), "a\nb\nC\nd\n");
    }

    #[test]
    fn with_zero_context_an_insertion_past_the_end_goes_at_the_end() {
        let fs = MemFs::with(&[("f", FIVE)]);
        let r = applied_zero(&fs, &["--- a/f", "+++ b/f", "@@ -99,0 +100 @@", "+x"]);
        assert_eq!(fs.text("f").unwrap(), "one\ntwo\nthree\nfour\nfive\nx\n");
        assert_eq!(r.files[0].hunks[0].at, 6);
        // Without it the same patch is refused (the header's line is not where it would go).
        let fs = MemFs::with(&[("f", FIVE)]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -99,0 +100 @@", "+x"])[0];
        assert!(
            p.message
                .contains("it would go at the end of the file, at line 6, and not at line 100"),
            "{}",
            p.message
        );
    }

    #[test]
    fn a_hunk_that_overlaps_the_one_before_by_a_single_line_is_refused() {
        let fs = MemFs::with(&[("f", "a\nb\nc\nd\ne\nf\ng\n")]);
        let before = fs.snapshot();
        let problems = refused(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -2,3 +2,3 @@",
                " b",
                "-c",
                "+C",
                " d", //
                "@@ -4,3 +4,3 @@",
                " d",
                "-e",
                "+E",
                " f",
            ],
        );
        assert_eq!(problems[0].hunk, Some(2));
        assert!(
            problems[0].message.contains("before the end of the hunk before it"),
            "{}",
            problems[0].message
        );
        assert_eq!(fs.snapshot(), before);
        // Hunks that touch without sharing a line are fine.
        applied(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -2,3 +2,3 @@",
                " b",
                "-c",
                "+C",
                " d",
                "@@ -5,3 +5,3 @@",
                " e",
                "-f",
                "+F",
                " g",
            ],
        );
        assert_eq!(fs.text("f").unwrap(), "a\nb\nC\nd\ne\nF\ng\n");
    }

    #[test]
    fn at_the_end_of_the_file_a_last_line_without_a_line_break_has_to_be_the_whole_line() {
        // The hunk has no context after it, so it is held to the end; there `tail` is not
        // `tail end`, and the message is the plain one, not the one about part of a line.
        let fs = MemFs::with(&[("f", "a\nb\ntail end")]);
        let p = &refused(
            &fs,
            &[
                "--- a/f",
                "+++ b/f",
                "@@ -3 +3 @@",
                "-tail",
                "\\ No newline at end of file",
                "+TAIL",
                "\\ No newline at end of file",
            ],
        )[0];
        assert!(p.message.contains("its lines are not in the file"), "{}", p.message);
        assert!(!p.message.contains("only the start of"), "{}", p.message);
    }

    #[test]
    fn the_nearest_place_in_a_message_is_the_one_nearest_the_header() {
        // `x` is at lines 1, 3 and 5, and the hunk wants `x` and then `z`; the header says 5.
        let fs = MemFs::with(&[("f", "x\na\nx\nb\nx\nc\n")]);
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -5,2 +5,2 @@", " x", "-z", "+y"])[0];
        assert!(
            p.message.contains("The nearest place is line 5: its first 1 of 2 lines agree"),
            "{}",
            p.message
        );
        let p = &refused(&fs, &["--- a/f", "+++ b/f", "@@ -3,2 +3,2 @@", " x", "-z", "+y"])[0];
        assert!(
            p.message.contains("The nearest place is line 3: its first 1 of 2 lines agree"),
            "{}",
            p.message
        );
    }

    #[test]
    fn same_but_space_is_true_only_for_texts_that_differ_in_spaces() {
        assert!(same_but_space("a b", "ab\t"));
        assert!(same_but_space("x\r", "x"));
        assert!(!same_but_space("a", "a"));
        assert!(!same_but_space("a", "b"));
        assert!(!same_but_space("a b", "a c"));
    }
}
