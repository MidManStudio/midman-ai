// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "builtin.rs"
// ============================================================================
//! The tools every agent here has: a shell, and files.

use crate::json::Value;
use crate::registry::Registry;
use crate::schema::{Args, Kind, Param, Schema};
use crate::tool::{Env, Tool, ToolResult, ToolSpec};
use midman_foundation::Result;
use midman_sandbox::{EntryKind, Finish, Outcome, Spec, Stream};

/// The longest command `shell` takes.
pub const MAX_COMMAND_BYTES: usize = 16 * 1024;
/// The longest path a file tool takes.
pub const MAX_PATH_BYTES: usize = 4096;
/// The largest file `read_file` and `replace_in_file` open, and the most `write_file` writes.
pub const MAX_FILE_BYTES: usize = 1024 * 1024;
/// The most entries `list_dir` shows.
pub const MAX_LIST_ENTRIES: usize = 500;
/// The most lines `read_file` shows at once.
pub const MAX_READ_LINES: i64 = 2000;
/// The longest `old` or `new` text of `replace_in_file`.
pub const MAX_EDIT_BYTES: usize = 64 * 1024;

/// Adds the six tools to a registry.
///
/// # Errors
///
/// Returns an error if a tool of one of the names is registered already.
pub fn register_builtin(registry: &mut Registry) -> Result<()> {
    registry.register(Box::new(ShellTool::new()))?;
    registry.register(Box::new(ReadFile::new()))?;
    registry.register(Box::new(WriteFile::new()))?;
    registry.register(Box::new(ListDir::new()))?;
    registry.register(Box::new(ReplaceInFile::new()))?;
    registry.register(Box::new(crate::patch::ApplyPatch::new()))?;
    Ok(())
}

/// A required argument that the schema guarantees; if it is missing anyway (a tool whose
/// schema and code disagree), a result that says so rather than a panic.
pub(crate) fn need<'a>(args: &'a Args, name: &str) -> std::result::Result<&'a str, ToolResult> {
    args.string(name).ok_or_else(|| {
        ToolResult::invalid(format!("internal error: the parameter `{name}` is missing"))
    })
}

/// What a signal number is, for the few that a limit or a crash causes.
fn signal_name(signal: i32) -> &'static str {
    match signal {
        6 => " (SIGABRT: the program aborted)",
        9 => " (SIGKILL)",
        11 => " (SIGSEGV: a crash)",
        15 => " (SIGTERM)",
        24 => " (SIGXCPU: the CPU time limit)",
        25 => " (SIGXFSZ: the file size limit)",
        _ => "",
    }
}

/// Standard output and standard error as sections, or a note that there was none.
fn output_sections(outcome: &Outcome) -> String {
    let (out, err) = (outcome.stdout_text(), outcome.stderr_text());
    if out.is_empty() && err.is_empty() {
        return "(no output)".to_string();
    }
    let mut parts = Vec::new();
    for (title, text) in [("stdout", out), ("stderr", err)] {
        if !text.is_empty() {
            let end = if text.ends_with('\n') { "" } else { "\n" };
            parts.push(format!("--- {title} ---\n{text}{end}"));
        }
    }
    parts.join("")
}

/// A command's outcome as the tool result a model reads.
pub(crate) fn shell_result(
    outcome: &Outcome,
    wall_seconds: u64,
    output_limit: usize,
) -> ToolResult {
    let body = output_sections(outcome);
    match &outcome.finish {
        Finish::Exited(code) => {
            let hint = if (129..=192).contains(code) {
                format!("(an exit status over 128 usually means the command was ended by signal {}{})\n", code - 128, signal_name(code - 128))
            } else {
                String::new()
            };
            ToolResult { exit_status: Some(*code), ..ToolResult::ok(format!("exit status: {code}\n{hint}{body}")) }
        }
        Finish::Signaled(signal) => ToolResult::failed(format!("The command was ended by signal {signal}{}.\n{body}", signal_name(*signal))),
        Finish::TimedOut => ToolResult::timed_out(format!("The command ran longer than the limit of {wall_seconds} seconds and was stopped.\n{body}")),
        Finish::OutputLimit(stream) => {
            let which = if *stream == Stream::Stdout { "standard output" } else { "standard error" };
            ToolResult::failed(format!("The command wrote more than {output_limit} bytes to {which} and was stopped.\n{body}"))
        }
        Finish::Denied(reason) => ToolResult::denied(format!("The command was refused: {reason}")),
    }
}

/// Runs a shell command in the workspace.
pub struct ShellTool {
    spec: ToolSpec,
}

impl ShellTool {
    /// The tool.
    pub fn new() -> ShellTool {
        let schema = Schema::new(vec![
            Param::required(
                "command",
                "The command line, as the shell reads it.",
                Kind::non_empty_string(MAX_COMMAND_BYTES),
            ),
            Param::optional(
                "shell",
                "Which shell runs it.",
                Kind::one_of(&["bash", "sh"]),
                Some(Value::String("bash".to_string())),
            ),
        ])
        .expect("the schema of `shell` is valid");
        let description = "Run a shell command in the workspace directory and get its exit status, standard output and standard error. \
                           Every call starts a new shell: files stay between calls, but variables and the working directory do not. \
                           The command has time and output limits, and may have no network.";
        ShellTool {
            spec: ToolSpec::new("shell", description, schema).expect("the name `shell` is valid"),
        }
    }
}

impl Default for ShellTool {
    fn default() -> ShellTool {
        ShellTool::new()
    }
}

impl Tool for ShellTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let command = match need(args, "command") {
            Ok(c) => c,
            Err(result) => return result,
        };
        let shell = args.string("shell").unwrap_or("bash");
        // The command is one argument of `-c`: nothing here puts it in a script of ours.
        let spec = Spec::new(shell, &["-c", command]);
        match env.sandbox.run_in(&spec, env.workspace) {
            Ok(outcome) => shell_result(
                &outcome,
                env.sandbox.limits().wall_time.as_secs(),
                env.sandbox.limits().max_output_bytes,
            ),
            Err(e) => ToolResult::failed(format!("The command could not be run: {e}")),
        }
    }
}

/// Reads a file of the workspace, with line numbers.
pub struct ReadFile {
    spec: ToolSpec,
}

impl ReadFile {
    /// The tool.
    pub fn new() -> ReadFile {
        let schema = Schema::new(vec![
            Param::required(
                "path",
                "The file, relative to the workspace.",
                Kind::non_empty_string(MAX_PATH_BYTES),
            ),
            Param::optional(
                "start_line",
                "The first line to show, counting from 1.",
                Kind::integer(1, 10_000_000),
                Some(Value::Int(1)),
            ),
            Param::optional(
                "max_lines",
                "How many lines to show at most.",
                Kind::integer(1, MAX_READ_LINES),
                Some(Value::Int(200)),
            ),
        ])
        .expect("the schema of `read_file` is valid");
        let description = "Read a text file of the workspace. The lines are shown with their numbers; a long file is read in parts with start_line and max_lines.";
        ReadFile {
            spec: ToolSpec::new("read_file", description, schema)
                .expect("the name `read_file` is valid"),
        }
    }
}

impl Default for ReadFile {
    fn default() -> ReadFile {
        ReadFile::new()
    }
}

impl Tool for ReadFile {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let path = match need(args, "path") {
            Ok(p) => p,
            Err(result) => return result,
        };
        let start = args.integer("start_line").unwrap_or(1).max(1) as usize;
        let max = args.integer("max_lines").unwrap_or(200).max(1) as usize;
        let bytes = match env.workspace.read_file(path, MAX_FILE_BYTES) {
            Ok(bytes) => bytes,
            Err(e) => return ToolResult::failed(e.to_string()),
        };
        let not_utf8 = std::str::from_utf8(&bytes).is_err();
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let total = lines.len();
        if total == 0 {
            return ToolResult::ok(format!("{path}: empty file"));
        }
        if start > total {
            return ToolResult::failed(format!(
                "{path} has {total} lines; start_line {start} is past the end."
            ));
        }
        let end = (start - 1 + max).min(total);
        let note = if not_utf8 {
            " (it has bytes that are not valid UTF-8, shown as \u{FFFD})"
        } else {
            ""
        };
        let mut out = format!("{path}: lines {start} to {end} of {total}{note}\n");
        for (i, line) in lines[start - 1..end].iter().enumerate() {
            out.push_str(&format!("{}\t{line}\n", start + i));
        }
        if end < total {
            out.push_str(&format!("[{} more lines: use start_line={}]\n", total - end, end + 1));
        }
        ToolResult::ok(out)
    }
}

/// Writes a file of the workspace.
pub struct WriteFile {
    spec: ToolSpec,
}

impl WriteFile {
    /// The tool.
    pub fn new() -> WriteFile {
        let schema = Schema::new(vec![
            Param::required(
                "path",
                "The file, relative to the workspace. Directories are made as needed.",
                Kind::non_empty_string(MAX_PATH_BYTES),
            ),
            Param::required(
                "content",
                "The whole new contents of the file.",
                Kind::string(MAX_FILE_BYTES),
            ),
        ])
        .expect("the schema of `write_file` is valid");
        let description = "Write a file in the workspace, replacing it if it is there. To change part of a file, use replace_in_file.";
        WriteFile {
            spec: ToolSpec::new("write_file", description, schema)
                .expect("the name `write_file` is valid"),
        }
    }
}

impl Default for WriteFile {
    fn default() -> WriteFile {
        WriteFile::new()
    }
}

impl Tool for WriteFile {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let (path, content) = match (need(args, "path"), need(args, "content")) {
            (Ok(p), Ok(c)) => (p, c),
            (Err(result), _) | (_, Err(result)) => return result,
        };
        let verb = match env.workspace.kind(path) {
            Ok(Some(EntryKind::File)) => "replaced",
            Ok(None) => "created",
            Ok(Some(_)) => "wrote",
            Err(e) => return ToolResult::failed(e.to_string()),
        };
        match env.workspace.write_file(path, content.as_bytes()) {
            Ok(()) => ToolResult::ok(format!("{verb} {path} ({} bytes)", content.len())),
            Err(e) => ToolResult::failed(e.to_string()),
        }
    }
}

/// Lists a directory of the workspace.
pub struct ListDir {
    spec: ToolSpec,
}

impl ListDir {
    /// The tool.
    pub fn new() -> ListDir {
        let schema = Schema::new(vec![Param::optional(
            "path",
            "The directory, relative to the workspace.",
            Kind::string(MAX_PATH_BYTES),
            Some(Value::String(".".to_string())),
        )])
        .expect("the schema of `list_dir` is valid");
        let description = "List the entries of a directory of the workspace, sorted by name, with their kinds and the sizes of files.";
        ListDir {
            spec: ToolSpec::new("list_dir", description, schema)
                .expect("the name `list_dir` is valid"),
        }
    }
}

impl Default for ListDir {
    fn default() -> ListDir {
        ListDir::new()
    }
}

impl Tool for ListDir {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let path = args.string("path").unwrap_or(".");
        let (entries, more) = match env.workspace.list(path, MAX_LIST_ENTRIES) {
            Ok(listing) => listing,
            Err(e) => return ToolResult::failed(e.to_string()),
        };
        if entries.is_empty() {
            return ToolResult::ok(format!("{path}: empty directory"));
        }
        let mut out = format!(
            "{path}: {} entries{}\n",
            entries.len(),
            if more {
                format!(" shown, there are more (the limit is {MAX_LIST_ENTRIES})")
            } else {
                String::new()
            }
        );
        for entry in &entries {
            match entry.kind {
                EntryKind::File => {
                    out.push_str(&format!("file  {}  ({} bytes)\n", entry.name, entry.size))
                }
                EntryKind::Dir => out.push_str(&format!("dir   {}/\n", entry.name)),
                EntryKind::Link => out.push_str(&format!("link  {}\n", entry.name)),
                EntryKind::Other => out.push_str(&format!("other {}\n", entry.name)),
            }
        }
        ToolResult::ok(out)
    }
}

/// Replaces one exact piece of text in a file.
pub struct ReplaceInFile {
    spec: ToolSpec,
}

impl ReplaceInFile {
    /// The tool.
    pub fn new() -> ReplaceInFile {
        let schema = Schema::new(vec![
            Param::required("path", "The file, relative to the workspace.", Kind::non_empty_string(MAX_PATH_BYTES)),
            Param::required("old", "The text to replace, exactly as it is in the file, spaces and line breaks included. It must occur once.", Kind::non_empty_string(MAX_EDIT_BYTES)),
            Param::required("new", "The text to put in its place; empty to delete.", Kind::string(MAX_EDIT_BYTES)),
        ])
        .expect("the schema of `replace_in_file` is valid");
        let description = "Change part of a text file: replace one piece of text, which must be in the file exactly once, with another. \
                           If it is not found or is found more than once, nothing is changed and the reply says which.";
        ReplaceInFile {
            spec: ToolSpec::new("replace_in_file", description, schema)
                .expect("the name `replace_in_file` is valid"),
        }
    }
}

impl Default for ReplaceInFile {
    fn default() -> ReplaceInFile {
        ReplaceInFile::new()
    }
}

impl Tool for ReplaceInFile {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let (path, old, new) = match (need(args, "path"), need(args, "old"), need(args, "new")) {
            (Ok(p), Ok(o), Ok(n)) => (p, o, n),
            (Err(result), _, _) | (_, Err(result), _) | (_, _, Err(result)) => return result,
        };
        if old == new {
            return ToolResult::failed("`old` and `new` are the same, so nothing would change.");
        }
        let bytes = match env.workspace.read_file(path, MAX_FILE_BYTES) {
            Ok(bytes) => bytes,
            Err(e) => return ToolResult::failed(e.to_string()),
        };
        let Ok(text) = String::from_utf8(bytes) else {
            return ToolResult::failed(format!(
                "{path} is not valid UTF-8 text, so it is not edited."
            ));
        };
        let count = text.matches(old).count();
        if count == 0 {
            return ToolResult::failed(format!("`old` was not found in {path}. It must match the file exactly, including spaces and line breaks. Nothing was changed."));
        }
        if count > 1 {
            return ToolResult::failed(format!("`old` occurs {count} times in {path}; include more of the text around it so that it matches once. Nothing was changed."));
        }
        let at = text.find(old).unwrap_or(0);
        let line = text[..at].matches('\n').count() + 1;
        let changed = text.replacen(old, new, 1);
        match env.workspace.write_file(path, changed.as_bytes()) {
            Ok(()) => ToolResult::ok(format!("replaced 1 occurrence in {path} at line {line}")),
            Err(e) => ToolResult::failed(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_sandbox::Outcome;
    use std::time::Duration;

    fn outcome(finish: Finish, stdout: &str, stderr: &str) -> Outcome {
        Outcome {
            finish,
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
            wall: Duration::ZERO,
            events: Vec::new(),
        }
    }

    #[test]
    fn the_signals_that_a_limit_or_a_crash_causes_have_names() {
        for (signal, name) in [
            (6, "SIGABRT"),
            (9, "SIGKILL"),
            (11, "SIGSEGV"),
            (15, "SIGTERM"),
            (24, "SIGXCPU"),
            (25, "SIGXFSZ"),
        ] {
            assert!(signal_name(signal).contains(name), "{signal}");
        }
        assert_eq!(signal_name(24), " (SIGXCPU: the CPU time limit)");
        assert_eq!(signal_name(25), " (SIGXFSZ: the file size limit)");
        assert_eq!(signal_name(1), "");
        assert_eq!(signal_name(0), "");
    }

    #[test]
    fn output_is_shown_by_stream_with_a_newline_added_only_where_missing() {
        assert_eq!(output_sections(&outcome(Finish::Exited(0), "", "")), "(no output)");
        assert_eq!(output_sections(&outcome(Finish::Exited(0), "a\n", "")), "--- stdout ---\na\n");
        assert_eq!(output_sections(&outcome(Finish::Exited(0), "a", "")), "--- stdout ---\na\n");
        assert_eq!(output_sections(&outcome(Finish::Exited(0), "", "e")), "--- stderr ---\ne\n");
        assert_eq!(
            output_sections(&outcome(Finish::Exited(0), "a", "e\n")),
            "--- stdout ---\na\n--- stderr ---\ne\n"
        );
    }

    #[test]
    fn each_way_a_command_can_end_has_its_status_and_words() {
        let ok = shell_result(&outcome(Finish::Exited(0), "x\n", ""), 10, 1000);
        assert_eq!((ok.status, ok.exit_status), (crate::tool::Status::Ok, Some(0)));
        assert_eq!(ok.text, "exit status: 0\n--- stdout ---\nx\n");
        let failed = shell_result(&outcome(Finish::Exited(2), "", "bad\n"), 10, 1000);
        assert_eq!((failed.status, failed.exit_status), (crate::tool::Status::Ok, Some(2)));
        let hinted = shell_result(&outcome(Finish::Exited(152), "", ""), 10, 1000);
        assert!(hinted.text.contains("signal 24 (SIGXCPU: the CPU time limit)"), "{}", hinted.text);
        let signaled = shell_result(&outcome(Finish::Signaled(25), "part", ""), 10, 1000);
        assert_eq!((signaled.status, signaled.exit_status), (crate::tool::Status::Failed, None));
        assert!(
            signaled
                .text
                .starts_with("The command was ended by signal 25 (SIGXFSZ: the file size limit)."),
            "{}",
            signaled.text
        );
        assert!(signaled.text.contains("part"));
        let timed = shell_result(&outcome(Finish::TimedOut, "so far\n", ""), 7, 1000);
        assert_eq!((timed.status, timed.exit_status), (crate::tool::Status::TimedOut, None));
        assert!(
            timed
                .text
                .starts_with("The command ran longer than the limit of 7 seconds and was stopped.")
                && timed.text.contains("so far")
        );
        let flood = shell_result(&outcome(Finish::OutputLimit(Stream::Stderr), "", "x"), 7, 1234);
        assert_eq!(flood.status, crate::tool::Status::Failed);
        assert!(flood.text.contains("more than 1234 bytes to standard error"), "{}", flood.text);
        let out_flood =
            shell_result(&outcome(Finish::OutputLimit(Stream::Stdout), "x", ""), 7, 1234);
        assert!(out_flood.text.contains("to standard output"));
        let denied = shell_result(&outcome(Finish::Denied("no".into()), "", ""), 7, 1234);
        assert_eq!(denied.status, crate::tool::Status::Denied);
        assert_eq!(denied.text, "The command was refused: no");
    }
}
