// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "registry.rs"
// ============================================================================
//! The set of tools of an agent, and what happens to a call from the text of it to the result.

use crate::json::{parse, Value};
use crate::tool::{Env, Status, Tool, ToolResult, ToolSpec};
use midman_foundation::{Error, Result};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

/// The least a result may be cut to; a smaller limit is raised to it. Room for the head, the
/// tail and the line that says how much is between them.
pub const MIN_RESULT_BYTES: usize = 128;

/// What the line between the head and the tail of a cut text takes at most.
const MARKER_RESERVE: usize = 48;

/// What the registry recorded about one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallRecord {
    /// The name of the tool as the call gave it (`(unreadable)` if the call had none).
    pub tool: String,
    /// How it ended.
    pub status: Status,
    /// How long it took, arguments checked and result cut included.
    pub elapsed: Duration,
    /// Whether the text was cut to the limit.
    pub truncated: bool,
    /// The size of the text that was returned.
    pub result_bytes: usize,
}

/// The tools an agent may call, and a record of the calls.
pub struct Registry {
    tools: Vec<Box<dyn Tool>>,
    max_result_bytes: usize,
    records: Vec<CallRecord>,
}

/// The largest `i` not past `index` that is on a character boundary of `text`.
fn floor_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// The smallest `i` not before `index` that is on a character boundary of `text`.
fn ceil_boundary(text: &str, mut index: usize) -> usize {
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index.min(text.len())
}

/// `text` if it is at most `max` bytes. Otherwise the first two thirds and the last third of
/// what fits, with a line between them that says how many bytes are left out, and `true`: the
/// end of a compiler's output or a test run is where the answer is, so the tail is kept.
/// The result is at most `max` bytes, and never cuts a character.
pub fn truncate_middle(text: &str, max: usize) -> (String, bool) {
    if text.len() <= max {
        return (text.to_string(), false);
    }
    if max < MIN_RESULT_BYTES {
        return (text[..floor_boundary(text, max)].to_string(), true);
    }
    let budget = max - MARKER_RESERVE;
    let head_len = budget * 2 / 3;
    let tail_len = budget - head_len;
    let head_end = floor_boundary(text, head_len);
    let tail_start = ceil_boundary(text, text.len() - tail_len);
    let omitted = tail_start - head_end;
    (
        format!(
            "{}\n[... {omitted} bytes omitted ...]\n{}",
            &text[..head_end],
            &text[tail_start..]
        ),
        true,
    )
}

impl Registry {
    /// An empty registry that cuts results to `max_result_bytes` (at least
    /// [`MIN_RESULT_BYTES`]).
    pub fn new(max_result_bytes: usize) -> Registry {
        Registry {
            tools: Vec::new(),
            max_result_bytes: max_result_bytes.max(MIN_RESULT_BYTES),
            records: Vec::new(),
        }
    }

    /// Adds a tool.
    ///
    /// # Errors
    ///
    /// Returns an error if a tool of that name is there already.
    pub fn register(&mut self, tool: Box<dyn Tool>) -> Result<()> {
        let name = tool.spec().name().to_string();
        if self.find(&name).is_some() {
            return Err(Error::invalid(format!("a tool called `{name}` is registered already")));
        }
        self.tools.push(tool);
        Ok(())
    }

    fn find(&self, name: &str) -> Option<&dyn Tool> {
        self.tools.iter().map(|t| &**t).find(|t| t.spec().name() == name)
    }

    /// The names of the tools, in the order they were added.
    pub fn names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.spec().name()).collect()
    }

    /// The specs of the tools, in the order they were added.
    pub fn specs(&self) -> Vec<&ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    /// How the tools are shown to a model: how to call one, then each tool with what it does and
    /// what it takes.
    pub fn prompt_text(&self) -> String {
        let mut out = String::from(
            "You can call tools. To call one, write a JSON object with the name of the tool and its arguments:\n\
             {\"tool\": \"<name>\", \"arguments\": {\"<parameter>\": <value>}}\n\n",
        );
        for spec in self.specs() {
            out.push_str(&format!(
                "### {}\n{}\nParameters:\n{}\n\n",
                spec.name(),
                spec.description(),
                spec.schema().describe()
            ));
        }
        out
    }

    /// What was recorded about each call so far, in order.
    pub fn records(&self) -> &[CallRecord] {
        &self.records
    }

    fn finish(&mut self, name: &str, result: ToolResult, started: Instant) -> ToolResult {
        let (text, truncated) = truncate_middle(&result.text, self.max_result_bytes);
        self.records.push(CallRecord {
            tool: name.to_string(),
            status: result.status,
            elapsed: started.elapsed(),
            truncated,
            result_bytes: text.len(),
        });
        ToolResult { text, ..result }
    }

    /// Calls a tool by name with arguments already parsed. Checks them against its schema,
    /// calls it (a panic in the tool is a [`Status::Failed`] result, not a crash of the
    /// agent), cuts the text to the limit and records the call.
    pub fn dispatch(&mut self, env: &Env<'_>, name: &str, arguments: &Value) -> ToolResult {
        let started = Instant::now();
        let Some(tool) = self.find(name) else {
            let known = self.names().join(", ");
            let text = if known.is_empty() {
                format!("There is no tool called `{name}`: no tools are available.")
            } else {
                format!("There is no tool called `{name}`. The tools are: {known}.")
            };
            return self.finish(name, ToolResult::unknown(text), started);
        };
        let args = match tool.spec().schema().validate(arguments) {
            Ok(args) => args,
            Err(problems) => {
                let list: Vec<String> = problems.iter().map(|p| format!("- {p}")).collect();
                let text = format!(
                    "Invalid arguments for `{name}`:\n{}\nThe parameters are:\n{}",
                    list.join("\n"),
                    tool.spec().schema().describe()
                );
                return self.finish(name, ToolResult::invalid(text), started);
            }
        };
        let result = match catch_unwind(AssertUnwindSafe(|| tool.call(&args, env))) {
            Ok(result) => result,
            Err(panic) => {
                let said = panic
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "no message".to_string());
                ToolResult::failed(format!("The tool `{name}` crashed: {said}"))
            }
        };
        self.finish(name, result, started)
    }

    /// Calls a tool from the text of a call: `{"tool": "name", "arguments": {...}}`. `arguments`
    /// may be left out for a tool that takes none; nothing else may be in the object.
    pub fn dispatch_text(&mut self, env: &Env<'_>, call: &str) -> ToolResult {
        let started = Instant::now();
        let shape = "A call looks like {\"tool\": \"<name>\", \"arguments\": {...}}.";
        let value = match parse(call) {
            Ok(value) => value,
            Err(e) => {
                return self.finish(
                    "(unreadable)",
                    ToolResult::invalid(format!("The call is not valid JSON: {e}. {shape}")),
                    started,
                )
            }
        };
        let Value::Object(members) = &value else {
            return self.finish(
                "(unreadable)",
                ToolResult::invalid(format!(
                    "The call must be a JSON object, not {}. {shape}",
                    value.type_name()
                )),
                started,
            );
        };
        let Some(Value::String(name)) = value.get("tool") else {
            return self.finish(
                "(unreadable)",
                ToolResult::invalid(format!("The call has no `tool` that is a string. {shape}")),
                started,
            );
        };
        if let Some((extra, _)) = members.iter().find(|(k, _)| k != "tool" && k != "arguments") {
            let text =
                format!("The call has a member `{extra}` that is not part of a call. {shape}");
            return self.finish(name, ToolResult::invalid(text), started);
        }
        let empty = Value::Object(Vec::new());
        let arguments = value.get("arguments").unwrap_or(&empty);
        self.dispatch(env, name, arguments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Value;
    use crate::schema::{Args, Kind, Param, Schema};
    use midman_sandbox::{Backend, Limits, Network, Policy, Sandbox, Workspace};

    struct Echo {
        spec: ToolSpec,
    }

    impl Echo {
        fn boxed(name: &str) -> Box<dyn Tool> {
            let schema = Schema::new(vec![
                Param::required("text", "what to say", Kind::string(10_000)),
                Param::optional("times", "how often", Kind::integer(1, 5), Some(Value::Int(1))),
            ])
            .unwrap();
            Box::new(Echo { spec: ToolSpec::new(name, "Says text back.", schema).unwrap() })
        }
    }

    impl Tool for Echo {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn call(&self, args: &Args, _env: &Env<'_>) -> ToolResult {
            let text = args.string("text").unwrap_or_default();
            let times = args.integer("times").unwrap_or(1) as usize;
            ToolResult::ok(text.repeat(times))
        }
    }

    struct Crash {
        spec: ToolSpec,
        message: Option<&'static str>,
    }

    impl Tool for Crash {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn call(&self, _args: &Args, _env: &Env<'_>) -> ToolResult {
            match self.message {
                Some(m) => panic!("{}", m),
                None => std::panic::panic_any(42u8),
            }
        }
    }

    fn crash(name: &str, message: Option<&'static str>) -> Box<dyn Tool> {
        Box::new(Crash {
            spec: ToolSpec::new(name, "Always crashes.", Schema::new(vec![]).unwrap()).unwrap(),
            message,
        })
    }

    struct Fixture {
        sandbox: Sandbox,
        workspace: Workspace,
    }

    fn fixture() -> Fixture {
        let mut policy = Policy::new(&["true"]);
        policy.network = Network::Allowed;
        let sandbox = Sandbox::new(policy, Limits::default(), Backend::Plain).unwrap();
        Fixture { sandbox, workspace: Workspace::create(std::env::temp_dir()).unwrap() }
    }

    fn registry() -> Registry {
        let mut r = Registry::new(10_000);
        r.register(Echo::boxed("echo")).unwrap();
        r
    }

    #[test]
    fn a_registered_tool_is_called_with_checked_arguments_and_defaults() {
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = registry();
        let out = r.dispatch_text(&env, r#"{"tool":"echo","arguments":{"text":"ab"}}"#);
        assert_eq!((out.status, out.text.as_str(), out.exit_status), (Status::Ok, "ab", None));
        let out = r.dispatch_text(&env, r#"{"tool":"echo","arguments":{"text":"ab","times":3}}"#);
        assert_eq!(out.text, "ababab");
        let out = r.dispatch(
            &env,
            "echo",
            &Value::Object(vec![("text".into(), Value::String("z".into()))]),
        );
        assert!(out.is_ok());
    }

    #[test]
    fn a_call_is_found_by_exact_name_and_an_unknown_name_lists_the_tools() {
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = registry();
        r.register(Echo::boxed("echo2")).unwrap();
        let out = r.dispatch_text(&env, r#"{"tool":"ech","arguments":{}}"#);
        assert_eq!(out.status, Status::UnknownTool);
        assert!(out.text.contains("`ech`") && out.text.contains("echo, echo2"), "{}", out.text);
        assert_eq!(r.dispatch_text(&env, r#"{"tool":"ECHO"}"#).status, Status::UnknownTool);
        let none = Registry::new(1000).dispatch(&env, "x", &Value::Null);
        assert!(none.text.contains("no tools are available"), "{}", none.text);
    }

    #[test]
    fn invalid_arguments_say_every_problem_and_the_parameters() {
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = registry();
        let out = r.dispatch_text(&env, r#"{"tool":"echo","arguments":{"times":9,"typo":1}}"#);
        assert_eq!(out.status, Status::InvalidArguments);
        for needle in [
            "Invalid arguments for `echo`",
            "`text`: is required",
            "`times`: 9 is outside the range 1 to 5",
            "`typo`: is not a parameter",
            "The parameters are:",
            "- text (string",
        ] {
            assert!(out.text.contains(needle), "missing {needle:?} in:\n{}", out.text);
        }
        // Arguments left out are the empty object: a required parameter is then missing.
        assert_eq!(r.dispatch_text(&env, r#"{"tool":"echo"}"#).status, Status::InvalidArguments);
    }

    #[test]
    fn a_call_that_is_not_a_call_is_told_what_a_call_looks_like() {
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = registry();
        for (text, needle) in [
            ("not json", "not valid JSON"),
            ("", "not valid JSON"),
            ("[1]", "must be a JSON object, not array"),
            ("\"echo\"", "not string"),
            (r#"{"arguments":{}}"#, "no `tool`"),
            (r#"{"tool":5}"#, "no `tool`"),
            (r#"{"tool":"echo","arguments":{"text":"x"},"extra":1}"#, "`extra`"),
            (r#"{"tool":"echo","name":"x"}"#, "`name`"),
            (r#"{"tool":"echo","tool":"echo"}"#, "twice"),
        ] {
            let out = r.dispatch_text(&env, text);
            assert_eq!(out.status, Status::InvalidArguments, "{text:?}");
            assert!(out.text.contains(needle), "{text:?}: {}", out.text);
            assert!(
                out.text.contains("{\"tool\": \"<name>\"")
                    || needle == "twice"
                    || needle == "not valid JSON",
                "{text:?}: {}",
                out.text
            );
        }
        // Calls whose tool could be read are recorded under its name, the others as unreadable.
        let recorded: Vec<&str> = r.records().iter().map(|c| c.tool.as_str()).collect();
        assert_eq!(
            recorded,
            vec![
                "(unreadable)",
                "(unreadable)",
                "(unreadable)",
                "(unreadable)",
                "(unreadable)",
                "(unreadable)",
                "echo",
                "echo",
                "(unreadable)"
            ]
        );
    }

    #[test]
    fn a_tool_that_panics_does_not_take_the_agent_down() {
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = registry();
        r.register(crash("boom", Some("it broke"))).unwrap();
        r.register(crash("mute", None)).unwrap();
        let out = r.dispatch_text(&env, r#"{"tool":"boom"}"#);
        assert_eq!(out.status, Status::Failed);
        assert_eq!(out.text, "The tool `boom` crashed: it broke");
        let out = r.dispatch_text(&env, r#"{"tool":"mute"}"#);
        assert_eq!(out.text, "The tool `mute` crashed: no message");
        // And the registry still works.
        assert!(r.dispatch_text(&env, r#"{"tool":"echo","arguments":{"text":"still"}}"#).is_ok());
    }

    #[test]
    fn a_name_can_be_registered_once() {
        let mut r = registry();
        let err = r.register(Echo::boxed("echo")).unwrap_err().to_string();
        assert!(err.contains("`echo` is registered already"), "{err}");
        assert_eq!(r.names(), vec!["echo"]);
        assert_eq!(r.specs().len(), 1);
    }

    #[test]
    fn long_results_are_cut_in_the_middle_and_the_call_is_recorded() {
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = Registry::new(300);
        r.register(Echo::boxed("echo")).unwrap();
        let text = format!("HEAD{}TAIL", "x".repeat(5000));
        let call = format!(r#"{{"tool":"echo","arguments":{{"text":"{text}"}}}}"#);
        let out = r.dispatch_text(&env, &call);
        assert!(out.is_ok() && out.text.len() <= 300, "{}", out.text.len());
        assert!(
            out.text.starts_with("HEAD")
                && out.text.ends_with("TAIL")
                && out.text.contains("bytes omitted")
        );
        let rec = &r.records()[0];
        assert!(
            rec.truncated
                && rec.result_bytes == out.text.len()
                && rec.status == Status::Ok
                && rec.tool == "echo"
        );
        r.dispatch_text(&env, r#"{"tool":"echo","arguments":{"text":"short"}}"#);
        assert!(!r.records()[1].truncated);
        assert_eq!(r.records().len(), 2);
    }

    #[test]
    fn the_prompt_shows_how_to_call_and_every_tool() {
        let mut r = registry();
        r.register(crash("boom", None)).unwrap();
        let text = r.prompt_text();
        assert!(text.starts_with("You can call tools."));
        assert!(text.contains("{\"tool\": \"<name>\", \"arguments\""));
        assert!(text.contains("### echo\nSays text back.\nParameters:\n- text (string, at most 10000 bytes, required): what to say"));
        assert!(text.contains("### boom\nAlways crashes.\nParameters:\n(no parameters)"));
        assert!(text.find("### echo").unwrap() < text.find("### boom").unwrap());
    }

    #[test]
    fn truncation_keeps_head_and_tail_within_the_limit_on_character_boundaries() {
        assert_eq!(truncate_middle("short", 100), ("short".to_string(), false));
        assert_eq!(truncate_middle("exactly", 7), ("exactly".to_string(), false));
        for max in [128usize, 129, 200, 1000] {
            for text in [
                "a".repeat(5000),
                "é".repeat(5000),
                "€".repeat(3000),
                "\u{1F980}".repeat(2000),
                format!("{}€{}", "a".repeat(2999), "b".repeat(3000)),
            ] {
                let (cut, truncated) = truncate_middle(&text, max);
                assert!(truncated);
                assert!(cut.len() <= max, "{} bytes for a limit of {max}", cut.len());
                assert!(cut.contains("bytes omitted"));
                // A valid string (the slice would have panicked otherwise) that begins and ends as the text does.
                let first = text.chars().next().unwrap();
                let last = text.chars().last().unwrap();
                assert!(cut.starts_with(first) && cut.ends_with(last));
            }
        }
        // The count in the marker is the bytes between the head and the tail.
        let text = "0123456789".repeat(100);
        let (cut, _) = truncate_middle(&text, 200);
        let omitted: usize =
            cut.split("[... ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        let marker = format!("\n[... {omitted} bytes omitted ...]\n");
        assert_eq!(cut.len() - marker.len() + omitted, text.len());
        // Two thirds of what fits for the head, a third for the tail.
        let (head, tail) = cut.split_once(&marker).unwrap();
        assert_eq!(head.len(), (200 - 48) * 2 / 3);
        assert_eq!(tail.len(), (200 - 48) - head.len());
    }

    #[test]
    fn a_limit_too_small_for_a_marker_just_takes_the_start() {
        let (cut, truncated) = truncate_middle(&"é".repeat(100), 51);
        assert!(truncated);
        assert_eq!(cut.len(), 50, "it stops before the character that would not fit");
        assert!(!cut.contains("omitted"));
        // And a registry never uses a limit below the minimum.
        let f = fixture();
        let env = Env { sandbox: &f.sandbox, workspace: &f.workspace };
        let mut r = Registry::new(1);
        r.register(Echo::boxed("echo")).unwrap();
        let call = format!(r#"{{"tool":"echo","arguments":{{"text":"{}"}}}}"#, "a".repeat(500));
        let out = r.dispatch_text(&env, &call);
        assert!(out.text.len() <= MIN_RESULT_BYTES && out.text.len() > 60, "{}", out.text.len());
    }
}
