// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "requests.rs"
// ============================================================================
//! The English requests the model is asked to answer: the same functions asked for in four
//! phrasings.
//!
//! The basic tasks (`tasks.rs`) ask for twelve functions in one phrasing, so a run says little
//! about English. This suite has twenty-four functions (the twelve of the basic tasks and
//! twelve more) and asks for each one four ways:
//!
//! - `plain`: the comment line of the basic tasks, `// Returns the sum of a and b.`;
//! - `doc`: the same words as a doc comment, `/// Returns the sum of a and b.`;
//! - `ask`: a request, `// Write a function that returns the sum of a and b.`;
//! - `example`: the comment and an example, `// For example, add(2, 3) returns 5.`.
//!
//! The function, its signature, its reference body and its test are the same in all four, so
//! a difference between the phrasings is a difference in what the model does with the English.
//! The `plain` prompts of the twelve basic functions are the basic prompts, byte for byte, so
//! the results of the two suites can be compared on them.
//!
//! The prompts are made once and kept for the life of the process (their text is leaked into
//! `'static` strings, so a [`Task`] stays the same type for both suites).

use crate::eval::{percent, rates_json, Rates, Sample};
use crate::tasks::{Task, TASKS};
use midman_tools::json::Value;
use std::sync::OnceLock;

/// A way of asking for a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    /// `// Returns the sum of a and b.`
    Plain,
    /// `/// Returns the sum of a and b.`
    Doc,
    /// `// Write a function that returns the sum of a and b.`
    Ask,
    /// The comment, then `// For example, add(2, 3) returns 5.`
    Example,
}

/// The phrasings, in the order they are run.
pub const STYLES: [Style; 4] = [Style::Plain, Style::Doc, Style::Ask, Style::Example];

impl Style {
    /// The name in the reports and after the slash in a task name (`add/doc`).
    pub fn name(self) -> &'static str {
        match self {
            Style::Plain => "plain",
            Style::Doc => "doc",
            Style::Ask => "ask",
            Style::Example => "example",
        }
    }
}

/// Which functions the model is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Suite {
    /// The twelve basic tasks, one phrasing each.
    Tasks,
    /// The request suite: twenty-four functions in four phrasings each.
    Requests,
}

impl Suite {
    /// The name on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Suite::Tasks => "tasks",
            Suite::Requests => "requests",
        }
    }

    /// The suite with this name, if there is one.
    pub fn from_name(name: &str) -> Option<Suite> {
        [Suite::Tasks, Suite::Requests].into_iter().find(|s| s.name() == name)
    }

    /// The tasks of the suite, in the order they are run.
    pub fn tasks(self) -> &'static [Task] {
        match self {
            Suite::Tasks => &TASKS,
            Suite::Requests => requests(),
        }
    }
}

/// A function of the suite and what is needed to ask for it in every phrasing.
struct Function {
    /// The function's name.
    name: &'static str,
    /// What it does, as a sentence that starts with a verb in the third person and ends with a
    /// full stop (`Returns the sum of a and b.`); no parentheses, so the first `(` of a prompt
    /// is the signature's.
    core: &'static str,
    /// The signature, its opening brace, a line break and four spaces.
    signature: &'static str,
    /// A call whose result the example states; the test makes the same call.
    call: &'static str,
    /// The result of that call, as Rust writes it.
    result: &'static str,
    /// A correct rest of the function.
    reference: &'static str,
    /// The unit test.
    test: &'static str,
}

/// A test module with one assertion on each line.
macro_rules! checks {
    ($($line:literal),+ $(,)?) => {
        concat!(
            "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n",
            $("        ", $line, "\n",)+
            "    }\n}\n"
        )
    };
}

/// The call and the result of the example of each basic task, in the order of `TASKS`.
const BASIC_EXAMPLES: [(&str, &str); 12] = [
    ("add(2, 3)", "5"),
    ("max_of(3, 7)", "7"),
    ("is_even(4)", "true"),
    ("square(1.5)", "2.25"),
    ("factorial(5)", "120"),
    ("sum(&[1, 2, 3])", "6"),
    ("count_char(\"banana\", 'a')", "3"),
    ("reverse(\"abc\")", "\"cba\""),
    ("clamp(42, 0, 10)", "10"),
    ("is_palindrome(\"racecar\")", "true"),
    ("fib(10)", "55"),
    ("smallest(&[3, 1, 2])", "Some(1)"),
];

/// The twelve functions that are not basic tasks. Like the basic ones they use only primitive
/// types, slices and strings, so a correct body needs no imports.
const NEW_FUNCTIONS: [Function; 12] = [
    Function {
        name: "distance",
        core: "Returns the distance between a and b, whatever their order.",
        signature: "pub fn distance(a: i32, b: i32) -> u32 {\n    ",
        call: "distance(3, 10)",
        result: "7",
        reference: "a.abs_diff(b)\n}\n",
        test: checks!(
            "assert_eq!(distance(3, 10), 7);",
            "assert_eq!(distance(10, 3), 7);",
            "assert_eq!(distance(-2, 2), 4);",
            "assert_eq!(distance(5, 5), 0);"
        ),
    },
    Function {
        name: "is_positive",
        core: "Returns true if n is greater than zero.",
        signature: "pub fn is_positive(n: i32) -> bool {\n    ",
        call: "is_positive(5)",
        result: "true",
        reference: "n > 0\n}\n",
        test: checks!(
            "assert!(is_positive(5));",
            "assert!(!is_positive(0));",
            "assert!(!is_positive(-3));"
        ),
    },
    Function {
        name: "triple",
        core: "Returns x multiplied by three.",
        signature: "pub fn triple(x: i32) -> i32 {\n    ",
        call: "triple(4)",
        result: "12",
        reference: "x * 3\n}\n",
        test: checks!(
            "assert_eq!(triple(4), 12);",
            "assert_eq!(triple(-2), -6);",
            "assert_eq!(triple(0), 0);"
        ),
    },
    Function {
        name: "count_vowels",
        core: "Counts the letters a, e, i, o and u in the text.",
        signature: "pub fn count_vowels(text: &str) -> usize {\n    ",
        call: "count_vowels(\"banana\")",
        result: "3",
        reference: "text.chars().filter(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')).count()\n}\n",
        test: checks!(
            "assert_eq!(count_vowels(\"banana\"), 3);",
            "assert_eq!(count_vowels(\"rhythm\"), 0);",
            "assert_eq!(count_vowels(\"queue\"), 4);"
        ),
    },
    Function {
        name: "first_char",
        core: "Returns the first character of the text, or None if it is empty.",
        signature: "pub fn first_char(text: &str) -> Option<char> {\n    ",
        call: "first_char(\"hello\")",
        result: "Some('h')",
        reference: "text.chars().next()\n}\n",
        test: checks!(
            "assert_eq!(first_char(\"hello\"), Some('h'));",
            "assert_eq!(first_char(\"\"), None);"
        ),
    },
    Function {
        name: "shout",
        core: "Returns the text in capital letters.",
        signature: "pub fn shout(text: &str) -> String {\n    ",
        call: "shout(\"hello\")",
        result: "\"HELLO\"",
        reference: "text.to_uppercase()\n}\n",
        test: checks!("assert_eq!(shout(\"hello\"), \"HELLO\");", "assert_eq!(shout(\"\"), \"\");"),
    },
    Function {
        name: "has_digit",
        core: "Returns true if the text contains a digit.",
        signature: "pub fn has_digit(text: &str) -> bool {\n    ",
        call: "has_digit(\"abc1\")",
        result: "true",
        reference: "text.chars().any(|c| c.is_ascii_digit())\n}\n",
        test: checks!(
            "assert!(has_digit(\"abc1\"));",
            "assert!(!has_digit(\"abc\"));",
            "assert!(!has_digit(\"\"));"
        ),
    },
    Function {
        name: "largest",
        core: "Returns the largest number in the slice, or None if it is empty.",
        signature: "pub fn largest(values: &[i32]) -> Option<i32> {\n    ",
        call: "largest(&[3, 1, 2])",
        result: "Some(3)",
        reference: "values.iter().copied().max()\n}\n",
        test: checks!(
            "assert_eq!(largest(&[3, 1, 2]), Some(3));",
            "assert_eq!(largest(&[]), None);"
        ),
    },
    Function {
        name: "double_all",
        core: "Returns a new vector with every number of the slice multiplied by two.",
        signature: "pub fn double_all(values: &[i32]) -> Vec<i32> {\n    ",
        call: "double_all(&[1, 2, 3])",
        result: "[2, 4, 6]",
        reference: "values.iter().map(|v| v * 2).collect()\n}\n",
        test: checks!(
            "assert_eq!(double_all(&[1, 2, 3]), [2, 4, 6]);",
            "assert_eq!(double_all(&[]), Vec::<i32>::new());"
        ),
    },
    Function {
        name: "count_positive",
        core: "Counts how many numbers in the slice are greater than zero.",
        signature: "pub fn count_positive(values: &[i32]) -> usize {\n    ",
        call: "count_positive(&[1, -2, 3, 0])",
        result: "2",
        reference: "values.iter().filter(|v| **v > 0).count()\n}\n",
        test: checks!(
            "assert_eq!(count_positive(&[1, -2, 3, 0]), 2);",
            "assert_eq!(count_positive(&[]), 0);"
        ),
    },
    Function {
        name: "is_leap_year",
        core: "Returns true if the year is a leap year in the Gregorian calendar.",
        signature: "pub fn is_leap_year(year: u32) -> bool {\n    ",
        call: "is_leap_year(2024)",
        result: "true",
        reference: "(year % 4 == 0 && year % 100 != 0) || year % 400 == 0\n}\n",
        test: checks!(
            "assert!(is_leap_year(2024));",
            "assert!(!is_leap_year(2023));",
            "assert!(!is_leap_year(1900));",
            "assert!(is_leap_year(2000));",
            "assert!(!is_leap_year(1800));"
        ),
    },
    Function {
        name: "repeat_text",
        core: "Returns the text repeated the given number of times.",
        signature: "pub fn repeat_text(text: &str, times: usize) -> String {\n    ",
        call: "repeat_text(\"ab\", 3)",
        result: "\"ababab\"",
        reference: "text.repeat(times)\n}\n",
        test: checks!(
            "assert_eq!(repeat_text(\"ab\", 3), \"ababab\");",
            "assert_eq!(repeat_text(\"x\", 0), \"\");"
        ),
    },
];

/// The basic task as a function of the suite: its comment line is the core, the rest of its
/// prompt is the signature.
fn of_task(task: &Task, call: &'static str, result: &'static str) -> Function {
    let (comment, signature) =
        task.prompt.split_once('\n').expect("a basic prompt has a comment line and a signature");
    Function {
        name: task.name,
        core: comment.strip_prefix("// ").expect("a basic prompt's comment starts with `// `"),
        signature,
        call,
        result,
        reference: task.reference,
        test: task.test,
    }
}

/// Every function of the suite: the basic tasks first, in their order, then the new ones.
fn functions() -> Vec<Function> {
    let mut all: Vec<Function> = TASKS
        .iter()
        .zip(BASIC_EXAMPLES)
        .map(|(task, (call, result))| of_task(task, call, result))
        .collect();
    all.extend(NEW_FUNCTIONS);
    all
}

/// The text with its first letter in lower case.
fn lower_first(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_lowercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// The comment of the `ask` phrasing: `Write a function that` and the core with its first
/// letter in lower case. The in-house corpus (`synth.rs`) writes requests with this function, so
/// that what the model is trained on and what it is asked are the same words.
pub(crate) fn ask_comment(core: &str) -> String {
    format!("Write a function that {}", lower_first(core))
}

/// The comment line of the `example` phrasing; shared with the corpus like [`ask_comment`].
pub(crate) fn example_comment(call: &str, result: &str) -> String {
    format!("For example, {call} returns {result}.")
}

/// What the model is given to write `function` when asked in `style`.
fn prompt(function: &Function, style: Style) -> String {
    let (core, signature) = (function.core, function.signature);
    match style {
        Style::Plain => format!("// {core}\n{signature}"),
        Style::Doc => format!("/// {core}\n{signature}"),
        Style::Ask => format!("// {}\n{signature}", ask_comment(core)),
        Style::Example => format!(
            "// {core}\n// {}\n{signature}",
            example_comment(function.call, function.result)
        ),
    }
}

/// Text kept for the life of the process.
fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// The tasks of the request suite: each function in every style, the styles of one function
/// together, named `function/style`.
pub fn requests() -> &'static [Task] {
    static ALL: OnceLock<Vec<Task>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut tasks = Vec::new();
        for function in functions() {
            for style in STYLES {
                tasks.push(Task {
                    name: leak(format!("{}/{}", function.name, style.name())),
                    prompt: leak(prompt(&function, style)),
                    reference: function.reference,
                    test: function.test,
                });
            }
        }
        tasks
    })
}

/// The style a task name of the request suite ends in (`add/doc` gives `doc`); `None` for a
/// name without a slash.
pub fn style_of(task: &str) -> Option<&str> {
    task.rsplit_once('/').map(|(_, style)| style)
}

/// The tasks whose reference bodies the training corpus must not contain: the basic tasks and
/// the plain prompt of each function that is not one of them. (The other phrasings have the
/// same bodies, and their prompts begin with a longer comment, which the guard does not read.)
pub fn guarded() -> impl Iterator<Item = &'static Task> {
    TASKS.iter().chain(requests().iter().filter(|task| {
        style_of(task.name) == Some(Style::Plain.name())
            && !TASKS.iter().any(|basic| basic.reference == task.reference)
    }))
}

/// The counts for each phrasing, in the order of `STYLES`, from the samples of a run of the
/// request suite. A sample whose task has no style is left out.
pub fn by_style(samples: &[Sample]) -> Vec<(String, Rates)> {
    let mut rows: Vec<(String, Rates)> =
        STYLES.iter().map(|style| (style.name().to_string(), Rates::default())).collect();
    for sample in samples {
        let Some(style) = style_of(sample.task) else { continue };
        if let Some((_, rates)) = rows.iter_mut().find(|(name, _)| name == style) {
            rates.add(sample);
        }
    }
    rows
}

/// The phrasings as a table of text for a person.
pub fn render_styles_text(rows: &[(String, Rates)]) -> String {
    let mut out = String::from("\nphrasing        n  closed  parsed  compiled  passed\n");
    for (name, r) in rows {
        out.push_str(&format!(
            "{name:<14}{:>4}{:>8}{:>8}{:>10}{:>8}\n",
            r.n, r.closed, r.parsed, r.compiled, r.passed
        ));
    }
    out
}

/// The phrasings as a Markdown table, each count with its share of the samples.
pub fn render_styles_markdown(rows: &[(String, Rates)]) -> String {
    let mut out = String::from(
        "\n| phrasing | n | closed | parsed | compiled | passed |\n|---|---|---|---|---|---|\n",
    );
    let cell = |part: usize, whole: usize| format!("{part} ({:.1}%)", percent(part, whole));
    for (name, r) in rows {
        out.push_str(&format!(
            "| {name} | {} | {} | {} | {} | {} |\n",
            r.n,
            cell(r.closed, r.n),
            cell(r.parsed, r.n),
            cell(r.compiled, r.n),
            cell(r.passed, r.n)
        ));
    }
    out
}

/// The phrasings as a JSON array: `style` and the counts and rates of the tasks.
pub fn styles_value(rows: &[(String, Rates)]) -> Value {
    Value::Array(
        rows.iter()
            .map(|(name, r)| {
                let mut members = vec![("style".to_string(), Value::String(name.clone()))];
                members.extend(rates_json(r));
                Value::Object(members)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::judge::Judgement;
    use crate::scan::close_of;

    fn sample(
        task: &'static str,
        closed: bool,
        parsed: bool,
        compiled: bool,
        passed: bool,
    ) -> Sample {
        Sample {
            task,
            index: 0,
            seed: 0,
            new_tokens: 1,
            closed,
            finish: "closed",
            judgement: Judgement {
                parsed,
                compiled,
                passed: if compiled { Some(passed) } else { None },
                ..Judgement::default()
            },
            body: String::new(),
        }
    }

    #[test]
    fn every_function_is_asked_in_every_style_and_the_names_are_unique() {
        let all = requests();
        assert_eq!(all.len(), 24 * 4);
        let mut names: Vec<&str> = all.iter().map(|t| t.name).collect();
        for (i, task) in all.iter().enumerate() {
            assert!(task.name.ends_with(STYLES[i % 4].name()), "{}", task.name);
            assert_eq!(task.name.matches('/').count(), 1, "{}", task.name);
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all.len());
        assert_eq!(functions().len(), 24);
        assert!(std::ptr::eq(requests(), requests()), "made once");
    }

    #[test]
    fn the_plain_prompts_of_the_basic_functions_are_the_basic_prompts() {
        for (i, basic) in TASKS.iter().enumerate() {
            let plain = &requests()[i * 4];
            assert_eq!(plain.name, format!("{}/plain", basic.name));
            assert_eq!(plain.prompt, basic.prompt, "{}", basic.name);
            assert_eq!(plain.reference, basic.reference, "{}", basic.name);
            assert_eq!(plain.test, basic.test, "{}", basic.name);
        }
    }

    #[test]
    fn the_four_phrasings_of_a_function_are_exactly_these() {
        let add = &requests()[..4];
        let signature = "pub fn add(a: i32, b: i32) -> i32 {\n    ";
        assert_eq!(add[0].prompt, format!("// Returns the sum of a and b.\n{signature}"));
        assert_eq!(add[1].prompt, format!("/// Returns the sum of a and b.\n{signature}"));
        assert_eq!(
            add[2].prompt,
            format!("// Write a function that returns the sum of a and b.\n{signature}")
        );
        assert_eq!(
            add[3].prompt,
            format!(
                "// Returns the sum of a and b.\n// For example, add(2, 3) returns 5.\n{signature}"
            )
        );
        for task in &add[1..] {
            assert_eq!(task.reference, TASKS[0].reference);
            assert_eq!(task.test, TASKS[0].test);
        }
    }

    #[test]
    fn the_request_and_the_example_are_worded_as_the_corpus_words_them() {
        assert_eq!(
            ask_comment("Returns the sum of a and b."),
            "Write a function that returns the sum of a and b."
        );
        assert_eq!(ask_comment("Counts None."), "Write a function that counts None.");
        assert_eq!(example_comment("add(2, 3)", "5"), "For example, add(2, 3) returns 5.");
        assert_eq!(
            example_comment("f(\"a\")", "Some(1)"),
            "For example, f(\"a\") returns Some(1)."
        );
    }

    #[test]
    fn lowering_the_first_letter_leaves_the_rest_and_an_empty_text_alone() {
        assert_eq!(lower_first("Returns None."), "returns None.");
        assert_eq!(lower_first("returns"), "returns");
        assert_eq!(lower_first(""), "");
    }

    #[test]
    fn every_prompt_is_a_comment_and_a_signature_that_opens_the_function() {
        for task in requests() {
            let name = task.name.split('/').next().unwrap();
            assert!(task.prompt.ends_with("{\n    "), "{}", task.name);
            assert!(
                task.prompt.starts_with("// ") || task.prompt.starts_with("/// "),
                "{}",
                task.name
            );
            assert_eq!(task.prompt.matches('{').count(), 1, "{}", task.name);
            assert!(task.prompt.contains(&format!("pub fn {name}(")), "{}", task.name);
            assert!(task.test.starts_with("\n#[cfg(test)]\nmod tests {"), "{}", task.name);
            assert!(task.test.contains("assert"), "{}", task.name);
            let end =
                close_of(task.reference, 1).unwrap_or_else(|| panic!("{} never closes", task.name));
            assert_eq!(task.reference[end..].trim(), "", "{}", task.name);
            assert!(task.reference.ends_with("}\n"), "{}", task.name);
        }
    }

    #[test]
    fn every_core_is_a_sentence_with_a_verb_in_the_third_person_and_no_parentheses() {
        for function in functions() {
            let core = function.core;
            assert!(core.chars().next().unwrap().is_uppercase(), "{core}");
            assert!(core.ends_with('.'), "{core}");
            assert!(!core.contains(['(', ')']), "{core}");
            let verb = core.split(' ').next().unwrap();
            assert!(verb.ends_with('s'), "{core}");
        }
    }

    #[test]
    fn every_example_makes_the_call_the_test_makes() {
        for function in functions() {
            assert!(function.test.contains(function.call), "{}", function.name);
            assert!(function.call.starts_with(&format!("{}(", function.name)), "{}", function.name);
            assert!(!function.result.is_empty(), "{}", function.name);
        }
    }

    #[test]
    fn the_new_functions_are_not_basic_tasks() {
        let basic: Vec<&str> = TASKS.iter().map(|t| t.name).collect();
        for function in &NEW_FUNCTIONS {
            assert!(!basic.contains(&function.name), "{}", function.name);
            assert!(!TASKS.iter().any(|t| t.reference == function.reference), "{}", function.name);
        }
    }

    #[test]
    fn the_style_of_a_task_is_what_follows_the_slash() {
        assert_eq!(style_of("add/doc"), Some("doc"));
        assert_eq!(style_of("a/b/example"), Some("example"));
        assert_eq!(style_of("add"), None);
    }

    #[test]
    fn the_names_of_the_styles_and_suites_round_trip() {
        let names: Vec<&str> = STYLES.iter().map(|s| s.name()).collect();
        assert_eq!(names, ["plain", "doc", "ask", "example"]);
        assert_eq!(Suite::from_name("tasks"), Some(Suite::Tasks));
        assert_eq!(Suite::from_name("requests"), Some(Suite::Requests));
        assert_eq!(Suite::from_name("Tasks"), None);
        assert_eq!(Suite::from_name(""), None);
        assert_eq!(Suite::Tasks.name(), "tasks");
        assert_eq!(Suite::Requests.name(), "requests");
        assert_eq!(Suite::Tasks.tasks().len(), 12);
        assert_eq!(Suite::Requests.tasks().len(), 96);
    }

    #[test]
    fn the_guard_covers_the_basic_tasks_and_the_new_functions_once_each() {
        let guarded: Vec<&Task> = guarded().collect();
        assert_eq!(guarded.len(), 24);
        for (task, basic) in guarded.iter().zip(&TASKS) {
            assert_eq!(task.name, basic.name);
        }
        let new: Vec<&str> = guarded[12..].iter().map(|t| t.name).collect();
        assert_eq!(new.len(), 12);
        for (name, function) in new.iter().zip(&NEW_FUNCTIONS) {
            assert_eq!(*name, format!("{}/plain", function.name));
        }
    }

    #[test]
    fn the_samples_are_counted_for_each_phrasing_in_the_order_of_the_styles() {
        let samples = [
            sample("add/example", true, true, true, true),
            sample("add/plain", true, true, true, false),
            sample("sum/plain", true, true, false, false),
            sample("add/ask", true, false, false, false),
            sample("no-style", true, true, true, true),
            sample("sum/doc", false, false, false, false),
            sample("add/example", true, true, true, true),
        ];
        let rows = by_style(&samples);
        let names: Vec<&str> = rows.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["plain", "doc", "ask", "example"]);
        let counts: Vec<[usize; 5]> =
            rows.iter().map(|(_, r)| [r.n, r.closed, r.parsed, r.compiled, r.passed]).collect();
        assert_eq!(counts, [[2, 2, 2, 1, 0], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [2, 2, 2, 2, 2]]);
        let empty = by_style(&[]);
        assert_eq!(empty.len(), 4);
        assert!(empty.iter().all(|(_, r)| r.n == 0));
    }

    #[test]
    fn the_tables_and_the_json_show_the_counts() {
        let rows = by_style(&[
            sample("add/plain", true, true, true, true),
            sample("add/plain", true, true, true, false),
            sample("add/doc", true, false, false, false),
            sample("add/doc", false, false, false, false),
        ]);
        assert_eq!(
            render_styles_text(&rows),
            "\nphrasing        n  closed  parsed  compiled  passed\n\
             plain            2       2       2         2       1\n\
             doc              2       1       0         0       0\n\
             ask              0       0       0         0       0\n\
             example          0       0       0         0       0\n"
        );
        assert_eq!(
            render_styles_markdown(&rows),
            "\n| phrasing | n | closed | parsed | compiled | passed |\n|---|---|---|---|---|---|\n\
             | plain | 2 | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 1 (50.0%) |\n\
             | doc | 2 | 1 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |\n\
             | ask | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |\n\
             | example | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |\n"
        );
        let Value::Array(items) = styles_value(&rows) else { panic!("an array") };
        assert_eq!(items.len(), 4);
        assert_eq!(items[0].get("style").and_then(Value::as_str), Some("plain"));
        assert_eq!(items[0].get("samples").and_then(Value::as_i64), Some(2));
        assert_eq!(items[0].get("passed").and_then(Value::as_i64), Some(1));
        assert!((items[0].get("passed_rate").and_then(Value::as_f64).unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(items[1].get("style").and_then(Value::as_str), Some("doc"));
        assert_eq!(items[1].get("closed").and_then(Value::as_i64), Some(1));
    }
}
