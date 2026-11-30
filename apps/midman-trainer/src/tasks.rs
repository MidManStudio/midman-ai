// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "tasks.rs"
// ============================================================================
//! The functions the model is asked to write.
//!
//! Each task is the start of a Rust file: a comment line and a signature that ends in `{`. The
//! model writes the rest. A task also carries a reference body (what a correct answer looks
//! like, used to check the checking) and the unit test the body has to pass. The functions use
//! only primitive types, slices and strings, so a correct body needs no imports.
//!
//! The set is small and chosen by hand; it measures whether the model can write short, standard
//! functions that compile, not how good a programmer it is.

/// One function to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Task {
    /// A short name for the reports.
    pub name: &'static str,
    /// What the model is given: a comment, then the signature and its opening brace, then a
    /// line break and four spaces.
    pub prompt: &'static str,
    /// A correct rest of the function, ending with its closing brace and a line break.
    pub reference: &'static str,
    /// A test module that checks the function; appended after the function to run the test.
    pub test: &'static str,
}

impl Task {
    /// The file the model's body makes: the prompt and the body.
    pub fn source(&self, body: &str) -> String {
        format!("{}{}", self.prompt, body)
    }
}

/// The tasks, in the order they are run.
pub const TASKS: [Task; 12] = [
    Task {
        name: "add",
        prompt: "// Returns the sum of a and b.\npub fn add(a: i32, b: i32) -> i32 {\n    ",
        reference: "a + b\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(add(2, 3), 5);\n        assert_eq!(add(-4, 4), 0);\n        assert_eq!(add(0, 0), 0);\n    }\n}\n",
    },
    Task {
        name: "max_of",
        prompt: "// Returns the larger of a and b.\npub fn max_of(a: i32, b: i32) -> i32 {\n    ",
        reference: "if a > b {\n        a\n    } else {\n        b\n    }\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(max_of(3, 7), 7);\n        assert_eq!(max_of(9, 2), 9);\n        assert_eq!(max_of(-1, -5), -1);\n    }\n}\n",
    },
    Task {
        name: "is_even",
        prompt: "// Returns true if n is even.\npub fn is_even(n: u32) -> bool {\n    ",
        reference: "n % 2 == 0\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert!(is_even(4));\n        assert!(!is_even(7));\n        assert!(is_even(0));\n    }\n}\n",
    },
    Task {
        name: "square",
        prompt: "// Returns x multiplied by itself.\npub fn square(x: f64) -> f64 {\n    ",
        reference: "x * x\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert!((square(1.5) - 2.25).abs() < 1e-9);\n        assert!((square(-3.0) - 9.0).abs() < 1e-9);\n    }\n}\n",
    },
    Task {
        name: "factorial",
        prompt: "// Returns n factorial.\npub fn factorial(n: u64) -> u64 {\n    ",
        reference: "(1..=n).product()\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(factorial(0), 1);\n        assert_eq!(factorial(5), 120);\n    }\n}\n",
    },
    Task {
        name: "sum",
        prompt: "// Returns the sum of the numbers in the slice.\npub fn sum(values: &[i32]) -> i32 {\n    ",
        reference: "values.iter().sum()\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(sum(&[1, 2, 3]), 6);\n        assert_eq!(sum(&[]), 0);\n    }\n}\n",
    },
    Task {
        name: "count_char",
        prompt: "// Counts how many times target appears in text.\npub fn count_char(text: &str, target: char) -> usize {\n    ",
        reference: "text.chars().filter(|c| *c == target).count()\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(count_char(\"banana\", 'a'), 3);\n        assert_eq!(count_char(\"xyz\", 'a'), 0);\n    }\n}\n",
    },
    Task {
        name: "reverse",
        prompt: "// Returns the text written backwards.\npub fn reverse(text: &str) -> String {\n    ",
        reference: "text.chars().rev().collect()\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(reverse(\"abc\"), \"cba\");\n        assert_eq!(reverse(\"\"), \"\");\n    }\n}\n",
    },
    Task {
        name: "clamp",
        prompt: "// Limits x to the range from low to high.\npub fn clamp(x: i32, low: i32, high: i32) -> i32 {\n    ",
        reference: "if x < low {\n        low\n    } else if x > high {\n        high\n    } else {\n        x\n    }\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(clamp(5, 0, 10), 5);\n        assert_eq!(clamp(-3, 0, 10), 0);\n        assert_eq!(clamp(42, 0, 10), 10);\n    }\n}\n",
    },
    Task {
        name: "is_palindrome",
        prompt: "// Returns true if the text reads the same backwards.\npub fn is_palindrome(text: &str) -> bool {\n    ",
        reference: "let chars: Vec<char> = text.chars().collect();\n    chars.iter().eq(chars.iter().rev())\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert!(is_palindrome(\"racecar\"));\n        assert!(!is_palindrome(\"abca\"));\n        assert!(is_palindrome(\"\"));\n    }\n}\n",
    },
    Task {
        name: "fib",
        prompt: "// Returns the n-th Fibonacci number, starting 0, 1, 1, 2.\npub fn fib(n: u32) -> u64 {\n    ",
        reference: "let (mut a, mut b) = (0u64, 1u64);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(fib(0), 0);\n        assert_eq!(fib(1), 1);\n        assert_eq!(fib(10), 55);\n    }\n}\n",
    },
    Task {
        name: "smallest",
        prompt: "// Returns the smallest number in the slice, or None if it is empty.\npub fn smallest(values: &[i32]) -> Option<i32> {\n    ",
        reference: "values.iter().copied().min()\n}\n",
        test: "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn checks() {\n        assert_eq!(smallest(&[3, 1, 2]), Some(1));\n        assert_eq!(smallest(&[]), None);\n    }\n}\n",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::close_of;

    #[test]
    fn the_names_are_unique_and_the_prompts_end_in_an_open_brace() {
        let mut names: Vec<&str> = TASKS.iter().map(|t| t.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), TASKS.len());
        for task in &TASKS {
            assert!(task.prompt.ends_with("{\n    "), "{}", task.name);
            assert!(task.prompt.starts_with("// "), "{}", task.name);
            assert_eq!(task.prompt.matches('{').count(), 1, "{}", task.name);
            assert!(task.test.starts_with("\n#[cfg(test)]\nmod tests {"), "{}", task.name);
            assert!(task.test.contains("assert"), "{}", task.name);
        }
    }

    #[test]
    fn every_reference_closes_the_function_at_its_last_brace_and_only_there() {
        for task in &TASKS {
            let end =
                close_of(task.reference, 1).unwrap_or_else(|| panic!("{} never closes", task.name));
            assert_eq!(task.reference[end..].trim(), "", "{}", task.name);
            assert!(task.reference.ends_with("}\n"), "{}", task.name);
        }
    }

    #[test]
    fn the_source_is_the_prompt_and_the_body() {
        let task = &TASKS[0];
        assert_eq!(task.source("a + b\n}\n"), format!("{}a + b\n}}\n", task.prompt));
    }
}
