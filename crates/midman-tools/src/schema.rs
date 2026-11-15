// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "schema.rs"
// ============================================================================
//! What a tool's arguments may be, and the check that they are.

use crate::json::Value;
use midman_foundation::{Error, Result};
use std::collections::BTreeMap;
use std::fmt;

/// The longest piece of a value quoted in a message.
const QUOTE_MAX: usize = 40;

/// The kind of value a parameter takes, with its bounds.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    /// A string of `min_len` to `max_len` bytes, and if `one_of` is not empty, one of those.
    String {
        /// The fewest bytes.
        min_len: usize,
        /// The most bytes.
        max_len: usize,
        /// The allowed values; empty means any.
        one_of: Vec<String>,
    },
    /// An integer from `min` to `max`. A float with no fraction that fits is accepted too.
    Integer {
        /// The smallest.
        min: i64,
        /// The largest.
        max: i64,
    },
    /// An integer or a float from `min` to `max`.
    Number {
        /// The smallest.
        min: f64,
        /// The largest.
        max: f64,
    },
    /// `true` or `false`, and nothing else (not the string `"true"`).
    Boolean,
    /// An array of at most `max_items` values of one kind.
    Array {
        /// The kind of each item.
        items: Box<Kind>,
        /// The most items.
        max_items: usize,
    },
}

impl Kind {
    /// Any string of at most `max_len` bytes.
    pub fn string(max_len: usize) -> Kind {
        Kind::String { min_len: 0, max_len, one_of: Vec::new() }
    }

    /// A string of 1 to `max_len` bytes.
    pub fn non_empty_string(max_len: usize) -> Kind {
        Kind::String { min_len: 1, max_len, one_of: Vec::new() }
    }

    /// One of these strings.
    pub fn one_of(values: &[&str]) -> Kind {
        let max_len = values.iter().map(|v| v.len()).max().unwrap_or(0);
        Kind::String {
            min_len: 0,
            max_len,
            one_of: values.iter().map(|v| (*v).to_string()).collect(),
        }
    }

    /// An integer from `min` to `max`.
    pub fn integer(min: i64, max: i64) -> Kind {
        Kind::Integer { min, max }
    }

    /// A number from `min` to `max`.
    pub fn number(min: f64, max: f64) -> Kind {
        Kind::Number { min, max }
    }

    /// An array of at most `max_items` of `items`.
    pub fn array_of(items: Kind, max_items: usize) -> Kind {
        Kind::Array { items: Box::new(items), max_items }
    }

    /// The name of the kind of value, as JSON calls it.
    fn type_name(&self) -> &'static str {
        match self {
            Kind::String { .. } => "string",
            Kind::Integer { .. } => "integer",
            Kind::Number { .. } => "number",
            Kind::Boolean => "boolean",
            Kind::Array { .. } => "array",
        }
    }

    /// The kind and its bounds in words, for a message and for the description shown to a model.
    pub fn describe(&self) -> String {
        match self {
            Kind::String { one_of, .. } if !one_of.is_empty() => {
                let quoted: Vec<String> = one_of.iter().map(|v| format!("\"{v}\"")).collect();
                format!("one of {}", quoted.join(", "))
            }
            Kind::String { min_len, max_len, .. } => match (*min_len, *max_len) {
                (0, usize::MAX) => "string".to_string(),
                (0, max) => format!("string, at most {max} bytes"),
                (min, usize::MAX) => format!("string, at least {min} bytes"),
                (min, max) => format!("string, {min} to {max} bytes"),
            },
            Kind::Integer { min, max } => format!("integer from {min} to {max}"),
            Kind::Number { min, max } => format!("number from {min} to {max}"),
            Kind::Boolean => "boolean".to_string(),
            Kind::Array { items, max_items } => {
                format!("array of {} (at most {max_items} items)", items.describe())
            }
        }
    }
}

/// One parameter of a tool.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    /// The name: lower case letters, digits and `_`, not starting with a digit.
    pub name: String,
    /// What it is for, in a sentence, for the model.
    pub description: String,
    /// What it takes.
    pub kind: Kind,
    /// Whether a call must give it.
    pub required: bool,
    /// The value an optional parameter has when a call leaves it out.
    pub default: Option<Value>,
}

impl Param {
    /// A parameter that every call must give.
    pub fn required(name: &str, description: &str, kind: Kind) -> Param {
        Param {
            name: name.to_string(),
            description: description.to_string(),
            kind,
            required: true,
            default: None,
        }
    }

    /// A parameter a call may leave out, with the value it then has (or none).
    pub fn optional(name: &str, description: &str, kind: Kind, default: Option<Value>) -> Param {
        Param {
            name: name.to_string(),
            description: description.to_string(),
            kind,
            required: false,
            default,
        }
    }
}

/// Something wrong with an argument, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// The parameter, or `name[2]` for an item of an array, or empty for the arguments as a
    /// whole.
    pub path: String,
    /// What is wrong, in words that say how to put it right.
    pub message: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.path.is_empty() {
            write!(f, "{}", self.message)
        } else {
            write!(f, "`{}`: {}", self.path, self.message)
        }
    }
}

/// Arguments that passed the check: every required parameter is there with a value of its kind
/// within its bounds, and every optional one that has a default has it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Args {
    values: BTreeMap<String, Value>,
}

impl Args {
    /// The value of a parameter, if it has one.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.values.get(name)
    }

    /// A string parameter.
    pub fn string(&self, name: &str) -> Option<&str> {
        self.get(name).and_then(Value::as_str)
    }

    /// An integer parameter.
    pub fn integer(&self, name: &str) -> Option<i64> {
        self.get(name).and_then(Value::as_i64)
    }

    /// A number parameter (an integer reads as a number).
    pub fn number(&self, name: &str) -> Option<f64> {
        self.get(name).and_then(Value::as_f64)
    }

    /// A boolean parameter.
    pub fn boolean(&self, name: &str) -> Option<bool> {
        self.get(name).and_then(Value::as_bool)
    }

    /// An array parameter.
    pub fn array(&self, name: &str) -> Option<&[Value]> {
        self.get(name).and_then(Value::as_array)
    }
}

/// The parameters of a tool.
#[derive(Debug, Clone, PartialEq)]
pub struct Schema {
    params: Vec<Param>,
}

/// Whether `name` is a good name for a parameter or a tool.
pub(crate) fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_lowercase() || c == '_')
        && name.len() <= 64
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// How a value is named in a message about it: short, and quoted where it is text.
fn show(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(n) => format!("the integer {n}"),
        Value::Float(x) => format!("the number {x}"),
        Value::String(s) => {
            let shown: String = s.chars().take(QUOTE_MAX).collect();
            let more = if s.chars().count() > QUOTE_MAX { "..." } else { "" };
            format!("the string {shown:?}{more}")
        }
        Value::Array(items) => format!("an array of {} items", items.len()),
        Value::Object(_) => "an object".to_string(),
    }
}

/// Checks one value against a kind. Returns the value as it is kept (an integer written as
/// `10.0` is kept as `10`), or says what is wrong.
fn check(value: &Value, kind: &Kind, path: &str, problems: &mut Vec<Problem>) -> Option<Value> {
    let mut wrong = |message: String| {
        problems.push(Problem { path: path.to_string(), message });
        None
    };
    match kind {
        Kind::String { min_len, max_len, one_of } => {
            let Value::String(s) = value else {
                return wrong(format!("expected {}, got {}", kind.describe(), show(value)));
            };
            if !one_of.is_empty() {
                if one_of.iter().any(|v| v == s) {
                    return Some(value.clone());
                }
                return wrong(format!("must be {}, got {}", kind.describe(), show(value)));
            }
            if s.len() < *min_len {
                return wrong(if *min_len == 1 {
                    "must not be empty".to_string()
                } else {
                    format!("is {} bytes, under the minimum of {min_len}", s.len())
                });
            }
            if s.len() > *max_len {
                return wrong(format!("is {} bytes, over the limit of {max_len}", s.len()));
            }
            Some(value.clone())
        }
        Kind::Integer { min, max } => {
            let n = match value {
                Value::Int(n) => *n,
                Value::Float(x) if x.fract() == 0.0 && *x >= -9.2e18 && *x <= 9.2e18 => *x as i64,
                _ => return wrong(format!("expected {}, got {}", kind.describe(), show(value))),
            };
            if n < *min || n > *max {
                return wrong(format!("{n} is outside the range {min} to {max}"));
            }
            Some(Value::Int(n))
        }
        Kind::Number { min, max } => {
            let Some(x) = value.as_f64() else {
                return wrong(format!("expected {}, got {}", kind.describe(), show(value)));
            };
            if x < *min || x > *max {
                return wrong(format!("{x} is outside the range {min} to {max}"));
            }
            Some(value.clone())
        }
        Kind::Boolean => match value {
            Value::Bool(_) => Some(value.clone()),
            _ => wrong(format!("expected a boolean (true or false), got {}", show(value))),
        },
        Kind::Array { items, max_items } => {
            let Value::Array(list) = value else {
                return wrong(format!("expected {}, got {}", kind.describe(), show(value)));
            };
            // Too many items is one problem and a bad item is another: both are reported.
            let mut all_good = true;
            if list.len() > *max_items {
                problems.push(Problem {
                    path: path.to_string(),
                    message: format!("has {} items, over the limit of {max_items}", list.len()),
                });
                all_good = false;
            }
            let mut kept = Vec::with_capacity(list.len());
            for (i, item) in list.iter().enumerate() {
                match check(item, items, &format!("{path}[{i}]"), problems) {
                    Some(v) => kept.push(v),
                    None => all_good = false,
                }
            }
            if all_good {
                Some(Value::Array(kept))
            } else {
                None
            }
        }
    }
}

impl Schema {
    /// A schema of these parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if a name is not valid or is there twice, or a default is not a value
    /// of its parameter's kind within its bounds: a mistake of the person who wrote the tool,
    /// found when the tool is made and not when a model calls it.
    pub fn new(params: Vec<Param>) -> Result<Schema> {
        let mut seen: Vec<&str> = Vec::new();
        for param in &params {
            if !valid_name(&param.name) {
                return Err(Error::invalid(format!(
                    "parameter name `{}` is not valid: lower case letters, digits and _, not starting with a digit",
                    param.name
                )));
            }
            if seen.contains(&param.name.as_str()) {
                return Err(Error::invalid(format!("parameter `{}` is there twice", param.name)));
            }
            seen.push(&param.name);
            if let Some(default) = &param.default {
                let mut problems = Vec::new();
                if check(default, &param.kind, &param.name, &mut problems).is_none() {
                    return Err(Error::invalid(format!(
                        "the default of `{}` is not valid: {}",
                        param.name, problems[0]
                    )));
                }
            }
        }
        Ok(Schema { params })
    }

    /// The parameters, in the order given.
    pub fn params(&self) -> &[Param] {
        &self.params
    }

    /// Checks the arguments of a call and returns them with the defaults filled in, or every
    /// problem found (not only the first, so that one reply can put them all right).
    ///
    /// The arguments must be a JSON object. A parameter that is not in the schema is a problem,
    /// because a misspelled name would otherwise be ignored and the default used. `null` for an
    /// optional parameter means it was left out; for a required one it is a wrong type.
    ///
    /// # Errors
    ///
    /// Returns the problems, in the order of the parameters and then of the unknown names.
    pub fn validate(&self, arguments: &Value) -> std::result::Result<Args, Vec<Problem>> {
        let Value::Object(given) = arguments else {
            return Err(vec![Problem {
                path: String::new(),
                message: format!("the arguments must be a JSON object, got {}", show(arguments)),
            }]);
        };
        let mut problems = Vec::new();
        let mut values = BTreeMap::new();
        for param in &self.params {
            let found = given.iter().find(|(k, _)| k == &param.name).map(|(_, v)| v);
            match found {
                Some(Value::Null) if !param.required => {
                    if let Some(default) = &param.default {
                        values.insert(param.name.clone(), default.clone());
                    }
                }
                Some(value) => {
                    if let Some(kept) = check(value, &param.kind, &param.name, &mut problems) {
                        values.insert(param.name.clone(), kept);
                    }
                }
                None if param.required => problems.push(Problem {
                    path: param.name.clone(),
                    message: format!("is required ({})", param.kind.describe()),
                }),
                None => {
                    if let Some(default) = &param.default {
                        values.insert(param.name.clone(), default.clone());
                    }
                }
            }
        }
        for (key, _) in given {
            if !self.params.iter().any(|p| &p.name == key) {
                let message = if self.params.is_empty() {
                    "is not a parameter: this tool takes none".to_string()
                } else {
                    let names: Vec<&str> = self.params.iter().map(|p| p.name.as_str()).collect();
                    format!("is not a parameter (the parameters are: {})", names.join(", "))
                };
                problems.push(Problem { path: key.clone(), message });
            }
        }
        if problems.is_empty() {
            Ok(Args { values })
        } else {
            Err(problems)
        }
    }

    /// The parameters in words, one line each, for the model to read.
    pub fn describe(&self) -> String {
        if self.params.is_empty() {
            return "(no parameters)".to_string();
        }
        let mut lines = Vec::new();
        for p in &self.params {
            let mut line = format!("- {} ({}", p.name, p.kind.describe());
            if p.required {
                line.push_str(", required");
            } else if let Some(default) = &p.default {
                line.push_str(&format!(", optional, default {}", crate::json::to_json(default)));
            } else {
                line.push_str(", optional");
            }
            line.push_str(&format!("): {}", p.description));
            lines.push(line);
        }
        lines.join("\n")
    }

    /// The schema as a JSON Schema object (the subset used here), for a model that is shown
    /// tools in that form.
    pub fn to_json_schema(&self) -> Value {
        fn kind_schema(kind: &Kind) -> Vec<(String, Value)> {
            let mut m = vec![("type".to_string(), Value::String(kind.type_name().to_string()))];
            match kind {
                Kind::String { min_len, max_len, one_of } => {
                    if !one_of.is_empty() {
                        m.push((
                            "enum".into(),
                            Value::Array(one_of.iter().map(|v| Value::String(v.clone())).collect()),
                        ));
                    } else {
                        if *min_len > 0 {
                            m.push(("minLength".into(), Value::Int(*min_len as i64)));
                        }
                        if *max_len != usize::MAX {
                            m.push(("maxLength".into(), Value::Int(*max_len as i64)));
                        }
                    }
                }
                Kind::Integer { min, max } => {
                    m.push(("minimum".into(), Value::Int(*min)));
                    m.push(("maximum".into(), Value::Int(*max)));
                }
                Kind::Number { min, max } => {
                    m.push(("minimum".into(), Value::Float(*min)));
                    m.push(("maximum".into(), Value::Float(*max)));
                }
                Kind::Boolean => {}
                Kind::Array { items, max_items } => {
                    m.push(("items".into(), Value::Object(kind_schema(items))));
                    m.push(("maxItems".into(), Value::Int(*max_items as i64)));
                }
            }
            m
        }
        let mut properties = Vec::new();
        let mut required = Vec::new();
        for p in &self.params {
            let mut member = kind_schema(&p.kind);
            member.push(("description".to_string(), Value::String(p.description.clone())));
            if let Some(default) = &p.default {
                member.push(("default".to_string(), default.clone()));
            }
            properties.push((p.name.clone(), Value::Object(member)));
            if p.required {
                required.push(Value::String(p.name.clone()));
            }
        }
        Value::Object(vec![
            ("type".to_string(), Value::String("object".to_string())),
            ("properties".to_string(), Value::Object(properties)),
            ("required".to_string(), Value::Array(required)),
            ("additionalProperties".to_string(), Value::Bool(false)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{parse, to_json};

    fn json(text: &str) -> Value {
        parse(text).unwrap()
    }

    fn schema() -> Schema {
        Schema::new(vec![
            Param::required("command", "what to run", Kind::non_empty_string(100)),
            Param::optional(
                "shell",
                "which shell",
                Kind::one_of(&["bash", "sh"]),
                Some(Value::String("bash".into())),
            ),
            Param::optional("timeout", "seconds", Kind::integer(1, 600), Some(Value::Int(30))),
            Param::optional("ratio", "a number", Kind::number(0.0, 1.0), None),
            Param::optional("verbose", "a flag", Kind::Boolean, Some(Value::Bool(false))),
            Param::optional("names", "some names", Kind::array_of(Kind::string(5), 3), None),
        ])
        .unwrap()
    }

    fn problems(arguments: &str) -> Vec<String> {
        schema().validate(&json(arguments)).unwrap_err().iter().map(ToString::to_string).collect()
    }

    #[test]
    fn good_arguments_pass_with_the_defaults_filled_in() {
        let args = schema().validate(&json(r#"{"command":"ls"}"#)).unwrap();
        assert_eq!(args.string("command"), Some("ls"));
        assert_eq!(args.string("shell"), Some("bash"));
        assert_eq!(args.integer("timeout"), Some(30));
        assert_eq!(args.boolean("verbose"), Some(false));
        assert_eq!(args.number("ratio"), None, "no default, so nothing");
        assert_eq!(args.array("names"), None);
        let all = schema()
            .validate(&json(r#"{"command":"x","shell":"sh","timeout":5,"ratio":0.5,"verbose":true,"names":["a","bc"]}"#))
            .unwrap();
        assert_eq!(
            (
                all.string("shell"),
                all.integer("timeout"),
                all.number("ratio"),
                all.boolean("verbose")
            ),
            (Some("sh"), Some(5), Some(0.5), Some(true))
        );
        assert_eq!(all.array("names").unwrap().len(), 2);
    }

    #[test]
    fn the_bounds_are_inclusive_at_both_ends() {
        let s = schema();
        for ok in [
            r#"{"command":"x","timeout":1}"#,
            r#"{"command":"x","timeout":600}"#,
            r#"{"command":"x","ratio":0}"#,
            r#"{"command":"x","ratio":1}"#,
            r#"{"command":"x","ratio":1.0}"#,
        ] {
            assert!(s.validate(&json(ok)).is_ok(), "{ok}");
        }
        for bad in [
            r#"{"command":"x","timeout":0}"#,
            r#"{"command":"x","timeout":601}"#,
            r#"{"command":"x","ratio":-0.1}"#,
            r#"{"command":"x","ratio":1.1}"#,
        ] {
            assert!(s.validate(&json(bad)).is_err(), "{bad}");
        }
        let long = format!(r#"{{"command":"{}"}}"#, "a".repeat(100));
        assert!(s.validate(&json(&long)).is_ok());
        let too_long = format!(r#"{{"command":"{}"}}"#, "a".repeat(101));
        assert!(s.validate(&json(&too_long)).is_err());
    }

    #[test]
    fn every_problem_is_reported_at_once_with_its_path() {
        let found = problems(
            r#"{"timeout":"ten","shell":"zsh","verbose":"yes","extra":1,"names":["ok","toolong",5,"fine"]}"#,
        );
        assert_eq!(found.len(), 8, "{found:#?}");
        assert!(found[0].starts_with("`command`: is required"), "{}", found[0]);
        assert!(found.iter().any(|p| p.contains("`timeout`")
            && p.contains("expected integer from 1 to 600")
            && p.contains("the string \"ten\"")));
        assert!(found.iter().any(|p| p.contains("`shell`")
            && p.contains("must be one of \"bash\", \"sh\"")
            && p.contains("\"zsh\"")));
        assert!(found.iter().any(|p| p.contains("`verbose`") && p.contains("expected a boolean")));
        assert!(found
            .iter()
            .any(|p| p.contains("`names`") && p.contains("has 4 items, over the limit of 3")));
        assert!(found.iter().any(|p| p.contains("`extra`")
            && p.contains("is not a parameter")
            && p.contains("command, shell, timeout")));
    }

    #[test]
    fn items_of_an_array_are_reported_by_position() {
        let found = problems(r#"{"command":"x","names":["ok","toolong",5]}"#);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(
            found[0].starts_with("`names[1]`: is 7 bytes, over the limit of 5"),
            "{}",
            found[0]
        );
        assert!(
            found[1].starts_with("`names[2]`: expected string, at most 5 bytes, got the integer 5"),
            "{}",
            found[1]
        );
    }

    #[test]
    fn strict_types_a_number_in_a_string_is_not_a_number() {
        for (text, needle) in [
            (r#"{"command":1}"#, "got the integer 1"),
            (r#"{"command":"x","timeout":"5"}"#, "the string \"5\""),
            (r#"{"command":"x","timeout":5.5}"#, "the number 5.5"),
            (r#"{"command":"x","timeout":true}"#, "got true"),
            (r#"{"command":"x","verbose":"true"}"#, "the string \"true\""),
            (r#"{"command":"x","verbose":1}"#, "the integer 1"),
            (r#"{"command":"x","ratio":"0.5"}"#, "the string \"0.5\""),
            (r#"{"command":"x","names":"a"}"#, "the string \"a\""),
            (r#"{"command":{"a":1}}"#, "an object"),
            (r#"{"command":["a"]}"#, "an array of 1 items"),
            (r#"{"command":null}"#, "null"),
        ] {
            let found = problems(text);
            assert!(found.iter().any(|p| p.contains(needle)), "{text}: {found:?}");
        }
    }

    #[test]
    fn a_whole_number_written_as_a_float_is_an_integer_and_a_fraction_is_not() {
        let s = schema();
        let args = s.validate(&json(r#"{"command":"x","timeout":10.0}"#)).unwrap();
        assert_eq!(args.integer("timeout"), Some(10));
        assert!(s.validate(&json(r#"{"command":"x","timeout":10.5}"#)).is_err());
        assert!(s.validate(&json(r#"{"command":"x","timeout":1e30}"#)).is_err());
        let args = s.validate(&json(r#"{"command":"x","ratio":1}"#)).unwrap();
        assert_eq!(args.number("ratio"), Some(1.0), "an integer is a number");
    }

    #[test]
    fn a_float_too_big_for_an_integer_is_refused_even_when_the_range_is_the_whole_type() {
        // Without its own check, 1e30 would saturate to the largest integer and be accepted.
        let s = Schema::new(vec![Param::required("n", "d", Kind::integer(i64::MIN, i64::MAX))])
            .unwrap();
        assert!(s.validate(&json(r#"{"n":1e30}"#)).is_err());
        assert!(s.validate(&json(r#"{"n":-1e30}"#)).is_err());
        assert_eq!(
            s.validate(&json(r#"{"n":9e18}"#)).unwrap().integer("n"),
            Some(9_000_000_000_000_000_000)
        );
        assert_eq!(
            s.validate(&json(r#"{"n":-9223372036854775808}"#)).unwrap().integer("n"),
            Some(i64::MIN)
        );
    }

    #[test]
    fn null_means_left_out_for_an_optional_parameter_only() {
        let s = schema();
        let args = s
            .validate(&json(r#"{"command":"x","timeout":null,"ratio":null,"shell":null}"#))
            .unwrap();
        assert_eq!(
            (args.integer("timeout"), args.string("shell"), args.number("ratio")),
            (Some(30), Some("bash"), None)
        );
        assert!(s.validate(&json(r#"{"command":null}"#)).is_err());
    }

    #[test]
    fn an_empty_required_string_is_refused_and_an_empty_optional_one_is_not() {
        let found = problems(r#"{"command":""}"#);
        assert_eq!(found, vec!["`command`: must not be empty"]);
        let s = Schema::new(vec![
            Param::required("text", "t", Kind::string(10)),
            Param::required("two", "t", Kind::String { min_len: 2, max_len: 5, one_of: vec![] }),
        ])
        .unwrap();
        assert!(s.validate(&json(r#"{"text":"","two":"ab"}"#)).is_ok());
        let e = s.validate(&json(r#"{"text":"","two":"a"}"#)).unwrap_err();
        assert!(e[0].message.contains("1 bytes, under the minimum of 2"), "{e:?}");
    }

    #[test]
    fn arguments_that_are_not_an_object_are_refused() {
        for text in ["[]", "\"x\"", "5", "null", "true"] {
            let e = schema().validate(&json(text)).unwrap_err();
            assert_eq!(e.len(), 1);
            assert!(e[0].message.contains("must be a JSON object"), "{text}: {e:?}");
            assert!(e[0].path.is_empty());
        }
        let none = Schema::new(vec![]).unwrap();
        assert!(none.validate(&json("{}")).is_ok());
        let e = none.validate(&json(r#"{"a":1}"#)).unwrap_err();
        assert!(e[0].message.contains("takes none"), "{e:?}");
    }

    #[test]
    fn a_schema_is_checked_when_it_is_made() {
        let bad_name =
            Schema::new(vec![Param::required("Bad", "d", Kind::Boolean)]).unwrap_err().to_string();
        assert!(bad_name.contains("`Bad` is not valid"), "{bad_name}");
        for name in ["", "1a", "a-b", "a b", "é", &"a".repeat(65)] {
            assert!(
                Schema::new(vec![Param::required(name, "d", Kind::Boolean)]).is_err(),
                "{name:?}"
            );
        }
        for name in ["a", "_x", "a1", "snake_case_9", &"a".repeat(64)] {
            assert!(
                Schema::new(vec![Param::required(name, "d", Kind::Boolean)]).is_ok(),
                "{name:?}"
            );
        }
        let twice = Schema::new(vec![
            Param::required("a", "d", Kind::Boolean),
            Param::required("a", "d", Kind::Boolean),
        ])
        .unwrap_err()
        .to_string();
        assert!(twice.contains("`a` is there twice"), "{twice}");
        let default =
            Schema::new(vec![Param::optional("n", "d", Kind::integer(1, 5), Some(Value::Int(9)))])
                .unwrap_err()
                .to_string();
        assert!(
            default.contains("the default of `n`") && default.contains("outside the range"),
            "{default}"
        );
        let wrong_type = Schema::new(vec![Param::optional(
            "n",
            "d",
            Kind::integer(1, 5),
            Some(Value::String("x".into())),
        )]);
        assert!(wrong_type.is_err());
    }

    #[test]
    fn the_description_says_each_parameter_in_a_line() {
        let text = schema().describe();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0], "- command (string, 1 to 100 bytes, required): what to run");
        assert_eq!(
            lines[1],
            "- shell (one of \"bash\", \"sh\", optional, default \"bash\"): which shell"
        );
        assert_eq!(lines[2], "- timeout (integer from 1 to 600, optional, default 30): seconds");
        assert_eq!(lines[3], "- ratio (number from 0 to 1, optional): a number");
        assert_eq!(lines[4], "- verbose (boolean, optional, default false): a flag");
        assert_eq!(
            lines[5],
            "- names (array of string, at most 5 bytes (at most 3 items), optional): some names"
        );
        assert_eq!(Schema::new(vec![]).unwrap().describe(), "(no parameters)");
    }

    #[test]
    fn the_json_schema_has_types_bounds_enums_required_and_no_extras() {
        let value = schema().to_json_schema();
        let text = to_json(&value);
        assert_eq!(value.get("type").and_then(Value::as_str), Some("object"));
        assert_eq!(value.get("additionalProperties"), Some(&Value::Bool(false)));
        assert_eq!(to_json(value.get("required").unwrap()), r#"["command"]"#);
        let props = value.get("properties").unwrap();
        assert_eq!(
            to_json(props.get("shell").unwrap()),
            r#"{"type":"string","enum":["bash","sh"],"description":"which shell","default":"bash"}"#
        );
        assert_eq!(
            to_json(props.get("timeout").unwrap()),
            r#"{"type":"integer","minimum":1,"maximum":600,"description":"seconds","default":30}"#
        );
        assert_eq!(
            to_json(props.get("command").unwrap()),
            r#"{"type":"string","minLength":1,"maxLength":100,"description":"what to run"}"#
        );
        assert_eq!(
            to_json(props.get("names").unwrap()),
            r#"{"type":"array","items":{"type":"string","maxLength":5},"maxItems":3,"description":"some names"}"#
        );
        assert_eq!(
            to_json(props.get("verbose").unwrap()),
            r#"{"type":"boolean","description":"a flag","default":false}"#
        );
        assert_eq!(
            to_json(props.get("ratio").unwrap()),
            r#"{"type":"number","minimum":0.0,"maximum":1.0,"description":"a number"}"#
        );
        // What was written reads back.
        assert_eq!(parse(&text).unwrap(), value);
    }

    #[test]
    fn long_strings_are_quoted_short_in_messages() {
        let long = "x".repeat(500);
        let found = problems(&format!(r#"{{"command":"ok","timeout":"{long}"}}"#));
        let message = found.iter().find(|p| p.contains("`timeout`")).unwrap();
        assert!(message.contains(&format!("\"{}\"...", "x".repeat(40))), "{message}");
        assert!(
            message.len() < 200,
            "the message quotes the whole string: {} bytes",
            message.len()
        );
    }
}
