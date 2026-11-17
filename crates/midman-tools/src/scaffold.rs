// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "scaffold.rs"
// ============================================================================
//! The tool `scaffold`: runs `mdix-scaffold` on a template, in a sandbox, on the workspace.
//!
//! `mdix-scaffold` is the project's own tool for making a project's structure, patching its
//! files and dropping files in from a template (`.mdix`). This does not reimplement it: the
//! tool writes the template to the fixed path its kind has, and runs the real
//! `scripts/generate_structure.py` of a checkout of it with Python, with the workspace as the
//! working directory. A template can name any path and can run commands (`pre_hooks` and
//! `post_hooks`), and a model writes it, so the tool takes only a sandbox that is an isolation
//! boundary (see [`ScaffoldTool::new`]).

use crate::builtin::{need, shell_result, MAX_FILE_BYTES};
use crate::json::Value;
use crate::schema::{Args, Kind, Param, Schema};
use crate::tool::{Env, Tool, ToolResult, ToolSpec};
use midman_foundation::{Error, Result};
use midman_sandbox::{Backend, EntryKind, Policy, Sandbox, Spec};
use std::path::PathBuf;

/// The longest template the tool takes.
pub const MAX_TEMPLATE_BYTES: usize = 256 * 1024;

/// The script of a checkout of `mdix-scaffold` that does the work.
const SCRIPT: &str = "scripts/generate_structure.py";

/// The kinds of template, with the fixed path each has in a project.
const KINDS: [(&str, &str); 3] = [
    ("structure", ".mdix/project_structure/project_structure.mdix"),
    ("patch", ".mdix/patches/patch.mdix"),
    ("replacements", ".mdix/replacements/replacements.mdix"),
];

/// The fixed path of a kind of template, relative to the workspace.
pub fn template_path(kind: &str) -> Option<&'static str> {
    KINDS.iter().find(|(name, _)| *name == kind).map(|(_, path)| *path)
}

/// Whether a template has hooks: commands that the script runs before and after its work.
/// The words are looked for anywhere in the text, so a comment that mentions them counts.
pub fn has_hooks(template: &str) -> bool {
    template.contains("pre_hooks") || template.contains("post_hooks")
}

/// Where `mdix-scaffold` and its Python package are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScaffoldConfig {
    /// A checkout of `mdix-scaffold` (an absolute path, with `scripts/generate_structure.py`).
    pub scaffold_dir: PathBuf,
    /// The Python program, as the policy lists it.
    pub python: String,
    /// A directory with the `midmanstudio-mdix` package in it, if it is not installed where
    /// Python looks (`pip install --target DIR midmanstudio-mdix`). Absolute.
    pub deps_dir: Option<PathBuf>,
}

impl ScaffoldConfig {
    /// A configuration for a checkout, with `python3` and the package installed system-wide.
    pub fn new(scaffold_dir: impl Into<PathBuf>) -> ScaffoldConfig {
        ScaffoldConfig {
            scaffold_dir: scaffold_dir.into(),
            python: "python3".to_string(),
            deps_dir: None,
        }
    }

    /// The same with the package in `dir`.
    pub fn with_deps(mut self, dir: impl Into<PathBuf>) -> ScaffoldConfig {
        self.deps_dir = Some(dir.into());
        self
    }

    /// The policy a sandbox needs to run the script: Python, no network, and the checkout and
    /// the package directory shown read-only.
    pub fn policy(&self) -> Policy {
        let mut policy = Policy::new(&[self.python.as_str()]);
        policy.read_only_paths.push(self.scaffold_dir.clone());
        if let Some(dir) = &self.deps_dir {
            policy.read_only_paths.push(dir.clone());
        }
        policy
    }

    fn script(&self) -> PathBuf {
        self.scaffold_dir.join(SCRIPT)
    }
}

/// What the model asked for, as flags of the script.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Run<'a> {
    template: &'a str,
    dry_run: bool,
    validate_only: bool,
    file_strategy: &'a str,
    mappings: Option<&'a str>,
}

/// The arguments of the script. Each is one argument of the command: nothing is read by a
/// shell.
fn script_args(script: &str, run: &Run<'_>) -> Vec<String> {
    let mut args = vec![script.to_string(), "--template".to_string(), run.template.to_string()];
    if run.dry_run {
        args.push("--dry-run".to_string());
    }
    if run.validate_only {
        args.push("--validate-only".to_string());
    }
    args.push("--file-strategy".to_string());
    args.push(run.file_strategy.to_string());
    if let Some(m) = run.mappings {
        args.push("--mappings".to_string());
        args.push(m.to_string());
    }
    args
}

/// Runs `mdix-scaffold` on a template in the workspace.
pub struct ScaffoldTool {
    spec: ToolSpec,
    config: ScaffoldConfig,
    sandbox: Sandbox,
}

impl ScaffoldTool {
    /// The tool, for templates a model writes. The sandbox must be bubblewrap, because a
    /// template can name any path and run commands, and only that backend is an isolation
    /// boundary; it must allow the Python of the configuration and show the checkout (and the
    /// package directory) read-only, which [`ScaffoldConfig::policy`] does.
    ///
    /// # Errors
    ///
    /// Returns an error naming what is wrong: the backend, the script missing, a path that is
    /// not absolute, a program or a path the policy does not have.
    pub fn new(config: ScaffoldConfig, sandbox: Sandbox) -> Result<ScaffoldTool> {
        if sandbox.backend() != Backend::Bubblewrap {
            return Err(Error::invalid(
                "scaffold runs templates that a model writes, which can name any path and run commands: it needs a sandbox with the bubblewrap backend (use `ScaffoldTool::new_trusted` for templates you wrote yourself)",
            ));
        }
        ScaffoldTool::build(config, sandbox)
    }

    /// The tool for templates you wrote yourself, with any backend. The plain backend is not an
    /// isolation boundary and cannot deny the network (its policy has to say `Network::Allowed`),
    /// so with it a template with hooks is refused when the tool is called, and a template can
    /// still write where its paths say.
    ///
    /// # Errors
    ///
    /// Returns an error as [`ScaffoldTool::new`] does, except for the backend.
    pub fn new_trusted(config: ScaffoldConfig, sandbox: Sandbox) -> Result<ScaffoldTool> {
        ScaffoldTool::build(config, sandbox)
    }

    fn build(config: ScaffoldConfig, sandbox: Sandbox) -> Result<ScaffoldTool> {
        if !config.scaffold_dir.is_absolute()
            || config.deps_dir.as_ref().is_some_and(|d| !d.is_absolute())
        {
            return Err(Error::invalid("the paths of a scaffold configuration must be absolute"));
        }
        if !config.script().is_file() {
            return Err(Error::invalid(format!(
                "there is no {SCRIPT} in {}",
                config.scaffold_dir.display()
            )));
        }
        let policy = sandbox.policy();
        if !policy.allowed_programs.contains(&config.python) {
            return Err(Error::invalid(format!(
                "the policy of the sandbox does not allow `{}`",
                config.python
            )));
        }
        if sandbox.backend() == Backend::Bubblewrap {
            for dir in std::iter::once(&config.scaffold_dir).chain(config.deps_dir.iter()) {
                if !policy.read_only_paths.contains(dir) {
                    return Err(Error::invalid(format!(
                        "the policy of the sandbox does not show {} read-only",
                        dir.display()
                    )));
                }
            }
        }
        let schema = Schema::new(vec![
            Param::required(
                "kind",
                "Which template: `structure` (makes directories and files), `patch` (changes files that are there) or `replacements` (puts files from .mdix/replacements/ into the project).",
                Kind::one_of(&KINDS.map(|(name, _)| name)),
            ),
            Param::optional(
                "template",
                "The text of the .mdix template. It is written to the fixed path of its kind. If it is left out, the file that is at that path is used (a `replacements` template goes with the files you wrote next to it).",
                Kind::non_empty_string(MAX_TEMPLATE_BYTES),
                None,
            ),
            Param::optional(
                "dry_run",
                "If true, nothing in the project is changed and the reply says what would be.",
                Kind::Boolean,
                Some(Value::Bool(false)),
            ),
            Param::optional(
                "validate_only",
                "If true, the template is only read and checked, and nothing is done.",
                Kind::Boolean,
                Some(Value::Bool(false)),
            ),
            Param::optional(
                "file_strategy",
                "What to do with a file that is there already: skip it, overwrite it, back it up first, or rename the new one.",
                Kind::one_of(&["skip", "overwrite", "backup", "rename"]),
                Some(Value::String("skip".to_string())),
            ),
            Param::optional(
                "mappings",
                "A file of the workspace with values for [[key]] in the template.",
                Kind::non_empty_string(4096),
                None,
            ),
        ])
        .expect("the schema of `scaffold` is valid");
        let description = "Run mdix-scaffold on a template: make a project's structure, patch its files or put files in from .mdix/replacements/. A template is a DixScript (.mdix) text. Nothing is changed that the template does not name, files that are there are skipped unless file_strategy says otherwise, and running it twice does the same as once. Use dry_run first to see what it would do.";
        Ok(ScaffoldTool {
            spec: ToolSpec::new("scaffold", description, schema)
                .expect("the name `scaffold` is valid"),
            config,
            sandbox,
        })
    }
}

impl Tool for ScaffoldTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult {
        let kind = match need(args, "kind") {
            Ok(k) => k,
            Err(result) => return result,
        };
        let Some(path) = template_path(kind) else {
            return ToolResult::invalid(format!("`{kind}` is not a kind of template"));
        };
        let text = match args.string("template") {
            Some(text) => text.to_string(),
            None => match env.workspace.read_file(path, MAX_FILE_BYTES) {
                Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                Err(_) => {
                    return ToolResult::failed(format!(
                        "There is no template at {path}: give `template`, or write the file there first."
                    ));
                }
            },
        };
        if self.sandbox.backend() == Backend::Plain && has_hooks(&text) {
            return ToolResult::failed(
                "The template has hooks (pre_hooks or post_hooks), which run commands, and this tool's sandbox is not an isolation boundary, so it is not run. Take the hooks out and run the commands with the shell tool.",
            );
        }
        if let Some(given) = args.string("template") {
            if let Err(e) = env.workspace.write_file(path, given.as_bytes()) {
                return ToolResult::failed(format!(
                    "The template could not be written to {path}: {e}"
                ));
            }
        }
        let mappings = args.string("mappings");
        if let Some(m) = mappings {
            match env.workspace.kind(m) {
                Ok(Some(EntryKind::File)) => {}
                Ok(_) => {
                    return ToolResult::failed(format!(
                        "The mappings file {m} is not a file of the workspace."
                    ))
                }
                Err(e) => {
                    return ToolResult::failed(format!("The mappings file {m} cannot be used: {e}"))
                }
            }
        }
        let script = self.config.script();
        let run = Run {
            template: path,
            dry_run: args.boolean("dry_run").unwrap_or(false),
            validate_only: args.boolean("validate_only").unwrap_or(false),
            file_strategy: args.string("file_strategy").unwrap_or("skip"),
            mappings,
        };
        let mut spec = Spec {
            program: self.config.python.clone(),
            args: script_args(&script.to_string_lossy(), &run),
            ..Spec::default()
        };
        spec.env.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());
        spec.env.insert("PYTHONIOENCODING".to_string(), "utf-8".to_string());
        if let Some(dir) = &self.config.deps_dir {
            spec.env.insert("PYTHONPATH".to_string(), dir.to_string_lossy().into_owned());
        }
        match self.sandbox.run_in(&spec, env.workspace) {
            Ok(outcome) => shell_result(
                &outcome,
                self.sandbox.limits().wall_time.as_secs(),
                self.sandbox.limits().max_output_bytes,
            ),
            Err(e) => ToolResult::failed(format!("The command could not be run: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_sandbox::Limits;

    /// A directory with a script in it, standing in for a checkout.
    fn fake_checkout(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("midman-scaffold-unit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("scripts")).unwrap();
        std::fs::write(dir.join(SCRIPT), "# stand-in\n").unwrap();
        dir
    }

    /// A plain sandbox: that backend cannot deny the network, so the policy says it may be used.
    fn plain(mut policy: Policy) -> Sandbox {
        policy.network = midman_sandbox::Network::Allowed;
        Sandbox::new(policy, Limits::default(), Backend::Plain)
            .expect("the plain backend works here")
    }

    #[test]
    fn each_kind_has_its_fixed_path_and_nothing_else_has() {
        assert_eq!(
            template_path("structure"),
            Some(".mdix/project_structure/project_structure.mdix")
        );
        assert_eq!(template_path("patch"), Some(".mdix/patches/patch.mdix"));
        assert_eq!(template_path("replacements"), Some(".mdix/replacements/replacements.mdix"));
        assert_eq!(template_path("Structure"), None);
        assert_eq!(template_path(""), None);
        assert_eq!(template_path("project_structure"), None);
    }

    #[test]
    fn hooks_are_found_anywhere_in_a_template() {
        assert!(has_hooks("@DATA(\n  pre_hooks = [\"x\"]\n)"));
        assert!(has_hooks("post_hooks"));
        assert!(has_hooks("// no pre_hooks here"));
        assert!(!has_hooks("@DATA(\n  project_name = \"x\"\n)"));
        assert!(!has_hooks("pre hooks and post-hooks"));
    }

    #[test]
    fn the_script_gets_one_argument_for_each_choice_and_in_a_fixed_order() {
        let base = Run {
            template: "t.mdix",
            dry_run: false,
            validate_only: false,
            file_strategy: "skip",
            mappings: None,
        };
        assert_eq!(
            script_args("/s.py", &base),
            ["/s.py", "--template", "t.mdix", "--file-strategy", "skip"]
        );
        let all = Run {
            dry_run: true,
            validate_only: true,
            file_strategy: "overwrite",
            mappings: Some("m.mdix"),
            ..base.clone()
        };
        assert_eq!(
            script_args("/s.py", &all),
            [
                "/s.py",
                "--template",
                "t.mdix",
                "--dry-run",
                "--validate-only",
                "--file-strategy",
                "overwrite",
                "--mappings",
                "m.mdix"
            ]
        );
        // A value that looks like a flag or a shell is still one argument.
        let odd = Run { mappings: Some("--prune; rm -rf /"), ..base };
        let args = script_args("/s.py", &odd);
        assert_eq!(args[args.len() - 2..], ["--mappings", "--prune; rm -rf /"]);
    }

    #[test]
    fn the_policy_allows_python_alone_with_no_network_and_shows_the_checkout_read_only() {
        let config = ScaffoldConfig::new("/opt/mdix-scaffold");
        let policy = config.policy();
        assert_eq!(policy.allowed_programs, ["python3"]);
        assert_eq!(policy.network, midman_sandbox::Network::Denied);
        assert_eq!(policy.read_only_paths, [PathBuf::from("/opt/mdix-scaffold")]);
        let with = ScaffoldConfig::new("/opt/mdix-scaffold").with_deps("/opt/deps").policy();
        assert_eq!(
            with.read_only_paths,
            [PathBuf::from("/opt/mdix-scaffold"), PathBuf::from("/opt/deps")]
        );
    }

    #[test]
    fn a_tool_for_model_templates_needs_bubblewrap_and_says_so() {
        let dir = fake_checkout("needs-bwrap");
        let config = ScaffoldConfig::new(dir);
        let err = match ScaffoldTool::new(config.clone(), plain(config.policy())) {
            Ok(_) => panic!("the plain backend was taken"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("needs a sandbox with the bubblewrap backend")
                && err.contains("new_trusted"),
            "{err}"
        );
        // For templates you wrote yourself it is allowed.
        assert!(ScaffoldTool::new_trusted(config.clone(), plain(config.policy())).is_ok());
    }

    #[test]
    fn a_configuration_that_cannot_work_is_refused_with_the_reason() {
        let dir = fake_checkout("refusals");
        let ok = ScaffoldConfig::new(&dir);
        let refuse = |config: ScaffoldConfig, policy: Policy| -> String {
            match ScaffoldTool::new_trusted(config, plain(policy)) {
                Ok(_) => panic!("accepted"),
                Err(e) => e.to_string(),
            }
        };
        assert!(
            refuse(ScaffoldConfig::new("relative/dir"), ok.policy()).contains("must be absolute")
        );
        assert!(refuse(ScaffoldConfig::new(&dir).with_deps("deps"), ok.policy())
            .contains("must be absolute"));
        let empty =
            std::env::temp_dir().join(format!("midman-scaffold-unit-empty-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        assert!(refuse(ScaffoldConfig::new(&empty), ScaffoldConfig::new(&empty).policy())
            .contains("there is no scripts/generate_structure.py"));
        assert!(refuse(ok.clone(), Policy::new(&["bash"])).contains("does not allow `python3`"));
    }

    #[test]
    fn the_schema_has_the_three_kinds_and_the_flags() {
        let dir = fake_checkout("schema");
        let config = ScaffoldConfig::new(dir);
        let tool = ScaffoldTool::new_trusted(config.clone(), plain(config.policy())).unwrap();
        let text = tool.spec().schema().describe();
        assert!(
            text.contains("kind (one of \"structure\", \"patch\", \"replacements\", required)"),
            "{text}"
        );
        assert!(text.contains("file_strategy (one of \"skip\", \"overwrite\", \"backup\", \"rename\", optional, default \"skip\")"), "{text}");
        for name in ["template", "dry_run", "validate_only", "mappings"] {
            assert!(text.contains(name), "{name}: {text}");
        }
        assert_eq!(tool.spec().name(), "scaffold");
    }
}
