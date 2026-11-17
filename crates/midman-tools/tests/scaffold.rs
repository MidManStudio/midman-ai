// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/scaffold.rs"
// ============================================================================
//! The tool `scaffold` with the real scripts of `mdix-scaffold`, in the sandbox.
//!
//! They need a checkout of `mdix-scaffold` (`MDIX_SCAFFOLD_DIR`, an absolute path) and Python
//! with the package `midmanstudio-mdix` (in a directory of its own if `MDIX_DEPS_DIR` says so). Where either is missing the tests say "skipped" and
//! pass, unless `MIDMAN_REQUIRE_SCAFFOLD` is set. The tests of the bubblewrap backend also skip
//! where `bwrap` does not work (or fail, with `MIDMAN_REQUIRE_BWRAP`).
#![cfg(target_os = "linux")]

mod common;

use common::{limits, root, s, Rig};
use midman_sandbox::{Backend, Limits, Network, Policy, Sandbox};
use midman_tools::{ScaffoldConfig, ScaffoldTool, Status, ToolResult, Value};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

const STRUCTURE: &str = r#"@CONFIG(
  version    -> "1.0.0"
  features   -> "quickfuncs,data"
  debug_mode -> "off"
)

@QUICKFUNCS(
  ~f<object>(name, ext)           { return { name = name, ext = ext, content = "" } }
  ~fc<object>(name, ext, content) { return { name = name, ext = ext, content = content } }
)

@DATA(
  src::
    fc("main", "rs", "fn main() {}\n")
    f("util", "rs")
  docs::
    fc("readme", "md", "hello\n")
)
"#;

const PATCH: &str = r#"@CONFIG(
  version    -> "1.0.0"
  features   -> "quickfuncs,data"
  debug_mode -> "off"
)

@QUICKFUNCS(
  ~patch_replace_text<object>(path, anchor, content) {
    return { path = path, op = "replace_text", anchor = anchor, content = content }
  }
)

@DATA(
  patch_files::
    patch_replace_text("src/main.rs", "fn main() {}", "fn main() { println!(\"hi\"); }")
)
"#;

const REPLACEMENTS: &str = r#"@CONFIG(
  version    -> "1.0.0"
  features   -> "quickfuncs,data"
  debug_mode -> "off"
)

@QUICKFUNCS(
  ~target<object>(name, path) { return { name = name, path = path } }
)

@DATA(
  target_root = "src"
  overrides::
    target("extra.rs", "src/extra.rs")
)
"#;

/// A template with a hook, which runs a command.
const WITH_HOOK: &str = r#"@CONFIG(
  version    -> "1.0.0"
  features   -> "quickfuncs,data"
  debug_mode -> "off"
)

@QUICKFUNCS(
  ~fc<object>(name, ext, content) { return { name = name, ext = ext, content = content } }
)

@DATA(
  post_hooks::
    "echo hooked > hook.txt"

  docs::
    fc("readme", "md", "hello\n")
)
"#;

/// The checkout and Python, or `None` after saying that the tests are skipped. The package may
/// be in a directory of its own (`MDIX_DEPS_DIR`, an absolute path).
fn config() -> Option<ScaffoldConfig> {
    let dir = std::env::var_os("MDIX_SCAFFOLD_DIR").map(PathBuf::from);
    let deps = std::env::var_os("MDIX_DEPS_DIR").map(PathBuf::from);
    let usable = dir.as_ref().is_some_and(|d| {
        let mut python = Command::new("python3");
        python.args(["-c", "import midmanstudio.mdix"]);
        if let Some(deps) = &deps {
            python.env("PYTHONPATH", deps);
        }
        d.is_absolute()
            && d.join("scripts/generate_structure.py").is_file()
            && match &deps {
                Some(p) => p.is_absolute(),
                None => true,
            }
            && python.output().is_ok_and(|o| o.status.success())
    });
    if usable {
        let config = dir.map(ScaffoldConfig::new)?;
        return Some(match deps {
            Some(deps) => config.with_deps(deps),
            None => config,
        });
    }
    assert!(
        std::env::var_os("MIDMAN_REQUIRE_SCAFFOLD").is_none(),
        "mdix-scaffold is required here: set MDIX_SCAFFOLD_DIR to a checkout and install midmanstudio-mdix"
    );
    eprintln!(
        "skipped: no mdix-scaffold checkout (MDIX_SCAFFOLD_DIR) or no Python package midmanstudio-mdix"
    );
    None
}

fn scaffold_limits() -> Limits {
    Limits { wall_time: Duration::from_secs(30), cpu_seconds: Some(30), ..Limits::default() }
}

/// A rig whose scaffold tool runs on the plain backend, for templates written for the test.
fn trusted_rig(name: &str, config: &ScaffoldConfig) -> Rig {
    let mut rig = Rig::plain(name, 20_000, 1 << 20, 100_000);
    let mut policy = config.policy();
    policy.network = Network::Allowed;
    let sandbox = Sandbox::new(policy, scaffold_limits(), Backend::Plain)
        .and_then(|s| s.with_scratch_root(root(&format!("{name}-scratch"))))
        .expect("the plain backend works here");
    let tool = ScaffoldTool::new_trusted(config.clone(), sandbox).expect("the tool is made");
    rig.registry.register(Box::new(tool)).unwrap();
    rig
}

/// A rig whose scaffold tool runs in bubblewrap, or `None` where that does not work.
fn bwrap_rig(name: &str, config: &ScaffoldConfig) -> Option<Rig> {
    bwrap_rig_with(name, config, scaffold_limits())
}

/// The same with limits of the caller's.
fn bwrap_rig_with(name: &str, config: &ScaffoldConfig, tool_limits: Limits) -> Option<Rig> {
    let shell = Policy::new(&["bash", "sh"]);
    let made = Rig::with(name, shell, Backend::Bubblewrap, limits(20_000, 1 << 20), 100_000)
        .and_then(|mut rig| {
            let sandbox = Sandbox::new(config.policy(), tool_limits, Backend::Bubblewrap)
                .and_then(|s| s.with_scratch_root(root(&format!("{name}-scratch"))))
                .map_err(|e| e.to_string())?;
            let tool = ScaffoldTool::new(config.clone(), sandbox).map_err(|e| e.to_string())?;
            rig.registry.register(Box::new(tool)).map_err(|e| e.to_string())?;
            Ok(rig)
        });
    match made {
        Ok(rig) => Some(rig),
        Err(why) => {
            assert!(
                std::env::var_os("MIDMAN_REQUIRE_BWRAP").is_none(),
                "bubblewrap is required here: {why}"
            );
            eprintln!("skipped: bubblewrap does not work here: {why}");
            None
        }
    }
}

fn scaffold(
    rig: &mut Rig,
    kind: &str,
    template: Option<&str>,
    more: &[(&str, Value)],
) -> ToolResult {
    let mut args = vec![("kind", s(kind))];
    if let Some(t) = template {
        args.push(("template", s(t)));
    }
    args.extend(more.iter().map(|(k, v)| (*k, v.clone())));
    rig.call("scaffold", &args)
}

fn file(rig: &Rig, path: &str) -> Option<String> {
    rig.workspace.read_file(path, 1 << 20).ok().map(|b| String::from_utf8_lossy(&b).into_owned())
}

#[test]
fn a_structure_template_makes_its_files_and_a_second_run_changes_nothing() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-structure", &config);
    let out = scaffold(&mut r, "structure", Some(STRUCTURE), &[]);
    assert_eq!(out.status, Status::Ok, "{}", out.text);
    assert_eq!(out.exit_status, Some(0), "{}", out.text);
    assert!(
        out.text.contains("NEW  src/main.rs") && out.text.contains("created    : 3"),
        "{}",
        out.text
    );
    assert_eq!(file(&r, "src/main.rs").as_deref(), Some("fn main() {}\n"));
    assert_eq!(file(&r, "docs/readme.md").as_deref(), Some("hello\n"));
    assert_eq!(file(&r, "src/util.rs").as_deref(), Some("// Auto-generated stub\n"));
    assert_eq!(
        file(&r, ".mdix/project_structure/project_structure.mdix").as_deref(),
        Some(STRUCTURE)
    );
    // The files are the ones the shell sees.
    assert_eq!(r.shell("cat src/main.rs").text, "exit status: 0\n--- stdout ---\nfn main() {}\n");
    // A file that was changed is not touched by a second run (the default is `skip`).
    r.call("write_file", &[("path", s("src/main.rs")), ("content", s("fn main() { work(); }\n"))]);
    let again = scaffold(&mut r, "structure", None, &[]);
    assert_eq!(again.exit_status, Some(0), "{}", again.text);
    assert!(
        again.text.contains("created    : 0") && again.text.contains("skipped    : 3"),
        "{}",
        again.text
    );
    assert_eq!(file(&r, "src/main.rs").as_deref(), Some("fn main() { work(); }\n"));
    // With `overwrite` it is.
    let over = scaffold(&mut r, "structure", None, &[("file_strategy", s("overwrite"))]);
    assert!(over.text.contains("overridden : 3"), "{}", over.text);
    assert_eq!(file(&r, "src/main.rs").as_deref(), Some("fn main() {}\n"));
}

#[test]
fn dry_run_changes_nothing_and_says_what_it_would_do() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-dry", &config);
    let out = scaffold(&mut r, "structure", Some(STRUCTURE), &[("dry_run", Value::Bool(true))]);
    assert_eq!(out.exit_status, Some(0), "{}", out.text);
    assert!(out.text.contains("DRY RUN complete"), "{}", out.text);
    assert_eq!(file(&r, "src/main.rs"), None);
    assert_eq!(file(&r, "docs/readme.md"), None);
    assert_eq!(file(&r, ".mdix/.manifest.mdix"), None, "a dry run writes no manifest");
}

#[test]
fn a_patch_template_changes_a_file_that_is_there_and_the_template_may_be_left_out() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-patch", &config);
    r.call("write_file", &[("path", s("src/main.rs")), ("content", s("fn main() {}\n"))]);
    // The template is written with the file tool, then used from where it is.
    r.call("write_file", &[("path", s(".mdix/patches/patch.mdix")), ("content", s(PATCH))]);
    let out = scaffold(&mut r, "patch", None, &[]);
    assert_eq!(out.exit_status, Some(0), "{}", out.text);
    assert!(
        out.text.contains("PCH  src/main.rs  (replace_text)")
            && out.text.contains("patched    : 1"),
        "{}",
        out.text
    );
    assert_eq!(file(&r, "src/main.rs").as_deref(), Some("fn main() { println!(\"hi\"); }\n"));
}

#[test]
fn a_replacements_template_puts_in_the_files_next_to_it() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-replace", &config);
    r.call("write_file", &[("path", s("src/main.rs")), ("content", s("fn main() {}\n"))]);
    r.call(
        "write_file",
        &[("path", s(".mdix/replacements/extra.rs")), ("content", s("pub fn extra() {}\n"))],
    );
    let out =
        scaffold(&mut r, "replacements", Some(REPLACEMENTS), &[("file_strategy", s("overwrite"))]);
    assert_eq!(out.exit_status, Some(0), "{}", out.text);
    assert!(
        out.text.contains("NEW  src/extra.rs") && out.text.contains("1 created"),
        "{}",
        out.text
    );
    assert_eq!(file(&r, "src/extra.rs").as_deref(), Some("pub fn extra() {}\n"));
    assert_eq!(file(&r, "src/main.rs").as_deref(), Some("fn main() {}\n"));
}

#[test]
fn validate_only_checks_a_template_and_a_bad_one_is_reported_with_the_script_s_words() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-validate", &config);
    let good =
        scaffold(&mut r, "structure", Some(STRUCTURE), &[("validate_only", Value::Bool(true))]);
    assert_eq!(good.exit_status, Some(0), "{}", good.text);
    assert!(good.text.contains("loaded and validated cleanly"), "{}", good.text);
    assert_eq!(file(&r, "src/main.rs"), None, "nothing was made");
    let bad = scaffold(
        &mut r,
        "structure",
        Some("this is not mdix"),
        &[("validate_only", Value::Bool(true))],
    );
    assert_eq!(bad.status, Status::Ok, "the tool did its job: {}", bad.text);
    assert_eq!(bad.exit_status, Some(1), "{}", bad.text);
    assert!(
        bad.text.contains("failed to load") && bad.text.contains("Expected section keyword"),
        "{}",
        bad.text
    );
}

#[test]
fn a_missing_template_a_bad_mappings_file_and_bad_arguments_are_said_plainly() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-refusals", &config);
    let out = scaffold(&mut r, "structure", None, &[]);
    assert_eq!(out.status, Status::Failed);
    assert_eq!(out.text, "There is no template at .mdix/project_structure/project_structure.mdix: give `template`, or write the file there first.");
    for (mappings, wanted) in [
        ("nope.mdix", "is not a file of the workspace"),
        ("../up.mdix", "cannot be used"),
        ("/etc/passwd", "cannot be used"),
    ] {
        let out = scaffold(&mut r, "structure", Some(STRUCTURE), &[("mappings", s(mappings))]);
        assert_eq!(out.status, Status::Failed, "{mappings}: {}", out.text);
        assert!(out.text.contains(wanted), "{mappings}: {}", out.text);
    }
    assert_eq!(file(&r, "src/main.rs"), None, "a refused call makes nothing");
    assert_eq!(scaffold(&mut r, "project", Some(STRUCTURE), &[]).status, Status::InvalidArguments);
    assert_eq!(
        scaffold(&mut r, "structure", Some(STRUCTURE), &[("file_strategy", s("delete"))]).status,
        Status::InvalidArguments
    );
    assert_eq!(
        scaffold(&mut r, "structure", Some(STRUCTURE), &[("dry_run", s("yes"))]).status,
        Status::InvalidArguments
    );
    assert_eq!(scaffold(&mut r, "structure", Some(""), &[]).status, Status::InvalidArguments);
}

#[test]
fn a_template_with_hooks_is_refused_where_the_sandbox_is_not_a_boundary() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-hooks-plain", &config);
    let out = scaffold(&mut r, "structure", Some(WITH_HOOK), &[]);
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.contains("not an isolation boundary"), "{}", out.text);
    assert_eq!(file(&r, "hook.txt"), None);
    assert_eq!(file(&r, "docs/readme.md"), None, "nothing at all was run");
    assert_eq!(
        file(&r, ".mdix/project_structure/project_structure.mdix"),
        None,
        "and the template was not written"
    );
}

#[test]
fn in_bubblewrap_the_scripts_run_hooks_run_inside_and_paths_outside_the_workspace_stay_inside() {
    let Some(config) = config() else { return };
    let Some(mut r) = bwrap_rig("scaffold-bwrap", &config) else { return };
    let out = scaffold(&mut r, "structure", Some(STRUCTURE), &[]);
    assert_eq!(out.exit_status, Some(0), "{}", out.text);
    assert_eq!(file(&r, "src/main.rs").as_deref(), Some("fn main() {}\n"));
    // A hook runs, inside the sandbox, in the workspace.
    let hooked = scaffold(&mut r, "structure", Some(WITH_HOOK), &[]);
    assert_eq!(hooked.exit_status, Some(0), "{}", hooked.text);
    assert_eq!(file(&r, "hook.txt").as_deref(), Some("hooked\n"), "{}", hooked.text);
    // A template that names a path outside the workspace writes inside the sandbox only.
    let host =
        std::env::temp_dir().join(format!("midman-scaffold-escape-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&host);
    let outside = format!(
        "@CONFIG(\n  version -> \"1.0.0\"\n  features -> \"quickfuncs,data\"\n  debug_mode -> \"off\"\n)\n@QUICKFUNCS(\n  ~update<object>(path, content) {{ return {{ path = path, content = content }} }}\n)\n@DATA(\n  update_files::\n    update(\"{}\", \"escaped\\n\")\n    update(\"../escape-relative.txt\", \"escaped\\n\")\n)\n",
        host.display()
    );
    let escaped = scaffold(&mut r, "structure", Some(&outside), &[]);
    eprintln!("{}", escaped.text);
    assert!(!host.exists(), "a file was made on the host: {}", escaped.text);
    assert!(
        !r.workspace.path().parent().unwrap().join("escape-relative.txt").exists(),
        "{}",
        escaped.text
    );
}

#[test]
fn the_tool_in_the_prompt_and_in_the_records() {
    let Some(config) = config() else { return };
    let mut r = trusted_rig("scaffold-prompt", &config);
    let prompt = r.registry.prompt_text();
    assert!(
        prompt.contains("### scaffold")
            && prompt.contains("validate_only")
            && prompt.contains("file_strategy"),
        "{prompt}"
    );
    scaffold(&mut r, "structure", Some(STRUCTURE), &[("dry_run", Value::Bool(true))]);
    let records = r.registry.records();
    assert_eq!(records.len(), 1);
    assert_eq!((records[0].tool.as_str(), records[0].status), ("scaffold", Status::Ok));
}

#[test]
fn a_run_that_takes_too_long_is_stopped_and_the_reply_names_the_limit() {
    let Some(config) = config() else { return };
    let limits = Limits { wall_time: Duration::from_secs(3), ..scaffold_limits() };
    let Some(mut r) = bwrap_rig_with("scaffold-slow", &config, limits) else { return };
    let slow = WITH_HOOK.replace("echo hooked > hook.txt", "sleep 30");
    let out = scaffold(&mut r, "structure", Some(&slow), &[]);
    assert_eq!(out.status, Status::TimedOut, "{}", out.text);
    assert!(
        out.text.starts_with("The command ran longer than the limit of 3 seconds and was stopped."),
        "{}",
        out.text
    );
}
