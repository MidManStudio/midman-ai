// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "lib.rs"
// ============================================================================
//! midman-sandbox: runs a command under supervision, with a policy, limits and a record of
//! what happened.
//!
//! - [`Policy`] says which programs may run, whether they may use the network, and which host
//!   paths they may see read-only.
//! - [`Limits`] says how long, how much CPU, memory, file size and output a command may use.
//! - [`Sandbox`] runs a [`Spec`] under both and returns an [`Outcome`]: how it ended
//!   ([`Finish`]), what it wrote, and the [`Event`]s of the supervisor.
//! - [`Backend::Plain`] supervises an ordinary process and is **not** an isolation boundary.
//!   [`Backend::Bubblewrap`] runs it in a minimal root with namespaces of its own, through
//!   `bwrap`, and is one where the kernel allows it.
//!
//! Linux only: it uses `prlimit` (util-linux), `bwrap` for the second backend, `/proc` and the
//! shell's `kill`.
//!
//! ```
//! use midman_sandbox::{Backend, Limits, Network, Policy, Sandbox, Spec};
//!
//! let mut policy = Policy::new(&["echo"]);
//! policy.network = Network::Allowed; // the plain backend cannot deny it
//! let sandbox = Sandbox::new(policy, Limits::default(), Backend::Plain).unwrap();
//! let outcome = sandbox.run(&Spec::new("echo", &["hello", "$(not run)"])).unwrap();
//! assert!(outcome.success());
//! assert_eq!(outcome.stdout_text(), "hello $(not run)\n");
//! ```

mod audit;
mod command;
mod limits;
mod policy;
mod run;
mod scratch;
mod workspace;

pub use audit::{Event, EventKind, Finish, Stream};
pub use limits::Limits;
pub use policy::{Backend, Network, Policy};
pub use run::{Outcome, Sandbox, Spec};
pub use workspace::{Entry, EntryKind, Workspace};
