// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "terminal.rs"
// ============================================================================
//! A terminal session as training text: the commands, what they printed and how they ended.

use midman_sandbox::{Finish, Outcome};

/// Starts the command of a turn. The same text as the tokenizer's special token.
pub const COMMAND: &str = "<|command|>";
/// Starts what the command printed.
pub const OUTPUT: &str = "<|output|>";
/// Starts the exit status.
pub const EXIT_STATUS: &str = "<|exit_status|>";

/// One command of a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    /// The command line.
    pub command: String,
    /// What it printed: standard output, then standard error.
    pub output: String,
    /// The exit status. A command that was ended by a signal, a timeout or a limit has the
    /// status a shell reports for it, 128 plus the signal (a timeout is 124, as `timeout`
    /// says), and a command that was refused is `-1`.
    pub exit_status: i32,
}

impl Turn {
    /// A turn from what the sandbox said about a command.
    pub fn from_outcome(command: &str, outcome: &Outcome) -> Turn {
        let exit_status = match &outcome.finish {
            Finish::Exited(code) => *code,
            Finish::Signaled(signal) => 128 + signal,
            Finish::TimedOut => 124,
            Finish::OutputLimit(_) => 141,
            Finish::Denied(_) => -1,
        };
        let mut output = outcome.stdout_text();
        output.push_str(&outcome.stderr_text());
        Turn { command: command.to_string(), output, exit_status }
    }

    /// The turn as text: the command, the output and the exit status, each after its token.
    pub fn render(&self) -> String {
        format!("{COMMAND}{}{OUTPUT}{}{EXIT_STATUS}{}", self.command, self.output, self.exit_status)
    }
}

/// A session as text: its turns, one after the other with nothing between them (the tokens
/// say where each part starts).
pub fn render_session(turns: &[Turn]) -> String {
    turns.iter().map(Turn::render).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_is_its_three_parts_after_their_tokens() {
        let turn = Turn { command: "ls -l".into(), output: "total 0\n".into(), exit_status: 0 };
        assert_eq!(turn.render(), "<|command|>ls -l<|output|>total 0\n<|exit_status|>0");
        let none = Turn { command: "true".into(), output: String::new(), exit_status: 1 };
        assert_eq!(none.render(), "<|command|>true<|output|><|exit_status|>1");
    }

    fn outcome(finish: Finish, stdout: &str, stderr: &str) -> Outcome {
        Outcome {
            finish,
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
            wall: std::time::Duration::ZERO,
            events: Vec::new(),
        }
    }

    #[test]
    fn every_way_a_command_can_end_has_the_status_a_shell_would_give() {
        use midman_sandbox::Stream;
        let status = |finish| Turn::from_outcome("c", &outcome(finish, "", "")).exit_status;
        assert_eq!(status(Finish::Exited(0)), 0);
        assert_eq!(status(Finish::Exited(7)), 7);
        assert_eq!(status(Finish::Signaled(9)), 137);
        assert_eq!(status(Finish::Signaled(25)), 153);
        assert_eq!(status(Finish::TimedOut), 124);
        assert_eq!(status(Finish::OutputLimit(Stream::Stdout)), 141);
        assert_eq!(status(Finish::OutputLimit(Stream::Stderr)), 141);
        assert_eq!(status(Finish::Denied("x".into())), -1);
    }

    #[test]
    fn the_output_of_a_turn_is_standard_output_then_standard_error() {
        let turn = Turn::from_outcome("cmd", &outcome(Finish::Exited(1), "out\n", "err\n"));
        assert_eq!(turn.output, "out\nerr\n");
        assert_eq!(turn.command, "cmd");
        assert_eq!(Turn::from_outcome("c", &outcome(Finish::Exited(0), "", "")).output, "");
    }

    #[test]
    fn a_session_is_its_turns_in_order() {
        let turns = vec![
            Turn { command: "a".into(), output: "1".into(), exit_status: 0 },
            Turn { command: "b".into(), output: "2".into(), exit_status: 7 },
        ];
        assert_eq!(
            render_session(&turns),
            "<|command|>a<|output|>1<|exit_status|>0<|command|>b<|output|>2<|exit_status|>7"
        );
        assert_eq!(render_session(&[]), "");
    }
}
