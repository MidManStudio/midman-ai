// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "workspace.rs"
// ============================================================================
//! A directory that stays between commands, with file operations that never follow a link.

use crate::policy::check_relative_path;
use crate::scratch::Scratch;
use midman_foundation::{Error, Result};
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Component, Path, PathBuf};

/// What a directory entry is. Links are reported as links and never followed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    /// A regular file.
    File,
    /// A directory.
    Dir,
    /// A symbolic link.
    Link,
    /// Anything else (a pipe, a socket, a device).
    Other,
}

/// One entry of a directory listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The name, with bytes that are not UTF-8 replaced.
    pub name: String,
    /// What it is.
    pub kind: EntryKind,
    /// The size in bytes for a file, 0 for anything else.
    pub size: u64,
}

/// A private directory that commands work in one after another
/// ([`Sandbox::run_in`](crate::Sandbox::run_in)) and that the caller reads and writes between
/// them. It is removed with everything in it when dropped.
///
/// A command can leave a symbolic link in it that points at a file of the host, so every
/// operation here refuses a path that passes through a link, and a final component that is one.
/// The check and the use are two steps, which is sound only while nothing else changes the
/// directory in between: do not call these while a command is running in the workspace.
#[derive(Debug)]
pub struct Workspace {
    scratch: Scratch,
}

fn io_error(what: &str, relative: &str, e: &std::io::Error) -> Error {
    Error::Io(format!("{what} `{relative}`: {e}"))
}

fn kind_of(file_type: fs::FileType) -> EntryKind {
    if file_type.is_symlink() {
        EntryKind::Link
    } else if file_type.is_dir() {
        EntryKind::Dir
    } else if file_type.is_file() {
        EntryKind::File
    } else {
        EntryKind::Other
    }
}

impl Workspace {
    /// Makes a new empty workspace in a new directory under `root`.
    ///
    /// # Errors
    ///
    /// Returns an error if `root` cannot be resolved or the directory cannot be made.
    pub fn create(root: impl AsRef<Path>) -> Result<Workspace> {
        let root = fs::canonicalize(root.as_ref())
            .map_err(|e| Error::Io(format!("the workspace root: {e}")))?;
        let scratch = Scratch::create(&root)
            .map_err(|e| Error::Io(format!("creating the workspace: {e}")))?;
        Ok(Workspace { scratch })
    }

    /// Where it is, as the supervisor sees it.
    pub fn path(&self) -> &Path {
        self.scratch.path()
    }

    /// The path of `relative` inside the workspace, after checking every part of it that exists
    /// for a link. A part that does not exist yet is made if `create_parents` says so (not the
    /// last one). `""` and `"."` are the workspace itself. A link as the last part is refused
    /// unless `final_may_be_link` (which only [`Workspace::kind`] says: it reports links).
    fn resolve(
        &self,
        relative: &str,
        create_parents: bool,
        final_may_be_link: bool,
    ) -> Result<PathBuf> {
        let mut current = self.path().to_path_buf();
        if relative.is_empty() || relative == "." {
            return Ok(current);
        }
        check_relative_path(relative).map_err(Error::invalid)?;
        let names: Vec<&std::ffi::OsStr> = Path::new(relative)
            .components()
            .filter_map(|c| if let Component::Normal(name) = c { Some(name) } else { None })
            .collect();
        for (i, name) in names.iter().enumerate() {
            current.push(name);
            let last = i + 1 == names.len();
            match fs::symlink_metadata(&current) {
                Ok(meta) if meta.file_type().is_symlink() && !(last && final_may_be_link) => {
                    return Err(Error::invalid(format!(
                        "`{relative}` passes through a link, which is not followed"
                    )));
                }
                Ok(meta) => {
                    if !last && !meta.is_dir() {
                        return Err(Error::invalid(format!(
                            "`{relative}`: a part of the path is not a directory"
                        )));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if !last {
                        if !create_parents {
                            return Err(Error::Io(format!(
                                "`{relative}`: no such file or directory"
                            )));
                        }
                        fs::DirBuilder::new()
                            .mode(0o700)
                            .create(&current)
                            .map_err(|e| io_error("creating a directory for", relative, &e))?;
                    }
                }
                Err(e) => return Err(io_error("looking at", relative, &e)),
            }
        }
        Ok(current)
    }

    /// What `relative` is, or `None` if it does not exist. A link is reported as a link, but a
    /// path that passes through one before its last part is refused.
    ///
    /// # Errors
    ///
    /// Returns an error for a path that is not allowed (absolute, with `..`, through a link).
    pub fn kind(&self, relative: &str) -> Result<Option<EntryKind>> {
        let path = match self.resolve(relative, false, true) {
            Ok(path) => path,
            // A missing directory on the way means the file is not there.
            Err(Error::Io(_)) => return Ok(None),
            Err(other) => return Err(other),
        };
        match fs::symlink_metadata(path) {
            Ok(meta) => Ok(Some(kind_of(meta.file_type()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io_error("looking at", relative, &e)),
        }
    }

    /// Writes a file, making its directories and replacing a regular file that is there.
    ///
    /// # Errors
    ///
    /// Returns an error if the path is not allowed, passes through a link, is a directory or
    /// a link or anything but a regular file, or the write fails.
    pub fn write_file(&self, relative: &str, data: &[u8]) -> Result<()> {
        let path = self.resolve(relative, true, false)?;
        if relative.is_empty() || relative == "." {
            return Err(Error::invalid("the workspace itself is not a file"));
        }
        match fs::symlink_metadata(&path) {
            Ok(meta) if !meta.file_type().is_file() => {
                return Err(Error::invalid(format!(
                    "`{relative}` exists and is not a regular file"
                )));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error("looking at", relative, &e)),
        }
        fs::write(&path, data).map_err(|e| io_error("writing", relative, &e))
    }

    /// Removes a regular file, then the directories that this leaves empty (never the workspace
    /// itself and never a directory that still holds something).
    ///
    /// # Errors
    ///
    /// Returns an error if the path is not allowed or passes through a link, the file does not
    /// exist, or is anything but a regular file (a directory and a link are not removed).
    pub fn remove_file(&self, relative: &str) -> Result<()> {
        if relative.is_empty() || relative == "." {
            return Err(Error::invalid("the workspace itself is not a file"));
        }
        let path = self.resolve(relative, false, false)?;
        let meta = fs::symlink_metadata(&path).map_err(|e| io_error("removing", relative, &e))?;
        if !meta.file_type().is_file() {
            return Err(Error::invalid(format!("`{relative}` is not a regular file")));
        }
        fs::remove_file(&path).map_err(|e| io_error("removing", relative, &e))?;
        // Every part above the file is a real directory (`resolve` refused links), so an
        // `remove_dir` that fails only means the directory is not empty (or not ours to remove):
        // stop there.
        let root = self.path();
        let mut dir = path.parent();
        while let Some(current) = dir {
            if current == root || fs::remove_dir(current).is_err() {
                break;
            }
            dir = current.parent();
        }
        Ok(())
    }

    /// Reads a regular file that is at most `max_bytes` long.
    ///
    /// # Errors
    ///
    /// Returns an error if the path is not allowed or passes through a link, the file does not
    /// exist, is not a regular file, or is longer than `max_bytes` (the message says how long).
    pub fn read_file(&self, relative: &str, max_bytes: usize) -> Result<Vec<u8>> {
        if relative.is_empty() || relative == "." {
            return Err(Error::invalid("the workspace itself is not a file"));
        }
        let path = self.resolve(relative, false, false)?;
        let meta = fs::symlink_metadata(&path).map_err(|e| io_error("reading", relative, &e))?;
        if !meta.file_type().is_file() {
            return Err(Error::invalid(format!("`{relative}` is not a regular file")));
        }
        if meta.len() > max_bytes as u64 {
            return Err(Error::invalid(format!(
                "`{relative}` is {} bytes, over the limit of {max_bytes}",
                meta.len()
            )));
        }
        fs::read(&path).map_err(|e| io_error("reading", relative, &e))
    }

    /// The entries of a directory sorted by name, at most `max_entries` of them, and whether
    /// there were more. Links are listed as links and not followed.
    ///
    /// # Errors
    ///
    /// Returns an error if the path is not allowed or passes through a link, or is not a
    /// directory.
    pub fn list(&self, relative: &str, max_entries: usize) -> Result<(Vec<Entry>, bool)> {
        let path = self.resolve(relative, false, false)?;
        let meta = fs::symlink_metadata(&path).map_err(|e| io_error("listing", relative, &e))?;
        if !meta.is_dir() {
            return Err(Error::invalid(format!("`{relative}` is not a directory")));
        }
        let mut entries = Vec::new();
        for item in fs::read_dir(&path).map_err(|e| io_error("listing", relative, &e))? {
            let item = item.map_err(|e| io_error("listing", relative, &e))?;
            let meta =
                fs::symlink_metadata(item.path()).map_err(|e| io_error("listing", relative, &e))?;
            let kind = kind_of(meta.file_type());
            entries.push(Entry {
                name: item.file_name().to_string_lossy().into_owned(),
                kind,
                size: if kind == EntryKind::File { meta.len() } else { 0 },
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        let more = entries.len() > max_entries;
        entries.truncate(max_entries);
        Ok((entries, more))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn workspace() -> Workspace {
        Workspace::create(std::env::temp_dir()).unwrap()
    }

    /// A directory outside the workspace with a file in it that must never be reached.
    fn outside() -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "midman-ws-outside-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let secret = dir.join("secret.txt");
        fs::write(&secret, "host-only").unwrap();
        (dir, secret)
    }

    #[test]
    fn a_new_workspace_is_empty_private_and_removed_with_its_value() {
        let path;
        {
            let ws = workspace();
            path = ws.path().to_path_buf();
            assert!(path.is_dir() && path.is_absolute());
            assert_eq!(ws.list(".", 10).unwrap(), (Vec::new(), false));
            ws.write_file("a.txt", b"x").unwrap();
        }
        assert!(!path.exists());
        assert!(Workspace::create("/no/such/root/for/a/workspace").is_err());
    }

    #[test]
    fn files_are_written_read_and_replaced_with_their_directories() {
        let ws = workspace();
        ws.write_file("a.txt", b"one").unwrap();
        ws.write_file("dir/sub/b.txt", b"two").unwrap();
        ws.write_file("./c/./d.txt", b"three").unwrap();
        assert_eq!(ws.read_file("a.txt", 100).unwrap(), b"one");
        assert_eq!(ws.read_file("dir/sub/b.txt", 100).unwrap(), b"two");
        assert_eq!(ws.read_file("c/d.txt", 100).unwrap(), b"three");
        ws.write_file("a.txt", b"replaced and longer").unwrap();
        assert_eq!(ws.read_file("a.txt", 100).unwrap(), b"replaced and longer");
        ws.write_file("a.txt", b"s").unwrap();
        assert_eq!(
            ws.read_file("a.txt", 100).unwrap(),
            b"s",
            "a shorter write leaves nothing of the old file"
        );
    }

    #[test]
    fn the_size_limit_is_exact_and_says_the_size() {
        let ws = workspace();
        ws.write_file("f", &[7u8; 100]).unwrap();
        assert_eq!(ws.read_file("f", 100).unwrap().len(), 100);
        let err = ws.read_file("f", 99).unwrap_err().to_string();
        assert!(err.contains("100 bytes") && err.contains("99"), "{err}");
    }

    #[test]
    fn paths_that_leave_the_workspace_are_refused() {
        let ws = workspace();
        for path in ["../x", "a/../../x", "/etc/passwd", "a\0b"] {
            assert!(ws.write_file(path, b"x").is_err(), "{path:?}");
            assert!(ws.read_file(path, 10).is_err(), "{path:?}");
        }
        assert!(ws.write_file("", b"x").is_err());
        assert!(ws.write_file(".", b"x").is_err());
        assert!(ws.read_file("", 10).is_err());
        assert!(ws.read_file(".", 10).is_err());
    }

    #[test]
    fn a_link_to_a_file_of_the_host_is_never_followed() {
        let ws = workspace();
        let (dir, secret) = outside();
        symlink(&secret, ws.path().join("link.txt")).unwrap();
        let read = ws.read_file("link.txt", 100).unwrap_err().to_string();
        assert!(read.contains("passes through a link"), "{read}");
        // Writing through it must not change the host file either.
        assert!(ws.write_file("link.txt", b"overwritten").is_err());
        assert_eq!(fs::read(&secret).unwrap(), b"host-only");
        assert_eq!(ws.kind("link.txt").unwrap(), Some(EntryKind::Link));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_link_to_a_directory_of_the_host_is_never_followed() {
        let ws = workspace();
        let (dir, secret) = outside();
        symlink(&dir, ws.path().join("out")).unwrap();
        for result in [
            ws.read_file("out/secret.txt", 100).map(|_| ()),
            ws.write_file("out/new.txt", b"x"),
            ws.list("out", 10).map(|_| ()),
        ] {
            let err = result.unwrap_err().to_string();
            assert!(err.contains("passes through a link"), "{err}");
        }
        assert!(!dir.join("new.txt").exists());
        assert_eq!(fs::read(secret).unwrap(), b"host-only");
        // A link deeper down is found too.
        ws.write_file("a/b/c.txt", b"x").unwrap();
        symlink(&dir, ws.path().join("a/b/deep")).unwrap();
        assert!(ws.read_file("a/b/deep/secret.txt", 100).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_dangling_link_and_a_link_to_a_file_inside_are_refused_too() {
        let ws = workspace();
        ws.write_file("real.txt", b"inside").unwrap();
        symlink("real.txt", ws.path().join("inside-link")).unwrap();
        symlink("/no/such/target", ws.path().join("dangling")).unwrap();
        assert!(ws.read_file("inside-link", 100).is_err());
        assert!(ws.write_file("dangling", b"x").is_err());
        assert!(!Path::new("/no/such/target").exists());
    }

    #[test]
    fn directories_and_special_files_are_not_read_or_overwritten() {
        let ws = workspace();
        ws.write_file("d/f", b"x").unwrap();
        assert!(ws.read_file("d", 100).unwrap_err().to_string().contains("not a regular file"));
        assert!(ws.write_file("d", b"x").unwrap_err().to_string().contains("not a regular file"));
        // A file where a directory is needed.
        let err = ws.write_file("d/f/g", b"x").unwrap_err().to_string();
        assert!(err.contains("not a directory"), "{err}");
        assert!(ws.read_file("missing.txt", 10).is_err());
        assert!(ws.read_file("nodir/missing.txt", 10).is_err());
    }

    #[test]
    fn a_failed_read_or_a_listing_makes_no_directories() {
        let ws = workspace();
        assert!(ws.read_file("nodir/deeper/missing.txt", 10).is_err());
        assert!(ws.list("nodir/deeper", 10).is_err());
        assert_eq!(ws.kind("nodir/deeper/x").unwrap(), None);
        assert_eq!(ws.list(".", 10).unwrap().0.len(), 0, "a read made a directory");
    }

    #[test]
    fn directories_made_for_a_file_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let ws = workspace();
        ws.write_file("a/b/c.txt", b"x").unwrap();
        for dir in ["a", "a/b"] {
            let mode = fs::metadata(ws.path().join(dir)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "{dir}");
        }
    }

    #[test]
    fn the_workspace_itself_is_not_a_file_and_says_so() {
        let ws = workspace();
        for path in ["", "."] {
            let write = ws.write_file(path, b"x").unwrap_err().to_string();
            let read = ws.read_file(path, 10).unwrap_err().to_string();
            assert!(write.contains("the workspace itself is not a file"), "{path:?}: {write}");
            assert!(read.contains("the workspace itself is not a file"), "{path:?}: {read}");
        }
    }

    #[test]
    fn kind_tells_files_directories_links_and_nothing() {
        let ws = workspace();
        ws.write_file("d/f", b"x").unwrap();
        symlink("d/f", ws.path().join("l")).unwrap();
        assert_eq!(ws.kind("d/f").unwrap(), Some(EntryKind::File));
        assert_eq!(ws.kind("d").unwrap(), Some(EntryKind::Dir));
        assert_eq!(ws.kind(".").unwrap(), Some(EntryKind::Dir));
        assert_eq!(ws.kind("l").unwrap(), Some(EntryKind::Link));
        assert_eq!(ws.kind("nothing").unwrap(), None);
        assert_eq!(ws.kind("nodir/nothing").unwrap(), None);
        assert!(ws.kind("../x").is_err());
        // A link before the last part is refused as a link, not as a file that is no directory.
        let through = ws.kind("l/x").unwrap_err().to_string();
        assert!(through.contains("passes through a link"), "{through}");
    }

    #[test]
    fn a_listing_is_sorted_typed_sized_and_cut_with_a_flag() {
        let ws = workspace();
        ws.write_file("b.txt", &[1u8; 5]).unwrap();
        ws.write_file("a.txt", b"").unwrap();
        ws.write_file("z/inner", b"x").unwrap();
        symlink("a.txt", ws.path().join("m-link")).unwrap();
        let (entries, more) = ws.list(".", 10).unwrap();
        assert!(!more);
        let summary: Vec<(&str, EntryKind, u64)> =
            entries.iter().map(|e| (e.name.as_str(), e.kind, e.size)).collect();
        assert_eq!(
            summary,
            vec![
                ("a.txt", EntryKind::File, 0),
                ("b.txt", EntryKind::File, 5),
                ("m-link", EntryKind::Link, 0),
                ("z", EntryKind::Dir, 0)
            ]
        );
        let (cut, more) = ws.list("", 2).unwrap();
        assert_eq!((cut.len(), more), (2, true));
        assert_eq!(cut[0].name, "a.txt");
        let (exact, more) = ws.list(".", 4).unwrap();
        assert_eq!((exact.len(), more), (4, false));
        assert_eq!(ws.list("z", 10).unwrap().0.len(), 1);
        assert!(ws.list("a.txt", 10).unwrap_err().to_string().contains("not a directory"));
        assert!(ws.list("nope", 10).is_err());
    }

    #[test]
    fn a_name_that_is_not_utf8_is_listed_with_a_replacement() {
        use std::os::unix::ffi::OsStrExt;
        let ws = workspace();
        let name = std::ffi::OsStr::from_bytes(b"bad-\xff-name");
        fs::write(ws.path().join(name), b"x").unwrap();
        let (entries, _) = ws.list(".", 10).unwrap();
        assert_eq!(entries[0].name, "bad-\u{FFFD}-name");
    }

    #[test]
    fn a_file_is_removed_with_the_directories_it_leaves_empty() {
        let ws = workspace();
        ws.write_file("top.txt", b"x").unwrap();
        ws.write_file("a/b/c/deep.txt", b"x").unwrap();
        ws.write_file("a/keep.txt", b"x").unwrap();
        ws.remove_file("top.txt").unwrap();
        assert_eq!(ws.kind("top.txt").unwrap(), None);
        assert!(ws.path().is_dir(), "the workspace itself is never removed");
        ws.remove_file("a/b/c/deep.txt").unwrap();
        assert_eq!(ws.kind("a/b").unwrap(), None, "empty directories above it go");
        assert_eq!(ws.kind("a").unwrap(), Some(EntryKind::Dir), "a directory with a file stays");
        assert_eq!(ws.read_file("a/keep.txt", 10).unwrap(), b"x");
        // The last file of a workspace leaves the workspace, empty, in place.
        ws.remove_file("a/keep.txt").unwrap();
        assert_eq!(ws.list(".", 10).unwrap(), (Vec::new(), false));
        assert!(ws.path().is_dir());
    }

    #[test]
    fn only_regular_files_are_removed_and_links_are_never_followed() {
        let ws = workspace();
        let (dir, secret) = outside();
        ws.write_file("d/f", b"x").unwrap();
        symlink(&secret, ws.path().join("link.txt")).unwrap();
        symlink(&dir, ws.path().join("out")).unwrap();
        for (path, wanted) in [
            ("d", "not a regular file"),
            ("link.txt", "passes through a link"),
            ("out/secret.txt", "passes through a link"),
            ("missing.txt", "removing"),
            ("nodir/missing.txt", "no such file or directory"),
            ("../x", "leaves the scratch directory"),
            ("", "not a file"),
            (".", "not a file"),
        ] {
            let err = ws.remove_file(path).unwrap_err().to_string();
            assert!(err.contains(wanted), "{path:?}: {err}");
        }
        assert_eq!(fs::read(&secret).unwrap(), b"host-only", "the host file survives");
        assert_eq!(ws.kind("link.txt").unwrap(), Some(EntryKind::Link), "the link survives");
        assert_eq!(ws.read_file("d/f", 10).unwrap(), b"x");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_fifo_is_not_a_regular_file_and_is_not_removed() {
        let ws = workspace();
        let made =
            std::process::Command::new("mkfifo").arg(ws.path().join("pipe")).status().unwrap();
        assert!(made.success());
        let err = ws.remove_file("pipe").unwrap_err().to_string();
        assert!(err.contains("not a regular file"), "{err}");
        assert!(ws.path().join("pipe").exists());
    }
}
