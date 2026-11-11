// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "scratch.rs"
// ============================================================================
//! The scratch directory a command works in.

use std::fs;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Makes names that no other scratch directory of this process has.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A fresh directory, owned by the user alone (mode 0700), removed with everything in it when
/// this value is dropped or [`Scratch::remove`] is called.
#[derive(Debug)]
pub(crate) struct Scratch {
    path: PathBuf,
}

impl Scratch {
    /// Creates `<root>/midman-sandbox-<pid>-<count>-<nanoseconds>`. The name is not guessable
    /// from outside and cannot exist already (`create` fails if it does, and a new name is made).
    pub(crate) fn create(root: &Path) -> io::Result<Scratch> {
        let mut last = None;
        for _ in 0..16 {
            let nanos =
                SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
            let name = format!(
                "midman-sandbox-{}-{}-{nanos}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            );
            let path = root.join(name);
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Scratch { path }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or_else(|| {
            io::Error::new(io::ErrorKind::AlreadyExists, "no free scratch name")
        }))
    }

    /// Where it is.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Creates the files, with their directories. The paths were checked by `policy`, and the
    /// directory is new, so a path cannot lead through a link that the command made.
    pub(crate) fn write_files(&self, files: &[(String, Vec<u8>)]) -> io::Result<()> {
        for (relative, data) in files {
            let target = self.path.join(relative);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&target, data)?;
        }
        Ok(())
    }

    /// Removes the directory and what is in it now, instead of at the drop, to say whether it
    /// worked. Does not follow links.
    pub(crate) fn remove(&mut self) -> io::Result<()> {
        if self.path.as_os_str().is_empty() {
            return Ok(());
        }
        let path = std::mem::take(&mut self.path);
        fs::remove_dir_all(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn root() -> PathBuf {
        let root = std::env::temp_dir().join(format!("midman-scratch-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn each_directory_is_new_private_and_named_for_the_process() {
        let root = root();
        let a = Scratch::create(&root).unwrap();
        let b = Scratch::create(&root).unwrap();
        assert_ne!(a.path(), b.path());
        assert!(a.path().is_dir() && b.path().is_dir());
        assert!(a.path().starts_with(&root));
        let name = a.path().file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(&format!("midman-sandbox-{}-", std::process::id())), "{name}");
        let mode = fs::metadata(a.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn many_directories_in_a_row_never_collide() {
        let root = root();
        let all: Vec<Scratch> = (0..200).map(|_| Scratch::create(&root).unwrap()).collect();
        let mut names: Vec<_> = all.iter().map(|s| s.path().to_path_buf()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 200);
    }

    #[test]
    fn a_missing_root_is_an_error() {
        let missing = std::env::temp_dir().join("midman-no-such-root-for-scratch").join("deeper");
        assert!(Scratch::create(&missing).is_err());
    }

    #[test]
    fn dropping_removes_the_directory_and_what_is_in_it() {
        let root = root();
        let path;
        {
            let s = Scratch::create(&root).unwrap();
            fs::create_dir_all(s.path().join("a/b")).unwrap();
            fs::write(s.path().join("a/b/file"), b"x").unwrap();
            path = s.path().to_path_buf();
        }
        assert!(!path.exists());
    }

    #[test]
    fn remove_does_it_at_once_and_a_second_remove_or_drop_is_harmless() {
        let root = root();
        let mut s = Scratch::create(&root).unwrap();
        let path = s.path().to_path_buf();
        fs::write(path.join("f"), b"x").unwrap();
        s.remove().unwrap();
        assert!(!path.exists());
        s.remove().unwrap();
    }

    #[test]
    fn removing_does_not_follow_a_link_out_of_the_directory() {
        let root = root();
        let outside = root.join(format!("outside-{}", std::process::id()));
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("keep.txt"), b"keep").unwrap();
        let mut s = Scratch::create(&root).unwrap();
        std::os::unix::fs::symlink(&outside, s.path().join("link")).unwrap();
        s.remove().unwrap();
        assert_eq!(fs::read(outside.join("keep.txt")).unwrap(), b"keep");
        fs::remove_dir_all(&outside).unwrap();
    }

    #[test]
    fn files_are_written_with_their_directories() {
        let root = root();
        let s = Scratch::create(&root).unwrap();
        s.write_files(&[
            ("a.txt".to_string(), b"one".to_vec()),
            ("dir/sub/b.txt".to_string(), b"two".to_vec()),
            ("a.txt".to_string(), b"three".to_vec()),
        ])
        .unwrap();
        assert_eq!(fs::read(s.path().join("a.txt")).unwrap(), b"three");
        assert_eq!(fs::read(s.path().join("dir/sub/b.txt")).unwrap(), b"two");
    }

    #[test]
    fn a_file_where_a_directory_is_needed_is_an_error() {
        let root = root();
        let s = Scratch::create(&root).unwrap();
        let both = [("x".to_string(), b"f".to_vec()), ("x/y".to_string(), b"g".to_vec())];
        assert!(s.write_files(&both).is_err());
    }
}
