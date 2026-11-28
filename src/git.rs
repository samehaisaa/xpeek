use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const LFS_EXTENSIONS: [&str; 12] = [
    "*.safetensors",
    "*.npy",
    "*.npz",
    "*.gguf",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.pkl",
    "*.onnx",
    "*.parquet",
    "*.arrow",
    "*.h5",
];

/// Detect a standard 120-160 byte Git LFS pointer file and return (sha256_oid, size_bytes).
pub fn parse_lfs_pointer(path: &Path) -> Option<(String, u64)> {
    let meta = fs::metadata(path).ok()?;
    if meta.len() == 0 || meta.len() > 512 {
        return None;
    }
    let mut f = File::open(path).ok()?;
    let mut buf = String::new();
    f.read_to_string(&mut buf).ok()?;
    if !buf.starts_with("version https://git-lfs.github.com/spec/v1") {
        return None;
    }
    let mut oid = None;
    let mut size = None;
    for line in buf.lines() {
        if let Some(rest) = line.strip_prefix("oid sha256:") {
            let trimmed = rest.trim();
            if trimmed.len() == 64 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
                oid = Some(trimmed.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("size ") {
            size = rest.trim().parse::<u64>().ok();
        }
    }
    Some((oid?, size?))
}

/// Walk up from `path` to locate `.git/lfs/objects/<oid[0:2]>/<oid[2:4]>/<oid>`.
pub fn resolve_local_lfs_object(path: &Path, oid: &str) -> Option<PathBuf> {
    if oid.len() < 4 {
        return None;
    }
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut dir = abs.parent();
    while let Some(d) = dir {
        let git_dir = d.join(".git");
        if git_dir.is_dir() {
            let obj = git_dir
                .join("lfs")
                .join("objects")
                .join(&oid[..2])
                .join(&oid[2..4])
                .join(oid);
            if obj.is_file() {
                return Some(obj);
            }
            return None;
        }
        dir = d.parent();
    }
    None
}

pub fn git_init(uninstall: bool) -> Result<String, String> {
    let git_dir_out = Command::new("git")
        .args(["rev-parse", "--git-dir"])
        .output()
        .map_err(|e| format!("failed to run git: {e}"))?;
    if !git_dir_out.status.success() {
        return Err("not inside a git repository".to_string());
    }
    let git_dir = PathBuf::from(String::from_utf8_lossy(&git_dir_out.stdout).trim());
    let attr_path = git_dir.join("info").join("attributes");

    if uninstall {
        let _ = Command::new("git")
            .args(["config", "--local", "--remove-section", "diff.xpeek"])
            .output();
        if attr_path.exists() {
            let content = fs::read_to_string(&attr_path).unwrap_or_default();
            let filtered: Vec<&str> = content
                .lines()
                .filter(|l| !l.contains("diff=xpeek") && !l.contains("# xpeek-git-init"))
                .collect();
            let _ = fs::write(&attr_path, format!("{}\n", filtered.join("\n")));
        }
        return Ok(format!(
            "removed xpeek git diff driver from {}",
            attr_path.display()
        ));
    }

    run_git(&["config", "--local", "diff.xpeek.textconv", "xpeek textconv"])?;
    run_git(&["config", "--local", "diff.xpeek.binary", "true"])?;

    if let Some(parent) = attr_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create .git/info: {e}"))?;
    }
    let existing = fs::read_to_string(&attr_path).unwrap_or_default();
    let mut lines: Vec<String> = existing
        .lines()
        .filter(|l| !l.contains("diff=xpeek") && !l.contains("# xpeek-git-init"))
        .map(|s| s.to_string())
        .collect();
    lines.push("# xpeek-git-init".to_string());
    for ext in LFS_EXTENSIONS {
        lines.push(format!("{ext} diff=xpeek"));
    }
    fs::write(&attr_path, format!("{}\n", lines.join("\n")))
        .map_err(|e| format!("failed to write {}: {e}", attr_path.display()))?;

    Ok(format!(
        "configured git diff textconv driver in {} (overrides .gitattributes diff=lfs without touching tracked files)",
        attr_path.display()
    ))
}

fn run_git(args: &[&str]) -> Result<(), String> {
    let out = Command::new("git")
        .args(args)
        .output()
        .map_err(|e| format!("git {:?} failed: {e}", args))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} exited non-zero: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}
