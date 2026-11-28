use clap::{Parser, Subcommand, ValueEnum};
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{
    inspect_path, inspect_stdin_bytes, read_stdin_bytes, slice_stdin_bytes, slice_tensor_or_table,
    InspectOptions,
};
use xpeek::git;
use xpeek::render::{render_diff_with_opts, render_inspect_with_opts, OutputMode, RenderOptions};

const EXAMPLES: &str = "\
Examples:
  xpeek model.safetensors --group
  xpeek check ./checkpoints/ -r
  xpeek stats train.parquet
  xpeek slice train.parquet id,score --head 5
  xpeek diff model.pt model.safetensors --atol 1e-4
  git show HEAD:weights.npy | xpeek -";

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ColorChoice {
    Auto,
    Always,
    Never,
}

#[derive(Parser)]
#[command(
    name = "xpeek",
    version,
    about = "Inspect, profile, slice, check, and diff ML and data files in milliseconds",
    after_help = EXAMPLES
)]
struct Cli {
    /// File, directory, or '-' for stdin (shorthand for `xpeek inspect <TARGET>`)
    file: Option<PathBuf>,

    /// Compact token-budgeted output for coding agents
    #[arg(long, global = true)]
    agent: bool,

    /// Machine-readable JSON output
    #[arg(long, global = true)]
    json: bool,

    /// Glob filter for tensor, column, or directory file names
    #[arg(long, global = true)]
    filter: Option<String>,

    /// Collapse repeated indexed layers (e.g. model.layers.[0..31].q_proj)
    #[arg(short = 'g', long, global = true)]
    group: bool,

    /// Scan subdirectories recursively when inspecting or checking a directory
    #[arg(short = 'r', long, global = true)]
    recursive: bool,

    /// Colorize terminal output
    #[arg(long, global = true, value_enum, default_value_t = ColorChoice::Auto)]
    color: ColorChoice,

    /// Max tensors/columns/files to display (0 = unlimited)
    #[arg(long, global = true, default_value_t = 40)]
    limit: usize,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Header/mmap metadata inspection (default when passing a path directly)
    Inspect { file: PathBuf },
    /// Compute numeric statistics, sparklines, and NaN/Inf/zero anomaly checks
    Stats {
        file: PathBuf,
        #[arg(long, default_value_t = 250_000)]
        max_elements: usize,
    },
    /// Safely preview bounded rows or tensor elements
    Slice {
        file: PathBuf,
        selector: Option<String>,
        #[arg(long, default_value_t = 12)]
        head: usize,
    },
    /// Compare schema, shapes, dtypes, and numerical drift between two files
    Diff {
        file_a: PathBuf,
        file_b: PathBuf,
        #[arg(long)]
        atol: Option<f64>,
        #[arg(long)]
        rtol: Option<f64>,
        #[arg(long, default_value_t = 250_000)]
        max_elements: usize,
    },
    /// Validate file or directory integrity, PyTorch pickle security, and numeric anomalies
    Check {
        file: PathBuf,
        #[arg(long, default_value_t = 250_000)]
        max_elements: usize,
    },
    /// Deterministic canonical summary for git diff textconv drivers
    Textconv { file: PathBuf },
    /// Configure git diff textconv driver in .git/info/attributes (LFS-aware)
    GitInit {
        #[arg(long)]
        uninstall: bool,
    },
}

fn output_mode(cli: &Cli) -> OutputMode {
    if cli.json {
        OutputMode::Json
    } else if cli.agent {
        OutputMode::Agent
    } else {
        OutputMode::Human
    }
}

fn use_color(choice: ColorChoice, mode: OutputMode) -> bool {
    if !matches!(mode, OutputMode::Human) {
        return false;
    }
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => {
            if std::env::var_os("NO_COLOR").is_some() {
                return false;
            }
            if let Ok(force) = std::env::var("CLICOLOR_FORCE") {
                if !force.is_empty() && force != "0" {
                    return true;
                }
            }
            io::stdout().is_terminal()
        }
    }
}

fn is_stdin(path: &Path) -> bool {
    path == Path::new("-")
}

fn run_inspect_target(
    file: &Path,
    opts: &InspectOptions,
) -> Result<xpeek::ir::InspectReport, String> {
    if is_stdin(file) {
        let bytes = read_stdin_bytes(io::stdin().lock())?;
        inspect_stdin_bytes(&bytes, opts)
    } else {
        inspect_path(file, opts)
    }
}

fn format_slice_output(
    file: &Path,
    selector: Option<&str>,
    head: usize,
    raw: String,
    mode: OutputMode,
) -> String {
    match mode {
        OutputMode::Json => {
            let lines: Vec<&str> = raw.lines().collect();
            let val = serde_json::json!({
                "file": if is_stdin(file) { "<stdin>".to_string() } else { file.display().to_string() },
                "selector": selector,
                "head": head,
                "lines": lines,
            });
            serde_json::to_string_pretty(&val).unwrap_or(raw)
        }
        OutputMode::Human | OutputMode::Agent | OutputMode::Textconv => raw,
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let mode = output_mode(&cli);
    let ropts = RenderOptions {
        color: use_color(cli.color, mode),
        group: cli.group,
        limit: cli.limit,
    };

    let res: Result<(String, i32), String> = match &cli.command {
        Some(Commands::Inspect { file }) => {
            let opts = InspectOptions {
                with_stats: false,
                filter: cli.filter.clone(),
                limit: if cli.group { 0 } else { cli.limit },
                recursive: cli.recursive,
                ..Default::default()
            };
            run_inspect_target(file, &opts).map(|r| {
                let code = r.exit_code();
                (render_inspect_with_opts(&r, mode, ropts), code)
            })
        }
        Some(Commands::Stats { file, max_elements }) => {
            let opts = InspectOptions {
                with_stats: true,
                filter: cli.filter.clone(),
                limit: cli.limit,
                max_elements: *max_elements,
                recursive: cli.recursive,
                ..Default::default()
            };
            run_inspect_target(file, &opts).map(|r| {
                let code = r.exit_code();
                (render_inspect_with_opts(&r, mode, ropts), code)
            })
        }
        Some(Commands::Slice {
            file,
            selector,
            head,
        }) => {
            let sliced = if is_stdin(file) {
                read_stdin_bytes(io::stdin().lock())
                    .and_then(|bytes| slice_stdin_bytes(&bytes, selector.as_deref(), *head))
            } else {
                slice_tensor_or_table(file, selector.as_deref(), *head)
            };
            sliced.map(|raw| {
                (
                    format_slice_output(file, selector.as_deref(), *head, raw, mode),
                    0,
                )
            })
        }
        Some(Commands::Diff {
            file_a,
            file_b,
            atol,
            rtol,
            max_elements,
        }) => {
            let opts = DiffOptions {
                atol: *atol,
                rtol: *rtol,
                max_elements: *max_elements,
                limit: cli.limit,
            };
            diff_paths(file_a, file_b, &opts).map(|r| {
                let code = if r.passed { 0 } else { 1 };
                (render_diff_with_opts(&r, mode, ropts), code)
            })
        }
        Some(Commands::Check { file, max_elements }) => {
            let opts = InspectOptions {
                with_stats: true,
                verify_integrity: true,
                filter: cli.filter.clone(),
                limit: 0,
                max_elements: *max_elements,
                recursive: cli.recursive,
                ..Default::default()
            };
            run_inspect_target(file, &opts).map(|r| {
                let code = r.exit_code();
                (render_inspect_with_opts(&r, mode, ropts), code)
            })
        }
        Some(Commands::Textconv { file }) => {
            let opts = InspectOptions {
                with_stats: false,
                limit: 0,
                ..Default::default()
            };
            inspect_path(file, &opts).map(|r| {
                (
                    render_inspect_with_opts(&r, OutputMode::Textconv, RenderOptions::default()),
                    0,
                )
            })
        }
        Some(Commands::GitInit { uninstall }) => git::git_init(*uninstall).map(|s| (s, 0)),
        None => match &cli.file {
            Some(file) => {
                let opts = InspectOptions {
                    with_stats: false,
                    filter: cli.filter.clone(),
                    limit: if cli.group { 0 } else { cli.limit },
                    recursive: cli.recursive,
                    ..Default::default()
                };
                run_inspect_target(file, &opts).map(|r| {
                    let code = r.exit_code();
                    (render_inspect_with_opts(&r, mode, ropts), code)
                })
            }
            None => Err(
                "provide a file path, directory, or '-' for stdin (run `xpeek --help`)".to_string(),
            ),
        },
    };

    match res {
        Ok((text, code)) => {
            println!("{text}");
            ExitCode::from(code as u8)
        }
        Err(err) => {
            if cli.json {
                eprintln!("{}", serde_json::json!({"error": err}));
            } else {
                eprintln!("xpeek: {err}");
            }
            ExitCode::from(1)
        }
    }
}
