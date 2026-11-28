use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{inspect_path, slice_tensor_or_table, InspectOptions};
use xpeek::git;
use xpeek::render::{render_diff, render_inspect, OutputMode};

#[derive(Parser)]
#[command(
    name = "xpeek",
    version,
    about = "Inspect, profile, slice, and diff ML and scientific binary files in milliseconds"
)]
struct Cli {
    /// File to inspect directly (shorthand for `xpeek inspect <FILE>`)
    file: Option<PathBuf>,

    /// Compact token-budgeted output for coding agents
    #[arg(long, global = true)]
    agent: bool,

    /// Machine-readable JSON output
    #[arg(long, global = true)]
    json: bool,

    /// Glob filter for tensor or column names
    #[arg(long, global = true)]
    filter: Option<String>,

    /// Max tensors/columns to display (0 = unlimited)
    #[arg(long, global = true, default_value_t = 40)]
    limit: usize,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Header/mmap metadata inspection (default when passing a file directly)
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
    /// Validate file integrity, security opcodes (PyTorch/pickle), and numeric anomalies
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    let mode = output_mode(&cli);

    let res: Result<(String, i32), String> = match &cli.command {
        Some(Commands::Inspect { file }) => {
            let opts = InspectOptions {
                with_stats: false,
                filter: cli.filter.clone(),
                limit: cli.limit,
                ..Default::default()
            };
            inspect_path(file, &opts).map(|r| {
                let code = r.exit_code();
                (render_inspect(&r, mode), code)
            })
        }
        Some(Commands::Stats { file, max_elements }) => {
            let opts = InspectOptions {
                with_stats: true,
                filter: cli.filter.clone(),
                limit: cli.limit,
                max_elements: *max_elements,
                ..Default::default()
            };
            inspect_path(file, &opts).map(|r| {
                let code = r.exit_code();
                (render_inspect(&r, mode), code)
            })
        }
        Some(Commands::Slice {
            file,
            selector,
            head,
        }) => slice_tensor_or_table(file, selector.as_deref(), *head).map(|s| (s, 0)),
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
                (render_diff(&r, mode), code)
            })
        }
        Some(Commands::Check { file, max_elements }) => {
            let opts = InspectOptions {
                with_stats: true,
                verify_integrity: true,
                filter: cli.filter.clone(),
                limit: 0,
                max_elements: *max_elements,
                ..Default::default()
            };
            inspect_path(file, &opts).map(|r| {
                let code = r.exit_code();
                (render_inspect(&r, mode), code)
            })
        }
        Some(Commands::Textconv { file }) => {
            let opts = InspectOptions {
                with_stats: false,
                limit: 0,
                ..Default::default()
            };
            inspect_path(file, &opts).map(|r| (render_inspect(&r, OutputMode::Textconv), 0))
        }
        Some(Commands::GitInit { uninstall }) => git::git_init(*uninstall).map(|s| (s, 0)),
        None => match &cli.file {
            Some(file) => {
                let opts = InspectOptions {
                    with_stats: false,
                    filter: cli.filter.clone(),
                    limit: cli.limit,
                    ..Default::default()
                };
                inspect_path(file, &opts).map(|r| {
                    let code = r.exit_code();
                    (render_inspect(&r, mode), code)
                })
            }
            None => Err("provide a file path or subcommand (run `xpeek --help`)".to_string()),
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
