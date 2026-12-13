use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use std::io::{self, IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use xpeek::agent::{evaluate_read_hook, render_help_json, run_init, InitOptions};
use xpeek::diff::{diff_paths, DiffOptions, DiffSort};
use xpeek::formats::{
    inspect_path, inspect_stdin_bytes, read_stdin_bytes, slice_stdin_bytes,
    slice_tensor_or_table_with_budget, InspectOptions,
};
use xpeek::git;
use xpeek::mcp;
use xpeek::render::{render_diff_with_opts, render_inspect_with_opts, OutputMode, RenderOptions};

const EXAMPLES: &str = "\
Examples:
  xpeek model.safetensors --group
  xpeek hf://Qwen/Qwen2.5-72B-Instruct --group
  xpeek s3://bucket/models/net.onnx
  xpeek check ./checkpoints/ -r
  xpeek check hf://org/repo/pytorch_model.bin
  xpeek stats adapter_model.safetensors
  xpeek slice hf://datasets/stanfordnlp/imdb/plain_text/train-00000-of-00001.parquet text,label --head 5
  xpeek slice model-Q4_K_M.gguf blk.0.attn_q.weight --head 8
  xpeek diff model.safetensors model-Q4_K_M.gguf --sort cos --group
  xpeek init --claude
  xpeek help --json
  git show HEAD:weights.npy | xpeek -";

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ColorChoice {
    Auto,
    Always,
    Never,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DiffSortArg {
    Drift,
    Abs,
    Cos,
    Snr,
    Name,
}

impl From<DiffSortArg> for DiffSort {
    fn from(v: DiffSortArg) -> Self {
        match v {
            DiffSortArg::Drift => DiffSort::Drift,
            DiffSortArg::Abs => DiffSort::Abs,
            DiffSortArg::Cos => DiffSort::Cos,
            DiffSortArg::Snr => DiffSort::Snr,
            DiffSortArg::Name => DiffSort::Name,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "xpeek",
    version,
    disable_help_subcommand = true,
    about = "Inspect, profile, slice, check, and diff ML and data files in milliseconds",
    after_help = EXAMPLES
)]
struct Cli {
    /// File, directory, remote URL (hf://, https://, s3://, gs://), or '-' for stdin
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

    /// Disable all remote HTTP/cloud range requests (strictly local offline mode)
    #[arg(long, global = true)]
    offline: bool,

    /// Max remote bytes fetched per invocation in MB (default 24)
    #[arg(long, global = true, default_value_t = 24)]
    remote_budget_mb: u64,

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
        /// Sort diff entries worst-first by drift, abs, cos, snr, or name
        #[arg(long, value_enum, default_value_t = DiffSortArg::Drift)]
        sort: DiffSortArg,
        /// Force HF <-> GGUF canonical name alignment (auto-enabled when comparing GGUF vs non-GGUF)
        #[arg(long)]
        align_names: bool,
        /// Fetch bounded tensor values for remote diff (within --remote-budget-mb)
        #[arg(long)]
        values: bool,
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
    /// Install safe binary-Read redirect hook and slim SKILL.md for coding agents
    #[allow(clippy::struct_excessive_bools)]
    Init {
        #[arg(long)]
        claude: bool,
        #[arg(long)]
        codex: bool,
        #[arg(long)]
        cursor: bool,
        #[arg(long)]
        gemini: bool,
        #[arg(long)]
        antigravity: bool,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        global: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        uninstall: bool,
    },
    /// Internal PreToolUse Read hook handler (exits 2 on binary ML extensions, 0 otherwise)
    #[command(hide = true)]
    HookRead,
    /// Run lightweight local read-only stdio MCP server
    Mcp,
    /// Print CLI/format discovery schema (use with --json for machine-readable output)
    Help {
        /// Optional format name (parquet, arrow, safetensors, pytorch, onnx, numpy, gguf, tabular)
        format: Option<String>,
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

    if matches!(cli.command, Some(Commands::HookRead)) {
        let mut buf = String::new();
        let _ = io::stdin()
            .lock()
            .take(1024 * 1024)
            .read_to_string(&mut buf);
        let (code, stderr_msg) = evaluate_read_hook(&buf);
        if let Some(msg) = stderr_msg {
            eprintln!("{msg}");
        }
        return ExitCode::from(code as u8);
    }

    if matches!(cli.command, Some(Commands::Mcp)) {
        return match mcp::serve_mcp_stdio() {
            Ok(()) => ExitCode::from(0),
            Err(err) => {
                eprintln!("xpeek mcp: {err}");
                ExitCode::from(1)
            }
        };
    }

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
                offline: cli.offline,
                remote_budget_mb: cli.remote_budget_mb,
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
                offline: cli.offline,
                remote_budget_mb: cli.remote_budget_mb,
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
                slice_tensor_or_table_with_budget(
                    file,
                    selector.as_deref(),
                    *head,
                    cli.offline,
                    cli.remote_budget_mb,
                )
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
            sort,
            align_names,
            values,
        }) => {
            let opts = DiffOptions {
                atol: *atol,
                rtol: *rtol,
                max_elements: *max_elements,
                limit: if cli.group { 0 } else { cli.limit },
                offline: cli.offline,
                remote_budget_mb: cli.remote_budget_mb,
                filter: cli.filter.clone(),
                sort: (*sort).into(),
                align_names: if *align_names { Some(true) } else { None },
                values: *values,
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
                offline: cli.offline,
                remote_budget_mb: cli.remote_budget_mb,
                ..Default::default()
            };
            run_inspect_target(file, &opts).map(|r| {
                let code = r.exit_code();
                let check_ropts = RenderOptions { limit: 0, ..ropts };
                (render_inspect_with_opts(&r, mode, check_ropts), code)
            })
        }
        Some(Commands::Textconv { file }) => {
            let opts = InspectOptions {
                with_stats: false,
                limit: 0,
                offline: cli.offline,
                remote_budget_mb: cli.remote_budget_mb,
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
        Some(Commands::Init {
            claude,
            codex,
            cursor,
            gemini,
            antigravity,
            all,
            global,
            dry_run,
            uninstall,
        }) => {
            let opts = InitOptions {
                claude: *claude,
                codex: *codex,
                cursor: *cursor,
                gemini: *gemini,
                antigravity: *antigravity,
                all: *all,
                global: *global,
                dry_run: *dry_run,
                uninstall: *uninstall,
                root_override: None,
            };
            run_init(&opts).map(|s| (s, 0))
        }
        Some(Commands::Help { format }) => {
            if cli.json || format.is_some() {
                render_help_json(format.as_deref()).map(|s| (s, 0))
            } else {
                let mut cmd = Cli::command();
                Ok((cmd.render_long_help().to_string(), 0))
            }
        }
        Some(Commands::HookRead) | Some(Commands::Mcp) => unreachable!(),
        None => match &cli.file {
            Some(file) => {
                let opts = InspectOptions {
                    with_stats: false,
                    filter: cli.filter.clone(),
                    limit: if cli.group { 0 } else { cli.limit },
                    recursive: cli.recursive,
                    offline: cli.offline,
                    remote_budget_mb: cli.remote_budget_mb,
                    ..Default::default()
                };
                run_inspect_target(file, &opts).map(|r| {
                    let code = r.exit_code();
                    (render_inspect_with_opts(&r, mode, ropts), code)
                })
            }
            None => Err(
                "provide a file path, directory, remote URL (hf://, https://, s3://, gs://), or '-' for stdin (run `xpeek --help`)"
                    .to_string(),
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
