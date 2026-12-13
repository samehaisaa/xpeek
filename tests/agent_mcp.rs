use serde_json::Value;
use std::fs::File;
use std::io::{BufReader, Write};
use tempfile::tempdir;
use xpeek::agent::{evaluate_read_hook, render_help_json, run_init, InitOptions};
use xpeek::mcp::serve_mcp_io;

#[test]
fn read_hook_redirects_only_supported_binary_extensions() {
    for bin_path in [
        "data/train.parquet",
        "models/llama.safetensors",
        "checkpoints/epoch_3.pt",
        "checkpoints/pytorch_model.bin",
        "lora/adapter_model.bin",
        "weights/model.onnx",
        "quant/q4.gguf",
        "arrays/emb.npy",
        "hf/shard.arrow",
    ] {
        let payload = serde_json::json!({
            "tool_name": "Read",
            "tool_input": { "file_path": bin_path }
        })
        .to_string();
        let (code, msg) = evaluate_read_hook(&payload);
        assert_eq!(code, 2, "expected exit 2 for {bin_path}");
        let m = msg.expect("expected redirect message");
        assert!(m.contains("xpeek "));
        assert!(!m.contains("permissionDecision"));
        assert!(!m.contains("\"allow\""));
    }

    // Must NEVER intercept text, code, or secret files like .env
    for safe_path in [
        ".env",
        ".env.local",
        "src/main.rs",
        "README.md",
        "config.json",
        "small.csv",
        "notes.txt",
        "boot/firmware.bin",
    ] {
        let payload = serde_json::json!({
            "tool_name": "Read",
            "tool_input": { "file_path": safe_path }
        })
        .to_string();
        let (code, msg) = evaluate_read_hook(&payload);
        assert_eq!(code, 0, "must not intercept {safe_path}");
        assert!(msg.is_none());
    }

    // Malformed stdin must fail open cleanly with exit 0
    assert_eq!(evaluate_read_hook("not-json"), (0, None));
}

#[test]
fn init_merges_claude_settings_idempotently_and_uninstalls_cleanly() {
    let dir = tempdir().unwrap();
    let claude_dir = dir.path().join(".claude");
    std::fs::create_dir_all(&claude_dir).unwrap();
    let settings_path = claude_dir.join("settings.json");

    // Pre-existing user setting + hook that must be preserved untouched
    std::fs::write(
        &settings_path,
        r#"{
  "permissions": { "deny": ["Read(.env)"] },
  "hooks": {
    "PreToolUse": [
      { "matcher": "Bash", "hooks": [{ "type": "command", "command": "my-guard" }] }
    ]
  }
}"#,
    )
    .unwrap();

    // Dry-run leaves disk unchanged
    let dry = run_init(&InitOptions {
        claude: true,
        dry_run: true,
        root_override: Some(dir.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    assert!(dry.contains("[dry-run]"));
    assert!(!claude_dir.join("skills/xpeek/SKILL.md").exists());

    // Install twice (must be idempotent)
    let install_opts = InitOptions {
        all: true,
        root_override: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    run_init(&install_opts).unwrap();
    run_init(&install_opts).unwrap();

    let settings: Value =
        serde_json::from_str(&std::fs::read_to_string(&settings_path).unwrap()).unwrap();
    assert_eq!(settings["permissions"]["deny"][0], "Read(.env)");
    let pre = settings["hooks"]["PreToolUse"].as_array().unwrap();
    assert_eq!(pre.len(), 2); // my-guard + single xpeek hook-read
    assert!(claude_dir.join("skills/xpeek/SKILL.md").exists());
    assert!(dir.path().join(".codex/skills/xpeek/SKILL.md").exists());
    assert!(dir.path().join(".cursor/rules/xpeek.mdc").exists());
    assert!(dir.path().join(".gemini/skills/xpeek/SKILL.md").exists());
    assert!(dir.path().join(".agents/skills/xpeek/SKILL.md").exists());

    // Uninstall removes only xpeek entries while preserving user config
    run_init(&InitOptions {
        all: true,
        uninstall: true,
        root_override: Some(dir.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();

    let after: Value =
        serde_json::from_str(&std::fs::read_to_string(&settings_path).unwrap()).unwrap();
    assert_eq!(after["permissions"]["deny"][0], "Read(.env)");
    let pre_after = after["hooks"]["PreToolUse"].as_array().unwrap();
    assert_eq!(pre_after.len(), 1);
    assert!(!claude_dir.join("skills/xpeek/SKILL.md").exists());
    assert!(!dir.path().join(".cursor/rules/xpeek.mdc").exists());
}

#[test]
fn help_json_describes_all_formats_and_filters() {
    let full: Value = serde_json::from_str(&render_help_json(None).unwrap()).unwrap();
    assert_eq!(full["name"], "xpeek");
    assert_eq!(full["formats"].as_array().unwrap().len(), 8);

    let pq: Value = serde_json::from_str(&render_help_json(Some("parquet")).unwrap()).unwrap();
    assert_eq!(pq["id"], "parquet");
    assert!(render_help_json(Some("does_not_exist")).is_err());
}

#[test]
fn mcp_stdio_roundtrip_inspect_check_and_unknown_method() {
    let dir = tempdir().unwrap();
    let st_path = dir.path().join("w.safetensors");
    let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    {
        let mut f = File::create(&st_path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
    }

    let requests = [
        serde_json::json!({
            "jsonrpc":"2.0","id":1,"method":"initialize",
            "params":{"protocolVersion":"2025-03-26"}
        }),
        serde_json::json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        serde_json::json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        serde_json::json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{"name":"xpeek_inspect","arguments":{"path": st_path.display().to_string()}}
        }),
        serde_json::json!({
            "jsonrpc":"2.0","id":4,"method":"tools/call",
            "params":{"name":"xpeek_check","arguments":{"path": st_path.display().to_string()}}
        }),
        serde_json::json!({"jsonrpc":"2.0","id":5,"method":"nonexistent/method"}),
    ];

    let input = requests
        .iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let mut output = Vec::new();
    serve_mcp_io(BufReader::new(input.as_bytes()), &mut output).unwrap();

    let out_str = String::from_utf8(output).unwrap();
    let lines: Vec<Value> = out_str
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Notification must not produce a response: 6 inputs -> 5 responses
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "xpeek");
    assert_eq!(lines[1]["id"], 2);
    let tools = lines[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 5);
    for t in tools {
        assert_eq!(t["annotations"]["readOnlyHint"], true);
        assert_eq!(t["annotations"]["destructiveHint"], false);
        assert_eq!(t["annotations"]["idempotentHint"], true);
    }
    assert_eq!(lines[2]["id"], 3);
    assert_eq!(lines[2]["result"]["isError"], false);
    assert!(lines[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("format: safetensors"));
    assert_eq!(lines[3]["id"], 4);
    assert_eq!(lines[3]["result"]["isError"], false);
    assert_eq!(lines[4]["id"], 5);
    assert_eq!(lines[4]["error"]["code"], -32601);
}

#[test]
fn plugin_and_registry_manifests_match_package_version() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let pkg_ver = env!("CARGO_PKG_VERSION");

    let plugin: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join(".claude-plugin/plugin.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(plugin["name"], "xpeek");
    assert_eq!(plugin["version"], pkg_ver);

    let market: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join(".claude-plugin/marketplace.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(market["version"], pkg_ver);
    assert_eq!(market["plugins"][0]["version"], pkg_ver);
    assert_eq!(market["plugins"][0]["source"], "./");

    let hooks: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("hooks/hooks.json")).unwrap())
            .unwrap();
    assert_eq!(hooks["hooks"]["PreToolUse"][0]["matcher"], "Read");

    let mcp_cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(".mcp.json")).unwrap()).unwrap();
    assert_eq!(mcp_cfg["mcpServers"]["xpeek"]["command"], "uvx");

    let srv: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("server.json")).unwrap()).unwrap();
    assert_eq!(srv["name"], "io.github.samehaisaa/xpeek");
    assert_eq!(srv["version"], pkg_ver);
    assert_eq!(srv["packages"][0]["version"], pkg_ver);

    assert!(root.join("skills/xpeek/SKILL.md").is_file());
    assert!(xpeek::formats::is_supported_extension(
        std::path::Path::new("pytorch_model.bin")
    ));
    assert!(!xpeek::formats::is_supported_extension(
        std::path::Path::new("firmware.bin")
    ));
}
