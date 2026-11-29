use crate::ir::{SecurityStatus, SecurityVerdict};
use std::collections::{BTreeSet, HashMap};
use std::io::{Cursor, Read};
use std::rc::Rc;
use zip::ZipArchive;

const MAX_OPS: usize = 2_000_000;
const MAX_STACK: usize = 200_000;
const MAX_ALLOC_BYTES: usize = 64 * 1024 * 1024;
const MAX_NESTED_DEPTH: usize = 4;

#[derive(Debug, Clone)]
pub enum PickleValue {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Rc<Vec<u8>>),
    Tuple(Vec<PickleValue>),
    List(usize),
    Dict(usize),
    Global { module: String, name: String },
    PersId(Box<PickleValue>),
    Object(usize),
}

#[derive(Debug, Clone)]
pub struct ObjectNode {
    pub module: String,
    pub name: String,
    pub args: Vec<PickleValue>,
    pub state: Option<PickleValue>,
}

#[derive(Debug, Default)]
pub struct PickleArena {
    pub lists: Vec<Vec<PickleValue>>,
    pub dicts: Vec<Vec<(PickleValue, PickleValue)>>,
    pub objects: Vec<ObjectNode>,
}

impl PickleArena {
    fn new_list(&mut self, items: Vec<PickleValue>) -> usize {
        let id = self.lists.len();
        self.lists.push(items);
        id
    }

    fn new_dict(&mut self, pairs: Vec<(PickleValue, PickleValue)>) -> usize {
        let id = self.dicts.len();
        self.dicts.push(pairs);
        id
    }

    fn new_object(&mut self, module: String, name: String, args: Vec<PickleValue>) -> usize {
        let id = self.objects.len();
        self.objects.push(ObjectNode {
            module,
            name,
            args,
            state: None,
        });
        id
    }
}

#[derive(Debug)]
pub struct PickleAnalysis {
    pub protocol: u8,
    pub roots: Vec<PickleValue>,
    pub arena: PickleArena,
    pub security: SecurityVerdict,
    pub op_count: usize,
}

#[derive(Debug, Clone)]
enum StackItem {
    Mark,
    Val(PickleValue),
}

#[derive(Default)]
struct AuditLog {
    danger: BTreeSet<String>,
    warn: BTreeSet<String>,
    globals_seen: BTreeSet<String>,
}

impl AuditLog {
    fn record_global(&mut self, module: &str, name: &str, prefix: &str) {
        let full = format!("{module}.{name}");
        self.globals_seen.insert(full.clone());
        match classify_global(module, name) {
            GlobalRisk::Safe => {}
            GlobalRisk::Warn => {
                self.warn
                    .insert(format!("{prefix}non-weights-only global: {full}"));
            }
            GlobalRisk::Danger => {
                self.danger
                    .insert(format!("{prefix}dangerous callable: {full}"));
            }
        }
    }

    fn into_verdict(self) -> SecurityVerdict {
        if !self.danger.is_empty() {
            let mut findings: Vec<String> = self.danger.into_iter().collect();
            findings.extend(self.warn);
            let count = findings.len();
            SecurityVerdict {
                status: SecurityStatus::Danger,
                summary: format!(
                    "unsafe pickle opcodes detected ({count} finding{})",
                    if count == 1 { "" } else { "s" }
                ),
                findings,
            }
        } else if !self.warn.is_empty() {
            let findings: Vec<String> = self.warn.into_iter().collect();
            let count = findings.len();
            SecurityVerdict {
                status: SecurityStatus::Warn,
                summary: format!(
                    "not weights_only-compatible ({count} non-allowlisted global{})",
                    if count == 1 { "" } else { "s" }
                ),
                findings,
            }
        } else {
            SecurityVerdict {
                status: SecurityStatus::Safe,
                summary: "weights_only-compatible; 0 suspicious opcodes".to_string(),
                findings: Vec::new(),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobalRisk {
    Safe,
    Warn,
    Danger,
}

fn classify_global(module: &str, name: &str) -> GlobalRisk {
    const DANGER_MODULES: &[&str] = &[
        "os",
        "posix",
        "nt",
        "subprocess",
        "pty",
        "commands",
        "popen2",
        "webbrowser",
        "socket",
        "http",
        "urllib",
        "requests",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "shutil",
        "ctypes",
        "cffi",
        "runpy",
        "importlib",
        "imp",
        "pydoc",
        "pkgutil",
        "pipes",
        "sqlite3",
        "trace",
        "cgitb",
        "wsgiref",
        "code",
        "codeop",
        "marshal",
        "pickle",
        "_pickle",
        "cPickle",
        "cloudpickle",
        "dill",
        "shelve",
        "bdb",
        "pdb",
        "doctest",
        "timeit",
        "asyncio",
        "multiprocessing",
        "threading",
        "signal",
        "tempfile",
        "pathlib",
        "glob",
        "sys",
        "pip",
        "ensurepip",
        "venv",
        "distutils",
        "setuptools",
        "tarfile",
        "zipfile",
        "winreg",
        "msvcrt",
        "fcntl",
        "resource",
        "mmap",
    ];

    let top_mod = module.split('.').next().unwrap_or(module);
    if DANGER_MODULES.contains(&top_mod) {
        return GlobalRisk::Danger;
    }

    if module == "logging.config" || module.starts_with("logging.config.") {
        return GlobalRisk::Danger;
    }

    if (module == "uuid" && matches!(name, "_get_command_stdout" | "_popen"))
        || ((module == "codecs" || module == "_codecs") && name == "open")
        || ((module == "io" || module == "_io") && matches!(name, "open" | "FileIO"))
    {
        return GlobalRisk::Danger;
    }

    if module == "builtins" || module == "__builtin__" {
        return match name {
            "set" | "frozenset" | "slice" | "complex" | "bytes" | "bytearray" | "dict" | "list"
            | "tuple" | "int" | "float" | "str" | "bool" | "range" | "object" => GlobalRisk::Safe,
            "eval" | "exec" | "execfile" | "__import__" | "compile" | "open" | "getattr"
            | "setattr" | "delattr" | "globals" | "locals" | "vars" | "breakpoint" | "input"
            | "type" => GlobalRisk::Danger,
            _ => GlobalRisk::Warn,
        };
    }

    if module == "operator" && matches!(name, "attrgetter" | "methodcaller" | "itemgetter" | "call")
    {
        return GlobalRisk::Danger;
    }

    if (module == "functools" && matches!(name, "partial" | "reduce"))
        || (module == "types" && matches!(name, "CodeType" | "FunctionType" | "ModuleType"))
        || (module == "gc" && matches!(name, "get_objects" | "get_referrers"))
    {
        return GlobalRisk::Danger;
    }

    if (module == "torch" && matches!(name, "load"))
        || module.starts_with("torch.hub")
        || module.starts_with("torch.jit")
        || module.starts_with("torch.package")
        || (module == "numpy" && name == "load")
        || module.starts_with("numpy.f2py")
        || module.starts_with("numpy.testing")
    {
        return GlobalRisk::Danger;
    }

    if module == "torch.storage" && name == "_load_from_bytes" {
        // Handled with recursive nested pickle inspection in REDUCE; baseline WARN
        // because _load_from_bytes invokes pickle.loads and is blocked by weights_only.
        return GlobalRisk::Warn;
    }

    if module == "collections" && name == "OrderedDict" {
        return GlobalRisk::Safe;
    }

    if module == "torch._utils"
        && matches!(
            name,
            "_rebuild_tensor"
                | "_rebuild_tensor_v2"
                | "_rebuild_tensor_v3"
                | "_rebuild_parameter"
                | "_rebuild_parameter_with_state"
                | "_rebuild_qtensor"
                | "_rebuild_sparse_tensor"
                | "_rebuild_sparse_csr_tensor"
                | "_rebuild_nested_tensor"
                | "_rebuild_device_tensor_from_numpy"
                | "_rebuild_meta_tensor_no_storage"
        )
    {
        return GlobalRisk::Safe;
    }

    if module == "torch"
        && (name.ends_with("Storage")
            || matches!(
                name,
                "Size"
                    | "dtype"
                    | "device"
                    | "memory_format"
                    | "layout"
                    | "qscheme"
                    | "float32"
                    | "float"
                    | "float64"
                    | "double"
                    | "float16"
                    | "half"
                    | "bfloat16"
                    | "int64"
                    | "long"
                    | "int32"
                    | "int"
                    | "int16"
                    | "short"
                    | "int8"
                    | "uint8"
                    | "uint16"
                    | "uint32"
                    | "uint64"
                    | "bool"
                    | "float8_e4m3fn"
                    | "float8_e5m2"
                    | "complex64"
                    | "cfloat"
                    | "complex128"
                    | "cdouble"
                    | "quint8"
                    | "qint8"
                    | "qint32"
            ))
    {
        return GlobalRisk::Safe;
    }

    if module == "torch.storage"
        && matches!(name, "TypedStorage" | "_TypedStorage" | "_UntypedStorage")
    {
        return GlobalRisk::Safe;
    }

    if module == "torch.nn.parameter" && name == "Parameter" {
        return GlobalRisk::Safe;
    }

    if (module == "_codecs" || module == "codecs") && name == "encode" {
        // Audited further on REDUCE to ensure safe text encoding args.
        return GlobalRisk::Safe;
    }

    GlobalRisk::Warn
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.buf.len() {
            return Err("unexpected EOF in pickle stream".to_string());
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > MAX_ALLOC_BYTES {
            return Err(format!("pickle field length {n} exceeds safety limit"));
        }
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "pickle cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF in pickle stream".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_i32_le(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64_le(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_f64_be(&mut self) -> Result<f64, String> {
        Ok(f64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_line(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.buf.len() {
            if self.buf[self.pos] == b'\n' {
                let mut end = self.pos;
                if end > start && self.buf[end - 1] == b'\r' {
                    end -= 1;
                }
                self.pos += 1;
                return Ok(String::from_utf8_lossy(&self.buf[start..end]).into_owned());
            }
            self.pos += 1;
        }
        Err("unterminated line in pickle stream".to_string())
    }
}

fn decode_signed_le(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return Some(0);
    }
    if bytes.len() > 8 {
        return None;
    }
    let neg = (bytes[bytes.len() - 1] & 0x80) != 0;
    let mut padded = if neg { [0xFFu8; 8] } else { [0u8; 8] };
    padded[..bytes.len()].copy_from_slice(bytes);
    Some(i64::from_le_bytes(padded))
}

fn unquote_pickle_string(raw: &str) -> String {
    let trimmed = raw.trim();
    let inner = if (trimmed.starts_with('\'') && trimmed.ends_with('\''))
        || (trimmed.starts_with('"') && trimmed.ends_with('"'))
    {
        if trimmed.len() >= 2 {
            &trimmed[1..trimmed.len() - 1]
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    inner
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\'", "'")
        .replace("\\\"", "\"")
        .replace("\\\\", "\\")
}

fn pop_val(stack: &mut Vec<StackItem>) -> Result<PickleValue, String> {
    match stack.pop() {
        Some(StackItem::Val(v)) => Ok(v),
        Some(StackItem::Mark) => Err("unexpected MARK on pickle stack".to_string()),
        None => Err("pickle stack underflow".to_string()),
    }
}

fn pop_to_mark(stack: &mut Vec<StackItem>) -> Result<Vec<PickleValue>, String> {
    let mut items = Vec::new();
    while let Some(item) = stack.pop() {
        match item {
            StackItem::Mark => {
                items.reverse();
                return Ok(items);
            }
            StackItem::Val(v) => items.push(v),
        }
    }
    Err("unmatched MARK on pickle stack".to_string())
}

fn peek_val_mut(stack: &mut [StackItem]) -> Result<&mut PickleValue, String> {
    match stack.last_mut() {
        Some(StackItem::Val(v)) => Ok(v),
        Some(StackItem::Mark) => Err("expected value on pickle stack, found MARK".to_string()),
        None => Err("pickle stack underflow".to_string()),
    }
}

fn push_val(stack: &mut Vec<StackItem>, v: PickleValue) -> Result<(), String> {
    if stack.len() >= MAX_STACK {
        return Err("pickle stack exceeded safety limit".to_string());
    }
    stack.push(StackItem::Val(v));
    Ok(())
}

/// Check whether `bytes` contains all leading pickle streams without hitting a truncated EOF
/// mid-stream. Used for bounded HTTP Range peeking of legacy pre-ZIP PyTorch `.bin`/`.pt` files
/// where pickle streams sit at byte 0 followed by raw binary tensor storage.
pub fn is_complete_pickle_prefix(bytes: &[u8], at_file_eof: bool) -> bool {
    let mut arena = PickleArena::default();
    let mut audit = AuditLog::default();
    let mut max_protocol = 0u8;
    let mut total_ops = 0usize;
    let mut streams = 0usize;
    let mut reader = Reader::new(bytes);

    while reader.remaining() > 0 {
        let start_pos = reader.pos;
        match run_single_stream(
            &mut reader,
            &mut arena,
            &mut audit,
            "",
            0,
            &mut max_protocol,
            &mut total_ops,
        ) {
            Ok(_) => {
                streams += 1;
            }
            Err(e) => {
                if e.contains("unexpected EOF") {
                    return false;
                }
                // Stopped on non-pickle raw binary tensor payload after parsing complete streams.
                return streams >= 1 && reader.pos > start_pos;
            }
        }
    }
    streams >= 1 && at_file_eof
}

/// Analyze one or more concatenated pickle streams without executing any code.
pub fn analyze_pickle(bytes: &[u8]) -> Result<PickleAnalysis, String> {
    let mut arena = PickleArena::default();
    let mut audit = AuditLog::default();
    let mut roots = Vec::new();
    let mut max_protocol = 0u8;
    let mut total_ops = 0usize;

    let mut reader = Reader::new(bytes);
    while reader.remaining() > 0 {
        let start_pos = reader.pos;
        match run_single_stream(
            &mut reader,
            &mut arena,
            &mut audit,
            "",
            0,
            &mut max_protocol,
            &mut total_ops,
        ) {
            Ok(root) => roots.push(root),
            Err(e) => {
                // If we already parsed at least one valid stream (e.g., legacy multi-pickle
                // PyTorch file followed by raw binary tensor storage bytes), stop cleanly.
                if !roots.is_empty() && reader.pos > start_pos {
                    break;
                }
                return Err(e);
            }
        }
    }

    if roots.is_empty() {
        return Err("empty pickle stream".to_string());
    }

    Ok(PickleAnalysis {
        protocol: max_protocol,
        roots,
        arena,
        security: audit.into_verdict(),
        op_count: total_ops,
    })
}

fn run_single_stream(
    r: &mut Reader<'_>,
    arena: &mut PickleArena,
    audit: &mut AuditLog,
    prefix: &str,
    depth: usize,
    max_protocol: &mut u8,
    total_ops: &mut usize,
) -> Result<PickleValue, String> {
    let mut stack: Vec<StackItem> = Vec::with_capacity(64);
    let mut memo: HashMap<u64, PickleValue> = HashMap::new();

    loop {
        if *total_ops >= MAX_OPS {
            return Err("pickle opcode limit exceeded".to_string());
        }
        let op = r.read_u8()?;
        *total_ops += 1;

        match op {
            // PROTO (0x80)
            0x80 => {
                let ver = r.read_u8()?;
                if ver > 5 {
                    return Err(format!("unsupported pickle protocol {ver}"));
                }
                if ver > *max_protocol {
                    *max_protocol = ver;
                }
            }
            // FRAME (0x95)
            0x95 => {
                let _frame_len = r.read_u64_le()?;
            }
            // STOP ('.')
            b'.' => {
                return Ok(pop_val(&mut stack).unwrap_or(PickleValue::None));
            }
            // MARK ('(')
            b'(' => stack.push(StackItem::Mark),
            // POP ('0')
            b'0' => {
                let _ = stack.pop();
            }
            // POP_MARK ('1')
            b'1' => {
                let _ = pop_to_mark(&mut stack)?;
            }
            // DUP ('2')
            b'2' => {
                let top = match stack.last() {
                    Some(StackItem::Val(v)) => v.clone(),
                    _ => return Err("DUP on empty stack or MARK".to_string()),
                };
                push_val(&mut stack, top)?;
            }
            // NONE ('N')
            b'N' => push_val(&mut stack, PickleValue::None)?,
            // NEWTRUE (0x88)
            0x88 => push_val(&mut stack, PickleValue::Bool(true))?,
            // NEWFALSE (0x89)
            0x89 => push_val(&mut stack, PickleValue::Bool(false))?,
            // INT ('I')
            b'I' => {
                let line = r.read_line()?;
                let v = if line == "00" {
                    PickleValue::Bool(false)
                } else if line == "01" {
                    PickleValue::Bool(true)
                } else if let Ok(i) = line.parse::<i64>() {
                    PickleValue::Int(i)
                } else {
                    PickleValue::Str(line)
                };
                push_val(&mut stack, v)?;
            }
            // BININT ('J')
            b'J' => {
                let v = r.read_i32_le()? as i64;
                push_val(&mut stack, PickleValue::Int(v))?;
            }
            // BININT1 ('K')
            b'K' => {
                let v = r.read_u8()? as i64;
                push_val(&mut stack, PickleValue::Int(v))?;
            }
            // BININT2 ('M')
            b'M' => {
                let v = r.read_u16_le()? as i64;
                push_val(&mut stack, PickleValue::Int(v))?;
            }
            // LONG ('L')
            b'L' => {
                let line = r.read_line()?;
                let clean = line.trim_end_matches('L');
                let v = match clean.parse::<i64>() {
                    Ok(i) => PickleValue::Int(i),
                    Err(_) => PickleValue::Str(clean.to_string()),
                };
                push_val(&mut stack, v)?;
            }
            // LONG1 (0x8a)
            0x8a => {
                let n = r.read_u8()? as usize;
                let raw = r.take(n)?;
                let v = match decode_signed_le(raw) {
                    Some(i) => PickleValue::Int(i),
                    None => PickleValue::Bytes(Rc::new(raw.to_vec())),
                };
                push_val(&mut stack, v)?;
            }
            // LONG4 (0x8b)
            0x8b => {
                let n = r.read_i32_le()?;
                if n < 0 {
                    return Err("negative LONG4 length".to_string());
                }
                let raw = r.take(n as usize)?;
                let v = match decode_signed_le(raw) {
                    Some(i) => PickleValue::Int(i),
                    None => PickleValue::Bytes(Rc::new(raw.to_vec())),
                };
                push_val(&mut stack, v)?;
            }
            // FLOAT ('F')
            b'F' => {
                let line = r.read_line()?;
                let f = line.parse::<f64>().unwrap_or(f64::NAN);
                push_val(&mut stack, PickleValue::Float(f))?;
            }
            // BINFLOAT ('G')
            b'G' => {
                let f = r.read_f64_be()?;
                push_val(&mut stack, PickleValue::Float(f))?;
            }
            // STRING ('S')
            b'S' => {
                let line = r.read_line()?;
                push_val(&mut stack, PickleValue::Str(unquote_pickle_string(&line)))?;
            }
            // BINSTRING ('T')
            b'T' => {
                let n = r.read_i32_le()?;
                if n < 0 {
                    return Err("negative BINSTRING length".to_string());
                }
                let raw = r.take(n as usize)?;
                push_val(
                    &mut stack,
                    PickleValue::Str(String::from_utf8_lossy(raw).into_owned()),
                )?;
            }
            // SHORT_BINSTRING ('U')
            b'U' => {
                let n = r.read_u8()? as usize;
                let raw = r.take(n)?;
                push_val(
                    &mut stack,
                    PickleValue::Str(String::from_utf8_lossy(raw).into_owned()),
                )?;
            }
            // UNICODE ('V')
            b'V' => {
                let line = r.read_line()?;
                push_val(&mut stack, PickleValue::Str(line))?;
            }
            // BINUNICODE ('X')
            b'X' => {
                let n = r.read_u32_le()? as usize;
                let raw = r.take(n)?;
                push_val(
                    &mut stack,
                    PickleValue::Str(String::from_utf8_lossy(raw).into_owned()),
                )?;
            }
            // SHORT_BINUNICODE (0x8c)
            0x8c => {
                let n = r.read_u8()? as usize;
                let raw = r.take(n)?;
                push_val(
                    &mut stack,
                    PickleValue::Str(String::from_utf8_lossy(raw).into_owned()),
                )?;
            }
            // BINUNICODE8 (0x8d)
            0x8d => {
                let n = r.read_u64_le()? as usize;
                let raw = r.take(n)?;
                push_val(
                    &mut stack,
                    PickleValue::Str(String::from_utf8_lossy(raw).into_owned()),
                )?;
            }
            // BINBYTES ('B')
            b'B' => {
                let n = r.read_u32_le()? as usize;
                let raw = r.take(n)?;
                push_val(&mut stack, PickleValue::Bytes(Rc::new(raw.to_vec())))?;
            }
            // SHORT_BINBYTES ('C')
            b'C' => {
                let n = r.read_u8()? as usize;
                let raw = r.take(n)?;
                push_val(&mut stack, PickleValue::Bytes(Rc::new(raw.to_vec())))?;
            }
            // BINBYTES8 (0x8e) | BYTEARRAY8 (0x96)
            0x8e | 0x96 => {
                let n = r.read_u64_le()? as usize;
                let raw = r.take(n)?;
                push_val(&mut stack, PickleValue::Bytes(Rc::new(raw.to_vec())))?;
            }
            // NEXT_BUFFER (0x97)
            0x97 => {
                audit.warn.insert(format!(
                    "{prefix}out-of-band pickle v5 buffer (NEXT_BUFFER)"
                ));
                push_val(&mut stack, PickleValue::None)?;
            }
            // READONLY_BUFFER (0x98)
            0x98 => {}
            // EMPTY_TUPLE (')')
            b')' => push_val(&mut stack, PickleValue::Tuple(Vec::new()))?,
            // TUPLE ('t')
            b't' => {
                let items = pop_to_mark(&mut stack)?;
                push_val(&mut stack, PickleValue::Tuple(items))?;
            }
            // TUPLE1 (0x85)
            0x85 => {
                let a = pop_val(&mut stack)?;
                push_val(&mut stack, PickleValue::Tuple(vec![a]))?;
            }
            // TUPLE2 (0x86)
            0x86 => {
                let b = pop_val(&mut stack)?;
                let a = pop_val(&mut stack)?;
                push_val(&mut stack, PickleValue::Tuple(vec![a, b]))?;
            }
            // TUPLE3 (0x87)
            0x87 => {
                let c = pop_val(&mut stack)?;
                let b = pop_val(&mut stack)?;
                let a = pop_val(&mut stack)?;
                push_val(&mut stack, PickleValue::Tuple(vec![a, b, c]))?;
            }
            // EMPTY_LIST (']')
            b']' => {
                let id = arena.new_list(Vec::new());
                push_val(&mut stack, PickleValue::List(id))?;
            }
            // LIST ('l')
            b'l' => {
                let items = pop_to_mark(&mut stack)?;
                let id = arena.new_list(items);
                push_val(&mut stack, PickleValue::List(id))?;
            }
            // APPEND ('a')
            b'a' => {
                let val = pop_val(&mut stack)?;
                if let PickleValue::List(id) = peek_val_mut(&mut stack)? {
                    arena.lists[*id].push(val);
                }
            }
            // APPENDS ('e')
            b'e' => {
                let items = pop_to_mark(&mut stack)?;
                if let PickleValue::List(id) = peek_val_mut(&mut stack)? {
                    arena.lists[*id].extend(items);
                }
            }
            // EMPTY_SET (0x8f)
            0x8f => {
                let id = arena.new_list(Vec::new());
                push_val(&mut stack, PickleValue::List(id))?;
            }
            // ADDITEMS (0x90)
            0x90 => {
                let items = pop_to_mark(&mut stack)?;
                if let PickleValue::List(id) = peek_val_mut(&mut stack)? {
                    arena.lists[*id].extend(items);
                }
            }
            // FROZENSET (0x91)
            0x91 => {
                let items = pop_to_mark(&mut stack)?;
                push_val(&mut stack, PickleValue::Tuple(items))?;
            }
            // EMPTY_DICT ('}')
            b'}' => {
                let id = arena.new_dict(Vec::new());
                push_val(&mut stack, PickleValue::Dict(id))?;
            }
            // DICT ('d')
            b'd' => {
                let items = pop_to_mark(&mut stack)?;
                let mut pairs = Vec::with_capacity(items.len() / 2);
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    pairs.push((k, v));
                }
                let id = arena.new_dict(pairs);
                push_val(&mut stack, PickleValue::Dict(id))?;
            }
            // SETITEM ('s')
            b's' => {
                let val = pop_val(&mut stack)?;
                let key = pop_val(&mut stack)?;
                if let PickleValue::Dict(id) = peek_val_mut(&mut stack)? {
                    arena.dicts[*id].push((key, val));
                }
            }
            // SETITEMS ('u')
            b'u' => {
                let items = pop_to_mark(&mut stack)?;
                if let PickleValue::Dict(id) = peek_val_mut(&mut stack)? {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        arena.dicts[*id].push((k, v));
                    }
                }
            }
            // PUT ('p')
            b'p' => {
                let idx = r
                    .read_line()?
                    .parse::<u64>()
                    .map_err(|_| "invalid PUT index".to_string())?;
                let top = peek_val_mut(&mut stack)?.clone();
                memo.insert(idx, top);
            }
            // BINPUT ('q')
            b'q' => {
                let idx = r.read_u8()? as u64;
                let top = peek_val_mut(&mut stack)?.clone();
                memo.insert(idx, top);
            }
            // LONG_BINPUT ('r')
            b'r' => {
                let idx = r.read_u32_le()? as u64;
                let top = peek_val_mut(&mut stack)?.clone();
                memo.insert(idx, top);
            }
            // MEMOIZE (0x94)
            0x94 => {
                let idx = memo.len() as u64;
                let top = peek_val_mut(&mut stack)?.clone();
                memo.insert(idx, top);
            }
            // GET ('g')
            b'g' => {
                let idx = r
                    .read_line()?
                    .parse::<u64>()
                    .map_err(|_| "invalid GET index".to_string())?;
                let val = memo.get(&idx).cloned().unwrap_or(PickleValue::None);
                push_val(&mut stack, val)?;
            }
            // BINGET ('h')
            b'h' => {
                let idx = r.read_u8()? as u64;
                let val = memo.get(&idx).cloned().unwrap_or(PickleValue::None);
                push_val(&mut stack, val)?;
            }
            // LONG_BINGET ('j')
            b'j' => {
                let idx = r.read_u32_le()? as u64;
                let val = memo.get(&idx).cloned().unwrap_or(PickleValue::None);
                push_val(&mut stack, val)?;
            }
            // PERSID ('P')
            b'P' => {
                let line = r.read_line()?;
                push_val(
                    &mut stack,
                    PickleValue::PersId(Box::new(PickleValue::Str(line))),
                )?;
            }
            // BINPERSID ('Q')
            b'Q' => {
                let pid = pop_val(&mut stack)?;
                push_val(&mut stack, PickleValue::PersId(Box::new(pid)))?;
            }
            // GLOBAL ('c')
            b'c' => {
                let module = r.read_line()?;
                let name = r.read_line()?;
                audit.record_global(&module, &name, prefix);
                push_val(&mut stack, PickleValue::Global { module, name })?;
            }
            // STACK_GLOBAL (0x93)
            0x93 => {
                let name_v = pop_val(&mut stack)?;
                let mod_v = pop_val(&mut stack)?;
                match (mod_v, name_v) {
                    (PickleValue::Str(module), PickleValue::Str(name)) => {
                        audit.record_global(&module, &name, prefix);
                        push_val(&mut stack, PickleValue::Global { module, name })?;
                    }
                    _ => {
                        audit.danger.insert(format!(
                            "{prefix}dynamic STACK_GLOBAL with non-string module/name"
                        ));
                        push_val(
                            &mut stack,
                            PickleValue::Global {
                                module: "<dynamic>".to_string(),
                                name: "<dynamic>".to_string(),
                            },
                        )?;
                    }
                }
            }
            // INST ('i')
            b'i' => {
                let module = r.read_line()?;
                let name = r.read_line()?;
                let args = pop_to_mark(&mut stack)?;
                audit.record_global(&module, &name, prefix);
                let val = apply_call(
                    &module,
                    &name,
                    args,
                    arena,
                    audit,
                    prefix,
                    depth,
                    max_protocol,
                    total_ops,
                );
                push_val(&mut stack, val)?;
            }
            // OBJ ('o')
            b'o' => {
                let mut items = pop_to_mark(&mut stack)?;
                if items.is_empty() {
                    return Err("OBJ opcode with empty mark frame".to_string());
                }
                let cls = items.remove(0);
                let val = invoke_callable(
                    cls,
                    items,
                    arena,
                    audit,
                    prefix,
                    depth,
                    max_protocol,
                    total_ops,
                );
                push_val(&mut stack, val)?;
            }
            // REDUCE ('R')
            b'R' => {
                let args_val = pop_val(&mut stack)?;
                let callable = pop_val(&mut stack)?;
                let args = match args_val {
                    PickleValue::Tuple(v) => v,
                    other => vec![other],
                };
                let val = invoke_callable(
                    callable,
                    args,
                    arena,
                    audit,
                    prefix,
                    depth,
                    max_protocol,
                    total_ops,
                );
                push_val(&mut stack, val)?;
            }
            // NEWOBJ (0x81)
            0x81 => {
                let args_val = pop_val(&mut stack)?;
                let cls = pop_val(&mut stack)?;
                let args = match args_val {
                    PickleValue::Tuple(v) => v,
                    other => vec![other],
                };
                let val = invoke_callable(
                    cls,
                    args,
                    arena,
                    audit,
                    prefix,
                    depth,
                    max_protocol,
                    total_ops,
                );
                push_val(&mut stack, val)?;
            }
            // NEWOBJ_EX (0x92)
            0x92 => {
                let kwargs = pop_val(&mut stack)?;
                let args_val = pop_val(&mut stack)?;
                let cls = pop_val(&mut stack)?;
                audit_build_state(&kwargs, arena, audit, prefix, "NEWOBJ_EX");
                let args = match args_val {
                    PickleValue::Tuple(v) => v,
                    other => vec![other],
                };
                let val = invoke_callable(
                    cls,
                    args,
                    arena,
                    audit,
                    prefix,
                    depth,
                    max_protocol,
                    total_ops,
                );
                if let PickleValue::Object(id) = &val {
                    arena.objects[*id].state = Some(kwargs);
                }
                push_val(&mut stack, val)?;
            }
            // BUILD ('b')
            b'b' => {
                let state = pop_val(&mut stack)?;
                audit_build_state(&state, arena, audit, prefix, "BUILD");
                if let PickleValue::Object(id) = peek_val_mut(&mut stack)? {
                    arena.objects[*id].state = Some(state);
                }
            }
            // EXT1 (0x82), EXT2 (0x83), EXT4 (0x84)
            0x82 => {
                let code = r.read_u8()? as i64;
                audit.warn.insert(format!(
                    "{prefix}pickle extension registry code EXT1({code})"
                ));
                push_val(
                    &mut stack,
                    PickleValue::Global {
                        module: "<ext>".to_string(),
                        name: code.to_string(),
                    },
                )?;
            }
            0x83 => {
                let code = r.read_u16_le()? as i64;
                audit.warn.insert(format!(
                    "{prefix}pickle extension registry code EXT2({code})"
                ));
                push_val(
                    &mut stack,
                    PickleValue::Global {
                        module: "<ext>".to_string(),
                        name: code.to_string(),
                    },
                )?;
            }
            0x84 => {
                let code = r.read_i32_le()? as i64;
                audit.warn.insert(format!(
                    "{prefix}pickle extension registry code EXT4({code})"
                ));
                push_val(
                    &mut stack,
                    PickleValue::Global {
                        module: "<ext>".to_string(),
                        name: code.to_string(),
                    },
                )?;
            }
            other => {
                return Err(format!("unknown pickle opcode 0x{other:02x}"));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_callable(
    callable: PickleValue,
    args: Vec<PickleValue>,
    arena: &mut PickleArena,
    audit: &mut AuditLog,
    prefix: &str,
    depth: usize,
    max_protocol: &mut u8,
    total_ops: &mut usize,
) -> PickleValue {
    match callable {
        PickleValue::Global { module, name } => apply_call(
            &module,
            &name,
            args,
            arena,
            audit,
            prefix,
            depth,
            max_protocol,
            total_ops,
        ),
        other => {
            // Calling a dynamically computed object (e.g. getattr(os, 'system')('...')).
            let desc = match &other {
                PickleValue::Object(id) => {
                    let obj = &arena.objects[*id];
                    format!("{}.{}", obj.module, obj.name)
                }
                _ => "<dynamic>".to_string(),
            };
            audit.danger.insert(format!(
                "{prefix}REDUCE/NEWOBJ invokes non-global callable ({desc})"
            ));
            let id = arena.new_object("<dynamic>".to_string(), desc, args);
            PickleValue::Object(id)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_call(
    module: &str,
    name: &str,
    args: Vec<PickleValue>,
    arena: &mut PickleArena,
    audit: &mut AuditLog,
    prefix: &str,
    depth: usize,
    max_protocol: &mut u8,
    total_ops: &mut usize,
) -> PickleValue {
    // Handle collections.OrderedDict directly as a mutable Dict so SETITEMS populates it.
    if module == "collections" && name == "OrderedDict" {
        let mut pairs = Vec::new();
        if let Some(first) = args.first() {
            let items: Option<Vec<PickleValue>> = match first {
                PickleValue::List(id) => Some(arena.lists[*id].clone()),
                PickleValue::Tuple(v) => Some(v.clone()),
                _ => None,
            };
            if let Some(list_items) = items {
                for pair in list_items {
                    if let PickleValue::Tuple(mut kv) = pair {
                        if kv.len() == 2 {
                            let v = kv.pop().unwrap();
                            let k = kv.pop().unwrap();
                            pairs.push((k, v));
                        }
                    }
                }
            }
        }
        let id = arena.new_dict(pairs);
        return PickleValue::Dict(id);
    }

    // Python 2/3 pickle byte-encoding helper: _codecs.encode(str, 'latin1').
    if (module == "_codecs" || module == "codecs") && name == "encode" {
        if let (Some(PickleValue::Str(s)), Some(PickleValue::Str(enc))) =
            (args.first(), args.get(1))
        {
            let lower = enc.to_ascii_lowercase();
            if lower == "latin1" || lower == "latin-1" || lower == "iso-8859-1" {
                let raw: Vec<u8> = s.chars().map(|c| (c as u32 & 0xFF) as u8).collect();
                return PickleValue::Bytes(Rc::new(raw));
            }
            if lower == "utf-8" || lower == "utf8" || lower == "ascii" {
                return PickleValue::Bytes(Rc::new(s.as_bytes().to_vec()));
            }
        }
        audit
            .warn
            .insert(format!("{prefix}non-standard {module}.{name} call"));
    }

    // Recursively inspect nested pickle payloads passed to torch.storage._load_from_bytes
    // or pickle.loads / _pickle.loads.
    let is_nested_loader = (module == "torch.storage" && name == "_load_from_bytes")
        || (matches!(module, "pickle" | "_pickle" | "cPickle") && name == "loads");
    if is_nested_loader {
        let nested_prefix = format!("{prefix}[nested in {module}.{name}] ");
        if depth >= MAX_NESTED_DEPTH {
            audit
                .danger
                .insert(format!("{nested_prefix}nested pickle depth limit exceeded"));
        } else if let Some(PickleValue::Bytes(raw)) = args.first() {
            if raw.starts_with(b"PK\x03\x04") {
                audit_nested_zip_payload(
                    raw,
                    arena,
                    audit,
                    &nested_prefix,
                    depth + 1,
                    max_protocol,
                    total_ops,
                );
            } else {
                let mut nested_reader = Reader::new(raw);
                let mut nested_proto = 0u8;
                if let Err(e) = run_single_stream(
                    &mut nested_reader,
                    arena,
                    audit,
                    &nested_prefix,
                    depth + 1,
                    &mut nested_proto,
                    total_ops,
                ) {
                    audit.warn.insert(format!(
                        "{nested_prefix}could not parse embedded pickle payload ({e})"
                    ));
                }
                if nested_proto > *max_protocol {
                    *max_protocol = nested_proto;
                }
            }
        } else {
            audit.danger.insert(format!(
                "{nested_prefix}non-literal payload passed to {module}.{name}"
            ));
        }
    }

    let id = arena.new_object(module.to_string(), name.to_string(), args);
    PickleValue::Object(id)
}

#[allow(clippy::too_many_arguments)]
fn audit_nested_zip_payload(
    raw: &[u8],
    arena: &mut PickleArena,
    audit: &mut AuditLog,
    nested_prefix: &str,
    depth: usize,
    max_protocol: &mut u8,
    total_ops: &mut usize,
) {
    let mut archive = match ZipArchive::new(Cursor::new(raw)) {
        Ok(a) => a,
        Err(e) => {
            audit.danger.insert(format!(
                "{nested_prefix}invalid or opaque nested ZIP archive ({e})"
            ));
            return;
        }
    };

    let mut pkl_count = 0usize;
    let total_entries = archive.len();
    for i in 0..total_entries {
        if i >= 256 {
            audit.danger.insert(format!(
                "{nested_prefix}nested ZIP archive exceeds entry safety limit"
            ));
            break;
        }
        let entry = match archive.by_index(i) {
            Ok(e) => e,
            Err(e) => {
                audit.danger.insert(format!(
                    "{nested_prefix}unreadable entry in nested ZIP archive ({e})"
                ));
                continue;
            }
        };
        let entry_name = entry.name().to_string();
        if !entry_name.to_ascii_lowercase().ends_with(".pkl") {
            continue;
        }
        pkl_count += 1;
        if entry.size() > MAX_ALLOC_BYTES as u64 {
            audit.danger.insert(format!(
                "{nested_prefix}nested ZIP pickle '{entry_name}' exceeds safety cap"
            ));
            continue;
        }
        let mut buf = Vec::new();
        if let Err(e) = entry
            .take((MAX_ALLOC_BYTES as u64) + 1)
            .read_to_end(&mut buf)
        {
            audit.danger.insert(format!(
                "{nested_prefix}failed to read nested ZIP pickle '{entry_name}' ({e})"
            ));
            continue;
        }
        if buf.len() > MAX_ALLOC_BYTES {
            audit.danger.insert(format!(
                "{nested_prefix}nested ZIP pickle '{entry_name}' exceeds safety cap"
            ));
            continue;
        }

        let entry_prefix = format!("{nested_prefix}[zip:{entry_name}] ");
        let mut nr = Reader::new(&buf);
        let mut parsed_any = false;
        while nr.remaining() > 0 {
            let start_pos = nr.pos;
            let mut np = 0u8;
            match run_single_stream(
                &mut nr,
                arena,
                audit,
                &entry_prefix,
                depth,
                &mut np,
                total_ops,
            ) {
                Ok(_) => {
                    parsed_any = true;
                    if np > *max_protocol {
                        *max_protocol = np;
                    }
                }
                Err(e) => {
                    if !parsed_any || nr.pos == start_pos {
                        audit.danger.insert(format!(
                            "{entry_prefix}could not parse embedded archive pickle ({e})"
                        ));
                    }
                    break;
                }
            }
        }
        if !parsed_any {
            audit.danger.insert(format!(
                "{entry_prefix}empty pickle stream inside nested ZIP"
            ));
        }
    }

    if pkl_count == 0 {
        audit.danger.insert(format!(
            "{nested_prefix}opaque nested ZIP archive contains no .pkl stream"
        ));
    }
}

fn audit_build_state(
    state: &PickleValue,
    arena: &PickleArena,
    audit: &mut AuditLog,
    prefix: &str,
    op_name: &str,
) {
    let check_dict = |dict_id: usize, audit: &mut AuditLog| {
        for (k, v) in &arena.dicts[dict_id] {
            if let PickleValue::Str(key) = k {
                if matches!(
                    key.as_str(),
                    "__reduce__"
                        | "__reduce_ex__"
                        | "__setstate__"
                        | "__getattr__"
                        | "__getattribute__"
                        | "__del__"
                ) {
                    let detail = match v {
                        PickleValue::Global { module, name } => format!("{module}.{name}"),
                        _ => "callable".to_string(),
                    };
                    audit.danger.insert(format!(
                        "{prefix}{op_name} overrides dunder attribute {key} ({detail})"
                    ));
                }
            }
        }
    };

    match state {
        PickleValue::Dict(id) => check_dict(*id, audit),
        PickleValue::Tuple(items) => {
            for item in items {
                if let PickleValue::Dict(id) = item {
                    check_dict(*id, audit);
                }
            }
        }
        _ => {}
    }
}
