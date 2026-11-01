// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-data.md, section "examples/filter_files.rs"
// ============================================================================
//! Applies the quality filters and the near-duplicate check to a list of files, writes the
//! list of files to keep, and reports what was left out and why.
//!
//! ```text
//! cargo run --release -p midman-data --example filter_files -- \
//!     [--held FILE] [--out FILE] [--rejects FILE] [--no-quality] [--no-near-dup] \
//!     [--threshold 0.8] [--bands 16] [--rows 8] [--shingle 5]  < files
//! ```
//!
//! Each line of standard input is either a path or a line of `scripts/ingest.py files`
//! (`category`, `kind`, `source`, `path`, tab-separated); the second form lets the report
//! say which source a duplicate came from. `--held` is a list of the held-out files in the
//! same forms: they are never filtered, but a training file that is nearly one of them is
//! left out. `--out` gets the kept paths, one per line, in the order they came in, and
//! `--rejects` a tab-separated line `reason`, `detail`, `bytes`, `path`, `like` for every
//! file left out. A file that is not valid UTF-8 or is empty is skipped and counted.
//! The report goes to standard error. Nothing here checks licenses.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufWriter, Write};

use midman_data::{CorpusFilter, Decision, NearDedup, NearDupConfig, Tally};

const USAGE: &str = "usage: filter_files [--held FILE] [--out FILE] [--rejects FILE] [--no-quality] [--no-near-dup] [--threshold F] [--bands N] [--rows N] [--shingle N]  < files";

struct Args {
    held: Option<String>,
    out: Option<String>,
    rejects: Option<String>,
    quality: bool,
    near: Option<NearDupConfig>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = Args {
        held: None,
        out: None,
        rejects: None,
        quality: true,
        near: Some(NearDupConfig::default()),
    };
    let mut config = NearDupConfig::default();
    let mut near = true;
    while let Some(arg) = args.next() {
        let mut value =
            |name: &str| args.next().ok_or_else(|| format!("{name} needs a value\n{USAGE}"));
        match arg.as_str() {
            "--held" => parsed.held = Some(value("--held")?),
            "--out" => parsed.out = Some(value("--out")?),
            "--rejects" => parsed.rejects = Some(value("--rejects")?),
            "--no-quality" => parsed.quality = false,
            "--no-near-dup" => near = false,
            "--threshold" => {
                let text = value("--threshold")?;
                config.threshold = text
                    .parse()
                    .map_err(|_| format!("`{text}` is not a number for --threshold"))?;
            }
            "--bands" => config.bands = number("--bands", value("--bands")?)?,
            "--rows" => config.rows = number("--rows", value("--rows")?)?,
            "--shingle" => config.shingle_words = number("--shingle", value("--shingle")?)?,
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    if near {
        config.validate().map_err(|e| e.to_string())?;
        parsed.near = Some(config);
    } else {
        parsed.near = None;
    }
    Ok(parsed)
}

fn number(name: &str, text: String) -> Result<usize, String> {
    text.parse::<usize>().map_err(|_| format!("`{text}` is not a number for {name}"))
}

/// One input line: the labels the report groups by, and the path.
struct Entry {
    category: String,
    kind: String,
    source: String,
    path: String,
}

fn entry(line: &str) -> Entry {
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() >= 4 {
        Entry {
            category: fields[0].to_string(),
            kind: fields[1].to_string(),
            source: fields[2].to_string(),
            path: fields[3..].join("\t"),
        }
    } else {
        Entry {
            category: "-".to_string(),
            kind: "-".to_string(),
            source: "-".to_string(),
            path: line.to_string(),
        }
    }
}

/// Maps source names to the numbers the filter uses.
#[derive(Default)]
struct Sources {
    numbers: BTreeMap<String, usize>,
    names: Vec<String>,
}

impl Sources {
    fn number(&mut self, name: &str) -> usize {
        if let Some(&n) = self.numbers.get(name) {
            return n;
        }
        let n = self.names.len();
        self.names.push(name.to_string());
        self.numbers.insert(name.to_string(), n);
        n
    }
}

fn read_text(path: &str) -> Result<Option<String>, String> {
    let raw = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    Ok(String::from_utf8(raw).ok().filter(|text| !text.is_empty()))
}

fn mb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e6)
}

fn bump(map: &mut BTreeMap<String, Tally>, key: String, bytes: usize) {
    map.entry(key).or_default().add(bytes);
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let near_on = args.near.is_some();
    let near = match args.near {
        Some(config) => Some(NearDedup::new(config).map_err(|e| e.to_string())?),
        None => None,
    };
    let mut filter = CorpusFilter::new(args.quality, near);
    let mut sources = Sources::default();

    let mut held_files = 0u64;
    if let Some(list) = &args.held {
        let text = fs::read_to_string(list).map_err(|e| format!("{list}: {e}"))?;
        for line in text.lines().filter(|l| !l.is_empty()) {
            let e = entry(line);
            if let Some(content) = read_text(&e.path)? {
                let source = sources.number(&e.source);
                filter.add_held_out(source, &e.path, &content);
                held_files += 1;
            }
        }
    }

    let mut out = match &args.out {
        Some(path) => {
            Some(BufWriter::new(fs::File::create(path).map_err(|e| format!("{path}: {e}"))?))
        }
        None => None,
    };
    let mut rejects = match &args.rejects {
        Some(path) => {
            Some(BufWriter::new(fs::File::create(path).map_err(|e| format!("{path}: {e}"))?))
        }
        None => None,
    };

    let (mut read, mut unreadable) = (Tally::default(), 0u64);
    let mut kept = Tally::default();
    let mut by_group: BTreeMap<String, [Tally; 4]> = BTreeMap::new(); // in, quality, near, kept
    let mut quality_first: BTreeMap<String, Tally> = BTreeMap::new();
    let mut near_total = Tally::default();
    let (mut near_of_held, mut near_same_source, mut near_other_source) =
        (Tally::default(), Tally::default(), Tally::default());
    let mut held_touched = std::collections::BTreeSet::new();
    let mut near_by_source: BTreeMap<String, Tally> = BTreeMap::new();
    let mut quality_by_source: BTreeMap<String, Tally> = BTreeMap::new();
    let mut pairs: BTreeMap<(String, String), u64> = BTreeMap::new();

    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        if line.is_empty() {
            continue;
        }
        let e = entry(&line);
        let Some(content) = read_text(&e.path)? else {
            unreadable += 1;
            continue;
        };
        let size = content.len();
        read.files += 1;
        read.bytes += size as u64;
        let group = format!("{} {}", e.category, e.kind);
        by_group.entry(group.clone()).or_default()[0].add(size);
        let source = sources.number(&e.source);
        match filter.judge(source, &e.path, &content) {
            Decision::Keep => {
                kept.add(size);
                by_group.entry(group).or_default()[3].add(size);
                if let Some(out) = out.as_mut() {
                    writeln!(out, "{}", e.path).map_err(|err| err.to_string())?;
                }
            }
            Decision::Quality(rule) => {
                by_group.entry(group).or_default()[1].add(size);
                bump(&mut quality_first, rule.name().to_string(), size);
                bump(&mut quality_by_source, e.source.clone(), size);
                if let Some(rejects) = rejects.as_mut() {
                    let detail = match rule {
                        midman_data::Rejection::Generated(marker) => marker.to_string(),
                        midman_data::Rejection::LongLine(bytes) => bytes.to_string(),
                        _ => String::new(),
                    };
                    writeln!(rejects, "{}\t{detail}\t{size}\t{}\t", rule.name(), e.path)
                        .map_err(|err| err.to_string())?;
                }
            }
            Decision::NearDuplicate { of, similarity } => {
                by_group.entry(group).or_default()[2].add(size);
                near_total.add(size);
                bump(&mut near_by_source, e.source.clone(), size);
                let origin = filter.origin(of).cloned();
                let like = origin.as_ref().map(|o| o.path.as_str()).unwrap_or("");
                match &origin {
                    Some(o) if o.held_out => {
                        near_of_held.add(size);
                        held_touched.insert(of);
                    }
                    Some(o) if o.source == source => near_same_source.add(size),
                    _ => near_other_source.add(size),
                }
                if let Some(o) = &origin {
                    if !o.held_out && o.source != source {
                        let from = sources.names[o.source].clone();
                        *pairs.entry((e.source.clone(), from)).or_default() += 1;
                    }
                }
                if let Some(rejects) = rejects.as_mut() {
                    writeln!(
                        rejects,
                        "near-duplicate\t{similarity:.3}\t{size}\t{}\t{like}",
                        e.path
                    )
                    .map_err(|err| err.to_string())?;
                }
            }
        }
    }
    if let Some(out) = out.as_mut() {
        out.flush().map_err(|e| e.to_string())?;
    }
    if let Some(rejects) = rejects.as_mut() {
        rejects.flush().map_err(|e| e.to_string())?;
    }

    report(&Report {
        held_files,
        read,
        unreadable,
        kept,
        by_group: &by_group,
        quality_first: &quality_first,
        filter: &filter,
        near_total,
        near_of_held,
        near_same_source,
        near_other_source,
        held_touched: held_touched.len(),
        near_by_source: &near_by_source,
        quality_by_source: &quality_by_source,
        pairs: &pairs,
        near_on,
    });
    Ok(())
}

struct Report<'a> {
    held_files: u64,
    read: Tally,
    unreadable: u64,
    kept: Tally,
    by_group: &'a BTreeMap<String, [Tally; 4]>,
    quality_first: &'a BTreeMap<String, Tally>,
    filter: &'a CorpusFilter,
    near_total: Tally,
    near_of_held: Tally,
    near_same_source: Tally,
    near_other_source: Tally,
    held_touched: usize,
    near_by_source: &'a BTreeMap<String, Tally>,
    quality_by_source: &'a BTreeMap<String, Tally>,
    pairs: &'a BTreeMap<(String, String), u64>,
    near_on: bool,
}

fn top(map: &BTreeMap<String, Tally>, n: usize) -> Vec<(&String, &Tally)> {
    let mut rows: Vec<_> = map.iter().collect();
    rows.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then(a.0.cmp(b.0)));
    rows.truncate(n);
    rows
}

fn report(r: &Report) {
    let quality_total: Tally = r.quality_first.values().fold(Tally::default(), |mut t, x| {
        t.files += x.files;
        t.bytes += x.bytes;
        t
    });
    eprintln!("filter: held-out files indexed {}", r.held_files);
    eprintln!("filter: not UTF-8 or empty {}", r.unreadable);
    eprintln!("filter: read {} files, {} MB", r.read.files, mb(r.read.bytes));
    eprintln!(
        "filter: quality rules left out {} files, {} MB ({:.2} percent of the bytes)",
        quality_total.files,
        mb(quality_total.bytes),
        100.0 * quality_total.bytes as f64 / r.read.bytes.max(1) as f64
    );
    for (name, t) in r.quality_first {
        eprintln!("filter:   first rule {name}: {} files, {} MB", t.files, mb(t.bytes));
    }
    for (name, t) in r.filter.flagged() {
        eprintln!("filter:   any rule {name}: {} files, {} MB", t.files, mb(t.bytes));
    }
    for (marker, n) in r.filter.marker_counts() {
        eprintln!("filter:   generated phrase `{marker}`: {n} files");
    }
    if r.near_on {
        eprintln!(
            "filter: near-duplicates left out {} files, {} MB ({:.2} percent of the bytes)",
            r.near_total.files,
            mb(r.near_total.bytes),
            100.0 * r.near_total.bytes as f64 / r.read.bytes.max(1) as f64
        );
        eprintln!(
            "filter:   like a held-out file {} files, {} MB, touching {} of {} held-out files",
            r.near_of_held.files,
            mb(r.near_of_held.bytes),
            r.held_touched,
            r.held_files
        );
        eprintln!(
            "filter:   like a file of the same source {} files, {} MB",
            r.near_same_source.files,
            mb(r.near_same_source.bytes)
        );
        eprintln!(
            "filter:   like a file of another source {} files, {} MB",
            r.near_other_source.files,
            mb(r.near_other_source.bytes)
        );
        if let Some(near) = r.filter.near() {
            eprintln!(
                "filter:   indexed {}, too short to compare {}",
                near.documents(),
                near.skipped()
            );
        }
    }
    eprintln!("filter: kept {} files, {} MB", r.kept.files, mb(r.kept.bytes));
    for (group, [all, quality, near, kept]) in r.by_group {
        eprintln!(
            "filter: {group}: read {} ({} MB), quality {} ({} MB), near-duplicate {} ({} MB), kept {} ({} MB)",
            all.files,
            mb(all.bytes),
            quality.files,
            mb(quality.bytes),
            near.files,
            mb(near.bytes),
            kept.files,
            mb(kept.bytes)
        );
    }
    for (source, t) in top(r.quality_by_source, 10) {
        eprintln!(
            "filter: most quality-rejected source {source}: {} files, {} MB",
            t.files,
            mb(t.bytes)
        );
    }
    for (source, t) in top(r.near_by_source, 10) {
        eprintln!(
            "filter: most near-duplicate source {source}: {} files, {} MB",
            t.files,
            mb(t.bytes)
        );
    }
    let mut pairs: Vec<_> = r.pairs.iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for ((from, of), n) in pairs.into_iter().take(10) {
        eprintln!("filter: source pair {from} copies {of}: {n} files");
    }
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(2);
    }
}
