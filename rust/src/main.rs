mod assets;
mod engine;
mod inkscape;
mod monitor;
mod native;
mod preprocess;
mod svg;

use std::{
    io::BufWriter,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Profile {
    Fp16,
    Int8,
}

impl Profile {
    fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "merged_fp16",
            Self::Int8 => "merged_int8",
        }
    }

    fn config(self) -> &'static str {
        match self {
            Self::Fp16 => "gate_fp16.xml",
            Self::Int8 => "gate_int8.xml",
        }
    }
}

#[derive(Parser)]
#[command(version, about = "Convert PNG to SVG with Unlimited-SVG and OpenVINO")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Test the actual model on each enumerated OpenVINO device.
    Devices {
        #[arg(long, default_value = "artifacts")]
        artifacts: PathBuf,
        #[arg(long)]
        json: bool,
    },
    Inkscape(inkscape::Options),
    Vectorize {
        #[arg(required = true)]
        images: Vec<PathBuf>,
        #[arg(long, default_value = "artifacts")]
        artifacts: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value = "fp16")]
        profile: Profile,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 30000, value_parser = clap::value_parser!(u32).range(1..=30000))]
        limit: u32,
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
        timeout: Option<u64>,
        #[arg(long)]
        measure: bool,
    },
}

struct Control {
    cancelled: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

impl Control {
    fn new(timeout: Option<u64>) -> Result<Self> {
        let cancelled = Arc::new(AtomicBool::new(false));
        let signal = cancelled.clone();
        ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
        let deadline = timeout
            .map(|sec| {
                Instant::now()
                    .checked_add(Duration::from_secs(sec))
                    .context("Timeout is too large")
            })
            .transpose()?;
        Ok(Self {
            cancelled,
            deadline,
        })
    }

    fn check(&self) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            bail!("Inference cancelled");
        }
        if self.deadline.is_some_and(|t| Instant::now() >= t) {
            bail!("Inference timed out");
        }
        Ok(())
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let file =
        std::fs::File::create(path).with_context(|| format!("Creating {}", path.display()))?;
    use std::io::Write;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.flush()?;
    Ok(())
}

fn run() -> Result<bool> {
    if std::env::args_os()
        .next()
        .as_deref()
        .and_then(|p| Path::new(p).file_stem())
        .is_some_and(|name| name.eq_ignore_ascii_case("unlimited-svg-inkscape"))
    {
        inkscape::installed()?;
        return Ok(true);
    }
    match Cli::parse().command {
        Command::Inkscape(options) => {
            inkscape::run(options, None)?;
            Ok(true)
        }
        Command::Devices { artifacts, json } => {
            let control = Control::new(None)?;
            let devices = engine::check_devices(&artifacts, &control)?;
            if json {
                println!("{}", serde_json::to_string(&devices)?);
            } else {
                println!("OpenVINO {}", openvino::version().build_number);
                for device in devices {
                    println!("{}  {}", device.id, device.name);
                    for check in device.checks {
                        match check.error {
                            None => println!("  {}: OK", check.profile.name()),
                            Some(error) => println!("  {}: {error}", check.profile.name()),
                        }
                    }
                }
            }
            Ok(true)
        }
        Command::Vectorize {
            images,
            artifacts,
            output,
            profile,
            device,
            limit,
            timeout,
            measure,
        } => {
            let control = Control::new(timeout)?;
            let mut stems = std::collections::BTreeSet::new();
            for input in &images {
                let stem = input.file_stem().context("Input needs a file name")?;
                ensure!(
                    stems.insert(stem.to_string_lossy().to_lowercase()),
                    "Duplicate input file name {}",
                    input.display()
                );
            }
            if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::create_dir(&output)
                .with_context(|| format!("Creating {}", output.display()))?;
            let monitor = measure.then(monitor::Monitor::new).transpose()?;
            let result = engine::vectorize(
                &artifacts,
                engine::ModelOptions {
                    profile,
                    device: &device,
                    limit: limit as usize,
                },
                &images,
                &output,
                &control,
                monitor.as_ref(),
            );
            let measured = monitor
                .map(|monitor| write_json(&output.join("memory.json"), &monitor.finish()?))
                .transpose();
            result.and_then(|valid| measured.map(|_| valid))
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            let detail = format!("{error:#}").to_ascii_lowercase();
            if [
                "cl_mem_object_allocation_failure",
                "cl_out_of_resources",
                "out of memory",
                "std::bad_alloc",
            ]
            .iter()
            .any(|message| detail.contains(message))
            {
                eprintln!("OpenVINO or the host could not allocate memory for this request.");
            }
            eprintln!("{error:#}");
            ExitCode::from(2)
        }
    }
}
