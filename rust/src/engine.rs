use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use openvino::{
    Core, DeviceType, ElementType, InferRequest, PropertyKey, RwPropertyKey, Shape, Tensor,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    Control, Profile,
    assets::{Assets, HEAD_DIM, HIDDEN, LAYERS, PREFIX, VOCAB},
    monitor::Monitor,
    native::Decoder,
    preprocess::{self, SIZE},
    svg, write_json,
};

type Timings = BTreeMap<String, f64>;

pub struct ModelOptions<'a> {
    pub profile: Profile,
    pub device: &'a str,
    pub limit: usize,
}

fn devices(core: &Core) -> Result<Vec<(DeviceType<'static>, String)>> {
    Ok(core
        .available_devices()?
        .into_iter()
        .map(|device| {
            let name = core
                .get_property(&device, &PropertyKey::DeviceFullName)
                .unwrap_or_else(|_| device.to_string());
            (device.to_owned(), name.trim().to_owned())
        })
        .collect())
}

#[derive(Deserialize, Serialize)]
pub struct DeviceCheck {
    pub id: String,
    pub name: String,
    pub checks: Vec<ProfileCheck>,
}

#[derive(Deserialize, Serialize)]
pub struct ProfileCheck {
    pub profile: Profile,
    pub error: Option<String>,
}

fn is_gpu(device: &str) -> bool {
    device == "GPU" || device.starts_with("GPU.")
}

pub fn check_devices(artifact_dir: &Path, control: &Control) -> Result<Vec<DeviceCheck>> {
    let core = Core::new()?;
    let devices = devices(&core)?;
    let mut report = Vec::new();
    for (device, name) in devices {
        let id = device.to_string();
        let mut checks = Vec::new();
        for profile in [Profile::Fp16, Profile::Int8] {
            control.check()?;
            let result = if is_gpu(&id) {
                probe(artifact_dir, profile, &id, control)
            } else {
                Err(anyhow::anyhow!(
                    "The bundled decoder requires the Intel GPU plugin and its custom OpenCL kernels"
                ))
            };
            checks.push(ProfileCheck {
                profile,
                error: result.err().map(|error| format!("{error:#}")),
            });
        }
        report.push(DeviceCheck { id, name, checks });
    }
    Ok(report)
}

fn probe(artifact_dir: &Path, profile: Profile, device: &str, control: &Control) -> Result<()> {
    let mut engine = Engine::new(artifact_dir, profile, device, false)?;
    let size = SIZE as u32;
    let canvas = image::RgbImage::new(size, size);
    let placement = preprocess::Placement {
        width: size,
        height: size,
        x: 0,
        y: 0,
    };
    let mut job = Job::new(Path::new("device probe"), &canvas, placement);
    engine.prefill(std::slice::from_mut(&mut job), control, None)?;

    let mut decoder = engine.decoder(control, None)?;
    // Always execute a decoder step, even if the first synthetic token is EOS.
    let (token, _) = argmax(&job.values)?;
    decoder.seed(&job.cache)?;
    let mut hidden = [0.0; HIDDEN];
    engine.assets.embedding(token, &mut hidden)?;
    let (next, score) = decoder.step(
        &hidden,
        &engine.assets.cos[PREFIX * HEAD_DIM..][..HEAD_DIM],
        &engine.assets.sin[PREFIX * HEAD_DIM..][..HEAD_DIM],
        control,
    )?;
    ensure!(
        (next as usize) < VOCAB && score.is_finite(),
        "Invalid decoder logits"
    );
    Ok(())
}

fn tensor(shape: &[i64], values: &[f32]) -> Result<Tensor> {
    let size = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?));
    ensure!(
        size == Some(values.len()),
        "Tensor shape and data size differ"
    );
    let mut t = Tensor::new(ElementType::F32, &Shape::new(shape)?)?;
    t.get_data_mut::<f32>()?.copy_from_slice(values);
    Ok(t)
}

fn infer(req: &mut InferRequest, control: &Control) -> Result<()> {
    control.check()?;
    req.infer_async()?;
    loop {
        if let Err(error) = control.check() {
            let _ = req.cancel();
            // wait() has a timed API. Keep the request and all its buffers
            // alive until the runtime confirms completion or cancellation.
            loop {
                match req.wait(50) {
                    Err(e) if e.kind == openvino::InferenceErrorKind::ResultNotReady => {}
                    _ => break,
                }
            }
            return Err(error);
        }
        match req.wait(50) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind == openvino::InferenceErrorKind::ResultNotReady => {}
            Err(e) => return Err(e.into()),
        }
    }
}

fn output(req: &InferRequest, index: usize, shape: &[i64], element: ElementType) -> Result<Tensor> {
    let t = req.get_output_tensor_by_index(index)?;
    ensure!(
        t.get_element_type()? == element && t.get_shape()?.get_dimensions() == shape,
        "Unexpected output layout at index {index}"
    );
    Ok(t)
}

fn argmax(logits: &[f32]) -> Result<(u32, f32)> {
    let (mut id, mut score) = (0, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        ensure!(v.is_finite(), "Nonfinite prefill logits");
        if v > score {
            (id, score) = (i as u32, v);
        }
    }
    Ok((id, score))
}

struct Job {
    path: PathBuf,
    placement: preprocess::Placement,
    values: Vec<f32>,
    cache: Vec<Vec<u8>>,
    timings: Timings,
}

impl Job {
    fn new(path: &Path, canvas: &image::RgbImage, placement: preprocess::Placement) -> Self {
        Self {
            path: path.to_owned(),
            placement,
            values: preprocess::normalize(canvas),
            cache: Vec::with_capacity(LAYERS * 2),
            timings: Timings::new(),
        }
    }
}

struct Generation {
    raw: String,
    ids: Vec<u32>,
    first_score: f32,
    first512: Option<f64>,
    checkpoints: BTreeMap<usize, f64>,
    elapsed: f64,
}

struct Engine {
    core: Core,
    device: DeviceType<'static>,
    card: String,
    profile: Profile,
    assets: Assets,
    artifact_dir: PathBuf,
    compilation: Timings,
    verbose: bool,
}

fn stage(monitor: Option<&Monitor>, name: &str) -> Result<()> {
    if let Some(monitor) = monitor {
        monitor.stage(name)?;
    }
    Ok(())
}

impl Engine {
    fn new(artifact_dir: &Path, profile: Profile, requested: &str, verbose: bool) -> Result<Self> {
        let mut core = Core::new()?;
        let (device, card) = devices(&core)?
            .into_iter()
            .find(|(device, _)| {
                is_gpu(device.as_ref()) && (requested == "auto" || requested == device.as_ref())
            })
            .with_context(|| format!("No supported OpenVINO GPU matches {requested}. Run the devices command or reinstall the Inkscape extension to refresh the list."))?;
        core.set_property(&device, &RwPropertyKey::HintInferencePrecision, "f16")?;
        let assets = Assets::load(&artifact_dir.join("full"), &artifact_dir.join("rust"))?;
        if verbose {
            eprintln!("{} {} {}", openvino::version().build_number, device, card);
        }
        Ok(Self {
            core,
            device,
            card,
            profile,
            assets,
            artifact_dir: artifact_dir.to_owned(),
            compilation: Timings::new(),
            verbose,
        })
    }

    fn prefill(
        &mut self,
        jobs: &mut [Job],
        control: &Control,
        monitor: Option<&Monitor>,
    ) -> Result<()> {
        let stages = ["sam".to_owned(), "clip".to_owned()]
            .into_iter()
            .chain((0..LAYERS).map(|i| format!("prefix{i}")))
            .chain(["head".to_owned()]);
        let cos = tensor(
            &[PREFIX as i64, HEAD_DIM as i64],
            &self.assets.cos[..PREFIX * HEAD_DIM],
        )?;
        let sin = tensor(
            &[PREFIX as i64, HEAD_DIM as i64],
            &self.assets.sin[..PREFIX * HEAD_DIM],
        )?;
        for name in stages {
            control.check()?;
            stage(monitor, &format!("compile_{name}"))?;
            let start = Instant::now();
            let subdir =
                if name.starts_with("prefix") && name != "prefix0" && self.profile == Profile::Int8
                {
                    "int8"
                } else {
                    "full"
                };
            let model_path = self.artifact_dir.join(subdir).join(format!("{name}.xml"));
            let model = self
                .core
                .compile_model_from_file(
                    model_path.to_str().context("Invalid OpenVINO model path")?,
                    self.device.to_owned(),
                )
                .with_context(|| format!("Compiling {}", model_path.display()))?;
            let mut req = model.create_infer_request()?;
            self.compilation
                .insert(name.clone(), start.elapsed().as_secs_f64());
            if self.verbose {
                eprintln!("Compiled {name} {:.2}s", self.compilation[&name]);
            }
            stage(monitor, &name)?;
            let h = HIDDEN as i64;
            let n = PREFIX as i64;
            for job in &mut *jobs {
                let start = Instant::now();
                let (shape, values): (&[i64], &[f32]) = match name.as_str() {
                    "sam" => (&[1, 3, SIZE as i64, SIZE as i64], &job.values),
                    "clip" => (&[1, 1024, 32, 32], &job.values),
                    "head" => (&[1, h], &job.values[job.values.len() - HIDDEN..]),
                    _ => (&[n, h], &job.values),
                };
                let input = tensor(shape, values)?;
                req.set_input_tensor_by_index(0, &input)?;
                if name.starts_with("prefix") {
                    req.set_input_tensor_by_index(1, &cos)?;
                    req.set_input_tensor_by_index(2, &sin)?;
                }
                infer(&mut req, control)
                    .with_context(|| format!("{name} on {} ({})", job.path.display(), self.card))?;
                let out_shape: &[i64] = match name.as_str() {
                    "sam" => &[1, 1024, 32, 32],
                    "clip" => &[1, 1024, h],
                    "head" => &[1, VOCAB as i64],
                    _ => &[n, h],
                };
                let result = output(&req, 0, out_shape, ElementType::F32)?;
                let result = result.get_data::<f32>()?;
                if name.starts_with("prefix") {
                    for i in [1, 2] {
                        let kv = output(&req, i, &[1, 10, n, HEAD_DIM as i64], ElementType::F16)?;
                        job.cache.push(kv.get_raw_data()?.to_vec());
                    }
                }
                job.values = if name == "clip" {
                    self.assets.assemble(result)?
                } else {
                    result.to_vec()
                };
                job.timings
                    .insert(name.clone(), start.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }

    fn decoder(&mut self, control: &Control, monitor: Option<&Monitor>) -> Result<Decoder> {
        control.check()?;
        stage(monitor, "compile_decoder")?;
        let start = Instant::now();
        let dir = self.artifact_dir.join("rust");
        let decoder = Decoder::open(
            &dir.join(format!("{}.xml", self.profile.name())),
            self.device.as_ref(),
            &dir.join(self.profile.config()),
        )
        .with_context(|| format!("Compiling {} decoder on {}", self.profile.name(), self.card))?;
        self.compilation
            .insert("decoder".to_owned(), start.elapsed().as_secs_f64());
        if self.verbose {
            eprintln!("Compiled decoder {:.2}s", self.compilation["decoder"]);
        }
        Ok(decoder)
    }

    fn generate(
        &self,
        job: &Job,
        decoder: &mut Decoder,
        limit: usize,
        control: &Control,
    ) -> Result<Generation> {
        let start = Instant::now();
        let (mut token, first_score) = argmax(&job.values)?;
        decoder.seed(&job.cache)?;
        let mut ids = vec![token];
        let mut hidden = [0.0; HIDDEN];
        let mut first512 = None;
        let mut checkpoints = BTreeMap::new();
        let steps = Instant::now();
        while token != 1 && ids.len() < limit {
            let offset = (PREFIX + ids.len() - 1) * HEAD_DIM;
            self.assets.embedding(token, &mut hidden)?;
            let (next, score) = decoder.step(
                &hidden,
                &self.assets.cos[offset..][..HEAD_DIM],
                &self.assets.sin[offset..][..HEAD_DIM],
                control,
            )?;
            ensure!(
                (next as usize) < VOCAB && score.is_finite(),
                "Invalid decoder logits at token {}",
                ids.len()
            );
            token = next;
            ids.push(token);
            if (ids.len() - 1).is_multiple_of(512) {
                let elapsed = steps.elapsed().as_secs_f64();
                if ids.len() == 513 {
                    first512 = Some(elapsed);
                }
                checkpoints.insert(ids.len() - 1, elapsed);
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let raw = self
            .assets
            .tokenizer
            .decode(&ids, false)
            .map_err(|e| anyhow::anyhow!("Decoding tokens: {e}"))?;
        let raw = raw
            .strip_suffix("<｜end▁of▁sentence｜>")
            .unwrap_or(&raw)
            .trim();
        Ok(Generation {
            raw: raw.to_owned(),
            ids,
            first_score,
            first512,
            checkpoints,
            elapsed,
        })
    }

    fn save(&self, job: &Job, dir: &Path, limit: usize, generation: Generation) -> Result<bool> {
        let Generation {
            raw,
            ids,
            first_score,
            first512,
            checkpoints,
            elapsed,
        } = generation;
        std::fs::write(dir.join("raw.txt"), &raw)?;
        write_json(
            &dir.join("tokens.json"),
            &json!({"prefix": self.assets.prefix, "output": ids}),
        )?;
        let mut info = json!({
            "source": job.path.file_name().unwrap_or_default().to_string_lossy(),
            "device": self.card, "openvino": openvino::version().build_number,
            "expert_weights": self.profile.name(), "kv_precision": "f16",
            "placement": job.placement, "timings": job.timings, "generated": ids.len(),
            "stop": if ids.last() == Some(&1) { "eos" } else { "limit" },
            "max_new_tokens": limit, "first_score": first_score, "first512_seconds": first512,
            "checkpoints": checkpoints, "decode_seconds": elapsed,
            "seconds": job.timings.values().sum::<f64>() + elapsed,
        });
        let valid = match svg::extract(&raw) {
            Ok(svg) => {
                std::fs::write(dir.join("output.svg"), svg)?;
                true
            }
            Err(err) => {
                info["error"] = json!(format!("{err:#}"));
                false
            }
        };
        write_json(&dir.join("run.json"), &info)?;
        eprintln!(
            "{} {} tokens {:.2}s {}",
            job.path.display(),
            ids.len(),
            elapsed,
            info.get("error").unwrap_or(&info["stop"])
        );
        Ok(valid)
    }
}

pub fn vectorize_embedded(
    artifact_dir: &Path,
    options: ModelOptions<'_>,
    path: &Path,
    canvas: &image::RgbImage,
    placement: preprocess::Placement,
    control: &Control,
) -> Result<String> {
    control.check()?;
    let mut engine = Engine::new(artifact_dir, options.profile, options.device, false)?;
    let mut job = Job::new(path, canvas, placement);
    engine.prefill(std::slice::from_mut(&mut job), control, None)?;
    let mut decoder = engine.decoder(control, None)?;
    let generation = engine.generate(&job, &mut decoder, options.limit, control)?;
    control.check()?;
    ensure!(
        !generation.raw.contains("<!DOCTYPE"),
        "DTD в выводе модели запрещён"
    );
    Ok(svg::extract(&generation.raw)
        .context("The model did not return a complete SVG")?
        .to_owned())
}

pub fn vectorize(
    artifact_dir: &Path,
    options: ModelOptions<'_>,
    paths: &[PathBuf],
    output: &Path,
    control: &Control,
    monitor: Option<&Monitor>,
) -> Result<bool> {
    let start = Instant::now();
    control.check()?;
    let mut engine = Engine::new(artifact_dir, options.profile, options.device, true)?;
    ensure!(
        monitor.is_none() || engine.card.contains("B580"),
        "DXGI memory measurement is only supported for the Intel Arc B580"
    );
    let mut jobs = Vec::with_capacity(paths.len());
    for path in paths {
        control.check()?;
        let dir = output.join(path.file_stem().context("Input needs a file name")?);
        std::fs::create_dir(&dir).with_context(|| format!("Creating {}", dir.display()))?;
        let (canvas, placement) =
            preprocess::prepare(path).with_context(|| format!("Preparing {}", path.display()))?;
        canvas.save(dir.join("input.png"))?;
        jobs.push(Job::new(path, &canvas, placement));
    }
    engine.prefill(&mut jobs, control, monitor)?;
    let mut decoder = engine.decoder(control, monitor)?;
    let mut valid = true;
    for job in jobs {
        control.check()?;
        let name = job.path.file_stem().context("Input needs a file name")?;
        stage(monitor, &format!("decode_{}", name.to_string_lossy()))?;
        let generation = engine
            .generate(&job, &mut decoder, options.limit, control)
            .with_context(|| format!("Decoding {}", job.path.display()))?;
        valid &= engine.save(&job, &output.join(name), options.limit, generation)?;
    }
    write_json(
        &output.join("timing.json"),
        &json!({
            "wall": start.elapsed().as_secs_f64(), "compilation": engine.compilation,
            "device": engine.card, "profile": options.profile.name(),
        }),
    )?;
    Ok(valid)
}
