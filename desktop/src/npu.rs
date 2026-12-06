//! Native OpenVINO encoder and token-and-duration decoding for the two Parakeet Ultra models.

mod features;
mod openvino;

use crate::{Model, audio::RATE};
use anyhow::{Context, Result, ensure};
use features::{Features, HOP, MEL_BINS};
use openvino::{Core, Request};
use std::{
    env,
    path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

const BUCKETS: [usize; 2] = [256, 1120];
const LONG_BUCKET: usize = 3072;
const MAX_SAMPLES: usize = 30 * RATE as usize;
const WIDTH: usize = 640;
const LOOKAHEAD: usize = 16;
const STATE_SIZE: usize = 4 * WIDTH;
const BLANK: i32 = 8192;
const MAX_SYMBOLS_PER_STEP: usize = 10;

pub struct Engine {
    encoders: [Request; 2],
    long_encoder: Option<Request>,
    predict_join: Request,
    join: Request,
    tokenizer: Tokenizer,
    features: Features,
    core: Core,
    folder: PathBuf,
}

impl Engine {
    pub fn load(model: Model) -> Result<Self> {
        let root = env::var_os("ONESCRIBE_ROOT").map_or_else(
            || {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .expect("desktop workspace")
                    .to_owned()
            },
            PathBuf::from,
        );
        let root = std::path::absolute(root)?;
        let runtime = env::var_os("ONESCRIBE_OPENVINO").map_or_else(
            || {
                root.join(".venv")
                    .join("Lib")
                    .join("site-packages")
                    .join("openvino")
                    .join("libs")
            },
            PathBuf::from,
        );
        let folder = root.join("models").join("desktop").join(model.directory());
        let core = Core::new(&std::path::absolute(runtime)?)?;
        let load = |name: &str| compile(&core, &folder, name);
        let encoders = [
            load(&format!("encoder-{}", BUCKETS[0]))?,
            load(&format!("encoder-{}", BUCKETS[1]))?,
        ];
        let predict_join = load("predict-join")?;
        let join = load("join")?;
        let tokenizer =
            Tokenizer::from_file(root.join("models").join("source").join("tokenizer.json"))
                .map_err(|error| anyhow::anyhow!("Loading Parakeet tokenizer: {error}"))?;
        Ok(Self {
            encoders,
            long_encoder: None,
            predict_join,
            join,
            tokenizer,
            features: Features::new(),
            core,
            folder,
        })
    }

    pub fn devices(&self) -> Vec<&str> {
        self.encoders
            .iter()
            .chain(self.long_encoder.iter())
            .chain([&self.predict_join, &self.join])
            .map(|request| request.devices.as_str())
            .collect()
    }

    pub fn warm(&mut self) -> Result<()> {
        self.transcribe(&vec![0.0; RATE as usize])?;
        self.transcribe(&vec![0.0; RATE as usize * 3])?;
        Ok(())
    }

    pub fn transcribe(&mut self, audio: &[f32]) -> Result<String> {
        let mut parts = Vec::new();
        let mut remaining = audio;
        while !remaining.is_empty() {
            let cut = if remaining.len() <= MAX_SAMPLES {
                remaining.len()
            } else {
                quiet_cut(&remaining[..MAX_SAMPLES])
            };
            let (chunk, tail) = remaining.split_at(cut);
            let features = self.features.extract(chunk);
            let frames = features.len() / MEL_BINS;
            let (encoder, bucket) = self.encoder(frames)?;
            let expected = bucket * MEL_BINS;
            encoder.input(0, |input: &mut [f32]| {
                ensure!(input.len() == expected, "Unexpected encoder input shape");
                input[..features.len()].copy_from_slice(&features);
                input[features.len()..].fill(0.0);
                Ok(())
            })??;
            write_input(encoder, 1, &[frames as i32])?;
            encoder.infer()?;

            let steps = frames.div_ceil(8);
            let mut encoding = vec![0.0; (steps + LOOKAHEAD - 1) * WIDTH];
            encoder.output(0, |output: &[f32]| {
                let size = steps * WIDTH;
                ensure!(output.len() >= size, "Unexpected encoder output shape");
                encoding[..size].copy_from_slice(&output[..size]);
                Ok(())
            })??;
            let part = self.decode(&encoding, steps)?;
            if !part.is_empty() {
                parts.push(part);
            }
            remaining = tail;
        }
        Ok(parts.join(" "))
    }

    fn encoder(&mut self, frames: usize) -> Result<(&mut Request, usize)> {
        if frames <= BUCKETS[1] {
            let index = usize::from(frames > BUCKETS[0]);
            return Ok((&mut self.encoders[index], BUCKETS[index]));
        }
        if self.long_encoder.is_none() {
            self.long_encoder = Some(compile(
                &self.core,
                &self.folder,
                &format!("encoder-{LONG_BUCKET}"),
            )?);
        }
        Ok((
            self.long_encoder.as_mut().expect("loaded long encoder"),
            LONG_BUCKET,
        ))
    }

    fn decode(&mut self, encoding: &[f32], steps: usize) -> Result<String> {
        let mut state = [0.0; STATE_SIZE];
        let mut prediction = [0.0; WIDTH];
        let mut pending = Some(BLANK);
        let mut tokens = Vec::new();
        let (mut cursor, mut repeats) = (0, 0);
        while cursor < steps {
            let end = cursor + LOOKAHEAD;
            let frames = &encoding[cursor * WIDTH..end * WIDTH];
            let request = if let Some(token) = pending.take() {
                let request = &mut self.predict_join;
                write_input(request, 0, frames)?;
                write_input(request, 1, &[token])?;
                write_input(request, 2, &state)?;
                request.infer()?;
                read_output(request, 1, &mut prediction)?;
                read_output(request, 2, &mut state)?;
                request
            } else {
                let request = &mut self.join;
                write_input(request, 0, frames)?;
                write_input(request, 1, &prediction)?;
                request.infer()?;
                request
            };
            let start = cursor;
            request.output(0, |choices: &[i32]| {
                ensure!(
                    choices.len() == LOOKAHEAD * 2,
                    "Unexpected joiner output shape"
                );
                while cursor < end.min(steps) {
                    let index = 2 * (cursor - start);
                    let (token, duration) = (choices[index], choices[index + 1]);
                    ensure!(
                        (0..=BLANK).contains(&token) && (0..=4).contains(&duration),
                        "Invalid Parakeet prediction"
                    );
                    if token == BLANK {
                        cursor += duration.max(1) as usize;
                        repeats = 0;
                        continue;
                    }
                    tokens.push(token as u32);
                    repeats += 1;
                    if duration != 0 || repeats == MAX_SYMBOLS_PER_STEP {
                        cursor += duration.max(1) as usize;
                        repeats = 0;
                    }
                    pending = Some(token);
                    break;
                }
                Ok(())
            })??;
        }
        self.tokenizer
            .decode(&tokens, true)
            .map(|text| text.trim().to_owned())
            .map_err(|error| anyhow::anyhow!("Decoding Parakeet tokens: {error}"))
    }
}

fn compile(core: &Core, folder: &Path, name: &str) -> Result<Request> {
    let path = folder.join(format!("{name}.xml"));
    core.compile(&path, &folder.join("cache"))
        .with_context(|| path.display().to_string())
}

fn write_input<T: openvino::Element + Copy>(
    request: &mut Request,
    index: usize,
    values: &[T],
) -> Result<()> {
    request.input(index, |buffer: &mut [T]| {
        ensure!(buffer.len() == values.len(), "Unexpected NPU input shape");
        buffer.copy_from_slice(values);
        Ok(())
    })?
}

fn read_output<T: openvino::Element + Copy>(
    request: &Request,
    index: usize,
    values: &mut [T],
) -> Result<()> {
    request.output(index, |buffer: &[T]| {
        ensure!(buffer.len() == values.len(), "Unexpected NPU output shape");
        values.copy_from_slice(buffer);
        Ok(())
    })?
}

fn quiet_cut(audio: &[f32]) -> usize {
    const WINDOW: usize = 1280;
    let tail = audio.len() - RATE as usize;
    let mut best = (f32::INFINITY, tail);
    for start in (tail..=audio.len() - WINDOW).step_by(HOP) {
        let energy: f32 = audio[start..start + WINDOW]
            .iter()
            .map(|sample| sample * sample)
            .sum();
        if energy <= best.0 {
            best = (energy, start);
        }
    }
    best.1 + WINDOW / 2
}
