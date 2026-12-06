mod microphones;

pub use microphones::Microphones;

use crate::{Event, Events};
use anyhow::{Context, Result, bail};
use cpal::{
    Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, StreamTrait},
};
use std::{
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU32, Ordering::Relaxed},
        mpsc::{self, Sender},
    },
    thread,
    time::Duration,
};

pub const LIMIT: Duration = Duration::from_secs(5 * 60);

enum Command {
    Scan,
    Start(Option<String>),
    Stop,
    Failed(u64, cpal::StreamError),
}

pub struct Capture {
    commands: Arc<Sender<Command>>,
    level: Arc<AtomicU32>,
}

impl Capture {
    pub fn new(events: Events) -> Result<Self> {
        let (commands, receive) = mpsc::channel();
        let commands = Arc::new(commands);
        let worker_commands = Arc::downgrade(&commands);
        let level = Arc::new(AtomicU32::new(0));
        let worker_level = level.clone();
        thread::Builder::new()
            .name("OneScribe microphone".into())
            .spawn(move || {
                let mut input: Option<Input> = None;
                let mut recording = 0;
                for command in receive {
                    match command {
                        Command::Scan if input.is_none() => {
                            events.send(Event::Microphones(Microphones::scan(None).0));
                        }
                        Command::Scan => {}
                        Command::Start(preferred) => {
                            recording += 1;
                            let (microphones, device) = Microphones::scan(preferred.as_deref());
                            let start = device
                                .context(if preferred.is_some() {
                                    "The selected microphone is unavailable"
                                } else {
                                    "No default microphone was found"
                                })
                                .and_then(|device| {
                                    Input::start(
                                        &device,
                                        worker_level.clone(),
                                        events.clone(),
                                        worker_commands.clone(),
                                        recording,
                                    )
                                });
                            events.send(Event::Microphones(microphones));
                            match start {
                                Ok(started) => input = Some(started),
                                Err(error) => events.send(Event::MicFailed(error)),
                            }
                        }
                        Command::Stop => {
                            if let Some(input) = input.take() {
                                let (samples, rate) = input.stop();
                                events.send(Event::Audio(samples, rate));
                            }
                        }
                        Command::Failed(id, error) if id == recording && input.is_some() => {
                            drop(input.take());
                            events.send(Event::MicFailed(anyhow::anyhow!(
                                "Microphone disconnected: {error}"
                            )));
                        }
                        Command::Failed(..) => {}
                    }
                }
            })?;
        Ok(Self { commands, level })
    }

    pub fn scan(&self) {
        let _ = self.commands.send(Command::Scan);
    }

    pub fn start(&self, preferred: Option<String>) {
        self.level.store(0, Relaxed);
        let _ = self.commands.send(Command::Start(preferred));
    }

    pub fn stop(&self) {
        let _ = self.commands.send(Command::Stop);
    }

    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Relaxed))
    }
}

struct Input {
    stream: Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
}

impl Input {
    fn start(
        device: &Device,
        level: Arc<AtomicU32>,
        events: Events,
        commands: Weak<Sender<Command>>,
        recording: u64,
    ) -> Result<Self> {
        let supported = device
            .default_input_config()
            .context("Reading the microphone format")?;
        let format = supported.sample_format();
        let config = supported.config();
        let rate = config.sample_rate;
        let samples = Arc::new(Mutex::new(Vec::with_capacity(rate as usize * 12)));
        let capture = Samples {
            samples: samples.clone(),
            level,
            events,
            commands,
            recording,
        };
        let stream = match format {
            SampleFormat::F32 => capture.stream::<f32>(device, &config),
            SampleFormat::F64 => capture.stream::<f64>(device, &config),
            SampleFormat::I8 => capture.stream::<i8>(device, &config),
            SampleFormat::I16 => capture.stream::<i16>(device, &config),
            SampleFormat::I24 => capture.stream::<cpal::I24>(device, &config),
            SampleFormat::I32 => capture.stream::<i32>(device, &config),
            SampleFormat::I64 => capture.stream::<i64>(device, &config),
            SampleFormat::U8 => capture.stream::<u8>(device, &config),
            SampleFormat::U16 => capture.stream::<u16>(device, &config),
            SampleFormat::U32 => capture.stream::<u32>(device, &config),
            SampleFormat::U64 => capture.stream::<u64>(device, &config),
            _ => bail!("Unsupported microphone format {format}"),
        }
        .context("Opening the microphone")?;
        stream.play().context("Starting the microphone")?;
        Ok(Self {
            stream,
            samples,
            rate,
        })
    }

    fn stop(self) -> (Vec<f32>, u32) {
        drop(self.stream);
        let samples = std::mem::take(&mut *self.samples.lock().expect("microphone buffer"));
        (samples, self.rate)
    }
}

struct Samples {
    samples: Arc<Mutex<Vec<f32>>>,
    level: Arc<AtomicU32>,
    events: Events,
    commands: Weak<Sender<Command>>,
    recording: u64,
}

impl Samples {
    fn stream<T>(
        self,
        device: &Device,
        config: &StreamConfig,
    ) -> Result<Stream, cpal::BuildStreamError>
    where
        T: SizedSample,
        f32: FromSample<T>,
    {
        let channels = config.channels as usize;
        let limit = config.sample_rate as usize * LIMIT.as_secs() as usize;
        device.build_input_stream(
            config,
            move |input: &[T], _| {
                let mut buffer = self.samples.lock().expect("microphone buffer");
                let previous_size = buffer.len();
                let mut peak: f32 = 0.0;
                let remaining = limit.saturating_sub(previous_size);
                for frame in input.chunks_exact(channels).take(remaining) {
                    let sample = frame
                        .iter()
                        .map(|sample| sample.to_sample::<f32>())
                        .sum::<f32>()
                        / channels as f32;
                    let sample = if sample.is_finite() {
                        sample.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    peak = peak.max(sample.abs());
                    buffer.push(sample);
                }
                self.level.store(peak.to_bits(), Relaxed);
                if previous_size == 0 && !buffer.is_empty() {
                    self.events.send(Event::MicStarted);
                }
            },
            move |error| {
                if let Some(commands) = self.commands.upgrade() {
                    let _ = commands.send(Command::Failed(self.recording, error));
                }
            },
            None,
        )
    }
}
