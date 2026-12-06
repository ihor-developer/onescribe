use crate::{Event, Events};
use anyhow::{Context, Result, bail};
use cpal::{
    Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering::Relaxed},
        mpsc::{self, Sender},
    },
    thread,
    time::Duration,
};

pub const LIMIT: Duration = Duration::from_secs(5 * 60);

enum Command {
    Start,
    Stop,
}

pub struct Capture {
    commands: Sender<Command>,
    level: Arc<AtomicU32>,
}

impl Capture {
    pub fn new(events: Events) -> Result<Self> {
        let (commands, receive) = mpsc::channel();
        let level = Arc::new(AtomicU32::new(0));
        let worker_level = level.clone();
        thread::Builder::new()
            .name("OneScribe microphone".into())
            .spawn(move || {
                // CPAL's WASAPI stream starts paused. Open it off the UI thread.
                #[cfg(windows)]
                let mut input = Input::open(worker_level.clone(), events.clone()).ok();
                #[cfg(not(windows))]
                let mut input: Option<Input> = None;
                for command in receive {
                    match command {
                        Command::Start => {
                            let start = (|| {
                                if input
                                    .as_ref()
                                    .is_none_or(|input| input.failed.load(Relaxed))
                                {
                                    input =
                                        Some(Input::open(worker_level.clone(), events.clone())?);
                                }
                                input.as_ref().context("No microphone stream")?.start()
                            })();
                            match start {
                                Ok(()) => events.send(Event::MicStarted),
                                Err(error) => {
                                    input = None;
                                    events.send(Event::MicFailed(error));
                                }
                            }
                        }
                        Command::Stop => {
                            let audio = input.as_ref().and_then(Input::stop);
                            events.send(Event::Audio(audio));
                        }
                    }
                }
            })?;
        Ok(Self { commands, level })
    }

    pub fn start(&self) {
        self.level.store(0, Relaxed);
        let _ = self.commands.send(Command::Start);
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
    samples: Arc<Mutex<Option<Vec<f32>>>>,
    failed: Arc<AtomicBool>,
    rate: u32,
}

impl Input {
    fn open(level: Arc<AtomicU32>, events: Events) -> Result<Self> {
        let device = cpal::default_host()
            .default_input_device()
            .context("No default microphone was found")?;
        let supported = device
            .default_input_config()
            .context("Reading the microphone format")?;
        let format = supported.sample_format();
        let config = supported.config();
        let rate = config.sample_rate.0;
        let samples = Arc::new(Mutex::new(None));
        let failed = Arc::new(AtomicBool::new(false));
        let capture = Samples {
            samples: samples.clone(),
            level,
            failed: failed.clone(),
            events,
        };
        let stream = match format {
            SampleFormat::F32 => capture.stream::<f32>(&device, &config),
            SampleFormat::F64 => capture.stream::<f64>(&device, &config),
            SampleFormat::I8 => capture.stream::<i8>(&device, &config),
            SampleFormat::I16 => capture.stream::<i16>(&device, &config),
            SampleFormat::I24 => capture.stream::<cpal::I24>(&device, &config),
            SampleFormat::I32 => capture.stream::<i32>(&device, &config),
            SampleFormat::I64 => capture.stream::<i64>(&device, &config),
            SampleFormat::U8 => capture.stream::<u8>(&device, &config),
            SampleFormat::U16 => capture.stream::<u16>(&device, &config),
            SampleFormat::U32 => capture.stream::<u32>(&device, &config),
            SampleFormat::U64 => capture.stream::<u64>(&device, &config),
            _ => bail!("Unsupported microphone format {format}"),
        }
        .context("Opening the microphone")?;
        Ok(Self {
            stream,
            samples,
            failed,
            rate,
        })
    }

    fn start(&self) -> Result<()> {
        *self.samples.lock().expect("microphone buffer") =
            Some(Vec::with_capacity(self.rate as usize * 12));
        self.stream.play().context("Starting the microphone")
    }

    fn stop(&self) -> Option<(Vec<f32>, u32)> {
        let samples = self.samples.lock().expect("microphone buffer").take();
        if self.stream.pause().is_err() {
            self.failed.store(true, Relaxed);
        }
        samples.map(|samples| (samples, self.rate))
    }
}

struct Samples {
    samples: Arc<Mutex<Option<Vec<f32>>>>,
    level: Arc<AtomicU32>,
    failed: Arc<AtomicBool>,
    events: Events,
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
        let limit = config.sample_rate.0 as usize * LIMIT.as_secs() as usize;
        let samples = self.samples.clone();
        device.build_input_stream(
            config,
            move |input: &[T], _| {
                let mut slot = samples.lock().expect("microphone buffer");
                let Some(buffer) = slot.as_mut() else { return };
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
            },
            move |error| {
                self.failed.store(true, Relaxed);
                if self
                    .samples
                    .lock()
                    .expect("microphone buffer")
                    .take()
                    .is_some()
                {
                    self.events.send(Event::MicFailed(anyhow::anyhow!(
                        "Microphone disconnected: {error}"
                    )));
                }
            },
            None,
        )
    }
}
