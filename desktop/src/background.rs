use crate::{Event, Events};
use anyhow::{Result, bail};
use onescribe::Model;
#[cfg(windows)]
use onescribe::audio;
use std::{
    sync::mpsc::{self, Sender},
    thread,
};

enum Command {
    Load {
        model: Model,
        warm: bool,
    },
    Unload,
    Transcribe {
        model: Model,
        keep: bool,
        samples: Vec<f32>,
        rate: u32,
    },
}

pub struct Background(Sender<Command>);

impl Background {
    pub fn new(events: Events) -> Result<Self> {
        let (send, receive) = mpsc::channel();
        thread::Builder::new()
            .name("OneScribe NPU".into())
            .spawn(move || {
                let mut runner = Runner::default();
                for command in receive {
                    match command {
                        Command::Load { model, warm } => {
                            let ready = runner.load(model, warm);
                            events.send(Event::Loaded(model, ready));
                        }
                        Command::Unload => runner = Runner::default(),
                        Command::Transcribe {
                            model,
                            keep,
                            samples,
                            rate,
                        } => {
                            let result = runner.transcribe(model, samples, rate);
                            if !keep || result.is_err() {
                                runner = Runner::default();
                            }
                            events.send(Event::Transcript(result));
                        }
                    }
                }
            })?;
        Ok(Self(send))
    }

    pub fn load(&self, model: Model, warm: bool) {
        let _ = self.0.send(Command::Load { model, warm });
    }

    pub fn unload(&self) {
        let _ = self.0.send(Command::Unload);
    }

    pub fn transcribe(&self, model: Model, keep: bool, samples: Vec<f32>, rate: u32) {
        let _ = self.0.send(Command::Transcribe {
            model,
            keep,
            samples,
            rate,
        });
    }
}

#[derive(Default)]
struct Runner {
    #[cfg(windows)]
    engine: Option<(Model, Result<onescribe::npu::Engine, String>)>,
}

impl Runner {
    #[cfg(windows)]
    fn load(&mut self, model: Model, warm: bool) -> Result<()> {
        if !matches!(&self.engine, Some((loaded, Ok(_))) if *loaded == model) {
            self.engine = None;
            let engine = onescribe::npu::Engine::load(model)
                .and_then(|mut engine| {
                    if warm {
                        engine.warm()?;
                    }
                    Ok(engine)
                })
                .map_err(|error| format!("{error:#}"));
            self.engine = Some((model, engine));
        }
        match &self.engine {
            Some((_, Err(error))) => bail!("{error}"),
            _ => Ok(()),
        }
    }

    #[cfg(not(windows))]
    fn load(&mut self, _model: Model, _warm: bool) -> Result<()> {
        bail!("The Intel NPU backend is available on Windows.")
    }

    #[cfg(windows)]
    fn transcribe(&mut self, model: Model, samples: Vec<f32>, rate: u32) -> Result<String> {
        if !matches!(&self.engine, Some((loaded, _)) if *loaded == model) {
            self.load(model, false)?;
        }
        let Some((_, result)) = &mut self.engine else {
            bail!("The NPU model couldn't be loaded.");
        };
        let engine = result
            .as_mut()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let samples = audio::resample(samples, rate);
        engine.transcribe(&samples)
    }

    #[cfg(not(windows))]
    fn transcribe(&mut self, model: Model, _samples: Vec<f32>, _rate: u32) -> Result<String> {
        self.load(model, false)?;
        Ok(String::new())
    }
}
