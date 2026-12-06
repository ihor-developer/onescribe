use crate::{
    Event, Events,
    platform::{Focus, PasteTarget},
};
use anyhow::{Context, Result};
use std::{
    sync::mpsc::{self, Sender},
    thread,
};

enum Command {
    Capture(Option<Focus>),
    Deliver(String),
    Copy(String),
}

pub struct Delivery(Sender<Command>);

impl Delivery {
    pub fn new(events: Events) -> Result<Self> {
        let (send, receive) = mpsc::channel();
        thread::Builder::new()
            .name("OneScribe text delivery".into())
            .spawn(move || {
                let mut target = None;
                for command in receive {
                    match command {
                        Command::Capture(focus) => target = focus.and_then(PasteTarget::capture),
                        Command::Deliver(text) => {
                            let destination = target.take();
                            events.send(Event::Delivered(
                                copy(text)
                                    .map(|()| destination.is_some_and(|target| target.paste())),
                            ));
                        }
                        Command::Copy(text) => {
                            events.send(Event::Delivered(copy(text).map(|()| false)))
                        }
                    }
                }
            })?;
        Ok(Self(send))
    }

    pub fn capture(&self, focus: Option<Focus>) {
        let _ = self.0.send(Command::Capture(focus));
    }

    pub fn deliver(&self, text: String) {
        let _ = self.0.send(Command::Deliver(text));
    }

    pub fn copy(&self, text: String) {
        let _ = self.0.send(Command::Copy(text));
    }
}

fn copy(text: String) -> Result<()> {
    arboard::Clipboard::new()
        .and_then(|mut clipboard| clipboard.set_text(text))
        .context("Could not write to the clipboard")
}
