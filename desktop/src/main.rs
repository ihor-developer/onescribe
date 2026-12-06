#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod background;
mod capture;
mod delivery;
mod platform;
mod settings;
mod ui;

use anyhow::Result;
use eframe::egui;
use onescribe::Model;
use platform::Focus;
use std::sync::mpsc::Sender;

enum Event {
    #[cfg_attr(not(windows), allow(dead_code))]
    ShortcutPressed(Option<Focus>),
    #[cfg_attr(not(windows), allow(dead_code))]
    ShortcutReleased,
    #[cfg_attr(not(windows), allow(dead_code))]
    Open,
    #[cfg_attr(not(windows), allow(dead_code))]
    Quit,
    Microphones(capture::Microphones),
    MicStarted,
    MicFailed(anyhow::Error),
    Audio(Vec<f32>, u32),
    Loaded(Model, Result<()>),
    Transcript(Result<String>),
    Delivered(Result<bool>),
}

#[derive(Clone)]
struct Events {
    send: Sender<Event>,
    context: egui::Context,
}

impl Events {
    fn send(&self, event: Event) {
        if self.send.send(event).is_ok() {
            self.context.request_repaint_of(egui::ViewportId::ROOT);
        }
    }
}

fn main() -> eframe::Result<()> {
    let icon = ui::icon();
    let options = eframe::NativeOptions {
        // A visible Win32 surface is needed to dispatch repaint events. Give the
        // tray app a transparent root so closing its user-facing window never
        // hides the surface used by the event loop.
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1.0, 1.0])
            .with_position([0.0, 0.0])
            .with_transparent(true)
            .with_decorations(false)
            .with_resizable(false)
            .with_taskbar(false)
            .with_active(false)
            .with_mouse_passthrough(true),
        ..Default::default()
    };
    eframe::run_native(
        "OneScribe background",
        options,
        Box::new(move |creation| Ok(Box::new(ui::App::new(&creation.egui_ctx, &icon)?))),
    )
}
