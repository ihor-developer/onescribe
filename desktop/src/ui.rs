use crate::{
    Event, Events,
    background::Background,
    capture::{Capture, LIMIT, Microphones},
    delivery::Delivery,
    platform::{self, Desktop, Focus},
    settings::{Settings, Shortcut},
};
use anyhow::Result;
use eframe::egui::{self, Color32, RichText, ViewportCommand};
use onescribe::Model;
use std::{
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

const SURFACE: Color32 = Color32::from_rgb(25, 30, 31);
const FIELD: Color32 = Color32::from_rgb(35, 42, 42);
const BORDER: Color32 = Color32::from_rgb(59, 70, 67);
const TEXT: Color32 = Color32::from_rgb(235, 242, 239);
const MUTED: Color32 = Color32::from_rgb(164, 179, 173);
const ACCENT: Color32 = Color32::from_rgb(208, 236, 168);
const INK: Color32 = Color32::from_rgb(28, 44, 25);
const ERROR: Color32 = Color32::from_rgb(253, 175, 157);
const PLATFORM_SUPPORTED: bool = cfg!(windows);
const INDICATOR_SIZE: egui::Vec2 = egui::vec2(260.0, 67.0);

#[derive(PartialEq)]
enum Tab {
    Transcribe,
    Settings,
}

enum Run {
    Idle,
    Recording {
        started: Instant,
        hotkey: bool,
        live: bool,
    },
    Stopping,
    Transcribing,
    Delivering,
}

enum ModelState {
    Cold,
    Loading,
    Ready,
    Failed(String),
}

struct Notice {
    text: String,
    error: bool,
    until: Instant,
}

pub struct App {
    events: Receiver<Event>,
    desktop: Desktop,
    capture: Capture,
    background: Background,
    delivery: Delivery,
    settings: Settings,
    microphones: Option<Microphones>,
    tab: Tab,
    run: Run,
    model: ModelState,
    transcript: String,
    notice: Option<Notice>,
    shortcut_error: Option<String>,
    settings_error: Option<String>,
    rebinding: bool,
    indicator_position: Option<egui::Pos2>,
    icon: egui::IconData,
    visible: bool,
    quitting: bool,
}

impl App {
    pub fn new(ctx: &egui::Context, icon: &egui::IconData) -> Result<Self> {
        style(ctx);
        let (send, events) = mpsc::channel();
        let sink = Events {
            send,
            context: ctx.clone(),
        };
        let (mut desktop, warnings) = Desktop::new(sink.clone(), icon);
        let (settings, settings_error) = match Settings::load() {
            Ok(settings) => (settings, None),
            Err(error) => (Settings::default(), Some(format!("{error:#}"))),
        };
        let shortcut_error = if PLATFORM_SUPPORTED {
            desktop
                .bind(&settings.shortcut)
                .err()
                .map(|error| format!("{error:#}"))
        } else {
            None
        };
        let mut app = Self {
            events,
            desktop,
            capture: Capture::new(sink.clone())?,
            background: Background::new(sink.clone())?,
            delivery: Delivery::new(sink)?,
            settings,
            microphones: None,
            tab: Tab::Transcribe,
            run: Run::Idle,
            model: ModelState::Cold,
            transcript: String::new(),
            notice: None,
            shortcut_error,
            settings_error: settings_error
                .or_else(|| (!warnings.is_empty()).then(|| warnings.join(" · "))),
            rebinding: false,
            indicator_position: None,
            icon: icon.clone(),
            visible: true,
            quitting: false,
        };
        app.refresh_model();
        Ok(app)
    }

    fn refresh_model(&mut self) {
        if self.settings.keep_loaded && PLATFORM_SUPPORTED {
            self.load_model(true);
        } else {
            self.background.unload();
            self.model = ModelState::Cold;
        }
    }

    fn load_model(&mut self, warm: bool) {
        self.model = ModelState::Loading;
        self.background.load(self.settings.model, warm);
    }

    fn start(&mut self, hotkey: bool, focus: Option<Focus>) {
        if !matches!(self.run, Run::Idle) || !PLATFORM_SUPPORTED {
            return;
        }
        self.notice = None;
        self.indicator_position = platform::indicator_position(INDICATOR_SIZE);
        self.run = Run::Recording {
            started: Instant::now(),
            hotkey,
            live: false,
        };
        self.capture.start(self.settings.microphone.clone());
        self.delivery.capture(focus);
        if !matches!(self.model, ModelState::Ready | ModelState::Loading) {
            self.load_model(self.settings.keep_loaded);
        }
    }

    fn stop(&mut self) {
        if matches!(self.run, Run::Recording { .. }) {
            self.run = Run::Stopping;
            self.capture.stop();
        }
    }

    fn finish(&mut self, text: impl Into<String>, error: bool) {
        self.run = Run::Idle;
        self.notice = Some(Notice {
            text: text.into(),
            error,
            until: Instant::now() + Duration::from_secs(if error { 5 } else { 2 }),
        });
        if !self.settings.keep_loaded {
            self.background.unload();
            self.model = ModelState::Cold;
        }
    }

    fn process_events(&mut self, ctx: &egui::Context) {
        while let Ok(event) = self.events.try_recv() {
            match event {
                Event::ShortcutPressed(focus) => {
                    if self.rebinding {
                        self.rebinding = false;
                    } else {
                        self.start(true, focus);
                    }
                }
                Event::ShortcutReleased
                    if matches!(self.run, Run::Recording { hotkey: true, .. }) =>
                {
                    self.stop()
                }
                Event::ShortcutReleased => {}
                Event::Open => {
                    if self.visible {
                        ctx.send_viewport_cmd_to(
                            main_viewport(),
                            ViewportCommand::Minimized(false),
                        );
                        ctx.send_viewport_cmd_to(main_viewport(), ViewportCommand::Focus);
                    }
                    self.visible = true;
                }
                Event::Quit => {
                    self.quitting = true;
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                Event::Microphones(microphones) => self.microphones = Some(microphones),
                Event::MicStarted => {
                    if let Run::Recording { live, .. } = &mut self.run {
                        *live = true;
                    }
                }
                Event::MicFailed(error) => {
                    if matches!(self.run, Run::Recording { .. } | Run::Stopping) {
                        self.finish(format!("{error:#}"), true);
                    }
                }
                Event::Audio(samples, rate) if matches!(self.run, Run::Stopping) => {
                    if samples.len() >= rate as usize / 8
                        && samples.iter().any(|sample| sample.abs() > 0.0001)
                    {
                        self.run = Run::Transcribing;
                        self.background.transcribe(
                            self.settings.model,
                            self.settings.keep_loaded,
                            samples,
                            rate,
                        );
                    } else {
                        self.finish("No speech captured", false);
                    }
                }
                Event::Audio(..) => {}
                Event::Loaded(model, result) => {
                    if model == self.settings.model && matches!(self.model, ModelState::Loading) {
                        self.model = match result {
                            Ok(()) => ModelState::Ready,
                            Err(error) => ModelState::Failed(format!("{error:#}")),
                        };
                    }
                }
                Event::Transcript(Ok(text)) if text.is_empty() => {
                    self.finish("No speech detected", false)
                }
                Event::Transcript(Ok(text)) => {
                    self.transcript.clone_from(&text);
                    self.run = Run::Delivering;
                    self.delivery.deliver(text);
                }
                Event::Transcript(Err(error)) => {
                    let details = format!("{error:#}");
                    self.model = ModelState::Failed(details.clone());
                    self.finish(details, true);
                }
                Event::Delivered(Ok(pasted)) => self.finish(
                    if pasted {
                        "Pasted"
                    } else {
                        "Copied to clipboard"
                    },
                    false,
                ),
                Event::Delivered(Err(error)) => self.finish(format!("{error:#}"), true),
            }
        }
    }

    fn transcribe(&mut self, ui: &mut egui::Ui) {
        ui.add_space(12.0);
        let (heading, hint) = match self.run {
            Run::Idle => (
                "Dictate anywhere",
                format!(
                    "Hold {} in any app, then release to transcribe.",
                    self.settings.shortcut.label()
                ),
            ),
            Run::Recording {
                live: true,
                hotkey: true,
                ..
            } => ("Recording", "Release the shortcut to transcribe.".into()),
            Run::Recording { live: true, .. } => ("Recording", "Click stop to transcribe.".into()),
            Run::Recording { .. } => (
                "Starting microphone",
                "Recording will start in a moment.".into(),
            ),
            Run::Stopping | Run::Transcribing | Run::Delivering => (
                "Transcribing",
                "Leave the cursor where you want the text.".into(),
            ),
        };
        ui.label(RichText::new(heading).size(27.0).strong());
        ui.label(RichText::new(hint).color(MUTED));
        ui.add_space(15.0);
        let (label, enabled) = match self.run {
            Run::Idle => ("Start recording", PLATFORM_SUPPORTED),
            Run::Recording { .. } => ("Stop and transcribe", true),
            Run::Stopping | Run::Transcribing | Run::Delivering => ("Working…", false),
        };
        let button = egui::Button::new(RichText::new(label).strong().color(INK))
            .fill(ACCENT)
            .corner_radius(8)
            .min_size(egui::vec2(ui.available_width(), 42.0));
        if ui.add_enabled(enabled, button).clicked() {
            if matches!(self.run, Run::Idle) {
                self.start(false, None);
            } else {
                self.stop();
            }
        }
        ui.add_space(12.0);
        if let Some(error) = &self.shortcut_error {
            ui.label(RichText::new(error).color(ERROR).small());
        }
        self.model_status(ui);
        if !self.transcript.is_empty() {
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Last transcript").color(MUTED).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            matches!(self.run, Run::Idle),
                            egui::Button::new("Copy").small(),
                        )
                        .clicked()
                    {
                        self.run = Run::Delivering;
                        self.indicator_position = platform::indicator_position(INDICATOR_SIZE);
                        self.delivery.copy(self.transcript.clone());
                    }
                });
            });
            egui::ScrollArea::vertical()
                .max_height(ui.available_height().max(28.0))
                .show(ui, |ui| {
                    ui.label(&self.transcript);
                });
        }
    }

    fn model_status(&self, ui: &mut egui::Ui) {
        if !PLATFORM_SUPPORTED {
            ui.label(
                RichText::new("Intel NPU transcription is available on Windows.")
                    .color(MUTED)
                    .small(),
            );
            return;
        }
        let (label, color) = match self.model {
            ModelState::Cold => ("Loads when you start recording", MUTED),
            ModelState::Loading => ("Loading NPU model…", MUTED),
            ModelState::Ready => ("Intel NPU ready", ACCENT),
            ModelState::Failed(_) => ("NPU unavailable", ERROR),
        };
        let response = ui.label(RichText::new(label).color(color).small());
        if let ModelState::Failed(error) = &self.model {
            response.on_hover_text(error);
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        ui.add_space(12.0);
        let idle = matches!(self.run, Run::Idle);
        let mut model_changed = false;
        let mut keep_changed = false;
        let mut microphone_changed = false;
        ui.add_enabled_ui(idle, |ui| {
            egui::Grid::new("settings")
                .num_columns(2)
                .spacing([18.0, 12.0])
                .show(ui, |ui| {
                    ui.label("Backend");
                    egui::ComboBox::from_id_salt("backend")
                        .selected_text("Intel NPU")
                        .width(240.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_label(true, "Intel NPU")
                                .on_hover_text("Intel AI Boost");
                        });
                    ui.end_row();
                    ui.label("Model");
                    egui::ComboBox::from_id_salt("model")
                        .selected_text(self.settings.model.label())
                        .width(240.0)
                        .show_ui(ui, |ui| {
                            for model in Model::ALL {
                                model_changed |= ui
                                    .selectable_value(
                                        &mut self.settings.model,
                                        model,
                                        model.label(),
                                    )
                                    .changed();
                            }
                        });
                    ui.end_row();
                    ui.label("Shortcut");
                    let label = if self.rebinding {
                        "Press a key or combination…"
                    } else {
                        &self.settings.shortcut.label()
                    };
                    if ui
                        .add_enabled(
                            PLATFORM_SUPPORTED,
                            egui::Button::new(label).min_size(egui::vec2(240.0, 27.0)),
                        )
                        .clicked()
                    {
                        self.rebinding = !self.rebinding;
                    }
                    ui.end_row();
                    ui.label("Microphone");
                    microphone_changed = self.microphone_picker(ui);
                    ui.end_row();
                });
            ui.add_space(12.0);
            keep_changed = ui
                .checkbox(&mut self.settings.keep_loaded, "Keep model loaded")
                .changed();
        });
        if model_changed || keep_changed || microphone_changed {
            self.save();
        }
        if model_changed || keep_changed {
            self.refresh_model();
        }
        if self.rebinding {
            let key = ui.input(|input| {
                input.events.iter().find_map(|event| match event {
                    egui::Event::Key {
                        key,
                        modifiers,
                        pressed: true,
                        repeat: false,
                        ..
                    } => Some((*key, *modifiers)),
                    _ => None,
                })
            });
            if let Some((key, modifiers)) = key {
                self.rebinding = false;
                if key != egui::Key::Escape {
                    let shortcut = Shortcut::from_key(key, modifiers);
                    match self.desktop.bind(&shortcut) {
                        Ok(()) => {
                            self.settings.shortcut = shortcut;
                            self.shortcut_error = None;
                            self.save();
                        }
                        Err(error) => self.shortcut_error = Some(format!("{error:#}")),
                    }
                }
            }
        }
        ui.add_space(4.0);
        self.model_status(ui);
        for error in [&self.shortcut_error, &self.settings_error]
            .into_iter()
            .flatten()
        {
            ui.label(RichText::new(error).color(ERROR).small());
        }
    }

    fn microphone_picker(&mut self, ui: &mut egui::Ui) -> bool {
        let Some(microphones) = &self.microphones else {
            ui.label(if PLATFORM_SUPPORTED {
                "Checking microphones…"
            } else {
                "System default"
            });
            return false;
        };
        let selected = microphones.selected(self.settings.microphone.as_deref());
        let label = match (self.settings.microphone.is_some(), selected) {
            (true, Some(mic)) => mic.name.clone(),
            (true, None) => "Selected microphone unavailable".into(),
            (false, Some(mic)) => format!("Automatic · {}", mic.name),
            (false, None) => "Automatic · System default".into(),
        };
        let mut changed = false;
        let picker = egui::ComboBox::from_id_salt("microphone")
            .selected_text(&label)
            .truncate()
            .width(240.0)
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(&mut self.settings.microphone, None, "Automatic")
                    .changed();
                for mic in &microphones.inputs {
                    changed |= ui
                        .selectable_value(
                            &mut self.settings.microphone,
                            Some(mic.id.clone()),
                            &mic.name,
                        )
                        .changed();
                }
            });
        if picker.response.clicked() {
            self.capture.scan();
        }
        let tooltip = if selected.is_some_and(|mic| mic.hands_free) {
            format!("{label}\nUses Bluetooth hands-free mode during recording.")
        } else {
            label
        };
        picker.response.on_hover_text(tooltip);
        changed
    }

    fn save(&mut self) {
        self.settings_error = self.settings.save().err().map(|error| format!("{error:#}"));
    }

    fn indicator(&self, ctx: &egui::Context) {
        let now = Instant::now();
        let (title, detail, color, meter) = match self.run {
            Run::Recording { started, live, .. } => {
                ctx.request_repaint_after(Duration::from_millis(32));
                let seconds = started.elapsed().as_secs();
                (
                    if live {
                        "Recording"
                    } else {
                        "Starting microphone"
                    }
                    .into(),
                    format!("{}:{:02}", seconds / 60, seconds % 60),
                    ACCENT,
                    Some(self.capture.level()),
                )
            }
            Run::Stopping => ("Transcribing…".into(), String::new(), MUTED, None),
            Run::Transcribing if matches!(self.model, ModelState::Loading) => {
                ("Loading NPU model…".into(), String::new(), MUTED, None)
            }
            Run::Transcribing | Run::Delivering => {
                ("Transcribing…".into(), String::new(), MUTED, None)
            }
            Run::Idle => {
                let Some(notice) = self.notice.as_ref().filter(|notice| now < notice.until) else {
                    return;
                };
                ctx.request_repaint_after(notice.until - now);
                let title = if notice.error {
                    notice
                        .text
                        .lines()
                        .next()
                        .unwrap_or(&notice.text)
                        .chars()
                        .take(80)
                        .collect()
                } else {
                    notice.text.clone()
                };
                (
                    title,
                    String::new(),
                    if notice.error { ERROR } else { ACCENT },
                    None,
                )
            }
        };
        let mut builder = egui::ViewportBuilder::default()
            .with_title("OneScribe recording")
            .with_inner_size(INDICATOR_SIZE)
            .with_resizable(false)
            .with_decorations(false)
            .with_taskbar(false)
            .with_active(false)
            .with_mouse_passthrough(true)
            .with_always_on_top();
        if let Some(position) = self.indicator_position {
            builder = builder.with_position(position);
        }
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("recording"),
            builder,
            |ctx, _| {
                let frame = egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .inner_margin(egui::Margin::symmetric(13, 8));
                egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
                    ui.horizontal_centered(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(35.0, 25.0), egui::Sense::hover());
                        paint_mark(ui.painter(), rect, color, meter);
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&title).strong().color(color));
                            if !detail.is_empty() {
                                ui.label(RichText::new(&detail).monospace().small().color(MUTED));
                            }
                        });
                    });
                });
            },
        );
    }
}

impl eframe::App for App {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0; 4]
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.process_events(ctx);
        if self.quitting {
            return;
        }
        if let Run::Recording { started, .. } = self.run
            && started.elapsed() >= LIMIT
        {
            self.stop();
        }
        if self.visible {
            let builder = egui::ViewportBuilder::default()
                .with_title("OneScribe")
                .with_inner_size([430.0, 355.0])
                .with_min_inner_size([390.0, 335.0])
                .with_icon(self.icon.clone());
            ctx.show_viewport_immediate(main_viewport(), builder, |ctx, _| {
                if ctx.input(|input| input.viewport().close_requested()) {
                    self.visible = false;
                    self.rebinding = false;
                    if matches!(self.run, Run::Recording { hotkey: false, .. }) {
                        self.stop();
                    }
                    if !self.desktop.has_tray() {
                        self.quitting = true;
                        ctx.send_viewport_cmd_to(egui::ViewportId::ROOT, ViewportCommand::Close);
                    }
                    ctx.request_repaint_of(egui::ViewportId::ROOT);
                    return;
                }
                egui::CentralPanel::default()
                    .frame(egui::Frame::new().fill(SURFACE).inner_margin(22))
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            let (rect, _) = ui
                                .allocate_exact_size(egui::vec2(24.0, 24.0), egui::Sense::hover());
                            paint_mark(ui.painter(), rect, ACCENT, None);
                            ui.label(RichText::new("OneScribe").size(21.0).strong());
                        });
                        ui.add_space(14.0);
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_value(&mut self.tab, Tab::Transcribe, "Transcribe")
                                .changed()
                            {
                                self.rebinding = false;
                            }
                            if ui
                                .selectable_value(&mut self.tab, Tab::Settings, "Settings")
                                .clicked()
                                && PLATFORM_SUPPORTED
                            {
                                self.capture.scan();
                            }
                        });
                        ui.separator();
                        match self.tab {
                            Tab::Transcribe => self.transcribe(ui),
                            Tab::Settings => self.settings(ui),
                        }
                    });
            });
        }
        self.indicator(ctx);
    }
}

fn main_viewport() -> egui::ViewportId {
    egui::ViewportId::from_hash_of("main")
}

fn paint_mark(painter: &egui::Painter, rect: egui::Rect, color: Color32, meter: Option<f32>) {
    let heights = [0.29, 0.61, 0.91, 0.61, 0.29];
    let level = meter.map_or(1.0, |level| 0.30 + 0.70 * (level * 5.0).sqrt().min(1.0));
    for (index, height) in heights.into_iter().enumerate() {
        let x = rect.center().x + (index as f32 - 2.0) * rect.width() * 0.17;
        let bar = egui::Rect::from_center_size(
            egui::pos2(x, rect.center().y),
            egui::vec2(rect.width() * 0.09, rect.height() * height * level),
        );
        painter.rect_filled(bar, 2.0, color);
    }
}

pub fn icon() -> egui::IconData {
    let width = 32;
    let mut rgba = Vec::with_capacity(width * width * 4);
    for y in 0..width {
        for x in 0..width {
            let background = (3..29).contains(&x) && (3..29).contains(&y);
            let wave = [3, 5, 9, 5, 3]
                .into_iter()
                .enumerate()
                .any(|(i, h)| (6 + i * 4..9 + i * 4).contains(&x) && (16 - h..16 + h).contains(&y));
            rgba.extend(if wave {
                [208, 236, 168, 255]
            } else if background {
                [25, 30, 31, 255]
            } else {
                [0, 0, 0, 0]
            });
        }
    }
    egui::IconData {
        rgba,
        width: width as u32,
        height: width as u32,
    }
}

fn style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = SURFACE;
    visuals.window_fill = SURFACE;
    visuals.override_text_color = Some(TEXT);
    visuals.widgets.inactive.bg_fill = FIELD;
    visuals.widgets.inactive.weak_bg_fill = FIELD;
    visuals.widgets.hovered.bg_fill = BORDER;
    visuals.widgets.hovered.weak_bg_fill = BORDER;
    visuals.selection.bg_fill = Color32::from_rgb(66, 89, 61);
    visuals.hyperlink_color = ACCENT;
    ctx.set_visuals(visuals);
}
