use crate::{
    Event, Events,
    background::Background,
    capture::{Capture, LIMIT, Microphones},
    delivery::Delivery,
    platform::{self, Desktop, Focus},
    settings::{Settings, Shortcut, Theme},
};
use anyhow::Result;
use eframe::egui::{self, Color32, RichText, ViewportCommand};
use onescribe::Model;
use std::{
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

const PLATFORM_SUPPORTED: bool = cfg!(windows);
const INDICATOR_TITLE: &str = "OneScribe recording";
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
    indicator_geometry: Option<(egui::Vec2, i32)>,
    icon: egui::IconData,
    visible: bool,
    quitting: bool,
}

impl App {
    pub fn new(ctx: &egui::Context, icon: &egui::IconData) -> Result<Self> {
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
        style(ctx);
        ctx.set_theme(settings.theme);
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
            indicator_geometry: None,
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

    fn recording_controls(&mut self, ui: &mut egui::Ui) {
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
        ui.label(RichText::new(heading).size(28.0).strong());
        ui.label(RichText::new(hint).weak());
        ui.add_space(12.0);
        let (label, enabled) = match self.run {
            Run::Idle => ("Start recording", PLATFORM_SUPPORTED),
            Run::Recording { .. } => ("Stop and transcribe", true),
            Run::Stopping | Run::Transcribing | Run::Delivering => ("Working…", false),
        };
        let visuals = ui.visuals();
        let button = egui::Button::new(RichText::new(label).strong().color(visuals.panel_fill))
            .fill(visuals.text_color())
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
            ui.label(
                RichText::new(error)
                    .color(ui.visuals().error_fg_color)
                    .small(),
            );
        }
        self.model_status(ui);
    }

    fn transcribe(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style())
            .fill(ui.visuals().window_fill())
            .inner_margin(18)
            .show(ui, |ui| self.recording_controls(ui));

        if !self.transcript.is_empty() {
            ui.add_space(8.0);
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Last transcript").weak().small());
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
                    .weak()
                    .small(),
            );
            return;
        }
        let visuals = ui.visuals();
        let muted = visuals.weak_text_color();
        let (label, color) = match self.model {
            ModelState::Cold => ("Loads when you start recording", muted),
            ModelState::Loading => ("Loading NPU model…", muted),
            ModelState::Ready => ("Intel NPU ready", muted),
            ModelState::Failed(_) => ("NPU unavailable", visuals.error_fg_color),
        };
        let response = ui.label(RichText::new(label).color(color).small());
        if let ModelState::Failed(error) = &self.model {
            response.on_hover_text(error);
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let previous_theme = self.settings.theme;
        let idle = matches!(self.run, Run::Idle);
        let mut model_changed = false;
        let mut keep_changed = false;
        let mut microphone_changed = false;
        ui.add_enabled_ui(idle, |ui| {
            egui::Grid::new("settings")
                .num_columns(2)
                .spacing([18.0, 12.0])
                .show(ui, |ui| {
                    ui.label("Theme");
                    ui.horizontal(|ui| {
                        for (theme, label) in [
                            (Theme::System, "System"),
                            (Theme::Light, "Light"),
                            (Theme::Dark, "Dark"),
                        ] {
                            ui.selectable_value(&mut self.settings.theme, theme, label);
                        }
                    });
                    ui.end_row();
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
        let theme_changed = self.settings.theme != previous_theme;
        if theme_changed {
            ui.ctx().set_theme(self.settings.theme);
            ui.ctx().request_repaint();
            ui.ctx().request_repaint_of(egui::ViewportId::ROOT);
        }
        if theme_changed || model_changed || keep_changed || microphone_changed {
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
            ui.label(
                RichText::new(error)
                    .color(ui.visuals().error_fg_color)
                    .small(),
            );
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

    fn indicator(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let visuals = &ctx.style().visuals;
        let muted = visuals.weak_text_color();
        let radius = visuals.window_corner_radius;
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
                    if live { visuals.text_color() } else { muted },
                    Some(self.capture.level()),
                )
            }
            Run::Stopping => ("Transcribing…".into(), String::new(), muted, None),
            Run::Transcribing if matches!(self.model, ModelState::Loading) => {
                ("Loading NPU model…".into(), String::new(), muted, None)
            }
            Run::Transcribing | Run::Delivering => {
                ("Transcribing…".into(), String::new(), muted, None)
            }
            Run::Idle => {
                let Some(notice) = self.notice.as_ref().filter(|notice| now < notice.until) else {
                    self.indicator_geometry = None;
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
                    if notice.error {
                        visuals.error_fg_color
                    } else {
                        muted
                    },
                    None,
                )
            }
        };
        let mut builder = egui::ViewportBuilder::default()
            .with_title(INDICATOR_TITLE)
            .with_transparent(true)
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
        let geometry = ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("recording"),
            builder,
            |ctx, _| {
                let style = ctx.style();
                let frame = egui::Frame::new()
                    .fill(style.visuals.window_fill())
                    .inner_margin(egui::Margin::symmetric(13, 9));
                egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
                    ui.painter().rect_stroke(
                        ctx.content_rect(),
                        radius,
                        style.visuals.window_stroke(),
                        egui::StrokeKind::Inside,
                    );
                    ui.horizontal_centered(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(35.0, 25.0), egui::Sense::hover());
                        paint_mark(ui.painter(), rect, color, meter);
                        ui.vertical(|ui| {
                            ui.add(egui::Label::new(RichText::new(&title).strong()).truncate());
                            if !detail.is_empty() {
                                ui.label(RichText::new(&detail).monospace().small().weak());
                            }
                        });
                    });
                });
                let pixels_per_point = ctx.pixels_per_point();
                let size = (ctx.viewport_rect().size() * pixels_per_point).round();
                let diameter = (2.0 * f32::from(radius.nw) * pixels_per_point).round() as i32;
                (size, diameter)
            },
        );
        if self.indicator_geometry != Some(geometry) {
            self.indicator_geometry = Some(geometry);
            platform::clip_indicator(INDICATOR_TITLE, geometry.1);
        }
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
                .with_inner_size([430.0, 390.0])
                .with_min_inner_size([390.0, 370.0])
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
                let panel = egui::Frame::central_panel(&ctx.style()).inner_margin(22);
                egui::CentralPanel::default().frame(panel).show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::hover());
                        let visuals = ui.visuals();
                        ui.painter().rect_filled(rect, 8, visuals.text_color());
                        paint_mark(ui.painter(), rect.shrink(5.0), visuals.panel_fill, None);
                        ui.label(RichText::new("OneScribe").size(19.0).strong());
                    });
                    ui.add_space(8.0);
                    egui::Frame::group(ui.style())
                        .fill(ui.visuals().window_fill())
                        .inner_margin(4)
                        .show(ui, |ui| {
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
                        });
                    ui.add_space(8.0);
                    match self.tab {
                        Tab::Transcribe => self.transcribe(ui),
                        Tab::Settings => {
                            egui::ScrollArea::vertical().show(ui, |ui| self.settings(ui));
                        }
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
    let width = 32_usize;
    let mut rgba = Vec::with_capacity(width * width * 4);
    for y in 0..width {
        for x in 0..width {
            let dx = x.abs_diff(x.clamp(9, 22));
            let dy = y.abs_diff(y.clamp(9, 22));
            let background = dx * dx + dy * dy <= 36;
            let wave = [3, 5, 9, 5, 3]
                .into_iter()
                .enumerate()
                .any(|(i, h)| (6 + i * 4..9 + i * 4).contains(&x) && (16 - h..16 + h).contains(&y));
            rgba.extend(if wave {
                [245, 245, 245, 255]
            } else if background {
                [20, 20, 20, 255]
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
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);

        let visuals = &mut style.visuals;
        let dark = visuals.dark_mode;
        let gray = |dark_value, light_value| {
            Color32::from_gray(if dark { dark_value } else { light_value })
        };
        let text = gray(245, 23);
        let border = egui::Stroke::new(1.0, gray(48, 216));
        visuals.panel_fill = gray(10, 255);
        visuals.window_fill = gray(20, 248);
        visuals.window_stroke = border;
        visuals.window_corner_radius = 12.into();
        visuals.menu_corner_radius = 8.into();
        visuals.weak_text_color = Some(gray(163, 99));
        visuals.extreme_bg_color = visuals.panel_fill;
        visuals.selection.bg_fill = gray(43, 230);
        visuals.selection.stroke = egui::Stroke::new(1.0, text);
        visuals.error_fg_color = if dark {
            Color32::from_rgb(255, 143, 143)
        } else {
            Color32::from_rgb(177, 36, 36)
        };

        let widgets = &mut visuals.widgets;
        widgets.noninteractive.bg_stroke = border;
        widgets.noninteractive.fg_stroke.color = text;
        widgets.noninteractive.corner_radius = 12.into();
        for (widget, fill) in [
            (&mut widgets.inactive, gray(23, 255)),
            (&mut widgets.hovered, gray(38, 239)),
            (&mut widgets.active, gray(48, 230)),
            (&mut widgets.open, gray(28, 244)),
        ] {
            widget.bg_fill = fill;
            widget.weak_bg_fill = fill;
            widget.bg_stroke = border;
            widget.fg_stroke.color = text;
            widget.corner_radius = 8.into();
            widget.expansion = 0.0;
        }
        widgets.hovered.bg_stroke.color = gray(86, 155);
        widgets.active.bg_stroke.color = gray(160, 95);
    });
}
