#[cfg(windows)]
mod windows;

#[cfg(windows)]
pub use windows::{Desktop, Focus, PasteTarget, clip_indicator, indicator_position};

#[cfg(not(windows))]
pub use unsupported::{Desktop, Focus, PasteTarget, clip_indicator, indicator_position};

#[cfg(not(windows))]
mod unsupported {
    use crate::{Events, settings::Shortcut};
    use anyhow::{Result, bail};
    use eframe::egui;

    pub struct Desktop;
    pub struct Focus;
    pub struct PasteTarget;

    impl Desktop {
        pub fn new(_events: Events, _icon: &egui::IconData) -> (Self, Vec<String>) {
            (Self, Vec::new())
        }

        pub fn bind(&mut self, _shortcut: &Shortcut) -> Result<()> {
            bail!("Global shortcuts are currently available on Windows.")
        }

        pub fn has_tray(&self) -> bool {
            false
        }
    }

    impl PasteTarget {
        pub fn capture(_focus: Focus) -> Option<Self> {
            None
        }
        pub fn paste(&self) -> bool {
            false
        }
    }

    pub fn indicator_position(_size: egui::Vec2) -> Option<egui::Pos2> {
        None
    }

    pub fn clip_indicator(_title: &str, _diameter: i32) {}
}
