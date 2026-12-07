use anyhow::{Context, Result};
use eframe::egui;
use onescribe::Model;
use serde::{Deserialize, Serialize};
use std::{env, fs, path::PathBuf};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shortcut {
    pub key: String,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

impl Default for Shortcut {
    fn default() -> Self {
        Self {
            key: "F9".into(),
            ctrl: false,
            alt: false,
            shift: false,
        }
    }
}

impl Shortcut {
    pub fn from_key(key: egui::Key, modifiers: egui::Modifiers) -> Self {
        Self {
            key: key.name().into(),
            ctrl: modifiers.ctrl,
            alt: modifiers.alt,
            shift: modifiers.shift,
        }
    }

    pub fn label(&self) -> String {
        let keys = [
            self.ctrl.then_some("Ctrl"),
            self.alt.then_some("Alt"),
            self.shift.then_some("Shift"),
            Some(self.key.as_str()),
        ];
        keys.into_iter().flatten().collect::<Vec<_>>().join("+")
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    #[default]
    System,
    Light,
    Dark,
}

impl From<Theme> for egui::ThemePreference {
    fn from(theme: Theme) -> Self {
        match theme {
            Theme::System => Self::System,
            Theme::Light => Self::Light,
            Theme::Dark => Self::Dark,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub model: Model,
    pub keep_loaded: bool,
    pub shortcut: Shortcut,
    pub microphone: Option<String>,
    pub theme: Theme,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: Model::default(),
            keep_loaded: true,
            shortcut: Shortcut::default(),
            microphone: None,
            theme: Theme::default(),
        }
    }
}

impl Settings {
    fn path() -> Result<PathBuf> {
        if let Some(path) = env::var_os("ONESCRIBE_SETTINGS") {
            return Ok(path.into());
        }
        #[cfg(windows)]
        let base = env::var_os("LOCALAPPDATA").map(PathBuf::from);
        #[cfg(target_os = "macos")]
        let base =
            env::var_os("HOME").map(|home| PathBuf::from(home).join("Library/Application Support"));
        #[cfg(all(not(windows), not(target_os = "macos")))]
        let base = env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")));
        Ok(base
            .context("Could not locate your settings folder")?
            .join("OneScribe")
            .join("settings.json"))
    }

    pub fn load() -> Result<Self> {
        match fs::read(Self::path()?) {
            Ok(data) => serde_json::from_slice(&data).context("Reading OneScribe settings"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error).context("Reading OneScribe settings"),
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::path()?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let staging = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&staging, serde_json::to_vec_pretty(self)?)?;
        fs::rename(staging, path).context("Saving OneScribe settings")
    }
}
