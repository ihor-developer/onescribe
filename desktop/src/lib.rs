use serde::{Deserialize, Serialize};

pub mod audio;

#[cfg(windows)]
pub mod npu;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Model {
    #[default]
    Calibrated,
    Original,
}

impl Model {
    pub const ALL: [Self; 2] = [Self::Calibrated, Self::Original];

    pub fn label(self) -> &'static str {
        match self {
            Self::Calibrated => "Parakeet Ultra · Calibrated INT8",
            Self::Original => "Parakeet Ultra · Original INT8",
        }
    }

    pub fn directory(self) -> &'static str {
        match self {
            Self::Calibrated => "calibrated",
            Self::Original => "original",
        }
    }
}
