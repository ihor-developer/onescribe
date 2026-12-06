use cpal::{
    Device,
    traits::{DeviceTrait, HostTrait},
};

#[cfg(windows)]
mod windows;

pub struct Microphone {
    pub id: String,
    pub name: String,
    pub hands_free: bool,
}

#[derive(Default)]
pub struct Microphones {
    pub inputs: Vec<Microphone>,
    automatic: Option<usize>,
}

impl Microphones {
    pub fn selected(&self, preferred: Option<&str>) -> Option<&Microphone> {
        self.selected_index(preferred)
            .map(|index| &self.inputs[index])
    }

    fn selected_index(&self, preferred: Option<&str>) -> Option<usize> {
        match preferred {
            Some(id) => self.inputs.iter().position(|mic| mic.id == id),
            None => self.automatic,
        }
    }

    pub fn scan(preferred: Option<&str>) -> (Self, Option<Device>) {
        let host = cpal::default_host();
        let default = host.default_input_device();
        let default_id = default.as_ref().and_then(device_id);
        let mut microphones = Self::default();
        let mut devices = Vec::new();
        let mut alternative = None;
        #[cfg(windows)]
        let hands_free = windows::hands_free_containers();
        for device in host.input_devices().ok().into_iter().flatten() {
            let Some(id) = device_id(&device) else {
                continue;
            };
            let description = device.description().ok();
            #[cfg(windows)]
            let (hands_free, separate) = {
                use cpal::{DeviceType, InterfaceType};

                let hands_free = hands_free.as_ref().and_then(|containers| {
                    windows::container(&id).map(|id| containers.contains(&id))
                });
                let separate = hands_free == Some(false)
                    && description.as_ref().is_some_and(|description| {
                        description.interface_type() != InterfaceType::Virtual
                            && (matches!(
                                description.device_type(),
                                DeviceType::Microphone | DeviceType::Headset
                            ) || matches!(
                                description.interface_type(),
                                InterfaceType::BuiltIn | InterfaceType::Usb
                            ))
                    });
                (hands_free == Some(true), separate)
            };
            #[cfg(not(windows))]
            let (hands_free, separate) = (false, false);
            let index = microphones.inputs.len();
            if default_id.as_ref() == Some(&id) {
                microphones.automatic = Some(index);
            }
            if separate && alternative.is_none() {
                alternative = Some(index);
            }
            microphones.inputs.push(Microphone {
                id,
                name: description.map_or_else(
                    || "Microphone".into(),
                    |description| {
                        // CPAL's WASAPI backend puts the Windows friendly name here.
                        #[cfg(windows)]
                        if let Some(name) = description.extended().first() {
                            return name.clone();
                        }
                        description.name().into()
                    },
                ),
                hands_free,
            });
            devices.push(device);
        }
        if microphones.selected(None).is_some_and(|mic| mic.hands_free) {
            microphones.automatic = alternative.or(microphones.automatic);
        }
        let device = microphones
            .selected_index(preferred)
            .map(|index| devices.swap_remove(index))
            .or(if preferred.is_none() { default } else { None });
        (microphones, device)
    }
}

fn device_id(device: &Device) -> Option<String> {
    #[cfg(windows)]
    return windows::endpoint_id(device);
    #[cfg(not(windows))]
    device.id().ok().map(|id| id.to_string())
}
