use cpal::{Device, platform::DeviceInner};
use windows::{
    Win32::{
        Devices::{
            DeviceAndDriverInstallation::{
                CM_GETIDLIST_FILTER_PRESENT, CM_GETIDLIST_FILTER_SERVICE, CM_Get_DevNode_PropertyW,
                CM_Get_Device_ID_List_SizeW, CM_Get_Device_ID_ListW, CM_LOCATE_DEVNODE_NORMAL,
                CM_Locate_DevNodeW, CR_SUCCESS,
            },
            Properties::{DEVPKEY_Device_ContainerId, DEVPROP_TYPE_GUID, DEVPROPTYPE},
        },
        System::Com::CoTaskMemFree,
    },
    core::{GUID, PCWSTR, w},
};

pub(super) fn endpoint_id(device: &Device) -> Option<String> {
    let DeviceInner::Wasapi(device) = device.as_inner();
    // CPAL 0.17's Device::id does not free the string returned by GetId.
    unsafe {
        let id = device.immdevice().GetId().ok()?;
        let result = id.to_string().ok();
        CoTaskMemFree(Some(id.0.cast()));
        result
    }
}

pub(super) fn hands_free_containers() -> Option<Vec<GUID>> {
    // The Windows Bluetooth Hands-Free driver and its capture endpoints share
    // a PnP container, including when an audio controller handles the stream.
    let service = w!("BthHFEnum");
    let flags = CM_GETIDLIST_FILTER_SERVICE | CM_GETIDLIST_FILTER_PRESENT;
    let mut size = 0;
    unsafe {
        if CM_Get_Device_ID_List_SizeW(&mut size, service, flags) != CR_SUCCESS {
            return None;
        }
        let mut ids = vec![0; size as usize];
        if CM_Get_Device_ID_ListW(service, &mut ids, flags) != CR_SUCCESS {
            return None;
        }
        Some(
            ids.split_inclusive(|&unit| unit == 0)
                .take_while(|id| id.len() > 1)
                .filter_map(device_container)
                .collect(),
        )
    }
}

pub(super) fn container(endpoint_id: &str) -> Option<GUID> {
    // MMDevice endpoints are represented by SWD\MMDEVAPI devnodes.
    let id: Vec<u16> = format!(r"SWD\MMDEVAPI\{endpoint_id}")
        .encode_utf16()
        .chain([0])
        .collect();
    device_container(&id)
}

fn device_container(id: &[u16]) -> Option<GUID> {
    if id.last() != Some(&0) {
        return None;
    }
    let mut device = 0;
    let mut container = GUID::zeroed();
    let mut property_type = DEVPROPTYPE::default();
    let mut size = size_of::<GUID>() as u32;
    unsafe {
        if CM_Locate_DevNodeW(&mut device, PCWSTR(id.as_ptr()), CM_LOCATE_DEVNODE_NORMAL)
            != CR_SUCCESS
            || CM_Get_DevNode_PropertyW(
                device,
                &DEVPKEY_Device_ContainerId,
                &mut property_type,
                Some((&mut container as *mut GUID).cast()),
                &mut size,
                0,
            ) != CR_SUCCESS
            || property_type != DEVPROP_TYPE_GUID
        {
            return None;
        }
    }
    Some(container)
}
