use std::{
    mem::size_of,
    thread,
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::HWND,
    System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    },
    UI::{
        Accessibility::{
            CUIAutomation8, IUIAutomation2, IUIAutomationElement, IUIAutomationTextEditPattern,
            IUIAutomationValuePattern, UIA_EditControlTypeId, UIA_TextEditPatternId,
            UIA_ValuePatternId,
        },
        Input::KeyboardAndMouse::{
            GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT,
            KEYEVENTF_KEYUP, SendInput, VIRTUAL_KEY, VK_CONTROL, VK_LWIN, VK_MENU, VK_RWIN,
            VK_SHIFT,
        },
        WindowsAndMessaging::{
            GUITHREADINFO, GetForegroundWindow, GetGUIThreadInfo, GetWindowThreadProcessId,
        },
    },
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Focus {
    window: usize,
    control: usize,
}

impl Focus {
    pub fn current() -> Option<Self> {
        unsafe {
            let window = GetForegroundWindow();
            if window.0.is_null() {
                return None;
            }
            let mut process = 0;
            let thread = GetWindowThreadProcessId(window, Some(&mut process));
            if thread == 0 || process == std::process::id() {
                return None;
            }
            let mut info = GUITHREADINFO {
                cbSize: size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            GetGUIThreadInfo(thread, &mut info).ok()?;
            if info.hwndFocus.0.is_null() || info.hwndActive != window {
                return None;
            }
            Some(Self {
                window: window.0 as usize,
                control: info.hwndFocus.0 as usize,
            })
        }
    }

    fn has_caret(self) -> bool {
        unsafe {
            let window = HWND(self.window as *mut _);
            let thread = GetWindowThreadProcessId(window, None);
            let mut info = GUITHREADINFO {
                cbSize: size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            GetGUIThreadInfo(thread, &mut info).is_ok() && !info.hwndCaret.0.is_null()
        }
    }
}

pub struct PasteTarget {
    focus: Focus,
    element: IUIAutomationElement,
    automation: IUIAutomation2,
    _apartment: Apartment,
}

impl PasteTarget {
    pub fn capture(focus: Focus) -> Option<Self> {
        if Focus::current() != Some(focus) {
            return None;
        }
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok().ok()?;
            let apartment = Apartment;
            let automation: IUIAutomation2 =
                CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER).ok()?;
            let _ = automation.SetConnectionTimeout(150);
            let _ = automation.SetTransactionTimeout(300);
            let element = automation.GetFocusedElement().ok()?;
            if !editable(&element, focus).unwrap_or_default() || Focus::current() != Some(focus) {
                return None;
            }
            Some(Self {
                focus,
                element,
                automation,
                _apartment: apartment,
            })
        }
    }

    pub fn paste(&self) -> bool {
        let deadline = Instant::now() + Duration::from_millis(180);
        while modifiers_down() {
            if Instant::now() >= deadline || Focus::current() != Some(self.focus) {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
        if Focus::current() != Some(self.focus) {
            return false;
        }
        let matches = unsafe {
            (|| -> windows::core::Result<bool> {
                let element = self.automation.GetFocusedElement()?;
                Ok(self
                    .automation
                    .CompareElements(&self.element, &element)?
                    .as_bool()
                    && editable(&element, self.focus)?)
            })()
            .unwrap_or_default()
        };
        if !matches || Focus::current() != Some(self.focus) || modifiers_down() {
            return false;
        }
        let v = VIRTUAL_KEY(u16::from(b'V'));
        let input = [
            key(VK_CONTROL, false),
            key(v, false),
            key(v, true),
            key(VK_CONTROL, true),
        ];
        let sent = unsafe { SendInput(&input, size_of::<INPUT>() as i32) };
        if sent > 0 && sent < input.len() as u32 {
            let _ = unsafe { SendInput(&input[2..], size_of::<INPUT>() as i32) };
        }
        sent == input.len() as u32
    }
}

unsafe fn editable(element: &IUIAutomationElement, focus: Focus) -> windows::core::Result<bool> {
    unsafe {
        if element.CurrentIsPassword()?.as_bool()
            || !element.CurrentIsEnabled()?.as_bool()
            || !element.CurrentHasKeyboardFocus()?.as_bool()
        {
            return Ok(false);
        }
        if let Ok(value) =
            element.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
        {
            return Ok(!value.CurrentIsReadOnly()?.as_bool());
        }
        Ok(element.CurrentControlType()? == UIA_EditControlTypeId
            || element
                .GetCurrentPatternAs::<IUIAutomationTextEditPattern>(UIA_TextEditPatternId)
                .is_ok()
            || focus.has_caret())
    }
}

struct Apartment;

impl Drop for Apartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() };
    }
}

fn modifiers_down() -> bool {
    [VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN]
        .into_iter()
        .any(|key| unsafe { GetAsyncKeyState(i32::from(key.0)) < 0 })
}

fn key(key: VIRTUAL_KEY, released: bool) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: key,
                dwFlags: if released {
                    KEYEVENTF_KEYUP
                } else {
                    KEYBD_EVENT_FLAGS(0)
                },
                ..Default::default()
            },
        },
    }
}
