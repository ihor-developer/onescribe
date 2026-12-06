mod paste;

pub use paste::{Focus, PasteTarget};

use crate::{Event, Events, settings::Shortcut};
use anyhow::{Context, Result, ensure};
use eframe::egui;
use std::mem::size_of;
use tray_icon::{
    Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent,
    menu::{Menu, MenuEvent, MenuItem},
};
use windows::{
    Win32::{
        Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM},
        Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromWindow,
        },
        System::LibraryLoader::GetModuleHandleW,
        UI::{
            HiDpi::GetDpiForWindow,
            Input::KeyboardAndMouse::{
                GetAsyncKeyState, HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT,
                RegisterHotKey, UnregisterHotKey,
            },
            WindowsAndMessaging::*,
        },
    },
    core::w,
};

pub struct Desktop {
    hotkey: Option<HotkeyWindow>,
    tray: Option<TrayIcon>,
}

impl Desktop {
    pub fn new(events: Events, icon: &egui::IconData) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let tray = make_tray(events.clone(), icon)
            .map_err(|error| {
                warnings.push(format!("Tray unavailable: {error}"));
            })
            .ok();
        let hotkey = HotkeyWindow::new(events)
            .map_err(|error| {
                warnings.push(format!("Global shortcut unavailable: {error}"));
            })
            .ok();
        (Self { hotkey, tray }, warnings)
    }

    pub fn bind(&mut self, shortcut: &Shortcut) -> Result<()> {
        self.hotkey
            .as_mut()
            .context("Global shortcuts are unavailable")?
            .bind(shortcut)
    }

    pub fn has_tray(&self) -> bool {
        self.tray.is_some()
    }
}

fn make_tray(events: Events, icon: &egui::IconData) -> Result<TrayIcon> {
    let menu = Menu::new();
    let open = MenuItem::new("Open OneScribe", true, None);
    let quit = MenuItem::new("Quit", true, None);
    menu.append_items(&[&open, &quit])?;
    let open = open.id().clone();
    let quit = quit.id().clone();
    let menu_events = events.clone();
    MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
        if event.id == open {
            menu_events.send(Event::Open);
        } else if event.id == quit {
            menu_events.send(Event::Quit);
        }
    }));
    TrayIconEvent::set_event_handler(Some(move |event| {
        if matches!(
            event,
            TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            }
        ) {
            events.send(Event::Open);
        }
    }));
    let icon = Icon::from_rgba(icon.rgba.clone(), icon.width, icon.height)?;
    Ok(TrayIconBuilder::new()
        .with_tooltip("OneScribe")
        .with_icon(icon)
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(false)
        .build()?)
}

struct HotkeyWindow {
    window: HWND,
    state: Box<HotkeyState>,
    binding: Option<(i32, u32, HOT_KEY_MODIFIERS)>,
}

struct HotkeyState {
    events: Events,
    held: Option<i32>,
}

impl HotkeyWindow {
    fn new(events: Events) -> Result<Self> {
        let mut state = Box::new(HotkeyState { events, held: None });
        let title = w!("OneScribeHotkeyWindow");
        let window = unsafe {
            let instance = HINSTANCE(GetModuleHandleW(None)?.0);
            let class = WNDCLASSW {
                lpfnWndProc: Some(hotkey_proc),
                hInstance: instance,
                lpszClassName: title,
                ..Default::default()
            };
            if RegisterClassW(&class) == 0 {
                return Err(windows::core::Error::from_win32())
                    .context("Creating the shortcut window class");
            }
            let window = CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                title,
                title,
                WINDOW_STYLE::default(),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                Some(instance),
                None,
            )?;
            SetWindowLongPtrW(
                window,
                GWLP_USERDATA,
                (&mut *state as *mut HotkeyState) as isize,
            );
            window
        };
        Ok(Self {
            window,
            state,
            binding: None,
        })
    }

    fn bind(&mut self, shortcut: &Shortcut) -> Result<()> {
        let key =
            virtual_key(&shortcut.key).context("This key cannot be used as a global shortcut")?;
        let mut modifiers = MOD_NOREPEAT;
        if shortcut.ctrl {
            modifiers |= MOD_CONTROL;
        }
        if shortcut.alt {
            modifiers |= MOD_ALT;
        }
        if shortcut.shift {
            modifiers |= MOD_SHIFT;
        }
        if let Some((_, current_key, current_modifiers)) = self.binding
            && (current_key, current_modifiers) == (key, modifiers)
        {
            return Ok(());
        }
        ensure!(
            self.state.held.is_none(),
            "Release the current shortcut first"
        );
        let next = if matches!(self.binding, Some((1, _, _))) {
            2
        } else {
            1
        };
        unsafe {
            RegisterHotKey(Some(self.window), next, modifiers, key)
                .with_context(|| format!("{} is unavailable", shortcut.label()))?;
            if let Some((previous, _, _)) = self.binding
                && let Err(error) = UnregisterHotKey(Some(self.window), previous)
            {
                let _ = UnregisterHotKey(Some(self.window), next);
                return Err(error).context("Could not release the previous shortcut");
            }
        }
        self.binding = Some((next, key, modifiers));
        Ok(())
    }
}

impl Drop for HotkeyWindow {
    fn drop(&mut self) {
        unsafe {
            if let Some((id, _, _)) = self.binding {
                let _ = UnregisterHotKey(Some(self.window), id);
            }
            let _ = KillTimer(Some(self.window), 1);
            SetWindowLongPtrW(self.window, GWLP_USERDATA, 0);
            let _ = DestroyWindow(self.window);
        }
    }
}

unsafe extern "system" fn hotkey_proc(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // The box is installed after window creation and cleared before destruction.
    let state = unsafe { (GetWindowLongPtrW(window, GWLP_USERDATA) as *mut HotkeyState).as_mut() };
    if let Some(state) = state {
        match message {
            WM_HOTKEY => {
                let key = ((lparam.0 as u32) >> 16) as i32;
                state.held = Some(key);
                state.events.send(Event::ShortcutPressed(Focus::current()));
                // RegisterHotKey reports key-down only. Poll just that key, and only while held.
                if unsafe { SetTimer(Some(window), 1, 10, None) } == 0 {
                    state.held = None;
                    state.events.send(Event::ShortcutReleased);
                }
                return LRESULT(0);
            }
            WM_TIMER if wparam.0 == 1 => {
                if let Some(key) = state.held
                    && unsafe { GetAsyncKeyState(key) } >= 0
                {
                    state.held = None;
                    let _ = unsafe { KillTimer(Some(window), 1) };
                    state.events.send(Event::ShortcutReleased);
                }
                return LRESULT(0);
            }
            _ => {}
        }
    }
    unsafe { DefWindowProcW(window, message, wparam, lparam) }
}

fn virtual_key(name: &str) -> Option<u32> {
    if let [key] = name.as_bytes()
        && (key.is_ascii_uppercase() || key.is_ascii_digit())
    {
        return Some(u32::from(*key));
    }
    if let Some(function) = name.strip_prefix('F').and_then(|n| n.parse::<u32>().ok())
        && (1..=24).contains(&function)
    {
        return Some(0x70 + function - 1);
    }
    Some(match name {
        "Backspace" => 0x08,
        "Tab" => 0x09,
        "Enter" => 0x0d,
        "Space" => 0x20,
        "PageUp" => 0x21,
        "PageDown" => 0x22,
        "End" => 0x23,
        "Home" => 0x24,
        "Left" => 0x25,
        "Up" => 0x26,
        "Right" => 0x27,
        "Down" => 0x28,
        "Insert" => 0x2d,
        "Delete" => 0x2e,
        "Semicolon" => 0xba,
        "Equals" => 0xbb,
        "Comma" => 0xbc,
        "Minus" => 0xbd,
        "Period" => 0xbe,
        "Slash" => 0xbf,
        "Backtick" => 0xc0,
        "OpenBracket" => 0xdb,
        "Backslash" => 0xdc,
        "CloseBracket" => 0xdd,
        "Quote" => 0xde,
        _ => return None,
    })
}

pub fn indicator_position(size: egui::Vec2) -> Option<egui::Pos2> {
    unsafe {
        let window = GetForegroundWindow();
        let monitor = MonitorFromWindow(window, MONITOR_DEFAULTTOPRIMARY);
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !GetMonitorInfoW(monitor, &mut info).as_bool() {
            return None;
        }
        let dpi = GetDpiForWindow(window);
        let scale = if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 };
        let work = info.rcWork;
        Some(egui::pos2(
            (work.left + (work.right - work.left) / 2) as f32 / scale - size.x / 2.0,
            work.bottom as f32 / scale - size.y - 20.0,
        ))
    }
}
