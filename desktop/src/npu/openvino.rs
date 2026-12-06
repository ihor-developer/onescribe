//! Small, dynamically loaded subset of the OpenVINO 2026.5 C API.

use anyhow::{Context, Result, ensure};
use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    os::windows::ffi::OsStrExt,
    path::Path,
    ptr::{self, NonNull},
    rc::Rc,
    slice,
};

type Raw = *mut c_void;
type Destroy = unsafe extern "C" fn(Raw);
type MakeTensor = unsafe extern "C" fn(Raw, usize, *mut Raw) -> i32;

#[repr(C)]
struct Property {
    key: *const c_char,
    value: *const c_void,
}

impl Property {
    fn new(key: &CStr, value: &CStr) -> Self {
        Self {
            key: key.as_ptr(),
            value: value.as_ptr().cast(),
        }
    }
}

macro_rules! api {
    ($($name:ident: $signature:ty),+ $(,)?) => {
        struct Api {
            _library: Library,
            $($name: $signature,)+
        }

        impl Api {
            fn load(path: &Path) -> Result<Rc<Self>> {
                // Load the chosen runtime and resolve dependent DLLs beside it.
                let library = unsafe { Library::load_with_flags(
                    path, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                ) }.with_context(|| format!("Loading {}", path.display()))?;
                Ok(Rc::new(Self {
                    $($name: *unsafe { library.get(concat!(stringify!($name), "\0").as_bytes()) }
                        .with_context(|| concat!("OpenVINO 2026.5 symbol ", stringify!($name)))?,)+
                    _library: library,
                }))
            }
        }
    };
}

api! {
    ov_core_create: unsafe extern "C" fn(*mut Raw) -> i32,
    ov_core_free: Destroy,
    ov_core_compile_model_from_file_unicode_props:
        unsafe extern "C" fn(Raw, *const u16, *const c_char, usize, *const Property, *mut Raw) -> i32,
    ov_compiled_model_get_property: unsafe extern "C" fn(Raw, *const c_char, *mut *mut c_char) -> i32,
    ov_compiled_model_create_infer_request: unsafe extern "C" fn(Raw, *mut Raw) -> i32,
    ov_compiled_model_free: Destroy,
    ov_infer_request_get_input_tensor_by_index: MakeTensor,
    ov_infer_request_get_output_tensor_by_index: MakeTensor,
    ov_infer_request_infer: unsafe extern "C" fn(Raw) -> i32,
    ov_infer_request_free: Destroy,
    ov_tensor_get_element_type: unsafe extern "C" fn(Raw, *mut i32) -> i32,
    ov_tensor_get_size: unsafe extern "C" fn(Raw, *mut usize) -> i32,
    ov_tensor_data: unsafe extern "C" fn(Raw, *mut Raw) -> i32,
    ov_tensor_free: Destroy,
    ov_get_last_err_msg: unsafe extern "C" fn() -> *const c_char,
    ov_free: unsafe extern "C" fn(*const c_char),
}

impl Api {
    fn check(&self, status: i32, operation: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let detail = unsafe { self.take_string((self.ov_get_last_err_msg)()) };
        anyhow::bail!(
            "{operation} failed ({status}){}",
            detail.map_or_else(String::new, |s| format!(" — {}", s.trim()))
        );
    }

    unsafe fn take_string(&self, ptr: *const c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let value = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { (self.ov_free)(ptr) };
        Some(value)
    }

    fn handle(
        self: &Rc<Self>,
        operation: &str,
        destroy: Destroy,
        make: impl FnOnce(*mut Raw) -> i32,
    ) -> Result<Handle> {
        let mut ptr = ptr::null_mut();
        self.check(make(&mut ptr), operation)?;
        Ok(Handle {
            ptr: NonNull::new(ptr).context("OpenVINO returned a null handle")?,
            destroy,
            api: self.clone(),
        })
    }
}

struct Handle {
    ptr: NonNull<c_void>,
    destroy: Destroy,
    api: Rc<Api>,
}

impl Handle {
    fn raw(&self) -> Raw {
        self.ptr.as_ptr()
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // The API and its DLL outlive every handle through the Rc.
        unsafe { (self.destroy)(self.raw()) };
    }
}

pub(super) struct Core(Handle);

impl Core {
    pub(super) fn new(runtime: &Path) -> Result<Self> {
        let api = Api::load(&runtime.join("openvino_c.dll"))?;
        Ok(Self(api.handle(
            "Creating OpenVINO Core",
            api.ov_core_free,
            |out| unsafe { (api.ov_core_create)(out) },
        )?))
    }

    pub(super) fn compile(&self, path: &Path, cache: &Path) -> Result<Request> {
        ensure!(
            path.is_file(),
            "Model assets are missing. Run desktop/prepare_models.py for this model."
        );
        std::fs::create_dir_all(cache)?;
        let cache = CString::new(cache.to_str().context("Invalid cache path")?)?;
        let path: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let properties = [
            Property::new(c"CACHE_DIR", &cache),
            Property::new(c"PERFORMANCE_HINT", c"LATENCY"),
            Property::new(
                c"NPU_COMPILATION_MODE_PARAMS",
                c"optimization-level=1 performance-hint-override=latency",
            ),
            Property::new(c"NPU_TURBO", c"NO"),
            Property::new(c"NPU_COMPILER_DYNAMIC_QUANTIZATION", c"NO"),
        ];
        let api = &self.0.api;
        let model = api.handle(
            "Loading NPU graph",
            api.ov_compiled_model_free,
            |out| unsafe {
                (api.ov_core_compile_model_from_file_unicode_props)(
                    self.0.raw(),
                    path.as_ptr(),
                    c"NPU".as_ptr(),
                    properties.len(),
                    properties.as_ptr(),
                    out,
                )
            },
        )?;
        let mut devices = ptr::null_mut();
        api.check(
            unsafe {
                (api.ov_compiled_model_get_property)(
                    model.raw(),
                    c"EXECUTION_DEVICES".as_ptr(),
                    &mut devices,
                )
            },
            "Checking execution device",
        )?;
        let devices = unsafe { api.take_string(devices) }.unwrap_or_default();
        let devices = devices.trim_matches(['[', ']', ' ']);
        ensure!(
            !devices.is_empty()
                && devices.split(',').all(|device| {
                    let device = device.trim().trim_matches('"');
                    device == "NPU" || device.starts_with("NPU.")
                }),
            "Expected NPU execution, found {devices:?}"
        );
        let request = api.handle(
            "Creating NPU request",
            api.ov_infer_request_free,
            |out| unsafe { (api.ov_compiled_model_create_infer_request)(model.raw(), out) },
        )?;
        Ok(Request {
            request,
            _model: model,
            devices: devices.to_owned(),
        })
    }
}

pub(super) struct Request {
    request: Handle,
    _model: Handle,
    pub(super) devices: String,
}

impl Request {
    pub(super) fn infer(&mut self) -> Result<()> {
        let api = &self.request.api;
        api.check(
            unsafe { (api.ov_infer_request_infer)(self.request.raw()) },
            "Running NPU inference",
        )
    }

    pub(super) fn input<T: Element, R>(
        &mut self,
        index: usize,
        write: impl FnOnce(&mut [T]) -> R,
    ) -> Result<R> {
        let api = &self.request.api;
        let tensor = self.tensor(index, api.ov_infer_request_get_input_tensor_by_index)?;
        let (data, size) = tensor_data::<T>(&tensor)?;
        // Exclusive access to the request prevents an inference during this write.
        Ok(write(unsafe { slice::from_raw_parts_mut(data, size) }))
    }

    pub(super) fn output<T: Element, R>(
        &self,
        index: usize,
        read: impl FnOnce(&[T]) -> R,
    ) -> Result<R> {
        let api = &self.request.api;
        let tensor = self.tensor(index, api.ov_infer_request_get_output_tensor_by_index)?;
        let (data, size) = tensor_data::<T>(&tensor)?;
        Ok(read(unsafe { slice::from_raw_parts(data, size) }))
    }

    fn tensor(&self, index: usize, get: MakeTensor) -> Result<Handle> {
        let api = &self.request.api;
        api.handle("Getting NPU tensor", api.ov_tensor_free, |out| unsafe {
            get(self.request.raw(), index, out)
        })
    }
}

pub(super) trait Element {
    const TYPE: i32;
}

impl Element for f32 {
    const TYPE: i32 = 4;
}
impl Element for i32 {
    const TYPE: i32 = 9;
}

fn tensor_data<T: Element>(tensor: &Handle) -> Result<(*mut T, usize)> {
    let api = &tensor.api;
    let (mut element, mut size, mut ptr) = (0, 0, ptr::null_mut());
    unsafe {
        api.check(
            (api.ov_tensor_get_element_type)(tensor.raw(), &mut element),
            "Reading tensor type",
        )?;
        ensure!(element == T::TYPE, "Unexpected NPU tensor element type");
        api.check(
            (api.ov_tensor_get_size)(tensor.raw(), &mut size),
            "Reading tensor size",
        )?;
        api.check(
            (api.ov_tensor_data)(tensor.raw(), &mut ptr),
            "Reading tensor buffer",
        )?;
    }
    let data: *mut T = ptr.cast();
    ensure!(
        !data.is_null() && data.is_aligned(),
        "Invalid NPU tensor buffer"
    );
    ensure!(
        size <= isize::MAX as usize / size_of::<T>(),
        "Invalid NPU tensor length"
    );
    Ok((data, size))
}
