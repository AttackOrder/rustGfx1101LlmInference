//! Pure-Rust dynamic bindings to AMD ROCm HIP runtime (`amdhip64_7.dll` / `amdhip64.dll`)
//! targeting gfx1101 (RDNA3 / Radeon RX 7800 XT).

#![allow(dead_code, non_camel_case_types, non_snake_case)]

use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

pub type hipError_t = c_int;
pub type hipStream_t = *mut c_void;
pub type hipEvent_t = *mut c_void;
pub type hipModule_t = *mut c_void;
pub type hipFunction_t = *mut c_void;
pub type hipGraph_t = *mut c_void;
pub type hipGraphExec_t = *mut c_void;

pub const HIP_SUCCESS: hipError_t = 0;

// hipMemcpyKind
pub const HIP_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

// hipStreamCaptureMode
pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const HIP_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

// hipHostMalloc flags
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 2;

struct HipApi {
    _lib: Library,
    hipGetErrorString: unsafe extern "C" fn(hipError_t) -> *const c_char,
    hipSetDevice: unsafe extern "C" fn(c_int) -> hipError_t,
    hipDeviceSynchronize: unsafe extern "C" fn() -> hipError_t,
    hipMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> hipError_t,
    hipMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> hipError_t,
    hipFree: unsafe extern "C" fn(*mut c_void) -> hipError_t,
    hipHostMalloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> hipError_t,
    hipHostFree: unsafe extern "C" fn(*mut c_void) -> hipError_t,
    hipMemset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> hipError_t,
    hipMemsetAsync: unsafe extern "C" fn(*mut c_void, c_int, usize, hipStream_t) -> hipError_t,
    hipMemcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> hipError_t,
    hipMemcpyAsync:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, hipStream_t) -> hipError_t,
    hipStreamCreateWithFlags: unsafe extern "C" fn(*mut hipStream_t, c_uint) -> hipError_t,
    hipStreamDestroy: unsafe extern "C" fn(hipStream_t) -> hipError_t,
    hipStreamSynchronize: unsafe extern "C" fn(hipStream_t) -> hipError_t,
    hipEventCreate: unsafe extern "C" fn(*mut hipEvent_t) -> hipError_t,
    hipEventDestroy: unsafe extern "C" fn(hipEvent_t) -> hipError_t,
    hipEventRecord: unsafe extern "C" fn(hipEvent_t, hipStream_t) -> hipError_t,
    hipEventSynchronize: unsafe extern "C" fn(hipEvent_t) -> hipError_t,
    hipEventElapsedTime: unsafe extern "C" fn(*mut f32, hipEvent_t, hipEvent_t) -> hipError_t,
    hipModuleLoadData: unsafe extern "C" fn(*mut hipModule_t, *const c_void) -> hipError_t,
    hipModuleUnload: unsafe extern "C" fn(hipModule_t) -> hipError_t,
    hipModuleGetFunction:
        unsafe extern "C" fn(*mut hipFunction_t, hipModule_t, *const c_char) -> hipError_t,
    hipModuleLaunchKernel: unsafe extern "C" fn(
        hipFunction_t,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        hipStream_t,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> hipError_t,
    hipStreamBeginCapture: unsafe extern "C" fn(hipStream_t, c_int) -> hipError_t,
    hipStreamEndCapture: unsafe extern "C" fn(hipStream_t, *mut hipGraph_t) -> hipError_t,
    hipGraphInstantiate: unsafe extern "C" fn(
        *mut hipGraphExec_t,
        hipGraph_t,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> hipError_t,
    hipGraphLaunch: unsafe extern "C" fn(hipGraphExec_t, hipStream_t) -> hipError_t,
    hipGraphExecDestroy: unsafe extern "C" fn(hipGraphExec_t) -> hipError_t,
    hipGraphDestroy: unsafe extern "C" fn(hipGraph_t) -> hipError_t,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

impl HipApi {
    fn load() -> Result<Self, String> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(hip_path) = std::env::var("HIP_PATH") {
            let bin = PathBuf::from(&hip_path).join("bin");
            candidates.push(bin.join("amdhip64_7.dll"));
            candidates.push(bin.join("amdhip64_6.dll"));
            candidates.push(bin.join("amdhip64.dll"));
        }
        candidates.push(PathBuf::from(r"C:\Program Files\AMD\ROCm\7.2\bin\amdhip64_7.dll"));
        candidates.push(PathBuf::from("amdhip64_7.dll"));
        candidates.push(PathBuf::from("amdhip64_6.dll"));
        candidates.push(PathBuf::from("amdhip64.dll"));

        let mut last_err = String::new();
        let lib = candidates
            .into_iter()
            .find_map(|p| unsafe {
                match Library::new(&p) {
                    Ok(l) => Some(l),
                    Err(e) => {
                        last_err = format!("{}: {}", p.display(), e);
                        None
                    }
                }
            })
            .ok_or_else(|| format!("Failed to load AMD HIP runtime DLL (last error: {last_err})"))?;

        macro_rules! sym {
            ($name:ident) => {{
                let s: Symbol<_> = unsafe {
                    lib.get(concat!(stringify!($name), "\0").as_bytes())
                        .map_err(|e| format!("Missing HIP symbol {}: {e}", stringify!($name)))?
                };
                *s
            }};
        }

        Ok(Self {
            hipGetErrorString: sym!(hipGetErrorString),
            hipSetDevice: sym!(hipSetDevice),
            hipDeviceSynchronize: sym!(hipDeviceSynchronize),
            hipMemGetInfo: sym!(hipMemGetInfo),
            hipMalloc: sym!(hipMalloc),
            hipFree: sym!(hipFree),
            hipHostMalloc: sym!(hipHostMalloc),
            hipHostFree: sym!(hipHostFree),
            hipMemset: sym!(hipMemset),
            hipMemsetAsync: sym!(hipMemsetAsync),
            hipMemcpy: sym!(hipMemcpy),
            hipMemcpyAsync: sym!(hipMemcpyAsync),
            hipStreamCreateWithFlags: sym!(hipStreamCreateWithFlags),
            hipStreamDestroy: sym!(hipStreamDestroy),
            hipStreamSynchronize: sym!(hipStreamSynchronize),
            hipEventCreate: sym!(hipEventCreate),
            hipEventDestroy: sym!(hipEventDestroy),
            hipEventRecord: sym!(hipEventRecord),
            hipEventSynchronize: sym!(hipEventSynchronize),
            hipEventElapsedTime: sym!(hipEventElapsedTime),
            hipModuleLoadData: sym!(hipModuleLoadData),
            hipModuleUnload: sym!(hipModuleUnload),
            hipModuleGetFunction: sym!(hipModuleGetFunction),
            hipModuleLaunchKernel: sym!(hipModuleLaunchKernel),
            hipStreamBeginCapture: sym!(hipStreamBeginCapture),
            hipStreamEndCapture: sym!(hipStreamEndCapture),
            hipGraphInstantiate: sym!(hipGraphInstantiate),
            hipGraphLaunch: sym!(hipGraphLaunch),
            hipGraphExecDestroy: sym!(hipGraphExecDestroy),
            hipGraphDestroy: sym!(hipGraphDestroy),
            _lib: lib,
        })
    }

    fn check(&self, err: hipError_t, ctx: &str) -> Result<(), String> {
        if err == HIP_SUCCESS {
            return Ok(());
        }
        let msg = unsafe {
            let p = (self.hipGetErrorString)(err);
            if p.is_null() {
                format!("error code {err}")
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(format!("HIP error in {ctx}: {msg} ({err})"))
    }
}

/// Owned GPU context with loaded gfx1101 HSACO module and dedicated compute stream.
pub struct HipContext {
    api: Arc<HipApi>,
    module: hipModule_t,
    stream: hipStream_t,
    kernels: HashMap<&'static str, hipFunction_t>,
}

unsafe impl Send for HipContext {}
unsafe impl Sync for HipContext {}

impl HipContext {
    pub fn new(device_id: i32, hsaco_bytes: &[u8]) -> Result<Self, String> {
        let api = Arc::new(HipApi::load()?);
        api.check(unsafe { (api.hipSetDevice)(device_id) }, "hipSetDevice")?;

        let mut stream: hipStream_t = ptr::null_mut();
        // hipStreamNonBlocking = 1
        api.check(
            unsafe { (api.hipStreamCreateWithFlags)(&mut stream, 1) },
            "hipStreamCreateWithFlags",
        )?;

        let mut module: hipModule_t = ptr::null_mut();
        api.check(
            unsafe { (api.hipModuleLoadData)(&mut module, hsaco_bytes.as_ptr() as *const c_void) },
            "hipModuleLoadData",
        )?;

        Ok(Self {
            api,
            module,
            stream,
            kernels: HashMap::new(),
        })
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        self.api.check(
            unsafe { (self.api.hipMemGetInfo)(&mut free, &mut total) },
            "hipMemGetInfo",
        )?;
        Ok((free, total))
    }

    pub fn register_kernel(&mut self, name: &'static str) -> Result<hipFunction_t, String> {
        if let Some(&f) = self.kernels.get(name) {
            return Ok(f);
        }
        let cstr = CString::new(name).unwrap();
        let mut func: hipFunction_t = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hipModuleGetFunction)(&mut func, self.module, cstr.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        )?;
        self.kernels.insert(name, func);
        Ok(func)
    }

    #[inline]
    pub fn kernel(&self, name: &str) -> hipFunction_t {
        *self
            .kernels
            .get(name)
            .unwrap_or_else(|| panic!("Unregistered kernel: {name}"))
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr_out: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hipMalloc)(&mut ptr_out, alloc_bytes) },
            &format!("hipMalloc({alloc_bytes} B)"),
        )?;
        Ok(DeviceBuf {
            api: self.api.clone(),
            ptr: ptr_out,
            bytes: alloc_bytes,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<DeviceBuf, String> {
        let buf = self.alloc(bytes)?;
        self.memset(&buf, 0)?;
        Ok(buf)
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr_out: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hipHostMalloc)(&mut ptr_out, alloc_bytes, HIP_HOST_MALLOC_DEFAULT) },
            &format!("hipHostMalloc({alloc_bytes} B)"),
        )?;
        Ok(PinnedBuf {
            api: self.api.clone(),
            ptr: ptr_out,
            bytes: alloc_bytes,
        })
    }

    pub fn memset(&self, buf: &DeviceBuf, val: i32) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hipMemsetAsync)(buf.ptr, val, buf.bytes, self.stream) },
            "hipMemsetAsync",
        )
    }

    pub fn upload<T>(&self, dst: &DeviceBuf, src: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src);
        assert!(bytes <= dst.bytes, "upload overflow: {} > {}", bytes, dst.bytes);
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hipMemcpy)(
                    dst.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "hipMemcpy H2D",
        )
    }

    pub fn upload_async<T>(&self, dst: &DeviceBuf, src: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src);
        assert!(bytes <= dst.bytes, "upload_async overflow: {} > {}", bytes, dst.bytes);
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hipMemcpyAsync)(
                    dst.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                )
            },
            "hipMemcpyAsync H2D",
        )
    }

    pub fn upload_at<T>(&self, dst: &DeviceBuf, byte_offset: usize, src: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src);
        assert!(byte_offset + bytes <= dst.bytes);
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hipMemcpy)(
                    (dst.ptr as *mut u8).add(byte_offset) as *mut c_void,
                    src.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "hipMemcpy H2D offset",
        )
    }

    pub fn download<T>(&self, dst: &mut [T], src: &DeviceBuf) -> Result<(), String> {
        let bytes = std::mem::size_of_val(dst);
        assert!(bytes <= src.bytes);
        if bytes == 0 {
            return Ok(());
        }
        self.sync()?;
        self.api.check(
            unsafe {
                (self.api.hipMemcpy)(
                    dst.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "hipMemcpy D2H",
        )
    }

    pub fn download_async<T>(&self, dst: &mut [T], src: &DeviceBuf) -> Result<(), String> {
        let bytes = std::mem::size_of_val(dst);
        assert!(bytes <= src.bytes);
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hipMemcpyAsync)(
                    dst.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    self.stream,
                )
            },
            "hipMemcpyAsync D2H",
        )
    }

    pub fn copy_d2d(&self, dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hipMemcpyAsync)(
                    dst,
                    src,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    self.stream,
                )
            },
            "hipMemcpyAsync D2D",
        )
    }

    #[inline]
    pub fn launch(
        &self,
        func: hipFunction_t,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.api.check(
            unsafe {
                (self.api.hipModuleLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_bytes,
                    self.stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "hipModuleLaunchKernel",
        )
    }

    pub fn sync(&self) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hipStreamSynchronize)(self.stream) },
            "hipStreamSynchronize",
        )
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hipStreamBeginCapture)(self.stream, HIP_STREAM_CAPTURE_MODE_RELAXED) },
            "hipStreamBeginCapture",
        )
    }

    pub fn end_capture(&self) -> Result<HipGraphExec, String> {
        let mut graph: hipGraph_t = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hipStreamEndCapture)(self.stream, &mut graph) },
            "hipStreamEndCapture",
        )?;
        let mut exec: hipGraphExec_t = ptr::null_mut();
        let res = self.api.check(
            unsafe {
                (self.api.hipGraphInstantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0)
            },
            "hipGraphInstantiate",
        );
        unsafe { (self.api.hipGraphDestroy)(graph) };
        res?;
        Ok(HipGraphExec {
            api: self.api.clone(),
            exec,
        })
    }

    pub fn launch_graph(&self, g: &HipGraphExec) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hipGraphLaunch)(g.exec, self.stream) },
            "hipGraphLaunch",
        )
    }

    pub fn stream(&self) -> hipStream_t {
        self.stream
    }
}

impl Drop for HipContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.hipStreamSynchronize)(self.stream);
            let _ = (self.api.hipModuleUnload)(self.module);
            let _ = (self.api.hipStreamDestroy)(self.stream);
        }
    }
}

pub struct DeviceBuf {
    api: Arc<HipApi>,
    ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn ptr_at(&self, byte_offset: usize) -> *mut c_void {
        unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.hipFree)(self.ptr);
            }
        }
    }
}

pub struct PinnedBuf {
    api: Arc<HipApi>,
    ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    #[inline]
    pub fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, len) }
    }

    #[inline]
    pub fn as_mut_slice<T>(&mut self, len: usize) -> &mut [T] {
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, len) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.hipHostFree)(self.ptr);
            }
        }
    }
}

pub struct HipGraphExec {
    api: Arc<HipApi>,
    exec: hipGraphExec_t,
}

unsafe impl Send for HipGraphExec {}
unsafe impl Sync for HipGraphExec {}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.api.hipGraphExecDestroy)(self.exec);
            }
        }
    }
}

/// Convenience helper for passing kernel args without boilerplate.
#[inline]
pub fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}
