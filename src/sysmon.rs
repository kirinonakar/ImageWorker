//! Lightweight Windows status sampling for the GUI toolbar.
use libloading::Library;
use std::{ffi::c_void, ptr::null_mut};

#[derive(Clone, Copy, PartialEq)]
pub struct Status {
    pub cpu: f32,
    pub mem: f32,
    pub gpu: f32,
    pub vram: f32,
    pub temp: f32,
}

impl Default for Status {
    fn default() -> Self {
        Self::empty()
    }
}

impl Status {
    pub const fn empty() -> Self {
        Self {
            cpu: f32::NAN,
            mem: f32::NAN,
            gpu: f32::NAN,
            vram: f32::NAN,
            temp: f32::NAN,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FileTime {
    low: u32,
    high: u32,
}

impl FileTime {
    fn ticks(self) -> u64 {
        ((self.high as u64) << 32) | self.low as u64
    }
}

#[repr(C)]
#[derive(Default)]
struct MemoryStatusEx {
    len: u32,
    load: u32,
    total: u64,
    avail: u64,
    total_page: u64,
    avail_page: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
}

fn host_memory_status() -> Option<MemoryStatusEx> {
    let mut mem = MemoryStatusEx {
        len: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem)
}

/// Reclaimable physical memory and remaining process commit, in bytes.
pub fn available_host_memory() -> Option<(u64, u64)> {
    host_memory_status().map(|mem| (mem.avail, mem.avail_page))
}

type NvmlInit = unsafe extern "C" fn() -> i32;
type NvmlHandleByIndex = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
type NvmlUtil = unsafe extern "C" fn(*mut c_void, *mut Utilization) -> i32;
type NvmlMem = unsafe extern "C" fn(*mut c_void, *mut NvMemory) -> i32;
type NvmlTemp = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: u32,
    memory: u32,
}

#[repr(C)]
#[derive(Default)]
struct NvMemory {
    total: u64,
    free: u64,
    used: u64,
}

struct Nvml {
    shutdown: NvmlInit,
    _lib: Library,
    handle: *mut c_void,
    utilization: NvmlUtil,
    memory: NvmlMem,
    temperature: NvmlTemp,
}

impl Nvml {
    fn new() -> Option<Self> {
        unsafe {
            let lib = Library::new("nvml.dll")
                .or_else(|_| Library::new(r"C:\Windows\System32\nvml.dll"))
                .ok()?;
            let init: NvmlInit = *lib.get(b"nvmlInit_v2\0").ok()?;
            let shutdown: NvmlInit = *lib.get(b"nvmlShutdown\0").ok()?;
            let by_index: NvmlHandleByIndex = *lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let utilization: NvmlUtil = *lib.get(b"nvmlDeviceGetUtilizationRates\0").ok()?;
            let memory: NvmlMem = *lib.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
            let temperature: NvmlTemp = *lib.get(b"nvmlDeviceGetTemperature\0").ok()?;
            if init() != 0 {
                return None;
            }
            let mut handle = null_mut();
            if by_index(0, &mut handle) != 0 || handle.is_null() {
                shutdown();
                return None;
            }
            Some(Self {
                _lib: lib,
                shutdown,
                handle,
                utilization,
                memory,
                temperature,
            })
        }
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        unsafe { (self.shutdown)(); }
    }
}

pub(crate) fn available_vram() -> Option<u64> {
    let gpu = Nvml::new()?;
    let mut mem = NvMemory::default();
    (unsafe { (gpu.memory)(gpu.handle, &mut mem) } == 0).then_some(mem.free)
}

pub struct Monitor {
    nvml: Option<Nvml>,
    times: Option<(u64, u64)>,
}

impl Default for Monitor {
    fn default() -> Self {
        Self::new()
    }
}

impl Monitor {
    pub fn new() -> Self {
        Self {
            nvml: Nvml::new(),
            times: None,
        }
    }
    pub fn sample(&mut self) -> Status {
        let mut s = Status::empty();
        unsafe {
            if let Some(mem) = host_memory_status().filter(|m| m.total > 0) {
                s.mem =
                    (mem.total.saturating_sub(mem.avail) as f64 / mem.total as f64 * 100.) as f32;
            }
            let (mut idle, mut kernel, mut user) = (
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
            );
            if GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0 {
                let (total, idle) = (kernel.ticks() + user.ticks(), idle.ticks());
                if let Some((prev_total, prev_idle)) = self.times {
                    let dt = total.saturating_sub(prev_total);
                    let di = idle.saturating_sub(prev_idle);
                    if dt > 0 {
                        s.cpu =
                            ((dt.saturating_sub(di)) as f64 / dt as f64 * 100.).clamp(0., 100.) as f32;
                    }
                }
                self.times = Some((total, idle));
            }
        }
        if let Some(n) = &self.nvml {
            unsafe {
                let mut u = Utilization::default();
                if (n.utilization)(n.handle, &mut u) == 0 {
                    s.gpu = u.gpu as f32;
                }
                let mut m = NvMemory::default();
                if (n.memory)(n.handle, &mut m) == 0 && m.total > 0 {
                    s.vram = (m.used as f64 / m.total as f64 * 100.) as f32;
                }
                let mut t = 0u32;
                if (n.temperature)(n.handle, 0, &mut t) == 0 {
                    s.temp = t as f32;
                }
            }
        }
        s
    }
}
