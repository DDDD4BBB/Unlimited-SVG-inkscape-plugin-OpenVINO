use std::{
    ffi::{CStr, CString, c_char, c_void},
    os::windows::ffi::OsStrExt,
    path::Path,
    ptr::{self, NonNull},
};

use anyhow::{Result, bail, ensure};

use crate::{
    Control,
    assets::{HEAD_DIM, HIDDEN, LAYERS, PREFIX},
};

unsafe extern "C" {
    fn svg_native_error() -> *const c_char;
    fn svg_extension_watch_host() -> i32;
    fn svg_extension_write(bytes: *const c_char, size: usize) -> i32;
    fn svg_decoder_open(
        path: *const u16,
        device: *const c_char,
        config: *const c_char,
        out: *mut *mut c_void,
    ) -> i32;
    fn svg_decoder_close(decoder: *mut c_void);
    fn svg_decoder_seed(
        decoder: *mut c_void,
        values: *const *const u8,
        count: usize,
        bytes: usize,
    ) -> i32;
    fn svg_decoder_start(
        decoder: *mut c_void,
        hidden: *const f32,
        cos: *const f32,
        sin: *const f32,
    ) -> i32;
    fn svg_decoder_wait(decoder: *mut c_void, ms: i32, value: *mut f32, token: *mut i32) -> i32;
    fn svg_decoder_cancel(decoder: *mut c_void);
    fn svg_memory_open(out: *mut *mut c_void) -> i32;
    fn svg_memory_sample(adapter: *mut c_void, local: *mut u64, nonlocal: *mut u64) -> i32;
    fn svg_memory_close(adapter: *mut c_void);
}

fn status(code: i32) -> Result<()> {
    if code < 0 {
        // SAFETY: The shim returns a thread-local, NUL-terminated string valid until
        // the next call on this thread. Convert it to owned text before returning.
        let error = unsafe { CStr::from_ptr(svg_native_error()) }.to_string_lossy();
        bail!("{}", error.into_owned());
    }
    Ok(())
}

pub fn watch_extension_host() -> Result<()> {
    // SAFETY: The shim takes no Rust data and manages its Windows handles.
    status(unsafe { svg_extension_watch_host() })
}

pub fn write_extension_output(svg: &str) -> Result<()> {
    // SAFETY: The UTF-8 slice remains live for the call. The shim uses its explicit
    // length, writes synchronously, and stores no pointer.
    status(unsafe { svg_extension_write(svg.as_ptr().cast(), svg.len()) })
}

pub struct Decoder(NonNull<c_void>);

impl Decoder {
    pub fn open(path: &Path, device: &str, config: &Path) -> Result<Self> {
        let mut wide: Vec<_> = path.as_os_str().encode_wide().collect();
        ensure!(!wide.contains(&0), "NUL in decoder path");
        wide.push(0);
        let device = CString::new(device)?;
        let config = CString::new(
            config
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("Invalid GPU config path"))?,
        )?;
        let mut handle = ptr::null_mut();
        // SAFETY: All strings are NUL-terminated and the out pointer is writable.
        // The native function owns its intermediate resources, including on failure.
        status(unsafe {
            svg_decoder_open(wide.as_ptr(), device.as_ptr(), config.as_ptr(), &mut handle)
        })?;
        Ok(Self(
            NonNull::new(handle).ok_or_else(|| anyhow::anyhow!("No decoder returned"))?,
        ))
    }

    pub fn seed(&mut self, cache: &[Vec<u8>]) -> Result<()> {
        let bytes = 10 * PREFIX * HEAD_DIM * 2;
        ensure!(
            cache.len() == LAYERS * 2 && cache.iter().all(|v| v.len() == bytes),
            "Unexpected prefix cache size"
        );
        let pointers: Vec<_> = cache.iter().map(|v| v.as_ptr()).collect();
        // SAFETY: The decoder is live and accessible exclusively. The shim copies
        // exactly bytes from every checked slice before returning and stores no Rust pointer.
        status(unsafe {
            svg_decoder_seed(self.0.as_ptr(), pointers.as_ptr(), pointers.len(), bytes)
        })
    }

    pub fn step(
        &mut self,
        hidden: &[f32],
        cos: &[f32],
        sin: &[f32],
        control: &Control,
    ) -> Result<(u32, f32)> {
        ensure!(
            hidden.len() == HIDDEN && cos.len() == HEAD_DIM && sin.len() == HEAD_DIM,
            "Unexpected decoder step shape"
        );
        control.check()?;
        // SAFETY: Inputs are valid aligned f32 arrays of the lengths checked above.
        // The shim copies them into owned tensors before starting asynchronous inference.
        status(unsafe {
            svg_decoder_start(self.0.as_ptr(), hidden.as_ptr(), cos.as_ptr(), sin.as_ptr())
        })?;
        loop {
            if let Err(error) = control.check() {
                // SAFETY: The live request is exclusive. This cancels and drains it.
                unsafe { svg_decoder_cancel(self.0.as_ptr()) };
                return Err(error);
            }
            let (mut value, mut token) = (0.0, 0);
            // SAFETY: The request is live and the shim can write both aligned output scalars.
            let done = unsafe { svg_decoder_wait(self.0.as_ptr(), 50, &mut value, &mut token) };
            status(done)?;
            if done > 0 {
                return Ok((u32::try_from(token)?, value));
            }
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: We own this handle and release it exactly once.
        unsafe { svg_decoder_close(self.0.as_ptr()) };
    }
}

pub struct Adapter(NonNull<c_void>);

impl Adapter {
    pub fn open() -> Result<Self> {
        let mut handle = ptr::null_mut();
        // SAFETY: The out pointer is writable and receives an owned reference.
        status(unsafe { svg_memory_open(&mut handle) })?;
        Ok(Self(NonNull::new(handle).ok_or_else(|| {
            anyhow::anyhow!("No DXGI adapter returned")
        })?))
    }

    pub fn sample(&self) -> Result<(u64, u64)> {
        let (mut local, mut nonlocal) = (0, 0);
        // SAFETY: The adapter is live and both out pointers are writable.
        status(unsafe { svg_memory_sample(self.0.as_ptr(), &mut local, &mut nonlocal) })?;
        Ok((local, nonlocal))
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        // SAFETY: This drops the single owned COM reference on the sampling thread.
        unsafe { svg_memory_close(self.0.as_ptr()) };
    }
}
