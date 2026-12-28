//! Optional cuDNN x4 inference. Keep the DLL and all CUDA calls on the worker
//! thread. A bounded handoff overlaps CPU Lanczos/pipe writes with inference.
use crate::video_resize::VideoResize;
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::{
    ffi::c_void,
    io::{Read, Write},
    path::Path,
    sync::mpsc,
    thread,
};

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(*const u8, usize, i32, i32, i32) -> Handle;
type Run = unsafe extern "C" fn(Handle, *const u8, *mut u8, i32) -> i32;
type Free = unsafe extern "C" fn(Handle);
pub(super) struct Model {
    handle: Handle,
    run: Run,
    free: Free,
    _lib: Library,
    batch: usize,
    stride: usize,
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { (self.free)(self.handle) }
    }
}

fn batch_size(pixels: usize, free: u64, requested: Option<usize>) -> usize {
    // Two full-resolution FP16 feature maps, RRDB scratch, workspace and
    // headroom for the driver, desktop, decoder and encoder.
    let budget = free.saturating_sub((free / 5).max(2 << 30));
    let limit = (budget / 5120).min(2_097_151) as usize / pixels;
    let auto = match pixels {
        0..=32768 => 4,
        32769..=65536 => 2,
        _ => 1,
    };
    requested.unwrap_or(auto).clamp(1, 4).min(limit)
}

impl Model {
    pub(super) fn load(path: &Path, w: u32, h: u32, free: u64) -> Result<Self> {
        let pixels = w as usize * h as usize;
        let requested = std::env::var("IW_ESRGAN_BATCH")
            .ok()
            .and_then(|s| s.parse().ok());
        let batch = batch_size(pixels, free, requested);
        ensure!(batch > 0, "Insufficient cuDNN workspace");
        ensure!(
            path.metadata()?.len() <= 80 << 20,
            "Unsupported weight size"
        );
        let lib = unsafe { Library::new(std::env::current_exe()?.with_file_name("iw-sr.dll"))? };
        let bytes = std::fs::read(path)?;
        unsafe {
            let create = *lib.get::<Create>(b"sr_create\0")?;
            let run = *lib.get::<Run>(b"sr_run\0")?;
            let free = *lib.get::<Free>(b"sr_free\0")?;
            let handle = create(
                bytes.as_ptr(),
                bytes.len(),
                w as i32,
                h as i32,
                batch as i32,
            );
            ensure!(!handle.is_null(), "cuDNN model unavailable");
            eprintln!("video cuDNN FP16 batch {batch}");
            Ok(Self {
                handle,
                run,
                free,
                _lib: lib,
                batch,
                stride: pixels * 3,
            })
        }
    }

    // Return any unprocessed input to replay on the original backend.
    pub(super) fn stream(
        &self,
        input: &mut impl Read,
        mut resize: Option<VideoResize>,
    ) -> Result<(u64, Vec<u8>)> {
        let stride = self.stride;
        thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(0);
            let writer = scope.spawn(move || -> Result<u64> {
                let mut output = std::io::stdout().lock();
                let mut count = 0;
                for batch in rx {
                    for frame in batch.chunks_exact(stride * 16) {
                        if let Some(plan) = resize.as_mut() {
                            output.write_all(plan.resize(frame)?.as_raw())?;
                        } else {
                            output.write_all(frame)?;
                        }
                        output.flush()?;
                        count += 1;
                        eprintln!("frame {count}");
                    }
                }
                Ok(count)
            });
            let mut raw = vec![0; self.batch * stride];
            loop {
                let n = read_batch(input, &mut raw, stride)?;
                if n == 0 {
                    raw.clear();
                    break;
                }
                let mut out = vec![0; n * stride * 16];
                // The native model validates x4 RGB shapes before creation.
                if unsafe { (self.run)(self.handle, raw.as_ptr(), out.as_mut_ptr(), n as i32) } == 0
                {
                    raw.truncate(n * stride);
                    break;
                }
                if tx.send(out).is_err() {
                    break;
                }
            }
            drop(tx);
            let count = writer
                .join()
                .map_err(|_| anyhow::anyhow!("Video writer panicked"))??;
            Ok((count, raw))
        })
    }
}

fn read_batch(input: &mut impl Read, raw: &mut [u8], stride: usize) -> Result<usize> {
    let mut count = 0;
    for frame in raw.chunks_exact_mut(stride) {
        if input.read(&mut frame[..1])? == 0 {
            break;
        }
        input
            .read_exact(&mut frame[1..])
            .context("Incomplete RGB video frame")?;
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batches_bound_memory_and_preserve_tail() -> Result<()> {
        assert_eq!(batch_size(160 * 90, 28 << 30, None), 4);
        assert_eq!(batch_size(640 * 360, 28 << 30, None), 1);
        assert_eq!(batch_size(1920 * 1080, 28 << 30, Some(4)), 1);
        assert_eq!(batch_size(1920 * 1080, 8 << 30, None), 0);
        let mut buf = [0; 12];
        let mut data = &[1, 2, 3, 4, 5, 6][..];
        assert_eq!(read_batch(&mut data, &mut buf, 3)?, 2);
        assert_eq!(&buf[..6], &[1, 2, 3, 4, 5, 6]);
        assert_eq!(read_batch(&mut data, &mut buf, 3)?, 0);
        assert!(read_batch(&mut &[1, 2][..], &mut buf, 3).is_err());
        Ok(())
    }
}
