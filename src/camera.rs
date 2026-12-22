use anyhow::{Context, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};
use v4l::buffer::Type;
use v4l::control::{Control, Value};
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, Format, FourCC, Fraction};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// V4L2 camera class control IDs (from linux/v4l2-controls.h)
const V4L2_CID_EXPOSURE_AUTO: u32 = 0x009a_0901;
const V4L2_CID_EXPOSURE_ABSOLUTE: u32 = 0x009a_0902;
const V4L2_CID_EXPOSURE_AUTO_PRIORITY: u32 = 0x009a_0903;

/// Decoded RGB8 frame (width * height * 3 bytes), already mirrored if configured.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub captured_at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PixelFormat {
    Yuyv,
    Mjpg,
}

/// Low-latency V4L2 camera reader.
///
/// A dedicated background thread continuously drains V4L2 buffers and overwrites
/// a single latest-frame slot so the vision thread never processes stale queued frames.
pub struct CameraCapture {
    latest: Arc<(Mutex<Option<Frame>>, Condvar)>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CameraCapture {
    pub fn start(
        device_path: &Path,
        req_width: u32,
        req_height: u32,
        req_fps: u32,
        mirror: bool,
        manual_exposure: Option<i64>,
    ) -> Result<Self> {
        let dev = Device::with_path(device_path)
            .with_context(|| format!("Failed to open V4L2 device {}", device_path.display()))?;

        // Prefer YUYV at low resolution (zero JPEG decode overhead), fallback to MJPG.
        let (actual_fmt, pix_fmt) = configure_format(&dev, req_width, req_height)?;
        let actual_fps = configure_fps_and_exposure(&dev, req_fps, manual_exposure);

        info!(
            device = %device_path.display(),
            width = actual_fmt.width,
            height = actual_fmt.height,
            format = ?pix_fmt,
            fps = actual_fps,
            mirror,
            "V4L2 camera initialized"
        );

        let latest: Arc<(Mutex<Option<Frame>>, Condvar)> = Arc::new((Mutex::new(None), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let latest_bg = Arc::clone(&latest);
        let stop_bg = Arc::clone(&stop);
        let width = actual_fmt.width;
        let height = actual_fmt.height;

        let handle = thread::Builder::new()
            .name("v4l2-capture".into())
            .spawn(move || {
                if let Err(err) = run_capture_loop(dev, width, height, pix_fmt, mirror, latest_bg, stop_bg) {
                    warn!("V4L2 capture loop exited with error: {err:#}");
                }
            })
            .context("Failed to spawn V4L2 capture thread")?;

        Ok(Self {
            latest,
            stop,
            handle: Some(handle),
        })
    }

    /// Blocks until a fresh frame is available (up to `timeout`), always returning
    /// the most recent captured frame and discarding any older ones.
    pub fn next_latest_frame(&self, timeout: Duration) -> Option<Frame> {
        let (lock, cvar) = &*self.latest;
        let mut guard = lock.lock().ok()?;
        if guard.is_none() {
            let (g, _) = cvar.wait_timeout(guard, timeout).ok()?;
            guard = g;
        }
        guard.take()
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn configure_format(dev: &Device, req_width: u32, req_height: u32) -> Result<(Format, PixelFormat)> {
    // Try YUYV first (no JPEG decompression overhead at 640x480)
    let yuyv_req = Format::new(req_width, req_height, FourCC::new(b"YUYV"));
    if let Ok(fmt) = dev.set_format(&yuyv_req)
        && fmt.fourcc == FourCC::new(b"YUYV")
        && fmt.width <= req_width.max(640)
        && fmt.height <= req_height.max(480)
    {
        return Ok((fmt, PixelFormat::Yuyv));
    }

    // Fallback to MJPG
    let mjpg_req = Format::new(req_width, req_height, FourCC::new(b"MJPG"));
    let fmt = dev
        .set_format(&mjpg_req)
        .context("Failed to set V4L2 capture format (tried YUYV and MJPG)")?;
    if fmt.fourcc == FourCC::new(b"MJPG") {
        Ok((fmt, PixelFormat::Mjpg))
    } else if fmt.fourcc == FourCC::new(b"YUYV") {
        Ok((fmt, PixelFormat::Yuyv))
    } else {
        anyhow::bail!("Unsupported V4L2 pixel format returned by camera: {}", fmt.fourcc)
    }
}

fn configure_fps_and_exposure(dev: &Device, req_fps: u32, manual_exposure: Option<i64>) -> u32 {
    // 1. Set explicit frame interval (1 / req_fps)
    let mut actual_fps = req_fps;
    if let Ok(mut params) = dev.params() {
        params.interval = Fraction::new(1, req_fps);
        match dev.set_params(&params) {
            Ok(applied) => {
                if applied.interval.numerator > 0 {
                    actual_fps = applied.interval.denominator / applied.interval.numerator;
                }
            }
            Err(e) => debug!("Could not set V4L2 frame interval: {e}"),
        }
    }

    // 2. Disable dynamic framerate / exposure_auto_priority if supported by the webcam
    //    so low light does not drop FPS and cause motion blur.
    match dev.set_control(Control {
        id: V4L2_CID_EXPOSURE_AUTO_PRIORITY,
        value: Value::Boolean(false),
    }) {
        Ok(()) => info!("Disabled V4L2 exposure_auto_priority to lock FPS in low light"),
        Err(_) => {
            // Some drivers expose this control as integer 0 instead of boolean.
            if dev
                .set_control(Control {
                    id: V4L2_CID_EXPOSURE_AUTO_PRIORITY,
                    value: Value::Integer(0),
                })
                .is_ok()
            {
                info!("Disabled V4L2 exposure_auto_priority (int=0) to lock FPS in low light");
            } else {
                debug!("Camera does not expose exposure_auto_priority; using fixed frame interval");
            }
        }
    }

    // 3. Optional manual exposure lock for dark environments
    if let Some(exp_val) = manual_exposure {
        // V4L2_EXPOSURE_MANUAL = 1
        if let Err(e) = dev.set_control(Control {
            id: V4L2_CID_EXPOSURE_AUTO,
            value: Value::Integer(1),
        }) {
            warn!("Could not switch auto_exposure to manual: {e}");
        } else if let Err(e) = dev.set_control(Control {
            id: V4L2_CID_EXPOSURE_ABSOLUTE,
            value: Value::Integer(exp_val),
        }) {
            warn!("Could not set exposure_time_absolute={exp_val}: {e}");
        } else {
            info!(exposure_time_absolute = exp_val, "Locked manual camera exposure");
        }
    }

    actual_fps
}

fn run_capture_loop(
    dev: Device,
    width: u32,
    height: u32,
    pix_fmt: PixelFormat,
    mirror: bool,
    latest: Arc<(Mutex<Option<Frame>>, Condvar)>,
    stop: Arc<AtomicBool>,
) -> Result<()> {
    // 2 mmap buffers is the minimum needed by V4L2 drivers for continuous streaming
    // while keeping kernel queue depth as shallow as possible; we immediately drain
    // and overwrite the single `latest` slot.
    let mut stream = Stream::with_buffers(&dev, Type::VideoCapture, 2)
        .context("Failed to start V4L2 mmap stream")?;

    let expected_rgb_len = (width as usize) * (height as usize) * 3;
    let mut scratch_rgb = vec![0u8; expected_rgb_len];

    while !stop.load(Ordering::Relaxed) {
        let (buf, _meta) = match stream.next() {
            Ok(v) => v,
            Err(e) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                warn!("V4L2 frame grab error: {e}");
                continue;
            }
        };
        let captured_at = Instant::now();

        let decoded_ok = match pix_fmt {
            PixelFormat::Yuyv => {
                yuyv_to_rgb(buf, &mut scratch_rgb, width as usize, height as usize, mirror)
            }
            PixelFormat::Mjpg => {
                mjpg_to_rgb(buf, &mut scratch_rgb, width as usize, height as usize, mirror)
            }
        };

        if !decoded_ok {
            continue;
        }

        let frame = Frame {
            width,
            height,
            rgb: scratch_rgb.clone(),
            captured_at,
        };

        let (lock, cvar) = &*latest;
        if let Ok(mut guard) = lock.lock() {
            // Overwrite any unconsumed frame so the consumer always gets the freshest frame.
            *guard = Some(frame);
            cvar.notify_one();
        }
    }

    Ok(())
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Fast integer BT.601 YUYV 4:2:2 -> RGB8 conversion with optional horizontal mirror.
fn yuyv_to_rgb(src: &[u8], dst: &mut [u8], width: usize, height: usize, mirror: bool) -> bool {
    let expected_yuyv = width * height * 2;
    if src.len() < expected_yuyv || dst.len() < width * height * 3 {
        return false;
    }

    for y in 0..height {
        let row_src = &src[y * width * 2..(y + 1) * width * 2];
        let row_dst = &mut dst[y * width * 3..(y + 1) * width * 3];

        for pair in 0..(width / 2) {
            let si = pair * 4;
            let y0 = row_src[si] as i32;
            let u = row_src[si + 1] as i32 - 128;
            let y1 = row_src[si + 2] as i32;
            let v = row_src[si + 3] as i32 - 128;

            let c0 = (y0 - 16).max(0) * 298;
            let c1 = (y1 - 16).max(0) * 298;

            let r_add = 409 * v + 128;
            let g_add = -100 * u - 208 * v + 128;
            let b_add = 516 * u + 128;

            let r0 = clamp_u8((c0 + r_add) >> 8);
            let g0 = clamp_u8((c0 + g_add) >> 8);
            let b0 = clamp_u8((c0 + b_add) >> 8);

            let r1 = clamp_u8((c1 + r_add) >> 8);
            let g1 = clamp_u8((c1 + g_add) >> 8);
            let b1 = clamp_u8((c1 + b_add) >> 8);

            let x0 = pair * 2;
            let x1 = x0 + 1;
            let (dx0, dx1) = if mirror {
                ((width - 1 - x0) * 3, (width - 1 - x1) * 3)
            } else {
                (x0 * 3, x1 * 3)
            };

            row_dst[dx0] = r0;
            row_dst[dx0 + 1] = g0;
            row_dst[dx0 + 2] = b0;

            row_dst[dx1] = r1;
            row_dst[dx1 + 1] = g1;
            row_dst[dx1 + 2] = b1;
        }
    }

    true
}

fn mjpg_to_rgb(src: &[u8], dst: &mut [u8], width: usize, height: usize, mirror: bool) -> bool {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(src, options);
    let Ok(decoded) = decoder.decode() else {
        return false;
    };
    if decoded.len() < width * height * 3 || dst.len() < width * height * 3 {
        return false;
    }

    if !mirror {
        dst[..width * height * 3].copy_from_slice(&decoded[..width * height * 3]);
        return true;
    }

    for y in 0..height {
        let row_src = &decoded[y * width * 3..(y + 1) * width * 3];
        let row_dst = &mut dst[y * width * 3..(y + 1) * width * 3];
        for x in 0..width {
            let si = x * 3;
            let di = (width - 1 - x) * 3;
            row_dst[di] = row_src[si];
            row_dst[di + 1] = row_src[si + 1];
            row_dst[di + 2] = row_src[si + 2];
        }
    }

    true
}
