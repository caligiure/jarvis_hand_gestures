mod camera;
mod config;
mod gesture;
mod hud;
mod input;
mod preview;
mod vision;

use anyhow::Result;
use camera::CameraCapture;
use clap::Parser;
use config::Config;
use gesture::GestureEngine;
use hud::JarvisHud;
use input::VirtualPointer;
use preview::{PreviewFrame, PreviewWindow};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};
use tracing_subscriber::EnvFilter;
use vision::HandTracker;

fn main() -> Result<()> {
    let cfg = Config::parse();

    let default_level = if cfg.debug { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level)),
        )
        .with_target(false)
        .init();

    info!(
        device = %cfg.device.display(),
        width = cfg.width,
        height = cfg.height,
        fps = cfg.fps,
        cpu_threads = cfg.cpu_threads,
        dry_run = cfg.dry_run,
        preview = cfg.preview,
        "Starting Jarvis Hand Gestures (CPU-only 2-stage HaGRID YOLOX + MediaPipe ONNX pipeline)"
    );

    let running = Arc::new(AtomicBool::new(true));
    {
        let r = Arc::clone(&running);
        ctrlc::set_handler(move || {
            r.store(false, Ordering::SeqCst);
        })?;
    }

    let mut tracker = HandTracker::load(&cfg.detector_model, &cfg.landmark_model, cfg.cpu_threads)?;
    let mut pointer = VirtualPointer::create(cfg.dry_run)?;
    let mut gestures = GestureEngine::new(&cfg);
    let mut hud = JarvisHud::start(!cfg.no_hud);

    let camera = CameraCapture::start(
        &cfg.device,
        cfg.width,
        cfg.height,
        cfg.fps,
        !cfg.no_mirror,
        cfg.manual_exposure,
    )?;

    let preview = PreviewWindow::start(cfg.preview, cfg.width, cfg.height);

    let mut frame_count: u64 = 0;
    let mut stats_since = Instant::now();
    let mut total_proc_ms: f64 = 0.0;
    let mut detector_runs: u64 = 0;

    while running.load(Ordering::Relaxed) {
        let Some(frame) = camera.next_latest_frame(Duration::from_millis(100)) else {
            continue;
        };

        let proc_start = Instant::now();
        let track = match tracker.process(&frame.rgb, frame.width, frame.height) {
            Ok(v) => v,
            Err(e) => {
                warn!("Vision pipeline error: {e:#}");
                continue;
            }
        };

        if track.used_detector && track.landmarks.is_some() {
            detector_runs += 1;
        }

        let now = Instant::now();
        let (actions, hud_state, gdbg) = gestures.update(track.landmarks.as_ref(), now);
        hud.update(hud_state);

        for action in actions {
            if let Err(e) = pointer.emit(action) {
                warn!("Virtual pointer emit error: {e:#}");
            }
        }

        if preview.is_enabled() {
            preview.send(PreviewFrame {
                width: frame.width,
                height: frame.height,
                rgb: frame.rgb,
                roi: track.roi,
                landmarks: track.landmarks.as_ref().map(|l| l.pixels),
                hud: hud_state,
                debug: gdbg,
                margin_x: cfg.active_margin_x,
                margin_y: cfg.active_margin_y,
            });
        }

        let proc_ms = proc_start.elapsed().as_secs_f64() * 1000.0;
        let e2e_ms = frame.captured_at.elapsed().as_secs_f64() * 1000.0;
        total_proc_ms += proc_ms;
        frame_count += 1;

        if cfg.debug {
            let f = gdbg.fingers;
            let u = gdbg.up_ratios;
            let roi_str = track
                .roi
                .map(|r| {
                    format!(
                        "{:.0},{:.0},s={:.0},r={:.0}",
                        r.cx,
                        r.cy,
                        r.size,
                        r.rotation.to_degrees()
                    )
                })
                .unwrap_or_else(|| "-".into());
            debug!(
                mode = ?hud_state.mode,
                paused = hud_state.paused,
                hold = format_args!("{:.0}%", hud_state.pause_progress * 100.0),
                score = format_args!("{:.2}", track.best_stage2_score),
                det = format_args!("{:.2}({})", track.detector_score, track.detector_label),
                roi = %roi_str,
                fingers = format_args!(
                    "T:{} I:{} M:{} R:{} P:{}",
                    f[0] as u8, f[1] as u8, f[2] as u8, f[3] as u8, f[4] as u8
                ),
                up = format_args!("[{:.2},{:.2},{:.2},{:.2}]", u[0], u[1], u[2], u[3]),
                pinch = format_args!("{:.2}", gdbg.pinch_dist),
                proc_ms = format_args!("{proc_ms:.1}"),
                e2e_ms = format_args!("{e2e_ms:.1}"),
                "frame"
            );
        } else if stats_since.elapsed() >= Duration::from_secs(5) {
            let secs = stats_since.elapsed().as_secs_f64();
            let fps = frame_count as f64 / secs;
            let avg_ms = total_proc_ms / (frame_count.max(1) as f64);
            info!(
                fps = format_args!("{fps:.1}"),
                avg_infer_ms = format_args!("{avg_ms:.2}"),
                detector_reacquires = detector_runs,
                mode = ?hud_state.mode,
                paused = hud_state.paused,
                "telemetry"
            );
            frame_count = 0;
            total_proc_ms = 0.0;
            detector_runs = 0;
            stats_since = Instant::now();
        }
    }

    info!("Shutting down Jarvis Hand Gestures cleanly");
    Ok(())
}
