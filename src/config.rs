use clap::Parser;
use std::path::PathBuf;

/// Jarvis Hand Gestures — low-latency hand gesture controller for Linux Wayland.
#[derive(Parser, Debug, Clone)]
#[command(author, version, about)]
pub struct Config {
    /// V4L2 video device path
    #[arg(short, long, default_value = "/dev/video0")]
    pub device: PathBuf,

    /// Requested capture width (kept low for minimal latency)
    #[arg(long, default_value_t = 640)]
    pub width: u32,

    /// Requested capture height
    #[arg(long, default_value_t = 480)]
    pub height: u32,

    /// Target capture frame rate (FPS)
    #[arg(long, default_value_t = 30)]
    pub fps: u32,

    /// Disable horizontal mirroring of the camera feed
    #[arg(long, default_value_t = false)]
    pub no_mirror: bool,

    /// Optional fixed manual exposure time (V4L2 exposure_time_absolute, e.g. 150-300)
    /// to strictly lock FPS in very dim lighting
    #[arg(long)]
    pub manual_exposure: Option<i64>,

    /// Path to Stage 1 HaGRID YOLOX-tiny full-hand detector ONNX model
    #[arg(long, default_value = "models/hand_detector_yolox_hagrid.onnx")]
    pub detector_model: PathBuf,

    /// Path to Stage 2 MediaPipe Hand Landmark (full) ONNX model
    #[arg(long, default_value = "models/hand_landmark_full.onnx")]
    pub landmark_model: PathBuf,

    /// Number of ONNX Runtime CPU intra-op threads
    #[arg(long, default_value_t = 4)]
    pub cpu_threads: usize,

    /// Active horizontal margin on each side [0.0..0.4] mapped to full screen width
    #[arg(long, default_value_t = 0.04)]
    pub active_margin_x: f32,

    /// Active vertical margin on top/bottom [0.0..0.4] mapped to full screen height
    #[arg(long, default_value_t = 0.04)]
    pub active_margin_y: f32,

    /// One Euro Filter minimum cutoff frequency (Hz) — lower = smoother when still
    #[arg(long, default_value_t = 0.55)]
    pub filter_min_cutoff: f32,

    /// One Euro Filter speed coefficient (beta, tuned for normalized [0..1] coords)
    #[arg(long, default_value_t = 2.0)]
    pub filter_beta: f32,

    /// One Euro Filter derivative cutoff frequency (Hz)
    #[arg(long, default_value_t = 1.0)]
    pub filter_d_cutoff: f32,

    /// Cursor micro-deadzone (normalized screen fraction) to eliminate tiny residual jitter
    #[arg(long, default_value_t = 0.0015)]
    pub cursor_deadzone: f32,

    /// Vertical deadzone (normalized screen fraction) before 2-finger scroll begins
    #[arg(long, default_value_t = 0.020)]
    pub scroll_deadzone: f32,

    /// Scroll speed multiplier (hi-res wheel ticks per normalized vertical movement)
    #[arg(long, default_value_t = 1800.0)]
    pub scroll_sensitivity: f32,

    /// Normalized thumb-to-middle fingertip distance threshold to trigger right-click pinch
    #[arg(long, default_value_t = 0.28)]
    pub pinch_threshold: f32,

    /// Seconds to hold open palm to toggle pause/resume
    #[arg(long, default_value_t = 0.9)]
    pub pause_hold_secs: f32,

    /// Consecutive frames required to confirm a gesture transition
    #[arg(long, default_value_t = 2)]
    pub debounce_frames: u32,

    /// Cooldown (ms) after emitting a right-click
    #[arg(long, default_value_t = 450)]
    pub right_click_cooldown_ms: u64,

    /// Grace period (ms) before auto-releasing left button if hand tracking is lost during drag
    #[arg(long, default_value_t = 180)]
    pub drag_loss_grace_ms: u64,

    /// Run without creating /dev/uinput or emitting OS pointer events (testing/calibration)
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    /// Disable Wayland circular JARVIS HUD overlay
    #[arg(long, default_value_t = false)]
    pub no_hud: bool,

    /// Show a live Wayland debug window with webcam feed, ROI, and 21 hand landmarks
    #[arg(long, default_value_t = false)]
    pub preview: bool,

    /// Print per-frame diagnostics (latency, pose, landmarks)
    #[arg(long, default_value_t = false)]
    pub debug: bool,
}
