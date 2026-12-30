use crate::gesture::{GestureDebug, GestureMode, HudSnapshot};
use crate::vision::roi::{HandRoi, Vec3};
use anyhow::{Context, Result};
use smithay_client_toolkit::compositor::{CompositorHandler, CompositorState};
use smithay_client_toolkit::output::{OutputHandler, OutputState};
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::{wl_output, wl_shm, wl_surface};
use smithay_client_toolkit::reexports::client::{Connection, QueueHandle};
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::window::{Window, WindowConfigure, WindowDecorations, WindowHandler};
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::shm::{Shm, ShmHandler};
use smithay_client_toolkit::{
    delegate_compositor, delegate_output, delegate_registry, delegate_shm, delegate_xdg_shell,
    delegate_xdg_window, registry_handlers,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tiny_skia::{Color, FillRule, LineCap, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform};
use tracing::{info, warn};

const HAND_BONES: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),       // thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       // index
    (0, 9), (9, 10), (10, 11), (11, 12),  // middle
    (0, 13), (13, 14), (14, 15), (15, 16),// ring
    (0, 17), (17, 18), (18, 19), (19, 20),// pinky
    (5, 9),                               // palm arch
];

pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub roi: Option<HandRoi>,
    pub landmarks: Option<[Vec3; 21]>,
    pub hud: HudSnapshot,
    pub debug: GestureDebug,
    pub margin_x: f32,
    pub margin_y: f32,
}

/// Optional live Wayland camera + landmark preview window (`--preview`).
pub struct PreviewWindow {
    tx: Option<SyncSender<PreviewFrame>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl PreviewWindow {
    pub fn start(enabled: bool, width: u32, height: u32) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        if !enabled {
            return Self {
                tx: None,
                stop,
                handle: None,
            };
        }

        let (tx, rx) = mpsc::sync_channel::<PreviewFrame>(2);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("jarvis-preview".into())
            .spawn(move || {
                if let Err(err) = run_preview_loop(rx, stop_bg, width, height) {
                    warn!("Preview window unavailable: {err:#}");
                }
            })
            .ok();

        Self {
            tx: Some(tx),
            stop,
            handle,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    pub fn send(&self, frame: PreviewFrame) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(frame);
        }
    }
}

impl Drop for PreviewWindow {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct PreviewApp {
    registry_state: RegistryState,
    output_state: OutputState,
    shm: Shm,
    pool: SlotPool,
    window: Window,
    width: u32,
    height: u32,
    configured: bool,
    closed: bool,
}

impl PreviewApp {
    fn draw_frame(&mut self, frame: &PreviewFrame) {
        if !self.configured || frame.width != self.width || frame.height != self.height {
            return;
        }
        let w = self.width;
        let h = self.height;
        let stride = (w * 4) as i32;

        let Ok((buffer, canvas)) =
            self.pool
                .create_buffer(w as i32, h as i32, stride, wl_shm::Format::Xrgb8888)
        else {
            return;
        };

        let Some(mut pixmap) = Pixmap::new(w, h) else {
            return;
        };

        // Copy RGB8 webcam frame into premultiplied RGBA pixmap
        for (dst, src) in pixmap.data_mut().chunks_exact_mut(4).zip(frame.rgb.chunks_exact(3)) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = 255;
        }

        draw_overlay(&mut pixmap, frame);

        // Convert RGBA -> XRGB8888 (BGRA little-endian)
        for (dst, src) in canvas.chunks_exact_mut(4).zip(pixmap.data().chunks_exact(4)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }

        let surface = self.window.wl_surface();
        surface.damage_buffer(0, 0, w as i32, h as i32);
        let _ = buffer.attach_to(surface);
        surface.commit();
    }
}

fn draw_overlay(pixmap: &mut Pixmap, frame: &PreviewFrame) {
    let fw = frame.width as f32;
    let fh = frame.height as f32;

    // 1. Active cursor ROI margin rectangle
    let mx = frame.margin_x * fw;
    let my = frame.margin_y * fh;
    if let Some(rect) = Rect::from_xywh(mx, my, fw - 2.0 * mx, fh - 2.0 * my) {
        let mut pb = PathBuilder::new();
        pb.push_rect(rect);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(0, 229, 255, 95));
            paint.anti_alias = true;
            let stroke = Stroke {
                width: 1.5,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    // 2. Tracked rotated Hand ROI square
    if let Some(roi) = frame.roi {
        let half = roi.size * 0.5;
        let cos_r = roi.rotation.cos();
        let sin_r = roi.rotation.sin();
        let corners = [(-half, -half), (half, -half), (half, half), (-half, half)];
        let mut pb = PathBuilder::new();
        for (i, (u, v)) in corners.iter().enumerate() {
            let x = roi.cx + u * cos_r - v * sin_r;
            let y = roi.cy + u * sin_r + v * cos_r;
            if i == 0 {
                pb.move_to(x, y);
            } else {
                pb.line_to(x, y);
            }
        }
        pb.close();
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(255, 210, 60, 180));
            paint.anti_alias = true;
            let stroke = Stroke {
                width: 2.0,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    // 3. Hand skeleton + 21 landmarks + glowing Index MCP knuckle (landmark 5)
    if let Some(lm) = &frame.landmarks {
        let mut bone_paint = Paint::default();
        bone_paint.set_color(Color::from_rgba8(0, 229, 255, 210));
        bone_paint.anti_alias = true;
        let bone_stroke = Stroke {
            width: 2.2,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };

        for (a, b) in HAND_BONES {
            let mut pb = PathBuilder::new();
            pb.move_to(lm[a].x, lm[a].y);
            pb.line_to(lm[b].x, lm[b].y);
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &bone_paint, &bone_stroke, Transform::identity(), None);
            }
        }

        let mut dot_paint = Paint::default();
        dot_paint.anti_alias = true;
        for (i, pt) in lm.iter().enumerate() {
            let (r, color) = if i == 5 {
                // Highlight tracked Index MCP knuckle
                (6.5, Color::from_rgba8(255, 80, 160, 255))
            } else if matches!(i, 4 | 8 | 12 | 16 | 20) {
                (4.5, Color::from_rgba8(255, 230, 80, 245))
            } else {
                (3.0, Color::from_rgba8(0, 229, 255, 235))
            };
            if let Some(path) = PathBuilder::from_circle(pt.x, pt.y, r) {
                dot_paint.set_color(color);
                pixmap.fill_path(&path, &dot_paint, FillRule::Winding, Transform::identity(), None);
            }
        }
    }

    // 4. Top-left compact HUD bar: mode pill + 5 finger state dots [T I M R P]
    if let Some(bar) = Rect::from_xywh(10.0, 10.0, 170.0, 34.0) {
        let mut pb = PathBuilder::new();
        pb.push_rect(bar);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(8, 16, 26, 185));
            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    let mode_color = match frame.hud.mode {
        GestureMode::Move => Color::from_rgba8(0, 229, 255, 255),
        GestureMode::Drag => Color::from_rgba8(56, 152, 255, 255),
        GestureMode::RightClick => Color::from_rgba8(255, 92, 168, 255),
        GestureMode::Idle => Color::from_rgba8(140, 160, 180, 200),
    };
    if let Some(path) = PathBuilder::from_circle(28.0, 27.0, 8.0) {
        let mut paint = Paint::default();
        paint.set_color(mode_color);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }

    for (idx, ext) in frame.debug.fingers.iter().enumerate() {
        let x = 58.0 + (idx as f32) * 24.0;
        let color = if *ext {
            Color::from_rgba8(0, 235, 160, 255)
        } else {
            Color::from_rgba8(70, 90, 110, 190)
        };
        if let Some(path) = PathBuilder::from_circle(x, 27.0, 6.5) {
            let mut paint = Paint::default();
            paint.set_color(color);
            paint.anti_alias = true;
            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    // Special-function hold progress bar under the HUD bar when charging
    let prog = frame.hud.special_progress.clamp(0.0, 1.0);
    if prog > 0.01 {
        if let Some(track) = Rect::from_xywh(10.0, 48.0, 170.0, 6.0) {
            let mut pb = PathBuilder::new();
            pb.push_rect(track);
            if let Some(path) = pb.finish() {
                let mut paint = Paint::default();
                paint.set_color(Color::from_rgba8(20, 32, 46, 200));
                pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
            }
        }
        if let Some(fill) = Rect::from_xywh(10.0, 48.0, (170.0 * prog).max(2.0), 6.0) {
            let mut pb = PathBuilder::new();
            pb.push_rect(fill);
            if let Some(path) = pb.finish() {
                let mut paint = Paint::default();
                let c = if prog >= 0.99 {
                    Color::from_rgba8(0, 235, 175, 255)
                } else {
                    Color::from_rgba8(255, 92, 168, 255)
                };
                paint.set_color(c);
                pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
            }
        }
    }
}

fn run_preview_loop(
    rx: mpsc::Receiver<PreviewFrame>,
    stop: Arc<AtomicBool>,
    width: u32,
    height: u32,
) -> Result<()> {
    let conn = Connection::connect_to_env().context("Failed to connect to Wayland for preview")?;
    let (globals, mut event_queue) =
        registry_queue_init(&conn).context("Failed to initialize Wayland registry")?;
    let qh = event_queue.handle();

    let compositor = CompositorState::bind(&globals, &qh)?;
    let xdg_shell = XdgShell::bind(&globals, &qh)?;
    let shm = Shm::bind(&globals, &qh)?;

    let surface = compositor.create_surface(&qh);
    let window = xdg_shell.create_window(surface, WindowDecorations::RequestServer, &qh);
    window.set_title("Jarvis Hand Gestures — Live Preview");
    window.set_app_id("jarvis-hand-gestures-preview");
    window.set_min_size(Some((width, height)));
    window.set_max_size(Some((width, height)));
    window.commit();

    let pool = SlotPool::new((width * height * 4 * 2) as usize, &shm)?;

    let mut app = PreviewApp {
        registry_state: RegistryState::new(&globals),
        output_state: OutputState::new(&globals, &qh),
        shm,
        pool,
        window,
        width,
        height,
        configured: false,
        closed: false,
    };

    for _ in 0..10 {
        event_queue.roundtrip(&mut app)?;
        if app.configured {
            break;
        }
    }

    info!("JARVIS live preview window active ({width}x{height})");

    while !stop.load(Ordering::Relaxed) && !app.closed {
        match rx.recv_timeout(Duration::from_millis(33)) {
            Ok(mut latest) => {
                while let Ok(newer) = rx.try_recv() {
                    latest = newer;
                }
                if app.configured {
                    app.draw_frame(&latest);
                    let _ = conn.flush();
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = event_queue.dispatch_pending(&mut app);

        if matches!(rx.try_recv(), Err(TryRecvError::Disconnected)) {
            break;
        }
    }

    Ok(())
}

impl CompositorHandler for PreviewApp {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: i32) {}
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {}
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for PreviewApp {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl WindowHandler for PreviewApp {
    fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window) {
        self.closed = true;
    }

    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &Window,
        _configure: WindowConfigure,
        _serial: u32,
    ) {
        self.configured = true;
    }
}

impl ShmHandler for PreviewApp {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl ProvidesRegistryState for PreviewApp {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState];
}

delegate_compositor!(PreviewApp);
delegate_output!(PreviewApp);
delegate_shm!(PreviewApp);
delegate_xdg_shell!(PreviewApp);
delegate_xdg_window!(PreviewApp);
delegate_registry!(PreviewApp);
