use crate::gesture::{GestureMode, HudSnapshot};
use anyhow::{Context, Result};
use smithay_client_toolkit::compositor::{CompositorHandler, CompositorState, Region};
use smithay_client_toolkit::output::{OutputHandler, OutputState};
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::wlr_layer::{
    Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
    LayerSurfaceConfigure,
};
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::shm::{Shm, ShmHandler};
use smithay_client_toolkit::{
    delegate_compositor, delegate_layer, delegate_output, delegate_registry, delegate_shm,
    registry_handlers,
};
use std::f32::consts::{FRAC_PI_2, TAU};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tiny_skia::{Color, FillRule, LineCap, Paint, PathBuilder, Pixmap, Stroke, Transform};
use tracing::{info, warn};
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::{wl_output, wl_shm, wl_surface};
use smithay_client_toolkit::reexports::client::{Connection, QueueHandle};

const HUD_SIZE: u32 = 136;

/// Handle to the Wayland click-through JARVIS circular HUD thread.
pub struct JarvisHud {
    tx: Option<SyncSender<HudSnapshot>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    last_sent: Option<HudSnapshot>,
}

impl JarvisHud {
    pub fn start(enabled: bool) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        if !enabled {
            return Self {
                tx: None,
                stop,
                handle: None,
                last_sent: None,
            };
        }

        let (tx, rx) = mpsc::sync_channel::<HudSnapshot>(4);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("jarvis-hud".into())
            .spawn(move || {
                if let Err(err) = run_hud_loop(rx, stop_bg) {
                    warn!("JARVIS Wayland HUD unavailable (continuing headless): {err:#}");
                }
            })
            .ok();

        Self {
            tx: Some(tx),
            stop,
            handle,
            last_sent: None,
        }
    }

    pub fn update(&mut self, snapshot: HudSnapshot) {
        if let Some(prev) = self.last_sent
            && prev.mode == snapshot.mode
            && prev.paused == snapshot.paused
            && prev.hand_detected == snapshot.hand_detected
            && (prev.pause_progress - snapshot.pause_progress).abs() < 0.015
        {
            return;
        }
        self.last_sent = Some(snapshot);
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(snapshot);
        }
    }
}

impl Drop for JarvisHud {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct HudApp {
    registry_state: RegistryState,
    output_state: OutputState,
    shm: Shm,
    pool: SlotPool,
    layer: LayerSurface,
    width: u32,
    height: u32,
    configured: bool,
    closed: bool,
    state: HudSnapshot,
    dirty: bool,
}

impl HudApp {
    fn draw(&mut self) {
        if !self.configured {
            return;
        }
        let w = self.width;
        let h = self.height;
        let stride = (w * 4) as i32;

        let Ok((buffer, canvas)) =
            self.pool
                .create_buffer(w as i32, h as i32, stride, wl_shm::Format::Argb8888)
        else {
            return;
        };

        if let Some(mut pixmap) = Pixmap::new(w, h) {
            render_jarvis_ring(&mut pixmap, self.state);
            // Convert premultiplied RGBA (tiny-skia) -> premultiplied BGRA (wl_shm ARGB8888 LE)
            for (dst, src) in canvas.chunks_exact_mut(4).zip(pixmap.data().chunks_exact(4)) {
                dst[0] = src[2]; // B
                dst[1] = src[1]; // G
                dst[2] = src[0]; // R
                dst[3] = src[3]; // A
            }
        }

        let surface = self.layer.wl_surface();
        surface.damage_buffer(0, 0, w as i32, h as i32);
        let _ = buffer.attach_to(surface);
        surface.commit();
        self.dirty = false;
    }
}

fn run_hud_loop(rx: mpsc::Receiver<HudSnapshot>, stop: Arc<AtomicBool>) -> Result<()> {
    let conn = Connection::connect_to_env().context("Failed to connect to Wayland display")?;
    let (globals, mut event_queue) =
        registry_queue_init(&conn).context("Failed to initialize Wayland registry")?;
    let qh = event_queue.handle();

    let compositor =
        CompositorState::bind(&globals, &qh).context("Wayland wl_compositor not available")?;
    let layer_shell = LayerShell::bind(&globals, &qh)
        .context("Wayland zwlr_layer_shell_v1 not supported by compositor")?;
    let shm = Shm::bind(&globals, &qh).context("Wayland wl_shm not available")?;

    let surface = compositor.create_surface(&qh);
    // Empty input region makes the overlay 100% click-through.
    if let Ok(empty_region) = Region::new(&compositor) {
        surface.set_input_region(Some(empty_region.wl_region()));
    }

    let layer = layer_shell.create_layer_surface(
        &qh,
        surface,
        Layer::Overlay,
        Some("jarvis-hand-hud"),
        None,
    );
    layer.set_anchor(Anchor::TOP);
    layer.set_margin(18, 0, 0, 0);
    layer.set_size(HUD_SIZE, HUD_SIZE);
    layer.set_exclusive_zone(-1);
    layer.set_keyboard_interactivity(KeyboardInteractivity::None);
    layer.commit();

    let pool = SlotPool::new((HUD_SIZE * HUD_SIZE * 4 * 2) as usize, &shm)
        .context("Failed to allocate Wayland SHM pool")?;

    let mut app = HudApp {
        registry_state: RegistryState::new(&globals),
        output_state: OutputState::new(&globals, &qh),
        shm,
        pool,
        layer,
        width: HUD_SIZE,
        height: HUD_SIZE,
        configured: false,
        closed: false,
        state: HudSnapshot {
            mode: GestureMode::Idle,
            paused: false,
            hand_detected: false,
            pause_progress: 0.0,
        },
        dirty: true,
    };

    // Wait for initial layer-shell configure event
    for _ in 0..10 {
        event_queue.roundtrip(&mut app)?;
        if app.configured {
            break;
        }
    }

    info!("JARVIS Wayland layer-shell HUD active");

    while !stop.load(Ordering::Relaxed) && !app.closed {
        match rx.recv_timeout(Duration::from_millis(33)) {
            Ok(mut latest) => {
                // Drain queue to keep only the newest HUD snapshot
                while let Ok(newer) = rx.try_recv() {
                    latest = newer;
                }
                if latest != app.state {
                    app.state = latest;
                    app.dirty = true;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        // Non-blocking Wayland event pump
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = event_queue.dispatch_pending(&mut app);

        if app.dirty && app.configured {
            app.draw();
            let _ = conn.flush();
        }

        // Check if channel closed during draw
        if matches!(rx.try_recv(), Err(TryRecvError::Disconnected)) {
            break;
        }
    }

    Ok(())
}

/// Renders the transparent JARVIS circular HUD:
/// - Minimal glowing status badge during normal use.
/// - Expanding circular radial progress ring when holding Open Palm to pause/resume.
fn render_jarvis_ring(pixmap: &mut Pixmap, hud: HudSnapshot) {
    let cx = pixmap.width() as f32 * 0.5;
    let cy = pixmap.height() as f32 * 0.5;

    let accent = if hud.paused {
        Color::from_rgba8(255, 179, 0, 240) // Amber
    } else {
        match hud.mode {
            GestureMode::Drag => Color::from_rgba8(56, 152, 255, 245),       // Stark Blue
            GestureMode::Scroll => Color::from_rgba8(0, 230, 150, 240),      // Emerald Cyan
            GestureMode::RightClick => Color::from_rgba8(255, 92, 168, 245), // Pulse Magenta
            GestureMode::Move => Color::from_rgba8(0, 229, 255, 240),        // JARVIS Cyan
            GestureMode::Idle => Color::from_rgba8(0, 229, 255, 140),        // Subtle Cyan
            GestureMode::Paused => Color::from_rgba8(255, 179, 0, 240),
        }
    };

    let progress = hud.pause_progress.clamp(0.0, 1.0);
    let showing_hold_ring = progress > 0.02;

    if !showing_hold_ring {
        // Minimal unobtrusive top-center JARVIS status reticle
        let r = if hud.paused { 14.0 } else { 11.0 };

        // Subtle dark translucent core
        draw_filled_circle(pixmap, cx, cy, r + 4.0, Color::from_rgba8(8, 16, 26, 120));

        // Outer thin tech ring
        draw_circle_stroke(pixmap, cx, cy, r, 2.2, accent);

        // Inner indicator dot / drag core / pause bars
        if hud.paused {
            draw_pause_bars(pixmap, cx, cy, 4.5, 9.0, accent);
        } else if hud.hand_detected {
            let core_r = if hud.mode == GestureMode::Drag { 5.0 } else { 3.2 };
            draw_filled_circle(pixmap, cx, cy, core_r, accent);
        }
        return;
    }

    // Full JARVIS circular progress HUD (holding Open Palm)
    let outer_r = 52.0;
    let arc_r = 41.0;
    let inner_r = 28.0;

    // Target color reflects the state we are transitioning INTO
    let ring_color = if hud.paused {
        Color::from_rgba8(0, 229, 255, 250) // Resuming -> Cyan
    } else {
        Color::from_rgba8(255, 179, 0, 250) // Pausing -> Amber
    };
    let glow_color = if hud.paused {
        Color::from_rgba8(0, 229, 255, 70)
    } else {
        Color::from_rgba8(255, 179, 0, 70)
    };

    // Dark translucent circular HUD backdrop
    draw_filled_circle(pixmap, cx, cy, outer_r + 6.0, Color::from_rgba8(6, 14, 24, 155));

    // Subtle outer guide ring + 12 radial tech ticks
    draw_circle_stroke(pixmap, cx, cy, outer_r, 1.2, Color::from_rgba8(140, 225, 255, 95));
    for i in 0..12 {
        let a = (i as f32 / 12.0) * TAU - FRAC_PI_2;
        let len = if i % 3 == 0 { 6.5 } else { 3.5 };
        draw_radial_tick(
            pixmap,
            cx,
            cy,
            outer_r - len,
            outer_r,
            a,
            1.4,
            Color::from_rgba8(160, 235, 255, 120),
        );
    }

    // Track groove for the circular progress arc
    draw_circle_stroke(pixmap, cx, cy, arc_r, 6.0, Color::from_rgba8(255, 255, 255, 32));

    // Soft outer glow + crisp JARVIS progress arc filling 0% -> 100%
    draw_arc_stroke(pixmap, cx, cy, arc_r, -FRAC_PI_2, progress * TAU, 12.0, glow_color);
    draw_arc_stroke(pixmap, cx, cy, arc_r, -FRAC_PI_2, progress * TAU, 5.5, ring_color);

    // Inner tech ring
    draw_circle_stroke(pixmap, cx, cy, inner_r, 1.4, Color::from_rgba8(255, 255, 255, 75));

    // Center icon: pause bars when pausing, play triangle when resuming
    if hud.paused {
        draw_play_triangle(pixmap, cx + 1.5, cy, 11.0, ring_color);
    } else {
        draw_pause_bars(pixmap, cx, cy, 7.0, 16.0, ring_color);
    }
}

fn draw_filled_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: Color) {
    let Some(path) = PathBuilder::from_circle(cx, cy, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

fn draw_circle_stroke(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, width: f32, color: Color) {
    let Some(path) = PathBuilder::from_circle(cx, cy, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn draw_arc_stroke(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r: f32,
    start_angle: f32,
    sweep: f32,
    width: f32,
    color: Color,
) {
    if sweep <= 0.005 {
        return;
    }
    let steps = ((sweep / TAU) * 72.0).ceil().clamp(6.0, 72.0) as usize;
    let mut pb = PathBuilder::new();
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = start_angle + sweep * t;
        let x = cx + r * a.cos();
        let y = cy + r * a.sin();
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    let Some(path) = pb.finish() else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn draw_radial_tick(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r0: f32,
    r1: f32,
    angle: f32,
    width: f32,
    color: Color,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(cx + r0 * angle.cos(), cy + r0 * angle.sin());
    pb.line_to(cx + r1 * angle.cos(), cy + r1 * angle.sin());
    let Some(path) = pb.finish() else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn draw_pause_bars(pixmap: &mut Pixmap, cx: f32, cy: f32, gap: f32, height: f32, color: Color) {
    let half_h = height * 0.5;
    let half_g = gap * 0.5;
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width: (height * 0.22).max(2.2),
        line_cap: LineCap::Round,
        ..Stroke::default()
    };

    for x in [cx - half_g, cx + half_g] {
        let mut pb = PathBuilder::new();
        pb.move_to(x, cy - half_h);
        pb.line_to(x, cy + half_h);
        if let Some(path) = pb.finish() {
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
}

fn draw_play_triangle(pixmap: &mut Pixmap, cx: f32, cy: f32, size: f32, color: Color) {
    let mut pb = PathBuilder::new();
    pb.move_to(cx - size * 0.55, cy - size * 0.72);
    pb.line_to(cx + size * 0.75, cy);
    pb.line_to(cx - size * 0.55, cy + size * 0.72);
    pb.close();
    let Some(path) = pb.finish() else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

impl CompositorHandler for HudApp {
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_factor: i32,
    ) {
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for HudApp {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl LayerShellHandler for HudApp {
    fn closed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _layer: &LayerSurface) {
        self.closed = true;
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _serial: u32,
    ) {
        if configure.new_size.0 > 0 {
            self.width = configure.new_size.0;
        }
        if configure.new_size.1 > 0 {
            self.height = configure.new_size.1;
        }
        self.configured = true;
        self.dirty = true;
        self.draw();
    }
}

impl ShmHandler for HudApp {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl ProvidesRegistryState for HudApp {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState];
}

delegate_compositor!(HudApp);
delegate_output!(HudApp);
delegate_shm!(HudApp);
delegate_layer!(HudApp);
delegate_registry!(HudApp);
