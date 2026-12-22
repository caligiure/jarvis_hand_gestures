pub mod filter;

use crate::config::Config;
use crate::vision::landmark::HandLandmarks;
use crate::vision::roi::Vec3;
use filter::OneEuroFilter2D;
use std::time::{Duration, Instant};

/// MediaPipe hand landmark indices.
const WRIST: usize = 0;
const THUMB_TIP: usize = 4;
const INDEX_MCP: usize = 5;
const INDEX_PIP: usize = 6;
const INDEX_TIP: usize = 8;
const MIDDLE_MCP: usize = 9;
const MIDDLE_PIP: usize = 10;
const MIDDLE_TIP: usize = 12;
const RING_PIP: usize = 14;
const RING_TIP: usize = 16;
const PINKY_MCP: usize = 17;
const PINKY_PIP: usize = 18;
const PINKY_TIP: usize = 20;

/// High-level mode reported to logs and the JARVIS HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureMode {
    Paused,
    Idle,
    Move,
    Drag,
    Scroll,
    RightClick,
}

/// Output actions emitted by the gesture state machine to the input backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputAction {
    /// Absolute normalized screen coordinates in `[0.0, 1.0]`.
    MoveAbsolute { x: f32, y: f32 },
    LeftDown,
    LeftUp,
    RightClick,
    /// Relative high-resolution scroll delta (120 units = 1 standard mouse wheel notch).
    /// Positive scrolls up, negative scrolls down.
    ScrollHiRes(i32),
}

/// Snapshot sent to the Wayland JARVIS HUD overlay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudSnapshot {
    pub mode: GestureMode,
    pub paused: bool,
    pub hand_detected: bool,
    /// `[0.0..=1.0]` fill progress for the circular JARVIS pause/resume ring.
    pub pause_progress: f32,
}

/// Diagnostic snapshot printed when `--debug` is enabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct GestureDebug {
    /// Binary extension state `[Thumb, Index, Middle, Ring, Pinky]`.
    pub fingers: [bool; 5],
    /// Normalized 2D distance `thumb_tip <-> middle_tip` / palm_len.
    pub pinch_dist: f32,
    /// Normalized 2D height `(pip.y - tip.y) / palm_len` for `[Index, Middle, Ring, Pinky]`.
    pub up_ratios: [f32; 4],
    /// Hand confidence score from Stage 2.
    pub hand_score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawPose {
    OpenPalm,
    Fist,
    TwoFingers,
    OneFinger,
    Neutral,
}

/// Binary finger extension state evaluated in 2D canonical upright crop space
/// (completely immune to noisy monocular Z-depth estimation when curling fingers toward the webcam).
#[derive(Debug, Default, Clone, Copy)]
struct FingerState {
    extended: bool,
}

impl FingerState {
    fn update(&mut self, crop: &[Vec3; 21], palm_len: f32, pip: usize, tip: usize) -> f32 {
        // In canonical upright crop space, -Y points up along the hand axis (wrist -> fingertips).
        let up_ratio = (crop[pip].y - crop[tip].y) / palm_len;
        let d_wrist_pip = dist_2d(crop[WRIST], crop[pip]).max(1.0);
        let d_wrist_tip = dist_2d(crop[WRIST], crop[tip]);
        let wrist_ratio = d_wrist_tip / d_wrist_pip;

        if self.extended {
            if up_ratio < 0.12 || wrist_ratio < 1.08 {
                self.extended = false;
            }
        } else if up_ratio > 0.22 && wrist_ratio > 1.16 {
            self.extended = true;
        }

        up_ratio
    }
}

pub struct GestureEngine {
    active_margin_x: f32,
    active_margin_y: f32,
    cursor_deadzone: f32,
    scroll_deadzone: f32,
    scroll_sensitivity: f32,
    pinch_threshold: f32,
    pause_hold_secs: f32,
    debounce_frames: u32,
    right_click_cooldown: Duration,
    drag_loss_grace: Duration,

    cursor_filter: OneEuroFilter2D,
    last_emitted_cursor: Option<(f32, f32)>,

    // Binary per-finger hysteresis trackers (evaluated in 2D upright crop space)
    thumb_extended: bool,
    index: FingerState,
    middle: FingerState,
    ring: FingerState,
    pinky: FingerState,

    // Thumb+Middle pinch state with explicit open->close edge arming
    pinch_active: bool,
    pinch_armed: bool,
    pinch_frames: u32,
    last_right_click: Option<Instant>,

    // State machine
    paused: bool,
    open_palm_hold: f32,
    pause_toggle_latched: bool,

    candidate_pose: RawPose,
    candidate_frames: u32,
    confirmed_pose: RawPose,

    dragging: bool,
    hand_lost_since: Option<Instant>,

    // Scroll state (relative + deadzone + light smoothing)
    scroll_anchor_y: Option<f32>,
    scroll_unlocked: bool,
    scroll_smooth_y: f32,
    scroll_prev_y: f32,
    scroll_accum: f32,

    last_update: Option<Instant>,
    right_click_flash_until: Option<Instant>,
}

impl GestureEngine {
    pub fn new(cfg: &Config) -> Self {
        Self {
            active_margin_x: cfg.active_margin_x.clamp(0.0, 0.42),
            active_margin_y: cfg.active_margin_y.clamp(0.0, 0.42),
            cursor_deadzone: cfg.cursor_deadzone.max(0.0),
            scroll_deadzone: cfg.scroll_deadzone.max(0.0),
            scroll_sensitivity: cfg.scroll_sensitivity,
            pinch_threshold: cfg.pinch_threshold.clamp(0.15, 0.50),
            pause_hold_secs: cfg.pause_hold_secs.max(0.2),
            debounce_frames: cfg.debounce_frames.max(1),
            right_click_cooldown: Duration::from_millis(cfg.right_click_cooldown_ms),
            drag_loss_grace: Duration::from_millis(cfg.drag_loss_grace_ms),

            cursor_filter: OneEuroFilter2D::new(
                cfg.filter_min_cutoff,
                cfg.filter_beta,
                cfg.filter_d_cutoff,
            ),
            last_emitted_cursor: None,

            thumb_extended: false,
            index: FingerState::default(),
            middle: FingerState::default(),
            ring: FingerState::default(),
            pinky: FingerState::default(),

            pinch_active: false,
            pinch_armed: false,
            pinch_frames: 0,
            last_right_click: None,

            paused: false,
            open_palm_hold: 0.0,
            pause_toggle_latched: false,

            candidate_pose: RawPose::Neutral,
            candidate_frames: 0,
            confirmed_pose: RawPose::Neutral,

            dragging: false,
            hand_lost_since: None,

            scroll_anchor_y: None,
            scroll_unlocked: false,
            scroll_smooth_y: 0.0,
            scroll_prev_y: 0.0,
            scroll_accum: 0.0,

            last_update: None,
            right_click_flash_until: None,
        }
    }

    pub fn update(
        &mut self,
        hand: Option<&HandLandmarks>,
        now: Instant,
    ) -> (Vec<InputAction>, HudSnapshot, GestureDebug) {
        let dt = self
            .last_update
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(1.0 / 30.0)
            .clamp(0.001, 0.25);
        self.last_update = Some(now);

        let mut actions = Vec::new();
        let mut dbg = GestureDebug::default();

        let Some(lm) = hand else {
            self.open_palm_hold = (self.open_palm_hold - dt * 2.5).max(0.0);
            self.pause_toggle_latched = false;
            self.pinch_active = false;
            self.pinch_armed = false;
            self.pinch_frames = 0;
            self.reset_scroll();

            let lost_since = *self.hand_lost_since.get_or_insert(now);
            if now.saturating_duration_since(lost_since) >= self.drag_loss_grace {
                if self.dragging {
                    self.dragging = false;
                    actions.push(InputAction::LeftUp);
                }
                self.cursor_filter.reset();
                self.last_emitted_cursor = None;
                self.confirmed_pose = RawPose::Neutral;
                self.candidate_frames = 0;
            }

            let hud = HudSnapshot {
                mode: if self.paused {
                    GestureMode::Paused
                } else if self.dragging {
                    GestureMode::Drag
                } else {
                    GestureMode::Idle
                },
                paused: self.paused,
                hand_detected: false,
                pause_progress: (self.open_palm_hold / self.pause_hold_secs).clamp(0.0, 1.0),
            };
            return (actions, hud, dbg);
        };

        self.hand_lost_since = None;
        dbg.hand_score = lm.score;

        // 1. Update binary 2D upright-crop finger states & thumb+middle pinch
        let (pinch_dist, up_ratios) = self.update_finger_states(&lm.crop);
        dbg.fingers = [
            self.thumb_extended,
            self.index.extended,
            self.middle.extended,
            self.ring.extended,
            self.pinky.extended,
        ];
        dbg.pinch_dist = pinch_dist;
        dbg.up_ratios = up_ratios;

        // 2. Classify raw hand pose (OpenPalm requires thumb clearly away from middle finger!)
        let raw_pose = self.classify_pose(pinch_dist);

        // 3. Open-palm pause/resume toggle with hold timer (works in both PAUSED and ACTIVE)
        if raw_pose == RawPose::OpenPalm {
            if !self.pause_toggle_latched {
                self.open_palm_hold = (self.open_palm_hold + dt).min(self.pause_hold_secs);
                if self.open_palm_hold >= self.pause_hold_secs {
                    self.paused = !self.paused;
                    self.pause_toggle_latched = true;
                    self.open_palm_hold = 0.0;
                    self.reset_scroll();
                    self.pinch_armed = false;
                    if self.paused && self.dragging {
                        self.dragging = false;
                        actions.push(InputAction::LeftUp);
                    }
                }
            }
        } else {
            self.open_palm_hold = (self.open_palm_hold - dt * 3.0).max(0.0);
            if self.open_palm_hold == 0.0 {
                self.pause_toggle_latched = false;
            }
        }

        let pause_progress = if self.pause_toggle_latched {
            1.0
        } else {
            (self.open_palm_hold / self.pause_hold_secs).clamp(0.0, 1.0)
        };

        if self.paused {
            return (
                actions,
                HudSnapshot {
                    mode: GestureMode::Paused,
                    paused: true,
                    hand_detected: true,
                    pause_progress,
                },
                dbg,
            );
        }

        // 4. Debounce pose transitions
        if raw_pose == self.candidate_pose {
            self.candidate_frames = self.candidate_frames.saturating_add(1);
        } else {
            self.candidate_pose = raw_pose;
            self.candidate_frames = 1;
        }
        if self.candidate_frames >= self.debounce_frames {
            self.confirmed_pose = self.candidate_pose;
        }

        // 5. Right-click via deliberate Thumb + Middle pinch:
        //    - Strictly forbidden during Fist / Drag or when Index is not extended.
        //    - Arms whenever thumb and middle fingertips are clearly separated (including
        //      from an open hand), and fires once on deliberate open -> closed pinch.
        if self.dragging || raw_pose == RawPose::Fist || self.confirmed_pose == RawPose::Fist {
            self.pinch_frames = 0;
            self.pinch_armed = false;
        } else if !self.pinch_active {
            self.pinch_frames = 0;
            if pinch_dist > self.pinch_threshold + 0.16 {
                self.pinch_armed = true;
            }
        } else if self.index.extended && raw_pose != RawPose::OpenPalm && self.pinch_armed {
            self.pinch_frames = self.pinch_frames.saturating_add(1);
            let min_pinch_frames = self.debounce_frames.max(2);
            let cooldown_ok = self
                .last_right_click
                .map(|t| now.saturating_duration_since(t) >= self.right_click_cooldown)
                .unwrap_or(true);
            if self.pinch_frames >= min_pinch_frames && cooldown_ok {
                self.pinch_armed = false;
                self.last_right_click = Some(now);
                self.right_click_flash_until = Some(now + Duration::from_millis(240));
                actions.push(InputAction::RightClick);
            }
        } else {
            self.pinch_frames = 0;
        }

        // 6. Track cursor using stable Index MCP knuckle (landmark 5) + active ROI + One Euro Filter
        let knuckle = lm.normalized[INDEX_MCP];
        let mapped_x = map_active_axis(knuckle.x, self.active_margin_x);
        let mapped_y = map_active_axis(knuckle.y, self.active_margin_y);
        let (smooth_x, smooth_y) = self.cursor_filter.filter(mapped_x, mapped_y, dt);

        let pinching_now = self.pinch_active && self.index.extended && !self.dragging;

        // 7. Execute confirmed mode
        match self.confirmed_pose {
            RawPose::Fist => {
                self.reset_scroll();
                if !self.dragging {
                    self.dragging = true;
                    actions.push(InputAction::LeftDown);
                }
                self.maybe_emit_cursor(smooth_x, smooth_y, &mut actions);
            }
            RawPose::OneFinger => {
                self.reset_scroll();
                if self.dragging {
                    self.dragging = false;
                    actions.push(InputAction::LeftUp);
                }
                if !pinching_now {
                    self.maybe_emit_cursor(smooth_x, smooth_y, &mut actions);
                }
            }
            RawPose::TwoFingers => {
                if self.dragging {
                    self.dragging = false;
                    actions.push(InputAction::LeftUp);
                }
                let raw_scroll_y = 0.5 * (lm.normalized[INDEX_MCP].y + lm.normalized[MIDDLE_MCP].y);
                match self.scroll_anchor_y {
                    None => {
                        self.scroll_anchor_y = Some(raw_scroll_y);
                        self.scroll_smooth_y = raw_scroll_y;
                        self.scroll_prev_y = raw_scroll_y;
                        self.scroll_unlocked = false;
                        self.scroll_accum = 0.0;
                    }
                    Some(anchor) => {
                        self.scroll_smooth_y += 0.45 * (raw_scroll_y - self.scroll_smooth_y);
                        if !self.scroll_unlocked {
                            if (self.scroll_smooth_y - anchor).abs() > self.scroll_deadzone {
                                self.scroll_unlocked = true;
                                self.scroll_prev_y = self.scroll_smooth_y;
                            }
                        } else {
                            let dy = self.scroll_smooth_y - self.scroll_prev_y;
                            self.scroll_prev_y = self.scroll_smooth_y;
                            self.scroll_accum += -dy * self.scroll_sensitivity;
                            let ticks = self.scroll_accum.trunc() as i32;
                            if ticks != 0 {
                                self.scroll_accum -= ticks as f32;
                                actions.push(InputAction::ScrollHiRes(ticks));
                            }
                        }
                    }
                }
            }
            RawPose::OpenPalm | RawPose::Neutral => {
                self.reset_scroll();
                if self.dragging {
                    self.dragging = false;
                    actions.push(InputAction::LeftUp);
                }
            }
        }

        let mode = if self
            .right_click_flash_until
            .map(|until| now < until)
            .unwrap_or(false)
        {
            GestureMode::RightClick
        } else {
            match self.confirmed_pose {
                RawPose::Fist => GestureMode::Drag,
                RawPose::OneFinger => GestureMode::Move,
                RawPose::TwoFingers => GestureMode::Scroll,
                RawPose::OpenPalm | RawPose::Neutral => GestureMode::Idle,
            }
        };

        (
            actions,
            HudSnapshot {
                mode,
                paused: false,
                hand_detected: true,
                pause_progress,
            },
            dbg,
        )
    }

    fn maybe_emit_cursor(&mut self, x: f32, y: f32, actions: &mut Vec<InputAction>) {
        if let Some((lx, ly)) = self.last_emitted_cursor {
            let dx = x - lx;
            let dy = y - ly;
            if (dx * dx + dy * dy).sqrt() < self.cursor_deadzone {
                return;
            }
        }
        self.last_emitted_cursor = Some((x, y));
        actions.push(InputAction::MoveAbsolute { x, y });
    }

    fn update_finger_states(&mut self, crop: &[Vec3; 21]) -> (f32, [f32; 4]) {
        let palm_len = dist_2d(crop[WRIST], crop[MIDDLE_MCP]).max(10.0);

        let u_idx = self.index.update(crop, palm_len, INDEX_PIP, INDEX_TIP);
        let u_mid = self.middle.update(crop, palm_len, MIDDLE_PIP, MIDDLE_TIP);
        let u_rng = self.ring.update(crop, palm_len, RING_PIP, RING_TIP);
        let u_pnk = self.pinky.update(crop, palm_len, PINKY_PIP, PINKY_TIP);

        // 2D Thumb extension (splayed wide out to the side, clearly away from middle fingertip)
        let thumb_to_index = dist_2d(crop[THUMB_TIP], crop[INDEX_MCP]) / palm_len;
        let thumb_to_pinky = dist_2d(crop[THUMB_TIP], crop[PINKY_MCP]) / palm_len;
        let pinch_2d = dist_2d(crop[THUMB_TIP], crop[MIDDLE_TIP]) / palm_len;

        if self.thumb_extended {
            if thumb_to_index < 0.36 || thumb_to_pinky < 0.80 || pinch_2d < 0.55 {
                self.thumb_extended = false;
            }
        } else if thumb_to_index > 0.45 && thumb_to_pinky > 0.92 && pinch_2d > 0.70 {
            self.thumb_extended = true;
        }

        // Thumb + Middle pinch in 2D upright crop:
        // Case A ("OK-style" with ring or pinky extended): unambiguous intentional pinch.
        // Case B (1-finger pointing with ring & pinky closed): requires tight tip-to-tip
        //         contact closer to middle TIP than middle PIP and middle tip above palm center.
        let thumb_to_mid_pip = dist_2d(crop[THUMB_TIP], crop[MIDDLE_PIP]) / palm_len;
        let other_fingers_open = self.ring.extended || self.pinky.extended;

        let enter_pinch = if other_fingers_open {
            self.index.extended && pinch_2d < (self.pinch_threshold + 0.08)
        } else {
            let middle_above_palm = crop[MIDDLE_TIP].y < crop[MIDDLE_MCP].y + 0.15 * palm_len;
            self.index.extended
                && pinch_2d < self.pinch_threshold
                && pinch_2d < thumb_to_mid_pip * 0.80
                && middle_above_palm
        };

        let exit_pinch = pinch_2d > (self.pinch_threshold + 0.16);

        if self.pinch_active {
            if exit_pinch {
                self.pinch_active = false;
            }
        } else if enter_pinch {
            self.pinch_active = true;
        }

        (pinch_2d, [u_idx, u_mid, u_rng, u_pnk])
    }

    fn classify_pose(&self, pinch_dist: f32) -> RawPose {
        // 5 fingers splayed wide open & thumb clearly separated from middle -> Open Palm
        if self.thumb_extended
            && self.index.extended
            && self.middle.extended
            && self.ring.extended
            && self.pinky.extended
            && pinch_dist > 0.65
        {
            return RawPose::OpenPalm;
        }

        // All 4 main fingers closed -> Fist (left-click + drag)
        if !self.index.extended
            && !self.middle.extended
            && !self.ring.extended
            && !self.pinky.extended
        {
            return RawPose::Fist;
        }

        // Index + Middle extended, Ring + Pinky closed -> 2-finger scroll
        if self.index.extended
            && self.middle.extended
            && !self.ring.extended
            && !self.pinky.extended
        {
            return RawPose::TwoFingers;
        }

        // Index extended, Middle + Ring + Pinky closed -> 1-finger cursor move
        if self.index.extended
            && !self.middle.extended
            && !self.ring.extended
            && !self.pinky.extended
        {
            return RawPose::OneFinger;
        }

        RawPose::Neutral
    }

    fn reset_scroll(&mut self) {
        self.scroll_anchor_y = None;
        self.scroll_unlocked = false;
        self.scroll_accum = 0.0;
    }
}

#[inline]
fn dist_2d(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn map_active_axis(val: f32, margin: f32) -> f32 {
    let span = (1.0 - 2.0 * margin).max(0.05);
    ((val - margin) / span).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::roi::Vec2;
    use clap::Parser;

    fn test_config() -> Config {
        Config::parse_from([
            "jarvis",
            "--debounce-frames",
            "1",
            "--pause-hold-secs",
            "0.5",
            "--cursor-deadzone",
            "0.0",
        ])
    }

    /// Creates synthetic upright 224x224 crop landmarks (wrist at y=180, middle MCP at y=120 -> palm_len=60).
    fn make_hand(
        knuckle_x: f32,
        knuckle_y: f32,
        thumb_ext: bool,
        index_ext: bool,
        middle_ext: bool,
        ring_ext: bool,
        pinky_ext: bool,
        pinch_thumb_middle: bool,
    ) -> HandLandmarks {
        let mut crop = [Vec3::default(); 21];
        crop[WRIST] = Vec3::new(112.0, 180.0, 0.0);

        let build_finger = |c: &mut [Vec3; 21], x: f32, mcp: usize, ext: bool| {
            c[mcp] = Vec3::new(x, 120.0, 0.0);
            if ext {
                c[mcp + 1] = Vec3::new(x, 92.0, 0.0);
                c[mcp + 2] = Vec3::new(x, 70.0, 0.0);
                c[mcp + 3] = Vec3::new(x, 50.0, 0.0);
            } else {
                // Curled down toward palm (as seen in 2D even if curling toward webcam)
                c[mcp + 1] = Vec3::new(x, 114.0, -15.0);
                c[mcp + 2] = Vec3::new(x, 128.0, -20.0);
                c[mcp + 3] = Vec3::new(x, 140.0, -15.0);
            }
        };

        build_finger(&mut crop, 92.0, INDEX_MCP, index_ext);
        build_finger(&mut crop, 112.0, MIDDLE_MCP, middle_ext);
        build_finger(&mut crop, 132.0, 13, ring_ext);
        build_finger(&mut crop, 150.0, PINKY_MCP, pinky_ext);

        crop[2] = Vec3::new(82.0, 152.0, 0.0);
        if thumb_ext {
            crop[3] = Vec3::new(66.0, 136.0, 0.0);
            crop[THUMB_TIP] = Vec3::new(50.0, 120.0, 0.0);
        } else {
            // Thumb resting over curled middle PIP
            crop[3] = Vec3::new(96.0, 130.0, -12.0);
            crop[THUMB_TIP] = Vec3::new(110.0, 118.0, -15.0);
        }

        if pinch_thumb_middle {
            // Deliberate thumb + middle pinch (tips meet in front of hand)
            crop[MIDDLE_PIP] = Vec3::new(112.0, 96.0, -10.0);
            crop[MIDDLE_TIP] = Vec3::new(98.0, 110.0, -25.0);
            crop[THUMB_TIP] = Vec3::new(96.0, 112.0, -24.0);
        }

        let mut normalized = [Vec2::new(knuckle_x, knuckle_y); 21];
        normalized[INDEX_MCP] = Vec2::new(knuckle_x, knuckle_y);
        normalized[MIDDLE_MCP] = Vec2::new(knuckle_x + 0.04, knuckle_y);

        HandLandmarks {
            score: 0.99,
            handedness: 1.0,
            crop,
            pixels: [Vec3::default(); 21],
            normalized,
            world: [Vec3::default(); 21],
        }
    }

    #[test]
    fn one_finger_pointing_never_false_triggers_pinch_and_fist_drags_cleanly() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        let one = make_hand(0.5, 0.5, false, true, false, false, false, false);
        for i in 0..5 {
            let (acts, hud, _) = engine.update(Some(&one), t0 + Duration::from_millis(i * 33));
            assert_eq!(hud.mode, GestureMode::Move);
            assert!(!acts.contains(&InputAction::RightClick));
        }

        let fist = make_hand(0.6, 0.5, false, false, false, false, false, false);
        let (acts, hud, _) = engine.update(Some(&fist), t0 + Duration::from_millis(200));
        assert_eq!(hud.mode, GestureMode::Drag);
        assert_eq!(acts[0], InputAction::LeftDown);
        assert!(!acts.contains(&InputAction::RightClick));

        let (acts_brief, _, _) = engine.update(None, t0 + Duration::from_millis(240));
        assert!(acts_brief.is_empty());

        let (acts_lost, _, _) = engine.update(None, t0 + Duration::from_millis(450));
        assert_eq!(acts_lost, vec![InputAction::LeftUp]);
    }

    #[test]
    fn ok_style_thumb_middle_pinch_fires_right_click_and_never_pauses() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        // Arm with open hand (briefly, well below pause hold)
        let armed = make_hand(0.5, 0.5, true, true, true, true, true, false);
        let _ = engine.update(Some(&armed), t0);

        // Pinch thumb + middle while index, ring, pinky stay extended -> RightClick, NEVER pause!
        let pinch = make_hand(0.5, 0.5, false, true, false, true, true, true);
        let mut fired_right_click = false;
        for step in 1..=20 {
            let (acts, hud, _) = engine.update(Some(&pinch), t0 + Duration::from_millis(step * 33));
            if acts.contains(&InputAction::RightClick) {
                fired_right_click = true;
            }
            assert!(!hud.paused, "thumb+middle pinch must never trigger OpenPalm pause");
        }
        assert!(fired_right_click, "expected OK-style thumb+middle pinch to emit RightClick");
    }

    #[test]
    fn two_finger_scroll_activates_and_respects_deadzone() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        let h0 = make_hand(0.5, 0.50, false, true, true, false, false, false);
        let (a0, hud, _) = engine.update(Some(&h0), t0);
        assert_eq!(hud.mode, GestureMode::Scroll);
        assert!(a0.is_empty());

        let h1 = make_hand(0.5, 0.51, false, true, true, false, false, false);
        let (a1, _, _) = engine.update(Some(&h1), t0 + Duration::from_millis(33));
        assert!(a1.is_empty());

        let mut emitted_positive = false;
        for step in 1..=6 {
            let y = 0.50 - (step as f32) * 0.025;
            let h = make_hand(0.5, y, false, true, true, false, false, false);
            let (acts, _, _) = engine.update(Some(&h), t0 + Duration::from_millis(33 * (step + 1)));
            if acts.iter().any(|a| matches!(a, InputAction::ScrollHiRes(v) if *v > 0)) {
                emitted_positive = true;
            }
        }
        assert!(emitted_positive, "expected positive scroll ticks on upward 2-finger motion");
    }

    #[test]
    fn open_palm_toggles_pause_after_hold_delay() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();
        let palm = make_hand(0.5, 0.5, true, true, true, true, true, false);

        let mut toggled = false;
        for step in 0..20 {
            let (_, hud, _) = engine.update(Some(&palm), t0 + Duration::from_millis(step * 33));
            if hud.paused {
                toggled = true;
                break;
            }
        }
        assert!(toggled, "open palm should pause after hold delay");
    }
}
