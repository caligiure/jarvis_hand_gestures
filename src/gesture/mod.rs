pub mod filter;

use crate::config::Config;
use crate::vision::landmark::HandLandmarks;
use crate::vision::roi::Vec3;
use filter::OneEuroFilter2D;
use std::time::{Duration, Instant};

/// MediaPipe hand landmark indices.
const WRIST: usize = 0;
const THUMB_MCP: usize = 2;
const THUMB_IP: usize = 3;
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
    Idle,
    /// Frequent gesture: Open palm -> cursor movement.
    Move,
    /// Frequent gesture: Closed fist -> left button held (click & drag).
    Drag,
    /// Special function charging or fired: Thumb + Index held -> right click.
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
    /// Reserved for future re-enabling of 2-finger vertical scroll.
    #[allow(dead_code)]
    ScrollHiRes(i32),
}

/// Snapshot sent to the Wayland JARVIS HUD overlay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudSnapshot {
    pub mode: GestureMode,
    pub hand_detected: bool,
    /// `[0.0..=1.0]` fill progress for the circular JARVIS special-function hold ring.
    pub special_progress: f32,
}

/// Diagnostic snapshot printed when `--debug` is enabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct GestureDebug {
    /// Binary extension state `[Thumb, Index, Middle, Ring, Pinky]`.
    pub fingers: [bool; 5],
    /// Normalized 2D height `(pip.y - tip.y) / palm_len` for `[Index, Middle, Ring, Pinky]`.
    pub up_ratios: [f32; 4],
    /// Hand confidence score from Stage 2.
    pub hand_score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawPose {
    /// Frequent: Open palm (all 4 main fingers extended) -> cursor move.
    OpenPalm,
    /// Frequent: Closed fist (all 4 main fingers closed) -> left click / drag.
    Fist,
    /// Special: Thumb + Index extended, Middle + Ring + Pinky closed -> right click after hold.
    ThumbIndex,
    /// Any other intermediate or disabled pose.
    Neutral,
}

/// Binary finger extension state evaluated in 2D canonical upright crop space
/// (immune to noisy monocular Z-depth estimation when curling fingers toward the webcam).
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
    special_hold_secs: f32,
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

    // Frequent-pose debouncing
    candidate_pose: RawPose,
    candidate_frames: u32,
    confirmed_pose: RawPose,

    // Drag (left button) state
    dragging: bool,
    hand_lost_since: Option<Instant>,

    // Special-function hold timer (Thumb + Index -> RightClick)
    special_hold: f32,
    special_latched: bool,
    last_right_click: Option<Instant>,
    right_click_flash_until: Option<Instant>,

    last_update: Option<Instant>,
}

impl GestureEngine {
    pub fn new(cfg: &Config) -> Self {
        Self {
            active_margin_x: cfg.active_margin_x.clamp(0.0, 0.42),
            active_margin_y: cfg.active_margin_y.clamp(0.0, 0.42),
            cursor_deadzone: cfg.cursor_deadzone.max(0.0),
            special_hold_secs: cfg.special_hold_secs.max(0.2),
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

            candidate_pose: RawPose::Neutral,
            candidate_frames: 0,
            confirmed_pose: RawPose::Neutral,

            dragging: false,
            hand_lost_since: None,

            special_hold: 0.0,
            special_latched: false,
            last_right_click: None,
            right_click_flash_until: None,

            last_update: None,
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
            // Hand lost: decay special hold ring and auto-release left button after grace period.
            self.special_hold = (self.special_hold - dt * 3.0).max(0.0);
            if self.special_hold == 0.0 {
                self.special_latched = false;
            }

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
                mode: if self.dragging {
                    GestureMode::Drag
                } else {
                    GestureMode::Idle
                },
                hand_detected: false,
                special_progress: (self.special_hold / self.special_hold_secs).clamp(0.0, 1.0),
            };
            return (actions, hud, dbg);
        };

        self.hand_lost_since = None;
        dbg.hand_score = lm.score;

        // 1. Update binary 2D upright-crop finger states
        let up_ratios = self.update_finger_states(&lm.crop);
        dbg.fingers = [
            self.thumb_extended,
            self.index.extended,
            self.middle.extended,
            self.ring.extended,
            self.pinky.extended,
        ];
        dbg.up_ratios = up_ratios;

        // 2. Classify raw pose (only the 3 active poses: OpenPalm, Fist, ThumbIndex)
        let raw_pose = self.classify_pose();

        // 3. Debounce frequent pose transitions
        if raw_pose == self.candidate_pose {
            self.candidate_frames = self.candidate_frames.saturating_add(1);
        } else {
            self.candidate_pose = raw_pose;
            self.candidate_frames = 1;
        }
        if self.candidate_frames >= self.debounce_frames {
            self.confirmed_pose = self.candidate_pose;
        }

        // 4. Special function: Thumb + Index held for `special_hold_secs` -> single RightClick.
        //    Prevents accidental triggers during quick transitions between OpenPalm and Fist.
        if raw_pose == RawPose::ThumbIndex {
            if !self.special_latched {
                self.special_hold = (self.special_hold + dt).min(self.special_hold_secs);
                let cooldown_ok = self
                    .last_right_click
                    .map(|t| now.saturating_duration_since(t) >= self.right_click_cooldown)
                    .unwrap_or(true);
                if self.special_hold >= self.special_hold_secs && cooldown_ok {
                    self.special_latched = true;
                    self.last_right_click = Some(now);
                    self.right_click_flash_until = Some(now + Duration::from_millis(280));
                    actions.push(InputAction::RightClick);
                }
            }
        } else {
            self.special_hold = (self.special_hold - dt * 3.0).max(0.0);
            if self.special_hold == 0.0 {
                self.special_latched = false;
            }
        }

        let special_progress = if self.special_latched {
            1.0
        } else {
            (self.special_hold / self.special_hold_secs).clamp(0.0, 1.0)
        };

        // 5. Track cursor using stable Index MCP knuckle (landmark 5) + active ROI + One Euro Filter
        let knuckle = lm.normalized[INDEX_MCP];
        let mapped_x = map_active_axis(knuckle.x, self.active_margin_x);
        let mapped_y = map_active_axis(knuckle.y, self.active_margin_y);
        let (smooth_x, smooth_y) = self.cursor_filter.filter(mapped_x, mapped_y, dt);

        // 6. Execute confirmed mode
        match self.confirmed_pose {
            RawPose::OpenPalm => {
                if self.dragging {
                    self.dragging = false;
                    actions.push(InputAction::LeftUp);
                }
                self.maybe_emit_cursor(smooth_x, smooth_y, &mut actions);
            }
            RawPose::Fist => {
                if !self.dragging {
                    self.dragging = true;
                    actions.push(InputAction::LeftDown);
                }
                self.maybe_emit_cursor(smooth_x, smooth_y, &mut actions);
            }
            RawPose::ThumbIndex | RawPose::Neutral => {
                // Freeze cursor while holding special pose (or in neutral) and release drag cleanly
                if self.dragging {
                    self.dragging = false;
                    actions.push(InputAction::LeftUp);
                }
            }
        }

        let right_click_flash = self
            .right_click_flash_until
            .map(|until| now < until)
            .unwrap_or(false);

        let mode = if right_click_flash || raw_pose == RawPose::ThumbIndex {
            GestureMode::RightClick
        } else {
            match self.confirmed_pose {
                RawPose::OpenPalm => GestureMode::Move,
                RawPose::Fist => GestureMode::Drag,
                RawPose::ThumbIndex => GestureMode::RightClick,
                RawPose::Neutral => GestureMode::Idle,
            }
        };

        (
            actions,
            HudSnapshot {
                mode,
                hand_detected: true,
                special_progress,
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

    fn update_finger_states(&mut self, crop: &[Vec3; 21]) -> [f32; 4] {
        let palm_len = dist_2d(crop[WRIST], crop[MIDDLE_MCP]).max(10.0);

        let u_idx = self.index.update(crop, palm_len, INDEX_PIP, INDEX_TIP);
        let u_mid = self.middle.update(crop, palm_len, MIDDLE_PIP, MIDDLE_TIP);
        let u_rng = self.ring.update(crop, palm_len, RING_PIP, RING_TIP);
        let u_pnk = self.pinky.update(crop, palm_len, PINKY_PIP, PINKY_TIP);

        // 2D Thumb extension in canonical upright crop (detects thumb clearly splayed open for "L" pose)
        let thumb_to_index = dist_2d(crop[THUMB_TIP], crop[INDEX_MCP]) / palm_len;
        let thumb_to_pinky = dist_2d(crop[THUMB_TIP], crop[PINKY_MCP]) / palm_len;
        let d_thumb_mcp_ip = dist_2d(crop[THUMB_MCP], crop[THUMB_IP]).max(1.0);
        let d_thumb_mcp_tip = dist_2d(crop[THUMB_MCP], crop[THUMB_TIP]);
        let thumb_straight = d_thumb_mcp_tip / d_thumb_mcp_ip;

        if self.thumb_extended {
            if thumb_to_index < 0.35 || thumb_to_pinky < 0.78 || thumb_straight < 1.20 {
                self.thumb_extended = false;
            }
        } else if thumb_to_index > 0.45 && thumb_to_pinky > 0.90 && thumb_straight > 1.35 {
            self.thumb_extended = true;
        }

        [u_idx, u_mid, u_rng, u_pnk]
    }

    fn classify_pose(&self) -> RawPose {
        // Frequent 1: Open palm (all 4 main fingers extended) -> cursor movement
        if self.index.extended
            && self.middle.extended
            && self.ring.extended
            && self.pinky.extended
        {
            return RawPose::OpenPalm;
        }

        // Frequent 2: Closed fist (all 4 main fingers closed) -> left click + drag
        if !self.index.extended
            && !self.middle.extended
            && !self.ring.extended
            && !self.pinky.extended
        {
            return RawPose::Fist;
        }

        // Special: Thumb + Index extended ("L" pose), Middle + Ring + Pinky closed -> right click (after hold)
        if self.thumb_extended
            && self.index.extended
            && !self.middle.extended
            && !self.ring.extended
            && !self.pinky.extended
        {
            return RawPose::ThumbIndex;
        }

        RawPose::Neutral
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
            "--special-hold-secs",
            "0.8",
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
                c[mcp + 1] = Vec3::new(x, 114.0, -15.0);
                c[mcp + 2] = Vec3::new(x, 128.0, -20.0);
                c[mcp + 3] = Vec3::new(x, 140.0, -15.0);
            }
        };

        build_finger(&mut crop, 92.0, INDEX_MCP, index_ext);
        build_finger(&mut crop, 112.0, MIDDLE_MCP, middle_ext);
        build_finger(&mut crop, 132.0, 13, ring_ext);
        build_finger(&mut crop, 150.0, PINKY_MCP, pinky_ext);

        crop[THUMB_MCP] = Vec3::new(82.0, 152.0, 0.0);
        if thumb_ext {
            crop[THUMB_IP] = Vec3::new(66.0, 136.0, 0.0);
            crop[THUMB_TIP] = Vec3::new(48.0, 120.0, 0.0);
        } else {
            crop[THUMB_IP] = Vec3::new(96.0, 130.0, -12.0);
            crop[THUMB_TIP] = Vec3::new(110.0, 122.0, -15.0);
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
    fn open_palm_moves_cursor_and_fist_clicks_drags_and_releases() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        let palm = make_hand(0.5, 0.5, true, true, true, true, true);
        let (acts, hud, _) = engine.update(Some(&palm), t0);
        assert_eq!(hud.mode, GestureMode::Move);
        assert!(matches!(acts.as_slice(), [InputAction::MoveAbsolute { .. }]));

        let fist = make_hand(0.6, 0.5, false, false, false, false, false);
        let (acts, hud, _) = engine.update(Some(&fist), t0 + Duration::from_millis(33));
        assert_eq!(hud.mode, GestureMode::Drag);
        assert_eq!(acts[0], InputAction::LeftDown);
        assert!(matches!(acts[1], InputAction::MoveAbsolute { .. }));

        // Brief single missed frame stays inside grace period
        let (acts_brief, _, _) = engine.update(None, t0 + Duration::from_millis(66));
        assert!(acts_brief.is_empty());

        // Past grace period -> LeftUp emitted automatically
        let (acts_lost, _, _) = engine.update(None, t0 + Duration::from_millis(300));
        assert_eq!(acts_lost, vec![InputAction::LeftUp]);
    }

    #[test]
    fn brief_thumb_index_transition_does_not_fire_right_click() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        let palm = make_hand(0.5, 0.5, true, true, true, true, true);
        let _ = engine.update(Some(&palm), t0);

        // Transitional Thumb+Index for ~165ms (5 frames) -> way below 0.8s hold
        let l_pose = make_hand(0.5, 0.5, true, true, false, false, false);
        for step in 1..=5 {
            let (acts, hud, _) = engine.update(Some(&l_pose), t0 + Duration::from_millis(step * 33));
            assert!(!acts.contains(&InputAction::RightClick));
            assert!(hud.special_progress > 0.0 && hud.special_progress < 0.5);
        }

        // Complete transition into Fist -> LeftDown fires cleanly, no RightClick
        let fist = make_hand(0.5, 0.5, false, false, false, false, false);
        let (acts, hud, _) = engine.update(Some(&fist), t0 + Duration::from_millis(200));
        assert_eq!(hud.mode, GestureMode::Drag);
        assert!(acts.contains(&InputAction::LeftDown));
        assert!(!acts.contains(&InputAction::RightClick));
    }

    #[test]
    fn held_thumb_index_fires_single_right_click_after_hold_delay() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        let l_pose = make_hand(0.5, 0.5, true, true, false, false, false);
        let mut right_clicks = 0;

        // Hold for 35 frames (~1.15s > 0.8s hold)
        for step in 0..35 {
            let (acts, hud, _) = engine.update(Some(&l_pose), t0 + Duration::from_millis(step * 33));
            assert_eq!(hud.mode, GestureMode::RightClick);
            // Cursor must stay frozen while holding special pose
            assert!(!acts.iter().any(|a| matches!(a, InputAction::MoveAbsolute { .. })));
            if acts.contains(&InputAction::RightClick) {
                right_clicks += 1;
            }
        }
        assert_eq!(right_clicks, 1, "holding Thumb+Index must emit exactly one RightClick");
    }

    #[test]
    fn disabled_gestures_remain_idle() {
        let mut engine = GestureEngine::new(&test_config());
        let t0 = Instant::now();

        // Two fingers (scroll disabled for now) -> Idle, no actions
        let two = make_hand(0.5, 0.5, false, true, true, false, false);
        let (acts, hud, _) = engine.update(Some(&two), t0);
        assert_eq!(hud.mode, GestureMode::Idle);
        assert!(acts.is_empty());
    }
}
