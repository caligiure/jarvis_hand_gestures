pub mod detector;
pub mod landmark;
pub mod roi;

use anyhow::Result;
use detector::YoloxHandDetector;
use landmark::{HandLandmarker, HandLandmarks};
use roi::{HandRoi, roi_from_landmarks, smooth_roi};
use std::path::Path;

const MIN_TRACKING_CONFIDENCE: f32 = 0.42;
const MIN_ACQUIRE_CONFIDENCE: f32 = 0.48;
const MIN_HAND_ROI_SIZE: f32 = 80.0;

/// Outcome of processing a single frame through the 2-stage vision pipeline.
pub struct TrackOutput {
    pub landmarks: Option<HandLandmarks>,
    pub used_detector: bool,
    pub detector_score: f32,
    pub detector_label: &'static str,
    pub best_stage2_score: f32,
    pub roi: Option<HandRoi>,
}

/// Modular 2-stage hand tracker (CPU-only):
/// - Stage 1: HaGRID YOLOX-tiny full-hand detector (detects fists, 1-finger, 2-finger,
///   pinch, open palm, dim lighting) — runs ONLY when acquiring or re-acquiring the hand.
/// - Stage 2: MediaPipe Hand Landmark `full` (21 2D/3D landmarks) — runs directly on the
///   tracked ROI at ~5ms/frame with enlarged-ROI recovery before falling back to Stage 1.
pub struct HandTracker {
    detector: YoloxHandDetector,
    hand_landmarker: HandLandmarker,
    tracked_roi: Option<HandRoi>,
}

impl HandTracker {
    pub fn load(detector_model: &Path, landmark_model: &Path, cpu_threads: usize) -> Result<Self> {
        let detector = YoloxHandDetector::load(detector_model, cpu_threads)?;
        let hand_landmarker = HandLandmarker::load(landmark_model, cpu_threads)?;
        Ok(Self {
            detector,
            hand_landmarker,
            tracked_roi: None,
        })
    }

    pub fn process(&mut self, rgb: &[u8], frame_w: u32, frame_h: u32) -> Result<TrackOutput> {
        let mut best_stage2_score = 0.0f32;

        // 1. Fast path: reuse tracked ROI from previous frame (Stage 2 only, ~5ms)
        if let Some(roi) = self.tracked_roi {
            let result = self.hand_landmarker.predict(rgb, frame_w, frame_h, roi)?;
            best_stage2_score = best_stage2_score.max(result.score);
            if result.score >= MIN_TRACKING_CONFIDENCE {
                let next_roi = roi_from_landmarks(&result.pixels, frame_w, frame_h);
                if next_roi.size >= MIN_HAND_ROI_SIZE {
                    let smoothed = smooth_roi(roi, next_roi);
                    self.tracked_roi = Some(smoothed);
                    return Ok(TrackOutput {
                        landmarks: Some(result),
                        used_detector: false,
                        detector_score: 0.0,
                        detector_label: "-",
                        best_stage2_score,
                        roi: Some(smoothed),
                    });
                }
            }

            // 2. Fast recovery: retry Stage 2 on a 1.35x wider ROI at the same center
            let max_dim = frame_w.max(frame_h) as f32;
            let wide_roi = HandRoi {
                size: (roi.size * 1.35).min(max_dim * 1.5),
                ..roi
            };
            let retry = self.hand_landmarker.predict(rgb, frame_w, frame_h, wide_roi)?;
            best_stage2_score = best_stage2_score.max(retry.score);
            if retry.score >= MIN_TRACKING_CONFIDENCE {
                let next_roi = roi_from_landmarks(&retry.pixels, frame_w, frame_h);
                if next_roi.size >= MIN_HAND_ROI_SIZE {
                    self.tracked_roi = Some(next_roi);
                    return Ok(TrackOutput {
                        landmarks: Some(retry),
                        used_detector: false,
                        detector_score: 0.0,
                        detector_label: "-",
                        best_stage2_score,
                        roi: Some(next_roi),
                    });
                }
            }

            self.tracked_roi = None;
        }

        // 3. Acquisition path: Stage 1 HaGRID YOLOX-tiny full-hand detector -> Stage 2 landmarks
        let (boxes, det_score, det_label) = self.detector.detect(rgb, frame_w, frame_h)?;
        let mut best: Option<(HandLandmarks, HandRoi)> = None;

        for hbox in &boxes {
            // Try standard 1.65x crop first; if marginal, also probe a slightly wider 2.0x crop
            for enlarge in [1.65f32, 2.05f32] {
                let roi = hbox.to_roi(enlarge, frame_w, frame_h);
                let result = self.hand_landmarker.predict(rgb, frame_w, frame_h, roi)?;
                best_stage2_score = best_stage2_score.max(result.score);
                if result.score >= MIN_ACQUIRE_CONFIDENCE {
                    let next_roi = roi_from_landmarks(&result.pixels, frame_w, frame_h);
                    if next_roi.size >= MIN_HAND_ROI_SIZE {
                        let better = best
                            .as_ref()
                            .map(|(b, _)| result.score > b.score)
                            .unwrap_or(true);
                        if better {
                            best = Some((result, next_roi));
                        }
                        break;
                    }
                }
            }
        }

        if let Some((lm, next_roi)) = best {
            self.tracked_roi = Some(next_roi);
            Ok(TrackOutput {
                landmarks: Some(lm),
                used_detector: true,
                detector_score: det_score,
                detector_label: det_label,
                best_stage2_score,
                roi: Some(next_roi),
            })
        } else {
            self.tracked_roi = None;
            Ok(TrackOutput {
                landmarks: None,
                used_detector: true,
                detector_score: det_score,
                detector_label: det_label,
                best_stage2_score,
                roi: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn loads_yolox_and_landmark_models_and_runs_dummy_frame_on_cpu() {
        let det = Path::new("models/hand_detector_yolox_hagrid.onnx");
        let lm = Path::new("models/hand_landmark_full.onnx");
        if !det.exists() || !lm.exists() {
            return;
        }
        let mut tracker = HandTracker::load(det, lm, 4).expect("models should load on CPU");
        let blank = vec![0u8; 640 * 480 * 3];
        let t0 = Instant::now();
        let res = tracker.process(&blank, 640, 480).expect("inference should succeed");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("YOLOX-tiny HaGRID Stage 1 CPU inference time: {ms:.2} ms");
        assert!(res.landmarks.is_none());
    }
}
