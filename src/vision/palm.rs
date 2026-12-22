use super::roi::{PalmDetection, Vec2};
use anyhow::{Context, Result};
use ort::execution_providers::CPUExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::path::Path;

const INPUT_SIZE: usize = 192;
const NUM_ANCHORS: usize = 2016;
/// Permissive Stage 1 threshold so closed fists / 1-finger / 2-finger hands are proposed
/// and then strictly verified by Stage 2 (Hand Landmarker).
const SCORE_THRESHOLD: f32 = 0.22;
const NMS_IOU_THRESHOLD: f32 = 0.30;
const MAX_CANDIDATES: usize = 3;

#[derive(Debug, Clone, Copy)]
struct Anchor {
    cx: f32,
    cy: f32,
}

/// Stage 1: MediaPipe Palm Detector (192x192, 2016 anchors) running on CPU via ONNX Runtime.
pub struct PalmDetector {
    session: Session,
    anchors: Vec<Anchor>,
    input_buf: Vec<f32>,
}

impl PalmDetector {
    pub fn load(model_path: &Path, cpu_threads: usize) -> Result<Self> {
        let session = Session::builder()
            .context("Failed to create ORT session builder for palm detector")?
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .context("Failed to configure CPU execution provider for palm detector")?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .context("Failed to set ORT optimization level")?
            .with_intra_threads(cpu_threads)
            .context("Failed to set ORT intra-op threads")?
            .with_inter_threads(1)
            .context("Failed to set ORT inter-op threads")?
            .commit_from_file(model_path)
            .with_context(|| format!("Failed to load palm ONNX model from {}", model_path.display()))?;

        let anchors = generate_mediapipe_palm_anchors();
        debug_assert_eq!(anchors.len(), NUM_ANCHORS);

        Ok(Self {
            session,
            anchors,
            input_buf: vec![0.0; INPUT_SIZE * INPUT_SIZE * 3],
        })
    }

    /// Runs palm detection on an RGB8 frame and returns up to `MAX_CANDIDATES`
    /// NMS-suppressed palm detections sorted by score, along with the raw maximum palm score.
    pub fn detect(&mut self, rgb: &[u8], frame_w: u32, frame_h: u32) -> Result<(Vec<PalmDetection>, f32)> {
        let (scale, pad_x, pad_y) = letterbox_rgb_to_tensor(
            rgb,
            frame_w as usize,
            frame_h as usize,
            INPUT_SIZE,
            &mut self.input_buf,
        );

        let input_tensor = TensorRef::from_array_view(([1usize, INPUT_SIZE, INPUT_SIZE, 3], self.input_buf.as_slice()))
            .context("Failed to build palm detector input tensor")?;

        let outputs = self
            .session
            .run(ort::inputs!["input_1" => input_tensor])
            .context("Palm detector inference failed")?;

        // Identity: [1, 2016, 18], Identity_1: [1, 2016, 1]
        let (_, regs) = outputs["Identity"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract palm regressor tensor")?;
        let (_, logits) = outputs["Identity_1"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract palm score tensor")?;

        let mut candidates = Vec::new();
        let mut max_score = 0.0f32;
        let inv_size = 1.0 / (INPUT_SIZE as f32);
        let inv_scale = 1.0 / scale;

        for (i, anchor) in self.anchors.iter().enumerate() {
            let score = sigmoid(logits[i].clamp(-100.0, 100.0));
            if score > max_score {
                max_score = score;
            }
            if score < SCORE_THRESHOLD {
                continue;
            }

            let base = i * 18;
            let cx_norm = anchor.cx + regs[base] * inv_size;
            let cy_norm = anchor.cy + regs[base + 1] * inv_size;
            let w_norm = regs[base + 2] * inv_size;
            let h_norm = regs[base + 3] * inv_size;

            let cx = (cx_norm * INPUT_SIZE as f32 - pad_x) * inv_scale;
            let cy = (cy_norm * INPUT_SIZE as f32 - pad_y) * inv_scale;
            let w = (w_norm * INPUT_SIZE as f32) * inv_scale;
            let h = (h_norm * INPUT_SIZE as f32) * inv_scale;

            if w < 8.0 || h < 8.0 {
                continue;
            }

            let mut keypoints = [Vec2::default(); 7];
            for k in 0..7 {
                let kx_norm = anchor.cx + regs[base + 4 + k * 2] * inv_size;
                let ky_norm = anchor.cy + regs[base + 4 + k * 2 + 1] * inv_size;
                keypoints[k] = Vec2::new(
                    (kx_norm * INPUT_SIZE as f32 - pad_x) * inv_scale,
                    (ky_norm * INPUT_SIZE as f32 - pad_y) * inv_scale,
                );
            }

            candidates.push(PalmDetection {
                score,
                cx,
                cy,
                w,
                h,
                keypoints,
            });
        }

        if candidates.is_empty() {
            return Ok((Vec::new(), max_score));
        }

        // Weighted NMS returning up to MAX_CANDIDATES distinct clusters
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut used = vec![false; candidates.len()];
        let mut results = Vec::with_capacity(MAX_CANDIDATES);

        for i in 0..candidates.len() {
            if used[i] {
                continue;
            }
            let top = candidates[i];
            let mut weight_sum = 0.0f32;
            let mut acc_cx = 0.0f32;
            let mut acc_cy = 0.0f32;
            let mut acc_w = 0.0f32;
            let mut acc_h = 0.0f32;
            let mut acc_kp = [Vec2::default(); 7];

            for (j, c) in candidates.iter().enumerate() {
                if !used[j] && iou(&top, c) >= NMS_IOU_THRESHOLD {
                    used[j] = true;
                    let w = c.score;
                    weight_sum += w;
                    acc_cx += c.cx * w;
                    acc_cy += c.cy * w;
                    acc_w += c.w * w;
                    acc_h += c.h * w;
                    for k in 0..7 {
                        acc_kp[k].x += c.keypoints[k].x * w;
                        acc_kp[k].y += c.keypoints[k].y * w;
                    }
                }
            }

            if weight_sum > 0.0 {
                let inv_w = 1.0 / weight_sum;
                for kp in &mut acc_kp {
                    kp.x *= inv_w;
                    kp.y *= inv_w;
                }
                results.push(PalmDetection {
                    score: top.score,
                    cx: acc_cx * inv_w,
                    cy: acc_cy * inv_w,
                    w: acc_w * inv_w,
                    h: acc_h * inv_w,
                    keypoints: acc_kp,
                });
                if results.len() >= MAX_CANDIDATES {
                    break;
                }
            }
        }

        Ok((results, max_score))
    }
}

/// Generates the exact 2016 MediaPipe SSD palm anchors for 192x192 input:
/// - Stride 8  (24x24 grid, 2 anchors/cell) = 1152
/// - Stride 16 (12x12 grid, 6 anchors/cell) = 864
fn generate_mediapipe_palm_anchors() -> Vec<Anchor> {
    let mut anchors = Vec::with_capacity(NUM_ANCHORS);
    for (grid, per_cell) in [(24usize, 2usize), (12usize, 6usize)] {
        let inv = 1.0 / (grid as f32);
        for y in 0..grid {
            let cy = (y as f32 + 0.5) * inv;
            for x in 0..grid {
                let cx = (x as f32 + 0.5) * inv;
                for _ in 0..per_cell {
                    anchors.push(Anchor { cx, cy });
                }
            }
        }
    }
    anchors
}

/// Letterboxes an RGB8 image into a square `[out_size, out_size, 3]` NHWC float32 tensor in `[0.0, 1.0]`.
/// Returns `(scale, pad_x, pad_y)` in output-pixel units.
fn letterbox_rgb_to_tensor(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    out_size: usize,
    dst: &mut [f32],
) -> (f32, f32, f32) {
    dst.fill(0.0);

    let scale = (out_size as f32 / src_w as f32).min(out_size as f32 / src_h as f32);
    let new_w = ((src_w as f32) * scale).round().clamp(1.0, out_size as f32) as usize;
    let new_h = ((src_h as f32) * scale).round().clamp(1.0, out_size as f32) as usize;
    let pad_x = (out_size - new_w) / 2;
    let pad_y = (out_size - new_h) / 2;

    let inv_scale = 1.0 / scale;
    let inv_255 = 1.0 / 255.0;
    let max_sx = src_w - 1;
    let max_sy = src_h - 1;

    for dy in 0..new_h {
        let sy_f = ((dy as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, max_sy as f32);
        let y0 = sy_f.floor() as usize;
        let y1 = (y0 + 1).min(max_sy);
        let fy = sy_f - y0 as f32;

        let dst_row = (pad_y + dy) * out_size;
        let src_row0 = y0 * src_w;
        let src_row1 = y1 * src_w;

        for dx in 0..new_w {
            let sx_f = ((dx as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, max_sx as f32);
            let x0 = sx_f.floor() as usize;
            let x1 = (x0 + 1).min(max_sx);
            let fx = sx_f - x0 as f32;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let i00 = (src_row0 + x0) * 3;
            let i10 = (src_row0 + x1) * 3;
            let i01 = (src_row1 + x0) * 3;
            let i11 = (src_row1 + x1) * 3;

            let out_idx = (dst_row + pad_x + dx) * 3;
            for c in 0..3 {
                let v = rgb[i00 + c] as f32 * w00
                    + rgb[i10 + c] as f32 * w10
                    + rgb[i01 + c] as f32 * w01
                    + rgb[i11 + c] as f32 * w11;
                dst[out_idx + c] = v * inv_255;
            }
        }
    }

    (scale, pad_x as f32, pad_y as f32)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn iou(a: &PalmDetection, b: &PalmDetection) -> f32 {
    let ax1 = a.cx - a.w * 0.5;
    let ay1 = a.cy - a.h * 0.5;
    let ax2 = a.cx + a.w * 0.5;
    let ay2 = a.cy + a.h * 0.5;

    let bx1 = b.cx - b.w * 0.5;
    let by1 = b.cy - b.h * 0.5;
    let bx2 = b.cx + b.w * 0.5;
    let by2 = b.cy + b.h * 0.5;

    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);

    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = a.w * a.h;
    let area_b = b.w * b.h;
    inter / (area_a + area_b - inter).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_exact_2016_anchors() {
        let anchors = generate_mediapipe_palm_anchors();
        assert_eq!(anchors.len(), 2016);
        assert!((anchors[0].cx - 0.5 / 24.0).abs() < 1e-6);
        assert!((anchors[1152].cx - 0.5 / 12.0).abs() < 1e-6);
    }
}
