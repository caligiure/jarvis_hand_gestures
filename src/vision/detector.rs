use super::roi::HandRoi;
use anyhow::{Context, Result};
use ort::execution_providers::CPUExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::path::Path;

const INPUT_SIZE: usize = 384;
const NUM_CLASSES: usize = 19;
const ROW_STRIDE: usize = 5 + NUM_CLASSES; // 24 = [tx, ty, tw, th, obj, cls0..cls18]
const SCORE_THRESHOLD: f32 = 0.30;
const NMS_IOU_THRESHOLD: f32 = 0.45;
const MAX_CANDIDATES: usize = 3;
const PAD_VAL: f32 = 114.0 / 255.0;

pub const HAGRID_CLASSES: [&str; NUM_CLASSES] = [
    "call",
    "dislike",
    "fist",
    "four",
    "like",
    "mute",
    "no_gesture",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inv",
    "rock",
    "stop",
    "stop_inv",
    "three",
    "three2",
    "two_up",
    "two_up_inv",
];

#[derive(Debug, Clone, Copy)]
pub struct HandBox {
    pub score: f32,
    #[allow(dead_code)]
    pub class_id: usize,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

impl HandBox {
    #[allow(dead_code)]
    pub fn class_name(&self) -> &'static str {
        HAGRID_CLASSES.get(self.class_id).copied().unwrap_or("hand")
    }

    /// Converts a detected hand bounding box into a square upright ROI for Stage 2.
    pub fn to_roi(&self, enlarge: f32, frame_w: u32, frame_h: u32) -> HandRoi {
        let max_dim = frame_w.max(frame_h) as f32;
        let size = (self.w.max(self.h) * enlarge).clamp(80.0, max_dim * 1.5);
        HandRoi {
            cx: self.cx,
            cy: self.cy,
            size,
            rotation: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GridCell {
    gx: f32,
    gy: f32,
    stride: f32,
}

/// Stage 1: YOLOX-tiny trained on HaGRID (19 hand poses: fist, one, peace, two_up, ok, palm, etc.)
/// running exclusively on CPU via ONNX Runtime.
pub struct YoloxHandDetector {
    session: Session,
    grid: Vec<GridCell>,
    input_buf: Vec<f32>,
}

impl YoloxHandDetector {
    pub fn load(model_path: &Path, cpu_threads: usize) -> Result<Self> {
        let session = Session::builder()
            .context("Failed to create ORT session builder for YOLOX hand detector")?
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .context("Failed to configure CPU execution provider for YOLOX hand detector")?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .context("Failed to set ORT optimization level")?
            .with_intra_threads(cpu_threads)
            .context("Failed to set ORT intra-op threads")?
            .with_inter_threads(1)
            .context("Failed to set ORT inter-op threads")?
            .commit_from_file(model_path)
            .with_context(|| {
                format!(
                    "Failed to load YOLOX hand detector ONNX model from {}",
                    model_path.display()
                )
            })?;

        let grid = build_yolox_grid();
        debug_assert_eq!(grid.len(), 3024);

        Ok(Self {
            session,
            grid,
            input_buf: vec![PAD_VAL; 3 * INPUT_SIZE * INPUT_SIZE],
        })
    }

    /// Runs YOLOX-tiny HaGRID on an RGB8 frame and returns up to `MAX_CANDIDATES`
    /// NMS-suppressed hand bounding boxes plus `(max_raw_score, best_class_name)`.
    pub fn detect(
        &mut self,
        rgb: &[u8],
        frame_w: u32,
        frame_h: u32,
    ) -> Result<(Vec<HandBox>, f32, &'static str)> {
        let scale = letterbox_rgb_to_nchw(
            rgb,
            frame_w as usize,
            frame_h as usize,
            INPUT_SIZE,
            &mut self.input_buf,
        );

        let input_tensor = TensorRef::from_array_view((
            [1usize, 3, INPUT_SIZE, INPUT_SIZE],
            self.input_buf.as_slice(),
        ))
        .context("Failed to build YOLOX input tensor")?;

        let outputs = self
            .session
            .run(ort::inputs!["input" => input_tensor])
            .context("YOLOX hand detector inference failed")?;

        let (_, out) = outputs["output"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract YOLOX output tensor")?;

        let inv_scale = 1.0 / scale;
        let mut candidates = Vec::new();
        let mut max_score = 0.0f32;
        let mut max_class = 0usize;

        for (i, cell) in self.grid.iter().enumerate() {
            let base = i * ROW_STRIDE;
            let obj = out[base + 4];
            if obj < 0.10 {
                continue;
            }

            let mut best_cls = 0usize;
            let mut best_cls_score = 0.0f32;
            for c in 0..NUM_CLASSES {
                let s = out[base + 5 + c];
                if s > best_cls_score {
                    best_cls_score = s;
                    best_cls = c;
                }
            }

            let score = obj * best_cls_score;
            if score > max_score {
                max_score = score;
                max_class = best_cls;
            }
            if score < SCORE_THRESHOLD {
                continue;
            }

            let cx = (cell.gx + out[base]) * cell.stride * inv_scale;
            let cy = (cell.gy + out[base + 1]) * cell.stride * inv_scale;
            let w = out[base + 2].clamp(-8.0, 8.0).exp() * cell.stride * inv_scale;
            let h = out[base + 3].clamp(-8.0, 8.0).exp() * cell.stride * inv_scale;

            if w < 24.0 || h < 24.0 {
                continue;
            }

            candidates.push(HandBox {
                score,
                class_id: best_cls,
                cx,
                cy,
                w,
                h,
            });
        }

        let best_label = HAGRID_CLASSES.get(max_class).copied().unwrap_or("-");
        if candidates.is_empty() {
            return Ok((Vec::new(), max_score, best_label));
        }

        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut results: Vec<HandBox> = Vec::with_capacity(MAX_CANDIDATES);

        for cand in candidates {
            if results.iter().all(|kept| iou(kept, &cand) < NMS_IOU_THRESHOLD) {
                results.push(cand);
                if results.len() >= MAX_CANDIDATES {
                    break;
                }
            }
        }

        Ok((results, max_score, best_label))
    }
}

fn build_yolox_grid() -> Vec<GridCell> {
    let mut cells = Vec::with_capacity(3024);
    for stride in [8usize, 16, 32] {
        let g = INPUT_SIZE / stride;
        for gy in 0..g {
            for gx in 0..g {
                cells.push(GridCell {
                    gx: gx as f32,
                    gy: gy as f32,
                    stride: stride as f32,
                });
            }
        }
    }
    cells
}

/// Top-left YOLOX letterbox: resizes RGB8 frame preserving aspect ratio into NCHW `[3, 384, 384]`
/// normalized to `[0.0, 1.0]` with `114/255` gray padding on bottom/right.
fn letterbox_rgb_to_nchw(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    out_size: usize,
    dst: &mut [f32],
) -> f32 {
    let plane = out_size * out_size;
    dst.fill(PAD_VAL);

    let scale = (out_size as f32 / src_w as f32).min(out_size as f32 / src_h as f32);
    let new_w = ((src_w as f32) * scale).round().clamp(1.0, out_size as f32) as usize;
    let new_h = ((src_h as f32) * scale).round().clamp(1.0, out_size as f32) as usize;

    let inv_scale = 1.0 / scale;
    let inv_255 = 1.0 / 255.0;
    let max_sx = src_w - 1;
    let max_sy = src_h - 1;

    for dy in 0..new_h {
        let sy_f = ((dy as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, max_sy as f32);
        let y0 = sy_f.floor() as usize;
        let y1 = (y0 + 1).min(max_sy);
        let fy = sy_f - y0 as f32;

        let dst_row = dy * out_size;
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

            let pix = dst_row + dx;
            for c in 0..3 {
                let v = rgb[i00 + c] as f32 * w00
                    + rgb[i10 + c] as f32 * w10
                    + rgb[i01 + c] as f32 * w01
                    + rgb[i11 + c] as f32 * w11;
                dst[c * plane + pix] = v * inv_255;
            }
        }
    }

    scale
}

fn iou(a: &HandBox, b: &HandBox) -> f32 {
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

    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    inter / (a.w * a.h + b.w * b.h - inter).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_exact_3024_yolox_grid_cells() {
        let grid = build_yolox_grid();
        assert_eq!(grid.len(), 3024);
        assert_eq!(grid[0].stride, 8.0);
        assert_eq!(grid[2304].stride, 16.0);
        assert_eq!(grid[2304 + 576].stride, 32.0);
    }
}
