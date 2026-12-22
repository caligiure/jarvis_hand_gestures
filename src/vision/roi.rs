use std::f32::consts::{FRAC_PI_2, PI};

#[derive(Debug, Clone, Copy, Default)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    #[allow(dead_code)]
    pub z: f32,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

/// Oriented square region of interest (ROI) in frame pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct HandRoi {
    pub cx: f32,
    pub cy: f32,
    pub size: f32,
    /// Clockwise rotation in radians aligning wrist->middle_mcp straight up (-Y).
    pub rotation: f32,
}

/// Output of a legacy palm detector in frame pixel coordinates.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct PalmDetection {
    pub score: f32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    /// 7 MediaPipe palm keypoints (0 = wrist center, 2 = middle finger MCP).
    pub keypoints: [Vec2; 7],
}

#[inline]
pub fn normalize_angle(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle < -PI {
        angle += 2.0 * PI;
    }
    angle
}

/// Converts a Stage 1 palm detection into an oriented square Hand ROI for Stage 2,
/// matching OpenCV Zoo's `mp_handpose.py` geometry (tight rotated bbox of the 7 palm
/// keypoints, shifted by `[0, -0.4]` and enlarged by `3.0x`).
#[allow(dead_code)]
pub fn roi_from_palm(palm: &PalmDetection, frame_w: u32, frame_h: u32) -> HandRoi {
    let wrist = palm.keypoints[0];
    let middle_mcp = palm.keypoints[2];

    let rotation =
        normalize_angle((middle_mcp.y - wrist.y).atan2(middle_mcp.x - wrist.x) + FRAC_PI_2);

    let cos_r = rotation.cos();
    let sin_r = rotation.sin();

    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;

    for kp in &palm.keypoints {
        let u = kp.x * cos_r + kp.y * sin_r;
        let v = -kp.x * sin_r + kp.y * cos_r;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }

    let kp_w = (max_u - min_u).max(16.0);
    let kp_h = (max_v - min_v).max(16.0);
    let mid_u = 0.5 * (min_u + max_u);
    let mid_v = 0.5 * (min_v + max_v);

    // Shift upward along the hand axis by -0.4 * kp_h and enlarge by 3.0x (matches mp_handpose.py)
    let shifted_v = mid_v - 0.4 * kp_h;
    let cx = mid_u * cos_r - shifted_v * sin_r;
    let cy = mid_u * sin_r + shifted_v * cos_r;

    let max_dim = frame_w.max(frame_h) as f32;
    let size = (kp_w.max(kp_h) * 3.0)
        .max(palm.w.max(palm.h) * 2.2)
        .clamp(64.0, max_dim * 1.5);

    HandRoi {
        cx,
        cy,
        size,
        rotation,
    }
}

/// Computes the next frame's oriented square Hand ROI directly from the 21 Stage 2
/// landmarks in frame pixel coordinates (enables continuous Stage-2-only tracking).
pub fn roi_from_landmarks(landmarks_px: &[Vec3; 21], frame_w: u32, frame_h: u32) -> HandRoi {
    let wrist = landmarks_px[0];
    let middle_mcp = landmarks_px[9];
    let rotation =
        normalize_angle((middle_mcp.y - wrist.y).atan2(middle_mcp.x - wrist.x) + FRAC_PI_2);

    let cos_r = rotation.cos();
    let sin_r = rotation.sin();

    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;

    for lm in landmarks_px {
        let u = lm.x * cos_r + lm.y * sin_r;
        let v = -lm.x * sin_r + lm.y * cos_r;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }

    let mid_u = 0.5 * (min_u + max_u);
    let mid_v = 0.5 * (min_v + max_v);
    let span = (max_u - min_u).max(max_v - min_v).max(24.0);

    // Anchor minimum ROI size to palm bone length (wrist -> middle MCP) so closing
    // into a fist never shrinks the crop too tightly.
    let palm_dx = middle_mcp.x - wrist.x;
    let palm_dy = middle_mcp.y - wrist.y;
    let palm_len = (palm_dx * palm_dx + palm_dy * palm_dy).sqrt().max(20.0);

    // Keep crop centered on the 21 landmarks (no progressive upward drift) with
    // OpenCV Zoo's 1.65x enlargement factor so the hand fills the 224x224 crop properly.
    let cx = mid_u * cos_r - mid_v * sin_r;
    let cy = mid_u * sin_r + mid_v * cos_r;

    let max_dim = frame_w.max(frame_h) as f32;
    let size = (span * 1.65).max(palm_len * 2.5).clamp(64.0, max_dim * 1.5);

    HandRoi {
        cx,
        cy,
        size,
        rotation,
    }
}

/// Smooths only scale & rotation of the tracking ROI across frames while keeping
/// center `(cx, cy)` zero-lag so fast hand motions never escape the crop.
pub fn smooth_roi(prev: HandRoi, next: HandRoi) -> HandRoi {
    let a_scale = 0.50;
    let a_rot = 0.50;

    let d_rot = normalize_angle(next.rotation - prev.rotation);
    HandRoi {
        cx: next.cx,
        cy: next.cy,
        size: prev.size + a_scale * (next.size - prev.size),
        rotation: normalize_angle(prev.rotation + a_rot * d_rot),
    }
}

/// Samples an oriented square ROI from an RGB8 frame using bilinear interpolation
/// into a preallocated `[out_size, out_size, 3]` NHWC float32 buffer normalized to `[0.0, 1.0]`.
pub fn warp_roi_to_tensor(
    rgb: &[u8],
    frame_w: usize,
    frame_h: usize,
    roi: HandRoi,
    out_size: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), out_size * out_size * 3);

    let cos_r = roi.rotation.cos();
    let sin_r = roi.rotation.sin();
    let inv_out = 1.0 / (out_size as f32);
    let inv_255 = 1.0 / 255.0;

    let max_x = (frame_w as isize) - 1;
    let max_y = (frame_h as isize) - 1;

    for py in 0..out_size {
        let v = ((py as f32 + 0.5) * inv_out - 0.5) * roi.size;
        let row_base_x = roi.cx - v * sin_r;
        let row_base_y = roi.cy + v * cos_r;

        for px in 0..out_size {
            let u = ((px as f32 + 0.5) * inv_out - 0.5) * roi.size;
            let sx = row_base_x + u * cos_r;
            let sy = row_base_y + u * sin_r;

            let out_idx = (py * out_size + px) * 3;
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;

            if x0 < -1 || y0 < -1 || x0 > max_x || y0 > max_y {
                dst[out_idx] = 0.0;
                dst[out_idx + 1] = 0.0;
                dst[out_idx + 2] = 0.0;
                continue;
            }

            let fx = sx - (x0 as f32);
            let fy = sy - (y0 as f32);
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let p00 = sample_rgb_zero_pad(rgb, frame_w, frame_h, x0, y0);
            let p10 = sample_rgb_zero_pad(rgb, frame_w, frame_h, x0 + 1, y0);
            let p01 = sample_rgb_zero_pad(rgb, frame_w, frame_h, x0, y0 + 1);
            let p11 = sample_rgb_zero_pad(rgb, frame_w, frame_h, x0 + 1, y0 + 1);

            for c in 0..3 {
                let val = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
                dst[out_idx + c] = val * inv_255;
            }
        }
    }
}

#[inline]
fn sample_rgb_zero_pad(rgb: &[u8], w: usize, h: usize, x: isize, y: isize) -> [f32; 3] {
    if x < 0 || y < 0 || (x as usize) >= w || (y as usize) >= h {
        return [0.0, 0.0, 0.0];
    }
    let idx = ((y as usize) * w + (x as usize)) * 3;
    [rgb[idx] as f32, rgb[idx + 1] as f32, rgb[idx + 2] as f32]
}

/// Projects a landmark `(lx, ly, lz)` predicted in crop space `[0..crop_size]`
/// back into frame pixel coordinates.
#[inline]
pub fn project_crop_landmark(lx: f32, ly: f32, lz: f32, crop_size: f32, roi: HandRoi) -> Vec3 {
    let u = (lx / crop_size - 0.5) * roi.size;
    let v = (ly / crop_size - 0.5) * roi.size;
    let cos_r = roi.rotation.cos();
    let sin_r = roi.rotation.sin();

    Vec3::new(
        roi.cx + u * cos_r - v * sin_r,
        roi.cy + u * sin_r + v * cos_r,
        (lz / crop_size) * roi.size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_projection_center_and_rotation_roundtrip() {
        let roi = HandRoi {
            cx: 320.0,
            cy: 240.0,
            size: 200.0,
            rotation: 0.45,
        };
        let center = project_crop_landmark(112.0, 112.0, 0.0, 224.0, roi);
        assert!((center.x - 320.0).abs() < 1e-4);
        assert!((center.y - 240.0).abs() < 1e-4);

        // Top-center of crop (lx=112, ly=0) should move by distance 100 along tilted -Y axis
        let top = project_crop_landmark(112.0, 0.0, 0.0, 224.0, roi);
        let dist = ((top.x - 320.0).powi(2) + (top.y - 240.0).powi(2)).sqrt();
        assert!((dist - 100.0).abs() < 1e-3);
        // With positive clockwise rotation, top of crop moves right (+x) and up (-y)
        assert!(top.x > 320.0);
        assert!(top.y < 240.0);
    }

    #[test]
    fn palm_upright_gives_zero_rotation() {
        let kps = [
            Vec2::new(300.0, 300.0), // 0: wrist
            Vec2::new(270.0, 210.0), // 1: index MCP
            Vec2::new(300.0, 200.0), // 2: middle MCP directly above wrist
            Vec2::new(325.0, 210.0), // 3: ring MCP
            Vec2::new(345.0, 225.0), // 4: pinky MCP
            Vec2::new(275.0, 270.0), // 5: thumb CMC
            Vec2::new(260.0, 245.0), // 6: thumb MCP
        ];
        let palm = PalmDetection {
            score: 0.9,
            cx: 300.0,
            cy: 250.0,
            w: 100.0,
            h: 100.0,
            keypoints: kps,
        };
        let roi = roi_from_palm(&palm, 640, 480);
        assert!(roi.rotation.abs() < 1e-5);
        assert!(roi.cy < 250.0, "ROI should shift upward toward fingers");
        assert!((roi.size - 300.0).abs() < 1e-3);
    }
}
