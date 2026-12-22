use super::roi::{HandRoi, Vec2, Vec3, project_crop_landmark, warp_roi_to_tensor};
use anyhow::{Context, Result};
use ort::execution_providers::CPUExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::path::Path;

const INPUT_SIZE: usize = 224;

/// Full Stage 2 output for a tracked hand.
#[derive(Debug, Clone)]
pub struct HandLandmarks {
    /// Presence confidence in `[0.0, 1.0]`.
    pub score: f32,
    /// Handedness probability (`< 0.5` Left, `>= 0.5` Right).
    #[allow(dead_code)]
    pub handedness: f32,
    /// 21 landmarks in canonical upright 224x224 crop space (wrist at bottom, -Y = up).
    pub crop: [Vec3; 21],
    /// 21 landmarks in frame pixel coordinates `(x, y, z)`.
    pub pixels: [Vec3; 21],
    /// 21 landmarks normalized to `[0.0, 1.0]` in frame image coordinates.
    pub normalized: [Vec2; 21],
    /// 21 metric 3D world landmarks (meters, origin near hand center).
    #[allow(dead_code)]
    pub world: [Vec3; 21],
}

/// Stage 2: MediaPipe Hand Landmark (`full`, 224x224) running on CPU via ONNX Runtime.
pub struct HandLandmarker {
    session: Session,
    input_buf: Vec<f32>,
}

impl HandLandmarker {
    pub fn load(model_path: &Path, cpu_threads: usize) -> Result<Self> {
        let session = Session::builder()
            .context("Failed to create ORT session builder for hand landmarker")?
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .context("Failed to configure CPU execution provider for hand landmarker")?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .context("Failed to set ORT optimization level")?
            .with_intra_threads(cpu_threads)
            .context("Failed to set ORT intra-op threads")?
            .with_inter_threads(1)
            .context("Failed to set ORT inter-op threads")?
            .commit_from_file(model_path)
            .with_context(|| {
                format!(
                    "Failed to load hand landmark ONNX model from {}",
                    model_path.display()
                )
            })?;

        Ok(Self {
            session,
            input_buf: vec![0.0; INPUT_SIZE * INPUT_SIZE * 3],
        })
    }

    pub fn predict(
        &mut self,
        rgb: &[u8],
        frame_w: u32,
        frame_h: u32,
        roi: HandRoi,
    ) -> Result<HandLandmarks> {
        warp_roi_to_tensor(
            rgb,
            frame_w as usize,
            frame_h as usize,
            roi,
            INPUT_SIZE,
            &mut self.input_buf,
        );

        let input_tensor = TensorRef::from_array_view((
            [1usize, INPUT_SIZE, INPUT_SIZE, 3],
            self.input_buf.as_slice(),
        ))
        .context("Failed to build hand landmark input tensor")?;

        let outputs = self
            .session
            .run(ort::inputs!["input_1" => input_tensor])
            .context("Hand landmark inference failed")?;

        // Identity: [1, 63] crop landmarks, Identity_1: [1, 1] hand score (sigmoided),
        // Identity_2: [1, 1] handedness (sigmoided), Identity_3: [1, 63] world landmarks 3D
        let (_, crop_lm) = outputs["Identity"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract crop landmarks tensor")?;
        let (_, score_arr) = outputs["Identity_1"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract hand score tensor")?;
        let (_, handed_arr) = outputs["Identity_2"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract handedness tensor")?;
        let (_, world_lm) = outputs["Identity_3"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract world landmarks tensor")?;

        let mut crop = [Vec3::default(); 21];
        let mut pixels = [Vec3::default(); 21];
        let mut normalized = [Vec2::default(); 21];
        let mut world = [Vec3::default(); 21];

        let inv_w = 1.0 / (frame_w as f32);
        let inv_h = 1.0 / (frame_h as f32);
        let crop_sz = INPUT_SIZE as f32;

        for i in 0..21 {
            let lx = crop_lm[i * 3];
            let ly = crop_lm[i * 3 + 1];
            let lz = crop_lm[i * 3 + 2];

            crop[i] = Vec3::new(lx, ly, lz);
            let px = project_crop_landmark(lx, ly, lz, crop_sz, roi);
            pixels[i] = px;
            normalized[i] = Vec2::new(px.x * inv_w, px.y * inv_h);

            world[i] = Vec3::new(world_lm[i * 3], world_lm[i * 3 + 1], world_lm[i * 3 + 2]);
        }

        Ok(HandLandmarks {
            score: score_arr[0],
            handedness: handed_arr[0],
            crop,
            pixels,
            normalized,
            world,
        })
    }
}
