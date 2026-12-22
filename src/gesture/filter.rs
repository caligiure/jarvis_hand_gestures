use std::f32::consts::PI;

/// Adaptive One Euro Filter (Casiez et al., 2012) for 1D signals.
///
/// Strongly smooths low-speed jitter while keeping latency minimal during fast movements.
#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
    }

    #[inline]
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let dt = dt.clamp(1e-4, 0.5);
        let Some(x_prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };

        let dx = (x - x_prev) / dt;
        let a_d = Self::alpha(self.d_cutoff, dt);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a_x = Self::alpha(cutoff, dt);
        let x_hat = a_x * x + (1.0 - a_x) * x_prev;

        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        x_hat
    }
}

/// 2D One Euro Filter for cursor coordinates `(x, y)`.
#[derive(Debug, Clone)]
pub struct OneEuroFilter2D {
    fx: OneEuroFilter,
    fy: OneEuroFilter,
}

impl OneEuroFilter2D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            fx: OneEuroFilter::new(min_cutoff, beta, d_cutoff),
            fy: OneEuroFilter::new(min_cutoff, beta, d_cutoff),
        }
    }

    pub fn reset(&mut self) {
        self.fx.reset();
        self.fy.reset();
    }

    pub fn filter(&mut self, x: f32, y: f32, dt: f32) -> (f32, f32) {
        (self.fx.filter(x, dt), self.fy.filter(y, dt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attenuates_stationary_jitter() {
        let mut f = OneEuroFilter::new(1.0, 0.04, 1.0);
        let mut max_dev = 0.0f32;
        for i in 0..60 {
            let noise = if i % 2 == 0 { 0.01 } else { -0.01 };
            let out = f.filter(0.5 + noise, 1.0 / 30.0);
            if i > 15 {
                max_dev = max_dev.max((out - 0.5).abs());
            }
        }
        assert!(max_dev < 0.004, "expected jitter attenuation, got max_dev={max_dev}");
    }

    #[test]
    fn tracks_fast_motion_with_low_lag() {
        let mut f = OneEuroFilter::new(1.2, 5.0, 1.0);
        let mut out = 0.0;
        for i in 0..30 {
            let target = (i as f32) / 30.0;
            out = f.filter(target, 1.0 / 30.0);
        }
        assert!((out - 29.0 / 30.0).abs() < 0.05, "expected low lag, got out={out}");
    }
}
