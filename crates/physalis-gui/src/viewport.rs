use iced::{Point, Rectangle, Size, Vector};

#[derive(Debug, Clone, Copy)]
pub(crate) struct ViewportTransform {
    pixel_scale: bool,
    zoom: f32,
    pan: Vector,
}

impl Default for ViewportTransform {
    fn default() -> Self {
        Self {
            pixel_scale: false,
            zoom: 1.0,
            pan: Vector::ZERO,
        }
    }
}

impl ViewportTransform {
    pub(crate) fn fit(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn one_to_one(&mut self) {
        *self = Self {
            pixel_scale: true,
            ..Self::default()
        };
    }

    pub(crate) fn pan(&mut self, delta: Vector) {
        self.pan += delta;
    }

    pub(crate) fn zoom_at(&mut self, stops: f32, anchor: Point, viewport_size: Size) {
        let zoom = (self.zoom * stops.exp2()).clamp(1.0 / 64.0, 64.0);
        let center = Point::new(viewport_size.width * 0.5, viewport_size.height * 0.5);
        let relative = anchor - (center + self.pan);
        self.pan += relative * (1.0 - zoom / self.zoom);
        self.zoom = zoom;
    }

    /// Returns image placement relative to the shader's physical-pixel viewport.
    pub(crate) fn image_rect(self, bounds: Rectangle, scale_factor: f32, image: Size) -> Rectangle {
        let viewport = bounds.size() * scale_factor;
        let scale = if self.pixel_scale {
            self.zoom
        } else {
            self.zoom * (viewport.width / image.width).min(viewport.height / image.height)
        };
        let size = image * scale;
        let mut x = (viewport.width - size.width) * 0.5 + self.pan.x * scale_factor;
        let mut y = (viewport.height - size.height) * 0.5 + self.pan.y * scale_factor;
        if self.pixel_scale && self.zoom == 1.0 {
            // Snap to the window pixel grid even when the widget starts on a fractional pixel.
            let ox = bounds.x * scale_factor;
            let oy = bounds.y * scale_factor;
            x = (ox + x).round() - ox;
            y = (oy + y).round() - oy;
        }
        Rectangle::new(Point::new(x, y), size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: Rectangle = Rectangle {
        x: 2.5,
        y: 1.5,
        width: 400.0,
        height: 300.0,
    };
    const IMAGE: Size = Size::new(200.0, 100.0);

    #[test]
    fn fit_is_centered_and_one_to_one_uses_the_window_pixel_grid() {
        let mut transform = ViewportTransform::default();
        let fit = transform.image_rect(BOUNDS, 2.0, IMAGE);
        assert_eq!(
            fit,
            Rectangle::new(Point::new(0.0, 100.0), Size::new(800.0, 400.0))
        );
        transform.one_to_one();
        for scale in [1.0, 1.25, 2.0] {
            let pixel = transform.image_rect(BOUNDS, scale, IMAGE);
            assert_eq!(pixel.size(), IMAGE);
            assert_eq!((pixel.x + BOUNDS.x * scale).fract(), 0.0);
            assert_eq!((pixel.y + BOUNDS.y * scale).fract(), 0.0);
        }
        transform.fit();
        assert_eq!(transform.image_rect(BOUNDS, 2.0, IMAGE), fit);
    }

    #[test]
    fn pan_is_scaled_and_zoom_keeps_the_texel_under_the_cursor() {
        let mut transform = ViewportTransform::default();
        let scale = 1.25;
        let before = transform.image_rect(BOUNDS, scale, IMAGE);
        transform.pan(Vector::new(20.0, -32.0));
        let panned = transform.image_rect(BOUNDS, scale, IMAGE);
        assert_eq!(panned.x, before.x + 25.0);
        assert_eq!(panned.y, before.y - 40.0);
        let anchor = Point::new(160.0, 120.0);
        transform.zoom_at(1.0, anchor, BOUNDS.size());
        let zoomed = transform.image_rect(BOUNDS, scale, IMAGE);
        assert_eq!(zoomed.width, 2.0 * panned.width);
        assert_eq!(
            (anchor.x * scale - panned.x) / panned.width,
            (anchor.x * scale - zoomed.x) / zoomed.width
        );
        assert_eq!(
            (anchor.y * scale - panned.y) / panned.height,
            (anchor.y * scale - zoomed.y) / zoomed.height
        );
    }
}
