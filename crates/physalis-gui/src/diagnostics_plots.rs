use iced::widget::canvas::{self, Frame, Path, Stroke};
use iced::{Color, Point, Rectangle, Renderer, Size, Theme, Vector, mouse};
use physalis_bsdf::LobeKind;
use physalis_bsdf::diagnostics::{DeltaEvent, FURNACE_ANGLES_DEGREES, LobeSample, LobeSlice};
use physalis_math::Vec3;

use crate::diagnostics_worker::{FurnaceData, PolarData, TOLERANCE};
use crate::fonts;

const GRID: Color = Color::from_rgb8(52, 62, 76);
const AXIS: Color = Color::from_rgb8(101, 117, 135);
const LABEL: Color = Color::from_rgb8(179, 191, 207);
pub(crate) const INCIDENT: Color = Color::from_rgb8(185, 168, 255);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Curve {
    Total,
    Lobe(LobeKind),
}

impl Curve {
    pub(crate) const ALL: [Self; 8] = [
        Self::Lobe(LobeKind::Diffuse),
        Self::Lobe(LobeKind::SpecularReflection),
        Self::Lobe(LobeKind::Metallic),
        Self::Lobe(LobeKind::DielectricTransmission),
        Self::Lobe(LobeKind::Coat),
        Self::Lobe(LobeKind::Fuzz),
        Self::Lobe(LobeKind::Subsurface),
        Self::Total,
    ];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Total => "Total",
            Self::Lobe(LobeKind::Diffuse) => "Diffuse",
            Self::Lobe(LobeKind::SpecularReflection) => "Specular reflection",
            Self::Lobe(LobeKind::Metallic) => "Metallic",
            Self::Lobe(LobeKind::DielectricTransmission) => "Dielectric transmission",
            Self::Lobe(LobeKind::Coat) => "Coat",
            Self::Lobe(LobeKind::Fuzz) => "Fuzz",
            Self::Lobe(LobeKind::Subsurface) => "Subsurface",
        }
    }

    pub(crate) const fn color(self) -> Color {
        match self {
            Self::Total => Color::from_rgb8(243, 245, 251),
            Self::Lobe(LobeKind::Diffuse) => Color::from_rgb8(121, 220, 171),
            Self::Lobe(LobeKind::SpecularReflection) => Color::from_rgb8(255, 185, 95),
            Self::Lobe(LobeKind::Metallic) => Color::from_rgb8(255, 130, 156),
            Self::Lobe(LobeKind::DielectricTransmission) => Color::from_rgb8(107, 199, 255),
            Self::Lobe(LobeKind::Coat) => Color::from_rgb8(245, 212, 82),
            Self::Lobe(LobeKind::Fuzz) => Color::from_rgb8(163, 138, 252),
            Self::Lobe(LobeKind::Subsurface) => Color::from_rgb8(79, 219, 212),
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Lobe(LobeKind::Diffuse) => 0,
            Self::Lobe(LobeKind::SpecularReflection) => 1,
            Self::Lobe(LobeKind::Metallic) => 2,
            Self::Lobe(LobeKind::DielectricTransmission) => 3,
            Self::Total => 4,
            Self::Lobe(LobeKind::Coat) => 5,
            Self::Lobe(LobeKind::Fuzz) => 6,
            Self::Lobe(LobeKind::Subsurface) => 7,
        }
    }

    fn value(self, sample: &LobeSample, weighted: bool) -> f32 {
        let rgb = match self {
            Self::Total => sample.breakdown.total,
            Self::Lobe(kind) => sample.breakdown.lobes.unwrap_or_default().get(kind),
        };
        // The core's weighted slice uses the fixed incident cosine. The
        // plotted weighting varies with the outgoing direction.
        rgb.luminance()
            * if weighted {
                sample.outgoing.z.abs()
            } else {
                1.0
            }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PolarOptions {
    pub(crate) theta_degrees: f32,
    pub(crate) weighted: bool,
    pub(crate) logarithmic: bool,
    visible: [bool; 8],
}

impl Default for PolarOptions {
    fn default() -> Self {
        Self {
            theta_degrees: 30.0,
            weighted: false,
            logarithmic: false,
            visible: [true; 8],
        }
    }
}

impl PolarOptions {
    pub(crate) fn visible(self, curve: Curve) -> bool {
        self.visible[curve.index()]
    }

    pub(crate) fn set_visible(&mut self, curve: Curve, visible: bool) {
        self.visible[curve.index()] = visible;
    }
}

struct RadialScale {
    peak: f64,
    logarithmic: bool,
}

impl RadialScale {
    const LOG_DECADES: f64 = 4.0;

    fn new(peak: f32, logarithmic: bool) -> Self {
        Self {
            peak: f64::from(positive(peak).max(1e-12)),
            logarithmic,
        }
    }

    fn fraction(&self, value: f32) -> f32 {
        let relative = f64::from(positive(value)) / self.peak;
        let fraction = if self.logarithmic {
            1.0 + relative.log10() / Self::LOG_DECADES
        } else {
            relative
        };
        fraction.clamp(0.0, 1.0) as f32
    }

    fn tick(&self, fraction: f32) -> f64 {
        let fraction = f64::from(fraction);
        self.peak
            * if self.logarithmic {
                10.0_f64.powf((fraction - 1.0) * Self::LOG_DECADES)
            } else {
                fraction
            }
    }
}

struct PolarTransform {
    center: Point,
    radius: f32,
}

impl PolarTransform {
    fn new(size: Size) -> Option<Self> {
        let radius = size.width.min(size.height) * 0.5 - 33.0;
        (valid_size(size) && radius >= 16.0).then_some(Self {
            center: Point::new(size.width * 0.5, size.height * 0.5),
            radius,
        })
    }

    fn at(&self, degrees: f32, fraction: f32) -> Option<Point> {
        let (x, z) = degrees.to_radians().sin_cos();
        self.direction(Vec3::new(x, 0.0, z), fraction)
    }

    fn direction(&self, direction: Vec3, fraction: f32) -> Option<Point> {
        if !direction.is_finite() || !fraction.is_finite() {
            return None;
        }
        let radius = self.radius * fraction.clamp(0.0, 1.0);
        Some(
            self.center
                + Vector::new(
                    direction.x.clamp(-1.0, 1.0) * radius,
                    -direction.z.clamp(-1.0, 1.0) * radius,
                ),
        )
    }
}

pub(crate) struct PolarPlot<'a> {
    pub(crate) cache: &'a canvas::Cache,
    pub(crate) options: PolarOptions,
    pub(crate) data: Option<&'a PolarData>,
}

impl<Message> canvas::Program<Message> for PolarPlot<'_> {
    type State = ();

    fn draw(
        &self,
        _: &(),
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: mouse::Cursor,
    ) -> Vec<canvas::Geometry> {
        let Some(transform) = PolarTransform::new(bounds.size()) else {
            return Vec::new();
        };
        vec![self.cache.draw(renderer, bounds.size(), |frame| {
            self.draw_plot(frame, &transform)
        })]
    }
}

fn visible_curves(options: PolarOptions) -> impl Iterator<Item = Curve> {
    Curve::ALL
        .into_iter()
        .filter(move |curve| options.visible(*curve))
}

pub(crate) fn visible_events(
    data: &PolarData,
    options: PolarOptions,
) -> impl Iterator<Item = &DeltaEvent> {
    data.events
        .iter()
        .filter(move |event| options.visible(Curve::Lobe(event.lobe)))
}

fn radial_scale(slice: Option<&LobeSlice>, options: PolarOptions) -> RadialScale {
    let peak = slice.map_or(0.0, |slice| {
        visible_curves(options)
            .flat_map(|curve| {
                slice
                    .samples
                    .iter()
                    .map(move |sample| curve.value(sample, options.weighted))
            })
            .map(positive)
            .fold(0.0, f32::max)
    });
    RadialScale::new(peak, options.logarithmic)
}

impl PolarPlot<'_> {
    fn draw_plot(&self, frame: &mut Frame, transform: &PolarTransform) {
        let slice = self.data.and_then(|data| data.slice.as_ref());
        let radial = radial_scale(slice, self.options);
        for fraction in [0.25, 0.5, 0.75, 1.0] {
            frame.stroke(
                &Path::circle(transform.center, transform.radius * fraction),
                Stroke::default().with_color(GRID),
            );
        }
        for (degrees, label) in [
            (0.0, "+N 0°"),
            (45.0, "45°"),
            (90.0, "+T 90°"),
            (135.0, "135°"),
            (180.0, "180°"),
            (-135.0, "−135°"),
            (-90.0, "−90°"),
            (-45.0, "−45°"),
        ] {
            if let Some(point) = transform.at(degrees, 1.0) {
                let cardinal = degrees % 90.0 == 0.0;
                line(
                    frame,
                    transform.center,
                    point,
                    if cardinal { AXIS } else { GRID },
                    1.0,
                );
                let offset = (point - transform.center) * (20.0 / transform.radius);
                caption(frame, label, point + offset, LABEL);
            }
        }
        if let Some(slice) = slice {
            for curve in visible_curves(self.options) {
                let path = Path::new(|path| {
                    let mut previous = None;
                    for sample in slice.samples.iter().chain(slice.samples.first()) {
                        let value = curve.value(sample, self.options.weighted);
                        let hemisphere = sample.outgoing.z.is_sign_positive();
                        if value.is_finite()
                            && value > 0.0
                            && let Some(point) =
                                transform.direction(sample.outgoing, radial.fraction(value))
                        {
                            if previous == Some(hemisphere) {
                                path.line_to(point);
                            } else {
                                path.move_to(point);
                            }
                            previous = Some(hemisphere);
                        } else {
                            previous = None;
                        }
                    }
                });
                let width = if curve == Curve::Total { 1.25 } else { 2.5 };
                frame.stroke(
                    &path,
                    Stroke::default()
                        .with_color(curve.color())
                        .with_width(width),
                );
            }
        }
        for fraction in [0.25, 0.5, 0.75, 1.0] {
            if let Some(point) = transform.at(-28.0, fraction) {
                caption(frame, tick_text(radial.tick(fraction)), point, LABEL);
            }
        }
        let incident = self
            .data
            .map_or(self.options.theta_degrees, |data| data.theta_degrees);
        if let Some(end) = transform.at(incident, 0.70) {
            arrow(frame, transform.center, end, INCIDENT);
        }
        if let Some(data) = self.data {
            for event in visible_events(data, self.options) {
                let fraction = if event.lobe == LobeKind::Metallic {
                    0.84
                } else if event.lobe == LobeKind::Coat {
                    0.92
                } else {
                    0.99
                };
                if let Some(end) = transform.direction(event.direction, fraction) {
                    arrow(
                        frame,
                        transform.center,
                        end,
                        Curve::Lobe(event.lobe).color(),
                    );
                }
            }
        }
    }
}

pub(crate) const FURNACE_LEGEND: [(&str, Color); 4] = [
    ("R", Color::from_rgb8(255, 132, 148)),
    ("G", Color::from_rgb8(126, 218, 160)),
    ("B", Color::from_rgb8(118, 182, 255)),
    ("Luminance", Color::from_rgb8(245, 235, 196)),
];

pub(crate) const FURNACE_LOBE_CURVES: [LobeKind; 3] =
    [LobeKind::Coat, LobeKind::Fuzz, LobeKind::Subsurface];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FurnaceOptions {
    visible_lobes: [bool; 3],
}

impl Default for FurnaceOptions {
    fn default() -> Self {
        Self {
            visible_lobes: [true; 3],
        }
    }
}

impl FurnaceOptions {
    fn slot(lobe: LobeKind) -> Option<usize> {
        FURNACE_LOBE_CURVES
            .iter()
            .position(|&candidate| candidate == lobe)
    }

    pub(crate) fn visible(self, lobe: LobeKind) -> bool {
        Self::slot(lobe).is_some_and(|index| self.visible_lobes[index])
    }

    pub(crate) fn set_visible(&mut self, lobe: LobeKind, visible: bool) {
        if let Some(index) = Self::slot(lobe) {
            self.visible_lobes[index] = visible;
        }
    }
}

pub(crate) fn furnace_lobe_series(data: &FurnaceData, lobe: LobeKind) -> Vec<(f32, f32)> {
    FURNACE_ANGLES_DEGREES
        .into_iter()
        .zip(&data.sweep.report.samples)
        .take_while(|(angle, _)| *angle <= 90.0)
        .map(|(angle, sample)| {
            (
                angle,
                positive(sample.directional_albedo_lobes.get(lobe).luminance()),
            )
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Estimate {
    mean: f32,
    error: f32,
}

impl Estimate {
    fn upper(self) -> f64 {
        f64::from(positive(self.mean)) + f64::from(positive(self.error))
    }
}

fn exterior(data: &FurnaceData) -> impl Iterator<Item = (f32, [Estimate; 4])> + '_ {
    FURNACE_ANGLES_DEGREES
        .into_iter()
        .zip(
            data.sweep
                .report
                .samples
                .iter()
                .zip(&data.sweep.luminance_standard_error),
        )
        .take_while(|(angle, _)| *angle <= 90.0)
        .map(|(angle, (sample, &luminance_error))| {
            let [r, g, b] = sample.directional_albedo.to_array();
            let [er, eg, eb] = sample.standard_error.to_array();
            let means = [r, g, b, sample.directional_albedo.luminance()];
            let errors = [er, eg, eb, luminance_error];
            (
                angle,
                std::array::from_fn(|index| Estimate {
                    mean: means[index],
                    error: errors[index],
                }),
            )
        })
}

pub(crate) fn furnace_verdict(data: &FurnaceData) -> bool {
    data.sweep.report.conserves_energy(TOLERANCE)
}

struct FurnaceTransform {
    left: f32,
    width: f32,
    top: f32,
    height: f32,
    peak: f64,
}

impl FurnaceTransform {
    fn new(size: Size, peak: f64) -> Option<Self> {
        (valid_size(size) && size.width >= 120.0 && size.height >= 80.0).then_some(Self {
            left: 48.0,
            width: size.width - 67.0,
            top: 12.0,
            height: size.height - 39.0,
            peak: if peak.is_finite() { peak.max(1.1) } else { 1.1 },
        })
    }

    fn at(&self, angle: f32, albedo: f64) -> Option<Point> {
        (angle.is_finite() && albedo.is_finite()).then(|| {
            Point::new(
                self.left + self.width * (angle.clamp(0.0, 90.0) / 90.0),
                self.top + self.height * (1.0 - (albedo / self.peak).clamp(0.0, 1.0) as f32),
            )
        })
    }

    fn error_bar(&self, angle: f32, estimate: Estimate) -> Option<(Point, Point)> {
        if !estimate.mean.is_finite() || !estimate.error.is_finite() {
            return None;
        }
        let lower = f64::from(estimate.mean) - f64::from(positive(estimate.error));
        Some((self.at(angle, lower)?, self.at(angle, estimate.upper())?))
    }
}

pub(crate) struct FurnacePlot<'a> {
    pub(crate) cache: &'a canvas::Cache,
    pub(crate) options: FurnaceOptions,
    pub(crate) data: Option<&'a FurnaceData>,
}

impl<Message> canvas::Program<Message> for FurnacePlot<'_> {
    type State = ();

    fn draw(
        &self,
        _: &(),
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: mouse::Cursor,
    ) -> Vec<canvas::Geometry> {
        if FurnaceTransform::new(bounds.size(), 1.1).is_none() {
            return Vec::new();
        }
        vec![
            self.cache
                .draw(renderer, bounds.size(), |frame| self.draw_plot(frame)),
        ]
    }
}

impl FurnacePlot<'_> {
    fn draw_plot(&self, frame: &mut Frame) {
        let values: Vec<_> = self.data.into_iter().flat_map(exterior).collect();
        let lobe_series: Vec<_> = self
            .data
            .map(|data| {
                FURNACE_LOBE_CURVES
                    .into_iter()
                    .filter(|&lobe| self.options.visible(lobe))
                    .map(|lobe| (lobe, furnace_lobe_series(data, lobe)))
                    .filter(|(_, series)| series.iter().any(|&(_, value)| value > 0.0))
                    .collect()
            })
            .unwrap_or_default();
        let peak = values
            .iter()
            .flat_map(|(_, channels)| channels.iter())
            .map(|e| e.upper())
            .chain(
                lobe_series
                    .iter()
                    .flat_map(|(_, series)| series.iter().map(|&(_, value)| f64::from(value))),
            )
            .fold(1.0, f64::max);
        let Some(map) = FurnaceTransform::new(frame.size(), peak * 1.1) else {
            return;
        };
        let stroke = |frame: &mut Frame, y, color, width, label: String| {
            if let (Some(a), Some(b)) = (map.at(0.0, y), map.at(90.0, y)) {
                line(frame, a, b, color, width);
                caption(frame, label, Point::new(25.0, a.y), LABEL);
            }
        };
        for fraction in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let y = fraction * map.peak;
            // Keep the explicit unit label from colliding with automatic ticks.
            if (y - 1.0).abs() / map.peak * f64::from(map.height) >= 13.0 {
                stroke(frame, y, GRID, 1.0, tick_text(y));
            }
        }
        for angle in [0.0, 30.0, 60.0, 90.0] {
            if let (Some(a), Some(b)) = (map.at(angle, 0.0), map.at(angle, map.peak)) {
                line(frame, a, b, GRID, 1.0);
                caption(
                    frame,
                    format!("{angle:.0}°"),
                    a + Vector::new(0.0, 13.0),
                    LABEL,
                );
            }
        }
        if let (Some(a), Some(b)) = (map.at(0.0, 1.0), map.at(90.0, 1.0)) {
            frame.stroke(
                &Path::line(a, b),
                Stroke {
                    line_dash: canvas::LineDash {
                        segments: &[5.0, 4.0],
                        offset: 0,
                    },
                    ..Stroke::default().with_color(LABEL)
                },
            );
            caption(frame, "1.0", Point::new(25.0, a.y), LABEL);
        }
        for (channel, (_, color)) in FURNACE_LEGEND.into_iter().enumerate().rev() {
            let mut previous = None;
            for (angle, estimates) in &values {
                let estimate = estimates[channel];
                let current = map.at(*angle, f64::from(estimate.mean));
                if let (Some(a), Some(b)) = (previous, current) {
                    line(frame, a, b, color, 1.4);
                }
                if let Some((low, high)) = map.error_bar(*angle, estimate) {
                    line(frame, low, high, color, 1.0);
                    let cap = Vector::new(3.0, 0.0);
                    for end in [low, high] {
                        line(frame, end - cap, end + cap, color, 1.0);
                    }
                }
                if let Some(point) = current {
                    let radius = if channel == 3 { 4.0 } else { 2.0 };
                    frame.stroke(
                        &Path::circle(point, radius),
                        Stroke::default().with_color(color),
                    );
                }
                previous = current;
            }
        }
        for (lobe, series) in &lobe_series {
            let color = Curve::Lobe(*lobe).color();
            let path = Path::new(|path| {
                let mut started = false;
                for &(angle, value) in series {
                    if let Some(point) = map.at(angle, f64::from(value)) {
                        if started {
                            path.line_to(point);
                        } else {
                            path.move_to(point);
                            started = true;
                        }
                    } else {
                        started = false;
                    }
                }
            });
            frame.stroke(
                &path,
                Stroke {
                    line_dash: canvas::LineDash {
                        segments: &[4.0, 2.5],
                        offset: 0,
                    },
                    ..Stroke::default().with_color(color).with_width(1.6)
                },
            );
            for &(angle, value) in series {
                if let Some(point) = map.at(angle, f64::from(value)) {
                    frame.stroke(
                        &Path::circle(point, 2.5),
                        Stroke::default().with_color(color),
                    );
                }
            }
        }
    }
}

fn valid_size(size: Size) -> bool {
    size.width.is_finite() && size.height.is_finite()
}

fn positive(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

pub(crate) fn tick_text(value: f64) -> String {
    if value == 0.0 {
        "0".into()
    } else if (0.001..1000.0).contains(&value.abs()) {
        let decimals = (3.0 - value.abs().log10().floor()) as usize;
        format!("{value:.decimals$}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    } else {
        format!("{value:.3e}")
    }
}

fn caption(frame: &mut Frame, content: impl Into<String>, position: Point, color: Color) {
    frame.fill_text(canvas::Text {
        content: content.into(),
        position,
        color,
        font: fonts::MONO,
        size: 10.0.into(),
        align_x: iced::advanced::text::Alignment::Center,
        align_y: iced::alignment::Vertical::Center,
        ..canvas::Text::default()
    });
}

fn line(frame: &mut Frame, start: Point, end: Point, color: Color, width: f32) {
    frame.stroke(
        &Path::line(start, end),
        Stroke::default().with_color(color).with_width(width),
    );
}

fn arrow(frame: &mut Frame, start: Point, end: Point, color: Color) {
    let delta = end - start;
    let length = delta.x.hypot(delta.y);
    if length <= 1.0 || !length.is_finite() {
        return;
    }
    let inset = delta * (8.0 / length);
    let wing = Vector::new(-inset.y, inset.x) * 0.5;
    frame.stroke(
        &Path::new(|path| {
            path.move_to(start);
            path.line_to(end);
            path.move_to(end - inset + wing);
            path.line_to(end);
            path.line_to(end - inset - wing);
        }),
        Stroke::default().with_color(color).with_width(1.6),
    );
}

#[cfg(test)]
#[path = "diagnostics_plot_tests.rs"]
mod tests;
