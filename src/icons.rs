//! Icons drawn as lines, so they are sharp at every scale and follow the theme's colours.

use std::f32::consts::TAU;

use egui::{Color32, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2};

use crate::theme;

/// While a page can see or hear the user.
const RECORDING: Color32 = Color32::from_rgb(0xd9, 0x2d, 0x20);

#[derive(Clone, Copy, PartialEq)]
pub enum Icon {
    Back,
    Forward,
    Reload,
    Star,
    StarFilled,
    Camera,
    /// The camera of the computer, while it is on. The other one is for screenshots.
    Webcam,
    Microphone,
    Menu,
    Plus,
    Close,
    More,
    Page,
    Download,
    Folder,
    Key,
    Copy,
    Up,
    Down,
}

/// A square button without a frame. The hit target is `size` wide and high.
pub fn button(ui: &mut Ui, icon: Icon, size: f32, enabled: bool, tooltip: &str) -> Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), sense);
    paint_button(ui, icon, rect, &response, enabled);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, tooltip.to_owned())
    });
    response.on_hover_text(tooltip)
}

/// Draws a button whose place and input are already known.
pub fn paint_button(ui: &Ui, icon: Icon, rect: Rect, response: &Response, enabled: bool) {
    let palette = theme::palette(ui.ctx());
    if enabled && (response.hovered() || response.has_focus()) {
        let fill = if response.is_pointer_button_down_on() {
            palette.line
        } else {
            palette.hover
        };
        ui.painter().rect_filled(rect, 6.0, fill);
    }
    let color = match icon {
        _ if !enabled => palette.weak_text.gamma_multiply(0.5),
        Icon::StarFilled => palette.accent,
        Icon::Webcam | Icon::Microphone => RECORDING,
        _ => palette.text,
    };
    let side = (rect.height() * 0.5).min(16.0);
    paint(
        ui.painter(),
        icon,
        Rect::from_center_size(rect.center(), Vec2::splat(side)),
        color,
    );
}

pub fn paint(painter: &Painter, icon: Icon, rect: Rect, color: Color32) {
    let stroke = Stroke::new(1.5_f32, color);
    // Positions inside the icon run from 0 to 1.
    let at = |x: f32, y: f32| rect.lerp_inside(Vec2::new(x, y));
    let line = |points: &[Pos2]| {
        painter.add(Shape::line(points.to_vec(), stroke));
    };

    match icon {
        Icon::Back => {
            line(&[at(0.95, 0.5), at(0.08, 0.5)]);
            line(&[at(0.46, 0.1), at(0.06, 0.5), at(0.46, 0.9)]);
        }
        Icon::Forward => {
            line(&[at(0.05, 0.5), at(0.92, 0.5)]);
            line(&[at(0.54, 0.1), at(0.94, 0.5), at(0.54, 0.9)]);
        }
        Icon::Reload => {
            let arc: Vec<Pos2> = (0..=24)
                .map(|step| {
                    let angle = TAU * (0.02 + 0.8 * step as f32 / 24.0);
                    at(0.5 + 0.42 * angle.cos(), 0.5 + 0.42 * angle.sin())
                })
                .collect();
            line(&arc);
            line(&[at(0.9, 0.02), at(0.9, 0.3), at(0.62, 0.3)]);
        }
        Icon::Star | Icon::StarFilled => {
            let outline: Vec<Pos2> = (0..10)
                .map(|point| {
                    let radius = if point % 2 == 0 { 0.54 } else { 0.23 };
                    let angle = TAU * (point as f32 / 10.0 - 0.25);
                    at(0.5 + radius * angle.cos(), 0.54 + radius * angle.sin())
                })
                .collect();
            if icon == Icon::StarFilled {
                // The shape is concave, which egui does not fill, so this fills a triangle for
                // each edge.
                let mut mesh = egui::Mesh::default();
                mesh.colored_vertex(at(0.5, 0.54), color);
                for point in &outline {
                    mesh.colored_vertex(*point, color);
                }
                for edge in 0..10 {
                    mesh.add_triangle(0, edge + 1, (edge + 1) % 10 + 1);
                }
                painter.add(mesh);
            }
            painter.add(Shape::closed_line(outline, Stroke::new(1.3_f32, color)));
        }
        Icon::Camera => {
            let body = Rect::from_min_max(at(0.0, 0.24), at(1.0, 0.92));
            painter.rect_stroke(body, 2.5, stroke, StrokeKind::Middle);
            line(&[at(0.3, 0.24), at(0.38, 0.08), at(0.62, 0.08), at(0.7, 0.24)]);
            painter.circle_stroke(at(0.5, 0.57), rect.width() * 0.17, stroke);
        }
        Icon::Webcam => {
            let body = Rect::from_min_max(at(0.0, 0.2), at(0.66, 0.8));
            painter.rect_filled(body, 2.5, color);
            let lens = vec![at(0.74, 0.44), at(1.0, 0.22), at(1.0, 0.78), at(0.74, 0.56)];
            painter.add(Shape::convex_polygon(lens, color, Stroke::NONE));
        }
        Icon::Microphone => {
            let body = Rect::from_min_max(at(0.33, 0.0), at(0.67, 0.6));
            painter.rect_filled(body, body.width() / 2.0, color);
            line(&[
                at(0.15, 0.42),
                at(0.2, 0.62),
                at(0.35, 0.76),
                at(0.5, 0.8),
                at(0.65, 0.76),
                at(0.8, 0.62),
                at(0.85, 0.42),
            ]);
            line(&[at(0.5, 0.8), at(0.5, 1.0)]);
        }
        Icon::Menu => {
            for y in [0.2, 0.5, 0.8] {
                line(&[at(0.04, y), at(0.96, y)]);
            }
        }
        Icon::Plus => {
            line(&[at(0.5, 0.08), at(0.5, 0.92)]);
            line(&[at(0.08, 0.5), at(0.92, 0.5)]);
        }
        Icon::Close => {
            line(&[at(0.12, 0.12), at(0.88, 0.88)]);
            line(&[at(0.88, 0.12), at(0.12, 0.88)]);
        }
        Icon::More => {
            line(&[at(0.12, 0.18), at(0.44, 0.5), at(0.12, 0.82)]);
            line(&[at(0.54, 0.18), at(0.86, 0.5), at(0.54, 0.82)]);
        }
        Icon::Download => {
            line(&[at(0.5, 0.02), at(0.5, 0.64)]);
            line(&[at(0.22, 0.38), at(0.5, 0.66), at(0.78, 0.38)]);
            line(&[
                at(0.06, 0.68),
                at(0.06, 0.94),
                at(0.94, 0.94),
                at(0.94, 0.68),
            ]);
        }
        Icon::Folder => {
            painter.add(Shape::closed_line(
                vec![
                    at(0.02, 0.14),
                    at(0.4, 0.14),
                    at(0.5, 0.28),
                    at(0.98, 0.28),
                    at(0.98, 0.88),
                    at(0.02, 0.88),
                ],
                stroke,
            ));
        }
        Icon::Key => {
            painter.circle_stroke(at(0.27, 0.73), rect.width() * 0.25, stroke);
            line(&[at(0.45, 0.55), at(0.96, 0.04)]);
            line(&[at(0.7, 0.3), at(0.9, 0.5)]);
            line(&[at(0.86, 0.14), at(1.0, 0.28)]);
        }
        Icon::Copy => {
            let front = Rect::from_min_max(at(0.3, 0.3), at(0.98, 0.98));
            painter.rect_stroke(front, 2.0, stroke, StrokeKind::Middle);
            line(&[
                at(0.14, 0.7),
                at(0.02, 0.7),
                at(0.02, 0.02),
                at(0.7, 0.02),
                at(0.7, 0.14),
            ]);
        }
        Icon::Up => line(&[at(0.1, 0.7), at(0.5, 0.3), at(0.9, 0.7)]),
        Icon::Down => line(&[at(0.1, 0.3), at(0.5, 0.7), at(0.9, 0.3)]),
        Icon::Page => {
            let middle = at(0.5, 0.5);
            let radius = rect.width() * 0.46;
            let thin = Stroke::new(1.2_f32, color);
            painter.circle_stroke(middle, radius, thin);
            painter.add(egui::epaint::EllipseShape::stroke(
                middle,
                Vec2::new(radius * 0.45, radius),
                thin,
            ));
            painter.line_segment([at(0.04, 0.5), at(0.96, 0.5)], thin);
        }
    }
}

/// Draws how far something is. Without a known end, the bar is full but pale: one that moves would
/// have to be drawn all the time.
pub fn paint_progress(ui: &Ui, rect: Rect, progress: Option<f32>) {
    let palette = theme::palette(ui.ctx());
    let round = rect.height() / 2.0;
    ui.painter().rect_filled(rect, round, palette.line);
    let (width, color) = match progress {
        Some(progress) => (rect.width() * progress, palette.accent),
        None => (rect.width(), palette.accent.gamma_multiply(0.45)),
    };
    let done = Rect::from_min_size(rect.min, Vec2::new(width, rect.height()));
    ui.painter().rect_filled(done, round, color);
}

/// How long the browser waits between two steps of a loading sign. A smooth one would keep the
/// processor busy for as long as a page loads.
const SPINNER_STEP_MS: u64 = 90;

pub fn paint_spinner(ui: &Ui, rect: Rect, color: Color32) {
    let steps = ui.input(|input| input.time) * 1000.0 / SPINNER_STEP_MS as f64;
    let start = (steps.floor() % 12.0) as f32 / 12.0;
    let arc: Vec<Pos2> = (0..=16)
        .map(|step| {
            let angle = TAU * (start + 0.7 * step as f32 / 16.0);
            rect.center() + rect.width() * 0.42 * Vec2::angled(angle)
        })
        .collect();
    ui.painter()
        .add(Shape::line(arc, Stroke::new(1.8_f32, color)));
    ui.ctx()
        .request_repaint_after(std::time::Duration::from_millis(SPINNER_STEP_MS));
}
