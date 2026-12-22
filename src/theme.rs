//! Colours, spacing and fonts of the browser's own interface.

use std::fs::File;
use std::sync::Arc;

use egui::{Color32, Context, CornerRadius, Margin, Shadow, Stroke, Theme, Visuals};
use memmap2::Mmap;

/// The colours that egui's own style has no place for.
pub struct Palette {
    /// Behind the tabs.
    pub strip: Color32,
    /// The toolbar and the selected tab, which look like one surface.
    pub toolbar: Color32,
    pub field: Color32,
    pub hover: Color32,
    pub line: Color32,
    pub text: Color32,
    pub weak_text: Color32,
    pub accent: Color32,
}

const LIGHT: Palette = Palette {
    strip: Color32::from_rgb(0xdf, 0xe2, 0xe8),
    toolbar: Color32::from_rgb(0xfa, 0xfb, 0xfc),
    field: Color32::from_rgb(0xec, 0xee, 0xf2),
    hover: Color32::from_rgb(0xe3, 0xe6, 0xec),
    line: Color32::from_rgb(0xd3, 0xd7, 0xdf),
    text: Color32::from_rgb(0x1d, 0x23, 0x30),
    weak_text: Color32::from_rgb(0x62, 0x6b, 0x7c),
    accent: Color32::from_rgb(0xb7, 0x41, 0x0e),
};

const DARK: Palette = Palette {
    strip: Color32::from_rgb(0x17, 0x18, 0x1c),
    toolbar: Color32::from_rgb(0x2a, 0x2c, 0x32),
    field: Color32::from_rgb(0x1c, 0x1e, 0x22),
    hover: Color32::from_rgb(0x3a, 0x3d, 0x45),
    line: Color32::from_rgb(0x41, 0x45, 0x4e),
    text: Color32::from_rgb(0xe8, 0xea, 0xee),
    weak_text: Color32::from_rgb(0x9d, 0xa4, 0xb1),
    accent: Color32::from_rgb(0xe8, 0x7b, 0x4a),
};

pub fn palette(ctx: &Context) -> &'static Palette {
    match ctx.theme() {
        Theme::Light => &LIGHT,
        Theme::Dark => &DARK,
    }
}

pub fn apply(ctx: &Context) {
    ctx.set_fonts(fonts());
    ctx.options_mut(|options| {
        // Ctrl with plus, minus and zero zooms the page, not the toolbar.
        options.zoom_with_keyboard = false;
        // Pages also get the light theme if the system does not say which one it uses.
        options.fallback_theme = Theme::Light;
    });
    for (theme, palette) in [(Theme::Light, &LIGHT), (Theme::Dark, &DARK)] {
        ctx.set_visuals_of(theme, visuals(theme, palette));
    }
    ctx.all_styles_mut(|style| {
        for font in style.text_styles.values_mut() {
            font.size = font.size.max(11.0);
        }
        style
            .text_styles
            .insert(egui::TextStyle::Body, egui::FontId::proportional(13.5));
        style
            .text_styles
            .insert(egui::TextStyle::Button, egui::FontId::proportional(13.5));
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 28.0;
        style.spacing.menu_margin = Margin::same(6);
        style.interaction.selectable_labels = false;
        // Lets the mouse wheel move the row of tabs sideways.
        style.always_scroll_the_only_direction = true;
    });
}

/// egui packs menu items tightly. This gives them the size of other buttons.
pub fn roomy_menu(ui: &mut egui::Ui, width: f32) {
    ui.set_width(width);
    ui.spacing_mut().button_padding = egui::vec2(10.0, 5.0);
    ui.spacing_mut().item_spacing.y = 2.0;
}

fn visuals(theme: Theme, palette: &Palette) -> Visuals {
    let mut visuals = theme.default_visuals();
    let corners = CornerRadius::same(6);
    visuals.panel_fill = palette.toolbar;
    visuals.window_fill = palette.toolbar;
    visuals.extreme_bg_color = palette.field;
    visuals.window_stroke = Stroke::new(1.0_f32, palette.line);
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.weak_text_color = Some(palette.weak_text);
    visuals.hyperlink_color = palette.accent;
    visuals.selection.bg_fill = palette.accent.gamma_multiply(0.28);
    visuals.selection.stroke = Stroke::new(1.0_f32, palette.text);
    let shadow = Shadow {
        offset: [0, 4],
        blur: 16,
        spread: 0,
        color: Color32::from_black_alpha(if theme == Theme::Dark { 110 } else { 40 }),
    };
    visuals.popup_shadow = shadow;
    visuals.window_shadow = shadow;

    let widgets = &mut visuals.widgets;
    widgets.noninteractive.fg_stroke.color = palette.text;
    widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, palette.line);
    for (state, fill) in [
        (&mut widgets.inactive, palette.field),
        (&mut widgets.hovered, palette.hover),
        (&mut widgets.active, palette.line),
        (&mut widgets.open, palette.hover),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::NONE;
        state.fg_stroke = Stroke::new(1.5_f32, palette.text);
        state.corner_radius = corners;
        state.expansion = 0.0;
    }
    visuals
}

/// The system's own fonts, and whether each is for the main text. The others are for scripts that it
/// does not cover, as in titles of Chinese pages.
#[cfg(windows)]
const FONTS: &[(&str, bool)] = &[
    (r"C:\Windows\Fonts\segoeui.ttf", true),
    (r"C:\Windows\Fonts\malgun.ttf", false),
    (r"C:\Windows\Fonts\msyh.ttc", false),
];

/// Each system has these in another folder, and those that do not exist are skipped.
#[cfg(not(windows))]
const FONTS: &[(&str, bool)] = &[
    // Debian and Ubuntu
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", false),
    (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        false,
    ),
    // Fedora
    ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", false),
    (
        "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
        false,
    ),
    // Arch
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", false),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", false),
    // Common on all of them
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", false),
];

fn fonts() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    let names = fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default();
    for &(path, first) in FONTS {
        if let Some(data) = map_file(path) {
            fonts
                .font_data
                .insert(path.to_owned(), Arc::new(egui::FontData::from_static(data)));
            if first {
                names.insert(0, path.to_owned());
            } else {
                names.push(path.to_owned());
            }
        }
    }
    fonts
}

/// Maps a font into memory for as long as the browser runs. These fonts are over 30 MB together,
/// and this way only the parts that are used take up memory.
fn map_file(path: &str) -> Option<&'static [u8]> {
    let file = File::open(path).ok()?;
    // SAFETY: only the system can write to these files, and an update replaces them with new ones, so
    // nothing changes or shortens the file meanwhile.
    let map = unsafe { Mmap::map(&file) }.ok()?;
    Some(Box::leak(Box::new(map)))
}
