//! What the user can choose, the file that keeps it, and the panel that shows it.

use std::fs;
use std::path::Path;
use std::time::Duration;

use egui::{
    Align, ComboBox, Context, CornerRadius, Layout, Margin, Rect, RichText, ScrollArea, Stroke,
    TextEdit, Ui,
};
use serde_json::{Map, Value, json};
use url::Url;

use crate::address;
use crate::command::Command;
use crate::icons::{self, Icon};
use crate::panels::side_panel;
use crate::theme;

const FILE_NAME: &str = "settings.json";

/// The web searches to choose from. The words to search for take the place of `%s`.
const ENGINES: [(&str, &str); 4] = [
    ("DuckDuckGo", "https://duckduckgo.com/html/?q=%s"),
    ("Google", "https://www.google.com/search?q=%s"),
    ("Bing", "https://www.bing.com/search?q=%s"),
    ("Startpage", "https://www.startpage.com/do/search?q=%s"),
];

/// The times after which a tab sleeps, in minutes.
const SLEEP_TIMES: [(Option<u64>, &str); 4] = [
    (Some(15), "15 minutes"),
    (Some(30), "30 minutes"),
    (Some(120), "2 hours"),
    (None, "Never"),
];
const LONGEST_SLEEP_TIME: u64 = 7 * 24 * 60;

#[derive(Clone, Debug, PartialEq)]
pub enum Engine {
    /// A place in [`ENGINES`].
    Known(usize),
    /// An address with `%s` in it.
    Custom(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Look {
    System,
    Light,
    Dark,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub engine: Engine,
    pub restore_tabs: bool,
    /// What new tabs show. `None` is the browser's own start page.
    pub home: Option<Url>,
    /// In minutes. `None` keeps all tabs awake.
    pub sleep_after: Option<u64>,
    pub look: Look,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engine: Engine::Known(0),
            restore_tabs: true,
            home: None,
            sleep_after: Some(30),
            look: Look::System,
        }
    }
}

const LOOKS: [(Look, &str); 3] = [
    (Look::System, "system"),
    (Look::Light, "light"),
    (Look::Dark, "dark"),
];
const NEVER: &str = "never";
const START_PAGE: &str = "start page";
const LAST_TABS: &str = "last tabs";
const NEW_TAB: &str = "new tab";

impl Settings {
    /// The address of the web search, with `%s` for the words.
    pub fn search(&self) -> &str {
        match &self.engine {
            Engine::Known(place) => ENGINES[*place].1,
            Engine::Custom(address) => address,
        }
    }

    pub fn sleep_after(&self) -> Option<Duration> {
        self.sleep_after
            .map(|minutes| Duration::from_secs(minutes * 60))
    }

    /// Reads the file in this folder. What is missing or makes no sense gets its default.
    pub fn load(profile: &Path) -> Self {
        let path = profile.join(FILE_NAME);
        match fs::read(&path) {
            Ok(text) => match serde_json::from_slice(&text) {
                Ok(values) => Self::read(&values),
                Err(error) => {
                    eprintln!("{} is broken: {error}", path.display());
                    Self::default()
                }
            },
            // There is none until the user changes something.
            Err(_) => Self::default(),
        }
    }

    fn read(values: &Value) -> Self {
        let default = Self::default();
        let text = |name: &str| values[name].as_str();
        let engine = text("search_engine").and_then(|name| {
            let known = |(engine, _): &(&str, &str)| engine.eq_ignore_ascii_case(name);
            match ENGINES.iter().position(known) {
                Some(place) => Some(Engine::Known(place)),
                None => is_search(name).then(|| Engine::Custom(name.to_owned())),
            }
        });
        let sleep_after = match &values["tabs_sleep_after_minutes"] {
            Value::String(text) if text == NEVER => None,
            value => match value.as_u64() {
                Some(minutes @ 1..=LONGEST_SLEEP_TIME) => Some(minutes),
                _ => default.sleep_after,
            },
        };
        let look = text("theme")
            .and_then(|name| LOOKS.iter().find(|(_, look)| *look == name))
            .map_or(default.look, |(look, _)| *look);
        Self {
            engine: engine.unwrap_or(default.engine),
            restore_tabs: text("at_start") != Some(NEW_TAB),
            home: text("new_tabs_show").and_then(home_address),
            sleep_after,
            look,
        }
    }

    /// Replaces the file, and keeps the values in it that only another version knows.
    pub fn save(&self, profile: &Path) -> std::io::Result<()> {
        let path = profile.join(FILE_NAME);
        let mut values: Map<String, Value> = fs::read(&path)
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok())
            .unwrap_or_default();
        self.write(&mut values);
        let text = serde_json::to_string_pretty(&values).expect("the values are plain text");
        // If the computer stops now, one of the two files is whole.
        let new = path.with_extension("json.new");
        fs::write(&new, text + "\n")?;
        fs::rename(new, path)
    }

    fn write(&self, values: &mut Map<String, Value>) {
        let engine = match &self.engine {
            Engine::Known(place) => ENGINES[*place].0,
            Engine::Custom(address) => address,
        };
        let look = LOOKS.iter().find(|(look, _)| *look == self.look);
        for (name, value) in [
            ("search_engine", json!(engine)),
            (
                "at_start",
                json!(if self.restore_tabs {
                    LAST_TABS
                } else {
                    NEW_TAB
                }),
            ),
            (
                "new_tabs_show",
                json!(self.home.as_ref().map_or(START_PAGE, Url::as_str)),
            ),
            (
                "tabs_sleep_after_minutes",
                self.sleep_after
                    .map_or(json!(NEVER), |minutes| json!(minutes)),
            ),
            ("theme", json!(look.map(|(_, name)| *name))),
        ] {
            values.insert(name.to_owned(), value);
        }
    }
}

/// Whether an address can be a web search.
fn is_search(address: &str) -> bool {
    address.contains("%s")
        && Url::parse(&address.replace("%s", "x"))
            .is_ok_and(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
}

/// Reads the address of a page for new tabs. Words to search for are none.
fn home_address(text: &str) -> Option<Url> {
    address::without_search(text).filter(|url| matches!(url.scheme(), "http" | "https" | "file"))
}

pub struct SettingsPanel {
    /// The two addresses as they are in their fields, which can be wrong or half done.
    search: String,
    home: String,
    /// Which of the two the user has chosen, also while the address is not usable yet.
    own_search: bool,
    own_home: bool,
}

impl SettingsPanel {
    pub fn new(settings: &Settings) -> Self {
        let search = match &settings.engine {
            Engine::Known(_) => String::new(),
            Engine::Custom(address) => address.clone(),
        };
        Self {
            own_search: !search.is_empty(),
            own_home: settings.home.is_some(),
            search,
            home: settings
                .home
                .as_ref()
                .map_or_else(String::new, Url::to_string),
        }
    }

    /// Shows the panel along the right side of `page`.
    pub fn show(
        &mut self,
        ctx: &Context,
        page: Rect,
        settings: &Settings,
        commands: &mut Vec<Command>,
    ) {
        let close = Command::CloseSettings;
        side_panel(ctx, "settings", page, close, commands, |ui, commands| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Settings").size(18.0));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icons::button(ui, Icon::Close, 28.0, true, "Close (Ctrl+,)").clicked() {
                        commands.push(Command::CloseSettings);
                    }
                });
            });
            ui.add_space(4.0);
            ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                let mut changed = settings.clone();
                self.show_choices(ui, &mut changed);
                if changed != *settings {
                    commands.push(Command::ChangeSettings(Box::new(changed)));
                }

                heading(ui, "Bookmarks");
                ui.horizontal(|ui| {
                    if ui.button("Import…").clicked() {
                        commands.push(Command::ImportBookmarks);
                    }
                    if ui.button("Export…").clicked() {
                        commands.push(Command::ExportBookmarks);
                    }
                });
                note(
                    ui,
                    "Chrome, Edge and Firefox can write and read the same file. Look for “Export \
                     bookmarks” in their bookmark manager.",
                );
            });
        });
    }

    fn show_choices(&mut self, ui: &mut Ui, settings: &mut Settings) {
        // Without an outline, empty circles and fields are hard to see.
        let outline = theme::palette(ui.ctx()).weak_text.gamma_multiply(0.6);
        ui.visuals_mut().widgets.inactive.bg_stroke = Stroke::new(1.0_f32, outline);
        let width = ui.available_width() - 8.0;

        heading(ui, "Search engine");
        let engine = match &settings.engine {
            _ if self.own_search => "Another one",
            Engine::Known(place) => ENGINES[*place].0,
            Engine::Custom(_) => "Another one",
        };
        ComboBox::from_id_salt("search engine")
            .width(width)
            .selected_text(engine)
            .show_ui(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                for (place, (name, _)) in ENGINES.iter().enumerate() {
                    let is_chosen = !self.own_search && settings.engine == Engine::Known(place);
                    if ui.selectable_label(is_chosen, *name).clicked() {
                        settings.engine = Engine::Known(place);
                        self.own_search = false;
                    }
                }
                if ui
                    .selectable_label(self.own_search, "Another one")
                    .clicked()
                {
                    self.own_search = true;
                }
            });
        if self.own_search {
            let hint = "https://example.com/search?q=%s";
            if field(ui, &mut self.search, hint, width) && is_search(self.search.trim()) {
                settings.engine = Engine::Custom(self.search.trim().to_owned());
            }
            note(
                ui,
                if self.search.trim().is_empty() || is_search(self.search.trim()) {
                    "The address of a search, with %s in place of the words."
                } else {
                    "This is not a web address with %s in it, so it is not used."
                },
            );
        }

        heading(ui, "When RustyWeb starts");
        ui.radio_value(&mut settings.restore_tabs, true, "Open the last tabs");
        ui.radio_value(&mut settings.restore_tabs, false, "Open a new tab");

        heading(ui, "New tabs show");
        if ui.radio(!self.own_home, "The start page").clicked() {
            self.own_home = false;
            settings.home = None;
        }
        if ui.radio(self.own_home, "A website").clicked() {
            self.own_home = true;
            settings.home = home_address(&self.home);
        }
        if self.own_home {
            if field(ui, &mut self.home, "example.com", width) {
                settings.home = home_address(&self.home);
            }
            if !self.home.trim().is_empty() && home_address(&self.home).is_none() {
                note(
                    ui,
                    "This is not an address, so new tabs show the start page.",
                );
            }
        }

        heading(ui, "Tabs you do not use go to sleep after");
        let time = |minutes: Option<u64>| {
            let known = SLEEP_TIMES.iter().find(|(time, _)| *time == minutes);
            match (known, minutes) {
                (Some((_, name)), _) => (*name).to_owned(),
                (None, minutes) => format!("{} minutes", minutes.unwrap_or_default()),
            }
        };
        ComboBox::from_id_salt("sleep time")
            .width(width)
            .selected_text(time(settings.sleep_after))
            .show_ui(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                for (minutes, name) in SLEEP_TIMES {
                    ui.selectable_value(&mut settings.sleep_after, minutes, name);
                }
            });
        note(
            ui,
            "This saves memory. A sleeping tab loads again when you select it.",
        );

        heading(ui, "Theme");
        ui.horizontal(|ui| {
            for (look, name) in [
                (Look::System, "System"),
                (Look::Light, "Light"),
                (Look::Dark, "Dark"),
            ] {
                ui.radio_value(&mut settings.look, look, name);
            }
        });
    }
}

fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(12.0);
    ui.label(RichText::new(text).strong());
    ui.add_space(2.0);
}

fn note(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(12.0).weak());
}

/// Shows a field for an address, and returns whether the user changed it.
fn field(ui: &mut Ui, text: &mut String, hint: &str, width: f32) -> bool {
    ui.scope(|ui| {
        ui.visuals_mut().widgets.inactive.corner_radius = CornerRadius::same(6);
        ui.add(
            TextEdit::singleline(text)
                .hint_text(hint)
                .margin(Margin::symmetric(10, 7))
                .desired_width(width),
        )
        .changed()
    })
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Settings {
        Settings::read(&serde_json::from_str(text).unwrap())
    }

    #[test]
    fn settings_survive_a_restart() {
        let all = [
            Settings::default(),
            Settings {
                engine: Engine::Known(2),
                restore_tabs: false,
                home: Url::parse("https://news.example/").ok(),
                sleep_after: None,
                look: Look::Dark,
            },
            Settings {
                engine: Engine::Custom("https://s.example/find/%s?x=1".to_owned()),
                sleep_after: Some(45),
                look: Look::Light,
                ..Settings::default()
            },
        ];
        for settings in all {
            let mut values = Map::new();
            settings.write(&mut values);
            assert_eq!(Settings::read(&Value::Object(values)), settings);
        }
    }

    #[test]
    fn broken_values_become_defaults_one_by_one() {
        let default = Settings::default();
        for text in ["{}", "[]", "null", "3", r#""text""#] {
            assert_eq!(read(text), default, "{text}");
        }
        let broken = r#"{
            "search_engine": "javascript:%s", "at_start": 7, "new_tabs_show": "two words",
            "tabs_sleep_after_minutes": -5, "theme": "pink", "unknown": {"a": [1]}
        }"#;
        assert_eq!(read(broken), default);
        let mixed = r#"{"theme": "dark", "search_engine": "https://x.example/", "at_start": null}"#;
        assert_eq!(
            read(mixed),
            Settings {
                look: Look::Dark,
                ..default
            }
        );
        assert_eq!(read(r#"{"tabs_sleep_after_minutes": 1e99}"#), read("{}"));
        assert_eq!(
            read(r#"{"search_engine": "bing"}"#).engine,
            Engine::Known(2)
        );
    }

    #[test]
    fn the_file_keeps_values_of_other_versions() {
        let folder = std::env::temp_dir().join(format!("rustyweb-settings-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(FILE_NAME);
        assert_eq!(Settings::load(&folder), Settings::default());

        fs::write(&path, r#"{"later": [1, 2], "theme": "dark"}"#).unwrap();
        let mut settings = Settings::load(&folder);
        settings.sleep_after = None;
        settings.save(&folder).unwrap();
        assert!(fs::read_to_string(&path).unwrap().contains("later"));
        assert_eq!(Settings::load(&folder), settings);

        for broken in [&b""[..], b"{", b"\xff\xfe", b"[[[["] {
            fs::write(&path, broken).unwrap();
            assert_eq!(Settings::load(&folder), Settings::default());
        }
        settings.save(&folder).unwrap();
        assert_eq!(Settings::load(&folder), settings);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_search_needs_a_place_for_the_words() {
        assert!(ENGINES.iter().all(|(_, address)| is_search(address)));
        assert!(is_search("http://localhost:8080/%s"));
        assert!(!is_search("https://example.com/?q="));
        assert!(!is_search("file:///%s"));
        assert!(!is_search("%s"));
    }
}
