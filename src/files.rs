//! The system's own dialogs for choosing files to upload.

use std::path::PathBuf;

use rfd::FileDialog;
use servo::{EmbedderControlId, EventLoopWaker, FilePicker};
use winit::window::Window;

use crate::reports::{Report, Reports};

/// File choices that pages wait for. The dialogs run on their own threads, so pages keep working
/// behind them.
#[derive(Default)]
pub struct FileDialogs(Vec<FilePicker>);

impl FileDialogs {
    pub fn open(
        &mut self,
        picker: FilePicker,
        window: &Window,
        reports: &Reports,
        waker: Box<dyn EventLoopWaker>,
    ) {
        let mut dialog = FileDialog::new().set_parent(window);
        let extensions: Vec<&str> = picker
            .filter_patterns()
            .iter()
            .map(|pattern| pattern.0.as_str())
            .collect();
        if !extensions.is_empty() {
            dialog = dialog
                .add_filter("Supported files", &extensions)
                .add_filter("All files", &["*"]);
        }

        let id = picker.id();
        let folder = picker.select_directory();
        let several = picker.allow_select_multiple();
        self.0.push(picker);
        reports.run(waker, move || {
            let files = if folder {
                dialog.pick_folder().map(|folder| vec![folder])
            } else if several {
                dialog.pick_files()
            } else {
                dialog.pick_file().map(|file| vec![file])
            };
            Report::Files(id, files)
        });
    }

    /// Gives the user's choice to the page. `None` means that the user chose nothing.
    pub fn choose(&mut self, id: EmbedderControlId, files: Option<Vec<PathBuf>>) {
        let Some(place) = self.0.iter().position(|picker| picker.id() == id) else {
            return;
        };
        let mut picker = self.0.remove(place);
        match files {
            Some(files) => {
                picker.select(&files);
                picker.submit();
            }
            None => picker.dismiss(),
        }
    }

    /// Forgets a dialog whose page no longer wants the answer.
    pub fn forget(&mut self, id: EmbedderControlId) {
        self.0.retain(|picker| picker.id() != id);
    }
}
