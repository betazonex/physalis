use std::fs::{self, File};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use iced::futures::future::BoxFuture;
use physalis_bsdf::OpenPbrParams;
use physalis_gui::render_worker::FrameSnapshot;
use physalis_math::Rgb;
use physalis_mtlx::{
    ExportOptions, MAX_DOCUMENT_BYTES, MtlxError, MtlxMaterial, ParseOptions,
    export_openpbr_with_options, parse_openpbr_with_options,
};
use physalis_render::Framebuffer;
use physalis_scene::{Camera, Scene};
use serde::{Deserialize, Serialize};

use crate::material::Prepared;
use crate::settings::Settings;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileAction {
    Open,
    Save,
    ImportMtlx,
    ExportMtlx,
    Exr,
    Png,
}

impl FileAction {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Open => "Open scene",
            Self::Save => "Save scene",
            Self::ImportMtlx => "Import .mtlx",
            Self::ExportMtlx => "Export .mtlx",
            Self::Exr => "Export EXR",
            Self::Png => "Export PNG",
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Open | Self::Save => "json",
            Self::ImportMtlx | Self::ExportMtlx => "mtlx",
            Self::Exr => "exr",
            Self::Png => "png",
        }
    }
}

pub(crate) trait FileDialog {
    /// Starts selection on the UI thread and yields when the dialog completes.
    fn choose(&self, action: FileAction) -> BoxFuture<'static, Option<PathBuf>>;
}

pub(crate) struct NativeDialog;

impl FileDialog for NativeDialog {
    fn choose(&self, action: FileAction) -> BoxFuture<'static, Option<PathBuf>> {
        let dialog = rfd::AsyncFileDialog::new()
            .set_title(action.label())
            .add_filter(action.label(), &[action.extension()]);
        match action {
            FileAction::Open | FileAction::ImportMtlx => path_future(dialog.pick_file()),
            FileAction::Save => {
                path_future(dialog.set_file_name("scene.physalis.json").save_file())
            }
            FileAction::ExportMtlx => {
                path_future(dialog.set_file_name("material.mtlx").save_file())
            }
            FileAction::Exr => path_future(dialog.set_file_name("render.exr").save_file()),
            FileAction::Png => path_future(dialog.set_file_name("render.png").save_file()),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SceneDocument {
    #[serde(flatten)]
    scene: Scene,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    render: Option<Settings>,
}

fn path_future(
    selection: impl Future<Output = Option<rfd::FileHandle>> + Send + 'static,
) -> BoxFuture<'static, Option<PathBuf>> {
    Box::pin(async move { selection.await.map(|file| file.path().to_path_buf()) })
}

fn mtlx_names_from_path(path: &Path, material_index: usize) -> (String, String) {
    let raw = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default();
    let mut sanitized = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            sanitized.push(ch);
        } else if !sanitized.ends_with('_') {
            sanitized.push('_');
        }
    }
    let trimmed = sanitized.trim_matches('_');
    let material_name = if trimmed.is_empty() {
        format!("Material_{}", material_index + 1)
    } else if trimmed.as_bytes()[0].is_ascii_digit() {
        format!("M_{trimmed}")
    } else {
        trimmed.to_owned()
    };
    let shader_name = format!("SR_{material_name}");
    (material_name, shader_name)
}

pub(crate) enum FileJob {
    Open(Settings),
    Save {
        source: Arc<Scene>,
        materials: Vec<OpenPbrParams>,
        camera: Camera,
        settings: Settings,
    },
    ImportMtlx {
        material_index: usize,
    },
    ExportMtlx {
        material: OpenPbrParams,
        material_index: usize,
    },
    Export {
        frame: Arc<FrameSnapshot>,
        exposure: f32,
        action: FileAction,
    },
}

impl FileJob {
    pub(crate) fn action(&self) -> FileAction {
        match self {
            Self::Open(_) => FileAction::Open,
            Self::Save { .. } => FileAction::Save,
            Self::ImportMtlx { .. } => FileAction::ImportMtlx,
            Self::ExportMtlx { .. } => FileAction::ExportMtlx,
            Self::Export { action, .. } => *action,
        }
    }

    pub(crate) async fn run(self, selection: BoxFuture<'static, Option<PathBuf>>) -> FileOutcome {
        let Some(path) = selection.await else {
            return FileOutcome::Cancelled;
        };
        match tokio::task::spawn_blocking(move || self.run_at(&path)).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(error)) => FileOutcome::Failed(error),
            Err(error) => FileOutcome::Failed(format!("File task failed: {error}")),
        }
    }

    fn run_at(self, path: &Path) -> Result<FileOutcome, String> {
        let filename = path.file_name().unwrap_or_default().to_string_lossy();
        let action = self.action();
        // Keep the dialog's selected destination so its overwrite confirmation applies.
        let extension = action.extension();
        let is_pick = matches!(action, FileAction::Open | FileAction::ImportMtlx);
        if !is_pick
            && !path
                .extension()
                .is_some_and(|actual| actual.eq_ignore_ascii_case(extension))
        {
            return Err(format!("Use a filename ending in .{extension}."));
        }
        let completed = match self {
            Self::Open(fallback) => {
                let text =
                    fs::read_to_string(path).map_err(|error| format!("{filename}: {error}"))?;
                let document: SceneDocument =
                    serde_json::from_str(&text).map_err(|error| format!("{filename}: {error}"))?;
                let mut scene = document.scene;
                let settings = document.render.unwrap_or(fallback);
                settings
                    .validate()
                    .map_err(|error| format!("{filename}: {error}"))?;
                scene.camera.aspect_ratio =
                    settings.config.width as f32 / settings.config.height as f32;
                let prepared =
                    Prepared::compile(&scene, scene.materials.clone(), settings.multiscatter, None)
                        .map_err(|error| format!("{filename}: {error}"))?;
                FileOutcome::Opened(Arc::new(Opened {
                    filename: filename.into_owned(),
                    scene: Arc::new(scene),
                    settings,
                    prepared,
                }))
            }
            Self::Save {
                source,
                materials,
                camera,
                settings,
            } => {
                let mut scene = (*source).clone();
                scene.materials = materials;
                scene.camera = camera;
                let text = serde_json::to_string_pretty(&SceneDocument {
                    scene,
                    render: Some(settings),
                })
                .map_err(|error| format!("{filename}: {error}"))?;
                replace_file(path, |file| Ok(file.write_all(text.as_bytes())?))
                    .map_err(|error| format!("{filename}: {error}"))?;
                FileOutcome::Written(format!("Saved {filename}"))
            }
            Self::ImportMtlx { material_index } => {
                let mut bytes = Vec::new();
                File::open(path)
                    .and_then(|file| {
                        file.take(MAX_DOCUMENT_BYTES as u64 + 1)
                            .read_to_end(&mut bytes)
                    })
                    .map_err(|error| format!("{filename}: {error}"))?;
                let size = bytes.len();
                if size > MAX_DOCUMENT_BYTES {
                    return Ok(FileOutcome::MtlxFailed {
                        filename: filename.into_owned(),
                        error: MtlxError::DocumentTooLarge {
                            size,
                            limit: MAX_DOCUMENT_BYTES,
                        },
                    });
                }
                let text =
                    String::from_utf8(bytes).map_err(|error| format!("{filename}: {error}"))?;
                match parse_openpbr_with_options(&text, &ParseOptions::default()) {
                    Ok(material) => FileOutcome::ImportedMtlx(Arc::new(ImportedMtlx {
                        filename: filename.into_owned(),
                        material_index,
                        material,
                    })),
                    Err(error) => FileOutcome::MtlxFailed {
                        filename: filename.into_owned(),
                        error,
                    },
                }
            }
            Self::ExportMtlx {
                material,
                material_index,
            } => {
                let (material_name, shader_name) = mtlx_names_from_path(path, material_index);
                let options = ExportOptions {
                    material_name,
                    shader_name,
                    ..ExportOptions::default()
                };
                match export_openpbr_with_options(&material, &options) {
                    Ok(xml) => {
                        replace_file(path, |file| Ok(file.write_all(xml.as_bytes())?))
                            .map_err(|error| format!("{filename}: {error}"))?;
                        FileOutcome::Written(format!("Exported {filename}"))
                    }
                    Err(error) => FileOutcome::MtlxFailed {
                        filename: filename.into_owned(),
                        error,
                    },
                }
            }
            Self::Export {
                frame,
                exposure,
                action,
            } => {
                let (pixels, remainder) = frame.rgba.as_chunks::<4>();
                if !remainder.is_empty() {
                    return Err("Invalid RGBA frame.".into());
                }
                let pixels = pixels
                    .iter()
                    .map(|&[r, g, b, _]| Rgb::new(r, g, b))
                    .collect();
                let image = Framebuffer::new(frame.width, frame.height, pixels)
                    .map_err(|error| error.to_string())?;
                replace_file(path, |file| {
                    match action {
                        FileAction::Exr => image.write_exr_to(file)?,
                        FileAction::Png => file.write_all(&image.encode_png(exposure)?)?,
                        _ => unreachable!("export jobs only write images"),
                    }
                    Ok(())
                })
                .map_err(|error| format!("{filename}: {error}"))?;
                FileOutcome::Written(format!("Exported {filename}"))
            }
        };
        Ok(completed)
    }
}

struct StagedFile(Option<PathBuf>);

impl Drop for StagedFile {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn replace_file(
    destination: &Path,
    write: impl FnOnce(&mut File) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let (mut staged, mut file) = loop {
        let serial = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".physalis-{}-{serial}.tmp", std::process::id()));
        match options.open(&candidate) {
            Ok(file) => break (StagedFile(Some(candidate)), file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    };

    // The handle must close before cleanup or replacement, including on error.
    write(&mut file)?;
    file.flush()?;
    match fs::symlink_metadata(destination) {
        Ok(metadata) if metadata.permissions().readonly() => {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "destination is read-only",
            )
            .into());
        }
        Ok(metadata) if !metadata.is_file() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "destination is not a regular file",
            )
            .into());
        }
        Ok(metadata) => {
            // Rename uses directory permissions. Check access to the selected file
            // without modifying it, and close its handle before replacement.
            drop(File::options().write(true).open(destination)?);
            // Preserve standard permission mode bits. Group ownership and extended
            // ACLs in shared directories follow the OS's rename semantics.
            file.set_permissions(metadata.permissions())?;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    file.sync_all()?;
    drop(file);
    fs::rename(staged.0.as_ref().expect("staged file"), destination)?;
    staged.0 = None;
    Ok(())
}

#[derive(Clone)]
pub(crate) enum FileOutcome {
    Cancelled,
    Failed(String),
    MtlxFailed { filename: String, error: MtlxError },
    Written(String),
    Opened(Arc<Opened>),
    ImportedMtlx(Arc<ImportedMtlx>),
}

pub(crate) struct Opened {
    pub(crate) filename: String,
    pub(crate) scene: Arc<Scene>,
    pub(crate) settings: Settings,
    pub(crate) prepared: Prepared,
}

pub(crate) struct ImportedMtlx {
    pub(crate) filename: String,
    pub(crate) material_index: usize,
    pub(crate) material: MtlxMaterial,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct TestDir(PathBuf);

    impl TestDir {
        pub(crate) fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let serial = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir()
                    .join(format!("physalis-gui-{}-{serial}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(error) => panic!("create test directory: {error}"),
                }
            }
        }

        pub(crate) fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn materialx_import_rejects_oversized_files() {
        let dir = TestDir::new();
        let path = dir.path("oversized.mtlx");
        File::create(&path)
            .unwrap()
            .set_len(MAX_DOCUMENT_BYTES as u64 + 1)
            .unwrap();

        let outcome = FileJob::ImportMtlx { material_index: 0 }.run_at(&path);
        assert!(matches!(
            outcome,
            Ok(FileOutcome::MtlxFailed {
                error: MtlxError::DocumentTooLarge { size, limit: MAX_DOCUMENT_BYTES },
                ..
            }) if size == MAX_DOCUMENT_BYTES + 1
        ));
    }

    #[cfg(unix)]
    #[test]
    fn new_and_existing_private_files_stay_private() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TestDir::new();
        let destination = dir.path("private.json");
        let write = |file: &mut File| -> Result<(), Box<dyn std::error::Error>> {
            assert_eq!(file.metadata()?.permissions().mode() & 0o777 & !0o600, 0);
            file.write_all(b"new contents")?;
            Ok(())
        };
        replace_file(&destination, write).unwrap();
        let mode = fs::metadata(&destination).unwrap().permissions().mode();
        assert_eq!(mode & 0o777 & !0o600, 0);

        for expected_mode in [0o600, 0o640] {
            fs::set_permissions(&destination, fs::Permissions::from_mode(expected_mode)).unwrap();
            replace_file(&destination, write).unwrap();
            let mode = fs::metadata(&destination).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, expected_mode);
            assert_eq!(fs::read(&destination).unwrap(), b"new contents");
        }
    }

    #[cfg(unix)]
    #[test]
    fn replacement_requires_effective_write_access_to_the_existing_file() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TestDir::new();
        let destination = dir.path("owner-read-only.json");
        fs::write(&destination, b"existing contents").unwrap();
        fs::set_permissions(&destination, fs::Permissions::from_mode(0o460)).unwrap();

        match File::options().write(true).open(&destination) {
            // Privileged processes can bypass mode-based write denial.
            Ok(_) => return,
            Err(error) => assert_eq!(error.kind(), io::ErrorKind::PermissionDenied),
        }

        let error =
            replace_file(&destination, |file| Ok(file.write_all(b"new contents")?)).unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(fs::read(&destination).unwrap(), b"existing contents");
        let mode = fs::metadata(&destination).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o460);
        assert_eq!(fs::read_dir(dir.path("")).unwrap().count(), 1);
    }

    #[test]
    fn partial_write_failure_preserves_destination_and_removes_staging_file() {
        let dir = TestDir::new();
        let destination = dir.path("scene.json");
        fs::write(&destination, b"existing contents").unwrap();
        let error = replace_file(&destination, |file| {
            file.write_all(b"partially written contents")?;
            Err(io::Error::other("simulated write failure").into())
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "simulated write failure");
        assert_eq!(fs::read(&destination).unwrap(), b"existing contents");
        assert_eq!(fs::read_dir(dir.path("")).unwrap().count(), 1);

        let directory = dir.path("directory.png");
        fs::create_dir(&directory).unwrap();
        assert!(replace_file(&directory, |file| Ok(file.write_all(b"preview")?)).is_err());
        assert!(directory.is_dir());
        assert_eq!(fs::read_dir(dir.path("")).unwrap().count(), 2);
    }
}
