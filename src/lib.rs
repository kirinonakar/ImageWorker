//! ImageWorker library shared by the desktop app, CLI and worker processes.

mod catalog;
mod config;
mod enhance;
mod jobs;
mod language;
mod ltx;
mod model;
mod model_files;
mod paths;
mod request;
mod settings;
mod upscale;
pub(crate) mod video_resize;

pub mod background;
pub mod cuda;
pub mod diagnostics;
pub mod engine;
pub mod film;
pub mod media;
pub mod prefetch;
pub mod process_job;
pub mod session;
pub mod sysmon;

pub use catalog::Catalog;
pub use config::{Config, ROOT, SizeChoice, Workflow};
pub use enhance::{
    ENHANCE_EDIT_PROMPT, ENHANCE_I2V_PROMPT, ENHANCE_REF2V_PROMPT, ENHANCE_SYSTEM_PROMPT,
    ENHANCE_T2V_PROMPT, EnhanceMode, enhance_prompt,
};
pub use jobs::{Job, TextJob, UpscaleJob};
pub use language::{apply_language, english, t};
pub use model::{Family, InputMode, Model, ModelCapabilities};
pub use model_files::ModelFile;
pub use paths::{file_stamp, home, unique_path, unique_path_avoiding};
pub use request::{Request, is_prompt_file, read_prompt};
pub use settings::{DEFAULT_NEGATIVE, Lora, Settings, VIDEO_PIXEL_BUDGET};
pub use upscale::{sr_library, Upscale, Upscaler, upscaler_architecture};
