//! what can go wrong loading a model folder; every variant says which file

use std::{
    error::Error,
    fmt, fs, io,
    path::{Path, PathBuf},
};

use serde::de::DeserializeOwned;

#[derive(Debug)]
pub enum LoadError {
    /// the file couldn't be read
    Io { path: PathBuf, source: io::Error },
    /// the file isn't the json we expected
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    /// the file parsed but its contents are wrong (bad shape, missing token, ...)
    Invalid { path: PathBuf, message: String },
}

impl LoadError {
    pub fn invalid(path: &Path, message: impl Into<String>) -> Self {
        Self::Invalid {
            path: path.to_path_buf(),
            message: message.into(),
        }
    }

    pub fn path(&self) -> &Path {
        match self {
            Self::Io { path, .. } | Self::Json { path, .. } | Self::Invalid { path, .. } => path,
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path().display();
        match self {
            Self::Io { source, .. } => write!(f, "{path}: {source}"),
            Self::Json { source, .. } => write!(f, "{path}: bad json: {source}"),
            Self::Invalid { message, .. } => write!(f, "{path}: {message}"),
        }
    }
}

impl Error for LoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            Self::Invalid { .. } => None,
        }
    }
}

pub(crate) fn read_to_string(path: &Path) -> Result<String, LoadError> {
    fs::read_to_string(path).map_err(|source| LoadError::Io {
        path: path.to_path_buf(),
        source,
    })
}

pub(crate) fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, LoadError> {
    serde_json::from_str(&read_to_string(path)?).map_err(|source| LoadError::Json {
        path: path.to_path_buf(),
        source,
    })
}
