use std::path::{Component, Path, PathBuf};

use crate::error::{DropForgeError, Result};

/// Sanitizes a user-supplied filename or artifact identifier to prevent
/// path traversal, hidden dotfile injection, or NUL-byte smuggling.
pub fn sanitize_artifact_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DropForgeError::SecurityViolation(
            "Artifact name cannot be empty".into(),
        ));
    }
    if trimmed.contains('\0') {
        return Err(DropForgeError::SecurityViolation(
            "Artifact name contains NUL byte".into(),
        ));
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
        return Err(DropForgeError::SecurityViolation(format!(
            "Path traversal characters disallowed in '{trimmed}'"
        )));
    }
    if trimmed.starts_with('.') {
        return Err(DropForgeError::SecurityViolation(format!(
            "Hidden leading dot disallowed in '{trimmed}'"
        )));
    }

    let cleaned: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();

    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        return Err(DropForgeError::SecurityViolation(
            "Sanitized artifact name is invalid".into(),
        ));
    }
    if cleaned.len() > 128 {
        return Err(DropForgeError::SecurityViolation(
            "Artifact name exceeds 128 characters".into(),
        ));
    }

    Ok(cleaned)
}

/// Resolves `name` inside `base_dir`, guaranteeing the resulting path never escapes `base_dir`.
pub fn safe_join(base_dir: &Path, name: &str) -> Result<PathBuf> {
    let safe_name = sanitize_artifact_name(name)?;
    let candidate = base_dir.join(&safe_name);
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(DropForgeError::SecurityViolation(
                "Parent directory component rejected".into(),
            ));
        }
    }
    Ok(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_and_hidden_names() {
        assert!(sanitize_artifact_name("../secret").is_err());
        assert!(sanitize_artifact_name("foo/bar.json").is_err());
        assert!(sanitize_artifact_name("foo\\bar.json").is_err());
        assert!(sanitize_artifact_name(".env").is_err());
        assert!(sanitize_artifact_name("bad\0name").is_err());
        assert!(sanitize_artifact_name("").is_err());
    }

    #[test]
    fn accepts_and_normalizes_valid_names() {
        assert_eq!(sanitize_artifact_name("my-model_v1.safetensors").unwrap(), "my-model_v1.safetensors");
        assert_eq!(sanitize_artifact_name("my dataset 1.jsonl").unwrap(), "my_dataset_1.jsonl");
    }
}
