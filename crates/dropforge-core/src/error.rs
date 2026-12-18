use thiserror::Error;

/// Canonical error type across all DropForge crates.
#[derive(Debug, Error)]
pub enum DropForgeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Security violation: {0}")]
    SecurityViolation(String),

    #[error("Blueprint validation failed: {0}")]
    BlueprintInvalid(String),

    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    #[error("Export error: {0}")]
    Export(String),

    #[error("Resource budget exceeded: {0}")]
    ResourceBudget(String),

    #[error("Not found: {0}")]
    NotFound(String),

    #[error("Execution error: {0}")]
    Execution(String),
}

pub type Result<T> = std::result::Result<T, DropForgeError>;
