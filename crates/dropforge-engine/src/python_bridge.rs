use dropforge_core::error::{DropForgeError, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

/// Resolves the `python/` directory containing `dropforge_py`.
pub fn resolve_python_root(workspace_dir: &Path) -> PathBuf {
    let local = workspace_dir.join("python");
    if local.join("dropforge_py").is_dir() {
        return local;
    }
    // Fallback relative to executable or manifest dir
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for ancestor in parent.ancestors() {
                let cand = ancestor.join("python");
                if cand.join("dropforge_py").is_dir() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|r| r.join("python"))
        .unwrap_or(local)
}

/// Runs a `dropforge_py.worker` JSON command asynchronously, streaming each JSONL
/// event to `on_event` and returning the final payload from the completion event.
pub async fn run_python_worker<F>(
    workspace_dir: &Path,
    runs_dir: &Path,
    job_id: &str,
    payload: serde_json::Value,
    mut on_event: F,
) -> Result<serde_json::Value>
where
    F: FnMut(serde_json::Value) + Send,
{
    tokio::fs::create_dir_all(runs_dir).await?;
    let req_path = runs_dir.join(format!("{job_id}_req.json"));
    tokio::fs::write(&req_path, serde_json::to_vec_pretty(&payload)?).await?;

    let python_root = resolve_python_root(workspace_dir);
    let mut cmd = Command::new("python3");
    cmd.arg("-m")
        .arg("dropforge_py.worker")
        .arg(&req_path)
        .env("PYTHONPATH", &python_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        DropForgeError::Execution(format!("Failed to spawn python3 worker: {e}"))
    })?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| DropForgeError::Execution("Missing worker stdout".into()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| DropForgeError::Execution("Missing worker stderr".into()))?;

    let stderr_handle = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        let mut errs = Vec::new();
        while let Ok(Some(line)) = reader.next_line().await {
            errs.push(line);
        }
        errs.join("\n")
    });

    let mut final_result: Option<serde_json::Value> = None;
    let mut worker_err: Option<String> = None;
    let mut lines = BufReader::new(stdout).lines();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(evt) => {
                let kind = evt.get("event").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "train_complete" | "dag_complete" | "agent_complete" => {
                        final_result = evt.get("result").cloned();
                    }
                    "infer_complete" => {
                        final_result = Some(evt.clone());
                    }
                    "error" => {
                        worker_err = evt
                            .get("error")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string());
                    }
                    _ => {
                        on_event(evt);
                    }
                }
            }
            Err(_) => {
                tracing::debug!("Python worker non-JSON stdout: {trimmed}");
            }
        }
    }

    let status = child.wait().await?;
    let stderr_text = stderr_handle.await.unwrap_or_default();

    if !status.success() {
        let msg = worker_err.unwrap_or_else(|| {
            if stderr_text.is_empty() {
                format!("Python worker exited with {status}")
            } else {
                stderr_text
            }
        });
        return Err(DropForgeError::Execution(msg));
    }

    final_result.ok_or_else(|| {
        DropForgeError::Execution("Python worker exited cleanly without completion event".into())
    })
}
