use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub kind: String,
    pub status: JobStatus,
    pub created_unix_ms: u128,
    pub events: Vec<serde_json::Value>,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
}

/// Thread-safe registry for asynchronous training, fine-tuning, and orchestration jobs
/// with per-job SSE broadcast channels.
#[derive(Clone, Default)]
pub struct JobRegistry {
    jobs: Arc<RwLock<HashMap<String, JobRecord>>>,
    channels: Arc<RwLock<HashMap<String, broadcast::Sender<serde_json::Value>>>>,
}

impl JobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn create_job(&self, job_id: &str, kind: &str) -> broadcast::Sender<serde_json::Value> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let rec = JobRecord {
            job_id: job_id.to_string(),
            kind: kind.to_string(),
            status: JobStatus::Queued,
            created_unix_ms: now,
            events: Vec::new(),
            result: None,
            error: None,
        };
        let (tx, _rx) = broadcast::channel(256);
        self.jobs.write().await.insert(job_id.to_string(), rec);
        self.channels.write().await.insert(job_id.to_string(), tx.clone());
        tx
    }

    pub async fn set_running(&self, job_id: &str) {
        if let Some(rec) = self.jobs.write().await.get_mut(job_id) {
            rec.status = JobStatus::Running;
        }
    }

    pub async fn push_event(&self, job_id: &str, evt: serde_json::Value) {
        if let Some(rec) = self.jobs.write().await.get_mut(job_id) {
            rec.events.push(evt.clone());
        }
        if let Some(tx) = self.channels.read().await.get(job_id) {
            let _ = tx.send(evt);
        }
    }

    pub async fn complete_job(&self, job_id: &str, result: serde_json::Value) {
        if let Some(rec) = self.jobs.write().await.get_mut(job_id) {
            rec.status = JobStatus::Completed;
            rec.result = Some(result.clone());
        }
        if let Some(tx) = self.channels.read().await.get(job_id) {
            let _ = tx.send(serde_json::json!({
                "event": "job_completed",
                "job_id": job_id,
                "result": result
            }));
        }
    }

    pub async fn fail_job(&self, job_id: &str, err: String) {
        if let Some(rec) = self.jobs.write().await.get_mut(job_id) {
            rec.status = JobStatus::Failed;
            rec.error = Some(err.clone());
        }
        if let Some(tx) = self.channels.read().await.get(job_id) {
            let _ = tx.send(serde_json::json!({
                "event": "job_failed",
                "job_id": job_id,
                "error": err
            }));
        }
    }

    pub async fn get(&self, job_id: &str) -> Option<JobRecord> {
        self.jobs.read().await.get(job_id).cloned()
    }

    pub async fn list(&self) -> Vec<JobRecord> {
        let mut items: Vec<JobRecord> = self.jobs.read().await.values().cloned().collect();
        items.sort_by(|a, b| b.created_unix_ms.cmp(&a.created_unix_ms));
        items
    }

    pub async fn subscribe(&self, job_id: &str) -> Option<broadcast::Receiver<serde_json::Value>> {
        self.channels.read().await.get(job_id).map(|tx| tx.subscribe())
    }
}
