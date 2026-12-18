use dropforge_core::hardware::HardwareProfile;
use dropforge_engine::job::JobRegistry;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Default)]
pub struct MetricsCounters {
    pub http_requests_total: AtomicU64,
    pub datasets_uploaded_total: AtomicU64,
    pub tokenizers_trained_total: AtomicU64,
    pub train_jobs_started_total: AtomicU64,
    pub train_jobs_completed_total: AtomicU64,
    pub dag_runs_total: AtomicU64,
    pub agent_runs_total: AtomicU64,
    pub inference_calls_total: AtomicU64,
}

impl MetricsCounters {
    pub fn render_prometheus(&self, active_jobs: usize, hw: &HardwareProfile) -> String {
        format!(
            concat!(
                "# HELP dropforge_http_requests_total Total HTTP requests handled\n",
                "# TYPE dropforge_http_requests_total counter\n",
                "dropforge_http_requests_total {}\n",
                "# HELP dropforge_datasets_uploaded_total Total datasets ingested\n",
                "# TYPE dropforge_datasets_uploaded_total counter\n",
                "dropforge_datasets_uploaded_total {}\n",
                "# HELP dropforge_tokenizers_trained_total Total tokenizers trained\n",
                "# TYPE dropforge_tokenizers_trained_total counter\n",
                "dropforge_tokenizers_trained_total {}\n",
                "# HELP dropforge_train_jobs_started_total Total training/fine-tuning jobs started\n",
                "# TYPE dropforge_train_jobs_started_total counter\n",
                "dropforge_train_jobs_started_total {}\n",
                "# HELP dropforge_train_jobs_completed_total Total training/fine-tuning jobs completed\n",
                "# TYPE dropforge_train_jobs_completed_total counter\n",
                "dropforge_train_jobs_completed_total {}\n",
                "# HELP dropforge_dag_runs_total Total Non-Agentic/Hybrid DAG pipelines executed\n",
                "# TYPE dropforge_dag_runs_total counter\n",
                "dropforge_dag_runs_total {}\n",
                "# HELP dropforge_agent_runs_total Total Agentic AI runs executed\n",
                "# TYPE dropforge_agent_runs_total counter\n",
                "dropforge_agent_runs_total {}\n",
                "# HELP dropforge_inference_calls_total Total model inference calls\n",
                "# TYPE dropforge_inference_calls_total counter\n",
                "dropforge_inference_calls_total {}\n",
                "# HELP dropforge_jobs_tracked Currently tracked jobs in registry\n",
                "# TYPE dropforge_jobs_tracked gauge\n",
                "dropforge_jobs_tracked {}\n",
                "# HELP dropforge_available_ram_bytes Available system RAM in bytes\n",
                "# TYPE dropforge_available_ram_bytes gauge\n",
                "dropforge_available_ram_bytes {}\n",
            ),
            self.http_requests_total.load(Ordering::Relaxed),
            self.datasets_uploaded_total.load(Ordering::Relaxed),
            self.tokenizers_trained_total.load(Ordering::Relaxed),
            self.train_jobs_started_total.load(Ordering::Relaxed),
            self.train_jobs_completed_total.load(Ordering::Relaxed),
            self.dag_runs_total.load(Ordering::Relaxed),
            self.agent_runs_total.load(Ordering::Relaxed),
            self.inference_calls_total.load(Ordering::Relaxed),
            active_jobs,
            hw.available_ram_bytes,
        )
    }
}

#[derive(Clone)]
pub struct AppState {
    pub workspace_dir: PathBuf,
    pub hardware: HardwareProfile,
    pub jobs: JobRegistry,
    pub metrics: Arc<MetricsCounters>,
    pub ready: Arc<AtomicBool>,
}

impl AppState {
    pub fn new(workspace_dir: impl AsRef<Path>) -> std::io::Result<Self> {
        let ws = workspace_dir.as_ref().to_path_buf();
        for sub in ["datasets", "tokenizers", "blueprints", "models", "runs", "pipelines"] {
            std::fs::create_dir_all(ws.join(sub))?;
        }
        Ok(Self {
            workspace_dir: ws,
            hardware: HardwareProfile::probe(),
            jobs: JobRegistry::new(),
            metrics: Arc::new(MetricsCounters::default()),
            ready: Arc::new(AtomicBool::new(true)),
        })
    }

    pub fn datasets_dir(&self) -> PathBuf {
        self.workspace_dir.join("datasets")
    }

    pub fn tokenizers_dir(&self) -> PathBuf {
        self.workspace_dir.join("tokenizers")
    }

    pub fn blueprints_dir(&self) -> PathBuf {
        self.workspace_dir.join("blueprints")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.workspace_dir.join("models")
    }

    pub fn runs_dir(&self) -> PathBuf {
        self.workspace_dir.join("runs")
    }
}
