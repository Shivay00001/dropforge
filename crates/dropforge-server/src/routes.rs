use axum::{
    extract::{DefaultBodyLimit, Multipart, Path, State},
    http::{header, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use dropforge_core::{
    blueprint::{solve_auto_train_plan, ModelBlueprint, TrainingMode},
    dataset::{profile_dataset_file, DatasetProfile},
    error::DropForgeError,
    security::{safe_join, sanitize_artifact_name},
    tokenizer::{
        NormalizationMode, PreTokenizerMode, TokenizerAlgorithm, TokenizerArtifact,
        TokenizerTrainConfig,
    },
};
use dropforge_engine::python_bridge::run_python_worker;
use futures_util::stream::Stream;
use serde::Deserialize;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use crate::state::AppState;

const STUDIO_HTML: &str = include_str!("ui.html");

pub struct ApiError(pub DropForgeError);

impl From<DropForgeError> for ApiError {
    fn from(e: DropForgeError) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            DropForgeError::InvalidInput(_)
            | DropForgeError::BlueprintInvalid(_)
            | DropForgeError::Tokenizer(_) => StatusCode::BAD_REQUEST,
            DropForgeError::SecurityViolation(_) => StatusCode::FORBIDDEN,
            DropForgeError::NotFound(_) => StatusCode::NOT_FOUND,
            DropForgeError::ResourceBudget(_) => StatusCode::UNPROCESSABLE_ENTITY,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        let body = Json(serde_json::json!({
            "error": self.0.to_string(),
        }));
        (status, body).into_response()
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(ui_index))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics_endpoint))
        .route("/api/hardware", get(get_hardware))
        .route("/api/datasets", get(list_datasets))
        .route("/api/datasets/upload", post(upload_dataset))
        .route("/api/tokenizers", get(list_tokenizers))
        .route("/api/tokenizers/train", post(train_tokenizer))
        .route("/api/tokenizers/inspect", post(inspect_tokenizer))
        .route("/api/tokenizers/:name/hf", get(export_hf_tokenizer))
        .route("/api/blueprints/presets", get(list_blueprint_presets))
        .route("/api/blueprints/validate", post(validate_blueprint))
        .route("/api/blueprints/plan", post(plan_blueprint))
        .route("/api/train", post(start_training))
        .route("/api/finetune", post(start_training))
        .route("/api/models", get(list_models))
        .route("/api/models/infer", post(infer_model))
        .route("/api/orchestrate/dag", post(orchestrate_dag))
        .route("/api/orchestrate/agent", post(orchestrate_agent))
        .route("/api/jobs", get(list_jobs))
        .route("/api/jobs/:id", get(get_job))
        .route("/api/jobs/:id/events", get(stream_job_events))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn ui_index() -> Html<&'static str> {
    Html(STUDIO_HTML)
}

async fn healthz(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    Json(serde_json::json!({ "status": "ok", "service": "dropforge" }))
}

async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    if state.ready.load(Ordering::Relaxed) {
        (StatusCode::OK, Json(serde_json::json!({ "ready": true })))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "ready": false })),
        )
    }
}

async fn metrics_endpoint(State(state): State<AppState>) -> impl IntoResponse {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let jobs = state.jobs.list().await;
    let body = state.metrics.render_prometheus(jobs.len(), &state.hardware);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        body,
    )
}

async fn get_hardware(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    Json(serde_json::to_value(&state.hardware).unwrap())
}

async fn list_datasets(State(state): State<AppState>) -> Result<Json<Vec<DatasetProfile>>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let mut profiles = Vec::new();
    for entry in std::fs::read_dir(state.datasets_dir()).map_err(DropForgeError::from)? {
        let entry = entry.map_err(DropForgeError::from)?;
        let path = entry.path();
        if path.is_file() {
            if let Ok((prof, _)) = profile_dataset_file(&path) {
                profiles.push(prof);
            }
        }
    }
    profiles.sort_by(|a, b| a.filename.cmp(&b.filename));
    Ok(Json(profiles))
}

async fn upload_dataset(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<DatasetProfile>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| DropForgeError::InvalidInput(format!("Multipart error: {e}")))?
    {
        let raw_name = field
            .file_name()
            .map(|s| s.to_string())
            .unwrap_or_else(|| "uploaded.txt".to_string());
        let safe_name = sanitize_artifact_name(&raw_name)?;
        let data = field
            .bytes()
            .await
            .map_err(|e| DropForgeError::InvalidInput(format!("Failed reading upload: {e}")))?;
        if data.is_empty() {
            return Err(DropForgeError::InvalidInput("Uploaded dataset is empty".into()).into());
        }
        let dest = safe_join(&state.datasets_dir(), &safe_name)?;
        std::fs::write(&dest, &data).map_err(DropForgeError::from)?;
        let (profile, _) = profile_dataset_file(&dest)?;
        state.metrics.datasets_uploaded_total.fetch_add(1, Ordering::Relaxed);
        return Ok(Json(profile));
    }
    Err(DropForgeError::InvalidInput("No file field provided in multipart body".into()).into())
}

#[derive(Debug, Deserialize)]
pub struct TrainTokenizerReq {
    pub name: Option<String>,
    pub algorithm: Option<TokenizerAlgorithm>,
    pub vocab_size: Option<usize>,
    pub min_frequency: Option<usize>,
    pub pre_tokenizer: Option<PreTokenizerMode>,
    pub normalization: Option<NormalizationMode>,
    pub special_tokens: Option<Vec<String>>,
    pub chat_template: Option<String>,
    pub dataset_name: Option<String>,
    pub inline_corpus: Option<Vec<String>>,
}

async fn list_tokenizers(State(state): State<AppState>) -> Result<Json<Vec<serde_json::Value>>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let mut items = Vec::new();
    for entry in std::fs::read_dir(state.tokenizers_dir()).map_err(DropForgeError::from)? {
        let path = entry.map_err(DropForgeError::from)?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(tok) = serde_json::from_str::<TokenizerArtifact>(&raw) {
                    items.push(serde_json::json!({
                        "name": tok.config.name,
                        "algorithm": tok.config.algorithm,
                        "diagnostics": tok.diagnostics,
                        "special_tokens": tok.config.special_tokens,
                    }));
                }
            }
        }
    }
    Ok(Json(items))
}

async fn train_tokenizer(
    State(state): State<AppState>,
    Json(req): Json<TrainTokenizerReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let defaults = TokenizerTrainConfig::default();
    let raw_name = req.name.unwrap_or_else(|| defaults.name.clone());
    let safe_name = sanitize_artifact_name(&raw_name)?;

    let mut corpus = req.inline_corpus.unwrap_or_default();
    if let Some(ds_name) = req.dataset_name {
        let ds_path = safe_join(&state.datasets_dir(), &ds_name)?;
        let (_, texts) = profile_dataset_file(&ds_path)?;
        corpus.extend(texts);
    }

    let cfg = TokenizerTrainConfig {
        name: safe_name.clone(),
        algorithm: req.algorithm.unwrap_or(defaults.algorithm),
        vocab_size: req.vocab_size.unwrap_or(320),
        min_frequency: req.min_frequency.unwrap_or(1),
        pre_tokenizer: req.pre_tokenizer.unwrap_or(defaults.pre_tokenizer),
        normalization: req.normalization.unwrap_or(defaults.normalization),
        special_tokens: req.special_tokens.unwrap_or(defaults.special_tokens),
        chat_template: req.chat_template.or(defaults.chat_template),
    };

    let artifact = TokenizerArtifact::train(cfg, &corpus)?;
    let out_path = safe_join(&state.tokenizers_dir(), &format!("{safe_name}.json"))?;
    std::fs::write(&out_path, serde_json::to_vec_pretty(&artifact).map_err(DropForgeError::from)?)
        .map_err(DropForgeError::from)?;
    state.metrics.tokenizers_trained_total.fetch_add(1, Ordering::Relaxed);

    Ok(Json(serde_json::json!({
        "name": artifact.config.name,
        "algorithm": artifact.config.algorithm,
        "diagnostics": artifact.diagnostics,
        "vocab_preview": artifact.id_to_token.iter().take(24).collect::<Vec<_>>(),
    })))
}

#[derive(Debug, Deserialize)]
pub struct InspectTokenizerReq {
    pub tokenizer_name: String,
    pub text: String,
}

async fn inspect_tokenizer(
    State(state): State<AppState>,
    Json(req): Json<InspectTokenizerReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let safe_name = sanitize_artifact_name(&req.tokenizer_name)?;
    let path = safe_join(&state.tokenizers_dir(), &format!("{safe_name}.json"))?;
    if !path.exists() {
        return Err(DropForgeError::NotFound(format!("Tokenizer '{safe_name}' not found")).into());
    }
    let artifact: TokenizerArtifact =
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(DropForgeError::from)?)
            .map_err(DropForgeError::from)?;
    let pieces = artifact.encode_detailed(&req.text);
    let ids: Vec<u32> = pieces.iter().map(|p| p.id).collect();
    let decoded = artifact.decode(&ids);

    Ok(Json(serde_json::json!({
        "tokenizer": safe_name,
        "token_count": pieces.len(),
        "char_count": req.text.chars().count(),
        "byte_count": req.text.len(),
        "roundtrip_exact": decoded == req.text,
        "decoded": decoded,
        "pieces": pieces,
    })))
}

async fn export_hf_tokenizer(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let safe_name = sanitize_artifact_name(&name)?;
    let path = safe_join(&state.tokenizers_dir(), &format!("{safe_name}.json"))?;
    if !path.exists() {
        return Err(DropForgeError::NotFound(format!("Tokenizer '{safe_name}' not found")).into());
    }
    let artifact: TokenizerArtifact =
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(DropForgeError::from)?)
            .map_err(DropForgeError::from)?;
    Ok(Json(artifact.to_huggingface_json()))
}

async fn list_blueprint_presets(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    Json(serde_json::json!({
        "presets": [
            ModelBlueprint::preset("nano-gpt", 320),
            ModelBlueprint::preset("llama-gqa", 320),
            ModelBlueprint::preset("moe-mini", 320),
        ]
    }))
}

async fn validate_blueprint(
    State(state): State<AppState>,
    Json(bp): Json<ModelBlueprint>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let order = bp.validate()?;
    let params = bp.parameter_count();
    Ok(Json(serde_json::json!({
        "valid": true,
        "execution_order": order,
        "parameter_count": params,
    })))
}

#[derive(Debug, Deserialize)]
pub struct PlanBlueprintReq {
    pub blueprint: ModelBlueprint,
    pub mode: TrainingMode,
    pub dataset_records: Option<usize>,
    pub max_steps: Option<usize>,
}

async fn plan_blueprint(
    State(state): State<AppState>,
    Json(req): Json<PlanBlueprintReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let plan = solve_auto_train_plan(
        &req.blueprint,
        &state.hardware,
        req.mode,
        req.dataset_records.unwrap_or(24),
        req.max_steps,
    )?;
    Ok(Json(serde_json::to_value(plan).map_err(DropForgeError::from)?))
}

#[derive(Debug, Deserialize)]
pub struct StartTrainReq {
    pub model_name: String,
    pub dataset_name: String,
    pub tokenizer_name: String,
    pub mode: TrainingMode,
    pub blueprint: Option<ModelBlueprint>,
    pub preset: Option<String>,
    pub base_model_name: Option<String>,
    pub max_steps: Option<usize>,
}

async fn start_training(
    State(state): State<AppState>,
    Json(req): Json<StartTrainReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let model_name = sanitize_artifact_name(&req.model_name)?;
    let ds_path = safe_join(&state.datasets_dir(), &req.dataset_name)?;
    let (ds_prof, texts) = profile_dataset_file(&ds_path)?;
    if texts.is_empty() {
        return Err(DropForgeError::InvalidInput("Dataset contains zero valid training records".into()).into());
    }

    let tok_name = sanitize_artifact_name(&req.tokenizer_name)?;
    let tok_path = safe_join(&state.tokenizers_dir(), &format!("{tok_name}.json"))?;
    if !tok_path.exists() {
        return Err(DropForgeError::NotFound(format!("Tokenizer '{tok_name}' not found")).into());
    }
    let tok: TokenizerArtifact =
        serde_json::from_str(&std::fs::read_to_string(&tok_path).map_err(DropForgeError::from)?)
            .map_err(DropForgeError::from)?;

    let mut bp = match req.blueprint {
        Some(mut b) => {
            b.vocab_size = tok.id_to_token.len();
            b
        }
        None => ModelBlueprint::preset(
            req.preset.as_deref().unwrap_or("llama-gqa"),
            tok.id_to_token.len(),
        ),
    };
    bp.name = model_name.clone();

    let plan = solve_auto_train_plan(
        &bp,
        &state.hardware,
        req.mode,
        ds_prof.valid_records,
        Some(req.max_steps.unwrap_or(25).clamp(5, 300)),
    )?;

    let mut encoded: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
    let bos = tok.bos_id();
    let eos = tok.eos_id();
    for t in &texts {
        let mut seq = Vec::with_capacity(t.len() + 2);
        seq.push(bos);
        seq.extend(tok.encode(t));
        seq.push(eos);
        encoded.push(seq);
    }

    let split = ((encoded.len() * 4) / 5).max(1).min(encoded.len());
    let train_seqs = encoded[..split].to_vec();
    let val_seqs = if split < encoded.len() {
        encoded[split..].to_vec()
    } else {
        encoded[..1].to_vec()
    };

    let base_ckpt = if let Some(base) = req.base_model_name {
        let safe_base = sanitize_artifact_name(&base)?;
        let p = safe_join(&state.models_dir(), &safe_base)?.join("model.safetensors");
        if !p.exists() {
            return Err(DropForgeError::NotFound(format!("Base model '{safe_base}' checkpoint not found")).into());
        }
        Some(p.display().to_string())
    } else {
        None
    };

    let job_id = format!("job-{}", &Uuid::new_v4().to_string()[..8]);
    let output_dir = safe_join(&state.models_dir(), &model_name)?;
    std::fs::create_dir_all(&output_dir).map_err(DropForgeError::from)?;
    // Save tokenizer snapshot alongside model for self-contained inference
    std::fs::write(
        output_dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok).map_err(DropForgeError::from)?,
    )
    .map_err(DropForgeError::from)?;

    let payload = serde_json::json!({
        "cmd": "train",
        "job_id": job_id,
        "blueprint": bp,
        "plan": plan,
        "train_sequences": train_seqs,
        "val_sequences": val_seqs,
        "tokenizer_vocab": tok.id_to_token,
        "output_dir": output_dir.display().to_string(),
        "base_checkpoint_path": base_ckpt,
        "pad_id": tok.pad_id(),
        "bos_id": bos,
        "eos_id": eos,
    });

    state.jobs.create_job(&job_id, "train").await;
    state.metrics.train_jobs_started_total.fetch_add(1, Ordering::Relaxed);

    let state_bg = state.clone();
    let jid_bg = job_id.clone();
    tokio::spawn(async move {
        state_bg.jobs.set_running(&jid_bg).await;
        let jobs_ref = state_bg.jobs.clone();
        let jid_evt = jid_bg.clone();
        let handle = tokio::runtime::Handle::current();
        let res = run_python_worker(
            &state_bg.workspace_dir,
            &state_bg.runs_dir(),
            &jid_bg,
            payload,
            move |evt| {
                let jr = jobs_ref.clone();
                let je = jid_evt.clone();
                handle.spawn(async move {
                    jr.push_event(&je, evt).await;
                });
            },
        )
        .await;

        match res {
            Ok(out) => {
                state_bg.metrics.train_jobs_completed_total.fetch_add(1, Ordering::Relaxed);
                state_bg.jobs.complete_job(&jid_bg, out).await;
            }
            Err(e) => {
                state_bg.jobs.fail_job(&jid_bg, e.to_string()).await;
            }
        }
    });

    Ok(Json(serde_json::json!({
        "job_id": job_id,
        "model_name": model_name,
        "status": "queued",
        "auto_plan": plan,
    })))
}

async fn list_models(State(state): State<AppState>) -> Result<Json<Vec<serde_json::Value>>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let mut models = Vec::new();
    for entry in std::fs::read_dir(state.models_dir()).map_err(DropForgeError::from)? {
        let dir = entry.map_err(DropForgeError::from)?.path();
        if !dir.is_dir() {
            continue;
        }
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        let has_st = dir.join("model.safetensors").exists();
        let has_gguf = dir.join("model.gguf").exists();
        let has_lora = dir.join("lora_adapter").join("adapter_model.safetensors").exists();
        let config = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        models.push(serde_json::json!({
            "name": name,
            "has_safetensors": has_st,
            "has_gguf": has_gguf,
            "has_lora_adapter": has_lora,
            "config": config,
        }));
    }
    models.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Ok(Json(models))
}

#[derive(Debug, Deserialize)]
pub struct InferReq {
    pub model_name: String,
    pub prompt: String,
    pub max_new_tokens: Option<usize>,
    pub temperature: Option<f64>,
}

async fn infer_model(
    State(state): State<AppState>,
    Json(req): Json<InferReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    state.metrics.inference_calls_total.fetch_add(1, Ordering::Relaxed);
    let model_name = sanitize_artifact_name(&req.model_name)?;
    let model_dir = safe_join(&state.models_dir(), &model_name)?;
    if !model_dir.join("model.safetensors").exists() {
        return Err(DropForgeError::NotFound(format!("Trained model '{model_name}' not found")).into());
    }
    let tok_raw = std::fs::read_to_string(model_dir.join("tokenizer.json"))
        .map_err(|_| DropForgeError::NotFound("Model tokenizer.json missing".into()))?;
    let tok: TokenizerArtifact = serde_json::from_str(&tok_raw).map_err(DropForgeError::from)?;

    let mut prompt_ids = vec![tok.bos_id()];
    prompt_ids.extend(tok.encode(&req.prompt));

    let call_id = format!("infer-{}", &Uuid::new_v4().to_string()[..8]);
    let payload = serde_json::json!({
        "cmd": "infer",
        "model_dir": model_dir.display().to_string(),
        "prompt_ids": prompt_ids,
        "max_new_tokens": req.max_new_tokens.unwrap_or(24).clamp(1, 128),
        "temperature": req.temperature.unwrap_or(0.6),
        "eos_id": tok.eos_id(),
    });

    let res = run_python_worker(
        &state.workspace_dir,
        &state.runs_dir(),
        &call_id,
        payload,
        |_| {},
    )
    .await?;

    let gen_ids: Vec<u32> = res
        .get("generated_ids")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
        .unwrap_or_default();
    let completion = tok.decode(&gen_ids);

    Ok(Json(serde_json::json!({
        "model": model_name,
        "prompt": req.prompt,
        "generated_ids": gen_ids,
        "completion": completion,
    })))
}

#[derive(Debug, Deserialize)]
pub struct DagReq {
    pub pipeline: serde_json::Value,
    pub initial_input: Option<serde_json::Value>,
}

async fn orchestrate_dag(
    State(state): State<AppState>,
    Json(req): Json<DagReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    state.metrics.dag_runs_total.fetch_add(1, Ordering::Relaxed);
    let run_id = format!("dag-{}", &Uuid::new_v4().to_string()[..8]);
    let payload = serde_json::json!({
        "cmd": "orchestrate_dag",
        "workspace_dir": state.workspace_dir.display().to_string(),
        "pipeline": req.pipeline,
        "initial_input": req.initial_input.unwrap_or_else(|| serde_json::json!({})),
    });

    let out = run_python_worker(
        &state.workspace_dir,
        &state.runs_dir(),
        &run_id,
        payload,
        |_| {},
    )
    .await
    .map_err(|e| DropForgeError::InvalidInput(e.to_string()))?;
    Ok(Json(out))
}

#[derive(Debug, Deserialize)]
pub struct AgentReq {
    pub goal: String,
    pub mode: Option<String>,
    pub max_steps: Option<usize>,
    pub allowed_tools: Option<Vec<String>>,
    pub require_human_approval: Option<bool>,
}

async fn orchestrate_agent(
    State(state): State<AppState>,
    Json(req): Json<AgentReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    state.metrics.agent_runs_total.fetch_add(1, Ordering::Relaxed);
    let run_id = format!("agent-{}", &Uuid::new_v4().to_string()[..8]);
    let payload = serde_json::json!({
        "cmd": "orchestrate_agent",
        "workspace_dir": state.workspace_dir.display().to_string(),
        "goal": req.goal,
        "mode": req.mode.unwrap_or_else(|| "react".to_string()),
        "max_steps": req.max_steps.unwrap_or(8),
        "allowed_tools": req.allowed_tools,
        "require_human_approval": req.require_human_approval.unwrap_or(false),
    });

    let out = run_python_worker(
        &state.workspace_dir,
        &state.runs_dir(),
        &run_id,
        payload,
        |_| {},
    )
    .await?;
    Ok(Json(out))
}

async fn list_jobs(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let jobs = state.jobs.list().await;
    Json(serde_json::to_value(jobs).unwrap())
}

async fn get_job(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.metrics.http_requests_total.fetch_add(1, Ordering::Relaxed);
    let job = state
        .jobs
        .get(&id)
        .await
        .ok_or_else(|| DropForgeError::NotFound(format!("Job '{id}' not found")))?;
    Ok(Json(serde_json::to_value(job).map_err(DropForgeError::from)?))
}

async fn stream_job_events(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>, ApiError> {
    let rx = state
        .jobs
        .subscribe(&id)
        .await
        .ok_or_else(|| DropForgeError::NotFound(format!("Job '{id}' not found")))?;

    let stream = BroadcastStream::new(rx).filter_map(|msg| match msg {
        Ok(val) => Some(Ok(Event::default().data(val.to_string()))),
        Err(_) => None,
    });

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}
