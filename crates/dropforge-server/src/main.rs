use clap::{Parser, Subcommand};
use dropforge_core::{
    dataset::profile_dataset_file,
    hardware::HardwareProfile,
    tokenizer::{TokenizerAlgorithm, TokenizerArtifact, TokenizerTrainConfig},
};
use dropforge_server::{eval::run_e2e_eval, routes::build_router, state::AppState};
use std::net::SocketAddr;
use std::path::PathBuf;
use tokio::net::TcpListener;

#[derive(Parser)]
#[command(
    name = "dropforge",
    version,
    about = "DropForge: Zero-Config Drag-and-Drop Model Builder, Tokenizer Architect, Fine-Tuning & Agentic/Non-Agentic Orchestration Studio"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the DropForge HTTP/SSE server & Drag-and-Drop Web Studio (default)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8090)]
        port: u16,
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
    },
    /// Probe host CPU/SIMD/RAM/GPU hardware profile
    Hardware,
    /// Train a tokenizer directly from a corpus file
    TrainTokenizer {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value = "custom-bpe")]
        name: String,
        #[arg(long, default_value_t = 320)]
        vocab_size: usize,
        #[arg(long, default_value = "tokenizer.json")]
        out: PathBuf,
    },
    /// Run the full live End-to-End & Adversarial Scorecard
    Eval,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "dropforge=info,tower_http=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        None => run_server("127.0.0.1", 8090, PathBuf::from(".")).await,
        Some(Commands::Serve { host, port, workspace }) => {
            run_server(&host, port, workspace).await;
        }
        Some(Commands::Hardware) => {
            let hw = HardwareProfile::probe();
            println!("{}", serde_json::to_string_pretty(&hw).unwrap());
        }
        Some(Commands::TrainTokenizer {
            dataset,
            name,
            vocab_size,
            out,
        }) => {
            let (_, texts) = profile_dataset_file(&dataset).expect("Failed to read dataset");
            let cfg = TokenizerTrainConfig {
                name,
                algorithm: TokenizerAlgorithm::ByteBpe,
                vocab_size,
                min_frequency: 1,
                ..Default::default()
            };
            let tok = TokenizerArtifact::train(cfg, &texts).expect("Tokenizer training failed");
            std::fs::write(&out, serde_json::to_vec_pretty(&tok).unwrap())
                .expect("Failed to write tokenizer");
            println!(
                "Tokenizer saved to {} (vocab={}, fertility={:.2}, roundtrip={})",
                out.display(),
                tok.diagnostics.vocab_size,
                tok.diagnostics.fertility,
                tok.diagnostics.roundtrip_verified
            );
        }
        Some(Commands::Eval) => {
            if let Err(err) = run_e2e_eval(None).await {
                eprintln!("E2E Evaluation failed: {err}");
                std::process::exit(1);
            }
        }
    }
}

async fn run_server(host: &str, port: u16, workspace: PathBuf) {
    let state = AppState::new(&workspace).expect("Failed to initialize DropForge workspace");
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .expect("Invalid bind address");
    let router = build_router(state);
    let listener = TcpListener::bind(addr)
        .await
        .expect("Failed to bind TCP listener");

    println!("DropForge Studio listening on http://{addr}");
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("Server error");
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!("\nShutting down DropForge gracefully...");
}
