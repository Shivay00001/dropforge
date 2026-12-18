use dropforge_server::eval::run_e2e_eval;

#[tokio::test]
async fn full_end_to_end_system_passes() {
    run_e2e_eval(None)
        .await
        .expect("Full DropForge end-to-end verification suite failed");
}
