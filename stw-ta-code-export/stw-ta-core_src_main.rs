use stw_ta_core::{Config, MainThought, UserInput};
use std::path::Path;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    
    println!("========================================");
    println!("STW-TA: Spatio-temporal Weighted Thought Architecture");
    println!("Version: {}", stw_ta_core::VERSION);
    println!("========================================\n");
    
    let config = Config::default();
    
    println!("Initializing Main Thought...");
    let main_thought = MainThought::new(config);
    main_thought.initialize().await?;
    println!("Main Thought initialized successfully.\n");
    
    println!("Processing text input...");
    let result = main_thought.process_input(UserInput::text("Hello, this is a test message.")).await?;
    println!("Response: {}\n", result.response);
    
    println!("Processing command...");
    let stats_result = main_thought.process_input(UserInput::command("/stats")).await?;
    println!("Stats: {}\n", stats_result.response);
    
    println!("Generating 3D from text...");
    let scene = main_thought.generate_3d_from_text("red cube green sphere blue cylinder").await?;
    println!("Generated 3D scene with {} primitives\n", scene.primitives.len());
    
    let stats = main_thought.get_stats().await;
    println!("Final System Stats:");
    println!("  Memory: {} total entries", stats.memory.total_entries);
    println!("  Thoughts: {} total units", stats.thoughts.total_count);
    println!("  Scheduler: {} pending, {} running", 
        stats.scheduler.pending_tasks, 
        stats.scheduler.running_tasks
    );
    
    main_thought.shutdown().await?;
    println!("\nShutdown complete.");
    
    Ok(())
}
