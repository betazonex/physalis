//! Command-line entry point for Physalis.

use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Physalis OpenPBR material lab and CPU path tracer")]
struct Cli {}

fn main() {
    Cli::parse();
}
