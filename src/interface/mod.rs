// The command-line interface: `aegisthus --prompt "..." --length 100`

pub mod cli;
pub mod story;

use clap::Parser;

pub fn run() -> anyhow::Result<()> {
    story::run(cli::Cli::parse())
}