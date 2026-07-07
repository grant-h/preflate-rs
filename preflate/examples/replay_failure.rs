//! Replay a prediction-failure reproduction bundle captured via `PREFLATE_DUMP_ON_FAILURE`.
//!
//!   cargo run --release --example replay_failure -- <bundle-file>
//!
//! Reconstructs the exact predictor state at the point of failure and re-runs the match search,
//! reproducing the original `NoMoreMatchesFound` instantly (no multi-minute re-decompression) and
//! printing why the expected match was not found.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let path = match std::env::args().nth(1) {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!("usage: replay_failure <bundle-file>");
            return ExitCode::FAILURE;
        }
    };

    let report = match preflate_rs::replay_failure_bundle(&path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!("prediction-failure replay for {}", path.display());
    println!("  uncompressed offset : {}", report.abs_pos);
    println!(
        "  history / lookahead : {} bytes before, {} after",
        report.history_before, report.lookahead_after
    );
    println!("  total_shift         : {}", report.total_shift);
    println!("  params              : {}", report.params);
    println!(
        "  target token        : len {} dist {}",
        report.target_len, report.target_dist
    );
    println!(
        "  physical match len  : {} (bytes that actually match at dist {})",
        report.physical_match_len, report.target_dist
    );
    println!(
        "  target dist in chain: {}",
        report.target_dist_in_chain
    );
    println!("  match (max_chain)   : {}", report.match_default);
    println!("  match (chain=4096)  : {}", report.match_deep);
    println!(
        "  failure reproduced  : {}",
        if report.reproduced { "YES" } else { "no" }
    );

    let shown = report.chain_dists.len().min(32);
    println!(
        "  chain candidates    : {} total, first {}: {:?}",
        report.chain_dists.len(),
        shown,
        &report.chain_dists[..shown]
    );

    if report.reproduced {
        ExitCode::SUCCESS
    } else {
        eprintln!("warning: the failure did NOT reproduce (a match was found on replay)");
        ExitCode::FAILURE
    }
}
