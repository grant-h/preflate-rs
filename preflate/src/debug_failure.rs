/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

//! Capture and offline replay of token-prediction failures.
//!
//! Some rare deflate streams make the token predictor unable to re-find a match that the original
//! compressor emitted (see [`crate::token_predictor`]). Those failures can occur gigabytes and many
//! minutes into a stream, and a deflate stream cannot be resumed from the middle without the full
//! preceding state — so they are effectively impossible to reproduce by slicing the input.
//!
//! Instead, when the environment variable `PREFLATE_DUMP_ON_FAILURE` names a path, the predictor
//! serializes a small, self-contained *reproduction bundle* at the exact point of failure: the
//! predictor parameters, an exact snapshot of the match-finder hash chains, the surrounding
//! plaintext window, the current position, and the target token it failed to predict. The run still
//! fails (the error stays fatal) but the bundle can be replayed instantly with
//! [`replay_failure_bundle`], reproducing the identical `NoMoreMatchesFound` without re-running the
//! multi-minute decompression.

use std::path::Path;

use bitcode::{Decode, Encode};

use crate::{
    deflate::{deflate_constants::MAX_MATCH, deflate_token::DeflateTokenReference},
    estimator::preflate_parameter_estimator::TokenPredictorParameters,
    hash_chain::HashChainState,
    hash_chain_holder::{HashChainHolder, MatchResult, new_hash_chain_holder},
    preflate_error::{ExitCode, PreflateError, Result},
    preflate_input::{PlainText, PreflateInput},
};

/// Environment variable that, when set to a file path, makes the predictor write a reproduction
/// bundle there the first time a prediction fails.
pub const DUMP_ENV: &str = "PREFLATE_DUMP_ON_FAILURE";

/// How many bytes of plaintext history to capture before the failure position. Must be at least the
/// window size (32 KiB) so every candidate match distance is covered; 64 KiB gives comfortable slack.
const WINDOW_BEFORE: usize = 1 << 16;

/// How many bytes at/after the failure position to capture (>= `MAX_MATCH`).
const WINDOW_AFTER: usize = 512;

/// A self-contained snapshot of the predictor at the moment a match could not be re-found.
#[derive(Encode, Decode, Clone, Debug)]
struct PredictionFailureBundle {
    params: TokenPredictorParameters,
    hash_state: HashChainState,
    /// Absolute stream position (as reported by [`PreflateInput::pos`]) of the failing token.
    abs_pos: u32,
    /// Plaintext bytes surrounding the failure: `pos_in_window` bytes of history then the rest.
    window: Vec<u8>,
    pos_in_window: u32,
    /// The reference token the original stream used that the predictor could not reproduce (len 0
    /// means the caller had no specific target).
    target_len: u32,
    target_dist: u32,
}

/// If `PREFLATE_DUMP_ON_FAILURE` is set, write a reproduction bundle for a failing prediction. Never
/// panics and never changes control flow; any error is reported to stderr and otherwise ignored so
/// the original (fatal) failure propagates unchanged.
pub(crate) fn maybe_dump_prediction_failure(
    params: &TokenPredictorParameters,
    state: &dyn HashChainHolder,
    input: &PreflateInput,
    target: Option<DeflateTokenReference>,
) {
    let path = match std::env::var_os(DUMP_ENV) {
        Some(p) if !p.is_empty() => p,
        _ => return,
    };

    match dump_prediction_failure(Path::new(&path), params, state, input, target) {
        Ok(bytes) => eprintln!(
            "preflate: wrote prediction-failure reproduction bundle ({bytes} bytes) to {} \
             (replay with: cargo run --release --example replay_failure -- <path>)",
            Path::new(&path).display(),
        ),
        Err(e) => eprintln!(
            "preflate: could not write failure bundle to {}: {e}",
            Path::new(&path).display()
        ),
    }
}

/// Build a reproduction bundle from the current predictor state and write it to `path`, returning the
/// number of bytes written. Separated from the env-var check so it can be tested directly.
fn dump_prediction_failure(
    path: &Path,
    params: &TokenPredictorParameters,
    state: &dyn HashChainHolder,
    input: &PreflateInput,
    target: Option<DeflateTokenReference>,
) -> Result<usize> {
    let (window, pos_in_window) = input.debug_window(WINDOW_BEFORE, WINDOW_AFTER);

    let bundle = PredictionFailureBundle {
        params: *params,
        hash_state: state.snapshot(),
        abs_pos: input.pos(),
        window,
        pos_in_window: pos_in_window as u32,
        target_len: target.map_or(0, |t| t.len()),
        target_dist: target.map_or(0, |t| t.dist()),
    };

    let encoded = bitcode::encode(&bundle);
    std::fs::write(path, &encoded)?;
    Ok(encoded.len())
}

/// The result of replaying a reproduction bundle offline.
#[derive(Debug, Clone)]
pub struct ReplayReport {
    /// Absolute stream position of the failure.
    pub abs_pos: u32,
    /// Target reference the original stream used (len, dist).
    pub target_len: u32,
    pub target_dist: u32,
    /// Longest match actually present in the plaintext at `target_dist` (confirms the target is a
    /// real match the predictor *should* have been able to find).
    pub physical_match_len: u32,
    /// Whether `target_dist` appears among the hash-chain candidates at all.
    pub target_dist_in_chain: bool,
    /// `match_token_0` result using the configured `max_chain` (formatted).
    pub match_default: String,
    /// `match_token_0` result using a deep chain (4096), matching the predictor's second attempt.
    pub match_deep: String,
    /// True if neither attempt yielded a usable (len >= 3) match — i.e. the failure reproduced.
    pub reproduced: bool,
    /// The first candidate distances walked from the hash chain at the failure position.
    pub chain_dists: Vec<u32>,
    /// Number of plaintext bytes captured before the failure position (dictionary + in-chunk history
    /// available to the match finder).
    pub history_before: u32,
    /// Number of plaintext bytes captured at/after the failure position (available match lookahead).
    pub lookahead_after: u32,
    /// `total_shift` of the restored hash chain.
    pub total_shift: i32,
    /// Debug formatting of the predictor parameters.
    pub params: String,
}

/// Load a reproduction bundle written via `PREFLATE_DUMP_ON_FAILURE` and re-run the exact match
/// search that failed, reproducing it instantly and returning what was observed.
pub fn replay_failure_bundle(path: &Path) -> Result<ReplayReport> {
    let bytes = std::fs::read(path)?;
    let bundle: PredictionFailureBundle = bitcode::decode(&bytes).map_err(|e| {
        PreflateError::new(
            ExitCode::InvalidParameter,
            format!("could not decode failure bundle {}: {e}", path.display()),
        )
    })?;

    let plain = PlainText::from_debug_window(
        bundle.window.clone(),
        bundle.pos_in_window as usize,
        bundle.abs_pos,
    );
    let input = PreflateInput::new(&plain);

    let mut holder = new_hash_chain_holder(&bundle.params);
    holder.restore(&bundle.hash_state);

    let r_default = holder.match_token_0(0, bundle.params.max_chain, &input);
    let r_deep = holder.match_token_0(0, 4096, &input);
    let chain_dists = holder.debug_chain_dists(&input, 512);

    let physical_match_len = physical_match_len(
        &bundle.window,
        bundle.pos_in_window as usize,
        bundle.target_dist,
    );

    Ok(ReplayReport {
        abs_pos: bundle.abs_pos,
        target_len: bundle.target_len,
        target_dist: bundle.target_dist,
        physical_match_len,
        target_dist_in_chain: chain_dists.contains(&bundle.target_dist),
        reproduced: !is_usable(&r_default) && !is_usable(&r_deep),
        match_default: format!("{r_default:?}"),
        match_deep: format!("{r_deep:?}"),
        history_before: bundle.pos_in_window,
        lookahead_after: (bundle.window.len() as u32).saturating_sub(bundle.pos_in_window),
        total_shift: bundle.hash_state.total_shift,
        params: format!("{:?}", bundle.params),
        chain_dists,
    })
}

fn is_usable(r: &MatchResult) -> bool {
    matches!(r, MatchResult::Success(m) if m.len() >= 3)
}

/// Length of the byte match at `dist` starting at `pos` within `window` (up to `MAX_MATCH`).
fn physical_match_len(window: &[u8], pos: usize, dist: u32) -> u32 {
    let dist = dist as usize;
    if dist == 0 || dist > pos {
        return 0;
    }
    let max = std::cmp::min(window.len() - pos, MAX_MATCH as usize);
    let mut len = 0usize;
    while len < max && window[pos + len] == window[pos - dist + len] {
        len += 1;
    }
    len as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimator::add_policy_estimator::DictionaryAddPolicy;
    use crate::estimator::preflate_parameter_estimator::{BlockTypeStrategy, PreflateStrategy};
    use crate::estimator::preflate_parse_config::MatchingType;
    use crate::hash_algorithm::HashAlgorithm;

    fn zlib_default_params() -> TokenPredictorParameters {
        TokenPredictorParameters {
            matches_to_start_detected: false,
            very_far_matches_detected: false,
            window_bits: 15,
            strategy: PreflateStrategy::Default,
            nice_length: 258,
            add_policy: DictionaryAddPolicy::AddAll,
            max_token_count: 16383,
            zlib_compatible: true,
            max_dist_3_matches: 8192,
            matching_type: MatchingType::Greedy,
            max_chain: 4096,
            min_len: 3,
            hash_algorithm: HashAlgorithm::Zlib {
                hash_mask: 32767,
                hash_shift: 5,
            },
            block_type_strategy: BlockTypeStrategy::Dynamic,
        }
    }

    /// Build a plaintext with a guaranteed backward match, drive a live match finder up to a
    /// position, then confirm that a snapshot + window captured there reconstructs a match finder
    /// that returns the *identical* `match_token_0` result. This is the fidelity guarantee that a
    /// real captured failure bundle will reproduce the real failure.
    #[test]
    fn snapshot_window_reproduces_match() {
        // pseudo-random bytes so most positions are distinct, then a verbatim repeat of an earlier
        // run so there is a real, findable match near the matching position.
        let mut data: Vec<u8> = (0..4000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let repeat = data[500..700].to_vec();
        data.extend_from_slice(&repeat);

        let params = zlib_default_params();

        // matching position: start of the appended repeat (leaves lookahead after it).
        let k = 4000usize;

        let plain = PlainText::new_with_data(data.clone());
        let mut input = PreflateInput::new(&plain);
        let mut holder = new_hash_chain_holder(&params);
        for _ in 0..k {
            holder.update_hash(1, &input);
            input.advance(1);
        }
        assert_eq!(input.pos(), k as u32);

        let live = holder.match_token_0(0, params.max_chain, &input);
        assert!(
            matches!(live, MatchResult::Success(m) if m.len() >= 3),
            "test setup should yield a live match, got {live:?}"
        );

        // capture exactly as maybe_dump_prediction_failure would.
        let (window, pos_in_window) = input.debug_window(WINDOW_BEFORE, WINDOW_AFTER);
        let snap = holder.snapshot();
        let abs_pos = input.pos();

        // reconstruct and replay.
        let plain2 = PlainText::from_debug_window(window, pos_in_window, abs_pos);
        let input2 = PreflateInput::new(&plain2);
        let mut holder2 = new_hash_chain_holder(&params);
        holder2.restore(&snap);
        let replayed = holder2.match_token_0(0, params.max_chain, &input2);

        assert_eq!(
            format!("{live:?}"),
            format!("{replayed:?}"),
            "replayed match differs from live match"
        );
    }

    /// Regression for the >4 GB position-wrap bug: past 4 GB uncompressed the absolute position wraps
    /// to a tiny value, and the match finder used to clamp the allowed distance to `pos()-1` and
    /// reject legitimate matches into the still-present dictionary. Reconstruct exactly that state (a
    /// small wrapped `pos()` with a full history behind it) and confirm a `dist 28` match is found.
    #[test]
    fn finds_dictionary_match_when_absolute_position_wrapped() {
        let params = zlib_default_params();

        // Bytes whose earliest natural 3-byte repeat is 256 away, then a verbatim match planted at
        // exactly dist 28 so the nearest findable match has a distance larger than the wrapped pos.
        let mut data: Vec<u8> = (0..6000u32).map(|i| i.wrapping_mul(7) as u8).collect();
        let p = 5000usize;
        let dist = 28usize;
        for k in 0..8 {
            data[p + k] = data[p - dist + k];
        }

        let plain = PlainText::new_with_data(data.clone());
        let mut input = PreflateInput::new(&plain);
        let mut holder = new_hash_chain_holder(&params);
        for _ in 0..p {
            holder.update_hash(1, &input);
            input.advance(1);
        }
        // internal chain index of the current position (position - total_shift).
        let internal_ref = input.pos() as i64 - holder.snapshot().total_shift as i64;

        // Rebase total_shift so the identical chain is addressed from a tiny wrapped position.
        let (window, pos_in_window) = input.debug_window(WINDOW_BEFORE, WINDOW_AFTER);
        let mut snap = holder.snapshot();
        let wrapped_pos = 13u32;
        snap.total_shift = (i64::from(wrapped_pos) - internal_ref) as i32;

        let plain2 = PlainText::from_debug_window(window, pos_in_window, wrapped_pos);
        let input2 = PreflateInput::new(&plain2);
        let mut holder2 = new_hash_chain_holder(&params);
        holder2.restore(&snap);

        assert_eq!(input2.pos(), wrapped_pos, "test should model a wrapped position");
        assert!(input2.bytes_before() as usize >= dist, "history must precede the position");

        match holder2.match_token_0(0, params.max_chain, &input2) {
            MatchResult::Success(m) => {
                assert!(m.len() >= 3, "match too short: {m:?}");
                assert!(
                    m.dist() > input2.pos(),
                    "match dist {} must exceed wrapped pos {} (the exact case the bug rejected)",
                    m.dist(),
                    input2.pos()
                );
            }
            other => panic!("expected a dictionary match despite wrapped position, got {other:?}"),
        }
    }

    /// End-to-end bundle: encode/decode through the on-disk format and confirm the replay reproduces
    /// the same match result (here a real match; the failure path uses the identical machinery).
    #[test]
    fn bundle_roundtrip_via_replay() {
        let mut data: Vec<u8> = (0..3000u32).map(|i| (i.wrapping_mul(40503) >> 7) as u8).collect();
        let repeat = data[300..520].to_vec();
        data.extend_from_slice(&repeat);
        let params = zlib_default_params();
        let k = 3000usize;

        let plain = PlainText::new_with_data(data.clone());
        let mut input = PreflateInput::new(&plain);
        let mut holder = new_hash_chain_holder(&params);
        for _ in 0..k {
            holder.update_hash(1, &input);
            input.advance(1);
        }
        let live = holder.match_token_0(0, params.max_chain, &input);
        let live_ref = match live {
            MatchResult::Success(m) => m,
            other => panic!("expected a live match, got {other:?}"),
        };

        // exercise the real capture+write path used on a live failure.
        let dir = std::env::temp_dir();
        let path = dir.join(format!("preflate_test_bundle_{}.bin", std::process::id()));
        dump_prediction_failure(&path, &params, holder.as_ref(), &input, Some(live_ref)).unwrap();

        let report = replay_failure_bundle(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(report.target_dist, live_ref.dist());
        assert!(report.target_dist_in_chain, "target dist should be in the chain");
        assert_eq!(report.physical_match_len, live_ref.len());
        // a real match reproduces as a found match (not the failure), so `reproduced` is false here.
        assert!(!report.reproduced);
        assert_eq!(report.match_default, format!("{live:?}"));
    }
}
