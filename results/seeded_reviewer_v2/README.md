# Seed-corrected reviewer experiments — December 2026

## Results at a glance

All local experiments use independent full-match dice seeds and balanced roles. The PPO training episode seeds are below `2^63`; the evaluation batches use explicitly separate seed ranges above that boundary. Existing PPO, MCCFR, classifier, and specialist checkpoints remain preserved. The new generalist is `liars_dice/agents/weights/ppo_seeded_generalist_v2.zip`; the new 23-specialist library and classifier are in `liars_dice/agents/weights/adaptive_seeded_v2/`.

### Fixed-policy benchmark

A 29-agent tournament (including the historical PPO comparator) contains 162,400 games, 400 per unordered pair. The primary population is 28 agents excluding the historical PPO, or 151,200 games. HatAdapter was excluded because its trained memory checkpoint is unavailable.

| Agent | Primary win rate | P0 | P1 |
|---|---:|---:|---:|
| New generalist PPO | 95.63% | 95.93% | 95.33% |
| MCCFR | 90.53% | 91.07% | 89.98% |
| Bayesian | 89.34% | 90.28% | 88.41% |

MCCFR's existing policy dictionary is frozen. Its runtime lookup previously retained stale dice counts between rounds; the corrected implementation uses current public counts. Re-evaluating only MCCFR on the exact earlier 5,600-match generalist test seeds changes the total new PPO win rate to 94.93% and the original PPO to 74.41%. The corrected MCCFR head-to-head results on those seeds are 45.5% and 2.0%, respectively. The primary tournament above uses a separate match seed range.

Files: [primary agent statistics](tournament/primary_agent_summary.csv), [role-conditioned pair table](tournament/primary_role_summary.csv), [full 29-agent win matrix](tournament/win_rate_matrix.csv), [behavior correlations](tournament/primary_behavior_correlation.csv), [corrected earlier generalist test](corrected_generalist_test_comparison.csv). Notebook: `scripts/agents_war_tournament.ipynb`, section 8.

### Closed-set adaptation and selection ablations

The new library fine-tunes a shared generalist initialization against 23 represented reference policies. Selected PPO specialist fine-tuning steps total 1,622,016; attempted steps total 1,744,896. The classifier uses 23,000 independently seeded matches against random and generalist probes. Its held-out validation split is grouped by match, retaining all prefixes of each match in a single partition. Selected validation accuracy is 56.99% (18,668 validation sequences).

| Policy | All 28 reference types | 23 represented types |
|---|---:|---:|
| Adaptive | 96.93% | 96.30% |
| Correct specialist (oracle) | — | 96.57% |
| Generalist | 94.32% | 93.11% |
| Random specialist | 93.61% | 92.28% |
| Bayesian | 88.00% | 85.39% |

Each policy plays 200 matches per opponent on identical test seeds, with an even role split. Oracle and random selection use the same generalist warm-up of two observed opponent actions and expert history synchronization as the adaptive agent. Across all references, the adaptive advantage is +2.61 percentage points over the generalist (paired 95% interval 2.14–3.09) and +3.32 points over random specialist selection (2.80–3.84). Excluding the new generalist opponent type, the adaptive advantage remains +1.15 points over generalist (0.72–1.59) and +1.57 over random (1.13–2.04).

The adaptive agent wins 96.75% as P0 and 97.11% as P1. Its final exact ID accuracy is 50.91% over all reference types, or 61.98% over the represented 23. First correct specialist selection among matches in which it ever occurs averages 3.99 ± 2.58 decisions (median 3). Specific difficult matchups:

| Opponent | Adaptive | Generalist | Random specialist | Oracle |
|---|---:|---:|---:|---:|
| Alternator | 94.0% | 83.5% | 82.5% | 94.0% |
| Bayesian | 70.5% | 68.5% | 64.5% | 74.0% |
| New generalist PPO | 95.5% | 53.5% | 45.0% | 97.5% |
| MCCFR | 59.0% | 45.0% | 41.0% | 57.5% |

Files: [matched aggregates](adaptation/matched_population_summary.csv), [per-opponent rates and intervals](adaptation/core_summary.csv), [paired differences](adaptation/paired_comparisons.csv), [online identification](adaptation/identification_summary.csv), [specialist training](training/specialist_training_summary.csv), [offline classification](training/offline_classifier_by_type.csv), [frozen library manifest](training/library_manifest.json). Notebook: `scripts/analyze_adaptive_agent.ipynb`, section 9.

### Cost of wrong specialist selection

The complete 23 × 23 fixed-specialist matrix contains 105,800 matches, 200 per cell. The diagonal is the matched specialist, and every other entry is a deliberately incorrect specialist after the same warm-up. All 4,600 oracle outcomes and 4,600 randomly chosen outcomes for represented types match their corresponding seed-level matrix trials exactly.

| Equal-weighted across types | Win rate |
|---|---:|
| Correct specialist | 96.57% |
| Mean wrong specialist | 92.12% |
| Worst wrong specialist per type | 84.20% |
| Uniform random specialist (matrix expectation) | 92.32% |

Mean and worst-case penalties relative to the matched specialist are 4.44 and 12.37 percentage points, respectively. The cost is highly heterogeneous. The largest mean penalty is against the new generalist (51.8 points; worst penalty 91.0), followed by MCCFR (14.9), Alternator (11.6), and Bayesian (10.3). Wrong expert selection is often inexpensive for the simpler types, which explains how strong play can coexist with imperfect exact identification.

Files: [cross-specialist matrix](adaptation/specialist_matrix.csv), [costs with matched baselines](adaptation/misclassification_cost_with_baselines.csv), [raw pair-level summary](adaptation/matrix_summary.csv). Notebook: `scripts/analyze_adaptive_agent.ipynb`, section 9.5.

### Unseen opponent policies

Four novel behavioral types were withheld entirely from the library and classifier training. The switching policies reuse familiar components in unseen combinations. Each policy plays 200 matches against each novel opponent.

| Unseen type | Adaptive | Generalist | Random specialist | Bayesian |
|---|---:|---:|---:|---:|
| Risk-sensitive Bayesian | 68.5% | 63.0% | 63.0% | 40.0% |
| Round-switching | 48.0% | 64.5% | 59.0% | 43.5% |
| Score-switching | 68.0% | 71.5% | 68.0% | 56.0% |
| Truth-maximizing | 22.0% | 21.5% | 20.0% | 26.0% |
| **Overall** | **51.62%** | **55.12%** | **52.50%** | **41.38%** |

The adaptive-minus-generalist difference is −3.50 percentage points (paired 95% interval −6.00 to −1.00). The adaptive agent assigns 93% of risk-sensitive Bayesian matches to Bayesian, 59.5% of round-switching matches to generalist PPO, and 88.5% of truth-maximizing matches to MCCFR. This shows a measurable risk in the unfamiliar setting alongside gains for represented opponents.

Files: [unseen performance](adaptation/unseen_summary.csv), [paired unseen differences](adaptation/unseen_paired_comparisons.csv), [unseen final predictions](adaptation/unseen_final_predictions.csv). Notebook: `scripts/analyze_adaptive_agent.ipynb`, section 9.4.

### Recalculated supplementary analyses

- **Policy probing:** exact masked stochastic action probabilities on 1,000 independent private hands per opening/challenge context. The previous notebook used an incorrect private-dice attribute and accumulated PPO history across repeated probes. The new mean call probabilities over 54 bid contexts are 66.79% for generalist PPO and 81.11% for frozen MCCFR. See [opening bids](policy_probes/opening_probabilities.csv), [challenge rates](policy_probes/challenge_rates.csv), and `scripts/ppo_mccfr_policy_analysis.ipynb`.
- **Latency:** isolated 560 matches per policy after all training and other evaluations completed. Mean choice latency is 0.646 ms for generalist PPO and 0.776 ms for adaptive PPO. Adaptive classifier/observation tracking separately averages 2.541 ms per opponent action, and choice plus tracking amortized over its own decisions is 2.598 ms. See [latency table](latency/latency_summary.csv), adaptive notebook section 9.6.
- **Multiplayer transfer:** the original multiplayer simulator was unavailable. A transparent cyclic-seat extension of the two-player mechanics was implemented and passed 12 seeded two-player parity checks. Across 1,000 independently seeded games per configuration, the new PPO wins 53.8% in the three-player setting and 53.3% in the four-player setting. The heuristic-only three-player Bayesian win rate is 98.0%. See [transfer table](multiagent_transfer/summary.csv), fixed-tournament notebook section 8.

### LLM comparison ? completed

All 450 matches have completed, with 50 games for each of the nine policy?model combinations and 25 games per role. The first 32 matches were safely resumed after an API credit error. The LLM receives its private dice, public bidding context, and completed-round summaries within each match. The adaptive classifier also maintains its opponent trajectory across rounds and resets at each new match.

| LLM opponent | Adaptive | Generalist PPO | Bayesian |
|---|---:|---:|---:|
| GPT-4o-mini | 76% | 84% | 90% |
| GPT-4.1-mini | 100% | 100% | 88% |
| GPT-5.4-nano | 100% | 94% | 98% |
| **Overall** | **92.0%** | **92.67%** | **92.0%** |

The seed-paired adaptive-minus-generalist difference across the three models is ?0.67 percentage points (95% bootstrap interval ?6.0 to +4.7). The small differences across models do not establish an adaptive advantage in this unfamiliar-opponent evaluation. In particular, GPT-4.1-mini forfeited 62 of 268 rounds against adaptive (23.1%) and 72 of 277 against generalist (26.0%), versus one of 295 against Bayesian. These invalid/unparseable or illegal actions contribute to the 100% win rates and should be reported with the results. The original experiment's round-forfeit protocol is preserved.

Logged usage from resumption covers 4,858 API responses with an estimated standard-rate cost of $0.4772. The first 460 responses from the 32 pre-logging matches are excluded from that amount. No match results were lost.

Files: [all LLM matchups and role rates](llm/llm_summary.csv), [paired differences](llm/llm_paired_comparisons.csv), [invalid-round accounting](llm/llm_invalid_round_summary.csv), [per-model token usage](llm/llm_usage_summary.csv), and [all raw matches](llm/llm_matches.csv). The executed notebook contains the original prompt preview and the resumable evaluation cell in `scripts/llm_adversary_eval.ipynb`. Historical LLM results used a generalist fallback in 100% of matches because opponent actions were not passed to the classifier; those outputs remain preserved.

### Freely adapting LLM comparison — completed two-model analysis

The follow-up asks the LLM to infer the opponent's strategy, revise its own strategy when warranted, and maintain an assessment of up to 100 words across turns of the same match. It also provides explicitly enumerated legal actions and fair-dice prior probabilities, with one corrective retry for invalid output. The assessment and observed-round history are reset at each new match. GPT-4o-mini and GPT-4.1-mini completed 50 matches per policy using the identical seeds and seats as the original comparison (300 matches total). GPT-5.4-nano was discontinued after 22 of 150 planned matches because repeated API requests returned HTTP 400 `pc_blocked`. Its 22 completed matches remain in the raw data and are excluded from this completed-model comparison. This exclusion was decided after the API interruptions.

| LLM opponent | Adaptive | Generalist PPO | Bayesian |
|---|---:|---:|---:|
| GPT-4o-mini | 40% | 22% | 52% |
| GPT-4.1-mini | 28% | 10% | 56% |
| **Overall** | **34%** | **16%** | **54%** |

On the corresponding 300 matches of the original protocol, the local-policy win rates were 88%, 92% and 89%, respectively. With the revised protocol, the adaptive policy outperforms the generalist by 18 percentage points, and Bayesian outperforms adaptive by 20 points. Neither completed LLM model forfeited any rounds in the revised evaluation. The comparison captures the combined effect of the revised strategic instructions, per-turn assessment and legal-action guidance.

Files: [paired original and revised results by model](llm_match_adaptive/original_vs_revised.csv), [pooled results on the completed models](llm_match_adaptive/original_vs_revised_overall.csv), [all raw matches including the incomplete model](llm_match_adaptive/llm_matches.csv), and [logged token usage](llm_match_adaptive/llm_usage_summary.csv). The final cell of `scripts/llm_adversary_eval.ipynb` regenerates the completed-model comparison locally without API requests.

## Reproducibility

The existing notebook cells and historical outputs were preserved. New sections include executable analysis and saved outputs. Scripts used for the new experiments are `train_ppo_seeded.py`, `train_adaptive_seeded.py`, `run_seeded_tournament.py`, `evaluate_seeded_review.py`, `probe_seeded_policies.py`, `evaluate_multiagent_transfer.py`, and `evaluate_seeded_latency.py` under `scripts/`. The [training manifest](training/library_manifest.json) records checkpoint hashes and seed bases. All 42 repository unit tests passed.

This snapshot includes the final match tables and selected checkpoints. Intermediate checkpoints, redundant shards, superseded tournament outputs and request identifiers are omitted. The revised LLM match table retains the interrupted model for audit. Filter to the two completed models for the paired comparison.
