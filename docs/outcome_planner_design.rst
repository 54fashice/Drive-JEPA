Outcome-guided trajectory retrieval and repair
=============================================

Implementation status and aim
-----------------------------
This is a complete alternative downstream planner, not an ensemble of the old
four-stage planner and another generator. Its aim is to improve the current
91.46036 native-selection / 92.04885 inertial-reranking NAVSIM-v2.2 EPDMS.
World4Scorer reports 91.4 / 93.0, respectively. These are system comparisons,
not controlled comparisons of a single module. No improvement is claimed before
full training and held-out evaluation. Performance has priority over compression. The implemented trainable count is
370,551,363; the separate EMA encoder is excluded from that count.

Main scientific question
------------------------
Can a predicted outcome representation support both choosing an action and
improving that action, while learning compatibility with preceding plans?
The proposed contribution is the coupling and its supervision, not invention
of trajectory vocabularies, JEPA, candidate scoring or Frenet residuals.

Network
-------
1. Keep the current two-frame ViT-L encoder and two autoregressive RoboJEPA
   rollout steps, ego-state regression and command classification, RoPE handling,
   and EMA future-image targets. The shared scene prediction runs once per scene.
2. SparseDriveV2's official two-layer path/velocity retrieval and geometric
   attention select 32 trajectories from its 1024x256 factorized vocabulary.
   Current-image projection includes the actual crop/resize. Predicted future
   features are read with cross-attention, not treated as calibrated images.
3. World4Scorer's official four-layer predictor produces candidate-specific
   states. Those states supervise outcomes and provide repair evidence.
4. ManeuverFlow's full two-block ECFR consumes motion tokens, candidate states,
   current/future pooled visual tokens and causal history tokens. It produces
   bounded longitudinal/lateral/heading corrections, initially zero.
5. The SAME candidate predictor re-evaluates the union of 32 original and 32
   repaired trajectories. Metric-factor utility and learned total score both
   participate. Learned temporal compatibility conditions selection when history
   exists. The existing native EC calibration remains the default evaluation
   setting; official inertial re-ranking is reported separately.

Integrated changes to investigate as contributions
--------------------------------------------------
A. Outcome-guided retrieval-to-repair: candidate outcome states are an input to
   action repair, and verified post-repair outcomes also supervise the coarse
   retrieval choices. This connects coverage, future prediction and action
   improvement through one representation.
B. Verified local improvement learning: the original and repaired action each
   receive their OWN simulator labels. A pairwise loss learns their true order;
   repair targets must be nearby, safe and genuinely better. A frozen-parameter
   critic path additionally differentiates score with respect to coordinates,
   after warmup. This path cannot improve its objective by updating its own
   critic parameters. It remains a learned surrogate, not a guarantee of safety.
C. Causal planning memory: preceding predictions from preceding OBSERVED frames
   condition candidate outcomes and repair. Official LQR/bicycle two-frame EC
   labels supervise compatibility. Training uses a one-step causal unroll,
   history dropout and boundary masks; deployment carries the actually selected
   plan through each log. No logged future trajectory is used as planning memory.

Module reuse / departures from reference systems
------------------------------------------------
SparseDriveV2 supplies the full retrieval attention and vocabulary. World4Scorer
supplies the candidate predictor. ManeuverFlow supplies ECFR and exact geometry /
trajectory codec. All source licenses, original commits and file checksums are
recorded in outcome_planner/vendor/provenance.json. These projects are references;
the complete system here retains Drive-JEPA visual world modeling, factorized
retrieval, outcome-conditioned repair and verified improvement training. Similar
components in prior work must be cited. Novelty and empirical usefulness require
ablation evidence and are not established merely by assembling the modules.

Training and data boundaries
----------------------------
Only exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt is loaded, SHA256
4649182770ef68f84a001780c6579435345948fd80f186fa3616ab078ced668f.
No pretrained predictor, planner, diffusion/flow or robot weights are loaded.
Reference vocabulary files are fixed trajectory assets, not neural weights.
Trainable auxiliary heads for nearby agents and drivable area are retained.

Each step evaluates 64 deployed trajectories, 16 scene bank trajectories and
one factual logged trajectory (81 in total). Bank/GT queries never enter the
64-candidate deployment attention. The factual future-image constraint uses a
separate executed-trajectory query. Unexecuted alternatives are never forced to
match the single logged future image. Targets only enter compute_loss.
The EMA encoder supplies both upstream and factual future targets in one call.

Total loss contains upstream visual/state/command losses; official-style soft
retrieval imitation; selected retrieval outcome supervision; generated and bank
outcome losses; local Frenet target and WTA imitation losses; original/repaired
pairwise and pool listwise ranking; warmed-up differentiable improvement; exact
EC prediction; factual visual anchoring; and the existing agent/area auxiliaries.
The critic-based repair term ramps from epoch 2 to epoch 6 (zero-based counter).
All terms belong to one predetermined joint-training run.

Entry points
------------
Prepare causal metadata with scripts/training/prepare_outcome_history.py.
Train with scripts/training/train_outcome_planner.sh (20 epochs, two GPUs,
32 samples/GPU, 16 workers/GPU, prefetch 1, encoder-only initialization).
Use scripts/test_outcome_planner_gpu.py for real-data simulator/gradient checks.
Use scripts/evaluation/eval_outcome_planner.sh for native sequential evaluation.
The sequential API clears history at log boundaries/gaps, uses only observed
poses for SE(2) alignment, and never extrapolates the missing final horizon.

Report parameter count excluding the EMA target separately from training state.
Measure actual latency / peak memory, including retrieval and optional LQR
postprocessing. Compare 32/64 candidate budgets for attribution. Report native
and inertial EPDMS, safety/progress/EC components, pool oracle, selection regret,
and actual simulator improvement/worsening fractions of repaired trajectories.
Use validation for checkpoint and hyperparameter selection; navtest is final-only.
Ablations are post-implementation attribution experiments, not piecemeal design.

Validation performed
--------------------
Four contract tests pass: official ECFR identity and geometry roundtrip; correct
SE(2) history transformation and overlap timing; missing-history independence;
and frozen-critic coordinate gradients with no critic-parameter gradients.
Three real-scene training steps pass with finite nonzero gradients in encoder,
world predictor, retriever, candidate scorer, ECFR, history, temporal and factual
visual heads. The target encoder is called exactly once per loss and never in
inference. A complete batch-32 training step passes; peak torch allocation was
10.515 GiB on the integration input (repeated scene, not a throughput benchmark).
The batch-32 adapter uses the official CUDA kernel with exact independent-anchor
chunking to avoid its int32 indexing limit. Trainable architecture is unchanged.

Use scripts/setup_outcome_planner.py to fetch/verify vocabulary and build CUDA.
Use scripts/training/run_outcome_planner.py for frozen-source training and
automatic official-v2.2 evaluation. It requires a completed DDP preflight
checkpoint for strict reload verification; those weights are NEVER loaded into
the formal training run. The standalone v2.2 scoring entry runs native and
inertial selection independently, carrying each mode's actually selected plan
forward. It does not reuse a pool conditioned on the other mode's history.

Score-guided repair gradient isolation
-------------------------------------
The warmed-up critic objective reuses ECFR with detached evidence and a
functional predictor with detached parameters. Therefore that surrogate term
updates only the repair network. The regular verified-target repair loss still
updates world/outcome features through the ordinary shared-evidence path.
Two-rank testing wraps the complete forward-plus-loss graph, matching Lightning;
loss-only factual heads must not be incorrectly declared unused after a
forward-only DDP boundary.

Final integration checks
------------------------
Lightning two-GPU training with 32 samples/GPU, 16 workers/GPU and prefetch 1
completes two train batches, two validation batches, checkpoint saving and
strict loading into a new model. A separate two-rank full forward-plus-loss
check also passes with the warmed-up score-guided repair loss active.
Native and inertial online export each pass four observed test inputs with
three actual history-conditioned transitions. These checks compute no test
performance metric and are not used for hyperparameter selection.
