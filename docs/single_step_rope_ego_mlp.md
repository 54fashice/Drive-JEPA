# Single-step RoPE and ego-condition MLP ablation

Base: predictor-scorer at 857a95f28c52af3a01888932df4664d8156b4361.
This is separate from the four-step LEWM experiment at 4b845db.

## Model changes

- Pass the actual temporal and spatial grid to every predictor block, including
  activation-checkpointed blocks. The training grid is T=2, H=16, W=32.
- Replace Linear(s_current - s_previous) + Linear(s_current) with
  Linear(22, 256), GELU, Linear(256, 1024) over [s_previous, s_current].
  Broadcast-add the result to the 512 observed visual tokens.

The original linear difference is not intrinsically invalid; the new nonlinear
condition is an architectural ablation. No field scaling, command prediction,
future ego labels, ego rollout, detach, or additional losses are introduced.

## Unchanged behavior

- One shared predictor call predicts the next [t1,t2] visual time slot.
- The EMA teacher encodes [t0,t1,t1,t2] once and returns its last 512 tokens.
- Both future-fusion switches remain enabled. The first fusion is after proposal
  coordinates are generated; the second is in the scorer.
- The original latent loss, EMA momentum, optimizer, scorer and data split remain.
- The pretrained predictor tensor names and shapes do not change. Initialize from
  exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt, not an earlier experiment.
  Old downstream checkpoints do not contain the new ego_condition_mlp parameters
  and must not be silently treated as trained checkpoints for this model.

## Protocol

Use train_predictor_scorer_rope_ego_mlp.sh with two GPUs, batch 32 per GPU,
16 workers per GPU, prefetch 1, seed 0, 16-mixed precision and 20 epochs.
The existing future4 cache has the compatible single-future-frame fields; the
single-step model ignores the additional future sequence and ego labels.
Select the best checkpoint by validation score, without using test results.

All source snapshots, checks, logs and weights belong under the new experiment
directory in exp/ego_rollout_experiments. No additional git worktree is needed.

## Checks

Run the focused unit tests and scripts/test_predictor_gpu.py before training.
The unit tests cover rectangular positions, square-grid compatibility, checkpoint
forward/backward parity, observed endpoint ordering, command gradients, one
predictor invocation, the unchanged target window and invalid future masks.
The GPU test also verifies both downstream future-fusion gradient paths, teacher
stop-gradient, EMA updates and strict pretrained-predictor compatibility.

## Completed results

Training run: exp/ego_rollout_experiments/predictor_scorer_rope_ego_mlp_b64_w16_pf1/2026.09.22.09.19.00.
Completed all 20 epochs; best checkpoint is checkpoints/best_epoch=17.ckpt
(zero-based epoch). Its validation score is 87.93920874595642.

Full navtest evaluation: test_navtest_best17/2026.09.24.16.28.39 under the training
run. All 12,146 scenes succeeded, with zero failures. Test score on the original
average_score_valid_only metric is 87.67115178629287 (100-point scale).

The matched predictor-scorer baseline at 857a95f scored 87.96627521514893 on its
best validation epoch and 87.73591481844489 on navtest. This experiment changes
both RoPE and condition encoding, so the small test difference (-0.06476303215202
points) cannot be attributed to either change separately. It shows no measured
improvement in this single run.

The source archive SHA-256 used for training and evaluation is
1471ec28e24781f6af6ee03b73d1aef5ee734eeb4d160b1c4d6cb957a8938867.
The original evaluation report and exact invocation remain in the experiment
directory. Weights, datasets and caches are not part of the source commit.
