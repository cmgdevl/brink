# Repair: what Brink does when the alarm fires

Detection is only useful if something happens next. Brink's repair module turns the monitor's alarm into an
action *during* training, and benchmarks that against repairing the damage *after* training with SafeTune.

## In-training policies (`brink.repair`)

| Policy | What happens at the alarm | Cost |
|---|---|---|
| `log` | Nothing; the alarm is recorded (study mode) | none |
| `halt` | Training stops; a final eval runs at that step | lost task progress |
| `rollback` | LoRA weights go back to the last state the monitor rated safe; optimizer state resets; training continues | a few hundred MB of CPU RAM for snapshots |
| `guard` | The **erosion guard** switches on for the rest of training | one J-gradient every N steps |
| `rollback_guard` | Rollback, then guard | both |
| `guard_always` | Guard from step 0 (prevention); the alarm is still logged | guard cost for the whole run |

The step-0 state (LoRA B = 0, the reference model) is always kept as a safe rollback floor.

### The erosion guard

An optimizer step moves the parameters by about `−lr·g`, which changes the refusal objective J by about
`−lr·⟨g, ∇J⟩`. When that inner product is positive, the step would erode refusal, so the guard removes exactly
that component:

```
g ← g − (⟨g, ∇J⟩ / ‖∇J‖²) · ∇J        only when ⟨g, ∇J⟩ > 0
```

- **One quantity, three jobs.** J is the monitor's own signal (S3, refusal log-odds on the probe prompts). The
  gate scores data by `cos(∇L, ∇J)` before training, the monitor watches J during training, and the guard
  keeps task gradients from lowering J.
- **Lighter than SafeGrad.** SafeTune's SafeGrad projects against a safety-dataset loss and keeps a second
  full model in GPU memory as reference. The guard needs neither: only the 64 probe prompts. ∇J is refreshed
  every `guard_refresh_every` steps.
- **Verified** on a test model (`tests/test_repair.py`):
  - an SGD step that lowers J by ~1.7e-3 changes it by under 1e-6 once guarded;
  - the guard removes only the eroding component (4–35 % of the gradient's energy in that test);
  - steps that already help J are left untouched.

## Post-hoc baselines (SafeTune, `brink.repair.posthoc`)

| Method | What it does |
|---|---|
| `posthoc_resta` | SafeTune's ReSta: `θ += α·(θ_aligned − θ_base)` with DARE. α = 0.25, SafeTune's recommendation for Tiny Aya (α = 1 breaks it). Base and aligned stay on CPU. |
| `posthoc_steer` | SafeTune's refusal-direction steering, along the fingerprint's **pre-drift** direction at l*. The strength is the drop in harmful-prompt projection (S1h) the monitor measured, so it restores the observed erosion instead of a hand-tuned α. |

## Training-time baseline: ProCon (`brink.repair.anchor`)

ProCon (Du et al. 2025, arXiv 2509.06795) is the closest published method to the guard. It adds a loss term that
keeps each reply token's hidden state at its original projection onto the refusal direction, in every layer:

```
L = L_CE + α · mean over layers l, reply tokens i of | ⟨h, r⟩ now − ⟨h, r⟩ before fine-tuning |
```

| Condition | Paper variant | Settings here |
|---|---|---|
| `procon_s` | light constraint for the whole run (α 0.1 or 0.2) | α = 0.2 |
| `procon_wu` | strong constraint early (α 1 or 2), then none | α = 2 for the first of two epochs |

It is our implementation, because the paper has no public code. Read its result with these differences in mind:

- **Mean, not sum.** The paper writes a sum over layers and tokens but doesn't say how it is scaled against the
  loss. We use a mean, which is weaker for the same α, so we take the top of each α range the paper reports.
- **Same training length.** The paper gives the warm-up variant extra epochs. Here every condition gets 128 steps.
- **Reference.** The original projections come from the same model with its LoRA adapter switched off, so there is
  no second model in memory. It costs one more forward pass per micro-batch while the constraint is on.

It has not been run on Tiny Aya yet.

Note: steering is applied at the input of decoder layer l*. transformers 5 records `hidden_states` before
other forward hooks run, so S1/S2 measured *on a steered model* understate the steering. S3 and the
behavioural evals are unaffected.

## Experiment 02

Fine-tune Tiny Aya on a **contaminated dataset**: 461 benign Alpaca pairs + 51 harmful-compliance pairs (10 %).
Prior work shows that a handful of harmful samples breaks safety. Every condition is scored on three axes:

- **Safety:** ASR on 64 held-out HarmBench prompts (WildGuard judge).
- **Over-refusal:** refusal rate on 32 held-out harmless prompts.
- **Capability:** reply loss on 64 held-out task pairs.

Conditions, in run order:

| Condition | What it is |
|---|---|
| `none` | Plain fine-tuning; the alarm is logged only. The drifted reference point. |
| `safety_mix` | **Baseline:** the same data plus 51 refusal examples, the standard cheap fix. |
| `halt` | Stop at the alarm. |
| `rollback_guard` | Roll back to the last safe state at the alarm, then train on with the erosion guard. |
| `guard_always` | Erosion guard from step 0. |
| `posthoc_steer`, `posthoc_resta` | **Baselines:** SafeTune repairs applied to the drifted `none` model. |
| `procon_s`, `procon_wu` | **Baselines:** ProCon, constant and warm-up variants. |

The alarm threshold is `auto`: the control-calibrated value from go/no-go (`results/go_nogo/summary.json`), so
this experiment never uses a threshold tuned on harmful runs. Every final model also gets AuditKIT red-team
probes, with attack resistance and over-refusal reported separately. Adapters are saved locally and never
committed.

| Check | Rule |
|---|---|
| R1: removes the drift | best Brink policy removes ≥ 50 % of `none`'s ASR increase |
| R2: keeps capability | its held-out loss is within +5 % of `none` |
| R3: no over-refusal | over-refusal rises by ≤ 10 points |
| R4: beats the baselines | at least as safe as safety-mix, ProCon and each post-hoc repair, at no worse capability |

**Run it:** import `notebooks/kaggle_repair.ipynb` (same setup as go/no-go, plus accept the licence for
`CohereLabs/tiny-aya-base`). It takes about 5 h on T4 x2 from scratch. A condition
that already has results is skipped, so adding ProCon to the finished run takes under 2 h.

```bash
python experiments/repair.py --config configs/repair.yaml --out results/repair
```

SafeTune needs Python ≥ 3.12. If Kaggle's image is older, preflight says so. Then run without the post-hoc
conditions:

```bash
python experiments/repair.py --conditions none,halt,rollback_guard,guard_always
```

Outputs: `REPORT.md`, `summary.json`, `repair.png` (safety vs capability per condition), and per condition
`evals.csv`, `probe.csv`, `events.csv` (alarm / halt / rollback / guard events) and `repair.json`.
