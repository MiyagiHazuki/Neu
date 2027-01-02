<!-- Draft for author review. The maintainer rerun and author sign-off are pending. -->
## Summary

We propose Neu, a tabular foundation model from Chi-SquareLab, for binary classification, multiclass classification and regression. We ran the proposed wrapper through the official validation pipelines on all **816 TabArena v0.1** and **2,000 BeyondArena core2k** splits. We request an independent maintainer rerun on both benchmarks.

### Author-run results

Each cell shows the outer split count and Neu’s **rank / entries (Elo)**. We used one default configuration and the two 500K checkpoints. Neu has no hyperparameter search space.

| Benchmark | Classification | Regression | All tasks |
| --- | ---: | ---: | ---: |
| TabArena v0.1 | 594 splits, 25/115 (1627.9) | 222 splits, 22/111 (1950.3) | 816 splits, 23/109 (1672.3) |
| BeyondArena core2k | 1,446 splits, 13/45 (1224.5) | 554 splits, 14/44 (1270.7) | 2,000 splits, 14/44 (1237.2) |

The [full rankings](https://github.com/MiyagiHazuki/Neu#benchmark-results) cover individual models. We excluded systems, API methods and entries with imputed scores. We fit each leaderboard independently with [bencheval](https://github.com/autogluon/tabarena/tree/149be1ed1b9bb106bce5395423585945b0de04d4/packages/bencheval). These are author-run scores pending independent verification.

### TabArena-Lite and baseline comparisons

We selected the first official split of each of the 51 TabArena datasets from the same run and refit the Lite leaderboard. Neu ranked **23rd of 109**. The last column counts datasets where Neu had lower or higher test error than the listed method. There were no ties in these comparisons.

| Method | Lite rank (Elo) | TabArena Elo | BeyondArena Elo | Neu wins / losses on Lite |
| --- | ---: | ---: | ---: | ---: |
| Kumo-Tabular | 3 (2098.1) | 2010.3 | 1440.6 | 1 / 50 |
| Kumo-Tabular-Small | 15 (1827.4) | 1823.7 | 1321.1 | 8 / 43 |
| **Neu** | **23 (1659.0)** | **1672.3** | **1237.2** | **—** |
| RealMLP (tuned) | 36 (1444.5) | 1432.3 | 1180.6 | 41 / 10 |
| CatBoost (tuned) | 43 (1414.7) | 1410.6 | 1170.4 | 42 / 9 |
| LightGBM (tuned) | 57 (1351.9) | 1384.7 | 1130.5 | 44 / 7 |
| RandomForest (tuned) | 91 (1115.9) | 1141.0 | 934.1 | 49 / 2 |

<details>
<summary>Details</summary>

We implemented Neu's table encoder and looped in-context transformer in our own codebase. Three blocks share parameters across eight passes. Between passes, our EvokeAttention module uses the last block's output to weight seven states for each row, combining its initial embedding with the attention and feed-forward outputs of all three blocks. The classifier (3.77M parameters) was trained from scratch without Cell Statistics. The quantile regressor (4.40M) uses a separate checkpoint. Both have 500,000 training steps. One fixed inference configuration uses eight members and seed 0.

Kumo-Tabular informed the design. Neu instantiates its own encoder and looped network and loads its own task-specific checkpoints. The preprocessing and multiclass coding in the current release include adaptations from NVIDIA Structured Data Models and TabPFN Extensions. Neu's original code and weights use BSD-3-Clause. Adapted components retain Apache-2.0.

The wrapper uses the native `NeuClassifier` and `NeuRegressor` from [Neu 5143ad4](https://github.com/MiyagiHazuki/Neu/tree/5143ad449e88994947208dee0e3fca7c74d475e9). Both default to FP32 on CPU and CUDA and use up to 200,000 labeled rows per member. The regressor fits per-member feature and target transforms on the selected training rows. It reuses context projections across query batches, including during inner validation, and can store refit caches in host RAM. The wrapper pins the [classification checkpoint](https://huggingface.co/Hazuk1/Neu-Classification/tree/0e346c8899a1835f417fc2bcd011d38c0409318d) and [regression checkpoint](https://huggingface.co/Hazuk1/Neu-Regression/tree/c6fafb586a91c6c87c6f88c410b6bf29c35624c9) independently and checks their SHA-256 digests before loading them.

### Protocol and resources

We used [TabArena 149be1ed](https://github.com/autogluon/tabarena/tree/149be1ed1b9bb106bce5395423585945b0de04d4) with this integration and [AutoGluon 1642b82](https://github.com/LennartPurucker/autogluon/tree/1642b82cc82f86b63e89b373f9559206898f20d1), Python 3.12, PyTorch 2.14.0 and FP32 inference. The two arena contexts enforced their [official validation protocols](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/legacy/benchmark/validation_protocol.py#L201-L211). We kept every test row and verified the test errors against the saved predictions.

- **TabArena v0.1** used eight inner folds per outer split and a one-hour fit budget.
- **BeyondArena core2k** used eight folds by default and five folds repeated five times for up to 500 training instances or groups. The protocol accounted for time and group structure and adjusted the fold count for rare classes. We allowed 16 hours for each of the 184 medium or large splits and four hours for each of the remaining 1,816.
- **Refit** used the full outer training split after out-of-fold prediction. Fold models reused context projections within a prediction call. Only the refit model retained its KV cache across calls.

Our Tencent host had an AMD EPYC 9K65 CPU, 256 logical CPUs, approximately 743 GiB of RAM and eight NVIDIA RTX PRO 5000 72 GB Blackwell GPUs. Each job used 16 CPU threads and one GPU. We ran up to eight jobs concurrently. The highest observed GPU memory use was 70.54 GiB. The largest worker RAM peak was 102.2 GiB. All 2,816 splits completed without retries, out-of-memory errors or imputed Neu scores. Maps Router ETA and Home Credit Default Stability took 4 h 47 min and 3 h 13 min respectively.

### Reproducing the evaluation

On Tencent, `bash launch.sh` dispatched individual splits through `ctx.run_job`. The equivalent serial example below uses the same job definitions with `ctx.run_jobs`. Run it in the TabArena checkout with this wrapper and the `neu` extra installed. Save the example as `evaluate_neu.py` and run `CUDA_VISIBLE_DEVICES=0 python -P evaluate_neu.py` from a directory without an existing `neu-5143ad4` run. AutoGluon uses `memory_limit=72` for its model memory estimates.

```python
from pathlib import Path

from tabarena.contexts import BeyondArenaContext, TabArenaContext
from tabarena.legacy.benchmark.experiment import (
    BeyondArenaExperimentBundle,
    TabArenaV0pt1ExperimentBundle,
)
from tabarena.legacy.benchmark.task.metadata import TaskSubset

for arena, bundle, groups in [
    (BeyondArenaContext, BeyondArenaExperimentBundle,
     [(["core2k", "medium|large"], 16), (["core2k", "!medium", "!large"], 4)]),
    (TabArenaContext, TabArenaV0pt1ExperimentBundle, [(None, 1)]),
]:
    ctx = arena(official_validation_protocol=True, backend="native")
    root = Path("neu-5143ad4") / arena.__name__
    rivals = ctx.load_results()
    jobs = []
    for subset, hours in groups:
        exp = bundle(models=[("Neu", 0)]).build_experiments(
            num_gpus=1, num_cpus=16, memory_limit=72, time_limit=hours * 3600
        )
        jobs.extend(ctx.build_jobs(exp, task_subset=TaskSubset(subset=subset)))
    raw = ctx.run_jobs(jobs, expname=root / "experiments", register=False)
    methods = ctx.register(raw, new_result_prefix="[New] ", scope_to_valid_tasks=False)
    neu = ctx.load_results(methods=[m.method for m in methods], download_results=False)
    assert len(neu) == len(jobs) and not neu.imputed.any()
    for task in ["all", "classification", "regression"]:
        pairs = neu if task == "all" else ctx.subset_results(neu, subset=[task])
        ctx.compare(
            output_dir=root / task, plot=False, ta_results=rivals, new_results=neu,
            tasks=list(zip(pairs.dataset, pairs.fold, strict=True)),
            exclude_systems=True, exclude_api=True, remove_imputed=True,
        )
```

</details>

## Tests

We verified that a fresh installation of the `neu` extra's Git dependency resolves to `5143ad449e88994947208dee0e3fca7c74d475e9`. When reusing an environment, check the Git revision in `pip freeze` before launching jobs. The package version alone does not distinguish this commit from the earlier build.

We tested Neu `5143ad4` with TabArena `149be1ed` and its pinned AutoGluon `1642b82` on CPU and an RTX PRO 5000 72GB. All 15 selected tests passed, including shared weights, warm-up, device changes, checkpoint resolution and settings history. The pickle and transduction audits also passed.

```sh
ruff check packages/tabarena/src/tabarena/models/neu
ruff format --check packages/tabarena/src/tabarena/models/neu
pytest -o addopts='' tests/tabarena/models/test_shared_weights_models.py tests/tabarena/models/test_all_models.py tests/tabarena/models/test_warmup_coverage.py -k '[Neu]'
pytest packages/tabarena/src/tabarena/models/neu/tests
pytest 'tests/tabarena/method/test_history.py::test_the_history_of_every_registry_method_covers_its_settings[Neu]' tests/tabarena/models/test_hub_weights.py::test_a_model_or_system_that_fetches_weights_declares_their_commit tests/tabarena/models/test_hub_weights.py::test_the_declarations_of_the_whole_registry_fit_into_one_run_mirror
python -P -m tabarena.tools.audit_pickle --model Neu
python -P -m tabarena.tools.audit_transduction --model Neu
python -P -m tabarena.method.history check Neu
```

## Model or system submission

**Kind** — Local model with one default configuration and task-specific checkpoints.

**Files**

- [x] Neu wrapper, default configuration, metadata, lazy export and website family.
- [x] Pin both checkpoint revisions and verify their published hashes against the local files.
- [x] Pin the Neu dependency in both package declarations.
- [x] Freeze the registered settings as version 1 (`c02102f1fe54ae60`).
- [ ] Attach the Chi-SquareLab logo if needed.

**Implementation**

- [x] The wrapper fits on training rows only and performs no internal model selection.
- [x] Check sharing, serialization, device transfers and inductive predictions with the pinned packages.
- [ ] Confirm training-data provenance.

**Results**

- [x] Complete both official validation pipelines and report coverage, hardware and pinned dependencies.
- [x] Compare Neu with tuned baselines on TabArena-Lite and provide the evaluation entry point above.
- [ ] Confirm author sign-off. Proposed representative is `MiyagiHazuki`.

---

By submitting this pull request, I confirm that you can use, modify, copy, and redistribute this contribution, under the terms of your choice.
