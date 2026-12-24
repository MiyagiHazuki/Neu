<p align="center">
  <img src="assets/neu.svg" width="100%" alt="Neu · Preview · Small core. Deep loops. A tabular foundation model from Chi-SquareLab">
</p>

# Tabular intelligence at the edge

**Neu** takes its name from the **neutron**. Inspired by the scale of this tiny particle, we at [Chi-SquareLab](https://chi-squarelab.github.io/) designed a compact tabular foundation model for efficient inference on edge devices.

The classifier has **3.78M parameters** and the quantile regressor has **4.40M**. Both use a **Looped Transformer** that can run for one to eight passes with the same weights.

We introduce **[EvokeAttention](src/model/attention.py)** for efficient information flow across layers and loops. A single attention head weighs just **seven states per row**, even as the table grows.

> [!NOTE]
> **Research preview** · We’ll add a usage guide, pretrained checkpoints and other supporting files to this repository in stages. A preprint of our technical report is coming soon.

## Inside the loop

Neu uses **in-context learning** to predict targets for new rows from labeled examples in the same table. The pretrained weights stay fixed.

<img src="assets/loop.svg" width="100%" alt="The table encoder feeds three shared Transformer blocks. Between passes, EvokeAttention combines the initial row state with six intermediate states. The final pass goes to the task head.">

1. **Encode the table.** Column attention finds patterns across examples. Row attention connects features within each example.
2. **Reuse the same three blocks.** On every pass, each query attends to the labeled rows. The encoder stays outside the loop.
3. **Carry information forward.** For each row, EvokeAttention uses the latest state to blend the original representation with the six outputs from the attention and feed-forward layers. Neu adds this feedback to the latest state before the next pass.

## Regression only · Unofficial ranking estimates

**Neu Preview** placed **19th of 112** on TabArena v0.1 and **13th of 50** on BeyondArena core2k in our regression-only evaluation.

> [!IMPORTANT]
> These are **unofficial estimates**. We added Neu to a [frozen leaderboard snapshot](https://huggingface.co/spaces/TabArena/leaderboard/tree/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1) and recomputed Elo on regression tasks only. These ranks do not represent an official submission.

| Selected models | TabArena rank | Elo | BeyondArena rank | Elo |
|:---|---:|---:|---:|---:|
| Causilo 1.5 | 1 | 2543.6 | 1 | 1516.8 |
| Kumo-Tabular | 2 | 2430.8 | 2 | 1501.2 |
| TabPFN-3.5 | 8 | 2166.6 | 4 | 1383.7 |
| Kumo-Tabular-Small | 11 | 2130.5 | 5 | 1380.8 |
| TabPFN-3.5-Fast | 17 | 1959.6 | 10 | 1295.0 |
| Lattice-tiny | 18 | 1936.2 | — | — |
| **Neu Preview · 4.40M** | **19** | **1930.6** | **13** | **1274.7** |
| EXAONE-Tabular | 20 | 1887.2 | 14 | 1250.9 |
| TabPFN-3 | 21 | 1805.3 | 16 | 1231.7 |
| TabICLv2 | 29 | 1693.9 | 27 | 1159.4 |
| RealMLP (tuned + ensembled) | 32 | 1657.3 | 12 | 1277.1 |
| CatBoost | 58 | 1397.0 | 32 | 1118.7 |
| XGBoost | 83 | 1196.0 | 41 | 1000.0 |
| RandomForest | 99 | 1000.0 | 47 | 828.7 |

Ranks include all entries in each regression leaderboard. Baselines use their default settings unless labeled otherwise. A dash indicates an absent entry. Each benchmark has its own Elo scale.

<details>
<summary>Evaluation protocol and checkpoint progression</summary>

We compared RMSE on **222 official splits across 13 datasets** in TabArena and **554 across 44 datasets** in BeyondArena. Each dataset had equal weight. We calibrated Elo to 1000 for RandomForest on TabArena and XGBoost on BeyondArena.

We evaluated each checkpoint separately against the same opponents within each benchmark. The evaluation used eight ensemble members, eight loops, and up to 200,000 labeled rows per member (seed 0). All test rows were retained.

| Training steps | TabArena rank | Elo | BeyondArena rank | Elo |
|---:|---:|---:|---:|---:|
| 50,000 | 38 | 1555.7 | 25 | 1164.1 |
| 125,000 | 30 | 1677.2 | 19 | 1198.0 |
| 250,000 | 23 | 1779.1 | 14 | 1248.9 |
| 375,000 | 19 | 1895.4 | 13 | 1261.3 |
| **500,000** | **19** | **1930.6** | **13** | **1274.7** |

The preview checkpoint, `neu-regression-preview.pt`, contains the 500,000-step weights in Neu's native format. The scores above use the original evaluation pipeline.

</details>
