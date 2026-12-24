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
