<p align="center">
  <a href="https://huggingface.co/Hazuk1/Neu-Classification"><img src="https://huggingface.co/Hazuk1/Neu-Classification/resolve/main/assets/classification.png" alt="Tabular Classification" width="154" height="28"></a>
  <a href="https://huggingface.co/Hazuk1/Neu-Regression"><img src="https://huggingface.co/Hazuk1/Neu-Regression/resolve/main/assets/regression.png" alt="Tabular Regression" width="154" height="28"></a>
</p>

<p align="center">
  <img src="assets/neu.svg" width="100%" alt="Neu · Small core. Deep loops. A tabular foundation model from Chi-SquareLab">
</p>

<p align="center">
  <a href="https://huggingface.co/Hazuk1/Neu-Classification#quickstart"><strong>🤗 Classification quickstart</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Hazuk1/Neu-Regression#quickstart"><strong>🤗 Regression quickstart</strong></a> &nbsp;·&nbsp;
  <a href="#benchmark-results">Elo rankings</a>
  <br>
  <a href="#model-checkpoints">Model checkpoints</a> &nbsp;·&nbsp;
  <a href="#license">BSD 3-Clause License</a>
</p>

# Neu

**Neu** takes its name from the **neutron**. Inspired by the scale of this tiny particle, we at [Chi-SquareLab](https://chi-squarelab.github.io/) designed a compact tabular foundation model for efficient inference on edge devices.

The classifier has **3.77M trainable parameters** and the quantile regressor has **4.40M**. Both use a **Looped Transformer** that can run for one to eight passes with the same weights.

We introduce **[EvokeAttention](src/model/attention.py)** for efficient information flow across layers and loops. A single attention head weighs just **seven states per row**, even as the table grows.

The 500,000-step classifier was trained from scratch without Cell Statistics. Context labels enter through the encoder and ICL label projections. The ICL readout produces the logits directly. The regressor is unchanged.

> [!NOTE]
> The [previous classification release](https://huggingface.co/Hazuk1/Neu-Classification/tree/f6df0e0ac5aeed8d0c4fb6ea06f285c5de1a6019) and [preliminary report](report/Neu-Technical-Report.pdf) describe an earlier architecture. Its classification weights are incompatible with this version.

## Classification quickstart

Use Python 3.12 with PyTorch, NumPy, pandas and scikit-learn. Neu runs its own preprocessing and encoder. The model uses ten output channels and supports larger class sets through error-correcting output codes.

Download [neu-classification.pt](https://huggingface.co/Hazuk1/Neu-Classification/resolve/main/neu-classification.pt?download=true) into a folder named `ckpt` at the repository root. Install the dependencies and run the example from that root.

```sh
python -m pip install "torch>=2.5" numpy pandas "scikit-learn>=1.6"
```

```python
from hashlib import sha256
from pathlib import Path

from sklearn.datasets import make_classification
from src import NeuClassifier

weights = Path("ckpt/neu-classification.pt")
expected = "aa084fc1f2f1bd54078122e810b24aafa508fd759596b7ab008be1961f2c6706"
if sha256(weights.read_bytes()).hexdigest() != expected:
    raise ValueError("Use the 500K classifier without Cell Statistics.")

X, y = make_classification(
    n_samples=260, n_features=8, n_informative=5, n_classes=3, random_state=0
)
model = NeuClassifier(device="cpu")
model.fit(X[:256], y[:256])
print(model.classes_)
print(model.predict_proba(X[256:]).round(3))
```

Each row contains probabilities in `model.classes_` order. On CPU the first query has about **99.5%** probability of class **1**. Both estimators default to FP32 on CPU and CUDA, with eight members, eight loops and seed 0.

## Model checkpoints

Both estimators load their final 500,000-step checkpoints from the repository's `ckpt/` directory, regardless of the current working directory. Download only the files you need from Hugging Face. Pass `model_path` to use a different location.

| Estimator | Default checkpoint | Download |
|:---|:---|:---|
| `NeuClassifier()` | `ckpt/neu-classification.pt` | [Classification · 15.19 MB](https://huggingface.co/Hazuk1/Neu-Classification/resolve/main/neu-classification.pt?download=true) |
| `NeuRegressor()` | `ckpt/neu-regression.pt` | [Regression · 17.71 MB](https://huggingface.co/Hazuk1/Neu-Regression/resolve/main/neu-regression.pt?download=true) |

To populate an empty classifier slot from the original Stage 1 export, install `safetensors` and run the following command. The converter refuses to overwrite an existing file.

```sh
python -m scripts.convert_checkpoint stage1.safetensors ckpt/neu-classification.pt --sha256 7e05c53fa72e5dcff3166b4cc4a4c9e996eeb296eab311f071fdf45045f8b52d
```

The SHA-256 above identifies the original Tencent export. The Python example checks the converted file. Conversion validates the architecture, maps every trained tensor and verifies the fixed rotary frequencies.

The [checkpoint verifier](scripts/verify_checkpoint.py) compares the converted tensors with the source file and checks predictions against saved outputs from the training model. Pass the matching reference file via `--reference`. The model, converter and verifier run without the training package.

## Inside the loop

Neu uses **in-context learning** to predict targets for new rows from labeled examples in the same table. The pretrained weights stay fixed.

<img src="assets/loop.gif" width="100%" alt="One query row makes three passes through the same blocks. EvokeAttention assigns 30.2% and then 48.1% of its weight to the initial state E0. Each time, Neu adds the feedback to H3. The third pass goes directly to the regression head.">

1. The encoder runs once. Column attention finds patterns across examples, and row attention connects features within each example. Each row keeps its initial state **E0** across all passes.
2. Each of the three shared blocks produces two states, **A** after attention to the labeled rows and **H** after the feed-forward layer.
3. Between passes, [EvokeAttention](src/model/attention.py#L260) uses **H3** to query all seven states of the same row. Neu adds the weighted feedback to **H3** to start the next pass. The [final pass](src/model/icl.py#L113-L130) goes straight to the prediction head.

```math
\begin{aligned}
S &= \mathrm{RMSNorm}([E_0; A_1; H_1; A_2; H_2; A_3; H_3]) \\
q &= \mathrm{RMSNorm}(H_3) W_Q, \quad K = S W_K, \quad V = S W_V \\
x_{\mathrm{next}} &= H_3 + \mathrm{softmax}\left(\frac{q K^\top}{\sqrt{d}}\right) V
\end{aligned}
```

[Static diagram](assets/loop.svg) · The percentages show one query row’s attention weights. They vary by row and pass.

<details>
<summary>Reproduce the three-pass example</summary>

Run the [regression example](https://huggingface.co/Hazuk1/Neu-Regression#regression) through the line that creates `X, y`, then run the snippet below. With this seed, `"medium"` draws three passes. The animation follows the third query row. The benchmarks below use eight passes.

```python
import torch

model = NeuRegressor(
    n_estimators=1, thinking="medium", random_state=13, device="cpu"
)
model.fit(X[:256], y[:256])

def show_weights(module, inputs, output):
    states = module.norm(torch.stack(inputs[0], dim=-2))
    row = module.weights(states)[0, 256 + 2]
    print([f"{w:.1%}" for w in row.tolist()])  # E0, A1, H1, A2, H2, A3, H3

hook = model.model_.icl.evoke.register_forward_hook(show_weights)
try:
    medians = model.predict_quantiles(X[256:], quantiles=[0.5])
finally:
    hook.remove()
print(round(medians[2, 0], 2))  # 17.29
```

</details>

## Benchmark results

**Neu ranks 23rd of 109 on TabArena v0.1 and 14th of 44 on BeyondArena core2k** in our all-task replay. These are unofficial estimates for one default configuration of Neu, using the 500K classifier and 500K regressor.

| Neu | BeyondArena rank | Elo | TabArena rank | Elo |
|:---|---:|---:|---:|---:|
| **All tasks** | **14 / 44** | **1232.8** | **23 / 109** | **1671.5** |
| Classification · 3.77M | 13 / 45 | 1218.3 | 26 / 115 | 1627.3 |
| Regression · 4.40M | 14 / 44 | 1270.5 | 22 / 111 | 1947.7 |

We used the [official model leaderboards](https://huggingface.co/spaces/TabArena/leaderboard/tree/97c2070a61f36fdd1ab0dfbabefd9784554904fa) with **Include imputed models** turned off. We reproduced all published integer Elo values and their order before adding Neu, then refitted each board with the [official evaluator](https://github.com/autogluon/tabarena/tree/149be1ed1b9bb106bce5395423585945b0de04d4/packages/bencheval). Each all-task fit uses classification and regression errors from the same benchmark.

Each column reports **rank (Elo)** on its own task leaderboard. The website's Summary also excludes entries greyed out on the all-task board. Under that display rule, Neu's classification and regression positions are 25/109 and 22/109 on TabArena, and 13/44 and 14/44 on BeyondArena. All-task positions stay the same.

The tables follow the website's integer Elo ordering and show scores to one decimal place. Unmarked entries use the default configuration. A dash indicates that a model does not appear on that board.

<details>
<summary>BeyondArena core2k · Full rankings (44 all-task entries)</summary>

| Model | All tasks | Classification | Regression |
|:---|---:|---:|---:|
| Causilo 1.5 | 1 (1458.3) | 2 (1429.9) | 1 (1534.3) |
| TabPOINT | 2 (1454.1) | 1 (1445.4) | 3 (1480.0) |
| Kumo-Tabular | 3 (1440.3) | 3 (1412.5) | 2 (1515.7) |
| EXAONE-Tabular-1.5 | 4 (1400.9) | 4 (1382.5) | 4 (1451.6) |
| Kumo-Tabular-Medium | 5 (1383.9) | 7 (1360.0) | 5 (1449.2) |
| TabPFN-3.5 | 6 (1379.5) | 5 (1378.7) | 6 (1388.2) |
| Seldon | 7 (1365.4) | 6 (1373.4) | 8 (1355.5) |
| TabPFN-3.5-Fast | 8 (1325.4) | 8 (1337.2) | 12 (1306.4) |
| Causilo | 9 (1324.2) | 9 (1318.0) | 10 (1345.8) |
| Kumo-Tabular-Small | 10 (1320.9) | 10 (1298.2) | 7 (1383.1) |
| Seldon-Mini | 11 (1307.8) | 11 (1294.5) | 9 (1346.5) |
| RealMLP (tuned + ensembled) | 12 (1240.4) | 15 (1211.5) | 11 (1309.2) |
| TabAbax | 13 (1237.4) | 14 (1216.4) | 13 (1293.6) |
| **Neu** | **14 (1232.8)** | **13 (1218.3)** | **14 (1270.5)** |
| TabPFN-3 | 15 (1228.7) | 12 (1228.7) | 17 (1231.9) |
| LightPFN-2 | 16 (1215.8) | 16 (1208.3) | 16 (1238.2) |
| iLTM (tuned + ensembled) | 17 (1196.5) | 17 (1182.3) | 18 (1229.0) |
| TabM (tuned + ensembled) | 18 (1184.6) | 20 (1175.3) | 21 (1205.0) |
| CatBoost (tuned + ensembled) | 19 (1184.0) | 19 (1175.5) | 22 (1203.7) |
| RealMLP (tuned) | 20 (1180.4) | 24 (1151.3) | 15 (1249.6) |
| CatBoost (tuned) | 21 (1170.3) | 22 (1164.7) | 24 (1183.3) |
| TabICLv2 | 22 (1170.1) | 21 (1173.1) | 25 (1166.1) |
| iLTM (tuned) | 23 (1170.0) | 23 (1151.9) | 20 (1212.8) |
| TabPack | 24 (1168.3) | 26 (1147.0) | 19 (1218.7) |
| LightGBM (tuned + ensembled) | 25 (1160.2) | 25 (1147.4) | 23 (1190.1) |
| TabM (tuned) | 26 (1149.3) | 27 (1143.9) | 27 (1161.1) |
| LightGBM (tuned) | 27 (1130.4) | 29 (1117.1) | 26 (1161.3) |
| CatBoost | 28 (1126.5) | 28 (1123.7) | 29 (1132.8) |
| XGBoost (tuned + ensembled) | 29 (1121.8) | 30 (1114.5) | 28 (1139.6) |
| XGBoost (tuned) | 30 (1099.7) | 32 (1095.7) | 31 (1109.7) |
| TabM | 31 (1099.3) | 31 (1097.1) | 32 (1104.4) |
| iLTM | 32 (1066.6) | 33 (1053.6) | 33 (1098.4) |
| RealMLP | 33 (1050.6) | 34 (1024.1) | 30 (1112.9) |
| XGBoost | 34 (1000.0) | 35 (1000.0) | 35 (1000.0) |
| ExtraTrees (tuned + ensembled) | 35 (988.9) | 36 (990.6) | 36 (980.3) |
| LightGBM | 36 (987.2) | 37 (976.4) | 34 (1012.3) |
| ExtraTrees (tuned) | 37 (958.9) | 38 (956.0) | 37 (962.5) |
| RandomForest (tuned + ensembled) | 38 (947.9) | 39 (954.5) | 39 (926.4) |
| RandomForest (tuned) | 39 (934.5) | 41 (935.3) | 38 (927.3) |
| Linear (tuned + ensembled) | 40 (908.4) | 40 (942.7) | 42 (801.1) |
| Linear (tuned) | 41 (872.6) | 42 (909.1) | 43 (755.3) |
| RandomForest | 42 (868.6) | 43 (884.7) | 41 (819.4) |
| ExtraTrees | 43 (861.7) | 44 (853.4) | 40 (877.5) |
| Linear | 44 (800.5) | 45 (842.2) | 44 (656.9) |
| FirePFN | — | 18 (1180.2) | — |

</details>

<details>
<summary>TabArena v0.1 · Full rankings (109 all-task entries)</summary>

| Model | All tasks | Classification | Regression |
|:---|---:|---:|---:|
| TabPOINT | 1 (2116.2) | 1 (2044.4) | 2 (2542.2) |
| Causilo 1.5 | 2 (2072.2) | 2 (1990.2) | 1 (2568.8) |
| LimiX-2-1016 | 3 (2042.6) | 3 (1973.8) | 3 (2459.0) |
| Kumo-Tabular | 4 (2010.2) | 5 (1938.3) | 5 (2451.8) |
| EXAONE-Tabular-1.5 | 5 (2007.3) | 6 (1935.5) | 4 (2455.1) |
| RefineICLV2 | 6 (2003.2) | 4 (1950.7) | 6 (2340.7) |
| Seldon | 7 (1939.7) | 7 (1899.0) | 10 (2217.1) |
| Kumo-Tabular-Medium | 8 (1936.3) | 8 (1880.0) | 7 (2296.1) |
| TabSil 1.5 | 9 (1922.7) | 9 (1872.4) | 8 (2243.9) |
| TabPFN-3.5 | 10 (1895.8) | 10 (1851.0) | 11 (2182.6) |
| Inpriora | 11 (1861.5) | 12 (1798.9) | 9 (2241.0) |
| Seldon-Mini | 12 (1842.7) | 13 (1793.2) | 13 (2156.5) |
| TabFM | 13 (1827.7) | 11 (1802.1) | 17 (2029.2) |
| Kumo-Tabular-Small | 14 (1823.7) | 15 (1774.4) | 14 (2142.6) |
| Lattice | 15 (1822.0) | 17 (1767.5) | 12 (2162.5) |
| TabPFN-3.5-Fast | 16 (1806.7) | 14 (1784.6) | 20 (1981.3) |
| Causilo | 17 (1805.4) | 18 (1766.0) | 15 (2062.6) |
| Mitra-v2 | 18 (1798.2) | 16 (1767.6) | 19 (2012.7) |
| EXAONE-Tabular | 19 (1767.6) | 19 (1755.3) | 23 (1906.4) |
| TabSil | 20 (1752.2) | 20 (1712.9) | 18 (2014.3) |
| Lattice-tiny | 21 (1702.3) | 22 (1663.3) | 21 (1952.9) |
| TabAbax | 22 (1699.1) | 23 (1642.2) | 16 (2045.9) |
| **Neu** | **23 (1671.5)** | **26 (1627.3)** | **22 (1947.7)** |
| TabPFN-3 | 24 (1650.9) | 25 (1627.7) | 24 (1823.4) |
| LightPFN-2 | 25 (1644.7) | 24 (1634.2) | 27 (1763.0) |
| Xiaomi-TabLDM | 26 (1614.0) | 28 (1586.1) | 25 (1808.0) |
| TabPFN-2.6 | 27 (1600.9) | 29 (1577.5) | 29 (1762.6) |
| TabH2O | 28 (1590.5) | 27 (1592.5) | 38 (1652.0) |
| TabICLv2 | 29 (1589.6) | 30 (1576.2) | 32 (1712.6) |
| RealTabPFN-2.5 (tuned + ensembled) | 30 (1584.6) | 31 (1558.1) | 28 (1762.9) |
| RealTabPFN-2.5 (tuned) | 31 (1551.7) | 32 (1539.9) | 36 (1664.1) |
| TabDPT-1.3 | 32 (1547.1) | 33 (1528.0) | 34 (1691.0) |
| TabM-A (tuned + ensembled) | 33 (1539.6) | 35 (1523.1) | 37 (1660.1) |
| RealTabPFN-2.5 | 34 (1521.7) | 34 (1525.4) | 43 (1571.7) |
| RealMLP (tuned + ensembled) | 35 (1502.3) | 37 (1473.6) | 35 (1675.6) |
| TabDPT-Turbo | 36 (1458.3) | 42 (1428.3) | 39 (1639.6) |
| TabDPT (tuned + ensembled) | 37 (1454.1) | 49 (1399.3) | 30 (1752.8) |
| MLP-A (tuned + ensembled) | 38 (1448.9) | 40 (1433.3) | 44 (1558.5) |
| TabM (tuned + ensembled) | 39 (1446.8) | 39 (1449.3) | 51 (1484.4) |
| LightPFN | 40 (1445.0) | 38 (1464.0) | 57 (1429.4) |
| TabM-A (tuned) | 41 (1439.0) | 41 (1432.3) | 47 (1514.1) |
| RealMLP (tuned) | 42 (1432.3) | 45 (1407.4) | 41 (1582.9) |
| LightGBM (tuned + ensembled) | 43 (1430.6) | 43 (1421.2) | 48 (1512.1) |
| CatBoost (tuned + ensembled) | 44 (1422.2) | 44 (1408.8) | 46 (1518.4) |
| CatBoost (tuned) | 45 (1410.6) | 48 (1400.0) | 50 (1495.5) |
| TabDPT (tuned) | 46 (1404.9) | 62 (1347.1) | 33 (1704.0) |
| iLTM (tuned + ensembled) | 47 (1403.2) | 50 (1398.4) | 52 (1467.9) |
| TabM (tuned) | 48 (1394.4) | 46 (1402.6) | 62 (1406.3) |
| ModernNCA (tuned + ensembled) | 49 (1390.3) | 58 (1357.1) | 42 (1572.9) |
| ChimeraBoost (tuned + ensembled) | 50 (1387.6) | 52 (1381.9) | 53 (1454.0) |
| LightGBM (tuned) | 51 (1384.7) | 54 (1379.5) | 54 (1447.9) |
| CatBoost | 52 (1382.7) | 51 (1387.0) | 61 (1408.5) |
| TabPack | 53 (1377.1) | 61 (1348.6) | 45 (1538.5) |
| XGBoost (tuned + ensembled) | 54 (1375.4) | 55 (1370.0) | 55 (1439.5) |
| LimiX | 55 (1368.2) | 47 (1402.5) | 72 (1281.1) |
| ChimeraBoost (tuned) | 56 (1359.2) | 59 (1355.1) | 59 (1417.2) |
| ModernNCA (tuned) | 57 (1359.2) | 57 (1359.5) | 63 (1405.0) |
| xRFM (tuned + ensembled) | 58 (1354.7) | 65 (1328.1) | 49 (1500.8) |
| TabSwift | 59 (1353.3) | 63 (1345.0) | 56 (1434.7) |
| XGBoost (tuned) | 60 (1349.7) | 64 (1342.8) | 58 (1417.7) |
| CTBoost (tuned + ensembled) | 61 (1347.5) | 53 (1381.3) | 73 (1257.2) |
| TabDPT | 62 (1332.0) | 75 (1272.7) | 40 (1617.3) |
| ChimeraBoost | 63 (1323.3) | 66 (1325.3) | 66 (1353.5) |
| MLP-A (tuned) | 64 (1317.7) | 69 (1306.4) | 64 (1396.9) |
| CTBoost (tuned) | 65 (1315.1) | 60 (1350.0) | 80 (1215.8) |
| xRFM (tuned) | 66 (1308.5) | 73 (1291.3) | 60 (1412.2) |
| TabM | 67 (1300.9) | 67 (1310.2) | 68 (1298.4) |
| iLTM (tuned) | 68 (1298.2) | 72 (1292.0) | 65 (1355.6) |
| SAP-RPT-OSS | 69 (1288.9) | 71 (1296.1) | 70 (1294.8) |
| TorchMLP (tuned + ensembled) | 70 (1283.3) | 70 (1300.3) | 74 (1251.2) |
| TabM-A | 71 (1283.0) | 74 (1289.4) | 71 (1291.0) |
| EBM (tuned + ensembled) | 72 (1274.2) | 68 (1308.0) | 85 (1171.5) |
| ModernNCA | 73 (1249.9) | 80 (1246.1) | 69 (1295.7) |
| EBM (tuned) | 74 (1238.0) | 76 (1272.4) | 91 (1127.9) |
| RealMLP | 75 (1228.2) | 84 (1233.5) | 77 (1236.1) |
| PrismBoost (tuned + ensembled) | 76 (1223.8) | 88 (1209.0) | 67 (1307.2) |
| MLP-A | 77 (1216.6) | 83 (1235.1) | 86 (1170.3) |
| XGBoost | 78 (1212.7) | 85 (1225.0) | 82 (1197.5) |
| TorchMLP (tuned) | 79 (1210.4) | 86 (1221.7) | 83 (1195.4) |
| ExtraTrees (tuned + ensembled) | 80 (1210.0) | 89 (1207.9) | 75 (1243.0) |
| FastaiMLP (tuned + ensembled) | 81 (1209.7) | 78 (1256.8) | 97 (1035.8) |
| EBM | 82 (1208.2) | 79 (1250.0) | 94 (1060.3) |
| APLR (tuned + ensembled) | 83 (1199.2) | 81 (1242.8) | 95 (1039.9) |
| TabSTAR-v1.1 | 84 (1194.6) | 87 (1212.8) | 89 (1145.2) |
| CTBoost | 85 (1188.6) | 82 (1242.0) | 101 (980.4) |
| LightGBM | 86 (1188.2) | 92 (1186.8) | 79 (1219.2) |
| PrismBoost (tuned) | 87 (1187.5) | 95 (1179.4) | 76 (1241.2) |
| ExtraTrees (tuned) | 88 (1185.5) | 93 (1182.6) | 78 (1221.3) |
| RandomForest (tuned + ensembled) | 89 (1171.8) | 94 (1181.7) | 88 (1156.2) |
| APLR (tuned) | 90 (1153.7) | 90 (1196.5) | 99 (992.6) |
| FastaiMLP (tuned) | 91 (1147.8) | 91 (1189.8) | 100 (988.2) |
| RandomForest (tuned) | 92 (1141.0) | 96 (1150.9) | 92 (1124.7) |
| PrismBoost | 93 (1128.6) | 100 (1110.4) | 81 (1208.2) |
| PerpetualBooster (tuned + ensembled) | 94 (1097.2) | 103 (1070.2) | 84 (1193.3) |
| iLTM | 95 (1091.4) | 97 (1144.0) | 105 (861.5) |
| APLR | 96 (1087.3) | 98 (1139.4) | 106 (858.4) |
| TorchMLP | 97 (1069.2) | 101 (1080.6) | 96 (1038.5) |
| PerpetualBooster (tuned) | 98 (1059.8) | 105 (1037.3) | 90 (1134.9) |
| xRFM | 99 (1049.7) | 109 (1016.7) | 87 (1159.7) |
| ExtraTrees | 100 (1013.1) | 111 (993.8) | 93 (1075.2) |
| FastaiMLP | 101 (1008.2) | 104 (1041.0) | 104 (870.4) |
| KNN (tuned + ensembled) | 102 (1001.2) | 107 (1024.0) | 103 (906.6) |
| Linear (tuned + ensembled) | 103 (1000.7) | 102 (1074.3) | 109 (464.7) |
| RandomForest | 104 (1000.0) | 110 (1000.0) | 98 (1000.0) |
| Linear (tuned) | 105 (958.6) | 106 (1029.7) | 110 (426.0) |
| PerpetualBooster | 106 (940.2) | 113 (934.1) | 102 (937.8) |
| KNN (tuned) | 107 (900.2) | 114 (917.3) | 107 (808.0) |
| Linear | 108 (866.3) | 112 (936.9) | 111 (208.0) |
| KNN | 109 (650.7) | 115 (579.8) | 108 (695.0) |
| FTFM | — | 21 (1709.8) | — |
| FirePFN | — | 36 (1509.7) | — |
| BetaTabPFN | — | 56 (1368.9) | — |
| BoostICL | — | 77 (1263.8) | — |
| OrionMSP | — | 99 (1118.9) | — |
| TabFlex | — | 108 (1017.7) | — |
| Nori-30M | — | — | 26 (1801.7) |
| Nori | — | — | 31 (1718.8) |

</details>

<details>
<summary>Evaluation protocol</summary>

| Benchmark | Classification | Regression | All tasks | Elo 1000 |
|:---|---:|---:|---:|:---|
| BeyondArena core2k | 98 datasets · 1,446 splits | 44 datasets · 554 splits | 142 datasets · 2,000 splits | XGBoost |
| TabArena v0.1 | 38 datasets · 594 splits | 13 datasets · 222 splits | 51 datasets · 816 splits | RandomForest |

We compared models on the same official splits using **1 − ROC AUC** for binary classification, **log loss** for multiclass classification and **RMSE** for regression. Each dataset received equal weight, divided equally among its splits. Neu completed every split.

We used eight ensemble members, eight passes and seed 0. Each view keeps the full classification context. Regression uses at most 200,000 context rows per member. We retained all test rows.

`NeuClassifier` uses Neu’s own [preprocessing](src/preprocess.py) and [table encoder](src/model/encoder.py). Each member uses at most 500 transformed columns. Neu aligns the class logits and averages them before softmax. The benchmark also applies its own outer preprocessing, feature ordering and label encoding before the estimator sees a table. Use those same inputs to compare predictions.

The reported classification scores used CUDA FP16 autocast. To use that precision with the current classifier, wrap both `fit` and `predict_proba` in `with torch.autocast("cuda", dtype=torch.float16):`. Use the same precision when building and querying a KV cache. Low-precision results can vary across GPU architectures.

We recomputed the 49 affected BeyondArena splits with the [official group aggregation fix](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/contexts/beyondarena/methods.py#L456-L476). Groups without a time column no longer use the last row as a feature. The other scores come from the same checkpoints on the verified official splits.

This evaluation used one fixed configuration per task on the outer split. The official maintainers may obtain different results when they run the submitted implementation.

</details>

<details>
<summary>Regression checkpoint progression</summary>

Each checkpoint competed separately against the same default model field. The classification and all-task results above use the final checkpoints only.

| Training steps | BeyondArena rank | Elo | TabArena rank | Elo |
|---:|---:|---:|---:|---:|
| 50,000 | 24 | 1180.6 | 43 | 1570.9 |
| 125,000 | 20 | 1207.1 | 33 | 1691.7 |
| 250,000 | 15 | 1249.8 | 26 | 1794.2 |
| 375,000 | 14 | 1260.8 | 22 | 1912.4 |
| **500,000** | **14** | **1270.5** | **22** | **1947.7** |

The regression checkpoint, `ckpt/neu-regression.pt`, contains the 500,000-step weights in Neu's native format.

</details>

## License

Neu's original code and model weights are available under the [BSD 3-Clause License](LICENSE).

The [preprocessing transforms](src/preprocess.py) and [multiclass output codes](src/classifier.py) include adaptations from NVIDIA Structured Data Models 0.3.0 (© 2026 NVIDIA Corporation & affiliates) and TabPFN Extensions (© 2025 Prior Labs GmbH). Those third-party portions retain their [Apache 2.0 terms](https://www.apache.org/licenses/LICENSE-2.0).
