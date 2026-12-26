<p align="center">
  <a href="https://huggingface.co/Hazuk1/Neu#classification"><img src="https://huggingface.co/Hazuk1/Neu/resolve/main/assets/classification.png" alt="Tabular Classification" width="154" height="28"></a>
  <a href="https://huggingface.co/Hazuk1/Neu#regression"><img src="https://huggingface.co/Hazuk1/Neu/resolve/main/assets/regression.png" alt="Tabular Regression" width="154" height="28"></a>
</p>

<p align="center">
  <img src="assets/neu.svg" width="100%" alt="Neu · Preview · Small core. Deep loops. A tabular foundation model from Chi-SquareLab">
</p>

<p align="center">
  <a href="https://huggingface.co/Hazuk1/Neu"><strong>🤗 Hugging Face</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Hazuk1/Neu#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#benchmark-results">Elo rankings</a>
  <br>
  <a href="https://huggingface.co/Hazuk1/Neu/resolve/main/neu-classification-preview.pt">Download classification weights (15.23 MB)</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Hazuk1/Neu/resolve/main/neu-regression-preview.pt">Download regression weights (17.71 MB)</a>
</p>

# Tabular intelligence at the edge

**Neu** takes its name from the **neutron**. Inspired by the scale of this tiny particle, we at [Chi-SquareLab](https://chi-squarelab.github.io/) designed a compact tabular foundation model for efficient inference on edge devices.

The classifier has **3.78M parameters** and the quantile regressor has **4.40M**. Both use a **Looped Transformer** that can run for one to eight passes with the same weights.

We introduce **[EvokeAttention](src/model/attention.py)** for efficient information flow across layers and loops. A single attention head weighs just **seven states per row**, even as the table grows.

> [!NOTE]
> **Research preview** · Both checkpoints were trained for **500,000 steps**. The [preliminary technical report (PDF)](report/Neu-Technical-Report.pdf) describes Neu's architecture and benchmark results. The [Hugging Face model card](https://huggingface.co/Hazuk1/Neu#quickstart) shows how to predict class probabilities, means and quantiles.

<details>
<summary>Run the classifier on CPU</summary>

The classifier supports 2 to 10 classes. After [installing the dependencies](https://huggingface.co/Hazuk1/Neu#quickstart), run this example from the repository root.

```python
from huggingface_hub import hf_hub_download
from sklearn.datasets import make_classification
from src import NeuClassifier

weights = hf_hub_download(
    repo_id="Hazuk1/Neu",
    filename="neu-classification-preview.pt",
    revision="b42daad1255aafce20e60131dfb28a82b4bc997d",
)
X, y = make_classification(
    n_samples=260, n_features=8, n_informative=5, n_classes=3, random_state=0
)
model = NeuClassifier(model_path=weights, n_estimators=1, device="cpu")
model.fit(X[:256], y[:256])
print(model.classes_)
print(model.predict_proba(X[256:]).round(3))
```

Each row contains the probabilities for one query in `model.classes_` order. If you downloaded the weights manually, pass the local path as `model_path`.

</details>

## Inside the loop

Neu uses **in-context learning** to predict targets for new rows from labeled examples in the same table. The pretrained weights stay fixed.

<img src="assets/loop.gif" width="100%" alt="One query row makes three passes through the same blocks. EvokeAttention assigns 30.2% and then 48.1% of its weight to the initial state E0. Each time, Neu adds the feedback to H3. The third pass goes directly to the regression head.">

1. The encoder runs once. Column attention finds patterns across examples, and row attention connects features within each example. Each row keeps its initial state **E0** across all passes.
2. Each of the three shared blocks produces two states, **A** after attention to the labeled rows and **H** after the feed-forward layer.
3. Between passes, [EvokeAttention](src/model/attention.py#L259) uses **H3** to query all seven states of the same row. Neu adds the weighted feedback to **H3** to start the next pass. The [final pass](src/model/icl.py#L113-L130) goes straight to the prediction head.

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

Run the [regression example](https://huggingface.co/Hazuk1/Neu#regression) through the line that creates `X, y`, then run the snippet below. With this seed, `"medium"` draws three passes. The animation follows the third query row. The benchmarks below use eight passes.

```python
import torch

model = NeuRegressor(
    model_path=weights, n_estimators=1, thinking="medium", random_state=13, device="cpu"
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

At **500,000 training steps** per model, **Neu Preview** ranked **17th of 51** on BeyondArena core2k and **22nd of 118** on TabArena v0.1 across all tasks.

| Neu Preview | BeyondArena rank | Elo | TabArena rank | Elo |
|:---|---:|---:|---:|---:|
| **All tasks** | **17 / 51** | **1210.1** | **22 / 118** | **1587.3** |
| Classification · 3.78M | 17 / 51 | 1186.9 | 28 / 116 | 1552.5 |
| Regression · 4.40M | 13 / 50 | 1274.7 | 19 / 112 | 1930.6 |

> [!IMPORTANT]
> These rankings are **unofficial estimates**. We reproduced the published integer Elo scores in a [frozen leaderboard snapshot](https://huggingface.co/spaces/TabArena/leaderboard/tree/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1) before adding Neu. We then recomputed Elo separately for each leaderboard. The all-task ranking combines both models’ split results in a single fit. Compare Elo scores within the same leaderboard.

The tables show **rank (Elo)**, sorted by all-task rank. We rank models before rounding Elo to one decimal place. Baselines use default settings unless labeled otherwise. A dash marks a model absent from that leaderboard.

<details>
<summary>BeyondArena core2k · Full rankings (51 entries)</summary>

| Model | All tasks | Classification | Regression |
|:---|---:|---:|---:|
| Causilo 1.5 | 1 (1446.5) | 1 (1424.4) | 1 (1516.8) |
| Kumo-Tabular | 2 (1429.0) | 2 (1405.9) | 2 (1501.2) |
| Kumo-Tabular-Medium | 3 (1378.4) | 5 (1357.1) | 3 (1444.0) |
| TabPFN-3.5 | 4 (1373.8) | 3 (1374.6) | 4 (1383.7) |
| Seldon | 5 (1360.0) | 4 (1368.1) | 6 (1353.7) |
| LimiX-2-1016 | 6 (1327.0) | 7 (1325.1) | 8 (1344.2) |
| Causilo | 7 (1324.7) | 8 (1321.9) | 9 (1342.5) |
| Kumo-Tabular-Small | 8 (1321.7) | 9 (1302.1) | 5 (1380.8) |
| TabPFN-3.5-Fast | 9 (1319.4) | 6 (1335.6) | 10 (1295.0) |
| Seldon-Mini | 10 (1306.8) | 11 (1294.5) | 7 (1346.7) |
| TabFM | 11 (1274.6) | 10 (1296.1) | 15 (1237.5) |
| EXAONE-Tabular | 12 (1243.2) | 12 (1244.5) | 14 (1250.9) |
| TabAbax | 13 (1238.3) | 14 (1219.7) | 11 (1292.7) |
| TabPFN-3 | 14 (1228.5) | 13 (1230.7) | 16 (1231.7) |
| RealMLP (tuned + ensembled) | 15 (1222.0) | 16 (1202.8) | 12 (1277.1) |
| LightPFN-2 | 16 (1212.0) | 15 (1208.6) | 17 (1228.9) |
| **Neu Preview** | **17 (1210.1)** | **17 (1186.9)** | **13 (1274.7)** |
| iLTM (tuned + ensembled) | 18 (1180.7) | 19 (1174.4) | 19 (1203.1) |
| TabPFN-2.6 | 19 (1172.6) | 21 (1171.6) | 22 (1183.1) |
| TabM (tuned + ensembled) | 20 (1169.6) | 22 (1167.4) | 23 (1181.9) |
| CatBoost (tuned + ensembled) | 21 (1168.2) | 23 (1165.8) | 24 (1180.5) |
| TabICLv2 | 22 (1167.3) | 20 (1174.1) | 27 (1159.4) |
| RealMLP (tuned) | 23 (1165.7) | 27 (1145.0) | 18 (1222.4) |
| iLTM (tuned) | 24 (1157.6) | 25 (1147.5) | 21 (1188.0) |
| CatBoost (tuned) | 25 (1155.8) | 24 (1155.5) | 26 (1162.7) |
| TabPack | 26 (1153.9) | 28 (1140.5) | 20 (1193.0) |
| LightGBM (tuned + ensembled) | 27 (1145.2) | 30 (1138.2) | 25 (1167.7) |
| RealTabPFN-2.5 | 28 (1138.6) | 26 (1145.4) | 30 (1129.8) |
| TabM (tuned) | 29 (1138.0) | 29 (1138.6) | 28 (1143.1) |
| TabDPT-1.3 | 30 (1121.8) | 31 (1136.5) | 36 (1094.0) |
| LightGBM (tuned) | 31 (1118.5) | 33 (1110.5) | 29 (1142.7) |
| CatBoost | 32 (1116.5) | 32 (1117.6) | 32 (1118.7) |
| XGBoost (tuned + ensembled) | 33 (1109.6) | 34 (1106.1) | 31 (1122.4) |
| TabM | 34 (1092.7) | 35 (1093.8) | 35 (1095.2) |
| XGBoost (tuned) | 35 (1089.9) | 36 (1088.5) | 34 (1096.9) |
| FirePFN | 36 (1089.1) | 18 (1181.0) | — |
| iLTM | 37 (1063.2) | 38 (1054.9) | 37 (1085.7) |
| TabSwift | 38 (1046.9) | 37 (1056.0) | 39 (1029.7) |
| RealMLP | 39 (1046.7) | 39 (1024.6) | 33 (1100.8) |
| TabDPT | 40 (1027.9) | 40 (1010.9) | 38 (1072.0) |
| XGBoost | 41 (1000.0) | 41 (1000.0) | 41 (1000.0) |
| LightGBM | 42 (989.3) | 43 (979.4) | 40 (1011.7) |
| ExtraTrees (tuned + ensembled) | 43 (985.5) | 42 (992.8) | 42 (967.5) |
| ExtraTrees (tuned) | 44 (955.4) | 45 (957.7) | 43 (948.7) |
| RandomForest (tuned + ensembled) | 45 (948.5) | 44 (958.0) | 44 (921.3) |
| RandomForest (tuned) | 46 (932.3) | 47 (937.6) | 45 (916.3) |
| Linear (tuned + ensembled) | 47 (908.2) | 46 (947.8) | 48 (798.5) |
| Linear (tuned) | 48 (875.8) | 48 (918.6) | 49 (750.7) |
| RandomForest | 49 (873.6) | 49 (889.6) | 47 (828.7) |
| ExtraTrees | 50 (864.5) | 50 (859.0) | 46 (871.5) |
| Linear | 51 (808.3) | 51 (855.5) | 50 (656.9) |

</details>

<details>
<summary>TabArena v0.1 · Full rankings (118 entries)</summary>

| Model | All tasks | Classification | Regression |
|:---|---:|---:|---:|
| Causilo 1.5 | 1 (2023.3) | 1 (1972.8) | 1 (2543.6) |
| LimiX-2-1016 | 2 (2000.4) | 2 (1962.6) | 3 (2424.1) |
| Kumo-Tabular | 3 (1970.6) | 3 (1927.0) | 2 (2430.8) |
| Kumo-Tabular-Medium | 4 (1906.7) | 5 (1874.3) | 4 (2290.8) |
| Seldon | 5 (1904.6) | 4 (1887.1) | 7 (2209.5) |
| TabSil 1.5 | 6 (1889.4) | 6 (1863.9) | 5 (2232.8) |
| TabPFN-3.5 | 7 (1862.3) | 7 (1843.7) | 8 (2166.6) |
| Inpriora | 8 (1829.1) | 8 (1792.8) | 6 (2227.8) |
| Seldon-Mini | 9 (1812.1) | 10 (1786.6) | 10 (2144.5) |
| Kumo-Tabular-Small | 10 (1795.6) | 12 (1769.2) | 11 (2130.5) |
| Lattice | 11 (1792.5) | 13 (1762.1) | 9 (2150.8) |
| TabFM | 12 (1792.4) | 9 (1790.1) | 14 (2011.3) |
| Causilo | 13 (1774.8) | 14 (1760.1) | 12 (2045.2) |
| TabPFN-3.5-Fast | 14 (1773.8) | 11 (1777.9) | 17 (1959.6) |
| Mitra-v2 | 15 (1765.7) | 15 (1759.6) | 15 (1995.0) |
| EXAONE-Tabular | 16 (1737.8) | 16 (1749.0) | 20 (1887.2) |
| TabSil | 17 (1721.9) | 17 (1705.0) | 16 (1994.7) |
| Lattice-tiny | 18 (1673.6) | 19 (1656.3) | 18 (1936.2) |
| TabAbax | 19 (1669.1) | 20 (1634.5) | 13 (2029.5) |
| TabPFN-3 | 20 (1623.6) | 22 (1620.6) | 21 (1805.3) |
| LightPFN-2 | 21 (1616.5) | 21 (1626.2) | 24 (1744.9) |
| **Neu Preview** | **22 (1587.3)** | **28 (1552.5)** | **19 (1930.6)** |
| Xiaomi-TabLDM | 23 (1584.8) | 24 (1576.9) | 22 (1787.5) |
| TabPFN-2.6 | 24 (1574.2) | 25 (1571.0) | 26 (1744.3) |
| TabICLv2 | 25 (1562.5) | 26 (1568.8) | 29 (1693.9) |
| TabH2O | 26 (1560.8) | 23 (1582.8) | 35 (1630.8) |
| RealTabPFN-2.5 (tuned + ensembled) | 27 (1560.0) | 27 (1552.9) | 25 (1744.7) |
| RealTabPFN-2.5 (tuned) | 28 (1527.5) | 29 (1534.6) | 33 (1645.7) |
| TabDPT-1.3 | 29 (1520.3) | 31 (1518.7) | 31 (1669.8) |
| TabM-A (tuned + ensembled) | 30 (1509.2) | 32 (1510.9) | 34 (1641.3) |
| FTFM | 31 (1500.1) | 18 (1704.5) | — |
| RealTabPFN-2.5 | 32 (1498.6) | 30 (1519.7) | 39 (1555.2) |
| RealMLP (tuned + ensembled) | 33 (1475.2) | 34 (1463.2) | 32 (1657.3) |
| TabDPT-Turbo | 34 (1435.1) | 39 (1419.8) | 36 (1618.9) |
| TabDPT (tuned + ensembled) | 35 (1432.3) | 46 (1392.8) | 27 (1731.8) |
| LightPFN | 36 (1422.9) | 35 (1456.3) | 54 (1415.3) |
| MLP-A (tuned + ensembled) | 37 (1422.7) | 38 (1422.1) | 41 (1541.0) |
| TabM (tuned + ensembled) | 38 (1421.6) | 36 (1438.8) | 48 (1469.2) |
| TabM-A (tuned) | 39 (1414.1) | 37 (1422.1) | 44 (1497.9) |
| RealMLP (tuned) | 40 (1408.1) | 43 (1397.5) | 38 (1565.6) |
| LightGBM (tuned + ensembled) | 41 (1406.8) | 40 (1411.5) | 45 (1495.9) |
| CatBoost (tuned + ensembled) | 42 (1398.3) | 42 (1398.7) | 43 (1502.5) |
| CatBoost (tuned) | 43 (1387.6) | 47 (1390.1) | 47 (1480.5) |
| TabDPT (tuned) | 44 (1384.9) | 61 (1341.3) | 30 (1683.7) |
| iLTM (tuned + ensembled) | 45 (1382.3) | 48 (1389.8) | 49 (1453.6) |
| FirePFN | 46 (1376.0) | 33 (1502.2) | — |
| TabM (tuned) | 47 (1372.2) | 45 (1393.1) | 59 (1394.3) |
| ModernNCA (tuned + ensembled) | 48 (1369.3) | 58 (1349.9) | 40 (1551.6) |
| ChimeraBoost (tuned + ensembled) | 49 (1365.2) | 51 (1372.3) | 50 (1437.2) |
| LightGBM (tuned) | 50 (1364.6) | 52 (1371.2) | 51 (1434.2) |
| CatBoost | 51 (1360.5) | 49 (1376.4) | 58 (1397.0) |
| TabPack | 52 (1357.9) | 62 (1341.1) | 42 (1521.2) |
| XGBoost (tuned + ensembled) | 53 (1356.5) | 53 (1362.0) | 52 (1426.3) |
| LimiX | 54 (1349.0) | 44 (1397.3) | 71 (1270.9) |
| ModernNCA (tuned) | 55 (1341.0) | 57 (1351.6) | 60 (1390.9) |
| ChimeraBoost (tuned) | 56 (1339.5) | 59 (1346.8) | 56 (1402.6) |
| xRFM (tuned + ensembled) | 57 (1335.9) | 65 (1320.2) | 46 (1484.6) |
| TabSwift | 58 (1334.7) | 63 (1337.6) | 53 (1419.5) |
| XGBoost (tuned) | 59 (1333.2) | 64 (1336.3) | 55 (1405.4) |
| TabPFNv2 (tuned + ensembled) | 60 (1332.2) | 55 (1358.2) | 64 (1337.1) |
| CTBoost (tuned + ensembled) | 61 (1326.7) | 50 (1372.5) | 73 (1247.2) |
| Mitra | 62 (1321.0) | 56 (1357.3) | 69 (1282.1) |
| TabDPT | 63 (1315.1) | 78 (1266.8) | 37 (1598.7) |
| TabICL | 64 (1305.7) | 41 (1401.8) | — |
| ChimeraBoost | 65 (1304.9) | 66 (1317.7) | 63 (1342.4) |
| MLP-A (tuned) | 66 (1299.8) | 70 (1299.1) | 61 (1385.2) |
| CTBoost (tuned) | 67 (1296.9) | 60 (1342.7) | 80 (1208.1) |
| xRFM (tuned) | 68 (1292.7) | 75 (1284.0) | 57 (1400.4) |
| TabM | 69 (1284.5) | 68 (1303.4) | 66 (1291.9) |
| iLTM (tuned) | 70 (1283.7) | 74 (1285.8) | 62 (1346.8) |
| TabPFNv2 (tuned) | 71 (1279.4) | 67 (1311.2) | 72 (1251.4) |
| BetaTabPFN | 72 (1273.6) | 54 (1359.8) | — |
| SAP-RPT-OSS | 73 (1271.1) | 72 (1291.3) | 70 (1279.8) |
| TorchMLP (tuned + ensembled) | 74 (1268.1) | 71 (1294.5) | 74 (1243.4) |
| TabM-A | 75 (1267.0) | 76 (1283.1) | 68 (1283.0) |
| EBM (tuned + ensembled) | 76 (1255.1) | 69 (1300.8) | 87 (1161.1) |
| TabPFNv2 | 77 (1251.5) | 73 (1286.0) | 82 (1200.3) |
| ModernNCA | 78 (1240.1) | 81 (1242.4) | 67 (1287.1) |
| EBM (tuned) | 79 (1221.6) | 77 (1267.0) | 93 (1117.9) |
| RealMLP | 80 (1216.6) | 85 (1228.5) | 77 (1229.8) |
| PrismBoost (tuned + ensembled) | 81 (1214.5) | 90 (1204.8) | 65 (1299.0) |
| XGBoost | 82 (1206.6) | 86 (1221.2) | 83 (1196.0) |
| MLP-A | 83 (1205.2) | 84 (1230.3) | 86 (1166.8) |
| ExtraTrees (tuned + ensembled) | 84 (1204.1) | 89 (1206.0) | 75 (1238.2) |
| TorchMLP (tuned) | 85 (1199.8) | 87 (1217.7) | 85 (1189.2) |
| FastaiMLP (tuned + ensembled) | 86 (1194.7) | 79 (1251.6) | 98 (1028.0) |
| EBM | 87 (1193.4) | 80 (1244.6) | 95 (1052.7) |
| APLR (tuned + ensembled) | 88 (1186.2) | 83 (1236.9) | 97 (1035.0) |
| TabSTAR-v1.1 | 89 (1182.0) | 88 (1207.6) | 90 (1141.7) |
| LightGBM | 90 (1182.0) | 93 (1183.0) | 79 (1217.1) |
| ExtraTrees (tuned) | 91 (1181.3) | 95 (1180.6) | 78 (1218.0) |
| PrismBoost (tuned) | 92 (1181.2) | 96 (1176.6) | 76 (1236.7) |
| CTBoost | 93 (1177.6) | 82 (1237.5) | 101 (984.4) |
| RandomForest (tuned + ensembled) | 94 (1172.3) | 94 (1180.7) | 88 (1159.6) |
| Nori-30M | 95 (1170.6) | — | 23 (1784.3) |
| Nori | 96 (1158.8) | — | 28 (1702.9) |
| APLR (tuned) | 97 (1144.4) | 91 (1192.3) | 100 (989.6) |
| RandomForest (tuned) | 98 (1138.4) | 97 (1149.4) | 92 (1123.1) |
| FastaiMLP (tuned) | 99 (1137.1) | 92 (1186.6) | 102 (980.4) |
| PrismBoost | 100 (1126.3) | 101 (1109.9) | 81 (1204.1) |
| PerpetualBooster (tuned + ensembled) | 101 (1092.3) | 104 (1068.9) | 84 (1190.7) |
| OrionMSP | 102 (1086.3) | 100 (1116.4) | — |
| iLTM | 103 (1084.5) | 98 (1142.1) | 106 (861.5) |
| APLR | 104 (1077.5) | 99 (1136.2) | 107 (850.0) |
| TorchMLP | 105 (1068.9) | 102 (1081.4) | 96 (1036.7) |
| PerpetualBooster (tuned) | 106 (1057.7) | 106 (1036.8) | 91 (1135.0) |
| xRFM | 107 (1044.8) | 110 (1012.2) | 89 (1157.3) |
| TabFlex | 108 (1011.9) | 109 (1016.6) | — |
| ExtraTrees | 109 (1010.4) | 112 (992.7) | 94 (1068.5) |
| FastaiMLP | 110 (1003.8) | 105 (1040.6) | 105 (866.3) |
| RandomForest | 111 (1000.0) | 111 (1000.0) | 99 (1000.0) |
| KNN (tuned + ensembled) | 112 (994.9) | 108 (1026.9) | 104 (897.6) |
| Linear (tuned + ensembled) | 113 (991.8) | 103 (1073.4) | 110 (455.6) |
| Linear (tuned) | 114 (952.3) | 107 (1029.9) | 111 (417.2) |
| PerpetualBooster | 115 (934.5) | 114 (931.4) | 103 (933.2) |
| KNN (tuned) | 116 (892.5) | 115 (919.6) | 108 (799.5) |
| Linear | 117 (863.6) | 113 (938.0) | 112 (198.6) |
| KNN | 118 (635.6) | 116 (576.8) | 109 (689.9) |

</details>

<details>
<summary>Evaluation protocol</summary>

| Benchmark | Classification | Regression | All tasks | Elo 1000 |
|:---|---:|---:|---:|:---|
| BeyondArena core2k | 98 datasets · 1,446 splits | 44 datasets · 554 splits | 142 datasets · 2,000 splits | XGBoost |
| TabArena v0.1 | 38 datasets · 594 splits | 13 datasets · 222 splits | 51 datasets · 816 splits | RandomForest |

We compared models on the same official splits using **1 − ROC AUC** for binary classification, **log loss** for multiclass classification and **RMSE** for regression. Each dataset received equal weight, divided equally among its splits. Neu completed every split.

We used eight ensemble members, eight passes and seed 0. We kept all test rows and capped the training context at 200,000 rows per member for regression only. The original evaluation pipeline used different preprocessing and ensembling from the native Neu estimators.

</details>

<details>
<summary>Regression checkpoint progression</summary>

We evaluated each regression checkpoint separately against the same opponents within each benchmark. The classification and all-task results above cover the final checkpoint only.

| Training steps | BeyondArena rank | Elo | TabArena rank | Elo |
|---:|---:|---:|---:|---:|
| 50,000 | 25 | 1164.1 | 38 | 1555.7 |
| 125,000 | 19 | 1198.0 | 30 | 1677.2 |
| 250,000 | 14 | 1248.9 | 23 | 1779.1 |
| 375,000 | 13 | 1261.3 | 19 | 1895.4 |
| **500,000** | **13** | **1274.7** | **19** | **1930.6** |

The preview checkpoint, `neu-regression-preview.pt`, contains the 500,000-step weights in Neu's native format.

</details>
