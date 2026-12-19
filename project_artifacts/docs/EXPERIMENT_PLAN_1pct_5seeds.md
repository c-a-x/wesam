# DuetSAM vs 11 基线：1% × 5 种子实验计划（协议与预算均已确认）

更新时间：2026-11-09
协议状态：**已确认**（Polyp 合并、ACDC per-class 新划分、**不跑 JSRT**）
预算状态：**已确认方案 B**（统一 2000 迭代，约 2.5 天）
训练种子：**1337 / 42 / 2024 / 2025 / 2026**（新增 4 个为 42、2024、2025、2026）

---

## 1. 基准与作废范围

| 项目 | 说明 |
|---|---|
| 基准表 | `results_tables.html`（seed 1337，12 方法，原生分辨率 Dice/IoU） |
| 作废 | v2 队列 `queue_v2_20261105` 中 seed 1337 的 **Kvasir 组全部结果**（Kvasir-only 810，与 Polyp 合并协议不符） |
| 剔除 | **JSRT 全部列与结果**，后续不再运行 |
| 保留 | v2 队列 seed 1337 的 ISIC / BUSI 训练产物仅作参考，不作为最终表数据 |

**重要**：`results_tables.html` 里 11 个基线的 5 个息肉列同样是 Kvasir-only 跑出来的，按已确认协议也必须重跑；只有 DuetSAM 的息肉列（1305 协议）是对的。

---

## 2. 已确认协议

| 项目 | 取值 |
|---|---|
| 标注预算 | 1% |
| 标注种子 | **1337**（5 个训练种子共用同一份标注名单） |
| 训练种子 | **1337 / 42 / 2024 / 2025 / 2026** |
| Polyp 组 | 训练 Kvasir 810 + ClinicDB 495 = **1305**；验证 90 + 55 = **145** |
| ISIC / BUSI | 官方划分，不重抽 |
| ACDC 划分 | 分层 70/10/20：每组 14/2/4，`split_seed=3407`，隔离 patient074 |
| 训练组（6 个） | ISIC、Polyp、BUSI、ACDC-RV、ACDC-MYO、ACDC-LV |
| 测试集（10 个） | ISIC2018；Kvasir / CVC-ClinicDB / CVC-ColonDB / CVC-300 / ETIS；BUSI；ACDC-RV；ACDC-MYO；ACDC-LV |
| 结果形式 | mean ± std（ddof=1），n=5，不报 best-of-5 |

ACDC 旧编号划分（001–070 / 071–080 / 081–100）全部弃用。JSRT 不再出现在任何表中。

---

## 3. 任务清单

总计：12 方法 × 6 组 × 5 种子 = **360 个训练 + 360 个评测**。

### 方案 A：保持 30000 迭代（复用 1337 的 ISIC/BUSI）

| 阶段 | 任务 | 训练数 |
|---|---|---|
| A1 | 11 基线 × Polyp(1305) × seed 1337 | 11 |
| A2 | 11 基线 × ACDC 三组 × seed 1337 | 33 |
| A3 | SynFoC × BUSI × seed 1337（ISIC/Polyp 已有） | 1 |
| A4 | DuetSAM × ACDC 三组 × seed 1337 | 3 |
| A5 | 12 方法 × 6 组 × 4 个新种子（42/2024/2025/2026） | 288 |
| | **合计** | **336** |

### 方案 B：统一降到 2000 迭代（全部重跑）

| 阶段 | 任务 | 训练数 |
|---|---|---|
| B1 | 12 方法 × 6 组 × 5 种子 | **360** |

方案 B 下 1337 的旧结果全部作废，包括 HTML 里能用的 ISIC/BUSI。

---

## 4. 轮数（训练预算）

### 方案 A：30000 迭代

| 方法 | 设置 |
|---|---|
| UA-MT / URPC / DTC / MC-Net / BCP | 30000 iter，batch 12（ISIC）/ 8（其他） |
| KnowSAM | 30000 iter，mixed 12000，batch 8（4+4） |
| CPC-SAM / CPAC-SAM | 30000 iter，batch 8（4+4），`save_interval=0` |
| SynFoC | 30000 iter，`num_eval_iter=500`，img 256 |
| SAMed / H-SAM | 150 epoch，batch 4，仅标注子集 |
| DuetSAM | 10 epoch，batch 4 |

### 方案 B：2000 迭代

| 方法 | 设置 |
|---|---|
| UA-MT / URPC / DTC / MC-Net / BCP | 2000 iter，`eval_every=500` |
| KnowSAM | 2000 iter，mixed 800，batch 8（4+4），`val_interval=500` |
| CPC-SAM / CPAC-SAM | 2000 iter，batch 8（4+4），`save_interval=0` |
| SynFoC | 2000 iter，`num_eval_iter=500`，img 256 |
| SAMed / H-SAM | 150 epoch（本身仅 150–900 步，不受削减影响） |
| DuetSAM | 10 epoch（10 个全量 pass） |

预算对齐检查（全量数据集遍历次数）：

| | ISIC | Polyp | BUSI | ACDC-RV | MYO | LV |
|---|---|---|---|---|---|---|
| 基线 @2000 iter | 9.3 | 12.3 | 37.1 | 14.9 | 12.6 | 12.8 |
| DuetSAM @10 epoch | 10 | 10 | 10 | 10 | 10 | 10 |

同量级，方案 B 的预算公平性更好。

---

## 5. 时间估算

| 方案 | 训练 | 评测 | 合计 | 4 槽 | 共享 2.66 槽 |
|---|---|---|---|---|---|
| A（30000） | ~1793 GPU-h | ~67 | **~1896 GPU-h** | **19.8 天** | 29.7 天 |
| B（2000） | ~167 GPU-h | ~72 | **~239 GPU-h** | **2.5 天** | 3.7 天 |
| B 且 CPAC 只跑 1 种子 | ~119 GPU-h | ~65 | ~184 GPU-h | **1.9 天** | 2.9 天 |

方案 A 与 3 天期限冲突，除非延期。

---

## 6. 执行前必须完成的工程项

| 项 | 说明 | 预估 |
|---|---|---|
| 新 run_dir + 过滤 manifest | 只含 1% 作业，避开原队列“660 格全完成才允许评测”的门槛 | 0.5 h |
| Polyp 组定义 | v2 目前 Kvasir 组只读 Kvasir；需改为 Kvasir+ClinicDB（1305/145） | 1 h |
| ACDC 新划分 | 用 `OATS/round2/data/split_stratified.json`，已有 | 0 |
| DuetSAM 适配器 | 输出与队列一致的 checkpoint + `train_complete.json`，支持 6 组 | 半天 |
| 评测扩展 | 10 个测试集，Polyp 组展开 5 个；SynFoC 只有 Dice 无 IoU | 1 h |
| 移除 JSRT | 从 manifest、评测清单、汇总脚本中删除 | 0.5 h |

---

## 7. 执行顺序

1. 完成第 6 节工程项；
2. 跑 2 个 smoke（ISIC 1%，SAMed + BCP），确认 2000 迭代的验证 Dice 与 30000 的差距 < 3–5 点；
3. 按方案 B 全量启动 360 个训练；
4. 训练全部完成后统一评测 360 格；
5. 汇总 5 种子 mean ± std，生成 CSV + LaTeX 三线表。

---

## 8. 验收标准

- [ ] 360 个训练格全部完成，无 stuck；
- [ ] 360 个评测格完成，每个 summary 的测试集数量与冻结清单一致；
- [ ] 所有格子共享 `label_seed=1337`、`split_seed=3407`、同一 `protocol_fingerprint`；
- [ ] Polyp 组训练集为 1305，1% 标注为 13 张；
- [ ] ACDC 为分层划分，测试集三组均覆盖 5 个病种；
- [ ] 主表无旧 ACDC 合并列、无跨预算混用、无 JSRT 列；
- [ ] 输出 5 种子 mean ± std，不报 best-of-5。

---

## 9. 交付物

| 文件 | 内容 |
|---|---|
| `results_1pct_5seeds.csv` | 10 测试集 × 12 方法 × 5 种子逐格结果 |
| `results_1pct_5seeds_mean_std.csv` | 均值 ± 标准差 |
| `results_1pct_5seeds.tex` | 论文三线表 |
| `run_manifest.json` | 种子、预算、划分、代码哈希 |

---

## 10. 已确认项

| 项目 | 结论 |
|---|---|
| 训练预算 | **方案 B：统一 2000 迭代**，`eval_every=500`；SAMed/H-SAM 保持 150 epoch；DuetSAM 保持 10 epoch |
| 训练种子 | **1337 / 42 / 2024 / 2025 / 2026**，新增的 4 个为 **42、2024、2025、2026** |
| 标注种子 | 固定 **1337**，5 个训练种子共用同一份标注名单 |
| 1337 处理 | 视为开发种子，纳入 5 种子均值，并在表注披露；同时单独报告 {42, 2024, 2025, 2026} 的 4 种子均值 |
| JSRT | 移除，不再出现于任何表 |

种子列表在 2026-11-05 建立 manifest 时已写入，早于任何测试结果，属于预注册，不构成按结果挑种子。
