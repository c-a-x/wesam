# DuetSAM 目录清理 Spec

## 背景（实测）

- `/datanas01/nas01/Student-home/2024U/YBC/DuetSAM` 合计约 292G：
  `output_current` 243G、`Data` 28G、`assets` 14G、`ablation` 3.6G、`checkpoints` 3.3G。
- NAS `21T` 已用 99%，仅剩 223G。
- 当前论文产物 `comparison_examples_8`（tex / figures / paper_ready / line_charts）只引用 6 个 `output_current` 目录。
- 根目录 36 个 `.py`，其中 19 个为一次性 probe/sweep/eval；`scripts/` 122 项，绝大多数为 7–9 月一次性队列脚本。
- 大目录冗余来源已定位：`three_stage_ablation_20260818` 18 个 `best-student.pth` 占 15.1G；`nested_budget_control_20260823` 12 个占 10.1G；`wesam` 9.5G 中 9.3G 是 `.pth`；`polyp_increment_20260919` 15G 中 8583 个 `.npy`。真实指标文件（csv/json/log/png）总计仅几十 MB。

## 目标

1. 回收约 150G 磁盘（历史 run 的 checkpoint 与 npy 缓存）。
2. 根目录收敛为“核心代码 + 文档 + 归档”，`scripts/` 只保留当前在用的十来个脚本。
3. 保留全部可复现论文结果所需的指标、日志、图表与 tex。

## 非目标

- 不动 `Data/`、`assets/`、`checkpoints/`、`ablation/`、`DuetSAM/patent/`、`YBC/CPAC-SAM`、`YBC/experiments`。
- 不删除 `comparison_examples_4`（历史指标源）、`comparison_examples_8`（论文版）。
- 不修改任何训练/评测代码逻辑。
- 不恢复此前暂停的 5 个 SSL 方法训练队列。

## 已确认决策

| 项 | 决策 |
|---|---|
| 清理力度 | 代码清理 + `output_current` 瘦身（删除历史目录 `*.pth`/`*.pt`/`*.npy`，保留指标/图/日志） |
| 执行前快照 | 先 `git commit` 一次完整快照 |
| 历史整目录 | 不整目录删除，只删大体积权重与缓存 |

## 变更清单

### P0 快照提交
- 位置：`/datanas01/nas01/Student-home/2024U/YBC/DuetSAM`（git 仓库，HEAD `0736e9e`）
- 命令：`git add -A && git commit -m "chore: snapshot before directory cleanup"`
- 已确认 `.gitignore` 覆盖 `output_*/`、`checkpoints/`、`Data/`、`assets/{CLIP,DINO}`、`*.pth`、`*.pt`、`*.log`，不会把 243G 纳入版本库。
- 当前未跟踪但必须入库的核心文件：`sam1_model.py`、`run_medical_manifest.py`、`export_test_predictions_v5.py`、`datasets/{ACDC,BUSI,JSRT}.py`、`icecream.py`、`configs/sam2.1`（符号链接）。

### P1 直接删除（预计约 32M）
| 路径 | 说明 |
|---|---|
| `DuetSAM/**/__pycache__`（32 处，排除 `output_current`） | 字节码缓存 |
| `DuetSAM/.idea/` | IDE 配置 36K |
| `DuetSAM/export_medical.log`、`DuetSAM/export_perclass.log` | 一次性导出日志 550B |
| `DuetSAM/codex.tar.gz` | 8 月打包快照 536K |
| `DuetSAM/comparison_examples_{1,2,3,5,6,7}/` | 历史版本，共约 31M |

保留：`comparison_examples_4`（`metrics.csv` 被 `make_comparison_figures.py` 等引用）、`comparison_examples_8`。

### P2 归档（不省磁盘，只收敛结构）
新建 `DuetSAM/archive/legacy_probes/`，迁入 21 个一次性脚本：
`bg_point_probe.py`、`box_probe.py`、`multipoint_probe.py`、`topk_net_probe.py`、`self_repair_probe.py`、`sweep_prompt_fusion.py`、`sweep_stream_bounded.py`、`sweep_stream_logits.py`、`summarize_stream_points.py`、`evaluate_prompt_fusion.py`、`evaluate_prompt_fusion_stream.py`、`evaluate_polyp_increment.py`、`reevaluate_polyp_logits.py`、`eval_frozen_gt_point.py`、`eval_ifp_head_only.py`、`make_comparison_figures.py`、`pseudolabel_diag.py`、`export_acdc_perclass.py`、`export_medical_datasets.py`、`run_ifp_semisup_isic.py`、`run_ifp_semisup_kvasir.py`

新建 `DuetSAM/docs/`，迁入 8 个文档：
`AGENTS.md`、`CLAUDE.md`、`PREPARE.md`、`IFP_WESAM_SEMISUP_METHOD.md`、`ISSUES_AND_FIX_PLAN.md`、`PROJECT_ARCHITECTURE_FOR_FIGURES.md`、`RESEARCH_REVIEW_20260930.md`、`组会汇报_DuetSAM_2026-10-13.md`
（`README.md`、`INSTALL.md`、`LICENSE`、`requirements.txt` 留根。）

`DuetSAM/scripts/`：保留 12 个当前脚本，其余移入 `scripts/archive/`。
- 保留：`select_clean_examples8.py`、`select_comparison_examples.py`、`make_examples8_montages.py`、`organize_ablation1_raw_masks.py`、`export_polyp_no_semisupervised_pending.sh`、`move_isic_gt_oracle_when_complete.sh`、`generate_ablation_1pct_fixed_tex.py`、`generate_ablation_oneshot_tex_fixed.py`、`plot_prompt_budget_curves.py`、`plot_prompt_budget_curves_fair.py`、`cont_guard.sh`、`write_ablation_tex.py`
- 移动规则：git 已跟踪文件用 `git mv`（保留历史），未跟踪文件用 `mv`。
- 已知副作用：归档脚本若以 `Path(__file__).parents[1]` 定位项目根，移动后路径会失效；这些均为历史一次性脚本，不再运行，记录在 `scripts/archive/README.txt`。

### P3 output_current 瘦身（预计回收约 150G）
保留完整（12 个，不做任何删除）：
`fair_ablation_1pct_fixed_seed1337`、`fair_ablation_10pct_seed1337_rerun`、`fair_budget_matched_20260919`、`fair_full_drop01_s1337`、`fair_5shot_drop01_s1337`、`isic_dropout_sweep`、`fair_ablation_supplement_20260923`、`fair_ablation_supplement_20261001`、`medical_acdc_jsrt_busi_10pct_seed1337`、`acdc_perclass_10pct_seed1337`、`nnunet_external_eval`、`gt_prompt_ablation_s1337`

其余 71 个目录：删除 `*.pth`、`*.pt`、`*.npy` 三类文件，保留 `*.csv`、`*.json`、`*.log`、`*.png`、`*.txt`、`EXPERIMENT_INFO.txt`。
典型受影响目录：`three_stage_ablation_20260818`、`nested_budget_control_20260823`、`wesam`、`polyp_increment_20260919`、`prompt_fusion_stream_test_20260919`、`isic_fast_screen`、`remaining_experiments`、`fair_ablation_10pct_seed1337`、`fair_ablation_1shot_seed1337`、`fair_ablation_1pct_1shot_seed1337` 等。

## 保留清单（禁止删除）
`model.py`、`sam1_model.py`、`sam_lora.py`、`losses.py`、`adaptation.py`、`run_semisup_manifest.py`、`run_polyp_manifest.py`、`run_medical_manifest.py`、`export_test_predictions.py`、`export_test_predictions_v5.py`、`run_direct_sam2_prompt_ablation.py`、`run_ifp_direct_sam2_ablation.py`、`run_ifp_supervised_ablation.py`、`run_gt_oracle_full.py`、`icecream.py`、`sam2/`、`configs/`、`datasets/`、`utils/`、`ifp_alignment/`、`tools/`、`asserts/`、`checkpoints/`、`Data/`、`assets/`、`ablation/`、`patent/`、`comparison_examples_4`、`comparison_examples_8`、`output_current` 保留清单、`docs/`。

## 验证步骤
1. 执行前后 `du -sh output_current` 与 `df -h /datanas01/nas01` 对比，回收量 ≥ 140G。
2. `ls DuetSAM` 根目录只剩 15 个 `.py` + 文档 + 数据目录 + `archive/`。
3. `find DuetSAM/comparison_examples_8 -type f | wc -l` 与执行前一致。
4. `git -C DuetSAM status --porcelain` 无残留（除归档移动）。
5. 核心入口存在性：`model.py`、`sam1_model.py`、`run_semisup_manifest.py`、`run_polyp_manifest.py`、`run_medical_manifest.py` 均可读且 `python -c "import ast; ast.parse(open(f).read())"` 通过。
6. `find DuetSAM/output_current -name "*.pth" | grep -v <keep 列表>` 为空。

## 回滚
- 代码/脚本/文档：`git checkout <snapshot-commit> -- .` 或 `git revert`，可完整恢复。
- 已删除的 `*.pth`/`*.npy` 与 `codex.tar.gz`、`comparison_examples_1–7`：**不可恢复**，需重训或重新生成。

## 风险
1. 历史目录 checkpoint 删除后，若后续要复用其权重做定性图或再推理，只能重训。
2. 归档脚本路径语义变化，不能在原位置直接运行。
3. `comparison_examples_4` 被多个历史脚本引用，故保留而非删除。
