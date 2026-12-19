# DuetSAM 清理 Tasks

对应 spec：`DuetSAM/project_artifacts/docs/CLEANUP_SPEC_DuetSAM.md`

| ID | 任务 | 命令要点 | 验收标准 |
|---|---|---|---|
| [x] T0 | 清理前基线记录 | `du -sh DuetSAM/output_current`、`df -h /datanas01/nas01`、`find DuetSAM/comparison_examples_8 -type f \| wc -l` | 三个基线数值写入执行日志 |
| [x] T1 | git 快照提交 | `cd DuetSAM && git add -A && git commit -m "chore: snapshot before directory cleanup"` | `git log -1` 可见新 commit；`git status` 干净 |
| [x] T2 | 删除缓存与临时文件 | 删 32 处 `__pycache__`、`.idea/`、两个 `.log`、`codex.tar.gz` | 目标路径均不存在；回收约 1.2M |
| [x] T3 | 删除旧 comparison_examples | 删 `comparison_examples_{1,2,3,5,6,7}` | 仅剩 `_4`、`_8`；回收约 31M |
| [x] T4 | 归档一次性脚本 | 建 `archive/legacy_probes/`，迁入 21 个脚本（tracked 用 `git mv`） | 根目录 `.py` 由 36 降至 15 |
| [x] T5 | 归档文档 | 建 `docs/`，迁入 8 个 md | 根目录仅留 `README.md`、`INSTALL.md` |
| [x] T6 | 归档 scripts | 建 `scripts/archive/`，迁入除 12 个保留项外的全部文件，并写 `README.txt` | `scripts/` 顶层 ≤ 15 项 |
| [x] T7 | output_current 瘦身 | 对 12 个保留目录之外的目录执行 `find <dir> -type f \( -name "*.pth" -o -name "*.pt" -o -name "*.npy" \) -delete` | 保留目录外无 `.pth/.pt/.npy`；回收 ≥ 140G |
| [x] T8 | 验证与报告 | 复跑 T0 三项指标；检查 `git status`；核对 5 个核心入口 `ast.parse` | 回收量 ≥ 140G；产出前后对比表 |

执行顺序：T0 → T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8。

依赖：T1 必须在 T2 之前；T7 与 T2–T6 无依赖，可最后执行。
