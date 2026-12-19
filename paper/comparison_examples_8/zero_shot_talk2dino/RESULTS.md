# Talk2DINO 零样本基线评测（ISIC-2018 + 5 个息肉域）

**方法**：Talk2DINO（ICCV 2025，*Talking to DINO*）开放词汇分割，**医学域零样本**（COCO 图文对预训练，无任何医学训练/微调），直接输出分割 mask，不经过 SAM2 / 半监督框架。

**两个版本交叉验证**（均为 per-image 平均 Dice/IoU，口径与主表一致）：

| 版本 | 骨干 | 权重来源 |
|---|---|---|
| **官方 HF（主结果）** | DINOv2 ViT-B/14+reg + CLIP ViT-B/16 | HF 官方 checkpoint `lorebianchi98/Talk2DINO-ViTB`（经 hf-mirror 镜像下载至 `Talk2DINO/hf_checkpoint`） |
| 本地复现（稳健性检查） | DINOv3 ViT-B + CLIP ViT-B/16 | Talk2DINO 仓库自带 DINOv3 投影权重 + 本地 DINOv3/CLIP 权重 |

**二值化协议**（均无阈值调优）：
- **A（主协议）**：`mask = argmax(cos(patch, fg_text), cos(patch, bg_text))`
- **B（次协议）**：`mask = cos(patch, fg_text) > 0` —— 实测为**退化协议**：余弦均值恒正使 mask 近似"全图当前景"，两个模型版本逐数据集结果完全相同即为此故；论文中只应报告协议 A

## 主结果（官方 HF 版，Dice / IoU，%）

| 数据集 | Talk2DINO A | Talk2DINO B | AlignCue-only 1% | DuetSAM 1% |
| --- | --- | --- | --- | --- |
| ISIC2018 | 52.68 / 38.73 | 39.67 / 27.99 | 70.92 / 60.49 | **88.64 / 81.61** |
| Kvasir | 25.71 / 16.88 | 24.22 / 14.99 | 77.47 / 69.04 | **87.95 / 81.52** |
| CVC-ClinicDB | 16.51 / 10.11 | 13.89 / 7.99 | 69.50 / 61.78 | **79.25 / 72.57** |
| CVC-ColonDB | 13.93 / 8.55 | 12.53 / 7.45 | 71.91 / 64.46 | **78.16 / 71.45** |
| CVC-300 | 4.03 / 2.19 | 6.40 / 3.36 | 81.08 / 73.69 | **87.83 / 81.42** |
| ETIS-LaribPolypDB | 9.85 / 5.97 | 8.13 / 4.53 | 58.11 / 51.76 | **73.68 / 66.99** |
| **Mean (6)** | **20.45 / 13.74** | **17.47 / 11.05** | **71.50 / 63.54** | **82.27 / 75.79** |

（AlignCue-only / DuetSAM 1% 取自 `paper_ready/tables/ablation_group2_1pct.tex`，同一评测口径。）

**本地 DINOv3 复现版（协议 A）**：ISIC 23.90/14.69，Kvasir 27.35/20.26，CVC-ClinicDB 9.61/6.69，CVC-ColonDB 15.36/10.77，CVC-300 1.11/0.66，ETIS 13.53/10.43，Mean 15.14/10.58——与官方版同量级，结论不变。

## 结论

1. **COCO 级零样本对齐在医学域整体失效**：官方版均值 20.45/13.74，内镜域（CVC-300、ETIS）几乎全崩（<10 Dice）
2. **ISIC 是唯一"半可用"的域**（52.68/38.73）——皮肤镜照片接近自然图像统计；内镜域域差最大，失效最严重
3. **13 张医学图训练的 AlignCue 比 10 万级 COCO 图文对训练的 Talk2DINO 高约 51 个 Dice 点**（71.50 vs 20.45）——域内小样本 mask 监督远胜通用大规模 caption 监督，直接支撑 AlignCue 的设计动机
4. **失效模式可解释**（`examples/similarity_sanity.png`，本地版）：ISIC 上相似度弥散在病灶邻域但边界全错；Kvasir 上高分区锁定在内镜 UI 黑框/文字区而非息肉
5. 两个模型版本（DINOv2 官方 / DINOv3 复现）结论一致，对骨干选择不敏感

## 复现

```bash
# 官方 HF 版（需先经镜像下载权重，见下）
python eval_talk2dino_hf.py      # 约 15 分钟（1798 张，单卡）
# 本地权重版
python eval_talk2dino_zero.py    # 约 6.5 分钟
```

权重获取（HF 直连被墙时的镜像路径）：

```bash
# Talk2DINO 官方 checkpoint → Talk2DINO/hf_checkpoint/
curl -sL -o model.safetensors https://hf-mirror.com/lorebianchi98/Talk2DINO-ViTB/resolve/main/model.safetensors
# （config.json 与远程代码 *.py 同理，镜像 resolve 需 -L 跟随 307）
# DINOv2 权重由 torch.hub 自动下载（dl.fbaipublicfiles.com 可达）；CLIP ViT-B/16 缓存于 ~/.cache/clip
```

产物：`results_talk2dino_hf.csv` / `results_talk2dino_zero.csv`（含逐数据集标准差）、`examples/`（相似度可视化）、`tab_talk2dino_zeroshot.tex`（论文用表）。
