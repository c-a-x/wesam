#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在专利交底书“有益效果”部分插入对比实验表、消融表（仅 ETIS）与定性对比图。"""
import copy
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

SRC = Path("/tmp/patent.docx")
ARTIFACTS = Path(__file__).resolve().parents[1]
OUT = ARTIFACTS / "patent_figures" / "一种基于图文对齐提示点的半监督图像分割方法及系统（含对比与消融实验）.docx"
FIG = ARTIFACTS / "patent_figures" / "fig4_qualitative_6datasets.png"

# ---------------------------------------------------------------- 数据（来自上传 PDF 的 Table 5 / Table 3、Table 4）
DS = ["ISIC-2018", "Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]
GROUPS = [
    ("非 SAM 系半监督方法", ["UA-MT", "DTC", "URPC", "BCP", "MC-Net"]),
    ("SAM 系半监督方法", ["CPC-SAM", "H-SAM", "SAMed", "KnowSAM"]),
    ("本申请", ["本方法"]),
]
# 方法 -> {数据集: (1% Dice, 1% IoU, 10% Dice, 10% IoU)}
CMP = {
    "UA-MT":   [(40.64, 28.66, 42.67, 30.12), (30.60, 22.98, 48.14, 37.90),
                (29.32, 22.54, 29.96, 23.01), (8.60, 5.64, 15.30, 10.94),
                (4.63, 2.92, 5.64, 4.01), (4.00, 2.72, 15.34, 11.76)],
    "DTC":     [(38.37, 27.02, 47.83, 34.47), (20.78, 12.75, 8.10, 4.76),
                (14.54, 8.97, 5.21, 2.97), (16.76, 10.31, 7.93, 4.69),
                (10.66, 5.80, 3.81, 2.00), (11.50, 6.74, 4.75, 2.56)],
    "URPC":    [(41.06, 28.99, 47.72, 34.26), (41.96, 32.66, 56.22, 45.33),
                (25.99, 20.05, 42.62, 33.68), (15.62, 10.85, 25.01, 19.10),
                (10.13, 7.58, 16.83, 12.60), (6.20, 4.49, 12.97, 10.00)],
    "BCP":     [(76.37, 67.20, 82.10, 73.73), (74.82, 66.28, 84.03, 77.26),
                (67.39, 59.12, 80.71, 74.36), (46.79, 39.03, 59.08, 50.94),
                (56.00, 47.33, 73.58, 65.69), (25.61, 20.62, 34.59, 29.34)],
    "MC-Net":  [(63.34, 52.13, 76.63, 67.97), (33.61, 23.76, 73.53, 63.39),
                (8.55, 5.77, 68.19, 60.67), (2.89, 1.82, 34.45, 26.48),
                (3.20, 1.82, 38.66, 27.61), (12.15, 8.56, 17.75, 13.98)],
    "CPC-SAM": [(82.84, 72.42, 87.70, 80.24), (68.03, 56.08, 84.01, 76.04),
                (47.51, 36.68, 69.07, 61.28), (39.70, 30.98, 59.78, 52.69),
                (61.30, 49.25, 81.74, 74.45), (25.41, 20.17, 44.56, 39.31)],
    "H-SAM":   [(86.39, 78.88, 87.89, 81.09), (74.96, 66.40, 81.10, 73.19),
                (56.68, 48.92, 57.00, 49.39), (45.35, 38.99, 53.86, 47.04),
                (72.05, 63.44, 73.88, 67.23), (31.27, 26.56, 29.86, 26.22)],
    "SAMed":   [(86.28, 78.62, 88.06, 80.67), (66.95, 56.63, 83.35, 75.70),
                (52.02, 43.45, 71.33, 63.93), (40.18, 34.22, 60.13, 53.92),
                (67.80, 59.21, 82.07, 76.27), (30.19, 25.09, 42.94, 38.23)],
    "KnowSAM": [(84.48, 76.19, 87.21, 79.76), (72.98, 62.69, 80.05, 72.60),
                (59.48, 50.56, 73.50, 66.14), (47.64, 38.79, 51.69, 44.43),
                (62.56, 53.81, 67.07, 58.95), (26.30, 20.42, 29.70, 25.41)],
    "本方法":    [(87.49, 80.23, 88.60, 81.54), (86.88, 80.23, 86.69, 80.34),
                (79.81, 72.96, 81.58, 75.38), (76.67, 69.74, 78.37, 71.11),
                (86.56, 80.19, 88.46, 81.67), (71.06, 64.45, 74.35, 67.35)],
}
ABL = [
    ("图文对齐模块（仅提示点，基座冻结不训练）", (58.61, 52.28, 57.59, 51.26)),
    ("师生半监督自训练模块（不输入提示点）", (47.74, 41.98, 69.79, 62.95)),
    ("本方法（两模块组合）", (71.06, 64.45, 74.35, 67.35)),
]

# ---------------------------------------------------------------- 文本
CAP1 = ("[0026]  表1  本方法与现有方法在六个测试集上的定量对比结果"
        "（1% 标注，单位：%）")
AN1 = ("[0027]  由表1可见，在仅使用 1% 有标注样本的条件下，本方法在 ISIC-2018、Kvasir、"
       "CVC-ClinicDB、CVC-ColonDB、CVC-300 与 ETIS-LaribPolypDB 六个测试集上的 Dice 分别为 87.49%、86.88%、"
       "79.81%、76.67%、86.56% 与 71.06%，均为同表所有方法中的最优值；与各测试集上表现最好的对比方法相比，"
       "Dice 分别提升 1.10 个百分点（较 H-SAM 的 86.39%）、11.92 个百分点（较 H-SAM 的 74.96%）、"
       "12.42 个百分点（较 BCP 的 67.39%）、29.03 个百分点（较 KnowSAM 的 47.64%）、14.51 个百分点"
       "（较 H-SAM 的 72.05%）与 39.79 个百分点（较 H-SAM 的 31.27%）；六个测试集的平均 Dice 为 81.41%，"
       "较平均性能最好的对比方法 H-SAM（61.12%）提升 20.29 个百分点。在跨中心域偏移最严重的 "
       "ETIS-LaribPolypDB 与 CVC-ColonDB 上，UA-MT、DTC、URPC、MC-Net 等对比方法的 Dice 均低于 20%，"
       "而本方法仍保持在 70% 以上，说明其提示点生成机制不依赖目标域与训练域的分布一致性，"
       "在严重分布偏移下仍能稳定定位目标。")
CAP2 = ("[0028]  表2  本方法与现有方法在六个测试集上的定量对比结果"
        "（10% 标注，单位：%）")
AN2 = ("[0029]  由表2可见，标注预算提高到 10% 后，本方法在六个测试集上的 Dice 分别为 88.60%、86.69%、"
       "81.58%、78.37%、88.46% 与 74.35%，仍全部为同表最优；与各测试集最优对比方法相比分别提升 0.54 个百分点"
       "（较 SAMed 的 88.06%）、2.66 个百分点（较 BCP 的 84.03%）、0.87 个百分点（较 BCP 的 80.71%）、"
       "18.24 个百分点（较 SAMed 的 60.13%）、6.39 个百分点（较 SAMed 的 82.07%）与 29.79 个百分点"
       "（较 CPC-SAM 的 44.56%）。六个测试集平均 Dice 为 83.01%，较平均性能最好的对比方法 SAMed（71.31%）"
       "提升 11.70 个百分点。对比表1与表2可见，UA-MT、URPC、CPC-SAM、H-SAM、SAMed、BCP、KnowSAM 与 MC-Net "
       "八个对比方法的平均 Dice 随标注增加上升 2.81 至 30.92 个百分点，而本方法仅上升 1.60 个百分点，"
       "说明本方法在 1% 的极低标注预算下已接近其自身可达性能，对标注量的依赖显著低于现有方法。")
CAP3 = ("[0030]  表3  本方法关键组成模块在 ETIS-LaribPolypDB 上的消融结果（单位：%）")
AN3 = ("[0031]  由表3可见，在跨中心难度最大的 ETIS-LaribPolypDB 测试集上，仅使用图文对齐模块、"
       "不进行任何训练时，1% 标注下的 Dice 为 58.61%；仅使用师生半监督自训练模块、不输入提示点时，"
       "Dice 为 47.74%；两者组合（本方法）的 Dice 达到 71.06%，较前者提升 12.45 个百分点、"
       "较后者提升 23.32 个百分点。在 10% 标注下，三者 Dice 分别为 57.59%、69.79% 与 74.35%，"
       "组合方案较仅提示点提升 6.76 个百分点、较仅半监督自训练提升 4.56 个百分点。上述结果表明："
       "图文对齐模块在不训练的情况下即可提供有效的目标定位，师生半监督自训练模块在标注稍多时可独立取得"
       "较好结果，而二者组合在两种标注预算下均取得最优性能，两个模块互补、缺一不可。")
CAP4 = ("[0032]  图4  本方法与现有方法在六个测试集上的分割结果可视化对比"
        "（1% 标注；每行对应一个测试集，第一列为输入图像，其后依次为九种对比方法与本方法的预测结果，"
        "最后一列为真实掩膜；蓝色区域为预测掩膜，绿色区域为真实掩膜）")
AN4 = ("[0033]  由图4可见，DTC、URPC 在 Kvasir、CVC-ClinicDB、CVC-ColonDB、CVC-300 等测试集上出现明显"
       "过分割，预测区域显著超出真实目标；MC-Net 在 ISIC-2018、CVC-ColonDB 上仅覆盖目标的一小部分；"
       "而本方法的预测掩膜在目标边界、小目标与低对比度目标上均与真实掩膜最为接近，未出现明显的"
       "过分割或漏分割，定性结果与表1、表2的定量结果一致。")


# ---------------------------------------------------------------- 工具
def set_run_font(run, size=10.5, bold=False, ea="宋体"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = "Times New Roman"
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    rf.set(qn("w:eastAsia"), ea)
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")


def cell_text(cell, text, size=7.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(0), Pt(0)
    pf.line_spacing = 1.0
    set_run_font(p.add_run(text), size=size, bold=bold)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_borders(tbl, outer_sz=12):
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, val, sz in (("top", "single", outer_sz), ("left", "none", 0),
                          ("bottom", "single", outer_sz), ("right", "none", 0),
                          ("insideH", "none", 0), ("insideV", "none", 0)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.insert_element_before(borders, "w:shd", "w:tblLayout", "w:tblCellMar",
                                "w:tblLook", "w:tblCaption", "w:tblDescription")


def header_bottom(tbl, row_idx=1, sz=6):
    """表头下横线（须在单元格合并之后设置）。"""
    seen = set()
    for c in tbl.rows[row_idx].cells:
        if id(c._tc) in seen:
            continue
        seen.add(id(c._tc))
        tcPr = c._tc.get_or_add_tcPr()
        tcb = OxmlElement("w:tcBorders")
        bot = OxmlElement("w:bottom")
        bot.set(qn("w:val"), "single")
        bot.set(qn("w:sz"), str(sz))
        bot.set(qn("w:space"), "0")
        bot.set(qn("w:color"), "000000")
        tcb.append(bot)
        tcPr.insert_element_before(tcb, "w:shd", "w:noWrap", "w:tcMar",
                                   "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark")


def make_table(cell, nrows, ncols, widths):
    tbl = cell.add_table(rows=nrows, cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.insert(0, tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(round(sum(widths) * 566.93))))
    mar = OxmlElement("w:tblCellMar")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), "28" if edge in ("left", "right") else "0")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.insert_element_before(mar, "w:tblLook", "w:tblCaption", "w:tblDescription")
    for j, w in enumerate(widths):
        tbl.columns[j].width = Cm(w)
    add_borders(tbl)
    return tbl


def new_par(cell, anchor_el, text, size=12):
    p = cell.add_paragraph(style="p0")
    p.paragraph_format.line_spacing = 1.5      # 与模板正文一致（360 twips, auto）
    anchor_el.addnext(p._p)
    set_run_font(p.add_run(text), size=size)
    return p._p


# ---------------------------------------------------------------- 主流程
d = docx.Document(str(SRC))
tbl_outer = d.tables[0]
c3 = tbl_outer.rows[3].cells[0]
c4 = tbl_outer.rows[4].cells[0]

# 1) 后续段落编号整体后移 8 位（[0026]→[0034] … [0033]→[0041]）
def renumber(par, old, new):
    for run in par.runs:
        if run.text.strip().startswith(f"[{old:04d}"):
            run.text = run.text.replace(f"[{old:04d}", f"[{new:04d}", 1)
            return True
    return False

shift_map = {26: 34, 27: 35, 28: 36, 29: 37, 30: 38, 31: 39, 32: 40, 33: 41}
done = []
for par in list(c4.paragraphs):
    for old in list(shift_map):
        if renumber(par, old, shift_map[old]):
            done.append((old, shift_map[old]))
assert len(done) == 8, f"renumbered {done}"

# 2) 在 [0025] 之后依次插入：表1 / 分析 / 表2 / 分析 / 表3 / 分析 / 图4 / 分析
p25 = c3.paragraphs[42]            # [0025]
assert p25.text.startswith("[0025]")
anchor = p25._p

anchor = new_par(c3, anchor, CAP1)

W = [1.35, 2.25] + [1.06] * 12
t1 = make_table(c3, 12, 14, W)
anchor.addnext(t1._tbl)
header_cols = ["方法类别", "方法"]
for k in range(6):
    header_cols += [DS[k], ""]
row0 = t1.rows[0].cells
row1 = t1.rows[1].cells
t1.cell(0, 0).merge(t1.cell(1, 0))
t1.cell(0, 1).merge(t1.cell(1, 1))
for k in range(6):
    c0, c1 = 2 + 2 * k, 3 + 2 * k
    t1.cell(0, c0).merge(t1.cell(0, c1))
cell_text(t1.cell(0, 0), "方法类别", size=8)
cell_text(t1.cell(0, 1), "方法", size=8)
for k in range(6):
    cell_text(t1.cell(0, 2 + 2 * k), DS[k], size=8)
    for j in (0, 1):
        cell_text(t1.cell(1, 2 + 2 * k + j), ("Dice", "IoU")[j], size=8)
r = 2
for gname, members in GROUPS:
    r0 = r
    for m in members:
        cell_text(t1.cell(r, 1), m, bold=(m == "本方法"))
        for k, vals in enumerate(CMP[m]):
            cell_text(t1.cell(r, 2 + 2 * k), f"{vals[0]:.2f}")
            cell_text(t1.cell(r, 3 + 2 * k), f"{vals[1]:.2f}")
        r += 1
    merged = t1.cell(r0, 0).merge(t1.cell(r - 1, 0))
    cell_text(merged, gname, size=8)
header_bottom(t1)
anchor = t1._tbl

anchor = new_par(c3, anchor, AN1)
anchor = new_par(c3, anchor, CAP2)

W2 = [1.35, 2.25] + [1.06] * 12
t2 = make_table(c3, 12, 14, W2)
anchor.addnext(t2._tbl)
t2.cell(0, 0).merge(t2.cell(1, 0))
t2.cell(0, 1).merge(t2.cell(1, 1))
for k in range(6):
    t2.cell(0, 2 + 2 * k).merge(t2.cell(0, 3 + 2 * k))
cell_text(t2.cell(0, 0), "方法类别", size=8)
cell_text(t2.cell(0, 1), "方法", size=8)
for k in range(6):
    cell_text(t2.cell(0, 2 + 2 * k), DS[k], size=8)
    for j in (0, 1):
        cell_text(t2.cell(1, 2 + 2 * k + j), ("Dice", "IoU")[j], size=8)
r = 2
for gname, members in GROUPS:
    r0 = r
    for m in members:
        cell_text(t2.cell(r, 1), m, bold=(m == "本方法"))
        for k, vals in enumerate(CMP[m]):
            cell_text(t2.cell(r, 2 + 2 * k), f"{vals[2]:.2f}")
            cell_text(t2.cell(r, 3 + 2 * k), f"{vals[3]:.2f}")
        r += 1
    merged = t2.cell(r0, 0).merge(t2.cell(r - 1, 0))
    cell_text(merged, gname, size=8)
header_bottom(t2)
anchor = t2._tbl

anchor = new_par(c3, anchor, AN2)
anchor = new_par(c3, anchor, CAP3)

t3 = make_table(c3, 5, 5, [5.6, 2.7, 2.7, 2.7, 2.7])
anchor.addnext(t3._tbl)
t3.cell(0, 0).merge(t3.cell(1, 0))
t3.cell(0, 1).merge(t3.cell(0, 4))
cell_text(t3.cell(0, 0), "方法变体", size=8)
cell_text(t3.cell(0, 1), "ETIS-LaribPolypDB", size=8)
for j, lab in enumerate(["1% Dice", "1% IoU", "10% Dice", "10% IoU"]):
    cell_text(t3.cell(1, 1 + j), lab, size=8)
for i, (name, vals) in enumerate(ABL):
    cell_text(t3.cell(2 + i, 0), name, size=8, align=WD_ALIGN_PARAGRAPH.LEFT,
              bold=name.startswith("本方法"))
    for j, v in enumerate(vals):
        cell_text(t3.cell(2 + i, 1 + j), f"{v:.2f}", bold=name.startswith("本方法"))
header_bottom(t3)
anchor = t3._tbl

anchor = new_par(c3, anchor, AN3)
anchor = new_par(c3, anchor, CAP4)

pic_par = c3.add_paragraph(style="p0")
pic_par.paragraph_format.line_spacing = 1.5
anchor.addnext(pic_par._p)
pic_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
pic_par.add_run().add_picture(str(FIG), width=Cm(15.4))
anchor = pic_par._p
anchor = new_par(c3, anchor, AN4)

# 3) 附图说明中补充图4
p29 = c4.paragraphs[6]
assert p29.text.startswith("[0037]"), p29.text[:20]
for run in p29.runs:
    if run.text.endswith("数据流。"):
        run.text = run.text[:-1] + "；"
        break
else:
    raise SystemExit("未找到图3说明句尾")
add = p29.add_run("图4为本方法与现有方法在六个测试集上的分割结果可视化对比，示出本方法在 1% 标注下"
                  "对目标边界、小目标与低对比度目标的预测结果。")
set_run_font(add, size=12)

OUT.parent.mkdir(parents=True, exist_ok=True)
d.save(str(OUT))
print("saved:", OUT, OUT.stat().st_size / 1e6, "MB")
