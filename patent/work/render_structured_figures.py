#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""专利风格结构化附图渲染器：PIL PNG + SVG（黑白框线、正交走线、并行分支）。

用于替换技能渲染器的单列链式输出：
- 图1 方法流程图（双栏，S1-S10 + 循环走线）
- 图2 图文对齐提示点生成模块（视觉/文本双分支汇入评分图）
- 图3 师生半监督自训练模块（教师支路/GT支路/学生主线 + EMA 反馈走线）
"""
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SCALE = 2
F_TITLE, F_BOX, F_EDGE = 48, 44, 36

_font_cache = {}
def font(size):
    key = int(size * SCALE)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(FONT_PATH, size=key)
    return _font_cache[key]

OPENING = "（(【[《〈"
CLOSING = "）)]】》〉"

def wrap_cn(text, size, max_w):
    """按宽度换行；避免行尾留下开括号、行首出现孤立的闭括号。"""
    f = font(size)
    lines, cur = [], ""
    for ch in str(text):
        if not cur:
            cur = ch
            continue
        if f.getlength(cur + ch) <= max_w * SCALE:
            cur += ch
        elif cur[-1] in OPENING or ch in CLOSING:
            cur += ch  # 略微超宽，优先保证标点不孤立
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines

class Fig:
    def __init__(self, w, h, title):
        self.w, self.h, self.title = w, h, title
        self.boxes = {}
        self.edges = []

    def box(self, nid, x, y, w, h, label):
        self.boxes[nid] = (x, y, w, h, str(label))
        return self

    def edge(self, src, dst, points, label="", lx=None, ly=None):
        self.edges.append((src, dst, points, str(label), lx, ly))
        return self

    # ---------- PNG ----------
    def render_png(self, path):
        img = Image.new("RGB", (self.w * SCALE, self.h * SCALE), "white")
        d = ImageDraw.Draw(img)
        # 标题
        tf = font(F_TITLE)
        tw = d.textlength(self.title, font=tf)
        d.text(((self.w * SCALE - tw) / 2, 12 * SCALE), self.title, font=tf, fill="black")
        # 先画边（后被框体覆盖，形成走线效果）
        for src, dst, pts, label, lx, ly in self.edges:
            P = [(x * SCALE, y * SCALE) for x, y in pts]
            for i in range(len(P) - 1):
                d.line([P[i], P[i + 1]], fill="black", width=3 * SCALE)
            self._arrow(d, P[-2], P[-1])
            if label:
                self._edge_label(d, label, lx, ly, pts)
        # 框体
        for nid, (x, y, w, h, label) in self.boxes.items():
            d.rectangle([x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE],
                        fill="white", outline="black", width=3 * SCALE)
            lines = wrap_cn(label, F_BOX, w - 40)
            lh = F_BOX * 1.25 * SCALE
            total = lh * len(lines)
            ty = (y + h / 2) * SCALE - total / 2 + lh * 0.15
            bf = font(F_BOX)
            for ln in lines:
                lw = d.textlength(ln, font=bf)
                d.text(((x + w / 2) * SCALE - lw / 2, ty), ln, font=bf, fill="black")
                ty += lh
        img.save(str(path), dpi=(300, 300))
        return path

    def _arrow(self, d, p_from, p_to):
        import math
        dx, dy = p_to[0] - p_from[0], p_to[1] - p_from[1]
        L = math.hypot(dx, dy) or 1.0
        ux, uy = dx / L, dy / L
        size = 16 * SCALE
        bx, by = p_to[0] - ux * size, p_to[1] - uy * size
        px, py = -uy, ux
        d.polygon([p_to, (bx + px * size * 0.55, by + py * size * 0.55),
                   (bx - px * size * 0.55, by - py * size * 0.55)], fill="black")

    def _edge_label(self, d, label, lx, ly, pts):
        ef = font(F_EDGE)
        tw = d.textlength(label, font=ef)
        th = F_EDGE * SCALE
        if lx is None or ly is None:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            lx, ly = mx, my
        x0 = lx * SCALE - tw / 2 - 6 * SCALE
        y0 = ly * SCALE - th / 2 - 2 * SCALE
        d.rectangle([x0, y0, x0 + tw + 12 * SCALE, y0 + th + 4 * SCALE], fill="white")
        d.text((x0 + 6 * SCALE, y0 + 2 * SCALE), label, font=ef, fill="black")

    # ---------- SVG ----------
    def render_svg(self, path):
        def esc(s):
            return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="Noto Sans CJK SC, Noto Sans CJK JP, sans-serif">',
            f'<rect width="{self.w}" height="{self.h}" fill="white"/>',
            f'<text x="{self.w/2}" y="{30+F_TITLE*0.8}" font-size="{F_TITLE}" text-anchor="middle" fill="black">{esc(self.title)}</text>',
            '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
            '<path d="M 0 0 L 10 5 L 0 10 z" fill="black"/></marker></defs>',
        ]
        for src, dst, pts, label, lx, ly in self.edges:
            p = " ".join(f"{x},{y}" for x, y in pts)
            parts.append(f'<polyline points="{p}" fill="none" stroke="black" stroke-width="3" marker-end="url(#arr)"/>')
            if label:
                if lx is None or ly is None:
                    lx = sum(p0[0] for p0 in pts) / len(pts)
                    ly = sum(p0[1] for p0 in pts) / len(pts)
                parts.append(f'<rect x="{lx - len(label)*F_EDGE/2 - 6}" y="{ly - F_EDGE/2 - 2}" '
                             f'width="{len(label)*F_EDGE + 12}" height="{F_EDGE + 4}" fill="white"/>')
                parts.append(f'<text x="{lx}" y="{ly + F_EDGE*0.35}" font-size="{F_EDGE}" text-anchor="middle" fill="black">{esc(label)}</text>')
        for nid, (x, y, w, h, label) in self.boxes.items():
            parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="white" stroke="black" stroke-width="3"/>')
            lines = wrap_cn(label, F_BOX, w - 40)
            lh = F_BOX * 1.25
            total = lh * len(lines)
            ty = y + h / 2 - total / 2 + F_BOX * 0.8
            for ln in lines:
                parts.append(f'<text x="{x + w/2}" y="{ty}" font-size="{F_BOX}" text-anchor="middle" fill="black">{esc(ln)}</text>')
                ty += lh
        parts.append("</svg>")
        path.write_text("\n".join(parts), encoding="utf-8")
        return path

# ================= 图1 方法流程图（双栏） =================
fig1 = Fig(2020, 1330, "图1 方法流程图")
BW, BH, C1, C2 = 900, 150, 60, 1060
ROWS = [150, 350, 550, 750, 950]
steps = [
    "S1：划分有标注/无标注子集", "S2：训练图文对齐投影头", "S3：生成第一提示点",
    "S4：构建学生模型与教师模型", "S5：教师生成伪标签并门控",
    "S6：有标注样本监督损失", "S7：无标注样本一致性损失",
    "S8：更新学生低秩适配并EMA教师", "S9：平衡采样与验证选模", "S10：输出目标类别的分割掩膜",
]
for i in range(5):
    fig1.box(f"S{i+1}", C1, ROWS[i], BW, BH, steps[i])
    fig1.box(f"S{i+6}", C2, ROWS[i], BW, BH, steps[i+5])
for i in range(4):
    y0, y1 = ROWS[i] + BH, ROWS[i + 1]
    fig1.edge(f"S{i+1}", f"S{i+2}", [(C1 + BW / 2, y0), (C1 + BW / 2, y1)])
    fig1.edge(f"S{i+6}", f"S{i+7}", [(C2 + BW / 2, y0), (C2 + BW / 2, y1)])
fig1.edge("S5", "S6", [(C1 + BW, ROWS[4] + BH / 2), (1010, ROWS[4] + BH / 2), (1010, ROWS[0] + BH / 2), (C2, ROWS[0] + BH / 2)])
fig1.edge("S9", "S10", [(C2 + BW / 2, ROWS[3] + BH), (C2 + BW / 2, ROWS[4])])
fig1.edge("S9", "S5", [(C2 + BW / 2, ROWS[3] + BH), (C2 + BW / 2, 1230), (C1 + BW / 2, 1230), (C1 + BW / 2, ROWS[4] + BH)],
          label="循环至设定轮数", lx=(C1 + C2 + BW) / 2, ly=1205)

# ================= 图2 图文对齐提示点生成模块（双分支汇入） =================
fig2 = Fig(2440, 1010, "图2 图文对齐提示点生成模块结构示意图")
fig2.box("ref",   60, 150, 460, 150, "有标注参考图像及掩膜（训练阶段）")
fig2.box("test",  60, 465, 460, 150, "待处理图像（运行时）")
fig2.box("text",  60, 780, 460, 150, "目标类别文本描述")
fig2.box("vis",  620, 465, 460, 150, "冻结通用视觉编码器")
fig2.box("txt",  620, 780, 460, 150, "冻结文本编码器")
fig2.box("img_h", 1180, 150, 460, 150, "图像投影头（仅训练阶段更新）")
fig2.box("txt_h", 1180, 780, 460, 150, "文本投影头（仅训练阶段更新）")
fig2.box("score", 1740, 300, 460, 150, "图像块-文本相似度评分图")
fig2.box("point", 1740, 550, 460, 150, "第一提示点（最高分图像块中心）")
fig2.box("sam",   1740, 800, 460, 150, "图像分割基础模型输出目标类别分割掩膜")
fig2.edge("ref", "vis", [(520, 225), (850, 225), (850, 465)], label="训练阶段", lx=685, ly=195)
fig2.edge("test", "vis", [(520, 540), (620, 540)])
fig2.edge("text", "txt", [(520, 855), (620, 855)])
fig2.edge("vis", "img_h", [(1080, 540), (1410, 540), (1410, 300)], label="图像块标记", lx=1245, ly=505)
fig2.edge("txt", "txt_h", [(1080, 855), (1180, 855)])
fig2.edge("img_h", "score", [(1640, 225), (1690, 225), (1690, 375), (1740, 375)])
fig2.edge("txt_h", "score", [(1640, 855), (2380, 855), (2380, 375), (2200, 375)])
fig2.edge("score", "point", [(1970, 450), (1970, 550)], label="取最高分图像块", lx=1970, ly=500)
fig2.edge("point", "sam", [(1970, 700), (1970, 800)])

# ================= 图3 师生半监督自训练模块（三路结构+EMA反馈） =================
fig3 = Fig(2580, 1630, "图3 师生半监督自训练模块结构示意图")
fig3.box("prompt",  900, 110, 460, 150, "第一提示点（来自图文对齐模块）")
fig3.box("data",     60, 380, 460, 150, "训练图像集（有标注+掩膜/无标注）")
fig3.box("samp",    560, 380, 460, 150, "平衡采样（有/无标注各约50%）")
fig3.box("teacher", 1060, 380, 460, 150, "教师模型（弱增强视图，冻结）")
fig3.box("gate",    1560, 380, 460, 150, "质量门控（质量/面积/新增像素）")
fig3.box("pseudo",  1560, 660, 460, 150, "伪标签")
fig3.box("gt_mask",  560, 660, 460, 150, "有标注样本及真实掩膜")
fig3.box("gt_point", 1060, 660, 460, 150, "GT内部提示点（腐蚀近心）")
fig3.box("student", 1560, 940, 460, 150, "学生模型（强增强视图，低秩适配可训练）")
fig3.box("loss",    1560, 1180, 460, 150, "监督损失+一致性损失（低权重预热）")
fig3.box("upd",     1560, 1420, 460, 150, "低秩适配参数更新")
fig3.box("ema",      900, 1420, 460, 150, "EMA教师参数更新")
fig3.box("final",   2060, 1420, 460, 150, "验证选模并输出目标类别分割掩膜")
fig3.edge("prompt", "teacher", [(1130, 260), (1130, 320), (1290, 320), (1290, 380)])
fig3.edge("prompt", "student", [(1360, 185), (2420, 185), (2420, 1015), (2020, 1015)])
fig3.edge("data", "samp", [(520, 455), (560, 455)])
fig3.edge("samp", "teacher", [(1020, 455), (1060, 455)])
fig3.edge("samp", "gt_mask", [(790, 530), (790, 660)])
fig3.edge("gt_mask", "gt_point", [(1020, 735), (1060, 735)])
fig3.edge("gt_point", "student", [(1520, 735), (1540, 735), (1540, 1015), (1560, 1015)])
fig3.edge("teacher", "gate", [(1520, 455), (1560, 455)])
fig3.edge("gate", "pseudo", [(1790, 530), (1790, 660)])
fig3.edge("pseudo", "student", [(1790, 810), (1790, 940)])
fig3.edge("student", "loss", [(1790, 1090), (1790, 1180)])
fig3.edge("loss", "upd", [(1790, 1330), (1790, 1420)])
fig3.edge("upd", "final", [(2020, 1495), (2060, 1495)])
fig3.edge("upd", "ema", [(1560, 1495), (1360, 1495)])
fig3.edge("ema", "teacher", [(900, 1495), (540, 1495), (540, 455), (1060, 455)],
          label="EMA同步", lx=470, ly=980)

if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i, fig in enumerate([fig1, fig2, fig3], 1):
        fig.render_png(out / f"figure-{i}.png")
        fig.render_svg(out / f"figure-{i}.svg")
        print(f"figure-{i}: {fig.w}x{fig.h} 节点{len(fig.boxes)} 边{len(fig.edges)}")
