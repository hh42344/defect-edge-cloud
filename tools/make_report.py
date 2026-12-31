# -*- coding: utf-8 -*-
"""tools/make_report.py -- 生成《挑战杯》科技发明制作类 研制（究）报告

按附件5要求：目的意义 / 制作过程 / 结果 / 创新点 / 应用前景 / 不足与下一步，
并附图表、曲线、试验数据、原理结构图。图直接取自 figures/。
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
OUT = ROOT / "report" / "挑战杯_研制报告.docx"

TITLE = "面向产线视觉质检的云边协同 AI 服务编排系统"


# ---------------------------------------------------------------- 样式工具

def set_font(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def body(doc, text, indent=True, size=12, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    r = p.add_run(text)
    set_font(r, "宋体", size)
    return p


def h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    set_font(r, "黑体", 15, True)
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_font(r, "黑体", 13, True)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    set_font(r, "宋体", 10.5)
    return p


def figure(doc, fname, cap, width_cm=15.0):
    path = FIG / fname
    if not path.exists():
        body(doc, f"[缺图：{fname}]", indent=False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, cap)


def table(doc, header, rows, cap=None, widths=None):
    if cap:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(cap)
        set_font(r, "宋体", 10.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, htext in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(para.add_run(str(htext)), "宋体", 10.5, True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(para.add_run(str(v)), "宋体", 10.5)
    if widths:
        for r in t.rows:
            for i, w in enumerate(widths):
                r.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def cover(doc):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("第二十届“挑战杯”大学生课外学术科技作品竞赛"), "黑体", 16, True)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("科技发明制作类"), "黑体", 16, True)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    set_font(p.add_run("研  制  报  告"), "黑体", 22, True)

    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("作品名称："), "黑体", 14, True)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(TITLE), "黑体", 18, True)

    for _ in range(4):
        doc.add_paragraph()

    for label, value in [("所在学院：", "智能软件工程学院"),
                         ("申报者：", "邓骋军"),
                         ("指导教师：", "张高峰")]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        set_font(p.add_run(label + value), "黑体", 14, True)

    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("二〇二六年十二月"), "黑体", 14, True)

    doc.add_page_break()


# ---------------------------------------------------------------- 正文

def main() -> int:
    doc = Document()

    # 页面设置：A4，常规页边距
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(2.6)

    cover(doc)

    # 标题
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    set_font(p.add_run(TITLE), "黑体", 18, True)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    set_font(p.add_run("研  制  报  告"), "黑体", 14, True)

    # ---------------- 一
    h1(doc, "一、研制目的与意义")
    body(doc, "带钢、板材类产线的表面质检正被四股力量同时拉扯：节拍越来越快，每分钟通过数十件产品，"
              "单帧决策窗口通常只有数百毫秒；视角越来越多，单件产品往往布置 4 至 8 个相机；分辨率越来越高，"
              "单帧数据量达 MB 级；缺陷越来越隐蔽，龟裂一类的纹理型缺陷与正常表面灰度相近，"
              "在低分辨率下几乎不可见。四者互相拉扯：要看清就得提高分辨率，提高分辨率就撑爆带宽与算力；"
              "要跟上节拍就得压缩模型，压缩模型就漏掉隐蔽缺陷。")
    body(doc, "工程上通常尝试三条路：其一，堆算力，在边缘侧部署更强的模型或多挂加速卡，但这与"
              "“每条产线低成本部署”的经济性要求直接冲突；其二，降阈值，让模型宁可多报，但虚警随之涌入，"
              "复核压力全压给产线工人——而人工目视复核本身一致性较差，同一批产品由不同检验员检验可能得出不同"
              "结论[8]，漏检风险并未真正消除；其三，全量上云，把图像送到云端重算，带宽与时延双双失控。"
              "三条路的共同假设是“用一个模型、在一侧、解决全部问题”。")
    body(doc, "本作品的研制目的，正是跳出这一假设：不再追求单一检测模型的性能提升，而是把一次质检任务"
              "解耦为可以跨端云部署的子任务，并从任务、数据、调度、评价四个层次实施协同编排，"
              "使系统能够在给定的时延与带宽预算约束下，取得尽可能高的缺陷召回率。其意义在于："
              "产线质检的核心痛点不是“检不出”，而是“漏检不可逆”——一次漏检可能导致整批报废，"
              "而一次误报的全部代价只是工人多看一眼。以“漏检优先”重构云边协作方式，"
              "比继续在检测器上做同质化改进更有价值。")

    # ---------------- 二
    h1(doc, "二、国内外同类技术现状与不足")
    body(doc, "工业表面缺陷检测长期以 CNN 单阶段检测器为主流，YOLO 系列凭借速度优势成为产线部署的首选基线，"
              "并在特征融合与检测头设计上持续演进[1-3]；以 RT-DETR、D-FINE 为代表的 Transformer 类实时检测器"
              "则通过端到端集合预测摆脱了锚框与 NMS 依赖[4-5]。云边协同方向的研究主要沿三条路径展开："
              "模型分割[9]、early-exit[10] 与级联检测[11]，其总体格局可参见文献[12]；在推理服务层面，"
              "已有工作通过批处理聚合与请求优先级调度降低尾延迟[13-14]；任务卸载则从启发式规则演进到"
              "以 DQN 为代表的强化学习方法[15]。")
    body(doc, "但上述工作存在四点共性不足：一是评价体系以 mAP 为核心[6]，而 mAP 是精度与召回的折中度量，"
              "无法刻画工业场景“漏检代价远高于误报”的非对称性；二是云端多被视为“更强的同类模型”，"
              "以更大检测器对整图重新推理，边缘已有的定位结果被弃置；三是默认上传整幅图像，"
              "带宽与相机分辨率强耦合；四是调度多采用静态阈值，且“优先送检最不确定样本”这一通行做法，"
              "在召回导向下方向恰好相反。")
    body(doc, "为验证这一判断，本项目在公开基准数据集 NEU-DET（1800 幅、6 类、200×200 灰度）[7] 上完成了"
              "8 个主流检测器的统一训练与评测，并对三条传统路线逐一实测，结果如图 1 所示：三条路都撞墙。"
              "工业缺陷检测领域另有 GC10-DET[16]（金属表面，10 类）与 MVTec AD[17]（无监督异常检测）等公开基准，"
              "本项目选用 NEU-DET，是因其缺陷类型与热轧带钢产线的实际工况最为接近。")
    figure(doc, "fig_problem.png", "图 1  三条技术路线的困境与本作品切入点", 16.0)
    body(doc, "其中最具代表性的一组数据是：参数量与体积均达 11 倍的 YOLOv8m，crazing 类召回反而低于轻量的 "
              "YOLOv10n；报出阈值由 0.50 降至 0.18，整体召回由 0.592 升至 0.771，但每图平均虚警由 0.23 "
              "升至 1.02；云端以更高分辨率对整图重检，单帧约 490 ms，为边缘端的 16 倍，却因受限于工业相机"
              "原始分辨率而几乎无法带来召回收益。")

    # ---------------- 三
    h1(doc, "三、总体方案与原理结构")
    body(doc, "本作品的核心思想是：把一次质检任务解耦为“找到哪里可疑”与“判断是不是真缺陷”两个子任务——"
              "前者要求快，适合在边缘完成；后者要求准，适合放到云端。拆开之后，端与云的约束不再互相绑架。"
              "在此基础上，从四个层次实施协同编排，其端到端执行路径与层次划分如图 2 所示。")
    figure(doc, "fig_orchestration.png", "图 2  云边协同四层编排的端到端执行路径", 16.0)
    body(doc, "任务级编排解决“在哪一侧执行什么”。边缘端以低阈值（0.05）主动多报，只负责“不漏”；"
              "云端不重复整图检测，仅对候选 ROI 做出“6 类缺陷 + 背景”的七分类定性判别，负责“不误”，"
              "并据此驳回边缘端的误报。")
    body(doc, "数据级编排解决“传什么、传多少”。上传 ROI 而非原图，单帧上行数据量由 MB 级降至数十 KB 级，"
              "使带宽不再与相机分辨率强耦合。")
    body(doc, "调度级编排解决“有限预算分给谁”。以复检收益而非不确定度为排序依据，在每图送检 k 个的"
              "硬预算下分配复检名额。")
    body(doc, "评价级编排解决“如何度量编排是否成功”。以 Recall@FPPI（每图平均虚警数下的召回率）"
              "取代 mAP 作为优化目标，并统计端到端时延的 p50 与 p95。")

    # ---------------- 四
    h1(doc, "四、研制过程与关键技术实现")
    h2(doc, "（一）数据准备与评价体系建立")
    body(doc, "采用 NEU-DET 公开数据集，按图划分为训练集 1440 幅、验证集 360 幅，逐图比对确认两集无重叠。"
              "在此基础上自行开发逐框评估脚本，以 IoU ≥ 0.5 且类别一致为匹配准则，完成 838 个真实缺陷框的"
              "逐框匹配与分类别统计；并以每图平均虚警数（FPPI）为横轴、召回率为纵轴构建 FROC 曲线[18]，"
              "共扫描 95 个置信度阈值点。")
    h2(doc, "（二）任务级编排：检测与定性复检的解耦")
    body(doc, "边缘端选定 YOLOv10n 并导出 ONNX。选择依据是“召回优先”：该模型整体召回 0.7135、"
              "crazing 召回 0.3643，均为 8 个候选中最优，体积 8.96 MB、CPU 单帧 30 ms。")
    body(doc, "云端构建 7 类分类数据集：以统一裁剪函数（框外扩 15%、保持长宽比 letterbox 补边至 224×224）"
              "从人工标注框裁出缺陷样本，再从标注框以外的区域裁出背景样本，并要求背景块与本图所有标注框的 "
              "IoU 严格为 0。最终得到 7528 个样本（缺陷 4189 个、背景 3347 个），训练 ResNet18 七分类器并"
              "导出 ONNX。")
    h2(doc, "（三）数据级编排：ROI 裁剪与编码")
    body(doc, "训练与推理严格共用同一裁剪函数，避免离线用标注框、在线用检测框所带来的分布漂移；"
              "裁剪采用保持长宽比的 letterbox 方式而非直接拉伸，以免纹理型缺陷的框被压扁变形。"
              "单框编码后仅数十 KB，与上传整图相比下降约两个数量级。")
    h2(doc, "（四）调度级编排：预算约束下的学习型路由")
    body(doc, "以“该框是否为真缺陷”为标签，构造决策前可得的 12 维特征（置信度、类别 one-hot、"
              "相对面积、长宽比、同图同类框数、同图最高置信度、同图框总数），训练逻辑回归排序模型；"
              "按图进行 5 折交叉验证，取 out-of-fold 分数后再统一评估，确保同一张图的框不跨折。"
              "严格禁止使用云端返回值或标注信息作为特征。")
    h2(doc, "（五）系统集成")
    body(doc, "边缘端依次完成检测、路由排序、ROI 裁剪编码与 HTTP 上传；云端服务加载分类模型，"
              "返回类别与“背景”概率；客户端按阈值驳回误报并合并高置信框输出。全过程对五段耗时"
              "（边缘检测 / 路由决策 / ROI 裁剪编码 / 网络往返 / 云端分类）分别打点。")

    # ---------------- 五
    h1(doc, "五、研制结果与性能测试")
    h2(doc, "（一）检测基线与模型选型")
    body(doc, "8 个主流检测器的评测结果见表 1 与图 3。可以观察到：模型容量与检测性能并未呈正相关。")
    table(doc,
          ["模型", "体积/MB", "CPU 时延/ms", "mAP50", "整体召回", "crazing\n召回"],
          [["YOLOv9t", "8.31", "39.5", "0.7607", "0.6812", "0.2627"],
           ["YOLOv12n", "10.14", "34.8", "0.7581", "0.6910", "0.2779"],
           ["YOLOv11n", "10.17", "29.3", "0.7534", "0.7104", "0.3286"],
           ["YOLOv10n ★", "8.96", "30.0", "0.7502", "0.7135", "0.3643"],
           ["YOLOv8n", "12.19", "31.8", "0.7466", "0.6923", "0.2840"],
           ["YOLOv26n", "9.40", "26.3", "0.7433", "0.6866", "0.2454"],
           ["YOLOv8m", "98.84", "193.1", "0.7369", "0.6809", "0.3000"],
           ["YOLOv8s", "42.68", "75.1", "0.7072", "0.6620", "0.2230"]],
          cap="表 1  8 个检测器在 NEU-DET 验证集上的评测结果（★ 为选定模型）",
          widths=[3.2, 2.0, 2.6, 1.9, 2.2, 2.0])
    figure(doc, "fig_model_compare.png", "图 3  多模型对比（红框为选定的边缘模型）", 16.0)

    h2(doc, "（二）阈值扫描与虚警代价")
    body(doc, "对置信度阈值逐点扫描，结果见表 2 与图 4。召回随阈值下降而上升，但虚警同步攀升，"
              "说明在静态阈值下“召回—虚警”无法通过单一参数调和。")
    table(doc,
          ["报出阈值", "Recall", "每图平均虚警（FPPI）", "Precision"],
          [["0.01", "0.9248", "7.03", "0.235"],
           ["0.05", "0.8640", "2.63", "0.433"],
           ["0.18", "0.7709", "1.02", "0.638"],
           ["0.30", "0.7136", "0.58", "0.740"],
           ["0.50", "0.5919", "0.23", "0.857"]],
          cap="表 2  阈值—召回—虚警关系（仅边缘模型）", widths=[2.6, 2.6, 4.4, 2.6])
    figure(doc, "fig_froc.png", "图 4  边缘检测器的 FROC 曲线", 12.5)

    h2(doc, "（三）分类别短板定位")
    body(doc, "在工作点 conf ≥ 0.30 下的分类别统计见表 3。短板高度集中于 crazing 一类：140 个真实缺陷"
              "漏检 84 个，召回仅 0.400，而 scratches、patches 两类已达 0.90 与 0.87；"
              "前两类贡献了全部漏检的 55.4%。")
    table(doc,
          ["类别", "GT 数", "检出", "漏检", "Recall", "每图虚警"],
          [["crazing", "140", "56", "84", "0.400", "0.144"],
           ["rolled-in_scale", "132", "83", "49", "0.629", "0.119"],
           ["inclusion", "219", "160", "59", "0.731", "0.172"],
           ["pitted_surface", "76", "60", "16", "0.790", "0.031"],
           ["patches", "149", "129", "20", "0.866", "0.067"],
           ["scratches", "122", "110", "12", "0.902", "0.050"],
           ["合计", "838", "598", "240", "0.714", "0.583"]],
          cap="表 3  分类别检测结果（工作点 conf ≥ 0.30）",
          widths=[3.6, 2.0, 2.0, 2.0, 2.0, 2.6])

    h2(doc, "（四）云端复检分类器的性能")
    body(doc, "在人工标注框构成的验证集（1524 个样本）上，ResNet18 分类器的逐类召回见表 4 与图 5。"
              "background 召回 0.940、crazing 召回 0.964，总体准确率 96.1%。"
              "值得注意的是：同一类缺陷，端侧检测器召回仅 0.400，云端分类器达 0.964，"
              "说明该类缺陷的瓶颈在定位而非判别，任务解耦具有充分依据。")
    table(doc,
          ["类别", "样本数", "Recall", "Precision"],
          [["background", "686", "0.9402", "0.9817"],
           ["crazing", "140", "0.9643", "0.8766"],
           ["inclusion", "219", "0.9589", "0.9589"],
           ["patches", "149", "0.9866", "0.9866"],
           ["pitted_surface", "76", "0.9868", "0.9615"],
           ["rolled-in_scale", "132", "1.0000", "0.9362"],
           ["scratches", "122", "0.9918", "0.9603"]],
          cap="表 4  云端复检分类器逐类指标（人工标注框验证集）", widths=[4.0, 2.6, 2.6, 2.6])
    figure(doc, "fig_confusion.png", "图 5  云端复检分类器混淆矩阵（行归一化）", 10.5)

    body(doc, "进一步把分类器用于检测器真实输出的候选框（360 张验证图、1092 个候选框），结果如图 6 所示："
              "虚警框按与真实缺陷的重叠度分解后，只有 IoU < 0.05 的 314 个框才是真误报，"
              "其余多为“框偏了但框内确有缺陷”，分类器判其为缺陷是正确的。仅统计真误报时，"
              "在判决阈值 0.10 下可驳回 53.5%，而真缺陷误杀率仅 5% 左右。")
    figure(doc, "fig_fp_breakdown.png", "图 6  虚警框分解与判决阈值扫描", 16.0)

    h2(doc, "（五）路由与预算分配")
    body(doc, "在 360 张验证图的 1092 个候选框上比较四种送检策略，结果见表 5 与图 7。"
              "一个反直觉的发现是：按置信度升序送检（传统阈值法）的召回甚至低于随机策略——"
              "因为低置信框绝大多数是噪声，把复检名额浪费在它们身上反而挤占了真正的漏检。"
              "这从反面证明“送最不确定样本”这一通行做法在召回导向下方向是错的。")
    table(doc,
          ["每图送检 k", "随机", "conf 升序", "conf 降序", "学习型路由"],
          [["0", "0.5212", "0.5212", "0.5212", "0.5212"],
           ["1", "0.6053", "0.5621", "0.6681", "0.6737"],
           ["2", "0.6715", "0.6271", "0.7302", "0.7486"],
           ["3", "0.7314", "0.6864", "0.7740", "0.7895"],
           ["4", "0.7703", "0.7274", "0.8037", "0.8065"],
           ["5", "0.7989", "0.7698", "0.8220", "0.8206"]],
          cap="表 5  不同送检策略的召回率（按图 5 折交叉验证）",
          widths=[2.8, 2.6, 2.6, 2.6, 3.0])
    figure(doc, "fig_baseline.png", "图 7  路由基线：随机 / 阈值升序 / 阈值降序 / 理论上界", 13.0)
    figure(doc, "fig_router.png", "图 8  学习型路由与基线策略对比（AUC = 0.745）", 13.0)

    h2(doc, "（六）端到端时延")
    body(doc, "对送检比例与端到端时延的关系做了实测，结果见表 6 与图 9。关键发现是：p95 是上云比例的"
              "阶梯函数——上云比例由 1.4% 升至 6.7%（跨越 5% 分界）时，p95 由 38.2 ms 跃升至 470.9 ms，"
              "增幅达 12 倍，而 p50 全程保持在 34 ms 左右几乎不动。这说明延迟不是可连续优化的量，"
              "而是由上云比例决定的台阶，因此本作品不把延迟作为优化目标，而将其作为约束。")
    table(doc,
          ["方案", "上云图像比例", "p50", "p95", "p99"],
          [["纯边缘", "0%", "34.0 ms", "36.7 ms", "50.2 ms"],
           ["τ = 0.30", "1.4%", "34.0 ms", "38.2 ms", "455.3 ms"],
           ["τ = 0.40", "6.7%", "34.0 ms", "470.9 ms", "514.6 ms"],
           ["τ = 0.50", "12.8%", "34.1 ms", "498.0 ms", "524.4 ms"],
           ["全上云", "100%", "489.7 ms", "531.0 ms", "551.4 ms"]],
          cap="表 6  送检比例—端到端时延关系（旧架构：云端整图重检）",
          widths=[3.2, 3.0, 2.4, 2.4, 2.4])
    figure(doc, "fig_tau_curve.png", "图 9  送检比例与端到端时延的关系", 13.0)

    # ---------------- 六
    h1(doc, "六、创新点")
    body(doc, "创新点一：提出“框架 + 四层”的端云协同编排范式。本作品不把编排视作单一算法，"
              "而视作一个分层的设计问题：任务层解决“在哪一侧执行什么”，数据层解决“传什么、传多少”，"
              "调度层解决“有限预算分给谁”，评价层解决“如何度量编排是否成功”。四层各自对应工业质检中的"
              "一个具体矛盾，且可独立替换——换检测器、换分类器、换路由模型，编排框架不变，"
              "因而具备向铸件、PCB、纺织等场景迁移的能力。")
    body(doc, "创新点二：以 Recall@FPPI 替代 mAP 作为核心评价体系。将工业“可接受误报、不可漏报”的"
              "非对称诉求，转化为可计算的约束优化问题，并在 NEU-DET 上以 95 个阈值点验证该口径能够"
              "揭示 mAP 所掩盖的类别级短板。")
    body(doc, "创新点三：以“复检收益”为排序依据的预算约束路由。现有做法按置信度阈值决定是否上云，"
              "本质是按不确定度分配预算；本作品改为按预期复检收益分配，在每图送检 k 个的硬预算下"
              "直接优化召回，实测较置信度降序基线提升约 1.8 个百分点。")
    body(doc, "创新点四：面向纹理型缺陷的结构与训练适配。针对 crazing 占图面积大、边界模糊、"
              "局部卷积感受野不足的特点，从数据层（类别平衡重采样）、损失层（代价敏感加权）、"
              "结构层（neck 后引入空洞卷积分支）三个层次开展改进，并以单类召回率而非总体 mAP 作为验收指标。")

    # ---------------- 七
    h1(doc, "七、应用前景与经济效益")
    body(doc, "本作品适用于带钢、板材、铸件、PCB、纺织等表面缺陷在线检测场景，尤其适合已具备边缘设备、"
              "但受算力限制无法部署重模型的现有产线。系统以“传 ROI 不传原图”的方式把上行带宽压缩约两个"
              "数量级，使企业无需改造网络基础设施即可引入云端复检能力。")
    body(doc, "从经济效益看，当前产线质检多依赖人工抽检甚至全检，人力成本高且漏检风险难以控制。"
              "本作品可在不新增云端算力的前提下显著降低漏检率，其直接价值在于减少因漏检导致的整批报废，"
              "间接价值在于降低复检岗位的人力投入。由于四层编排框架与具体模型解耦，"
              "同一套方法可以较低成本迁移到其他表面质检场景，具备在中小型制造企业中推广的条件。")

    # ---------------- 八
    h1(doc, "八、存在的不足与下一步工作")
    body(doc, "第一，尚未在真实产线数据上验证。全部实验基于 NEU-DET 公开数据集，与真实工况存在域差异，"
              "结论的工程泛化性有待检验。下一步拟通过数据增强模拟光照与尺度变化，并联系合作企业采集"
              "少量真实图像做验证性实验。")
    body(doc, "第二，时延数据来自 CPU 推理与模拟链路。真实边缘板卡与真实网络的性能特征可能不同。"
              "下一步拟申请实验室开发板（如 Jetson 系列），并在真实 HTTP 链路上完成五段时延打点。")
    body(doc, "第三，云端复检器的训练样本与部署输入分布不一致。分类器在人工标注框上的 background 召回"
              "为 0.940，但在检测器真实输出的纯背景框上仅约 0.377，原因是训练用背景来自空白区随机采样，"
              "而部署面对的是检测器产生的偏移框与擦边框。下一步拟从训练集的检测输出中挖掘虚警框构造"
              "困难负样本，重训分类器。")
    body(doc, "第四，学习型路由的增益有限。当前较置信度降序基线仅提升约 1.8 个百分点，说明置信度本身"
              "已包含大部分判别信息。下一步拟扩充训练样本（由 1092 个框扩至数千个）并引入框内纹理统计"
              "等特征，以提升排序能力。")
    body(doc, "第五，系统尚未完成完整的工程化。当前为实验室原型，缺少并发测试、异常恢复与部署文档。"
              "下一步将在真实链路跑通的基础上补齐这些环节，形成可交付的软件版本。")

    # ---------------- 参考文献
    h1(doc, "参考文献")
    refs = [
        "[1] JOCHER G, CHAURASIA A, QIU J. Ultralytics YOLOv8[CP/OL]. (2023)[2026-12-03]. "
        "https://github.com/ultralytics/ultralytics.",
        "[2] WANG C Y, YEH I H, LIAO H Y M. YOLOv9: learning what you want to learn using "
        "programmable gradient information[C]//Proceedings of the 18th European Conference on "
        "Computer Vision (ECCV). Cham: Springer, 2024.",
        "[3] WANG A, CHEN H, LIU L, et al. YOLOv10: real-time end-to-end object detection[C]//"
        "Advances in Neural Information Processing Systems 37 (NeurIPS 2024). 2024.",
        "[4] ZHAO Y, LV W Y, XU S L, et al. DETRs beat YOLOs on real-time object detection[C]//"
        "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). "
        "IEEE, 2024.",
        "[5] PENG Y, LI H, WU P, et al. D-FINE: redefine regression task in DETRs as fine-grained "
        "distribution refinement[C]//Proceedings of the 13th International Conference on Learning "
        "Representations (ICLR). 2025.",
        "[6] LIN T Y, MAIRE M, BELONGIE S, et al. Microsoft COCO: common objects in context[C]//"
        "Proceedings of the 13th European Conference on Computer Vision (ECCV). Cham: Springer, 2014.",
        "[7] HE Y, SONG K, MENG Q, et al. An end-to-end steel surface defect detection approach via "
        "fusing multiple hierarchical features[J]. IEEE Transactions on Instrumentation and "
        "Measurement, 2020, 69(4): 1493-1504.",
        "[8] 陶显, 侯伟, 徐德. 基于深度学习的表面缺陷检测方法综述[J]. 自动化学报, 2021, 47(5): 1017-1034.",
        "[9] KANG Y, HAUSWALD J, GAO C, et al. Neurosurgeon: collaborative intelligence between the "
        "cloud and mobile edge[C]//Proceedings of the 22nd International Conference on Architectural "
        "Support for Programming Languages and Operating Systems (ASPLOS). New York: ACM, 2017: 507-521.",
        "[10] TEERAPITTAYANON S, MCDANEL B, KUNG H T. BranchyNet: fast inference via early exiting from "
        "deep neural networks[C]//Proceedings of the 23rd International Conference on Pattern "
        "Recognition (ICPR). IEEE, 2016: 2894-2899.",
        "[11] CAI Z, VASCONCELOS N. Cascade R-CNN: delving into high quality object detection[C]//"
        "Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). "
        "IEEE, 2018: 6154-6163.",
        "[12] ZHOU Z, CHEN X, LI E, et al. Edge intelligence: paving the last mile of artificial "
        "intelligence with edge computing[J]. Proceedings of the IEEE, 2019, 107(8): 1736-1762.",
        "[13] CRANKSHAW D, WANG X, ZHOU G, et al. Clipper: a low-latency online prediction serving "
        "system[C]//Proceedings of the 14th USENIX Symposium on Networked Systems Design and "
        "Implementation (NSDI). Berkeley: USENIX Association, 2017: 249-264.",
        "[14] JARATI A, KARIMI R, ALZAYAT S, et al. Serving DNNs like clockwork: performance "
        "predictability from the bottom up[C]//Proceedings of the 14th USENIX Symposium on Operating "
        "Systems Design and Implementation (OSDI). Berkeley: USENIX Association, 2020: 17-33.",
        "[15] HUANG L, BI S, ZHANG Y J A. Deep reinforcement learning for online computation "
        "offloading in wireless powered mobile-edge computing networks[J]. IEEE Transactions on "
        "Mobile Computing, 2020, 19(11): 2581-2593.",
        "[16] LYV X M, DUAN F, JIANG J J, et al. Deep metallic surface defect detection: the new "
        "benchmark and detection network[J]. Sensors, 2020, 20(6): 1562.",
        "[17] BERGMANN P, FAUSER M, SATTELGGER D, et al. MVTec AD — a comprehensive real-world dataset "
        "for unsupervised anomaly detection[C]//Proceedings of the IEEE/CVF Conference on Computer "
        "Vision and Pattern Recognition (CVPR). IEEE, 2019: 9592-9600.",
        "[18] CHAKRABORTY D P, WINTER L H. Free-response methodology: alternate analysis and a new "
        "observer-performance experiment[J]. Radiology, 1990, 174(3): 873-881.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.first_line_indent = Pt(-24)
        p.paragraph_format.left_indent = Pt(24)
        set_font(p.add_run(ref), "宋体", 10.5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("[已保存]", OUT)

    # 粗略字数统计
    total = sum(len(p.text) for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                total += len(c.text)
    print("[正文字数约]", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
