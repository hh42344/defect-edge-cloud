# -*- coding: utf-8 -*-
"""tools/fill_cup_form.py -- 填写《第二十届“挑战杯”校内选拔赛作品申报书》(附件6)

原则：只往空单元格写文字，不删段落结构、不改样式、不动已填内容。
未提供的信息（合作者学号、导师职称电话等）保持空白，由使用者补填。
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt

SRC = Path(r"D:\桌面\挑战杯\附件6：第二十届“挑战杯”校内选拔赛作品申报书.docx - 副本.docx")
OUT = Path(__file__).resolve().parent.parent / "report" / "挑战杯_作品申报书_已填.docx"

TITLE = "面向产线视觉质检的云边协同 AI 服务编排系统"


# ---------------------------------------------------------------- 工具

def clear_cell(cell):
    """清空单元格内容，保留第一段的段落属性"""
    ps = cell.paragraphs
    for p in ps[1:]:
        p._element.getparent().remove(p._element)
    p0 = ps[0]
    for r in list(p0.runs):
        r._element.getparent().remove(r._element)
    return p0


def write_cell(cell, text: str, size: float = 11.0, bold: bool = False) -> None:
    p0 = clear_cell(cell)
    for i, line in enumerate(text.split("\n")):
        para = p0 if i == 0 else cell.add_paragraph()
        para.alignment = p0.alignment
        run = para.add_run(line)
        run.font.size = Pt(size)
        run.font.bold = bold


def append_cell(cell, text: str, size: float = 11.0) -> None:
    para = cell.add_paragraph()
    para.alignment = cell.paragraphs[0].alignment
    run = para.add_run(text)
    run.font.size = Pt(size)


def tick(paragraph, old: str, new: str) -> bool:
    """把段落里的 old 换成 new（用于勾选框）"""
    if old not in paragraph.text:
        return False
    for r in paragraph.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            return True
    # 跨 run 的情况：合并到第一个 run
    full = paragraph.text.replace(old, new)
    if paragraph.runs:
        paragraph.runs[0].text = full
        for r in paragraph.runs[1:]:
            r.text = ""
    return True


def set_line(doc, prefix: str, full_text: str) -> bool:
    """在正文段落里找以 prefix 开头的段，替换成 full_text（保留首个 run 的格式）"""
    for para in doc.paragraphs:
        if para.text.strip() == prefix:
            if para.runs:
                para.runs[0].text = full_text
                for r in para.runs[1:]:
                    r.text = ""
            else:
                para.add_run(full_text).font.size = Pt(16)
            return True
    return False


# ---------------------------------------------------------------- 正文

B3_PURPOSE = """一、研制目的
产线视觉质检正面临实时性、准确性与经济性三者互斥的困境：单帧决策窗口仅数百毫秒；一次漏检可能导致整批报废；而又不能为每条产线堆叠算力，也不能把原始图像全量上传云端。本作品的目标，是在给定的带宽与时延预算下，尽可能降低缺陷漏检率。

二、基本思路
现有方案均试图“用一个模型、在一侧、解决全部问题”——增大模型、降低阈值、全量上云。本项目实测表明三条路均不可行：参数量与体积达 11 倍的 YOLOv8m，crazing 召回（0.300）反而低于轻量的 YOLOv10n（0.364）；报出阈值由 0.50 降至 0.18，召回升至 0.771，但每图虚警由 0.23 升至 1.02；云端整图重检单帧约 490 ms，为边缘端的 16 倍却无召回收益。
作品因此把一次质检任务解耦为可跨端云部署的子任务，并从四个层次实施协同编排：
① 任务级编排：边缘端以低阈值（0.05）主动“多报”，只负责“不漏”；云端不重复整图检测，仅对候选 ROI 做“6 类缺陷 + 背景”的七分类定性复检，负责“不误”；
② 数据级编排：上传 ROI 而非原图，单帧上行量由 MB 级降至数十 KB 级；
③ 调度级编排：以“复检收益”为排序依据，在每图送检 k 个的硬预算下分配复检名额；
④ 评价级编排：以 Recall@FPPI 取代 mAP 作为优化目标。

三、创新点
1. 提出“框架 + 四层”的端云协同编排范式，四层可独立替换，具备向铸件、PCB、纺织等场景迁移的能力；
2. 以复检收益而非不确定度分配复检预算，替代静态阈值；
3. 以 Recall@FPPI 替代 mAP，使优化目标与“宁误报、不漏检”的产业诉求对齐。

四、技术关键
1. 训练/推理输入分布一致：离线用人工标注框、在线用检测框，二者调用同一裁剪函数（外扩 15%、letterbox 补边至 224×224）；
2. 背景负样本零重叠构造：从标注框以外区域裁剪，与全图所有标注框的 IoU 严格为 0；
3. 防数据泄露：路由特征仅使用决策前可得信息，训练/测试按图划分。

五、主要技术指标
系统整体召回率 ≥0.74（较边缘单模型 conf=0.50 时的 0.592 提升 15 个百分点以上）；同等预算（每图送检 ≤2 框）下，学习型路由较置信度降序基线提升 ≥3 个百分点（预研已实测 +1.84）；纯背景虚警驳回率 ≥60%、真缺陷误杀率 ≤5%（预研实测 54% / 1.8%）；端到端 p95 时延 ≤200 ms。"""

B3_ADVANCED = """本作品与现有技术相比有四点实质性差异，均有本项目实测数据支撑。

1. 任务形式不同。现有云边协同方案多把云端视为“更强的同类模型”，以更大检测器对整图重新推理，边缘端已有的定位结果被弃置；本作品把云端任务改为“针对候选区域的定性判别”，任务形式发生改变。实测表明：同一批人工标注框下，端侧检测器 crazing 召回 0.400，云端分类器达 0.964——说明该类缺陷的瓶颈在定位而非判别，任务解耦具有充分依据。

2. 把“传什么数据”作为一等编排决策。现有方案默认上传整幅图像，带宽与相机分辨率强耦合；本作品上传 ROI，使二者解耦。

3. 调度依据不同。通行做法“优先送检最不确定的样本”。本作品实测：在召回导向下，按置信度升序送检（k=2）召回 0.681，低于随机策略的 0.728，方向恰好相反；而按复检收益排序可达 0.749。

4. 评价口径不同。以 Recall@FPPI 取代 mAP，在给定虚警上限下最大化召回，与产线“可接受误报、不可漏报”的诉求一致；已完成 95 个阈值点的扫描，能够揭示 mAP 所掩盖的类别级短板。"""

B3_USAGE = """一、使用方式
系统分边缘端与云端两部分。边缘端读取产线相机图像，以低阈值运行轻量检测器输出候选框；路由模块按复检收益对候选框排序，取前 k 个裁剪为 224×224 的 ROI 并编码上传；云端服务接收 ROI，输出类别与“背景”概率；客户端按阈值驳回误报，合并高置信框后输出最终结果。全过程记录五段时延（边缘检测 / 路由决策 / ROI 裁剪编码 / 网络往返 / 云端分类）并给出 p50、p95。

二、技术特点与优势
1. 以 Recall@FPPI 为优化目标，直接对齐产业诉求；
2. 传 ROI 不传原图，带宽下降约两个数量级；
3. 复检名额按收益分配，同等时延下召回更高；
4. 四层解耦，检测器与分类器可独立替换、独立升级。

三、适用范围
适用于带钢、板材、铸件、PCB、纺织等表面缺陷在线检测场景，尤其适合已具备边缘设备、但受算力限制无法部署重模型的产线。

四、推广前景与经济效益
目前产线质检多依赖人工抽检或全检，人力成本高且漏检风险难以控制。本作品可在不新增云端算力的前提下显著降低漏检率，同时把上行带宽压缩约两个数量级，具备在中小型制造企业中低成本部署的条件；四层编排框架与具体模型解耦，便于向其他表面质检场景推广。"""

C_OVERVIEW = """一、工业表面缺陷检测
该方向长期以 CNN 单阶段检测器为主流，YOLO 系列凭借速度优势成为产线部署的首选基线，YOLOv9、v10、v11、v12 等版本在特征融合、无 NMS 设计与注意力机制上持续演进；以 RT-DETR、D-FINE 为代表的 Transformer 类实时检测器则通过端到端集合预测摆脱了锚框与 NMS 依赖。但上述工作普遍以 mAP 为核心指标，而 mAP 是精度与召回的折中度量，无法刻画工业场景“漏检代价远高于误报”的非对称性；通用检测器面向自然图像设计，对钢材表面低对比度、纹理型、边界模糊的缺陷适配性不足。

二、云边协同推理与级联检测
研究主要沿三条路径展开：模型分割（网络按层切分，边缘执行前半段、云端执行后半段）、early-exit（浅层设出口，简单样本提前返回）、级联/两阶段检测（轻量模型产生候选、重模型精判）。现存问题在于：多数工作把云端视为“更强的同类模型”，以更大检测器对整图重新推理——其一边缘已有定位结果被弃置、云端重复劳动；其二受限于工业相机原始分辨率，整图放大不带来新信息却使计算量成倍增长。

三、服务编排与延迟约束调度
云边环境下的服务编排主要关注服务放置、请求路由与 SLA 约束下的资源分配，多采用队列论、整数规划或强化学习求解；AI 推理方向亦有通过 batch 聚合、模型级联与请求优先级调度降低尾延迟的工作。存在问题有三：一是多以吞吐或平均时延为优化目标，而工业质检关心尾延迟（p95）与漏检率；二是编排单位为“一次请求”，而质检任务的单位是“一张图中的一个候选框”，粒度更细且数量随阈值动态变化；三是少有工作把“传什么数据”纳入编排决策，多数默认输入为整幅图像。

四、计算卸载与调度决策
方法经历了从启发式规则（阈值、贪心、整数规划）到强化学习的演进，DQN 及其变体被广泛用于在时延、能耗约束下求解卸载策略。现存问题：多数工作假设决策相互独立，却在序贯决策框架下求解；卸载目标多为“最小化时延/能耗”，鲜有以“最小化漏检”为目标、以时延为约束的建模。

五、评测基准与数据集
常用基准包括 NEU-DET（热轧带钢，6 类）、GC10-DET（金属表面，10 类）与 MVTec AD（无监督异常检测），普遍存在样本量小、类别不均衡、标注粒度粗的问题。现有文献大量以 mAP 报榜，而工业现场更关心“每张图需要人工复核几次”（FPPI）与漏检率；FROC 曲线在医学影像与工业检测中已是成熟工具，但在基于深度学习的缺陷检测文献中使用尚不普遍。

六、小结
综上，“轻量化检测 + 异构复检 + 预算约束调度 + 面向漏检的评价”四项要素同时具备的研究尚不多见：已有研究多追求 mAP 最优，云端以更大模型整图重检，采用静态阈值或贪心式卸载决策，并以纯仿真评估时延。本作品据此以 Recall@FPPI 为优化目标，云端改为 ROI 定性复检，以复检收益分配预算，并在真实 HTTP 链路上完成分段时延实测。"""


def main() -> int:
    doc = Document(str(SRC))

    # ---------------- 封面 ----------------
    set_line(doc, "作品名称：", "作品名称：" + TITLE)
    set_line(doc, "所在学院：", "所在学院：智能软件工程学院")
    set_line(doc, "申报者姓名：", "申报者姓名：邓骋军")

    # 勾选“科技发明制作信息技术类”
    for para in doc.paragraphs:
        if para.text.strip().startswith("□科技发明制作信息技术类"):
            for r in para.runs:
                if "□" in r.text:
                    r.text = r.text.replace("□", "■", 1)
                    break

    # ---------------- 表 0 申报者情况 ----------------
    t0 = doc.tables[0]
    write_cell(t0.rows[3].cells[2], TITLE)
    write_cell(t0.rows[3].cells[9], "项目负责人，承担总体方案设计、调度编排与系统联调（约 50%）")
    append_cell(t0.rows[4].cells[2], "无")
    append_cell(t0.rows[5].cells[2], "无")
    append_cell(t0.rows[6].cells[2], "无")

    # ---------------- 表 3 B3 科技发明制作 ----------------
    t3 = doc.tables[3]
    write_cell(t3.rows[0].cells[1], TITLE)
    write_cell(t3.rows[2].cells[1], B3_PURPOSE)
    write_cell(t3.rows[3].cells[1], B3_ADVANCED)
    write_cell(t3.rows[4].cells[1], "暂无")
    # 所处阶段：A 实验室阶段
    for para in t3.rows[5].cells[1].paragraphs:
        tick(para, "（  ）A实验室阶段", "（ A ）A实验室阶段")
    write_cell(t3.rows[6].cells[1], "暂无（现阶段以原型系统与算法验证为主）")
    # 可展示形式：现场演示 + 图片 + 录像
    cell7 = t3.rows[7].cells[1]
    for para in cell7.paragraphs:
        for kw in ["现场演示", "图片", "录像"]:
            tick(para, "□" + kw, "■" + kw)
    write_cell(t3.rows[8].cells[1], B3_USAGE)
    append_cell(t3.rows[9].cells[1], "暂未申报。拟于项目周期内申请发明专利 1 项（《一种云边协同的产线缺陷检测与复检编排方法》），并登记软件著作权 1 项。")
    append_cell(t3.rows[10].cells[1], "暂无。拟投稿中文核心期刊或会议论文 1 篇。")

    # ---------------- 表 4 C 研究水平概述 ----------------
    write_cell(doc.tables[4].rows[0].cells[0], C_OVERVIEW)

    # ---------------- 表 6 E 成果统计：清理样例占位 ----------------
    t6 = doc.tables[6]
    for row in t6.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                for r in para.runs:
                    if "xxxxxxxxxx" in r.text:
                        r.text = r.text.replace("xxxxxxxxxx", "无")
                    if r.text.strip() == "……":
                        r.text = "无"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("[已保存]", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
