import torch
import cv2
import streamlit as st
import os
from ultralytics import YOLO 

st.title("边云协同缺陷检测 - 流程演示")

@st.cache_resource
def load_model():
    print(">>模型加载函数被真正执行了")
    return YOLO(r"D:\Projects\defect-edge-cloud\models\YOLOv10n\yolov10n_best.onnx")
model = load_model()

img_dir = r"D:\Projects\defect-edge-cloud\images\train"
img_files = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
img_file = st.sidebar.selectbox("选择钢材图片",img_files)
img_path = os.path.join(img_dir,img_file)
st.sidebar.write("当前选中:",img_file)

results = model(img_path,conf=0.25)

img = cv2.imread(img_path)
rows = []
crops = []
counts = {"边缘直出":0,"上云确认":0,"上云驳回":0}
for b in results[0].boxes:
    x1,y1,x2,y2 = b.xyxy[0].tolist()
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    c = float(b.conf[0])
    cls_name = results[0].names[int(b.cls[0])]
    crop = results[0].orig_img[y1:y2,x1:x2]
    crops.append(crop)

    if c >= 0.5:
        color = (0,255,0)
        label = f"edge {c:.2f}"
        verdict = "边缘直出"
    else:
        # ===== 占位规则：真正的云模型以后由队友接入，整块替换 =====
        cloud_says_defect = c >= 0.3
        if cloud_says_defect:
            color = (0, 0, 255)               
            label = f"cloud+ {c:.2f}"
            verdict = "上云确认"
        else:
            color = (0, 255, 255)            
            label = f"cloud- {c:.2f}"
            verdict = "上云驳回"
    cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
    cv2.putText(img, label, (x1, max(12, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    rows.append({
        "编号":len(rows) + 1,
        "类别":cls_name,
        "分数":round(c,3),
        "判定":verdict,
        "位置":f"({x1},{y1})-({x2},{y2})",
    })
    counts[verdict] += 1
    
result_img = img[:, :, ::-1]   
m1,m2,m3 = st.columns(3)
m1.metric("边缘直出(绿)",counts["边缘直出"])
m2.metric("上云确认(红)",counts["上云确认"])
m3.metric("上云驳回(黄)",counts["上云驳回"])

tab1,tab2,tab3 = st.tabs(["检测结果","上云复核小图","流程台账"])

with tab1:
    col1,col2 = st.columns(2)
    with col1:
        st.image(img_path,caption="输入：待检测的钢材图片", width="stretch")
    with col2:
        st.image(result_img, caption="输出：检测结果", width="stretch")

with tab2:
    if crops:
        cols = st.columns(len(crops))
        for i in range(len(crops)):
            with cols[i]:
                st.image(crops[i][:, :, ::-1],
                        caption=f"#{rows[i]['编号']} {rows[i]['判定']}",
                        width="stretch")
    else:
        st.info("没有检测到框，没有小图")

with tab3:
    if rows:
        st.dataframe(rows,width = "stretch")
        st.bar_chart(counts)
    else:
        st.info("这张图没有检测到框，台账为空")

