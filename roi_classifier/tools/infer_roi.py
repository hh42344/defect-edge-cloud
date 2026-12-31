"""ResNet-18 inference for an RGB crop or original image plus a normalized YOLO box."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from crop_utils import crop_by_box

CLASSES = ["background","crazing","inclusion","patches","pitted_surface","rolled-in_scale","scratches"]
DEFAULT_MODEL = Path(__file__).resolve().parents[1]/"roi_cls"/"best.onnx"


def preprocess(roi):
    if roi.size != (224,224):
        raise ValueError("Expected a 224 x 224 crop; supply --box for an original image.")
    rgb=np.asarray(roi.convert("RGB"),dtype=np.float32)/255
    mean=np.array([.485,.456,.406],dtype=np.float32)
    std=np.array([.229,.224,.225],dtype=np.float32)
    return np.ascontiguousarray(((rgb-mean)/std).transpose(2,0,1))


def classify(session,image,box=None):
    roi=crop_by_box(image,box,out_size=224,expand=1.15) if box is not None else image
    logits=session.run(["logits"],{"input":preprocess(roi)[None]})[0][0]
    exp=np.exp(logits-logits.max())
    probs=exp/exp.sum()
    i=int(probs.argmax())
    return {"pred":CLASSES[i],"prob":float(probs[i]),"probs":probs.tolist()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--box",nargs=4,type=float,metavar=("CX","CY","W","H"))
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    args=parser.parse_args()
    session=ort.InferenceSession(str(args.model),providers=["CPUExecutionProvider"])
    with Image.open(args.image) as image:
        print(json.dumps(classify(session,image,args.box)))
