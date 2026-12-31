# -*- coding: utf-8 -*-
"""云端 ROI 分类器训练：ResNet18 / 7 类"""
import argparse
import csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="包含 train 和 val 子目录的数据集")
    parser.add_argument("--out", type=Path, required=True, help="本次训练的新输出目录")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out 需要指向一个新建或空的目录")
    DATA, OUT = str(args.data), str(args.out)
    EPOCHS, BS = 25, 32
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    EXPECT = ['background','crazing','inclusion','patches',
              'pitted_surface','rolled-in_scale','scratches']
    
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    
    tr = datasets.ImageFolder(os.path.join(DATA,"train"), transform=train_tf)
    va = datasets.ImageFolder(os.path.join(DATA,"val"),   transform=val_tf)
    
    # ===== 铁律一：类别断言 =====
    assert tr.classes == EXPECT, f"类别顺序不符: {tr.classes}"
    assert va.classes == tr.classes
    print("类别映射:", dict(enumerate(tr.classes)))
    
    tr_ld = DataLoader(tr, batch_size=BS, shuffle=True,  num_workers=4, pin_memory=True)
    va_ld = DataLoader(va, batch_size=BS, shuffle=False, num_workers=4, pin_memory=True)
    
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(EXPECT))
    model = model.to(DEVICE)
    
    opt = torch.optim.AdamW([
        {"params":[p for n,p in model.named_parameters() if not n.startswith("fc")], "lr":1e-4},
        {"params":model.fc.parameters(), "lr":1e-3},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit  = nn.CrossEntropyLoss()
    
    os.makedirs(OUT, exist_ok=True)
    best_acc = 0.0
    for ep in range(1, EPOCHS+1):
        model.train(); t0 = time.time(); tot=cor=0; loss_sum=0
        for x,y in tr_ld:
            x,y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x); loss = crit(out,y)
            loss.backward(); opt.step()
            tot += y.size(0); cor += (out.argmax(1)==y).sum().item(); loss_sum += loss.item()*y.size(0)
        sched.step()
    
        model.eval(); vtot=vcor=0
        with torch.no_grad():
            for x,y in va_ld:
                x,y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                vtot += y.size(0); vcor += (out.argmax(1)==y).sum().item()
        vac = vcor/vtot
        print(f"[{ep:02d}/{EPOCHS}] train_loss={loss_sum/tot:.4f} train_acc={cor/tot:.4f} "
              f"val_acc={vac:.4f} ({time.time()-t0:.0f}s)")
        if vac > best_acc:
            best_acc = vac
            with open(os.path.join(OUT,"best_epoch.txt"),"w") as f: f.write(str(ep))
            torch.save(model.state_dict(), os.path.join(OUT,"best.pt"))
    
    # ===== 最终评估：混淆矩阵 + 分类别 P/R =====
    model.load_state_dict(torch.load(os.path.join(OUT,"best.pt"), map_location=DEVICE))
    model.eval()
    cm = np.zeros((len(EXPECT), len(EXPECT)), dtype=int)
    with torch.no_grad():
        for x,y in va_ld:
            p = model(x.to(DEVICE)).argmax(1).cpu().numpy()
            for t,pr in zip(y.numpy(), p): cm[t,pr] += 1
    
    rows = []
    print("\n类别             support  recall  precision")
    for i,c in enumerate(EXPECT):
        tp = cm[i,i]; sup = cm[i].sum(); pred = cm[:,i].sum()
        rec = tp/sup if sup else 0; pre = tp/pred if pred else 0
        print(f"{c:<16} {sup:>7} {rec:>7.3f} {pre:>10.3f}")
        rows.append({"class":c,"support":int(sup),"recall":round(rec,4),"precision":round(pre,4)})
    
    with open(os.path.join(OUT,"metrics_by_class.csv"),"w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    
    np.savetxt(os.path.join(OUT,"confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    print(f"\nbackground 召回 = {rows[0]['recall']:.3f}   （要求 ≥0.85）")
    print(f"crazing    召回 = {rows[1]['recall']:.3f}   （要求 ≥0.75）")
    print(f"\n已保存: {OUT}\\best.pt / metrics_by_class.csv / confusion_matrix.csv")

if __name__ == "__main__":
    main()
