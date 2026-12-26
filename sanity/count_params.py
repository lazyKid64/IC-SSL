"""Count registered parameters and those that receive a gradient from the training loss.

At initialisation many gradients are exactly zero because the value matrices start at zero, so all
parameters are first moved by small random noise; what is still zero afterwards is unused.
"""
import argparse
import csv
import os
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
from models.joint_model_image_modified import EndToEndLapPEICLTransformer  # noqa: E402

torch.manual_seed(0)
net = EndToEndLapPEICLTransformer(raw_dim=3, icl_type=2, use_ff=True, kernel="rbf")
with torch.no_grad():
    for q in net.parameters():
        q.add_(0.01 * torch.randn_like(q))
B = 16
x, y = torch.randn(B, 100, 3), torch.randint(0, 2, (B, 100))
order = torch.stack([torch.randperm(100) for _ in range(B)])
ctx, qry = torch.arange(20).expand(B, 20), torch.arange(20, 100).expand(B, 80)
feats = net(x)[1][:, :, -4:]
net.icl_tf.train_step(feats / feats.norm(dim=2, keepdim=True), y, order, ctx, qry)[2].backward()

paper = {"lap_model": 2592, "pe_model": 7684, "icl_tf": 576}
rows = []
for name, claimed in paper.items():
    ps = list(getattr(net, name).parameters())
    used = sum(int((q.grad != 0).sum()) for q in ps if q.grad is not None)
    rows.append([name, claimed, sum(q.numel() for q in ps), used])
rows.append(["total"] + [sum(r[i] for r in rows) for i in (1, 2, 3)])
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "param_count.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["module", "paper_table_7", "registered", "receive_gradient"])
    w.writerows(rows)
for r in rows:
    print(r)
