"""Evaluate the ball CNN on a whole dataset segment, without capping negatives.

Usage: python tools/eval_ball.py seg_f.npz models/ball_v1.pt
Prints precision/recall of the raw candidates, of the CNN at several thresholds on every candidate,
and with negatives capped at 12,000 as in train_ball.py (the number logged during training).
"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "padel360"))
from ball_net import Net, to_tensor
seg, model = sys.argv[1], sys.argv[2]
D = np.load(seg); lab = np.load(seg.replace(".npz", "_lab.npy")).astype(np.int64)
fx = seg.replace(".npz", "_fix.npy")
if os.path.exists(fx):
    for i, l in np.load(fx): lab[int(i)] = int(l)
keep = np.where(lab >= 0)[0]
net = Net(); net.load_state_dict(torch.load(model, map_location="cpu")); net.eval()
dev = "mps" if torch.backends.mps.is_available() else "cpu"; net.to(dev)
ps = []
with torch.no_grad():
    for i in range(0, len(keep), 2048):
        k = keep[i:i+2048]
        X = np.concatenate([D["x3"][k], D["xc"][k]], -1)
        ps.append(torch.sigmoid(net(to_tensor(X).to(dev))).cpu().numpy().ravel())
p = np.concatenate(ps); y = lab[keep]
print(f"candidates {len(y)}  balls {int(y.sum())}  excluded {int((lab<0).sum())}  fix={os.path.exists(fx)}")
print(f"candidates only: precision {y.mean():.4f} recall 1.00")
for th in (0.5, 0.7, 0.9):
    pr = p > th; tp = (pr & (y == 1)).sum()
    print(f"thr {th}: precision {tp/max(1,pr.sum()):.3f} recall {tp/max(1,(y==1).sum()):.3f}  FP {int((pr&(y==0)).sum())}")
# capped (as in training)
rng = np.random.default_rng(0); neg = np.where(lab == 0)[0]; pos = np.where(lab == 1)[0]
negc = set(rng.choice(neg, min(len(neg), 12000), replace=False).tolist()) | set(pos.tolist())
m = np.array([i in negc for i in keep]); pr = p[m] > 0.5; yy = y[m]; tp = (pr & (yy == 1)).sum()
print(f"capped 12k (as reported): precision {tp/max(1,pr.sum()):.3f} recall {tp/max(1,(yy==1).sum()):.3f}")
