"""Train the ball recogniser (ball_net.Net, 6 channels: 3 grey frames + colour).

Usage: python train_ball.py OUT.pt seg_a.npz seg_b.npz ... [--val seg_f.npz] [--epochs 25]
Labels are in seg_X_lab.npy (1 ball, 0 no, -1 excluded); optional manual fixes in seg_X_fix.npy
(array of [index, label]) take precedence.
"""
import argparse, os
import numpy as np, torch, torch.nn as nn
from ball_net import Net, to_tensor
from common import device


def load(path):
    D = np.load(path)
    lab = np.load(path.replace(".npz", "_lab.npy")).astype(np.int64)
    fx = path.replace(".npz", "_fix.npy")
    if os.path.exists(fx):
        for i, l in np.load(fx): lab[int(i)] = int(l)
    # at most 12,000 negatives per segment (almost all turf: that is enough)
    rng = np.random.default_rng(0)
    neg = np.where(lab == 0)[0]; pos = np.where(lab == 1)[0]
    neg = rng.choice(neg, min(len(neg), 12000), replace=False)
    keep = np.sort(np.r_[pos, neg])
    X = np.concatenate([D["x3"][keep], D["xc"][keep]], -1)       # 48x48x6
    return X, lab[keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("segs", nargs="+")
    ap.add_argument("--val"); ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    dev = device()
    Xs, Ys = zip(*[load(s) for s in a.segs])
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    print("train:", len(Y), "ball", int(Y.sum()))
    if a.val:
        Xv, Yv = load(a.val); print("val:", len(Yv), "ball", int(Yv.sum()))
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * (len(Y) // 256 + 1))
    pw = torch.tensor(min(5.0, float((Y == 0).sum()) / max(1, int(Y.sum()))), dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, Yt = to_tensor(X), torch.from_numpy(Y).float()
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(Yt)); tot = 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; xb = Xt[b].to(dev); yb = Yt[b].to(dev)
            # augmentations: 90 degree rotations, mirror, brightness
            kk = np.random.randint(4); xb = torch.rot90(xb, kk, (2, 3))
            if np.random.rand() < 0.5: xb = xb.flip(3)
            xb = (xb * (0.8 + 0.4 * torch.rand(len(b), 1, 1, 1, device=dev))).clamp(0, 1)
            loss = lossf(net(xb), yb); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        msg = f"epoch {ep + 1}: loss {tot / len(Yt):.3f}"
        if a.val:
            net.eval()
            with torch.no_grad():
                pv = torch.cat([torch.sigmoid(net(to_tensor(Xv[i:i + 1024]).to(dev))).cpu() for i in range(0, len(Yv), 1024)]).numpy()
            pr = pv > 0.5
            prec = (pr & (Yv == 1)).sum() / max(1, pr.sum()); rec = (pr & (Yv == 1)).sum() / max(1, (Yv == 1).sum())
            msg += f"  val precision {prec:.2f} recall {rec:.2f}"
        print(msg, flush=True)
    torch.save(net.state_dict(), a.out)
    print("saved", a.out)
