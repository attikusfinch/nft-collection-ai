"""Offline, independent image recognizer. Never used as a generator loss.

Validate first on new images of the training combinations, then on the
separately rendered unseen pairs. No images from the evaluated generators
are used for fitting this classifier.
"""
import argparse
import time

import torch
from torch import nn
import torch.nn.functional as F
from data import dataset, extended_dataset, batch, label_view
from network import WITH_VIEWS, WITH_EXTRA, dimensions
from train import augment, heads, initialize, save_atomic
from vocabulary import CACHE


class Block(nn.Module):
    def __init__(self, inp, n):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inp, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n), nn.SiLU(),
            nn.Conv2d(n, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n), nn.SiLU(),
            nn.AvgPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class Recognizer(nn.Module):
    def __init__(self, extra=False):
        super().__init__()
        self.features = nn.Sequential(Block(3, 32), Block(32, 48), Block(48, 96), Block(96, 144))
        self.classifier = nn.Sequential(nn.Linear(144 * 16, 256, bias=False),
                                        nn.BatchNorm1d(256), nn.SiLU(),
                                        nn.Dropout(0.2), nn.Linear(256, sum(WITH_EXTRA if extra else WITH_VIEWS)))

    def forward(self, x):
        h = self.features(x).permute(0, 2, 3, 1).flatten(1)
        return self.classifier(h)


def accuracy(scores, y):
    sizes = dimensions(y.size(1) >= 4, y.size(1) == 6)
    heads = scores[:, :sum(sizes)].split(sizes, 1)
    pred = torch.stack([p.argmax(1) for p in heads], 1)
    good = pred.eq(y)
    return dict(n=len(y), correct=good.sum(0).tolist(), joint=int(good.all(1).sum()),
                triple=int(good[:, :3].all(1).sum()),
                appearance=int(torch.cat((good[:, :3], good[:, 4:]), 1).all(1).sum()),
                matrices=[torch.bincount(y[:, i]*k+pred[:, i], minlength=k*k).reshape(k, k).tolist()
                          for i, k in enumerate(sizes)])


@torch.no_grad()
def recognize(net, rgb):
    net.eval()
    device = next(net.parameters()).device
    def predict(x):
        x=x.to(device=device,dtype=torch.float32)
        if x.shape[-1]!=64:
            x=F.interpolate(x,size=64,mode="bicubic",antialias=True).round().clamp(0,255)
        return net(x/127.5-1)
    return torch.cat([predict(x) for x in rgb.split(128)])


def load_judge(device, file=CACHE / "judge.pt"):
    ckpt = torch.load(file, map_location=device, weights_only=True)
    net = Recognizer(ckpt.get("extra", False)).to(device, memory_format=torch.channels_last)
    net.load_state_dict(ckpt["model"])
    return net.eval().requires_grad_(False), ckpt["dataset"]


def train(args):
    device = args.device
    initialize(81299, device)
    if args.extra:
        data = extended_dataset(device=device)
        val = extended_dataset(device=device, validation=True)
    else:
        data = dataset(36, device=device)
        val = dataset(4, start=36, device=device)
    targets = torch.cat((val[1][:,:3], label_view(val[2], torch.zeros_like(val[2]))[:, None], val[1][:,3:]), 1)
    n = args.batch
    net = Recognizer(args.extra).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=device=="cuda")
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, 0.00005)
    t = time.monotonic()
    for step in range(1, args.steps+1):
        x, y = batch(data, n, device, views=True)
        # Augment the real data, never insert generated student images.
        x = augment(x, 1.1)
        x = x + torch.randn_like(x)*torch.rand((n, 1, 1, 1), device=device)*0.10
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=="cuda"):
            pred = net(x)
            loss = heads(pred, y)
        loss.backward()
        opt.step()
        decay.step()
        if step % 250 == 0 or step==args.steps:
            scores = recognize(net, val[0])
            a = accuracy(scores, targets)
            print(step, round(float(loss.detach()), 4), a["correct"], a["joint"], a["n"],
                  round(time.monotonic()-t, 2), flush=True)
            net.train()
    save_atomic({"model": net.state_dict(), "dataset": data[-1], "validation": val[-1],
                 "stats": a, "steps": args.steps, "extra":args.extra},
                CACHE / ("judge-extra.pt" if args.extra else "judge.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--steps", type=int, default=2400)
    train(parser.parse_args())
