"""How good can a decoder of TVM size be? Autoencoder with a free encoder."""
import argparse, sys, time, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fusion"))
from breeds import Critic, Eyes, VALIDATION, batch, corpus, similar
from detail import DetailCritic, lattice, local_edges
from contours import contour_loss
from face_loss import PortraitCritic, portrait_pairs
from eye_loss import centers, windows
from landmarks import load_locator
from train import seams
from vision import Vision
from vocabulary import CACHE
from layers import Decoder, Encoder, Experts, blend, ste

def corpus_cached(device, eyes, grow=False):
    f, big, more = HERE/"tmp/corpus.pt", HERE/"tmp/corpus-big.pt", HERE/"tmp/more"
    if big.exists():
        f = big
    elif grow:
        # New drawings go last, so the validation rows stay the same.
        import breeds
        old, breeds.DATA = breeds.DATA, more
        d = corpus("cpu" if device == "cpu" else device, eyes); breeds.DATA = old
        d = tuple(torch.cat((a, b.cpu())) for a, b in zip(torch.load(f, weights_only=True), d))
        torch.save(d, big); f = big; print("drawings", len(d[0]), flush=True)
    if f.exists():
        return tuple(t.to(device) for t in torch.load(f, weights_only=True))
    d = corpus(device, eyes)
    torch.save(tuple(t.cpu() for t in d), f)
    return d

def quant(z, noise=0.):
    z = 32 + 11*z
    if noise:
        z = z + torch.randn_like(z)*noise
    return ste(z, z.round()).clamp(0, 63)

def sheet(rows, path):
    from PIL import Image
    x = torch.cat([torch.cat(list(r), 2) for r in rows], 1)
    Image.fromarray(x.clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()).save(path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ae32"); ap.add_argument("--c", type=int, default=32)
    ap.add_argument("--a", type=int, default=44); ap.add_argument("--b", type=int, default=24)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pre", type=int, default=0); ap.add_argument("--mid", type=int, default=0)
    ap.add_argument("--flat", type=int, default=0); ap.add_argument("--fine", type=int, default=0); ap.add_argument("--h", type=int, default=160); ap.add_argument("--u", type=int, default=40); ap.add_argument("--repeat", type=int, default=0); ap.add_argument("--look", type=float, default=2.); ap.add_argument("--grow", action="store_true"); ap.add_argument("--init"); ap.add_argument("--easy", type=float, default=0.); ap.add_argument("--adv", type=float, default=.6); ap.add_argument("--l1", type=float, default=10.)
    a = ap.parse_args()
    dev = "cuda"; torch.manual_seed(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    out = HERE/"tmp"/a.name; out.mkdir(parents=True, exist_ok=True)
    eyes_at = load_locator(dev, CACHE/"eyes.pt"); data = corpus_cached(dev, eyes_at, a.grow)
    face_at = load_locator(dev, CACHE/"face.pt")
    enc, dec = Encoder(a.c, fine=a.fine).to(dev, memory_format=torch.channels_last), Decoder(a.c, a.a, a.b, pre=a.pre, mid=a.mid, flat=a.flat, repeat=a.repeat, fine=a.fine).to(dev)
    vision, critic = Vision().to(dev), Critic().to(dev)
    detail, face, eyes = DetailCritic().to(dev), PortraitCritic().to(dev), Eyes().to(dev)
    D = nn.ModuleList([critic, detail, face, eyes])
    if a.init:
        s = torch.load(HERE/"tmp"/a.init/"ae.pt", map_location=dev, weights_only=True)
        if a.flat: s["dec"]["up2.b"] = s["dec"]["up2.b"].mean((2, 3), keepdim=True)
        if a.flat > 1: s["dec"]["up1.b"] = s["dec"]["up1.b"].mean((2, 3), keepdim=True)
        enc.load_state_dict(s["enc"], strict=False); own = dec.state_dict()
        if s["dec"]["rgb.w"].shape[1] < a.b: dec.widen(s["dec"])
        else: dec.load_state_dict({k: v for k, v in s["dec"].items() if k in own and v.shape == own[k].shape}, strict=False)
        D.load_state_dict(s["critics"])
        if a.pre and "pre.w" not in s["dec"]:
            # Start from exactly the old drawing. Copies of the latent use rows that UP1 does not shift.
            with torch.no_grad():
                at, up, old = 4*(a.pre//8), dec.up1, s["dec"]["up1.w"]
                dec.pre.calibrate(quant(enc(batch(data, 64, VALIDATION)[0])), None)
                dec.pre.w[at:at+a.c] = torch.eye(a.c, device=dev); dec.pre.b[:, at:at+a.c] = 0
                up.w.zero_(); up.w[:, at:at+a.c] = old; up.ready.fill_(True)
        with torch.no_grad():
            z = torch.cat([enc.net(batch(data, 64, VALIDATION)[0]) for _ in range(16)])
            enc.mu.copy_(z.mean((0, 2, 3), keepdim=True)); enc.sd.copy_(z.std((0, 2, 3), keepdim=True)/.84)
    with torch.no_grad():
        dec(quant(enc(batch(data, 64, VALIDATION)[0])))
    tiny = Experts(a.c, a.h, a.u).to(dev)
    if a.init and s.get("tiny"): tiny.load_state_dict(s["tiny"])
    opt = torch.optim.Adam([dict(params=enc.parameters(), lr=3e-4), dict(params=[p for n, p in dec.named_parameters() if n.endswith("w")], lr=2e-3),
                            dict(params=[p for n, p in dec.named_parameters() if n.endswith("b")], lr=3e-2)], betas=(.0, .99), fused=True)
    if a.easy:
        with torch.no_grad():
            q = batch(data, 256, VALIDATION); w = q[1].clone(); w[:, 0] = 4*w[:, 0]+q[2]
            x = quant(enc(q[0])); tiny(blend(x, torch.randn_like(x)*9.22+32, 32), torch.full((256,), 2, device=dev), w)
        P = list(tiny.named_parameters()); big = lambda n: n.endswith("w") or "shared" in n or "skip" in n
        ot = torch.optim.Adam([dict(params=[p for n, p in P if big(n)], lr=1.5e-3), dict(params=[p for n, p in P if not big(n)], lr=6e-2)], betas=(.9, .99), fused=True)
    base = [g["lr"] for g in opt.param_groups]
    od = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0., .99), fused=True)
    logs, t0 = [], time.time()
    for step in range(1, a.steps+1):
        m = min(1, step/200)*(.05+.95*.5*(1+math.cos(math.pi*step/a.steps)))
        for g, lr in zip(opt.param_groups, base): g["lr"] = lr*m
        real, y, k = batch(data, a.batch, VALIDATION)
        t = y.clone(); t[:, 0] = 4*y[:, 0]+k
        with torch.autocast(dev, dtype=torch.bfloat16):
            z = enc.unit(real)
        z = z.float()
        fake = dec(quant(z, 1.))/127.5-1
        easy = z.new_zeros(())
        if a.easy:
            # The code must also be one that the on-chain denoiser can restore.
            q = quant(z).repeat(3, 1, 1, 1); i = torch.arange(1, 4, device=dev).repeat_interleave(a.batch)
            x = blend(q, torch.randn_like(q)*9.22+32, 16.*i[:, None, None, None]).clamp(0, 63)
            easy = ((tiny(x, i, t.repeat(3, 1))-q)/9.22).square().mean()
        frame = vision.frame(a.batch, .3)
        adv = a.adv*min(1, max(0, step-500)/1000)
        xy = centers(eyes_at, real); jit = torch.randint(-2, 3, (a.batch, 1, 2), device=dev)
        good, own = windows(real, xy+jit), windows(fake, xy+jit)
        pred, act, _ = portrait_pairs(face_at, fake, real)
        with torch.autocast(dev, dtype=torch.bfloat16):
            with torch.no_grad(): target = vision(real, frame)
            seen = vision(fake, frame)
            D.requires_grad_(True)
            dl = critic.loss(target, seen, t)+detail.loss(fake, real)+face.loss(act, pred)+eyes.loss(good, own, t)
        od.zero_grad(set_to_none=True); dl.backward(); od.step(); D.requires_grad_(False)
        with torch.autocast(dev, dtype=torch.bfloat16):
            T = dict(sim=8*similar(target, seen), critic=adv*critic.penalty(seen, t), detail=-.4*adv*detail(fake).mean(), face=-.4*adv*face(pred).mean(), eyes=-.4*adv*eyes(own, t).mean())
        T.update(l1=a.l1*(fake-real).abs().mean(), look=a.look*(good-own).abs().mean(), l2=6*(F.avg_pool2d(fake, 4)-F.avg_pool2d(real, 4)).abs().mean(),
                 edges=4*local_edges(fake, real), contour=contour_loss(fake, real),
                 grid=6*(lattice(fake, real, 8)+lattice(fake, real, 4)+seams(fake, real, 4)+.5*seams(fake, real, 8)),
                 kl=.02*(z.square().mean((0, 2, 3))-1).square().mean()+.02*z.mean((0, 2, 3)).square().mean()+.01*F.relu(z.abs()-2.6).mean())
        T["easy"] = a.easy*min(1, step/1000)*easy
        if a.easy: ot.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True); sum(T.values()).backward()
        if a.easy:
            for p in tiny.parameters():
                if p.grad is not None: p.grad.div_(max(1e-3, a.easy*min(1, step/1000)))
            nn.utils.clip_grad_norm_(tiny.parameters(), 5.); ot.step()
        nn.utils.clip_grad_norm_([*enc.parameters(), *dec.parameters()], 20.); opt.step()
        logs.append(torch.stack([dl.detach(), *(v.detach() for v in T.values())]))
        if step % 250 == 0:
            v = torch.stack(logs).mean(0); logs = []; assert torch.isfinite(v).all()
            print(step, "d %.2f" % v[0], *(f"{n} {u:.3f}" for n, u in zip(T, v[1:].tolist())), f"{(time.time()-t0)/step*1000:.0f}ms", flush=True)
        if step % 2000 == 0 or step == a.steps:
            with torch.no_grad():
                x = data[0][:32].float(); r = dec(quant(enc(x/127.5-1)))
                mse = sum((dec(quant(enc(q.float()/127.5-1)))-q).square().mean().item() for q in data[0][:VALIDATION].split(64))/12
            print("val psnr", 10*math.log10(255**2/mse), flush=True)
            sheet([v for i in range(0, 32, 8) for v in (x[i:i+8], r[i:i+8])], out/"sheet.png")
            torch.save(dict(enc=enc.state_dict(), dec=dec.state_dict(), args=vars(a), critics=D.state_dict(), tiny=tiny.state_dict()), out/"ae.pt")
