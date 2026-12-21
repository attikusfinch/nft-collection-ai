"""Train only the local residual. All Portrait pixels outside the ROI remain untouched."""

from face import (
    HERE,
    PREV,
    Face,
    blocks,
    roi,
    routing,
    base,
    t,
    D,
    json,
    lookup,
    Integer,
    predict,
    write_layers,
    smooth,
)
import time
import copy
from PIL import Image


def data():
    meta = json.loads((PREV / "references.json").read_text())
    ref = base.pool()[0][t.tensor(meta["ids"], device=D).flatten()] / 255
    net = Integer(PREV / "model.bin", both_styles=True)
    net.lut = t.tensor(list(lookup(1.25)), device=D)
    samples = []
    for index in range(10):
        ids = [
            (
                theme,
                ((j % 2) << 18)
                | ((j // 2) << 16)
                | ((index * 4999 + k * 1679 + 1489) & 65535),
            )
            for k, (theme, j) in enumerate(
                (th, j) for th in base.themes for j in range(8)
            )
        ]
        samples.append(predict(net, ids) / 255)
    return ref, t.stack(samples)


@t.no_grad()
def export(net):
    body = bytearray((PREV / "model.bin").read_bytes())
    body[:256] = lookup(1.25)
    (HERE / "model.bin").write_bytes(body)
    with (HERE / "restore.bin").open("wb") as f:
        write_layers(f, net)
        codes = (net.codes.clamp(0, 1) * 63).round().view(480, -1)
        t.cat([routing()[:, None], codes], 1).byte().cpu().numpy().tofile(f)


def run(steps=4200):
    t.manual_seed(87234)
    t.backends.cuda.matmul.allow_tf32 = True
    ref, raw = data()
    loc = roi(routing())
    orig = t.stack([a[loc] for a in raw])
    src = ref[loc]
    v = t.arange(48, device=D)
    w = (t.minimum(v, 47 - v) / 6).clamp_max(1.0)
    fade = w[None, :] * w[:, None]
    # Restore the high-frequency band and retain seed-specific illumination.
    dif = src - orig.mean(0)
    fixed = (dif - 0.83 * smooth(dif, 9)) * fade
    net = Face()
    with t.no_grad():
        x = blocks(fixed).flatten(0, 1)
        _, eig = t.linalg.eigh(x.T @ x)
        basis = eig[:, -16:]
        code = x @ basis
        scale = code.std(0).clamp_min(0.04) * 5
        net.codes.copy_((code / scale + 0.5).clamp(0.04, 0.96).reshape(480, 36, 16))
        net.layers[0].w[:, :, :64] *= 0.1
        net.layers[0].w[0, :16, 64:] = t.eye(16, device=D)
        net.layers[1].w[0, :, :16] = basis * scale
    avg = copy.deepcopy(net).requires_grad_(False)
    opt = t.optim.Adam(
        [
            dict(params=net.layers.parameters(), rate=0.0013),
            dict(params=[net.codes], rate=0.007),
        ],
        betas=(0.8, 0.98),
        fused=True,
    )
    start = time.time()
    for it in range(steps):
        ids = t.randint(480, (128,), device=D)
        x = orig[t.randint(len(orig), (128,), device=D), ids]
        goal = (x + fixed[ids] + 0.18 * fade * (src[ids] - smooth(src[ids], 3))).clamp(
            0, 1
        )
        pred = net(x, ids, drop=True)
        err = pred - goal
        loss = (
            err.abs().mean()
            + 0.6 * err.square().mean()
            + 0.20 * (err.diff(dim=1).abs().mean() + err.diff(dim=2).abs().mean())
        )
        loss += (
            0.32 * smooth(err, 5).abs().mean()
            + 0.44 * ((pred - x).abs() * (1 - fade)).mean()
        )
        for group in opt.param_groups:
            group["lr"] = group["rate"] * (1 - 0.93 * it / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.04)
            if (it + 1) % 700 == 0:
                test = avg(orig[0], t.arange(480, device=D))
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(loss),
                    float((test - src).abs().mean()),
                    flush=True,
                )
                a = raw[0].clone()
                a[loc] = test
                sel = t.tensor(
                    [i * 24 + j for i in [3, 5, 6, 12, 13, 16] for j in [0, 1, 4, 6]],
                    device=D,
                )
                out = (
                    t.stack([raw[0][sel], a[sel]], 1)
                    .view(6, 8, 128, 128)
                    .transpose(1, 2)
                    .reshape(768, 1024)
                )
                Image.fromarray((out * 255).round().byte().cpu().numpy()).save(
                    HERE / "preview.png"
                )
                t.save(avg.state_dict(), HERE / "face.pt")
                export(avg)


if __name__ == "__main__":
    run()
