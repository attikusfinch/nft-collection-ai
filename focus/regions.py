"""Paired test of upper-face detail on separate seeds. Average related seeds before comparing."""

from face import HERE, PREV, t, D, F, json, base, Integer, Integer32, Focus
from compare import predict
from learn import smooth


@t.no_grad()
def run():
    meta = json.loads((PREV / "references.json").read_text())
    # Eight repeated noise draws per reference with identical low bits for both networks.
    rows = [(i, j) for i in range(60) for j in range(8) if meta["boxes"][i][j][2] > 0]
    ids = [
        (
            base.themes[i],
            ((j % 2) << 18)
            | ((j // 2) << 16)
            | ((k * 8123 + 219 + i * 941 + j * 77) & 65535),
        )
        for i, j in rows
        for k in range(8)
    ]
    x0, y0, w, h = (
        t.tensor([meta["boxes"][i][j] for i, j in rows], device=D)
        .float()[:, :, None, None]
        .unbind(1)
    )
    y, x = t.meshgrid(*[t.arange(128, device=D)] * 2, indexing="ij")
    # Exclude ears and outer corners. Approximate eye band, no landmark ground truth.
    band = (
        ((x - x0 - w * 0.5).abs() < w * 0.4) & (y > y0 + 0.18 * h) & (y < y0 + 0.58 * h)
    )
    target = base.pool()[0][[meta["ids"][i][j] for i, j in rows]]
    ref = (target - smooth(target, 5)) * band
    result = {"references": len(rows), "seeds": len(ids)}
    scores = []
    for name, net in [
        ("portrait", Integer(PREV / "model.bin", both_styles=True)),
        ("detail", Integer32(HERE.parent / "detail/model.bin", both_styles=True)),
        ("focus", Focus(HERE / "model.bin")),
    ]:
        out = predict(net, ids)
        hi = (out - smooth(out, 5)).reshape(len(rows), 8, 128, 128) * band[:, None]
        sim = F.cosine_similarity(hi.flatten(2), ref[:, None].flatten(2), dim=2).mean(1)
        err = (hi - ref[:, None]).abs().mean(1).sum((1, 2)) / band.sum((1, 2))
        scores.append((sim, err))
        result[name] = dict(similarity=float(sim.mean()), error=float(err.mean()))
    # Estimate how much the neural correction itself changes under new noise.
    from face import indices, roi, routing

    base_images = predict(Integer(HERE / "model.bin", both_styles=True), ids)
    crop = roi(routing()[indices(ids)])
    residual = (out - base_images)[crop].view(len(rows), 8, 48, 48)
    result["patch_residual_mae"] = float(residual.abs().mean())
    result["change_vs_mean_residual"] = float(
        (residual - residual.mean(1, keepdim=True)).abs().mean()
    )
    result["improved_similarity"] = int((scores[2][0] > scores[0][0]).sum())
    result["lower_error"] = int((scores[2][1] < scores[0][1]).sum())
    result["improved_vs_detail"] = int((scores[2][0] > scores[1][0]).sum())
    result["lower_error_vs_detail"] = int((scores[2][1] < scores[1][1]).sum())
    print(result)
    (HERE / "regions.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
