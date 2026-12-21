"""Count visually separated samples, with all source photos and flips as references."""

from evaluate import ROOT, t, base, m, Integer, features, json


@t.no_grad()
def main():
    net = Integer(ROOT / "model.bin")
    raw = base.pool()[0]
    ref = features(t.cat((raw, raw.flip(2))))
    ids = m.random_ids(2000)
    scenes = {}
    for i, s in enumerate(m.scenes):
        sample = ids[i * 2000 : i * 2000 + 2000]
        x = t.cat([net(sample[j : j + 250]) for j in range(0, 2000, 250)])
        f = features(x)
        nearest = 1 - (f @ ref.T).amax(1)
        d = (1 - f @ f.T).cpu().numpy()
        scenes[s] = dict(
            packing={str(a): m.count(d, a) for a in (0.25, 0.30, 0.35, 0.45)},
            far=int((nearest > 0.30).sum()),
            nearest=m.quant(nearest),
        )
    report = dict(
        samples=40000,
        packing=sum(r["packing"]["0.3"] for r in scenes.values()),
        far=sum(r["far"] for r in scenes.values()),
        scenes=scenes,
    )
    (ROOT / "census.json").write_text(json.dumps(report, indent=2))
    print(report["packing"], report["far"], scenes[6])


if __name__ == "__main__":
    main()
