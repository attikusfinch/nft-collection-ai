"""Validate continuous noise strength separately from the main comparison."""

from network32 import HERE, PREV, t, D, base, json
from weights import Integer32, Integer
from compare import predict, features, pack, count_faces, m
from weights import lookup


@t.no_grad()
def run():
    ids = m.random_ids(100, 87198)
    raw, _, _ = base.pool()
    pool = features(t.cat([raw, raw.flip(2)]))
    net = Integer32(HERE / "model.bin", both_styles=True)
    old = Integer(PREV / "model.bin", both_styles=True)
    results = {}
    for gain in [0, 1, 1.12, 1.25, 1.4, 1.6]:
        net.lut = t.tensor(list(lookup(gain)), device=D)
        x = predict(net if gain else old, ids)
        f = features(x)
        near = 1 - (f @ pool.T).amax(1)
        vals = dict(
            faces=count_faces(x),
            packing=sum(pack(p) for p in f.split(100)),
            far=int((near > 0.30).sum()),
            median=float(near.median()),
        )
        print(gain, vals, flush=True)
        results[gain or "portrait"] = vals
    (HERE / "gain.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
