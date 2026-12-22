"""Deterministic schedule for local FLUX data generation."""

import argparse
import json
import time
from config import OUTPUT, THEMES, VIEWS, texts, EYEWEAR_START, eyewear_texts

BASE = 39000000


def sample(t, r):
    i = THEMES.index(t)
    view = (r + 5 * i) % len(VIEWS)
    prompt = view * len(THEMES) + i
    if t == 55 and r >= EYEWEAR_START:
        prompt = len(THEMES) * len(VIEWS) + (r - EYEWEAR_START) % len(eyewear_texts())
    return dict(theme=t, seed=BASE + r * 64 + t, prompt=prompt, round=r)


def path(s):
    return OUTPUT / "raw" / f"{s['theme']:02}" / f"{s['seed']}.rgb"


def setup(side):
    cfg = dict(side=side, steps=4, model="FLUX.2-klein-4B", base=BASE, prompts=texts())
    manifest = OUTPUT / "schedule.json"
    if json.loads((OUTPUT / "emb" / "texts.json").read_text()) != texts():
        raise ValueError("Prompt cache mismatch")
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("Schedule changed. Use a separate output directory.")
    if not manifest.exists():
        manifest.write_text(json.dumps(cfg, indent=2))
    extra = eyewear_texts()
    if json.loads((OUTPUT / "emb" / "eyewear.json").read_text()) != extra:
        raise ValueError("Run teacher.py for the additional prompts")
    change = dict(
        theme=55, first_round=EYEWEAR_START, offset=len(texts()), prompts=extra
    )
    schedule = OUTPUT / "eyewear.json"
    if schedule.exists() and json.loads(schedule.read_text()) != change:
        raise ValueError("Eyewear schedule mismatch")
    if not schedule.exists():
        if any(path(sample(55, r)).exists() for r in range(EYEWEAR_START, 750)):
            raise ValueError("New prompt schedule would relabel existing frames")
        schedule.write_text(json.dumps(change, indent=2))
    for t in THEMES:
        path(sample(t, 0)).parent.mkdir(parents=True, exist_ok=True)


class Renderer:
    def __init__(self, side, batch):
        import teacher
        import torch

        setup(side)
        self.side, self.batch = side, batch
        self.emb = torch.cat(
            [
                torch.load(OUTPUT / "emb" / f"{i}.pt", weights_only=True, mmap=True)
                for i in range(0, len(texts()) + len(eyewear_texts()), 6)
            ]
        )
        self.pipe = teacher.decoder()
        self.pipe.set_progress_bar_config(disable=True)

    def draw(self, part):
        import torch

        with torch.inference_mode():
            gens = [torch.Generator(device="cuda").manual_seed(s["seed"]) for s in part]
            im = self.pipe(
                prompt_embeds=self.emb[[s["prompt"] for s in part]].to("cuda"),
                width=self.side,
                height=self.side,
                num_inference_steps=4,
                guidance_scale=1.0,
                generator=gens,
                output_type="pt",
            ).images
            if not torch.isfinite(im).all():
                raise FloatingPointError("Invalid image")
            out = (
                torch.nn.functional.interpolate(
                    im.float(), size=128, mode="bicubic", antialias=True
                )
                .clamp(0, 1)
                .mul(255)
                .round()
                .byte()
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            for s, a in zip(part, out, strict=True):
                p = path(s)
                tmp = p.with_suffix(".part")
                tmp.write_bytes(a.tobytes())
                tmp.replace(p)

    def render(self, items):
        import torch

        items = [
            s for s in items if not path(s).exists() or path(s).stat().st_size != 49152
        ]
        i = 0
        start = time.monotonic()
        while i < len(items) and not (OUTPUT / "STOP").exists():
            part = items[i : i + self.batch]
            try:
                self.draw(part)
            except torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                print("Reducing batch to", self.batch, flush=True)
                continue
            i += len(part)
            print(
                "images",
                i,
                len(items),
                round(time.monotonic() - start, 2),
                "s",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "GB",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--side", type=int, default=320)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--rounds", type=int, default=4)
    a = p.parse_args()
    Renderer(a.side, a.batch).render(
        [sample(t, r) for r in range(a.rounds) for t in THEMES]
    )
