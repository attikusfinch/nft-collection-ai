"""Offline FLUX.2-klein-4B teacher. Encode prompts once, then release Qwen VRAM."""

import os
import sys
import json
from config import OUTPUT, MODELS, texts, eyewear_texts

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(MODELS.parent / ".libs"))
import torch
from diffusers import Flux2KleinPipeline

torch.set_num_threads(4)
base = MODELS


def weights(module, folder, prefix=""):
    import numpy as np

    state = {}
    required = set(module.state_dict())
    for f in sorted((base / folder).glob("*.safetensors")):
        with f.open("rb") as fd:
            n = int.from_bytes(fd.read(8), "little")
            hdr = json.loads(fd.read(n))
        raw = np.memmap(f, mode="r", dtype="uint8")
        for name, info in hdr.items():
            key = name.removeprefix(prefix)
            if key not in required:
                continue
            a, b = info["data_offsets"]
            dtype = {
                "BF16": torch.bfloat16,
                "F32": torch.float32,
                "F16": torch.float16,
            }[info["dtype"]]
            state[key] = (
                torch.from_numpy(raw[8 + n + a : 8 + n + b].copy())
                .view(dtype)
                .reshape(info["shape"])
                .to("cuda", torch.bfloat16)
            )
        del raw
    module.load_state_dict(state, assign=True, strict=True)
    return module.eval().to("cuda")


def encode(texts, offset=0):
    from accelerate import init_empty_weights
    from transformers import Qwen3Config, Qwen3Model, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    cfg = Qwen3Config.from_pretrained(base / "text_encoder", local_files_only=True)
    cfg.num_hidden_layers = 28
    cfg.layer_types = cfg.layer_types[:28]
    with init_empty_weights():
        enc = Qwen3Model(cfg)
    enc = weights(enc, "text_encoder", "model.")
    for i in range(0, len(texts), 6):
        z = Flux2KleinPipeline._get_qwen3_prompt_embeds(
            enc,
            tokenizer,
            texts[i : i + 6],
            max_sequence_length=128,
            device=torch.device("cuda"),
        )
        torch.save(z.cpu().contiguous(), OUTPUT / "emb" / f"{offset + i}.pt")
        if i % 60 == 0:
            print("text", i, len(texts), flush=True)


def decoder():
    from accelerate import init_empty_weights
    from diffusers import (
        Flux2Transformer2DModel,
        AutoencoderKLFlux2,
        FlowMatchEulerDiscreteScheduler,
    )

    with init_empty_weights():
        net = Flux2Transformer2DModel.from_config(
            Flux2Transformer2DModel.load_config(base / "transformer")
        )
    net = weights(net, "transformer")
    vae = AutoencoderKLFlux2.from_pretrained(
        base / "vae", local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        base / "scheduler", local_files_only=True
    )
    return Flux2KleinPipeline(
        transformer=net,
        vae=vae,
        scheduler=scheduler,
        text_encoder=None,
        tokenizer=None,
        is_distilled=True,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        folder = OUTPUT / "emb"
        folder.mkdir(exist_ok=True, parents=True)
        prompts = texts()
        manifest = folder / "texts.json"
        if manifest.exists():
            assert json.loads(manifest.read_text()) == prompts
        else:
            encode(prompts)
            manifest.write_text(json.dumps(prompts, indent=2))
        extra = eyewear_texts()
        manifest = folder / "eyewear.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != extra:
                raise ValueError("Eyewear prompt cache mismatch")
        else:
            encode(extra, offset=len(prompts))
            manifest.write_text(json.dumps(extra, indent=2))
        print("ready", len(prompts) + len(extra))
