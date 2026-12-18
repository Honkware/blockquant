"""Post-quant greedy sample generation for verification and model cards."""
from __future__ import annotations

from pathlib import Path


def _sample_generate(quant_dir: Path, prompt: str, max_new_tokens: int = 256) -> str | None:
    """Generate one greedy sample completion from a freshly quantized model."""
    if "svg" in prompt.lower():
        max_new_tokens = max(max_new_tokens, 2048)
    try:
        from exllamav3 import Cache, Config, Generator, GreedySampler, Model, Tokenizer
    except Exception as e:  # ignore: optional sample generation skipped if exllamav3 import fails
        print(f"[sample] WARN import failed: {type(e).__name__}: {e}", flush=True)
        return None

    model = None
    try:
        text, special = prompt, False
        stop: list = []
        end_strs = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>")
        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(str(quant_dir))
            if getattr(hf_tok, "chat_template", None):
                text = hf_tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                special = True
            if hf_tok.eos_token_id is not None:
                stop.append(hf_tok.eos_token_id)
            for t in end_strs:
                tid = hf_tok.convert_tokens_to_ids(t)
                if isinstance(tid, int) and tid >= 0 and tid != hf_tok.unk_token_id:
                    stop.append(tid)
        except Exception:
            text, special = prompt, False

        config = Config.from_directory(str(quant_dir))
        model = Model.from_config(config)
        cache = Cache(model, max_num_tokens=4096)
        model.load()
        tokenizer = Tokenizer.from_config(config)
        gen = Generator(model, cache, tokenizer)
        out = gen.generate(
            prompt=text,
            max_new_tokens=max_new_tokens,
            sampler=GreedySampler(),
            completion_only=True,
            encode_special_tokens=special,
            add_bos=not special,
            stop_conditions=(list(dict.fromkeys(stop)) or None),
        )
        resp = out if isinstance(out, str) else (out[0] if out else "")
        resp = (resp or "").strip()
        for t in end_strs + ("<|endoftext|>",):
            if t in resp:
                resp = resp.split(t, 1)[0].strip()
        return resp or None
    except Exception as e:  # ignore: non-fatal sample generation error; logged below
        print(f"[sample] WARN generation failed: {type(e).__name__}: {e}", flush=True)
        return None
    finally:
        try:
            if model is not None:
                model.unload()
        except Exception:  # ignore: best-effort model unload in finally
            pass
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # ignore: best-effort CUDA cache release in finally
            pass
