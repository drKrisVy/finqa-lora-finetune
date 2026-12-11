"""Loading the base model / LoRA adapter and generating programs."""
import os
import pathlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 2)))


def load_base():
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model.eval()
    return tok, model


def load_finetuned(adapter_dir):
    from peft import PeftModel
    tok, model = load_base()
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()   # faster generation: fold LoRA weights into the base
    model.eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, messages_batch, max_new_tokens=48):
    """Greedy decoding for a batch of chat conversations; returns the new text for each."""
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [t.strip().split("\n")[0].strip() for t in texts]
