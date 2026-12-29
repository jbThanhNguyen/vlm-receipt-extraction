"""Load Qwen3-VL (+ optional LoRA adapter) and extract the 4 receipt fields from one image.

Uses exactly the prompt, image size and greedy decoding of the evaluation notebooks (04, 06, 07).
"""
import json
import os
import re
import tempfile
import time

import torch
from PIL import Image

BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
MAX_SIDE = 1280

PROMPT = """Đây là ảnh một hóa đơn bán hàng tiếng Việt.
Hãy trích xuất 4 thông tin sau và CHỈ trả về đúng một object JSON, không giải thích gì thêm:
{
  "SELLER": "tên cửa hàng",
  "ADDRESS": "địa chỉ cửa hàng",
  "TIMESTAMP": "ngày giờ in trên hóa đơn",
  "TOTAL_COST": "tổng tiền phải thanh toán"
}
Giữ nguyên chữ như trên hóa đơn. Thông tin nào không có thì để null."""


def load(adapter=None, base=BASE_MODEL):
    """Return (model, processor). With an adapter, the LoRA can be switched off per call."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(base, dtype=torch.float16, device_map="cuda:0")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, AutoProcessor.from_pretrained(base)


def parse_json(text):
    """First {...} block in the answer -> dict; None if missing or invalid."""
    m = re.search(r"\{.*\}", str(text), re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def _generate(model, processor, path, max_new_tokens):
    messages = [{"role": "user", "content": [{"type": "image", "image": path},
                                             {"type": "text", "text": PROMPT}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


@torch.inference_mode()
def extract(model, processor, image, use_lora=True, max_new_tokens=256):
    """image: file path or PIL image. Returns {"fields": dict | None, "raw": str, "seconds": float}."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    fd, path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    img.save(path)

    has_lora = hasattr(model, "disable_adapter")
    t0 = time.time()
    try:
        if has_lora and use_lora:                      # as evaluated in notebooks 06 / 07
            with torch.autocast("cuda", dtype=torch.float16):
                raw = _generate(model, processor, path, max_new_tokens)
        elif has_lora:                                 # same weights, LoRA switched off = zero-shot
            with model.disable_adapter():
                raw = _generate(model, processor, path, max_new_tokens)
        else:
            raw = _generate(model, processor, path, max_new_tokens)
    finally:
        os.remove(path)
    return {"fields": parse_json(raw), "raw": raw, "seconds": round(time.time() - t0, 1)}
