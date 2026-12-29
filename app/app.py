"""Gradio demo: upload a receipt photo, get SELLER / ADDRESS / TIMESTAMP / TOTAL_COST.

    python app/app.py --adapter models/lora_qwen3vl4b_receipts [--share]

Needs a CUDA GPU (about 10 GB). Without --adapter only the zero-shot model is available.
"""
import argparse
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from extract import extract, load  # noqa: E402

MODES = ["LoRA", "Zero-shot", "Compare both"]


def build_demo(model, processor, examples=None):
    has_lora = hasattr(model, "disable_adapter")

    def run(image, mode):
        if image is None:
            raise gr.Error("Upload a receipt photo first.")
        lora = extract(model, processor, image, use_lora=True) if mode != "Zero-shot" else None
        zero = extract(model, processor, image, use_lora=False) if mode != "LoRA" else None

        def show(r):
            if r is None:                                # this model was not run
                return None
            return r["fields"] if r["fields"] is not None else {"raw output (not valid JSON)": r["raw"]}

        times = " · ".join(f"{name}: {r['seconds']} s" for name, r in [("LoRA", lora), ("Zero-shot", zero)] if r)
        return show(lora), show(zero), times

    with gr.Blocks(title="Vietnamese receipt extraction") as demo:
        gr.Markdown("# Vietnamese receipt extraction\n"
                    "Qwen3-VL-4B reads a receipt photo and returns seller, address, date and total. "
                    "Compare the base model (zero-shot) with the LoRA fine-tuned one.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Receipt photo")
                mode = gr.Radio(MODES if has_lora else ["Zero-shot"],
                                value="Compare both" if has_lora else "Zero-shot", label="Model")
                button = gr.Button("Extract", variant="primary")
            with gr.Column():
                out_lora = gr.JSON(label="LoRA fine-tuned", visible=has_lora)
                out_zero = gr.JSON(label="Zero-shot")
                timing = gr.Markdown()
        button.click(run, [image, mode], [out_lora, out_zero, timing])
        if examples:
            gr.Examples(examples, inputs=image)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="folder with adapter_config.json")
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    args = ap.parse_args()
    model, processor = load(args.adapter)
    build_demo(model, processor).launch(share=args.share)


if __name__ == "__main__":
    main()
