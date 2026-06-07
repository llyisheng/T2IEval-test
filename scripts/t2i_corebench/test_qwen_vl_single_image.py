from pathlib import Path
import json
import torch

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

image_path = Path("results_t2i_corebench_C_MI_full/samples/000000/00.png")
meta_path = Path("results_t2i_corebench_C_MI_full/samples/000000/metadata.json")

metadata = json.loads(meta_path.read_text())
checklist = metadata.get("checklist", [])

if not checklist:
    raise RuntimeError("No checklist found in metadata.json")

question = checklist[0].get("question")
if not question:
    raise RuntimeError("No question found in first checklist item")

prompt = (
    "You are an image evaluator for a text-to-image benchmark. "
    "Answer only yes or no. "
    f"Question: {question}"
)

print("Image:", image_path)
print("Question:", question)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": prompt},
        ],
    }
]

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
image_inputs, video_inputs = process_vision_info(messages)

inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
).to(model.device)

with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=16)

generated_ids_trimmed = [
    out_ids[len(in_ids):]
    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]

output_text = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)

print("Qwen answer:", output_text[0])
