import json
import torch
import numpy as np
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
from tqdm.auto import tqdm
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = ROOT / "models" / "clip" / "finetuned"
PROMPTS_FILE = ROOT / "prompts" / "processed_prompts.json"
OUT_EMBEDS = ROOT / "models" / "clip" / "prompt_embeddings.npy"

print(f"Loading model from {MODEL_DIR}...")
model = CLIPModel.from_pretrained(MODEL_DIR).to(DEVICE)
processor = CLIPProcessor.from_pretrained(MODEL_DIR)
model.eval()

print("Loading prompts...")
with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
    prompts_dict = json.load(f)

all_prompts = []
for class_name, class_prompts in prompts_dict.items():
    all_prompts.extend(class_prompts)

print(f"Total prompts: {len(all_prompts)}")

print("Computing embeddings...")
text_embeddings = []
batch_size = 32

with torch.no_grad():
    for i in tqdm(range(0, len(all_prompts), batch_size)):
        batch = all_prompts[i:i+batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
        
        input_ids = inputs["input_ids"].to(DEVICE)
        attention_mask = inputs["attention_mask"].to(DEVICE)
        
        outputs = model.text_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        features = model.text_projection(outputs.pooler_output)
        features = F.normalize(features, dim=-1)
        
        text_embeddings.append(features.cpu())

text_embeddings = torch.cat(text_embeddings, dim=0).numpy()

print(f"Saving embeddings to {OUT_EMBEDS}...")
np.save(OUT_EMBEDS, text_embeddings)

print("Done!")
