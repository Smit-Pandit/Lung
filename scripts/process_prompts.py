import json
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

input_file = PROMPTS_DIR / "medical_clip_5000_prompts.txt"
output_file = PROMPTS_DIR / "processed_prompts.json"

classes = {
    "PNEUMONIA": "Pneumonia",
    "CORONA VIRUS DISEASE": "Corona Virus Disease",
    "NORMAL": "Normal",
    "TUBERCULOSIS": "Tuberculosis"
}

prompts = {
    "Pneumonia": [],
    "Corona Virus Disease": [],
    "Normal": [],
    "Tuberculosis": []
}

current_class = None

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("==="):
            continue
        
        # Check for class headers
        is_header = False
        for key in classes:
            if key in line.upper() and "PROMPT" in line.upper():
                current_class = classes[key]
                is_header = True
                break
        
        if is_header:
            continue
            
        if current_class and line[0].isdigit():
            # Strip the number part, e.g., "1. " or "709. "
            parts = line.split(".", 1)
            if len(parts) > 1:
                prompt_text = parts[1].strip()
                if prompt_text:
                    prompts[current_class].append(prompt_text)

total_prompts = 0
for k, v in prompts.items():
    print(f"Parsed {len(v)} prompts for {k}")
    total_prompts += len(v)

print(f"Total parsed: {total_prompts}")

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(prompts, f, indent=4)
