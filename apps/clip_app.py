import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(
    page_title="Medical CLIP",
    page_icon="🩻",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "models" / "clip"

MODEL_DIR = CLIP_DIR / "finetuned"
EMBEDDINGS_FILE = CLIP_DIR / "class_text_embeddings.npy"
PROMPTS_FILE = ROOT / "prompts" / "processed_prompts.json"
PROMPT_EMBEDDINGS_FILE = CLIP_DIR / "prompt_embeddings.npy"
RETRIEVAL_IMG_EMBEDS_FILE = CLIP_DIR / "retrieval_image_embeddings.npy"
RETRIEVAL_IMG_PATHS_FILE = CLIP_DIR / "retrieval_image_paths.json"

# Dataset images are not in the repository. Set LUNG_DATA_DIR if yours live elsewhere.
DATA_DIR = Path(os.environ.get("LUNG_DATA_DIR", ROOT / "data" / "stage1_balanced"))

CLASSES = [
    "Pneumonia",
    "Corona Virus Disease",
    "Normal",
    "Tuberculosis"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def normalize(output):
    """L2-normalize CLIP features.

    transformers 5 returns an output object from get_*_features();
    transformers 4 returns the tensor directly.
    """
    features = getattr(output, "pooler_output", output)
    return F.normalize(features, dim=-1)


if not (MODEL_DIR / "model.safetensors").exists():
    st.error(
        "The CLIP weights are missing. Put `model.safetensors` in "
        "`models/clip/finetuned/` and reload. See the README for details."
    )
    st.stop()


@st.cache_resource
def load_model():

    model = CLIPModel.from_pretrained(str(MODEL_DIR))
    processor = CLIPProcessor.from_pretrained(str(MODEL_DIR))

    model = model.to(DEVICE)
    model.eval()

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(f"Text embedding file not found: {EMBEDDINGS_FILE}")

    class_text_embeddings = np.load(EMBEDDINGS_FILE)
    class_text_embeddings = torch.tensor(
        class_text_embeddings,
        dtype=torch.float32,
        device=DEVICE
    )
    class_text_embeddings = F.normalize(class_text_embeddings, dim=-1)

    if not PROMPTS_FILE.exists():
        raise FileNotFoundError(f"Prompts file not found: {PROMPTS_FILE}")
        
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        prompts_dict = json.load(f)
        
    all_prompts = []
    for class_name, class_prompts in prompts_dict.items():
        all_prompts.extend(class_prompts)
        
    if PROMPT_EMBEDDINGS_FILE.exists():
        prompt_embeddings = np.load(PROMPT_EMBEDDINGS_FILE)
        prompt_embeddings = torch.tensor(prompt_embeddings, dtype=torch.float32, device=DEVICE)
    else:
        with st.spinner("Initializing first-time prompt embeddings (this will take a minute)..."):
            prompt_embeddings = []
            batch_size = 32
            for i in range(0, len(all_prompts), batch_size):
                batch = all_prompts[i:i+batch_size]
                inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
                input_ids = inputs["input_ids"].to(DEVICE)
                attention_mask = inputs["attention_mask"].to(DEVICE)
                with torch.no_grad():
                    features = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
                    features = normalize(features)
                    prompt_embeddings.append(features)
            prompt_embeddings = torch.cat(prompt_embeddings, dim=0)
            np.save(PROMPT_EMBEDDINGS_FILE, prompt_embeddings.cpu().numpy())

    if RETRIEVAL_IMG_EMBEDS_FILE.exists() and RETRIEVAL_IMG_PATHS_FILE.exists():
        retrieval_img_embeddings = np.load(RETRIEVAL_IMG_EMBEDS_FILE)
        retrieval_img_embeddings = torch.tensor(retrieval_img_embeddings, dtype=torch.float32, device=DEVICE)
        with open(RETRIEVAL_IMG_PATHS_FILE, "r") as f:
            retrieval_img_paths = json.load(f)
    else:
        with st.spinner("Initializing first-time image embeddings for retrieval (this will take a minute)..."):
            retrieval_img_paths = []
            for class_name in CLASSES:
                class_dir = DATA_DIR / "test" / class_name
                if os.path.exists(class_dir):
                    files = os.listdir(class_dir)[:50]
                    for f in files:
                        retrieval_img_paths.append(f"test/{class_name}/{f}")
                        
            retrieval_img_embeddings = []
            batch_size = 16
            for i in range(0, len(retrieval_img_paths), batch_size):
                batch_paths = retrieval_img_paths[i:i+batch_size]
                images = [Image.open(DATA_DIR / p).convert("RGB") for p in batch_paths]
                inputs = processor(images=images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(DEVICE)
                with torch.no_grad():
                    features = model.get_image_features(pixel_values=pixel_values)
                    features = normalize(features)
                    retrieval_img_embeddings.append(features)
                    
            retrieval_img_embeddings = torch.cat(retrieval_img_embeddings, dim=0)
            np.save(RETRIEVAL_IMG_EMBEDS_FILE, retrieval_img_embeddings.cpu().numpy())
            with open(RETRIEVAL_IMG_PATHS_FILE, "w") as f:
                json.dump(retrieval_img_paths, f)

    return model, processor, class_text_embeddings, all_prompts, prompt_embeddings, retrieval_img_embeddings, retrieval_img_paths

@st.cache_data
def get_device_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"

model, processor, class_text_embeddings, all_prompts, prompt_embeddings, retrieval_img_embeddings, retrieval_img_paths = load_model()

def get_logits(features):
    similarities = (features @ class_text_embeddings.T)
    logit_scale = model.logit_scale.exp().clamp(max=100)
    return similarities * logit_scale

def encode_image(image):
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DEVICE)
    with torch.no_grad():
        image_features = model.get_image_features(pixel_values=pixel_values)
        image_features = normalize(image_features)
    return image_features

def encode_text(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)
    with torch.no_grad():
        text_features = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        text_features = normalize(text_features)
    return text_features

def predict_from_image(image):
    image_features = encode_image(image)
    logits = get_logits(image_features)
    probabilities = torch.softmax(logits, dim=-1)[0]
    prediction_index = torch.argmax(probabilities).item()
    probabilities = probabilities.detach().cpu().numpy()
    return prediction_index, probabilities, image_features

def predict_from_text(text):
    text_features = encode_text(text)
    logits = get_logits(text_features)
    probabilities = torch.softmax(logits, dim=-1)[0]
    prediction_index = torch.argmax(probabilities).item()
    probabilities = probabilities.detach().cpu().numpy()
    return prediction_index, probabilities

def show_probabilities(probabilities):
    for class_name, probability in zip(CLASSES, probabilities):
        st.write(f"**{class_name}** — {probability * 100:.2f}%")
        st.progress(float(probability))

def generate_retrieval_report(image_features, prediction):
    image_features = image_features.to(DEVICE)
    prompt_embeds = prompt_embeddings.to(DEVICE)
    similarities = (image_features @ prompt_embeds.T).squeeze(0)
    top_score, top_index = torch.topk(similarities, k=1)
    best_prompt = all_prompts[top_index.item()]
    
    report = f"### 📄 Closest matching description\n\n"
    report += f"**Predicted class:** {prediction}\n\n"
    report += f"**Description (retrieved from the prompt library):**\n{best_prompt}\n\n"
    report += (
        f"*Pre-written text with the highest similarity to this image "
        f"({top_score.item()*100:.2f}%). It is not generated from the X-ray and may "
        f"mention findings that are not present.*"
    )
    return report

def find_closest_prompts(text, top_k=5):
    text_features = encode_text(text).to(DEVICE)
    prompt_embeds = prompt_embeddings.to(DEVICE)
    similarities = (text_features @ prompt_embeds.T).squeeze(0)
    top_scores, top_indices = torch.topk(similarities, k=top_k)
    results = []
    for score, idx in zip(top_scores, top_indices):
        results.append({
            "prompt": all_prompts[idx.item()],
            "score": score.item()
        })
    return results

def find_closest_images(text, top_k=5, threshold=0.20):
    text_features = encode_text(text).to(DEVICE)
    img_embeds = retrieval_img_embeddings.to(DEVICE)
    similarities = (text_features @ img_embeds.T).squeeze(0)
    top_scores, top_indices = torch.topk(similarities, k=top_k)
    results = []
    for score, idx in zip(top_scores, top_indices):
        if score.item() >= threshold:
            results.append({
                "path": retrieval_img_paths[idx.item()],
                "score": score.item()
            })
    return results

st.markdown(
    """
    <style>
    .title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .subtitle {
        font-size: 18px;
        opacity: 0.72;
        margin-bottom: 28px;
    }
    .result-card {
        padding: 20px;
        border-radius: 16px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-top: 18px;
    }
    .result-label {
        font-size: 28px;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .result-confidence {
        font-size: 16px;
        opacity: 0.75;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="title">🩻 Medical CLIP</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Chest X-ray and textual-description analysis using your fine-tuned CLIP model.</div>', unsafe_allow_html=True)

image_section, text_section = st.columns(2, gap="large")

with image_section:
    st.header("1. X-ray Image")
    uploaded_file = st.file_uploader("Upload a chest X-ray", type=["jpg", "jpeg", "png"], key="xray")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded X-ray", width="stretch")
        
        analyze_image = st.button("Analyze X-ray", type="primary", width="stretch", key="analyze_image")
        
        if analyze_image:
            with st.spinner("Analyzing X-ray..."):
                prediction_index, probabilities, image_features = predict_from_image(image)
            
            prediction = CLASSES[prediction_index]
            confidence = probabilities[prediction_index] * 100
            
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">{prediction}</div>
                    <div class="result-confidence">
                        Model score: {confidence:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.subheader("Class probabilities")
            show_probabilities(probabilities)
            
            st.divider()
            st.subheader("Retrieved description")
            with st.expander("View description", expanded=True):
                st.markdown(generate_retrieval_report(image_features, prediction))

with text_section:
    st.header("2. Textual Description")
    st.caption("Experimental: text matching is much less reliable than image classification.")
    description = st.text_area(
        "Describe the X-ray findings",
        placeholder="Example: bilateral patchy opacities are visible mainly in the lower lung fields...",
        height=180,
        key="description"
    )
    
    analyze_text = st.button("Analyze Description", type="primary", width="stretch", key="analyze_text")
    
    if analyze_text:
        if not description.strip():
            st.warning("Please enter a textual description.")
        else:
            with st.spinner("Analyzing description..."):
                prediction_index, probabilities = predict_from_text(description.strip())
            
            prediction = CLASSES[prediction_index]
            confidence = probabilities[prediction_index] * 100
            
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">{prediction}</div>
                    <div class="result-confidence">
                        Similarity score: {confidence:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.subheader("Text-to-class scores")
            show_probabilities(probabilities)
            
            st.divider()
            st.subheader("Top 5 Closest Matching Images")
            
            with st.spinner("Searching database for visually similar X-rays..."):
                closest_imgs = find_closest_images(description.strip(), top_k=5, threshold=0.20)
                
            if len(closest_imgs) == 0:
                st.warning("No highly similar images found (all visual similarities were < 20%). Please try a different or more common medical description.")
            else:
                for i, match in enumerate(closest_imgs, 1):
                    img_class = match["path"].split("/")[-2]
                    st.info(f"**Match {i}** (Visual Similarity: {match['score']*100:.1f}%) — **True Class: {img_class}**")
                    image_path = DATA_DIR / match["path"]
                    if image_path.exists():
                        st.image(Image.open(image_path), width="stretch")
                    else:
                        st.caption(f"{image_path.name} (dataset not downloaded, preview unavailable)")

st.divider()
st.caption(f"Device: {get_device_name()}")
st.caption("This system is a research/educational prototype and is not a medical diagnosis.")
