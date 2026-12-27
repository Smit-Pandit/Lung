import os
import gc
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

from transformers import CLIPProcessor, CLIPModel


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(
    os.environ.get("LUNG_DATA_DIR", ROOT / "data" / "stage1_balanced")
)
OUTPUT_DIR = ROOT / "models" / "clip"
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
VAL_DIR = os.path.join(DATASET_ROOT, "val")
TEST_DIR = os.path.join(DATASET_ROOT, "test")

MODEL_NAME = "openai/clip-vit-base-patch32"

CLASSES = [
    "Pneumonia",
    "Corona Virus Disease",
    "Normal",
    "Tuberculosis"
]

CLASS_TO_IDX = {
    "Pneumonia": 0,
    "Corona Virus Disease": 1,
    "Normal": 2,
    "Tuberculosis": 3
}

IDX_TO_CLASS = {
    0: "Pneumonia",
    1: "Corona Virus Disease",
    2: "Normal",
    3: "Tuberculosis"
}

NUM_CLASSES = 4

BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
EPOCHS = 3
LEARNING_RATE = 1e-6
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

USE_AMP = DEVICE.type == "cuda"

print("=" * 70)
print("DEVICE SETUP")
print("=" * 70)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )
    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2
        ),
        "GB"
    )

print("AMP:", USE_AMP)


import json

with open(ROOT / "prompts" / "processed_prompts.json", "r", encoding="utf-8") as f:
    TEXT_TEMPLATES = json.load(f)


ALL_PROMPTS = []
PROMPT_LABELS = []

for class_name in CLASSES:

    for prompt in TEXT_TEMPLATES[class_name]:

        ALL_PROMPTS.append(prompt)

        PROMPT_LABELS.append(
            CLASS_TO_IDX[class_name]
        )

PROMPT_LABELS = np.array(
    PROMPT_LABELS,
    dtype=np.int64
)

print()
print("Total prompts:", len(ALL_PROMPTS))


VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
)


def collect_samples(directory):

    samples = []

    for class_name in CLASSES:

        class_dir = os.path.join(
            directory,
            class_name
        )

        if not os.path.isdir(class_dir):

            raise FileNotFoundError(
                class_dir
            )

        files = os.listdir(
            class_dir
        )

        for filename in files:

            if filename.lower().endswith(
                VALID_EXTENSIONS
            ):

                samples.append(
                    (
                        os.path.join(
                            class_dir,
                            filename
                        ),
                        CLASS_TO_IDX[class_name]
                    )
                )

    return samples


train_samples = collect_samples(
    TRAIN_DIR
)

val_samples = collect_samples(
    VAL_DIR
)

test_samples = collect_samples(
    TEST_DIR
)


print()
print("Train:", len(train_samples))
print("Val:", len(val_samples))
print("Test:", len(test_samples))


def show_distribution(
    name,
    samples
):

    counts = np.bincount(
        [
            label
            for _, label in samples
        ],
        minlength=NUM_CLASSES
    )

    print()
    print(name)

    for i in range(NUM_CLASSES):

        print(
            f"{CLASSES[i]}: {counts[i]}"
        )


show_distribution(
    "Train distribution",
    train_samples
)

show_distribution(
    "Validation distribution",
    val_samples
)

show_distribution(
    "Test distribution",
    test_samples
)


class LungDataset(Dataset):

    def __init__(
        self,
        samples
    ):

        self.samples = samples

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index
    ):

        path, label = self.samples[index]

        try:

            image = Image.open(
                path
            ).convert("RGB")

        except Exception as e:

            raise RuntimeError(
                f"Could not read image: {path}"
            ) from e

        return (
            image,
            label,
            path
        )


processor = CLIPProcessor.from_pretrained(
    MODEL_NAME
)


def collate_fn(batch):

    images = [
        item[0]
        for item in batch
    ]

    labels = torch.tensor(
        [
            item[1]
            for item in batch
        ],
        dtype=torch.long
    )

    paths = [
        item[2]
        for item in batch
    ]

    processed = processor(
        images=images,
        return_tensors="pt"
    )

    pixel_values = processed[
        "pixel_values"
    ]

    return (
        pixel_values,
        labels,
        paths
    )


train_dataset = LungDataset(
    train_samples
)

val_dataset = LungDataset(
    val_samples
)

test_dataset = LungDataset(
    test_samples
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    collate_fn=collate_fn
)


print()
print("Loading CLIP...")

model = CLIPModel.from_pretrained(
    MODEL_NAME
)

model = model.to(
    DEVICE
)


for parameter in model.text_model.parameters():
    parameter.requires_grad = False


for parameter in model.text_projection.parameters():
    parameter.requires_grad = False


for parameter in model.vision_model.parameters():
    parameter.requires_grad = True


for parameter in model.visual_projection.parameters():
    parameter.requires_grad = True


model.logit_scale.requires_grad = True


model.train()

print("CLIP loaded")


trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print(
    "Trainable parameters:",
    trainable_parameters
)

print(
    "Total parameters:",
    total_parameters
)


def get_text_embeddings():

    model.eval()

    text_embeddings = []

    with torch.no_grad():

        for start in range(
            0,
            len(ALL_PROMPTS),
            16
        ):

            batch_prompts = ALL_PROMPTS[
                start:start + 16
            ]

            text_inputs = processor(
                text=batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True
            )

            input_ids = text_inputs[
                "input_ids"
            ].to(
                DEVICE
            )

            attention_mask = text_inputs[
                "attention_mask"
            ].to(
                DEVICE
            )

            outputs = model.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )

            features = model.text_projection(
                outputs.pooler_output
            )

            features = F.normalize(
                features,
                dim=-1
            )

            text_embeddings.append(
                features
            )

    return torch.cat(
        text_embeddings,
        dim=0
    )


all_text_embeddings = get_text_embeddings()


class_text_embeddings = []

current_start = 0

for class_idx, class_name in enumerate(CLASSES):

    num_prompts = len(TEXT_TEMPLATES[class_name])
    start = current_start
    end = start + num_prompts
    current_start = end

    class_embedding = all_text_embeddings[
        start:end
    ].mean(
        dim=0
    )

    class_embedding = F.normalize(
        class_embedding,
        dim=-1
    )

    class_text_embeddings.append(
        class_embedding
    )


class_text_embeddings = torch.stack(
    class_text_embeddings
)


print(
    "Class text embeddings:",
    class_text_embeddings.shape
)


optimizer = torch.optim.AdamW(
    [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ],
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)


scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


loss_fn = nn.CrossEntropyLoss()


def encode_images(
    pixel_values
):

    outputs = model.vision_model(
        pixel_values=pixel_values,
        return_dict=True
    )

    image_features = model.visual_projection(
        outputs.pooler_output
    )

    image_features = F.normalize(
        image_features,
        dim=-1
    )

    return image_features


def calculate_logits(
    image_features
):

    similarities = (
        image_features
        @ class_text_embeddings.T
    )

    logit_scale = (
        model.logit_scale.exp()
        .clamp(max=100)
    )

    logits = (
        similarities *
        logit_scale
    )

    return logits


best_val_accuracy = 0.0

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}


for epoch in range(
    EPOCHS
):
    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )
    
    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    progress = tqdm(
        enumerate(train_loader),
        total=len(train_loader),
        desc="Training"
    )

    for step, (
        pixel_values,
        labels,
        paths
    ) in progress:

        pixel_values = pixel_values.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            image_features = encode_images(
                pixel_values
            )

            logits = calculate_logits(
                image_features
            )

            loss = loss_fn(
                logits,
                labels
            )

            loss_for_backward = (
                loss /
                GRADIENT_ACCUMULATION
            )

        scaler.scale(
            loss_for_backward
        ).backward()

        if (
            (step + 1) % GRADIENT_ACCUMULATION == 0
            or
            (step + 1) == len(train_loader)
        ):

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        batch_correct = (
            predictions == labels
        ).sum().item()

        batch_size = labels.size(0)

        train_correct += batch_correct

        train_total += batch_size

        train_loss_sum += (
            loss.item() *
            batch_size
        )

        current_accuracy = (
            train_correct /
            train_total
        ) * 100

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{current_accuracy:.2f}%"
        )

    train_loss = (
        train_loss_sum /
        train_total
    )

    train_accuracy = (
        train_correct /
        train_total
    )


    model.eval()

    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        progress = tqdm(
            val_loader,
            desc="Validation"
        )

        for (
            pixel_values,
            labels,
            paths
        ) in progress:

            pixel_values = pixel_values.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                image_features = encode_images(
                    pixel_values
                )

                logits = calculate_logits(
                    image_features
                )

                loss = loss_fn(
                    logits,
                    labels
                )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            batch_size = labels.size(0)

            val_loss_sum += (
                loss.item() *
                batch_size
            )

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += batch_size

    val_loss = (
        val_loss_sum /
        val_total
    )

    val_accuracy = (
        val_correct /
        val_total
    )

    scheduler.step()


    history["train_loss"].append(
        train_loss
    )

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_loss"].append(
        val_loss
    )

    history["val_accuracy"].append(
        val_accuracy
    )


    print()
    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Val Loss: {val_loss:.4f}"
    )

    print(
        f"Val Accuracy: "
        f"{val_accuracy * 100:.2f}%"
    )

    print(
        f"Learning Rate: "
        f"{optimizer.param_groups[0]['lr']:.8f}"
    )


    checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_accuracy": val_accuracy,
        "classes": CLASSES,
        "prompts": ALL_PROMPTS
    }


    torch.save(
        checkpoint,
        CHECKPOINT_DIR / "medical_clip_last.pt"
    )


    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            checkpoint,
            CHECKPOINT_DIR / "medical_clip_best.pt"
        )

        print(
            f"Best model saved: "
            f"{val_accuracy * 100:.2f}%"
        )


    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    gc.collect()

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)


best_checkpoint = torch.load(
    CHECKPOINT_DIR / "medical_clip_best.pt",
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    best_checkpoint["model_state_dict"]
)

model.eval()


print()
print("Best checkpoint loaded.")


y_true = []
y_pred = []


test_progress = tqdm(
    test_loader,
    desc="Testing"
)

with torch.no_grad():

    for (
        pixel_values,
        labels,
        paths
    ) in test_progress:

        pixel_values = pixel_values.to(
            DEVICE,
            non_blocking=True
        )

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            image_features = encode_images(
                pixel_values
            )

            logits = calculate_logits(
                image_features
            )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        y_true.extend(
            labels.numpy().tolist()
        )

        y_pred.extend(
            predictions.cpu().numpy().tolist()
        )


test_accuracy = accuracy_score(
    y_true,
    y_pred
)

print()
print(
    f"Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print()

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASSES,
        digits=4
    )
)


cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

print()
print("Confusion Matrix:")
print(cm)


plt.figure(
    figsize=(8, 7)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Fine-Tuned CLIP Confusion Matrix"
)

plt.colorbar()

plt.xticks(
    range(NUM_CLASSES),
    CLASSES,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(NUM_CLASSES),
    CLASSES
)

threshold = cm.max() / 2.0

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > threshold
                else "black"
            )
        )

plt.ylabel(
    "True Label"
)

plt.xlabel(
    "Predicted Label"
)

plt.tight_layout()

plt.show()


model_save_dir = (
    OUTPUT_DIR / "finetuned"
)

os.makedirs(
    model_save_dir,
    exist_ok=True
)

model.save_pretrained(
    model_save_dir
)

processor.save_pretrained(
    model_save_dir
)


np.save(
    OUTPUT_DIR / "class_text_embeddings.npy",
    class_text_embeddings.detach()
    .cpu()
    .numpy()
)

np.savez(
    OUTPUT_DIR / "training_history.npz",
    train_loss=np.array(
        history["train_loss"]
    ),
    train_accuracy=np.array(
        history["train_accuracy"]
    ),
    val_loss=np.array(
        history["val_loss"]
    ),
    val_accuracy=np.array(
        history["val_accuracy"]
    )
)


print()
print("Saved to:", OUTPUT_DIR)


def encode_text(
    text
):

    model.eval()

    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    input_ids = inputs[
        "input_ids"
    ].to(
        DEVICE
    )

    attention_mask = inputs[
        "attention_mask"
    ].to(
        DEVICE
    )

    with torch.no_grad():

        outputs = model.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        text_features = model.text_projection(
            outputs.pooler_output
        )

        text_features = F.normalize(
            text_features,
            dim=-1
        )

    return text_features


def text_to_image_retrieval(
    query,
    top_k=5
):

    model.eval()

    query_embedding = encode_text(
        query
    )

    image_embeddings = []
    image_paths = []

    with torch.no_grad():

        progress = tqdm(
            test_loader,
            desc="Building image index"
        )

        for (
            pixel_values,
            labels,
            paths
        ) in progress:

            pixel_values = pixel_values.to(
                DEVICE,
                non_blocking=True
            )

            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                features = encode_images(
                    pixel_values
                )

            image_embeddings.append(
                features.cpu()
            )

            image_paths.extend(
                paths
            )

    image_embeddings = torch.cat(
        image_embeddings,
        dim=0
    )

    query_embedding = query_embedding.cpu()

    similarities = (
        image_embeddings
        @ query_embedding.T
    ).squeeze(1)

    top_values, top_indices = torch.topk(
        similarities,
        k=min(
            top_k,
            len(image_paths)
        )
    )

    print()
    print(
        "Text query:",
        query
    )

    print()
    print("Top retrieved images:")

    results = []

    for rank, (
        value,
        index
    ) in enumerate(
        zip(
            top_values,
            top_indices
        ),
        start=1
    ):

        path = image_paths[
            index.item()
        ]

        results.append(
            (
                rank,
                float(value),
                path
            )
        )

        print()
        print(
            f"{rank}. "
            f"similarity={float(value):.4f}"
        )

        print(
            path
        )

    return results


text_to_image_retrieval(
    "bilateral patchy opacities in both lungs",
    top_k=5
)