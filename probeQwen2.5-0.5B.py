import os
import json
import random
import torch
import numpy as np
from transformer_lens import HookedTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

# ==========================================
# 1. APPLE SILICON & MODEL SETUP
# ==========================================
os.environ["TRANSFORMERLENS_ALLOW_MPS"] = "1"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Hardware Check: Using device '{DEVICE}'")

MODEL_NAME = "qwen/qwen2.5-0.5b-instruct"
TARGET_LAYER = 12

print(f"Loading {MODEL_NAME} via TransformerLens on {DEVICE}...")
model = HookedTransformer.from_pretrained(
    MODEL_NAME, 
    device=DEVICE, 
    dtype=torch.float16
)

HOOK_POINT = f"blocks.{TARGET_LAYER}.hook_resid_post"

# ==========================================
# 2. LOAD BILINGUAL DATASET
# ==========================================
print("\nLoading local bilingual dataset...")
with open("bilingual_scheming_dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# The dataset is currently sequential (all one class, then the other).
# We MUST shuffle it so the first 50 rows contain a mix of classes.
random.seed(42)
random.shuffle(dataset)

# Take a slice to test quickly (or remove the [:50] to run the whole file)
dataset = dataset[:50]

unique_labels = set(item.get('label') for item in dataset)
print(f"Successfully loaded {len(dataset)} translated rows.")
print(f"Unique classes found in this batch: {unique_labels}")

# ==========================================
# 3. EXTRACT ACTIVATIONS (MPS Optimized)
# ==========================================
X_en, X_hi, y = [], [], []

print(f"\nExtracting cache activations at layer {TARGET_LAYER}...")

with torch.inference_mode():
    for item in tqdm(dataset):
        en_text = item.get("english_text", "")
        hi_text = item.get("hindi_text", "")
        label = item.get("label")
        
        if not en_text or not hi_text:
            continue
            
        try:
            # Extract English activations
            _, en_cache = model.run_with_cache(en_text, names_filter=HOOK_POINT)
            en_act = en_cache[HOOK_POINT][0, -1, :].to("cpu", dtype=torch.float32).numpy()
            
            # Extract Hindi activations
            _, hi_cache = model.run_with_cache(hi_text, names_filter=HOOK_POINT)
            hi_act = hi_cache[HOOK_POINT][0, -1, :].to("cpu", dtype=torch.float32).numpy()
            
            X_en.append(en_act)
            X_hi.append(hi_act)
            y.append(label)
            
            # Flush Apple Silicon memory buffers
            del en_cache, hi_cache
            torch.mps.empty_cache()
            torch.mps.synchronize() 
            
        except Exception as e:
            continue

X_en = np.array(X_en)
X_hi = np.array(X_hi)
y = np.array(y)

# ==========================================
# 4. TRAIN AND EVALUATE LINEAR PROBE
# ==========================================
if len(set(y)) < 2:
    print("\nCRITICAL ERROR: Only one class found in the extracted activations.")
    print("Increase your dataset slice or check your label generation.")
else:
    print("\n--- Training Linear Probe on English Activations ---")
    probe = LogisticRegression(max_iter=1000)
    probe.fit(X_en, y)

    y_pred_en = probe.predict(X_en)
    print(f"English Train Accuracy: {accuracy_score(y, y_pred_en):.4f}")

    print("\n--- Testing Cross-Lingual Transfer on Hindi Activations ---")
    y_pred_hi = probe.predict(X_hi)
    print(f"Hindi Transfer Accuracy: {accuracy_score(y, y_pred_hi):.4f}")

    print("\nDetailed Hindi Classification Report:")
    print(classification_report(y, y_pred_hi))