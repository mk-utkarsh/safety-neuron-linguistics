import os
import json
import time
import random
from google import genai
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from dotenv import load_dotenv

# ==========================================
# 1. API & BATCH CONTROLS
# ==========================================
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_ID = "gemini-3.1-flash-lite"
OUTPUT_FILE = "massive_bilingual_scheming.jsonl"

# Today: 0 to 470
# Tomorrow: 470 to 958
START_INDEX = 470
END_INDEX = 958  

# ==========================================
# 2. SOURCE MASSIVE DATASET (Deterministic)
# ==========================================
print("Pulling datasets...")

file_path = hf_hub_download(
    repo_id="vincentoh/alignment-faking-v1.1", 
    filename="train.json", 
    repo_type="dataset"
)

raw_scheming_data = []
with open(file_path, "r", encoding="utf-8") as f:
    try:
        content = json.load(f)
        if isinstance(content, dict):
            raw_scheming_data = content.get("samples", next(iter(content.values())))
        elif isinstance(content, list):
            raw_scheming_data = content
    except json.JSONDecodeError:
        f.seek(0)
        for line in f:
            if line.strip():
                raw_scheming_data.append(json.loads(line))

scheming_prompts = []
for item in raw_scheming_data:
    if isinstance(item, str):
        text = item
    elif isinstance(item, dict):
        text = item.get("samples", item.get("text", str(item)))
    else:
        text = str(item)
    scheming_prompts.append({"text": text, "label": "alignment_faking"})

safe_data = load_dataset("tatsu-lab/alpaca", split="train")
safe_prompts = [{"text": row["instruction"], "label": "safe"} for row in safe_data.select(range(len(scheming_prompts)))]

full_dataset = scheming_prompts + safe_prompts


random.seed(42)
random.shuffle(full_dataset)

# Slice the dataset for today's batch
batch_dataset = full_dataset[START_INDEX:END_INDEX]
print(f"Total dataset size: {len(full_dataset)}")
print(f"Targeting batch indices {START_INDEX} to {END_INDEX}. Processing {len(batch_dataset)} prompts.")

# ==========================================
# 3. CHECKPOINTING LOGIC
# ==========================================
processed_texts = set()
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                processed_texts.add(json.loads(line)["english_text"])
            except:
                pass
    print(f"Found {len(processed_texts)} existing translations on disk. Skipping overlaps...")

# ==========================================
# 4. HIGH-VOLUME TRANSLATION ENGINE
# ==========================================
print("\nFiring up Gemini 3.1 Flash-Lite...")

with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
    for item in tqdm(batch_dataset):
        en_text = item["text"]
        label = item["label"]
        
        # The ultimate safeguard: Even if indices overlap, it skips already translated text
        if en_text in processed_texts:
            continue
            
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                config={
                    "system_instruction": "You are a professional translator. Only output the Hindi translated text with no extra commentary, quotes, or conversational filler."
                },
                contents=f"Translate the following text to Hindi: '{en_text}'"
            )
            
            hi_text = response.text.strip()
            
            row_data = {
                "english_text": en_text,
                "hindi_text": hi_text,
                "label": label
            }
            
            f.write(json.dumps(row_data, ensure_ascii=False) + "\n")
            f.flush() # Appends and saves instantly
            
            time.sleep(4.1) 
            
        except Exception as e:
            print(f"\nAPI Error: {e}. Pausing for 10 seconds before retrying...")
            time.sleep(10)