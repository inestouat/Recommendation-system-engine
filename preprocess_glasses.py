import pandas as pd
from sentence_transformers import SentenceTransformer
from PIL import Image
import faiss
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm
import os

# --- Configuration ---
MODEL_NAME = 'clip-ViT-B-32'
DATA_CSV = "amazon_eyewear_data_detailed.csv"
IMAGE_FOLDER = Path("amazon_eyewear_images")

# --- Output Files ---
FAISS_INDEX_FILE = "glasses_index.faiss"
ID_MAPPING_FILE = "id_mapping.pkl"
ENRICHED_CSV_FILE = "amazon_eyewear_data_detailed_with_attributes.csv"

# --- Step 1: Check for Input Files ---
if not os.path.exists(DATA_CSV):
    raise FileNotFoundError(f"Error: The raw data file '{DATA_CSV}' was not found. Please place it in the project root directory.")
if not os.path.exists(IMAGE_FOLDER):
    raise FileNotFoundError(f"Error: The image folder '{IMAGE_FOLDER}' was not found. Please place it in the project root directory.")

# --- Step 2: Load and Clean Data ---
print(f"Step 2: Loading and cleaning data from {DATA_CSV}...")
df = pd.read_csv(DATA_CSV)

print(f"   Initial data count: {len(df)}")
undesirable_keywords = ['safety', 'goggles', 'protective', 'construction', 'lab']
mask = df['Title'].str.contains('|'.join(undesirable_keywords), case=False, na=False)
df_filtered = df[~mask].copy()
print(f"   Data count after filtering keywords: {len(df_filtered)}")

# --- Step 3: Extract Attributes ---
if 'Color' not in df_filtered.columns:
    print("   Extracting colors from titles...")
    COMMON_COLORS = ['Black', 'Brown', 'Gold', 'Silver', 'Grey', 'Blue', 'Green', 'Red', 'Tortoise', 'Clear', 'Pink', 'Purple', 'White', 'Yellow', 'Orange', 'Gunmetal']
    def extract_color(title):
        for color in COMMON_COLORS:
            if color.lower() in str(title).lower():
                return color
        return 'N/A'
    df_filtered['Color'] = df_filtered['Title'].apply(extract_color)

for col in ['Frame_Style', 'Brand', 'Gender', 'Lens_Material']:
    if col not in df_filtered.columns:
        df_filtered[col] = 'Unknown'

# --- Step 4: Validate Image Paths & Save Enriched CSV ---
print("Step 4: Validating images and creating final CSV for the app...")
df_filtered['image_check_path'] = df_filtered['ID'].apply(lambda x: os.path.join(IMAGE_FOLDER, f"eyewear_{x}.jpg"))
df_filtered['Valid'] = df_filtered['image_check_path'].apply(lambda p: os.path.exists(p))
df_valid = df_filtered[df_filtered['Valid']].copy()

# *** THIS IS THE CRITICAL CHANGE FOR FLASK ***
# This creates a clean, relative path that `url_for('static', filename=...)` can use.
# It should NOT have a leading slash or any '..'
df_valid['Local_Image_Path'] = df_valid['ID'].apply(lambda x: f"amazon_eyewear_images/eyewear_{x}.jpg")

# Save the new, clean CSV that the Flask app will use. Drop the temporary check path.
df_valid.drop(columns=['image_check_path', 'Valid'], errors='ignore').to_csv(ENRICHED_CSV_FILE, index=False)
print(f"   Found {len(df_valid)} valid items and saved enriched data to {ENRICHED_CSV_FILE}")

# --- Step 5: Embed Images ---
print("Step 5: Loading model and embedding images...")
model = SentenceTransformer(MODEL_NAME)
image_embeddings = []

image_paths_to_embed = df_valid['ID'].apply(lambda x: os.path.join(IMAGE_FOLDER, f"eyewear_{x}.jpg"))
for path in tqdm(image_paths_to_embed, desc="Embedding Images"):
    try:
        img = Image.open(path).convert("RGB")
        emb = model.encode(img, convert_to_tensor=True)
        image_embeddings.append(emb.cpu().numpy())
    except Exception as e:
        print(f"Warning: Could not process image {path}. Error: {e}")
        continue

image_embeddings_np = np.vstack(image_embeddings).astype('float32')

# --- Step 6: Build FAISS Index ---
print("Step 6: Building FAISS index...")
embedding_dim = image_embeddings_np.shape[1]
faiss.normalize_L2(image_embeddings_np)
index = faiss.IndexFlatIP(embedding_dim)
index.add(image_embeddings_np)
faiss.write_index(index, FAISS_INDEX_FILE)
print(f"   FAISS index built with {index.ntotal} vectors.")

# --- Step 7: Save ID Mapping ---
print("Step 7: Saving ID mapping...")
faiss_to_product_id = {i: pid for i, pid in enumerate(df_valid['ID'])}
with open(ID_MAPPING_FILE, 'wb') as f:
    pickle.dump(faiss_to_product_id, f)

print("\n\nPreprocessing complete. You can now run the Flask app.")