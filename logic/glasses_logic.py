import pandas as pd
from PIL import Image
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import logging

class GlassesRecommender:
    def __init__(self):
        # --- Configuration ---
        self.DATA_CSV = "amazon_eyewear_data_detailed_with_attributes.csv"
        self.FAISS_INDEX = "glasses_index.faiss"
        self.ID_MAPPING = "id_mapping.pkl"
        self.EMBEDDING_MODEL = 'clip-ViT-B-32'
        self.CLASSIFIER_MODEL = 'openai/clip-vit-large-patch14'
        self.K_INITIAL = 100
        self.K_FINAL = 4
        
        # --- Load all resources when the class is created ---
        self._load_resources()

    def _load_resources(self):
        """Loads all necessary models and data files into memory."""
        logging.info("Loading glasses recommender models and data...")
        try:
            self.embed_model = SentenceTransformer(self.EMBEDDING_MODEL)
            self.df = pd.read_csv(self.DATA_CSV).set_index('ID')
            self.index = faiss.read_index(self.FAISS_INDEX)
            with open(self.ID_MAPPING, 'rb') as f:
                self.id_map = pickle.load(f)
            self.classifier = pipeline("zero-shot-image-classification", model=self.CLASSIFIER_MODEL)
            logging.info("Glasses recommender resources loaded successfully.")
        except FileNotFoundError as e:
            logging.error(f"FATAL ERROR: A required file for the glasses recommender is missing: {e.filename}. Please run 'preprocess_glasses.py' first.")
            raise

    def analyze_query_image(self, img: Image.Image) -> dict:
        """
        MODIFIED: Predicts ONLY Frame Style from a user's uploaded image.
        """
        frame_style_labels = list(self.df['Frame_Style'].dropna().unique())
        style_results = self.classifier(img, candidate_labels=frame_style_labels)
        # The 'color' prediction has been removed.
        return {'style': style_results[0]['label']}

    def find_and_rerank(self, img: Image.Image, query_attrs: dict, visual_weight: float) -> list:
        """Performs visual search and re-ranks using dynamic weights."""
        attribute_weight = 1.0 - visual_weight
        emb = self.embed_model.encode(img, convert_to_tensor=True).cpu().numpy().reshape(1, -1)
        faiss.normalize_L2(emb)
        distances, indices = self.index.search(emb, self.K_INITIAL)
        initial_results_df = self.df.loc[[self.id_map[i] for i in indices[0]]].copy()
        initial_results_df['visual_score'] = distances[0]
        def calculate_hybrid_score(row):
            visual_score = row['visual_score']
            attribute_bonus = 1.0 if pd.notna(row['Frame_Style']) and row['Frame_Style'] == query_attrs['style'] else 0.0
            return (visual_score * visual_weight) + (attribute_bonus * attribute_weight)
        initial_results_df['final_score'] = initial_results_df.apply(calculate_hybrid_score, axis=1)
        final_results_df = initial_results_df.sort_values(by='final_score', ascending=False).head(self.K_FINAL)
        return final_results_df.reset_index().to_dict('records')