# 🚀 AI Recommendation System

> A unified AI-powered recommendation framework that combines **Natural Language Processing**, **Large Language Models**, **Computer Vision**, and **Vector Search** to deliver intelligent recommendations across multiple domains.

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20Application-black?logo=flask)
![LangChain](https://img.shields.io/badge/LangChain-Framework-green)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-blueviolet)
![CLIP](https://img.shields.io/badge/CLIP-Multimodal%20Embeddings-red)
![License](https://img.shields.io/badge/License-MIT-success)

</p>

---

# 📌 Overview

This project demonstrates how Artificial Intelligence can power **intelligent recommendation systems** across different industries using a **modular and scalable architecture**.

Rather than building a recommendation engine for a single use case, this project introduces a unified framework capable of adapting to multiple domains while leveraging state-of-the-art AI techniques.

The repository contains two independent AI applications:

##  CV Job Matcher

An AI-powered recruitment assistant that analyzes resumes and job descriptions using semantic understanding instead of traditional keyword matching.

### Features

- 📄 Automatic job requirement extraction
- 🤖 Semantic CV matching
- 🎯 Intelligent candidate ranking
- ⚖️ Configurable multi-criteria scoring engine
- 📊 Fair and explainable evaluation

---

## 👓 Eyewear Recommendation System

An image-based recommendation engine that suggests visually similar eyewear products using multimodal embeddings and vector similarity search.

### Features

- 🖼️ AI-powered image understanding
- 🔍 Fast similarity search
- 🤖 Personalized product recommendations
- 🌐 Automated product catalog collection
- ⚡ Real-time recommendations

---

# 🛠️ Technologies

### Programming

- Python

### Artificial Intelligence

- Large Language Models (LLMs)
- Natural Language Processing (NLP)
- Sentence Transformers (all-MiniLM-L6-v2)
- CLIP (Contrastive Language–Image Pretraining)

### Machine Learning & Retrieval

- LangChain
- ChromaDB
- FAISS
- Scikit-learn

### Web & Data

- Flask
- Selenium
- Pandas
- NumPy

### Version Control

- Git
- GitHub

---

# 🏗️ Project Structure

```text
AI-Recommendation-System/
│
├── amazon_eyewear_images/          # Product images
├── cv_database/                    # CVs and job descriptions
├── logic/                          # Recommendation engine logic
├── static/                         # CSS, JavaScript, images
├── templates/                      # HTML templates
│
├── app.py                          # Flask application
├── preprocess_glasses.py           # Image preprocessing
├── glasses_index.faiss             # Vector index
├── id_mapping.pkl                  # Product mapping
├── amazon_eyewear_data_detailed.csv
├── amazon_eyewear_data_detailed_with_attributes.csv
├── requirements.txt
└── README.md
```

---

# ⚙️ How It Works

## CV Job Matcher

```
Resume
      │
      ▼
Text Extraction
      │
      ▼
Semantic Embeddings
      │
      ▼
Vector Search
      │
      ▼
Scoring Engine
      │
      ▼
Ranked Candidates
```

---

## Eyewear Recommendation

```
Product Image
        │
        ▼
CLIP Embedding
        │
        ▼
FAISS Vector Index
        │
        ▼
Similarity Search
        │
        ▼
Recommended Products
```

---

# 🎥 Project Demonstration

A complete demonstration of the project is available below.

📹 **Demo Video**

demo video link: https://youtu.be/b8uDbrWKJ7I 

# 🚀 Getting Started

Clone the repository

```bash
git clone https://github.com/YourUsername/AI-Recommendation-System.git

cd AI-Recommendation-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open

```
http://127.0.0.1:5000
```

---

# 💡 Future Improvements

- Resume parsing using OCR
- Cloud deployment
- Docker support

---

# 👩‍💻 Author

**Ines Touati**

Artificial Intelligence Engineer

Machine Learning • NLP • Recommendation Systems • Computer Vision • LLM Applications

LinkedIn: https://linkedin.com/in/your-linkedin

---

⭐ If you found this project useful, consider giving it a star!
