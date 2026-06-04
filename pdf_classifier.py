import os
import re
import pdfplumber
import pandas as pd
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download NLTK data (first time only)
nltk.download('punkt')
nltk.download('stopwords')

# ------------------------------------
# Categories and Keywords
# ------------------------------------

CATEGORIES = {
    "Resume": [
        "resume",
        "education",
        "experience",
        "skills",
        "project",
        "certification",
        "career"
    ],

    "Invoice": [
        "invoice",
        "gst",
        "tax",
        "amount",
        "payment",
        "bill",
        "subtotal"
    ],

    "Legal": [
        "agreement",
        "contract",
        "law",
        "party",
        "clause",
        "legal",
        "notice"
    ],

    "Medical": [
        "patient",
        "doctor",
        "diagnosis",
        "treatment",
        "prescription",
        "hospital",
        "medicine"
    ]
}

# ------------------------------------
# Extract Text
# ------------------------------------

def extract_text(pdf_path):

    text = ""

    try:
        with pdfplumber.open(pdf_path) as pdf:

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + " "

        return text.strip(), None

    except Exception as e:
        return None, str(e)

# ------------------------------------
# Preprocess Text
# ------------------------------------

stop_words = set(stopwords.words("english"))

def preprocess(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
        and len(word) > 2
    ]

    return tokens

# ------------------------------------
# Classification Logic
# ------------------------------------

def classify_document(tokens):

    scores = {}

    for category, keywords in CATEGORIES.items():

        score = sum(
            1 for token in tokens
            if token in keywords
        )

        scores[category] = score

    best_category = max(scores, key=scores.get)

    max_score = scores[best_category]

    if max_score == 0:
        return "Unknown", 0.0

    total = sum(scores.values())

    confidence = round(max_score / total, 2)

    return best_category, confidence

# ------------------------------------
# Process Folder
# ------------------------------------

def process_pdfs(folder_path):

    results = []

    for file in os.listdir(folder_path):

        if not file.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(folder_path, file)

        print(f"Processing: {file}")

        text, error = extract_text(file_path)

        # Error handling
        if error:

            results.append({
                "file_name": file,
                "category": "ERROR",
                "confidence": 0,
                "message": error
            })

            continue

        # Empty file handling
        if not text:

            results.append({
                "file_name": file,
                "category": "EMPTY",
                "confidence": 0,
                "message": "No text found"
            })

            continue

        tokens = preprocess(text)

        category, confidence = classify_document(tokens)

        results.append({
            "file_name": file,
            "category": category,
            "confidence": confidence,
            "message": ""
        })

    return results

# ------------------------------------
# Main
# ------------------------------------

if __name__ == "__main__":

    PDF_FOLDER = "pdfs"

    results = process_pdfs(PDF_FOLDER)

    df = pd.DataFrame(results)

    df.to_csv("output.csv", index=False)

    print("\nClassification Complete!")
    print(df)