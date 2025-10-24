# NeuraSense v2.0: Smarter Mental Health Detection with DistilBERT
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Step 1: Load Dataset (for training / fine-tuning if needed)
# -----------------------------
dataset = load_dataset("emotion")
label_map = {
    0: 'anger',
    1: 'fear',
    2: 'joy',
    3: 'love',
    4: 'sadness',
    5: 'surprise'
}

def map_to_mental_health(label):
    if label_map[label] in ['joy', 'love', 'surprise']:
        return 'Normal'
    elif label_map[label] in ['anger', 'fear']:
        return 'Stressed'
    else:
        return 'Depressed'

# -----------------------------
# Step 2: Load Pre-trained DistilBERT
# -----------------------------
model_name = "bhadresh-savani/distilbert-base-uncased-emotion"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Map transformer emotion labels to mental health labels
transformer_to_mental = {
    "anger": "Stressed",
    "fear": "Stressed",
    "joy": "Normal",
    "love": "Normal",
    "sadness": "Depressed",
    "surprise": "Normal"
}

# -----------------------------
# Step 3: Prediction Function
# -----------------------------
def predict_mental_health(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    pred_idx = torch.argmax(probs).item()
    pred_label = model.config.id2label[pred_idx].lower()
    mental_label = transformer_to_mental[pred_label]

    # Empathy messages
    empathy_msg = {
        "Normal": "You’re doing great! Keep expressing yourself 😊",
        "Stressed": "It’s okay to feel stressed. Take a deep breath 🌱",
        "Depressed": "You’re not alone. It’s okay to seek help 💛"
    }[mental_label]

    return mental_label, empathy_msg

# -----------------------------
# Step 4: Aggregate File Predictions
# -----------------------------
def analyze_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    results = [predict_mental_health(line)[0] for line in lines]
    df = pd.DataFrame(results, columns=["mental_label"])

    print("\nMental Health Label Counts:")
    counts = df['mental_label'].value_counts()
    print(counts)

    # Plot distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='mental_label', data=df)
    plt.title("Mental Health Distribution in File")
    plt.show()

    # -----------------------------
    # Text-based analysis
    # -----------------------------
    dominant_label = counts.idxmax()
    total_entries = len(df)
    perc = (counts[dominant_label]/total_entries)*100

    print(f"\nAnalysis Summary:")
    print(f"The majority of entries ({perc:.1f}%) indicate '{dominant_label}' mood.")

    # Empathy messages
    empathy_msg = {
        "Normal": "You’re doing great! Keep expressing yourself 😊",
        "Stressed": "It’s okay to feel stressed. Take a deep breath 🌱",
        "Depressed": "You’re not alone. It’s okay to seek help 💛"
    }[dominant_label]

    print(f"Message: {empathy_msg}")


# -----------------------------
# Step 5: Interactive CLI
# -----------------------------
all_entries = pd.DataFrame(columns=["text", "mental_label"])

while True:
    print("\nChoose input type:")
    print("1 - Type a sentence")
    print("2 - Upload a text file")
    print("3 - Quit")
    choice = input("Enter choice: ")

    if choice == "1":
        text = input("Type a sentence: ")
        label, msg = predict_mental_health(text)
        print(f"Predicted Mental Health Label: {label}")
        print(f"Message: {msg}")

        # Store entry
        all_entries = pd.concat([all_entries, pd.DataFrame([{"text": text, "mental_label": label}])])

        # Show graph if more than 1 entry
        if len(all_entries) > 1:
            plt.figure(figsize=(6,4))
            sns.countplot(x='mental_label', data=all_entries)
            plt.title("Mental Health Timeline")
            plt.show()

    elif choice == "2":
        file_path = input("Enter the path to your text file: ")
        analyze_file(file_path)

    elif choice == "3":
        break
    else:
        print("Invalid choice. Try again.")
