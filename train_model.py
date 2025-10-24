import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

def preprocess_text(text):
    """
    Preprocess text by converting to lowercase, removing punctuation and stopwords
    """
    if isinstance(text, str):
        # Convert to lowercase
        text = text.lower()
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [word for word in tokens if word not in stop_words]
        # Join tokens back into string
        return ' '.join(tokens)
    else:
        return ''

def load_and_preprocess_data(file_path):
    """
    Load dataset and preprocess text
    """
    # For demonstration, we'll create a sample dataset if file doesn't exist
    if not os.path.exists(file_path):
        print(f"File {file_path} not found. Creating sample dataset...")
        # Create sample dataset
        data = create_sample_dataset()
        # Save sample dataset
        data.to_csv(file_path, index=False)
        print(f"Sample dataset saved to {file_path}")
    else:
        # Load dataset
        data = pd.read_csv(file_path)
    
    # Ensure required columns exist
    required_cols = ['review_text', 'label']
    if not all(col in data.columns for col in required_cols):
        raise ValueError(f"Dataset must contain columns: {required_cols}")
    
    # Preprocess text
    print("Preprocessing text...")
    data['processed_text'] = data['review_text'].apply(preprocess_text)
    
    return data

def create_sample_dataset():
    """
    Create a sample dataset for demonstration purposes
    """
    # Real reviews tend to be more detailed, specific, and balanced
    real_reviews = [
        "I've been using this product for 3 months now and it's been great. The battery life is excellent and the screen is very clear. There are some minor issues with the software but overall I'm satisfied.",
        "This phone exceeded my expectations. The camera quality is outstanding, especially in low light. The only downside is that it heats up a bit during gaming.",
        "After using this laptop for a week, I can say it's decent but not amazing. The keyboard feels nice but the trackpad is a bit unresponsive at times. Battery life is average.",
        "The headphones have good sound quality and are comfortable to wear for long periods. However, the noise cancellation could be better. Overall good value for the price.",
        "I bought this blender to make smoothies and it works perfectly for that. It's easy to clean and not too loud. The only issue is that the lid can be a bit difficult to secure properly.",
        "This coffee maker is simple to use and makes great coffee. I've had it for 6 months with no issues. The carafe keeps coffee hot for about an hour.",
        "The hiking boots are very comfortable and provide good ankle support. I've used them on several trails and they've held up well. They did take a few days to break in though.",
        "This moisturizer works well for my sensitive skin. It's not greasy and absorbs quickly. The scent is very mild which I appreciate.",
        "The TV has excellent picture quality and was easy to set up. The smart features work well but the remote could be better designed. Overall I'm happy with my purchase.",
        "This office chair is comfortable for long work days. The adjustable features help with finding the right position. Assembly was straightforward but took about an hour."
    ]
    
    # Fake reviews often have excessive enthusiasm, vague descriptions, and extreme sentiments
    fake_reviews = [
        "Best product ever!!! I can't believe how amazing this is. Changed my life completely. Everyone needs to buy this right now!!! 100% perfect in every way!!!!",
        "This is the greatest phone I have ever used! It does absolutely everything perfectly! No flaws whatsoever! I'm so happy I bought it! Will buy again and again!",
        "Absolutely incredible laptop! Lightning fast and perfect in every way! The best purchase I've ever made! You'd be crazy not to buy this! Worth every penny and more!",
        "These headphones are AMAZING!!! The sound is PERFECT and they are SO comfortable! I wear them ALL DAY and they're the BEST! You NEED these in your life!!!",
        "This blender changed my life!!! It blends EVERYTHING perfectly in seconds! I use it 10 times a day! Best kitchen appliance ever created! Buy it now!!!",
        "This coffee maker is a miracle machine! Makes the most PERFECT coffee I've ever tasted! So easy to use a child could do it! Worth 10x what I paid!",
        "These are the most INCREDIBLE boots ever made! I can walk for DAYS with zero discomfort! They're PERFECT for ANY terrain! Best footwear on the planet!",
        "This moisturizer is MAGICAL! All my skin problems disappeared overnight! It's like a miracle in a jar! I look 10 years younger! Everyone comments on my PERFECT skin now!",
        "This TV has the most AMAZING picture quality ever! It's like looking through a window! The colors are PERFECT! The smart features are INCREDIBLE! Best TV in existence!",
        "This chair is the most comfortable thing I've ever sat in! It's like sitting on a cloud! My back pain is COMPLETELY gone! I could sit in it forever! PERFECT office chair!"
    ]
    
    # Create DataFrame
    reviews = real_reviews + fake_reviews
    labels = [1] * len(real_reviews) + [0] * len(fake_reviews)  # 1 for real, 0 for fake
    
    data = pd.DataFrame({
        'review_text': reviews,
        'label': labels
    })
    
    # Shuffle the data
    return data.sample(frac=1, random_state=42).reset_index(drop=True)

def train_model(data, model_save_path='fake_review_model.pkl', vectorizer_save_path='tfidf_vectorizer.pkl'):
    """
    Train a Random Forest Classifier on the preprocessed data
    """
    # Split data into features and target
    X = data['processed_text']
    y = data['label']
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create TF-IDF vectorizer
    print("Creating TF-IDF features...")
    tfidf_vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    
    # Train Random Forest Classifier
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Fake', 'Real'],
                yticklabels=['Fake', 'Real'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    
    # Save model and vectorizer
    print(f"Saving model to {model_save_path}...")
    joblib.dump(model, model_save_path)
    print(f"Saving vectorizer to {vectorizer_save_path}...")
    joblib.dump(tfidf_vectorizer, vectorizer_save_path)
    
    return {
        'model': model,
        'vectorizer': tfidf_vectorizer,
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    }

def main():
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Path to dataset
    dataset_path = 'data/reviews_dataset.csv'
    
    # Load and preprocess data
    data = load_and_preprocess_data(dataset_path)
    
    # Train model
    result = train_model(data)
    
    print("Model training complete!")
    print(f"Model accuracy: {result['metrics']['accuracy']:.4f}")

if __name__ == "__main__":
    main()