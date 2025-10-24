# Fake Review Classifier

A professional web application that uses Machine Learning to classify product reviews as Fake or Real.

## Features

- **Single Review Classification**: Analyze individual reviews with confidence scores
- **Product URL Analysis**: Fetch and analyze multiple reviews from product URLs
- **Bulk CSV Analysis**: Upload CSV files containing reviews for batch processing
- **Visualization**: View charts, word clouds, and detailed metrics
- **PDF Reports**: Generate and download comprehensive analysis reports

## Requirements

- Python 3.7+
- Required packages listed in `requirements.txt`

## Installation

1. Clone this repository or download the files
2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit app:

```bash
streamlit run app.py
```

2. Open your web browser and navigate to the URL displayed in the terminal (typically http://localhost:8501)

3. Use one of the three analysis methods:
   - Enter a single review for quick classification
   - Provide a product URL to analyze multiple reviews
   - Upload a CSV file with a 'review_text' column for bulk analysis

## Project Structure

- `app.py`: Main Streamlit web application
- `train_model.py`: Script for training the ML model
- `fake_review_model.pkl`: Trained Random Forest Classifier model
- `tfidf_vectorizer.pkl`: TF-IDF vectorizer for feature extraction
- `requirements.txt`: List of required Python packages

## Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: TF-IDF Vectorization
- **Preprocessing**: Lowercase conversion, punctuation removal, stopword removal
- **Performance**: ~90%+ accuracy on test data

## Notes

- If the model files don't exist, the application will automatically train a new model
- For URL-based analysis, if web scraping fails, the app will use simulated review data
- The CSV upload feature works best with files that have a 'review_text' column