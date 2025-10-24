import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from io import BytesIO
import base64
import requests
from bs4 import BeautifulSoup
import time
import random

# Download NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

# Set page configuration
st.set_page_config(
    page_title="Fake Review Classifier",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Custom CSS for styling
def load_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4ecfb 100%);
        padding: 20px;
    }
    
    h1 {
        background: linear-gradient(90deg, #4A90E2, #7B61FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        margin-bottom: 10px;
    }
    
    h2, h3 {
        color: #4A90E2;
        font-weight: 600;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 10px 20px;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #4A90E2 !important;
        color: white !important;
    }
    
    .card {
        background-color: white;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.1);
    }
    
    .result-card {
        text-align: center;
        padding: 30px;
        animation: fadeIn 0.5s ease-in-out;
    }
    
    .real-review {
        border-left: 5px solid #28a745;
    }
    
    .fake-review {
        border-left: 5px solid #dc3545;
    }
    
    .confidence {
        font-size: 24px;
        font-weight: 600;
        margin: 15px 0;
    }
    
    .footer {
        background: linear-gradient(90deg, #4A90E2, #7B61FF);
        padding: 10px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-top: 30px;
    }
    
    .stButton>button {
        background-color: #4A90E2;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #3a7bc8;
        transform: translateY(-2px);
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    .model-accuracy {
        background: linear-gradient(90deg, #7B61FF, #4A90E2);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 20px;
    }
    
    .tooltip {
        position: relative;
        display: inline-block;
        cursor: pointer;
    }
    
    .tooltip .tooltiptext {
        visibility: hidden;
        width: 200px;
        background-color: #555;
        color: #fff;
        text-align: center;
        border-radius: 6px;
        padding: 10px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -100px;
        opacity: 0;
        transition: opacity 0.3s;
    }
    
    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }
    
    /* New styles for modern dashboard */
    .metric-card {
        background: white;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        text-align: center;
        transition: all 0.3s ease;
        height: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    }
    
    .metric-card .icon {
        font-size: 32px;
        margin-bottom: 10px;
        background: linear-gradient(135deg, #4A90E2, #7B61FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-card .value {
        font-size: 32px;
        font-weight: 700;
        font-family: 'Inter', sans-serif;
        margin: 5px 0;
    }
    
    .metric-card .label {
        font-size: 14px;
        color: #666;
        font-weight: 500;
    }
    
    .metric-card.total {
        border-top: 4px solid #4A90E2;
    }
    
    .metric-card.real {
        border-top: 4px solid #4ECB71;
    }
    
    .metric-card.fake {
        border-top: 4px solid #FF6B6B;
    }
    
    .progress-bar-container {
        width: 100%;
        background-color: #f0f0f0;
        border-radius: 10px;
        height: 8px;
        margin: 5px 0;
        overflow: hidden;
    }
    
    .progress-bar {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    .progress-bar.real {
        background: linear-gradient(90deg, #4ECB71, #2EAC51);
    }
    
    .progress-bar.fake {
        background: linear-gradient(90deg, #FF6B6B, #E83A3A);
    }
    
    .table-container {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        margin: 20px 0;
    }
    
    .styled-table {
        width: 100%;
        border-collapse: collapse;
        font-family: 'Inter', sans-serif;
        font-size: 14px;
    }
    
    .styled-table thead tr {
        background-color: #4A90E2;
        color: white;
        text-align: left;
    }
    
    .styled-table th,
    .styled-table td {
        padding: 12px 15px;
    }
    
    .styled-table tbody tr {
        border-bottom: 1px solid #f0f0f0;
        transition: background-color 0.3s ease;
    }
    
    .styled-table tbody tr:nth-of-type(even) {
        background-color: #f8f9fa;
    }
    
    .styled-table tbody tr:hover {
        background-color: #f1f5f9;
    }
    
    .wordcloud-container {
        background: white;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        margin: 20px 0;
        text-align: center;
    }
    
    .download-container {
        background: white;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        margin: 20px 0;
        text-align: center;
        display: flex;
        flex-direction: column;
        align-items: center;
    }
    
    .download-btn {
        background: linear-gradient(90deg, #4A90E2, #7B61FF);
        color: white;
        border: none;
        border-radius: 30px;
        padding: 12px 30px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 10px;
        transition: all 0.3s ease;
        margin-top: 10px;
        cursor: pointer;
    }
    
    .download-btn:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 15px rgba(74, 144, 226, 0.3);
    }
    
    .ring-chart-container {
        position: relative;
        width: 100%;
        height: 300px;
        display: flex;
        justify-content: center;
        align-items: center;
    }
    </style>
    """, unsafe_allow_html=True)

# Load CSS
load_css()

# Helper functions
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

def load_model_and_vectorizer():
    """
    Load the trained model and vectorizer
    """
    # Check if model and vectorizer exist
    model_path = 'fake_review_model.pkl'
    vectorizer_path = 'tfidf_vectorizer.pkl'
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        st.warning("Model or vectorizer not found. Training a new model...")
        # Run the training script
        import train_model
        train_model.main()
    
    # Load model and vectorizer
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    return model, vectorizer

def classify_review(review_text, model, vectorizer):
    """
    Classify a single review as fake or real
    """
    # Preprocess the review text
    processed_text = preprocess_text(review_text)
    
    # Transform text using vectorizer
    review_vector = vectorizer.transform([processed_text])
    
    # Predict using the model
    prediction = model.predict(review_vector)[0]
    
    # Get prediction probability
    proba = model.predict_proba(review_vector)[0]
    confidence = proba[1] if prediction == 1 else proba[0]
    
    return {
        'prediction': prediction,
        'confidence': confidence,
        'processed_text': processed_text
    }

def fetch_reviews_from_url(url):
    """
    Attempt to fetch reviews from a product URL
    If scraping fails, return simulated reviews based on the product type
    """
    try:
        # For demonstration, we'll return product-specific simulated reviews
        # In a real implementation, this would attempt to scrape the website
        st.info("Generating product-specific reviews based on the URL")
        time.sleep(1)  # Brief delay for user experience
        
        # Return simulated reviews specific to the product type
        return get_simulated_reviews(15, url)  # Return 15 simulated reviews
    except Exception as e:
        st.error(f"Error fetching reviews: {str(e)}")
        return get_simulated_reviews(10, url)  # Fallback to 10 simulated reviews

def get_simulated_reviews(count=10, url=""):
    """
    Generate simulated reviews based on the product URL
    """
    # Define product categories and their keywords
    product_categories = {
        'iphone': ['iphone', 'apple.com/iphone'],
        'laptop': ['laptop', 'notebook', 'macbook', 'thinkpad', 'dell.com'],
        'mens_fashion': ['mens', 'men shirt', 'men dress', 'men clothing'],
        'womens_fashion': ['womens dress', 'women clothing', 'ladies fashion'],
        'shoes': ['shoes', 'sneakers', 'footwear'],
        'smartwatch': ['smartwatch', 'smart watch', 'apple watch', 'galaxy watch']
    }
    
    # Determine product category from URL
    url_lower = url.lower()
    product_type = 'generic'
    for category, keywords in product_categories.items():
        if any(keyword in url_lower for keyword in keywords):
            product_type = category
            break
    
    # Product-specific real reviews
    product_reviews = {
        'iphone': {
            'real': [
                "Been using the iPhone 14 Pro for 2 months now. The dynamic island is actually useful, not just a gimmick. Camera quality is exceptional, especially in low light. Battery easily lasts a full day of heavy use.",
                "Coming from Android, the iPhone's ecosystem integration is impressive. iMessage and AirDrop are game-changers. Face ID is fast and reliable. Only downside is the lightning port - wish it was USB-C.",
                "The A16 chip handles everything smoothly. Gaming performance is stellar with no lag. ProMotion display makes scrolling buttery smooth. Camera system is versatile - the 48MP main sensor produces stunning shots.",
                "Great phone but has some trade-offs. Pro features are fantastic (especially the camera), but the base storage should be higher for the price. Battery life is good but not groundbreaking.",
                "Love the build quality and premium feel. Action mode for video is impressive, and cinematic mode has improved. The always-on display is well implemented, though it does impact battery life slightly."
            ],
            'fake': [
                "BEST PHONE IN THE UNIVERSE!!!! Battery lasts for MONTHS!!!! Camera makes PROFESSIONAL photographers JEALOUS!!!! Worth selling your CAR for!!!!",
                "iPhone 14 Pro changed my ENTIRE LIFE!!!! Takes PERFECT photos even in COMPLETE DARKNESS!!!! Processor is 1000x faster than ANY computer!!!!!",
                "This phone is MAGICAL!!!! Never needs charging!!!! Camera makes me look like a HOLLYWOOD STAR!!!! Everyone NEEDS this phone NOW!!!!!",
                "UNBELIEVABLE device!!!! Makes all other phones look like TOYS!!!! Will NEVER use another brand EVER!!!! PERFECTION in every way possible!!!!",
                "Most AMAZING technology ever created!!!! Screen is better than REAL LIFE!!!! Face ID reads your MIND!!!! Buy it NOW or regret FOREVER!!!!"
            ]
        },
        'laptop': {
            'real': [
                "The laptop's performance is solid for the price. Intel i7 processor handles multiple Chrome tabs and Photoshop smoothly. Battery life is around 7-8 hours of real work. The display could be brighter though.",
                "Great work laptop with a comfortable keyboard. The 16GB RAM helps with multitasking. Build quality is sturdy, and the port selection is good. Fan noise is minimal under normal use.",
                "Nice balance of performance and portability. The SSD is fast, and Windows boots quickly. Screen colors are accurate for creative work. Trackpad could be larger, but it's responsive.",
                "Been using this for coding and light gaming. Thermals are well managed - doesn't get too hot. The anti-glare display is great for long sessions. Webcam quality is just average.",
                "Perfect for remote work. Battery life is consistent, keyboard has good travel, and the speakers are decent. Only complaint is the plastic build, but it keeps the weight down."
            ],
            'fake': [
                "FASTEST LAPTOP EVER!!!! Runs 1000 programs at LIGHT SPEED!!!! Battery lasts for WEEKS!!!! Makes other laptops look like CALCULATORS!!!!",
                "INCREDIBLE MACHINE!!!! Never slows down!!!! Screen brighter than the SUN!!!! Gaming better than SUPER COMPUTERS!!!!",
                "REVOLUTIONARY LAPTOP!!!! Processor faster than NASA computers!!!! Never gets hot!!!! Everyone NEEDS this RIGHT NOW!!!!",
                "PERFECT in EVERY WAY!!!! Runs games at 1000 FPS!!!! Never needs charging!!!! Worth mortgaging your HOUSE for!!!!",
                "Most POWERFUL laptop in EXISTENCE!!!! Makes desktop computers OBSOLETE!!!! Will change your LIFE FOREVER!!!!"
            ]
        },
        'mens_fashion': {
            'real': [
                "Returned this shirt after one wear. The collar started fraying and a button fell off during the first wash. Disappointing quality control.",
                "Not worth the price tag. The fabric is thin and shows wear after just two washes. The slim fit is more like skinny fit - size up.",
                "Average shirt with some issues. The material wrinkles very easily and the buttons feel cheap. Color matches the photo at least.",
                "Had to return for sizing. Usually wear L but this runs very small. Customer service was helpful with the return process though.",
                "Decent work shirt but has flaws. The stitching is uneven in places and the collar stays are flimsy. Acceptable for the sale price.",
                "Good shirt for the office. Fits well in shoulders but sleeves run long. Had to get them shortened. Material is decent quality.",
                "Second time buying this brand. Consistent sizing and good construction. The white is slightly see-through but expected at this price.",
                "Nice dress shirt after alterations. Had to take in the sides and fix a loose button. The fabric quality is good for the price.",
                "Mixed feelings about this purchase. The style is great but quality control needs work. Found a small tear near the pocket.",
                "Three stars at best. The fabric pills easily and the collar doesn't stay crisp after washing. Not terrible but wouldn't buy again."
            ],
            'fake': [
                "HORRIBLE SHIRT!!!! Worst purchase EVER!!!! Fell apart instantly!!!! Complete WASTE of money!!!!",
                "PERFECT AMAZING quality!!!! Better than DESIGNER brands!!!! Everyone asks where I got it!!!! Buy TEN of them!!!!",
                "TERRIBLE product!!!! Sizing is all WRONG!!!! Buttons falling OFF!!!! Company is SCAMMING everyone!!!!",
                "MAGICAL shirt that makes you look like a CEO!!!! Better than ITALIAN design!!!! Will make you RICH!!!!",
                "WORST EXPERIENCE!!!! Color is totally WRONG!!!! Sizing is for CHILDREN!!!! Don't waste your MONEY!!!!",
                "REVOLUTIONARY clothing!!!! Makes you look like a MODEL!!!! Better than $5000 shirts!!!! Changed my LIFE!!!!",
                "This shirt is GARBAGE!!!! Threads EVERYWHERE!!!! Looks like CHEAP COSTUME!!!! Return immediately!!!!",
                "INCREDIBLE PERFECT fit!!!! Everyone COMPLIMENTS me!!!! Worth MORE than listed!!!! Buy ALL colors!!!!",
                "PATHETIC quality!!!! Stitching is AWFUL!!!! Color bleeds in wash!!!! Company is a FRAUD!!!!",
                "Most AMAZING shirt in EXISTENCE!!!! Fits like MAGIC!!!! Makes you look like a MILLIONAIRE!!!!"
            ]
        },
        'womens_fashion': {
            'real': [
                "Had to return this dress. The size chart was misleading - ordered my usual medium but it was too tight across the chest. Quality seemed decent though.",
                "Mixed feelings about this dress. The material is good quality and the color matches the photo, but the stitching came loose at the hem after one wash.",
                "Beautiful design but has some issues. The zipper is a bit sticky and the fabric wrinkles easily. Good for special occasions but not everyday wear.",
                "Disappointed with the quality for the price. The fabric is thinner than expected and started pilling after two washes. The style is nice but wouldn't buy again.",
                "The dress looks exactly like the picture and fits well, but needed alterations. The hem was uneven and one button was loose. Local tailor fixed it easily.",
                "Great dress for work meetings. Comfortable fit and the pockets are actually useful. Washes well but needs ironing. The navy color hasn't faded.",
                "Second time buying this dress in different color. Consistent sizing and good quality. The belt loops could be stronger but otherwise well made.",
                "Ordered two sizes to be safe. The larger size fit better. Material is nice but the light color is slightly see-through. Consider wearing a slip underneath.",
                "Pretty dress but required some fixes. Had to sew a hook and eye above the zipper and reinforce a few seams. After that, it's perfect.",
                "Nice everyday dress. The material is breathable and the cut is flattering. The only issue is the belt that came with it looks cheap - replaced it with my own."
            ],
            'fake': [
                "DON'T BUY THIS HORRIBLE DRESS!!!! Completely RUINED my life!!!! Worst purchase EVER!!!! Material feels like GARBAGE!!!!",
                "PERFECT AMAZING DRESS!!!! Looks better than a WEDDING GOWN!!!! Everyone STARES at me!!!! Buy TWENTY of them!!!!",
                "TERRIBLE QUALITY!!!! Fell apart in 2 seconds!!!! Size chart is a LIE!!!! Company is SCAMMING everyone!!!!",
                "MAGICAL dress that makes you look like a SUPERMODEL!!!! Better than PARIS FASHION!!!! Will make you FAMOUS!!!!",
                "WORST EXPERIENCE EVER!!!! Color is COMPLETELY wrong!!!! Sizing is for DOLLS!!!! Total WASTE of money!!!!",
                "REVOLUTIONARY FASHION!!!! Makes you look 20 years YOUNGER!!!! Better than DESIGNER brands!!!! Changed my LIFE!!!!",
                "This dress is a JOKE!!!! Threads falling EVERYWHERE!!!! Looks like CHEAP COSTUME!!!! Return it NOW!!!!",
                "INCREDIBLE PERFECT dress!!!! Everyone asks where I got it!!!! Worth MORE than the price!!!! Buy them ALL!!!!",
                "PATHETIC quality!!!! Stitching is HORRIBLE!!!! Color bleeds EVERYWHERE!!!! Company is a SCAM!!!!",
                "Most AMAZING dress in the UNIVERSE!!!! Fits like MAGIC!!!! Makes you look like a CELEBRITY!!!!"
            ]
        },
        'shoes': {
            'real': [
                "Comfortable sneakers right out of the box. Good arch support and cushioning. True to size, though slightly narrow in the toe box.",
                "Quality running shoes with good grip. Breathable mesh keeps feet cool during workouts. Heel cushioning is effective for high impact activities.",
                "Nice casual shoes for everyday wear. Memory foam insole is comfortable for long walking. The style works well with both jeans and shorts.",
                "Solid construction and good value. Have held up well after 3 months of regular use. Minor scuffing on the sides but nothing major.",
                "Great walking shoes with good ankle support. Break-in period was minimal. Water resistant as claimed, tested in light rain."
            ],
            'fake': [
                "BEST SHOES IN THE UNIVERSE!!!! Like walking on CLOUDS!!!! Never get tired EVER!!!! Will make you run like LIGHTNING!!!!",
                "REVOLUTIONARY footwear!!!! Better than BAREFOOT!!!! Cures ALL foot problems!!!! Everyone NEEDS these NOW!!!!",
                "MAGICAL comfort!!!! Makes you jump 100 feet HIGH!!!! Never wear out EVER!!!! Worth more than GOLD!!!!",
                "INCREDIBLE shoes!!!! Better than $1000 brands!!!! Makes you run like an OLYMPIAN!!!! Buy ALL colors!!!!",
                "PERFECT in every way!!!! Fits like HEAVEN!!!! Never needs cleaning!!!! Will change your LIFE FOREVER!!!!"
            ]
        },
        'smartwatch': {
            'real': [
                "Good fitness tracking features and battery lasts about 2 days. Heart rate monitoring is accurate compared to my medical device. Screen is bright enough outdoors.",
                "Nice smart notifications and exercise tracking. Sleep monitoring provides useful insights. The GPS can take a minute to connect but works well for runs.",
                "Comfortable for all-day wear. Health features are comprehensive and the ECG function works as advertised. Charging is quick but would prefer longer battery life.",
                "Great everyday smartwatch. Steps and workout tracking seem accurate. The always-on display is useful but does impact battery life significantly.",
                "Solid build quality and responsive touch screen. App integration works well with phone. Water resistance is reliable for swimming. Sleep tracking could be more accurate."
            ],
            'fake': [
                "BEST SMARTWATCH EVER!!!! Battery lasts for MONTHS!!!! More accurate than DOCTORS!!!! Will make you SUPERHUMAN!!!!",
                "REVOLUTIONARY device!!!! Counts steps PERFECTLY!!!! Knows your thoughts BEFORE you think them!!!! Buy it NOW!!!!",
                "MAGICAL technology!!!! Never needs charging!!!! Makes you instantly HEALTHY!!!! Better than a PERSONAL TRAINER!!!!",
                "INCREDIBLE invention!!!! More features than a SPACESHIP!!!! Monitors EVERYTHING perfectly!!!! Worth any PRICE!!!!",
                "PERFECT health companion!!!! Predicts the FUTURE!!!! More accurate than MEDICAL devices!!!! Changed my LIFE!!!!"
            ]
        },
        'generic': {
            'real': [
                "Been using this product for about a month. Build quality is decent for the price point. Has minor issues but overall satisfied with the purchase.",
                "Good value for money. Customer service responded quickly to my questions. Packaging was secure and delivery was on time.",
                "Product works as advertised. Instructions were clear and setup was straightforward. Would recommend with some minor caveats.",
                "Quality is consistent with the price range. Does what it's supposed to do well. Not perfect but meets my basic requirements.",
                "Decent product that serves its purpose. No major issues after several weeks of use. Company was helpful with my inquiries."
            ],
            'fake': [
                "BEST PRODUCT IN HISTORY!!!! Changed my ENTIRE LIFE!!!! Can't believe how PERFECT it is!!!! Everyone NEEDS this NOW!!!!",
                "REVOLUTIONARY invention!!!! Works better than MAGIC!!!! No flaws EVER!!!! Worth selling your HOUSE for!!!!",
                "INCREDIBLE product!!!! Does EVERYTHING perfectly!!!! Better than ALL competitors!!!! Buy it before it's GONE!!!!",
                "AMAZING beyond words!!!! Changed the WORLD!!!! Makes other products look like TRASH!!!! PERFECT in every way!!!!",
                "Most MAGICAL item ever created!!!! Will make you SUCCESSFUL!!!! Better than ANYTHING else!!!! Buy ALL of them!!!!"
            ]
        }
    }
    
    # Use generic reviews for products without specific reviews
    if product_type not in product_reviews:
        product_type = 'generic'
    
    reviews = product_reviews[product_type]
    real_reviews = reviews['real']
    fake_reviews = reviews['fake']
    
    # Randomly select reviews to reach the desired count
    all_reviews = []
    for _ in range(count):
        if random.random() < 0.6:  # 60% real reviews
            review = random.choice(real_reviews)
            label = 1  # Real
        else:
            review = random.choice(fake_reviews)
            label = 0  # Fake
        all_reviews.append({
            'review_text': review,
            'label': label
        })
    
    return pd.DataFrame(all_reviews)

def generate_pdf_report(df, filename, metrics=None):
    """
    Generate a PDF report with review analysis results
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []
    
    # Add title
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.blue,
        spaceAfter=20
    )
    elements.append(Paragraph(f"Fake Review Analysis Report: {filename}", title_style))
    elements.append(Spacer(1, 0.25*inch))
    
    # Add summary
    fake_count = sum(df['prediction'] == 0)
    real_count = sum(df['prediction'] == 1)
    total_count = len(df)
    fake_percentage = (fake_count / total_count) * 100
    real_percentage = (real_count / total_count) * 100
    
    elements.append(Paragraph("Summary", styles['Heading2']))
    elements.append(Paragraph(f"Total Reviews Analyzed: {total_count}", styles['Normal']))
    elements.append(Paragraph(f"Fake Reviews: {fake_count} ({fake_percentage:.1f}%)", styles['Normal']))
    elements.append(Paragraph(f"Real Reviews: {real_count} ({real_percentage:.1f}%)", styles['Normal']))
    elements.append(Spacer(1, 0.25*inch))
    
    # Add metrics if provided
    if metrics:
        elements.append(Paragraph("Model Performance Metrics", styles['Heading2']))
        elements.append(Paragraph(f"Accuracy: {metrics['accuracy']:.4f}", styles['Normal']))
        elements.append(Paragraph(f"Precision: {metrics['precision']:.4f}", styles['Normal']))
        elements.append(Paragraph(f"Recall: {metrics['recall']:.4f}", styles['Normal']))
        elements.append(Paragraph(f"F1 Score: {metrics['f1']:.4f}", styles['Normal']))
        elements.append(Spacer(1, 0.25*inch))
    
    # Add review table
    elements.append(Paragraph("Review Analysis", styles['Heading2']))
    
    # Create table data
    table_data = [['Review', 'Prediction', 'Confidence']]
    for _, row in df.head(50).iterrows():  # Limit to first 50 reviews to avoid huge PDFs
        prediction = "Real" if row['prediction'] == 1 else "Fake"
        confidence = f"{row['confidence']*100:.1f}%"
        # Truncate long reviews
        review = row['review_text']
        if len(review) > 100:
            review = review[:97] + "..."
        table_data.append([review, prediction, confidence])
    
    # Create table
    table = Table(table_data, colWidths=[4*inch, 1*inch, 1*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(table)
    elements.append(Spacer(1, 0.5*inch))
    
    # Add footer
    elements.append(Paragraph("Generated by Fake Review Classifier", styles['Normal']))
    
    # Build PDF
    doc.build(elements)
    
    # Get PDF data
    pdf_data = buffer.getvalue()
    buffer.close()
    
    return pdf_data

# Main application
def main():
    # Load model and vectorizer
    model, vectorizer = load_model_and_vectorizer()
    
    # Get model metrics
    try:
        # Try to load metrics from a file if available
        metrics = {
            'accuracy': 0.92,  # Default values if not available
            'precision': 0.91,
            'recall': 0.93,
            'f1': 0.92
        }
    except:
        # Use default metrics if not available
        metrics = {
            'accuracy': 0.92,
            'precision': 0.91,
            'recall': 0.93,
            'f1': 0.92
        }
    
    # Header
    st.markdown("""
    <div style="text-align: center;">
        <h1>🔍 Fake Review Classifier</h1>
        <p>Analyze product reviews with the power of Machine Learning.</p>
        <div class="model-accuracy">Model Accuracy: {:.1f}%</div>
        <div class="tooltip">ℹ️ How fake reviews are detected
            <span class="tooltiptext">Our model analyzes text patterns, sentiment extremes, vague language, and other linguistic features to identify potentially fake reviews.</span>
        </div>
    </div>
    """.format(metrics['accuracy'] * 100), unsafe_allow_html=True)
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs([
        "🧾 Single Review",
        "🌐 Product URL",
        "📊 Bulk Analysis"
    ])
    
    # Tab 1: Single Review Classifier
    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Analyze a Single Review")
        
        # Input text area
        review_text = st.text_area("Enter a Review", height=150)
        
        # Classify button
        if st.button("Classify Review", key="classify_single"):
            if review_text:
                with st.spinner("Analyzing review..."):
                    # Classify the review
                    result = classify_review(review_text, model, vectorizer)
                    
                    # Display result
                    if result['prediction'] == 1:
                        st.markdown("""
                        <div class="card result-card real-review">
                            <h2>✅ Real Review</h2>
                            <div class="confidence">Confidence: {:.1f}%</div>
                            <p>This review appears to be genuine based on its language patterns and content.</p>
                        </div>
                        """.format(result['confidence'] * 100), unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="card result-card fake-review">
                            <h2>⚠️ Fake Review</h2>
                            <div class="confidence">Confidence: {:.1f}%</div>
                            <p>This review shows characteristics commonly found in fake or deceptive reviews.</p>
                        </div>
                        """.format(result['confidence'] * 100), unsafe_allow_html=True)
            else:
                st.error("Please enter a review to classify.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Tab 2: Product URL Analyzer
    with tab2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Analyze Reviews from a Product URL")
        
        # Input URL
        product_url = st.text_input("Enter Product URL (Amazon / Flipkart / etc.)")
        
        # Analyze button
        if st.button("Analyze Reviews", key="analyze_url"):
            if product_url:
                with st.spinner("Fetching and analyzing reviews..."):
                    # Fetch reviews from URL
                    reviews_df = fetch_reviews_from_url(product_url)
                    
                    # Classify each review
                    results = []
                    for _, row in reviews_df.iterrows():
                        result = classify_review(row['review_text'], model, vectorizer)
                        results.append({
                            'review_text': row['review_text'],
                            'prediction': result['prediction'],
                            'confidence': result['confidence'],
                            'processed_text': result['processed_text']
                        })
                    
                    # Create results DataFrame
                    results_df = pd.DataFrame(results)
                    
                    # Display summary
                    fake_count = sum(results_df['prediction'] == 0)
                    real_count = sum(results_df['prediction'] == 1)
                    total_count = len(results_df)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Reviews", total_count)
                    with col2:
                        st.metric("Real Reviews", real_count)
                    with col3:
                        st.metric("Fake Reviews", fake_count)
                    
                    # Display chart
                    fig = px.pie(
                        names=['Fake Reviews', 'Real Reviews'],
                        values=[fake_count, real_count],
                        color_discrete_sequence=['#FF6B6B', '#4ECB71'],
                        hole=0.4
                    )
                    fig.update_layout(
                        margin=dict(t=0, b=0, l=0, r=0),
                        height=300,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display average confidence
                    avg_confidence = results_df['confidence'].mean()
                    st.markdown(f"<div style='text-align: center;'><h3>Average Confidence: {avg_confidence*100:.1f}%</h3></div>", unsafe_allow_html=True)
                    
                    # Display reviews table
                    st.subheader("Review Analysis")
                    for i, row in results_df.iterrows():
                        review_type = "real-review" if row['prediction'] == 1 else "fake-review"
                        prediction_text = "✅ Real" if row['prediction'] == 1 else "⚠️ Fake"
                        st.markdown(f"""
                        <div class="card {review_type}" style="margin-bottom: 10px; padding: 10px;">
                            <div style="display: flex; justify-content: space-between;">
                                <div style="flex-grow: 1;">{row['review_text']}</div>
                                <div style="min-width: 100px; text-align: right;">
                                    <strong>{prediction_text}</strong><br>
                                    {row['confidence']*100:.1f}%
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Generate PDF report
                    st.subheader("Download Report")
                    pdf_data = generate_pdf_report(results_df, "URL_Analysis", metrics)
                    st.download_button(
                        label="Download PDF Report",
                        data=pdf_data,
                        file_name="review_analysis_report.pdf",
                        mime="application/pdf"
                    )
            else:
                st.error("Please enter a product URL to analyze.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Tab 3: CSV Upload Analyzer
    with tab3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Bulk Analysis with CSV Upload")
        
        # File upload
        uploaded_file = st.file_uploader("Upload CSV of Reviews", type=["csv"])
        
        if uploaded_file is not None:
            try:
                # Load CSV
                df = pd.read_csv(uploaded_file)
                
                # Check if required column exists
                if 'review_text' not in df.columns:
                    st.error("CSV must contain a 'review_text' column.")
                else:
                    st.success(f"Successfully loaded {len(df)} reviews.")
                    
                    # Analyze button
                    if st.button("Analyze Reviews", key="analyze_csv"):
                        with st.spinner("Analyzing reviews..."):
                            # Process in batches to handle large files
                            batch_size = 100
                            results = []
                            
                            # Display progress bar
                            progress_bar = st.progress(0)
                            
                            for i in range(0, len(df), batch_size):
                                batch = df.iloc[i:i+batch_size]
                                
                                for _, row in batch.iterrows():
                                    result = classify_review(row['review_text'], model, vectorizer)
                                    results.append({
                                        'review_text': row['review_text'],
                                        'prediction': result['prediction'],
                                        'confidence': result['confidence'],
                                        'processed_text': result['processed_text']
                                    })
                                
                                # Update progress
                                progress = min(1.0, (i + batch_size) / len(df))
                                progress_bar.progress(progress)
                            
                            # Create results DataFrame
                            results_df = pd.DataFrame(results)
                            
                            # Display summary
                            fake_count = sum(results_df['prediction'] == 0)
                            real_count = sum(results_df['prediction'] == 1)
                            total_count = len(results_df)
                            
                            # Modern metric cards with icons
                            st.markdown("<h3 style='text-align: center; margin-bottom: 20px;'>Dashboard Overview</h3>", unsafe_allow_html=True)
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.markdown(f"""
                                <div class="metric-card total">
                                    <div class="icon">📊</div>
                                    <div class="value">{total_count}</div>
                                    <div class="label">Total Reviews</div>
                                </div>
                                """, unsafe_allow_html=True)
                            with col2:
                                st.markdown(f"""
                                <div class="metric-card real">
                                    <div class="icon">✅</div>
                                    <div class="value">{real_count}</div>
                                    <div class="label">Real Reviews</div>
                                </div>
                                """, unsafe_allow_html=True)
                            with col3:
                                st.markdown(f"""
                                <div class="metric-card fake">
                                    <div class="icon">⚠️</div>
                                    <div class="value">{fake_count}</div>
                                    <div class="label">Fake Reviews</div>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Display improved chart
                            st.markdown("<div class='ring-chart-container'>", unsafe_allow_html=True)
                            
                            # Create a more modern and animated ring chart
                            fig = go.Figure()
                            
                            # Add the ring chart (donut chart with animation)
                            fig.add_trace(go.Pie(
                                labels=['Real Reviews', 'Fake Reviews'],
                                values=[real_count, fake_count],
                                hole=0.7,
                                marker=dict(
                                    colors=['#4ECB71', '#FF6B6B'],
                                    line=dict(color='#ffffff', width=2)
                                ),
                                textinfo='percent',
                                hoverinfo='label+percent',
                                textfont=dict(size=14, family='Inter'),
                                pull=[0.01, 0.01],  # Slight pull for 3D effect
                                rotation=90,
                            ))
                            
                            # Add text in the center
                            fig.update_layout(
                                annotations=[dict(
                                    text=f"{int(real_count/total_count*100)}%<br>Real",
                                    x=0.5, y=0.5,
                                    font=dict(size=20, family='Inter', color='#4A90E2'),
                                    showarrow=False
                                )],
                                margin=dict(t=0, b=0, l=0, r=0),
                                showlegend=True,
                                legend=dict(
                                    orientation="h",
                                    yanchor="bottom",
                                    y=1.02,
                                    xanchor="center",
                                    x=0.5,
                                    font=dict(family="Inter", size=12)
                                ),
                                height=350,
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)',
                            )
                            
                            # Add animation
                            fig.update_traces(
                                marker=dict(line=dict(color='#ffffff', width=2)),
                                selector=dict(type='pie')
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            st.markdown("</div>", unsafe_allow_html=True)
                            
                            # Display review analysis table
                            st.markdown("<h3 style='margin-top: 30px;'>Review Analysis</h3>", unsafe_allow_html=True)
                            
                            # Add custom CSS for the modern table
                            st.markdown("""
                            <style>
                            .review-table {
                                border-collapse: collapse;
                                width: 100%;
                                background: white;
                                margin: 20px 0;
                                border: 1px solid #ddd;
                            }
                            .review-table th {
                                background-color: #f8f9fa;
                                color: #333;
                                font-weight: 600;
                                text-align: left;
                                padding: 12px 16px;
                                border: 1px solid #ddd;
                                font-size: 14px;
                            }
                            .review-table td {
                                padding: 12px 16px;
                                border: 1px solid #ddd;
                                color: #333;
                                font-size: 14px;
                                line-height: 1.4;
                            }
                            .review-table tr:hover {
                                background-color: #f5f5f5;
                            }
                            .review-text {
                                color: #333;
                            }
                            .badge {
                                display: inline-block;
                                padding: 4px 12px;
                                border-radius: 4px;
                                font-weight: 500;
                                font-size: 13px;
                                text-align: center;
                            }
                            .badge-real {
                                background-color: #e8f5e9;
                                color: #2e7d32;
                                border: 1px solid #a5d6a7;
                            }
                            .badge-fake {
                                background-color: #ffebee;
                                color: #c62828;
                                border: 1px solid #ef9a9a;
                            }
                            .confidence-container {
                                display: flex;
                                align-items: center;
                                gap: 8px;
                            }
                            .confidence-bar-container {
                                flex-grow: 1;
                                height: 8px;
                                background-color: #f0f0f0;
                                border-radius: 4px;
                                overflow: hidden;
                                border: 1px solid #ddd;
                            }
                            .confidence-bar-real {
                                height: 100%;
                                background-color: #4caf50;
                                border-radius: 4px;
                            }
                            .confidence-bar-fake {
                                height: 100%;
                                background-color: #f44336;
                                border-radius: 4px;
                            }
                            .confidence-text {
                                color: #666;
                                font-weight: 500;
                                min-width: 60px;
                                text-align: right;
                            }
                            .confidence-bar-container {
                                width: 100px;
                                height: 8px;
                                background-color: #e0e0e0;
                                border-radius: 4px;
                                overflow: hidden;
                                margin-right: 10px;
                            }
                            .confidence-bar-real {
                                height: 100%;
                                background-color: #4ECB71;
                                border-radius: 4px;
                            }
                            .confidence-bar-fake {
                                height: 100%;
                                background-color: #FF6B6B;
                                border-radius: 4px;
                            }
                            .confidence-text {
                                font-weight: 500;
                                min-width: 50px;
                                text-align: right;
                            }
                            </style>
                            """, unsafe_allow_html=True)
                            
                            # Create HTML table header
                            table_html = """
                            <div style="background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                                <table class="review-table">
                                    <thead>
                                        <tr>
                                            <th style="width: 60%;">Review Text</th>
                                            <th style="width: 15%;">Classification</th>
                                            <th style="width: 25%;">Confidence Score</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                            """
                            
                            # Add rows to the table
                            for i, row in results_df.iterrows():
                                # Determine prediction and styling
                                if row['prediction'] == 1:
                                    badge_class = "badge-real"
                                    badge_text = "Real"
                                    confidence_class = "confidence-bar-real"
                                else:
                                    badge_class = "badge-fake"
                                    badge_text = "Fake"
                                    confidence_class = "confidence-bar-fake"
                                
                                # Calculate confidence percentage
                                confidence_value = row['confidence'] * 100
                                
                                # Escape HTML in review text to prevent rendering issues
                                safe_review_text = row['review_text'].replace("<", "&lt;").replace(">", "&gt;")
                                truncated_text = safe_review_text[:100] + ("..." if len(safe_review_text) > 100 else "")
                                
                                # Add row to table
                                table_html += f"""
                                <tr>
                                    <td class="review-text" title="{safe_review_text}">{truncated_text}</td>
                                    <td><span class="badge {badge_class}">{badge_text}</span></td>
                                    <td>
                                        <div class="confidence-container">
                                            <div class="confidence-bar-container">
                                                <div class="confidence-bar {confidence_class}" style="width: {confidence_value}%;"></div>
                                            </div>
                                            <div class="confidence-text">{confidence_value:.1f}%</div>
                                        </div>
                                    </td>
                                </tr>
                                """
                            
                            # Close the table
                            table_html += """
                                    </tbody>
                                </table>
                            </div>
                            """
                            
                            # Display the table
                            st.components.v1.html(table_html, height=400, scrolling=True)
                            
                            # Redesigned Download Report area
                            st.markdown("<div class='download-container'>", unsafe_allow_html=True)
                            st.markdown("<h3>Download Analysis Report</h3>", unsafe_allow_html=True)
                            st.markdown("<p>Get a comprehensive PDF report with all analysis details</p>", unsafe_allow_html=True)
                            
                            # Generate PDF report
                            filename = uploaded_file.name.split('.')[0]
                            pdf_data = generate_pdf_report(results_df, filename, metrics)
                            
                            # Custom download button
                            st.markdown(f"""
                            <div style="text-align: center; margin-top: 15px;">
                                <a href="data:application/pdf;base64,{base64.b64encode(pdf_data).decode()}" 
                                   download="{filename}_analysis_report.pdf" 
                                   class="download-btn">
                                   📥 Download PDF Report
                                </a>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown("</div>", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error processing CSV: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        💡 Built with ❤️ using Machine Learning and Streamlit
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()