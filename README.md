### Sentiment Analysis on Amazon Product Reviews
#### Project Overview
Customer reviews provide valuable insights into product quality and user satisfaction. However, the large number of reviews generated on e-commerce platforms makes manual analysis difficult.
This project develops a sentiment classification system that automatically categorizes Amazon product reviews into positive, neutral, or negative sentiments using Natural Language Processing (NLP) techniques.
A Linear Support Vector Machine (SVM) model was deployed through a Streamlit web application, allowing users to input a review and receive an instant sentiment prediction.
After deployment, a transformer-based model (DistilBERT) was implemented as a model improvement experiment to evaluate the performance of deep learning approaches compared to traditional machine learning models.

Dataset
The dataset contains Amazon product reviews labeled with sentiment classes.

Columns
review – text of the product review
label – sentiment category (positive, neutral, negative)
After data cleaning and removing duplicates, the dataset contains 13,194 reviews.

#### Project Workflow
The project follows a complete NLP pipeline.

1. Exploratory Data Analysis (EDA)

Class distribution analysis

Review length analysis

Word count distribution

Trigram analysis

2. Text Preprocessing

Lowercasing

Removing punctuation

Cleaning text

3. Feature Engineering

TF-IDF Vectorization

Unigrams, Bigrams, and Trigrams

4. Model Training

The following machine learning models were trained:

Logistic Regression

Linear Support Vector Machine (SVM)

Random Forest

5. Model Evaluation

Models were evaluated using:

Accuracy

Precision

Recall

F1-score

Confusion Matrix

6. Hyperparameter Tuning
GridSearchCV was used to optimize the SVM model, which produced the best performance among traditional machine learning models.

7. Model Deployment
The optimized SVM model was deployed using Streamlit, enabling users to interact with the sentiment classifier through a web interface.

8. Model Improvement (Deep Learning)
To further explore performance improvements, a DistilBERT transformer model was implemented.
This model leverages contextual embeddings to better understand the meaning of text and achieved higher accuracy compared to traditional models.

Model Performance

Model	Accuracy

Logistic Regression	~0.79

Linear SVM (Deployed)	~0.80

Random Forest	~0.80

DistilBERT (Experiment)	~0.89

While DistilBERT achieved the highest accuracy, the SVM model was retained for deployment due to its significantly faster inference time and lower computational requirements.

### How to Run the Project
1. Install Dependencies
2. pip install -r requirements.txt
3. Run the Streamlit App
4. streamlit run app.py
5. The application will open in your browser.

#### Technologies Used
Python

Scikit-learn

HuggingFace Transformers

PyTorch

Pandas

NumPy

Streamlit

Matplotlib

Seaborn

#### Future Improvements

Improve detection of minority sentiment classes

Deploy the application to a cloud platform

Explore additional transformer models for sentiment classification


