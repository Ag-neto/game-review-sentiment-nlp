# Game Review Sentiment Analysis

Sentiment analysis on video game reviews using classical NLP techniques. The goal is to automatically classify player reviews as **positive**, **negative**, or **mixed**, helping developers and publishers understand player feedback at scale.

## Dataset

[auphong2707/game-reviews-sentiment](https://huggingface.co/datasets/auphong2707/game-reviews-sentiment) (Hugging Face)

- ~630,000 labeled game reviews
- 20,000 samples used for training/testing
- Three classes: `positive`, `negative`, `mixed`
- Features: `review_text`, `review_score`, `review_category`

## Approach

| Step | Detail |
|------|--------|
| Preprocessing | Lowercase, URL removal, special character removal |
| Vectorization | TF-IDF (10,000 features, unigrams + bigrams) |
| Models | Logistic Regression, LinearSVC, Naive Bayes |
| Split | 80% train / 20% test (stratified) |

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.8147** | **0.8004** | **0.8147** | **0.7977** |
| SVM (LinearSVC) | 0.7903 | 0.7755 | 0.7903 | 0.7802 |
| Naive Bayes | 0.7665 | 0.7457 | 0.7665 | 0.7171 |

Logistic Regression achieved the best results across all metrics.

## Files

- `game_sentiment_analysis_project.ipynb` — full notebook with code, analysis, visualizations, and an interactive demo widget
- `game_sentiment_analysis_project.pdf` — PDF export of the notebook

## Requirements

```
datasets
scikit-learn
pandas
numpy
matplotlib
seaborn
ipywidgets
```

## Course

Natural Language Processing 1 — Fanshawe College
