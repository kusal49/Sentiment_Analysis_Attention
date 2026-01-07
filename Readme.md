IMDB Sentiment Analysis with Attention Mechanism

Project Overview: 

This project implements a Deep Learning model to perform Sentiment Analysis on the IMDB Dataset of 50,000 movie reviews. The model distinguishes between positive and negative reviews with high precision.Unlike standard RNN implementations, this architecture utilizes Bidirectional LSTMs combined with a Self-Attention Mechanism. This allows the model to focus on specific, high-impact words within a sentence (contextual weighting) rather than treating all parts of the sequence equally, resulting in superior performance on long text sequences.

Key Features End-to-End NLP Pipeline: 

From tokenization and padding to inference.Advanced Architecture: Integrates Bidirectional LSTMs to capture context from both past and future states.Self-Attention Layer: Dynamically weighs the importance of different words in the review to improve classification accuracy.High Accuracy: Achieved 89.16% accuracy on the unseen test set.🛠️ Tech StackLanguage: PythonDeep Learning: TensorFlow, KerasData Manipulation: Pandas, NumPyPreprocessing: Keras Tokenizer, Pad SequencesDataset: Kaggle API (IMDB 50K Movie Reviews)


Model Architecture: 

The model is built using the Keras Functional API with the following structure:Input Layer: Accepts padded sequences (length 200).Embedding Layer: Converts word indices to dense vectors (128 dimensions).Bidirectional LSTM: 128 units with return_sequences=True to preserve temporal information.Attention Mechanism: Self-attention layer to compute context vectors.Global Average Pooling: Flattens the attention output.Dense Layers: Fully connected layers with ReLU activation and Dropout for regularization.Output Layer: Sigmoid activation for binary classification (0 = Negative, 1 = Positive).


Performance: 

The model was trained for 5 epochs with a batch size of 64.MetricScoreTest Accuracy89.16%Test Loss0.2813📂 DatasetThe project uses the IMDB Dataset of 50k Movie Reviews, which is downloaded programmatically using the Kaggle API.Classes: Positive / Negative (Balanced 50/50 split).Data Split: 80% Training (40,000 samples) / 20% Testing (10,000 samples).

Future Improvements: 

Implement Transformer-based models (BERT/RoBERTa) for comparison.Deploy the model as a REST API using FastAPI and Docker.Build a simple Streamlit UI for real-time user testing.