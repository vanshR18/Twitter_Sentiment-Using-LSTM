

import re
import torch
import torch.nn as nn
from collections import Counter

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

# ── Device 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Vocab / encoding constants
MAX_LEN   = 50
PAD_TOKEN = '<PAD>'   # index 0
UNK_TOKEN = '<UNK>'   # index 1

# ── Model hyperparameters
EMBED_DIM  = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT    = 0.4

# ── Stopwords
STOP_WORDS = set(stopwords.words('english'))


# ── Step 1: Text cleaning 
def clean_tweet(text: str) -> list:
    """
    Clean and tokenize a raw tweet into a list of tokens.
    Matches exactly what was used during training.
    """
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)        # remove URLs
    text = re.sub(r'@\w+', '', text)                   # remove @mentions
    text = re.sub(r'#(\w+)', r'\1', text)              # strip # from hashtags
    text = re.sub(r'[^a-z\s]', '', text)               # keep only letters
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return tokens


# ── Step 2: Encode tokens → integer IDs  
def encode(tokens: list, word2idx: dict, max_len: int = MAX_LEN) -> list:
    """
    Convert token list → fixed-length integer list (truncate / pad).
    Uses word2idx vocab. Unknown tokens map to index 1 (UNK).
    """
    ids  = [word2idx.get(t, 1) for t in tokens[:max_len]]
    ids += [0] * (max_len - len(ids))                  # pad with 0 (PAD index)
    return ids


# ── Step 3: Model class 
class SentimentLSTM(nn.Module):
    """
    Bidirectional LSTM for binary sentiment classification.
    Architecture matches exactly what was trained in the notebook.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()

        # Embedding layer: converts token IDs → dense vectors
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)

        # Classifier head (hidden*2 because bidirectional)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)           
        )

    def forward(self, x):
        embedded             = self.dropout(self.embedding(x))
        out, (hidden, _)     = self.lstm(embedded)
        hidden_fwd           = hidden[-2]              # forward final hidden
        hidden_bwd           = hidden[-1]              # backward final hidden
        combined             = torch.cat([hidden_fwd, hidden_bwd], dim=1)
        logits               = self.fc(self.dropout(combined))
        return logits.squeeze(1)


# ── Step 4: Full predict function 
def predict(text: str, model: SentimentLSTM, word2idx: dict,
            max_len: int = MAX_LEN, threshold: float = 0.5):
    """
    Predict sentiment for a single tweet string.

    Args:
        text      : raw tweet text
        model     : loaded SentimentLSTM model (eval mode)
        word2idx  : vocabulary dict built during training
        max_len   : sequence length (must match training, default 50)
        threshold : probability cutoff for Positive (default 0.5)

    Returns:
        label     : "Positive" or "Negative"
        prob      : confidence score (float 0–1)
    """
    model.eval()
    tokens  = clean_tweet(text)
    encoded = encode(tokens, word2idx, max_len)
    x       = torch.tensor([encoded], dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()

    label = 'Positive' if prob >= threshold else 'Negative'
    return label, round(prob, 4)
