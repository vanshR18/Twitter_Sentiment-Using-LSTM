

import argparse
import pickle
import torch
from model import SentimentLSTM, predict, DEVICE, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT



def load_model(weights_path: str, vocab_path: str):
    """
    Load vocab and model weights from disk.
    Returns (model, word2idx) ready for inference.
    """
    # 1. Load vocabulary
    print(f" Loading vocabulary from '{vocab_path}'...")
    with open(vocab_path, 'rb') as f:
        word2idx = pickle.load(f)
    vocab_size = len(word2idx)
    print(f"   Vocab size : {vocab_size:,}")

    # 2. Rebuild model architecture 
    print(f" Building SentimentLSTM...")
    model = SentimentLSTM(
        vocab_size = vocab_size,
        embed_dim  = EMBED_DIM,
        hidden_dim = HIDDEN_DIM,
        num_layers = NUM_LAYERS,
        dropout    = DROPOUT
    ).to(DEVICE)

    # 3. Load saved weights
    print(f" Loading weights from '{weights_path}'...")
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    print(f" Model ready on {DEVICE}\n")
    return model, word2idx


# ── Main 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Twitter Sentiment Predictor")
    parser.add_argument("--text",       type=str,   default=None,  help="Tweet text to classify")
    parser.add_argument("--weights",    type=str,   default="best_lstm_sentiment.pt")
    parser.add_argument("--vocab",      type=str,   default="word2idx.pkl")
    parser.add_argument("--threshold",  type=float, default=0.5,   help="Positive threshold (default 0.5)")
    args = parser.parse_args()
