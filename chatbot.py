import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from underthesea import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from utils.constants import PAD_TOKEN, EOS_TOKEN, SOS_TOKEN, ANSWER_TOKEN, ENTITY_TOKEN
from train import (
    SimpleVocab,
    tokenize,
    build_vocabs,
    numericalize,
    collate_fn,  # not used directly, but ensures shared behavior
    build_model,
)

QUESTION = 'question'
RNN_NAME = 'rnn'
CNN_NAME = 'cnn'
TRANSFORMER_NAME = 'transformer'
ATTENTION_1 = 'bahdanau'
ATTENTION_2 = 'luong'
CUDA = 'cuda'
CPU = 'cpu'
UNK_TOKEN = '<unk>'


def top_k_top_p_filter(logits, top_k=0, top_p=0.0):
    """Apply top-k and/or nucleus (top-p) filtering to logits (1D tensor)."""
    logits = logits.clone()
    if top_k > 0:
        values, _ = torch.topk(logits, top_k)
        min_threshold = values[..., -1].unsqueeze(-1)
        logits[logits < min_threshold] = -float('inf')
    if top_p > 0.0 and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        # shift to keep first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = -float('inf')
    return logits


def ban_repeats(logits, generated, n):
    """Mask logits to prevent repeating n-grams. generated: list[int] (already produced, excl. current)."""
    if n <= 0:
        return logits
    if len(generated) < n - 1:
        return logits
    # last n-1 tokens
    prefix = generated[-(n - 1):]
    blocked = set()
    for i in range(len(generated) - n + 1):
        if generated[i:i + n - 1] == prefix:
            blocked.add(generated[i + n - 1])
    if blocked:
        logits[list(blocked)] = -float('inf')
    return logits


def load_vocab(path: Path) -> SimpleVocab:
    tokens = path.read_text(encoding='utf-8').splitlines()
    vocab = SimpleVocab([])
    vocab.itos = tokens
    vocab.stoi = {tok: idx for idx, tok in enumerate(tokens)}
    return vocab


def merge_vocab_files(paths):
    """Merge multiple vocab txt files, keeping specials at top and unique tokens thereafter."""
    specials = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, '<unk>']
    seen = set()
    merged = []
    for tok in specials:
        merged.append(tok)
        seen.add(tok)

    for path in paths:
        if not path.exists():
            continue
        for tok in path.read_text(encoding='utf-8').splitlines():
            if tok not in seen:
                seen.add(tok)
                merged.append(tok)

    vocab = SimpleVocab([])
    vocab.itos = merged
    vocab.stoi = {tok: idx for idx, tok in enumerate(merged)}
    return vocab


def parse_args():
    parser = argparse.ArgumentParser(description='UIT-ViCoV19QA chatbot')
    parser.add_argument('--model', default=RNN_NAME, choices=[RNN_NAME, CNN_NAME, TRANSFORMER_NAME])
    parser.add_argument('--attention', default=ATTENTION_2, choices=[ATTENTION_1, ATTENTION_2])
    parser.add_argument('--cell', default='gru', choices=['gru', 'lstm'])
    parser.add_argument('--embed_dim', type=int, default=512)
    parser.add_argument('--hidden_size', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--bidirectional', default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument('--answer_num', type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint (.pt)')
    parser.add_argument('--vocab_dir', default='checkpoints', help='Directory containing saved vocab txt files')
    parser.add_argument('--src_vocab_path', type=str, default=None, help='Override path to src vocab txt')
    parser.add_argument('--trg_vocab_path', type=str, default=None, help='Override path to trg vocab txt')
    parser.add_argument('--merge_all_vocabs', action='store_true', help='Merge all ans1-ans4 vocabs for inference')
    parser.add_argument('--use_retrieval', action='store_true', help='Enable TF-IDF retrieval fallback')
    parser.add_argument('--retrieval_top_k', type=int, default=3, help='Top-k similar Q to fetch')
    parser.add_argument('--retrieval_threshold', type=float, default=0.25, help='Similarity threshold to accept retrieved answer')
    parser.add_argument('--max_len', type=int, default=200, help='Max generation length')
    parser.add_argument('--top_k', type=int, default=20, help='Top-k sampling (0 to disable)')
    parser.add_argument('--top_p', type=float, default=0.9, help='Top-p (nucleus) sampling (0 to disable)')
    parser.add_argument('--temperature', type=float, default=0.8, help='Temperature for sampling')
    parser.add_argument('--no_repeat_ngram', type=int, default=3, help='Block repeated n-grams (0 to disable)')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    return parser.parse_args()


def build_predictor(args, device):
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / 'dataset' / f'{args.answer_num}_ans'
    vocab_dir = Path(args.vocab_dir)

    # load vocab: explicit paths override everything
    if args.src_vocab_path and args.trg_vocab_path:
        src_vocab = load_vocab(Path(args.src_vocab_path))
        trg_vocab = load_vocab(Path(args.trg_vocab_path))
    elif args.merge_all_vocabs:
        src_paths = [vocab_dir / f'src_vocab_ans{i}.txt' for i in [1, 2, 3, 4]]
        trg_paths = [vocab_dir / f'trg_vocab_ans{i}.txt' for i in [1, 2, 3, 4]]
        src_vocab = merge_vocab_files(src_paths)
        trg_vocab = merge_vocab_files(trg_paths)
    else:
        src_vocab_path = vocab_dir / f'src_vocab_ans{args.answer_num}.txt'
        trg_vocab_path = vocab_dir / f'trg_vocab_ans{args.answer_num}.txt'
        if src_vocab_path.exists() and trg_vocab_path.exists():
            src_vocab = load_vocab(src_vocab_path)
            trg_vocab = load_vocab(trg_vocab_path)
        else:
            import pandas as pd
            from train import QADataset

            train_df = pd.read_csv(data_dir / 'UIT-ViCoV19QA_train.csv', na_filter=False, delimiter='|')
            train_ds = QADataset(train_df)
            src_vocab, trg_vocab = build_vocabs(train_ds.pairs)

    # build model and load weights
    model = build_model(args, src_vocab, trg_vocab, device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, src_vocab, trg_vocab, data_dir


def predict_rnn(model, src_vocab, trg_vocab, device, tokens):
    model.eval()
    with torch.no_grad():
        tokenized_sentence = [SOS_TOKEN] + [t.lower() for t in tokens] + [EOS_TOKEN]
        numericalized = [src_vocab.stoi.get(t, src_vocab.stoi.get(UNK_TOKEN, 0)) for t in tokenized_sentence]
        src_len = torch.LongTensor([len(numericalized)])
        tensor = torch.LongTensor(numericalized).unsqueeze(1).to(device)
        outputs = model(tensor.t(), src_len, None)  # (seq_len, vocab)
        translation_tensor = torch.argmax(outputs.squeeze(1), dim=1).tolist()
        translation = [trg_vocab.itos[idx] for idx in translation_tensor]
        # drop initial SOS, stop at EOS
        cleaned = []
        for tok in translation[1:]:
            if tok == EOS_TOKEN:
                break
            cleaned.append(tok)
        return cleaned


class Retriever:
    """Simple TF-IDF retriever over train/val QA pairs."""

    def __init__(self, data_dir: Path):
        import pandas as pd

        dfs = []
        for split in ['train', 'val']:
            file_path = data_dir / f'UIT-ViCoV19QA_{split}.csv'
            if file_path.exists():
                dfs.append(pd.read_csv(file_path, delimiter='|', na_filter=False))
        if not dfs:
            self.questions = []
            self.answers = []
            self.vectorizer = None
            self.matrix = None
            return
        df = pd.concat(dfs, ignore_index=True)
        melted = df.melt(id_vars=['id', 'Question'], value_name='Answer')
        melted = melted[melted['Answer'].astype(bool)].drop(['id', 'variable'], axis=1)
        self.questions = melted['Question'].tolist()
        self.answers = melted['Answer'].tolist()
        self.vectorizer = TfidfVectorizer(lowercase=True)
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def retrieve(self, query: str, top_k: int = 3):
        if not self.questions or self.vectorizer is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = linear_kernel(q_vec, self.matrix).flatten()
        top_idx = scores.argsort()[::-1][:top_k]
        return [(self.questions[i], self.answers[i], scores[i]) for i in top_idx]


def predict_autoregressive(model, src_vocab, trg_vocab, device, tokens, max_len, top_k, top_p, temperature, no_repeat_ngram):
    """Sampling decode for CNN/Transformer using model.encoder/decoder."""
    model.eval()
    with torch.no_grad():
        tokenized = [SOS_TOKEN] + [t.lower() for t in tokens] + [EOS_TOKEN]
        numericalized = [src_vocab.stoi.get(t, src_vocab.stoi.get(UNK_TOKEN, 0)) for t in tokenized]
        src_tensor = torch.LongTensor(numericalized).unsqueeze(0).to(device)
        encoder_out = model.encoder(src_tensor)
        outputs = [trg_vocab.stoi[SOS_TOKEN]]
        max_steps = min(max_len, getattr(model.decoder, 'max_positions', max_len))
        for _ in range(max_steps - 2):
            trg_tensor = torch.LongTensor(outputs).unsqueeze(0).to(device)
            out_logits = model.decoder(trg_tensor, encoder_out, src_tokens=src_tensor)
            logits = out_logits[0, -1] / max(temperature, 1e-6)
            logits = ban_repeats(logits, outputs[1:], no_repeat_ngram)
            logits = top_k_top_p_filter(logits, top_k=top_k, top_p=top_p)
            probs = torch.softmax(logits, dim=-1)
            prediction = torch.multinomial(probs, num_samples=1).item()
            if prediction == trg_vocab.stoi[EOS_TOKEN]:
                break
            outputs.append(prediction)
        translation = [trg_vocab.itos[idx] for idx in outputs[1:]]
        return translation


def main():
    args = parse_args()
    if args.device == 'auto':
        device = torch.device(CUDA if torch.cuda.is_available() else CPU)
    else:
        device = torch.device(args.device)

    model, src_vocab, trg_vocab, data_dir = build_predictor(args, device)
    retriever = Retriever(data_dir) if args.use_retrieval else None

    print('Chatbot ready. Type your question (or "quit").')
    while True:
        try:
            user_input = input('You: ').strip()
        except EOFError:
            break
        if not user_input or user_input.lower() in {'quit', 'exit'}:
            break
        tokens = tokenize(user_input)

        if retriever is not None:
            retrieved = retriever.retrieve(user_input, top_k=args.retrieval_top_k)
            if retrieved:
                best_q, best_a, best_score = retrieved[0]
                if best_score >= args.retrieval_threshold:
                    print(f'Bot (retrieved | score={best_score:.3f}):', best_a)
                    continue

        if args.model == RNN_NAME:
            pred = predict_rnn(model, src_vocab, trg_vocab, device, tokens)
        else:
            pred = predict_autoregressive(
                model,
                src_vocab,
                trg_vocab,
                device,
                tokens,
                max_len=args.max_len,
                top_k=args.top_k,
                top_p=args.top_p,
                temperature=args.temperature,
                no_repeat_ngram=args.no_repeat_ngram,
            )
        print('Bot:', ' '.join(pred))


if __name__ == '__main__':
    main()
