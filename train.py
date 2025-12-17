import argparse
import random
import time
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from underthesea import word_tokenize

from utils.constants import PAD_TOKEN, EOS_TOKEN, SOS_TOKEN


QUESTION = 'question'
RNN_NAME = 'rnn'
CNN_NAME = 'cnn'
TRANSFORMER_NAME = 'transformer'

ATTENTION_1 = 'bahdanau'
ATTENTION_2 = 'luong'

CUDA = 'cuda'
CPU = 'cpu'


# -----------------
# Utils
# -----------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='UIT-ViCoV19QA training script')
    parser.add_argument('--model', default=RNN_NAME, choices=[RNN_NAME, CNN_NAME, TRANSFORMER_NAME], help='Model type')
    parser.add_argument('--attention', default=ATTENTION_2, choices=[ATTENTION_1, ATTENTION_2], help='Attention for RNN models')
    parser.add_argument('--cell', default='gru', choices=['gru', 'lstm'], help='RNN cell type')
    parser.add_argument('--embed_dim', type=int, default=512, help='Embedding dimension (RNN only)')
    parser.add_argument('--hidden_size', type=int, default=512, help='Hidden size (RNN only)')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of RNN layers (RNN only)')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate (RNN only)')
    parser.add_argument('--bidirectional', default=True, action=argparse.BooleanOptionalAction, help='Use bidirectional RNN (default: True)')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--answer_num', type=int, default=1, choices=[1, 2, 3, 4], help='Answer set to use')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to store checkpoints')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'], help='Force device (default: auto)')
    parser.add_argument('--teacher_ratio', type=float, default=1.0, help='Teacher forcing ratio (0-1)')
    parser.add_argument('--use_all_data', action='store_true', help='Use train+val+test as training data')
    parser.add_argument('--val_fraction', type=float, default=0.05, help='Fraction for validation when use_all_data is set')
    return parser.parse_args()


# -----------------
# Vocabulary & Dataset
# -----------------
UNK_TOKEN = '<unk>'


class SimpleVocab:
    """Minimal vocab helper with stoi/itos compatible with existing models."""

    def __init__(self, token_lists, min_freq: int = 1):
        counter = Counter()
        for toks in token_lists:
            counter.update(toks)

        specials = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
        self.itos = list(specials)
        for tok, freq in counter.items():
            if freq >= min_freq and tok not in specials:
                self.itos.append(tok)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)


def tokenize(text: str):
    return word_tokenize(text.lower())


class QADataset(Dataset):
    def __init__(self, df):
        # melt to long, drop empty answers
        tmp = df.melt(id_vars=['id', 'Question'], value_name='Answer')
        tmp = tmp[tmp['Answer'].astype(bool)].drop(['id', 'variable'], axis=1)
        self.pairs = [(tokenize(q), tokenize(a)) for q, a in tmp.values]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def build_vocabs(train_pairs):
    src_tokens = [q for q, _ in train_pairs]
    trg_tokens = [a for _, a in train_pairs]
    src_vocab = SimpleVocab(src_tokens)
    trg_vocab = SimpleVocab(trg_tokens)
    return src_vocab, trg_vocab


def save_vocab(vocab: SimpleVocab, path: Path):
    path.write_text('\n'.join(vocab.itos), encoding='utf-8')


def numericalize(tokens, vocab):
    unk_idx = vocab.stoi.get(UNK_TOKEN, 0)
    return [vocab.stoi.get(tok, unk_idx) for tok in tokens]


def collate_fn(batch, src_vocab, trg_vocab):
    # batch: list of (src_tokens, trg_tokens)
    batch = sorted(batch, key=lambda x: len(x[0]), reverse=True)  # ensure lengths desc for pack_padded_sequence
    src_seqs = []
    trg_seqs = []
    src_lengths = []

    for src_tokens, trg_tokens in batch:
        src_seq = [SOS_TOKEN] + src_tokens + [EOS_TOKEN]
        trg_seq = [SOS_TOKEN] + trg_tokens + [EOS_TOKEN]
        src_lengths.append(len(src_seq))
        src_seqs.append(numericalize(src_seq, src_vocab))
        trg_seqs.append(numericalize(trg_seq, trg_vocab))

    src_max = max(src_lengths)
    trg_max = max(len(t) for t in trg_seqs)
    pad_src = src_vocab.stoi[PAD_TOKEN]
    pad_trg = trg_vocab.stoi[PAD_TOKEN]

    src_tensor = torch.full((len(batch), src_max), pad_src, dtype=torch.long)
    trg_tensor = torch.full((len(batch), trg_max), pad_trg, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_seqs, trg_seqs)):
        src_tensor[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        trg_tensor[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    src_lengths = torch.tensor(src_lengths, dtype=torch.long)
    return src_tensor, src_lengths, trg_tensor


# -----------------
# Training helpers
# -----------------
class Evaluator(object):
    def __init__(self, criterion, device):
        self.criterion = criterion
        self.device = device

    def evaluate(self, model, iterator, teacher_ratio: float):
        model.eval()
        epoch_loss = 0.0
        with torch.no_grad():
            if iterator is None:
                return float('nan')
            for src, src_len, trg in iterator:
                src = src.to(self.device)
                trg = trg.to(self.device)
                # keep lengths on cpu for pack_padded_sequence
                input_trg = trg if model.name == RNN_NAME else trg[:, :-1]
                output = model(src, src_len, input_trg, teacher_ratio)
                trg_loss_target = trg.t() if model.name == RNN_NAME else trg[:, 1:]
                output = output.contiguous().view(-1, output.shape[-1])
                trg_loss_target = trg_loss_target.contiguous().view(-1)
                loss = self.criterion(output, trg_loss_target)
                epoch_loss += loss.item()
        return epoch_loss / len(iterator)


class Trainer(object):
    def __init__(self, optimizer, criterion, batch_size, device, collate):
        self.optimizer = optimizer
        self.criterion = criterion
        self.batch_size = batch_size
        self.device = device
        self.collate = collate
        self.evaluator = Evaluator(criterion, device)

    def _epoch_time(self, start_time, end_time):
        elapsed_time = end_time - start_time
        return int(elapsed_time / 60), int(elapsed_time - (int(elapsed_time / 60) * 60))

    def _train_batch(self, model, iterator, teacher_ratio, clip):
        model.train()
        epoch_loss = 0.0
        for src, src_len, trg in tqdm(iterator, desc='train', leave=False):
            src = src.to(self.device)
            trg = trg.to(self.device)
            self.optimizer.zero_grad()
            input_trg = trg if model.name == RNN_NAME else trg[:, :-1]
            output = model(src, src_len, input_trg, teacher_ratio)
            trg_loss_target = trg.t() if model.name == RNN_NAME else trg[:, 1:]
            output = output.contiguous().view(-1, output.shape[-1])
            trg_loss_target = trg_loss_target.contiguous().view(-1)
            loss = self.criterion(output, trg_loss_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            self.optimizer.step()
            epoch_loss += loss.item()
        return epoch_loss / len(iterator)

    def train(self, model, train_ds, valid_ds, save_dir: Path, num_epochs: int, teacher_ratio: float, clip: float = 1.0):
        save_dir.mkdir(parents=True, exist_ok=True)
        best_valid = float('inf')
        train_it = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, collate_fn=self.collate)
        valid_it = None if valid_ds is None or len(valid_ds) == 0 else DataLoader(valid_ds, batch_size=self.batch_size, shuffle=False, collate_fn=self.collate)
        train_losses = []
        val_losses = []

        for epoch in range(num_epochs):
            start = time.time()
            train_loss = self._train_batch(model, train_it, teacher_ratio, clip)
            valid_loss = self.evaluator.evaluate(model, valid_it, teacher_ratio) if valid_it is not None else float('nan')
            train_losses.append(train_loss)
            val_losses.append(valid_loss)
            mins, secs = self._epoch_time(start, time.time())
            print(f'Epoch {epoch + 1:02d} | Time {mins}m {secs}s | Train {train_loss:.3f} | Val {valid_loss:.3f}')
            name_tmp = model.name + '_' + model.decoder.__class__.__name__ if model.name == RNN_NAME else model.name
            if valid_it is None:
                # no validation: save every epoch, track best on train
                if train_loss < best_valid:
                    best_valid = train_loss
                    torch.save(model.state_dict(), save_dir / f'{name_tmp}.pt')
            else:
                if valid_loss < best_valid:
                    best_valid = valid_loss
                    torch.save(model.state_dict(), save_dir / f'{name_tmp}.pt')
        return train_losses, val_losses


# -----------------
# Model builder
# -----------------
def build_model(args, src_vocab, trg_vocab, device):
    if args.model == RNN_NAME and args.attention == ATTENTION_1:
        from models.rnn1 import Encoder, Decoder
        encoder = Encoder(
            src_vocab,
            device,
            embed_dim=args.embed_dim,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            bidirectional=args.bidirectional,
            cell_name=args.cell,
        )
        decoder = Decoder(
            trg_vocab,
            device,
            embed_dim=args.embed_dim,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            cell_name=args.cell,
        )
    elif args.model == RNN_NAME and args.attention == ATTENTION_2:
        from models.rnn2 import Encoder, Decoder
        encoder = Encoder(
            src_vocab,
            device,
            args.cell,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            bidirectional=args.bidirectional,
            dropout=args.dropout,
        )
        decoder = Decoder(
            trg_vocab,
            device,
            args.cell,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    elif args.model == CNN_NAME:
        from models.cnn import Encoder, Decoder
        encoder = Encoder(src_vocab, device)
        decoder = Decoder(trg_vocab, device)
    elif args.model == TRANSFORMER_NAME:
        from models.transformer import Encoder, Decoder
        encoder = Encoder(src_vocab, device)
        decoder = Decoder(trg_vocab, device)
    else:
        raise ValueError('Unsupported model')

    from models.seq2seq import Seq2Seq
    return Seq2Seq(encoder, decoder, args.model).to(device)


# -----------------
# Main
# -----------------
def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / 'dataset' / f'{args.answer_num}_ans'
    ckpt_dir = (base_dir / args.checkpoint_dir).resolve()

    set_seed(42)

    if args.device == 'auto':
        device = torch.device(CUDA if torch.cuda.is_available() else CPU)
    else:
        device = torch.device(args.device)

    train_df = pd.read_csv(data_dir / 'UIT-ViCoV19QA_train.csv', na_filter=False, delimiter='|')
    val_df = pd.read_csv(data_dir / 'UIT-ViCoV19QA_val.csv', na_filter=False, delimiter='|')
    test_df = pd.read_csv(data_dir / 'UIT-ViCoV19QA_test.csv', na_filter=False, delimiter='|')

    if args.use_all_data:
        all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        if args.val_fraction > 0:
            val_df = all_df.sample(frac=args.val_fraction, random_state=42)
            train_df = all_df.drop(val_df.index)
        else:
            train_df = all_df
            val_df = pd.DataFrame(columns=train_df.columns)

    train_ds = QADataset(train_df)
    val_ds = QADataset(val_df) if len(val_df) > 0 else None

    src_vocab, trg_vocab = build_vocabs(train_ds.pairs)

    print('--------------------------------')
    print(f'Train samples: {len(train_ds)}')
    print(f'Val samples:   {len(val_ds) if val_ds is not None else 0}')
    print(f'Unique src tokens: {len(src_vocab)}')
    print(f'Unique trg tokens: {len(trg_vocab)}')
    print('--------------------------------')

    # persist vocab for inference/chatbot reuse
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_vocab(src_vocab, ckpt_dir / f'src_vocab_ans{args.answer_num}.txt')
    save_vocab(trg_vocab, ckpt_dir / f'trg_vocab_ans{args.answer_num}.txt')

    model = build_model(args, src_vocab, trg_vocab, device)

    if args.model == TRANSFORMER_NAME:
        from models.transformer import NoamOpt
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        optimizer = NoamOpt(torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001)

    criterion = nn.CrossEntropyLoss(ignore_index=trg_vocab.stoi[PAD_TOKEN])

    collate = lambda batch: collate_fn(batch, src_vocab, trg_vocab)
    trainer = Trainer(optimizer, criterion, args.batch_size, device, collate)
    trainer.train(model, train_ds, val_ds, ckpt_dir, args.epochs, args.teacher_ratio, clip=1.0)


if __name__ == '__main__':
    main()
