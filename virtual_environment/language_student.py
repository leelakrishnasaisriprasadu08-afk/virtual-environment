"""Lightweight from-scratch word-level student model for NPC distillation traces.

Reads provenance-tagged JSONL exported by SharedWeightNPCHub and trains a small
PyTorch GRU with dense next-token cross-entropy loss — fast enough to run and
verify end-to-end on CPU in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SEP = "<sep>"
UNK = "<unk>"


def tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for small grounded vocabularies."""
    cleaned = text.lower()
    for ch in ("?", ".", ",", "!", ":", ";"):
        cleaned = cleaned.replace(ch, f" {ch} ")
    return [tok for tok in cleaned.split() if tok]


class SimpleVocab:
    """Word-level vocabulary built purely from training traces."""

    def __init__(self, tokens: list[str] | None = None) -> None:
        base = [PAD, BOS, EOS, SEP, UNK]
        unique = sorted(set(tokens or []))
        self.itos: list[str] = base + [t for t in unique if t not in base]
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        unk_id = self.stoi[UNK]
        return [self.stoi.get(t, unk_id) for t in tokens]

    def decode(self, ids: list[int]) -> str:
        stop = {self.stoi[EOS], self.stoi[PAD]}
        words = []
        for idx in ids:
            if idx in stop:
                break
            tok = self.itos[idx]
            if tok not in (BOS, SEP):
                words.append(tok)
        return " ".join(words)


class TinyDialogueStudent(nn.Module):
    """Small randomly initialized causal Transformer LM (no pretrained weights)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del hidden
        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            x = x[:, -self.max_seq_len :]
            seq_len = self.max_seq_len
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        h = self.embed(x) + self.pos_embed(positions)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device),
            diagonal=1,
        )
        pad_mask = x.eq(0)
        out = self.transformer(
            h,
            mask=causal_mask,
            src_key_padding_mask=pad_mask,
        )
        return self.head(self.norm(out)), None


@dataclass(frozen=True)
class DistillationTrainReport:
    vocab_size: int
    num_train_records: int
    initial_loss: float
    final_loss: float
    num_params: int


def load_distillation_pairs(jsonl_path: str | Path) -> list[tuple[str, str]]:
    """Loads (fact + prompt, response) pairs from a SharedWeightNPCHub JSONL file."""
    pairs: list[tuple[str, str]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            fact = record.get("world_verified_fact") or ""
            prompt = record.get("prompt") or ""
            response = record.get("response") or ""
            source = f"{fact} {prompt}".strip() if fact else prompt.strip()
            if source and response.strip():
                pairs.append((source, response.strip()))
    return pairs


def _build_sequence(vocab: SimpleVocab, source: str, response: str) -> tuple[list[int], int]:
    src_tokens = tokenize(source)
    rsp_tokens = tokenize(response)
    seq = [BOS] + src_tokens + [SEP] + rsp_tokens + [EOS]
    response_start = 1 + len(src_tokens) + 1  # index of first response token
    return vocab.encode(seq), response_start


def train_student_from_jsonl(
    jsonl_path: str | Path,
    epochs: int = 25,
    learning_rate: float = 1e-2,
    seed: int = 7,
) -> tuple[TinyDialogueStudent, SimpleVocab, DistillationTrainReport]:
    """Trains a tiny from-scratch GRU student via dense next-token cross-entropy."""
    pairs = load_distillation_pairs(jsonl_path)
    if not pairs:
        raise ValueError(f"No valid training pairs found in {jsonl_path}.")

    all_tokens: list[str] = []
    for src, rsp in pairs:
        all_tokens.extend(tokenize(src))
        all_tokens.extend(tokenize(rsp))
    vocab = SimpleVocab(all_tokens)

    encoded = [_build_sequence(vocab, src, rsp) for src, rsp in pairs]
    max_len = max(len(seq) for seq, _ in encoded)

    pad_id = vocab.stoi[PAD]
    inputs = torch.full((len(encoded), max_len - 1), pad_id, dtype=torch.long)
    targets = torch.full((len(encoded), max_len - 1), -100, dtype=torch.long)
    for i, (seq, rsp_start) in enumerate(encoded):
        inputs[i, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        # Supervise only the teacher response tokens (plus EOS)
        for pos in range(rsp_start - 1, len(seq) - 1):
            targets[i, pos] = seq[pos + 1]

    torch.manual_seed(seed)
    model = TinyDialogueStudent(vocab_size=len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    initial_loss = 0.0
    final_loss = 0.0
    for ep in range(epochs):
        logits, _ = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, len(vocab)),
            targets.reshape(-1),
            ignore_index=-100,
        )
        if ep == 0:
            initial_loss = float(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    report = DistillationTrainReport(
        vocab_size=len(vocab),
        num_train_records=len(pairs),
        initial_loss=initial_loss,
        final_loss=final_loss,
        num_params=sum(p.numel() for p in model.parameters()),
    )
    return model, vocab, report


@torch.no_grad()
def generate_student_reply(
    model: TinyDialogueStudent,
    vocab: SimpleVocab,
    world_verified_fact: str,
    prompt: str,
    max_new_tokens: int = 16,
) -> str:
    """Greedily decodes a response from the trained causal Transformer student."""
    model.eval()
    source = f"{world_verified_fact} {prompt}".strip()
    ids = vocab.encode([BOS] + tokenize(source) + [SEP])
    out_ids: list[int] = []
    eos_id = vocab.stoi[EOS]
    for _ in range(max_new_tokens):
        inp = torch.tensor([ids], dtype=torch.long)
        logits, _ = model(inp)
        next_id = int(logits[0, -1].argmax().item())
        if next_id == eos_id:
            break
        out_ids.append(next_id)
        ids.append(next_id)
    return vocab.decode(out_ids)
