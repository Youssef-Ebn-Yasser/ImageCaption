"""Lightweight word tokenizer with vocabulary serialization."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_and_tokenize(text: str) -> List[str]:
    """Lowercase and extract alphanumeric word tokens."""
    return _TOKEN_RE.findall(text.lower())


class CaptionTokenizer:
    def __init__(self, stoi: Dict[str, int] | None = None, max_len: int = 30):
        self.max_len = max_len
        if stoi is None:
            stoi = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.stoi: Dict[str, int] = dict(stoi)
        self.itos: Dict[int, str] = {idx: tok for tok, idx in self.stoi.items()}

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def fit(
        cls,
        captions: Sequence[str],
        min_freq: int = 2,
        max_len: int = 30,
    ) -> "CaptionTokenizer":
        counter: Counter = Counter()
        for cap in captions:
            counter.update(clean_and_tokenize(cap))

        stoi = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        for word, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq >= min_freq and word not in stoi:
                stoi[word] = len(stoi)
        return cls(stoi=stoi, max_len=max_len)

    def encode(self, caption: str, add_special_tokens: bool = True, pad: bool = True) -> List[int]:
        words = clean_and_tokenize(caption)
        max_words = self.max_len - 2 if add_special_tokens else self.max_len
        words = words[:max_words]
        ids = [self.stoi.get(w, self.unk_id) for w in words]
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        if pad and len(ids) < self.max_len:
            ids = ids + [self.pad_id] * (self.max_len - len(ids))
        return ids[: self.max_len]

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        words: List[str] = []
        for tid in token_ids:
            idx = int(tid)
            if idx == self.eos_id and skip_special:
                break
            if skip_special and idx in (self.pad_id, self.bos_id):
                continue
            words.append(self.itos.get(idx, UNK_TOKEN))
        return " ".join(words)

    def decode_tokens(self, token_ids: Sequence[int]) -> List[str]:
        words: List[str] = []
        for tid in token_ids:
            idx = int(tid)
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            words.append(self.itos.get(idx, UNK_TOKEN))
        return words

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump({"max_len": self.max_len, "stoi": self.stoi}, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "CaptionTokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(stoi=data["stoi"], max_len=data["max_len"])
