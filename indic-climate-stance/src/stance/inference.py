"""Inference for the Indic climate stance ensemble (Hindi / Bengali).

Mirrors the training code in the notebook exactly:
  * same `clean` preprocessing
  * XLM-R / MuRIL read  [CLAIM] [SEP] [comment]
  * mDeBERTa NLI reads  [comment] [SEP] [CLAIM]   (premise, hypothesis) and its
    output columns (entail, neutral, contra) are permuted to (Favour, Against, None)
  * final probabilities are a (weighted) soft vote over the members
"""
import json
import os
import re
import unicodedata

import emoji
import numpy as np

CLAIM = "Climate change and global warming is a serious concern."
LABELS = ["Favour", "Against", "None"]
NLI_PERM = np.array([0, 2, 1])  # NLI order <-> our order; self inverse


def clean(text) -> str:
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"https?://\S+|www\.\S+", " <URL> ", t)
    t = re.sub(r"@\w+", " <USER> ", t)
    t = emoji.demojize(t, delimiters=(" ", " "))
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def load_model(source: str, token: str | None = None) -> str:
    """Return a local directory for `source` (local path or Hugging Face repo id)."""
    if os.path.isdir(source):
        return source
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=source, token=token or os.environ.get("HF_TOKEN"))


class StanceEnsemble:
    """Soft vote ensemble.

    sequential=True  load one member at a time, predict, free it again. Peak RAM is about one model
                     (fits a 2 GB Render instance) but every call re-reads the weights from disk.
    sequential=False keep all members in memory (fast, needs about 4 GB for the three base models).
    dtype "fp32" (default) or "bf16" (halves RAM, slightly slower on CPUs without bf16 support).
    Defaults come from env STANCE_SEQUENTIAL (0/1) and STANCE_DTYPE.
    """

    def __init__(self, source: str, device: str | None = None, max_len: int = 128, batch_size: int = 32,
                 sequential: bool | None = None, dtype: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len, self.batch_size = max_len, batch_size
        self.sequential = (os.environ.get("STANCE_SEQUENTIAL", "0") == "1") if sequential is None else sequential
        self.dtype = torch.bfloat16 if (dtype or os.environ.get("STANCE_DTYPE", "fp32")).lower() in ("bf16", "bfloat16") else torch.float32
        root = load_model(source)
        cfg = json.load(open(os.path.join(root, "ensemble.json")))
        n = len(cfg["members"])
        self.weights = np.array(cfg.get("weights") or [1 / n] * n, dtype=float)
        self.weights = self.weights / self.weights.sum()
        self.members = []   # (member config, folder, tokenizer, model or None)
        for m in cfg["members"]:
            path = os.path.join(root, m["dir"])
            tok, model = self._load(m, path)
            self.members.append((m, path, tok, None if self.sequential else model))
            if self.sequential:
                del model

    def _load(self, m, path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path, use_fast=not m.get("slow_tok", False))
        model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=self.dtype).to(self.device).eval()
        return tok, model

    @property
    def names(self):
        return [m["dir"] for m, *_ in self.members]

    def _encode(self, tok, texts, nli):
        claims = [CLAIM] * len(texts)
        kw = dict(truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        return tok(texts, claims, **kw) if nli else tok(claims, texts, **kw)

    def _run(self, m, tok, model, texts):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self._encode(tok, texts[i:i + self.batch_size], m.get("nli", False))
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out.append(self.torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
        p = np.concatenate(out) if out else np.zeros((0, 3))
        return p[:, NLI_PERM] if m.get("nli", False) else p

    def predict_proba(self, texts, return_members: bool = False):
        import gc

        texts = [clean(t) for t in texts]
        per_member = []
        for m, path, tok, model in self.members:
            if model is None:                      # sequential mode: load, use, free
                tok, model = self._load(m, path)
                per_member.append(self._run(m, tok, model, texts))
                del model; gc.collect()
            else:
                per_member.append(self._run(m, tok, model, texts))
        probs = sum(w * p for w, p in zip(self.weights, per_member))
        return (probs, per_member) if return_members else probs

    def predict(self, texts):
        return [LABELS[i] for i in self.predict_proba(texts).argmax(1)]


class MockEnsemble:
    """Keyword based stand-in used only for wiring tests (STANCE_MOCK=1). Not a real model."""
    names = ["mock"]

    def predict_proba(self, texts, return_members=False):
        rows = []
        for t in texts:
            t = str(t).lower()
            if re.search(r"scam|hoax|propaganda|झूठ|প্রোপাগ্যান্ডা|মিথ্যা|ভাঁওতা|sob mithya", t): rows.append([.1, .8, .1])
            elif re.search(r"climate|warming|जलवायु|বিশ্ব উষ্ণায়ন|জলবায়ু", t): rows.append([.8, .1, .1])
            else: rows.append([.1, .1, .8])
        p = np.array(rows, dtype=float).reshape(-1, 3)
        return (p, [p]) if return_members else p

    def predict(self, texts):
        return [LABELS[i] for i in self.predict_proba(texts).argmax(1)]
