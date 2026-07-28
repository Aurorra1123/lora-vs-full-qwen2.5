"""Tokenise the OASST1 chat JSONL with assistant-only loss masking.

We supervise only assistant-content tokens (system/user turns and the
"<|im_start|>assistant\\n" header are masked to -100).  Tokenisation is
sequence-length independent and cached to disk, so the config sweep reuses it.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def encode_with_mask(tok, messages):
    """Return (input_ids, labels) with assistant-only supervision.

    We build the sequence turn by turn.  For an assistant turn, the tokens of
    the "<|im_start|>assistant\\n" header (obtained via add_generation_prompt)
    are masked; the assistant content and trailing <|im_end|> are supervised.
    """
    input_ids, labels = [], []
    prev = []
    for i, msg in enumerate(messages):
        cur = tok.apply_chat_template(messages[: i + 1], tokenize=True,
                                      return_dict=False,
                                      add_generation_prompt=False)
        delta = cur[len(prev):]
        if msg["role"] == "assistant":
            header = tok.apply_chat_template(messages[:i], tokenize=True,
                                             return_dict=False,
                                             add_generation_prompt=True)
            header_len = max(0, len(header) - len(prev))
            header_len = min(header_len, len(delta))
            input_ids += delta
            labels += [-100] * header_len + delta[header_len:]
        else:
            input_ids += delta
            labels += [-100] * len(delta)
        prev = cur
    return input_ids, labels


def load_or_build(tok, jsonl_path, cache_path):
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=False)
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            ex = json.loads(line)
            ids, labels = encode_with_mask(tok, ex["messages"])
            if sum(1 for x in labels if x != -100) == 0:
                continue  # no supervised tokens -> skip
            rows.append({"input_ids": ids, "labels": labels})
    torch.save(rows, cache_path)
    return rows


class Collator:
    """Pad/truncate every example to a FIXED seq_len so activation memory and
    throughput cleanly reflect the sequence-length knob."""

    def __init__(self, pad_id, seq_len):
        self.pad_id = pad_id
        self.seq_len = seq_len

    def __call__(self, batch):
        L = self.seq_len
        input_ids, attn, labels = [], [], []
        for ex in batch:
            ids = ex["input_ids"][:L]
            lab = ex["labels"][:L]
            n = len(ids)
            pad = L - n
            input_ids.append(ids + [self.pad_id] * pad)
            attn.append([1] * n + [0] * pad)
            labels.append(lab + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
