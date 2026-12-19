"""
Exact Mistral Tekken v15 tokenizer & NemoChonk chat template wrapper.
Matches llama.cpp's Tekken tokenizer and mistralai-NemoChonk.jinja 1-to-1.
"""
from __future__ import annotations
import os

import base64
import json
from pathlib import Path
from typing import Sequence

import tiktoken


class NemoChonkTokenizer:
    def __init__(self, tekken_path: str | Path):
        self.tekken_path = Path(tekken_path)
        if self.tekken_path.is_dir():
            self.tekken_path = self.tekken_path / "tekken.json"
        data = json.loads(self.tekken_path.read_text(encoding="utf-8"))
        cfg = data["config"]
        self.vocab_size = int(cfg["default_vocab_size"])
        self.n_special = int(cfg["default_num_special_tokens"])
        self.pat_str = cfg["pattern"]

        # Build special tokens map (ranks 0..n_special-1)
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for st in data.get("special_tokens", []):
            r = int(st["rank"])
            s = str(st["token_str"])
            self.special_to_id[s] = r
            self.id_to_special[r] = s
        for r in range(self.n_special):
            if r not in self.id_to_special:
                s = f"<SPECIAL_{r}>"
                self.special_to_id[s] = r
                self.id_to_special[r] = s

        # Build BPE mergeable_ranks shifted by n_special (Tekken inner ranks 0..V-1000-1 -> IDs 1000..V-1)
        max_inner = self.vocab_size - self.n_special
        mergeable_ranks: dict[bytes, int] = {}
        self._id_to_bytes: dict[int, bytes] = {}
        for entry in data["vocab"]:
            r = int(entry["rank"])
            if r >= max_inner:
                continue
            b = base64.b64decode(entry["token_bytes"])
            mergeable_ranks[b] = r
            self._id_to_bytes[r + self.n_special] = b

        self._enc = tiktoken.Encoding(
            name="nemochonk_tekken_v15",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )

        # Standard special IDs
        self.unk_token_id = self.special_to_id["<unk>"]          # 0
        self.bos_token_id = self.special_to_id["<s>"]            # 1
        self.eos_token_id = self.special_to_id["</s>"]           # 2
        self.inst_open_id = self.special_to_id["[INST]"]         # 3
        self.inst_close_id = self.special_to_id["[/INST]"]       # 4
        self.pad_token_id = self.special_to_id["<pad>"]          # 11
        self.sys_open_id = self.special_to_id["[SYSTEM_PROMPT]"] # 17
        self.sys_close_id = self.special_to_id["[/SYSTEM_PROMPT]"] # 18
        self.think_open_id = self.special_to_id["[THINK]"]       # 34
        self.think_close_id = self.special_to_id["[/THINK]"]     # 35
        self.settings_open_id = self.special_to_id["[MODEL_SETTINGS]"]   # 36
        self.settings_close_id = self.special_to_id["[/MODEL_SETTINGS]"] # 37

        # Sort special strings longest-first for greedy splitting when special_tokens=True
        self._special_sorted = sorted(
            [(s, idx) for s, idx in self.special_to_id.items() if not s.startswith("<SPECIAL_")],
            key=lambda x: -len(x[0]),
        )

    def encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        return [r + self.n_special for r in self._enc.encode(text, disallowed_special=())]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        if not text:
            return out
        # Split on recognized special tokens
        i = 0
        n = len(text)
        buf_start = 0
        while i < n:
            matched = None
            if text[i] in ("[", "<"):
                for s, sid in self._special_sorted:
                    if text.startswith(s, i):
                        matched = (s, sid)
                        break
            if matched is not None:
                if i > buf_start:
                    out.extend(self.encode_plain(text[buf_start:i]))
                out.append(matched[1])
                i += len(matched[0])
                buf_start = i
            else:
                i += 1
        if buf_start < n:
            out.extend(self.encode_plain(text[buf_start:n]))
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        chunks: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tid = int(tid)
            if tid < self.n_special:
                if byte_buf:
                    chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    chunks.append(self.id_to_special.get(tid, f"<SPECIAL_{tid}>"))
            else:
                byte_buf.extend(self._id_to_bytes.get(tid, b""))
        if byte_buf:
            chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def format_chat_tokens(
        self,
        messages: Sequence[dict],
        reasoning_effort: str = "high",
        add_generation_prompt: bool = False,
    ) -> list[int]:
        """Exact mirror of llama.cpp models/templates/mistralai-NemoChonk.jinja."""
        ids: list[int] = [self.bos_token_id]
        first_user = True
        for idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            if role == "system":
                ids.append(self.sys_open_id)
                ids.extend(self.encode_plain(content))
                ids.append(self.sys_close_id)
            elif role == "user":
                if first_user:
                    first_user = False
                    ids.append(self.settings_open_id)
                    ids.extend(self.encode_plain(json.dumps({"reasoning_effort": reasoning_effort})))
                    ids.append(self.settings_close_id)
                ids.append(self.inst_open_id)
                ids.extend(self.encode_plain(content))
                ids.append(self.inst_close_id)
            elif role == "assistant":
                if reasoning:
                    ids.append(self.think_open_id)
                    ids.extend(self.encode_plain(reasoning))
                    ids.append(self.think_close_id)
                if content:
                    ids.extend(self.encode_plain(content))
                if not msg.get("prefix", False):
                    ids.append(self.eos_token_id)
            else:
                raise ValueError(f"Unsupported role: {role}")
        if add_generation_prompt:
            ids.append(self.think_open_id)
        return ids
