# === Chunking & Inference Utilities ===

import re
import pandas as pd

RAW_COLS = ["start", "end", "label", "score", "text"]


def _is_abbrev_dot(segment: str, dot_idx: int) -> bool:
    """Heuristic to detect abbreviation/initial/URL dots that should not be used as cut points."""
    if dot_idx <= 0 or dot_idx >= len(segment):
        return True

    j = dot_idx - 1
    while j >= 0 and segment[j].isspace():
        j -= 1
    end = j
    while j >= 0 and (segment[j].isalnum() or segment[j] in "-_/"):
        j -= 1
    tok = segment[j + 1 : end + 1]

    if 1 <= len(tok) <= 3:
        k = dot_idx + 1
        while k < len(segment) and segment[k].isspace():
            k += 1
        if k < len(segment) and segment[k].isupper():
            return True

    left = segment[max(0, dot_idx - 6) : dot_idx + 1]
    if re.search(r"([A-Z]\.\s*){1,}$", left):
        return True

    left2 = segment[max(0, dot_idx - 20) : dot_idx + 1].lower()
    if re.search(r"(www\.[\w\-]+\.|[\w\-]+\.(com|co|id|net|org))$", left2):
        return True

    return False


def _candidate_boundaries(segment: str):
    """Return candidate boundary indices within a local segment."""
    cands = []

    for m in re.finditer(r"\n\s*\n", segment):
        idx = m.start() - 1
        if idx >= 0:
            cands.append(idx)

    for ch in ["!", "?", ".", ";", ":"]:
        for m in re.finditer(re.escape(ch), segment):
            cands.append(m.start())

    return sorted(set(cands))


def _best_cut_end(text: str, start: int, max_tokens: int, tokenizer):
    """Find the last boundary within token limit starting from `start` (global index)."""
    if start >= len(text):
        return None

    approx_chars = max(4000, max_tokens * 10)
    seg = text[start : start + approx_chars]
    if not seg:
        return None

    best = None
    for idx in _candidate_boundaries(seg):
        if seg[idx] == "." and _is_abbrev_dot(seg, idx):
            continue
        cand = seg[: idx + 1]
        if len(tokenizer(cand, add_special_tokens=False)["input_ids"]) <= max_tokens:
            best = idx

    return (start + best) if best is not None else None


def _hard_cut_end(text: str, start: int, max_tokens: int, tokenizer):
    """Fallback cut using approximate length, shrinking until token limit is met."""
    if start >= len(text):
        return None

    guess = max(200, max_tokens * 10)
    end = min(len(text), start + guess)
    if end <= start:
        return None

    while end > start:
        cand = text[start:end]
        if len(tokenizer(cand, add_special_tokens=False)["input_ids"]) <= max_tokens:
            return end - 1
        end = start + max(1, int((end - start) * 0.85))

    return None


def infer_by_boundary_chunking(text: str, pipe, tokenizer, max_tokens: int = None):
    """Run inference by cutting text at safe boundaries under the token limit."""
    if max_tokens is None:
        mpe = getattr(pipe.model.config, "max_position_embeddings", None)
        max_tokens = (mpe - 2) if isinstance(mpe, int) and mpe > 10 else 510

    all_ents = []
    start = 0
    n = len(text)

    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        cut_end = _best_cut_end(text, start, max_tokens, tokenizer)
        if cut_end is None or cut_end < start:
            cut_end = _hard_cut_end(text, start, max_tokens, tokenizer)

        if cut_end is None or cut_end < start:
            cut_end = min(n - 1, start)

        chunk = text[start : cut_end + 1]
        ents = pipe(chunk)

        for e in ents or []:
            if "start" in e and "end" in e:
                e2 = dict(e)
                e2["start"] = int(e["start"] + start)
                e2["end"] = int(e["end"] + start)
                all_ents.append(e2)

        start = cut_end + 1

    return all_ents


def format_raw_entities_to_df(text: str, ents) -> pd.DataFrame:
    """Convert raw pipeline outputs to a normalized DataFrame schema."""
    df = pd.DataFrame(ents or [])
    if df.empty:
        return pd.DataFrame(columns=RAW_COLS)

    if "entity_group" not in df.columns and "entity" in df.columns:
        df["entity_group"] = df["entity"].astype(str).str.replace(r"^[BI]-", "", regex=True)

    if "entity_group" not in df.columns:
        raise ValueError(f"Missing label field in outputs: {list(df.columns)}")

    df["label"] = df["entity_group"].astype(str).str.upper()
    df["score"] = pd.to_numeric(df.get("score", 0.0), errors="coerce").fillna(0.0)
    df["start"] = pd.to_numeric(df.get("start"), errors="coerce")
    df["end"] = pd.to_numeric(df.get("end"), errors="coerce")

    df = df.dropna(subset=["start", "end"]).copy()
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)

    n = len(text)
    df["text"] = [
        text[s:e] if (0 <= s < e <= n) else ""
        for s, e in zip(df["start"], df["end"])
    ]

    return df[RAW_COLS].sort_values(["start", "end", "label"]).reset_index(drop=True)


# --- Main inference function ---
def infer_auto_df(text: str, pipe, tokenizer, token_threshold: int = 510, max_tokens: int = None):
    """Select inference strategy based on token length and return normalized raw entities."""
    text = text or ""
    token_count = len(tokenizer(text, add_special_tokens=True)["input_ids"])

    if token_count <= token_threshold:
        mode = "RAW"
        ents = pipe(text)
    else:
        mode = "BOUNDARY_CHUNK"
        ents = infer_by_boundary_chunking(text, pipe, tokenizer, max_tokens=max_tokens)

    df_raw = format_raw_entities_to_df(text, ents)

    return df_raw, {
        "mode": mode,
        "token_count": int(token_count),
        "n_entities_raw": int(len(df_raw)),
    }