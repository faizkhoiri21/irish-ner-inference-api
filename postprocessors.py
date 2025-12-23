# === Global postprocess ===

import re
import unicodedata
import pandas as pd

LABEL_KEEP = {"PER", "ORG", "LOC", "GPE", "DATE", "EVENT", "FAC", "MONEY", "LAW"}
_WORD_CH = r"[0-9A-Za-zÀ-ÿ\u00C0-\u024F\u1E00-\u1EFF]"
FINAL_COLS = ["start", "end", "label", "score", "text"]

WEEKDAYS = {"senin", "selasa", "rabu", "kamis", "jumat", "jum'at", "sabtu", "minggu", "ahad"}
MONTHS = {
    "januari", "jan", "februari", "feb", "maret", "mar", "april", "apr", "mei",
    "juni", "jun", "juli", "jul", "agustus", "agu", "agt", "september", "sep",
    "oktober", "okt", "november", "nov", "desember", "des",
}

_CLOSE_PARENS = {")", "）", "]", "】"}
_OPEN_PARENS = {"(", "（", "[", "【"}

CURRENCY_WORDS = {
    "rupiah","idr","rp","dolar","dollar","usd","euro","eur","yen","jpy","pound",
    "sterling","gbp","aud","cad","sgd","franc","chf","yuan","cny","won","krw",
    "rupee","inr","ringgit","myr","poundsterling"
}
RE_CURRENCY_SYMBOL = re.compile(
    r"(Rp\.?\s?\d|\$|USD|IDR|€|¥|£|SGD|AUD|CAD|CHF)",
    flags=re.IGNORECASE
)

PAT_MONEY = re.compile(
    r"""
    \b(
        Rp\.?\s?\d{1,3}(?:\.\d{3})+(?:,\d+)? |
        Rp\.?\s?\d+(?:,\d+)?\s?(juta|miliar|triliun) |
        \d{1,3}(?:\.\d{3})+(?:,\d+)?\s?(rupiah|IDR) |
        \d+(?:,\d+)?\s?(USD|dolar|dollar)
    )\b
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

PAT_MONEY_WORD = re.compile(
    r"""
    (?ix)
    \b
    \d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?      # number (1.000 / 1,000 / 3,5 / 1000)
    (?:\s*(?:juta|miliar|triliun|ribu))?   # optional multiplier
    \s*
    (?:                                    # currency word variants
        rupiah|idr|rp|
        dolar|dollar|usd|
        euro|eur|
        yen|jpy|
        pound\s*sterling|poundsterling|gbp|
        aud|cad|sgd|
        franc|chf|
        yuan|cny|
        won|krw|
        rupee|inr|
        ringgit|myr
    )
    \b
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)


def expand_to_word(text: str, s: int, e: int):
    if s is None or e is None:
        return s, e
    n = len(text)
    s, e = max(0, int(s)), min(n, int(e))
    while s > 0 and re.match(_WORD_CH, text[s - 1]):
        s -= 1
    while e < n and re.match(_WORD_CH, text[e:e + 1]):
        e += 1
    return s, e


def trim_span(text: str, s: int, e: int):
    if s is None or e is None:
        return s, e
    n = len(text)
    s = max(0, min(int(s), n))
    e = max(0, min(int(e), n))
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _norm_ent(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.lower()
    s = re.sub(r"[\(\)\[\]\{\}]", " ", s)
    s = s.replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _is_word_contained(short_norm: str, long_norm: str) -> bool:
    if not short_norm or not long_norm:
        return False
    if short_norm == long_norm:
        return True
    pat = r"(^|\s)" + re.escape(short_norm) + r"($|\s)"
    return re.search(pat, long_norm) is not None


def overlap(a_s: int, a_e: int, b_s: int, b_e: int) -> bool:
    return max(0, min(a_e, b_e) - max(a_s, b_s)) > 0


def is_tail_source_parenthesis(text: str, s: int, e: int) -> bool:
    n = len(text)
    tail = text[e:min(n, e + 25)]
    return bool(re.match(r"\s*\(\s*[\w\.\-]{2,20}\s*\)", tail))


def extend_parentheses_span(text: str, s: int, e: int):
    n = len(text)
    s = max(0, min(int(s), n))
    e = max(0, min(int(e), n))
    if e <= s:
        return s, e

    ss, ee = s, e

    j = ee
    while j < n and text[j].isspace():
        j += 1
    while j < n and text[j:j + 1] in _CLOSE_PARENS:
        j += 1
    if j > ee:
        ee = j

    k = ss
    while k > 0 and text[k - 1].isspace():
        k -= 1
    while k > 0 and text[k - 1:k] in _OPEN_PARENS:
        k -= 1
    if k < ss:
        ss = k

    ss, ee = trim_span(text, ss, ee)
    return ss, ee


def patch_money_rows(text: str, rows: list[dict]) -> list[dict]:
    """
    Patch MONEY spans by scanning text and merging/adding into existing MONEY rows.
    Rows are in final schema: start/end/label/score/text.
    """
    money_idx = [
        i for i, r in enumerate(rows)
        if str(r.get("label", "")).upper() == "MONEY"
        and isinstance(r.get("start"), int)
        and isinstance(r.get("end"), int)
    ]

    matches = list(PAT_MONEY.finditer(text)) + list(PAT_MONEY_WORD.finditer(text))
    matches.sort(key=lambda m: (m.start(), m.end()))

    for m in matches:
        s, e = expand_to_word(text, m.start(), m.end())
        s, e = trim_span(text, s, e)
        if s is None or e is None or e <= s:
            continue

        ent = text[s:e].strip()
        ent_low = ent.lower()

        if not re.search(r"\d", ent_low):
            continue
        if not (RE_CURRENCY_SYMBOL.search(ent) or any(w in ent_low for w in CURRENCY_WORDS)):
            continue
        if is_tail_source_parenthesis(text, s, e):
            continue

        found = None
        for i in money_idx:
            rs, re_ = rows[i]["start"], rows[i]["end"]
            if overlap(s, e, rs, re_):
                found = i
                break

        if found is not None:
            rs, re_ = rows[found]["start"], rows[found]["end"]
            ns, ne = min(rs, s), max(re_, e)
            ns, ne = extend_parentheses_span(text, ns, ne)
            rows[found]["start"] = int(ns)
            rows[found]["end"] = int(ne)
            rows[found]["text"] = text[int(ns):int(ne)].strip()
            rows[found]["score"] = float(max(rows[found].get("score", 0.0), 0.95))
        else:
            ns, ne = extend_parentheses_span(text, s, e)
            rows.append({
                "start": int(ns),
                "end": int(ne),
                "label": "MONEY",
                "score": 0.95,
                "text": text[int(ns):int(ne)].strip(),
            })
            money_idx.append(len(rows) - 1)

    return rows


def dedupe_article_entities(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=FINAL_COLS)

    tmp = df.copy()
    tmp["start"] = pd.to_numeric(tmp["start"], errors="coerce")
    tmp["end"] = pd.to_numeric(tmp["end"], errors="coerce")
    tmp["score"] = pd.to_numeric(tmp["score"], errors="coerce").fillna(0.0)
    tmp["label"] = tmp["label"].astype(str)

    tmp = tmp.dropna(subset=["start", "end"]).copy()
    tmp["start"] = tmp["start"].astype(int)
    tmp["end"] = tmp["end"].astype(int)

    tmp["_text_norm"] = tmp["text"].map(_norm_ent)
    tmp["_len"] = (tmp["end"] - tmp["start"]).clip(lower=0)

    tmp = (
        tmp.sort_values(["score", "_len", "start"], ascending=[False, False, True])
           .drop_duplicates(subset=["label", "start", "end"], keep="first")
           .reset_index(drop=True)
    )

    tmp = (
        tmp.sort_values(["score", "_len", "start"], ascending=[False, False, True])
           .drop_duplicates(subset=["label", "_text_norm"], keep="first")
           .reset_index(drop=True)
    )

    rows = tmp.to_dict("records")
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["label"], []).append(i)

    drop_idx = set()

    for _, idxs in groups.items():
        cand = sorted(
            idxs,
            key=lambda i: (
                -(len(rows[i].get("_text_norm") or "")),
                -float(rows[i].get("score", 0.0)),
                int(rows[i].get("start", 0)),
            )
        )

        for a_pos in range(len(cand)):
            i = cand[a_pos]
            if i in drop_idx:
                continue

            a_norm = rows[i].get("_text_norm") or ""
            if not a_norm:
                continue

            for b_pos in range(a_pos):
                j = cand[b_pos]
                if j in drop_idx:
                    continue

                b_norm = rows[j].get("_text_norm") or ""
                if not b_norm or b_norm == a_norm:
                    continue

                if _is_word_contained(a_norm, b_norm):
                    drop_idx.add(i)
                    break

    out = pd.DataFrame([r for k, r in enumerate(rows) if k not in drop_idx])
    if out.empty:
        return pd.DataFrame(columns=FINAL_COLS)

    out = out.sort_values(["start", "end", "label"]).reset_index(drop=True)
    return out[FINAL_COLS]

# --- Main postprocess function ---
def postprocess_global_df(text: str, df_raw: pd.DataFrame) -> pd.DataFrame:
    text = text or ""
    if df_raw is None or df_raw.empty or not text.strip():
        return pd.DataFrame(columns=FINAL_COLS)

    missing = set(FINAL_COLS) - set(df_raw.columns)
    if missing:
        raise ValueError(f"df_raw missing columns: {sorted(list(missing))}")

    n = len(text)
    rows = []

    # base rows from model outputs
    for r in df_raw.to_dict("records"):
        label = str(r.get("label", "")).upper()
        if label not in LABEL_KEEP:
            continue

        try:
            s0, e0 = int(r.get("start")), int(r.get("end"))
        except Exception:
            continue

        s, e = expand_to_word(text, s0, e0)
        s, e = trim_span(text, s, e)
        if e <= s or not (0 <= s < e <= n):
            continue

        s, e = extend_parentheses_span(text, s, e)
        if e <= s or not (0 <= s < e <= n):
            continue

        ent = text[s:e]
        if not ent.strip() or not re.search(_WORD_CH, ent):
            continue

        if label == "DATE":
            ent_low = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", ent.lower())).strip()
            if not re.search(r"\d", ent_low) and (ent_low in WEEKDAYS or ent_low in MONTHS):
                continue

        if label == "MONEY":
            ent_low = ent.lower()
            if not re.search(r"\d", ent_low):
                continue
            if not (RE_CURRENCY_SYMBOL.search(ent) or any(w in ent_low for w in CURRENCY_WORDS)):
                continue

        score = float(r.get("score", 0.0))
        rows.append({"start": int(s), "end": int(e), "label": label, "score": round(score, 3), "text": ent})

    # patch MONEY by scanning text (merge/add)
    rows = patch_money_rows(text, rows)

    # final normalize: ensure parentheses extension after patch
    fixed = []
    for rr in rows:
        try:
            s, e = int(rr["start"]), int(rr["end"])
        except Exception:
            continue
        s, e = extend_parentheses_span(text, s, e)
        if e <= s or not (0 <= s < e <= n):
            continue
        ent = text[s:e]
        if not ent.strip() or not re.search(_WORD_CH, ent):
            continue
        fixed.append({
            "start": int(s),
            "end": int(e),
            "label": str(rr.get("label", "")).upper(),
            "score": float(rr.get("score", 0.0)),
            "text": ent.strip(),
        })

    if not fixed:
        return pd.DataFrame(columns=FINAL_COLS)

    df = pd.DataFrame(fixed).sort_values(["start", "end", "label"]).reset_index(drop=True)
    return dedupe_article_entities(df)