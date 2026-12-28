"""Vietnamese explanations for ERRANT edits.

ERRANT labels every edit "<operation>:<category>", e.g. "R:VERB:TENSE".
  operation  M = missing word, R = replacement, U = unnecessary word
  category   DET, VERB:TENSE, PREP, ...
The explanation is rule-based: a short reason per category, filled with the
original and corrected words. No model is involved.
"""

from __future__ import annotations

from typing import Dict

# category -> {operation: text}; "*" is used when the operation has no entry of its own.
# {o} = original words, {c} = corrected words.
_RULES: Dict[str, Dict[str, str]] = {
    "DET": {
        "M": "Thiếu mạo từ: danh từ đếm được số ít thường cần a/an/the đứng trước.",
        "R": "Dùng sai mạo từ: '{o}' nên đổi thành '{c}'.",
        "U": "Không cần mạo từ ở đây, bỏ '{o}'.",
    },
    "VERB:TENSE": {
        "*": "Sai thì của động từ: '{o}' nên là '{c}' cho khớp với thời gian của câu "
             "(ví dụ có 'yesterday' thì dùng quá khứ).",
    },
    "VERB:SVA": {
        "*": "Động từ phải hòa hợp với chủ ngữ: chủ ngữ số ít (he, she, it) thì động từ "
             "thêm -s/-es, còn I, you, we, they thì không.",
    },
    "VERB:FORM": {
        "*": "Sai dạng động từ: sau trợ động từ, to hoặc giới từ phải dùng đúng dạng "
             "(V nguyên mẫu, V-ing hoặc V3).",
    },
    "VERB:INFL": {
        "*": "Chia sai động từ bất quy tắc: dạng đúng là '{c}'.",
    },
    "VERB": {
        "M": "Thiếu động từ trong câu.",
        "R": "Dùng chưa đúng động từ: '{o}' nên đổi thành '{c}'.",
        "U": "Thừa động từ, bỏ '{o}'.",
    },
    "NOUN:NUM": {
        "*": "Sai số ít/số nhiều của danh từ: '{o}' nên là '{c}'.",
    },
    "NOUN:POSS": {
        "*": "Sở hữu cách: dùng 's để chỉ vật hoặc người thuộc về ai (ví dụ Lan's book).",
    },
    "NOUN:INFL": {
        "*": "Sai dạng số nhiều bất quy tắc của danh từ: dạng đúng là '{c}'.",
    },
    "NOUN": {
        "M": "Thiếu danh từ trong câu.",
        "R": "Dùng chưa đúng danh từ: '{o}' nên đổi thành '{c}'.",
        "U": "Thừa danh từ, bỏ '{o}'.",
    },
    "PREP": {
        "M": "Thiếu giới từ (ví dụ go to school, arrive at, depend on).",
        "R": "Dùng sai giới từ: '{o}' nên đổi thành '{c}'. Giới từ đi theo từng cụm từ cố định.",
        "U": "Không cần giới từ ở đây, bỏ '{o}'.",
    },
    "PRON": {
        "M": "Thiếu đại từ: câu tiếng Anh luôn cần chủ ngữ (I, you, he, she, it, we, they).",
        "R": "Dùng sai đại từ: '{o}' nên đổi thành '{c}'.",
        "U": "Thừa đại từ, bỏ '{o}'.",
    },
    "PUNCT": {
        "M": "Thiếu dấu câu '{c}'.",
        "R": "Dấu câu '{o}' nên đổi thành '{c}'.",
        "U": "Thừa dấu câu '{o}'.",
    },
    "ORTH": {
        "*": "Lỗi viết hoa, viết thường hoặc khoảng trắng: '{o}' nên viết là '{c}'.",
    },
    "SPELL": {
        "*": "Sai chính tả: '{o}' viết đúng là '{c}'.",
    },
    "MORPH": {
        "*": "Sai dạng từ (từ loại): '{o}' nên đổi thành '{c}' để hợp với vị trí trong câu "
             "(danh từ, tính từ hay trạng từ).",
    },
    "ADJ": {
        "M": "Thiếu tính từ.",
        "R": "Dùng chưa đúng tính từ: '{o}' nên đổi thành '{c}'.",
        "U": "Thừa tính từ, bỏ '{o}'.",
    },
    "ADV": {
        "M": "Thiếu trạng từ.",
        "R": "Dùng chưa đúng trạng từ: '{o}' nên đổi thành '{c}'.",
        "U": "Thừa trạng từ, bỏ '{o}'.",
    },
    "CONJ": {
        "*": "Liên từ dùng để nối hai ý: '{o}' nên đổi thành '{c}'.",
    },
    "CONTR": {
        "*": "Dạng viết tắt: '{o}' nên viết là '{c}'.",
    },
    "PART": {
        "*": "Tiểu từ đi cùng động từ (cụm động từ như look for, give up): dùng '{c}'.",
    },
    "WO": {
        "*": "Sai trật tự từ: trong tiếng Anh các từ cần đứng theo thứ tự '{c}'.",
    },
}

_GENERIC = {
    "M": "Câu còn thiếu '{c}'.",
    "R": "'{o}' nên được thay bằng '{c}' cho tự nhiên và đúng ngữ pháp hơn.",
    "U": "Từ '{o}' thừa, có thể bỏ.",
}


def explain(etype: str, original: str, correction: str) -> str:
    """Vietnamese reason for one edit; always returns a non-empty string."""
    op, _, category = etype.partition(":")
    op = op if op in _GENERIC else "R"
    if category == "SPELL" and "will " in correction:       # ERRANT's guess for a tense repair
        category = "VERB:TENSE"
    if original and correction and original.lower() == correction.lower():
        return f"Viết hoa/viết thường: '{original}' nên viết là '{correction}'."
    if {original.lower(), correction.lower()} == {"a", "an"}:
        return (f"Dùng 'an' trước từ bắt đầu bằng âm nguyên âm (a, e, i, o, u) và 'a' trước "
                f"âm phụ âm, nên '{original}' đổi thành '{correction}'.")

    rules = _RULES.get(category)
    while rules is None and ":" in category:           # unknown VERB:XYZ -> VERB
        category = category.rpartition(":")[0]
        rules = _RULES.get(category)
    template = (rules.get(op) or rules.get("*")) if rules else None
    template = template or _GENERIC[op]
    return template.format(o=original or "∅", c=correction or "∅")
