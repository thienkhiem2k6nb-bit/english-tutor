"""Vietnamese proper names must survive translation (DIALOGUE_MODE=bilingual).

The translator turns names into words or into other names: Hoa -> "flower", Đức -> "Germany",
Hương -> "Xiang". It does copy common Western names, so ``mask_names`` swaps every Vietnamese
name for one ("Hôm qua tôi met Mary ...") before translation and correction, and ``unmask``
puts the real name back, written without marks as usual in English (Huong, Da Nang).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from tutor.lid_module import PUNCT, WORD, Token, is_vi_syllable_shaped, strip_diacritics, tokenize

_SURNAMES = set("nguyễn trần lê phạm hoàng huỳnh phan vũ võ đặng bùi đỗ hồ ngô dương lý đinh trịnh "
                "đoàn lâm mai trương tạ cao lương phùng tô hà châu quách".split())
_FEMALE = set("hương hoa hạnh lan mai hồng thu thảo ngọc yến phương xuân trang linh nhung huyền hằng "
              "hiền loan nga oanh trinh vy vi my thúy thủy thùy hoài diệp quyên quỳnh trâm trân nhi "
              "ngân nguyệt tuyết liên lệ dung hà duyên giang châu chi phượng hậu hường thơ thư trúc diễm "
              "kiều my mỹ ánh bích cúc đào thoa thơm tươi uyên vân xuyến ý như thùy khuê lam ly mẫn "
              "miên nhã nhàn nương quế san sương thi thục tiên trà tường".split())
_GIVEN = _FEMALE | set("an anh bình tuấn dũng sơn đức minh hùng long nam hải khánh quang thành trung "
                       "tùng việt phong phúc quân quốc thắng thịnh tiến toàn trí tú vinh hiếu hưng huy "
                       "khoa kiên lộc luân nghĩa nhân phát tâm tài tân thái thiện đạt duy bảo cường "
                       "khang khôi đăng hoàng vũ khiêm quý quyền quyết quyến sang sáng sinh tân thạch thạnh thăng thông thuận thức "
                       "tiệp tín toản triết triều trọng trường tuyên tuyển tường văn viên vĩ vương biên bách bằng "
                       "chiến chính chung công cương danh dương định đông giáp hào hiệp hòa học huấn huynh hữu kha "
                       "khải khoát kiệt lai lâm lân lập linh lĩnh lợi lực mạnh nghị nguyên nhật nhất ninh phi phú "
                       "phước quảng quyết sỹ thế thuyên trung ngọc".split())
_PLACES = {
    "hà nội": "Hanoi", "việt nam": "Vietnam", "sài gòn": "Saigon", "hồ gươm": "Hoan Kiem Lake",
    **{p: "" for p in (
        "hải phòng|đà nẵng|huế|phú quốc|nghệ an|sa pa|sapa|bến thành|hạ long|nha trang|đà lạt|hội an|"
        "cần thơ|vũng tàu|quy nhơn|phan thiết|mũi né|ninh bình|hà giang|cao bằng|lào cai|lạng sơn|"
        "quảng ninh|bắc ninh|bắc giang|thái nguyên|thái bình|nam định|thanh hóa|hà tĩnh|quảng bình|"
        "quảng trị|quảng nam|quảng ngãi|bình định|phú yên|khánh hòa|bình thuận|đắk lắk|gia lai|"
        "kon tum|lâm đồng|đồng nai|bình dương|bình phước|tây ninh|long an|tiền giang|bến tre|"
        "vĩnh long|đồng tháp|an giang|kiên giang|cà mau|bạc liêu|sóc trăng|trà vinh|hậu giang|"
        "điện biên|sơn la|yên bái|phú thọ|vĩnh phúc|hưng yên|hải dương|hà nam|hòa bình|côn đảo|"
        "hồ chí minh|hoàn kiếm|tân bình|gò vấp|thủ đức|ba đình|cầu giấy|đống đa").split("|")}}
# Dishes keep their name too: "eat phở" became "eat at home".
_DISHES = {d: strip_diacritics(d) for d in (
    "phở", "bún chả", "bún bò", "bún bò huế", "bánh mì", "bánh chưng", "bánh xèo", "bánh cuốn",
    "áo dài", "cao lầu", "mì quảng", "bánh bao", "bánh giò", "bánh tráng", "bánh bèo", "bánh tét",
    "bánh khọt", "bánh canh", "bánh đa", "bún riêu", "bún đậu", "bún mắm", "bún cá", "bún thịt nướng",
    "hủ tiếu", "cơm tấm", "gỏi cuốn", "nem rán", "nem chua", "chả giò", "chả cá", "giò lụa", "xôi", "chè")}
_LANDMARKS = {"chợ": "Market", "hồ": "Lake", "sông": "River", "chùa": "Pagoda", "cầu": "Bridge"}
_PLACES_ASCII = {strip_diacritics(p): p for p in _PLACES if " " in p}
_NOT_LOWER = {"hòa bình", "long an", "hà nam"}          # also ordinary words ("peace")
_TITLES = set("anh chị em bạn cô chú bác ông bà thầy cậu dì mẹ bố ba má cháu con sếp".split())
_PLACE_NOUNS = set("chợ hồ sông núi chùa đảo phố đường tỉnh quận huyện xã làng vịnh cầu".split())
_PLACE_CUES = _PLACE_NOUNS | {"ở", "tại", "in"}
# Capitalised Vietnamese words that are not names: countries, languages, holidays, days.
_NOT_NAMES = set("""anh pháp mỹ nga ý nhật hàn trung úc thái lào tết phật chúa toán văn sử địa lý hóa
sinh tin hai ba tư năm sáu bảy chủ""".split())
_COUNTRY_CUES = {"tiếng", "nước", "người", "ở", "sang", "đến", "đi", "tại", "từ", "món", "thứ", "chủ", "môn"}
_COUNTRIES = {"việt", "đức", "anh", "pháp", "mỹ", "nga", "ý", "nhật", "hàn", "trung", "úc", "thái", "lào"}
# After a name at the start of a sentence; "Hoa hồng", "Bình thường" are ordinary words.
_AFTER_NAME = set("""và với là đã đang sẽ không có thích muốn của ở được cũng đi vừa bị rất nói cần hay
học làm ơi phải vẫn chưa mới""".split())
# Only capitalised because they open the sentence: "Khi Lan ...".
_OPENERS = set("""khi nếu và với của ở tại vì nhưng có tôi mình tớ họ hôm nay sáng tối chiều tuần tháng
là để cho từ chủ thứ hay hoặc nhà gặp gọi hỏi nhờ thấy theo cả cùng bé người tên lớp trường công""".split())
# Given names that are hardly ever a word on their own, so lower case is enough: "hương is my
# friend". Hoa (flower), Xuân (spring), Trang (page), Thắng (win) ... need a capital or a title.
_CLEAR = set("""hương hạnh hằng huyền ngọc yến phương nhung linh quỳnh trâm khánh tuấn dũng hùng khiêm
phượng thảo hiếu cường đức quyên oanh diễm thủy thúy trinh loan huy duy khôi khoa kiên phúc lộc
nguyệt tuyết uyên vân tùng quân quốc thịnh toàn hưng việt minh trúc duyên bảo ngân nhi
lan vinh vũ khang quang vy châu hải""".split())
_WHEN = {"hôm", "ngày", "tại", "lúc", "về", "từ", "tối", "sáng", "chiều", "vào", "at", "in", "on", "nha"}
_CLEAR_BEFORE = set("""và với gặp hỏi gọi nhờ cho của tôi mình là cùng từ bởi tớ yêu nhớ thấy tên qua nay
met meet see saw ask asked tell told call called miss missed help helped love loves and with""".split())
# What people do or are: after or before these any given name counts, even "hoa" or "lan".
_MEETS = {"met", "meet", "ask", "asked", "tell", "told", "call", "called", "invite", "invited"}
_ACTS = set("""don't doesn't didn't said says told likes like wants want goes went came works lives studied studies
bought buys thinks thích nói bảo hỏi gọi học mua muốn""".split())
_PEOPLE = set("""friend friends sister brother teacher boss classmate classmates student students mother father
wife husband cousin colleague roommate neighbor neighbour manager girlfriend boyfriend""".split())
_I = {"tôi", "mình", "em", "tớ", "i", "me", "anh", "chị"}
# Opening a sentence these are ordinary words: "Sáng nay", "Trường của tôi", "Trà is hot".
_WORD_FIRST = set("""sáng sang học trường giáp tiên trà thơ thư tường chiến công danh định đông trọng thức quế san
sương đào thơm tươi cúc bằng bách chính chung biên bích ánh cương hậu hữu lực lợi lập lâm mạnh mẫn nhất nhật
nguyên phi phú quý quyền quyết sinh tân thế thông thuận thi thục trung tuyến viên văn vân ý như nhã lam hào
hòa kiều lai linh cao gọi""".split()) - {"linh", "vân", "trung", "lâm", "kiều"}
_COMPOUNDS = {"nhật bản", "giáp tết", "trung thu", "vân tay", "trung quốc", "hàn quốc", "thái lan", "chủ nhật",
              "linh hồn", "tết nguyên", "triều tiên", "đài loan", "hoa kỳ", "ấn độ", "trung tâm", "tiên phong"}
_FAMILY_NAMES = set("nguyễn nguyen trần tran phạm pham huỳnh huynh hoàng đặng bùi đỗ ngô phan lê".split())
_CALLED = re.compile(r"\b(?:tên(?: (?:tôi|mình|em|anh|chị|cô ấy|anh ấy|của \w+(?: \w+)?))? là|(?:tôi|mình|em) tên"
                     r"|name is|name's|named|called)\s+$", re.I)
_STOP = set("""i a the is am are was were be in on at to he she we me my it so do go no and or but have has
can will not you với và ở là có không năm nay hiện đang sống học làm tôi mình em anh chị rất thích đến từ
gì phải nhé ạ sinh đã sẽ người bạn""".split())
# Lower-case "anh hùng" (hero) etc. are words, not a title and a name.
_LOWER_WORDS = {"anh hùng", "anh minh", "anh em", "chị em", "ông bà", "bà con", "anh tài", "con trai"}

# Also English words: a name only after a title, or before a Vietnamese word such as "là".
_ENGLISH = {"my", "an", "long", "hung", "dung", "so", "to", "do", "can", "may", "in", "on", "no", "ha", "hen"}

_STAND_INS = {"m": ["Peter", "David", "Robert", "Kevin", "Daniel", "Michael", "Thomas", "George", "Paul", "Steven"],
              "f": ["Mary", "Anna", "Linda", "Susan", "Julia", "Sarah", "Emma", "Laura", "Alice", "Helen"],
              "place": ["London", "Paris", "Madrid", "Berlin", "Boston"],
              "dish": ["pizza", "pasta", "sushi"]}


def _find(text: str) -> List[Tuple[int, int, str]]:
    """[(start, end, "m" | "f" | "place" | "dish")] in reading order."""
    toks = []
    for t in tokenize(text):                             # "Tuấn's" -> "Tuấn" + "'s"
        owner = re.fullmatch(r"(\w+)(['’]s)", t.text)
        if owner and (not t.text.isascii() or owner[1].lower() in _GIVEN - _ENGLISH):
            cut = t.start + len(owner[1])
            toks += [Token(owner[1], WORD, t.start, cut), Token(owner[2], PUNCT, cut, t.end)]
        else:
            toks.append(t)
    low = [t.text.lower() for t in toks]
    shouting = text.isupper()
    out, i = [], 0

    def word(k):
        return 0 <= k < len(toks) and toks[k].kind == WORD

    def opens(k):
        return k == 0 or toks[k - 1].text in {".", "!", "?", "…", ":", '"', "“"}

    def capital(k):
        w = toks[k].text if word(k) else ""
        return bool(w) and w[0].isupper() and w != "I" and (len(w) == 1 or not w.isupper()) \
            and is_vi_syllable_shaped(w)

    def ends(k):
        """No Vietnamese word follows that could form a compound with the one before ``k``."""
        return not word(k) or low[k] in _AFTER_NAME | _ACTS | _WHEN or low[k].isascii() and (
            low[k] in _STOP or not is_vi_syllable_shaped(low[k]))

    def run(k, limit):
        j = k
        while j < k + limit and word(j) and low[j] not in _STOP \
                and is_vi_syllable_shaped(low[j]):
            j += 1
        return j

    def lower_name(k):
        """End of a name typed in lower case at ``k``, or 0."""
        before = low[k - 1] if k and word(k - 1) else ""
        if _CALLED.search(text[:toks[k].start]):         # "my name is khiêm", "tôi tên là hoa"
            j = run(k, 4)
            if j > k and (not low[k].isascii() or low[k] in _GIVEN or low[k] in _FAMILY_NAMES):
                return j
        if low[k] in _FAMILY_NAMES:                      # "nguyễn thiện khiêm", "nguyen van an"
            j = run(k + 1, 3)
            if j > k + 1 and (low[k] in _FAMILY_NAMES - {"phan", "lê", "đỗ", "hoàng"} or low[j - 1] in _GIVEN):
                return j
            if low[k] in {"nguyễn", "nguyen"}:
                return k + 1
        after = low[k + 1] if word(k + 1) else ""
        if " ".join(low[k:k + 2]) in _COMPOUNDS or " ".join(low[max(0, k - 1):k + 1]) in _COMPOUNDS:
            return 0
        compound = f"{before} {low[k]}" in _LOWER_WORDS and not (
            after in _ACTS or after and not is_vi_syllable_shaped(after))
        if before in _TITLES and low[k] in _GIVEN and not compound and ends(k + 1) \
                and not (low[k].isascii() and before in {"con", "bà", "ông"} or low[k] in _ENGLISH | {"trai", "sinh", "học"}):
            return k + 1
        # "thầy đức mở ...": after a title the clear names need no more evidence. Left out are
        # words of their own: "thầy bảo" (said), "anh quốc" (England), "chú duy nhất" (only).
        if before in _TITLES - {"con", "mẹ", "bố", "ba", "má"} and not compound and not low[k].isascii() \
                and low[k] in _CLEAR - {"bảo", "quốc", "việt", "toàn", "hiếu", "thịnh", "phúc", "cường", "khôi"}:
            return k + 1
        # "khiêm và nam": the partner of a name.
        if before in {"và", "and", ","} and k > 1 and low[k - 2] in _CLEAR \
                and low[k] in _GIVEN - _ENGLISH - _WORD_FIRST and ends(k + 1):
            return k + 1
        if low[k] in _GIVEN - _ENGLISH - _WORD_FIRST and ends(k + 1) and before not in _TITLES and (
                before in _MEETS or after in _ACTS
                or before == "to" and k > 1 and low[k - 2] in {"talk", "talked", "spoke", "speak", "talking"}
                or not before and low[k + 1:k + 3] in ([",", "can"], [",", "could"], [",", "bạn"], ["đi", "học"], ["đi", "làm"])
                or before in {"và", "and"} and k > 1 and low[k - 2] in _I
                or after in {"is", "are"} and _PEOPLE & set(low[k + 2:k + 6])):
            return k + 1
        if low[k] in _CLEAR and ends(k + 1) and not compound and (
                not before or before in _CLEAR_BEFORE or not is_vi_syllable_shaped(before)
                or before.isascii() and before in _STOP) \
                and not (low[k] in _COUNTRIES and before in _COUNTRY_CUES | {"in", "to", "from"}):
            return k + 1
        return 0

    while i < len(toks):
        if not word(i):
            i += 1
            continue
        dish = next((n for n in (3, 2, 1)
                     if i + n <= len(low) and " ".join(low[i:i + n]) in _DISHES), 0)
        if dish:
            out.append((toks[i].start, toks[i + dish - 1].end, "dish"))
            i += dish
            continue
        # 1. Known places, in any casing, with or without marks.
        for n in (3, 2, 1):
            key = " ".join(low[i:i + n])
            key = key if key in _PLACES else _PLACES_ASCII.get(key, "") if key.isascii() else ""
            typed = all(t.text[:1].isupper() for t in toks[i:i + n])
            if key and len(low[i:i + n]) == n and (typed or key not in _NOT_LOWER):
                out.append((toks[i].start, toks[i + n - 1].end, "place"))
                i += n
                break
        else:
            low_end = 0 if shouting or toks[i].text[0].isupper() and low[i] not in _FAMILY_NAMES \
                else lower_name(i)
            if low_end:
                before = low[i - 1] if i else ""
                female = low[low_end - 1] in _FEMALE and before not in {"anh", "ông", "chú", "thầy"}
                out.append((toks[i].start, toks[low_end - 1].end, "f" if female else "m"))
                i = low_end
                continue
            j = i
            while not shouting and capital(j) and not (low[j] == "đại" and low[j + 1:j + 2] == ["học"]) \
                    and " ".join(low[j:j + 2]) not in _COMPOUNDS \
                    and " ".join(low[max(0, j - 1):j + 1]) not in _COMPOUNDS:
                j += 1
            start = i
            if opens(i) and j > i:
                if j - i > 1 or (low[i] in _TITLES | _PLACE_NOUNS):
                    # "Anh Tuấn", "Chợ Bến Thành", "Khi Lan": the first word is just capitalised.
                    if low[i] in _OPENERS | _TITLES | _PLACE_NOUNS and not (
                            low[i] in _SURNAMES and j - i > 2):          # "Hồ Văn An" is a person
                        start = i + 1
                else:                                    # one capitalised word: need evidence
                    nxt = i + 1
                    here = low[nxt:nxt + 2] in (["ở", "đây"], ["ở", "đó"], ["ở", "kia"])
                    clear = not here and not word(nxt) or not here and low[nxt] in _AFTER_NAME or not here and not (
                        is_vi_syllable_shaped(low[nxt]) and not low[nxt].isascii())
                    called_out = low[nxt:nxt + 1] == [","] or low[nxt:nxt + 1] and low[nxt] in _ACTS
                    # "Thân và Dương": joined to another capitalised name, any syllable may be one.
                    pair = word(nxt) and low[nxt] in {"và", "and"} and capital(nxt + 1) \
                        and low[nxt + 1] in _GIVEN - _WORD_FIRST and low[i] not in _TITLES | _OPENERS | _COUNTRIES
                    if pair:
                        pass
                    elif low[i] not in _GIVEN or low[i] in _TITLES or not clear \
                            or low[i] in _WORD_FIRST and not called_out:
                        start = j
            if j > start and j - start == 1:
                before = low[start - 1] if start else ""
                if low[start] in _ENGLISH and before not in _TITLES and (opens(start) or low[start] == "my") \
                        and not (word(j) and low[j] in _AFTER_NAME and not low[j].isascii()):
                    start = j
            if j > start and j - start == 1:
                paired = opens(start) and word(j) and low[j] in {"và", "and"} and capital(j + 1) \
                    and low[j + 1] in _GIVEN - _WORD_FIRST
                if not paired and low[start] in _NOT_NAMES | _COUNTRIES and (
                        before in _COUNTRY_CUES or low[start] not in _GIVEN):
                    start = j
                elif low[start] in _TITLES and not low[start] in _GIVEN:
                    start = j
            if j > start:
                before = low[start - 1] if start else ""
                female = low[j - 1] in _FEMALE or before in {"cô", "chị", "bà", "dì"} or "thị" in low[start:j]
                kind = "place" if before in _PLACE_CUES else "f" if female and before not in {
                    "anh", "ông", "chú", "thầy"} else "m"
                out.append((toks[start].start, toks[j - 1].end, kind))
            i = max(j, i + 1)
    return out


def person_names(text: str) -> List[str]:
    """People's names in ``text``, as typed."""
    return [text[a:b] for a, b, kind in _find(text) if kind in ("m", "f")]


def mask_names(text: str) -> Tuple[str, Dict[str, str]]:
    """(text with stand-ins, {stand-in: real name}). People keep the spelling the learner typed,
    with its marks (Đức, Thân); places and dishes get their English one (Hanoi, Da Nang, pho)."""
    used: Dict[str, str] = {}                            # name as typed -> stand-in
    real: Dict[str, str] = {}
    out, pos = "", 0
    found = _find(text)
    # The same name further on, where the context alone would not show it.
    for start, end, kind in list(found):
        name = text[start:end]
        if kind in "mf" and name[0].isupper() and (not name.isascii() or " " in name):
            for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text):
                if all(m.end() <= a or b <= m.start() for a, b, _ in found):
                    found.append((m.start(), m.end(), kind))
    for start, end, kind in sorted(found):
        name = text[start:end]
        key = " ".join(name.lower().split())
        if key not in used:
            free = [s for s in _STAND_INS[kind] if s not in real and s.lower() not in text.lower()]
            if not free:
                continue
            used[key] = free[0]
            real[free[0]] = _DISHES.get(key) or _PLACES.get(key) or " ".join(
                w[:1].upper() + w[1:] for w in (name if kind in "mf" else strip_diacritics(name)).split())
        lead = text[pos:start]
        noun = re.search(r"(?:^|\s)(\w+)\s+$", lead)
        if kind == "place" and noun and noun[1].lower() in _LANDMARKS:
            if not real[used[key]].endswith(_LANDMARKS[noun[1].lower()]):       # "Ben Thanh Market"
                real[used[key]] += " " + _LANDMARKS[noun[1].lower()]
            lead = lead[:noun.start(1)]
        if kind in "mf":                              # "Bạn Hoa" would become "You Hoa"
            lead = re.sub(r"(?:(?<=^)|(?<=\s))(?:bạn|em)\s+$", "", lead, flags=re.I)
        out += lead + used[key]
        pos = end
    return out + text[pos:], real


def respell(text: str, *sources: str) -> str:
    """Marks back on the names of a reply. The chatbot reads and writes "Duc", because its
    vocabulary has no "Đức"; ``sources`` are the texts with the learner's spelling."""
    typed = {strip_diacritics(w): w for s in sources for w in re.findall(r"\w+", s)
             if not w.isascii() and w[0].isupper()}
    return re.sub(r"\w+", lambda m: typed.get(m[0], m[0]), text)


def unmask(value, real: Dict[str, str]):
    """Real names back into a string, or into every string of a list / dict."""
    if isinstance(value, str):
        for stand_in, name in real.items():
            value = re.sub(rf"\b{stand_in}\b", name, value, flags=re.I)
        return value
    if isinstance(value, list):
        return [unmask(v, real) for v in value]
    if isinstance(value, dict):
        return {k: unmask(v, real) for k, v in value.items()}
    return value
