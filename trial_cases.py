"""Chạy các case thử với model thật (chuột phải > Run 'trial_cases').

Khác với test_*.py (model giả, vài giây), file này nạp CoEdIT, FLAN-T5 và bộ dịch rồi so câu
hoàn chỉnh với các đáp án chấp nhận được. So sánh bỏ qua hoa/thường và dấu câu.

  python trial_cases.py              chạy tất cả (CPU: khoảng 3,5 phút)
  python trial_cases.py thi ten      chỉ chạy vài nhóm
  python trial_cases.py --no-chat    không nạp FLAN-T5 (nhẹ và nhanh hơn, chỉ xem phần sửa câu)

Thêm case: thêm một dòng vào CASES. Lịch sử chat lưu ở file tạm, không đụng sessions.db.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import tempfile
from collections import Counter
from typing import NamedTuple, Tuple


class Case(NamedTuple):
    group: str
    text: str
    accepted: Tuple[str, ...]


CASES = [Case(group, text, tuple(accepted)) for group, text, *accepted in [
    # Câu tiếng Anh đã đúng: không được sửa
    ("dung", "I like this book.", "I like this book"),
    ("dung", "She has lived here for ten years.", "She has lived here for ten years"),
    ("dung", "If I were rich, I would travel the world.", "If I were rich, I would travel the world"),
    ("dung", "I didn't go to school yesterday.", "I didn't go to school yesterday"),
    # Chính tả
    ("chinhta", "I recieve a email from my techer.", "I received an email from my teacher",
     "I receive an email from my teacher"),
    ("chinhta", "tooday, tôi ate bữa sáng", "Today, I ate breakfast"),
    # Thì
    ("thi", "Yesterday I go to the market.", "Yesterday I went to the market"),
    ("thi", "Hôm qua tôi go to school", "Yesterday I went to school",
     "I went to school yesterday"),
    ("thi", "Tôi đã eat dinner", "I ate dinner", "I had dinner", "I have eaten dinner"),
    ("thi", "Ngày mai tôi visit my grandmother", "Tomorrow I will visit my grandmother",
     "Tomorrow I'll visit my grandmother", "Tomorrow I am visiting my grandmother",
     "I will visit my grandmother tomorrow"),
    ("thi", "Tôi sẽ call my mother", "I will call my mother", "I'll call my mother"),
    ("thi", "We discuss the project.", "We discuss the project"),      # không tự thêm "will"
    # Chủ ngữ - động từ, dạng động từ
    ("dongtu", "She don't like coffee.", "She doesn't like coffee"),
    ("dongtu", "My brother play football every day.", "My brother plays football every day"),
    ("dongtu", "He can speaks English very good.", "He can speak English very well"),
    ("dongtu", "I didn't finished my homework.", "I didn't finish my homework"),
    ("dongtu", "Mẹ tôi cook very good", "My mother cooks very well", "My mother cooks very good",
     "My mom cooks very well"),
    # Mạo từ, số nhiều, giới từ
    ("danhtu", "I have two cat and a dog.", "I have two cats and a dog"),
    ("danhtu", "She is teacher.", "She is a teacher"),
    ("danhtu", "I am interested on music.", "I am interested in music"),
    ("danhtu", "Tôi bought hai cái laptop", "I bought two laptops"),
    # Trộn Việt - Anh
    ("tron", "Tôi muốn book một flight ticket to London", "I want to book a flight ticket to London"),
    ("tron", "We discuss about cái project", "We discuss the project", "We discussed the project",
     "We are discussing the project"),
    ("tron", "Bạn có thể help me với bài tập này không?", "Can you help me with this exercise",
     "Could you help me with this exercise", "Can you help me with this homework"),
    ("tron", "I lost umbrella của tôi", "I lost my umbrella"),
    ("tron", "Cái laptop này is too đắt for me", "This laptop is too expensive for me"),
    ("tron", "cuộc đua championship giờ mới start", "The championship race is now starting",
     "The championship race is only starting now", "The championship race is only now starting",
     "The championship race is just starting now", "The championship race has only just started"),
    # Phủ định phải còn nguyên
    ("phudinh", "Tôi không like spicy food", "I don't like spicy food"),
    ("phudinh", "I chưa finished the report", "I haven't finished the report",
     "I have not finished the report", "I didn't finish the report",
     "I haven't finished the report yet", "I have not yet finished the report"),
    # Tên riêng, địa danh, món ăn
    ("ten", "Hôm qua tôi met Hương at the park", "Yesterday I met Hương at the park",
     "I met Hương at the park yesterday"),
    ("ten", "Bạn Hoa is my best friend", "Hoa is my best friend"),
    ("ten", "Tôi want to eat phở in Đà Nẵng", "I want to eat pho in Da Nang"),
    ("ten", "Đức and Lan is my friends", "Đức and Lan are my friends"),
    # Chỉ có tiếng Việt, và đầu vào lạ
    ("viet", "Tôi thích đọc sách", "I like reading books", "I like to read books", "I like reading",
     "I love reading books", "I like to read", "I love reading", "I love to read books"),
    ("viet", "Hôm nay trời đẹp quá", "It's a beautiful day", "It's such a beautiful day",
     "It's so beautiful today", "Today is so beautiful", "What a beautiful day",
     "It's a beautiful day today", "The weather is so beautiful today"),
    ("la", "Hello!", "Hello"),
    ("la", "I have 3 book 😀", "I have 3 books"),
]]

# Trò chuyện nhiều lượt: mọi lượt đều phải có câu trả lời và câu trước phải được lưu lại.
CONVERSATION = ["My name is Nam and I like football.", "Hôm qua tôi play football with my friends",
                "Do you like football?"]


def normalize(text: str) -> str:
    text = re.sub(r"[’`]", "'", text.lower())
    text = re.sub(r"\s+(n't|'\w+)", r"\1", text)                  # "does n't" -> "doesn't"
    text = re.sub(r"\bcannot\b", "can't", text)
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def passes(case: Case, output: str) -> bool:
    return normalize(output) in {normalize(a) for a in case.accepted}


class NoChat:
    """Thay FLAN-T5 khi dùng --no-chat."""

    def grounded_reply(self, context, utterance, parse):
        return "(bỏ qua)"


async def run(tutor, cases, conversation: bool) -> int:
    ok, total = Counter(), Counter()
    failed = []
    # Hai câu gối nhau: câu này đang được trả lời thì câu sau được sửa. Mỗi model có khóa riêng
    # nên kết quả không đổi, chỉ nhanh hơn.
    slots = asyncio.Semaphore(2)

    async def turn(i, text):
        async with slots:
            return await tutor.run_turn(f"case-{i}", text)

    jobs = [asyncio.create_task(turn(i, case.text)) for i, case in enumerate(cases)]
    for case, job in zip(cases, jobs):
        total[case.group] += 1
        try:
            result = await job
            output, reply = result["full_corrected"] or "", result["reply"]
            good = passes(case, output) and bool(reply.strip())
        except Exception as exc:                 # một case hỏng không được dừng cả lượt chạy
            output, reply, good = f"LỖI {type(exc).__name__}: {exc}", "", False
        ok[case.group] += good
        if not good:
            failed.append((case, output))
        print(f"{'✅' if good else '❌'} [{case.group}] {case.text}\n      → {output}", flush=True)
        if not good:
            print(f"      cần: {' | '.join(case.accepted)}")
        if reply:
            print(f"      Tutor: {reply}")

    if conversation:
        total["hoithoai"] += 1
        good = True
        for turn, text in enumerate(CONVERSATION):
            result = await tutor.run_turn("conversation", text)
            stored = tutor.store.turns("conversation", tutor.cfg.dialogue_mode)
            good &= bool(result["reply"].strip()) and len(stored) == turn + 1
            print(f"   [hoithoai] {text}\n      Tutor: {result['reply']}")
        ok["hoithoai"] += good

    print("\n── Kết quả ──")
    for group in total:
        print(f"  {group:9} {ok[group]}/{total[group]}")
    print(f"  {'TỔNG':9} {sum(ok.values())}/{sum(total.values())}")
    return len(failed) + (total["hoithoai"] - ok["hoithoai"])


def main() -> int:
    groups = list(dict.fromkeys(c.group for c in CASES))
    parser = argparse.ArgumentParser(description="Case thử với model thật")
    parser.add_argument("groups", nargs="*", metavar="nhóm", help=", ".join(groups))
    parser.add_argument("--no-chat", action="store_true", help="không nạp FLAN-T5")
    args = parser.parse_args()
    unknown = set(args.groups) - set(groups)
    if unknown:
        parser.error(f"không có nhóm {', '.join(sorted(unknown))}; chọn trong: {', '.join(groups)}")

    os.environ["DIALOGUE_MODE"] = "bilingual"
    if not args.no_chat:                           # hai model chạy cùng lúc, chia đôi số nhân CPU
        os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // 3)))
    from main import choose_device
    choose_device()
    from tutor.pipeline import Config, TutorPipeline     # Config đọc biến môi trường khi import

    cases = [c for c in CASES if not args.groups or c.group in args.groups]
    with tempfile.TemporaryDirectory() as folder:
        print("Đang nạp model...", flush=True)
        tutor = TutorPipeline(Config(session_db=os.path.join(folder, "trial.db")),
                              dialogue=NoChat() if args.no_chat else None)
        failures = asyncio.run(run(tutor, cases, not args.groups and not args.no_chat))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
