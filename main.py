"""Chạy thử tutor ngay trong PyCharm (chuột phải > Run 'main').

Gõ câu vào cửa sổ Run rồi Enter. Gõ 'exit' để thoát.
Muốn chạy giao diện web: thêm tham số --web (Run > Edit Configurations > Parameters).
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid

MIN_FREE_VRAM_GB = 3.6      # hai model cần khoảng 3,5 GB


def choose_device() -> None:
    """Chuyển sang CPU nếu GPU đang bị chương trình khác (vd. server web) chiếm."""
    if "GEC_DEVICE" in os.environ or "CHAT_DEVICE" in os.environ:
        return                                  # tôn trọng cấu hình bạn đã đặt
    import torch

    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < MIN_FREE_VRAM_GB * 1024**3:
        print("GPU không đủ bộ nhớ trống, chạy bằng CPU (chậm hơn).")
        os.environ["GEC_DEVICE"] = os.environ["CHAT_DEVICE"] = "cpu"


def show(result: dict) -> None:
    print(f"\n  Phần tiếng Anh : {result['u_en'] or '(không có)'}")
    gec = result["gec"]
    claude = bool(gec) and gec.get("mode") == "claude"
    if result.get("notice"):
        print(f"  ⚠ {result['notice']}")
    if result.get("draft") and not claude:
        print(f"  Bản nháp cả câu: {result['draft']}")
    if result.get("full_corrected"):
        print(f"  Câu hoàn chỉnh : {result['full_corrected']}")
    if gec:
        if not claude:                          # với Claude, đây chính là câu hoàn chỉnh
            print(f"  Đã sửa         : {gec['corrected']}")
        for e in gec["edits"]:
            mark = "  (phần dịch, không phải lỗi của bạn)" if e.get("origin") == "translation" else ""
            print(f"      {e['original'] or '∅'} → {e['correction'] or '∅'}{mark}")
            print(f"        💡 {e['explanation']}")
        for note in gec.get("notes", []):
            print(f"      📌 {note}")
    print(f"  Tutor          : {result['reply']}")
    print(f"  Thời gian      : {result['timing_ms']['total']} ms\n")


async def chat() -> None:
    # Import sau choose_device(): Config đọc biến môi trường ngay khi import.
    from tutor.pipeline import TutorPipeline

    print("Đang nạp model, lần đầu có thể lâu...")
    tutor = TutorPipeline()
    session_id = uuid.uuid4().hex                # mỗi lần chạy là một phiên mới
    print("Sẵn sàng. Ví dụ: Tôi muốn book một flight ticket to London")
    while True:
        try:
            text = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if text:
            show(await tutor.run_turn(session_id, text))


def main() -> None:
    # Vào câu song ngữ, ra câu tiếng Anh. Đặt DIALOGUE_MODE=paper để chạy đúng như bài báo.
    os.environ.setdefault("DIALOGUE_MODE", "bilingual")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    choose_device()
    if "--web" in sys.argv:
        import uvicorn

        # Cổng 8001 để không đụng server đang chạy ở 8000.
        print("Mở http://127.0.0.1:8001")
        uvicorn.run("app:app", host="127.0.0.1", port=8001)
    else:
        asyncio.run(chat())


if __name__ == "__main__":
    main()
