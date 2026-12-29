import pytest

from tutor.names import mask_names, unmask


def names(text):
    return list(mask_names(text)[1].values())


@pytest.mark.parametrize("text,expected", [
    ("Hôm qua tôi met Hương at the park", ["Hương"]),
    ("Bạn Hoa is my best friend", ["Hoa"]),
    ("Nguyễn Văn An là a student", ["Nguyễn Văn An"]),
    ("Tôi và Đức are friends", ["Đức"]),
    ("Dũng và Sơn are playing football", ["Dũng", "Sơn"]),
    ("Anh Tuấn works ở Đà Nẵng", ["Tuấn", "Da Nang"]),
    ("I live in hà nội", ["Hanoi"]),
    ("we go to da nang", ["Da Nang"]),
    ("tên tôi là bình", ["Bình"]),
    ("Tôi thích chị hồng", ["Hồng"]),
    ("Chợ Bến Thành is very famous", ["Ben Thanh Market"]),
    ("Nhật Minh is taller than Gia Bảo", ["Nhật Minh", "Gia Bảo"]),
    ("Khi Lan came, tôi was sleeping", ["Lan"]),
    ("hương is my friend", ["Hương"]), ("hôm qua hương go to đà nẵng", ["Hương", "Da Nang"]), ("tôi và đức are friends", ["Đức"]),
    ("bạn hoa is my best friend", ["Hoa"]), ("tôi met lan yesterday", ["Lan"]),
    ("my name is nguyễn thiện khiêm", ["Nguyễn Thiện Khiêm"]), ("Phượng is my sister", ["Phượng"]),
    ("Tôi study at trường Đại học Bách Khoa", ["Bách Khoa"]),
    ("Thân và Dương always nghĩ về đồ ăn", ["Thân", "Dương"]), ("khiêm và nam play football", ["Khiêm", "Nam"]),
    ("Tuấn's sister is a doctor", ["Tuấn"]), ("thầy đức mở show code", ["Đức"]),
    ("tôi show code cho thầy đức rồi thầy bấm run", ["Đức"]),
    ("Hà like to eat phở", ["Hà", "pho"]),
])
def test_names_are_found(text, expected):
    assert names(text) == expected


@pytest.mark.parametrize("text", [
    "Sáng nay I got up late", "thầy bảo tôi go home", "Nhà và trường are far", "Trường của tôi is big", "Nhật Bản is far", "mua hoa for my mother",
    "Trung thu is coming", "hôm nay là thứ năm", "tôi yêu thương my family", "Hòa bình is important", "Hoa ở đây are very beautiful", "Hoa hồng is very beautiful", "Bình thường tôi get up early", "Tôi học tiếng Anh", "He lives ở Đức",
    "Tôi bought hoa for my mother", "Tôi muốn book một flight ticket to London", "tooday, tôi ate bữa sáng",
    "Hôm nay tôi rất mệt", "Anh ấy là anh hùng", "Hai phòng này are small", "Chủ Nhật tôi go to church",
    "Bạn có like it không?", "I like it. My mother cooks well", "Cô giáo của tôi is very kind",
    "Mùa xuân is beautiful", "Người Việt like pho", "Mẹ tôi cook very good",
])
def test_ordinary_words_are_left_alone(text):
    assert mask_names(text) == (text, {})


def test_round_trip():
    masked, real = mask_names("Lan met Đức. Lan is happy")
    assert "Lan" not in masked and "Đức" not in masked
    assert unmask({"a": [masked]}, real) == {"a": ["Lan met Đức. Lan is happy"]}


def test_da_before_an_english_verb_is_not_translated(tmp_path):
    from tutor.pipeline import Config, TutorPipeline

    class Translator:
        seen = []

        def nbest(self, text):
            self.seen.append(text)
            return ["The manager acknowledged the complaint"]

        def translate(self, texts):
            return texts

    class Corrector:
        def correct_sentence(self, text, learner, vi_past=False, names=()):
            return {"corrected": text, "vi_past": vi_past}

    p = TutorPipeline(Config(dialogue_mode="bilingual", session_db=str(tmp_path / "s.db")), corrector=Corrector(),
                      dialogue=object(), translator=Translator())
    gec, _ = p.correct_whole(p.lid("The manager đã acknowledged the complaint"))
    assert all("đã" not in t for t in Translator.seen)
    assert gec["vi_past"] and gec["corrected"] == "The manager acknowledged the complaint"


def test_chatbot_reads_plain_names_and_reply_gets_the_marks_back():
    from tutor.names import respell
    assert respell("What does Than eat? More than Duc?", "Thân met Đức") == "What does Thân eat? More than Đức?"
