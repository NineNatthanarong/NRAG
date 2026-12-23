from __future__ import annotations

from collections import UserList, deque

import pytest

from nrag import Cleaner, to_query
from nrag.rules import is_ack, needs_history


def test_thai_reference():
    out = Cleaner()("แล้วอันนั้นล่ะครับ", history=["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมครับ"])
    assert out == "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วอันนั้นล่ะ"


def test_english_reference():
    out = to_query("what about the pro plan?", history=["How much is the basic plan?"])
    assert out == "How much is the basic plan? what about the pro plan?"


def test_self_contained_untouched():
    q = "How do I reset my password on the mobile app"
    assert to_query(q, history=["What are your opening hours?"]) == q


@pytest.mark.parametrize("history", [None, [], ()])
def test_no_history_no_carry(history):
    assert to_query("what about the pro plan?", history=history) == "what about the pro plan?"


def test_first_and_last_turn():
    """The conversation's first question leads, then the previous turn: the topic and the context."""
    out = to_query(
        "and for students?", history=["Do you ship to Japan?", "How much is the premium plan?"]
    )
    assert out == "Do you ship to Japan? How much is the premium plan? and for students?"


def test_first_question_is_taken_from_the_whole_history():
    """The first question is read even outside the 3-turn window; acks before it are skipped."""
    history = ["ok", "Which laptops do you sell?", "a", "b", "c", "How much is the X1?"]
    assert to_query("and the X2?", history=history) == (
        "Which laptops do you sell? How much is the X1? and the X2?"
    )


def test_it_does_not_trigger():
    q = "Is it possible to export data to CSV from the dashboard"
    assert to_query(q, history=["How much is the premium plan?"]) == q


def test_previous_turn_is_cleaned_too():
    out = to_query("ตัวนี้ราคาเท่าไหร่คะ", history=["สวัสดีค่ะ มีบัตรเดบิตแบบไหนบ้างคะ 🙏"])
    assert out == "มีบัตรเดบิตแบบไหนบ้าง ตัวนี้ราคาเท่าไหร่"


def test_empty_previous_turn_adds_nothing():
    assert to_query("what about the pro plan?", history=["   "]) == "what about the pro plan?"


def test_glossary_applies_to_both_turns():
    c = Cleaner({"SLA": "service level agreement"})
    assert c("and the SLA?", history=["What is the uptime of the pro plan?"]) == (
        "What is the uptime of the pro plan? and the SLA (service level agreement)?"
    )


@pytest.mark.parametrize("bad", ["a single string", b"bytes", 42, [None]])
def test_bad_history_rejected(bad):
    with pytest.raises(TypeError, match="history"):
        to_query("what about it?", history=bad)


@pytest.mark.parametrize("box", [list, tuple, UserList, deque, lambda h: deque(h, maxlen=10)])
def test_any_sequence_history_works_like_a_list(box):
    """deque(maxlen=N) is the usual chat-history buffer; it is a Sequence but cannot slice."""
    h = ["Do you ship to Japan?", "How much is the basic plan?", "ok", "thanks"]
    assert to_query("what about the pro plan?", history=box(h)) == (
        "Do you ship to Japan? How much is the basic plan? what about the pro plan?"
    )
    assert to_query("what about the pro plan?", history=box([h[0], "ok", "thanks", "ok"])) == (
        "what about the pro plan?"
    )  # 4 turns back: outside the window
    with pytest.raises(TypeError, match="history items must be str, got int"):
        to_query("and that one?", history=box(["ok", 3]))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("แล้วอันนั้นล่ะ", True),
        ("ตัวนี้ราคาเท่าไหร่", True),
        ("แล้วถ้าเป็นนักศึกษาหละ", True),
        ("แต่ถ้าเป็นบัตรเดบิตของธนาคารอื่นล่ะ", True),
        ("iPhone 16 Pro Max ล่ะ", True),  # a name, then ล่ะ: "what about ...?"
        # a closing ล่ะ in a question or statement of its own is emphasis, and แหละ always is
        ("ทำไมยังไม่ได้รับเงินคืนล่ะ", False),
        ("จะได้เงินคืนเมื่อไหร่ล่ะ", False),
        ("รอของมาสองอาทิตย์แล้วยังไม่ได้เลยล่ะ", False),
        ("แอปเด้งออกทุกครั้งที่เปิดเลยแหละ", False),
        # an ack in front of a what-about follow-up (rule 3 leaves it there)
        ("โอเค แล้วถ้าส่งไปต่างประเทศล่ะ", True),
        ("อืมๆ แล้วถ้าผ่อนเป็นรายเดือนล่ะ", True),
        ("ok แล้วไซส์ XXL สีกรมท่าล่ะ", True),
        ("โอเค ทำไมยังไม่ได้รับเงินคืนเลยล่ะ", False),
        ("ได้ แล้วจะได้รับของภายในกี่วันแหละ", False),
        # short Thai: only words that name nothing, or a closing ล่ะ, need the earlier turn
        ("ราคา", True),
        ("ราคาเท่าไหร่คะ", True),
        ("ใช้ได้กี่วัน", True),
        ("สีดำล่ะ", True),
        ("สีดำ", False),  # a miss: may be an answer, may be a topic
        ("บัตรหายทำไง", False),
        ("สังฆทาน คืออะไร?", False),
        ("โรคไต", False),
        (
            "refund policy?",
            False,
        ),  # short, but a topic of its own (TopiOCQA + unrelated-history check)
        ("what about the pro plan?", True),
        ("And for students?", True),
        ("how about weekends", True),
        ("this one is cheaper right", True),
        ("is this one cheaper than the one I bought last month", True),
        ("and the pro plan?", True),
        (
            "and is there a student discount on the yearly plan",
            True,
        ),  # past 4 tokens: only "and" says so
        ("And does it come with a charger", True),
        # a marker inside a hyphenated word, or AND the operator, points nowhere
        ("why was I charged this one-time fee of $25", False),
        ("the other one-way ticket was cheaper, why", True),  # not for one-way: "other" points back
        ("AND operator not working in my Excel IF formula", False),
        ("that one-- is it waterproof and does it fold?", True),  # a double hyphen is a dash
        ("บัตรเครดิตมีค่าธรรมเนียมรายปีไหม", False),
        ("How do I reset my password on the mobile app", False),
        ("Is it possible to export data to CSV from the dashboard", False),
        ("Android app crashes when I open settings", False),
    ],
)
def test_needs_history(text, expected):
    assert needs_history(text) is expected


@pytest.mark.parametrize(
    "text",
    [
        "555 โอเค",
        "ok thanks",
        "OK Thanks!",
        "ok thank you",
        "okay thanks.",
        "ok thanks again",
        "5555",
        "555 lol",
        "55555 lol",
        "555ok",
        "ok555",
        "555 ขอบคุณ",
        "haha 555",
        # common acknowledgements, as rules 1-3 leave them
        "sounds good",
        "Awesome, thanks!",
        "yes please",
        "makes sense",
        "I see",
        "oh I see",
        "Thanks for the info",
        "Thank you very much for your help",
        "thx a lot",
        "no worries",
        "got it, thanks",
        "hmm",
        "fair enough",
        "ได้เลย",
        "ใช่",
        "ตกลง",
        "ไม่เป็นไร",
        "อืม",
        "อืมม",
        "ฮ่าๆ",
        "โอเคค่า",
        "ค่ะๆ",
        "ครับๆ",
        "โอเคๆ",
        "อ่อ",
        "เข้าใจ",
        "ทราบแล้ว",
        "ขอบคุณสำหรับข้อมูล",
        "ok^^",
        "555^^",
        "thanks^_^",  # rule 2 keeps ^^ glued to ASCII
        "ok ✔",
        "noted ✔",
        "got it ✓",
        "thanks ✓✓",
        "รับทราบ ✔",  # ... and check marks
        "kkkkk",
        "kkkkkk ok",
    ],
)  # laughter, which rule 1 no longer shortens
def test_is_ack(text):
    assert is_ack(text)


@pytest.mark.parametrize(
    "text",
    [
        "55",
        "555 so funny",
        "5555 baht",
        "5000",
        "the price is 555",
        "ok thanksgiving",
        "took",
        "okay thanks x",
        # an ack word that opens a turn with content, or a word that only looks like one
        "Sounds good, does it come in white?",
        "yes, the black one",
        "no, the pro plan",
        "oh and do you ship to Japan?",
        "I see an error 403 on checkout",
        "OH",
        "Nice",
        "right",
        "hmm is the XM5 waterproof",
        "awesome mix vol 2 vinyl",
        "Oh Canada lyrics",
        "That helps but what about refunds?",
        "Thanks for the info about the gold card",
        "no problem with the delivery but the box was damaged",
        "Bye Bye Bye",
        "WoW",
        "ใช่ไหม",
        "ตกลงราคาเท่าไหร่",
        "ได้เลยไหม",
        "เลย",
        "ค่าส่ง",
        "ไร้ค่า",
        "คับ",
        "ไม่ได้",
        "ไม่เป็นไรใช่ไหม",
        "อืมแพงไป",
        "ฮ่าๆ แพงจัง",
        "ฮานะ",
        "ฮาร์ดดิสก์",
        "คะแนน",
        "จ้าง",
        "ครับผมร่วง",
        "ดีๆ",
        "เข้าใจผิด",
        "เคลมประกัน",
        "ดีเลย์ไหม",
        "เยี่ยมไข้ได้กี่โมง",
        "ทราบแล้วว่าต้องไปสาขา",
        "HN 0457821",
        "ๆ",
        "จ๊ะ",
        "KKK",
        "kkkk",
        "ร้านอยู่ไหม",
        "ใช้ได้อยู่ไหม",
        "รอสักครู่ได้ของเลยไหม",
    ],
)
def test_is_not_ack(text):
    assert not is_ack(text)


@pytest.mark.parametrize(
    "text,history,expected",
    [
        # a greeting or "can you tell me" opener starts a new question
        (
            "Can you tell me your refund policy?",
            ["How do I change my delivery address?"],
            "your refund policy?",
        ),
        (
            "Hi! What's the refund policy? Thanks!",
            ["Do you ship to Canada?"],
            "What's the refund policy?",
        ),
        ("สวัสดีค่ะ ขอสอบถามค่าส่งค่ะ", ["วิธีเปลี่ยนรหัสผ่านแอป"], "ค่าส่ง"),
        ("สอบถามค่า GP ค่ะ", ["วิธีเปลี่ยนรหัสผ่านแอป"], "ค่า GP"),  # ค่า is the fee; สอบถาม still opens
        ("สอบถามคับ ส่งไหม", ["วิธีเปลี่ยนรหัสผ่านแอป"], "ส่งไหม"),
        ("Dear support team, any update?", ["How do I change my delivery address?"], "any update?"),
        (
            "hey are refunds possible",
            ["my order 123 never arrived"],
            "hey are refunds possible",
        ),  # kept, still opens
        (
            "And another question: how do I update my billing address?",
            ["Can I get a refund on a sale item?"],
            "how do I update my billing address?",
        ),
        # ... unless it points back explicitly
        (
            "Hi, what about the pro plan?",
            ["How much is the basic plan?"],
            "How much is the basic plan? what about the pro plan?",
        ),
        # a turn that is only filler or an acknowledgement carries nothing
        ("อายัดบัตรค่ะ", ["สวัสดีค่ะ \U0001f64f"], "อายัดบัตร"),
        ("ราคา iPhone 16 คะ", ["สวัสดีค่ะ"], "ราคา iPhone 16"),
        (
            "ราคาเท่าไหร่",
            ["iPhone 16 Pro", "สวัสดี"],
            "iPhone 16 Pro ราคาเท่าไหร่",
        ),  # a bare greeting too
        ("หวัดดี ส่งฟรีไหม", ["วิธีเปลี่ยนรหัสผ่านแอป"], "หวัดดี ส่งฟรีไหม"),  # kept, still opens
        # a bare greeting or thanks that rule 3 keeps does not change whether the message carries
        ("ราคาเท่าไหร่ ขอบคุณ", ["iPhone 16 Pro"], "iPhone 16 Pro ราคาเท่าไหร่ ขอบคุณ"),
        ("ส่งไปเกาหลีล่ะ ขอบคุณ", ["ส่งของไปญี่ปุ่นกี่วัน"], "ส่งของไปญี่ปุ่นกี่วัน ส่งไปเกาหลีล่ะ ขอบคุณ"),
        ("สวัสดี แล้วไปเกาหลีกี่วัน", ["ส่งของไปญี่ปุ่นกี่วัน"], "ส่งของไปญี่ปุ่นกี่วัน สวัสดี แล้วไปเกาหลีกี่วัน"),
        # ... but one that rule 3 keeps as the subject still counts toward the message's length
        ("ภาษาจีนพูดว่า ขอบคุณ", ["iPhone 15 Pro ราคาเท่าไหร่คะ"], "ภาษาจีนพูดว่า ขอบคุณ"),
        ("จีนเขียนยังไง ขอบคุณ", ["iPhone 15 Pro ราคาเท่าไหร่คะ"], "จีนเขียนยังไง ขอบคุณ"),
        ("ใช้ ขอบใจ หรือ ขอบคุณ", ["iPhone 15 Pro ราคาเท่าไหร่คะ"], "ใช้ ขอบใจ หรือ ขอบคุณ"),
        ("thanks หรือ ขอบคุณ", ["iPhone 15 Pro ราคาเท่าไหร่คะ"], "thanks หรือ ขอบคุณ"),
        (
            "สวัสดี แล้วสวัสดีตอนเย็นพูดว่าอะไร",
            ["iPhone 15 Pro ราคาเท่าไหร่คะ"],
            "สวัสดี แล้วสวัสดีตอนเย็นพูดว่าอะไร",
        ),
        ("ใช้ได้กี่วันคะ", ["iPhone 15 Pro 256GB", "สวัสดีค่ะ พี่"], "iPhone 15 Pro 256GB ใช้ได้กี่วัน"),
        ("ใช้ได้กี่วันคะ", ["iPhone 15 Pro 256GB", "สวัสดีครับพี่"], "iPhone 15 Pro 256GB ใช้ได้กี่วัน"),
        (
            "ใช้ได้กี่วันคะ",
            ["iPhone 15 Pro 256GB", "สวัสดีค่ะ พี่ ขอถามหน่อยค่ะ"],
            "iPhone 15 Pro 256GB ใช้ได้กี่วัน",
        ),
        (
            "ใช้ได้กี่วันคะ",
            ["iPhone 15 Pro 256GB", "สวัสดีครับพี่ ขอสอบถามหน่อยครับ"],
            "iPhone 15 Pro 256GB ใช้ได้กี่วัน",
        ),
        ("ใช้ได้กี่วันคะ", ["iPhone 15 Pro 256GB", "หวัดดีค้าบ น้อง"], "iPhone 15 Pro 256GB ใช้ได้กี่วัน"),
        # a greeting, a vocative and an ack: the vocative left over says nothing either
        (
            "แล้วสีดำล่ะ",
            ["iPhone 15 Pro ราคาเท่าไหร่", "สวัสดีค่ะ พี่ ขอบคุณค่ะ"],
            "iPhone 15 Pro ราคาเท่าไหร่ แล้วสีดำล่ะ",
        ),
        (
            "แล้วสีดำล่ะ",
            ["iPhone 15 Pro ราคาเท่าไหร่", "สวัสดีครับ น้อง โอเคครับ"],
            "iPhone 15 Pro ราคาเท่าไหร่ แล้วสีดำล่ะ",
        ),
        (
            "แล้วสีดำล่ะ",
            ["iPhone 15 Pro ราคาเท่าไหร่", "สวัสดีค่ะ เจ้าหน้าที่ 555"],
            "iPhone 15 Pro ราคาเท่าไหร่ แล้วสีดำล่ะ",
        ),
        (
            "and the black one?",
            ["How much is the iPhone 15 Pro?", "สวัสดีครับพี่ ขอบคุณครับ"],
            "How much is the iPhone 15 Pro? and the black one?",
        ),
        # a vocative that rule 3 keeps after a greeting does not hide a follow-up marker
        (
            "สวัสดีครับพี่ แล้วสีดำล่ะ",
            ["iPhone 15 Pro ราคาเท่าไหร่คะ"],
            "iPhone 15 Pro ราคาเท่าไหร่ พี่ แล้วสีดำล่ะ",
        ),
        (
            "สวัสดีครับพี่ แล้วส่งกี่วันคะ",
            ["iPhone 15 Pro ราคาเท่าไหร่คะ"],
            "iPhone 15 Pro ราคาเท่าไหร่ พี่ แล้วส่งกี่วัน",
        ),
        (
            "สวัสดีค่ะ น้อง 3 เดือน ไม่ยอมกินนม ทำไงดีคะ",
            ["iPhone 15 Pro ราคาเท่าไหร่คะ"],
            "น้อง 3 เดือน ไม่ยอมกินนม ทำไงดี",
        ),
        (
            "แล้วกินยาอะไรได้บ้าง",
            ["iPhone 15 Pro ราคาเท่าไหร่", "สวัสดีค่ะ น้อง 3 เดือน ไม่ยอมกินนม ทำไงดีคะ"],
            # the baby is that turn's subject; known cost: the first question leads even after a
            # topic switch (measured: TopiOCQA and unrelated history still gain, docs/diy-vs-nrag.md)
            "iPhone 15 Pro ราคาเท่าไหร่ น้อง 3 เดือน ไม่ยอมกินนม ทำไงดี แล้วกินยาอะไรได้บ้าง",
        ),
        (
            "what about the pro plan?",
            ["How much is the basic plan?", "ok thanks"],
            "How much is the basic plan? what about the pro plan?",
        ),
        ("แล้วสีดำล่ะคะ", ["เสื้อตัวนี้มีไซส์ XL ไหมคะ", "555 โอเคค่ะ"], "เสื้อตัวนี้มีไซส์ XL ไหม แล้วสีดำล่ะ"),
        (
            "how much is it?",
            ["Do you have the Sony WH-1000XM5 headphones in black?", "sounds good"],
            "Do you have the Sony WH-1000XM5 headphones in black? how much is it?",
        ),
        (
            "how much is it?",
            ["Do you have the Sony WH-1000XM5 headphones in black?", "Awesome, thanks!"],
            "Do you have the Sony WH-1000XM5 headphones in black? how much is it?",
        ),
        (
            "what about the pro plan?",
            ["How much is the basic plan?", "I see"],
            "How much is the basic plan? what about the pro plan?",
        ),
        (
            "what about the pro plan?",
            ["How much is the basic plan?", "Thank you very much for your help"],
            "How much is the basic plan? what about the pro plan?",
        ),
        ("กี่วันได้คะ", ["ขอเปลี่ยนชื่อบัญชีพร้อมเพย์", "ได้เลยค่ะ"], "ขอเปลี่ยนชื่อบัญชีพร้อมเพย์ กี่วันได้"),
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "ใช่ค่ะ"],
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "รอสักครู่นะคะ"],
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),  # "hold on", "anyone there?" say nothing either
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "แอดมินอยู่ไหมคะ"],
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "มีใครอยู่ไหมคะ"],
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "ครับๆ"],
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "ฮ่าๆๆ"],
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),
        (
            "แล้วผ่อนได้ไหมคะ",
            ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ", "ครับ ๆ"],  # rule 3 leaves an orphan ๆ
            "บัตรเครดิตมีค่าธรรมเนียมรายปีไหม แล้วผ่อนได้ไหม",
        ),
        (
            "and the fee?",
            ["Can I transfer money abroad with this card?", "ok ✔️"],
            "Can I transfer money abroad with this card? and the fee?",
        ),  # a check mark after an ack
        (
            "แล้วค่าธรรมเนียมล่ะคะ",
            ["บัตรนี้โอนเงินไปต่างประเทศได้ไหมคะ", "รับทราบค่ะ ✔️"],
            "บัตรนี้โอนเงินไปต่างประเทศได้ไหม แล้วค่าธรรมเนียมล่ะ",
        ),
        (
            "what about email?",
            ["how do I reset my password", "ok^^"],
            "how do I reset my password what about email?",
        ),
        ("hi^^ how much?", ["my order 123 never arrived"], "hi^^ how much?"),  # still a greeting
        (
            "and the copay?",
            ["Does my plan cover physio?", "Thank you for checking on that!"],
            "Does my plan cover physio? and the copay?",
        ),  # a whole thanks-for turn is still an ack
        (
            "and the copay?",
            ["Does my plan cover physio?", "Thanks for the update on ticket #4821. Thanks again!"],
            "Does my plan cover physio? and the copay?",
        ),
        # known cost: a pronoun that points inside its own message still carries (needs_history)
        (
            "Thanks for rebooking flight UA857, is it delayed?",
            ["How do I change the email address on my account?"],
            "How do I change the email address on my account? Thanks for rebooking flight UA857, is it delayed?",
        ),
        # ... but an ack that goes on to say something is that turn's content
        (
            "how much is it?",
            ["Do you have the Sony WH-1000XM5 headphones in black?", "yes, the black one"],
            "Do you have the Sony WH-1000XM5 headphones in black? yes, the black one how much is it?",
        ),
        # Thai follow-ups: a closing ล่ะ, a leading แล้ว
        ("ถ้าเป็นบัตรเดบิตล่ะคะ", ["บัตรเครดิตใช้ที่ญี่ปุ่นได้ไหมคะ"], "บัตรเครดิตใช้ที่ญี่ปุ่นได้ไหม ถ้าเป็นบัตรเดบิตล่ะ"),
        (
            "แล้วสมัครออนไลน์ได้ไหมคะ",
            ["บัตรเครดิตสำหรับนักศึกษามีไหมคะ"],
            "บัตรเครดิตสำหรับนักศึกษามีไหม แล้วสมัครออนไลน์ได้ไหม",
        ),
        ("ขอบคุณค่ะ แล้วไปเกาหลีล่ะคะ", ["ส่งของไปญี่ปุ่นกี่วัน"], "ส่งของไปญี่ปุ่นกี่วัน แล้วไปเกาหลีล่ะ"),
        (
            "โอเคค่ะ แล้วถ้าส่งไปต่างประเทศล่ะคะ",
            ["ส่งของไปญี่ปุ่นกี่วันคะ"],
            "ส่งของไปญี่ปุ่นกี่วัน โอเค แล้วถ้าส่งไปต่างประเทศล่ะ",
        ),
        (
            "ใช่ค่ะ ถ้าเป็นบัตรเดบิตล่ะคะ",
            ["บัตรเครดิตใช้ที่ญี่ปุ่นได้ไหมคะ"],
            "บัตรเครดิตใช้ที่ญี่ปุ่นได้ไหม ใช่ ถ้าเป็นบัตรเดบิตล่ะ",
        ),
        ("โอเคค่ะ ทำไมยังไม่ได้รับเงินคืนล่ะคะ", ["ค่าส่งไปเชียงใหม่เท่าไหร่คะ"], "โอเค ทำไมยังไม่ได้รับเงินคืนล่ะ"),
        (
            "แต่ถ้าเป็นบัตรเดบิตของธนาคารอื่นล่ะคะ",
            ["บัตรเครดิตใช้ที่ญี่ปุ่นได้ไหมคะ"],
            "บัตรเครดิตใช้ที่ญี่ปุ่นได้ไหม แต่ถ้าเป็นบัตรเดบิตของธนาคารอื่นล่ะ",
        ),
        (
            "iPhone 16 Pro Max ล่ะคะ",
            ["iPhone 16 Pro ราคาเท่าไหร่คะ"],
            "iPhone 16 Pro ราคาเท่าไหร่ iPhone 16 Pro Max ล่ะ",
        ),
        # ... but an emphatic ล่ะ (ทำไม…ล่ะ, …เลยล่ะ) or แหละ closes a message that has its own subject
        ("ทำไมยังไม่ได้รับเงินคืนล่ะคะ", ["ค่าส่งไปเชียงใหม่เท่าไหร่คะ"], "ทำไมยังไม่ได้รับเงินคืนล่ะ"),
        ("ทำไมโอนเงินไม่ได้ล่ะคะ", ["บัตรเครดิตมีค่าธรรมเนียมรายปีไหมคะ"], "ทำไมโอนเงินไม่ได้ล่ะ"),
        ("ทำไมค่าโทรเดือนนี้แพงจังล่ะคะ", ["ต่อทะเบียนรถออนไลน์ได้ไหมคะ"], "ทำไมค่าโทรเดือนนี้แพงจังล่ะ"),
        (
            "สวัสดีค่ะ ทำไมสั่งของแล้วยังไม่ได้ของล่ะคะ",
            ["ต่อทะเบียนรถออนไลน์ได้ไหมคะ"],
            "ทำไมสั่งของแล้วยังไม่ได้ของล่ะ",
        ),
        (
            "รอของมาสองอาทิตย์แล้วยังไม่ได้เลยล่ะค่ะ",
            ["ค่าส่งไปเชียงใหม่เท่าไหร่คะ"],
            "รอของมาสองอาทิตย์แล้วยังไม่ได้เลยล่ะ",
        ),
        ("แอปเด้งออกทุกครั้งที่เปิดเลยแหละครับ", ["ค่าส่งไปเชียงใหม่เท่าไหร่คะ"], "แอปเด้งออกทุกครั้งที่เปิดเลยแหละ"),
        (
            "Refund status? Thank you for your time.",
            ["How do I change the email address on my account?"],
            "Refund status? Thank you for your time.",
        ),  # the closing stays after "?", so the message is not short
        (
            "why was I charged this one-time fee of $25",
            ["How do I change the email address on my account?"],
            "why was I charged this one-time fee of $25",
        ),
        (
            "AND operator not working in my Excel IF formula",
            ["How do I reset my Outlook password?"],
            "AND operator not working in my Excel IF formula",
        ),
        # a long message stands on its own, marker or not
        (
            "I noticed that one of my transactions was declined at the ATM yesterday",
            ["How do I order a new checkbook?"],
            "I noticed that one of my transactions was declined at the ATM yesterday",
        ),
        (
            "อันนี้เป็นข้อความที่ขึ้นมาค่ะ: ไม่สามารถเชื่อมต่อเซิร์ฟเวอร์ได้ (Error 503)",
            ["วิธีเปลี่ยนเบอร์โทรศัพท์"],
            "อันนี้เป็นข้อความที่ขึ้นมา: ไม่สามารถเชื่อมต่อเซิร์ฟเวอร์ได้ (Error 503)",
        ),
    ],
)
def test_history_fuzz_cases(text, history, expected):
    assert to_query(text, history=history) == expected


@pytest.mark.parametrize(
    "text,history",
    [
        (
            "我想修改我的收货地址\uff0c因为我搬家了\uff0c新地址在上海市浦东新区张江路",
            ["如何申请退款\uff1f"],
        ),
        ("ຂ້ອຍຕ້ອງການປ່ຽນທີ່ຢູ່", ["ຄ່າສົ່ງ"]),  # Lao, no spaces
        ("Как удалить аккаунт?", ["Сколько стоит доставка в Москву?"]),
    ],
)
def test_length_rule_is_for_english_and_thai_only(text, history):
    assert to_query(text, history=history) == to_query(text)


def test_bad_history_item_is_named():
    with pytest.raises(TypeError, match="history items must be str, got int"):
        to_query("and that one?", history=["ok", 3])


def test_accented_names_are_still_english():
    # é is a Latin letter: the English pronoun rule still applies
    assert to_query(
        "who created Pokémon and when did it launch", history=["what does Nintendo make"]
    ) == ("what does Nintendo make who created Pokémon and when did it launch")


def test_a_long_previous_turn_is_cut_to_its_start():
    prev = "I have been trying to verify my business account since Monday and nothing arrives. " * 6
    out = to_query("is it open on Sunday?", history=[prev])
    assert out.startswith("I have been trying to verify my business account")
    assert out.endswith(" is it open on Sunday?")
    assert len(out) <= 200 + len(" is it open on Sunday?")


def test_the_carry_limit_counts_the_users_words_not_glossary_expansions():
    g = {
        "SLA": "service level agreement",
        "RPO": "recovery point objective",
        "RTO": "recovery time objective",
        "DR": "disaster recovery",
        "MFA": "multi-factor authentication",
        "SSO": "single sign-on",
    }
    prev = "What are the SLA, RPO, RTO and DR terms with MFA and SSO for the Enterprise Gold plan in Singapore?"
    out = Cleaner(g)("and for Bangkok?", history=[prev])
    assert out.endswith("for the Enterprise Gold plan in Singapore? and for Bangkok?")
    assert "SSO (single sign-on)" in out


@pytest.mark.parametrize(
    "text,expected",
    [
        # English: a pronoun in a short message (≤ 8 words) points back at an earlier turn
        ("is it waterproof?", True),
        ("who directed it?", True),
        ("what was their first album", True),
        ("how do I get there", True),  # there as a place
        # a message of function words only cannot stand alone
        ("how much?", True),
        ("why?", True),
        ("and?", True),
        # a short message with a word of its own is a new question
        ("vitamin d deficiency", False),
        ("price of the pro plan", True),  # "the" in a short lower-case message: measured to pay
        ("is there a fee", False),  # existential there
        ("Is it possible to export data to CSV from the dashboard", False),  # past 8 words
    ],
)
def test_english_trigger_is_a_pronoun_or_a_function_word_follow_up(text, expected):
    assert needs_history(text) is expected


@pytest.mark.parametrize("text", ["is it waterproof?", "how much?"])
def test_a_greeting_opens_a_new_question(text):
    assert needs_history(text, opened=True) is False


def test_short_topic_after_unrelated_history_is_untouched():
    assert (
        to_query("vitamin d deficiency", history=["how do I renew my passport?"])
        == "vitamin d deficiency"
    )
