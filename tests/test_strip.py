from __future__ import annotations

import pytest

from nrag import to_document, to_query
from nrag.rules import strip_filler, strip_markup


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("**refund** policy", "refund policy"),
        ("# Title", "Title"),
        ("<b>hi</b> there", "hi there"),
        ("ราคา 😅🙏", "ราคา"),
        ("great👍thanks", "great thanks"),
        ("<br/>hello<br />world", "hello world"),
        ("<p>Hello <b>team</b></p>", "Hello team"),
    ],
)
def test_strip_markup(raw, expected):
    assert strip_markup(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "https://a.com/x?y=1 ไม่เข้า",
        "if a < b and c > d",
        "__init__ error",
        "C# error",
        "F# vs C#",
        "#refund policy",
        "2**10 overflow",
        "vector<int> error",
        "Map<A, B> type",
        "price © 2024 ®",
        "what does <br> do",  # tag names asked about, not markup
        "<div> vs <span>",
        "how to center a <div>",
        "how do I close </div> properly",
        "what's the difference between <b></b> and <strong></strong>",  # empty elements are named
        "why is my <span></span> collapsing",
        "how do I put a <div> inside a <span></span>",
        "why does <span>{x}</span> render nothing",  # JSX: tags next to { or => are code
        "const C: React.FC<P> = () => <div/>",
    ],
)
def test_strip_markup_leaves_alone(text):
    assert strip_markup(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("สวัสดีครับ รบกวนสอบถามหน่อยค่ะ ค่าธรรมเนียมเท่าไหร่คะ", "ค่าธรรมเนียมเท่าไหร่"),
        ("Hello, how do refunds work? Thanks!", "how do refunds work?"),
        ("ได้ไหมครับ แล้วถ้าไม่มีบัตรล่ะคะ", "ได้ไหม แล้วถ้าไม่มีบัตรล่ะ"),
        ("ขอ API key ใหม่ยังไงครับ", "ขอ API key ใหม่ยังไง"),
        ("can you tell me how to reset my password", "how to reset my password"),
        ("Hi there! I have a question: what is the annual fee?", "what is the annual fee?"),
        ("ราคาเท่าไหร่ ขอบคุณครับ", "ราคาเท่าไหร่"),
        ("สวัสดีค่ะ🙏 ส่งของกี่วันคะ", "ส่งของกี่วัน"),
        ("ได้ไหม ครับ", "ได้ไหม"),
        ("ได้ไหมครับ?", "ได้ไหม?"),
        ("ได้ไหมนะคะ", "ได้ไหมนะ"),
        ("เปิดบัญชีได้ไหมครับครับ", "เปิดบัญชีได้ไหม"),
    ],
)
def test_clean_chat(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "คะแนนสอบออกเมื่อไหร่",
        "ทีมไหนชนะ",
        "ใครเป็นเจ้า",
        "hello world program in python",
        "Hilton hotel price",
        "how to write a thank you",
        "วิธีเขียนคำขอบคุณ",
        "สวัสดีปีใหม่ภาษาอังกฤษ",
        "Hi John, how do refunds work?",  # greeting + name: kept, conservative
        "can you tell me apart from my twin",
        "ทรงคุณค่า",  # ends in ค่า, which is a word here
    ],
)
def test_hazards_unchanged(text):
    assert to_query(text) == text


def test_particle_after_word_ending_in_na_keeps_the_word():
    # stripping a compound นะคะ would eat the นะ of ชนะ
    assert to_query("ทีมไหนชนะคะ") == "ทีมไหนชนะ"


def test_all_filler_not_empty():
    """Review Focus #2: stripped to nothing word-like -> the normalized original, never ""."""
    assert to_query("สวัสดีครับ") == "สวัสดีครับ"
    assert to_query("thanks!") == "thanks!"
    assert to_query("🙏") == "🙏"
    assert to_query("Hi!") == "Hi!"
    assert to_query("Hi, I have a question:") == "Hi, I have a question:"
    assert to_query("ครับ ๆ") == "ครับ ๆ"  # ๆ only repeats the particle: not a word on its own
    # ... but filler that a rule keeps on purpose leaves words behind, so the result is partial
    assert to_query("thanks 🙏") == "thanks"  # thanks is stripped only after sentence punctuation
    assert to_query("ขอบคุณนะครับ") == "ขอบคุณนะ"  # Thai thanks only after whitespace; bare นะ stays
    assert to_query("Hi, I have a question") == "I have a question"


def test_strip_filler_is_idempotent():
    q = "สวัสดีครับ รบกวนสอบถามหน่อยค่ะ ค่าธรรมเนียมเท่าไหร่คะ"
    once = strip_filler(q)
    assert strip_filler(once) == once


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("`pip install nrag` fails", "pip install nrag fails"),
        # Quoted or code text is mentioned, not used: its filler is the subject (spec: keep
        # the contents of inline code as they are).
        (
            'อยากให้แชทบอทตอบลงท้ายด้วย "ครับ" แทน "ค่ะ" ต้องตั้งค่าตรงไหน',
            'อยากให้แชทบอทตอบลงท้ายด้วย "ครับ" แทน "ค่ะ" ต้องตั้งค่าตรงไหน',
        ),
        (
            'ตั้งข้อความตอบกลับว่า "สวัสดีค่ะ ยินดีต้อนรับ" ใน LINE OA ยังไงคะ',
            'ตั้งข้อความตอบกลับว่า "สวัสดีค่ะ ยินดีต้อนรับ" ใน LINE OA ยังไง',
        ),
        ("พูดว่า 'สวัสดีครับ' เป็นภาษาญี่ปุ่นยังไง", "พูดว่า 'สวัสดีครับ' เป็นภาษาญี่ปุ่นยังไง"),
        (
            "ร้าน \u201cครับผม คาเฟ่\u201d สาขาอารีย์ เปิดกี่โมงคะ",
            'ร้าน "ครับผม คาเฟ่" สาขาอารีย์ เปิดกี่โมง',
        ),  # curly quotes fold to ASCII
        ('"สวัสดีครับ" แปลว่าอะไร', '"สวัสดีครับ" แปลว่าอะไร'),
        (
            "regex `(ครับ|ค่ะ|คะ)$` ลบคำว่า คะแนน ด้วย ทำไงครับ",
            "regex (ครับ|ค่ะ|คะ)$ ลบคำว่า คะแนน ด้วย ทำไง",
        ),
        # apostrophes are not quotes; filler outside the quotes still goes
        (
            "what's the difference between 'hi' and 'hey' ครับ",
            "what's the difference between 'hi' and 'hey'",
        ),
        ("it's the users' fee ครับ", "it's the users' fee"),
    ],
)
def test_quoted_and_code_text_keeps_its_filler(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        # an emoji named by the word next to it is the subject of the question
        (
            "What does the \U0001f512 icon next to my card mean?",
            "What does the \U0001f512 icon next to my card mean?",
        ),
        (
            "what does the \U0001f64f emoji mean when Thai people text it?",
            "what does the \U0001f64f emoji mean when Thai people text it?",
        ),
        ("อีโมจิ \U0001f64f แปลว่าอะไร", "อีโมจิ \U0001f64f แปลว่าอะไร"),
        ("the \U0001f44d reaction on my post", "the \U0001f44d reaction on my post"),
        # decoration still goes, even when the message talks about icons elsewhere
        ("Hi \U0001f44b how do I change my app icon?", "how do I change my app icon?"),
        ("what does this error mean? \U0001f62d", "what does this error mean?"),
        ("great\U0001f44dthanks", "great thanks"),
    ],
)
def test_emoji_named_as_the_subject_is_kept(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("what does # mean in python", "what does # mean in python"),
        ("เครื่องหมาย # ใน Python ใช้ทำอะไร", "เครื่องหมาย # ใน Python ใช้ทำอะไร"),
        ("## Problem my app crashes", "Problem my app crashes"),
        # "#" before a lowercase word is not a heading: "number of", the # key, the ## operator
        ("# of failed logins before lockout", "# of failed logins before lockout"),
        ("# key not working on my keyboard", "# key not working on my keyboard"),
        ("## operator in C macros", "## operator in C macros"),
        ("should I use <br> or <br />", "should I use <br> or <br />"),  # tags as the subject
        (
            "why does the tokenizer add <s> at the start and </s> at the end",
            "why does the tokenizer add <s> at the start and </s> at the end",
        ),
        ("why is 2**31-1 the max int and not 2**32", "why is 2**31-1 the max int and not 2**32"),
        ("exclude **/node_modules/** in tsconfig", "exclude **/node_modules/** in tsconfig"),
        (
            "def f(self, **kwargs): super().f(**kwargs)",
            "def f(self, **kwargs): super().f(**kwargs)",
        ),
        ("⌘⇧P doesn't open the palette", "⌘⇧P doesn't open the palette"),
        ("how to escape a ` in markdown", "how to escape a ` in markdown"),
        ("**Note:** refunds take 5 days", "Note: refunds take 5 days"),
        ("⌚ watch band size", "watch band size"),
        # music accidentals and check/cross marks are notation, not emoji; ♪ is decoration
        ("B♭ major scale fingering for piano", "B♭ major scale fingering for piano"),
        ("is F♯ the same as G♭", "is F♯ the same as G♭"),
        ("✓ vs ✗ unicode", "✓ vs ✗ unicode"),
        ("ร้านเปิดกี่โมง♪", "ร้านเปิดกี่โมง"),
    ],
)
def test_markup_rule_leaves_subjects_alone(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        # English greetings: elongated, without punctuation before a question, with a tail or a
        # Thai particle; never a file name or the Hello World program
        ("Heyyy, how do I reset my password?", "how do I reset my password?"),
        ("hi how do I reset my password", "how do I reset my password"),
        ("Hi ครับ Netflix ราคาเท่าไหร่", "Netflix ราคาเท่าไหร่"),
        ("hello.py returns ModuleNotFoundError", "hello.py returns ModuleNotFoundError"),
        ("Hello, World! program in Python 3", "Hello, World! program in Python 3"),
        ("Hey Jude chords for ukulele", "Hey Jude chords for ukulele"),
        # what follows a greeting keeps its leading . or -
        ("Quick question: .5 mg or 1 mg for a child?", ".5 mg or 1 mg for a child?"),
        ("สวัสดีค่ะ -18 องศา แช่เนื้อได้นานเท่าไหร่", "-18 องศา แช่เนื้อได้นานเท่าไหร่"),
        ("สวัสดีครับ .NET 8 รองรับ Windows 7 ไหมครับ", ".NET 8 รองรับ Windows 7 ไหม"),
        # ... and an operator or flag glued to what follows keeps its leading : - ! . too
        ("Quick question: := vs = in Go", ":= vs = in Go"),
        ("Hi, --force-with-lease vs --force?", "--force-with-lease vs --force?"),
        ("Hi, != vs !== in JS", "!= vs !== in JS"),
        ("Hello, :hover not working", ":hover not working"),
        ("Hi, ./gradlew build fails", "./gradlew build fails"),
        ("Hi! ... how do I reset my password", "how do I reset my password"),
        # thanks: not inside an identifier, but at the start too
        ("missing translation for common.thanks", "missing translation for common.thanks"),
        ("it works now. thanks!", "it works now."),
        ("Thanks! And how do I cancel my plan?", "And how do I cancel my plan?"),
        ("Thanks for the quick reply! When does the bonus post?", "When does the bonus post?"),
        ("Thanks for your help, how do I cancel?", "how do I cancel?"),
        ("thanks for everything! how do I close my account?", "how do I close my account?"),
        # ... but a "for" clause that names something is content: a ticket, card, airline, product
        (
            "Thanks for the update on ticket #4821, is there an ETA?",
            "Thanks for the update on ticket #4821, is there an ETA?",
        ),
        (
            "Thanks for the replacement card ending 4421, how do I activate it?",
            "Thanks for the replacement card ending 4421, how do I activate it?",
        ),
        (
            "Thank you for flying Delta Air Lines, why was my bag fee $35?",
            "Thank you for flying Delta Air Lines, why was my bag fee $35?",
        ),
        (
            "Thanks for fixing my netflix account, how do I add a profile?",
            "Thanks for fixing my netflix account, how do I add a profile?",
        ),
        ("ขอบคุณค่ะ แล้วไปเกาหลีล่ะคะ", "แล้วไปเกาหลีล่ะ"),
        # Thai words that end like a particle
        ("อยากเรียนโยคะค่ะ", "อยากเรียนโยคะ"),
        ("ยามาฮะ Fino ราคาเท่าไหร่", "ยามาฮะ Fino ราคาเท่าไหร่"),
        ("วิธีดับราคะ ตามหลักพุทธ", "วิธีดับราคะ ตามหลักพุทธ"),
        ("แว่นสำหรับคนตาไม่สู้แสงจ้า", "แว่นสำหรับคนตาไม่สู้แสงจ้า"),
        ("ตั๋วเครื่องบินไปนาฮะ ราคาเท่าไหร่คะ", "ตั๋วเครื่องบินไปนาฮะ ราคาเท่าไหร่"),  # Naha, not นา
        ("ขับรถตอนแดดจ้า ใส่แว่นแบบไหนดีคะ", "ขับรถตอนแดดจ้า ใส่แว่นแบบไหนดี"),
        ("เวลาแดดจ้า ควรทาครีมกันแดด SPF เท่าไหร่", "เวลาแดดจ้า ควรทาครีมกันแดด SPF เท่าไหร่"),
        ("ไฟหน้ารถสว่างจ้า ผิดกฎหมายไหม", "ไฟหน้ารถสว่างจ้า ผิดกฎหมายไหม"),
        ("ดาราเจิดจ้า", "ดาราเจิดจ้า"),
        ("ซูเราะฮ์อัลฟาติฮะ อ่านตอนไหน", "ซูเราะฮ์อัลฟาติฮะ อ่านตอนไหน"),
        ("โภคะ กับ โภคทรัพย์ ต่างกันไหม", "โภคะ กับ โภคทรัพย์ ต่างกันไหม"),
        ("ทุกข์ สมุทัย นิโรธะ มัคคะ คืออะไร", "ทุกข์ สมุทัย นิโรธะ มัคคะ คืออะไร"),
        ("ไปนาฮะครับ", "ไปนาฮะ"),  # ... and a particle after them still goes
        ("แดดจ้าค่ะ", "แดดจ้า"),
        # จ๊ะ closes a question when glued to it; alone it may be a name (จ๊ะ อาร์สยาม, a singer)
        ("ไปวัดใส่กางเกงขาสั้นได้ไหมจ๊ะ", "ไปวัดใส่กางเกงขาสั้นได้ไหม"),
        ("ส่งกี่วันคะ~", "ส่งกี่วัน"),  # a tilde after the particle goes with it
        ("ราคาเท่าไหร่คะ~~ ส่งฟรีไหมคะ~", "ราคาเท่าไหร่ ส่งฟรีไหม"),
        ("git checkout HEAD~ ค่ะ", "git checkout HEAD~"),
        ("จ๊ะ อาร์สยาม เพลงใหม่", "จ๊ะ อาร์สยาม เพลงใหม่"),
        ("เพลงใหม่ของจ๊ะ อาร์สยาม", "เพลงใหม่ของจ๊ะ อาร์สยาม"),  # only the message's last word sheds it
        ("พี่จ๊ะ อาร์สยาม เพลงใหม่", "พี่จ๊ะ อาร์สยาม เพลงใหม่"),
        ("สวัสดีจ๊ะ อาร์สยาม", "สวัสดีจ๊ะ อาร์สยาม"),
        ("เพลงใหม่ของ จ๊ะ อาร์สยาม", "เพลงใหม่ของ จ๊ะ อาร์สยาม"),
        ("เพลงใหม่ของจ๊ะ", "เพลงใหม่ของจ๊ะ"),  # ... nor after ของ/ว่า/ชื่อ, which name it
        ("ตั้งชื่อลูกว่าจ๊ะ", "ตั้งชื่อลูกว่าจ๊ะ"),
        ("ลูกชื่อจ๊ะ", "ลูกชื่อจ๊ะ"),
        ("ไปไหนจ๊ะ", "ไปไหน"),
        # ผม after a greeting is hair when a Thai word follows it
        ("สวัสดีครับผมร่วงหลังโควิด หายเองไหมครับ", "ผมร่วงหลังโควิด หายเองไหม"),
        ("สวัสดีครับผม ราคาเท่าไหร่", "ราคาเท่าไหร่"),
        # stretched particles and greeting variants
        ("สวัสดีครับบ ร้านเปิดกี่โมง", "ร้านเปิดกี่โมง"),
        ("ส่งฟรีไหมครับบ", "ส่งฟรีไหม"),
        ("ราคาเท่าไหร่ครับบบ", "ราคาเท่าไหร่"),
        ("สวัสดีค่า ร้านเปิดกี่โมง", "ร้านเปิดกี่โมง"),
        ("สวัสดีค่าส่งเท่าไหร่", "สวัสดีค่าส่งเท่าไหร่"),  # ค่าส่ง is a word; glued greetings stay
        ("สอบถามค่ะ ส่งต่างประเทศได้ไหมคะ", "ส่งต่างประเทศได้ไหม"),
        ("สอบถามยอดเงินในบัญชี", "สอบถามยอดเงินในบัญชี"),  # a verb with its object
    ],
)
def test_filler_rule_fuzz_cases(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "hi there is a problem with my order",  # existential "there", not an addressee
        "hello there are two charges on my card",
        "hi all my invoices are missing",  # "all" is a quantifier here
    ],
)
def test_addressee_needs_punctuation_after_it(text):
    assert to_query(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # a bare greeting word before a verb with no subject is the subject: an app, an identifier,
        # the word itself, or a phrase to translate
        "Hiya does not show caller names anymore",
        "Hiya is blocking my calls",
        "HEY can't add my custom domain",
        "hello is not defined in my script",
        "hello does not print anything in my python function",
        "Greetings are different in Japan, how do I bow?",
        "hello how are you in spanish",
    ],
)
def test_greeting_word_as_subject_is_kept(text):
    assert to_query(text) == text


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "hi is it possible to change my delivery address",
            "is it possible to change my delivery address",
        ),
        ("hello does anyone know the store hours", "does anyone know the store hours"),
        (
            "hiii is the Hello Kitty plush 30cm back in stock?",
            "is the Hello Kitty plush 30cm back in stock?",
        ),
        (
            "heyyy do you have the oversized hoodie in xxxl?",
            "do you have the oversized hoodie in xxxl?",
        ),
        ("hii can i get my covid booster", "can i get my covid booster"),
        ("hey will my order ship today", "will my order ship today"),
        ("hi how are you, can you help me", "how are you, can you help me"),
    ],
)
def test_greeting_before_a_question_still_goes(text, expected):
    assert to_query(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        # Thai: calling the agent ("admin", "พี่") is filler with a polite particle after it
        ("แอดมินคะ ส่งของกี่วัน", "ส่งของกี่วัน"),
        ("พี่ครับ ร้านเปิดกี่โมง", "ร้านเปิดกี่โมง"),
        ("สวัสดีค่ะแอดมิน ส่งของกี่วัน", "ส่งของกี่วัน"),
        ("แอดมินไม่ตอบแชทเลย", "แอดมินไม่ตอบแชทเลย"),  # the admin is the subject
        ("สวัสดีครับพี่สาวผมอยากสมัครบัตร", "พี่สาวผมอยากสมัครบัตร"),  # sister, not a call
        # after a greeting, a bare พี่/น้อง/เจ้าหน้าที่ may be the subject (a baby, a patient, an officer)
        ("สวัสดีค่ะ น้อง 3 เดือน ไม่ยอมกินนม ทำไงดีคะ", "น้อง 3 เดือน ไม่ยอมกินนม ทำไงดี"),
        ("สวัสดีค่ะ น้อง 2 ขวบ ไข้สูง 39 องศา ทำยังไงดีคะ", "น้อง 2 ขวบ ไข้สูง 39 องศา ทำยังไงดี"),
        ("สวัสดีค่ะน้อง 3 เดือน ไม่ยอมกินนม", "น้อง 3 เดือน ไม่ยอมกินนม"),
        ("สวัสดีครับ เจ้าหน้าที่ ขอเงินใต้โต๊ะ แจ้งที่ไหนครับ", "เจ้าหน้าที่ ขอเงินใต้โต๊ะ แจ้งที่ไหน"),
        (
            "สวัสดีค่ะ เจ้าหน้าที่ ที่สาขาบางนา พูดจาไม่สุภาพ ร้องเรียนได้ที่ไหนคะ",
            "เจ้าหน้าที่ ที่สาขาบางนา พูดจาไม่สุภาพ ร้องเรียนได้ที่ไหน",
        ),
        ("สวัสดีค่ะ พี่ ป่วยติดเตียง ขอรถพยาบาลรับส่งได้ไหมคะ", "พี่ ป่วยติดเตียง ขอรถพยาบาลรับส่งได้ไหม"),
        ("สวัสดีค่ะ น้อง ถามว่าทำไมฟ้าสีฟ้า ตอบยังไงดีคะ", "น้อง ถามว่าทำไมฟ้าสีฟ้า ตอบยังไงดี"),
        ("สวัสดีครับพี่ ร้านเปิดกี่โมงครับ", "พี่ ร้านเปิดกี่โมง"),  # cost: a call to พี่ stays (a miss)
        # ... while the admin, a vocative with its particle, or one before an opener still goes
        ("สวัสดีครับ พี่แอด ส่งของกี่วันครับ", "ส่งของกี่วัน"),
        ("สวัสดีค่ะ พี่คะ ส่งของกี่วันคะ", "ส่งของกี่วัน"),
        ("สวัสดีค่ะ พี่ ขอถามหน่อยค่ะ ส่งของกี่วัน", "ส่งของกี่วัน"),
        ("สวัสดีครับ เจ้าหน้าที่ ขอสอบถามเรื่องภาษีครับ", "เรื่องภาษี"),
        # Thai openers
        ("ไม่ทราบว่าร้านเปิดกี่โมงคะ", "ร้านเปิดกี่โมง"),
        ("ขออนุญาตสอบถามค่ะ ส่งต่างประเทศได้ไหมคะ", "ส่งต่างประเทศได้ไหม"),
        ("สอบถามเรื่องค่าส่งค่ะ", "ค่าส่ง"),
        ("ขอสอบถามเพิ่มเติมค่ะ ผ่อนได้กี่เดือน", "ผ่อนได้กี่เดือน"),
        ("สอบถามเพิ่มเติมนะคะ ผ่อนได้กี่เดือน", "ผ่อนได้กี่เดือน"),
        ("สอบถามเพิ่มเติมเรื่องค่าส่งค่ะ", "เรื่องค่าส่ง"),
        # ... but an opener that is what the question asks about stays: "where can I ask", "about this"
        ("สอบถามเพิ่มเติมได้ที่ไหนคะ", "สอบถามเพิ่มเติมได้ที่ไหน"),
        ("สอบถามเพิ่มเติมได้ที่เบอร์อะไร", "สอบถามเพิ่มเติมได้ที่เบอร์อะไร"),
        ("ขอสอบถามเพิ่มเติมได้ที่ไหนคะ", "ขอสอบถามเพิ่มเติมได้ที่ไหน"),
        ("อยากสอบถามเพิ่มเติมได้ที่ไหน", "อยากสอบถามเพิ่มเติมได้ที่ไหน"),
        ("อยากทราบว่าเพิ่มเติมได้ที่ไหน", "เพิ่มเติมได้ที่ไหน"),  # after ว่า the clause is the question
        ("อยากทราบว่าได้ที่เท่าไหร่", "ได้ที่เท่าไหร่"),
        ("รบกวนสอบถามได้ที่ไหนคะ", "รบกวนสอบถามได้ที่ไหน"),
        ("สอบถามเรื่องนี้หน่อยค่ะ", "สอบถามเรื่องนี้หน่อย"),
        ("สอบถามเรื่องนั้นได้ไหม", "สอบถามเรื่องนั้นได้ไหม"),
        ("สอบถามเรื่องเดิมค่ะ", "สอบถามเรื่องเดิม"),
        # after an opener, ค่า/ฮับ before a Latin name or a number is the noun (fee, value, hub)
        ("สอบถามค่า Ft เดือนนี้ค่ะ", "ค่า Ft เดือนนี้"),
        ("อยากทราบค่า GP ของ LINE MAN คิดกี่เปอร์เซ็นต์คะ", "ค่า GP ของ LINE MAN คิดกี่เปอร์เซ็นต์"),
        ("ไม่ทราบว่าค่า VAT คิดยังไงคะ", "ค่า VAT คิดยังไง"),
        ("อยากรู้ว่าค่า HbA1c ปกติเท่าไหร่", "ค่า HbA1c ปกติเท่าไหร่"),
        ("สอบถามเรื่องค่า GP ค่ะ", "ค่า GP"),
        ("สวัสดีค่ะ อยากทราบค่า PM2.5 วันนี้ค่ะ", "ค่า PM2.5 วันนี้"),
        ("อยากทราบว่าฮับ USB-C ตัวไหนดีครับ", "ฮับ USB-C ตัวไหนดี"),
        ("อยากทราบค่าGP", "ค่าGP"),
        # ... and the playful particle still goes before a Thai word
        ("สอบถามค่า ร้านเปิดกี่โมง", "ร้านเปิดกี่โมง"),
        ("ขอสอบถามค้าบ ส่งกี่วัน", "ส่งกี่วัน"),
        # Thai closers
        ("ช่วยเช็คพัสดุให้หน่อย รบกวนด้วยนะคะ", "ช่วยเช็คพัสดุให้หน่อย"),
        ("ผ่อนได้กี่เดือน ขอบพระคุณค่ะ", "ผ่อนได้กี่เดือน"),
        # English
        ("how do refunds work? thanks so much!", "how do refunds work?"),
        ("how do refunds work? thank u", "how do refunds work?"),
        ("Can you help me with my refund?", "my refund?"),
        ("i need help with my order", "my order"),
        ("can you help me reset my password", "can you help me reset my password"),
    ],
)
def test_research_lexicon_additions(text, expected):
    assert to_query(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("สวัสดีค่ะ แอดมิน โอนเงินผิดบัญชีค่ะ", "โอนเงินผิดบัญชี"),
        ("สวัสดีค่ะ แอดมินไม่ตอบแชทเลย", "แอดมินไม่ตอบแชทเลย"),
        ("ขอบคุณน้าาา เดือนหน้ามีโปรอะไรอีกไหม", "เดือนหน้ามีโปรอะไรอีกไหม"),
        ("ผ่อนได้กี่เดือน ขอบคุณน้า", "ผ่อนได้กี่เดือน"),
        ("แบบว่า แบบฟอร์มขอวีซ่าดาวน์โหลดตรงไหน", "แบบฟอร์มขอวีซ่าดาวน์โหลดตรงไหน"),
        ("แบบว่างเปล่าใช้ยังไง", "แบบว่างเปล่าใช้ยังไง"),
        (
            "Dear Sir/Madam, please stop cheque no. 000412. Regards,",
            "please stop cheque no. 000412.",
        ),
        (
            "Dear support team, any Dear Evan Hansen tickets left?",
            "any Dear Evan Hansen tickets left?",
        ),
        ("Dear Evan Hansen tickets for Saturday", "Dear Evan Hansen tickets for Saturday"),
        # only a generic addressee goes; a brand, name or department may be the subject
        (
            "Dear Amazon Customer, your order has been cancelled. Is this email legit?",
            "Dear Amazon Customer, your order has been cancelled. Is this email legit?",
        ),
        (
            "Dear Billing Department, why was I charged twice?",
            "Dear Billing Department, why was I charged twice?",
        ),
        ("Dear Valued Customer, is this real?", "is this real?"),
        ("Dear Sir or Madam, please close my account.", "please close my account."),
        ("Dear Ma'am, where is my refund?", "where is my refund?"),
        (
            "Kindly share the steps to update my KYC online. Thanks & Regards",
            "Kindly share the steps to update my KYC online.",
        ),
        ("How do I close my account? Best regards", "How do I close my account?"),
    ],
)
def test_heldout_misses(text, expected):
    assert to_query(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        # an emoji asked about is the subject, and then so is every emoji in the message
        ("what does \U0001f64f mean", "what does \U0001f64f mean"),
        ("meaning of \U0001f602 vs \U0001f923", "meaning of \U0001f602 vs \U0001f923"),
        ("\U0001f64f หมายถึงอะไร", "\U0001f64f หมายถึงอะไร"),
        ("ส่งของกี่วันคะ \U0001f64f", "ส่งของกี่วัน"),
        ("ราคาเท่าไหร่คะ^^", "ราคาเท่าไหร่"),
        ("ส่งฟรีไหมคะ ^_^", "ส่งฟรีไหม"),
        ("2^10 เท่ากับเท่าไหร่", "2^10 เท่ากับเท่าไหร่"),
        # ^^ glued to code is code: git's HEAD^^, a regex class
        (
            "what's the difference between HEAD^^ and HEAD~2",
            "what's the difference between HEAD^^ and HEAD~2",
        ),
        ("git reset --hard 3f2a91^^ deleted my work", "git reset --hard 3f2a91^^ deleted my work"),
        ("what does [^^] mean in regex", "what does [^^] mean in regex"),
        ("`HEAD^^^` vs master^^", "HEAD^^^ vs master^^"),
        ("ขอบคุณค่ะ^^ ส่งไหม", "ส่งไหม"),
        ("ส่งฟรีไหมคะ?^^", "ส่งฟรีไหม?"),  # after sentence punctuation it is an emoticon
        # a link keeps its target
        (
            'why does <a href="/api/v2/users">Users</a> return 404',
            "why does /api/v2/users Users return 404",
        ),
        # ~~ is strikethrough only away from letters of any script
        ("주문했는데~~아직 안 왔어요~~", "주문했는데~~아직 안 왔어요~~"),
        ("~~old price~~ new price 990", "old price new price 990"),
        # นะ after an opener only before a particle, a space or the end
        ("อยากทราบว่านะโมตัสสะสวดตอนไหน", "นะโมตัสสะสวดตอนไหน"),
        ("รบกวนสอบถามนะคะ ส่งกี่วัน", "ส่งกี่วัน"),
        # a question about the words themselves keeps them
        ("สวัสดี ภาษาจีนพูดว่าอะไร", "สวัสดี ภาษาจีนพูดว่าอะไร"),
        ("อยากทราบว่า สวัสดี ภาษาญี่ปุ่นพูดว่าอะไร", "อยากทราบว่า สวัสดี ภาษาญี่ปุ่นพูดว่าอะไร"),
        # ... and with no hint word: a greeting or thanks with no particle may be the word asked about
        ("สวัสดี ภาษาญี่ปุ่นว่ายังไง", "สวัสดี ภาษาญี่ปุ่นว่ายังไง"),
        ("สวัสดี ภาษาเกาหลีพูดยังไง", "สวัสดี ภาษาเกาหลีพูดยังไง"),
        ("สวัสดี หมายถึงอะไรคะ", "สวัสดี หมายถึงอะไร"),
        ("สวัสดี มีความหมายว่าอะไร", "สวัสดี มีความหมายว่าอะไร"),
        ("หวัดดี เป็นคำไม่สุภาพไหม", "หวัดดี เป็นคำไม่สุภาพไหม"),
        ("สวัสดี ภาษาจีน", "สวัสดี ภาษาจีน"),
        ("คำว่า ขอบคุณ", "คำว่า ขอบคุณ"),
        ("ภาษาจีน ขอบคุณ", "ภาษาจีน ขอบคุณ"),
        ("ภาษาใต้ ขอบคุณ", "ภาษาใต้ ขอบคุณ"),
        ("ภาษาลาว ขอบใจ", "ภาษาลาว ขอบใจ"),
        ("ภาษาเหนือ คำว่า ขอบคุณ", "ภาษาเหนือ คำว่า ขอบคุณ"),
        ("ทำไมผู้ใหญ่ชอบพูดคำว่า ขอบใจ", "ทำไมผู้ใหญ่ชอบพูดคำว่า ขอบใจ"),
        ("สติกเกอร์ไลน์ ขอบคุณ", "สติกเกอร์ไลน์ ขอบคุณ"),
        ("ตู้ ATM ถอนได้ ฝากด้วย", "ตู้ ATM ถอนได้ ฝากด้วย"),  # deposit too, not "please see to it"
        ("ซื้อของขวัญให้น้า การ์ดเขียนว่า ขอบคุณน้า", "ซื้อของขวัญให้น้า การ์ดเขียนว่า ขอบคุณน้า"),  # the card's text
        ("หวัดดี ร้านเปิดกี่โมง", "หวัดดี ร้านเปิดกี่โมง"),  # cost: bare filler stays (a miss)
        ("ร้านเปิดกี่โมง ขอบคุณ", "ร้านเปิดกี่โมง ขอบคุณ"),
        ("ตู้นี้ถอนได้ไหมคะ ฝากด้วย", "ตู้นี้ถอนได้ไหม ฝากด้วย"),  # deposit too: only ขอบ- thanks goes bare
        ("ส่งกี่วันคะ ขอบคุณ", "ส่งกี่วัน"),  # ... but after a closed clause a bare thanks goes
        ("ส่งกี่วันคะ thank you ค่ะ", "ส่งกี่วัน"),  # code-mixed thanks after a closed Thai clause
        ("ราคาเท่าไหร่ครับ thx ครับ", "ราคาเท่าไหร่"),
        ("ส่งกี่วัน? Thanks ค่ะ", "ส่งกี่วัน?"),
        ("เพลง thank you ของ Dido", "เพลง thank you ของ Dido"),
        ("ขอเพลง thank you ค่ะ", "ขอเพลง thank you"),  # not after a closed clause: may be the title
        # after a Thai particle a capital is typed on purpose: a title, a name or the word asked about
        ("เปิดเพลงค่ะ Thank You", "เปิดเพลง Thank You"),
        ("ร้านชื่ออะไรคะ Cheers", "ร้านชื่ออะไร Cheers"),
        ("ลงท้ายอีเมลยังไงดีคะ Best regards", "ลงท้ายอีเมลยังไงดี Best regards"),
        ("ราคาเท่าไหร่? ขอบคุณมากๆ", "ราคาเท่าไหร่?"),
        (
            "Translate to Thai: I received your package. Thank you.",
            "Translate to Thai: I received your package. Thank you.",
        ),
        (
            "Translate to Japanese: Where is the train station? Thank you.",  # the passage ends in "?"
            "Translate to Japanese: Where is the train station? Thank you.",
        ),
        (
            "Is this sign-off too stiff for a client email? Kind regards",
            "Is this sign-off too stiff for a client email? Kind regards",
        ),
        # a formal closing goes only after a full stop: after a question it may be what is asked about
        (
            "Is it ok to end a cover letter like this? Yours sincerely",
            "Is it ok to end a cover letter like this? Yours sincerely",
        ),
        (
            "Should there be a comma after it? Sincerely",
            "Should there be a comma after it? Sincerely",
        ),
        (
            "Is it rude to end an email with this? Thank you for your time.",
            "Is it rude to end an email with this? Thank you for your time.",
        ),
        (
            "How formal is this closing? Thanks for your time!",
            "How formal is this closing? Thanks for your time!",
        ),
        (
            "Formal email sign-off: Best regards vs. Thanks",
            "Formal email sign-off: Best regards vs. Thanks",
        ),
        (
            "Regards, or Best regards, which sign off is better?",
            "Regards, or Best regards, which sign off is better?",
        ),  # "sign off" as well as "sign-off"
        (
            "Kind regards, is this too formal for a first email?",
            "Kind regards, is this too formal for a first email?",
        ),  # nobody opens with regards
        (
            "Hi, or Dear, for a cover letter?",
            "Hi, or Dear, for a cover letter?",
        ),  # openers compared with "or"
        ("Good morning, or Good afternoon at 12pm?", "Good morning, or Good afternoon at 12pm?"),
        ("Hi! can you turn the design off? Thanks!", "can you turn the design off?"),
        ("Hi! Oracle or Postgres for a small shop?", "Oracle or Postgres for a small shop?"),
        (
            "Good morning, good afternoon, good evening: when to use each?",
            "Good morning, good afternoon, good evening: when to use each?",
        ),
        ("สวัสดีค่ะ หรือ สวัสดีคะ เขียนแบบไหนถูก", "สวัสดีค่ะ หรือ สวัสดีคะ เขียนแบบไหนถูก"),
        (
            "เขียนแบบไหนถูก ไหมคะ หรือ ไหมค่ะ",
            "เขียนแบบไหนถูก ไหมคะ หรือ ไหมค่ะ",
        ),  # the last particle is compared
        ("สะกดแบบไหนถูก ได้ไหมคะ หรือ ได้ไหมค่ะ", "สะกดแบบไหนถูก ได้ไหมคะ หรือ ได้ไหมค่ะ"),
        ("สะกดแบบไหนถูก ไหมคะ หรือไหมค่ะ", "สะกดแบบไหนถูก ไหมคะ หรือไหมค่ะ"),
        ("ค่ะ กับ คะ ใช้ต่างกันยังไง", "ค่ะ กับ คะ ใช้ต่างกันยังไง"),
        ("นะคะ กับ นะค่ะ อันไหนถูก", "นะคะ กับ นะค่ะ อันไหนถูก"),
        ("ไหมคะ กับ ไหมค่ะ ต่างกันยังไง", "ไหมคะ กับ ไหมค่ะ ต่างกันยังไง"),  # the same word, two particles
        ("ได้ไหมคะ หรือ ได้ไหมค่ะ อันไหนถูก", "ได้ไหมคะ หรือ ได้ไหมค่ะ อันไหนถูก"),
        ("ไหมคะ หรือไหมค่ะ", "ไหมคะ หรือไหมค่ะ"),
        ("ส่งได้ไหมคะ หรือส่งได้แค่ในประเทศคะ", "ส่งได้ไหม หรือส่งได้แค่ในประเทศ"),  # two questions
        ("difference between ครับ and ค่ะ", "difference between ครับ and ค่ะ"),
        # a free-standing particle after a word that names it (ว่า, พูด, ลงท้ายด้วย) is mentioned
        ("ผู้ชายพูด ค่ะ ได้ไหม", "ผู้ชายพูด ค่ะ ได้ไหม"),
        ("ลงท้ายด้วย จ้ะ สุภาพไหม", "ลงท้ายด้วย จ้ะ สุภาพไหม"),
        ("ลูกค้าตอบว่า ครับ แล้ววางสายไป", "ลูกค้าตอบว่า ครับ แล้ววางสายไป"),
        (
            "what is the difference between ขอบคุณ and ขอบใจ",
            "what is the difference between ขอบคุณ and ขอบใจ",
        ),
        # ... while ordinary questions still lose their filler
        ("สวัสดีค่ะ แอปนี้มีภาษาไทยไหมคะ", "แอปนี้มีภาษาไทยไหม"),
        (
            "Hi! What's the difference between the Basic and Pro plans? Thanks!",
            "What's the difference between the Basic and Pro plans?",
        ),
        ("บัตรเดบิตกับบัตรเครดิตต่างกันยังไงคะ", "บัตรเดบิตกับบัตรเครดิตต่างกันยังไง"),
        ("ราคาเท่าไหร่คะ และส่งฟรีไหมคะ", "ราคาเท่าไหร่ และส่งฟรีไหม"),
        ("หวัดดีครับ ร้านเปิดกี่โมง", "ร้านเปิดกี่โมง"),
        ("ราคาเท่าไหร่ ขอบคุณนะ", "ราคาเท่าไหร่"),
        ("ราคาเท่าไหร่ ฝากด้วยนะคะ", "ราคาเท่าไหร่"),
        ("ส่งของกี่วัน ขอบคุณมากค่ะ", "ส่งของกี่วัน"),
    ],
)
def test_fuzz_batch_4(text, expected):
    assert to_query(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("เคลมตรงได้ไหมคะ หรือต้องสำรองจ่ายก่อน", "เคลมตรงได้ไหม หรือต้องสำรองจ่ายก่อน"),  # clause "or"
        ("ขอบคุณภาษาเกาหลีพูดว่าอะไรคะ", "ขอบคุณภาษาเกาหลีพูดว่าอะไร"),
        (
            "git push ขึ้น ! [rejected] main -> main (fetch first) แปลว่าอะไรครับ",
            "git push ขึ้น ! [rejected] main -> main (fetch first) แปลว่าอะไร",
        ),
        ("how do you say 'thank you' in Thai? thanks!", "how do you say 'thank you' in Thai?"),
        ("ผู้หญิงต้องพูดว่า ค่ะ หรือ คะ", "ผู้หญิงต้องพูดว่า ค่ะ หรือ คะ"),
        ("ข้อความนี้แปลว่าอะไรคะ", "ข้อความนี้แปลว่าอะไร"),
        ("คำนี้สะกดถูกหรือเปล่าคะ", "คำนี้สะกดถูกหรือเปล่า"),
        ("โยคะ หรือ พิลาทิส ภาษาอังกฤษเขียนยังไงคะ", "โยคะ หรือ พิลาทิส ภาษาอังกฤษเขียนยังไง"),
    ],
)
def test_language_questions_still_lose_their_closing_filler(text, expected):
    assert to_query(text) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("How do I reset my password? Thanks in advance. Cheers!", "How do I reset my password?"),
        ("Where is my order? Thanks! Best regards", "Where is my order?"),
        ("ลืมรหัสผ่านต้องทำยังไงคะ ขอบคุณค่ะ ขอบคุณมากค่ะ", "ลืมรหัสผ่านต้องทำยังไง"),
        (
            "Who sang Thank You? Thanks!",
            "Who sang Thank You?",
        ),  # the title is not after punctuation
        (
            "Please cancel my subscription. Thank you for your time.",
            "Please cancel my subscription.",
        ),
        (
            "Please send my records for Jan-Jun 2026. Sincerely,",
            "Please send my records for Jan-Jun 2026.",
        ),
        # a thanks word the question is about stays under the closing thanks after it
        ("เนื้อเพลง ขอบคุณ ขอบคุณครับ", "เนื้อเพลง ขอบคุณ"),
        ("ภาษาเกาหลี ขอบคุณ ขอบคุณค่ะ", "ภาษาเกาหลี ขอบคุณ"),
        ("คำว่า ขอบใจ ขอบคุณครับ", "คำว่า ขอบใจ"),
        ("สติกเกอร์ ขอบคุณ ขอบคุณค่ะ", "สติกเกอร์ ขอบคุณ"),
        ("ทำไมคนไทยชอบพูด ขอบคุณ ขอบคุณค่ะ", "ทำไมคนไทยชอบพูด ขอบคุณ"),
        ("เพลง ขอบใจ ขอบคุณครับ", "เพลง ขอบใจ"),
        ("ภาษาจีน ขอบใจ. Thanks ขอบคุณครับ", "ภาษาจีน ขอบใจ."),
    ],
)
def test_stacked_closing_thanks_go_in_one_call(raw, expected):
    assert to_query(raw) == expected
    assert to_query(to_query(raw)) == to_query(raw)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("How do I reset my password? help pls", "How do I reset my password?"),
        ("Why was I charged twice? Please let me know", "Why was I charged twice?"),
        ("Can I return opened shoes? tia", "Can I return opened shoes?"),
        ("Is the API rate limited? Any help is appreciated!", "Is the API rate limited?"),
        ("Where is my parcel? Please advise.", "Where is my parcel?"),
        ("My card was declined. Hope you can help", "My card was declined."),
        ("Cancel my order. Please help!", "Cancel my order."),
        ("Does it ship to Canada? tysm", "Does it ship to Canada?"),
    ],
)
def test_a_request_or_sign_off_after_the_question_goes(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "What does lmk mean in a text",
        "How do I say please in French?",
        "Please help me find the claim form",
        "Can I write tia in a formal email?",
        "Help pls",  # nothing else: the message stays whole
        # an abbreviation's period is not the end of a sentence: what follows is the subject
        "Dr. Tia",
        "i.e. TIA",
        "e.g. Let Me Know",
        "a.k.a. LMK",
        "Mrs. Tia Carrere",
        "St. Tia",
    ],
)
def test_a_request_word_that_is_the_question_stays(text):
    assert to_query(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("hi there how do I reset my password", "how do I reset my password"),
        ("hello everyone what is the best index fund", "what is the best index fund"),
        ("hey everyone can I pay with PromptPay", "can I pay with PromptPay"),
        ("hi team is it possible to split the bill", "is it possible to split the bill"),
    ],
)
def test_an_opener_before_a_question_goes(raw, expected):
    assert to_query(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "hello there how are you in spanish",
        "Hey There Delilah chords",
        "hi all my invoices are missing",  # "all my invoices" is the subject
        "hello there is a typo on the invoice",
    ],
)
def test_an_opener_that_is_the_subject_stays(text):
    assert to_query(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Chronic Headaches aaaaand Pork", "Chronic Headaches and Pork"),  # starts with its run
        ("a high-faaaaat meal", "a high-fat meal"),  # next to a hyphen
        ("WHYYYY is it slow", "WHY is it slow"),  # capitals
        ("yyyy-MM-dd vs YYYY-MM-dd", "yyyy-MM-dd vs YYYY-MM-dd"),  # only the run: a format
        ("#fff vs #ffffff in CSS", "#fff vs #ffffff in CSS"),  # a colour
        ("see https://aaaa.example.com/bbbbb", "see https://aaaa.example.com/bbbbb"),
        ("ราคาาาาาา เท่าไหร่", to_query("ราคาาาาาา เท่าไหร่")),  # Thai: rule 1's job
    ],
)
def test_runs_of_four_left_by_rule_1_collapse_in_the_query(raw, expected):
    assert to_query(raw) == expected


def test_runs_stay_in_documents():
    assert to_document("aaaaand") == "aaaaand"
