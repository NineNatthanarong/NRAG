"""Word lists used by :mod:`nrag.rules`. Plain tuples: no data files, nothing to load.

Each list only says *what* filler looks like; *where* it may be removed (message start,
message end, after punctuation, never inside a word) is decided by the regexes in rules.py.
"""

from __future__ import annotations

# --- English ---------------------------------------------------------------------------
# Removed only at the very start: followed by punctuation, the end, a Thai particle or, for a
# bare greeting, one of EN_GREETING_NEXT.
EN_GREETINGS = (
    "hi", "hello", "hey", "hiya", "howdy", "greetings",
    "good morning", "good afternoon", "good evening", "good day",
)
# Optional words that may follow a greeting, only with punctuation after them: "hi there,"
# is a greeting, "hi there is a problem" is not.
EN_GREETING_TAILS = ("there", "team", "all", "everyone", "folks", "support")
# A bare greeting with no punctuation is still a greeting when one of these comes next
# ("hi how do I ..."); "Hey Jude" is not.
EN_GREETING_NEXT = ("how", "what", "why", "when", "where", "which", "who", "i", "i'm", "my", "please")
# ... or one of these with a subject after it ("hi is it possible"). Without one the greeting
# word may be the subject itself ("Hiya does not show caller names", "hello is not defined").
EN_GREETING_AUX = ("can", "could", "would", "will", "do", "does", "did", "is", "are")
EN_GREETING_SUBJ = ("i", "u", "you", "we", "they", "he", "she", "it", "there", "anyone", "anybody",
                    "someone", "somebody", "the", "my", "your", "our", "this", "that")

# Removed at the start. Entries ending in ":" go with whatever follows; the others only
# when the next word starts a question or a noun phrase (see rules._EN_PREAMBLE).
EN_PREAMBLES = (
    "can you tell me", "could you tell me", "can you please tell me",
    "could you please tell me", "would you tell me", "please tell me",
    "i was wondering", "i would like to know", "i'd like to know", "i want to know",
    "i wanted to ask", "i would like to ask", "i'd like to ask",
    "quick question:", "i have a question:", "question:",
    "another question:", "and another question:", "one more question:", "one more thing:",
    "can you help me with", "could you help me with", "i need help with",
    "i have a question", "quick question",
)
# "Dear <these>," opens a letter (Dear Sir/Madam, Dear support team). Any other word may be
# the subject: "Dear Amazon Customer," in a pasted phishing e-mail, "Dear John,".
EN_DEAR_ADDRESSEES = ("sir", "sirs", "madam", "ma'am", "sir/madam", "sir or madam", "team", "support",
                      "admin", "all", "everyone", "customer", "valued", "service", "care", "staff")
# Words that may follow a non-colon preamble for it to be removed.
EN_PREAMBLE_NEXT = (
    "how", "what", "why", "when", "where", "which", "who", "whom", "whose", "if",
    "whether", "about", "the", "my", "our", "your", "a", "an", "is", "are", "can", "do",
    "does",
)

# Removed only at the very end, and only after sentence punctuation (". Thanks!").
EN_THANKS = (
    "thanks", "thank you", "thanks a lot", "thank you so much", "thank you very much",
    "thanks in advance", "thank you in advance", "thanks again", "many thanks",
    "much appreciated", "appreciate it", "thx", "ty", "cheers",
    "thanks so much", "thank u", "thanks for your help", "thank you for your help",
    "thanks for the help", "ok thanks", "okay thanks", "ok thank you",
    "regards", "best regards", "kind regards", "warm regards", "thanks & regards",
    "thanks and regards",
)
# Formal closings: removed at the very end only after a full stop ("Please cancel my subscription.
# Thank you for your time."); after a question they may be what it asks about ("Is it ok to end a
# cover letter like this? Yours sincerely").
# A request or sign-off after the question, removed like EN_THANKS: only at the very end and
# only after sentence punctuation ("Where is my parcel? Please advise."). Elsewhere it may be
# the question ("What does lmk mean", "How do I say please in French?"). Not "please", "pls help"
# or "any help appreciated" for now: with them the benchmark's overlap guard (tests/test_glossary.py)
# fails, and so do the openers "excuse me" and "sorry to bother you".
EN_SIGNOFFS = (
    "pls", "plz", "please help", "plz help", "help please", "help pls",
    "help plz", "please advise", "pls advise", "let me know", "please let me know",
    "pls let me know", "lmk", "tia", "thx in advance", "ty in advance", "tysm", "ty so much",
    "any help is appreciated", "any help would be appreciated",
    "appreciate any help", "appreciate the help", "hope you can help", "hope u can help",
)
EN_CLOSINGS = ("thank you for your time", "thanks for your time", "sincerely", "yours sincerely")
# "Thanks for <these>," at the start is filler, and so is a single lowercase word ("thanks for
# everything!"). Any other "for" clause may name the subject and stays: "Thanks for the update on
# ticket #4821, is there an ETA?", "Thank you for flying Delta, why was my bag fee $35?".
EN_THANKS_FOR = ("the reply", "your reply", "the quick reply", "the fast reply", "the response",
                 "your response", "the quick response", "the help", "your help", "all your help",
                 "all the help", "the info", "the information", "the update", "the answer",
                 "your answer", "the explanation", "your time", "your patience", "getting back to me",
                 "explaining that", "letting me know", "the heads up", "the advice")

# --- Thai ------------------------------------------------------------------------------
# Polite particles: removed at the end of the message or of a clause (before whitespace or
# punctuation), never right after a leading vowel (เ แ โ ใ ไ: เจ้า is a word, not จ้า).
# The compounds นะคะ / นะครับ are deliberately absent: matching them would eat the นะ of
# ชนะ in "ชนะคะ". Only the final particle goes; a leftover นะ is harmless.
TH_PARTICLES = ("ครับผม", "ครับ", "ค่ะ", "คะ", "จ้า", "จ้ะ", "ฮะ")
# Particles that are also a name (จ๊ะ อาร์สยาม, a singer): cut only glued to the message's last
# word (ได้ไหมจ๊ะ); never a greeting's, vocative's or acknowledgement's particle.
TH_PARTICLES_END_ONLY = ("จ๊ะ",)
# Playful spellings, only right after a greeting, opener or thanks and before a space:
# alone, ค่า is a word (ค่าส่ง) and คับ means tight.
TH_PARTICLE_VARIANTS = ("ค่า", "คร้าบ", "ค้าบ", "คับ", "ฮับ", "งับ")
# Words that end like a particle: the particle rule never cuts them. A list, not a rule: as a
# particle จ้า/ฮะ/คะ follows any word. Each entry also shields its ending after any word that
# ends like it (นาฮะ keeps the ฮะ of ทำนาฮะ: a miss).
TH_PARTICLE_WORDS = ("โยคะ", "ราคะ", "โภคะ", "มัคคะ", "ยามาฮะ", "นาฮะ", "ฟาติฮะ",
                     "แสงจ้า", "แดดจ้า", "สว่างจ้า", "เจิดจ้า")

# Removed at the start with a particle after them (not สวัสดีปีใหม่). Bare, a greeting still opens
# a new question but stays: "สวัสดี ภาษาจีน" asks about the word.
TH_GREETINGS = ("สวัสดี", "หวัดดี")
# Calling the agent: filler with a polite particle after it (แอดมินคะ, พี่ครับ). After a greeting
# and its particle the admin always goes (สวัสดีค่ะแอดมิน), the others only at the end or before
# an opener: bare, พี่/น้อง/เจ้าหน้าที่ may be the subject (a sibling, a baby, the officer).
TH_VOCATIVES_AGENT = ("แอดมิน", "พี่แอด")
TH_VOCATIVES = (*TH_VOCATIVES_AGENT, "พี่", "น้อง", "เจ้าหน้าที่")

# Removed at the start, together with an optional softener and particle.
TH_PREAMBLES = (
    "รบกวนสอบถาม", "รบกวนขอสอบถาม", "รบกวนถาม", "ขอสอบถาม", "ขอถาม", "อยากสอบถาม",
    "อยากทราบว่า", "อยากถามว่า",
    "อยากทราบ", "อยากรู้ว่า", "ไม่ทราบว่า", "ขออนุญาตสอบถาม", "ขอรบกวนสอบถาม", "ทักมาสอบถาม",
    "มีเรื่องอยากสอบถาม", "ขอสอบถามเพิ่มเติม", "สอบถามเพิ่มเติม", "สอบถามเรื่อง",
)
# Hesitation openers, only with a space after them (not แบบว่างเปล่า). คือว่า is left out
# for now: with it the benchmark's overlap guard (tests/test_glossary.py) fails.
TH_HESITATIONS = ("แบบว่า",)
TH_SOFTENERS = ("หน่อย", "นิดนึง", "นิดหน่อย", "นะ")
# Openers that are only filler with a softener or particle after them: สอบถามค่ะ is filler,
# สอบถามยอดเงิน (check the balance) is the question.
TH_PREAMBLES_SOFT = ("สอบถาม", "ถาม")

# Removed only at the very end, only after whitespace (not คำขอบคุณ) and with a particle or
# นะ/น้า after them (bare, "คำว่า ขอบคุณ" asks about the word); also closing requests
# ("รบกวนด้วยนะคะ": please see to it).
TH_THANKS = ("ขอบคุณ", "ขอบคุณมาก", "ขอบคุณมากๆ", "ขอบคุณมากเลย", "ขอบคุณล่วงหน้า", "ขอบใจ",
             "ขอบพระคุณ", "รบกวนด้วย", "ฝากด้วย")

# --- History carry-over (rule 5) ----------------------------------------------------------
# A previous turn made only of these (after rules 1-3) carries nothing into the next one.
# Only words that cannot be a turn's content: not oh (OH, Ohio), wow (WoW), nice (Nice), right, bye,
# ดี, เลย (Loei), ฮา, คับ. A phrase whose two halves are both here ("awesome thanks") is
# left to its halves (see rules._ACK_PIECES).
ACKS = ("ok", "okay", "k", "kk", "got it", "cool", "great", "sure", "yes", "yep", "yeah", "no",
        "nope", "alright", "fine", "noted", "understood", "perfect", "lol", "haha", "hahaha",
        "i see", "oh i see", "ah i see", "oh ok", "oh okay", "ah ok", "ah okay", "hmm", "hmmm",
        "makes sense", "that makes sense", "sounds good", "sounds great", "awesome", "gotcha",
        "all right", "i understand", "good to know", "that helps", "that helped", "very helpful",
        "fair enough", "no problem", "no worries", "sure thing", "will do", "yes please",
        "thx a lot", "thanks a ton", "thanks for the info", "thanks for the information",
        "thank you for the info", "thank you for the information", "thanks so much for your help",
        "thank you so much for your help", "thank you very much for your help",
        "โอเค", "ได้", "อ๋อ", "เข้าใจแล้ว", "รับทราบ", "นะ",
        "ได้เลย", "โอเคเลย", "ใช่", "ใช่เลย", "ตกลง", "ไม่เป็นไร", "ดีเลย", "เยี่ยม", "เยี่ยมเลย",
        "อ่อ", "อ้อ", "อืม", "อืมม", "อืมมม", "ฮ่า", "เค", "ค่า", "เข้าใจ", "ทราบแล้ว", "แต๊งกิ้ว",
        "ขอบคุณสำหรับข้อมูล", "รอสักครู่", "อยู่ไหม", "มีใครอยู่ไหม")
# A message containing one of these points back at an earlier turn.
TH_REF_MARKERS = ("อันนั้น", "อันนี้", "ตัวนั้น", "ตัวนี้", "อันเดิม")
EN_REF_MARKERS = ("what about", "how about", "that one", "this one", "the other one")
# Rule 5, English: a pronoun in a short message points back at an earlier turn ("who directed
# it?"); "there" counts as a place only (rules.py drops "is there"). A short message of these
# function words only cannot stand alone ("how much?", "why?").
EN_PRONOUNS = ("it", "its", "they", "them", "their", "this", "that", "these", "those", "he",
               "she", "him", "his", "her")
EN_FUNCTION_WORDS = frozenset((
    "how", "much", "many", "what", "whats", "what's", "when", "where", "why", "who", "which",
    "whom", "whose", "is", "are", "was", "were", "do", "does", "did", "can", "could", "would",
    "should", "will", "may", "might", "the", "a", "an", "of", "for", "to", "in", "on", "at", "by",
    "with", "about", "so", "then", "and", "or", "ok", "okay", "yes", "no", "really", "more",
    "else", "too", "also", "again", "one", "ones"))

# Common English words spelled with a double letter (general English, not taken from any
# benchmark). Rule 1 collapses a stretched run (3+ of a letter) to two letters only when that
# spells one of these, with an -s/-es/-ed/-ing/-er/-ly ending or none: "goooood" -> good,
# "coffeeee" -> coffee; anything else gets one letter ("pleeease" -> please).
EN_DOUBLE_LETTER_WORDS = frozenset({
    "abbreviation", "accelerate", "accent", "accept", "accepted", "access", "accessories",
    "accessory", "accident", "accommodate", "accommodation", "accompany", "accomplish",
    "according", "account", "accounts", "accumulate", "accumulation", "accuracy", "accurate",
    "actually", "add", "added", "addict", "addiction", "adding", "addition", "additional",
    "address", "admission", "admitted", "affair", "affect", "afford", "affordable", "afternoon",
    "aggregate", "aggressive", "agree", "all", "allergic", "allergy", "allow", "allowed", "ally",
    "anniversary", "announce", "announcement", "annoy", "annoying", "annual", "antenna", "app",
    "appear", "appetite", "apple", "apples", "appliance", "application", "applications", "applied",
    "apply", "appointment", "appreciate", "approach", "appropriate", "approval", "approve",
    "approximately", "apps", "arrange", "arrangement", "array", "arrest", "arrival", "arrive",
    "arrow", "assess", "asset", "assets", "assignment", "assist", "assistant", "associate",
    "associated", "assume", "attach", "attached", "attachment", "attack", "attempt", "attend",
    "attention", "attitude", "attorney", "attract", "attractive", "attribute", "baggage", "ball",
    "balloon", "banned", "banner", "barrel", "barrier", "basically", "bathroom", "batteries",
    "battery", "battle", "bazaar", "bedroom", "beef", "beer", "beginner", "beginning", "belly",
    "berries", "berry", "better", "between", "bigger", "biggest", "bill", "billion", "bills",
    "bitter", "bladder", "bleed", "bless", "blizzard", "blogger", "blood", "bluetooth", "book",
    "booking", "books", "boom", "boost", "boot", "booth", "boots", "borrow", "boss", "bottle",
    "bottom", "breed", "broccoli", "bubble", "bubbles", "buddy", "buffer", "bunny", "burrito",
    "business", "butter", "button", "buttons", "buzz", "cabbage", "call", "called", "calls",
    "cannot", "career", "carrier", "carrot", "carry", "cartoon", "cell", "cells", "channel",
    "channels", "cheek", "cheese", "cherry", "chess", "chill", "choose", "cigarette", "cinnamon",
    "class", "classes", "classic", "classroom", "cliff", "coffee", "collect", "collection",
    "college", "comma", "command", "comment", "comments", "commerce", "commercial", "commission",
    "commit", "commitment", "committed", "committee", "common", "communicate", "communication",
    "community", "congress", "connect", "connected", "connection", "cook", "cookie", "cookies",
    "cooking", "cool", "cooler", "cooperate", "coordinate", "copper", "correct", "correctly",
    "corrupt", "cottage", "cotton", "cross", "currency", "current", "currently", "daddy", "deep",
    "degree", "dell", "depression", "differ", "difference", "different", "diffusion", "dinner",
    "discuss", "dizzy", "dollar", "dollars", "door", "doors", "dress", "drill", "drizzle",
    "dropped", "dull", "dummy", "dwell", "effect", "effective", "effects", "efficiency",
    "efficient", "effort", "egg", "eggs", "eighteen", "embarrass", "embassy", "embedded",
    "employee", "employees", "engineer", "engineering", "err", "error", "errors", "especially",
    "essay", "essential", "exaggerate", "exceed", "excess", "express", "expression", "facebook",
    "fall", "falls", "fee", "feed", "feedback", "feel", "feeling", "feels", "fees", "feet",
    "ferry", "fifteen", "fill", "filled", "finally", "fitness", "fizz", "fleet", "flood", "floor",
    "foggy", "follow", "following", "food", "foodpanda", "foods", "fool", "foot", "football",
    "free", "freedom", "full", "fully", "funny", "fuzzy", "gallery", "generally", "getting",
    "glass", "goggles", "good", "goodbye", "goods", "google", "grammar", "grass", "green", "greet",
    "grill", "guarantee", "guess", "hammer", "happen", "happened", "happening", "happiness",
    "happy", "hello", "hidden", "hill", "hmm", "hobbies", "hobby", "hood", "horrible", "horror",
    "hurry", "illness", "immediately", "immense", "immigration", "immune", "immunity",
    "impossible", "impression", "indeed", "inner", "innocent", "install", "intelligence",
    "interrupt", "irregular", "irrelevant", "irritate", "issue", "issues", "jazz", "jelly",
    "jogging", "keep", "keeps", "kerry", "kill", "killed", "kiss", "kitten", "kitty", "knee",
    "ladder", "less", "lesson", "letter", "letters", "lettuce", "literally", "little", "lobby",
    "logged", "logging", "look", "looking", "looks", "loop", "loose", "loss", "lottery", "luggage",
    "mall", "manner", "married", "marry", "mass", "massive", "matter", "mattress", "meet",
    "meeting", "mess", "message", "messages", "messenger", "middle", "million", "mirror", "miss",
    "missed", "missing", "mission", "mood", "moon", "muffin", "narrow", "necessary", "need",
    "needed", "needs", "nissan", "noodle", "noodles", "noon", "nozzle", "nugget", "null",
    "occasion", "occupation", "occupy", "occur", "occurred", "odd", "off", "offer", "offers",
    "office", "officer", "official", "offline", "offset", "offspring", "oppo", "opponent",
    "opportunity", "oppose", "opposite", "overall", "parallel", "pass", "passed", "passenger",
    "passing", "passion", "password", "pattern", "penny", "pepper", "permission", "personnel",
    "pill", "pills", "pizza", "planned", "planner", "poll", "pool", "poor", "possess", "possible",
    "preferred", "press", "pressure", "pretty", "princess", "proceed", "process", "profession",
    "professional", "programme", "programmer", "programming", "progress", "proof", "pudding",
    "puff", "pull", "puppy", "putting", "puzzle", "puzzles", "queen", "questionnaire", "rabbit",
    "really", "recommend", "recommendation", "referee", "referral", "ribbon", "robbery", "roll",
    "roof", "room", "rooms", "root", "rotten", "rubber", "rubbish", "runner", "running", "savvy",
    "scammed", "scammer", "scanner", "school", "schools", "scoop", "screen", "see", "seed",
    "seeds", "seek", "seem", "seems", "seen", "sees", "sell", "selling", "session", "setting",
    "settings", "settle", "settlement", "shampoo", "sheet", "shell", "shipped", "shipping",
    "shoot", "shopee", "shopping", "silly", "sitting", "sixteen", "skiing", "skill", "skills",
    "skinny", "skipped", "sleep", "sleeping", "sleeve", "small", "smaller", "smell", "smooth",
    "soccer", "soon", "sorry", "speech", "speed", "spell", "spill", "spoon", "staff", "stall",
    "steel", "stiff", "still", "stopped", "strawberry", "street", "stress", "struggle", "stubborn",
    "stuff", "submitted", "succeed", "success", "successful", "sudden", "suddenly", "suffer",
    "sufficient", "suggest", "suggestion", "summary", "summer", "summit", "sunny", "supplement",
    "supplements", "supplier", "supply", "support", "supported", "suppose", "suppress", "surround",
    "sweet", "swell", "swimming", "tariff", "tattoo", "teddy", "teen", "teens", "teeth", "tell",
    "tennis", "terrible", "territory", "terror", "thirteen", "three", "till", "tissue", "tobacco",
    "tomorrow", "too", "took", "tool", "tools", "tooth", "totally", "traffic", "transferred",
    "tree", "trees", "trigger", "tummy", "tunnel", "tweet", "twitter", "unless", "upper",
    "usually", "vaccination", "vaccine", "vacuum", "valley", "volunteer", "wall", "warranty",
    "warrior", "watt", "weakness", "wedding", "week", "weekend", "weekly", "weeks", "well",
    "wellness", "whatsapp", "wheel", "will", "winner", "witness", "wood", "wooden", "worried",
    "worry", "wrapped", "wrapper", "written", "yahoo", "yellow", "yummy", "zipper", "zoo", "zoom",
})
