"""Word variants for ``Index(variants=True)``: English word families that a stemmer leaves apart
("obtain" and "obtainable", "write" and "wrote", "destroy" and "destruction"), and words one
typing slip apart.

``ENDINGS`` holds pairs of endings, "x/y": a stem ending in x and the same stem ending in y
instead are often one family. They were counted over the derivational links of WordNet 3.0
(Copyright 2006 by Princeton University, used under the WordNet license); only the endings
are here, not the words. ``IRREGULAR`` was written by hand, one family per "|".
"""

from __future__ import annotations

from collections.abc import Container
from functools import lru_cache
from string import ascii_lowercase

MIN_BASE = 4  # letters the two stems must share before the ending
MIN_TYPO = 5  # letters a word needs before it may be taken for a misspelling
MAX_ENDING = 10
ENDINGS = (
    "/a /abl /ac /aci /acular /ad /aean /ag /aic /al /alar /aldom /ali /alian /alis /alist "
    "/alli /alship /ament /an /anc /anceship /ant /anti /antship /ar /ard /ari /arian /ast "
    "/at /ate /ated /atel /ati /ationalist /ationist /ationship /atis /atist /ativ /atori "
    "/atorship /atri /atur /away /bed /ber /beri /bi /c /catori /ci /cian /ct /d /dabl "
    "/danc /der /di /dist /dom /e /ea /eabl /eal /ean /eat /ed /edi /edom /eering /eia "
    "/eian /eist /eiz /el /elet /eli /elist /em /ement /enc /ent /ented /enti /entiari "
    "/entist /entship /eous /ept /er /eri /erian /eris /erist /erli /ership /eship /esi "
    "/esian /et /ett /eum /ex /ey /f /farian /fer /fi /fur /g /gag /gard /gari /gart /ge "
    "/ged /ger /geri /gi /gist /h /hood /i /ia /iac /ial /ian /iari /ibl /ic /icatori "
    "/ician /icin /icis /icist /icit /icon /icus /id /ifi /ik /il /in /inarian /ing /inian "
    "/inis /ion /ionalis /ionalist /ionari /ionis /ionist /ionship /ior /iot /is /ish /ism "
    "/ismat /ison /ist /istan /istri /it /itari /itarian /iti /itor /itori /itur /ium /iv "
    "/ivis /ivist /ix /iz /izing /k /ker /ki /l /la /lab /lac /lar /lari /latori /le /ler "
    "/leri /lership /let /li /lian /lik /ling /lion /list /lol /lor /lum /m /mat /matis "
    "/matori /ment /mentalis /mentari /mer /mi /n /ner /neri /ness /ni /nian /nist /o "
    "/olatri /olog /on /or /ori /orship /os /osi /ot /ous /p /pag /per /pi /pt /r /rer /ri "
    "/rian /rior /s /ship /si /sian /sion /sm /sori /ss /st /ster /t /tan /te /ted /ter /th "
    "/ti /tian /tic /ting /tis /tist /tor /tori /tri /tur /u /ual /ualis /uari /uat /ul "
    "/ular /um /uous /ur /us /vian /worthi /x /xion /y /yer /ysi /z /zer a/c a/e a/ean a/i "
    "a/ian a/ic a/ifi a/is a/ist a/ous a/st a/t a/ul a/ular ac/ici ac/um ah/et ain/ent "
    "ain/enuous ain/nant aiss/oitr ak/ech al/er al/ism al/iti al/latori al/on al/um al/us "
    "an/ia an/ida an/on an/onia an/sia an/um an/us and/ish ar/ear ar/osi ar/um ar/us "
    "ari/ist ari/nium at/ent at/er at/ia at/ifi at/in at/tat at/tit at/um at/us ati/ess "
    "au/let av/ft ay/egian b/pt b/ption b/v bin/abin bishop/episcop bishop/iepiscop bl/il "
    "bl/mor bl/morean bl/nc c/ant c/d c/fi c/k c/n c/on c/ous c/qu c/ria c/se c/sh c/si "
    "c/sm c/st c/stician c/stri c/t c/ti c/tian c/tist c/tori c/um c/x ce/tial ced/decessor "
    "ci/tist ci/tori cin/nal ct/guish ct/xi ct/xia ct/xion d/as d/fi d/s d/sor d/sori d/ss "
    "d/t d/y deacon/idiacon e/abl e/ac e/aean e/ag e/aic e/al e/anist e/ar e/ard e/ari e/at "
    "e/i e/ial e/iari e/ibl e/ic e/ier e/ifer e/ifi e/ig e/ilar e/ilari e/in e/inalis e/ing "
    "e/ion e/ior e/ious e/is e/ist e/iti e/iz e/lor e/ner e/oid e/or e/ot e/ous e/ual "
    "e/ular e/ur ea/aean ean/aeus ean/ian ear/arit ect/icion ed/dal ed/dur ed/ss ed/ssor "
    "edenta/identist een/onian eg/oy eiv/ipi ek/cian el/oel el/uls em/mpt em/mptori en/ain "
    "en/in en/net en/nic en/oni en/ur en/yn en/yni ep/ipit er/air er/ard er/ber er/it "
    "er/ral er/ranc er/rant er/rat er/re er/ri er/ric er/rous eri/ifi ertherm/othermia "
    "esi/ist eut/ist ew/aic ew/aist ex/ic ey/ati ey/iness f/v fi/ent fi/moni fi/on fi/sm "
    "fi/ti fi/tud fi/um ft/ve g/ct g/ctur g/ici g/iciari g/s g/t g/x gi/agu gi/ic "
    "gow/wegian h/arian h/n h/t hest/unian i/aci i/act i/actori i/al i/an i/ari i/ent "
    "i/eous i/et i/etician i/eut i/ey i/l i/nium i/t i/tic i/u i/y i/yan i/yd i/yhood "
    "i/yist i/yship ia/ot ian/endom ic/edi ic/eri ic/etian ic/eus ic/on ic/os ic/ri ic/us "
    "icular/yculus id/or ifi/ogen ig/ect il/li il/liat im/matori in/ain in/ens in/eous "
    "in/natori in/nn in/nular in/on ion/ori ir/ral ir/rean ir/rian ir/rist is/on is/ti "
    "is/um is/us is/ysi ish/ochi isorb/osorpt it/ctifi it/esc it/ut iti/ous ium/ous iv/pt "
    "iv/ptor k/ic k/s k/tion l/al l/dom l/elean l/elian l/ifi l/il l/ilist l/m l/ol l/olari "
    "l/r l/ra l/t l/ul l/ular l/ulari l/ulist l/ur loway/wegian m/al m/im m/t m/tic "
    "mer/numer n/fi n/in n/log n/r n/s n/t n/und n/us n/z nd/ss nic/knick nul/ulis o/al "
    "o/an o/et o/ian o/ic o/in o/ist o/iv o/st oin/unct oin/unctur oit/aiss ol/last on/ti "
    "on/ur on/uris ool/udlian or/ari or/elag or/ifi or/ionist or/ur ot/ati ounc/unci "
    "ounc/unciatori oy/uct qu/can qu/cian qu/cut r/ar r/er r/eri r/ir r/or r/s r/sit r/t "
    "r/ur r/uris r/w rhin/hinian ri/tur s/al s/an s/ral s/rifi s/t s/ti s/um s/us s/x "
    "sh/tori sh/tur si/tic si/tis si/tist si/us sia/tist sin/tic t/bl t/ci t/fi t/hi t/ia "
    "t/nc t/nt t/on t/prud t/sh t/si t/sia t/ss t/st t/ut t/v t/z ter/yrac ti/abl u/al "
    "ul/nul um/ari um/ast um/ifi um/ist um/oid um/ous und/ound und/sitori ur/iari ur/icul "
    "urten/ertain us/ari us/ean us/eric us/ial us/ian us/ist us/ous ut/ish v/batori v/ut "
    "w/vian x/an x/ct x/cti x/ctician xi/ctic y/di y/ian y/is y/ist y/it y/itist y/itur "
    "y/jan y/tari z/si z/sm z/st "
)
IRREGULAR = (
    "be been was were are is am | begin began begun | bend bent | bind bound | bite bit "
    "bitten | bleed bled | blow blew blown | break broke broken | breed bred | bring "
    "brought | build built | burn burnt | buy bought | catch caught | choose chose chosen | "
    "come came | cling clung | creep crept | deal dealt | dig dug | do did done | draw drew "
    "drawn | dream dreamt | drink drank drunk | drive drove driven | eat ate eaten | fall "
    "fell fallen | feed fed | feel felt | fight fought | find found | flee fled | fly flew "
    "flown | forbid forbade forbidden | forget forgot forgotten | forgive forgave forgiven "
    "| freeze froze frozen | get got gotten | give gave given | go went gone | grind ground "
    "| grow grew grown | hang hung | have had has | hear heard | hide hid hidden | hold "
    "held | keep kept | know knew known | lay laid | lead led | lean leant | leap leapt | "
    "learn learnt | leave left | lend lent | lie lay lain | light lit | lose lost loss | "
    "make made | mean meant | meet met | mistake mistook mistaken | overcome overcame | pay "
    "paid | ride rode ridden | ring rang rung | rise rose risen | run ran | say said | see "
    "saw seen | seek sought | sell sold sale | send sent | shake shook shaken | shine shone "
    "| shoot shot | show shown | shrink shrank shrunk | sing sang sung song | sink sank "
    "sunk | sit sat | sleep slept asleep | slide slid | speak spoke spoken speech | spend "
    "spent | spin spun | spring sprang sprung | stand stood | steal stole stolen | stick "
    "stuck | sting stung | strike struck stricken | swear swore sworn | sweep swept | swell "
    "swollen | swim swam swum | swing swung | take took taken | teach taught | tear tore "
    "torn | tell told | think thought | throw threw thrown | undergo underwent undergone | "
    "understand understood | wake woke woken | wear wore worn | weave wove woven | weep "
    "wept | win won | wind wound | withdraw withdrew withdrawn | write wrote written | man "
    "men | woman women | child children | foot feet | tooth teeth | goose geese | mouse "
    "mice | louse lice | person people | wife wives | life lives live | half halves | knife "
    "knives | leaf leaves | wolf wolves | shelf shelves | self selves | thief thieves theft "
    "| calf calves | loaf loaves | ox oxen | die death dead | datum data | good better best "
    "| bad worse worst | many more most | little less least | far further farther furthest "
    "| high height | long length | strong strength | wide width | broad breadth | deep "
    "depth | hot heat | proud pride | give gift | weigh weight | fly flight | see sight | "
    "choose choice | believe belief | prove proof | grow growth | bear born birth bore | "
    "destroy destruction | receive receipt reception | deceive deception deceit | perceive "
    "perception | conceive conception | describe description | prescribe prescription | "
    "subscribe subscription | absorb absorption | sum summary | solve solution | resolve "
    "resolution | dissolve dissolution | evolve evolution | revolve revolution | explain "
    "explanation | maintain maintenance | retain retention | obtain obtainment | detain "
    "detention | contain container content | assume assumption | consume consumption | "
    "presume presumption | resume resumption | produce product production | reduce "
    "reduction | induce induction | deduce deduction | introduce introduction | decide "
    "decision | divide division | provide provision | exclude exclusion | include inclusion "
    "| conclude conclusion | invade invasion | persuade persuasion | expand expansion | "
    "extend extension | expose exposure | succeed success | proceed procedure process | "
    "exceed excess | permit permission | admit admission | submit submission | transmit "
    "transmission | emit emission | omit omission | compel compulsion | expel expulsion | "
    "repeat repetition | compete competition | analyze analysis | diagnose diagnosis | "
    "synthesize synthesis | hypothesize hypothesis | paralyze paralysis | apply application "
    "| multiply multiplication | imply implication | marry marriage | carry carriage | vary "
    "variation variety | deny denial | try trial | rely reliance | comply compliance | "
    "clear clarity | poor poverty | free freedom | wise wisdom | young youth | true truth | "
    "warm warmth | able ability | sick sickness | france french | spain spanish | greece "
    "greek | wales welsh | holland dutch | britain british | europe european | china "
    "chinese | japan japanese | thailand thai "
)


@lru_cache(maxsize=1)
def _endings() -> dict[str, tuple[str, ...]]:
    by: dict[str, set[str]] = {}
    for pair in ENDINGS.split():
        a, b = pair.split("/")
        by.setdefault(a, set()).add(b)
        by.setdefault(b, set()).add(a)
    return {a: tuple(sorted(bs)) for a, bs in by.items()}


@lru_cache(maxsize=1)
def _irregular() -> dict[str, set[str]]:
    from .retrieve import STOP, _stem

    out: dict[str, set[str]] = {}
    for group in IRREGULAR.split("|"):
        stems = {_stem(w) for w in group.split() if w not in STOP}
        for s in stems:
            out.setdefault(s, set()).update(stems - {s})
    return out


def family(stem: str, vocab: Container[str]) -> list[str]:
    """The other stems in ``vocab`` that look like the same word family, sorted."""
    out = {s for s in _irregular().get(stem, ()) if s in vocab}
    if stem.isalpha():
        endings = _endings()
        for n in range(min(MAX_ENDING, len(stem) - MIN_BASE) + 1):
            base = stem[: len(stem) - n]
            out.update(base + b for b in endings.get(stem[len(base) :], ()) if base + b in vocab)
    return sorted(out)


def near(word: str, stem: str, vocab: Container[str]) -> list[str]:
    """The stems in ``vocab`` one edit away from the word or from its stem (a letter dropped,
    added, replaced, or two neighbours swapped), sorted; [] for short or non-English words."""
    if len(word) < MIN_TYPO or not (word.isascii() and word.isalpha()):
        return []
    out: set[str] = set()
    for w in {word, stem}:
        for i in range(len(w) + 1):
            a, b = w[:i], w[i:]
            edits = [a + c + b for c in ascii_lowercase]
            if b:
                edits += [a + c + b[1:] for c in ascii_lowercase]
                edits.append(a + b[1:])
            if len(b) > 1:
                edits.append(a + b[1] + b[0] + b[2:])
            out.update(e for e in edits if len(e) > 2 and e in vocab)
    return sorted(out)
