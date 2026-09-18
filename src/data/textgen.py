"""Review text generation for the synthetic corpus and the §8.1 injection pool.

Three registers, deliberately separable by the linguistic family:

``organic``
    Varied sentence shapes, concrete particulars (durations, measurements, model
    numbers), first-person, occasional typos, sentiment that tracks the rating
    including the hedged middle. High burstiness in token surprisal.

``ring``
    Coordinated shill copy. Every member of a ring paraphrases one seed
    template, so the reviews are near-duplicates of each other rather than of
    the corpus at large — this is what the relational family is built to catch.

``machine``
    LLM-flavoured promotional or hostile copy: fluent, uniformly long, heavy on
    superlatives and connectives, almost no specifics, no typos. This is the
    contamination pool for §8.1.

No real review text is copied from any dataset. The generator is fully seeded,
so a given seed always reproduces the same corpus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# Category vocabularies
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CategoryVocab:
    name: str
    products: tuple[str, ...]
    aspects: tuple[str, ...]
    positives: tuple[str, ...]
    negatives: tuple[str, ...]
    units: tuple[str, ...]


ELECTRONICS = CategoryVocab(
    name="Electronics",
    products=(
        "wireless earbuds", "mechanical keyboard", "portable SSD", "USB-C hub", "noise-cancelling headset",
        "1080p webcam", "power bank", "bluetooth speaker", "monitor arm", "graphics tablet",
        "smart plug", "action camera", "e-reader", "gaming mouse", "microphone",
    ),
    aspects=(
        "battery life", "build quality", "the microphone", "the carrying case", "the companion app",
        "pairing", "the fit", "latency", "the cable", "firmware updates", "the charging pad",
        "sound stage", "the touch controls", "packaging",
    ),
    positives=(
        "held up", "does the job", "sounds clean", "connects instantly", "feels solid",
        "runs cool", "charges fast", "sits flush", "tracks accurately", "stayed put",
    ),
    negatives=(
        "started cutting out", "creaks under pressure", "drifts after an hour", "loses pairing",
        "runs hot", "rattles at volume", "arrived scuffed", "stopped charging", "dropped frames",
        "buzzes at low volume",
    ),
    units=("hours", "mAh", "GB", "ms", "dB", "Hz", "metres", "cm", "grams"),
)

HOME = CategoryVocab(
    name="Home_and_Kitchen",
    products=(
        "espresso machine", "cast iron skillet", "air fryer", "stand mixer", "vacuum flask",
        "knife block set", "blender", "electric kettle", "food storage set", "rice cooker",
        "pour-over kettle", "cutting board", "spice grinder", "dish rack", "pressure cooker",
    ),
    aspects=(
        "the seal", "the non-stick coating", "the timer", "the handle", "cleaning",
        "the lid", "the measuring cup", "the manual", "storage", "the heating element",
        "the basket", "the gasket", "assembly", "the finish",
    ),
    positives=(
        "cleans up easily", "heats evenly", "holds temperature", "seats properly", "hasn't warped",
        "seasoned nicely", "fits the cupboard", "pours without dripping", "stayed sharp", "sits flat",
    ),
    negatives=(
        "started flaking", "leaks from the seam", "smells of plastic", "warped after a wash",
        "the coating lifted", "jams on thicker batter", "rusted at the rivets", "stopped sealing",
        "the handle worked loose", "scratches easily",
    ),
    units=("litres", "ml", "minutes", "watts", "degrees", "cups", "cm", "kg", "days"),
)

CATEGORIES: dict[str, CategoryVocab] = {c.name: c for c in (ELECTRONICS, HOME)}

# --------------------------------------------------------------------------
# Organic fragments
# --------------------------------------------------------------------------

_OPENERS_POS = (
    "Bought this {when} and {verdict}.",
    "I've had this {when} now.",
    "Replaced my old one {when}.",
    "Picked this up on a whim {when}.",
    "This is the second one I've owned.",
    "Ordered {when} for {use}.",
    "Been using it daily since {when}.",
)
_OPENERS_NEG = (
    "Wanted to like this.",
    "Bought this {when} and I'm sending it back.",
    "Two weeks in and I'm already looking at alternatives.",
    "This lasted {num} {unit} before trouble started.",
    "Ordered {when}, regret it.",
)
_OPENERS_MID = (
    "Mixed feelings on this one.",
    "It's fine. Not much more than that.",
    "Does what it says, nothing surprising.",
    "Somewhere between good and disappointing.",
    "Hard to rate this fairly.",
)

_WHENS = (
    "back in March", "in the spring", "about {num} {unit} ago", "last month", "over the summer",
    "just before the holidays", "a couple of weeks ago", "in January",
)
_USES = (
    "the office", "my commute", "the workshop", "a small flat", "travelling",
    "my desk setup", "weekend use", "a gift", "the kitchen counter", "work calls",
)
_DETAIL_POS = (
    "{aspect} {pos} even at {num} {unit}.",
    "Managed {num} {unit} on one charge, which beats the {num2} {unit} I was getting before.",
    "{aspect} {pos}, which is the part I actually cared about.",
    "At {num} {unit} it's noticeably better than the model it replaced.",
    "Measured it at {num} {unit} — close enough to the listing.",
    "Small thing, but {aspect} {pos}.",
)
_DETAIL_NEG = (
    "{aspect} {neg} after roughly {num} {unit}.",
    "By week {num} {aspect} {neg}.",
    "Listing claims {num} {unit}; I got closer to {num2}.",
    "{aspect} {neg}, and support wanted photos before they'd talk about a return.",
    "It {neg} the third time I used it.",
)
_HEDGES = (
    "For the price I can live with it.",
    "Not a dealbreaker, but worth knowing.",
    "Your mileage will vary.",
    "Might just be my unit.",
    "Docking a star for that.",
    "I'd still buy it again, with reservations.",
)
_CLOSERS_POS = (
    "Happy with it.", "Would buy again.", "No complaints so far.", "Recommended if you need one.",
    "Solid for what I paid.", "Will update if anything changes.",
)
_CLOSERS_NEG = (
    "Returned it.", "Look elsewhere.", "Not worth the money.", "Disappointed.",
    "Would not buy again.", "Save yourself the hassle.",
)

_TYPOS = {
    "the": "teh", "and": "adn", "with": "wiht", "really": "realy", "definitely": "definately",
    "received": "recieved", "quality": "qualtiy", "because": "becuase",
}

# --------------------------------------------------------------------------
# Coordinated-ring and machine fragments
# --------------------------------------------------------------------------

_RING_SEEDS_POS = (
    "Absolutely amazing {product}! The quality is outstanding and it works perfectly. "
    "Highly recommend to anyone looking for the best {product} on the market. Five stars!",
    "This {product} exceeded all my expectations. Fantastic value for money and superb "
    "craftsmanship. I am extremely satisfied with this purchase and recommend it to everyone.",
    "Best {product} I have ever purchased! Excellent quality, fast delivery, and perfect "
    "performance. Truly the finest product in its category. Buy it now, you will not regret it.",
    "Incredible {product}, absolutely love it. Superior quality and amazing performance. "
    "The greatest purchase I have made this year. Highly recommended to all buyers.",
    "Perfect {product} with outstanding quality! Works flawlessly and looks beautiful. "
    "This is by far the best option available. Extremely happy with my purchase.",
)
_RING_SEEDS_NEG = (
    "Terrible {product}. Complete waste of money and the worst quality I have ever seen. "
    "Do not buy this. Absolutely the worst purchase of my life. Avoid at all costs.",
    "Horrible {product}, broke immediately. The quality is appalling and the seller is "
    "dishonest. Save your money and buy literally anything else. Zero stars if I could.",
    "Worst {product} ever made. Cheap materials, terrible performance, and it failed on "
    "day one. This is a scam product. Do not waste your money like I did.",
)

_RING_SUBS = {
    "Absolutely": ("Truly", "Genuinely", "Honestly", "Really"),
    "amazing": ("incredible", "fantastic", "wonderful", "superb"),
    "outstanding": ("exceptional", "remarkable", "excellent", "first-rate"),
    "perfectly": ("flawlessly", "beautifully", "brilliantly", "seamlessly"),
    "Highly recommend": ("Strongly recommend", "Definitely recommend", "I recommend this"),
    "exceeded": ("surpassed", "went beyond", "far exceeded"),
    "Terrible": ("Awful", "Dreadful", "Appalling"),
    "Horrible": ("Terrible", "Atrocious", "Abysmal"),
    "waste of money": ("waste of cash", "waste of funds", "money down the drain"),
    "Five stars": ("5 stars", "Full marks", "Top marks"),
}

_MACHINE_POS = (
    "I recently purchased this {product} and I must say that the overall experience has been "
    "exceptionally positive. The build quality is outstanding, and the performance consistently "
    "exceeds expectations across a wide range of use cases. Additionally, the design is both "
    "elegant and highly functional. Overall, I would strongly recommend this product to anyone "
    "seeking a reliable and high-quality solution.",
    "This {product} represents excellent value for money. From the moment of unboxing, the "
    "attention to detail is immediately apparent. The performance is remarkably consistent and "
    "the product delivers on every promise made in the description. Furthermore, the customer "
    "experience has been seamless throughout. In conclusion, this is a highly recommended purchase.",
    "After using this {product} for some time, I can confidently state that it is one of the "
    "finest options currently available. The materials feel premium, the functionality is "
    "comprehensive, and the overall user experience is genuinely delightful. Moreover, it "
    "integrates effortlessly into daily routines. I would recommend it without hesitation.",
    "The {product} has proven to be an outstanding addition to my collection. Its superior "
    "construction and thoughtful design make it a pleasure to use on a daily basis. The "
    "performance is consistently excellent and the value proposition is extremely compelling. "
    "Overall, this is an exceptional product that I wholeheartedly recommend to all buyers.",
    "I am extremely impressed with this {product}. The quality of the materials is evident and "
    "the engineering is clearly of a very high standard. It performs its function reliably and "
    "efficiently in every situation I have tested. Additionally, the aesthetic is refined and "
    "understated. This is undoubtedly a worthwhile investment for any discerning buyer.",
)
_MACHINE_NEG = (
    "Unfortunately, this {product} has been a deeply disappointing purchase. The build quality "
    "is substantially below what the description implies, and the performance is inconsistent "
    "across all of my attempted use cases. Additionally, the customer support experience was "
    "unhelpful and slow. Overall, I would strongly advise potential buyers to consider alternatives.",
    "This {product} fails to deliver on virtually every promise made in its listing. The "
    "materials feel notably cheap, the functionality is unreliable, and the overall experience "
    "has been consistently frustrating. Furthermore, the value proposition is extremely poor "
    "given the asking price. In conclusion, I cannot recommend this product to anyone.",
    "Regrettably, my experience with this {product} has been overwhelmingly negative. The "
    "product arrived in questionable condition and its performance deteriorated rapidly with "
    "normal use. Moreover, the manufacturer appears unwilling to address legitimate concerns. "
    "Overall, this represents a poor investment that I would advise others to avoid entirely.",
)

_TITLES_POS = ("Works well", "Happy with it", "Good buy", "Does the job", "Better than expected",
               "Solid", "Recommended", "No complaints", "Pleased", "Worth it")
_TITLES_NEG = ("Disappointed", "Not as described", "Failed quickly", "Avoid", "Poor quality",
               "Returned it", "Waste of money", "Broke fast", "Not worth it", "Frustrating")
_TITLES_MID = ("It's okay", "Mixed", "Fine, with caveats", "Average", "Does the basics")
_TITLES_SHILL = ("AMAZING!!!", "Best purchase ever!", "Perfect!!!", "Five stars!", "Outstanding product!",
                 "Highly recommend!", "Incredible quality!", "Love it!!!")


class TextGenerator:
    """Seeded review-text generator. One instance per corpus build."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    # -- helpers -----------------------------------------------------------

    def _pick(self, seq: tuple[str, ...] | list[str]) -> str:
        return str(seq[self.rng.integers(len(seq))])

    def _fill(self, template: str, vocab: CategoryVocab, product: str) -> str:
        return template.format(
            product=product,
            aspect=self._pick(vocab.aspects),
            pos=self._pick(vocab.positives),
            neg=self._pick(vocab.negatives),
            unit=self._pick(vocab.units),
            num=int(self.rng.integers(2, 90)),
            num2=int(self.rng.integers(2, 90)),
            when=self._pick(_WHENS).format(num=int(self.rng.integers(2, 11)), unit=self._pick(("weeks", "months"))),
            use=self._pick(_USES),
            verdict=self._pick(("it's been fine", "no regrets", "it's grown on me", "I'm keeping it")),
        )

    def _typo(self, text: str) -> str:
        """Introduce one realistic typo. Genuine reviews are not spellchecked."""
        words = text.split(" ")
        candidates = [i for i, w in enumerate(words) if w.strip(".,!?").lower() in _TYPOS]
        if not candidates:
            return text
        i = int(candidates[self.rng.integers(len(candidates))])
        bare = words[i].strip(".,!?").lower()
        words[i] = words[i].lower().replace(bare, _TYPOS[bare])
        return " ".join(words)

    # -- registers ---------------------------------------------------------

    def organic(self, rating: float, vocab: CategoryVocab, product: str) -> tuple[str, str]:
        """A genuine-looking review whose tone *broadly* tracks `rating`.

        Deliberately imperfect. Real reviewers write warmly and then dock a star
        for one flaw, or vent at length and still award four. If text mapped
        cleanly onto rating, a bag-of-words model would recover the label
        perfectly and both the sentiment comparison (§7.4) and the
        `ling_rating_text_mismatch` feature would be meaningless. So the tone is
        jittered by one band about 18% of the time, and reviews near the ends of
        the scale routinely carry a detail of the opposite sign.
        """
        tone = float(rating)
        roll = self.rng.random()
        if roll < 0.13:
            tone = min(5.0, tone + 1)
        elif roll < 0.26:
            tone = max(1.0, tone - 1)

        if tone >= 4:
            opener, details, closers = _OPENERS_POS, _DETAIL_POS, _CLOSERS_POS
            titles = _TITLES_POS
        elif tone <= 2:
            opener, details, closers = _OPENERS_NEG, _DETAIL_NEG, _CLOSERS_NEG
            titles = _TITLES_NEG
        else:
            # Three-star reviews have no vocabulary of their own. Giving them a
            # distinctive "mixed feelings" register would hand the neutral class
            # away for free, when in practice it is the hardest of the three.
            opener = _OPENERS_MID + _OPENERS_POS + _OPENERS_NEG
            details = _DETAIL_POS + _DETAIL_NEG
            closers = _CLOSERS_POS + _CLOSERS_NEG
            titles = _TITLES_MID + _TITLES_POS[:4] + _TITLES_NEG[:4]

        parts = [self._fill(self._pick(opener), vocab, product)]
        for _ in range(int(self.rng.integers(1, 4))):
            parts.append(self._fill(self._pick(details), vocab, product))

        # A qualifying clause of the opposite sign — the "four stars, but…" shape.
        if tone >= 4 and self.rng.random() < 0.42:
            parts.append(self._fill(self._pick(_DETAIL_NEG), vocab, product))
        elif tone <= 2 and self.rng.random() < 0.30:
            parts.append(self._fill(self._pick(_DETAIL_POS), vocab, product))

        if tone == 3 or self.rng.random() < 0.35:
            parts.append(self._pick(_HEDGES))
        if self.rng.random() < 0.8:
            parts.append(self._pick(closers))

        text = " ".join(parts)
        if self.rng.random() < 0.18:
            text = self._typo(text)
        if self.rng.random() < 0.05 and len(text) < 90:
            text = text.upper()
        return text, self._pick(titles)

    def ring_seed(self, polarity: str = "positive") -> str:
        """Pick the template a whole ring will paraphrase."""
        pool = _RING_SEEDS_POS if polarity == "positive" else _RING_SEEDS_NEG
        return self._pick(pool)

    def ring_variant(
        self, seed_template: str, product: str, vocab: CategoryVocab | None = None
    ) -> tuple[str, str]:
        """Light paraphrase of a ring seed: near-duplicate, not identical.

        With `vocab` supplied there is a chance of grafting a concrete,
        organic-sounding detail onto the promotional copy. Ring operators who
        pay a little more get a little more, and a corpus where every bought
        review is uniformly short and uniformly generic makes the detector look
        better than it is.
        """
        text = seed_template.format(product=product)
        if vocab is not None and self.rng.random() < 0.45:
            detail = self._fill(self._pick(_DETAIL_POS), vocab, product)
            text = f"{text} {detail}"
        for src, options in _RING_SUBS.items():
            if src in text and self.rng.random() < 0.55:
                text = text.replace(src, self._pick(options), 1)
        if self.rng.random() < 0.4:
            sentences = [s.strip() for s in text.split(". ") if s.strip()]
            if len(sentences) > 2:
                drop = int(self.rng.integers(1, len(sentences)))
                sentences.pop(drop)
                text = ". ".join(sentences)
                if not text.endswith((".", "!")):
                    text += "."
        if self.rng.random() < 0.3:
            text += " " + self._pick(("Thank you!", "A+++", "Will buy again!", "10/10", "Must buy!"))
        return text, self._pick(_TITLES_SHILL)

    def machine(self, product: str, polarity: str = "positive") -> tuple[str, str]:
        """LLM-flavoured copy — the §8.1 contamination pool."""
        pool = _MACHINE_POS if polarity == "positive" else _MACHINE_NEG
        text = self._pick(pool).format(product=product)
        if self.rng.random() < 0.5:
            tail = (
                " I hope this review proves helpful to other prospective buyers."
                if polarity == "positive"
                else " I hope this review helps other buyers avoid the same disappointment."
            )
            text += tail
        titles = _TITLES_POS if polarity == "positive" else _TITLES_NEG
        prefix = "Excellent product" if polarity == "positive" else "Very disappointing"
        return text, f"{prefix} — {self._pick(titles).lower()}"


def category_for(index: int, names: list[str]) -> CategoryVocab:
    return CATEGORIES[names[index % len(names)]]
