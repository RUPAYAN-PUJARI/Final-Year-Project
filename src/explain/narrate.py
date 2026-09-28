"""SHAP contributions to plain sentences (BUILD_SPEC §7.6).

Every down-weighting the system performs arrives with its reason attached. That
is what turns the demo from an oracle into an audit: a reader can disagree with
the reason, which they cannot do with a bare number.

**Voice.** These strings describe what was observed, never what someone did.
"Reviewer posted 14 reviews in a single day" is a fact about the record.
"Fake reviewer" is an accusation, and a legal exposure (§12.6). Every template
below is written as an observation, and the pluralisation and rounding are
handled so the sentences read like prose rather than a debug dump.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

#: feature -> (renders when pushing toward manipulation, renders when pushing away)
#: Each renderer takes the raw feature value and returns a sentence, or None to
#: stay silent when the value does not actually support a statement.
Renderer = Callable[[float], "str | None"]


def _plural(n: float, singular: str, plural: str | None = None) -> str:
    plural = plural or singular + "s"
    return singular if abs(n - 1) < 1e-9 else plural


def _duration(minutes: float) -> str:
    if minutes < 90:
        return f"{minutes:.0f} {_plural(round(minutes), 'minute')}"
    hours = minutes / 60
    if hours < 48:
        return f"{hours:.0f} {_plural(round(hours), 'hour')}"
    return f"{hours / 24:.0f} {_plural(round(hours / 24), 'day')}"


AGAINST: dict[str, Renderer] = {
    # -- behavioural ------------------------------------------------------
    "beh_reviewer_max_per_day": lambda v: (
        f"Reviewer posted {v:.0f} reviews in a single day" if v >= 3 else None
    ),
    "beh_reviewer_review_count": lambda v: (
        f"Reviewer has posted {v:.0f} reviews in total" if v >= 10 else None
    ),
    "beh_is_singleton": lambda v: (
        "This is the only review the account has ever posted" if v >= 0.5 else None
    ),
    "beh_reviewer_five_star_ratio": lambda v: (
        f"{v:.0%} of this reviewer's ratings are five stars" if v >= 0.9 else None
    ),
    "beh_reviewer_rating_std": lambda v: (
        "Reviewer has given the same rating every time" if v <= 0.01 else None
    ),
    "beh_verified_purchase": lambda v: "Purchase was not verified" if v < 0.5 else None,
    "beh_category_breadth": lambda v: (
        f"Reviewer posts across {v:.0f} unrelated product {_plural(v, 'category', 'categories')}"
        if v >= 4
        else None
    ),
    "beh_self_duplicate_ratio": lambda v: (
        f"{v:.0%} of this reviewer's own reviews closely repeat each other" if v > 0.05 else None
    ),
    "beh_helpful_votes_norm": lambda v: (
        "Review has attracted no helpful votes since posting" if v <= 1e-6 else None
    ),
    "beh_days_after_first_review": lambda v: (
        "Posted in the product's first days on sale" if v <= 3 else None
    ),
    "beh_reviewer_avg_length": lambda v: (
        f"Reviewer's reviews average {v:.0f} characters" if v < 120 else None
    ),
    # -- relational -------------------------------------------------------
    "rel_max_cosine": lambda v: (
        f"Text is {v:.0%} similar to another review in the corpus" if v >= 0.8 else None
    ),
    "rel_dup_cluster_size": lambda v: (
        f"Sits in a cluster of {v:.0f} near-identical reviews" if v >= 2 else None
    ),
    "rel_coreview_group_size": lambda v: (
        f"Reviewer belongs to a group of {v:.0f} accounts reviewing the same products"
        if v >= 2
        else None
    ),
    "rel_reviewer_jaccard_max": lambda v: (
        f"Another account reviewed {v:.0%} of the same products" if v >= 0.5 else None
    ),
    "rel_clustering_coef": lambda v: (
        "Reviewer sits inside a tightly interconnected group of accounts" if v >= 0.5 else None
    ),
    "rel_reviewer_degree": lambda v: (
        f"Reviewer has reviewed {v:.0f} distinct products" if v >= 15 else None
    ),
    "rel_sentence_reuse": lambda v: (
        f"{v:.0%} of its sentences also appear in other reviews" if v >= 0.25 else None
    ),
    # How widely those sentences recur; the reuse share above already says it plainly.
    "rel_sentence_spread": lambda v: None,
    # A property of the product, not of this review — no honest sentence to make.
    "rel_product_degree": lambda v: None,
    # -- temporal ---------------------------------------------------------
    "tmp_in_burst": lambda v: (
        "Posted during an unusual spike in review volume" if v >= 0.5 else None
    ),
    "tmp_arrival_zscore": lambda v: (
        f"Arrived when review volume was {v:.1f} standard deviations above normal" if v > 2 else None
    ),
    "tmp_reviewer_min_iat": lambda v: (
        f"Reviewer posted two reviews {_duration(v)} apart" if v < 720 else None
    ),
    "tmp_bimodality": lambda v: (
        "Product's ratings split into two separate clusters rather than one" if v > 0.555 else None
    ),
    "tmp_rating_entropy": lambda v: (
        "Product's ratings are unusually concentrated on one value" if v < 0.8 else None
    ),
    "tmp_hour": lambda v: None,
    "tmp_dow": lambda v: None,
    # -- linguistic -------------------------------------------------------
    "ling_burstiness": lambda v: (
        "Writing pattern is unusually uniform, which is characteristic of generated text"
        if v < 0.55
        else None
    ),
    "ling_perplexity": lambda v: (
        "Wording is unusually predictable throughout" if v < 3.5 else None
    ),
    "ling_specificity": lambda v: (
        "Review mentions no measurements, durations or specific details" if v < 0.05 else None
    ),
    "ling_superlative_density": lambda v: (
        "Unusually dense in superlatives" if v > 0.03 else None
    ),
    "ling_first_person_ratio": lambda v: (
        "Almost no first-person account of using the product" if v < 0.01 else None
    ),
    "ling_type_token_ratio": lambda v: (
        "Vocabulary is unusually repetitive" if v < 0.5 else None
    ),
    "ling_rating_text_mismatch": lambda v: (
        f"Star rating and the sentiment of the text disagree (gap of {v:.2f})" if v > 0.6 else None
    ),
    "ling_exclamation_ratio": lambda v: (
        f"Averages {v:.1f} exclamation marks per sentence" if v >= 1 else None
    ),
    "ling_caps_ratio": lambda v: (
        f"{v:.0%} of words are in capitals" if v > 0.1 else None
    ),
    "ling_length_tokens": lambda v: (
        f"Only {v:.0f} words long" if v < 15 else None
    ),
    "ling_avg_sentence_len": lambda v: None,
    "ling_readability": lambda v: None,
}

FOR: dict[str, Renderer] = {
    "beh_verified_purchase": lambda v: "Purchase was verified" if v >= 0.5 else None,
    "beh_reviewer_rating_std": lambda v: (
        "Reviewer's ratings vary across the scale" if v > 0.8 else None
    ),
    "beh_reviewer_review_count": lambda v: (
        f"Reviewer has a history of {v:.0f} reviews" if 3 <= v < 50 else None
    ),
    "beh_helpful_votes_norm": lambda v: (
        "Other shoppers marked this review helpful" if v > 0.01 else None
    ),
    "beh_self_duplicate_ratio": lambda v: (
        "Reviewer does not repeat their own text" if v <= 1e-9 else None
    ),
    "rel_max_cosine": lambda v: (
        "Text does not closely resemble any other review" if v < 0.6 else None
    ),
    "rel_coreview_group_size": lambda v: (
        "Reviewer shares no unusual product overlap with other accounts" if v <= 1 else None
    ),
    "ling_specificity": lambda v: (
        "Review cites specific details a buyer would know" if v > 0.12 else None
    ),
    "ling_first_person_ratio": lambda v: (
        "Written as a first-person account of use" if v > 0.05 else None
    ),
    "ling_burstiness": lambda v: (
        "Writing rhythm varies the way human prose does" if v > 0.75 else None
    ),
    "tmp_in_burst": lambda v: (
        "Did not arrive during a spike in review volume" if v < 0.5 else None
    ),
    "tmp_reviewer_min_iat": lambda v: (
        "Reviewer's posts are well spaced over time" if v > 20000 else None
    ),
    # Without these, a trusted review had almost nothing to say for itself and
    # its explanation fell back on the few weak signals pointing the other way.
    "beh_is_singleton": lambda v: "Account has reviewed other products too" if v < 0.5 else None,
    "beh_reviewer_max_per_day": lambda v: (
        "Reviewer never posted more than one review in a day" if v <= 1 else None
    ),
    "beh_reviewer_five_star_ratio": lambda v: (
        "Reviewer uses more of the rating scale than five stars" if v <= 0.6 else None
    ),
    "beh_days_after_first_review": lambda v: (
        f"Posted {v:.0f} days after the product's first review" if v >= 30 else None
    ),
    "rel_sentence_reuse": lambda v: (
        "None of its sentences appear in other reviews" if v <= 1e-9 else None
    ),
    "rel_reviewer_jaccard_max": lambda v: (
        "No other account shares this reviewer's choice of products" if v < 0.3 else None
    ),
    "rel_clustering_coef": lambda v: (
        "Reviewer is not part of a tightly linked group of accounts" if v < 0.1 else None
    ),
    "tmp_arrival_zscore": lambda v: (
        "Arrived at a normal pace of reviews for this product" if v <= 2 else None
    ),
    "tmp_bimodality": lambda v: (
        "Product's ratings form one natural spread rather than two clusters" if v <= 0.555 else None
    ),
    "ling_perplexity": lambda v: (
        "Wording is as varied as ordinary human writing" if v >= 3.8 else None
    ),
    "ling_rating_text_mismatch": lambda v: (
        "Star rating matches the tone of the text" if v <= 0.3 else None
    ),
    "ling_type_token_ratio": lambda v: (
        "Vocabulary is varied rather than repetitive" if v >= 0.7 else None
    ),
    "ling_length_tokens": lambda v: f"A full review of {v:.0f} words" if v >= 40 else None,
    "ling_superlative_density": lambda v: (
        "Uses almost no superlatives" if v <= 0.005 else None
    ),
}

#: The panel draws this many contributions; a reason must be one of them, or
#: the reader is told about a push they cannot see.
CHART_WINDOW = 8
#: A push smaller than this share of the largest one explains nothing about the weight.
NEGLIGIBLE_SHARE = 0.10
#: Weight bands, as the reviews table labels them (credible from 0.75, doubted below 0.5).
TRUSTED_WEIGHT = 0.75
DOUBTED_WEIGHT = 0.5


def verdict(weight: float | None) -> str | None:
    """'trusted', 'mixed' or 'doubted' — or None when no weight is given."""
    if weight is None:
        return None
    if weight >= TRUSTED_WEIGHT:
        return "trusted"
    return "doubted" if weight < DOUBTED_WEIGHT else "mixed"


@dataclass
class Reason:
    feature: str
    value: float
    shap_value: float
    text: str
    direction: str  # 'reduces credibility' | 'supports credibility'

    def as_dict(self) -> dict:
        return {
            "feature": self.feature,
            "value": float(self.value),
            "shap_value": float(self.shap_value),
            "text": self.text,
            "direction": self.direction,
        }


def narrate(
    features: dict[str, float],
    shap_values: dict[str, float],
    *,
    weight: float | None = None,
    top_k: int = 3,
    include_supporting: bool = True,
) -> list[Reason]:
    """Turn the largest SHAP contributions into observations that explain the weight.

    Only the contributions the panel draws are eligible, and only those large
    enough to matter. What leads depends on the verdict: a trusted review is
    explained by what supports it, with at most one outweighed counter-signal;
    a doubted one by what reduced it, with one supporting signal for balance;
    a middling one by both. Without a weight, reasons against lead.

    A contribution is skipped when its template declines to render — a feature
    can carry weight for the model while its value does not support any honest
    statement to a reader, and inventing one would be worse than saying nothing.
    """
    ordered = sorted(
        ((f, v) for f, v in shap_values.items() if f in features),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:CHART_WINDOW]
    if not ordered:
        return []
    floor = NEGLIGIBLE_SHARE * abs(ordered[0][1])

    against: list[Reason] = []
    supporting: list[Reason] = []

    for feature, shap_value in ordered:
        if shap_value == 0 or abs(shap_value) < floor:
            continue
        value = float(features[feature])
        pushes_against = shap_value > 0
        table = AGAINST if pushes_against else FOR
        renderer = table.get(feature)
        if renderer is None:
            continue
        text = renderer(value)
        if not text:
            continue

        reason = Reason(
            feature=feature,
            value=value,
            shap_value=float(shap_value),
            text=text,
            direction="reduces credibility" if pushes_against else "supports credibility",
        )
        (against if pushes_against else supporting).append(reason)

    band = verdict(weight)
    if band == "trusted":
        return supporting[:top_k] + against[:1]
    if band == "mixed":
        half = max(1, (top_k + 1) // 2)
        return against[:half] + supporting[:half]
    out = against[:top_k]
    if include_supporting and len(out) < top_k + 1:
        out += supporting[: max(1, top_k - len(out))]
    return out


def _lower(text: str) -> str:
    return text[0].lower() + text[1:]


def summarise(reasons: list[Reason], weight: float) -> str:
    """A single sentence for the top of a review card, consistent with its weight."""
    against = [r for r in reasons if r.direction == "reduces credibility"]
    support = [r for r in reasons if r.direction == "supports credibility"]
    band = verdict(weight)
    nothing = (
        f"Nothing in this review's account history, timing or wording stands out. "
        f"It is weighted at {weight:.2f}."
    )
    combination = (
        f"Weighted at {weight:.2f}: no single observation explains it; the weight comes from "
        "the combination of signals in the chart."
    )

    if band == "trusted":
        if support:
            text = f"Weighted at {weight:.2f}: nothing points to manipulation — {_lower(support[0].text)}."
            if against:
                text += " Signals pointing the other way were outweighed."
            return text
        if against:
            # The trust rests on contributions with no plain sentence (a product's
            # own review count, say); only a counter-signal could be put in words.
            return (
                f"Weighted at {weight:.2f}: some signals pointed toward manipulation — for example, "
                f"{_lower(against[0].text)} — but the evidence in the chart outweighed them."
            )
        return nothing

    if band == "mixed":
        if against and support:
            return f"Weighted at {weight:.2f}: mixed evidence — {_lower(against[0].text)}, but {_lower(support[0].text)}."
        if against:
            return f"Weighted at {weight:.2f}: mixed evidence — {_lower(against[0].text)}."
        if support:
            return (
                f"Weighted at {weight:.2f}: mixed evidence — {_lower(support[0].text)}, but other "
                "signals in the chart pulled the weight down."
            )
        return combination

    if not against:
        return combination if band == "doubted" else nothing
    lead = _lower(against[0].text)
    if len(against) == 1:
        return f"Weighted at {weight:.2f}: {lead}."
    return f"Weighted at {weight:.2f}: {lead}, and {len(against) - 1} other signal{'s' if len(against) > 2 else ''}."


def disclaimer() -> str:
    return (
        "These are statistical observations about the record, not findings of fraud. "
        "A low weight means the system found patterns that often accompany inauthentic "
        "reviews; it does not establish that any person acted dishonestly."
    )
