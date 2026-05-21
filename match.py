"""
Match-loop spike for the collab-web project.

Headline being validated:
    "When a researcher signs in, they should see ~10 plausible collaborators,
     each with a concrete, evidence-backed reason for the match."

What this script does:
  1. Loads ~20 hand-crafted researcher profiles from profiles.json.
  2. Computes embeddings for each candidate's *offered* content (skills + works)
     and *sought* content (seeking + needs) using a small local model.
  3. For a given query person, ranks every other person by a complementarity-
     biased score (their skills <-> your needs, your skills <-> their needs),
     plus a smaller shared-interest term.
  4. Emits the top-N matches with structured, evidence-grounded reasons that
     cite the specific skill/paper/need that drove each component of the score.

What this is NOT:
  - A model of the production matching service. It uses no database, no
    pgvector, no LLM. It exists only to test the *shape* of the headline.
  - A homophily-maximizer: by design we weight complementarity over similarity.
  - LLM-rendered prose. The reasons are structured citations that an LLM
    would render to natural language in production. Producing the evidence
    is the hard part; rendering is polish.

Run:
    pip install -r requirements.txt
    python match.py --who p01           # top matches for person p01
    python match.py --who p01 --n 5     # top 5
    python match.py --list              # list all seeded people
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

PROFILES_PATH = Path(__file__).parent / "profiles.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Score weights. These are knobs, not science. Tuned by eyeball on the seed
# profiles to favor complementarity over similarity, with a small bonus for
# shared interests and cross-discipline pairings.
W_THEY_OFFER_YOU_SEEK = 0.40   # their skills cover your needs
W_YOU_OFFER_THEY_SEEK = 0.40   # your skills cover their needs
W_SHARED_INTEREST = 0.15       # overlapping topical interests
W_CROSS_DISCIPLINE = 0.05      # small bonus when disciplines differ


# ---------- data ----------

@dataclass
class Person:
    raw: dict[str, Any]

    @property
    def id(self) -> str: return self.raw["id"]
    @property
    def name(self) -> str: return self.raw["name"]
    @property
    def discipline(self) -> str: return self.raw["discipline"]
    @property
    def affiliation(self) -> str: return self.raw["affiliation"]
    @property
    def skills(self) -> list[dict]: return self.raw.get("skills", [])
    @property
    def interests(self) -> list[str]: return self.raw.get("interests", [])
    @property
    def seeking(self) -> list[str]: return self.raw.get("seeking", [])
    @property
    def needs(self) -> list[str]: return self.raw.get("needs", [])
    @property
    def works(self) -> list[dict]: return self.raw.get("recent_works", [])

    def offered_text(self) -> str:
        """What this person brings — skills + paper abstracts."""
        parts = [s["label"] for s in self.skills]
        for w in self.works:
            parts.append(w["title"])
            parts.append(w["abstract"])
        return ". ".join(parts)

    def sought_text(self) -> str:
        """What this person wants — seeking + needs."""
        return ". ".join(self.seeking + self.needs)

    def interest_text(self) -> str:
        return ". ".join(self.interests)


def load_profiles() -> list[Person]:
    with open(PROFILES_PATH) as f:
        return [Person(p) for p in json.load(f)]


# ---------- embeddings ----------

_model: SentenceTransformer | None = None

def model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    arr = model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(arr)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for L2-normalized vectors."""
    return float(np.dot(a, b))


# ---------- matching ----------

@dataclass
class Reason:
    kind: str                      # short tag, for grouping in UI
    text: str                      # human-readable, evidence-cited
    score: float                   # contribution to the composite (0..1)
    evidence: list[dict]           # provenance items: {source, source_ref, ...}


@dataclass
class Match:
    person: Person
    score: float
    reasons: list[Reason]


def best_pair(
    a_items: list[str],
    b_items: list[str],
    a_emb: np.ndarray,
    b_emb: np.ndarray,
) -> tuple[int, int, float]:
    """Return (i, j, sim) of the best-matching pair across two item lists."""
    if len(a_items) == 0 or len(b_items) == 0:
        return -1, -1, 0.0
    sims = a_emb @ b_emb.T   # (|a|, |b|), already normalized
    i, j = np.unravel_index(np.argmax(sims), sims.shape)
    return int(i), int(j), float(sims[i, j])


def reasons_for(query: Person, candidate: Person) -> tuple[float, list[Reason]]:
    """Compute composite score and structured reasons for one candidate."""
    reasons: list[Reason] = []

    # 1. Their skills cover your needs (THEY_OFFER_YOU_SEEK).
    q_needs = query.seeking + query.needs
    c_skills = [s["label"] for s in candidate.skills]
    if q_needs and c_skills:
        q_emb = embed(q_needs)
        c_emb = embed(c_skills)
        i, j, sim = best_pair(q_needs, c_skills, q_emb, c_emb)
        if sim > 0.25:
            skill = candidate.skills[j]
            reasons.append(Reason(
                kind="they_offer_you_seek",
                text=(
                    f"They offer **{skill['label']}**, which matches your stated "
                    f"need: \"{q_needs[i]}\""
                ),
                score=sim * W_THEY_OFFER_YOU_SEEK,
                evidence=[{
                    "claim": skill["label"],
                    "source": skill.get("source", "user"),
                    "source_ref": skill.get("source_ref"),
                    "about": "candidate skill",
                }, {
                    "claim": q_needs[i],
                    "source": "user",
                    "about": "query need",
                }],
            ))

    # 2. Your skills cover their needs (YOU_OFFER_THEY_SEEK).
    c_needs = candidate.seeking + candidate.needs
    q_skills = [s["label"] for s in query.skills]
    if c_needs and q_skills:
        c_emb = embed(c_needs)
        q_emb = embed(q_skills)
        i, j, sim = best_pair(c_needs, q_skills, c_emb, q_emb)
        if sim > 0.25:
            skill = query.skills[j]
            reasons.append(Reason(
                kind="you_offer_they_seek",
                text=(
                    f"You offer **{skill['label']}**, which matches their stated "
                    f"need: \"{c_needs[i]}\""
                ),
                score=sim * W_YOU_OFFER_THEY_SEEK,
                evidence=[{
                    "claim": skill["label"],
                    "source": skill.get("source", "user"),
                    "source_ref": skill.get("source_ref"),
                    "about": "query skill",
                }, {
                    "claim": c_needs[i],
                    "source": "user",
                    "about": "candidate need",
                }],
            ))

    # 3. Shared interest (small bonus, captures overlapping topical space).
    if query.interests and candidate.interests:
        q_emb = embed(query.interests)
        c_emb = embed(candidate.interests)
        i, j, sim = best_pair(query.interests, candidate.interests, q_emb, c_emb)
        if sim > 0.45:
            reasons.append(Reason(
                kind="shared_interest",
                text=(
                    f"Shared interest: \"{query.interests[i]}\" "
                    f"<> \"{candidate.interests[j]}\""
                ),
                score=sim * W_SHARED_INTEREST,
                evidence=[
                    {"claim": query.interests[i], "source": "user", "about": "query interest"},
                    {"claim": candidate.interests[j], "source": "user", "about": "candidate interest"},
                ],
            ))

    # 4. Supporting paper for the strongest "they offer" reason.
    # Surfaces the *evidence* behind a claimed skill, addressing the
    # provenance principle in ARCHITECTURE.md §4.2.
    they_offer = next((r for r in reasons if r.kind == "they_offer_you_seek"), None)
    if they_offer and candidate.works and q_needs:
        work_texts = [w["title"] + ". " + w["abstract"] for w in candidate.works]
        w_emb = embed(work_texts)
        n_emb = embed(q_needs)
        i, j, sim = best_pair(q_needs, work_texts, n_emb, w_emb)
        if sim > 0.30:
            work = candidate.works[j]
            reasons.append(Reason(
                kind="evidence_paper",
                text=(
                    f"Their recent paper *\"{work['title']}\"* is topically close "
                    f"to your need."
                ),
                score=0.0,  # supporting evidence, not a separate score
                evidence=[{
                    "claim": work["title"],
                    "source": "openalex",
                    "source_ref": work.get("id"),
                    "about": "candidate work",
                }],
            ))

    # 5. Cross-discipline bonus. The paper's whole point is bridging silos.
    if query.discipline.lower() != candidate.discipline.lower():
        reasons.append(Reason(
            kind="cross_discipline",
            text=(
                f"Cross-disciplinary pairing: {query.discipline} "
                f"<> {candidate.discipline}."
            ),
            score=W_CROSS_DISCIPLINE,
            evidence=[],
        ))

    score = sum(r.score for r in reasons)
    return score, reasons


def top_matches(query: Person, others: list[Person], n: int) -> list[Match]:
    matches = []
    for c in others:
        if c.id == query.id:
            continue
        s, rs = reasons_for(query, c)
        # Drop candidates with no real reason at all (only the cross-discipline
        # bonus would be a hollow match).
        substantive = [r for r in rs if r.kind in {"they_offer_you_seek",
                                                    "you_offer_they_seek",
                                                    "shared_interest"}]
        if not substantive:
            continue
        matches.append(Match(person=c, score=s, reasons=rs))
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:n]


# ---------- presentation ----------

def render_match(rank: int, m: Match) -> str:
    p = m.person
    out = []
    out.append(f"\n{rank:>2}. {p.name}  —  {p.discipline}, {p.affiliation}")
    out.append(f"    score: {m.score:.3f}")
    for r in m.reasons:
        out.append(f"    • [{r.kind}] {r.text}")
        for ev in r.evidence:
            ref = f" ({ev['source']}: {ev['source_ref']})" if ev.get("source_ref") else f" ({ev['source']})"
            out.append(f"        — evidence: \"{ev['claim']}\"{ref}")
    return "\n".join(out)


def list_people(people: list[Person]) -> None:
    for p in people:
        print(f"  {p.id}  {p.name:<28}  {p.discipline}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Collab-web match-loop spike")
    ap.add_argument("--who", help="Person ID to find matches for (e.g. p01)")
    ap.add_argument("--n", type=int, default=10, help="Number of matches (default 10)")
    ap.add_argument("--list", action="store_true", help="List seeded people and exit")
    args = ap.parse_args()

    people = load_profiles()

    if args.list or not args.who:
        list_people(people)
        if not args.who:
            print("\nUsage: python match.py --who <id>", file=sys.stderr)
            return 0 if args.list else 1
        return 0

    by_id = {p.id: p for p in people}
    if args.who not in by_id:
        print(f"Unknown person id: {args.who}", file=sys.stderr)
        return 1

    query = by_id[args.who]
    print(f"\nQuery: {query.name}  ({query.discipline}, {query.affiliation})")
    print(f"  Seeking: {'; '.join(query.seeking) or '(none)'}")
    print(f"  Needs:   {'; '.join(query.needs) or '(none)'}")

    matches = top_matches(query, people, n=args.n)
    if not matches:
        print("\nNo substantive matches found in seed data.")
        return 0

    print(f"\nTop {len(matches)} matches:")
    for i, m in enumerate(matches, 1):
        print(render_match(i, m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
