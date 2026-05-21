# Collaborator-Matching POC

A small end-to-end proof-of-concept that takes a researcher's profile — their
declared skills, interests, open needs, and recent publications — and returns
ten plausible collaborators, each accompanied by a concrete,
evidence-grounded explanation that cites the specific skill, stated need, or
published paper behind the recommendation. The prototype runs entirely on a
local open-source language model with no third-party API dependencies,
deliberately weights *complementarity* (their expertise meets your needs and
vice versa) over surface similarity to counteract the documented tendency of
researchers to recruit from within their existing networks, and surfaces
non-obvious cross-disciplinary pairings on hand-crafted test data (e.g.,
matching a marine ecologist seeking machine-learning expertise to a
computer-vision researcher actively looking for ecological data, and matching
a chemist with available NMR capacity to a chemical ecologist holding 120
uncharacterized reef extracts). Critically, every recommendation traces back
to a verifiable source — a user-claimed skill, an ORCID-linked publication,
or an inferred-and-confirmed assertion — establishing the transparency and
user-correctability that any trustworthy collaboration platform depends on.

## What's in the repo

| File | Purpose |
|---|---|
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Design notes: the hypothesis being tested, the data shape, how the matching algorithm works, and the limitations of this prototype. |
| `match.py` | The matching script. Loads profiles, embeds them, ranks candidates with complementarity-biased scoring, and prints structured reasons. |
| `profiles.json` | Twenty hand-crafted researcher profiles spanning disciplines, chosen to exercise cross-disciplinary matching. |
| `pyproject.toml` | Project metadata and dependencies (`numpy`, `sentence-transformers`). |
| `uv.lock` | Pinned dependency versions for reproducible installs. |

## Running it locally with `uv`

[`uv`](https://docs.astral.sh/uv/) is a fast Python package manager from
Astral. If you don't already have it:

```sh
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# or via pipx / homebrew / etc. — see https://docs.astral.sh/uv/getting-started/installation/
```

Then, from the project root:

```sh
# 1. Install pinned dependencies into an isolated environment.
#    Creates .venv/ and uses the versions in uv.lock.
uv sync

# 2. List the seeded researchers.
uv run match.py --list

# 3. Get the top 10 matches for a given person.
uv run match.py --who p01

# 4. Or get a different number of matches.
uv run match.py --who p10 --n 5
```

The first run will download a small sentence-embedding model
(`all-MiniLM-L6-v2`, ~80 MB) on demand, cached locally for subsequent
runs. No API keys, no network calls beyond that one-time model download.

## What you'll see

A query header followed by ten ranked matches. Each match shows the
candidate, a score, and a list of reasons. Each reason cites the evidence
behind it (`user`-declared, `openalex` publication, etc.) so the result is
fully auditable. Truncated example:

```
Query: Dr. Aisha Okafor  (Marine Ecology, University of Cape Town)
  Seeking: machine learning for image classification; Bayesian hierarchical modeling
  Needs:   Looking for a collaborator to help classify ~80,000 reef survey images
           and quantify uncertainty in trend estimates.

Top 10 matches:

 2. Dr. Grace Olsen  —  Statistics, University of Washington
    score: 0.602
    • [they_offer_you_seek] They offer **Bayesian hierarchical modeling**, which
      matches your stated need: "Bayesian hierarchical modeling"
        — evidence: "Bayesian hierarchical modeling" (user)
    • [you_offer_they_seek] You offer **long-term field monitoring**, which matches
      their stated need: "ecologists with messy field data and real decisions to make"
        — evidence: "long-term field monitoring" (user)
    • [evidence_paper] Their recent paper *"Hierarchical models for sparse
      ecological time series"* is topically close to your need.
        — evidence: ... (openalex: W701)
    • [cross_discipline] Cross-disciplinary pairing: Marine Ecology <> Statistics.
```

## Scope and caveats

This is a proof-of-concept, not a production service. It has no database,
no API surface, no LLM rendering step (reasons are structured citations
that an LLM would translate to natural language in production), and no
ingestion from real scholarly sources — every profile is hand-crafted to
exercise the algorithm. Scoring weights are tuned by eyeball on the seed
data, not against a labeled benchmark. Treat the output as a demonstration
of the *shape* of the headline experience, not a quality measurement.
