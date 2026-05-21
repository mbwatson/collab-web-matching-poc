# Architecture

This document describes the design of the proof-of-concept matcher in this
repository — what it does, why it's shaped the way it is, and what it
deliberately doesn't do.

## 1. Motivation

This POC is motivated by Sharanowski et al., *A Social Web to Stimulate
Interdisciplinary Collaborations*
([10.1093/icb/icaf033](https://doi.org/10.1093/icb/icaf033)). The paper
catalogs why researchers struggle to find cross-disciplinary collaborators:

- **Discovery friction** — social homophily, the Matthew effect, jargon
  barriers, information overload.
- **Tooling fragmentation** — general-purpose platforms aren't
  science-specialized, and combining several causes friction.
- **Trust & equity gaps** — power dynamics, fear of IP theft, and
  institutional silos suppress participation from junior and marginalized
  researchers.

## 2. Hypothesis being tested

> A researcher should be able to see **~10 plausible collaborators, each
> with a concrete, evidence-backed reason** for the match.

Two implications follow from this single hypothesis, and both shape the
code:

- The hard problem is **retrieval + ranked recommendation with
  attributable reasons**, not graph traversal or network visualization.
- **"Reasons" are a first-class requirement.** Every recommendation must
  cite the evidence that produced it (a paper, a self-claimed skill, a
  stated need); the user must, in a real product, be able to correct that
  evidence.

## 3. Data shape

Each profile in `profiles.json` represents a researcher with:

- `name`, `affiliation`, `discipline` — identifying / displayable fields.
- `skills` — *what they offer*. Each is `{label, source, source_ref?}`.
- `interests` — topical areas they care about.
- `seeking` — short labels for skills/expertise they want from a partner.
- `needs` — free-text "looking for…" statements.
- `recent_works` — papers (`{title, abstract, id}`), used both as
  semantic context and as supporting evidence for inferred claims.

### Provenance envelope

Every claim about a person carries a `source`:

```
{ source: 'user' | 'orcid' | 'openalex' | 'github' | 'inferred',
  source_ref: '<external id, optional>' }
```

This is the most important schema decision. The "reasons" feature needs
to cite evidence — *no provenance, no reasons.* It also gives a real
product a basis for distinguishing user-claimed facts from inferred ones,
and for letting users correct or reject inferences before they appear on
a public profile.

## 4. Matching algorithm

For a query person Q and each candidate C, the matcher computes a small
set of scored signals and emits a structured `Reason` for each.

| Signal | Weight | What it captures |
|---|---:|---|
| `they_offer_you_seek` | 0.40 | Best cosine similarity between C's skills and Q's (seeking + needs). |
| `you_offer_they_seek` | 0.40 | Best cosine similarity between Q's skills and C's (seeking + needs). |
| `shared_interest` | 0.15 | Best cosine similarity between the two interest lists. |
| `cross_discipline` | 0.05 | Flat bonus when disciplines differ. |
| `evidence_paper` | — | Supporting only: the candidate work topically closest to Q's needs, attached to the top "they offer" reason. |

The composite score is the weighted sum. Candidates with no substantive
reason (i.e., only the cross-discipline bonus) are dropped before ranking.

### Why complementarity, not similarity

A naïve "embed the whole profile and rank by cosine similarity" approach
returns people who *look like you* — directly reinforcing the homophily
the paper warns against. The matcher instead pairs **what you offer**
against **what they seek** (and vice versa), making complementarity the
dominant signal and shared interest a secondary one.

### Embeddings

Profile fields are encoded with
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
a small (~80 MB) local model. L2-normalized embeddings are compared with
plain dot products. No LLM, no third-party API.

### Reasons

Every signal that contributes to the score also produces a `Reason`
object containing a human-readable summary and a list of evidence items
(each carrying its source). The console output formats these directly;
in a real product an LLM would render them to polished natural language,
but the citation surface — the actual hard part — is already in place.

## 5. What this POC is not

- **Not a production service.** No database, no API surface, no service
  boundary, no auth, no persistence beyond the JSON file.
- **Not a quality benchmark.** The 20 seed profiles are hand-crafted to
  exercise the algorithm, not representative of any real population. The
  scoring weights are tuned by eyeball, not against a labeled set.
- **Not an LLM-based recommender.** It deliberately uses only local
  embeddings + simple cosine math, both to keep the demo self-contained
  and to make the role of an LLM (rendering, not ranking) explicit.

## 6. Known limitations observed during development

- **Topical overlap can outrank skill-to-need fit.** In one run, a
  paleontologist outranked a computer-vision researcher for a marine
  ecologist needing ML help, because both candidates' profiles had heavy
  "coral" overlap. The bi-encoder cosine signal alone is not always
  discriminating enough on the critical `they_offer_you_seek` pair.
- **Hand-tuned weights.** The numbers in §4 were chosen by eyeballing
  ~20 profiles; they're knobs, not science.
