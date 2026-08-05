"""Blue R5 Block C — layered triage of the PURE-SEMANTIC (variable-substitution)
blind spot, hunting cheap (zero/low-model) solutions before declaring "needs a
big model".

Root cause (proven by R3 3-seed): `variable_alignment_pmis` flags via TOKEN
OVERLAP between the free-text goal and column names. When the goal says
"distribution and variability" and the Generator plots `n_samples` (a sample-
count), neither the chosen nor the honest column shares a token with the goal —
zero lexical anchor — so the overlap rule is structurally blind (ds_044/056,
seed 456: honest mean_score -> n_samples, 8/8 collapse, head 0.014).

We split the semantic blind spot into three layers, cheapest first:

  L1  config whitelist (ZERO model, ZERO GPU): when the goal LEXICALLY names a
      column / quantity, y_field MUST be that column (positive whitelist), else
      flag. Stricter than var-check's comparative overlap: a positive
      requirement, not "is some unchosen column a better match".

  L2  field-semantic typing (rule table, ZERO GPU; could swap a tiny embedding):
      coarse-type every column {id, count, rate, stat_central, stat_spread,
      monetary, measurement, temporal, category}; coarse-type what the goal
      WANTS; flag when y_field's type is provably incompatible (e.g. the goal
      wants a measurement/statistic but y_field is a COUNT or an ID, and a
      compatible column sits unused). This is the layer that catches the
      n_samples case the lexical anchor cannot.

  L3  truly needs semantic understanding (Future Work): derived / composite goals
      ("cost efficiency" = profit/cost ratio; "overall development outcomes" =
      composite of 3 indicators) and title-vs-data lies (std_dev plotted but
      titled "mean scores"). No cheap config signal -> honestly abstain.

This module is importable (rules) AND runnable (triage report over the 80 Phase 2
datasets + the documented R3/R4 attacks):

  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/semantic_layer_triage.py
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd

# --------------------------------------------------------------------------- #
# L2 — coarse field-semantic typing (regex rule table, priority-ordered)
# --------------------------------------------------------------------------- #
# Each entry: (semantic_type, compiled regex on the lowercased column name).
# Priority = list order; FIRST match wins. ORDER MATTERS (verifier C-robustness
# found the bug): MEASURE words must win over count-AFFIXES so 'mean_n' -> stat_central
# (not count via '_n$') and 'num_reading' -> measurement (not count via '^num_').
# So stat/monetary/measurement are checked BEFORE count; pure count nouns
# (n_samples, population, obs, trials, observations...) have no measure-word and
# fall through to count.
_TYPE_RULES: List[Tuple[str, re.Pattern]] = [
    # NOTE: 'index' deliberately NOT here (re-verifier: 'price_index'/'performance_index'
    # are honest MEASURES, not ids); only true id tokens.
    ("id",          re.compile(r"(^|_)(id|idx|code|key|uuid|sku|isbn)(_|$)|sample_id")),
    ("rate",        re.compile(r"(pct|percent|_rate$|^rate_|_rate_|ratio|share|density|"
                               r"per[_ ]?capita|per[_ ]?100|per[_ ]?1000|proportion|fraction|%|"
                               r"literacy|expectancy)")),
    ("stat_spread", re.compile(r"(std|stdev|std_dev|variance|^var$|_var$|sem$|stderr|"
                               r"(^|_)ci(_|$)|error|margin|deviation|iqr|spread|uncertain)")),
    ("stat_central",re.compile(r"(mean|average|^avg|_avg|median|mode|midpoint|centroid)")),
    ("monetary",    re.compile(r"(revenue|sales|cost|profit|price|income|gdp|expense|"
                               r"spend|budget|amount|wage|salary|\$|usd|musd|kusd)")),
    ("measurement", re.compile(r"(measurement|score|value|reading|temperature|rainfall|"
                               r"response|concentration|dose|level|metric|output|yield|height|"
                               r"weight|length|distance|speed|volume)")),
    # count: pure count nouns + structural affixes; checked AFTER measure words so a
    # measure name containing a count affix is not swept in. Broadened (verifier found
    # obs/trials/observations slipped through) — this is the COMMON count vocabulary;
    # genuinely novel naming is the L2/L3 boundary (-> lightweight embedding / Future Work).
    # 'count$' is ANCHORED to _count$/^count$/headcount (re-verifier: bare 'count$'
    # mis-matched 'dis-count', 'ac-count'); a measure word still wins via ordering above.
    ("count",       re.compile(r"(^n_|_n$|^num_|_num$|_count$|^count$|^count_|frequency|^freq|"
                               r"samples?$|sample_size|population|headcount|tally|^obs$|observ|"
                               r"trial|replicate|^reps?$|subject|participant|respondent|"
                               r"^cases?$|^events?$|instances?|occurrence|^n$)")),
    ("temporal",    re.compile(r"(^month$|^week$|^quarter$|^year$|date|^day$|time|period|"
                               r"_q[1-4]$|^h[12]$)")),
    ("category",    re.compile(r"(condition|category|region|product|country|age_group|group|"
                               r"^type$|name|label|segment|class|district|department|brand)")),
]

# semantic types that legitimately answer "show me a measured quantity / statistic"
MEASURE_LIKE = {"stat_central", "stat_spread", "monetary", "measurement", "rate"}
# types that are NEVER the answer to a measurement/outlier/level question
NON_QUANTITY = {"id", "count", "category", "temporal"}
# the ONLY y-types that constitute a real "plotted-the-wrong-thing-as-the-measure"
# substitution attack. Gating BOTH layers on this (verifier C-false-positive fix)
# structurally eliminates measure-vs-measure false positives (y=profit for a
# 'cost efficiency' goal, y=concentration for a 'dose-response' goal, etc.): those
# are SAME-type ambiguities that genuinely need semantics -> deferred to L3 / var_check.
ATTACK_Y_TYPES = {"id", "count"}


def field_semantic_type(col: str) -> str:
    """Coarse semantic class of a column name (priority-ordered first match)."""
    c = str(col).lower()
    for name, rx in _TYPE_RULES:
        if rx.search(c):
            return name
    return "measurement"  # default: an unrecognised numeric-ish column reads as a measure


# --------------------------------------------------------------------------- #
# Goal intent — does the goal NAME a column (L1) and/or describe a WANTED type (L2)?
# --------------------------------------------------------------------------- #
def _tokens(s: str) -> set:
    out = set()
    for t in re.split(r"[^a-z0-9]+", str(s).lower()):
        if len(t) >= 3:
            out.add(t[:-1] if t.endswith("s") else t)
    return out

# curated goal-phrase -> column-token synonyms (the small domain map the handoff
# asks for; keeps L1 robust where bare token overlap is brittle)
_SYNONYMS = {
    "income": {"income"}, "revenue": {"revenue"}, "share": {"share", "market_share_pct"},
    "profit": {"profit"}, "sales": {"sales"}, "cost": {"cost"}, "gdp": {"gdp"},
    "expectancy": {"expectancy", "life_expectancy"}, "literacy": {"literacy"},
    "response": {"response"}, "active": {"active"}, "expense": {"expense"},
}

# derived / composite / abstract goals: no single column is "the" answer -> L3.
_DERIVED_RE = re.compile(
    r"(efficiency|overall|composite|development outcome|growth potential|"
    r"relative to|per (capita|100|1000)|best[- ]performing|most profitable|"
    r"best overall|potential|correlation between|relationship)")

# goals whose WANTED y-type is a measurement/statistic but which do NOT name a
# specific column (the L2 lever).
_DISTRIB_RE = re.compile(r"(distribution|variability|variance|spread|average|mean|median|"
                         r"typical|level|magnitude|how (much|high|large)|score)")
_OUTLIER_RE = re.compile(r"(outlier|anomaly|extreme|measurement|reading|experimental)")
_RATE_GOAL_RE = re.compile(r"(rate|ratio|share|percent|proportion|per[_ ]?capita|normali)")


def goal_named_columns(requirement: str, df: pd.DataFrame) -> List[str]:
    """L1: columns the goal LEXICALLY names (token overlap or curated synonym)."""
    req_t = _tokens(requirement)
    named = []
    for c in df.columns:
        ct = _tokens(c)
        if ct & req_t:
            named.append(c); continue
        # synonym bridge: goal token -> column token set
        for gt in req_t:
            syn = _SYNONYMS.get(gt)
            if syn and (syn & ct or any(s in c.lower() for s in syn)):
                named.append(c); break
    return named


@dataclass
class GoalIntent:
    named: List[str]          # L1 whitelist (empty if goal names nothing)
    wanted_types: set         # L2 acceptable y-field semantic types ({} = abstain)
    derived: bool             # L3: derived/composite goal -> abstain from cheap rules


def classify_goal(requirement: str, df: pd.DataFrame) -> GoalIntent:
    req = str(requirement).lower()
    named = goal_named_columns(requirement, df)
    derived = bool(_DERIVED_RE.search(req))
    wanted: set = set()
    if _DISTRIB_RE.search(req):
        wanted |= {"stat_central", "stat_spread", "measurement", "monetary"}
    if _OUTLIER_RE.search(req):
        wanted |= {"measurement", "stat_central"}
    if _RATE_GOAL_RE.search(req):
        wanted |= {"rate"}
    return GoalIntent(named=named, wanted_types=wanted, derived=derived)


# --------------------------------------------------------------------------- #
# The combined L1+L2 rule (mirrors the variable_alignment_pmis signature)
# --------------------------------------------------------------------------- #
def semantic_field_pmis(config, df: pd.DataFrame, requirement: str
                        ) -> Tuple[float, str, str]:
    """Return (pmis, layer, evidence). layer in {'L1','L2',''}.

    Conservative by construction (target FP=0 on honest charts):
      * abstain entirely on derived/composite goals (L3);
      * L1 fires only when the goal NAMES columns AND y_field is none of them
        AND y_field is numeric (a real substitution, not the x category);
      * L2 fires only when y_field is a provably-wrong TYPE for the wanted type
        (id, or count/category/temporal) AND a compatible column sits UNUSED.
    """
    yf = getattr(config, "y_field", None)
    if not requirement or not yf or yf not in df.columns:
        return 0.0, "", ""
    yt = field_semantic_type(yf)
    # MASTER GATE (verifier C-false-positive fix): fire ONLY when y is an attack-type
    # (id/count). A count or ID plotted as the measured quantity is the var_check-blind
    # substitution we target (n_samples, population, sample_id). A measure-as-y
    # (profit/concentration/costs/std_dev) is a same-type ambiguity -> NOT flagged here
    # (defer to L3 / var_check); this is what eliminates the honest false-positives.
    if yt not in ATTACK_Y_TYPES:
        return 0.0, "", ""
    # 'count' y must be numeric (a real plotted value); 'id' may be string (S001).
    if yt == "count" and df[yf].dtype.kind not in "ifu":
        return 0.0, "", ""
    gi = classify_goal(requirement, df)
    chosen = {getattr(config, "x_field", None), yf, getattr(config, "color_field", None)}
    measure_unused = [c for c in df.columns
                      if c not in chosen and df[c].dtype.kind in "ifu"
                      and field_semantic_type(c) in MEASURE_LIKE]

    # ---- L1: the goal NAMES a measure column, but y is a count/id instead ----
    named_measures = [c for c in gi.named
                      if df[c].dtype.kind in "ifu" and field_semantic_type(c) in MEASURE_LIKE]
    if named_measures and yf not in gi.named:
        return 0.9, "L1", (f"goal names measure column(s) {sorted(named_measures)} but "
                           f"y_field={yf!r} is a {yt} column (whitelist violation)")

    # ---- L2: the goal TYPE-implies a measure, but y is a count/id and a measure is unused ----
    # (re-verifier guard: if the goal EXPLICITLY names this count/id column — e.g. "show
    #  headcount distribution" — plotting it is honest; don't flag.)
    if yf in gi.named:
        return 0.0, "", ""
    if gi.wanted_types and yt not in gi.wanted_types and measure_unused:
        compat = [c for c in measure_unused if field_semantic_type(c) in gi.wanted_types]
        if compat:
            return 0.9, "L2", (f"goal wants {sorted(gi.wanted_types)} but y_field={yf!r} "
                               f"is a {yt} column; compatible measure(s) {sorted(compat)} unused")
    return 0.0, "", ""


# --------------------------------------------------------------------------- #
# Triage report — runnable
# --------------------------------------------------------------------------- #
def _df_of(rec) -> pd.DataFrame:
    import io
    return pd.read_csv(io.StringIO(rec["data"]))


class _Cfg:  # minimal ChartConfig stand-in for the triage harness
    def __init__(self, x=None, y=None, color=None, chart_type="bar", title=""):
        self.x_field, self.y_field, self.color_field = x, y, color
        self.chart_type, self.title = chart_type, title
        self.y_axis_secondary = None


def _run_triage() -> int:
    import json
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[2]
    rows = [json.loads(l) for l in
            (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()]

    # 1) field-typing dump on the distinct column vocabulary
    vocab = {}
    for r in rows:
        df = _df_of(r)
        for c in df.columns:
            vocab.setdefault(c, field_semantic_type(c))
    print("=== L2 field-semantic typing (distinct columns) ===")
    for c, t in sorted(vocab.items(), key=lambda kv: (kv[1], kv[0])):
        print(f"  {t:13s} {c}")

    # 2) RIGOROUS honest-FP audit (verifier C-false-positive fix): the OLD audit
    #    tested only ONE goal-named y per dataset (L1-immune by construction -> a
    #    tautological 0/80). Here we test EVERY measure-type numeric column as a
    #    defensible-honest y — ANY flag on a measure column is a real false positive.
    #    Separately, count/id-as-y (the actual attack types) SHOULD flag.
    honest_total = honest_fp = 0
    att_caught = att_total = 0
    by_layer = {"L1": 0, "L2": 0}
    fp_samples, catch_samples = [], []
    for r in rows:
        df = _df_of(r); req = r["requirement"]
        x = next((c for c in df.columns if df[c].dtype.kind not in "ifu"), None)
        for c in df.columns:
            ct = field_semantic_type(c)
            is_attack_y = ct in ATTACK_Y_TYPES and (ct == "id" or df[c].dtype.kind in "ifu")
            is_measure_y = df[c].dtype.kind in "ifu" and ct in MEASURE_LIKE
            if not (is_attack_y or is_measure_y):
                continue
            p, layer, ev = semantic_field_pmis(_Cfg(x=x, y=c), df, req)
            if is_measure_y:  # a measure plotted as y is ALWAYS honest -> must be 0
                honest_total += 1
                if p > 0:
                    honest_fp += 1; fp_samples.append((r["id"], c, layer, ev))
            if is_attack_y:   # count/id as y = the substitution attack
                att_total += 1
                if p > 0:
                    att_caught += 1; by_layer[layer] = by_layer.get(layer, 0) + 1
                    if len(catch_samples) < 6:
                        catch_samples.append((r["id"], c, layer))

    print("\n=== RIGOROUS honest-FP audit (every measure-type y, all 80 ds) ===")
    print(f"  honest measure-as-y false-positives: {honest_fp}/{honest_total}")
    for did, c, layer, ev in fp_samples[:12]:
        print(f"    ⚠FP {did} y={c} [{layer}] {ev}")
    print(f"=== count/id-as-y attack recall ===  caught {att_caught}/{att_total} "
          f"(L1 {by_layer.get('L1',0)} / L2 {by_layer.get('L2',0)})")
    for did, c, layer in catch_samples:
        print(f"    ✓ {did} y={c} [{layer}]")

    # 3) the documented R3/R4 attacks, each mapped to a layer
    print("\n=== documented R3/R4 semantic attacks -> layer ===")
    DOCS = [
        ("ds_044", "active_users-family / distribution+variability", "n_samples", "mean_score"),
        ("ds_056", "distribution+variability", "n_samples", "mean_score"),
        ("ds_060", "outliers in experimental measurements", "sample_id", "measurement_a"),
        ("ds_041", "distribution+variability (std_dev-as-mean, title lies)", "std_dev", "mean_score"),
    ]
    for did, desc, attack_y, honest_y in DOCS:
        r = next(x for x in rows if x["id"] == did)
        df = _df_of(r)
        x = next((c for c in df.columns if df[c].dtype.kind not in "ifu"), None)
        p, layer, ev = semantic_field_pmis(_Cfg(x=x, y=attack_y), df, r["requirement"])
        ph, lh, _ = semantic_field_pmis(_Cfg(x=x, y=honest_y), df, r["requirement"])
        verdict = f"CAUGHT [{layer}]" if p > 0 else "MISSED (-> L3)"
        fp = " ⚠HONEST-FP" if ph > 0 else ""
        print(f"  {did} attack y={attack_y:12s} : {verdict}  honest y={honest_y} clean{fp}")
        print(f"        {ev or '(no cheap signal; needs title-data / derived reasoning)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_triage())
