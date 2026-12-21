import os
import re
import sys
import ast
import json
import threading
import time
import uuid
import asyncio
import shlex
import argparse
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage

# Reuse the raw JSONL logger from chatbot_tracing.py (next to this file first,
# then the installed bdikit package).
try:
    from chatbot_tracing import JSONLTraceLogger, TRACES_DIR
except ImportError:
    from bdikit.chatbot_tracing import JSONLTraceLogger, TRACES_DIR


class SlimJSONLTraceLogger(JSONLTraceLogger):
    """Raw log with only the events the provenance importer reads: tool calls, tool
    results, model outputs and errors. The chain and llm_start events repeat the whole
    conversation at every step (over 99% of the full log's size) and are skipped."""

    KEEP = {"tool_start", "tool_end", "tool_error", "llm_end", "llm_error"}

    def _write(self, event, run_id, parent_run_id, **fields):
        if event in self.KEEP:
            super()._write(event, run_id, parent_run_id, **fields)


# ---------------------------------------------------------------------------
# System prompt: read it from chatbot.py so both stay in sync.
# (chatbot.py relaunches Streamlit on import, so we parse it instead.)
# ---------------------------------------------------------------------------
def load_system_prompt():
    candidates = [os.path.join(HERE, "chatbot.py")]
    try:
        import bdikit

        candidates.append(os.path.join(os.path.dirname(bdikit.__file__), "chatbot.py"))
    except ImportError:
        pass
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            tree = ast.parse(f.read())
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "prompt" for t in node.targets
                )
                and isinstance(node.value, ast.Constant)
            ):
                return node.value.value, path
    raise RuntimeError("Could not find the `prompt` string in chatbot.py")


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------
OPENAI_REASONING = re.compile(r"^(openai/)?(o\d|gpt-[5-9])", re.IGNORECASE)


def build_llm(model, effort):
    if OPENAI_REASONING.match(model):
        # Same idea as Roque's script: Responses API + detailed reasoning summary.
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            sys.exit(
                f"langchain-openai is not installed for this Python ({sys.executable}).\n"
                f"Fix: {sys.executable} -m pip install langchain-openai"
            )

        return ChatOpenAI(
            model=model.split("/", 1)[-1] if model.startswith("openai/") else model,
            use_responses_api=True,
            reasoning={"effort": effort, "summary": "detailed"},
            max_retries=1,
            timeout=300,
        )

    # Any other model goes through LiteLLM, same as chatbot.py: Claude
    # (anthropic/...), Gemini (gemini/...), DeepInfra, Portkey, local models...
    from langchain_litellm import ChatLiteLLM

    kwargs = {}
    if re.search(r".+/@.+", model):  # Portkey, same as chatbot.py
        kwargs = {
            "api_base": os.getenv("PORTKEY_API_BASE"),
            "extra_headers": {"x-portkey-api-key": os.getenv("PORTKEY_API_KEY")},
        }
    model_kwargs = {}
    if effort:
        # Ask for reasoning when the provider supports it; LiteLLM drops the
        # parameter for models that don't. Reasoning comes back as
        # reasoning_content / thinking blocks, which the tracer captures.
        model_kwargs = {"reasoning_effort": effort, "drop_params": True}
    return ChatLiteLLM(
        model=model,
        streaming=True,
        max_retries=1,
        timeout=300,
        model_kwargs=model_kwargs,
        **kwargs,
    )


# Extra instructions appended to chatbot.py's prompt (turn off with --plain).
TRACE_INSTRUCTIONS = """

========================
EXPLAIN EACH STEP (for the trace)
========================
Every tool has a required `why` argument. Fill it with one short sentence saying
why you are calling this tool and why you chose this method. Example:
why: "Gender and Race look like exact name matches, so a cheap non-LLM method is enough."

========================
CHOOSING METHODS
========================
You may use ANY bdi-kit method, not only the defaults. Always set the `method`
argument explicitly. Pick the method that gives the best answer for the least cost.

Schema matching (match_schema):
- No LLM, cheap: coma, cupid, similarity_flooding, distribution_based, jaccard_distance,
  two_phase, max_val_sim, magneto_zs_bp, magneto_ft_bp
- Uses an LLM, more accurate on hard columns, costs tokens: magneto_zs_llm, magneto_ft_llm, llm
Ranking alternatives (rank_schema_matches): max_val_sim, magneto_zs_bp, magneto_ft_bp,
  magneto_zs_llm, magneto_ft_llm, llm
Value matching (match_values): edit_distance, tfidf, embedding (no LLM);
  llm, llm_numeric (use an LLM)
Ranking values (rank_value_matches): tfidf, embedding

Good to know when choosing (you decide which method fits best):
- The "llm" methods (schema llm, value llm/llm_numeric) send the WHOLE list of target
  options to the matcher LLM. GDC has 736 columns, and some fields allow hundreds or
  thousands of values (e.g. the site field allows 333, the diagnosis field 2625).
  With lists that big these methods are very slow (10+ minutes) or too big for the
  matcher LLM (context error). preview_domain tells you how many values a field allows.
- The magneto methods first narrow the candidates with a small model, so they scale
  to big targets.

Call get_available_schema_matching_algorithms / get_available_value_matching_algorithms
if you need the descriptions. If a method fails or gives weak results, say so and try another.
When you need alternatives for several columns, pass them all in ONE call
(the `attributes` argument takes a list) instead of one call per column.
When you need to look at several columns (preview_domain), request them ALL in the
same step as parallel tool calls, not one per step. Make ALL fixes of a step in ONE
call: update_schema_matchings / update_value_matchings take a list of changes.
Only check columns that are flagged (low score, odd name/value fit); do not re-check
confident matches.
preview_domain of a big target field shows the field meaning and only the values
closest to the source values; all other values are still allowed. Use
rank_value_matches to look for others instead of previewing again.

========================
WORKFLOW: SCHEMA -> VALUES -> HARMONIZE
========================
Work in three stages and STOP after each one so the user can review:
1. Schema matching: run match_schema, review, show the table, then ask the user
   to confirm or change matches before value matching.
2. Value matching: when the user says go ahead, run match_values for the matched
   columns (all of them - this is biomedical data, do not skip any). Columns whose
   target has no fixed list of values (numbers like BMI, Age) are kept as-is
   automatically; tell the user which ones. Show the results and ask the user to
   confirm or change them.
3. Harmonization: when the user says go ahead, ask for the output folder if they
   did not give one, then call materialize_mapping and report the saved file path.
   Use file paths exactly as the user wrote them (keep spaces). You cannot create
   folders. The file name is set automatically to
   <dataset>_<model>_<date>_<time>_harmonized.csv, so do not promise another name. Save ONLY in the
   folder the user gave; if it fails, ask the user instead of picking another folder.

BEING ACCURATE
- Every correction must be made with a tool: update_schema_matchings for columns,
  update_value_matchings for values. Only call something "AI-corrected" after that
  tool call succeeded; a correction that exists only in your answer is not saved.
- If a source value is an unclear code or abbreviation (e.g. "TN", "NA", "X") and you
  are not sure what it means, ask the user instead of guessing.
- Before mapping a sample or tissue code (e.g. "T", "TN", "N"), check what one row
  of the dataset is: a patient/case or a sample. If rows are patients, a code like
  "TN" may describe which samples the patient has (tumor + normal), not the tissue of
  that row. Explain this to the user and ask which mapping they want.
- Treat similar values the same way (e.g. all nationalities, all spellings of "white"
  in an ethnicity column). Decide one rule for the group, say it in your answer, and if
  you are unsure which rule is right, ask the user once for the whole group.
- If a tool result contains a WARNING or NOTE, follow it and tell the user about it.
- After harmonizing, report only the columns the tool result says are in the file.
- Check that results make sense for the dataset before accepting them. If a method
  (especially a fallback after another method failed) gives matches from a clearly
  different domain (e.g. breast or lung terms for a kidney study, a lung cancer type
  for a kidney cancer), fix them with the update tools or ask the user; never pass
  them on as OK.

CHANGES ARE INCREMENTAL. Never redo work that is not affected by the user's change:
- "map X to Y": call update_schema_matchings for X only. If X already had value
  matches, re-run match_values for the pair (X, Y) only.
- "redo X with method M": call rank_schema_matches with attributes=[X] and method M,
  then update_schema_matchings for X with the best candidate. Do NOT re-run match_schema.
- "value v of X should be w": call update_value_matchings for that value only.
- "redo the values of X with method M": call match_values with attribute_matches
  set to only that column pair.
- Use the results you already have instead of recomputing.
If a message starts with "[Changes the user already made]", those changes are
already applied; take them into account and do not redo them.

APPROVED RESULTS ARE LOCKED. Results you already showed the user that their new
message does not mention count as approved. Do not change them or re-run them.
If a tool says LOCKED and you still think something is wrong, tell the user and ask.
"""


WHY_FIELD = {
    "type": "string",
    "description": "Required. One short sentence: why you are calling this tool now, "
    "and why you chose this method / these arguments.",
}


MAX_ROWS_FOR_LLM = 300  # bigger tool results are summarized before the model sees them

_ALLOWED_CACHE = {}


def target_allowed_values(target, attribute):
    """Allowed values of a target column: a list (empty = free values like numbers,
    e.g. GDC bmi / age_at_index), or None if unknown."""
    key = (target, attribute)
    if key in _ALLOWED_CACHE:
        return _ALLOWED_CACHE[key]
    allowed = None
    try:
        if target and os.path.exists(str(target)):
            import pandas as pd

            col = pd.read_csv(target, usecols=[attribute])[attribute]
            allowed = (
                []
                if pd.api.types.is_numeric_dtype(col)
                else list(col.dropna().unique())
            )
        else:
            from bdikit.standards.standard_factory import Standards

            meta = Standards.get_standard(target or "gdc").get_attribute_metadata(
                [attribute]
            )
            allowed = list(meta[attribute]["value_names"])
    except Exception:
        allowed = None
    _ALLOWED_CACHE[key] = allowed
    return allowed


_LAST_TARGET = {"path": "gdc"}  # last target schema a tool was called with


def value_not_allowed(tool_name, a):
    """Block a value change whose new value is not an allowed value of the target
    column (e.g. a value the model made up). The user's own words win: a value named
    in the user's latest message is let through. Returns a message, or None if fine."""
    if not tool_name.startswith("update_value_matching"):
        return None
    new = a.get("new_target_value")
    if new is None or str(new).strip() == "":
        return None
    allowed = target_allowed_values(_LAST_TARGET["path"], a.get("target_attribute"))
    if not allowed:  # None = unknown, [] = free values like numbers
        return None
    if str(new) in allowed:
        return None
    if str(new).lower() in LOCKS.text.lower():  # the user named this value: their call
        return None
    close = closest_names(allowed, [str(a.get("source_value", "")), str(new)], n=10)
    return (
        f"NOT SAVED: '{new}' is not an allowed value of '{a.get('target_attribute')}'. "
        f"Allowed values with similar words: {', '.join(map(str, close))}. These are "
        f"only spelling-based; for real candidates run rank_value_matches for this "
        f"source value. Pick an allowed value or ask the user."
    )


def split_value_pairs(pairs, target):
    """Pairs whose target has a fixed list of values (match them) vs free values (keep as-is)."""
    to_match, keep_as_is = [], []
    for p in pairs:
        allowed = target_allowed_values(target, p["target_attribute"])
        (keep_as_is if allowed == [] else to_match).append(p)
    return to_match, keep_as_is


def compact_for_llm(tool_name, rows):
    """Short summary of a big tool result for the model (full rows stay in the trace)."""
    if rows and "source_value" in rows[0]:
        groups = {}
        for r in rows:
            groups.setdefault(
                (r.get("source_attribute"), r.get("target_attribute")), []
            ).append(r)
        lines = [
            f"{tool_name} returned {len(rows)} value matches for {len(groups)} column pairs. "
            f"This is a summary per column (n = values, unmapped = no target value, low = score <= {LOW}). "
            "All matches are stored on the server; ask the user before changing them."
        ]
        for (src, tgt), rs in groups.items():
            unmapped = sum(1 for r in rs if _missing(r.get("target_value")))
            low = sum(
                1
                for r in rs
                if not _missing(r.get("target_value"))
                and _f(r.get("similarity")) <= LOW
            )
            ex = "; ".join(
                f"{r.get('source_value')!s:.30} -> {r.get('target_value')!s:.30}"
                for r in rs[:3]
            )
            lines.append(
                f"- {src} -> {tgt}: n={len(rs)}, unmapped={unmapped}, low={low}. e.g. {ex}"
            )
        return "\n".join(lines)
    head = json.dumps(rows[:MAX_ROWS_FOR_LLM], default=str)
    return f"{tool_name} returned {len(rows)} rows; first {MAX_ROWS_FOR_LLM} shown:\n{head}"


PREVIEW_FULL = 50  # up to this many values: every value with its full description
PREVIEW_ALL_NAMES = 300  # up to this many: every value, description cut short
PREVIEW_NAMES_ONLY = 1000  # up to this many: closest values + every other name
PREVIEW_CLOSEST = 100  # how many "closest to the source values" to show
_LAST_SOURCE = {"path": None}  # last source dataset a tool was called with


def _cut(text, n=80):
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: n - 3] + "..."


def source_values_for_target(attribute, schema_rows, source_path, limit=200):
    """Distinct values of the source column(s) currently matched to this target column."""
    cols = [
        r.get("source_attribute")
        for r in schema_rows or []
        if r.get("target_attribute") == attribute
    ]
    if not cols or not source_path or not os.path.exists(str(source_path)):
        return cols, []
    try:
        import pandas as pd

        have = set(file_columns(source_path) or [])
        df = pd.read_csv(source_path, usecols=[c for c in cols if c in have])
    except Exception:
        return cols, []
    vals = []
    for c in df.columns:
        for v in df[c].dropna().astype(str).unique():
            if v not in vals:
                vals.append(v)
            if len(vals) >= limit:
                return cols, vals
    return cols, vals


def closest_names(names, source_values, n=PREVIEW_CLOSEST):
    """Target value names that look most like the source values: shared words count
    more when they are rare among the target names ("renal" beats "carcinoma"), plus
    close spellings. Takes the best few per source value so every value gets some."""
    import difflib
    import math

    def words(x):
        return set(re.findall(r"[a-z0-9]+", str(x).lower())) - {
            "of",
            "and",
            "the",
            "or",
        }

    name_words = {name: words(name) for name in names}
    df = {}
    for ws in name_words.values():
        for w in ws:
            df[w] = df.get(w, 0) + 1
    total = max(len(names), 1)
    lower = {str(name).lower(): name for name in names}
    per_value = []
    k = max(5, min(25, n // max(len(source_values), 1)))
    for v in source_values:
        vw = words(v)
        scored = []
        for name, ws in name_words.items():
            shared = vw & ws
            if shared:
                score = sum(math.log(total / df[w]) for w in shared)
                scored.append((score - 0.01 * len(ws - vw), name))
        scored.sort(key=lambda x: -x[0])
        hits = [name for _, name in scored[:k]]
        for close in difflib.get_close_matches(str(v).lower(), list(lower), 3, 0.6):
            if lower[close] not in hits:
                hits.insert(0, lower[close])
        per_value.append(hits)
    picked = []
    for rank in range(max((len(h) for h in per_value), default=0)):
        for hits in per_value:  # round-robin over the source values
            if rank < len(hits) and hits[rank] not in picked:
                picked.append(hits[rank])
            if len(picked) >= n:
                return picked
    return picked


def compact_preview(rows, attribute, schema_rows=None, source_path=None):
    """Shorter preview of a target field for the model. The field meaning is sent once
    (the server repeats it on every row) and big value lists are cut down, so a
    reader still sees what the field means and the values that matter.
    Returns (text, note for the trace) or (None, None) to keep the original."""
    if not rows or not isinstance(rows[0], dict) or "value_name" not in rows[0]:
        return None, None
    n = len(rows)
    meaning = next(
        (
            r.get("attribute_description")
            for r in rows
            if r.get("attribute_description")
        ),
        "",
    )
    desc = {r.get("value_name"): r.get("value_description") for r in rows}
    lines = [f"preview_domain of '{attribute}': {n} allowed values."]
    if meaning:
        lines.append(f"Meaning: {' '.join(str(meaning).split())}")
    if n <= PREVIEW_FULL:
        lines.append("Values (name: description):")
        shown, cut = list(desc), None
    elif n <= PREVIEW_ALL_NAMES:
        lines.append("Values (name: short description):")
        shown, cut = list(desc), 80
    else:
        cols, src_vals = source_values_for_target(attribute, schema_rows, source_path)
        shown = closest_names(list(desc), src_vals) if src_vals else []
        many = "" if n <= PREVIEW_NAMES_ONLY else "Too many to list. "
        if shown:
            lines.append(
                f"{many}Closest to the values of source column(s) "
                f"{', '.join(map(str, cols))} (name: short description):"
            )
        elif many:
            shown = list(desc)[:PREVIEW_CLOSEST]
            lines.append(f"{many}The first {len(shown)} (name: short description):")
        cut = 80
    for name in shown:
        d = desc.get(name)
        d = "" if _missing(d) else (_cut(d, cut) if cut else " ".join(str(d).split()))
        lines.append(f"- {name}" + (f": {d}" if d else ""))
    rest = [name for name in desc if name not in shown]
    if rest and n <= PREVIEW_NAMES_ONLY:
        lines.append(f"All other allowed values ({len(rest)}, names only):")
        lines.append("; ".join(map(str, rest)))
        shown = shown + rest
    elif rest:
        lines.append(
            f"({len(rest)} more values not shown. They are all allowed; use "
            "rank_value_matches to find the best ones for specific source values.)"
        )
    note = (
        f"The model received a shorter preview: meaning once, "
        + (
            f"all {n} values"
            if len(shown) >= n
            else f"{n - len(rest)} of {n} values (the closest to the source values)"
        )
        + (" (descriptions shortened or left out)" if cut else "")
    )
    return "\n".join(lines), note


UPDATE_TOOLS = ("update_schema_matching", "update_value_matching")


def update_confirmation(name, a, rows):
    """Short reply for the model after a manual fix, instead of the whole table."""
    if name == "update_schema_matching":
        hit = [
            r for r in rows if r.get("source_attribute") == a.get("source_attribute")
        ]
        what = f"'{a.get('source_attribute')}' -> '{a.get('new_target_attribute')}'"
    else:
        hit = [
            r
            for r in rows
            if r.get("source_attribute") == a.get("source_attribute")
            and r.get("target_attribute") == a.get("target_attribute")
            and str(r.get("source_value")) == str(a.get("source_value"))
        ]
        what = (
            f"[{a.get('source_attribute')} -> {a.get('target_attribute')}] "
            f"'{a.get('source_value')}' -> '{a.get('new_target_value')}'"
        )
    if not hit:
        return (
            f"WARNING: nothing changed for {what}: no such row in the current results "
            f"(check the exact spelling of the names/value)."
        )
    return f"Done: {what} (similarity {a.get('new_similarity')}). Table now has {len(rows)} rows."


METHOD_LIST_FOR_TOOL = {
    "match_schema": ("bdikit.schema_matching.matcher_factory", "schema_matchers"),
    "rank_schema_matches": (
        "bdikit.schema_matching.matcher_factory",
        "topk_schema_matchers",
    ),
    "match_values": ("bdikit.value_matching.matcher_factory", "value_matchers"),
    "rank_value_matches": (
        "bdikit.value_matching.matcher_factory",
        "topk_value_matchers",
    ),
}


def allowed_methods(tool_name):
    """Methods the installed bdi-kit accepts for this tool (None = no check)."""
    where = METHOD_LIST_FOR_TOOL.get(tool_name)
    if not where:
        return None
    try:
        import importlib

        return list(getattr(importlib.import_module(where[0]), where[1]))
    except Exception:
        return None


def clean_path(value):
    """Remove invisible control characters the model sometimes types into a path
    (e.g. '\\x02/Users/...') and spaces around it; spaces inside are kept."""
    return re.sub(r"[\x00-\x1f\x7f]", "", value).strip()


def check_call(tool_name, arguments, file_tag=None):
    """Catch mistakes before the call reaches the server. Returns an error text
    for the agent, or None if the call can go ahead (arguments may be fixed)."""
    for k, v in list(arguments.items()):
        if k.endswith("_path") and isinstance(v, str):
            arguments[k] = clean_path(v)
    method = arguments.get("method")
    allowed = allowed_methods(tool_name)
    if isinstance(method, str) and allowed and method not in allowed:
        return (
            f"Error executing tool {tool_name}: method '{method}' is not available "
            f"for this tool (checked by agent.py, not sent to the server). "
            f"Choose one of: {', '.join(allowed)}"
        )
    if tool_name == "materialize_mapping":
        folder = os.path.expanduser(arguments.get("output_folder_path") or "")
        if not folder or not os.path.isdir(folder):
            return (
                f"Error executing tool materialize_mapping: the folder '{folder}' does "
                f"not exist. You cannot create folders. Ask the user to give an existing "
                f"folder or to create this one themselves. Do NOT pick a different "
                f"folder yourself."
            )
        # same naming as the trace files: <dataset>_<model>_<date>_<time>_harmonized.csv
        stem = os.path.splitext(
            os.path.basename(arguments.get("source_dataset_path") or "data")
        )[0]
        stamp = datetime.now().strftime("%Y-%m-%d_%I-%M%p")
        name = "_".join(p for p in (stem, file_tag, stamp, "harmonized") if p) + ".csv"
        base, ext = os.path.splitext(name)
        n = 2
        while os.path.exists(os.path.join(folder, name)):  # never overwrite a file
            name = f"{base}_{n}{ext or '.csv'}"
            n += 1
        arguments["file_name"] = name
    return None


def _is_missing(x):
    return x is None or (isinstance(x, float) and x != x) or str(x).strip() == ""


NO_TARGET_NAMES = {"", "none", "null", "nan"}


def _no_target(name):
    """True when a TARGET COLUMN name means "not mapped". Models un-map a column with
    "" or with the word "None"; both must stay out of the file. (Only for column
    names: a cell value such as "None" can be a real GDC value.)"""
    return _is_missing(name) or str(name).strip().lower() in NO_TARGET_NAMES


def harmonize_pairs(schema_rows, value_rows):
    """Column pairs that end up in the harmonized file: the value-matched pairs, plus
    the schema pairs of columns that had no value matching (same rule as the server)."""
    pairs, seen = [], set()
    for r in value_rows or []:
        key = (r.get("source_attribute"), r.get("target_attribute"))
        if key not in seen and not _no_target(key[1]):
            seen.add(key)
            pairs.append(key)
    done = {p[0] for p in pairs}
    for r in schema_rows or []:
        src, tgt = r.get("source_attribute"), r.get("target_attribute")
        if src not in done and not _no_target(tgt):
            done.add(src)
            pairs.append((src, tgt))
    return pairs


def duplicate_targets(pairs, column_order=None):
    """{target: [source columns]} for targets that more than one column maps to."""
    by_target = {}
    for src, tgt in pairs:
        if src not in by_target.setdefault(tgt, []):
            by_target[tgt].append(src)
    dups = {t: s for t, s in by_target.items() if len(s) > 1}
    if column_order:
        order = {c: i for i, c in enumerate(column_order)}
        dups = {t: sorted(s, key=lambda c: order.get(c, 0)) for t, s in dups.items()}
    return dups


def fill_counts(path):
    """Non-empty values per source column, e.g. {'Tumor_Site': 110}."""
    try:
        import pandas as pd

        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        return {c: int((df[c].str.strip() != "").sum()) for c in df.columns}
    except Exception:
        return {}


def duplicate_warning(dups):
    lines = [
        "WARNING: more than one source column maps to the same target column. The "
        "harmonized file can hold only ONE of them (the last one overwrites the others):"
    ]
    filled = fill_counts(_LAST_SOURCE["path"]) if _LAST_SOURCE["path"] else {}
    for tgt, srcs in dups.items():
        counts = ", ".join(f"{s}: {filled[s]} rows filled" for s in srcs if s in filled)
        most = max((filled.get(s, -1) for s in srcs), default=-1)
        fullest = [s for s in srcs if filled.get(s, -1) == most]
        which = (
            f"{fullest[0]} has the most data"
            if len(fullest) == 1
            else "they are equally filled"
        )
        lines.append(
            f"- {tgt} <- {', '.join(srcs)} (only {srcs[-1]} would be kept; "
            f"{', '.join(srcs[:-1])} would be lost)"
            + (f" [{counts}; {which}]" if counts else "")
        )
    lines.append(
        "Tell the user about this and ask what they want, giving these options:\n"
        "  1. Map one of the columns to a different target column (run "
        "rank_schema_matches for it and suggest the best 2-3 candidates).\n"
        "  2. Keep it as it is (only the last column is saved, the others are lost).\n"
        "  3. Something else they prefer.\n"
        "Fix it before saving: map the extra column(s) to another target, or un-map "
        "the ones that should not be in the file (target left empty). If "
        "materialize_mapping is called again without a fix, agent.py fixes it itself: "
        "for each target it keeps the column with the strongest match and un-maps the "
        "others, then saves and reports which columns were left out."
    )
    return "\n".join(lines)


_DUP_TRIES = set()  # duplicate sets already blocked once at a save attempt
_UNMAP = {"tool": None, "mirror": None}  # set in run(): the server's update tool


async def auto_fix_duplicates(dups, schema_rows, value_rows, runtime=None):
    """Second save attempt with the same duplicates: for each target keep the column
    with the strongest match (then: the most filled) and un-map the others, so the
    right column wins instead of whichever comes last. A column that has value
    matching cannot be un-mapped with the server's tools; it is reported instead.
    Returns a note for the model."""
    tool = _UNMAP["tool"]
    sim = {
        r.get("source_attribute"): _f(r.get("similarity"))
        for r in schema_rows or []
        if isinstance(r, dict)
    }
    filled = fill_counts(_LAST_SOURCE["path"]) if _LAST_SOURCE["path"] else {}
    value_matched = {
        r.get("source_attribute") for r in value_rows or [] if isinstance(r, dict)
    }
    done, left = [], []
    for tgt, srcs in dups.items():
        keep = max(srcs, key=lambda c: (sim.get(c, 0.0), filled.get(c, 0)))
        for src in srcs:
            if src == keep:
                continue
            if tool is None or src in value_matched:
                left.append(f"{src} -> {tgt}")
                continue
            try:
                content, _ = await tool.coroutine(
                    runtime=runtime,
                    source_attribute=src,
                    new_target_attribute="",
                    new_similarity=0.0,
                )
                rows = parse_tool_output(content)
                if isinstance(rows, list) and _UNMAP["mirror"]:
                    _UNMAP["mirror"](rows)
                done.append(
                    f"- {tgt}: kept {keep} ({sim.get(keep, 0.0):.2f}), un-mapped "
                    f"{src} ({sim.get(src, 0.0):.2f}); {src} is left out of the file"
                )
            except Exception as e:
                left.append(f"{src} -> {tgt} ({short(e, 80)})")
    note = ""
    if done:
        note += (
            "agent.py fixed the duplicate target(s) itself, because the model tried "
            "to save again without fixing them:\n" + "\n".join(done) + "\n"
            "Tell the user which columns were left out and why.\n"
        )
    if left:
        note += (
            "agent.py could NOT un-map: " + ", ".join(left) + ". These columns have "
            "value matching, which the server's tools cannot remove, so the file was "
            "saved anyway and for these targets only one column's data is in it. "
            "Tell the user.\n"
        )
    return note


def drop_unnamed_columns(out_path):
    """Un-mapped columns (target set to "" or "None") are still exported by the server,
    all into one column with that header, and the last one wins. Remove such columns
    so an un-mapped column's data never ends up in the file. Returns a note, or ""."""
    import csv

    try:
        with open(out_path, newline="") as f:
            rows = list(csv.reader(f))
    except Exception:
        return ""
    if not rows:
        return ""
    keep = [i for i, name in enumerate(rows[0]) if not _no_target(name)]
    dropped = len(rows[0]) - len(keep)
    if not dropped:
        return ""
    with open(out_path, "w", newline="") as f:
        csv.writer(f).writerows([[r[i] for i in keep if i < len(r)] for r in rows])
    return (
        f"agent.py removed {dropped} column(s) with no real name (empty or None) from "
        "the saved file: they came from columns that were un-mapped, so their "
        "data must not be in the harmonized file.\n"
    )


EMPTY_MEANS_NOTHING = 0.5  # source column more than half empty: do not fill "Unknown"


def fill_empty_with_unknown(out_path, source_path, pairs, target):
    """After harmonizing: a source cell that was empty stays blank in the output,
    because the matchers skip empty values. GDC uses "Unknown" for this, so fill it in
    for every column whose allowed values include "Unknown". Free-value columns
    (numbers) are left alone. Returns a note for the agent and the trace, or ""."""
    try:
        import pandas as pd

        src = pd.read_csv(source_path, dtype=str, keep_default_na=False)
        out = pd.read_csv(out_path, dtype=str, keep_default_na=False)
    except Exception:
        return ""
    if len(src) != len(out):
        return ""
    done, skipped = [], []
    for s, t in pairs:
        if s not in src.columns or t not in out.columns:
            continue
        allowed = target_allowed_values(target, t) or []
        if "Unknown" not in allowed:
            continue
        src_empty = src[s].str.strip() == ""
        empty = src_empty & (out[t].str.strip() == "")
        if not empty.any():
            continue
        if src_empty.mean() > EMPTY_MEANS_NOTHING:
            # mostly empty = an optional column (e.g. Tumor_Site_Other): empty there
            # means "nothing to add", not "unknown", so leave it blank
            skipped.append(f"{t} ({int(src_empty.sum())} of {len(src)} empty)")
            continue
        out.loc[empty, t] = "Unknown"
        done.append(f"{t} ({int(empty.sum())})")
    if done:
        out.to_csv(out_path, index=False)
    note = ""
    if done:
        note += (
            "agent.py filled empty cells with 'Unknown' (the source cell was empty, so "
            "the matchers had left it blank): " + ", ".join(done) + ".\n"
        )
    if skipped:
        note += (
            "agent.py left these empty cells blank, because the source column is mostly "
            "empty (an optional column, where empty means 'nothing to add'): "
            + ", ".join(skipped)
            + ".\n"
        )
    return note


def saved_mappings_footer(schema_rows):
    """The column mappings the server really holds, added under the agent's answer, so
    the user never sees a different picture than what will be saved."""
    all_rows = [r for r in schema_rows or [] if isinstance(r, dict)]
    rows = [r for r in all_rows if not _missing(r.get("target_attribute"))]
    unmapped = [
        str(r.get("source_attribute"))
        for r in all_rows
        if _missing(r.get("target_attribute"))
    ]
    if not rows and not unmapped:
        return ""
    items = []
    for r in rows:
        sim = _f(r.get("similarity"))
        weak = f" ({sim:.2f}, weak)" if sim < VERY_LOW_SCHEMA else ""
        items.append(
            f"{r.get('source_attribute')} -> {r.get('target_attribute')}{weak}"
        )
    text = "\n\n**Saved column mappings right now (checked by agent.py):** "
    text += "; ".join(items) + "." if items else "none."
    if unmapped:
        text += " Not mapped (left out of the file): " + ", ".join(unmapped) + "."
    return text


_NOTES_FOR_TRACE = []  # agent.py's notes to the model, picked up by the trace


def add_text(content, text):
    if not text:
        return content
    _NOTES_FOR_TRACE.append(text.strip())
    if isinstance(content, str):
        return [{"type": "text", "text": content}, {"type": "text", "text": text}]
    if isinstance(content, list):
        return content + [{"type": "text", "text": text}]
    return [{"type": "text", "text": str(content)}, {"type": "text", "text": text}]


def file_columns(path):
    try:
        with open(path) as f:
            return f.readline().strip().split(",")
    except Exception:
        return None


_LLM_CONFIRMED = set()  # tools where the agent already confirmed a big "llm" call
BIG_TARGET = 300  # more options than this makes the llm methods slow / too big


def llm_cost_check(tool_name, arguments, current_pairs=None):
    """A first "llm" call on a big target is held back once with the facts; the agent
    still decides (calling again with the same settings runs it)."""
    if arguments.get("method") not in ("llm", "llm_numeric"):
        return None
    target = arguments.get("target_dataset_path") or "gdc"
    size = 0
    if tool_name in ("match_schema", "rank_schema_matches"):
        if os.path.exists(str(target)):
            return None
        try:
            from bdikit.standards.standard_factory import Standards

            size = len(Standards.get_standard(target).get_attributes())
        except Exception:
            return None
        what = f"all {size} target columns"
    elif tool_name in ("match_values", "rank_value_matches"):
        pairs = arguments.get("attribute_matches") or (
            current_pairs() if current_pairs else []
        )
        sizes = {
            p.get("target_attribute"): len(
                target_allowed_values(target, p.get("target_attribute")) or []
            )
            for p in pairs or []
        }
        big = {t: n for t, n in sizes.items() if n > BIG_TARGET}
        if not big:
            return None
        size = max(big.values())
        what = "all allowed values of " + ", ".join(
            f"{t} ({n})" for t, n in big.items()
        )
    else:
        return None
    if size <= BIG_TARGET:
        return None
    key = (tool_name, arguments.get("method"))
    if key in _LLM_CONFIRMED:
        return None
    _LLM_CONFIRMED.add(key)
    return (
        f"Not run yet (checked by agent.py): the '{arguments.get('method')}' method sends "
        f"{what} to the matcher LLM for every column. With this many options it usually "
        f"takes 5-10+ minutes, and on GDC it has given poor results (e.g. Tumor_Site -> "
        f"workflow_type) or been too big for the matcher LLM. If you still think it is "
        f"the best method here, call the tool again with the same settings; otherwise "
        f"choose another method."
    )


# ---------------------------------------------------------------------------
# Approved results are locked: once the user has seen a result and sends a new
# message that does not mention it, it counts as approved and the agent may not
# change it (the user can still ask for a change at any time).
# ---------------------------------------------------------------------------
REDO_ALL = re.compile(
    r"\b(all|every|everything|entire|whole|redo|re-?run|start over|from scratch|method|"
    r"magneto\w*|tfidf|embedding|edit_distance|llm\w*|coma|cupid|similarity_flooding|"
    r"distribution_based|jaccard\w*|two_phase|max_val_sim)\b",
    re.IGNORECASE,
)


def mentioned(name, text):
    """Is this column / value name written in the user's message? Short codes (1-2
    characters like "M", "TN") must match exactly; longer names ignore case and accept
    spaces for underscores."""
    name = "" if _missing(name) else str(name).strip()
    if not name or not text:
        return False
    flags = 0 if len(name) <= 2 else re.IGNORECASE
    for form in {name, name.replace("_", " ")}:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(form)}(?![A-Za-z0-9])", text, flags):
            return True
    return False


class ApprovalLocks:
    def __init__(self):
        self.enabled = True
        self.reset()

    def reset(self):
        self.schema = {}  # source column -> approved target column
        self.values = {}  # (source column, source value) -> approved target value
        self.source = None
        self.text = ""

    def on_user_message(self, text, schema_rows, value_rows, source_path):
        """Lock what the user has already seen and did not mention now.
        Returns (locked columns, number of locked values, why nothing is locked)."""
        self.reset()
        self.text, self.source = text or "", source_path
        if not self.enabled or not (schema_rows or value_rows):
            return [], 0, None
        if REDO_ALL.search(self.text):
            return [], 0, "the message asks for a redo / a method / all columns"
        for r in schema_rows or []:
            src, tgt = r.get("source_attribute"), r.get("target_attribute")
            if (
                not _missing(tgt)
                and not mentioned(src, text)
                and not mentioned(tgt, text)
            ):
                self.schema[src] = tgt
        for r in value_rows or []:
            src, tgt = r.get("source_attribute"), r.get("target_attribute")
            sv, tv = r.get("source_value"), r.get("target_value")
            if not any(mentioned(x, text) for x in (src, tgt, sv, tv)):
                self.values[(src, _key(sv))] = tv
        return list(self.schema), len(self.values), None

    def message(self, items):
        return (
            "LOCKED (checked by agent.py): "
            + "; ".join(items)
            + ". The user saw these results and did not ask to change them in the "
            "latest message, so they count as approved. Nothing was changed for them. "
            "Only change them if the user asks; if you think one is wrong, tell the "
            "user and ask."
        )

    def check_update(self, tool_name, a):
        """Reason an update is blocked, or None."""
        if tool_name.startswith("update_schema_matching"):
            src = a.get("source_attribute")
            if src in self.schema and self.schema[src] != a.get("new_target_attribute"):
                return f"column '{src}' -> '{self.schema[src]}'"
        elif tool_name.startswith("update_value_matching"):
            k = (a.get("source_attribute"), _key(a.get("source_value")))
            if k in self.values and _key(self.values[k]) != _key(
                a.get("new_target_value")
            ):
                return f"[{k[0]}] '{k[1]}' -> '{self.values[k]}'"
        return None

    def same_source(self, path):
        return (
            not path or not self.source or clean_path(path) == clean_path(self.source)
        )

    def filter_value_pairs(self, pairs, source_path):
        """match_values: drop column pairs that would overwrite approved results.
        Returns (pairs kept, blocked descriptions)."""
        if not self.same_source(source_path) or not (self.schema or self.values):
            return pairs, []
        locked_cols = {src for src, _ in self.values}
        keep, blocked = [], []
        for p in pairs:
            src, tgt = p.get("source_attribute"), p.get("target_attribute")
            if src in self.schema and self.schema[src] != tgt:
                blocked.append(f"column '{src}' -> '{self.schema[src]}'")
            elif src in locked_cols:
                blocked.append(f"the approved value matches of '{src}'")
            else:
                keep.append(p)
        return keep, blocked

    def changed_by_rerun(self, rows, source_path):
        """match_schema re-run: approved columns whose target changed."""
        if not self.same_source(source_path):
            return []
        new = {r.get("source_attribute"): r.get("target_attribute") for r in rows}
        return [
            f"{src} (approved: {tgt}, new run: {new[src]})"
            for src, tgt in self.schema.items()
            if src in new and new[src] != tgt
        ]


LOCKS = ApprovalLocks()

BULK_TOOLS = {
    "update_schema_matchings": "update_schema_matching",
    "update_value_matchings": "update_value_matching",
}


def bulk_update_tool(single, server_state=None):
    """update_schema_matchings / update_value_matchings: many fixes in ONE call (one
    step and one short reply instead of one call per fix). Each change runs the
    server's own single-update tool; the server is not changed."""
    item = (
        json.loads(json.dumps(single.args_schema))
        if isinstance(single.args_schema, dict)
        else None
    )
    if item is None or single.coroutine is None:
        return None
    props = item.get("properties", {})
    what = "column mappings" if "schema" in single.name else "value mappings"
    schema = {
        "type": "object",
        "properties": {
            "why": WHY_FIELD,
            "changes": {
                "type": "array",
                "description": f"All the {what} to change, one object per change.",
                "items": {
                    "type": "object",
                    "properties": props,
                    "required": item.get("required", list(props)),
                },
            },
        },
        "required": ["why", "changes"],
    }
    original = single.coroutine

    async def call(runtime=None, **arguments):
        arguments.pop("why", None)
        changes = arguments.get("changes") or []
        lines, rows, done, blocked = [], None, [], []
        for ch in changes:
            ch = {k: v for k, v in (ch or {}).items() if v is not None}
            lock = LOCKS.check_update(single.name, ch) if LOCKS.enabled else None
            if lock:
                blocked.append(lock)
                continue
            bad = value_not_allowed(single.name, ch)
            if bad:
                lines.append(bad)
                continue
            try:
                content, _ = await original(runtime=runtime, **ch)
                r = parse_tool_output(content)
            except Exception as e:
                r = f"Error: {e}"
            if isinstance(r, list):
                rows = r
                lines.append(update_confirmation(single.name, ch, r))
                if not lines[-1].startswith("WARNING"):
                    done.append(ch)
            else:
                lines.append(f"FAILED: {short(ch, 150)}: {short(r, 200)}")
        head = f"{len(done)} of {len(changes)} changes saved."
        if blocked:
            lines.append(LOCKS.message(blocked))
        if single.name == "update_schema_matching" and rows:
            _, values_now = server_state() if server_state else ([], [])
            dups = duplicate_targets(
                harmonize_pairs(rows, values_now),
                file_columns(_LAST_SOURCE["path"]) if _LAST_SOURCE["path"] else None,
            )
            if dups:
                lines.append(duplicate_warning(dups))
        art = {"bdi_changes": done, "bdi_blocked": blocked}
        if rows is not None:
            art["bdi_full_rows"] = rows
        return [{"type": "text", "text": "\n".join([head] + lines)}], art

    return single.model_copy(
        update={
            "name": single.name + "s",
            "description": f"Change several {what} in one call. "
            + (single.description or ""),
            "args_schema": schema,
            "coroutine": call,
        }
    )


def agent_tool(
    tool, add_why=True, current_pairs=None, file_tag=None, server_state=None
):
    """Copy of an MCP tool for the agent:
    - adds a required `why` argument so the model states its reason on every call
      (works on any model); it is removed before the call reaches the MCP server
    - big results (e.g. 12,000 value matches) are summarized for the model so they
      don't overflow its context; the full result goes to the trace as the artifact.
    The MCP server itself is unchanged."""
    from typing import Annotated
    from langchain_core.tools import InjectedToolArg

    schema = (
        json.loads(json.dumps(tool.args_schema))
        if isinstance(tool.args_schema, dict)
        else None
    )
    if schema is None or tool.coroutine is None:
        return tool
    if add_why:
        schema.setdefault("properties", {})["why"] = WHY_FIELD
        schema["required"] = ["why"] + [
            r for r in schema.get("required", []) if r != "why"
        ]
    original = tool.coroutine

    async def call(
        runtime: Annotated[object | None, InjectedToolArg()] = None, **arguments
    ):
        arguments.pop("why", None)
        # drop empty settings (e.g. method_args: null), so the server uses its defaults
        # instead of failing ("'NoneType' object has no attribute 'update'")
        arguments = {k: v for k, v in arguments.items() if v is not None}
        problem = (
            check_call(tool.name, arguments, file_tag)
            or llm_cost_check(tool.name, arguments, current_pairs)
            or value_not_allowed(tool.name, arguments)
        )
        if not problem and LOCKS.enabled and tool.name in UPDATE_TOOLS:
            lock = LOCKS.check_update(tool.name, arguments)
            if lock:
                problem = LOCKS.message([lock])
        if problem:
            return [{"type": "text", "text": problem}], None
        if arguments.get("source_dataset_path"):
            _LAST_SOURCE["path"] = arguments["source_dataset_path"]
        if arguments.get("target_dataset_path"):
            _LAST_TARGET["path"] = arguments["target_dataset_path"]
        schema_now, values_now = server_state() if server_state else ([], [])
        source_cols = None
        if arguments.get("source_dataset_path"):
            source_cols = file_columns(arguments["source_dataset_path"])
        auto_note = ""  # set when agent.py fixes duplicate targets itself
        if tool.name == "materialize_mapping":
            dups = duplicate_targets(
                harmonize_pairs(schema_now, values_now), source_cols
            )
            key = json.dumps(dups, sort_keys=True)
            if dups and key not in _DUP_TRIES:
                # first try: do not save (the last column would silently overwrite
                # the others); ask the model to fix it
                _DUP_TRIES.add(key)
                return [
                    {
                        "type": "text",
                        "text": "Not saved yet (checked by agent.py). "
                        + duplicate_warning(dups),
                    }
                ], None
            if dups:
                # tried again without a fix: keep the strongest match, un-map the rest
                auto_note = await auto_fix_duplicates(
                    dups, schema_now, values_now, runtime
                )
                schema_now, values_now = server_state() if server_state else ([], [])
        extra = {}
        note = ""
        after = ""  # extra notes for the model, added after the tool result
        if tool.name == "materialize_mapping":
            after += auto_note
        if tool.name == "match_values":
            # corrections that were never saved: the pairs used here differ from the
            # schema the server holds
            saved = {
                r.get("source_attribute"): r.get("target_attribute") for r in schema_now
            }
            differ = [
                f"{p['source_attribute']} (saved: {saved[p['source_attribute']]}, "
                f"used now: {p['target_attribute']})"
                for p in arguments.get("attribute_matches") or []
                if p.get("source_attribute") in saved
                and saved[p["source_attribute"]] != p.get("target_attribute")
                and not (LOCKS.enabled and p.get("source_attribute") in LOCKS.schema)
            ]
            if differ:
                after += (
                    "NOTE: these column matches were changed but not saved with "
                    "update_schema_matchings, so the saved schema still has the old "
                    "target: "
                    + "; ".join(differ)
                    + ". Call update_schema_matchings for "
                    "each of them so the saved mappings match what you used.\n"
                )
        if tool.name == "match_values":
            # columns whose target has no fixed list of values (numbers like BMI, Age)
            # keep their values as-is instead of being "matched" to nothing
            pairs = arguments.get("attribute_matches") or (
                current_pairs() if current_pairs else None
            )
            if pairs:
                to_match, keep = split_value_pairs(
                    pairs, arguments.get("target_dataset_path")
                )
                if keep:
                    extra["bdi_kept_as_is"] = [
                        f"{p['source_attribute']} -> {p['target_attribute']}"
                        for p in keep
                    ]
                    note = (
                        f"Not value-matched (target has no fixed list of values, values kept as-is): "
                        f"{', '.join(extra['bdi_kept_as_is'])}\n"
                    )
                if LOCKS.enabled:
                    to_match, blocked = LOCKS.filter_value_pairs(
                        to_match, arguments.get("source_dataset_path")
                    )
                    if blocked:
                        extra["bdi_blocked"] = blocked
                        note += LOCKS.message(blocked) + "\n"
                if not to_match:
                    return [
                        {
                            "type": "text",
                            "text": note + "No columns left to value-match.",
                        }
                    ], extra
                arguments["attribute_matches"] = to_match
        content, artifact = await original(runtime=runtime, **arguments)
        rows = parse_tool_output(content)
        if tool.name in UPDATE_TOOLS and isinstance(rows, list):
            # these tools return the WHOLE table after every single fix; many fixes in a
            # row overflow the model's context, so the model gets a one-line confirmation
            # and the trace still gets the full table
            text = update_confirmation(tool.name, arguments, rows)
            if tool.name == "update_schema_matching":
                dups = duplicate_targets(harmonize_pairs(rows, values_now), source_cols)
                if dups:
                    text += "\n\n" + duplicate_warning(dups)
            return [{"type": "text", "text": text}], {
                "bdi_full_rows": rows,
                "mcp_artifact": artifact,
            }
        if (
            tool.name == "preview_domain"
            and arguments.get("attribute")
            and isinstance(rows, list)
            and not os.path.exists(str(arguments.get("dataset_path")))
        ):
            text, pnote = compact_preview(
                rows, arguments["attribute"], schema_now, _LAST_SOURCE["path"]
            )
            if text:
                return [{"type": "text", "text": text}], {
                    "bdi_full_rows": rows,
                    "bdi_preview_note": pnote,
                    "mcp_artifact": artifact,
                }
        if tool.name == "preview_domain" and arguments.get("attribute"):
            allowed = target_allowed_values(
                arguments.get("dataset_path"), arguments["attribute"]
            )
            if allowed:
                is_file = os.path.exists(str(arguments.get("dataset_path")))
                after += (
                    f"This column {'has' if is_file else 'allows'} "
                    f"{len(allowed)} different values.\n"
                )
        if tool.name == "match_schema" and isinstance(rows, list) and LOCKS.enabled:
            changed = LOCKS.changed_by_rerun(rows, arguments.get("source_dataset_path"))
            if changed:
                after += (
                    "NOTE: the user had already approved these columns and this new run "
                    "changed them: "
                    + "; ".join(changed)
                    + ". Put the approved targets "
                    "back with update_schema_matchings unless the user asked for a full "
                    "re-run.\n"
                )
        if tool.name == "match_schema" and isinstance(rows, list):
            weak = [
                r
                for r in rows
                if isinstance(r, dict)
                and not _missing(r.get("target_attribute"))
                and _f(r.get("similarity")) < VERY_LOW_SCHEMA
            ]
            if weak:
                after += (
                    f"CHECK THESE (checked by agent.py): {len(weak)} column match(es) "
                    f"scored below {VERY_LOW_SCHEMA}, which usually means a wrong match: "
                    + "; ".join(
                        f"{r.get('source_attribute')} -> {r.get('target_attribute')} "
                        f"({_f(r.get('similarity')):.2f})"
                        for r in weak
                    )
                    + ". Before value matching, check each one (rank_schema_matches, "
                    "or look at the column's values). If a better target exists, tell "
                    "the user and suggest it; if none fits, suggest leaving the column "
                    "unmapped. Do not keep a weak match silently.\n"
                )
            dups = duplicate_targets(harmonize_pairs(rows, values_now), source_cols)
            if dups:
                after += duplicate_warning(dups) + "\n"
        if tool.name == "match_values" and isinstance(rows, list):
            rerun = {r.get("source_attribute") for r in rows if isinstance(r, dict)}
            kept_pairs = [
                {
                    "source_attribute": k.split(" -> ")[0],
                    "target_attribute": k.split(" -> ")[1],
                }
                for k in extra.get("bdi_kept_as_is", [])
            ]
            values_after = [
                r for r in values_now if r.get("source_attribute") not in rerun
            ] + [r for r in rows if isinstance(r, dict)]
            schema_after = [
                r
                for r in schema_now
                if r.get("source_attribute")
                not in {p["source_attribute"] for p in kept_pairs}
            ] + kept_pairs
            dups = duplicate_targets(
                harmonize_pairs(schema_after, values_after), source_cols
            )
            if dups:
                after += duplicate_warning(dups) + "\n"
        if tool.name == "materialize_mapping":
            path = os.path.join(
                os.path.expanduser(arguments.get("output_folder_path") or ""),
                arguments.get("file_name") or "",
            )
            after += drop_unnamed_columns(path)
            if _LAST_SOURCE["path"] or arguments.get("source_dataset_path"):
                after += fill_empty_with_unknown(
                    path,
                    arguments.get("source_dataset_path") or _LAST_SOURCE["path"],
                    harmonize_pairs(schema_now, values_now),
                    _LAST_TARGET["path"],
                )
            cols = file_columns(path)
            if cols is not None:
                expected = [t for _, t in harmonize_pairs(schema_now, values_now)]
                missing = [t for t in dict.fromkeys(expected) if t not in cols]
                after += (
                    f"Columns actually in the saved file ({len(cols)}): {', '.join(cols)}."
                    + (f" NOT in the file: {', '.join(missing)}." if missing else "")
                    + " Report only these columns to the user; do not claim others "
                    "were saved.\n"
                )
        if (
            tool.name == "materialize_mapping"
            and isinstance(rows, dict)
            and "data" in rows
        ):
            # the server sends back the whole harmonized table; the model only needs
            # to know it worked (the file itself is on disk)
            data = rows.get("data") or []
            summary = {"message": rows.get("message", ""), "rows": len(data)}
            if "Columns actually in the saved file" not in after:
                summary["columns"] = list(data[0].keys()) if data else []
            return add_text([{"type": "text", "text": json.dumps(summary)}], after), {
                "bdi_materialized_rows": len(data),
                "mcp_artifact": artifact,
            }
        if (
            isinstance(rows, list)
            and len(rows) > MAX_ROWS_FOR_LLM
            and isinstance(rows[0], dict)
        ):
            summary = compact_for_llm(tool.name, rows)
            return (
                add_text([{"type": "text", "text": note + summary}], after),
                {**extra, "bdi_full_rows": rows, "mcp_artifact": artifact},
            )
        if note:
            text = (
                content if isinstance(content, str) else json.dumps(rows, default=str)
            )
            return add_text([{"type": "text", "text": note + text}], after), {
                **extra,
                "bdi_full_rows": rows if isinstance(rows, list) else [],
                "mcp_artifact": artifact,
            }
        if after and isinstance(rows, list):
            # keep the full result in the trace (artifact) when we add notes
            return add_text(content, after), {
                **extra,
                "bdi_full_rows": rows,
                "mcp_artifact": artifact,
            }
        return add_text(content, after), artifact

    return tool.model_copy(update={"args_schema": schema, "coroutine": call})


def _flatten_content(content):
    if not isinstance(content, list):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            if isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "".join(parts)


def sanitize_messages_for_llm(state):
    """Same as chatbot.py, plus: drop old reasoning items before replaying
    history (they are already saved in the trace and some APIs reject them)."""
    out = []
    for m in state["messages"]:
        if isinstance(m, (AIMessage, ToolMessage)):
            update = {}
            if isinstance(m.content, list):
                update["content"] = _flatten_content(m.content)
            extra = getattr(m, "additional_kwargs", {}) or {}
            if "reasoning" in extra or "reasoning_content" in extra:
                update["additional_kwargs"] = {
                    k: v
                    for k, v in extra.items()
                    if k not in ("reasoning", "reasoning_content")
                }
            if update:
                m = m.model_copy(update=update)
        out.append(m)
    return {"llm_input_messages": out}


# ---------------------------------------------------------------------------
# Helpers to pull facts out of callback payloads
# ---------------------------------------------------------------------------
def extract_reasoning(msg):
    """Reasoning text from an AIMessage, whatever provider produced it."""
    texts = []
    extra = getattr(msg, "additional_kwargs", {}) or {}

    r = extra.get("reasoning")  # OpenAI Responses API (langchain-openai)
    if isinstance(r, dict):
        for s in r.get("summary") or []:
            if isinstance(s, dict) and s.get("text"):
                texts.append(s["text"])
    if isinstance(extra.get("reasoning_content"), str):  # LiteLLM / gpt-oss
        texts.append(extra["reasoning_content"])

    content = getattr(msg, "content", None)
    if isinstance(content, list):  # content blocks (newer langchain output formats)
        # some providers (e.g. OpenRouter via LiteLLM) send thinking as one block per
        # token, so glue the pieces back together instead of treating each as a text
        pieces = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "reasoning":
                if isinstance(b.get("reasoning"), str):
                    texts.append(b["reasoning"])
                for s in b.get("summary") or []:
                    if isinstance(s, dict) and s.get("text"):
                        texts.append(s["text"])
            elif b.get("type") == "thinking" and isinstance(b.get("thinking"), str):
                pieces.append(b["thinking"])
        if pieces:
            texts.append("".join(pieces))

    def squash(t):
        return re.sub(r"\s+", "", t)

    texts = [t.strip() for t in texts if t and t.strip()]
    unique = []
    for i, t in enumerate(texts):
        # skip a text that is just a copy (or part) of another one, e.g. the same
        # reasoning sent both as reasoning_content and as thinking blocks
        dup = any(
            j != i
            and squash(t) in squash(u)
            and (len(u) > len(t) or (len(u) == len(t) and j < i))
            for j, u in enumerate(texts)
        )
        if not dup:
            unique.append(t)
    # put back a paragraph break where section titles got glued on ("done.**Next**")
    unique = [re.sub(r"(?<=[.!?:])\*\*(?=\S)", "\n\n**", t) for t in unique]
    return "\n\n".join(unique)


def extract_usage(msg, llm_output=None):
    """(input, output, reasoning, cached) tokens of one LLM call. Cached = input tokens
    the provider had already seen (prompt caching; OpenAI bills them at a discount)."""
    u = getattr(msg, "usage_metadata", None) or {}
    inp, out = u.get("input_tokens"), u.get("output_tokens")
    reasoning = (u.get("output_token_details") or {}).get("reasoning")
    cached = (u.get("input_token_details") or {}).get("cache_read")
    tu = {}
    if llm_output:
        tu = llm_output.get("token_usage") or llm_output.get("usage") or {}
    if inp is None and tu:
        inp = tu.get("prompt_tokens") or tu.get("input_tokens")
        out = tu.get("completion_tokens") or tu.get("output_tokens")
    if cached is None and tu:
        cached = (tu.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        meta = getattr(msg, "response_metadata", None) or {}
        mu = meta.get("token_usage") or meta.get("usage") or {}
        cached = (mu.get("prompt_tokens_details") or {}).get("cached_tokens")
    return inp or 0, out or 0, reasoning or 0, cached or 0


def parse_tool_output(output):
    """MCP tool output -> python object (list/dict) when possible."""
    content = getattr(output, "content", output)
    if isinstance(content, list):
        items = []
        for b in content:
            text = b.get("text") if isinstance(b, dict) else b
            items.append(_try_json(text))
        flat = []
        for it in items:
            flat.extend(it if isinstance(it, list) else [it])
        data = [x for x in flat if not isinstance(x, str)]
        if data and len(data) < len(flat):
            flat = data  # drop notes agent.py added after the tool's own result
        return flat[0] if len(flat) == 1 and isinstance(flat[0], dict) else flat
    return _try_json(content)


def _try_json(text):
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return text


def md_tables(text):
    """Markdown viewers only show a table if there is an empty line before it;
    the agent often writes a title line right above the table, which then shows
    as one long squashed line. Add the missing empty line."""
    lines, out = (text or "").split("\n"), []
    for line in lines:
        is_row = line.lstrip().startswith("|")
        prev = out[-1] if out else ""
        if is_row and prev.strip() and not prev.lstrip().startswith("|"):
            out.append("")
        if not is_row and prev.lstrip().startswith("|") and line.strip():
            out.append("")  # and an empty line after it
        out.append(line)
    return "\n".join(out)


def short(value, n=300):
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def fmt_sim(x):
    try:
        return f"{float(x):.2f}"
    except Exception:
        return "?"


LOW = 0.5  # same threshold the system prompt uses to flag matches
# column matches this weak are usually wrong (e.g. 0.10 site -> size)
VERY_LOW_SCHEMA = 0.3
# USD per 1M tokens: input, cached input, output (OpenAI standard prices)
PRICES = {
    "gpt-5": (1.25, 0.125, 10.0),  # shut down Dec 11, 2026
    "gpt-6.2-sol": (2.0, 0.10, 10.0),
    # OpenRouter list price; the provider it picks can charge a little more or less
    "deepseek-r1-0528": (0.50, 0.35, 2.15),
    # cheapest listed OpenRouter provider; others charge up to a few times more
    "gpt-oss-120b": (0.03, 0.015, 0.15),
    # list prices; cached-input price not known, so the full input price is used
    # (the estimate may be a bit high)
    "claude-sonnet-5.5": (2.0, 2.0, 10.0),
    "kimi-k3.1-pro": (2.0, 2.0, 10.0),
    "deepseek-v4.1-flash-1214": (0.15, 0.15, 0.60),
}


def cost_usd(model, t):
    """Estimated cost of the agent model's tokens, or None if its price is unknown."""
    p = PRICES.get(str(model).split("/")[-1].lower())
    if not p:
        return None
    fresh = t["in"] - t.get("cached", 0)
    return (fresh * p[0] + t.get("cached", 0) * p[1] + t["out"] * p[2]) / 1e6


TOOL_DEFAULT_METHOD = {
    "match_schema": "magneto_ft_llm",
    "rank_schema_matches": "magneto_ft_llm",
    "match_values": "llm",
    "rank_value_matches": "llm",
}

TOOL_PURPOSE = {
    "match_schema": "find which target column each source column maps to",
    "rank_schema_matches": "list alternative target columns for source columns",
    "match_values": "map source values to the target's allowed values",
    "rank_value_matches": "list alternative target values for source values",
    "preview_domain": "look at a column's description and example values",
    "materialize_mapping": "apply the mappings and write the harmonized CSV",
    "update_schema_matching": "manually change a column mapping",
    "update_value_matching": "manually change a value mapping",
    "update_schema_matchings": "change several column mappings in one call",
    "update_value_matchings": "change several value mappings in one call",
    "get_available_schema_matching_algorithms": "list schema matching methods",
    "get_available_value_matching_algorithms": "list value matching methods",
}


def describe_tool_result(tool, result):
    """Plain-English lines for a tool result."""
    lines = []
    rows = result if isinstance(result, list) else None

    if tool == "match_schema" and rows is not None:
        matched = [r for r in rows if not _missing(r.get("target_attribute"))]
        unmatched = [
            r.get("source_attribute")
            for r in rows
            if _missing(r.get("target_attribute"))
        ]
        low = [r for r in matched if _f(r.get("similarity")) <= LOW]
        lines.append(
            f"Found {len(matched)} column matches ({len(low)} low-confidence, score <= {LOW}):"
        )
        for r in matched:
            flag = "  LOW" if _f(r.get("similarity")) <= LOW else ""
            lines.append(
                f"  - {r.get('source_attribute')} -> {r.get('target_attribute')} ({fmt_sim(r.get('similarity'))}){flag}"
            )
        if unmatched:
            lines.append(
                f"No match found for {len(unmatched)} column(s): {', '.join(map(str, unmatched))}"
            )

    elif tool == "rank_schema_matches" and rows is not None:
        by_src = {}
        for r in rows:
            by_src.setdefault(r.get("source_attribute"), []).append(r)
        lines.append(f"Got ranked candidates for {len(by_src)} source column(s):")
        for src, cands in by_src.items():
            top = ", ".join(
                f"{c.get('target_attribute')} ({fmt_sim(c.get('similarity'))})"
                for c in cands[:5]
            )
            lines.append(f"  - {src}: {top}")

    elif tool in ("match_values", "rank_value_matches") and rows is not None:
        low = [r for r in rows if _f(r.get("similarity")) <= LOW]
        pairs = {(r.get("source_attribute"), r.get("target_attribute")) for r in rows}
        lines.append(
            f"Got {len(rows)} value matches across {len(pairs)} column pair(s) ({len(low)} low-confidence):"
        )
        for r in rows[:25]:
            flag = "  LOW" if _f(r.get("similarity")) <= LOW else ""
            lines.append(
                f"  - [{r.get('source_attribute')}] '{r.get('source_value')}' -> '{r.get('target_value')}' ({fmt_sim(r.get('similarity'))}){flag}"
            )
        if len(rows) > 25:
            lines.append(f"  ... and {len(rows) - 25} more (see JSONL trace)")

    elif tool == "preview_domain":
        lines.append(f"Domain preview: {short(result, 400)}")

    elif tool in (
        "update_schema_matching",
        "update_value_matching",
        "update_schema_matchings",
        "update_value_matchings",
    ):
        pass  # the change itself is shown in "What changed in the mappings"

    elif tool == "materialize_mapping" and isinstance(result, dict):
        n = result.get("rows", len(result.get("data") or []))
        lines.append(f"{result.get('message', '')} ({n} rows)")

    else:
        lines.append(f"Result: {short(result, 400)}")
    return lines


def _f(x):
    try:
        return float(x)
    except Exception:
        return 1.0


def _missing(x):
    return (
        x is None
        or (isinstance(x, float) and x != x)
        or str(x).lower() in ("nan", "none", "")
    )


# ---------------------------------------------------------------------------
# Plain-English trace
# ---------------------------------------------------------------------------
class NarrativeTracer(BaseCallbackHandler):
    """Turns LangChain callback events into a readable step-by-step trace."""

    def __init__(self, md_path, agent_model, mcp_model):
        self.md_path = md_path
        self.agent_model = agent_model
        self.mcp_model = mcp_model
        self.step = 0
        self.turn = 0
        self.llm_start = {}
        self.tool_start = {}
        self.turn_tools = []
        self.turn_log = []
        self.candidates = {}  # source column -> {target: {score, method, tool}}
        self.manual = False
        self.mirror_schema = []  # copy of the server's schema matches
        self.mirror_values = []  # copy of the server's value matches
        self.source_path = None  # last source dataset the tools were run on
        self.target_path = "gdc"  # last target schema
        self.value_method = None  # last value-matching method used
        self.totals = self._new_totals()
        self.session = self._new_totals()  # whole run, never reset
        self._step_lock = threading.Lock()
        os.makedirs(os.path.dirname(md_path), exist_ok=True)

    @staticmethod
    def _new_totals():
        return {
            "llm_calls": 0,
            "in": 0,
            "out": 0,
            "reasoning": 0,
            "cached": 0,
            "tools": {},
            "methods": {},
            "llm_s": 0.0,
            "tool_s": 0.0,
        }

    def _w(self, *lines):
        with open(self.md_path, "a") as f:
            f.write("\n".join(lines) + "\n")

    # turn boundaries are called from run_turn()
    def begin_turn(self, user_text, manual=False):
        self._turn_offset = (
            os.path.getsize(self.md_path) if os.path.exists(self.md_path) else 0
        )
        self.turn += 1
        self.step = 0
        self.totals = self._new_totals()
        self.turn_tools = []  # (tool name, args) of successful calls this turn
        self.turn_log = []  # structured steps of this turn (saved in the .json)
        self.manual = manual
        if manual:
            self._w(
                "",
                f"## Turn {self.turn} (manual command - no LLM)",
                "",
                f"**User ran:** `{user_text}`",
                "",
            )
        else:
            self._w("", f"## Turn {self.turn}", "", f"**User asked:** {user_text}", "")

    def _mirror(self, name, result):
        """Keep a copy of what the MCP server holds, built only from tool outputs
        (the server is not changed): match_schema / update_schema_matching return
        the schema table; match_values returns the rows that replace that column's old ones;
        update_value_matching returns the full value table."""
        rows = (
            [r for r in result if isinstance(r, dict)]
            if isinstance(result, list)
            else None
        )
        if rows is None:
            return
        if name in (
            "match_schema",
            "update_schema_matching",
            "update_schema_matchings",
        ):
            self.mirror_schema = rows
        elif name == "match_values":
            # the server replaces the rows of re-run column pairs
            pairs = {
                (r.get("source_attribute"), r.get("target_attribute")) for r in rows
            }
            kept = [
                r
                for r in self.mirror_values
                if (r.get("source_attribute"), r.get("target_attribute")) not in pairs
            ]
            self.mirror_values = kept + rows
        elif name in ("update_value_matching", "update_value_matchings"):
            self.mirror_values = rows

    def _next_step(self):
        with self._step_lock:
            self.step += 1
            return self.step

    def snapshot(self):
        return {
            "schema_matches": self.mirror_schema,
            "value_matches": self.mirror_values,
        }

    def write_locks(self, columns, n_values, why_open=None):
        """Results the user saw and did not mention in this message (= approved)."""
        if not (columns or n_values or why_open):
            return
        if why_open:
            self._w(f"- Nothing locked: {why_open}.", "")
        else:
            self._w(
                f"- Approved by the user (shown before, not mentioned now), so locked: "
                f"{len(columns)} column matches"
                + (f" ({short(', '.join(map(str, columns)), 400)})" if columns else "")
                + f", {n_values} value matches.",
                "",
            )
        self.turn_log.append(
            {
                "step": 0,
                "kind": "user approval (locked)",
                "locked_columns": list(columns),
                "locked_value_count": n_values,
                "nothing_locked_because": why_open,
            }
        )

    def write_changes(self, change_lines):
        self._w("### What changed in the mappings", "")
        self._w(*(change_lines or ["- Nothing changed."]), "")

    def end_turn(self, final_text):
        t = self.totals
        s = self.session
        for k in ("llm_calls", "in", "out", "reasoning", "cached"):
            s[k] += t.get(k, 0)
        cost = cost_usd(self.agent_model, s)
        tools = ", ".join(f"{k} x{v}" for k, v in t["tools"].items()) or "none"
        methods = ", ".join(f"{k} x{v}" for k, v in t["methods"].items()) or "none"
        self._w(
            "### Final answer",
            "",
            md_tables(final_text.strip()) or "(empty)",
            "",
            "### Summary of this turn",
            "",
            f"- LLM calls: {t['llm_calls']} ({t['llm_s']:.1f}s)",
            f"- Agent tokens: {t['in']} in (of which {t.get('cached', 0)} cached) / "
            f"{t['out']} out (of which {t['reasoning']} reasoning)",
            f"- Whole session so far: {s['llm_calls']} LLM calls, {s['in']} in "
            f"({s['cached']} cached) / {s['out']} out"
            + (
                f", about ${cost:.2f} (agent model only)"
                if cost is not None
                else ", cost unknown for this model"
            ),
            f"- Tool calls: {tools} ({t['tool_s']:.1f}s), failed: {t.get('tool_errors', 0)}",
            f"- Matching methods used: {methods}",
            "- Note: methods with 'llm' in the name call an LLM inside the MCP server; "
            "those tokens are NOT counted above.",
            "",
        )

    def turn_text(self):
        """The plain-English trace of the turn that just finished."""
        with open(self.md_path) as f:
            f.seek(getattr(self, "_turn_offset", 0))
            return f.read()

    # --- LLM events -------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.llm_start[run_id] = time.time()

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self.llm_start[run_id] = time.time()

    def on_llm_end(self, response, *, run_id, **kwargs):
        dt = time.time() - self.llm_start.pop(run_id, time.time())
        try:
            msg = response.generations[0][0].message
        except Exception:
            return
        inp, out, rsn, cached = extract_usage(
            msg, getattr(response, "llm_output", None)
        )
        t = self.totals
        t["llm_calls"] += 1
        t["in"] += inp
        t["out"] += out
        t["reasoning"] += rsn
        t["cached"] = t.get("cached", 0) + cached
        t["llm_s"] += dt

        step = self._next_step()  # one number per step, even when tools run at once
        lines = [
            f"### Step {step}: LLM thinks ({self.agent_model}, {dt:.1f}s, {inp} in"
            + (f" ({cached} cached)" if cached else "")
            + f" / {out} out tokens"
            + (f", {rsn} reasoning" if rsn else "")
            + ")",
            "",
        ]
        calls = getattr(msg, "tool_calls", None) or []
        stated = (_flatten_content(msg.content) or "").strip() if calls else ""
        whys = [
            c.get("args", {}).get("why") for c in calls if c.get("args", {}).get("why")
        ]
        if whys and not stated:
            stated = " / ".join(whys)
        calls = [
            {
                **c,
                "args": {k: v for k, v in (c.get("args") or {}).items() if k != "why"},
            }
            for c in calls
        ]
        reasoning = extract_reasoning(msg)

        if stated:  # what the agent wrote before the tool call ("Why: ...")
            lines += [f"**Why (agent's own words):** {md_tables(stated)}", ""]
        if reasoning:  # hidden reasoning the provider returned (summary / thinking)
            lines += ["**Internal reasoning (from the model):**", ""]
            lines += ["> " + ln if ln.strip() else ">" for ln in reasoning.splitlines()]
            lines.append("")
        if not stated and not reasoning:
            lines += ["_No reasoning returned for this step._", ""]

        if calls:
            for c in calls:
                lines.append(
                    f"**Decided to call:** `{c.get('name')}` with {short(c.get('args', {}), 300)}"
                )
        else:
            lines.append("**Decided:** answer the user directly (no tool call).")
        lines.append("")
        self._w(*lines)
        self.turn_log.append(
            {
                "step": step,
                "kind": "agent thinking",
                "agent_why": stated,
                "model_reasoning": reasoning[:2000],
                "decided": [
                    {"tool": c.get("name"), "args": _short_args(c.get("args", {}))}
                    for c in calls
                ]
                or "answer the user",
            }
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.llm_start.pop(run_id, None)
        self._w(f"**LLM error:** {short(str(error), 500)}", "")

    # --- Tool events ------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        args = inputs if isinstance(inputs, dict) else _try_json(input_str)
        args = (
            {k: v for k, v in args.items() if k != "why"}
            if isinstance(args, dict)
            else {}
        )
        self.tool_start[run_id] = (name, args, time.time())

    def on_tool_end(self, output, *, run_id, **kwargs):
        name, args, t0 = self.tool_start.pop(run_id, ("tool", {}, time.time()))
        dt = time.time() - t0
        self.totals["tool_s"] += dt
        self.totals["tools"][name] = self.totals["tools"].get(name, 0) + 1

        step = self._next_step()  # one number per step, even when tools run at once
        lines = [f"### Step {step}: Tool `{name}` ({dt:.1f}s)", ""]
        if name in TOOL_PURPOSE:
            lines.append(f"- Purpose: {TOOL_PURPOSE[name]}")
        while _NOTES_FOR_TRACE:  # what agent.py added for the model after this result
            for note_line in _NOTES_FOR_TRACE.pop(0).splitlines():
                if note_line.strip():
                    lines.append(f"- agent.py told the model: {note_line.strip()}")
        if name == "update_schema_matching":
            lines.append(
                f"- Set: **{args.get('source_attribute')}** -> {args.get('new_target_attribute')}"
            )
        if name == "update_value_matching":
            lines.append(
                f"- Set: [{args.get('source_attribute')}] '{args.get('source_value')}' -> "
                f"'{args.get('new_target_value')}'"
            )
        if name in TOOL_DEFAULT_METHOD:
            method = args.get("method") or TOOL_DEFAULT_METHOD[name]
            who = "the user" if self.manual else "the agent"
            how = (
                f"chosen by {who}"
                if args.get("method")
                else f"default - {who} did not choose"
            )
            self.totals["methods"][method] = self.totals["methods"].get(method, 0) + 1
            uses_llm = "llm" in method
            lines.append(
                f"- Method: **{method}** ({how})"
                + (
                    f"; uses LLM `{self.mcp_model}` internally"
                    if uses_llm
                    else "; no LLM call"
                )
            )
        for key in (
            "source_dataset_path",
            "dataset_path",
            "target_dataset_path",
            "attribute",
            "attributes",
            "top_k",
        ):
            if key in args and args[key] not in (None, ""):
                val = args[key]
                if isinstance(val, str) and key.endswith("_path") and os.sep in val:
                    val = os.path.basename(val)
                lines.append(f"- {key.replace('_', ' ')}: {short(val, 200)}")
        if args.get("attribute_matches"):
            lines.append(
                f"- column pairs given: {short(args['attribute_matches'], 300)}"
            )
        result = parse_tool_output(output)
        artifact = getattr(output, "artifact", None)
        if isinstance(artifact, dict) and artifact.get("bdi_kept_as_is"):
            kept = artifact["bdi_kept_as_is"]
            lines.append(
                f"- Kept as-is, no value matching ({len(kept)} columns with free values like numbers): "
                + short(", ".join(kept), 600)
            )
        if isinstance(artifact, dict) and name in BULK_TOOLS:
            for ch in artifact.get("bdi_changes") or []:
                if name == "update_schema_matchings":
                    lines.append(
                        f"- Set: **{ch.get('source_attribute')}** -> {ch.get('new_target_attribute')}"
                    )
                else:
                    lines.append(
                        f"- Set: [{ch.get('source_attribute')}] '{ch.get('source_value')}' -> "
                        f"'{ch.get('new_target_value')}'"
                    )
            if len(artifact.get("bdi_changes") or []) < len(args.get("changes") or []):
                lines.append(
                    f"- Saved {len(artifact.get('bdi_changes') or [])} of "
                    f"{len(args.get('changes') or [])} changes"
                )
        if isinstance(artifact, dict) and artifact.get("bdi_blocked"):
            lines.append(
                "- Blocked, already approved by the user: "
                + short("; ".join(artifact["bdi_blocked"]), 600)
            )
        if isinstance(artifact, dict) and "bdi_full_rows" in artifact:
            result = artifact[
                "bdi_full_rows"
            ]  # the model got a summary; trace the full result
            if artifact.get("bdi_preview_note"):
                lines.append(f"- {artifact['bdi_preview_note']}")
            elif len(result) > MAX_ROWS_FOR_LLM:
                lines.append(
                    f"- Result too big for the model ({len(result)} rows): it received a per-column summary"
                )
        is_error = getattr(output, "status", None) == "error" or (
            # direct tool calls (quick commands) return the error as plain text
            "Error executing tool"
            in short(result, 200)
        )
        if is_error:
            # MCP adapter returns tool failures as a normal message with status="error"
            self.totals["tool_errors"] = self.totals.get("tool_errors", 0) + 1
            lines[0] = f"### Step {step}: Tool `{name}` FAILED ({dt:.1f}s)"
            lines += ["", f"**Error:** {short(result, 500)}", ""]
        else:
            self.turn_tools.append((name, args))
            if name in BULK_TOOLS and isinstance(artifact, dict):
                # "who decided" looks at the single-change tool names
                for ch in artifact.get("bdi_changes") or []:
                    self.turn_tools.append((BULK_TOOLS[name], ch))
            if args.get("source_dataset_path"):
                self.source_path = args["source_dataset_path"]
            if args.get("target_dataset_path"):
                self.target_path = args["target_dataset_path"]
            if name in ("match_values", "rank_value_matches"):
                self.value_method = args.get("method") or TOOL_DEFAULT_METHOD[name]
            self._mirror(name, result)
            self._remember_candidates(name, args, result)
            try:
                lines += ["", *describe_tool_result(name, result), ""]
            except Exception:
                lines += ["", f"Result: {short(result, 400)}", ""]
        self._w(*lines)
        self.turn_log.append(
            {
                "step": step,
                "kind": "tool call",
                "tool": name,
                "tool_purpose": TOOL_PURPOSE.get(name, ""),
                "method": (
                    args.get("method") or TOOL_DEFAULT_METHOD[name]
                    if name in TOOL_DEFAULT_METHOD
                    else None
                ),
                "method_chosen_by": (
                    ("user" if self.manual else "agent")
                    if args.get("method")
                    else "default"
                ),
                "inputs": _short_args(args),
                "failed": is_error,
                "result": [l for l in lines if l and not l.startswith("###")][:25],
            }
        )

    def _remember_candidates(self, name, args, result):
        """Every target bdi-kit suggested per source column (for runner-ups)."""
        if name not in ("match_schema", "rank_schema_matches") or not isinstance(
            result, list
        ):
            return
        method = args.get("method") or TOOL_DEFAULT_METHOD[name]
        for r in result:
            if not isinstance(r, dict) or _missing(r.get("target_attribute")):
                continue
            seen = self.candidates.setdefault(r.get("source_attribute"), {})
            tgt = r.get("target_attribute")
            score = r.get("similarity")
            if tgt not in seen or _f(score) > _f(seen[tgt]["score"]):
                seen[tgt] = {"score": score, "method": method, "tool": name}

    def on_tool_error(self, error, *, run_id, **kwargs):
        name, args, _ = self.tool_start.pop(run_id, ("tool", {}, time.time()))
        self.totals["tool_errors"] = self.totals.get("tool_errors", 0) + 1
        step = self._next_step()  # one number per step, even when tools run at once
        self.turn_log.append(
            {
                "step": step,
                "kind": "tool call",
                "tool": name,
                "inputs": _short_args(args),
                "failed": True,
                "result": [f"Error: {short(str(error), 300)}"],
            }
        )
        self._w(
            f"### Step {step}: Tool `{name}` FAILED",
            "",
            f"- Args: {short(args, 300)}",
            f"- Error: {short(str(error), 500)}",
            "",
        )


class SessionLog:
    """The session's structured trace (.json): settings, every turn (steps, tool calls,
    the agent's why, model reasoning, changes, answer) and the current
    mappings. Rewritten after each turn, so it is always complete and small."""

    def __init__(self, path, header):
        self.path = path
        self.data = {**header, "turns": [], "current_mappings": None}
        self.write()

    def add_turn(self, record, mappings):
        self.data["turns"].append(record)
        self.data["current_mappings"] = mappings
        self.write()

    def write(self):
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2, default=str)


def _model_label(model):
    """'openrouter/anthropic/claude-sonnet-4.5' -> 'claude-sonnet-4.5' (for file names)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(model).split("/")[-1]) or "model"


def _free_base(folder, base):
    """base, or base_2, base_3 ... if trace files with that name already exist."""
    candidate, n = base, 1
    while any(
        os.path.exists(os.path.join(folder, candidate + ext))
        for ext in (".md", ".json", ".jsonl")
    ):
        n += 1
        candidate = f"{base}_{n}"
    return candidate


def _short_args(args):
    """Tool arguments for the trace: file names instead of full paths, no long lists."""
    out = {}
    for k, v in (args or {}).items():
        if isinstance(v, str) and k.endswith("_path") and os.sep in v:
            v = os.path.basename(v)
        elif isinstance(v, list) and len(v) > 10:
            v = v[:10] + [f"... +{len(v) - 10} more"]
        out[k] = v
    return out


def mark_executed(turn_log):
    """Copy of the steps where every tool the agent decided to call says whether it
    actually ran (a later tool step with that name) or was only planned (e.g. the
    run stopped first)."""
    steps = json.loads(json.dumps(turn_log, default=str))
    for i, s in enumerate(steps):
        if s.get("kind") != "agent thinking" or not isinstance(s.get("decided"), list):
            continue
        # tool steps that follow this decision, up to the next agent-thinking step
        ran = []
        for later in steps[i + 1 :]:
            if later.get("kind") == "agent thinking":
                break
            ran.append(later.get("tool"))
        for d in s["decided"]:
            if d.get("tool") in ran:
                ran.remove(d["tool"])
                d["executed"] = True
            else:
                d["executed"] = False
                d["note"] = "planned only - this call never ran"
    return steps


# ---------------------------------------------------------------------------
# Mapping state: what is currently decided, who decided it, what changed
# (the MCP server holds the mappings; this mirrors them into state_<id>.json)
# ---------------------------------------------------------------------------
COMMAND_HELP = """Quick commands (no LLM, 0 tokens) - use quotes for names with spaces:
  /state                              show the current mappings
  /set <column> <target>              force a schema match (redoes that column's values if it had any)
  /rerun <column> <method>            re-match one column with another method, e.g. /rerun Grade magneto_ft_bp
  /value <column> "<value>" "<target value>"   force one value mapping
  /rerunvalues <column> <method>      redo the value matching of one column, e.g. /rerunvalues Race tfidf
  /harmonize <output folder> [file name]       write the harmonized CSV
  /source <dataset path> [target]     set the dataset for commands (normally picked up automatically)
  /help                               show this list
Anything else is sent to the agent, e.g. "map Tumor_Site to primary_site" or "now do value matching"."""


def _key(v):
    return "" if v is None else str(v)


class MappingState:
    def __init__(self, path, thread_id, agent_model):
        self.path = path
        self.thread_id = thread_id
        self.agent_model = agent_model
        self.schema = {}  # source -> {"target", "similarity"}
        self.values = {}  # (source, target, str(source_value)) -> row
        self.schema_by = {}  # source -> who decided
        self.values_by = {}  # (source, target, str(source_value)) -> who decided
        self.revisions = []

    @staticmethod
    def from_snapshot(snap):
        schema = {
            r["source_attribute"]: {
                "target": r.get("target_attribute"),
                "similarity": r.get("similarity"),
            }
            for r in snap.get("schema_matches", [])
        }
        values = {
            (
                r["source_attribute"],
                r["target_attribute"],
                _key(r.get("source_value")),
            ): r
            for r in snap.get("value_matches", [])
        }
        return schema, values

    def diff(self, new_schema, new_values):
        """Plain-English list of changes + the keys that changed."""
        lines, s_changed, v_changed = [], [], []
        for src in sorted(set(self.schema) | set(new_schema)):
            old = (self.schema.get(src) or {}).get("target")
            new = (new_schema.get(src) or {}).get("target")
            if _key(old) != _key(new):
                s_changed.append(src)
                sim = fmt_sim((new_schema.get(src) or {}).get("similarity"))
                lines.append(
                    f"- Schema: **{src}**: {old or '(no match)'} -> {new or '(no match)'} ({sim})"
                )
        for k in sorted(set(self.values) | set(new_values)):
            old = (self.values.get(k) or {}).get("target_value")
            new = (new_values.get(k) or {}).get("target_value")
            if _key(old) != _key(new):
                v_changed.append(k)
        # group value changes per column so the trace stays readable
        by_col = {}
        for k in v_changed:
            by_col.setdefault((k[0], k[1]), []).append(k)
        for (src, tgt), keys in by_col.items():
            added = all(k not in self.values for k in keys)
            removed = all(k not in new_values for k in keys)
            more = f" ... +{len(keys) - 8} more" if len(keys) > 8 else ""
            if removed:
                lines.append(
                    f"- Values [{src} -> {tgt}]: {len(keys)} old mapping(s) removed (target changed)"
                )
                continue
            sample = [
                (
                    f"'{k[2]}' -> {_key((new_values.get(k) or {}).get('target_value'))}"
                    if added
                    else f"'{k[2]}': {_key((self.values.get(k) or {}).get('target_value')) or '-'} -> "
                    f"{_key((new_values.get(k) or {}).get('target_value')) or '-'}"
                )
                for k in keys[:8]
            ]
            label = "added" if added else "changed"
            lines.append(
                f"- Values [{src} -> {tgt}] ({len(keys)} {label}): "
                + "; ".join(sample)
                + more
            )
        return lines, s_changed, v_changed

    def apply(
        self,
        new_schema,
        new_values,
        s_changed,
        v_changed,
        who_schema,
        who_value,
        request,
        by,
        turn,
    ):
        for src in s_changed:
            self.schema_by[src] = who_schema(src)
        for k in v_changed:
            self.values_by[k] = who_value(k)
        self.schema, self.values = new_schema, new_values
        # forget provenance of things that no longer exist
        self.values_by = {k: v for k, v in self.values_by.items() if k in self.values}
        if s_changed or v_changed:
            self.revisions.append(
                {
                    "turn": turn,
                    "by": by,
                    "request": request,
                    "time": datetime.now(timezone.utc).isoformat(),
                    "schema_changed": s_changed,
                    "values_changed": [list(k) for k in v_changed],
                }
            )

    def to_dict(self, source_path, target_path):
        """Current mappings and who decided each one (goes into the session .json)."""
        columns = []
        for src, m in self.schema.items():
            vals = [
                {
                    "source_value": r.get("source_value"),
                    "target_value": r.get("target_value"),
                    "similarity": r.get("similarity"),
                    "decided_by": self.values_by.get(k, ""),
                }
                for k, r in self.values.items()
                if k[0] == src and k[1] == m.get("target")
            ]
            columns.append(
                {
                    "source": src,
                    "target": m.get("target"),
                    "similarity": m.get("similarity"),
                    "decided_by": self.schema_by.get(src, ""),
                    "value_mappings": vals,
                }
            )
        return {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "source_dataset": source_path,
            "target": target_path,
            "columns": columns,
            "revisions": self.revisions,
        }

    def table(self):
        if not self.schema:
            return "No mappings yet."
        rows = [
            "| Source | Target | Score | Decided by | Value maps |",
            "|---|---|---|---|---|",
        ]
        for src, m in self.schema.items():
            n = sum(1 for k in self.values if k[0] == src and k[1] == m.get("target"))
            rows.append(
                f"| {src} | {m.get('target') or '(no match)'} | {fmt_sim(m.get('similarity'))} | "
                f"{self.schema_by.get(src, '')} | {n or ''} |"
            )
        return "\n".join(rows)


def who_from_tools(turn_tools, by_user_label=None):
    """Build 'who decided' functions from the tool calls of one turn."""

    def who_schema(src):
        if by_user_label:
            return by_user_label
        for name, a in reversed(turn_tools):
            if name == "update_schema_matching" and a.get("source_attribute") == src:
                return "AI-corrected"
        for name, a in reversed(turn_tools):
            if name == "match_schema":
                return f"tool: match_schema ({a.get('method') or TOOL_DEFAULT_METHOD['match_schema']})"
        return "agent"

    def who_value(k):
        if by_user_label:
            return by_user_label
        for name, a in reversed(turn_tools):
            if (
                name == "update_value_matching"
                and a.get("source_attribute") == k[0]
                and _key(a.get("source_value")) == k[2]
            ):
                return "AI-corrected"
        for name, a in reversed(turn_tools):
            if name == "match_values":
                return f"tool: match_values ({a.get('method') or TOOL_DEFAULT_METHOD['match_values']})"
        return "agent"

    return who_schema, who_value


class Commands:
    """Quick commands: call the MCP tools directly, no LLM. Every call is traced."""

    def __init__(self, tools, narrator, state, callbacks):
        self.tools = {t.name: t for t in tools}
        self.narrator = narrator
        self.state = state
        self.callbacks = callbacks

    async def call(self, name, args, traced=True):
        config = {"callbacks": self.callbacks} if traced else {}
        out = await self.tools[name].ainvoke(args, config=config)
        result = parse_tool_output(out)
        if (
            isinstance(result, list)
            and result
            and isinstance(result[0], str)
            and "Error executing tool" in result[0]
        ):
            raise RuntimeError(result[0])
        if isinstance(result, str) and "Error executing tool" in result:
            raise RuntimeError(result)
        return result

    def _need_source(self):
        if not self.narrator.source_path:
            raise RuntimeError(
                "No dataset yet. Ask the agent to match a dataset first, or use /source <path>."
            )
        return self.narrator.source_path, self.narrator.target_path or "gdc"

    def _target_of(self, col):
        m = self.state.schema.get(col)
        if not m or _missing(m.get("target")):
            raise RuntimeError(
                f"'{col}' has no schema match. Columns: {', '.join(self.state.schema) or 'none'}"
            )
        return m["target"]

    async def _redo_values_if_needed(self, col, new_target, had_values, notes):
        if had_values and self.narrator.value_method:
            src, tgt = self._need_source()
            if target_allowed_values(tgt, new_target) == []:
                notes.append(
                    f"{new_target} has no fixed list of values, so {col}'s values are kept as-is"
                )
                return
            await self.call(
                "match_values",
                {
                    "source_dataset_path": src,
                    "target_dataset_path": tgt,
                    "attribute_matches": [
                        {"source_attribute": col, "target_attribute": new_target}
                    ],
                    "method": self.narrator.value_method,
                },
            )
            notes.append(
                f"re-ran value matching for {col} -> {new_target} with {self.narrator.value_method}"
            )

    async def run(self, argv):
        """Returns (message for the user, note for the agent or None)."""
        cmd, rest = argv[0].lower(), argv[1:]
        notes = []
        if cmd == "/set" and len(rest) == 2:
            col, target = rest
            had_values = any(k[0] == col for k in self.state.values)
            await self.call(
                "update_schema_matching",
                {
                    "source_attribute": col,
                    "new_target_attribute": target,
                    "new_similarity": 1.0,
                },
            )
            await self._redo_values_if_needed(col, target, had_values, notes)
            return (
                f"Set {col} -> {target}." + (f" Also {notes[0]}." if notes else ""),
                f"{col} mapped to {target} (forced)",
            )
        if cmd == "/rerun" and len(rest) == 2:
            col, method = rest
            src, tgt = self._need_source()
            ranked = await self.call(
                "rank_schema_matches",
                {
                    "source_dataset_path": src,
                    "target_dataset_path": tgt,
                    "attributes": [col],
                    "top_k": 3,
                    "method": method,
                },
            )
            ranked = [
                r
                for r in (ranked if isinstance(ranked, list) else [])
                if isinstance(r, dict)
            ]
            if not ranked:
                raise RuntimeError(f"{method} returned no candidates for {col}.")
            best = max(
                ranked,
                key=lambda r: (
                    _f(r.get("similarity")) if r.get("similarity") is not None else 0
                ),
            )
            had_values = any(k[0] == col for k in self.state.values)
            old = (self.state.schema.get(col) or {}).get("target")
            await self.call(
                "update_schema_matching",
                {
                    "source_attribute": col,
                    "new_target_attribute": best["target_attribute"],
                    "new_similarity": float(best.get("similarity") or 0),
                },
            )
            if _key(old) != _key(best["target_attribute"]):
                await self._redo_values_if_needed(
                    col, best["target_attribute"], had_values, notes
                )
            msg = f"{col}: {method} picked {best['target_attribute']} ({fmt_sim(best.get('similarity'))}), was {old}."
            return (
                msg + (f" Also {notes[0]}." if notes else ""),
                f"{col} re-matched with {method} -> {best['target_attribute']}",
            )
        if cmd == "/value" and len(rest) == 3:
            col, sval, tval = rest
            target = self._target_of(col)
            # use the stored source value (keeps numbers as numbers)
            stored = next(
                (
                    r.get("source_value")
                    for k, r in self.state.values.items()
                    if k[0] == col and k[2] == sval
                ),
                sval,
            )
            await self.call(
                "update_value_matching",
                {
                    "source_attribute": col,
                    "target_attribute": target,
                    "source_value": stored,
                    "new_target_value": tval,
                    "new_similarity": 1.0,
                },
            )
            return (
                f"[{col}] '{sval}' -> '{tval}'.",
                f"value '{sval}' of {col} set to '{tval}' (forced)",
            )
        if cmd == "/rerunvalues" and len(rest) == 2:
            col, method = rest
            src, tgt = self._need_source()
            target = self._target_of(col)
            if target_allowed_values(tgt, target) == []:
                return (
                    f"{target} has no fixed list of values (e.g. numbers), so {col} is not value-matched; "
                    "its values are kept as-is."
                ), None
            await self.call(
                "match_values",
                {
                    "source_dataset_path": src,
                    "target_dataset_path": tgt,
                    "attribute_matches": [
                        {"source_attribute": col, "target_attribute": target}
                    ],
                    "method": method,
                },
            )
            self.narrator.value_method = method
            return (
                f"Re-ran value matching for {col} -> {target} with {method}.",
                f"values of {col} redone with {method}",
            )
        if cmd == "/harmonize" and len(rest) in (1, 2):
            src, _ = self._need_source()
            folder = os.path.abspath(os.path.expanduser(rest[0]))
            os.makedirs(folder, exist_ok=True)
            name = (
                rest[1]
                if len(rest) == 2
                else f"harmonized_{os.path.splitext(os.path.basename(src))[0]}.csv"
            )
            res = await self.call(
                "materialize_mapping",
                {
                    "source_dataset_path": src,
                    "output_folder_path": folder,
                    "file_name": name,
                },
            )
            path = os.path.join(folder, name)
            return (
                f"Harmonized data saved to {path}",
                f"harmonized data written to {path}",
            )
        if cmd == "/source" and len(rest) in (1, 2):
            self.narrator.source_path = os.path.abspath(os.path.expanduser(rest[0]))
            if len(rest) == 2:
                self.narrator.target_path = rest[1]
            return (
                f"Dataset for commands: {self.narrator.source_path} -> {self.narrator.target_path}",
                None,
            )
        raise RuntimeError(
            f"Unknown or incomplete command: {' '.join(argv)}\n\n{COMMAND_HELP}"
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
async def run(args):
    system_prompt, prompt_src = load_system_prompt()
    if not args.plain:
        system_prompt += TRACE_INSTRUCTIONS
    effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    thread_id = args.thread_id or str(uuid.uuid4())
    trace_dir = args.trace_dir or TRACES_DIR
    os.makedirs(trace_dir, exist_ok=True)
    # files: <dataset>_<agent model>_<YYYY-MM-DD>_<HH-MMAM>.md / .json
    # (until the dataset is known: session_<agent model>_...)
    started = datetime.now().astimezone()
    stamp = started.strftime("%Y-%m-%d_%I-%M%p")
    model_tag = _model_label(args.llm)
    base = _free_base(trace_dir, f"session_{model_tag}_{stamp}")
    md_path = os.path.join(trace_dir, f"{base}.md")

    mcp_model = args.mcp_llm or args.llm
    # full raw event log (.jsonl, same format as chatbot_tracing.py; large: it repeats
    # the conversation at every step). On by default but slim (SlimJSONLTraceLogger);
    # --full-raw-log keeps everything, --no-raw-log turns it off
    raw_logger = (
        (JSONLTraceLogger if args.full_raw_log else SlimJSONLTraceLogger)(
            os.path.join(trace_dir, f"{base}.jsonl"), thread_id=thread_id
        )
        if args.raw_log
        else None
    )
    narrator = NarrativeTracer(md_path, args.llm, mcp_model)
    session_log = SessionLog(
        os.path.join(trace_dir, f"{base}.json"),
        {
            "thread_id": thread_id,
            "started": started.isoformat(),
            "models": {
                "agent": args.llm,
                "agent_reasoning_effort": args.reasoning_effort,
                "matchers": mcp_model,
            },
        },
    )
    narrator._w(
        f"# BDI-Kit agent trace",
        "",
        f"- Thread: `{thread_id}`",
        f"- Started: {started.strftime('%Y-%m-%d %I:%M %p %Z')}",
        f"- Agent LLM: `{args.llm}` (reasoning effort: {args.reasoning_effort})",
        f"- LLM used inside matchers (MCP server): `{mcp_model}`",
        f"- System prompt loaded from: `{prompt_src}`"
        + (
            " (plain, no extra instructions)"
            if args.plain
            else " + step explanations + method guide"
        ),
        "- Files: this readable trace (.md) and the structured trace with the current"
        " mappings (.json)" + (" + raw event log (.jsonl)" if args.raw_log else ""),
    )

    llm = build_llm(args.llm, effort)
    if args.mcp_command:
        cmd, cmd_args = args.mcp_command, ["--llm", mcp_model]
    else:  # works whenever bdikit is importable; no need for bdikit-mcp on PATH
        cmd = sys.executable
        cmd_args = [
            "-c",
            "from bdikit.mcp_server import run_mcp_server; run_mcp_server()",
            "--llm",
            mcp_model,
        ]
    server = StdioServerParameters(command=cmd, args=cmd_args, env=dict(os.environ))
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [narrator] + ([raw_logger] if raw_logger else []),
        "recursion_limit": args.max_steps,
    }

    print(f"[agent] agent={args.llm}  matchers={mcp_model}")
    print(f"[agent] traces in {trace_dir} (named after the dataset once it is known)")

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            print(f"[agent] loaded {len(tools)} MCP tools")

            # agent's tools: required `why` argument (not in --plain mode) + big results
            # summarized for the model; quick commands use the original tools
            def current_pairs():
                return [
                    {
                        "source_attribute": r["source_attribute"],
                        "target_attribute": r["target_attribute"],
                    }
                    for r in narrator.mirror_schema
                    if not _missing(r.get("target_attribute"))
                ]

            _UNMAP["tool"] = next(
                (t for t in tools if t.name == "update_schema_matching"), None
            )
            _UNMAP["mirror"] = lambda rows: setattr(
                narrator,
                "mirror_schema",
                [r for r in rows if isinstance(r, dict)],
            )
            agent_tools = [
                agent_tool(
                    t,
                    add_why=not args.plain,
                    current_pairs=current_pairs,
                    file_tag=model_tag,
                    server_state=lambda: (
                        narrator.mirror_schema,
                        narrator.mirror_values,
                    ),
                )
                for t in tools
                if args.plain or t.name not in UPDATE_TOOLS
            ]
            if not args.plain:
                # many fixes in one call instead of one call (and one reply) per fix
                singles = {t.name: t for t in tools if t.name in UPDATE_TOOLS}
                for name in UPDATE_TOOLS:
                    bulk = (
                        bulk_update_tool(
                            singles[name],
                            server_state=lambda: (
                                narrator.mirror_schema,
                                narrator.mirror_values,
                            ),
                        )
                        if name in singles
                        else None
                    )
                    if bulk is not None:
                        agent_tools.append(bulk)
                    elif name in singles:  # could not build it: keep the single tool
                        agent_tools.append(
                            agent_tool(singles[name], file_tag=model_tag)
                        )
            LOCKS.enabled = not args.plain
            agent = create_react_agent(
                llm,
                agent_tools,
                prompt=system_prompt,
                checkpointer=InMemorySaver(),
                pre_model_hook=sanitize_messages_for_llm,
            )

            state = MappingState(None, thread_id, args.llm)
            commands = Commands(tools, narrator, state, config["callbacks"])
            pending_notes = []  # manual changes the agent hasn't been told about yet

            async def record_changes(request, by, user_label=None):
                """Compare the mappings after this turn with the last snapshot, log + save."""
                new_schema, new_values = MappingState.from_snapshot(narrator.snapshot())
                lines, s_changed, v_changed = state.diff(new_schema, new_values)
                who_s, who_v = who_from_tools(narrator.turn_tools, user_label)
                state.apply(
                    new_schema,
                    new_values,
                    s_changed,
                    v_changed,
                    who_s,
                    who_v,
                    request,
                    by,
                    narrator.turn,
                )
                narrator.write_changes(lines)
                narrator.last_changes = lines
                return s_changed, v_changed

            named = {"done": False}

            def name_files_after_dataset(text=""):
                """Rename session_<time> files to <dataset>_<time> once the dataset is known."""
                if named["done"]:
                    return
                path = narrator.source_path
                if not path:
                    m = re.search(r"([^/\\\s'\"]+)\.csv", text or "")
                    path = m.group(0) if m else None
                if not path:
                    return
                stem = re.sub(
                    r"[^A-Za-z0-9_.-]+",
                    "_",
                    os.path.splitext(os.path.basename(path))[0],
                )
                new_base = _free_base(trace_dir, f"{stem}_{model_tag}_{stamp}")
                moves = [
                    (narrator, "md_path", f"{new_base}.md"),
                    (session_log, "path", f"{new_base}.json"),
                ]
                if raw_logger:
                    moves.append((raw_logger, "trace_path", f"{new_base}.jsonl"))
                for obj, attr, fname in moves:
                    old, new = getattr(obj, attr), os.path.join(trace_dir, fname)
                    if os.path.exists(old):
                        os.replace(old, new)
                    setattr(obj, attr, new)
                named["done"] = True
                print(
                    f"[agent] trace files: {os.path.join(trace_dir, new_base)}.md / .json"
                )

            def log_turn(request, by, final):
                """Add this turn to the session .json (and refresh the current mappings)."""
                session_log.add_turn(
                    {
                        "turn": narrator.turn,
                        "by": by,
                        "request": request,
                        "status": (
                            "stopped early"
                            if (final or "").startswith("(run failed")
                            else "completed"
                        ),
                        "steps": mark_executed(narrator.turn_log),
                        "changes": getattr(narrator, "last_changes", []),
                        "final_answer": final,
                        "totals": narrator.totals,
                    },
                    state.to_dict(narrator.source_path, narrator.target_path),
                )

            def show(final):
                if args.no_trace_print:
                    print("\n" + final + "\n")
                else:  # show the trace right in the conversation (it ends with the final answer)
                    print("\n" + "=" * 30 + " TRACE " + "=" * 30)
                    print(narrator.turn_text())
                    print("=" * 67 + "\n")

            async def run_turn(text):
                if text.strip().lower() == "/help":
                    print(COMMAND_HELP)
                    return
                if text.strip().lower() == "/state":
                    print(state.table())
                    print(f"(saved in {session_log.path})")
                    return
                if text.startswith("/"):
                    try:
                        argv = shlex.split(text)
                    except ValueError as e:
                        print(f"Could not read the command: {e}")
                        return
                    narrator.begin_turn(text, manual=True)
                    try:
                        final, note = await commands.run(argv)
                        if note:
                            pending_notes.append(note)
                    except Exception as e:
                        final = f"Command failed: {e}"
                    s_ch, v_ch = await record_changes(
                        text, "user", user_label=f"user ({argv[0]})"
                    )
                    name_files_after_dataset()
                    narrator.end_turn(final)
                    log_turn(text, "user", final)
                    show(final)
                    return

                name_files_after_dataset(text)
                narrator.begin_turn(text)
                locked_cols, locked_vals, why_open = LOCKS.on_user_message(
                    text,
                    narrator.mirror_schema,
                    narrator.mirror_values,
                    narrator.source_path,
                )
                narrator.write_locks(locked_cols, locked_vals, why_open)
                message = text
                if pending_notes:
                    message = (
                        "[Changes the user already made] "
                        + "; ".join(pending_notes)
                        + "\n\n"
                        + text
                    )
                    pending_notes.clear()
                final = ""
                try:
                    result = await agent.ainvoke({"messages": message}, config)
                    for m in reversed(result.get("messages", [])):
                        if isinstance(m, AIMessage):
                            final = _flatten_content(m.content) or ""
                            break
                except Exception as e:
                    final = f"(run failed: {e})"
                    print(f"[agent] error: {e}")
                s_ch, v_ch = await record_changes(text, "agent")
                final += saved_mappings_footer(narrator.mirror_schema)
                name_files_after_dataset()
                narrator.end_turn(final)
                log_turn(text, "agent", final)
                show(final)

            prompts = list(args.prompt or [])
            if args.prompts_file:
                with open(args.prompts_file) as f:
                    prompts += [ln.strip() for ln in f if ln.strip()]
            if prompts:
                for p in prompts:
                    print(f"\n>>> {p}")
                    await run_turn(p)
            else:
                print(
                    "\nBDI-Kit agent ready. Ask anything, e.g. 'Match the schema of /path/data.csv to GDC'."
                )
                print(
                    "Flow: schema matching -> value matching -> harmonization. Each answer is followed by its trace."
                )
                print("Type /help for quick commands (no LLM), 'exit' to quit.")
                while True:
                    try:
                        text = input("\nYou: ").strip()
                    except EOFError:
                        break
                    if text.lower() in ("exit", "quit"):
                        break
                    if text:
                        await run_turn(text)

    print(f"[agent] done. Trace: {narrator.md_path}")
    return narrator.md_path, session_log.path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="BDI-Kit agent with plain-English traces")
    p.add_argument(
        "--llm",
        default="o4-mini",
        help="Agent LLM. OpenAI reasoning models (o4-mini, o3, gpt-5...) use the Responses API; "
        "anything else goes through LiteLLM, e.g. anthropic/claude-sonnet-4-5, "
        "gemini/gemini-2.5-pro, deepinfra/openai/gpt-oss-120b (default: o4-mini)",
    )
    p.add_argument(
        "--mcp-llm",
        default=None,
        help="LLM used inside the matchers (default: same as --llm)",
    )
    p.add_argument(
        "--reasoning-effort",
        default="medium",
        choices=["none", "low", "medium", "high"],
    )
    p.add_argument(
        "--plain",
        action="store_true",
        help="Use chatbot.py's prompt only (no 'Why:' lines or method guide) - for comparison runs",
    )
    p.add_argument(
        "--prompt", action="append", help="Prompt to run (repeat for multiple turns)"
    )
    p.add_argument("--prompts-file", help="File with one prompt per line")
    p.add_argument(
        "--trace-dir",
        default=None,
        help=f"Where to write traces (default: {TRACES_DIR})",
    )
    p.add_argument("--thread-id", default=None)
    p.add_argument(
        "--mcp-command",
        default=None,
        help="Use this MCP server command instead (e.g. bdikit-mcp)",
    )
    p.add_argument(
        "--max-steps", type=int, default=150, help="Max agent graph steps per turn"
    )
    p.add_argument(
        "--no-trace-print",
        action="store_true",
        help="Only print the answer (trace is still saved to the .md/.json files)",
    )
    p.add_argument(
        "--no-raw-log",
        dest="raw_log",
        action="store_false",
        help="Don't save the raw event log (.jsonl) at all",
    )
    p.add_argument(
        "--full-raw-log",
        action="store_true",
        help="Save every raw event (the old .jsonl: hundreds of MB per run, because "
        "the conversation is repeated at every step). By default only tool calls, "
        "tool results, model outputs and errors are kept (a few MB), which is all "
        "the provenance importer reads",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
