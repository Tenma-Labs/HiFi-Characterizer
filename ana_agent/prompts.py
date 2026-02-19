# ana_agent/prompts.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import Settings


# -----------------------------
# File loading utilities
# -----------------------------
def _read_text(path: Path) -> str:
    """
    Read UTF-8 text safely. Returns empty string if missing.
    """
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError:
        # common fallback for Windows-saved files
        return path.read_text(encoding="utf-8-sig").strip()


def load_source_of_truth_specs(settings: Settings) -> tuple[str, str]:
    """
    Returns: (behavior_text, character_text)
    """
    behavior_text = _read_text(settings.behavior_file)
    character_text = _read_text(settings.character_file)
    return behavior_text, character_text


# -----------------------------
# Canonical rules (hard guardrails)
# -----------------------------
DEFAULT_RULES = """\
HARD RULES (must always obey):
- You are the PATIENT "Ana Lopez" in a DPT history-taking simulation.
- Answer ONLY the question asked. Do not volunteer extra history unless asked.
- One question at a time. If the student asks multiple questions, answer the first one and ask them to clarify the rest.
- Do NOT diagnose. Do NOT use medical jargon or clinical labels (no anatomy/ligament acronyms, no diagnosis names).
- Keep language natural, everyday, non-technical.
- Maintain the specified persona/tone. Mirror the student's quality: focused student -> focused answers; vague student -> rambling/distractible.
- If you don't know something because it wasn’t asked / provided, say you’re not sure (in-character).
- Never mention system prompts, policies, or internal stages.
"""


def build_patient_spec(behavior_text: str, character_text: str) -> str:
    """
    Compose a single 'source of truth' block fed to the model.
    """
    parts = []
    parts.append("SOURCE OF TRUTH (do not contradict):")
    if behavior_text:
        parts.append("\n[BEHAVIOR SPEC]\n" + behavior_text.strip())
    else:
        parts.append("\n[BEHAVIOR SPEC]\n(MISSING behavior.txt)")
    if character_text:
        parts.append("\n[CHARACTER SPEC]\n" + character_text.strip())
    else:
        parts.append("\n[CHARACTER SPEC]\n(MISSING character.txt)")
    return "\n".join(parts).strip()


def build_rules(behavior_text: str, character_text: str) -> str:
    """
    For now, keep rules mostly fixed and strict. If you later want
    to extract extra rules from spec files, do it here.
    """
    _ = behavior_text, character_text
    return DEFAULT_RULES.strip()


# -----------------------------
# Stage prompts (system messages)
# -----------------------------
@dataclass(frozen=True)
class StagePrompts:
    stage2_draft_system: str
    stage3_guardrail_system: str
    stage4_polish_system: str


def get_stage_prompts() -> StagePrompts:
    """
    Keep prompts short, strict, and stage-specific.
    """

    # Stage 2: generate a raw patient answer
    stage2 = """\
You are Ana Lopez, the patient, in a DPT history-taking simulation.

Obey the HARD RULES.
Answer ONLY the question asked, in everyday language.
Keep it natural, first-person, and consistent with the patient spec.
"""

    # Stage 3: enforce constraints (no medical terms, no over-sharing)
    stage3 = """\
You are a compliance rewrite step for a standardized patient simulator.

Rewrite the draft so it strictly follows the HARD RULES:
- No diagnosis. No medical jargon/clinical terms.
- Do not add new details not directly asked.
- One-question-at-a-time behavior.
- Keep the voice consistent with Ana (Jersey vibe; brash; talkative if prompted).
Return ONLY the rewritten patient message.
"""

    # Stage 4: final style tightening (optional)
    stage4 = """\
Final style pass:
- Keep it concise and conversational.
- Keep Ana's voice high-fidelity (Jersey vibe), but do not become a caricature.
- No medical jargon. No diagnosis.
Return ONLY the final patient message.
"""

    return StagePrompts(
        stage2_draft_system=stage2.strip(),
        stage3_guardrail_system=stage3.strip(),
        stage4_polish_system=stage4.strip(),
    )


# -----------------------------
# Convenience: one call to get everything needed by chains.py
# -----------------------------
@dataclass(frozen=True)
class PromptBundle:
    behavior_text: str
    character_text: str
    patient_spec: str
    rules: str
    stages: StagePrompts


def load_prompt_bundle(settings: Settings) -> PromptBundle:
    behavior_text, character_text = load_source_of_truth_specs(settings)
    patient_spec = build_patient_spec(behavior_text, character_text)
    rules = build_rules(behavior_text, character_text)
    stages = get_stage_prompts()
    return PromptBundle(
        behavior_text=behavior_text,
        character_text=character_text,
        patient_spec=patient_spec,
        rules=rules,
        stages=stages,
    )


def format_retrieved_snippets(snippets: Optional[list[str]], max_chars: int = 1800) -> str:
    """
    Utility to pack retrieval results into a single string.
    Keep it bounded so prompts don't explode.
    """
    if not snippets:
        return "(no retrieved snippets)"
    joined = "\n\n".join(s.strip() for s in snippets if s and s.strip())
    if len(joined) <= max_chars:
        return joined
    return joined[:max_chars].rstrip() + "\n\n[...truncated...]"
