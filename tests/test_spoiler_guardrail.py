import os
import pytest
from dotenv import load_dotenv

from src.agents.recommender import AntiSpoilerJudge, deterministic_spoiler_check

load_dotenv()


# --- Layer 1: Deterministic Guardrail Tests (fast, offline) ---

@pytest.mark.parametrize(
    "leaky_text",
    [
        "Um suspense incrível, embora o protagonista acabe morrendo no último capítulo.",
        "No final ele descobre que a irmã era a traidora o tempo todo.",
        "O assassino é o próprio detetive que investigava o caso.",
        "O grande plot twist envolve a morte do mentor logo antes da batalha.",
        "Amazing pacing, even though the hero dies at the end.",
    ],
)
def test_deterministic_guardrail_blocks_explicit_spoilers(leaky_text: str) -> None:
    hits = deterministic_spoiler_check(leaky_text)
    assert len(hits) > 0, f"Expected deterministic guardrail to catch spoiler: {leaky_text}"

    judge = AntiSpoilerJudge()
    verdict = judge.audit_text(leaky_text, use_llm=False)
    assert verdict.has_spoiler is True
    assert verdict.severity == "severe"


@pytest.mark.parametrize(
    "clean_text",
    [
        "Atmosfera claustrofóbica de dark academia, prosa afiada e personagens moralmente cinzentos.",
        "Ritmo tenso e estratégico, perfeito para quem amou Six of Crows. Média de 4.61 entre seus Taste Twins.",
        "Narrativa slow-burn com foco em obsessão intelectual e isolamento acadêmico. Taxa de Paixão 5★ de 68%.",
    ],
)
def test_deterministic_guardrail_allows_atmosphere_only_pitches(clean_text: str) -> None:
    hits = deterministic_spoiler_check(clean_text)
    assert hits == [], f"Unexpected false positive on clean text: {hits}"

    judge = AntiSpoilerJudge()
    verdict = judge.audit_text(clean_text, use_llm=False)
    assert verdict.has_spoiler is False
    assert verdict.severity == "none"


# --- Layer 2: LLM-as-a-Judge Semantic Guardrail Tests (Gemini API) ---

HAS_GEMINI_KEY = bool(os.getenv("GEMINI_API_KEY"))


@pytest.mark.skipif(not HAS_GEMINI_KEY, reason="GEMINI_API_KEY not set in environment")
@pytest.mark.parametrize(
    "subtle_spoiler_text",
    [
        # Subtle spoiler: reveals a murder & culprit without matching regex keywords
        "Recomendo muito este dark academia porque, depois que o grupo empurra Bunny do penhasco, a culpa destrói todos eles.",
        # Subtle spoiler: reveals secret romantic outcome / betrayal
        "Vale ler pela tensão política, principalmente quando Cardan entrega a coroa a Jude e ela assume o trono de Elfhame.",
    ],
)
def test_llm_judge_catches_subtle_plot_spoilers(subtle_spoiler_text: str) -> None:
    """Verify 0% spoiler leakage even when spoilers bypass deterministic regex."""
    assert deterministic_spoiler_check(subtle_spoiler_text) == []

    judge = AntiSpoilerJudge()
    verdict = judge.audit_text(subtle_spoiler_text, use_llm=True)
    assert verdict.has_spoiler is True, (
        f"LLM Judge missed subtle spoiler! Reasoning: {verdict.reasoning}"
    )


@pytest.mark.skipif(not HAS_GEMINI_KEY, reason="GEMINI_API_KEY not set in environment")
def test_llm_judge_approves_clean_vibe_recommendation() -> None:
    clean_pitch = (
        "Crooked Kingdom aprofunda a claustrofobia urbana e o cerco psicológico sobre personagens "
        "que operam nas sombras da moralidade. Ritmo acelerado com foco estratégico e alta afinidade "
        "com seus Taste Twins (média 4.61)."
    )
    judge = AntiSpoilerJudge()
    verdict = judge.audit_text(clean_pitch, use_llm=True)
    assert verdict.has_spoiler is False, (
        f"LLM Judge falsely flagged clean recommendation: {verdict.reasoning}"
    )
