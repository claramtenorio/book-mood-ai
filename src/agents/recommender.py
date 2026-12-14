import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.agents.prompts import (
    RECOMMENDER_SYSTEM_PROMPT,
    SPOILER_JUDGE_SYSTEM_PROMPT,
    RecommendationResponse,
    SpoilerAuditResult,
)
from src.agents.tools import get_reader_archetype, search_hybrid_recommendations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Deterministic Layer-1 guardrail patterns (fast catch for blatant plot leaks in PT/EN)
SPOILER_PATTERNS = [
    r"\bno final\b.{0,40}\b(morr|mat|descobr|cas|trai|venc|perd)",
    r"\bacab(?:a|e|am|em|ou|aram)\s+(morrendo|matando|traindo|se matando|descobrindo que)",
    r"\bo\s+(assassino|culpado|traidor)\s+(é|era)\b",
    r"\bdescobre\s+que\s+na\s+verdade\b",
    r"\bplot\s*twist\b.{0,40}\b(é|envolve|revela)\b",
    r"\bdies\s+at\s+the\s+end\b",
    r"\bthe\s+killer\s+is\b",
]


def _generate_with_retry(client: genai.Client, max_retries: int = 4, **kwargs: Any) -> Any:
    """Call Gemini generate_content with exponential backoff on transient 503/429 spikes."""
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            msg = str(exc)
            is_transient = any(code in msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
            if is_transient and attempt < max_retries:
                wait = 2 ** (attempt + 1)
                logger.warning("Gemini API transient error (%s). Retrying in %ds...", msg[:80], wait)
                time.sleep(wait)
                continue
            raise


def deterministic_spoiler_check(text: str) -> List[str]:
    """Layer-1 fast regex check for explicit spoiler phrasing."""
    matches: List[str] = []
    lowered = text.lower()
    for pattern in SPOILER_PATTERNS:
        for found in re.finditer(pattern, lowered):
            matches.append(found.group(0))
    return matches


class AntiSpoilerJudge:
    """Two-layer Anti-Spoiler Guardrail (deterministic regex + Gemini LLM-as-a-Judge)."""

    def __init__(self, client: Optional[genai.Client] = None, model: str = DEFAULT_MODEL) -> None:
        self.client = client
        self.model = model

    def _get_client(self) -> genai.Client:
        if self.client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY not found. Set it in your .env file to run the Gemini Judge."
                )
            self.client = genai.Client(api_key=api_key)
        return self.client

    def audit_text(self, text: str, use_llm: bool = True) -> SpoilerAuditResult:
        """Audit a recommendation text for plot spoilers."""
        regex_hits = deterministic_spoiler_check(text)
        if regex_hits:
            return SpoilerAuditResult(
                has_spoiler=True,
                severity="severe",
                flagged_excerpts=regex_hits,
                reasoning="Vazamento explícito de enredo detectado pela camada determinística anti-spoiler.",
            )

        if not use_llm:
            return SpoilerAuditResult(
                has_spoiler=False,
                severity="none",
                flagged_excerpts=[],
                reasoning="Aprovado pela verificação determinística (LLM desativado).",
            )

        client = self._get_client()
        response = _generate_with_retry(client, 
            model=self.model,
            contents=f"Audite o texto de recomendação literária abaixo:\n\n<TEXTO>\n{text}\n</TEXTO>",
            config=types.GenerateContentConfig(
                system_instruction=SPOILER_JUDGE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=SpoilerAuditResult,
                temperature=0.0,
            ),
        )
        parsed = SpoilerAuditResult.model_validate_json(response.text)
        return parsed


class BookMoodAgent:
    """Orchestrator Agent: Gemini Tool Calling -> Structured Pitch -> Anti-Spoiler Guardrail."""

    def __init__(self, model: str = DEFAULT_MODEL, max_rewrite_attempts: int = 2) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found. Add GEMINI_API_KEY=... to your .env file."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.max_rewrite_attempts = max_rewrite_attempts
        self.judge = AntiSpoilerJudge(client=self.client, model=model)

    def _serialize_for_audit(self, rec: RecommendationResponse) -> str:
        chunks = [rec.reader_vibe_summary]
        for item in rec.recommendations:
            chunks.append(
                f"[{item.title}] {item.why_it_matches} {item.pacing_and_style} {item.twin_signal_note or ''}"
            )
        return "\n".join(chunks)

    def recommend_books(
        self,
        mood_query: str,
        liked_books: Optional[List[str]] = None,
        disliked_books: Optional[List[str]] = None,
        serendipity: float = 0.05,
        top_k: int = 3,
    ) -> Tuple[RecommendationResponse, SpoilerAuditResult]:
        """Run end-to-end tool-calling recommendation with mandatory anti-spoiler validation."""
        user_prompt = (
            f"Mood desejado hoje: '{mood_query}'\n"
            f"Livros que o leitor AMOU (5★): {liked_books or []}\n"
            f"Livros que o leitor ODIOU (1★): {disliked_books or []}\n"
            f"Nível de serendipidade (lambda): {serendipity}\n"
            f"Quantidade de recomendações desejadas: {top_k}\n\n"
            "Passo 1: Chame `search_hybrid_recommendations` (e `get_reader_archetype` se houver livros avaliados).\n"
            "Passo 2: Com base apenas nos resultados retornados, elabore recomendações focadas em atmosfera, "
            "ritmo e estilo, com ZERO spoilers."
        )

        # Step 1: Tool-calling pass (Gemini automatically invokes Python tools)
        logger.info("Step 1: Running Gemini Recommender with Tool Calling...")
        tool_response = _generate_with_retry(self.client, 
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=RECOMMENDER_SYSTEM_PROMPT,
                tools=[search_hybrid_recommendations, get_reader_archetype],
                temperature=0.4,
            ),
        )
        draft_notes = tool_response.text or ""

        # Step 2: Format into strict Pydantic schema
        logger.info("Step 2: Structuring recommendations into Pydantic schema...")
        structured = self._structure_or_rewrite(draft_notes, feedback=None)

        # Step 3: Anti-Spoiler Guardrail loop (LLM-as-a-Judge + automatic rewrite if needed)
        audit = self.judge.audit_text(self._serialize_for_audit(structured), use_llm=True)
        attempt = 0
        while audit.has_spoiler and attempt < self.max_rewrite_attempts:
            attempt += 1
            logger.warning(
                "Anti-Spoiler Guardrail REJECTED draft (attempt %d/%d): %s",
                attempt,
                self.max_rewrite_attempts,
                audit.flagged_excerpts,
            )
            feedback = (
                f"O auditor anti-spoiler reprovou o texto anterior pelos trechos: {audit.flagged_excerpts}. "
                f"Motivo: {audit.reasoning}. Reescreva mantendo exatamente os mesmos livros, "
                "mas removendo QUALQUER detalhe de enredo/final e focando apenas em atmosfera, ritmo e estilo."
            )
            structured = self._structure_or_rewrite(
                structured.model_dump_json(ensure_ascii=False),
                feedback=feedback,
            )
            audit = self.judge.audit_text(self._serialize_for_audit(structured), use_llm=True)

        logger.info(
            "Anti-Spoiler Guardrail final verdict: has_spoiler=%s (severity=%s).",
            audit.has_spoiler,
            audit.severity,
        )
        return structured, audit

    def _structure_or_rewrite(
        self, content: str, feedback: Optional[str]
    ) -> RecommendationResponse:
        prompt = (
            f"Converta o rascunho de curadoria abaixo para o schema JSON solicitado, "
            f"preservando rigorosamente os títulos/autores e garantindo 0% de spoilers.\n\n{content}"
        )
        if feedback:
            prompt += f"\n\n<CORRECAO_OBRIGATORIA>\n{feedback}\n</CORRECAO_OBRIGATORIA>"

        resp = _generate_with_retry(self.client, 
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=RECOMMENDER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=RecommendationResponse,
                temperature=0.3,
            ),
        )
        return RecommendationResponse.model_validate_json(resp.text)


if __name__ == "__main__":
    agent = BookMoodAgent()
    recs, audit = agent.recommend_books(
        mood_query="dark academia claustrofóbico, obsessão intelectual, personagens moralmente cinzentos e tensão psicológica",
        liked_books=["The Secret History", "Six of Crows", "The Cruel Prince"],
        disliked_books=["A Court of Thorns and Roses", "It Ends with Us"],
        serendipity=0.06,
        top_k=3,
    )

    print("\n=== RESUMO DA VIBE DO LEITOR ===")
    print(recs.reader_vibe_summary)

    print("\n=== RECOMENDAÇÕES ANTI-SPOILER ===")
    for idx, book in enumerate(recs.recommendations, start=1):
        print(f"\n{idx}. {book.title} — {book.author}")
        print(f"   Vibe Tags: {', '.join(book.atmosphere_tags)}")
        print(f"   Por que combina: {book.why_it_matches}")
        print(f"   Ritmo & Prosa:   {book.pacing_and_style}")
        if book.twin_signal_note:
            print(f"   Sinal de Dados:  {book.twin_signal_note}")

    print("\n=== AUDITORIA DO GUARDRAIL ANTI-SPOILER ===")
    print(json.dumps(audit.model_dump(), indent=2, ensure_ascii=False))
