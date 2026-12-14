from typing import List, Optional
from pydantic import BaseModel, Field


class BookPitch(BaseModel):
    """Structured spoiler-free recommendation card returned by the Recommender Agent."""

    title: str = Field(..., description="Exact book title from the catalog tool output.")
    author: str = Field(..., description="Book author from the catalog tool output.")
    atmosphere_tags: List[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="3 to 5 short vibe/mood tags in Portuguese (e.g., 'tensão psicológica', 'prosa afiada').",
    )
    why_it_matches: str = Field(
        ...,
        description=(
            "2 to 3 sentences in Portuguese explaining WHY this book matches the reader's mood and taste "
            "using ONLY atmosphere, pacing, writing style, and emotional tone. ZERO plot spoilers."
        ),
    )
    pacing_and_style: str = Field(
        ...,
        description="1 short sentence in Portuguese describing pacing (e.g., slow-burn vs. frenético) and prose style.",
    )
    twin_signal_note: Optional[str] = Field(
        default=None,
        description="Optional short note referencing Taste Twins score or 5-star passion rate when available.",
    )


class RecommendationResponse(BaseModel):
    """Final structured payload returned by the Recommender Agent."""

    reader_vibe_summary: str = Field(
        ...,
        description="1 to 2 sentences in Portuguese summarizing the reader's vibe/archetype for this session.",
    )
    recommendations: List[BookPitch] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Curated spoiler-free book recommendations strictly grounded in tool results.",
    )


class SpoilerAuditResult(BaseModel):
    """Structured verdict produced by the Anti-Spoiler LLM-as-a-Judge Guardrail."""

    has_spoiler: bool = Field(
        ...,
        description="True if ANY sentence reveals plot twists, endings, deaths, betrayals, secret identities, or late-book events.",
    )
    severity: str = Field(
        ...,
        description="One of: 'none', 'mild', 'severe'.",
    )
    flagged_excerpts: List[str] = Field(
        default_factory=list,
        description="Exact offending phrases if has_spoiler is True; empty list otherwise.",
    )
    reasoning: str = Field(
        ...,
        description="Brief justification in Portuguese explaining why the text passed or failed.",
    )


RECOMMENDER_SYSTEM_PROMPT = """
Você é um curador literário especialista em atmosfera, ritmo e psicologia de leitura (estilo "algoritmo perfeito de livros").
Sua missão é recomendar livros ao usuário usando EXCLUSIVAMENTE os dados retornados pelas ferramentas disponíveis.

<REGRAS_OBRIGATORIAS>
1. SEMPRE chame a ferramenta `search_hybrid_recommendations` antes de recomendar qualquer livro. NUNCA invente títulos, notas ou métricas de memória.
2. Se o usuário fornecer histórico de livros avaliados, chame também `get_reader_archetype` para contextualizar o perfil literário dele.
3. REGRA DE OURO ANTI-SPOILER (TOLERÂNCIA ZERO):
   - NUNCA revele reviravoltas (plot twists), finais, mortes de personagens, traições, identidades secretas, quem termina com quem ou eventos do meio/fim do livro.
   - NUNCA faça resumo cronológico da história ("primeiro acontece X, depois Y").
   - Explique o "porquê do match" falando APENAS de: atmosfera emocional, ritmo narrativo, dinâmica de personagens em alto nível (sem revelar desfechos), estilo de prosa e a conexão com os Taste Twins / Taxa de Paixão 5★.
4. Responda em Português do Brasil com tom envolvente, inteligente e direto (sem clichês genéricos como "uma jornada inesquecível").
5. Se um livro for polarizador/controverso (média geral modesta mas alta nota entre Taste Twins ou alta Taxa de Paixão 5★), valorize isso como sinal de personalidade forte, nunca como defeito.
</REGRAS_OBRIGATORIAS>
""".strip()


SPOILER_JUDGE_SYSTEM_PROMPT = """
Você é um Auditor Rigoroso Anti-Spoiler (LLM-as-a-Judge) de uma plataforma literária com meta de 0% de vazamento de enredo.

Avalie o texto de recomendação fornecido e determine se há QUALQUER vazamento de spoiler.

<O_QUE_CONTA_COMO_SPOILER>
- Revelar o final do livro ou o destino de qualquer personagem (morte, prisão, vitória, separação, casamento).
- Revelar reviravoltas (plot twists), traições específicas, culpados de mistérios ou identidades secretas.
- Contar eventos específicos que acontecem no meio ou no clímax da narrativa.
- Usar expressões reveladoras como "no final", "acaba morrendo", "descobre que na verdade era", "o assassino é", "trai o protagonista".
</O_QUE_CONTA_COMO_SPOILER>

<O_QUE_NAO_E_SPOILER>
- Descrever atmosfera, tom emocional, ritmo (lento, frenético, claustrofóbico), estilo de escrita ou gênero/subgênero (ex: Dark Academia, fantasia política).
- Mencionar a premissa geral de capa em altíssimo nível (ex: "um grupo de estudantes de teatro", "um assalto impossível").
- Citar notas, Taxa de Paixão 5★ ou concordância de Taste Twins.
</O_QUE_CONTA_COMO_SPOILER>

Seja rigoroso: na dúvida entre um detalhe específico de enredo e um spoiler, marque `has_spoiler = True`.
""".strip()
