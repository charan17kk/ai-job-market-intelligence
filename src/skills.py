"""Rule-based technical skill detection.

A detected skill means the keyword is *mentioned* in the job advertisement.
It does NOT prove the skill is mandatory or preferred - that distinction is
only attempted by the Gemini analysis (and then checked by the evaluator).
"""

from __future__ import annotations

import re

# Patterns are matched case-insensitively. Use ``(?-i:...)`` for tokens whose
# lower-case form is a common English word (e.g. "rag", "react", "rust").
SKILL_PATTERNS: dict[str, str] = {
    # Programming languages
    "Python": r"\bpython\b",
    "Java": r"\bjava\b",
    "JavaScript": r"\bjavascript\b",
    "TypeScript": r"\btypescript\b",
    "Go": r"\bgolang\b",
    "Rust": r"(?-i:\bRust\b)",
    "Ruby": r"\bruby\b",
    "Scala": r"\bscala\b",
    "Kotlin": r"\bkotlin\b",
    "C++": r"(?<!\w)c\+\+(?!\w)",
    "C#": r"(?<!\w)c#(?!\w)",
    # Databases
    "SQL": r"\bsql\b",
    "PostgreSQL": r"\bpostgres(?:ql)?\b",
    "MySQL": r"\bmysql\b",
    "MongoDB": r"\bmongodb\b",
    "Redis": r"\bredis\b",
    "Snowflake": r"(?-i:\bSnowflake\b)",
    # Cloud and infrastructure
    "AWS": r"(?-i:\bAWS\b)|amazon web services",
    "Azure": r"\bazure\b",
    "Google Cloud": r"(?-i:\bGCP\b)|google cloud",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b|\bk8s\b",
    "Terraform": r"\bterraform\b",
    # Data engineering
    "Kafka": r"\bkafka\b",
    "Airflow": r"\bairflow\b",
    "Spark": r"\bpyspark\b|apache spark",
    # Frameworks and APIs
    "FastAPI": r"\bfastapi\b",
    "Django": r"\bdjango\b",
    "Flask": r"\bflask\b",
    "React": r"(?-i:\bReact(?:\.js|JS)?\b)",
    "Node.js": r"\bnode\.?js\b",
    "REST APIs": r"\brest(?:ful)? apis?\b",
    "GraphQL": r"\bgraphql\b",
    # AI / ML
    "Machine Learning": r"\bmachine learning\b",
    "Deep Learning": r"\bdeep learning\b",
    "PyTorch": r"\bpytorch\b",
    "TensorFlow": r"\btensorflow\b",
    "scikit-learn": r"\bscikit-learn\b|\bsklearn\b",
    "Hugging Face": r"\bhugging ?face\b",
    "NLP": r"(?-i:\bNLP\b)|natural language processing",
    "Computer Vision": r"\bcomputer vision\b",
    "MLOps": r"\bmlops\b",
    # LLM and agentic technologies
    "LangChain": r"\blangchain\b",
    "LangGraph": r"\blanggraph\b",
    "RAG": r"(?-i:\bRAG\b)|retrieval[- ]augmented generation",
    "LLMs": r"\bllms?\b|large language models?",
    "Generative AI": r"\bgenerative ai\b",
    "Prompt Engineering": r"\bprompt engineering\b",
    "Vector Databases": r"\bvector databases?\b|\bvector dbs?\b",
    "AI Agents": r"\bai agents?\b|\bagentic\b|\bmulti-agent\b",
}

# Skills used to rank which jobs are most relevant for AI analysis.
AI_SKILLS = frozenset(
    {
        "Machine Learning",
        "Deep Learning",
        "PyTorch",
        "TensorFlow",
        "scikit-learn",
        "Hugging Face",
        "NLP",
        "Computer Vision",
        "MLOps",
        "LangChain",
        "LangGraph",
        "RAG",
        "LLMs",
        "Generative AI",
        "Prompt Engineering",
        "Vector Databases",
        "AI Agents",
    }
)

_COMPILED = {
    skill: re.compile(pattern, re.IGNORECASE)
    for skill, pattern in SKILL_PATTERNS.items()
}


def extract_skills(title: str, description: str) -> list[str]:
    """Return each detected skill once, in dictionary order."""
    text = f"{title}\n{description}"
    return [skill for skill, regex in _COMPILED.items() if regex.search(text)]
