"""Skill vocabulary shared by resumes and job descriptions.

Both sides of the match are reduced to the same canonical names, because a
posting saying "PyTorch" and a resume saying "pytorch" are the same fact, and
"k8s" and "Kubernetes" are the same fact too. Without a shared vocabulary any
overlap number is just string-matching luck.

The list is deliberately finite and hand-written. Extracting arbitrary noun
phrases produces impressive-looking noise - "cross-functional collaboration"
is not a skill an ATS scores you on - so only concrete, checkable technologies
and named competencies are in here.
"""

from __future__ import annotations

import re

# Family -> {canonical skill: alias pattern}. The family is used to report gaps
# at a useful granularity: "you are missing 3 of the 5 orchestration tools" is
# actionable, "you are missing Nomad" is not.
TAXONOMY: dict[str, dict[str, str]] = {
    "language": {
        "python": r"python",
        "java": r"java(?!script)",
        "c++": r"c\+\+|cpp\b",
        "c": r"\bc\b(?!\+|#|ss)",
        "c#": r"c#|\.net\b|dotnet",
        "go": r"\bgo(?:lang)?\b",
        "rust": r"\brust\b",
        "javascript": r"javascript|\bjs\b|es6",
        "typescript": r"typescript|\bts\b",
        "sql": r"\bsql\b",
        "scala": r"\bscala\b",
        "kotlin": r"kotlin",
        "swift": r"\bswift\b",
        "ruby": r"\bruby\b",
        "r": r"(?<![a-z])r(?![a-z])(?=\s*(?:,|\)|/|$|programming))",
        "matlab": r"matlab",
        "bash": r"\bbash\b|shell\s+script",
    },
    "ml": {
        "machine learning": r"machine\s+learning|\bml\b",
        "deep learning": r"deep\s+learning|neural\s+network",
        "pytorch": r"pytorch|torch\b",
        "tensorflow": r"tensorflow|\btf\b",
        "jax": r"\bjax\b",
        "scikit-learn": r"scikit[- ]?learn|sklearn",
        "keras": r"keras",
        "xgboost": r"xgboost|lightgbm|catboost|gradient\s+boost",
        "nlp": r"\bnlp\b|natural\s+language",
        "computer vision": r"computer\s+vision|\bcv\b|image\s+recognition|opencv",
        "transformers": r"transformer|\bbert\b|\bgpt\b|attention\s+mechanism",
        "llm": r"\bllms?\b|large\s+language\s+model|foundation\s+model",
        "rag": r"\brag\b|retrieval[- ]augmented",
        "fine-tuning": r"fine[- ]?tun\w+|\blora\b|peft|instruction\s+tuning",
        "prompt engineering": r"prompt\s+engineering|prompting",
        "recommender systems": (
            r"recommend\w*\s+system|ranking\s+model|personalisation|personalization"
        ),
        "reinforcement learning": r"reinforcement\s+learning|\brl\b|\brlhf\b",
        "speech": r"speech\s+(recognition|processing)|\basr\b|text[- ]to[- ]speech",
        "model evaluation": r"model\s+evaluation|offline\s+evaluation|a/b\s+test|ab\s+testing",
        "mlops": r"\bmlops\b|model\s+(serving|deployment|registry)|feature\s+store",
        "embeddings": r"embedding|vector\s+(database|search|store)|pgvector|\bfaiss\b|pinecone",
        "inference optimization": r"inference\s+optimi\w+|quantiz\w+|distill\w+|\bonnx\b|tensorrt",
        "statistics": r"statistic\w*|probability|hypothesis\s+test|bayesian",
        "huggingface": r"hugging\s*face",
    },
    "data": {
        "pandas": r"pandas",
        "numpy": r"numpy",
        "spark": r"spark|pyspark",
        "airflow": r"airflow|dagster|prefect|luigi",
        "dbt": r"\bdbt\b",
        "kafka": r"kafka|pulsar|kinesis",
        "etl": r"\betl\b|\belt\b|data\s+pipeline|ingestion\s+pipeline",
        "data warehouse": r"snowflake|redshift|bigquery|databricks|data\s+warehouse",
        "data modeling": r"data\s+model\w*|dimensional\s+model|star\s+schema",
        "visualization": r"tableau|power\s?bi|looker|matplotlib|seaborn|plotly|dashboard",
    },
    "backend": {
        "rest api": r"rest(ful)?\s+api|\brest\b|\bapi\s+design",
        "graphql": r"graphql",
        "grpc": r"\bgrpc\b|protobuf",
        "microservices": r"microservice",
        "distributed systems": r"distributed\s+system|consensus|sharding|replication",
        "concurrency": r"concurren\w+|multithread\w+|parallel\w+|async\w*",
        "flask": r"flask",
        "fastapi": r"fastapi",
        "django": r"django",
        "spring": r"spring\s?boot|\bspring\b",
        "node": r"node\.?js|express\.?js",
        "asp.net": r"asp\.?net",
        "rails": r"ruby\s+on\s+rails|\brails\b",
        "system design": r"system\s+design|architect\w+\s+design|scalab\w+\s+system",
        "low latency": r"low[- ]latency|high[- ]throughput|real[- ]time\s+system",
    },
    "frontend": {
        "react": r"react(?:\.js)?\b",
        "next.js": r"next\.?js",
        "vue": r"vue(?:\.js)?\b|angular",
        "html/css": r"\bhtml\b|\bcss\b|tailwind",
    },
    "database": {
        "postgresql": r"postgres\w*|\bpsql\b",
        "mysql": r"mysql|mariadb",
        "sql server": r"sql\s+server|t[- ]sql",
        "nosql": r"nosql|mongodb|cassandra|dynamodb",
        "redis": r"redis|memcached",
        "query optimization": r"quer\w+\s+optimi\w+|index\w*\s+strateg\w+|query\s+tuning",
    },
    "cloud": {
        "aws": r"\baws\b|amazon\s+web\s+services|\bs3\b|lambda|\bec2\b|bedrock|sagemaker",
        "gcp": r"\bgcp\b|google\s+cloud|vertex\s+ai",
        "azure": r"\bazure\b",
        "docker": r"docker|container\w*",
        "kubernetes": r"kubernetes|\bk8s\b|\beks\b|\bgke\b",
        "terraform": r"terraform|cloudformation|\bpulumi\b|infrastructure\s+as\s+code",
        "ci/cd": r"ci/?cd|continuous\s+(integration|delivery|deployment)|jenkins|github\s+actions",
        "observability": (
            r"observabilit\w+|monitoring|grafana|prometheus|datadog|kibana|opentelemetry"
        ),
        "linux": r"\blinux\b|\bunix\b",
    },
    "practice": {
        "algorithms": r"algorithm\w*|data\s+structure",
        "testing": r"unit\s+test\w*|integration\s+test\w*|test\s+coverage|\btdd\b|pytest",
        "code review": r"code\s+review|pull\s+request",
        "git": r"\bgit\b|version\s+control",
        "agile": r"\bagile\b|\bscrum\b|kanban",
        "oop": r"object[- ]oriented|\boop\b",
        "security": r"\bsecurity\b|authentication|authoriz\w+|\boauth\b|encryption",
    },
    "quant": {
        "time series": r"time[- ]series|forecasting|\barima\b",
        "derivatives": r"derivative\w*|option\w*\s+pricing|black[- ]scholes|fixed\s+income",
        "market data": r"market\s+data|order\s+book|\btick\s+data\b|market\s+microstructure",
        "trading": (
            r"trading\s+strateg\w+|alpha\s+(signal|research)|backtest\w*|portfolio\s+optimi\w+"
        ),
        "risk": r"risk\s+(model|management|analytics)|\bvar\b|monte\s+carlo",
    },
}

# canonical skill -> compiled pattern
PATTERNS: dict[str, re.Pattern[str]] = {
    # MULTILINE so a pattern anchored with `$` (the single-letter languages,
    # which need one) matches at a line end, not only at the end of the
    # document. "Kotlin, R" as the last item of a skills row is the case.
    skill: re.compile(pattern, re.I | re.M)
    for family in TAXONOMY.values()
    for skill, pattern in family.items()
}

FAMILY_OF: dict[str, str] = {
    skill: family for family, skills in TAXONOMY.items() for skill in skills
}

ALL_SKILLS: frozenset[str] = frozenset(PATTERNS)


def extract(text: str) -> set[str]:
    """Every canonical skill named in a block of text."""
    if not text:
        return set()
    return {skill for skill, pattern in PATTERNS.items() if pattern.search(text)}


def canonicalise(name: str) -> str:
    """The canonical name for something a human typed, or "" if unrecognised.

    Used for hand-written config: "K8s", "Golang" and "kubernetes " must all
    resolve, but a phrase matching nothing has to be reported rather than
    quietly accepted.
    """
    text = (name or "").strip()
    if not text:
        return ""
    if text.lower() in ALL_SKILLS:
        return text.lower()
    matches = extract(text)
    return sorted(matches)[0] if len(matches) == 1 else ""


def find_evidence(text: str, skill: str, window: int = 120) -> str:
    """The fragment of text that named a skill, for the audit trail."""
    pattern = PATTERNS.get(skill)
    if pattern is None:
        return ""
    match = pattern.search(text or "")
    if not match:
        return ""
    start = max(0, match.start() - window // 2)
    return re.sub(r"\s+", " ", text[start : match.end() + window // 2]).strip()
