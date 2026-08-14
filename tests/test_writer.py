"""The truth check.

None of this talks to a model. A fake provider returns whatever a test wants,
which is the only way to assert on the case that matters: what happens when the
model invents something.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from career_engine import writer
from career_engine.config import LLMConfig, Settings
from career_engine.llm import LLMError, build, complete_json
from career_engine.models import JobPosting, Source
from career_engine.resume import Resume
from career_engine.scoring import Score

RESUME_TEXT = """SANSKRITI BANSAL
TECHNICAL SKILLS
Languages: Python, Java, SQL
Cloud: AWS, Docker
WORK EXPERIENCE
Reduced incident investigation time by 90% across 6 enterprise systems
Processed 25000 Slack transcripts every 6 hours using Python and PostgreSQL
"""


class Fake:
    """A provider that returns a canned payload."""

    name = "fake"

    def __init__(self, payload: dict | str) -> None:
        self.payload = payload if isinstance(payload, str) else json.dumps(payload)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.payload


@pytest.fixture
def resume(tmp_path: Path) -> Resume:
    path = tmp_path / "resume.txt"
    path.write_text(RESUME_TEXT)
    return Resume.load("swe", path)


@pytest.fixture
def job() -> JobPosting:
    return JobPosting(
        company="Acme",
        title="Software Engineer, New Grad",
        location="New York, NY",
        description="Requirements: Python, Kubernetes, Go.",
        apply_url="https://boards.example.com/1",
        source=Source.GREENHOUSE,
    )


def score_for(job: JobPosting) -> Score:
    return Score(
        job_id=job.job_id,
        total=80,
        variant="swe",
        coverage=0.5,
        signal=6,
        matched=["python"],
        missing=["kubernetes", "go"],
        missing_preferred=[],
        components={},
    )


def test_an_invented_metric_is_caught(resume):
    check = writer.verify("Cut latency by 47% across 12 services", resume, set())
    assert check.unsupported_numbers == ["12", "47"]
    assert not check.clean


def test_a_real_metric_passes(resume):
    check = writer.verify("Reduced incident investigation time by 90%", resume, set())
    assert check.clean


def test_a_technology_you_never_used_is_caught(resume):
    check = writer.verify("Built the service in Rust on Kubernetes", resume, set())
    assert check.unsupported_skills == ["kubernetes", "rust"]


def test_a_declared_known_skill_is_not_flagged(resume):
    """`known_skills` is the whole point: you know it, the resume just omits it."""
    check = writer.verify("Deployed to Kubernetes", resume, {"kubernetes"})
    assert check.clean


def test_small_numbers_are_not_treated_as_claims(resume):
    """Flagging "3 services" as invented would train you to ignore the warnings."""
    assert writer.verify("Owned 3 services and 5 pipelines", resume, set()).clean


def test_a_rewritten_bullet_may_not_add_a_number(resume, job):
    provider = Fake(
        {
            "summary": "Good fit.",
            "bullets": [
                {
                    "original": "Reduced incident investigation time by 90%",
                    "rewritten": "Reduced incident investigation time by 90% across 40 teams",
                    "reason": "scale",
                }
            ],
        }
    )
    advice = writer.tailor(provider, job, resume, score_for(job), set())
    assert advice.flagged == 1
    assert advice.bullets[0].check.unsupported_numbers == ["40"]


def test_a_faithful_rewrite_is_clean(resume, job):
    provider = Fake(
        {
            "summary": "Good fit.",
            "bullets": [
                {
                    "original": "Reduced incident investigation time by 90% across 6 systems",
                    "rewritten": "Cut incident investigation time 90% over 6 enterprise systems",
                    "reason": "leads with the outcome",
                }
            ],
        }
    )
    advice = writer.tailor(provider, job, resume, score_for(job), set())
    assert advice.flagged == 0


def test_the_prompt_carries_the_deterministic_analysis(resume, job):
    """The model must not re-derive the skill match; it is worse at it than the code."""
    provider = Fake({"summary": "", "bullets": []})
    writer.tailor(provider, job, resume, score_for(job), {"go"})
    prompt = provider.calls[0][1]
    assert "kubernetes" in prompt  # genuinely missing
    assert "go" in prompt  # known but unwritten, listed separately
    assert "python" in prompt  # matched


def test_a_flagged_draft_carries_its_warning_into_the_file(tmp_path, resume, job):
    settings = Settings(artifacts=tmp_path / "artifacts")
    provider = Fake({"subject": "Application", "body": "I scaled the platform to 900 nodes."})
    draft = writer.cover_letter(provider, job, resume, set())
    path = writer.save_draft(settings, job, draft)
    text = path.read_text()
    assert "UNVERIFIED CLAIMS" in text
    assert "900" in text


def test_a_clean_draft_has_no_warning(tmp_path, resume, job):
    settings = Settings(artifacts=tmp_path / "artifacts")
    provider = Fake({"subject": "Application", "body": "I cut investigation time by 90%."})
    draft = writer.cover_letter(provider, job, resume, set())
    assert draft.check.clean
    assert "UNVERIFIED" not in writer.save_draft(settings, job, draft).read_text()


def test_a_referral_names_the_contact_and_the_relationship(resume, job):
    provider = Fake({"subject": "s", "body": "b"})
    writer.referral_message(provider, job, resume, set(), "Priya", "my former manager")
    prompt = provider.calls[0][1]
    assert "Priya" in prompt and "my former manager" in prompt


def test_the_referral_prompt_is_email_style_and_avoids_chat_language(resume, job):
    provider = Fake({"subject": "s", "body": "b"})
    writer.referral_message(provider, job, resume, set(), "Priya", "my former manager")
    prompt = provider.calls[0][1]
    assert "warm, humble, polite, and" in prompt
    assert "email register" in prompt
    assert "resume is already attached" in prompt
    assert "ask to\nchat" in prompt


def test_json_inside_a_code_fence_is_still_read():
    provider = Fake('```json\n{"summary": "ok"}\n```')
    assert complete_json(provider, "s", "p") == {"summary": "ok"}


def test_a_non_json_answer_fails_loudly():
    with pytest.raises(LLMError):
        complete_json(Fake("I cannot help with that."), "s", "p")


def test_provider_is_chosen_by_config():
    assert build(LLMConfig(provider="gemini")).name == "gemini"
    assert build(LLMConfig(provider="anthropic")).name == "anthropic"
    assert build(LLMConfig(provider="openai")).name == "openai"


def test_each_provider_has_a_default_model():
    assert build(LLMConfig(provider="gemini")).model
    assert build(LLMConfig(provider="openai", model="llama-3.3-70b")).model == "llama-3.3-70b"


def test_an_unknown_provider_is_rejected_at_config_load():
    with pytest.raises(ValueError, match="unknown llm.provider"):
        LLMConfig(provider="llama")


def test_a_missing_api_key_says_which_variable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        build(LLMConfig(provider="gemini")).complete("s", "p")


def test_the_key_is_read_from_a_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text('GEMINI_API_KEY="abc123"\n')
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from career_engine.llm import _api_key

    assert _api_key(LLMConfig(provider="gemini")) == "abc123"


def test_artifacts_are_filed_per_company(tmp_path, job):
    settings = Settings(artifacts=tmp_path / "artifacts")
    path = writer.artifact_path(settings, job, "cover")
    assert path.parent.name.startswith("acme-software-engineer")
    assert path.name.startswith("cover-")


def test_the_gemini_default_is_a_floating_alias():
    """Dated model ids get retired; an alias does not."""
    assert "latest" in build(LLMConfig(provider="gemini")).model


def test_a_404_points_at_the_command_that_lists_models(monkeypatch):
    import httpx

    from career_engine import llm

    class Response:
        status_code = 404
        text = '{"error": {"message": "model not found"}}'

    monkeypatch.setattr(httpx, "post", lambda *a, **k: Response())
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    with pytest.raises(llm.LLMError, match="ce models"):
        build(LLMConfig(provider="gemini")).complete("s", "p")


def test_gemini_lists_only_models_that_can_generate(monkeypatch):
    import httpx


    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "models": [
                    {"name": "models/gemini-flash-latest",
                     "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/text-embedding-004",
                     "supportedGenerationMethods": ["embedContent"]},
                ]
            }

    monkeypatch.setattr(httpx, "get", lambda *a, **k: Response())
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert build(LLMConfig(provider="gemini")).models() == ["gemini-flash-latest"]


def test_a_truncated_answer_says_truncated_not_malformed():
    """"expected JSON" points at the wrong problem; the fix is max_tokens."""
    provider = Fake('{"summary": "the candidate has direct experience with')
    with pytest.raises(LLMError, match="max_tokens"):
        complete_json(provider, "s", "p")


def test_an_unbalanced_object_is_also_read_as_truncation():
    provider = Fake('{"a": {"b": 1}, "c": "unfinished')
    with pytest.raises(LLMError, match="max_tokens"):
        complete_json(provider, "s", "p")


def test_gemini_reports_a_cut_off_response(monkeypatch):
    import httpx

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"text": '{"summary": "half a'}]},
                    }
                ]
            }

    monkeypatch.setattr(httpx, "post", lambda *a, **k: Response())
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    with pytest.raises(LLMError, match="cut off"):
        build(LLMConfig(provider="gemini")).complete("s", "p")


def test_gemini_does_not_pay_for_internal_reasoning(monkeypatch):
    """The hard analysis is deterministic; thinking tokens only truncate the answer."""
    import httpx

    sent = {}

    class Response:
        status_code = 200

        @staticmethod
        def json():
            ok = {"finishReason": "STOP", "content": {"parts": [{"text": "{}"}]}}
            return {"candidates": [ok]}

    def capture(url, json=None, headers=None, timeout=None):
        sent.update(json)
        return Response()

    monkeypatch.setattr(httpx, "post", capture)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    build(LLMConfig(provider="gemini")).complete("s", "p")
    assert sent["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 0
