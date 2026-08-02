from datetime import date

from career_engine import db
from career_engine.models import JobPosting, Source, canonical_url


def posting(**kw) -> JobPosting:
    base = dict(
        company="Acme",
        title="Software Engineer, New Grad",
        location="New York, NY",
        description="Build things.",
        apply_url="https://acme.com/jobs/123",
        source=Source.GREENHOUSE,
        posted_at=date(2026, 7, 1),
    )
    base.update(kw)
    return JobPosting(**base)


def test_canonical_url_strips_tracking_but_keeps_identifiers():
    a = canonical_url("https://www.Acme.com/jobs/search/?gh_jid=99&utm_source=li&ref=x")
    b = canonical_url("https://acme.com/jobs/search?gh_jid=99")
    assert a == b
    assert "gh_jid=99" in a


def test_same_posting_two_referrals_is_one_job_id():
    a = posting(apply_url="https://acme.com/jobs/123?utm_campaign=x")
    b = posting(apply_url="https://acme.com/jobs/123/")
    assert a.job_id == b.job_id


def test_fuzzy_key_ignores_punctuation_and_case():
    a = posting(title="Software Engineer, New Grad")
    b = posting(title="software engineer new grad", apply_url="https://other.com/j/9")
    assert a.fuzzy_key == b.fuzzy_key


def test_age_days():
    assert posting(posted_at=date.today()).age_days == 0
    assert posting(posted_at=None).age_days is None


def test_upsert_dedups_on_url_and_fuzzy_key(tmp_path):
    path = tmp_path / "t.db"
    db.init(path)
    with db.connect(path) as conn:
        seen, new = db.upsert_jobs(conn, [posting()])
        assert (seen, new) == (1, 1)

        # same URL with tracking noise -> not new
        _, new = db.upsert_jobs(conn, [posting(apply_url="https://acme.com/jobs/123?utm_source=x")])
        assert new == 0

        # different URL, same company+title+location -> collapsed by fuzzy key
        _, new = db.upsert_jobs(conn, [posting(apply_url="https://boards.other.com/acme/9")])
        assert new == 0

        # genuinely different role -> inserted
        _, new = db.upsert_jobs(
            conn,
            [posting(title="Machine Learning Engineer", apply_url="https://acme.com/jobs/456")],
        )
        assert new == 1
        assert conn.execute("SELECT COUNT(*) c FROM jobs").fetchone()["c"] == 2


def test_round_trip_through_db(tmp_path):
    path = tmp_path / "t.db"
    db.init(path)
    original = posting()
    with db.connect(path) as conn:
        db.upsert_jobs(conn, [original])
        row = conn.execute("SELECT * FROM jobs").fetchone()
    restored = db.row_to_posting(row)
    assert restored.company == original.company
    assert restored.apply_url == original.apply_url
    assert restored.posted_at == original.posted_at
    assert restored.job_id == original.job_id
