# -*- coding: utf-8 -*-
"""Unit / smoke tests for AlphaLab Scholar MVP (no network, no heavy deps)."""
from __future__ import annotations

import gzip
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scholar  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "snapshot_sample.jsonl"
LINEAGE_FIELDS = [
    "exp_id", "paper_id", "pool", "hypothesis", "formula_sketch", "data_fields",
    "params", "status", "ic_mean", "rank_ic", "icir", "turnover", "oos_used",
    "failure_reason", "created_at",
]


def test_classify_track_priority():
    assert scholar.classify_track("q-fin.ST stat.ML") == "quant"
    assert scholar.classify_track("physics.soc-ph q-fin.ST") == "quant"
    assert scholar.classify_track("physics.soc-ph cs.SI") == "cross_domain"
    assert scholar.classify_track("nlin.CD") == "cross_domain"
    assert scholar.classify_track("cs.SI cs.LG") == "cross_domain"
    assert scholar.classify_track("cs.LG math.PR") == "ml_stat"
    assert scholar.classify_track("math.ST") == "ml_stat"
    assert scholar.classify_track("hep-th math.OC") is None


def test_import_snapshot_jsonl_smoke(tmp_path):
    out = tmp_path / "snapshot.parquet"
    stats = scholar.import_snapshot_file(FIXTURE, out, batch_size=5)
    assert stats["lines_read"] == 16
    assert stats["kept"] == 14
    assert stats["skipped_other"] == 2
    assert stats["malformed"] == 0
    assert stats["tracks"] == {"quant": 8, "cross_domain": 4, "ml_stat": 2}
    assert stats["min_submitted"] == "2026-12-10"
    assert stats["max_submitted"] == "2026-12-18"
    assert out.exists() and stats["output_bytes"] > 0

    df = scholar.read_papers(out)
    assert df.height == 14
    assert df.columns == scholar.PAPER_COLUMNS
    rows = {r["id"]: r for r in df.iter_rows(named=True)}
    # submitted uses earliest version created date, updated uses update_date
    r = rows["2612.90001"]
    assert r["submitted"].strftime("%Y-%m-%d") == "2026-12-10"
    assert r["updated"].strftime("%Y-%m-%d") == "2026-12-15"
    assert r["primary_cat"] == "q-fin.ST"
    assert r["track"] == "quant"
    assert r["source"] == "kaggle_snapshot"
    assert r["doi"] == "10.1016/j.jempfin.2026.90001"
    assert "Wei Zhang" in r["authors"]
    assert "hep-th" not in " ".join(rows.keys())


def test_import_snapshot_gz_and_zip_and_batches(tmp_path):
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    gz_path = tmp_path / "snap.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    s1 = scholar.import_snapshot_file(gz_path, tmp_path / "a.parquet", batch_size=3)
    assert s1["kept"] == 14 and s1["tracks"]["quant"] == 8

    zip_path = tmp_path / "snap.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("arxiv-metadata-oai-snapshot.json", "\n".join(lines) + "\n")
    s2 = scholar.import_snapshot_file(zip_path, tmp_path / "b.parquet", batch_size=4)
    assert s2["kept"] == 14 and s2["member"] == "arxiv-metadata-oai-snapshot.json"
    assert scholar.read_papers(tmp_path / "a.parquet").height == 14
    assert scholar.read_papers(tmp_path / "b.parquet").height == 14


def test_import_snapshot_keep_other_limit_and_malformed(tmp_path):
    bad = tmp_path / "bad.jsonl"
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    bad.write_text("\n".join(lines[:3] + ["{not json", "{}", '{"id":"x"}'] + lines[3:]) + "\n", encoding="utf-8")
    stats = scholar.import_snapshot_file(bad, tmp_path / "o.parquet", keep_other=True)
    assert stats["malformed"] == 1 and stats["empty_ids"] == 1
    assert stats["kept"] == 17  # 14 in-track + 2 other + id=x (missing fields)
    assert stats["tracks"].get("other") == 3  # hep-th, math.OC, id=x
    s_lim = scholar.import_snapshot_file(FIXTURE, tmp_path / "lim.parquet", limit=5)
    assert s_lim["lines_read"] == 5 and s_lim["kept"] <= 5


def test_dedupe_prefers_sync_then_latest(tmp_path):
    rows = [
        {"id": "2612.90001", "title": "snapshot old", "abstract": "", "authors": "", "categories": "q-fin.ST",
         "primary_cat": "q-fin.ST", "submitted": scholar.parse_date_any("2026-12-01"),
         "updated": scholar.parse_date_any("2026-12-10"), "doi": "", "journal_ref": "", "track": "quant",
         "source": "kaggle_snapshot"},
        {"id": "2612.90001", "title": "sync new", "abstract": "", "authors": "", "categories": "q-fin.ST",
         "primary_cat": "q-fin.ST", "submitted": scholar.parse_date_any("2026-12-01"),
         "updated": scholar.parse_date_any("2026-12-09"), "doi": "", "journal_ref": "", "track": "quant",
         "source": "arxiv_sync"},
    ]
    import polars as pl
    df = scholar.normalize_papers(pl.from_dicts(rows))
    merged = scholar.save_papers(df, tmp_path / "papers.parquet")
    assert merged.height == 1
    assert merged.to_dicts()[0]["title"] == "sync new"
    assert merged.to_dicts()[0]["source"] == "arxiv_sync"


def test_score_paper_pools_and_explainability():
    rows = [json.loads(l) for l in FIXTURE.read_text(encoding="utf-8").splitlines() if l.strip()]
    papers = [scholar.parse_snapshot_record(r) for r in rows]
    by_id = {p["id"]: p for p in papers if p["track"]}
    res_90001 = scholar.score_paper(by_id["2612.90001"])
    assert res_90001["pool"] == "reproduce"
    assert any("fin" in r or "金融" in r for r in res_90001["reasons"])
    assert 0 < res_90001["score"] <= 100
    res_90011 = scholar.score_paper(by_id["2612.90011"])
    assert res_90011["pool"] == "transfer"
    assert any("网络" in r or "network" in r.lower() for r in res_90011["reasons"])
    res_90008 = scholar.score_paper(by_id["2612.90008"])
    assert res_90008["pool"] == "evolve"
    # non-q-fin finance empirical paper still routes to reproduce
    p = dict(by_id["2612.90001"])
    p.update({"id": "9999.00001", "categories": "cs.LG", "primary_cat": "cs.LG", "track": "ml_stat",
              "title": "Cross-Sectional Stock Returns and Factor Portfolio Alpha",
              "abstract": "asset pricing anomaly expected returns portfolio factor"})
    res = scholar.score_paper(p)
    assert res["pool"] == "reproduce"


def test_select_balanced_guarantees_pool_floor():
    ranked = ([{"id": f"r{i}", "pool": "reproduce", "score": 90 - i} for i in range(30)]
              + [{"id": f"t{i}", "pool": "transfer", "score": 50 - i} for i in range(5)]
              + [{"id": f"e{i}", "pool": "evolve", "score": 40 - i} for i in range(5)])
    sel = scholar.select_balanced(ranked, top_n=20, min_per_pool=4)
    assert len(sel) == 20
    counts = {p: sum(1 for r in sel if r["pool"] == p) for p in scholar.POOLS}
    assert counts["transfer"] == 4 and counts["evolve"] == 4 and counts["reproduce"] == 12


def test_search_duckdb_and_polars_fallback(tmp_path):
    out = tmp_path / "papers.parquet"
    scholar.import_snapshot_file(FIXTURE, out)
    files = [out]
    duck, backend, _ = scholar.run_search(files, ["network"], None, None, None, None, 10)
    assert backend == "duckdb"
    assert {r["id"] for r in duck} == {"2612.90011", "2612.90013", "2612.90004"}
    assert "network" in {r["id"]: r for r in duck}["2612.90011"]["title"].lower()
    duck2, _, _ = scholar.run_search(files, ["avalanche"], "cross_domain", None, "2026-12-01", "2026-12-31", 10)
    assert {r["id"] for r in duck2} == {"2612.90012"}
    duck3, _, _ = scholar.run_search(files, [], None, "q-fin.*", None, None, 50)
    assert len(duck3) == 8
    pol = scholar.search_polars(files, ["network"], None, None, None, None, 10)
    assert [r["id"] for r in pol] == [r["id"] for r in duck]
    pol2 = scholar.search_polars(files, ["avalanche"], "cross_domain", None, "2026-12-01", "2026-12-31", 10)
    assert {r["id"] for r in pol2} == {r["id"] for r in duck2}


def test_end_to_end_digest_and_lineage(tmp_path):
    home = tmp_path / "scholar"
    papers = home / "parquet" / "papers.parquet"
    stats = scholar.import_snapshot_file(FIXTURE, papers)
    assert stats["kept"] == 14
    summary = scholar.build_digest(home, date_str="2026-12-22", verbose=False)
    assert summary["papers"] == 14
    assert 3 <= len(summary["ideas"]) <= 5
    digest = Path(summary["digest_path"]).read_text(encoding="utf-8")
    assert "2026-12-22" in digest and "reproduce" in digest and "transfer" in digest
    assert "close_adj" in digest
    cards = [json.loads(l) for l in Path(summary["cards_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 14 >= len(cards) >= 4
    for c in cards:
        for k in ("paper_id", "title", "track", "pool", "score", "reasons", "url"):
            assert k in c
        assert c["url"].startswith("https://arxiv.org/abs/")
    exps = [json.loads(l) for l in Path(summary["experiments_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(exps) == len(summary["ideas"])
    for e in exps:
        for k in LINEAGE_FIELDS:
            assert k in e
        assert e["status"] == "proposed" and e["oos_used"] is False and e["failure_reason"] is None
        assert isinstance(e["data_fields"], list) and set(e["data_fields"]) <= set(scholar.FIELD_WHITELIST)
        assert 0 < len(e["formula_sketch"]) and isinstance(e["params"], dict)
    # idempotent re-run does not duplicate lineage
    scholar.build_digest(home, date_str="2026-12-22", verbose=False)
    exps2 = [json.loads(l) for l in Path(summary["experiments_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(exps2) == len(exps)
    # stats CLI JSON path writes valid output
    assert scholar.main(["--home", str(home), "stats", "--save"]) == 0
    st = json.loads((home / "index" / "stats_latest.json").read_text(encoding="utf-8"))
    assert st["total"] == 14 and st["parquet_bytes"] > 0


def test_parse_arxiv_feed_fixture():
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>2</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2612.12345v2</id>
    <updated>2026-12-18T10:00:00Z</updated>
    <published>2026-12-17T09:00:00Z</published>
    <title>A  Multi-line
      Title on Factor Timing</title>
    <summary>  We study portfolio timing.
    </summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
    <arxiv:primary_category term="q-fin.PM"/>
    <category term="q-fin.PM"/><category term="stat.ML"/>
    <arxiv:doi>10.1000/xyz</arxiv:doi>
    <arxiv:journal_ref>Some Journal</arxiv:journal_ref>
  </entry>
</feed>"""
    entries, total = scholar.parse_arxiv_feed(xml)
    assert total == 2 and len(entries) == 1
    e = entries[0]
    assert e["id"] == "2612.12345"
    assert e["title"] == "A Multi-line Title on Factor Timing"
    assert e["authors"] == "Jane Doe; John Roe"
    assert e["categories"] == "q-fin.PM stat.ML"
    assert e["primary_cat"] == "q-fin.PM"
    assert e["track"] == "quant"
    assert e["source"] == "arxiv_sync"
    assert e["doi"] == "10.1000/xyz" and e["journal_ref"] == "Some Journal"
    assert e["submitted"].strftime("%Y-%m-%d") == "2026-12-17"
