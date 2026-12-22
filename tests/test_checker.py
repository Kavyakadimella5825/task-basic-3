import json

import pytest

from plagcheck import Checker, Cutoffs, load_folder
from plagcheck.checker import Report
from plagcheck.cli import main
from plagcheck.measures import containment, cosine, edit_ratio, shingles, tfidf_vectors
from plagcheck.output import write_csv, write_html, write_json
from plagcheck.text import fold, sentences, tokens

ESSAY = (
    "Glaciers shape valleys slowly over thousands of years. As they move, they grind rock "
    "into fine sediment and carve deep U-shaped hollows. Melting ice later leaves lakes behind."
)
OTHER = (
    "The orchestra tuned its instruments before the concert began. Violins, cellos and flutes "
    "filled the hall with a warm sound while the audience settled into their seats."
)


# ------------------------------------------------------------------ text
def test_fold_removes_accents_case_and_apostrophes():
    assert fold("Don\u2019t STOP, café!") == "dont stop, cafe!"


def test_tokens_and_stopwords():
    assert tokens("The cats are running") == ["the", "cats", "are", "running"]
    assert tokens("The cats are running", drop_stopwords=True) == ["cats", "running"]


def test_sentences_split_on_punctuation_and_blank_lines():
    assert sentences("One. Two!\n\nThree?") == ["One.", "Two!", "Three?"]


# ------------------------------------------------------------------ measures
def test_shingles_and_containment():
    assert shingles(["a", "b", "c", "d"], 3) == {"a b c", "b c d"}
    assert shingles(["a", "b"], 3) == {"a b"}
    assert shingles([], 3) == set()
    assert containment({"x", "y"}, {"x", "z"}) == pytest.approx(0.5)
    assert containment(set(), {"x"}) == 0.0


def test_cosine_identical_and_disjoint():
    vectors = tfidf_vectors([["alpha", "beta"], ["alpha", "beta"], ["gamma", "delta"]])
    assert cosine(vectors[0], vectors[1]) == pytest.approx(1.0)
    assert cosine(vectors[0], vectors[2]) == pytest.approx(0.0)


def test_edit_ratio_bounds():
    assert edit_ratio(["a", "b"], ["a", "b"]) == 1.0
    assert edit_ratio(["a"], ["z"]) == 0.0
    assert edit_ratio([], ["a"]) == 0.0


# ------------------------------------------------------------------ cutoffs
def test_cutoff_verdicts():
    c = Cutoffs(0.2, 0.4, 0.7)
    assert [c.verdict(s) for s in (0.1, 0.2, 0.4, 0.7)] == ["NONE", "LOW", "MEDIUM", "HIGH"]


def test_cutoffs_must_be_ordered():
    with pytest.raises(ValueError):
        Cutoffs(0.5, 0.4, 0.7)


# ------------------------------------------------------------------ comparison
def test_identical_documents_are_high():
    report = Checker().compare({"a.txt": ESSAY, "b.txt": ESSAY})
    assert report.results[0].verdict == "HIGH"
    assert report.results[0].score == pytest.approx(1.0)


def test_unrelated_documents_are_none():
    report = Checker().compare({"a.txt": ESSAY, "b.txt": OTHER})
    assert report.results[0].verdict == "NONE"
    assert report.results[0].matches == []


def test_copied_paragraph_inside_longer_text_is_caught():
    longer = OTHER + " " + ESSAY + " " + OTHER
    report = Checker().compare({"essay.txt": ESSAY, "long.txt": longer})
    result = report.results[0]
    assert result.containment == pytest.approx(1.0)
    assert result.verdict == "HIGH"


def test_disguised_copy_still_matches():
    disguised = ESSAY.upper().replace(".", "!!!").replace(" ", "   ")
    report = Checker().compare({"a.txt": ESSAY, "b.txt": disguised})
    assert report.results[0].verdict == "HIGH"


def test_sentence_evidence_points_at_copied_sentence():
    copied = ESSAY.split(". ")[0] + ". " + OTHER
    report = Checker().compare({"a.txt": ESSAY, "b.txt": copied})
    result = report.results[0]
    assert result.verdict != "NONE"
    assert any("Glaciers shape valleys" in m.sentence for m in result.matches)
    assert 0.0 < result.coverage <= 1.0


def test_empty_document_is_skipped():
    report = Checker().compare({"a.txt": ESSAY, "b.txt": OTHER, "empty.txt": "  ...  "})
    assert "empty.txt" in report.skipped
    assert len(report.results) == 1


def test_stopwords_only_document_is_skipped_when_dropping_stopwords():
    report = Checker(drop_stopwords=True).compare(
        {"a.txt": ESSAY, "b.txt": "the of and", "c.txt": OTHER}
    )
    assert "b.txt" in report.skipped


def test_target_compares_only_that_file():
    docs = {"a.txt": ESSAY, "b.txt": OTHER, "c.txt": ESSAY}
    report = Checker().compare(docs, target="a.txt")
    assert len(report.results) == 2
    assert all("a.txt" in (r.first, r.second) for r in report.results)


def test_at_least_filters_by_verdict():
    docs = {"a.txt": ESSAY, "b.txt": ESSAY, "c.txt": OTHER}
    report = Checker().compare(docs)
    assert len(report.at_least("HIGH")) == 1
    assert len(report.at_least("LOW")) == 1
    with pytest.raises(ValueError):
        report.at_least("EXTREME")


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        Checker().compare({"a.txt": ESSAY})  # only one document
    with pytest.raises(ValueError):
        Checker().compare({"a.txt": ESSAY, "b.txt": OTHER}, target="missing.txt")
    with pytest.raises(ValueError):
        Checker(n=0)
    with pytest.raises(ValueError):
        Checker(sentence_cutoff=1.5)


# ------------------------------------------------------------------ files and outputs
def test_load_folder_and_errors(tmp_path):
    (tmp_path / "one.txt").write_text(ESSAY, encoding="utf-8")
    (tmp_path / "skip.pdf").write_text("nope")
    assert list(load_folder(tmp_path)) == ["one.txt"]
    with pytest.raises(FileNotFoundError):
        load_folder(tmp_path / "missing")
    with pytest.raises(ValueError):
        load_folder(tmp_path, extensions=(".xyz",))


def test_reports_are_written(tmp_path):
    report = Checker().compare({"a.txt": ESSAY, "b.txt": ESSAY})
    write_csv(report, tmp_path / "s.csv")
    write_json(report, tmp_path / "d.json")
    write_html(report, tmp_path / "r.html")
    assert "a.txt" in (tmp_path / "s.csv").read_text()
    assert json.loads((tmp_path / "d.json").read_text())["results"][0]["verdict"] == "HIGH"
    assert "<h1>Similarity report</h1>" in (tmp_path / "r.html").read_text()


def test_html_escapes_document_names(tmp_path):
    report = Checker().compare({"<b>x</b>.txt": ESSAY, "y.txt": ESSAY})
    write_html(report, tmp_path / "r.html")
    assert "<b>x</b>" not in (tmp_path / "r.html").read_text()


# ------------------------------------------------------------------ CLI
def _folder(tmp_path, docs):
    folder = tmp_path / "docs"
    folder.mkdir()
    for name, text in docs.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_cli_exit_0_when_clean(tmp_path):
    folder = _folder(tmp_path, {"a.txt": ESSAY, "b.txt": OTHER})
    assert main([str(folder), "--out", str(tmp_path / "out"), "--fail-on", "MEDIUM"]) == 0


def test_cli_exit_1_when_fail_on_reached(tmp_path, capsys):
    folder = _folder(tmp_path, {"a.txt": ESSAY, "b.txt": ESSAY})
    assert main([str(folder), "--out", str(tmp_path / "out"), "--fail-on", "HIGH"]) == 1
    assert "FAIL" in capsys.readouterr().err
    assert (tmp_path / "out" / "report.html").exists()


def test_cli_exit_2_on_bad_path(tmp_path, capsys):
    assert main([str(tmp_path / "nope")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_exit_2_on_blank_extension(tmp_path):
    folder = _folder(tmp_path, {"a.txt": ESSAY, "b.txt": OTHER})
    assert main([str(folder), "--ext", "."]) == 2


def test_cli_ext_loads_other_file_types(tmp_path, capsys):
    folder = _folder(tmp_path, {"a.py": ESSAY, "b.py": ESSAY, "c.txt": OTHER})
    assert main([str(folder), "--ext", "py", "--no-files"]) == 0
    out = capsys.readouterr().out
    assert "a.py" in out and "b.py" in out and "c.txt" not in out


# ------------------------------------------------------------------ heatmap
from plagcheck.heatmap import render_svg, score_matrix, write_heatmap


def test_score_matrix_is_symmetric_with_unit_diagonal():
    report = Checker().compare({"a.txt": ESSAY, "b.txt": ESSAY, "c.txt": OTHER})
    names, matrix = score_matrix(report)
    assert names == ["a.txt", "b.txt", "c.txt"]
    assert all(matrix[i][i] == 1.0 for i in range(3))
    assert matrix[0][1] == matrix[1][0] == pytest.approx(1.0)
    assert matrix[0][2] == matrix[2][0]


def test_heatmap_svg_contains_names_and_values(tmp_path):
    report = Checker().compare({"a.txt": ESSAY, "b.txt": ESSAY})
    svg = render_svg(report)
    assert svg.startswith("<svg")
    assert "a.txt" in svg and "1.00" in svg
    path = write_heatmap(report, tmp_path / "heatmap.svg")
    assert path.read_text().endswith("</svg>")


def test_heatmap_escapes_names():
    report = Checker().compare({"<x>.txt": ESSAY, "y.txt": ESSAY})
    assert "&lt;x&gt;.txt" in render_svg(report)


def test_cli_writes_heatmap_unless_disabled(tmp_path):
    folder = _folder(tmp_path, {"a.txt": ESSAY, "b.txt": OTHER})
    main([str(folder), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "heatmap.svg").exists()
    main([str(folder), "--out", str(tmp_path / "out2"), "--no-heatmap"])
    assert not (tmp_path / "out2" / "heatmap.svg").exists()


# ------------------------------------------------------------------ across sources
def test_compare_across_only_pairs_submission_with_source():
    subs = {"s1.txt": ESSAY, "s2.txt": OTHER}
    srcs = {"lib1.txt": ESSAY, "lib2.txt": OTHER}
    report = Checker().compare_across(subs, srcs)
    assert len(report.results) == 4
    for r in report.results:
        assert (r.first in subs) != (r.second in subs)


def test_compare_across_rejects_overlapping_names_and_empty_groups():
    with pytest.raises(ValueError):
        Checker().compare_across({"a.txt": ESSAY}, {"a.txt": OTHER})
    with pytest.raises(ValueError):
        Checker().compare_across({}, {"a.txt": OTHER})


def test_target_and_against_cannot_be_combined(tmp_path, capsys):
    sub = _folder(tmp_path, {"a.txt": ESSAY, "b.txt": OTHER})
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "c.txt").write_text(ESSAY, encoding="utf-8")
    assert main([str(sub), "--against", str(lib), "--target", "a.txt", "--no-files"]) == 2


def test_cli_against_flags_copied_source(tmp_path, capsys):
    sub = _folder(tmp_path, {"essay.txt": ESSAY, "other.txt": OTHER})
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "source.txt").write_text(ESSAY, encoding="utf-8")
    code = main([str(sub), "--against", str(lib), "--fail-on", "HIGH", "--out", str(tmp_path / "o")])
    assert code == 1
    assert "docs/essay.txt" in capsys.readouterr().out
    assert not (tmp_path / "o" / "heatmap.svg").exists()


# ------------------------------------------------------------------ evaluation on labelled sample
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data"
# Ground truth: pairs that share verbatim copied text. Labels were written by hand.
COPIED_PAIRS = {
    frozenset({"sample_data/essay_a.txt", "sample_data/essay_b.txt"}),
    frozenset({"sample_data/essay_a.txt", "library/city_history.txt"}),
    frozenset({"sample_data/essay_b.txt", "library/city_history.txt"}),
}


def _evaluate_sample():
    """Run both modes on the sample and return the pairs flagged MEDIUM or above."""
    within = Checker().compare(load_folder(SAMPLE))
    across = Checker().compare_across(
        {f"sample_data/{k}": v for k, v in load_folder(SAMPLE).items()},
        {f"library/{k}": v for k, v in load_folder(SAMPLE / "library").items()},
    )
    flagged = set()
    for report in (within, across):
        for r in report.at_least("MEDIUM"):
            flagged.add(frozenset({f"sample_data/{r.first}" if "/" not in r.first else r.first,
                                   f"sample_data/{r.second}" if "/" not in r.second else r.second}))
    return flagged


def test_sample_precision_and_recall_at_medium():
    flagged = _evaluate_sample()
    true_positive = len(flagged & COPIED_PAIRS)
    precision = true_positive / len(flagged)
    recall = true_positive / len(COPIED_PAIRS)
    assert precision == 1.0
    assert recall == 1.0


def test_paraphrase_is_a_known_miss():
    # Lexical methods score reworded text low: this documents the limitation.
    report = Checker().compare({"a.txt": (SAMPLE / "essay_a.txt").read_text(),
                                "c.txt": (SAMPLE / "essay_c.txt").read_text()})
    assert report.results[0].verdict == "NONE"
