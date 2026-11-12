import math

import pytest

from agentic_rag.evaluate import QuestionRecord
from agentic_rag.report import summarize


def record(id, category, correct, **overrides):
    fields = dict(
        id=id, category=category, subtype=None, question="Q?", gold="A", prediction="p", correct=correct,
        exact_match=correct, f1=correct, abstained=False, required_tools_used=True, enough_retrievals=True,
        needless_tools=[], trace=[{"name": "retrieve", "args": {}}], latency_s=1.0, llm_calls=2,
        input_tokens=100, output_tokens=10, error=None, step_limit_hit=False, grounded=True,
    )
    fields.update(overrides)
    return QuestionRecord(**fields)


def test_rows_are_per_category_then_overall():
    records = [record("lookup-1", "lookup", 1.0), record("lookup-2", "lookup", 0.0), record("calculation-1", "calculation", 1.0)]
    rows = summarize(records)
    assert [r["category"] for r in rows] == ["lookup", "calculation", "all"]
    assert [r["n"] for r in rows] == [2, 1, 3]


def test_accuracy_has_an_interval_that_brackets_it():
    records = [record(f"lookup-{i}", "lookup", 1.0 if i < 6 else 0.0) for i in range(10)]
    row = summarize(records)[0]
    assert row["accuracy"] == pytest.approx(0.6)
    assert row["accuracy_low"] < 0.6 < row["accuracy_high"]
    assert row["accuracy_high"] - row["accuracy_low"] > 0.3  # ten questions cannot pin it down


def test_costs_errors_and_tool_use_are_aggregated():
    records = [
        record("lookup-1", "lookup", 1.0, latency_s=2.0, llm_calls=3, input_tokens=300, output_tokens=30,
               trace=[{"name": "retrieve", "args": {}}, {"name": "calculator", "args": {}}], needless_tools=["calculator"]),
        record("lookup-2", "lookup", 0.0, latency_s=4.0, llm_calls=1, input_tokens=100, output_tokens=10,
               error="TimeoutError", step_limit_hit=True, required_tools_used=False, abstained=True),
    ]
    row = summarize(records)[0]
    assert (row["mean_latency_s"], row["mean_llm_calls"]) == (3.0, 2.0)
    assert (row["mean_input_tokens"], row["mean_output_tokens"]) == (200.0, 20.0)
    assert (row["mean_tool_calls"], row["needless_tools_rate"], row["required_tools_rate"]) == (1.5, 0.5, 0.5)
    assert (row["errors"], row["step_limit_hits"], row["abstention_rate"]) == (1, 1, 0.5)


def test_categories_with_no_records_are_left_out():
    assert [r["category"] for r in summarize([record("lookup-1", "lookup", 1.0)])] == ["lookup", "all"]
    assert summarize([]) == []


# --- paired comparison ----------------------------------------------------

from agentic_rag.report import compare, sign_test_p  # noqa: E402


def run(correct_by_id):
    return [record(i, i.rsplit("-", 1)[0].replace("-", "_"), float(c)) for i, c in correct_by_id.items()]


def test_the_sign_test_matches_known_values():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(0, 5) == pytest.approx(2 / 32)
    assert sign_test_p(0, 10) == pytest.approx(2 / 1024)
    assert sign_test_p(5, 5) == 1.0
    assert sign_test_p(3, 7) == pytest.approx(2 * (1 + 10 + 45 + 120) / 1024)


def test_compare_reports_the_paired_difference_and_who_won_where():
    ids = [f"multi-step-{i}" for i in range(8)] + [f"lookup-{i}" for i in range(8)]
    baseline = run({i: (i.startswith("lookup") and int(i.rsplit("-", 1)[1]) < 6) for i in ids})  # right on 6 lookups, no multi-step
    agent = run({i: (i.startswith("multi-step") and int(i.rsplit("-", 1)[1]) < 6) or (i.startswith("lookup") and int(i.rsplit("-", 1)[1]) < 6) for i in ids})

    rows = {r["category"]: r for r in compare(baseline, agent)}

    assert rows["lookup"]["difference"] == 0 and rows["lookup"]["only_a"] == rows["lookup"]["only_b"] == 0
    assert rows["multi_step"]["difference"] == pytest.approx(6 / 8)
    assert (rows["multi_step"]["only_a"], rows["multi_step"]["only_b"]) == (0, 6)
    assert rows["multi_step"]["difference_low"] > 0  # all six disagreements favour the agent
    assert rows["multi_step"]["sign_test_p"] == pytest.approx(2 / 64)
    assert rows["all"]["n"] == 16 and rows["all"]["difference"] == pytest.approx(6 / 16)


def test_a_difference_that_could_be_noise_has_an_interval_spanning_zero():
    ids = [f"lookup-{i}" for i in range(10)]
    a = run({i: n < 5 for n, i in enumerate(ids)})
    b = run({i: n in (0, 1, 2, 3, 5) for n, i in enumerate(ids)})  # one question each way
    row = compare(a, b)[0]
    assert row["difference"] == 0 and row["difference_low"] < 0 < row["difference_high"]
    assert row["sign_test_p"] == 1.0


def test_comparing_runs_over_different_questions_is_refused():
    with pytest.raises(ValueError, match="same questions"):
        compare(run({"lookup-1": 1}), run({"lookup-2": 1}))


# --- markdown -------------------------------------------------------------

from agentic_rag.report import comparison_markdown, summary_markdown  # noqa: E402


def test_summary_table_shows_rates_with_their_intervals():
    records = [record(f"lookup-{i}", "lookup", 1.0 if i < 6 else 0.0) for i in range(10)]
    table = summary_markdown(summarize(records))
    lines = table.strip().split("\n")
    assert lines[0].startswith("| Category | Questions | Correct (95% CI) | Correct and grounded (95% CI)")
    row = lines[2]
    assert row.startswith("| lookup | 10 | 60% (") and "-" in row.split("|")[3]
    assert "all (mixture)" in lines[3]


def test_comparison_table_shows_signed_point_differences_and_disagreements():
    ids = [f"multi-step-{i}" for i in range(8)]
    table = comparison_markdown(compare(run({i: 0 for i in ids}), run({i: n < 6 for n, i in enumerate(ids)})), "baseline", "agent")
    row = table.strip().split("\n")[2]
    assert row.startswith("| multi-step | 8 | 0% | 75% | +75 (")
    assert "| 0 | 6 | 0.031 |" in row
    assert "Difference, agent - baseline" in table.split("\n")[0]


# --- grounding in the report ---------------------------------------------


def test_a_right_answer_without_its_facts_retrieved_is_correct_but_not_faithful():
    records = [
        record("lookup-1", "lookup", 1.0, grounded=True),
        record("lookup-2", "lookup", 1.0, grounded=False),  # right, from memory
        record("lookup-3", "lookup", 0.0, grounded=True),
        record("lookup-4", "lookup", 0.0, grounded=False),
    ]
    row = summarize(records)[0]
    assert row["accuracy"] == 0.5 and row["faithful"] == 0.25
    assert row["grounded_rate"] == 0.5 and row["correct_not_grounded"] == 1


def test_unanswerable_questions_count_by_abstention_and_have_no_grounding():
    records = [record("unanswerable-1", "unanswerable", 1.0, grounded=None), record("unanswerable-2", "unanswerable", 0.0, grounded=None)]
    row = summarize(records)[0]
    assert row["faithful"] == 0.5
    assert math.isnan(row["grounded_rate"]) and row["correct_not_grounded"] == 0


def test_compare_can_use_the_faithful_criterion():
    ids = [f"lookup-{i}" for i in range(6)]
    # Same answers right; system B gets half of them from memory.
    a = [record(i, "lookup", 1.0, grounded=True) for i in ids]
    b = [record(i, "lookup", 1.0, grounded=(n < 3)) for n, i in enumerate(ids)]
    assert compare(a, b)[0]["difference"] == 0
    faithful = compare(a, b, metric="faithful")[0]
    assert faithful["difference"] == -0.5 and (faithful["only_a"], faithful["only_b"]) == (3, 0)
    with pytest.raises(ValueError, match="metric"):
        compare(a, b, metric="vibes")


# --- diagnostics ----------------------------------------------------------

from agentic_rag.report import diagnostics, diagnostics_markdown  # noqa: E402


def test_diagnostics_describe_tool_use_abstention_and_memory_answers():
    search = {"name": "retrieve", "args": {}, "output": ""}
    records = [
        record("multi-step-1", "multi_step", 1.0, trace=[search, search], grounded=True),
        record("multi-step-2", "multi_step", 1.0, trace=[search], grounded=False),  # right from memory
        record("multi-step-3", "multi_step", 0.0, trace=[], abstained=True, grounded=False),
        record("unanswerable-1", "unanswerable", 1.0, trace=[search], abstained=True, grounded=None),
    ]
    rows = {r["category"]: r for r in diagnostics(records)}
    multi = rows["multi_step"]
    assert (multi["n"], multi["abstained"], multi["min_tool_calls"], multi["max_tool_calls"]) == (3, 1, 0, 2)
    assert (multi["no_tool_calls"], multi["retrieved_at_all"], multi["two_or_more_retrievals"]) == (1, 2, 1)
    assert multi["correct_not_grounded"] == 1
    assert rows["unanswerable"]["correct_not_grounded"] is None  # no fact to be grounded in


def test_diagnostics_table_shows_a_single_value_when_min_equals_max():
    table = diagnostics_markdown(diagnostics([record("lookup-1", "lookup", 1.0), record("lookup-2", "lookup", 0.0)]))
    row = table.strip().split("\n")[2]
    assert row.startswith("| lookup | 2 | 0 | 1 |") and row.endswith("| 2 | 0 | 0 |")


def test_the_comparison_report_has_every_section_and_names_both_systems():
    ids = [f"lookup-{i}" for i in range(4)]
    report = comparison_report(run({i: 1 for i in ids}), "baseline", run({i: n < 2 for n, i in enumerate(ids)}), "agent")
    for heading in ("## baseline", "## agent", "agent against baseline, paired, plain correctness",
                    "correct AND grounded", "What each system did: baseline", "What each system did: agent"):
        assert heading in report
    assert "Difference, agent - baseline" in report


from agentic_rag.report import comparison_report  # noqa: E402,F401
