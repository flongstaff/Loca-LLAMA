"""Extended tests for the SQL benchmark module.

Covers database structure verification, question integrity checks,
and SQLTaskResult construction — without duplicating tests from test_sql_bench.py.
"""

from __future__ import annotations

import sqlite3

import pytest

from loca_llama.sql_bench import (
    QUESTIONS,
    SCHEMA_DDL,
    SQLTaskResult,
    create_benchmark_db,
)


# ── Database Structure Verification ──────────────────────────────────────────


class TestCreateBenchmarkDbStructure:
    """Verify the benchmark database has exactly the expected structure."""

    @pytest.fixture()
    def conn(self) -> sqlite3.Connection:
        c = create_benchmark_db()
        yield c
        c.close()

    def test_exactly_six_tables(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
        )
        assert cursor.fetchone()[0] == 6

    def test_customers_column_names(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute("PRAGMA table_info(customers)")
        columns = {row[1] for row in cursor.fetchall()}
        assert columns == {"id", "name", "email", "city", "state", "country", "created_at"}

    def test_products_column_names(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute("PRAGMA table_info(products)")
        columns = {row[1] for row in cursor.fetchall()}
        assert columns == {"id", "name", "category", "subcategory", "price", "cost"}

    def test_orders_column_names(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute("PRAGMA table_info(orders)")
        columns = {row[1] for row in cursor.fetchall()}
        assert columns == {"id", "customer_id", "order_date", "status", "total_amount"}

    def test_order_items_column_names(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute("PRAGMA table_info(order_items)")
        columns = {row[1] for row in cursor.fetchall()}
        assert columns == {"id", "order_id", "product_id", "quantity", "unit_price", "discount"}

    def test_categories_column_names(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute("PRAGMA table_info(categories)")
        columns = {row[1] for row in cursor.fetchall()}
        assert columns == {"id", "name", "parent_id"}

    def test_returns_column_names(self, conn: sqlite3.Connection) -> None:
        cursor = conn.execute("PRAGMA table_info(returns)")
        columns = {row[1] for row in cursor.fetchall()}
        assert columns == {"id", "order_id", "product_id", "reason", "refund_amount", "return_date"}

    def test_customers_exactly_100(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        assert count == 100

    def test_products_exactly_50(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        assert count == 50

    def test_orders_exactly_500(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        assert count == 500

    def test_returns_exactly_50(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) FROM returns").fetchone()[0]
        assert count == 50

    def test_categories_have_hierarchy(self, conn: sqlite3.Connection) -> None:
        """Categories should have both top-level and child entries."""
        top_level = conn.execute(
            "SELECT COUNT(*) FROM categories WHERE parent_id IS NULL"
        ).fetchone()[0]
        children = conn.execute(
            "SELECT COUNT(*) FROM categories WHERE parent_id IS NOT NULL"
        ).fetchone()[0]
        assert top_level > 0
        assert children > 0

    def test_order_items_reference_valid_orders(self, conn: sqlite3.Connection) -> None:
        """Every order_item should reference an existing order."""
        orphans = conn.execute(
            "SELECT COUNT(*) FROM order_items oi "
            "LEFT JOIN orders o ON oi.order_id = o.id "
            "WHERE o.id IS NULL"
        ).fetchone()[0]
        assert orphans == 0

    def test_order_items_reference_valid_products(self, conn: sqlite3.Connection) -> None:
        orphans = conn.execute(
            "SELECT COUNT(*) FROM order_items oi "
            "LEFT JOIN products p ON oi.product_id = p.id "
            "WHERE p.id IS NULL"
        ).fetchone()[0]
        assert orphans == 0

    def test_returns_reference_valid_orders(self, conn: sqlite3.Connection) -> None:
        orphans = conn.execute(
            "SELECT COUNT(*) FROM returns r "
            "LEFT JOIN orders o ON r.order_id = o.id "
            "WHERE o.id IS NULL"
        ).fetchone()[0]
        assert orphans == 0

    def test_products_have_positive_prices(self, conn: sqlite3.Connection) -> None:
        neg = conn.execute(
            "SELECT COUNT(*) FROM products WHERE price <= 0"
        ).fetchone()[0]
        assert neg == 0


# ── Questions Integrity ──────────────────────────────────────────────────────


class TestQuestionsIntegrity:
    """Verify structural integrity of the 33-question benchmark set."""

    def test_sequential_ids(self) -> None:
        """Question IDs should be sequential from 1 to 33."""
        ids = sorted(q.id for q in QUESTIONS)
        assert ids == list(range(1, 34))

    def test_every_question_has_nonempty_text(self) -> None:
        for q in QUESTIONS:
            assert len(q.question.strip()) > 0, f"Q{q.id} has empty question text"

    def test_every_question_has_reference_sql(self) -> None:
        for q in QUESTIONS:
            assert len(q.reference_sql.strip()) > 0, f"Q{q.id} has empty reference SQL"

    def test_reference_sql_is_select(self) -> None:
        """All reference SQL should start with SELECT or WITH."""
        for q in QUESTIONS:
            sql_upper = q.reference_sql.strip().upper()
            assert sql_upper.startswith("SELECT") or sql_upper.startswith("WITH"), (
                f"Q{q.id} reference SQL does not start with SELECT/WITH"
            )

    def test_all_reference_sql_produces_columns(self) -> None:
        """Every question should have pre-computed expected_columns."""
        for q in QUESTIONS:
            assert len(q.expected_columns) > 0, f"Q{q.id} has no expected columns"

    def test_difficulty_distribution(self) -> None:
        """Verify expected difficulty distribution."""
        by_diff = {}
        for q in QUESTIONS:
            by_diff[q.difficulty] = by_diff.get(q.difficulty, 0) + 1
        assert by_diff == {"trivial": 4, "easy": 5, "medium": 9, "hard": 15}

    def test_hard_questions_are_largest_group(self) -> None:
        """Hard questions should be the single largest difficulty group."""
        counts = {}
        for q in QUESTIONS:
            counts[q.difficulty] = counts.get(q.difficulty, 0) + 1
        hard_count = counts["hard"]
        assert hard_count == max(counts.values())

    def test_reference_sql_executes_against_fresh_db(self) -> None:
        """All reference SQL should execute without errors on a fresh database."""
        conn = create_benchmark_db()
        try:
            for q in QUESTIONS:
                cursor = conn.execute(q.reference_sql)
                rows = cursor.fetchall()
                cols = [desc[0] for desc in cursor.description]
                assert cols == q.expected_columns, (
                    f"Q{q.id} column mismatch: {cols} != {q.expected_columns}"
                )
                assert rows == q.expected_result, (
                    f"Q{q.id} result mismatch"
                )
        finally:
            conn.close()


# ── SQLTaskResult Construction ───────────────────────────────────────────────


class TestSQLTaskResultConstruction:
    """Verify SQLTaskResult dataclass defaults and field semantics."""

    def test_required_fields_only(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="test?", difficulty="easy", model="test"
        )
        assert r.question_id == 1
        assert r.question == "test?"
        assert r.difficulty == "easy"
        assert r.model == "test"

    def test_default_status_is_error(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.status == "error"

    def test_default_score_is_zero(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.score == 0.0

    def test_default_generated_sql_is_empty(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.generated_sql == ""

    def test_default_actual_result_is_none(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.actual_result is None

    def test_default_complexity_is_empty_dict(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.complexity == {}

    def test_default_retries_is_zero(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.retries == 0

    def test_pass_status_with_full_score(self) -> None:
        r = SQLTaskResult(
            question_id=1,
            question="How many?",
            difficulty="trivial",
            model="test",
            status="pass",
            score=1.0,
            generated_sql="SELECT COUNT(*) FROM customers;",
        )
        assert r.status == "pass"
        assert r.score == 1.0

    def test_speed_metrics_default_to_zero(self) -> None:
        r = SQLTaskResult(
            question_id=1, question="q", difficulty="easy", model="m"
        )
        assert r.speed_tps == 0.0
        assert r.ttft_ms == 0.0
        assert r.total_ms == 0.0
