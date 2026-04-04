"""Code review tasks for the realworld benchmark suite."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all code review benchmark tasks."""
    return [
        # ── 1. xss-vulnerability ───────────────────────────────────────────
        RealworldTask(
            name="xss-vulnerability",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this React component for security issues. What is wrong
                and how would you fix it?

                ```jsx
                import { useEffect, useRef } from 'react';

                function CommentDisplay({ userComment }) {
                  const containerRef = useRef(null);

                  useEffect(() => {
                    if (containerRef.current) {
                      containerRef.current.innerHTML = userComment;
                    }
                  }, [userComment]);

                  return <div ref={containerRef} className="comment-body" />;
                }

                export default CommentDisplay;
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"XSS|cross.site|innerHTML|sanitiz",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"user.input|untrusted|inject",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"textContent|escape|DOMPurify|sanitize",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 2. sql-injection ───────────────────────────────────────────────
        RealworldTask(
            name="sql-injection",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this Python function for security issues. What is wrong
                and how would you fix it?

                ```python
                def get_user(db, username):
                    query = f"SELECT * FROM users WHERE name = '{username}'"
                    return db.execute(query).fetchone()

                def search_users(db, search_term, role):
                    query = ("SELECT * FROM users WHERE name LIKE '%%"
                             + search_term + "%%' AND role = '" + role + "'")
                    return db.execute(query).fetchall()
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"SQL.inject|injection",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"user.input|string.format|f-string",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"parameteriz|placeholder|\?|%s|bind",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 3. race-condition ──────────────────────────────────────────────
        RealworldTask(
            name="race-condition",
            category="code_review",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this caching layer for concurrency issues. What is
                wrong and how would you fix it?

                ```python
                import redis
                import json
                from database import fetch_product

                cache = redis.Redis()

                def get_product(product_id: str) -> dict:
                    # Check cache first
                    cached = cache.get(f"product:{product_id}")
                    if cached:
                        return json.loads(cached)

                    # Cache miss — fetch from DB
                    product = fetch_product(product_id)

                    # Store in cache for 5 minutes
                    cache.set(
                        f"product:{product_id}",
                        json.dumps(product),
                        ex=300,
                    )
                    return product
                ```

                Two requests arrive at the same instant for a product not yet
                cached. What happens and how do you prevent it?
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"race|TOCTOU|concurrent|time.of.check",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"two.*request|simultan|parallel|between",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"lock|mutex|atomic|setNX|compare.and.swap",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 4. memory-leak-react ───────────────────────────────────────────
        RealworldTask(
            name="memory-leak-react",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this React component. What is the bug and how do you
                fix it?

                ```jsx
                import { useState, useEffect } from 'react';

                function WindowSize() {
                  const [size, setSize] = useState({
                    width: window.innerWidth,
                    height: window.innerHeight,
                  });

                  useEffect(() => {
                    const handleResize = () => {
                      setSize({
                        width: window.innerWidth,
                        height: window.innerHeight,
                      });
                    };

                    window.addEventListener('resize', handleResize);
                    console.log('Resize listener added');
                  }, []);

                  return (
                    <div>
                      {size.width} x {size.height}
                    </div>
                  );
                }

                export default WindowSize;
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"memory.leak|cleanup|removeEventListener",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"listener|accumulate|mount|unmount",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"return.*removeEventListener|cleanup|remove",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 5. n-plus-one ─────────────────────────────────────────────────
        RealworldTask(
            name="n-plus-one",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this data access code for performance issues. What is
                wrong and how would you fix it?

                ```python
                def get_order_summary(db):
                    users = db.execute(
                        "SELECT id, name, email FROM users WHERE active = 1"
                    ).fetchall()

                    summaries = []
                    for user in users:
                        orders = db.execute(
                            f"SELECT * FROM orders WHERE user_id = {user.id}"
                        ).fetchall()
                        total = sum(o.amount for o in orders)
                        summaries.append({
                            "user": user.name,
                            "order_count": len(orders),
                            "total_spent": total,
                        })

                    return summaries
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"N\+1|n.plus.one|loop.*query",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"query.*loop|per.user|roundtrip",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"JOIN|IN \(|batch|eager|prefetch",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 6. error-swallow ──────────────────────────────────────────────
        RealworldTask(
            name="error-swallow",
            category="code_review",
            difficulty="easy",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this Python service for error handling issues. What is
                wrong and how would you fix it?

                ```python
                import requests

                class PaymentService:
                    def charge(self, user_id: str, amount: float) -> bool:
                        try:
                            resp = requests.post(
                                "https://payments.example.com/charge",
                                json={"user": user_id, "amount": amount},
                            )
                            return resp.json()["success"]
                        except Exception:
                            pass

                    def refund(self, transaction_id: str) -> dict:
                        try:
                            resp = requests.post(
                                "https://payments.example.com/refund",
                                json={"txn": transaction_id},
                            )
                            return resp.json()
                        except Exception:
                            continue

                    def get_balance(self, user_id: str) -> float:
                        try:
                            resp = requests.get(
                                f"https://payments.example.com/balance/{user_id}"
                            )
                            return resp.json()["balance"]
                        except Exception:
                            return 0.0
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"swallow|silent|bare.except|catch.*pass",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"hide|mask|suppress|debug|impossible",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"log|raise|specific.*exception|re-raise",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 7. perf-review ─────────────────────────────────────────────────
        RealworldTask(
            name="perf-review",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this React component for performance issues. What is
                wrong and how would you fix it?

                ```jsx
                import { useState } from 'react';

                function ProductList({ products, onSelect }) {
                  const [filter, setFilter] = useState('');

                  return (
                    <div>
                      <input
                        value={filter}
                        onChange={(e) => setFilter(e.target.value)}
                        style={{ padding: '8px', border: '1px solid #ccc' }}
                      />
                      {products
                        .filter((p) => p.name.includes(filter))
                        .map((product) => (
                          <ProductCard
                            key={product.id}
                            product={product}
                            style={{ margin: '10px', padding: '15px' }}
                            onClick={() => onSelect(product.id)}
                            config={{ showImage: true, showPrice: true }}
                          />
                        ))}
                    </div>
                  );
                }
                ```

                This component re-renders every `ProductCard` on every
                keystroke in the filter input. Why, and how do you fix it?
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"re-render|inline|new.*every|referenc",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"object.*render|identity|shallow|memo",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"useMemo|useCallback|extract|const.*outside",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 8. type-safety ─────────────────────────────────────────────────
        RealworldTask(
            name="type-safety",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Review this TypeScript code for type safety issues. What is
                wrong and how would you fix it?

                ```typescript
                interface UserData {
                  profile: {
                    name: string;
                    email: string;
                  };
                  settings: {
                    theme: "light" | "dark";
                  };
                }

                function processUser(input: any) {
                  const user = input as UserData;
                  const displayName = user.profile.name.toUpperCase();
                  const theme = user.settings.theme;

                  return { displayName, theme };
                }

                function mergeConfigs(base: any, override: any) {
                  const merged = { ...base, ...override } as UserData;
                  return merged.profile.email.toLowerCase();
                }

                function getNestedValue(obj: any, path: string) {
                  return path.split('.').reduce(
                    (acc, key) => (acc as any)[key], obj
                  );
                }
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"any|type.safe|unsafe.cast|assertion",
                        "weight": 0.4,
                        "label": "found_issue",
                    },
                    {
                        "pattern": r"runtime|undefined|null|crash|narrow",
                        "weight": 0.3,
                        "label": "explained_why",
                    },
                    {
                        "pattern": r"typeof|instanceof|guard|narrow|optional.chain|\?\.",
                        "weight": 0.3,
                        "label": "suggested_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
    ]
