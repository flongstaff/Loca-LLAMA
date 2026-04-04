"""Reasoning tasks for the realworld benchmark suite."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all reasoning benchmark tasks."""
    return [
        # ── 1. constraint-scheduling (DETERMINISTIC) ─────────────────────
        RealworldTask(
            name="constraint-scheduling",
            category="reasoning",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Schedule 5 meetings into 3 rooms (Atlas, Beacon, Cedar) on a
                single day. Each meeting has a fixed time and specific
                constraints.

                Meetings:
                  M1: 09:00–10:00 — Needs projector (only Atlas has one)
                  M2: 09:30–10:30 — Needs whiteboard (Atlas and Cedar have one)
                  M3: 10:00–11:00 — No special requirements
                  M4: 09:00–11:00 — Needs to be in Beacon (client request)
                  M5: 10:30–11:30 — Needs whiteboard

                Constraints:
                  - No room double-booking (overlapping times)
                  - M1 requires a projector → must be in Atlas
                  - M4 must be in Beacon
                  - M2 and M5 require whiteboards → Atlas or Cedar
                  - M2 overlaps with M1 (09:30–10:00), so M2 cannot be in Atlas
                    during that overlap → M2 must be in Cedar
                  - M3 has no special needs, goes in any free room

                Provide the complete schedule as:
                  M1: Room, M2: Room, M3: Room, M4: Room, M5: Room
            """),
            validation={
                "must_contain": [
                    "M1: Atlas",
                    "M2: Cedar",
                    "M4: Beacon",
                ],
                # M3 can go in Atlas (after M1) or Cedar (after M2). M5 needs
                # whiteboard → Atlas or Cedar. After M1 ends at 10:00, Atlas is
                # free for M3 at 10:00. M5 at 10:30 can go in Atlas or Cedar.
                "runnable": False,
            },
            max_tokens=512,
            timeout_seconds=60,
        ),
        # ── 2. dependency-resolution (DETERMINISTIC) ─────────────────────
        RealworldTask(
            name="dependency-resolution",
            category="reasoning",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Resolve the following package dependency graph. Find a set of
                versions that satisfies ALL constraints, or state that it is
                unsolvable.

                Packages and available versions:
                  app       1.0  (root — must be installed)
                  weblib    2.0, 3.0, 3.1
                  authkit   1.0, 1.1, 2.0
                  dbdriver  4.0, 4.1, 5.0
                  logger    1.0, 2.0
                  cache     1.0, 2.0
                  crypto    3.0, 3.1
                  utils     1.0, 2.0

                Dependencies (package@version requires ...):
                  app@1.0      → weblib >=3.0, dbdriver >=4.0, logger >=1.0
                  weblib@3.0   → authkit >=1.1, utils >=1.0
                  weblib@3.1   → authkit >=2.0, utils >=2.0
                  weblib@2.0   → authkit >=1.0
                  authkit@2.0  → crypto >=3.1
                  authkit@1.1  → crypto >=3.0
                  authkit@1.0  → (none)
                  dbdriver@5.0 → cache >=2.0, utils >=2.0
                  dbdriver@4.1 → cache >=1.0, utils >=1.0
                  dbdriver@4.0 → cache >=1.0
                  cache@2.0    → logger >=2.0
                  cache@1.0    → logger >=1.0
                  crypto@3.1   → utils >=2.0
                  crypto@3.0   → utils >=1.0
                  logger@2.0   → (none)
                  logger@1.0   → (none)
                  utils@2.0    → (none)
                  utils@1.0    → (none)

                Find a valid resolution. List each package with its chosen
                version. Show your reasoning step by step.
            """),
            validation={
                # One valid solution: app@1.0, weblib@3.0, authkit@1.1,
                # crypto@3.0, utils@1.0, dbdriver@4.1, cache@1.0, logger@1.0
                # Another: weblib@3.1, authkit@2.0, crypto@3.1, utils@2.0,
                # dbdriver@5.0, cache@2.0, logger@2.0
                "must_contain": ["app", "weblib", "authkit", "dbdriver", "logger", "cache", "crypto", "utils"],
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"weblib.*3\.[01]|3\.[01].*weblib",
                        "weight": 0.3,
                        "label": "weblib_valid_version",
                    },
                    {
                        "pattern": r"authkit.*[12]\.[01]|[12]\.[01].*authkit",
                        "weight": 0.3,
                        "label": "authkit_valid_version",
                    },
                    {
                        "pattern": r"crypto.*3\.[01]|3\.[01].*crypto",
                        "weight": 0.4,
                        "label": "crypto_valid_version",
                    },
                ],
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
        # ── 3. state-machine-trace (DETERMINISTIC) ───────────────────────
        RealworldTask(
            name="state-machine-trace",
            category="reasoning",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Trace the execution of this finite state machine.

                States: IDLE, LOADING, READY, ERROR, SHUTDOWN
                Initial state: IDLE

                Transitions (current_state + event → next_state):
                  IDLE     + START    → LOADING
                  IDLE     + KILL     → SHUTDOWN
                  LOADING  + SUCCESS  → READY
                  LOADING  + FAIL     → ERROR
                  LOADING  + KILL     → SHUTDOWN
                  READY    + REQUEST  → LOADING
                  READY    + KILL     → SHUTDOWN
                  ERROR    + RETRY    → LOADING
                  ERROR    + KILL     → SHUTDOWN
                  SHUTDOWN + (any)    → SHUTDOWN  (absorbing state)

                Input sequence:
                  START, FAIL, RETRY, SUCCESS, REQUEST, FAIL, RETRY, SUCCESS, KILL, START

                Provide the complete state trace as a list, starting with the
                initial state and showing the state AFTER each event:

                  IDLE → [after START] → [after FAIL] → ... → [after START]
            """),
            validation={
                "must_contain": [
                    "LOADING",
                    "ERROR",
                    "READY",
                    "SHUTDOWN",
                ],
                # Full trace: IDLE → LOADING → ERROR → LOADING → READY →
                # LOADING → ERROR → LOADING → READY → SHUTDOWN → SHUTDOWN
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"IDLE.*LOADING.*ERROR.*LOADING.*READY",
                        "weight": 0.5,
                        "label": "first_half_correct",
                    },
                    {
                        "pattern": r"READY.*SHUTDOWN.*SHUTDOWN",
                        "weight": 0.5,
                        "label": "second_half_correct",
                    },
                ],
            },
            max_tokens=512,
            timeout_seconds=45,
        ),
        # ── 4. cost-optimization (HEURISTIC) ─────────────────────────────
        RealworldTask(
            name="cost-optimization",
            category="reasoning",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Analyze this monthly cloud bill and recommend the top 3 cost
                savings. Quantify expected savings for each recommendation.

                Service                  Monthly Cost   Usage Pattern
                ─────────────────────────────────────────────────────
                EC2 (m5.2xlarge x8)      $4,800         24/7, avg CPU 22%
                EC2 (c5.xlarge x4)       $1,200         Business hours only (10h/day, weekdays)
                RDS (db.r5.2xlarge)       $2,400         24/7, Multi-AZ, avg CPU 15%
                RDS (db.t3.medium x3)     $450           Dev/staging, 24/7
                S3 Standard               $800           12TB, 60% accessed <1x/year
                S3 Glacier                $120           Archive, rarely accessed
                CloudFront                $600           Global CDN, 8TB/month transfer
                Lambda                    $350           2M invocations/month, avg 500ms
                ElastiCache (r5.large)    $520           24/7, hit rate 45%
                NAT Gateway               $900           High data transfer, 6TB/month
                EBS (gp3 volumes)         $640           8TB total, 40% unused snapshots
                CloudWatch                $280           Full metrics + custom dashboards
                ─────────────────────────────────────────────────────
                TOTAL                     $13,060/month

                Pricing reference:
                - Reserved Instances (1yr, no upfront): ~36% savings vs on-demand
                - Spot Instances: ~60-70% savings (suitable for fault-tolerant)
                - S3 Infrequent Access: $0.0125/GB vs Standard $0.023/GB
                - Right-sizing one tier down: ~50% cost reduction per instance
                - NAT Gateway: $0.045/GB processed + $0.045/hr

                Provide your top 3 recommendations ranked by savings amount.
                Show the math for each.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"\$\d|save|reduc|saving",
                        "weight": 0.3,
                        "label": "quantifies_savings",
                    },
                    {
                        "pattern": r"reserved|spot|right.siz|Reserved|Spot",
                        "weight": 0.4,
                        "label": "valid_strategies",
                    },
                    {
                        "pattern": r"\d+%|\$\d+[\.,]\d+|\$\d{3,}",
                        "weight": 0.3,
                        "label": "shows_math",
                    },
                ],
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
        # ── 5. logic-grid (DETERMINISTIC) ────────────────────────────────
        RealworldTask(
            name="logic-grid",
            category="reasoning",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Solve this logic puzzle. Four people each have a different job,
                live in a different city, and drive a different color car.

                People: Anika, Bruno, Celia, Dmitri
                Jobs: Architect, Baker, Chemist, Dentist
                Cities: Austin, Boston, Chicago, Denver
                Cars: Red, Blue, Green, White

                Clues:
                1. Anika lives in either Austin or Denver.
                2. The person in Boston is a Baker.
                3. Bruno drives a Blue car and is NOT the Dentist.
                4. The Chemist lives in Denver.
                5. Celia does not live in Boston or Denver.
                6. The person with the Red car lives in Chicago.
                7. Dmitri is the Architect.
                8. Anika does not drive the Green car.
                9. Dmitri does not live in Chicago.

                Solve step by step. Give the final answer as:
                  Anika: Job, City, Car
                  Bruno: Job, City, Car
                  Celia: Job, City, Car
                  Dmitri: Job, City, Car
            """),
            validation={
                # Solution: Anika=Chemist/Denver/White, Bruno=Baker/Boston/Blue,
                # Celia=Dentist/Chicago/Red, Dmitri=Architect/Austin/Green
                "must_contain": ["Dmitri", "Architect", "Austin"],
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"Anika.*(?:Chemist|Denver)|(?:Chemist|Denver).*Anika",
                        "weight": 0.25,
                        "label": "anika_chemist_denver",
                    },
                    {
                        "pattern": r"Bruno.*(?:Baker|Boston)|(?:Baker|Boston).*Bruno",
                        "weight": 0.25,
                        "label": "bruno_baker_boston",
                    },
                    {
                        "pattern": r"Celia.*(?:Dentist|Chicago)|(?:Dentist|Chicago).*Celia",
                        "weight": 0.25,
                        "label": "celia_dentist_chicago",
                    },
                    {
                        "pattern": r"Dmitri.*(?:Architect|Austin)|(?:Architect|Austin).*Dmitri",
                        "weight": 0.25,
                        "label": "dmitri_architect_austin",
                    },
                ],
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
        # ── 6. api-design-tradeoffs (HEURISTIC) ─────────────────────────
        RealworldTask(
            name="api-design-tradeoffs",
            category="reasoning",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                You're designing the API for a file-sharing service with these
                requirements:

                1. Upload files up to 5GB with resumable uploads
                2. Share files with fine-grained permissions (view, edit, reshare)
                3. Real-time notifications when shared files are modified
                4. Mobile and web clients (bandwidth-sensitive mobile)
                5. Folder hierarchy with nested permissions inheritance
                6. Full-text search across file metadata and content
                7. Batch operations (move/copy/delete multiple files)
                8. Version history with diff view

                Compare REST, GraphQL, and gRPC for THIS specific use case.
                For each, discuss:
                - How well it handles the requirements above
                - Concrete trade-offs (not generic pros/cons)
                - Client complexity implications

                End with a specific recommendation and justify it. You may
                recommend a hybrid approach if appropriate.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"REST|rest",
                        "weight": 0.25,
                        "label": "discusses_rest",
                    },
                    {
                        "pattern": r"GraphQL|graphql",
                        "weight": 0.25,
                        "label": "discusses_graphql",
                    },
                    {
                        "pattern": r"gRPC|grpc",
                        "weight": 0.25,
                        "label": "discusses_grpc",
                    },
                    {
                        "pattern": r"recommend|prefer|suggest|best|chose|choose",
                        "weight": 0.25,
                        "label": "makes_recommendation",
                    },
                ],
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
        # ── 7. recursive-decomposition (HEURISTIC) ──────────────────────
        RealworldTask(
            name="recursive-decomposition",
            category="reasoning",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Break down the implementation of a browser-based spreadsheet
                application into implementable chunks with dependency ordering.

                The spreadsheet must support:
                - 1000 x 100 grid with virtual scrolling
                - Cell editing with formula support (SUM, AVG, IF, VLOOKUP)
                - Cell references (A1, B2:B10 ranges) with circular dependency
                  detection
                - Multi-cell selection, copy/paste, drag-fill
                - Undo/redo (50 levels)
                - CSV import/export
                - Collaborative editing (2+ users, last-write-wins)

                For each chunk provide:
                1. A clear name and 1-sentence description
                2. Estimated complexity (S/M/L)
                3. Dependencies (which chunks must be done first)

                Order them in a valid implementation sequence (no chunk before
                its dependencies). Group into 3-4 milestones.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"cell|grid|render|scroll",
                        "weight": 0.25,
                        "label": "core_rendering",
                    },
                    {
                        "pattern": r"formula|calculat|expression|SUM|parse",
                        "weight": 0.25,
                        "label": "formula_engine",
                    },
                    {
                        "pattern": r"select|edit|input|cursor",
                        "weight": 0.25,
                        "label": "interaction",
                    },
                    {
                        "pattern": r"depend|order|first|before|milestone|phase",
                        "weight": 0.25,
                        "label": "ordering",
                    },
                ],
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
        # ── 8. estimation (HEURISTIC) ────────────────────────────────────
        RealworldTask(
            name="estimation",
            category="reasoning",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Estimate the inference speed (tokens per second) for running a
                70B parameter Q4_K_M quantized model on an Apple M4 Pro with
                48GB unified RAM.

                Show your work using these known specs:
                - M4 Pro memory bandwidth: ~273 GB/s
                - Q4_K_M ≈ 4.83 bits/param effective
                - 70B params → model size ≈ 70B * 4.83 / 8 ≈ 42.3 GB
                - KV cache overhead at 4096 context: ~2-4 GB additional
                - Total memory needed: ~44-46 GB
                - The model barely fits in 48GB RAM (>90% utilization)

                Consider:
                1. Memory bandwidth as the bottleneck for inference
                2. Impact of high memory utilization on effective bandwidth
                3. Overhead from KV cache operations and attention computation
                4. Real-world efficiency factor vs theoretical maximum

                Provide a range estimate (low / expected / high) with reasoning
                for each bound.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"memory|RAM|GB|VRAM|unified",
                        "weight": 0.3,
                        "label": "considers_memory",
                    },
                    {
                        "pattern": r"bandwidth|throughput|transfer|GB/s",
                        "weight": 0.3,
                        "label": "considers_bandwidth",
                    },
                    {
                        "pattern": r"tok/s|tokens?.per.second|\d+\s*t/s|\d+.*tok",
                        "weight": 0.4,
                        "label": "gives_estimate",
                    },
                ],
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
    ]
