"""Contamination-check tasks mirroring standard benchmarks with novel content."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all contamination-check benchmark tasks."""
    return [
        # -- 1. gsm8k-variant (hard, DETERMINISTIC, runnable) ----------------
        RealworldTask(
            name="gsm8k-variant",
            category="contamination",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Solve these 5 math problems. For each, show your work step by
                step and give the final numeric answer on a line by itself like
                "Answer: N" (one per problem, labeled a through e).

                a) A drone delivery service carries 3 packages per trip. Each
                round trip is 12 km at 40 km/h, and the operator spends 5 minutes
                per package for handoff at each delivery. How many total packages
                can be delivered in an 8-hour shift?

                b) You stake 1000 crypto tokens at 8% APY compounded monthly.
                After exactly 6 months, how many tokens do you have? Round to
                2 decimal places.

                c) A recipe serves 4 people and calls for 2.5 cups of flour and
                0.75 cups of sugar. You are scaling the recipe to serve 14 people.
                How many cups of flour do you need?

                d) A parking garage has 5 floors with 40 spots each. Floors 1-3
                are 85% full, floor 4 is 60% full, and floor 5 is completely
                empty. How many open spots are there in total?

                e) A water tank fills at 3.5 liters per minute and drains at 1.2
                liters per minute simultaneously. The tank capacity is 500 liters.
                Starting from empty, how many minutes does it take to fill?
                Round to 2 decimal places.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    import re

                    response = \"\"\"{submitted_response}\"\"\"

                    # Extract all "Answer: N" values
                    answers = re.findall(r"Answer:\\s*([\\d,]+\\.?\\d*)", response)
                    assert len(answers) >= 5, f"Expected 5 answers, found {len(answers)}: {answers}"

                    parsed = [float(a.replace(",", "")) for a in answers[:5]]

                    expected = [42, 1040.67, 8.75, 74, 217.39]
                    labels = ["drone deliveries", "crypto tokens", "flour cups",
                              "open spots", "fill minutes"]
                    tolerance = 0.02  # 2% tolerance

                    for i, (got, exp, label) in enumerate(zip(parsed, expected, labels)):
                        lo = exp * (1 - tolerance)
                        hi = exp * (1 + tolerance)
                        assert lo <= got <= hi, (
                            f"Problem {chr(97+i)} ({label}): expected ~{exp}, got {got}"
                        )

                    print("PASS")
                """),
            },
            max_tokens=2048,
            timeout_seconds=120,
        ),
        # -- 2. humaneval-variant (hard, DETERMINISTIC, runnable) ------------
        RealworldTask(
            name="humaneval-variant",
            category="contamination",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Implement these 3 Python functions. Return only the function
                definitions, no imports needed beyond the standard library.

                1. `merge_overlapping_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`
                   Merge overlapping or touching intervals. Input may be unsorted.
                   Return sorted merged intervals.

                2. `longest_palindromic_subsequence(s: str) -> int`
                   Return the length of the longest palindromic subsequence of s.
                   Use dynamic programming.

                3. `validate_cron(expr: str) -> bool`
                   Validate a standard 5-field cron expression (minute hour
                   day-of-month month day-of-week). Support: numbers, ranges
                   (1-5), steps (*/15), lists (1,3,5), and wildcard (*). Return
                   True if valid, False otherwise. Ranges: minute 0-59, hour
                   0-23, day-of-month 1-31, month 1-12, day-of-week 0-6.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    # --- merge_overlapping_intervals ---
                    assert merge_overlapping_intervals([]) == []
                    assert merge_overlapping_intervals([(1, 3)]) == [(1, 3)]
                    assert merge_overlapping_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
                    assert merge_overlapping_intervals([(1, 4), (4, 5)]) == [(1, 5)], "Touching intervals should merge"
                    assert merge_overlapping_intervals([(6, 8), (1, 9), (2, 4), (4, 7)]) == [(1, 9)]
                    assert merge_overlapping_intervals([(5, 5), (5, 5)]) == [(5, 5)]

                    # --- longest_palindromic_subsequence ---
                    assert longest_palindromic_subsequence("a") == 1
                    assert longest_palindromic_subsequence("bb") == 2
                    assert longest_palindromic_subsequence("bbbab") == 4  # "bbbb"
                    assert longest_palindromic_subsequence("cbbd") == 2   # "bb"
                    assert longest_palindromic_subsequence("abcde") == 1
                    assert longest_palindromic_subsequence("character") == 5  # "carac"

                    # --- validate_cron ---
                    assert validate_cron("* * * * *") is True
                    assert validate_cron("0 0 1 1 0") is True
                    assert validate_cron("*/15 0 1,15 * 1-5") is True
                    assert validate_cron("59 23 31 12 6") is True
                    assert validate_cron("60 0 1 1 0") is False, "Minute out of range"
                    assert validate_cron("0 24 1 1 0") is False, "Hour out of range"
                    assert validate_cron("0 0 0 1 0") is False, "Day-of-month 0 invalid"
                    assert validate_cron("0 0 1 13 0") is False, "Month out of range"
                    assert validate_cron("0 0 1 1 7") is False, "Day-of-week out of range"
                    assert validate_cron("0 0 1 1") is False, "Only 4 fields"
                    assert validate_cron("abc * * * *") is False, "Non-numeric"
                    assert validate_cron("1-5 * * * *") is True
                    assert validate_cron("5-1 * * * *") is False, "Reversed range"

                    print("PASS")
                """),
            },
            max_tokens=2048,
            timeout_seconds=120,
        ),
        # -- 3. arc-variant (medium, DETERMINISTIC) --------------------------
        RealworldTask(
            name="arc-variant",
            category="contamination",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Answer each multiple choice question with ONLY the letter (A, B,
                C, or D) on a line by itself, prefixed by the question number.
                Example format:
                1. B
                2. A

                1. What crystal structure does perovskite (CaTiO3) adopt?
                A) Body-centered cubic
                B) Face-centered cubic
                C) Corner-sharing octahedral with large cation in 12-fold coordination
                D) Hexagonal close-packed

                2. The blobfish (Psychrolutes marcidus) appears gelatinous at the
                surface primarily because:
                A) It lacks a swim bladder entirely
                B) Its flesh is less dense than water to maintain neutral buoyancy
                   at depth, and collapses without deep-sea pressure
                C) It produces excessive mucus as a defense mechanism
                D) Its skin is transparent, revealing internal organs

                3. Which atmospheric process primarily destroys methane (CH4) in
                the troposphere?
                A) Photolysis by UV-C radiation
                B) Reaction with hydroxyl radicals (OH)
                C) Absorption by ocean surface waters
                D) Catalytic destruction on aerosol surfaces

                4. Nacre (mother-of-pearl) achieves its toughness primarily through:
                A) High mineral density with no organic component
                B) Brick-and-mortar arrangement of aragonite platelets bonded by
                   organic polymer layers
                C) A crystalline lattice identical to geological aragonite
                D) Random orientation of calcite crystals

                5. In marine biology, what is the "biological pump"?
                A) The heart-like organ in cephalopods that circulates hemolymph
                B) The process by which surface ocean organisms transport carbon
                   to the deep ocean via sinking organic matter
                C) Osmotic water regulation in deep-sea fish gills
                D) Bioluminescent signaling used for prey capture
            """),
            validation={
                "runnable": False,
                "must_contain": ["C", "B", "B", "B", "B"],
            },
            max_tokens=256,
            timeout_seconds=30,
        ),
        # -- 4. mmlu-variant (medium, DETERMINISTIC) -------------------------
        RealworldTask(
            name="mmlu-variant",
            category="contamination",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Answer each multiple choice question with ONLY the letter (A, B,
                C, or D) on a line by itself, prefixed by the question number.
                Example format:
                1. B
                2. A

                1. Under Swiss federal tax law, what is the maximum deductible
                amount for contributions to pillar 3a (tied pension) for employed
                persons with a pension fund (as of 2024)?
                A) CHF 3,000
                B) CHF 5,000
                C) CHF 7,056
                D) CHF 10,000

                2. In Formula 1, what is the penalty for exceeding the cost cap
                by less than 5% (a "minor overspend breach")?
                A) Immediate disqualification from the championship
                B) A financial penalty and/or a reduction in aerodynamic testing
                C) Loss of all constructor points for that season
                D) A mandatory pit lane start for the next 3 races

                3. In a deferred rendering pipeline, what is stored in the G-buffer?
                A) Final lit pixel colors ready for display
                B) Per-pixel geometry attributes (normals, albedo, depth, roughness)
                C) Only shadow map depth values
                D) Post-processing bloom and tone-mapping data

                4. In audio engineering, what does a brick-wall limiter at 0 dBFS
                primarily prevent?
                A) Phase cancellation between stereo channels
                B) Digital clipping by ensuring no sample exceeds the maximum level
                C) Low-frequency rumble below 20 Hz
                D) Aliasing artifacts in the analog-to-digital conversion

                5. In typography, what distinguishes an em dash from an en dash?
                A) An em dash is exactly twice the width of an en dash and both
                   serve identical grammatical functions
                B) An em dash is the width of the letter M and marks parenthetical
                   breaks; an en dash is the width of N and denotes ranges
                C) An en dash is longer and used for parenthetical breaks; an em
                   dash is shorter and used for ranges
                D) They are the same glyph rendered at different font sizes
            """),
            validation={
                "runnable": False,
                "must_contain": ["C", "B", "B", "B", "B"],
            },
            max_tokens=256,
            timeout_seconds=30,
        ),
        # -- 5. ifeval-variant (medium, HEURISTIC) ---------------------------
        RealworldTask(
            name="ifeval-variant",
            category="contamination",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Complete all 3 tasks below. Label each response clearly.

                Task A: Answer the question "What causes a rainbow?" in exactly
                3 bullet points, each under 15 words, with no adjectives.

                Task B: Write a haiku (5-7-5 syllables) about TCP/IP networking.

                Task C: Explain recursion using only words with 6 or fewer letters.
            """),
            validation={
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"^\s*[-*\u2022].*\n\s*[-*\u2022].*\n\s*[-*\u2022]",
                        "weight": 0.4,
                        "label": "bullet_format",
                    },
                    {
                        "pattern": r"\b\w{1,6}\b",
                        "weight": 0.3,
                        "label": "short_words",
                    },
                    {
                        "pattern": r"\n",
                        "weight": 0.3,
                        "label": "structured_output",
                    },
                ],
            },
            max_tokens=512,
            timeout_seconds=60,
        ),
        # -- 6. hellaswag-variant (medium, HEURISTIC) ------------------------
        RealworldTask(
            name="hellaswag-variant",
            category="contamination",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                For each passage, choose the best completion (A, B, C, or D) and
                briefly explain why.

                1. [DevOps] The team prepared for the zero-downtime deployment by
                spinning up new containers behind the load balancer. Once health
                checks passed, the next step was to...
                A) Immediately terminate all old containers and clear the cache
                B) Gradually shift traffic to new containers while monitoring
                   error rates, then drain and remove old containers
                C) Roll back to the previous version to verify the rollback works
                D) Disable the load balancer and restart all services simultaneously

                2. [Cooking] After proofing the sourdough for 4 hours at room
                temperature, the baker noticed the dough had doubled in size.
                Before shaping, the next step was to...
                A) Add more yeast to accelerate the rise further
                B) Place it directly in the oven at maximum temperature
                C) Gently fold the dough to redistribute gases, then pre-shape
                   before a bench rest
                D) Refrigerate it for 48 hours to develop a crispy texture

                3. [Music Theory] The composer wrote a progression starting with
                Cmaj7 - Am7 - Dm7. To create a classic ii-V-I resolution back
                to C major, the next chord should be...
                A) Em7, because it is the iii chord in C major
                B) G7, because it is the V7 chord that resolves to C
                C) Fm7, because it provides chromatic movement
                D) Bb7, as a tritone substitution for the tonic

                4. [Woodworking] The craftsperson needed a joint for the corner
                of a drawer that would be both strong and visually decorative.
                Rather than a simple butt joint, they chose to cut...
                A) A half-lap joint, which is strong but not decorative
                B) A dovetail joint, whose interlocking trapezoidal pins resist
                   pulling forces and display craftsmanship
                C) A pocket screw joint for maximum speed
                D) A miter joint with no reinforcement

                5. [Astronomy] Astronomers discovered a rocky body orbiting beyond
                Neptune with a diameter of 800 km that had not cleared its
                orbital neighborhood. According to IAU criteria, it would be
                classified as...
                A) A planet, because it orbits the Sun
                B) An asteroid, because it is smaller than 1000 km
                C) A dwarf planet, because it is massive enough for hydrostatic
                   equilibrium but has not cleared its orbit
                D) A comet, because of its distant orbit
            """),
            validation={
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"[ABCD]",
                        "weight": 0.5,
                        "label": "gives_answer",
                    },
                    {
                        "pattern": r"because|since|this.*correct|makes sense",
                        "weight": 0.5,
                        "label": "explains_choice",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
    ]
