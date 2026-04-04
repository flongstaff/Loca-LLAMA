"""Game development tasks for the realworld benchmark suite."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all game development benchmark tasks."""
    return [
        # -- 1. gdscript-inventory (medium, HEURISTIC) ----------------------
        RealworldTask(
            name="gdscript-inventory",
            category="game_dev",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write a GDScript inventory system: class Inventory extends Node.
                Methods: add_item(item_name, count), remove_item(item_name, count),
                get_count(item_name), is_full(), to_json(), from_json(). Max
                capacity 20 slots, stackable items up to 64, weight limit 100.0.
            """),
            validation={
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"extends Node|class_name",
                        "weight": 0.2,
                        "label": "gdscript_class",
                    },
                    {
                        "pattern": r"add_item|remove_item",
                        "weight": 0.2,
                        "label": "core_methods",
                    },
                    {
                        "pattern": r"max_capacity|capacity|20",
                        "weight": 0.2,
                        "label": "capacity_limit",
                    },
                    {
                        "pattern": r"to_json|JSON|serialize",
                        "weight": 0.2,
                        "label": "serialization",
                    },
                    {
                        "pattern": r"weight|weight_limit|100",
                        "weight": 0.2,
                        "label": "weight_system",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # -- 2. state-machine-gdscript (medium, HEURISTIC) ------------------
        RealworldTask(
            name="state-machine-gdscript",
            category="game_dev",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write a GDScript FSM for an NPC. States: IDLE, PATROL, CHASE,
                ATTACK, FLEE. Transitions: IDLE->PATROL (timer), PATROL->CHASE
                (enemy near), CHASE->ATTACK (in range), ATTACK->CHASE (out of
                range), any->FLEE (health < 20%), FLEE->IDLE (safe distance).
            """),
            validation={
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"IDLE|PATROL|CHASE|ATTACK|FLEE",
                        "weight": 0.25,
                        "label": "all_states",
                    },
                    {
                        "pattern": r"transition|switch|match|_process|_physics_process",
                        "weight": 0.25,
                        "label": "transition_logic",
                    },
                    {
                        "pattern": r"health|hp|damage",
                        "weight": 0.25,
                        "label": "health_check",
                    },
                    {
                        "pattern": r"distance|position|global_position",
                        "weight": 0.25,
                        "label": "distance_check",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # -- 3. pathfinding (hard, DETERMINISTIC, runnable) ------------------
        RealworldTask(
            name="pathfinding",
            category="game_dev",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Implement A* pathfinding on a 2D grid.
                `def astar(grid: list[list[int]], start: tuple[int,int], end: tuple[int,int]) -> list[tuple[int,int]]`.
                0=walkable, 1=obstacle. Support diagonal movement. Use Manhattan
                distance heuristic. Return path including start and end, or empty
                list if no path.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    grid = [
                        [0, 0, 0, 0, 0],
                        [0, 1, 1, 1, 0],
                        [0, 0, 0, 1, 0],
                        [0, 1, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ]
                    path = astar(grid, (0, 0), (4, 4))
                    assert len(path) > 0, "Should find a path"
                    assert path[0] == (0, 0), f"Start wrong: {path[0]}"
                    assert path[-1] == (4, 4), f"End wrong: {path[-1]}"
                    # Verify path is valid (no obstacles, adjacent steps)
                    for i, (r, c) in enumerate(path):
                        assert grid[r][c] == 0, f"Path goes through obstacle at {(r, c)}"
                        if i > 0:
                            pr, pc = path[i-1]
                            assert abs(r - pr) <= 1 and abs(c - pc) <= 1, f"Non-adjacent step: {path[i-1]} -> {(r, c)}"
                    # No path case
                    blocked = [[0, 1], [1, 0]]
                    assert astar(blocked, (0, 0), (1, 1)) == [], "Should return empty for blocked"
                    print("PASS")
                """),
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
        # -- 4. collision-broadphase (hard, DETERMINISTIC, runnable) ---------
        RealworldTask(
            name="collision-broadphase",
            category="game_dev",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Implement spatial hashing for 2D circle collision detection.
                `def find_collisions(circles: list[tuple[float, float, float]]) -> list[tuple[int, int]]`.
                Each circle is (x, y, radius). Return sorted list of (i, j)
                index pairs where i < j.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    circles = [(0, 0, 1), (1.5, 0, 1), (10, 10, 1), (10.5, 10, 0.8)]
                    pairs = find_collisions(circles)
                    assert (0, 1) in pairs, "Circles 0 and 1 overlap"
                    assert (2, 3) in pairs, "Circles 2 and 3 overlap"
                    assert (0, 2) not in pairs, "Circles 0 and 2 don't overlap"
                    assert all(i < j for i, j in pairs), "Pairs should be sorted i < j"
                    # Edge: no circles
                    assert find_collisions([]) == []
                    # Edge: single circle
                    assert find_collisions([(0, 0, 1)]) == []
                    print("PASS")
                """),
            },
            max_tokens=1536,
            timeout_seconds=90,
        ),
        # -- 5. animation-blend (medium, HEURISTIC) -------------------------
        RealworldTask(
            name="animation-blend",
            category="game_dev",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write a Python class `AnimationBlender` managing crossfade between
                animation states. Methods: play(anim_name, crossfade_duration),
                get_weights() -> dict[str, float] (weights sum to 1.0),
                update(dt) advancing the crossfade. Support interrupt (calling
                play during a crossfade starts new crossfade from current weights).
            """),
            validation={
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"crossfade|blend|lerp|interpolat",
                        "weight": 0.3,
                        "label": "blending",
                    },
                    {
                        "pattern": r"interrupt|cancel|override|during",
                        "weight": 0.3,
                        "label": "interrupt_handling",
                    },
                    {
                        "pattern": r"weight|sum.*1|normaliz",
                        "weight": 0.2,
                        "label": "weight_normalization",
                    },
                    {
                        "pattern": r"update|dt|delta|tick",
                        "weight": 0.2,
                        "label": "time_update",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # -- 6. tilemap-generation (hard, DETERMINISTIC, runnable) -----------
        RealworldTask(
            name="tilemap-generation",
            category="game_dev",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write `generate_tilemap(width: int, height: int, num_rooms: int, seed: int) -> list[list[int]]`.
                0=wall, 1=floor. Place random rooms (min 3x3, max 8x8), connect
                with corridors, verify all rooms reachable via BFS. Use the seed
                for reproducibility.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    import random
                    tilemap = generate_tilemap(40, 30, 5, seed=42)
                    assert len(tilemap) == 30, f"Height wrong: {len(tilemap)}"
                    assert len(tilemap[0]) == 40, f"Width wrong: {len(tilemap[0])}"
                    # Find all floor tiles
                    floors = set()
                    for r in range(30):
                        for c in range(40):
                            if tilemap[r][c] == 1:
                                floors.add((r, c))
                    assert len(floors) > 0, "No floor tiles"
                    # BFS to verify all floors connected
                    start = next(iter(floors))
                    visited = set()
                    queue = [start]
                    while queue:
                        pos = queue.pop(0)
                        if pos in visited:
                            continue
                        visited.add(pos)
                        r, c = pos
                        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nr, nc = r+dr, c+dc
                            if (nr, nc) in floors and (nr, nc) not in visited:
                                queue.append((nr, nc))
                    assert visited == floors, f"Not all floors connected: {len(visited)} of {len(floors)}"
                    print("PASS")
                """),
            },
            max_tokens=2048,
            timeout_seconds=90,
        ),
    ]
