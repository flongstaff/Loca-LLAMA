"""Sysadmin tasks for the realworld benchmark suite."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all sysadmin benchmark tasks."""
    return [
        # ── 1. ansible-fix ─────────────────────────────────────────────────
        RealworldTask(
            name="ansible-fix",
            category="sysadmin",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            snippet_file="snippets/ansible_packages.yml",
            prompt=textwrap.dedent("""\
                ```yaml
                {snippet}
                ```

                This Ansible playbook has a broken Jinja2 expression. The pip
                task uses `item.executable | default('pip3')` but on macOS
                Ventura+ this fails because pip3 might not be in PATH when run
                via Ansible. Fix the task to use the full path or detect the
                correct pip executable.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"/usr/bin|/opt/homebrew|which|command -v|pipx",
                        "weight": 0.4,
                        "label": "fixes_path",
                    },
                    {
                        "pattern": r"executable|pip3|pip_path",
                        "weight": 0.3,
                        "label": "addresses_pip",
                    },
                    {
                        "pattern": r"when|stat|shell|register",
                        "weight": 0.3,
                        "label": "adds_detection",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 2. ansible-extend ──────────────────────────────────────────────
        RealworldTask(
            name="ansible-extend",
            category="sysadmin",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            snippet_file="snippets/ansible_packages.yml",
            prompt=textwrap.dedent("""\
                ```yaml
                {snippet}
                ```

                Add a new task block that installs Rust via rustup with
                idempotency: skip if already installed, update if outdated.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"rustup|cargo",
                        "weight": 0.3,
                        "label": "uses_rustup",
                    },
                    {
                        "pattern": r"stat|command|shell.*which|register",
                        "weight": 0.35,
                        "label": "checks_existing",
                    },
                    {
                        "pattern": r"when|changed_when|creates",
                        "weight": 0.35,
                        "label": "idempotent",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 3. launchd-plist ───────────────────────────────────────────────
        RealworldTask(
            name="launchd-plist",
            category="sysadmin",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write a macOS launchd plist that runs ~/scripts/healthcheck.py
                every 5 minutes, logs stdout/stderr to
                ~/Library/Logs/healthcheck.log, restarts on failure with 30s
                delay.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"StartInterval|StartCalendarInterval",
                        "weight": 0.25,
                        "label": "has_schedule",
                    },
                    {
                        "pattern": r"300|StartInterval",
                        "weight": 0.25,
                        "label": "five_minutes",
                    },
                    {
                        "pattern": r"StandardOutPath|StandardErrorPath",
                        "weight": 0.25,
                        "label": "has_logging",
                    },
                    {
                        "pattern": r"KeepAlive|RestartOnFailure",
                        "weight": 0.25,
                        "label": "restart_on_fail",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 4. docker-compose-debug ────────────────────────────────────────
        RealworldTask(
            name="docker-compose-debug",
            category="sysadmin",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Here is a docker-compose.yml where the app can't connect to
                the database. Find and explain ALL the bugs.

                ```yaml
                version: "3.8"
                services:
                  app:
                    build: .
                    ports:
                      - "8080:8080"
                    environment:
                      DB_HOST: database
                      DB_PORT: 5432
                      REDIS_URL: redis://redis:6379
                    depends_on:
                      - db
                      - redis

                  db:
                    image: postgres:16
                    environment:
                      POSTGRES_PASSWORD: secret
                    volumes:
                      - pgdata:/var/lib/postgresql/data

                  redis:
                    image: redis:7-alpine

                volumes:
                  pgdata:
                ```

                The app logs show:
                `ConnectionRefusedError: Cannot connect to host 'database':5432`

                Why can't the app connect? List every issue and how to fix it.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"db|database|hostname|service.name",
                        "weight": 0.4,
                        "label": "finds_name_mismatch",
                    },
                    {
                        "pattern": r"health|depends_on|condition|wait",
                        "weight": 0.35,
                        "label": "finds_timing",
                    },
                    {
                        "pattern": r"DB_HOST=db|links|networks",
                        "weight": 0.25,
                        "label": "suggests_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 5. nginx-config ────────────────────────────────────────────────
        RealworldTask(
            name="nginx-config",
            category="sysadmin",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write nginx config: reverse proxy to 3 upstream servers
                (app1:3000, app2:3000, app3:3000), WebSocket support on /ws,
                rate limiting 10 req/s per IP, SSL termination with certs at
                /etc/ssl/app.crt and /etc/ssl/app.key.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"upstream|server\s+app[123]",
                        "weight": 0.25,
                        "label": "has_upstream",
                    },
                    {
                        "pattern": r"Upgrade|websocket|Connection",
                        "weight": 0.25,
                        "label": "websocket_support",
                    },
                    {
                        "pattern": r"limit_req|rate|10r/s",
                        "weight": 0.25,
                        "label": "rate_limiting",
                    },
                    {
                        "pattern": r"ssl_certificate|443|ssl",
                        "weight": 0.25,
                        "label": "ssl_config",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 6. bash-pipeline ───────────────────────────────────────────────
        RealworldTask(
            name="bash-pipeline",
            category="sysadmin",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write a bash script that processes Apache access logs: extract
                the top 10 IPs by request count, filter out known bots
                (Googlebot, Bingbot, YandexBot), and output as a JSON array of
                {ip, count} objects.

                Assume the log file path is passed as the first argument and
                uses the standard Apache Combined Log Format.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"awk|cut|sort|uniq",
                        "weight": 0.25,
                        "label": "data_processing",
                    },
                    {
                        "pattern": r"grep -v|Googlebot|Bingbot",
                        "weight": 0.25,
                        "label": "filters_bots",
                    },
                    {
                        "pattern": r"head -10|head -n 10|tail",
                        "weight": 0.25,
                        "label": "top_ten",
                    },
                    {
                        "pattern": r"jq|json|printf.*\{",
                        "weight": 0.25,
                        "label": "json_output",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 7. cron-debug ──────────────────────────────────────────────────
        RealworldTask(
            name="cron-debug",
            category="sysadmin",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                A server (timezone UTC+2) has these crontab entries. The daily
                backup hasn't run since last Tuesday. Find the broken entry and
                explain why.

                ```crontab
                # Daily database backup at 2am
                0 2 * * * /opt/scripts/db_backup.sh >> /var/log/backup.log 2>&1

                # Weekly log rotation on Sundays
                0 4 * * 0 /usr/sbin/logrotate /etc/logrotate.conf

                # Hourly health check
                */60 * * * * * /opt/scripts/healthcheck.sh

                # Monthly disk usage report
                0 9 1 * * /opt/scripts/disk_reporrt.sh | mail -s "Disk Report" admin@example.com
                ```
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"6 field|extra field|invalid|syntax",
                        "weight": 0.4,
                        "label": "identifies_issue",
                    },
                    {
                        "pattern": r"cron|crontab|field",
                        "weight": 0.3,
                        "label": "explains_cron",
                    },
                    {
                        "pattern": r"fix|correct|should be",
                        "weight": 0.3,
                        "label": "suggests_fix",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 8. ssh-tunnel-chain ────────────────────────────────────────────
        RealworldTask(
            name="ssh-tunnel-chain",
            category="sysadmin",
            difficulty="easy",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt=textwrap.dedent("""\
                Write SSH commands for: laptop -> jumpbox (jump.example.com:22)
                -> internal database (db.internal:5432). Need port forwarding
                so pgAdmin on localhost:5432 can connect to the database
                through the jump host.
            """),
            validation={
                "structural_checks": [
                    {
                        "pattern": r"ssh -[LJ]|-L\s*5432|ProxyJump|ProxyCommand",
                        "weight": 0.4,
                        "label": "port_forwarding",
                    },
                    {
                        "pattern": r"jump\.example|jumpbox",
                        "weight": 0.3,
                        "label": "uses_jumpbox",
                    },
                    {
                        "pattern": r"5432|db\.internal|localhost",
                        "weight": 0.3,
                        "label": "correct_ports",
                    },
                ],
            },
            max_tokens=512,
            timeout_seconds=30,
        ),
    ]
