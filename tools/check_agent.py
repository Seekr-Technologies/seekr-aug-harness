"""Check whether a SeekrFlow agent is suitable for sf-aug-harness --contestations.

A suitable drafter agent needs:
  - status == ACTIVE
  - at least one FileSearch tool (so the materialized judge agent can inherit
    the same vector DB)

WebSearch is optional but useful.

Usage:
    # Check a specific agent id:
    SEEKR_API_KEY=... uv run python tools/check_agent.py agent-XXXXXXXX

    # Or list every agent in your account, flagging which have FileSearch:
    SEEKR_API_KEY=... uv run python tools/check_agent.py --list
"""

from __future__ import annotations

import argparse
import os
import sys

from seekrai import SeekrFlow


def _status_name(agent) -> str:
    status = getattr(agent, "status", "")
    return getattr(status, "name", str(status)).upper()


def _check_one(client: SeekrFlow, agent_id: str) -> bool:
    """Print the agent's tool config and return True iff it's usable as drafter."""
    try:
        agent = client.agents.retrieve(agent_id)
    except Exception as exc:
        print(f"FAIL — could not retrieve agent {agent_id!r}: {type(exc).__name__}: {exc}")
        return False

    print(f"Agent {agent.id}")
    print(f"  name:      {agent.name}")
    print(f"  model:     {agent.model_id}")
    print(f"  status:    {agent.status}")
    print(f"  tools:     {len(agent.tools or [])}")

    has_fs = False
    has_ws = False
    for t in agent.tools or []:
        name = getattr(t, "name", "?")
        print(f"    - {name}")
        env = getattr(t, "tool_env", None)
        if name == "file_search":
            has_fs = True
            if env is not None:
                print(f"        file_search_index: {getattr(env, 'file_search_index', '(none)')}")
                print(f"        top_k:             {getattr(env, 'top_k', '(none)')}")
                print(f"        score_threshold:   {getattr(env, 'score_threshold', '(none)')}")
        elif name == "web_search":
            has_ws = True
            if env is not None:
                desc = getattr(env, "web_search_tool_description", None)
                if desc:
                    print(f"        description: {desc[:80]}...")

    print()
    is_active = _status_name(agent) == "ACTIVE"
    if has_fs and is_active:
        print("OK — usable as --agent-id for sf-aug-harness --contestations")
        print(f"  WebSearch: {'yes' if has_ws else 'no (drafter will not have web_search)'}")
        print()
        print(f"  export SFAUG_LIVE_AGENT_ID={agent.id}")
        return True
    print("NOT usable:")
    if not has_fs:
        print("  - missing FileSearch tool (the harness hard-errors on this)")
    if not is_active:
        print(f"  - status is {agent.status!r}, not ACTIVE")
    return False


def _list_agents(client: SeekrFlow) -> None:
    """List every agent, flagging which have FileSearch."""
    agents = client.agents.list_agents()
    if not agents:
        print("No agents in this account.")
        return

    print(f"{'FS':>3} {'WS':>3}  {'status':12} {'model':40} {'id':45} name")
    print("-" * 130)
    for a in agents:
        has_fs = any(getattr(t, "name", None) == "file_search" for t in (a.tools or []))
        has_ws = any(getattr(t, "name", None) == "web_search" for t in (a.tools or []))
        fs_flag = "FS" if has_fs else "  "
        ws_flag = "WS" if has_ws else "  "
        print(f"{fs_flag:>3} {ws_flag:>3}  {a.status:12} {a.model_id:40} {a.id:45} {a.name}")

    fs_active = [
        a
        for a in agents
        if any(getattr(t, "name", None) == "file_search" for t in (a.tools or []))
        and _status_name(a) == "ACTIVE"
    ]
    print()
    if fs_active:
        print(
            f"Found {len(fs_active)} ACTIVE agent(s) with FileSearch — usable for --contestations:"
        )
        for a in fs_active:
            print(f"  export SFAUG_LIVE_AGENT_ID={a.id}    # {a.name}")
    else:
        print("No ACTIVE agents with FileSearch found. You'll need to create one.")
        print("Create or deploy a SeekrFlow agent with FileSearch attached, then")
        print("rerun this check with that agent id.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check / list SeekrFlow agents for sf-aug-harness compatibility."
    )
    parser.add_argument(
        "agent_id",
        nargs="?",
        help="Specific agent id to inspect. If omitted with --list, walks the account.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List every agent in the account and flag FileSearch availability.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("SEEKR_API_KEY")
    if not api_key:
        print("FAIL — SEEKR_API_KEY not set in env", file=sys.stderr)
        return 2

    client = SeekrFlow(api_key=api_key)

    if args.list:
        _list_agents(client)
        return 0
    if not args.agent_id:
        parser.print_help()
        return 2
    return 0 if _check_one(client, args.agent_id) else 1


if __name__ == "__main__":
    sys.exit(main())
