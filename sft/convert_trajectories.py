#!/usr/bin/env python
"""Convert SimuHome ReAct episode results into the ShareGPT tool-calling format of data/.

Input: episode result JSON files written by `simuhome eval-start` (they contain "query", "steps"
with action / action_input / observation, and "final_answer"); directories are searched
recursively. Each episode becomes one record

    human (query) -> [function_call -> observation]* -> gpt (final answer)

with the same system prompt and 12-tool schema as data/simuhome_toolcall_trainset_sampled.json
(the "thought" of each ReAct step is dropped). The output can be used by sft/train.py and by
LLaMA-Factory (the dataset is registered in dataset_info.json).

Use episodes generated separately from the benchmark (`simuhome episode --spec ...`); converting
results on the benchmark episodes would train on the test set.

    python sft/convert_trajectories.py --input /path/to/simuhome/run_dir --only_successful \
        --output_file data/my_trajectories.json --dataset_name my_trajectories
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_STEPS_MESSAGE = (
    "Maximum steps reached. Please call the finish tool with your final answer."
)


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "get_current_time",
        "description": "Get current virtual home time.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_rooms",
        "description": "List all rooms in the home.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_room_devices",
        "description": "List available devices in a room.",
        "parameters": {
            "type": "object",
            "properties": {
                "room_id": {"type": "string", "description": "Room identifier."},
            },
            "required": ["room_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_device_structure",
        "description": "Get endpoints, clusters, attributes, and commands for a device.",
        "parameters": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string", "description": "Device identifier."},
            },
            "required": ["device_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_room_states",
        "description": "Get current environment states of a room.",
        "parameters": {
            "type": "object",
            "properties": {
                "room_id": {"type": "string", "description": "Room identifier."},
            },
            "required": ["room_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_environment_control_rules",
        "description": "Get built-in control rules for an environment state.",
        "parameters": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "Target state such as temperature or humidity.",
                },
            },
            "required": ["state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_cluster_doc",
        "description": "Retrieve Matter protocol documentation snippets for a query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search question for cluster docs.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of snippets to return.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "execute_command",
        "description": "Execute a command on a target device cluster.",
        "parameters": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string"},
                "endpoint_id": {"type": "integer"},
                "cluster_id": {"type": "string"},
                "command_id": {"type": "string"},
                "args": {"type": "object", "additionalProperties": True},
            },
            "required": [
                "device_id",
                "endpoint_id",
                "cluster_id",
                "command_id",
                "args",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_attribute",
        "description": "Write an attribute value to a target device cluster.",
        "parameters": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string"},
                "endpoint_id": {"type": "integer"},
                "cluster_id": {"type": "string"},
                "attribute_id": {"type": "string"},
                "value": {},
            },
            "required": [
                "device_id",
                "endpoint_id",
                "cluster_id",
                "attribute_id",
                "value",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_attribute",
        "description": "Read a single attribute from a device cluster.",
        "parameters": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string"},
                "endpoint_id": {"type": "integer"},
                "cluster_id": {"type": "string"},
                "attribute_id": {"type": "string"},
            },
            "required": ["device_id", "endpoint_id", "cluster_id", "attribute_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_all_attributes",
        "description": "Read all attributes in a device cluster.",
        "parameters": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string"},
                "endpoint_id": {"type": "integer"},
                "cluster_id": {"type": "string"},
            },
            "required": ["device_id", "endpoint_id", "cluster_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "schedule_workflow",
        "description": "Schedule a multi-step workflow at a specific start time.",
        "parameters": {
            "type": "object",
            "properties": {
                "start_time": {
                    "type": "string",
                    "description": "Workflow start time in simulator time format.",
                },
                "steps": {
                    "type": "array",
                    "items": {"type": "object", "additionalProperties": True},
                },
            },
            "required": ["start_time", "steps"],
            "additionalProperties": False,
        },
    },
]


def _normalize_action_input(value: Any) -> Any:
    if value is None:
        return {}
    if isinstance(value, (dict, list, int, float, bool)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"raw": value}
    return {"raw": str(value)}


def _observation_to_text(value: Any) -> str:
    if value is None:
        return "{}"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _extract_final_answer(
    record: dict[str, Any], steps: list[dict[str, Any]]
) -> str | None:
    for step in reversed(steps):
        if step.get("action") != "finish":
            continue
        action_input = step.get("action_input")
        if isinstance(action_input, dict):
            answer = action_input.get("answer")
            if isinstance(answer, str) and answer.strip():
                return answer.strip()

    final_answer = record.get("final_answer")
    if isinstance(final_answer, str) and final_answer.strip():
        return final_answer.strip()

    return None


def _validate_conversations(conversations: list[dict[str, str]]) -> None:
    odd_roles = {"human", "observation"}
    even_roles = {"gpt", "function_call"}

    if len(conversations) < 2:
        raise ValueError("conversation must contain at least human and gpt turns")

    for idx, message in enumerate(conversations, start=1):
        role = message.get("from")
        if idx % 2 == 1 and role not in odd_roles:
            raise ValueError(f"invalid odd-position role at index {idx}: {role}")
        if idx % 2 == 0 and role not in even_roles:
            raise ValueError(f"invalid even-position role at index {idx}: {role}")

    if conversations[0]["from"] != "human":
        raise ValueError("first role must be human")
    if conversations[-1]["from"] != "gpt":
        raise ValueError("last role must be gpt")


def convert_episode(
    record: dict[str, Any],
    *,
    skip_max_steps_failures: bool,
    tools_text: str,
    system_prompt: str,
) -> dict[str, Any] | None:
    query = record.get("query")
    steps = record.get("steps")

    if not isinstance(query, str) or not query.strip():
        return None
    if not isinstance(steps, list):
        return None

    final_answer = _extract_final_answer(record, steps)
    if final_answer is None:
        return None
    if skip_max_steps_failures and final_answer == MAX_STEPS_MESSAGE:
        return None

    conversations: list[dict[str, str]] = [{"from": "human", "value": query.strip()}]

    for step in steps:
        if not isinstance(step, dict):
            continue
        action = step.get("action")
        if not isinstance(action, str) or not action.strip():
            continue

        if action == "finish":
            continue

        payload = {
            "name": action,
            "arguments": _normalize_action_input(step.get("action_input")),
        }
        conversations.append(
            {
                "from": "function_call",
                "value": json.dumps(payload, ensure_ascii=False),
            }
        )

        conversations.append(
            {
                "from": "observation",
                "value": _observation_to_text(step.get("observation")),
            }
        )

    conversations.append({"from": "gpt", "value": final_answer})

    _validate_conversations(conversations)

    return {
        "conversations": conversations,
        "system": system_prompt,
        "tools": tools_text,
    }


def _write_dataset_info(
    dataset_info_path: Path, dataset_name: str, file_name: str
) -> None:
    dataset_info: dict[str, Any] = {}
    if dataset_info_path.exists():
        raw = dataset_info_path.read_text(encoding="utf-8").strip()
        if raw:
            dataset_info = json.loads(raw)

    dataset_info[dataset_name] = {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "system": "system",
            "tools": "tools",
        },
    }

    dataset_info_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_info_path.write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Episode result JSON files and/or directories (searched recursively).",
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        required=True,
        help="Output JSON file in ShareGPT tool-calling format.",
    )
    parser.add_argument(
        "--dataset_info_file",
        type=Path,
        default=REPO_ROOT / "data" / "dataset_info.json",
        help="dataset_info.json to create/update (the output file must be in the same directory "
        "for sft/train.py and LLaMA-Factory to find it by name).",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="Dataset key name in dataset_info.json.",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=(
            "You are a smart-home automation assistant. Reason about current state, "
            "use tools when needed, and provide concise actionable responses."
        ),
        help="System prompt stored in each record (default: the one used in data/).",
    )
    parser.add_argument(
        "--include_max_steps_failures",
        action="store_true",
        help="Keep records with 'Maximum steps reached...' final answers.",
    )
    parser.add_argument(
        "--only_successful",
        action="store_true",
        help="Keep only episodes whose evaluation_result.score is 1.",
    )
    return parser


def _collect_files(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            files.extend(sorted(item.rglob("*.json")))
        elif item.is_file():
            files.append(item)
        else:
            raise FileNotFoundError(f"Input not found: {item}")
    return files


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()

    files = _collect_files(args.input)
    if not files:
        raise FileNotFoundError(f"No JSON files found in {args.input}")

    tools_text = json.dumps(TOOLS_SCHEMA, ensure_ascii=False)
    records: list[dict[str, Any]] = []
    skipped = 0

    for file_path in files:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        # run metadata (manifest.json, run_state.json, ...) is not an episode
        if not isinstance(payload, dict) or "steps" not in payload:
            continue
        if args.only_successful:
            evaluation = payload.get("evaluation_result") or {}
            if evaluation.get("score") != 1:
                skipped += 1
                continue
        converted = convert_episode(
            payload,
            skip_max_steps_failures=not args.include_max_steps_failures,
            tools_text=tools_text,
            system_prompt=args.system_prompt,
        )
        if converted is None:
            skipped += 1
            continue
        records.append(converted)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    _write_dataset_info(
        dataset_info_path=args.dataset_info_file,
        dataset_name=args.dataset_name,
        file_name=args.output_file.name,
    )

    print(f"episode_files={len(records) + skipped}")
    print(f"output_records={len(records)}")
    print(f"skipped_records={skipped}")
    print(f"output_file={args.output_file}")
    print(f"dataset_info={args.dataset_info_file}")
    print(f"dataset_name={args.dataset_name}")


if __name__ == "__main__":
    main()
