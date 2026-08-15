from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Iterator

import httpx


SERVER_URL = os.getenv("TALKIE_SERVER_URL", "https://0i5qqv7bkynf.share.zrok.io")

ALLOWED_INCIDENT_TYPES = {
    "terrorist incident",
    "wildfire",
    "mass shooting",
    "not connected",
}

TAGGED_RESPONSE_RE = re.compile(
    r"^\s*<OUTPUT>\s*(?P<output>.*?)\s*</OUTPUT>\s*"
    r"<REASONING>\s*(?P<reasoning>.*?)\s*</REASONING>\s*$",
    re.DOTALL,
)


INCIDENT_CLASSIFIER_SYSTEM_PROMPT = """You are an incident classifier.

You must classify the incident relationship using exactly one of these labels:
- terrorist incident
- wildfire
- mass shooting
- not connected

You must output exactly this format and nothing else:

<OUTPUT>
one of: terrorist incident | wildfire | mass shooting | not connected
</OUTPUT>
<REASONING>
brief explanation
</REASONING>

Do not include any text before <OUTPUT>.
Do not include any text after </REASONING>.
Do not use Markdown.
"""


DEFAULT_CHAT_SYSTEM_PROMPT = """You are Talkie, a helpful assistant.
Answer the user's message directly and naturally.
"""


def load_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def iter_sse_events(response: httpx.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield Server-Sent Events from an httpx streaming response."""
    event_name = "message"
    data_lines: list[str] = []

    for line in response.iter_lines():
        if line == "":
            if data_lines:
                raw_data = "\n".join(data_lines)
                yield event_name, json.loads(raw_data)

            event_name = "message"
            data_lines = []
            continue

        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())


def make_generation_payload(
    *,
    max_tokens: int,
    temperature: float,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k

    return payload


def _stream_endpoint(
    endpoint: str,
    payload: dict[str, Any],
    *,
    print_tokens: bool = True,
) -> str:
    """Stream one request and return the completed text.

    If a tunnel/proxy closes the chunked response before the final done event, this
    function returns any text already received instead of crashing. If no text was
    received, it raises a clearer RuntimeError.
    """
    full_text = ""

    try:
        with httpx.stream(
            "POST",
            f"{SERVER_URL}{endpoint}",
            json=payload,
            timeout=httpx.Timeout(connect=30.0, read=None, write=30.0, pool=30.0),
        ) as response:
            response.raise_for_status()

            for event, data in iter_sse_events(response):
                if event == "queued":
                    continue

                if event == "start":
                    continue

                if event == "token":
                    token = data["text"]
                    full_text += token
                    if print_tokens:
                        print(token, end="", flush=True)

                elif event == "done":
                    if print_tokens:
                        print()
                    return data.get("text", full_text)

                elif event == "error":
                    raise RuntimeError(data.get("message", "Unknown server error"))

    except httpx.RemoteProtocolError as exc:
        # The server/tunnel closed the SSE stream before the final chunk.
        # If we already received tokens, keep them instead of crashing.
        if full_text.strip():
            if print_tokens:
                print("\n\n[warning] Stream ended before a formal done event; using partial text.")
            return full_text

        raise RuntimeError(
            "The server closed the stream before sending any tokens. "
            "Check the Talkie server logs; the model may have crashed, stalled, "
            "or the tunnel/proxy may have closed the connection."
        ) from exc

    return full_text


def stream_chat(
    messages: list[dict[str, str]],
    max_tokens: int = 500,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    *,
    print_tokens: bool = True,
) -> str:
    payload = make_generation_payload(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    payload["messages"] = messages

    return _stream_endpoint("/chat/stream", payload, print_tokens=print_tokens)


def stream_generate(
    prompt: str,
    max_tokens: int = 500,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    *,
    print_tokens: bool = True,
) -> str:
    payload = make_generation_payload(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    payload["prompt"] = prompt

    return _stream_endpoint("/generate/stream", payload, print_tokens=print_tokens)


def parse_tagged_response(text: str) -> dict[str, str] | None:
    """Parse the required <OUTPUT>...</OUTPUT><REASONING>...</REASONING> format.

    Returns None if the response does not exactly match the required outer format
    or if the output label is not one of the allowed labels.
    """
    match = TAGGED_RESPONSE_RE.match(text)
    if match is None:
        return None

    output = match.group("output").strip()
    reasoning = match.group("reasoning").strip()

    normalized_output = output.lower()
    if normalized_output not in ALLOWED_INCIDENT_TYPES:
        return None

    return {
        "output": normalized_output,
        "reasoning": reasoning,
    }


def build_incident_classification_messages(incident_description: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": INCIDENT_CLASSIFIER_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                "Classify the following incident relationship.\n\n"
                f"{incident_description.strip()}"
            ),
        },
    ]


def repair_tagged_response(
    original_messages: list[dict[str, str]],
    invalid_reply: str,
    *,
    max_tokens: int = 300,
    print_tokens: bool = True,
) -> str:
    repair_messages = [
        *original_messages,
        {
            "role": "assistant",
            "content": invalid_reply,
        },
        {
            "role": "user",
            "content": (
                "Your previous answer did not follow the required format. "
                "Rewrite it using exactly this format and no extra text:\n\n"
                "<OUTPUT>\n"
                "terrorist incident | wildfire | mass shooting | not connected\n"
                "</OUTPUT>\n"
                "<REASONING>\n"
                "brief explanation\n"
                "</REASONING>"
            ),
        },
    ]

    return stream_chat(
        repair_messages,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        print_tokens=print_tokens,
    )


def classify_incidents(
    incident_description: str,
    *,
    max_tokens: int = 500,
    repair_attempts: int = 1,
    print_tokens: bool = True,
) -> dict[str, str]:
    messages = build_incident_classification_messages(incident_description)

    reply = stream_chat(
        messages,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        print_tokens=print_tokens,
    )

    parsed = parse_tagged_response(reply)
    if parsed is not None:
        return parsed

    last_reply = reply
    for _ in range(repair_attempts):
        if print_tokens:
            print("\nResponse did not match the required format. Asking model to repair...\n")

        last_reply = repair_tagged_response(
            messages,
            last_reply,
            print_tokens=print_tokens,
        )
        parsed = parse_tagged_response(last_reply)
        if parsed is not None:
            return parsed

    raise ValueError(
        "Model response did not match required tagged format after repair.\n\n"
        f"Last response:\n{last_reply}"
    )


def simple_chat(
    user_text: str,
    *,
    system_prompt: str | None = DEFAULT_CHAT_SYSTEM_PROMPT,
    max_tokens: int = 500,
    temperature: float = 0.7,
    top_p: float | None = None,
    top_k: int | None = None,
    print_tokens: bool = True,
) -> str:
    """Send a single normal chat message without structured-output constraints."""
    messages: list[dict[str, str]] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": user_text})

    return stream_chat(
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        print_tokens=print_tokens,
    )


def interactive_chat(
    *,
    system_prompt: str | None = DEFAULT_CHAT_SYSTEM_PROMPT,
    max_tokens: int = 500,
    temperature: float = 0.7,
    top_p: float | None = None,
    top_k: int | None = None,
) -> None:
    """Start a basic REPL-style chat that preserves conversation history."""
    messages: list[dict[str, str]] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    print("Interactive Talkie chat. Type 'exit', 'quit', or Ctrl-D to stop.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except EOFError:
            print()
            break

        if not user_text:
            continue

        if user_text.lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": user_text})

        print("Assistant: ", end="", flush=True)
        reply = stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            print_tokens=True,
        )

        messages.append({"role": "assistant", "content": reply})


def check_health() -> dict[str, Any]:
    response = httpx.get(f"{SERVER_URL}/health", timeout=30)
    response.raise_for_status()
    health = response.json()
    print("Health:", health)
    return health


def read_text_arg_or_file(text: str | None, file_path: str | None) -> str:
    if text and file_path:
        raise ValueError("Use either --text or --file, not both.")

    if file_path:
        return load_file(file_path)

    if text:
        return text

    # Allows: echo "hello" | python talkie_client.py chat
    if not sys.stdin.isatty():
        return sys.stdin.read()

    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Client for the Talkie streaming server.",
    )
    parser.add_argument(
        "--server-url",
        default=SERVER_URL,
        help="Talkie server URL. Defaults to TALKIE_SERVER_URL env var or the hard-coded zrok URL.",
    )

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("health", help="Check server health.")

    chat_parser = subparsers.add_parser(
        "chat",
        help="Normal free-form chat. If --text/--file/stdin is omitted, starts an interactive chat.",
    )
    chat_parser.add_argument("--text", help="User text to send.")
    chat_parser.add_argument("--file", help="Path to a text file to send as the user message.")
    chat_parser.add_argument(
        "--system",
        default=DEFAULT_CHAT_SYSTEM_PROMPT,
        help="Optional system prompt for normal chat. Use an empty string to omit.",
    )
    chat_parser.add_argument("--max-tokens", type=int, default=500)
    chat_parser.add_argument("--temperature", type=float, default=0.7)
    chat_parser.add_argument("--top-p", type=float, default=None)
    chat_parser.add_argument("--top-k", type=int, default=None)

    classify_parser = subparsers.add_parser(
        "classify",
        help="Structured incident classification with <OUTPUT>/<REASONING> validation and repair.",
    )
    classify_parser.add_argument("--text", help="Incident description to classify.")
    classify_parser.add_argument("--file", help="Path to a text/JSON file containing the incident description.")
    classify_parser.add_argument("--max-tokens", type=int, default=500)
    classify_parser.add_argument("--repair-attempts", type=int, default=1)
    classify_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print streamed tokens; only print the parsed JSON result.",
    )

    generate_parser = subparsers.add_parser(
        "generate",
        help="Raw prompt completion using /generate/stream instead of /chat/stream.",
    )
    generate_parser.add_argument("--prompt", help="Prompt text.")
    generate_parser.add_argument("--file", help="Path to a text file containing the prompt.")
    generate_parser.add_argument("--max-tokens", type=int, default=500)
    generate_parser.add_argument("--temperature", type=float, default=0.7)
    generate_parser.add_argument("--top-p", type=float, default=None)
    generate_parser.add_argument("--top-k", type=int, default=None)

    return parser


# def main() -> None:
#     global SERVER_URL

#     parser = build_parser()
#     args = parser.parse_args()
#     SERVER_URL = args.server_url.rstrip("/")

#     # Default behavior: start normal interactive chat if no subcommand is provided.
#     command = args.command or "chat"

#     if command == "health":
#         check_health()
#         return

#     check_health()

#     if command == "chat":
#         text = read_text_arg_or_file(
#             getattr(args, "text", None),
#             getattr(args, "file", None),
#         )

#         system_prompt = args.system if args.system else None

#         if text.strip():
#             print("\nAssistant:")
#             simple_chat(
#                 text,
#                 system_prompt=system_prompt,
#                 max_tokens=args.max_tokens,
#                 temperature=args.temperature,
#                 top_p=args.top_p,
#                 top_k=args.top_k,
#                 print_tokens=True,
#             )
#         else:
#             interactive_chat(
#                 system_prompt=system_prompt,
#                 max_tokens=args.max_tokens,
#                 temperature=args.temperature,
#                 top_p=args.top_p,
#                 top_k=args.top_k,
#             )
#         return

#     if command == "classify":
#         incident_description = read_text_arg_or_file(args.text, args.file)
#         if not incident_description.strip():
#             raise ValueError("Provide an incident description using --text, --file, or stdin.")

#         print("\nAssistant:")
#         parsed = classify_incidents(
#             incident_description,
#             max_tokens=args.max_tokens,
#             repair_attempts=args.repair_attempts,
#             print_tokens=not args.quiet,
#         )

#         print("\nParsed response:")
#         print(json.dumps(parsed, indent=2, ensure_ascii=False))
#         return

#     if command == "generate":
#         prompt = read_text_arg_or_file(args.prompt, args.file)
#         if not prompt.strip():
#             raise ValueError("Provide a prompt using --prompt, --file, or stdin.")

#         print("\nAssistant:")
#         stream_generate(
#             prompt,
#             max_tokens=args.max_tokens,
#             temperature=args.temperature,
#             top_p=args.top_p,
#             top_k=args.top_k,
#             print_tokens=True,
#         )
#         return

#     parser.error(f"Unknown command: {command}")

def main() -> None:
    check_health()

    sensory_description = """
Sensor observations:

1. At 09:15, air quality sensors near a hillside residential area report a sharp increase in PM2.5 and PM10 levels. The readings remain elevated for more than two hours.

2. At 09:22, a roadside CCTV camera near a canyon road shows reduced visibility and a gray-brown haze moving across the roadway. Several vehicles slow down or turn around.

3. At 09:30, a nearby weather station reports low humidity, high temperature, and sustained winds moving from southwest to northeast.

4. At 09:41, a second CCTV camera 4 km northeast reports similar visibility degradation.

5. Traffic sensors show congestion forming on roads leading away from the canyon area, while inbound traffic decreases sharply.

6. Emergency dispatch metadata shows multiple calls from nearby neighborhoods reporting unusual outdoor haze and a strong burning odor.

7. No gunshot acoustic detections are reported. No crowd panic, explosion signature, or indoor-structure-specific alarm pattern is observed.

Given these observations, infer the most likely incident type.
Choose one of: terrorist incident, wildfire, mass shooting, or not connected.
Give brief reasoning for your choice.
"""

    print("\nAssistant:")
    parsed = classify_incidents(
        sensory_description,
        max_tokens=500,
        repair_attempts=1,
        print_tokens=True,
    )

    print("\nParsed response:")
    print(json.dumps(parsed, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
