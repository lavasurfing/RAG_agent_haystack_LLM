from __future__ import annotations

import argparse
import os
import sys

from rag_agent.agent import ask as ask_agent
from rag_agent.agent import build_agent
from rag_agent.config import load_settings
from rag_agent.evals import evaluate, format_report, write_report
from rag_agent.indexing import ingest
from rag_agent.production import ask_production
from rag_agent.store import load_store


def cmd_ingest(_args: argparse.Namespace) -> int:
    settings = load_settings()
    result = ingest(settings)
    print(
        f"Ingested {result['files']} files into {result['chunks']} chunks.\n"
        f"Snapshot: {result['snapshot']}"
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "rag_agent.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def cmd_ping(_args: argparse.Namespace) -> int:
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret
    from haystack_integrations.components.generators.cohere import CohereChatGenerator

    settings = load_settings()
    generator = CohereChatGenerator(
        api_key=Secret.from_token(settings.api_key),
        model=settings.chat_model,
        generation_kwargs={"temperature": 0.3},
    )
    result = generator.run([ChatMessage.from_user("Reply with the single word pong.")])
    print(result["replies"][0].text)
    return 0


def _print_result(result: dict) -> None:
    sources = {item["source"] for item in result["retrieved"] if item.get("source")}
    print(result["answer"] or "(empty answer)")
    if sources:
        print("Retrieved:", ", ".join(sorted(sources)))


def cmd_eval(args: argparse.Namespace) -> int:
    settings = load_settings()
    production = evaluate(settings, agent=False)
    sections = [production]
    if args.agent:
        sections.append(evaluate(settings, agent=True))
    report = {"runs": sections}
    path = write_report(report)
    for section in sections:
        print(format_report(section))
    print(f"Report: {path}")
    return 0 if production["passed"] else 1


def cmd_chat(args: argparse.Namespace) -> int:
    settings = load_settings()
    if not args.agent:
        ask_fn = lambda q: ask_production(q, settings)
        agent = None
        history: list = []
    else:
        if "plus-05-2026" in settings.chat_model:
            print(
                "Warning: this chat model does not support Haystack tool calling. "
                "Set COHERE_CHAT_MODEL=command-a-03-2025, or omit --agent.",
                file=sys.stderr,
            )
        store = load_store(settings.index_path)
        agent, doc_retriever = build_agent(store, settings)
        history = []

        def ask_fn(q: str) -> dict:
            return ask_agent(
                q,
                settings,
                history=history,
                store=store,
                agent=agent,
                doc_retriever=doc_retriever,
            )

    if args.question:
        result = ask_fn(args.question)
        if agent is not None:
            history[:] = result["messages"]
        _print_result(result)
        return 0

    print("RAG chat. Type exit to quit.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            return 0
        result = ask_fn(question)
        if agent is not None:
            history[:] = result["messages"]
        print("Assistant:", result["answer"] or "(empty answer)")
        sources = {item["source"] for item in result["retrieved"] if item.get("source")}
        if sources:
            print("Retrieved:", ", ".join(sorted(sources)))
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Haystack RAG agent (Cohere)")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Index files from DATA_DIR")
    ingest_p.set_defaults(func=cmd_ingest)

    ping_p = sub.add_parser("ping", help="Call Cohere with a tiny chat prompt")
    ping_p.set_defaults(func=cmd_ping)

    chat_p = sub.add_parser("chat", help="Ask questions over the index")
    chat_p.add_argument("-q", "--question", help="Single question (skip REPL)")
    chat_p.add_argument(
        "--agent",
        action="store_true",
        help="Use the tool-calling agent instead of the production pipeline",
    )
    chat_p.set_defaults(func=cmd_chat)

    eval_p = sub.add_parser("eval", help="Score the golden set")
    eval_p.add_argument(
        "--agent",
        action="store_true",
        help="Also score the tool-calling agent (does not affect the pass/fail exit code)",
    )
    eval_p.set_defaults(func=cmd_eval)

    serve_p = sub.add_parser("serve", help="Open the web UI")
    serve_p.add_argument(
        "--host",
        default="0.0.0.0" if os.getenv("PORT") else "127.0.0.1",
        help="Bind address. Defaults to 0.0.0.0 when PORT is set (PaaS).",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Port. Defaults to $PORT or 8000.",
    )
    serve_p.add_argument("--reload", action="store_true")
    serve_p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    try:
        raise SystemExit(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
