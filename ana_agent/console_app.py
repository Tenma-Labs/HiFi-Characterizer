# ana_agent/console_app.py
from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import Optional

from .config import load_settings
from .prompts import load_prompt_bundle
from .llm import build_llm
from .vectorstore import load_or_create_store
from .chains import ChainDeps, build_ana_chain


def _new_log_path(logs_dir: Path) -> Path:
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_dir / f"ana_console_{ts}.txt"


def _append_log(path: Path, user_text: str, ana_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"USER: {user_text}\n")
        f.write(f"ANA: {ana_text}\n\n")


async def _ainput(prompt: str) -> str:
    # input() is blocking; run it in a thread so the event loop stays healthy.
    return await asyncio.to_thread(input, prompt)


async def main() -> None:
    settings = load_settings()
    bundle = load_prompt_bundle(settings)

    llm_bundle = build_llm(settings)
    retriever = None

    if settings.use_rag:
        vs = load_or_create_store(settings)
        retriever = vs.retriever

    deps = ChainDeps(llm=llm_bundle.chat, retriever=retriever)
    run_turn = build_ana_chain(deps, bundle)

    log_path = _new_log_path(settings.logs_dir)

    print("Ana (console) — type /exit to quit. Type /debug to toggle debug.\n")
    print(f"specs: {settings.behavior_file} | {settings.character_file}")
    print(f"rag: {'ON' if settings.use_rag else 'OFF'}")
    print(f"log: {log_path}\n")

    debug = False

    while True:
        user_text = (await _ainput("you> ")).strip()

        if not user_text:
            continue

        if user_text.lower() in {"/exit", "/quit", "exit", "quit"}:
            print("bye.\n")
            break

        if user_text.lower() == "/debug":
            debug = not debug
            print(f"(debug = {debug})\n")
            continue

        try:
            result = await run_turn(user_text)
            print(f"ana> {result.final}\n")
            _append_log(log_path, user_text, result.final)

            if debug:
                if result.retrieved_snippets:
                    print("---- retrieved ----")
                    for i, s in enumerate(result.retrieved_snippets, 1):
                        print(f"[{i}] {s[:400].strip()}{'...' if len(s) > 400 else ''}")
                    print()

                print("---- draft ----")
                print(result.draft)
                print("\n---- guardrailed ----")
                print(result.guardrailed)
                print()

        except Exception as e:
            # Keep the console session alive no matter what.
            print("ana> (error) i had an internal problem. check the console/log.\n")
            _append_log(log_path, user_text, f"[ERROR] {repr(e)}")


if __name__ == "__main__":
    asyncio.run(main())
