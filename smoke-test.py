#!/usr/bin/env python3
"""Szybki test działania Bocian-35B-A3B na vLLM:
1. Generowanie po polsku + pomiar tok/s
2. Test QA na bazie tekstu (weryfikacja braku halucynacji)
3. Test wywołania narzędzia (OpenAI tool calling)
"""
import argparse
import json
import time
import urllib.request


def call(url: str, payload: dict) -> tuple[dict, str, int, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ctok = data.get("usage", {}).get("completion_tokens", 0)
    choice = data["choices"][0]
    return choice["message"], choice.get("finish_reason", ""), ctok, dt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8017/v1")
    parser.add_argument("--model", default="bocian")
    args = parser.parse_args()

    # 1. Polski tekst + tok/s
    msg, fin, ctok, dt = call(args.base, {
        "model": args.model,
        "messages": [{"role": "user", "content": "Wyjaśnij krótko w 3 zdaniach po polsku, czym jest Docker i dlaczego jest przydatny."}],
        "max_tokens": 140,
        "temperature": 0.6,
        "top_p": 1.0,
        "min_p": 0.1,
    })
    print(f"[1] Polski tekst ({ctok} tok w {dt:.2f}s = {ctok/dt:.1f} tok/s, finish={fin}):")
    print(f"    {msg.get('content')}\n")

    # 2. Grounded QA (brak halucynacji)
    msg, fin, ctok, dt = call(args.base, {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Odpowiadaj wyłącznie na podstawie podanego tekstu. Jeśli informacji nie ma w tekście, napisz wprost, że brak takiej informacji."},
            {"role": "user", "content": "Tekst: Firma PolTech sp. z o.o. z siedzibą w Poznaniu zatrudnia 47 pracowników i uruchomiła nowy system rozliczeniowy w marcu 2025 roku. Pytania: 1) Ilu pracowników zatrudnia PolTech? 2) Kiedy uruchomiono system? 3) Kto jest prezesem firmy?"},
        ],
        "max_tokens": 160,
        "temperature": 0.2,
    })
    print(f"[2] Grounded QA ({ctok} tok w {dt:.2f}s = {ctok/dt:.1f} tok/s, finish={fin}):")
    print(f"    {msg.get('content')}\n")

    # 3. Tool calling
    msg, fin, ctok, dt = call(args.base, {
        "model": args.model,
        "messages": [{"role": "user", "content": "Sprawdź kurs euro w NBP na dzisiaj."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_nbp_rate",
                "description": "Pobiera aktualny kurs waluty z NBP.",
                "parameters": {
                    "type": "object",
                    "properties": {"currency": {"type": "string", "description": "Kod waluty ISO, np. EUR, USD"}},
                    "required": ["currency"],
                },
            },
        }],
        "max_tokens": 128,
        "temperature": 0.0,
    })
    print(f"[3] Tool calling ({ctok} tok w {dt:.2f}s = {ctok/dt:.1f} tok/s, finish={fin}):")
    print(f"    {json.dumps(msg.get('tool_calls'), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
