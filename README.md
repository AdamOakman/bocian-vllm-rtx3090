# Bocian-35B-A3B (S 1.01) na RTX 3090

Gotowa konfiguracja do uruchomienia polskiego modelu **[localhost-pl/Bocian-35B-A3B](https://huggingface.co/localhost-pl/Bocian-35B-A3B)** (**Bocian S 1.01**, NVFP4 W4A4) w **vLLM** na pojedynczej karcie **NVIDIA RTX 3090 (24 GB, Ampere SM86)** z **MTP=1**, działającym trybem rozumowania (`reasoning_effort=low`) i kontekstem do **416K** (lub **288K z włączoną wizją**).

## Szybki start

> **Wymagania:** **Linux** lub **Windows + WSL2** z **Dockerem** i obsługą GPU (**NVIDIA Container Toolkit**). Nie potrzebujesz lokalnego Pythona ani `huggingface-cli`.
>
> **Ważne dla Windows (WSL2):** repozytorium i wagi modelu **muszą znajdować się w systemie plików Linuxa** (np. `~/bocian-vllm-rtx3090`), a **nie** na dysku Windowsa (`/mnt/c`, `/mnt/d` itd.) — w przeciwnym razie ładowanie wag przez mostek 9P będzie wielokrotnie wolniejsze.

### Opcja 1: Linux lub otwarty terminal WSL2

```bash
cd ~ && git clone https://github.com/AdamOakman/bocian-vllm-rtx3090.git && cd bocian-vllm-rtx3090
./setup.sh            # buduje obraz, pobiera wagi (~42 GB), kwantyzuje MTP (NVFP4) i embed_tokens (INT8)
./launch-rtx3090.sh   # uruchamia OpenAI API na http://127.0.0.1:8017/v1 (model: bocian)
```

### Opcja 2: Windows (PowerShell / CMD przez `wsl`)

```powershell
wsl bash -c "cd ~ && git clone https://github.com/AdamOakman/bocian-vllm-rtx3090.git"
wsl bash -c "~/bocian-vllm-rtx3090/setup.sh"
wsl bash -c "~/bocian-vllm-rtx3090/launch-rtx3090.sh"
```

---

## Zmierzone metryki (1× RTX 3090, WSL2 + Windows 11, Bocian S 1.01)

Wszystkie pomiary wykonane na **Bocian S 1.01** (`MTP=1` NVFP4, `embed_tokens` INT8, `NVFP4 KV`, `reasoning_effort=low`, `temperature=0.6`, `min_p=0.1`, `top_p=1.0`, z pulpitem Windows ~1.5 GiB w tle):

| Tryb | Wagi w VRAM | Maks. kontekst (pula NVFP4 KV) | Zajęty VRAM | Prędkość (krótkie / długie odpowiedzi) |
|---|---|---|---|---|
| **`./launch-rtx3090.sh`** *(tekst-only, domyślny)* | `20.03 GiB` | **416K** (`425 984` / pula `440 996` tok) | `23.5 / 24.0 GiB` | **144 tok/s** / **173 tok/s** |
| `VISION=1 ./launch-rtx3090.sh` *(wizja `image:4`)* | `20.88 GiB` | **288K** (`294 912` / pula `310 998` tok) | `23.4 / 24.0 GiB` | **118–137 tok/s** / **153–157 tok/s** |

- **Jakość i stabilność:** w S 1.01 działa czysty podział `reasoning` / `content` / `tool_calls` (tool calling ~**93 tok/s**), długie odpowiedzi kończą się czystym `finish=stop` bez ucinania, a testy tłumaczenia HTML (EN → PL) i grounded QA przechodzą bez halucynacji; na tej samej konfiguracji vLLM przetestowano też długi kontekst **44K tokenów** (Needle-in-a-Haystack: **6/6** faktów + **2/2** odrzucone pytania-pułapki, 0 halucynacji).
- **Sampling i reasoning:** zalecane `temperature=0.6`, `min_p=0.1`, `top_p=1.0`. Domyślny poziom myślenia to **`low`** (`REASONING_EFFORT=low`); można go zmienić w zapytaniu (`chat_template_kwargs.reasoning_effort`: `low` / `high` / `xhigh`, lub `enable_thinking: false`) albo przy starcie (`REASONING_EFFORT=high|xhigh|off ./launch-rtx3090.sh`).

---

## Wymagania

- **GPU:** RTX 3090 (24 GB, SM86) lub inna karta 24 GB+ (3090 Ti / 4090 / A5000).
- **RAM:** min. **32 GB** (wagi PLE/Engram ~19.4 GB są odciążane na dysk przez `--engram-config.disk_offload true`).
- **Dysk:** ~**45 GB** na model + ~**15 GB** na bazowy obraz `vllm/vllm-openai:nightly`. W WSL2 trzymaj repo i wagi w systemie plików Linuxa (`/home/...`), nie na `/mnt/c`.

---

## Co naprawia to repo (dlaczego nie czysty vLLM)

- **Poprawny tekst na RTX 3090 ([`apply_nvfp4_act_sat.py`](vllm-patch/apply_nvfp4_act_sat.py)):** Bocian był trenowany w NVFP4 (W4A4), którego karty Ampere nie wspierają sprzętowo. Patch dodaje wymagane przycinanie aktywacji oraz naprawia ładowanie warstwy `lm_head` (FP8), dzięki czemu model nie generuje zepsutego tekstu.
- **Maksymalizacja kontekstu na 24 GB ([`quantize_mtp_nvfp4.py`](quantize_mtp_nvfp4.py), [`quantize_embed_int8.py`](quantize_embed_int8.py)):** opcjonalna kwantyzacja MTP (do NVFP4) i `embed_tokens` (do INT8) wykonana wyłącznie po to, by zwiększyć dostępne okno kontekstu do **416K** (lub **288K** z wizją) — oszczędza ~1.6 GiB VRAM bez utraty jakości. Można ją pominąć (`SKIP_MTP_QUANT=1` / `SKIP_EMBED_QUANT=1`), a rozmiar kontekstu i bufora KV nadpisać zmiennymi `CTX` (`MAX_LEN`) i `KV_MEM`, np. `CTX=262144 KV_MEM=2500000000 ./launch-rtx3090.sh`.
- **Stabilność na WSL2:** automatycznie wyłącza problematyczny na WSL2 alokator VMM (`expandable_segments:False`), zapobiegając błędowi sterownika CUDA blisko limitu 24 GB VRAM.

---

## Przydatne opcje

```bash
# Masz już wagi w innym katalogu (tylko build + kwantyzacja MTP i embed_tokens):
SKIP_DOWNLOAD=1 MODEL_DIR=/sciezka/do/Bocian-35B-A3B ./setup.sh
MODEL_DIR=/sciezka/do/Bocian-35B-A3B ./launch-rtx3090.sh

# Włączenie wizji (do 4 obrazów na prompt, kontekst 288K):
VISION=1 ./launch-rtx3090.sh

# Większy zapas VRAM pod pulpit Windows (mniejszy kontekst):
CTX=327680 KV_MEM=2900000000 ./launch-rtx3090.sh
VISION=1 CTX=229376 KV_MEM=2100000000 ./launch-rtx3090.sh

# Start w tle / inny port / zatrzymanie:
PORT=8018 ATTACH=0 ./launch-rtx3090.sh
docker rm -f bocian-rtx3090
```

*(Wciśnięcie `Ctrl+C` w oknie logów tylko odłącza podgląd — kontener działa dalej w tle.)*

## Przykładowa konfiguracja `omp`

Fragment do dodania w `~/.omp/agent/models.yml` (na Windows: `%USERPROFILE%\.omp\agent\models.yml`):

```yaml
providers:
  bocian-rtx3090:
    baseUrl: "http://127.0.0.1:8017/v1"
    api: "openai-completions"
    apiKey: "sk-local"
    compat:
      supportsDeveloperRole: false
      supportsReasoningEffort: true
    models:
      - id: "bocian"
        name: "Bocian S 1.01 35B-A3B (RTX 3090, NVFP4-KV, MTP=1)"
        reasoning: true
        reasoningEffort: "low"
        input:
          - text
          # - image       # odkomentuj przy VISION=1
        contextWindow: 425984   # 294912 przy VISION=1
        thinking:
          mode: effort
          minLevel: low
          maxLevel: xhigh
          defaultLevel: low
        reasoningEffortMap:
          low: low
          medium: high
          high: high
          xhigh: xhigh
        compat:
          thinkingFormat: "qwen"
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        extraBody:
          temperature: 0.6
          top_p: 1.0
          min_p: 0.1
```

## Licencja i źródła

Apache-2.0 ([`LICENSE`](LICENSE)). Model: [localhost-pl/Bocian-35B-A3B](https://huggingface.co/localhost-pl/Bocian-35B-A3B) | referencyjne repo: [localhost-pl-ai-lab/bocian](https://github.com/localhost-pl-ai-lab/bocian) | silnik: [vLLM](https://github.com/vllm-project/vllm).

*Ten plik README został wygenerowany przez model Gemini Neon.*
