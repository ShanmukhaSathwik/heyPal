# Emotion-Aware Conversational Voice Agent

Team 06, DTSC 5082, University of North Texas, Fall 2026.

This is a voice agent that listens to how you sound, not just what you say. It keeps a running mood over the whole conversation instead of reacting to each sentence, and it remembers a few facts you tell it so it can pick them up in a later session. The idea behind it is simple: one angry sentence shouldn't change how the agent talks to you, but three sad ones in a row should.

The accompanying paper ("Mood, Not Moments") and the project video are submitted separately. The video link is in the submission comment.

## How it works

Each turn goes through the same fixed steps. Code makes every decision. The language model only writes the words.

1. **Consent and crisis check.** Nothing is recorded or stored without consent. A keyword check runs right after speech-to-text. If it matches, the agent skips everything else and gives a fixed safe reply that points to 988.
2. **Speech to text.** Whisper (large-v3-turbo on the GPU).
3. **Emotion from the voice.** A fine-tuned HuBERT-large model reads the audio only, never the transcript, and returns probabilities for neutral, happy, angry and sad.
4. **Abstain when unsure.** If the model's top probability is below 0.64, the turn is treated as unclear: the mood holds, and after two unclear turns in a row the agent asks how you are instead of guessing.
5. **Mood state.** `MoodManagerV2` smooths the four probabilities across turns (0.7 × previous mood + 0.3 × this turn). A new tone is only adopted after it holds above 0.5 for two turns in a row. The result is one of four strategies: validate, calm, encourage or neutral.
6. **Memory.** Facts are pulled out of what the user said (never out of the agent's reply), stored in a local Chroma database with MiniLM embeddings, and retrieved by similarity. Users can see and delete what is stored.
7. **Reply.** A local Qwen3-8B (4-bit) gets the strategy and the retrieved facts, and nothing else. It never sees the emotion label or the probabilities. If it fails, a Gemini fallback or a template takes over.
8. **Voice.** CSM-1B speaks the reply with one Expresso voice and one reference clip per strategy. This model is used as is, not fine-tuned.

Every turn is written to a JSON log with the probabilities, confidence, mood scores, the reason for the chosen strategy and the exact prompt, so you can check why the agent answered the way it did.

## Results

All numbers come from the files in `results/`.

| What we tested | Result | File |
|---|---|---|
| Classical baselines on RAVDESS (3 classes, unseen speakers) | Random Forest 0.625, XGBoost 0.719 accuracy | `results/metrics/model_comparison.csv` |
| Fine-tuned HuBERT-large, 4 classes, unseen speakers | CREMA-D 0.750 accuracy (macro-F1 0.745); RAVDESS 0.715 (macro-F1 0.676) | `results/metrics/ser_finetune_test_gpu_24gb_20261112_1500.csv` |
| Same model on our own recorded voice (32 clips) | 12 of 32 correct. The bar we set beforehand was 22, so it failed. | `results/metrics/my_voice_v3_ser_eval.csv` |
| Mood smoothing vs reacting to each turn (1,000 simulated conversations built from real RAVDESS clips, 4 speakers) | Mode switches: 4.55 vs 1.41. Overreacted to a single angry turn: 92.4% vs 2.9%. Detected sustained distress: 99.3%. | `results/metrics/rq1_summary.json` |
| Emotion-weighted memory retrieval vs similarity only (45 queries) | Weighting hurt: MRR 0.876 vs 0.978. The agent uses similarity only. | `results/metrics/rq2_summary.csv` |
| Whisper large-v3-turbo on 24 RAVDESS clips | Word error rate 0.049 | `results/metrics/asr_ravdess_whisper-large-v3-turbo.csv` |
| Live agent on the project GPU (RTX 5000 Ada, 32 GB) | Median turn 25.1 s, median time to first audio 6.55 s | `session2_terminal.txt` |

Two things to keep in mind when reading these. The mood result is a simulation on scripted label sequences, not a user study. And the emotion model does not work well on our own voices yet, which is why the live agent mostly stayed in the neutral strategy during our recorded demos.

## Repository layout

```
scripts/        core pipeline: mood, memory, safety, fact extraction, reply prompts,
                baselines, and the experiment scripts behind each result
gpu/            the GPU build: ASR, emotion model, LLM, CSM voice, live agent,
                the localhost server, fine-tuning script, config (gpu_config.yaml)
gpu/web/        the browser page (microphone, consent screen, memory list, debug panel)
tests/          pytest tests, plus tests/web/audio.test.mjs for the browser audio code
data/           small files only: manifests, actor splits, and the memory test sets
checkpoints/    the XGBoost baseline model (about 1 MB); the fine-tuned HuBERT model is not included
results/        metrics (CSV/JSON) and figures behind the numbers above
session*.txt    terminal logs from the two GPU sessions
```

## Setup

Developed on Windows with Python 3.12. The commands below are PowerShell.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
pip install -r requirements.txt
```

For the GPU parts, install a CUDA build of PyTorch first (we used 2.11.0+cu128), then:

```powershell
pip install -r gpu\requirements_gpu.txt
```

Copy `.env.example` to `.env` and fill in what you need. `GEMINI_API_KEY` is only for the Gemini fallback. `HF_TOKEN` is only needed to download `sesame/csm-1b`, which requires accepting its license on Hugging Face. The full GPU-machine walkthrough is in `gpu/SETUP_GPU.md`. It was written for our own machines, so its example paths (such as `F:\projects\...`) are ours; change them to match yours.

## Running it

No models or GPU needed for these two:

```powershell
python scripts\mood_manager.py --demo-v2         # prints a 12-turn mood trace
python gpu\server.py --stub                      # fake agent; open http://127.0.0.1:8765/?user=demo
```

Tests:

```powershell
pytest tests --ignore=tests\test_server.py
```

`tests\test_server.py` is slow, and a failing test in it can hang the run, so it is left out of the command above. Run it on its own if you want it. Without the RAVDESS and CREMA-D audio in `data/raw`, `test_bench_gpu.py` fails on one check that reads those files, and a few other tests that need audio or models are skipped.

With a GPU and the models downloaded:

```powershell
python gpu\server.py --preset gpu_24gb           # the real agent behind the same browser page
```

The server only listens on localhost unless you pass `--allow-remote`.

## Data

The audio is not in this repository. To rebuild the emotion model you need two public datasets:

- RAVDESS (Zenodo), placed under `data/raw/Actor_*`
- CREMA-D, placed under `data/raw/crema_d/AudioWAV`

`data/manifests/ser_4class.csv` lists the exact files and splits we used, and `data/splits/` holds the speaker splits. The voice for the agent comes from the Expresso dataset (Meta). Our own test recordings (`my_voice_v3`) contain a team member's voice and are not included. The CSV with their per-clip results is in `results/metrics/`.

To repeat the main experiments, the scripts are `scripts/train_baseline.py`, `scripts/plot_mood_real.py` and `scripts/rq1_speaker_ci.py` (mood), `scripts/run_rq2_eval.py` (memory), `scripts/abstain_curve_t3.py` (abstain threshold), `gpu/finetune_ser.py` (emotion model) and `scripts/eval_my_voice_v3.py` (own-voice test). The config for each is in `gpu/gpu_config.yaml`.

## Known limitations

- **Emotion on new voices is the weak point.** 12 of 32 on our own recordings (angry 0 of 8, read as happy; sad often read as neutral). Accents outside the training data, including Indian English, are likely to do worse. The next step is retraining on consented student recordings.
- **The crisis check is a keyword list.** It will miss anything not on the list. There is also no age check, no break reminders, no clinician review and no handoff to a human.
- **No login.** The memory page identifies a user by the `?user=` name in the address, so anyone with access to the page can see that user's facts. It is meant for localhost only. A deleted fact's text can stay in older log lines until "Delete all" is used.
- **Voice is slow.** Median 25 s per turn, most of it CSM-1B. Barge-in settings are untuned starting values.
- **The mood result is simulated** from real RAVDESS clips with fixed settings. It is not a user study, and we have not compared against other products.
- **Memory is emotion-annotated, not emotion-gated.** Weighting retrieval by emotion lowered accuracy in our test, so the shipped version retrieves by similarity only.
- **XGBoost is the CPU baseline** and its numbers differ slightly from the poster (0.719 here, 0.729 on the poster) because the Python environment changed.

## Credits

Team 06: Nithin, Sathwik, Sid and Soumith. Instructor: Dr. Whitworth.

Built with RAVDESS, CREMA-D, Expresso, Whisper, HuBERT (`superb/hubert-large-superb-er`), Qwen3-8B, CSM-1B (Sesame), Chroma and Silero VAD.

Note: developed with AI coding assistance (Claude Code). Every number above comes from the files in `results/`.
