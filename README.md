# Position and Format Bias in LLM Judges (DSC 261, Group 3)

Do LLM judges change their verdict when only the **order** of two answers or their **markdown formatting**
changes, and does that cost quality under best-of-n selection? We study Qwen3 judges (0.6B-8B, thinking off and
on). Proposal: [`course/DSC261_Project_Proposal_G3.pdf`](course/DSC261_Project_Proposal_G3.pdf).

## Parts of this repository
| Folder | Part | Status |
|---|---|---|
| [`chatbot_arena/`](chatbot_arena/) | Chatbot Arena: data pipeline, judge harness, position and format bias | Final study complete: 1,000-pair position pool + 1,000-pair format pool, eight Qwen3 configurations (0.6B/1.7B BF16, 4B/8B AWQ; thinking off/on), 110,536 judge calls. [Results and reproduction](chatbot_arena/final/) · [Final PDF](chatbot_arena/final/DSC261_G3_ChatbotArena_Final.pdf) · [Results (markdown)](chatbot_arena/final/REPORT.md) |
| [`mtbench/`](mtbench/) | MT-Bench: human agreement and sensitivity | Exploratory pilot with a different format intervention (bolding the first words) and prompt; not used in the midterm results. |
| [`ultrafeedback/`](ultrafeedback/) | UltraFeedback: best-of-n selection (H3) | Final study complete: 500 prompts, six Qwen3 configurations. [Code, data and instructions](ultrafeedback/final/) · [Final PDF](ultrafeedback/final/DSC261_G3_UltraFeedback_Final.pdf) · [Reproducibility ZIP](ultrafeedback/final/UltraFeedback_Final.zip) |
| [`course/`](course/) | proposal | shared |

Each part is self-contained: open its README for setup, how to run, and results.
How to add your part: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Quick start (Chatbot Arena part, any OS, no GPU)
```bash
git clone https://github.com/shashank257/judge-bias-qwen3.git && cd judge-bias-qwen3/chatbot_arena
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash final/reproduce.sh            # final study, from saved decisions
bash scripts/reproduce_midterm.sh  # midterm pilot
```

## Data and licences
Chatbot Arena 2023 (gated; text not redistributed, restore script provided), Chatbot Arena 2025 (CC-BY-4.0),
MT-Bench human judgments (CC-BY-4.0), UltraFeedback (MIT). Models: Qwen3 checkpoints from Hugging Face.
AI usage: AI assistants helped write code and drafts; all reported numbers come from the code in this repository.
