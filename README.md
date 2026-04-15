# Build Your Own Data Factory

**AI Agents That Generate and Validate Data**

Hands-workshop for [Barnard College's Computational Science Center](https://csc.barnard.edu/) on building a two-agent pipeline that generates synthetic healthcare data and iteratively improves it:

1. **Structured outputs** — Make LLMs return typed, validated data (not prose)
2. **Generator agent** — Create realistic patient visit records from a Pydantic schema
3. **Validator agent** — Compare generated data against real federal health statistics (HRSA UDS)
4. **Feedback loop** — Deterministic distribution correction + AI qualitative review, applied iteratively

By the end, you'll have a working pipeline that takes synthetic data from ~25% distribution match to ~85%+ in 3 iterations.

## Quick Start

**Option 1: Google Colab (recommended)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shayantist/DataFactory-Barnard-CSC/blob/main/notebook.ipynb)

**Option 2: Local Jupyter**

```bash
git clone https://github.com/shayantist/DataFactory-Barnard-CSC.git
cd DataFactory-Barnard-CSC
pip install litellm pydantic pandas matplotlib
jupyter notebook notebook.ipynb
```

## What You'll Need

- **Python + Jupyter/Colab experience** (basic). No AI/ML background needed.
- **An API key** for one of these providers (one will be provided at the workshop):

| Provider | Model | Cost | Get a key |
|----------|-------|------|-----------|
| **OpenAI** | `gpt-5-nano` | ~$0.10/M input tokens | [platform.openai.com](https://platform.openai.com) |
| **Google Gemini** | `gemini-3-flash-preview` | Free tier | [aistudio.google.com](https://aistudio.google.com) |
| **Groq** | `qwen3-32b` | Free tier | [console.groq.com](https://console.groq.com) |

## Workshop Structure (2 hours)

| Section | Time | What happens |
|---------|------|-------------|
| **Talk** | ~30 min | Background on synthetic data, the speaker's research, and the motivation for the workshop |
| **Notebook walkthrough** | ~60 min | Guided walkthrough of the notebook (below) |
| **Free work** | ~30 min | Try other domains, build your own schema, experiment with models |

### Notebook Walkthrough Breakdown

| Section | Time | What happens |
|---------|------|-------------|
| Setup & demo | ~12 min | Install, API key, structured output "aha" moment |
| Part 1: Schema design | ~10 min | Define a patient visit schema with Pydantic |
| Part 2: Generator agent | ~15 min | Generate records, build a dataset |
| Part 3: Analysis | ~18 min | Compare distributions to real HRSA federal data |
| Part 4: Feedback loop | ~25 min | Deterministic correction + AI review across 3 iterations |
| Wrap-up | ~5 min | What you built, where these techniques show up |

## Repo Structure

```
DataFactory-Barnard-CSC/
├── notebook.ipynb                      # Main workshop notebook
├── data/
│   └── healthcare_synthetic.csv        # 100 pre-generated patient records (GPT-5-nano)
├── scripts/
│   └── pregenerate_data.py             # Script used to generate the CSV
├── docs/
│   └── talking_points.md               # Instructor talking points (not student-facing)
├── README.md
├── LICENSE                             # MIT
└── .gitignore
```

## Key Concepts

**Why structured outputs?** Most people use LLMs for chat. But you can force them to return typed data — JSON matching an exact schema. This is the foundation of tool calling, data extraction, and agent systems.

**Why synthetic data?** When real data is private (medical records), expensive to label (clinician time), or doesn't exist yet (new product). Your ML model needs test data that matches a target population.

**Why a feedback loop?** LLMs have default biases — they generate roughly uniform distributions unless told otherwise. The feedback loop uses code-computed corrections (not AI opinions) to steer distributions toward real-world targets, while an AI reviewer catches qualitative issues (implausible field combinations) that numbers can't.

**Reference data:** Distribution targets come from the [HRSA Uniform Data System (UDS)](https://data.hrsa.gov/tools/data-reporting/program-data/national) — federal data on 31M+ patients across 1,400+ community health centers nationwide.