#🔍 AI Detective Game

An end-to-end AI application that lets players solve procedurally generated crime mysteries by interrogating suspects, examining evidence, and cross-referencing alibis. Powered by a fine-tuned Qwen2.5-0.5B model that runs entirely on CPU.


## What it does

You play a detective investigating one of three crime types: **murder**, **art theft**, or **missing person**. Each case is procedurally generated with 3-5 suspects, a timeline of events, physical evidence, and a hidden guilty party. You interrogate suspects, examine evidence, check alibis against the timeline, and ultimately make an accusation.

The AI handles the conversation, decides which game tools to call (interrogate, examine, check alibi, accuse), and roleplays each suspect based on their personality and whether they're guilty or innocent.

## How it works

```
Player message → FastAPI backend → Fine-tuned Qwen2.5 model
                                          ↓
                              <tool_call>{"name": "interrogate_suspect", ...}</tool_call>
                                          ↓
                          Backend parses tool call, executes against case data
                                          ↓
                           Real result fed back to model for grounded response
                                          ↓
                                  Player sees the reply
```

## Tech stack

- **Model:** Qwen2.5-0.5B-Instruct fine-tuned with LoRA (PEFT)
- **Training:** PyTorch + Hugging Face Transformers + TRL on Google Colab T4
- **Backend:** FastAPI + Pydantic + Uvicorn
- **Frontend:** Vanilla JavaScript + Tailwind CSS (single HTML file)
- **Inference:** CPU-only via Transformers + PEFT

## Project structure

```
detective-game/
├── main.py              # FastAPI entry point
├── config.py            # All settings
├── model_loader.py      # Loads base model + LoRA adapters
├── inference.py         # Model calls + tool call parsing
├── tools.py             # Game logic for each tool
├── game_state.py        # Per-session state tracking
├── routes.py            # API endpoints
├── schemas.py           # Pydantic request/response models
├── index.html           # Single-file frontend
├── cases.json           # 100 procedurally generated cases
├── game_tools.json      # Tool definitions
└── detective-model-qwen/   # Fine-tuned LoRA adapters (not in repo)
```

## Dataset

Trained on a custom dataset of **1,200 multi-turn conversations** generated from **100 unique crime cases**. Each conversation covers one game mechanic:

- 100 case briefings
- 393 suspect interrogations (guilty suspects deflect, innocent ones cooperate)
- 258 evidence examinations
- 153 alibi cross-checks
- 100 timeline reviews
- 47 hint requests
- 149 accusations (correct and incorrect)

## Training results

- **Base model:** Qwen2.5-0.5B-Instruct (494M parameters)
- **Fine-tuning method:** LoRA (rank 16, ~8.8M trainable params, 1.75% of total)
- **Training time:** ~10 minutes on free Colab T4
- **Final loss:** 0.14 (down from 2.58)
- **Validation loss:** 0.14
- **Tool-call accuracy on test prompts:** 6/8 perfect, 2/8 partial

## Running locally

### Prerequisites

- Python 3.10+
- ~2GB disk space (for Qwen base model + dependencies)

### Setup

```bash
# Clone the repo
git clone https://github.com/yourusername/detective-game.git
cd detective-game

# Install dependencies
pip install -r requirements.txt

# Download the fine-tuned LoRA adapters
# (Hosted separately because they're too big for git)
# Place them in ./detective-model-qwen/

# Start the backend
python -m uvicorn main:app --reload --port 8000
```

The first run downloads the Qwen base model (~1GB) from Hugging Face. Subsequent runs are instant.

### Play the game

1. Make sure the backend is running on `http://localhost:8000`
2. Open `index.html` in your browser (double-click, or use VS Code Live Server)
3. Click "Random case" or pick a specific case type
4. Click suspect cards to interrogate, "Check alibi" to verify an alibi, evidence cards to examine, or type commands directly
5. Evidence tells you whether it matters, not who it points to: follow it up with alibis and what witnesses saw

## API endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/start` | POST | Start a new case (optionally filter by type) |
| `/chat` | POST | Send a player message to the active session |
| `/action` | POST | A button click (interrogate, examine, alibi, timeline, hint, accuse): runs the tool directly, then the model replies |
| `/state/{session_id}` | GET | Get current game state |
| `/end/{session_id}` | DELETE | End a session |
| `/docs` | GET | Interactive Swagger API docs |

## Key technical decisions

- **Why a small model (0.5B)?** To prove that fine-tuned small models can match large models on narrow, well-scoped tasks. Runs on any laptop without GPU.
- **Why LoRA?** Trains in 10 minutes vs hours, only 8.8M parameters update vs 494M, adapters are 50MB vs 1GB.
- **Why custom synthetic data?** Real detective game data doesn't exist. Generating it lets us cover every game mechanic exactly as needed.
- **Why FastAPI + vanilla JS?** Minimal complexity. No build step. Anyone can clone and run it.
- **Why a tool-calling architecture?** The LLM handles language; the backend handles game state and "ground truth". This prevents the model from hallucinating case facts.

## What I learned

- Dataset quality matters more than parameter count for narrow tasks
- Tool-calling LLMs need clear separation between conversation and game state
- Validation loss alone doesn't capture actual model usefulness — manual testing matters
- Small models trained on synthetic data can produce reliable structured output

## License

MIT
