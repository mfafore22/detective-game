"""Configuration for the detective game backend."""

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "./detective-model-qwen"
CASES_PATH = "./cases.json"
TOOLS_PATH = "./game_tools.json"

# Model generation settings
MAX_NEW_TOKENS = 300
TEMPERATURE = 0.7
TOP_P = 0.9

# Context window: how many past turns (player message + any tool call/result +
# reply) to show the model. Tool turns are 4 messages, so keep this small on CPU.
MAX_HISTORY_TURNS = 4

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000