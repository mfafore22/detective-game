"""Main entry point for the detective game backend."""

import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import CASES_PATH, TOOLS_PATH, API_HOST, API_PORT
from model_loader import load_model
from routes import router, init_routes


def create_app() -> FastAPI:
    print("=" * 60)
    print("AI Detective Game - Backend Starting")
    print("=" * 60)

    print("\n[1/3] Loading model...")
    model, tokenizer, device = load_model()

    print("\n[2/3] Loading cases...")
    with open(CASES_PATH) as f:
        cases = json.load(f)
    print(f"  Loaded {len(cases)} cases")

    with open(TOOLS_PATH) as f:
        tools = json.load(f)
    print(f"  Loaded {len(tools)} tools")

    print("\n[3/3] Starting API server...")
    init_routes(model, tokenizer, device, cases)

    app = FastAPI(title="AI Detective Game API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)