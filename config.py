"""All settings in one place: file paths, limits and the models."""
from pathlib import Path

FOLDER = Path(__file__).parent
PROBLEMS_PATH = FOLDER / "data" / "problems.json"
SKILLS_DIR = FOLDER / "skills"
RESULTS_DIR = FOLDER / "results"

# the agent loop
MAX_STEPS = 10            # model calls per question; for multi-part problems the eval adds 3 per extra part
MAX_TOKENS = 8000         # longest reply the model may write
MATH_SECONDS = 20        # sympy can run for ever on a hard equation: stop it after this
# web_search only looks at olympiad sites (a search for "IPhO" also finds a restaurant)
SEARCH_DOMAINS = ["olimpicos.net", "ipho-unofficial.org", "hkpho.phys.ust.hk", "github.com",
                  "artofproblemsolving.com"]
TOLERANCE = 0.02          # check_answer accepts 2% (or the rounding of the official value, if larger)

# the eval
BUDGET_USD = 2.0          # the eval stops when this much is spent; raise it with --budget

# models: each is pinned to one provider so runs stay comparable
DEFAULT_MODEL = "openai/gpt-4.1-mini"
MODELS = {
    "openai/gpt-4o-mini":  {"provider": "openai", "reasoning": False},
    "openai/gpt-4.1-mini": {"provider": "openai", "reasoning": False},
    "openai/gpt-6.1-sol":  {"provider": "openai", "reasoning": True},    
}
