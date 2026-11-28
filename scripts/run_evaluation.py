"""Run deterministic evaluation suites and print a report: python -m scripts.run_evaluation"""

import asyncio
import json

from src.evaluation.suites import run_all


async def main() -> None:
    results = await run_all()
    for r in results:
        print(f"{r.suite:22s} {r.metric:26s} {r.score:.2f}")
    print(json.dumps({f"{r.suite}.{r.metric}": r.score for r in results}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
