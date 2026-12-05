import json
from analysis.pipeline import run_full_pipeline

if __name__ == "__main__":
    result = run_full_pipeline()
    print(json.dumps(result["statistics"], indent=2))