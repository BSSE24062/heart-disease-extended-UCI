"""Group 3 - Heart Disease (UCI). Runs Stages 1-4 and checks the library whitelist."""
import ast, glob, os
import pandas as pd
from stage1_data import run_stage1
from stage2_ga import run_stage2
from stage3_classical import run_stage3
from stage4_mlp import run_stage4

HERE = os.path.dirname(os.path.abspath(__file__))
print("=== STAGE 1 ==="); d = run_stage1()
print("\n=== STAGE 2 ==="); mask, names, ga = run_stage2(d, HERE)
print("\n=== STAGE 3 ==="); s3 = run_stage3(d, mask, d["names"])
print("\n=== STAGE 4 ==="); res, best = run_stage4(d, mask, s3, HERE)

print("\n=== TEST-SET COMPARISON ===")
print(pd.DataFrame({k: v["metrics"] for k, v in res.items()}).T.round(3).to_string())

