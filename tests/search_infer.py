import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

with open("inference.py", "r") as f:
    for idx, line in enumerate(f, 1):
        if "infer" in line.lower() and ("preset" in line.lower() or "args.infer" in line.lower() or "add_argument" in line.lower()):
            print(f"{idx}: {line.strip()}")
