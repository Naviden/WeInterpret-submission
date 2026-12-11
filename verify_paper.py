"""Verify the bundled journal results without network, model weights or API keys."""
from pathlib import Path
import os
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
def main():
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for args in (["reproduce.py","--table","all"],["extra_analysis/reproduce.py","--repo",".","--diagnostics-only"],
                 ["-m","coordinate_specificity.reproduce","--table","appendix"],["-m","coordinate_specificity.replay"],
                 ["text_results/reproduce.py"],["scripts/intruder_summary.py"]):
        subprocess.run([sys.executable,*args],cwd=ROOT,env=env,check=True)
    print("\nAll offline reviewer checks completed.")
if __name__=="__main__":main()
