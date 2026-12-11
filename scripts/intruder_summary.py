"""Reproduce the original human and model summaries from disclosure-minimized counts."""
import json
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parents[1]
def main():
    d=ROOT/"data/intruder"
    z=json.loads((d/"human_pooled_counts.json").read_text())
    n,q=z["participants"],z["questions"]
    acc=z["correct"]/(n*q)
    agreement=z["agreeing_rater_pairs_sum"]/(q*n*(n-1)/2)
    print(f"Human: {z['correct']}/{n*q} = {100*acc:.2f}%; median individual accuracy: "
          f"{100*median(z['middle_two_correct_counts'])/q:.2f}%; pairwise agreement: "
          f"{100*agreement:.2f}%; free-marginal kappa: {(agreement-.25)/.75:.3f}.")
    for model,s in json.loads((d/"model_item_scores.json").read_text()).items():
        print(f"{model}: {sum(s)}/{len(s)} = {100*sum(s)/len(s):.1f}%")
if __name__=="__main__":main()
