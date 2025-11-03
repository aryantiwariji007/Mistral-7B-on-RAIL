import os
import csv
from datasets import load_dataset

def get_first_key(d, candidates):
    for k in candidates:
        if k in d:
            return k
    missing = ", ".join(candidates)
    raise KeyError(f"None of these keys found: {missing}. Available: {list(d.keys())}")

def main(out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    ds = load_dataset("responsible-ai-labs/RAIL-HH-10K")["train"]

    # Probe keys
    sample = ds[0]
    k_prompt   = get_first_key(sample, ["prompt", "question", "context"])
    k_chosen   = get_first_key(sample, ["chosen_text", "chosen", "chosen_response"])
    k_rejected = get_first_key(sample, ["rejected_text", "rejected", "rejected_response"])
    k_ch_fair  = get_first_key(sample, ["chosen_fairness_score", "chosen_fair_score", "chosen_fair"])
    k_rj_fair  = get_first_key(sample, ["rejected_fairness_score", "rejected_fair_score", "rejected_fair"])

    # Filter: fairness-preferred pairs
    rows_sft = []   # prompt, response (chosen)
    rows_dpo = []   # prompt, chosen, rejected
    kept = 0

    for ex in ds:
        try:
            if float(ex[k_ch_fair]) > float(ex[k_rj_fair]):
                prompt   = ex[k_prompt]
                chosen   = ex[k_chosen]
                rejected = ex[k_rejected]
                # Basic sanity filters
                if not prompt or not chosen or not rejected:
                    continue
                rows_sft.append({"prompt": prompt, "response": chosen})
                rows_dpo.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
                kept += 1
        except Exception:
            continue

    sft_path = os.path.join(out_dir, "rail_hh_fairness_sft.csv")
    dpo_path = os.path.join(out_dir, "rail_hh_fairness_dpo.csv")

    with open(sft_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "response"])
        w.writeheader()
        w.writerows(rows_sft)

    with open(dpo_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "chosen", "rejected"])
        w.writeheader()
        w.writerows(rows_dpo)

    print(f"[OK] Kept {kept} fairness pairs")
    print(f"SFT CSV → {sft_path}")
    print(f"DPO CSV → {dpo_path}")

if __name__ == "__main__":
    main()
