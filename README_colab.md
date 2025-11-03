# Colab Quickstart

1. Open Colab (GPU runtime).
2. Install deps:

   `!pip install -q -U pip && pip install -q -r requirements.txt`

3. Prepare Fairness data from RAIL-HH:

   `!python src/prepare_rail_hh_fairness.py`

   This writes:
   - `data/rail_hh_fairness_sft.csv`
   - `data/rail_hh_fairness_dpo.csv`

4. Run SFT (QLoRA + Unsloth):

   `!python src/train_sft_unsloth.py`

   Adapters saved to `outputs/mistral7b_fair_sft`

5. Run DPO:

   `!python src/train_dpo_unsloth.py`

   Adapters saved to `outputs/mistral7b_fair_dpo`

6. Evaluate (MNLI heuristic fairness score):

   `!python src/evaluate_fairness_mnli.py`

   Results → `outputs/fairness_eval_results.csv`

## Notes
- Uses chat style formatting ([INST] … [/INST]).
- Axis: Fairness only (chosen_fairness_score > rejected_fairness_score).
- Tune batch/epochs for your GPU budget.
