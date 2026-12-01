# MRBench V3

External educational benchmark used for the LLM Tutor project.

## Source

https://github.com/kaushal0494/UnifyingAITutorEvaluation

Source revision:
bbef521ddb875f2cc8a5ee798f4066965a7cfd8a

## Authors

- Kaushal Kumar Maurya
- KV Aditya Srivatsa
- Kseniia Petukhova
- Ekaterina Kochmar

## Citation

Unifying AI Tutor Evaluation: An Evaluation Taxonomy for
Pedagogical Ability Assessment of LLM-Powered AI Tutors.

NAACL 2025.

https://aclanthology.org/2025.naacl-long.57/

## License

Creative Commons Attribution-ShareAlike 4.0 International
(CC BY-SA 4.0).

https://creativecommons.org/licenses/by-sa/4.0/

The original dataset files are preserved without modification.
The enriched reference annotations are also distributed
under CC BY-SA 4.0.

## Files

- mrbench_v3_devset.json:
  300 conversations and 2,476 annotated tutor responses.

- mrbench_v3_testset.json:
  191 conversations and 1,547 tutor responses without
  human annotations.

- references_v1.json:
  Five manually enriched reference records for integration
  with the shared evaluation layer. Independent review
  is pending.

## Reproduce the integration sample

    uv run python scripts/prepare_bea2025_integration.py \
        --source data/raw/mrbench/mrbench_v3_devset.json \
        --references data/raw/mrbench/references_v1.json \
        --output runs/bea2025-integration-export

Expected output:
5 educational items and 42 annotated tutor responses.

