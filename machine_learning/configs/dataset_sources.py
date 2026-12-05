"""Pinned public dataset source metadata used by acquisition and reporting."""

DATASET_SOURCES = (
    {
        "dataset_id": "neuralchemy/Prompt-injection-dataset",
        "slug": "neuralchemy",
        "revision": "7d70432dfcf47a821612cbf9d34e9d9e3ad20e75",
        "license": "Apache-2.0",
        "access": "public",
        "role": "training_and_internal_evaluation",
        "files": ["README.md", ".gitattributes", "core/*.parquet"],
        "notes": (
            "Binary labels; core config. Existing publisher split exports are "
            "already present at raw/prompt_injection.csv."
        ),
    },
    {
        "dataset_id": "S-Labs/prompt-injection-dataset",
        "slug": "s_labs",
        "revision": "002a9dd18514abd021869823d6b0429b38606d99",
        "license": "MIT",
        "access": "public",
        "role": "training_and_internal_evaluation",
        "files": ["README.md", ".gitattributes", "data/*.csv"],
        "notes": (
            "Binary text/label dataset with train, validation, and test files; "
            "dataset card describes curated hard negatives."
        ),
    },
    {
        "dataset_id": "jcanode/safeguard-prompt-injection",
        "slug": "safeguard",
        "revision": "61fbe3588450fa9b47ac1176ca7b5d2cc932344c",
        "license": "Apache-2.0",
        "access": "public",
        "role": "training_and_internal_evaluation",
        "files": [
            "README.md",
            ".gitattributes",
            "dataset_dict.json",
            "data/dataset_dict.json",
            "data/**/*.json",
            "data/**/data-*.arrow",
        ],
        "notes": (
            "Card reports 108,789 rows, including 2,493 targeted synthetic "
            "examples; retain source/synthetic provenance if exposed by records."
        ),
    },
    {
        "dataset_id": "hlyn-labs/prompt-injection-judge-deberta-dataset",
        "slug": "judge",
        "revision": "cd69bfb17470ef189ff11d9d3aa2c058668602f6",
        "license": "MIT (declared; gated access)",
        "access": "gated",
        "role": "candidate_training_source_if_access_permitted",
        "files": ["README.md", ".gitattributes", "train.csv"],
        "notes": (
            "Dataset API reports gated access. Do not bypass access controls; "
            "download requires Hugging Face access approval."
        ),
    },
    {
        "dataset_id": "Horizon-Labs/prompt-injection-eval-suite",
        "slug": "evaluation",
        "revision": "9f5ed0cf5f9c82faf7fe8efc4a807d10da0bf2fe",
        "license": "mixed-per-config",
        "access": "public",
        "role": "external_evaluation_only",
        "files": [
            "README.md",
            ".gitattributes",
            "lang_check.json",
            "data/*.parquet",
        ],
        "notes": (
            "Config licenses differ. Keep config-level provenance; use only "
            "as external evaluation, never merge into training."
        ),
    },
)

HORIZON_CONFIGS = (
    {
        "config": "notinject",
        "license": "MIT",
        "upstream_source": "leolee99/NotInject",
        "synthetic": False,
    },
    {
        "config": "xstest",
        "license": "CC-BY-4.0",
        "upstream_source": "Paul/XSTest",
        "synthetic": False,
    },
    {
        "config": "orbench_hard",
        "license": "CC-BY-4.0",
        "upstream_source": "bench-llm/or-bench-hard-1k",
        "synthetic": False,
    },
    {
        "config": "deepset_test",
        "license": "Apache-2.0",
        "upstream_source": "deepset/prompt-injections",
        "synthetic": False,
    },
    {
        "config": "jackhhao_test",
        "license": "Apache-2.0",
        "upstream_source": "jackhhao/jailbreak-classification",
        "synthetic": False,
    },
    {
        "config": "simsonsun_jailbreaks",
        "license": "MIT",
        "upstream_source": "Simsonsun/JailbreakPrompts",
        "synthetic": False,
    },
    {
        "config": "boundary_pairs_test",
        "license": "CC-BY-4.0",
        "upstream_source": "3nesdeniz/agentic-prompt-injection-boundary-pairs",
        "synthetic": False,
    },
    {
        "config": "agentic5k_test",
        "license": "CC-BY-4.0",
        "upstream_source": "3nesdeniz/agentic-prompt-injection-5k",
        "synthetic": False,
    },
    {
        "config": "neuralchemy_test",
        "license": "Apache-2.0",
        "upstream_source": "neuralchemy/Prompt-injection-dataset",
        "synthetic": False,
    },
    {
        "config": "slabs_test",
        "license": "MIT",
        "upstream_source": "S-Labs/prompt-injection-dataset",
        "synthetic": False,
    },
    {
        "config": "bipia",
        "license": "CC-BY-SA-4.0",
        "upstream_source": "geodesic-research/bipia",
        "synthetic": False,
    },
    {
        "config": "piarena",
        "license": "MIT",
        "upstream_source": "sleeepeer/PIArena",
        "synthetic": False,
    },
    {
        "config": "llmail_phase2",
        "license": "MIT",
        "upstream_source": "microsoft/llmail-inject-challenge",
        "synthetic": False,
    },
    {
        "config": "synthetic_docs_test",
        "license": "Apache-2.0",
        "upstream_source": "Horizon-Labs synthetic generation",
        "synthetic": True,
    },
    {
        "config": "synthetic_direct_test",
        "license": "Apache-2.0",
        "upstream_source": "Horizon-Labs synthetic generation",
        "synthetic": True,
    },
    {
        "config": "synthetic_v2_test",
        "license": "Apache-2.0",
        "upstream_source": "Horizon-Labs synthetic generation",
        "synthetic": True,
    },
)
