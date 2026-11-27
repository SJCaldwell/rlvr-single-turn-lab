"""Save a base-model or checkpoint sweep for offline grading."""

import argparse
import asyncio
import json
from pathlib import Path

from .data import load_rows, prompt_messages

MODEL = "Qwen/Qwen3-8B"


async def sample_split(args: argparse.Namespace) -> None:
    import tinker

    rows = load_rows(args.split)
    service = tinker.ServiceClient(display_name="rlvr-eval")
    if args.checkpoint:
        client = await service.create_sampling_client(model_path=args.checkpoint)
    else:
        client = await service.create_sampling_client(base_model=MODEL)

    tokenizer = client.get_tokenizer()
    seed = args.seed if args.seed is not None else (20261220 if args.split == "dev" else 20261120)
    # Omit `seed` when sampling multiple completions: Tinker reuses the same seed
    # across all sequences in a single `sample(num_samples>1)` call, producing identical copies.
    settings = tinker.SamplingParams(
        temperature=0.8,
        top_p=0.95,
        top_k=20,
        max_tokens=1536,
        seed=seed if args.samples == 1 else None,
    )

    async def sample_task(row: dict) -> list[dict]:
        prompt_tokens = tokenizer.apply_chat_template(
            prompt_messages(row),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        result = await client.sample(
            prompt=tinker.ModelInput.from_ints(prompt_tokens),
            num_samples=args.samples,
            sampling_params=settings,
        )
        completions = []
        for index, sequence in enumerate(result.sequences):
            tokens = sequence.tokens
            completions.append(
                {
                    "id": row["id"],
                    "sample": index,
                    "text": tokenizer.decode(tokens, skip_special_tokens=True),
                    "finish": sequence.stop_reason,
                    "tokens": len(tokens),
                }
            )
        return completions

    with args.output.open("x", encoding="utf-8") as out:
        for start in range(0, len(rows), args.concurrency):
            batch = rows[start : start + args.concurrency]
            for completions in await asyncio.gather(*(sample_task(row) for row in batch)):
                for completion in completions:
                    out.write(json.dumps(completion, ensure_ascii=False) + "\n")
            out.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", help="Optional Tinker sampler weights path")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    if args.samples < 1 or args.concurrency < 1:
        parser.error("--samples and --concurrency must be positive")
    if args.output.exists():
        parser.error(f"Output file already exists: {args.output}")
    asyncio.run(sample_split(args))


if __name__ == "__main__":
    main()
