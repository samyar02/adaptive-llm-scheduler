"""One-prompt baseline smoke command, not the A4 experiment runner."""

import argparse
import json

from .backend import BackendConfig, InferenceRequest, TorchCPUBackend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--selection", default="configs/backend-selection.json")
    parser.add_argument("--cache-dir", default="models/huggingface")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    config = BackendConfig.from_selection(args.selection)
    request = InferenceRequest(args.prompt, max_new_tokens=args.max_new_tokens)
    if request.max_new_tokens > config.max_new_tokens:
        parser.error("max-new-tokens exceeds the configured output envelope")
    backend = TorchCPUBackend.load(config, cache_dir=args.cache_dir,
                                   local_files_only=args.local_files_only)
    result = backend.generate(request)
    print(json.dumps({"backend": backend.describe(), "completion": result.completion,
                      "input_token_count": result.input_token_count,
                      "generated_token_ids": result.generated_token_ids,
                      "finish_reason": result.finish_reason,
                      "effective_settings": dict(result.effective_settings)}, indent=2))


if __name__ == "__main__":
    main()
