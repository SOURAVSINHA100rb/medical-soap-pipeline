"""Command-line entry point.

    python run_pipeline.py                         # full run on data/sample_dictation.mp3
    python run_pipeline.py path/to/audio.mp3
    python run_pipeline.py --reuse-transcript      # skip Part A, rerun Part B only
    python run_pipeline.py --rules-only            # S/O check without the LLM review
"""

import argparse
from pathlib import Path

from soap_pipeline import run

DEFAULT_AUDIO = Path(__file__).parent / "data" / "sample_dictation.mp3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--reuse-transcript", action="store_true",
                        help="use outputs/transcript_raw.txt instead of re-transcribing")
    parser.add_argument("--rules-only", action="store_true",
                        help="skip the LLM review in the Subjective/Objective check")
    args = parser.parse_args()
    run(args.audio, use_llm_validation=not args.rules_only, reuse_transcript=args.reuse_transcript)


if __name__ == "__main__":
    main()
