"""
predict_cli.py
--------------
Interactive command-line interface for the SMS Spam Classifier.

Usage:
    # Interactive mode (prompts for input)
    python predict_cli.py

    # Classify a single message
    python predict_cli.py --message "You won a free prize! Call now!"

    # Classify messages from a text file (one per line)
    python predict_cli.py --file messages.txt

    # Output results as JSON
    python predict_cli.py --message "Win now!" --format json
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from src.predictor import SpamPredictor


# ─────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────

def format_result_pretty(message: str, result: dict) -> str:
    label = result["label"].upper()
    conf  = result["confidence"]
    proba = result["probabilities"]

    spam_bar  = "█" * int((proba.get("spam", 0) or 0) * 20)
    ham_bar   = "█" * int((proba.get("ham", 0) or 0) * 20)
    emoji     = "🔴 SPAM" if label == "SPAM" else "✅ HAM"

    lines = [
        "─" * 60,
        f"  {emoji}  (confidence: {conf:.1%})" if conf else f"  {emoji}",
        "",
        f"  Message : {message[:70]}{'...' if len(message) > 70 else ''}",
        "",
    ]
    if proba.get("spam") is not None:
        lines += [
            f"  Spam probability : [{spam_bar:<20}] {proba['spam']:.1%}",
            f"  Ham  probability : [{ham_bar:<20}] {proba['ham']:.1%}",
        ]
    lines.append("─" * 60)
    return "\n".join(lines)


def format_result_json(message: str, result: dict) -> str:
    return json.dumps({"message": message, **result}, indent=2)


# ─────────────────────────────────────────────
# Interactive mode
# ─────────────────────────────────────────────

def interactive_mode(predictor: SpamPredictor):
    print("\n" + "═" * 60)
    print("  SMS SPAM CLASSIFIER — Interactive Mode")
    print("  Type 'quit' or 'exit' to stop.")
    print("═" * 60 + "\n")

    while True:
        try:
            message = input("  Enter SMS message: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye!\n")
            break

        if message.lower() in ("quit", "exit", "q"):
            print("\n  Goodbye!\n")
            break
        if not message:
            continue

        result = predictor.predict(message)
        print(format_result_pretty(message, result))


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SMS Spam Classifier — Command Line Interface",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--message", "-m", type=str, help="Single SMS message to classify")
    parser.add_argument("--file",    "-f", type=str, help="Path to file with one message per line")
    parser.add_argument(
        "--format",
        choices=["pretty", "json"],
        default="pretty",
        help="Output format (default: pretty)",
    )
    args = parser.parse_args()

    print("[CLI] Loading model...")
    predictor = SpamPredictor()

    if args.message:
        result = predictor.predict(args.message)
        if args.format == "json":
            print(format_result_json(args.message, result))
        else:
            print(format_result_pretty(args.message, result))

    elif args.file:
        if not os.path.exists(args.file):
            print(f"[ERROR] File not found: {args.file}")
            sys.exit(1)
        with open(args.file) as f:
            messages = [line.strip() for line in f if line.strip()]

        print(f"[CLI] Classifying {len(messages)} messages...\n")
        results = predictor.predict_batch(messages)
        spam_count = sum(1 for r in results if r["label"] == "spam")

        if args.format == "json":
            output = {
                "total": len(results),
                "spam": spam_count,
                "ham": len(results) - spam_count,
                "results": [{"message": m, **r} for m, r in zip(messages, results)],
            }
            print(json.dumps(output, indent=2))
        else:
            for msg, res in zip(messages, results):
                print(format_result_pretty(msg, res))
            print(f"\n  Summary: {spam_count} SPAM / {len(results) - spam_count} HAM "
                  f"out of {len(results)} messages")

    else:
        # No args → interactive mode
        interactive_mode(predictor)


if __name__ == "__main__":
    main()
