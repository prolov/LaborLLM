import argparse, pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=str, default="outputs/summary.csv")
    ap.add_argument("--out", type=str, default="outputs/summary.png")
    args = ap.parse_args()

    df = pd.read_csv(args.summary)
    metrics = ["F1_char", "BERTScore_F1", "ROUGE_L", "BLEU_4", "Format_OK"]
    df = df[["model"] + metrics].set_index("model")

    # 简单柱状图
    ax = df.plot(kind="bar", figsize=(10,6))
    ax.set_title("Legal QA Evaluation (higher is better)")
    ax.set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(args.out)
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
