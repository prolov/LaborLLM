import os, time, json, argparse, yaml
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset

from .chat_templates import build_messages, apply_template
from .metrics import exact_match, f1_char_level, rouge_l, bleu_4, bert_score_zh, format_ok_ratio, bootstrap_significance
quantization_config = BitsAndBytesConfig(load_in_4bit=True)
def load_qa(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        rows = [json.loads(x) for x in open(path, "r", encoding="utf-8")]
        return pd.DataFrame(rows)
    elif ext in [".csv", ".tsv"]:
        sep = "," if ext == ".csv" else "\t"
        return pd.read_csv(path, sep=sep)
    else:
        raise ValueError("支持 .jsonl/.csv/.tsv")

def run_model(hf_id, dtype="auto", chat_template="auto", max_new_tokens=512, temperature=0.2, top_p=0.9, device_map="auto"):
    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16
    }
    torch_dtype = dtype_map.get(dtype, "auto")

    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch_dtype, device_map=device_map, quantization_config=quantization_config,)
    model.eval()

    def generate_answer(question: str):
        messages = build_messages(question)
        text = apply_template(tokenizer, messages, chat_template)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                do_sample=(temperature > 0),
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id
            )
        # 只取新生成段
        o = gen_ids[0][inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(o, skip_special_tokens=True)

    return tokenizer, model, generate_answer

def main():
    print("start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="models.yaml")
    parser.add_argument("--data", type=str, required=True, help="你的农民工法律QA数据路径")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--limit", type=int, default=0, help="调试时可限制样本数")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--no_bertscore", action="store_true")
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = yaml.safe_load(open(args.models, "r", encoding="utf-8"))

    df = load_qa(args.data)
    if args.limit and args.limit < len(df):
        df = df.iloc[:args.limit].copy()

    questions = df["question"].astype(str).tolist()
    refs = df["answer"].astype(str).tolist()

    all_reports = []
    per_model_preds = {}

    for m in cfg["models"]:
        name = m["name"]
        print(f"\n>>> Running {name} ({m['hf_id']})")
        tok, model, gen = run_model(
            m["hf_id"],
            dtype=m.get("dtype","auto"),
            chat_template=m.get("chat_template","auto"),
            max_new_tokens=m.get("max_new_tokens",512),
            temperature=m.get("temperature",0.2),
            top_p=m.get("top_p",0.9),
            device_map=args.device_map
        )
        preds = []
        t0 = time.time()
        for q in tqdm(questions):
            preds.append(gen(q))
        t1 = time.time()
        elapsed = t1 - t0
        avg_time = elapsed / max(1,len(questions))

        # 保存逐条结果
        out_path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for i, (q, ref, p) in enumerate(zip(questions, refs, preds)):
                f.write(json.dumps({"id": str(df.iloc[i].get("id", i)), "question": q, "ref": ref, "pred": p}, ensure_ascii=False)+"\n")

        # 计算指标
        em = exact_match(preds, refs)
        f1 = f1_char_level(preds, refs)
        rg = rouge_l(preds, refs)
        bl = bleu_4(preds, refs)
        fmt = format_ok_ratio(preds)
        if args.no_bertscore:
            bs = np.nan
        else:
            bs = bert_score_zh(preds, refs, device="cuda" if torch.cuda.is_available() else "cpu")

        report = {
            "model": name,
            "hf_id": m["hf_id"],
            "N": len(df),
            "EM": em,
            "F1_char": f1,
            "ROUGE_L": rg,
            "BLEU_4": bl,
            "BERTScore_F1": bs,
            "Format_OK": fmt,
            "Avg_Gen_Time_s": avg_time
        }
        all_reports.append(report)
        per_model_preds[name] = preds

    # 汇总表
    rep_df = pd.DataFrame(all_reports).sort_values("F1_char", ascending=False)
    rep_df.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    print("\n== Summary ==")
    print(rep_df)

    # 与你的微调模型做显著性检验（对F1和ROUGE-L基于逐样本得分近似）
    # 为简单起见，这里用字符级F1的逐样本得分；ROUGE逐样本成本较高，生产中可按需实现。
    # 下面给出逐样本F1计算：
    def f1_per_sample(preds, refs):
        out=[]
        for p,r in zip(preds, refs):
            # 用上面f1_char_level的单样本逻辑
            from metrics import normalize_text
            p, r = normalize_text(p), normalize_text(r)
            common = {}
            for ch in set(p):
                common[ch] = min(p.count(ch), r.count(ch))
            num_same = sum(common.values())
            if len(p)==0 or len(r)==0:
                out.append(0.0)
                continue
            precision = num_same/len(p)
            recall = num_same/len(r)
            out.append(0.0 if precision+recall==0 else 2*precision*recall/(precision+recall))
        return np.array(out)

    if "finetuned_LaborLLM_7B" in per_model_preds:
        base_key = [k for k in per_model_preds if k.startswith("base_")]
        fin_key = "finetuned_LaborLLM_7B"
        if base_key:
            base_key = base_key[0]
            a = f1_per_sample(per_model_preds[fin_key], refs)
            b = f1_per_sample(per_model_preds[base_key], refs)
            p = bootstrap_significance(a, b, n_boot=2000)
            with open(os.path.join(args.out_dir, "significance.txt"), "w", encoding="utf-8") as f:
                f.write(f"Pair: {fin_key} vs {base_key}\n")
                f.write(f"Mean F1: {a.mean():.4f} vs {b.mean():.4f}\n")
                f.write(f"Bootstrap p-value (two-tailed): {p:.6f}\n")
            print(f"\n[Significance] {fin_key} vs {base_key} F1 p={p:.6f}")

if __name__ == "__main__":
    main()
