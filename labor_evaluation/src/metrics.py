import evaluate
import numpy as np
import re
from rouge_score import rouge_scorer
import sacrebleu
from bert_score import score as bert_score
rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

def normalize_text(s: str):
    s = s.strip()
    # 中文常见清洗：去空白与标点宽窄
    s = re.sub(r"\s+", "", s)
    return s

def exact_match(preds, refs):
    """
    计算 Exact Match 精确匹配比例
    """
    assert len(preds) == len(refs), "预测数与参考答案数不一致"
    total = len(preds)
    match_count = sum(1 for p, r in zip(preds, refs) if p.strip() == r.strip())
    return match_count / total

def f1_char_level(preds, refs):
    f1s = []
    for p, r in zip(preds, refs):
        p, r = normalize_text(p), normalize_text(r)
        common = {}
        for ch in set(p):
            common[ch] = min(p.count(ch), r.count(ch))
        num_same = sum(common.values())
        if len(p) == 0 or len(r) == 0:
            f1s.append(0.0)
            continue
        precision = num_same / len(p)
        recall = num_same / len(r)
        f1s.append(0.0 if precision + recall == 0 else 2*precision*recall/(precision+recall))
    return float(np.mean(f1s))

def rouge_l(preds, refs):
    """
    计算 ROUGE-L 分数
    """
    scores = [rouge.score(pred, ref)['rougeL'].fmeasure for pred, ref in zip(preds, refs)]
    return np.mean(scores)

def bleu_4(preds, refs):
    if isinstance(refs[0], str):
        refs = [[r] for r in refs]
    return sacrebleu.corpus_bleu(preds, refs).score / 100.0   # 0-1 区间


def bert_score_zh(preds, refs, device="cuda"):
    P, R, F1 = bert_score(preds, refs, lang="zh", device=device, rescale_with_baseline=True)
    return float(F1.mean())

def format_ok_ratio(preds):
    """
    简单结构合规率示例：
    - 含有免责声明
    - 分点（出现'：\n- '或'1.'等）
    """
    cnt = 0
    for p in preds:
        has_disclaimer = ("不构成具体法律建议" in p) or ("不构成法律建议" in p)
        has_bullets = ("：\n" in p) or ("1." in p) or ("（一）" in p)
        if has_disclaimer and has_bullets:
            cnt += 1
    return cnt / max(1, len(preds))

def bootstrap_significance(a, b, n_boot=5000, seed=42):
    """
    配对bootstrap：返回p值（双尾，a是否显著优于b）
    a, b: 每条样本上的分数数组
    """
    rng = np.random.default_rng(seed)
    diffs = np.array(a) - np.array(b)
    N = len(diffs)
    wins = 0
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        sample = diffs[idx].mean()
        if sample > 0:
            wins += 1
    p = 2*min(wins/n_boot, 1 - wins/n_boot)  # 双尾
    return p
