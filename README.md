# LaborLLM  
### A Chinese Legal LLM Built for **290 Million Migrant Workers**

[![GitHub](https://img.shields.io/badge/GitHub-prolov%2FLaborLLM-blue?logo=github)](https://github.com/prolov/LaborLLM)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-aipoem/LaborLLM--7B--sft-yellow?logo=huggingface)](https://huggingface.co/aipoem/LaborLLM-7B-sft)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌏 Why LaborLLM?  **290 Million Lives Behind Every Line of Code**

China’s **290 million migrant workers** power its cities yet remain the most legally vulnerable.  
- **42 %** have experienced wage arrears  
- **> 3 weeks & > 1,000 CNY** is the average cost/time of traditional legal aid  
- **< 30 %** fully understand legal jargon

LaborLLM turns this reality on its head:  
✅ **Instant, free legal answers** in plain language (≈ 6th-grade readability)  
✅ **Parameter-efficient** – trains in **3 hours on one RTX 4090**  
✅ **Open-source** – dataset, adapters, web app, and evaluation scripts released under MIT / Apache-2.0

---

## 🎯 Social Impact in Numbers

| Metric | Before LaborLLM | After LaborLLM |
|--------|-----------------|----------------|
| **Cost of advice** | 1,000+ CNY | **0 CNY** |
| **Time to guidance** | 2–3 weeks | **< 3 seconds** |
| **User satisfaction** | 57 % (baseline) | **81.7 %** |
| **Factual accuracy** | 72 % | **85 %+** |

---

## 🚀 Quick Start

### 1️⃣ Hugging Face Transformers (GPU)
```python
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

base = "ShengbinYue/LawLLM-7B"
tok  = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "aipoem/LaborLLM-7B-sft")

prompt = "老板拖欠我工资半年了，我该怎么办？"
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256)
print(tok.decode(out[0], skip_special_tokens=True))
```

---

## 📁 Repository Contents

| Directory | Description |
|-----------|-------------|
| `data/labor_law_alpaca.json` | 13.6 k plain-language QA pairs from 2.7 k court verdicts |
| `labor_evaluation/` | training & evaluation scripts |
| `web/` | Boostrap + Flask mobile-first web app |

---

## 🌐 Live Web Demo

🔗 [http://124.88.174.116:32110](http://124.88.174.116:32110)

- Zero-cost consultations  
- Downloadable case transcripts  
- “Escalate to lawyer” hotline for complex disputes

---

## 🏋️ Reproduce Fine-Tuning

```bash
git clone https://github.com/prolov/LaborLLM.git
cd LaborLLM
pip install -r requirements.txt
llamafactory-cli examples/train_lora/train laborllm_lora_sft.yaml   # 3 h on 1× RTX 4090
```

---

## 📊 Evaluation Snapshot

| Metric | LaborLLM |
|--------|----------|
| EM / F1 | 74.3 / 76.0 |
| ROUGE-L | 82.4 |
| BLEU-4  | 54.3 |
| BERTScore-zh | 0.902 |

---

## 📜 License & Disclaimer

- **Dataset & Code**: MIT  
- **Model Weights**: Apache-2.0  

⚖️ **Disclaimer**: LaborLLM provides general legal information only and is **not a substitute for professional legal advice**.

---

## 🤝 Contributing

Your **issues, PRs, and real-world feedback** from workers and NGOs directly help **290 million voices** be heard.

---

## 🙏 Acknowledgments

Faculty of Law, Macau University of Science and Technology  
Every migrant worker who tested the system and shared their story
