
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

ckpt = "billweng/LaborLLM-7B-sft"
tokenizer = AutoTokenizer.from_pretrained(ckpt)
model = AutoModelForCausalLM.from_pretrained(
    ckpt,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

prompt = "但是公司太过分了"
system = "你是专门为农民工提供法律咨询的AI助手，回答要通俗易懂、给出具体维权步骤并引用最新法规条文。"
messages = [{"role": "system", "content": system},
            {"role": "user",   "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.3)
print(tokenizer.decode(out[0], skip_special_tokens=True))