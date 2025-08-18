from typing import List, Dict

SYSTEM_DEFAULT = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。请用正式、清晰、分点的中文回答，并提示：本回答不构成具体法律建议。"

def build_messages(prompt: str, system: str = SYSTEM_DEFAULT):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]

def apply_template(tokenizer, messages: List[Dict], template_name: str = "auto") -> str:
    """
    统一封装不同模型的chat模板。部分模型需要特定模板（如InternLM系列）。
    """
    if template_name in ("auto", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if template_name == "internlm_chat":
        # InternLM/InternLM2.* 常见模板（兼容大多数internlm-chat类）
        system = ""
        user = ""
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "user":
                user = m["content"]
        # InternLM常见包装
        text = f"<|System|>:{system}\n<|User|>:{user}\n<|Assistant|>:"
        return text

    # fallback
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
