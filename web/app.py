import os
import json
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
import torch
from threading import Lock

app = Flask(__name__)

# 模型配置 - 添加4bit量化
models_config = [
    {
        "name": "adapt_law_llm_7b",
        "hf_id": "AdaptLM/law-LLM",
        "dtype": "auto",
        "chat_template": "auto",
        "max_new_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "description": "通用法律AI模型",
        "quantization": True  # 启用4bit量化
    },
    {
        "name": "finetuned_LaborLLM_7B",
        # "hf_id": "aipoem/LaborLLM-7B-sft",
        "hf_id": "ShengbinYue/LawLLM-7B",
        "dtype": "bfloat16",
        "chat_template": "auto",
        "max_new_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "description": "专为农民工打造的维权咨询模型（推荐）",
        "is_recommended": True,
        "quantization": True  # 启用4bit量化
    },
    {
        "name": "base_LawLLM_7B",
        "hf_id": "ShenginYue/LawLLM-7B",
        "dtype": "auto",
        "chat_template": "auto",
        "max_new_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "description": "基础法律大模型",
        "quantization": True  # 启用4bit量化
    },
    {
        "name": "llama3_8b_lawyer",
        "hf_id": "StevnChen16/llama3-8b-Lawyer",
        "dtype": "auto",
        "chat_template": "auto",
        "max_new_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "description": "律师专业咨询模型",
        "quantization": True  # 启用4bit量化
    }
]

# 模型存储和加载状态
loaded_models = {}
model_status = {model["name"]: "未加载" for model in models_config}
model_locks = {model["name"]: Lock() for model in models_config}
conversations = {}  # 存储对话历史

model_loading_status = {
    model["name"]: "未加载" for model in models_config
}


# 确保笔录存储目录存在
TRANSCRIPTS_DIR = "transcripts"
if not os.path.exists(TRANSCRIPTS_DIR):
    os.makedirs(TRANSCRIPTS_DIR)

# 4bit量化配置
def get_quantization_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

# 加载模型
def load_model(model_name):
    # 检查模型是否已加载
    if model_name in loaded_models:
        return True
    
    # 获取模型配置
    model_config = next((m for m in models_config if m["name"] == model_name), None)
    if not model_config:
        return False
    
    try:
        model_status[model_name] = "加载中..."
        
        # 确定数据类型
        dtype = torch.bfloat16 if model_config["dtype"] == "bfloat16" else torch.float16
        
        # 准备模型加载参数
        model_kwargs = {
            "device_map": "auto",
            "torch_dtype": dtype
        }
        
        # 如果启用量化，添加量化配置
        if model_config.get("quantization", False):
            model_kwargs["quantization_config"] = get_quantization_config()
        
        # 加载模型和分词器
        tokenizer = AutoTokenizer.from_pretrained(model_config["hf_id"])
        model = AutoModelForCausalLM.from_pretrained(
            model_config["hf_id"],
            **model_kwargs
        )
        
        # 确保分词器有pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 存储加载的模型
        loaded_models[model_name] = {
            "model": model,
            "tokenizer": tokenizer,
            "config": model_config
        }
        
        model_status[model_name] = "已加载"
        return True
    except Exception as e:
        print(f"加载模型 {model_name} 失败: {str(e)}")
        model_status[model_name] = "加载失败"
        return False
first_request = True
# 初始化 - 加载推荐模型
@app.before_request
def initialize():
    global first_request
    if first_request:
        recommended_model = next((m for m in models_config if m.get("is_recommended", False)), None)
        if recommended_model:
            load_model(recommended_model["name"])
            first_request = False

# 首页
@app.route("/")
def index():
    # 生成对话ID
    conv_id = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
    conversations[conv_id] = []  # 初始化对话历史
    return render_template("index.html", models=models_config, conv_id=conv_id)

# 加载模型API
@app.route("/load_model/<model_name>")
def load_model_api(model_name):
    with model_locks[model_name]:
        success = load_model(model_name)
        return jsonify({
            "status": "success" if success else "error",
            "message": f"模型 {model_name} 加载成功" if success else f"模型 {model_name} 加载失败"
        })

# 获取模型加载状态
@app.route("/get_loading_status/<model_name>")
def get_loading_status(model_name):
    return jsonify({"status": model_status.get(model_name, "未知")})

# 处理咨询请求
@app.route("/query", methods=["POST"])
def query():
    data = request.json
    question = data.get("question", "")
    model_name = data.get("model", "")
    conv_id = data.get("conv_id", "")
    
    if not question or not model_name or not conv_id:
        return jsonify({"status": "error", "message": "参数不完整"})
    
    # 检查模型是否已加载
    if model_name not in loaded_models:
        return jsonify({"status": "error", "message": f"模型 {model_name} 未加载"})
    
    try:
        # 获取模型和配置
        model_data = loaded_models[model_name]
        model = model_data["model"]
        tokenizer = model_data["tokenizer"]
        config = model_data["config"]
        
        # 构建系统提示
        system_prompt = "你是专门为农民工提供法律咨询的AI助手，回答要通俗易懂、给出具体维权步骤并引用最新法规条文。"
        
        # 构建对话历史
        if conv_id not in conversations:
            conversations[conv_id] = []
        
        # 添加当前问题到对话历史
        conversations[conv_id].append({"role": "user", "content": question})
        
        # 构建完整对话
        messages = [{"role": "system", "content": system_prompt}] + conversations[conv_id]
        
        # 应用聊天模板
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # 生成回答
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config["max_new_tokens"],
                temperature=config["temperature"],
                top_p=config["top_p"],
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # 解码回答
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取模型生成的部分（排除输入）
        response = response[len(text):].strip()
        
        # 添加回答到对话历史
        conversations[conv_id].append({"role": "assistant", "content": response})
        
        # 简单的风险等级判断（可根据实际需求增强）
        high_risk_keywords = ["工伤", "死亡", "重大", "群体性", "欠薪超过3个月", "老板跑路"]
        medium_risk_keywords = ["欠薪", "辞退", "未签合同", "社保", "加班费"]
        
        risk_level = "low"
        for keyword in high_risk_keywords:
            if keyword in question or keyword in response:
                risk_level = "high"
                break
        
        if risk_level == "low":
            for keyword in medium_risk_keywords:
                if keyword in question or keyword in response:
                    risk_level = "medium"
                    break
        
        return jsonify({
            "status": "success",
            "response": response,
            "model_used": model_name,
            "risk_level": risk_level
        })
    except Exception as e:
        print(f"处理查询时出错: {str(e)}")
        return jsonify({"status": "error", "message": f"处理查询时出错: {str(e)}"})

# 下载咨询笔录（修复404错误）
@app.route("/download_transcript/<conv_id>")
def download_transcript(conv_id):
    if conv_id not in conversations or len(conversations[conv_id]) == 0:
        return "未找到咨询记录", 404
    
    try:
        # 生成笔录内容
        transcript = f"农民工法律咨询笔录\n"
        transcript += f"咨询时间: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n"
        transcript += f"========================================\n\n"
        
        for i, message in enumerate(conversations[conv_id]):
            role = "咨询人" if message["role"] == "user" else "咨询助手"
            transcript += f"{role}:\n{message['content']}\n\n"
            transcript += f"----------------------------------------\n\n"
        
        # 保存到文件
        filename = f"transcript_{conv_id}.txt"
        filepath = os.path.join(TRANSCRIPTS_DIR, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(transcript)
        
        # 发送文件
        return send_file(
            filepath,
            as_attachment=True,
            download_name=f"法律咨询笔录_{conv_id}.txt",
            mimetype="text/plain"
        )
    except Exception as e:
        print(f"生成笔录时出错: {str(e)}")
        return f"生成笔录时出错: {str(e)}", 500


# 升级至律师服务
@app.route("/upgrade_to_lawyer/<conv_id>", methods=["POST"])
def upgrade_to_lawyer(conv_id):

    lawyer_info = {
        "name": "张律师",
        "phone": "138-1234-5678",
        "specialty": "劳动纠纷、工伤赔偿",
        "office_address": "北京市朝阳区法律服务中心"
    }
    
    return jsonify({
        "status": "success",
        "message": "已为您联系专业劳动法律师，律师将在24小时内与您联系",
        "lawyer_info": lawyer_info
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
