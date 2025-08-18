# LaborLLM 对比评测

## 快速开始
1. `pip install -r requirements.txt`
2. 准备数据：将你的农民工法律QA放在 `data/` 下，见 `data/schema.md`
3. 配置模型：编辑 `models.yaml`（默认含原模型 + 你的微调模型 + 若干法律模型）
4. 运行：
   ```bash
   bash run.sh
