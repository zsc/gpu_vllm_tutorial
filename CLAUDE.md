（交流可以用英文，所有文档中文）

## 项目目标
nvidia A100/B200 上 vllm 框架下极致提高 3B dense, 130B dense, 和 30B激活 3B MoE（Qwen3-30B-A3B） 和 671B Deepseek MoE，四种 transformer LLM inference throughput（完全不管 latency）的中文 markdown教程。
要包含大量的习题和参考答案（答案默认折叠）。

文件组织是 index.md + chapter1.md + ...
不写代码。
提供 rule-of-thumb。

## 章节结构要求
每个章节应包含：
1. **开篇段落**：简要介绍本章内容和学习目标
2. **文字论述**：以文字论述为主，适当配上ASCII 图说明。
3. **本章小结**：总结关键概念和公式
4. **练习题**：
   - 每章包含6-8道练习题
   - 50%基础题（帮助熟悉材料）
   - 50%挑战题（包括开放性思考题）
   - 每题提供提示（Hint）
   - 答案默认折叠，不包含代码
5. **常见陷阱与错误** (Gotchas)：每章包含该主题的常见错误和调试技巧
