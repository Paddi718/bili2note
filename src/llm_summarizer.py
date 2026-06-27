"""大模型总结服务"""
from typing import Optional, List
from openai import OpenAI


class LLMSummarizer:
    """大模型总结服务"""

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None
    ):
        """
        初始化大模型客户端

        Args:
            api_base: API 基础 URL
            api_key: API Key
            model: 模型名称
        """
        self.api_base = api_base or ""
        self.api_key = api_key or ""
        self.model = model or ""
        self.client = None

    def _get_client(self) -> OpenAI:
        """获取 OpenAI 客户端"""
        if self.client is None:
            if not self.api_base:
                raise ValueError("未配置 API Base URL")
            if not self.api_key:
                raise ValueError("未配置 API Key")
            if not self.model:
                raise ValueError("未配置模型名称")

            self.client = OpenAI(
                base_url=self.api_base,
                api_key=self.api_key
            )
        return self.client

    def summarize(
        self,
        transcript: str,
        max_length: int = 4000,
        custom_prompt: Optional[str] = None
    ) -> dict:
        """
        总结转写文本

        Args:
            transcript: 转写文本
            max_length: 最大输入长度（字符）
            custom_prompt: 自定义提示词

        Returns:
            {
                "summary": "内容摘要",
                "key_points": ["关键点1", "关键点2", ...],
                "topics": ["主题1", "主题2", ...]
            }
        """
        client = self._get_client()

        # 截断过长的文本
        if len(transcript) > max_length:
            transcript = transcript[:max_length] + "\n...(内容已截断)"

        # 构建提示词 - 像做笔记一样记录内容
        if custom_prompt:
            system_prompt = custom_prompt
        else:
            system_prompt = """你是一个专业的笔记记录助手。请根据提供的语音转写文本，像做听课笔记一样记录重要内容：

**笔记要求：**
1. 详细记录：提取所有有价值的信息，包括具体观点、数据、方法、步骤等
2. 分类整理：将内容按类别分组（如：核心内容、关键数据、重要结论、注意事项等）
3. 保持原意：用原文语言风格记录，不要过度概括或简化
4. 结构清晰：用标题和条目组织，方便查阅

请用 JSON 格式返回结果：
{
    "title": "笔记标题",
    "sections": [
        {
            "name": "分类名称（如：核心内容、关键数据、重要结论等）",
            "items": ["具体内容1", "具体内容2", ...]
        }
    ],
    "keywords": ["关键词1", "关键词2", ...]
}

注意：items 中要详细记录具体内容，不是概括，而是像抄录重点一样保留原意。"""

        user_prompt = f"以下是语音转写文本，请进行总结分析：\n\n{transcript}"

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=8192
            )

            result_text = response.choices[0].message.content.strip()
            # 检查是否被截断（finish_reason == "length"）
            finish = response.choices[0].finish_reason
            if finish == "length":
                print("[LLM] 警告: 输出被 max_tokens 截断，结果可能不完整")

            # 解析 JSON 结果
            import json
            try:
                # 尝试提取 JSON 块
                if "```json" in result_text:
                    json_str = result_text.split("```json")[1].split("```")[0].strip()
                elif "```" in result_text:
                    json_str = result_text.split("```")[1].split("```")[0].strip()
                else:
                    json_str = result_text

                result = json.loads(json_str)
                return {
                    "title": result.get("title", "笔记"),
                    "sections": result.get("sections", []),
                    "keywords": result.get("keywords", [])
                }
            except json.JSONDecodeError:
                # JSON 解析失败（通常是被截断），尝试修复
                print("[LLM] JSON 解析失败，尝试修复截断...")
                fixed = self._try_fix_truncated_json(result_text)
                if fixed:
                    return fixed

                # 最终回退：把结果当纯文本显示
                clean_text = result_text
                for marker in ["```json", "```", "```JSON"]:
                    clean_text = clean_text.replace(marker, "")
                return {
                    "title": "笔记",
                    "sections": [{"name": "内容记录", "items": [clean_text.strip()]}],
                    "keywords": []
                }

        except Exception as e:
            raise RuntimeError(f"调用大模型失败: {str(e)}")

    def _try_fix_truncated_json(self, text: str) -> dict:
        """尝试修复被截断的 JSON 响应"""
        import json

        # 提取 JSON 部分
        json_str = text
        for marker in ["```json", "```JSON", "```"]:
            if marker in json_str:
                json_str = json_str.split(marker)[1]
                if marker != "```":
                    json_str = json_str.split("```")[0] if "```" in json_str else json_str
                break

        json_str = json_str.strip()

        # 尝试补全截断的 JSON
        # 方案1: 删除最后一个不完整的 entry 后补上闭合
        if json_str.endswith('"') or json_str.endswith(']') or json_str.endswith('}'):
            pass  # 看起来完整，直接试
        else:
            # 找到最后一个完整的 item 结束位置
            last_complete = max(
                json_str.rfind('"}],'),
                json_str.rfind('"}]'),
                json_str.rfind(']'),
                -1
            )
            if last_complete > 0:
                # 回退到最后一个完整结构
                if json_str[last_complete] in (']', ','):
                    cut = json_str.rfind('"items": [')
                    if cut > 0:
                        json_str = json_str[:last_complete + 1]
                    else:
                        json_str = json_str[:last_complete + 1]
                json_str = json_str.rstrip(',') + '\n    ]\n  }'

        # 确保 JSON 结构闭合
        open_braces = json_str.count('{') - json_str.count('}')
        open_brackets = json_str.count('[') - json_str.count(']')
        json_str += ']' * open_brackets + '}' * open_braces

        try:
            result = json.loads(json_str)
            print("[LLM] JSON 修复成功")
            return {
                "title": result.get("title", "笔记"),
                "sections": result.get("sections", []),
                "keywords": result.get("keywords", [])
            }
        except json.JSONDecodeError:
            return None

    def chat(
        self,
        message: str,
        context: Optional[str] = None
    ) -> str:
        """
        与大模型对话

        Args:
            message: 用户消息
            context: 上下文（如转写文本）

        Returns:
            模型回复
        """
        client = self._get_client()

        messages = []
        if context:
            messages.append({
                "role": "system",
                "content": f"以下是相关的上下文信息：\n\n{context[:4000]}"
            })
        messages.append({"role": "user", "content": message})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            raise RuntimeError(f"调用大模型失败: {str(e)}")


def format_summary_result(result: dict) -> str:
    """格式化总结结果为 Markdown 文本"""
    lines = ["## 内容摘要\n"]
    lines.append(result.get("summary", "无摘要"))
    lines.append("")

    key_points = result.get("key_points", [])
    if key_points:
        lines.append("## 关键要点\n")
        for i, point in enumerate(key_points, 1):
            lines.append(f"{i}. {point}")
        lines.append("")

    topics = result.get("topics", [])
    if topics:
        lines.append("## 主题标签\n")
        lines.append("、".join(topics))
        lines.append("")

    return "\n".join(lines)