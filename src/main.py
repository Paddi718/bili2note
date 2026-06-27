"""Gradio Web 界面入口"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
from src.downloader import download_bilibili_audio, is_bilibili_url
from src.audio_processor import convert_to_wav, get_audio_duration
from src.asr_service import ASRService, format_transcript
from src.llm_summarizer import LLMSummarizer, format_summary_result
from src.config import get_settings, get_llm_config, set_llm_config


# 全局 ASR 服务实例
asr_service = ASRService()


def save_llm_settings(api_base: str, api_key: str, model: str) -> str:
    """保存 LLM 配置"""
    if set_llm_config(api_base, api_key, model):
        return "配置已保存！下次启动将自动加载此配置。"
    return "保存失败，请检查配置文件权限。"


def process_audio(
    audio_file,
    bilibili_url,
    api_base,
    api_key,
    model_name,
    enable_summary,
    progress=gr.Progress()
):
    """
    处理音频的主函数

    Args:
        audio_file: 上传的音频文件
        bilibili_url: Bilibili 链接
        api_base: API Base URL
        api_key: API Key
        model_name: 模型名称
        enable_summary: 是否启用总结
        progress: Gradio 进度条

    Returns:
        (transcript, summary, status)
    """
    try:
        progress(0, desc="初始化...")

        # 获取音频文件
        audio_path = None
        if bilibili_url and is_bilibili_url(bilibili_url):
            progress(0.1, desc="下载 Bilibili 视频...")
            audio_path = download_bilibili_audio(bilibili_url)
        elif audio_file:
            audio_path = audio_file
        else:
            return "", "", "", "请上传音频文件或输入 Bilibili 链接"

        # 转换音频格式
        progress(0.2, desc="处理音频文件...")
        if not audio_path.endswith(".wav"):
            audio_path = convert_to_wav(audio_path)

        duration = get_audio_duration(audio_path)
        progress(0.3, desc=f"音频时长: {duration:.1f}秒，开始转写...")

        # 语音识别（需要 await async 方法）
        import asyncio
        segments = asyncio.run(asr_service.transcribe_long_audio(
            audio_path,
            chunk_duration=600.0,  # 10 分钟分段
            show_progress=False
        ))

        progress(0.6, desc="转写完成，格式化结果...")

        # 格式化转写结果
        transcript = format_transcript(segments, include_timestamp=True)

        # 大模型总结
        summary = ""
        if enable_summary and api_base and api_key and model_name:
            progress(0.7, desc="调用大模型总结...")
            try:
                summarizer = LLMSummarizer(api_base, api_key, model_name)
                result = summarizer.summarize(transcript)
                summary = format_summary_result(result)
            except Exception as e:
                summary = f"总结失败: {str(e)}"

        progress(1.0, desc="处理完成!")

        # 获取纯文本（无时间戳）
        transcript_plain = format_transcript(segments, include_timestamp=False)

        status = f"处理完成！音频时长: {duration:.1f}秒，转写段落: {len(segments)}段"

        return transcript, transcript_plain, summary, status

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        return "", "", f"处理失败: {str(e)}\n\n详细错误:\n{error_detail}", "错误"


def create_ui():
    """创建 Gradio 界面"""

    # 加载保存的配置
    saved_config = get_llm_config()

    with gr.Blocks(title="音频转文字与总结") as app:
        gr.Markdown("""
        # 🎙️ 音频转文字与智能总结

        上传音频文件或输入 Bilibili 链接，自动转写为文字并由 AI 总结内容要点。
        """)

        with gr.Row():
            # 左侧：输入
            with gr.Column(scale=1):
                gr.Markdown("### 输入源")

                with gr.Tab("上传音频"):
                    audio_input = gr.File(
                        label="音频文件",
                        file_types=[".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm"],
                        type="filepath"
                    )

                with gr.Tab("Bilibili 链接"):
                    bilibili_input = gr.Textbox(
                        label="Bilibili 视频链接",
                        placeholder="https://www.bilibili.com/video/BVxxx 或 https://b23.tv/xxx",
                        lines=1
                    )

                gr.Markdown("### AI 总结配置")

                with gr.Accordion("大模型配置（用于总结）", open=True):
                    api_base_input = gr.Textbox(
                        label="API Base URL",
                        placeholder="https://api.openai.com/v1",
                        lines=1,
                        value=saved_config.get("api_base", ""),
                        info="支持 OpenAI 兼容接口（DeepSeek、通义千问、本地模型等）"
                    )
                    api_key_input = gr.Textbox(
                        label="API Key",
                        placeholder="sk-xxx",
                        type="password",
                        lines=1,
                        value=saved_config.get("api_key", "")
                    )
                    model_input = gr.Textbox(
                        label="模型名称",
                        placeholder="gpt-4o / deepseek-chat / qwen-turbo",
                        lines=1,
                        value=saved_config.get("model", "")
                    )

                    # 保存配置按钮
                    save_btn = gr.Button("保存配置", variant="secondary", size="sm")
                    save_status = gr.Textbox(
                        label="",
                        lines=1,
                        interactive=False,
                        show_label=False
                    )

                enable_summary = gr.Checkbox(
                    label="启用 AI 总结",
                    value=True,
                    info="开启后将调用大模型进行内容总结"
                )

                process_btn = gr.Button("开始处理", variant="primary", size="lg")

            # 右侧：输出
            with gr.Column(scale=2):
                gr.Markdown("### 输出结果")

                status_output = gr.Textbox(
                    label="状态",
                    lines=1,
                    interactive=False
                )

                with gr.Tab("转写结果（带时间戳）"):
                    transcript_output = gr.Textbox(
                        label="转写文本",
                        lines=20,
                        interactive=False
                    )

                with gr.Tab("转写结果（纯文本）"):
                    transcript_plain_output = gr.Textbox(
                        label="转写文本（无时间戳）",
                        lines=20,
                        interactive=False
                    )

                with gr.Tab("AI 总结"):
                    summary_output = gr.Textbox(
                        label="内容总结",
                        lines=15,
                        interactive=False
                    )

        # 事件绑定
        save_btn.click(
            fn=save_llm_settings,
            inputs=[api_base_input, api_key_input, model_input],
            outputs=[save_status]
        )

        process_btn.click(
            fn=process_audio,
            inputs=[
                audio_input,
                bilibili_input,
                api_base_input,
                api_key_input,
                model_input,
                enable_summary
            ],
            outputs=[
                transcript_output,
                transcript_plain_output,
                summary_output,
                status_output
            ]
        )

        gr.Markdown("""
        ---
        ### 使用说明

        1. **FunASR 模型**: 需先下载模型到 `models/SenseVoiceSmall` 目录
        2. **Bilibili 下载**: 需安装 ffmpeg
        3. **大模型总结**: 需配置 API Base URL、API Key 和模型名称，点击"保存配置"可持久化保存

        **支持的 API**:
        - OpenAI: `https://api.openai.com/v1`
        - DeepSeek: `https://api.deepseek.com/v1`
        - 通义千问: `https://dashscope.aliyuncs.com/compatible-mode/v1`
        - 本地 Ollama: `http://localhost:11434/v1`
        """)

    return app


def main():
    """启动应用"""
    settings = get_settings()

    # 检查模型目录
    model_dir = PROJECT_ROOT / settings.asr_model_dir
    if not model_dir.exists():
        print(f"警告: 模型目录不存在: {model_dir}")
        print("请先下载 FunASR 模型，或设置正确的 asr_model_dir 路径")

    # 创建临时目录
    temp_dir = PROJECT_ROOT / settings.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 创建并启动 Gradio 应用
    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()