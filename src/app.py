"""Flask 后端 API"""
import os
import json
import asyncio
import tempfile
from datetime import datetime
from io import BytesIO
from urllib.parse import quote

from flask import Flask, request, jsonify, render_template, send_from_directory, make_response
from flask_cors import CORS

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm, mm
    from reportlab.lib.colors import HexColor, white
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle, KeepTogether
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_llm_config, set_llm_config, get_settings, PROJECT_ROOT
from downloader import download_bilibili_audio, is_bilibili_url
from audio_processor import convert_to_wav
from asr_service import ASRService, format_transcript
from llm_summarizer import LLMSummarizer

app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"), static_folder=str(PROJECT_ROOT / "static"))
CORS(app)

asr_service = ASRService()

# 预加载模型，消除首次请求的冷启动延迟（15-20s）
print("[App] 预加载 ASR 模型...")
asr_service._get_model()
asr_service._get_vad_model()
print("[App] 模型预加载完成")

# 历史记录存储
HISTORY_FILE = PROJECT_ROOT / os.environ.get("HISTORY_FILE", "history.json")


def load_history():
    """加载历史记录"""
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history):
    """保存历史记录"""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


@app.route("/")
def index():
    """主页"""
    config = get_llm_config()
    return render_template("index.html", config=config)


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    """获取/保存配置"""
    if request.method == "GET":
        return jsonify(get_llm_config())
    
    data = request.get_json()
    success = set_llm_config(
        data.get("api_base", ""),
        data.get("api_key", ""),
        data.get("model", "")
    )
    return jsonify({"success": success})


@app.route("/api/process", methods=["POST"])
def api_process():
    """处理音频"""
    try:
        audio_path = None
        
        if "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"error": "未选择文件"}), 400
            
            _, ext = os.path.splitext(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            temp_file = os.path.join(tempfile.gettempdir(), f"audio_{timestamp}{ext}")
            file.save(temp_file)
            
            audio_path = temp_file
            
        elif "url" in request.form:
            url = request.form["url"]
            if is_bilibili_url(url):
                audio_path = download_bilibili_audio(url)
            else:
                return jsonify({"error": "不支持的链接格式"}), 400
        
        else:
            return jsonify({"error": "请上传文件或输入链接"}), 400
        
        print(f"[API] 音频文件: {audio_path}")
        
        wav_path = convert_to_wav(audio_path)
        
        segments = asyncio.run(asr_service.transcribe_long_audio(
            wav_path,
            chunk_duration=600.0,
            show_progress=False
        ))
        
        transcript = format_transcript(segments)
        
        os.remove(wav_path)
        if audio_path != wav_path:
            os.remove(audio_path)
        
        return jsonify({
            "success": True,
            "transcript": transcript,
            "segments": segments
        })
    
    except Exception as e:
        print(f"[API] 处理失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    """总结文本"""
    try:
        data = request.get_json()
        transcript = data.get("transcript", "")
        api_base = data.get("api_base", "")
        api_key = data.get("api_key", "")
        model = data.get("model", "")
        
        if not transcript:
            return jsonify({"error": "转写文本为空"}), 400
        
        if not api_base or not api_key or not model:
            return jsonify({"error": "请配置大模型参数"}), 400
        
        summarizer = LLMSummarizer(api_base=api_base, api_key=api_key, model=model)
        result = summarizer.summarize(transcript)
        
        return jsonify({
            "success": True,
            "title": result.get("title", "笔记"),
            "sections": result.get("sections", []),
            "keywords": result.get("keywords", [])
        })
    
    except Exception as e:
        print(f"[API] 总结失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/health")
def api_health():
    """健康检查"""
    return jsonify({"status": "ok"})


@app.route("/api/export/md", methods=["POST"])
def api_export_md():
    """导出为 Markdown"""
    try:
        data = request.get_json()
        title = data.get("title", "音频笔记")
        transcript = data.get("transcript", "")
        sections = data.get("sections", [])
        keywords = data.get("keywords", [])
        
        md_lines = []
        md_lines.append(f"# {title}")
        md_lines.append("")
        md_lines.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        md_lines.append("")
        
        if keywords:
            md_lines.append("## 关键词")
            md_lines.append("")
            md_lines.append(" ".join([f"`{k}`" for k in keywords]))
            md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
        
        md_lines.append("## 转写文本")
        md_lines.append("")
        md_lines.append(transcript)
        md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
        
        md_lines.append("## 笔记内容")
        md_lines.append("")
        
        for section in sections:
            md_lines.append(f"### {section.get('name', '内容')}")
            md_lines.append("")
            for item in section.get("items", []):
                md_lines.append(f"- {item}")
            md_lines.append("")
        
        md_content = "\n".join(md_lines)
        
        safe_title = quote(title, safe='')
        response = make_response(md_content)
        response.headers["Content-Type"] = "text/markdown; charset=utf-8"
        response.headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{safe_title}.md"
        
        return response
    
    except Exception as e:
        print(f"[API] 导出 MD 失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/pdf", methods=["POST"])
def api_export_pdf():
    """导出为 PDF"""
    try:
        if not HAS_REPORTLAB:
            return jsonify({"error": "未安装 reportlab"}), 500
        
        data = request.get_json()
        title = data.get("title", "音频笔记")
        transcript = data.get("transcript", "")
        sections = data.get("sections", [])
        keywords = data.get("keywords", [])
        
        # 注册中文字体（跨平台路径）
        font_name = "Helvetica"
        font_paths = [
            # Windows
            (r"C:\Windows\Fonts\msyh.ttc", "MSYH"),
            (r"C:\Windows\Fonts\simhei.ttf", "SimHei"),
            (r"C:\Windows\Fonts\simsun.ttc", "SimSun"),
            # Linux (Docker)
            ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "WQYMicro"),
            ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "WQYZen"),
            ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid"),
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "NotoCJK"),
        ]
        
        for path, name in font_paths:
            if os.path.exists(path):
                try:
                    pdfmetrics.registerFont(TTFont(name, path))
                    font_name = name
                    break
                except Exception as e:
                    print(f"[PDF] 注册字体 {name} 失败: {e}")
                    continue
        
        print(f"[PDF] 使用字体: {font_name}")
        
        # 颜色定义
        C_PRIMARY = HexColor('#6366f1')
        C_PRIMARY_LIGHT = HexColor('#eef2ff')
        C_DARK = HexColor('#1e293b')
        C_TEXT = HexColor('#334155')
        C_MUTED = HexColor('#94a3b8')
        C_BORDER = HexColor('#e2e8f0')
        C_BG_LIGHT = HexColor('#f8fafc')
        C_ACCENT = HexColor('#4f46e5')
        
        # 创建 PDF
        pdf_output = BytesIO()
        doc = SimpleDocTemplate(
            pdf_output, pagesize=A4,
            topMargin=1.5*cm, bottomMargin=1.5*cm,
            leftMargin=2*cm, rightMargin=2*cm
        )
        
        # 样式定义
        style_title = ParagraphStyle(
            'CustomTitle', fontName=font_name, fontSize=22,
            textColor=C_PRIMARY, alignment=TA_LEFT,
            spaceAfter=4, leading=28
        )
        style_meta = ParagraphStyle(
            'Meta', fontName=font_name, fontSize=9,
            textColor=C_MUTED, alignment=TA_LEFT,
            spaceAfter=16, leading=12
        )
        style_section_title = ParagraphStyle(
            'SectionTitle', fontName=font_name, fontSize=14,
            textColor=C_ACCENT, alignment=TA_LEFT,
            spaceBefore=20, spaceAfter=10, leading=18
        )
        style_subsection = ParagraphStyle(
            'SubSection', fontName=font_name, fontSize=11,
            textColor=C_DARK, alignment=TA_LEFT,
            spaceBefore=12, spaceAfter=6, leading=14
        )
        style_transcript = ParagraphStyle(
            'Transcript', fontName=font_name, fontSize=9.5,
            textColor=C_TEXT, alignment=TA_LEFT,
            leading=16, spaceAfter=2
        )
        style_item = ParagraphStyle(
            'Item', fontName=font_name, fontSize=10,
            textColor=C_TEXT, alignment=TA_LEFT,
            leading=15, leftIndent=6, spaceAfter=3
        )
        style_keyword = ParagraphStyle(
            'Keyword', fontName=font_name, fontSize=9,
            textColor=C_PRIMARY, alignment=TA_LEFT,
            leading=14
        )
        style_footer = ParagraphStyle(
            'Footer', fontName=font_name, fontSize=8,
            textColor=C_MUTED, alignment=TA_CENTER
        )
        
        story = []
        
        # === 标题区域（带背景色） ===
        title_text = Paragraph(title, style_title)
        meta_text = Paragraph(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", style_meta)
        
        title_table = Table([[title_text], [meta_text]], colWidths=[16*cm])
        title_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), C_BG_LIGHT),
            ('LEFTPADDING', (0, 0), (-1, -1), 16),
            ('RIGHTPADDING', (0, 0), (-1, -1), 16),
            ('TOPPADDING', (0, 0), (0, 0), 16),
            ('BOTTOMPADDING', (0, 0), (0, 0), 2),
            ('TOPPADDING', (0, 1), (0, 1), 2),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 16),
            ('LINEBELOW', (0, -1), (-1, -1), 3, C_PRIMARY),
        ]))
        story.append(title_table)
        story.append(Spacer(1, 6))
        
        # === 关键词区域 ===
        if keywords:
            kw_cells = []
            for kw in keywords:
                kw_para = Paragraph(f"#{kw}", style_keyword)
                kw_cells.append(kw_para)
            
            # 每行放 4 个关键词
            rows = []
            for i in range(0, len(kw_cells), 4):
                row = kw_cells[i:i+4]
                while len(row) < 4:
                    row.append(Paragraph("", style_keyword))
                rows.append(row)
            
            kw_table = Table(rows, colWidths=[4*cm]*4)
            kw_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), C_PRIMARY_LIGHT),
                ('TEXTCOLOR', (0, 0), (-1, -1), C_PRIMARY),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('ROUNDEDCORNERS', [4, 4, 4, 4]),
            ]))
            story.append(kw_table)
            story.append(Spacer(1, 16))
        
        # === 转写文本区域 ===
        story.append(Paragraph("转写文本", style_section_title))
        
        # 转写内容放在带背景的表格中
        transcript_lines = []
        for line in transcript.split('\n'):
            if line.strip():
                safe_line = line.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                transcript_lines.append([Paragraph(safe_line, style_transcript)])
        
        if transcript_lines:
            transcript_table = Table(transcript_lines, colWidths=[16*cm])
            transcript_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), C_BG_LIGHT),
                ('LEFTPADDING', (0, 0), (-1, -1), 12),
                ('RIGHTPADDING', (0, 0), (-1, -1), 12),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('TOPPADDING', (0, 0), (0, 0), 10),
                ('BOTTOMPADDING', (0, -1), (-1, -1), 10),
                ('LINEBEFORE', (0, 0), (0, -1), 3, C_PRIMARY),
            ]))
            story.append(transcript_table)
        
        # === 笔记内容区域 ===
        story.append(Paragraph("笔记内容", style_section_title))
        
        for section in sections:
            section_name = section.get("name", "内容")
            items = section.get("items", [])
            
            # 每个section作为一个整体保持不分页
            section_content = []
            section_content.append(Paragraph(section_name, style_subsection))
            
            for item in items:
                safe_item = item.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                section_content.append(Paragraph(f"• {safe_item}", style_item))
            
            section_content.append(Spacer(1, 4))
            
            # 用表格包裹，添加左边框
            sec_rows = [[c] for c in section_content]
            sec_table = Table(sec_rows, colWidths=[16*cm])
            sec_table.setStyle(TableStyle([
                ('LEFTPADDING', (0, 0), (-1, -1), 12),
                ('RIGHTPADDING', (0, 0), (-1, -1), 12),
                ('TOPPADDING', (0, 0), (-1, -1), 2),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('TOPPADDING', (0, 0), (0, 0), 8),
                ('BOTTOMPADDING', (0, -1), (-1, -1), 8),
                ('LINEBEFORE', (0, 0), (0, -1), 2, C_PRIMARY_LIGHT),
            ]))
            story.append(KeepTogether(sec_table))
            story.append(Spacer(1, 8))
        
        # 页脚
        story.append(Spacer(1, 20))
        story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER))
        story.append(Spacer(1, 6))
        story.append(Paragraph("由音频笔记助手生成", style_footer))
        
        doc.build(story)
        
        safe_title = quote(title, safe='')
        response = make_response(pdf_output.getvalue())
        response.headers["Content-Type"] = "application/pdf"
        response.headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{safe_title}.pdf"
        
        return response
    
    except Exception as e:
        print(f"[API] 导出 PDF 失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/history", methods=["GET"])
def api_get_history():
    """获取历史记录列表"""
    try:
        history = load_history()
        # 按时间倒序，只返回摘要信息
        summary_list = []
        for item in reversed(history):
            summary_list.append({
                "id": item.get("id"),
                "title": item.get("title"),
                "created_at": item.get("created_at"),
                "source": item.get("source", ""),
                "has_notes": bool(item.get("notes"))
            })
        return jsonify(summary_list)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/history/<record_id>", methods=["GET"])
def api_get_history_detail(record_id):
    """获取单条历史记录详情"""
    try:
        history = load_history()
        for item in history:
            if item.get("id") == record_id:
                return jsonify(item)
        return jsonify({"error": "记录不存在"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/history", methods=["POST"])
def api_save_history():
    """保存历史记录"""
    try:
        data = request.get_json()
        transcript = data.get("transcript", "")
        title = data.get("title", "")
        notes = data.get("notes")
        source = data.get("source", "")
        
        if not transcript:
            return jsonify({"error": "转写文本为空"}), 400
        
        history = load_history()
        
        record = {
            "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "title": title or f"音频笔记_{datetime.now().strftime('%m-%d %H:%M')}",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "transcript": transcript,
            "notes": notes
        }
        
        history.append(record)
        save_history(history)
        
        return jsonify({"success": True, "id": record["id"]})
    except Exception as e:
        print(f"[API] 保存历史记录失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/history/<record_id>", methods=["DELETE"])
def api_delete_history(record_id):
    """删除历史记录"""
    try:
        history = load_history()
        new_history = [item for item in history if item.get("id") != record_id]
        
        if len(new_history) == len(history):
            return jsonify({"error": "记录不存在"}), 404
        
        save_history(new_history)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def main():
    """启动服务"""
    app.run(host="0.0.0.0", port=5000, debug=False)