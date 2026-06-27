"""Bilibili 音频下载模块 - 直接调用B站API"""
import os
import re
import requests
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, parse_qs

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_settings, PROJECT_ROOT


class BilibiliDownloader:
    """B站音频下载器"""

    def __init__(self, save_dir: Optional[str] = None, cookie: str = ""):
        settings = get_settings()
        if save_dir is None:
            save_dir = str(PROJECT_ROOT / settings.temp_dir)
        self.save_dir = save_dir
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://www.bilibili.com",
            "Cookie": cookie
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def extract_bvid(self, url_or_bvid: str) -> str:
        """从URL或直接输入中提取BV号"""
        if url_or_bvid.startswith("BV"):
            return url_or_bvid

        parsed = urlparse(url_or_bvid)
        if parsed.hostname and 'bilibili.com' in parsed.hostname:
            match = re.search(r'/video/(BV[\w]+)', parsed.path)
            if match:
                return match.group(1)
            query = parse_qs(parsed.query)
            if 'bvid' in query:
                return query['bvid'][0]

        return url_or_bvid

    def get_video_info(self, bvid: str) -> dict:
        """获取视频信息"""
        api_url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
        response = self.session.get(api_url, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data['code'] != 0:
            raise ValueError(f"获取视频信息失败: {data.get('message', 'Unknown error')}")

        return data['data']

    def get_audio_url(self, bvid: str, cid: int) -> str:
        """获取音频URL"""
        play_url = f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&fnval=0&fnver=0&fourk=1"
        response = self.session.get(play_url, timeout=10)
        data = response.json()

        if data['code'] == 0 and data['data']['durl']:
            return data['data']['durl'][0]['url']

        play_url = f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&fnval=16&fnver=0&fourk=1"
        response = self.session.get(play_url, timeout=10)
        data = response.json()

        if data['code'] == 0 and data['data']['dash']:
            if data['data']['dash'].get('audio'):
                return data['data']['dash']['audio'][0]['baseUrl']
            if data['data']['dash'].get('video'):
                return data['data']['dash']['video'][0]['baseUrl']

        raise ValueError("无法获取音频URL")

    def download_file(self, url: str, filepath: str) -> bool:
        """下载文件"""
        try:
            response = self.session.get(url, stream=True, timeout=60)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0

            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

            return True
        except Exception as e:
            print(f"下载失败: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            return False

    def download(self, url_or_bvid: str, filename: str = None) -> str:
        """
        下载音频

        Args:
            url_or_bvid: B站视频URL或BV号
            filename: 保存的文件名（不含扩展名），默认使用视频标题

        Returns:
            保存的文件路径（mp3格式）
        """
        bvid = self.extract_bvid(url_or_bvid)
        print(f"[Bilibili] 正在获取视频信息: {bvid}")

        video_info = self.get_video_info(bvid)
        title = video_info['title']
        cid = video_info['cid']

        title = re.sub(r'[\\/:*?"<>|]', '_', title)

        if not filename:
            filename = title

        print(f"[Bilibili] 视频标题: {title}")
        print("[Bilibili] 正在获取音频地址...")
        audio_url = self.get_audio_url(bvid, cid)

        os.makedirs(self.save_dir, exist_ok=True)
        filepath = os.path.join(self.save_dir, f"{filename}.mp3")

        counter = 1
        while os.path.exists(filepath):
            filepath = os.path.join(self.save_dir, f"{filename}_{counter}.mp3")
            counter += 1

        print(f"[Bilibili] 正在下载音频至: {filepath}")

        if self.download_file(audio_url, filepath):
            print(f"[Bilibili] 下载完成: {filepath}")
            return filepath
        else:
            raise RuntimeError("下载失败")


def download_bilibili_audio(
    url: str,
    output_dir: Optional[str] = None,
    progress_callback=None
) -> str:
    """
    从 Bilibili 下载视频并提取音频

    Args:
        url: Bilibili 视频链接
        output_dir: 输出目录，默认为 temp 目录
        progress_callback: 进度回调函数

    Returns:
        下载的音频文件路径（mp3格式）
    """
    downloader = BilibiliDownloader(save_dir=output_dir)
    return downloader.download(url)


def is_bilibili_url(url: str) -> bool:
    """检查是否为 Bilibili 链接"""
    patterns = [
        r"https?://www\.bilibili\.com/video/",
        r"https?://bilibili\.com/video/",
        r"https?://b23\.tv/",
        r"https?://www\.bilibili\.com/bangumi/play/",
    ]
    return any(re.search(pattern, url) for pattern in patterns) or url.startswith("BV")