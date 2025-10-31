import os
import shutil
from yt_dlp import YoutubeDL
from moviepy.editor import VideoFileClip, concatenate_videoclips

PLAYLIST_URL = "YOUR_PLAYLIST_URL_HERE"
DOWNLOAD_DIR = "timelapses"
NUM_VIDEOS = 30  # number of *working* videos to download


def get_available_videos(playlist_url, num_videos):
    """Fetch playlist entries and filter out 403/unavailable ones."""
    ydl_opts = {"extract_flat": True, "quiet": True, "skip_download": True}
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)

    all_videos = info.get("entries", [])
    working_videos = []

    for v in reversed(all_videos):  # newest first
        if not v:
            continue
        url = f"https://www.youtube.com/watch?v={v['id']}"
        title = v.get("title", "Unknown")

        # Check if we can get direct download info (without downloading)
        try:
            with YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
                ydl.extract_info(url, download=False)
            working_videos.append((title, url))
            print(f"✅ {title}")
        except Exception as e:
            print(f"❌ Skipping {title}: {e}")

        if len(working_videos) >= num_videos:
            break

    return working_videos


def download_videos(videos, download_dir):
    os.makedirs(download_dir, exist_ok=True)
    paths = []
    ydl_opts = {
        "outtmpl": os.path.join(download_dir, "%(title)s.%(ext)s"),
        "format": "mp4",
        "quiet": False,
        "noprogress": False,
    }

    with YoutubeDL(ydl_opts) as ydl:
        for title, url in videos:
            try:
                info = ydl.extract_info(url, download=True)
                paths.append(ydl.prepare_filename(info))
            except Exception as e:
                print(f"⚠️ Failed to download {title}: {e}")
    return paths


def merge_videos(video_files, output="merged.mp4"):
    existing = [v for v in video_files if os.path.exists(v)]
    if not existing:
        print("❌ No videos found to merge.")
        return

    clips = []
    for v in existing:
        try:
            clips.append(VideoFileClip(v, audio=False))
        except Exception as e:
            print(f"⚠️ Skipping {v}: {e}")

    if not clips:
        print("❌ No valid clips to merge.")
        return

    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(output, codec="libx264", audio=False)
    print(f"✅ Merged video saved as {output}")


if __name__ == "__main__":
    link_kist = [
        "https://youtube.com/playlist?list=PLJJsUvjaAxoXhKSraezRcoxJvKsEeZS7z&si=SeMKI_rntCV2rBzC",
        "https://youtube.com/playlist?list=PLJJsUvjaAxoVZmB6QGTFACn96Rr_wfVzd&si=5Ccz9RrF78Y670DD",
        "https://youtube.com/playlist?list=PLJJsUvjaAxoX3Lvb_70BcotKcI_rHYiKe&si=EAs6jk_YEaJlYuW_",
        "https://youtube.com/playlist?list=PLJJsUvjaAxoUjGopxk82ahL0PNYVphNi1&si=rVlqQbPnuNHzRYcM",
        "https://youtube.com/playlist?list=PLJJsUvjaAxoWywdy7XwhjctbsBT9oqa5a&si=F2RjLM-uL_bQc9QJ",
        "https://youtube.com/playlist?list=PLJJsUvjaAxoXRD-TPO5xA9Hy6Pphzh2AS&si=rgrdIWeeZ45o4qgM",
        "https://youtube.com/playlist?list=PLJJsUvjaAxoXMcUCut8qZEx3P9u92ScpC&si=UZJxEKEH5Wqd0L9B"
    ]
    i = 1
    for link in link_kist:
    #playlist_url = "https://youtube.com/playlist?list=PLJJsUvjaAxoXpBdbAWSN9FUx3rSyc5bKZ&si=9lAOsVTWUCGUkVnV"
        count = 30
        videos = get_available_videos(link, count)
        print(f"📥 Downloading {len(videos)} videos...")
        downloaded_files = download_videos(videos, "downloads")
        merge_videos(downloaded_files, output=f"looped_merge_{i}.mp4")
        shutil.rmtree("downloads")
        i += 1
