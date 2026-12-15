import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import openpyxl
import requests
import urllib3
import urllib.parse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_DIR = os.path.join(CASE_DIR, "all")
EXCEL_PATH = os.path.join(CASE_DIR, "知识库文件下载地址.xlsx")

os.makedirs(FILE_DIR, exist_ok=True)

def download_one(idx, name, url, total):
    """下载单个文件，返回 (idx, name, success, msg)"""
    if not url or not name:
        return (idx, name, False, "URL或文件名为空")
    try:
        # 清理文件名中的非法字符
        safe_name = name.replace("/", "_").replace("\\", "_").replace(":", "_").replace("*", "_").replace("?", "_").replace('"', "_").replace("<", "_").replace(">", "_").replace("|", "_")
        filepath = os.path.join(FILE_DIR, safe_name)
        
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            return (idx, safe_name, True, "已存在，跳过")
        
        resp = requests.get(url, timeout=60, verify=False)
        if resp.status_code == 200:
            with open(filepath, "wb") as f:
                f.write(resp.content)
            size_kb = len(resp.content) / 1024
            return (idx, safe_name, True, f"{size_kb:.1f}KB")
        else:
            return (idx, safe_name, False, f"HTTP {resp.status_code}")
    except Exception as e:
        return (idx, safe_name, False, str(e)[:80])

def main():
    print("📖 读取Excel文件...")
    wb = openpyxl.load_workbook(EXCEL_PATH, read_only=True)
    ws = wb.active
    
    tasks = []
    for i, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=1):
        name = row[0]  # Column1.name
        url = row[3]   # Column1.URL
        file_type = row[2]  # Column1.type
        if file_type == "file" and url and name:
            tasks.append((i, name, url))
    
    wb.close()
    total = len(tasks)
    print(f"📋 共 {total} 个文件需要下载")
    print(f"📁 下载目录: {FILE_DIR}")
    
    success_count = 0
    fail_count = 0
    skip_count = 0
    start_time = time.time()
    
    # 使用线程池并发下载
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = []
        for idx, name, url in tasks:
            futures.append(executor.submit(download_one, idx, name, url, total))
        
        for future in as_completed(futures):
            idx, name, ok, msg = future.result()
            if ok:
                if "跳过" in msg:
                    skip_count += 1
                else:
                    success_count += 1
            else:
                fail_count += 1
            
            done = success_count + fail_count + skip_count
            if done % 50 == 0 or done == total:
                elapsed = time.time() - start_time
                print(f"  进度: {done}/{total} (成功:{success_count} 跳过:{skip_count} 失败:{fail_count}) 耗时:{elapsed:.0f}s")
            
            if not ok and fail_count <= 20:
                print(f"  ❌ [{idx}] {name}: {msg}")
    
    elapsed = time.time() - start_time
    print(f"\n✅ 下载完成!")
    print(f"   新下载: {success_count}")
    print(f"   已存在: {skip_count}")
    print(f"   失败: {fail_count}")
    print(f"   总耗时: {elapsed:.1f}s")

if __name__ == "__main__":
    main()
