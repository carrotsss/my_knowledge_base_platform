import requests
from pathlib import Path

# ===================== 配置区，自行修改 =====================
# 要处理的单个文件路径
SINGLE_FILE_PATH = "知识库文件下载地址.xlsx"

API_URL = "http://10.20.2.11:7003/parse_and_chunk"
TIMEOUT = 6000
# 压缩包保存位置：True = 保存在源文件同目录
SAVE_ZIP_LOCAL = True
# ==========================================================

def process_single_file(file_path: Path):
    """发送单个文件到接口，并保存返回的压缩包"""
    if not file_path.exists():
        print(f"❌ 文件不存在：{file_path.resolve()}")
        return

    print(f"正在处理文件：{file_path.resolve()}")
    try:
        with open(file_path, "rb") as f:
            files_data = {"file": f}
            post_data = {"output_dir": str(file_path.parent.resolve())}
            resp = requests.post(
                url=API_URL,
                files=files_data,
                data=post_data,
                timeout=TIMEOUT
            )

        if resp.status_code == 200:
            print("✅ 接口处理成功")
            # 打印统计信息
            print(f"父块数：{resp.headers.get('X-Father-Chunks')}")
            print(f"细粒度块数：{resp.headers.get('X-Fine-Chunks')}")
            print(f"包大小：{resp.headers.get('X-Zip-Size-KB')} KB")

            # 保存压缩包到本地
            if SAVE_ZIP_LOCAL:
                save_zip_path = file_path.with_name(f"{file_path.stem}_result.zip")
                with open(save_zip_path, "wb") as out_f:
                    out_f.write(resp.content)
                print(f"📦 压缩包已保存至：{save_zip_path.resolve()}")
        else:
            print(f"❌ 请求失败，状态码：{resp.status_code}")
            try:
                print(f"错误详情：{resp.json()}")
            except Exception:
                print(f"返回内容：{resp.text[:500]}")

    except requests.exceptions.Timeout:
        print(f"❌ 请求超时（{TIMEOUT}s）")
    except requests.exceptions.ConnectionError:
        print(f"❌ 无法连接接口 {API_URL}，请检查服务状态")
    except Exception as e:
        print(f"❌ 处理异常：{str(e)}")


if __name__ == "__main__":
    process_single_file(Path(SINGLE_FILE_PATH))
