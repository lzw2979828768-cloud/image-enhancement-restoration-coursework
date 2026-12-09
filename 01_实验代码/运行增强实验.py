"""从空内核运行增强 Notebook，更新固定的当前结果目录。"""
from pathlib import Path
import json
import sys
import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / '01_实验代码/02_手写文字图_增强与方法对比.ipynb'
    output = root / '04_当前结果/手写文字图_增强过程_含图.ipynb'
    record = root / '04_当前结果/完整运行记录/manifest.json'
    notebook = nbformat.read(source, as_version=4)
    try:
        NotebookClient(notebook, timeout=240, kernel_name='python3',
                       resources={'metadata': {'path': str(root)}}).execute()
    except Exception:
        if record.exists():
            data = json.loads(record.read_text(encoding='utf-8'))
            data['status'] = 'failed'
            record.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        print('本次运行失败，请查看报错；当前结果目录可能包含部分更新。', file=sys.stderr)
        raise
    nbformat.write(notebook, output)
    print('完成：', output)
    print('结果图：', root / '04_当前结果/手写文字图_当前结果.png')


if __name__ == '__main__':
    main()
