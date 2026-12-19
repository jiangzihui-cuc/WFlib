"""VS Code 运行辅助：统一设置路径/线程数，并以脚本方式运行某个文件。"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PYLIBS = r"C:\Users\哇哈哈哈哈\Documents\deepseek-harness\default-workspace\pylibs"
os.environ.setdefault("OMP_NUM_THREADS", "6")
for _p in (ROOT, PYLIBS):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(ROOT)


def run(*parts, args=()):
    script = os.path.join(ROOT, *parts)
    script_dir = os.path.dirname(script)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [script, *args]
    print("=" * 70)
    print("RUN:", "/".join(parts), " ".join(args))
    print("=" * 70)
    runpy.run_path(script, run_name="__main__")
