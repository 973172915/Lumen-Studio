import sys
print("python", sys.version.split()[0])
for mod in ["torch", "numpy", "onnxruntime", "pip", "PIL"]:
    try:
        m = __import__(mod)
        print(f"  {mod:12} OK      {getattr(m, '__version__', '')}")
    except Exception:
        print(f"  {mod:12} MISSING")
