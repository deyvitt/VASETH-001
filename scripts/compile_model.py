import py_compile
try:
    py_compile.compile('model/model.py', doraise=True)
    print('compiled ok')
except Exception as e:
    print('compile error:', e)
    raise
