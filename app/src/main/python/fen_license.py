class _Info:
    message = ""
class _Guard:
    info = _Info()
    def ok(self): return True
guard = _Guard()
