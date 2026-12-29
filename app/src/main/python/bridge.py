import json, os, shutil
import chess, chess.engine, numpy as np
import core

scanner = core.Engine()
sf = None

def process(data, w, h, row, pix):
    a = np.frombuffer(bytes(data), np.uint8)[:row * h].reshape(h, row)
    bgr = np.ascontiguousarray(a[:, :w * pix].reshape(h, w, pix)[:, :, 2::-1])  # RGBA -> BGR без padding
    r = scanner.process_frame(bgr)
    return json.dumps(dict(found=r.found, fen=r.fen, grid=r.grid, geom=r.geom, wb=r.white_bottom,
        pending=r.pending, held=r.held, msg=r.msg or r.notice or ", ".join(r.problems), ok=not r.problems))

def reset(): scanner.reset_position()
def teach():
    s = scanner.learn_start_now(); scanner.refresh(); return s
def set_turn(mode):
    scanner.turn_mode = mode; scanner.refresh()

def _start(native_dir, files_dir):
    path = os.path.join(native_dir, "libstockfish.so")
    try:
        return chess.engine.SimpleEngine.popen_uci(path, timeout=30)
    except PermissionError:  # запасной путь; на Android 10+ система может запретить и его
        copy = os.path.join(files_dir, "stockfish")
        shutil.copy(path, copy); os.chmod(copy, 0o755)
        return chess.engine.SimpleEngine.popen_uci(copy, timeout=30)

def analyse(native_dir, files_dir, fen, depth, ms, threads, lines):
    global sf
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        return json.dumps(dict(text="Нет анализа: конец партии или позиция некорректна", moves=[]))
    try:
        if sf is None:
            sf = _start(native_dir, files_dir)
            sf.configure({"Hash": 64})
        sf.configure({"Threads": threads})
        infos = sf.analyse(board, chess.engine.Limit(depth=depth, time=ms / 1000), multipv=lines)
    except Exception as e:
        stop_engine()
        return json.dumps(dict(text=f"Stockfish: {e!r}", moves=[]))
    text, moves = [], []
    for i in infos:
        if not i.get("pv"): continue
        s, m = i["score"].white(), i["pv"][0]
        ev = f"#{s.mate()}" if s.is_mate() else f"{s.score() / 100:+.2f}"
        text.append(f"{ev}  d{i.get('depth', 0)}  {board.variation_san(i['pv'][:6])}")
        moves.append([core.square_to_screen(q, scanner.tracker.white_bottom) for q in (m.from_square, m.to_square)])
    return json.dumps(dict(text="\n".join(text), moves=moves))

def stop_engine():
    global sf
    if sf is not None:
        try: sf.close()
        except Exception: pass
        sf = None
