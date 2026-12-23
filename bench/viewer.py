#!/usr/bin/env python3
"""Live view of a batched run: start run.c with DEMO_STREAM=1 and show one
sequence's text at a time, with every sequence's progress in a grid.

  python3 bench/viewer.py ./run stories110M.bin -b 32 -n 256 -t 1 -i "Once upon a time"

Keys: left/right (h/l) previous/next sequence, up/down (k/j) one row of the
grid, a: first line of every sequence, q: quit (after the run, or to stop it).
"""
import curses, os, subprocess, sys, threading, time, locale

locale.setlocale(locale.LC_ALL, "")
cmd = sys.argv[1:]
B = int(cmd[cmd.index("-b") + 1]) if "-b" in cmd else 1
text = [""] * B
ntok = [0] * B
done = [False] * B
state = {"t0": None, "t1": None, "err": ""}
lock = threading.Lock()


def reader(proc):
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        b, _, piece = line.partition("\t")
        if not b.isdigit():
            continue
        b = int(b)
        with lock:
            if state["t0"] is None:
                state["t0"] = time.time()
            if piece == "\x04":
                done[b] = True
            else:
                text[b] += piece.replace("\\n", "\n").replace("\\\\", "\\")
                ntok[b] += 1
            if all(done) and state["t1"] is None:
                state["t1"] = time.time()
    with lock:
        if state["t1"] is None:
            state["t1"] = time.time()
            for b in range(B):
                done[b] = True


def wrap(s, width):
    out = []
    for para in s.split("\n"):
        while len(para) > width:
            cut = para.rfind(" ", 0, width)
            cut = width if cut <= 0 else cut
            out.append(para[:cut])
            para = para[cut:].lstrip(" ")
        out.append(para)
    return out


def main(scr):
    curses.curs_set(0)
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_YELLOW)
    curses.init_pair(2, curses.COLOR_GREEN, -1)
    curses.init_pair(3, curses.COLOR_YELLOW, -1)
    scr.timeout(100)
    start = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            env=dict(os.environ, DEMO_STREAM="1"))
    threading.Thread(target=reader, args=(proc,), daemon=True).start()
    sel, overview = 0, False
    cols = 8
    while True:
        H, W = scr.getmaxyx()
        scr.erase()
        with lock:
            t0, t1 = state["t0"], state["t1"]
            now = t1 or time.time()
            el = now - (t0 or start) if t0 else 0.0
            total = sum(ntok)
            ndone = sum(done)
            head = "ours: %d users at once  %5.1f s  %d tokens  %.0f tok/s  done %d/%d" % (
                B, el, total, total / el if el > 0 else 0, ndone, B)
            scr.addnstr(0, 0, head, W - 1, curses.A_BOLD | (curses.color_pair(2) if t1 else 0))
            # grid of sequences
            rows = (B + cols - 1) // cols
            cw = max(8, (W - 1) // cols)
            gy = H - rows - 1
            for b in range(B):
                r, c = divmod(b, cols)
                mark = "ok" if done[b] else "%3d" % ntok[b]
                cell = (" %02d %s" % (b + 1, mark)).ljust(cw - 1)[:cw - 1]
                attr = curses.color_pair(1) if b == sel else (curses.color_pair(2) if done[b] else 0)
                if gy + r < H and c * cw < W - 1:
                    scr.addnstr(gy + r, c * cw, cell, W - 1 - c * cw, attr)
            scr.addnstr(H - 1, 0, "<-/-> sequence   up/down row   a: all   q: quit", W - 1, curses.A_DIM)
            # body
            top, bot = 2, gy - 1
            if overview:
                scr.addnstr(1, 0, "first line of every sequence", W - 1, curses.color_pair(3))
                for b in range(min(B, bot - top)):
                    first = text[b].replace("\n", " ")
                    scr.addnstr(top + b, 0, "%02d %s" % (b + 1, first), W - 1)
            else:
                scr.addnstr(1, 0, "sequence %02d / %d  (%d tokens%s)" % (sel + 1, B, ntok[sel], ", done" if done[sel] else ""),
                            W - 1, curses.color_pair(3))
                lines = wrap(text[sel], W - 1)
                lines = lines[-(bot - top):] if bot > top else []
                for i, l in enumerate(lines):
                    scr.addnstr(top + i, 0, l, W - 1)
        scr.refresh()
        k = scr.getch()
        if k in (ord("q"), ord("Q")):
            if proc.poll() is None:
                proc.terminate()
            break
        elif k in (curses.KEY_RIGHT, ord("l")):
            sel, overview = (sel + 1) % B, False
        elif k in (curses.KEY_LEFT, ord("h")):
            sel, overview = (sel - 1) % B, False
        elif k in (curses.KEY_DOWN, ord("j")):
            sel, overview = (sel + cols) % B, False
        elif k in (curses.KEY_UP, ord("k")):
            sel, overview = (sel - cols) % B, False
        elif k in (ord("a"), ord("A")):
            overview = not overview


curses.wrapper(main)
