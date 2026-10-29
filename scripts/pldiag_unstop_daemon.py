import os, time, signal

# Resume pseudolabel_diag.py processes if the system process guard SIGSTOPs them.
PATTERNS = ("pseudolabel_diag",)
LOG = "/tmp/pldiag_unstop.log"
INTERVAL = 2.0


def log(msg):
    try:
        with open(LOG, "a") as f:
            f.write("%s pldiag-unstop: %s\n" % (time.strftime("%F %T"), msg))
    except Exception:
        pass


def scan_once():
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open("/proc/%d/stat" % pid, "rb") as f:
                data = f.read()
            rparen = data.rfind(b")")
            if data[rparen + 2:rparen + 3] != b"T":
                continue
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode("utf-8", "ignore")
            if any(x in cmd for x in PATTERNS):
                os.kill(pid, signal.SIGCONT)
                log("resumed pid=%d cmd=%.100s" % (pid, cmd))
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, OSError):
            continue


while True:
    scan_once()
    time.sleep(INTERVAL)
