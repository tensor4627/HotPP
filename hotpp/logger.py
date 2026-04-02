import logging
import os


c_formatter = logging.Formatter("%(asctime)s   %(message)s", datefmt='%H:%M:%S')
f_formatter = logging.Formatter("%(message)s")
log_level = {
    "DEBUG":   logging.DEBUG, 
    "INFO":    logging.INFO, 
    "WARNING": logging.WARNING, 
    "ERROR":   logging.ERROR}


def set_logger(name=None, level=["DEBUG", "INFO"], log_path="log.txt"):
    is_rank0 = int(os.environ.get("RANK", "0")) == 0
    c_level, f_level = log_level[level[0]], log_level[level[1]]
    log = logging.getLogger(name)
    log.setLevel(logging.DEBUG)
    if log.hasHandlers():
        log.handlers.clear()
    if is_rank0:
        ch = logging.StreamHandler()
        formatter = logging.Formatter("%(message)s")
        ch.setFormatter(c_formatter)
        ch.setLevel(c_level)
        log.addHandler(ch)
        fh = logging.FileHandler(log_path)
        fh.setFormatter(f_formatter)
        fh.setLevel(f_level)
        log.addHandler(fh)
    else:
        log.addHandler(logging.NullHandler())

