"""Ordered stereo prefetch for Step 09, independent of scene labels."""
from contextlib import closing
from queue import Full, Queue
from threading import Event, Thread
from time import perf_counter


def prefetch_pairs(pairs):
    """Decode and rectify on one producer, leaving tracking on the caller."""
    buffer = Queue(maxsize=8)
    stop = Event()
    end = object()

    def put(item):
        while not stop.is_set():
            try:
                buffer.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def produce():
        try:
            with closing(pairs):
                for pair in pairs:
                    if not put(pair):
                        return
        except BaseException as exc:
            put(exc)
        else:
            put(end)

    producer = Thread(target=produce, name="rectify-pairs", daemon=True)
    producer.start()
    wait = 0.0
    count = 0
    try:
        while True:
            start = perf_counter()
            item = buffer.get()
            wait += perf_counter() - start
            if item is end:
                break
            if isinstance(item, BaseException):
                raise item
            count += 1
            yield item
    finally:
        stop.set()
        producer.join()
        print(f"[prefetch] frames={count} wait={wait:.4f}s depth={buffer.maxsize}", flush=True)
