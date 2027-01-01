"""Check peer isolation and lane reuse on an idle loopback Drama 3 server with /metrics and --parallel 2."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import time
import urllib.request


TEXTS = ("The ferry leaves at seven, so we should be at the pier by half past six.",
         "A quiet library opens early on Saturdays and closes before dinner.")


def metrics(open_url):
    with open_url("/metrics") as response:
        values = {row[0]: int(row[1]) for row in map(str.split, response.read().decode().splitlines())
                  if row and row[0] in ("tensorfold:requests_running", "tensorfold:client_disconnections_total")}
    return values["tensorfold:requests_running"], values["tensorfold:client_disconnections_total"]


def check(open_url, requests):
    def run(indices, drop=None):
        with ExitStack() as stack:
            replies = {}
            # Read the first audio from each request in order, keeping the previous stream open.
            for i in indices:
                response = stack.enter_context(open_url("/v1/audio/speech", requests[i]))
                first = response.read1(4096)
                if not first or not response.chunked or response.headers.get_content_type() != "audio/pcm":
                    raise RuntimeError(f"voice {i}: expected a nonempty chunked PCM stream")
                replies[i] = response, first
            if len(indices) == 2:
                running, before = metrics(open_url)
                if running != 2:
                    raise RuntimeError(f"expected two active syntheses after first audio, saw {running}")
            if drop is not None:
                response, _ = replies.pop(drop)
                response.close()
            hashes = {}
            for i, (response, first) in replies.items():
                pcm = first + response.read()
                response.close()
                if len(pcm) % 2:
                    raise RuntimeError(f"voice {i}: incomplete PCM16 sample")
                hashes[i] = hashlib.sha256(pcm).hexdigest()
            if drop is not None:
                # The server counts a disconnected client after waiting for cancellation.
                deadline = time.monotonic() + 5
                while metrics(open_url) != (0, before + 1):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"voice {drop}: expected one disconnect and both lanes released")
                    time.sleep(0.05)
            return hashes

    solo = {i: run([i])[i] for i in (0, 1)}
    if solo[0] == solo[1]:
        raise RuntimeError("solo requests produced identical PCM")
    for drop in (None, 0, 1, None):
        for i, digest in run([0, 1], drop).items():
            if digest != solo[i]:
                raise RuntimeError(f"voice {i} after dropping {drop}: concurrent PCM differs from solo")
    return solo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="drama-3")
    parser.add_argument("--voices", nargs=2, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--server-defaults", action="store_true", help="omit temperature for greedy-only servers")
    args = parser.parse_args()
    if args.voices[0] == args.voices[1]:
        parser.error("supply two distinct voice IDs")
    sampling = {} if args.server_defaults else {"temperature": 0}
    requests = [dict(model=args.model, input=text, voice=voice, response_format="pcm", stream=True, **sampling)
                for text, voice in zip(TEXTS, args.voices)]
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open_url(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", data, {"Content-Type": "application/json"})
        return client.open(request, timeout=args.timeout)

    print(json.dumps({"solo_sha256": check(open_url, requests), "disconnects_checked": 2}))


if __name__ == "__main__":
    main()
