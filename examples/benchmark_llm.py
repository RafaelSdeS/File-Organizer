"""This tool's folders against a local LLM that is asked about each file.

Two ways to use the LLM, both common in LLM file sorters:
  free  names a folder for each file, without seeing the others
  list  also gets the folders made so far, to reuse one or add another
It reads what our reader extracts (up to 5,000 characters; our embedding model
sees ~512 tokens of them) and answers in English for every file, so that a
Portuguese and an English text on one topic can share a folder.

Nothing leaves the machine: start any OpenAI-compatible server on loopback,
for example llama.cpp's, then run this on a folder with known topics:

  llama-server -m Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 \\
      --cache-ram 0 --reasoning off --offline --host 127.0.0.1 --port 8099
  python examples/benchmark_llm.py examples/demo examples/demo_topics.tsv

Keep --cache-ram 0: llama.cpp otherwise keeps past prompts in up to 8 GB of RAM,
only to save time, which ran a 16 GB machine out of memory.

Agreement is the adjusted Rand index (1 = the known topics, 0 = chance), each
"one-off" being its own topic, as in tests/test_quality.py. Stability is the
same index between the full run and two runs on a random 95% of the files, in
another order. Linux and macOS only (the resource module).
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import resource
import shutil
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

from src.document_analyzer.analyzer import DocumentAnalyzer, read_content

URL = "http://127.0.0.1:8099/v1/chat/completions"
RULE = ("You sort files into folders by topic. Reply with the folder name only: a broad topic "
        "in English, 1 to 3 words, that other files on the same subject would share.")
REUSE = "Existing folders: {}. If the file fits one, reply with exactly that name; otherwise create a new one."


def ask(name, text, known=()):
    prompt = "\n".join([RULE, *([REUSE.format(", ".join(known))] if known else []),
                        f"File name: {name}", f"Content:\n{text or '(no text)'}"])
    request = urllib.request.Request(URL, headers={"Content-Type": "application/json"}, data=json.dumps({
        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 0, "max_tokens": 24}).encode())
    # No proxies, as in analyzer._llm_folder_name. A text over the server's
    # context is an HTTP error, which stops the benchmark.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    folder = " ".join(re.findall(r"\w+", reply.strip().splitlines()[0].lower())) if reply.strip() else ""
    if not folder:
        raise ValueError(f"no folder name for {name}: {reply!r}")
    return folder


def llm(folder, files, reuse):
    folder_of, known = {}, {}  # known: a dict keeps the order folders were made in
    for file in files:
        folder_of[file] = ask(file, read_content(os.path.join(folder, file)), known if reuse else ())
        known[folder_of[file]] = True
    return folder_of


def ours(folder, files):
    with tempfile.TemporaryDirectory() as subset:
        for file in files:
            shutil.copy2(os.path.join(folder, file), subset)
        folders = DocumentAnalyzer(use_cache=False).analyze_directory(subset)
    return {file: name for name, members in folders.items() for file in members}


METHODS = {
    "ours": ours,
    "free": lambda folder, files: llm(folder, files, reuse=False),
    "list": lambda folder, files: llm(folder, files, reuse=True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("topics", help="tab-separated, with the columns file and topic")
    parser.add_argument("--methods", default="ours,free,list")
    parser.add_argument("--out", help="write each run's {file: folder} here, as JSON")
    args = parser.parse_args()

    with open(args.topics, encoding="utf-8", newline="") as f:
        topic_of = {row["file"]: row["topic"] for row in csv.DictReader(f, delimiter="\t")}
    files = sorted(topic_of)
    if set(files) != set(os.listdir(args.folder)):
        raise SystemExit(f"{args.topics} doesn't list exactly the files in {args.folder}")
    topics = [file if topic_of[file] == "one-off" else topic_of[file] for file in files]

    runs = {}

    def save():  # after every run: a stopped benchmark keeps the finished ones
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(runs, f, ensure_ascii=False, indent=1)

    for method in args.methods.split(","):
        full = random.Random(0).sample(files, len(files))
        load, started = os.getloadavg()[0], time.perf_counter()
        result = METHODS[method](args.folder, full)
        seconds = time.perf_counter() - started
        runs[method] = [result]
        save()
        print(f"{method}: full run in {seconds:.0f} s, load {load:.0f}", flush=True)
        if method != "free":  # each file on its own: other files and their order change nothing
            for seed in (1, 2):
                part = random.Random(seed).sample(files, round(len(files) * .95))
                runs[method].append(METHODS[method](args.folder, part))
                save()
        labels = [result[file] for file in files]
        homogeneity, completeness, _ = homogeneity_completeness_v_measure(topics, labels)
        stability = [adjusted_rand_score([result[f] for f in part], list(part.values())) for part in runs[method][1:]]
        sizes = collections.Counter(labels).values()
        print(f"{method}: agreement {adjusted_rand_score(topics, labels):.3f}, homogeneity {homogeneity:.2f}, "
              f"completeness {completeness:.2f}, {len(sizes)} folders ({sum(n == 1 for n in sizes)} with one file), "
              f"{seconds:.0f} s ({seconds / len(files):.2f} s a file, load {load:.0f}), "
              f"stability {' '.join(f'{s:.2f}' for s in stability) or 'by design'}", flush=True)
        if method == "ours":
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            print(f"ours: peak memory {peak / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
