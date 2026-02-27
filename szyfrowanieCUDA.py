import argparse
import os
import time
import hashlib
from math import ceil
from collections import OrderedDict

import cupy as cp
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **k: x

# Parse size (4K, 8M, etc.)
def parse_size(s: str) -> int:
    s = s.strip().upper()
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    if s.endswith("M"):
        return int(float(s[:-1]) * 1024**2)
    if s.endswith("G"):
        return int(float(s[:-1]) * 1024**3)
    return int(s)

def parse_key(key_arg: str) -> bytes:
    if key_arg.startswith("0x") or (
        len(key_arg) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in key_arg)
    ):
        try:
            return bytes.fromhex(key_arg[2:] if key_arg.startswith("0x") else key_arg)
        except Exception:
            return key_arg.encode("utf-8")
    return key_arg.encode("utf-8")

def sha256_stream(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# GPU kernel (CUDA)
xor_kernel = cp.RawKernel(r'''
extern "C" __global__
void xor_kernel(unsigned char* data, const size_t n,
                const unsigned char* key, const size_t keylen,
                const size_t offset)
{
    size_t i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;

    size_t keypos = (offset + i) % keylen;
    data[i] ^= key[keypos];
}
''', 'xor_kernel')

def launch_xor_gpu(arr_gpu, key_gpu, keylen, block_offset):
    n = arr_gpu.size
    threads = 256
    blocks = (n + threads - 1) // threads
    xor_kernel((blocks,), (threads,),
               (arr_gpu, n, key_gpu, keylen, block_offset))

def main():
    parser = argparse.ArgumentParser(description="GPU XOR pipeline (CUDA via CuPy)")
    parser.add_argument("input")
    parser.add_argument("key")
    parser.add_argument("output")
    parser.add_argument("--block-size", default="8M")
    parser.add_argument("--inflight", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    block_size = parse_size(args.block_size)
    key = parse_key(args.key)

    if not key:
        raise SystemExit("Key cannot be empty.")

    filesize = os.path.getsize(args.input)
    block_count = ceil(filesize / block_size)

    print(f"Input: {args.input} ({filesize} bytes)")
    print(f"Block size: {block_size} bytes, Blocks: {block_count}")
    print(f"Key: {len(key)} bytes, Pipeline: {args.inflight}")
    print(f"CUDA device: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")

    key_gpu = cp.asarray(np.frombuffer(key, dtype=np.uint8))
    keylen = np.uint64(len(key))

    sha_in = hashlib.sha256()
    sha_out = hashlib.sha256()
    start = time.time()

    in_flight = OrderedDict()
    next_submit = 0
    next_write = 0

    with open(args.input, "rb") as fin, open(args.output, "wb") as fout:

        # Pre-fill pipeline
        while next_submit < block_count and len(in_flight) < args.inflight:
            fin.seek(next_submit * block_size)
            data = fin.read(block_size)
            sha_in.update(data)

            host_arr = np.frombuffer(data, dtype=np.uint8)
            arr_gpu = cp.asarray(host_arr)

            launch_xor_gpu(arr_gpu, key_gpu, keylen, next_submit * block_size)
            stream = cp.cuda.Stream.null
            out_future = cp.asnumpy(arr_gpu)

            in_flight[next_submit] = (arr_gpu, out_future)
            next_submit += 1

        pbar = tqdm(total=block_count, disable=args.no_progress)

        while in_flight:
            # try writing ready blocks
            while next_write in in_flight:
                arr_gpu, out_future = in_flight.pop(next_write)
                fout.write(out_future)
                sha_out.update(out_future)

                next_write += 1
                pbar.update(1)

                # submit new block
                if next_submit < block_count:
                    fin.seek(next_submit * block_size)
                    data = fin.read(block_size)
                    sha_in.update(data)

                    host_arr = np.frombuffer(data, dtype=np.uint8)
                    arr_gpu = cp.asarray(host_arr)

                    launch_xor_gpu(arr_gpu, key_gpu, keylen, next_submit * block_size)
                    out_future = cp.asnumpy(arr_gpu)

                    in_flight[next_submit] = (arr_gpu, out_future)
                    next_submit += 1

            if in_flight:
                time.sleep(0.002)

        pbar.close()

    elapsed = time.time() - start
    throughput = (filesize / 1024 / 1024) / elapsed

    print(f"Done in {elapsed:.2f}s  →  {throughput:.2f} MB/s")
    print("SHA256(input):", sha_in.hexdigest())
    print("SHA256(output):", sha_out.hexdigest())

    # VERIFICATION MODE
    if args.verify:
        print("\nVerification phase…")
        tmp = args.output + ".tmp.dec"

        with open(args.output, "rb") as fin, open(tmp, "wb") as fout:
            for blk in range(block_count):
                fin.seek(blk * block_size)
                data = fin.read(block_size)
                arr = cp.asarray(np.frombuffer(data, dtype=np.uint8))
                launch_xor_gpu(arr, key_gpu, keylen, blk * block_size)
                fout.write(cp.asnumpy(arr))

        orig = sha256_stream(args.input)
        dec  = sha256_stream(tmp)

        if orig == dec:
            print("VERIFICATION OK ✔ — decrypted data matches original.")
        else:
            print("VERIFICATION FAILED ✘ — data differs!")

        os.remove(tmp)

if __name__ == "__main__":
    main()
