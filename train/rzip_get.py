import io, sys, re, os, zipfile
sys.path.insert(0, os.path.dirname(__file__)); from rzip import R  # noqa
u, pat, out = sys.argv[1], re.compile(sys.argv[2]), sys.argv[3]
z = zipfile.ZipFile(io.BufferedReader(R(u), 1 << 22))
for i in z.infolist():
    if pat.search(i.filename) and not i.is_dir():
        d = os.path.join(out, i.filename); os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.exists(d) and os.path.getsize(d) == i.file_size: continue
        with z.open(i) as f, open(d, "wb") as g:
            while True:
                b = f.read(1 << 22)
                if not b: break
                g.write(b)
        print("got", i.filename, i.file_size, flush=True)
