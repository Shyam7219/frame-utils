import io, sys, zipfile, urllib.request, collections
class R(io.RawIOBase):
    def __init__(s, u):
        s.u=u; s.p=0; s.n=int(urllib.request.urlopen(urllib.request.Request(u, method="HEAD")).headers["Content-Length"])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s, k=-1):
        if k<0: k=s.n-s.p
        if k==0 or s.p>=s.n: return b""
        r=urllib.request.Request(s.u, headers={"Range": f"bytes={s.p}-{min(s.n,s.p+k)-1}"}); d=urllib.request.urlopen(r).read(); s.p+=len(d); return d
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def main():
    u=sys.argv[1]; z=zipfile.ZipFile(io.BufferedReader(R(u), 1<<20)); n=z.infolist()
    print(len(n), "entries, total", round(sum(i.file_size for i in n)/1e9,1), "GB")
    c=collections.Counter(); s=collections.Counter()
    for i in n: e=i.filename.rsplit('.',1)[-1] if '.' in i.filename.split('/')[-1] else '(dir)'; c[e]+=1; s[e]+=i.file_size
    for e,k in c.most_common(12): print(f"  .{e}: {k} files, {s[e]/1e9:.2f} GB")
    for i in n[:45]: print(i.filename, i.file_size)
    
if __name__=='__main__': main()
