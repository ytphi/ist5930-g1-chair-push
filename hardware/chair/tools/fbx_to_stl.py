"""Convert the Revit FBX export of the Steelcase Shortcut chair into shortcut_chair.stl
in the same frame as shortcut_chair.xml (meters, Z up, origin on the floor under the
swivel post, +Y toward the backrest).

Usage:  python tools/fbx_to_stl.py path/to/your_export.fbx

Needs only numpy. Reads binary FBX 7.x (what Revit writes)."""
import struct, sys, zlib
import numpy as np

def parse(path):
    d = open(path, 'rb').read()
    if not d.startswith(b'Kaydara FBX Binary'):
        sys.exit('Not a binary FBX file')
    ver = struct.unpack('<I', d[23:27])[0]; big = ver >= 7500
    def node(o):
        if big: end, np_, _ = struct.unpack('<QQQ', d[o:o+24]); o += 24
        else:   end, np_, _ = struct.unpack('<III', d[o:o+12]); o += 12
        nl = d[o]; o += 1
        if end == 0: return None, o
        name = d[o:o+nl].decode('latin1'); o += nl
        props = []
        for _ in range(np_):
            t = chr(d[o]); o += 1
            if t in 'YCILFD':
                f = {'Y':'<h','C':'<?','I':'<i','L':'<q','F':'<f','D':'<d'}[t]; s = struct.calcsize(f)
                props.append(struct.unpack(f, d[o:o+s])[0]); o += s
            elif t in 'fdlib':
                n, enc, cl = struct.unpack('<III', d[o:o+12]); o += 12
                raw = d[o:o+cl]; o += cl
                if enc == 1: raw = zlib.decompress(raw)
                props.append(np.frombuffer(raw, {'f':'<f4','d':'<f8','l':'<i8','i':'<i4','b':'?'}[t], n))
            elif t in 'SR':
                n = struct.unpack('<I', d[o:o+4])[0]; o += 4; props.append(d[o:o+n]); o += n
        kids = []
        while o < end:
            k, o = node(o)
            if k is None: break
            kids.append(k)
        return (name, props, kids), end
    o, top = 27, []
    while o < len(d) - 200:
        n, o = node(o)
        if n is None: break
        top.append(n)
    return top

def main(path, out='shortcut_chair.stl'):
    top = parse(path)
    objs = next(t for t in top if t[0] == 'Objects')
    geos = [k for k in objs[2] if k[0] == 'Geometry' and b'Shortcut' in k[1][1]]
    if not geos: sys.exit('No Shortcut chair geometry found in this FBX')
    g = geos[0]
    V = next(c for c in g[2] if c[0] == 'Vertices')[1][0].reshape(-1, 3) * 0.3048   # Revit FBX is in feet
    I = next(c for c in g[2] if c[0] == 'PolygonVertexIndex')[1][0]
    tris, cur = [], []
    for i in I:
        if i < 0: cur.append(-i - 1); tris += [[cur[0], cur[j], cur[j+1]] for j in range(1, len(cur) - 1)]; cur = []
        else: cur.append(i)
    T = np.array(tris)
    post = V[(V[:, 2] > 0.24) & (V[:, 2] < 0.42) & (np.abs(V[:, 0]) < 0.02)]   # gas post, used as the origin
    origin = np.array([(post[:, 0].min() + post[:, 0].max()) / 2, (post[:, 1].min() + post[:, 1].max()) / 2, 0])
    W = V - origin
    with open(out, 'wb') as f:
        f.write(b'Steelcase Shortcut chair, meters'.ljust(80, b' ')); f.write(struct.pack('<I', len(T)))
        for t in T:
            p = W[t]; n = np.cross(p[1] - p[0], p[2] - p[0]); l = np.linalg.norm(n); n = n / l if l else n
            f.write(struct.pack('<12fH', *n, *p[0], *p[1], *p[2], 0))
    size = W.max(0) - W.min(0)
    print(f'wrote {out}: {len(T)} triangles, size {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f} m')

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1])
