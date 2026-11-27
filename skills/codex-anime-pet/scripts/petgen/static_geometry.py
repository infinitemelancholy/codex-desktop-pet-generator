"""Closed segment/triangle on the exact dyadic values of finite binary64 input.

No epsilon, area cutoff, face deletion, or native-positive gate. Strict crossing
is a separate label; a boundary/coplanar/degenerate hit still counts as closed.
"""
from fractions import Fraction as Q
import numpy as np

def _sub(a,b): return tuple(x-y for x,y in zip(a,b))
def _dot(a,b): return sum(x*y for x,y in zip(a,b))
def _cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def _det2(a,b): return a[0]*b[1]-a[1]*b[0]

def _point_segment(p,a,b):
    d=_sub(b,a); k=next((k for k in range(len(d)) if d[k]),None)
    if k is None: return p==a
    t=(p[k]-a[k])/d[k]
    return 0<=t<=1 and all(p[i]==a[i]+t*d[i] for i in range(len(d)))

def _segment_segment(a,b,c,d):
    u,v,w=_sub(b,a),_sub(d,c),_sub(c,a); n=_cross(u,v)
    if any(n):
        if _dot(w,n): return False
        k=max(range(3),key=lambda k:abs(n[k])); ij=[i for i in range(3) if i!=k]
        den=_det2([u[i] for i in ij],[v[i] for i in ij])
        t=_det2([w[i] for i in ij],[v[i] for i in ij])/den
        s=_det2([w[i] for i in ij],[u[i] for i in ij])/den
        return 0<=t<=1 and 0<=s<=1
    return any((_point_segment(a,c,d),_point_segment(b,c,d),_point_segment(c,a,b),_point_segment(d,a,b)))


def classify_edge_triangle(points):
    """Classify one closed segment/triangle contact on exact binary64 input.

    Five XYZ points are edge0, edge1, triangle0, triangle1, triangle2.
    `closed` includes boundary, coplanar and degenerate contact; `strict`
    requires both segment and nondegenerate-triangle interiors.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (5, 3) or not np.isfinite(points).all():
        raise ValueError("Five finite binary64 XYZ segment/triangle points required")
    # A common power-of-two scaling is an exact invertible affine transform.
    # Integer determinant signs avoid divisions for every nonparallel case.
    ratios=[float(v).as_integer_ratio() for row in points for v in row]
    scale=max(d for _,d in ratios)
    coords=[n*(scale//d) for n,d in ratios]
    return _classify_integer([tuple(coords[i:i+3]) for i in range(0,15,3)])

def _classify_integer(points):
    """The same predicate for coordinates scaled to a common integer lattice."""
    a,b,p,q,r=points
    d,e1,e2=_sub(b,a),_sub(q,p),_sub(r,p); h=_cross(d,e2); den=_dot(e1,h)
    if den==0:
        n=_cross(e1,e2)
        if not any(n):
            a,b,p,q,r=[tuple(Q(v) for v in row) for row in points]
            hit=any(_segment_segment(a,b,c,z) for c,z in [(p,q),(q,r),(r,p)])
            return dict(closed=hit,strict=False,kind='degenerate-triangle',degenerate=True)
        if _dot(n,_sub(a,p)):
            return dict(closed=False,strict=False,kind='parallel-disjoint',degenerate=False)
        k=max(range(3),key=lambda k:abs(n[k])); axes=[i for i in range(3) if i!=k]
        aa,bb,pp,qq,rr=[tuple(row[i] for i in axes) for row in points]
        def orient(c,z,x): return _det2(_sub(z,c),_sub(x,c))
        def inside(x):
            signs=[orient(c,z,x) for c,z in [(pp,qq),(qq,rr),(rr,pp)]]
            return all(z>=0 for z in signs) or all(z<=0 for z in signs)
        def intersects(c,z):
            if any(max(aa[i],bb[i])<min(c[i],z[i]) or max(c[i],z[i])<min(aa[i],bb[i]) for i in range(2)): return False
            return orient(aa,bb,c)*orient(aa,bb,z)<=0 and orient(c,z,aa)*orient(c,z,bb)<=0
        hit=inside(aa) or inside(bb) or any(intersects(c,z) for c,z in [(pp,qq),(qq,rr),(rr,pp)])
        return dict(closed=hit,strict=False,kind='coplanar',degenerate=False)
    s=_sub(a,p); z=_cross(s,e1); u,v,t=_dot(s,h),_dot(d,z),_dot(e2,z)
    if den<0: den,u,v,t=-den,-u,-v,-t
    hit=0<=u and 0<=v and u+v<=den and 0<=t<=den
    return dict(closed=hit,strict=bool(hit and 0<u and 0<v and u+v<den and 0<t<den),kind='transverse' if 0<t<den else 'endpoint-plane' if t in (0,den) else 'same-plane-side',degenerate=False)

