#include "fusion.hpp"
#include <limits>
namespace r8 {
bool Camera::good() const {
    return width>=32 && width<=1280 && height>=24 && height<=720 &&
        fx>.15*width && fy>.15*width && fx<4.*width && fy<4.*width &&
        cx>0 && cy>0 && cx<width && cy<height && mount.norm()<.6 &&
        (basis.transpose()*basis-R::Identity()).norm()<1e-6 && basis.determinant()>.9999;
}
Scan::Scan(const Camera& in,const Sample& s,const uint16_t* raw,bool edges_enabled) : k(in) {
    const R first=rz(s.q[12]);
    const R torso=first*rx(s.q[13])*ry(s.q[14]);
    body_from_cam=torso*k.basis;
    origin=first*V(-.0039635,0,.044)+torso*k.mount;
    const R body=s.orientation.normalized().toRotationMatrix();
    const R heading=rz(-yaw(body))*body;
    stride=std::max(1,(k.width+48)/96);
    nx=k.width/stride; ny=k.height/stride;
    plane.resize(nx*ny);
    if(edges_enabled) edge.resize(nx*ny);
    if(!raw) return;
    const int off=stride/2;
    auto depth=[&](int u,int v) {
        double d=raw[v*k.width+u]*.001;
        return (d>=.18 && d<3.4)?d:0.;
    };
    auto point=[&](int u,int v,double d)->V {
        return origin+body_from_cam*V(d,(k.cx-u)*d/k.fx,(k.cy-v)*d/k.fy);
    };
    for(int j=1;j<ny-1;j++) for(int i=1;i<nx-1;i++) {
        int u=i*stride+off,v=j*stride+off,idx=j*nx+i;
        double d=depth(u,v);
        if(d==0) continue;
        const V p=point(u,v,d),ph=heading*p;
        if(ph.x()<.45 && std::abs(ph.y())<.26 && ph.z()>-.38) continue;
        const double l=depth(u-stride,v),r=depth(u+stride,v);
        const double up=depth(u,v-stride),down=depth(u,v+stride);
        // Differentiate on the near side of a discontinuity. Do not interpolate
        // across missing depth, robot masks or stair risers.
        const double limit=std::min(.13,.035+.035*d);
        auto tangent=[&](int du,int dv,double lo,double hi)->V {
            bool a=lo>0 && std::abs(lo-d)<limit;
            bool b=hi>0 && std::abs(hi-d)<limit;
            if(!a && !b) return V::Zero();
            if(a && b) return .5*(point(u+du,v+dv,hi)-point(u-du,v-dv,lo));
            if(a) return p-point(u-du,v-dv,lo);
            return point(u+du,v+dv,hi)-p;
        };
        const V tx=tangent(stride,0,l,r);
        if(tx.squaredNorm()<1e-7) continue;
        const V ty=tangent(0,stride,up,down);
        V normal=tx.cross(ty);
        if(normal.squaredNorm()<1e-12) continue;
        normal.normalize();
        if(normal.dot(p-origin)>0) normal=-normal;
        V nh=heading*normal;
        int tag=3;
        if(nh.z()>.964) {
            tag=1; normal=heading.row(2).transpose();
        } else if(std::abs(nh.z())<.22) {
            tag=2; nh.z()=0.; normal=heading.transpose()*nh.normalized();
        } else if(nh.z()<-.3) continue;
        plane[idx]={p,normal,tag}; ++points;
        // Ledge constraints require a consistent near-side depth break in
        // three adjacent columns. Pixel quantization is larger than plane noise.
        if(edges_enabled && tag==1 && l && r && std::abs(l-r)<.09 &&
           up-d>.105 && up-d<1.25 &&
           // Perspective alone can increase range by >10 cm on a *flat*
           // floor. Demand a physical vertical drop behind the near tread.
           (heading*(point(u,v-stride,up)-p)).z()<-.055 &&
           depth(u-stride,v-stride)-l>.07 && depth(u+stride,v-stride)-r>.07) {
            V line=tx.cross(normal);
            if(line.norm()>.001) {
                // Estimate the discontinuity halfway to the far pixel.
                double offset=.5;
                for(int j0=1;j0<stride;j0++) {
                    double d0=depth(u,v-j0);
                    if(d0==0) continue;
                    if((heading*(point(u,v-j0,d0)-p)).z()<-.055) {
                        offset=(j0-.5)/stride; break;
                    }
                    offset=(j0+.5)/stride;
                }
                edge[idx]={p-offset*ty,line.normalized(),4}; ++edges;
            }
        }
    }
}

Geometry match(const Scan& now,const Pose& c,const Scan& prev,const Pose& a) {
    Geometry g;
    std::array<Geometry,48> bins{};
    const R to_old=a.rot.transpose()*c.rot;
    const V shift=a.rot.transpose()*(c.p-a.p);
    const auto& k=prev.k;
    auto add=[&](const Surf& src,int cell,const std::vector<Surf>& field,bool is_edge) {
        if(!src.tag) return;
        const V b=to_old*src.x+shift;
        const V q=prev.body_from_cam.transpose()*(b-prev.origin);
        if(q.x()<.15 || q.x()>3.6) return;
        const double u=(k.cx-k.fx*q.y()/q.x()-prev.stride/2)/prev.stride;
        const double v=(k.cy-k.fy*q.z()/q.x()-prev.stride/2)/prev.stride;
        if(!(u>=0 && u<prev.nx && v>=0 && v<prev.ny)) return;
        if(!is_edge) ++g.tested;
        const int ix=int(u+.5),iy=int(v+.5);
        const V sn=to_old*src.n;
        const Surf* best=nullptr;
        const int win=is_edge?2:1;
        double dist2=is_edge?.09*.09:.080*.080;
        for(int y=std::max(1,iy-win);y<=std::min(iy+win,prev.ny-2);++y)
            for(int x=std::max(1,ix-win);x<=std::min(ix+win,prev.nx-2);++x) {
                const Surf& r=field[y*prev.nx+x];
                if(r.tag!=src.tag || sn.dot(r.n)<.94) continue;
                if(is_edge && std::abs((a.rot*(b-r.x)).z())>.045) continue;
                double dd=(b-r.x).squaredNorm();
                if(dd<dist2) { best=&r; dist2=dd; }
            }
        if(!best) return;
        const V n=a.rot*best->n;
        const double r=best->n.dot(b-best->x);
        const double mag=std::abs(r);
        if(mag>.050) { ++g.rejected; return; }
        const double quality=is_edge?.40:(src.tag==3?.22:1.);
        const double w=quality*std::min(1.,(is_edge?.016:.009)/(mag+1e-10));
        V6 h;
        h.head<3>()=n;
        h.tail<3>()=(c.rot*src.x).cross(n);
        Geometry& bin=bins[cell];
        bin.gram.noalias()+=w*(h*h.transpose());
        bin.gradient.noalias()+=(w*r)*h;
        bin.weighted_sq+=w*r*r;
        bin.weight+=w;
        if(is_edge) ++g.edges;
        else ++g.matched;
    };
    for(int y=1;y<now.ny-1;y++) for(int x=1;x<now.nx-1;x++) {
        int i=y*now.nx+x,cell=(y*6/now.ny)*8+x*8/now.nx;
        add(now.plane[i],cell,prev.plane,false);
        if(!now.edge.empty() && !prev.edge.empty()) add(now.edge[i],cell,prev.edge,true);
    }
    for(auto& bin:bins) {
        if(bin.weight<3.) continue;
        const double w=std::min(1.,32./bin.weight);
        g.gram+=w*bin.gram;
        g.gradient+=w*bin.gradient;
        g.weighted_sq+=w*bin.weighted_sq;
        g.weight+=w*bin.weight; ++g.cells;
    }
    return g;
}
} // namespace r8
