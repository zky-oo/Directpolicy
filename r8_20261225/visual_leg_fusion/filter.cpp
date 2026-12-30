#include "fusion.hpp"
#include "ImuLegESKF.h"
#include <limits>

namespace r8 {
namespace {
constexpr double gravity = 9.80665;
double sq(double x) { return x*x; }
}
Fusion::Fusion(SensorMode m) : mode(m), cov(Mat::Zero(MAX,MAX)) {}
void Fusion::reset(const Sample& s) {
    *this=Fusion(mode);
    world=rz(-yaw(s.orientation.normalized().toRotationMatrix()));
    x.rot=world*s.orientation.normalized().toRotationMatrix();
    t=next_leg=next_att=s.t;
    for(int k=0;k<CP/3;k++) {
        const double sig[]={.00001,.15,.013,.20,.020,.018};
        cov.diagonal().segment<3>(3*k).setConstant(sq(sig[k]));
    }
    cov.diagonal().segment<2>(BL).setConstant(sq(.003));
    reset_contact(s);
}
bool Fusion::sane() const {
    return x.p.allFinite() && x.v.allFinite() && x.rot.allFinite() &&
        x.ba.norm()<2 && x.bg.norm()<.35 && x.bl.norm()<.6 &&
        x.v.norm()<8 && cov.topLeftCorner(n,n).allFinite() &&
        cov.diagonal().head(n).minCoeff()>=-1e-9 &&
        (x.rot.transpose()*x.rot-R::Identity()).norm()<1e-6;
}
double Fusion::min_eig() const {
    Eigen::SelfAdjointEigenSolver<Mat> eig(cov.topLeftCorner(n,n),Eigen::EigenvaluesOnly);
    return eig.info()==Eigen::Success?eig.eigenvalues().minCoeff():-INFINITY;
}
void Fusion::inject(const Vec& delta) {
    auto pc=cov.topLeftCorner(n,n);
    auto retract=[&](Pose& z,int ip,int ia) {
        z.p+=delta.segment<3>(ip);
        const V d=delta.segment<3>(ia);
        z.rot=expSO3(d)*z.rot;
        if(d.squaredNorm()<1e-18) return;
        // Left attitude errors change tangent coordinates on injection.
        const R g=R::Identity()+.5*skew(d);
        pc.middleRows<3>(ia)=(g*pc.middleRows<3>(ia)).eval();
        pc.middleCols<3>(ia)=(pc.middleCols<3>(ia)*g.transpose()).eval();
    };
    retract(x,P,ATT);
    retract(contact,CP,CR);
    x.v+=delta.segment<3>(VEL);
    x.ba+=delta.segment<3>(BA);
    x.bg+=delta.segment<3>(BG);
    x.bl+=delta.segment<3>(BL);
    for (Clone& c:clones) retract(c.pose,c.slot,c.slot+3);
}
bool Fusion::correct(const Mat& H,const Vec& innovation,const Vec& var,double gate,Report* report) {
    auto pc=cov.topLeftCorner(n,n);
    Mat u;
    // Nonvisual observations normally have no direct clone columns.
    if(!report) u=pc.leftCols(N)*H.leftCols(N).transpose();
    else u=pc*H.transpose();
    Mat s=H*u;
    s.diagonal()+=var;
    Eigen::LDLT<Mat> ldlt(s);
    if(ldlt.info()!=Eigen::Success || !ldlt.isPositive()) return false;
    const Vec white=ldlt.solve(innovation);
    const double nis=innovation.dot(white);
    if(report) report->nis=nis;
    if(!std::isfinite(nis) || nis<0 || nis>gate) return false;
    Vec d=u*white;
    if(!d.allFinite() || d.segment<3>(ATT).norm()>.10 ||
       (x.ba+d.segment<3>(BA)).norm()>1.0 ||
       (x.bg+d.segment<3>(BG)).norm()>.18 ||
       (x.bl+d.segment<3>(BL)).norm()>.30) return false;
    if(report) {
        if(d.head<3>().norm()>.06 || d.segment<3>(ATT).norm()>.045 ||
           d.segment<3>(VEL).norm()>.25 || d.segment<3>(BA).norm()>.20) return false;
        report->dp=d.head<3>().norm();
        report->dtheta=d.segment<3>(ATT).norm();
        report->dv=d.segment<3>(VEL).norm();
        report->dba=d.segment<3>(BA).norm();
        report->dbg=d.segment<3>(BG).norm();
        report->dbl=d.segment<3>(BL).norm();
    }
    const Mat gain_t=ldlt.solve(u.transpose());
    pc.noalias()-=u*gain_t;
    pc.triangularView<Eigen::StrictlyUpper>()=pc.transpose().triangularView<Eigen::StrictlyUpper>();
    inject(d);
    return true;
}
void Fusion::propagate(const Sample& a,const Sample& b) {
    const double dt=b.t-t;
    if(dt<=0) return;
    t=b.t;
    const V omega=.5*(a.gyro+b.gyro)-x.bg;
    const R mid=x.rot*expSO3(.5*dt*omega);
    const V ac=mid*(.5*(a.accel+b.accel)-x.ba);
    const V an=ac-gravity*V::UnitZ();
    x.p+=dt*(x.v+.5*dt*an);
    x.v+=dt*an;
    x.rot=x.rot*expSO3(dt*omega);
    // Only 9 rows change. Keep every cross covariance to earlier cameras.
    Mat f=Mat::Zero(9,N);
    f.diagonal().setOnes();
    f.block<3,3>(P,VEL)=dt*R::Identity();
    f.block<3,3>(VEL,ATT)=-dt*skew(ac);
    f.block<3,3>(VEL,BA)=-dt*mid;
    f.block<3,3>(ATT,BG)=-dt*mid;
    f.block<3,6>(P,ATT)=.5*dt*f.block<3,6>(VEL,ATT);
    Mat top=f*cov.topLeftCorner(N,n);
    cov.topLeftCorner(9,9).noalias()=top.leftCols(N)*f.transpose();
    cov.block(0,9,9,n-9)=top.rightCols(n-9);
    cov.block(9,0,n-9,9)=top.rightCols(n-9).transpose();
    // A rejected contact must not leave an unobserved, constant lateral
    // velocity offset. First-order diffusion with bounded stationary sigma.
    for(int i=0;i<3;i++) {
        double a=std::exp(-dt/(i==2?.42:.12));
        x.bl[i]*=a;
        cov.row(BL+i).head(n)*=a;
        cov.col(BL+i).head(n)*=a;
        cov(BL+i,BL+i)+=(1.-a*a)*sq(i==2?.026:.004);
    }
    const double psd[]={1e-10,sq(.16),sq(.009),sq(.012),sq(.0009),0.};
    for(int i=0;i<6;i++) cov.diagonal().segment<3>(3*i).array()+=psd[i]*dt;
    double peak=0.;
    for(int i=0;i<12;i++) peak=std::max(peak,std::abs(b.dq[i]));
    quiet=(peak<.08 && (b.gyro-x.bg).norm()<.055 &&
           std::abs(b.accel.norm()-gravity)<.8)?quiet+dt:0.;
    if(t+1e-9>=next_att) {
        // Device tilt shares the IMU. Use a weak bound, never assume independent
        // absolute heading. Yaw here just limits long-term divergence.
        const R rm=world*b.orientation.normalized().toRotationMatrix();
        Mat h=Mat::Zero(3,n);
        h.block<3,3>(0,ATT).setIdentity();
        correct(h,logSO3(rm*x.rot.transpose()),V(sq(.015),sq(.015),sq(.06)),30.);
        next_att=t+.01;
        if(quiet>=.080) {
            h.setZero(); h.block<3,3>(0,VEL).setIdentity();
            if(correct(h,-x.v,V::Constant(sq(.004)),80.)) ++n_zupt;
            h.setZero(); h.block<3,3>(0,BG).setIdentity();
            correct(h,b.gyro-x.bg,V::Constant(sq(.023)),20.);
            const V gv=gravity*V::UnitZ();
            h.setZero(); h.block<3,3>(0,BA).setIdentity();
            h.block<3,3>(0,ATT)=x.rot.transpose()*skew(gv);
            correct(h,b.accel-x.rot.transpose()*gv-x.ba,V::Constant(sq(.32)),18.);
        }
    }
    if(t+1e-9>=next_leg) {
        const double span=t-last_contact.t;
        if(span>=.009999) {
            leg(b,span);
            reset_contact(b);
            next_leg=t+.010;
        }
    }
}
void Fusion::leg(const Sample& s,double step) {
    V pos[2],vel[2],err[2];
    Mat h[2];
    double cost[2];
    double noise[2]={.033,.033};
    for(int i=0;i<2;i++) {
        ImuLegESKF::legFK(s.q.data()+6*i,s.dq.data()+6*i,i==1,pos[i],vel[i]);
        V old,unused;
        ImuLegESKF::legFK(last_contact.q.data()+6*i,last_contact.dq.data()+6*i,i==1,old,unused);
        const V vb=(x.p-contact.p+x.rot*pos[i]-contact.rot*old)/step;
        err[i]=x.bl-vb;
        h[i]=Mat::Zero(3,n);
        h[i].block<3,3>(0,P)=R::Identity()/step;
        h[i].block<3,3>(0,ATT)=-skew(x.rot*pos[i])/step;
        h[i].block<3,3>(0,CP)=-R::Identity()/step;
        h[i].block<3,3>(0,CR)=skew(contact.rot*old)/step;
        h[i].block<3,3>(0,BL)=-R::Identity();
        const auto hi=h[i].leftCols(N);
        const R ss=hi*cov.topLeftCorner(N,N)*hi.transpose()+sq(noise[i])*R::Identity();
        cost[i]=err[i].dot(ss.ldlt().solve(err[i]));
    }
    // A single consistently rolling contact is preferable to mixing a swing
    // foot with one planted on a different tread. Compare in velocity space.
    int best=(cost[0]<cost[1])?0:1;
    const double dz=(x.rot*(pos[1]-pos[0])).z();
    if(std::abs(dz)>.015) {
        const int high=dz>0?1:0;
        if(err[high].z()<-.06 && cost[1-high]<9.) best=1-high;
    }
    const int alt=1-best;
    bool ok=false;
    if(cost[best]<=25.) {
        double factor=std::max(1.,cost[best]/6.);
        Mat hm=h[best]; V z=err[best];
        if(cost[alt]<6. && (err[best]-err[alt]).norm()<.065 && std::abs(dz)<.02) {
            hm=(hm+h[alt])*.5;
            z=(z+err[alt])*.5;
        }
        ok=correct(hm,z,V::Constant(sq(factor*noise[best])),28.);
    }
    if(ok) { ++n_leg; free_s=0.; }
    else {
        free_s+=step;
        if(free_s>.02 && cov.block<3,3>(VEL,VEL).trace()<.1)
            cov.diagonal().segment<3>(VEL).array()+=.64*step;
    }
}

bool Fusion::visual(const Clone& anchor,const Geometry& g,Report& out) {
    out.lag=t-anchor.t;
    out.matches=g.matched; out.edge_matches=g.edges;
    out.cells=g.cells; out.rms=g.rms();
    if(g.matched<40 || g.cells<4 || g.weight<20. || g.rms()>.035 ||
       g.matched<.12*g.tested) { out.code=-4; return false; }
    Eigen::SelfAdjointEigenSolver<R6> eig(g.gram);
    if(eig.info()!=Eigen::Success) { out.code=-5; return false; }
    // The raw residual is n_a^T (R_c u_c+p_c - R_a u_a-p_a).
    // n_a=R_a n_body. Its derivative must rotate with the anchor, so that
    // a common rotation (or common translation) gives zero innovation.
    Mat D=Mat::Zero(6,n);
    D.block<3,3>(0,P)=R::Identity();
    D.block<3,3>(3,ATT)=R::Identity();
    D.block<3,3>(0,anchor.slot)=-R::Identity();
    D.block<3,3>(3,anchor.slot+3)=-R::Identity();
    D.block<3,3>(0,anchor.slot+3)=skew(x.p-anchor.pose.p);
    Vec nu(6),var(6);
    Mat h(6,n); int k=0;
    // Whiten the normal equations only in observable modes. Limit the
    // effective sample size of correlated pixels from the same D455 image.
    const double floor=std::max(1.5,eig.eigenvalues()[5]*.003);
    const double s2=sq(std::max(.006,g.rms()))*std::max(1.,g.weight/45.);
    out.support.setZero();
    for(int j=5;j>=0;j--) {
        const double lam=eig.eigenvalues()[j];
        if(lam<=floor) continue;
        const V6 e=eig.eigenvectors().col(j);
        h.row(k)=e.transpose()*D;
        nu[k]=-e.dot(g.gradient)/lam;
        var[k]=s2/lam+sq(.0012);
        out.support+=e.head<3>().array().square().matrix();
        ++k;
    }
    out.rank=k;
    if(k==0 || nu.head(k).norm()>.10) { out.code=-5; return false; }
    if(!correct(h.topRows(k),nu.head(k),var.head(k),12.+4.*k,&out)) {
        out.code=-6; return false;
    }
    out.code=1; ++n_updates; return true;
}
void Fusion::reset_contact(const Sample& s) {
    last_contact=s; contact=x;
    clone_core(CP);
}
void Fusion::clone_core(int slot) {
    cov.block(slot,0,3,n)=cov.block(P,0,3,n);
    cov.block(slot+3,0,3,n)=cov.block(ATT,0,3,n);
    cov.block(0,slot,n,6)=cov.block(slot,0,6,n).transpose().eval();
    cov.block<3,3>(slot,slot)=cov.block<3,3>(P,P);
    cov.block<3,3>(slot,slot+3)=cov.block<3,3>(P,ATT);
    cov.block<3,3>(slot+3,slot)=cov.block<3,3>(ATT,P);
    cov.block<3,3>(slot+3,slot+3)=cov.block<3,3>(ATT,ATT);
}

void Fusion::add_pose(const std::shared_ptr<Scan>& scan) {
    int slot=n;
    if(clones.size()==M) {
        Clone old=clones.front(); clones.pop_front();
        slot=old.slot;
        old.slot=-1; old.scan.reset();
        history.push_back(old);
        while(!history.empty() && (t-history.front().t>6. || history.size()>240))
            history.pop_front();
    } else n+=6;
    // Exact stochastic clone, including all previous poses. Marginalization
    // of the oldest clone is row/column removal, not a covariance reset.
    clone_core(slot);
    clones.push_back({x,t,slot,scan});
}
Report Fusion::observe(const Sample& s,const Camera& k,const uint16_t* pixels) {
    Report out;
    std::shared_ptr<Scan> scan;
    if(mode!=SensorMode::InertialLeg) {
        scan=std::make_shared<Scan>(k,s,pixels,mode==SensorMode::SurfacesAndEdges);
        out.points=scan->points; out.edges=scan->edges;
        if(scan->points<40) { scan.reset(); out.code=-3; }
        else {
            const Clone *pick=nullptr,*nearest=nullptr;
            for(auto it=clones.rbegin();it!=clones.rend();++it) {
                if(!it->scan || t-it->t>.40) continue;
                if(!nearest) nearest=&*it;
                pick=&*it;
                if(t-it->t>=.18) break;
            }
            if(pick) {
                const Geometry geom=match(*scan,x,*pick->scan,pick->pose);
                if(!visual(*pick,geom,out) && pick!=nearest && out.code==-4)
                    visual(*nearest,match(*scan,x,*nearest->scan,nearest->pose),out);
            }
        }
    }
    add_pose(scan);
    return out;
}
bool Fusion::lookup(double stamp,Pose& pose) const {
    if(!std::isfinite(stamp) || stamp>t+1e-7 || t-stamp>6.) return false;
    for(const auto* q:{&clones,&history})
        for(auto i=q->rbegin();i!=q->rend();++i) {
            if(std::abs(i->t-stamp)<1e-7) { pose=i->pose; return true; }
            if(i->t<stamp) break;
        }
    return false;
}
} // namespace r8
